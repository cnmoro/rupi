//! Checkpoints, so a human can put the files and the conversation back.
//!
//! One checkpoint per prompt that starts a turn, holding the content of every
//! file the agent changed during it, taken before the change. Restoring a
//! checkpoint writes those files back and, if asked, drops the conversation to
//! where it stood.
//!
//! Interactive only. A headless run has nobody to choose, and a `-p` call that
//! quietly copied every file it touched would be a cost its caller did not ask
//! for. Checkpointing is off until interactive mode turns it on.
//!
//! Not version control, and it does not pretend to be. It reaches only files the
//! agent changed through the edit and write tools, it keeps a bounded number of
//! checkpoints, and it lives beside the session rather than in the repository.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Checkpoints kept. Past this the oldest is dropped, snapshots and all.
pub const KEPT: usize = 100;

/// What a restore did, or declined to do.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Restored {
    /// Files written back.
    pub files: usize,
    /// Paths left alone because they are a symlink or a hard link.
    ///
    /// Writing through either reaches a file the agent never touched, which is
    /// not what "put it back" means to the person asking.
    pub skipped: Vec<PathBuf>,
}

/// One prompt, and the files the turn under it changed.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// Position in the session, counting from 1.
    pub index: usize,
    /// The prompt that opened it, for the person choosing.
    pub prompt: String,
    /// How many messages the conversation held before that prompt.
    pub message_count: usize,
    /// Where the snapshots live.
    pub dir: PathBuf,
    /// Real path to snapshot file name, for the files changed under it.
    pub files: HashMap<PathBuf, String>,
}

impl Checkpoint {
    /// A short line for a menu.
    pub fn summary(&self) -> String {
        let prompt: String = self.prompt.chars().take(60).collect();
        let changes = match self.files.len() {
            0 => "no code to restore".to_string(),
            1 => "1 file".to_string(),
            n => format!("{} files", n),
        };
        format!("{}  ({})", prompt.trim(), changes)
    }
}

/// The checkpoint log of one session, held for the life of the process.
#[derive(Default)]
struct Log {
    /// Where snapshots go. `None` means checkpointing is off.
    root: Option<PathBuf>,
    points: Vec<Checkpoint>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

/// Turn checkpointing on for this process, storing under `root`.
///
/// Called by interactive mode and nowhere else.
pub fn enable(root: PathBuf) {
    if let Ok(mut slot) = LOG.lock() {
        *slot = Some(Log {
            root: Some(root),
            points: Vec::new(),
        });
    }
}

/// Whether checkpointing is on.
pub fn enabled() -> bool {
    LOG.lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|log| log.root.is_some()))
        .unwrap_or(false)
}

/// Open a checkpoint for a prompt about to run.
///
/// `message_count` is the length of the conversation before the prompt, which is
/// what a conversation restore returns to.
pub fn begin(prompt: &str, message_count: usize) {
    let Ok(mut slot) = LOG.lock() else { return };
    let Some(log) = slot.as_mut() else { return };
    let Some(root) = log.root.clone() else { return };
    let index = log.points.len() + 1;
    let dir = root.join(format!("{:04}", index));
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    log.points.push(Checkpoint {
        index,
        prompt: prompt.to_string(),
        message_count,
        dir,
        files: HashMap::new(),
    });
    // Drop the oldest beyond the bound, and its snapshots with it.
    while log.points.len() > KEPT {
        let gone = log.points.remove(0);
        let _ = std::fs::remove_dir_all(&gone.dir);
    }
}

/// Record a file's content before something changes it.
///
/// Called by the edit and write tools. Once a file is in a checkpoint, a later
/// change to it by any means is covered, because the content kept here is the
/// one from before the agent first touched it in this turn.
pub fn before_change(path: &Path) {
    if !enabled() {
        return;
    }
    // Resolve first, so two names for one file are one entry.
    let real = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let Ok(mut slot) = LOG.lock() else { return };
    let Some(log) = slot.as_mut() else { return };
    let Some(point) = log.points.last_mut() else {
        // No prompt has opened a checkpoint, so there is nothing to go back to.
        return;
    };
    if point.files.contains_key(&real) {
        // The first content of the turn is the one worth keeping.
        return;
    }
    let name = format!("{:08x}", point.files.len());
    let target = point.dir.join(&name);
    // A file that does not exist yet is recorded as absent, so a restore
    // removes what the turn created.
    match std::fs::read(&real) {
        Ok(bytes) => {
            if std::fs::write(&target, bytes).is_err() {
                return;
            }
        }
        Err(_) => {
            if std::fs::write(point.dir.join(format!("{}.absent", name)), b"").is_err() {
                return;
            }
        }
    }
    point.files.insert(real, name);
}

/// The checkpoints of this session, oldest first.
pub fn list() -> Vec<Checkpoint> {
    LOG.lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|log| log.points.clone()))
        .unwrap_or_default()
}

/// How many messages the conversation held before checkpoint `index`.
pub fn message_count_at(index: usize) -> Option<usize> {
    list()
        .into_iter()
        .find(|point| point.index == index)
        .map(|point| point.message_count)
}

/// Put the files back to how they stood before checkpoint `index`.
///
/// Every checkpoint from `index` onward is considered, oldest first, so the
/// content written is the earliest one recorded at or after that point.
pub fn restore_code(index: usize) -> Restored {
    let mut done = Restored::default();
    let mut seen: HashMap<PathBuf, (PathBuf, String)> = HashMap::new();
    for point in list().into_iter().filter(|p| p.index >= index) {
        for (real, name) in &point.files {
            seen.entry(real.clone())
                .or_insert_with(|| (point.dir.clone(), name.clone()));
        }
    }
    for (real, (dir, name)) in seen {
        // A symlink or a hard link reaches a file the agent never touched.
        match std::fs::symlink_metadata(&real) {
            Ok(meta) => {
                let linked = meta.file_type().is_symlink() || hard_linked(&meta);
                if linked {
                    done.skipped.push(real);
                    continue;
                }
            }
            Err(_) => {
                // Gone. Restoring it is the point.
            }
        }
        let absent = dir.join(format!("{}.absent", name));
        if absent.exists() {
            if std::fs::remove_file(&real).is_ok() {
                done.files += 1;
            }
            continue;
        }
        match std::fs::read(dir.join(&name)) {
            Ok(bytes) => {
                if std::fs::write(&real, bytes).is_ok() {
                    done.files += 1;
                }
            }
            Err(_) => {
                // The snapshot is gone, so this path cannot be put back.
                done.skipped.push(real);
            }
        }
    }
    done
}

/// Whether more than one name points at this file.
#[cfg(unix)]
fn hard_linked(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() > 1
}

#[cfg(not(unix))]
fn hard_linked(_meta: &std::fs::Metadata) -> bool {
    false
}

/// Forget every checkpoint and its snapshots. For tests.
#[cfg(test)]
pub fn reset() {
    if let Ok(mut slot) = LOG.lock() {
        *slot = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The log is one per process, so these tests take turns.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rupi-rewind-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_changed_file_goes_back_to_what_it_held() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("basic");
        let file = dir.join("target.txt");
        std::fs::write(&file, "first").unwrap();

        enable(dir.join("checkpoints"));
        begin("change it", 0);
        before_change(&file);
        std::fs::write(&file, "second").unwrap();

        assert_eq!(std::fs::read_to_string(&file).unwrap(), "second");
        let done = restore_code(1);
        assert_eq!(done.files, 1);
        assert!(done.skipped.is_empty());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "first");
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_content_kept_is_the_one_from_before_the_turn() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("first-wins");
        let file = dir.join("target.txt");
        std::fs::write(&file, "original").unwrap();

        enable(dir.join("checkpoints"));
        begin("change it twice", 0);
        before_change(&file);
        std::fs::write(&file, "middle").unwrap();
        // A second change in the same turn must not overwrite the snapshot, or
        // a rewind puts back a state the person never saw.
        before_change(&file);
        std::fs::write(&file, "last").unwrap();

        restore_code(1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "original");
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_the_turn_created_is_removed_again() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("created");
        let file = dir.join("new.txt");

        enable(dir.join("checkpoints"));
        begin("write a new file", 0);
        before_change(&file);
        std::fs::write(&file, "brand new").unwrap();

        assert!(file.exists());
        let done = restore_code(1);
        assert_eq!(done.files, 1);
        assert!(
            !file.exists(),
            "a file that did not exist before the turn survived the rewind"
        );
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rewind_reaches_every_checkpoint_from_the_chosen_one_on() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("span");
        let one = dir.join("one.txt");
        let two = dir.join("two.txt");
        std::fs::write(&one, "one original").unwrap();
        std::fs::write(&two, "two original").unwrap();

        enable(dir.join("checkpoints"));
        begin("first prompt", 0);
        before_change(&one);
        std::fs::write(&one, "one changed").unwrap();
        begin("second prompt", 4);
        before_change(&two);
        std::fs::write(&two, "two changed").unwrap();

        // Going back to the first prompt undoes the second turn as well.
        restore_code(1);
        assert_eq!(std::fs::read_to_string(&one).unwrap(), "one original");
        assert_eq!(std::fs::read_to_string(&two).unwrap(), "two original");
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_later_checkpoint_leaves_the_earlier_turn_alone() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("later");
        let one = dir.join("one.txt");
        let two = dir.join("two.txt");
        std::fs::write(&one, "one original").unwrap();
        std::fs::write(&two, "two original").unwrap();

        enable(dir.join("checkpoints"));
        begin("first prompt", 0);
        before_change(&one);
        std::fs::write(&one, "one changed").unwrap();
        begin("second prompt", 4);
        before_change(&two);
        std::fs::write(&two, "two changed").unwrap();

        restore_code(2);
        assert_eq!(
            std::fs::read_to_string(&one).unwrap(),
            "one changed",
            "rewinding to the second prompt undid the first turn as well"
        );
        assert_eq!(std::fs::read_to_string(&two).unwrap(), "two original");
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_is_left_alone() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("symlink");
        let real = dir.join("real.txt");
        let link = dir.join("link.txt");
        std::fs::write(&real, "the real file").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();

        enable(dir.join("checkpoints"));
        begin("write through a link", 0);
        // Recorded under the link's own name, so the skip is exercised.
        if let Ok(mut slot) = LOG.lock() {
            if let Some(point) = slot.as_mut().and_then(|log| log.points.last_mut()) {
                std::fs::write(point.dir.join("00000000"), b"snapshot").unwrap();
                point.files.insert(link.clone(), "00000000".to_string());
            }
        }
        let done = restore_code(1);
        assert_eq!(done.files, 0);
        assert_eq!(done.skipped, vec![link]);
        assert_eq!(
            std::fs::read_to_string(&real).unwrap(),
            "the real file",
            "a restore wrote through a link and reached a file the agent never touched"
        );
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_is_kept_while_checkpointing_is_off() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("off");
        let file = dir.join("target.txt");
        std::fs::write(&file, "first").unwrap();

        // No `enable`: this is what a headless run does, and it must copy
        // nothing at all.
        assert!(!enabled());
        begin("a prompt", 0);
        before_change(&file);
        std::fs::write(&file, "second").unwrap();

        assert!(list().is_empty(), "a checkpoint was opened with rewind off");
        let done = restore_code(1);
        assert_eq!(done, Restored::default());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "second");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_oldest_checkpoint_goes_when_the_bound_is_reached() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let dir = scratch("bound");
        enable(dir.join("checkpoints"));
        for n in 0..KEPT + 5 {
            begin(&format!("prompt {}", n), n);
        }
        let points = list();
        assert_eq!(points.len(), KEPT);
        assert_eq!(
            points[0].prompt, "prompt 5",
            "the bound dropped the wrong end"
        );
        reset();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
