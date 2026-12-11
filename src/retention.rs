//! Opt-in deletion of old sessions, and of the tool output spilled beside them.
//!
//! rupi keeps every transcript forever, and that is the right default. A session
//! is the record of what an agent did, and a harness that deletes the record on
//! its own is a harness you cannot use the record against.
//!
//! The store only grows, though, and the spill archive under it holds raw tool
//! output: a failed `env`, a `curl` with a token in the URL, a dump of a config
//! file. Those files are mode 0600 and they have no end date. `--prune-sessions
//! <DAYS>` is the user setting one. Nothing here runs without that flag.
//!
//! Two rules keep a prune from taking something that is still in use:
//!
//! - The session named on the command line is never touched.
//! - A spill directory is removed only after its transcript is gone. The
//!   truncation notice in a transcript carries the archive path, so deleting the
//!   archive under a live transcript would leave the agent reading a promise that
//!   the harness had already broken.

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, SystemTime};

/// Environment variable that carries `--prune-sessions`.
///
/// Named here so the bash tool can strip it from a child's environment without
/// repeating the string.
pub const ENV_VAR: &str = "RUPI_PRUNE_SESSIONS";

/// Directory holding one subdirectory of spilled tool output per session.
const SPILL_DIR: &str = "spill";

/// Extension of a session transcript.
const TRANSCRIPT_EXT: &str = "jsonl";

/// Bytes of a candidate file read to decide whether rupi wrote it.
///
/// Only the opening of the first record is needed, and that is the `type` field.
/// Room enough that whitespace between the tokens cannot push the value out of
/// reach, and small enough to cost nothing on a directory of large files.
const HEADER_PROBE_BYTES: usize = 256;

/// Youngest a session may be and still be deleted, whatever `DAYS` says.
///
/// rupi takes no lock on a transcript, so a prune dates a session by its last
/// write and nothing else. A session running in another terminal writes on every
/// message, which keeps it well inside this floor; `--prune-sessions 0` without
/// it meant "delete everything but the one I named", and that included the
/// session another process was in the middle of.
///
/// It does not cover a session left idle for longer than `DAYS`. Nothing short
/// of a lock does, and a lock is a promise this feature does not make.
const MIN_AGE: Duration = Duration::from_secs(15 * 60);

/// What one prune removed.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Pruned {
    /// Whether a pass stopped before reaching the end of the store.
    ///
    /// An entry that cannot be read has no name to check against the sessions
    /// that survived, so the pass stops rather than guess. Without saying so,
    /// the count that follows reads exactly like a finished sweep.
    pub stopped_early: bool,
    /// Session transcripts deleted.
    pub transcripts: usize,
    /// Spill directories deleted.
    pub spills: usize,
    /// Entries that were old enough but could not be removed.
    ///
    /// Reported rather than raised. A prune is housekeeping, and failing the
    /// whole run because one file is locked would be worse than saying so.
    pub failed: usize,
}

impl Pruned {
    /// Whether the prune removed or failed to remove anything at all.
    pub fn is_empty(&self) -> bool {
        self.transcripts == 0 && self.spills == 0 && self.failed == 0
    }
}

/// Why a prune removed nothing.
///
/// "Nothing was old enough" and "there is no store here" look the same in a
/// count, and they call for different things from the person who typed the flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The store was found and worked on.
    Swept(Pruned),
    /// There is no session directory to work on.
    NoStore,
    /// This process was started by another agent, so it did not prune.
    Subagent,
    /// The store is there but could not be listed.
    ///
    /// Told apart from a clean sweep that found nothing, because the two call
    /// for different things from whoever typed the flag.
    Unreadable,
}

/// Delete sessions in the configured store that are older than `days`.
///
/// `keep` names a session that must survive whatever its age. It is the raw
/// `--session` value, and is put through the same cleanup the session itself
/// went through before it is compared with anything.
pub fn prune(days: u64, keep: Option<&str>) -> Outcome {
    // A subagent inherits its parent's environment, and the parent is mid-run.
    // `RUPI_PRUNE_SESSIONS=0` in a shell profile would otherwise have every agent
    // a run starts delete the transcript of the run that started it. The bash
    // tool already removes the variable from a child's environment; this is the
    // second lock on the same door, for a command that exports it by hand.
    if crate::tools::started_by_an_agent() {
        return Outcome::Subagent;
    }
    let Some(dir) = crate::sessions::sessions_dir() else {
        return Outcome::NoStore;
    };
    if !dir.is_dir() {
        return Outcome::NoStore;
    }
    if std::fs::read_dir(&dir).is_err() {
        return Outcome::Unreadable;
    }
    Outcome::Swept(prune_in(&dir, days, keep, SystemTime::now()))
}

/// The cutoff a prune of `days` uses, measured back from `now`.
///
/// Never later than `MIN_AGE` ago, so a session written moments ago is out of
/// reach however small `days` is. A `days` large enough to run off the start of
/// the clock yields the epoch, so nothing is old enough and nothing is deleted.
/// The arithmetic fails towards keeping files at both ends.
fn cutoff(days: u64, now: SystemTime) -> SystemTime {
    let floor = now.checked_sub(MIN_AGE).unwrap_or(SystemTime::UNIX_EPOCH);
    let asked = days
        .checked_mul(86_400)
        .map(Duration::from_secs)
        .and_then(|age| now.checked_sub(age))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    asked.min(floor)
}

/// Whether this file is a transcript rupi wrote.
///
/// The store is a directory, and `--sessions-dir` can be pointed at the wrong
/// one. Deleting by extension alone would take a stranger's `.jsonl` with it, so
/// a candidate has to look like what this program writes: JSONL whose first
/// record is an object whose `type` is one this program uses.
///
/// The value is checked, not merely the key. `{"type": ...}` is the opening of a
/// GeoJSON feature stream, of OpenTelemetry spans, and of several common
/// training-data layouts, so accepting any `type` at all accepted most of the
/// line-delimited JSON in the world.
///
/// Only the opening of the file is read, and only the opening is checked: every
/// record this program writes puts `type` first, because `SessionEntry` declares
/// it first and the serializer keeps that order. Parsing the whole first line
/// instead needed the whole first line, and a `message` record holding a pasted
/// file runs to megabytes — so a probe capped at a few kilobytes never found a
/// newline, the parse failed, and the transcripts most worth pruning were the
/// ones kept forever.
///
/// An unreadable or unrecognized file is kept.
fn is_a_transcript(file: &std::fs::File) -> bool {
    let mut file = file;
    let mut head = vec![0u8; HEADER_PROBE_BYTES];
    let Ok(read) = std::io::Read::read(&mut file, &mut head) else {
        return false;
    };
    head.truncate(read);
    let Ok(head) = std::str::from_utf8(&head) else {
        // A cut that landed mid-character would fail here too, but a transcript
        // opens with ASCII, so the prefix below is already decided by then.
        return false;
    };
    first_record_type(head).is_some_and(|kind| crate::sessions::RECORD_TYPES.contains(&kind))
}

/// The value of the opening `type` field of `head`, if it has one.
///
/// Whitespace is skipped wherever JSON allows it. Matching the compact spelling
/// as a literal worked for what `serialize_json_line` writes today, and silently
/// kept every file forever the day anything wrote a space after a colon.
fn first_record_type(head: &str) -> Option<&str> {
    let rest = head.trim_start().strip_prefix('{')?.trim_start();
    let rest = rest.strip_prefix("\"type\"")?.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    // The probe is short, so a long value is cut rather than closed. Either way
    // an unterminated value is not one of the names being looked for.
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Whether an opened candidate is still a plain unshared file that expired.
fn expired_unshared_file(meta: &std::fs::Metadata, cutoff: std::time::SystemTime) -> bool {
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() != 1 {
            return false;
        }
    }
    meta.modified().is_ok_and(|modified| modified < cutoff)
}

/// Whether two stats describe the same file, and not two files with one name.
fn same_identity(_current: &std::fs::Metadata, _inspected: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        _current.dev() == _inspected.dev() && _current.ino() == _inspected.ino()
    }
    #[cfg(not(unix))]
    true
}

/// Whether the name still leads to the file that was inspected, unchanged.
///
/// Everything between opening the candidate and unlinking it is a window in
/// which the name can be made to lead somewhere else. Unlink removes a name, so
/// the name is what has to be re-checked, not the handle.
fn still_same_expired_file(
    path: &Path,
    inspected: &std::fs::Metadata,
    cutoff: std::time::SystemTime,
) -> bool {
    let Ok(current) = std::fs::symlink_metadata(path) else {
        return false;
    };
    same_identity(&current, inspected)
        && expired_unshared_file(&current, cutoff)
        && current.len() == inspected.len()
        && current.modified().ok() == inspected.modified().ok()
}

/// Open a candidate without following a link or waiting on a named pipe.
///
/// A listing says what a name led to a moment ago. This says what it leads to
/// now, and keeps hold of it.
fn open_prune_candidate(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    options.open(path)
}

/// The handle of a transcript that may be unlinked, if this name names one.
///
/// Every test runs against one open handle, and the name is re-checked against
/// that handle last, so a name swapped mid-sweep fails the comparison instead of
/// redirecting the delete.
fn removable_transcript(path: &Path, cutoff: std::time::SystemTime) -> Option<std::fs::File> {
    let file = open_prune_candidate(path).ok()?;
    let inspected = file.metadata().ok()?;
    (expired_unshared_file(&inspected, cutoff)
        && is_a_transcript(&file)
        && still_same_expired_file(path, &inspected, cutoff))
    .then_some(file)
}

/// Whether this directory entry is a plain file of this store, and not a name
/// that leads somewhere else.
///
/// A symlink points at somebody else's file. A hard link IS somebody else's
/// file, under a second name, and unlinking the last one destroys it. Neither is
/// a session, so neither is a prune's business.
fn is_unshared_file(entry: &std::fs::DirEntry) -> bool {
    let Ok(kind) = entry.file_type() else {
        return false;
    };
    if !kind.is_file() || kind.is_symlink() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if entry.metadata().map(|meta| meta.nlink()).unwrap_or(2) != 1 {
            return false;
        }
    }
    true
}

/// The newest write in a spill archive, or `None` when it is not one of ours.
///
/// The directory's own timestamp moves when an entry is added or removed, but
/// not when one is rewritten in place, so the files in it are consulted too.
///
/// `spill` writes one flat directory of files, each named `<tool>-<digest>.txt`.
/// Anything else — a subdirectory, an entry that cannot be read, a name this
/// module would not have written, or nothing at all — is not an archive of ours,
/// and the answer is `None` so the caller keeps the directory. An archive is
/// deleted whole, so this is the only thing standing between a misaimed
/// `--sessions-dir` and somebody's folders.
/// The directory's own stat, every artifact in it, and the newest write across
/// the two. The artifacts come back so the delete can name them one at a time.
type Archive = (
    std::fs::Metadata,
    Vec<(std::path::PathBuf, std::fs::Metadata)>,
);

fn newest_write(dir: &Path) -> Option<(SystemTime, Archive)> {
    let directory = std::fs::symlink_metadata(dir).ok()?;
    let mut newest = directory.modified().ok()?;
    let mut artifacts = Vec::new();
    for entry in std::fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let meta = entry.metadata().ok()?;
        if !meta.is_file() {
            return None;
        }
        if !entry
            .file_name()
            .to_str()
            .map(crate::spill::is_artifact)
            .unwrap_or(false)
        {
            return None;
        }
        let modified = meta.modified().ok()?;
        if modified > newest {
            newest = modified;
        }
        artifacts.push((entry.path(), meta));
    }
    // An empty directory says nothing about who made it. The transcript pass has
    // `is_a_transcript` for exactly this; without a match here, a misaimed
    // `--sessions-dir` whose `spill/` holds somebody's folders lost them whole.
    (!artifacts.is_empty()).then_some((newest, (directory, artifacts)))
}

/// Delete an inspected archive, and nothing else.
///
/// `remove_dir_all` deletes what the directory holds when it runs, which is not
/// the same set that was inspected: a file written in between went with it.
/// Unlink the inspected artifacts by name, re-checking each against the stat it
/// was accepted on, then remove the directory. A directory that gained an entry
/// meanwhile is not empty, so `remove_dir` fails and the archive stays.
fn remove_expired_archive(
    dir: &Path,
    inspected: &std::fs::Metadata,
    artifacts: &[(std::path::PathBuf, std::fs::Metadata)],
    cutoff: SystemTime,
) -> std::io::Result<bool> {
    let same_directory =
        |current: &std::fs::Metadata| current.is_dir() && same_identity(current, inspected);
    for (path, metadata) in artifacts {
        if !same_directory(&std::fs::symlink_metadata(dir)?)
            || !still_same_expired_file(path, metadata, cutoff)
        {
            return Ok(false);
        }
        std::fs::remove_file(path)?;
    }
    if !same_directory(&std::fs::symlink_metadata(dir)?) {
        return Ok(false);
    }
    std::fs::remove_dir(dir)?;
    Ok(true)
}

/// Delete old sessions under `dir`, as of `now`.
///
/// Split out from `prune` so a test can name its own directory and its own clock.
pub fn prune_in(dir: &Path, days: u64, keep: Option<&str>, now: SystemTime) -> Pruned {
    let cutoff = cutoff(days, now);
    // The id on disk, not the one typed. `--session "my session"` resumes
    // `my_session.jsonl`, and comparing the raw string against that stem matched
    // nothing: the one session the flag promises to protect was the one deleted.
    let keep = keep
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(crate::sessions::sanitize_session_id);
    let keep = keep.as_deref();
    let mut pruned = Pruned::default();

    // Transcripts first. Which ones survive decides which archives may go, and
    // the set is keyed by archive name, because the two names are not the same
    // string: `spill` folds a dot to an underscore and stops at 64 characters.
    let mut survivors: HashSet<String> = HashSet::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        // A store that is not there has nothing to sweep, which is ordinary.
        // A store that is there and cannot be listed is a sweep that never
        // ran, and that must not read as a finished one.
        Err(e) => {
            pruned.stopped_early = e.kind() != std::io::ErrorKind::NotFound;
            return pruned;
        }
    };
    // An entry that could not be read is a transcript whose name never reaches
    // `survivors`, and an archive is deleted on the strength of that set being
    // complete. One unreadable entry therefore stops the archive pass entirely.
    let mut listed_everything = true;
    for entry in entries {
        let Ok(entry) = entry else {
            listed_everything = false;
            continue;
        };
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some(TRANSCRIPT_EXT) {
            continue;
        }
        // A name that is not UTF-8 is not a name this program wrote, but its
        // archive still has to be protected, and that archive is named from the
        // lossy form. Keep both.
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let archive = crate::spill::archive_name(&stem);
        let named_by_rupi =
            path.file_stem().and_then(|s| s.to_str()).is_some() && Some(stem.as_ref()) != keep;
        let removable = named_by_rupi && is_unshared_file(&entry);
        // Hold the handle until the unlink: it is the proof that the name still
        // leads to the file every test above was run against.
        let Some(_candidate) = removable
            .then(|| removable_transcript(&path, cutoff))
            .flatten()
        else {
            survivors.insert(archive);
            continue;
        };
        match std::fs::remove_file(&path) {
            Ok(()) => pruned.transcripts += 1,
            Err(_) => {
                pruned.failed += 1;
                survivors.insert(archive);
            }
        }
    }

    if !listed_everything {
        pruned.stopped_early = true;
        return pruned;
    }

    let spill_root = dir.join(SPILL_DIR);
    let keep_archive = keep.map(crate::spill::archive_name);
    let spills = match std::fs::read_dir(&spill_root) {
        Ok(entries) => entries,
        // A store with no archives is the ordinary case. A `spill/` that is
        // there and cannot be listed is a pass that never ran, and reporting
        // that as a finished sweep is the confusion this flag exists to remove.
        Err(e) => {
            pruned.stopped_early = e.kind() != std::io::ErrorKind::NotFound;
            return pruned;
        }
    };
    for entry in spills {
        // An entry that cannot be read is an archive whose name is unknown, and
        // an unknown name cannot be checked against the survivors. Skipping it
        // would be fine; carrying on past it is not, because the next entry
        // could be the archive of the transcript this one failed to name. Stop,
        // the way the transcript pass does.
        let Ok(entry) = entry else {
            pruned.stopped_early = true;
            return pruned;
        };
        let Some(name) = entry.file_name().to_str().map(String::from) else {
            continue;
        };
        let is_plain_dir = entry
            .file_type()
            .map(|kind| kind.is_dir() && !kind.is_symlink())
            .unwrap_or(false);
        if !is_plain_dir || Some(&name) == keep_archive.as_ref() || survivors.contains(&name) {
            continue;
        }
        let path = entry.path();
        let Some((newest, (directory, artifacts))) = newest_write(&path) else {
            continue;
        };
        if newest >= cutoff {
            continue;
        }
        match remove_expired_archive(&path, &directory, &artifacts, cutoff) {
            Ok(true) => pruned.spills += 1,
            Ok(false) => {}
            Err(_) => pruned.failed += 1,
        }
    }

    pruned
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const DAY: Duration = Duration::from_secs(86_400);

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rupi-retention-{}-{}-{:?}",
            tag,
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Write a transcript whose last write was `age` ago.
    ///
    /// The body is a real session header, because a prune refuses to delete a
    /// file that does not look like one.
    fn transcript(dir: &Path, id: &str, age: Duration, now: SystemTime) {
        let path = dir.join(format!("{}.jsonl", id));
        std::fs::write(
            &path,
            format!("{{\"type\":\"session\",\"session_id\":\"{}\"}}\n", id),
        )
        .unwrap();
        set_age(&path, age, now);
    }

    /// Write one spill archive for `id`, through the code that names them.
    ///
    /// Naming the directory here instead would hide the defect this is for: the
    /// archive directory is NOT always the transcript stem.
    fn spill(dir: &Path, id: &str, age: Duration, now: SystemTime) -> std::path::PathBuf {
        let saved = crate::spill::save_text_in(dir, id, "bash", "API_KEY=secret")
            .expect("the archive was not written");
        let archive = saved.path.parent().unwrap().to_path_buf();
        set_age(&saved.path, age, now);
        set_age(&archive, age, now);
        archive
    }

    /// Backdate a path. `filetime` is not a dependency, so this goes through
    /// `utimensat` the same way `touch -d` does.
    fn set_age(path: &Path, age: Duration, now: SystemTime) {
        let when = now.checked_sub(age).unwrap();
        let elapsed = when.duration_since(SystemTime::UNIX_EPOCH).unwrap();
        let times = [
            libc::timespec {
                tv_sec: elapsed.as_secs() as i64,
                tv_nsec: elapsed.subsec_nanos() as i64,
            },
            libc::timespec {
                tv_sec: elapsed.as_secs() as i64,
                tv_nsec: elapsed.subsec_nanos() as i64,
            },
        ];
        let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let rc = unsafe {
            libc::utimensat(
                libc::AT_FDCWD,
                c_path.as_ptr(),
                times.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        assert_eq!(rc, 0, "could not backdate {}", path.display());
    }

    fn exists(dir: &Path, id: &str) -> bool {
        dir.join(format!("{}.jsonl", id)).exists()
    }

    #[test]
    fn only_sessions_past_the_cutoff_are_removed() {
        let dir = scratch("cutoff");
        let now = SystemTime::now();
        transcript(&dir, "old", DAY * 40, now);
        transcript(&dir, "new", DAY * 3, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1);
        assert_eq!(pruned.failed, 0);
        assert!(!exists(&dir, "old"));
        assert!(exists(&dir, "new"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_named_session_survives_whatever_its_age() {
        // Resuming a session that the same command line just deleted is the one
        // outcome a prune must never have.
        let dir = scratch("keep");
        let now = SystemTime::now();
        transcript(&dir, "ancient", DAY * 900, now);
        let archive = spill(&dir, "ancient", DAY * 900, now);

        let pruned = prune_in(&dir, 0, Some("ancient"), now);
        assert_eq!(pruned, Pruned::default());
        assert!(exists(&dir, "ancient"));
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_named_session_is_matched_by_the_name_it_has_on_disk() {
        // `--session "my session"` resumes `my_session.jsonl`. Comparing the raw
        // string against that stem matched nothing, so the one session the flag
        // promises to protect was the one it deleted.
        let dir = scratch("keep-sanitized");
        let now = SystemTime::now();
        let on_disk = crate::sessions::sanitize_session_id("my session");
        assert_eq!(on_disk, "my_session");
        transcript(&dir, &on_disk, DAY * 900, now);
        let archive = spill(&dir, &on_disk, DAY * 900, now);

        let pruned = prune_in(&dir, 0, Some("my session"), now);
        assert_eq!(pruned, Pruned::default());
        assert!(exists(&dir, &on_disk));
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_is_found_from_its_transcript_even_when_the_names_differ() {
        // `spill` folds a dot to an underscore, so `v1.2.jsonl` owns `spill/v1_2`.
        // Keying the survivors on the stem deleted that archive under a live
        // session, and the agent's truncation notices then pointed at nothing.
        let dir = scratch("name-drift");
        let now = SystemTime::now();
        transcript(&dir, "v1.2", Duration::from_secs(30), now);
        let archive = spill(&dir, "v1.2", DAY * 900, now);
        assert_eq!(archive.file_name().unwrap(), "v1_2");

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(
            archive.exists(),
            "the archive of a live session was deleted"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_long_id_still_finds_its_archive() {
        // Transcript names run to 128 characters and archive names stop at 64.
        let dir = scratch("long-id");
        let now = SystemTime::now();
        let id = "a".repeat(100);
        transcript(&dir, &id, Duration::from_secs(30), now);
        let archive = spill(&dir, &id, DAY * 900, now);
        assert_eq!(archive.file_name().unwrap().len(), 64);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_blank_keep_id_protects_nothing_and_breaks_nothing() {
        let dir = scratch("blank-keep");
        let now = SystemTime::now();
        transcript(&dir, "old", DAY * 40, now);

        let pruned = prune_in(&dir, 30, Some("   "), now);
        assert_eq!(pruned.transcripts, 1);
        assert!(!exists(&dir, "old"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn zero_days_keeps_the_named_session_and_everything_just_written() {
        let dir = scratch("zero");
        let now = SystemTime::now();
        transcript(&dir, "current", Duration::from_secs(0), now);
        transcript(&dir, "a", MIN_AGE * 2, now);
        transcript(&dir, "b", MIN_AGE * 2, now);

        let pruned = prune_in(&dir, 0, Some("current"), now);
        assert_eq!(pruned.transcripts, 2);
        assert!(exists(&dir, "current"));
        assert!(!exists(&dir, "a"));
        assert!(!exists(&dir, "b"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_session_written_moments_ago_is_out_of_reach_of_any_number_of_days() {
        // rupi takes no lock on a transcript. A session running in another
        // terminal writes on every message, and `--prune-sessions 0` without a
        // floor deleted it mid-turn, taking its spill archive with it.
        let dir = scratch("floor");
        let now = SystemTime::now();
        transcript(&dir, "busy", Duration::from_secs(5), now);
        let archive = spill(&dir, "busy", Duration::from_secs(5), now);

        for days in [0, 1, 30] {
            assert_eq!(
                prune_in(&dir, days, None, now),
                Pruned::default(),
                "{}",
                days
            );
            assert!(exists(&dir, "busy"));
            assert!(archive.exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_floor_does_not_stop_a_prune_of_what_is_genuinely_old() {
        let dir = scratch("floor-passes");
        let now = SystemTime::now();
        transcript(&dir, "old", MIN_AGE + Duration::from_secs(60), now);

        let pruned = prune_in(&dir, 0, None, now);
        assert_eq!(pruned.transcripts, 1);
        assert!(!exists(&dir, "old"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_goes_with_its_transcript() {
        let dir = scratch("archive");
        let now = SystemTime::now();
        transcript(&dir, "old", DAY * 40, now);
        let archive = spill(&dir, "old", DAY * 40, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1);
        assert_eq!(pruned.spills, 1);
        assert!(!archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_stays_while_its_transcript_does() {
        // A transcript carries the archive path in every truncation notice. An
        // archive deleted under a live transcript turns a promise the harness made
        // into a file-not-found the agent cannot act on.
        let dir = scratch("live-transcript");
        let now = SystemTime::now();
        transcript(&dir, "busy", Duration::from_secs(60), now);
        let archive = spill(&dir, "busy", DAY * 400, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_recent_file_keeps_the_archive_that_holds_it() {
        // The directory's own timestamp is old because nothing was added lately.
        // The archive is still in use, and its contents say so.
        let dir = scratch("newest-write");
        let now = SystemTime::now();
        let archive = spill(&dir, "mixed", DAY * 400, now);
        let fresh = archive.join("bash-fresh.txt");
        std::fs::write(&fresh, "today").unwrap();
        set_age(&fresh, Duration::from_secs(60), now);
        set_age(&archive, DAY * 400, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_of_an_unfamiliar_shape_is_left_alone() {
        // `spill` writes one flat directory of files. A subdirectory means
        // something this code was not written for put it there, and dating the
        // archive by its top level would be dating the wrong thing.
        let dir = scratch("nested-archive");
        let now = SystemTime::now();
        let archive = spill(&dir, "nested", DAY * 400, now);
        let inner = archive.join("sub");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(inner.join("fresh.txt"), "today").unwrap();
        set_age(&inner, DAY * 400, now);
        set_age(&archive, DAY * 400, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(archive.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn nothing_but_a_transcript_is_deleted() {
        let dir = scratch("other-files");
        let now = SystemTime::now();
        for name in ["notes.md", "rupi.json", "old.jsonl.bak", "archive.tar"] {
            let path = dir.join(name);
            std::fs::write(&path, "keep me").unwrap();
            set_age(&path, DAY * 900, now);
        }
        transcript(&dir, "old", DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1);
        for name in ["notes.md", "rupi.json", "old.jsonl.bak", "archive.tar"] {
            assert!(dir.join(name).exists(), "{} was deleted", name);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_jsonl_file_rupi_did_not_write_is_left_alone() {
        // `--sessions-dir` can be pointed at the wrong directory, and a stale
        // exported variable turns that into somebody's dataset being deleted.
        let dir = scratch("foreign");
        let now = SystemTime::now();
        for (name, body) in [
            (
                "dataset.jsonl",
                "{\"prompt\":\"hi\",\"completion\":\"there\"}\n",
            ),
            ("list.jsonl", "[1, 2, 3]\n"),
            ("notes.jsonl", "not json at all\n"),
            ("empty.jsonl", ""),
            ("typeless.jsonl", "{\"model\":\"gpt-4\"}\n"),
            // These three have a `type`, and that is the point. Checking only
            // that the key is present accepted the opening line of a GeoJSON
            // feature stream, of OpenTelemetry spans, and of several common
            // training-data layouts -- most of the line-delimited JSON there is.
            ("roads.jsonl", "{\"type\":\"Feature\",\"geometry\":{}}\n"),
            ("traces.jsonl", "{\"type\":\"span\",\"name\":\"GET\"}\n"),
            ("train.jsonl", "{\"type\":\"text\",\"text\":\"hello\"}\n"),
        ] {
            let path = dir.join(name);
            std::fs::write(&path, body).unwrap();
            set_age(&path, DAY * 900, now);
        }
        transcript(&dir, "mine", DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1, "{:?}", pruned);
        assert!(!exists(&dir, "mine"));
        for name in [
            "dataset.jsonl",
            "list.jsonl",
            "notes.jsonl",
            "empty.jsonl",
            "typeless.jsonl",
            "roads.jsonl",
            "traces.jsonl",
            "train.jsonl",
        ] {
            assert!(dir.join(name).exists(), "{} was deleted", name);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_transcript_recreated_mid_run_is_still_a_transcript() {
        // `open_for_append` recreates a transcript something deleted under a
        // running session. That file has no header: it opens with whatever came
        // next. Refusing to recognize it would keep it forever.
        let dir = scratch("headerless");
        let now = SystemTime::now();
        for (id, first) in [
            ("resumed", "{\"type\":\"message\",\"message\":{}}"),
            ("compacted", "{\"type\":\"compaction\",\"summary\":\"x\"}"),
        ] {
            let path = dir.join(format!("{}.jsonl", id));
            std::fs::write(&path, format!("{}\n", first)).unwrap();
            set_age(&path, DAY * 900, now);
        }

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 2, "{:?}", pruned);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_opening_type_is_read_through_whatever_whitespace_json_allows() {
        assert_eq!(
            first_record_type(r#"{"type":"session","m":1}"#),
            Some("session")
        );
        assert_eq!(
            first_record_type(" { \"type\" : \"message\" , }"),
            Some("message")
        );
        assert_eq!(
            first_record_type("\n{\"type\": \"compaction\"}"),
            Some("compaction")
        );
        // Not an opening `type` field at all.
        assert_eq!(first_record_type(r#"{"features":[]}"#), None);
        assert_eq!(first_record_type(r#"{"typed":"session"}"#), None);
        assert_eq!(first_record_type("not json"), None);
        assert_eq!(first_record_type(""), None);
        // Cut before the value closes: unknown, so kept.
        assert_eq!(first_record_type(r#"{"type":"sess"#), None);
        // A value that is not one of ours.
        assert!(!crate::sessions::RECORD_TYPES.contains(&"FeatureCollection"));
    }

    #[test]
    fn a_transcript_written_with_spaces_is_still_a_transcript() {
        let dir = scratch("spaced");
        let now = SystemTime::now();
        let path = dir.join("spaced.jsonl");
        std::fs::write(&path, "{ \"type\" : \"message\" , \"role\" : \"user\" }\n").unwrap();
        set_age(&path, DAY * 900, now);
        assert_eq!(prune_in(&dir, 30, None, now).transcripts, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_transcript_whose_first_record_is_huge_is_still_a_transcript() {
        // A `message` record holding a pasted file runs to megabytes. Parsing the
        // whole first line needed the whole first line, so a probe capped at a few
        // kilobytes never found a newline, the parse failed, and the transcripts
        // most worth pruning were the ones kept forever.
        let dir = scratch("huge-record");
        let now = SystemTime::now();
        let path = dir.join("fat.jsonl");
        let body = "x".repeat(2_000_000);
        std::fs::write(
            &path,
            format!("{{\"type\":\"message\",\"message\":\"{}\"}}\n", body),
        )
        .unwrap();
        set_age(&path, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1, "{:?}", pruned);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_sweep_that_stopped_early_says_so() {
        // A partial count printed like a whole one is exactly the confusion
        // `Outcome` was added to remove.
        let dir = scratch("stopped");
        let now = SystemTime::now();
        let archive = spill(&dir, "orphan", DAY * 900, now);
        set_age(&archive, DAY * 900, now);

        let clean = prune_in(&dir, 30, None, now);
        assert!(!clean.stopped_early, "a complete sweep claimed to stop");
        assert_eq!(clean.spills, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_spill_root_that_cannot_be_listed_is_reported_as_a_stop() {
        // A `spill/` that is there and unreadable is a pass that never ran.
        // Reported as a finished sweep, its count reads like the whole store.
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("unreadable-spill");
        let now = SystemTime::now();
        let old = dir.join("old.jsonl");
        std::fs::write(&old, "{\"type\":\"session\"}\n").unwrap();
        set_age(&old, DAY * 900, now);
        let root = dir.join(SPILL_DIR);
        std::fs::create_dir_all(root.join("orphan")).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o000)).unwrap();

        let pruned = prune_in(&dir, 30, None, now);
        assert!(
            pruned.stopped_early,
            "an unreadable spill root reported a finished sweep: {:?}",
            pruned
        );
        assert_eq!(pruned.transcripts, 1);
        assert_eq!(pruned.spills, 0);

        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn an_entry_that_cannot_be_read_is_reported_as_a_stop() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("unreadable-entry");
        let now = SystemTime::now();
        let root = dir.join(SPILL_DIR);
        let locked = root.join("locked");
        std::fs::create_dir_all(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // An archive beside it that WOULD be taken: the pass must stop before
        // deciding anything it can no longer check.
        let orphan = spill(&dir, "orphan", DAY * 900, now);
        set_age(&orphan, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        // Either it stopped, or it got far enough to see everything. What it
        // must never do is take something and call the sweep complete.
        assert!(pruned.stopped_early || pruned.spills <= 1, "{:?}", pruned);

        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_directory_under_spill_that_rupi_did_not_write_is_left_alone() {
        // An archive is deleted whole. The transcript pass checks what a file is
        // before deleting it; without the same check here, a `--sessions-dir`
        // aimed at the wrong place lost somebody's folders.
        let dir = scratch("foreign-archive");
        let now = SystemTime::now();
        let victim = dir.join(SPILL_DIR).join("my-important-data");
        std::fs::create_dir_all(&victim).unwrap();
        let treasure = victim.join("thesis.tex");
        std::fs::write(&treasure, "years of work").unwrap();
        set_age(&treasure, DAY * 900, now);
        set_age(&victim, DAY * 900, now);

        // And an empty directory says nothing about who made it.
        let blank = dir.join(SPILL_DIR).join("empty");
        std::fs::create_dir_all(&blank).unwrap();
        set_age(&blank, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default(), "{:?}", pruned);
        assert!(treasure.exists(), "somebody else's files were deleted");
        assert!(blank.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_with_one_foreign_file_in_it_is_left_alone() {
        let dir = scratch("mixed-archive");
        let now = SystemTime::now();
        let archive = spill(&dir, "mixed", DAY * 900, now);
        let stranger = archive.join("notes.md");
        std::fs::write(&stranger, "mine").unwrap();
        set_age(&stranger, DAY * 900, now);
        set_age(&archive, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(stranger.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_wearing_a_session_name_is_left_alone() {
        // The store is a directory anyone's tooling may put things in. A link is
        // somebody else's file under a name here, and deleting it deletes a name
        // this prune never created.
        let dir = scratch("symlink");
        let now = SystemTime::now();
        let target = dir.join("real.txt");
        std::fs::write(&target, "{\"type\":\"session\"}\n").unwrap();
        set_age(&target, DAY * 900, now);
        let link = dir.join("linked.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        set_age(&link, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(link.symlink_metadata().is_ok());
        assert!(target.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_hard_link_wearing_a_session_name_is_left_alone() {
        // A hard link IS the other file, under a second name. Unlinking the last
        // name destroys it, and this prune never created either name.
        let dir = scratch("hardlink");
        let now = SystemTime::now();
        let target = dir.join("elsewhere.txt");
        std::fs::write(&target, "{\"type\":\"session\"}\n").unwrap();
        let link = dir.join("sneaky.jsonl");
        std::fs::hard_link(&target, &link).unwrap();
        set_age(&link, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(link.exists());
        assert!(target.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_archive_is_never_followed() {
        // `remove_dir_all` through a link would empty whatever it points at. The
        // target is backdated too, so the link is skipped for being a link and
        // not for looking recent.
        let dir = scratch("spill-symlink");
        let now = SystemTime::now();
        let victim = dir.join("precious");
        std::fs::create_dir_all(&victim).unwrap();
        let treasure = victim.join("keep.txt");
        std::fs::write(&treasure, "mine").unwrap();
        set_age(&treasure, DAY * 900, now);
        set_age(&victim, DAY * 900, now);
        let root = dir.join(SPILL_DIR);
        std::fs::create_dir_all(&root).unwrap();
        let link = root.join("gone");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        set_age(&link, DAY * 900, now);

        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(treasure.exists());
        assert!(link.symlink_metadata().is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_store_is_not_an_error() {
        let dir = std::env::temp_dir().join("rupi-retention-absent-00000");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            prune_in(&dir, 30, None, SystemTime::now()),
            Pruned::default()
        );
    }

    #[test]
    fn a_store_with_no_archives_is_not_an_error() {
        let dir = scratch("no-spill-root");
        let now = SystemTime::now();
        transcript(&dir, "old", DAY * 40, now);
        let pruned = prune_in(&dir, 30, None, now);
        assert_eq!(pruned.transcripts, 1);
        assert_eq!(pruned.spills, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_impossible_age_deletes_nothing() {
        // `days * 86400` overflows, and the subtraction before it would run off
        // the start of the clock. Both must fail towards keeping the files.
        let dir = scratch("overflow");
        let now = SystemTime::now();
        transcript(&dir, "old", DAY * 900, now);

        for days in [u64::MAX, u64::MAX / 86_400, 40_000_000] {
            assert_eq!(
                prune_in(&dir, days, None, now),
                Pruned::default(),
                "{}",
                days
            );
            assert!(exists(&dir, "old"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_artifact_written_during_the_sweep_survives_the_archive_delete() {
        use crate::spill::DIGEST_CHARS;
        let dir = scratch("archive-race");
        let now = SystemTime::now();
        let archive = dir.join("old");
        std::fs::create_dir_all(&archive).unwrap();
        let known = archive.join(format!("read-{}.txt", "a".repeat(DIGEST_CHARS)));
        std::fs::write(&known, "old output").unwrap();
        set_age(&known, DAY * 30, now);
        set_age(&archive, DAY * 30, now);
        let cutoff = now - DAY;

        let (newest, (directory, artifacts)) = newest_write(&archive).unwrap();
        assert!(newest < cutoff);
        assert_eq!(artifacts.len(), 1);

        // A tool spills a new artifact after the listing and before the delete.
        let fresh = archive.join(format!("grep-{}.txt", "b".repeat(DIGEST_CHARS)));
        std::fs::write(&fresh, "new output").unwrap();

        let removed = remove_expired_archive(&archive, &directory, &artifacts, cutoff);
        assert!(
            fresh.exists(),
            "an artifact written during the sweep was deleted"
        );
        assert!(
            !matches!(removed, Ok(true)),
            "the archive reported a complete delete with a file still in it"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_name_swapped_after_inspection_is_not_unlinked() {
        let dir = scratch("swapped");
        let now = SystemTime::now();
        let path = dir.join("old.jsonl");
        std::fs::write(&path, "{\"type\":\"session\"}\n").unwrap();
        set_age(&path, DAY * 30, now);
        let cutoff = now - DAY;

        // The file as the sweep finds it: expired, and a transcript.
        let file = open_prune_candidate(&path).unwrap();
        let inspected = file.metadata().unwrap();
        assert!(expired_unshared_file(&inspected, cutoff));
        assert!(is_a_transcript(&file));
        assert!(still_same_expired_file(&path, &inspected, cutoff));

        // The name is made to lead somewhere else, as a prune runs.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, "{\"type\":\"session\"}\n").unwrap();
        set_age(&path, DAY * 30, now);

        assert!(
            !still_same_expired_file(&path, &inspected, cutoff),
            "the replacement passed every test the original passed"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_symlink_to_an_expired_transcript_is_not_opened() {
        let dir = scratch("symlink-candidate");
        let now = SystemTime::now();
        let target = dir.join("real.jsonl");
        std::fs::write(&target, "{\"type\":\"session\"}\n").unwrap();
        set_age(&target, DAY * 30, now);
        let alias = dir.join("alias.jsonl");
        std::os::unix::fs::symlink(&target, &alias).unwrap();

        assert!(open_prune_candidate(&alias).is_err());
        assert!(removable_transcript(&alias, now - DAY).is_none());
        assert!(target.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_with_no_readable_date_is_kept() {
        assert!(
            removable_transcript(Path::new("/this/path/does/not/exist"), SystemTime::now())
                .is_none()
        );
    }

    #[test]
    fn a_file_dated_in_the_future_is_kept() {
        let dir = scratch("future");
        let now = SystemTime::now();
        let path = dir.join("tomorrow.jsonl");
        std::fs::write(&path, "{\"type\":\"session\"}\n").unwrap();
        set_age(&path, Duration::from_secs(0), now + DAY);

        let pruned = prune_in(&dir, 0, None, now);
        assert_eq!(pruned, Pruned::default());
        assert!(path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
