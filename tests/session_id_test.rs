//! A session id that needs cleaning survives a round trip.
//!
//! A session id becomes a file name through one function, which keeps only ASCII
//! letters, digits, dashes, dots and underscores. The lookup used to join the raw
//! string instead, so `--session "my session"` never found the `my_session.jsonl`
//! it had written, read the miss as "start this session", and the header write --
//! which opens with `truncate` -- deleted the transcript it was asked to resume.
//!
//! Driven through the real binary, because the bug lived in the seam between two
//! functions and either one on its own looks right.

use std::process::Command;

/// Run rupi against `store`, with a provider that is not there.
///
/// The request fails, which is fine: the transcript is opened, the prompt is
//  persisted, and that is what is under test.
fn run(store: &std::path::Path, id: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--sessions-dir")
        .arg(store)
        .arg("--session")
        .arg(id)
        .arg("-p")
        .arg("hello")
        .env("RUPI_API_KEY", "unused")
        .env("RUPI_BASE_URL", "http://127.0.0.1:1")
        .env("RUPI_MODEL", "mock")
        .env_remove("RUPI_PRUNE_SESSIONS")
        .output()
        .expect("rupi did not start");
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn lines(path: &std::path::Path) -> usize {
    std::fs::read_to_string(path).unwrap().lines().count()
}

#[test]
fn a_session_whose_name_needed_cleaning_resumes_instead_of_being_erased() {
    let store = std::env::temp_dir().join(format!("rupi-session-id-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&store);
    std::fs::create_dir_all(&store).unwrap();

    for (raw, on_disk) in [
        ("my session", "my_session"),
        ("release.", "release"),
        ("feature/foo", "feature_foo"),
        ("plain-ok", "plain-ok"),
    ] {
        let path = store.join(format!("{}.jsonl", on_disk));

        let first = run(&store, raw);
        assert!(
            first.contains("starting session"),
            "{:?} did not start a session: {}",
            raw,
            first
        );
        assert!(path.exists(), "{:?} wrote no {}", raw, path.display());
        let after_first = lines(&path);
        assert!(after_first >= 2, "{:?} wrote {} lines", raw, after_first);

        let second = run(&store, raw);
        assert!(
            !second.contains("starting session"),
            "{:?} started a second session instead of resuming: {}",
            raw,
            second
        );
        let after_second = lines(&path);
        assert!(
            after_second > after_first,
            "{:?} lost its history: {} lines became {}",
            raw,
            after_first,
            after_second
        );

        // One file per id, whatever the spelling. A second path would mean the
        // two halves still disagree.
        let written: Vec<_> = std::fs::read_dir(&store)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .collect();
        assert_eq!(written.len(), 1, "{:?} produced {:?}", raw, written);
        std::fs::remove_file(&path).unwrap();
    }
    let _ = std::fs::remove_dir_all(&store);
}
