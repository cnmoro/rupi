//! The RPC reader survives a line it cannot decode.
//!
//! Requests arrive as one JSON object per line. The reader used to decode the
//! line and the stream together: `read_line` fails on a byte that is not UTF-8,
//! the loop read that as the end of the stream, and one stray byte ended the
//! session. Every later request on that connection went unanswered.
//!
//! Framing and decoding are now separate steps. A line that does not decode is
//! one malformed request, answered with a parse error, and the session goes on.
//!
//! Driven through the real binary, because the bug lived in the read loop.

use std::io::Write;
use std::process::{Command, Stdio};

/// Feed `input` to `rupi --rpc` and collect what it writes to stdout.
fn rpc(store: &std::path::Path, input: &[u8]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--rpc")
        .arg("--sessions-dir")
        .arg(store)
        .env("RUPI_API_KEY", "unused")
        .env("RUPI_BASE_URL", "http://127.0.0.1:1")
        .env("RUPI_MODEL", "mock")
        .env_remove("RUPI_PRUNE_SESSIONS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("rupi did not start");
    child.stdin.take().unwrap().write_all(input).unwrap();
    let output = child.wait_with_output().expect("rupi did not finish");
    String::from_utf8_lossy(&output.stdout).to_string()
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rupi-rpc-{}-{}-{:?}",
        tag,
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_line_that_is_not_utf8_does_not_end_the_session() {
    let store = scratch("badbyte");
    // One undecodable line, then an ordinary request on the same connection.
    let out = rpc(
        &store,
        b"{\"type\":\"ping\",\"id\":\"bad\xff\"}\n{\"type\":\"ping\",\"id\":\"second\"}\n",
    );
    let _ = std::fs::remove_dir_all(&store);

    assert!(
        out.contains("\"success\":false"),
        "the undecodable line was not answered: {:?}",
        out
    );
    assert!(
        out.contains("\"id\":\"second\""),
        "the request after the undecodable line went unanswered: {:?}",
        out
    );
}

#[test]
fn a_request_is_answered_when_stdin_closes_behind_it() {
    let store = scratch("eof");
    // Stdin reaches EOF with the answer still on its way to the writer.
    let out = rpc(&store, b"{\"type\":\"ping\",\"id\":\"only\"}\n");
    let _ = std::fs::remove_dir_all(&store);

    assert!(
        out.contains("\"id\":\"only\""),
        "the queued response was dropped at EOF: {:?}",
        out
    );
}
