//! Opencode mode starts with no key named anywhere.
//!
//! Opencode v2 hands out no static key to paste. `{"opencode": true}` is the
//! whole configuration, and rupi asks opencode for the token. This drives the
//! real binary, because the bug this guards against lives in the seam between
//! config loading and key resolution: opencode mode used to be signalled by a
//! key being present, so a config without one fell through to the generic
//! "Missing API key" path and never reached the gateway.

use std::process::Command;

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rupi-ocauth-{}-{}-{:?}",
        tag,
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("home/.config")).unwrap();
    std::fs::create_dir_all(dir.join("store")).unwrap();
    dir
}

/// Run rupi under its own HOME, with `config` as the whole config file.
///
/// `PATH` is emptied so `opencode auth export` cannot be found: the credential
/// then comes from nowhere, which is the branch under test. A real opencode on
/// the path would answer with the tester's own account.
fn run(dir: &std::path::Path, config: &str, extra: &[&str]) -> String {
    std::fs::write(dir.join("home/.config/rupi.json"), config).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .env_clear()
        .env("HOME", dir.join("home"))
        .env("PATH", "")
        .env_remove("RUPI_PRUNE_SESSIONS")
        .arg("--sessions-dir")
        .arg(dir.join("store"))
        .args(extra)
        .arg("-p")
        .arg("hello")
        .output()
        .expect("rupi did not start");
    String::from_utf8_lossy(&output.stderr).to_string()
}

#[test]
fn opencode_mode_without_a_key_names_the_command_that_signs_in() {
    let dir = scratch("nokey");
    let stderr = run(&dir, r#"{"opencode": true}"#, &[]);
    let _ = std::fs::remove_dir_all(&dir);

    // Not the generic missing-key message: this config is complete, and the
    // thing to do about it is sign in to opencode.
    assert!(
        stderr.contains("opencode auth login"),
        "the message did not name the sign-in command: {}",
        stderr
    );
}

#[test]
fn an_explicit_key_still_reaches_the_gateway() {
    let dir = scratch("key");
    // A key named in the file is used as it stands, with no opencode involved.
    // The request fails, which is fine: that it was attempted is the point.
    let stderr = run(&dir, r#"{"opencode_api_key": "oc_not_real"}"#, &[]);
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        !stderr.contains("Missing API key") && !stderr.contains("opencode auth login"),
        "an explicit key was not used: {}",
        stderr
    );
}

#[test]
fn a_plain_config_is_unaffected() {
    let dir = scratch("plain");
    let stderr = run(
        &dir,
        r#"{"base_url":"http://127.0.0.1:1/v1","api_key":"k","model_tag":"m"}"#,
        &[],
    );
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        !stderr.contains("opencode"),
        "a config that never mentions opencode got an opencode message: {}",
        stderr
    );
}
