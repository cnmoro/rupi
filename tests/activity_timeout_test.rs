//! A command is stopped for being idle, not for taking long.
//!
//! The limit used to be a wall clock: a command died at the limit whatever it was
//! doing, so a build, a test run or a download that honestly needed longer was cut
//! off mid-work and the model was told it had "timed out". These tests hold the
//! replacement to both halves of its promise — a working command is never
//! interrupted, and a command doing nothing still dies on time.
//!
//! In their own binary because the limits are process-wide settings. Sharing a
//! process with the rest of the suite would let a two-second hard ceiling, set
//! here, kill somebody else's command.

use rupi::tools::{execute_tool_async, ToolCall, ToolContext};

/// The limits are one setting for the whole process, so these tests take turns.
fn turn() -> &'static tokio::sync::Mutex<()> {
    static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    &TURN
}

fn bash(command: &str, timeout: u64) -> ToolCall {
    ToolCall {
        id: "call_bash".to_string(),
        name: "bash".to_string(),
        arguments: serde_json::json!({ "command": command, "timeout": timeout }),
        raw_arguments: None,
    }
}

/// Keep this binary's sessions out of the real store.
fn quiet_sessions() {
    static DIR: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("rupi-activity-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        rupi::sessions::set_sessions_dir(dir);
    });
}

async fn run(command: &str, timeout: u64) -> String {
    quiet_sessions();
    execute_tool_async(bash(command, timeout), ToolContext::new(), None).await
}

/// Burn CPU for `seconds` and print nothing at all until the end.
///
/// The shape of a compile or a test run as the watcher sees it: no output for
/// minutes, and plainly alive the whole time.
fn silent_work(seconds: u64) -> String {
    format!(
        "end=$(( $(date +%s) + {} )); while [ $(date +%s) -lt $end ]; do :; done; echo finished",
        seconds
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_works_without_printing_outlives_the_limit() {
    let _turn = turn().lock().await;
    // Five seconds of work under a two-second limit. On a wall clock this is a
    // timeout; on an inactivity clock it is an ordinary command.
    let result = run(&silent_work(5), 2).await;
    assert!(
        result.contains("finished"),
        "the command was cut off while it was working: {}",
        result
    );
    assert!(
        !result.contains("timed out"),
        "a working command was reported as a timeout: {}",
        result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_prints_slowly_outlives_the_limit() {
    let _turn = turn().lock().await;
    // The half of the signal that needs no `/proc`: each line resets the clock,
    // and no single gap reaches the limit.
    let result = run("for i in 1 2 3 4 5; do echo line $i; sleep 1; done", 3).await;
    assert!(
        result.contains("line 5"),
        "a command printing once a second was cut off: {}",
        result
    );
    assert!(
        !result.contains("timed out"),
        "a printing command was reported as a timeout: {}",
        result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_does_nothing_is_still_killed() {
    let _turn = turn().lock().await;
    // The safeguard. A sleep spends no CPU and moves no bytes, so there is
    // nothing to mistake for work.
    let started = std::time::Instant::now();
    let result = run("sleep 60", 2).await;
    assert!(
        result.contains("timed out after 2s"),
        "an idle command was not stopped: {}",
        result
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(30),
        "an idle command took {:?} to be stopped",
        started.elapsed()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hard_limit_stops_a_command_that_is_never_idle() {
    let _turn = turn().lock().await;
    // The one case inactivity cannot catch: a command that always has something
    // to say and never finishes saying it.
    rupi::tools::set_bash_hard_timeout(2);
    let result = run("while true; do echo busy; sleep 0.1; done", 30).await;
    rupi::tools::set_bash_hard_timeout(0);
    assert!(
        result.contains("hard limit of 2s"),
        "an endless command ran past its ceiling: {}",
        result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn there_is_no_ceiling_unless_one_is_asked_for() {
    let _turn = turn().lock().await;
    // Off by default. With a ceiling in place this command dies; without one it
    // runs as long as it keeps working.
    assert_eq!(rupi::tools::bash_hard_timeout(), None);
    let result = run("for i in 1 2 3 4 5 6; do echo tick; sleep 0.5; done", 2).await;
    assert!(
        result.contains("tick"),
        "a chatty command was stopped with no ceiling set: {}",
        result
    );
    assert!(
        !result.contains("timed out"),
        "a chatty command was stopped with no ceiling set: {}",
        result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_command_says_it_is_still_alive() {
    let _turn = turn().lock().await;
    quiet_sessions();
    // Without this a command may now be silent for an hour, and the terminal
    // cannot tell that from an agent that has hung.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let context = ToolContext::new();
    *context.updates.lock().unwrap() = Some(tx);
    let result = execute_tool_async(bash("sleep 5", 8), context, None).await;
    assert!(!result.contains("timed out"), "{}", result);

    let mut said_alive = Vec::new();
    while let Ok(event) = rx.try_recv() {
        if let rupi::rpc::types::AgentEvent::ToolExecutionUpdate { stream, chunk, .. } = event {
            if stream == rupi::tools::BASH_STATUS_STREAM {
                said_alive.push(chunk);
            }
        }
    }
    assert!(
        !said_alive.is_empty(),
        "a command that printed nothing for five seconds reported nothing"
    );
    assert!(
        said_alive[0].contains("running") && said_alive[0].contains("quiet"),
        "the report does not say what it is reporting: {:?}",
        said_alive
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_prints_also_says_it_is_alive() {
    let _turn = turn().lock().await;
    quiet_sessions();
    // Output was taken as proof of life on its own. It is not, because nothing
    // prints it: a command's stdout reaches the event stream and the result,
    // and the terminal shows nothing between `[Tool: bash ...]` and
    // `[bash completed]`. A loud build looked exactly as dead as a silent one.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let context = ToolContext::new();
    *context.updates.lock().unwrap() = Some(tx);
    let _ = execute_tool_async(
        bash("for i in $(seq 1 12); do echo tick; sleep 0.5; done", 8),
        context,
        None,
    )
    .await;

    let mut said_alive = Vec::new();
    while let Ok(event) = rx.try_recv() {
        if let rupi::rpc::types::AgentEvent::ToolExecutionUpdate { stream, chunk, .. } = event {
            if stream == rupi::tools::BASH_STATUS_STREAM {
                said_alive.push(chunk);
            }
        }
    }
    assert!(
        !said_alive.is_empty(),
        "a command printing for six seconds never said it was alive"
    );
    // And it says how much it has produced, which is the difference between
    // "still running" and "still running and getting somewhere".
    assert!(
        said_alive
            .iter()
            .any(|said| said.contains("B out,") || said.contains("nothing out,")),
        "the report does not say what the command has produced: {:?}",
        said_alive
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fused_command_gets_the_same_clock() {
    let _turn = turn().lock().await;
    quiet_sessions();
    // `then_run` builds a bash call of its own. A limit that applied to one and
    // not the other would cut off exactly the check the model fused in to avoid
    // spending a turn on.
    let dir = std::env::temp_dir().join(format!("rupi-fused-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("written.txt");
    let call = ToolCall {
        id: "call_write".to_string(),
        name: "write".to_string(),
        arguments: serde_json::json!({
            "file_path": file.display().to_string(),
            "content": "x\n",
            "then_run": { "command": silent_work(4), "timeout": 2 },
        }),
        raw_arguments: None,
    };
    let result = execute_tool_async(call, ToolContext::new(), None).await;
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        result.contains("finished"),
        "a fused command was cut off while it was working: {}",
        result
    );
    assert!(
        !result.contains("timed out"),
        "a fused command was reported as a timeout: {}",
        result
    );
}
