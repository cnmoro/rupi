//! Tool calls that only read run at the same time.
//!
//! A response that asks for four files asks four independent questions. Answering
//! them one after another spends four waits on work that does not depend on
//! itself. These tests cover both halves of that change: the batch really is
//! concurrent, and the transcript it writes is the one a serial run would have
//! written.

use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::mpsc;

use rupi::agent::session::{AgentSession, Message};
use rupi::provider::{ChatProvider, StreamEvent, StreamResult};
use rupi::rpc::types::{AgentEvent, ModelInfo};
use rupi::tools::ToolCall;

/// Calls of one batch that may wait on a tool worker at the same time.
///
/// Mirrors `MAX_CALLS_IN_FLIGHT` in the session. Kept here as a number the test
/// reasons with, not as a value read from the code under test.
const MAX_IN_FLIGHT: usize = 3;

/// One shared sessions directory for this test binary.
fn test_sessions_dir() -> std::path::PathBuf {
    static DIR: OnceLock<std::path::PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("rupi-parallel-tests-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        rupi::sessions::set_sessions_dir(dir.clone());
        dir
    })
    .clone()
}

/// A provider that asks for one scripted round of tool calls, then stops.
struct ScriptedProvider {
    calls: Vec<ToolCall>,
    turns_taken: Mutex<usize>,
}

impl ScriptedProvider {
    fn new(calls: Vec<ToolCall>) -> Self {
        ScriptedProvider {
            calls,
            turns_taken: Mutex::new(0),
        }
    }
}

#[async_trait]
impl ChatProvider for ScriptedProvider {
    async fn stream_chat(
        &self,
        _model: &str,
        _messages: &[Message],
        _reasoning_effort: Option<&str>,
        _signal: tokio::sync::watch::Receiver<bool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, rupi::error::AgentError> {
        let turn = {
            let mut taken = self.turns_taken.lock().unwrap();
            *taken += 1;
            *taken
        };
        let (tx, rx) = mpsc::channel(8);
        let event = if turn == 1 {
            StreamEvent::ToolCalls {
                calls: self.calls.clone(),
                content: String::new(),
                input_tokens: 100,
                output_tokens: 10,
                cost: None,
                finish_reason: Some("tool_calls".to_string()),
                reasoning_content: String::new(),
            }
        } else {
            StreamEvent::Done(StreamResult {
                content: "done".to_string(),
                input_tokens: 100,
                output_tokens: 10,
                cost: None,
                reasoning_content: String::new(),
            })
        };
        tx.send(event).await.ok();
        Ok(rx)
    }

    async fn complete(
        &self,
        _model: &str,
        _messages: &[Message],
    ) -> Result<String, rupi::error::AgentError> {
        Ok("NO".to_string())
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            provider: "mock".to_string(),
            id: "mock".to_string(),
            context_window: 200_000,
            reasoning: false,
        }
    }
}

fn session_with(calls: Vec<ToolCall>) -> AgentSession {
    let dir = test_sessions_dir();
    AgentSession::new(
        Arc::new(ScriptedProvider::new(calls)) as Arc<dyn ChatProvider>,
        "mock".to_string(),
        200_000,
        dir.to_string_lossy().to_string(),
        Vec::new(),
        Vec::new(),
    )
}

async fn run_prompt(session: &AgentSession, prompt: &str) {
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let _ = session.prompt(prompt, tx).await;
    let _ = drain.await;
}

fn read_call(id: &str, path: &std::path::Path) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        name: "read".to_string(),
        arguments: serde_json::json!({ "file_path": path.display().to_string() }),
        raw_arguments: None,
    }
}

/// The four tool workers are one pool for the whole process, so these tests take
/// turns. Run together, a batch of reads in one test holds workers the timing
/// test is measuring, and the measurement becomes a measurement of the suite.
fn turn() -> &'static tokio::sync::Mutex<()> {
    static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    &TURN
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rupi-parallel-{}-{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Every tool result in the transcript, in the order it was stored.
async fn tool_results(session: &AgentSession) -> Vec<(String, String)> {
    session
        .messages()
        .await
        .into_iter()
        .filter(|m| m.role == "tool")
        .map(|m| (m.tool_call_id.unwrap_or_default(), m.content))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_batch_answers_in_the_order_it_was_asked() {
    let _turn = turn().lock().await;
    // The results arrive in whatever order the filesystem hands them back. What
    // the transcript records must be the order the model asked in, because a tool
    // result is matched to its call by id and read in sequence by the model.
    let dir = scratch("order");
    let mut calls = Vec::new();
    for n in 0..6 {
        let path = dir.join(format!("file{}.txt", n));
        // Descending size, so the call asked for first is the one that takes
        // longest to answer. One write: `fs::write` truncates, so a second call
        // to it would throw the padding away and leave every read instant.
        std::fs::write(
            &path,
            format!("marker-{}\n{}", n, "x\n".repeat((6 - n) * 5_000)),
        )
        .unwrap();
        calls.push(read_call(&format!("call-{}", n), &path));
    }

    let session = session_with(calls);
    run_prompt(&session, "read them all").await;

    let results = tool_results(&session).await;
    assert_eq!(results.len(), 6, "{:?}", results);
    for (n, (id, content)) in results.iter().enumerate() {
        assert_eq!(id, &format!("call-{}", n), "results came back out of order");
        assert!(
            content.contains(&format!("marker-{}", n)),
            "result {} held the wrong file: {}",
            n,
            content
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_writing_call_still_separates_the_reads_around_it() {
    let _turn = turn().lock().await;
    // An end-to-end check that the barrier is wired up: the plan itself is
    // covered by `plan_tool_batches`'s own tests, which is where a missing break
    // is caught. This one would pass most of the time with the barrier removed,
    // because a `read` usually beats an `edit` of the same file. It is here to
    // catch the batch being applied to the wrong calls at all.
    let dir = scratch("barrier");
    let path = dir.join("subject.txt");
    std::fs::write(&path, "before\n").unwrap();

    let calls = vec![
        read_call("before-call", &path),
        ToolCall {
            id: "edit-call".to_string(),
            name: "edit".to_string(),
            arguments: serde_json::json!({
                "file_path": path.display().to_string(),
                "edits": [{ "old_text": "before", "new_text": "after" }]
            }),
            raw_arguments: None,
        },
        read_call("after-call", &path),
    ];

    let session = session_with(calls);
    run_prompt(&session, "read, change, read again").await;

    let results = tool_results(&session).await;
    assert_eq!(results.len(), 3, "{:?}", results);
    assert_eq!(results[0].0, "before-call");
    assert!(
        results[0].1.contains("before") && !results[0].1.contains("after"),
        "the first read saw the edited file: {}",
        results[0].1
    );
    assert_eq!(results[2].0, "after-call");
    assert!(
        results[2].1.contains("after"),
        "the second read did not see the edit: {}",
        results[2].1
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Open a pipe for writing once a reader is there, wait, then answer.
///
/// The wait starts when the reader arrives, so three readers that arrive together
/// wait once and three that arrive in turn wait three times. That difference is
/// the whole measurement.
#[cfg(unix)]
fn answer_after(path: std::path::PathBuf, delay: Duration) -> std::thread::JoinHandle<()> {
    use std::os::unix::fs::OpenOptionsExt;
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut pipe = loop {
            match std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&path)
            {
                Ok(pipe) => break pipe,
                // ENXIO: nobody is reading yet. Give up eventually rather than
                // park this thread for the life of the test binary.
                Err(_) if start.elapsed() < Duration::from_secs(20) => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(_) => return,
            }
        };
        std::thread::sleep(delay);
        let _ = pipe.write_all(b"needle here\n");
    })
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn three_reads_block_at_the_same_time() {
    let _turn = turn().lock().await;
    use std::os::unix::ffi::OsStrExt;

    const PIPES: usize = 3;

    let dir = scratch("concurrent");
    let mut calls = Vec::new();
    let mut pending = Vec::new();
    for n in 0..PIPES {
        let path = dir.join(format!("pipe{}", n));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) },
            0,
            "could not create a pipe"
        );
        calls.push(ToolCall {
            id: format!("grep-{}", n),
            name: "grep".to_string(),
            arguments: serde_json::json!({
                "pattern": "needle",
                "path": path.display().to_string()
            }),
            raw_arguments: None,
        });
        pending.push(path);
    }

    let session = session_with(calls);
    let answer_readers = async {
        // Keep each writer open until all three readers arrive. Opening the
        // last writer proves that all three reads are in flight together.
        let mut held = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pending.is_empty() && Instant::now() < deadline {
            pending.retain(|path| {
                if let Some(pipe) = take_write_end(path) {
                    held.push(pipe);
                    false
                } else {
                    true
                }
            });
            if !pending.is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        let overlapping = held.len();
        for mut pipe in held {
            pipe.write_all(b"needle here\n").unwrap();
        }

        // On regression, release readers that can only start after their
        // predecessors finish so the prompt can still return before we assert.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pending.is_empty() && Instant::now() < deadline {
            pending.retain(|path| {
                if let Some(mut pipe) = take_write_end(path) {
                    pipe.write_all(b"needle here\n").unwrap();
                    false
                } else {
                    true
                }
            });
            if !pending.is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        overlapping
    };
    let (finished, overlapping) = tokio::join!(
        tokio::time::timeout(
            Duration::from_secs(15),
            run_prompt(&session, "search all three")
        ),
        answer_readers
    );
    let _ = std::fs::remove_dir_all(&dir);
    finished.expect("the search prompt did not finish");
    assert_eq!(overlapping, PIPES, "all three reads must overlap");

    let results = tool_results(&session).await;
    assert_eq!(results.len(), PIPES, "{:?}", results);
    for (id, text) in &results {
        assert!(text.contains("needle"), "{} read nothing: {}", id, text);
    }
}

/// A gate switched on while the response is already being executed.
///
/// The batches are planned once, from one read of the callback. If that were
/// the only read, a batch planned while batching was legal would then run
/// several approval prompts at once from several `spawn_blocking` threads,
/// against one stdin -- the one failure an approval gate must never have. The
/// first call here is a barrier slow enough for the gate to go on behind it,
/// and the reads after it were planned as one batch.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_gate_switched_on_mid_response_still_reaches_the_calls_after_it() {
    let _turn = turn().lock().await;
    use std::os::unix::ffi::OsStrExt;

    const DELAY: Duration = Duration::from_millis(250);
    const PIPES: usize = 3;

    let dir = scratch("midturn");
    // `bash`, not another `grep`: a run of read-only calls is one batch, so a
    // leading `grep` would be IN the batch rather than in front of it.
    // The barrier reports that it is running, and the gate goes on only then.
    // Switching on a timer let a slow first round plan the batches with the
    // gate already up: elapsed time was unchanged and the test passed having
    // tested the other test's path.
    let running = dir.join("barrier-running");
    let mut calls = vec![ToolCall {
        id: "barrier".to_string(),
        name: "bash".to_string(),
        arguments: serde_json::json!({
            "command": format!("touch {}; sleep 0.5", running.display())
        }),
        raw_arguments: None,
    }];
    let mut writers = Vec::new();
    for n in 0..PIPES {
        let path = dir.join(format!("after{}", n));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        calls.push(ToolCall {
            id: format!("after-{}", n),
            name: "grep".to_string(),
            arguments: serde_json::json!({
                "pattern": "needle",
                "path": path.display().to_string()
            }),
            raw_arguments: None,
        });
        writers.push(answer_after(path, DELAY));
    }

    let session = Arc::new(session_with(calls));
    // Planned ungated: the three reads after the barrier are one batch.
    assert!(session.may_batch_tools().await);

    let switcher = {
        let session = session.clone();
        let running = running.clone();
        tokio::spawn(async move {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !running.exists() && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let in_time = running.exists();
            session
                .set_approval_fn(Some(Arc::new(|_name: &str, _args: &str| true)))
                .await;
            in_time
        })
    };

    let started = Instant::now();
    run_prompt(&session, "one slow call then three").await;
    let elapsed = started.elapsed();
    assert!(
        switcher.await.unwrap(),
        "the barrier never ran, so the gate did not go on behind it"
    );
    for writer in writers {
        let _ = writer.join();
    }

    let results = tool_results(&session).await;
    assert_eq!(results.len(), PIPES + 1, "{:?}", results);
    for (id, text) in results.iter().skip(1) {
        assert!(text.contains("needle"), "{} read nothing: {}", id, text);
    }
    assert!(
        !session.may_batch_tools().await,
        "the gate was never switched on, so nothing was tested"
    );

    // The barrier takes 500 ms, then three gated reads take one DELAY each.
    // Running those together would finish two whole DELAYs sooner.
    let serial = Duration::from_millis(500) + DELAY * PIPES as u32;
    assert!(
        elapsed > serial - DELAY / 2,
        "the calls after the gate ran together: {:?} for a serial {:?}",
        elapsed,
        serial
    );
    session.set_approval_fn(None).await;
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_approval_gate_puts_the_calls_back_in_single_file() {
    let _turn = turn().lock().await;
    use std::os::unix::ffi::OsStrExt;

    // The approval callback reads the terminal. Two prompts racing for one stdin
    // means a human answers a question that is no longer on screen.
    //
    // Timed, not asked: checking `may_batch_tools` only proved that a helper
    // agreed with itself, and stayed green with the gate taken out of the path
    // that runs the calls.
    const DELAY: Duration = Duration::from_millis(250);
    const PIPES: usize = 3;

    let dir = scratch("gated");
    let mut calls = Vec::new();
    let mut writers = Vec::new();
    for n in 0..PIPES {
        let path = dir.join(format!("gated{}", n));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        calls.push(ToolCall {
            id: format!("grep-{}", n),
            name: "grep".to_string(),
            arguments: serde_json::json!({
                "pattern": "needle",
                "path": path.display().to_string()
            }),
            raw_arguments: None,
        });
        writers.push(answer_after(path, DELAY));
    }

    let session = session_with(calls);
    assert!(session.may_batch_tools().await);
    session
        .set_approval_fn(Some(Arc::new(|_name: &str, _args: &str| true)))
        .await;
    assert!(!session.may_batch_tools().await);

    let started = Instant::now();
    run_prompt(&session, "search all three").await;
    let elapsed = started.elapsed();
    for writer in writers {
        let _ = writer.join();
    }

    let results = tool_results(&session).await;
    assert_eq!(results.len(), PIPES, "{:?}", results);
    for (id, text) in &results {
        assert!(
            text.contains("needle"),
            "{} did not read its pipe, so there was nothing to measure: {}",
            id,
            text
        );
    }

    // Serial: each call waits for the one before it. Parallel would finish in
    // one DELAY, so the midpoint separates the two without being tight.
    let serial = DELAY * PIPES as u32;
    assert!(
        elapsed > serial - DELAY / 2,
        "three gated searches took {:?}, so they ran together behind the gate",
        elapsed
    );

    session.set_approval_fn(None).await;
    assert!(session.may_batch_tools().await);
    std::fs::remove_dir_all(&dir).ok();
}

/// Take the write end of `path`, if something is reading it.
///
/// Opening a pipe for writing without blocking succeeds only once a reader is
/// there, which is the proof that a search really is running and really is stuck
/// on this path. The handle is RETURNED, not dropped: closing it is an end of
/// file for the blocked search, which then exits and hands its worker straight
/// back. A probe that let go freed exactly what the test was about to measure.
#[cfg(unix)]
fn take_write_end(path: &std::path::Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .ok()
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_batch_that_never_answers_does_not_take_the_process_with_it() {
    use std::os::unix::ffi::OsStrExt;

    // Four workers serve every session in the process, and a worker is held for
    // the whole of a blocking call. A search subprocess pointed at a pipe with
    // no writer never returned, so the worker was gone for good. One of those
    // used to cost one worker. A batch of them cost all four, and from then on
    // every tool call in the process waited forever.
    //
    // What is under test here is the cap on how many calls of one batch wait on
    // a worker at a time. The deadline that kills such a search is covered by
    // `output_within`'s own tests; waiting a minute for it here would make this
    // test a minute long.
    let _turn = turn().lock().await;
    let dir = scratch("wedge");
    let mut calls = Vec::new();
    let mut paths = Vec::new();
    for n in 0..4 {
        let path = dir.join(format!("silent{}", n));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        calls.push(ToolCall {
            id: format!("grep-{}", n),
            name: "grep".to_string(),
            arguments: serde_json::json!({
                "pattern": "never",
                "path": path.display().to_string()
            }),
            raw_arguments: None,
        });
        paths.push(path);
    }

    let session = session_with(calls);
    let wedging = tokio::spawn(async move {
        run_prompt(&session, "search the silent paths").await;
    });

    // Wait until searches really are stuck on the pipes. Without this the late
    // read below could be served by a worker nothing had taken yet, and the test
    // would pass having measured nothing.
    // Handles accumulate and are never dropped before the assertion. Rebuilding
    // the list each round closed the write ends it had just opened, which is an
    // end of file for those searches: they exited, handed their workers back,
    // and the count could never reach three.
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut held: Vec<std::fs::File> = Vec::new();
    let mut taken = vec![false; paths.len()];
    while Instant::now() < deadline && held.len() < MAX_IN_FLIGHT {
        for (n, path) in paths.iter().enumerate() {
            if taken[n] {
                continue;
            }
            if let Some(end) = take_write_end(path) {
                taken[n] = true;
                held.push(end);
            }
        }
        if held.len() < MAX_IN_FLIGHT {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    assert!(
        held.len() >= MAX_IN_FLIGHT,
        "only {} of the searches were stuck, so no worker was held",
        held.len()
    );

    // An unrelated read, with a fresh context that was never cancelled. If the
    // batch had taken every worker this would never be served, and before the
    // cap it was not.
    let answered = tokio::time::timeout(
        Duration::from_secs(10),
        rupi::tools::execute_tool_async(
            ToolCall {
                id: "late".to_string(),
                name: "read".to_string(),
                arguments: serde_json::json!({ "file_path": "Cargo.toml" }),
                raw_arguments: None,
            },
            rupi::tools::ToolContext::new(),
            None,
        ),
    )
    .await;

    // Release the searches before asserting. A panic above would otherwise leave
    // subprocesses blocked on pipes until their deadline, and take the pipes out
    // from under them. Writing through the handles already held ends the ones
    // that are stuck; the rest get a writer of their own.
    for mut pipe in held {
        use std::io::Write;
        let _ = pipe.write_all(b"never\n");
    }
    for path in &paths {
        let path = path.clone();
        std::thread::spawn(move || {
            use std::io::Write;
            if let Ok(mut pipe) = std::fs::OpenOptions::new().write(true).open(&path) {
                let _ = pipe.write_all(b"never\n");
            }
        });
    }
    let finished = tokio::time::timeout(Duration::from_secs(30), wedging).await;
    let _ = std::fs::remove_dir_all(&dir);

    let answered = answered.expect("an unrelated read never got a tool worker");
    assert!(answered.contains("rupi"), "{}", answered);
    assert!(finished.is_ok(), "the wedged batch never ended");
}
