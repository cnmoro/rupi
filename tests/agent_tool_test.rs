//! The `agent` tool: starting subagents and reading them back.
//!
//! Driven through the real binary, because the tool starts `current_exe()` and
//! in a unit test that is the test harness, not rupi.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// A server that answers the first request with an `agent` tool call carrying
/// `tasks`, and every request after it with plain text.
///
/// The subagents reach the same server, so their turns are the later ones.
fn serve(tasks: serde_json::Value) -> (String, Arc<Mutex<Vec<String>>>) {
    serve_inner(tasks, false)
}

/// The same, but the server stops after the parent's first request, so the
/// subagents find nothing listening.
fn serve_once(tasks: serde_json::Value) -> (String, Arc<Mutex<Vec<String>>>) {
    serve_inner(tasks, true)
}

fn serve_inner(
    tasks: serde_json::Value,
    stop_after_first: bool,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let arguments = serde_json::to_string(&serde_json::json!({ "tasks": tasks })).unwrap();
    std::thread::spawn(move || {
        let mut answered_first = false;
        while let Ok((mut socket, _)) = listener.accept() {
            let mut buf = Vec::new();
            let head_end = loop {
                let mut chunk = [0u8; 8192];
                let Ok(read) = socket.read(&mut chunk) else {
                    return;
                };
                if read == 0 {
                    return;
                }
                buf.extend_from_slice(&chunk[..read]);
                if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break at + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let length: usize = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().ok())?
                })
                .unwrap_or(0);
            while buf.len() < head_end + length {
                let mut chunk = [0u8; 8192];
                let Ok(read) = socket.read(&mut chunk) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..read]);
            }
            let request = String::from_utf8_lossy(&buf[head_end..]).into_owned();
            if let Ok(mut list) = recorded.lock() {
                list.push(request.clone());
            }

            let first = !answered_first;
            answered_first = true;
            let stream = if first {
                format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{{\"name\":\"agent\",\"arguments\":{}}}}}]}}}}]}}\n\n\
                     data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
                     data: [DONE]\n\n",
                    serde_json::to_string(&arguments).unwrap()
                )
            } else {
                "data: {\"choices\":[{\"delta\":{\"content\":\"SUBAGENT-SPOKE\"}}]}\n\n\
                 data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                 data: [DONE]\n\n"
                    .to_string()
            };
            let _ = socket.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                    stream.len(),
                    stream
                )
                .as_bytes(),
            );
            let _ = socket.flush();
            if first && stop_after_first {
                // Keep serving the parent's later turns from a second accept
                // loop would defeat the point; the parent reconnects and the
                // request is recorded before the refusal to answer.
                drop(socket);
                for stream in listener.incoming() {
                    let Ok(mut socket) = stream else { break };
                    let mut buf = Vec::new();
                    let head_end = loop {
                        let mut chunk = [0u8; 8192];
                        let Ok(read) = socket.read(&mut chunk) else {
                            break 0;
                        };
                        if read == 0 {
                            break 0;
                        }
                        buf.extend_from_slice(&chunk[..read]);
                        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break at + 4;
                        }
                    };
                    if head_end == 0 {
                        continue;
                    }
                    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
                    let length: usize = head
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse().ok())?
                        })
                        .unwrap_or(0);
                    while buf.len() < head_end + length {
                        let mut chunk = [0u8; 8192];
                        let Ok(read) = socket.read(&mut chunk) else {
                            break;
                        };
                        if read == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..read]);
                    }
                    let request = String::from_utf8_lossy(&buf[head_end..]).into_owned();
                    let from_subagent = !request.contains("\"role\":\"tool\"")
                        && !request.contains("delegate the work");
                    if let Ok(mut list) = recorded.lock() {
                        list.push(request);
                    }
                    if from_subagent {
                        // A subagent asking: refuse, so it fails and its parent
                        // has a failure to report.
                        let _ = socket
                            .write_all(b"HTTP/1.1 500 Server Error\r\nContent-Length: 0\r\n\r\n");
                        let _ = socket.flush();
                        continue;
                    }
                    let stream =
                        "data: {\"choices\":[{\"delta\":{\"content\":\"PARENT-DONE\"}}]}\n\n\
                         data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                         data: [DONE]\n\n";
                    let _ = socket.write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                            stream.len(),
                            stream
                        )
                        .as_bytes(),
                    );
                    let _ = socket.flush();
                }
                return;
            }
        }
    });
    (format!("http://127.0.0.1:{}/v1", port), seen)
}

/// Run one prompt and return everything the process printed.
fn run(base_url: &str, name: &str, extra: &[&str]) -> (String, Vec<String>) {
    let dir = std::env::temp_dir().join(format!("rupi-agent-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"));
    command
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", base_url, "--api-key", "k", "--model", "m"])
        .args(extra)
        .args(["-p", "delegate the work"]);
    let output = command.output().expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);
    (
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
        Vec::new(),
    )
}

/// The tool result the parent sent back on its next request.
fn tool_result(seen: &Arc<Mutex<Vec<String>>>) -> String {
    let requests = seen.lock().unwrap().clone();
    requests
        .iter()
        .find(|body| body.contains("\"role\":\"tool\""))
        .cloned()
        .unwrap_or_default()
}

#[test]
fn two_subagents_run_and_both_answers_come_back() {
    let (base_url, seen) = serve(serde_json::json!([
        {"prompt": "first task", "label": "one"},
        {"prompt": "second task", "label": "two"},
    ]));
    let (_transcript, _) = run(&base_url, "two", &[]);
    let result = tool_result(&seen);

    assert!(
        result.contains("2 of 2 subagent(s) answered"),
        "both subagents did not answer:\n{}",
        result
    );
    assert!(result.contains("=== one ==="), "the first label is missing");
    assert!(
        result.contains("=== two ==="),
        "the second label is missing"
    );
    assert!(
        result.matches("SUBAGENT-SPOKE").count() >= 2,
        "the subagents' own answers did not come back"
    );
}

#[test]
fn a_subagent_cannot_start_further_subagents() {
    // Enforced rather than asked. Without it one refused ceiling becomes a tree,
    // because each refused agent is still free to start its own.
    //
    // This process is made to look like a subagent, which is what a rupi started
    // from inside a tool call looks like.
    let (base_url, seen) = serve(serde_json::json!([{"prompt": "go deeper", "label": "deep"}]));
    let dir = std::env::temp_dir().join(format!("rupi-agent-depth-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", &base_url, "--api-key", "k", "--model", "m"])
        .args(["-p", "delegate the work"])
        .env("RUPI_SUBAGENT", "pretend-this-one-was-started-by-an-agent")
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);
    let result = tool_result(&seen);

    assert!(
        result.contains("A subagent cannot start further subagents"),
        "the depth guard did not refuse:\n{}\n{}",
        result,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !result.contains("SUBAGENT-SPOKE"),
        "a subagent of a subagent ran anyway"
    );
}

#[test]
fn too_many_tasks_in_one_call_are_refused_rather_than_queued() {
    // A model that asked for a crowd wants to hear that it cannot have one, not
    // to wait while they drain.
    let tasks: Vec<serde_json::Value> = (0..20)
        .map(|n| serde_json::json!({"prompt": format!("task {}", n)}))
        .collect();
    let (base_url, seen) = serve(serde_json::Value::Array(tasks));
    let (_transcript, _) = run(&base_url, "crowd", &[]);
    let result = tool_result(&seen);

    // Named, not just "refused": the process-wide ceiling would also refuse
    // twenty, and a test that accepts either proves neither.
    assert!(
        result.contains("one call may start"),
        "twenty tasks were not refused by the per-call ceiling:\n{}",
        result
    );
    assert!(
        !result.contains("SUBAGENT-SPOKE"),
        "a refused call still started subagents"
    );
}

#[test]
fn an_empty_task_list_is_refused() {
    let (base_url, seen) = serve(serde_json::json!([]));
    let (_transcript, _) = run(&base_url, "empty", &[]);
    let result = tool_result(&seen);
    assert!(
        result.contains("nothing to start"),
        "an empty task list was not refused:\n{}",
        result
    );
}

#[test]
fn a_subagent_that_fails_reports_the_reason_instead_of_silence() {
    // Exit zero with nothing on stdout is not an answer, and reporting it as one
    // is how a caller mistakes silence for agreement. Here the subagents are
    // pointed at a port nobody serves, so they fail.
    // The server answers the parent's first request with the tool call and then
    // stops, so the subagents find nothing listening.
    let (base_url, seen) = serve_once(serde_json::json!([{"prompt": "doomed", "label": "doomed"}]));
    let (_transcript, _) = run(&base_url, "fail", &[]);
    let result = tool_result(&seen);

    assert!(
        result.contains("0 of 1 subagent(s) answered"),
        "a failing subagent was not reported as such:\n{}",
        result
    );
    assert!(
        result.contains("(no answer)"),
        "the failure was not labelled as having no answer:\n{}",
        result
    );
}

/// A server that answers every turn with one word, for a subagent to reach.
fn serve_plain(answer: &'static str) -> (String, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        while let Ok((mut socket, _)) = listener.accept() {
            let mut buf = Vec::new();
            let head_end = loop {
                let mut chunk = [0u8; 8192];
                let Ok(read) = socket.read(&mut chunk) else {
                    return;
                };
                if read == 0 {
                    return;
                }
                buf.extend_from_slice(&chunk[..read]);
                if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break at + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let length: usize = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse().ok())
                .unwrap_or(0);
            while buf.len() < head_end + length {
                let mut chunk = [0u8; 8192];
                let Ok(read) = socket.read(&mut chunk) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..read]);
            }
            if let Ok(mut list) = recorded.lock() {
                list.push(String::from_utf8_lossy(&buf[head_end..]).into_owned());
            }
            let stream = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
                 data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                 data: [DONE]\n\n",
                answer
            );
            let _ = socket.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                    stream.len(),
                    stream
                )
                .as_bytes(),
            );
            let _ = socket.flush();
        }
    });
    (format!("http://127.0.0.1:{}/v1", port), seen)
}

#[test]
fn a_task_can_name_a_provider_of_its_own() {
    // A session runs on one provider; a task it delegates may belong somewhere
    // else. Without this the only subagent anyone can start is another copy of
    // the parent, and "run the wide search on the cheap account" is not sayable.
    let (elsewhere_url, elsewhere) = serve_plain("ANSWER-FROM-ELSEWHERE");
    let (parent_url, seen) = serve(serde_json::json!([
        {"prompt": "stay here", "label": "home"},
        {"prompt": "go there", "label": "away", "provider": "elsewhere", "model": "named-model"},
    ]));

    // The config declares the provider, so the agent names it and never holds a
    // credential. A private HOME keeps the real config file out of this.
    let home = std::env::temp_dir().join(format!("rupi-prov-home-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".config")).unwrap();
    std::fs::write(
        home.join(".config").join("rupi.json"),
        serde_json::to_string(&serde_json::json!({
            "providers": {
                "elsewhere": {"base_url": elsewhere_url, "api_key": "k2", "model": "default-there"}
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let dir = std::env::temp_dir().join(format!("rupi-prov-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", &parent_url, "--api-key", "k", "--model", "m"])
        .args(["-p", "delegate the work"])
        .env("HOME", &home)
        .output()
        .expect("rupi did not start");
    let transcript = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);

    let there = elsewhere.lock().unwrap().clone();
    assert!(
        !there.is_empty(),
        "the named provider was never called, so the task ran on the parent's provider:\n{}",
        transcript
    );
    // The task's own model, not the provider's default and not the parent's.
    assert!(
        there.iter().any(|body| body.contains("named-model")),
        "the subagent did not ask for the model its task named: {:?}",
        there
    );
    let result = tool_result(&seen);
    assert!(
        result.contains("ANSWER-FROM-ELSEWHERE"),
        "the answer from the other provider did not come back:\n{}",
        result
    );
    assert!(
        result.contains("SUBAGENT-SPOKE"),
        "the task with no provider named stopped running on the parent's own:\n{}",
        result
    );
}

#[test]
fn a_provider_the_config_does_not_declare_is_refused_by_name() {
    // Refused, not quietly run on the parent's provider. A subagent that was
    // asked for one account and silently given another spends the wrong budget
    // and reports success.
    let (parent_url, seen) = serve(serde_json::json!([
        {"prompt": "go there", "label": "away", "provider": "no-such-provider"},
    ]));
    let home = std::env::temp_dir().join(format!("rupi-prov-none-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".config")).unwrap();
    std::fs::write(home.join(".config").join("rupi.json"), "{}").unwrap();

    let dir = std::env::temp_dir().join(format!("rupi-prov-none-sess-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _ = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", &parent_url, "--api-key", "k", "--model", "m"])
        .args(["-p", "delegate the work"])
        .env("HOME", &home)
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);

    let result = tool_result(&seen);
    assert!(
        result.contains("no provider is named"),
        "an unknown provider was not refused by name:\n{}",
        result
    );
    assert!(
        !result.contains("SUBAGENT-SPOKE"),
        "the task ran anyway, on the parent's provider:\n{}",
        result
    );
}

#[test]
fn opencode_status_answers_through_its_exit_code() {
    // A caller deciding whether to offer a sign-in — a script, an installer, a
    // page — must be able to ask rather than parse a sentence that may be
    // reworded. A private HOME makes this machine look signed out.
    let home = std::env::temp_dir().join(format!("rupi-status-home-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--opencode-status")
        .env("HOME", &home)
        // An empty PATH keeps the opencode binary, if this machine has one,
        // from answering for a store this test is not asking about.
        .env("PATH", "")
        .env_remove("OPENCODE_API_KEY")
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&home);

    let said = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        said.contains("not signed in"),
        "the status did not say it is signed out:\n{}",
        said
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "signed out exited {:?}, so no caller can tell the two cases apart",
        output.status.code()
    );
}

#[test]
fn approval_mode_is_refused_where_there_is_nobody_to_ask() {
    // Accepting --disable-yolo in a mode that cannot prompt leaves the caller
    // believing a gate is in place while every tool runs unasked. Refusing is
    // the only answer that does not lie.
    for mode in ["--rpc", "--raw"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
            .args(["--base-url", "http://127.0.0.1:1/v1"])
            .args(["--api-key", "k", "--model", "m"])
            .args([mode, "--disable-yolo"])
            .output()
            .expect("rupi did not start");
        let said = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            said.contains("no human"),
            "{} did not say why approvals cannot work:\n{}",
            mode,
            said
        );
        assert_ne!(
            output.status.code(),
            Some(0),
            "{} started with a safety flag that does nothing",
            mode
        );
    }

    // The one-shot form too: it has an answer to print and nobody to ask.
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--base-url", "http://127.0.0.1:1/v1"])
        .args(["--api-key", "k", "--model", "m"])
        .args(["--disable-yolo", "-p", "do something"])
        .output()
        .expect("rupi did not start");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("no human"),
        "a one-shot run accepted the approval flag"
    );
}
