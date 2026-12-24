//! What an OpenRouter-style stream does to a run, end to end over RPC.
//!
//! Driven through the real binary against a scripted server, because each of
//! these lived between the provider and the event stream: a `write` whose
//! arguments arrived as `null`, a call numbered after its text block with its
//! arguments sent as an object, and a price reported on every call but shown on
//! only the last `message_end`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::mpsc;

/// The agent-limit test counts live processes of this binary, so no other test
/// in this file may have one running beside it.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Serve one scripted stream per request, in order, and report each body.
fn serve(streams: Vec<String>) -> (String, mpsc::Receiver<serde_json::Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for stream in streams {
            let Ok((mut socket, _)) = listener.accept() else {
                return;
            };
            let mut buf = Vec::new();
            let head_end = loop {
                let mut chunk = [0u8; 4096];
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
            let head = String::from_utf8_lossy(&buf[..head_end]).to_lowercase();
            let length: usize = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0);
            while buf.len() < head_end + length {
                let mut chunk = [0u8; 4096];
                match socket.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => buf.extend_from_slice(&chunk[..read]),
                }
            }
            let body = serde_json::from_slice(&buf[head_end..]).unwrap_or(serde_json::Value::Null);
            let _ = tx.send(body);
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
    (format!("http://127.0.0.1:{}/v1", port), rx)
}

fn sse(chunks: &[serde_json::Value]) -> String {
    let mut out = String::new();
    for chunk in chunks {
        out.push_str(&format!("data: {}\n\n", chunk));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

fn usage(cost: f64) -> serde_json::Value {
    serde_json::json!({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost}})
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rupi-or-{}-{}-{:?}",
        tag,
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run one RPC prompt and return every event line up to `agent_end`.
fn run_prompt(base_url: &str, work: &std::path::Path, extra: &[&str]) -> Vec<serde_json::Value> {
    let store = work.join(".sessions");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--rpc")
        .arg("--sessions-dir")
        .arg(&store)
        .args(extra)
        .current_dir(work)
        .env("RUPI_API_KEY", "sk-test")
        .env("RUPI_BASE_URL", base_url)
        .env("RUPI_MODEL", "anthropic/claude-haiku-5.5")
        .env("RUPI_STREAM_USAGE", "1")
        .env_remove("RUPI_ONE_OFF_MAX_TOKENS")
        .env_remove("RUPI_PRUNE_SESSIONS")
        .env_remove("RUPI_MAX_AGENTS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("rupi did not start");
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(b"{\"type\":\"prompt\",\"id\":\"1\",\"message\":\"write the file\"}\n")
        .unwrap();
    stdin.flush().unwrap();

    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut events = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        let Ok(line) = rx.recv_timeout(left) else {
            break;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        let done = value["type"] == "agent_end";
        events.push(value);
        if done {
            break;
        }
    }
    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
    events
}

fn script() -> Vec<String> {
    vec![
        // A `write` whose arguments arrive as null.
        sse(&[
            serde_json::json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "toolu_1", "type": "function", "function": {"name": "write", "arguments": null}}]}}]}),
            serde_json::json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            usage(0.01),
        ]),
        // The retry: numbered after a text block, arguments sent as an object.
        sse(&[
            serde_json::json!({"choices": [{"delta": {"content": "Trying again."}}]}),
            serde_json::json!({"choices": [{"delta": {"tool_calls": [{"index": 1, "id": "toolu_2", "type": "function", "function": {"name": "write", "arguments": ""}}]}}]}),
            serde_json::json!({"choices": [{"delta": {"tool_calls": [{"index": 1, "function": {"arguments": {"file_path": "out.txt", "content": "hello"}}}]}}]}),
            serde_json::json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            usage(0.02),
        ]),
        sse(&[
            serde_json::json!({"choices": [{"delta": {"content": "done"}}]}),
            serde_json::json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            usage(0.03),
        ]),
    ]
}

fn check_run(events: &[serde_json::Value], work: &std::path::Path, bodies: &[serde_json::Value]) {
    // Every call's price is on its own message_end.
    let costs: Vec<Option<f64>> = events
        .iter()
        .filter(|e| e["type"] == "message_end")
        .map(|e| e["message"]["usage"]["cost"]["total_cost"].as_f64())
        .collect();
    assert_eq!(
        costs,
        vec![Some(0.01), Some(0.02), Some(0.03)],
        "{:#?}",
        events
    );

    // And the run's total is on agent_end.
    let end = events.last().expect("no events");
    assert_eq!(end["type"], "agent_end", "{:#?}", events);
    let total = end["usage"]["cost"]["total_cost"]
        .as_f64()
        .expect("no total on agent_end");
    assert!((total - 0.06).abs() < 1e-9, "{}", total);
    assert_eq!(end["usage"]["input"], 300);

    // The null call was answered with an error the model can act on.
    let results: Vec<&str> = events
        .iter()
        .filter(|e| e["type"] == "tool_execution_end")
        .filter_map(|e| e["result"].as_str())
        .collect();
    assert_eq!(results.len(), 2, "{:#?}", events);
    assert!(results[0].contains("did not run"), "{}", results[0]);
    assert!(results[0].contains("`file_path`"), "{}", results[0]);

    // The retry wrote the file.
    assert_eq!(
        std::fs::read_to_string(work.join("out.txt"))
            .ok()
            .as_deref(),
        Some("hello"),
        "{:?}",
        results
    );

    // The model saw the error, and its empty call went back as `{}`.
    assert_eq!(bodies.len(), 3);
    let second = &bodies[1]["messages"];
    let tool_msg = second
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("no tool result in the second request");
    assert!(tool_msg["content"]
        .as_str()
        .unwrap()
        .contains("did not run"));
    let assistant = second
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant")
        .expect("no assistant turn in the second request");
    assert_eq!(assistant["tool_calls"][0]["function"]["arguments"], "{}");

    // Usage was asked for, and no output limit went out.
    for body in bodies {
        assert_eq!(body["stream_options"]["include_usage"], true, "{}", body);
        assert!(body.get("max_tokens").is_none(), "{}", body);
    }
}

#[test]
fn a_null_write_is_retried_and_every_call_reports_its_price() {
    let _serial = serial();
    let (base_url, rx) = serve(script());
    let work = scratch("local");
    let events = run_prompt(&base_url, &work, &[]);
    let bodies: Vec<serde_json::Value> = rx.try_iter().collect();
    check_run(&events, &work, &bodies);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn the_same_run_holds_through_a_tool_daemon() {
    let _serial = serial();
    let (base_url, rx) = serve(script());
    let work = scratch("daemon");
    let daemon = format!("{} --tool-daemon", env!("CARGO_BIN_EXE_rupi"));
    let events = run_prompt(&base_url, &work, &["--tool-command", &daemon]);
    let bodies: Vec<serde_json::Value> = rx.try_iter().collect();
    check_run(&events, &work, &bodies);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn a_tool_daemon_does_not_take_an_agent_slot() {
    let _serial = serial();
    let work = scratch("limit");
    // A daemon that waits on its stdin, as one beside a running agent does.
    let mut daemon = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--tool-daemon")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("the daemon did not start");
    std::thread::sleep(std::time::Duration::from_millis(300));

    let output = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .arg("--list-sessions")
        .arg("--sessions-dir")
        .arg(work.join(".sessions"))
        .env("RUPI_MAX_AGENTS", "1")
        .env("RUPI_API_KEY", "sk-test")
        .env("RUPI_BASE_URL", "http://127.0.0.1:1/v1")
        .env("RUPI_MODEL", "m")
        .env_remove("RUPI_PRUNE_SESSIONS")
        .output()
        .expect("rupi did not start");
    let _ = daemon.kill();
    let _ = daemon.wait();
    let _ = std::fs::remove_dir_all(&work);

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(3),
        "refused for the daemon: {}",
        stderr
    );
    assert!(!stderr.contains("limit is"), "{}", stderr);
}
