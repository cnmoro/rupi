//! Slash commands in interactive mode, and the side question that must not
//! join the conversation.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};

/// A server that answers every request with the same finished text, and keeps
/// every request body it was sent.
fn serve(answer: &'static str) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    (serve_recording(answer, seen.clone()), seen)
}

fn serve_recording(
    answer: &'static str,
    seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        while let Ok((mut socket, _)) = listener.accept() {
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
                let mut chunk = [0u8; 4096];
                let Ok(read) = socket.read(&mut chunk) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..read]);
            }
            let request = String::from_utf8_lossy(&buf[head_end..]).into_owned();
            let streaming = request.contains("\"stream\":true");
            if let Ok(mut list) = seen.lock() {
                list.push(request);
            }
            let body = if streaming {
                format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
                     data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                     data: [DONE]\n\n",
                    answer
                )
            } else {
                // A side question is one non-streaming call.
                format!(
                    "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}]}}",
                    answer
                )
            };
            let content_type = if streaming {
                "text/event-stream"
            } else {
                "application/json"
            };
            let _ = socket.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\n\r\n{}",
                    content_type,
                    body.len(),
                    body
                )
                .as_bytes(),
            );
            let _ = socket.flush();
        }
    });
    format!("http://127.0.0.1:{}/v1", port)
}

/// Drive interactive mode, writing each line only after a pause, so the lines
/// arrive while the agent is idle rather than all at once.
fn interact(base_url: &str, dir: &std::path::Path, lines: &[(&str, u64)]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", base_url, "--api-key", "k", "--model", "m"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("rupi did not start");
    {
        let mut stdin = child.stdin.take().unwrap();
        for (line, pause_ms) in lines {
            std::thread::sleep(std::time::Duration::from_millis(*pause_ms));
            let _ = writeln!(stdin, "{}", line);
            let _ = stdin.flush();
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
    }
    let output = child.wait_with_output().expect("rupi did not finish");
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn workdir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rupi-cmds-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_command_typed_after_a_turn_runs_as_a_command() {
    // It did not. The reader spawned for the duration of a turn was still
    // inside a blocking `read` when the turn ended, so it woke on the next line
    // typed, ate it, and sent it on as a follow-up prompt. Every slash command
    // typed right after a turn went to the model instead of being run, and
    // `/thinking` came back as an answer about thinking.
    let (base_url, _seen) = serve("done");
    let dir = workdir("after-turn");
    let transcript = interact(
        &base_url,
        &dir,
        &[("say something", 300), ("/thinking", 1500), ("/exit", 800)],
    );
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        transcript.contains("Reasoning effort:"),
        "/thinking after a turn did not run as a command:\n{}",
        transcript
    );
}

#[test]
fn a_side_question_leaves_the_conversation_alone() {
    // The whole point of asking beside the work: the next real turn must send
    // the prefix it would have sent anyway. A side question that reached the
    // history would become part of the task.
    let (base_url, seen) = serve("an answer");
    let dir = workdir("aside");
    let transcript = interact(
        &base_url,
        &dir,
        &[
            ("remember the word banana", 300),
            ("/btw what word was that", 1500),
            // A real turn after the aside, because the property worth proving is
            // that this request carries the prefix it would have carried anyway.
            ("say something else", 1500),
            ("/exit", 1500),
        ],
    );

    assert!(
        transcript.contains("asking beside the work"),
        "/btw did not run:\n{}",
        transcript
    );

    let stored: String = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().extension().is_some_and(|e| e == "jsonl"))
        .map(|entry| std::fs::read_to_string(entry.path()).unwrap_or_default())
        .collect();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        stored.contains("banana"),
        "the real prompt was not stored, so this test proves nothing:\n{}",
        transcript
    );
    assert!(
        !stored.contains("what word was that"),
        "the side question reached the stored conversation"
    );
    assert!(
        !stored.contains("side-question"),
        "the side question's wrapper reached the stored conversation"
    );

    // The stored file is only half of it: a side question kept in memory would
    // leak into the next request while never reaching disk.
    let requests = seen.lock().unwrap().clone();
    let last = requests
        .iter()
        .rev()
        .find(|body| body.contains("\"stream\":true"))
        .expect("no streamed turn after the side question");
    assert!(
        !last.contains("what word was that"),
        "the side question rode along in the next real turn"
    );
    assert!(
        !last.contains("side-question"),
        "the side question's wrapper rode along in the next real turn"
    );
}
