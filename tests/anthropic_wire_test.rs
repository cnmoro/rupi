//! Rupi against a server that speaks Anthropic's Messages API.
//!
//! No credential for the real API is needed, and none would help: what has to
//! hold is that rupi sends the shapes that API defines and reads the typed SSE
//! events it answers with.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// One request the mock saw: its head, and its body.
type Seen = Arc<Mutex<Vec<(String, String)>>>;

/// Serve one Messages request, recording it, and answer with `events`.
fn serve(turns: &'static [&'static str]) -> (String, Seen) {
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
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
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse().ok())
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
            let turn = if let Ok(mut list) = recorded.lock() {
                list.push((head, String::from_utf8_lossy(&buf[head_end..]).into_owned()));
                list.len() - 1
            } else {
                0
            };
            // One answer per turn, the last one repeating. A mock that always
            // answers with a tool call never lets the agent finish, and the
            // test hangs rather than failing.
            let events = turns[turn.min(turns.len() - 1)];
            let _ = socket.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                    events.len(),
                    events
                )
                .as_bytes(),
            );
            let _ = socket.flush();
        }
    });
    (format!("http://127.0.0.1:{}/v1", port), seen)
}

fn run(base_url: &str, name: &str, extra: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("rupi-anth-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", base_url, "--api-key", "sk-ant-test"])
        .args(["--model", "claude-opus-5-5", "--anthropic"])
        .args(extra)
        .args(["-p", "say ok"])
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

const TEXT_STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":90,\"cache_creation_input_tokens\":0}}}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

#[test]
fn the_request_is_an_anthropic_messages_request() {
    let (base_url, seen) = serve(&[TEXT_STREAM]);
    let transcript = run(&base_url, "shape", &[]);
    assert!(
        transcript.contains("ok"),
        "the answer did not come back:\n{}",
        transcript
    );

    let (head, body) = seen.lock().unwrap().first().cloned().expect("no request");
    // The endpoint and the two headers this API requires. An OpenAI-shaped
    // request reaches the wrong path with the wrong auth header and is refused.
    assert!(
        head.starts_with("POST /v1/messages "),
        "wrong path:\n{}",
        head.lines().next().unwrap_or("")
    );
    let lower = head.to_lowercase();
    assert!(
        lower.contains("x-api-key: sk-ant-test"),
        "no x-api-key:\n{}",
        head
    );
    assert!(
        lower.contains("anthropic-version:"),
        "no anthropic-version, which pins the contract:\n{}",
        head
    );
    assert!(
        !lower.contains("authorization: bearer"),
        "an OpenAI auth header went to the Messages API"
    );

    let wire: serde_json::Value = serde_json::from_str(&body).expect("body is not JSON");
    assert_eq!(wire["model"], "claude-opus-5-5");
    assert_eq!(wire["stream"], true);
    assert!(wire["max_tokens"].as_u64().is_some_and(|n| n > 0));
    assert!(
        wire["system"].is_array(),
        "the system prompt is not a top-level array"
    );
    assert!(
        wire["messages"]
            .as_array()
            .is_some_and(|turns| turns.iter().all(|t| t["role"] != "system")),
        "a system message stayed in the turns"
    );
    assert!(wire["tools"][0]["input_schema"].is_object());
}

#[test]
fn text_thinking_and_usage_are_read_from_the_typed_events() {
    const WITH_THINKING: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"weighing it\"}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"the answer\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (base_url, _seen) = serve(&[WITH_THINKING]);
    let transcript = run(&base_url, "thinking", &[]);
    assert!(
        transcript.contains("the answer"),
        "the text block was not reported:\n{}",
        transcript
    );
    // Reasoning must not be mixed into the answer: a thinking block is not
    // something a caller reading stdout asked for.
    assert!(
        !transcript.contains("weighing it"),
        "reasoning was printed as the answer:\n{}",
        transcript
    );
}

#[test]
fn a_tool_call_is_assembled_from_its_json_fragments() {
    // `input_json_delta` arrives in pieces and means nothing until the block
    // ends. Parsing a fragment yields an empty call that looks like a tool
    // invoked with no arguments.
    const WITH_TOOL: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_3\",\"usage\":{\"input_tokens\":5}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_9\",\"name\":\"ls\",\"input\":{}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"pa\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"th\\\": \\\".\\\"}\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (base_url, seen) = serve(&[WITH_TOOL, TEXT_STREAM]);
    let transcript = run(&base_url, "tool", &[]);

    // The second request carries the tool result, which proves the call was
    // assembled, dispatched and answered.
    let requests = seen.lock().unwrap().clone();
    let follow_up = requests
        .iter()
        .map(|(_, body)| body)
        .find(|body| body.contains("tool_result"))
        .unwrap_or_else(|| {
            panic!(
                "no turn carried a tool result: {} requests\n{}",
                requests.len(),
                transcript
            )
        });
    let wire: serde_json::Value = serde_json::from_str(follow_up).unwrap();
    let turns = wire["messages"].as_array().unwrap();
    let assistant = turns
        .iter()
        .find(|turn| turn["role"] == "assistant")
        .expect("no assistant turn");
    let call = assistant["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|block| block["type"] == "tool_use")
        .expect("no tool_use block");
    assert_eq!(call["id"], "toolu_9");
    assert_eq!(
        call["input"]["path"], ".",
        "the fragments were not reassembled into the real arguments: {}",
        call
    );
}

#[test]
fn a_stream_that_stops_early_is_not_reported_as_an_answer() {
    // No `message_stop` means the stream was cut. Half an answer handed back as
    // a whole one is the failure a caller cannot see.
    const CUT: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_4\",\"usage\":{\"input_tokens\":5}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half a thou\"}}\n\n",
    );
    let (base_url, _seen) = serve(&[CUT]);
    let transcript = run(&base_url, "cut", &[]);
    assert!(
        transcript.contains("did not finish") || transcript.contains("truncated"),
        "a cut stream was reported as a finished answer:\n{}",
        transcript
    );
}
