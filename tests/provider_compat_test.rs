//! What rupi puts on the wire, for every OpenAI-compatible provider.
//!
//! Rupi speaks one protocol to every provider it supports: OpenAI's chat
//! completions, over HTTP, as a stream. OpenRouter, OpenAI, DeepSeek, opencode,
//! vLLM, llama.cpp and anything else calling itself OpenAI-compatible are the
//! same code path with a different base URL, so the thing worth guarding is the
//! request itself.
//!
//! Driven against a server this test runs, because the alternative is a
//! credential per provider and a test that is skipped everywhere it matters.
//! Anthropic has no native path here: its own API is a different protocol, and
//! rupi reaches it only through an OpenAI-compatible endpoint, so for this test
//! it is one more base URL.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;

/// One recorded request.
struct Seen {
    path: String,
    headers: Vec<(String, String)>,
    body: serde_json::Value,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// Answer one request with a finished stream, and report what arrived.
fn serve_one() -> (String, mpsc::Receiver<Seen>) {
    serve_turns(1)
}

/// Answer `turns` requests and report each one.
///
/// Every request but the last is answered with a tool call, so rupi runs the
/// tool and comes back for another turn. The last is answered with text, which
/// ends the loop.
fn serve_turns(turns: usize) -> (String, mpsc::Receiver<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for turn in 0..turns {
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
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let mut lines = head.lines();
            let request_line = lines.next().unwrap_or_default().to_string();
            let path = request_line
                .split_whitespace()
                .nth(1)
                .unwrap_or_default()
                .to_string();
            let headers: Vec<(String, String)> = lines
                .filter_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    Some((name.trim().to_string(), value.trim().to_string()))
                })
                .collect();
            let length: usize = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.parse().ok())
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
            let body: serde_json::Value =
                serde_json::from_slice(&buf[head_end..]).unwrap_or(serde_json::Value::Null);
            let _ = tx.send(Seen {
                path,
                headers,
                body,
            });

            let stream = if turn + 1 < turns {
                // A tool call, so rupi runs it and returns for another turn.
                concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ls\",\"arguments\":\"{\\\"path\\\":\\\".\\\"}\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: [DONE]\n\n",
            )
            .to_string()
            } else {
                concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n",
                )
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
        }
    });
    (format!("http://127.0.0.1:{}/v1", port), rx)
}

/// Run one prompt against `base_url` and return what the server saw.
fn ask(base_url: &str, key: &str, model: &str, rx: mpsc::Receiver<Seen>) -> Seen {
    ask_thinking(base_url, key, model, None, rx)
}

/// The same, with a reasoning level named on the command line.
fn ask_thinking(
    base_url: &str,
    key: &str,
    model: &str,
    thinking: Option<&str>,
    rx: mpsc::Receiver<Seen>,
) -> Seen {
    let dir = std::env::temp_dir().join(format!(
        "rupi-compat-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"));
    command
        .arg("--sessions-dir")
        .arg(&dir)
        .arg("--base-url")
        .arg(base_url)
        .arg("--api-key")
        .arg(key)
        .arg("--model")
        .arg(model)
        .arg("-p")
        .arg("say ok");
    if let Some(level) = thinking {
        command.arg("--thinking").arg(level);
    }
    let output = command
        .env_remove("RUPI_PRUNE_SESSIONS")
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("ok"),
        "the answer did not come back: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    rx.recv_timeout(std::time::Duration::from_secs(30))
        .expect("the server recorded no request")
}

#[test]
fn the_request_is_openai_chat_completions() {
    let (base_url, rx) = serve_one();
    let seen = ask(&base_url, "sk-test-key", "some-model", rx);

    // The path the base URL implies, and nothing clever.
    assert_eq!(seen.path, "/v1/chat/completions");
    assert_eq!(seen.header("authorization"), Some("Bearer sk-test-key"));
    assert_eq!(seen.header("content-type"), Some("application/json"));
    // Every provider here is streamed; a non-streaming answer is not parsed.
    assert_eq!(seen.body["stream"], serde_json::json!(true));
    assert_eq!(seen.body["model"], serde_json::json!("some-model"));

    // A system message, then the user's prompt.
    let messages = seen.body["messages"]
        .as_array()
        .expect("messages is a list");
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(
        messages.last().unwrap()["role"],
        "user",
        "the prompt must be the last message: {:?}",
        messages
    );
    assert_eq!(messages.last().unwrap()["content"], "say ok");

    // Tools are declared in OpenAI's shape, not a dialect of it.
    let tools = seen.body["tools"].as_array().expect("tools is a list");
    assert!(!tools.is_empty());
    for tool in tools {
        assert_eq!(tool["type"], "function", "{:?}", tool);
        assert!(tool["function"]["name"].is_string(), "{:?}", tool);
        assert!(
            tool["function"]["parameters"].is_object(),
            "a tool with no parameters schema is refused by OpenAI: {:?}",
            tool
        );
    }
}

#[test]
fn the_cache_breakpoints_are_the_prefix_and_the_tail() {
    let (base_url, rx) = serve_one();
    let seen = ask(&base_url, "k", "m", rx);

    let messages = seen.body["messages"].as_array().unwrap();
    let marked: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("cache_control").is_some_and(|c| !c.is_null()))
        .map(|(index, _)| index)
        .collect();

    // The static prefix and the moving tail. A server that needs explicit
    // breakpoints caches only up to the furthest one it is given, so the tail
    // is what extends the cached span over the whole conversation. A server
    // with automatic prefix caching ignores the field.
    assert_eq!(
        marked,
        vec![0, messages.len() - 1],
        "breakpoints landed on {:?} of {} messages",
        marked,
        messages.len()
    );
    assert_eq!(messages[0]["cache_control"]["type"], "ephemeral");
    assert_eq!(
        messages[messages.len() - 1]["cache_control"]["type"],
        "ephemeral"
    );
}

#[test]
fn only_opencode_hosts_get_the_opencode_headers() {
    let (base_url, rx) = serve_one();
    let seen = ask(&base_url, "k", "m", rx);

    // `x-opencode-session` is a routing header one vendor requires. Sending it
    // to OpenRouter, OpenAI or a local server is at best noise, and a strict
    // server refuses an unknown header outright.
    assert_eq!(
        seen.header("x-opencode-session"),
        None,
        "an opencode header went to a host that is not opencode"
    );
    // The User-Agent still names the program, for a server that logs it.
    assert!(
        seen.header("user-agent")
            .is_some_and(|ua| ua.starts_with("rupi/")),
        "user-agent was {:?}",
        seen.header("user-agent")
    );
}

#[test]
fn the_cached_prefix_does_not_move_between_turns_of_one_session() {
    // The whole of prompt caching rests on the prefix not moving. Tool schemas
    // built from a hash map, or a prompt carrying a per-turn timestamp, change
    // those bytes on every turn, and every turn then misses the cache while the
    // request still looks perfectly correct. Nothing else in the suite notices.
    //
    // Two turns of one session, not two runs: the context meter's ID is minted
    // once per process on purpose, so two runs differ by design and comparing
    // them would only re-measure that.
    let (base_url, rx) = serve_turns(2);
    let dir = std::env::temp_dir().join(format!("rupi-prefix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_rupi"))
        .args(["--sessions-dir", dir.to_str().unwrap()])
        .args(["--base-url", &base_url, "--api-key", "k", "--model", "m"])
        .args(["-p", "list the directory"])
        .output()
        .expect("rupi did not start");
    let _ = std::fs::remove_dir_all(&dir);

    let first = rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("no first request");
    let Ok(second) = rx.recv_timeout(std::time::Duration::from_secs(30)) else {
        panic!(
            "the tool call did not produce a second turn: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    };

    assert_eq!(
        serde_json::to_string(&first.body["tools"]).unwrap(),
        serde_json::to_string(&second.body["tools"]).unwrap(),
        "the tool schemas are not serialized in a stable order, so every turn misses the cache"
    );
    assert_eq!(
        first.body["messages"][0]["content"], second.body["messages"][0]["content"],
        "the system prompt changed between two turns of one session, so every turn misses the cache"
    );
    // The history is append-only, which is what makes this turn's breakpoint
    // next turn's hit. A rewritten earlier message would invalidate all of it.
    let before = first.body["messages"].as_array().unwrap();
    let after = second.body["messages"].as_array().unwrap();
    assert!(
        after.len() > before.len(),
        "the second turn did not grow the history"
    );
    for (index, message) in before.iter().enumerate() {
        let (mut old, mut new) = (message.clone(), after[index].clone());
        // The moving breakpoint is meant to move; the text under it is not.
        for value in [&mut old, &mut new] {
            if let Some(object) = value.as_object_mut() {
                object.remove("cache_control");
            }
        }
        assert_eq!(
            old, new,
            "message {} was rewritten between turns, which drops the cached prefix",
            index
        );
    }
}

#[test]
fn no_reasoning_field_goes_out_unless_it_is_asked_for() {
    // The default must put exactly the bytes on the wire that worked before the
    // field existed. A server that rejects unknown fields answers 400 to the
    // whole request, so an always-sent `reasoning_effort` would break every
    // provider that does not know it.
    let (base_url, rx) = serve_one();
    let seen = ask(&base_url, "k", "m", rx);
    assert!(
        seen.body.get("reasoning_effort").is_none(),
        "a reasoning field went out with no level asked for: {:?}",
        seen.body.get("reasoning_effort")
    );

    // Off is a level, and it means the same as not asking.
    let (base_url, rx) = serve_one();
    let seen = ask_thinking(&base_url, "k", "m", Some("off"), rx);
    assert!(
        seen.body.get("reasoning_effort").is_none(),
        "off still sent a reasoning field: {:?}",
        seen.body.get("reasoning_effort")
    );
}

#[test]
fn a_named_reasoning_level_reaches_the_request() {
    // The level was stored in the session and read back by the RPC layer, but
    // never reached the provider, so every setting of it did nothing.
    for level in ["low", "medium", "high"] {
        let (base_url, rx) = serve_one();
        let seen = ask_thinking(&base_url, "k", "m", Some(level), rx);
        assert_eq!(
            seen.body["reasoning_effort"],
            serde_json::json!(level),
            "level {} did not reach the request",
            level
        );
    }
}
