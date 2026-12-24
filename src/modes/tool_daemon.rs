//! Tool calls executed here, for an agent running somewhere else.
//!
//! The remote half of "the agent runs here, the tools run there". Pi ships this
//! as a separate Rust daemon deployed over SSH; rupi is already a single Rust
//! binary that speaks JSONL on stdin and stdout, so it is its own daemon.
//!
//! One JSON object per line in, one per line out:
//!
//! ```text
//! {"id":"1","name":"read","arguments":{"file_path":"src/main.rs"}}
//! {"id":"1","result":"...the file..."}
//! ```
//!
//! The daemon holds no conversation, no provider and no credentials. It runs
//! tools with the privileges of wherever it runs, which is the whole point and
//! also the whole risk: run it inside the boundary you want the tools to have.

use crate::tools::{self, ToolCall, ToolContext};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// One request from an agent.
#[derive(serde::Deserialize)]
struct ToolRequest {
    id: String,
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
    /// Whether the agent wants to be told the call is still working.
    ///
    /// Absent in a request from an older agent, and then nothing is sent: that
    /// agent would read a beat as the answer and report the tool as broken.
    #[serde(default)]
    heartbeat: bool,
    /// The argument text of a call that did not parse, when the agent sends it.
    #[serde(default)]
    raw_arguments: Option<String>,
}

/// How often a running call reports that it is still running.
///
/// Shorter than the agent's own deadline by a wide margin. One beat lost to a
/// slow link must not be enough to end the call. It costs one short line per
/// interval per call in flight, and calls are serialized, so the traffic is
/// nothing next to a tool result.
const HEARTBEAT_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

/// Serve tool calls on stdin and stdout until stdin closes.
pub async fn serve_stdio() {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();
    // One context for the whole daemon: the plan and the goal belong to the agent
    // that drives it, not here, and the tools that use them are rejected below.
    let context = ToolContext::new();

    while let Ok(Some(line)) = lines.next_line().await {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<ToolRequest>(line) {
            Ok(request) => {
                let beating = request.heartbeat;
                let id = request.id.clone();
                let mut call = std::pin::pin!(handle(request, &context));
                // One task owns stdout, so a beat can never land inside the
                // answer. A second writer would have had to be locked against
                // this one.
                loop {
                    tokio::select! {
                        answer = &mut call => break answer,
                        _ = tokio::time::sleep(HEARTBEAT_EVERY), if beating => {
                            let beat = serde_json::json!({ "id": id, "heartbeat": true });
                            let encoded = crate::rpc::jsonl::serialize_json_line(&beat);
                            // A failed beat is not worth ending the call for. The
                            // answer's own write finds the broken pipe.
                            let _ = stdout.write_all(encoded.as_bytes()).await;
                            let _ = stdout.flush().await;
                        }
                    }
                }
            }
            // A malformed line gets an answer too. Silence would leave the agent
            // waiting for a response that is never coming.
            Err(e) => serde_json::json!({
                "id": serde_json::Value::Null,
                "error": format!("could not read the request: {}", e),
            }),
        };
        let encoded = crate::rpc::jsonl::serialize_json_line(&answer);
        if stdout.write_all(encoded.as_bytes()).await.is_err() {
            break;
        }
        let _ = stdout.flush().await;
    }
}

/// Tools that mean nothing without the conversation that owns them.
const LOCAL_ONLY: [&str; 2] = ["todo_write", "goal"];

async fn handle(request: ToolRequest, context: &ToolContext) -> serde_json::Value {
    if LOCAL_ONLY.contains(&request.name.as_str()) {
        return serde_json::json!({
            "id": request.id,
            "error": format!("{} belongs to the agent, not to the tool host", request.name),
        });
    }
    let call = ToolCall {
        id: request.id.clone(),
        name: request.name,
        arguments: request.arguments,
        raw_arguments: request.raw_arguments,
    };
    // No approval callback: approval is the agent's decision, and it is taken
    // before the call is sent.
    let result = tools::execute_tool_async(call, context.clone(), None).await;
    serde_json::json!({ "id": request.id, "result": result })
}
