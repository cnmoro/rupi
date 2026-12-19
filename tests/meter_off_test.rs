//! What `--no-context-meter` restores.
//!
//! Its own binary on purpose. The flag is process-wide, like every other rupi
//! behaviour knob, so a test that turned it off inside the meter's main suite would
//! race the tests running beside it and fail at random. One process, one setting,
//! set before any session exists.

use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use tokio::sync::mpsc;

use rupi::agent::session::{AgentSession, Message};
use rupi::provider::{ChatProvider, StreamEvent, StreamResult};
use rupi::rpc::types::{AgentEvent, ModelInfo};

/// Turn the meter off once for this binary, before anything builds a session.
///
/// The system prompt is frozen when a session is constructed, so a flag flipped
/// afterwards would reach the request but not the legend that explains it.
fn meter_off() -> std::path::PathBuf {
    static DIR: OnceLock<std::path::PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        rupi::meter::set_enabled(false);
        let dir = std::env::temp_dir().join(format!("rupi-meter-off-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        rupi::sessions::set_sessions_dir(dir.clone());
        dir
    })
    .clone()
}

struct RecordingProvider {
    requests: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl ChatProvider for RecordingProvider {
    async fn stream_chat(
        &self,
        _model: &str,
        messages: &[Message],
        _reasoning_effort: Option<&str>,
        _signal: tokio::sync::watch::Receiver<bool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, rupi::error::AgentError> {
        self.requests.lock().unwrap().push(messages.to_vec());
        let (tx, rx) = mpsc::channel(4);
        tx.send(StreamEvent::Done(StreamResult {
            content: "all done".to_string(),
            input_tokens: 10,
            output_tokens: 2,
            cost: None,
            reasoning_content: String::new(),
        }))
        .await
        .ok();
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

#[tokio::test]
async fn the_flag_removes_the_line_and_the_legend_together() {
    let dir = meter_off();
    let provider = Arc::new(RecordingProvider {
        requests: Mutex::new(Vec::new()),
    });
    let session = AgentSession::new(
        provider.clone() as Arc<dyn ChatProvider>,
        "mock".to_string(),
        200_000,
        dir.to_string_lossy().to_string(),
        Vec::new(),
        Vec::new(),
    );

    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let _ = session.prompt("do the work", tx).await;
    let _ = drain.await;

    let requests = provider.requests.lock().unwrap().clone();
    assert!(!requests.is_empty());
    for request in &requests {
        for message in request {
            assert!(
                !rupi::meter::is_meter(&message.content),
                "the flag is off and a meter was sent anyway"
            );
        }
        // Half of the change without the other half is worse than neither: a legend
        // for a line that never arrives, or a line nothing explains.
        assert!(
            !request[0].content.contains("Context meter:"),
            "the prompt still explains a line the model will not receive"
        );
    }
    // The last message is the user's own request, exactly as it was before the
    // meter existed.
    assert_eq!(requests[0].last().unwrap().content, "do the work");
}

/// A subagent of an unmetered agent is unmetered too.
///
/// A subagent is a separate process started through the bash tool. It inherits the
/// environment but not the command line, so the switch travels as a variable. This
/// binary runs with the meter off, which makes the real spawn path testable here.
#[test]
fn an_unmetered_agent_tells_its_children_to_stop_metering() {
    meter_off();
    let call = rupi::tools::ToolCall {
        id: "1".to_string(),
        name: "bash".to_string(),
        arguments: serde_json::json!({"command": "echo \"[$RUPI_NO_CONTEXT_METER]\""}),
        raw_arguments: None,
    };
    let result = rupi::tools::execute_tool(&call, &rupi::tools::ToolContext::new());
    assert!(
        result.contains("[1]"),
        "the child was not told to stop metering: {}",
        result
    );
}
