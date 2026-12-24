use serde::{Deserialize, Serialize};

/// Thinking level for model reasoning.
pub type ThinkingLevel = String;

/// Image content reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageContent {
    #[serde(rename = "type")]
    pub content_type: String,
    pub data: Option<String>,
    pub url: Option<String>,
    pub media_type: Option<String>,
}

/// A message in the conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentMessage {
    pub role: String,
    pub content: Vec<MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageContent {
    #[serde(rename = "type")]
    pub content_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub total_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<PromptCostData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptCostData {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cost: Option<f64>,
}

impl PromptCostData {
    /// The cost a provider reported, or `None` when it reported none of it.
    pub fn from_parts(
        prompt_cost: Option<f64>,
        completion_cost: Option<f64>,
        total_cost: Option<f64>,
    ) -> Option<Self> {
        (prompt_cost.is_some() || completion_cost.is_some() || total_cost.is_some()).then_some(
            PromptCostData {
                prompt_cost,
                completion_cost,
                total_cost,
            },
        )
    }
}

fn add_cost(sum: &mut Option<f64>, part: Option<f64>) {
    if let Some(part) = part {
        *sum.get_or_insert(0.0) += part;
    }
}

/// The usage of every model call in one run, for its `agent_end`.
///
/// Fed every event a run emits, in order. Each `message_end` adds its usage,
/// and the next `agent_end` carries the sum and starts a new one. A run whose
/// calls reported no usage leaves `agent_end` exactly as it always was.
#[derive(Debug, Default)]
pub struct RunUsage {
    usage: Option<Usage>,
}

impl RunUsage {
    pub fn observe(&mut self, event: &mut AgentEvent) {
        match event {
            AgentEvent::MessageEnd { message, .. } => {
                let Some(part) = message.usage.as_ref() else {
                    return;
                };
                let sum = self.usage.get_or_insert(Usage {
                    input: 0,
                    output: 0,
                    total_tokens: 0,
                    cost: None,
                });
                sum.input += part.input;
                sum.output += part.output;
                sum.total_tokens += part.total_tokens;
                if let Some(cost) = part.cost.as_ref() {
                    let total = sum.cost.get_or_insert(PromptCostData {
                        prompt_cost: None,
                        completion_cost: None,
                        total_cost: None,
                    });
                    add_cost(&mut total.prompt_cost, cost.prompt_cost);
                    add_cost(&mut total.completion_cost, cost.completion_cost);
                    add_cost(&mut total.total_cost, cost.total_cost);
                }
            }
            AgentEvent::AgentEnd { usage, .. } => {
                if usage.is_none() {
                    *usage = self.usage.take();
                } else {
                    self.usage = None;
                }
            }
            _ => {}
        }
    }
}

/// Model information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub provider: String,
    pub id: String,
    pub context_window: u64,
    pub reasoning: bool,
}

/// RPC commands sent to stdin.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RpcCommand {
    Ping {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Prompt {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<ImageContent>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[serde(rename = "streamingBehavior", alias = "streaming_behavior")]
        streaming_behavior: Option<String>,
    },
    Steer {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<ImageContent>>,
    },
    FollowUp {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        images: Option<Vec<ImageContent>>,
    },
    Abort {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    NewSession {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_session: Option<String>,
    },
    GetState {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    SetModel {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        provider: String,
        model_id: String,
    },
    CycleModel {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    GetAvailableModels {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    SetThinkingLevel {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        level: ThinkingLevel,
    },
    CycleThinkingLevel {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Compact {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        custom_instructions: Option<String>,
    },
    SetAutoCompaction {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        enabled: bool,
    },
    GetMessages {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// Every message the transcript holds, compaction included.
    GetTranscript {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// Stop the running command, and let the turn continue.
    AbortBash {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// Drop every queued steer and follow-up.
    ClearQueue {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    ListSessions {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    SetLoop {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        message: String,
    },
    StopLoop {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
}

/// RPC responses emitted to stdout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub response_type: String,
    pub command: String,
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl RpcResponse {
    pub fn success(id: Option<String>, command: &str, data: Option<serde_json::Value>) -> Self {
        RpcResponse {
            id,
            response_type: "response".to_string(),
            command: command.to_string(),
            success: true,
            data,
            error: None,
        }
    }

    pub fn error(id: Option<String>, command: &str, message: String) -> Self {
        RpcResponse {
            id,
            response_type: "response".to_string(),
            command: command.to_string(),
            success: false,
            data: None,
            error: Some(message),
        }
    }

    pub fn to_json_line(&self) -> String {
        serialize_json_line(self)
    }
}

/// Session state snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelInfo>,
    pub thinking_level: ThinkingLevel,
    pub is_streaming: bool,
    pub is_compacting: bool,
    pub steering_mode: String,
    pub follow_up_mode: String,
    pub auto_compaction_enabled: bool,
    pub message_count: usize,
    pub pending_message_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_file: Option<String>,
}

/// Agent event types streamed during prompt execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    GenerationId {
        id: String,
        timestamp: u64,
    },
    AgentStart {
        timestamp: u64,
    },
    TurnStart {
        timestamp: u64,
    },
    MessageStart {
        message: AgentMessage,
        timestamp: u64,
    },
    MessageUpdate {
        assistant_message_event: AssistantMessageEvent,
        timestamp: u64,
    },
    MessageEnd {
        message: AgentMessage,
        timestamp: u64,
    },
    TurnEnd {
        timestamp: u64,
    },
    AgentEnd {
        timestamp: u64,
        /// What every model call of the run used and cost, summed.
        ///
        /// Present when at least one call reported usage. Added in 0.26.2.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
    },
    ToolExecutionStart {
        tool_name: String,
        arguments: serde_json::Value,
        timestamp: u64,
    },
    ToolExecutionEnd {
        tool_name: String,
        result: String,
        timestamp: u64,
    },
    /// Output a tool produced while it was still running.
    ///
    /// A build or a test suite says what it is doing for minutes before it
    /// finishes. Without this a caller saw nothing until the tool returned, so a
    /// long command was indistinguishable from a hung one.
    ToolExecutionUpdate {
        tool_name: String,
        /// `stdout`, `stderr`, or `status` for the harness reporting that a
        /// command is still alive while printing nothing.
        stream: String,
        chunk: String,
        timestamp: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantMessageEvent {
    TextDelta { delta: String },
    ThinkingDelta { delta: String },
}

use super::jsonl::serialize_json_line;

impl AgentEvent {
    pub fn to_json_line(&self) -> String {
        serialize_json_line(self)
    }

    pub fn generation_id(id: String) -> Self {
        AgentEvent::GenerationId {
            id,
            timestamp: now_millis(),
        }
    }

    pub fn agent_start() -> Self {
        AgentEvent::AgentStart {
            timestamp: now_millis(),
        }
    }

    pub fn turn_start() -> Self {
        AgentEvent::TurnStart {
            timestamp: now_millis(),
        }
    }

    pub fn message_start(message: AgentMessage) -> Self {
        AgentEvent::MessageStart {
            message,
            timestamp: now_millis(),
        }
    }

    pub fn message_update(delta: String) -> Self {
        AgentEvent::MessageUpdate {
            assistant_message_event: AssistantMessageEvent::TextDelta { delta },
            timestamp: now_millis(),
        }
    }

    pub fn reasoning_update(delta: String) -> Self {
        AgentEvent::MessageUpdate {
            assistant_message_event: AssistantMessageEvent::ThinkingDelta { delta },
            timestamp: now_millis(),
        }
    }

    pub fn message_end(message: AgentMessage) -> Self {
        AgentEvent::MessageEnd {
            message,
            timestamp: now_millis(),
        }
    }

    pub fn turn_end() -> Self {
        AgentEvent::TurnEnd {
            timestamp: now_millis(),
        }
    }

    pub fn agent_end() -> Self {
        AgentEvent::AgentEnd {
            timestamp: now_millis(),
            usage: None,
        }
    }

    pub fn tool_execution_start(tool_name: String, arguments: serde_json::Value) -> Self {
        AgentEvent::ToolExecutionStart {
            tool_name,
            arguments,
            timestamp: now_millis(),
        }
    }

    pub fn tool_execution_update(tool_name: String, stream: &str, chunk: String) -> Self {
        AgentEvent::ToolExecutionUpdate {
            tool_name,
            stream: stream.to_string(),
            chunk,
            timestamp: now_millis(),
        }
    }

    pub fn tool_execution_end(tool_name: String, result: String) -> Self {
        AgentEvent::ToolExecutionEnd {
            tool_name,
            result,
            timestamp: now_millis(),
        }
    }
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rpc_response_success() {
        let resp = RpcResponse::success(Some("1".into()), "ping", None);
        assert_eq!(resp.id.as_deref(), Some("1"));
        assert_eq!(resp.command, "ping");
        assert!(resp.success);
        assert!(resp.data.is_none());
    }

    #[test]
    fn test_rpc_response_success_with_data() {
        let data = serde_json::json!({"key": "value"});
        let resp = RpcResponse::success(Some("2".into()), "get_state", Some(data.clone()));
        assert_eq!(resp.data, Some(data));
    }

    #[test]
    fn test_rpc_response_error() {
        let resp = RpcResponse::error(Some("3".into()), "prompt", "Something went wrong".into());
        assert!(!resp.success);
        assert_eq!(resp.error.as_deref(), Some("Something went wrong"));
    }

    #[test]
    fn test_serialize_roundtrip() {
        let resp = RpcResponse::success(None, "ping", None);
        let json = resp.to_json_line();
        let parsed: RpcResponse = serde_json::from_str(json.trim()).unwrap();
        assert_eq!(parsed.command, "ping");
        assert!(parsed.success);
    }

    #[test]
    fn test_deserialize_command_prompt() {
        let json = r#"{"type":"prompt","id":"req_1","message":"Hello","images":null}"#;
        let cmd: RpcCommand = serde_json::from_str(json).unwrap();
        match cmd {
            RpcCommand::Prompt { id, message, .. } => {
                assert_eq!(id, Some("req_1".into()));
                assert_eq!(message, "Hello");
            }
            _ => panic!("Expected Prompt command"),
        }
    }

    #[test]
    fn test_deserialize_command_get_state() {
        let json = r#"{"type":"get_state","id":"req_2"}"#;
        let cmd: RpcCommand = serde_json::from_str(json).unwrap();
        assert!(matches!(cmd, RpcCommand::GetState { .. }));
    }

    #[test]
    fn test_deserialize_command_new_session() {
        let json = r#"{"type":"new_session","id":"req_3"}"#;
        let cmd: RpcCommand = serde_json::from_str(json).unwrap();
        assert!(matches!(cmd, RpcCommand::NewSession { .. }));
    }

    #[test]
    fn test_deserialize_command_set_model() {
        let json = r#"{"type":"set_model","id":"req_4","provider":"openai-compatible","model_id":"gpt-4"}"#;
        let cmd: RpcCommand = serde_json::from_str(json).unwrap();
        match cmd {
            RpcCommand::SetModel {
                provider, model_id, ..
            } => {
                assert_eq!(provider, "openai-compatible");
                assert_eq!(model_id, "gpt-4");
            }
            _ => panic!("Expected SetModel command"),
        }
    }

    #[test]
    fn test_deserialize_command_abort() {
        let json = r#"{"type":"abort","id":"req_5"}"#;
        let cmd: RpcCommand = serde_json::from_str(json).unwrap();
        assert!(matches!(cmd, RpcCommand::Abort { .. }));
    }

    #[test]
    fn test_agent_event_serialization() {
        let event = AgentEvent::agent_start();
        let json = event.to_json_line();
        let parsed: serde_json::Value = serde_json::from_str(json.trim()).unwrap();
        assert_eq!(parsed["type"], "agent_start");
        assert!(parsed["timestamp"].as_u64().is_some());
    }
}

#[cfg(test)]
mod run_usage_tests {
    use super::*;

    fn end(input: u64, output: u64, cost: Option<f64>) -> AgentEvent {
        AgentEvent::message_end(AgentMessage {
            role: "assistant".into(),
            content: vec![],
            model: None,
            usage: Some(Usage {
                input,
                output,
                total_tokens: input + output,
                cost: PromptCostData::from_parts(cost, None, cost),
            }),
            stop_reason: Some("tool_calls".into()),
        })
    }

    #[test]
    fn agent_end_carries_the_sum_of_the_run() {
        let mut run = RunUsage::default();
        for mut event in [
            end(10, 2, Some(0.01)),
            end(20, 3, Some(0.02)),
            end(5, 1, None),
        ] {
            run.observe(&mut event);
        }
        let mut done = AgentEvent::agent_end();
        run.observe(&mut done);
        let wire: serde_json::Value = serde_json::from_str(&done.to_json_line()).unwrap();
        assert_eq!(wire["type"], "agent_end");
        assert_eq!(wire["usage"]["input"], 35);
        assert_eq!(wire["usage"]["output"], 6);
        assert_eq!(wire["usage"]["total_tokens"], 41);
        let total = wire["usage"]["cost"]["total_cost"].as_f64().unwrap();
        assert!((total - 0.03).abs() < 1e-9, "{}", total);

        // The next run starts from nothing.
        let mut next = AgentEvent::agent_end();
        run.observe(&mut next);
        let wire: serde_json::Value = serde_json::from_str(&next.to_json_line()).unwrap();
        assert!(wire.get("usage").is_none(), "{}", wire);
    }

    #[test]
    fn agent_end_without_usage_is_the_event_it_always_was() {
        let mut run = RunUsage::default();
        let mut done = AgentEvent::agent_end();
        run.observe(&mut done);
        let wire: serde_json::Value = serde_json::from_str(&done.to_json_line()).unwrap();
        let keys: Vec<&String> = wire.as_object().unwrap().keys().collect();
        assert_eq!(keys.len(), 2, "{}", wire);
        assert!(wire.get("timestamp").is_some());
        // And an old line still reads.
        let old: AgentEvent =
            serde_json::from_str(r#"{"type":"agent_end","timestamp":1}"#).unwrap();
        assert!(matches!(old, AgentEvent::AgentEnd { usage: None, .. }));
    }

    #[test]
    fn a_run_with_tokens_but_no_price_has_no_cost() {
        let mut run = RunUsage::default();
        let mut e = end(1, 1, None);
        run.observe(&mut e);
        let mut done = AgentEvent::agent_end();
        run.observe(&mut done);
        let wire: serde_json::Value = serde_json::from_str(&done.to_json_line()).unwrap();
        assert_eq!(wire["usage"]["input"], 1);
        assert!(wire["usage"].get("cost").is_none());
    }
}
