//! Anthropic's Messages API, spoken natively.
//!
//! Not an OpenAI-compatible endpoint with a different host. The protocol differs
//! in every part that matters: the system prompt is a top-level field rather than
//! a message, tools declare an `input_schema` rather than a nested `function`,
//! a tool call is a content block inside the assistant turn, a tool result is a
//! content block inside the next user turn, `max_tokens` is required, and the
//! stream is typed SSE events rather than chat-completion chunks.
//!
//! Rupi reached Anthropic only through a proxy before this. That worked, and it
//! also meant prompt caching, extended thinking and the real token counts were
//! whatever the proxy chose to pass along.

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};

use super::openai::OpenAIConfig;
use super::{ChatProvider, PromptCost, StreamEvent, StreamResult};
use crate::agent::session::Message;
use crate::error::AgentError;
use crate::rpc::types::ModelInfo;
use crate::tools::{self, ToolCall};

/// The API version this client is written against.
///
/// Sent on every request. The version is the contract: the shapes below are the
/// ones this version defines, so it is pinned here rather than left to the
/// server's default.
pub const API_VERSION: &str = "2026-10-21";

/// Where the Messages API lives when nothing else is said.
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com/v1";

/// `max_tokens` is required by this API, and a ceiling the model is not told
/// about. Too low truncates an answer mid-sentence.
const DEFAULT_MAX_TOKENS: u64 = 32_000;

/// Whether a base URL is Anthropic's own API.
///
/// Used to pick this provider without asking the user to say so twice. A proxy
/// on another host stays on the OpenAI path, which is what it speaks.
pub fn is_anthropic_url(base_url: &str) -> bool {
    base_url
        .split("://")
        .nth(1)
        .unwrap_or(base_url)
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .eq_ignore_ascii_case("api.anthropic.com")
}

pub struct AnthropicProvider {
    config: OpenAIConfig,
    client: Client,
    cached_tools: Vec<Value>,
}

impl AnthropicProvider {
    pub fn new(config: OpenAIConfig) -> Self {
        let mut builder = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            // Cap the gap *between* bytes, not the whole request: a long
            // generation is fine, a stream that goes quiet is not.
            .read_timeout(std::time::Duration::from_secs(
                super::openai::stream_idle_timeout(),
            ))
            .user_agent(concat!("rupi/", env!("CARGO_PKG_VERSION")));
        // Zero means no overall limit here, and reqwest reads a zero duration as
        // "already expired": set unconditionally, every request fails at once.
        if config.timeout_secs > 0 {
            builder = builder.timeout(std::time::Duration::from_secs(config.timeout_secs));
        }
        let client = builder.build().unwrap_or_default();
        // Serialized once, so the cached prefix does not move between turns.
        let cached_tools = tools::all_tools()
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        Self {
            config,
            client,
            cached_tools,
        }
    }

    fn url(&self) -> String {
        format!("{}/messages", self.config.base_url.trim_end_matches('/'))
    }

    /// Split rupi's flat history into this API's system field and turns.
    ///
    /// Three shapes have to be rebuilt. The system prompt leaves the message
    /// list entirely. An assistant turn carrying tool calls becomes text blocks
    /// plus `tool_use` blocks. A run of tool results becomes **one** user turn
    /// holding every `tool_result`: splitting parallel results across several
    /// user turns is accepted by the API and quietly teaches the model to stop
    /// calling tools in parallel.
    fn build_request(
        &self,
        model: &str,
        messages: &[Message],
        reasoning_effort: Option<&str>,
        stream: bool,
        with_tools: bool,
        max_tokens: u64,
    ) -> Value {
        let mut system = String::new();
        let mut turns: Vec<Value> = Vec::new();

        for message in messages {
            match message.role.as_str() {
                "system" => {
                    if !system.is_empty() {
                        system.push_str("\n\n");
                    }
                    system.push_str(&message.content);
                }
                "tool" => {
                    let block = json!({
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                        "content": message.content,
                    });
                    // Append to the open user turn when the last one is also
                    // tool results, so parallel calls answer in one turn.
                    let appended = turns
                        .last_mut()
                        .filter(|last| {
                            last["role"] == "user"
                                && last["content"]
                                    .as_array()
                                    .and_then(|blocks| blocks.last())
                                    .is_some_and(|b| b["type"] == "tool_result")
                        })
                        .and_then(|last| last["content"].as_array_mut())
                        .map(|blocks| blocks.push(block.clone()))
                        .is_some();
                    if !appended {
                        turns.push(json!({"role": "user", "content": [block]}));
                    }
                }
                "assistant" => {
                    let mut blocks: Vec<Value> = Vec::new();
                    if !message.content.trim().is_empty() {
                        blocks.push(json!({"type": "text", "text": message.content}));
                    }
                    for call in message.tool_calls.iter().flatten() {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }));
                    }
                    if blocks.is_empty() {
                        // An assistant turn with nothing in it is refused, and
                        // dropping it keeps the alternation this API expects.
                        continue;
                    }
                    turns.push(json!({"role": "assistant", "content": blocks}));
                }
                _ => {
                    if message.content.trim().is_empty() {
                        continue;
                    }
                    turns.push(json!({
                        "role": "user",
                        "content": [{"type": "text", "text": message.content}],
                    }));
                }
            }
        }

        // The cached prefix runs tools, then system, then messages, so the
        // breakpoints go on the end of the system prompt and on the last turn.
        // Four is the limit; two is what an append-only history needs.
        let mut body = json!({
            "model": model,
            "max_tokens": max_tokens,
            "messages": turns,
        });
        if !system.is_empty() {
            body["system"] = json!([{
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }]);
        }
        if let Some(last) = body["messages"]
            .as_array_mut()
            .and_then(|turns| turns.last_mut())
            .and_then(|turn| turn["content"].as_array_mut())
            .and_then(|blocks| blocks.last_mut())
        {
            last["cache_control"] = json!({"type": "ephemeral"});
        }
        if stream {
            body["stream"] = json!(true);
        }
        if with_tools && !self.cached_tools.is_empty() {
            body["tools"] = Value::Array(self.cached_tools.clone());
        }
        if let Some(effort) = reasoning_effort {
            // Adaptive thinking plus an effort level. A fixed `budget_tokens`
            // is rejected outright by every current model, and `disabled` is
            // rejected by some, so "off" leaves the field out instead.
            body["thinking"] = json!({"type": "adaptive"});
            body["output_config"] = json!({"effort": effort});
        }
        body
    }

    fn send(&self, body: &Value) -> reqwest::RequestBuilder {
        self.client
            .post(self.url())
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .json(body)
    }

    fn budget(&self, messages: &[Message]) -> u64 {
        let input = crate::compaction::estimate_total_tokens(messages);
        self.config
            .context_window
            .saturating_sub(input)
            .clamp(1024, DEFAULT_MAX_TOKENS)
    }
}

/// One content block being assembled from the stream.
#[derive(Default)]
struct Block {
    kind: String,
    text: String,
    tool_id: String,
    tool_name: String,
    tool_json: String,
}

#[async_trait]
impl ChatProvider for AnthropicProvider {
    async fn stream_chat(
        &self,
        model: &str,
        messages: &[Message],
        reasoning_effort: Option<&str>,
        mut signal: watch::Receiver<bool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, AgentError> {
        let body = self.build_request(
            model,
            messages,
            reasoning_effort,
            true,
            true,
            self.budget(messages),
        );
        let request = self.send(&body);
        let (tx, rx) = mpsc::channel(256);

        if *signal.borrow() {
            return Err(AgentError::Cancelled);
        }
        let response = tokio::select! {
            sent = request.send() => sent.map_err(AgentError::Http)?,
            _ = signal.changed() => return Err(AgentError::Cancelled),
        };
        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(AgentError::Api {
                message,
                status_code: status.as_u16(),
            });
        }

        tokio::spawn(async move {
            let mut stream = response.bytes_stream();
            let mut buffer = String::new();
            let mut blocks: std::collections::BTreeMap<u64, Block> = Default::default();
            let mut input_tokens = 0u64;
            let mut output_tokens = 0u64;
            let mut cache_read = 0u64;
            let mut cache_write = 0u64;
            let mut stop_reason: Option<String> = None;
            let mut finished = false;

            'outer: loop {
                let chunk = tokio::select! {
                    next = stream.next() => match next {
                        Some(Ok(bytes)) => bytes,
                        Some(Err(e)) => {
                            let _ = tx.send(StreamEvent::Error(e.to_string())).await;
                            return;
                        }
                        None => break,
                    },
                    _ = signal.changed() => {
                        let _ = tx.send(StreamEvent::Error("cancelled".into())).await;
                        return;
                    }
                };
                buffer.push_str(&String::from_utf8_lossy(&chunk));

                while let Some(at) = buffer.find('\n') {
                    let line = buffer[..at].trim_end_matches('\r').to_string();
                    buffer.drain(..=at);
                    let Some(payload) = line.strip_prefix("data:") else {
                        // `event:` lines name what follows; the payload carries
                        // its own `type`, so they are not needed.
                        continue;
                    };
                    let payload = payload.trim();
                    if payload.is_empty() {
                        continue;
                    }
                    let Ok(event) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };
                    match event["type"].as_str().unwrap_or("") {
                        "message_start" => {
                            let usage = &event["message"]["usage"];
                            input_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
                            cache_read = usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
                            cache_write =
                                usage["cache_creation_input_tokens"].as_u64().unwrap_or(0);
                            if let Some(id) = event["message"]["id"].as_str() {
                                let _ = tx.send(StreamEvent::GenerationId(id.to_string())).await;
                            }
                        }
                        "content_block_start" => {
                            let index = event["index"].as_u64().unwrap_or(0);
                            let start = &event["content_block"];
                            blocks.insert(
                                index,
                                Block {
                                    kind: start["type"].as_str().unwrap_or("text").to_string(),
                                    text: start["text"].as_str().unwrap_or("").to_string(),
                                    tool_id: start["id"].as_str().unwrap_or("").to_string(),
                                    tool_name: start["name"].as_str().unwrap_or("").to_string(),
                                    tool_json: String::new(),
                                },
                            );
                        }
                        "content_block_delta" => {
                            let index = event["index"].as_u64().unwrap_or(0);
                            let delta = &event["delta"];
                            let block = blocks.entry(index).or_default();
                            match delta["type"].as_str().unwrap_or("") {
                                "text_delta" => {
                                    if let Some(text) = delta["text"].as_str() {
                                        block.text.push_str(text);
                                        let _ = tx.send(StreamEvent::Delta(text.to_string())).await;
                                    }
                                }
                                "thinking_delta" => {
                                    if let Some(text) = delta["thinking"].as_str() {
                                        block.text.push_str(text);
                                        let _ =
                                            tx.send(StreamEvent::Reasoning(text.to_string())).await;
                                    }
                                }
                                "input_json_delta" => {
                                    if let Some(part) = delta["partial_json"].as_str() {
                                        block.tool_json.push_str(part);
                                    }
                                }
                                _ => {}
                            }
                        }
                        "message_delta" => {
                            if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                                stop_reason = Some(reason.to_string());
                            }
                            if let Some(count) = event["usage"]["output_tokens"].as_u64() {
                                output_tokens = count;
                            }
                        }
                        "message_stop" => {
                            finished = true;
                            break 'outer;
                        }
                        "error" => {
                            let message = event["error"]["message"]
                                .as_str()
                                .unwrap_or("the provider reported an error")
                                .to_string();
                            let _ = tx.send(StreamEvent::Error(message)).await;
                            return;
                        }
                        _ => {}
                    }
                }
            }

            let mut text = String::new();
            let mut reasoning = String::new();
            let mut calls: Vec<ToolCall> = Vec::new();
            for block in blocks.into_values() {
                match block.kind.as_str() {
                    "thinking" | "redacted_thinking" => reasoning.push_str(&block.text),
                    "tool_use" => {
                        let arguments = serde_json::from_str(&block.tool_json)
                            .unwrap_or(Value::Object(Default::default()));
                        let raw_arguments = if block.tool_json.trim().is_empty()
                            || serde_json::from_str::<Value>(&block.tool_json).is_ok()
                        {
                            None
                        } else {
                            // Kept so a truncated call can be reported as
                            // truncated rather than as an empty one.
                            Some(block.tool_json.clone())
                        };
                        calls.push(ToolCall {
                            id: block.tool_id,
                            name: block.tool_name,
                            arguments,
                            raw_arguments,
                        });
                    }
                    _ => text.push_str(&block.text),
                }
            }

            // Cache reads and writes are input the account paid for, in one
            // bucket or another. Leaving them out of the count makes a cached
            // turn look like a tiny one.
            let total_input = input_tokens + cache_read + cache_write;
            let cost = (cache_read > 0 || cache_write > 0).then(|| PromptCost {
                prompt_cost: 0.0,
                completion_cost: 0.0,
                ..Default::default()
            });

            if !calls.is_empty() {
                let _ = tx
                    .send(StreamEvent::ToolCalls {
                        calls,
                        content: text,
                        input_tokens: total_input,
                        output_tokens,
                        cost,
                        finish_reason: stop_reason.clone(),
                        reasoning_content: reasoning,
                    })
                    .await;
                return;
            }

            if !finished {
                // No `message_stop` means the stream was cut, and half an answer
                // must not be reported as a whole one.
                let _ = tx
                    .send(StreamEvent::Error(format!(
                        "{}: the stream ended without message_stop",
                        super::openai::TRUNCATED_PREFIX
                    )))
                    .await;
                return;
            }

            let _ = tx
                .send(StreamEvent::Done(StreamResult {
                    content: text,
                    input_tokens: total_input,
                    output_tokens,
                    cost,
                    reasoning_content: reasoning,
                }))
                .await;
        });

        Ok(rx)
    }

    async fn complete(&self, model: &str, messages: &[Message]) -> Result<String, AgentError> {
        self.complete_with(model, messages, false).await
    }

    async fn complete_aligned(
        &self,
        model: &str,
        messages: &[Message],
    ) -> Result<String, AgentError> {
        // With the tool schemas, so the request is a genuine prefix of the last
        // streamed one and the cache is reused. They sit before the system
        // prompt in the cached prefix, so leaving them out moves everything.
        self.complete_with(model, messages, true).await
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            provider: "anthropic".into(),
            id: self.config.model.clone(),
            context_window: self.config.context_window,
            reasoning: self.config.reasoning,
        }
    }

    async fn list_models(&self) -> Result<Vec<String>, AgentError> {
        let url = format!("{}/models", self.config.base_url.trim_end_matches('/'));
        let response = self
            .client
            .get(&url)
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", API_VERSION)
            .send()
            .await
            .map_err(AgentError::Http)?;
        let status = response.status();
        if !status.is_success() {
            return Err(AgentError::Api {
                message: format!("{} does not list its models", url),
                status_code: status.as_u16(),
            });
        }
        let body: Value = response.json().await.map_err(AgentError::Http)?;
        let mut ids: Vec<String> = body["data"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(|entry| entry["id"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        ids.sort();
        Ok(ids)
    }
}

impl AnthropicProvider {
    async fn complete_with(
        &self,
        model: &str,
        messages: &[Message],
        with_tools: bool,
    ) -> Result<String, AgentError> {
        let body = self.build_request(
            model,
            messages,
            None,
            false,
            with_tools,
            self.budget(messages),
        );
        let response = self.send(&body).send().await.map_err(AgentError::Http)?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(AgentError::Api {
                message,
                status_code: status.as_u16(),
            });
        }
        let body: Value = response.json().await.map_err(AgentError::Http)?;
        Ok(body["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|block| block["type"] == "text")
                    .filter_map(|block| block["text"].as_str())
                    .collect::<String>()
            })
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolCall;

    fn provider() -> AnthropicProvider {
        AnthropicProvider::new(OpenAIConfig {
            base_url: DEFAULT_BASE_URL.to_string(),
            api_key: "k".to_string(),
            model: "claude-opus-5-5".to_string(),
            context_window: 200_000,
            reasoning: true,
            timeout_secs: 60,
        })
    }

    fn body(messages: &[Message], effort: Option<&str>) -> Value {
        provider().build_request("claude-opus-5-5", messages, effort, true, true, 4096)
    }

    #[test]
    fn the_host_decides_which_protocol_is_spoken() {
        assert!(is_anthropic_url("https://api.anthropic.com/v1"));
        assert!(is_anthropic_url("https://API.ANTHROPIC.COM/v1/"));
        // A proxy speaks OpenAI-compatible: it is not this protocol, whatever
        // it has in its path.
        assert!(!is_anthropic_url("https://openrouter.ai/api/v1"));
        assert!(!is_anthropic_url(
            "https://my-proxy.example.com/api.anthropic.com/v1"
        ));
        assert!(!is_anthropic_url("http://127.0.0.1:8000/v1"));
    }

    #[test]
    fn the_system_prompt_leaves_the_message_list() {
        // It is a top-level field here. Left as a message, the API refuses the
        // request outright: `system` is not a role it accepts.
        let wire = body(
            &[
                Message::new("system", "be helpful"),
                Message::new("user", "hello"),
            ],
            None,
        );
        assert_eq!(wire["system"][0]["text"], "be helpful");
        assert_eq!(wire["system"][0]["cache_control"]["type"], "ephemeral");
        let turns = wire["messages"].as_array().unwrap();
        assert_eq!(turns.len(), 1, "the system prompt stayed in the turns");
        assert_eq!(turns[0]["role"], "user");
    }

    #[test]
    fn tools_declare_an_input_schema_and_no_function_wrapper() {
        let wire = body(&[Message::new("user", "hi")], None);
        let tools = wire["tools"].as_array().expect("tools is a list");
        assert!(!tools.is_empty());
        for tool in tools {
            assert!(tool["name"].is_string(), "{:?}", tool);
            assert!(tool["input_schema"].is_object(), "{:?}", tool);
            assert!(
                tool.get("function").is_none() && tool.get("type").is_none(),
                "an OpenAI-shaped tool went to the Messages API: {:?}",
                tool
            );
        }
    }

    #[test]
    fn a_tool_call_and_its_result_become_content_blocks() {
        let mut assistant = Message::new("assistant", "checking");
        assistant.tool_calls = Some(vec![ToolCall {
            id: "toolu_1".into(),
            name: "ls".into(),
            arguments: serde_json::json!({"path": "."}),
            raw_arguments: None,
        }]);
        let mut result = Message::new("tool", "a.txt");
        result.tool_call_id = Some("toolu_1".into());

        let wire = body(&[Message::new("user", "list it"), assistant, result], None);
        let turns = wire["messages"].as_array().unwrap();
        assert_eq!(turns[1]["role"], "assistant");
        assert_eq!(turns[1]["content"][0]["type"], "text");
        assert_eq!(turns[1]["content"][1]["type"], "tool_use");
        assert_eq!(turns[1]["content"][1]["id"], "toolu_1");
        assert_eq!(turns[1]["content"][1]["input"]["path"], ".");
        // The result is a block in the NEXT USER turn, not a role of its own.
        assert_eq!(turns[2]["role"], "user");
        assert_eq!(turns[2]["content"][0]["type"], "tool_result");
        assert_eq!(turns[2]["content"][0]["tool_use_id"], "toolu_1");
    }

    #[test]
    fn parallel_tool_results_answer_in_one_turn() {
        // Splitting them across several user turns is accepted and quietly
        // teaches the model to stop calling tools in parallel.
        let mut assistant = Message::new("assistant", "");
        assistant.tool_calls = Some(vec![
            ToolCall {
                id: "toolu_1".into(),
                name: "ls".into(),
                arguments: serde_json::json!({}),
                raw_arguments: None,
            },
            ToolCall {
                id: "toolu_2".into(),
                name: "ls".into(),
                arguments: serde_json::json!({}),
                raw_arguments: None,
            },
        ]);
        let mut first = Message::new("tool", "one");
        first.tool_call_id = Some("toolu_1".into());
        let mut second = Message::new("tool", "two");
        second.tool_call_id = Some("toolu_2".into());

        let wire = body(
            &[Message::new("user", "go"), assistant, first, second],
            None,
        );
        let turns = wire["messages"].as_array().unwrap();
        assert_eq!(
            turns.len(),
            3,
            "the two results were split across turns: {:?}",
            turns
        );
        let blocks = turns[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2, "both results must ride in one user turn");
        assert_eq!(blocks[0]["tool_use_id"], "toolu_1");
        assert_eq!(blocks[1]["tool_use_id"], "toolu_2");
    }

    #[test]
    fn max_tokens_is_always_sent() {
        // Required by this API. Left out, every request is refused.
        let wire = body(&[Message::new("user", "hi")], None);
        assert!(
            wire["max_tokens"].as_u64().is_some_and(|n| n > 0),
            "max_tokens is missing or zero: {}",
            wire
        );
    }

    #[test]
    fn thinking_is_adaptive_with_an_effort_and_absent_when_off() {
        // A fixed `budget_tokens` is rejected outright by every current model,
        // and `disabled` by some, so off leaves the field out rather than
        // sending a value.
        let off = body(&[Message::new("user", "hi")], None);
        assert!(off.get("thinking").is_none(), "{}", off);
        assert!(off.get("output_config").is_none(), "{}", off);

        let on = body(&[Message::new("user", "hi")], Some("high"));
        assert_eq!(on["thinking"]["type"], "adaptive");
        assert_eq!(on["output_config"]["effort"], "high");
        assert!(
            on["thinking"].get("budget_tokens").is_none(),
            "a thinking budget was sent, which these models refuse"
        );
    }

    #[test]
    fn the_cache_breakpoints_are_the_prefix_and_the_tail() {
        // The cached prefix runs tools, then system, then messages, so the end
        // of the system prompt and the last turn are the two that matter. Four
        // is the limit, and an append-only history needs two.
        let wire = body(
            &[
                Message::new("system", "be helpful"),
                Message::new("user", "one"),
                Message::new("assistant", "two"),
                Message::new("user", "three"),
            ],
            None,
        );
        assert_eq!(wire["system"][0]["cache_control"]["type"], "ephemeral");
        let turns = wire["messages"].as_array().unwrap();
        let marked: Vec<usize> = turns
            .iter()
            .enumerate()
            .filter(|(_, turn)| {
                turn["content"]
                    .as_array()
                    .and_then(|blocks| blocks.last())
                    .is_some_and(|block| block.get("cache_control").is_some())
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            marked,
            vec![turns.len() - 1],
            "breakpoints landed on {:?} of {} turns",
            marked,
            turns.len()
        );
    }

    #[test]
    fn an_empty_assistant_turn_is_dropped() {
        // A turn with no blocks is refused, and dropping it keeps the
        // alternation this API expects.
        let wire = body(
            &[
                Message::new("user", "one"),
                Message::new("assistant", "   "),
                Message::new("user", "two"),
            ],
            None,
        );
        let turns = wire["messages"].as_array().unwrap();
        assert_eq!(
            turns.len(),
            2,
            "an empty assistant turn was sent: {:?}",
            turns
        );
        assert!(turns.iter().all(|turn| turn["role"] == "user"));
    }
}
