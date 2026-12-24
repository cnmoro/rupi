use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use super::{ChatProvider, StreamEvent, StreamResult};
use crate::agent::session::Message;
use crate::error::AgentError;
use crate::rpc::types::ModelInfo;
use crate::tools::{self, ToolCall};

/// Configuration for an OpenAI-compatible provider.
#[derive(Debug, Clone)]
pub struct OpenAIConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    pub reasoning: bool,
    pub timeout_secs: u64,
}

/// OpenAI chat completion request body.
#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<serde_json::Value>,
    /// How hard a reasoning model must think, in OpenAI's spelling.
    ///
    /// Left out entirely unless the session asks for a level, because a server
    /// that rejects unknown fields answers 400 to the whole request. Off is the
    /// default, so a user who does not ask for reasoning sends exactly the bytes
    /// that worked before this field existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    /// OpenAI's way to ask for token usage on a streamed answer.
    ///
    /// Sent only to hosts known to accept it (see `usage_fields`), for the same
    /// reason as `reasoning_effort`: a strict server rejects a field it does
    /// not know with a 400 on the whole request.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<serde_json::Value>,
    /// OpenRouter's way to ask for usage, cost included.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallData>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    /// Hint to the server to cache the KV state for this message and all preceding ones.
    /// Supported by servers that implement Anthropic-style prompt caching.
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ToolCallData {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: ToolCallFunction,
}

#[derive(Debug, Serialize)]
struct ToolCallFunction {
    name: String,
    arguments: String,
}

/// OpenAI chat completion streaming chunk.
#[derive(Debug, Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<ChunkChoice>,
    #[serde(default)]
    usage: Option<ChunkUsage>,
}

#[derive(Debug, Deserialize)]
struct ChunkChoice {
    #[serde(default)]
    delta: ChunkDelta,
    #[serde(rename = "finish_reason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChunkToolCall>>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkToolCall {
    /// Absent on backends that only send it with the first fragment of a call.
    ///
    /// Defaulting a missing index to zero pointed every such fragment at the first
    /// call: a second call's id and name overwrote the first's, and both calls'
    /// argument text concatenated into one string that was no longer valid JSON.
    /// The first call vanished with no error.
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<ChunkToolCallFunction>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkToolCallFunction {
    #[serde(default)]
    name: Option<String>,
    /// Usually a fragment of a JSON string. Some gateways send the whole
    /// arguments as a JSON object instead, or `null`.
    ///
    /// Typed as a `String`, an object failed to deserialize, and the failure
    /// threw away the whole chunk it came in: the call's id, its name and any
    /// text beside it vanished with no error, and the call that remained had no
    /// arguments at all.
    #[serde(default)]
    arguments: Option<serde_json::Value>,
}

/// Token counts and price, as the provider reports them.
///
/// Every field is optional and nullable. A `null` in a `u64` field failed the
/// whole chunk, and with it the usage of the call.
#[derive(Debug, Default, Deserialize)]
struct ChunkUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
    #[serde(default)]
    cost: Option<serde_json::Value>,
}

impl ChunkUsage {
    /// The price, whether it came as a number or as a numeric string.
    fn cost(&self) -> Option<f64> {
        match self.cost.as_ref()? {
            serde_json::Value::Number(n) => n.as_f64(),
            serde_json::Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }
    }
}

/// Accumulated tool call during streaming.
#[derive(Debug, Default)]
struct AccumulatedToolCall {
    /// The `index` the provider gave the call, when it gave one.
    ///
    /// A key, not a position. Anthropic models behind OpenRouter number a call
    /// after the text block before it, so the first call can arrive as index 1.
    /// Used as a position, that left an empty call at 0, with no name and no id.
    index: Option<usize>,
    id: String,
    name: String,
    arguments: String,
}

/// Whether `text` is one complete JSON value and nothing else.
fn is_complete_json(text: &str) -> bool {
    !text.trim().is_empty() && serde_json::from_str::<serde_json::Value>(text).is_ok()
}

impl AccumulatedToolCall {
    /// Add one `arguments` fragment from a delta.
    fn add_arguments(&mut self, fragment: &serde_json::Value) {
        match fragment {
            serde_json::Value::Null => {}
            serde_json::Value::String(text) => self.add_argument_text(text),
            // The whole arguments, sent as an object rather than as text.
            other => {
                let text = other.to_string();
                self.add_argument_text(&text);
            }
        }
    }

    fn add_argument_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let held = self.arguments.trim();
        // A gateway that restates the finished arguments in a last chunk, after
        // streaming them, would otherwise double them into invalid JSON. Two
        // complete values in a row are never one call's argument text.
        //
        // An opening `{}` that real fragments then follow is a placeholder, not
        // arguments: appending to it produced `{}{"file_path": ...`.
        let restated = is_complete_json(held) && is_complete_json(text);
        let placeholder = held == "{}" && text.trim_start().starts_with('{');
        if restated || placeholder {
            self.arguments = text.to_string();
        } else {
            self.arguments.push_str(text);
        }
    }
}

/// Find, or open, the slot a tool-call fragment belongs to.
fn tool_call_slot(
    tool_calls: &mut Vec<AccumulatedToolCall>,
    index: Option<usize>,
    id: Option<&str>,
) -> usize {
    let id = id.filter(|id| !id.is_empty());
    match index {
        Some(index) => {
            if let Some(slot) = tool_calls.iter().position(|c| c.index == Some(index)) {
                return slot;
            }
            tool_calls.push(AccumulatedToolCall {
                index: Some(index),
                ..Default::default()
            });
            tool_calls.len() - 1
        }
        // With no index, a fragment belongs to the call being accumulated. Only
        // an id that DIFFERS from the open call starts a new one: some servers
        // repeat the same id on every fragment, and treating each repeat as a
        // new call split one call into several, each holding a piece of the
        // arguments and none of them valid JSON.
        None => {
            let open = tool_calls.last().map(|last| last.id.as_str()).unwrap_or("");
            let starts_new = match id {
                Some(id) => !open.is_empty() && id != open,
                None => false,
            };
            if tool_calls.is_empty() || starts_new {
                tool_calls.push(AccumulatedToolCall::default());
            }
            tool_calls.len() - 1
        }
    }
}

/// Apply one streamed tool-call fragment.
fn accumulate_tool_call(tool_calls: &mut Vec<AccumulatedToolCall>, tc: ChunkToolCall) {
    let slot = tool_call_slot(tool_calls, tc.index, tc.id.as_deref());
    let acc = &mut tool_calls[slot];
    // An empty id or name on a later fragment is "no change", not a value. Taken
    // as a value, it erased what the first fragment said.
    if let Some(id) = tc.id.filter(|id| !id.is_empty()) {
        acc.id = id;
    }
    if let Some(func) = tc.function {
        if let Some(name) = func.name.filter(|name| !name.is_empty()) {
            acc.name = name;
        }
        if let Some(args) = func.arguments {
            acc.add_arguments(&args);
        }
    }
}

/// Parse a call's accumulated argument text.
///
/// Returns the arguments, and the raw text when it could not be read as JSON so
/// a truncated `write` can still be recovered.
fn parse_tool_arguments(raw: &str) -> (serde_json::Value, Option<String>) {
    let trimmed = raw.trim();
    // No arguments at all is an empty object. As `null` it was sent back to the
    // provider as the text "null" in the next request, which strict gateways
    // reject, and a call that needs no arguments read as a broken one.
    if trimmed.is_empty() {
        return (serde_json::json!({}), None);
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(serde_json::Value::Null) => (serde_json::json!({}), None),
        Ok(serde_json::Value::String(inner)) => {
            // Encoded twice: a JSON string holding the JSON object.
            match serde_json::from_str::<serde_json::Value>(&inner) {
                Ok(value @ serde_json::Value::Object(_)) => (value, None),
                _ => (serde_json::Value::String(inner), Some(raw.to_string())),
            }
        }
        Ok(value @ serde_json::Value::Object(_)) => (value, None),
        Ok(other) => (other, Some(raw.to_string())),
        Err(_) => {
            // The same object sent twice in a row reads as one.
            let mut values =
                serde_json::Deserializer::from_str(trimmed).into_iter::<serde_json::Value>();
            if let Some(Ok(first @ serde_json::Value::Object(_))) = values.next() {
                let rest: Result<Vec<_>, _> = values.collect();
                if rest.is_ok_and(|rest| !rest.is_empty() && rest.iter().all(|v| *v == first)) {
                    return (first, None);
                }
            }
            (serde_json::Value::Null, Some(raw.to_string()))
        }
    }
}

/// Turn the accumulated fragments into the calls the session runs.
fn finish_tool_calls(accumulated: Vec<AccumulatedToolCall>) -> Vec<ToolCall> {
    let mut merged: Vec<AccumulatedToolCall> = Vec::new();
    for call in accumulated {
        // Argument text that arrived under an index of its own, with no id and
        // no name, belongs to the call before it when that call's own text is
        // not yet a whole value.
        if call.name.is_empty() && call.id.is_empty() {
            if call.arguments.trim().is_empty() {
                // A slot no fragment ever filled.
                continue;
            }
            if let Some(previous) = merged.last_mut() {
                if !is_complete_json(&previous.arguments) {
                    previous.add_argument_text(&call.arguments);
                    continue;
                }
            }
        }
        merged.push(call);
    }
    merged
        .into_iter()
        .map(|tc| {
            let (arguments, raw_arguments) = parse_tool_arguments(&tc.arguments);
            // A tool result has to name the call it answers.
            let id = if tc.id.is_empty() {
                format!("call_{}", uuid::Uuid::new_v4().simple())
            } else {
                tc.id
            };
            ToolCall {
                id,
                name: tc.name,
                arguments,
                raw_arguments,
            }
        })
        .collect()
}

/// Environment variable that puts an output limit back on one-off calls.
///
/// See `one_off_max_tokens`.
pub const ONE_OFF_MAX_TOKENS_VAR: &str = "RUPI_ONE_OFF_MAX_TOKENS";

/// Environment variable that decides whether a streamed request asks for usage.
pub const STREAM_USAGE_VAR: &str = "RUPI_STREAM_USAGE";

/// What `RUPI_ONE_OFF_MAX_TOKENS` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OneOffLimit {
    /// No `max_tokens` field: the provider's own ceiling applies.
    None,
    /// The budget sized from the context window, as before 0.26.2.
    Auto,
    /// This many tokens.
    Fixed(u64),
}

fn parse_one_off_limit(value: Option<&str>) -> OneOffLimit {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return OneOffLimit::None;
    };
    match value.to_ascii_lowercase().as_str() {
        "0" | "off" | "none" | "false" | "no" => OneOffLimit::None,
        "auto" | "1" | "on" | "true" | "yes" => OneOffLimit::Auto,
        other => match other.parse::<u64>() {
            Ok(n) => OneOffLimit::Fixed(n),
            Err(_) => OneOffLimit::None,
        },
    }
}

/// The host of a base URL, lower case.
fn host_of(base_url: &str) -> String {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    rest.split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn is_host(base_url: &str, domain: &str) -> bool {
    let host = host_of(base_url);
    host == domain || host.ends_with(&format!(".{domain}"))
}

/// The fields that ask a streamed request for its usage, cost included.
///
/// OpenAI sends no usage on a stream unless `stream_options.include_usage` asks
/// for it, and OpenRouter documents `usage.include` for the cost. Both go only
/// to hosts known to accept them: a strict local server can answer an unknown
/// field with a 400, and a request that worked yesterday must keep working.
/// `RUPI_STREAM_USAGE=1` sends `stream_options` to any host, `0` to none.
fn usage_fields(
    base_url: &str,
    setting: Option<&str>,
) -> (Option<serde_json::Value>, Option<serde_json::Value>) {
    let openrouter = is_host(base_url, "openrouter.ai");
    let known = openrouter || is_host(base_url, "api.openai.com");
    let wanted = match setting.map(|s| s.trim().to_ascii_lowercase()) {
        Some(s) if matches!(s.as_str(), "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s.as_str(), "0" | "off" | "false" | "no") => false,
        _ => known,
    };
    if !wanted {
        return (None, None);
    }
    let stream_options = Some(serde_json::json!({"include_usage": true}));
    let usage = openrouter.then(|| serde_json::json!({"include": true}));
    (stream_options, usage)
}

/// True for opencode.ai endpoints (the only ones that want `x-opencode-session`).
fn is_opencode_url(base_url: &str) -> bool {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    let host = rest
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    host == "opencode.ai" || host.ends_with(".opencode.ai")
}

/// Stable id for this run: `RUPI_SESSION_ID` when set (lets a host tie several runs together),
/// otherwise derived from the pid and start time.
fn opencode_session_id() -> String {
    if let Ok(v) = std::env::var("RUPI_SESSION_ID") {
        if !v.trim().is_empty() {
            return v.trim().to_string();
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("rupi-{:x}-{:x}", std::process::id(), nanos)
}

/// OpenAI-compatible API provider.
pub struct OpenAIProvider {
    config: OpenAIConfig,
    client: Client,
    cached_tools: Vec<serde_json::Value>,
}

/// Max seconds of silence mid-stream before a provider request is failed.
///
/// Distinct from `--timeout`, which caps a whole run: a long generation is
/// fine, a stream that goes quiet is not. Without this a provider that accepts
/// the request and then stops sending parks the agent forever.
static STREAM_IDLE_TIMEOUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(120);

pub fn set_stream_idle_timeout(seconds: u64) {
    STREAM_IDLE_TIMEOUT.store(seconds.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// Marks a stream that went silent, as opposed to one that failed.
///
/// One constant, used by the provider that writes it and the session that reads
/// it. Every other error this module sends carries its own prefix, so no upstream
/// text can be mistaken for this one.
pub const IDLE_TIMEOUT_PREFIX: &str = "idle timeout";

/// Marks a stream the provider cut off before it finished.
///
/// Distinct from silence: bytes arrived, then the connection ended with no
/// `[DONE]` and no finish reason, so whatever was said is part of an answer.
pub const TRUNCATED_PREFIX: &str = "stream truncated";

pub fn stream_idle_timeout() -> u64 {
    STREAM_IDLE_TIMEOUT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Smallest output budget a one-off call ever asks for.
const MIN_ONE_OFF_OUTPUT: u64 = 4096;

/// Largest output budget a one-off call ever asks for.
///
/// A summary is a page of text. The ceiling exists because a reasoning model
/// spends output tokens on thinking, and the budget has to cover both.
const MAX_ONE_OFF_OUTPUT: u64 = 32768;

/// Tokens held back so the input and the output fit the window together.
const ONE_OFF_OUTPUT_MARGIN: u64 = 1024;

impl OpenAIProvider {
    /// The `max_tokens` a one-off call sends, if any.
    ///
    /// None by default. A limit on output is also a limit on reasoning, and a
    /// caller that wants the model to think as long as it needs cannot have
    /// rupi cap it behind its back; the streamed turns never sent one either.
    /// `RUPI_ONE_OFF_MAX_TOKENS=auto` restores the budget sized from the window
    /// that 0.26.1 and earlier always sent, and a number sends that number.
    fn one_off_max_tokens(&self, messages: &[Message]) -> Option<u64> {
        match parse_one_off_limit(std::env::var(ONE_OFF_MAX_TOKENS_VAR).ok().as_deref()) {
            OneOffLimit::None => None,
            OneOffLimit::Auto => Some(self.one_off_output_budget(messages)),
            OneOffLimit::Fixed(n) => Some(n),
        }
    }

    /// Output budget for a one-off call, such as a compaction summary.
    ///
    /// Sent only when `RUPI_ONE_OFF_MAX_TOKENS=auto` asks for it. It was a fixed
    /// 4096 once. On a reasoning model the thinking consumes that
    /// budget, so the summary arrived truncated or empty, checkpoint validation
    /// rejected it, the one retry failed the same way, and every compaction fell
    /// back to the mechanical checkpoint. The budget now follows the window and
    /// leaves room for the input it is summarizing.
    fn one_off_output_budget(&self, messages: &[Message]) -> u64 {
        let input = crate::compaction::estimate_total_tokens(messages);
        let room = self
            .config
            .context_window
            .saturating_sub(input)
            .saturating_sub(ONE_OFF_OUTPUT_MARGIN);
        room.clamp(MIN_ONE_OFF_OUTPUT, MAX_ONE_OFF_OUTPUT)
    }

    pub fn new(config: OpenAIConfig) -> Self {
        let mut builder = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            // Cap the gap *between* bytes, not the whole request: a long
            // generation is fine, a stream that goes quiet is not. Without this
            // a provider that accepts the request and then stops sending parks
            // the agent forever — no event, no error, nothing for a caller to
            // react to.
            .read_timeout(std::time::Duration::from_secs(stream_idle_timeout()));
        if config.timeout_secs > 0 {
            builder = builder.timeout(std::time::Duration::from_secs(config.timeout_secs));
        }
        builder = builder.user_agent(concat!("rupi/", env!("CARGO_PKG_VERSION")));
        // opencode.ai (Go/Zen) routes and rate-limits per conversation and rejects requests
        // without a stable session id (`MissingSessionID`). One id per provider = per run.
        if is_opencode_url(&config.base_url) {
            let mut headers = reqwest::header::HeaderMap::new();
            if let Ok(v) = reqwest::header::HeaderValue::from_str(&opencode_session_id()) {
                headers.insert("x-opencode-session", v);
            }
            builder = builder.default_headers(headers);
        }
        let client = builder.build().unwrap_or_else(|_| Client::new());
        let cached_tools = tools::serialize_tools(&tools::all_tools());
        OpenAIProvider {
            config,
            client,
            cached_tools,
        }
    }

    /// One non-streaming completion.
    ///
    /// `with_tools` decides whether the serialized tool schemas ride along, under
    /// the same `tool_choice` the streaming call uses, so the request prefix stays
    /// byte-identical to it. That is what lets the provider serve the whole
    /// conversation from its KV cache instead of re-reading it.
    async fn complete_inner(
        &self,
        model: &str,
        messages: &[Message],
        with_tools: bool,
    ) -> Result<String, AgentError> {
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let api_key = self.config.api_key.clone();
        let client = self.client.clone();
        let model = model.to_string();
        let body = self.one_off_body(
            &model,
            messages,
            with_tools,
            self.one_off_max_tokens(messages),
        );

        let response = client
            .post(&url)
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(AgentError::Http)?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body_text = response.text().await.unwrap_or_default();
            return Err(AgentError::Api {
                message: body_text,
                status_code: status,
            });
        }

        let data: serde_json::Value = response.json().await.map_err(AgentError::Http)?;
        let msg = &data["choices"][0]["message"];
        if let Some(content) = msg["content"].as_str().filter(|s| !s.is_empty()) {
            Ok(content.to_string())
        } else {
            Err(AgentError::Api {
                message: "model returned tool call instead of text".to_string(),
                status_code: 0,
            })
        }
    }

    /// The body of a one-off call. `max_tokens` goes out only when asked for.
    fn one_off_body(
        &self,
        model: &str,
        messages: &[Message],
        with_tools: bool,
        max_tokens: Option<u64>,
    ) -> serde_json::Value {
        let mut body = serde_json::json!({
            "model": model,
            "messages": OpenAIProvider::build_messages(messages),
            "stream": false,
        });
        if let Some(limit) = max_tokens {
            body["max_tokens"] = serde_json::json!(limit);
        }
        if with_tools && !self.cached_tools.is_empty() {
            body["tools"] = serde_json::Value::Array(self.cached_tools.clone());
            // `auto`, matching the streaming call exactly. `none` reads as the safer
            // choice — it forces text — but several of the backends this alignment
            // targets render `tool_choice` into the chat template, so a different
            // value changes the tokenized prompt and silently discards the very
            // cache this call exists to hit. The instruction already tells the model
            // not to call a tool, and if one comes back anyway `complete_aligned`
            // retries without tools.
            body["tool_choice"] = serde_json::json!("auto");
        }
        body
    }

    /// Marker that asks a server to cache the KV state up to and including a message.
    fn cache_breakpoint() -> serde_json::Value {
        serde_json::json!({"type": "ephemeral"})
    }

    fn build_messages(messages: &[Message]) -> Vec<ChatMessage> {
        let last_index = messages.len().saturating_sub(1);
        messages
            .iter()
            .enumerate()
            .map(|(index, m)| {
                // OpenAI expects content: null for assistant messages with only tool calls
                let has_tool_calls = m.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
                let content = if has_tool_calls && m.content.is_empty() {
                    None
                } else {
                    Some(m.content.clone())
                };

                let mut chat_msg = ChatMessage {
                    role: m.role.clone(),
                    content,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                    cache_control: None,
                };

                // Two explicit KV cache breakpoints.
                //
                // The system message is the static one: the prompt is frozen at
                // session creation and the tool schemas are serialized once, so this
                // prefix never changes for the life of the session.
                //
                // The last message is the moving one, and it is the one that matters.
                // A server that needs explicit breakpoints caches only up to the
                // furthest one it is given, so marking the system message alone left
                // the entire conversation — which is nearly all of the tokens —
                // re-prefilled on every single turn. Marking the tail extends the
                // cached span to the whole request. Because the history is append
                // only, this turn's breakpoint is next turn's cache hit.
                //
                // Servers with automatic prefix caching (vLLM, SGLang, OpenAI,
                // DeepSeek) ignore the field and lose nothing by it.
                if m.role == "system" || index == last_index {
                    chat_msg.cache_control = Some(OpenAIProvider::cache_breakpoint());
                }

                // Include reasoning_content for assistant messages (required by reasoning models like DeepSeek)
                if m.role == "assistant" {
                    chat_msg.reasoning_content = m.reasoning_content.clone();
                }

                // Handle assistant messages with tool calls
                if let Some(ref calls) = m.tool_calls {
                    let tool_call_data: Vec<ToolCallData> = calls
                        .iter()
                        .map(|tc| ToolCallData {
                            id: tc.id.clone(),
                            call_type: "function".to_string(),
                            function: ToolCallFunction {
                                name: tc.name.clone(),
                                arguments: serde_json::to_string(&tc.arguments).unwrap_or_default(),
                            },
                        })
                        .collect();
                    chat_msg.tool_calls = Some(tool_call_data);
                }

                // Handle tool result messages
                if let Some(ref id) = m.tool_call_id {
                    chat_msg.tool_call_id = Some(id.clone());
                }

                chat_msg
            })
            .collect()
    }
}

#[async_trait]
impl ChatProvider for OpenAIProvider {
    async fn stream_chat(
        &self,
        model: &str,
        messages: &[Message],
        reasoning_effort: Option<&str>,
        mut signal: watch::Receiver<bool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, AgentError> {
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let api_key = self.config.api_key.clone();
        let client = self.client.clone();
        let model = model.to_string();

        // Build messages with proper tool call/result formatting
        let api_messages = OpenAIProvider::build_messages(messages);

        // Use cached tool definitions (serialized once at provider creation)
        let serialized_tools = self.cached_tools.clone();

        let (tx, rx) = mpsc::channel(256);

        let (stream_options, usage) = usage_fields(
            &self.config.base_url,
            std::env::var(STREAM_USAGE_VAR).ok().as_deref(),
        );

        // Establish the request before returning the receiver so the caller can
        // retry HTTP failures without replaying a partially emitted response.
        let body = ChatRequest {
            model: model.clone(),
            messages: api_messages,
            stream: true,
            max_tokens: None,
            tools: Some(serialized_tools),
            tool_choice: Some(serde_json::json!("auto")),
            reasoning_effort: reasoning_effort.map(str::to_string),
            stream_options,
            usage,
        };

        if *signal.borrow() {
            return Err(AgentError::Cancelled);
        }
        let response = tokio::select! {
            biased;
            _ = signal.changed() => return Err(AgentError::Cancelled),
            response = client.post(&url)
                .bearer_auth(&api_key)
                .json(&body)
                .send() => response?,
        };
        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = tokio::select! {
                _ = signal.changed() => return Err(AgentError::Cancelled),
                body = response.text() => body.unwrap_or_default(),
            };
            return Err(AgentError::Api {
                message,
                status_code,
            });
        }
        let gen_id = response
            .headers()
            .get("X-Generation-Id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let tx_catch = tx.clone();
        let handle: tokio::task::JoinHandle<()> = tokio::spawn(async move {
            // Emit generation ID as early as possible
            if let Some(ref id) = gen_id {
                let _ = tx.send(StreamEvent::GenerationId(id.clone())).await;
            }

            let mut full_content = String::new();
            let mut reasoning_content = String::new();
            let mut input_tokens = 0;
            let mut output_tokens = 0;
            let mut cost: Option<super::PromptCost> = None;
            let mut tool_calls: Vec<AccumulatedToolCall> = Vec::new();
            let mut finish_reason: Option<String> = None;
            // Whether the provider said it was finished. Without this, a socket that
            // closed mid-generation looked exactly like a completed answer.
            let mut ended_cleanly = false;
            let mut stream = response.bytes_stream();
            // SSE reassembly buffer: accumulates partial lines across chunk boundaries
            let mut sse_buf = Vec::new();

            'stream: loop {
                tokio::select! {
                    biased;
                    _cancelled = signal.changed() => {
                        if *signal.borrow() {
                            let _ = tx.send(StreamEvent::Error("cancelled".into())).await;
                            return;
                        }
                    }
                    chunk_result = stream.next() => {
                        match chunk_result {
                            Some(Ok(bytes)) => {
                                sse_buf.extend_from_slice(&bytes);
                                // Process complete lines from the buffer
                                while let Some(line_end) = sse_buf.iter().position(|b| *b == b'\n') {
                                    let line = String::from_utf8_lossy(&sse_buf[..line_end]).trim().to_string();
                                    sse_buf.drain(..=line_end);
                                    if line.is_empty() || line.starts_with(':') {
                                        continue;
                                    }
                                    if line == "data: [DONE]" || line == "data:[DONE]" {
                                        ended_cleanly = true;
                                        break 'stream;
                                    }
                                    // Handle both "data: " and "data:" prefixes
                                    let data = line.strip_prefix("data: ")
                                        .or_else(|| line.strip_prefix("data:"))
                                        .unwrap_or("");
                                    if !data.is_empty() {
                                        if let Ok(chunk) = serde_json::from_str::<ChatChunk>(data) {
                                            if let Some(usage) = chunk.usage {
                                                if let Some(n) = usage.prompt_tokens {
                                                    input_tokens = n;
                                                }
                                                if let Some(n) = usage.completion_tokens {
                                                    output_tokens = n;
                                                }
                                                if let Some(c) = usage.cost() {
                                                    cost = Some(super::PromptCost {
                                                        prompt_cost: c,
                                                        completion_cost: 0.0,
                                                        total_cost: c,
                                                    });
                                                }
                                            }
                                            for choice in chunk.choices {
                                                if let Some(reason) = choice.finish_reason {
                                                    finish_reason = Some(reason);
                                                }
                                                let delta = choice.delta;
                                                if let Some(content) = delta.content {
                                                    full_content.push_str(&content);
                                                    let _ = tx.send(StreamEvent::Delta(content)).await;
                                                }
                                                if let Some(rc) = delta.reasoning_content {
                                                    reasoning_content.push_str(&rc);
                                                    let _ = tx.send(StreamEvent::Reasoning(rc)).await;
                                                }
                                                if let Some(chunk_tool_calls) = delta.tool_calls {
                                                    for tc in chunk_tool_calls {
                                                        accumulate_tool_call(&mut tool_calls, tc);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Some(Err(e)) => {
                                // A read timeout renders as "error decoding response
                                // body", which reads as a malformed reply rather than
                                // as silence. Name it, so the session can categorize
                                // the turn and a reader can tell the two apart.
                                let message = if e.is_timeout() {
                                    format!(
                                        "{IDLE_TIMEOUT_PREFIX}: the provider sent nothing for {}s",
                                        stream_idle_timeout()
                                    )
                                } else {
                                    format!("Stream error: {}", e)
                                };
                                let _ = tx.send(StreamEvent::Error(message)).await;
                                return;
                            }
                            None => {
                                // End of body. Whether that was a finished answer or
                                // a dropped connection is decided after the loop.
                                break;
                            }
                        }
                    }
                }
            }

            // Check if there were tool calls
            let calls: Vec<ToolCall> = finish_tool_calls(tool_calls);
            if !calls.is_empty() {
                let _ = tx
                    .send(StreamEvent::ToolCalls {
                        calls,
                        content: full_content,
                        reasoning_content,
                        input_tokens,
                        output_tokens,
                        cost,
                        finish_reason,
                    })
                    .await;
                return;
            }

            // A stream that stopped without `[DONE]` and without a finish reason was
            // cut off. Reported as a finished answer, a dropped connection handed the
            // caller half a sentence and called it the result — and a subagent that
            // printed it exited zero, so nothing downstream could tell.
            if !ended_cleanly && finish_reason.is_none() {
                let _ = tx
                    .send(StreamEvent::Error(format!(
                        "{TRUNCATED_PREFIX}: the provider closed the stream after {} characters",
                        full_content.chars().count()
                    )))
                    .await;
                return;
            }

            let _ = tx
                .send(StreamEvent::Done(StreamResult {
                    content: full_content,
                    reasoning_content,
                    input_tokens,
                    output_tokens,
                    cost,
                }))
                .await;
        });

        // Catch panics in the HTTP task (e.g., TLS/crypto failures on older CPUs)
        let tx_err = tx_catch;
        tokio::spawn(async move {
            if let Err(e) = handle.await {
                if e.is_panic() {
                    let panic = e.into_panic();
                    let msg = panic
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic in HTTP task".to_string());
                    let _ = tx_err
                        .send(StreamEvent::Error(format!("Internal error: {}", msg)))
                        .await;
                }
            }
        });

        Ok(rx)
    }

    async fn complete(&self, model: &str, messages: &[Message]) -> Result<String, AgentError> {
        self.complete_inner(model, messages, false).await
    }

    async fn complete_aligned(
        &self,
        model: &str,
        messages: &[Message],
    ) -> Result<String, AgentError> {
        match self.complete_inner(model, messages, true).await {
            Ok(text) => Ok(text),
            Err(e) => {
                // Not every OpenAI-compatible endpoint accepts a tools array or
                // `tool_choice: "none"` on a non-streaming call. Prefix alignment is
                // an optimization; the summary itself is not optional. Fall back to
                // the plain call so compaction still lands, and say why.
                eprintln!(
                    "rupi: cache-aligned summarization call failed ({}) — retrying without tools",
                    e
                );
                self.complete_inner(model, messages, false).await
            }
        }
    }

    async fn list_models(&self) -> Result<Vec<String>, AgentError> {
        // `GET {base_url}/models` is the one listing every OpenAI-compatible
        // server agrees on, so the catalog comes from the provider in use and
        // not from a table shipped in the binary.
        let url = format!("{}/models", self.config.base_url.trim_end_matches('/'));
        let response = self
            .client
            .get(&url)
            .bearer_auth(&self.config.api_key)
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
        let body: serde_json::Value = response.json().await.map_err(AgentError::Http)?;
        // The documented shape is `{"data": [{"id": "..."}]}`. Some servers answer
        // a bare array, which costs nothing to accept.
        let list = body
            .get("data")
            .and_then(|d| d.as_array())
            .or_else(|| body.as_array())
            .ok_or_else(|| AgentError::Api {
                message: format!("{} answered no model list", url),
                status_code: status.as_u16(),
            })?;
        let mut ids: Vec<String> = list
            .iter()
            .filter_map(|entry| {
                entry
                    .get("id")
                    .and_then(|id| id.as_str())
                    .or_else(|| entry.as_str())
                    .map(str::to_string)
            })
            .collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            provider: "openai-compatible".to_string(),
            id: self.config.model.clone(),
            context_window: self.config.context_window,
            reasoning: self.config.reasoning,
        }
    }
}

#[cfg(test)]
mod tests {
    fn provider_with_window(window: u64) -> OpenAIProvider {
        OpenAIProvider::new(OpenAIConfig {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: "t".into(),
            model: "m".into(),
            context_window: window,
            reasoning: false,
            timeout_secs: 0,
        })
    }

    #[test]
    fn a_one_off_call_gets_more_than_four_thousand_tokens() {
        // The fixed 4096 was the whole budget. A reasoning model spends it on
        // thinking, so the summary came back truncated and compaction always fell
        // back to the mechanical checkpoint.
        let provider = provider_with_window(128_000);
        let small = vec![Message::new("user", "summarize this")];
        assert_eq!(
            provider.one_off_output_budget(&small),
            MAX_ONE_OFF_OUTPUT,
            "a short input must get the full ceiling"
        );
    }

    #[test]
    fn a_one_off_call_leaves_room_for_its_input() {
        // A nearly full window must not ask for an output that cannot fit.
        let provider = provider_with_window(10_000);
        let big = vec![Message::new("user", &"x".repeat(32_000))];
        let budget = provider.one_off_output_budget(&big);
        assert!(
            budget <= MAX_ONE_OFF_OUTPUT,
            "budget above the ceiling: {}",
            budget
        );
        assert!(
            budget >= MIN_ONE_OFF_OUTPUT,
            "budget below the floor: {}",
            budget
        );
    }

    use super::*;

    fn body_of(messages: &[Message]) -> serde_json::Value {
        serde_json::to_value(OpenAIProvider::build_messages(messages)).unwrap()
    }

    #[test]
    fn cache_breakpoints_cover_the_static_head_and_the_moving_tail() {
        let messages = vec![
            Message::new("system", "SYSTEM"),
            Message::new("user", "do the thing"),
            Message::new("assistant", "on it"),
            Message::tool_result("c1", "output"),
        ];
        let wire = body_of(&messages);

        // The static breakpoint: the system prompt and the tool schemas never change
        // within a session.
        assert_eq!(wire[0]["cache_control"]["type"], "ephemeral");
        // The moving breakpoint: without it a server that needs explicit markers
        // caches only the system prompt and re-prefills the whole conversation.
        assert_eq!(wire[3]["cache_control"]["type"], "ephemeral");
        // Nothing in between, so the request stays within the usual four-breakpoint
        // budget however long the conversation gets.
        assert!(wire[1].get("cache_control").is_none());
        assert!(wire[2].get("cache_control").is_none());
    }

    #[test]
    fn the_moving_breakpoint_follows_the_tail() {
        let mut messages = vec![
            Message::new("system", "SYSTEM"),
            Message::new("user", "one"),
        ];
        assert_eq!(body_of(&messages)[1]["cache_control"]["type"], "ephemeral");

        messages.push(Message::new("assistant", "two"));
        let wire = body_of(&messages);
        assert!(wire[1].get("cache_control").is_none());
        assert_eq!(wire[2]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn a_system_only_request_carries_one_breakpoint() {
        let wire = body_of(&[Message::new("system", "SYSTEM")]);
        assert_eq!(wire.as_array().unwrap().len(), 1);
        assert_eq!(wire[0]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn an_empty_request_does_not_panic() {
        assert!(body_of(&[]).as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_openai_provider_model_info() {
        let config = OpenAIConfig {
            base_url: "https://api.example.com".into(),
            api_key: "test-key".into(),
            model: "gpt-4".into(),
            context_window: 8192,
            timeout_secs: 0,
            reasoning: false,
        };
        let provider = OpenAIProvider::new(config);
        let info = provider.model_info();
        assert_eq!(info.provider, "openai-compatible");
        assert_eq!(info.id, "gpt-4");
        assert_eq!(info.context_window, 8192);
        assert!(!info.reasoning);
    }

    #[tokio::test]
    async fn test_openai_provider_empty_messages() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_body("data: [DONE]\n\n")
            .create_async()
            .await;
        let config = OpenAIConfig {
            base_url: server.url(),
            api_key: "test-key".into(),
            model: "gpt-4".into(),
            context_window: 8192,
            timeout_secs: 0,
            reasoning: false,
        };
        let provider = OpenAIProvider::new(config);
        let (_tx, rx_signal) = watch::channel(false);
        let result = provider.stream_chat("gpt-4", &[], None, rx_signal).await;
        assert!(
            result.is_ok(),
            "stream_chat should not fail for empty messages"
        );
        mock.assert_async().await;
    }
}

#[cfg(test)]
mod opencode_tests {
    use super::*;

    #[test]
    fn detects_opencode_hosts_only() {
        assert!(is_opencode_url("https://opencode.ai/zen/go/v1"));
        // The v2 gateways, which the host test must keep covering.
        assert!(is_opencode_url(crate::config::OPENCODE_GATEWAY));
        assert!(is_opencode_url(crate::config::OPENCODE_GO_GATEWAY));
        assert!(is_opencode_url("https://api.opencode.ai/v1"));
        assert!(!is_opencode_url("http://127.0.0.1:8080/v1"));
        assert!(!is_opencode_url("https://evil-opencode.ai.example.com/v1"));
        assert!(!is_opencode_url("https://notopencode.ai/v1"));
    }

    #[test]
    fn session_id_is_non_empty_header_safe() {
        let id = opencode_session_id();
        assert!(reqwest::header::HeaderValue::from_str(&id).is_ok());
        assert!(!id.is_empty());
    }
}

#[cfg(test)]
mod stream_assembly_tests {
    use super::*;

    fn chunk(json: &str) -> ChatChunk {
        serde_json::from_str(json).expect("the chunk must deserialize")
    }

    fn feed(chunks: &[&str]) -> Vec<ToolCall> {
        let mut acc = Vec::new();
        for raw in chunks {
            for choice in chunk(raw).choices {
                for tc in choice.delta.tool_calls.unwrap_or_default() {
                    accumulate_tool_call(&mut acc, tc);
                }
            }
        }
        finish_tool_calls(acc)
    }

    #[test]
    fn a_first_call_numbered_one_is_one_call() {
        // Anthropic behind OpenRouter numbers the call after its text block.
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"toolu_1","type":"function","function":{"name":"write","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"file_path\":\"a.txt\","}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"content\":\"hi\"}"}}]}}]}"#,
        ]);
        assert_eq!(calls.len(), 1, "{:?}", calls);
        assert_eq!(calls[0].name, "write");
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].arguments["file_path"], "a.txt");
        assert_eq!(calls[0].arguments["content"], "hi");
        assert!(calls[0].raw_arguments.is_none());
    }

    #[test]
    fn arguments_sent_as_an_object_survive() {
        // Typed as a string, this chunk failed to deserialize and was dropped
        // whole, name and id with it.
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write","arguments":{"file_path":"b.txt","content":"x"}}}]}}]}"#,
        ]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["file_path"], "b.txt");
    }

    #[test]
    fn null_arguments_do_not_drop_the_chunk() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"ls","arguments":null}}]}}]}"#,
        ]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ls");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn arguments_restated_in_the_last_chunk_are_not_doubled() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write","arguments":"{\"file_path\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"c.txt\",\"content\":\"y\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"file_path\":\"c.txt\",\"content\":\"y\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["file_path"], "c.txt");
        assert!(calls[0].raw_arguments.is_none());
    }

    #[test]
    fn an_empty_object_placeholder_gives_way_to_the_real_fragments() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"file_path\":\"d.txt\","}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"content\":\"z\"}"}}]}}]}"#,
        ]);
        assert_eq!(calls[0].arguments["file_path"], "d.txt");
    }

    #[test]
    fn an_empty_id_or_name_on_a_later_fragment_changes_nothing() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"","arguments":"{\"file_path\":\"x\"}"}}]}}]}"#,
        ]);
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments["file_path"], "x");
    }

    #[test]
    fn argument_text_under_an_index_of_its_own_joins_its_call() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write","arguments":"{\"file_path\":\"e.txt\","}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"content\":\"w\"}"}}]}}]}"#,
        ]);
        assert_eq!(calls.len(), 1, "{:?}", calls);
        assert_eq!(calls[0].arguments["content"], "w");
    }

    #[test]
    fn two_real_calls_stay_two() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":"{\"file_path\":\"a\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read","arguments":"{\"file_path\":\"b\"}"}}]}}]}"#,
        ]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].arguments["file_path"], "b");
    }

    #[test]
    fn a_call_with_no_id_gets_one() {
        let calls = feed(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ls","arguments":"{}"}}]}}]}"#,
        ]);
        assert!(calls[0].id.starts_with("call_"), "{}", calls[0].id);
    }

    #[test]
    fn argument_text_is_read_the_way_models_actually_send_it() {
        assert_eq!(parse_tool_arguments(""), (serde_json::json!({}), None));
        assert_eq!(parse_tool_arguments("  "), (serde_json::json!({}), None));
        assert_eq!(parse_tool_arguments("null"), (serde_json::json!({}), None));
        // Encoded twice.
        let (value, raw) = parse_tool_arguments(r#""{\"file_path\":\"a\"}""#);
        assert_eq!(value["file_path"], "a");
        assert!(raw.is_none());
        // The same object twice in a row.
        let (value, raw) = parse_tool_arguments(r#"{"a":1}{"a":1}"#);
        assert_eq!(value, serde_json::json!({"a": 1}));
        assert!(raw.is_none());
        // Cut off: kept as text, for the recovery in `write`.
        let (value, raw) = parse_tool_arguments(r#"{"file_path":"a","content":"par"#);
        assert!(value.is_null());
        assert!(raw.is_some());
        // Not an object: handed on, with the text, for the tool to refuse.
        let (value, raw) = parse_tool_arguments("[1,2]");
        assert!(value.is_array());
        assert!(raw.is_some());
    }

    #[test]
    fn usage_with_nulls_and_a_string_price_still_reads() {
        let c = chunk(
            r#"{"choices":[],"usage":{"prompt_tokens":null,"completion_tokens":7,"cost":"0.0125"}}"#,
        );
        let usage = c.usage.unwrap();
        assert_eq!(usage.prompt_tokens, None);
        assert_eq!(usage.completion_tokens, Some(7));
        assert_eq!(usage.cost(), Some(0.0125));
        let c =
            chunk(r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"cost":0.5}}"#);
        assert_eq!(c.usage.unwrap().cost(), Some(0.5));
    }

    #[test]
    fn usage_is_asked_for_only_where_it_is_known_to_be_accepted() {
        let (opts, usage) = usage_fields("https://openrouter.ai/api/v1", None);
        assert_eq!(opts, Some(serde_json::json!({"include_usage": true})));
        assert_eq!(usage, Some(serde_json::json!({"include": true})));
        let (opts, usage) = usage_fields("https://api.openai.com/v1", None);
        assert!(opts.is_some());
        assert!(usage.is_none());
        // A local server gets exactly the bytes it always got.
        assert_eq!(usage_fields("http://127.0.0.1:8080/v1", None), (None, None));
        assert_eq!(
            usage_fields("https://notopenrouter.ai/v1", None),
            (None, None)
        );
        // The override, both ways.
        let (opts, usage) = usage_fields("http://127.0.0.1:8080/v1", Some("1"));
        assert!(opts.is_some());
        assert!(usage.is_none());
        assert_eq!(
            usage_fields("https://openrouter.ai/api/v1", Some("0")),
            (None, None)
        );
    }

    #[test]
    fn the_one_off_limit_setting_reads_as_documented() {
        assert_eq!(parse_one_off_limit(None), OneOffLimit::None);
        assert_eq!(parse_one_off_limit(Some("")), OneOffLimit::None);
        assert_eq!(parse_one_off_limit(Some("0")), OneOffLimit::None);
        assert_eq!(parse_one_off_limit(Some("off")), OneOffLimit::None);
        assert_eq!(parse_one_off_limit(Some("auto")), OneOffLimit::Auto);
        assert_eq!(parse_one_off_limit(Some("AUTO")), OneOffLimit::Auto);
        assert_eq!(parse_one_off_limit(Some("8192")), OneOffLimit::Fixed(8192));
        assert_eq!(parse_one_off_limit(Some("nonsense")), OneOffLimit::None);
    }

    fn provider() -> OpenAIProvider {
        OpenAIProvider::new(OpenAIConfig {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: "t".into(),
            model: "m".into(),
            context_window: 128_000,
            reasoning: false,
            timeout_secs: 0,
        })
    }

    #[test]
    fn a_one_off_call_sends_no_output_limit_by_default() {
        // The compaction summary is one of these. A cap on output is a cap on
        // the model's reasoning, which a caller may forbid.
        let messages = vec![Message::new("user", "summarize this")];
        for with_tools in [false, true] {
            let body = provider().one_off_body("m", &messages, with_tools, None);
            assert!(body.get("max_tokens").is_none(), "{}", body);
            assert!(body.get("max_completion_tokens").is_none(), "{}", body);
        }
    }

    #[test]
    fn a_one_off_limit_is_sent_when_asked_for() {
        let messages = vec![Message::new("user", "summarize this")];
        let body = provider().one_off_body("m", &messages, false, Some(1234));
        assert_eq!(body["max_tokens"], 1234);
    }

    #[test]
    fn a_streamed_request_carries_no_output_limit() {
        let body = ChatRequest {
            model: "m".into(),
            messages: vec![],
            stream: true,
            max_tokens: None,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
            stream_options: None,
            usage: None,
        };
        let wire = serde_json::to_value(&body).unwrap();
        assert!(wire.get("max_tokens").is_none());
        assert!(wire.get("stream_options").is_none());
        assert!(wire.get("usage").is_none());
    }

    #[tokio::test]
    async fn a_streamed_call_numbered_one_reaches_the_session_whole() {
        let mut server = mockito::Server::new_async().await;
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Writing.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"toolu_9\",\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":{\"file_path\":\"f.txt\",\"content\":\"ok\"}}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"cost\":0.002}}\n\n",
            "data: [DONE]\n\n",
        );
        let _mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_body(body)
            .create_async()
            .await;
        let provider = OpenAIProvider::new(OpenAIConfig {
            base_url: server.url(),
            api_key: "k".into(),
            model: "m".into(),
            context_window: 8192,
            timeout_secs: 0,
            reasoning: false,
        });
        let (_tx, signal) = watch::channel(false);
        let mut rx = provider
            .stream_chat("m", &[Message::new("user", "go")], None, signal)
            .await
            .unwrap();
        let mut seen = None;
        while let Some(event) = rx.recv().await {
            if let StreamEvent::ToolCalls {
                calls,
                cost,
                input_tokens,
                ..
            } = event
            {
                seen = Some((calls, cost, input_tokens));
            }
        }
        let (calls, cost, input_tokens) = seen.expect("no tool calls arrived");
        assert_eq!(calls.len(), 1, "{:?}", calls);
        assert_eq!(calls[0].name, "write");
        assert_eq!(calls[0].arguments["file_path"], "f.txt");
        assert_eq!(cost.map(|c| c.total_cost), Some(0.002));
        assert_eq!(input_tokens, 10);
    }
}
