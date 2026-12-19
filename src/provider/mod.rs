use crate::agent::session::Message;
use async_trait::async_trait;
use tokio::sync::mpsc;

pub mod anthropic;
pub mod defs;
pub mod openai;

/// Result of streaming a prompt to a model.
#[derive(Debug, Clone, Default)]
pub struct StreamResult {
    pub content: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost: Option<PromptCost>,
    pub reasoning_content: String,
}

/// Cost information from the provider (e.g. OpenRouter).
#[derive(Debug, Clone, Default)]
pub struct PromptCost {
    pub prompt_cost: f64,
    pub completion_cost: f64,
    pub total_cost: f64,
}

use crate::tools::ToolCall;

/// Events emitted during streaming.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Reasoning(String),
    GenerationId(String),
    Done(StreamResult),
    ToolCalls {
        calls: Vec<ToolCall>,
        content: String,
        input_tokens: u64,
        output_tokens: u64,
        cost: Option<PromptCost>,
        finish_reason: Option<String>,
        reasoning_content: String,
    },
    Error(String),
}

/// Whether the native Anthropic protocol was asked for outright.
///
/// Set once from the command line, for a proxy that speaks the real protocol on
/// a host this cannot recognise by name.
static NATIVE_ANTHROPIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ask for the native Anthropic protocol whatever the host is called.
pub fn set_native_anthropic(on: bool) {
    NATIVE_ANTHROPIC.store(on, std::sync::atomic::Ordering::SeqCst);
}

fn native_anthropic() -> bool {
    NATIVE_ANTHROPIC.load(std::sync::atomic::Ordering::SeqCst)
}

/// Build the provider that speaks to `config.base_url`.
///
/// Anthropic's own API is a different protocol, not an OpenAI-compatible
/// endpoint on another host, so the host decides. A proxy that speaks
/// OpenAI-compatible in front of Anthropic keeps the OpenAI path, which is what
/// it speaks.
pub fn for_config(config: openai::OpenAIConfig) -> std::sync::Arc<dyn ChatProvider> {
    if native_anthropic() || anthropic::is_anthropic_url(&config.base_url) {
        std::sync::Arc::new(anthropic::AnthropicProvider::new(config))
    } else {
        std::sync::Arc::new(openai::OpenAIProvider::new(config))
    }
}

/// A provider that can stream chat completions from an OpenAI-compatible API.
#[async_trait]
pub trait ChatProvider: Send + Sync {
    /// Stream a chat completion. Returns a receiver that yields StreamEvents.
    /// `reasoning_effort` is what the session's thinking level asks of a
    /// reasoning model. `None` sends no such field at all.
    async fn stream_chat(
        &self,
        model: &str,
        messages: &[Message],
        reasoning_effort: Option<&str>,
        signal: tokio::sync::watch::Receiver<bool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, crate::error::AgentError>;

    /// Non-streaming completion. Returns the full response text.
    async fn complete(
        &self,
        model: &str,
        messages: &[Message],
    ) -> Result<String, crate::error::AgentError>;

    /// Non-streaming completion that keeps the request prefix aligned with
    /// `stream_chat`.
    ///
    /// Compaction replays the conversation's own system prompt and messages to the
    /// summarizer so the call is a genuine prefix of the last routed request and the
    /// provider's KV cache is reused. That only holds if the tool schemas are
    /// present too, because they sit between the system prompt and the messages in
    /// the serialized request. `complete` omits them and breaks the match, so this
    /// method exists to send them.
    ///
    /// The default implementation falls back to `complete`, which is correct but
    /// gives up the cache alignment.
    async fn complete_aligned(
        &self,
        model: &str,
        messages: &[Message],
    ) -> Result<String, crate::error::AgentError> {
        self.complete(model, messages).await
    }

    /// Get the model info.
    fn model_info(&self) -> crate::rpc::types::ModelInfo;

    /// The models this provider says it serves, asked of the provider itself.
    ///
    /// A default of "none" rather than an error: a provider that does not answer
    /// `GET /models` is not broken, it just cannot be listed, and the caller
    /// prints what it was given.
    async fn list_models(&self) -> Result<Vec<String>, crate::error::AgentError> {
        Ok(Vec::new())
    }
}
