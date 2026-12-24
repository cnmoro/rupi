use std::sync::Arc;
use tokio::sync::mpsc;

use super::types::*;
use crate::agent::session::AgentSession;

/// Handles RPC commands and produces responses/events.
pub struct RpcHandler {
    session: Arc<tokio::sync::RwLock<AgentSession>>,
}

impl RpcHandler {
    /// The session this handler drives.
    ///
    /// Exposed so a test can assert on state the handler changed, rather than
    /// calling a command and asserting nothing.
    pub fn session(&self) -> Arc<tokio::sync::RwLock<AgentSession>> {
        self.session.clone()
    }

    pub fn new(session: AgentSession) -> Self {
        RpcHandler {
            session: Arc::new(tokio::sync::RwLock::new(session)),
        }
    }

    /// Handle a single RPC command, writing responses and events to output_tx.
    /// Returns immediately. Async commands spawn background tasks.
    pub async fn handle(&self, command: RpcCommand, output_tx: mpsc::UnboundedSender<String>) {
        let session = self.session.clone();
        let tx = output_tx.clone();
        let admitted = Arc::new(tokio::sync::Notify::new());

        match command {
            RpcCommand::Ping { id } => {
                let state = session.read().await.get_state().await;
                write_success(tx, id, "ping", Some(state)).await;
            }
            RpcCommand::GetState { id } => {
                let state = session.read().await.get_state().await;
                write_success(tx, id, "get_state", Some(state)).await;
            }
            RpcCommand::SetModel {
                id,
                provider,
                model_id,
            } => {
                if provider != "openai-compatible" {
                    write_error(
                        tx,
                        id,
                        "set_model",
                        format!(
                            "Unknown provider: {}. Only 'openai-compatible' is supported.",
                            provider
                        ),
                    )
                    .await;
                } else {
                    // Actually set the model on the session
                    session.read().await.set_model(model_id.clone());
                    let info = session.read().await.provider_model_info();
                    let data = serde_json::json!({
                        "provider": provider,
                        "id": model_id,
                        "context_window": info.context_window,
                        "reasoning": info.reasoning,
                    });
                    write_success(tx, id, "set_model", Some(data)).await;
                }
            }
            RpcCommand::CycleModel { id } => {
                // With only one provider, cycling does nothing
                let data = serde_json::json!({
                    "model": session.read().await.model(),
                });
                write_success(tx, id, "cycle_model", Some(data)).await;
            }
            RpcCommand::GetAvailableModels { id } => {
                let sess = session.read().await;
                let info = sess.provider_model_info();
                let current = sess.model();
                let models = vec![serde_json::json!({
                    "provider": info.provider,
                    "id": current,
                    "context_window": info.context_window,
                    "reasoning": info.reasoning,
                })];
                write_success(
                    tx,
                    id,
                    "get_available_models",
                    Some(serde_json::json!({ "models": models })),
                )
                .await;
            }
            RpcCommand::SetThinkingLevel { id, level } => {
                session.read().await.set_thinking_level(level).await;
                write_success::<()>(tx, id, "set_thinking_level", None).await;
            }
            RpcCommand::CycleThinkingLevel { id } => {
                let level = session.read().await.cycle_thinking_level().await;
                let data = level.map(|l| serde_json::json!({ "level": l }));
                write_success(tx, id, "cycle_thinking_level", data).await;
            }
            RpcCommand::SetAutoCompaction { id, enabled } => {
                session
                    .read()
                    .await
                    .set_auto_compaction_enabled(enabled)
                    .await;
                write_success::<()>(tx, id, "set_auto_compaction", None).await;
            }
            RpcCommand::GetMessages { id } => {
                let msgs = session.read().await.get_messages_as_rpc().await;
                write_success(
                    tx,
                    id,
                    "get_messages",
                    Some(serde_json::json!({ "messages": msgs })),
                )
                .await;
            }
            RpcCommand::GetTranscript { id } => {
                let msgs = session.read().await.get_transcript_as_rpc().await;
                write_success(
                    tx,
                    id,
                    "get_transcript",
                    Some(serde_json::json!({ "messages": msgs })),
                )
                .await;
            }
            RpcCommand::AbortBash { id } => {
                session.read().await.abort_bash();
                write_success(tx, id, "abort_bash", None::<serde_json::Value>).await;
            }
            RpcCommand::ClearQueue { id } => {
                let dropped = session.read().await.clear_queue().await;
                write_success(
                    tx,
                    id,
                    "clear_queue",
                    Some(serde_json::json!({ "dropped": dropped })),
                )
                .await;
            }
            RpcCommand::Compact { id, .. } => match session.read().await.compact().await {
                Ok(result) => {
                    let data = serde_json::json!({
                        "summary": result.summary,
                        "tokensBefore": result.tokens_before,
                        "tokensAfter": 0,
                    });
                    write_success(tx, id, "compact", Some(data)).await;
                }
                Err(e) => {
                    write_error(tx, id, "compact", e.to_string()).await;
                }
            },
            RpcCommand::Abort { id } => {
                session.read().await.abort().await;
                write_success::<()>(tx, id, "abort", None).await;
            }
            RpcCommand::NewSession {
                id,
                parent_session: _,
            } => {
                // Reset current session
                session.read().await.reset().await;
                write_success(
                    tx,
                    id,
                    "new_session",
                    Some(serde_json::json!({"cancelled": false})),
                )
                .await;
            }
            // A prompt sent while a loop is running used to be queued into the
            // loop's own turn. It never produced its own `agent_end`, so a caller
            // waiting for one — the pattern the README documents — waited forever.
            RpcCommand::Prompt {
                id,
                message,
                images: _,
                streaming_behavior,
            } => {
                // Refuse a PLAIN prompt while a loop is running. It would
                // otherwise be queued into the loop's own turn, produce no
                // `agent_end` of its own, and leave a caller waiting on one — the
                // pattern the README documents — waiting until someone thought to
                // send stop_loop.
                //
                // A prompt that names a streaming behaviour is a steer or a
                // follow-up, and interjecting in a running turn is exactly what
                // those are for. Refusing them blocked the one steering path the
                // README documents, while the undocumented `steer` command went
                // through untouched.
                let plain_prompt = streaming_behavior.is_none();
                if plain_prompt && session.read().await.is_loop_active().await {
                    write_error(
                        tx,
                        id,
                        "prompt",
                        "a loop is running; send stop_loop before prompting".to_string(),
                    )
                    .await;
                    return;
                }
                let session = session.clone();
                let tx = output_tx.clone();
                let ready = admitted.clone();
                tokio::spawn(async move {
                    handle_async_prompt(
                        session,
                        tx,
                        id,
                        &message,
                        "prompt",
                        streaming_behavior.as_deref(),
                        ready,
                    )
                    .await;
                });
                admitted.notified().await;
            }
            RpcCommand::Steer { id, message, .. } => {
                let session = session.clone();
                let tx = output_tx.clone();
                let ready = admitted.clone();
                tokio::spawn(async move {
                    handle_async_prompt(session, tx, id, &message, "steer", Some("steer"), ready)
                        .await;
                });
                admitted.notified().await;
            }
            RpcCommand::FollowUp { id, message, .. } => {
                let session = session.clone();
                let tx = output_tx.clone();
                let ready = admitted.clone();
                tokio::spawn(async move {
                    handle_async_prompt(
                        session,
                        tx,
                        id,
                        &message,
                        "follow_up",
                        Some("followUp"),
                        ready,
                    )
                    .await;
                });
                admitted.notified().await;
            }
            RpcCommand::ListSessions { id } => {
                let sessions = crate::sessions::list_sessions().unwrap_or_default();
                write_success(
                    tx,
                    id,
                    "list_sessions",
                    Some(serde_json::json!({ "sessions": sessions })),
                )
                .await;
            }
            RpcCommand::SetLoop { id, message } => {
                // Refuse while a generation is running. `set_loop` writes global
                // session state that the NEXT `prompt_inner` to reach its branch
                // check reads — which, mid-turn, is the prompt already in flight.
                // That prompt was then driven into an endless loop of this
                // message, never produced its own `agent_end`, and left the flag
                // armed so the next unrelated prompt was hijacked as well.
                if session.read().await.is_streaming().await {
                    write_error(
                        tx,
                        id,
                        "set_loop",
                        "a generation is already running; send stop or steer first".to_string(),
                    )
                    .await;
                    return;
                }
                let msg = message.clone();
                session.read().await.set_loop(Some(msg.clone())).await;
                let session2 = session.clone();
                let tx2 = output_tx.clone();
                let id2 = id.clone();
                let ready = admitted.clone();
                tokio::spawn(async move {
                    handle_async_prompt(session2, tx2, id2, &msg, "set_loop", None, ready).await;
                });
                admitted.notified().await;
            }
            RpcCommand::StopLoop { id } => {
                session.read().await.cancel_loop().await;
                write_success::<()>(tx, id, "stop_loop", None).await;
            }
        }
    }
}

/// Handle an async prompt command, streaming events through the output channel.
async fn handle_async_prompt(
    session: Arc<tokio::sync::RwLock<AgentSession>>,
    tx: mpsc::UnboundedSender<String>,
    id: Option<String>,
    message: &str,
    command_name: &str,
    streaming_behavior: Option<&str>,
    admitted: Arc<tokio::sync::Notify>,
) {
    // Send immediate success response
    let resp = RpcResponse::success(id.clone(), command_name, None);
    let _ = tx.send(resp.to_json_line());

    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AgentEvent>();

    // Forward events from event_rx to output_tx
    let tx_clone = tx.clone();
    let ready = admitted.clone();
    let _event_forwarder = tokio::spawn(async move {
        let mut run_usage = RunUsage::default();
        while let Some(mut event) = event_rx.recv().await {
            if matches!(event, AgentEvent::AgentStart { .. }) {
                ready.notify_one();
            }
            run_usage.observe(&mut event);
            let _ = tx_clone.send(event.to_json_line());
        }
    });

    // Run the prompt
    let session_read = session.read().await;
    let _result = session_read
        .prompt_with_behavior(message, event_tx, streaming_behavior)
        .await;
    drop(session_read);
    // Queued prompts return without starting another event stream.
    admitted.notify_one();
}

async fn write_success<T: serde::Serialize>(
    tx: mpsc::UnboundedSender<String>,
    id: Option<String>,
    command: &str,
    data: Option<T>,
) {
    let data = data.map(|d| serde_json::to_value(d).unwrap_or_default());
    let resp = RpcResponse::success(id, command, data);
    let _ = tx.send(resp.to_json_line());
}

async fn write_error(
    tx: mpsc::UnboundedSender<String>,
    id: Option<String>,
    command: &str,
    message: String,
) {
    let resp = RpcResponse::error(id, command, message);
    let _ = tx.send(resp.to_json_line());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::session::AgentSession;
    use crate::provider::openai::OpenAIConfig;
    use tokio::sync::mpsc;

    fn create_test_handler() -> RpcHandler {
        let config = OpenAIConfig {
            base_url: "https://api.example.com".into(),
            api_key: "test-key".into(),
            model: "gpt-4".into(),
            context_window: 8192,
            timeout_secs: 0,
            reasoning: false,
        };
        let session = AgentSession::from_config(config);
        RpcHandler::new(session)
    }

    /// Collect the responses to one command, waiting up to five seconds for the
    /// first one.
    ///
    /// The previous version raced a fixed 100ms sleep, so on a loaded machine it
    /// returned an empty vector and every caller then panicked on `responses[0]`
    /// with an index error rather than a readable failure.
    async fn handle_and_collect(handler: &RpcHandler, command: RpcCommand) -> Vec<RpcResponse> {
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        handler.handle(command, tx).await;
        let mut responses = Vec::new();
        let deadline = std::time::Duration::from_secs(5);
        while let Ok(Some(line)) = tokio::time::timeout(
            if responses.is_empty() {
                deadline
            } else {
                std::time::Duration::from_millis(50)
            },
            rx.recv(),
        )
        .await
        {
            if let Ok(resp) = serde_json::from_str::<RpcResponse>(line.trim()) {
                responses.push(resp);
            }
        }
        responses
    }

    #[tokio::test]
    async fn test_ping() {
        let handler = create_test_handler();
        let cmd = RpcCommand::Ping {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert_eq!(responses.len(), 1);
        assert!(responses[0].success);
        assert_eq!(responses[0].command, "ping");
    }

    #[tokio::test]
    async fn test_get_state() {
        let handler = create_test_handler();
        let cmd = RpcCommand::GetState {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert_eq!(responses.len(), 1);
        assert!(responses[0].success);
        assert!(responses[0].data.is_some());
    }

    #[tokio::test]
    async fn test_get_state_has_model() {
        let handler = create_test_handler();
        let cmd = RpcCommand::GetState { id: None };
        let responses = handle_and_collect(&handler, cmd).await;
        let data = responses[0].data.as_ref().unwrap();
        assert!(data.get("model").is_some());
    }

    #[tokio::test]
    async fn the_new_commands_answer_over_rpc() {
        // The three gaps a headless caller hit: no way to withdraw a queued
        // message, no way to stop one command, no way to read the record.
        let handler = create_test_handler();
        for (line, command) in [
            (r#"{"type":"clear_queue","id":"a"}"#, "clear_queue"),
            (r#"{"type":"abort_bash","id":"b"}"#, "abort_bash"),
            (r#"{"type":"get_transcript","id":"c"}"#, "get_transcript"),
        ] {
            let cmd: RpcCommand = serde_json::from_str(line).expect("the command must parse");
            let responses = handle_and_collect(&handler, cmd).await;
            assert_eq!(responses.len(), 1, "{} answered oddly", command);
            assert_eq!(responses[0].command, command);
            assert!(responses[0].success, "{} failed", command);
        }
    }

    #[tokio::test]
    async fn test_set_model_unknown_provider() {
        let handler = create_test_handler();
        let cmd = RpcCommand::SetModel {
            id: Some("req_1".into()),
            provider: "anthropic".into(),
            model_id: "claude-3".into(),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(!responses[0].success);
        assert!(responses[0]
            .error
            .as_deref()
            .unwrap()
            .contains("Unknown provider"));
    }

    #[tokio::test]
    async fn test_set_model_success() {
        let handler = create_test_handler();
        let cmd = RpcCommand::SetModel {
            id: Some("req_1".into()),
            provider: "openai-compatible".into(),
            model_id: "gpt-4".into(),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);
        assert_eq!(responses[0].command, "set_model");
    }

    #[tokio::test]
    async fn test_get_available_models() {
        let handler = create_test_handler();
        let cmd = RpcCommand::GetAvailableModels {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        let data = responses[0].data.as_ref().unwrap();
        let models = data["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["provider"], "openai-compatible");
    }

    #[tokio::test]
    async fn test_cycle_model() {
        let handler = create_test_handler();
        let cmd = RpcCommand::CycleModel {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);
        // null data means only one model available, nothing to cycle to
    }

    #[tokio::test]
    async fn test_set_thinking_level() {
        let handler = create_test_handler();
        let cmd = RpcCommand::SetThinkingLevel {
            id: Some("req_1".into()),
            level: "high".into(),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);

        let state_cmd = RpcCommand::GetState { id: None };
        let state_responses = handle_and_collect(&handler, state_cmd).await;
        let data = state_responses[0].data.as_ref().unwrap();
        assert_eq!(data["thinking_level"], "high");
    }

    #[tokio::test]
    async fn test_cycle_thinking_level() {
        let handler = create_test_handler();
        let cmd = RpcCommand::CycleThinkingLevel {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        let data = responses[0].data.as_ref().unwrap();
        assert_eq!(data["level"], "low");
    }

    #[tokio::test]
    async fn test_abort() {
        let handler = create_test_handler();
        let cmd = RpcCommand::Abort {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);
        assert_eq!(responses[0].command, "abort");
    }

    #[tokio::test]
    async fn test_new_session() {
        let handler = create_test_handler();
        let cmd = RpcCommand::NewSession {
            id: Some("req_1".into()),
            parent_session: None,
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);
        assert_eq!(responses[0].command, "new_session");
    }

    #[tokio::test]
    async fn test_get_messages_empty() {
        let handler = create_test_handler();
        let cmd = RpcCommand::GetMessages {
            id: Some("req_1".into()),
        };
        let responses = handle_and_collect(&handler, cmd).await;
        let data = responses[0].data.as_ref().unwrap();
        let messages = data["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 0);
    }

    #[tokio::test]
    async fn test_compact_empty_session() {
        let handler = create_test_handler();
        let cmd = RpcCommand::Compact {
            id: Some("req_1".into()),
            custom_instructions: None,
        };
        let responses = handle_and_collect(&handler, cmd).await;
        // Empty session has no tokens to compact
        assert!(!responses[0].success);
        assert!(
            responses[0]
                .error
                .as_deref()
                .unwrap()
                .contains("not full enough")
                || responses[0]
                    .error
                    .as_deref()
                    .unwrap()
                    .contains("Nothing to compact")
        );
    }

    #[tokio::test]
    async fn test_set_auto_compaction() {
        let handler = create_test_handler();
        let cmd = RpcCommand::SetAutoCompaction {
            id: Some("req_1".into()),
            enabled: true,
        };
        let responses = handle_and_collect(&handler, cmd).await;
        assert!(responses[0].success);

        let state_cmd = RpcCommand::GetState { id: None };
        let state_responses = handle_and_collect(&handler, state_cmd).await;
        let data = state_responses[0].data.as_ref().unwrap();
        assert!(data["auto_compaction_enabled"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn test_prompt_async_response() {
        let handler = create_test_handler();
        let cmd = RpcCommand::Prompt {
            id: Some("req_1".into()),
            message: "Hello".into(),
            images: None,
            streaming_behavior: None,
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        handler.handle(cmd, tx).await;

        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let mut found_response = false;
        while let Ok(line) = rx.try_recv() {
            if let Ok(resp) = serde_json::from_str::<RpcResponse>(line.trim()) {
                if resp.command == "prompt" {
                    found_response = true;
                    assert!(resp.success);
                    break;
                }
            }
        }
        assert!(found_response, "Should have received a prompt response");
    }

    #[tokio::test]
    async fn test_steer_and_follow_up() {
        let handler = create_test_handler();
        let (tx, _rx) = mpsc::unbounded_channel::<String>();

        handler
            .handle(
                RpcCommand::Steer {
                    id: Some("req_1".into()),
                    message: "Steer me".into(),
                    images: None,
                },
                tx.clone(),
            )
            .await;
        handler
            .handle(
                RpcCommand::FollowUp {
                    id: Some("req_2".into()),
                    message: "Follow up".into(),
                    images: None,
                },
                tx,
            )
            .await;

        // This used to assert nothing at all, so it passed whether the messages
        // were queued, dropped, or swallowed by a panic.
        let session = handler.session();
        let mut queued = Vec::new();
        for _ in 0..50 {
            let guard = session.read().await;
            if guard.has_pending_steer().await || guard.has_pending_follow_up().await {
                queued.push(true);
                break;
            }
            drop(guard);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(
            !queued.is_empty(),
            "neither the steer nor the follow-up was queued"
        );
    }
}
