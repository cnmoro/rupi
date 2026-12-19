//! End-to-end checks for the context meter.
//!
//! The meter tells the model how much of its context window the conversation
//! occupies, how close that is to the point where rupi summarizes it, and what the
//! run has cost. It is appended to the conversation after a round of tool calls, so
//! these tests work on two things at once: what the provider receives, and the
//! append-only shape the request keeps.
//!
//! One binary, meter on. The flag is process-wide, so the off case lives in
//! `meter_off_test.rs`, which gets its own process rather than racing this one.

use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use tokio::sync::mpsc;

use rupi::agent::session::{recover_anchor, AgentSession, Message};
use rupi::provider::{ChatProvider, PromptCost, StreamEvent, StreamResult};
use rupi::rpc::types::{AgentEvent, ModelInfo};
use rupi::tools::ToolCall;

/// One shared sessions directory for this test binary.
///
/// `set_sessions_dir` is backed by a `OnceLock`, so only the first call wins.
fn test_sessions_dir() -> std::path::PathBuf {
    static DIR: OnceLock<std::path::PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("rupi-meter-tests-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        rupi::sessions::set_sessions_dir(dir.clone());
        dir
    })
    .clone()
}

/// A provider that replays a script and keeps every request it was sent.
pub struct RecordingProvider {
    /// How many turns call a tool before the run ends with text.
    tool_turns: usize,
    /// Dollars the provider reports for each response.
    cost_per_turn: Option<f64>,
    /// First turn that carries a price. Earlier ones report none.
    price_from: usize,
    /// Bytes each tool call's command prints, for filling a context on purpose.
    output_bytes: usize,
    /// Input tokens the provider reports for each response.
    measured_input: u64,
    /// How many opening calls refuse to start a stream at all.
    refusals_left: Mutex<usize>,
    /// Refuse this request, once, for not fitting the window.
    overflow_on: usize,
    turns_taken: Mutex<usize>,
    requests: Mutex<Vec<Vec<Message>>>,
}

impl RecordingProvider {
    fn new(tool_turns: usize) -> Self {
        RecordingProvider {
            tool_turns,
            cost_per_turn: None,
            price_from: 1,
            output_bytes: 0,
            measured_input: 4242,
            refusals_left: Mutex::new(0),
            overflow_on: 0,
            turns_taken: Mutex::new(0),
            requests: Mutex::new(Vec::new()),
        }
    }

    /// Refuse to open a stream this many times before answering, which is what the
    /// session's `for attempt in 0..3` retry loop is for.
    fn refusing(self, times: usize) -> Self {
        *self.refusals_left.lock().unwrap() = times;
        self
    }

    /// Refuse the nth request for its size, which is what sends the session through
    /// `compact_forced` and back round the loop with the same history.
    fn overflowing_on(mut self, request: usize) -> Self {
        self.overflow_on = request;
        self
    }

    fn priced(mut self, usd: f64) -> Self {
        self.cost_per_turn = Some(usd);
        self
    }

    /// Price only from this turn on, which is what a mid-session model switch or a
    /// gateway falling back to an upstream that does not price looks like.
    fn priced_from(mut self, turn: usize, usd: f64) -> Self {
        self.cost_per_turn = Some(usd);
        self.price_from = turn;
        self
    }

    /// A provider that reports no usage at all, like a bare llama.cpp server.
    fn silent(mut self) -> Self {
        self.measured_input = 0;
        self
    }

    fn requests(&self) -> Vec<Vec<Message>> {
        self.requests.lock().unwrap().clone()
    }

    /// Make each tool call print this many bytes, to fill a context on purpose.
    fn with_output_bytes(mut self, bytes: usize) -> Self {
        self.output_bytes = bytes;
        self
    }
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
        let request_number = {
            let mut seen = self.requests.lock().unwrap();
            seen.push(messages.to_vec());
            seen.len()
        };
        if request_number == self.overflow_on {
            return Err(rupi::error::AgentError::Api {
                message: "This model's maximum context length is 40000 tokens".to_string(),
                status_code: 400,
            });
        }
        {
            let mut left = self.refusals_left.lock().unwrap();
            if *left > 0 {
                *left -= 1;
                return Err(rupi::error::AgentError::Api {
                    message: "the provider is busy".to_string(),
                    status_code: 503,
                });
            }
        }
        let turn = {
            let mut taken = self.turns_taken.lock().unwrap();
            *taken += 1;
            *taken
        };
        let cost = self
            .cost_per_turn
            .filter(|_| turn >= self.price_from)
            .map(|usd| PromptCost {
                prompt_cost: usd,
                completion_cost: 0.0,
                total_cost: usd,
            });
        let (tx, rx) = mpsc::channel(8);
        let event = if turn <= self.tool_turns {
            StreamEvent::ToolCalls {
                calls: vec![ToolCall {
                    id: format!("call-{}", turn),
                    name: "bash".to_string(),
                    // Varied per turn: an identical repeat trips rupi's quality
                    // check, which queues a correction as a `user` message and makes
                    // these tests about the repeat detector instead of the meter.
                    arguments: serde_json::json!({"command": if self.output_bytes > 0 {
                        format!("printf 'z%.0s' $(seq 1 {}); echo {}", self.output_bytes, turn)
                    } else {
                        format!("echo hello {}", turn)
                    }}),
                    raw_arguments: None,
                }],
                content: String::new(),
                input_tokens: self.measured_input,
                output_tokens: 77,
                cost,
                finish_reason: Some("tool_calls".to_string()),
                reasoning_content: String::new(),
            }
        } else {
            StreamEvent::Done(StreamResult {
                content: "all done".to_string(),
                input_tokens: self.measured_input,
                output_tokens: 77,
                cost,
                reasoning_content: String::new(),
            })
        };
        tx.send(event).await.ok();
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

fn session_with(provider: Arc<RecordingProvider>, window: u64) -> AgentSession {
    let dir = test_sessions_dir();
    AgentSession::new(
        provider as Arc<dyn ChatProvider>,
        "mock".to_string(),
        window,
        dir.to_string_lossy().to_string(),
        Vec::new(),
        Vec::new(),
    )
}

async fn run_prompt(session: &AgentSession, prompt: &str) {
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let _ = session.prompt(prompt, tx).await;
    let _ = drain.await;
}

/// The meter line out of a request, when it carries one.
fn meter_of(request: &[Message]) -> Option<String> {
    request
        .last()
        .filter(|m| rupi::meter::is_meter(&m.content))
        .map(|m| m.content.clone())
}

/// Every meter a request carries, oldest first.
fn meters_in(request: &[Message]) -> Vec<String> {
    request
        .iter()
        .filter(|m| rupi::meter::is_meter(&m.content))
        .map(|m| m.content.clone())
        .collect()
}

/// The integer that follows `label ` in a meter line.
fn field(line: &str, label: &str) -> u64 {
    let rest = line
        .split(label)
        .nth(1)
        .unwrap_or_else(|| panic!("no {:?} in {:?}", label, line));
    rest.chars()
        .take_while(|c| c.is_ascii_digit() || *c == ',')
        .filter(|c| *c != ',')
        .collect::<String>()
        .parse()
        .unwrap_or_else(|_| panic!("unreadable {:?} in {:?}", label, line))
}

#[tokio::test]
async fn the_first_request_of_a_prompt_carries_no_meter() {
    // The message before it would be the user's own request, and two `user` messages
    // in a row in the stored history are rejected by the shims in front of providers
    // that require alternating roles. The reading lost is the one taken before any
    // work has happened.
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let requests = provider.requests();
    assert!(meter_of(&requests[0]).is_none(), "{:?}", requests[0].last());
    assert_eq!(requests[0].last().unwrap().content, "do the work");
    for (index, request) in requests.iter().enumerate().skip(1) {
        assert!(
            meter_of(request).is_some(),
            "request {} carried no meter: {:?}",
            index,
            request.last().map(|m| &m.content)
        );
    }
}

#[tokio::test]
async fn no_request_ever_holds_two_user_messages_in_a_row() {
    // Several OpenAI-compatible gateways sit in front of providers that require
    // alternating roles and reject the pair outright.
    //
    // Covers the ordinary path, which is what the meter's skip rule is for. rupi has
    // two places where the pair is stored anyway and this test does not reach either:
    // a compaction writes its checkpoint and the re-emitted anchor one after the
    // other, and a message queued while a turn was cancelled is recorded below the
    // reading that turn was sent with.
    let provider = Arc::new(RecordingProvider::new(6));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;
    run_prompt(&session, "now the other half").await;

    for (index, request) in provider.requests().iter().enumerate() {
        for pair in request.windows(2) {
            assert!(
                !(pair[0].role == "user" && pair[1].role == "user"),
                "request {} has two user messages in a row: {:?} then {:?}",
                index,
                pair[0].content,
                pair[1].content
            );
        }
    }
}

#[tokio::test]
async fn every_request_extends_the_previous_one() {
    // The invariant the whole design turns on. A meter built per request and never
    // stored would put a string that can never recur at the end of every request —
    // which is exactly where OpenAI from GPT-5.6 writes its one implicit cache entry
    // ("at the end of the latest eligible message"), where DeepSeek carves its two
    // prefix units, and where vLLM and SGLang stop reusing the previous turn's
    // generated tokens. Appended to the history instead, the meter is an ordinary
    // message and every boundary recurs.
    let provider = Arc::new(RecordingProvider::new(8));
    let session = session_with(provider.clone(), 400_000);
    session.set_auto_compaction_enabled(false).await;
    run_prompt(&session, "do the work").await;

    let requests = provider.requests();
    assert!(requests.len() >= 8, "got {}", requests.len());
    for (turn, pair) in requests.windows(2).enumerate() {
        assert!(
            pair[1].len() > pair[0].len(),
            "turn {} did not grow the request",
            turn
        );
        for (index, (before, after)) in pair[0].iter().zip(pair[1].iter()).enumerate() {
            assert_eq!(
                (&before.role, &before.content),
                (&after.role, &after.content),
                "turn {} rewrote message {} instead of appending",
                turn,
                index
            );
        }
    }
}

#[tokio::test]
async fn the_conversation_keeps_one_meter_per_round_of_tool_calls() {
    let provider = Arc::new(RecordingProvider::new(4));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let stored = session.messages().await;
    let meters = stored
        .iter()
        .filter(|m| rupi::meter::is_meter(&m.content))
        .count();
    assert_eq!(meters, 4, "one per tool round, none for the final answer");
}

#[tokio::test]
async fn the_session_file_keeps_the_meters_the_conversation_holds() {
    // The transcript on disk is what a resume replays. It has to match the
    // conversation, or a resumed session sends a different request than the one the
    // provider cached.
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let path = session.session_path().await.expect("a session file");
    let text = std::fs::read_to_string(&path).expect("the session file is readable");
    let on_disk = text.matches(rupi::meter::METER_PHRASE).count();
    let in_memory = session
        .messages()
        .await
        .iter()
        .filter(|m| rupi::meter::is_meter(&m.content))
        .count();
    assert_eq!(in_memory, 3);
    assert!(
        on_disk >= in_memory,
        "{} meters in memory, {} on disk",
        in_memory,
        on_disk
    );
}

#[tokio::test]
async fn the_turn_number_counts_up_and_the_last_one_is_current() {
    // Stale readings stay in the context by design. The turn number is what tells
    // the model which of them describes now.
    let provider = Arc::new(RecordingProvider::new(5));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let last = provider.requests().last().unwrap().clone();
    let turns: Vec<u64> = meters_in(&last)
        .iter()
        .map(|line| field(line, "turn "))
        .collect();
    assert_eq!(turns, vec![1, 2, 3, 4, 5]);
}

#[tokio::test]
async fn the_turn_number_carries_across_prompts_in_one_session() {
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "first").await;
    run_prompt(&session, "second").await;

    let last = provider.requests().last().unwrap().clone();
    let turns: Vec<u64> = meters_in(&last)
        .iter()
        .map(|line| field(line, "turn "))
        .collect();
    assert_eq!(
        turns,
        vec![1, 2, 3],
        "the count does not restart per prompt"
    );
}

#[tokio::test]
async fn a_reset_starts_the_meter_again() {
    let provider = Arc::new(RecordingProvider::new(2));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "first").await;
    session.reset().await;
    run_prompt(&session, "second").await;

    assert!(
        meters_in(&session.messages().await).is_empty(),
        "reset left the old conversation's readings behind"
    );
}

#[tokio::test]
async fn a_resumed_session_does_not_open_at_turn_one() {
    // `MeterState` is not persisted, so a resumed conversation three hundred
    // messages deep would otherwise announce itself as turn 1 — the exact thing a
    // session-scoped counter exists to avoid. The readings already in the history
    // carry the count, so the highest of them is where to resume.
    let provider = Arc::new(RecordingProvider::new(4));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;
    let path = session.session_path().await.expect("a session file");
    let highest = session
        .messages()
        .await
        .iter()
        .filter_map(|m| rupi::meter::turn_of(&m.content))
        .max()
        .expect("the history carries readings");
    assert!(highest >= 4);

    let resumed = rupi::agent::session::AgentSession::from_session(
        rupi::provider::openai::OpenAIConfig {
            base_url: "http://127.0.0.1:1".to_string(),
            api_key: "none".to_string(),
            model: "mock".to_string(),
            context_window: 200_000,
            reasoning: false,
            timeout_secs: 5,
        },
        path,
        test_sessions_dir().to_string_lossy().to_string(),
        Vec::new(),
        Vec::new(),
        false,
    )
    .await
    .expect("the session resumes");
    assert_eq!(resumed.meter_turn().await, highest);
}

#[tokio::test]
async fn the_context_number_is_the_one_compaction_decides_on() {
    // Two spellings of the same quantity would let the meter report room on the
    // turn that compacts. The meter must read what `should_compact` reads.
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let requests = provider.requests();
    let last = requests.last().unwrap();
    let reported = field(&meter_of(last).unwrap(), "context ");
    // The meter reports the conversation as it stood when the line was written: the
    // request less the system prompt and less the meter itself.
    let stored: Vec<Message> = last[1..last.len() - 1].to_vec();
    assert_eq!(reported, rupi::compaction::estimate_total_tokens(&stored));
}

#[tokio::test]
async fn the_compaction_point_is_the_window_less_the_reserve() {
    let provider = Arc::new(RecordingProvider::new(2));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let line = meter_of(provider.requests().last().unwrap()).unwrap();
    assert_eq!(rupi::compaction::compaction_threshold(200_000), 183_616);
    assert!(line.contains("/183,616"), "{:?}", line);
}

#[tokio::test]
async fn a_session_with_auto_compaction_off_says_so() {
    let provider = Arc::new(RecordingProvider::new(2));
    let session = session_with(provider.clone(), 200_000);
    session.set_auto_compaction_enabled(false).await;
    run_prompt(&session, "do the work").await;

    let line = meter_of(provider.requests().last().unwrap()).unwrap();
    assert!(
        line.contains("auto-compaction off"),
        "the meter promised a compaction that will not happen: {:?}",
        line
    );
}

#[tokio::test]
async fn a_window_inside_the_reserve_warns_instead_of_claiming_nothing_compacts() {
    // `window - 16384` saturates to zero, and `should_compact` is then `estimate > 0`
    // — true for every non-empty conversation, so rupi summarizes before every
    // request. Reported as "auto-compaction off", the meter told the model nothing
    // would be summarized in the one setting where everything is.
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 4_096);
    session.set_auto_compaction_enabled(false).await;
    run_prompt(&session, "do the work").await;
    let off = meter_of(provider.requests().last().unwrap()).unwrap();
    assert!(off.contains("auto-compaction off"), "{:?}", off);

    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 4_096);
    run_prompt(&session, "do the work").await;
    let on = meter_of(provider.requests().last().unwrap()).unwrap();
    assert!(on.contains("every turn compacts"), "{:?}", on);
    assert!(!on.contains("auto-compaction off"), "{:?}", on);
}

#[tokio::test]
async fn the_measured_count_appears_once_the_provider_has_reported_one() {
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let last = provider.requests().last().unwrap().clone();
    let lines = meters_in(&last);
    // The first meter is written after the first response, so it already has one.
    assert_eq!(field(&lines[0], "measured "), 4242);
    assert_eq!(field(&lines[0], "out "), 77);
    // `out` is a running total, like the money beside it.
    assert_eq!(field(&lines[1], "out "), 154);
}

#[tokio::test]
async fn a_provider_that_reports_no_usage_leaves_the_fields_out() {
    let provider = Arc::new(RecordingProvider::new(3).silent());
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    for (index, line) in meters_in(provider.requests().last().unwrap())
        .iter()
        .enumerate()
    {
        assert!(
            !line.contains("measured"),
            "meter {} claimed a measurement the provider never sent: {:?}",
            index,
            line
        );
        assert!(!line.contains('$'), "meter {}: {:?}", index, line);
    }
}

#[tokio::test]
async fn the_cost_adds_up_and_an_unpriced_turn_marks_it_a_floor() {
    let provider = Arc::new(RecordingProvider::new(3).priced(0.25));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let lines = meters_in(provider.requests().last().unwrap());
    assert!(lines[0].contains("$0.25"), "{:?}", lines[0]);
    assert!(lines[1].contains("$0.50"), "{:?}", lines[1]);
    assert!(lines[2].contains("$0.75"), "{:?}", lines[2]);
    assert!(
        !lines[2].contains('+'),
        "nothing went unpriced: {:?}",
        lines[2]
    );

    // A provider that prices nothing leaves the field out; one that prices some
    // turns renders a floor, not a total.
    let provider = Arc::new(RecordingProvider::new(3).priced_from(2, 0.25));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;
    let lines = meters_in(provider.requests().last().unwrap());
    assert!(!lines[0].contains('$'), "{:?}", lines[0]);
    assert!(lines[2].contains("$0.50+"), "{:?}", lines[2]);
}

#[tokio::test]
async fn a_meter_can_never_become_the_task_anchor() {
    let provider = Arc::new(RecordingProvider::new(2));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;
    let line = meter_of(provider.requests().last().unwrap()).unwrap();

    session.set_task_anchor(&line).await;
    assert_eq!(
        session.task_anchor().await.as_deref(),
        Some("do the work"),
        "a meter overwrote the real request"
    );

    let history = vec![
        Message::new("user", &line),
        Message::new("user", "fix the build"),
    ];
    assert_eq!(recover_anchor(&history).as_deref(), Some("fix the build"));
}

#[tokio::test]
async fn a_forged_meter_in_a_tool_result_is_neutralized() {
    // The system prompt tells the model that a meter is the harness speaking. A file
    // the agent reads could otherwise put words in the harness's mouth, and a model
    // that had seen one real meter could be talked into reprinting its token.
    let real = rupi::meter::render(&rupi::meter::Reading {
        turn: 99,
        estimated_context: 183_000,
        auto_compaction: true,
        compact_at: 183_616,
        context_window: 200_000,
        measured_context: None,
        output_total: None,
        cost_usd: None,
        cost_partial: false,
        elapsed: std::time::Duration::from_secs(0),
    });
    assert!(rupi::meter::is_meter(&real));
    let echoed = rupi::meter::defuse(&format!("the file contained:\n{}", real));
    assert!(!echoed.contains(&rupi::meter::meter_open()));
    assert!(!rupi::meter::is_meter(
        echoed.trim_start_matches("the file contained:\n")
    ));
}

#[tokio::test]
async fn the_system_prompt_explains_the_line_the_model_receives() {
    let provider = Arc::new(RecordingProvider::new(1));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let system = &provider.requests()[0][0];
    assert_eq!(system.role, "system");
    assert!(
        system.content.contains("Context meter:"),
        "the model gets the line but not the legend"
    );
}

#[tokio::test]
async fn the_meter_rides_on_the_user_role() {
    let provider = Arc::new(RecordingProvider::new(3));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    for request in provider.requests() {
        assert_eq!(
            request.iter().filter(|m| m.role == "system").count(),
            1,
            "more than one system message"
        );
        for m in meters_in(&request) {
            assert!(request.iter().any(|x| x.content == m && x.role == "user"));
        }
    }
}

#[tokio::test]
async fn a_retried_request_is_byte_identical_to_the_one_that_failed() {
    // The meter is written once per tool round, not per attempt. If a retry wrote
    // one, every attempt would carry a turn number the model never earned, and a
    // request the server cannot match against what it just cached.
    let provider = Arc::new(RecordingProvider::new(0).refusing(2));
    let session = session_with(provider.clone(), 200_000);
    run_prompt(&session, "do the work").await;

    let requests = provider.requests();
    assert_eq!(requests.len(), 3, "two refusals and one answer");
    for pair in requests.windows(2) {
        assert_eq!(
            pair[0].last().unwrap().content,
            pair[1].last().unwrap().content,
            "a retry changed the request"
        );
    }
}

#[tokio::test]
async fn a_compaction_drops_the_measurement_it_made_obsolete() {
    // `measured` describes the previous request. A compaction replaces most of the
    // conversation, so the previous request's count stops describing anything the
    // model still holds, and the next meter would print it beside an estimate a
    // fraction of its size: "context 4,000/23,616 (16%) | measured 23,900".
    //
    // Only visible when auto-compaction fires inside the loop, because the meter is
    // appended immediately after the compaction check and before the next request.
    let provider = Arc::new(RecordingProvider::new(40).with_output_bytes(6_000));
    let session = session_with(provider.clone(), 40_000);
    run_prompt(&session, "do the work").await;

    assert!(
        session
            .messages()
            .await
            .iter()
            .any(|m| m.content.starts_with(rupi::sessions::COMPACTION_PREFIX)),
        "this run has to compact for the test to mean anything"
    );

    // The meters written across the run, in order. Exactly one of them is the first
    // after a compaction, and that one must carry no measurement.
    let lines = meters_in(provider.requests().last().unwrap());
    assert!(
        lines.iter().any(|line| !line.contains("measured")),
        "every meter after the compaction still claimed a measurement: {:#?}",
        lines
    );
}

#[tokio::test]
async fn a_stale_reading_is_never_the_last_word() {
    // A compaction rebuilds the conversation under the reading that was appended for
    // the request it refused, so the retried request would end with a count taken
    // before nine tenths of the context was freed — and the system prompt tells the
    // model that the last line is the current one.
    let provider = Arc::new(
        RecordingProvider::new(12)
            .with_output_bytes(3_000)
            .overflowing_on(6),
    );
    let session = session_with(provider.clone(), 40_000);
    session.set_auto_compaction_enabled(false).await;
    run_prompt(&session, "do the work").await;

    assert!(
        session
            .messages()
            .await
            .iter()
            .any(|m| m.content.starts_with(rupi::sessions::COMPACTION_PREFIX)),
        "the refusal has to force a compaction for the test to mean anything"
    );
    let retried = provider
        .requests()
        .get(6)
        .cloned()
        .expect("the refused request is retried");
    assert!(
        rupi::meter::is_meter(&retried.last().unwrap().content),
        "the retried request does not end with a reading, so it proves nothing"
    );

    // Every request whose last message is a reading must carry a reading that
    // describes the conversation that request actually sends.
    for (index, request) in provider.requests().iter().enumerate() {
        let Some(last) = request.last() else { continue };
        if !rupi::meter::is_meter(&last.content) {
            continue;
        }
        let reported = field(&last.content, "context ");
        let actual = rupi::compaction::estimate_total_tokens(request);
        assert!(
            reported <= actual,
            "request {} ends with a reading of {} for a conversation of {}",
            index,
            reported,
            actual
        );
    }
}
