use std::io::{stdout, Write};
use std::sync::Arc;

use crate::agent::session::AgentSession;
use crate::modes::stdin::{read_line_edited, spawn_streaming_reader, CANCEL_LOOP_SIG, EOF_SIG};
use crate::rpc::types::{AgentEvent, AgentMessage, AssistantMessageEvent, MessageContent};

/// Side questions asked in this run, newest last.
///
/// Held here and nowhere else, on purpose. A side question that reached the
/// session history would stop being one: the next real turn would carry it, and
/// the agent would treat an aside as part of the work. Keeping them in the mode
/// that prints them also means they vanish with the process, which is the right
/// lifetime for something that was never part of the conversation.
static ASIDES: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

/// How many to keep. Enough to look back over a working session, bounded so a
/// long one cannot grow without limit.
const ASIDES_KEPT: usize = 20;

fn remember_aside(question: String, answer: String) {
    if let Ok(mut list) = ASIDES.lock() {
        list.push((question, answer));
        let extra = list.len().saturating_sub(ASIDES_KEPT);
        if extra > 0 {
            list.drain(..extra);
        }
    }
}

/// The side questions this run has answered, oldest first.
fn asides() -> Vec<(String, String)> {
    ASIDES.lock().map(|list| list.clone()).unwrap_or_default()
}

/// Run the interactive REPL mode with concurrent stdin + event reading.
/// While the agent generates output, the prompt stays active for steer/follow-up.
pub async fn run_interactive(session: Arc<AgentSession>) {
    // Checkpoints are taken only here. A headless run has nobody to choose, and
    // a `-p` call that quietly copied every file it touched would be a cost its
    // caller did not ask for.
    if let Some(path) = session.session_path().await {
        if let Some(id) = path.file_stem().and_then(|s| s.to_str()) {
            if let Some(parent) = path.parent() {
                crate::rewind::enable(parent.join("checkpoints").join(id));
            }
        }
    }

    let _ = writeln!(stdout(), "rupi interactive mode. Type your prompts. Enter to submit, Alt+Enter for multi-line. Exit: Ctrl+D, /exit, /quit, or 'exit'. Double-Esc to cancel loop.");
    let _ = stdout().flush();

    // Inline helper to run interact_text on a blocking thread
    loop {
        // Read input with full line editing at the "> " prompt
        let line = tokio::task::spawn_blocking(move || read_line_edited("> "))
            .await
            .ok()
            .flatten();

        let line = match line {
            Some(l) if l.trim().is_empty() => continue,
            Some(l) => l,
            None => break, // Ctrl+D
        };

        if line == CANCEL_LOOP_SIG {
            session.cancel_loop().await;
            let _ = writeln!(stdout(), "\n[loop cancelled]");
            let _ = stdout().flush();
            continue;
        }

        if line == EOF_SIG {
            session.cancel_loop().await;
            break;
        }

        match handle_command(&session, &line).await {
            CommandAction::Continue => continue,
            CommandAction::Break => break,
            CommandAction::Prompt(prompt_line) => {
                let held = process_prompt(&session, &prompt_line).await;
                for command in held {
                    match handle_command(&session, &command).await {
                        CommandAction::Break => return,
                        // A held command that itself asks for a turn is run as
                        // one, and anything it holds in turn is dropped: a
                        // chain of commands feeding each other prompts is not
                        // something a person typed.
                        CommandAction::Prompt(line) => {
                            let _ = process_prompt(&session, &line).await;
                        }
                        CommandAction::Continue => {}
                    }
                }
            }
        }
    }
}

enum CommandAction {
    Continue,
    Break,
    Prompt(String),
}

async fn handle_command(session: &Arc<AgentSession>, line: &str) -> CommandAction {
    if line == "exit" || line == "/exit" || line == "/quit" {
        return CommandAction::Break;
    }

    if let Some(text) = line.strip_prefix("/steer ") {
        let steer_text = text.trim().to_string();
        if !steer_text.is_empty() {
            session.steer(&steer_text).await;
            session.abort().await;
            let _ = writeln!(stdout(), "Steer queued: {}", steer_text);
        } else {
            let _ = writeln!(stdout(), "Usage: /steer <message to interrupt with>");
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if line == "/stop" {
        session.cancel_loop().await;
        let _ = writeln!(stdout(), "Loop cancelled.");
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if let Some(text) = line.strip_prefix("/loop ") {
        let loop_text = text.trim().to_string();
        if !loop_text.is_empty() {
            session.set_loop(Some(loop_text.clone())).await;
            let _ = writeln!(stdout(), "Loop started: {}", loop_text);
            let _ = stdout().flush();
            return CommandAction::Prompt(loop_text);
        }
        let _ = writeln!(stdout(), "Usage: /loop <prompt to repeat>");
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if let Some(text) = line.strip_prefix("/goal ") {
        let goal_text = text.trim().to_string();
        if !goal_text.is_empty() {
            session.set_goal(Some(goal_text.clone())).await;
            let _ = writeln!(stdout(), "Goal set and starting work: {}", goal_text);
            let _ = stdout().flush();
            return CommandAction::Prompt(goal_text);
        }
        let _ = writeln!(stdout(), "Usage: /goal <description of what to achieve>");
        let _ = stdout().flush();
        return CommandAction::Continue;
    }
    if line == "/goal" {
        match session.goal_status().await {
            Some(g) => {
                let _ = writeln!(stdout(), "Current goal: {}", g);
            }
            None => {
                let _ = writeln!(stdout(), "No goal set.");
            }
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if line == "/compact" {
        match session.compact().await {
            Ok(result) => {
                let _ = writeln!(
                    stdout(),
                    "Compaction complete: {} tokens before",
                    result.tokens_before
                );
            }
            Err(e) => {
                let _ = writeln!(stdout(), "Compaction skipped: {}", e);
            }
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if line.starts_with("/model ") || line == "/model" {
        let parts: Vec<&str> = line.splitn(2, ' ').collect();
        if parts.len() == 2 {
            let model_spec = parts[1].trim();
            if !model_spec.is_empty() {
                session.set_model(model_spec.to_string());
                let _ = writeln!(stdout(), "Switched to model: {}", model_spec);
            }
        } else {
            let _ = writeln!(stdout(), "Current model: {}", session.model());
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    // `/models` asks the provider in use, so the list is whatever that account
    // actually serves. `/model` stays as it was, for anyone who typed it before.
    if line == "/models" || line.starts_with("/models ") {
        if let Some(wanted) = line.strip_prefix("/models ").map(str::trim) {
            if !wanted.is_empty() {
                session.set_model(wanted.to_string());
                let _ = writeln!(stdout(), "Switched to model: {}", wanted);
                let _ = stdout().flush();
                return CommandAction::Continue;
            }
        }
        let current = session.model();
        match session.available_models().await {
            Ok(models) if !models.is_empty() => {
                let _ = writeln!(stdout(), "Models this provider serves:");
                for id in &models {
                    let mark = if *id == current { "*" } else { " " };
                    let _ = writeln!(stdout(), " {} {}", mark, id);
                }
                let _ = writeln!(
                    stdout(),
                    "\n{} models. Current: {}. Switch with /models <id>.",
                    models.len(),
                    current
                );
            }
            Ok(_) => {
                let _ = writeln!(
                    stdout(),
                    "This provider lists no models. Current: {}. Switch with /models <id>.",
                    current
                );
            }
            Err(e) => {
                // A provider that will not list is still usable, so say what
                // failed and leave the session alone.
                let _ = writeln!(
                    stdout(),
                    "Could not read the model list: {}\nCurrent: {}. Switch with /models <id> anyway.",
                    e,
                    current
                );
            }
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if line == "/thinking" || line.starts_with("/thinking ") {
        const LEVELS: [&str; 4] = ["off", "low", "medium", "high"];
        if let Some(wanted) = line.strip_prefix("/thinking ").map(str::trim) {
            if !wanted.is_empty() {
                let wanted = wanted.to_ascii_lowercase();
                if !LEVELS.contains(&wanted.as_str()) {
                    let _ = writeln!(
                        stdout(),
                        "Unknown level: {}. Use one of: {}.",
                        wanted,
                        LEVELS.join(", ")
                    );
                    let _ = stdout().flush();
                    return CommandAction::Continue;
                }
                session.set_thinking_level(wanted.clone()).await;
                let _ = writeln!(
                    stdout(),
                    "{}",
                    if wanted == "off" {
                        "Reasoning effort off. The request carries no such field.".to_string()
                    } else {
                        format!("Reasoning effort: {}.", wanted)
                    }
                );
                let _ = stdout().flush();
                return CommandAction::Continue;
            }
        }
        let current = session.thinking_level().await;
        let _ = writeln!(stdout(), "Reasoning effort: {}", current);
        let _ = writeln!(
            stdout(),
            "Levels: {}. Set with /thinking <level>.",
            LEVELS.join(", ")
        );
        if current == "off" {
            let _ = writeln!(
                stdout(),
                "Off leaves the field out of the request, which is what a model that does not reason expects."
            );
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    // A question asked beside the work. It reads the conversation, calls no
    // tool, and leaves no message behind, so the next real turn sends the
    // prefix it would have sent anyway.
    if line == "/btw" || line.starts_with("/btw ") {
        let question = line.strip_prefix("/btw").unwrap_or("").trim().to_string();
        if question.is_empty() {
            // No question: show what was already asked, which is the only record
            // of it anywhere.
            let earlier = asides();
            match earlier.last() {
                Some((last_question, last_answer)) => {
                    for (q, _) in earlier.iter().rev().skip(1).take(4).rev() {
                        let _ = writeln!(stdout(), "  (earlier) {}", q);
                    }
                    let _ = writeln!(stdout(), "\n/btw {}\n{}", last_question, last_answer);
                    if earlier.len() > 5 {
                        let _ = writeln!(stdout(), "\n{} older, not shown.", earlier.len() - 5);
                    }
                }
                None => {
                    let _ = writeln!(
                        stdout(),
                        "Usage: /btw <question>\nAsks about this session without adding to it. No tools: it answers from what is already here."
                    );
                }
            }
            let _ = stdout().flush();
            return CommandAction::Continue;
        }
        let _ = writeln!(stdout(), "(asking beside the work, no tools)");
        let _ = stdout().flush();
        match session.side_question(&question).await {
            Ok(answer) => {
                let answer = answer.trim().to_string();
                let _ = writeln!(stdout(), "{}", answer);
                remember_aside(question, answer);
            }
            Err(e) => {
                let _ = writeln!(stdout(), "The side question failed: {}", e);
            }
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    // Put the files, the conversation, or both back to where a prompt found
    // them. Interactive only, which is where the checkpoints are taken.
    if line == "/rewind" || line.starts_with("/rewind ") {
        if !crate::rewind::enabled() {
            let _ = writeln!(stdout(), "Rewind is not on for this session.");
            let _ = stdout().flush();
            return CommandAction::Continue;
        }
        let points = crate::rewind::list();
        if points.is_empty() {
            let _ = writeln!(stdout(), "Nothing to rewind to yet: no prompt has run.");
            let _ = stdout().flush();
            return CommandAction::Continue;
        }
        let argument = line.strip_prefix("/rewind").unwrap_or("").trim();
        if argument.is_empty() {
            let _ = writeln!(stdout(), "Prompts in this session:");
            for point in &points {
                let _ = writeln!(stdout(), " {:>3}. {}", point.index, point.summary());
            }
            let _ = writeln!(
                stdout(),
                "\n/rewind <n>        put the files and the conversation back\n\
                 /rewind <n> code   the files only\n\
                 /rewind <n> chat   the conversation only\n\n\
                 Reaches files the agent changed with edit or write. Anything else\n\
                 a command touched is not tracked, so use git for those."
            );
            let _ = stdout().flush();
            return CommandAction::Continue;
        }
        let mut parts = argument.split_whitespace();
        let Some(index) = parts.next().and_then(|n| n.parse::<usize>().ok()) else {
            let _ = writeln!(stdout(), "Usage: /rewind <n> [code|chat]");
            let _ = stdout().flush();
            return CommandAction::Continue;
        };
        let what = parts.next().unwrap_or("both").to_ascii_lowercase();
        if !["both", "code", "chat"].contains(&what.as_str()) {
            let _ = writeln!(
                stdout(),
                "Unknown choice: {}. Use code, chat, or neither for both.",
                what
            );
            let _ = stdout().flush();
            return CommandAction::Continue;
        }
        let Some(keep) = crate::rewind::message_count_at(index) else {
            let _ = writeln!(
                stdout(),
                "No prompt {} in this session. There are {}.",
                index,
                points.len()
            );
            let _ = stdout().flush();
            return CommandAction::Continue;
        };
        if what != "chat" {
            let done = crate::rewind::restore_code(index);
            let _ = writeln!(stdout(), "Restored {} file(s).", done.files);
            for path in &done.skipped {
                let _ = writeln!(
                    stdout(),
                    "  skipped {} (a symlink or a hard link reaches a file the agent never touched)",
                    path.display()
                );
            }
        }
        if what != "code" {
            let dropped = session.rewind_messages(keep).await;
            let _ = writeln!(
                stdout(),
                "Dropped {} message(s) from the conversation.",
                dropped
            );
        }
        // The prompt comes back so it can be sent again or changed, which is the
        // reason most rewinds happen.
        if let Some(point) = points.iter().find(|p| p.index == index) {
            let _ = writeln!(stdout(), "\nThe prompt was: {}", point.prompt.trim());
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    if line == "/session" {
        let path = session.session_path().await;
        match path {
            Some(p) => {
                let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown");
                let _ = writeln!(stdout(), "Session ID: {}", id);
            }
            None => {
                let _ = writeln!(stdout(), "No active session.");
            }
        }
        let _ = stdout().flush();
        return CommandAction::Continue;
    }

    CommandAction::Prompt(line.to_string())
}

/// Run one turn, and hand back any commands typed while it ran.
///
/// They are returned rather than run here: running a command from inside the
/// turn's own event loop would re-enter the dispatcher while this turn still
/// owns the terminal.
async fn process_prompt(session: &Arc<AgentSession>, initial_input: &str) -> Vec<String> {
    // Opened before the turn, holding the length of the conversation as it
    // stood, which is what a conversation restore returns to.
    crate::rewind::begin(initial_input, session.messages().await.len());

    let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();
    let mut interrupted: Option<String> = None;

    // Spawn the prompt in a background task
    let sess = session.clone();
    let tx = event_tx.clone();
    let prompt_msg = initial_input.to_string();

    let prompt_handle = tokio::spawn(async move {
        if let Err(e) = sess.prompt(&prompt_msg, tx.clone()).await {
            let _ = tx.send(AgentEvent::message_end(AgentMessage {
                role: "assistant".to_string(),
                content: vec![MessageContent {
                    content_type: "text".to_string(),
                    text: Some(format!("Error: {}", e)),
                }],
                model: None,
                usage: None,
                stop_reason: Some("error".to_string()),
            }));
            let _ = tx.send(AgentEvent::turn_end());
            let _ = tx.send(AgentEvent::agent_end());
        }
    });

    // Spawn a temporary stdin reader for steer/follow-up during streaming.
    //
    // Not while a human approves each tool call. The approval prompt blocks on
    // stdin, and this reader is already parked in its own blocking read, so it wins
    // the keystroke every time: the answer is queued as a steer, the prompt never
    // returns, and the tool call hangs for good. Approval mode is the stricter
    // guarantee, so it keeps the terminal; mid-turn steering is unavailable while
    // it is on.
    let (stdin_tx, mut stdin_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let streaming_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let approval_owns_stdin = session.requires_approval().await;
    let reader = if approval_owns_stdin {
        None
    } else {
        Some(spawn_streaming_reader(stdin_tx, streaming_stop.clone()))
    };

    // Event loop
    let mut got_text = false;
    let mut saw_reasoning = false;
    // Commands typed while the turn was running, to be run once it ends.
    let mut held_commands: Vec<String> = Vec::new();

    // Keystrokes waiting to be acted on.
    let mut pending_input: Vec<String> = Vec::new();

    loop {
        while let Ok(input) = stdin_rx.try_recv() {
            pending_input.push(input);
        }
        for input in pending_input.drain(..) {
            if input == CANCEL_LOOP_SIG || input == EOF_SIG {
                session.cancel_loop().await;
                let _ = writeln!(stdout(), "\n[loop cancelled]");
                let _ = stdout().flush();
                if input == EOF_SIG {
                    streaming_stop.store(true, std::sync::atomic::Ordering::SeqCst);
                    // Ctrl+D ends the session, so nothing held is run.
                    return Vec::new();
                }
                continue;
            }
            if let Some(text) = input.strip_prefix("/steer ") {
                let steer_text = text.trim().to_string();
                session.abort().await;
                interrupted = Some(steer_text);
                let _ = writeln!(stdout(), "\n[interrupted]");
            } else if input == "/stop" {
                // Acts on the turn that is running, so it cannot wait for it.
                session.cancel_loop().await;
                let _ = writeln!(stdout(), "\n[loop cancelled]");
            } else if input.starts_with('/') {
                // A command, not something to say to the model.
                //
                // The answer reaches the screen before the turn is marked done,
                // so a person who reads it and types `/thinking` is typing
                // inside a window where this reader is still live. Queued as a
                // follow-up, that command was sent as a user message and came
                // back as an answer *about* thinking. Held here, it runs as a
                // command the moment the turn ends.
                let _ = writeln!(stdout(), "\n[{} will run when this turn ends]", input);
                held_commands.push(input);
            } else {
                session.follow_up(&input).await;
                let _ = writeln!(stdout(), "\n[queued]");
            }
            let _ = stdout().flush();
        }

        // Wait for the model or for the keyboard, whichever speaks first.
        //
        // Waiting on the model alone meant the keyboard was read only when an
        // event happened to arrive. A model that thinks for ten seconds sends
        // nothing in that time, so Double-Esc did not cancel, a steer did not
        // interrupt and a follow-up was not queued until the turn produced
        // something — and cancelling is what a person reaches for exactly when
        // a turn is taking too long.
        tokio::select! {
            Some(input) = stdin_rx.recv() => {
                pending_input.push(input);
            }
            event = event_rx.recv() => {
                match event {
                    Some(AgentEvent::MessageUpdate { assistant_message_event, .. }) => {
                        match &assistant_message_event {
                            AssistantMessageEvent::TextDelta { delta } => {
                                if saw_reasoning {
                                    let _ = writeln!(stdout());
                                    saw_reasoning = false;
                                }
                                got_text = true;
                                let _ = write!(stdout(), "{}", delta);
                            }
                            AssistantMessageEvent::ThinkingDelta { delta } => {
                                saw_reasoning = true;
                                let _ = write!(stdout(), "\x1b[2m{}\x1b[22m", delta);
                            }
                        }
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::MessageEnd { message, .. }) => {
                        if !got_text {
                            for c in &message.content {
                                if let Some(text) = &c.text {
                                    let _ = write!(stdout(), "{}", text);
                                    got_text = true;
                                }
                            }
                        }
                        if let Some(reason) = &message.stop_reason {
                            if reason == "error" || reason == "timeout" {
                                if !got_text {
                                    let _ = write!(stdout(), "[Request failed: {}", reason);
                                } else {
                                    let _ = writeln!(stdout(), "\n[Request failed: {}", reason);
                                }
                            }
                        }
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::ToolExecutionUpdate { stream, chunk, .. })
                        if stream == crate::tools::BASH_STATUS_STREAM =>
                    {
                        // The only progress event the terminal prints. A command
                        // may now run for as long as it keeps working, and a
                        // silent hour looked exactly like a hung agent.
                        let _ = writeln!(stdout(), "[bash: {}]", chunk.trim());
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::ToolExecutionStart { tool_name, arguments, .. }) => {
                        let args_str = serde_json::to_string(&arguments).unwrap_or_default();
                        let cmd = if args_str.len() > 120 {
                            let end = args_str.floor_char_boundary(117);
                            format!("{}...", &args_str[..end])
                        } else {
                            args_str
                        };
                        // Not while a human is being asked. This line and the
                        // approval prompt are written by different tasks, so
                        // their order is whichever wins the race, and a line
                        // that lands after the question pushes it up the screen
                        // — the same repaint hazard the prompt strips control
                        // bytes to avoid. The prompt already names the tool and
                        // shows its arguments in full, uncut.
                        if !approval_owns_stdin {
                            let _ = writeln!(stdout(), "\n[Tool: {} {}]", tool_name, cmd);
                        }
                        // A fused command is shell execution and it sorts last in the
                        // serialized arguments, so the line above cuts it off for any
                        // realistic edit. Show it on its own line, before it runs.
                        if let Some(fused) = crate::tools::fused_command(&tool_name, &arguments) {
                            // In full. This is the only place the fused command is
                            // shown before it runs, and a silent cut here lets a
                            // long command look complete while its tail is hidden.
                            // Control bytes stripped: a command carrying an ESC
                            // sequence could otherwise repaint this line.
                            let safe: String = fused
                                .chars()
                                .map(|c| if c == '\t' || !c.is_control() { c } else { '\u{fffd}' })
                                .collect();
                            let _ = writeln!(stdout(), "[Tool: bash (fused) {}]", safe);
                        }
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::ToolExecutionEnd { tool_name, result, .. }) => {
                        let truncated = if result.len() > 800 {
                            let end = result.floor_char_boundary(797);
                            format!("{}...\n[+ {} more chars]", &result[..end], result.len() - end)
                        } else {
                            result.clone()
                        };
                        // "completed" is a claim about what happened. A refused
                        // call ends here too, and calling that completion reads
                        // as success to a person and to anything parsing these
                        // lines.
                        let label = if result.starts_with(crate::tools::DENIED_PREFIX) {
                            "denied"
                        } else {
                            "completed"
                        };
                        let _ = writeln!(
                            stdout(),
                            "[{} {}]\n---\n{}\n---",
                            tool_name,
                            label,
                            truncated
                        );
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::AgentStart { .. }) => {
                        let _ = write!(stdout(), "\n[running...]\n");
                        let _ = stdout().flush();
                    }
                    Some(AgentEvent::AgentEnd { .. }) | None => {
                        break;
                    }
                    _ => { let _ = stdout().flush(); }
                }
            }
        }
    }

    // Stop the streaming reader
    streaming_stop.store(true, std::sync::atomic::Ordering::SeqCst);

    // Wait for the reader to leave, so a line it was still reading is in the
    // channel before the drain below looks.
    if let Some(reader) = reader {
        let _ = tokio::task::spawn_blocking(move || reader.join()).await;
    }

    // Drain what arrived after the last pass over the channel.
    //
    // The event loop reads the channel at the top of each iteration and then
    // breaks on `AgentEnd`. A line delivered in between is still in the
    // channel, and the receiver is about to be dropped — so it was typed, it
    // was echoed on screen, and it did nothing. That gap is wide enough to
    // catch a person who reads the answer and types their next line at once,
    // which is every person.
    while let Ok(input) = stdin_rx.try_recv() {
        if input == CANCEL_LOOP_SIG || input == EOF_SIG {
            continue;
        }
        held_commands.push(input);
    }

    let _ = prompt_handle.await;

    // If interrupted by steer, immediately start a new prompt
    if let Some(steer_text) = interrupted {
        let _ = writeln!(stdout(), "[steer: {}]", steer_text);
        let _ = stdout().flush();
        let sess2 = session.clone();
        let tx2 = event_tx.clone();
        let handle2 = tokio::spawn(async move {
            let _ = sess2.prompt(&steer_text, tx2).await;
        });
        let mut got2 = false;

        // Spawn another streaming reader for the steer prompt
        let (stdin_tx2, mut stdin_rx2) = tokio::sync::mpsc::unbounded_channel::<String>();
        let stop2 = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        spawn_streaming_reader(stdin_tx2, stop2.clone());

        loop {
            while let Ok(input) = stdin_rx2.try_recv() {
                if input == CANCEL_LOOP_SIG || input == EOF_SIG {
                    session.cancel_loop().await;
                    let _ = writeln!(stdout(), "\n[loop cancelled]");
                    let _ = stdout().flush();
                    stop2.store(true, std::sync::atomic::Ordering::SeqCst);
                    return held_commands;
                }
                if session.is_streaming().await && input.starts_with("/steer ") {
                    let t = input[7..].trim().to_string();
                    session.steer(&t).await;
                    let _ = writeln!(stdout(), "\n[interrupted]");
                    let _ = stdout().flush();
                }
            }
            match event_rx.recv().await {
                Some(AgentEvent::MessageUpdate {
                    assistant_message_event,
                    ..
                }) => {
                    match &assistant_message_event {
                        AssistantMessageEvent::TextDelta { delta } => {
                            if saw_reasoning {
                                let _ = writeln!(stdout());
                                saw_reasoning = false;
                            }
                            got2 = true;
                            let _ = write!(stdout(), "{}", delta);
                        }
                        AssistantMessageEvent::ThinkingDelta { delta } => {
                            saw_reasoning = true;
                            let _ = write!(stdout(), "\x1b[2m{}\x1b[22m", delta);
                        }
                    }
                    let _ = stdout().flush();
                }
                Some(AgentEvent::MessageEnd { message, .. }) => {
                    if !got2 {
                        for c in &message.content {
                            if let Some(text) = &c.text {
                                let _ = write!(stdout(), "{}", text);
                                got2 = true;
                            }
                        }
                    }
                    let _ = stdout().flush();
                }
                Some(AgentEvent::AgentEnd { .. }) | None => {
                    break;
                }
                _ => {}
            }
        }
        stop2.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = handle2.await;
    }

    let _ = writeln!(std::io::stdout());
    let _ = stdout().flush();
    held_commands
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::openai::OpenAIConfig;

    #[tokio::test]
    async fn test_interactive_mode_creates() {
        let config = OpenAIConfig {
            base_url: "https://api.example.com".into(),
            api_key: "test-key".into(),
            model: "gpt-4".into(),
            context_window: 8192,
            reasoning: false,
            timeout_secs: 0,
        };
        let session = Arc::new(AgentSession::from_config(config));
        assert_eq!(session.model(), "gpt-4");
    }
}
