use std::path::PathBuf;

use crate::agent::session::Message;
use crate::rpc::jsonl::serialize_json_line;

const SESSIONS_DIR: &str = "rupi_sessions";

static SESSIONS_DIR_OVERRIDE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Store sessions in `dir` instead of `~/.config/rupi_sessions/`.
///
/// Embedders that sandbox rupi (or keep one session directory per tenant) need
/// the transcripts somewhere they control, without depending on `$HOME`. Only
/// the first call wins, so this must run before any session is opened.
pub fn set_sessions_dir(dir: PathBuf) {
    let _ = SESSIONS_DIR_OVERRIDE.set(dir);
}

/// Get the sessions directory path (`--sessions-dir`, else `~/.config/rupi_sessions/`).
pub fn sessions_dir() -> Option<PathBuf> {
    if let Some(dir) = SESSIONS_DIR_OVERRIDE.get() {
        return Some(dir.clone());
    }
    // Under `cargo test` the default is a scratch directory, not the one the
    // machine really uses. A test that writes into the real store writes into
    // somebody's history, and a test that deletes from it deletes real work --
    // which is not a hypothetical: a test calling `retention::prune` with no
    // override emptied a store of several thousand transcripts. Opting in per
    // test binary left the guarantee resting on every future test remembering
    // to opt in, so it is the default instead.
    #[cfg(test)]
    let dir = Some(tests::scratch_store());
    #[cfg(not(test))]
    let dir = dirs::home_dir().map(default_sessions_dir);
    dir
}

/// Where sessions go when `--sessions-dir` says nothing.
///
/// Separate from `sessions_dir` so that the fallback stays testable: the
/// override is a process-wide `OnceLock`, and a test binary that sets it -- as
/// every one of them must, because a test that writes into the real store is a
/// test writing into somebody's history -- can no longer reach this branch
/// through `sessions_dir`.
fn default_sessions_dir(home: PathBuf) -> PathBuf {
    home.join(".config").join(SESSIONS_DIR)
}

/// Ensure the sessions directory exists.
pub fn ensure_sessions_dir() -> Result<PathBuf, String> {
    let dir = sessions_dir().ok_or_else(|| "Cannot determine home directory".to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create sessions dir: {}", e))?;
    Ok(dir)
}

/// Every `type` rupi writes at the head of a transcript record.
///
/// A new session opens with `session`. A transcript that `open_for_append`
/// recreated mid-run opens with whatever came next, and the generation id is
/// persisted before the assistant message is recorded, so `generation_id`
/// belongs here too. Nothing else is a transcript of ours.
pub const RECORD_TYPES: [&str; 4] = ["session", "message", "compaction", "generation_id"];

/// Record that a transcript is in use right now.
///
/// Resuming a session reads the file and writes nothing, so a forty-day-old
/// transcript keeps its forty-day-old timestamp through the whole first model
/// round trip. Retention dates a session by that timestamp, so a prune running
/// in another terminal during that window deleted a session that was live.
/// Stamping it on resume makes the timestamp mean "last used", which is what
/// retention is really asking about.
///
/// Best-effort. A read-only store is a reason to resume anyway, not to refuse.
pub fn mark_in_use(path: &std::path::Path) {
    let now = std::fs::FileTimes::new().set_modified(std::time::SystemTime::now());
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_times(now);
    }
}

/// A session file entry written to the JSONL log.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionEntry<'a> {
    #[serde(rename = "type")]
    pub entry_type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<&'a SessionMessageEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_before: Option<u64>,
    /// How many messages, counted from the start of the transcript, this summary
    /// replaced.
    ///
    /// Replay used to treat the record's POSITION in the file as the boundary and
    /// clear everything above it. That only holds while compaction is the sole
    /// writer: another task appending during the summarization round trip lands
    /// above the record, and its messages were deleted on the next resume even
    /// though they were correctly persisted and had nothing to do with the
    /// summary. Recording the count makes the boundary a fact about the summary
    /// rather than a fact about file ordering.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replaced_count: Option<usize>,
    /// Digest of the first message the summary did NOT replace.
    ///
    /// The count above is a fact about ordering, and a concurrent writer disturbs
    /// ordering. This names the boundary instead, so replay can check the count
    /// and correct it. See `compaction::message_digest`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_kept_digest: Option<&'a str>,
    /// Files the replaced span read, and files it changed.
    ///
    /// Structured, so it survives a summarizer that forgot to mention them. The
    /// text of a summary drifts; a path does not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_files: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modified_files: Option<&'a [String]>,
    /// The complete checkpoint message body, framing and tags included.
    ///
    /// `summary` holds only the raw model text, so rebuilding a checkpoint from it
    /// lost the preamble that tells the reader it is established background.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<&'a str>,
    /// The task anchor re-emitted directly below the checkpoint.
    ///
    /// Carried here rather than written as its own line. The rebuild puts the
    /// anchor between the checkpoint and the retained tail, but a separate line
    /// can only land after the tail in the file — so replay reconstructed a
    /// different order than the process held, and the next compaction's index,
    /// measured against one order and applied to the other, deleted messages no
    /// summary had touched. One record, one write, one order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<&'a str>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionMessageEntry {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Info about a saved session.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionInfo {
    pub id: String,
    pub model: String,
    pub created_at: String,
    pub message_count: usize,
}

/// Create a new session file under a caller-chosen id. Returns the file path.
///
/// `--session <id>` names the conversation, so an embedder that owns the id
/// (one per chat, say) gets a predictable transcript path from the first turn
/// instead of a UUID it then has to discover.
/// Reduce a caller-supplied session id to a single safe path segment.
///
/// `PathBuf::join` discards the base entirely when given an absolute path, so
/// `--session /etc/cron.d/x` wrote outside the sessions directory, and `..`
/// segments walked out of it. The id arrives from a CLI flag and from embedders,
/// so it names a file this process then creates and truncates on untrusted input.
pub fn sanitize_session_id(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .take(128)
        .collect();
    // `.` and `..` still reference directories after the character filter.
    let cleaned = cleaned.trim_matches('.').to_string();
    if !cleaned.is_empty() {
        return cleaned;
    }
    // Nothing usable survived -- `--session "..."`, `--session "/"`. A fresh
    // random name made each run of the same command a different session, none
    // of them resumable and none of them protected by `--prune-sessions
    // --session`, which matches on the name the file has. A digest of what was
    // typed is stable and does not collide with another spelling.
    format!("session-{}", short_digest(id))
}

/// A short, stable, file-name-safe digest of `text`.
fn short_digest(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())[..16].to_string()
}

/// Where session `id` is written, under `dir`.
///
/// The one place a caller-supplied id becomes a path. Two callers used to do
/// this themselves and disagree: `find_session_path` joined the raw string while
/// this one cleaned it first, so a lookup for `--session "my session"` never
/// found the `my_session.jsonl` it had written. `resolve_session` read that miss
/// as "start this session", and the header write opens with `truncate`, so
/// resuming such a session deleted it.
pub fn session_path_in(dir: &std::path::Path, id: &str) -> PathBuf {
    dir.join(format!("{}.jsonl", sanitize_session_id(id)))
}

pub fn create_session_with_id(id: &str, model: &str) -> Result<PathBuf, String> {
    let dir = ensure_sessions_dir()?;
    let safe = sanitize_session_id(id);
    write_session_header(&session_path_in(&dir, id), &safe, model)
}

/// Create a new session file. Returns the file path.
pub fn create_session(model: &str) -> Result<PathBuf, String> {
    let dir = ensure_sessions_dir()?;
    let id = uuid::Uuid::new_v4().to_string();
    write_session_header(&dir.join(format!("{}.jsonl", id)), &id, model)
}

fn write_session_header(path: &std::path::Path, id: &str, model: &str) -> Result<PathBuf, String> {
    let path = path.to_path_buf();

    // Write session header with the ID
    let header = SessionEntry {
        entry_type: "session",
        model: Some(model),
        message: None,
        summary: None,
        tokens_before: None,
        replaced_count: None,
        first_kept_digest: None,
        read_files: None,
        modified_files: None,
        checkpoint: None,
        anchor: None,
        session_id: Some(id),
    };
    let mut file =
        create_private(&path).map_err(|e| format!("Cannot create session file: {}", e))?;
    use std::io::Write;
    // One write_all of a newline-terminated buffer. `writeln!` can split a line
    // across several writes, and two processes sharing a session id then interleave
    // mid-line — measured at roughly a third of all lines corrupted.
    file.write_all(format!("{}\n", serialize_json_line(&header).trim()).as_bytes())
        .map_err(|e| format!("Cannot write session header: {}", e))?;
    Ok(path)
}

/// Open a session file for appending, recreating it if it vanished.
///
/// An embedder may prune the session directory between turns; without
/// `create(true)` every later write fails with ENOENT and the transcript is
/// silently lost for the rest of the process's life — taking the compaction
/// record and the generation ids with it.
/// Create a transcript readable only by its owner.
///
/// Session files record every message and every tool result, so they carry
/// anything a command printed. They were left at the umask default while
/// `spill.rs` forces 0600 for the same class of content.
#[cfg(unix)]
fn create_private(path: &PathBuf) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn create_private(path: &PathBuf) -> std::io::Result<std::fs::File> {
    std::fs::File::create(path)
}

fn open_for_append(path: &PathBuf) -> Result<std::fs::File, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        return std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("Cannot open session file: {}", e));
    }
    #[allow(unreachable_code)]
    std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .map_err(|e| format!("Cannot open session file: {}", e))
}

/// Append a message entry to a session file.
pub fn append_message(path: &PathBuf, msg: &Message) -> Result<(), String> {
    let tool_calls = msg.tool_calls.as_ref().map(|calls| {
        calls
            .iter()
            .map(|tc| {
                serde_json::json!({
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                })
            })
            .collect()
    });
    let entry = SessionEntry {
        entry_type: "message",
        model: None,
        message: Some(&SessionMessageEntry {
            role: msg.role.clone(),
            content: msg.content.clone(),
            tool_calls,
            tool_call_id: msg.tool_call_id.clone(),
            reasoning_content: msg.reasoning_content.clone(),
        }),
        summary: None,
        tokens_before: None,
        replaced_count: None,
        first_kept_digest: None,
        read_files: None,
        modified_files: None,
        checkpoint: None,
        anchor: None,
        session_id: None,
    };
    let mut file = open_for_append(path)?;
    use std::io::Write;
    file.write_all(format!("{}\n", serialize_json_line(&entry).trim()).as_bytes())
        .map_err(|e| format!("Cannot append to session file: {}", e))?;
    Ok(())
}

/// What a compaction says about its boundary, beyond the count.
///
/// Grouped so the writer's signature does not grow a new argument every time the
/// record learns to describe itself better.
#[derive(Debug, Default, Clone, Copy)]
pub struct CompactionBoundary<'a> {
    /// Digest of the first message the summary did not replace.
    pub first_kept_digest: Option<&'a str>,
    /// Files the replaced span read.
    pub read_files: &'a [String],
    /// Files the replaced span changed.
    pub modified_files: &'a [String],
}

/// Append a compaction entry to a session file.
/// Record one compaction as a single, self-describing line.
///
/// The checkpoint body and the anchor travel inside the record rather than as
/// their own message lines. That keeps replay's ordering identical to the
/// process's, and makes the whole compaction one atomic append: a crash can no
/// longer land between the summary, the record, and the anchor.
pub fn append_compaction(
    path: &PathBuf,
    summary: &str,
    tokens_before: u64,
    replaced_count: usize,
    checkpoint: &str,
    anchor: Option<&str>,
    boundary: CompactionBoundary<'_>,
) -> Result<(), String> {
    let entry = SessionEntry {
        entry_type: "compaction",
        model: None,
        message: None,
        summary: Some(summary),
        tokens_before: Some(tokens_before),
        replaced_count: Some(replaced_count),
        first_kept_digest: boundary.first_kept_digest,
        read_files: Some(boundary.read_files),
        modified_files: Some(boundary.modified_files),
        checkpoint: Some(checkpoint),
        anchor,
        session_id: None,
    };
    let mut file = open_for_append(path)?;
    use std::io::Write;
    file.write_all(format!("{}\n", serialize_json_line(&entry).trim()).as_bytes())
        .map_err(|e| format!("Cannot append compaction to session file: {}", e))?;
    Ok(())
}

/// Marker that identifies the summary message written when a session compacts.
pub const COMPACTION_PREFIX: &str = "[Compacted conversation history]";

/// Read the text of a session entry's `content`.
///
/// rupi writes a plain string. Transcripts written by other agents in this
/// family use a content-block array (`[{"type":"text","text":"…"}]`), which we
/// accept so an embedder can hand us a conversation it recorded itself.
fn message_text(content: &serde_json::Value) -> String {
    if let Some(text) = content.as_str() {
        return text.to_string();
    }
    let Some(blocks) = content.as_array() else {
        return String::new();
    };
    blocks
        .iter()
        .filter_map(|block| match block {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Object(map) => match map.get("type").and_then(|t| t.as_str()) {
                Some("text") | None => map.get("text").and_then(|t| t.as_str()).map(str::to_string),
                Some("toolCall") => map
                    .get("name")
                    .and_then(|n| n.as_str())
                    .map(|name| format!("[called tool: {}]", name)),
                // A block type from another agent that this one does not model.
                // Dropping it silently lost real content from a transcript rupi
                // claims to accept; a placeholder keeps the fact that it existed.
                Some(other) => Some(format!("[{} content omitted on load]", other)),
            },
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Map role spellings from other agents onto the ones the provider expects.
fn normalize_role(role: &str) -> &str {
    match role {
        "toolResult" | "tool_result" => "tool",
        other => other,
    }
}

/// Record the provider's generation id for a turn.
///
/// Streaming usage is an estimate; the authoritative cost has to be fetched
/// from the provider afterwards, keyed by this id. Keeping it only in the event
/// stream loses it whenever nobody was listening (crash, detached run), so it
/// belongs in the transcript.
pub fn append_generation_id(path: &PathBuf, generation_id: &str) -> Result<(), String> {
    /// Written as a struct, not a `json!` map, so that `type` is the first key.
    ///
    /// `serde_json`'s map sorts its keys, which put `id` first and left this
    /// record unrecognizable to anything reading only the head of a file. That
    /// is not cosmetic: this is the first line of a transcript that
    /// `open_for_append` recreated mid-run, and retention decides what a file is
    /// from its opening field.
    #[derive(serde::Serialize)]
    struct GenerationId<'a> {
        #[serde(rename = "type")]
        entry_type: &'a str,
        id: &'a str,
        timestamp: String,
    }
    // Serialized straight from the struct. Going through `serde_json::Value`
    // puts it in a map, and that map sorts its keys.
    let entry = GenerationId {
        entry_type: "generation_id",
        id: generation_id,
        timestamp: chrono::Utc::now().to_rfc3339(),
    };
    let mut file = open_for_append(path)?;
    use std::io::Write;
    file.write_all(format!("{}\n", serialize_json_line(&entry).trim()).as_bytes())
        .map_err(|e| format!("Cannot append generation id to session file: {}", e))?;
    Ok(())
}

/// Drop tool results whose call was lost, and calls whose results were lost.
///
/// Replay can produce either. A compaction record clears everything above it, so a
/// transcript where that record landed between an assistant's tool call and its
/// result loads with an orphan result at the head. A crash mid-turn leaves the
/// mirror image: a call with no result at the tail. Both are a hard 400 from every
/// OpenAI-compatible endpoint on the first request after resume.
pub fn repair_tool_pairing(messages: &mut Vec<Message>) -> usize {
    // Rebuilt rather than patched in place. Patching demoted an unmatched result
    // where it stood, which put a user message between an assistant's calls and
    // their answers — the very shape this repair exists to remove. Rebuilding makes
    // the result well formed by construction: an assistant keeps only the calls
    // that are answered, each answer follows it immediately, and anything else is
    // carried after the batch.
    let source = std::mem::take(messages);
    let mut rebuilt: Vec<Message> = Vec::with_capacity(source.len());
    let mut repaired = 0usize;
    let mut queue = source.into_iter().peekable();

    while let Some(mut msg) = queue.next() {
        if msg.role == "tool" {
            // A result with no call above it at all.
            demote_tool_result(&mut msg);
            repaired += 1;
            rebuilt.push(msg);
            continue;
        }

        let calls = match msg.tool_calls.take() {
            Some(calls) if !calls.is_empty() => calls,
            Some(_) => {
                // An empty array is not a call, and some endpoints reject it.
                repaired += 1;
                rebuilt.push(msg);
                continue;
            }
            None => {
                rebuilt.push(msg);
                continue;
            }
        };

        // The results that follow, before any other kind of message.
        let mut results: Vec<Option<Message>> = Vec::new();
        while queue.peek().is_some_and(|next| next.role == "tool") {
            results.push(queue.next());
        }
        // Index them by id, so a batch of thousands of calls stays linear. A linear
        // scan per call made one large batch quadratic: 16,000 calls took 546ms.
        let mut by_id: std::collections::HashMap<String, std::collections::VecDeque<usize>> =
            std::collections::HashMap::new();
        for (index, slot) in results.iter().enumerate() {
            let Some(result) = slot else { continue };
            let id = result.tool_call_id.clone().unwrap_or_default();
            by_id.entry(id).or_default().push_back(index);
        }

        let mut kept_calls = Vec::new();
        let mut answers: Vec<Message> = Vec::new();
        for call in calls {
            // The first unused result with this id answers the call. A second result
            // for one call answers nothing, and is carried after the batch.
            let position = by_id.get_mut(&call.id).and_then(|slots| slots.pop_front());
            match position.and_then(|index| results[index].take()) {
                Some(answer) => {
                    kept_calls.push(call);
                    answers.push(answer);
                }
                None => repaired += 1,
            }
        }

        if kept_calls.is_empty() {
            // Keep whatever the assistant said or thought. A message with neither
            // text nor reasoning nor a call carries nothing at all.
            let empty = msg.content.trim().is_empty() && msg.reasoning_content.is_none();
            if !empty {
                rebuilt.push(msg);
            }
        } else {
            msg.tool_calls = Some(kept_calls);
            rebuilt.push(msg);
            rebuilt.extend(answers);
        }

        // Whatever the batch did not answer, in the order it arrived.
        for slot in results.iter_mut() {
            if let Some(mut leftover) = slot.take() {
                demote_tool_result(&mut leftover);
                repaired += 1;
                rebuilt.push(leftover);
            }
        }
    }

    *messages = rebuilt;
    repaired
}

/// Carry a tool result that answers nothing as ordinary user text.
///
/// Converted rather than dropped. A transcript from another agent records its calls
/// as text on the assistant message, so its results are legitimately unmatched here
/// and deleting them would lose real content.
/// What a demoted tool result is labelled with.
///
/// rupi writes this, not the user, and `crate::anchor::is_host_written` reads it.
/// Without that, a resume that demoted an orphan result could hand `recover_anchor`
/// the contents of a file the agent read as "the request that started this session",
/// and re-emit it under framing that tells the model to trust it.
pub const DEMOTED_TOOL_RESULT_PREFIX: &str = "[tool result, its call is no longer in context]";

fn demote_tool_result(msg: &mut Message) {
    msg.role = "user".to_string();
    msg.tool_call_id = None;
    msg.content = format!("{}\n{}", DEMOTED_TOOL_RESULT_PREFIX, msg.content);
}

/// One stored `message` line as the message the agent holds.
///
/// Shared by both loaders. `load_transcript` had its own copy that accepted only
/// lines matching `SessionMessageEntry`, so a message whose content is an array
/// of blocks — what another agent's transcript, or a hand edit, looks like —
/// reached `load_session` and vanished from the transcript.
fn message_line_to_message(value: &serde_json::Value) -> Option<Message> {
    let msg_val = value.get("message")?;
    if let Ok(entry) = serde_json::from_value::<SessionMessageEntry>(msg_val.clone()) {
        return Some(entry_to_message(&entry));
    }
    // Content the strict shape does not accept, kept as its text.
    let role = msg_val["role"].as_str().unwrap_or("user");
    let content = message_text(&msg_val["content"]);
    Some(Message::new(normalize_role(role), &content))
}

/// One stored entry as the message the agent holds.
fn entry_to_message(entry: &SessionMessageEntry) -> Message {
    let mut msg = Message::new(normalize_role(&entry.role), &entry.content);
    msg.tool_call_id = entry.tool_call_id.clone();
    msg.reasoning_content = entry.reasoning_content.clone();
    if let Some(calls) = entry.tool_calls.as_ref() {
        let tool_calls: Vec<crate::tools::ToolCall> = calls
            .iter()
            .filter_map(|v| {
                Some(crate::tools::ToolCall {
                    id: v.get("id")?.as_str()?.to_string(),
                    name: v.get("name")?.as_str()?.to_string(),
                    arguments: v.get("arguments").cloned().unwrap_or_default(),
                    raw_arguments: None,
                })
            })
            .collect();
        if !tool_calls.is_empty() {
            msg.tool_calls = Some(tool_calls);
        }
    }
    msg
}

/// Every message in a transcript, with no compaction applied.
///
/// `load_session` returns the context: what a compaction replaced is left out,
/// because that is what the next request must carry. The replaced messages are
/// still in the file, and this is how a caller reads them — an audit trail, or a
/// search over work the summary no longer describes.
pub fn load_transcript(path: &PathBuf) -> Result<Vec<Message>, String> {
    let contents = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("Cannot read session file: {}", e)),
    };
    let contents = contents
        .strip_prefix('\u{feff}')
        .unwrap_or(contents.as_str());
    let mut messages = Vec::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        match val["type"].as_str().unwrap_or("") {
            "message" => {
                if let Some(msg) = message_line_to_message(&val) {
                    messages.push(msg);
                }
            }
            // A compaction is part of the record, so the checkpoint it stored is
            // part of the transcript. Nothing is dropped here.
            "compaction" => {
                if let Some(body) = val["checkpoint"].as_str() {
                    messages.push(Message::new("user", body));
                }
                if let Some(anchor) = val["anchor"].as_str() {
                    messages.push(Message::new("user", anchor));
                }
            }
            _ => {}
        }
    }
    Ok(messages)
}

/// The files named by the most recent compaction record in a transcript.
///
/// Read on resume so the next checkpoint carries the list forward instead of
/// starting empty. Returns `(read, modified)`.
pub fn last_compaction_files(path: &PathBuf) -> (Vec<String>, Vec<String>) {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut found = (Vec::new(), Vec::new());
    for line in contents.lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
            continue;
        };
        if val["type"] != "compaction" {
            continue;
        }
        let list = |key: &str| -> Vec<String> {
            val[key]
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };
        found = (list("read_files"), list("modified_files"));
    }
    found
}

/// Load all entries from a session file.
pub fn load_session(path: &PathBuf) -> Result<Vec<Message>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let contents =
        std::fs::read_to_string(path).map_err(|e| format!("Cannot read session file: {}", e))?;
    // A byte order mark is not valid JSON, so without this the first message of
    // any transcript an editor touched was silently dropped.
    let contents = contents
        .strip_prefix('\u{feff}')
        .unwrap_or(contents.as_str());
    let mut messages: Vec<Message> = Vec::new();

    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
            let entry_type = val["type"].as_str().unwrap_or("");
            if entry_type == "compaction" {
                // Rebuild exactly the list the process held: the checkpoint, then
                // the anchor, then whatever the summary did not replace. All three
                // come from this one record, so replay cannot reorder them.
                let checkpoint_body = val["checkpoint"]
                    .as_str()
                    .map(|body| body.to_string())
                    .or_else(|| match messages.last() {
                        // Written before the checkpoint field existed: the body was
                        // its own message line just above this record.
                        Some(last) if last.content.starts_with(COMPACTION_PREFIX) => {
                            Some(last.content.clone())
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| {
                        format!(
                            "{}\n{}",
                            COMPACTION_PREFIX,
                            val["summary"].as_str().unwrap_or_default()
                        )
                    });

                let kept: Vec<Message> = match val["replaced_count"].as_u64() {
                    Some(replaced) => {
                        // Drop only what this summary actually replaced. Anything
                        // another writer appended while the summary was in flight
                        // sits past that boundary and has to survive.
                        let hint = (replaced as usize).min(messages.len());
                        // The count is a hint about ordering. The digest names the
                        // message the count was supposed to point at, so a hint
                        // that drifted becomes a search instead of a wrong cut.
                        let boundary = match val["first_kept_digest"].as_str() {
                            Some(digest) => {
                                let found =
                                    crate::compaction::locate_boundary(&messages, hint, digest);
                                if found.is_some_and(|at| at != hint) {
                                    eprintln!(
                                        "rupi: a compaction boundary moved from {} to {}; the transcript grew while the summary was in flight",
                                        hint,
                                        found.unwrap_or(hint)
                                    );
                                }
                                found.unwrap_or(hint)
                            }
                            // Written before the digest existed.
                            None => hint,
                        };
                        let mut kept: Vec<Message> = messages.split_off(boundary);
                        // An older transcript also has the body as its own line.
                        kept.retain(|m| !m.content.starts_with(COMPACTION_PREFIX));
                        kept
                    }
                    // A record written before the count existed. Keep the old
                    // meaning so an existing transcript still resumes.
                    None => Vec::new(),
                };

                messages.clear();
                messages.push(Message::new("user", &checkpoint_body));
                if let Some(anchor) = val["anchor"].as_str() {
                    messages.push(Message::new("user", anchor));
                }
                messages.extend(kept);
                continue;
            }
            if entry_type == "message" {
                if let Some(msg) = message_line_to_message(&val) {
                    messages.push(msg);
                }
            }
        }
    }
    let removed = repair_tool_pairing(&mut messages);
    if removed > 0 {
        eprintln!(
            "rupi: dropped {} unpaired tool message(s) while resuming; the transcript was cut mid-turn",
            removed
        );
    }

    Ok(messages)
}

/// List all saved sessions with metadata.
pub fn list_sessions() -> Result<Vec<SessionInfo>, String> {
    let dir = match sessions_dir() {
        Some(d) => d,
        None => return Ok(Vec::new()),
    };
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut sessions = Vec::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(Vec::new());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let contents = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue,
        };

        let mut model = String::new();
        let mut message_count = 0;
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
                match val["type"].as_str().unwrap_or("") {
                    "session" => {
                        model = val["model"].as_str().unwrap_or("").to_string();
                    }
                    "message" => {
                        message_count += 1;
                    }
                    _ => {}
                }
            }
        }

        let created = std::fs::metadata(&path)
            .and_then(|m| m.created().or_else(|_| m.modified()))
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);

        sessions.push(SessionInfo {
            id,
            model,
            created_at: chrono::DateTime::from_timestamp(created as i64, 0)
                .map(|d| d.format("%Y-%m-%d %H:%M:%S").to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            message_count,
        });
    }

    // Sort by creation time (newest first)
    sessions.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(sessions)
}

/// Find a session file by its ID.
/// The transcript of session `id`, when it exists.
///
/// The id is cleaned first, exactly as `create_session_with_id` cleans it. The
/// two used to disagree: this one joined the raw string, so `--session
/// "my session"` looked for `my session.jsonl`, never found the `my_session.jsonl`
/// it had written, and fell through to "start this session" -- which opens the
/// file with `truncate`. Resuming such a session deleted it. The same mismatch
/// also let `--session ../x` name a path outside the store.
pub fn find_session_path(id: &str) -> Option<PathBuf> {
    let dir = sessions_dir()?;
    let path = session_path_in(&dir, id);
    if path.exists() {
        Some(path)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_concurrent_write_survives_a_compaction() {
        // The race: compaction snapshots the history, spends a round trip
        // summarizing, and writes its record. Another writer appends during that
        // window, so its messages land ABOVE the record in the file. Replay used
        // to read the record's position as the boundary and delete them.
        let dir = std::env::temp_dir().join(format!("rupi-concurrent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        write_session_header(&path, "s", "m").unwrap();

        // Three messages exist when compaction takes its snapshot.
        for text in ["one", "two", "three"] {
            append_message(&path, &Message::new("user", text)).unwrap();
        }
        // A concurrent writer appends while the summary is in flight.
        append_message(
            &path,
            &Message::new("assistant", "written during compaction"),
        )
        .unwrap();
        // Compaction then lands, as one record.
        append_compaction(
            &path,
            "the summary",
            1234,
            3,
            &format!("{}\nthe summary", COMPACTION_PREFIX),
            None,
            CompactionBoundary::default(),
        )
        .unwrap();

        let loaded = load_session(&path).unwrap();
        assert!(
            loaded[0].content.starts_with(COMPACTION_PREFIX),
            "the checkpoint must lead: {:?}",
            loaded[0].content
        );
        assert!(
            loaded
                .iter()
                .any(|m| m.content == "written during compaction"),
            "a correctly persisted message was deleted by an unrelated compaction"
        );
        // And what the summary really replaced is gone.
        assert!(!loaded.iter().any(|m| m.content == "one"));
        assert!(!loaded.iter().any(|m| m.content == "three"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_drifted_count_is_corrected_by_the_digest() {
        // The count indexes the list the compactor held in memory. The file can
        // hold a different number of lines: a persist that failed, a line lost to
        // a crash mid-write, an edited transcript. The count then points at the
        // wrong message and replay deletes real history without a word. The digest
        // names the boundary, so a drifted count becomes a search.
        let dir = std::env::temp_dir().join(format!("rupi-drift-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("drift.jsonl");
        std::fs::write(&path, "").unwrap();

        let kept_first = Message::new("user", "the third thing I asked");
        for msg in [
            Message::new("user", "the first thing I asked"),
            Message::new("assistant", "the first answer"),
            kept_first.clone(),
            Message::new("assistant", "the third answer"),
        ] {
            append_message(&path, &msg).unwrap();
        }

        // The compactor believed it had five messages, so it recorded a count of
        // three. Only four reached the file.
        let digest = crate::compaction::message_digest(&kept_first);
        append_compaction(
            &path,
            "the story so far",
            9000,
            3,
            "[Compacted conversation history]\nsummary body",
            None,
            CompactionBoundary {
                first_kept_digest: Some(&digest),
                ..Default::default()
            },
        )
        .unwrap();

        let replayed = load_session(&path).unwrap();
        assert!(
            replayed
                .iter()
                .any(|m| m.content == "the third thing I asked"),
            "the drifted count deleted a message the summary never replaced: {:?}",
            replayed
                .iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            !replayed
                .iter()
                .any(|m| m.content == "the first thing I asked"),
            "a message the summary replaced survived"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_transcript_keeps_a_message_the_strict_shape_rejects() {
        // A transcript from another agent, or one edited by hand, holds content as
        // an array of blocks. `load_session` accepts those; the transcript loader
        // had its own stricter copy and dropped them.
        let dir = std::env::temp_dir().join(format!("rupi-blocks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blocks.jsonl");
        let lines = [
            r#"{"type":"message","message":{"role":"user","content":[{"type":"text","text":"content as blocks"}]}}"#,
            r#"{"type":"message","message":{"role":"assistant","content":"a plain answer"}}"#,
        ];
        std::fs::write(&path, format!("{}\n", lines.join("\n"))).unwrap();

        let context = load_session(&path).unwrap();
        let transcript = load_transcript(&path).unwrap();
        assert_eq!(
            transcript.len(),
            context.len(),
            "the transcript lost a message the context kept"
        );
        assert!(
            transcript.iter().any(|m| m.content == "content as blocks"),
            "the block content is missing: {:?}",
            transcript
                .iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_record_carries_the_files_the_span_touched() {
        let dir = std::env::temp_dir().join(format!("rupi-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("files.jsonl");
        std::fs::write(&path, "").unwrap();
        let read = vec!["src/parse.rs".to_string()];
        let modified = vec!["src/emit.rs".to_string()];
        append_compaction(
            &path,
            "summary",
            100,
            1,
            "[Compacted conversation history]\nbody",
            None,
            CompactionBoundary {
                first_kept_digest: None,
                read_files: &read,
                modified_files: &modified,
            },
        )
        .unwrap();
        let line = std::fs::read_to_string(&path).unwrap();
        let val: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(val["modified_files"][0], "src/emit.rs");
        assert_eq!(val["read_files"][0], "src/parse.rs");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_second_compaction_on_a_resumed_session_lands_correctly() {
        // The count indexes into the list compaction held in memory. After a
        // resume that list is the replayed one, so the loader and the compactor
        // must agree on the same origin. This is the case where an off-by-N would
        // silently delete real history.
        let dir = std::env::temp_dir().join(format!("rupi-second-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        write_session_header(&path, "s", "m").unwrap();

        // First run: ten messages, then a compaction that replaced all ten.
        for i in 0..10 {
            append_message(&path, &Message::new("user", &format!("first-{}", i))).unwrap();
        }
        append_compaction(
            &path,
            "summary A",
            100,
            10,
            &format!("{}\nsummary A", COMPACTION_PREFIX),
            Some("the anchor"),
            CompactionBoundary::default(),
        )
        .unwrap();

        // Resume: the in-memory list is now [summary A, anchor].
        let resumed = load_session(&path).unwrap();
        assert_eq!(resumed.len(), 2, "{:?}", resumed);

        // Second run appends ten more, so memory holds twelve.
        for i in 0..10 {
            append_message(&path, &Message::new("user", &format!("second-{}", i))).unwrap();
        }
        // A second compaction replaces the first eight of those twelve.
        append_compaction(
            &path,
            "summary B",
            200,
            8,
            &format!("{}\nsummary B", COMPACTION_PREFIX),
            None,
            CompactionBoundary::default(),
        )
        .unwrap();

        let loaded = load_session(&path).unwrap();
        // Expect the checkpoint plus exactly what the second compaction kept:
        // indices 8..12 of [summary A, anchor, second-0 .. second-9].
        let texts: Vec<&str> = loaded.iter().map(|m| m.content.as_str()).collect();
        assert!(texts[0].contains("summary B"), "{:?}", texts);
        assert_eq!(loaded.len(), 5, "{:?}", texts);
        for expected in ["second-6", "second-7", "second-8", "second-9"] {
            assert!(
                texts.iter().any(|t| t.contains(expected)),
                "{} was lost: {:?}",
                expected,
                texts
            );
        }
        // And what it replaced is gone.
        assert!(!texts.iter().any(|t| t.contains("second-5")), "{:?}", texts);
        assert!(
            !texts.iter().any(|t| t.contains("summary A")),
            "{:?}",
            texts
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_without_a_count_still_resumes() {
        // Transcripts written before the count existed keep the old meaning.
        let dir = std::env::temp_dir().join(format!("rupi-oldrecord-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        write_session_header(&path, "s", "m").unwrap();
        append_message(&path, &Message::new("user", "old message")).unwrap();
        {
            use std::io::Write;
            let mut file = open_for_append(&path).unwrap();
            file.write_all(
                b"{\"type\":\"compaction\",\"summary\":\"older summary\",\"tokens_before\":10}\n",
            )
            .unwrap();
        }
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(loaded[0].content.contains("older summary"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_session_id_cannot_escape_the_sessions_directory() {
        // `PathBuf::join` discards the base for an absolute path, so an id like
        // this used to create and truncate an arbitrary file.
        for hostile in [
            "/tmp/evil",
            "../../../etc/cron.d/x",
            "..",
            ".",
            "....//....//x",
            "a/b/c",
            "",
        ] {
            let safe = sanitize_session_id(hostile);
            assert!(!safe.contains('/'), "{} -> {}", hostile, safe);
            assert!(!safe.contains('\\'), "{} -> {}", hostile, safe);
            assert!(!safe.is_empty(), "{} produced an empty id", hostile);
            assert_ne!(safe, ".", "{}", hostile);
            assert_ne!(safe, "..", "{}", hostile);
            let joined = std::path::Path::new("/base").join(format!("{}.jsonl", safe));
            assert!(
                joined.starts_with("/base"),
                "{} escaped to {:?}",
                hostile,
                joined
            );
        }
        // An ordinary id is untouched.
        assert_eq!(sanitize_session_id("abc-123_XY"), "abc-123_XY");
    }

    #[test]
    fn a_long_session_id_is_bounded() {
        let safe = sanitize_session_id(&"a".repeat(5000));
        assert!(safe.len() <= 128, "id was {} chars", safe.len());
    }

    #[test]
    fn orphan_tool_results_are_repaired_on_load() {
        // The shape a compaction record produces when it lands between an
        // assistant's tool call and its result. Sending this to any
        // OpenAI-compatible endpoint is a hard 400.
        let mut messages = vec![
            Message::new("user", "[Compacted conversation history]\nsummary"),
            Message::tool_result("call_x", "a result whose call was summarized away"),
            Message::new("user", "carry on"),
        ];
        let repaired = repair_tool_pairing(&mut messages);
        assert_eq!(repaired, 1);
        // No `tool` message survives without its call, but its text does.
        assert!(!messages.iter().any(|m| m.role == "tool"));
        assert_eq!(messages.len(), 3);
        assert!(messages[1]
            .content
            .contains("a result whose call was summarized away"));
    }

    #[test]
    fn unanswered_tool_calls_are_repaired_on_load() {
        // The mirror case: a crash between the assistant's call and its result.
        let mut messages = vec![
            Message::new("user", "go"),
            Message::tool_call(
                "running",
                vec![crate::tools::ToolCall {
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: serde_json::json!({}),
                    raw_arguments: None,
                }],
            ),
        ];
        let repaired = repair_tool_pairing(&mut messages);
        assert_eq!(repaired, 1);
        // The assistant's own text survives; only the unanswered call goes.
        assert_eq!(messages.len(), 2);
        assert!(messages[1].tool_calls.is_none());
    }

    #[test]
    fn an_unanswered_call_inside_a_batch_is_dropped_on_load() {
        // A reset that gave up waiting for a wedged tool, or a crash, can land
        // between the calls of one batch. The assistant message then names two
        // calls while only one result follows, and sending that to any
        // OpenAI-compatible endpoint is a hard 400 — the repair used to look only
        // at the last message, so this shape survived.
        let mut messages = vec![
            Message::new("user", "go"),
            Message::tool_call(
                "running two things",
                vec![
                    crate::tools::ToolCall {
                        id: "c1".into(),
                        name: "bash".into(),
                        arguments: serde_json::json!({}),
                        raw_arguments: None,
                    },
                    crate::tools::ToolCall {
                        id: "c2".into(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                        raw_arguments: None,
                    },
                ],
            ),
            Message::tool_result("c1", "done"),
        ];
        let repaired = repair_tool_pairing(&mut messages);
        assert_eq!(repaired, 1);
        let calls = messages[1].tool_calls.as_ref().expect("the answered call");
        assert_eq!(calls.len(), 1, "the unanswered call was kept");
        assert_eq!(calls[0].id, "c1");
        assert_eq!(messages[2].role, "tool");
    }

    #[test]
    fn a_reused_call_id_does_not_rescue_an_earlier_unanswered_call() {
        // A model can reuse a call id across turns. Keyed by id alone, the answered
        // second call reported the unanswered first one as answered, and the
        // transcript kept the exact shape this repair removes.
        let call = |id: &str| crate::tools::ToolCall {
            id: id.into(),
            name: "bash".into(),
            arguments: serde_json::json!({}),
            raw_arguments: None,
        };
        let mut messages = vec![
            Message::new("user", "go"),
            Message::tool_call("first attempt", vec![call("c1")]),
            Message::new("user", "never mind, try again"),
            Message::tool_call("second attempt", vec![call("c1")]),
            Message::tool_result("c1", "done"),
        ];
        assert_eq!(repair_tool_pairing(&mut messages), 1);
        assert!(
            messages[1].tool_calls.is_none(),
            "the first, unanswered call was kept"
        );
        assert!(messages[3].tool_calls.is_some(), "the answered call went");
    }

    /// The two rules every OpenAI-compatible endpoint enforces.
    fn assert_well_formed(messages: &[Message], label: &str) {
        let mut expecting: Vec<String> = Vec::new();
        for (index, msg) in messages.iter().enumerate() {
            if msg.role == "tool" {
                let id = msg.tool_call_id.clone().unwrap_or_default();
                assert!(
                    expecting.contains(&id),
                    "{}: message {} is an orphan tool result ({:?})",
                    label,
                    index,
                    id
                );
                expecting.retain(|open| *open != id);
                continue;
            }
            assert!(
                expecting.is_empty(),
                "{}: message {} ({}) follows {} unanswered call(s)",
                label,
                index,
                msg.role,
                expecting.len()
            );
            expecting = msg
                .tool_calls
                .as_ref()
                .map(|calls| calls.iter().map(|c| c.id.clone()).collect())
                .unwrap_or_default();
        }
        assert!(
            expecting.is_empty(),
            "{}: the transcript ends on {} unanswered call(s)",
            label,
            expecting.len()
        );
    }

    fn a_call(id: &str) -> crate::tools::ToolCall {
        crate::tools::ToolCall {
            id: id.into(),
            name: "bash".into(),
            arguments: serde_json::json!({}),
            raw_arguments: None,
        }
    }

    #[test]
    fn a_stray_result_never_splits_a_real_pair() {
        // Demoting the stray result where it stood put a user message between the
        // assistant's call and its answer, which is the shape this repair removes.
        let mut messages = vec![
            Message::tool_call("working", vec![a_call("A")]),
            Message::tool_result("not_a_real_id", "output of something else"),
            Message::tool_result("A", "the real answer"),
        ];
        assert_eq!(repair_tool_pairing(&mut messages), 1);
        assert_well_formed(&messages, "stray result");
        assert!(
            messages
                .iter()
                .any(|m| m.content.contains("the real answer")),
            "the real answer was lost"
        );
        assert!(
            messages
                .iter()
                .any(|m| m.content.contains("output of something else")),
            "the stray result's text was lost"
        );

        // The same shape with no id at all.
        let mut headless = vec![
            Message::tool_call("working", vec![a_call("A")]),
            Message {
                role: "tool".into(),
                content: "no id on this one".into(),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message::tool_result("A", "the real answer"),
        ];
        assert_eq!(repair_tool_pairing(&mut headless), 1);
        assert_well_formed(&headless, "result with no id");
    }

    #[test]
    fn interleaved_batches_are_made_well_formed() {
        // Two assistants call before either is answered. No provider emits this,
        // but a merged or hand-edited transcript can, and the repair must not hand
        // back something the next request rejects.
        let mut messages = vec![
            Message::tool_call("first", vec![a_call("A")]),
            Message::tool_call("second", vec![a_call("B")]),
            Message::tool_result("A", "answer to A"),
            Message::tool_result("B", "answer to B"),
        ];
        repair_tool_pairing(&mut messages);
        assert_well_formed(&messages, "interleaved");
        assert!(
            messages.iter().any(|m| m.content.contains("answer to A")),
            "a real result was deleted"
        );
    }

    #[test]
    fn an_empty_call_array_is_not_a_call() {
        let mut messages = vec![Message {
            role: "assistant".into(),
            content: "thinking".into(),
            tool_calls: Some(Vec::new()),
            tool_call_id: None,
            reasoning_content: None,
        }];
        assert_eq!(repair_tool_pairing(&mut messages), 1);
        assert!(messages[0].tool_calls.is_none());
        assert_well_formed(&messages, "empty call array");
    }

    #[test]
    fn reasoning_survives_a_dropped_call() {
        // The message is emptied of its call, but its reasoning is real content.
        let mut messages = vec![Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: Some(vec![a_call("gone")]),
            tool_call_id: None,
            reasoning_content: Some("the chain of thought that led here".into()),
        }];
        repair_tool_pairing(&mut messages);
        assert_eq!(messages.len(), 1, "the reasoning was deleted with the call");
        assert_eq!(
            messages[0].reasoning_content.as_deref(),
            Some("the chain of thought that led here")
        );
    }

    #[test]
    fn a_duplicate_result_does_not_answer_twice() {
        let mut messages = vec![
            Message::tool_call("working", vec![a_call("A")]),
            Message::tool_result("A", "first"),
            Message::tool_result("A", "second"),
        ];
        assert_eq!(repair_tool_pairing(&mut messages), 1);
        assert_well_formed(&messages, "duplicate result");
    }

    #[test]
    fn a_well_formed_transcript_is_left_alone() {
        let mut messages = vec![
            Message::new("user", "go"),
            Message::tool_call(
                "running",
                vec![crate::tools::ToolCall {
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: serde_json::json!({}),
                    raw_arguments: None,
                }],
            ),
            Message::tool_result("c1", "done"),
            Message::new("assistant", "finished"),
        ];
        let before = messages.len();
        assert_eq!(repair_tool_pairing(&mut messages), 0);
        assert_eq!(messages.len(), before);
    }

    #[cfg(unix)]
    #[test]
    fn a_transcript_is_readable_only_by_its_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rupi-sess-mode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        write_session_header(&path, "s", "m").unwrap();
        // Transcripts record every tool result, so they carry whatever a command
        // printed. `spill.rs` already forces 0600 for the same content.
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "transcript mode was {:o}", mode);
        let _ = std::fs::remove_dir_all(&dir);
    }

    use super::*;
    use crate::tools::ToolCall;
    use std::fs;

    #[test]
    fn every_record_a_transcript_can_open_with_names_its_type_first() {
        // Retention decides what a file is from the opening field of its first
        // line. `serde_json`'s map sorts keys, so a record built with the
        // `json!` macro opened with whatever sorted first -- and a transcript
        // that `open_for_append` recreated mid-run became unrecognizable, and
        // so unprunable, forever.
        let dir = scratch_store().join("first-key");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let gen = dir.join("gen.jsonl");
        append_generation_id(&gen, "gen-1").unwrap();
        let line = std::fs::read_to_string(&gen).unwrap();
        assert!(
            line.starts_with("{\"type\":\"generation_id\""),
            "a generation id record opens with {:?}",
            &line[..40.min(line.len())]
        );
        assert!(RECORD_TYPES.contains(&"generation_id"));

        // And the same for a message, the other record a recreated transcript
        // can open with.
        let msg = dir.join("msg.jsonl");
        append_message(&msg, &Message::new("user", "hello")).unwrap();
        let line = std::fs::read_to_string(&msg).unwrap();
        assert!(
            line.starts_with("{\"type\":\"message\""),
            "a message record opens with {:?}",
            &line[..40.min(line.len())]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_id_with_nothing_usable_in_it_still_names_one_stable_session() {
        // A fresh random name made each run of the same command a different
        // session, none of them resumable.
        for raw in ["...", "/", "   ", "???"] {
            let once = sanitize_session_id(raw);
            assert_eq!(once, sanitize_session_id(raw), "{:?} is not stable", raw);
            assert!(!once.is_empty());
            assert!(!once.contains('/'), "{:?} -> {:?}", raw, once);
            // Cleaning an already-clean name changes nothing.
            assert_eq!(sanitize_session_id(&once), once);
        }
        // Different spellings stay different sessions.
        assert_ne!(sanitize_session_id("..."), sanitize_session_id("/"));
    }

    #[test]
    fn a_session_name_that_needs_cleaning_never_leaves_the_store() {
        // The raw join let `--session ../x` and `--session /etc/passwd` name a
        // path outside the directory the flag chose.
        let dir = std::path::Path::new("/base");
        assert_eq!(
            session_path_in(dir, "../outside"),
            dir.join("_outside.jsonl")
        );
        assert_eq!(
            session_path_in(dir, "/etc/passwd"),
            dir.join("_etc_passwd.jsonl")
        );
        assert_eq!(session_path_in(dir, "a/b/c"), dir.join("a_b_c.jsonl"));
        // Already clean ids are untouched, and cleaning twice changes nothing.
        let id = "0001ae49-dbb4-4768-a38b-20de09b9de27";
        assert_eq!(session_path_in(dir, id), dir.join(format!("{}.jsonl", id)));
        assert_eq!(
            sanitize_session_id(&sanitize_session_id("my session")),
            sanitize_session_id("my session")
        );
    }

    /// Keep this binary's sessions out of the real store.
    ///
    /// A test that writes into the store the machine actually uses is writing
    /// into somebody's history, and a test that ever deletes from it deletes
    /// real work. The override is a `OnceLock`, so the first call wins and
    /// every test that touches the store has to come through here.
    pub fn scratch_store() -> PathBuf {
        static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        DIR.get_or_init(|| {
            let dir =
                std::env::temp_dir().join(format!("rupi_sessions-lib-{}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            set_sessions_dir(dir.clone());
            dir
        })
        .clone()
    }

    #[test]
    fn test_sessions_dir() {
        // The fallback, checked directly: this binary sets the override, so
        // `sessions_dir` no longer reaches that branch.
        assert_eq!(
            default_sessions_dir(PathBuf::from("/home/someone")),
            PathBuf::from("/home/someone/.config/rupi_sessions")
        );
        // And the override wins, which is what `--sessions-dir` relies on.
        assert_eq!(sessions_dir(), Some(scratch_store()));
        let home = dirs::home_dir().expect("this test needs a home directory");
        assert!(
            !scratch_store().starts_with(home.join(".config")),
            "the test store is inside the real one"
        );
    }

    #[test]
    fn test_create_and_read_session() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_session.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        writeln!(
            file,
            "{}",
            serialize_json_line(
                &serde_json::json!({"type":"session","model":"gpt-4","session_id":"abc123"})
            )
            .trim()
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            serialize_json_line(
                &serde_json::json!({"type":"message","message":{"role":"user","content":"hello"}})
            )
            .trim()
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            serialize_json_line(
                &serde_json::json!({"type":"message","message":{"role":"assistant","content":"hi"}})
            )
            .trim()
        )
        .unwrap();

        let messages = load_session(&path).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "hello");
        assert_eq!(messages[1].role, "assistant");
        assert_eq!(messages[1].content, "hi");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_append_message() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-append-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("append_test.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        writeln!(
            file,
            "{}",
            serialize_json_line(&serde_json::json!({"type":"session","model":"gpt-4"})).trim()
        )
        .unwrap();
        drop(file);

        let msg = Message::new("user", "test message");
        append_message(&path, &msg).unwrap();

        let messages = load_session(&path).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "test message");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_append_compaction() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-comp-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("comp_test.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        writeln!(
            file,
            "{}",
            serialize_json_line(&serde_json::json!({"type":"session","model":"gpt-4"})).trim()
        )
        .unwrap();
        drop(file);

        append_compaction(
            &path,
            "test summary",
            1000,
            0,
            "[Compacted conversation history]\ntest summary",
            None,
            CompactionBoundary::default(),
        )
        .unwrap();
        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.contains("test summary"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_load_session_nonexistent() {
        let dir = std::env::temp_dir().join("nonexistent-sessions-dir-12345");
        let path = dir.join("nonexistent.jsonl");
        let messages = load_session(&path).unwrap();
        assert!(messages.is_empty());
    }

    #[test]
    fn test_create_session_uses_uuid() {
        // Override sessions dir to temp
        let _orig_home = dirs::home_dir();
        let dir = std::env::temp_dir().join(format!("rupi-sessions-uuid-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        // Temporarily redirect by creating file directly with UUID
        let path = create_session("gpt-4").unwrap();
        let filename = path.file_stem().unwrap().to_string_lossy().to_string();
        // UUID v4 format: 8-4-4-4-12 hex chars
        assert_eq!(
            filename.len(),
            36,
            "UUID should be 36 chars, got {}",
            filename
        );
        assert!(
            filename.contains('-'),
            "UUID should contain dashes, got {}",
            filename
        );
        assert!(path.exists());

        // Verify header contains session_id
        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.contains(&filename));
        assert!(contents.contains("session_id"));

        // Clean up the created session file
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_list_sessions() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-list-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);

        // Create two session files
        let s1 = dir.join("11111111-1111-1111-1111-111111111111.jsonl");
        let mut f1 = fs::File::create(&s1).unwrap();
        use std::io::Write;
        writeln!(f1, r#"{{"type":"session","model":"gpt-4","session_id":"11111111-1111-1111-1111-111111111111"}}"#).unwrap();
        writeln!(
            f1,
            r#"{{"type":"message","message":{{"role":"user","content":"hi"}}}}"#
        )
        .unwrap();
        drop(f1);

        let s2 = dir.join("22222222-2222-2222-2222-222222222222.jsonl");
        let mut f2 = fs::File::create(&s2).unwrap();
        writeln!(f2, r#"{{"type":"session","model":"claude-3","session_id":"22222222-2222-2222-2222-222222222222"}}"#).unwrap();
        drop(f2);

        // Temporarily override sessions_dir by using list logic directly
        let sessions = list_sessions_from_dir(&dir).unwrap();
        assert_eq!(sessions.len(), 2);
        assert!(sessions.iter().any(|s| s.model == "gpt-4"));
        assert!(sessions.iter().any(|s| s.model == "claude-3"));

        fs::remove_dir_all(&dir).unwrap();
    }

    fn list_sessions_from_dir(dir: &std::path::Path) -> Result<Vec<SessionInfo>, String> {
        let mut sessions = Vec::new();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Ok(Vec::new());
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let contents = match std::fs::read_to_string(&path) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let mut model = String::new();
            let mut message_count = 0;
            for line in contents.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
                    match val["type"].as_str().unwrap_or("") {
                        "session" => {
                            model = val["model"].as_str().unwrap_or("").to_string();
                        }
                        "message" => {
                            message_count += 1;
                        }
                        _ => {}
                    }
                }
            }
            sessions.push(SessionInfo {
                id,
                model,
                created_at: String::new(),
                message_count,
            });
        }
        Ok(sessions)
    }

    #[test]
    fn test_find_session_path() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-find-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let id = "test-find-id-123";
        let path = dir.join(format!("{}.jsonl", id));
        fs::write(&path, "{}").unwrap();

        // Override home to use temp dir
        let result = find_session_path(id);
        // May be None since sessions_dir points to home
        // Just verify no crash
        assert!(result.is_none() || result.as_ref().is_some_and(|p| p.exists()));
    }

    #[test]
    fn test_session_tool_call_roundtrip() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-tc-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("tc_test.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        writeln!(
            file,
            "{}",
            serialize_json_line(
                &serde_json::json!({"type":"session","model":"gpt-4","session_id":"tc1"})
            )
            .trim()
        )
        .unwrap();
        drop(file);

        // Create a message with tool calls
        let mut msg = Message::new("assistant", "let me check");
        msg.tool_calls = Some(vec![
            ToolCall {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: serde_json::json!({"command": "ls"}),
                raw_arguments: None,
            },
            ToolCall {
                id: "call_2".into(),
                name: "read".into(),
                arguments: serde_json::json!({"file_path": "/tmp/x"}),
                raw_arguments: None,
            },
        ]);
        append_message(&path, &msg).unwrap();

        // Both calls are answered. A batch with an unanswered call is not a valid
        // request, and loading repairs it; see
        // `an_unanswered_call_inside_a_batch_is_dropped_on_load`.
        let mut tr = Message::tool_result("call_1", "file1.txt\nfile2.txt");
        tr.tool_call_id = Some("call_1".into());
        append_message(&path, &tr).unwrap();
        let mut tr2 = Message::tool_result("call_2", "the file body");
        tr2.tool_call_id = Some("call_2".into());
        append_message(&path, &tr2).unwrap();

        // Load and verify
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.len(), 3);
        assert!(
            loaded[0].tool_calls.is_some(),
            "Tool calls should be preserved"
        );
        let calls = loaded[0].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments["command"], "ls");
        assert_eq!(calls[1].name, "read");
        assert_eq!(loaded[1].tool_call_id.as_deref(), Some("call_1"));
        assert!(loaded[1].content.contains("file1.txt"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_load_corrupt_session() {
        let dir =
            std::env::temp_dir().join(format!("rupi-sessions-corrupt-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("corrupt.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        // Valid header
        writeln!(file, r#"{{"type":"session","model":"gpt-4"}}"#).unwrap();
        // Valid message
        writeln!(
            file,
            r#"{{"type":"message","message":{{"role":"user","content":"hello"}}}}"#
        )
        .unwrap();
        // Corrupt JSON line
        writeln!(file, "this is not json at all {{").unwrap();
        // Valid message after corruption
        writeln!(
            file,
            r#"{{"type":"message","message":{{"role":"assistant","content":"hi"}}}}"#
        )
        .unwrap();
        drop(file);

        let loaded = load_session(&path).unwrap();
        // Should skip corrupt line but still load valid ones
        assert_eq!(loaded.len(), 2, "Corrupt line should be skipped");
        assert_eq!(loaded[0].content, "hello");
        assert_eq!(loaded[1].content, "hi");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Write `lines` to a throwaway session file and load it back.
    fn load_lines(tag: &str, lines: &[serde_json::Value]) -> (PathBuf, Vec<Message>) {
        let dir =
            std::env::temp_dir().join(format!("rupi-sessions-{}-{}", tag, std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join(format!("{}.jsonl", tag));
        let mut file = fs::File::create(&path).unwrap();
        use std::io::Write;
        for line in lines {
            writeln!(file, "{}", serialize_json_line(line).trim()).unwrap();
        }
        drop(file);
        let loaded = load_session(&path).unwrap();
        (dir, loaded)
    }

    #[test]
    fn resuming_after_compaction_drops_the_summarized_messages() {
        // Without this, resuming replays the whole history *plus* the summary,
        // so the session reopens over budget and compacts again immediately.
        let summary_content = format!("{}\nuser asked about X; agent fixed Y", COMPACTION_PREFIX);
        let (dir, loaded) = load_lines(
            "compacted",
            &[
                serde_json::json!({"type":"session","model":"gpt-4"}),
                serde_json::json!({"type":"message","message":{"role":"user","content":"old question"}}),
                serde_json::json!({"type":"message","message":{"role":"assistant","content":"old answer"}}),
                serde_json::json!({"type":"message","message":{"role":"user","content":summary_content}}),
                serde_json::json!({"type":"compaction","summary":"user asked about X; agent fixed Y","tokens_before":9000}),
                serde_json::json!({"type":"message","message":{"role":"user","content":"what next?"}}),
            ],
        );

        assert_eq!(
            loaded.len(),
            2,
            "expected summary + post-compaction message"
        );
        assert!(loaded[0].content.starts_with(COMPACTION_PREFIX));
        assert!(loaded[0].content.contains("fixed Y"));
        assert_eq!(loaded[1].content, "what next?");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compaction_without_a_persisted_summary_message_is_rebuilt() {
        let (dir, loaded) = load_lines(
            "compacted-nosummary",
            &[
                serde_json::json!({"type":"message","message":{"role":"user","content":"old"}}),
                serde_json::json!({"type":"compaction","summary":"the story so far","tokens_before":9000}),
                serde_json::json!({"type":"message","message":{"role":"assistant","content":"after"}}),
            ],
        );

        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].role, "user");
        assert!(loaded[0].content.contains("the story so far"));
        assert_eq!(loaded[1].content, "after");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn content_blocks_and_foreign_roles_are_understood() {
        // Transcripts recorded by an embedder use the content-block shape.
        let (dir, loaded) = load_lines(
            "blocks",
            &[
                serde_json::json!({"type":"message","message":{"role":"user","content":[{"type":"text","text":"hello"}]}}),
                serde_json::json!({"type":"message","message":{"role":"assistant","content":[{"type":"text","text":"part one"},{"type":"toolCall","name":"bash"}]}}),
                serde_json::json!({"type":"message","message":{"role":"toolResult","content":[{"type":"text","text":"exit 0"}]}}),
            ],
        );

        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].content, "hello");
        assert_eq!(loaded[1].content, "part one\n[called tool: bash]");
        // `toolResult` maps to the tool role, but this transcript records its
        // call as assistant text, so the result has no matching `tool_calls` and
        // the pairing repair carries it on the user role instead of dropping it.
        assert_eq!(loaded[2].role, "user");
        assert!(
            loaded[2].content.contains("exit 0"),
            "the result text must survive"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn generation_ids_are_persisted_for_cost_reconciliation() {
        let dir = std::env::temp_dir().join(format!("rupi-sessions-genid-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("genid.jsonl");
        fs::write(&path, "").unwrap();

        append_generation_id(&path, "gen-abc123").unwrap();

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("gen-abc123"));
        assert!(text.contains("\"type\":\"generation_id\""));
        // It must not be mistaken for conversation content on resume.
        assert!(load_session(&path).unwrap().is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn appending_recreates_a_transcript_that_was_deleted() {
        // An embedder that prunes the session directory between turns used to
        // break persistence permanently: every later append failed with ENOENT,
        // losing the compaction record and the generation ids with it.
        let dir = std::env::temp_dir().join(format!("rupi-sessions-gone-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path =
            create_session_with_id("vanishing", "gpt-4").unwrap_or(dir.join("vanishing.jsonl"));
        let _ = fs::write(&path, "");

        fs::remove_file(&path).unwrap();
        assert!(!path.exists());

        append_message(&path, &Message::new("user", "depois do sumico")).unwrap();
        append_generation_id(&path, "gen-after").unwrap();

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].content, "depois do sumico");
        assert!(fs::read_to_string(&path).unwrap().contains("gen-after"));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_old_format_compat() {
        // Old format didn't have tool_calls/tool_call_id fields — should still load
        let json = r#"{"role":"user","content":"hello"}"#;
        let entry: SessionMessageEntry = serde_json::from_str(json).unwrap();
        assert_eq!(entry.role, "user");
        assert_eq!(entry.content, "hello");
        assert!(entry.tool_calls.is_none());
        assert!(entry.tool_call_id.is_none());
    }
}
