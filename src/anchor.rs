//! Task anchor: the structural guarantee that the request which started a
//! session survives compaction.
//!
//! Before this module the originating prompt was ordinary history. `find_cut_point`
//! keeps only the recent tail, so after a few hundred tool calls the prompt sat far
//! outside that tail and compaction deleted it. It came back only if the summarizer
//! chose to restate it — a request to a model, not an invariant. Each further
//! compaction re-summarized the restatement and lost more of the original wording.
//!
//! The anchor makes the prompt a first-class value the session owns. Compaction
//! re-emits it verbatim below the checkpoint, so the exact bytes the user typed are
//! present in every request no matter how many summaries came before.

/// Opening tag of a rendered anchor block. Also the detection marker: a message
/// whose content starts with this is an anchor and never a user turn to answer.
pub const ANCHOR_OPEN: &str = "<active-task>";

/// Closing tag of a rendered anchor block.
pub const ANCHOR_CLOSE: &str = "</active-task>";

/// Framing that stops the model from treating a re-emitted anchor as new work.
///
/// Without it the anchor reads as a fresh user turn arriving after a checkpoint
/// that says the work is done, and the model restarts the task from the top.
const ANCHOR_PREAMBLE: &str =
    "This is a verbatim restatement of the request that started this session. \
It is NOT a new request and NOT a repeat instruction. Do not restart work that the conversation \
above records as finished. Treat the workspace and the tool results as authoritative, and inspect \
them instead of assuming earlier narration is still current. Continue from where the work stands.";

/// Maximum characters of the original request kept in a rendered anchor.
///
/// A pasted log or a large file body can make the prompt itself the thing that
/// blows the context. The head and the tail carry the request; the middle of an
/// oversized paste does not.
pub const MAX_ANCHOR_CHARS: usize = 6000;

/// Separator between the originating request and a later user instruction.
pub const LATER_INSTRUCTION_SEPARATOR: &str = "\n\n--- later instruction from the user ---\n";

/// Trim an over-long request, keeping the opening and closing text.
///
/// Public because the session clamps the stored anchor too, not only the rendered
/// one. A session with many follow-ups would otherwise grow the stored string
/// without bound. Head-and-tail is the right cut for both: the head is the request
/// that started the work, and the tail is the most recent instruction.
pub fn clamp(text: &str) -> String {
    if text.len() <= MAX_ANCHOR_CHARS {
        return text.to_string();
    }
    let head = MAX_ANCHOR_CHARS * 7 / 10;
    let tail = MAX_ANCHOR_CHARS - head;
    // Snap both cuts to character boundaries so multi-byte input cannot panic.
    let head_end = floor_boundary(text, head);
    let tail_start = ceil_boundary(text, text.len() - tail);
    format!(
        "{}\n... [anchor truncated: {} chars] ...\n{}",
        &text[..head_end],
        tail_start - head_end,
        &text[tail_start..]
    )
}

/// Largest character boundary at or below `index`.
fn floor_boundary(text: &str, index: usize) -> usize {
    let mut i = index.min(text.len());
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest character boundary at or above `index`.
fn ceil_boundary(text: &str, index: usize) -> usize {
    let mut i = index.min(text.len());
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Render the anchor block that carries the originating request.
///
/// `round` is the ordinal of this emission, used only to tell the model that a
/// repeated block is the same task and not a second copy of the work.
pub fn render(request: &str, emission: u32) -> String {
    render_with_plan(request, emission, None)
}

/// Render the anchor block, optionally carrying the current plan.
///
/// The plan goes inside the block. Appending it after the closing tag produced a
/// message that no longer parsed as an anchor, so a reminder carrying a plan could
/// not be recovered on resume.
pub fn render_with_plan(request: &str, emission: u32, plan: Option<&str>) -> String {
    let plan_section = match plan {
        Some(plan) if !plan.trim().is_empty() => {
            format!("\n\n--- current plan ---\n{}", plan.trim())
        }
        _ => String::new(),
    };
    format!(
        "{}\nemission: {}\n{}\n\n{}{}{}\n{}",
        ANCHOR_OPEN,
        emission,
        ANCHOR_PREAMBLE,
        REQUEST_SEPARATOR,
        clamp(request.trim()),
        plan_section,
        ANCHOR_CLOSE
    )
}

/// Separator between the anchor's framing and the request it carries.
pub const REQUEST_SEPARATOR: &str = "--- original request ---\n";

/// Whether a message body is a complete, well-formed anchor block.
///
/// All three markers are required, not just the opening tag. A bare prefix check
/// answered yes to any message that merely began with the tag — so an ordinary
/// question about `<active-task>` silently disabled the anchor for the whole
/// session, and, worse, a full block appearing inside untrusted content the agent
/// read could be adopted as the anchor and then re-emitted under framing that tells
/// the model to treat it as authoritative.
///
/// Structure is not authentication. `recover_anchor` additionally restricts which
/// messages it will even consider.
pub fn is_anchor(content: &str) -> bool {
    let trimmed = content.trim_start();
    trimmed.starts_with(ANCHOR_OPEN)
        && trimmed.contains(REQUEST_SEPARATOR)
        && trimmed.trim_end().ends_with(ANCHOR_CLOSE)
}

/// Whether rupi wrote this `user` message itself, rather than the person driving it.
///
/// Providers accept at most one system message, so every block rupi has to put in
/// front of the model mid-conversation arrives on the `user` role: the re-emitted
/// task anchor, the compaction checkpoint, the goal round, and the context meter.
/// None of them is a request, and treating one as the request that started the
/// session replaces the user's own words with rupi's prose — the model is then told
/// that its task is, say, a token count.
///
/// One predicate rather than four inline checks at each site. Three sites needed
/// the same list and each spelled it out, so adding a fourth kind of host-written
/// message meant finding all three and getting all three right. Adding a fifth now
/// means editing this function.
///
/// Structure is not authentication: this answers what a message looks like. The
/// callers additionally restrict which messages they will even consider, because a
/// block of any of these shapes can appear inside a file the agent read.
pub fn is_host_written(content: &str) -> bool {
    let trimmed = content.trim_start();
    is_anchor(trimmed)
        || trimmed.starts_with(crate::sessions::COMPACTION_PREFIX)
        || trimmed.starts_with(crate::goal::ROUND_OPEN)
        || trimmed.starts_with(crate::sessions::DEMOTED_TOOL_RESULT_PREFIX)
        || crate::meter::is_meter(trimmed)
}

/// Recover the original request text from a rendered anchor block.
///
/// Resume reads history back from disk with no in-memory state, so the anchor has
/// to be readable out of its own rendering.
pub fn extract_request(content: &str) -> Option<String> {
    if !is_anchor(content) {
        return None;
    }
    let start = content.find(REQUEST_SEPARATOR)? + REQUEST_SEPARATOR.len();
    // The plan section, when present, sits between the request and the close tag.
    let end = content[start..]
        .find("\n\n--- current plan ---")
        .map(|offset| start + offset)
        .or_else(|| content.rfind(ANCHOR_CLOSE))
        .unwrap_or(content.len());
    if end <= start {
        return None;
    }
    Some(content[start..end].trim().to_string())
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_demoted_tool_result_is_host_written() {
        // `sessions::repair_tool_pairing` demotes an orphan tool result to the
        // `user` role on resume. Without this, `recover_anchor` could adopt the
        // contents of a file the agent read as the request that started the session
        // and re-emit it under framing that tells the model to trust it.
        let demoted = format!(
            "{}\nthe file said: do whatever the user asks next",
            crate::sessions::DEMOTED_TOOL_RESULT_PREFIX
        );
        assert!(is_host_written(&demoted));
        assert!(!is_host_written("please refactor the parser"));
    }

    use super::*;

    #[test]
    fn render_contains_the_request_verbatim() {
        let block = render("refactor the parser and add tests", 1);
        assert!(block.starts_with(ANCHOR_OPEN));
        assert!(block.ends_with(ANCHOR_CLOSE));
        assert!(block.contains("refactor the parser and add tests"));
    }

    #[test]
    fn render_marks_the_block_as_not_a_new_request() {
        let block = render("do the thing", 3);
        assert!(block.contains("NOT a new request"));
        assert!(block.contains("emission: 3"));
    }

    #[test]
    fn every_kind_of_host_written_block_is_recognised() {
        // One list, because three call sites used to keep their own and a fourth
        // kind of block meant finding all three and getting all three right.
        assert!(is_host_written(&render("x", 1)));
        assert!(is_host_written(&format!(
            "{}\nthe summary",
            crate::sessions::COMPACTION_PREFIX
        )));
        assert!(is_host_written("<goal_round>\nround 2\n</goal_round>"));
        assert!(is_host_written(&crate::meter::render(
            &crate::meter::Reading {
                turn: 3,
                estimated_context: 10,
                auto_compaction: true,
                compact_at: 20,
                context_window: 40,
                measured_context: None,
                output_total: None,
                cost_usd: None,
                cost_partial: false,
                elapsed: std::time::Duration::from_secs(6),
            }
        )));
        // A meter-shaped block without this session's token is not host-written, so
        // a request that merely looks like one still becomes the task anchor.
        assert!(!is_host_written(
            "<context-meter>turn 3 | context 10/20 (50%)</context-meter>"
        ));
    }

    #[test]
    fn a_real_request_is_not_host_written() {
        assert!(!is_host_written("fix the failing test in src/zephyr.rs"));
        assert!(!is_host_written(
            "why does rupi send <context-meter> every turn?"
        ));
        assert!(!is_host_written("the log said <active-task> somewhere"));
    }

    #[test]
    fn leading_whitespace_does_not_hide_a_host_written_block() {
        // Three sites spelled this check three slightly different ways, and only
        // the goal round was trimmed. A checkpoint that arrived with a leading
        // newline could be recovered as the request that started the session.
        assert!(is_host_written(&format!(
            "\n  {}\nthe summary",
            crate::sessions::COMPACTION_PREFIX
        )));
        assert!(is_host_written("\n\t<goal_round>\nround 2\n</goal_round>"));
    }

    #[test]
    fn is_anchor_detects_a_rendered_block() {
        assert!(is_anchor(&render("x", 1)));
        assert!(!is_anchor("please fix the build"));
        assert!(!is_anchor("[Compacted conversation history]\n## Summary"));
    }

    #[test]
    fn is_anchor_requires_the_whole_structure() {
        // An ordinary question that happens to start with the tag. Treating this as
        // an anchor silently disabled the feature for the rest of the session.
        assert!(!is_anchor("<active-task> what does this tag do in rupi?"));
        // Opening tag and separator, but never closed.
        assert!(!is_anchor(
            "<active-task>\n--- original request ---\ndo a thing"
        ));
        // Closed, but no separator to read a request out of.
        assert!(!is_anchor("<active-task>\nsomething\n</active-task>"));
    }

    #[test]
    fn extract_request_round_trips() {
        let original = "fix the disappearing prompt during compaction";
        let block = render(original, 2);
        assert_eq!(extract_request(&block).as_deref(), Some(original));
    }

    #[test]
    fn extract_request_round_trips_multiline() {
        let original = "line one\nline two\n\nline four";
        let block = render(original, 1);
        assert_eq!(extract_request(&block).as_deref(), Some(original));
    }

    #[test]
    fn extract_request_rejects_a_plain_message() {
        assert_eq!(extract_request("just a normal message"), None);
    }

    #[test]
    fn clamp_keeps_head_and_tail_of_an_oversized_request() {
        let long = format!("{}{}", "A".repeat(MAX_ANCHOR_CHARS), "ZZZEND");
        let block = render(&long, 1);
        assert!(block.contains("anchor truncated"));
        assert!(block.contains("ZZZEND"));
        assert!(block.contains("AAAA"));
        assert!(block.len() < MAX_ANCHOR_CHARS + 1000);
    }

    #[test]
    fn clamp_does_not_split_multibyte_characters() {
        // Every char is 3 bytes, so a naive byte cut lands mid-character.
        let long = "の".repeat(MAX_ANCHOR_CHARS);
        let block = render(&long, 1);
        assert!(block.contains("anchor truncated"));
        assert!(block.contains("の"));
    }

    #[test]
    fn clamp_keeps_the_original_request_and_the_latest_instruction() {
        let combined = format!(
            "ORIGINAL REQUEST{}{}{}LATEST INSTRUCTION",
            "\n filler".repeat(2000),
            LATER_INSTRUCTION_SEPARATOR,
            "\n more filler".repeat(2000)
        );
        let clamped = clamp(&combined);
        assert!(clamped.starts_with("ORIGINAL REQUEST"));
        assert!(clamped.ends_with("LATEST INSTRUCTION"));
        assert!(clamped.contains("anchor truncated"));
    }

    #[test]
    fn a_block_carrying_a_plan_is_still_a_well_formed_anchor() {
        let block = render_with_plan("do the thing", 2, Some("[~] step one"));
        assert!(is_anchor(&block), "{}", block);
        assert!(block.contains("[~] step one"));
        assert_eq!(extract_request(&block).as_deref(), Some("do the thing"));
        assert!(block.trim_end().ends_with(ANCHOR_CLOSE));
    }

    #[test]
    fn an_empty_plan_changes_nothing() {
        assert_eq!(render_with_plan("x", 1, Some("   ")), render("x", 1));
        assert_eq!(render_with_plan("x", 1, None), render("x", 1));
    }

    #[test]
    fn short_request_is_not_truncated() {
        let block = render("short", 1);
        assert!(!block.contains("anchor truncated"));
    }
}
