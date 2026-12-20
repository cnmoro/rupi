use clap::Parser;

/// rupi - RPC coding agent for OpenAI-compatible APIs.
#[derive(Parser, Debug, Clone)]
#[command(name = "rupi", version, about)]
pub struct Cli {
    /// Base URL for the OpenAI-compatible API (overrides config file)
    #[arg(long, env = "RUPI_BASE_URL")]
    pub base_url: Option<String>,

    /// API key (overrides config file)
    #[arg(long = "api-key", env = "RUPI_API_KEY")]
    pub api_key: Option<String>,

    /// Model tag to use (overrides config file)
    #[arg(long, env = "RUPI_MODEL")]
    pub model: Option<String>,

    /// Context window size
    #[arg(long, default_value_t = 128000)]
    pub context_window: u64,

    /// Maximum execution time in seconds (default: no limit)
    #[arg(long, default_value_t = 0)]
    pub timeout: u64,

    /// Enable reasoning model
    #[arg(long, default_value_t = false)]
    pub reasoning: bool,

    /// Disable yolo mode: prompt for approval on every tool execution
    #[arg(long)]
    pub disable_yolo: bool,

    /// Enable persistent memory: the agent reads/writes ~/.config/rupi/MEMORY.md
    #[arg(long)]
    pub memory: bool,

    /// Run in RPC mode (JSONL protocol over stdin/stdout)
    #[arg(long)]
    pub rpc: bool,

    /// Run in raw mode (print SSE chunks as JSON lines to stdout)
    #[arg(long)]
    pub raw: bool,

    /// Run one prompt, print the final answer to stdout, and exit.
    ///
    /// This is how one agent starts another: the caller gets the answer on
    /// stdout and nothing else, so it can be read straight out of a pipe.
    #[arg(long, short = 'p')]
    pub prompt: Option<String>,

    /// Resume a session by ID (loads ~/.config/rupi_sessions/<ID>.jsonl)
    #[arg(long)]
    pub session: Option<String>,

    /// Directory holding session transcripts (default: ~/.config/rupi_sessions)
    #[arg(long, env = "RUPI_SESSIONS_DIR")]
    pub sessions_dir: Option<String>,

    /// Delete sessions older than this many days, then carry on.
    ///
    /// Off by default: rupi keeps every transcript, and the tool output spilled
    /// beside it, for as long as the disk lasts. That is the right default for a
    /// record of work, but the store only grows and the spilled output holds
    /// whatever the commands printed, credentials included.
    ///
    /// The session named by --session is never deleted. 0 means "keep only that
    /// one".
    #[arg(
        long,
        env = "RUPI_PRUNE_SESSIONS",
        value_name = "DAYS",
        value_parser = parse_days,
    )]
    pub prune_sessions: Option<PruneAfter>,

    /// Ceiling for the bash tool's inactivity limit, in seconds
    ///
    /// The limit counts silence, not duration: a command is killed once it has
    /// gone this long with no output, no CPU time and no bytes read or written.
    /// Nothing stops a command that is working.
    #[arg(long, env = "RUPI_BASH_TIMEOUT_MAX", default_value_t = 120)]
    pub bash_timeout_max: u64,

    /// Inactivity limit used when the model does not ask for one, in seconds
    #[arg(long, env = "RUPI_BASH_TIMEOUT_DEFAULT", default_value_t = 30)]
    pub bash_timeout_default: u64,

    /// Absolute ceiling on one bash command, in seconds (0: none)
    ///
    /// The two limits above count silence, so a working command is never cut off.
    /// This one counts duration and does not care what the command is doing. Set
    /// it only for a command that is never idle and never ends, such as a server
    /// left in the foreground.
    #[arg(long, env = "RUPI_BASH_HARD_TIMEOUT", default_value_t = 0)]
    pub bash_hard_timeout: u64,

    /// Stop telling the model how much of its context window the conversation uses.
    ///
    /// The meter is on by default. Turning it off restores the earlier behaviour,
    /// in which the agent discovered that its context was full by finding its
    /// history already summarized.
    #[arg(
        long,
        env = "RUPI_NO_CONTEXT_METER",
        value_parser = parse_switch,
        num_args = 0..=1,
        default_value = "false",
        default_missing_value = "true",
    )]
    pub no_context_meter: bool,

    /// Seconds of silence mid-stream before the provider request is failed
    #[arg(long, env = "RUPI_STREAM_IDLE_TIMEOUT", default_value_t = 120)]
    pub stream_idle_timeout: u64,

    /// Run the semantic code search and print the result, then exit.
    ///
    /// The one tool with no equivalent in a shell. Exposed so a script the agent
    /// writes can compose it with `grep`, `jq` and the rest, which is the useful
    /// half of Pi's codemode without a JavaScript engine in the binary.
    #[arg(long, value_name = "QUERY")]
    pub search_code: Option<String>,

    /// Execute tool calls read as JSONL on stdin, and exit when stdin closes.
    ///
    /// The remote half of "the agent runs here, the tools run there": start this
    /// on another machine over SSH, or inside a container, and point a local rupi
    /// at it with --tool-command.
    #[arg(long)]
    pub tool_daemon: bool,

    /// Run every tool through this command instead of running it here.
    ///
    /// The command must speak the tool protocol on stdin and stdout, which
    /// `--tool-daemon` does. For example:
    /// `--tool-command "ssh build-box rupi --tool-daemon"`.
    #[arg(long, value_name = "COMMAND")]
    pub tool_command: Option<String>,

    /// List all saved sessions with IDs and metadata
    #[arg(long)]
    pub list_sessions: bool,

    /// Most processes of this binary that may run at once, this one included.
    ///
    /// The bound on a chain of agents starting agents. A start beyond it is
    /// refused, so a loop cannot fan out until the machine gives up.
    #[arg(long, env = "RUPI_MAX_AGENTS", default_value_t = 12)]
    pub max_agents: usize,

    /// List available models from Opencode (requires opencode_api_key in config)
    #[arg(long)]
    pub list_opencode_models: bool,

    /// Speak Anthropic's own Messages API, not an OpenAI-compatible one.
    ///
    /// Implied by a base URL on api.anthropic.com. Name it when a proxy of your
    /// own speaks the native protocol on another host.
    #[arg(long)]
    pub anthropic: bool,

    /// Ask the configured provider which models it serves, and print them.
    ///
    /// Works for any OpenAI-compatible provider, because `GET {base_url}/models`
    /// is the one listing they all agree on.
    #[arg(long)]
    pub list_models: bool,

    /// How hard a reasoning model must think: off, low, medium or high.
    ///
    /// Off is the default and sends no such field, so a model that does not
    /// reason receives the request it received before this flag existed.
    #[arg(long, value_parser = ["off", "low", "medium", "high"])]
    pub thinking: Option<String>,

    /// Opencode provider: "opencode" or "opencode-go". Default: whichever the
    /// signed-in account is entitled to.
    #[arg(long)]
    pub opencode_provider: Option<String>,

    /// Sign in to an opencode account: prints a URL to open, then waits
    #[arg(long)]
    pub opencode_login: bool,

    /// Revoke and forget the opencode account rupi signed in to
    #[arg(long)]
    pub opencode_logout: bool,

    /// Show which opencode account rupi would use
    #[arg(long)]
    pub opencode_status: bool,

    /// Console to sign in to, for an opencode deployment of your own
    #[arg(long, default_value = crate::opencode_auth::DEFAULT_SERVER)]
    pub opencode_server: String,
}

/// A number of days for `--prune-sessions`, which an empty value turns off.
///
/// `FOO=` is how a shell neutralizes an exported variable, and clap reads an
/// empty environment value as a value that is present. A plain `Option<u64>`
/// therefore made `RUPI_PRUNE_SESSIONS=` refuse the whole command line, so rupi
/// exited without doing any work -- for the one variable the documentation tells
/// people to export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PruneAfter(pub Option<u64>);

fn parse_days(raw: &str) -> Result<PruneAfter, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(PruneAfter(None));
    }
    raw.parse::<u64>()
        .map(|days| PruneAfter(Some(days)))
        .map_err(|_| format!("expected a number of days; got {:?}", raw))
}

/// Read an on/off switch the way a person writes one.
///
/// clap's own boolean parser takes `true` and `false` and nothing else, so
/// `RUPI_NO_CONTEXT_METER=1` did not merely fail to turn the meter off: it refused
/// the whole command line and rupi exited before doing any work. An environment
/// variable is written by hand far more often than a flag is, and `1` is how people
/// write one.
///
/// An empty value means the variable is present but unset, which is how a shell
/// leaves `FOO=` behind. That is "off", not an error.
pub(crate) fn parse_switch(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "n" | "off" => Ok(false),
        other => Err(format!(
            "expected one of true, false, 1, 0, yes, no, on, off; got {:?}",
            other
        )),
    }
}

impl Cli {
    pub fn mode(&self) -> &str {
        // One prompt wins over every other mode. A caller that passes it wants an
        // answer on stdout, not a session that waits for more input.
        if self.tool_daemon {
            "tool-daemon"
        } else if self.prompt.is_some() {
            "once"
        } else if self.rpc {
            "rpc"
        } else if self.raw {
            "raw"
        } else {
            "interactive"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_mode_is_interactive() {
        let cli = Cli::parse_from(["rupi"]);
        assert_eq!(cli.mode(), "interactive");
    }

    #[test]
    fn test_rpc_mode() {
        let cli = Cli::parse_from(["rupi", "--rpc"]);
        assert_eq!(cli.mode(), "rpc");
    }

    #[test]
    fn test_raw_mode() {
        let cli = Cli::parse_from(["rupi", "--raw"]);
        assert_eq!(cli.mode(), "raw");
    }

    #[test]
    fn one_prompt_is_its_own_mode() {
        let cli = Cli::parse_from(["rupi", "-p", "review this file"]);
        assert_eq!(cli.mode(), "once");
        assert_eq!(cli.prompt.as_deref(), Some("review this file"));
    }

    #[test]
    fn one_prompt_wins_over_the_other_modes() {
        // A caller that asked for an answer on stdout must not get a session that
        // sits waiting for more input.
        let cli = Cli::parse_from(["rupi", "--rpc", "--prompt", "do the work"]);
        assert_eq!(cli.mode(), "once");
        let cli = Cli::parse_from(["rupi", "--raw", "--prompt", "do the work"]);
        assert_eq!(cli.mode(), "once");
    }

    #[test]
    fn the_context_meter_is_on_unless_the_flag_turns_it_off() {
        assert!(!Cli::parse_from(["rupi"]).no_context_meter);
        assert!(Cli::parse_from(["rupi", "--no-context-meter"]).no_context_meter);
        assert!(Cli::parse_from(["rupi", "--no-context-meter", "true"]).no_context_meter);
        assert!(!Cli::parse_from(["rupi", "--no-context-meter", "false"]).no_context_meter);
    }

    #[test]
    fn an_optional_value_does_not_swallow_the_next_flag() {
        // `num_args = 0..=1` is what lets the flag stand alone. It must not take
        // the flag that follows it as its value and leave rupi waiting on stdin
        // instead of answering the prompt.
        let cli = Cli::parse_from(["rupi", "--no-context-meter", "-p", "do the work"]);
        assert!(cli.no_context_meter);
        assert_eq!(cli.prompt.as_deref(), Some("do the work"));
        assert_eq!(cli.mode(), "once");
    }

    #[test]
    fn a_switch_takes_every_spelling_a_person_writes() {
        // `RUPI_NO_CONTEXT_METER=1` used to refuse the whole command line, so rupi
        // exited without doing any work rather than turning one line off.
        for on in ["1", "true", "TRUE", "yes", "y", "on", " On "] {
            assert_eq!(parse_switch(on), Ok(true), "{:?}", on);
        }
        for off in ["", "0", "false", "no", "n", "off", " OFF "] {
            assert_eq!(parse_switch(off), Ok(false), "{:?}", off);
        }
        assert!(parse_switch("maybe").is_err());
    }

    #[test]
    fn pruning_is_off_unless_a_number_of_days_is_given() {
        assert_eq!(Cli::parse_from(["rupi"]).prune_sessions, None);
        assert_eq!(
            Cli::parse_from(["rupi", "--prune-sessions", "30"]).prune_sessions,
            Some(PruneAfter(Some(30)))
        );
        // Zero is a real answer, not an absent one: keep only the named session
        // and whatever was written in the last few minutes.
        assert_eq!(
            Cli::parse_from(["rupi", "--prune-sessions", "0"]).prune_sessions,
            Some(PruneAfter(Some(0)))
        );
    }

    #[test]
    fn an_empty_value_turns_pruning_off_instead_of_refusing_to_start() {
        // `FOO=` is how a shell neutralizes an exported variable. clap reads it
        // as a value that is present, so this used to refuse the whole command
        // line and rupi exited without doing any work.
        assert_eq!(parse_days(""), Ok(PruneAfter(None)));
        assert_eq!(parse_days("   "), Ok(PruneAfter(None)));
        // The end-to-end case -- clap reading an empty environment value as a
        // value that is present -- is in `tests/prune_env_test.rs`, which is its
        // own binary. Setting the variable here would reach every other test in
        // this one, and a bad value makes `Cli::parse_from` exit the process.
        assert_eq!(parse_days("30"), Ok(PruneAfter(Some(30))));
        assert_eq!(parse_days(" 7 "), Ok(PruneAfter(Some(7))));
        assert!(parse_days("soon").is_err());
        assert!(parse_days("-1").is_err());
    }

    #[test]
    fn test_cli_overrides() {
        let cli = Cli::parse_from([
            "rupi",
            "--base-url",
            "https://custom.api.com",
            "--api-key",
            "sk-custom",
            "--model",
            "custom-model",
        ]);
        assert_eq!(cli.base_url.as_deref(), Some("https://custom.api.com"));
        assert_eq!(cli.api_key.as_deref(), Some("sk-custom"));
        assert_eq!(cli.model.as_deref(), Some("custom-model"));
    }

    #[test]
    fn test_default_values() {
        let cli = Cli::parse_from(["rupi"]);
        assert_eq!(cli.context_window, 128000);
        assert!(!cli.reasoning);
        assert!(!cli.rpc);
        assert!(!cli.raw);
    }

    #[test]
    fn test_env_var_names() {
        let cli = Cli::parse_from([
            "rupi",
            "--base-url",
            "https://api.example.com",
            "--api-key",
            "sk-test",
            "--model",
            "gpt-4",
        ]);
        assert_eq!(cli.base_url.as_deref(), Some("https://api.example.com"));
        assert_eq!(cli.api_key.as_deref(), Some("sk-test"));
        assert_eq!(cli.model.as_deref(), Some("gpt-4"));
    }
}
