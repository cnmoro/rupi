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

    /// Ceiling for the bash tool's per-command timeout, in seconds
    #[arg(long, env = "RUPI_BASH_TIMEOUT_MAX", default_value_t = 120)]
    pub bash_timeout_max: u64,

    /// Timeout applied when the model does not ask for one, in seconds
    #[arg(long, env = "RUPI_BASH_TIMEOUT_DEFAULT", default_value_t = 30)]
    pub bash_timeout_default: u64,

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

    /// Opencode provider variant: "go" (default) or "zen"
    #[arg(long, default_value = "go")]
    pub opencode_provider: String,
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
