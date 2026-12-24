use std::sync::Arc;

use rupi::agent::session::{self as agent_session, AgentSession, ApprovalFn};
use rupi::cli::Cli;
use rupi::config::RupiConfig;
use rupi::provider::openai::OpenAIConfig;
use rupi::rpc::handler::RpcHandler;
use rupi::rpc::types::RpcCommand;
use rupi::sessions;
use rupi::skills;
use rupi::skills::Skill;
use rupi::tools;

use clap::Parser;
use tokio::io::{stdin, stdout, AsyncBufReadExt, AsyncWriteExt, BufReader};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();

    // Both must be applied before anything opens a session or runs a tool.
    if let Some(ref dir) = cli.sessions_dir {
        sessions::set_sessions_dir(std::path::PathBuf::from(dir));
    }
    tools::set_bash_timeout_max(cli.bash_timeout_max);
    tools::set_bash_timeout_default(cli.bash_timeout_default);
    tools::set_bash_hard_timeout(cli.bash_hard_timeout);
    // Before any session: the system prompt that explains the meter and the line
    // itself read the same flag, so neither can be built without the other.
    rupi::meter::set_enabled(!cli.no_context_meter);
    rupi::provider::openai::set_stream_idle_timeout(cli.stream_idle_timeout);
    // An agent that another agent started is told so, and is not given the
    // instructions for starting agents of its own. The answer comes from the
    // environment marker the parent's bash tool sets AND from the parent links, so
    // it holds even when the command scrubbed its environment.
    rupi::agent::session::set_subagent_mode(tools::started_by_an_agent());

    // Where the tools run. A host that is itself asked to forward would send
    // every call back out again, so the two flags are refused together.
    if cli.tool_daemon && cli.tool_command.is_some() {
        eprintln!("rupi: --tool-daemon runs tools here, and --tool-command sends them elsewhere. Pick one.");
        std::process::exit(2);
    }
    if let Some(ref command) = cli.tool_command {
        if command.trim().is_empty() {
            eprintln!("rupi: --tool-command needs a command to run");
            std::process::exit(2);
        }
        eprintln!("rupi: tools run through `{}`", command);
        rupi::tool_host::set_tool_command(Some(command.clone()));
    }
    tools::set_agent_limit(cli.max_agents);

    // Housekeeping before anything else reads the store, so every mode below --
    // a listing, a daemon, a run -- sees what the flag left behind. It sits above
    // the config load on purpose: a machine with no `rupi.json`, and no API key,
    // can still be told to clean up.
    if let Some(days) = cli.prune_sessions.and_then(|after| after.0) {
        use rupi::retention::Outcome;
        match rupi::retention::prune(days, cli.session.as_deref()) {
            Outcome::NoStore => {
                eprintln!("rupi: --prune-sessions found no session store to work on")
            }
            Outcome::Unreadable => {
                eprintln!("rupi: --prune-sessions could not read the session store")
            }
            Outcome::Subagent => eprintln!(
                "rupi: --prune-sessions is ignored in an agent started by another agent. \
Deleting sessions is a decision for the command line that started the run."
            ),
            Outcome::Swept(pruned) => {
                // Say what happened even when nothing went, so "nothing was old
                // enough" is never confused with "there was nothing to look at".
                eprintln!(
                    "rupi: pruned {} session(s) and {} spill archive(s) older than {} days",
                    pruned.transcripts, pruned.spills, days
                );
                if pruned.failed > 0 {
                    eprintln!(
                        "rupi: {} entries were old enough but could not be removed",
                        pruned.failed
                    );
                }
                if pruned.stopped_early {
                    eprintln!(
                        "rupi: an entry in the session store could not be read, so the \
sweep stopped there. The count above is not the whole store."
                    );
                }
            }
        }
    }

    // Two entry points answer before any provider exists, because neither needs
    // one. They must also run before the config is loaded: the tool host is meant
    // to hold no credentials, and a bare machine with no `rupi.json` and no API
    // key could not start the daemon at all while this sat below the config check.
    if cli.mode() == "tool-daemon" {
        rupi::modes::tool_daemon::serve_stdio().await;
        return;
    }
    if let Some(ref query) = cli.search_code {
        let result = rupi::tools::execute_tool(
            &rupi::tools::ToolCall {
                id: "cli".to_string(),
                name: "search_code".to_string(),
                arguments: serde_json::json!({ "query": query }),
                raw_arguments: None,
            },
            &rupi::tools::ToolContext::new(),
        );
        println!("{}", result);
        return;
    }

    // Signing in needs no config file and no model: it is what a first run does
    // before there is anything to configure.
    if cli.opencode_login {
        match rupi::opencode_auth::login(&cli.opencode_server) {
            Ok(_) => println!("rupi: signed in to opencode."),
            Err(e) => {
                eprintln!("rupi: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }
    if cli.opencode_logout {
        if let Err(e) = rupi::opencode_auth::logout() {
            eprintln!("rupi: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if cli.opencode_status {
        // Exit 1 when there is no credential, so `rupi --opencode-status` can be
        // asked the question rather than read.
        if !rupi::opencode_auth::status() {
            std::process::exit(1);
        }
        return;
    }

    // The bound on a chain of agents. Advisory text in a prompt is not a limit, and
    // a model that loops on starting agents would otherwise fan out until the
    // machine gave up.
    if cli.max_agents > 0 {
        let live = tools::live_agent_count();
        if live > cli.max_agents {
            eprintln!(
                "rupi: {} agents of this binary are already running, and the limit is {}. \
Raise it with --max-agents or RUPI_MAX_AGENTS if this is intended. The count is every \
rupi agent process on this machine, this one included, started by anyone; tool daemons \
(--tool-daemon) are not counted. RUPI_MAX_AGENTS=0 turns this check off.",
                live, cli.max_agents
            );
            std::process::exit(3);
        }
    }

    // Load config from file
    let file_config = match RupiConfig::load() {
        Ok(c) => c,
        Err(e) => {
            // If opencode provider was specified via CLI, we can work without the full config
            if cli.list_opencode_models {
                eprintln!("rupi: no config file found, but --list-opencode-models specified");
                eprintln!(
                    "rupi: create ~/.config/rupi.json with: {{\"opencode\": true}}, or sign in with `opencode auth login`"
                );
                // The key can still come from the environment or from opencode.
                RupiConfig {
                    opencode_api_key: std::env::var("OPENCODE_API_KEY").ok(),
                    opencode_provider: cli.opencode_provider.clone(),
                    opencode: true,
                    ..Default::default()
                }
            } else if cli.base_url.is_some() && cli.api_key.is_some() && cli.model.is_some() {
                // Everything the config file would supply came from flags or the
                // environment. Requiring the file anyway breaks embedders that
                // run rupi with no writable HOME.
                RupiConfig::default()
            } else {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
    };

    if cli.anthropic || file_config.is_anthropic() {
        rupi::provider::set_native_anthropic(true);
    }

    // The flag decides what every session in this process starts at. `/thinking`
    // still changes one session without touching the others.
    if let Some(level) = cli.thinking.as_deref() {
        rupi::agent::session::set_default_thinking_level(level);
    }

    // Handle --list-opencode-models early, for the same reason as the session list:
    // a prompt names work to do, and a listing is not that work.
    if cli.list_opencode_models && cli.prompt.is_none() {
        // The same normalisation the gateway uses, so the list cannot name
        // models the gateway would refuse.
        let provider_id = rupi::config::opencode_provider_id(
            cli.opencode_provider
                .as_deref()
                .or(file_config.opencode_provider.as_deref()),
            rupi::opencode_auth::signed_in_go(),
        );
        let models =
            rupi::opencode_models::fetch_opencode_models(provider_id).unwrap_or_else(|e| {
                eprintln!("Error fetching opencode models: {}", e);
                std::process::exit(1);
            });
        println!("Opencode models ({}):", provider_id);
        rupi::opencode_models::print_models(&models);
        return;
    }

    // In opencode mode the credential decides which gateway serves it, so it is
    // resolved before the base URL and not after.
    let opencode_credential = if file_config.is_opencode() {
        // A key named here wins: it is the one the user chose. Otherwise take
        // whatever account rupi or opencode is signed in to.
        let named = rupi::auth::resolve_api_key(file_config.effective_api_key());
        if named.is_empty() {
            rupi::opencode_auth::resolve()
        } else {
            Some(rupi::opencode_auth::Credential {
                token: named,
                expires_ms: None,
                // A key named by hand says nothing about the subscription, so
                // the gateway below falls back to the ordinary one.
                go: None,
            })
        }
    } else {
        None
    };

    // Resolve base_url, api_key, model — opencode config takes priority if set
    let base_url = if file_config.is_opencode() {
        rupi::config::opencode_gateway_named(
            cli.opencode_provider
                .as_deref()
                .or(file_config.opencode_provider.as_deref()),
            opencode_credential.as_ref().and_then(|c| c.go),
        )
        .to_string()
    } else if let Some(url) = cli.base_url.as_deref() {
        url.to_string()
    } else if file_config.anthropic && file_config.base_url.is_none() {
        rupi::provider::anthropic::DEFAULT_BASE_URL.to_string()
    } else {
        file_config.base_url.as_deref().unwrap_or("").to_string()
    };

    let api_key = if file_config.is_opencode() {
        opencode_credential
            .map(|credential| credential.token)
            .unwrap_or_default()
    } else if let Some(cli_key) = cli.api_key.as_deref() {
        rupi::auth::resolve_api_key(cli_key)
    } else {
        let named = rupi::auth::resolve_api_key(file_config.api_key.as_deref().unwrap_or(""));
        if named.is_empty() && rupi::provider::anthropic::is_anthropic_url(&base_url) {
            // Where an Anthropic key already lives, so a working setup needs no
            // second copy of it in rupi's config.
            std::env::var("ANTHROPIC_API_KEY").unwrap_or_default()
        } else {
            named
        }
    };

    let model = if file_config.is_opencode() {
        // The catalog still lists models the gateway has stopped serving, and
        // the old default is one of them: it answers 400 "Model is unavailable".
        // `--list-opencode-models` names what the account can actually call.
        cli.model
            .as_deref()
            .unwrap_or(rupi::config::OPENCODE_DEFAULT_MODEL)
            .to_string()
    } else if let Some(m) = cli.model.as_deref() {
        m.to_string()
    } else if file_config.model_tag.is_none()
        && rupi::provider::anthropic::is_anthropic_url(&base_url)
    {
        rupi::config::ANTHROPIC_DEFAULT_MODEL.to_string()
    } else {
        file_config.model_tag.as_deref().unwrap_or("").to_string()
    };

    if api_key.is_empty() {
        if file_config.is_opencode() {
            eprintln!(
                "Error: no opencode credential. Run `opencode auth login`, or set opencode_api_key in config or OPENCODE_API_KEY in the environment."
            );
        } else {
            eprintln!("Error: Missing API key. Provide --api-key, set api_key in config, or pass --api-key.");
        }
        std::process::exit(1);
    }

    if base_url.is_empty() {
        eprintln!("Error: Missing base URL. Provide --base-url or create ~/.config/rupi.json");
        std::process::exit(1);
    }

    let openai_config = OpenAIConfig {
        base_url: base_url.to_string(),
        api_key: api_key.to_string(),
        model: model.to_string(),
        context_window: cli.context_window,
        reasoning: cli.reasoning,
        timeout_secs: cli.timeout,
    };

    // `--list-models` asks the provider that is actually configured, so it answers
    // for OpenRouter, OpenAI, a local server or opencode without a table of its
    // own. It sits here because it needs the resolved base URL and key.
    if cli.list_models && cli.prompt.is_none() {
        let provider = rupi::provider::for_config(openai_config.clone());
        match provider.list_models().await {
            Ok(models) if !models.is_empty() => {
                println!("Models at {} ({}):", openai_config.base_url, models.len());
                for id in &models {
                    let mark = if *id == openai_config.model { "*" } else { " " };
                    println!(" {} {}", mark, id);
                }
            }
            Ok(_) => {
                println!("{} lists no models.", openai_config.base_url);
            }
            Err(e) => {
                eprintln!("Could not read the model list: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }

    // A subagent is a fresh process and re-reads the config file, so it is told
    // which provider this one resolved.
    rupi::tools::set_agent_provider(
        &openai_config.base_url,
        &openai_config.api_key,
        &openai_config.model,
    );

    // Load skills
    let loaded_skills: Vec<Skill> = rupi::config::skills_dir()
        .map(|d| skills::load_skills(&d))
        .unwrap_or_default();

    // Load context files
    let cwd = std::env::current_dir()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let context_files = agent_session::load_context_files(&cwd);

    // Handle --list-sessions early. Not when a prompt was given: that names one
    // prompt to answer, and printing a list instead would leave the caller with a
    // successful exit and no work done.
    if cli.list_sessions && cli.prompt.is_none() {
        let sessions = rupi::sessions::list_sessions().unwrap_or_else(|e| {
            eprintln!("Error listing sessions: {}", e);
            std::process::exit(1);
        });
        if sessions.is_empty() {
            println!("No saved sessions found.");
        } else {
            println!("Saved sessions:");
            for s in &sessions {
                println!(
                    "  {}  {}  {} messages  {}",
                    s.id, s.model, s.message_count, s.created_at
                );
            }
        }
        return;
    }

    let memory = cli.memory;
    let session_id = cli.session.as_deref();

    // Approval is a human at a terminal answering y/N. No other mode has one:
    // RPC and raw carry structured traffic on stdin, and a one-shot run has
    // nobody to ask. Accepting the flag there and running without approvals is
    // worse than refusing it — the caller believes a gate is in place.
    if cli.disable_yolo && cli.mode() != "interactive" {
        eprintln!(
            "rupi: --disable-yolo asks a human to approve each tool call, and {} mode has no human \
to ask. Run interactively for approvals, or drop the flag to run without them.",
            cli.mode()
        );
        std::process::exit(2);
    }

    match cli.mode() {
        "once" => {
            let message = cli.prompt.clone().unwrap_or_default();
            run_once_mode(
                openai_config,
                loaded_skills,
                context_files,
                session_id,
                &message,
            )
            .await
        }
        "rpc" => run_rpc_mode(openai_config, loaded_skills, context_files, session_id).await,
        "raw" => run_raw_mode(openai_config, loaded_skills, context_files, session_id).await,
        _ => {
            run_interactive_mode(
                openai_config,
                loaded_skills,
                context_files,
                cli.disable_yolo,
                memory,
                session_id,
            )
            .await
        }
    }
}

async fn resolve_session(
    config: &OpenAIConfig,
    session_id: Option<&str>,
    cwd: &str,
    skills: &[Skill],
    context_files: &[agent_session::ContextFile],
    memory: bool,
) -> AgentSession {
    if let Some(sid) = session_id {
        let sid = sid.trim();
        if !sid.is_empty() {
            // Not found means "start this session", not "start some other one":
            // the caller named it, so claim that name.
            let existing =
                sessions::find_session_path(sid).or_else(
                    || match sessions::create_session_with_id(sid, &config.model) {
                        Ok(path) => {
                            eprintln!("rupi: starting session {}", sid);
                            Some(path)
                        }
                        Err(e) => {
                            eprintln!("rupi: cannot create session '{}': {}", sid, e);
                            None
                        }
                    },
                );
            if let Some(path) = existing {
                eprintln!("rupi: using session {}", sid);
                match AgentSession::from_session(
                    config.clone(),
                    path,
                    cwd.to_string(),
                    skills.to_vec(),
                    context_files.to_vec(),
                    memory,
                )
                .await
                {
                    Ok(session) => return session,
                    Err(e) => eprintln!("rupi: failed to resume session: {}", e),
                }
            } else {
                eprintln!("rupi: session '{}' unavailable, starting fresh", sid);
            }
        }
    }
    AgentSession::from_config_with(
        config.clone(),
        cwd.to_string(),
        skills.to_vec(),
        context_files.to_vec(),
        memory,
    )
}

async fn run_rpc_mode(
    config: OpenAIConfig,
    skills: Vec<Skill>,
    context_files: Vec<agent_session::ContextFile>,
    session_id: Option<&str>,
) {
    let cwd = std::env::current_dir()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let session = resolve_session(&config, session_id, &cwd, &skills, &context_files, false).await;
    let handler = RpcHandler::new(session);

    let (output_tx, mut output_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let writer = tokio::spawn(async move {
        let mut out = stdout();
        loop {
            let line = tokio::select! {
                biased;
                _ = &mut shutdown_rx, if !output_rx.is_closed() => {
                    // Drain responses already queued at EOF without waiting for
                    // background prompts or loops to drop their sender clones.
                    output_rx.close();
                    output_rx.recv().await
                }
                line = output_rx.recv() => line,
            };
            let Some(line) = line else { break };
            if out.write_all(line.as_bytes()).await.is_err() || out.flush().await.is_err() {
                break;
            }
        }
    });

    let mut stdin_reader = BufReader::new(stdin());
    let mut line_buf = Vec::new();

    loop {
        line_buf.clear();
        // Frame the request before decoding it. An invalid UTF-8 line
        // is a malformed request, while an I/O error ends the stream.
        match stdin_reader.read_until(b'\n', &mut line_buf).await {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }

        let parsed = match std::str::from_utf8(&line_buf) {
            Ok(line) if line.trim().is_empty() => continue,
            Ok(line) => serde_json::from_str(line.trim()).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        let command: RpcCommand = match parsed {
            Ok(cmd) => cmd,
            Err(e) => {
                let error_resp = rupi::rpc::types::RpcResponse::error(
                    None,
                    "parse",
                    format!("Failed to parse command: {}", e),
                );
                let _ = output_tx.send(error_resp.to_json_line());
                continue;
            }
        };

        handler.handle(command, output_tx.clone()).await;
    }
    // Stdin reached EOF. Let the writer flush what is already queued.
    let _ = shutdown_tx.send(());
    let _ = writer.await;
}

async fn run_interactive_mode(
    config: OpenAIConfig,
    skills: Vec<Skill>,
    context_files: Vec<agent_session::ContextFile>,
    disable_yolo: bool,
    memory: bool,
    session_id: Option<&str>,
) {
    let cwd = std::env::current_dir()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let session =
        Arc::new(resolve_session(&config, session_id, &cwd, &skills, &context_files, memory).await);

    if disable_yolo {
        use std::io::Write;
        let approval: ApprovalFn = Arc::new(|tool_name: &str, args: &str| {
            let mut line = String::new();
            // Show the arguments in full, never eliding the middle.
            //
            // An earlier version trimmed to head plus tail to keep the prompt
            // readable. That is exactly the wrong shape for a gate: a padded
            // command hides its payload in the omitted middle while the visible
            // head and tail read as harmless, and the full string is what runs. A
            // long prompt is ugly; a short one that lies is a vulnerability.
            // Strip control bytes. The fused-command prompt receives the raw
            // command string, so an ESC sequence in it could erase the real line
            // and repaint a harmless-looking one above the y/N — the human then
            // approves something other than what they read.
            let shown: String = args
                .chars()
                .map(|c| {
                    if c == '\n' || c == '\t' || !c.is_control() {
                        c
                    } else {
                        '\u{fffd}'
                    }
                })
                .collect();
            let warning = if args.chars().count() > 2000 {
                "\n  [long input — decline if you cannot review all of it]"
            } else {
                ""
            };
            let prompt = format!(
                "\n[APPROVAL] Allow tool '{}'?\n  {}{}\n[y/N] ",
                tool_name, shown, warning
            );
            let _ = std::io::Write::write(&mut std::io::stdout(), prompt.as_bytes());
            let _ = std::io::stdout().flush();
            line.clear();
            match std::io::stdin().read_line(&mut line) {
                Ok(_) => {
                    line.trim().eq_ignore_ascii_case("y") || line.trim().eq_ignore_ascii_case("yes")
                }
                Err(_) => false,
            }
        });
        session.set_approval_fn(Some(approval)).await;
    }

    rupi::modes::interactive::run_interactive(session).await;
}

/// One prompt, printed to stdout, then exit.
///
/// The exit code is what a caller checks: zero and an answer on stdout, or a
/// reason on stderr and a non-zero code. A subagent that failed must not look
/// like one that had nothing to say.
async fn run_once_mode(
    config: OpenAIConfig,
    skills: Vec<Skill>,
    context_files: Vec<agent_session::ContextFile>,
    session_id: Option<&str>,
    message: &str,
) {
    if message.trim().is_empty() {
        eprintln!("rupi: --prompt needs a task to run");
        std::process::exit(2);
    }
    let cwd = std::env::current_dir()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let session =
        Arc::new(resolve_session(&config, session_id, &cwd, &skills, &context_files, false).await);
    match rupi::modes::once::run_once(session, message).await {
        Ok(answer) => {
            println!("{}", answer);
        }
        Err(e) => {
            eprintln!("rupi: {}", e);
            std::process::exit(1);
        }
    }
}

async fn run_raw_mode(
    config: OpenAIConfig,
    skills: Vec<Skill>,
    context_files: Vec<agent_session::ContextFile>,
    session_id: Option<&str>,
) {
    let cwd = std::env::current_dir()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let session =
        Arc::new(resolve_session(&config, session_id, &cwd, &skills, &context_files, false).await);
    rupi::modes::raw::run_raw(session).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_default_mode() {
        let cli = Cli::parse_from(["rupi"]);
        assert_eq!(cli.mode(), "interactive");
    }

    #[test]
    fn test_cli_rpc_mode() {
        let cli = Cli::parse_from(["rupi", "--rpc"]);
        assert_eq!(cli.mode(), "rpc");
    }

    #[test]
    fn test_cli_raw_mode() {
        let cli = Cli::parse_from(["rupi", "--raw"]);
        assert_eq!(cli.mode(), "raw");
    }
}
