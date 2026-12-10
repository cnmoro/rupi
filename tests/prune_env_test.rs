//! `--prune-sessions` does not travel to a process this agent starts.
//!
//! Deleting sessions is a decision about one machine's history, made on one
//! command line. Inherited, it is made again by every process a run starts, none
//! of which knows which session is live: `RUPI_PRUNE_SESSIONS=0` exported in a
//! shell profile had the first subagent delete the transcript of the run that
//! started it.
//!
//! One test, and its own binary. The test sets variables for the whole process,
//! which is sound only because nothing else runs beside it.

#[test]
fn the_flag_does_not_reach_a_process_this_agent_starts() {
    // Point the store somewhere disposable before anything can look at it.
    // `prune` below deletes what it finds, and what it must never find is the
    // real store of whoever is running the tests.
    let store = std::env::temp_dir().join(format!("rupi-prune-env-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&store);
    std::fs::create_dir_all(&store).unwrap();
    rupi::sessions::set_sessions_dir(store.clone());
    assert_eq!(rupi::sessions::sessions_dir().as_ref(), Some(&store));

    // Through clap, with the variable actually set. `FOO=` is how a shell
    // neutralizes an exported variable, and clap reads an empty environment
    // value as a value that is present: this used to refuse the whole command
    // line, so rupi exited without doing any work -- for the one variable the
    // documentation tells people to export.
    use clap::Parser;
    std::env::set_var(rupi::retention::ENV_VAR, "");
    assert_eq!(
        rupi::cli::Cli::try_parse_from(["rupi"])
            .ok()
            .map(|c| c.prune_sessions),
        Some(Some(rupi::cli::PruneAfter(None))),
        "an empty value refused the command line"
    );
    std::env::set_var(rupi::retention::ENV_VAR, "30");
    assert_eq!(
        rupi::cli::Cli::try_parse_from(["rupi"])
            .ok()
            .map(|c| c.prune_sessions),
        Some(Some(rupi::cli::PruneAfter(Some(30))))
    );
    std::env::set_var(rupi::retention::ENV_VAR, "soon");
    assert!(rupi::cli::Cli::try_parse_from(["rupi"]).is_err());

    std::env::set_var(rupi::retention::ENV_VAR, "0");
    assert!(std::env::var_os(rupi::retention::ENV_VAR).is_some());

    // Unmarked, this process prunes: the gate below is a gate, not a no-op.
    //
    // rupi is a harness people run rupi inside, so `cargo test` may itself be a
    // tool call. Asserting the negative case then fails for the right reason and
    // the wrong cause, which is why it is conditional and the positive case is
    // not.
    let already_an_agent = std::env::var_os(rupi::tools::SUBAGENT_VAR).is_some();
    if !already_an_agent {
        assert!(matches!(
            rupi::retention::prune(0, None),
            rupi::retention::Outcome::Swept(_)
        ));
    }

    // A child of the bash tool does not see the flag, and is marked as started
    // by an agent. Read out of the child, because the name has to be the one
    // clap reads and the removal has to actually happen.
    let probe = |command: &str| {
        rupi::tools::execute_tool(
            &rupi::tools::ToolCall {
                id: "probe".into(),
                name: "bash".into(),
                arguments: serde_json::json!({ "command": command }),
                raw_arguments: None,
            },
            &rupi::tools::ToolContext::new(),
        )
    };
    let seen = probe(&format!("echo \"[${}]\"", rupi::retention::ENV_VAR));
    assert!(
        seen.contains("[]"),
        "a child inherited {}: {}",
        rupi::retention::ENV_VAR,
        seen
    );
    let marked = probe("echo \"[$RUPI_SUBAGENT]\"");
    assert!(marked.contains("[1]"), "{}", marked);

    // Belt and braces for the stripped variable: a command that exports it by
    // hand still must not have the agent it starts delete its parent's session.
    std::env::set_var(rupi::tools::SUBAGENT_VAR, "1");
    assert_eq!(
        rupi::retention::prune(0, None),
        rupi::retention::Outcome::Subagent
    );

    let _ = std::fs::remove_dir_all(&store);
}
