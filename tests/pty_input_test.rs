//! The interactive mode driven through a real terminal.
//!
//! The other interactive tests pipe stdin, which is enough for most commands
//! and wrong for this one: with a pipe there is no line editor and no terminal,
//! so the two readers that share a terminal never contend. Every defect here
//! lives in that contention, and a pipe cannot see it.

#![cfg(unix)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

/// Answer every turn with one word.
fn serve(answer: &'static str) -> String {
    serve_after(answer, 0)
}

/// The same, holding the answer back so a turn is still running.
fn serve_after(answer: &'static str, hold_ms: u64) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        while let Ok((mut socket, _)) = listener.accept() {
            let mut buf = Vec::new();
            let head_end = loop {
                let mut chunk = [0u8; 4096];
                let Ok(read) = socket.read(&mut chunk) else {
                    return;
                };
                if read == 0 {
                    return;
                }
                buf.extend_from_slice(&chunk[..read]);
                if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break at + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let length: usize = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse().ok())
                .unwrap_or(0);
            while buf.len() < head_end + length {
                let mut chunk = [0u8; 4096];
                let Ok(read) = socket.read(&mut chunk) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..read]);
            }
            if hold_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(hold_ms));
            }
            let body = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
                 data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                 data: [DONE]\n\n",
                answer
            );
            let _ = socket.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                )
                .as_bytes(),
            );
            let _ = socket.flush();
        }
    });
    format!("http://127.0.0.1:{}/v1", port)
}

/// Start rupi on its own terminal and return the master side.
///
/// Built from `posix_openpt` rather than `forkpty`, which lives in libutil on
/// older glibc and would add a link flag for one test. The child does nothing
/// between `fork` and `execv` that is not safe to do there.
fn spawn_on_a_terminal(args: &[String]) -> (OwnedFd, libc::pid_t) {
    unsafe {
        let master = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        assert!(master >= 0, "no pseudo-terminal available");
        assert_eq!(libc::grantpt(master), 0);
        assert_eq!(libc::unlockpt(master), 0);
        // `ptsname` answers from one static buffer shared by every thread, so
        // two tests running at once are handed the same terminal and their
        // output interleaves.
        let mut name = [0 as libc::c_char; 128];
        assert_eq!(
            libc::ptsname_r(master, name.as_mut_ptr(), name.len()),
            0,
            "could not name the pseudo-terminal"
        );
        let slave_path = std::ffi::CStr::from_ptr(name.as_ptr()).to_owned();

        let program = std::ffi::CString::new(env!("CARGO_BIN_EXE_rupi")).unwrap();
        let argv: Vec<std::ffi::CString> = std::iter::once(program.clone())
            .chain(
                args.iter()
                    .map(|a| std::ffi::CString::new(a.as_str()).unwrap()),
            )
            .collect();
        let mut argv_ptrs: Vec<*const libc::c_char> = argv.iter().map(|a| a.as_ptr()).collect();
        argv_ptrs.push(std::ptr::null());
        let term = std::ffi::CString::new("TERM=xterm-256color").unwrap();
        let mut envp: Vec<*const libc::c_char> = vec![term.as_ptr()];
        let home = std::ffi::CString::new(format!(
            "HOME={}",
            std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())
        ))
        .unwrap();
        envp.push(home.as_ptr());
        envp.push(std::ptr::null());

        let pid = libc::fork();
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            libc::setsid();
            let slave = libc::open(slave_path.as_ptr(), libc::O_RDWR);
            libc::ioctl(slave, libc::TIOCSCTTY, 0);
            libc::dup2(slave, 0);
            libc::dup2(slave, 1);
            libc::dup2(slave, 2);
            if slave > 2 {
                libc::close(slave);
            }
            libc::close(master);
            libc::execve(program.as_ptr(), argv_ptrs.as_ptr(), envp.as_ptr());
            libc::_exit(127);
        }
        (OwnedFd::from_raw_fd(master), pid)
    }
}

/// Read whatever the terminal has, for up to `ms`.
fn read_for(fd: &OwnedFd, out: &mut String, ms: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(ms);
    while std::time::Instant::now() < deadline {
        let mut poll = libc::pollfd {
            fd: fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut poll, 1, 5) };
        if ready <= 0 {
            continue;
        }
        let mut chunk = [0u8; 8192];
        let read = unsafe {
            libc::read(
                fd.as_raw_fd(),
                chunk.as_mut_ptr() as *mut libc::c_void,
                chunk.len(),
            )
        };
        if read <= 0 {
            break;
        }
        out.push_str(&String::from_utf8_lossy(&chunk[..read as usize]));
    }
}

fn write_line(fd: &OwnedFd, line: &str) {
    let bytes = format!("{}\n", line);
    unsafe {
        libc::write(
            fd.as_raw_fd(),
            bytes.as_ptr() as *const libc::c_void,
            bytes.len(),
        )
    };
}

/// Type `prompt`, then `command` the moment the answer appears, and report
/// everything the terminal showed.
fn type_at_the_answer(answer: &'static str, command: &str, name: &str) -> String {
    let base_url = serve(answer);
    let dir = std::env::temp_dir().join(format!("rupi-pty-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let args: Vec<String> = vec![
        "--sessions-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--base-url".into(),
        base_url,
        "--api-key".into(),
        "k".into(),
        "--model".into(),
        "m".into(),
    ];
    let (master, pid) = spawn_on_a_terminal(&args);

    let mut seen = String::new();
    read_for(&master, &mut seen, 2000);
    write_line(&master, "say something");
    // Until the answer is on screen. That is the moment a person types, and the
    // turn is not marked done yet.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !seen.contains(answer) && std::time::Instant::now() < deadline {
        read_for(&master, &mut seen, 5);
    }
    write_line(&master, command);
    read_for(&master, &mut seen, 4000);
    write_line(&master, "/exit");
    read_for(&master, &mut seen, 1500);

    unsafe {
        libc::kill(pid, libc::SIGKILL);
        let mut status = 0;
        libc::waitpid(pid, &mut status, 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
    seen
}

#[test]
fn a_command_typed_the_instant_the_answer_lands_runs_as_a_command() {
    // Three defects met here, and all three needed a terminal to see.
    //
    // The reader read a byte at a time and only made a line at the newline, so
    // stopping mid-line threw away what it held: `/thinking` arrived as `/thin`
    // with `king` left at the prompt. A line that did survive was queued as a
    // follow-up prompt and sent to the model, which answered *about* thinking.
    // And the channel was read before the reader had finished, so a line that
    // was neither split nor queued landed nowhere.
    //
    // Measured against the published v0.24.1 on this path: a command typed at
    // that moment ran as a command once in fifteen tries.
    let seen = type_at_the_answer("pronto", "/thinking", "instant");
    let after = seen.split("pronto").last().unwrap_or("").to_string();

    assert!(
        after.contains("Reasoning effort:") && after.contains("Levels:"),
        "the command did not run as a command:\n{:?}",
        seen
    );
    assert!(
        !after.contains("[queued]"),
        "the command was sent to the model as a follow-up prompt:\n{:?}",
        seen
    );
    // Whole in the echo. Split, it read `/thin` then `king` on the next line.
    assert!(
        seen.contains("/thinking"),
        "the line was split between the two readers:\n{:?}",
        seen
    );
}

/// Type a line while the turn is still running, and report what the terminal
/// showed.
fn type_during_the_turn(command: &str, name: &str) -> String {
    let base_url = serve_after("pronto", 3000);
    let dir = std::env::temp_dir().join(format!("rupi-pty-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let args: Vec<String> = vec![
        "--sessions-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--base-url".into(),
        base_url,
        "--api-key".into(),
        "k".into(),
        "--model".into(),
        "m".into(),
    ];
    let (master, pid) = spawn_on_a_terminal(&args);

    let mut seen = String::new();
    read_for(&master, &mut seen, 2000);
    write_line(&master, "say something");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !seen.contains("[running...]") && std::time::Instant::now() < deadline {
        read_for(&master, &mut seen, 5);
    }
    // Well inside the turn: the answer is still three seconds away.
    std::thread::sleep(std::time::Duration::from_millis(600));
    write_line(&master, command);
    read_for(&master, &mut seen, 6000);
    write_line(&master, "/exit");
    read_for(&master, &mut seen, 1500);

    unsafe {
        libc::kill(pid, libc::SIGKILL);
        let mut status = 0;
        libc::waitpid(pid, &mut status, 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
    seen
}

#[test]
fn a_whole_line_typed_during_a_turn_reaches_the_reader() {
    // It did not, for any line that arrived in one piece.
    //
    // The reader waited on `poll` and then read through `std::io::Stdin`, which
    // buffers: the read pulled every byte the kernel held into its own buffer
    // and returned one. `poll` then reported nothing to read, and the rest of
    // the line stayed in that buffer until the reader was dropped. Typing key
    // by key hid it, because each key is its own delivery. A paste, or a
    // terminal driven by a program - which is every browser terminal - lost
    // everything after the first byte, so mid-turn steering never worked there.
    let seen = type_during_the_turn("hello there", "midturn-text");
    assert!(
        seen.contains("[queued]"),
        "the line never reached the reader:\n{:?}",
        seen
    );
}

#[test]
fn a_command_typed_during_a_turn_is_a_command_and_not_a_prompt() {
    // A slash command is an instruction to rupi. Queued as a follow-up it was
    // sent to the model, which answered *about* thinking instead of reporting
    // the level.
    let seen = type_during_the_turn("/thinking", "midturn-command");
    assert!(
        seen.contains("Reasoning effort:"),
        "the command did not run:\n{:?}",
        seen
    );
    assert!(
        !seen.contains("[queued]"),
        "the command was sent to the model as a follow-up prompt:\n{:?}",
        seen
    );
}

#[test]
fn double_escape_cancels_while_the_model_is_still_thinking() {
    // The banner offers Double-Esc as the way to cancel, and it did nothing.
    //
    // Two faults, both only visible on a terminal. The reader put the terminal
    // in canonical mode, where the kernel holds every byte until the line ends,
    // so an Escape — which ends no line — never arrived. And the turn's loop
    // waited on the model alone, so even an Escape that did arrive sat unread
    // until the model sent something. A model that thinks for ten seconds sends
    // nothing for ten seconds, which is exactly when a person cancels.
    let base_url = serve_after("pronto", 3000);
    let dir = std::env::temp_dir().join(format!("rupi-pty-esc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let args: Vec<String> = vec![
        "--sessions-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--base-url".into(),
        base_url,
        "--api-key".into(),
        "k".into(),
        "--model".into(),
        "m".into(),
    ];
    let (master, pid) = spawn_on_a_terminal(&args);

    let mut seen = String::new();
    read_for(&master, &mut seen, 2000);
    write_line(&master, "say something");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !seen.contains("[running...]") && std::time::Instant::now() < deadline {
        read_for(&master, &mut seen, 5);
    }
    std::thread::sleep(std::time::Duration::from_millis(400));
    // Two Escapes, far enough apart to be two presses and near enough to be
    // one gesture.
    unsafe {
        let esc = [0x1bu8];
        libc::write(master.as_raw_fd(), esc.as_ptr() as *const libc::c_void, 1);
    }
    std::thread::sleep(std::time::Duration::from_millis(200));
    unsafe {
        let esc = [0x1bu8];
        libc::write(master.as_raw_fd(), esc.as_ptr() as *const libc::c_void, 1);
    }
    read_for(&master, &mut seen, 3000);

    unsafe {
        libc::kill(pid, libc::SIGKILL);
        let mut status = 0;
        libc::waitpid(pid, &mut status, 0);
    }
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        seen.contains("[loop cancelled]"),
        "Double-Esc did not cancel:\n{:?}",
        seen
    );
    // And it cancelled while the turn was running, not after it ended.
    assert!(
        !seen.contains("pronto"),
        "the cancel only landed after the answer arrived:\n{:?}",
        seen
    );
}

#[test]
fn double_escape_cancels_when_both_presses_arrive_at_once() {
    // The same gesture, delivered the way a program delivers it.
    //
    // A person's two presses are a tenth of a second apart and each is its own
    // write. A browser terminal, a paste, or anything scripted sends both bytes
    // in one write — and then reading one byte past the first Escape, to find
    // out what sort of sequence it begins, read the second Escape and threw it
    // away. Cancelling worked at 135ms between presses and did nothing at zero,
    // which is not a property anyone would guess from the banner.
    let base_url = serve_after("pronto", 3000);
    let dir = std::env::temp_dir().join(format!("rupi-pty-escburst-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let args: Vec<String> = vec![
        "--sessions-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--base-url".into(),
        base_url,
        "--api-key".into(),
        "k".into(),
        "--model".into(),
        "m".into(),
    ];
    let (master, pid) = spawn_on_a_terminal(&args);

    let mut seen = String::new();
    read_for(&master, &mut seen, 2000);
    write_line(&master, "say something");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !seen.contains("[running...]") && std::time::Instant::now() < deadline {
        read_for(&master, &mut seen, 5);
    }
    std::thread::sleep(std::time::Duration::from_millis(400));
    // Both Escapes in one write. No gap at all.
    unsafe {
        let two = [0x1bu8, 0x1bu8];
        libc::write(master.as_raw_fd(), two.as_ptr() as *const libc::c_void, 2);
    }
    read_for(&master, &mut seen, 3000);

    unsafe {
        libc::kill(pid, libc::SIGKILL);
        let mut status = 0;
        libc::waitpid(pid, &mut status, 0);
    }
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        seen.contains("[loop cancelled]"),
        "Double-Esc in one write did not cancel:\n{:?}",
        seen
    );
    assert!(
        !seen.contains("pronto"),
        "the cancel only landed after the answer arrived:\n{:?}",
        seen
    );
}
