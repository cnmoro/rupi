use std::io::Write;

/// A special string sent through the stdin channel when double-Esc is detected.
pub const CANCEL_LOOP_SIG: &str = "\x1b\x1b";

/// A special string sent when Ctrl+D (EOF) is pressed.
pub const EOF_SIG: &str = "\x04";

/// Read a line from the terminal with full readline editing.
/// Uses rustyline for proper handling of arrows, home, end, etc.
/// Returns `None` on EOF/Ctrl+D.
pub fn read_line_edited(prompt: &str) -> Option<String> {
    use rustyline::{Cmd, DefaultEditor, KeyCode, KeyEvent, Modifiers};

    let config = rustyline::config::Builder::new().build();
    let mut rl = match DefaultEditor::with_config(config) {
        Ok(rl) => rl,
        Err(_) => return None,
    };
    // Bind Alt+Enter to insert a newline
    rl.bind_sequence(KeyEvent(KeyCode::Enter, Modifiers::ALT), Cmd::Newline);

    match rl.readline(prompt) {
        // An empty line is a line, not an end of input.
        //
        // Answering `None` here put it through the same door as Ctrl+D, and a
        // stray Enter at the prompt ended the session. On a terminal someone
        // drives through a browser that reads as the page dropping them.
        Ok(line) => Some(line),
        Err(rustyline::error::ReadlineError::Eof) => None,
        Err(rustyline::error::ReadlineError::Interrupted) => None,
        Err(_) => None,
    }
}

/// Spawn a temporary stdin reader for the duration of streaming.
/// Reads bytes one at a time, sends complete lines through the channel,
/// and detects double-Esc for loop cancellation.
/// Read lines from the terminal while a turn runs.
///
/// The handle is returned so a caller can wait for the thread to leave before
/// reading the channel: `stop` only asks it to finish, and a line it was in the
/// middle of arrives after that. Draining without waiting finds the channel
/// empty and the line lands nowhere.
pub fn spawn_streaming_reader(
    tx: tokio::sync::mpsc::UnboundedSender<String>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        // Restored when this thread leaves, whichever way it leaves.
        #[cfg(unix)]
        let _terminal = TerminalMode::byte_at_a_time();
        let stdin = std::io::stdin();
        let mut buf: Vec<u8> = Vec::new();
        let mut last_esc = std::time::Instant::now();
        let mut esc_count = 0;
        // A byte already read but not yet acted on.
        //
        // Reading the rest of an escape sequence means reading one byte past the
        // Escape to find out what sort of sequence it is. When that byte is
        // another Escape it belongs to nobody but the next pass of this loop, and
        // swallowing it is what stopped Double-Esc from cancelling whenever both
        // presses arrived in one write — a browser terminal, a paste, anything
        // that is not a person's fingers. Measured: two Escapes 135ms apart
        // cancelled, the same two in one write did nothing.
        //
        // Taken before the poll, never after. A byte already in hand is not a
        // reason to wait for another one, and taking it after the read would
        // have thrown the freshly read byte away.
        let mut pending: Option<u8> = None;

        // Set once `stop` is seen with a line still being typed.
        let mut finishing: Option<std::time::Instant> = None;

        loop {
            if stop.load(std::sync::atomic::Ordering::SeqCst) {
                // Never stop in the middle of a line.
                //
                // The bytes arrive one at a time and only become a line at the
                // newline, so breaking here threw away whatever was already
                // buffered and handed the remainder to the line editor. A
                // person typing `/thinking` as the answer appeared got `/thin`
                // dropped and `king` left at the prompt. Finish the line, send
                // it, then go.
                if buf.is_empty() {
                    break;
                }
                let since = *finishing.get_or_insert_with(std::time::Instant::now);
                // Bounded: if the typing stopped mid-word there is no line
                // coming, and holding stdin any longer means fighting the line
                // editor for the next keystroke.
                if since.elapsed() > std::time::Duration::from_millis(1500) {
                    break;
                }
            }
            // Wait with a timeout rather than blocking in `read`.
            //
            // Checking `stop` before a blocking read only looks right. When the
            // turn ended, this thread was already inside `read`, waiting on a
            // byte that had not been typed yet. It woke on the next line the
            // user typed, ate it, and sent it on as a follow-up prompt — so
            // every slash command typed right after a turn was swallowed and
            // handed to the model instead of being run. `/thinking` came back
            // as an answer about thinking.
            //
            // Windows keeps the blocking read: there is no poll on a console
            // handle, and that platform has no fix here worth the risk of
            // breaking its build.
            #[cfg(unix)]
            if pending.is_none() {
                use std::os::fd::AsRawFd;
                let mut fds = libc::pollfd {
                    fd: std::io::stdin().as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // 50 ms: short enough that the thread goes away promptly, long
                // enough not to spin.
                let ready = unsafe { libc::poll(&mut fds, 1, 50) };
                if ready == 0 {
                    continue;
                }
                if ready < 0 {
                    let last = std::io::Error::last_os_error();
                    if last.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break;
                }
            }
            let b = match pending.take() {
                Some(held) => held,
                None => {
                    let mut byte = [0u8; 1];
                    match read_terminal_byte(&mut byte) {
                        Ok(0) => {
                            let _ = tx.send(EOF_SIG.to_string());
                            break;
                        }
                        Err(_) => break,
                        Ok(_) => byte[0],
                    }
                }
            };
            match b {
                0x1b => {
                    let now = std::time::Instant::now();
                    if now.duration_since(last_esc) < std::time::Duration::from_millis(500)
                        && esc_count >= 1
                    {
                        let _ = tx.send(CANCEL_LOOP_SIG.to_string());
                        esc_count = 0;
                        buf.clear();
                        continue;
                    }
                    esc_count += 1;
                    last_esc = now;
                    // Whatever it read and could not use comes back
                    // here instead of being dropped.
                    pending = read_escape_seq(&stdin).unwrap_or(None);
                }
                b'\n' | b'\r' => {
                    if !buf.is_empty() {
                        let line = String::from_utf8_lossy(&buf).trim().to_string();
                        if !line.is_empty() {
                            let _ = tx.send(line);
                        }
                    }
                    buf.clear();
                    esc_count = 0;
                    // The line is whole and sent. If the turn ended
                    // while it was being typed, this is the moment to
                    // leave.
                    if stop.load(std::sync::atomic::Ordering::SeqCst) {
                        break;
                    }
                }
                0x04 => {
                    let _ = tx.send(EOF_SIG.to_string());
                    buf.clear();
                }
                0x7f | 0x08 => {
                    buf.pop();
                    // Erase the character on screen (terminal might be in raw mode)
                    let _ = std::io::stdout().write_all(b"\x08 \x08");
                    let _ = std::io::stdout().flush();
                    esc_count = 0;
                }
                _ => {
                    buf.push(b);
                    esc_count = 0;
                }
            }
        }
    })
}

/// Hold the terminal in the mode the reader is written for, and give back the
/// mode that was there before.
///
/// The reader takes one byte at a time: it counts Escapes, parses arrow keys
/// and erases on Backspace itself. All of that needs the terminal to hand over
/// each byte as it arrives. The old code did the opposite and turned canonical
/// mode on, where the kernel holds every byte until the line ends — so a key
/// that is not part of a line never arrived at all, and Double-Esc, which the
/// banner offers as the way to cancel, could not work.
#[cfg(unix)]
struct TerminalMode {
    fd: libc::c_int,
    previous: Option<libc::termios>,
}

#[cfg(unix)]
impl TerminalMode {
    fn byte_at_a_time() -> Self {
        use std::os::unix::io::AsRawFd;
        let fd = std::io::stdin().as_raw_fd();
        let mut before: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut before) } != 0 {
            // Not a terminal. Reading still works; there is no mode to set.
            return Self { fd, previous: None };
        }
        let mut now = before;
        now.c_lflag &= !(libc::ICANON | libc::ECHOCTL);
        now.c_lflag |= libc::ECHO | libc::ISIG;
        now.c_iflag |= libc::BRKINT | libc::ICRNL | libc::IXON;
        now.c_oflag |= libc::OPOST | libc::ONLCR;
        // One byte is enough to return, and never wait for a second.
        now.c_cc[libc::VMIN] = 1;
        now.c_cc[libc::VTIME] = 0;
        let _ = unsafe { libc::tcsetattr(fd, libc::TCSANOW, &now) };
        Self {
            fd,
            previous: Some(before),
        }
    }
}

#[cfg(unix)]
impl Drop for TerminalMode {
    fn drop(&mut self) {
        if let Some(before) = self.previous {
            let _ = unsafe { libc::tcsetattr(self.fd, libc::TCSANOW, &before) };
        }
    }
}

/// Read one byte straight from the terminal.
///
/// Not through `std::io::Stdin`, which buffers. Paired with `poll`, that buffer
/// loses input: `read` pulls every byte the kernel has into its own buffer and
/// returns one of them, so `poll` then reports nothing to read and the rest of
/// the line is never handed on. A line typed one key at a time survives, since
/// each key is its own delivery — a line that arrives at once, from a paste or
/// from a terminal driven by a program, loses everything after its first byte.
/// That is the whole line in a browser terminal.
#[cfg(unix)]
fn read_terminal_byte(byte: &mut [u8; 1]) -> std::io::Result<usize> {
    let read = unsafe { libc::read(0, byte.as_mut_ptr() as *mut libc::c_void, 1) };
    if read < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(read as usize)
}

#[cfg(not(unix))]
fn read_terminal_byte(byte: &mut [u8; 1]) -> std::io::Result<usize> {
    use std::io::Read;
    std::io::stdin().read(byte)
}

/// Wait up to `ms` for a byte to be there. False means nothing came.
#[cfg(unix)]
fn a_byte_is_waiting(ms: libc::c_int) -> bool {
    let mut fds = libc::pollfd {
        fd: 0,
        events: libc::POLLIN,
        revents: 0,
    };
    unsafe { libc::poll(&mut fds, 1, ms) > 0 }
}

/// Read the rest of an escape sequence, and give back what was not part of it.
///
/// `Some(byte)` is a byte read here that starts something else. Only an Escape
/// comes back: it is the second press of Double-Esc, and reading it to find out
/// what followed the first press is not the same as consuming it. Waiting for a
/// gap instead of handing it back is what made cancelling depend on how fast the
/// two presses arrived — a person's two presses are 135ms apart and worked, a
/// terminal driven by a program sends both in one write and nothing happened.
fn read_escape_seq(_stdin: &std::io::Stdin) -> std::io::Result<Option<u8>> {
    let mut byte = [0u8; 1];
    // The rest of an escape sequence follows at once. Waiting any longer than
    // that would eat the next key — a second Escape, which is how the loop is
    // cancelled.
    #[cfg(unix)]
    {
        if !a_byte_is_waiting(60) || read_terminal_byte(&mut byte)? == 0 {
            return Ok(None);
        }
        if byte[0] == 0x1b {
            return Ok(Some(byte[0]));
        }
        match byte[0] {
            b'[' => loop {
                if !a_byte_is_waiting(60) || read_terminal_byte(&mut byte)? == 0 {
                    break;
                }
                if byte[0] >= 0x40 && byte[0] <= 0x7e {
                    break;
                }
            },
            b'O' if a_byte_is_waiting(60) => {
                let _ = read_terminal_byte(&mut byte)?;
            }
            _ => {}
        }
    }
    #[cfg(not(unix))]
    {
        use std::io::Read;
        let mut handle = _stdin.lock();
        handle.read_exact(&mut byte)?;
        if byte[0] == 0x1b {
            return Ok(Some(byte[0]));
        }
        match byte[0] {
            b'[' => loop {
                handle.read_exact(&mut byte)?;
                if byte[0] >= 0x40 && byte[0] <= 0x7e {
                    break;
                }
            },
            b'O' => {
                handle.read_exact(&mut byte)?;
            }
            _ => {}
        }
    }
    Ok(None)
}
