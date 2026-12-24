# rupi

A Rust coding agent that borrows concepts from [pi](https://pi.dev/), [little-coder](https://github.com/itayinbarr/little-coder), [RTK](https://github.com/rtk-ai/rtk), and [semble](https://github.com/MinishLab/semble). A single ~28MB binary. No npm install, no pip install, no node_modules, no Python runtime, no JVM. Download it and run it.

**This project targets headless use.** rupi is built to be driven by another program over a JSONL protocol on stdin and stdout, not typed at by a person in a terminal. Every design decision answers to that: one `agent_end` per prompt so a caller always knows when a turn is over, a session id the caller chooses and can resume, events for every step of a turn, and refusals that are reported as errors instead of silently changing what the agent does.

An interactive terminal mode exists, and it works, but it is there to debug the engine by hand. It is not the audience. See **Modes** below, and **Calling via code** for a Python, Node.js or Java client.

Output compression: bash command output is automatically filtered to reduce token consumption. Git status/diff/log/add/commit/push, cargo test/build/check, ls, find — each has a specialized filter that strips noise and keeps only what the agent needs. Generic fallback handles ANSI stripping, deduplication, and line capping. Typical savings: 60-90% on common dev commands.

## Setup

```json
// ~/.config/rupi.json — standard OpenAI-compatible provider
{
  "base_url": "https://openrouter.ai/api/v1",
  "api_key": "sk-or-...",
  "model_tag": "mistralai/mistral-small-2603"
}
```

All values can be overridden via CLI flags (`--base-url`, `--api-key`, `--model`, `--context-window`, `--timeout`, `--memory`, `--disable-yolo`, `--session`, `--sessions-dir`, `--bash-timeout-max`, `--bash-timeout-default`, `--bash-hard-timeout`, `--no-context-meter`, `--list-sessions`, `--anthropic`, `--thinking`, `--list-models`), and each also reads a `RUPI_*` environment variable (`RUPI_BASE_URL`, `RUPI_API_KEY`, `RUPI_MODEL`, `RUPI_SESSIONS_DIR`, `RUPI_BASH_TIMEOUT_MAX`, `RUPI_BASH_TIMEOUT_DEFAULT`, `RUPI_BASH_HARD_TIMEOUT`, `RUPI_NO_CONTEXT_METER`).

The config file is optional when `--base-url`, `--api-key` and `--model` are all supplied — useful when running rupi somewhere without a writable `$HOME`.

Two more variables change what an OpenAI-compatible request carries. Neither has a flag.

- `RUPI_ONE_OFF_MAX_TOKENS`: rupi sends no `max_tokens` on an OpenAI-compatible request, so the provider's own ceiling applies and a model's reasoning is never cut short by rupi. That includes the non-streaming calls: the compaction summary, side questions and the goal check. Up to 0.26.1 those calls sent a `max_tokens` sized from the context window (between 4096 and 32768). Set `RUPI_ONE_OFF_MAX_TOKENS=auto` to get that budget back, or a number to send that number. The native Anthropic API requires `max_tokens`, so the Anthropic provider still sends it.
- `RUPI_STREAM_USAGE`: a streamed request to `openrouter.ai` asks for usage and cost with `stream_options: {"include_usage": true}` and `usage: {"include": true}`, and one to `api.openai.com` with `stream_options` alone. Other hosts get neither, because a strict server can reject a field it does not know. `RUPI_STREAM_USAGE=1` sends `stream_options` to any host, and `RUPI_STREAM_USAGE=0` sends it to none.

### Anthropic

Anthropic's own API is a different protocol, not an OpenAI-compatible endpoint on
another host: the system prompt is a top-level field, tools declare an
`input_schema`, a tool call and its result are content blocks, `max_tokens` is
required, and the stream is typed events. Rupi speaks it natively.

```json
// ~/.config/rupi.json
{
  "anthropic": true,
  "api_key": "sk-ant-..."
}
```

`base_url` defaults to `https://api.anthropic.com/v1` and `model_tag` to
`claude-opus-5-5`; name either to override it. With no `api_key` in the file,
`ANTHROPIC_API_KEY` from the environment is used. A base URL on
`api.anthropic.com` selects this protocol on its own, and `--anthropic` selects
it for a proxy of your own that speaks it on another host.

`/thinking` maps onto Anthropic's effort levels. `off` leaves the field out of
the request rather than sending `disabled`, which current models refuse.

### Opencode (zero-config alternative)

Opencode v2 no longer hands out a static key to paste. It signs in through a
device-code flow and keeps a rotating token. Rupi does that sign-in itself:

```
./rupi --opencode-login
```

It prints a URL and a code, waits for you to approve the page, and stores the
account in `~/.config/rupi/opencode-auth.json`, readable only by its owner. Then
turn on opencode mode:

```json
// ~/.config/rupi.json
{
  "opencode": true
}
```

Rupi holds its own refresh token, so it renews the access token on its own, a
minute before the stored expiry. The renewed pair is written before it is used:
a refresh rotates the refresh token, and losing the answer leaves the account
signed in on the server and unreachable here.

```
./rupi --opencode-status    # which account rupi would use, and for how long
./rupi --opencode-logout    # revoke the token, then forget it
./rupi --opencode-login --opencode-server https://example.com/console
```

Without its own sign-in, rupi borrows the account opencode is signed in to, read
through `opencode auth export` at startup. Rupi never refreshes that one: two
programs taking turns with one rotating refresh token is how both end up logged
out. Opencode refreshes its own on its own schedule.

An explicit key still works, for a key issued in the OpenCode Console:

```json
{
  "opencode_api_key": "oc_..."
}
```

`OPENCODE_API_KEY` in the environment works too, and a key named anywhere wins
over the signed-in account.

Two gateways, both OpenAI-compatible, **billed to different places**:

- **Opencode Go** — `https://opencode.ai/inference/go/openai/v1`. Billed to an
  OpenCode Go subscription.
- **Opencode** — `https://opencode.ai/inference/openai/v1`. Billed to the account
  balance, and answers `402` when that balance is empty. Free models carry a
  `-free` suffix and a usage limit.

Which one serves an account is the account's business, not a preference, so rupi
asks the Console at sign-in and sends requests to the one that will bill them.
`--opencode-status` says which. Name `--opencode-provider opencode` or
`opencode-go` to override, and `--list-opencode-models` follows the same choice
so the list cannot name models the gateway refuses.

A subscription starts and ends without the token changing, so rupi asks again
when it renews the token and whenever you run `--opencode-status`.

The older `zen` URLs are retired. A config that still names `"opencode_provider":
"zen"` is served by the ordinary gateway instead of being refused.

For opencode.ai endpoints rupi sends a `rupi/<version>` User-Agent and an
`x-opencode-session` header (one stable id per run; set `RUPI_SESSION_ID` to
choose it), which the Go plan requires.

Default model is `deepseek-v4.1-flash`, which both gateways serve. Override with
`--model` or set `model_tag` in config.

List available models with:

```
./rupi --list-opencode-models
./rupi --list-opencode-models --opencode-provider opencode-go
```

The list is fetched from `https://models.dev/api.json` (same source opencode
uses), with a bundled snapshot as fallback. That catalog runs ahead of the
gateway: a model it lists can answer `400 Model is unavailable`. The gateway's
own `/models` is the authoritative list.

## Modes

RPC is the mode the project is built around. One-shot mode answers a single prompt on stdout. Raw mode is the same event stream with keyboard input. Interactive mode is a convenience for driving the engine by hand. For working code that speaks the protocol, see **Calling via code** below.

`rupi --opencode-status` reports the account, and answers through its exit
code: **0** when there is a usable credential, **1** when there is none. A
caller that has to decide — a script, an installer, a page that offers a
sign-in button — reads the code rather than parsing a sentence that may be
reworded.

### RPC — `./rupi --rpc` (the mode this project is for)

JSONL protocol over stdin and stdout. Send one JSON command per line on stdin, read one JSON event per line on stdout. This is how rupi is meant to run: a parent program owns the session, decides what to prompt, and reacts to the events.

```json
{"type":"prompt","id":"1","message":"hello"}
{"id":"1","type":"response","command":"prompt","success":true}
{"type":"message_update","assistant_message_event":{"type":"text_delta","delta":"Hello"},"timestamp":...}
...
```

Events: `generation_id`, `agent_start`, `turn_start`, `message_start`, `message_update`, `message_end`, `turn_end`, `agent_end`, `tool_execution_start`, `tool_execution_update`, `tool_execution_end`.

Every `message_end` for a model call carries `usage` for that call, with `cost` when the provider reports a price (OpenRouter does). That includes a call that ended in tool calls, which up to 0.26.1 never carried its cost. `agent_end` carries `usage` too: the sum of every `message_end` in the run, with `cost.total_cost` when at least one call reported a price. A run with no usage leaves `agent_end` as it was, with no `usage` field:

```json
{"type":"agent_end","timestamp":...,"usage":{"input":13107,"output":145,"total_tokens":13252,"cost":{"prompt_cost":0.00097,"completion_cost":0.0,"total_cost":0.00097}}}
```

Three of those commands and one of those events exist for a caller that is watching rather than typing:

- `tool_execution_update` carries a running command's output as it arrives, on `stdout` or `stderr`. A build says what it is doing for minutes before it finishes, and without this a long command and a hung one looked the same. Up to 256 KiB per stream reaches the event stream; the whole output still reaches the tool result.
- `abort_bash` stops the command that is running and lets the turn continue. `abort` ends the whole run, which is the wrong answer to "this build is stuck": the command returns its cancellation notice as its result, and the model carries on from there.
- `clear_queue` drops every queued steer and follow-up, and reports how many went. A caller that queued a message and changed its mind had no way to withdraw it, so the message waited and then redirected a turn that had moved on.
- `get_transcript` returns every message the record holds, including what compaction replaced. `get_messages` returns the context, which is what the next request carries.

Commands: `ping`, `prompt`, `steer`, `follow_up`, `abort`, `abort_bash`, `clear_queue`, `new_session`, `get_state`, `set_model`, `cycle_model`, `get_available_models`, `set_thinking_level`, `cycle_thinking_level`, `compact`, `set_auto_compaction`, `get_messages`, `get_transcript`, `list_sessions`, `set_loop`, `stop_loop`. Every command takes an optional `id`, and the `response` line for that command carries it back with `success`. A command that is refused answers with `success: false` and a reason.

**Steer / follow-up in RPC**: add `"streamingBehavior"` to the prompt command:

```json
{"type":"prompt","id":"2","message":"fix the indentation","streamingBehavior":"steer"}
{"type":"prompt","id":"3","message":"add error handling","streamingBehavior":"followUp"}
```

- `"steer"` — interrupts the current generation immediately, like `/steer` in interactive.
- `"followUp"` — queues the message; the agent processes it after the current turn finishes.

**Loop mode in RPC** — start and stop with `SetLoop` and `StopLoop`:

```json
{"type":"set_loop","id":"1","message":"review this file"}
{"type":"stop_loop","id":"2"}
```

A steer redirects the loop rather than ending it: the round it interrupts is cancelled, the new instruction opens the next round, and the loop keeps cycling. A loop that stops for any other reason is cleared, so it is never reported as running when it will not run again.

While a loop runs, a plain `prompt` is refused with an error that says to send `stop_loop` first. Such a prompt used to be swallowed into the loop's own turn, where it produced no `agent_end` of its own and left a caller waiting for one forever. A `prompt` that names a `streamingBehavior` is a steer or a follow-up, and those still go through: interjecting in a running turn is what they are for.

### One shot — `./rupi -p "<task>"`

Runs one prompt to completion, prints the agent's final answer to stdout, and exits. Nothing else reaches stdout, so the answer can be read straight out of a pipe:

```sh
./rupi -p "list every file that calls run_tool_loop, and say what each call does"
```

Exit code 0 with the answer on stdout, or a non-zero code with the reason on stderr: 1 for a run that produced no answer, 2 for an empty prompt, 3 when the live-agent limit refused the start. A run that fails never prints an answer, so a caller cannot mistake a failure for an empty report, and a turn that did not finish — a stream that went silent, one the provider cut off, a token limit, a cancellation — fails rather than printing the fragment it had. Progress and errors from the agent and its tools go to stderr.

A prompt given this way starts a fresh session unless `--session <id>` names one.

This is also how one agent starts another. See **Subagents** below.

### Semantic search — `./rupi --search-code "<query>"`

Runs the semantic code search and prints the result. It needs no provider, no API key and no session.

This is the one tool with no equivalent in a shell, so exposing it lets a script the agent writes compose it with `grep`, `jq` and the rest. That is the useful half of Pi's codemode without a JavaScript engine in the binary: the shell is already the scripting layer, and rupi already runs tool calls concurrently.

### Tool host — `./rupi --tool-daemon`

Runs tool calls for an agent in another process. One JSON object per line in, one per line out, on stdin and stdout:

```json
{"id":"1","name":"read","arguments":{"file_path":"src/main.rs"}}
{"id":"1","result":"...the file..."}
```

A local agent sends its tools there with `--tool-command`:

```sh
./rupi --tool-command "ssh build-box rupi --tool-daemon"
./rupi --tool-command "docker exec -i work rupi --tool-daemon"
```

The conversation, the provider and the credentials stay local. Only tool calls cross. rupi owns no transport: the command is yours, so anything that gives a pipe works, and there is no SSH logic, key handling or deployment in the binary.

`todo_write` and `goal` always run locally, because they are conversation state rather than work. Approval is decided before a call leaves, so a declined call is never sent. Calls are serialized, one at a time. A host that fails returns an error that says the tool did not run, and the next call starts a new host.

An abort reaches a tool running on the host: the wait is polled, the host and everything it started are killed as one process group, and a call still queued behind another is never sent.

The local side gives up on a host that says nothing for the bash ceiling plus a minute. That ceiling counts silence now, so a remote command may outlive it: the daemon is asked to report that a call is still running, and every report restarts the clock. The request carries the ask as a field, so the two halves need not be the same version — a daemon that does not know the field stays silent and the deadline is the whole budget, exactly as before, and a daemon never reports to an agent that did not ask, which would read the report as the answer. A report does not postpone an abort: the wait checks for one either way. An answer is capped at 8 MiB, and each exchange carries an id of its own, so a host that answers twice can never hand one call's output to the next.

The daemon runs tools with the privileges of wherever it runs, and it holds no provider configuration: it starts on a machine with no `rupi.json` and no API key. That is the point and also the whole risk. Two things to know before you point it somewhere:

- The command inherits this process's environment, exactly as the `bash` tool does. With `--tool-command "docker exec -i ..."` that sends your local variables, API keys included, into the container. Scrub what you do not want to cross.
- A tool daemon does not count towards `--max-agents` / `RUPI_MAX_AGENTS`. It is this binary, but not an agent, and up to 0.26.1 an agent with a tool daemon beside it took two places.
- A long remote command still holds the single host slot, because calls are serialized. `todo_write` and `goal` are unaffected: they are conversation state and never wait for a worker.

### Raw — `./rupi --raw`

Same event stream as RPC but reads user input interactively. Useful for debugging or piping. Supports the same interactive steer/follow-up behavior: **Enter queues as follow-up**, **`/steer <message>` interrupts**.

### Interactive — `./rupi` (the default when no mode flag is given, for debugging)

A REPL for a person at a keyboard. It runs the same engine as RPC mode, so it is a good way to watch the agent work by hand. It is not what the project optimizes for. While the agent is generating, you can still type:

- **Press Enter** → queues as **follow-up**: the message is saved and processed after the current response finishes.
- **`/steer <message>`** → **interrupts immediately**: the agent receives your message right away and pivots.
- **A slash command** → runs as a command, not as a message to the model. A command typed while a turn is running waits for that turn and then runs; `/stop` and `/steer` act at once, because they act on the turn itself.
- **Double-Esc** → cancels a running loop.

An empty line at the prompt redraws the prompt. Only `Ctrl+D`, `/exit`, `/quit` or `exit` end the session.

Commands: `/goal <desc>`, `/models`, `/thinking`, `/btw <question>`, `/rewind`, `/model <name>`, `/compact`, `/steer <message>`, `/loop <prompt>`, `/stop`, `/session`. Typed input reaches rupi whether it is typed key by key or arrives all at once, which is what a terminal in a browser sends. With `--disable-yolo`, typing while the agent works is unavailable: the approval prompt needs the terminal, and two readers on one terminal means the prompt never receives your answer. Exit with `Ctrl+D`, `/exit`, `/quit`, or `exit`. Use `/session` to show the current session ID.

### Loop mode — `set_loop` over RPC, `/loop <prompt>` interactively

Sends the prompt, waits for the agent to finish, then sends it again — repeats forever until cancelled. Useful for:
- Continuous code review
- Ongoing monitoring tasks
- Creative generation sprints

Over RPC, start it with `set_loop` and end it with `stop_loop`. Interactively, cancel with **double-Esc** (press Esc twice in rapid succession), or type `/stop`.

### Goal mode — `/goal <description>` (interactive and raw modes only)

Sets a durable objective and drives the agent in rounds until the objective is met. Each round injects a `<goal_round>` block that carries the objective, the round number, the round budget, and an instruction to treat the workspace and the tool results as authoritative rather than earlier narration.

The agent ends the run itself with the `goal` tool:

- `{"operation": "complete", "round": N}` — the whole objective is achieved.
- `{"operation": "block", "round": N, "reason": "..."}` — the agent cannot proceed.
- `{"operation": "read"}` — report the objective, the open round, and the status.

A decision is accepted only from inside the round the driver opened. `N` must match that round, so the agent cannot declare the goal done from a stray turn. A model that never calls the tool falls back to an out-of-band check, and the run stops after 5 rounds either way. However the driver stops, the goal is finished — an undecided goal does not keep driving later, unrelated prompts.

`/goal` with no argument shows the objective and its status.

RPC has no goal command. A headless caller drives rounds itself — it owns the prompt loop already — or uses `set_loop`, which repeats one prompt until it is stopped. The goal tool the model calls to end a run is only wired to the two keyboard modes.

### Subagents

The `agent` tool starts other agents and waits for them. It takes a list of
tasks, runs them at once, and returns every answer under its label.

```json
{"tasks": [
  {"prompt": "review src/parser.rs for bounds errors, report findings only", "label": "parser"},
  {"prompt": "review src/net.rs for timeouts, report findings only", "label": "net"}
]}
```

Each subagent starts with an empty context and sees no part of the conversation,
so every prompt must carry what it needs. It runs in the current directory with
the same tools, write access included, so say plainly when it must only read.

A subagent inherits the provider the parent resolved, passed through the
environment. Without that it would re-read the config file and go somewhere
else, or nowhere, and report only that a request failed.

A task can name another provider instead. Declare it once in the config file,
and the agent names it:

```json
// ~/.config/rupi.json
{
  "base_url": "https://openrouter.ai/api/v1",
  "api_key": "sk-or-...",
  "model_tag": "mistralai/mistral-small-2603",

  "providers": {
    "oc":   {"opencode": true},
    "big":  {"anthropic": true},
    "local": {"base_url": "http://127.0.0.1:8000/v1", "api_key": "k", "model": "glm-5.2"}
  }
}
```

```json
{"tasks": [
  {"prompt": "search the tree for every call site", "label": "wide", "provider": "oc"},
  {"prompt": "decide which of them is wrong", "label": "hard", "provider": "big", "model": "claude-opus-5-5"}
]}
```

So a session on one provider can put the wide, cheap part of a job on one
account and the part that has to be right on another. `opencode` and
`anthropic` take their endpoint and credential from what the machine is signed
in to; any other entry names its own. `api_key` accepts the same forms the
top-level key does, so the value can stay in the environment or behind a
command.

The agent never handles a credential: it names a provider, and a name the file
does not declare is refused by name rather than quietly run on the parent's
provider. A subagent asked for one account and silently given another spends
the wrong budget and reports success.

One call may start 8 subagents, and `--max-agents` (12 by default) bounds how
many run at once. Past either the call is refused and says so, rather than
queueing: a model that asked for a crowd needs to hear that it cannot have one.

A subagent cannot start further subagents. This is enforced, not asked: a rupi
started from inside a tool call is recognised by its parent process, whatever
its command line says.

A subagent that fails comes back with the reason in place of an answer. Exit
zero with nothing on stdout is reported as no answer, never as agreement.

This replaces writing `rupi -p '...' & ... & wait` into bash and reading output
files back. That put task text through two layers of shell quoting and lost the
exit status of any agent whose output file happened not to be empty.

### Rewind

`/rewind` lists the prompts of this session, with the number of files each turn
changed. `/rewind <n>` puts the files and the conversation back to where that
prompt found them. `/rewind <n> code` restores the files only, and
`/rewind <n> chat` the conversation only.

Interactive only. A headless run has nobody to choose, and a `-p` call that
quietly copied every file it touched would be a cost its caller did not ask for.

What it reaches, and what it does not:

- Files the agent changed with `edit` or `write`. The content kept is the one
  from before the first change of that turn.
- A file the turn created is removed again.
- Going back to prompt `n` undoes every turn from `n` onward, not just that one.
- A path that is a symlink or a hard link is skipped and named, because writing
  through either reaches a file the agent never touched.
- **A file that only a bash command changed is not tracked.** Use git for those.

Snapshots live beside the session, never in the working tree, and the last 100
checkpoints are kept. This is for quick recovery inside a session, not version
history.

### Side questions

`/btw <question>` asks about the session without adding to it. It reads the
conversation, calls no tool, answers once, and leaves no message behind, so the
next real turn sends the prefix it would have sent anyway. Asking one does not
change what the agent is working on.

It is interactive only. A headless run has no one to ask.

No tools, deliberately: a side question answers from what is already in context.
Work that must go and find something out is a prompt, or a subagent. The call
reuses the conversation's own prefix, so it is cheap while the provider's cache
is warm.

`/btw` with no question reprints the last answer, with the questions before it
listed above. Those are held in memory for the life of the process and nowhere
else, which is the right lifetime for something that was never part of the
conversation.

### Models and reasoning

`/models` asks the provider in use which models it serves and prints them, with
`*` on the current one. `/models <id>` switches. The list comes from
`GET {base_url}/models`, the one listing every OpenAI-compatible provider agrees
on, so it is the account's real catalog and not a table shipped in the binary. A
provider that does not answer that path still works; the command says so and
`/models <id>` still switches.

`/thinking` reads or sets how hard a reasoning model must think: `off`, `low`,
`medium` or `high`. Headless use has `--thinking <level>`, which sets what every
session in the process starts at, and `--list-models` for the catalog.

Off is the default, and it sends no reasoning field at all. This matters: a
server that rejects unknown fields answers 400 to the whole request, so a user
who does not ask for reasoning sends exactly the bytes that worked before the
setting existed.

```bash
./rupi --list-models
./rupi --thinking high -p "task that deserves the effort"
```

## How it works

- **Tools**: bash, read, write, edit, grep, find, ls, search_code, todo_write, goal — the agent decides when to use them. A command that times out or is cancelled has its descendants collected before the kill, so a process that left the group with `setsid`, `nohup` or a daemonizing double fork is still stopped. Every process started by one command also inherits a marker in its environment, unique to that command, so a descendant whose own parent already exited is found by the marker wherever the kernel reparented it. Each collected process carries its start time, checked again immediately before the signal, so a number recycled in between is never signalled — killing an unrelated process would be far worse than missing a descendant. A command that clears its own environment before it detaches escapes the marker, which is deliberate evasion rather than a case the walk can cover. The harness writes its own notices about a command — "timed out", "cancelled" — inside a fence that carries a token generated once per process and never given to any child. The phrase that opens a fence is also rewritten wherever it appears in command output, because a command that had seen one real notice could otherwise reprint its token and report a timeout for a command that in fact succeeded. A kill reads the process table twice, which costs about 70ms per thousand live processes on the machine, and only on a timeout or a cancellation. `edit` and `write` also accept `then_run` (see action fusion below). A bash command is stopped for being idle, not for taking long: the limit counts silence, and a command is killed only once it has gone 30s with no output, no CPU time and no bytes read or written. Nothing stops a command that is working, so a build, a crawl or a test run takes as long as it takes. The model may ask for a different number, capped at 120s; `--bash-timeout-default` and `--bash-timeout-max` move both, and the tool schema tells the model what the current limits are and that they count silence. Output is the cheap signal and is checked first; `/proc` is read only once a command has gone quiet, so a chatty command costs nothing to watch. A descendant that called `setsid` is outside that walk, so a command whose only work happens in a detached child reads as idle — which is what the old clock did to every command. While a command is alive it says so every few seconds, with how long it has run and how much it has produced, to whoever is watching the event stream and on the terminal. That is said whether or not the command is printing: the terminal shows nothing of a command's output between `[Tool: bash ...]` and `[bash completed]`, so a loud build and a hung agent look the same there, and now either can last an hour. One case silence cannot catch is a command that is never idle and never ends, such as a server left in the foreground: `--bash-hard-timeout` is an absolute ceiling for that, off by default. `search_code` uses a local Model2Vec semantic code search model (potion-code-16M) to find code by natural language description — no grep patterns needed. Its ranking is two rankings fused: cosine similarity over those embeddings, and BM25 over the same chunks. A static embedding averages token vectors, so a query's rare decisive word counts no more than its common ones, and `locate_boundary` is a single token that the query "locate boundary" never touched — so identifiers are indexed whole and in parts, and a term is weighted by how rare it is.

The two are combined by reciprocal rank fusion, which needs no shared scale between a cosine and a BM25 weight, and there is none to be had. The price is that the fused score carries no magnitude: it says the two rankings agreed, not that the match is any good. A question about graphics code, asked of a repository with none, once ranked first with a score of 0.97 earned entirely by the word "with". Two things answer that. The keyword half abstains unless its best match beats a floor — one matching term of average length scores about its own weight, so the floor is on that weight, which no term held by more than roughly a third of the chunks can reach. And each result carries both numbers: `score` is how the rankings agreed, 1.0 for both-first and 0.5 or less for only one, and `similarity` is the plain cosine, which is the only one of the two that can tell you the code is not there. The graphics question now returns 0.5 on a small repository, and on a large one it still scores high — "render" really is in the source — with a similarity of 0.22 saying what that is worth.

Measured on this repository, with its own doc comments as the queries and the item each one documents as the answer: recall@5 rises from 198 of 250 to 222, and mean reciprocal rank from 0.620 to 0.705. On twelve hand-written queries that describe what the code does instead of quoting it, kept in `tests/search-queries.txt` where they are not themselves indexed, the answer moves from 11 of 12 found at 0.833 to 12 of 12 at 0.917. Both families agree that fusing beats the embedding ranking alone, which is what this tool shipped before, and that is what the test asserts. They do not agree on whether fusing beats the keyword ranking alone: on the doc comments keywords are ahead on mean reciprocal rank and one query behind on recall, and on the twelve the two are identical. Keywords alone would leave no `similarity` to report and nothing at all for a query that shares no word with the code it wants, so the fusion is the choice that does not bet on one of the two families being the real one. All of these numbers move a little with every edit to the source, because the queries are read out of it — out of every file except the one that implements the search, which is left out so the measurement cannot grade itself on text written for it. `cargo test --lib code_search::tests::fusing -- --ignored --nocapture` prints the whole weight sweep; it is ignored by default because the test gate does not download the embedding model.

Each file's term counts are cached beside its embeddings, so a file you just edited costs a rebuild of the posting lists rather than a re-read of the corpus. That rebuild is still proportional to the whole corpus: measured over subtrees of a kernel checkout it costs about 6ms and about 6MB of resident memory per MB of indexable source, and about 1.6s and 811MB at 145MB of source. So the keyword half is only built for repositories up to 8MiB of files the indexer will actually read, which bounds it to roughly 50ms and 50MB per repository — the cache holds four — whatever you point it at; above that the ranking is the dense half alone, as it was before. A cold index of that much source already takes a minute, so the size where the fusion switches off is a size where this was the wrong tool anyway.

Its index decides in two steps. The modification time, length, status change time and inode decide whether to LOOK at a file — mtime and length alone compared two revisions equal whenever a checkout, `rsync -a` or `cp -p` restored the timestamp, and search then served content that no longer existed. A content digest then decides whether to re-embed it, because status change time also moves on `chmod`, `chown` and `touch`, and re-embedding a repository whose bytes never changed is a worse problem than the one the stricter check fixes. Windows has no status change time, so a same-size edit made in place with the timestamp restored is not detected there. YOLO mode (default): no approval needed. Add `--disable-yolo` to require user confirmation per execution. Interactive mode only: approval is a person at a terminal answering y/N, and no other mode has one, so `--disable-yolo` with `--rpc`, `--raw` or `-p` is refused rather than accepted and ignored.
- **Reads run together**: a response that asks for four files asks four independent questions, and answering them one at a time spends four waits on work that does not depend on itself. A run of calls to `read`, `grep`, `find`, `ls` or `search_code` is issued at once, three in flight at a time. The results are stored in the order the model asked for them, so the transcript is the one a serial run would have written. Everything else keeps its own place in the line, and acts as a barrier: a run of reads is broken wherever a `bash`, `write`, `edit`, `todo_write` or `goal` call sits, so a read that follows an edit of the same file always sees the edited file. `bash` is excluded even though most bash calls only look at things — the tool takes an arbitrary command, so the harness cannot tell `ls` from `rm`. A tool name this build does not know runs alone. Two conditions withdraw the grouping entirely: an approval callback is set, because two prompts racing for one stdin means a human answers a question that is no longer on screen; or `--tool-command` sends the calls to a host, which serializes them by contract and would win nothing. The plan is made once per response; both conditions are read again for every batch, and a batch planned before a gate was switched on then runs one call at a time. A run of reads is also broken every eight calls, because a batch holds all of its results until the last one answers.
- **Three in flight, not four**: most tool calls share four workers across every session in the process, and a worker is held for the whole of a blocking call. A batch is capped one below that, so one response can never hold every worker and can never queue more than three waiters at a time. The cap is per response: two sessions in one process can still take all four between them. The deadline below bounds that for `grep` and `find`, which run a subprocess. It does not bound `read`, `ls` or `search_code`, which call the filesystem directly — a hung mount blocks those for as long as the kernel does, and the cap is what keeps one response from spending every worker on them. Two `search_code` calls on the same directory serialize inside, on that index's own lock, and two that have to embed serialize on the shared model; a `search_code` beside a `grep` and a `read` does not.
- **Searches have a deadline**: `rg`, `fd`, `grep` and `find` are killed after 60 seconds. Killing them closes their output pipe, so what they had printed arrives and is returned with a note saying the result may be incomplete — cut to the same size a finished result would have been cut to. That size is bounded in bytes, not only in lines: `head_limit` counts lines, and one line of a minified bundle is megabytes, so each line is cut at 2000 bytes, and the whole result stops at the first line that would carry it past 256 KB. A result stopped that way says so, rather than suggesting a larger `head_limit`, which the caller has already capped and which would return the same bytes. In the modes that print a path rather than a line of text, a result too long to print is left out instead of cut, because half a path names somewhere else. If something the search started still holds its output pipe open, that output never arrives; the diagnostic it wrote is returned in its place, and when there is neither, the call says so instead of reporting an empty result as an answer. A search that found twelve matches and then hit the deadline is worth more as twelve matches and a warning than as a bare error. A clean exit whose output never arrived is reported the same way, rather than as an authoritative "no matches". They have no limit of their own and they read whatever they are pointed at — a named pipe with no writer, a path under `/proc`, a mount that has gone away — and the worker thread such a call holds is never reclaimed. One of those used to cost one of four workers. Issuing reads together would have made one response able to take every one, after which every tool call in every session in the process waits forever. Nothing is joined on the way out, either: a grandchild that inherited the pipe, or a process wedged in the kernel that a signal does not reach, would otherwise hold the worker for exactly as long as the deadline exists to bound.
- **Tool events pair by position**: within one round, `tool_execution_start` is emitted for every call in a batch, in call order, before any of them runs; `tool_execution_end` follows in the same order. An embedder that pairs an end with the start it last saw must pair by position instead. Because the starts are emitted before the calls are admitted to a worker, the gap between a start and its end includes any wait for one.
- **Subagents**: the system prompt tells the agent how to start other agents, with the bash tool and the path of the running binary: `<binary> -p "<task>"`. Each one is a separate process with an empty context, its own session file, and the same tools, so the task string has to carry everything it needs. Several can run at once with `&` and `wait`, each redirected to its own file. Every process the bash tool starts carries `RUPI_SUBAGENT=1` in its environment, and a starting agent also looks for a copy of itself among its parent processes, so a command that scrubs its environment with `env -i` is recognised anyway. A subagent is told that it is one and is not given these instructions. `--max-agents` (default 12, also `RUPI_MAX_AGENTS`) is the hard bound: a start beyond that many live processes of the same binary is refused with exit code 3, so a model that loops on starting agents cannot fan out until the machine gives up. The count is every process of this binary on the machine, started by anyone, except tool daemons (`--tool-daemon`). Several independent `rupi --rpc` runs on one machine share it, so set it to the number you run at once. 0 turns the start-up check off, and the `agent` tool then starts no subagents. The refusal names the variable to change. The limit is stated in the system prompt, so the agent knows it rather than discovering it as a failure. The bash clock applies to the call that starts one, and it counts silence: a subagent that is working keeps that call alive however long it runs, because its CPU time and the bytes it moves are its parent's activity too. A subagent that goes quiet is still collected at the limit. Ask for a subagent when parts of the work are genuinely independent — a review of several areas at once, or a search that would fill the parent's context. Sequential work is cheaper in one agent.
- **Action fusion**: `edit` and `write` take an optional `then_run: {"command": "...", "timeout": N}`. The tool applies the change and runs that command in the same call, returning one observation. A file change is nearly always followed by the command that checks it, and splitting that pair across two turns costs a whole round trip for a decision the model has already made. The command is skipped if the change fails, and a non-zero exit is reported without undoing the change. Under `--disable-yolo` the fused command gets its own approval prompt, labelled as `bash` — declining it applies the change, drops only the command, and tells the agent plainly that the check was refused. Approval prompts show their arguments in full and never elide the middle, because a prompt that hides part of a command is not a gate. While approvals are on, the `[Tool: ...]` line is not printed: it is written by another task, so it could land after the question and push it up the screen. A refused call reports `[<tool> denied]`, never `completed`.
- **Write guard**: `write` refuses if the file already exists, returning an error with the exact `edit` call-shape. This prevents accidental whole-file rewrites of existing code. Use `edit` for any change to an existing file.
- **Multi-edit**: `edit` accepts an `edits` array for batch changes in a single call. A malformed entry rejects the whole call and applies nothing, rather than quietly dropping that entry and reporting success for a half-applied change. Each edit's `old_text` is matched against the **original** file content (not after other edits). Edits must not overlap.
- **Secret redaction**: a compaction checkpoint is scanned for credential-shaped values before it is stored, and they are replaced with `[redacted]`. The summarizer is told to preserve commands verbatim, which is right for resuming work and wrong for credentials: compaction deletes the region that held the secret, so an unredacted checkpoint would carry it into every later request and onto disk. Matching is on the shape of a value, never a keyword, so prose about tokens or passwords is untouched and the command itself stays readable.
- **Harness notices are fenced**: a timeout or a cancellation is reported inside explicit markers, so a command that prints the same words cannot be mistaken for the harness reporting what it did.
- **Fail-open output compression**: the per-command filters drop noise, and a check afterwards makes sure they did not drop signal. If the raw output carried a failure marker and the compressed output no longer does, the original is returned unchanged.
- **Quoted tool calls are not run**: when a provider does not surface a native tool call, rupi falls back to reading one out of the model's text. A block that covers only part of a message is treated as something the model quoted or explained, not something it asked to run — otherwise content the agent merely read could become a command it executes.
- **Output parser**: the fallback runs only for a provider that has never surfaced a tool call natively in this session. Once one arrives natively, a block in the text is a quotation, and the fallback stays off for the rest of the session. When the model emits tool calls inside text (fenced ` ```tool ``` blocks, `<tool_call>` tags, or bare JSON), the parser extracts and executes them as if they were native tool calls. A model that means to call a tool stops there, so the call must end the message: a block followed by more than a short closing remark is treated as a quotation and is not run. This matters because a model often quotes a block out of a file it just read, and running that turns content the agent merely read into a command it executes. The scan makes one pass over both marker styles, so a nested block is never counted or executed twice, and an unterminated block earns no credit at all.
- **Quality monitor**: detects empty responses, hallucinated tool names, and repeated identical tool calls. Empty and hallucinated responses queue a correction, capped at 2 per session to avoid correction loops.
- **Repeat ladder**: a run of identical tool calls earns a reminder at 3, 5, and 8 consecutive calls. The first is a gentle note. The later two name the tool, the run length, and the arguments, capped at 500 characters. Arguments are compared with object keys sorted, so a model cannot hide a loop by shuffling JSON keys. The ladder is exempt from the correction cap, because it fires at most three times per run and cannot loop.
- **Task anchor**: the request that started the session is held as session state and re-stated verbatim below every compaction checkpoint. Compaction deletes everything outside the recent tail, so after a few hundred tool calls the original prompt used to survive only if the summarizer chose to restate it. The anchor makes that structural instead. It is also re-stated at the tail after 40 tool results with no user message. Both positions are free: a compaction has already invalidated the cached prefix, and a tail append never touches it. The anchor is persisted below the compaction record, so a resumed session recovers the exact request.

  A new prompt sent while the agent is idle replaces the anchor, because it starts a new task. A `/steer` or a follow-up sent while the agent works joins the anchor instead, because it refines the task in flight. The stored anchor keeps the head and the tail when it grows, so the request that started the work and the most recent instruction both survive.
- **Todo list**: `todo_write` records a plan. Every call replaces the whole list, and at most one task can be `in_progress`. The newest copy sits at the tail of the context, where attention is strongest, and it rides along with the anchor reminder.
- **Spill**: a tool result larger than 4000 characters is written in full to `<sessions-dir>/spill/<session-id>/` before the stored copy is truncated. The truncation notice carries the path, so the agent can `read` or `grep` the part that was cut. The context stays small and no output is destroyed. A storage failure is not fatal: the plain truncated result is kept.

  Artifacts are content addressed by digest, so an agent that runs the same failing command ten times archives it once. An existing archive is compared byte for byte before it is reused, and anything that does not match exactly is written to a fresh address instead. Files are created with mode `0600` and directories with `0700`, set at creation rather than afterwards, and a symlink at an artifact path is refused — tool output carries environment dumps and credentials, and these files outlive the session.
- **Line-aligned truncation**: the copy kept in the conversation is cut on whole lines, so a stack trace or a compiler error never ends in a fragment that reads as a shorter message than it is. Output with no usable line boundary inside the budget, such as minified JSON, falls back to a character-aligned cut rather than giving up most of the budget.
- **Stalled and cut streams**: a provider that accepts a request and then goes quiet ends the turn as a timeout, never as a clean stop, and the text it already sent is kept. A stream that ends with no `[DONE]` and no finish reason was cut off, and says so: the turn ends as `truncated`, because a dropped connection otherwise looked exactly like a finished answer and handed the caller half a sentence as the result. `--stream-idle-timeout` sets the silence a stream may hold; the HTTP client enforces it between bytes, and the session enforces twice that between events, for a provider that sends keep-alive bytes but no content. A stall reported as an error used to throw away the answer the user could still see on screen.
- **Reset during work**: `reset` waits for the running generation to stop before it clears the conversation, but that wait is bounded at 30 seconds, because only `bash` checks for cancellation once it has started. A generation that outlives the wait is fenced off: the session counts conversations, and a write that names the old one is dropped rather than appended to the new conversation and its session file.
- **Skills**: place `.md` files in `~/.config/rupi/skills/` — injected into the system prompt on startup
- **Context files**: `CLAUDE.md` and `AGENTS.md` from cwd and ancestor directories are loaded automatically
- **Prompt caching**: rupi treats the request prefix as something to protect, because re-prefilling a full context window on every turn is the single largest avoidable cost in a long run.
  - The system prompt is built once per session and carries the date, not the clock. It sits in the first message, so a timestamp that ticks would make every turn a cache miss for the whole conversation. Run `date` when a task needs the exact time.
  - Tool schemas are serialized once, when the provider is created.
  - The conversation is append-only. Nothing already sent is ever edited, so an automatic prefix cache (vLLM, SGLang, OpenAI, DeepSeek) keeps matching. A compaction is the only thing that breaks the prefix, and it replaces the head by design. The context meter obeys this too: it is appended to the conversation rather than added to the request as it goes out, because a message at the end of a request that can never recur is the one thing these caches cannot absorb.
  - Two `cache_control` breakpoints are sent for servers that need explicit ones: a static breakpoint on the system message, and a moving breakpoint on the last message. The moving one is the important half — marking only the system message would leave the entire conversation, which is nearly all of the tokens, re-prefilled every turn. Because the history is append-only, this turn's breakpoint is the next turn's cache hit. Servers with automatic caching ignore the field.
  - The compaction call reuses the same prefix; see **Cache-aligned summarization** below.
- **Context meter**: after most rounds of tool calls, one line is appended telling the model where it stands — `<context-meter 9fb48500e927>turn 14 | context 84,210/183,616 (45%) | measured 81,940/200,000 (40%) | this run: out 1,204, $1.84, 7.2 min</context-meter>`. Before it, the agent could not see how much room was left: the first sign that the context was full was finding its own history already summarized, and by then the tool result it needed was gone. `context` is rupi's own estimate against the point at which rupi compacts, so the ratio is the one that actually decides the next turn. `measured` is what the provider counted as input for the most recent request it reported: a real count against the whole window, including the system prompt and the tool schemas, which the estimate leaves out. It is at least one request stale and blind to everything appended since, so it says how far the estimate drifts rather than where the conversation stands. Turn it off with `--no-context-meter` or `RUPI_NO_CONTEXT_METER=1`, which is also passed to subagents.

  Building the line fresh for each request and never storing it is the tidier design — one reading, always current, nothing summarized, nothing replayed on resume — and it is wrong. It puts a string that can never recur at the end of every request, which is exactly where these servers decide what to cache. OpenAI from GPT-5.6 writes one implicit cache entry per request, "at the end of the latest eligible message", and a `user` message is eligible; DeepSeek produces "two cache prefix units at the end position of the user input" and will only hit on a full match; vLLM and SGLang hash generated tokens as well as prompt tokens, so a turn's output normally warms the next turn's prefix. A trailing ephemeral message defeats all three. Appended to the history, the meter is an ordinary message, every boundary recurs, and the append-only invariant holds unchanged. The price is one stale reading per turn left in the context — about 46 tokens, bounded by compaction. The current reading is simply the last line in the conversation.

  It is written only when the message before it is not already a `user` message of some other kind — the user's own request, a re-emitted anchor, a goal round, a drained steer, a compaction checkpoint — because some gateways in front of providers that require alternating roles reject that pair. The reading skipped that way is the one taken before any work has happened. The skip is an avoidance and not a guarantee: a compaction has always stored its checkpoint and the re-emitted anchor as two `user` messages in a row, and a turn that ends without an answer leaves its reading as the last message, so the next thing the user says lands below it. `this run` counts from the moment this run of rupi opened the conversation, or from the last reset, so a resumed conversation shows a high turn number beside a short clock. A compaction also moves its own boundary off a reading, so the kept tail never opens with one and the summarizer's request never ends with one. A compaction clears `measured`, which described the conversation the checkpoint just replaced. It also leaves the old readings in the tail it keeps, so the rule above has one deliberate exception: a reading may follow another reading. A compaction forced by a provider refusing the request for its size rebuilds the conversation underneath the reading that request was sent with, and the model is told the last line is current. The tag carries a token generated once per run of rupi, and the system prompt names it, so the model can tell the current reading from a replayed one. rupi takes that tag out of tool output on the way in, the same defence the bash notice fence uses, so a line wearing it where a reading belongs is the harness speaking. Nothing else is rewritten. Rewriting the word `context-meter` corrupted every file in this repository that mentions it, and rewriting any well-formed tag corrupted the worked example above; in both cases an agent asked to edit those files wrote the damage back. A tag carrying some other run's token needs no rewriting, because the legend already tells the model to read it as an older number. The token is not a secret — every line is stored, so a resumed session replays the tokens of earlier runs, and the host-side test that keeps a reading from being mistaken for the user's own request accepts them. The system prompt carries the legend, once, inside the cached prefix.
- **Context overflow recovery**: compaction decides when to run from an estimate of the token count, and an estimate is sometimes wrong. The provider then answers 400, and that used to end the turn — stopping an unattended run for the one failure the agent can fix by itself. A refusal for size now triggers one forced compaction and one retry. Forced, because the ordinary path declines for exactly the reason that was wrong, and it halves what it keeps so a cut exists at all. A second refusal in the same run fails, because compacting did not help.
- **Compaction**: checked before each model request, including successive tool turns. When the context passes `window - 16384` tokens, **auto-compact** calls the LLM to summarize the old messages. A **snip** pass truncates long tool-role messages older than the last 6 turns, which costs nothing and lets more messages fit in the retained tail. A context meter reading does not count as a turn there, or six turns would mean six rounds of tool calls in an agentic run and the snip would gut the work still in progress. Everything else on the `user` role still counts, as it always has. The snip is applied to the tail that compaction stores, never to the live conversation: a run that snipped and then declined to compact would rewrite message bodies the provider had already cached and gain nothing for it. Set the window with `--context-window` (default 128000). A compaction is recorded in the session file, and resuming honours it: everything the summary replaced is left out of the context, so a compacted session does not reopen over budget and immediately compact again. The replaced messages stay in the file, and `get_transcript` reads them.

  The cut is chosen by what the kept tail COSTS, not by walking back until the tail reaches the budget. Both steps of the old search could only keep more, so one oversized message — a single huge tool result — made every candidate keep it. Compaction then summarized a couple of old lines, reported success, freed nothing, and ran again on the next turn: a paid summarizer call per turn, forever, with the context still over budget. Measured on that shape, it kept 100,038 of 100,046 tokens.

  The record names its boundary as well as counting it. A count is a fact about ordering, and the file can hold a different number of lines than the compactor held in memory: a persist that failed, a line lost to a crash mid-write, a transcript someone edited. The count then pointed at the wrong message and replay deleted real history without a word. The digest of the first kept message turns a drifted count into a search.

  The record and the checkpoint also name the files the replaced span read and changed, taken from the tool calls rather than from the summary, and carried forward across compactions. A summarizer forgets to mention a path when its text gets long; the arguments of an `edit` call do not.
- **Summary budget**: a one-off call such as a summary asks for an output budget derived from the context window, up to 32768 tokens, with room left for the input. It was a fixed 4096. On a reasoning model the thinking consumes that budget, so the summary arrived truncated or empty, checkpoint validation rejected it, the one retry failed the same way, and every compaction on such a model fell back to the mechanical checkpoint.
- **Cache-aligned summarization**: the summarizer call replays the conversation's own system prompt, its tool schemas, and the region verbatim, then appends the compaction instruction as the final user message. That makes the call a genuine prefix of the last routed request, so the provider serves it from its KV cache instead of re-prefilling the whole span. The region replayed is the text from **before** the snip pass, because a snipped body no longer matches what the provider cached. The kept tail still gets the snipped copy. If an endpoint rejects the tool schemas on a non-streaming call, rupi retries without them and the summary still lands.
- **Checkpoint validation**: a summarizer response is checked before it is stored. Headings are matched on what they say, not how they are typeset, so `**Current Work**` and `## 1. Current Work` both count, and a fenced code block inside a section does not end it. A response that is empty, too short, missing a required section, carrying a section with no substance, or simply the instruction echoed back is refused. Whatever comes back replaces the whole region, so a refusal, a filtered stub, or a stream cut off at the token limit would delete the context silently and leave the agent continuing from nothing. rupi then retries once, and if that also fails it builds a checkpoint mechanically from the messages — the files touched, the commands run, the last exchanges — which invents nothing and always works.
- **Checkpoint framing**: the summary is stored as a message that states it is established background, wrapped in `<compacted-summary>` tags. The instruction tells the summarizer to merge a prior checkpoint rather than re-condense it, so repeated compactions consolidate instead of decaying.
- **Tool pairing**: the compaction cut is snapped to a boundary where neither half splits an assistant tool call from its results. A split pair is a hard 400 from every OpenAI-compatible endpoint, on the summarizer request or on the next turn. Loading a transcript repairs the same shape from the other direction. The list is rebuilt rather than patched: an assistant keeps only the calls that were answered, each answer follows it immediately, and a result that answers nothing is carried after the batch as user text rather than left between a call and its answer. A crash, or a reset that gave up waiting for a wedged tool, can land in the middle of one batch of calls.
- **No hard limits**: the agent runs indefinitely until the task is done. When context approaches the window limit, snip + auto-compact keeps the agent going. Optionally set `--timeout <secs>` to cap execution time.
- **Steer / follow-up**: type while the agent generates — normal Enter queues as follow-up (processed after the current turn). Use `/steer <message>` to interrupt immediately. In RPC mode, set `"streamingBehavior": "steer"` or `"followUp"` on the prompt command.
- **Memory**: add `--memory` to persist key facts across sessions. The agent reads/writes `~/.config/rupi/MEMORY.md` — reads on startup, overwrites with bullet points during execution.
- **Resetting sessions**: RPC `new_session` cancels active generation and waits for its tools to finish before clearing history and opening a new transcript.
- **Compaction is one self-describing record**: it states how many messages its summary replaced, and carries the checkpoint body and the task anchor with it. Replay used to clear everything above the record, which was only true while compaction was the only writer — a message appended by another task during the summarization round trip landed above it and was deleted on the next resume. Writing the checkpoint and anchor as separate lines had a subtler cost: the rebuild puts the anchor between the checkpoint and the retained tail, but a separate line could only land after the tail, so replay reconstructed a different order and the next compaction's index, measured against one order and applied to the other, deleted messages no summary had touched. One record fixes the order and makes the whole compaction a single atomic append. A record written before these fields keeps the old meaning, so an existing transcript still resumes.
- **Session persistence**: conversations saved as JSONL in `~/.config/rupi_sessions/` with UUID filenames. Spill artifacts live beside them under `spill/`, in a directory named from the session id by a second, stricter rule. Nothing is deleted unless `--prune-sessions` asks for it. `--sessions-dir <path>` puts them somewhere else — one directory per tenant, or a path an embedding process controls. The transcript is recreated if something deletes it mid-run.
- **Session retention**: off by default. rupi keeps every transcript, and the tool output spilled beside it, for as long as the disk lasts. That is the right default for a record of work, but the store only grows and the spilled output holds whatever the commands printed, credentials included. `--prune-sessions <DAYS>` deletes what is older than that many days before anything else reads the store, then carries on with whatever the command line asked for. It runs in every mode. `RUPI_PRUNE_SESSIONS` sets the same thing, and both the bash tool and the tool host strip that variable from the processes they start: inherited, the decision would be made again by each process a run starts, none of which knows which session is live. A process started by an agent refuses to prune for the same reason, whatever its environment says — including a tool host started on this machine, so `--tool-command "rupi --tool-daemon --prune-sessions 30"` is read and ignored. A host reached over `ssh` is a separate machine with its own parent process and its own store, and decides for itself. An empty `RUPI_PRUNE_SESSIONS=` means off, the way a shell neutralizes an exported variable, rather than refusing the command line.
- **What a prune will not take**: the session named by `--session` survives whatever its age, matched by the name it has on disk rather than the one you typed. Nothing written in the last fifteen minutes is taken either, whatever `DAYS` says: rupi holds no lock on a transcript, and a session running in another terminal writes on every message, so `--prune-sessions 0` without that floor deleted a session another process was in the middle of. The floor does not cover a session left idle for longer than `DAYS`; nothing short of a lock would, and this feature does not promise one. A spill archive is removed only once its transcript is gone, because the truncation notice in a transcript carries the archive path; the archive is found from the transcript through the one function that names it, since the two names are not the same string. A file is a candidate only if it is a plain file — not a symlink, and on Unix not a hard link either, which is somebody else's file under a second name — and only if its first line is a record of a kind rupi writes. The record's `type` is checked by value, not merely by presence: `{"type": ...}` also opens a GeoJSON feature stream, OpenTelemetry spans, and several common training-data layouts, so a misaimed `--sessions-dir` would otherwise have taken most of the line-delimited JSON in the world. A spill archive is taken only when every file in it is one this harness wrote, named `<tool>-<digest>.txt`, or `<tool>-<digest>-<attempt>.txt` when that name was taken, with the tool prefix present and the digest in lowercase; an empty directory, a nested one, or one holding anything else is kept, a directory entry that cannot be read stops the pass it is in, since an entry with no name cannot be checked against the sessions that survived, and so does a `spill/` that is there but cannot be listed; a sweep that stopped says so rather than report its partial count as the whole store, a file whose date cannot be read counts as recent, as does one dated in the future, and a `DAYS` large enough to run off the start of the clock deletes nothing: the arithmetic fails towards keeping files. Resuming a session stamps its transcript, and every message written stamps it again, so a session that is being worked on stays inside the floor. A session whose last write was longer ago than `DAYS` — a long build, a long model turn, a prompt nobody answered — is old by this measure even though somebody is sitting in front of it.
- **An id that needs cleaning still resumes**: a session id becomes a file name through one function, which replaces anything that is not an ASCII letter or digit, a dash, a dot or an underscore with `_`, so `a/b/c` names `a_b_c.jsonl`. The lookup used to join the raw string instead, so `--session "my session"` never found the `my_session.jsonl` it had written, read the miss as "start this session", and truncated the transcript it was asked to resume. An id with a space, a slash or a trailing dot now names the same file on both sides, and so does one with a non-ASCII letter — in the weaker sense that both sides now mangle it the same way. The raw join that let `--session ../x` name a path outside the store is gone.
- **Session resumption**: use `--session <id>` to resume a previous conversation from where you left off. The agent remembers all prior messages (up to the last compaction). An unknown id *starts* that session rather than falling back to a random one, so a caller that owns the id gets a predictable transcript path from the first turn. Works in interactive, raw, and RPC modes.
- **Error reporting**: `message_end` includes `stop_reason` (`"stop"`, `"error"`, `"tool_calls"`, `"timeout"`) and error text in `content` when applicable.
- **Generation ID**: `X-Generation-Id` from response headers emitted as an early event, and written to the session file so per-generation cost can still be reconciled with the provider after the stream is gone
- **Cost**: usage and cost data from the API included in every `message_end` event, and summed for the run in `agent_end`
- **Tool calls that arrive broken**: streamed tool calls are put back together from their fragments whatever the gateway does with them: a first call numbered 1 because a text block came before it, arguments sent as a JSON object instead of text, `null` arguments, an empty id or name on a later fragment, the finished arguments restated in a last chunk, or arguments encoded twice. A call whose arguments are still unusable (`null`, nothing for a tool that needs arguments, text that is not JSON, or JSON that is not an object) does not run. Its tool result is an error that names the tool and its required parameters, so the model can send the call again. A `write` cut off mid-stream is still recovered from its text as before, on a tool host too.

## Calling via code (Python / Node.js / Java)

This is the intended way to use rupi. Each client below starts the binary in RPC mode, writes one command per line, and reads events until `agent_end`.

### Python

```python
import subprocess, json

proc = subprocess.Popen(
    ["./rupi", "--rpc"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
)

def send(cmd):
    proc.stdin.write(json.dumps(cmd) + "\n")
    proc.stdin.flush()

def read_until(target_type, timeout=60):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        obj = json.loads(line)
        if obj.get("type") == target_type:
            return obj
    return None

send({"type": "prompt", "id": "1", "message": "What is 2+2?"})
read_until("response")  # prompt accepted
while (ev := read_until("agent_end", timeout=30)) is None:
    ev = read_until("message_update")
    if ev and "delta" in ev.get("assistant_message_event", {}):
        print(ev["assistant_message_event"]["delta"], end="", flush=True)
```

### Node.js

```javascript
import { spawn } from "child_process";

const rupi = spawn("./rupi", ["--rpc"]);
const pending = new Map();
let reqId = 0;

function send(cmd) {
  const id = `req_${++reqId}`;
  rupi.stdin.write(JSON.stringify({ ...cmd, id }) + "\n");
  return new Promise((resolve) => pending.set(id, resolve));
}

function readLoop() {
  let buffer = "";
  rupi.stdout.on("data", (chunk) => {
    buffer += chunk.toString();
    for (const line of buffer.split("\n").slice(0, -1)) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      if (msg.type === "response" && msg.id && pending.has(msg.id)) {
        pending.get(msg.id)(msg);
        pending.delete(msg.id);
      }
      if (msg.type === "message_update") {
        process.stdout.write(msg.assistant_message_event?.delta ?? "");
      }
      if (msg.type === "agent_end") process.exit();
    }
    buffer = buffer.split("\n").pop();
  });
}

readLoop();
await send({ type: "prompt", message: "Say hello" });
```

### Java (Gson)

```java
import java.io.*;
import com.google.gson.*;

public class RupiClient {
    public static void main(String[] args) throws Exception {
        Process rupi = new ProcessBuilder("./rupi", "--rpc").start();
        var stdin = new BufferedWriter(new OutputStreamWriter(rupi.getOutputStream()));
        var stdout = new BufferedReader(new InputStreamReader(rupi.getInputStream()));
        var gson = new Gson();

        var cmd = new JsonObject();
        cmd.addProperty("type", "prompt");
        cmd.addProperty("id", "1");
        cmd.addProperty("message", "Say hello");
        stdin.write(gson.toJson(cmd) + "\n");
        stdin.flush();

        String line;
        while ((line = stdout.readLine()) != null) {
            var event = JsonParser.parseString(line).getAsJsonObject();
            if (event.get("type").getAsString().equals("agent_end")) break;
            if (event.get("type").getAsString().equals("message_update")) {
                var delta = event.getAsJsonObject("assistant_message_event");
                System.out.print(delta.get("delta").getAsString());
                System.out.flush();
            }
        }
        rupi.destroy();
    }
}
```

## Development checks

The lockfile is committed, and CI uses locked dependency resolution. Run:

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
make dist
```

The default suite includes deterministic HTTP streaming, retry, cancellation,
compaction, subprocess, and search-cache regressions. Live-provider/model tests
are explicitly ignored by default. Run them separately in an environment with
test credentials and permission to download the search model:

```sh
cargo test --locked --test e2e_test -- --ignored --test-threads=1
```

`make dist` builds the release binary before packaging it and takes the version
from `Cargo.toml`. Published releases require both the build matrix and the test,
formatting, and Clippy checks to succeed.

Live tests accept `RUPI_BASE_URL`, `RUPI_API_KEY`, and `RUPI_MODEL` directly from
the environment, before consulting config files. They keep session transcripts
in a temporary directory. The API reachability test makes an actual streaming
request and verifies Unicode output and token usage.

For a live test of the executable itself, including file creation, read-back,
process restart/session resumption, and reset:

```sh
cargo build --locked
python tests/live_rpc_test.py target/debug/rupi
```

This check uses the same environment variables, creates an isolated temporary
workspace, and fails on API errors, missing usage, incorrect file contents, or
failed session recall. It does not print credentials.
