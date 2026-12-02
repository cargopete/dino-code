# Dino Code

Dino Code is an open-source terminal coding agent written in Rust and designed
for Rust work. By default it runs Kimi K3.1 Pro on Moonshot's API, which beat
Qwen3.7-Max on the 2026-10-30 run of the whole corpus, 95 to 90 with no
overlap (`evals/MODEL-CHOICE.md`). It is built to work with open-weight models
too, such as Qwen3.8 27B, whose Apache-2.0 weights you serve yourself, on your
own GPU or one rented by the hour. Hosted Claude models are kept as the
baseline the others are measured against. The catalogue is deliberately
bounded, rather than assuming that every model behaves like one API wearing a
false moustache.

**The open-weight model has passed the corpus once.** On 2026-10-19, Qwen3.8 27B on vLLM,
on one rented A100, passed nine of nine cases in 50 turns and about ten minutes,
for roughly $0.31 of GPU time. That is one run, on a corpus that Claude also
passes in full, so it shows that the open model can do this work through this
harness, not that it does it as well. The same day, Sonnet 5.5 and Opus 5.5 in
Claude Code also passed nine of nine, in 136 and 183 seconds, so on this
corpus the open model is as correct and three to four and a half times slower
(RFC-0017 §8.5). RFC-0017 asks for ten trials per case
and a corpus of twenty before any such claim.

**On harder cases it is slower and less reliable.** Six cases with hidden tests
the model never sees, three trials each: after a round of harness changes made
for it, Qwen in `dino` passed 15 of 18 (16 counting runs whose final code passes
the hidden tests), where Opus 5.5 in Claude Code passed 18 of 18 in about a
thirtieth of the time (RFC-0017 §8.6). On a case written to be longer than one
context window, a TOML parser, no Qwen run has yet passed: every one runs out
of turns first (RFC-0017 §8.8). Most of the findings further down were measured
on Claude.

It is also a serious educational implementation of the machinery behind tools
such as Claude Code and Codex, published with its design record, its failures
and its measurements. Several of those measurements went against the design, and
those are written down too.

## Status

`dino` opens an interactive session. It selects a model, builds a provider-native
session, streams each turn, classifies every tool call, enforces an approval
policy in code, runs processes inside an operating-system sandbox, records
everything to an append-only log, and cancels a turn on Ctrl-C without inventing
a terminal event the provider never sent or losing the conversation.

`dino run` is the same machinery as one submission and an exit code, for scripts,
CI and evals.

### What works

- **Three native transports.** OpenAI Responses, Anthropic Messages and Qwen
  Chat Completions, each keeping its own conversation state so continuation does
  not lose reasoning items or content ordering. Recorded parser tests
  throughout, and a cross-provider conformance suite drives all three over a
  real socket and asserts the same normalised events from each: three wires, one
  semantics. Only Anthropic has been driven against a live endpoint, so what the
  suite proves is that the adapters agree, not that a provider accepts what they
  send. The Qwen adapter has since been driven against vLLM serving Qwen3.8 27B;
  see below.
- **Seventeen tools.** `read` returns bounded, numbered, fingerprinted ranges.
  `search` is literal and ignore-aware with explicit totals, over the workspace,
  a directory or one file. `list` shows what is in the workspace through the
  same ignore rules, with `all` to see what those rules hide. `apply_patch` replaces one exact occurrence and refuses an
  ambiguous edit, or one to a file that changed since the model last saw it,
  and does so before anyone is asked to approve it.
  `write_file` creates a file, or replaces one the model has read. `exec` runs
  one program with one argument vector, no shell; `shell` runs one command line
  through `sh -c` in the same sandbox, approved line by line, and says so when a
  line wrote a tracked file, since such an edit skips the hooks, the stale-file
  check and the logged diff. `cargo` runs a closed set of
  subcommands and returns parsed diagnostics, so an `E0308` arrives as a level,
  a code, a file, a line and a column rather than as a page of compiler output.
  In a workspace with a `rust-toolchain.toml` it runs through `rustup run
  <channel>`, whatever `cargo` is first on PATH, and the result names the
  toolchain. A test run that ran no test, a filter that matched nothing, says so
  and is not taken for a pass.
  `report_blocker` lets the model stop and say a task contradicts itself,
  rather than bend a test to fit. `todo` keeps a checklist for a task of
  several steps, shown in the transcript as it changes. `remember` appends a
  dated note to `~/.config/dino/memory/`, one file for you and one per workspace,
  both read back into later sessions, without asking. `skill` loads one of the skills in
  `~/.config/dino/skills/`, an installed plugin or the repository's `.dino/skills/`,
  folders with a `SKILL.md` as Claude Code uses them, or the built-in
  `plugin-dev`; only their names and descriptions sit in the system prompt. `github` reads the checkout's own issues, pull requests
  and CI (`pr_checks`, `checks_wait` until no check is pending, `run_list`,
  `run_view` with `log_failed`) through a fixed set of read-only `gh` commands,
  run by `dino` rather than by a confined process, and is offered only where
  `gh` is installed. `code` asks rust-analyzer for a definition, the
  references, the hover text (type, signature and docs), the implementations,
  or the workspace's items matching a name, given a path, a line and the
  identifier on it. It answers as `search` does, `path:line:col` with the
  line's text, at most 100 locations and the total, and unlike `search` it
  follows re-exports and trait methods and tells two items of one name apart.
  One rust-analyzer is started on the first call, inside the sandbox with
  `checkOnSave` off, and killed when the session ends; a call waits up to 90
  seconds for it to finish indexing and says so when it had not. Its own file
  watcher reports an edit some time after it lands, so each call first sends it
  every Rust file changed since the last. It is classed read-only, but loading
  a workspace runs its build scripts and procedural macros, confined as
  `cargo check` is. It is offered only where rust-analyzer runs: through rustup
  under the channel a `rust-toolchain.toml` pins, or the first on PATH that
  answers `--version`, since the rustup proxy is on PATH whether or not the
  component is installed. It has run under Seatbelt, not yet under Landlock.
  Evals leave it out unless asked for with `dino eval --code`, and whether it
  saves reads on the hard corpus has not been measured. `web_fetch` reads one URL as text, HTML rendered, and asks per
  host, because a URL can carry workspace text out; a redirect to another host
  is refused rather than followed past that approval. `web_search` finds pages
  by query and returns titles, URLs and snippets; reading one is still
  `web_fetch`. On Claude and GPT it is the provider's own search, which runs
  inside the response where no call can be stopped first, so it is left out of
  the request until the session has been allowed it: the first request asks,
  once, offering this session, remember or refuse, and the answer holds for the
  session. Each search the provider ran is a line in the transcript and the
  log, and goes into the spend ledger at the published $10 per thousand; a
  turn Anthropic pauses mid-search is sent back and continued, four times at
  most. For other models it is a tool through the engine `[search_backend]`
  names in the user file (`engine` of `brave`, `kagi` or `searxng`, `url` for a
  SearXNG instance, `key_env` naming the variable that holds the key), asked
  once a session as every query goes to the one host. `web_search = false`
  turns it off; `minimal`, read-only sessions and evals have none. Neither the
  provider searches nor any engine has been driven against a live endpoint:
  the adapters are tested on recorded streams shaped from the providers'
  documentation, the engines against a local server. `ask` puts up to four
  questions to the person in the middle of a turn, two to four options each,
  the recommended one first, several where `multi_select` says so, and a line
  of the person's own: one key per option at the terminal, buttons on the
  `serve` page. Under `dino run`, `--keep-going` or `/auto` it answers at once
  that no one is there to ask, and the model is told to take the recommended
  option and say so. The questions and answers are in the session log as the
  call and its result.
- **Approval enforced below the model.** Every call is classified read-only,
  mutating, process or network. Read-only calls proceed, and so do git commands
  that only read (`status`, `log`, `diff`, `show`, `rev-parse`, `rev-list`,
  `merge-base`, `blame`, `ls-files`, `ls-tree`, `branch --list`), through
  `exec` or as a `shell` line of them piped into `head`, `tail`, `grep` and
  the like. Anything else asks, and a session
  rule is keyed on the tool and the resolved target, never on a description of
  what a command probably does. A refusal returns to the model as an ordinary
  tool result under its original call ID, with what the person typed instead,
  if anything. The prompt takes one key or the arrows; keys typed before it
  appeared are discarded and unknown keys ignored. Beyond once and always, it
  offers every pending call of the model's turn (`t`), one program whatever its
  arguments (`p`, for `exec` and `cargo` but never a `shell` line), and every
  process this session (`s`, still sandboxed), and every edit in the workspace
  this session (`e`); `approvals = "accept-edits"` in the user file, or
  `--accept-edits`, starts there, and `accept-sandboxed` starts at both `e`
  and `s`. Edits to files that change what other programs
  run, such as `.cargo/config.toml` or `.git/hooks`, still ask. An edit's prompt shows its diff
  before it is applied, numbered from the file with two lines of context and the
  changed words picked out. Answering `r` keeps the rule for the
  workspace in `~/.config/dino/approvals/`, outside the repository, so a checkout
  cannot approve its own commands; the file is plain JSON, to read or prune.
- **A line-based session.** Not an alternate-screen interface, deliberately: the
  transcript belongs in the terminal's scrollback, where a person goes to find
  what the agent did an hour ago and where selection and copying still work.
  Each call is one line, `✓ $ cargo test · 7 passed`: an icon for its kind, a
  mark for running, done, failed or refused (by you, or blocked by policy), and
  a run of reads, lists, searches and `code` lookups folded into one `explored` line. The line
  is redrawn in place only while it is still the last one written. Beneath it,
  while a turn runs, one status row gives the model, the context used, the
  submission's tokens with the cached share, the session's cost at list price,
  the elapsed time and the interrupt key, and is cleared
  before anything else is written. Under `--plain` every line is written once,
  in order, as before. Paste arrives as one message; alt-enter or a
  trailing backslash starts a new line without sending. While a turn runs, Esc
  interrupts it, and a line typed and entered goes to the model with its next
  tool results, shown in the status row as queued until then; anything entered
  that no tool result came after is sent when the turn ends, and anything typed
  but not entered starts the next prompt. A command entered during a turn, and
  anything after it, waits for the turn to end and then runs on its own.
- **A status line of your own.** `status_line = ["sh", "-c", "..."]` in the
  user file runs a command with the session as JSON on standard input: the
  model, the workspace, its git branch (read from `HEAD`), the context used and
  the window, the submission's tokens, the session's cost, what the turn is
  doing and for how long, and how many messages are queued. Nothing typed or
  said is in it. Its first line, with escape sequences and control characters
  taken out and cut to the terminal's width, takes the place of the built-in
  row while a turn runs, refreshed at most once a second on a task of its own,
  and is printed above each prompt, which a slow one holds back by up to half a
  second. A run that fails, prints nothing or takes
  more than 500 ms leaves the built-in row in place, and prints nothing at the
  prompt. It runs outside the sandbox, which is why only the user file may set
  it, and under `--plain` it does not run. Tested with `sh` scripts standing in
  for one; not yet tried in a live session.
- **Resumable sessions.** `dino --resume` continues the most recent conversation
  in the workspace, or a named one. What is persisted is the adapter's own native
  history rather than the session log, because the log holds normalised events
  and rebuilding a provider's content ordering from those would reconstruct
  something plausible rather than something identical. A state from another
  provider, model or payload version is refused rather than half-loaded.
  `--fork` with `--resume`, or `/fork [name]` in a session, carries on in a
  copy with its checkpoints and leaves the original as it was; `/resume` lists
  forks under their parent, and the parent and the number of submissions it
  shares are kept in `.dino/sessions/<id>.fork.json`.
- **Checkpoints and `/rewind`.** In a git work tree, an interactive session
  records the workspace before and after each submission, other than a plan,
  as commits on `refs/dino/checkpoints/<conversation>/`, built through a
  temporary index so that `HEAD`, the index and the stash never move. Tracked
  and untracked files are captured, edits made through `exec` included; ignored
  ones, such as `target/`, are not, and `/rewind` says so. `/rewind` lists the
  conversation's messages and `/rewind <n>` shows what going back to before one
  would do, then takes conversation, files or both. Files go back only where
  this conversation changed them and nobody has since; anything else changed is
  named and left alone. The conversation goes back to a copy of the adapter's
  state kept beside each checkpoint in `.dino/checkpoints/`, and later
  checkpoints go with it. Each copy is the whole conversation so far, so a long
  one costs disk roughly in the square of its length. A files
  rewind is itself recorded as a checkpoint, so going back to that undoes it.
  A conversation's checkpoints are pruned 14 days after its last. A submission
  cut off before its second snapshot cannot tell its edits from anyone else's,
  so they are left alone. `dino run` takes none, and submodules are not
  restored. Tested against real repositories, and once end to end against a
  scripted local endpoint; not yet in daily use.
- **A context budget.** A session used to grow until the provider refused the
  request and then keep refusing, without saying why. It now watches reported
  input tokens against the model's window, or the smaller one a self-hosted
  server reports it was started with, says so once at 70%, and
  past 85%, or when the next turn might not fit, hollows out the oldest tool
  results and the long arguments of the calls that made them, such as a whole
  file sent to `write_file`. It keeps the calls, the text and every call ID,
  with a marker naming what went, and refuses a later call that copies a
  marker in place of real text. A turn cut off because the window filled is
  elided and carried on rather than ending the run. Elision rather than
  summarisation: no extra request, deterministic, and it does not quietly
  rewrite what the model believes happened. Summarising is `/compact`, asked
  for by a person and starting a fresh conversation, never done behind one.
- **An outline of the workspace.** In a Cargo workspace the system prompt lists
  each Rust file with its public items, found by a line scan and capped at 4 KiB,
  so the model can go straight to a file instead of listing and searching first.
- **Instructions.** `~/.config/dino/instructions.md` for your own rules, then
  any `AGENTS.md` between the git repository's root and a workspace inside it,
  outermost first, then the workspace's `AGENTS.md` and `.dino/instructions.md`.
  A directory with no `AGENTS.md` gives its `CLAUDE.md` instead. Your own file
  is capped at 16 KiB and a repository's at 64 KiB; each is named when a session
  starts, a cut one with how much was kept, and the model is told where it
  stops and, for a workspace file, to read the rest. They go below the built-in
  rules and cannot change approvals or the sandbox. Evals read none of them, so
  a personal file cannot move a measurement.
- **Review.** `dino review` reviews the uncommitted changes, and `dino review
  --base main` the commits since a base, for correctness bugs or a `--focus` of
  your own. Dino takes the diff itself and runs the model read-only, so a review
  cannot change anything; findings come back as `path:line` with the input that
  shows each one.
- **A second look before finishing.** With `review_model` set in the user file,
  a run that changed the workspace and passed its finish checks is reviewed
  before it ends by that model, at low effort where it offers one, seeing only
  the task, the diff since the run began (64 KiB at most) and the latest test
  and check results: one call, no tools, none of the conversation. Its
  objections, five at most, go back to the model once, to fix or answer. Off
  unless set; `dino eval --review-model <key>` measures it, recording the
  objections and whether the work changed after.
- **Handover for long tasks.** `dino run --handover` has the model keep a plan in
  a `progress` tool and hands the task to a fresh session when one reaches
  `--session-turns` (16) or stops with items pending, at most four sessions and
  never more turns than `--max-turns`. Each new session starts from a seed the
  harness builds: the task, the record, why the last session ended, `git status`
  and the current `cargo check`. RFC-0018; not yet measured against the plain
  loop.
- **Subagents.** `agent` hands a bounded job to a fresh session in the same
  process and returns only its final message, with a line giving its turns,
  tokens, cost at list price, model and session, so a sweep of forty files
  costs the conversation one result rather than forty reads. The child gets the
  system prompt and instructions, none of the conversation, and no `agent` tool
  of its own. Its `preset` is `review` unless the call says otherwise: reading
  only, and read-only whatever the session allows. A `minimal` or `standard`
  child is asked about first, as an edit is, and runs under the session's
  approval mode and plan mode with none of its session grants, so it asks again
  for what it needs, one child at a time. `explore_model` in the user file puts
  a `review` child on a cheaper model, since #200 found reading held up on one;
  a call may name another model only from those configured (`model`,
  `explore_model`, `review_model`, `fallback`). Turns default to the preset's
  and never pass the session's. Consecutive `agent` calls in one response run
  at once, and the status row gives each child's turn. A child starts no MCP
  server, has no schedules or finish checks, and is priced into the session's
  meter and budget. Its log is `.dino/sessions/<parent>/<parent>.<n>.jsonl`,
  named in the result; `dino trace` shows `↳ dino trace <id>` under the call,
  and that id traces the child. Only `standard` offers the tool, and evals never
  do. Tested against scripted models only: not yet driven against a live one,
  and not measured on the corpus.
- **Driving a session from another device.** `dino serve` runs a session with
  no terminal and serves a small page: watch the stream, send a prompt, stop the
  run, and answer approvals and the model's questions from a phone. It listens
  only on loopback or a
  Tailscale address, wants a fresh 256-bit token in a header on every request,
  and offers a page every approval answer the terminal has, leaving the sandbox
  included, except a rule remembered for later sessions.
  The page also lists the workspace's sessions to resume or trace, and moves
  the session to another workspace, but only one listed under `workspaces` in
  the user file or recently used. RFC-0020; the page has not been run in a
  browser.
- **A session in a worktree of its own.** `dino --worktree [name]`, or `dino
  run --worktree`, makes `.dino/worktrees/<name>` in the main checkout on a new
  branch `dino/<name>` (`branch_prefix` in the user file changes the prefix)
  from the commit the session started at, and runs there, in the same
  subdirectory if it started in one; without a name it gets a generated one.
  The banner says which worktree. `/worktree [name]` makes one and moves the
  session into it, as a page's workspace move does: a new conversation there,
  with the old one resumable where it was. When Dino exits, a worktree with no
  change and no commit is removed with its branch, and its `.dino` with it, the
  session log included; one with either is kept and its branch printed. A
  worktree left by a killed process stays until `git worktree remove`. Cargo
  builds in the main checkout's `target`, or in `CARGO_TARGET_DIR` if Dino's
  own environment sets one, so a new worktree does not rebuild everything; two
  sessions building at once wait on Cargo's lock. Approval rules and memory are
  the main checkout's, for any linked worktree, since both are one repository.
  `dino serve` and `dino review` refuse the flag. The worktree bookkeeping is
  tested against real repositories; an interactive session in one, and
  `/worktree`, have not been driven against a model.
- **Reviews from GitHub.** `dino webhook` takes signed `pull_request`
  deliveries and reviews a pull request when it is marked ready, or opened
  ready, in a checkout of its head beside a clone you name, read-only, with the
  file tools only and nothing from the checkout in the prompt. Reviews are
  recorded under Dino's state directory; posting them is off unless
  `webhook.post` is set. See [docs/webhook.md](docs/webhook.md); not yet run
  against GitHub.
- **Driving Dino from a program.** The `dino-sdk` crate is the supported Rust
  surface, and `dino run --json` streams the session log's records for any other
  language. See [docs/sdk.md](docs/sdk.md).
- **A turn budget.** `--max-turns` bounds a submission, 100 by default. The
  model is told the limit in its system prompt, sees the count from half-way, is
  counted down over its last three turns, and is told to make no calls in its
  last, so it can say what is done rather than be cut off. A run that reaches the
  limit anyway keeps its last tool results, and the next message carries them, so
  replying "continue" picks the work up.
- **Loop detection.** The third identical call in a row, or a run of calls
  alternating between the same two, gets a note saying the result will not
  change; a fifth identical call is refused rather than run.
- **Unattended runs check their own build.** In `dino run` and `dino eval`, a
  model that ends its turn while `cargo check` reports errors is sent back once
  with the first of them, and the countdown names them too. An interactive
  session hands the turn to you instead.
- **A workspace's own check.** `verify`, an argument vector such as
  `["sh", "-c", "cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace"]`,
  runs before a task you told to finish may end, and in `dino run`, sending the
  model back once with the output when it fails. It also runs before any
  `exec` or `shell` call that makes a `git commit`, and a failure refuses the
  commit. A project's `.dino/config.toml` may propose it; it runs only once you
  have trusted that exact command for that workspace, asked once at the
  terminal and kept in `~/.config/dino/trusted-verify`, and a changed command
  asks again. `dino config` shows it and where it came from.
- **A reasoning budget for Qwen.** Qwen profiles cap reasoning at 4,096 tokens
  a turn, through vLLM's `thinking_token_budget`. Measured on the four slowest
  hard cases, it gave the same pass rate in 15% less time (RFC-0017 §8.7).
  `thinking_budget` in a config file changes it.
- **A reasoning effort, where a model offers one.** `reasoning_effort` in a
  config file, or `--effort` on a session or `dino eval`, sets `none`, `low`,
  `medium`, `high`, `xhigh` or `max` on Kimi, Claude and GPT. A level the model
  does not list is an error naming those it does; a fallback without it keeps
  its own default. Unset leaves each model's default: low for Kimi K3.1 Pro
  and Haiku, measured to keep their scores at about half the cost, the
  provider's for the rest; an eval records the effort used with every run.
- **A session log, and a way to read it back.** Append-only JSONL holding what
  you asked, the proposed action, the decision, the execution and the result.
  `dino replay` renders a past session through the same renderer the live one
  uses, with `--last N` for the recent exchanges. `dino trace` shows where the
  time went: each submission, turn and call with its input and output (cut to
  2 KiB, `--full` for more), the model's time per turn, each call's run and the
  wait for a person's approval, from the times every log record already
  carries; `--json` for the same as data.
- **Configuration, split by who wrote it.** `~/.config/dino/config.toml` for your
  defaults, `<workspace>/.dino/config.toml` for a project's. The second arrives
  with the repository, so it may set preferences and may **not** set `approvals`,
  `sandbox`, `api_base`, `hooks`, `mcp` or `status_line`: two weaken a boundary,
  one redirects where a credential is sent and three run commands. A project
  file that tries is an error naming the file and the key. No file holds a
  credential at any layer.
- **MCP, stdio only.** `[mcp.<name>]` in the user file starts a local server
  (`command`, plus `pass_env` naming variables to pass through, so no token is
  written into the file). Its tools appear as `mcp__<name>__<tool>` and ask like
  a process, except those listed in `read_only_tools`. Servers run inside the
  sandbox unless `sandbox = false`, which the session banner says. Remote
  servers and catalogues stay out (RFC-0017 §5).
- **Explicit prompt caching, on trial.** `DINO_EXPLICIT_CACHE=1` marks the system
  prompt and the newest message for DashScope's explicit context cache, which
  replaces its implicit one. Published prices make a hit 10% of input instead of
  20%, and a write 125%, which pays once the history is more than about two and a
  half times a turn's new tokens. Whether the Token Plan bills it that way is not
  yet known, so it is off by default.
- **Hooks.** `[[hooks]]` in the user file run after the file tools edit a file,
  inside the sandbox, with `{path}` for the file, `{edition}` for the edition
  of the package it belongs to (from the nearest `Cargo.toml`, 2015 when it
  names none) and an optional `extension`. With `extension = "rs"`, this
  formats every Rust edit:
  `command = ["sh", "-c", "rustfmt --edition \"$2\" --emit stdout < \"$1\" > \"$1.fmt\" && mv \"$1.fmt\" \"$1\"; s=$?; rm -f \"$1.fmt\"; exit $s", "sh", "{path}", "{edition}"]`.
  It goes through standard input because `rustfmt {path}` follows `mod`
  declarations: it fails on a parent written before its children, and
  reformats children the model has not touched. A hook is first tried on a copy
  of the file as it was before the edit, and is skipped when it would have
  changed that too, so a file that was not formatted to begin with keeps the
  lines the model did not touch. The tool result says what ran and what was
  skipped, and says so when a hook changed the file, and a later patch
  still applies if its `old_text` matches the file as the hook left it. A
  `before_end_turn` hook must pass before the model ends its turn, or it is sent
  back once with the output (`cargo clippy` makes a good one); a
  `session_start` hook runs once and what it prints goes into the prompt. A
  `task_end` hook runs when a task ends, finished or not, once the task has run
  `ping_after_seconds` (300 unless set), with `{status}` (`finished`, `failed`,
  `cancelled` or `stopped`) and `{message}` in its arguments and in
  `DINO_STATUS` and `DINO_MESSAGE`. `finished` means the model ended its turn,
  not that the work was checked, and the message gives its last paragraph as
  what it said. Unlike the others it runs outside the
  sandbox, so it can reach a webhook; a failure names the program, never its
  arguments, which may hold a token. A ping is attempted once and not retried:
  a hook that exits 0 ran, which is not proof the message arrived, and a
  process killed before its task ends sends none. For Discord:
  `command = ["curl", "-sS", "--form-string", "content={message}", "https://discord.com/api/webhooks/ID/TOKEN"]`.
- **Hooks around calls and messages.** A `before_call` hook runs once a call
  is classified and before anyone is asked, with `{"call": ..., "action": ...}`
  on standard input. `tool` limits it to one tool, and `program` to an `exec`
  of that program, matched by file name, or a `shell` line whose first word it
  is; `cd x && rm -rf y` starts with `cd`, so to police `shell`, match the tool
  and read the line. Exit 0 hands the call on to the approval policy, exit 2
  refuses it with what the hook printed as the reason the model is given, and
  any other exit refuses it too, naming only the program. It can only refuse:
  a call that would have asked still asks, and `--dangerously-allow-all` does
  not get round it. An `after_call` hook gets the call and its result, and
  what it prints is added to the result under `after_call`. A `prompt_submit`
  hook gets `{"message": ...}` for each message sent, typed, from a page, from
  a schedule or to `dino run`; what it prints goes to the model after the
  message, exit 2 refuses the message with the hook's output shown to the
  person, and any other failure is reported and the message goes anyway. These
  three run inside the sandbox, for at most 60 seconds each. An
  `awaiting_approval` hook runs outside the sandbox, as `task_end` does, once a
  question has gone `ping_after_seconds` unanswered, with `{tool}` and
  `{message}` in its arguments and `DINO_TOOL` and `DINO_MESSAGE`; the message
  names the workspace and the tool, never the call's arguments, and the
  question goes on waiting. It fires once per question. All four are tested
  against stand-in tools, policies and approvers, not yet in a live session.
- **Schedules.** In a session, `schedule_create`, `schedule_list`,
  `schedule_update` and `schedule_delete` set a message to be sent into this
  conversation later: once after a `delay` (`20m`, `1h30m`), once `at` a time
  (`2026-11-04T09:00`, an instant with an offset, or the next `15:30`), `every`
  interval of a minute or more, `daily` at `HH:MM`, `weekly` on named days
  (`mon,thu 09:00`, `weekdays 08:30`), or by five-field `cron`, all read in an
  IANA `timezone` (this machine's unless given) and following its clock changes.
  Each is a file in `.dino/schedules`, so it survives a restart. What comes due
  is sent between submissions as a message of its own, marked as scheduled
  rather than typed; one that falls due during a run waits for the run to end.
  Under `dino serve` it is sent within a few seconds of falling due, a page's
  resume sends what waits for the conversation resumed, and a move to another
  workspace leaves this one's schedules behind for the next session here. At the
  terminal the line editor cannot be interrupted, so it is printed at once and
  sent when you next press Enter. A schedule belongs to the conversation that
  set it: if no session has that conversation open, it waits, a session in the
  workspace names it at startup, and `/resume <id>` sends it. A recurring one
  missed for a while is sent once, not once per miss. Creating, changing or
  deleting one asks first, `--accept-edits` included, and a read-only session
  refuses it. Every delivery is appended to
  `.dino/schedules/deliveries.jsonl`, and a record means the message was handed
  to the conversation, not that the work it asks for was done. Delivery is not
  exactly-once: the record is written just before the message is sent, so a
  process that dies between the two loses that one, and two sessions with the
  same conversation open can both send it. `dino run`, a handover, `dino
  review` and evals have no schedule tools, since nothing would be open to
  receive what comes due.
- **Presets.** `--preset` or `preset = "..."` in a config file picks the tools a
  session offers. `standard`, the default, offers everything. `minimal` offers
  `read`, `search`, `list`, `apply_patch`, `write_file`, `exec`, `shell`, `cargo`
  and `report_blocker`, and starts no MCP server: a short list for a small model.
  `review` offers only reading (`read`, `search`, `list`, `github`, `web_fetch`,
  `skill`, `todo`, `report_blocker`), runs read-only whatever a file says,
  refuses a contrary approval flag, and takes 40 turns unless `max_turns` or
  `--max-turns` says otherwise; `dino review` uses it. A tool a preset leaves
  out is absent, not refused, and only `standard` has schedules and `ask`. The system
  prompt's general guidance still names tools a preset may have removed.
- **Plugins.** A plugin is a directory with a `dino-plugin.toml` naming it, a
  semver `version`, a `description` and an `engines` range of Dino versions,
  and contributing any of skills (folders under `skills/`), slash commands
  (`commands/<name>.md`, as below), `[[hooks]]` and
  `[mcp.<name>]` tables shaped as in the user file, and an `instructions` file
  read into every session's prompt. `{plugin}` in a command is the installed
  bundle's directory. `dino plugin install` takes a directory, a git URL
  (`git+<url>#<rev>` pins one) or `name[@version]` from an index, prints
  everything it contributes, the commands its hooks and servers run included,
  with its digest, and asks. With no terminal to ask at it refuses unless
  `--checksum` names that digest, so a model installing one from chat (an
  unconfined command, approved each time) installs exactly the files the
  person was shown. `list`, `enable`, `disable` and `uninstall` do what they
  say, and changes take effect from the next session. Bundles are copied to
  `~/.local/share/dino/plugins/` (`$XDG_DATA_HOME`), not the config
  directory, because a sandboxed hook cannot read `~/.config/dino` and must
  run its plugin's scripts; what was approved is recorded in
  `~/.config/dino/plugins.toml`, which no sandboxed process can read or write,
  and a plugin whose files no longer hash to it is not loaded, with a warning.
  Only the person's own directories are consulted: a repository cannot
  install, enable or point at a plugin, and `plugin_index` is user-file only.
  A plugin's hooks run after the user file's, and an MCP server whose name is
  already configured is left out. `dino config` names the plugins loaded.
- **Creating a plugin.** `dino plugin new <name>` writes a bundle that
  validates as it stands; `dino plugin validate <dir>` names every problem at
  once, or prints what it contributes and its digest. The built-in
  `plugin-dev` skill takes a model through writing, validating and installing
  one from chat, then checking `dino plugin list` and `dino prompt` for it.
  A plugin loads when a session starts, so the session that wrote it does not
  have it.
- **A plugin index.** `plugin_index` in the user file, or `--index`, names a
  JSON index by path or http(s) URL: each plugin's name, description, optional
  icon, and versions with an `engines` range, a `source` (a directory beside
  the index, or `git+<url>#<rev>`) and the `checksum` its bundle must hash to.
  `dino plugin search [word]` lists it with the newest version made for this
  Dino; `dino plugin install name[@version]` refuses a bundle that does not
  match its checksum, or a version whose range excludes this Dino. `dino plugin
  validate-index` checks an index, and every bundle it names by directory
  whole; git sources are not fetched. No public index exists;
  [examples/plugins](examples/plugins) is one with one plugin, checked by the
  test suite.
- **An eval harness.** `dino eval` runs a corpus of cases: a fixture workspace, a
  prompt, and assertions about the outcome. Assertions decide pass or fail;
  metrics decide nothing and are read back out of the session log, which is also
  how the log's sufficiency gets tested. A case may carry hidden tests, laid
  over the workspace only after the run, and protected paths the model may not
  change. `--without <tool>` hides a tool as completely as if it had never been
  built, which is how several of the findings below were obtained. `--code`
  adds the `code` tool, which evals otherwise leave out, and records that it
  was asked for.
  `scripts/bench.sh` runs cases through `dino` on a self-hosted model and
  through Claude Code as a baseline, and `scripts/analyse-bench.py` mines the
  logs (see [evals/README.md](evals/README.md)).

### What is enforced, and what is not

On macOS and Linux every process runs inside an operating-system sandbox that
confines writes to the workspace: Seatbelt on one, Landlock on the other, behind
one trait. **Neither confines reads in general.** A build script can read most of
the machine; what it cannot do is write outside the workspace or open a
connection. But its output is sent to the model, and with a hosted model that is
a transmission, so both sandboxes deny reads of known credential locations such
as `~/.ssh`, `~/.aws` and `~/.config/dino`. Landlock only grants, so on Linux the
helper grants reads around each of them; a file created later beside one of
them in an enclosing directory is unreadable until the next session. RFC-0009 section 2 explains why a general read allow-list was rejected
rather than attempted badly.

The two are not identical and are not labelled as though they were. Seatbelt
denies the network except loopback, so a test can start a server on
`127.0.0.1:0` and talk to it; Landlock ABI 4 denies TCP, loopback included,
because it can restrict ports but not addresses, and leaves UDP open, so it says
`TCP denied` rather than `network denied`. Making the weaker one wear the
stronger one's words is the failure that document exists to avoid.

One consequence is load-bearing. RFC-0001 lists automatic commits, pushes,
deployments and purchases as non-goals. Under confinement `git push` fails with
`connect to host github.com port 22: Operation not permitted`, because the
sandbox refused the socket rather than because its name is on a list. There is no
list. In a session a person is watching, `exec` and `shell` may ask to run one
command unconfined, with a justification: the prompt says so in warning colour,
offers only "once" or "refuse", and no rule, saved or session, ever covers such
a call. Evals and probes never offer it.

The one opening is for dependencies. The `cargo` tool's `fetch` and `add` run
in the same confinement with outbound TCP to port 443 and writes to Cargo's
registry and git cache allowed, and nothing else. Their approval prompt ends in
`(network: HTTPS, Cargo cache)`. Every other Cargo command still runs
`--offline`. Port 22 stays shut, so `git push` still fails.

Paths can be **protected**: `protected = ["tests"]` in a config file or an eval
case. The file tools refuse them everywhere. On macOS, Seatbelt also refuses
them to every process. Landlock cannot carve a read-only hole out of a writable
tree, so on Linux `dino` copies them before each process and puts them back
after it, removing anything added beneath them, and the tool result names what
it restored. That undoes a write rather than preventing it: until the process
exits, what it wrote is there. `dino` says which kind of protection is in force
when a session starts.

A linked worktree's `.git` is a file naming a directory in the main checkout's
`.git`, where its index, objects and refs live. In one, processes may also write
that directory and the repository's `objects`, `refs` and `logs`, which is what
`git add` and `git commit` need, but not its `config` or `hooks`. Seatbelt also
refuses the worktree's `config.worktree`; Landlock cannot carve it out, so on
Linux a process may write it, and git reads it only where the repository has
`extensions.worktreeConfig` set. The Linux side of this has not been run. A
`.git` file is believed only when the directory it names names the checkout
back, so a checkout cannot grant itself somewhere else.

Some paths are protected from processes whatever the configuration says:
`.git/hooks`, `.git/config`, `.cargo/config.toml`, `rust-toolchain.toml`,
`.envrc` and `.vscode`. Other programs run those later, outside the sandbox, on
the next commit, build or `cd`, so a build script that wrote one would have
escaped containment without breaking it. The file tools may still edit them,
under an approval that names the path.

On every other platform the sandbox is unimplemented and Dino refuses to run
any process rather than quietly running it unconfined. `--sandbox none` remains
available, is never the default, appears in the approval prompt as `unconfined`,
and is written into the session log. Windows is not a target.

### What does not exist yet

Context relief for OpenAI, whose server-side continuation
keeps no local history to reduce, and which wants a live credential to verify
rather than merely to write. Rollback outside a git work tree: checkpoints are
git objects, and a shadow copy of the workspace would be a worse version of git.
Resuming *from* a log as opposed to replaying one, which
RFC-0014 section 2 argues cannot be done honestly. A conformance run against a live
endpoint: the suite exists and has only ever seen recorded traffic. `dino probe`,
which would let you run it against your own endpoint, is RFC-0017's next step.
 Signing in with a Claude
subscription: the Anthropic profiles take an API key and nothing else.

These are missing features. None is delegated to the system prompt and none is
claimed to be present.

## What the corpus has changed

The eval corpus began as nine cases, all of which pass against
`claude-sonnet-5`, and is now twenty: the hard cases with hidden tests, a case
whose tests contradict its prompt, and a long TOML parser in one piece and in
three stages. It exists to answer questions this repository would otherwise
settle by argument, and it has overruled the argument several times.

**A missing capability, not a missing syntax.** The one `exec` call across six
cases was `find . -name "*.rs"`. Not a pipeline: a directory listing, which
nothing else offered. `list` was built on that, and re-running the same corpus
took `exec` to zero. A later run caught `exec find . -name .dino`, because `list`
respects ignore rules and so cannot show what they hide; it now takes `all`.

**`search` earns its place, and only at scale.** Withheld on a ten-file crate it
cost nothing, which was a finding about the corpus rather than about search.
Withheld on a twenty-nine-module one it cost 41% more tokens and the model
reached for `exec grep`.

**The diagnostic gate was built, argued for, and withdrawn.** It tracked whether
an edit batch was converging. Two ablations at two workspace sizes found it cost
turns and tokens and changed no outcome, because `cargo check` already names the
failing files and so its verdict added nothing about *where*. On the case built
to be its best scenario, removing it made the run two turns and 8,560 tokens
shorter. The code and RFC-0011 stay; it is not in the tool set.

**A tool surface has a price.** A leaner one cost 26% fewer input tokens for
identical outcomes, well outside the measured 6.6% run-to-run noise floor.

**Two models solve it identically on paper and differently in fact.** Sonnet and
Opus both pass nine of nine. On the case built so that reading everything is
expensive, Opus read all thirty-one files and Sonnet read five, for the same
correct result and 2.6 times the tokens; across the corpus Opus cost $2.04 to
Sonnet's $0.58. Every assertion missed that difference and the metrics carried
it, which is the clearest argument yet for keeping the two apart.

**An open model needs a different harness, not a different prompt alone.** The
hard bench against Qwen found faults Claude never showed. It went round in
circles, undoing and redoing the same edit, so an edit that puts a file back to
an earlier version now says so. It lost a run to a dropped connection, so a
broken stream is retried. It filled the window with its own writes, not with tool results, so old call
arguments are elided too. Given an unlimited reasoning budget it spent it, for
no gain in correctness. And on the long case it ended every run at the turn
limit: across 917 turns, four in five made a single call and up to half only
looked at something. The system prompt now says that each response costs a
turn and that independent calls belong together. Whether that helps is for the
next bench (RFC-0017 §8.8).

Two rules the corpus applies to itself. A case where nothing changed fails even
if the code compiled, unless its deliverable is an answer rather than an edit.
And cases run unattended, therefore inside the sandbox, because unattended and
unconfined is the worst combination here.

## Models

The catalogue is explicit data rather than inference from a URL or a model-name
substring. An adapter may expose less than a model can do and never more.

| Key | Provider | Model | Status |
|---|---|---|---|
| `kimi-k3.1-pro` | Qwen Chat Completions (Moonshot) | `kimi-k3.1-pro` | **default**, development, hosted |
| `kimi-k2.7-code` | Qwen Chat Completions (Moonshot) | `kimi-k2.7-code` | development, hosted |
| `deepseek-flash` | Qwen Chat Completions (DeepSeek) | `deepseek-flash` | development, hosted |
| `qwen3.8-27b` | Qwen Chat Completions | `qwen3.8-27b` | development |
| `qwen3.7-max` | Qwen Chat Completions (DashScope) | `qwen3.7-max` | development, hosted |
| `terra` | OpenAI Responses | `gpt-5.6-terra` | development |
| `claude-opus` | Anthropic Messages | `claude-opus-5` | supported |
| `claude-sonnet` | Anthropic Messages | `claude-sonnet-5` | supported |
| `qwen3-coder-480b-a35b` | Qwen Chat Completions | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | development |
| `qwen3-coder-next` | Qwen Chat Completions | `Qwen/Qwen3-Coder-Next` | development |
| `qwen3-coder-30b-a3b` | Qwen Chat Completions | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | development |
| `qwen3.6-27b` | Qwen Chat Completions | `Qwen/Qwen3.6-27B` | development |
| `qwen3.6-35b-a3b` | Qwen Chat Completions | `Qwen/Qwen3.6-35B-A3B` | development |
| `qwen3.6-35b-a3b-abliterated` | Qwen Chat Completions (Ollama) | `huihui_ai/qwen3.6-abliterated:35b` | development, local |
| `qwen3-8b` | Qwen Chat Completions | `qwen3:8b` | development, not a coding target |
| `qwen3.7-plus` | Qwen Chat Completions (DashScope) | `qwen3.7-plus` | development, hosted |

`supported` means the corpus has passed against a live endpoint, which so far is
true of the two Claude profiles and nothing else. The rest have passed the wire
conformance suite and no live run; RFC-0017 says what promotes them.

`kimi-k3.1-pro` is the default by the decision in `evals/MODEL-CHOICE.md`,
which also says when Sonnet 5.5 is the better choice. It has an endpoint of its own,
`https://api.moonshot.ai/v1`, and its key in `MOONSHOT_API_KEY`; `grok-4.7`
likewise has `https://api.x.ai/v1` and `XAI_API_KEY`. `api_base` and
`QWEN_API_KEY` never apply to them, so neither key can reach another provider.
`kimi-k2.7-code` shares that endpoint and key; it always thinks and offers no
effort setting. `kimi-k3.1-pro` runs at low effort unless something sets
another, having matched the provider's default score at half the cost per
passed task (#195); `--effort high` gives the old behaviour back.
`deepseek-flash` has `https://api.deepseek.com/v1` and `DEEPSEEK_API_KEY`, and
takes Kimi's effort controls: `none`, `low`, `high` or `max`.

`qwen3.8-27b` is the open-weight choice: anyone can serve exactly the model
the corpus measured. It has no endpoint of its own. Give it
one with `--api-base`, `QWEN_API_BASE` or `api_base` in the user config file,
and serve the weights under the name `qwen3.8-27b`. Its reasoning is budgeted
at 4,096 tokens a turn, as measured; its sampling is left to the server until
something has measured that too.

Qwen's reference serving stacks are vLLM and SGLang. Ollama and other local
runtimes may follow once they pass the same conformance suite. `qwen3-8b` is
present so the loop can be driven by real inference on a laptop; it is not a
coding target and never will be. `qwen3.6-35b-a3b-abliterated` is the same
Qwen3.6 35B-A3B weights with their refusals ablated, as Ollama tags them. It
speaks Ollama's dialect, where `reasoning_effort = "none"` is the one thinking
switch honoured, and it defaults to Ollama on this machine, so it needs no key
and no `--api-base` unless the server is elsewhere. Pointed elsewhere, it sends
`OLLAMA_API_KEY` if set, for an Ollama behind an authenticating proxy such as
Open WebUI's `/ollama/v1`; `QWEN_API_KEY` never goes to it.

`qwen3.7-plus` is Alibaba's hosted model, for anyone without a GPU. It speaks
DashScope's dialect: thinking controls at the top level, no vLLM extensions,
sampling left to Alibaba. A personal Token Plan serves it at
`https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`, with
the plan-specific key (`sk-sp-...`) in `QWEN_API_KEY`. The older Coding Plan
uses `https://coding-intl.dashscope.aliyuncs.com/v1` and allows interactive
sessions only, which rules out `dino run` and `dino eval`. Driven live on
2026-10-23; not yet through the corpus.

## Using it

```console
cargo install --path crates/dino-cli --locked
```

That installs two binaries: `dino`, and `dino-confine`, which is the Linux sandbox
helper. They must sit together, because `dino` looks for the helper beside itself;
`cargo install` puts both in the same directory, and `DINO_CONFINE` overrides for
a packager who does otherwise. Without the helper, Linux refuses to run any
process rather than running it unconfined.

```console
dino models
dino prompt --model claude-sonnet
```

Qwen3.8 27B needs a server of your own. This is the configuration that has
actually run, on 2026-10-19: vLLM 0.32.0 (the CUDA 13 image; the `-cu129` image
fails to start on a missing `libnvrtc.so.13`) on one 80 GB A100 rented from
Runpod at $1.81 an hour. The weights take 51 GiB, and a 64K context leaves room
for about four full-length requests at once. The first start downloads the
weights and took about seven minutes. A 48 GB card does not fit the weights
unquantised, and nothing smaller has been tried.

```console
vllm serve Qwen/Qwen3.8-27B --served-model-name qwen3.8-27b \
  --max-model-len 65536 --api-key "$VLLM_KEY" \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-prompt-tokens-details
```

The last flag makes vLLM report how much of each prompt it served from its
prefix cache, which it does by default but does not otherwise say. Without it
every session reports zero cached tokens. Measured 2026-10-20: a repeated
3,056-token prefix came back with 2,352 tokens cached.

```console
export QWEN_API_BASE=https://<pod>-8000.proxy.runpod.net/v1
export QWEN_API_KEY="$VLLM_KEY"
dino
```

A rented server is public, which is what `--api-key` is for. This is one
tested configuration, not yet the per-tier quickstart RFC-0017 owes.

The other profiles need their provider's credential: `MOONSHOT_API_KEY` for
the default, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `QWEN_API_BASE` for the
Qwen profiles without a hosted endpoint. A missing one fails before any request
is sent, naming the variable.

`fallback` in the user file names the models to continue on, in order, when a
provider refuses the account: a spent balance or quota, a lapsed plan. A
dropped connection or a rate limit is retried instead. Behind the default,
`fallback = ["qwen3.7-max", "claude-opus-5.5"]` hands an empty Moonshot
balance to the flat-rate Token Plan first and to Opus last; a single name is a
list of one. Every model in it needs its credential when the session starts,
so a missing key fails then rather than at the moment of need. `dino eval` and
`dino probe` never fall back.

```console
export ANTHROPIC_API_KEY=...
dino --model claude-sonnet
```

Or put the model in `~/.config/dino/config.toml` and run `dino`. `dino config`
prints every setting and where its value came from. `dino prompt` prints the
system prompt a run would send, so its cost can be read rather than guessed;
`dino prompt --tokens` estimates instead what each part of it and each tool's
schema takes.

Inside a session: `/help`, `/status`, `/log`, `/exit` (or a bare `exit` or
`quit`); `/clear` for a new conversation, `/model <key>` to switch model (in a
new conversation, since history does not move between models; add `--default`
to start later sessions on it too), `/resume [id]` to list or continue a
saved one, `/fork [name]` to carry on in a copy, `/rewind [n]` to go back to
before a message, `/diff` for the working tree, `/schedules` for the workspace's
schedules, `/worktree [name]` to carry on in a git worktree of its own,
`/serve [port]` to drive the session from a page as well (as `dino serve` does,
on the Tailscale or loopback address; `/serve stop` ends it; a turn a page
starts asks its approvals there, one you start asks at the terminal), `/cost`
for requests, tokens and cost, `/context` for what fills
the window and `/expand [n]` for a call's whole result. `/context` takes the
total from what the provider counted for the last request and gives each part,
the system prompt piece by piece (each instructions file, the outline, memory,
the skill list), each tool's schema with MCP grouped by server, and the
conversation as your messages, the model's replies and calls, and tool results
with how many were elided, as an estimate at four bytes a token, labelled as
one; then what is free and where Dino warns, elides and compacts. An OpenAI
conversation is held by the provider and is not itemised. The serve page has
the same under `context`, refreshed when a submission ends. `/expand` is the
latest call, `/expand 2` the one before, read back from the session's log, so
a result the transcript folded into an `explored` line or cut short is shown
whole. Prices are list prices kept in the model profiles (`dino models --json`),
cached input and cache writes at their own rates. A session says what it cost
when it ends, along with today's total in UTC, which every session appends to
`$XDG_STATE_HOME/dino/spend/<date>.jsonl` (`~/.local/state/dino` without it).
Evals do not. A `[budget]` table in the user file, with `session_usd`,
`daily_usd` or both, warns once at `warn_at` of either (0.8 unless set) and,
when one is spent, asks before the next request; yes carries on as far again,
and with nobody at the terminal the run stops. Evals ignore it; `dino eval
--max-usd` stops a corpus at a ceiling of its own.
A submission is a task, and a message can set its limits: `max $50`, `max 1
hour`, `max 90 minutes`. Naming one leaves the other open; naming none uses
`task_usd` and `task_minutes` from `[budget]` (20 and 240 unless set). Dollars are
list price since the task began, and both are checked before each request. The
dollar limit stops a task while there is still room for another request and the
wrap-up, each estimated at the last request's cost, so the wrap-up lands inside
it; a limit smaller than one request cannot be kept. At a
limit the task is asked once, with changes refused, what is done and what is
left, with the results of the calls it last made, and a `dino run --handover` chain starts no further session. `--max-cost 3`
sets the dollar limit from a script as a ceiling: a message may lower it, but
cannot raise it or, by naming only a time, remove it. A run stopped at a limit
exits 1. A message that
names a limit or says to see it through ("keep going", "until it's done",
"finish the ...") also sends the model back when it ends its turn after working,
until a turn does no work or it calls `report_blocker`; and such a task fetches
first, and tells the model when the branch is behind `origin`'s main. Such a task is
also reviewed once before it ends, by `review_model` if set and by the model
running it if not; a review that finds a changed threshold, baseline or test
assertion beside a verdict written into a document asks for the result under
both readings. A task told to finish that ends on a question is sent back once
to proceed with its recommendation. `/auto`, `--keep-going` or `keep_going =
true` makes every submission such a task, and after a handback that proposed a
next step, a bare "go", "yes" or "letsgooo" continues it as one.
`/compact` asks the model for a structured summary, with changes gated off,
starts a fresh conversation and puts the summary ahead of your next message;
the old conversation stays resumable in full. `auto_compact = true` in a config
file does the same on its own after any submission that fills the window past
70% or `auto_compact_tokens` (200,000 unless set). Unless `auto_compact = false`,
a task seen through that ends past either mark is compacted with no request:
its last report and `git log main..HEAD` go ahead of the next message. `/plan <task>` investigates read-only and ends in a numbered plan; edits and
processes are refused below the model until you answer `y`, `n` drops it, and
anything else is feedback for another round.
Ctrl-C cancels the current
turn and keeps the conversation; Ctrl-D leaves. Paste a stack trace and it
arrives as one message; end a typed line with a backslash to carry on.
`@src/lib.rs` in a message attaches that file as `read` returns it, so the model
can edit it straight away, and Tab completes the path; `@src/` attaches a
listing. `@~/Desktop/shot.png` attaches an image, from anywhere since you named
it, for profiles that take images; PNG, JPEG, GIF and WebP up to 5 MiB. History
persists to `.dino/history` and the conversation to `.dino/sessions`, so
`dino --resume` picks it up where you left it and `dino replay` shows what
happened. Ctrl-R searches that history backwards, Ctrl-G opens the prompt in
`$VISUAL` or `$EDITOR` (`vi` without either) and puts what you save back at
the prompt to send, and Ctrl-V with an image on the clipboard saves it under
`~/.local/state/dino/pastes/` and types its `@path`, so a screenshot attaches
without saving it first; with no image Ctrl-V does nothing, and Ctrl-Q is the
quoted insert it used to be. On macOS the image comes through AppleScript (`the
clipboard as «class PNGf»`), which converts a screenshot's TIFF; that has been
tried with a PNG and a TIFF on the clipboard. On Linux it is `wl-paste` under
Wayland and `xclip` otherwise, neither of which has been run. Pastes are not
deleted.

`!cargo test` at the prompt runs that line through `sh -c` in the workspace as
you, outside the model, the approvals and the sandbox, since you typed it. Its
output streams as it runs, Ctrl-C stops it, and the line, its exit code and its
output are written to the session log; the output, 16 KiB at most, goes with
your next message. A line from a page under `dino serve` is not run.

Custom commands are Markdown files: `~/.config/dino/commands/<name>.md`, a
plugin's `commands/`, and the workspace's `.dino/commands/<name>.md`, each
shadowing the one before, and a workspace command that shadows one of yours is
named when the session starts. `/<name> args` sends the body as your message,
with `$ARGUMENTS` replaced by everything after the name and `$1`, `$2` by its
words (quotes hold a word together); a body that uses neither gets the
arguments appended. An `@path` in a body attaches as if typed. Front matter may
give a `description` and an `argument-hint`, shown by `/help` and Tab, which
completes command names after `/`; a `model`, which sends it in a new
conversation on that model unless it is the one answering; and `preset:
review`, which runs it read-only, enforced as `/plan` is. Other presets change
nothing, since a session's tools are fixed when it starts. A repository ships
its own commands, so no key may widen approvals, tools or the sandbox: any
other key, Claude Code's `allowed-tools` included, is named at startup and
ignored, and a built-in name cannot be taken. A `!` line in a body is sent as
text and never run, where Claude Code would run it.

Mutations and processes ask before they happen. `--accept-edits` lets workspace
edits through and asks about the rest; `--accept-sandboxed` (`approvals =
"accept-sandboxed"`) also runs every process without asking, inside the sandbox,
which is what an unattended run that builds and tests wants; `--read-only` refuses
both instead; `--dangerously-allow-all` (or `--dangerously-skip-permissions`) does
not ask, which is a decision worth making deliberately. Its processes are still
sandboxed, but it also approves, unasked, a command the model sends to run
outside the sandbox. Under `--accept-sandboxed` and `--read-only` the model
cannot ask for that, and nor can it in a `dino run` whose standard input is not
a terminal, since nobody could answer. A sandboxed run has no network, so Cargo runs `--offline` and
cannot fetch a dependency that is not already in the local registry cache: adding
a crate is a job for a person, or for `--sandbox none`.

`--allow-net registry.npmjs.org,*.example.com` (or `allow_net = [...]` in the
user file, never a project file) lets processes reach those hosts over HTTPS
through a proxy of Dino's, and still nothing else: a host not on the list gets
403, and a program that ignores `HTTPS_PROXY` reaches nothing at all. Each host
listed is a place a process can send what it read, so list registries, not a
forge you would not want a build script writing to. It does not make `git push`
work, since credential reads stay denied, and SSH cannot pass it. Cargo stays
offline. On Linux it needs unprivileged user namespaces, and is refused without
them. RFC-0021.

For a script, CI or an eval, one submission and an exit code:

```console
dino run --model claude-sonnet "what does dino-core::Agent::run guarantee?"
```

It exits 0 when the model ends its turn, 130 when interrupted, and 1 for
anything else: out of turns, blocked, stopped at a task limit, or failed. A
model can end its turn well with every call refused, so exit 0 says only that it
finished speaking. `--result out.json` writes how the run ended as one JSON
object for the script to read: `status` (`finished`, `stopped`, `blocked`,
`unfinished`, `cancelled` or `failed`), `exit_code`, `stop_reason`, `reason`,
`message` (the model's last message), `model_turns`, `refused_calls`, `tokens`,
`cost_list_usd`, `unpriced_responses`, `session_id` and `log`. A `--handover`
chain leaves `message`, `model_turns` and `refused_calls` null.

Against a local endpoint:

```console
dino --model qwen3-8b --api-base http://thinkpad.local:11434/v1 \
    --no-thinking --read-only
```

Ollama serves a context far smaller than the model's native window unless
`OLLAMA_CONTEXT_LENGTH` is raised, and it truncates rather than complaining.
RFC-0003 section 3.1 records what has and has not been measured there. The
abliterated Qwen3.6 reaches Ollama on this machine without flags:

```console
dino --model qwen3.6-35b-a3b-abliterated --no-thinking
```

The interface uses the Bedrock palette: lavender for what the machine printed,
ember orange for what a person wrote, sandstone and stone grey for chrome, every
ink at WCAG AA on common dark and light grounds. Dino ships the ink and leaves
the background to the terminal, since a line-based program does not own its
ground. It asks the terminal for that ground once at startup (OSC 11, then
`COLORFGBG`) and on a light one draws the same hues in darker inks. An
interactive session in colour opens with a small dinosaur; `greeting = false`
in a config file turns it off, and `dino palette` shows both in your terminal.

**What lands on disk.** `.dino/` in the workspace holds the session log, the
resumable state, the input history, any schedules with their delivery
records, and the worktrees `--worktree` made. The log records what you typed; the state
holds the conversation, and the conversation holds your source, because tool
results are file contents. It is git-ignored and mode 0600, and it is worth
knowing it is there.

The command is `dino`; Dino Code is the project. Its chat-app sibling is
Dino Web, at [dino-web.online](https://dino-web.online).

## Design record

- [RFC-0001: Architecture](docs/rfcs/RFC-0001-architecture.md)
- [RFC-0002: Predecessors and public agents](docs/rfcs/RFC-0002-predecessors.md)
- [RFC-0003: Provider protocol](docs/rfcs/RFC-0003-provider-protocol.md)
- [RFC-0004: Local subscription model probes](docs/rfcs/RFC-0004-local-model-probes.md)
- [RFC-0005: Workspace filesystem tools](docs/rfcs/RFC-0005-filesystem-tools.md)
- [RFC-0006: Approvals, session log and the first interactive run](docs/rfcs/RFC-0006-approvals-and-the-first-run.md)
- [RFC-0007: The interactive session](docs/rfcs/RFC-0007-interactive-session.md)
- [RFC-0008: The structured Cargo tool](docs/rfcs/RFC-0008-cargo-tool.md)
- [RFC-0009: Operating-system sandbox](docs/rfcs/RFC-0009-sandbox.md)
- [RFC-0010: Process execution](docs/rfcs/RFC-0010-exec.md)
- [RFC-0011: The Rust diagnostic gate](docs/rfcs/RFC-0011-diagnostic-gate.md)
- [RFC-0012: The eval corpus and harness](docs/rfcs/RFC-0012-eval-harness.md)
- [RFC-0013: The context budget](docs/rfcs/RFC-0013-context-budget.md)
- [RFC-0014: Resuming a session](docs/rfcs/RFC-0014-session-resumption.md)
- [RFC-0015: Configuration files](docs/rfcs/RFC-0015-configuration.md)
- [RFC-0016: Replaying a session](docs/rfcs/RFC-0016-replay.md)
- [RFC-0017: Open-weight first](docs/rfcs/RFC-0017-open-weight-first.md)
- [RFC-0018: Handing a long task to a fresh session](docs/rfcs/RFC-0018-handover.md)
- [RFC-0019: A 1 to 100 score for comparing models](docs/rfcs/RFC-0019-scoring.md)
- [RFC-0020: Driving a session from another device](docs/rfcs/RFC-0020-remote-control.md)
- [RFC-0021: A per-run list of hosts the sandbox may reach](docs/rfcs/RFC-0021-network-allowlist.md)

The RFCs are part of the project. Findings are labelled as measured, observed in
source, documented by a provider, or inferred. Quantitative claims carry a date
and method, because agent software changes too quickly for folklore to be a sound
dependency. Where a design was wrong and had to be corrected, the RFC records the
correction rather than quietly reading as though it were right all along.

## Development

```console
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
dino eval --model claude-sonnet   # needs a credential; not part of cargo test
```

CI runs the first three on macOS and Linux against a pinned toolchain, and
separately installs the binaries and has the helper refuse a write outside a
workspace. That has caught two defects invisible to the ordinary test run: a
macOS-only helper left undead on Linux, and a sandbox helper that `cargo install`
did not deliver at all. A third job reports the Landlock ABI the hosted Linux
runner offers.

Ten crates:

- `dino-protocol`: values crossing crate and frontend boundaries.
- `dino-model`: provider session traits and the explicit model catalogue.
- `dino-core`: the act-observe loop, approval, the session log, the workspace
  fence, the context budget, the turn countdown, the finish check and the
  system prompt.
- `dino-tools`: workspace filesystem tools and their hard output limits.
- `dino-sandbox`: operating-system containment, and the snapshot that restores
  protected paths on Linux. Rewrites a command; never spawns.
- `dino-exec`: the process runner and the `exec` tool.
- `dino-rust`: the `cargo` tool, diagnostic parsing, the build check that sends
  an unattended model back, and the withdrawn gate.
- `dino-eval`: the case format, the runner, the metrics read from a log, and the
  one definition of what tools a session gets.
- `dino-sdk`: the small, stable surface for driving Dino from another Rust
  program.
- `dino-cli`: the `dino` executable, its session loop, renderer, palette and
  approval prompt, and the `dino-confine` helper that restricts itself with
  Landlock and then `exec`s.

Tests that invoke a real `cargo` build a dependency-free fixture in a temporary
directory, so they need a toolchain but no network. The six confinement tests run
on both macOS and Linux, including the pair that rules out a sandbox which simply
refuses everything.

## Licence

MIT.
