# ai-cli

A fast, multi-provider AI CLI written in Rust. Query Claude, GPT, Gemini, Grok, and OpenRouter models from one terminal — side-by-side, streaming, with web search and interactive chat.

```
$ ai "explain rust's borrow checker in one paragraph"
$ ai -t "compare these two implementations" -p claude,gpt
$ ai -i                                     # interactive chat
$ ai -w "latest release of tokio?"          # with web search
```

## Highlights

- **One CLI, many providers.** Unified interface over Anthropic, OpenAI, Google, xAI, and OpenRouter via the [`genai`](https://crates.io/crates/genai) crate.
- **Side-by-side TUI.** `-t` splits the terminal into per-provider panels with proper markdown rendering. Interactive by default: type follow-ups, scroll with the mouse wheel, cancel with Ctrl+C.
- **Streaming by default.** Tokens appear as they arrive; no waiting for the full response.
- **Web search tool use.** `-w` exposes a `search_web` tool to any model — backed by Gemini (Google Search grounding), Exa or Tavily, with automatic fallback.
- **Interactive chat.** `-i` keeps conversation history so you can ask follow-ups. It supports multi-line input, `@file` references and input history that persists across sessions. Chats can be saved, reloaded and resumed with `-i --continue`. `/clear`, `/history`, `/export`, `/save`, `/load`, `/sessions`, `/help` built in.
- **Config-driven.** Edit `~/.config/ai-cli/config.toml` or run `ai config` for a TUI editor.
- **Reasoning control.** `-r low|medium|high|<budget>` for models that support it.
- **Raw mode.** `--raw` for pipeable output (good for scripts).

## Install

### Install from a release

On Linux and macOS:

```bash
curl -fsSL https://raw.githubusercontent.com/coletebou/ai-cli/master/install.sh | sh
```

The script picks the build for your OS and CPU from the [latest release](https://github.com/coletebou/ai-cli/releases/latest), checks it against the published SHA-256, and puts `ai` in `~/.local/bin`. It never uses `sudo`. To change what it does, set these on the `sh` side of the pipe, e.g. `curl -fsSL ... | AI_VERSION=0.2.0 sh`:

| Variable         | Effect                                           |
|------------------|--------------------------------------------------|
| `AI_VERSION`     | Install this release instead of the latest one   |
| `AI_INSTALL_DIR` | Install here instead of `~/.local/bin`           |

Prebuilt binaries:

- Linux x86_64 and aarch64 (glibc 2.34+, e.g. Ubuntu 22.04+, Debian 12+, RHEL 9+, Amazon Linux 2023).
- macOS Intel and Apple Silicon. The binaries aren't notarized, so if you download one with a browser instead of using the script, clear the quarantine flag before running it: `xattr -d com.apple.quarantine ai`.
- Windows x86_64. Download the `.zip` from the [releases page](https://github.com/coletebou/ai-cli/releases) and put `ai.exe` on your `PATH`.

You can also download an archive by hand and check it against the release's `SHA256SUMS` (`sha256sum -c SHA256SUMS --ignore-missing`).

There's no Homebrew formula yet; that's tracked in [#13](https://github.com/coletebou/ai-cli/issues/13).

### Build from source

Requires Rust 1.89+ (the minimum set by the dependency graph; checked in CI).

```bash
git clone https://github.com/coletebou/ai-cli
cd ai-cli
cargo install --path .
```

This installs `ai` into `~/.cargo/bin` (make sure it's on your `PATH`).

## API keys

Set the env vars for whichever providers you want to use. Providers without usable credentials are skipped.

| Provider    | Env var                                  |
|-------------|------------------------------------------|
| Claude      | `ANTHROPIC_API_KEY`                      |
| ChatGPT     | `OPENAI_API_KEY`                         |
| Grok        | `XAI_API_KEY`                            |
| Gemini      | `GEMINI_API_KEY` *(or `GOOGLE_API_KEY`)* |
| OpenRouter  | `OPENROUTER_API_KEY`                     |
| Tavily (web search) | `TAVILY_API_KEY`                 |
| Exa (web search)    | `EXA_API_KEY`                    |

## Quick start

```bash
ai "what is the airspeed velocity of an unladen swallow?"    # default providers
cat file.md | ai "summarize this"                             # pipe stdin as context
ai "explain @src/main.rs briefly"                             # inline a file with @path
ai -p claude,gpt "compare these approaches"                   # specific providers
ai -t "design a rate limiter"                                 # TUI mode
ai -i                                                         # interactive chat
ai -i --continue                                              # resume the last chat
ai -w "what changed in React 19.1?"                           # web search
ai -r high "prove this theorem"                               # high-reasoning mode
ai --raw "generate a commit message" | pbcopy                 # raw/pipeable
```

### Context expansion

Everything that gets inlined is announced on stderr, e.g. `[context] inlined src/main.rs (12.3 KB)`.

- **Piped stdin.** When stdin is a pipe or a redirected file (`cmd | ai "…"`, `ai "…" < log.txt`), its content is appended to the question as a fenced context block. Anything else (a terminal, `/dev/null`, a socket such as the one Node's `spawn()` hands its children) is never read, so `ai` doesn't sit waiting for input that isn't coming. Stdin over 20 MB is an error; bytes that aren't valid UTF-8 are replaced (with a warning) rather than dropped.
  - Pass `--no-stdin` when a parent process holds stdin open without writing to it (e.g. Python's `Popen(stdin=PIPE)`), since that looks exactly like `cmd | ai`.
  - In shell loops, keep `ai` off the loop's input, or the first call reads the rest of the file as context:
    ```bash
    while read -r q; do ai "$q" </dev/null; done < questions.txt   # or: ai --no-stdin "$q"
    ```
- **`@path` references.** A token starting with `@` at a word boundary (or right after `(`, `[`, `"` or `'`) is replaced with the file's contents inside a fenced code block, using the path's extension as the fence language. The fence grows to outlast any backticks in the file, so a README with its own code blocks stays in one piece.
  - `@~/notes.md` expands the home directory; `@"my notes.md"` quotes a path with spaces. That works as a separate shell word (`ai read @"my notes.md"`) and inside a quoted question (`ai 'read @"my notes.md" please'`). Trailing punctuation stays in the sentence: `(see @notes.md).`
  - A path that doesn't exist passes through as literal text, with a warning if the token looks like a path (contains `/` or `.`). Directories, files over 20 MB, and binary or non-UTF-8 files are errors. UTF-8 with a BOM and UTF-16 with a BOM (what Windows PowerShell 5.1's `>` writes) are decoded.
  - Write `\@notes.md` to send a literal `@notes.md`.
  - `--no-expand` turns expansion off and sends the question exactly as typed. Use it whenever the question includes text you don't control, e.g. `ai --no-expand "Summarize this issue: $TITLE"`. Otherwise an `@/path/to/secret` in that text would be read and sent to the provider.

## Configuration

On first run, generate a config file:

```bash
ai --init
```

This writes to `~/.config/ai-cli/config.toml` on Linux and macOS, or `%APPDATA%\ai-cli\config.toml` on Windows. The location can be changed:

- `AI_CLI_CONFIG=/path/to/config.toml` uses that file instead.
- If `XDG_CONFIG_HOME` is set, the file is `$XDG_CONFIG_HOME/ai-cli/config.toml`.

Older versions used `~/Library/Application Support/ai-cli/config.toml` on macOS. A config there is still used, as long as there's no file at the new location. To switch, move it to `~/.config/ai-cli/`.

On Linux and macOS the file is created readable only by you (mode 0600), because it can hold an `api_key`.

Or edit visually:

```bash
ai config
```

The config UI has sections for **General**, **CLI mode**, **TUI mode**, **Display** (the footer), **Search**, and **Providers**. Each mode has its own default provider(s) and model tier.

### ChatGPT subscription

Sign in to Codex CLI with ChatGPT, then set your OpenAI provider to subscription mode.
Choose a model your ChatGPT login can access. The default API fast model may be unavailable to that login.

```toml
[providers.openai]
auth_mode = "subscription"
default_model = "gpt-6.2-sol"
fast_model = "gpt-6.2-sol"
smart_model = "gpt-6.2-sol"
```

The provider reads the saved login in `~/.codex/auth.json` (or `$CODEX_HOME/auth.json`) and sends requests to ChatGPT.
If the login is missing or expired, run Codex CLI to sign in or refresh it.
Subscription mode uses the ChatGPT endpoint regardless of `base_url` and never uses an API key.

### Search providers

Set the primary search backend in config. If it fails, the others are tried in the order Gemini, Exa, Tavily, skipping any whose key isn't set.

```toml
[search]
provider = "gemini"      # or "exa", "tavily"
max_results = 5          # Exa and Tavily
max_iterations = 5

[search.gemini]
model = "gemini-3.1-flash-lite"
api_key_env = "GEMINI_API_KEY"
fallback_api_key_env = "GOOGLE_API_KEY"

[search.exa]
api_key_env = "EXA_API_KEY"

[search.tavily]
api_key_env = "TAVILY_API_KEY"
```

Override at the CLI: `ai -w --search-provider exa "query"`.

- **Gemini** runs the search as Google Search grounding on `model`, a separate request from the panel's own model. Google bills grounding per model family: Gemini 3 and newer share 5,000 free searches a month (then $14 per 1,000), while `gemini-2.5-flash-lite` gets 1,500 free grounded prompts a day (then $35 per 1,000).
- **Exa** returns each result's most relevant passages and its publish date. Each search costs a fraction of a cent (about $0.007 at the time of writing), billed to your Exa account.
- **Tavily** returns a content snippet per result.

### AWS Bedrock

Any provider whose `base_url` points at a Bedrock runtime endpoint is sent to Bedrock's Converse API with the bearer token named by `api_key_env`. That covers far more than Claude: commercial Bedrock also serves GPT, Grok, Kimi, DeepSeek, Llama, Qwen, Mistral, Nova and more, all under the same token.

```toml
[providers.xai]
api_key_env = "AWS_BEARER_TOKEN_BEDROCK"
base_url = "https://bedrock-runtime.us-east-1.amazonaws.com/"
default_model = "us.xai.grok-4.7"
aliases = ["grok"]
```

A Bedrock provider takes any model ID its region serves, not just the ones in its config:

- `ai models --bedrock [search]` lists the region's chat models: system inference profiles (`us.…`, `global.…`) and models callable on demand. Speech, rerank and retired models are left out.
- `ai -p grok -m global.xai.grok-4.6 "…"` uses another model for one query (`-m` works with any provider).
- In the TUI, `m` (normal mode), `Ctrl+O` or `/model` opens a model picker for the selected panel (see [Interactive TUI](#interactive-tui)).

Token counts include prompt tokens that Bedrock served from its cache, which it reports separately from `inputTokens`.

**GovCloud and Mantle.** The same setup works in AWS GovCloud: point `base_url` at `https://bedrock-runtime.us-gov-west-1.amazonaws.com/` (or `us-gov-east-1`) and `api_key_env` at a GovCloud bearer token, and use the `us-gov.…` inference-profile IDs. Some models are entitled on Bedrock Mantle (an OpenAI-compatible endpoint) but not through Converse — in GovCloud that includes GPT-5.6 and Grok. Mantle goes through the normal OpenAI-compatible path, not Converse, so give such a provider a Mantle `base_url` and an `openai`/`xai` key (or any other name):

```toml
[providers.openai]
api_key_env = "AWS_BEARER_TOKEN_BEDROCK_GOV"
base_url = "https://bedrock-mantle.us-gov-west-1.api.aws/v1/"
default_model = "openai.gpt-5.6-terra"
aliases = ["gpt"]
```

`-m` and the TUI picker work on these providers too: a model the provider doesn't list is still sent to its endpoint. Mantle's chat API refuses function tools on GPT-5.6 unless reasoning is off, so a `-w` (web search) query to a Mantle provider sends `reasoning_effort: none` unless you pass `--reasoning`. A listed model can still be refused (HTTP 403) when the account isn't entitled to it, so check a new model with a one-line query.

### Cost estimate

When a response reports its token counts, the footer shows an estimated cost, e.g. `cost: $0.0042`, and a multi-provider run ends with a `total: $…` line. The estimate uses built-in list prices (USD per million tokens) for the default Anthropic, OpenAI, Google, and xAI models, matched on the model id regardless of date suffix (`claude-haiku-4-5-20251001`), Bedrock spelling (`us.anthropic.claude-opus-4-7`), or OpenRouter route (`anthropic/claude-opus-4-8`). Models without a known price show no cost.

It's a ballpark figure. It ignores prompt-cache discounts, batch pricing, long-context tiers, and regional-endpoint premiums, and built-in prices can go stale, so check your provider's dashboard for real billing. Add or correct prices in the config:

```toml
[footer]
show_cost = true          # default; `--no-cost` hides it for one run

# USD per million tokens, keyed by model id.
[pricing."anthropic/claude-opus-4-8"]   # this OpenRouter route only
input_per_mtok = 5.0
output_per_mtok = 25.0

[pricing."qwen3:8b"]                    # a local Ollama model: free
input_per_mtok = 0.0
output_per_mtok = 0.0
```

An exact model id takes precedence. After that, a bare id such as `"claude-opus-4-8"` also covers the model's dated, Bedrock, and OpenRouter spellings. The built-in table is the fallback.

### Retry behavior

Transient provider errors (HTTP 408, 425, 429, 500, 502, 503, 504, Anthropic's 529 "overloaded", and connection failures/timeouts) are retried automatically with exponential backoff, for streaming and non-streaming requests and for Bedrock. A streaming request is only retried if it fails before any output has been shown. A `Retry-After` header from the server takes precedence over the default backoff.

```toml
[retry]
max_attempts = 3       # total attempts including the first; 1 disables retry
base_ms = 250          # first backoff delay; doubles each subsequent retry
max_delay_ms = 5000    # ceiling per attempt
```

### Telemetry (optional)

Traces can be exported over OpenTelemetry to a [Langfuse](https://langfuse.com) instance. It is off unless all three keys are set:

| Env var                           | Meaning                                                        |
|-----------------------------------|----------------------------------------------------------------|
| `AI_CLI_LANGFUSE_HOST`            | Base URL, e.g. `https://langfuse.example.com`                  |
| `AI_CLI_LANGFUSE_PUBLIC_KEY`      | Project public key                                             |
| `AI_CLI_LANGFUSE_SECRET_KEY`      | Project secret key                                             |
| `AI_CLI_LANGFUSE_ENABLED`         | `false` (or `0`) turns telemetry off even when keys are set    |
| `AI_CLI_LANGFUSE_CAPTURE_CONTENT` | `false` (or `0`) sends metadata only: no prompt or answer text |

If any of the three `AI_CLI_LANGFUSE_*` keys is set, ai-cli uses only those and needs all three. When one is missing, telemetry stays off and ai-cli prints a warning naming it. It never borrows the missing value from the generic variables below, since that would mix two projects.

If none of them is set, ai-cli falls back to the generic `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, as earlier versions did. Langfuse SDKs in other apps read those same names, so if they're set in your shell for another app, ai-cli's prompts land in that app's project. To keep ai-cli out of it without touching the other app's settings, set `AI_CLI_LANGFUSE_ENABLED=false`, or give ai-cli its own `AI_CLI_LANGFUSE_*` keys. `AI_CLI_LANGFUSE_ENABLED` and `AI_CLI_LANGFUSE_CAPTURE_CONTENT` override the generic `LANGFUSE_ENABLED` and `LANGFUSE_CAPTURE_CONTENT` when set.

By default, traces include the question, message history and answers, and that includes any `@file` contents and piped stdin. Each text attribute is capped at 32 KiB and marked `…[truncated N bytes]`. With `AI_CLI_LANGFUSE_CAPTURE_CONTENT=false`, only the model, token counts, timings and errors are sent. Calls to Bedrock-hosted models aren't traced yet.

## Subcommands

```bash
ai config                           # TUI config editor
ai models                           # list available OpenRouter models
ai models --free                    # only free models
ai models --refresh                 # force-refresh model cache
ai models "llama"                   # filter by name
ai models --bedrock [search]        # chat models your Bedrock region serves
ai completions zsh                  # generate shell completion script
ai doctor                           # check config, keys and connectivity
ai sessions                         # list saved chat sessions, newest first
ai sessions --json --limit 5        # same, as machine-readable JSON
```

## Diagnostics (`ai doctor`)

`ai doctor` checks your setup and marks each item ✓ (ok), ! (warning) or ✗ (problem):

- **System:** version and build, OS, and which config file is in use, and whether it parses.
- **Providers:** for each configured provider, whether it's enabled, its fast and smart models, where its credentials come from (env var, config `api_key`, or subscription), its endpoint, and whether it's routed through AWS Bedrock. Key values are never printed, only their length.
- **Connectivity:** for each enabled provider with credentials, a DNS lookup of the endpoint host plus one free authenticated request (list models, or key info for OpenRouter). The result is classified as OK, auth failure, not found, rate limited, TLS error, DNS failure, timeout or connection refused. Bedrock is checked for reachability only, so doctor never makes a billed call.
- **Web search** and **telemetry:** whether the search keys (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY`) and the `LANGFUSE_*` variables are set.

```bash
ai doctor             # full check, including network probes (about 10s at most)
ai doctor --offline   # config and credentials only
```

It exits with status 1 when a probe fails or the config file doesn't load, so it also works as a scripted pre-flight check.

**Blocked networks.** Some corporate networks filter AI APIs at the DNS level. Cisco Umbrella, for example, resolves `api.anthropic.com`, `api.openai.com` and `api.x.ai` to its block-page servers in `146.112.0.0/16`, which present a Cisco-issued certificate, so requests fail with a TLS error. `ai doctor` flags this as "DNS appears redirected by a network filter (Cisco Umbrella)". If an AWS Bedrock provider is reachable at the same time, it suggests switching to that provider on this network.

## Shell completions

```bash
# zsh
ai completions zsh > ~/.zfunc/_ai       # then: fpath+=(~/.zfunc); autoload -Uz compinit && compinit

# bash
ai completions bash > ~/.local/share/bash-completion/completions/ai

# fish
ai completions fish > ~/.config/fish/completions/ai.fish
```

## Listing sessions (`ai sessions`)

`ai sessions` lists saved chat sessions (see [Sessions](#interactive-chat) below for how they're created), newest first and at most 20 unless you pass `--limit`, without starting a chat:

```bash
ai sessions                   # human table: name, provider/model, turns, updated
ai sessions --limit 5         # only the 5 most recently updated
ai sessions --json            # stable JSON for scripts and other tools
```

`--json` prints one object:

```json
{
  "version": 1,
  "dir": "~/.local/share/ai-cli/chats",
  "sessions": [
    {
      "name": "proj",
      "updated": "2026-11-07T18:30:00Z",
      "turns": 4,
      "providers": ["CLAUDE"],
      "model": "claude-sonnet-4-5"
    }
  ],
  "skipped": 0
}
```

`updated` is RFC 3339 UTC. `skipped` counts session files that exist but couldn't be read or parsed (same ones `/sessions` reports inside chat); they're never included in `sessions`. A missing or empty sessions directory is an empty list, not an error (exit status `0`). Only session *metadata* is ever included here — names, providers, models, turn counts, timestamps — never message text, file contents, or API keys, even though the session files on disk hold the full conversation.

### Use from other tools

`ai sessions --json` is meant to be shelled out to by other programs. Its shape is versioned: adding a field keeps
`"version": 1`, renaming or removing one bumps it. It carries metadata only, never a message, a key or a config value.

[porchlight](https://github.com/coletebou/porchlight), the login dashboard, reads it out of the box: when `ai` is
installed its AI CHATS panel lists your newest chats, and `A` in `porchlight -i` opens `ai -t` and comes back
(porchlight's `docs/ai-cli.md`). Anything else can pipe it through `jq`:

```bash
ai sessions --json | jq -r '.sessions[] | "\(.updated)  \(.name)  \(.providers | join(","))"'
```

`ai sessions` only lists what's saved; it doesn't open anything. To resume, `ai -t --continue` (TUI) or `ai -i --continue` (chat) reopens whichever session was saved most recently, and `/load <name>` inside either opens a specific one (there's no `--load <name>` flag yet). A TUI session lists every panel's provider in `providers`.

## Interactive chat

```bash
ai -i                               # start empty
ai -i "initial question"            # start with a seed question
cat error.log | ai -i "what broke?" # seed with piped input, then keep chatting
ai -i --continue                    # resume the most recently saved session (short: ai -ic)
ai -ic "one more thing"             # resume it and ask a follow-up straight away
```

With piped stdin, the piped content becomes part of the first question and chat keeps reading your replies from the terminal. Without a terminal (e.g. in CI), `-i` exits with an error; drop `-i` for a one-shot answer.

Slash commands inside chat:

| Command                | Action                                                    |
|------------------------|-----------------------------------------------------------|
| `/exit`, `/q`          | Quit                                                      |
| `/clear`, `/reset`     | Clear conversation history                                |
| `/history`             | Print the message history, with each message cut to 240 characters |
| `/export [path.md]`    | Save conversation as markdown. If you omit the path, it's auto-named `chat-<timestamp>.md` (with `-1`, `-2`… if taken). It never overwrites an existing file. |
| `/export! <path.md>`   | Same, but replace the file if it exists                   |
| `/save [name]`         | Save the chat as a session. Without a name it keeps the session's current name, or gets a timestamp name like `chat-20260930-142501` (UTC). |
| `/save! <name>`        | Same, but replace a different session that has this name  |
| `/load <name>`         | Replace the chat with a saved session                     |
| `/sessions`            | List saved sessions, newest first, with age, turn count, model and first message |
| `/help`                | Show available commands                                   |

A line that starts with a path, such as `/etc/nginx/nginx.conf fails with …`, is sent as a message, not treated as a command. The export path may be quoted (`/export "my chat.md"`) and may start with `~/`.

Sessions:

- **Autosave.** On exit (`/exit` or `Ctrl+D`), a chat with new turns is saved: under its session name if it was saved or loaded before, otherwise as `last`. The next unnamed chat replaces `last`, so use `/save <name>` to keep one. `ai -i --continue` (`-c`) resumes whichever session was saved most recently, TUI sessions included (as their first panel's conversation; chat then saves under a new name, so the TUI session keeps all its panels).
- **Loading.** `/load` and `--continue` keep the current provider and model. If the session was saved with different ones, chat says so; pick another with `-p`. The session keeps its own system prompt. If the chat you're leaving has unsaved turns, `/load` saves them first (under its name, or a timestamp name) and tells you where.
- **Names** may use letters, digits, `.`, `_` and `-`. `/save <name>` won't replace a different session with the same name unless you use `/save!`. `/clear` starts a new, unnamed chat and leaves the saved session alone.
- **Storage.** Each session is a JSON file in `<data dir>/ai-cli/chats/<name>.json` (same data dir as the input history below). It holds the full message history, including `@file` contents, piped input and web-search results, plus the provider, model and timestamps. Writes are atomic. On Linux and macOS the files are readable only by you (mode 0600).

Input:

- **Multi-line messages.** End a line with a single `\` and press Enter to continue on the next line. The continuation backslashes are removed when the message is sent. Pasting multi-line text keeps it as one message (bracketed paste); press Enter to send it.
- **`@path` references** expand to the file's contents, the same as on the command line.
- **Input history.** Up/Down recall earlier messages, including ones from previous sessions. They're saved in `<data dir>/ai-cli/chat_history.txt`: `~/.local/share` on Linux, `~/Library/Application Support` on macOS, `%APPDATA%` on Windows. The file keeps the last 1000 entries. On Linux and macOS it's readable only by you (mode 0600).

`Ctrl+D` exits. At the prompt, `Ctrl+C` clears the current input line. During a reply, `Ctrl+C` stops the streaming response; press it again if the provider doesn't stop, and chat quits (exit code 130, without the autosave). The conversation persists across turns; use `/clear` to reset.

Chat is single-provider — if multiple are configured, the first is used and the rest are noted as skipped.

## Interactive TUI

```bash
ai -t                      # open empty, type your first question
ai -t "initial question"   # seed the first turn
ai -t -c                   # reopen the last saved session, panels and all
```

The TUI is a long-running chat: type a message, hit Enter, read responses in each panel, type a follow-up. Each provider keeps its own history, so you can compare how they handle a conversation over multiple turns.

**Keybinds** — vim-style modes:

| Mode | Key | Action |
|------|-----|--------|
| Normal | `i` | Enter insert mode |
| Normal | `h` / `l` / `←` / `→` / `Tab` | Cycle between panels |
| Normal | `j` / `k` / `↑` / `↓` | Scroll selected panel |
| Normal | `PageUp` / `PageDown` | Page-size scroll |
| Normal | `m` | Pick the selected panel's model |
| Normal | `q` / `Esc` | Quit (Esc cancels first if streaming) |
| Insert | `Enter` | Submit turn to all panels |
| Insert | `Alt+Enter` / `Ctrl+J` | Insert a newline (also `Shift+Enter` where the terminal reports it) |
| Insert | `Esc` | Back to normal |
| Insert | `Ctrl+C` | Cancel in-flight turn, or clear line |
| Insert | `←` / `→` / `Home` / `End` | Move the cursor (also `Ctrl+A` / `Ctrl+E`) |
| Insert | `↑` / `↓` | Move the cursor between rows of the input box |
| Insert | `Ctrl+W` / `Ctrl+U` / `Ctrl+K` | Delete word back / to start / to end |
| Insert | `PageUp` / `PageDown` | Scroll the selected panel |
| Insert | `Ctrl+O` | Pick the selected panel's model |
| Any | Mouse wheel | Scroll the panel (or input box) under the cursor |
| Any | Click + drag | Select text in a panel or the input box; copied on release |
| Any | Click in the input box | Place the cursor there |

The input box wraps long text and grows a row at a time up to five rows, then scrolls (a ` 6-10/12 ` marker on its border shows which rows are in view). Multi-line pastes keep their newlines.

Slash commands in the input box: `/clear` (reset all histories and start a new session), `/model [id]` (pick, or set, the selected panel's model), `/save [name]`, `/save! <name>`, `/load <name>` and `/sessions` (see Sessions below), `/exit` (quit).

**Model picker.** `m`, `Ctrl+O` or `/model` opens a list of every chat model the Bedrock endpoint serves (fetched live when the TUI starts). Type to narrow it: each word has to match the ID, name or vendor, so `opus 5` or `grok global` work. `↑`/`↓` select, `Enter` switches the panel, `Esc` cancels, and `●` marks the current model. If what you typed isn't a listed ID, the last row offers to use it as-is, so models the list hides, or a non-Bedrock provider's models, still work. `/model <id>` does the same without the list.

The panel keeps its conversation and uses the new model from the next turn on. A panel whose provider isn't on Bedrock is moved to the Bedrock provider when you pick a listed Bedrock model; an unlisted ID stays with the panel's own provider. The model can't change while a panel is still answering.

**Sessions.** The TUI saves and resumes conversations like interactive chat, in the same session files:

- On exit, a TUI with new turns is saved: under its session name if it was saved or loaded before, otherwise as `last-tui` (its own slot, so it never replaces chat's `last`). The terminal says where once it's restored.
- `ai -t --continue` (`-c`) reopens the newest saved session with the providers and models its panels were on; `-p` or `-a` picks the panels instead (saved panels for other providers are named and skipped), and `-m` overrides the saved models. A chat session opens in the panel for its provider.
- `/save [name]`, `/save! <name>`, `/load <name>` and `/sessions` work as in chat; `/sessions` names the newest few in the footer (`ai sessions` lists up to 20, or as many as `--limit` says). `/load` saves unsaved turns first, and `/clear` starts a new, unnamed session.
- A restored panel shows its questions and answers (without timings) and keeps the full history, tool calls included, so the models remember the conversation.

**Copying text.** Mouse capture is on (the wheel needs it), so the TUI does selection itself: drag inside one panel or the input box and the text is copied when you let go, with the selection highlighted until the next key. A selection stays inside the region it started in, so it never picks up the other panels or the borders, and dragging past a panel's top or bottom edge scrolls it to select more. Soft-wrapped rows are joined back into their original lines. The copy goes out as an OSC 52 escape (works over SSH, and through tmux with `set -g set-clipboard on`) and also through `pbcopy` / `wl-copy` / `xclip` / `xsel` when one is available. For the terminal's own selection instead, hold `Shift` (most terminals, including Ghostty) or `Option` (iTerm2) while dragging.

## Flags reference

| Flag                        | Description                                       |
|-----------------------------|---------------------------------------------------|
| `-p, --providers <list>`    | Comma-separated providers (`claude,gpt,grok,gemini`) |
| `-a, --all`                 | Query every enabled provider that has credentials |
| `-m, --model <id>`          | Use this model ID for every selected provider     |
| `-s, --system <prompt>`     | System prompt / persona                           |
| `-r, --reasoning <level>`   | `none`, `low`, `medium`, `high`, `xhigh`, `max`, or numeric budget (`0`-`4` mean `none`-`xhigh`) |
| `-w, --search`              | Enable web search tool                            |
| `--search-provider <name>`  | Override search primary (`gemini`, `exa`, `tavily`) |
| `-t, --tui`                 | Side-by-side TUI display                          |
| `--no-tui`                  | Disable TUI (overrides config)                    |
| `-i, --interactive`         | Interactive chat mode                             |
| `-c, --continue`            | Resume the last saved session (with `-i` or the TUI) |
| `--raw`                     | No formatting, pipeable                           |
| `--no-stream`               | Wait for complete responses                       |
| `--no-tokens` / `--tokens`  | Hide / show token usage (overrides config)        |
| `--no-cost`                 | Hide the estimated cost (overrides config)        |
| `--no-stdin`                | Never read stdin as context                       |
| `--no-expand`               | Send `@path` tokens as literal text               |
| `--init`                    | Generate default config                           |

Providers that are disabled (`enabled = false`) or have no API key are skipped. When you name one explicitly with `-p`, `ai` prints a note saying why it was skipped; if nothing is left to query, it lists every reason.

**Exit status:** for a one-shot question, `0` when every queried provider answered and `1` if any provider failed or nothing could be queried, so `ai "..." || fallback` works in scripts. Interactive chat (`-i`) and the TUI show provider errors on screen instead: they exit `0` after the session, and `1` only when nothing could be queried or the session itself fails (for example, no terminal).

## Architecture

```
src/
├── main.rs                CLI parsing, mode selection, exit status
├── config.rs              TOML config: path resolution, defaults merge, safe writes
├── config_ui.rs           TUI config editor (`ai config`)
├── context.rs             @file expansion and stdin context merging
├── providers.rs           ProviderManager: genai client, model routing, auth, retries
├── query.rs               Query execution, tool-use loop, StreamEvent enum
├── retry.rs               Transient-error classification and backoff
├── bedrock.rs             Direct AWS Bedrock Converse / ConverseStream client
├── bedrock_eventstream.rs AWS event-stream frame decoder
├── bedrock_catalog.rs     Bedrock model catalog (picker, `ai models --bedrock`)
├── search.rs              SearchEngine: Gemini grounding, Exa, Tavily, fallback chain
├── markdown.rs            pulldown-cmark → ratatui styled lines
├── display.rs             CLI output: progressive streaming, multi-provider blocks, --raw
├── pricing.rs             Per-model prices and the footer's cost estimate
├── chat.rs                Interactive chat (rustyline) with slash commands
├── sessions.rs            Saved sessions, chat and TUI (/save, /load, --continue)
├── sessions_cmd.rs        `ai sessions`: table/JSON listing for scripts and other tools
├── ui.rs                  Ratatui TUI — interactive side-by-side chat panels
├── ui_sessions.rs         `ai -t` sessions: /save, /load, /sessions, exit autosave, --continue
├── ui_picker.rs           The TUI's model picker popup
├── composer.rs            Layout of the TUI's input box: wrapping, cursor, Up/Down
├── selection.rs           Mouse text selection in the TUI
├── clipboard.rs           Clipboard writes: OSC 52 and the native tools
├── term.rs                Terminal guard for the full-screen UIs
├── diag.rs                Diagnostics held back while a full-screen UI is up
├── models.rs              OpenRouter model listing
├── doctor.rs              `ai doctor`: config, credential and connectivity diagnostics
├── telemetry.rs           Optional OpenTelemetry → Langfuse export
├── anthropic_oauth.rs     Subscription auth mode (Anthropic)
└── openai_oauth.rs        Subscription auth mode (OpenAI)
```

**Data flow:** CLI → Config → `ProviderManager` → `select_providers`, then by mode:

- **One-shot** (default): `stream_all` / `query_all` (concurrent) → display.
- **Chat** (`-i`): the first selected provider; each turn calls `stream_with_messages` directly with the conversation so far.
- **TUI** (`-t`): one task per panel, each calling `stream_with_messages` with its own history.

**Streaming:** per-provider `tokio::spawn` tasks emit `StreamEvent`s through an `mpsc` channel that the display layer consumes. A single provider renders progressively as its markdown arrives; with several, each prints as soon as it finishes.

**Tool use:** when `--search` is set, the model gets a `search_web` tool (not `web_search`, which genai turns into the provider's own built-in search). The query loop runs up to `max_iterations` turns, executing tool calls and feeding results back until the model returns a final answer.

## Development

```bash
cargo build                # dev build
cargo build --release      # optimized
cargo check                # fast typecheck
cargo clippy               # lint
cargo test                 # run tests
cargo run -- "question"    # run locally
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
