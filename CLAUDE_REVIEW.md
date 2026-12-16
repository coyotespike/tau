# acp-hub: Adversarial Principal-Engineer Review

**Reviewer:** Claude Opus 5.5 (Medium) via `agy`
**Scope:** [SPEC.md](./SPEC.md), [PLAN.md](./PLAN.md), [config.mac.example.toml](./config.mac.example.toml)
**Verdict:** **Not ready for Phase 1.** Phase 0 is fine to start once its scope is widened (see P0-1). The compliance framing is mostly right. The security model is mostly wrong.

> **What I could and couldn't check.** I could not re-read the current Antigravity Section 6, the Anthropic Consumer Terms or Claude Code docs, the OpenAI/Codex terms, or the `agent-client-protocol` crate at whatever version you pin. My comments on those are based on the text quoted in the SPEC and on how these things have generally behaved. Anything marked **[VERIFY]** has to be checked against the primary source during Phase 0. Don't take it from me or from the SPEC.

---

## TL;DR: The Five Things That Will Actually Hurt You

1. **`env_clear()` is security theater against a same-UID child.** Every "secret" in this design is a file under the same `$HOME` the child gets: `secrets.env`, `~/.config/agent-gateway/op-service-account-token`, `~/.ssh/*`, the 1Password SSH agent socket, and the login Keychain on the Mac. Any prompt-injected `gmail` turn can read the hub's own bearer token from disk and `curl 127.0.0.1:7780/trigger` into the **`chief` active chat, which has Stripe Link**. That is a full privilege escalation from untrusted email to purchases.
2. **`deny_all` only covers what the agent chooses to ask about.** Read-only tools (file read, search, web fetch) usually run without a `session/request_permission`. So "deny all" denies nothing that matters for exfiltration. Your real boundary is `agy --sandbox`, and the spec never defines what that sandbox does with **reads and network**.
3. **Failover quietly downgrades security.** `agy acp --sandbox` with interactive approvals falls over to `claude -p` and `codex exec`. Those have **no approval channel at all**. Either every tool call fails, or someone adds `--dangerously-skip-permissions` at 2 a.m. and the downgrade becomes permanent.
4. **Stale permission tokens can approve the wrong request.** JSON-RPC IDs restart when a child respawns. Nothing in `pending_permissions` ties a token to a process generation or session, so tapping an old Telegram button after a crash, respawn, or `/cancel` can approve a *different* request.
5. **Kanban "shadow verification" on the live `kanban.db` means cards run twice.** The spec also still allows a second writer to bypass `board.py`, and laundering untrusted email into trusted profiles through cards is unaddressed.

---

## 1. ToS & Compliance Edge Cases

### 1.1 Google Antigravity Section 6

The basic architecture (ACP client as a UI, official binary owns the loop, personas in `GEMINI.md`/`AGENTS.md`) matches the permitted list as quoted. The gaps are where the hub drifts from **transport** toward **harness**:

| # | Edge case | Why it's a 6(a)/6(b) risk | Fix |
|---|---|---|---|
| G1 | **Kanban prompt construction** (§4.4.4: "card title, notes, and comments") | Once someone adds "You are Worker. Follow proof protocol. Output `PROOF:` …" to the template, the hub is injecting a system prompt, which is exactly 6(b). | All role/protocol text lives in workspace `AGENTS.md`/skills. Hub-authored prompt text gets a hard rule: user-voice task text plus data only, no "you are", no tool schemas, ≤ N lines. Add a unit test that lints the templates. |
| G2 | **`proof_check` close-gate** | If the hub parses agent output for markers and then *runs `board.py` actions itself*, it is executing tools from model output. That breaks Invariant 2 in spirit. | The agent closes the card **with its own shell tool** (`board.py close --proof …`). The hub only *checks DB state afterwards* and re-opens the card or alerts if proof is missing. The hub never acts on parsed model text. |
| G3 | **ACP client capabilities** | If `initialize` advertises `fs.readTextFile`/`writeTextFile`/`terminal`, the hub becomes the agent's tool executor. That's a supported interface, but it muddies Invariant 2 and adds attack surface. | Advertise `clientCapabilities: { fs: {readTextFile:false, writeTextFile:false}, terminal:false }`. Write this into §3.2 explicitly. |
| G4 | **`authenticate` / auth methods** | `initialize` returns `authMethods`. A helpful implementer will wire `authenticate` and end up handling login URLs and tokens. | Hub **never** calls `authenticate`. On auth-required errors it sends a Telegram message: "run `agy` login on <host>". Redact child stderr (it can print auth URLs or tokens) before logging. |
| G5 | **Model selection mechanism** | Config has `model = "gemini-4-neon-high"` and `/model` exists, but **no mechanism is specified**. If the implementation ends up editing agy's settings files or env vars it doesn't document, that is not a "supported customization mechanism". | Phase 0 must establish the supported path (CLI flag, ACP `session/set_model`/config options **[VERIFY: may be unstable/feature-gated]**). If none exists, delete `model`/`/model` for ACP backends. |
| G6 | **Vendor config dir as workspace** | `profiles.antigravity.workspace = ~/.gemini/antigravity-cli/scratch` puts the hub's `.inbox/` writes and the agent's cwd **inside the vendor's credential/config tree**. One `../` and the agent reads its own OAuth state. Even if that's not technically 6(a), it's indefensible in an audit. | Move it to `~/acp-workspaces/antigravity`. Add config validation that refuses any workspace under `~/.gemini`, `~/.claude`, `~/.codex`, `~/.config/acp-hub`, or `~/.ssh`. |
| G7 | **Commercial vs personal entitlement** | Invariant 5 says "single-user personal". Dedicated builder/advisor profiles may serve a business. Whether consumer/individual Antigravity tiers allow business use is a terms question, not a technical one. **[VERIFY]** | Write down which entitlement each profile runs under. If any profile is business work, confirm the plan allows it or move it to a business/API entitlement. |
| G8 | **Failover across model tiers** | `neon_high → hydrogen_low` within one account is fine. Anything that looks like **getting around usage limits** (multiple accounts, hammering retries) is the classic ToS trap. | Single account per vendor, enforced by docs. Honor `retry_after`. Never retry the same backend within its cooldown. Log every failover. |

### 1.2 Claude Pro/Max via `claude -p`

- **`claude -p` (the official Claude Code binary) is the defensible path.** **`claude-code-acp` (listed in the SPEC §2 diagram) is not obviously defensible.** That adapter drives Claude Code through the Claude Agent SDK. Anthropic has published guidance saying subscription (Free/Pro/Max) OAuth is meant for Claude Code and Claude.ai and **not** for third-party products, including Agent-SDK-based ones. **[VERIFY current wording.]** Remove `claude-code-acp` from the diagram, or explicitly mark it "API-key only".
- **"Automated or non-human access."** Consumer terms have historically banned bot/script access except via API key or where explicitly permitted. **[VERIFY.]** Headless Claude Code is arguably "explicitly permitted". **Unattended cron and Kanban dispatch through a subscription is the gray zone.** Recommendation: `claude_pro` is a fallback **only for human-initiated Telegram turns**. It is banned for `crons`, `kanban`, and anything in `isolated`/untrusted ingress. Enforce this with a per-backend `allowed_origins = ["telegram"]`.
- **Permissions:** `claude -p` has no interactive approval channel. Your options are `--permission-mode`, `--allowedTools`/`--disallowedTools`, or `--permission-prompt-tool` (an MCP tool that *you* would implement, which brings you back to "hub executes tool-adjacent logic"). The config passes **none of these**, so behavior falls back to defaults. Pin them explicitly.
- **Weekly and 5-hour caps:** a single runaway cron failing over to Claude can burn your interactive Claude budget for the week. Add a per-backend daily turn budget.

### 1.3 Codex CLI

- `codex exec` is the official non-interactive mode, and ChatGPT-plan sign-in for Codex is supported. OpenAI's docs have steered **CI/automation toward API keys**. **[VERIFY.]** Apply the same `allowed_origins` restriction as Claude.
- `codex exec` cannot ask for approval. You must pin `--sandbox` (`read-only` vs `workspace-write`) and the approval mode explicitly, or defaults decide your security posture.
- No resume handling is specified (`codex exec resume …` **[VERIFY flag shape]**). As written, every Codex fallback turn starts with zero context.
- `codex-acp` (in the diagram) is a third-party adapter around Codex internals. The terms posture is unclear. Same treatment as `claude-code-acp`.

---

## 2. Rust & ACP Protocol Pitfalls

### 2.1 `agent-client-protocol` crate vs custom JSON-RPC

- The crate is **pre-1.0, Zed-driven, and has a history of breaking changes**. Newer methods sit behind `unstable` features. Historically its connection types used `?Send` futures and expected a `LocalSet`/`spawn_local` design **[VERIFY at pinned version]**. That fights directly with `#[async_trait] pub trait AgentBackend: Send + Sync` and with a multi-threaded tokio runtime.
- **Recommendation:** use the **schema/types crate only** (or vendored structs generated from the captured traces) plus a **custom ~300-line transport** that you control. Pin the exact version with `=x.y.z`. Add a CI test that replays `docs/acp-wire-traces.md` fixtures against your deserializers, so an `agy` upgrade that changes the wire format fails CI instead of production.
- Deserialize with `#[serde(other)]` / unknown-variant tolerance on `session/update` kinds. `agy` *will* add update types you don't know.

### 2.2 Bidirectional JSON-RPC: the parts the spec skips

| Pitfall | Required behavior |
|---|---|
| Two independent ID spaces | Outbound IDs come from your counter. Inbound request IDs are **opaque `serde_json::Value` (string or number)** and must be echoed back exactly. Don't parse them into `u64`. |
| Unknown inbound requests | Reply `-32601 Method not found`. **If you ignore them, the agent hangs forever** waiting for the response. |
| Notifications vs requests | `session/cancel` is a **notification** (no id). `session/request_permission` is a **request** that the agent blocks on. |
| Respawn breaks ID meaning | Every pending map entry must be keyed by **`(process_epoch, request_id)`**. See P0-4. |
| Framing | NDJSON lines can be huge (tool output, base64 images). Use `LinesCodec::new_with_max_length(16 MiB)`. On overflow, kill the process; don't silently desync. |
| stderr | **Drain stderr continuously** in its own task, into a bounded ring buffer that goes to the logs (redacted). An undrained 64 KiB pipe deadlocks the child. Classic. |

### 2.3 `session/load` vs `session/new`

- **`session/load` replays the whole conversation history** to the client as `session/update` notifications *before* the `session/load` response comes back. According to the ACP spec, the agent re-sends past user and agent message chunks so the client can rebuild its UI. If the hub routes those notifications into the live Telegram stream, a transparent reload after the idle reaper runs will re-post or re-edit old content into the chat. Required handling:
  - Put the session into a `Loading` state. Drop or discard every `session/update` for that `sessionId` until the `session/load` response arrives. Only then accept `session/prompt`.
  - Budget for it. A long advisor or chief-of-staff thread can replay megabytes of NDJSON on every reload. With a 30-minute idle reaper, a chat you use a few times a day pays that cost on almost every message. The "<50 ms per-turn overhead" target in SPEC §2.1 is only true for warm processes. Measure the reload cost in Phase 0.
- **`session/load` must be given the same `cwd` and `mcpServers` again.** If the profile's `/workspace` override changed between turns, loading the old session with a new `cwd` is undefined behavior. Either ban `/workspace` changes on a live session (force `/new`), or store `cwd` per vendor session and always reload with the stored value.
- **A failed load that silently falls back to `session/new` loses context.** SPEC §3.2 says "notifies the user". That has to be a hard, visible message (`⚠️ Previous session could not be restored; started fresh`) and must never be skipped for `active_chat` triggers. Otherwise a Stripe or Link trigger lands in a blank session that has none of the context the prompt assumes.
- **The `sessions` table keeps one `vendor_session_id` per (profile, chat), and that is wrong.** Failover from `agy` to `claude` will overwrite the agy session ID with a Claude one (or the reverse). When the cooldown expires, you can no longer return to the original agy thread. Fix: a `vendor_sessions(profile_name, chat_id, backend_id, vendor_session_id, cwd, created_at, last_used_at)` table keyed by all three, plus `sessions.active_backend_id`.
- **`/resume <id>` is unvalidated.** It lets you bind any vendor session ID, including one created by a different profile or workspace. At minimum, check that the ID is in `vendor_sessions` for the same profile and backend, or require `/resume --force`.

### 2.4 The `agent-client-protocol` crate vs a custom client
- The Rust ACP crate is pre-1.0, and its API has changed between minor versions. Historically its `Agent`/`Client` traits used `?Send` futures and expected a `LocalSet`/single-threaded executor. That doesn't fit `#[async_trait] trait AgentBackend: Send + Sync` running on a multi-threaded Tokio runtime. If that's still true, you either run every ACP connection on a dedicated `LocalSet` thread (which complicates supervision) or fight the borrow checker for days.
- **Recommendation:** default to a **custom ~300–400 LOC JSON-RPC client**. If a schema-only crate is available, use it for the wire types (or vendor the types). Don't use the crate's connection/runtime layer. Pin with `=x.y.z` if you do adopt it. Phase 0 should test **crate ergonomics with `Send` bounds**, not just whether the schema matches.
- **Bidirectional request IDs:** hub→agent IDs and agent→hub IDs are separate namespaces. Agents may use numbers *or* strings. `request_id: String` in `BackendEvent::PermissionRequest` and `respond_permission` is lossy: `5` and `"5"` are different JSON-RPC IDs, and echoing back the wrong type will be silently ignored by a strict agent, leaving the turn hung forever. Store the ID as `serde_json::Value` (or `enum RequestId { Num(i64), Str(String) }`) and echo it back exactly.
- **Client capabilities are a security and compliance decision.** If `initialize` advertises `clientCapabilities.fs.readTextFile/writeTextFile` or `terminal: true`, the agent will route file and terminal operations *through acp-hub*. The hub then becomes a tool executor, which conflicts with invariant §1.2(2)/(3) and moves the sandbox boundary into your code. **Advertise `fs: {readTextFile:false, writeTextFile:false}, terminal: false`.** Any unexpected `fs/*` or `terminal/*` request from the agent should get JSON-RPC error `-32601`.
- **Unknown agent→client methods and notifications** (`session/update` variants such as `plan`, `available_commands_update`, `current_mode_update`, thinking chunks) must be ignored without error. Don't `#[serde(deny_unknown_fields)]` anything on the inbound path, and don't fail a turn because of an unknown `sessionUpdate` tag.

### 2.5 Process supervision
- **Orphaned grandchildren.** Sending `SIGTERM` or `SIGKILL` to the `agy` PID does not kill shell commands, MCP servers, or headless Chromium sessions it spawned. Fix: spawn each backend in its own process group (`CommandExt::process_group(0)`), and on escalation `killpg(-pgid, SIGTERM)` then `killpg(-pgid, SIGKILL)`. On Linux, also consider `prctl(PR_SET_PDEATHSIG)` through `pre_exec` so children die if acp-hub crashes. Set `kill_on_drop(true)` on the `Child`.
- **stderr deadlock.** If you pipe `stderr` and don't drain it continuously, the child blocks once the pipe buffer (~64 KiB) fills. This shows up as a hang only under verbose errors. Always spawn a stderr drain task into a ring buffer, which is also what rate-limit detection needs.
- **Crash loop.** The "transparently respawn + `session/load` on next turn" design has no backoff. If the stored session is corrupt, every message triggers spawn → load → crash. Add per-backend respawn backoff and a circuit breaker. After N failed loads, drop the `vendor_session_id` and tell the user.
- **Process topology is not specified.** Is there one `agy acp` process per (profile, chat), per profile, or per backend? ACP lets one process host several sessions. Decide this explicitly, because it determines memory use on the Pi (each `agy`/Node child is likely 100–300+ MiB, which makes the hub's own "<25 MiB RSS" target largely irrelevant). Add `max_warm_processes` with LRU eviction.
- **No turn timeout.** A stuck turn holds the chat lock forever, and cron and Kanban turns have no wall-clock cap. Add `turn_timeout_secs` per profile and per cron, enforced with the same cancel → kill-process-group escalation.

### 2.6 Backpressure
- `events_tx: mpsc::Sender<BackendEvent>` is a bounded channel, so its sender awaits when it's full. If the ACP stdout reader task does `events_tx.send().await`, and the consumer is stuck in a Telegram `editMessageText` retry after a 429 (`retry_after` can be 30 s or more), the reader stops. The child's stdout pipe then fills and the agent blocks. Worst of all, the **`session/request_permission` request never gets read**, so no button is ever posted. That is a deadlock caused by UI latency.
- **Fix:** keep one demux reader task per child that **never awaits on downstream consumers**:
  - JSON-RPC responses go to `oneshot` senders in a `HashMap<RequestId, oneshot::Sender>`.
  - Agent→client requests (permission) go to an unbounded or high-priority channel. They are rare and must never be dropped.
  - `TextDelta`/`ToolActivity` are merged into a per-turn `watch`/`Mutex<TurnView>` state that the Telegram renderer samples every 1800 ms. Streaming text is state, not a queue of events.
- Telegram sends must have their own per-bot rate limiter (about 1 msg/s per chat, about 30/s global, 20/min for groups) shared across *all* turns on that bot, not one per turn.

### 2.7 `/cancel` races
- **`/cancel` and `callback_query` must bypass the per-chat serialized queue.** If the Telegram update loop handles updates by awaiting the chat's turn, then `/cancel` and permission button taps queue up *behind the turn they need to unblock*, and the chat deadlocks. Route updates like this: control commands (`/cancel`, `/status`, `/pause`, callback queries) run immediately; prompts go into the per-chat queue. Also, never `await` a turn inside the `getUpdates` loop.
- **The ACP cancel rules have to be followed exactly.** After sending `session/cancel`, the client **must** answer every outstanding `session/request_permission` for that session with `outcome: cancelled`. The agent then ends `session/prompt` with `stopReason: "cancelled"`. If you skip this, `agy` may keep waiting on the permission and your 5 s escalation will SIGKILL a process that would have exited cleanly. Order: mark the turn cancelling → resolve pending permissions as cancelled → edit their Telegram messages → send `session/cancel` → wait 5 s → kill the process group.
- **Stale cancel against the next turn.** If `/cancel` arrives just after `TurnComplete` and the next queued prompt has already started, a naive implementation cancels the wrong turn. Fix: monotonic `turn_id`. `/cancel` captures the current `turn_id`, and the cancel is a no-op if it changed.
- **SIGKILL in the middle of writing a session.** If the escalation kills `agy` while it is persisting conversation state, the next `session/load` may fail or return a truncated history. Treat "killed" as "next load may fail" and use the circuit breaker from 2.5.
- **Prompts that arrive during cancellation** must queue up. They must not race the respawn.

### 2.8 Telegram callback races
- **Double tap, tap after timeout, tap after cancel, and tap after a hub restart** all need one atomic compare-and-set:
  `UPDATE pending_permissions SET resolved_at=?, decision=? WHERE token=? AND resolved_at IS NULL AND expires_at > ?`. Act only if `changes() == 1`. Otherwise `answerCallbackQuery(text="Already handled / expired")`.
- **`pending_permissions` stored in SQLite does not survive a restart, and it isn't supposed to.** After a hub restart, the child process and its JSON-RPC request are gone, so a stored token is a live-looking button that does nothing. On startup: `UPDATE pending_permissions SET resolved_at=now WHERE resolved_at IS NULL` and edit each message to `⚠️ Hub restarted — request void`.
- **Bind tokens to (bot, profile, chat, turn_id, vendor_request_id).** Check that the callback's `message.chat.id` and receiving bot match the row. 8 hex characters (32 bits) is fine against guessing. The real risk is mixing up rows across turns and bots.
- **Validate `option_id` against the stored `options_json`.** Never pass callback_data through as the option ID. callback_data is limited to 64 bytes, so put `perm:<token>:<idx>` in it and look up the option by index.
- **Answer `callbackQuery` immediately**, before the SQLite write and the JSON-RPC response, or the iPhone shows a spinner and the user taps again.
- **Update offsets give at-least-once delivery.** If `next_update_id` is persisted after async dispatch and the hub crashes in between, a prompt or `/new` gets processed twice on restart. Persist the offset *before* dispatch (at-most-once, which is better for prompts that cause side effects), or dedupe on `update_id`.
- **Restrict chat type, not just sender.** `from.id` allowlisting doesn't stop someone adding the bot to a group with the owner in it, where replies would then be visible to everyone. Require `chat.type == "private"` and `chat.id ∈ allowed`.

### 2.9 SQLite (the hub's own DB)
- **Pick one: `rusqlite` or `sqlx`.** SPEC line 5 lists both. Use `rusqlite` with `bundled`.
- `rusqlite` is synchronous. Calling it from async handlers blocks Tokio worker threads, and a 5 s `busy_timeout` will freeze a worker. Run one dedicated DB actor thread that owns the single write connection and talks over channels (or wrap every call in `spawn_blocking`).
- **There's no migration strategy.** Use `PRAGMA user_version` with ordered migrations from day one.
- **Nothing gets pruned.** `trigger_audit` advertises a 24 h window but nothing deletes rows. `deferred_notifications` and `pending_permissions` grow forever. Add a janitor.
- **`~` in `state_db`, `kanban_db`, and `secrets_file` is not expanded** by rusqlite or `std::fs`. Expand it explicitly in `config.rs` and reject relative paths.
- **Delivery isn't idempotent.** If the hub dies between the Telegram send and `delivered_at` being set, the message is delivered twice. Acceptable, but document it.

---

## 3. Security & Isolation Gaps

### 3.1 `env_clear()` mostly protects nothing that matters
SPEC §5.1 treats environment scrubbing as the isolation boundary. It isn't. **Every child runs as the same Unix user as acp-hub**, so anything the hub can read, the agent's shell tool can read too:

| Asset | Where it lives | Stopped by `env_clear()`? |
|---|---|---|
| Telegram bot tokens + trigger token | `~/.config/acp-hub/secrets.env` (same user, chmod 600 ≠ protection from self) | **No.** `cat` works. |
| 1Password service account token | `~/.config/agent-gateway/op-service-account-token`, a **plaintext file** | **No.** This is the most valuable credential on the machine. |
| SSH keys | `~/.ssh/id_*` | **No.** Only `SSH_AUTH_SOCK` is removed. |
| agy / Claude / Codex OAuth | macOS Keychain (Mac); **plain files under `~/.gemini`, `~/.claude`, `~/.codex` on the Pi** (no Keychain) | **No.** On Linux these are readable files. On macOS, whether Keychain ACLs prompt depends on how the item was created, so you can't rely on it. |
| Stripe Link / Todoist / Twilio config | various dotfiles and `system/*.py` configs | **No.** |

Consequences:
- The "zero 1Password/Stripe/Twilio/SSH credentials" claim for `gmail`/`sms` (SPEC §5.1, §9) **is false** as designed. That profile's workspace is `/home/tau/workspaces/agents/gmail`, the same user and home directory as `chief` and `ops`.
- A prompt-injected agent with any file-read tool can exfiltrate the 1Password token. Exfiltration routes include a web-fetch tool, an allowed MCP tool, writing it into a Kanban card that a trusted agent later acts on, or a `POST /trigger` (see 3.4).
- **`env_clear()` also breaks the CLIs:**
  - Under launchd, `PATH` is `/usr/bin:/bin:/usr/sbin:/sbin`. `/opt/homebrew/bin/claude` is a Node script with `#!/usr/bin/env node`, so passing `PATH` through gives **`env: node: No such file or directory`**. `codex` (relative `command = "codex"`) won't resolve either.
  - Missing `TMPDIR`, `LANG`/`LC_ALL`, `XDG_*`/`DBUS_SESSION_BUS_ADDRESS` (Linux secret-service), `NODE_EXTRA_CA_CERTS`, and proxy variables cause silent auth or locale failures.
  - **Fix:** use an explicit `env = { PATH = "...", LANG = "en_US.UTF-8", TMPDIR = "..." }` per backend instead of passing parent values through, and require absolute `command` paths.

**The real boundary is the OS:**
- **Pi:** run untrusted ingress profiles (`gmail`, `sms`) as a **separate Unix user** (`acp-untrusted`) with its own `$HOME`, its own agy login, and no read access to `/home/tau`. Better still, use a `systemd` unit with `ProtectHome=tmpfs`, `BindPaths=` for only the gmail workspace, `PrivateNetwork=` or an egress allowlist, and `NoNewPrivileges=`. Bubblewrap also works. The hub spawns it via `sudo -u acp-untrusted` (with a narrow sudoers rule) or a socket-activated helper.
- **Mac:** the trusted profiles (advisor, antigravity) at least need the 1Password token moved out of a plaintext file. Use `op` with biometric/desktop integration, or `secrets_cmd` scoped to the profile that needs it.
- **Downgrade the docs.** Until this is done, SPEC §5.1 and §9 must say *"env scrubbing prevents accidental inheritance only; it is not a sandbox."*

### 3.2 Untrusted ingress (Gmail/SMS) prompt injection
- **`deny_all` only covers tools that ask permission.** It applies only to tools that actually emit `session/request_permission`. Tools the agent's own settings auto-approve never reach the broker. That includes read-only tools, commands allowlisted in workspace or user settings, MCP tools marked trusted, hooks, and anything previously granted "Allow Always". **Phase 0 must list which `agy` tools run without asking** under `--sandbox` in the gmail workspace, and what `--sandbox` actually restricts (file reads outside cwd? network?). Today the spec assumes semantics nobody has verified.
- **Second-order injection through Kanban is the biggest unaddressed risk.** The gmail profile gets "a single card-filing script" (SPEC §9). The card text is attacker-controlled. The Phase 4 dispatcher then picks that card up and runs it as an `isolated` turn under **`chief`/`ops`/Worker, which have secrets and `auto_sandbox` approvals**. That is privilege escalation by laundering untrusted text into a trusted task queue. Required controls:
  - Cards created by untrusted profiles carry `origin=untrusted:<profile>`, set by the hub or filing script and not by model output.
  - The dispatcher **never auto-executes** untrusted-origin cards. They need a Telegram approval tap (`needs-approval`), or they run under an untrusted policy profile only.
  - Untrusted content is passed to downstream agents fenced and labelled as data (`<untrusted_email>…</untrusted_email>`), never merged into the card title or instructions.
- **`/trigger` from `hermes-gmail-hook.py` with `target: "isolated"` must be pinned to the gmail profile by the token** (3.4), not chosen by the request body.
- **Attachments:** Telegram filenames go into `<workspace>/.inbox/<timestamp>_<name>`. Sanitize `name` (strip `/`, `..`, NUL, leading `.`), cap size, and clean up old files. Images and PDFs are injection carriers too, but they come from the owner only, so the risk is acceptable.

### 3.3 Approval broker bypasses
- **"Allow Always" permanently bypasses the broker.** When the operator taps `allow_always`, the *agent* saves the grant in its own settings. Every later run, including unattended cron and Kanban runs and any other profile sharing the same agy config under the same `$HOME`, then executes that tool without asking. One tap from a phone at 23:00 becomes a standing grant you can't revoke from Telegram. Fix: hide `allow_always` by default (`approval_show_allow_always = false`), or remap it to `allow_once`. If you keep it, log every grant to `permission_audit` and add a `/grants` view.
- **`auto_sandbox` asks the hub to judge safety from metadata the agent controls.** "Auto-selects allow for workspace-local safe actions" means classifying `title`/`kind`/`rawInput` text. That is a hand-rolled security classifier working on model output. **Fail closed:** auto-allow only when `toolCall.kind ∈ {read, search, think, fetch?}` *and* every `locations[].path`, once canonicalized, is under the workspace root. Everything else is rejected or escalated to Telegram. Decide by option `kind` (`allow_once`/`reject_once`), never by guessing from the `option_id` string.
- **The approval message displays agent-controlled `title`.** An agent can label `rm -rf ~` as "Read README". Show the **raw command / `rawInput`** (HTML-escaped, truncated, in `<pre>`) as the primary content and the title only as secondary.
- **Telegram can override policy.** Untrusted profiles must not accept `/mode` overrides. Add `policy_locked = true` and enforce a policy floor in `session.rs`, not in the Telegram handler. `/mode` must never relax a cron or trigger turn's policy.
- **`/workspace` traversal.** "Restricted to configured allowed roots" must `canonicalize()` (resolving symlinks) *before* the prefix check. `allowed_roots` is also missing from `config.example.toml`.
- **HTML injection.** Agent output rendered as Telegram HTML must be escaped before you add your own tags. Never pass agent-produced `<a href>` through unchecked.

### 3.4 Localhost HTTP risks
- **The bearer token can be read by every child process** (same user; `secrets.env` is readable, see 3.1). Any agent can therefore `curl -H "Authorization: Bearer …" 127.0.0.1:7780/trigger` to:
  - inject prompts into **another profile's** `active_chat` (gmail → chief escalation), or
  - wake itself up with `respect_quiet_hours=false` in a loop (quota burn, spam).
- **Fix: per-source tokens with scopes.**
  ```toml
  [[http.tokens]]
  name = "link-watch"; token_env = "TRIGGER_TOKEN_LINK"; profiles = ["chief"]; targets = ["active_chat"]
  [[http.tokens]]
  name = "gmail-hook"; token_env = "TRIGGER_TOKEN_GMAIL"; profiles = ["gmail"]; targets = ["isolated"]
  ```
  Keep these tokens in a file the agent user can't read, which in practice requires the separate-user split from 3.1. On Linux, consider a Unix domain socket checked with `SO_PEERCRED` instead of TCP.
- **127.0.0.1 is reachable by every local user and every local browser.** Pi's `agent-chromium` and the Mac's `agent-chrome` are agent-driven browsers, so a malicious page can make requests to `127.0.0.1:7780`. The bearer header blocks simple CSRF, but you still need to:
  - validate the `Host` header (`127.0.0.1:7780`/`localhost:7780` only) to block DNS rebinding
  - send no CORS headers
  - reject `GET` with side effects
  - compare tokens in constant time
  - cap request bodies (64 KiB)
- **`/health` shows active profiles, sessions, and cooldowns.** Low sensitivity, but put it behind the same auth or reduce it to `{"ok":true}` when unauthenticated.
- **A2A on `:8443` over Tailscale is not localhost.** It's reachable from every device on the tailnet. It needs authentication (Tailscale `tailscale serve` with identity headers, or mTLS) and a profile/target scope. Cut it from Phase 4 entirely (see 4.5).
- **Financial triggers.** The example `/trigger` payload (*"Complete checkout for card 8a353a0f"*, `respect_quiet_hours:false`, `active_chat`) has a model carry out a payment from a webhook. If that chat is currently failed over to `claude_pro`, a different vendor with different tool settings does the checkout. Pin side-effectful triggers to one backend (`allow_failover = false`) and require `telegram_interactive` for them, whatever the chat's current `/mode`.

### 3.5 Logging & audit
- `tracing` at `debug` will log prompts, tool inputs (which may contain secrets the agent just read), and JSON-RPC frames. Redact by default and keep a separate opt-in `wire_trace` file with `0600` permissions and rotation.
- There's no permission audit table. Add `permission_audit(token, profile, chat_id, tool_kind, raw_input_hash, decision, decided_by, decided_at)`. The Phase 3 exit gate (*"zero leaked secrets"*) can't be checked without it.

---

## 4. Operational & Migration Risks

### 4.1 Mac: login user vs dedicated service user, TCC, Keychain, power
- **TCC responsibility.** When launchd starts `acp-hub`, acp-hub is the *responsible process* for TCC, and every child (`agy`, `node`, `bash`) inherits that attribution. Access to `~/Documents` (this repo is at `~/Documents/1Projects/acp-hub`), `~/Desktop`, `~/Downloads`, iCloud Drive, removable/network volumes, Contacts, Calendars, and Local Network will raise a prompt **nobody sees** on a headless LaunchAgent, which ends in silent `EPERM`.
  - **Rebuilds lose TCC grants.** `cargo build` produces an ad-hoc signed binary, and TCC grants are tied to the code signature, so a grant can disappear after a rebuild. Sign with a stable identity (a self-signed code-signing cert works: `codesign -s "acp-hub-local" --options runtime`) and install to a fixed path (`~/.local/bin/acp-hub`) before granting Full Disk Access or specific folder access.
  - **Local Network privacy (Sequoia+).** Reaching a LAN compute host (`192.0.2.10`) from children requires a Local Network grant for the responsible binary.
- **Keychain availability.** A LaunchAgent in `gui/<uid>` can reach the login keychain only while it is unlocked. After a reboot with FileVault and no login, agy/claude auth fails. Running as a headless service user (no GUI session, so its own keychain is locked) makes this worse: you'd have to log `agy`/`claude` in again under that user, and Keychain items may not be readable without an Aqua session. **Decision: on the Mac, run under your normal macOS login user in `gui/<uid>` as a LaunchAgent.** Drop any separate service-user hedge from SPEC §9.
- **Power.** A MacBook Pro sleeps with the lid closed or on battery. Cron at 05:00 CT won't fire, and Telegram long-polling stops. Either accept this (and document it) or use `pmset`/`caffeinate -s` with AC power. Add a missed-run policy (`catch_up = "once" | "skip"`) to crons.

### 4.2 Pi 5 `aarch64` builds
- **The "rustls = zero cross-compile pain" claim is outdated.** Recent `rustls` versions default to the **`aws-lc-rs`** crypto provider, which needs a C toolchain and CMake (and sometimes clang/bindgen) for the *target*. Cross-compiling from macOS to `aarch64-unknown-linux-gnu` will fail without a sysroot. `rusqlite` `bundled` compiles SQLite C through the `cc` crate and has the same need for a cross C compiler.
- **Options, best first:**
  1. **Build natively on the Pi 5.** Release builds of a tokio+axum+reqwest+rusqlite binary take minutes on a Pi 5 and need no cross toolchain. Do this from a git checkout or a CI runner.
  2. `cargo zigbuild --target aarch64-unknown-linux-gnu.2.36` (Bookworm's glibc). Zig provides the C cross compiler for both SQLite and aws-lc. Or switch reqwest to the `rustls-tls` + **`ring`** provider (`default-features = false`) to remove the CMake dependency.
  3. `cross` (Docker). It works, but adds Docker to your Mac workflow.
- **Avoid musl "static" builds.** musl has a slower allocator and DNS quirks, and glibc dynamic linking on Bookworm is fine. Change SPEC §2.1 from "single static binary" to "single binary, glibc ≥ 2.36".
- **Page size.** The Pi 5 kernel defaults to **16 KiB pages**. Don't add `jemalloc`/`tikv-jemallocator`, since builds that assume 4 KiB pages crash. Stay on the system allocator.
- **RSS targets are measuring the wrong thing.** "<30 MiB" for the hub is easy. The binding constraint is warm `agy` children (likely hundreds of MiB each) plus Chromium, voice, and Jetson clients on an 8 GiB Pi. Set a **total-system memory budget** and `max_warm_processes`, and measure the children in Phase 0.

### 4.3 Kanban dual-writer
- **Pick the `board.py` seam and remove the "or direct SQLite transactions" option** (SPEC §4.4). Direct writes couple a Rust binary to a Python-owned schema across **two separate DB files** (`kanban.db` + `kanban_meta.sqlite`). SQLite gives you no atomicity across two files unless you `ATTACH` both inside one `BEGIN IMMEDIATE` transaction, and `board.py`/`ledger-sync.py` don't do that, so their invariants break.
- **Never run `PRAGMA journal_mode` on databases you don't own.** WAL mode is persistent in the file. Switching it from Rust changes behavior for every Python writer, including Python's `sqlite3` default 5 s timeout. If `board.py` uses rollback-journal mode, a long acp-hub read transaction blocks its writers.
- **Atomic claim through `board.py`:** require a `board.py claim --worker acp-hub:<pid> --json` subcommand that does `BEGIN IMMEDIATE; UPDATE … SET status='claimed', claimed_by=?, claimed_at=? WHERE id=? AND status='ready'; ` and checks `changes()`. If `board.py` doesn't have this today, add it to `board.py` (Python, one place) rather than copying the logic into Rust.
- **Phase 4's "shadow verification with zero disruption" is unsafe as written.** If acp-hub's dispatcher points at the **live** `~/.hermes/kanban.db` while Hermes is still dispatching, both will claim and run cards. That means double execution of side effects (Stripe checkouts, emails, Todoist edits). Shadow mode must either:
  - use a **copy** of the DB (`sqlite3 .backup` snapshot) with `board_cli` pointed at it, or
  - run in **`dry_run = true`**, where it logs what it *would* claim and never writes.
  
  Add `kanban.mode = "off" | "dry_run" | "live"` to the config.
- **Leases and crash recovery.** If acp-hub crashes mid-card, the card stays `claimed` forever. Add `claim_lease_secs` and a reaper that returns expired claims to `ready` (or `needs-approval` if any tool activity happened).
- **`ledger-sync.py` contract.** Status transitions written by acp-hub must match exactly what `ledger-sync.py` mirrors (`needs-approval`, closed-with-proof, and so on). Write a contract test: fixture DB → acp-hub dispatch (mock backend) → run `ledger-sync.py --dry-run` → assert the expected Todoist operations.

### 4.4 Cutover & rollback
- **Only one `getUpdates` consumer is allowed per bot token** (Telegram returns 409 Conflict). The plan uses a staging bot for the Pi shadow, which is right. But Phase 3's Mac cutover of the primary bot has to fully `bootout` the Python bridge *before* acp-hub starts, and rollback has to do the reverse. Make it a script, not prose.
- **Rollback isn't really under 2 minutes.** After acp-hub has run:
  - Updates it consumed are gone from Hermes's offset.
  - Kanban rows may sit in acp-hub-specific `claimed` states.
  - Conversations held in acp-hub's agy sessions don't exist in Hermes.
  - Webhook URL flips are "git checkout or env toggle", which is undefined.
  
  Fix: webhook senders read their target from a single file (`$TAU_LEGACY_CONFIG_DIR/trigger_url`), so rollback is one `echo`. The rollback script must also release acp-hub claims (`board.py release --worker 'acp-hub:*'`).
- **Failover after side effects.** SPEC §3.4(3) says "if no side effects occurred yet". The hub can't know that. Rule: **if any `ToolActivity` or permission request was seen in the turn, never automatically retry it on another backend.** Report the failure and let the operator re-prompt.

### 4.5 Scope creep and simpler alternatives
- **The estimates are 2–3× optimistic.** Phases 0–5 add up to about 7–10 days. Realistically, Phase 1 alone (a custom ACP client with correct cancel and permission semantics, a multi-bot Telegram client with streaming edits, a mock ACP agent, crash and respawn handling) is 4–6 focused days. Phase 4 (Kanban + untrusted-user split + cross-builds + shadow) is a week.
- **Cut from v1:**
  - `DirectApiBackend` (it isn't in any phase anyway; remove it from the §2 diagram).
  - **A2A `:8443`** (a separate project).
  - **`codex_cli`** until a real need shows up.
  - **Multi-bot** in Phase 1 (do one bot, then generalize).
  - `/model`/`/effort` until Phase 0 confirms how `agy acp` accepts a model (`session/set_model`? CLI flag? config file?). `model = "gemini-4-neon-high"` in the config has no defined wire mapping today.
- **Replace built-in cron with OS timers.** Use launchd `StartCalendarInterval` / systemd `.timer` units that run `gate_command && curl /trigger`. This removes `cron.rs`, `cron`/`chrono-tz` timezone edge cases (DST transitions in America/Chicago: 02:00 runs fire twice or never), and missed-run logic, because the OS already handles all of that. Quiet hours and `NO_REPLY` stay in the hub, since they're delivery policy.
- **A cheaper path worth considering first:** add ACP permission buttons to the **existing Python `agy-telegram` bridge** (probably a few hundred lines), and migrate the advisor profile to `agy -p --resume` invoked as a subagent or tool from Hermes (explicitly allowed by §6). That resolves the compliance violation, which is the actual urgent problem, in about 1 day. The Rust hub then becomes an optional performance and consolidation project instead of a compliance blocker. **Make "Stop here after Phase 3" the default outcome, and treat Phase 4 as needing a written justification.**

---

## 5. Prioritized Must-Fix Changes Before Phase 0/1 Coding

### P0 — Block coding until fixed in SPEC/PLAN/config

| # | Change | Exact edit |
|---|---|---|
| P0-1 | **Correct the isolation claim** | SPEC §5.1: add *"`env_clear()` prevents accidental env inheritance only; it is NOT a security boundary. All children run as the hub's OS user and can read any file it can."* SPEC §9 row "Untrusted email/SMS…": replace the mitigation with *"Separate OS user `acp-untrusted` (Pi: systemd `ProtectHome=tmpfs`, `BindPaths=<gmail workspace>`, `NoNewPrivileges=yes`, egress restricted), own agy login, no read access to `/home/tau`; `deny_all` + `--sandbox` as defense-in-depth only."* |
| P0-2 | **Kanban second-order injection** | SPEC §4.4: add step 3a: *"Cards with `origin` starting `untrusted:` are never auto-claimed; they are routed to `needs-approval` and require a Telegram approval tap. Untrusted text is passed to downstream agents inside `<untrusted_input>` fences, never in card title/instructions. `origin` is set by the filing script from the calling profile, never by model output."* |
| P0-3 | **Scoped trigger tokens** | SPEC §4.2 + config: replace the single `bearer_token_env` with a `[[http.tokens]]` array (`name`, `token_env`, `profiles`, `targets`, `allow_quiet_hours_override`). The request body's `profile`/`target` must be ⊆ the token's scope, else 403. Add Host-header validation, constant-time compare, 64 KiB body cap. |
| P0-4 | **ACP client capabilities** | SPEC §3.2: add *"`initialize` advertises `clientCapabilities = { fs: { readTextFile: false, writeTextFile: false }, terminal: false }`. Any agent→client `fs/*` or `terminal/*` request is answered with JSON-RPC error `-32601`. acp-hub never executes tools."* |
| P0-5 | **Request ID typing** | SPEC §3.1: change `request_id: String` → `request_id: RequestId` (`enum RequestId { Num(i64), Str(String) }`, serialized untagged) in `BackendEvent::PermissionRequest` and `respond_permission`. `pending_permissions.vendor_request_id` stores canonical JSON (`5` vs `"5"`). |
| P0-6 | **Non-blocking demux + control-plane bypass** | SPEC §3.2 (new "Concurrency model" subsection): *"One reader task per child that never awaits downstream consumers; responses → `oneshot` map; agent→client requests → unbounded channel; deltas merged into per-turn `watch` state sampled by the renderer. Telegram update loop never awaits a turn: `/cancel`, `/status`, `/pause`, and `callback_query` run immediately; only prompts go into the per-chat queue."* Change `events_tx: mpsc::Sender<BackendEvent>` to a `TurnSink` abstraction (watch + unbounded control channel). |
| P0-7 | **Cancel semantics** | SPEC §3.2 Cancellation: replace with *"On `/cancel` (captured `turn_id`): mark the turn cancelling → answer all outstanding `session/request_permission` for the session with `outcome: cancelled` and edit their Telegram messages → send `session/cancel` → await `session/prompt` result with `stopReason: cancelled` up to 5s → `killpg(SIGTERM)` → 2s → `killpg(SIGKILL)` → mark the session `load_may_fail`. No-op if `turn_id` changed."* |
| P0-8 | **`session/load` replay suppression** | SPEC §3.2 bullet 3: append *"While `session/load` is pending, all `session/update` notifications for that session are discarded (history replay) and never forwarded to Telegram. `session/load` reuses the stored `cwd` and `mcpServers`. Load failure → visible `⚠️ fresh session` notice, never silent, and `active_chat` triggers are rejected (not run in a blank session) unless `allow_fresh = true`."* |
| P0-9 | **Per-backend session IDs** | SPEC §6: replace `sessions.backend_id`/`vendor_session_id` with `sessions.active_backend_id` plus a new table `vendor_sessions(profile_name, chat_id, backend_id, vendor_session_id, cwd, created_at, last_used_at, PRIMARY KEY(profile_name, chat_id, backend_id))`. |
| P0-10 | **Process-group supervision** | SPEC §3.2 Process lifecycle: add *"Spawn with `process_group(0)` and `kill_on_drop(true)`. All kills target `-pgid`. stderr is continuously drained into a 64 KiB ring buffer (also used for rate-limit detection). Respawn uses exponential backoff (1s→5min) and a circuit breaker: 3 consecutive load failures → clear `vendor_session_id` and notify."* Add `turn_timeout_secs` (profile + cron, default 1800). |
| P0-11 | **Kanban shadow safety** | PLAN Phase 4 deliverables + config `[kanban]`: add `mode = "off" \| "dry_run" \| "live"` (default `"off"`). Exit gate: *"Shadow runs ONLY in `dry_run` or against a `.backup` snapshot DB; never `live` while the legacy gateway is active."* SPEC §4.4: delete *"(or direct SQLite transactions matching the exact schema)"* and require `board.py claim/release/close --json` subcommands with `BEGIN IMMEDIATE` + `changes()` checks and `claim_lease_secs`. |
| P0-12 | **Fix `allow_always`** | SPEC §5.2.3: add *"`allow_always` options are hidden by default (`approval_allow_always = "hide" \| "downgrade_to_once" \| "show"`, default `hide`) because they create persistent agent-side grants that bypass the broker for all future, including unattended, runs."* Add a `permission_audit` table to §6. |
| P0-13 | **Phase 0 scope expansion** | PLAN Phase 0 tasks: add (a) list every `agy` tool that runs **without** `request_permission` under `--sandbox`, and what `--sandbox` restricts (reads outside cwd, network); (b) measure `session/load` replay size and latency on a 100-turn session; (c) measure RSS of a warm `agy acp` child; (d) find how model/effort are selected over ACP (`session/set_model`? args?); (e) check whether the crate's runtime needs `!Send`/`LocalSet`; (f) confirm the replay-before-response ordering. Raise the estimate to **1–1.5 days**. |

### P1 — Fix before Phase 1 exit gate

| # | Change | Exact edit |
|---|---|---|
| P1-1 | **Explicit child env, absolute paths** | config: replace `env_passthrough = ["PATH", …]` with `[backends.X.env] PATH = "/opt/homebrew/bin:/usr/bin:/bin"`, `LANG = "en_US.UTF-8"` (passthrough only for `HOME`/`USER`/`TMPDIR`). Change `command = "codex"` → absolute path. `check-config` fails on relative `command`. |
| P1-2 | **Callback CAS + startup sweep** | SPEC §5.2.3: *"Resolution = `UPDATE … WHERE token=? AND resolved_at IS NULL AND expires_at>?`; act only if `changes()==1`. `answerCallbackQuery` immediately. callback_data = `perm:<token>:<option_index>`; index validated against stored options. On startup all unresolved rows are voided and their messages edited."* Add `turn_id`, `bot_id` columns to `pending_permissions`. |
| P1-3 | **Chat-type restriction** | SPEC §5.1: *"Accept updates only where `chat.type == "private"` AND `from.id ∈ allowed` AND `chat.id ∈ allowed`."* |
| P1-4 | **Policy floor** | config: add `policy_locked = true` to `profiles.gmail`. SPEC §4.1 `/mode`: *"rejected for `policy_locked` profiles; never affects cron/trigger turns."* |
| P1-5 | **`auto_sandbox` fail-closed definition** | SPEC §5.2.2: replace the prose with *"Allow iff `toolCall.kind ∈ {read, search, think}` AND all `locations[].path` canonicalize under the workspace root. Everything else → reject (cron/Kanban) or escalate to Telegram (if `escalate_to_telegram = true`)."* |
| P1-6 | **Approval message content** | SPEC §5.2.3: *"Message body shows HTML-escaped `rawInput`/command in `<pre>` (truncated at 800 chars) as primary content; agent-supplied `title` secondary."* |
| P1-7 | **SQLite discipline** | SPEC header + §8: remove `sqlx`. SPEC §6: add `PRAGMA user_version` migrations, a single DB actor thread, a janitor (prune `trigger_audit` >24h, resolved `pending_permissions` >7d, delivered notifications >7d), and explicit `~` expansion in `config.rs`. |
| P1-8 | **No failover after tool activity** | SPEC §3.4(3): replace *"if no side effects occurred yet"* with *"only if the failed turn emitted zero `ToolActivity` and zero `PermissionRequest` events; otherwise report failure and do not retry."* Add `allow_failover = false` for triggers marked `side_effectful = true` (Link checkout). |
| P1-9 | **Mac service identity** | SPEC §9 TCC row: *"Mac: run under your macOS login user, LaunchAgent in `gui/<uid>`; binary installed to `~/.local/bin/tau` and signed with a stable local code-signing identity; FDA/Local Network grants made once against that path."* |
| P1-10 | **Update-offset semantics** | SPEC §4.1: *"`telegram_offsets` persisted before dispatch (at-most-once for prompts); `update_id` dedupe for callbacks."* |
| P1-11 | **Attachment hygiene** | SPEC §4.1 Attachments: sanitize filename (`[A-Za-z0-9._-]`, max 100 chars), 20 MiB cap, `.inbox` janitor (7d). |
| P1-12 | **`/workspace` canonicalization** | SPEC §4.1 + config: add `allowed_workspace_roots = [...]` per profile. Paths are `canonicalize()`d before the prefix check, and changing workspace forces `/new`. |

### P2 — Fix before Phase 3/4

| # | Change | Exact edit |
|---|---|---|
| P2-1 | **Build strategy** | SPEC §8 `reqwest` line: *"`reqwest` with `default-features=false, features=["rustls-tls-native-roots" or ring-provider]`; Pi binaries built natively on the Pi or via `cargo zigbuild --target aarch64-unknown-linux-gnu.2.36`; no jemalloc (16 KiB pages)."* SPEC §2.1: "single static binary" → "single binary, glibc ≥ 2.36". |
| P2-2 | **Realistic memory budget** | SPEC §2.1: add rows *"warm `agy acp` child RSS (measured in Phase 0)"* and *"total system budget on Pi 5"*. Add `max_warm_processes` (default 3) with LRU eviction to config `[hub]`. |
| P2-3 | **OS timers instead of `cron.rs`** | PLAN Phase 2: replace `src/cron.rs` with `deploy/*.timer`/`StartCalendarInterval` templates calling `acp-hub trigger --profile X --gate "<cmd>"`. Keep quiet hours and `NO_REPLY` in the hub. This removes DST double-fire and skip bugs. |
| P2-4 | **Cut scope** | SPEC §2 diagram: remove `DirectApiBackend`. PLAN Phase 4: remove A2A `:8443` (move to a separate future doc requiring tailnet identity auth). Config: comment out `codex_cli` until needed. Phase 1: single bot only. |
| P2-5 | **Rollback that actually works** | PLAN Phase 5: webhook senders read their target from `$TAU_LEGACY_CONFIG_DIR/trigger_url`. The rollback script: `systemctl --user stop tau` → `echo <hermes-url> > trigger_url` → `board.py release --worker 'tau:*'` → start Hermes → `hermes resume`. Check it in as `deploy/rollback-pi.sh` and test it during the Phase 4 shadow. |
| P2-6 | **ledger-sync contract test** | PLAN Phase 4 exit gate: add *"fixture DB → mock-backend dispatch → `ledger-sync.py --dry-run` produces expected Todoist ops."* |
| P2-7 | **Per-host configs** | config.example.toml: split into `config.mac.example.toml` / `config.pi.example.toml`. Today a Mac config contains Linux-only paths (the gmail profile), which `check-config` should reject when the path doesn't exist on the host. |
| P2-8 | **Logging redaction** | SPEC §8 `tracing`: *"Prompt/tool payloads redacted at all levels; optional `wire_trace_path` (0600, rotated, off by default)."* |
| P2-9 | **Power/missed-run policy** | SPEC §4.3 (or the timer templates): document lid-closed behavior on the Mac and add `catch_up = "once" \| "skip"`. |
| P2-10 | **Make "Stop after Phase 3" the default** | PLAN Phase 3 exit gate: *"Default decision is STOP. Phase 4 requires a written justification listing concrete Hermes pain points not solved by compliant subagent delegation."* Re-estimate Phases 1 and 4 at 2×
