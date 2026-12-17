# `tau` Formal Technical Specification (v2.0)

- **Status:** Draft v2.0 — incorporates Claude Opus 5.5 adversarial review ([CLAUDE_REVIEW.md](./CLAUDE_REVIEW.md)) and live Phase 0 wire-trace verification ([docs/acp-wire-traces.md](./docs/acp-wire-traces.md))
- **Target Platforms:** macOS `arm64` (MacBook Pro studio hub) and Linux `aarch64` (Raspberry Pi 5 personal hub, glibc >= 2.36)
- **Language & Runtime:** Rust (`rustc 1.89+`, `tokio`, `rusqlite` `bundled`, `axum`, `reqwest` `rustls-tls` + `ring`, custom ~350 LOC ACP JSON-RPC 2.0 client)
- **Primary Goals:** 100% ToS-compliant control plane for official subscription/vendor agent CLIs (`agy acp`, `claude -p`, `codex exec`, future ACP harnesses), interactive Telegram UX with inline approvals, safe multi-backend failover, and optional drop-in parity with existing Hermes / OpenClaw autonomous ops stacks.

---

## 1. Motivation & Hard Compliance Invariants

### 1.1 Problem Statement
A typical self-hosted multi-hub autonomous agent setup spans two classes of machines:
- **macOS (desktop / studio hub):** personal direct assistant (`@my_agent_bot`), specialized advisor (`advisor`), project builder (`builder`).
- **Raspberry Pi 5 / Linux (always-on hub):** chief-of-staff (`chief`), operations assistant (`ops`: task ledger, checkout approvals, calendar, household), Gmail/SMS untrusted ingress, headless Worker, standalone voice daemon, LAN search/pre-filtering.

Previous Hermes provider plugins (`antigravity-subscription-directsdk` and `antigravity-agy`) violate **Section 6 of the Google Antigravity Additional Terms (revised Dec 1, 2026)** by extracting OAuth tokens (6(a)) or repurposing `agy` as a raw inference backend for an external tool loop (6(b)).

Section 6 explicitly permits running the unmodified Antigravity harness through supported interfaces: wrapping it with a third-party UI via ACP, calling it as a tool/subagent from another harness, headless CLI mode, and official customization mechanisms (`GEMINI.md`, skills, rules, hooks, MCP).

### 1.2 Non-Negotiable Compliance Invariants
1. **No credential extraction or proxying:** `tau` never reads, copies, forwards, or mints vendor OAuth tokens and **never** calls ACP `authenticate`. On auth-required errors it notifies Telegram (`Run 'agy login' on <host>`).
2. **No external agent loop or tool execution:** `tau` never serializes tool schemas into prompts, never acts on parsed model output, and **always advertises `clientCapabilities = { fs: { readTextFile: false, writeTextFile: false }, terminal: false }`**. Any unexpected agent→client `fs/*` or `terminal/*` request is rejected with JSON-RPC `-32601 Method not found`.
3. **Official binary owns the loop:** Each subprocess (`agy acp`, `claude -p`) owns its own system prompt, tools, workspace customization files (`AGENTS.md` / `GEMINI.md` / `CLAUDE.md`, skills, MCP), and native session state (`session/resume` / `--resume`). Hub-authored trigger/Kanban prompts contain user-voice task data only—no persona directives or tool schemas (enforced by unit test).
4. **Vendor-specific origin boundaries:** External non-ACP subscription fallbacks (`claude_pro`) carry `allowed_origins = ["telegram"]` and a `daily_turn_budget` so unattended crons/Kanban never cross consumer automation gray zones. Third-party Agent-SDK adapters (`claude-code-acp`, `codex-acp`) are explicitly excluded from consumer subscription use.
5. **Single-user personal entitlement & workspace hygiene:** Strictly single-user (`allowed_telegram_user_ids`), single account per vendor, and config validation **refuses any workspace inside vendor credential/config dirs** (`~/.gemini`, `~/.claude`, `~/.codex`, `~/.config/tau`, `~/.ssh`).

### 1.3 Explicit Non-Goals (Preserve Existing Standalone Tools)
`tau` does **not** rewrite working standalone CLIs and daemons:
- 1Password (`op`), Stripe Link (`link-cli` + `link-spend.py` + `link-watch.py`), Todoist (`ledger-sync.py`, `todoist_text.py`, `ledger-load.py`, `card-answer.py`)
- Standalone Node 24 voice daemon, `gmail-watch` (mail poller + local small-model pre-filter), `call-reporter.py`
- Git-tracked Markdown memory (`MEMORY.md`, `STATE.md`, `memory/YYYY-MM-DD.md`), `system/memory.py`, local semantic search & FTS5 archive (`archive-search`)
- Dedicated browser profiles (`agent-chromium`, `agent-chrome`, fetch helpers), TV briefings, Screen Time helpers
- Built-in cron daemon (replaced by native OS `launchd` / `systemd` timers calling `tau trigger`, eliminating DST double-fire/skip bugs)
- Cross-hub A2A `:8443` server (deferred to a separate future spec with tailnet identity auth)

---

## 2. System Architecture

```text
                ┌──────────────────────────────────────────────────────┐
                │                    Ingress Layer                     │
                ├─────────────────────────┬────────────────────────────┤
                │ Telegram Bots           │ Localhost HTTP (127.0.0.1) │
                │ (private-chat allowlist │ /trigger (scoped tokens)   │
                │  + inline Allow/Deny)   │ /health  (auth-gated)      │
                └────────────┬────────────┴─────────────┬──────────────┘
                             │   (OS timers call /trigger)
                ┌────────────▼──────────────────────────▼──────────────┐
                │                 tau Core (Rust/Tokio)                │
                │  • Profile Registry & Config Validator               │
                │  • Single-Writer SQLite DB Actor (`rusqlite`)        │
                │  • Per-(Profile, Chat) Queue + Control-Plane Bypass  │
                │  • Non-Blocking Demux (`watch` stream + perm chan)   │
                │  • Approval Broker (epoch-keyed CAS + audit log)     │
                │  • Quota Cooldown & Zero-Side-Effect Failover Router │
                │  • Quiet-Hours Deferred Delivery & NO_REPLY Filter   │
                │  • Phase 4 Kanban Dispatcher (strictly via board.py) │
                └──────────────────────────┬───────────────────────────┘
                                           │  AgentBackend trait
                      ┌────────────────────┴────────────────────┐
                      ▼                                         ▼
                 AcpBackend                             HeadlessCliBackend
          (`agy acp --stdio --sandbox`            (`agy -p stream-json`,
           with native Gemini + 3P Claude          `claude -p stream-json`
           via `session/set_config_option`)        [telegram-only fallback])
```

### 2.1 Resource & Latency Targets (Verified Against Phase 0)
| Metric | Target / Verified Value | Notes |
|---|---|---|
| `tau` control-plane RSS | **<= 25 MiB** | Single binary, glibc >= 2.36 (no musl, no `jemalloc` — Pi 5 uses 16 KiB pages). |
| Warm `agy acp` child RSS | **~191–235 MiB** (measured Phase 0) | Capped via `hub.max_warm_processes = 3` (LRU eviction) for 8 GiB Pi 5 headroom (~700 MiB total). |
| `agy acp` `initialize` / `session/resume` | **76 ms / 741 ms** (measured Phase 0) | Zero history-replay notifications on `session/resume`. |
| Warm per-turn control overhead | **< 50 ms** | Persistent subprocess across turns within `process_idle_ttl_secs`. |
| Rollback time to Hermes / Python bridge | **< 2 minutes** | Automated script (`deploy/rollback-*.sh`) flipping `$TAU_LEGACY_CONFIG_DIR/trigger_url` and releasing claims. |

---

## 3. Pluggable Backend Contract (`AgentBackend`)

### 3.1 Core Types & Non-Blocking Concurrency Model
Per Claude Review P0-5 and P0-6, streaming text is **state** (`tokio::sync::watch`), never a bounded event queue that can backpressure the ACP stdout reader and deadlock `session/request_permission`.

```rust
/// Preserves exact JSON-RPC request ID type (Phase 0 verified `agy acp` sends string `"1"`!).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Num(i64),
    Str(String),
}

#[derive(Debug, Clone)]
pub struct SessionHandle {
    pub backend_id: String,
    pub process_epoch: u64,
    pub vendor_session_id: String,
    pub workspace: PathBuf,
}

#[derive(Debug, Clone, Default)]
pub struct TurnView {
    pub text: String,
    pub active_tool: Option<String>,
    pub updated_at: Option<Instant>,
}

#[derive(Debug, Clone)]
pub enum ControlEvent {
    PermissionRequest {
        process_epoch: u64,
        request_id: RequestId,
        tool_name: String,
        tool_kind: String,
        title: String,
        raw_input: serde_json::Value,
        locations: Vec<PathBuf>,
        options: Vec<PermissionOption>,
    },
    ToolActivitySeen, // Latch: once seen, automatic cross-backend failover is forbidden
    TurnComplete {
        final_text: String,
        stop_reason: StopReason,
        usage: Option<UsageStats>,
    },
    RateLimited { retry_after_secs: Option<u64>, message: String },
    FatalError { message: String },
}

pub struct TurnSink {
    pub view_tx: watch::Sender<TurnView>,               // Never blocks reader
    pub control_tx: mpsc::UnboundedSender<ControlEvent>, // Rare control events, never drops/blocks
}
```

### 3.2 `AcpBackend` (Custom ~350 LOC JSON-RPC 2.0 Client)
Verified against `Antigravity ACP Server v1.5.32` ([docs/acp-wire-traces.md](./docs/acp-wire-traces.md)):
- **Process topology:** One `agy acp` process per `(profile_name, backend_id)` (so profile env and `--sandbox` never mix), managed under a global `max_warm_processes` LRU pool. Each spawn increments a monotonic `process_epoch`.
- **Process-group supervision:** Spawned with `CommandExt::process_group(0)` and `kill_on_drop(true)` (plus `PR_SET_PDEATHSIG` on Linux). All kills target `-pgid` (`SIGTERM` → 2s → `SIGKILL`) so grandchild MCP servers / shell commands never orphan.
- **Continuous stderr drain:** Dedicated task reads child `stderr` continuously into a 64 KiB redacted ring buffer (preventing 64 KiB pipe deadlock and capturing rate-limit / crash diagnostics).
- **Framing:** NDJSON with `LinesCodec::new_with_max_length(16 * 1024 * 1024)`. Overflow terminates and respawns cleanly.
- **Bidirectional JSON-RPC demux:**
  - Single reader task per child **never awaits downstream UI/Telegram consumers**.
  - Outbound client→agent IDs come from an atomic `i64` counter, routed via `HashMap<i64, oneshot::Sender<JsonRpcResponse>>`.
  - Inbound agent→client requests keep opaque `RequestId` (`Num` or `Str`) and echo it verbatim. Unknown inbound requests immediately receive `-32601 Method not found` (preventing agent hangs). Unknown `session/update` variants deserialize via `#[serde(other)]` and are safely ignored.
- **Session lifecycle:**
  1. `initialize` with `clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false }`.
  2. If a saved `vendor_session_id` exists in `vendor_sessions`, call **`session/resume`** (verified 0 replay notifications!) with the stored `cwd` and `mcpServers: []`. Fall back to `session/load` only if `sessionCapabilities.resume` is absent (putting the session in `Loading` state and discarding all `session/update` notifications until `session/load` returns).
  3. **Re-apply config options after every `session/new` AND `session/resume`:** call `session/set_config_option` for `model`, `thought_level`, and `mode` (Phase 0 proved resumed sessions reset config options to server defaults).
  4. **Load failure & circuit breaker:** Exponential respawn backoff (1s → 5m). After 3 consecutive resume/load failures, drop `vendor_session_id` and post a visible `⚠️ Previous session could not be restored; started fresh` notice. `active_chat` triggers fail cleanly instead of running in a blank session unless `allow_fresh = true`.
- **Cancellation (`/cancel` or `turn_timeout_secs`):**
  1. Capture monotonic `turn_id` (no-op if `turn_id` already advanced).
  2. Mark turn cancelling → answer all outstanding `session/request_permission` for `(process_epoch, session)` with `outcome: { outcome: "cancelled" }` and edit their Telegram messages → send `session/cancel` notification → await `session/prompt` result (`stopReason: "cancelled"`) up to 5s → `killpg(SIGTERM)` → 2s → `killpg(SIGKILL)` → mark session `load_may_fail`.

### 3.3 `HeadlessCliBackend` & Safe Quota Failover
- Supports `agy -p --output-format stream-json --resume <id>` and `claude -p --output-format stream-json --verbose --permission-mode acceptEdits` (always `stdin = Stdio::null()`).
- **Preferred failover order (zero security downgrade!):** On Google AI Ultra, `agy_neon_high` fails over first to **`agy_claude_sonnet` inside `agy acp`** (separate 3P quota bucket, keeping full interactive Telegram `Allow / Deny` approvals!). External `claude_pro` is only a secondary fallback for `allowed_origins = ["telegram"]`.
- **Zero-side-effect retry rule:** Automatic failover retries a failed turn **only if zero `ToolActivitySeen` and zero `PermissionRequest` events were emitted**. If any tool already ran, `tau` stops, reports the error, and lets the operator decide.
- **No cross-vendor transcript replay:** Each backend keeps its own row in `vendor_sessions`; failover opens a fresh session in the same workspace where canonical state lives in `AGENTS.md`, `STATE.md`, and `MEMORY.md`.
- **Side-effectful triggers:** Requests from tokens with `side_effectful = true` (e.g. Stripe Link checkout) set `allow_failover = false`.

---

## 4. Channels, Triggers & Operations

### 4.1 Telegram Transport
- **Control-plane bypass:** The `getUpdates` loop **never awaits a prompt turn**. Control commands (`/cancel`, `/status`, `/pause`, `/resume_hub`, `callback_query`) execute immediately; user prompts enqueue into the per-(profile, chat) serialized queue.
- **Offset semantics:** `telegram_offsets` is persisted *before* async prompt dispatch (at-most-once for side-effectful prompts); `update_id` dedupe protects callback queries.
- **Strict private-chat allowlist:** Drop any update unless `chat.type == "private"` AND `from.id ∈ allowed_telegram_user_ids` AND `chat.id ∈ allowed_telegram_user_ids`.
- **Rate-limited rendering:** Per-bot rate limiter (~1 msg/s per chat, ~30/s global), `>= 1800ms` edit throttle, skipping identical previews, handling `message is not modified` and `retry_after`. Plain text is chunked at 4,000 chars *before* Markdown→HTML conversion (escaping all agent HTML before wrapping safe tags), with automatic plain-text fallback on HTTP 400.
- **Attachments:** Sanitize filenames (`[A-Za-z0-9._-]`, max 100 chars, no `..`), cap at 20 MiB, store in `<workspace>/.inbox/`, prune after 7 days.
- **Slash commands:** `/new`, `/resume <id>` (validated against `vendor_sessions` for same profile/backend unless `--force`), `/status`, `/backend [id|auto]`, `/model [name|default]`, `/effort [low|medium|high|xhigh]`, `/mode [interactive|auto|deny]` (rejected if `policy_locked = true`; never weakens cron/trigger policy), `/workspace [path|default]` (canonicalized against `allowed_workspace_roots`, forces `/new`), `/cancel`, `/pause`, `/resume_hub`, `/help`.

### 4.2 Localhost HTTP API (`/trigger`, `/health`)
- Bound strictly to `127.0.0.1:7780`, no CORS headers, `Host` header validated against `allowed_hosts` (blocks DNS rebinding from agent-driven browsers), 64 KiB body cap, constant-time Bearer token comparison.
- **Scoped per-source tokens (`[[http.tokens]]`):** Each token declares allowed `profiles`, `targets` (`active_chat` | `isolated`), `allow_quiet_hours_override`, and `side_effectful`. Request body values outside token scope return `403 Forbidden`.
- `GET /health` returns `{"ok":true}` unauthenticated; detailed status (profiles, cooldowns, warm processes, pause state) requires a valid token.
- Quiet hours (`23:00–05:00` `America/Chicago`) defer non-urgent outputs into `deferred_notifications` (flushed at `05:00`); bare `NO_REPLY` is silently swallowed.
- **OS timers replace `cron.rs`:** `launchd` `StartCalendarInterval` (Mac) and `systemd` `.timer` units (Pi) run `[gate_command] && tau trigger --profile X ...`, leveraging the OS for DST transitions and missed-run catch-up.

### 4.3 Phase 4 Kanban Dispatcher (Pi 5 Optional — Strictly via `board.py`)
- **Single writer seam:** `tau` **never** opens `kanban.db` or `kanban_meta.sqlite` directly for writes—all state changes go through `board.py` subcommands (`claim --worker tau:<pid> --json`, `release`, `close`) using `BEGIN IMMEDIATE` + `changes()` checks.
- **Modes:** `kanban.mode = "off" | "dry_run" | "live"` (default `"off"`). Shadow testing runs ONLY in `dry_run` or against a `.backup` snapshot—never `live` alongside a legacy gateway service.
- **Crash recovery:** `claim_lease_secs` reaper returns abandoned claims to `ready` (or `needs-approval` if tool activity occurred).
- **Untrusted-origin firewall (P0-2):** Cards with `origin` starting `untrusted:` (set by the filing script, never by model output) are **never auto-claimed**; they route straight to `needs-approval` and wrap untrusted text in `<untrusted_input>…</untrusted_input>` fences.
- **Compliance on proof:** The agent closes cards itself via `board.py close --proof …`; `tau` only checks DB status afterwards and alerts if proof is missing.

---

## 5. Security, Isolation & Approval Broker

### 5.1 Honest Isolation Boundaries
- **`env_clear()` prevents accidental secret inheritance only; it is NOT a security boundary.** Any child process running as the same Unix user can read any file under `$HOME` (empirically confirmed in Phase 0: `read_file` on `/Users/alice/.ssh/config` succeeded with 0 permission prompts under `agy acp --sandbox`).
- **Explicit child env:** Instead of passing through launchd's minimal `PATH`, each backend declares an explicit `[backends.<id>.env]` (`PATH`, `LANG`) plus minimal `env_passthrough` (`HOME`, `USER`, `TMPDIR`). `tau check-config` rejects relative `command` paths.
- **Mac (Phases 1–3, trusted personal bots only):** Runs under your macOS login user (`LaunchAgent` `gui/<uid>`), installed to `~/.local/bin/tau` and signed with a stable local code-signing cert (`codesign -s "tau-local"`) so `cargo build` never invalidates macOS TCC/Local Network grants. No untrusted external ingress runs on the Mac.
- **Pi 5 / Linux (Phase 4–5, untrusted `gmail`/SMS):** Untrusted ingress profiles **must** run under a dedicated Unix user (`run_as_user = "acp-untrusted"`) with its own `$HOME`, its own `agy` login, zero read access to the hub user's `$HOME` (`/home/tau`), and `systemd` hardening (`ProtectHome=tmpfs`, `BindPaths=/srv/tau-untrusted/gmail`, `NoNewPrivileges=yes`).

### 5.2 Approval Broker & Telegram Callbacks
- **`deny_all`:** Replies with the `reject_once` option (or `cancelled` if none), used as defense-in-depth for `policy_locked` untrusted profiles.
- **`auto_sandbox` (fail-closed):** Auto-selects `allow_once` **only** when `toolCall.kind ∈ {read, search, think}` AND every `locations[].path` canonicalizes inside the profile's workspace root; everything else rejects (unattended) or escalates to Telegram. Selection matches option `kind` (`allow_once`/`reject_once`), never string heuristics on `optionId`.
- **`telegram_interactive`:**
  - `approval_allow_always` defaults to `"hide"` (prevents accidental permanent grants).
  - Telegram prompt displays HTML-escaped **raw command / `rawInput` inside `<pre>`** (truncated at 800 chars) as primary content, with `title` secondary.
  - Callback data uses compact `perm:<token>:<option_idx>` (<= 64 bytes), validated against stored `options_json`, `(bot_id, chat_id, turn_id, process_epoch)`.
  - Calls `answerCallbackQuery` immediately, then executes atomic SQLite CAS (`UPDATE pending_permissions SET resolved_at=?, decision=? WHERE token=? AND resolved_at IS NULL AND expires_at > ?`; act only if `changes() == 1`).
  - On `tau` startup, voids all unresolved `pending_permissions` rows and edits their Telegram messages to `⚠️ tau restarted — request void`.
  - Records every decision in `permission_audit`.

---

## 6. SQLite Persistence Schema (`tau.sqlite`)

Managed by a **single dedicated DB actor thread** (`rusqlite` `bundled`, `PRAGMA journal_mode=WAL`, `busy_timeout=5000`, `PRAGMA user_version` ordered migrations, periodic janitor pruning old rows, explicit `~` expansion in `config.rs`):

```sql
CREATE TABLE telegram_offsets (
    profile_name TEXT PRIMARY KEY,
    next_update_id INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE sessions (
    profile_name TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    active_backend_id TEXT NOT NULL,
    workspace TEXT,
    model_override TEXT,
    effort_override TEXT,
    approval_policy_override TEXT,
    last_activity_at INTEGER NOT NULL,
    PRIMARY KEY (profile_name, chat_id)
);

-- Separate per-backend session IDs so failover never overwrites the primary agy thread
CREATE TABLE vendor_sessions (
    profile_name TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    backend_id TEXT NOT NULL,
    vendor_session_id TEXT NOT NULL,
    cwd TEXT NOT NULL,
    load_may_fail INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_used_at INTEGER NOT NULL,
    PRIMARY KEY (profile_name, chat_id, backend_id)
);

CREATE TABLE pending_permissions (
    token TEXT PRIMARY KEY,
    bot_id TEXT NOT NULL,
    profile_name TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    turn_id INTEGER NOT NULL,
    process_epoch INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    vendor_request_id TEXT NOT NULL, -- canonical JSON (e.g. "\"1\"" vs "1")
    options_json TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    resolved_at INTEGER,
    decision TEXT
);

CREATE TABLE permission_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token TEXT NOT NULL,
    profile_name TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    tool_kind TEXT NOT NULL,
    raw_input_hash TEXT NOT NULL,
    decision TEXT NOT NULL,
    decided_by TEXT NOT NULL,
    decided_at INTEGER NOT NULL
);

CREATE TABLE backend_cooldowns (
    backend_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    cooldown_until INTEGER NOT NULL
);

CREATE TABLE trigger_audit (
    idempotency_key TEXT PRIMARY KEY,
    profile_name TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE deferred_notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_name TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    deliver_after INTEGER NOT NULL,
    delivered_at INTEGER
);

CREATE TABLE hub_kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
```

---

## 7. Crate Layout & Build Strategy

```text
tau/
├── Cargo.toml
├── SPEC.md
├── PLAN.md
├── CLAUDE_REVIEW.md
├── config.mac.example.toml
├── config.pi.example.toml
├── docs/
│   └── acp-wire-traces.md
├── src/
│   ├── main.rs            # CLI: run, check-config, trigger, pause, resume, health
│   ├── config.rs          # TOML + ~ expansion + path/security validation
│   ├── db.rs              # Single-thread rusqlite actor + migrations + janitor
│   ├── backend/
│   │   ├── mod.rs         # AgentBackend trait, TurnSink, cooldown failover
│   │   ├── acp.rs         # Custom JSON-RPC 2.0 ACP client (session/resume, perms, killpg)
│   │   └── headless.rs    # Stream-JSON fallback (agy -p, claude -p)
│   ├── approval.rs        # ApprovalBroker + Telegram inline keyboard + audit
│   ├── session.rs         # SessionManager + control-plane bypass + LRU process pool
│   ├── telegram.rs        # Telegram long-poller, rate limiter, HTML/chunking, attachments
│   ├── http.rs            # Axum localhost /trigger (scoped tokens) + /health
│   └── kanban.rs          # Phase 4 optional board.py dispatcher
├── deploy/
│   ├── com.tau.agent.plist.template
│   ├── com.tau.timer.example.plist
│   ├── com.tau.daily-brief.plist.example
│   ├── tau.service.template
│   └── rollback-pi.sh
└── tests/
    ├── mock_acp_agent.rs
    └── integration_tests.rs
```

- **Logging:** Redact prompt/tool payloads at all default log levels; optional `wire_trace_path` (`chmod 600`, rotated, off by default).
- **Pi 5 builds:** Build natively on `pi5.local` (or `cargo zigbuild --target aarch64-unknown-linux-gnu.2.36` with `reqwest` `ring` provider so CMake isn't needed); stay on the system allocator (no `jemalloc` due to Pi 5 16 KiB pages). GitHub Release Linux binaries are built with `cargo zigbuild --target <triple>.2.31`, and CI fails if any of them needs a `GLIBC_*` symbol newer than 2.31.

---

## 8. Future Horizon — Phase X Architectural Seam (GenUI & Skydive-Style Multi-Device Control)

Phases 1–5 treat Telegram and localhost `/trigger` as the primary surfaces, but `tau` is deliberately structured so **Phase X** (a shape-shifting Generative UI cockpit with real-time Skydive-style desktop/device control and unified named-agent addressing) plugs in without rewriting the core:

- **Surface abstraction:** `telegram.rs` consumes only the normalized `TurnView` (`watch`), `ControlEvent`, and `ApprovalBroker` interfaces. A Phase X WebSocket/WebRTC GenUI surface (`surface/genui.rs`) subscribes to the exact same internal stream and renders rich ephemeral UI components (sliders, approval/Link purchase cards, diffs, live screen overlays) alongside or instead of Telegram.
- **Multi-node mesh ready:** Each `tau` instance identifies itself by `hub.name` (`mac-hub`, `pi5-hub`) with scoped Tailscale-authenticated endpoints, allowing a single Phase X client to address `@chief`, `@advisor`, `@builder`, or `@ops` across devices and bridge into live desktop capture/accessibility (ScreenCaptureKit / CDP) and voice-steered interruption.
- **No premature complexity:** Zero GenUI, WebRTC, or screen-capture dependencies are pulled into Phases 1–3.

