# `tau` Phased Implementation & Migration Plan (v2.0)

Updated after Claude Opus 5.5 review ([CLAUDE_REVIEW.md](./CLAUDE_REVIEW.md)) and live Phase 0 verification ([docs/acp-wire-traces.md](./docs/acp-wire-traces.md)). Timelines reflect realistic engineering estimates, with **Stop after Phase 3** as the default checkpoint so `tau` delivers full Mac value before any Pi 5 migration is justified.

---

## Phase 0 — Live `agy acp` Protocol Spike — **COMPLETED (2026-12-16)**
**Result:** All checks passed against `Antigravity ACP Server v1.5.32` ([docs/acp-wire-traces.md](./docs/acp-wire-traces.md)):
- Verified `initialize` (76 ms), `session/new` (826 ms), `session/resume` (741 ms, **0 replay notifications**, full context preserved), and `session/load` (9 replay notifications before response).
- Verified `session/set_config_option` for `model`, `thought_level`, and `mode` (and confirmed they must be re-applied after `session/resume`).
- Verified `session/request_permission` sends **string IDs (`"1"`)** and exposes verbatim `rawInput.CommandLine` + `allow_once`/`reject_once`.
- Verified `claude-opus-5-5` and `claude-sonnet-5-5` are natively available inside `agy acp` on Google AI Ultra (allowing zero-downgrade in-ACP failover!).
- Verified `read_file` outside `cwd` (`/Users/alice/.ssh/config`) runs **without** asking permission under `--sandbox`, proving separate OS user isolation (`acp-untrusted`) is mandatory for Pi 5 untrusted `gmail`/SMS.
- Measured warm `agy acp` RSS: **191–233 MiB** (`max_warm_processes = 3` locked).
- Decision locked: **custom ~350 LOC Rust JSON-RPC 2.0 ACP client** (replaying Phase 0 wire traces in CI).

---

## Phase 1 — Core Rust Crate, Custom ACP Client & Single-Bot Telegram Approvals — **COMPLETED (2026-12-16)**
**Goal:** Replace legacy Python `agy-telegram` on `@my_agent_bot` with a rock-solid Rust binary featuring persistent `agy acp` sessions, instant `/cancel`, and inline mobile `Allow / Deny` buttons showing verbatim commands.

### Deliverables
- Cargo project (`src/main.rs`, `config.rs`, `db.rs`, `session.rs`, `approval.rs`, `telegram.rs`, `backend/mod.rs`, `backend/acp.rs`).
- Config validator (`tau check-config`): explicit `~` expansion, rejects relative `command` paths, rejects workspaces inside `~/.gemini`, `~/.claude`, `~/.codex`, `~/.config/tau`, `~/.ssh`.
- Single-thread `rusqlite` (`bundled`) DB actor with `PRAGMA user_version` migrations, `vendor_sessions`, `pending_permissions`, `permission_audit`, and periodic janitor.
- Custom JSON-RPC 2.0 ACP client:
  - `clientCapabilities = { fs: { readTextFile: false, writeTextFile: false }, terminal: false }`
  - Opaque `RequestId` (`Num | Str`), `-32601` on unknown inbound requests, `#[serde(other)]` on updates
  - `session/resume` preferred (plus `Loading` suppression if `session/load` fallback is used), re-applying `session/set_config_option` (`model`, `thought_level`, `mode`)
  - Non-blocking demux (`watch::Sender<TurnView>` + unbounded `ControlEvent` channel)
  - `process_group(0)` + `killpg` supervision, continuous `stderr` ring buffer, respawn backoff + circuit breaker, `max_warm_processes` LRU pool, `turn_timeout_secs`
  - Strict ACP cancel sequence (answer outstanding permissions as `cancelled` → `session/cancel` → 5s → `killpg`)
- Single-bot Telegram client:
  - Private-chat-only allowlist (`chat.type == "private"` + `from.id` + `chat.id`)
  - Control-plane bypass (`/cancel`, `/status`, `/pause`, `callback_query` never queue behind an active turn)
  - Inline `Allow / Deny` keyboard (`perm:<token>:<idx>`, atomic SQLite CAS, startup void sweep, verbatim `<pre>` command preview, `allow_always` hidden by default)
  - Per-bot rate limiter, chunk-before-HTML escaping, sanitized attachments (20 MiB cap, 7d janitor)
  - Commands: `/new`, `/resume`, `/status`, `/model`, `/effort`, `/mode`, `/workspace`, `/cancel`, `/pause`, `/resume_hub`, `/help`
- `tests/mock_acp_agent.rs` + integration suite replaying Phase 0 wire traces (streaming, string IDs, allow/deny/timeout/restart void, `/cancel` races, unauthorized chat rejection, crash respawn).

### Exit Gate
- `cargo test` passes 100% including Phase 0 wire-trace deserialization tests and mock ACP concurrency tests.
- Live smoke test on `@my_agent_bot`: multi-turn thread, process restart + `session/resume`, mobile `Allow` and `Deny` button taps, `/cancel` mid-turn, `/model` switch (`gemini-4-neon` ↔ `claude-sonnet-5-5`).
- `tau` control-plane idle RSS `< 25 MiB`.

---

## Phase 2 — Multi-Bot, Failover Backends & Localhost `/trigger` — **COMPLETED (2026-12-16)**
**Goal:** Add multi-bot support, safe failover (`agy_neon_high` → `agy_claude_sonnet` in-ACP → `claude_pro` Telegram-only), localhost `/trigger` with scoped tokens, quiet hours / `NO_REPLY`, and OS timer templates (no `cron.rs`).

### Deliverables
- Multi-bot runner in `telegram.rs` (enforcing unique bot tokens across profiles).
- `src/backend/headless.rs`: `claude -p --output-format stream-json` (`allowed_origins = ["telegram"]`, `daily_turn_budget`, explicit `--permission-mode`).
- Quota cooldown & zero-side-effect failover router (never retries after `ToolActivitySeen` or `PermissionRequest`; respects `allow_failover = false` on `side_effectful` triggers).
- `src/http.rs`: `axum` localhost `127.0.0.1:7780` with scoped `[[http.tokens]]`, `Host` validation, constant-time compare, 64 KiB body cap, `idempotency_key` dedupe, quiet-hours deferred delivery queue, and `NO_REPLY` suppression.
- `tau trigger --profile X --gate "<cmd>"` CLI subcommand + `launchd` `StartCalendarInterval` / `systemd .timer` templates (delegating DST & missed-run `catch_up` to the OS).

### Exit Gate
- Simulated `agy` Gemini rate limit fails over cleanly to `agy_claude_sonnet` (keeping interactive approvals) and notifies Telegram once.
- `POST /trigger` with out-of-scope profile/target returns `403`; duplicate `idempotency_key` deduplicates cleanly; bare `NO_REPLY` never hits Telegram.
- Failing `--gate` command invokes zero LLM turns.

---

## Phase 3 — macOS Pilot: Primary Bot & Compliant Advisor Cutover — **LIVE / BURN-IN (2026-12-16)**
**Goal:** Cut the primary Telegram bot and advisor profile over to `tau` on macOS and delete non-compliant proxy plugins.

### Tasks
1. ✅ Build release binary (`cargo build --release`), install to `~/.local/bin/tau`, and provide stable local signing helper (`deploy/sign-mac.sh`).
2. ✅ Created parameterized `deploy/cutover-mac.sh` & `deploy/rollback-mac.sh` and cut the primary bot live onto LaunchAgent `com.<user>.tau` (idle RSS `~10.5 MiB`, `/health` verified).
3. ✅ Moved primary workspace to `~/tau-workspaces/antigravity`.
4. ✅ Created advisor starter workspace (`~/tau-workspaces/advisor/{AGENTS,GEMINI,CLAUDE}.md`) and `deploy/com.tau.daily-brief.plist.example`.
5. ⏳ Run a **7-day burn-in** on macOS.

### Exit Gate (Default Decision = STOP Here)
- **Default outcome:** Stop after Phase 3! Keep `tau` on macOS for primary assistant + advisor profiles, and keep Linux/Pi 5 Hermes running with compliant subagent calls until migration is needed.
- **Proceeding to Phase 4 requires an explicit written justification** listing concrete Pi 5 Hermes pain points not solved by compliant subagent delegation.

---

## Phase 4 — Pi 5 / Linux Parity: Native Build, Isolated `acp-untrusted` & `board.py` Kanban — **CODE & TESTS COMPLETE (Host Provisioning Staged)**
**Goal:** Full operational parity with a Pi 5 / Linux agent hub (`chief`, `ops`, `gmail`, `worker`) while preserving all standalone tools untouched.

### Deliverables
- ✅ `src/kanban.rs`: strictly calls `board.py` (`wake-due`, `reap-expired`, `list-ready`, `claim`, `quarantine`, `show`, `release`), supports `kanban.mode = "off" | "dry_run" | "live"`, enforces `origin=untrusted:*` → `needs-approval` firewall + `<untrusted_input>` fencing + Section 6(b) prompt lint.
- ✅ `src/backend/acp.rs` + `src/session.rs`: `run_as_user` OS-user isolation (`sudo -n -u <user> --`), Linux `PR_SET_PDEATHSIG(SIGTERM)` orphan guard, and headless (no-Telegram) profile support for `profiles.gmail` / Kanban workers.
- ✅ Automated torture, chaos, failover, and Kanban contract suite (`tests/phase4_and_torture_tests.rs`, **17/17 passing**).
- ✅ Pi 5 provisioning & unit templates: `deploy/tau.service.template`, `deploy/setup-pi5.sh` (`--dry-run` verified), `deploy/rollback-pi.sh`.
- ⏳ Live host execution on Raspberry Pi 5 (`aarch64` Debian; install `rustup`, `agy`, and run `deploy/setup-pi5.sh --execute`).

---

## Phase 5 — Pi 5 Live Cutover & Tested Rollback — **SCRIPTS READY (`--dry-run` Verified)**
1. ✅ Created `deploy/cutover-pi.sh` (defaults to `--dry-run`; `--execute` runs `tau check-config`, pauses Hermes & drains workers, stops legacy gateway service while keeping `~/.hermes/` intact 14 days, flips `$TAU_LEGACY_CONFIG_DIR/trigger_url` to `http://127.0.0.1:7780/trigger`, verifies `kanban.mode = "live"`, starts `tau.service`, and checks `/health` + RSS).
2. ✅ Created `deploy/rollback-pi.sh` (`<2 min` atomic rollback: stops `tau.service` → restores `trigger_url.hermes.bak` → runs `board.py release --worker 'tau:*'` → restarts legacy gateway service → runs `hermes resume`).
3. ⏳ Live execution on Raspberry Pi 5 + live smoke checklist when cutting over.

---

## Phase X — Shape-Shifting GenUI & Multi-Device Cockpit (North-Star Horizon)
**Vision (riffing off Skydive + GenUI):** Elevate `tau` from a chat-transport control plane into a single high-abstraction, multimodal command surface across all of your devices—where you can seamlessly talk to named agents (`@advisor`, `@builder`, `@chief`, `@ops`), collaborate through ephemeral **shape-shifting generative UI**, or drop directly into **real-time Skydive-style desktop & device control** with live voice steering and interruption.

### Core Capabilities (Built on `tau`'s Existing Event Bus & Tailscale Mesh)
1. **Unified Multi-Agent Addressing & Device Mesh:**
   - Single iOS / iPad / Web / macOS overlay client connecting over Tailscale to `tau` daemons on every node (`mac-hub`, `pi5-hub`, LAN compute nodes, TV feed).
   - Address any agent by name (`@advisor`, `@builder`, `@chief`, `@ops`) or dispatch cross-device actions without switching bots, apps, or terminals.
2. **Shape-Shifting Generative UI (GenUI):**
   - Agents emit declarative, sandboxed UI payloads (A2UI / typed component trees or isolated HTML artifacts) tailored to the task at hand instead of walls of Markdown:
     - Interactive portfolio / scenario sliders & Monte Carlo curves
     - Purchase/design pickers with photos, totals, and one-tap checkout approval
     - Todoist / Kanban triage swipe decks (`Approve` / `Defer` / `Redirect`)
     - Live code diffs, structured approval cards, and TV briefing canvases
3. **Skydive-Style Real-Time Desktop & Device Control:**
   - Low-latency live screen streaming (macOS ScreenCaptureKit + `jgui` accessibility tree, Pi Chromium CDP, Apple TV) paired with real-time bidirectional voice + barge-in steering (`interrupt mid-action`).
   - Dynamic on-screen visual overlays / annotations showing what an agent is inspecting or clicking on your Mac desktop, with instant human takeover or pause.
4. **Architectural Seam Kept Clean Today (Zero Bloat in Phases 1–3):**
   - `tau` keeps Telegram isolated behind a clean `Surface` boundary subscribing to `TurnView` + `ControlEvent` + `ApprovalBroker`. When Phase X starts, the GenUI WebSocket/WebRTC cockpit plugs into that exact same core event bus alongside Telegram—no rewrite of the ACP client, SQLite actor, or security layer.
5. **First-Run Guided Onboarding & Native Packaging (macOS, Linux & iOS):**
   - First-time install detection in `install.sh` / `tau init` / native app: walks new users interactively through picking installed vendor CLIs (`agy`, `claude`, `codex`), connecting Telegram (`@BotFather` + automatic `chat_id` discovery via a one-tap `/start` handshake) or pairing directly with the native iOS/macOS app over Tailscale, plus signed macOS `.dmg`, Homebrew tap, and Linux packages.
6. **Live Quota & Usage Dashboard (iOS App + Widgets, Inspired by Limits):**
   - Native iOS / macOS usage view & home-screen widgets aggregating live quota windows (`5h` & `weekly` remaining %, reset countdowns, active backend cooldowns, per-profile turn counts, and spend-cap tracking) across every configured backend (`agy usage`, Claude, Codex, local/cloud models) and every node on the Tailscale mesh, backed by a lightweight `GET /usage` daemon endpoint.
7. **"Free Candy" Zero-Cost Fallback Pool (Compliant Free-Tier & Local Rotation):**
   - Optional last-resort fallback tier that discovers and rotates across compliant `$0` providers (free-tier APIs such as OpenRouter `:free` models, Groq, Cerebras, Google AI Studio free tier, plus local Ollama / MLX nodes on the Tailscale mesh) with per-provider rate-limit cooldown tracking, automatic health probing, and hard `$0` spend-cap enforcement — ideal for routine triage, summarization, and staying operational when primary flat-rate subscription buckets are cooling down.
8. **Live Subagent Strip (Docked Worker Bar & Real-Time Drawer):**
   - A docked bottom (mobile) / side (iPad & macOS) live strip showing **one compact live line per running background worker** (`job_id`, elapsed time, live `current_activity` status, and badge counts for pending approvals).
   - **Tap-to-expand** opens an interactive worker drawer with real-time streaming progress, live file diffs, a structured tool timeline, and **one-tap Steer / Approve / Cancel** controls without leaving the main orchestrator conversation.
   - **Progressive stepping stone live today:** Telegram's interactive `/jobs` live card (`🔄 job-xxxx · 4m · <current_activity>` with inline `Peek`, `Refresh`, and `Cancel` buttons) already consumes the exact same in-memory per-job progress ring buffer and `GET /jobs` / `GET /jobs/{id}` (`current_activity`, `recent_events`) schema; Phase X upgrades the transport from tap-to-refresh cards to push-streamed WebSocket events over the same daemon core.

