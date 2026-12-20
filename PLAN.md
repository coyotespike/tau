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
**Vision:** Elevate `tau` from a chat-transport control plane into a single high-abstraction, multimodal command surface across all of your devices—where you can seamlessly talk to named agents (`@advisor`, `@builder`, `@chief`, `@ops`), act on pre-declared one-tap approvals, collaborate through ephemeral **shape-shifting generative UI**, or drop directly into **real-time desktop & device control** with live voice steering and instant human takeover—while keeping the Rust daemon lean, auditable, and ToS-compliant.

### Core Capabilities (Built on `tau`'s Existing Event Bus & Tailscale Mesh)
1. **Unified Multi-Agent Addressing & Device Mesh:**
   - Single iOS / iPad / Web / macOS overlay client connecting over Tailscale to `tau` daemons on every node (`mac-hub`, `pi5-hub`, LAN compute nodes, TV feed).
   - Address any agent by name (`@advisor`, `@builder`, `@chief`, `@ops`) or dispatch cross-device actions without switching bots, apps, or terminals.
2. **Typed Native Widget Catalog & Persistent Layouts (A2UI 1.0 / OUI-1 / Maru Pattern):**
   - Skip slow, brittle raw generated HTML/iframes that scramble layouts on every turn. Define a small **A2UI-style schema-bound native component catalog** (approval gate, council disagreement card, job diff card, decision matrix, interactive scenario sliders, Kanban triage deck) streamed to native mobile/desktop renderers with **bidirectional callback RPCs** (`callRendererFunction` / `callAgentFunction`) so taps and sliders communicate directly with the agent without cluttering chat transcripts.
   - Maintain a **Maru-style Information Architecture contract** (*partition, hierarchy, order, vocabulary*) across turns so generated views preserve spatial memory without layout whiplash, while staying ready for diffusion-speed parallel UI synthesis (OUI-1 class DSLs).
3. **Ambient Multi-Report Compile View (Disco / GenTabs Pattern):**
   - Turn existing accumulated work trails (`.tau-jobs/` dossiers, Kanban proofs, and cross-hub peer responses) into the prompt itself: a one-tap **"Compile Decision / Brief View"** proactively synthesizes 3–5 related worker reports into a single interactive comparison page or structured mobile summary with live provenance links back to every source artifact—zero manual copy-paste ritual.
4. **Embodied Spatial Animated Fleet Canvas (tldraw Fairies / Drawgent Pattern):**
   - Avoid Grafana-style scrolling log grids for multi-hub oversight (`mac-hub`, `pi5-hub`, LAN workers). Represent active hubs, delegated workers, and peer handoffs as **animated sprites on a 2D spatial canvas** where position, proximity, grouping, and motion convey live status in a 1-second peripheral glance—with click-to-zoom revealing logs/diffs only on demand and direct-manipulation sketching loops for live architecture edits.
   - Anchor workspaces as **fixed-position domain islands** (preserving spatial memory across visits) on a mobile-friendly 2D/2.5D canvas (no heavy 3D meshes), capping the overview to the **top 3–5 numbered priority beacons** so urgent items pop out without visual clutter.
5. **Attention-Aware 3-Line Catch-Up Deltas & Swappable Step Ownership (Sidekick / Cocoa Pattern):**
   - Move beyond binary *full-attention chat* vs. *blind fire-and-forget delegation* with **attention-tiered peripheral signals** while working elsewhere and an automatic **3-line "catch-me-up" resumption delta** (*what changed since you last checked + exact blocker or decision needed*) on glance-back in `/jobs` peeks and completion pings.
   - Split top-level triage into **`Agents working` vs. `Waiting on you`** (ball-in-court state backed by structured `tau` job/approval state), paired with **idle staleness badges** (`N days idle`) and a **`Next (N left)` guided triage stepper** to clear pending decisions in order.
   - Support **interactive co-planning notebook cells** where individual plan steps explicitly carry swappable *Human* vs. *Agent* ownership—allowing operators to edit, take over, or re-run step 3 mid-flight without discarding the rest of the run.
6. **Disagreement-First Contrasting-Angle Councils (Perplexity Model Council / LLM Council / TradingAgents Pattern):**
   - Empirical multi-agent findings (YC Labs `Civ50` bureaucracy collapse and Anthropic Frontier Red Team turf-war studies) confirm that **homogeneous "50 identical workers" swarms fail**. Reserve multi-agent concurrency in `tau` strictly for (a) cleanly isolated parallel execution with explicit scope boundaries, or (b) **structurally opposed 2-to-3 agent contrasting-angle panels** across heterogeneous backends.
   - Native `tau council` / **Disagreement Card** workflow: isolated blind first opinions → anonymized cross-critique → explicit UI split between **Consensus (safe to act)** and **Divergence (exact fault lines where models/roles conflict and why)** with forced dissent preservation before synthesis.
7. **Short-Form Vertical Video Briefs & Modular Python Skill-Pack Boundary:**
   - Deliver NotebookLM-style 30–60s **9:16 vertical narrated Video Briefs** (neural TTS, synced captions, motion graphics) for dense research/daily digests, played natively inline in Telegram via `tau send-media --kind video` (`sendVideo` with `supports_streaming=true`).
   - **Strict architectural boundary:** Media rendering, TTS, ffmpeg composition, and domain-specific research pipelines stay outside the Rust binary as **modular external Python skill packs** (`.agents/skills/`), keeping the `tau` Rust control plane lean, deterministic, and under ~25 MiB idle RSS.
   - **Optional future media tier (not priority now):** On-demand inline voice notes (`sendVoice` with Opus/OGG audio produced by the external skill pack so encoding and `ffmpeg` stay outside the Rust core) — strictly opt-in so routine digests remain text- and video-first.
8. **Real-Time Desktop & Device Control (Modular External Sidecar + Pre-Declared Approval Gate):**
   - **Security & UX Foundation — Pre-Declared 1-Tap Approval Cards (*"Stop prompting, start approving"*):** Before adding new desktop or device actuation, allow `tau intent`, schedules, and triggers to attach a **fixed, human-declared set of 1-tap action buttons** at creation time (reusing `tau`'s existing atomic Allow/Deny callback flow). Action sets are **never AI-invented at alert time**, preventing prompt-injection escalation while giving mobile operators an instant approval foundation—including for cross-boundary actions requested by `trusted` workers.
   - **One Modular External Desktop Sidecar (No Repo Sprawl, Zero Core Bloat):** Replace fragile multi-repo/model-zoo stacks with a **single modular external desktop sidecar** (attached over stdio MCP / local IPC): **OS Accessibility-first** (native UI tree inspection) with clean escalation to **local or cloud vision** and a **fast-motor / slow-planner split** for multi-step or pixel-only UIs.
   - **Explicit Modes & Hard Safety Mechanics:** Support explicit operating modes—`Guide` (read-only click-through overlays/annotations), `Background` (accessibility-scoped off-focus work), `Drive` (active desktop control with live voice barge-in steering), and `Dry-run` (highlight/verify without clicking)—with mandatory **absent-target refusal** (refuse rather than guess-click), **0.1s post-action frame settle** checks, **password/secure-field stripping** (`AXSecureTextField` redaction), and **instant human takeover** on any physical mouse movement/click or `Esc` abort.
   - **Strict `tau` Core Boundary:** The `tau` Rust daemon owns strictly the **approval gate, one-tap global kill switch, and audit log**—zero local vision/motor models, zero video pipelines, and zero brittle repo/checkpoint pinning inside the Rust core.
   - **Hard Exclusions:**
     - **Never install root CAs or MITM/hijack proprietary vendor apps** (no SkyBridge-class TLS interception, `/etc/hosts` redirection, or client hijacking).
     - **Never automate the user's primary control/approval iPhone** (automating the control surface creates a circular failure mode and exposes personal screen context). If real mobile device automation is ever needed, use an **isolated dedicated spare Android device** over USB/Tailscale (wiped device, isolated account, zero personal or banking apps) gated by draft-only approval rules so nothing publishes, sends, or pays without explicit owner approval.
9. **Architectural Seam Kept Clean Today (Zero Bloat in Core):**
   - `tau` keeps Telegram isolated behind a clean `Surface` boundary subscribing to `TurnView` + `ControlEvent` + `ApprovalBroker`. When Phase X starts, the GenUI WebSocket/WebRTC cockpit plugs into that exact same core event bus alongside Telegram—no rewrite of the ACP client, SQLite actor, or security layer.
10. **First-Run Guided Onboarding & Native Packaging (macOS, Linux & iOS):**
    - First-time install detection in `install.sh` / `tau init` / native app: walks new users interactively through picking installed vendor CLIs (`agy`, `claude`, `codex`), connecting Telegram (`@BotFather` + automatic `chat_id` discovery via a one-tap `/start` handshake) or pairing directly with the native iOS/macOS app over Tailscale, plus signed macOS `.dmg`, Homebrew tap, and Linux packages.
11. **Live Quota & Usage Dashboard (iOS App + Widgets, Inspired by Limits):**
    - Native iOS / macOS usage view & home-screen widgets aggregating live quota windows (`5h` & `weekly` remaining %, reset countdowns, active backend cooldowns, per-profile turn counts, and spend-cap tracking) across every configured backend (`agy usage`, Claude, Codex, local/cloud models) and every node on the Tailscale mesh, backed by a lightweight `GET /usage` daemon endpoint.
12. **"Free Candy" Zero-Cost Fallback Pool (Compliant Free-Tier & Local Rotation):**
    - Optional last-resort fallback tier that discovers and rotates across compliant `$0` providers (free-tier APIs such as OpenRouter `:free` models, Groq, Cerebras, Google AI Studio free tier, plus local Ollama / MLX nodes on the Tailscale mesh) with per-provider rate-limit cooldown tracking, automatic health probing, and hard `$0` spend-cap enforcement — ideal for routine triage, summarization, and staying operational when primary flat-rate subscription buckets are cooling down.
13. **Live Subagent Strip (Docked Worker Bar & Real-Time Drawer):**
    - A docked bottom (mobile) / side (iPad & macOS) live strip showing **one compact live line per running background worker** (`job_id`, elapsed time, live `current_activity` status, and badge counts for pending approvals), grouped cleanly by **`Agents working` vs. `Waiting on you`** with idle staleness badges (`N days idle`) and a **`Next (N left)`** triage stepper.
    - **Tap-to-expand** opens an interactive worker drawer with real-time streaming progress, live file diffs, a structured tool timeline, **one-tap `List` / `Changes` / `Artifacts` escape hatches**, and **one-tap Steer / Approve / Cancel** controls without leaving the main orchestrator conversation.
    - **Progressive stepping stone live today:** Telegram's interactive `/jobs` live card (`🔄 job-xxxx · 4m · <current_activity>` with inline `Peek`, `Refresh`, and `Cancel` buttons) already consumes the exact same in-memory per-job progress ring buffer and `GET /jobs` / `GET /jobs/{id}` (`current_activity`, `recent_events`) schema; Phase X upgrades the transport from tap-to-refresh cards to push-streamed WebSocket events over the same daemon core.

