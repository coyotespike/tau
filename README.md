<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/icon-512.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/tau-mark-light.svg">
    <img src="assets/brand/icon-512.png" width="128" height="128" alt="tau — Forged Copper Ring">
  </picture>
</p>

<h1 align="center">tau (&tau; = 2&pi;)</h1>

<p align="center">
  A lean, ToS-compliant Rust control plane for running autonomous multi-agent workflows over official vendor CLIs (<code>agy acp</code>, <code>claude -p</code>, <code>codex exec</code>, <code>pi</code>, and future ACP harnesses).
</p>

---

## 2-Minute Quickstart

**Prerequisites:** Rust (`rustc 1.89+`), at least one official agent CLI (`agy`, `claude`, or `codex`) logged in on your machine, and a Telegram bot token from [@BotFather](https://t.me/BotFather).

```bash
# 1. Install `tau` (checks cargo/rustc, builds with --locked, verifies `tau --version`)
./install.sh
# Or directly via Cargo:
# cargo install --path . --locked

# 2. Scaffold ~/.config/tau/config.toml, chmod-600 secrets.env, and ~/tau-workspaces/default/
#    (auto-detects installed `agy`, `claude`, and `codex` binaries!)
tau init --telegram-user-id <YOUR_TELEGRAM_USER_ID>

# 3. Paste your @BotFather token into ~/.config/tau/secrets.env (`TELEGRAM_BOT_TOKEN=...`), then run:
tau check-config && tau run
```

> **Tip:** Not sure what your numeric Telegram user ID is? Message [@userinfobot](https://t.me/userinfobot) on Telegram. `tau` strictly drops all updates that are not from a `private` chat matching your allowlisted user ID.

### Running in the Background
- **macOS (`launchd`):** `bash deploy/cutover-mac.sh` (installs and starts LaunchAgent `com.$(id -un).tau`; see `deploy/sign-mac.sh` for stable local codesigning and `deploy/com.tau.timer.example.plist` for scheduled triggers).
- **Linux / Raspberry Pi (`systemd --user`):** `deploy/setup-pi5.sh --dry-run` and `deploy/tau.service.template`.

---

## Why `tau` vs. Hermes, OpenClaw, and Pi / Pi Durable

| Dimension | OpenClaw | Hermes Agent | Pi / Pi Durable | **`tau`** |
|---|---|---|---|---|
| **Subscription ToS compliance** | Outer loop (API keys or risky OAuth wrappers) | Outer loop (`directsdk` / `agy` proxy plugins violate §6) | Outer loop (BYOK API keys; ACP requires adapter) | **Compliant by design:** official binaries own the loop, tools, and auth; `tau` is strictly thin UI + approval broker + dispatcher |
| **Control-plane memory (idle)** | ~2,160 MiB RSS | ~354 MiB RSS | Low core + DO/SQLite state | **~10.5 MiB RSS** (single Rust binary; LRU cap on warm `agy` children) |
| **Model & vendor swappability** | Provider plugins | Provider plugins | Provider adapters | **Live in-ACP model swap** (Gemini 4 ↔ Claude 5.5 on Ultra) **+ pluggable CLI failover** (`claude -p`, `codex exec`) |
| **Mobile human-in-the-loop approvals** | None / coarse allowlists | None / coarse allowlists | None built-in | **Native Telegram inline `Allow / Deny` buttons** with verbatim `<pre>` command, hidden `allow_always`, atomic SQLite CAS, and audit log |
| **Deadlock & orphan immunity** | Single-loop stalls possible | Python gateway coupling | Checkpointed worker recovery | **Non-blocking `watch` demux** (UI 429s never stall ACP permissions), control-plane bypass (`/cancel` never queues), `process_group(0)` + `killpg` |
| **Side-effect-safe failover** | Manual / retry risk | Basic fallback | Durable step replay | **`ToolActivitySeen` latch** (auto-failover only if 0 tools fired), separate per-backend `vendor_sessions`, `allow_failover = false` on side-effectful triggers |
| **Untrusted ingress boundary** | Same-UID gateway | Profile toolsets (same UID) | App-defined | **Scoped per-source `/trigger` tokens** + `Host` DNS-rebinding guard + OS-user isolation (`run_as_user = "acp-untrusted"`) + `origin=untrusted:*` Kanban firewall |
| **Where others still lead today** | Mature legacy plugins | Multi-platform ecosystem | Step-level durable execution checkpoints inside a single long turn | Planned in **Phase X** (shape-shifting GenUI + Skydive-style live multi-device control) |

---

## Falsifiable Tests & Benchmarks (`tau` Verification Matrix)

Every claim above maps to an automated test in [`tests/integration_tests.rs`](./tests/integration_tests.rs) and [`tests/phase4_and_torture_tests.rs`](./tests/phase4_and_torture_tests.rs):

### Implemented & Passing Today (`cargo test` — 44/44 passing, 0 warnings)
1. **Compliance & Wire-Contract Fixtures (`wire_trace_phase0_deserialization`, `config_rejects_forbidden_workspace_and_relative_command`, `config_mac_example_parses_and_validates`, `config_pi_example_and_phase4_validation`):**
   - Verifies `initialize` advertises `clientCapabilities: { fs: false, terminal: false }`.
   - Verifies unknown agent→client tool requests (`fs/read_text_file`) receive JSON-RPC `-32601` without hanging.
   - Rejects workspaces inside `~/.gemini`, `~/.claude`, `~/.codex`, `~/.config/tau`, or `~/.ssh`, relative binary/board CLI paths, and unsafe `run_as_user` identifiers.
2. **Protocol & Reload Correctness (`acp_backend_end_to_end_*`, `acp_backend_session_load_suppresses_history_replay`):**
   - Replays exact `Antigravity ACP Server v1.5.32` wire shapes—including **string permission IDs (`"1"`)** and unknown future `sessionUpdate` variants.
   - Verifies `session/resume` restores context across process kill + re-applies `session/set_config_option`, and `session/load` suppresses history replay notifications.
3. **Approval Race & Security Guards (`db_permission_cas_and_startup_void`, `approval_policy_and_allow_always_hiding`, `telegram_security_and_formatting`):**
   - Atomic SQLite CAS rejects double-taps and expired buttons; startup sweep voids stale buttons.
   - `allow_always` hidden by default; `auto_sandbox` fails closed outside canonicalized workspace; `<pre>` escapes HTML injection; non-private group chats dropped; `../../` attachment filenames sanitized.
4. **Localhost Trigger Hardening (`phase2_http_trigger_scoping_host_check_idempotency_and_quiet_hours`):**
   - Verifies `403` on bad `Host` header (DNS rebinding), `401` on missing Bearer, `403` on cross-profile / cross-target / quiet-hours escalation, `200 duplicate` on replayed `idempotency_key`, quiet hours, and `NO_REPLY` suppression.
5. **Multi-Vendor CLI Parsing (`codex_jsonl_headless_backend_parses_events`):**
   - Verifies `codex exec --json` JSONL parsing alongside ACP.
6. **Backpressure & 128 KiB `stderr` Deadlock Torture Test (`torture_backpressure_slow_consumer_and_128kib_stderr_burst`):**
   - Stalls `view_rx` completely (simulating a Telegram HTTP 429 freeze) while mock ACP blasts ~135 KiB to `stderr` + 1,000 rapid `agent_message_chunk` updates + `session/request_permission` → verifies permission card delivers with zero head-of-line blocking and zero pipe deadlock.
7. **Orphan Grandchild `killpg` Reaper Test (`torture_orphan_grandchild_killpg_reaper`):**
   - Spawns a mock ACP agent that forks a sleeping grandchild and ignores `session/cancel` → verifies `tau`'s 5s escalation calls `killpg` and leaves **0** surviving child/grandchild PIDs (`ESRCH`).
8. **Zero-Side-Effect Failover Fault Injection (`torture_zero_side_effect_failover_vs_post_tool_hard_stop`):**
   - Injects `429` before any tool fires → verifies automatic failover to secondary backend + cooldown recorded; injects `429` after `ToolActivitySeen` latches → verifies hard stop with **0** secondary calls.
9. **Chaos `SIGKILL` Crash-Recovery Suite (`torture_chaos_sigkill_crash_recovery`):**
   - Sends raw `SIGKILL` to live ACP subprocess mid-session while unresolved permissions exist in `tau.sqlite` → verifies startup void sweep, CAS double-tap rejection, preserved `telegram_offsets`, and clean respawn + `session/resume` on a new process epoch.
10. **Phase 4 Kanban Contract & Untrusted-Origin Firewall (`phase4_kanban_dry_run_untrusted_firewall_and_live_dispatch`):**
    - Verifies `kanban.mode = "dry_run"` makes **0** board writes, `paused` kill switch halts dispatch, `origin=untrusted:*` cards are quarantined for owner approval (never auto-claimed) with `<untrusted_input>` fencing, Section 6(b) compliance prompt lint rejects system/tool directives, and `max_concurrent_workers` permit cap is enforced.
11. **Warm Turn & SQLite Latency Regression Gate (`benchmark_acp_warm_turn_and_db_latency_gate`):**
    - Verifies warm mock ACP round-trip `< 500 ms` and SQLite CAS + upsert `< 50 ms` (paired with live macOS `tau` idle RSS `~10.5 MiB`).
12. **First-Time Init Scaffolding (`init_scaffolds_valid_config_secrets_and_workspace`):**
    - Verifies `tau init` creates a validated `config.toml`, `chmod 600` `secrets.env`, and starter workspace (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`), and respects `--force`.
13. **Stigmergy Kanban Routing, Priority & Cooldown Circuit Breaker (`kanban_routing_priority_ignore_notify_and_cooldown_circuit_breaker`):**
    - Verifies priority sorting (`urgent`/`p0`/`outage` > `high` > owner-labeled > normal), `assignee_map` alias routing, `ignore_assignees` / unmapped skipping, backend cooldown circuit-breaking (0 claims while a target backend is in cooldown), and quiet-hours-safe completion notification deferral (`deferred_notifications`).
14. **Silent Sentinels, Synchronous `wait: true` & `/send-media` Guards (`http_silent_sentinels_sync_wait_trigger_and_send_media_guards`):**
    - Verifies `NO_REPLY`, `SKIP_NOTIFY`, and `HEARTBEAT_OK` silent suppression, synchronous `POST /trigger` with `wait: true`, RFC-7578 multipart media assembly with filename sanitization, and `/send-media` security guards (`401` bad Bearer, `403` bad `Host` / out-of-workspace path traversal, `400` invalid media kind, `413` files over 20 MiB).
15. **Live Usage Endpoint & Quota Reporting (`http_usage_endpoint_auth_host_and_schema` + `usage` unit tests):**
    - Verifies `GET /usage` Bearer auth, `Host` DNS-rebinding guard, active backend cooldown serialization, and vendor quota parser coverage (shared by `tau usage`, Telegram `/usage`, and `GET /usage`).
16. **Native Embedded SQLite Kanban Board, Log Watcher & Gate Primitives (`native_kanban_dispatcher_dag_deadline_untrusted_and_owner_tree` + `board` / `watch` / `gate` unit tests):**
    - Verifies native `tau board` DAG parent-child unblocking, scheduled/deadline wakeups, untrusted-origin quarantine, owner tree inheritance, lease expiry reaping, `tau watch` file tailing/rotation and prompt fencing, and deterministic `tau trigger --gate-mode` (`exit-code`, `json-key-change`, `int-gt-zero`) evaluation.

---

## Native CLI Primitives

`tau` ships all core automation primitives inside a single zero-dependency Rust binary (with matching Telegram slash commands and localhost HTTP endpoints):

- **`tau board`** — Native embedded SQLite Stigmergy Kanban board (`create`, `list`, `show`, `claim`, `complete`, `comment`, `label`, `redate`, `unblock`, `answer`, `quarantine`, `release`, `wake-due`, `reap-expired`, `stats`, `import-hermes`) with DAG dependencies, leases, proof-of-completion gates, and untrusted-origin quarantine.
- **`tau usage` / `/usage` / `GET /usage`** — Live quota usage and active backend cooldown report (`--json` for scripts, `/usage` in Telegram, or authenticated localhost `GET /usage`).
- **`tau send` & `tau send-media`** — Direct Telegram text (`POST /send-message`) and photo/document/inline-video (`POST /send-media --kind photo|document|video`) delivery with quiet-hours support, idempotency keys, and workspace path/size guards.
- **`tau watch`** — Lightweight log-file tailer with regex matching, rotation handling, and fenced prompt dispatch to localhost `POST /trigger`.
- **`tau browser` / `/browser`** — `tau delegate` with standing browser/checkout scope and method notes, optional `[browser].sites`, and a Sonnet backend default (plus `tau browser setup` for MCP registration).
- **`/jobs` (Interactive Live Card) & `GET /jobs`** — Mobile-friendly Telegram card listing one compact live line per active background worker (`🔄 job-xxxx · 4m · <current_activity>`) with inline **`Peek`**, **`Cancel`**, and **`Refresh`** buttons (in-place peek view with prompt preview, backend, elapsed time, recent progress events, and secret-scrubbed output tail) plus recent completed jobs below; `GET /jobs` and `GET /jobs/{id}` expose the same `current_activity` and `recent_events` fields.
- **`tau trigger`** — OS-timer-friendly trigger client with `--wait`, `--until`, period-scoped `--idempotency-prefix` / `--idempotency-period`, and deterministic pre-dispatch gates via `--gate` + `--gate-mode` (`exit-code`, `json-key-change`, `int-gt-zero`).

### `tau browser`
A thin wrapper over `tau delegate`: same `POST /delegate` call, same scoped token (`delegate`/`isolated` target), same origin policy. It prepends the fixed browser preamble (`src/browser.rs`: scope limits, visible-Chrome-over-CDP method, Link checkout instructions for explicitly directed purchases, and report format) plus any configured `[browser].sites` to the task fields and submits it as a background job. `tau browser setup` remains available to register Chrome DevTools MCP with `agy mcp add`.

```bash
tau browser --profile <p> --task "<what to get done>" [--url <url>] [--done "<done condition>"] \
  [--backend <b>] [--workspace <dir>] [--wait] [--chat-id <id>] [--notify true|false] \
  [--token-name <name> | --token-env <ENV>]
```

Backend default (when `--backend` is omitted): the profile's `browser_backend`, else the first configured backend (alphabetical config key order) whose name contains `sonnet` (e.g. `agy_claude_sonnet`), else the profile's `worker_backend`, else the daemon's normal delegate default (primary backend). The chosen backend's `allowed_origins` must still admit `delegate`/`trigger` (CLI) or `telegram` (`/browser`). Telegram: `/browser <task>` works like `/bg` with the preamble and the same backend default.

### Orchestrator Permission Mode (`mode = "orchestrator"`, Default for Interactive Telegram Profiles)
Interactive Telegram profiles (`[profiles.<name>.telegram]`, non-locked) on an `agy` ACP backend automatically default to `mode = "orchestrator"` + `worker_mode = "trusted"` — both in `tau init` / example configs and at runtime when `[profiles.<name>.permissions]` (or `permissions.mode`) is omitted. New installs pair `primary_backend = "agy_neon_low"` for responsive orchestrator chat with `worker_backend = "agy_neon_high"` for deep delegated background workers. Set an explicit `mode = "trusted" | "managed" | "locked"` on the profile to override, while headless profiles (without `[profiles.<name>.telegram]`, e.g. `gmail`/workers) remain unchanged:

```toml
[profiles.antigravity.permissions]
mode = "orchestrator"
worker_mode = "trusted"          # default when mode = "orchestrator" (also supports "managed" | "locked")
# cli_dir_name = "tau-antigravity-orchestrator"   # auto-derived if omitted
# worker_cli_dir_name = "tau-antigravity-worker"  # auto-derived if omitted
# allow_memory_writes = true                      # allow MEMORY.md, STATE.md, memory/* in main chat
```

- **Interactive main chat (`tau-<profile>-orchestrator`):** spawns `agy acp --sandbox` (never `--dangerously-skip-permissions`), forces `agentMode = ""` / `toolPermission = "request-review"` / `allowNonWorkspaceAccess = false`, allowlists fast `tau` subcommands (`delegate`, `job`, `status`, `search`, `memory`, `board`, `usage`, `peer`, `kv`, `insights`, `review`, `doctor`, `send`, `send-media`, `skills`, `browser`) + workspace read-only + memory file writes, explicitly denies heavy binaries (`bash`, `sh`, `cargo`, `git`, `ssh`, `python`, `node`, `curl`, etc.), and auto-denies any non-allowlisted inbound ACP permission request fail-closed.
- **Background workers (`tau-<profile>-worker`):** automatically spawn with `worker_mode` (`trusted` by default → `--dangerously-skip-permissions`, or customizable via `[profiles.<name>.worker_permissions]`).

### Automatic Workspace Instruction Sync (`GEMINI.md` / `CLAUDE.md`)
On `tau init`, daemon startup (`tau run`, including right after `tau update` / `/update` restarts), `tau sync-docs`, and `tau doctor --sync-docs`, `tau` keeps a compact, version-tagged managed block (`<!-- tau:managed:start vX.Y.Z -->` … `<!-- tau:managed:end -->`) in each enabled profile workspace synchronized with the installed `tau` version and that profile's active mode & capabilities:

- **Non-destructive & zero-write idempotent:** Only the text between the managed markers is updated; all user rules above/below remain untouched, and matching files are never rewritten (preserving mtimes and git status).
- **Symlink-safe & deduplicated:** Symlinks (`GEMINI.md -> AGENTS.md`, `CLAUDE.md -> AGENTS.md`, `CLAUDE.md -> GEMINI.md`) are resolved to their canonical target and updated at most once without breaking symlinks.
- **Safe opt-out & read-only guard:** Set `sync_instruction_docs = false` on a profile to disable auto-sync (e.g. git-repo workspaces). Missing or unwritable (`run_as_user`) workspaces log a warning and are skipped cleanly.
- **`tau doctor` audit:** Reports stale or missing managed blocks as a warning (`workspace_docs`) and fixes them on demand with `tau doctor --sync-docs` or `tau sync-docs [--dry-run] [--profile <name>] [--json]`.

### Crash-Proof Background Job Delivery & 3-Layer Agent Persistence (`v0.5.5+`)
- **Shutdown-aware workers & empty-output guard:** Detached workers observe daemon shutdown so jobs killed during restarts are always marked `interrupted` (never `completed`), and empty/`(no text response)` exits automatically retry once on a fresh session when `tool_calls == 0` (failing loudly with a side-effect warning when `tool_calls > 0`).
- **Crash-proof delivery & startup replay:** `injected_to_context` and `delivered_to_chat` are persisted only after delivery succeeds (in-flight synthetic turns are tracked in memory), empty synthetic replies and `failed`/`timed_out`/`interrupted` alerts are never swallowed by `NO_REPLY`, and startup reconciliation replays any recent (24h) undelivered `notify = 1` terminal jobs while preserving `thread_id`.
- **Fresh-session compact job context:** When opening a fresh interactive session (`/new`, idle reset, backend switch, or restart), `tau` injects a strictly factual summary of active + last-2h jobs (0 tokens when idle, excluding already-bridged jobs).
- **3-layer persistence (`[profiles.<name>.persistence]`):**
  - **Worker layer:** Compact autonomous execution preamble (`worker_preamble = true`), explicit stop tags (`[NEEDS_HUMAN: spend|destructive|ambiguous]`, `[ESCALATE_BROWSER: reason]`, `[EXHAUSTED: summary]`), and bounded warm-session nudges (`--verify "<cmd>"`, `--done-when "<criteria>"`, `--max-nudges <0..=3>`).
  - **Orchestrator layer:** `--retry-of <job_id>` lineage tracking (`parent_job_id` + `attempt`) with actionable completion cues that immediately re-delegate soft failures with a distinct approach (or escalate browser gates straight to `tau browser`) up to `max_orchestrator_retries` (hard cap `3`).
  - **Anti-thrash watchdog:** Sliding-window loop detector in background workers catches both repeated identical calls (`4x`) and `A-B-A-B-A-B` ping-pong cycles (`3x`), auto-steering once onto a distinct approach before cleanly aborting with `loop_detected`.

```toml
[profiles.antigravity.persistence]
worker_preamble = true
max_worker_nudges = 2          # hard cap: 3
max_orchestrator_retries = 2   # hard cap: 3
# job_total_timeout_secs = 1800
require_distinct_approach = true
```

---

## Architecture & Documents
- [SPEC.md](./SPEC.md) — Formal technical specification (v2.0, incorporating adversarial review + live Phase 0 `agy acp` verification + Phase X GenUI seam).
- [PLAN.md](./PLAN.md) — Phased implementation roadmap.
- [docs/acp-wire-traces.md](./docs/acp-wire-traces.md) — Verified Phase 0 JSON-RPC wire traces from `Antigravity ACP Server v1.5.32`.
- [CLAUDE_REVIEW.md](./CLAUDE_REVIEW.md) — Full adversarial principal-engineer review.
- [config.mac.example.toml](./config.mac.example.toml) & [config.pi.example.toml](./config.pi.example.toml) — Per-host configuration templates.
- [deploy/](./deploy/) — Parameterized macOS `launchd` templates (`com.tau.agent.plist.template`, `com.tau.timer.example.plist`, `com.tau.daily-brief.plist.example`), `sign-mac.sh`, `cutover-mac.sh` / `rollback-mac.sh`, plus Linux / Pi 5 `tau.service.template`, `setup-pi5.sh`, `cutover-pi.sh`, and `rollback-pi.sh`.
- [skills/short-brief-video/](./skills/short-brief-video/) — Optional zero-cost vertical 9:16 Telegram Shorts skill pack (`render_short.py` with hard 900-char caption cap, `shorts_state.py` with `--key` idempotency, `action`/`consume` category split, `tau kv` opt-out, and >3/24h runaway guard). Copy into `<workspace>/.agents/skills/short-brief-video/` and run `uv sync` (optional `python3 >= 3.11` and `ffmpeg`; `tau doctor` does not require them).
- [CONTRIBUTING.md](./CONTRIBUTING.md) • [SECURITY.md](./SECURITY.md) • [LICENSE](./LICENSE) (MIT)

## Common Commands
```bash
tau init --telegram-user-id 123456789
tau check-config
tau doctor --sync-docs
tau sync-docs --dry-run
tau run
tau status
tau usage --json
tau board list --status ready
tau trigger --profile default --prompt "Check status" --gate "test -s queue.txt" --gate-mode exit-code
tau send --profile default --text "Build succeeded"
tau send-media --profile default --kind photo --path ./chart.png --caption "Daily chart"
tau watch --file ./app.log --pattern "ERROR|FATAL" --profile default
tau pause && tau resume
tau update --check
tau update --from-binary ./target/release/tau   # restart is auto-detached when run by an agent inside the tau service
cargo test
```

`tau update` restarts the LaunchAgent / systemd user service after an atomic swap. When it detects it was invoked from inside the running service (the daemon sets `TAU_SERVICE_PID` on every backend child, and the service's main PID is checked against the caller's process ancestry), it automatically uses the 2-second detached restart (same as `--detach-restart`) so the calling agent is not killed mid-turn. `--no-restart` still takes precedence; pass `--no-auto-detach` to force a synchronous restart with health verification.

### Updating from Telegram (`/update`)
Allowlisted users can update the hub straight from chat:

- `/update` — install from the configured source
- `/update check` — report whether an update is available (never installs)
- `/update force` — reinstall even if already up to date

The source always comes from config, never from chat (arbitrary paths are rejected):

1. `hub.update_source = "~/src/tau"` — build from a local checkout (`cargo build --release --locked`). `tau check-config` verifies the directory exists and contains `Cargo.toml`.
2. Otherwise `TAU_UPDATE_REPO` / `hub.update_repo = "owner/tau"` — GitHub Releases with fail-closed SHA-256 verification.
3. Otherwise tau replies that no update source is configured.

The update runs in a background task, so chat stays responsive. tau replies `Updating tau from <source>…` immediately, and a second `/update` while one is running gets a busy notice. It reuses the `tau update` engine: staged binary, `--version` + `check-config` checks, `.tau.prev` backup, and atomic swap. Before restarting, tau posts the result (old → new version, short sha256, backup path), writes `update-restart-marker.json` to the state dir, and schedules a detached service restart. When the restarted daemon comes up it posts `✅ tau back online: <version> (<sha>)` in the same chat and deletes the marker. Markers older than 15 minutes are ignored. If the update fails, tau posts the last ~20 lines of the error with secrets scrubbed, and the running binary stays as it was.
