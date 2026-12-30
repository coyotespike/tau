//! `tau` CLI entrypoint: `init`, `run`, `check-config`, `usage`, `trigger`, `send`, `send-media`,
//! `watch`, `board`, `update`, `pause`, `resume`, `status`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use chrono_tz::Tz;
use clap::{ArgAction, Args, Parser, Subcommand};
use serde_json::json;
use tokio::sync::watch;
use tracing::{error, info, warn};

use tau::agy_perms::{collect_managed_plans, sync_all_managed_permissions};
use tau::backend::acp::AcpBackend;
use tau::backend::headless::HeadlessCliBackend;
use tau::backend::AgentBackend;
use tau::board::{
    format_board_health_text, record_trigger_outcome_and_escalate, BoardCard, BoardStore,
    CreateTaskInput,
};
use tau::chat_update::{daemon_config_path, set_daemon_config_path, validate_update_source_dir};
use tau::config::{expand_tilde, expand_tilde_str, BackendKind, KanbanMode, ResolvedConfig};
use tau::db::{unix_now, Db, ScheduleRow, StandingIntentRow};
use tau::doctor::{
    collect_insights_with_config, format_doctor_report, format_insights_report,
    run_doctor_with_options,
};
use tau::http::{resolve_http_tokens, run_deferred_delivery_loop, serve_http, HttpState};
use tau::init::{run_init, InitOptions};
use tau::jobs::JobManager;
use tau::kanban::KanbanDispatcher;
use tau::memory::{
    memory_expire, memory_get, memory_supersede, parse_duration_spec, MemoryStore, SearchRequest,
    STANDING_INTENT_DEFAULT_COOLDOWN_SECS, STANDING_INTENT_DEFAULT_MAX_FIRES,
    STANDING_INTENT_DEFAULT_TTL_DAYS,
};
use tau::peer::{
    format_peer_card_status, format_peer_delegate, format_peer_list, format_peer_ping, list_peers,
    PeerCardRequest, PeerClient, PeerDelegateRequest,
};
use tau::report::{
    collect_current_os_usernames, format_report_human, read_observed_file,
    ReportRequest, DEFAULT_REPORT_REPO,
};
use tau::schedules::{compute_next_run_unix, resolve_schedule_tz, run_scheduler_loop};
use tau::self_review::{rollback_review_snapshot, state_dir_from_db_path};
use tau::session::ProfileRunner;
use tau::skills_audit::{audit_skill_roots, format_skills_audit_report};
use tau::browser::{build_browser_prompt, configured_browser_sites, default_browser_backend};
use tau::browser_local::{
    run_local_browser_setup, run_remote_browser_setup, LocalBrowserSetupOptions,
    RemoteBrowserSetupOptions, DEFAULT_LOCAL_BROWSER_IDLE_TIMEOUT_SECS,
    DEFAULT_LOCAL_BROWSER_MODEL, DEFAULT_REMOTE_BROWSER_BACKEND_NAME, DEFAULT_REMOTE_BROWSER_CMD,
};
use tau::telegram::TelegramClient;
use tau::update::{
    auto_update_target_minute_of_day, format_minute_of_day, migrate_legacy_profile_keys,
    run_auto_update_loop, run_rollback, run_update, RollbackOptions, UpdateOptions, UpdateStatus,
    AUTO_UPDATE_KV_LAST_CHECKED_DATE, AUTO_UPDATE_KV_LAST_FAILED_TAG,
};
use tau::usage::{collect_usage_report, format_usage_telegram};
use tau::usage_card::render_usage_card_png;
use tau::builtin_skills::{
    skill_dir_for_workspace, sync_all_builtin_skills, try_prewarm_skill_venv, venv_setup_command,
    SHORT_BRIEF_VIDEO_SKILL_NAME,
};
use tau::watch::{render_watch_prompt, run_watch, validate_watch_path, WatchConfig};
use tau::workspace_docs::sync_all_workspace_docs;

#[derive(Debug, Parser)]
#[command(name = "tau", version, about = "Compliant Rust ACP control plane")]
struct Cli {
    /// Path to config.toml
    #[arg(short, long, default_value = "~/.config/tau/config.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Initialize ~/.config/tau/config.toml, secrets.env (chmod 600), and default workspace
    Init(Box<InitArgs>),
    /// Start the tau daemon (Telegram surfaces + localhost HTTP API)
    Run,
    /// Validate config paths, workspaces, backends, and security constraints
    CheckConfig,
    /// Show live quota usage and active backend cooldowns
    Usage(Box<UsageArgs>),
    /// Trigger a profile via localhost HTTP `/trigger` (designed for OS timers + `--gate`)
    Trigger(Box<TriggerArgs>),
    /// Delegate a task to a detached background worker via localhost HTTP `/delegate`
    Delegate(Box<DelegateArgs>),
    /// Ask another backend/model one read-only question (no worker job) via localhost HTTP `/consult`
    Consult(Box<ConsultArgs>),
    /// List or search selectable models per backend (`--refresh` re-fetches the OpenRouter catalogue)
    Models(Box<ModelsArgs>),
    /// Inspect, steer, or cancel detached background jobs via localhost HTTP
    Job {
        #[command(subcommand)]
        action: JobAction,
    },
    /// Send a direct Telegram text notification via localhost HTTP `/send-message`
    Send(Box<SendArgs>),
    /// Send a photo, document, or inline video via localhost HTTP `/send-media`
    SendMedia(Box<SendMediaArgs>),
    /// Create, list, or cancel owner-only 1-tap Telegram action approval cards (ZERO CLI approve path)
    Approval(Box<ApprovalArgs>),
    /// Tail a log file and trigger a profile on matching lines via localhost HTTP `/trigger`
    Watch(Box<WatchArgs>),
    /// Manage the native embedded SQLite Stigmergy Kanban board
    Board {
        /// Override path to board SQLite database
        #[arg(long)]
        db: Option<PathBuf>,

        #[command(subcommand)]
        action: BoardAction,
    },
    /// Manage 0-LLM FTS5 standing intents (prospective reminders matched on incoming user turns)
    Intent {
        /// Override path to tau.sqlite state database
        #[arg(long)]
        db: Option<PathBuf>,

        #[command(subcommand)]
        action: IntentAction,
    },
    /// Manage lean built-in cron/interval schedules (`schedules` table in tau.sqlite)
    Schedule {
        /// Override path to tau.sqlite state database
        #[arg(long)]
        db: Option<PathBuf>,

        #[command(subcommand)]
        action: ScheduleAction,
    },
    /// Native SQLite FTS5 memory index and deterministic workspace hygiene primitives
    Memory {
        /// Override path to memory.sqlite database
        #[arg(long)]
        db: Option<PathBuf>,

        #[command(subcommand)]
        action: MemoryAction,
    },
    /// Alias for `tau memory search <query>`
    Search(Box<SearchArgs>),
    /// Read-only operator health audit (config, perms, symlinks, binaries, SQLite, budgets, HTTP)
    Doctor(Box<DoctorArgs>),
    /// Sync version-tagged managed instruction blocks in enabled profile workspaces (GEMINI.md / CLAUDE.md)
    SyncDocs(Box<SyncDocsArgs>),
    /// Summarize turn volume, success/error/timeout rates, latency percentiles, and cooldowns
    Insights(Box<InsightsArgs>),
    /// Zero-quota in-process self-test across enabled profiles x configured backends (permission plans, hints, instruction delivery)
    Selftest(Box<SelftestArgs>),
    /// Watch or verify a GitHub Actions workflow run with two-read failure verification (API conclusion + non-empty --log-failed)
    #[command(name = "ci-watch")]
    CiWatch(Box<CiWatchArgs>),
    /// Inspect self-heal status, toggle kill switch (`off`/`on`), or revert a merged fix commit
    Heal {
        #[command(subcommand)]
        action: HealAction,
    },
    /// Trigger manual self-review, inspect learning status, or roll back a review snapshot
    Review(Box<ReviewArgs>),
    /// Self-update tau from GitHub Releases, local source, or a prebuilt binary (with atomic swap & rollback)
    Update(Box<UpdateArgs>),
    /// Stateful trigger key-value store backed by tau.sqlite `hub_kv` (namespaced `kv:<ns>:<key>`)
    Kv {
        /// Override path to tau.sqlite state database
        #[arg(long)]
        db: Option<PathBuf>,
        /// Namespace isolating keys as `kv:<ns>:<key>`
        #[arg(long)]
        ns: String,
        #[command(subcommand)]
        action: KvAction,
    },
    /// Local workspace skill auditor (`tau skills audit`)
    Skills {
        #[command(subcommand)]
        action: SkillsAction,
    },
    /// Delegate a browser task (with standing scope/method/checkout preamble and optional
    /// `[browser].sites`) or run `tau browser setup` to register Chrome DevTools MCP.
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Browser(Box<BrowserArgs>),
    /// A2A peer comms over Tailscale/HTTP (`list`, `ping`, `card`, `comment`, `status`, `delegate`)
    Peer {
        #[command(subcommand)]
        action: PeerAction,
    },
    /// Draft, zero-PII scrub, and file bug reports privately to a peer board or publicly to GitHub
    Report(Box<ReportArgs>),
    /// Pause background dispatch in tau.sqlite
    Pause,
    /// Resume background dispatch in tau.sqlite
    Resume,
    /// Print hub status from tau.sqlite
    Status,
}

#[derive(Debug, Args)]
struct InitArgs {
    /// Your numeric Telegram user ID (ask @userinfobot)
    #[arg(long)]
    telegram_user_id: Option<i64>,
    /// Starter workspace directory
    #[arg(long, default_value = "~/tau-workspaces/default")]
    workspace: PathBuf,
    /// Overwrite existing config/secrets/workspace files
    #[arg(long, default_value_t = false)]
    force: bool,
}

#[derive(Debug, Args)]
struct UsageArgs {
    /// Emit machine-readable UsageReport JSON
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Render a 2x Retina PNG usage card and write it to PATH
    #[arg(long, value_name = "PATH")]
    png: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Emit machine-readable JSON report
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Sync stale/missing managed workspace instruction blocks (GEMINI.md / CLAUDE.md) before auditing
    #[arg(long, default_value_t = false)]
    sync_docs: bool,
    /// Run opt-in live instruction-delivery probes against configured interactive backends
    #[arg(long, default_value_t = false)]
    probe_instructions: bool,
}

#[derive(Debug, Args)]
struct SyncDocsArgs {
    /// Restrict sync to a single profile name
    #[arg(long)]
    profile: Option<String>,
    /// Check what would change without writing any files
    #[arg(long, default_value_t = false)]
    dry_run: bool,
    /// Emit machine-readable JSON report
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct InsightsArgs {
    /// Lookback window in days
    #[arg(long, default_value_t = 30)]
    days: u32,
    /// Emit machine-readable JSON report
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct SelftestArgs {
    /// Restrict self-test to a single profile name
    #[arg(long)]
    profile: Option<String>,
    /// Show or evaluate weekly canary capability tour plans for secondary backends
    #[arg(long, default_value_t = false)]
    canary: bool,
    /// Emit machine-readable JSON report
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct TriggerArgs {
    #[arg(long)]
    profile: String,
    #[arg(long, default_value = "active_chat")]
    target: String,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value = "timer")]
    source: String,
    #[arg(long)]
    token_name: Option<String>,
    #[arg(long)]
    idempotency_key: Option<String>,
    /// Prefix for period-scoped idempotency key (requires `--idempotency-period`)
    #[arg(long)]
    idempotency_prefix: Option<String>,
    /// Idempotency period in hub timezone: daily | hourly | weekly
    #[arg(long)]
    idempotency_period: Option<String>,
    /// Optional inclusive expiry date (YYYY-MM-DD in hub timezone); exit 0 if past
    #[arg(long)]
    until: Option<String>,
    /// Optional deterministic gate shell command
    #[arg(long)]
    gate: Option<String>,
    /// Gate evaluation mode: exit-code | json-key-change | int-gt-zero
    #[arg(long, default_value = "exit-code")]
    gate_mode: String,
    /// Dot-separated JSON key path for `--gate-mode json-key-change`
    #[arg(long)]
    gate_json_key: Option<String>,
    /// Persistent gate state name in tau.sqlite for `--gate-mode json-key-change`
    #[arg(long)]
    gate_state: Option<String>,
    /// Block until the triggered turn finishes and print its response JSON
    #[arg(long, default_value_t = false)]
    wait: bool,
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    respect_quiet_hours: bool,
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    suppress_no_reply: bool,
    #[arg(long, default_value_t = false)]
    allow_fresh: bool,
    /// Escalate after N consecutive trigger errors (tracks streak in tau.sqlite hub_kv)
    #[arg(long)]
    on_consecutive_errors: Option<u32>,
    /// File ONE deduplicated `ready` card on board.sqlite when consecutive errors reach threshold
    #[arg(long, default_value_t = false)]
    file_card: bool,
    /// Optional override path to board.sqlite for `--file-card`
    #[arg(long)]
    board_db: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DelegateArgs {
    #[arg(long)]
    profile: String,
    #[arg(long)]
    prompt: String,
    #[arg(long)]
    workspace: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    /// Model for the chosen backend (validated against that backend's catalogue; see `tau models`)
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    chat_id: Option<i64>,
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    notify: bool,
    /// Optional shell verification command run in worker workspace after turn finishes (exit 0 = pass)
    #[arg(long = "verify")]
    verify_cmd: Option<String>,
    /// Optional acceptance criteria included in worker prompt and continuation nudges
    #[arg(long = "done-when")]
    done_when: Option<String>,
    /// Optional per-job max warm-session nudges override (capped at 3)
    #[arg(long = "max-nudges")]
    max_nudges: Option<u8>,
    /// Optional parent job_id when re-delegating a failed/stalled attempt
    #[arg(long = "retry-of")]
    retry_of: Option<String>,
    /// Optional cohort ID grouping parallel jobs into one combined orchestrator wake-up
    #[arg(long = "cohort")]
    cohort_id: Option<String>,
    /// Optional Kanban board card ID linked to this job (receives `--verify` proofs in `task_proofs`)
    #[arg(long = "card-id")]
    card_id: Option<String>,
    /// Poll `/jobs/{job_id}` until the background job finishes
    #[arg(long, default_value_t = false)]
    wait: bool,
    #[arg(long)]
    token_name: Option<String>,
    /// Optional env var name holding the Bearer token directly
    #[arg(long)]
    token_env: Option<String>,
}

#[derive(Debug, Args)]
struct ConsultArgs {
    #[arg(long)]
    profile: String,
    /// Backend to consult (defaults to the profile chain); quota errors fall back down the chain
    #[arg(long)]
    backend: Option<String>,
    /// Model for `--backend` (e.g. `gpt-6.3-astra` on codex)
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    prompt: String,
    /// Per-attempt timeout in seconds (default 300)
    #[arg(long = "timeout")]
    timeout_secs: Option<u64>,
    #[arg(long, default_value_t = false)]
    json: bool,
    #[arg(long)]
    token_name: Option<String>,
    #[arg(long)]
    token_env: Option<String>,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    #[arg(long)]
    backend: Option<String>,
    /// Case-insensitive filter (e.g. `astra`, `deepseek flash`)
    #[arg(long)]
    search: Option<String>,
    #[arg(long, default_value_t = false)]
    refresh: bool,
    #[arg(long, default_value_t = 40)]
    limit: usize,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct SendArgs {
    #[arg(long)]
    profile: String,
    #[arg(long, alias = "message")]
    text: String,
    #[arg(long)]
    chat_id: Option<i64>,
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    respect_quiet_hours: bool,
    #[arg(long)]
    idempotency_key: Option<String>,
    #[arg(long)]
    token_name: Option<String>,
}

#[derive(Debug, Args)]
struct SendMediaArgs {
    #[arg(long)]
    profile: String,
    /// Media kind: photo | document | video
    #[arg(long)]
    kind: String,
    #[arg(long)]
    path: PathBuf,
    #[arg(long)]
    caption: Option<String>,
    /// Optional JPEG thumbnail path (<= 200 KiB) when `--kind video`
    #[arg(long)]
    thumbnail: Option<PathBuf>,
    #[arg(long)]
    chat_id: Option<i64>,
    #[arg(long)]
    token_name: Option<String>,
}

#[derive(Debug, Args)]
struct WatchArgs {
    #[arg(long)]
    file: PathBuf,
    #[arg(long)]
    pattern: String,
    #[arg(long, default_value_t = false)]
    ignore_case: bool,
    #[arg(long, default_value_t = false)]
    from_start: bool,
    #[arg(long, default_value_t = 500)]
    poll_interval_ms: u64,
    #[arg(long)]
    profile: String,
    #[arg(long, default_value = "isolated")]
    target: String,
    #[arg(long, default_value = "New matched log event:\n{{line}}")]
    prompt_template: String,
    #[arg(long, default_value = "watch")]
    source: String,
    #[arg(long, default_value_t = false)]
    no_fence: bool,
    #[arg(long)]
    token_name: Option<String>,
}

#[derive(Debug, Args)]
struct SearchArgs {
    /// Search query text
    query: String,
    /// Override path to memory.sqlite database
    #[arg(long)]
    db: Option<PathBuf>,
    /// Filter by profile name
    #[arg(long)]
    profile: Option<String>,
    /// Filter by source: all | turn | workspace | board
    #[arg(long, default_value = "all")]
    source: String,
    /// Only include records updated within duration (e.g. 30d, 12h)
    #[arg(long)]
    since: Option<String>,
    /// Maximum number of hits to return
    #[arg(long, default_value_t = 8)]
    limit: usize,
    /// Emit machine-readable JSON
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct CiWatchArgs {
    /// GitHub repository (owner/repo); defaults to hub.update_repo or current gh repo
    #[arg(long)]
    repo: Option<String>,
    /// Specific GitHub Actions run ID (defaults to latest run on --branch)
    #[arg(long)]
    run_id: Option<String>,
    /// Branch filter when resolving the latest run
    #[arg(long)]
    branch: Option<String>,
    /// Poll interval in seconds while run is in progress (0 = single check)
    #[arg(long, default_value_t = 0)]
    poll_secs: u64,
    /// Maximum seconds to wait when polling
    #[arg(long, default_value_t = 900)]
    timeout_secs: u64,
    /// Emit machine-readable JSON verdict
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct ReviewArgs {
    #[command(subcommand)]
    action: Option<ReviewAction>,
    /// Profile name to review (required when no subcommand is given)
    #[arg(long)]
    profile: Option<String>,
    /// Optional focus topic for the review
    #[arg(long)]
    focus: Option<String>,
    /// Consolidate durable notes across MEMORY.md and recent daily logs
    #[arg(long, default_value_t = false)]
    consolidate: bool,
    /// Optional scoped HTTP token name
    #[arg(long)]
    token_name: Option<String>,
    /// Emit machine-readable JSON
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct UpdateArgs {
    /// GitHub repository (owner/repo) for Releases
    #[arg(long)]
    repo: Option<String>,
    /// Specific release tag to install (defaults to latest release)
    #[arg(long)]
    version: Option<String>,
    /// Build and install from a local tau source directory
    #[arg(long)]
    from_source: Option<PathBuf>,
    /// Install from a local prebuilt binary path
    #[arg(long)]
    from_binary: Option<PathBuf>,
    /// Expected SHA-256 hex digest (optional for --from-binary)
    #[arg(long)]
    sha256: Option<String>,
    /// Destination binary path (defaults to current executable)
    #[arg(long)]
    install_path: Option<PathBuf>,
    /// Override release target triple (e.g. aarch64-apple-darwin, aarch64-unknown-linux-gnu)
    #[arg(long)]
    target: Option<String>,
    /// Check for updates without installing or restarting
    #[arg(long, default_value_t = false)]
    check: bool,
    /// Force reinstall even if already at the target version
    #[arg(long, default_value_t = false)]
    force: bool,
    /// Skip restarting the background LaunchAgent / systemd user service
    #[arg(long, default_value_t = false)]
    no_restart: bool,
    /// Spawn a detached background restart after a 2s delay (safe when invoked by an agent inside tau).
    /// Enabled automatically when tau update detects it is running inside the tau service.
    #[arg(long, default_value_t = false)]
    detach_restart: bool,
    /// Never auto-switch to a detached restart, even when invoked from inside the tau service
    #[arg(long, default_value_t = false)]
    no_auto_detach: bool,
    /// Skip waiting for active background jobs to drain before restarting
    #[arg(long, default_value_t = false)]
    no_wait_jobs: bool,
    /// Maximum seconds to wait for active background jobs to drain before restarting anyway (default: hub.update_job_wait_secs or 600)
    #[arg(long)]
    wait_jobs_timeout: Option<u64>,
    /// Override service name (macOS LaunchAgent label or Linux systemd --user unit)
    #[arg(long)]
    service: Option<String>,
    /// macOS codesign identity (e.g. tau-local) to preserve TCC/Local Network grants across updates
    #[arg(long)]
    codesign_identity: Option<String>,
    /// Skip running `<new-binary> --config <path> check-config` before swapping
    #[arg(long, default_value_t = false)]
    skip_config_check: bool,
    /// Roll back to the previous `.tau.prev` binary alongside the installed binary (zero DB dependency)
    #[arg(long, default_value_t = false)]
    rollback: bool,
}

#[derive(Debug, Args)]
struct BrowserArgs {
    #[command(subcommand)]
    action: Option<BrowserAction>,
    #[arg(long, required = true)]
    profile: Option<String>,
    /// What to get done
    #[arg(long, required = true)]
    task: Option<String>,
    /// Target page URL
    #[arg(long)]
    url: Option<String>,
    /// Done condition
    #[arg(long)]
    done: Option<String>,
    /// Optional parent job_id when escalating a blocked job to `tau browser`
    #[arg(long = "retry-of")]
    retry_of: Option<String>,
    #[arg(long)]
    workspace: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    /// Model for the browser backend (validated against that backend's catalogue)
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    chat_id: Option<i64>,
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    notify: Option<bool>,
    /// Poll `/jobs/{job_id}` until the background job finishes
    #[arg(long, default_value_t = false)]
    wait: bool,
    #[arg(long)]
    token_name: Option<String>,
    /// Optional env var name holding the Bearer token directly
    #[arg(long)]
    token_env: Option<String>,
}

#[derive(Debug, Args)]
struct ReportArgs {
    /// Short single-line bug report title
    #[arg(long)]
    title: String,
    /// Observed behavior & concrete proof (inline text; mutually exclusive with --observed-file)
    #[arg(long)]
    observed: Option<String>,
    /// Read observed behavior & proof from a file
    #[arg(long)]
    observed_file: Option<PathBuf>,
    /// Optional minimal reproduction steps
    #[arg(long)]
    repro: Option<String>,
    /// Optional security or invariant impact summary
    #[arg(long)]
    impact: Option<String>,
    /// Optional unverified fix hypothesis (labeled for skeptical triage)
    #[arg(long)]
    hypothesis: Option<String>,
    /// Target GitHub repository (OWNER/REPO) for --github mode
    #[arg(long, default_value = DEFAULT_REPORT_REPO)]
    repo: String,
    /// Primary issue/card label (`bug` or `ux`, default: `bug`)
    #[arg(long, default_value = "bug")]
    label: String,
    /// Private fleet mode: file scrubbed report as an idempotent board card on a configured peer
    #[arg(long)]
    peer: Option<String>,
    /// Public OSS mode: check open issues, print scrubbed draft + pre-filled new-issue URL (requires --confirm to create)
    #[arg(long, default_value_t = false)]
    github: bool,
    /// Confirm public GitHub issue creation via `gh issue create` (only valid with --github; zero-PII verified)
    #[arg(long, default_value_t = false)]
    confirm: bool,
    /// Emit machine-readable JSON output
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum SkillsAction {
    /// Static read-only audit over workspace `.agents/skills/*/SKILL.md` (or `--dir <path>`)
    Audit {
        /// Optional explicit workspace or skills directory to scan
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional profile name filter (when scanning workspaces from config.toml)
        #[arg(long)]
        profile: Option<String>,
        /// Emit machine-readable JSON report
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum BrowserAction {
    /// Register Chrome DevTools MCP server with `agy mcp add`, pass `--local` to bootstrap the
    /// standalone local MLX Qwen browser harness, or pass `--ssh <target>` to install a remote SSH
    /// browser wrapper
    Setup {
        /// Bootstrap the local MLX Qwen browser harness instead of registering Chrome DevTools MCP
        #[arg(long, default_value_t = false, conflicts_with = "ssh")]
        local: bool,
        /// Install a remote SSH browser wrapper targeting `user@host` or an SSH config alias
        #[arg(long, conflicts_with = "local")]
        ssh: Option<String>,
        /// Remote browser executable path invoked over SSH (for `--ssh`)
        #[arg(long, default_value = DEFAULT_REMOTE_BROWSER_CMD)]
        remote_cmd: String,
        /// Backend name registered in config.toml (for `--ssh`)
        #[arg(long, default_value = DEFAULT_REMOTE_BROWSER_BACKEND_NAME)]
        backend_name: String,
        /// Chrome DevTools Protocol HTTP endpoint (e.g. http://127.0.0.1:9333; falls back to [browser].cdp_url)
        #[arg(long)]
        cdp_url: Option<String>,
        /// MCP server name in `agy` (ignored with --local or --ssh)
        #[arg(long, default_value = "chrome-devtools")]
        name: String,
        /// Pass `--background-new-pages` to chrome-devtools-mcp (ignored with --local or --ssh)
        #[arg(long, default_value_t = false)]
        background_new_pages: bool,
        /// Hugging Face MLX VLM model ID for `--local`
        #[arg(long, default_value = DEFAULT_LOCAL_BROWSER_MODEL)]
        model: String,
        /// Idle timeout in seconds before auto-unloading `mlx_vlm.server` (for `--local`)
        #[arg(long, default_value_t = DEFAULT_LOCAL_BROWSER_IDLE_TIMEOUT_SECS)]
        idle_timeout: u64,
        /// Optional 1Password vault name/ID filter for `list_1pw`/`fill_1pw` (for `--local`)
        #[arg(long)]
        op_vault: Option<String>,
        /// Also set `browser_backend` on `--profile` or default profile (for `--local` or `--ssh`)
        #[arg(long, default_value_t = false)]
        set_default: bool,
        /// Optional profile name when using `--set-default` with `--local` or `--ssh`
        #[arg(long)]
        profile: Option<String>,
        /// Pre-download the Hugging Face model into cache via the isolated venv (for `--local`)
        #[arg(long, default_value_t = false)]
        download: bool,
        /// Print the exact actions/commands without executing or modifying files
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

#[derive(Debug, Args)]
struct ApprovalArgs {
    #[command(subcommand)]
    action: ApprovalAction,
}

#[derive(Debug, Subcommand)]
enum ApprovalAction {
    /// Create an owner-only 1-tap Telegram approval card via localhost HTTP `POST /approvals`
    Create(Box<ApprovalCreateArgs>),
    /// List action approval cards via localhost HTTP `GET /approvals`
    List {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        status: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// Cancel a pending action approval card via localhost HTTP `POST /approvals/{id}/cancel`
    Cancel {
        approval_id: String,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
}

#[derive(Debug, Args)]
struct ApprovalCreateArgs {
    #[arg(long)]
    profile: String,
    #[arg(long)]
    handler: String,
    #[arg(long)]
    title: String,
    #[arg(long)]
    summary: String,
    #[arg(long)]
    payload_file: PathBuf,
    /// Action button in `mode:Label` format (repeat for multiple buttons)
    #[arg(long = "button", value_name = "MODE:LABEL", required = true)]
    buttons: Vec<String>,
    /// Card expiry TTL in seconds (default 86400 = 24h)
    #[arg(long, default_value_t = tau::approvals::DEFAULT_ACTION_APPROVAL_TTL_SECS)]
    ttl_secs: u64,
    #[arg(long)]
    chat_id: Option<i64>,
    #[arg(long, default_value_t = false)]
    json: bool,
    #[arg(long)]
    token_name: Option<String>,
    /// Optional env var name holding the Bearer token directly
    #[arg(long)]
    token_env: Option<String>,
}

#[derive(Debug, Subcommand)]
enum JobAction {
    /// Steer a running or queued background job mid-flight (`POST /jobs/{job_id}/steer`)
    Steer {
        /// Background job ID (e.g. `job-1a2b3c4d`)
        job_id: String,
        /// Steering instruction to inject into the worker's warm session
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// List active and recent background jobs (`GET /jobs`)
    List {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// Show details and output preview for one background job (`GET /jobs/{job_id}`)
    #[command(alias = "status")]
    Show {
        /// Background job ID (e.g. `job-1a2b3c4d`)
        job_id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// Cancel a running or queued background job (`POST /jobs/{job_id}/cancel`)
    Cancel {
        /// Background job ID (e.g. `job-1a2b3c4d`)
        job_id: String,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// Continue a completed/stopped background job on its saved warm `vendor_session_id` (`POST /jobs/{job_id}/continue`)
    Continue(Box<JobContinueArgs>),
}

#[derive(Debug, Args)]
struct JobContinueArgs {
    /// Completed/stopped background job ID (e.g. `job-1a2b3c4d`)
    job_id: String,
    /// Follow-up prompt to run on the saved warm vendor session
    #[arg(long)]
    prompt: String,
    #[arg(long = "verify")]
    verify_cmd: Option<String>,
    #[arg(long = "done-when")]
    done_when: Option<String>,
    #[arg(long = "max-nudges")]
    max_nudges: Option<u8>,
    #[arg(long = "cohort")]
    cohort_id: Option<String>,
    #[arg(long)]
    token_name: Option<String>,
    /// Optional env var name holding the Bearer token directly
    #[arg(long)]
    token_env: Option<String>,
}

#[derive(Debug, Subcommand)]
enum PeerAction {
    /// List configured A2A peer hubs (URL, default profile, token load status — never prints secrets)
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Check liveness & round-trip latency against a peer hub's `/health` endpoint
    Ping {
        peer: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// File a durable Stigmergy board card on a remote peer hub (`POST /board/cards`)
    Card(Box<PeerCardArgs>),
    /// Append a durable peer-tagged comment to a remote board card (`POST /board/cards/{id}/comments`)
    Comment {
        peer: String,
        card_id: String,
        #[arg(long)]
        body: String,
        #[arg(long)]
        author: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Fetch remote board card status, metadata, and latest comments (`GET /board/cards/{id}`)
    Status {
        peer: String,
        card_id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Delegate a background job to a remote peer hub (`POST /delegate`, optional `--wait`)
    Delegate(Box<PeerDelegateArgs>),
}

#[derive(Debug, Args)]
struct PeerCardArgs {
    peer: String,
    #[arg(long)]
    title: String,
    #[arg(long, aliases = ["notes", "description"])]
    body: Option<String>,
    /// Priority: low | normal | high | urgent
    #[arg(long)]
    priority: Option<String>,
    /// Optional initial board status (defaults to ready, or scheduled if --wake-at is set)
    #[arg(long)]
    status: Option<String>,
    #[arg(long)]
    owner: Option<String>,
    #[arg(long = "label")]
    labels: Vec<String>,
    #[arg(long)]
    reply_to_peer: Option<String>,
    #[arg(long)]
    reply_to_card_id: Option<String>,
    /// Optional wake/schedule timestamp (Unix seconds, RFC3339, or YYYY-MM-DD)
    #[arg(long)]
    wake_at: Option<String>,
    #[arg(long)]
    idempotency_key: Option<String>,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct PeerDelegateArgs {
    peer: String,
    #[arg(long)]
    prompt: String,
    /// Target profile on the remote peer hub (defaults to peer's `default_profile`)
    #[arg(long)]
    profile: Option<String>,
    #[arg(long)]
    workspace: Option<String>,
    #[arg(long)]
    backend: Option<String>,
    /// Model for `--backend` on the remote hub (passed through to its `POST /delegate`)
    #[arg(long)]
    model: Option<String>,
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = ArgAction::Set
    )]
    notify: bool,
    /// Poll `GET /jobs/{job_id}` on the remote peer until the job finishes
    #[arg(long, default_value_t = false)]
    wait: bool,
    /// Optional local profile to associate with local `background_jobs` tracking
    #[arg(long = "local-profile")]
    local_profile: Option<String>,
    /// Optional cohort ID grouping this remote peer job with sibling jobs
    #[arg(long = "cohort")]
    cohort_id: Option<String>,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum IntentAction {
    /// Add a standing intent (0-LLM FTS5 prospective reminder)
    Add {
        /// Profile scope (default `*` matches all profiles)
        #[arg(long, default_value = "*")]
        profile: String,
        /// Keywords / topic phrase matched via FTS5 against incoming user messages
        #[arg(long)]
        trigger: String,
        /// Actionable reminder note surfaced inside `<standing_intents>` when matched
        #[arg(long)]
        note: String,
        /// Optional explicit ID slug (auto-generated if omitted)
        #[arg(long)]
        id: Option<String>,
        /// Maximum times this intent may fire (0 = unlimited; default 3)
        #[arg(long, default_value_t = STANDING_INTENT_DEFAULT_MAX_FIRES)]
        max_fires: u32,
        /// Minimum seconds between repeated fires (default 86400 = 24h)
        #[arg(long, default_value_t = STANDING_INTENT_DEFAULT_COOLDOWN_SECS)]
        cooldown_secs: i64,
        /// Expiration window in days (0 = never expires; default 90)
        #[arg(long, default_value_t = STANDING_INTENT_DEFAULT_TTL_DAYS)]
        ttl_days: i64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List standing intents
    List {
        /// Optional profile filter
        #[arg(long)]
        profile: Option<String>,
        /// Include expired, exhausted, or disabled intents
        #[arg(long, default_value_t = false)]
        all: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Remove a standing intent by ID
    Remove {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ScheduleAction {
    /// Add or update a built-in cron/interval schedule
    Add(Box<ScheduleAddArgs>),
    /// List configured built-in schedules
    List {
        #[arg(long)]
        profile: Option<String>,
        /// Include disabled schedules
        #[arg(long, default_value_t = false)]
        all: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Enable a schedule and compute its next future tick
    Enable {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Disable a schedule without deleting it
    Disable {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Permanently remove a schedule by ID
    Remove {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Trigger a schedule immediately on the running daemon (`POST /schedules/run`)
    RunNow {
        id: String,
        #[arg(long)]
        token_name: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Mute repeated failure alerts for a schedule for N hours (default 24h)
    Ack {
        id: String,
        #[arg(long, default_value_t = 24)]
        hours: u64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct ScheduleAddArgs {
    /// Target profile name
    #[arg(long)]
    profile: String,
    /// Cron expression (e.g. `0 17 * * 0`, `@daily`, `@weekly`, or `@every 30m`)
    #[arg(long)]
    cron: String,
    /// User-voice prompt to execute when due
    #[arg(long)]
    prompt: String,
    /// Optional explicit schedule ID (auto-generated if omitted)
    #[arg(long)]
    id: Option<String>,
    /// Execution target: isolated | active_chat
    #[arg(long, default_value = "isolated")]
    target: String,
    /// Optional IANA timezone override (e.g. America/Chicago; defaults to hub.timezone)
    #[arg(long)]
    tz: Option<String>,
    /// Create schedule in disabled state
    #[arg(long, default_value_t = false)]
    disabled: bool,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum KvAction {
    /// Get a value from the namespace (exits non-zero if missing)
    Get {
        key: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Set a key/value in the namespace
    Set {
        key: String,
        value: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Delete a key from the namespace
    Del {
        key: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List all keys and values in the namespace
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum BoardAction {
    /// Create a new task card
    Create(Box<BoardCreateArgs>),
    /// List task cards with optional status/assignee/label filters
    List(Box<BoardListArgs>),
    /// Show full details of a task card
    Show {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Atomically claim a ready card with a lease
    Claim(Box<BoardClaimArgs>),
    /// Mark a card done (enforces require-proof and promotes unblocked children)
    Complete(Box<BoardCompleteArgs>),
    /// Append a comment to a card
    Comment(Box<BoardCommentArgs>),
    /// Add or remove labels on a card
    Label(Box<BoardLabelArgs>),
    /// Reschedule a card to a new timestamp (RFC3339, Unix seconds, or YYYY-MM-DD)
    Redate(Box<BoardRedateArgs>),
    /// Move a blocked or triage card back to ready (or todo if parents unfinished)
    Unblock(Box<BoardUnblockArgs>),
    /// Explicitly record owner approval for a card (required for untrusted:* cards; local owner CLI only)
    Approve(Box<BoardApproveArgs>),
    /// Record an answer comment on a card and unblock it
    Answer(Box<BoardAnswerArgs>),
    /// Quarantine an untrusted or suspicious card for owner approval
    Quarantine(Box<BoardQuarantineArgs>),
    /// Release all running leases held by a worker prefix back to ready
    Release {
        #[arg(long)]
        worker: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Promote due scheduled cards to ready
    WakeDue {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Reap expired running leases
    ReapExpired {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print task counts grouped by status
    Stats {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// 0-LLM deterministic board health audit (anomalies & total_issues)
    Health {
        #[arg(long, default_value_t = false)]
        json: bool,
        /// Print only the integer `total_issues` count (convenient for `--gate-mode int-gt-zero`)
        #[arg(long, default_value_t = false)]
        count: bool,
    },
    /// Idempotently import cards from a legacy SQLite kanban DB
    ImportHermes(Box<BoardImportHermesArgs>),
}

#[derive(Debug, Args)]
struct BoardCreateArgs {
    #[arg(long)]
    title: String,
    #[arg(long)]
    id: Option<String>,
    #[arg(long, aliases = ["body", "description"], default_value = "")]
    notes: String,
    #[arg(long, default_value = "")]
    assignee: String,
    #[arg(long, default_value = "normal")]
    priority: String,
    #[arg(long)]
    origin: Option<String>,
    #[arg(long = "label")]
    labels: Vec<String>,
    #[arg(long = "parent")]
    parents: Vec<String>,
    /// Schedule card for a future time (RFC3339, Unix seconds, or YYYY-MM-DD)
    #[arg(long, aliases = ["scheduled-at", "scheduled_at"])]
    schedule: Option<String>,
    /// Optional deadline (RFC3339, Unix seconds, or YYYY-MM-DD)
    #[arg(long, aliases = ["deadline-at", "deadline_at"])]
    deadline: Option<String>,
    #[arg(long)]
    idempotency_key: Option<String>,
    #[arg(long)]
    status: Option<String>,
    /// Optional shell verification command whose result is recorded in `task_proofs`
    #[arg(long = "verify")]
    verify_cmd: Option<String>,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardListArgs {
    #[arg(long)]
    status: Option<String>,
    #[arg(long)]
    assignee: Option<String>,
    #[arg(long)]
    label: Option<String>,
    /// Optional maximum number of cards to return
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long, default_value_t = false)]
    json: bool,
    #[arg(long, default_value_t = false)]
    exit_nonzero_if_empty: bool,
}

#[derive(Debug, Args)]
struct BoardClaimArgs {
    id: String,
    #[arg(long)]
    worker: String,
    #[arg(long, default_value_t = 1800)]
    lease_secs: u64,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardCompleteArgs {
    id: String,
    #[arg(long)]
    proof: Option<String>,
    #[arg(long, aliases = ["note", "notes"])]
    summary: Option<String>,
    #[arg(long, default_value = "cli")]
    actor: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardCommentArgs {
    id: String,
    text: String,
    #[arg(long, alias = "actor", default_value = "cli")]
    author: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardLabelArgs {
    id: String,
    #[arg(long = "add")]
    add: Vec<String>,
    #[arg(long = "rm")]
    rm: Vec<String>,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardRedateArgs {
    id: String,
    #[arg(long)]
    at: String,
    #[arg(long, default_value = "cli")]
    actor: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardUnblockArgs {
    id: String,
    #[arg(long, default_value = "cli")]
    actor: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardApproveArgs {
    id: String,
    #[arg(long)]
    note: Option<String>,
    #[arg(long, default_value = "owner:cli")]
    actor: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardAnswerArgs {
    id: String,
    text: String,
    #[arg(long, alias = "author", default_value = "cli")]
    actor: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardQuarantineArgs {
    id: String,
    #[arg(long)]
    reason: String,
    #[arg(long, default_value = "needs-approval")]
    label: String,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct BoardImportHermesArgs {
    #[arg(long)]
    kanban_db: PathBuf,
    #[arg(long)]
    meta_db: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum HealAction {
    /// Show effective self-heal mode, kill switch, daily budget, and pending approval cards
    Status {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Immediately engage self-heal kill switch (`mode = "off"` in hub_kv)
    Off {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Clear self-heal kill switch and resume configured `[self_heal].mode`
    On {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Trigger an on-demand self-heal fix attempt for an eligible card immediately (`POST /heal/run`)
    Run {
        /// Board card ID to attempt fixing immediately
        card_id: String,
        /// Optional scoped HTTP token name
        #[arg(long)]
        token_name: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Revert the recorded squash/merge commit for a self-heal card (`git revert`, owner-only)
    Revert {
        /// Board card ID whose self-heal squash commit should be reverted
        card_id: String,
        /// Optional override path to the tau git repository
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ReviewAction {
    /// Show self-review counters, recent review ledger entries, and pending rule proposals
    Status {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Roll back a workspace to its pre-review snapshot for a given review ID
    Rollback {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum MemoryAction {
    /// Full-text search across workspace notes, turns, and board cards (dual FTS5 + decay + MMR)
    Search(Box<MemorySearchArgs>),
    /// Incrementally reindex workspace Markdown files and optional board.sqlite
    Reindex {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Safe bounded line-range reader for workspace Markdown files
    Get {
        path: PathBuf,
        #[arg(long, default_value_t = 1)]
        from: usize,
        #[arg(long, default_value_t = 80)]
        lines: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Atomically replace an outdated fact and archive the old version to memory-archive/superseded.md
    Supersede {
        file: PathBuf,
        #[arg(long)]
        old: String,
        #[arg(long)]
        new: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Sweep expired `<!-- expires: YYYY-MM-DD -->` lines into memory-archive/expired.md
    Expire {
        workspace: PathBuf,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show memory index doc counts and workspace file byte/word budgets
    Stats {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Prune non-evergreen turn records older than a duration (e.g. 180d)
    Prune {
        #[arg(long)]
        older_than: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct MemorySearchArgs {
    query: String,
    #[arg(long)]
    profile: Option<String>,
    #[arg(long, default_value = "all")]
    source: String,
    #[arg(long)]
    since: Option<String>,
    #[arg(long, default_value_t = 8)]
    limit: usize,
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tau::selfcheck::register_cli_validator(validate_tau_command_argv);
    let mut cli = Cli::parse();

    if let Commands::Init(args) = cli.command {
        let InitArgs {
            telegram_user_id,
            workspace,
            force,
        } = *args;
        let summary = run_init(&InitOptions {
            config_path: cli.config,
            workspace_dir: workspace,
            telegram_user_id,
            force,
            gemini_dir: None,
        })?;

        println!("Initialized tau!\n");
        println!("Detected agent CLIs:");
        println!(
            "  agy:    {}",
            summary
                .detected_agy
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found (default template written)".to_string())
        );
        println!(
            "  claude: {}",
            summary
                .detected_claude
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".to_string())
        );
        println!(
            "  codex:  {}",
            summary
                .detected_codex
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".to_string())
        );
        println!("  primary_backend: {}\n", summary.primary_backend);

        println!("Created:");
        for p in &summary.created_files {
            println!("  {}", p.display());
        }
        if !summary.kept_files.is_empty() {
            println!("Kept existing (use --force to overwrite):");
            for p in &summary.kept_files {
                println!("  {}", p.display());
            }
        }
        if !summary.synced_agy_settings.is_empty() {
            println!("Synced managed agy permission profiles:");
            for p in &summary.synced_agy_settings {
                println!("  {}", p.display());
            }
        }
        if !summary.synced_workspace_docs.is_empty() {
            println!("Synced managed workspace instruction docs:");
            for p in &summary.synced_workspace_docs {
                println!("  {}", p.display());
            }
        }
        if !summary.synced_builtin_skills.is_empty() {
            println!("Synced built-in Tau skills:");
            for p in &summary.synced_builtin_skills {
                println!("  {}", p.display());
            }
        }
        let shorts_dir =
            skill_dir_for_workspace(&summary.workspace_dir, SHORT_BRIEF_VIDEO_SKILL_NAME);
        if let Some(warning) = summary.shorts_prereqs.warning_line() {
            println!("Warning: {warning}");
        } else if !summary.shorts_venv_ready {
            if let Some(ref uv_path) = summary.shorts_prereqs.uv_path {
                match try_prewarm_skill_venv(&shorts_dir, uv_path) {
                    Ok(true) => {
                        println!(
                            "Pre-warmed built-in skill environment: {}",
                            shorts_dir.join(".venv").display()
                        );
                    }
                    Ok(false) | Err(_) => {
                        println!(
                            "Note: initialize short-brief-video environment with: {}",
                            venv_setup_command(&shorts_dir)
                        );
                    }
                }
            }
        }

        println!("\nNext steps:");
        println!(
            "  1. Add your Telegram bot token (from @BotFather) to {}",
            summary.secrets_path.display()
        );
        if telegram_user_id.is_none() {
            println!(
                "  2. Set `allowed_telegram_user_ids` and `default_chat_id` in {}",
                summary.config_path.display()
            );
            println!("  3. Run: tau check-config && tau run");
        } else {
            println!("  2. Run: tau check-config && tau run");
        }
        return Ok(());
    }

    // Handle `tau board` before loading config so `--db <PATH>` works standalone.
    if let Commands::Board { db, action } = cli.command {
        let board_db_path = resolve_board_db_path(db, &cli.config)?;
        return run_board_command(&board_db_path, &cli.config, action).await;
    }

    // Handle `tau kv` before strict config loading so `--db <PATH>` works standalone.
    if let Commands::Kv { db, ns, action } = cli.command {
        let state_db_path = resolve_state_db_path(db, &cli.config)?;
        return run_kv_command(&state_db_path, &ns, action).await;
    }

    // Handle `tau intent` before strict config loading so `--db <PATH>` works standalone.
    if let Commands::Intent { db, action } = cli.command {
        let state_db_path = resolve_state_db_path(db, &cli.config)?;
        return run_intent_command(&state_db_path, action).await;
    }

    // Handle `tau schedule` before strict config loading so `--db <PATH>` works standalone
    // (only `run-now` needs config to contact the running daemon's HTTP endpoint).
    if let Commands::Schedule { db, action } = cli.command {
        let state_db_path = resolve_state_db_path(db, &cli.config)?;
        return run_schedule_command(&state_db_path, &cli.config, action).await;
    }

    // Handle `tau browser setup` before strict config loading so `--cdp-url` works standalone.
    if let Commands::Browser(ref mut args) = cli.command {
        if let Some(action) = args.action.take() {
            return run_browser_command(&cli.config, action).await;
        }
    }

    // Handle `tau skills` before strict config loading so `--dir <PATH>` works standalone.
    if let Commands::Skills { action } = cli.command {
        return run_skills_command(&cli.config, action);
    }

    // Handle `tau report` before strict config loading so draft / `--github` modes work standalone
    // (only `--peer <name>` requires loading config.toml to resolve peer URL + token).
    if let Commands::Report(args) = cli.command {
        let ReportArgs {
            title,
            observed,
            observed_file,
            repro,
            impact,
            hypothesis,
            repo,
            label,
            peer,
            github,
            confirm,
            json: as_json,
        } = *args;
        return run_report_command(
            &cli.config,
            title,
            observed,
            observed_file,
            repro,
            impact,
            hypothesis,
            repo,
            label,
            peer,
            github,
            confirm,
            as_json,
        )
        .await;
    }

    // Handle `tau doctor` with best-effort config load so broken configs produce a clean FAIL audit.
    if let Commands::Doctor(args) = cli.command {
        let DoctorArgs {
            json: as_json,
            sync_docs,
            probe_instructions,
        } = *args;
        if sync_docs {
            if let Ok(expanded) = expand_tilde(&cli.config) {
                if let Ok(cfg) = ResolvedConfig::load(&expanded) {
                    let sync_report = sync_all_workspace_docs(&cfg, None, false);
                    let skill_report = sync_all_builtin_skills(&cfg, None, false);
                    if !as_json {
                        println!("{}\n", sync_report.format_human());
                        println!("{}\n", skill_report.format_human());
                    }
                }
            }
        }
        let report = run_doctor_with_options(&cli.config, probe_instructions).await;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!("{}", format_doctor_report(&report));
        }
        if !report.ok {
            std::process::exit(1);
        }
        return Ok(());
    }

    // Handle `tau memory` & `tau search` before strict config loading so standalone workspace
    // hygiene commands (`get`, `supersede`, `expire`) and `--db <PATH>` work everywhere.
    if let Commands::Memory { db, action } = cli.command {
        return run_memory_command(db, &cli.config, action);
    }
    if let Commands::Search(args) = cli.command {
        let SearchArgs {
            query,
            db,
            profile,
            source,
            since,
            limit,
            json,
        } = *args;
        return run_memory_command(
            db,
            &cli.config,
            MemoryAction::Search(Box::new(MemorySearchArgs {
                query,
                profile,
                source,
                since,
                limit,
                json,
            })),
        );
    }

    // Handle `tau update` before strict config loading so updates work before `tau init` or during config migrations.
    if let Commands::Update(args) = cli.command {
        let UpdateArgs {
            repo,
            version,
            from_source,
            from_binary,
            sha256,
            install_path,
            target,
            check,
            force,
            no_restart,
            detach_restart,
            no_auto_detach,
            no_wait_jobs,
            wait_jobs_timeout,
            service,
            codesign_identity,
            skip_config_check,
            rollback,
        } = *args;
        if rollback {
            if repo.is_some()
                || version.is_some()
                || from_source.is_some()
                || from_binary.is_some()
                || sha256.is_some()
                || target.is_some()
                || check
                || force
            {
                bail!(
                    "--rollback cannot be combined with --repo, --version, --from-source, --from-binary, --sha256, --target, --check, or --force"
                );
            }
            let outcome = run_rollback(&RollbackOptions {
                config_path: cli.config,
                install_path,
                no_restart,
                detach_restart,
                no_auto_detach,
                service,
            })
            .await?;
            println!(
                "Rolled back tau: {} -> {}",
                outcome.current_version, outcome.restored_version
            );
            println!("  installed: {}", outcome.install_path.display());
            println!("  from:      {}", outcome.backup_path.display());
            if let Some(ref digest) = outcome.restored_sha256 {
                println!("  sha256:    {digest}");
            }
            if let Some(ref svc) = outcome.service_action {
                println!("  service:   {svc}");
            }
            return Ok(());
        }
        let opts = UpdateOptions {
            config_path: cli.config,
            repo,
            version,
            from_source,
            from_binary,
            sha256,
            install_path,
            target,
            check,
            force,
            no_restart,
            detach_restart,
            no_auto_detach,
            no_wait_jobs,
            wait_jobs_timeout_secs: wait_jobs_timeout,
            service,
            codesign_identity,
            skip_config_check,
        };
        let outcome = run_update(&opts).await?;
        match outcome.status {
            UpdateStatus::CheckUpdateAvailable => {
                println!(
                    "Update available: {} -> {} (source: {}{})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc,
                    outcome
                        .asset_name
                        .as_deref()
                        .map(|a| format!(", asset: {a}"))
                        .unwrap_or_default()
                );
            }
            UpdateStatus::CheckUpToDate | UpdateStatus::UpToDate => {
                println!(
                    "tau is already up to date ({} >= {}, source: {})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc
                );
            }
            UpdateStatus::Updated => {
                println!(
                    "Updated tau: {} -> {} (source: {})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc
                );
                if let Some(ref path) = outcome.install_path {
                    println!("  installed: {}", path.display());
                }
                if let Some(ref backup) = outcome.backup_path {
                    println!("  backup:    {}", backup.display());
                }
                if let Some(ref digest) = outcome.sha256 {
                    println!("  sha256:    {digest}");
                }
                if let Some(ref svc) = outcome.service_action {
                    println!("  service:   {svc}");
                }
                if let Some(ref skills_note) = outcome.builtin_skills_synced {
                    println!("  skills:    {skills_note}");
                }
                if let Some(ref warn_line) = outcome.builtin_skills_warning {
                    println!("  warning:   {warn_line}");
                }
            }
        }
        return Ok(());
    }

    // Seamless first-boot migration after upgrading from v0.6.6 (before strict config parsing).
    if matches!(cli.command, Commands::Run) {
        if let Ok(expanded_cfg) = expand_tilde(&cli.config) {
            if expanded_cfg.is_file()
                && std::fs::read_to_string(&expanded_cfg)
                    .is_ok_and(|raw| raw.contains("solveit_backend"))
            {
                match migrate_legacy_profile_keys(&expanded_cfg) {
                    Ok(true) => eprintln!(
                        "migrated legacy profile keys in {} (backup written)",
                        expanded_cfg.display()
                    ),
                    Ok(false) => {}
                    Err(err) => eprintln!(
                        "warning: failed to migrate legacy profile keys in {}: {err}",
                        expanded_cfg.display()
                    ),
                }
            }
        }
    }

    let cfg = ResolvedConfig::load(&cli.config)?;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(&cfg.raw.hub.log_level)),
        )
        .init();

    // Remember the daemon's config path so Telegram `/update` can run the staged binary's
    // pre-swap `check-config` against the same file.
    set_daemon_config_path(cli.config.clone());

    match cli.command {
        Commands::CheckConfig => {
            let update_source = match cfg.raw.hub.update_source.as_deref().map(str::trim) {
                Some(raw) if !raw.is_empty() => Some(validate_update_source_dir(raw)?),
                _ => None,
            };
            let enabled_profiles: Vec<&String> = cfg
                .raw
                .profiles
                .iter()
                .filter(|(_, p)| p.enabled)
                .map(|(k, _)| k)
                .collect();
            let kanban_mode = cfg
                .raw
                .kanban
                .as_ref()
                .map(|k| format!("{:?}", k.mode))
                .unwrap_or_else(|| "Off".to_string());
            let managed_plans = collect_managed_plans(&cfg, None, None)?;
            let agy_summary: Vec<String> = managed_plans
                .iter()
                .map(|p| {
                    let role = if p.is_worker { "[worker]" } else { "" };
                    format!(
                        "{}/{}{}:{:?}({})",
                        p.profile_name, p.backend_id, role, p.mode, p.cli_dir_name
                    )
                })
                .collect();
            println!(
                "OK: hub='{}' backends={} enabled_profiles={:?} agy_permissions={:?} kanban={} state_db={}",
                cfg.raw.hub.name,
                cfg.raw.backends.len(),
                enabled_profiles,
                agy_summary,
                kanban_mode,
                cfg.state_db_path.display()
            );
            if let Some(dir) = update_source {
                println!("OK: hub.update_source={}", dir.display());
            }
            Ok(())
        }
        Commands::Usage(args) => {
            let UsageArgs { json: as_json, png } = *args;
            let db = Db::open(&cfg.state_db_path)?;
            let report = collect_usage_report(&cfg, &db).await;
            if let Some(png_path) = png {
                let report_clone = report.clone();
                let bytes = tokio::task::spawn_blocking(move || render_usage_card_png(&report_clone))
                    .await
                    .context("usage card render task failed")??;
                if let Some(parent) = png_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                }
                tokio::fs::write(&png_path, &bytes)
                    .await
                    .with_context(|| format!("failed to write PNG to {}", png_path.display()))?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "Wrote usage card PNG ({} bytes) to {}",
                        bytes.len(),
                        png_path.display()
                    );
                }
            } else if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_usage_telegram(&report));
            }
            Ok(())
        }
        Commands::Trigger(args) => {
            let TriggerArgs {
                profile,
                target,
                mut prompt,
                source,
                token_name,
                idempotency_key,
                idempotency_prefix,
                idempotency_period,
                until,
                gate,
                gate_mode,
                gate_json_key,
                gate_state,
                wait,
                respect_quiet_hours,
                suppress_no_reply,
                allow_fresh,
                on_consecutive_errors,
                file_card,
                board_db,
            } = *args;
            let tz = parse_hub_tz(&cfg.raw.hub.timezone)?;
            let now_utc = Utc::now();

            if let Some(ref until_raw) = until {
                if is_past_until_date(until_raw, tz, now_utc)? {
                    info!(until = %until_raw, "skipped trigger past --until date");
                    return Ok(());
                }
            }

            let streak_job_key = idempotency_prefix
                .as_deref()
                .or(idempotency_key.as_deref())
                .or(gate_state.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{profile}:{source}"));

            let effective_idempotency_key = match idempotency_key {
                Some(explicit) => Some(explicit),
                None => match (idempotency_prefix.as_deref(), idempotency_period.as_deref()) {
                    (Some(prefix), Some(period)) => {
                        Some(compute_period_idempotency_key(prefix, period, tz, now_utc)?)
                    }
                    (None, None) => None,
                    _ => bail!(
                        "--idempotency-prefix and --idempotency-period must be specified together"
                    ),
                },
            };

            let mut pending_gate_update: Option<(Db, String, String)> = None;
            if let Some(ref gate_cmd) = gate {
                if !gate_cmd.trim().is_empty() {
                    let out = StdCommand::new("/bin/sh")
                        .arg("-c")
                        .arg(gate_cmd)
                        .output()
                        .with_context(|| format!("failed executing gate command '{gate_cmd}'"))?;
                    let gate_stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();

                    match gate_mode.trim().to_ascii_lowercase().as_str() {
                        "exit-code" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (exit-code)"
                                );
                                return Ok(());
                            }
                        }
                        "int-gt-zero" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (int-gt-zero non-zero exit)"
                                );
                                return Ok(());
                            }
                            let parsed = parse_int_gt_zero_gate_value(
                                &gate_stdout,
                                gate_json_key.as_deref(),
                            );
                            if parsed <= 0 {
                                info!(
                                    gate = %gate_cmd,
                                    value = parsed,
                                    "skipped trigger by gate command (int-gt-zero <= 0)"
                                );
                                return Ok(());
                            }
                        }
                        "json-key-change" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (json-key-change non-zero exit)"
                                );
                                return Ok(());
                            }
                            let state_name = gate_state
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .context("--gate-state is required for --gate-mode json-key-change")?
                                .to_string();

                            let extracted = match gate_json_key
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                Some(key_path) => {
                                    let val: serde_json::Value =
                                        serde_json::from_str(&gate_stdout).with_context(|| {
                                            "gate stdout is not valid JSON for --gate-mode json-key-change"
                                        })?;
                                    extract_json_dot_path(&val, key_path)?
                                }
                                None => gate_stdout.clone(),
                            };

                            let db = Db::open(&cfg.state_db_path)?;
                            let prev = db.get_gate_state(state_name.clone()).await?;
                            if prev.as_deref() == Some(extracted.as_str()) {
                                info!(
                                    gate_state = %state_name,
                                    "skipped trigger: gate value unchanged"
                                );
                                return Ok(());
                            }
                            pending_gate_update = Some((db, state_name, extracted));
                        }
                        other => {
                            bail!(
                                "invalid --gate-mode '{other}' (expected exit-code|json-key-change|int-gt-zero)"
                            );
                        }
                    }

                    if prompt.contains("{{gate_output}}") {
                        prompt = prompt.replace("{{gate_output}}", &gate_stdout);
                    }
                }
            }

            let dispatch_result: Result<String> = async {
                let (bind, secret) = resolve_scoped_token(
                    &cfg,
                    token_name.as_deref(),
                    &profile,
                    Some(&target),
                    !respect_quiet_hours,
                )?;

                let url = format!("http://{bind}/trigger");
                let body = json!({
                    "profile": profile,
                    "target": target,
                    "prompt": prompt,
                    "source": source,
                    "idempotency_key": effective_idempotency_key,
                    "respect_quiet_hours": respect_quiet_hours,
                    "suppress_no_reply": suppress_no_reply,
                    "allow_fresh": allow_fresh,
                    "wait": wait,
                });
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .json(&body)
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("trigger failed ({status}): {text}");
                }
                Ok(text)
            }
            .await;

            match dispatch_result {
                Ok(text) => {
                    if let Some((db, state_name, val)) = pending_gate_update {
                        db.set_gate_state(state_name, val).await?;
                    }
                    if let Some(threshold) = on_consecutive_errors {
                        if let Ok(db) = Db::open(&cfg.state_db_path) {
                            let board_path = resolve_board_db_path(board_db, &cli.config)?;
                            let _ = record_trigger_outcome_and_escalate(
                                &db,
                                &board_path,
                                &streak_job_key,
                                &profile,
                                &source,
                                true,
                                None,
                                threshold,
                                file_card,
                            )
                            .await;
                        }
                    }
                    println!("{text}");
                    Ok(())
                }
                Err(err) => {
                    if let Some(threshold) = on_consecutive_errors {
                        if let Ok(db) = Db::open(&cfg.state_db_path) {
                            if let Ok(board_path) = resolve_board_db_path(board_db, &cli.config) {
                                let err_msg = err.to_string();
                                match record_trigger_outcome_and_escalate(
                                    &db,
                                    &board_path,
                                    &streak_job_key,
                                    &profile,
                                    &source,
                                    false,
                                    Some(&err_msg),
                                    threshold,
                                    file_card,
                                )
                                .await
                                {
                                    Ok(outcome) => {
                                        if let Some(cid) = outcome.filed_card_id {
                                            warn!(
                                                job_key = %streak_job_key,
                                                streak = outcome.streak,
                                                card_id = %cid,
                                                "filed fault-escalation board card"
                                            );
                                        }
                                    }
                                    Err(esc_err) => {
                                        warn!(error = %esc_err, "fault-escalation tracking failed");
                                    }
                                }
                            }
                        }
                    }
                    Err(err)
                }
            }
        }
        Commands::Delegate(args) => {
            let DelegateArgs {
                profile,
                prompt,
                workspace,
                backend,
                model,
                chat_id,
                notify,
                verify_cmd,
                done_when,
                max_nudges,
                retry_of,
                cohort_id,
                card_id,
                wait,
                token_name,
                token_env,
            } = *args;
            let backend_pinned = backend.is_some();
            run_delegate(
                &cfg,
                DelegateCall {
                    profile,
                    prompt,
                    workspace,
                    backend,
                    backend_pinned,
                    model,
                    chat_id,
                    notify,
                    verify_cmd,
                    done_when,
                    max_nudges,
                    retry_of,
                    cohort_id,
                    card_id,
                    wait,
                    token_name,
                    token_env,
                },
            )
            .await
        }
        Commands::Browser(args) => {
            let BrowserArgs {
                action,
                profile,
                task,
                url,
                done,
                retry_of,
                workspace,
                backend,
                model,
                chat_id,
                notify,
                wait,
                token_name,
                token_env,
            } = *args;
            if action.is_some() {
                unreachable!();
            }
            let profile = profile.context("--profile is required for `tau browser --task`")?;
            let task = task.context("--task is required for `tau browser` (or use `tau browser setup ...`)")?;
            let sites = configured_browser_sites(&cfg.raw);
            let prompt = build_browser_prompt(&task, url.as_deref(), done.as_deref(), &sites);
            let backend_pinned = backend.is_some();
            let backend = backend.or_else(|| default_browser_backend(&cfg.raw, &profile));
            run_delegate(
                &cfg,
                DelegateCall {
                    profile,
                    prompt,
                    workspace,
                    backend,
                    backend_pinned,
                    model,
                    chat_id,
                    notify: notify.unwrap_or(true),
                    verify_cmd: None,
                    done_when: done,
                    max_nudges: None,
                    retry_of,
                    cohort_id: None,
                    card_id: None,
                    wait,
                    token_name,
                    token_env,
                },
            )
            .await
        }
        Commands::Consult(args) => {
            let ConsultArgs {
                profile,
                backend,
                model,
                prompt,
                timeout_secs,
                json: as_json,
                token_name,
                token_env,
            } = *args;
            let req = json!({
                "profile": profile,
                "backend": backend,
                "model": model,
                "prompt": prompt,
                "timeout_secs": timeout_secs,
            });
            let token = match token_env {
                Some(ref env_key) => cfg
                    .gateway_secrets
                    .get(env_key)
                    .cloned()
                    .or_else(|| std::env::var(env_key).ok())
                    .filter(|v| !v.is_empty())
                    .and_then(|t| {
                        cfg.raw
                            .http
                            .as_ref()
                            .map(|h| (h.bind.clone(), t))
                    }),
                None => resolve_delegate_token(&cfg, token_name.as_deref(), &profile).ok(),
            };
            let via_hub = match token {
                Some((bind, secret)) => {
                    let url = format!("http://{bind}/consult");
                    let attempt_timeout = timeout_secs
                        .unwrap_or(tau::consult::DEFAULT_CONSULT_TIMEOUT_SECS)
                        .clamp(10, 1800);
                    match reqwest::Client::new()
                        .post(&url)
                        .header("Authorization", format!("Bearer {secret}"))
                        .timeout(std::time::Duration::from_secs(attempt_timeout * 4 + 30))
                        .json(&req)
                        .send()
                        .await
                    {
                        Ok(resp) => {
                            let status = resp.status();
                            let v: serde_json::Value = resp.json().await.unwrap_or_else(|_| json!({}));
                            if !status.is_success() {
                                bail!(
                                    "consult failed ({status}): {}",
                                    v.get("error").and_then(|e| e.as_str()).unwrap_or("unknown error")
                                );
                            }
                            Some(serde_json::from_value::<tau::consult::ConsultResult>(v)?)
                        }
                        Err(err) if err.is_connect() => None,
                        Err(err) => return Err(err).context("POST /consult failed"),
                    }
                }
                None => None,
            };
            let res = match via_hub {
                Some(r) => r,
                // Hub offline (or no HTTP token): run the read-only consult in-process.
                None => {
                    let creq: tau::consult::ConsultRequest = serde_json::from_value(req)?;
                    tau::consult::run_consult(&cfg, &creq).await?
                }
            };
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                for fb in &res.fallbacks {
                    eprintln!("↪ skipped {} ({})", fb.backend, fb.reason);
                }
                eprintln!(
                    "[consult {} · {}]",
                    res.backend,
                    res.model.as_deref().unwrap_or("default model")
                );
                println!("{}", res.reply);
            }
            Ok(())
        }
        Commands::Models(args) => {
            let ModelsArgs {
                backend,
                search,
                refresh,
                limit,
                json: as_json,
            } = *args;
            let dir = tau::models::state_dir(&cfg);
            let wants_openrouter = cfg.raw.backends.iter().any(|(id, b)| {
                tau::models::ModelFamily::of(b) == tau::models::ModelFamily::OpenRouter
                    && backend.as_deref().is_none_or(|x| x == id)
            });
            if wants_openrouter {
                if let Err(err) = tau::models::load_openrouter_catalog(&dir, refresh).await {
                    eprintln!("⚠️ OpenRouter catalogue unavailable: {err}");
                }
            }
            let mut ids: Vec<&String> = cfg.raw.backends.keys().collect();
            ids.sort();
            let mut out = serde_json::Map::new();
            for id in ids {
                if backend.as_deref().is_some_and(|b| b != id) {
                    continue;
                }
                let b = &cfg.raw.backends[id];
                let family = tau::models::ModelFamily::of(b);
                let models = tau::models::list_models(&cfg, b, search.as_deref(), limit.max(1));
                if as_json {
                    out.insert(
                        id.clone(),
                        json!({
                            "family": format!("{family:?}"),
                            "default": tau::models::backend_default_model(b),
                            "models": models.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
                        }),
                    );
                    continue;
                }
                println!(
                    "{id} ({family:?}) default: {}",
                    tau::models::backend_default_model(b).as_deref().unwrap_or("-")
                );
                if family == tau::models::ModelFamily::Acp {
                    println!("  (live catalogue via /model on an open agy session)");
                }
                for m in &models {
                    println!("  {}", m.label);
                }
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(out))?);
            }
            Ok(())
        }
        Commands::Job { action } => match action {
            JobAction::Steer {
                job_id,
                prompt,
                token_name,
                token_env,
            } => {
                let clean_id = job_id.trim();
                if clean_id.is_empty() || clean_id.contains('/') || clean_id.contains("..") {
                    bail!("invalid job_id '{job_id}'");
                }
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    None,
                    true,
                )?;
                let url = format!("http://{bind}/jobs/{clean_id}/steer");
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .json(&json!({ "prompt": prompt }))
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("job steer failed ({status}): {text}");
                }
                println!("{text}");
                Ok(())
            }
            JobAction::List {
                profile,
                limit,
                json: as_json,
                token_name,
                token_env,
            } => {
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    profile.as_deref(),
                    false,
                )?;
                let mut url = format!("http://{bind}/jobs?limit={}", limit.clamp(1, 100));
                if let Some(ref prof) = profile {
                    url.push_str(&format!("&profile={prof}"));
                }
                let resp = reqwest::Client::new()
                    .get(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed GET to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("job list failed ({status}): {text}");
                }
                if as_json {
                    println!("{text}");
                    return Ok(());
                }
                let val: serde_json::Value = serde_json::from_str(&text)
                    .with_context(|| format!("invalid JSON from /jobs: {text}"))?;
                let jobs = val
                    .get("jobs")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                if jobs.is_empty() {
                    println!("No background jobs found.");
                } else {
                    for j in jobs {
                        let jid = j.get("job_id").and_then(|v| v.as_str()).unwrap_or("-");
                        let st = j.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                        let prof = j
                            .get("profile_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let preview = j
                            .get("prompt_preview")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let peer_info = match (
                            j.get("remote_peer").and_then(|v| v.as_str()),
                            j.get("remote_job_id").and_then(|v| v.as_str()),
                        ) {
                            (Some(p), Some(rj)) => format!(" [peer:{p}/{rj}]"),
                            _ => String::new(),
                        };
                        let cohort_info = j
                            .get("cohort_id")
                            .and_then(|v| v.as_str())
                            .map(|c| format!(" [cohort:{c}]"))
                            .unwrap_or_default();
                        println!("{jid}\t[{st}]\t{prof}{peer_info}{cohort_info}\t{preview}");
                    }
                }
                Ok(())
            }
            JobAction::Show {
                job_id,
                json: as_json,
                token_name,
                token_env,
            } => {
                let clean_id = job_id.trim();
                if clean_id.is_empty()
                    || clean_id.contains('/')
                    || clean_id.contains("..")
                    || clean_id.contains('?')
                    || clean_id.contains('#')
                    || clean_id.chars().any(char::is_whitespace)
                {
                    bail!("invalid job_id '{job_id}'");
                }
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    None,
                    false,
                )?;
                let url = format!("http://{bind}/jobs/{clean_id}");
                let resp = reqwest::Client::new()
                    .get(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed GET to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("job show failed ({status}): {text}");
                }
                if as_json {
                    println!("{text}");
                    return Ok(());
                }
                let val: serde_json::Value = serde_json::from_str(&text)
                    .with_context(|| format!("invalid JSON from /jobs/{clean_id}: {text}"))?;
                println!("{}", format_job_status_text(&val));
                Ok(())
            }
            JobAction::Cancel {
                job_id,
                token_name,
                token_env,
            } => {
                let clean_id = job_id.trim();
                if clean_id.is_empty() || clean_id.contains('/') || clean_id.contains("..") {
                    bail!("invalid job_id '{job_id}'");
                }
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    None,
                    true,
                )?;
                let url = format!("http://{bind}/jobs/{clean_id}/cancel");
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("job cancel failed ({status}): {text}");
                }
                println!("{text}");
                Ok(())
            }
            JobAction::Continue(args) => {
                let JobContinueArgs {
                    job_id,
                    prompt,
                    verify_cmd,
                    done_when,
                    max_nudges,
                    cohort_id,
                    token_name,
                    token_env,
                } = *args;
                let clean_id = job_id.trim();
                if clean_id.is_empty() || clean_id.contains('/') || clean_id.contains("..") {
                    bail!("invalid job_id '{job_id}'");
                }
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    None,
                    true,
                )?;
                let url = format!("http://{bind}/jobs/{clean_id}/continue");
                let body = json!({
                    "prompt": prompt,
                    "verify_cmd": verify_cmd,
                    "done_when": done_when,
                    "max_nudges": max_nudges,
                    "cohort_id": cohort_id,
                });
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .json(&body)
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("job continue failed ({status}): {text}");
                }
                println!("{text}");
                Ok(())
            }
        },
        Commands::Send(args) => {
            let SendArgs {
                profile,
                text,
                chat_id,
                respect_quiet_hours,
                idempotency_key,
                token_name,
            } = *args;
            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &profile,
                None,
                !respect_quiet_hours,
            )?;
            let url = format!("http://{bind}/send-message");
            let body = json!({
                "profile": profile,
                "text": text,
                "chat_id": chat_id,
                "respect_quiet_hours": respect_quiet_hours,
                "idempotency_key": idempotency_key,
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("send failed ({status}): {resp_text}");
            }
            println!("{resp_text}");
            Ok(())
        }
        Commands::SendMedia(args) => {
            let SendMediaArgs {
                profile,
                kind,
                path,
                caption,
                thumbnail,
                chat_id,
                token_name,
            } = *args;
            let norm_kind = kind.trim().to_ascii_lowercase();
            if norm_kind != "photo" && norm_kind != "document" && norm_kind != "video" {
                bail!("invalid --kind '{kind}' (expected photo|document|video)");
            }
            let resolve_cli_path = |p: &Path| -> Result<String> {
                if p.to_string_lossy().starts_with('~') {
                    Ok(expand_tilde(p)?.display().to_string())
                } else if p.is_relative() {
                    Ok(std::env::current_dir()
                        .context("failed to read current working directory")?
                        .join(p)
                        .display()
                        .to_string())
                } else {
                    Ok(p.display().to_string())
                }
            };
            let path_str = resolve_cli_path(&path)?;
            let thumb_str = match thumbnail.as_ref() {
                Some(tp) => Some(resolve_cli_path(tp)?),
                None => None,
            };

            let (bind, secret) =
                resolve_scoped_token(&cfg, token_name.as_deref(), &profile, None, false)?;
            let url = format!("http://{bind}/send-media");
            let body = json!({
                "profile": profile,
                "kind": norm_kind,
                "path": path_str,
                "caption": caption,
                "thumbnail": thumb_str,
                "chat_id": chat_id,
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("send-media failed ({status}): {resp_text}");
            }
            println!("{resp_text}");
            Ok(())
        }
        Commands::Approval(args) => match args.action {
            ApprovalAction::Create(create_args) => {
                let ApprovalCreateArgs {
                    profile,
                    handler,
                    title,
                    summary,
                    payload_file,
                    buttons,
                    ttl_secs,
                    chat_id,
                    json: as_json,
                    token_name,
                    token_env,
                } = *create_args;

                let parsed_buttons = buttons
                    .iter()
                    .map(|b| tau::approvals::parse_button_spec(b))
                    .collect::<Result<Vec<_>>>()?;

                let payload_path = if payload_file.to_string_lossy().starts_with('~') {
                    expand_tilde(&payload_file)?
                } else {
                    payload_file
                };
                let payload_raw = std::fs::read_to_string(&payload_path).with_context(|| {
                    format!("failed reading payload file {}", payload_path.display())
                })?;
                let payload_val: serde_json::Value = serde_json::from_str(&payload_raw)
                    .with_context(|| {
                        format!("invalid JSON in payload file {}", payload_path.display())
                    })?;

                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    Some(&profile),
                    false,
                )?;
                let url = format!("http://{bind}/approvals");
                let body = json!({
                    "profile": profile,
                    "handler": handler,
                    "title": title,
                    "summary": summary,
                    "payload": payload_val,
                    "buttons": parsed_buttons,
                    "ttl_secs": ttl_secs,
                    "chat_id": chat_id,
                });
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .json(&body)
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let status = resp.status();
                let resp_text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("approval create failed ({status}): {resp_text}");
                }
                if as_json {
                    println!("{resp_text}");
                } else {
                    let val: serde_json::Value = serde_json::from_str(&resp_text)
                        .unwrap_or_else(|_| json!({}));
                    let aid = val
                        .get("approval_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("-");
                    let st = val.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                    let sha = val
                        .get("payload_sha256")
                        .and_then(|v| v.as_str())
                        .map(|s| &s[..s.len().min(12)])
                        .unwrap_or("-");
                    println!("{aid}\t[{st}]\tsha256:{sha}");
                }
                Ok(())
            }
            ApprovalAction::List {
                profile,
                status,
                limit,
                json: as_json,
                token_name,
                token_env,
            } => {
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    profile.as_deref(),
                    false,
                )?;
                let mut url = format!("http://{bind}/approvals?limit={}", limit.clamp(1, 100));
                if let Some(ref prof) = profile {
                    url.push_str(&format!("&profile={prof}"));
                }
                if let Some(ref st) = status {
                    url.push_str(&format!("&status={st}"));
                }
                let resp = reqwest::Client::new()
                    .get(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed GET to {url}"))?;
                let http_status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !http_status.is_success() {
                    bail!("approval list failed ({http_status}): {text}");
                }
                if as_json {
                    println!("{text}");
                    return Ok(());
                }
                let val: serde_json::Value = serde_json::from_str(&text)
                    .with_context(|| format!("invalid JSON from /approvals: {text}"))?;
                let items = val
                    .get("approvals")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                if items.is_empty() {
                    println!("No action approvals found.");
                } else {
                    for item in items {
                        let aid = item
                            .get("approval_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let st = item.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                        let prof = item
                            .get("profile_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let handler = item
                            .get("handler_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("");
                        println!("{aid}\t[{st}]\t{prof}\t{handler}\t{title}");
                    }
                }
                Ok(())
            }
            ApprovalAction::Cancel {
                approval_id,
                token_name,
                token_env,
            } => {
                let clean_id = approval_id.trim();
                if clean_id.is_empty()
                    || clean_id.contains('/')
                    || clean_id.contains("..")
                    || clean_id.contains('?')
                    || clean_id.contains('#')
                    || clean_id.chars().any(char::is_whitespace)
                {
                    bail!("invalid approval_id '{approval_id}'");
                }
                let (bind, secret) = resolve_job_http_token(
                    &cfg,
                    token_name.as_deref(),
                    token_env.as_deref(),
                    None,
                    false,
                )?;
                let url = format!("http://{bind}/approvals/{clean_id}/cancel");
                let resp = reqwest::Client::new()
                    .post(&url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed POST to {url}"))?;
                let http_status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !http_status.is_success() {
                    bail!("approval cancel failed ({http_status}): {text}");
                }
                println!("{text}");
                Ok(())
            }
        },
        Commands::Watch(args) => {
            let WatchArgs {
                file,
                pattern,
                ignore_case,
                from_start,
                poll_interval_ms,
                profile,
                target,
                prompt_template,
                source,
                no_fence,
                token_name,
            } = *args;
            let expanded_file = expand_tilde(&file)?;
            let validated = validate_watch_path(&expanded_file, &cfg.forbidden_prefixes, &[])?;
            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &profile,
                Some(&target),
                false,
            )?;

            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                let _ = shutdown_tx.send(true);
            });

            let client = reqwest::Client::new();
            let url = format!("http://{bind}/trigger");
            let auth_header = format!("Bearer {secret}");
            let fence_untrusted = !no_fence;

            let watch_cfg = WatchConfig {
                file: validated,
                pattern,
                ignore_case,
                from_start,
                poll_interval_ms,
                max_line_bytes: 32_768,
                fence_untrusted,
            };

            run_watch(watch_cfg, shutdown_rx, move |line| {
                let client = client.clone();
                let url = url.clone();
                let auth_header = auth_header.clone();
                let profile = profile.clone();
                let target = target.clone();
                let source = source.clone();
                let prompt = render_watch_prompt(&prompt_template, &line, fence_untrusted);
                async move {
                    let body = json!({
                        "profile": profile,
                        "target": target,
                        "prompt": prompt,
                        "source": source,
                        "respect_quiet_hours": true,
                        "suppress_no_reply": true,
                        "allow_fresh": true,
                    });
                    match client
                        .post(&url)
                        .header("Authorization", &auth_header)
                        .json(&body)
                        .send()
                        .await
                    {
                        Ok(resp) => {
                            let st = resp.status();
                            let resp_text = resp.text().await.unwrap_or_default();
                            if st.is_success() {
                                info!(status = %st, "watch trigger dispatched");
                            } else {
                                warn!(status = %st, body = %resp_text, "watch trigger rejected");
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "failed posting watch trigger");
                        }
                    }
                }
            })
            .await
        }
        Commands::Pause => {
            let db = Db::open(&cfg.state_db_path)?;
            db.set_paused(true).await?;
            println!("tau paused ({})", cfg.state_db_path.display());
            Ok(())
        }
        Commands::Resume => {
            let db = Db::open(&cfg.state_db_path)?;
            db.set_paused(false).await?;
            println!("tau resumed ({})", cfg.state_db_path.display());
            Ok(())
        }
        Commands::Status => {
            let db = Db::open(&cfg.state_db_path)?;
            let paused = db.is_paused().await?;
            let cooldowns = db.list_active_cooldowns().await?;
            let auto_update_summary = if !cfg.raw.hub.auto_update {
                "off".to_string()
            } else if cfg
                .raw
                .hub
                .update_repo
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                "on(idle:no_repo)".to_string()
            } else {
                let target_hhmm = format_minute_of_day(auto_update_target_minute_of_day(
                    cfg.raw.hub.auto_update_hour,
                    &cfg.raw.hub.name,
                    cfg.raw.hub.auto_update_jitter_mins,
                ));
                let last_checked = db
                    .get_kv(AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string())
                    .await?
                    .unwrap_or_else(|| "never".to_string());
                let last_failed = db
                    .get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
                    .await?;
                match last_failed {
                    Some(tag) if !tag.trim().is_empty() => format!(
                        "on({target_hhmm} {},last={last_checked},failed={tag})",
                        cfg.raw.hub.timezone
                    ),
                    _ => format!(
                        "on({target_hhmm} {},last={last_checked})",
                        cfg.raw.hub.timezone
                    ),
                }
            };
            println!(
                "hub={} paused={} cooldowns={} auto_update={} db={}",
                cfg.raw.hub.name,
                paused,
                cooldowns.len(),
                auto_update_summary,
                cfg.state_db_path.display()
            );
            let mut profile_names: Vec<&String> = cfg
                .raw
                .profiles
                .iter()
                .filter(|(_, p)| p.enabled)
                .map(|(k, _)| k)
                .collect();
            profile_names.sort();
            for pname in profile_names {
                let pcfg = &cfg.raw.profiles[pname];
                let chat = pcfg
                    .telegram
                    .as_ref()
                    .and_then(|t| t.default_chat_id)
                    .unwrap_or(0);
                let session = db.get_session(pname.clone(), chat).await.ok().flatten();
                let backend = session
                    .as_ref()
                    .map(|s| s.active_backend_id.clone())
                    .unwrap_or_else(|| pcfg.primary_backend.clone());
                let model = session
                    .as_ref()
                    .and_then(|s| s.model_override.clone())
                    .or_else(|| {
                        cfg.raw
                            .backends
                            .get(&backend)
                            .and_then(|b| tau::models::profile_default_model(pcfg, &backend, b))
                    })
                    .unwrap_or_else(|| "default".to_string());
                println!("profile={pname} backend={backend} model={model}");
                let jobs = db
                    .list_background_jobs(Some(pname.clone()), None, 50)
                    .await
                    .unwrap_or_default();
                for j in jobs
                    .iter()
                    .filter(|j| matches!(j.status.as_str(), "queued" | "running" | "finishing" | "steering"))
                {
                    let jm = j
                        .model
                        .clone()
                        .or_else(|| {
                            cfg.raw
                                .backends
                                .get(&j.backend_id)
                                .and_then(|b| tau::models::profile_default_model(pcfg, &j.backend_id, b))
                        })
                        .unwrap_or_else(|| "default".to_string());
                    println!(
                        "  job={} status={} backend={} model={jm}",
                        j.job_id, j.status, j.backend_id
                    );
                }
            }
            Ok(())
        }
        Commands::Insights(args) => {
            let InsightsArgs {
                days,
                json: as_json,
            } = *args;
            let db = Db::open(&cfg.state_db_path)?;
            let report = collect_insights_with_config(&db, &cfg, days).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_insights_report(&report));
            }
            Ok(())
        }
        Commands::Selftest(args) => {
            let SelftestArgs {
                profile,
                canary,
                json: as_json,
            } = *args;
            let report = tau::selfcheck::run_full_selftest(&cfg, profile.as_deref());
            if canary {
                let plans = tau::selfcheck::build_weekly_canary_plans(&cfg, profile.as_deref());
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "selftest": report,
                            "canary_enabled": cfg.raw.self_heal.canary_enabled,
                            "canary_plans": plans,
                        }))?
                    );
                } else {
                    println!("{}", tau::selfcheck::format_selftest_report(&report));
                    println!(
                        "\nWeekly canary (enabled={}): {} secondary backend tour(s)",
                        cfg.raw.self_heal.canary_enabled,
                        plans.len()
                    );
                    for p in &plans {
                        println!(
                            "  {}@{} (driver={}): {}",
                            p.profile,
                            p.backend,
                            p.driver,
                            p.steps
                                .iter()
                                .map(|s| s.action.as_str())
                                .collect::<Vec<_>>()
                                .join(" -> ")
                        );
                    }
                }
            } else if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", tau::selfcheck::format_selftest_report(&report));
            }
            if !report.ok {
                std::process::exit(1);
            }
            Ok(())
        }
        Commands::CiWatch(args) => {
            let CiWatchArgs {
                repo,
                run_id,
                branch,
                poll_secs,
                timeout_secs,
                json: as_json,
            } = *args;
            let effective_repo = repo.or_else(|| cfg.raw.hub.update_repo.clone());
            let gh_bin = Path::new("gh");
            let target_run_id = match run_id {
                Some(id) if !id.trim().is_empty() => {
                    tau::ci_watch::validate_run_id(&id)?.to_string()
                }
                _ => tau::ci_watch::resolve_latest_run_id(
                    gh_bin,
                    effective_repo.as_deref(),
                    branch.as_deref(),
                )?,
            };
            let started = std::time::Instant::now();
            let view = loop {
                let v = tau::ci_watch::fetch_run_view(
                    gh_bin,
                    effective_repo.as_deref(),
                    &target_run_id,
                )?;
                if poll_secs == 0
                    || v.status.eq_ignore_ascii_case("completed")
                    || started.elapsed().as_secs() >= timeout_secs
                {
                    break v;
                }
                tokio::time::sleep(Duration::from_secs(poll_secs)).await;
            };
            let has_failed_job = tau::ci_watch::is_failure_conclusion(view.conclusion.as_deref())
                || view
                    .jobs
                    .iter()
                    .any(|j| tau::ci_watch::is_failure_conclusion(j.conclusion.as_deref()));
            let log_failed = if has_failed_job {
                Some(tau::ci_watch::fetch_run_log_failed(
                    gh_bin,
                    effective_repo.as_deref(),
                    &target_run_id,
                )?)
            } else {
                None
            };
            let db = Db::open(&cfg.state_db_path).ok();
            let board = cfg
                .resolve_board_db_path()
                .ok()
                .and_then(|p| BoardStore::open(&p).ok());
            let usernames = collect_current_os_usernames();
            let verdict = tau::ci_watch::evaluate_and_maybe_file_ci_run(
                &target_run_id,
                &view,
                log_failed.as_deref(),
                db.as_ref(),
                board.as_ref(),
                cfg.raw.self_heal.mode.detect_enabled(),
                &usernames,
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&verdict)?);
            } else {
                println!("{}", verdict.summary);
                if let Some(ref cid) = verdict.filed_card_id {
                    println!("Filed/updated bug card: {cid}");
                }
            }
            if verdict.confirmed_failure {
                std::process::exit(1);
            }
            Ok(())
        }
        Commands::Heal { action } => {
            let db = Db::open(&cfg.state_db_path)?;
            match action {
                HealAction::Status { json: as_json } => {
                    let report = tau::self_heal::collect_heal_status(&cfg, &db).await?;
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&report)?);
                    } else {
                        println!("{}", tau::self_heal::format_heal_status_text(&report));
                    }
                    Ok(())
                }
                HealAction::Off { json: as_json } => {
                    tau::self_heal::set_kill_switch_off(&db).await?;
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "ok": true,
                                "effective_mode": "off",
                                "kill_switch": "off",
                            }))?
                        );
                    } else {
                        println!("Self-heal kill switch engaged (mode = \"off\" in hub_kv).");
                    }
                    Ok(())
                }
                HealAction::On { json: as_json } => {
                    tau::self_heal::clear_kill_switch(&db).await?;
                    let effective = tau::self_heal::effective_self_heal_mode(&cfg, &db).await?;
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "ok": true,
                                "effective_mode": effective.as_str(),
                                "configured_mode": cfg.raw.self_heal.mode.as_str(),
                            }))?
                        );
                    } else {
                        println!(
                            "Self-heal kill switch cleared (effective mode: \"{}\").",
                            effective.as_str()
                        );
                    }
                    Ok(())
                }
                HealAction::Run {
                    card_id,
                    token_name,
                    json: as_json,
                } => {
                    let target_profile = tau::self_heal::resolve_self_heal_target_profile(&cfg)
                        .context("no enabled profile configured for self-heal")?;
                    let (bind, secret) = resolve_scoped_token(
                        &cfg,
                        token_name.as_deref(),
                        &target_profile,
                        Some("delegate"),
                        false,
                    )?;
                    let url = format!("http://{bind}/heal/run");
                    let resp = reqwest::Client::new()
                        .post(&url)
                        .header("Authorization", format!("Bearer {secret}"))
                        .json(&json!({ "card_id": card_id }))
                        .send()
                        .await
                        .with_context(|| format!("failed POST to {url}"))?;
                    let status = resp.status();
                    let resp_text = resp.text().await.unwrap_or_default();
                    if !status.is_success() {
                        if as_json && !resp_text.trim().is_empty() {
                            println!("{resp_text}");
                        }
                        bail!("heal run failed ({status}): {resp_text}");
                    }
                    if as_json {
                        println!("{resp_text}");
                    } else {
                        let parsed: serde_json::Value = serde_json::from_str(&resp_text)
                            .unwrap_or_else(|_| json!({ "raw": resp_text }));
                        let st = parsed
                            .get("status")
                            .and_then(|v| v.as_str())
                            .unwrap_or("dispatched");
                        let job_id = parsed
                            .get("job_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let branch = parsed
                            .get("branch_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let backend = parsed
                            .get("fixer_backend")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        println!(
                            "Self-heal {st} for {card_id} (job={job_id}, branch={branch}, backend={backend})."
                        );
                    }
                    Ok(())
                }
                HealAction::Revert {
                    card_id,
                    repo,
                    json: as_json,
                } => {
                    if let Some(reason) =
                        tau::update::detect_agent_approval_context(&cli.config).await
                    {
                        bail!(
                            "refusing `tau heal revert` from non-owner agent/daemon context ({reason}); run from a direct local owner shell"
                        );
                    }
                    let repo_path = repo
                        .unwrap_or_else(|| tau::self_heal::resolve_self_heal_repo_path(&cfg));
                    let board = cfg
                        .resolve_board_db_path()
                        .ok()
                        .and_then(|p| BoardStore::open(&p).ok());
                    let outcome = tau::self_heal::revert_self_heal_card(
                        &db,
                        board.as_ref(),
                        &repo_path,
                        &card_id,
                    )
                    .await?;
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&outcome)?);
                    } else {
                        println!(
                            "Reverted self-heal card {} (reverted {}, revert commit {}).",
                            outcome.card_id,
                            &outcome.reverted_commit_sha[..outcome.reverted_commit_sha.len().min(12)],
                            &outcome.revert_commit_sha[..outcome.revert_commit_sha.len().min(12)]
                        );
                    }
                    Ok(())
                }
            }
        }
        Commands::Review(args) => {
            let ReviewArgs {
                action,
                profile,
                focus,
                consolidate,
                token_name,
                json: as_json,
            } = *args;
            match action {
                Some(ReviewAction::Status {
                    profile: filter_profile,
                    json: sub_json,
                }) => {
                    let emit_json = as_json || sub_json;
                    let db = Db::open(&cfg.state_db_path)?;
                    let counters = db.list_review_counters(filter_profile.clone()).await?;
                    let ledger = db.list_self_review_ledger(filter_profile.clone(), 15).await?;
                    let proposals = db.list_pending_rule_proposals(filter_profile, true).await?;
                    if emit_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "counters": counters,
                                "recent_reviews": ledger,
                                "pending_rule_proposals": proposals,
                            }))?
                        );
                    } else {
                        println!("Self-review counters ({}):", counters.len());
                        for c in &counters {
                            println!(
                                "  {} chat={}: turns_since_memory={} tools_since_skill={} last_review_at={}",
                                c.profile_name,
                                c.chat_id,
                                c.turns_since_memory,
                                c.tools_since_skill,
                                c.last_review_at
                            );
                        }
                        println!("Recent reviews ({}):", ledger.len());
                        for r in &ledger {
                            println!(
                                "  {} [{}] ({}) {}",
                                r.id, r.profile_name, r.trigger_kind, r.summary
                            );
                        }
                        println!("Pending rule proposals: {}", proposals.len());
                        for p in &proposals {
                            println!(
                                "  token={} profile={} target={} rationale={}",
                                p.token, p.profile_name, p.target_file, p.rationale
                            );
                        }
                    }
                    Ok(())
                }
                Some(ReviewAction::Rollback { id, json: sub_json }) => {
                    let emit_json = as_json || sub_json;
                    let db = Db::open(&cfg.state_db_path)?;
                    let ledger = db.get_self_review_ledger(id.clone()).await?;
                    let changed_files: Vec<String> = ledger
                        .as_ref()
                        .and_then(|r| serde_json::from_str(&r.changed_files_json).ok())
                        .unwrap_or_default();
                    let state_dir = state_dir_from_db_path(&cfg.state_db_path)?;
                    let report = rollback_review_snapshot(&state_dir, &id, None, &changed_files)?;
                    if emit_json {
                        println!("{}", serde_json::to_string_pretty(&report)?);
                    } else {
                        println!(
                            "Rolled back review {} in {} (restored={}, removed_created={})",
                            report.review_id,
                            report.workspace,
                            report.restored_files.len(),
                            report.removed_created_files.len()
                        );
                    }
                    Ok(())
                }
                None => {
                    let target_profile = profile.context(
                        "--profile <name> is required (or use `tau review status` / `tau review rollback <id>`)",
                    )?;
                    let (bind, secret) = resolve_scoped_token(
                        &cfg,
                        token_name.as_deref(),
                        &target_profile,
                        None,
                        false,
                    )?;
                    let url = format!("http://{bind}/review");
                    let body = json!({
                        "profile": target_profile,
                        "focus": focus,
                        "consolidate": consolidate,
                    });
                    let resp = reqwest::Client::new()
                        .post(&url)
                        .header("Authorization", format!("Bearer {secret}"))
                        .json(&body)
                        .send()
                        .await
                        .with_context(|| format!("failed POST to {url}"))?;
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    if !status.is_success() {
                        bail!("review failed ({status}): {text}");
                    }
                    if as_json {
                        println!("{text}");
                    } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        println!(
                            "review={} changed={} summary={}",
                            v.get("review_id").and_then(|s| s.as_str()).unwrap_or("-"),
                            v.get("changed").and_then(|b| b.as_bool()).unwrap_or(false),
                            v.get("summary").and_then(|s| s.as_str()).unwrap_or("-")
                        );
                    } else {
                        println!("{text}");
                    }
                    Ok(())
                }
            }
        }
        Commands::SyncDocs(args) => {
            let SyncDocsArgs {
                profile,
                dry_run,
                json: as_json,
            } = *args;
            if let Some(ref prof_name) = profile {
                if !cfg.raw.profiles.contains_key(prof_name) {
                    bail!("unknown profile '{prof_name}'");
                }
            }
            let report = sync_all_workspace_docs(&cfg, profile.as_deref(), dry_run);
            let skill_report = sync_all_builtin_skills(&cfg, profile.as_deref(), dry_run);
            if !dry_run {
                let prereqs = tau::builtin_skills::check_shorts_prereqs();
                if let Some(ref uv_path) = prereqs.uv_path {
                    for dir in skill_report.synced_skill_dirs() {
                        if tau::builtin_skills::is_skill_venv_stale(&dir) {
                            let _ = try_prewarm_skill_venv(&dir, uv_path);
                        }
                    }
                }
            }
            if as_json {
                #[derive(serde::Serialize)]
                struct CombinedSyncReport {
                    #[serde(flatten)]
                    docs: tau::workspace_docs::WorkspaceDocsSyncReport,
                    builtin_skills: tau::builtin_skills::BuiltinSkillsSyncReport,
                }
                let combined = CombinedSyncReport {
                    docs: report,
                    builtin_skills: skill_report,
                };
                println!("{}", serde_json::to_string_pretty(&combined)?);
            } else {
                println!("{}", report.format_human());
                println!("\n{}", skill_report.format_human());
            }
            Ok(())
        }
        Commands::Peer { action } => run_peer_command(&cfg, action).await,
        Commands::Init(_)
        | Commands::Board { .. }
        | Commands::Kv { .. }
        | Commands::Intent { .. }
        | Commands::Schedule { .. }
        | Commands::Skills { .. }
        | Commands::Report(_)
        | Commands::Memory { .. }
        | Commands::Search(_)
        | Commands::Doctor(_)
        | Commands::Update(_) => unreachable!(),
        Commands::Run => run_daemon(Arc::new(cfg)).await,
    }
}

async fn run_peer_command(cfg: &ResolvedConfig, action: PeerAction) -> Result<()> {
    match action {
        PeerAction::List { json: as_json } => {
            let peers = list_peers(cfg);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&peers)?);
            } else {
                println!("{}", format_peer_list(&peers));
            }
            Ok(())
        }
        PeerAction::Ping {
            peer,
            json: as_json,
        } => {
            let client = PeerClient::from_config(cfg, &peer)?;
            let res = client.ping().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("{}", format_peer_ping(&res));
            }
            if !res.ok {
                bail!("peer '{}' reported unhealthy status", peer);
            }
            Ok(())
        }
        PeerAction::Card(args) => {
            let PeerCardArgs {
                peer,
                title,
                body,
                priority,
                status,
                owner,
                labels,
                reply_to_peer,
                reply_to_card_id,
                wake_at,
                idempotency_key,
                json: as_json,
            } = *args;
            let client = PeerClient::from_config(cfg, &peer)?;
            let created = client
                .create_card(&PeerCardRequest {
                    title,
                    body,
                    priority,
                    status,
                    owner,
                    labels,
                    reply_to_peer,
                    reply_to_card_id,
                    wake_at,
                    idempotency_key,
                })
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&created)?);
            } else {
                println!(
                    "created {} [{}] origin={}",
                    created.card_id,
                    created.status,
                    created.origin.as_deref().unwrap_or("-")
                );
            }
            Ok(())
        }
        PeerAction::Comment {
            peer,
            card_id,
            body,
            author,
            json: as_json,
        } => {
            let client = PeerClient::from_config(cfg, &peer)?;
            let res = client
                .comment_card(&card_id, &body, author.as_deref())
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "commented on {} (author={})",
                    res.card_id,
                    res.author.as_deref().unwrap_or("-")
                );
            }
            Ok(())
        }
        PeerAction::Status {
            peer,
            card_id,
            json: as_json,
        } => {
            let client = PeerClient::from_config(cfg, &peer)?;
            let card = client.get_card_status(&card_id).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                println!("{}", format_peer_card_status(&card));
            }
            Ok(())
        }
        PeerAction::Delegate(args) => {
            let PeerDelegateArgs {
                peer,
                prompt,
                profile,
                workspace,
                backend,
                model,
                notify,
                wait,
                local_profile,
                cohort_id,
                json: as_json,
            } = *args;
            if !wait {
                let effective_local_profile = local_profile
                    .clone()
                    .or_else(|| {
                        cfg.raw
                            .profiles
                            .iter()
                            .find(|(_, p)| p.enabled)
                            .map(|(name, _)| name.clone())
                    })
                    .unwrap_or_else(|| "default".to_string());

                // First try routing through the running local daemon `POST /peer/delegate` so
                // it inserts into `background_jobs` AND runs a live background poller.
                if let Ok((bind, secret)) = resolve_scoped_token(
                    cfg,
                    None,
                    &effective_local_profile,
                    Some("delegate"),
                    false,
                ) {
                    let local_url = format!("http://{bind}/peer/delegate");
                    let body = json!({
                        "peer": peer,
                        "local_profile": effective_local_profile,
                        "remote_profile": profile,
                        "prompt": prompt,
                        "workspace": workspace,
                        "backend": backend,
                        "model": model,
                        "notify": notify,
                        "remote_notify": notify,
                        "cohort_id": cohort_id,
                    });
                    if let Ok(resp) = reqwest::Client::new()
                        .post(&local_url)
                        .header("Authorization", format!("Bearer {secret}"))
                        .json(&body)
                        .send()
                        .await
                    {
                        let status = resp.status();
                        let text = resp.text().await.unwrap_or_default();
                        if status.is_success() {
                            if as_json {
                                println!("{text}");
                            } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                                let local_jid = v.get("job_id").and_then(|x| x.as_str()).unwrap_or("-");
                                let rjid = v.get("remote_job_id").and_then(|x| x.as_str()).unwrap_or("-");
                                let st = v.get("status").and_then(|x| x.as_str()).unwrap_or("queued");
                                println!(
                                    "peer={peer} remote_job_id={rjid} local_job_id={local_jid} status={st}"
                                );
                            } else {
                                println!("{text}");
                            }
                            return Ok(());
                        } else if status != reqwest::StatusCode::NOT_FOUND {
                            bail!("local peer delegate failed ({status}): {text}");
                        }
                    }
                }

                // Fallback when local HTTP daemon is offline: submit directly to the peer and
                // record the remote job in local `tau.sqlite` (`background_jobs`) so `tau job list`
                // and startup reconciliation track it cleanly.
                let client = PeerClient::from_config(cfg, &peer)?;
                let res = client
                    .delegate(&PeerDelegateRequest {
                        prompt: prompt.clone(),
                        profile,
                        workspace: workspace.clone(),
                        backend,
                        model,
                        notify,
                        wait: false,
                    })
                    .await?;
                if let Ok(db) = Db::open(&cfg.state_db_path) {
                    let now = tau::db::unix_now();
                    let local_job_id = format!(
                        "job-{}",
                        &uuid::Uuid::new_v4().simple().to_string()[..8]
                    );
                    let chat_id = cfg
                        .raw
                        .profiles
                        .get(&effective_local_profile)
                        .and_then(|p| p.telegram.as_ref())
                        .and_then(|t| t.default_chat_id)
                        .unwrap_or(0);
                    let preview: String = prompt
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(120)
                        .collect();
                    let _ = db
                        .insert_background_job(tau::db::BackgroundJobRow {
                            job_id: local_job_id,
                            profile_name: effective_local_profile,
                            chat_id,
                            backend_id: format!("peer:{peer}"),
                            workspace: workspace
                                .unwrap_or_else(|| format!("peer:{peer}/{}", res.profile)),
                            prompt_preview: preview,
                            status: res.status.clone(),
                            created_at: now,
                            started_at: Some(now),
                            notify,
                            cohort_id,
                            remote_peer: Some(peer.clone()),
                            remote_job_id: Some(res.job_id.clone()),
                            prompt_full: Some(prompt),
                            ..Default::default()
                        })
                        .await;
                }
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("{}", format_peer_delegate(&res));
                }
                return Ok(());
            }

            let client = PeerClient::from_config(cfg, &peer)?;
            let res = client
                .delegate(&PeerDelegateRequest {
                    prompt,
                    profile,
                    workspace,
                    backend,
                    model,
                    notify,
                    wait,
                })
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("{}", format_peer_delegate(&res));
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_report_command(
    config_path: &Path,
    title: String,
    observed: Option<String>,
    observed_file: Option<PathBuf>,
    repro: Option<String>,
    impact: Option<String>,
    hypothesis: Option<String>,
    repo: String,
    label: String,
    peer: Option<String>,
    github: bool,
    confirm: bool,
    as_json: bool,
) -> Result<()> {
    let observed_text = match (observed, observed_file) {
        (Some(_), Some(_)) => {
            bail!("pass either --observed or --observed-file, not both");
        }
        (Some(text), None) => text,
        (None, Some(path)) => read_observed_file(&path)?,
        (None, None) => {
            bail!("one of --observed <TEXT> or --observed-file <PATH> is required");
        }
    };

    let loaded_cfg = expand_tilde(config_path)
        .ok()
        .filter(|p| p.is_file())
        .and_then(|p| ResolvedConfig::load(&p).ok());

    let peer_client = if let Some(ref peer_name) = peer {
        let cfg = match loaded_cfg.as_ref() {
            Some(c) => c.clone(),
            None => {
                let cfg_path = expand_tilde(config_path)?;
                ResolvedConfig::load(&cfg_path)?
            }
        };
        Some(PeerClient::from_config(&cfg, peer_name)?)
    } else {
        None
    };

    let configured_update_repo = loaded_cfg
        .as_ref()
        .and_then(|c| c.raw.hub.update_repo.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let allowed_repo = configured_update_repo
        .clone()
        .unwrap_or_else(|| DEFAULT_REPORT_REPO.to_string());
    let effective_repo = if repo == DEFAULT_REPORT_REPO {
        configured_update_repo.unwrap_or(repo)
    } else {
        repo
    };
    let allow_agent_github_filing = loaded_cfg
        .as_ref()
        .map(|c| c.raw.report.allow_agent_github_filing)
        .unwrap_or(true);

    let req = ReportRequest {
        title,
        observed: observed_text,
        repro,
        impact,
        hypothesis,
        repo: effective_repo,
        peer,
        github,
        confirm,
    };

    let policy = tau::report::AgentGithubFilingPolicy {
        allow_agent_github_filing,
        allowed_repo,
        label,
    };
    let os_usernames = collect_current_os_usernames();
    let res = tau::report::execute_report_with_policy(
        &req,
        peer_client.as_ref(),
        Path::new("gh"),
        &os_usernames,
        &tau::report::TerminalConfirmPrompter,
        &policy,
    )
    .await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else {
        println!("{}", format_report_human(&res));
    }
    Ok(())
}

fn resolve_scoped_token(
    cfg: &ResolvedConfig,
    token_name: Option<&str>,
    profile: &str,
    target: Option<&str>,
    needs_quiet_override: bool,
) -> Result<(String, String)> {
    let http_cfg = cfg
        .raw
        .http
        .as_ref()
        .filter(|h| h.enabled)
        .context("http.enabled is false in config")?;
    let tokens = resolve_http_tokens(cfg);
    let found = if let Some(want) = token_name {
        tokens.iter().find(|(t, _)| t.name == want)
    } else {
        tokens
            .iter()
            .find(|(t, _)| {
                t.profiles.iter().any(|p| p == profile)
                    && target
                        .map(|tgt| t.targets.iter().any(|allowed| allowed == tgt))
                        .unwrap_or(true)
                    && (!needs_quiet_override || t.allow_quiet_hours_override)
            })
            .or_else(|| {
                tokens.iter().find(|(t, _)| {
                    t.profiles.iter().any(|p| p == profile)
                        && target
                            .map(|tgt| t.targets.iter().any(|allowed| allowed == tgt))
                            .unwrap_or(true)
                })
            })
    };
    let (_, secret) = found.context("no matching scoped HTTP token found in config/secrets.env")?;
    Ok((http_cfg.bind.clone(), secret.clone()))
}

/// Arguments shared by `tau delegate` and `tau browser`; both submit through `POST /delegate`.
struct DelegateCall {
    profile: String,
    prompt: String,
    workspace: Option<PathBuf>,
    backend: Option<String>,
    backend_pinned: bool,
    model: Option<String>,
    chat_id: Option<i64>,
    notify: bool,
    verify_cmd: Option<String>,
    done_when: Option<String>,
    max_nudges: Option<u8>,
    retry_of: Option<String>,
    cohort_id: Option<String>,
    card_id: Option<String>,
    wait: bool,
    token_name: Option<String>,
    token_env: Option<String>,
}

async fn run_delegate(cfg: &ResolvedConfig, call: DelegateCall) -> Result<()> {
    let DelegateCall {
        profile,
        prompt,
        workspace,
        backend,
        backend_pinned,
        model,
        chat_id,
        notify,
        verify_cmd,
        done_when,
        max_nudges,
        retry_of,
        cohort_id,
        card_id,
        wait,
        token_name,
        token_env,
    } = call;
    let (bind, secret) = if let Some(ref env_key) = token_env {
        let http_cfg = cfg
            .raw
            .http
            .as_ref()
            .filter(|h| h.enabled)
            .context("http.enabled is false in config")?;
        let tok = cfg
            .gateway_secrets
            .get(env_key)
            .cloned()
            .or_else(|| std::env::var(env_key).ok())
            .filter(|v| !v.is_empty())
            .with_context(|| format!("missing token in env/secrets '{env_key}'"))?;
        (http_cfg.bind.clone(), tok)
    } else {
        resolve_delegate_token(cfg, token_name.as_deref(), &profile)?
    };

    let workspace_str = match workspace {
        Some(ref p) if p.to_string_lossy().starts_with('~') => {
            Some(expand_tilde(p)?.display().to_string())
        }
        Some(ref p) if p.is_relative() => Some(
            std::env::current_dir()
                .context("failed to read current working directory")?
                .join(p)
                .display()
                .to_string(),
        ),
        Some(ref p) => Some(p.display().to_string()),
        None => None,
    };

    let client = reqwest::Client::new();
    let url = format!("http://{bind}/delegate");
    let body = json!({
        "profile": profile,
        "prompt": prompt,
        "workspace": workspace_str,
        "backend": backend,
        "backend_pinned": backend_pinned,
        "model": model,
        "chat_id": chat_id,
        "notify": notify,
        "verify_cmd": verify_cmd,
        "done_when": done_when,
        "max_nudges": max_nudges,
        "retry_of": retry_of,
        "caller_job_id": std::env::var(tau::jobs::JOB_ID_ENV).ok().filter(|s| !s.trim().is_empty()),
        "wait": wait,
        "cohort_id": cohort_id,
        "card_id": card_id,
    });
    let resp = client
        .post(&url)
        .header("Authorization", format!("Bearer {secret}"))
        .json(&body)
        .send()
        .await
        .with_context(|| format!("failed POST to {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("delegate failed ({status}): {text}");
    }

    if !wait {
        println!("{text}");
        return Ok(());
    }

    let parsed: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("invalid JSON from /delegate: {text}"))?;
    let job_id = parsed
        .get("job_id")
        .and_then(|v| v.as_str())
        .context("missing job_id in /delegate response")?
        .to_string();

    let poll_url = format!("http://{bind}/jobs/{job_id}");
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let poll_resp = client
            .get(&poll_url)
            .header("Authorization", format!("Bearer {secret}"))
            .send()
            .await
            .with_context(|| format!("failed GET to {poll_url}"))?;
        let poll_status = poll_resp.status();
        let poll_text = poll_resp.text().await.unwrap_or_default();
        if !poll_status.is_success() {
            bail!("job poll failed ({poll_status}): {poll_text}");
        }
        let job_val: serde_json::Value = serde_json::from_str(&poll_text)
            .with_context(|| format!("invalid JSON from /jobs/{job_id}: {poll_text}"))?;
        let st = job_val.get("status").and_then(|v| v.as_str()).unwrap_or("");
        if matches!(st, "completed" | "failed" | "cancelled" | "timed_out") {
            println!("{poll_text}");
            return Ok(());
        }
    }
}

fn resolve_delegate_token(
    cfg: &ResolvedConfig,
    token_name: Option<&str>,
    profile: &str,
) -> Result<(String, String)> {
    let http_cfg = cfg
        .raw
        .http
        .as_ref()
        .filter(|h| h.enabled)
        .context("http.enabled is false in config")?;
    let tokens = resolve_http_tokens(cfg);
    let found = if let Some(want) = token_name {
        tokens.iter().find(|(t, _)| t.name == want)
    } else {
        tokens.iter().find(|(t, _)| {
            t.profiles.iter().any(|p| p == profile)
                && t.targets
                    .iter()
                    .any(|allowed| allowed == "delegate" || allowed == "isolated")
        })
    };
    let (_, secret) = found.context(
        "no matching scoped HTTP token for delegate/isolated target found in config/secrets.env",
    )?;
    Ok((http_cfg.bind.clone(), secret.clone()))
}

/// Validate a `tau ...` argv (as referenced in generated hints/docs) against the real clap CLI.
/// A missing required argument still counts as valid: the command path exists.
fn validate_tau_command_argv(argv: &[String]) -> Result<(), String> {
    use clap::error::ErrorKind;
    match Cli::try_parse_from(argv) {
        Ok(_) => Ok(()),
        Err(err) => match err.kind() {
            ErrorKind::DisplayHelp
            | ErrorKind::DisplayVersion
            | ErrorKind::MissingRequiredArgument
            | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => Ok(()),
            _ => Err(err
                .to_string()
                .lines()
                .next()
                .unwrap_or("parse error")
                .trim_start_matches("error: ")
                .to_string()),
        },
    }
}

/// Render `GET /jobs/{job_id}` JSON as compact human-readable `tau job show` output.
fn format_job_status_text(val: &serde_json::Value) -> String {
    let field = |k: &str| val.get(k).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let mut lines = vec![
        format!("job:      {}", field("job_id").unwrap_or("-")),
        format!("status:   {}", field("status").unwrap_or("-")),
        format!("backend:  {}", field("backend_id").unwrap_or("-")),
        format!("profile:  {}", field("profile_name").unwrap_or("-")),
    ];
    if let Some(attempt) = val.get("attempt").and_then(|v| v.as_u64()) {
        lines.push(format!("attempt:  {attempt}"));
    }
    if let Some(activity) = field("current_activity") {
        lines.push(format!("activity: {activity}"));
    }
    match field("result_path") {
        Some(p) => lines.push(format!("report:   {p}")),
        None => {
            if let (Some(ws), Some(jid)) = (field("workspace"), field("job_id")) {
                lines.push(format!("report:   {ws}/.tau-jobs/{jid}.md (pending)"));
            }
        }
    }
    if let Some(prompt) = field("prompt_preview") {
        lines.push(format!("prompt:   {prompt}"));
    }
    if let Some(summary) = field("result_preview") {
        lines.push(format!("summary:  {summary}"));
    }
    lines.join("\n")
}

fn resolve_job_http_token(
    cfg: &ResolvedConfig,
    token_name: Option<&str>,
    token_env: Option<&str>,
    profile: Option<&str>,
    require_delegate_scope: bool,
) -> Result<(String, String)> {
    let http_cfg = cfg
        .raw
        .http
        .as_ref()
        .filter(|h| h.enabled)
        .context("http.enabled is false in config")?;
    if let Some(env_key) = token_env {
        let tok = cfg
            .gateway_secrets
            .get(env_key)
            .cloned()
            .or_else(|| std::env::var(env_key).ok())
            .filter(|v| !v.is_empty())
            .with_context(|| format!("missing token in env/secrets '{env_key}'"))?;
        return Ok((http_cfg.bind.clone(), tok));
    }
    let tokens = resolve_http_tokens(cfg);
    let found = if let Some(want) = token_name {
        tokens.iter().find(|(t, _)| t.name == want)
    } else {
        tokens
            .iter()
            .find(|(t, _)| {
                let prof_ok = profile
                    .map(|p| t.profiles.iter().any(|allowed| allowed == p))
                    .unwrap_or(true);
                let target_ok = !require_delegate_scope
                    || t.targets
                        .iter()
                        .any(|allowed| allowed == "delegate" || allowed == "isolated");
                prof_ok && target_ok
            })
            .or_else(|| {
                if require_delegate_scope {
                    None
                } else {
                    tokens.first()
                }
            })
    };
    let (_, secret) = found.context(
        "no matching scoped HTTP token found in config/secrets.env",
    )?;
    Ok((http_cfg.bind.clone(), secret.clone()))
}

fn parse_hub_tz(tz_name: &str) -> Result<Tz> {
    tz_name
        .trim()
        .parse::<Tz>()
        .map_err(|_| anyhow::anyhow!("invalid hub.timezone '{tz_name}'"))
}

fn is_past_until_date(until_raw: &str, tz: Tz, now_utc: DateTime<Utc>) -> Result<bool> {
    let until_date = NaiveDate::parse_from_str(until_raw.trim(), "%Y-%m-%d")
        .with_context(|| format!("invalid --until date '{until_raw}' (expected YYYY-MM-DD)"))?;
    let today = now_utc.with_timezone(&tz).date_naive();
    Ok(today > until_date)
}

fn compute_period_idempotency_key(
    prefix: &str,
    period: &str,
    tz: Tz,
    now_utc: DateTime<Utc>,
) -> Result<String> {
    let local = now_utc.with_timezone(&tz);
    let suffix = match period.trim().to_ascii_lowercase().as_str() {
        "daily" => local.format("%Y-%m-%d").to_string(),
        "hourly" => local.format("%Y-%m-%d-%H").to_string(),
        "weekly" => local.format("%G-W%V").to_string(),
        other => bail!("invalid --idempotency-period '{other}' (expected daily|hourly|weekly)"),
    };
    Ok(format!("{}:{suffix}", prefix.trim()))
}

fn parse_int_gt_zero_gate_value(gate_stdout: &str, gate_json_key: Option<&str>) -> i64 {
    if let Ok(n) = gate_stdout.trim().parse::<i64>() {
        return n;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(gate_stdout) {
        if let Some(key_path) = gate_json_key.map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(extracted) = extract_json_dot_path(&val, key_path) {
                if let Ok(n) = extracted.trim().parse::<i64>() {
                    return n;
                }
            }
        }
        if let Some(n) = val.get("total_issues").and_then(|v| v.as_i64()) {
            return n;
        }
    }
    0
}

fn extract_json_dot_path(val: &serde_json::Value, key_path: &str) -> Result<String> {
    let mut cur = val;
    for seg in key_path.split('.') {
        if seg.is_empty() {
            bail!("invalid empty segment in --gate-json-key '{key_path}'");
        }
        cur = match cur {
            serde_json::Value::Object(map) => map
                .get(seg)
                .with_context(|| format!("JSON key segment '{seg}' not found in '{key_path}'"))?,
            serde_json::Value::Array(arr) => {
                let idx: usize = seg.parse().with_context(|| {
                    format!("expected array index for segment '{seg}' in '{key_path}'")
                })?;
                arr.get(idx)
                    .with_context(|| format!("array index {idx} out of bounds in '{key_path}'"))?
            }
            _ => bail!(
                "cannot traverse segment '{seg}' on non-container JSON value in '{key_path}'"
            ),
        };
    }
    Ok(match cur {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    })
}

fn parse_timestamp_arg(raw: &str) -> Result<i64> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("timestamp must not be empty");
    }
    if let Ok(unix_secs) = s.parse::<i64>() {
        return Ok(unix_secs);
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(dt.timestamp());
    }
    if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let dt = date
            .and_hms_opt(0, 0, 0)
            .context("failed to construct midnight UTC timestamp")?;
        return Ok(dt.and_utc().timestamp());
    }
    bail!("invalid timestamp '{raw}' (expected Unix seconds, RFC3339, or YYYY-MM-DD)")
}

fn run_skills_command(config_path: &Path, action: SkillsAction) -> Result<()> {
    match action {
        SkillsAction::Audit {
            dir,
            profile,
            json: as_json,
        } => {
            let roots: Vec<PathBuf> = if let Some(d) = dir {
                vec![expand_tilde(&d)?]
            } else {
                let cfg = ResolvedConfig::load(config_path).with_context(|| {
                    format!(
                        "failed to load {} (pass --dir <path> to audit without config.toml)",
                        config_path.display()
                    )
                })?;
                let mut ws_roots = Vec::new();
                for (name, pcfg) in &cfg.raw.profiles {
                    if !pcfg.enabled {
                        continue;
                    }
                    if let Some(ref filter) = profile {
                        if name != filter {
                            continue;
                        }
                    }
                    if let Ok(ws) = expand_tilde_str(&pcfg.workspace) {
                        ws_roots.push(ws);
                    }
                }
                ws_roots
            };

            let report = audit_skill_roots(&roots)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_skills_audit_report(&report));
            }
            if !report.ok {
                std::process::exit(1);
            }
            Ok(())
        }
    }
}

fn build_browser_mcp_add_args(
    name: &str,
    cdp_url: &str,
    background_new_pages: bool,
) -> Result<Vec<String>> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty()
        || !trimmed_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        bail!("invalid MCP server name '{name}' (expected [A-Za-z0-9._-]+)");
    }
    let trimmed_url = cdp_url.trim().trim_end_matches('/');
    if !trimmed_url.starts_with("http://") && !trimmed_url.starts_with("https://") {
        bail!("--cdp-url must start with http:// or https:// (got '{cdp_url}')");
    }
    let mut args = vec![
        "mcp".to_string(),
        "add".to_string(),
        trimmed_name.to_string(),
        "--".to_string(),
        "npx".to_string(),
        "-y".to_string(),
        "chrome-devtools-mcp@latest".to_string(),
        format!("--browser-url={trimmed_url}"),
    ];
    if background_new_pages {
        args.push("--background-new-pages".to_string());
    }
    Ok(args)
}

async fn run_browser_command(config_path: &Path, action: BrowserAction) -> Result<()> {
    match action {
        BrowserAction::Setup {
            local,
            ssh,
            remote_cmd,
            backend_name,
            cdp_url,
            name,
            background_new_pages,
            model,
            idle_timeout,
            op_vault,
            set_default,
            profile,
            download,
            dry_run,
        } => {
            if local {
                return run_local_browser_setup(&LocalBrowserSetupOptions {
                    config_path: config_path.to_path_buf(),
                    cdp_url,
                    model,
                    idle_timeout,
                    op_vault,
                    set_default,
                    profile,
                    download,
                    dry_run,
                })
                .await;
            }
            if let Some(ssh_target) = ssh {
                return run_remote_browser_setup(&RemoteBrowserSetupOptions {
                    config_path: config_path.to_path_buf(),
                    ssh_target,
                    remote_cmd,
                    backend_name,
                    set_default,
                    profile,
                    dry_run,
                })
                .await;
            }

            let resolved_url = match cdp_url.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                Some(u) => u,
                None => ResolvedConfig::load(config_path)
                    .ok()
                    .and_then(|c| c.raw.browser)
                    .and_then(|b| b.cdp_url)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .context(
                        "--cdp-url is required (or set `[browser] cdp_url = \"http://127.0.0.1:9333\"` in config.toml)",
                    )?,
            };

            let args = build_browser_mcp_add_args(&name, &resolved_url, background_new_pages)?;
            let agy_bin = tau::init::detect_binary("agy")
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "agy".to_string());

            let rendered_cmd = format!("{agy_bin} {}", args.join(" "));
            if dry_run {
                println!("{rendered_cmd}");
                return Ok(());
            }

            println!("Running: {rendered_cmd}");
            let status = StdCommand::new(&agy_bin)
                .args(&args)
                .status()
                .with_context(|| format!("failed to execute `{agy_bin}`"))?;
            if !status.success() {
                bail!(
                    "`agy mcp add` exited with status {:?}",
                    status.code()
                );
            }
            println!(
                "Registered MCP server '{name}' -> {resolved_url}. Add `[browser]\\ncdp_url = \"{resolved_url}\"` to config.toml to enable `tau doctor` CDP checks."
            );
            Ok(())
        }
    }
}

fn resolve_state_db_path(explicit_db: Option<PathBuf>, config_path: &Path) -> Result<PathBuf> {
    if let Some(p) = explicit_db {
        return expand_tilde(&p);
    }
    if let Ok(cfg) = ResolvedConfig::load(config_path) {
        return Ok(cfg.state_db_path);
    }
    expand_tilde_str("~/.local/state/tau/tau.sqlite")
}

async fn run_kv_command(state_db_path: &Path, ns: &str, action: KvAction) -> Result<()> {
    tau::db::validate_kv_namespace(ns)?;
    let db = Db::open(state_db_path)?;
    match action {
        KvAction::Get { key, json: as_json } => {
            let val = db.kv_get(ns, &key).await?;
            match val {
                Some(v) => {
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "namespace": ns,
                                "key": key,
                                "found": true,
                                "value": v,
                            }))?
                        );
                    } else {
                        println!("{v}");
                    }
                    Ok(())
                }
                None => {
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "namespace": ns,
                                "key": key,
                                "found": false,
                                "value": null,
                            }))?
                        );
                    }
                    std::process::exit(1);
                }
            }
        }
        KvAction::Set {
            key,
            value,
            json: as_json,
        } => {
            db.kv_set(ns, &key, value.clone()).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "namespace": ns,
                        "key": key,
                        "value": value,
                    }))?
                );
            } else {
                println!("ok");
            }
            Ok(())
        }
        KvAction::Del { key, json: as_json } => {
            let deleted = db.kv_del(ns, &key).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "namespace": ns,
                        "key": key,
                        "deleted": deleted,
                    }))?
                );
            } else if deleted {
                println!("deleted");
            } else {
                println!("not_found");
            }
            Ok(())
        }
        KvAction::List { json: as_json } => {
            let rows = db.kv_list(ns).await?;
            if as_json {
                let mut entries = std::collections::BTreeMap::new();
                for (k, v) in rows {
                    entries.insert(k, v);
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "namespace": ns,
                        "entries": entries,
                    }))?
                );
            } else if rows.is_empty() {
                println!("(empty)");
            } else {
                for (k, v) in rows {
                    println!("{k}={v}");
                }
            }
            Ok(())
        }
    }
}

async fn run_intent_command(state_db_path: &Path, action: IntentAction) -> Result<()> {
    let db = Db::open(state_db_path)?;
    match action {
        IntentAction::Add {
            profile,
            trigger,
            note,
            id,
            max_fires,
            cooldown_secs,
            ttl_days,
            json: as_json,
        } => {
            let trig = trigger.trim();
            let act = note.trim();
            if trig.is_empty() {
                bail!("--trigger cannot be empty");
            }
            if act.is_empty() {
                bail!("--note cannot be empty");
            }
            let now = unix_now();
            let expires_at = if ttl_days <= 0 {
                0
            } else {
                now.saturating_add(ttl_days.saturating_mul(86_400))
            };
            let intent_id = id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let short = &uuid::Uuid::new_v4().simple().to_string()[..8];
                    format!("int-{short}")
                });
            let row = StandingIntentRow {
                id: intent_id.clone(),
                profile_name: profile.trim().to_string(),
                trigger_terms: trig.to_string(),
                action_note: act.to_string(),
                max_fires,
                fire_count: 0,
                cooldown_secs: cooldown_secs.max(0),
                last_fired_at: 0,
                created_at: now,
                expires_at,
                enabled: true,
            };
            db.insert_standing_intent(row.clone()).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&row)?);
            } else {
                println!(
                    "added standing intent {} (profile={}, trigger={:?})",
                    row.id, row.profile_name, row.trigger_terms
                );
            }
            Ok(())
        }
        IntentAction::List {
            profile,
            all,
            json: as_json,
        } => {
            let rows = db.list_standing_intents(profile, all).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else if rows.is_empty() {
                println!("(no standing intents)");
            } else {
                for r in rows {
                    let fires = if r.max_fires == 0 {
                        format!("{}/∞", r.fire_count)
                    } else {
                        format!("{}/{}", r.fire_count, r.max_fires)
                    };
                    println!(
                        "{} [profile={}, fires={}] trigger={:?} -> {}",
                        r.id, r.profile_name, fires, r.trigger_terms, r.action_note
                    );
                }
            }
            Ok(())
        }
        IntentAction::Remove { id, json: as_json } => {
            let removed = db.remove_standing_intent(id.clone()).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "removed": removed,
                    }))?
                );
            } else if removed {
                println!("removed {id}");
            } else {
                println!("not_found");
            }
            Ok(())
        }
    }
}

async fn run_schedule_command(
    state_db_path: &Path,
    config_path: &Path,
    action: ScheduleAction,
) -> Result<()> {
    let default_tz = expand_tilde(config_path)
        .ok()
        .and_then(|p| ResolvedConfig::load(&p).ok())
        .map(|c| c.raw.hub.timezone.clone())
        .unwrap_or_else(|| "UTC".to_string());

    match action {
        ScheduleAction::Add(args) => {
            let ScheduleAddArgs {
                profile,
                cron,
                prompt,
                id,
                target,
                tz,
                disabled,
                json: as_json,
            } = *args;
            let norm_target = target.trim().to_ascii_lowercase();
            if norm_target != "isolated" && norm_target != "active_chat" {
                bail!("invalid --target '{target}' (expected isolated|active_chat)");
            }
            let prompt_trimmed = prompt.trim();
            if prompt_trimmed.is_empty() {
                bail!("--prompt cannot be empty");
            }
            tau::kanban::lint_prompt_is_compliant(prompt_trimmed)?;
            let tz_str = tz.unwrap_or_else(|| default_tz.clone());
            let parsed_tz = resolve_schedule_tz(&tz_str, &default_tz)?;
            let now = unix_now();
            let next_run_at = compute_next_run_unix(&cron, parsed_tz, now)?;
            let sched_id = id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let short = &uuid::Uuid::new_v4().simple().to_string()[..8];
                    format!("sched-{short}")
                });
            let row = ScheduleRow {
                id: sched_id.clone(),
                profile_name: profile.trim().to_string(),
                target: norm_target.clone(),
                cron_expr: cron.trim().to_string(),
                timezone: parsed_tz.name().to_string(),
                prompt: prompt_trimmed.to_string(),
                next_run_at,
                last_run_at: 0,
                missed_count: 0,
                quota_hold_until: 0,
                consecutive_errors: 0,
                last_error_sig: None,
                incident_acked_until: 0,
                session_bound: norm_target == "active_chat",
                enabled: !disabled,
                created_at: now,
                updated_at: now,
            };
            let db = Db::open(state_db_path)?;
            db.insert_schedule(row.clone()).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&row)?);
            } else {
                let next_iso = DateTime::<Utc>::from_timestamp(row.next_run_at, 0)
                    .map(|dt| dt.with_timezone(&parsed_tz).to_rfc3339())
                    .unwrap_or_else(|| row.next_run_at.to_string());
                println!(
                    "saved schedule {} (profile={}, cron={:?}, tz={}, next={})",
                    row.id, row.profile_name, row.cron_expr, row.timezone, next_iso
                );
            }
            Ok(())
        }
        ScheduleAction::List {
            profile,
            all,
            json: as_json,
        } => {
            let db = Db::open(state_db_path)?;
            let rows = db.list_schedules(profile, all).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else if rows.is_empty() {
                println!("(no schedules)");
            } else {
                for r in rows {
                    let state = if r.enabled { "enabled" } else { "disabled" };
                    let tz = resolve_schedule_tz(&r.timezone, &default_tz).unwrap_or(chrono_tz::UTC);
                    let next_iso = DateTime::<Utc>::from_timestamp(r.next_run_at, 0)
                        .map(|dt| dt.with_timezone(&tz).format("%Y-%m-%d %H:%M %Z").to_string())
                        .unwrap_or_else(|| r.next_run_at.to_string());
                    let err_suffix = if r.consecutive_errors > 0 {
                        format!(", errors={}", r.consecutive_errors)
                    } else {
                        String::new()
                    };
                    println!(
                        "{} [{state}, profile={}, target={}, cron={:?}, next={}{err_suffix}] {}",
                        r.id,
                        r.profile_name,
                        r.target,
                        r.cron_expr,
                        next_iso,
                        r.prompt.chars().take(72).collect::<String>()
                    );
                }
            }
            Ok(())
        }
        ScheduleAction::Enable { id, json: as_json } => {
            let db = Db::open(state_db_path)?;
            let Some(sched) = db.get_schedule(id.clone()).await? else {
                bail!("schedule '{id}' not found");
            };
            let tz = resolve_schedule_tz(&sched.timezone, &default_tz)?;
            let next_run_at = compute_next_run_unix(&sched.cron_expr, tz, unix_now())?;
            db.set_schedule_enabled(id.clone(), true, Some(next_run_at))
                .await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "enabled": true,
                        "next_run_at": next_run_at,
                    }))?
                );
            } else {
                println!("enabled {id} (next_run_at={next_run_at})");
            }
            Ok(())
        }
        ScheduleAction::Disable { id, json: as_json } => {
            let db = Db::open(state_db_path)?;
            let updated = db.set_schedule_enabled(id.clone(), false, None).await?;
            if !updated {
                bail!("schedule '{id}' not found");
            }
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "enabled": false,
                    }))?
                );
            } else {
                println!("disabled {id}");
            }
            Ok(())
        }
        ScheduleAction::Remove { id, json: as_json } => {
            let db = Db::open(state_db_path)?;
            let removed = db.remove_schedule(id.clone()).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "removed": removed,
                    }))?
                );
            } else if removed {
                println!("removed {id}");
            } else {
                println!("not_found");
            }
            Ok(())
        }
        ScheduleAction::Ack {
            id,
            hours,
            json: as_json,
        } => {
            let db = Db::open(state_db_path)?;
            let acked_until = unix_now().saturating_add((hours.max(1) as i64).saturating_mul(3600));
            let updated = db.ack_schedule_incident(id.clone(), acked_until).await?;
            if !updated {
                bail!("schedule '{id}' not found");
            }
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "incident_acked_until": acked_until,
                    }))?
                );
            } else {
                println!("acknowledged alerts for {id} for {hours}h");
            }
            Ok(())
        }
        ScheduleAction::RunNow {
            id,
            token_name,
            json: as_json,
        } => {
            let db = Db::open(state_db_path)?;
            let Some(sched) = db.get_schedule(id.clone()).await? else {
                bail!("schedule '{id}' not found");
            };
            let cfg_path = expand_tilde(config_path)?;
            let cfg = ResolvedConfig::load(&cfg_path)?;
            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &sched.profile_name,
                None,
                false,
            )?;
            let url = format!("http://{bind}/schedules/run");
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&json!({ "schedule_id": id }))
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("schedule run-now failed ({status}): {resp_text}");
            }
            if as_json {
                println!("{resp_text}");
            } else {
                let parsed: serde_json::Value =
                    serde_json::from_str(&resp_text).unwrap_or_else(|_| json!({"raw": resp_text}));
                println!(
                    "schedule {} -> {}",
                    sched.id,
                    parsed
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("ok")
                );
                if let Some(preview) = parsed.get("output_preview").and_then(|v| v.as_str()) {
                    println!("{preview}");
                }
            }
            Ok(())
        }
    }
}

fn resolve_board_db_path(explicit_db: Option<PathBuf>, config_path: &Path) -> Result<PathBuf> {
    if let Some(p) = explicit_db {
        return expand_tilde(&p);
    }
    if let Ok(cfg) = ResolvedConfig::load(config_path) {
        if let Some(board_db) = cfg.raw.kanban.as_ref().and_then(|k| k.board_db.as_deref()) {
            return expand_tilde_str(board_db);
        }
    }
    expand_tilde_str("~/.local/state/tau/board.sqlite")
}

fn resolve_memory_db_path(
    explicit_db: Option<PathBuf>,
    cfg: Option<&ResolvedConfig>,
) -> Result<PathBuf> {
    if let Some(p) = explicit_db {
        return expand_tilde(&p);
    }
    if let Some(c) = cfg {
        return Ok(c.memory_db_path.clone());
    }
    expand_tilde_str("~/.local/state/tau/memory.sqlite")
}

fn run_memory_command(
    explicit_db: Option<PathBuf>,
    config_path: &Path,
    action: MemoryAction,
) -> Result<()> {
    let maybe_cfg = ResolvedConfig::load(config_path).ok();

    match action {
        MemoryAction::Get {
            path,
            from,
            lines,
            json: as_json,
        } => {
            let expanded = expand_tilde(&path)?;
            let slice = memory_get(&expanded, from, lines)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&slice)?);
            } else if slice.content.is_empty() {
                println!(
                    "({}: empty range {}-{} of {} lines)",
                    slice.path, slice.from_line, slice.to_line, slice.total_lines
                );
            } else {
                println!(
                    "# {} (lines {}-{} of {})",
                    slice.path, slice.from_line, slice.to_line, slice.total_lines
                );
                for (i, line) in slice.content.lines().enumerate() {
                    println!("{:>5}: {}", slice.from_line + i, line);
                }
            }
            Ok(())
        }
        MemoryAction::Supersede {
            file,
            old,
            new,
            json: as_json,
        } => {
            let expanded = expand_tilde(&file)?;
            let report = memory_supersede(&expanded, &old, &new, None)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "superseded {} occurrence in {} (archived to {})",
                    report.replacements, report.file, report.archive_path
                );
            }
            Ok(())
        }
        MemoryAction::Expire {
            workspace,
            dry_run,
            json: as_json,
        } => {
            let expanded = expand_tilde(&workspace)?;
            let today = if let Some(ref cfg) = maybe_cfg {
                if let Ok(tz) = parse_hub_tz(&cfg.raw.hub.timezone) {
                    Utc::now().with_timezone(&tz).date_naive()
                } else {
                    Utc::now().date_naive()
                }
            } else {
                Utc::now().date_naive()
            };
            let report = memory_expire(&expanded, today, dry_run)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.expired.is_empty() {
                println!("no expired lines found in {}", report.workspace);
            } else {
                let mode = if report.dry_run { "dry-run" } else { "expired" };
                println!("{} {} line(s):", mode, report.expired.len());
                for e in &report.expired {
                    println!("  {}:{} (expired {}): {}", e.file, e.line_number, e.expires_on, e.text);
                }
                if let Some(ref arch) = report.archive_path {
                    println!("archived to {arch}");
                }
            }
            Ok(())
        }
        MemoryAction::Search(args) => {
            let MemorySearchArgs {
                query,
                profile,
                source,
                since,
                limit,
                json: as_json,
            } = *args;
            let db_path = resolve_memory_db_path(explicit_db, maybe_cfg.as_ref())?;
            let store = MemoryStore::open(&db_path)?;
            let since_secs = match since.as_deref() {
                Some(raw) => Some(parse_duration_spec(raw)?),
                None => None,
            };
            let mut req = SearchRequest::new(&query);
            req.profile = profile;
            req.source = Some(source);
            req.since_secs = since_secs;
            req.limit = limit;
            if let Some(ref cfg) = maybe_cfg {
                req.decay_half_life_days = cfg.raw.memory.decay_half_life_days;
            }
            let hits = store.search(&req)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else if hits.is_empty() {
                println!("(no matches)");
            } else {
                for (i, h) in hits.iter().enumerate() {
                    println!(
                        "{}. [{}] ({}, score={:.3}) {}\n   {}\n   {}",
                        i + 1,
                        h.source,
                        h.profile,
                        h.score,
                        h.title,
                        h.path_or_id,
                        h.snippet
                    );
                }
            }
            Ok(())
        }
        MemoryAction::Reindex {
            profile,
            json: as_json,
        } => {
            let cfg = match maybe_cfg {
                Some(c) => c,
                None => ResolvedConfig::load(config_path)?,
            };
            let db_path = resolve_memory_db_path(explicit_db, Some(&cfg))?;
            let store = MemoryStore::open(&db_path)?;
            let report = store.reindex_from_config(&cfg, profile.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "reindexed {} (indexed={}, skipped={}, removed={}, board={})",
                    db_path.display(),
                    report.indexed,
                    report.skipped,
                    report.removed,
                    report.board_indexed
                );
            }
            Ok(())
        }
        MemoryAction::Stats {
            profile,
            json: as_json,
        } => {
            let db_path = resolve_memory_db_path(explicit_db, maybe_cfg.as_ref())?;
            let store = MemoryStore::open(&db_path)?;
            let mut workspaces = Vec::new();
            if let Some(ref cfg) = maybe_cfg {
                for (name, pcfg) in &cfg.raw.profiles {
                    if !pcfg.enabled {
                        continue;
                    }
                    if let Ok(ws) = expand_tilde_str(&pcfg.workspace) {
                        workspaces.push((name.clone(), ws));
                    }
                }
            }
            let report = store.stats(profile.as_deref(), &workspaces)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "memory_db={} size={}B total_docs={} by_source={:?}",
                    report.db_path, report.db_bytes, report.total_docs, report.by_source
                );
                for ws in &report.workspaces {
                    println!("workspace={} ({} daily logs):", ws.profile, ws.daily_log_count);
                    for f in &ws.files {
                        if !f.exists {
                            continue;
                        }
                        let warn_suffix = f
                            .warning
                            .as_deref()
                            .map(|w| format!(" [WARN: {w}]"))
                            .unwrap_or_default();
                        println!("  {:<14} {} bytes, {} words{}", f.name, f.bytes, f.words, warn_suffix);
                    }
                }
            }
            Ok(())
        }
        MemoryAction::Prune {
            older_than,
            json: as_json,
        } => {
            let db_path = resolve_memory_db_path(explicit_db, maybe_cfg.as_ref())?;
            let store = MemoryStore::open(&db_path)?;
            let secs = parse_duration_spec(&older_than)?;
            let deleted = store.prune(secs, unix_now())?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "deleted": deleted,
                        "older_than": older_than,
                    }))?
                );
            } else {
                println!("pruned {deleted} turn record(s) older than {older_than}");
            }
            Ok(())
        }
    }
}

async fn run_board_command(
    board_db_path: &Path,
    config_path: &Path,
    action: BoardAction,
) -> Result<()> {
    let store = BoardStore::open(board_db_path)?;

    match action {
        BoardAction::Create(args) => {
            let BoardCreateArgs {
                title,
                id,
                notes,
                assignee,
                priority,
                origin,
                labels,
                parents,
                schedule,
                deadline,
                idempotency_key,
                status,
                verify_cmd,
                json: as_json,
            } = *args;
            if let Some(ref orig) = origin {
                if tau::bugs::is_reserved_self_heal_origin(orig) {
                    bail!("origin '{orig}' is reserved for daemon self-heal and cannot be forged via CLI");
                }
            }
            let untrusted_origin = tau::bugs::is_untrusted_card_origin(origin.as_deref());
            if let Some(reason) = tau::update::detect_agent_approval_context(config_path).await {
                for lbl in &labels {
                    if tau::bugs::is_reserved_self_heal_add_label(lbl) {
                        bail!(
                            "refusing reserved self-heal label '{lbl}' from agent context ({reason})"
                        );
                    }
                    if untrusted_origin
                        && matches!(lbl.trim().to_ascii_lowercase().as_str(), "bug" | "ux")
                    {
                        bail!(
                            "refusing label '{lbl}' on untrusted origin card from agent context ({reason})"
                        );
                    }
                }
            }
            let scheduled_at = match schedule.as_deref() {
                Some(raw) => Some(parse_timestamp_arg(raw)?),
                None => None,
            };
            let deadline_at = match deadline.as_deref() {
                Some(raw) => Some(parse_timestamp_arg(raw)?),
                None => None,
            };
            let card = store.create(CreateTaskInput {
                id,
                title,
                notes,
                status,
                assignee,
                priority: Some(priority),
                origin,
                idempotency_key,
                scheduled_at,
                deadline_at,
                max_retries: None,
                created_by_card_id: None,
                labels,
                parent_ids: parents,
                actor: Some("cli".to_string()),
                verify_cmd,
            })?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::List(args) => {
            let BoardListArgs {
                status,
                assignee,
                label,
                limit,
                json: as_json,
                exit_nonzero_if_empty,
            } = *args;
            let cards = store.list_with_limit(
                status.as_deref(),
                assignee.as_deref(),
                label.as_deref(),
                limit,
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&cards)?);
            } else if cards.is_empty() {
                println!("(no cards)");
            } else {
                for card in &cards {
                    print_card_brief(card);
                }
            }
            if exit_nonzero_if_empty && cards.is_empty() {
                std::process::exit(1);
            }
            Ok(())
        }
        BoardAction::Show { id, json: as_json } => {
            let card = store.show(&id)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_detail(&card);
            }
            Ok(())
        }
        BoardAction::Claim(args) => {
            let BoardClaimArgs {
                id,
                worker,
                lease_secs,
                json: as_json,
            } = *args;
            let claimed = store.claim(&id, &worker, lease_secs)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "worker": worker,
                        "claimed": claimed,
                    }))?
                );
            } else if claimed {
                println!("claimed {id} for {worker} (lease {lease_secs}s)");
            } else {
                println!("not claimed: {id}");
            }
            Ok(())
        }
        BoardAction::Complete(args) => {
            let BoardCompleteArgs {
                id,
                proof,
                summary,
                actor,
                json: as_json,
            } = *args;
            let card = store.complete(&id, proof.as_deref(), summary.as_deref(), &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Comment(args) => {
            let BoardCommentArgs {
                id,
                text,
                author,
                json: as_json,
            } = *args;
            store.comment(&id, &author, &text)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "id": id,
                        "author": author,
                    }))?
                );
            } else {
                println!("commented on {id}");
            }
            Ok(())
        }
        BoardAction::Label(args) => {
            let BoardLabelArgs {
                id,
                add,
                rm,
                json: as_json,
            } = *args;
            if add.is_empty() && rm.is_empty() {
                bail!("specify at least one --add or --rm label");
            }
            if let Some(reason) = tau::update::detect_agent_approval_context(config_path).await {
                let target_untrusted = store
                    .show(&id)
                    .ok()
                    .is_some_and(|c| tau::bugs::is_untrusted_card_origin(c.origin.as_deref()));
                for lbl in &add {
                    if tau::bugs::is_reserved_self_heal_add_label(lbl) {
                        bail!(
                            "refusing to add reserved self-heal label '{lbl}' from agent context ({reason})"
                        );
                    }
                    if target_untrusted
                        && matches!(lbl.trim().to_ascii_lowercase().as_str(), "bug" | "ux")
                    {
                        bail!(
                            "refusing to add label '{lbl}' to untrusted origin card from agent context ({reason})"
                        );
                    }
                }
                for lbl in &rm {
                    if tau::bugs::is_reserved_self_heal_stop_label(lbl) {
                        bail!(
                            "refusing to remove self-heal stop label '{lbl}' from agent context ({reason})"
                        );
                    }
                }
            }
            for lbl in &add {
                store.add_label(&id, lbl)?;
            }
            for lbl in &rm {
                store.remove_label(&id, lbl)?;
            }
            let card = store.show(&id)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                println!("{}: labels={:?}", card.id, card.labels);
            }
            Ok(())
        }
        BoardAction::Redate(args) => {
            let BoardRedateArgs {
                id,
                at,
                actor,
                json: as_json,
            } = *args;
            let ts = parse_timestamp_arg(&at)?;
            let card = store.redate(&id, ts, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Unblock(args) => {
            let BoardUnblockArgs {
                id,
                actor,
                json: as_json,
            } = *args;
            let card = store.unblock(&id, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Approve(args) => {
            let BoardApproveArgs {
                id,
                note,
                actor,
                json: as_json,
            } = *args;
            if let Some(reason) = tau::update::detect_agent_approval_context(config_path).await {
                bail!(
                    "refusing `tau board approve` from non-owner agent/daemon context ({reason}); P0-2 requires a direct local owner shell or Telegram `/board approve {id}`"
                );
            }
            let card = store.approve(&id, &actor, note.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Answer(args) => {
            let BoardAnswerArgs {
                id,
                text,
                actor,
                json: as_json,
            } = *args;
            let card = store.answer(&id, &text, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Quarantine(args) => {
            let BoardQuarantineArgs {
                id,
                reason,
                label,
                json: as_json,
            } = *args;
            store.quarantine(&id, &reason, &label)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "id": id,
                        "label": label,
                    }))?
                );
            } else {
                println!("quarantined {id} ({label})");
            }
            Ok(())
        }
        BoardAction::Release {
            worker,
            json: as_json,
        } => {
            let released = store.release_for_worker(&worker)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "worker": worker,
                        "released": released,
                    }))?
                );
            } else {
                println!("released {released} card(s) for {worker}");
            }
            Ok(())
        }
        BoardAction::WakeDue {
            limit,
            json: as_json,
        } => {
            let woken = store.wake_due(limit)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json!({ "woken": woken }))?);
            } else {
                println!("woken {woken} scheduled card(s)");
            }
            Ok(())
        }
        BoardAction::ReapExpired { json: as_json } => {
            let reaped = store.reap_expired(None)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "reaped": reaped }))?
                );
            } else {
                println!("reaped {reaped} expired lease(s)");
            }
            Ok(())
        }
        BoardAction::Stats { json: as_json } => {
            let stats = store.stats()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!("total={}", stats.total);
                for (status, count) in &stats.by_status {
                    println!("  {status}: {count}");
                }
            }
            Ok(())
        }
        BoardAction::Health {
            json: as_json,
            count: only_count,
        } => {
            let tau_state_db = ResolvedConfig::load(config_path)
                .ok()
                .map(|c| c.state_db_path)
                .or_else(|| {
                    let sibling = board_db_path.with_file_name("tau.sqlite");
                    sibling.is_file().then_some(sibling)
                });
            let report = store.health_audit(unix_now(), tau_state_db.as_deref())?;
            if only_count {
                println!("{}", report.total_issues);
            } else if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_board_health_text(&report));
            }
            Ok(())
        }
        BoardAction::ImportHermes(args) => {
            let BoardImportHermesArgs {
                kanban_db,
                meta_db,
                json: as_json,
            } = *args;
            let kanban_expanded = expand_tilde(&kanban_db)?;
            let meta_expanded = match meta_db {
                Some(p) => Some(expand_tilde(&p)?),
                None => None,
            };
            let report = store.import_legacy_hermes(&kanban_expanded, meta_expanded.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "imported tasks={} skipped={} labels={} comments={} proofs={} links={}",
                    report.tasks_imported,
                    report.tasks_skipped,
                    report.labels_imported,
                    report.comments_imported,
                    report.proofs_imported,
                    report.links_imported,
                );
            }
            Ok(())
        }
    }
}

fn print_card_brief(card: &BoardCard) {
    let assignee = if card.assignee.is_empty() {
        "-"
    } else {
        card.assignee.as_str()
    };
    println!(
        "{}\t[{}]\t({})\t{}\t{}",
        card.id, card.status, card.priority, assignee, card.title
    );
}

fn print_card_detail(card: &BoardCard) {
    println!("ID:       {}", card.id);
    println!("Title:    {}", card.title);
    println!("Status:   {}", card.status);
    println!("Priority: {}", card.priority);
    if !card.assignee.is_empty() {
        println!("Assignee: {}", card.assignee);
    }
    if let Some(ref origin) = card.origin {
        println!("Origin:   {origin}");
    }
    if let (Some(ts), Some(ref by)) = (card.approved_at, &card.approved_by) {
        println!("Approved: {by} @ {ts}");
    }
    if !card.labels.is_empty() {
        println!("Labels:   {}", card.labels.join(", "));
    }
    if !card.parent_ids.is_empty() {
        println!("Parents:  {}", card.parent_ids.join(", "));
    }
    if !card.child_ids.is_empty() {
        println!("Children: {}", card.child_ids.join(", "));
    }
    if let Some(ts) = card.scheduled_at {
        println!("Schedule: {ts}");
    }
    if let Some(ts) = card.deadline_at {
        println!("Deadline: {ts}");
    }
    if !card.notes.trim().is_empty() {
        println!("\nNotes:\n{}", card.notes.trim());
    }
    if !card.proofs.is_empty() {
        println!("\nProofs:");
        for p in &card.proofs {
            println!("  - {p}");
        }
    }
    if !card.comments.is_empty() {
        println!("\nComments:");
        for c in &card.comments {
            println!("  - {c}");
        }
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = sigterm.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

async fn run_daemon(cfg: Arc<ResolvedConfig>) -> Result<()> {
    let db = Db::open(&cfg.state_db_path)?;

    // Sync isolated managed `agy` permission profiles BEFORE spawning any ACP child processes.
    sync_all_managed_permissions(&cfg, None)
        .context("failed to synchronize managed agy permission profiles on startup")?;

    // Sync version-tagged managed instruction blocks in enabled profile workspaces (GEMINI.md / CLAUDE.md).
    // Best-effort per workspace: missing/read-only/run_as_user workspaces log a warning and never block startup.
    let doc_sync = sync_all_workspace_docs(&cfg, None, false);
    info!(
        version = %doc_sync.version,
        created = doc_sync.created_count(),
        updated = doc_sync.updated_count(),
        unchanged = doc_sync.unchanged_count(),
        skipped = doc_sync.skipped_count(),
        warnings = doc_sync.warning_count(),
        "synchronized workspace instruction docs on startup"
    );

    // Sync built-in Tau skills (e.g. short-brief-video) into enabled profile workspaces (`.agents/skills/`).
    // Preserves locally modified files without clobbering and never blocks startup.
    let skill_sync = sync_all_builtin_skills(&cfg, None, false);
    info!(
        version = %skill_sync.version,
        created = skill_sync.created_count(),
        updated = skill_sync.updated_count(),
        unchanged = skill_sync.unchanged_count(),
        preserved = skill_sync.modified_preserved_count(),
        skipped = skill_sync.skipped_count(),
        warnings = skill_sync.warning_count(),
        "synchronized built-in Tau skills on startup"
    );

    // Build all configured backends (ACP + HeadlessCli)
    let mut backend_map: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    for (id, bcfg) in &cfg.raw.backends {
        match bcfg.kind {
            BackendKind::Acp => {
                backend_map.insert(
                    id.clone(),
                    Arc::new(AcpBackend::new(
                        id.clone(),
                        bcfg.clone(),
                        cfg.raw.hub.max_warm_processes,
                    )),
                );
            }
            BackendKind::HeadlessCli => {
                backend_map.insert(
                    id.clone(),
                    Arc::new(HeadlessCliBackend::new(id.clone(), bcfg.clone())),
                );
            }
        }
    }
    let backends = Arc::new(backend_map);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // Idle ACP process reaper task
    let reaper_backends = Arc::clone(&backends);
    let idle_ttl = cfg.raw.hub.process_idle_ttl_secs;
    let mut reaper_rx = shutdown_rx.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = reaper_rx.changed() => break,
                _ = tokio::time::sleep(Duration::from_secs(60)) => {
                    for b in reaper_backends.values() {
                        b.reap_idle(idle_ttl).await;
                    }
                }
            }
        }
    });

    // Hub-wide bounded detached background worker pool shared by all profiles
    let job_manager = Arc::new(JobManager::new(
        db.clone(),
        cfg.raw.hub.max_background_workers,
    ));
    job_manager.set_shutdown_rx(shutdown_rx.clone());

    // Build runners for all enabled profiles (Telegram-interactive + headless webhook/Kanban profiles)
    let mut runners_map: HashMap<String, Arc<ProfileRunner>> = HashMap::new();
    let mut telegram_runners: Vec<Arc<ProfileRunner>> = Vec::new();
    let mut handles = Vec::new();
    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        let tg = if pcfg.telegram.is_some() {
            let token = cfg.telegram_token(name)?;
            Some(Arc::new(TelegramClient::new(name.clone(), token)?))
        } else {
            None
        };
        let has_telegram = tg.is_some();
        let runner = ProfileRunner::new_with_jobs(
            name.clone(),
            pcfg.clone(),
            Arc::clone(&cfg),
            db.clone(),
            Arc::clone(&backends),
            tg,
            Arc::clone(&job_manager),
        );
        runners_map.insert(name.clone(), Arc::clone(&runner));
        if has_telegram {
            telegram_runners.push(runner);
        } else {
            info!(profile = %name, run_as_user = ?pcfg.run_as_user, "headless profile active (HTTP trigger / Kanban only)");
        }
    }

    if runners_map.is_empty() {
        bail!("no enabled profiles found in config");
    }

    let runners = Arc::new(runners_map);

    // Phase 1 startup self-test (zero-quota, in-process, after sync-docs and before Telegram
    // polling): tracks perms_hash/cli_version in hub_kv, marks failing backends degraded with
    // fallback substitution, and files p0 bug cards without ever blocking daemon startup.
    let selftest_report = tau::selfcheck::apply_startup_selftest(&cfg, &db, &runners).await;
    info!(
        ok = selftest_report.ok,
        checked_pairs = selftest_report.checked_pairs,
        failed_pairs = selftest_report.failed_pairs,
        substitutions = selftest_report.substitutions.len(),
        "completed startup selftest"
    );

    // Reconcile any background jobs left non-terminal in SQLite from a prior daemon process
    // BEFORE accepting HTTP `/jobs` traffic or polling updates, then deliver missed notifications
    // asynchronously through the standard completion/orchestrator path.
    let reconciled_jobs = match job_manager.reconcile_stale_jobs_db().await {
        Ok(list) => list,
        Err(err) => {
            tracing::warn!(error = %err, "failed to reconcile stale background jobs on startup");
            Vec::new()
        }
    };

    for runner in telegram_runners {
        let rx = shutdown_rx.clone();
        handles.push(tokio::spawn(async move {
            if let Err(err) = runner.run_polling_loop(rx).await {
                error!(error = %err, "profile runner exited with error");
            }
        }));
    }

    if !reconciled_jobs.is_empty() {
        let jm_reconcile = Arc::clone(&job_manager);
        tokio::spawn(async move {
            jm_reconcile.deliver_reconciled_jobs(&reconciled_jobs).await;
        });
    }

    // Phase 4 Kanban dispatcher (native BoardStore or external board CLI; off by default)
    if let Some(ref kb_cfg) = cfg.raw.kanban {
        if kb_cfg.mode != KanbanMode::Off {
            let dispatcher = Arc::new(KanbanDispatcher::new(
                kb_cfg.clone(),
                db.clone(),
                Arc::clone(&runners),
            )?);
            let rx = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                dispatcher.run_loop(rx).await;
            }));
        }
    }

    // Self-Healing Phase 2 deterministic auto-trigger & fix dispatcher (`mode = "fix"` or `"merge"`)
    if cfg.raw.self_heal.mode.fix_enabled() {
        let self_heal_dispatcher = Arc::new(tau::self_heal::SelfHealDispatcher::new(
            Arc::clone(&cfg),
            db.clone(),
            Arc::clone(&runners),
            Arc::clone(&job_manager),
        ));
        let rx = shutdown_rx.clone();
        handles.push(tokio::spawn(async move {
            self_heal_dispatcher.run_loop(rx).await;
        }));
    }

    // Deferred quiet-hours notification delivery task
    tokio::spawn(run_deferred_delivery_loop(
        db.clone(),
        Arc::clone(&runners),
        shutdown_rx.clone(),
    ));

    // Lean built-in cron/interval scheduler loop (`schedules` table, zero heartbeats)
    handles.push(tokio::spawn(run_scheduler_loop(
        Arc::clone(&cfg),
        db.clone(),
        Arc::clone(&runners),
        shutdown_rx.clone(),
    )));

    // Built-in daily 0-LLM auto-update loop (always reconciles any pending restart marker on boot)
    handles.push(tokio::spawn(run_auto_update_loop(
        Arc::clone(&cfg),
        db.clone(),
        Arc::clone(&runners),
        Arc::clone(&job_manager),
        daemon_config_path(),
        shutdown_rx.clone(),
    )));

    // Localhost HTTP `/trigger`, `/send-message`, `/send-media`, `/usage`, and `/health` API
    if let Some(ref http_cfg) = cfg.raw.http {
        if http_cfg.enabled {
            let scoped_tokens = resolve_http_tokens(&cfg);
            let state = HttpState {
                config: Arc::clone(&cfg),
                db: db.clone(),
                runners: Arc::clone(&runners),
                allowed_hosts: http_cfg.allowed_hosts.clone(),
                scoped_tokens,
            };
            let bind = http_cfg.bind.clone();
            let max_body = http_cfg.max_body_bytes;
            let rx = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                if let Err(err) = serve_http(state, &bind, max_body, rx).await {
                    error!(error = %err, "HTTP server exited with error");
                }
            }));
        }
    }

    info!(hub = %cfg.raw.hub.name, profiles = runners.len(), "tau daemon running");

    wait_for_shutdown_signal().await;

    info!("shutting down tau...");
    job_manager.mark_shutting_down();
    let _ = shutdown_tx.send(true);
    for h in handles {
        let _ = h.await;
    }
    for b in backends.values() {
        b.shutdown().await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parity_test_config(ws: &std::path::Path, state: &std::path::Path) -> ResolvedConfig {
        let raw: tau::config::TauConfig = toml::from_str(&format!(
            r#"
[hub]
name = "hint-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]
[browser]
cdp_url = "http://127.0.0.1:9333"
sites = ["example.com"]

[peers.example_hub]
url = "http://127.0.0.1:7790"
token_env = "TAU_PEER_EXAMPLE_TOKEN"

[kanban]
mode = "live"
board_db = "{}"

[backends.agy_neon]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]

[backends.codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json", "--sandbox", "workspace-write"]

[backends.local_qwen_browser]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "agy_neon"
fallback_backends = ["claude_pro", "codex"]
browser_backend = "local_qwen_browser"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
            state.display(),
            state.with_file_name("board.sqlite").display(),
            ws.display()
        ))
        .expect("valid parity toml");
        ResolvedConfig::from_raw(raw).expect("valid parity config")
    }

    #[test]
    fn every_tau_command_in_generated_hints_parses_with_clap() {
        use tau::agy_perms::OrchestratorToolDialect;
        use tau::selfcheck::{check_hint_commands, generated_config_hints, generated_orchestrator_hints};

        let tmp = tempfile::TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let cfg = parity_test_config(&ws, &tmp.path().join("state/tau.sqlite"));
        let profile = &cfg.raw.profiles["main"];

        let mut checked = 0usize;
        for dialect in [
            OrchestratorToolDialect::Agy,
            OrchestratorToolDialect::Claude,
            OrchestratorToolDialect::Codex,
        ] {
            let mut hints = generated_orchestrator_hints("main", dialect);
            hints.extend(generated_config_hints(&cfg, "main", profile));
            for (_, text) in &hints {
                checked += tau::selfcheck::extract_tau_commands(text).len();
            }
            let findings = check_hint_commands(&hints, validate_tau_command_argv);
            assert!(findings.is_empty(), "{dialect:?}: {findings:#?}");
        }
        assert!(checked > 30, "expected many hint commands, saw {checked}");

        // The regression that started this: a hint for a nonexistent subcommand must fail.
        let bogus = vec![("bogus", format!("see `tau job {} <id>`", "frobnicate"))];
        assert_eq!(check_hint_commands(&bogus, validate_tau_command_argv).len(), 1);
        // `tau job show` is canonical and `status` stays a working alias.
        for sub in ["show", "status"] {
            let argv: Vec<String> = ["tau", "job", sub, "job-1a2b3c4d"].map(String::from).to_vec();
            assert!(validate_tau_command_argv(&argv).is_ok(), "{sub}");
        }
    }

    /// Walk the clap tree for a hint argv: every bare word in subcommand position must be a real
    /// subcommand (args/placeholders after a leaf command are not checked).
    fn tau_subcommand_path_ok(root: &clap::Command, argv: &[String]) -> Result<(), String> {
        let mut cmd = root;
        let mut i = 1;
        while i < argv.len() {
            let tok = argv[i].as_str();
            if tok.starts_with('-') {
                let name = tok.trim_start_matches('-').split('=').next().unwrap_or("");
                let takes_value = cmd
                    .get_arguments()
                    .chain(root.get_arguments())
                    .find(|a| {
                        a.get_long() == Some(name)
                            || a.get_short().is_some_and(|c| name.len() == 1 && name.starts_with(c))
                    })
                    .is_some_and(|a| a.get_action().takes_values());
                i += if takes_value && !tok.contains('=') { 2 } else { 1 };
                continue;
            }
            if !cmd.has_subcommands() {
                return Ok(());
            }
            match cmd.find_subcommand(tok) {
                Some(sub) => {
                    cmd = sub;
                    i += 1;
                }
                None if cmd.is_subcommand_required_set()
                    || cmd.get_positionals().next().is_none() =>
                {
                    return Err(format!("`{tok}` is not a subcommand of `{}`", cmd.get_name()));
                }
                None => return Ok(()),
            }
        }
        Ok(())
    }

    #[test]
    fn every_tau_command_mentioned_in_source_has_a_real_subcommand_path() {
        use clap::CommandFactory;
        use tau::selfcheck::{expand_hint_alternatives, extract_tau_commands, hint_command_argv};

        let root = Cli::command();
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![src_dir];
        let mut bad = Vec::new();
        let mut checked = 0usize;
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                for (lineno, line) in text.lines().enumerate() {
                    for cmd in extract_tau_commands(line) {
                        // Permission-rule globs and format placeholders are not CLI hints.
                        if cmd.contains('*')
                            || cmd.contains('{')
                            || cmd.contains('\\')
                            || cmd.contains(");")
                            || cmd.ends_with("...")
                        {
                            continue;
                        }
                        for argv in expand_hint_alternatives(&hint_command_argv(&cmd)) {
                            // Version banners like `tau v0.6.8`.
                            if argv.get(1).is_some_and(|t| {
                                t.starts_with('v') && t[1..].starts_with(|c: char| c.is_ascii_digit())
                            }) {
                                continue;
                            }
                            checked += 1;
                            if let Err(err) = tau_subcommand_path_ok(&root, &argv) {
                                bad.push(format!("{}:{}: `{cmd}`: {err}", path.display(), lineno + 1));
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100, "expected many source hint commands, saw {checked}");
        assert!(bad.is_empty(), "hints reference nonexistent tau subcommands:\n{}", bad.join("\n"));
    }

    #[test]
    fn parse_timestamp_arg_accepts_unix_rfc3339_and_date() {
        assert_eq!(parse_timestamp_arg("1797446400").unwrap(), 1_797_446_400);
        assert_eq!(
            parse_timestamp_arg("2026-12-16T00:00:00Z").unwrap(),
            1_797_379_200
        );
        assert_eq!(parse_timestamp_arg("2026-12-16").unwrap(), 1_797_379_200);
        assert!(parse_timestamp_arg("not-a-date").is_err());
    }

    #[test]
    fn extract_json_dot_path_traverses_objects_and_arrays() {
        let val = json!({
            "release": {
                "tag": "v1.2.3",
                "count": 42,
                "items": ["alpha", "beta"]
            }
        });
        assert_eq!(extract_json_dot_path(&val, "release.tag").unwrap(), "v1.2.3");
        assert_eq!(extract_json_dot_path(&val, "release.count").unwrap(), "42");
        assert_eq!(extract_json_dot_path(&val, "release.items.1").unwrap(), "beta");
        assert!(extract_json_dot_path(&val, "release.missing").is_err());
    }

    #[test]
    fn idempotency_period_and_until_respect_timezone() {
        let tz: Tz = "America/Chicago".parse().unwrap();
        // 2026-12-16T03:30:00Z is 2026-12-15 21:30 CST in America/Chicago.
        let dt = DateTime::parse_from_rfc3339("2026-12-16T03:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(
            compute_period_idempotency_key("digest", "daily", tz, dt).unwrap(),
            "digest:2026-12-15"
        );
        assert_eq!(
            compute_period_idempotency_key("digest", "hourly", tz, dt).unwrap(),
            "digest:2026-12-15-21"
        );
        assert_eq!(
            compute_period_idempotency_key("digest", "weekly", tz, dt).unwrap(),
            "digest:2026-W51"
        );
        assert!(!is_past_until_date("2026-12-15", tz, dt).unwrap());
        assert!(is_past_until_date("2026-12-14", tz, dt).unwrap());
    }

    #[test]
    fn cli_parses_update_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "--config",
            "/tmp/custom.toml",
            "update",
            "--repo",
            "owner/tau",
            "--version",
            "v0.2.0",
            "--target",
            "aarch64-apple-darwin",
            "--install-path",
            "/tmp/tau-bin",
            "--check",
            "--force",
            "--no-restart",
            "--detach-restart",
            "--no-auto-detach",
            "--no-wait-jobs",
            "--wait-jobs-timeout",
            "120",
            "--service",
            "com.example.tau",
            "--codesign-identity",
            "tau-local",
            "--skip-config-check",
        ])
        .unwrap();

        assert_eq!(cli.config, PathBuf::from("/tmp/custom.toml"));
        match cli.command {
            Commands::Update(args) => {
                let UpdateArgs {
                    repo,
                    version,
                    target,
                    install_path,
                    check,
                    force,
                    no_restart,
                    detach_restart,
                    no_auto_detach,
                    no_wait_jobs,
                    wait_jobs_timeout,
                    service,
                    codesign_identity,
                    skip_config_check,
                    ..
                } = *args;
                assert_eq!(repo.as_deref(), Some("owner/tau"));
                assert_eq!(version.as_deref(), Some("v0.2.0"));
                assert_eq!(target.as_deref(), Some("aarch64-apple-darwin"));
                assert_eq!(install_path, Some(PathBuf::from("/tmp/tau-bin")));
                assert!(check);
                assert!(force);
                assert!(no_restart);
                assert!(detach_restart);
                assert!(no_auto_detach);
                assert!(no_wait_jobs);
                assert_eq!(wait_jobs_timeout, Some(120));
                assert!(no_auto_detach);
                assert_eq!(service.as_deref(), Some("com.example.tau"));
                assert_eq!(codesign_identity.as_deref(), Some("tau-local"));
                assert!(skip_config_check);
            }
            other => panic!("expected Update subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_update_auto_detach_flags_default_off() {
        let cli = Cli::try_parse_from(["tau", "update"]).unwrap();
        match cli.command {
            Commands::Update(args) => {
                let UpdateArgs {
                    no_restart,
                    detach_restart,
                    no_auto_detach,
                    rollback,
                    ..
                } = *args;
                assert!(!no_restart);
                assert!(!detach_restart);
                assert!(!no_auto_detach);
                assert!(!rollback);
            }
            other => panic!("expected Update subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_update_rollback_flag() {
        let cli = Cli::try_parse_from([
            "tau",
            "update",
            "--rollback",
            "--install-path",
            "/tmp/tau-bin",
            "--no-restart",
        ])
        .unwrap();
        match cli.command {
            Commands::Update(args) => {
                assert!(args.rollback);
                assert_eq!(args.install_path, Some(PathBuf::from("/tmp/tau-bin")));
                assert!(args.no_restart);
            }
            other => panic!("expected Update subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_delegate_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "delegate",
            "--profile",
            "default",
            "--prompt",
            "run full test suite",
            "--workspace",
            "/tmp/ws",
            "--backend",
            "agy_default",
            "--notify",
            "false",
            "--wait",
            "--token-env",
            "TAU_TOKEN",
        ])
        .unwrap();

        match cli.command {
            Commands::Delegate(args) => {
                let DelegateArgs {
                    profile,
                    prompt,
                    workspace,
                    backend,
                    notify,
                    wait,
                    token_env,
                    ..
                } = *args;
                assert_eq!(profile, "default");
                assert_eq!(prompt, "run full test suite");
                assert_eq!(workspace, Some(PathBuf::from("/tmp/ws")));
                assert_eq!(backend.as_deref(), Some("agy_default"));
                assert!(!notify);
                assert!(wait);
                assert_eq!(token_env.as_deref(), Some("TAU_TOKEN"));
            }
            other => panic!("expected Delegate subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_job_steer_list_and_cancel_subcommands() {
        let c1 = Cli::try_parse_from([
            "tau",
            "job",
            "steer",
            "job-1a2b3c4d",
            "--prompt",
            "pivot to unit tests",
            "--token-name",
            "local-timers",
            "--token-env",
            "TAU_TOK",
        ])
        .unwrap();
        match c1.command {
            Commands::Job {
                action:
                    JobAction::Steer {
                        job_id,
                        prompt,
                        token_name,
                        token_env,
                    },
            } => {
                assert_eq!(job_id, "job-1a2b3c4d");
                assert_eq!(prompt, "pivot to unit tests");
                assert_eq!(token_name.as_deref(), Some("local-timers"));
                assert_eq!(token_env.as_deref(), Some("TAU_TOK"));
            }
            other => panic!("expected Job::Steer, got {other:?}"),
        }

        let c2 = Cli::try_parse_from([
            "tau",
            "job",
            "list",
            "--profile",
            "default",
            "--limit",
            "10",
            "--json",
        ])
        .unwrap();
        match c2.command {
            Commands::Job {
                action:
                    JobAction::List {
                        profile,
                        limit,
                        json,
                        ..
                    },
            } => {
                assert_eq!(profile.as_deref(), Some("default"));
                assert_eq!(limit, 10);
                assert!(json);
            }
            other => panic!("expected Job::List, got {other:?}"),
        }

        let c3 = Cli::try_parse_from(["tau", "job", "cancel", "job-deadbeef"]).unwrap();
        match c3.command {
            Commands::Job {
                action: JobAction::Cancel { job_id, .. },
            } => {
                assert_eq!(job_id, "job-deadbeef");
            }
            other => panic!("expected Job::Cancel, got {other:?}"),
        }

        let c4 = Cli::try_parse_from(["tau", "job", "show", "job-deadbeef", "--json"]).unwrap();
        match c4.command {
            Commands::Job {
                action: JobAction::Show { job_id, json, .. },
            } => {
                assert_eq!(job_id, "job-deadbeef");
                assert!(json);
            }
            other => panic!("expected Job::Show, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_memory_search_doctor_and_insights_subcommands() {
        let c1 = Cli::try_parse_from([
            "tau",
            "memory",
            "search",
            "sqlite wal",
            "--profile",
            "default",
            "--source",
            "workspace",
            "--since",
            "30d",
            "--limit",
            "5",
            "--json",
        ])
        .unwrap();
        match c1.command {
            Commands::Memory {
                action: MemoryAction::Search(args),
                ..
            } => {
                let MemorySearchArgs {
                    query,
                    profile,
                    source,
                    since,
                    limit,
                    json,
                } = *args;
                assert_eq!(query, "sqlite wal");
                assert_eq!(profile.as_deref(), Some("default"));
                assert_eq!(source, "workspace");
                assert_eq!(since.as_deref(), Some("30d"));
                assert_eq!(limit, 5);
                assert!(json);
            }
            other => panic!("expected Memory Search, got {other:?}"),
        }

        let c2 = Cli::try_parse_from(["tau", "search", "deployment", "--limit", "4"]).unwrap();
        match c2.command {
            Commands::Search(args) => {
                let SearchArgs { query, limit, .. } = *args;
                assert_eq!(query, "deployment");
                assert_eq!(limit, 4);
            }
            other => panic!("expected Search alias, got {other:?}"),
        }

        let c3 = Cli::try_parse_from(["tau", "doctor", "--json"]).unwrap();
        assert!(matches!(
            c3.command,
            Commands::Doctor(ref args)
                if args.json && !args.sync_docs && !args.probe_instructions
        ));

        let c3b = Cli::try_parse_from(["tau", "doctor", "--sync-docs"]).unwrap();
        assert!(matches!(
            c3b.command,
            Commands::Doctor(ref args)
                if !args.json && args.sync_docs && !args.probe_instructions
        ));

        let c3d = Cli::try_parse_from(["tau", "doctor", "--probe-instructions"]).unwrap();
        assert!(matches!(
            c3d.command,
            Commands::Doctor(ref args)
                if !args.json && !args.sync_docs && args.probe_instructions
        ));

        let c3c = Cli::try_parse_from([
            "tau",
            "sync-docs",
            "--profile",
            "default",
            "--dry-run",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            c3c.command,
            Commands::SyncDocs(ref args)
                if args.profile.as_deref() == Some("default") && args.dry_run && args.json
        ));

        let c4 = Cli::try_parse_from(["tau", "insights", "--days", "14", "--json"]).unwrap();
        assert!(matches!(
            c4.command,
            Commands::Insights(ref args) if args.days == 14 && args.json
        ));

        let c5 = Cli::try_parse_from([
            "tau",
            "selftest",
            "--profile",
            "main",
            "--canary",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            c5.command,
            Commands::Selftest(ref args)
                if args.profile.as_deref() == Some("main") && args.canary && args.json
        ));

        let c6 = Cli::try_parse_from([
            "tau",
            "ci-watch",
            "--repo",
            "owner/tau",
            "--run-id",
            "12345",
            "--poll-secs",
            "10",
            "--json",
        ])
        .unwrap();
        match c6.command {
            Commands::CiWatch(args) => {
                assert_eq!(args.repo.as_deref(), Some("owner/tau"));
                assert_eq!(args.run_id.as_deref(), Some("12345"));
                assert_eq!(args.poll_secs, 10);
                assert!(args.json);
            }
            other => panic!("expected CiWatch, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_p1_review_board_health_and_trigger_escalation_flags() {
        let r1 = Cli::try_parse_from([
            "tau",
            "review",
            "--profile",
            "default",
            "--focus",
            "skills",
            "--consolidate",
        ])
        .unwrap();
        match r1.command {
            Commands::Review(args) => {
                let ReviewArgs {
                    action: None,
                    profile,
                    focus,
                    consolidate,
                    ..
                } = *args else {
                    panic!("expected Review command without subcommand");
                };
                assert_eq!(profile.as_deref(), Some("default"));
                assert_eq!(focus.as_deref(), Some("skills"));
                assert!(consolidate);
            }
            other => panic!("expected Review command, got {other:?}"),
        }

        let r2 = Cli::try_parse_from(["tau", "review", "status", "--profile", "default", "--json"])
            .unwrap();
        assert!(matches!(
            r2.command,
            Commands::Review(ref args)
                if matches!(args.action, Some(ReviewAction::Status { json: true, .. }))
        ));

        let r3 = Cli::try_parse_from(["tau", "review", "rollback", "rev-12345678"]).unwrap();
        assert!(matches!(
            r3.command,
            Commands::Review(ref args)
                if matches!(args.action, Some(ReviewAction::Rollback { .. }))
        ));

        let b1 = Cli::try_parse_from(["tau", "board", "health", "--json"]).unwrap();
        assert!(matches!(
            b1.command,
            Commands::Board {
                action: BoardAction::Health {
                    json: true,
                    count: false
                },
                ..
            }
        ));

        let t1 = Cli::try_parse_from([
            "tau",
            "trigger",
            "--profile",
            "default",
            "--prompt",
            "check",
            "--on-consecutive-errors",
            "3",
            "--file-card",
        ])
        .unwrap();
        match t1.command {
            Commands::Trigger(args) => {
                let TriggerArgs {
                    on_consecutive_errors,
                    file_card,
                    ..
                } = *args;
                assert_eq!(on_consecutive_errors, Some(3));
                assert!(file_card);
            }
            other => panic!("expected Trigger command, got {other:?}"),
        }

        assert_eq!(parse_int_gt_zero_gate_value("4", None), 4);
        assert_eq!(
            parse_int_gt_zero_gate_value(r#"{"total_issues": 5}"#, None),
            5
        );
        assert_eq!(
            parse_int_gt_zero_gate_value(r#"{"blocked_no_wake": {"count": 2}}"#, Some("blocked_no_wake.count")),
            2
        );
    }

    #[test]
    fn cli_parses_p2_kv_skills_and_browser_commands() {
        let kv = Cli::try_parse_from([
            "tau", "kv", "--ns", "daily-job", "set", "cursor", "42", "--json",
        ])
        .unwrap();
        match kv.command {
            Commands::Kv {
                ns,
                action:
                    KvAction::Set {
                        key,
                        value,
                        json: true,
                    },
                ..
            } => {
                assert_eq!(ns, "daily-job");
                assert_eq!(key, "cursor");
                assert_eq!(value, "42");
            }
            other => panic!("expected Kv::Set, got {other:?}"),
        }

        let sk = Cli::try_parse_from([
            "tau",
            "skills",
            "audit",
            "--dir",
            "/tmp/example-ws",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            sk.command,
            Commands::Skills {
                action: SkillsAction::Audit {
                    dir: Some(_),
                    json: true,
                    ..
                }
            }
        ));

        let br = Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--cdp-url",
            "http://127.0.0.1:9333",
            "--name",
            "chrome-devtools",
            "--background-new-pages",
            "--dry-run",
        ])
        .unwrap();
        assert!(matches!(
            br.command,
            Commands::Browser(ref args)
                if matches!(
                    args.action,
                    Some(BrowserAction::Setup {
                        local: false,
                        cdp_url: Some(_),
                        background_new_pages: true,
                        dry_run: true,
                        ..
                    })
                )
        ));

        let br_local = Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--local",
            "--dry-run",
        ])
        .unwrap();
        assert!(matches!(
            br_local.command,
            Commands::Browser(ref args)
                if matches!(
                    args.action,
                    Some(BrowserAction::Setup {
                        local: true,
                        cdp_url: None,
                        idle_timeout: 600,
                        set_default: false,
                        profile: None,
                        download: false,
                        dry_run: true,
                        ..
                    })
                )
        ));

        let br_local_full = Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--local",
            "--model",
            "mlx-community/custom-vlm",
            "--idle-timeout",
            "300",
            "--cdp-url",
            "http://127.0.0.1:9444",
            "--set-default",
            "--profile",
            "work",
            "--download",
            "--dry-run",
        ])
        .unwrap();
        match br_local_full.command {
            Commands::Browser(args) => match args.action {
                Some(BrowserAction::Setup {
                    local,
                    cdp_url,
                    model,
                    idle_timeout,
                    set_default,
                    profile,
                    download,
                    dry_run,
                    ..
                }) => {
                    assert!(local);
                    assert_eq!(cdp_url.as_deref(), Some("http://127.0.0.1:9444"));
                    assert_eq!(model, "mlx-community/custom-vlm");
                    assert_eq!(idle_timeout, 300);
                    assert!(set_default);
                    assert_eq!(profile.as_deref(), Some("work"));
                    assert!(download);
                    assert!(dry_run);
                }
                other => panic!("unexpected parsed browser action: {other:?}"),
            },
            other => panic!("unexpected parsed command: {other:?}"),
        }

        let br_ssh = Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--ssh",
            "user@example-host",
            "--dry-run",
        ])
        .unwrap();
        match br_ssh.command {
            Commands::Browser(args) => match args.action {
                Some(BrowserAction::Setup {
                    local,
                    ssh,
                    remote_cmd,
                    backend_name,
                    set_default,
                    profile,
                    dry_run,
                    ..
                }) => {
                    assert!(!local);
                    assert_eq!(ssh.as_deref(), Some("user@example-host"));
                    assert_eq!(remote_cmd, DEFAULT_REMOTE_BROWSER_CMD);
                    assert_eq!(backend_name, DEFAULT_REMOTE_BROWSER_BACKEND_NAME);
                    assert!(!set_default);
                    assert_eq!(profile, None);
                    assert!(dry_run);
                }
                other => panic!("unexpected parsed browser action: {other:?}"),
            },
            other => panic!("unexpected parsed command: {other:?}"),
        }

        let br_ssh_full = Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--ssh",
            "mac-alias",
            "--remote-cmd",
            "/usr/local/bin/tau-local-browser",
            "--backend-name",
            "mac_browser",
            "--set-default",
            "--profile",
            "work",
            "--dry-run",
        ])
        .unwrap();
        match br_ssh_full.command {
            Commands::Browser(args) => match args.action {
                Some(BrowserAction::Setup {
                    local,
                    ssh,
                    remote_cmd,
                    backend_name,
                    set_default,
                    profile,
                    dry_run,
                    ..
                }) => {
                    assert!(!local);
                    assert_eq!(ssh.as_deref(), Some("mac-alias"));
                    assert_eq!(remote_cmd, "/usr/local/bin/tau-local-browser");
                    assert_eq!(backend_name, "mac_browser");
                    assert!(set_default);
                    assert_eq!(profile.as_deref(), Some("work"));
                    assert!(dry_run);
                }
                other => panic!("unexpected parsed browser action: {other:?}"),
            },
            other => panic!("unexpected parsed command: {other:?}"),
        }

        // `--ssh` conflicts with `--local`.
        assert!(Cli::try_parse_from([
            "tau",
            "browser",
            "setup",
            "--local",
            "--ssh",
            "user@example-host",
        ])
        .is_err());

        let args = build_browser_mcp_add_args("chrome-devtools", "http://127.0.0.1:9333/", true)
            .expect("valid browser mcp args");
        assert_eq!(
            args,
            vec![
                "mcp",
                "add",
                "chrome-devtools",
                "--",
                "npx",
                "-y",
                "chrome-devtools-mcp@latest",
                "--browser-url=http://127.0.0.1:9333",
                "--background-new-pages",
            ]
        );
        assert!(build_browser_mcp_add_args("chrome-devtools", "ftp://invalid", false).is_err());
    }

    #[test]
    fn cli_parses_peer_subcommands() {
        let p_list = Cli::try_parse_from(["tau", "peer", "list", "--json"]).unwrap();
        assert!(matches!(
            p_list.command,
            Commands::Peer {
                action: PeerAction::List { json: true }
            }
        ));

        let p_ping = Cli::try_parse_from(["tau", "peer", "ping", "peer-alpha"]).unwrap();
        assert!(matches!(
            p_ping.command,
            Commands::Peer {
                action: PeerAction::Ping { .. }
            }
        ));

        let p_card = Cli::try_parse_from([
            "tau",
            "peer",
            "card",
            "peer-alpha",
            "--title",
            "Run backup",
            "--body",
            "Nightly check",
            "--priority",
            "high",
            "--owner",
            "worker",
            "--label",
            "ops",
            "--label",
            "a2a",
            "--json",
        ])
        .unwrap();
        match p_card.command {
            Commands::Peer {
                action: PeerAction::Card(args),
            } => {
                let PeerCardArgs {
                    peer,
                    title,
                    body,
                    priority,
                    owner,
                    labels,
                    json: true,
                    ..
                } = *args else {
                    panic!("expected json=true");
                };
                assert_eq!(peer, "peer-alpha");
                assert_eq!(title, "Run backup");
                assert_eq!(body.as_deref(), Some("Nightly check"));
                assert_eq!(priority.as_deref(), Some("high"));
                assert_eq!(owner.as_deref(), Some("worker"));
                assert_eq!(labels, vec!["ops", "a2a"]);
            }
            other => panic!("expected Peer::Card, got {other:?}"),
        }

        let p_comment = Cli::try_parse_from([
            "tau",
            "peer",
            "comment",
            "peer-alpha",
            "card-12345678",
            "--body",
            "All checks green",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            p_comment.command,
            Commands::Peer {
                action: PeerAction::Comment { json: true, .. }
            }
        ));

        let p_status = Cli::try_parse_from([
            "tau",
            "peer",
            "status",
            "peer-alpha",
            "card-12345678",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            p_status.command,
            Commands::Peer {
                action: PeerAction::Status { json: true, .. }
            }
        ));

        let p_delegate = Cli::try_parse_from([
            "tau",
            "peer",
            "delegate",
            "peer-alpha",
            "--prompt",
            "Run diagnostics",
            "--profile",
            "worker",
            "--notify",
            "false",
            "--wait",
            "--json",
        ])
        .unwrap();
        match p_delegate.command {
            Commands::Peer {
                action: PeerAction::Delegate(args),
            } => {
                let PeerDelegateArgs {
                    peer,
                    prompt,
                    profile,
                    notify,
                    wait,
                    json,
                    ..
                } = *args;
                assert_eq!(peer, "peer-alpha");
                assert_eq!(prompt, "Run diagnostics");
                assert_eq!(profile.as_deref(), Some("worker"));
                assert!(!notify);
                assert!(wait);
                assert!(json);
            }
            other => panic!("expected Peer::Delegate, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_browser_task_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "browser",
            "--profile",
            "default",
            "--task",
            "order item on the example portal",
            "--url",
            "https://example.com/checkout",
            "--done",
            "order confirmation shown",
            "--backend",
            "agy_claude_sonnet",
            "--chat-id",
            "42",
            "--notify",
            "false",
            "--wait",
            "--token-name",
            "ops",
            "--token-env",
            "TAU_TOKEN",
        ])
        .unwrap();

        match cli.command {
            Commands::Browser(args) => {
                let BrowserArgs {
                    action,
                    profile,
                    task,
                    url,
                    done,
                    retry_of,
                    workspace,
                    backend,
                    model,
                    chat_id,
                    notify,
                    wait,
                    token_name,
                    token_env,
                } = *args;
                assert!(action.is_none());
                assert!(model.is_none());
                assert_eq!(profile.as_deref(), Some("default"));
                assert_eq!(task.as_deref(), Some("order item on the example portal"));
                assert_eq!(url.as_deref(), Some("https://example.com/checkout"));
                assert_eq!(done.as_deref(), Some("order confirmation shown"));
                assert_eq!(retry_of, None);
                assert_eq!(workspace, None);
                assert_eq!(backend.as_deref(), Some("agy_claude_sonnet"));
                assert_eq!(chat_id, Some(42));
                assert_eq!(notify, Some(false));
                assert!(wait);
                assert_eq!(token_name.as_deref(), Some("ops"));
                assert_eq!(token_env.as_deref(), Some("TAU_TOKEN"));
            }
            other => panic!("expected Browser command, got {other:?}"),
        }
    }

    #[test]
    fn cli_browser_defaults_and_requires_task() {
        let cli = Cli::try_parse_from(["tau", "browser", "--profile", "p", "--task", "t"]).unwrap();
        match cli.command {
            Commands::Browser(args) => {
                let BrowserArgs {
                    action,
                    url,
                    done,
                    backend,
                    notify,
                    wait,
                    ..
                } = *args;
                assert!(action.is_none());
                assert!(url.is_none() && done.is_none() && backend.is_none());
                assert_eq!(notify, None);
                assert!(!wait);
            }
            other => panic!("expected Browser command, got {other:?}"),
        }
        assert!(Cli::try_parse_from(["tau", "browser", "--profile", "p"]).is_err());
        assert!(Cli::try_parse_from(["tau", "browser"]).is_err());
        assert!(Cli::try_parse_from(["tau", "browser", "setup", "--task", "t"]).is_err());
    }

    #[test]
    fn cli_parses_delegate_persistence_and_retry_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "delegate",
            "--profile",
            "default",
            "--prompt",
            "fix parser",
            "--verify",
            "cargo test --locked",
            "--done-when",
            "all tests pass",
            "--max-nudges",
            "3",
            "--retry-of",
            "job-12345678",
        ])
        .unwrap();
        match cli.command {
            Commands::Delegate(args) => {
                let DelegateArgs {
                    verify_cmd,
                    done_when,
                    max_nudges,
                    retry_of,
                    ..
                } = *args;
                assert_eq!(verify_cmd.as_deref(), Some("cargo test --locked"));
                assert_eq!(done_when.as_deref(), Some("all tests pass"));
                assert_eq!(max_nudges, Some(3));
                assert_eq!(retry_of.as_deref(), Some("job-12345678"));
            }
            other => panic!("expected Delegate, got {other:?}"),
        }

        let br = Cli::try_parse_from([
            "tau",
            "browser",
            "--profile",
            "default",
            "--task",
            "complete reservation",
            "--retry-of",
            "job-abcdef12",
        ])
        .unwrap();
        match br.command {
            Commands::Browser(args) => {
                assert_eq!(args.retry_of.as_deref(), Some("job-abcdef12"));
            }
            other => panic!("expected Browser, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_report_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "report",
            "--title",
            "Daemon reload drops active stream",
            "--observed",
            "Exited 1 during stream flush",
            "--repro",
            "1. Trigger reload",
            "--impact",
            "Operational only",
            "--hypothesis",
            "Check outbox flush order",
            "--repo",
            "coyotespike/tau",
            "--peer",
            "alpha",
            "--github",
            "--confirm",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Report(args) => {
                let ReportArgs {
                    title,
                    observed,
                    observed_file,
                    repro,
                    impact,
                    hypothesis,
                    repo,
                    label,
                    peer,
                    github,
                    confirm,
                    json,
                } = *args;
                assert_eq!(title, "Daemon reload drops active stream");
                assert_eq!(observed.as_deref(), Some("Exited 1 during stream flush"));
                assert!(observed_file.is_none());
                assert_eq!(repro.as_deref(), Some("1. Trigger reload"));
                assert_eq!(impact.as_deref(), Some("Operational only"));
                assert_eq!(hypothesis.as_deref(), Some("Check outbox flush order"));
                assert_eq!(repo, "coyotespike/tau");
                assert_eq!(label, "bug");
                assert_eq!(peer.as_deref(), Some("alpha"));
                assert!(github);
                assert!(confirm);
                assert!(json);
            }
            other => panic!("expected Report, got {other:?}"),
        }

        // Default repo is coyotespike/tau and --confirm defaults to false
        let defaults = Cli::try_parse_from([
            "tau",
            "report",
            "--title",
            "Short title",
            "--observed-file",
            "/tmp/proof.txt",
        ])
        .unwrap();
        match defaults.command {
            Commands::Report(args) => {
                let ReportArgs {
                    repo,
                    github,
                    confirm,
                    observed_file,
                    ..
                } = *args;
                assert_eq!(repo, "coyotespike/tau");
                assert!(!github);
                assert!(!confirm);
                assert_eq!(observed_file, Some(PathBuf::from("/tmp/proof.txt")));
            }
            other => panic!("expected Report, got {other:?}"),
        }
        // Prefix abbreviation (`--con`) must fail to parse (never infer `--confirm`)
        assert!(Cli::try_parse_from([
            "tau",
            "report",
            "--title",
            "Short title",
            "--observed",
            "Proof",
            "--github",
            "--con",
        ])
        .is_err());
    }

    #[test]
    fn cli_parses_milestone2_cohort_card_continue_peer_and_board_verify_flags() {
        let del = Cli::try_parse_from([
            "tau",
            "delegate",
            "--profile",
            "default",
            "--prompt",
            "parallel worker A",
            "--cohort",
            "batch-42",
            "--card-id",
            "card-99",
            "--verify",
            "cargo test --locked",
        ])
        .unwrap();
        match del.command {
            Commands::Delegate(args) => {
                let DelegateArgs {
                    cohort_id,
                    card_id,
                    verify_cmd,
                    ..
                } = *args;
                assert_eq!(cohort_id.as_deref(), Some("batch-42"));
                assert_eq!(card_id.as_deref(), Some("card-99"));
                assert_eq!(verify_cmd.as_deref(), Some("cargo test --locked"));
            }
            other => panic!("expected Delegate, got {other:?}"),
        }

        let cont = Cli::try_parse_from([
            "tau",
            "job",
            "continue",
            "job-deadbeef",
            "--prompt",
            "finish step 2",
            "--verify",
            "echo ok",
            "--cohort",
            "batch-42",
        ])
        .unwrap();
        match cont.command {
            Commands::Job {
                action: JobAction::Continue(args),
            } => {
                let JobContinueArgs {
                    job_id,
                    prompt,
                    verify_cmd,
                    cohort_id,
                    ..
                } = *args;
                assert_eq!(job_id, "job-deadbeef");
                assert_eq!(prompt, "finish step 2");
                assert_eq!(verify_cmd.as_deref(), Some("echo ok"));
                assert_eq!(cohort_id.as_deref(), Some("batch-42"));
            }
            other => panic!("expected Job::Continue, got {other:?}"),
        }

        let peer_del = Cli::try_parse_from([
            "tau",
            "peer",
            "delegate",
            "peer-alpha",
            "--prompt",
            "remote check",
            "--local-profile",
            "main",
            "--cohort",
            "cross-1",
        ])
        .unwrap();
        match peer_del.command {
            Commands::Peer {
                action: PeerAction::Delegate(args),
            } => {
                let PeerDelegateArgs {
                    peer,
                    local_profile,
                    cohort_id,
                    ..
                } = *args;
                assert_eq!(peer, "peer-alpha");
                assert_eq!(local_profile.as_deref(), Some("main"));
                assert_eq!(cohort_id.as_deref(), Some("cross-1"));
            }
            other => panic!("expected Peer::Delegate, got {other:?}"),
        }

        let board_create = Cli::try_parse_from([
            "tau",
            "board",
            "create",
            "--title",
            "Verify release",
            "--verify",
            "cargo test",
        ])
        .unwrap();
        match board_create.command {
            Commands::Board {
                action: BoardAction::Create(args),
                ..
            } => {
                assert_eq!(args.verify_cmd.as_deref(), Some("cargo test"));
            }
            other => panic!("expected Board::Create, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_milestone3_intent_schedule_and_video_media_flags() {
        let i_add = Cli::try_parse_from([
            "tau",
            "intent",
            "add",
            "--profile",
            "main",
            "--trigger",
            "deploy pi5",
            "--note",
            "Run glibc baseline check before tagging",
            "--max-fires",
            "5",
            "--cooldown-secs",
            "3600",
            "--ttl-days",
            "30",
        ])
        .unwrap();
        assert!(matches!(
            i_add.command,
            Commands::Intent {
                action: IntentAction::Add {
                    ref profile,
                    ref trigger,
                    max_fires: 5,
                    cooldown_secs: 3600,
                    ttl_days: 30,
                    ..
                },
                ..
            } if profile == "main" && trigger == "deploy pi5"
        ));

        let i_list = Cli::try_parse_from(["tau", "intent", "list", "--all", "--json"]).unwrap();
        assert!(matches!(
            i_list.command,
            Commands::Intent {
                action: IntentAction::List {
                    all: true,
                    json: true,
                    ..
                },
                ..
            }
        ));

        let i_rm = Cli::try_parse_from(["tau", "intent", "remove", "int-1234"]).unwrap();
        assert!(matches!(
            i_rm.command,
            Commands::Intent {
                action: IntentAction::Remove { ref id, .. },
                ..
            } if id == "int-1234"
        ));

        let s_add = Cli::try_parse_from([
            "tau",
            "schedule",
            "add",
            "--id",
            "weekly-ux",
            "--profile",
            "main",
            "--cron",
            "0 17 * * 0",
            "--tz",
            "America/Chicago",
            "--prompt",
            "Run weekly breakthrough UX sweep",
        ])
        .unwrap();
        assert!(matches!(
            s_add.command,
            Commands::Schedule {
                action: ScheduleAction::Add(ref args),
                ..
            } if args.id.as_deref() == Some("weekly-ux")
                && args.profile == "main"
                && args.cron == "0 17 * * 0"
        ));

        for sub in ["enable", "disable", "remove", "run-now"] {
            let parsed = Cli::try_parse_from(["tau", "schedule", sub, "weekly-ux"]).unwrap();
            assert!(matches!(parsed.command, Commands::Schedule { .. }));
        }

        let vid = Cli::try_parse_from([
            "tau",
            "send-media",
            "--profile",
            "main",
            "--kind",
            "video",
            "--path",
            "/tmp/brief.mp4",
            "--thumbnail",
            "/tmp/thumb.jpg",
            "--caption",
            "Daily Brief",
        ])
        .unwrap();
        match vid.command {
            Commands::SendMedia(args) => {
                assert_eq!(args.profile, "main");
                assert_eq!(args.kind, "video");
                assert!(args.thumbnail.is_some());
            }
            other => panic!("expected SendMedia, got {other:?}"),
        }
    }

    #[test]
    fn cli_parsing_fits_within_small_thread_stack() {
        // Guard against debug-mode stack overflows on Linux CI (2 MiB default test thread stack)
        // when `Commands` grows. Boxed `Args` structs keep `Cli::try_parse_from` well under 1 MiB.
        let handle = std::thread::Builder::new()
            .name("cli-small-stack".to_string())
            .stack_size(1024 * 1024)
            .spawn(|| {
                assert!(Cli::try_parse_from([
                    "tau",
                    "delegate",
                    "--profile",
                    "default",
                    "--prompt",
                    "hello",
                ])
                .is_ok());
                assert!(Cli::try_parse_from(["tau", "browser", "setup", "--dry-run"]).is_ok());
                assert!(Cli::try_parse_from([
                    "tau",
                    "approval",
                    "create",
                    "--profile",
                    "default",
                    "--handler",
                    "pdf_sign",
                    "--title",
                    "Sample NDA",
                    "--summary",
                    "2-year mutual NDA",
                    "--payload-file",
                    "/tmp/payload.json",
                    "--button",
                    "sign_only:Sign Only",
                    "--button",
                    "sign_and_email:Sign & Email",
                    "--ttl-secs",
                    "3600",
                ])
                .is_ok());
                assert!(Cli::try_parse_from([
                    "tau",
                    "approval",
                    "list",
                    "--profile",
                    "default",
                    "--status",
                    "pending",
                ])
                .is_ok());
                assert!(Cli::try_parse_from(["tau", "approval", "cancel", "appr-1234567890ab"]).is_ok());
                // ZERO CLI approve path: passing an "approve" subcommand must be rejected by clap!
                assert!(Cli::try_parse_from(["tau", "approval", "approve", "appr-1234567890ab"]).is_err());
                assert!(Cli::try_parse_from(["tau", "status"]).is_ok());
            })
            .expect("spawn small-stack thread");
        handle.join().expect("CLI parsing overflowed 1 MiB stack");
    }

    #[test]
    fn cli_board_list_parses_optional_limit() {
        let bare = Cli::try_parse_from(["tau", "board", "list"]).expect("parse board list");
        match bare.command {
            Commands::Board {
                action: BoardAction::List(args),
                ..
            } => {
                assert_eq!(args.limit, None);
                assert_eq!(args.status, None);
                assert_eq!(args.label, None);
            }
            other => panic!("expected Board::List, got {other:?}"),
        }

        let limited = Cli::try_parse_from([
            "tau", "board", "list", "--status", "ready", "--label", "bug", "--limit", "5", "--json",
        ])
        .expect("parse board list --limit");
        match limited.command {
            Commands::Board {
                action: BoardAction::List(args),
                ..
            } => {
                assert_eq!(args.status.as_deref(), Some("ready"));
                assert_eq!(args.label.as_deref(), Some("bug"));
                assert_eq!(args.limit, Some(5));
                assert!(args.json);
            }
            other => panic!("expected Board::List, got {other:?}"),
        }
    }

    #[test]
    fn cli_board_create_accepts_body_alias_and_heal_run_parses() {
        let created = Cli::try_parse_from([
            "tau",
            "board",
            "create",
            "--title",
            "Bug report",
            "--body",
            "Detailed repro steps",
            "--label",
            "bug",
            "--label",
            "p0",
        ])
        .expect("parse board create --body");
        match created.command {
            Commands::Board {
                action: BoardAction::Create(args),
                ..
            } => {
                assert_eq!(args.title, "Bug report");
                assert_eq!(args.notes, "Detailed repro steps");
                assert_eq!(args.labels, vec!["bug", "p0"]);
            }
            other => panic!("expected Board::Create, got {other:?}"),
        }

        let heal_run = Cli::try_parse_from(["tau", "heal", "run", "card-abc123", "--json"])
            .expect("parse heal run");
        match heal_run.command {
            Commands::Heal {
                action:
                    HealAction::Run {
                        card_id,
                        token_name,
                        json,
                    },
            } => {
                assert_eq!(card_id, "card-abc123");
                assert_eq!(token_name, None);
                assert!(json);
            }
            other => panic!("expected Heal::Run, got {other:?}"),
        }
    }

    #[test]
    fn cli_hint_drift_aliases_parse_cleanly() {
        // tau board complete --note
        let c1 = Cli::try_parse_from([
            "tau", "board", "complete", "card-1", "--actor", "worker", "--note", "verified ok",
        ])
        .expect("parse board complete --note");
        match c1.command {
            Commands::Board {
                action: BoardAction::Complete(args),
                ..
            } => {
                assert_eq!(args.id, "card-1");
                assert_eq!(args.summary.as_deref(), Some("verified ok"));
                assert_eq!(args.actor, "worker");
            }
            other => panic!("expected Board::Complete, got {other:?}"),
        }

        // tau board create --scheduled-at --deadline-at --description
        let c2 = Cli::try_parse_from([
            "tau",
            "board",
            "create",
            "--title",
            "Future check",
            "--description",
            "Details here",
            "--scheduled-at",
            "2027-01-02",
            "--deadline-at",
            "2027-01-05",
        ])
        .expect("parse board create aliases");
        match c2.command {
            Commands::Board {
                action: BoardAction::Create(args),
                ..
            } => {
                assert_eq!(args.notes, "Details here");
                assert_eq!(args.schedule.as_deref(), Some("2027-01-02"));
                assert_eq!(args.deadline.as_deref(), Some("2027-01-05"));
            }
            other => panic!("expected Board::Create, got {other:?}"),
        }

        // tau peer card --notes
        let c3 = Cli::try_parse_from([
            "tau", "peer", "card", "peer-a", "--title", "Remote bug", "--notes", "body text",
        ])
        .expect("parse peer card --notes");
        match c3.command {
            Commands::Peer {
                action: PeerAction::Card(args),
                ..
            } => {
                assert_eq!(args.peer, "peer-a");
                assert_eq!(args.body.as_deref(), Some("body text"));
            }
            other => panic!("expected Peer::Card, got {other:?}"),
        }

        // tau board comment --actor
        let c4 = Cli::try_parse_from([
            "tau", "board", "comment", "card-1", "progress note", "--actor", "worker",
        ])
        .expect("parse board comment --actor");
        match c4.command {
            Commands::Board {
                action: BoardAction::Comment(args),
                ..
            } => {
                assert_eq!(args.author, "worker");
                assert_eq!(args.text, "progress note");
            }
            other => panic!("expected Board::Comment, got {other:?}"),
        }

        // tau send --message
        let c5 = Cli::try_parse_from([
            "tau", "send", "--profile", "main", "--message", "hello world",
        ])
        .expect("parse send --message");
        match c5.command {
            Commands::Send(args) => {
                assert_eq!(args.profile, "main");
                assert_eq!(args.text, "hello world");
            }
            other => panic!("expected Send, got {other:?}"),
        }
    }
}
