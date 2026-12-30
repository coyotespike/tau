//! Configuration schema, `~` expansion, secrets loading, and strict validation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct TauConfig {
    pub hub: HubConfig,
    pub security: SecurityConfig,
    #[serde(default)]
    pub http: Option<HttpConfig>,
    pub backends: BTreeMap<String, BackendConfig>,
    pub profiles: BTreeMap<String, ProfileConfig>,
    #[serde(default)]
    pub kanban: Option<KanbanConfig>,
    #[serde(default)]
    pub memory: MemoryConfig,
    #[serde(default)]
    pub browser: Option<BrowserConfig>,
    #[serde(default)]
    pub peers: BTreeMap<String, PeerConfig>,
    #[serde(default)]
    pub self_heal: SelfHealConfig,
    #[serde(default)]
    pub report: ReportConfig,
    #[serde(default)]
    pub approvals: ApprovalsConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct ReportConfig {
    /// Allow local agents / background workers to file zero-PII-verified GitHub issues directly
    /// via `tau report --github --confirm` strictly against `hub.update_repo` (auto-labeled
    /// `agent-filed` alongside `bug`/`ux`).
    pub allow_agent_github_filing: bool,
}

impl Default for ReportConfig {
    fn default() -> Self {
        Self {
            allow_agent_github_filing: true,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ApprovalsConfig {
    #[serde(default)]
    pub handlers: BTreeMap<String, ApprovalHandlerConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct ApprovalHandlerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_approval_handler_timeout")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub allowed_modes: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SelfHealMode {
    Off,
    #[default]
    Detect,
    Fix,
    Merge,
}

impl SelfHealMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Detect => "detect",
            Self::Fix => "fix",
            Self::Merge => "merge",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "detect" => Some(Self::Detect),
            "fix" => Some(Self::Fix),
            "merge" => Some(Self::Merge),
            _ => None,
        }
    }

    pub fn detect_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn fix_enabled(&self) -> bool {
        matches!(self, Self::Fix | Self::Merge)
    }

    pub fn merge_enabled(&self) -> bool {
        matches!(self, Self::Merge)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct SelfHealConfig {
    pub mode: SelfHealMode,
    pub max_concurrent_fix_jobs: usize,
    pub max_fix_jobs_per_day: usize,
    pub per_fingerprint_cooldown_hours: u64,
    pub max_attempts_per_bug: u32,
    pub fixer_backend: Option<String>,
    pub reviewer_backend: Option<String>,
    pub convergence_reviewer_backend: Option<String>,
    pub quota_floor_pct: u8,
    pub canary_enabled: bool,
    pub repo_path: Option<String>,
    pub worktree_root: Option<String>,
    pub base_ref: Option<String>,
    pub profile: Option<String>,
    pub poll_interval_secs: u64,
    /// Accept local non-`untrusted:*` agent/owner `bug` Kanban cards into the self-heal fix
    /// pipeline (default: `true`; merge still stays strictly owner-approved).
    pub accept_agent_bug_cards: bool,
    /// Maximum total changed lines (`added + removed`) allowed by daemon verification gates (default: `800`).
    pub max_diff_lines: usize,
    /// Maximum number of changed files allowed by daemon verification gates (default: `12`).
    pub max_diff_files: usize,
    /// Maximum total changed lines eligible for low-risk auto-merge classification (default: `250`).
    pub auto_merge_max_diff_lines: usize,
}

impl Default for SelfHealConfig {
    fn default() -> Self {
        Self {
            mode: SelfHealMode::Detect,
            max_concurrent_fix_jobs: 1,
            max_fix_jobs_per_day: 8,
            per_fingerprint_cooldown_hours: 4,
            max_attempts_per_bug: 5,
            fixer_backend: None,
            reviewer_backend: None,
            convergence_reviewer_backend: None,
            quota_floor_pct: 15,
            canary_enabled: false,
            repo_path: None,
            worktree_root: None,
            base_ref: None,
            profile: None,
            poll_interval_secs: 30,
            accept_agent_bug_cards: true,
            max_diff_lines: 800,
            max_diff_files: 12,
            auto_merge_max_diff_lines: 250,
        }
    }
}

/// Remote peer `tau` hub configuration for A2A peer comms (`tau peer`).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct PeerConfig {
    pub url: String,
    pub token_env: String,
    #[serde(default)]
    pub default_profile: Option<String>,
    #[serde(default = "default_peer_timeout_secs")]
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct BrowserConfig {
    #[serde(default)]
    pub cdp_url: Option<String>,
    #[serde(default)]
    pub sites: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MemoryConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub db_path: Option<String>,
    #[serde(default = "default_memory_decay_days")]
    pub decay_half_life_days: f64,
    #[serde(default)]
    pub embeddings: MemoryEmbeddingsConfig,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            db_path: None,
            decay_half_life_days: default_memory_decay_days(),
            embeddings: MemoryEmbeddingsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MemoryEmbeddingsConfig {
    #[serde(default = "default_embeddings_provider")]
    pub provider: String,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

impl Default for MemoryEmbeddingsConfig {
    fn default() -> Self {
        Self {
            provider: default_embeddings_provider(),
            endpoint: None,
            model: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ProfileMemoryConfig {
    #[serde(default)]
    pub flush_on_idle_reset: Option<bool>,
    #[serde(default = "default_flush_min_turns")]
    pub flush_min_turns: u32,
}

impl Default for ProfileMemoryConfig {
    fn default() -> Self {
        Self {
            flush_on_idle_reset: None,
            flush_min_turns: default_flush_min_turns(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReviewNotificationMode {
    Off,
    #[default]
    Concise,
    Verbose,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct ProfileSelfReviewConfig {
    pub enabled: bool,
    pub backend: Option<String>,
    pub memory_turn_interval: u32,
    pub skill_tool_interval: u32,
    pub review_on_complex_job: bool,
    pub complex_job_min_tools: u32,
    pub idle_settle_secs: u64,
    pub cooldown_secs: u64,
    pub max_review_timeout_secs: u64,
    pub notifications: ReviewNotificationMode,
    pub notify_on_normal_turns: bool,
    pub protect_agents_md: bool,
    pub keep_snapshots: usize,
}

impl Default for ProfileSelfReviewConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: None,
            memory_turn_interval: 10,
            skill_tool_interval: 15,
            review_on_complex_job: true,
            complex_job_min_tools: 8,
            idle_settle_secs: 30,
            cooldown_secs: 600,
            max_review_timeout_secs: 180,
            notifications: ReviewNotificationMode::Concise,
            notify_on_normal_turns: true,
            protect_agents_md: true,
            keep_snapshots: 20,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KanbanMode {
    Off,
    DryRun,
    Live,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KanbanConfig {
    #[serde(default = "default_kanban_mode")]
    pub mode: KanbanMode,
    #[serde(default)]
    pub board_db: Option<String>,
    #[serde(default)]
    pub board_cli: Option<String>,
    #[serde(default = "default_kanban_poll_secs")]
    pub poll_interval_secs: u64,
    #[serde(default = "default_kanban_max_workers")]
    pub max_concurrent_workers: usize,
    #[serde(default = "default_kanban_lease_secs")]
    pub claim_lease_secs: u64,
    #[serde(default = "default_kanban_worker_prefix")]
    pub worker_id_prefix: String,
    #[serde(default = "default_kanban_owner_label")]
    pub owner_label: String,
    #[serde(default = "default_quarantine_label")]
    pub quarantine_label: String,
    #[serde(default)]
    pub assignee_map: BTreeMap<String, String>,
    #[serde(default)]
    pub default_profile: Option<String>,
    #[serde(default)]
    pub ignore_assignees: Vec<String>,
    #[serde(default)]
    pub notify_on_complete: bool,
    /// Opt-in Telegram alerts for non-blocking card transitions (`review`, `worker_failure`,
    /// and routine peer cards when Kanban is `off`). Default `false` so Telegram is only
    /// notified when owner action is genuinely needed.
    #[serde(default)]
    pub notify_transitions: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HubConfig {
    pub name: String,
    pub state_db: String,
    #[serde(default = "default_log_level")]
    pub log_level: String,
    #[serde(default = "default_timezone")]
    pub timezone: String,
    #[serde(default = "default_quiet_start")]
    pub quiet_hours_start: String,
    #[serde(default = "default_quiet_end")]
    pub quiet_hours_end: String,
    #[serde(default = "default_max_warm")]
    pub max_warm_processes: usize,
    #[serde(default = "default_idle_ttl")]
    pub process_idle_ttl_secs: u64,
    #[serde(default = "default_max_background_workers")]
    pub max_background_workers: usize,
    /// Maximum seconds `tau update` / `/update` waits for active background jobs to drain before restarting.
    #[serde(default = "default_update_job_wait_secs")]
    pub update_job_wait_secs: u64,
    #[serde(default)]
    pub update_repo: Option<String>,
    /// Local tau source checkout used by the Telegram `/update` command (from-source build).
    /// Takes precedence over `update_repo` for `/update`.
    #[serde(default)]
    pub update_source: Option<String>,
    #[serde(default)]
    pub service_name: Option<String>,
    #[serde(default)]
    pub codesign_identity: Option<String>,
    /// Enable built-in daily 0-LLM auto-update from `hub.update_repo` (default: `false` on
    /// existing configs; `tau init` sets `true`).
    #[serde(default)]
    pub auto_update: bool,
    /// Local hour (`0..=23` in `hub.timezone`) for the daily auto-update check (default: `4`).
    #[serde(default = "default_auto_update_hour")]
    pub auto_update_hour: u8,
    /// Deterministic per-hub stagger window in minutes (`0..=720`, default: `15`), seeded from
    /// `hub.name` so sibling hubs on a fleet naturally stagger updates.
    #[serde(default = "default_auto_update_jitter_mins")]
    pub auto_update_jitter_mins: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SecurityConfig {
    pub allowed_telegram_user_ids: Vec<i64>,
    #[serde(default)]
    pub gateway_secrets_file: Option<String>,
    #[serde(default = "default_forbidden_prefixes")]
    pub forbidden_workspace_prefixes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HttpConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_http_bind")]
    pub bind: String,
    #[serde(default = "default_max_body")]
    pub max_body_bytes: usize,
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    #[serde(default)]
    pub tokens: Vec<HttpTokenConfig>,
}

pub const VALID_HTTP_TOKEN_TARGETS: &[&str] = &[
    "active_chat",
    "isolated",
    "delegate",
    "board",
    "board_write",
    "board_read",
];

#[derive(Debug, Clone, Deserialize)]
pub struct HttpTokenConfig {
    pub name: String,
    pub token_env: String,
    #[serde(default)]
    pub profiles: Vec<String>,
    pub targets: Vec<String>,
    #[serde(default)]
    pub allow_quiet_hours_override: bool,
    #[serde(default)]
    pub side_effectful: bool,
}

impl HttpTokenConfig {
    /// Returns true if this token is scoped to create or comment on Stigmergy board cards.
    pub fn allows_board_write(&self) -> bool {
        self.targets
            .iter()
            .any(|t| matches!(t.as_str(), "board" | "board_write"))
    }

    /// Returns true if this token is scoped to read Stigmergy board cards.
    pub fn allows_board_read(&self) -> bool {
        self.targets
            .iter()
            .any(|t| matches!(t.as_str(), "board" | "board_write" | "board_read"))
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Acp,
    HeadlessCli,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgyPermissionMode {
    Managed,
    Trusted,
    Locked,
    Orchestrator,
}

impl AgyPermissionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Managed => "managed",
            Self::Trusted => "trusted",
            Self::Locked => "locked",
            Self::Orchestrator => "orchestrator",
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct AgyPermissionsConfig {
    #[serde(default)]
    pub cli_dir_name: Option<String>,
    #[serde(default)]
    pub mode: Option<AgyPermissionMode>,
    /// Optional separate permission mode for detached background workers (`tau delegate`, `/bg`,
    /// isolated triggers, self-review). Defaults to `"trusted"` when `mode = "orchestrator"`.
    #[serde(default)]
    pub worker_mode: Option<AgyPermissionMode>,
    /// Optional explicit `--cli_dir_name` for detached background workers (defaults to
    /// `tau-<profile>-worker` whenever separate worker permissions are active).
    #[serde(default)]
    pub worker_cli_dir_name: Option<String>,
    /// In `mode = "orchestrator"`, allow writing `MEMORY.md`, `STATE.md`, and `memory/*` inside
    /// the profile workspace while keeping code/other files read-only (default: `true`).
    #[serde(default)]
    pub allow_memory_writes: Option<bool>,
    /// Enable or disable `agy`'s OS terminal sandbox (`--sandbox` + `enableTerminalSandbox`).
    /// Defaults to `false` in `mode = "orchestrator"` (so allowlisted `tau` CLI commands can
    /// read `~/.config/tau` and reach localhost HTTP in a single hop while `toolPermission = "request-review"`,
    /// `allowNonWorkspaceAccess = false`, `permissions.deny`, and `tau`'s ACP permission gate enforce
    /// orchestrator isolation) and `true` in `mode = "managed"` / `"locked"`.
    #[serde(default)]
    pub sandbox: Option<bool>,
    #[serde(default)]
    pub extra_dirs: Vec<String>,
    #[serde(default)]
    pub read_paths: Vec<String>,
    #[serde(default)]
    pub write_paths: Vec<String>,
    #[serde(default)]
    pub allowed_domains: Vec<String>,
    #[serde(default)]
    pub allowed_commands: Vec<String>,
    #[serde(default)]
    pub unsandboxed_commands: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
    #[serde(default)]
    pub allow_raw: Vec<String>,
    #[serde(default)]
    pub ask_raw: Vec<String>,
    #[serde(default)]
    pub auto_add_state_dir: Option<bool>,
    #[serde(default)]
    pub seed_tau_commands: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BackendConfig {
    pub kind: BackendKind,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub protocol: Option<String>,
    #[serde(default)]
    pub acp_model: Option<String>,
    #[serde(default)]
    pub acp_thought_level: Option<String>,
    #[serde(default)]
    pub acp_mode: Option<String>,
    #[serde(default = "default_cooldown_secs")]
    pub cooldown_secs_on_rate_limit: u64,
    #[serde(default)]
    pub daily_turn_budget: Option<u32>,
    #[serde(default = "default_allowed_origins")]
    pub allowed_origins: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub permissions: Option<AgyPermissionsConfig>,
    /// Run a `claude_stream_json` backend against one pinned OpenRouter model + provider route
    /// (see [`crate::openrouter`]).
    #[serde(default)]
    pub openrouter: Option<crate::openrouter::OpenRouterConfig>,
    /// Extra model ids selectable on this backend (`--model`, `/backend <id> <model>`), on top of
    /// the driver's own catalogue (e.g. codex ids your ChatGPT plan adds later).
    #[serde(default)]
    pub models: Vec<String>,
}

impl BackendConfig {
    /// Returns `true` when this backend is an ACP backend invoking the official `agy` CLI
    /// (matched by executable filename `agy` or `agy.exe`, case-insensitive).
    pub fn is_agy_backend(&self) -> bool {
        if self.kind != BackendKind::Acp {
            return false;
        }
        Path::new(self.command.trim())
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| {
                name.eq_ignore_ascii_case("agy") || name.eq_ignore_ascii_case("agy.exe")
            })
    }

    /// Returns `true` when this backend is a headless CLI backend speaking Claude Code's
    /// `claude_stream_json` protocol.
    pub fn is_claude_stream_json_backend(&self) -> bool {
        self.kind == BackendKind::HeadlessCli
            && self
                .protocol
                .as_deref()
                .unwrap_or("claude_stream_json")
                == "claude_stream_json"
    }

    /// Returns `true` when `allowed_origins` permits the given logical turn `origin`.
    ///
    /// - `"delegate"` is permitted by `"delegate"` or `"trigger"`.
    /// - `"job_completion"` is permitted by `"telegram"` or exact match.
    /// - `"memory_flush"` and `"self_review"` are permitted by `"telegram"`, `"trigger"`, or exact match.
    /// - All other origins require an exact entry in `allowed_origins`.
    pub fn allows_origin(&self, origin: &str) -> bool {
        if origin == "delegate" {
            self.allowed_origins
                .iter()
                .any(|o| o == "delegate" || o == "trigger")
        } else if origin == "job_completion" {
            self.allowed_origins
                .iter()
                .any(|o| o == "telegram" || o == origin)
        } else if origin == "memory_flush" || origin == "self_review" {
            self.allowed_origins
                .iter()
                .any(|o| o == "telegram" || o == "trigger" || o == origin)
        } else {
            self.allowed_origins.iter().any(|o| o == origin)
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalPolicy {
    TelegramInteractive,
    AutoSandbox,
    DenyAll,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AllowAlwaysMode {
    Hide,
    DowngradeToOnce,
    Show,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobCompletionMode {
    /// Wake the originating interactive chat with a synthetic turn so main chat summarizes/acts.
    #[default]
    Orchestrator,
    /// Legacy behavior: post the full job report directly to Telegram.
    Direct,
}

/// Hard upper bound on warm-session worker nudges per job.
pub const MAX_WORKER_NUDGES_CAP: u8 = 6;
/// Hard upper bound on orchestrator retry lineage per task.
pub const MAX_ORCHESTRATOR_RETRIES_CAP: u8 = 6;

fn default_max_worker_nudges() -> u8 {
    2
}

fn default_max_orchestrator_retries() -> u8 {
    2
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct ProfilePersistenceConfig {
    /// Prepend a compact worker persistence/verification/hard-stop preamble to delegated jobs (default: `true`).
    #[serde(default = "default_true")]
    pub worker_preamble: bool,
    /// Maximum automatic warm-session continuation nudges per worker job (default: `2`, hard-capped at `6`).
    #[serde(default = "default_max_worker_nudges")]
    pub max_worker_nudges: u8,
    /// Maximum orchestrator auto-re-delegation retries across `--retry-of` lineage (default: `2`, hard-capped at `6`).
    #[serde(default = "default_max_orchestrator_retries")]
    pub max_orchestrator_retries: u8,
    /// Overall wall-clock cap (seconds) across initial turn + all warm-session nudges.
    /// Defaults to `max(turn_timeout_secs, 900)` when omitted.
    #[serde(default)]
    pub job_total_timeout_secs: Option<u64>,
    /// Require workers and orchestrator retries to switch to a genuinely distinct approach (default: `true`).
    #[serde(default = "default_true")]
    pub require_distinct_approach: bool,
}

impl Default for ProfilePersistenceConfig {
    fn default() -> Self {
        Self {
            worker_preamble: true,
            max_worker_nudges: default_max_worker_nudges(),
            max_orchestrator_retries: default_max_orchestrator_retries(),
            job_total_timeout_secs: None,
            require_distinct_approach: true,
        }
    }
}

impl ProfilePersistenceConfig {
    pub fn effective_max_worker_nudges(&self) -> u8 {
        self.max_worker_nudges.min(MAX_WORKER_NUDGES_CAP)
    }

    pub fn effective_max_orchestrator_retries(&self) -> u8 {
        self.max_orchestrator_retries.min(MAX_ORCHESTRATOR_RETRIES_CAP)
    }

    pub fn effective_job_total_timeout_secs(&self, turn_timeout_secs: u64) -> u64 {
        self.job_total_timeout_secs
            .unwrap_or_else(|| turn_timeout_secs.max(900))
            .max(60)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub workspace: String,
    #[serde(default)]
    pub allowed_workspace_roots: Vec<String>,
    pub primary_backend: String,
    #[serde(default)]
    pub worker_backend: Option<String>,
    /// Backend for `tau browser` / `/browser` jobs (default: `browser_backend -> worker_backend ->
    /// primary_backend`; see `browser::default_browser_backend`).
    #[serde(default)]
    pub browser_backend: Option<String>,
    #[serde(default)]
    pub fallback_backends: Vec<String>,
    /// Default model per backend for this profile (`backend_id = "model"`), used when no
    /// `--model` / `/backend <id> <model>` choice is active.
    #[serde(default)]
    pub default_models: BTreeMap<String, String>,
    #[serde(default)]
    pub idle_reset_minutes: u64,
    #[serde(default = "default_turn_timeout")]
    pub turn_timeout_secs: u64,
    #[serde(default = "default_approval_policy")]
    pub approval_policy: ApprovalPolicy,
    #[serde(default)]
    pub approval_allow_always: Option<AllowAlwaysMode>,
    #[serde(default = "default_approval_timeout")]
    pub approval_timeout_secs: u64,
    #[serde(default)]
    pub policy_locked: bool,
    #[serde(default)]
    pub secrets_file: Option<String>,
    #[serde(default = "default_env_passthrough")]
    pub env_passthrough: Vec<String>,
    #[serde(default)]
    pub run_as_user: Option<String>,
    #[serde(default)]
    pub telegram: Option<TelegramProfileConfig>,
    #[serde(default)]
    pub permissions: Option<AgyPermissionsConfig>,
    /// Optional dedicated `[profiles.<name>.worker_permissions]` override for detached background
    /// workers (`tau delegate`, `/bg`, isolated triggers, self-review).
    #[serde(default)]
    pub worker_permissions: Option<AgyPermissionsConfig>,
    #[serde(default)]
    pub memory: Option<ProfileMemoryConfig>,
    #[serde(default)]
    pub self_review: ProfileSelfReviewConfig,
    /// Layered worker + orchestrator persistence settings (`[profiles.<name>.persistence]`).
    #[serde(default)]
    pub persistence: ProfilePersistenceConfig,
    /// How completed delegated background jobs notify the originating chat (`"orchestrator"` | `"direct"`).
    #[serde(default)]
    pub job_completion: JobCompletionMode,
    /// Automatically sync the version-tagged managed instruction block in workspace
    /// `GEMINI.md` / `CLAUDE.md` on `tau init`, daemon startup, and `tau sync-docs` (default: `true`).
    /// Set to `false` for profiles whose workspace is a git repo where you do not want auto-edits.
    #[serde(default = "default_true")]
    pub sync_instruction_docs: bool,
    /// Automatically install/sync built-in Tau skills (e.g. `short-brief-video`) into
    /// `<workspace>/.agents/skills/` on `tau init`, daemon startup, `tau sync-docs`, and post-update
    /// (default: `true`). Locally modified files are never clobbered.
    #[serde(default = "default_true")]
    pub sync_builtin_skills: bool,
}

impl ProfileConfig {
    /// Resolve the backend used for autonomous self-review turns:
    /// `self_review.backend` -> `worker_backend` -> `primary_backend`.
    pub fn effective_self_review_backend(&self) -> String {
        self.self_review
            .backend
            .clone()
            .or_else(|| self.worker_backend.clone())
            .unwrap_or_else(|| self.primary_backend.clone())
    }
    /// Whether idle-reset memory flush is active for this profile.
    /// Defaults to `true` when `idle_reset_minutes > 0`.
    pub fn effective_flush_on_idle_reset(&self) -> bool {
        if let Some(explicit) = self.memory.as_ref().and_then(|m| m.flush_on_idle_reset) {
            explicit
        } else {
            self.idle_reset_minutes > 0
        }
    }

    /// Minimum completed session turns required before idle-reset flush triggers (default: 4).
    pub fn effective_flush_min_turns(&self) -> u32 {
        self.memory
            .as_ref()
            .map(|m| m.flush_min_turns)
            .unwrap_or_else(default_flush_min_turns)
    }

    /// Whether this profile is an interactive Telegram profile (has `[profiles.<name>.telegram]`
    /// and is not a locked `deny_all` profile).
    pub fn is_interactive_telegram(&self) -> bool {
        self.telegram.is_some()
            && !(self.approval_policy == ApprovalPolicy::DenyAll && self.policy_locked)
    }

    /// Resolve the effective `AgyPermissionMode` for this profile on `backend`, if managed `agy`
    /// permissions apply.
    ///
    /// Precedence:
    /// 1. Explicit `[profiles.<name>.permissions].mode`
    /// 2. `approval_policy == "deny_all"` + `policy_locked == true` -> `Locked` (when permissions configured)
    /// 3. Explicit `[backends.<id>.permissions].mode == "locked"` -> `Locked`
    /// 4. Interactive Telegram profile (`telegram.is_some()`, non-locked) on an `agy` ACP backend
    ///    -> `Orchestrator` (so minimal Telegram profiles default to orchestrator-first without config surgery)
    /// 5. `[backends.<id>.permissions].mode`
    /// 6. Default `Managed` when either backend or profile configures a `permissions` block on an ACP backend
    /// 7. `None` otherwise (headless profile without permissions config, or non-ACP backend)
    pub fn effective_agy_permission_mode(
        &self,
        backend: Option<&BackendConfig>,
    ) -> Option<AgyPermissionMode> {
        let b = backend?;
        if b.kind != BackendKind::Acp {
            return None;
        }
        let p_perms = self.permissions.as_ref();
        let b_perms = b.permissions.as_ref();

        if let Some(mode) = p_perms.and_then(|p| p.mode) {
            return Some(mode);
        }

        let locked_by_policy =
            self.approval_policy == ApprovalPolicy::DenyAll && self.policy_locked;
        if locked_by_policy {
            if p_perms.is_some() || b_perms.is_some() {
                return Some(AgyPermissionMode::Locked);
            }
            return None;
        }

        if b_perms.and_then(|bp| bp.mode) == Some(AgyPermissionMode::Locked) {
            return Some(AgyPermissionMode::Locked);
        }

        if self.is_interactive_telegram() && b.is_agy_backend() {
            return Some(AgyPermissionMode::Orchestrator);
        }

        if let Some(mode) = b_perms.and_then(|bp| bp.mode) {
            return Some(mode);
        }

        if p_perms.is_some() || b_perms.is_some() {
            return Some(AgyPermissionMode::Managed);
        }

        None
    }

    /// Resolve the effective `AgyPermissionMode` for this profile on a `claude_stream_json`
    /// headless CLI backend.
    ///
    /// Security invariants:
    /// 1. `approval_policy == "deny_all"` + `policy_locked == true` ALWAYS resolves to `Locked`
    ///    (never bypassed even if a permissive `mode` was configured).
    /// 2. Explicit `Locked` on either profile or backend always resolves to `Locked`.
    /// 3. Otherwise explicit `[profiles.<name>.permissions].mode` is honored.
    /// 4. Interactive Telegram profiles default to `Orchestrator`.
    /// 5. Otherwise `[backends.<id>.permissions].mode`, defaulting safely to `Managed`
    ///    (so personal `~/.claude/settings.json` and hooks are never inherited).
    pub fn effective_claude_permission_mode(
        &self,
        backend: Option<&BackendConfig>,
    ) -> Option<AgyPermissionMode> {
        let b = backend?;
        if !b.is_claude_stream_json_backend() {
            return None;
        }
        let p_perms = self.permissions.as_ref();
        let b_perms = b.permissions.as_ref();

        let locked_by_policy =
            self.approval_policy == ApprovalPolicy::DenyAll && self.policy_locked;
        if locked_by_policy {
            return Some(AgyPermissionMode::Locked);
        }

        if p_perms.and_then(|p| p.mode) == Some(AgyPermissionMode::Locked)
            || b_perms.and_then(|bp| bp.mode) == Some(AgyPermissionMode::Locked)
        {
            return Some(AgyPermissionMode::Locked);
        }

        if let Some(mode) = p_perms.and_then(|p| p.mode) {
            return Some(mode);
        }

        if self.is_interactive_telegram() {
            return Some(AgyPermissionMode::Orchestrator);
        }

        if let Some(mode) = b_perms.and_then(|bp| bp.mode) {
            return Some(mode);
        }

        Some(AgyPermissionMode::Managed)
    }

    /// Resolve the effective managed permission mode for either an ACP `agy` backend or a
    /// headless `claude_stream_json` backend.
    pub fn effective_permission_mode(
        &self,
        backend: Option<&BackendConfig>,
    ) -> Option<AgyPermissionMode> {
        self.effective_agy_permission_mode(backend)
            .or_else(|| self.effective_claude_permission_mode(backend))
    }

    /// Resolve effective `AllowAlwaysMode` for this profile (optionally considering its backend's
    /// managed permission mode).
    ///
    /// - Locked (`mode = "locked"`) and Orchestrator (`mode = "orchestrator"`) permission modes
    ///   always force `AllowAlwaysMode::Hide`.
    /// - Explicit `approval_allow_always` in `config.toml` is honored otherwise.
    /// - When omitted, unlocked `telegram_interactive` profiles default to `AllowAlwaysMode::Show`,
    ///   while `policy_locked = true` or non-interactive profiles default safely to `AllowAlwaysMode::Hide`.
    pub fn effective_allow_always_mode(&self, backend: Option<&BackendConfig>) -> AllowAlwaysMode {
        let effective_perm_mode = self
            .effective_permission_mode(backend)
            .or_else(|| self.permissions.as_ref().and_then(|p| p.mode));

        if matches!(
            effective_perm_mode,
            Some(AgyPermissionMode::Locked | AgyPermissionMode::Orchestrator)
        ) {
            return AllowAlwaysMode::Hide;
        }
        if let Some(explicit) = self.approval_allow_always {
            return explicit;
        }
        if self.approval_policy == ApprovalPolicy::TelegramInteractive && !self.policy_locked {
            AllowAlwaysMode::Show
        } else {
            AllowAlwaysMode::Hide
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DraftPreviewMode {
    /// Show compact live tool progress timeline (`JobProgressEvent` lines) and streamed text.
    #[default]
    Progress,
    /// Legacy full-text preview with simple active-tool indicator.
    Text,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QueueMode {
    /// Queue incoming messages while a turn is running and run them right after it completes without interrupting.
    #[default]
    Followup,
    /// Soft-steer the active turn at the next tool boundary and run the new message on the same warm session.
    Steer,
}

fn default_inbound_batch_coalesce_ms() -> u64 {
    300
}

fn default_inbound_batch_max_wait_ms() -> u64 {
    1_500
}

fn default_inbound_batch_media_grace_ms() -> u64 {
    500
}

#[derive(Debug, Clone, Deserialize)]
pub struct TelegramProfileConfig {
    pub token_env: String,
    #[serde(default = "default_true")]
    pub stream_edits: bool,
    #[serde(default = "default_edit_interval_ms")]
    pub edit_interval_ms: u64,
    #[serde(default)]
    pub default_chat_id: Option<i64>,
    #[serde(default = "default_ack_reaction")]
    pub ack_reaction: Option<String>,
    #[serde(default)]
    pub use_draft_streaming: bool,
    #[serde(default)]
    pub allowed_group_chat_ids: Vec<i64>,
    /// Idle inbound burst coalesce window in milliseconds (default: 300ms; set 0 to disable).
    #[serde(default = "default_inbound_batch_coalesce_ms")]
    pub inbound_batch_coalesce_ms: u64,
    /// Maximum wall-clock wait for an inbound burst batch in milliseconds (default: 1500ms).
    #[serde(default = "default_inbound_batch_max_wait_ms")]
    pub inbound_batch_max_wait_ms: u64,
    /// Additional debounce grace for multi-attachment / media-group bursts (default: 500ms).
    #[serde(default = "default_inbound_batch_media_grace_ms")]
    pub inbound_batch_media_grace_ms: u64,
    /// Live draft streaming preview mode (`"progress"` default | `"text"`).
    #[serde(default)]
    pub draft_preview_mode: DraftPreviewMode,
    /// How incoming messages during an active turn are handled (`"followup"` default | `"steer"`).
    #[serde(default)]
    pub queue_mode: QueueMode,
}

impl TelegramProfileConfig {
    /// Returns the active reaction emoji for receipt acks, or `None` when disabled
    /// (empty string, `"none"`, `"off"`, or omitted/null).
    pub fn effective_ack_reaction(&self) -> Option<&str> {
        self.ack_reaction
            .as_deref()
            .map(str::trim)
            .filter(|s| {
                !s.is_empty() && !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off")
            })
    }
}

/// Validated, path-expanded runtime configuration with gateway secrets isolated in memory.
#[derive(Debug, Clone)]
pub struct ResolvedConfig {
    pub raw: TauConfig,
    pub state_db_path: PathBuf,
    pub memory_db_path: PathBuf,
    pub allowed_users: HashSet<i64>,
    pub forbidden_prefixes: Vec<PathBuf>,
    pub gateway_secrets: HashMap<String, String>,
}

impl ResolvedConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let expanded = expand_tilde(path)?;
        let content = std::fs::read_to_string(&expanded)
            .with_context(|| format!("failed to read config file {}", expanded.display()))?;
        let raw: TauConfig = toml::from_str(&content)
            .with_context(|| format!("failed to parse TOML config {}", expanded.display()))?;
        Self::from_raw(raw)
    }

    pub fn from_raw(mut raw: TauConfig) -> Result<Self> {
        if raw.security.allowed_telegram_user_ids.is_empty() {
            bail!("security.allowed_telegram_user_ids must not be empty");
        }

        let state_db_path = expand_tilde_str(&raw.hub.state_db)?;
        if !state_db_path.is_absolute() {
            bail!("hub.state_db must be an absolute path (got {})", raw.hub.state_db);
        }

        if raw.hub.auto_update_hour > 23 {
            bail!(
                "hub.auto_update_hour must be in 0..=23 (got {})",
                raw.hub.auto_update_hour
            );
        }
        if raw.hub.auto_update_jitter_mins > 720 {
            bail!(
                "hub.auto_update_jitter_mins must be <= 720 (got {})",
                raw.hub.auto_update_jitter_mins
            );
        }
        if let Some(ref repo) = raw.hub.update_repo {
            let trimmed = repo.trim();
            if !trimmed.is_empty() {
                crate::update::validate_github_repo(trimmed)
                    .with_context(|| "invalid hub.update_repo")?;
            }
        }

        let memory_db_path = match raw.memory.db_path.as_deref() {
            Some(p) if !p.trim().is_empty() => {
                let expanded = expand_tilde_str(p.trim())?;
                if !expanded.is_absolute() {
                    bail!("memory.db_path must be an absolute path (got {})", p);
                }
                expanded
            }
            _ => state_db_path.with_file_name("memory.sqlite"),
        };

        let emb_provider = raw.memory.embeddings.provider.trim().to_ascii_lowercase();
        match emb_provider.as_str() {
            "none" | "" => {}
            "ollama" | "openai_compatible" => {
                let ep = raw
                    .memory
                    .embeddings
                    .endpoint
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("");
                if !ep.starts_with("http://") && !ep.starts_with("https://") {
                    bail!(
                        "memory.embeddings.endpoint must start with http:// or https:// when provider='{}'",
                        emb_provider
                    );
                }
                let model = raw
                    .memory
                    .embeddings
                    .model
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("");
                if model.is_empty() {
                    bail!(
                        "memory.embeddings.model must be non-empty when provider='{}'",
                        emb_provider
                    );
                }
            }
            other => {
                bail!(
                    "memory.embeddings.provider '{}' is unsupported (expected none | ollama | openai_compatible)",
                    other
                );
            }
        }

        let mut forbidden_prefixes = Vec::new();
        for p in &raw.security.forbidden_workspace_prefixes {
            forbidden_prefixes.push(expand_tilde_str(p)?);
        }

        // Load gateway secrets into memory only (never forwarded to child CLIs, except an
        // OpenRouter backend's own `openrouter.api_key_env` key, scoped to that backend's child)
        let mut gateway_secrets = HashMap::new();
        if let Some(ref sec_path) = raw.security.gateway_secrets_file {
            let expanded = expand_tilde_str(sec_path)?;
            if expanded.exists() {
                load_env_map(&expanded, &mut gateway_secrets)?;
            }
        }

        // Validate backends: require absolute command paths
        for (name, b) in &raw.backends {
            let cmd_path = expand_tilde_str(&b.command)?;
            if !cmd_path.is_absolute() {
                bail!(
                    "backend '{}' command must be an absolute path (got '{}')",
                    name,
                    b.command
                );
            }
            if let Some(ref perms) = b.permissions {
                if b.kind != BackendKind::Acp {
                    bail!(
                        "backend '{}' sets [backends.{}.permissions], which is only supported on ACP backends",
                        name,
                        name
                    );
                }
                crate::agy_perms::validate_permissions_config(
                    &format!("backends.{name}.permissions"),
                    perms,
                )?;
            }
            if let Some(ref or) = b.openrouter {
                if !b.is_claude_stream_json_backend() {
                    bail!(
                        "backend '{name}' sets [backends.{name}.openrouter], which requires kind = \"headless_cli\" with protocol = \"claude_stream_json\""
                    );
                }
                or.validate(name)?;
            }
        }

        // Validate profiles
        let mut seen_tokens: HashSet<String> = HashSet::new();
        for (name, p) in &raw.profiles {
            if !p.enabled {
                continue;
            }
            if !raw.backends.contains_key(&p.primary_backend) {
                bail!(
                    "profile '{}' references unknown primary_backend '{}'",
                    name,
                    p.primary_backend
                );
            }
            if let Some(ref wb) = p.worker_backend {
                if !raw.backends.contains_key(wb) {
                    bail!(
                        "profile '{}' references unknown worker_backend '{}'",
                        name,
                        wb
                    );
                }
            }
            if let Some(ref rb) = p.self_review.backend {
                if !raw.backends.contains_key(rb) {
                    bail!(
                        "profile '{}' references unknown self_review.backend '{}'",
                        name,
                        rb
                    );
                }
            }
            if let Some(ref bb) = p.browser_backend {
                if !raw.backends.contains_key(bb) {
                    bail!(
                        "profile '{}' references unknown browser_backend '{}'",
                        name,
                        bb
                    );
                }
            }
            for fb in &p.fallback_backends {
                if !raw.backends.contains_key(fb) {
                    bail!(
                        "profile '{}' references unknown fallback_backend '{}'",
                        name,
                        fb
                    );
                }
            }

            let ws = expand_tilde_str(&p.workspace)?;
            if !ws.is_absolute() {
                bail!("profile '{}' workspace must be an absolute path", name);
            }
            check_workspace_not_forbidden(&ws, &forbidden_prefixes)
                .with_context(|| format!("invalid workspace for profile '{}'", name))?;

            if let Some(ref user) = p.run_as_user {
                if user.is_empty()
                    || user.starts_with('-')
                    || !user
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
                {
                    bail!(
                        "profile '{}' has invalid run_as_user '{}' (must match [a-z0-9_][a-z0-9_-]*)",
                        name,
                        user
                    );
                }
            }

            if let Some(ref perms) = p.permissions {
                crate::agy_perms::validate_permissions_config(
                    &format!("profiles.{name}.permissions"),
                    perms,
                )?;
            }

            if let Some(ref wperms) = p.worker_permissions {
                crate::agy_perms::validate_permissions_config(
                    &format!("profiles.{name}.worker_permissions"),
                    wperms,
                )?;
            }

            if let Some(ref tg) = p.telegram {
                let token = resolve_gateway_secret(&tg.token_env, &gateway_secrets);
                if let Some(tok) = token {
                    if !seen_tokens.insert(tok) {
                        bail!("duplicate Telegram bot token across profiles (detected on '{}')", name);
                    }
                }
            }
        }

        // Validate optional [browser] CDP URL
        if let Some(ref br) = raw.browser {
            if let Some(ref cdp) = br.cdp_url {
                let trimmed = cdp.trim();
                if !trimmed.is_empty()
                    && !trimmed.starts_with("http://")
                    && !trimmed.starts_with("https://")
                {
                    bail!(
                        "browser.cdp_url must start with http:// or https:// (got '{}')",
                        cdp
                    );
                }
            }
        }

        // Validate optional [http] token target scopes
        if let Some(ref http) = raw.http {
            for tok in &http.tokens {
                for target in &tok.targets {
                    if !VALID_HTTP_TOKEN_TARGETS.contains(&target.as_str()) {
                        bail!(
                            "http.tokens '{}' contains unsupported target '{}' (expected one of {})",
                            tok.name,
                            target,
                            VALID_HTTP_TOKEN_TARGETS.join("|")
                        );
                    }
                }
            }
        }

        // Validate optional [self_heal] settings
        if raw.self_heal.max_concurrent_fix_jobs == 0 {
            bail!("self_heal.max_concurrent_fix_jobs must be >= 1");
        }
        if raw.self_heal.max_attempts_per_bug == 0 {
            bail!("self_heal.max_attempts_per_bug must be >= 1");
        }
        if raw.self_heal.quota_floor_pct > 100 {
            bail!(
                "self_heal.quota_floor_pct must be between 0 and 100 (got {})",
                raw.self_heal.quota_floor_pct
            );
        }
        if raw.self_heal.max_diff_lines == 0 {
            bail!("self_heal.max_diff_lines must be >= 1");
        }
        if raw.self_heal.max_diff_files == 0 {
            bail!("self_heal.max_diff_files must be >= 1");
        }
        if raw.self_heal.auto_merge_max_diff_lines == 0 {
            bail!("self_heal.auto_merge_max_diff_lines must be >= 1");
        }
        for (field, maybe_backend) in [
            ("fixer_backend", &raw.self_heal.fixer_backend),
            ("reviewer_backend", &raw.self_heal.reviewer_backend),
            (
                "convergence_reviewer_backend",
                &raw.self_heal.convergence_reviewer_backend,
            ),
        ] {
            if let Some(ref bid) = maybe_backend {
                let trimmed = bid.trim();
                if !trimmed.is_empty() && !raw.backends.contains_key(trimmed) {
                    bail!(
                        "self_heal.{field} references unknown backend '{}'",
                        trimmed
                    );
                }
            }
        }

        // Validate optional [approvals.handlers.*] entries
        for (handler_name, handler) in &mut raw.approvals.handlers {
            if handler_name.is_empty()
                || handler_name.len() > 64
                || !handler_name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-'))
            {
                bail!(
                    "approvals.handlers '{}' is invalid (expected non-empty [a-z0-9_-]+, <= 64 chars)",
                    handler_name
                );
            }
            let cmd = handler.command.trim();
            if cmd.is_empty() {
                bail!("approvals.handlers.{handler_name}.command must not be empty");
            }
            handler.command = cmd.to_string();
            if handler.timeout_secs == 0 {
                bail!("approvals.handlers.{handler_name}.timeout_secs must be >= 1");
            }
            for mode in &mut handler.allowed_modes {
                let m = mode.trim();
                if m.is_empty()
                    || m.len() > 24
                    || m == "cancel"
                    || !m.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    bail!(
                        "approvals.handlers.{handler_name}.allowed_modes contains invalid mode '{}' (expected [A-Za-z0-9_]{{1,24}} and not 'cancel')",
                        mode
                    );
                }
                *mode = m.to_string();
            }
        }

        // Validate and normalize optional [peers.*] entries
        for (peer_name, peer) in &mut raw.peers {
            if peer_name.trim().is_empty()
                || !peer_name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            {
                bail!(
                    "peer name '{}' is invalid (expected [A-Za-z0-9._-]+)",
                    peer_name
                );
            }
            peer.url = crate::peer::normalize_peer_url(&peer.url)
                .with_context(|| format!("invalid peers.{peer_name}.url"))?;
            let env_name = peer.token_env.trim();
            if !is_valid_env_var_name(env_name) {
                bail!(
                    "peers.{peer_name}.token_env '{}' must be a valid environment variable name (NEVER inline a plaintext secret in config.toml)",
                    peer.token_env
                );
            }
            peer.token_env = env_name.to_string();
            if peer.timeout_secs == 0 {
                bail!("peers.{peer_name}.timeout_secs must be >= 1");
            }
        }

        // Validate Kanban board backend paths if configured
        if let Some(ref kb) = raw.kanban {
            if let Some(ref db_str) = kb.board_db {
                let db_path = expand_tilde_str(db_str)?;
                if !db_path.is_absolute() {
                    bail!(
                        "kanban.board_db must be an absolute path (got '{}')",
                        db_str
                    );
                }
            }
            if kb.mode != KanbanMode::Off {
                if kb.board_db.is_none() && kb.board_cli.is_none() {
                    bail!("kanban requires at least one of kanban.board_db or kanban.board_cli when mode != off");
                }
                if let Some(ref cli_str) = kb.board_cli {
                    let cli_path = expand_tilde_str(cli_str)?;
                    if !cli_path.is_absolute() {
                        bail!(
                            "kanban.board_cli must be an absolute path (got '{}')",
                            cli_str
                        );
                    }
                }
            }
        }

        let allowed_users = raw.security.allowed_telegram_user_ids.iter().copied().collect();
        let resolved = Self {
            raw,
            state_db_path,
            memory_db_path,
            allowed_users,
            forbidden_prefixes,
            gateway_secrets,
        };
        crate::agy_perms::validate_resolved_permissions(&resolved)?;
        Ok(resolved)
    }

    pub fn telegram_token(&self, profile_name: &str) -> Result<String> {
        let profile = self
            .raw
            .profiles
            .get(profile_name)
            .with_context(|| format!("unknown profile '{profile_name}'"))?;
        let tg = profile
            .telegram
            .as_ref()
            .with_context(|| format!("profile '{profile_name}' has no telegram config"))?;
        resolve_gateway_secret(&tg.token_env, &self.gateway_secrets).with_context(|| {
            format!(
                "missing Telegram bot token env '{}' in gateway_secrets_file or process env",
                tg.token_env
            )
        })
    }

    /// Look up a configured peer by name.
    pub fn peer(&self, peer_name: &str) -> Result<&PeerConfig> {
        self.raw.peers.get(peer_name).with_context(|| {
            if self.raw.peers.is_empty() {
                format!("unknown peer '{peer_name}' (no [peers.*] configured in config.toml)")
            } else {
                let names: Vec<&str> = self.raw.peers.keys().map(String::as_str).collect();
                format!(
                    "unknown peer '{peer_name}' (configured peers: {})",
                    names.join(", ")
                )
            }
        })
    }

    /// Resolve a peer's Bearer token from `gateway_secrets_file` or process env, if present.
    pub fn peer_token_opt(&self, peer_name: &str) -> Option<String> {
        let peer = self.raw.peers.get(peer_name)?;
        resolve_gateway_secret(&peer.token_env, &self.gateway_secrets)
    }

    /// Check whether a peer's configured `token_env` is present and non-empty (without returning the secret).
    pub fn has_peer_token(&self, peer: &PeerConfig) -> bool {
        resolve_gateway_secret(&peer.token_env, &self.gateway_secrets).is_some()
    }

    /// Check whether an OpenRouter backend's API key is present and non-empty (without returning it).
    pub fn has_openrouter_key(&self, or: &crate::openrouter::OpenRouterConfig) -> bool {
        resolve_gateway_secret(or.key_env(), &self.gateway_secrets).is_some()
    }

    /// Resolve the effective `board.sqlite` path for this hub (`kanban.board_db` if configured,
    /// otherwise sibling `board.sqlite` beside `hub.state_db`).
    pub fn resolve_board_db_path(&self) -> Result<PathBuf> {
        if let Some(p) = self
            .raw
            .kanban
            .as_ref()
            .and_then(|k| k.board_db.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return expand_tilde_str(p);
        }
        Ok(self.state_db_path.with_file_name("board.sqlite"))
    }

    /// Construct the clean, explicit child environment for a (profile, backend) pair.
    /// Note: per SPEC §5.1, env scrubbing prevents accidental inheritance only and is NOT an OS sandbox.
    pub fn build_child_env(
        &self,
        profile: &ProfileConfig,
        backend: &BackendConfig,
    ) -> Result<BTreeMap<String, String>> {
        let mut env = BTreeMap::new();
        for key in &profile.env_passthrough {
            if let Ok(val) = std::env::var(key) {
                env.insert(key.clone(), val);
            }
        }
        // Propagate `[browser].cdp_url` via `TAU_BROWSER_CDP_URL` so local browser backends and
        // wrappers share a single source of truth unless overridden in `[backends.<id>.env]`
        // or by an explicit `--cdp-url` CLI flag.
        if let Some(cdp_url) = self
            .raw
            .browser
            .as_ref()
            .and_then(|b| b.cdp_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            env.insert(
                crate::browser::BROWSER_CDP_URL_ENV.to_string(),
                cdp_url.to_string(),
            );
        }
        // Explicit backend env overrides passthrough and `[browser].cdp_url` (e.g. full PATH under launchd)
        for (k, v) in &backend.env {
            env.insert(k.clone(), v.clone());
        }
        // OpenRouter gateway vars (pinned model/route + scoped API key) win over backend env.
        // Without the key, refuse to spawn: Claude Code could otherwise fall back to the user's
        // own Anthropic login and send that credential to the gateway URL.
        if let Some(ref or) = backend.openrouter {
            let key = resolve_gateway_secret(or.key_env(), &self.gateway_secrets).with_context(|| {
                format!(
                    "OpenRouter backend needs `{}` in gateway_secrets_file (secrets.env)",
                    or.key_env()
                )
            })?;
            or.apply_env(&mut env, Some(&key));
        }
        // Mark child agent shells explicitly so `tau` CLI subcommands (e.g. `tau report --github
        // --confirm`) detect agent execution even inside PTY-allocating tool runners when
        // `TAU_JOB_ID` is unset.
        env.insert(
            crate::report::AGENT_CONTEXT_ENV.to_string(),
            "1".to_string(),
        );
        // Optional per-profile secrets file (strictly separate from gateway_secrets_file)
        if let Some(ref sec_file) = profile.secrets_file {
            let expanded = expand_tilde_str(sec_file)?;
            if expanded.exists() {
                let mut map = HashMap::new();
                load_env_map(&expanded, &mut map)?;
                for (k, v) in map {
                    env.insert(k, v);
                }
            }
        }
        Ok(env)
    }

    pub fn validate_workspace_switch(&self, profile: &ProfileConfig, target: &Path) -> Result<PathBuf> {
        let expanded = expand_tilde(target)?;
        let canon = std::fs::canonicalize(&expanded)
            .with_context(|| format!("workspace path does not exist: {}", expanded.display()))?;
        if !canon.is_dir() {
            bail!("workspace path is not a directory: {}", canon.display());
        }
        check_workspace_not_forbidden(&canon, &self.forbidden_prefixes)?;

        if !profile.allowed_workspace_roots.is_empty() {
            let mut permitted = false;
            for root_str in &profile.allowed_workspace_roots {
                let root_exp = expand_tilde_str(root_str)?;
                if let Ok(root_canon) = std::fs::canonicalize(&root_exp) {
                    if canon.starts_with(&root_canon) {
                        permitted = true;
                        break;
                    }
                }
            }
            if !permitted {
                bail!(
                    "workspace {} is outside profile allowed_workspace_roots",
                    canon.display()
                );
            }
        }
        Ok(canon)
    }
}

pub fn check_workspace_not_forbidden(ws: &Path, forbidden: &[PathBuf]) -> Result<()> {
    let check_path = std::fs::canonicalize(ws).unwrap_or_else(|_| normalize_lexical(ws));
    for pref in forbidden {
        let pref_check = std::fs::canonicalize(pref).unwrap_or_else(|_| normalize_lexical(pref));
        if check_path.starts_with(&pref_check) {
            bail!(
                "workspace {} is inside forbidden directory {}",
                check_path.display(),
                pref_check.display()
            );
        }
    }
    Ok(())
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub fn expand_tilde_str(s: &str) -> Result<PathBuf> {
    expand_tilde(Path::new(s))
}

pub fn expand_tilde(path: &Path) -> Result<PathBuf> {
    let s = path.to_string_lossy();
    if s == "~" {
        let home = std::env::var("HOME").context("HOME env var is not set")?;
        return Ok(PathBuf::from(home));
    }
    if let Some(rest) = s.strip_prefix("~/") {
        let home = std::env::var("HOME").context("HOME env var is not set")?;
        return Ok(PathBuf::from(home).join(rest));
    }
    Ok(path.to_path_buf())
}

/// Ensure vendor-specific instruction filenames (`GEMINI.md`, `CLAUDE.md`) resolve to
/// canonical `AGENTS.md` via relative symlinks when `AGENTS.md` exists in `workspace`.
/// Existing regular files or symlinks are never overwritten.
pub fn ensure_agent_doc_symlinks(workspace: &Path) -> Result<Vec<PathBuf>> {
    let mut created = Vec::new();
    if !workspace.join("AGENTS.md").is_file() {
        return Ok(created);
    }

    #[cfg(unix)]
    {
        for name in ["GEMINI.md", "CLAUDE.md"] {
            let link_path = workspace.join(name);
            if std::fs::symlink_metadata(&link_path).is_err() {
                std::os::unix::fs::symlink("AGENTS.md", &link_path).with_context(|| {
                    format!(
                        "failed to create symlink {} -> AGENTS.md",
                        link_path.display()
                    )
                })?;
                created.push(link_path);
            }
        }
    }

    Ok(created)
}

pub fn load_env_map(path: &Path, out: &mut HashMap<String, String>) -> Result<()> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read env file {}", path.display()))?;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if !key.is_empty() {
                out.insert(key.to_string(), val.to_string());
            }
        }
    }
    Ok(())
}

fn resolve_gateway_secret(key: &str, file_map: &HashMap<String, String>) -> Option<String> {
    if let Some(v) = file_map.get(key) {
        if !v.is_empty() {
            return Some(v.clone());
        }
    }
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn default_log_level() -> String {
    "info".to_string()
}
fn default_timezone() -> String {
    "America/Chicago".to_string()
}
fn default_quiet_start() -> String {
    "23:00".to_string()
}
fn default_quiet_end() -> String {
    "05:00".to_string()
}
fn default_max_warm() -> usize {
    3
}
fn default_idle_ttl() -> u64 {
    1800
}
fn default_update_job_wait_secs() -> u64 {
    600
}
fn default_auto_update_hour() -> u8 {
    4
}
fn default_auto_update_jitter_mins() -> u16 {
    15
}
fn default_max_background_workers() -> usize {
    2
}
fn default_http_bind() -> String {
    "127.0.0.1:7780".to_string()
}
fn default_max_body() -> usize {
    65_536
}
fn default_cooldown_secs() -> u64 {
    1800
}
fn default_allowed_origins() -> Vec<String> {
    vec!["telegram".to_string()]
}
fn default_true() -> bool {
    true
}
fn default_turn_timeout() -> u64 {
    1800
}
fn default_approval_policy() -> ApprovalPolicy {
    ApprovalPolicy::TelegramInteractive
}
fn default_approval_timeout() -> u64 {
    300
}
fn default_approval_handler_timeout() -> u64 {
    120
}
fn default_edit_interval_ms() -> u64 {
    1800
}
fn default_env_passthrough() -> Vec<String> {
    vec!["HOME".to_string(), "USER".to_string(), "TMPDIR".to_string()]
}
fn default_forbidden_prefixes() -> Vec<String> {
    vec![
        "~/.gemini".to_string(),
        "~/.claude".to_string(),
        "~/.codex".to_string(),
        "~/.config/tau".to_string(),
        "~/.ssh".to_string(),
    ]
}
fn default_kanban_mode() -> KanbanMode {
    KanbanMode::Off
}
fn default_kanban_poll_secs() -> u64 {
    60
}
fn default_kanban_max_workers() -> usize {
    2
}
fn default_kanban_lease_secs() -> u64 {
    1800
}
fn default_kanban_worker_prefix() -> String {
    "tau".to_string()
}
fn default_kanban_owner_label() -> String {
    "from-owner".to_string()
}
fn default_quarantine_label() -> String {
    "needs-approval".to_string()
}
fn default_memory_decay_days() -> f64 {
    30.0
}
fn default_embeddings_provider() -> String {
    "none".to_string()
}
fn default_flush_min_turns() -> u32 {
    4
}
fn default_ack_reaction() -> Option<String> {
    Some("👀".to_string())
}
fn default_peer_timeout_secs() -> u64 {
    15
}

fn is_valid_env_var_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn ensure_agent_doc_symlinks_creates_and_preserves_existing() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();

        // Without AGENTS.md, nothing is created
        let created = ensure_agent_doc_symlinks(ws).unwrap();
        assert!(created.is_empty());
        assert!(std::fs::symlink_metadata(ws.join("GEMINI.md")).is_err());
        assert!(std::fs::symlink_metadata(ws.join("CLAUDE.md")).is_err());

        // Create AGENTS.md and a pre-existing regular GEMINI.md
        std::fs::write(ws.join("AGENTS.md"), "# Canonical instructions\n").unwrap();
        std::fs::write(ws.join("GEMINI.md"), "# Custom Gemini instructions\n").unwrap();

        let created = ensure_agent_doc_symlinks(ws).unwrap();

        #[cfg(unix)]
        {
            assert_eq!(created, vec![ws.join("CLAUDE.md")]);

            // Existing regular GEMINI.md must never be overwritten
            let gemini_meta = std::fs::symlink_metadata(ws.join("GEMINI.md")).unwrap();
            assert!(!gemini_meta.file_type().is_symlink());
            assert_eq!(
                std::fs::read_to_string(ws.join("GEMINI.md")).unwrap(),
                "# Custom Gemini instructions\n"
            );

            // CLAUDE.md must be a relative symlink to AGENTS.md
            let claude_meta = std::fs::symlink_metadata(ws.join("CLAUDE.md")).unwrap();
            assert!(claude_meta.file_type().is_symlink());
            assert_eq!(
                std::fs::read_link(ws.join("CLAUDE.md")).unwrap(),
                Path::new("AGENTS.md")
            );
            assert_eq!(
                std::fs::read_to_string(ws.join("CLAUDE.md")).unwrap(),
                "# Canonical instructions\n"
            );

            // Remove regular GEMINI.md; next sync should create GEMINI.md -> AGENTS.md
            std::fs::remove_file(ws.join("GEMINI.md")).unwrap();
            let created2 = ensure_agent_doc_symlinks(ws).unwrap();
            assert_eq!(created2, vec![ws.join("GEMINI.md")]);
            assert_eq!(
                std::fs::read_link(ws.join("GEMINI.md")).unwrap(),
                Path::new("AGENTS.md")
            );

            // Idempotent when both symlinks already exist
            let created3 = ensure_agent_doc_symlinks(ws).unwrap();
            assert!(created3.is_empty());

            // Existing broken symlink must also never be clobbered
            std::fs::remove_file(ws.join("CLAUDE.md")).unwrap();
            std::os::unix::fs::symlink("NONEXISTENT.md", ws.join("CLAUDE.md")).unwrap();
            let created4 = ensure_agent_doc_symlinks(ws).unwrap();
            assert!(created4.is_empty());
            assert_eq!(
                std::fs::read_link(ws.join("CLAUDE.md")).unwrap(),
                Path::new("NONEXISTENT.md")
            );
        }
    }

    #[test]
    fn orchestrator_mode_config_parsing_and_validation() {
        let valid_toml = r#"
[hub]
name = "orch-test"
state_db = "/tmp/tau-orch-cfg/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
acp_mode = "auto"

[profiles.main]
enabled = true
workspace = "/tmp/tau-orch-ws"
primary_backend = "agy"
approval_policy = "telegram_interactive"
approval_allow_always = "show"

[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
worker_cli_dir_name = "tau-main-custom-worker"
allow_memory_writes = true

[profiles.main.worker_permissions]
extra_dirs = ["/tmp/tau-orch-code"]
"#;
        let raw: TauConfig = toml::from_str(valid_toml).expect("valid TOML");
        let resolved = ResolvedConfig::from_raw(raw).expect("valid ResolvedConfig");
        let prof = &resolved.raw.profiles["main"];
        let perms = prof.permissions.as_ref().unwrap();
        assert_eq!(perms.mode, Some(AgyPermissionMode::Orchestrator));
        assert_eq!(perms.worker_mode, Some(AgyPermissionMode::Trusted));
        assert_eq!(
            perms.worker_cli_dir_name.as_deref(),
            Some("tau-main-custom-worker")
        );
        assert_eq!(perms.allow_memory_writes, Some(true));
        assert_eq!(
            prof.worker_permissions.as_ref().unwrap().extra_dirs,
            vec!["/tmp/tau-orch-code".to_string()]
        );
        // Orchestrator always hides `Always Allow` even when `approval_allow_always = "show"`
        assert_eq!(
            prof.effective_allow_always_mode(resolved.raw.backends.get("agy")),
            AllowAlwaysMode::Hide
        );

        // Reject invalid worker_cli_dir_name
        let bad_worker_dir = valid_toml.replace("tau-main-custom-worker", "../escape");
        let raw_bad: TauConfig = toml::from_str(&bad_worker_dir).unwrap();
        let err = ResolvedConfig::from_raw(raw_bad).unwrap_err();
        assert!(
            err.to_string().contains("worker_cli_dir_name"),
            "expected worker_cli_dir_name error, got: {err}"
        );

        // Reject relative path inside worker_permissions
        let bad_worker_path = valid_toml.replace("/tmp/tau-orch-code", "relative/dir");
        let raw_bad2: TauConfig = toml::from_str(&bad_worker_path).unwrap();
        let err2 = ResolvedConfig::from_raw(raw_bad2).unwrap_err();
        assert!(
            err2.to_string().contains("worker_permissions"),
            "expected worker_permissions path error, got: {err2}"
        );
    }

    #[test]
    fn auto_update_config_defaults_parsing_and_validation() {
        let base_toml = r#"
[hub]
name = "auto-update-test"
state_db = "/tmp/tau-au-cfg/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.cli]
kind = "headless_cli"
command = "/usr/local/bin/claude"
[profiles.main]
enabled = true
workspace = "/tmp/tau-au-ws"
primary_backend = "cli"
"#;
        // Defaults when omitted: safe off-by-default for existing configs, hour=4, jitter=15
        let raw: TauConfig = toml::from_str(base_toml).expect("valid TOML");
        let resolved = ResolvedConfig::from_raw(raw).expect("valid defaults");
        assert!(!resolved.raw.hub.auto_update);
        assert_eq!(resolved.raw.hub.auto_update_hour, 4);
        assert_eq!(resolved.raw.hub.auto_update_jitter_mins, 15);

        // Explicit valid settings including boundary values (hour=0, hour=23, jitter=0)
        for (hour, jitter) in [(0u8, 0u16), (4, 15), (23, 60)] {
            let custom = base_toml.replace(
                "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"",
                &format!(
                    "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"\nauto_update = true\nauto_update_hour = {hour}\nauto_update_jitter_mins = {jitter}\nupdate_repo = \"owner/tau\""
                ),
            );
            let r: TauConfig = toml::from_str(&custom).unwrap();
            let res = ResolvedConfig::from_raw(r).unwrap();
            assert!(res.raw.hub.auto_update);
            assert_eq!(res.raw.hub.auto_update_hour, hour);
            assert_eq!(res.raw.hub.auto_update_jitter_mins, jitter);
        }

        // Reject auto_update_hour > 23
        for bad_hour in [24u8, 25, 255] {
            let bad = base_toml.replace(
                "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"",
                &format!("state_db = \"/tmp/tau-au-cfg/tau.sqlite\"\nauto_update_hour = {bad_hour}"),
            );
            let r: TauConfig = toml::from_str(&bad).unwrap();
            let err = ResolvedConfig::from_raw(r).unwrap_err();
            assert!(
                err.to_string().contains("auto_update_hour"),
                "expected auto_update_hour error for {bad_hour}, got: {err}"
            );
        }

        // Reject auto_update_jitter_mins > 720
        let bad_jitter = base_toml.replace(
            "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"",
            "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"\nauto_update_jitter_mins = 721",
        );
        let r_bad_jitter: TauConfig = toml::from_str(&bad_jitter).unwrap();
        let err_jitter = ResolvedConfig::from_raw(r_bad_jitter).unwrap_err();
        assert!(
            err_jitter.to_string().contains("auto_update_jitter_mins"),
            "expected auto_update_jitter_mins error, got: {err_jitter}"
        );

        // Reject invalid update_repo slug
        let bad_repo = base_toml.replace(
            "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"",
            "state_db = \"/tmp/tau-au-cfg/tau.sqlite\"\nupdate_repo = \"https://github.com/owner/tau\"",
        );
        let r_bad_repo: TauConfig = toml::from_str(&bad_repo).unwrap();
        let err_repo = ResolvedConfig::from_raw(r_bad_repo).unwrap_err();
        assert!(
            err_repo.to_string().contains("update_repo"),
            "expected update_repo error, got: {err_repo}"
        );
    }

    #[test]
    fn openrouter_backend_config_validation_and_child_env() {
        let dir = tempfile::TempDir::new().unwrap();
        let secrets = dir.path().join("secrets.env");
        std::fs::write(&secrets, "OPENROUTER_API_KEY=sk-or-test-key\n").unwrap();
        let state_db = dir.path().join("tau.sqlite");
        let ws = dir.path().join("ws");

        let valid_toml = format!(
            r#"
[hub]
name = "or-test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [123456789]
gateway_secrets_file = {:?}
[backends.openrouter_flash]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json"]
models = ["openai/gpt-6.3-astra"]
[backends.openrouter_flash.openrouter]
model = "deepseek/deepseek-v4.1-flash-1214"
provider_order = ["deepseek"]
allow_fallbacks = false
require_parameters = true
[backends.openrouter_flash.openrouter.model_providers]
"openai/gpt-6.3-astra" = ["openai"]
[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "openrouter_flash"
[profiles.main.default_models]
openrouter_flash = "deepseek/deepseek-v4.1-flash-1214"
"#,
            state_db.display().to_string(),
            secrets.display().to_string(),
            ws.display().to_string(),
        );
        let raw: TauConfig = toml::from_str(&valid_toml).expect("valid OpenRouter TOML");
        let resolved = ResolvedConfig::from_raw(raw).expect("valid OpenRouter ResolvedConfig");
        let prof = &resolved.raw.profiles["main"];
        let bcfg = &resolved.raw.backends["openrouter_flash"];
        let env = resolved.build_child_env(prof, bcfg).expect("child env");
        assert_eq!(env["ANTHROPIC_BASE_URL"], "https://openrouter.ai/api");
        assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "sk-or-test-key");
        assert_eq!(env["ANTHROPIC_API_KEY"], "");
        assert_eq!(env["ANTHROPIC_MODEL"], "deepseek/deepseek-v4.1-flash-1214");

        // Missing API key fails closed in build_child_env
        let empty_secrets = dir.path().join("empty.env");
        std::fs::write(&empty_secrets, "OTHER_KEY=1\n").unwrap();
        let no_key_toml = valid_toml.replace(
            &secrets.display().to_string(),
            &empty_secrets.display().to_string(),
        );
        let mut resolved_no_key =
            ResolvedConfig::from_raw(toml::from_str(&no_key_toml).unwrap()).unwrap();
        resolved_no_key.gateway_secrets.remove("OPENROUTER_API_KEY");
        if std::env::var_os("OPENROUTER_API_KEY").is_none() {
            let err = resolved_no_key
                .build_child_env(
                    &resolved_no_key.raw.profiles["main"],
                    &resolved_no_key.raw.backends["openrouter_flash"],
                )
                .unwrap_err();
            assert!(err.to_string().contains("OPENROUTER_API_KEY"));
        }

        // Reject [openrouter] on non-claude_stream_json backend
        let bad_proto = valid_toml.replace("claude_stream_json", "codex_jsonl");
        let err = ResolvedConfig::from_raw(toml::from_str(&bad_proto).unwrap()).unwrap_err();
        assert!(err.to_string().contains("claude_stream_json"));
    }

    #[test]
    fn build_child_env_propagates_browser_cdp_url_with_backend_override() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let state_db = dir.path().join("tau.sqlite");

        // 1. `[browser].cdp_url` propagates to `TAU_BROWSER_CDP_URL`.
        let toml_with_cdp = format!(
            r#"
[hub]
name = "cdp-env-test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [123456789]
[browser]
cdp_url = "http://127.0.0.1:9334"
[backends.local_browser]
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/bin/true"
[backends.override_browser]
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/bin/true"
[backends.override_browser.env]
TAU_BROWSER_CDP_URL = "http://127.0.0.1:9444"
[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "local_browser"
"#,
            state_db.display().to_string(),
            ws.display().to_string(),
        );
        let resolved = ResolvedConfig::from_raw(toml::from_str(&toml_with_cdp).unwrap()).unwrap();
        let prof = &resolved.raw.profiles["main"];

        let env_default = resolved
            .build_child_env(prof, &resolved.raw.backends["local_browser"])
            .unwrap();
        assert_eq!(
            env_default.get(crate::browser::BROWSER_CDP_URL_ENV).map(String::as_str),
            Some("http://127.0.0.1:9334")
        );

        // 2. Explicit `[backends.<id>.env].TAU_BROWSER_CDP_URL` overrides `[browser].cdp_url`.
        let env_override = resolved
            .build_child_env(prof, &resolved.raw.backends["override_browser"])
            .unwrap();
        assert_eq!(
            env_override.get(crate::browser::BROWSER_CDP_URL_ENV).map(String::as_str),
            Some("http://127.0.0.1:9444")
        );

        // 3. When `[browser].cdp_url` is absent, `TAU_BROWSER_CDP_URL` is omitted.
        let toml_no_cdp = toml_with_cdp.replace(
            "[browser]\ncdp_url = \"http://127.0.0.1:9334\"\n",
            "",
        );
        let resolved_no_cdp =
            ResolvedConfig::from_raw(toml::from_str(&toml_no_cdp).unwrap()).unwrap();
        let env_absent = resolved_no_cdp
            .build_child_env(
                &resolved_no_cdp.raw.profiles["main"],
                &resolved_no_cdp.raw.backends["local_browser"],
            )
            .unwrap();
        assert!(!env_absent.contains_key(crate::browser::BROWSER_CDP_URL_ENV));
    }

    #[test]
    fn approvals_handlers_config_defaults_and_validation() {
        let base_toml = r#"
[hub]
name = "approvals-test"
state_db = "/tmp/tau-appr-cfg/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.cli]
kind = "headless_cli"
command = "/usr/local/bin/claude"
[profiles.main]
enabled = true
workspace = "/tmp/tau-appr-ws"
primary_backend = "cli"
"#;
        // Omitted [approvals] defaults cleanly to empty handlers
        let res_empty = ResolvedConfig::from_raw(toml::from_str(base_toml).unwrap()).unwrap();
        assert!(res_empty.raw.approvals.handlers.is_empty());

        // Valid handler with defaults and explicit fields
        let valid_toml = format!(
            r#"{base_toml}
[approvals.handlers.pdf_sign]
command = "/usr/local/bin/tau-sign-handler"
args = ["--strict"]
allowed_modes = ["sign_only", "sign_and_email"]

[approvals.handlers.deploy-prod_1]
command = "/usr/local/bin/deploy-hook"
timeout_secs = 45
"#
        );
        let res = ResolvedConfig::from_raw(toml::from_str(&valid_toml).unwrap()).unwrap();
        let h1 = &res.raw.approvals.handlers["pdf_sign"];
        assert_eq!(h1.command, "/usr/local/bin/tau-sign-handler");
        assert_eq!(h1.args, vec!["--strict".to_string()]);
        assert_eq!(h1.timeout_secs, 120);
        assert_eq!(
            h1.allowed_modes,
            vec!["sign_only".to_string(), "sign_and_email".to_string()]
        );
        let h2 = &res.raw.approvals.handlers["deploy-prod_1"];
        assert_eq!(h2.timeout_secs, 45);
        assert!(h2.allowed_modes.is_empty());

        // Reject uppercase/invalid handler name
        let bad_name = format!(
            "{base_toml}\n[approvals.handlers.BadName]\ncommand = \"/bin/echo\"\n"
        );
        assert!(ResolvedConfig::from_raw(toml::from_str(&bad_name).unwrap()).is_err());

        // Reject empty command
        let bad_cmd = format!(
            "{base_toml}\n[approvals.handlers.good_name]\ncommand = \"   \"\n"
        );
        assert!(ResolvedConfig::from_raw(toml::from_str(&bad_cmd).unwrap()).is_err());

        // Reject timeout_secs = 0
        let bad_timeout = format!(
            "{base_toml}\n[approvals.handlers.good_name]\ncommand = \"/bin/echo\"\ntimeout_secs = 0\n"
        );
        assert!(ResolvedConfig::from_raw(toml::from_str(&bad_timeout).unwrap()).is_err());

        // Reject reserved 'cancel' or invalid mode in allowed_modes
        let bad_mode = format!(
            "{base_toml}\n[approvals.handlers.good_name]\ncommand = \"/bin/echo\"\nallowed_modes = [\"cancel\"]\n"
        );
        assert!(ResolvedConfig::from_raw(toml::from_str(&bad_mode).unwrap()).is_err());
    }
}
