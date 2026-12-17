//! Configuration schema, `~` expansion, secrets loading, and strict validation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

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
    #[serde(default)]
    pub update_repo: Option<String>,
    #[serde(default)]
    pub service_name: Option<String>,
    #[serde(default)]
    pub codesign_identity: Option<String>,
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

#[derive(Debug, Clone, Deserialize)]
pub struct HttpTokenConfig {
    pub name: String,
    pub token_env: String,
    pub profiles: Vec<String>,
    pub targets: Vec<String>,
    #[serde(default)]
    pub allow_quiet_hours_override: bool,
    #[serde(default)]
    pub side_effectful: bool,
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
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct AgyPermissionsConfig {
    #[serde(default)]
    pub cli_dir_name: Option<String>,
    #[serde(default)]
    pub mode: Option<AgyPermissionMode>,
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
    #[serde(default)]
    pub fallback_backends: Vec<String>,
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
}

impl ProfileConfig {
    /// Resolve effective `AllowAlwaysMode` for this profile (optionally considering its backend's
    /// managed permission mode).
    ///
    /// - Locked permission mode (`mode = "locked"`) always forces `AllowAlwaysMode::Hide`.
    /// - Explicit `approval_allow_always` in `config.toml` is honored otherwise.
    /// - When omitted, unlocked `telegram_interactive` profiles default to `AllowAlwaysMode::Show`,
    ///   while `policy_locked = true` or non-interactive profiles default safely to `AllowAlwaysMode::Hide`.
    pub fn effective_allow_always_mode(&self, backend: Option<&BackendConfig>) -> AllowAlwaysMode {
        let effective_perm_mode = self
            .permissions
            .as_ref()
            .and_then(|p| p.mode)
            .or_else(|| {
                backend
                    .and_then(|b| b.permissions.as_ref())
                    .and_then(|p| p.mode)
            });

        if effective_perm_mode == Some(AgyPermissionMode::Locked) {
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

#[derive(Debug, Clone, Deserialize)]
pub struct TelegramProfileConfig {
    pub token_env: String,
    #[serde(default = "default_true")]
    pub stream_edits: bool,
    #[serde(default = "default_edit_interval_ms")]
    pub edit_interval_ms: u64,
    #[serde(default)]
    pub default_chat_id: Option<i64>,
}

/// Validated, path-expanded runtime configuration with gateway secrets isolated in memory.
#[derive(Debug, Clone)]
pub struct ResolvedConfig {
    pub raw: TauConfig,
    pub state_db_path: PathBuf,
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

    pub fn from_raw(raw: TauConfig) -> Result<Self> {
        if raw.security.allowed_telegram_user_ids.is_empty() {
            bail!("security.allowed_telegram_user_ids must not be empty");
        }

        let state_db_path = expand_tilde_str(&raw.hub.state_db)?;
        if !state_db_path.is_absolute() {
            bail!("hub.state_db must be an absolute path (got {})", raw.hub.state_db);
        }

        let mut forbidden_prefixes = Vec::new();
        for p in &raw.security.forbidden_workspace_prefixes {
            forbidden_prefixes.push(expand_tilde_str(p)?);
        }

        // Load gateway secrets into memory only (NEVER forwarded to child CLIs)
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

            if let Some(ref tg) = p.telegram {
                let token = resolve_gateway_secret(&tg.token_env, &gateway_secrets);
                if let Some(tok) = token {
                    if !seen_tokens.insert(tok) {
                        bail!("duplicate Telegram bot token across profiles (detected on '{}')", name);
                    }
                }
            }
        }

        // Validate Kanban board backend paths if enabled
        if let Some(ref kb) = raw.kanban {
            if kb.mode != KanbanMode::Off {
                if kb.board_db.is_none() && kb.board_cli.is_none() {
                    bail!("kanban requires at least one of kanban.board_db or kanban.board_cli when mode != off");
                }
                if let Some(ref db_str) = kb.board_db {
                    let db_path = expand_tilde_str(db_str)?;
                    if !db_path.is_absolute() {
                        bail!(
                            "kanban.board_db must be an absolute path (got '{}')",
                            db_str
                        );
                    }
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
        // Explicit backend env overrides passthrough (e.g. full PATH under launchd)
        for (k, v) in &backend.env {
            env.insert(k.clone(), v.clone());
        }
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
}
