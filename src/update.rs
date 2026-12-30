//! Self-update engine for `tau update`.
//!
//! Supports three update sources:
//! 1. GitHub Releases (with fail-closed SHA-256 verification against `SHA256SUMS`,
//!    `SHA256SUMS.txt`, or `{asset}.sha256`),
//! 2. Local source directory (`--from-source <dir>`),
//! 3. Local prebuilt binary (`--from-binary <path>` with optional `--sha256 <hex>`).
//!
//! All updates stage into `<install_dir>/.tau.update.<pid>.tmp` on the same filesystem,
//! optionally codesign on macOS, verify `--version` and `check-config` before touching the live
//! binary, back up the existing binary to `.tau.prev`, atomically `rename(2)` into place, and
//! optionally restart the background LaunchAgent / systemd user service with `/health`
//! verification and automatic rollback on failure.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Timelike, Utc};
use chrono_tz::Tz;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::process::Command as TokioCommand;
use tokio::sync::watch;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::chat_update::{UpdateLock, CHAT_UPDATE_LOCK};
use crate::config::{expand_tilde, ResolvedConfig};
use crate::db::Db;
use crate::http::quiet_hours_defer_until;
use crate::jobs::JobManager;
use crate::outbox::{deliver_or_enqueue, OutboxEnqueueRequest, OUTBOX_MAX_ATTEMPTS};
use crate::session::ProfileRunner;

pub const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";
/// Env var the tau daemon sets (to its own PID) on every spawned backend/agent child so a nested
/// `tau update` can detect it is running inside the service and auto-switch to a detached restart.
pub const SERVICE_PID_ENV: &str = "TAU_SERVICE_PID";
/// Upper bound on parent-process hops when walking the ancestor chain (guards against cycles/races).
const MAX_ANCESTOR_DEPTH: usize = 64;
/// Upper bound on any single service-manager / `ps` probe used for auto-detach detection.
const DETECTION_PROBE_TIMEOUT: Duration = Duration::from_secs(3);
const DEFAULT_HEALTH_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(500);
/// Default maximum wait for active background jobs to drain before restarting (10 minutes).
pub const DEFAULT_JOB_WAIT_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// Default poll interval while waiting for active background jobs to drain.
pub const DEFAULT_JOB_WAIT_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Cross-process lock file inside `<install_dir>` preventing concurrent CLI/daemon swaps from
/// clobbering `.tau.prev`.
pub const UPDATE_LOCK_FILENAME: &str = ".tau-update.lock";
/// Watchdog verdict file inside the state directory (`"ok"` vs `"rolled_back"`).
pub const AUTO_UPDATE_VERDICT_FILENAME: &str = "auto_update.verdict";
/// Grace window added to `health_timeout_secs` before `reconcile_pending_auto_update` falls back
/// to SHA comparison when no explicit watchdog verdict file exists yet.
pub const AUTO_UPDATE_VERDICT_GRACE_SECS: i64 = 60;

/// Classification of update failures so daily auto-update only pins `last_failed_tag` on
/// integrity/verification defects rather than transient network/disk/keychain hiccups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateFailureKind {
    /// Checksum missing/mismatched, archive corrupt, `--version` failed, or `check-config` failed.
    Verification,
    /// Network, disk, keychain/codesign, or other transient environment errors.
    Transient,
}

/// Typed update error carried inside `anyhow::Error` for `is_verification_failure` inspection.
#[derive(Debug, Clone)]
pub struct UpdateError {
    pub kind: UpdateFailureKind,
    pub message: String,
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for UpdateError {}

fn verification_err(msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(UpdateError {
        kind: UpdateFailureKind::Verification,
        message: msg.into(),
    })
}

/// Returns `true` when `err` (or any cause in its chain) represents a release integrity or
/// pre-swap verification failure (checksum, manifest, archive, `--version`, or `check-config`).
pub fn is_verification_failure(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<UpdateError>()
            .is_some_and(|u| u.kind == UpdateFailureKind::Verification)
    })
}

/// Cross-process exclusive file lock (`flock`) protecting `<install_dir>` during binary staging,
/// `.tau.prev` backup, atomic swap, and service restart.
pub struct ProcessUpdateLock {
    _file: File,
    pub path: PathBuf,
}

impl ProcessUpdateLock {
    /// Try to acquire an exclusive non-blocking lock on `<install_dir>/.tau.update.lock`.
    /// Returns `Ok(None)` if another process currently holds the lock.
    pub fn try_acquire(install_dir: &Path) -> Result<Option<Self>> {
        fs::create_dir_all(install_dir).with_context(|| {
            format!(
                "failed to create install directory {} for update lock",
                install_dir.display()
            )
        })?;
        let lock_path = install_dir.join(UPDATE_LOCK_FILENAME);
        let mut opts = fs::OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&lock_path)
            .with_context(|| format!("failed to open update lock {}", lock_path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self {
                _file: file,
                path: lock_path,
            })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(err)) => Err(err).with_context(|| {
                format!("failed to acquire exclusive lock on {}", lock_path.display())
            }),
        }
    }
}

/// Resolve the auto-update watchdog verdict file path next to `state_db_path`.
pub fn auto_update_verdict_path(state_db_path: &Path) -> PathBuf {
    state_db_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(AUTO_UPDATE_VERDICT_FILENAME)
}

/// CLI / programmatic options for `tau update`.
#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub config_path: PathBuf,
    pub repo: Option<String>,
    pub version: Option<String>,
    pub from_source: Option<PathBuf>,
    pub from_binary: Option<PathBuf>,
    pub sha256: Option<String>,
    pub install_path: Option<PathBuf>,
    pub target: Option<String>,
    pub check: bool,
    pub force: bool,
    pub no_restart: bool,
    pub detach_restart: bool,
    /// Disable auto-switching to a detached restart when invoked from inside the tau service.
    pub no_auto_detach: bool,
    /// Skip waiting for active background jobs to drain before restarting.
    pub no_wait_jobs: bool,
    /// Maximum seconds to wait for active background jobs to drain before restarting anyway.
    /// Defaults to `hub.update_job_wait_secs` (600s = 10 min).
    pub wait_jobs_timeout_secs: Option<u64>,
    pub service: Option<String>,
    pub codesign_identity: Option<String>,
    pub skip_config_check: bool,
}

impl UpdateOptions {
    pub fn default_with_config(config_path: PathBuf) -> Self {
        Self {
            config_path,
            repo: None,
            version: None,
            from_source: None,
            from_binary: None,
            sha256: None,
            install_path: None,
            target: None,
            check: false,
            force: false,
            no_restart: false,
            detach_restart: false,
            no_auto_detach: false,
            no_wait_jobs: false,
            wait_jobs_timeout_secs: None,
            service: None,
            codesign_identity: None,
            skip_config_check: false,
        }
    }
}

/// Internal runtime knobs used by hermetic tests (mock GitHub API, mock service manager, fast timeouts).
#[derive(Clone)]
pub struct UpdateRuntime {
    pub github_api_base: String,
    pub current_version: String,
    pub health_url_override: Option<String>,
    pub health_timeout: Duration,
    pub health_poll_interval: Duration,
    pub job_wait_poll_interval: Duration,
    /// Override for `TAU_JOB_ID` self-exclusion in tests (`None` = read process env).
    pub self_job_id_override: Option<Option<String>>,
    /// Override for local HTTP `/jobs` endpoint in tests: `(url, optional_bearer_token)`.
    pub jobs_url_override: Option<(String, Option<String>)>,
}

impl Default for UpdateRuntime {
    fn default() -> Self {
        Self {
            github_api_base: DEFAULT_GITHUB_API_BASE.to_string(),
            current_version: env!("CARGO_PKG_VERSION").to_string(),
            health_url_override: None,
            health_timeout: DEFAULT_HEALTH_TIMEOUT,
            health_poll_interval: DEFAULT_HEALTH_POLL_INTERVAL,
            job_wait_poll_interval: DEFAULT_JOB_WAIT_POLL_INTERVAL,
            self_job_id_override: None,
            jobs_url_override: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveJobInfo {
    pub job_id: String,
    pub profile_name: String,
    pub status: String,
    pub prompt_preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrainWaitOutcome {
    NoActiveJobs,
    Drained {
        waited_secs: u64,
        waited_job_ids: Vec<String>,
    },
    TimedOut {
        waited_secs: u64,
        remaining: Vec<ActiveJobInfo>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateStatus {
    CheckUpdateAvailable,
    CheckUpToDate,
    UpToDate,
    Updated,
}

#[derive(Debug, Clone)]
pub struct UpdateOutcome {
    pub status: UpdateStatus,
    pub current_version: String,
    pub target_version: Option<String>,
    pub source_desc: String,
    pub asset_name: Option<String>,
    pub install_path: Option<PathBuf>,
    pub backup_path: Option<PathBuf>,
    /// Verified SHA-256 of the downloaded release asset (tarball/binary) or built binary.
    pub sha256: Option<String>,
    /// SHA-256 of the actual extracted/staged binary installed at `install_path` (after codesign).
    pub installed_sha256: Option<String>,
    pub service_action: Option<String>,
    /// Optional post-update built-in skill sync summary (when synced directly by `tau update`).
    pub builtin_skills_synced: Option<String>,
    /// Optional non-fatal warning when built-in skill prerequisites (`uv`/`ffmpeg`) are missing.
    pub builtin_skills_warning: Option<String>,
}

/// Parameters for a detached service restart with post-restart `/health` verification and
/// automatic rollback from `.tau.prev` if the new binary fails to become healthy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetachedRollbackPlan {
    pub install_path: PathBuf,
    pub backup_path: PathBuf,
    pub health_url: String,
    pub health_timeout_secs: u64,
    /// Optional path where the detached watchdog atomically writes `"ok"` or `"rolled_back"`.
    pub verdict_path: Option<PathBuf>,
    /// When `true` (auto-update), fail synchronously if Linux `systemd-run --user` is unavailable
    /// so the caller can immediately restore `.tau.prev` instead of risking an unguarded restart.
    pub strict_watchdog: bool,
}

/// Abstraction over OS background service management (macOS launchd / Linux systemd --user).
#[async_trait]
pub trait ServiceManager: Send + Sync {
    fn describe(&self) -> String;
    async fn is_active(&self) -> Result<bool>;
    async fn restart(&self, detach: bool) -> Result<()>;
    /// Best-effort main PID of the running service (None when unknown / not running).
    async fn main_pid(&self) -> Option<u32> {
        None
    }
    /// Schedule a detached restart that verifies `/health` and automatically restores
    /// `plan.backup_path` (`.tau.prev`) over `plan.install_path` and restarts again if the
    /// upgraded daemon fails to become healthy. Defaults to plain `self.restart(true)`.
    async fn restart_detached_with_rollback(&self, _plan: &DetachedRollbackPlan) -> Result<()> {
        self.restart(true).await
    }
}

/// Returns true when `target_pid` is a strict ancestor of `start_pid`.
///
/// `ppid_of` maps a PID to its parent PID (None on lookup failure). The walk is capped at
/// `max_depth` hops, stops at PID 0/1 (init/launchd are never treated as the service), detects
/// cycles, and fails safe to `false` on any lookup error.
pub fn is_ancestor_pid<F>(start_pid: u32, target_pid: u32, max_depth: usize, mut ppid_of: F) -> bool
where
    F: FnMut(u32) -> Option<u32>,
{
    if target_pid <= 1 || start_pid == 0 || start_pid == target_pid {
        return false;
    }
    let mut seen = std::collections::HashSet::new();
    seen.insert(start_pid);
    let mut cur = start_pid;
    for _ in 0..max_depth {
        let Some(parent) = ppid_of(cur) else {
            return false;
        };
        if parent == target_pid {
            return true;
        }
        if parent <= 1 || !seen.insert(parent) {
            return false;
        }
        cur = parent;
    }
    false
}

/// Parses a `TAU_SERVICE_PID` value; rejects empty, non-numeric, and PID 0/1.
pub fn parse_service_pid(raw: Option<&str>) -> Option<u32> {
    raw.map(str::trim)
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|pid| *pid > 1)
}

/// Pure core of [`running_inside_service`]: true if either the `TAU_SERVICE_PID` env PID or the
/// service manager's main PID is an ancestor of `self_pid`.
pub fn running_inside_service_with<F>(
    self_pid: u32,
    env_service_pid: Option<u32>,
    service_main_pid: Option<u32>,
    max_depth: usize,
    mut ppid_of: F,
) -> bool
where
    F: FnMut(u32) -> Option<u32>,
{
    if let Some(pid) = env_service_pid {
        if is_ancestor_pid(self_pid, pid, max_depth, &mut ppid_of) {
            return true;
        }
    }
    if let Some(pid) = service_main_pid.filter(|p| Some(*p) != env_service_pid) {
        if is_ancestor_pid(self_pid, pid, max_depth, &mut ppid_of) {
            return true;
        }
    }
    false
}

/// Extracts the PPID (4th field) from a Linux `/proc/<pid>/stat` line.
/// The `comm` field may contain spaces/parens, so parse after the last `)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_stat_ppid(stat: &str) -> Option<u32> {
    let rest = &stat[stat.rfind(')')? + 1..];
    let mut fields = rest.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

/// Extracts `"PID" = <n>;` from `launchctl list <label>` output.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_launchctl_list_pid(out: &str) -> Option<u32> {
    out.lines()
        .find_map(|line| {
            let (key, val) = line.trim().split_once('=')?;
            if key.trim().trim_matches('"') != "PID" {
                return None;
            }
            val.trim().trim_end_matches(';').trim().parse::<u32>().ok()
        })
        .filter(|pid| *pid > 1)
}

/// Best-effort OS lookup of a process's parent PID. Fails safe to None.
fn system_ppid_of(pid: u32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        parse_proc_stat_ppid(&stat)
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let out = StdCommand::new("ps")
            .args(["-o", "ppid=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

/// Best-effort OS lookup of a process's executable basename (e.g. `tau`, `zsh`).
fn system_comm_of(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let comm = fs::read_to_string(format!("/proc/{pid}/comm")).ok()?;
        let trimmed = comm.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let out = StdCommand::new("ps")
            .args(["-o", "comm=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let raw = String::from_utf8_lossy(&out.stdout);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let base = Path::new(trimmed)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(trimmed);
        Some(base.to_string())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

/// Pure core of owner-CLI approval guard: returns `Some(reason)` when the caller appears to be
/// running inside a `tau` daemon, background worker, or agent subprocess rather than a direct
/// local owner shell.
pub fn detect_agent_approval_context_with<FP, FC>(
    self_pid: u32,
    job_id_env: Option<&str>,
    service_pid_env: Option<&str>,
    service_main_pid: Option<u32>,
    max_depth: usize,
    mut ppid_of: FP,
    mut comm_of: FC,
) -> Option<&'static str>
where
    FP: FnMut(u32) -> Option<u32>,
    FC: FnMut(u32) -> Option<String>,
{
    if job_id_env.map(str::trim).is_some_and(|s| !s.is_empty()) {
        return Some("TAU_JOB_ID is set (background worker context)");
    }
    if service_pid_env.map(str::trim).is_some_and(|s| !s.is_empty()) {
        return Some("TAU_SERVICE_PID is set (tau daemon subprocess context)");
    }
    if let Some(svc_pid) = service_main_pid {
        if is_ancestor_pid(self_pid, svc_pid, max_depth, &mut ppid_of) {
            return Some("process descends from the running tau service daemon");
        }
    }
    let mut seen = std::collections::HashSet::new();
    seen.insert(self_pid);
    let mut cur = self_pid;
    for _ in 0..max_depth {
        let Some(parent) = ppid_of(cur) else {
            break;
        };
        if parent <= 1 || !seen.insert(parent) {
            break;
        }
        if let Some(comm) = comm_of(parent) {
            if comm.trim() == "tau" {
                return Some("process descends from a tau daemon process");
            }
        }
        cur = parent;
    }
    None
}

/// Returns `Some(reason)` if this CLI invocation is running inside a `tau` worker or daemon
/// subprocess (including when env vars were cleared, via OS process-tree inspection).
pub async fn detect_agent_approval_context(config_path: &Path) -> Option<&'static str> {
    let job_id_env = std::env::var(crate::jobs::JOB_ID_ENV).ok();
    let service_pid_env = std::env::var(SERVICE_PID_ENV).ok();
    if let Some(reason) = detect_agent_approval_context_with(
        std::process::id(),
        job_id_env.as_deref(),
        service_pid_env.as_deref(),
        None,
        0,
        |_| None,
        |_| None,
    ) {
        return Some(reason);
    }

    let partial = load_partial_config(config_path);
    let svc_name = partial
        .hub
        .as_ref()
        .and_then(|h| h.service_name.as_deref());
    let service = OsServiceManager::resolve(None, svc_name);
    let main_pid = tokio::time::timeout(DETECTION_PROBE_TIMEOUT, service.main_pid())
        .await
        .ok()
        .flatten();
    let self_pid = std::process::id();
    let walk = tokio::task::spawn_blocking(move || {
        detect_agent_approval_context_with(
            self_pid,
            None,
            None,
            main_pid,
            MAX_ANCESTOR_DEPTH,
            system_ppid_of,
            system_comm_of,
        )
    });
    match tokio::time::timeout(DETECTION_PROBE_TIMEOUT, walk).await {
        Ok(Ok(reason)) => reason,
        _ => None,
    }
}

/// Detects whether the current process descends from the running tau service, either via the
/// daemon-injected `TAU_SERVICE_PID` env var or the service manager's main PID.
/// Any error (timeouts, missing tools, unreadable /proc) fails safe to `false`.
pub async fn running_inside_service(service: &dyn ServiceManager) -> bool {
    let env_pid = parse_service_pid(std::env::var(SERVICE_PID_ENV).ok().as_deref());
    let main_pid = tokio::time::timeout(DETECTION_PROBE_TIMEOUT, service.main_pid())
        .await
        .ok()
        .flatten();
    if env_pid.is_none() && main_pid.is_none() {
        return false;
    }
    let self_pid = std::process::id();
    let walk = tokio::task::spawn_blocking(move || {
        running_inside_service_with(
            self_pid,
            env_pid,
            main_pid,
            MAX_ANCESTOR_DEPTH,
            system_ppid_of,
        )
    });
    matches!(
        tokio::time::timeout(DETECTION_PROBE_TIMEOUT, walk).await,
        Ok(Ok(true))
    )
}

/// Whether auto-detach detection should run for these options. `--no-restart` and an explicit
/// `--detach-restart` take precedence; `--no-auto-detach` and `--check` disable it.
pub fn auto_detach_applicable(opts: &UpdateOptions) -> bool {
    !opts.no_restart && !opts.detach_restart && !opts.no_auto_detach && !opts.check
}

/// Best-effort partial config loader so `tau update` works before `tau init` or during migrations.
#[derive(Debug, Default, Deserialize)]
struct PartialConfig {
    #[serde(default)]
    hub: Option<PartialHubConfig>,
    #[serde(default)]
    security: Option<PartialSecurityConfig>,
    #[serde(default)]
    http: Option<PartialHttpConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialHubConfig {
    #[serde(default)]
    state_db: Option<String>,
    #[serde(default)]
    update_repo: Option<String>,
    #[serde(default)]
    update_job_wait_secs: Option<u64>,
    #[serde(default)]
    service_name: Option<String>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[serde(default)]
    codesign_identity: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialSecurityConfig {
    #[serde(default)]
    gateway_secrets_file: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialHttpTokenConfig {
    #[serde(default)]
    token_env: String,
}

#[derive(Debug, Default, Deserialize)]
struct PartialHttpConfig {
    #[serde(default)]
    enabled: bool,
    #[serde(default = "default_http_bind")]
    bind: String,
    #[serde(default)]
    tokens: Vec<PartialHttpTokenConfig>,
}

fn default_http_bind() -> String {
    "127.0.0.1:7780".to_string()
}

/// Format a human-readable list of active jobs being waited on.
pub fn format_active_jobs_brief(jobs: &[ActiveJobInfo]) -> String {
    jobs.iter()
        .map(|j| {
            let preview: String = j.prompt_preview.chars().take(60).collect();
            if preview.is_empty() {
                format!("`{}` ({})", j.job_id, j.status)
            } else {
                format!("`{}` ({}, {})", j.job_id, j.status, preview)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Format the initial waiting notice when active background jobs exist before a restart.
pub fn format_waiting_on_jobs_notice(jobs: &[ActiveJobInfo], timeout: Duration) -> String {
    let mins = timeout.as_secs() / 60;
    let rem_secs = timeout.as_secs() % 60;
    let cap_str = if mins > 0 && rem_secs == 0 {
        format!("{mins}m")
    } else if mins > 0 {
        format!("{mins}m{rem_secs}s")
    } else {
        format!("{}s", timeout.as_secs())
    };
    format!(
        "⏳ Waiting for {} active background job(s) to finish before restarting (up to {cap_str}): {}",
        jobs.len(),
        format_active_jobs_brief(jobs)
    )
}

/// Format the timeout warning when active background jobs did not drain in time.
pub fn format_wait_timeout_warning(jobs: &[ActiveJobInfo], waited: Duration) -> String {
    let ids = jobs
        .iter()
        .map(|j| format!("`{}`", j.job_id))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "⚠️ Timed out after {}s waiting for {} background job(s) ({ids}) to finish; restarting anyway.",
        waited.as_secs(),
        jobs.len()
    )
}

/// Filter active jobs to non-terminal jobs excluding `self_job_id`.
pub fn filter_waitable_jobs(
    jobs: Vec<ActiveJobInfo>,
    self_job_id: Option<&str>,
) -> Vec<ActiveJobInfo> {
    let self_id = self_job_id.map(str::trim).filter(|s| !s.is_empty());
    jobs.into_iter()
        .filter(|j| {
            crate::jobs::is_non_terminal_job_status(&j.status)
                && self_id != Some(j.job_id.as_str())
        })
        .collect()
}

/// Poll for active background jobs to drain before restarting, capped by `timeout` and excluding
/// `self_job_id` (e.g. `TAU_JOB_ID` when a background job itself invokes `tau update`).
pub async fn wait_for_active_jobs_to_drain<F, Fut, N, NFut>(
    timeout: Duration,
    poll_interval: Duration,
    self_job_id: Option<&str>,
    mut fetch_active: F,
    mut on_notice: N,
) -> DrainWaitOutcome
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<ActiveJobInfo>>>,
    N: FnMut(String) -> NFut,
    NFut: std::future::Future<Output = ()>,
{
    let initial = match fetch_active().await {
        Ok(list) => filter_waitable_jobs(list, self_job_id),
        Err(err) => {
            warn!(error = %err, "could not probe active background jobs before restart; proceeding");
            return DrainWaitOutcome::NoActiveJobs;
        }
    };
    if initial.is_empty() {
        return DrainWaitOutcome::NoActiveJobs;
    }

    let started = Instant::now();
    let deadline = started + timeout;
    let poll_step = poll_interval.max(Duration::from_millis(10));

    let mut active = initial;
    let mut seen_ids: Vec<String> = active.iter().map(|j| j.job_id.clone()).collect();
    let mut last_ids: Vec<String> = seen_ids.clone();

    on_notice(format_waiting_on_jobs_notice(&active, timeout)).await;

    loop {
        let now = Instant::now();
        if now >= deadline {
            on_notice(format_wait_timeout_warning(&active, started.elapsed())).await;
            return DrainWaitOutcome::TimedOut {
                waited_secs: started.elapsed().as_secs(),
                remaining: active,
            };
        }

        let sleep_dur = poll_step.min(deadline.saturating_duration_since(now));
        tokio::time::sleep(sleep_dur).await;

        match fetch_active().await {
            Ok(list) => {
                let next_active = filter_waitable_jobs(list, self_job_id);
                if next_active.is_empty() {
                    let waited_secs = started.elapsed().as_secs();
                    on_notice(format!(
                        "✅ Background jobs finished after {waited_secs}s; proceeding with restart."
                    ))
                    .await;
                    return DrainWaitOutcome::Drained {
                        waited_secs,
                        waited_job_ids: seen_ids,
                    };
                }
                for j in &next_active {
                    if !seen_ids.contains(&j.job_id) {
                        seen_ids.push(j.job_id.clone());
                    }
                }
                let next_ids: Vec<String> = next_active.iter().map(|j| j.job_id.clone()).collect();
                if next_ids != last_ids {
                    last_ids = next_ids;
                    on_notice(format!(
                        "⏳ Still waiting for {} active background job(s): {}",
                        next_active.len(),
                        format_active_jobs_brief(&next_active)
                    ))
                    .await;
                }
                active = next_active;
            }
            Err(err) => {
                warn!(error = %err, "transient error probing active background jobs during drain wait");
            }
        }
    }
}

fn resolve_partial_http_token(partial: &PartialConfig) -> Option<String> {
    let http = partial.http.as_ref()?;
    if http.tokens.is_empty() {
        return None;
    }
    let mut secrets = std::collections::HashMap::new();
    if let Some(sec_path) = partial
        .security
        .as_ref()
        .and_then(|s| s.gateway_secrets_file.as_deref())
    {
        if let Ok(expanded) = crate::config::expand_tilde_str(sec_path) {
            if expanded.is_file() {
                let _ = crate::config::load_env_map(&expanded, &mut secrets);
            }
        }
    }
    for tok in &http.tokens {
        if let Some(v) = secrets.get(&tok.token_env).filter(|s| !s.is_empty()) {
            return Some(v.clone());
        }
        if let Ok(v) = std::env::var(&tok.token_env) {
            if !v.trim().is_empty() {
                return Some(v);
            }
        }
    }
    None
}

async fn fetch_active_jobs_via_http(
    client: &reqwest::Client,
    url: &str,
    bearer: Option<&str>,
) -> Result<Vec<ActiveJobInfo>> {
    let mut req = client.get(url).timeout(Duration::from_secs(3));
    if let Some(tok) = bearer {
        req = req.header("Authorization", format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {} from {url}", resp.status());
    }
    let val: serde_json::Value = resp.json().await?;
    let arr = val
        .get("jobs")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for item in arr {
        let Some(job_id) = item.get("job_id").and_then(|v| v.as_str()) else {
            continue;
        };
        let status = item
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !crate::jobs::is_non_terminal_job_status(&status) {
            continue;
        }
        out.push(ActiveJobInfo {
            job_id: job_id.to_string(),
            profile_name: item
                .get("profile_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            status,
            prompt_preview: item
                .get("prompt_preview")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        });
    }
    Ok(out)
}

async fn fetch_active_jobs_via_sqlite(db_path: PathBuf) -> Result<Vec<ActiveJobInfo>> {
    tokio::task::spawn_blocking(move || {
        if !db_path.is_file() {
            return Ok(Vec::new());
        }
        let conn = rusqlite::Connection::open_with_flags(
            &db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
                | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let _ = conn.pragma_update(None, "busy_timeout", 2000);
        let mut stmt = match conn.prepare(
            "SELECT job_id, profile_name, status, prompt_preview
             FROM background_jobs
             WHERE status IN ('running', 'queued', 'finishing', 'steering')
             ORDER BY created_at ASC",
        ) {
            Ok(s) => s,
            Err(_) => return Ok(Vec::new()),
        };
        let rows = stmt
            .query_map([], |r| {
                Ok(ActiveJobInfo {
                    job_id: r.get(0)?,
                    profile_name: r.get(1)?,
                    status: r.get(2)?,
                    prompt_preview: r.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    })
    .await?
}

async fn fetch_active_jobs_for_cli(
    client: &reqwest::Client,
    partial: &PartialConfig,
    runtime: &UpdateRuntime,
) -> Result<Vec<ActiveJobInfo>> {
    if let Some((ref url, ref tok)) = runtime.jobs_url_override {
        return fetch_active_jobs_via_http(client, url, tok.as_deref()).await;
    }
    if let Some(ref http) = partial.http {
        if http.enabled {
            if let Some(tok) = resolve_partial_http_token(partial) {
                let url = format!("http://{}/jobs?limit=100", http.bind);
                if let Ok(jobs) = fetch_active_jobs_via_http(client, &url, Some(&tok)).await {
                    return Ok(jobs);
                }
            }
        }
    }
    if let Some(db_str) = partial.hub.as_ref().and_then(|h| h.state_db.as_deref()) {
        if let Ok(expanded) = crate::config::expand_tilde_str(db_str) {
            return fetch_active_jobs_via_sqlite(expanded).await;
        }
    }
    Ok(Vec::new())
}

fn load_partial_config(path: &Path) -> PartialConfig {
    let Ok(expanded) = expand_tilde(path) else {
        return PartialConfig::default();
    };
    let Ok(text) = fs::read_to_string(&expanded) else {
        return PartialConfig::default();
    };
    toml::from_str::<PartialConfig>(&text).unwrap_or_default()
}

/// Return the supported release target triple for the current host platform.
pub fn host_target_triple() -> Result<&'static str> {
    target_triple_for(std::env::consts::ARCH, std::env::consts::OS)
}

fn target_triple_for(arch: &str, os: &str) -> Result<&'static str> {
    match (arch, os) {
        ("aarch64", "macos") => Ok("aarch64-apple-darwin"),
        ("x86_64", "macos") => Ok("x86_64-apple-darwin"),
        ("aarch64", "linux") => Ok("aarch64-unknown-linux-gnu"),
        ("x86_64", "linux") => Ok("x86_64-unknown-linux-gnu"),
        _ => bail!(
            "unsupported host platform '{arch}/{os}' (pass --target or use --from-source / --from-binary)"
        ),
    }
}

/// Strictly validate a GitHub `owner/repo` slug.
///
/// Allows only `[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+`, rejecting `..`, schemes, whitespace,
/// query strings, fragments, and extra path segments.
pub fn validate_github_repo(repo: &str) -> Result<()> {
    let Some((owner, name)) = repo.split_once('/') else {
        bail!("invalid GitHub repo '{repo}' (expected 'owner/repo')");
    };
    if name.contains('/') {
        bail!("invalid GitHub repo '{repo}' (must contain exactly one '/')");
    }
    for (label, part) in [("owner", owner), ("repo", name)] {
        if part.is_empty() {
            bail!("invalid GitHub repo '{repo}' ({label} must not be empty)");
        }
        if part == "." || part == ".." || part.contains("..") {
            bail!("invalid GitHub repo '{repo}' ({label} must not contain '..' or '.')");
        }
        if !part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            bail!(
                "invalid GitHub repo '{repo}' ({label} may only contain [A-Za-z0-9_.-])"
            );
        }
    }
    Ok(())
}

/// Strictly validate a GitHub release tag to prevent URL path traversal or query injection.
pub fn validate_release_tag(tag: &str) -> Result<()> {
    if tag.is_empty() || tag == "." || tag == ".." || tag.contains("..") {
        bail!("invalid release tag '{tag}'");
    }
    if !tag
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'+'))
    {
        bail!("invalid release tag '{tag}' (allowed characters: [A-Za-z0-9_.-+])");
    }
    Ok(())
}

/// Compare two semantic version strings (stripping leading `v`/`V`, pre-release, and build metadata).
///
/// Returns `Ordering::Less` when `current < candidate` (i.e. `candidate` is newer).
pub fn compare_semver(current: &str, candidate: &str) -> Ordering {
    let a = ParsedSemver::parse(current);
    let b = ParsedSemver::parse(candidate);
    a.cmp(&b)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemver {
    core: [u64; 3],
    prerelease: Option<Vec<PreId>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreId {
    Num(u64),
    Alpha(String),
}

impl Ord for PreId {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (PreId::Num(a), PreId::Num(b)) => a.cmp(b),
            (PreId::Num(_), PreId::Alpha(_)) => Ordering::Less,
            (PreId::Alpha(_), PreId::Num(_)) => Ordering::Greater,
            (PreId::Alpha(a), PreId::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParsedSemver {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.core.cmp(&other.core) {
            Ordering::Equal => match (&self.prerelease, &other.prerelease) {
                (None, None) => Ordering::Equal,
                // Stable release > pre-release (SemVer 2.0.0 §11.3)
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => a.cmp(b),
            },
            ord => ord,
        }
    }
}

impl PartialOrd for ParsedSemver {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ParsedSemver {
    fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        let no_v = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);
        // Strip build metadata (+...)
        let without_build = no_v.split('+').next().unwrap_or(no_v);
        let (core_str, pre_str) = match without_build.split_once('-') {
            Some((c, p)) if !p.is_empty() => (c, Some(p)),
            _ => (without_build, None),
        };

        let mut core = [0u64; 3];
        for (idx, part) in core_str.split('.').take(3).enumerate() {
            core[idx] = part.parse::<u64>().unwrap_or(0);
        }

        let prerelease = pre_str.map(|p| {
            p.split('.')
                .map(|ident| match ident.parse::<u64>() {
                    Ok(n) => PreId::Num(n),
                    Err(_) => PreId::Alpha(ident.to_string()),
                })
                .collect()
        });

        Self { core, prerelease }
    }
}

/// Validate and normalize a 64-character SHA-256 hex digest.
pub fn validate_sha256_hex(raw: &str) -> Result<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA-256 digest (expected 64 hex characters)");
    }
    Ok(trimmed)
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed to read {} for SHA-256", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn verify_sha256_eq(expected_hex: &str, actual_hex: &str, label: &str) -> Result<()> {
    let expected = validate_sha256_hex(expected_hex)
        .map_err(|e| verification_err(e.to_string()))?;
    let actual = validate_sha256_hex(actual_hex)
        .map_err(|e| verification_err(e.to_string()))?;
    if !bool::from(expected.as_bytes().ct_eq(actual.as_bytes())) {
        return Err(verification_err(format!(
            "SHA-256 verification failed for '{label}': expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

/// Parse a `SHA256SUMS` / `SHA256SUMS.txt` manifest or bare `{asset}.sha256` file for `asset_name`.
///
/// Supported formats:
/// - GNU/coreutils: `<64-hex>  <filename>` or `<64-hex> *<filename>` or `<64-hex> <filename>`
/// - BSD: `SHA256 (<filename>) = <64-hex>`
/// - Bare single-line digest (only when the file has a single non-empty, non-comment line): `<64-hex>`
pub fn parse_sha256_manifest(manifest: &str, asset_name: &str) -> Result<String> {
    let active_lines: Vec<&str> = manifest
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();

    if active_lines.is_empty() {
        return Err(verification_err("checksum manifest is empty"));
    }

    for line in &active_lines {
        // BSD format: SHA256 (filename) = <hex>
        if let Some(rest) = line.strip_prefix("SHA256 (") {
            if let Some((fname, right)) = rest.split_once(") = ") {
                if filename_matches_asset(fname.trim(), asset_name) {
                    return validate_sha256_hex(right.trim())
                        .map_err(|e| verification_err(e.to_string()));
                }
            }
            continue;
        }

        // GNU format: <64-hex><whitespace>[*]<filename>
        let mut parts = line.splitn(2, char::is_whitespace);
        let first = parts.next().unwrap_or("");
        let rest = parts.next().map(str::trim).unwrap_or("");
        if !rest.is_empty() {
            let fname = rest.strip_prefix('*').unwrap_or(rest).trim();
            if filename_matches_asset(fname, asset_name) {
                return validate_sha256_hex(first)
                    .map_err(|e| {
                        verification_err(format!("malformed SHA-256 entry for '{asset_name}': {e}"))
                    });
            }
        }
    }

    // Bare 64-hex format (allowed ONLY when the manifest is a single digest line with no filename)
    if active_lines.len() == 1 && !active_lines[0].contains(char::is_whitespace) {
        return validate_sha256_hex(active_lines[0]).map_err(|e| {
            verification_err(format!("invalid bare SHA-256 digest for '{asset_name}': {e}"))
        });
    }

    Err(verification_err(format!(
        "no SHA-256 checksum entry found for asset '{asset_name}'"
    )))
}

fn filename_matches_asset(entry: &str, asset_name: &str) -> bool {
    let cleaned = entry.strip_prefix("./").unwrap_or(entry);
    if cleaned == asset_name {
        return true;
    }
    Path::new(cleaned)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|base| base == asset_name)
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Clone, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

fn select_release_asset<'a>(
    assets: &'a [GitHubAsset],
    tag: &str,
    target: &str,
) -> Option<&'a GitHubAsset> {
    let tag_no_v = tag
        .strip_prefix('v')
        .or_else(|| tag.strip_prefix('V'))
        .unwrap_or(tag);
    let candidates = [
        format!("tau-{tag}-{target}.tar.gz"),
        format!("tau-{tag_no_v}-{target}.tar.gz"),
        format!("tau-{target}.tar.gz"),
        format!("tau-{tag}-{target}"),
        format!("tau-{tag_no_v}-{target}"),
        format!("tau-{target}"),
    ];
    for wanted in &candidates {
        if let Some(asset) = assets.iter().find(|a| a.name == *wanted) {
            return Some(asset);
        }
    }
    None
}

fn select_checksum_asset<'a>(
    assets: &'a [GitHubAsset],
    asset_name: &str,
) -> Option<&'a GitHubAsset> {
    let exact = format!("{asset_name}.sha256");
    for wanted in [exact.as_str(), "SHA256SUMS", "SHA256SUMS.txt"] {
        if let Some(asset) = assets.iter().find(|a| a.name == wanted) {
            return Some(asset);
        }
    }
    None
}

fn url_host(url: &str) -> Option<String> {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
}

fn should_attach_github_token(url: &str, api_base: &str) -> bool {
    let Some(req_host) = url_host(url) else {
        return false;
    };
    let Some(base_host) = url_host(api_base) else {
        return false;
    };
    req_host == base_host || req_host == "api.github.com" || req_host == "github.com"
}

fn build_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(120))
        .user_agent(format!("tau/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to initialize HTTP client")
}

/// RAII temporary working directory cleaned up automatically on drop.
struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!(
            "tau-update-{}-{}",
            std::process::id(),
            Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create temporary directory {}", dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// RAII cleanup guard for temporary staged files.
struct StagingGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn copy_executable_synced(src: &Path, dst: &Path) -> Result<()> {
    let mut reader =
        File::open(src).with_context(|| format!("failed to open source binary {}", src.display()))?;
    let mut writer =
        File::create(dst).with_context(|| format!("failed to create {}", dst.display()))?;
    std::io::copy(&mut reader, &mut writer)
        .with_context(|| format!("failed to copy {} to {}", src.display(), dst.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        writer
            .set_permissions(fs::Permissions::from_mode(0o755))
            .with_context(|| format!("failed to chmod 0755 {}", dst.display()))?;
    }

    writer
        .sync_all()
        .with_context(|| format!("failed to fsync {}", dst.display()))?;
    Ok(())
}

/// Build `tau` from a local source directory (`--from-source <dir>`).
pub async fn build_from_source(source_dir: &Path) -> Result<PathBuf> {
    let expanded = expand_tilde(source_dir)?;
    let manifest = expanded.join("Cargo.toml");
    if !manifest.is_file() {
        bail!(
            "invalid --from-source directory {}: Cargo.toml not found",
            expanded.display()
        );
    }

    let mut cmd = TokioCommand::new("cargo");
    cmd.arg("build").arg("--release");
    if expanded.join("Cargo.lock").is_file() {
        cmd.arg("--locked");
    }
    cmd.arg("--manifest-path").arg(&manifest);

    let out = cmd
        .output()
        .await
        .with_context(|| format!("failed to invoke cargo build for {}", manifest.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "cargo build --release failed (status {}):\n{}",
            out.status,
            stderr.trim()
        );
    }

    let built = expanded.join("target/release/tau");
    if !built.is_file() {
        bail!(
            "cargo build succeeded but expected binary not found at {}",
            built.display()
        );
    }
    Ok(built)
}

async fn extract_tau_from_tar_gz(archive_path: &Path, extract_dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(extract_dir)
        .with_context(|| format!("failed to create {}", extract_dir.display()))?;

    let tar_bin = if Path::new("/usr/bin/tar").is_file() {
        "/usr/bin/tar"
    } else {
        "tar"
    };

    let out = TokioCommand::new(tar_bin)
        .arg("-xzf")
        .arg(archive_path)
        .arg("-C")
        .arg(extract_dir)
        .output()
        .await
        .with_context(|| format!("failed to invoke {tar_bin} to extract {}", archive_path.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(verification_err(format!(
            "tar extraction failed for {} (status {}): {}",
            archive_path.display(),
            out.status,
            stderr.trim()
        )));
    }

    let extract_canon = fs::canonicalize(extract_dir)
        .with_context(|| format!("failed to canonicalize {}", extract_dir.display()))?;

    let mut candidates = Vec::new();
    let direct = extract_dir.join("tau");
    if direct.exists() {
        candidates.push(direct);
    }
    if let Ok(entries) = fs::read_dir(extract_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let nested = p.join("tau");
                if nested.exists() {
                    candidates.push(nested);
                }
            }
        }
    }

    for candidate in candidates {
        let meta = fs::symlink_metadata(&candidate)?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        let canon = fs::canonicalize(&candidate)?;
        if canon.starts_with(&extract_canon) {
            return Ok(canon);
        }
    }

    Err(verification_err(format!(
        "archive {} extracted cleanly but contained no regular 'tau' binary",
        archive_path.display()
    )))
}

#[cfg(target_os = "macos")]
async fn codesign_staged_binary(staging: &Path, identity: &str) -> Result<()> {
    let sign_out = TokioCommand::new("codesign")
        .arg("--force")
        .arg("--sign")
        .arg(identity)
        .arg("--timestamp=none")
        .arg(staging)
        .output()
        .await
        .with_context(|| format!("failed to run codesign for {}", staging.display()))?;
    if !sign_out.status.success() {
        let stderr = String::from_utf8_lossy(&sign_out.stderr);
        bail!(
            "codesign --sign '{identity}' failed (status {}): {}",
            sign_out.status,
            stderr.trim()
        );
    }

    let verify_out = TokioCommand::new("codesign")
        .arg("--verify")
        .arg(staging)
        .output()
        .await
        .with_context(|| format!("failed to run codesign --verify for {}", staging.display()))?;
    if !verify_out.status.success() {
        let stderr = String::from_utf8_lossy(&verify_out.stderr);
        bail!(
            "codesign --verify failed (status {}): {}",
            verify_out.status,
            stderr.trim()
        );
    }
    Ok(())
}

pub(crate) fn is_txtbsy(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::ExecutableFileBusy
        || matches!(err.raw_os_error(), Some(26))
}

/// Spawn a `tokio::process::Command` while retrying transient Linux `ETXTBSY`
/// (`Text file busy`) races caused when another thread forks a child process before `execve`
/// closes inherited `O_CLOEXEC` writable file descriptors.
pub(crate) async fn spawn_retrying_txtbsy(
    cmd: &mut TokioCommand,
) -> std::io::Result<tokio::process::Child> {
    const MAX_ATTEMPTS: usize = 8;
    const INITIAL_BACKOFF: Duration = Duration::from_millis(10);
    spawn_retrying_txtbsy_with(MAX_ATTEMPTS, INITIAL_BACKOFF, || cmd.spawn()).await
}

async fn spawn_retrying_txtbsy_with<T, F>(
    max_attempts: usize,
    initial_backoff: Duration,
    mut op: F,
) -> std::io::Result<T>
where
    F: FnMut() -> std::io::Result<T>,
{
    let attempts = max_attempts.max(1);
    let mut backoff = initial_backoff;
    for attempt in 1..=attempts {
        match op() {
            Ok(val) => return Ok(val),
            Err(e) if is_txtbsy(&e) && attempt < attempts => {
                debug!(
                    attempt,
                    delay_ms = backoff.as_millis() as u64,
                    "retrying child process spawn after transient ETXTBSY"
                );
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_millis(200));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!("attempts >= 1 guarantees loop returns")
}

async fn retry_txtbsy<T, F, Fut>(
    path: &Path,
    max_attempts: usize,
    initial_backoff: Duration,
    mut op: F,
) -> std::io::Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = std::io::Result<T>>,
{
    let attempts = max_attempts.max(1);
    let mut backoff = initial_backoff;
    for attempt in 1..=attempts {
        match op().await {
            Ok(val) => return Ok(val),
            Err(e) if is_txtbsy(&e) && attempt < attempts => {
                debug!(
                    path = %path.display(),
                    attempt,
                    delay_ms = backoff.as_millis() as u64,
                    "retrying staged binary exec after transient ETXTBSY"
                );
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_millis(200));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!("attempts >= 1 guarantees loop returns")
}

/// Execute a freshly staged/swapped binary while retrying transient Linux `ETXTBSY`
/// (`Text file busy`) races caused when another thread forks a child process before `execve`
/// closes inherited `O_CLOEXEC` writable file descriptors.
async fn run_staged_command_output(
    program: &Path,
    args: &[&std::ffi::OsStr],
) -> std::io::Result<std::process::Output> {
    const MAX_ATTEMPTS: usize = 8;
    const INITIAL_BACKOFF: Duration = Duration::from_millis(10);
    retry_txtbsy(program, MAX_ATTEMPTS, INITIAL_BACKOFF, || {
        TokioCommand::new(program)
            .args(args)
            .kill_on_drop(true)
            .output()
    })
    .await
}

fn map_staged_exec_error(staging: &Path, subcmd: &str, err: std::io::Error) -> anyhow::Error {
    let msg = format!(
        "failed to execute staged binary {} {subcmd}: {err}",
        staging.display()
    );
    // Persistent ETXTBSY is a transient host/kernel race, never a bad release artifact —
    // keep it unpinned so auto-update does not permanently skip a valid release tag.
    if is_txtbsy(&err) {
        anyhow::anyhow!(msg)
    } else {
        verification_err(msg)
    }
}

async fn verify_staged_binary(
    staging: &Path,
    config_path: &Path,
    skip_config_check: bool,
) -> Result<String> {
    let ver_out = run_staged_command_output(staging, &[std::ffi::OsStr::new("--version")])
        .await
        .map_err(|e| map_staged_exec_error(staging, "--version", e))?;
    if !ver_out.status.success() {
        let stderr = String::from_utf8_lossy(&ver_out.stderr);
        return Err(verification_err(format!(
            "staged binary --version check failed (status {}): {}",
            ver_out.status,
            stderr.trim()
        )));
    }
    let version_line = String::from_utf8_lossy(&ver_out.stdout).trim().to_string();
    if !version_line.starts_with("tau ") {
        return Err(verification_err(format!(
            "staged binary --version returned unexpected output (expected 'tau ...', got '{version_line}')"
        )));
    }

    if !skip_config_check && config_path.is_file() {
        let cfg_out = run_staged_command_output(
            staging,
            &[
                std::ffi::OsStr::new("--config"),
                config_path.as_os_str(),
                std::ffi::OsStr::new("check-config"),
            ],
        )
        .await
        .map_err(|e| map_staged_exec_error(staging, "check-config", e))?;
        if !cfg_out.status.success() {
            let stderr = String::from_utf8_lossy(&cfg_out.stderr);
            let stdout = String::from_utf8_lossy(&cfg_out.stdout);
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().to_string()
            };
            return Err(verification_err(format!(
                "staged binary check-config failed against {} (status {}): {}",
                config_path.display(),
                cfg_out.status,
                detail
            )));
        }
    }

    Ok(version_line)
}

async fn poll_health_endpoint(
    client: &reqwest::Client,
    health_url: &str,
    timeout: Duration,
    poll_interval: Duration,
) -> Result<()> {
    let deadline = Instant::now() + timeout;

    loop {
        let last_err = match client
            .get(health_url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if status.is_success() {
                    if let Ok(json) = serde_json::from_str::<serde_json::Value>(&body) {
                        if json.get("ok").and_then(|v| v.as_bool()) == Some(true) {
                            return Ok(());
                        }
                    }
                    format!("HTTP {status} missing {{\"ok\": true}} (body: {body})")
                } else {
                    format!("HTTP {status}: {body}")
                }
            }
            Err(err) => err.to_string(),
        };

        if Instant::now() >= deadline {
            bail!(
                "health check at {health_url} did not return 200 OK with ok=true within {:?} (last error: {last_err})",
                timeout
            );
        }
        tokio::time::sleep(poll_interval).await;
    }
}

fn atomic_restore_backup(backup_path: &Path, install_path: &Path) -> Result<()> {
    let install_dir = install_path
        .parent()
        .context("install_path has no parent directory")?;
    let tmp_restore = install_dir.join(format!(".tau.rollback.{}.tmp", std::process::id()));
    let mut guard = StagingGuard::new(tmp_restore.clone());
    copy_executable_synced(backup_path, &tmp_restore)?;
    fs::rename(&tmp_restore, install_path).with_context(|| {
        format!(
            "failed to atomically restore {} over {}",
            backup_path.display(),
            install_path.display()
        )
    })?;
    guard.disarm();
    Ok(())
}

/// Real OS service manager for macOS LaunchAgent (`launchctl`) and Linux `systemd --user`.
pub struct OsServiceManager {
    service_name: String,
}

impl OsServiceManager {
    pub fn resolve(cli_override: Option<&str>, config_service_name: Option<&str>) -> Self {
        let service_name = resolve_service_name(cli_override, config_service_name);
        Self { service_name }
    }
}

fn resolve_service_name(cli_override: Option<&str>, config_service_name: Option<&str>) -> String {
    if let Some(s) = cli_override.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_string();
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(env_label) = std::env::var("TAU_LAUNCHD_LABEL") {
            let trimmed = env_label.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if let Some(s) = config_service_name.map(str::trim).filter(|s| !s.is_empty()) {
            return s.to_string();
        }
        let user = std::env::var("USER")
            .ok()
            .filter(|u| !u.trim().is_empty())
            .or_else(|| {
                StdCommand::new("id")
                    .arg("-un")
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|u| !u.is_empty())
            })
            .unwrap_or_else(|| "tau".to_string());
        format!("com.{user}.tau")
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(env_unit) = std::env::var("TAU_SYSTEMD_UNIT") {
            let trimmed = env_unit.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if let Some(s) = config_service_name.map(str::trim).filter(|s| !s.is_empty()) {
            return s.to_string();
        }
        "tau.service".to_string()
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        config_service_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("tau.service")
            .to_string()
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn current_uid_string() -> Result<String> {
    let out = StdCommand::new("id")
        .arg("-u")
        .output()
        .context("failed to run `id -u`")?;
    if !out.status.success() {
        bail!("`id -u` exited with {}", out.status);
    }
    let uid = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if uid.is_empty() {
        bail!("`id -u` returned empty output");
    }
    Ok(uid)
}

/// Derive missing `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` entries for Linux
/// `systemctl --user` / `systemd-run --user` invocations (e.g. under `sudo -H -u <user>` where
/// `XDG_RUNTIME_DIR` is stripped). Only emits entries that are unset/blank AND exist on disk.
pub fn resolve_linux_systemd_user_env_in(
    uid: &str,
    run_user_root: &Path,
    existing_xdg: Option<&str>,
    existing_dbus: Option<&str>,
) -> Vec<(&'static str, String)> {
    let uid = uid.trim();
    if uid.is_empty() || !uid.chars().all(|c| c.is_ascii_digit()) {
        return Vec::new();
    }
    let runtime_dir = run_user_root.join(uid);
    let mut extra = Vec::new();
    let xdg_unset = existing_xdg.map(str::trim).is_none_or(str::is_empty);
    if xdg_unset && runtime_dir.is_dir() {
        extra.push(("XDG_RUNTIME_DIR", runtime_dir.display().to_string()));
    }
    let dbus_unset = existing_dbus.map(str::trim).is_none_or(str::is_empty);
    let bus_path = runtime_dir.join("bus");
    if dbus_unset && bus_path.exists() {
        extra.push((
            "DBUS_SESSION_BUS_ADDRESS",
            format!("unix:path={}", bus_path.display()),
        ));
    }
    extra
}

#[cfg(target_os = "linux")]
fn linux_systemd_user_env() -> Vec<(&'static str, String)> {
    let Ok(uid) = current_uid_string() else {
        return Vec::new();
    };
    let existing_xdg = std::env::var("XDG_RUNTIME_DIR").ok();
    let existing_dbus = std::env::var("DBUS_SESSION_BUS_ADDRESS").ok();
    resolve_linux_systemd_user_env_in(
        &uid,
        Path::new("/run/user"),
        existing_xdg.as_deref(),
        existing_dbus.as_deref(),
    )
}

#[cfg(target_os = "linux")]
fn apply_linux_systemd_user_env(cmd: &mut TokioCommand) {
    for (k, v) in linux_systemd_user_env() {
        cmd.env(k, v);
    }
}

/// Validate that a health-check URL targets loopback only (`127.0.0.1`, `localhost`, or `::1`)
/// over `http://` or `https://` with no control characters.
pub fn validate_loopback_health_url(url: &str) -> Result<()> {
    if url.is_empty() || url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("invalid health URL (empty or contains whitespace/control characters)");
    }
    let parsed = reqwest::Url::parse(url).with_context(|| format!("invalid health URL '{url}'"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!("health URL must use http:// or https:// (got '{}')", parsed.scheme());
    }
    let host = parsed
        .host_str()
        .map(|h| h.trim_matches(|c| c == '[' || c == ']').to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        bail!("detached rollback health URL must target loopback (got host '{host}')");
    }
    Ok(())
}

/// Normalize a local `http.bind` address (e.g. `0.0.0.0:7780` -> `127.0.0.1:7780`) into a loopback
/// `/health` URL suitable for local probes.
fn local_health_url_for_bind(bind: &str, allowed_hosts: &[String]) -> Option<String> {
    let trimmed = bind.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate_host = if let Some(port) = trimmed.strip_prefix("0.0.0.0:") {
        format!("127.0.0.1:{port}")
    } else if let Some(port) = trimmed.strip_prefix("[::]:") {
        format!("[::1]:{port}")
    } else {
        trimmed.to_string()
    };

    // If allowed_hosts is explicitly configured and does not contain candidate_host, prefer any
    // loopback entry in allowed_hosts so `check_host_header` never rejects the local probe.
    let effective_host = if !allowed_hosts.is_empty()
        && !allowed_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(&candidate_host))
    {
        allowed_hosts
            .iter()
            .find(|h| {
                let lower = h.trim().to_ascii_lowercase();
                lower.starts_with("127.0.0.1:")
                    || lower.starts_with("localhost:")
                    || lower.starts_with("[::1]:")
            })
            .cloned()
            .unwrap_or(candidate_host)
    } else {
        candidate_host
    };

    let url = format!("http://{effective_host}/health");
    validate_loopback_health_url(&url).ok()?;
    Some(url)
}

/// Resolve the local loopback `/health` URL for a loaded `ResolvedConfig`, if HTTP is enabled.
pub fn resolve_local_health_url(cfg: &ResolvedConfig) -> Option<String> {
    let http = cfg.raw.http.as_ref().filter(|h| h.enabled)?;
    local_health_url_for_bind(&http.bind, &http.allowed_hosts)
}

#[cfg(target_os = "macos")]
fn spawn_detached_shell(script: &str, arg1: &str) -> Result<()> {
    spawn_detached_shell_args_with_env(script, &[arg1], &[])
}

#[cfg(target_os = "linux")]
fn spawn_detached_shell_with_env(
    script: &str,
    arg1: &str,
    extra_env: &[(&str, String)],
) -> Result<()> {
    spawn_detached_shell_args_with_env(script, &[arg1], extra_env)
}

#[cfg(target_os = "macos")]
fn spawn_detached_shell_args(script: &str, args: &[&str]) -> Result<()> {
    spawn_detached_shell_args_with_env(script, args, &[])
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn spawn_detached_shell_args_with_env(
    script: &str,
    args: &[&str],
    extra_env: &[(&str, String)],
) -> Result<()> {
    use std::os::unix::process::CommandExt;

    let mut cmd = StdCommand::new("/bin/sh");
    cmd.arg("-c").arg(script).arg("_");
    for a in args {
        cmd.arg(a);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // Put child in a new session/process group so it survives the caller exiting or restarting.
    // SAFETY: `setsid()` is async-signal-safe per POSIX.
    unsafe {
        cmd.pre_exec(|| {
            let _ = nix::unistd::setsid();
            Ok(())
        });
    }

    let _child = cmd
        .spawn()
        .context("failed to spawn detached restart helper")?;
    Ok(())
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const DETACHED_ROLLBACK_SCRIPT_MACOS: &str = r#"
target="$1"
health_url="$2"
backup="$3"
install="$4"
timeout="$5"
verdict="$6"
write_verdict() {
  [ -n "$verdict" ] || return 0
  vtmp="${verdict}.$$.tmp"
  if printf '%s\n' "$1" > "$vtmp"; then
    mv -f "$vtmp" "$verdict" || rm -f "$vtmp"
  else
    rm -f "$vtmp"
  fi
}
sleep 2
launchctl kickstart -k "$target" || true
command -v curl >/dev/null 2>&1 || exit 0
sleep 2
start_ts=$(date +%s 2>/dev/null || echo 0)
deadline=$((start_ts + timeout))
i=0
while :; do
  body=$(curl -fsS --max-time 3 "$health_url" 2>/dev/null || true)
  case "$body" in
    *'"ok":true'*|*'"ok": true'*) write_verdict ok; exit 0 ;;
  esac
  now_ts=$(date +%s 2>/dev/null || echo 0)
  if [ "$start_ts" -gt 0 ] && [ "$now_ts" -ge "$deadline" ]; then
    break
  fi
  if [ "$i" -ge "$timeout" ]; then
    break
  fi
  sleep 1
  i=$((i + 1))
done
if [ ! -L "$backup" ] && [ -f "$backup" ]; then
  tmp="${install}.rollback.$$.tmp"
  rm -f "$tmp"
  if cp "$backup" "$tmp" && chmod 0755 "$tmp" && mv -f "$tmp" "$install"; then
    write_verdict rolled_back
    launchctl kickstart -k "$target" || true
  else
    rm -f "$tmp"
  fi
fi
"#;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const DETACHED_ROLLBACK_SCRIPT_LINUX: &str = r#"
target="$1"
health_url="$2"
backup="$3"
install="$4"
timeout="$5"
verdict="$6"
write_verdict() {
  [ -n "$verdict" ] || return 0
  vtmp="${verdict}.$$.tmp"
  if printf '%s\n' "$1" > "$vtmp"; then
    mv -f "$vtmp" "$verdict" || rm -f "$vtmp"
  else
    rm -f "$vtmp"
  fi
}
sleep 2
systemctl --user restart "$target" || true
command -v curl >/dev/null 2>&1 || exit 0
sleep 2
start_ts=$(date +%s 2>/dev/null || echo 0)
deadline=$((start_ts + timeout))
i=0
while :; do
  body=$(curl -fsS --max-time 3 "$health_url" 2>/dev/null || true)
  case "$body" in
    *'"ok":true'*|*'"ok": true'*) write_verdict ok; exit 0 ;;
  esac
  now_ts=$(date +%s 2>/dev/null || echo 0)
  if [ "$start_ts" -gt 0 ] && [ "$now_ts" -ge "$deadline" ]; then
    break
  fi
  if [ "$i" -ge "$timeout" ]; then
    break
  fi
  sleep 1
  i=$((i + 1))
done
if [ ! -L "$backup" ] && [ -f "$backup" ]; then
  tmp="${install}.rollback.$$.tmp"
  rm -f "$tmp"
  if cp "$backup" "$tmp" && chmod 0755 "$tmp" && mv -f "$tmp" "$install"; then
    write_verdict rolled_back
    systemctl --user restart "$target" || true
  else
    rm -f "$tmp"
  fi
fi
"#;

/// Build the `systemd-run --user` argument vector that launches the Linux rollback watchdog in its
/// own transient unit outside `tau.service`'s cgroup so `systemctl --user restart tau.service`
/// (`KillMode=control-group`) cannot kill its own rollback guard.
pub fn build_linux_systemd_run_args(
    unit_name: &str,
    service_name: &str,
    plan: &DetachedRollbackPlan,
) -> Result<Vec<String>> {
    validate_loopback_health_url(&plan.health_url)?;
    if !plan.install_path.is_absolute() || !plan.backup_path.is_absolute() {
        bail!("detached rollback plan requires absolute install_path and backup_path");
    }
    let backup_str = plan
        .backup_path
        .to_str()
        .context("backup_path is not valid UTF-8")?;
    let install_str = plan
        .install_path
        .to_str()
        .context("install_path is not valid UTF-8")?;
    let verdict_str = match plan.verdict_path.as_deref() {
        Some(p) => {
            if !p.is_absolute() {
                bail!("detached rollback verdict_path must be absolute");
            }
            p.to_str().context("verdict_path is not valid UTF-8")?
        }
        None => "",
    };
    let timeout_str = plan.health_timeout_secs.clamp(5, 120).to_string();
    Ok(vec![
        "--user".to_string(),
        "--collect".to_string(),
        "--quiet".to_string(),
        format!("--unit={unit_name}"),
        "/bin/sh".to_string(),
        "-c".to_string(),
        DETACHED_ROLLBACK_SCRIPT_LINUX.to_string(),
        "_".to_string(),
        service_name.to_string(),
        plan.health_url.clone(),
        backup_str.to_string(),
        install_str.to_string(),
        timeout_str,
        verdict_str.to_string(),
    ])
}

#[async_trait]
impl ServiceManager for OsServiceManager {
    fn describe(&self) -> String {
        #[cfg(target_os = "macos")]
        {
            format!("launchd:{}", self.service_name)
        }
        #[cfg(target_os = "linux")]
        {
            format!("systemd-user:{}", self.service_name)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            self.service_name.clone()
        }
    }

    async fn is_active(&self) -> Result<bool> {
        #[cfg(target_os = "macos")]
        {
            let uid = current_uid_string()?;
            let target = format!("gui/{uid}/{}", self.service_name);
            let out = TokioCommand::new("launchctl")
                .arg("print")
                .arg(&target)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .with_context(|| format!("failed to invoke launchctl print {target}"))?;
            Ok(out.success())
        }

        #[cfg(target_os = "linux")]
        {
            let mut cmd = TokioCommand::new("systemctl");
            apply_linux_systemd_user_env(&mut cmd);
            let out = cmd
                .args(["--user", "is-active", "--quiet", &self.service_name])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .with_context(|| {
                    format!("failed to invoke systemctl --user is-active {}", self.service_name)
                })?;
            Ok(out.success())
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Ok(false)
        }
    }

    async fn restart(&self, detach: bool) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            let uid = current_uid_string()?;
            let target = format!("gui/{uid}/{}", self.service_name);
            if detach {
                spawn_detached_shell(r#"sleep 2; exec launchctl kickstart -k "$1""#, &target)?;
                return Ok(());
            }
            let out = TokioCommand::new("launchctl")
                .args(["kickstart", "-k", &target])
                .output()
                .await
                .with_context(|| format!("failed to run launchctl kickstart -k {target}"))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                bail!(
                    "launchctl kickstart -k {target} failed (status {}): {}",
                    out.status,
                    stderr.trim()
                );
            }
            Ok(())
        }

        #[cfg(target_os = "linux")]
        {
            if detach {
                let extra_env = linux_systemd_user_env();
                spawn_detached_shell_with_env(
                    r#"sleep 2; exec systemctl --user restart "$1""#,
                    &self.service_name,
                    &extra_env,
                )?;
                return Ok(());
            }
            let mut cmd = TokioCommand::new("systemctl");
            apply_linux_systemd_user_env(&mut cmd);
            let out = cmd
                .args(["--user", "restart", &self.service_name])
                .output()
                .await
                .with_context(|| {
                    format!("failed to run systemctl --user restart {}", self.service_name)
                })?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                bail!(
                    "systemctl --user restart {} failed (status {}): {}",
                    self.service_name,
                    out.status,
                    stderr.trim()
                );
            }
            Ok(())
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = detach;
            Ok(())
        }
    }

    async fn restart_detached_with_rollback(&self, plan: &DetachedRollbackPlan) -> Result<()> {
        validate_loopback_health_url(&plan.health_url)?;
        if !plan.install_path.is_absolute() || !plan.backup_path.is_absolute() {
            bail!("detached rollback plan requires absolute install_path and backup_path");
        }
        let backup_str = plan
            .backup_path
            .to_str()
            .context("backup_path is not valid UTF-8")?;
        let install_str = plan
            .install_path
            .to_str()
            .context("install_path is not valid UTF-8")?;
        let verdict_str = match plan.verdict_path.as_deref() {
            Some(p) => {
                if !p.is_absolute() {
                    bail!("detached rollback verdict_path must be absolute");
                }
                p.to_str().context("verdict_path is not valid UTF-8")?
            }
            None => "",
        };
        let timeout_str = plan.health_timeout_secs.clamp(5, 120).to_string();

        #[cfg(target_os = "macos")]
        {
            let uid = current_uid_string()?;
            let target = format!("gui/{uid}/{}", self.service_name);
            spawn_detached_shell_args(
                DETACHED_ROLLBACK_SCRIPT_MACOS,
                &[
                    &target,
                    &plan.health_url,
                    backup_str,
                    install_str,
                    &timeout_str,
                    verdict_str,
                ],
            )?;
            Ok(())
        }

        #[cfg(target_os = "linux")]
        {
            let _ = (backup_str, install_str, verdict_str, timeout_str);
            let unit_name = format!("tau-update-guard-{}", Uuid::new_v4().simple());
            let args = build_linux_systemd_run_args(&unit_name, &self.service_name, plan)?;
            let mut cmd = TokioCommand::new("systemd-run");
            apply_linux_systemd_user_env(&mut cmd);
            let run_res = tokio::time::timeout(
                Duration::from_secs(10),
                cmd.args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true)
                    .output(),
            )
            .await;

            match run_res {
                Ok(Ok(out)) if out.status.success() => Ok(()),
                other => {
                    let detail = match other {
                        Ok(Ok(out)) => format!(
                            "systemd-run exited with {}: {}",
                            out.status,
                            String::from_utf8_lossy(&out.stderr).trim()
                        ),
                        Ok(Err(err)) => format!("failed to spawn systemd-run: {err}"),
                        Err(_) => "systemd-run timed out after 10s".to_string(),
                    };
                    if plan.strict_watchdog {
                        bail!(
                            "cannot launch cgroup-isolated Linux rollback watchdog via systemd-run --user ({detail})"
                        );
                    }
                    warn!(
                        service = %self.service_name,
                        detail = %detail,
                        "systemd-run --user unavailable for detached rollback watchdog; falling back to plain detached restart"
                    );
                    self.restart(true).await
                }
            }
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = (backup_str, install_str, verdict_str, timeout_str);
            self.restart(true).await
        }
    }

    async fn main_pid(&self) -> Option<u32> {
        #[cfg(target_os = "macos")]
        {
            let out = TokioCommand::new("launchctl")
                .args(["list", &self.service_name])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .output()
                .await
                .ok()?;
            if !out.status.success() {
                return None;
            }
            parse_launchctl_list_pid(&String::from_utf8_lossy(&out.stdout))
        }

        #[cfg(target_os = "linux")]
        {
            let mut cmd = TokioCommand::new("systemctl");
            apply_linux_systemd_user_env(&mut cmd);
            let out = cmd
                .args(["--user", "show", "-p", "MainPID", "--value", &self.service_name])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .output()
                .await
                .ok()?;
            if !out.status.success() {
                return None;
            }
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|pid| *pid > 1)
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }
}

/// Parse a TOML `[table]` header line (excluding `[[array]]`) and return the profile name
/// iff the header is strictly `[profiles.<name>]`.
fn parse_profile_table_header(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('[') || trimmed.starts_with("[[") {
        return None;
    }
    let after_open = &trimmed[1..];
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut close_idx = None;
    for (idx, ch) in after_open.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                ']' => {
                    close_idx = Some(idx);
                    break;
                }
                '#' => return None,
                _ => {}
            }
        }
    }
    let close = close_idx?;
    let trailing = after_open[close + 1..].trim();
    if !trailing.is_empty() && !trailing.starts_with('#') {
        return None;
    }
    let header = after_open[..close].trim();
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut chars = header.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        if let Some(next) = chars.next() {
                            cur.push(next);
                        }
                    } else if c == '"' {
                        break;
                    } else {
                        cur.push(c);
                    }
                }
            }
            '\'' => {
                for c in chars.by_ref() {
                    if c == '\'' {
                        break;
                    }
                    cur.push(c);
                }
            }
            '.' => {
                parts.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    parts.push(cur.trim().to_string());
    if parts.len() == 2 && parts[0] == "profiles" && !parts[1].is_empty() {
        Some(parts[1].clone())
    } else {
        None
    }
}

/// If `line` is a simple key assignment `key = ...` for `solveit_backend` or `browser_backend`,
/// returns `(normalized_key, key_start_byte, key_end_byte)` within `line`.
fn extract_profile_backend_key_span(line: &str) -> Option<(&'static str, usize, usize)> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let start = line.len() - trimmed.len();
    let (key, consumed) = if let Some(rest) = trimmed.strip_prefix('"') {
        let end = rest.find('"')?;
        (&rest[..end], end + 2)
    } else if let Some(rest) = trimmed.strip_prefix('\'') {
        let end = rest.find('\'')?;
        (&rest[..end], end + 2)
    } else {
        let end = trimmed
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .unwrap_or(trimmed.len());
        (&trimmed[..end], end)
    };
    let after_key = trimmed[consumed..].trim_start();
    if !after_key.starts_with('=') {
        return None;
    }
    let norm = match key {
        "solveit_backend" => "solveit_backend",
        "browser_backend" => "browser_backend",
        _ => return None,
    };
    Some((norm, start, start + consumed))
}

/// Advance TOML multiline string delimiter state (`"""` or `'''`) across a single line,
/// ignoring triple quotes inside single-quoted literals, basic strings, or `#` comments.
fn advance_multiline_delim(line: &str, mut multiline: Option<&'static str>) -> Option<&'static str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match multiline {
            Some("\"\"\"") => {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i..].starts_with(b"\"\"\"") {
                    multiline = None;
                    i += 3;
                    continue;
                }
                i += 1;
            }
            Some("'''") => {
                if bytes[i..].starts_with(b"'''") {
                    multiline = None;
                    i += 3;
                    continue;
                }
                i += 1;
            }
            _ => match bytes[i] {
                b'#' => return None,
                b'"' => {
                    if bytes[i..].starts_with(b"\"\"\"") {
                        multiline = Some("\"\"\"");
                        i += 3;
                    } else {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                i += 2;
                                continue;
                            }
                            if bytes[i] == b'"' {
                                i += 1;
                                break;
                            }
                            i += 1;
                        }
                    }
                }
                b'\'' => {
                    if bytes[i..].starts_with(b"'''") {
                        multiline = Some("'''");
                        i += 3;
                    } else {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == b'\'' {
                                i += 1;
                                break;
                            }
                            i += 1;
                        }
                    }
                }
                _ => i += 1,
            },
        }
    }
    multiline
}

/// Returns `true` when `target` parses as a valid version strictly older than `current`.
fn is_downgrade_version(current: &str, target: &str) -> bool {
    let norm = target
        .trim()
        .strip_prefix("tau ")
        .map(str::trim)
        .unwrap_or_else(|| target.trim());
    let check = norm
        .strip_prefix('v')
        .or_else(|| norm.strip_prefix('V'))
        .unwrap_or(norm);
    if !check.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    compare_semver(current, norm) == Ordering::Greater
}

/// Pure, comment-preserving migration moving `[profiles.*].solveit_backend` to `browser_backend`
/// (or dropping `solveit_backend` when `browser_backend` is already set). Returns `Ok(None)` when
/// no changes are required.
pub fn migrate_legacy_profile_keys_in_toml(raw: &str) -> Result<Option<String>> {
    let lines: Vec<&str> = raw.split_inclusive('\n').collect();
    if lines.is_empty() {
        return Ok(None);
    }

    let mut current_profile: Option<String> = None;
    let mut profile_has_browser: std::collections::HashMap<String, bool> =
        std::collections::HashMap::new();
    let mut profile_legacy_lines: std::collections::BTreeMap<String, Vec<(usize, usize, usize)>> =
        std::collections::BTreeMap::new();
    let mut multiline_delim: Option<&'static str> = None;

    for (idx, line) in lines.iter().enumerate() {
        if multiline_delim.is_some() {
            multiline_delim = advance_multiline_delim(line, multiline_delim);
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') && !trimmed.starts_with('#') {
            current_profile = parse_profile_table_header(line);
        } else if let Some(ref prof) = current_profile {
            if let Some((key, start, end)) = extract_profile_backend_key_span(line) {
                if key == "browser_backend" {
                    profile_has_browser.insert(prof.clone(), true);
                } else {
                    profile_legacy_lines
                        .entry(prof.clone())
                        .or_default()
                        .push((idx, start, end));
                }
            }
        }

        // Ignore triple quotes inside single-quoted literals, basic strings, or `#` comments.
        multiline_delim = advance_multiline_delim(line, None);
    }

    if profile_legacy_lines.is_empty() {
        return Ok(None);
    }

    let mut replacements: std::collections::HashMap<usize, (usize, usize)> =
        std::collections::HashMap::new();
    let mut deletions: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for (prof, hits) in profile_legacy_lines {
        let has_browser = profile_has_browser.get(&prof).copied().unwrap_or(false);
        if has_browser {
            for (idx, _, _) in hits {
                deletions.insert(idx);
            }
        } else if let Some((first, rest)) = hits.split_first() {
            replacements.insert(first.0, (first.1, first.2));
            for (idx, _, _) in rest {
                deletions.insert(*idx);
            }
        }
    }

    let mut out = String::with_capacity(raw.len());
    for (idx, line) in lines.iter().enumerate() {
        if deletions.contains(&idx) {
            continue;
        }
        if let Some(&(start, end)) = replacements.get(&idx) {
            out.push_str(&line[..start]);
            out.push_str("browser_backend");
            out.push_str(&line[end..]);
        } else {
            out.push_str(line);
        }
    }

    // Fail-safe: ensure migrated output remains valid TOML before touching disk.
    toml::from_str::<toml::Value>(&out)
        .context("migrated config.toml failed TOML syntax verification")?;
    Ok(Some(out))
}

/// Idempotently migrate legacy profile keys in `config_path` (resolving symlinks first,
/// backing up alongside the target, and writing atomically while preserving file permissions,
/// defaulting to `0600` on Unix).
pub fn migrate_legacy_profile_keys(config_path: &Path) -> Result<bool> {
    if !config_path.is_file() {
        return Ok(false);
    }
    let target_path = fs::canonicalize(config_path)
        .with_context(|| format!("failed to resolve symlink for {}", config_path.display()))?;
    let raw = fs::read_to_string(&target_path)
        .with_context(|| format!("failed to read {}", target_path.display()))?;
    let Some(updated) = migrate_legacy_profile_keys_in_toml(&raw)? else {
        return Ok(false);
    };

    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(&target_path)
            .map(|m| m.permissions().mode() & 0o777)
            .unwrap_or(0o600)
    };

    let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
    let fname = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let ts = Utc::now().timestamp();
    let backup_path = parent.join(format!("{fname}.bak.{ts}"));
    {
        let mut bf = File::create(&backup_path)
            .with_context(|| format!("failed to create backup {}", backup_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&backup_path, fs::Permissions::from_mode(mode));
        }
        bf.write_all(raw.as_bytes())
            .with_context(|| format!("failed to write backup {}", backup_path.display()))?;
        bf.sync_all()
            .with_context(|| format!("failed to sync backup {}", backup_path.display()))?;
    }

    let tmp_path = parent.join(format!(".{fname}.migrate.{}.tmp", Uuid::new_v4().simple()));
    let write_res = (|| -> Result<()> {
        let mut tf = File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(mode));
        }
        tf.write_all(updated.as_bytes())
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        tf.sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
        drop(tf);
        fs::rename(&tmp_path, &target_path).with_context(|| {
            format!(
                "failed to rename {} -> {}",
                tmp_path.display(),
                target_path.display()
            )
        })?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(true)
}

/// Options for `tau update --rollback` / programmatic binary rollback from `.tau.prev`.
#[derive(Debug, Clone)]
pub struct RollbackOptions {
    pub config_path: PathBuf,
    pub install_path: Option<PathBuf>,
    pub no_restart: bool,
    pub detach_restart: bool,
    pub no_auto_detach: bool,
    pub service: Option<String>,
}

/// Result of restoring `.tau.prev` onto the installed `tau` binary path.
#[derive(Debug, Clone)]
pub struct RollbackOutcome {
    pub current_version: String,
    pub restored_version: String,
    pub install_path: PathBuf,
    pub backup_path: PathBuf,
    pub restored_sha256: Option<String>,
    pub service_action: Option<String>,
}

/// Result of validating and atomically restoring `.tau.prev` onto `install_path` (before restart).
#[derive(Debug, Clone)]
pub struct RestoredPrevBinary {
    pub install_path: PathBuf,
    pub backup_path: PathBuf,
    pub restored_version: String,
    pub restored_sha256: Option<String>,
}

/// Probe a candidate `tau` binary's `--version` output (fail-closed: must be a regular non-symlink
/// file whose `--version` exits 0 and starts with `tau `).
pub async fn probe_binary_version(path: &Path) -> Result<String> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("previous binary backup not found at {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!(
            "refusing to restore symlinked backup at {}",
            path.display()
        );
    }
    if !meta.is_file() {
        bail!("backup path is not a regular file: {}", path.display());
    }
    let out = run_staged_command_output(path, &[std::ffi::OsStr::new("--version")])
        .await
        .map_err(|e| map_staged_exec_error(path, "--version", e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "backup binary {} --version failed (status {}): {}",
            path.display(),
            out.status,
            stderr.trim()
        );
    }
    let version_line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !version_line.starts_with("tau ") {
        bail!(
            "backup binary {} --version returned unexpected output (expected 'tau ...', got '{version_line}')",
            path.display()
        );
    }
    Ok(version_line)
}

/// Validate `.tau.prev` alongside `install_path` (reject symlinks, verify `--version`), acquire
/// the cross-process install-dir lock, and atomically restore `.tau.prev` onto `install_path`.
///
/// Acquires the lock FIRST, copies `.tau.prev` into a staging temp file, probes `--version` on
/// that staged copy (eliminating TOCTOU races), and atomically renames it onto `install_path`.
/// Performs ZERO SQLite queries and ZERO network requests so emergency rollback works even when
/// `tau.sqlite` or `background_jobs` is degraded.
pub async fn restore_from_prev_binary(install_path: &Path) -> Result<RestoredPrevBinary> {
    let install_dir = install_path
        .parent()
        .context("install_path has no parent directory")?;
    let backup_path = install_dir.join(".tau.prev");

    let _lock = match ProcessUpdateLock::try_acquire(install_dir)? {
        Some(lock) => lock,
        None => {
            bail!(
                "another tau update or rollback is already in progress (lock held on {})",
                install_dir.join(UPDATE_LOCK_FILENAME).display()
            );
        }
    };

    // Validate symlink_metadata under lock before copying.
    let meta = fs::symlink_metadata(&backup_path)
        .with_context(|| format!("previous binary backup not found at {}", backup_path.display()))?;
    if meta.file_type().is_symlink() {
        bail!(
            "refusing to restore symlinked backup at {}",
            backup_path.display()
        );
    }
    if !meta.is_file() {
        bail!(
            "backup path is not a regular file: {}",
            backup_path.display()
        );
    }

    // Copy to a same-directory temp file, verify `--version` on the exact staged bytes, then
    // atomically rename into place so `.tau.prev` cannot change between probe and swap.
    let tmp_restore = install_dir.join(format!(".tau.rollback.{}.tmp", std::process::id()));
    let mut guard = StagingGuard::new(tmp_restore.clone());
    copy_executable_synced(&backup_path, &tmp_restore)?;

    let restored_version = probe_binary_version(&tmp_restore).await?;
    let restored_sha256 = sha256_file(&tmp_restore).ok();

    fs::rename(&tmp_restore, install_path).with_context(|| {
        format!(
            "failed to atomically restore {} over {}",
            backup_path.display(),
            install_path.display()
        )
    })?;
    guard.disarm();

    Ok(RestoredPrevBinary {
        install_path: install_path.to_path_buf(),
        backup_path,
        restored_version,
        restored_sha256,
    })
}

/// Execute `tau update --rollback` using the real OS service manager (auto-detaching restart
/// when invoked from inside the running tau service). Performs zero SQLite queries.
pub async fn run_rollback(opts: &RollbackOptions) -> Result<RollbackOutcome> {
    let partial = load_partial_config(&opts.config_path);
    let svc_name = partial
        .hub
        .as_ref()
        .and_then(|h| h.service_name.as_deref());
    let service = OsServiceManager::resolve(opts.service.as_deref(), svc_name);

    let mut effective = opts.clone();
    if !effective.no_restart
        && !effective.detach_restart
        && !effective.no_auto_detach
        && running_inside_service(&service).await
    {
        info!(
            service = %service.describe(),
            "auto-detaching rollback restart: invoked from inside service"
        );
        eprintln!(
            "note: detected invocation from inside {}; using detached restart (pass --no-auto-detach to force a synchronous restart)",
            service.describe()
        );
        effective.detach_restart = true;
    }

    run_rollback_with_service(&effective, env!("CARGO_PKG_VERSION"), &service).await
}

/// Core rollback runner with injectable `ServiceManager` for hermetic testing.
/// Performs zero SQLite / `background_jobs` queries.
pub async fn run_rollback_with_service(
    opts: &RollbackOptions,
    current_version: &str,
    service: &dyn ServiceManager,
) -> Result<RollbackOutcome> {
    let install_path = match opts.install_path {
        Some(ref p) => expand_tilde(p)?,
        None => std::env::current_exe().context("failed to resolve current executable path")?,
    };
    let restored = restore_from_prev_binary(&install_path).await?;

    let service_action = if opts.no_restart {
        Some("skipped (--no-restart)".to_string())
    } else {
        let active = service.is_active().await.with_context(|| {
            format!(
                "restored {} at {} from {}, but querying service {} failed",
                restored.restored_version,
                restored.install_path.display(),
                restored.backup_path.display(),
                service.describe()
            )
        })?;
        if active {
            if opts.detach_restart {
                service.restart(true).await.with_context(|| {
                    format!(
                        "restored {} at {} from {}, but scheduling detached restart for {} failed",
                        restored.restored_version,
                        restored.install_path.display(),
                        restored.backup_path.display(),
                        service.describe()
                    )
                })?;
                Some(format!(
                    "scheduled detached restart for {} (2s delay)",
                    service.describe()
                ))
            } else {
                service.restart(false).await.with_context(|| {
                    format!(
                        "restored {} at {} from {}, but restarting {} failed",
                        restored.restored_version,
                        restored.install_path.display(),
                        restored.backup_path.display(),
                        service.describe()
                    )
                })?;
                Some(format!("restarted {}", service.describe()))
            }
        } else {
            Some(format!(
                "service {} not active; skipped restart",
                service.describe()
            ))
        }
    };

    Ok(RollbackOutcome {
        current_version: current_version.to_string(),
        restored_version: restored.restored_version,
        install_path: restored.install_path,
        backup_path: restored.backup_path,
        restored_sha256: restored.restored_sha256,
        service_action,
    })
}

/// Run `tau update` using the real OS service manager and production GitHub API base URL.
pub async fn run_update(opts: &UpdateOptions) -> Result<UpdateOutcome> {
    let partial = load_partial_config(&opts.config_path);
    let svc_name = partial
        .hub
        .as_ref()
        .and_then(|h| h.service_name.as_deref());
    let service = OsServiceManager::resolve(opts.service.as_deref(), svc_name);

    // A synchronous restart would kill an agent that runs `tau update` from inside the service
    // (e.g. an ACP backend spawned by the daemon) mid-turn, so auto-switch to a detached restart.
    if auto_detach_applicable(opts) && running_inside_service(&service).await {
        let note = format!(
            "note: detected invocation from inside {}; using detached restart (pass --no-auto-detach to force a synchronous restart)",
            service.describe()
        );
        info!(service = %service.describe(), "auto-detaching restart: invoked from inside service");
        eprintln!("{note}");
        let mut effective = opts.clone();
        effective.detach_restart = true;
        return run_update_with_runtime(&effective, &UpdateRuntime::default(), &service).await;
    }

    run_update_with_runtime(opts, &UpdateRuntime::default(), &service).await
}

/// Core update runner with injectable `UpdateRuntime` and `ServiceManager` for hermetic testing.
pub async fn run_update_with_runtime(
    opts: &UpdateOptions,
    runtime: &UpdateRuntime,
    service: &dyn ServiceManager,
) -> Result<UpdateOutcome> {
    run_update_with_runtime_inner(opts, runtime, service, false).await
}

async fn run_update_with_runtime_inner(
    opts: &UpdateOptions,
    runtime: &UpdateRuntime,
    service: &dyn ServiceManager,
    caller_holds_process_lock: bool,
) -> Result<UpdateOutcome> {
    // Reject conflicting source flags
    if opts.from_source.is_some() && opts.from_binary.is_some() {
        bail!("cannot specify both --from-source and --from-binary");
    }
    if (opts.from_source.is_some() || opts.from_binary.is_some())
        && (opts.repo.is_some() || opts.version.is_some())
    {
        bail!("--repo and --version cannot be combined with --from-source or --from-binary");
    }
    if opts.sha256.is_some() && opts.from_binary.is_none() {
        bail!("--sha256 is only valid with --from-binary");
    }

    let partial = load_partial_config(&opts.config_path);
    let expanded_config_path = expand_tilde(&opts.config_path)?;
    let client = build_http_client()?;

    // Keep any temporary download/extraction directory alive until after staging finishes.
    let _temp_dir: Option<TempWorkDir>;
    let candidate_path: PathBuf;
    let source_desc: String;
    let target_version: Option<String>;
    let asset_name: Option<String>;
    let verified_sha256: Option<String>;

    if let Some(ref src_dir) = opts.from_source {
        if opts.check {
            bail!("--check is only supported for GitHub Releases or --from-binary");
        }
        _temp_dir = None;
        candidate_path = build_from_source(src_dir).await?;
        let digest = sha256_file(&candidate_path)?;
        source_desc = format!("source:{}", expand_tilde(src_dir)?.display());
        target_version = None;
        asset_name = None;
        verified_sha256 = Some(digest);
    } else if let Some(ref bin_path) = opts.from_binary {
        _temp_dir = None;
        let expanded = expand_tilde(bin_path)?;
        if !expanded.is_file() {
            bail!("--from-binary path does not exist or is not a file: {}", expanded.display());
        }
        let actual_digest = sha256_file(&expanded)?;
        if let Some(ref expected) = opts.sha256 {
            verify_sha256_eq(expected, &actual_digest, &expanded.display().to_string())?;
        }
        if opts.check {
            let ver_line = verify_staged_binary(&expanded, &expanded_config_path, true).await?;
            return Ok(UpdateOutcome {
                status: UpdateStatus::CheckUpdateAvailable,
                current_version: runtime.current_version.clone(),
                target_version: Some(ver_line),
                source_desc: format!("binary:{}", expanded.display()),
                asset_name: None,
                install_path: None,
                backup_path: None,
                sha256: Some(actual_digest),
                installed_sha256: None,
                service_action: None,
                builtin_skills_synced: None,
                builtin_skills_warning: None,
            });
        }
        candidate_path = expanded.clone();
        source_desc = format!("binary:{}", expanded.display());
        target_version = None;
        asset_name = None;
        verified_sha256 = Some(actual_digest);
    } else {
        // GitHub Releases flow
        let repo = opts
            .repo
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                std::env::var("TAU_UPDATE_REPO")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                partial
                    .hub
                    .as_ref()
                    .and_then(|h| h.update_repo.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            })
            .context(
                "no update source configured: pass --repo owner/repo (or set hub.update_repo / TAU_UPDATE_REPO), --from-source <dir>, or --from-binary <path>",
            )?;
        validate_github_repo(&repo)?;

        let target = match opts.target.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(t) => t.to_string(),
            None => host_target_triple()?.to_string(),
        };

        let api_base = runtime.github_api_base.trim_end_matches('/');
        let release_url = match opts.version.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(tag) => {
                validate_release_tag(tag)?;
                format!("{api_base}/repos/{repo}/releases/tags/{tag}")
            }
            None => format!("{api_base}/repos/{repo}/releases/latest"),
        };

        let github_token = std::env::var("GITHUB_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut req = client
            .get(&release_url)
            .header("Accept", "application/vnd.github+json");
        if let Some(ref tok) = github_token {
            if should_attach_github_token(&release_url, api_base) {
                req = req.header("Authorization", format!("Bearer {tok}"));
            }
        }

        let resp = req
            .send()
            .await
            .with_context(|| format!("failed to fetch GitHub release metadata from {release_url}"))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "GitHub Releases API returned {status} for {release_url}: {}",
                body.chars().take(300).collect::<String>()
            );
        }
        let release: GitHubRelease = resp
            .json()
            .await
            .with_context(|| format!("failed to parse GitHub release JSON from {release_url}"))?;

        let selected_asset = select_release_asset(&release.assets, &release.tag_name, &target)
            .with_context(|| {
                format!(
                    "release '{}' in '{repo}' has no matching asset for target '{target}'",
                    release.tag_name
                )
            })?
            .clone();

        let cmp = compare_semver(&runtime.current_version, &release.tag_name);
        let is_newer = cmp == Ordering::Less;

        if opts.check {
            return Ok(UpdateOutcome {
                status: if is_newer {
                    UpdateStatus::CheckUpdateAvailable
                } else {
                    UpdateStatus::CheckUpToDate
                },
                current_version: runtime.current_version.clone(),
                target_version: Some(release.tag_name),
                source_desc: format!("github:{repo}"),
                asset_name: Some(selected_asset.name),
                install_path: None,
                backup_path: None,
                sha256: None,
                installed_sha256: None,
                service_action: None,
                builtin_skills_synced: None,
                builtin_skills_warning: None,
            });
        }

        // Skip download/swap if already up-to-date (unless --force or explicit --version was requested)
        if !opts.force && opts.version.is_none() && !is_newer {
            return Ok(UpdateOutcome {
                status: UpdateStatus::UpToDate,
                current_version: runtime.current_version.clone(),
                target_version: Some(release.tag_name),
                source_desc: format!("github:{repo}"),
                asset_name: Some(selected_asset.name),
                install_path: None,
                backup_path: None,
                sha256: None,
                installed_sha256: None,
                service_action: None,
                builtin_skills_synced: None,
                builtin_skills_warning: None,
            });
        }

        // Fail-closed SHA-256 verification: checksum asset is REQUIRED.
        let checksum_asset = select_checksum_asset(&release.assets, &selected_asset.name)
            .ok_or_else(|| {
                verification_err(format!(
                    "refusing to install: release '{}' has no checksum asset (expected '{}.sha256', 'SHA256SUMS', or 'SHA256SUMS.txt')",
                    release.tag_name, selected_asset.name
                ))
            })?
            .clone();

        let checksum_text = download_text(
            &client,
            &checksum_asset.browser_download_url,
            api_base,
            github_token.as_deref(),
        )
        .await
        .with_context(|| {
            format!(
                "failed to download checksum asset '{}'",
                checksum_asset.name
            )
        })?;
        let expected_sha256 = parse_sha256_manifest(&checksum_text, &selected_asset.name)?;

        let tmp = TempWorkDir::create()?;
        let downloaded_path = tmp.path().join(&selected_asset.name);
        let actual_sha256 = download_file_and_hash(
            &client,
            &selected_asset.browser_download_url,
            api_base,
            github_token.as_deref(),
            &downloaded_path,
        )
        .await
        .with_context(|| format!("failed to download release asset '{}'", selected_asset.name))?;

        verify_sha256_eq(&expected_sha256, &actual_sha256, &selected_asset.name)?;

        let extracted_binary = if selected_asset.name.ends_with(".tar.gz") {
            extract_tau_from_tar_gz(&downloaded_path, &tmp.path().join("extract")).await?
        } else {
            downloaded_path
        };

        _temp_dir = Some(tmp);
        candidate_path = extracted_binary;
        source_desc = format!("github:{repo}@{}", release.tag_name);
        target_version = Some(release.tag_name);
        asset_name = Some(selected_asset.name);
        verified_sha256 = Some(actual_sha256);
    }

    // Resolve destination install_path
    let install_path = match opts.install_path {
        Some(ref p) => expand_tilde(p)?,
        None => std::env::current_exe().context("failed to resolve current executable path")?,
    };
    let install_dir = install_path
        .parent()
        .context("install_path has no parent directory")?;
    fs::create_dir_all(install_dir)
        .with_context(|| format!("failed to create install directory {}", install_dir.display()))?;

    // Acquire cross-process exclusive lock (`flock`) across staging, `.tau.prev` backup,
    // atomic swap, and service restart so concurrent CLI/daemon updates cannot clobber `.tau.prev`.
    let _process_lock = if caller_holds_process_lock {
        None
    } else {
        match ProcessUpdateLock::try_acquire(install_dir)? {
            Some(lock) => Some(lock),
            None => {
                bail!(
                    "another tau update is already in progress (lock held on {})",
                    install_dir.join(UPDATE_LOCK_FILENAME).display()
                );
            }
        }
    };

    // Stage into <install_dir>/.tau.update.<pid>.tmp (same filesystem for atomic rename(2))
    let staging_path = install_dir.join(format!(".tau.update.{}.tmp", std::process::id()));
    let mut staging_guard = StagingGuard::new(staging_path.clone());
    copy_executable_synced(&candidate_path, &staging_path)?;

    // Optional macOS codesigning (preserves TCC / Local Network grants across updates)
    #[cfg(target_os = "macos")]
    {
        let codesign_id = opts
            .codesign_identity
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                partial
                    .hub
                    .as_ref()
                    .and_then(|h| h.codesign_identity.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
        if let Some(id) = codesign_id {
            codesign_staged_binary(&staging_path, id).await?;
        }
    }

    // Pre-swap verification: `--version` + `check-config` (never touches live binary until verified!)
    let staged_version =
        verify_staged_binary(&staging_path, &expanded_config_path, opts.skip_config_check).await?;
    let effective_target_version = target_version.or(Some(staged_version));
    let is_downgrade = effective_target_version
        .as_deref()
        .is_some_and(|v| is_downgrade_version(&runtime.current_version, v));

    // Migrate legacy profile keys only after the staged binary passes verification, and never
    // on downgrades (where the older binary would ignore the renamed key).
    if !opts.check && !is_downgrade && expanded_config_path.is_file() {
        match migrate_legacy_profile_keys(&expanded_config_path) {
            Ok(true) => info!(
                path = %expanded_config_path.display(),
                "migrated legacy profile keys in config.toml"
            ),
            Ok(false) => {}
            Err(err) => warn!(
                path = %expanded_config_path.display(),
                error = %err,
                "failed to migrate legacy profile keys in config.toml"
            ),
        }
    }
    // Compute SHA-256 of the actual staged binary (extracted from tarball & post-codesign) so
    // RestartMarker verification compares binary-to-binary instead of tarball-to-binary.
    let installed_sha256 = sha256_file(&staging_path)
        .ok()
        .or_else(|| verified_sha256.clone());

    // Back up existing binary to <install_dir>/.tau.prev
    let backup_path = install_dir.join(".tau.prev");
    let had_previous = install_path.exists();
    if had_previous {
        let tmp_backup = install_dir.join(format!(".tau.prev.{}.tmp", std::process::id()));
        let mut backup_guard = StagingGuard::new(tmp_backup.clone());
        copy_executable_synced(&install_path, &tmp_backup)?;
        fs::rename(&tmp_backup, &backup_path).with_context(|| {
            format!(
                "failed to create backup {} from {}",
                backup_path.display(),
                install_path.display()
            )
        })?;
        backup_guard.disarm();
    }

    // Atomic swap: rename(2) staging binary onto live install_path
    fs::rename(&staging_path, &install_path).with_context(|| {
        format!(
            "failed to atomically rename {} onto {}",
            staging_path.display(),
            install_path.display()
        )
    })?;
    staging_guard.disarm();

    // Service restart + optional `/health` verification + automatic rollback
    let service_action = if !opts.no_restart {
        let active = service.is_active().await?;
        if active {
            // Wait for active background jobs to drain before restarting (unless `--no-wait-jobs`).
            let drain_note = if !opts.no_wait_jobs {
                let wait_secs = opts
                    .wait_jobs_timeout_secs
                    .or_else(|| partial.hub.as_ref().and_then(|h| h.update_job_wait_secs))
                    .unwrap_or(DEFAULT_JOB_WAIT_TIMEOUT.as_secs());
                let self_job_id = match &runtime.self_job_id_override {
                    Some(overridden) => overridden.clone(),
                    None => std::env::var(crate::jobs::JOB_ID_ENV)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                };
                match wait_for_active_jobs_to_drain(
                    Duration::from_secs(wait_secs),
                    runtime.job_wait_poll_interval,
                    self_job_id.as_deref(),
                    || fetch_active_jobs_for_cli(&client, &partial, runtime),
                    |msg| async move {
                        info!("{msg}");
                        eprintln!("{msg}");
                    },
                )
                .await
                {
                    DrainWaitOutcome::NoActiveJobs => None,
                    DrainWaitOutcome::Drained { waited_secs, .. } => {
                        Some(format!("drained active jobs in {waited_secs}s"))
                    }
                    DrainWaitOutcome::TimedOut {
                        waited_secs,
                        remaining,
                    } => Some(format!(
                        "timed out after {waited_secs}s with {} job(s) still active",
                        remaining.len()
                    )),
                }
            } else {
                None
            };

            let append_drain = |base: String| match &drain_note {
                Some(note) => format!("{base}; {note}"),
                None => base,
            };

            if opts.detach_restart {
                let detached_health_url = runtime.health_url_override.clone().or_else(|| {
                    partial
                        .http
                        .as_ref()
                        .filter(|h| h.enabled)
                        .and_then(|h| local_health_url_for_bind(&h.bind, &[]))
                });
                if had_previous && backup_path.exists() {
                    if let Some(health_url) = detached_health_url
                        .filter(|u| validate_loopback_health_url(u).is_ok())
                    {
                        let plan = DetachedRollbackPlan {
                            install_path: install_path.clone(),
                            backup_path: backup_path.clone(),
                            health_url,
                            health_timeout_secs: runtime.health_timeout.as_secs().clamp(5, 120),
                            verdict_path: None,
                            strict_watchdog: false,
                        };
                        service.restart_detached_with_rollback(&plan).await?;
                        Some(append_drain(format!(
                            "scheduled detached restart with /health rollback guard for {} (2s delay)",
                            service.describe()
                        )))
                    } else {
                        service.restart(true).await?;
                        Some(append_drain(format!(
                            "scheduled detached restart for {} (2s delay)",
                            service.describe()
                        )))
                    }
                } else {
                    service.restart(true).await?;
                    Some(append_drain(format!(
                        "scheduled detached restart for {} (2s delay)",
                        service.describe()
                    )))
                }
            } else {
                let health_url = runtime.health_url_override.clone().or_else(|| {
                    partial
                        .http
                        .as_ref()
                        .filter(|h| h.enabled)
                        .map(|h| format!("http://{}/health", h.bind))
                });

                let restart_and_health: Result<()> = async {
                    service.restart(false).await?;
                    if let Some(ref url) = health_url {
                        poll_health_endpoint(
                            &client,
                            url,
                            runtime.health_timeout,
                            runtime.health_poll_interval,
                        )
                        .await?;
                    }
                    Ok(())
                }
                .await;

                if let Err(err) = restart_and_health {
                    warn!(error = %err, "post-update restart/health check failed; initiating rollback");
                    if had_previous && backup_path.exists() {
                        atomic_restore_backup(&backup_path, &install_path).with_context(|| {
                            format!(
                                "update failed ({err}) AND rollback failed while restoring {}",
                                backup_path.display()
                            )
                        })?;
                        if let Err(rb_restart_err) = service.restart(false).await {
                            bail!(
                                "update failed ({err}); restored previous binary from {} but rollback restart also failed ({rb_restart_err})",
                                backup_path.display()
                            );
                        }
                        bail!(
                            "update failed ({err}); rolled back {} from {} and restarted {}",
                            install_path.display(),
                            backup_path.display(),
                            service.describe()
                        );
                    } else {
                        bail!(
                            "update failed ({err}); no previous binary backup available for rollback"
                        );
                    }
                }

                info!(service = %service.describe(), "service restarted and verified healthy");
                Some(append_drain(match health_url {
                    Some(url) => {
                        format!("restarted {} (verified healthy at {url})", service.describe())
                    }
                    None => format!("restarted {}", service.describe()),
                }))
            }
        } else {
            Some(format!(
                "service {} not active; skipped restart",
                service.describe()
            ))
        }
    } else {
        Some("skipped (--no-restart)".to_string())
    };

    // Best-effort post-update built-in skills sync & prerequisite check (NEVER fail `update`!).
    let mut builtin_skills_synced: Option<String> = None;
    if expanded_config_path.is_file() {
        let should_sync_now = opts.no_restart
            || service_action
                .as_deref()
                .map(|s| s.contains("not active"))
                .unwrap_or(false);
        if should_sync_now {
            let sync_via_new_bin = tokio::time::timeout(
                Duration::from_secs(10),
                run_staged_command_output(
                    &install_path,
                    &[
                        std::ffi::OsStr::new("--config"),
                        expanded_config_path.as_os_str(),
                        std::ffi::OsStr::new("sync-docs"),
                    ],
                ),
            )
            .await;
            let synced_ok = matches!(sync_via_new_bin, Ok(Ok(ref o)) if o.status.success());
            if synced_ok {
                builtin_skills_synced =
                    Some("synced workspace docs & built-in skills via updated binary".to_string());
            } else if let Ok(cfg) = crate::config::ResolvedConfig::load(&expanded_config_path) {
                let rep = crate::builtin_skills::sync_all_builtin_skills(&cfg, None, false);
                if rep.created_count() > 0 || rep.updated_count() > 0 {
                    builtin_skills_synced = Some(format!(
                        "{} created, {} updated, {} preserved",
                        rep.created_count(),
                        rep.updated_count(),
                        rep.modified_preserved_count()
                    ));
                }
            }
        }
    }
    let builtin_skills_warning = crate::builtin_skills::check_shorts_prereqs().warning_line();

    Ok(UpdateOutcome {
        status: UpdateStatus::Updated,
        current_version: runtime.current_version.clone(),
        target_version: effective_target_version,
        source_desc,
        asset_name,
        install_path: Some(install_path),
        backup_path: if had_previous { Some(backup_path) } else { None },
        sha256: verified_sha256,
        installed_sha256,
        service_action,
        builtin_skills_synced,
        builtin_skills_warning,
    })
}

async fn download_text(
    client: &reqwest::Client,
    url: &str,
    api_base: &str,
    github_token: Option<&str>,
) -> Result<String> {
    let mut req = client.get(url);
    if let Some(tok) = github_token {
        if should_attach_github_token(url, api_base) {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("GET {url} returned HTTP {status}");
    }
    resp.text()
        .await
        .with_context(|| format!("failed reading response body from {url}"))
}

async fn download_file_and_hash(
    client: &reqwest::Client,
    url: &str,
    api_base: &str,
    github_token: Option<&str>,
    dest: &Path,
) -> Result<String> {
    let mut req = client.get(url);
    if let Some(tok) = github_token {
        if should_attach_github_token(url, api_base) {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("GET {url} returned HTTP {status}");
    }
    let bytes = resp
        .bytes()
        .await
        .with_context(|| format!("failed reading binary response from {url}"))?;
    let digest = sha256_bytes(&bytes);
    let mut file =
        File::create(dest).with_context(|| format!("failed to create {}", dest.display()))?;
    file.write_all(&bytes)
        .with_context(|| format!("failed to write {}", dest.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to sync {}", dest.display()))?;
    Ok(digest)
}

// =================================================================================================
// Built-in daily auto-update daemon loop
// =================================================================================================

/// `hub_kv` key tracking the last calendar date (`YYYY-MM-DD` in `hub.timezone`) checked by daily
/// auto-update so it runs at most once per calendar day.
pub const AUTO_UPDATE_KV_LAST_CHECKED_DATE: &str = "auto_update:last_checked_date";
/// `hub_kv` key pinning the most recently failed/rolled-back release tag so daily auto-update
/// never retry-loops on a broken release.
pub const AUTO_UPDATE_KV_LAST_FAILED_TAG: &str = "auto_update:last_failed_tag";
/// `hub_kv` key recording a scheduled auto-update restart so the restarted daemon can verify
/// whether the upgraded binary or `.tau.prev` rollback came back online and enqueue one concise
/// outbox notice.
pub const AUTO_UPDATE_KV_PENDING: &str = "auto_update:pending";
/// Daily maintenance window length (minutes) starting at `auto_update_hour:jitter_offset`.
/// 60 minutes survives brief restarts, 60s poll ticks, and Spring-Forward DST skipped hours
/// without ever triggering an unexpected midday restart.
pub const AUTO_UPDATE_WINDOW_MINS: u32 = 60;
/// Background wakeup interval for the daemon auto-update loop.
pub const AUTO_UPDATE_POLL_INTERVAL: Duration = Duration::from_secs(60);
/// Maximum age of an `auto_update:pending` marker before it is discarded as stale on boot.
pub const AUTO_UPDATE_PENDING_MAX_AGE_SECS: i64 = 30 * 60;
/// Hold window after scheduling a detached restart so a second update cannot race service exit.
const AUTO_UPDATE_RESTART_LOCK_HOLD: Duration = Duration::from_secs(60);

/// Deterministic per-hub minute offset in `0..jitter_mins` seeded from `hub_name` via SHA-256
/// (stable across Rust versions, restarts, and CPU architectures).
pub fn deterministic_auto_update_jitter_mins(hub_name: &str, jitter_mins: u16) -> u16 {
    if jitter_mins <= 1 {
        return 0;
    }
    let digest = Sha256::digest(hub_name.as_bytes());
    let n = u64::from_be_bytes(digest[..8].try_into().expect("sha256 digest is 32 bytes"));
    (n % (jitter_mins as u64)) as u16
}

/// Target minute-of-day (`0..=1435`) for a hub's daily auto-update window start.
pub fn auto_update_target_minute_of_day(
    auto_update_hour: u8,
    hub_name: &str,
    jitter_mins: u16,
) -> u32 {
    let hour = (auto_update_hour as u32).min(23);
    let offset = deterministic_auto_update_jitter_mins(hub_name, jitter_mins) as u32;
    (hour * 60 + offset).min(23 * 60 + 55)
}

/// Format a minute-of-day (`0..=1439`) as `HH:MM`.
pub fn format_minute_of_day(minute_of_day: u32) -> String {
    let clamped = minute_of_day.min(23 * 60 + 59);
    format!("{:02}:{:02}", clamped / 60, clamped % 60)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoUpdateScheduleSlot {
    pub local_date: String,
    pub target_minute_of_day: u32,
    pub current_minute_of_day: u32,
    pub in_window: bool,
}

/// Evaluate whether `now_utc` falls inside the hub's daily auto-update maintenance window in
/// `tz_name` (falling back safely to `UTC` if `tz_name` cannot be parsed).
pub fn evaluate_auto_update_window(
    tz_name: &str,
    auto_update_hour: u8,
    hub_name: &str,
    jitter_mins: u16,
    now_utc: DateTime<Utc>,
) -> AutoUpdateScheduleSlot {
    let tz: Tz = tz_name.trim().parse().unwrap_or_else(|_| {
        warn!(timezone = %tz_name, "invalid hub.timezone for auto-update; falling back to UTC");
        chrono_tz::UTC
    });
    let local = now_utc.with_timezone(&tz);
    let local_date = local.format("%Y-%m-%d").to_string();
    let current_minute_of_day = local.hour() * 60 + local.minute();
    let target_minute_of_day =
        auto_update_target_minute_of_day(auto_update_hour, hub_name, jitter_mins);
    let window_end = target_minute_of_day.saturating_add(AUTO_UPDATE_WINDOW_MINS);
    let in_window =
        current_minute_of_day >= target_minute_of_day && current_minute_of_day <= window_end;

    AutoUpdateScheduleSlot {
        local_date,
        target_minute_of_day,
        current_minute_of_day,
        in_window,
    }
}

fn normalize_display_version(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix("tau ").unwrap_or(trimmed).trim();
    if stripped.starts_with('v') || stripped.starts_with('V') {
        stripped.to_string()
    } else if stripped.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("v{stripped}")
    } else {
        stripped.to_string()
    }
}

/// Select the primary Telegram `(profile_name, chat_id)` target for hub-level auto-update notices
/// (first enabled Telegram profile in deterministic sorted order whose `default_chat_id` is allowlisted).
pub fn select_auto_update_notify_target(cfg: &ResolvedConfig) -> Option<(String, i64)> {
    let mut names: Vec<&String> = cfg.raw.profiles.keys().collect();
    names.sort();
    for name in names {
        let pcfg = &cfg.raw.profiles[name];
        if !pcfg.enabled {
            continue;
        }
        let Some(ref tg) = pcfg.telegram else {
            continue;
        };
        let Some(chat_id) = tg.default_chat_id else {
            continue;
        };
        if cfg.allowed_users.contains(&chat_id) {
            return Some((name.clone(), chat_id));
        }
    }
    None
}

async fn enqueue_auto_update_notice(
    cfg: &ResolvedConfig,
    db: &Db,
    runners: Option<&HashMap<String, Arc<ProfileRunner>>>,
    now_utc: DateTime<Utc>,
    text: String,
) -> Result<bool> {
    let Some((profile_name, chat_id)) = select_auto_update_notify_target(cfg) else {
        debug!("no allowlisted Telegram profile with default_chat_id for auto-update notice");
        return Ok(false);
    };

    let req = match quiet_hours_defer_until(
        &cfg.raw.hub.timezone,
        &cfg.raw.hub.quiet_hours_start,
        &cfg.raw.hub.quiet_hours_end,
        now_utc,
    ) {
        Some(deliver_after) => OutboxEnqueueRequest {
            profile_name: profile_name.clone(),
            chat_id,
            thread_id: None,
            reply_to: None,
            edit_message_id: None,
            kind: "auto_update".to_string(),
            text,
            deliver_after,
            max_attempts: OUTBOX_MAX_ATTEMPTS,
        },
        None => OutboxEnqueueRequest::immediate(
            profile_name.clone(),
            chat_id,
            None,
            "auto_update",
            text,
        ),
    };

    let tg_client = runners
        .and_then(|map| map.get(&profile_name))
        .and_then(|r| r.tg.as_deref());
    let _ = deliver_or_enqueue(db, tg_client, req).await?;
    Ok(true)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingAutoUpdate {
    pub from_version: String,
    pub target_tag: String,
    #[serde(default)]
    pub installed_sha256: Option<String>,
    pub created_at: i64,
    #[serde(default)]
    pub health_timeout_secs: Option<u64>,
    #[serde(default)]
    pub verdict_path: Option<String>,
    #[serde(default)]
    pub phase: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoUpdateReconcileOutcome {
    None,
    /// Watchdog has not written a verdict file yet and marker is still inside
    /// `health_timeout_secs + AUTO_UPDATE_VERDICT_GRACE_SECS`. Marker is left intact.
    Pending,
    StaleDropped,
    Succeeded {
        from_version: String,
        to_version: String,
        notified: bool,
    },
    RolledBack {
        target_tag: String,
        running_version: String,
        notified: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WatchdogVerdict {
    Ok,
    RolledBack,
}

fn read_watchdog_verdict(path: &Path) -> Option<WatchdogVerdict> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    match raw.trim() {
        "ok" => Some(WatchdogVerdict::Ok),
        "rolled_back" => Some(WatchdogVerdict::RolledBack),
        _ => None,
    }
}

/// Startup & loop-tick reconciliation hook for built-in daily auto-update.
///
/// Trusts the detached rollback watchdog's explicit verdict file (`"ok"` vs `"rolled_back"`)
/// before declaring victory. While no verdict exists and the marker is still younger than
/// `health_timeout_secs + AUTO_UPDATE_VERDICT_GRACE_SECS`, leaves `auto_update:pending` intact
/// and returns [`AutoUpdateReconcileOutcome::Pending`] so a broken new binary can NEVER declare
/// itself a success before `/health` has passed.
pub async fn reconcile_pending_auto_update(
    cfg: &ResolvedConfig,
    db: &Db,
    runners: Option<&HashMap<String, Arc<ProfileRunner>>>,
    running_version: &str,
    running_sha: Option<&str>,
    now_utc: DateTime<Utc>,
) -> Result<AutoUpdateReconcileOutcome> {
    let Some(raw) = db.get_kv(AUTO_UPDATE_KV_PENDING.to_string()).await? else {
        return Ok(AutoUpdateReconcileOutcome::None);
    };

    let pending: PendingAutoUpdate = match serde_json::from_str(&raw) {
        Ok(p) => p,
        Err(err) => {
            warn!(error = %err, "ignoring corrupt auto_update:pending marker");
            let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
            return Ok(AutoUpdateReconcileOutcome::StaleDropped);
        }
    };

    let verdict_path = pending
        .verdict_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| auto_update_verdict_path(&cfg.state_db_path));

    let now_ts = now_utc.timestamp();
    if now_ts.saturating_sub(pending.created_at) > AUTO_UPDATE_PENDING_MAX_AGE_SECS
        || pending.created_at > now_ts.saturating_add(300)
    {
        info!(
            created_at = pending.created_at,
            target_tag = %pending.target_tag,
            "dropping stale auto_update:pending marker"
        );
        let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
        let _ = fs::remove_file(&verdict_path);
        return Ok(AutoUpdateReconcileOutcome::StaleDropped);
    }

    let verdict = read_watchdog_verdict(&verdict_path);
    let succeeded = match verdict {
        Some(WatchdogVerdict::Ok) => true,
        Some(WatchdogVerdict::RolledBack) => false,
        None => {
            let health_secs = pending
                .health_timeout_secs
                .unwrap_or(DEFAULT_HEALTH_TIMEOUT.as_secs())
                .clamp(5, 120) as i64;
            let grace_deadline = health_secs + AUTO_UPDATE_VERDICT_GRACE_SECS;
            let age_secs = now_ts.saturating_sub(pending.created_at);
            if age_secs < grace_deadline {
                debug!(
                    target_tag = %pending.target_tag,
                    age_secs,
                    grace_deadline,
                    verdict_path = %verdict_path.display(),
                    "auto_update:pending awaiting watchdog verdict file; keeping marker intact"
                );
                return Ok(AutoUpdateReconcileOutcome::Pending);
            }
            // Past `health_timeout + grace` without a verdict file (e.g. legacy marker or
            // plain restart when HTTP `/health` is disabled): fall back to SHA / version check.
            match (running_sha, pending.installed_sha256.as_deref()) {
                (Some(run), Some(exp)) => run.eq_ignore_ascii_case(exp),
                _ => compare_semver(&pending.from_version, running_version) == Ordering::Less,
            }
        }
    };

    // Verdict resolved (or grace window elapsed): consume marker + verdict file.
    let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
    let _ = fs::remove_file(&verdict_path);

    let from_disp = normalize_display_version(&pending.from_version);
    let hub_name = &cfg.raw.hub.name;
    if succeeded {
        let to_disp = normalize_display_version(running_version);
        let _ = db
            .delete_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await;
        let notice = format!("✅ tau auto-updated: {from_disp} → {to_disp} ({hub_name})");
        let notified = enqueue_auto_update_notice(cfg, db, runners, now_utc, notice).await?;
        info!(
            from = %from_disp,
            to = %to_disp,
            verdict = ?verdict,
            notified,
            "confirmed daily auto-update after restart"
        );
        Ok(AutoUpdateReconcileOutcome::Succeeded {
            from_version: from_disp,
            to_version: to_disp,
            notified,
        })
    } else {
        let target_disp = normalize_display_version(&pending.target_tag);
        let running_disp = normalize_display_version(running_version);
        db.set_kv(
            AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string(),
            pending.target_tag.clone(),
        )
        .await?;
        let notice = format!(
            "⚠️ tau auto-update to {target_disp} rolled back to {running_disp} ({hub_name})"
        );
        let notified = enqueue_auto_update_notice(cfg, db, runners, now_utc, notice).await?;
        warn!(
            target_tag = %pending.target_tag,
            running = %running_disp,
            verdict = ?verdict,
            notified,
            "detected daily auto-update rollback after restart; pinned last_failed_tag"
        );
        Ok(AutoUpdateReconcileOutcome::RolledBack {
            target_tag: pending.target_tag,
            running_version: running_disp,
            notified,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AutoUpdateTickOptions {
    pub config_path: PathBuf,
    pub install_path: Option<PathBuf>,
    pub target: Option<String>,
    pub drain_timeout_override: Option<Duration>,
}

impl AutoUpdateTickOptions {
    pub fn with_config(config_path: PathBuf) -> Self {
        Self {
            config_path,
            install_path: None,
            target: None,
            drain_timeout_override: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoUpdateTickOutcome {
    Disabled,
    SkippedPaused,
    SkippedNoRepo,
    SkippedNotService,
    NotDue {
        local_date: String,
        target_hhmm: String,
    },
    SkippedAlreadyChecked {
        local_date: String,
    },
    SkippedBusy,
    CheckFailed {
        error: String,
    },
    UpToDate {
        current_version: String,
        latest_tag: String,
    },
    SkippedFailedTag {
        tag: String,
    },
    SkippedActiveJobsTimeout {
        tag: String,
        remaining_jobs: usize,
    },
    InstallFailed {
        tag: String,
        error: String,
        pinned: bool,
    },
    RolledBack {
        tag: String,
        error: String,
    },
    RestartScheduled {
        from_version: String,
        target_tag: String,
    },
}

/// Execute a single daily auto-update evaluation/install tick using existing `src/update.rs`
/// primitives (`run_update_with_runtime`, `wait_for_active_jobs_to_drain`, `ServiceManager`,
/// `ProcessUpdateLock`, and `atomic_restore_backup`).
#[allow(clippy::too_many_arguments)]
pub async fn run_auto_update_tick_with<F, Fut>(
    cfg: &ResolvedConfig,
    db: &Db,
    runners: Option<&HashMap<String, Arc<ProfileRunner>>>,
    opts: &AutoUpdateTickOptions,
    runtime: &UpdateRuntime,
    service: &dyn ServiceManager,
    update_lock: &UpdateLock,
    now_utc: DateTime<Utc>,
    active_jobs_probe: F,
) -> Result<AutoUpdateTickOutcome>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<ActiveJobInfo>>>,
{
    if !cfg.raw.hub.auto_update {
        return Ok(AutoUpdateTickOutcome::Disabled);
    }

    // Fail closed if DB cannot be read for pause status.
    if db.is_paused().await.unwrap_or(true) {
        debug!("daily auto-update skipped: hub is paused (or pause state unreadable)");
        return Ok(AutoUpdateTickOutcome::SkippedPaused);
    }

    let Some(repo) = cfg
        .raw
        .hub
        .update_repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        debug!("daily auto-update skipped: hub.update_repo is empty");
        return Ok(AutoUpdateTickOutcome::SkippedNoRepo);
    };

    let slot = evaluate_auto_update_window(
        &cfg.raw.hub.timezone,
        cfg.raw.hub.auto_update_hour,
        &cfg.raw.hub.name,
        cfg.raw.hub.auto_update_jitter_mins,
        now_utc,
    );
    if !slot.in_window {
        return Ok(AutoUpdateTickOutcome::NotDue {
            local_date: slot.local_date,
            target_hhmm: format_minute_of_day(slot.target_minute_of_day),
        });
    }

    if db
        .get_kv(AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string())
        .await?
        .as_deref()
        == Some(slot.local_date.as_str())
    {
        return Ok(AutoUpdateTickOutcome::SkippedAlreadyChecked {
            local_date: slot.local_date,
        });
    }

    let Some(_lock_guard) = update_lock.try_acquire() else {
        debug!("daily auto-update skipped: another update is already in progress");
        return Ok(AutoUpdateTickOutcome::SkippedBusy);
    };

    // M2: Verify the daemon is running under an active OS service BEFORE hitting GitHub,
    // draining jobs, or swapping the binary (protects foreground/dev daemons from overwrite).
    match service.is_active().await {
        Ok(true) => {}
        Ok(false) => {
            debug!(
                service = %service.describe(),
                "daily auto-update skipped: background service is not active"
            );
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            return Ok(AutoUpdateTickOutcome::SkippedNotService);
        }
        Err(err) => {
            warn!(
                service = %service.describe(),
                error = %err,
                "daily auto-update skipped: failed to query service status"
            );
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            return Ok(AutoUpdateTickOutcome::SkippedNotService);
        }
    }

    // 1. 0-LLM release metadata check first (zero binary download when already up to date).
    let mut check_opts = UpdateOptions::default_with_config(opts.config_path.clone());
    check_opts.repo = Some(repo.to_string());
    check_opts.target = opts.target.clone();
    check_opts.check = true;
    check_opts.no_restart = true;
    check_opts.no_auto_detach = true;

    let check_outcome = match run_update_with_runtime(&check_opts, runtime, service).await {
        Ok(o) => o,
        Err(err) => {
            let msg = format!("{err:#}");
            warn!(repo, error = %msg, "daily auto-update check failed; will retry next calendar day");
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            return Ok(AutoUpdateTickOutcome::CheckFailed { error: msg });
        }
    };

    let latest_tag = check_outcome.target_version.clone().unwrap_or_default();
    match check_outcome.status {
        UpdateStatus::CheckUpToDate | UpdateStatus::UpToDate => {
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            debug!(
                current = %check_outcome.current_version,
                latest = %latest_tag,
                repo,
                "daily auto-update check: already up to date"
            );
            return Ok(AutoUpdateTickOutcome::UpToDate {
                current_version: check_outcome.current_version,
                latest_tag,
            });
        }
        UpdateStatus::CheckUpdateAvailable => {}
        UpdateStatus::Updated => {
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            return Ok(AutoUpdateTickOutcome::UpToDate {
                current_version: check_outcome.current_version,
                latest_tag,
            });
        }
    }

    if latest_tag.is_empty() {
        db.set_kv(
            AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
            slot.local_date,
        )
        .await?;
        return Ok(AutoUpdateTickOutcome::CheckFailed {
            error: "release check succeeded without a target version tag".to_string(),
        });
    }

    // 2. Anti-loop guard: never retry a previously failed / rolled-back release tag.
    if db
        .get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
        .await?
        .as_deref()
        == Some(latest_tag.as_str())
    {
        db.set_kv(
            AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
            slot.local_date,
        )
        .await?;
        info!(
            tag = %latest_tag,
            repo,
            "daily auto-update skipping previously failed release tag"
        );
        return Ok(AutoUpdateTickOutcome::SkippedFailedTag { tag: latest_tag });
    }

    // 3. Drain active background jobs BEFORE modifying the live binary or scheduling a restart.
    let drain_timeout = opts
        .drain_timeout_override
        .unwrap_or_else(|| Duration::from_secs(cfg.raw.hub.update_job_wait_secs));
    match wait_for_active_jobs_to_drain(
        drain_timeout,
        runtime.job_wait_poll_interval,
        None,
        active_jobs_probe,
        |msg| async move {
            info!(source = "auto_update", "{msg}");
        },
    )
    .await
    {
        DrainWaitOutcome::NoActiveJobs | DrainWaitOutcome::Drained { .. } => {}
        DrainWaitOutcome::TimedOut { remaining, .. } => {
            warn!(
                tag = %latest_tag,
                remaining = remaining.len(),
                "daily auto-update skipped: active background jobs did not drain before timeout"
            );
            db.set_kv(
                AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                slot.local_date,
            )
            .await?;
            return Ok(AutoUpdateTickOutcome::SkippedActiveJobsTimeout {
                tag: latest_tag,
                remaining_jobs: remaining.len(),
            });
        }
    }

    // Re-check pause state in case operator paused while waiting for active jobs to drain.
    if db.is_paused().await.unwrap_or(true) {
        info!(
            tag = %latest_tag,
            "daily auto-update aborted: hub was paused during job drain"
        );
        return Ok(AutoUpdateTickOutcome::SkippedPaused);
    }

    // M5: Acquire cross-process flock across binary install AND detached restart scheduling so a
    // concurrent CLI `tau update` cannot overwrite `.tau.prev` mid-swap.
    let resolved_install_path = match opts.install_path {
        Some(ref p) => expand_tilde(p)?,
        None => std::env::current_exe().context("failed to resolve current executable path")?,
    };
    let resolved_install_dir = resolved_install_path
        .parent()
        .context("install_path has no parent directory")?;
    let Some(_process_lock) = ProcessUpdateLock::try_acquire(resolved_install_dir)? else {
        debug!(
            dir = %resolved_install_dir.display(),
            "daily auto-update skipped: cross-process update lock is held"
        );
        return Ok(AutoUpdateTickOutcome::SkippedBusy);
    };

    // Clear any stale watchdog verdict file from an earlier update and record the pending marker
    // in `installing` phase BEFORE touching the live binary (M6).
    let verdict_path = auto_update_verdict_path(&cfg.state_db_path);
    let _ = fs::remove_file(&verdict_path);
    let health_timeout_secs = runtime.health_timeout.as_secs().clamp(5, 120);
    let pre_pending = PendingAutoUpdate {
        from_version: runtime.current_version.clone(),
        target_tag: latest_tag.clone(),
        installed_sha256: None,
        created_at: now_utc.timestamp(),
        health_timeout_secs: Some(health_timeout_secs),
        verdict_path: Some(verdict_path.display().to_string()),
        phase: Some("installing".to_string()),
    };
    db.set_kv(
        AUTO_UPDATE_KV_PENDING.to_string(),
        serde_json::to_string(&pre_pending).context("failed to serialize auto_update:pending")?,
    )
    .await?;

    // 4. Download, SHA-256 verify, extract, codesign, verify `--version` + `check-config`,
    //    back up `.tau.prev`, and atomically swap binary via existing `run_update_with_runtime_inner`.
    let mut install_opts = UpdateOptions::default_with_config(opts.config_path.clone());
    install_opts.repo = Some(repo.to_string());
    install_opts.target = opts.target.clone();
    install_opts.install_path = Some(resolved_install_path);
    install_opts.no_restart = true;
    install_opts.no_auto_detach = true;
    install_opts.no_wait_jobs = true;

    let install_out =
        match run_update_with_runtime_inner(&install_opts, runtime, service, true).await {
            Ok(o) => o,
            Err(err) => {
                let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
                let msg = format!("{err:#}");
                let pinned = is_verification_failure(&err);
                db.set_kv(
                    AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
                    slot.local_date,
                )
                .await?;
                if pinned {
                    warn!(
                        tag = %latest_tag,
                        repo,
                        error = %msg,
                        "daily auto-update failed integrity/verification; pinning last_failed_tag"
                    );
                    db.set_kv(
                        AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string(),
                        latest_tag.clone(),
                    )
                    .await?;
                    let target_disp = normalize_display_version(&latest_tag);
                    let notice = format!(
                        "⚠️ tau auto-update to {target_disp} failed verification and was skipped ({})",
                        cfg.raw.hub.name
                    );
                    let _ = enqueue_auto_update_notice(cfg, db, runners, now_utc, notice).await?;
                } else {
                    warn!(
                        tag = %latest_tag,
                        repo,
                        error = %msg,
                        "daily auto-update hit transient install error; will retry next calendar day without pinning tag"
                    );
                }
                return Ok(AutoUpdateTickOutcome::InstallFailed {
                    tag: latest_tag,
                    error: msg,
                    pinned,
                });
            }
        };

    if install_out.status != UpdateStatus::Updated {
        let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
        db.set_kv(
            AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
            slot.local_date,
        )
        .await?;
        return Ok(AutoUpdateTickOutcome::UpToDate {
            current_version: install_out.current_version,
            latest_tag: install_out.target_version.unwrap_or(latest_tag),
        });
    }

    let installed_tag = install_out
        .target_version
        .clone()
        .unwrap_or_else(|| latest_tag.clone());
    let from_disp = normalize_display_version(&install_out.current_version);
    let target_disp = normalize_display_version(&installed_tag);

    // 5. Persist date + `restarting` pending marker BEFORE scheduling the detached restart so the
    //    restarted daemon waits for the watchdog's explicit verdict file.
    let pending = PendingAutoUpdate {
        from_version: install_out.current_version.clone(),
        target_tag: installed_tag.clone(),
        installed_sha256: install_out.installed_sha256.clone(),
        created_at: now_utc.timestamp(),
        health_timeout_secs: Some(health_timeout_secs),
        verdict_path: Some(verdict_path.display().to_string()),
        phase: Some("restarting".to_string()),
    };
    db.set_kv(
        AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
        slot.local_date,
    )
    .await?;
    db.set_kv(
        AUTO_UPDATE_KV_PENDING.to_string(),
        serde_json::to_string(&pending).context("failed to serialize auto_update:pending")?,
    )
    .await?;

    let health_url = runtime
        .health_url_override
        .clone()
        .or_else(|| resolve_local_health_url(cfg))
        .filter(|u| validate_loopback_health_url(u).is_ok());

    let restart_res = match (
        install_out.install_path.as_ref(),
        install_out.backup_path.as_ref(),
        health_url,
    ) {
        (Some(install_path), Some(backup_path), Some(url)) if backup_path.exists() => {
            let plan = DetachedRollbackPlan {
                install_path: install_path.clone(),
                backup_path: backup_path.clone(),
                health_url: url,
                health_timeout_secs,
                verdict_path: Some(verdict_path.clone()),
                strict_watchdog: true,
            };
            service.restart_detached_with_rollback(&plan).await
        }
        _ => service.restart(true).await,
    };

    if let Err(restart_err) = restart_res {
        let err_msg = format!("{restart_err:#}");
        warn!(
            tag = %installed_tag,
            error = %err_msg,
            "daily auto-update failed to schedule detached restart; rolling back to .tau.prev"
        );
        let _ = db.delete_kv(AUTO_UPDATE_KV_PENDING.to_string()).await;
        let _ = fs::remove_file(&verdict_path);
        if let (Some(install_path), Some(backup_path)) = (
            install_out.install_path.as_ref(),
            install_out.backup_path.as_ref(),
        ) {
            if backup_path.exists() {
                if let Err(rb_err) = atomic_restore_backup(backup_path, install_path) {
                    warn!(error = %rb_err, "failed to restore .tau.prev backup after restart failure");
                }
            }
        }
        db.set_kv(
            AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string(),
            installed_tag.clone(),
        )
        .await?;
        let notice = format!(
            "⚠️ tau auto-update to {target_disp} rolled back to {from_disp} ({})",
            cfg.raw.hub.name
        );
        let _ = enqueue_auto_update_notice(cfg, db, runners, now_utc, notice).await?;
        return Ok(AutoUpdateTickOutcome::RolledBack {
            tag: installed_tag,
            error: err_msg,
        });
    }

    info!(
        from = %from_disp,
        to = %target_disp,
        service = %service.describe(),
        "daily auto-update installed and scheduled detached restart with rollback guard"
    );
    Ok(AutoUpdateTickOutcome::RestartScheduled {
        from_version: from_disp,
        target_tag: installed_tag,
    })
}

/// Built-in daemon auto-update background task.
///
/// Always reconciles any `auto_update:pending` restart marker on startup (waiting cleanly for
/// the detached watchdog verdict file without declaring premature victory), then exits when
/// `hub.auto_update == false` or enters a shutdown-interruptible 60-second check loop when
/// `hub.auto_update == true`.
pub async fn run_auto_update_loop(
    cfg: Arc<ResolvedConfig>,
    db: Db,
    runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
    jobs: Arc<JobManager>,
    config_path: PathBuf,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    if *shutdown_rx.borrow() {
        return;
    }

    // Only hash the running executable when an `auto_update:pending` marker is actually present.
    // Hashing `current_exe()` unconditionally wastes startup I/O (and on large unoptimized debug
    // binaries with embedded DWARF info can block shutdown responsiveness for several seconds).
    let has_pending = match db.get_kv(AUTO_UPDATE_KV_PENDING.to_string()).await {
        Ok(Some(_)) => true,
        Ok(None) => false,
        Err(err) => {
            warn!(error = %err, "failed to read auto_update:pending marker on startup");
            false
        }
    };

    if *shutdown_rx.borrow() {
        return;
    }

    let running_sha = if has_pending {
        let mut sha_task = tokio::task::spawn_blocking(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| sha256_file(&p).ok())
        });
        tokio::select! {
            _ = shutdown_rx.changed() => {
                sha_task.abort();
                return;
            }
            res = &mut sha_task => res.ok().flatten(),
        }
    } else {
        None
    };

    if *shutdown_rx.borrow() {
        return;
    }

    let mut reconcile_pending = if has_pending {
        match reconcile_pending_auto_update(
            &cfg,
            &db,
            Some(&runners),
            env!("CARGO_PKG_VERSION"),
            running_sha.as_deref(),
            Utc::now(),
        )
        .await
        {
            Ok(AutoUpdateReconcileOutcome::Pending) => true,
            Ok(_) => false,
            Err(err) => {
                warn!(error = %err, "failed to reconcile pending auto-update marker on startup");
                false
            }
        }
    } else {
        false
    };

    // If auto_update was turned off right after an update, still wait briefly for any pending
    // watchdog verdict to resolve before exiting the background task.
    if !cfg.raw.hub.auto_update {
        while reconcile_pending {
            if *shutdown_rx.borrow() {
                return;
            }
            tokio::select! {
                _ = shutdown_rx.changed() => return,
                _ = tokio::time::sleep(Duration::from_secs(5)) => {}
            }
            if *shutdown_rx.borrow() {
                return;
            }
            match reconcile_pending_auto_update(
                &cfg,
                &db,
                Some(&runners),
                env!("CARGO_PKG_VERSION"),
                running_sha.as_deref(),
                Utc::now(),
            )
            .await
            {
                Ok(AutoUpdateReconcileOutcome::Pending) => {}
                Ok(_) => reconcile_pending = false,
                Err(err) => {
                    warn!(error = %err, "failed to reconcile pending auto-update marker");
                    reconcile_pending = false;
                }
            }
        }
        return;
    }

    let target_min = auto_update_target_minute_of_day(
        cfg.raw.hub.auto_update_hour,
        &cfg.raw.hub.name,
        cfg.raw.hub.auto_update_jitter_mins,
    );
    info!(
        hub = %cfg.raw.hub.name,
        target_time = %format_minute_of_day(target_min),
        timezone = %cfg.raw.hub.timezone,
        repo = ?cfg.raw.hub.update_repo,
        "built-in daily auto-update enabled"
    );

    let service = OsServiceManager::resolve(None, cfg.raw.hub.service_name.as_deref());
    let runtime = UpdateRuntime::default();
    let tick_opts = AutoUpdateTickOptions::with_config(config_path);

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let sleep_dur = if reconcile_pending {
            Duration::from_secs(5)
        } else {
            AUTO_UPDATE_POLL_INTERVAL
        };
        tokio::select! {
            _ = shutdown_rx.changed() => break,
            _ = tokio::time::sleep(sleep_dur) => {}
        }
        if *shutdown_rx.borrow() {
            break;
        }

        if reconcile_pending {
            match reconcile_pending_auto_update(
                &cfg,
                &db,
                Some(&runners),
                env!("CARGO_PKG_VERSION"),
                running_sha.as_deref(),
                Utc::now(),
            )
            .await
            {
                Ok(AutoUpdateReconcileOutcome::Pending) => continue,
                Ok(_) => reconcile_pending = false,
                Err(err) => {
                    warn!(error = %err, "failed to reconcile pending auto-update marker");
                    reconcile_pending = false;
                }
            }
        }

        let jobs_ref = Arc::clone(&jobs);
        let tick_res = tokio::select! {
            _ = shutdown_rx.changed() => break,
            res = run_auto_update_tick_with(
                &cfg,
                &db,
                Some(&runners),
                &tick_opts,
                &runtime,
                &service,
                &CHAT_UPDATE_LOCK,
                Utc::now(),
                || {
                    let jm = Arc::clone(&jobs_ref);
                    async move { Ok(jm.active_jobs_info().await) }
                },
            ) => res,
        };

        match tick_res {
            Ok(AutoUpdateTickOutcome::RestartScheduled { .. }) => {
                let _hold_guard = CHAT_UPDATE_LOCK.try_acquire();
                tokio::select! {
                    _ = shutdown_rx.changed() => break,
                    _ = tokio::time::sleep(AUTO_UPDATE_RESTART_LOCK_HOLD) => {}
                }
            }
            Ok(_) => {}
            Err(err) => {
                warn!(error = %err, "daily auto-update tick failed");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_github_repo_accepts_valid_and_rejects_malicious() {
        assert!(validate_github_repo("owner/tau").is_ok());
        assert!(validate_github_repo("my-org_1/tau.rs-2").is_ok());

        for bad in [
            "",
            "owner",
            "/repo",
            "owner/",
            "owner/repo/extra",
            "https://github.com/owner/repo",
            "owner/repo?foo=bar",
            "owner/repo#frag",
            "owner/..",
            "../repo",
            "owner/a..b",
            "owner /repo",
            "owner/repo ",
            "owner/repo\n",
            "./repo",
            "owner/.",
        ] {
            assert!(
                validate_github_repo(bad).is_err(),
                "expected validate_github_repo({bad:?}) to fail"
            );
        }
    }

    #[test]
    fn compare_semver_orders_versions_with_v_prefix_prerelease_and_build() {
        assert_eq!(compare_semver("0.1.0", "v0.2.0"), Ordering::Less);
        assert_eq!(compare_semver("v0.2.0", "0.2.0"), Ordering::Equal);
        assert_eq!(compare_semver("0.2.1", "v0.2.0"), Ordering::Greater);
        assert_eq!(compare_semver("0.1.0", "0.1.0+build.123"), Ordering::Equal);
        assert_eq!(compare_semver("0.2.0-rc.1", "0.2.0"), Ordering::Less);
        assert_eq!(compare_semver("0.2.0", "0.2.0-rc.1"), Ordering::Greater);
        assert_eq!(compare_semver("0.2.0-alpha.1", "0.2.0-alpha.2"), Ordering::Less);
        assert_eq!(compare_semver("0.2.0-alpha.2", "0.2.0-alpha.10"), Ordering::Less);
        assert_eq!(compare_semver("1.0.0", "v1.0.0"), Ordering::Equal);
        assert_eq!(compare_semver("0.9.9", "v1.0.0"), Ordering::Less);
    }

    #[test]
    fn parse_sha256_manifest_handles_gnu_bsd_bare_and_rejects_missing_or_bad() {
        let h1 = "a".repeat(64);
        let h2 = "b".repeat(64);
        let asset = "tau-v0.2.0-aarch64-apple-darwin.tar.gz";

        let gnu_multi = format!(
            "# release checksums\n\
             {h1}  tau-v0.2.0-x86_64-unknown-linux-gnu.tar.gz\n\
             {h2}  ./{asset}\n"
        );
        assert_eq!(parse_sha256_manifest(&gnu_multi, asset).unwrap(), h2);

        // GNU binary mode asterisk prefix
        let gnu_star = format!("{h1} *{asset}\n");
        assert_eq!(parse_sha256_manifest(&gnu_star, asset).unwrap(), h1);

        // BSD format
        let bsd = format!("SHA256 ({asset}) = {h1}\n");
        assert_eq!(parse_sha256_manifest(&bsd, asset).unwrap(), h1);

        // Bare single-line digest (.sha256 file)
        let bare = format!("{}\n", h1.to_uppercase());
        assert_eq!(parse_sha256_manifest(&bare, asset).unwrap(), h1);

        // Missing asset in multi-line manifest must fail closed
        assert!(parse_sha256_manifest(&gnu_multi, "tau-v0.2.0-missing.tar.gz").is_err());

        // Malformed / short digest must fail
        let bad_hex = format!("deadbeef  {asset}\n");
        assert!(parse_sha256_manifest(&bad_hex, asset).is_err());

        // Verification detects 1-byte tamper
        assert!(verify_sha256_eq(&h1, &h2, asset).is_err());
        assert!(verify_sha256_eq(&h1, &h1, asset).is_ok());
    }

    #[tokio::test]
    async fn from_source_rejects_directory_without_cargo_toml() {
        let tmp = tempfile::TempDir::new().unwrap();
        let err = build_from_source(tmp.path()).await.unwrap_err();
        assert!(
            err.to_string().contains("Cargo.toml not found"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn target_triple_maps_supported_platforms() {
        assert_eq!(
            target_triple_for("aarch64", "macos").unwrap(),
            "aarch64-apple-darwin"
        );
        assert_eq!(
            target_triple_for("x86_64", "macos").unwrap(),
            "x86_64-apple-darwin"
        );
        assert_eq!(
            target_triple_for("aarch64", "linux").unwrap(),
            "aarch64-unknown-linux-gnu"
        );
        assert_eq!(
            target_triple_for("x86_64", "linux").unwrap(),
            "x86_64-unknown-linux-gnu"
        );
        assert!(target_triple_for("riscv64", "linux").is_err());
    }

    /// Fake process table: child -> parent.
    fn fake_ppid(table: &[(u32, u32)]) -> impl FnMut(u32) -> Option<u32> + '_ {
        move |pid| table.iter().find(|(c, _)| *c == pid).map(|(_, p)| *p)
    }

    // Chain: 500 (tau update) -> 400 (sh) -> 300 (agy acp) -> 200 (tau daemon) -> 1 (init)
    const CHAIN: &[(u32, u32)] = &[(500, 400), (400, 300), (300, 200), (200, 1)];

    #[test]
    fn ancestor_found_in_chain() {
        assert!(is_ancestor_pid(500, 200, 64, fake_ppid(CHAIN)));
        assert!(is_ancestor_pid(500, 400, 64, fake_ppid(CHAIN)));
    }

    #[test]
    fn ancestor_not_found_or_unsafe_target() {
        assert!(!is_ancestor_pid(500, 999, 64, fake_ppid(CHAIN)));
        // Self is not its own ancestor; PID 0/1 are never treated as the service.
        assert!(!is_ancestor_pid(500, 500, 64, fake_ppid(CHAIN)));
        assert!(!is_ancestor_pid(500, 1, 64, fake_ppid(CHAIN)));
        assert!(!is_ancestor_pid(500, 0, 64, fake_ppid(CHAIN)));
        // Lookup failure mid-walk fails safe.
        assert!(!is_ancestor_pid(500, 200, 64, fake_ppid(&[(500, 400)])));
    }

    #[test]
    fn ancestor_walk_handles_cycles_and_depth_cap() {
        let cycle = &[(10, 11), (11, 12), (12, 10)];
        let mut calls = 0;
        let found = is_ancestor_pid(10, 999, 64, |pid| {
            calls += 1;
            fake_ppid(cycle)(pid)
        });
        assert!(!found);
        assert!(calls <= 3, "cycle must be detected, got {calls} lookups");

        // Depth cap: target is 5 hops up, cap of 3 must not reach it; cap of 5 must.
        let deep = &[(1000, 999), (999, 998), (998, 997), (997, 996), (996, 995)];
        assert!(!is_ancestor_pid(1000, 995, 3, fake_ppid(deep)));
        assert!(is_ancestor_pid(1000, 995, 5, fake_ppid(deep)));

        // Unbounded synthetic chain terminates at the cap.
        let mut hops = 0;
        assert!(!is_ancestor_pid(1_000_000, 7, 64, |pid| {
            hops += 1;
            Some(pid - 1)
        }));
        assert_eq!(hops, 64);
    }

    #[test]
    fn stale_env_pid_not_in_chain_is_false() {
        // TAU_SERVICE_PID points at a dead/reused PID outside our ancestry, and no service main PID.
        assert!(!running_inside_service_with(
            500,
            Some(4242),
            None,
            64,
            fake_ppid(CHAIN)
        ));
        // Stale env PID but service main PID is an ancestor => true via fallback.
        assert!(running_inside_service_with(
            500,
            Some(4242),
            Some(200),
            64,
            fake_ppid(CHAIN)
        ));
        // Env PID ancestor => true.
        assert!(running_inside_service_with(
            500,
            Some(200),
            None,
            64,
            fake_ppid(CHAIN)
        ));
        // Neither signal available => false.
        assert!(!running_inside_service_with(
            500,
            None,
            None,
            64,
            fake_ppid(CHAIN)
        ));
        // Service main PID not an ancestor (e.g. plain terminal invocation) => false.
        assert!(!running_inside_service_with(
            500,
            None,
            Some(4242),
            64,
            fake_ppid(CHAIN)
        ));
    }

    #[test]
    fn parse_service_pid_rejects_garbage() {
        assert_eq!(parse_service_pid(Some(" 1234 ")), Some(1234));
        assert_eq!(parse_service_pid(Some("")), None);
        assert_eq!(parse_service_pid(Some("abc")), None);
        assert_eq!(parse_service_pid(Some("-5")), None);
        assert_eq!(parse_service_pid(Some("1")), None);
        assert_eq!(parse_service_pid(Some("0")), None);
        assert_eq!(parse_service_pid(None), None);
    }

    #[test]
    fn parse_proc_stat_and_launchctl_list_pid() {
        assert_eq!(
            parse_proc_stat_ppid("1234 (agy acp) S 567 1234 1234 0 -1"),
            Some(567)
        );
        assert_eq!(
            parse_proc_stat_ppid("99 (weird) name)) R 42 99 99 0"),
            Some(42)
        );
        assert_eq!(parse_proc_stat_ppid("garbage"), None);

        let out = "{\n\t\"LimitLoadToSessionType\" = \"Aqua\";\n\t\"Label\" = \"com.example.tau\";\n\t\"OnDemand\" = false;\n\t\"LastExitStatus\" = 0;\n\t\"PID\" = 8123;\n\t\"Program\" = \"/usr/local/bin/tau\";\n};\n";
        assert_eq!(parse_launchctl_list_pid(out), Some(8123));
        assert_eq!(
            parse_launchctl_list_pid("{\n\t\"Label\" = \"x\";\n\t\"LastExitStatus\" = 0;\n};"),
            None
        );
    }

    #[test]
    fn auto_detach_respects_flag_precedence() {
        let base = UpdateOptions::default_with_config(PathBuf::from("/tmp/c.toml"));
        assert!(auto_detach_applicable(&base));
        for mutate in [
            (|o: &mut UpdateOptions| o.no_restart = true) as fn(&mut UpdateOptions),
            |o| o.detach_restart = true,
            |o| o.no_auto_detach = true,
            |o| o.check = true,
        ] {
            let mut o = base.clone();
            mutate(&mut o);
            assert!(!auto_detach_applicable(&o));
        }
    }

    #[cfg(unix)]
    #[test]
    fn system_ppid_lookup_matches_std_parent_id() {
        let me = std::process::id();
        let parent = std::os::unix::process::parent_id();
        assert_eq!(system_ppid_of(me), Some(parent));
        let found = is_ancestor_pid(me, parent, MAX_ANCESTOR_DEPTH, system_ppid_of);
        assert!(found || parent <= 1);
    }

    #[tokio::test]
    async fn wait_for_active_jobs_drains_cleanly_and_excludes_self() {
        let polls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let notices = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

        // Only self job is active -> returns NoActiveJobs immediately without waiting.
        let outcome_self = wait_for_active_jobs_to_drain(
            Duration::from_secs(5),
            Duration::from_millis(20),
            Some("job-self01"),
            || async {
                Ok(vec![ActiveJobInfo {
                    job_id: "job-self01".into(),
                    profile_name: "main".into(),
                    status: "running".into(),
                    prompt_preview: "running update".into(),
                }])
            },
            |m| {
                let n = std::sync::Arc::clone(&notices);
                async move {
                    n.lock().unwrap().push(m);
                }
            },
        )
        .await;
        assert_eq!(outcome_self, DrainWaitOutcome::NoActiveJobs);
        assert!(notices.lock().unwrap().is_empty());

        // Another job finishes on the 3rd poll while self job stays running -> Drained!
        let polls_c = std::sync::Arc::clone(&polls);
        let notices_c = std::sync::Arc::clone(&notices);
        let outcome_drain = wait_for_active_jobs_to_drain(
            Duration::from_secs(5),
            Duration::from_millis(20),
            Some("job-self01"),
            move || {
                let p = std::sync::Arc::clone(&polls_c);
                async move {
                    let count = p.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let mut list = vec![ActiveJobInfo {
                        job_id: "job-self01".into(),
                        profile_name: "main".into(),
                        status: "running".into(),
                        prompt_preview: "self".into(),
                    }];
                    if count < 2 {
                        list.push(ActiveJobInfo {
                            job_id: "job-other1".into(),
                            profile_name: "main".into(),
                            status: "running".into(),
                            prompt_preview: "other work".into(),
                        });
                    }
                    Ok(list)
                }
            },
            move |m| {
                let n = std::sync::Arc::clone(&notices_c);
                async move {
                    n.lock().unwrap().push(m);
                }
            },
        )
        .await;
        match outcome_drain {
            DrainWaitOutcome::Drained { waited_job_ids, .. } => {
                assert_eq!(waited_job_ids, vec!["job-other1".to_string()]);
            }
            other => panic!("expected Drained, got {other:?}"),
        }
        let msgs = notices.lock().unwrap();
        assert!(msgs.iter().any(|m| m.contains("job-other1") && !m.contains("job-self01")));
        assert!(msgs.iter().any(|m| m.contains("Background jobs finished")));
    }

    #[tokio::test]
    async fn wait_for_active_jobs_times_out_with_warning() {
        let notices = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let notices_c = std::sync::Arc::clone(&notices);
        let outcome = wait_for_active_jobs_to_drain(
            Duration::from_millis(80),
            Duration::from_millis(20),
            None,
            || async {
                Ok(vec![ActiveJobInfo {
                    job_id: "job-slow99".into(),
                    profile_name: "main".into(),
                    status: "running".into(),
                    prompt_preview: "slow task".into(),
                }])
            },
            move |m| {
                let n = std::sync::Arc::clone(&notices_c);
                async move {
                    n.lock().unwrap().push(m);
                }
            },
        )
        .await;
        match outcome {
            DrainWaitOutcome::TimedOut { remaining, .. } => {
                assert_eq!(remaining.len(), 1);
                assert_eq!(remaining[0].job_id, "job-slow99");
            }
            other => panic!("expected TimedOut, got {other:?}"),
        }
        let msgs = notices.lock().unwrap();
        assert!(msgs.iter().any(|m| m.contains("Waiting for 1 active background job")));
        assert!(msgs.iter().any(|m| m.contains("Timed out") && m.contains("restarting anyway")));
    }

    #[test]
    fn deterministic_auto_update_jitter_staggers_hubs_and_respects_bounds() {
        assert_eq!(deterministic_auto_update_jitter_mins("mac-hub", 0), 0);
        assert_eq!(deterministic_auto_update_jitter_mins("mac-hub", 1), 0);

        let j1 = deterministic_auto_update_jitter_mins("mac-hub", 15);
        let j2 = deterministic_auto_update_jitter_mins("mac-hub", 15);
        assert_eq!(j1, j2, "jitter must be deterministic for the same hub_name");
        assert!(j1 < 15);

        // Fleet of hubs should not all collapse to the same minute
        let mut distinct = std::collections::HashSet::new();
        for name in [
            "hub-alpha",
            "hub-beta",
            "hub-gamma",
            "hub-delta",
            "hub-epsilon",
            "hub-zeta",
            "hub-eta",
            "hub-theta",
        ] {
            let off = deterministic_auto_update_jitter_mins(name, 15);
            assert!(off < 15);
            distinct.insert(off);
        }
        assert!(
            distinct.len() >= 3,
            "expected sibling hubs to stagger across jitter window, got {:?}",
            distinct
        );
    }

    #[test]
    fn evaluate_auto_update_window_respects_timezone_jitter_and_dst() {
        let hub = "fleet-hub-a";
        let offset = deterministic_auto_update_jitter_mins(hub, 15);
        let expected_target = 4 * 60 + offset as u32;
        assert_eq!(
            auto_update_target_minute_of_day(4, hub, 15),
            expected_target
        );

        // 2026-12-18 in America/Chicago is CST (UTC-6).
        // 1 minute before target -> not due
        let before_min = expected_target - 1;
        let before_utc = DateTime::parse_from_rfc3339(&format!(
            "2026-12-18T{:02}:{:02}:00-06:00",
            before_min / 60,
            before_min % 60
        ))
        .unwrap()
        .with_timezone(&Utc);
        let slot_before = evaluate_auto_update_window("America/Chicago", 4, hub, 15, before_utc);
        assert_eq!(slot_before.local_date, "2026-12-18");
        assert!(!slot_before.in_window);

        // Exactly at target minute -> due
        let at_utc = DateTime::parse_from_rfc3339(&format!(
            "2026-12-18T{:02}:{:02}:00-06:00",
            expected_target / 60,
            expected_target % 60
        ))
        .unwrap()
        .with_timezone(&Utc);
        let slot_at = evaluate_auto_update_window("America/Chicago", 4, hub, 15, at_utc);
        assert_eq!(slot_at.local_date, "2026-12-18");
        assert!(slot_at.in_window);

        // Midday -> outside window (never surprises user mid-workday)
        let midday_utc = DateTime::parse_from_rfc3339("2026-12-18T14:00:00-06:00")
            .unwrap()
            .with_timezone(&Utc);
        let slot_midday = evaluate_auto_update_window("America/Chicago", 4, hub, 15, midday_utc);
        assert!(!slot_midday.in_window);

        // Spring Forward DST day in America/Chicago (2026-03-08 skips 02:00..02:59 -> 03:00 CDT):
        // auto_update_hour=2 with jitter=0 still triggers at 03:00 CDT!
        let spring_utc = DateTime::parse_from_rfc3339("2026-03-08T03:00:00-05:00")
            .unwrap()
            .with_timezone(&Utc);
        let slot_dst = evaluate_auto_update_window("America/Chicago", 2, hub, 0, spring_utc);
        assert_eq!(slot_dst.local_date, "2026-03-08");
        assert!(slot_dst.in_window);

        // Late hour clamping: hour=23 + large jitter never overflows past 23:55
        assert!(auto_update_target_minute_of_day(23, hub, 120) <= 23 * 60 + 55);
    }

    #[test]
    fn validate_loopback_health_url_allows_loopback_and_rejects_remote_or_malformed() {
        assert!(validate_loopback_health_url("http://127.0.0.1:7780/health").is_ok());
        assert!(validate_loopback_health_url("http://localhost:7780/health").is_ok());
        assert!(validate_loopback_health_url("http://[::1]:7780/health").is_ok());
        assert!(validate_loopback_health_url("https://127.0.0.1:8443/health").is_ok());

        for bad in [
            "",
            "http://example.com/health",
            "http://198.51.100.1:7780/health",
            "file:///etc/passwd",
            "http://127.0.0.1:7780/health\n;id",
            "http://127.0.0.1:7780/health;id",
        ] {
            if bad.contains(";id") && !bad.contains('\n') {
                // semicolon in URL path is valid URI syntax, still strictly loopback, no shell interp
                assert!(validate_loopback_health_url(bad).is_ok());
            } else {
                assert!(
                    validate_loopback_health_url(bad).is_err(),
                    "expected validate_loopback_health_url({bad:?}) to fail"
                );
            }
        }
    }

    #[tokio::test]
    async fn retry_txtbsy_recovers_transient_busy_and_does_not_retry_other_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Two transient ETXTBSY errors followed by Ok -> succeeds on attempt 3
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = calls.clone();
        let res = retry_txtbsy(Path::new("/tmp/fake-tau"), 5, Duration::from_millis(1), move || {
            let calls = calls_ref.clone();
            async move {
                let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
                if n < 3 {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::ExecutableFileBusy,
                        "Text file busy",
                    ))
                } else {
                    Ok("tau 0.6.6")
                }
            }
        })
        .await;
        assert_eq!(res.unwrap(), "tau 0.6.6");
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // 2. Non-ETXTBSY error fails immediately on attempt 1 without retrying
        let perm_calls = Arc::new(AtomicUsize::new(0));
        let perm_ref = perm_calls.clone();
        let err = retry_txtbsy(Path::new("/tmp/fake-tau"), 5, Duration::from_millis(1), move || {
            let perm_calls = perm_ref.clone();
            async move {
                perm_calls.fetch_add(1, Ordering::SeqCst);
                Err::<(), _>(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "permission denied",
                ))
            }
        })
        .await
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(perm_calls.load(Ordering::SeqCst), 1);

        // 3. Classification: exhausted ETXTBSY stays transient (never pins release tag),
        //    whereas non-ETXTBSY spawn errors are permanent Verification failures.
        let txtbsy_err = map_staged_exec_error(
            Path::new("/tmp/fake-tau"),
            "--version",
            std::io::Error::new(std::io::ErrorKind::ExecutableFileBusy, "Text file busy"),
        );
        assert!(
            !is_verification_failure(&txtbsy_err),
            "transient ETXTBSY must not be classified as a pinned verification failure"
        );
        let bad_bin_err = map_staged_exec_error(
            Path::new("/tmp/fake-tau"),
            "--version",
            std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied"),
        );
        assert!(
            is_verification_failure(&bad_bin_err),
            "non-ETXTBSY exec failures must remain pinned verification failures"
        );

        // 4. Synchronous spawn retry helper recovers transient ETXTBSY and skips other errors
        let mut spawn_attempts = 0usize;
        let spawned = spawn_retrying_txtbsy_with(5, Duration::from_millis(1), || {
            spawn_attempts += 1;
            if spawn_attempts < 3 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::ExecutableFileBusy,
                    "Text file busy",
                ))
            } else {
                Ok("spawned")
            }
        })
        .await;
        assert_eq!(spawned.unwrap(), "spawned");
        assert_eq!(spawn_attempts, 3);

        let mut non_busy_attempts = 0usize;
        let non_busy_err = spawn_retrying_txtbsy_with(5, Duration::from_millis(1), || {
            non_busy_attempts += 1;
            Err::<(), _>(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not found",
            ))
        })
        .await
        .unwrap_err();
        assert_eq!(non_busy_err.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(non_busy_attempts, 1);
    }

    #[test]
    fn migrate_legacy_profile_keys_moves_solveit_backend_and_preserves_comments() {
        let raw = "\
# Top comment
[hub]
name = \"test\"

[profiles.main]
workspace = \"/tmp/ws\"
# keep this comment
solveit_backend = \"agy_claude_sonnet\" # inline comment
primary_backend = \"agy_neon_low\"

[profiles.main.permissions]
mode = \"orchestrator\"
";
        let migrated = migrate_legacy_profile_keys_in_toml(raw)
            .expect("migration succeeds")
            .expect("should report change");
        assert!(migrated.contains("# Top comment"));
        assert!(migrated.contains("# keep this comment"));
        assert!(migrated.contains("browser_backend = \"agy_claude_sonnet\" # inline comment"));
        assert!(!migrated.contains("solveit_backend"));
        assert!(migrated.contains("[profiles.main.permissions]"));
        // Second pass is idempotent no-op.
        assert_eq!(
            migrate_legacy_profile_keys_in_toml(&migrated).unwrap(),
            None
        );
    }

    #[test]
    fn migrate_legacy_profile_keys_drops_legacy_when_browser_backend_present() {
        let raw = "\
[profiles.main]
browser_backend = \"claude_pro\"
solveit_backend = \"agy_claude_sonnet\"
primary_backend = \"agy_neon_low\"

[profiles.other]
\"solveit_backend\" = \"codex\"
";
        let migrated = migrate_legacy_profile_keys_in_toml(raw)
            .expect("migration succeeds")
            .expect("should report change");
        assert!(migrated.contains("browser_backend = \"claude_pro\""));
        assert!(!migrated.contains("solveit_backend"));
        assert!(migrated.contains("browser_backend = \"codex\""));
        assert_eq!(
            migrate_legacy_profile_keys_in_toml(&migrated).unwrap(),
            None
        );
    }

    #[test]
    fn migrate_legacy_profile_keys_noop_when_absent_and_writes_backup_when_changed() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_path = tmp.path().join("config.toml");
        let clean = "[profiles.main]\nbrowser_backend = \"claude_pro\"\n";
        fs::write(&cfg_path, clean).unwrap();
        assert!(!migrate_legacy_profile_keys(&cfg_path).unwrap());
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), clean);

        let legacy = "[profiles.main]\n# note\nsolveit_backend = \"claude_pro\"\n";
        fs::write(&cfg_path, legacy).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&cfg_path, fs::Permissions::from_mode(0o600)).unwrap();
        }
        assert!(migrate_legacy_profile_keys(&cfg_path).unwrap());
        let after = fs::read_to_string(&cfg_path).unwrap();
        assert!(after.contains("browser_backend = \"claude_pro\""));
        assert!(!after.contains("solveit_backend"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let backups: Vec<_> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".bak."))
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(fs::read_to_string(backups[0].path()).unwrap(), legacy);
    }

    #[test]
    fn migrate_legacy_profile_keys_ignores_triple_quotes_in_literals_and_comments() {
        let raw = "\
[hub]
note = '\"\"\"'
name = \"test\" # \"\"\"
quoted = \"contains \\\"\\\"\\\" inside\" # '''

[profiles.main]
solveit_backend = \"claude_pro\"
";
        let migrated = migrate_legacy_profile_keys_in_toml(raw)
            .expect("migration succeeds")
            .expect("should migrate despite triple quotes in literal/comment/basic string");
        assert!(migrated.contains("browser_backend = \"claude_pro\""));
        assert!(!migrated.contains("solveit_backend"));
        assert!(migrated.contains("note = '\"\"\"'"));
        assert!(migrated.contains("name = \"test\" # \"\"\""));

        // Real multiline string spanning lines must still mask fake headers inside it.
        let masked = "\
[hub]
desc = \"\"\"
[profiles.fake]
solveit_backend = \"ignore_me\"
\"\"\"

[profiles.real]
solveit_backend = \"claude_pro\"
";
        let migrated_masked = migrate_legacy_profile_keys_in_toml(masked)
            .expect("migration succeeds")
            .expect("should migrate real profile only");
        assert!(migrated_masked.contains("[profiles.fake]\nsolveit_backend = \"ignore_me\""));
        assert!(migrated_masked.contains("[profiles.real]\nbrowser_backend = \"claude_pro\""));
    }

    #[cfg(unix)]
    #[test]
    fn migrate_legacy_profile_keys_preserves_symlink_target() {
        let tmp = tempfile::tempdir().unwrap();
        let dotfiles_dir = tmp.path().join("dotfiles");
        let cfg_dir = tmp.path().join("config");
        fs::create_dir_all(&dotfiles_dir).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();
        let real_cfg = dotfiles_dir.join("config.toml");
        let link_cfg = cfg_dir.join("config.toml");
        let legacy = "[profiles.main]\nsolveit_backend = \"claude_pro\"\n";
        fs::write(&real_cfg, legacy).unwrap();
        std::os::unix::fs::symlink(&real_cfg, &link_cfg).unwrap();

        assert!(migrate_legacy_profile_keys(&link_cfg).unwrap());
        assert!(
            fs::symlink_metadata(&link_cfg)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlinked config path must remain a symlink"
        );
        assert!(fs::read_to_string(&real_cfg)
            .unwrap()
            .contains("browser_backend = \"claude_pro\""));
        let dotfile_backups: Vec<_> = fs::read_dir(&dotfiles_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".bak."))
            .collect();
        assert_eq!(dotfile_backups.len(), 1);
    }

    #[test]
    fn is_downgrade_version_handles_tau_prefix_and_v_prefix() {
        assert!(is_downgrade_version("0.6.7", "tau 0.6.6"));
        assert!(is_downgrade_version("0.6.7", "v0.6.6"));
        assert!(!is_downgrade_version("0.6.6", "tau 0.6.7"));
        assert!(!is_downgrade_version("0.6.6", "tau 0.6.6"));
        assert!(!is_downgrade_version("0.6.6", "tau unknown"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn restore_from_prev_binary_and_rollback_service_work_hermetically() {
        use std::os::unix::fs::PermissionsExt;

        struct FakeSvc {
            active: bool,
            restarts: std::sync::Mutex<Vec<bool>>,
        }
        #[async_trait]
        impl ServiceManager for FakeSvc {
            fn describe(&self) -> String {
                "fake:tau".to_string()
            }
            async fn is_active(&self) -> Result<bool> {
                Ok(self.active)
            }
            async fn restart(&self, detach: bool) -> Result<()> {
                self.restarts.lock().unwrap().push(detach);
                Ok(())
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let install_path = tmp.path().join("tau");
        let prev_path = tmp.path().join(".tau.prev");

        let write_exec = |p: &Path, body: &str| {
            fs::write(p, body).unwrap();
            fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
        };

        write_exec(&install_path, "#!/bin/sh\necho 'tau 0.7.2'\n");

        // 1. Missing .tau.prev -> error, live binary untouched.
        let err = restore_from_prev_binary(&install_path).await.unwrap_err();
        assert!(format!("{err:#}").contains("not found"), "{err:#}");
        assert!(fs::read_to_string(&install_path).unwrap().contains("0.7.2"));

        // 2. Broken / non-tau .tau.prev -> rejected before touching live binary.
        write_exec(&prev_path, "#!/bin/sh\necho 'not-tau 1.0'\n");
        let err = restore_from_prev_binary(&install_path).await.unwrap_err();
        assert!(format!("{err:#}").contains("unexpected output"), "{err:#}");
        assert!(fs::read_to_string(&install_path).unwrap().contains("0.7.2"));

        // 3. Symlink .tau.prev -> rejected before touching live binary.
        let outside = tmp.path().join("outside-bin");
        write_exec(&outside, "#!/bin/sh\necho 'tau 0.6.8'\n");
        fs::remove_file(&prev_path).unwrap();
        std::os::unix::fs::symlink(&outside, &prev_path).unwrap();
        let err = restore_from_prev_binary(&install_path).await.unwrap_err();
        assert!(format!("{err:#}").contains("symlinked"), "{err:#}");
        assert!(fs::read_to_string(&install_path).unwrap().contains("0.7.2"));

        // 4. Valid regular .tau.prev -> probes version, restores atomically, schedules detached restart.
        fs::remove_file(&prev_path).unwrap();
        write_exec(&prev_path, "#!/bin/sh\necho 'tau 0.6.8'\n");

        let svc = FakeSvc {
            active: true,
            restarts: std::sync::Mutex::new(Vec::new()),
        };
        let opts = RollbackOptions {
            config_path: tmp.path().join("missing-config.toml"),
            install_path: Some(install_path.clone()),
            no_restart: false,
            detach_restart: true,
            no_auto_detach: true,
            service: None,
        };
        let outcome = run_rollback_with_service(&opts, "0.7.2", &svc)
            .await
            .unwrap();
        assert_eq!(outcome.restored_version, "tau 0.6.8");
        assert!(outcome.restored_sha256.is_some());
        assert_eq!(*svc.restarts.lock().unwrap(), vec![true]);
        assert!(
            fs::read_to_string(&install_path)
                .unwrap()
                .contains("0.6.8"),
            "live binary must now contain restored .tau.prev"
        );
    }

    #[test]
    fn linux_systemd_user_env_derives_runtime_dir_and_dbus_when_unset() {
        let tmp = tempfile::TempDir::new().unwrap();
        let uid_dir = tmp.path().join("1001");
        fs::create_dir_all(&uid_dir).unwrap();
        let bus_file = uid_dir.join("bus");
        fs::write(&bus_file, "").unwrap();

        // Both unset -> derives both.
        let derived = resolve_linux_systemd_user_env_in("1001", tmp.path(), None, Some(""));
        assert_eq!(
            derived,
            vec![
                ("XDG_RUNTIME_DIR", uid_dir.display().to_string()),
                (
                    "DBUS_SESSION_BUS_ADDRESS",
                    format!("unix:path={}", bus_file.display())
                ),
            ]
        );

        // Existing values are preserved (not overridden).
        let already_set = resolve_linux_systemd_user_env_in(
            "1001",
            tmp.path(),
            Some("/run/user/1001"),
            Some("unix:path=/run/user/1001/bus"),
        );
        assert!(already_set.is_empty());

        // Missing runtime dir or invalid uid -> emits nothing.
        assert!(resolve_linux_systemd_user_env_in("9999", tmp.path(), None, None).is_empty());
        assert!(resolve_linux_systemd_user_env_in("../root", tmp.path(), None, None).is_empty());
    }
}
