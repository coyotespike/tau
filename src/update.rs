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
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::process::Command as TokioCommand;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::expand_tilde;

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
    let expected = validate_sha256_hex(expected_hex)?;
    let actual = validate_sha256_hex(actual_hex)?;
    if !bool::from(expected.as_bytes().ct_eq(actual.as_bytes())) {
        bail!(
            "SHA-256 verification failed for '{label}': expected {expected}, got {actual}"
        );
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
        bail!("checksum manifest is empty");
    }

    for line in &active_lines {
        // BSD format: SHA256 (filename) = <hex>
        if let Some(rest) = line.strip_prefix("SHA256 (") {
            if let Some((fname, right)) = rest.split_once(") = ") {
                if filename_matches_asset(fname.trim(), asset_name) {
                    return validate_sha256_hex(right.trim());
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
                    .with_context(|| format!("malformed SHA-256 entry for '{asset_name}'"));
            }
        }
    }

    // Bare 64-hex format (allowed ONLY when the manifest is a single digest line with no filename)
    if active_lines.len() == 1 && !active_lines[0].contains(char::is_whitespace) {
        return validate_sha256_hex(active_lines[0])
            .with_context(|| format!("invalid bare SHA-256 digest for '{asset_name}'"));
    }

    bail!("no SHA-256 checksum entry found for asset '{asset_name}'")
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
        bail!(
            "tar extraction failed for {} (status {}): {}",
            archive_path.display(),
            out.status,
            stderr.trim()
        );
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

    bail!(
        "archive {} extracted cleanly but contained no regular 'tau' binary",
        archive_path.display()
    )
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

async fn verify_staged_binary(
    staging: &Path,
    config_path: &Path,
    skip_config_check: bool,
) -> Result<String> {
    let ver_out = TokioCommand::new(staging)
        .arg("--version")
        .output()
        .await
        .with_context(|| format!("failed to execute staged binary {} --version", staging.display()))?;
    if !ver_out.status.success() {
        let stderr = String::from_utf8_lossy(&ver_out.stderr);
        bail!(
            "staged binary --version check failed (status {}): {}",
            ver_out.status,
            stderr.trim()
        );
    }
    let version_line = String::from_utf8_lossy(&ver_out.stdout).trim().to_string();
    if !version_line.starts_with("tau ") {
        bail!(
            "staged binary --version returned unexpected output (expected 'tau ...', got '{version_line}')"
        );
    }

    if !skip_config_check && config_path.is_file() {
        let cfg_out = TokioCommand::new(staging)
            .arg("--config")
            .arg(config_path)
            .arg("check-config")
            .output()
            .await
            .with_context(|| {
                format!(
                    "failed to execute staged binary {} check-config",
                    staging.display()
                )
            })?;
        if !cfg_out.status.success() {
            let stderr = String::from_utf8_lossy(&cfg_out.stderr);
            let stdout = String::from_utf8_lossy(&cfg_out.stdout);
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().to_string()
            };
            bail!(
                "staged binary check-config failed against {} (status {}): {}",
                config_path.display(),
                cfg_out.status,
                detail
            );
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

#[cfg(target_os = "macos")]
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

#[cfg(unix)]
fn spawn_detached_shell(script: &str, arg1: &str) -> Result<()> {
    use std::os::unix::process::CommandExt;

    let mut cmd = StdCommand::new("/bin/sh");
    cmd.arg("-c")
        .arg(script)
        .arg("_")
        .arg(arg1)
        .stdin(Stdio::null())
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
            let out = TokioCommand::new("systemctl")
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
                spawn_detached_shell(
                    r#"sleep 2; exec systemctl --user restart "$1""#,
                    &self.service_name,
                )?;
                return Ok(());
            }
            let out = TokioCommand::new("systemctl")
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
            let out = TokioCommand::new("systemctl")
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
            });
        }

        // Fail-closed SHA-256 verification: checksum asset is REQUIRED.
        let checksum_asset = select_checksum_asset(&release.assets, &selected_asset.name)
            .with_context(|| {
                format!(
                    "refusing to install: release '{}' has no checksum asset (expected '{}.sha256', 'SHA256SUMS', or 'SHA256SUMS.txt')",
                    release.tag_name, selected_asset.name
                )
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
                service.restart(true).await?;
                Some(append_drain(format!(
                    "scheduled detached restart for {} (2s delay)",
                    service.describe()
                )))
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
}
