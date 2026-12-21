//! Telegram `/update` chat command.
//!
//! Lets an allowlisted user update the running tau hub from chat without blocking the
//! Telegram surface:
//!
//! * `/update` — install from the configured source,
//! * `/update check` — report whether an update is available (never installs),
//! * `/update force` — reinstall even when already up to date.
//!
//! The source is never user-supplied (no arbitrary paths from chat). It is resolved from config:
//! `hub.update_source` (local checkout, built with `cargo build --release`) takes precedence,
//! then `TAU_UPDATE_REPO` / `hub.update_repo` (GitHub Releases, fail-closed SHA-256 verified).
//!
//! The install reuses [`crate::update::run_update_with_runtime`] with `no_restart`, so the chat
//! command can (1) reply with the result, (2) write a restart marker in the state dir, and only
//! then (3) schedule the service's detached restart. On the next daemon startup the matching
//! profile consumes the marker and announces `✅ tau back online` to the originating chat.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::config::{expand_tilde_str, ResolvedConfig};
use crate::jobs::JobManager;
use crate::telegram::TelegramClient;
use crate::update::{
    run_update_with_runtime, sha256_file, validate_github_repo, wait_for_active_jobs_to_drain,
    ActiveJobInfo, OsServiceManager, ServiceManager, UpdateOptions, UpdateOutcome, UpdateRuntime,
    UpdateStatus, DEFAULT_JOB_WAIT_POLL_INTERVAL,
};

/// File name of the post-restart marker, stored next to the state DB.
pub const MARKER_FILE_NAME: &str = "update-restart-marker.json";
/// Markers older than this are ignored (and deleted) on startup.
pub const MARKER_MAX_AGE: Duration = Duration::from_secs(15 * 60);
/// Number of trailing error lines (e.g. `cargo build` stderr) relayed to chat.
pub const ERROR_TAIL_LINES: usize = 20;
/// After a restart is scheduled, keep the update lock held this long so a second `/update`
/// cannot race the pending restart (the process normally exits within ~2s).
const RESTART_LOCK_HOLD: Duration = Duration::from_secs(60);
const SOURCE_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const SHORT_SHA_LEN: usize = 12;
const MAX_ERROR_CHARS: usize = 3000;

pub const USAGE: &str = "Usage: `/update` (install) · `/update check` (check only) · `/update force` (reinstall even if up to date) · `/update rollback` (owner-only restore `.tau.prev`)";
pub const BUSY_MSG: &str =
    "⏳ A tau update is already in progress — I'll report back here when it finishes.";
pub const NO_SOURCE_MSG: &str = "no update source configured: set `hub.update_source = \"/path/to/tau\"` (build from a local checkout) or `hub.update_repo = \"owner/repo\"` / `TAU_UPDATE_REPO` (GitHub Releases) in config.toml";

// ---------------------------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatUpdateMode {
    Install,
    Check,
    Force,
}

/// Parse the `/update` argument string. Only the fixed keywords are accepted; anything else
/// (including paths, repos, or versions) is rejected so chat can never pick the update source.
pub fn parse_update_args(arg: &str) -> std::result::Result<ChatUpdateMode, String> {
    let mut tokens = arg.split_whitespace();
    let first = tokens.next();
    if tokens.next().is_some() {
        return Err(format!("⚠️ `/update` takes at most one option.\n{USAGE}"));
    }
    let Some(first) = first else {
        return Ok(ChatUpdateMode::Install);
    };
    match first.trim_start_matches("--").to_ascii_lowercase().as_str() {
        "check" => Ok(ChatUpdateMode::Check),
        "force" => Ok(ChatUpdateMode::Force),
        _ => {
            let shown: String = first
                .chars()
                .filter(|c| !matches!(c, '`' | '*' | '_' | '[' | ']'))
                .take(40)
                .collect();
            Err(format!(
                "⚠️ Unknown `/update` option `{shown}`. Custom paths or sources are not accepted from chat — configure `hub.update_source` or `hub.update_repo` instead.\n{USAGE}"
            ))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Source resolution
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatUpdateSource {
    /// Build from a local source checkout (`hub.update_source`).
    LocalSource(PathBuf),
    /// Download from GitHub Releases (`TAU_UPDATE_REPO` / `hub.update_repo`).
    GitHub(String),
}

impl ChatUpdateSource {
    pub fn describe(&self) -> String {
        match self {
            Self::LocalSource(dir) => format!("source `{}`", dir.display()),
            Self::GitHub(repo) => format!("GitHub Releases `{repo}`"),
        }
    }
}

fn non_empty(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

/// Validate a configured `hub.update_source`: absolute (after `~` expansion), an existing
/// directory, and containing a `Cargo.toml`.
pub fn validate_update_source_dir(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    let dir = expand_tilde_str(trimmed)?;
    if !dir.is_absolute() {
        bail!("hub.update_source must be an absolute path (got '{trimmed}')");
    }
    if !dir.is_dir() {
        bail!(
            "hub.update_source directory does not exist: {}",
            dir.display()
        );
    }
    if !dir.join("Cargo.toml").is_file() {
        bail!(
            "hub.update_source {} has no Cargo.toml (expected a tau source checkout)",
            dir.display()
        );
    }
    Ok(dir)
}

/// Resolve where `/update` installs from: `hub.update_source` (from-source build) first, else
/// `TAU_UPDATE_REPO` / `hub.update_repo` (GitHub Releases; env wins, matching `tau update`),
/// else a clear "no update source configured" error.
pub fn resolve_update_source(
    update_source: Option<&str>,
    update_repo: Option<&str>,
    env_repo: Option<&str>,
) -> Result<ChatUpdateSource> {
    if let Some(src) = non_empty(update_source) {
        return Ok(ChatUpdateSource::LocalSource(validate_update_source_dir(
            src,
        )?));
    }
    if let Some(repo) = non_empty(env_repo).or_else(|| non_empty(update_repo)) {
        validate_github_repo(repo)?;
        return Ok(ChatUpdateSource::GitHub(repo.to_string()));
    }
    bail!(NO_SOURCE_MSG)
}

/// Build the `tau update` options for a chat request. The restart is always handled by the chat
/// flow itself (detached, after the marker is written), so `no_restart` is always set here.
pub fn build_update_options(
    mode: ChatUpdateMode,
    source: &ChatUpdateSource,
    config_path: &Path,
) -> UpdateOptions {
    let mut opts = UpdateOptions::default_with_config(config_path.to_path_buf());
    match source {
        ChatUpdateSource::LocalSource(dir) => opts.from_source = Some(dir.clone()),
        ChatUpdateSource::GitHub(repo) => opts.repo = Some(repo.clone()),
    }
    opts.check = mode == ChatUpdateMode::Check;
    opts.force = mode == ChatUpdateMode::Force;
    opts.no_restart = true;
    opts.no_auto_detach = true;
    opts
}

// ---------------------------------------------------------------------------------------------
// Concurrency guard
// ---------------------------------------------------------------------------------------------

/// Non-blocking single-flight lock: a second `/update` while one runs gets a friendly reply.
#[derive(Debug, Default)]
pub struct UpdateLock {
    busy: AtomicBool,
}

impl UpdateLock {
    pub const fn new() -> Self {
        Self {
            busy: AtomicBool::new(false),
        }
    }

    /// Acquire the lock, or `None` if an update is already running.
    pub fn try_acquire(&self) -> Option<UpdateLockGuard<'_>> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| UpdateLockGuard { lock: self })
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }
}

/// RAII guard; releases the lock on drop (including on panic unwind).
#[derive(Debug)]
pub struct UpdateLockGuard<'a> {
    lock: &'a UpdateLock,
}

impl Drop for UpdateLockGuard<'_> {
    fn drop(&mut self) {
        self.lock.busy.store(false, Ordering::Release);
    }
}

/// Process-wide lock shared by every profile (all profiles share one binary).
pub static CHAT_UPDATE_LOCK: UpdateLock = UpdateLock::new();

// ---------------------------------------------------------------------------------------------
// Daemon config path (needed for the staged binary's pre-swap `check-config`)
// ---------------------------------------------------------------------------------------------

static DAEMON_CONFIG_PATH: OnceLock<PathBuf> = OnceLock::new();
const DEFAULT_CONFIG_PATH: &str = "~/.config/tau/config.toml";

/// Record the `--config` path the daemon was started with.
pub fn set_daemon_config_path(path: PathBuf) {
    let _ = DAEMON_CONFIG_PATH.set(path);
}

pub fn daemon_config_path() -> PathBuf {
    DAEMON_CONFIG_PATH
        .get()
        .cloned()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CONFIG_PATH))
}

// ---------------------------------------------------------------------------------------------
// Restart marker
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestartMarker {
    /// Profile whose bot should announce the restart.
    pub profile: String,
    pub chat_id: i64,
    #[serde(default)]
    pub thread_id: Option<i64>,
    pub old_version: String,
    #[serde(default)]
    pub new_version: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    /// Unix seconds.
    pub created_at: u64,
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Marker location: the state dir (parent of `hub.state_db`).
pub fn marker_path(state_db_path: &Path) -> PathBuf {
    state_db_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(MARKER_FILE_NAME)
}

/// Atomically write the marker (`0600` on unix).
pub fn write_marker(path: &Path, marker: &RestartMarker) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let body = serde_json::to_vec_pretty(marker).context("failed to serialize restart marker")?;
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .with_context(|| format!("failed to create {}", tmp.display()))?;
        f.write_all(&body)
            .and_then(|_| f.sync_all())
            .with_context(|| format!("failed to write {}", tmp.display()))?;
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err)
            .with_context(|| format!("failed to move restart marker into {}", path.display()));
    }
    Ok(())
}

pub fn remove_marker(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// Consume the marker for `profile`, if present and fresh.
///
/// * missing → `None`
/// * unreadable / corrupt / stale (older than `max_age` or implausibly in the future) → deleted, `None`
/// * fresh but for another profile → left in place for that profile, `None`
/// * fresh and ours → deleted, `Some(marker)`
pub fn consume_marker(
    path: &Path,
    profile: &str,
    now_secs: u64,
    max_age: Duration,
) -> Option<RestartMarker> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
        Err(err) => {
            warn!(path = %path.display(), error = %err, "unreadable update restart marker; removing");
            remove_marker(path);
            return None;
        }
    };
    let marker: RestartMarker = match serde_json::from_str(&text) {
        Ok(m) => m,
        Err(err) => {
            warn!(path = %path.display(), error = %err, "corrupt update restart marker; removing");
            remove_marker(path);
            return None;
        }
    };
    let too_old = now_secs.saturating_sub(marker.created_at) > max_age.as_secs();
    let in_future = marker.created_at > now_secs.saturating_add(300);
    if too_old || in_future {
        info!(path = %path.display(), created_at = marker.created_at, "ignoring stale update restart marker");
        remove_marker(path);
        return None;
    }
    if marker.profile != profile {
        return None;
    }
    remove_marker(path);
    Some(marker)
}

pub fn short_sha(sha: &str) -> &str {
    let end = sha
        .char_indices()
        .nth(SHORT_SHA_LEN)
        .map(|(i, _)| i)
        .unwrap_or(sha.len());
    &sha[..end]
}

/// `"tau 0.1.0"` / `"v0.1.0"` → display form (`"0.1.0"` / `"v0.1.0"`).
pub fn display_version(raw: &str) -> String {
    let t = raw.trim();
    t.strip_prefix("tau ").unwrap_or(t).trim().to_string()
}

/// Announcement sent by the restarted daemon. Flags a SHA mismatch (e.g. a rollback).
pub fn format_back_online(
    running_version: &str,
    running_sha: Option<&str>,
    marker: &RestartMarker,
) -> String {
    let expected = marker.sha256.as_deref();
    match (running_sha, expected) {
        (Some(run), Some(exp)) if !run.eq_ignore_ascii_case(exp) => format!(
            "⚠️ tau back online: {running_version} ({}) — expected {} from the update; the new binary may not be the one running.",
            short_sha(run),
            short_sha(exp)
        ),
        (Some(sha), _) | (None, Some(sha)) => {
            format!("✅ tau back online: {running_version} ({})", short_sha(sha))
        }
        (None, None) => format!("✅ tau back online: {running_version}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Error formatting / secret scrubbing
// ---------------------------------------------------------------------------------------------

const SECRET_KEY_HINTS: &[&str] = &[
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "api-key",
    "access_key",
    "private_key",
    "authorization",
    "cookie",
];
const SECRET_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghs_",
    "ghu_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "sk-",
    "xoxb-",
    "xoxp-",
    "AKIA",
];
const REDACTED: &str = "[REDACTED]";

fn has_secret_hint(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SECRET_KEY_HINTS.iter().any(|h| lower.contains(h))
}

fn looks_like_telegram_token(word: &str) -> bool {
    let Some((id, rest)) = word.split_once(':') else {
        return false;
    };
    (6..=12).contains(&id.len())
        && id.chars().all(|c| c.is_ascii_digit())
        && rest.len() >= 30
        && rest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn scrub_word(word: &str) -> (String, bool) {
    let core = word.trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\'' | '(' | ')' | ',' | ';' | '<' | '>' | '[' | ']'
        )
    });
    if SECRET_PREFIXES
        .iter()
        .any(|p| core.starts_with(p) && core.len() >= p.len() + 8)
        || looks_like_telegram_token(core)
    {
        return (REDACTED.to_string(), false);
    }
    // URL userinfo: scheme://user:pass@host → scheme://[REDACTED]@host
    if let Some(scheme_end) = word.find("://") {
        let after = &word[scheme_end + 3..];
        if let Some(at) = after.rfind('@') {
            if !after[..at].contains('/') {
                return (
                    format!("{}://{REDACTED}@{}", &word[..scheme_end], &after[at + 1..]),
                    false,
                );
            }
        }
        return (word.to_string(), false);
    }
    // key=value / key:value with a secret-ish key
    for sep in ['=', ':'] {
        if let Some((k, v)) = word.split_once(sep) {
            if has_secret_hint(k) {
                if v.trim_matches('"').is_empty() {
                    // `token:` / `password=` followed by the value as the next word
                    return (word.to_string(), true);
                }
                return (format!("{k}{sep}{REDACTED}"), false);
            }
        }
    }
    (word.to_string(), false)
}

fn scrub_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut redact_next = false;
    for piece in line.split_inclusive(char::is_whitespace) {
        let word = piece.trim_end_matches(char::is_whitespace);
        let ws = &piece[word.len()..];
        if word.is_empty() {
            out.push_str(ws);
            continue;
        }
        let lower = word.to_ascii_lowercase();
        if matches!(lower.as_str(), "bearer" | "basic") {
            // Auth scheme keyword: keep it, redact the credential that follows.
            out.push_str(word);
            out.push_str(ws);
            redact_next = true;
            continue;
        }
        if redact_next {
            out.push_str(REDACTED);
            out.push_str(ws);
            redact_next = false;
            continue;
        }
        let (scrubbed, next) = scrub_word(word);
        out.push_str(&scrubbed);
        out.push_str(ws);
        redact_next = next;
    }
    out
}

/// Remove secrets from text bound for chat: exact `known` secret values (≥ 8 chars), common
/// token formats, `key=value` pairs with secret-ish keys, bearer credentials, and URL userinfo.
pub fn scrub_secrets(text: &str, known: &[String]) -> String {
    let mut out = text.to_string();
    for secret in known {
        let s = secret.trim();
        if s.len() >= 8 {
            out = out.replace(s, REDACTED);
        }
    }
    out.lines().map(scrub_line).collect::<Vec<_>>().join("\n")
}

/// Keep only the last `n` non-empty-trailing lines, noting how many were omitted.
pub fn tail_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.trim_end().lines().collect();
    if lines.len() <= n {
        return lines.join("\n");
    }
    let omitted = lines.len() - n;
    format!(
        "… ({omitted} earlier lines omitted)\n{}",
        lines[omitted..].join("\n")
    )
}

/// Chat-ready error report: full anyhow chain, secrets scrubbed, last ~20 lines, size-capped.
pub fn format_update_error(
    source: &ChatUpdateSource,
    err: &anyhow::Error,
    known: &[String],
) -> String {
    let full = format!("{err:#}");
    let mut body = tail_lines(&scrub_secrets(&full, known), ERROR_TAIL_LINES).replace("```", "'''");
    if body.chars().count() > MAX_ERROR_CHARS {
        let skip = body.chars().count() - MAX_ERROR_CHARS;
        body = format!("…{}", body.chars().skip(skip).collect::<String>());
    }
    format!(
        "❌ tau update from {} failed — the running binary was not changed.\n```\n{body}\n```",
        source.describe()
    )
}

// ---------------------------------------------------------------------------------------------
// Update flow
// ---------------------------------------------------------------------------------------------

/// Where chat-facing progress / result messages go.
#[async_trait]
pub trait UpdateNotifier: Send + Sync {
    async fn notify(&self, text: &str);
}

/// [`UpdateNotifier`] that replies in the originating Telegram chat/topic.
pub struct TelegramNotifier {
    pub tg: Arc<TelegramClient>,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
}

#[async_trait]
impl UpdateNotifier for TelegramNotifier {
    async fn notify(&self, text: &str) {
        if let Err(err) = self
            .tg
            .send_message_in_thread(self.chat_id, text, true, None, self.thread_id)
            .await
        {
            warn!(chat_id = self.chat_id, error = %err, "failed to send /update reply");
        }
    }
}

/// Parse `/update` arguments with optional `--no-wait-jobs` flag (returns `(mode, no_wait_jobs)`).
pub fn parse_update_args_with_flags(arg: &str) -> std::result::Result<(ChatUpdateMode, bool), String> {
    let mut no_wait_jobs = false;
    let mut mode: Option<ChatUpdateMode> = None;
    for raw in arg.split_whitespace() {
        let lower = raw.to_ascii_lowercase();
        if lower == "--no-wait-jobs" || lower == "no-wait-jobs" {
            no_wait_jobs = true;
            continue;
        }
        let parsed = parse_update_args(raw)?;
        if mode.is_some() {
            return Err(format!("⚠️ `/update` takes at most one mode option.\n{USAGE}"));
        }
        mode = Some(parsed);
    }
    Ok((mode.unwrap_or(ChatUpdateMode::Install), no_wait_jobs))
}

#[derive(Debug, Clone)]
pub struct ChatUpdateRequest {
    pub profile: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub mode: ChatUpdateMode,
    pub source: ChatUpdateSource,
    pub config_path: PathBuf,
    pub marker_path: PathBuf,
    /// Exact secret values to scrub from error output.
    pub secrets: Vec<String>,
    /// Skip waiting for active background jobs before restarting.
    pub no_wait_jobs: bool,
    /// Maximum time to wait for active background jobs before restarting anyway.
    pub wait_jobs_timeout: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatUpdateEnd {
    /// A detached service restart was scheduled; the process should exit within seconds.
    RestartScheduled,
    /// Nothing left pending (check-only, up to date, error, or no restart possible).
    Finished,
}

/// Best-effort read-only probe of a local source checkout for `/update check`.
pub async fn check_local_source(dir: &Path, running_version: &str) -> String {
    let manifest_version = tokio::fs::read_to_string(dir.join("Cargo.toml"))
        .await
        .ok()
        .and_then(|t| toml::from_str::<toml::Value>(&t).ok())
        .and_then(|v| {
            v.get("package")
                .and_then(|p| p.get("version"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        });

    async fn git(dir: &Path, args: &[&str]) -> Option<String> {
        let fut = tokio::process::Command::new("git")
            .arg("--no-optional-locks")
            .arg("-C")
            .arg(dir)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output();
        match tokio::time::timeout(SOURCE_PROBE_TIMEOUT, fut).await {
            Ok(Ok(out)) if out.status.success() => {
                Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
            }
            _ => None,
        }
    }

    let head = git(dir, &["log", "-1", "--format=%h %s"]).await;
    let dirty = git(dir, &["status", "--porcelain"])
        .await
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count());

    let mut msg = format!("🔎 **tau update check** — source `{}`\n", dir.display());
    msg.push_str(&format!("• running: {running_version}\n"));
    match manifest_version {
        Some(ref v) if v == running_version => {
            msg.push_str(&format!("• source Cargo.toml: {v} (same version)\n"))
        }
        Some(ref v) => msg.push_str(&format!("• source Cargo.toml: {v}\n")),
        None => msg.push_str("• source Cargo.toml: version unknown\n"),
    }
    if let Some(head) = head {
        let head: String = head.chars().take(80).collect();
        msg.push_str(&format!("• git HEAD: `{head}`\n"));
    }
    match dirty {
        Some(0) => msg.push_str("• working tree: clean\n"),
        Some(n) => msg.push_str(&format!("• working tree: {n} uncommitted change(s)\n")),
        None => {}
    }
    msg.push_str("Send `/update` to rebuild and install from this checkout.");
    msg
}

fn format_install_summary(outcome: &UpdateOutcome) -> String {
    let new_version = outcome
        .target_version
        .as_deref()
        .map(display_version)
        .unwrap_or_else(|| "unknown".to_string());
    let mut msg = format!(
        "✅ **tau updated**: {} → {new_version}\n• source: `{}`\n",
        display_version(&outcome.current_version),
        outcome.source_desc
    );
    if let Some(ref sha) = outcome.sha256 {
        msg.push_str(&format!("• sha256: `{}`\n", short_sha(sha)));
    }
    match outcome.backup_path {
        Some(ref b) => msg.push_str(&format!("• backup: `{}`\n", b.display())),
        None => msg.push_str("• backup: none (no previous binary)\n"),
    }
    msg
}

/// Resolve the SHA-256 of the actual installed binary for `RestartMarker` verification.
/// Prefers `outcome.installed_sha256`, then hashing `outcome.install_path` on disk, and only
/// falls back to `outcome.sha256` (which may be a `.tar.gz` archive hash) when neither exists.
pub fn resolve_installed_binary_sha256(outcome: &UpdateOutcome) -> Option<String> {
    outcome
        .installed_sha256
        .clone()
        .or_else(|| {
            outcome
                .install_path
                .as_deref()
                .and_then(|p| sha256_file(p).ok())
        })
        .or_else(|| outcome.sha256.clone())
}

/// After a successful install: wait for active jobs to drain (if configured), reply with the
/// result, write the restart marker, and only then schedule the detached restart.
pub async fn finish_after_install(
    req: &ChatUpdateRequest,
    outcome: &UpdateOutcome,
    service: &dyn ServiceManager,
    notifier: &dyn UpdateNotifier,
) -> ChatUpdateEnd {
    finish_after_install_with_probe(
        req,
        outcome,
        service,
        notifier,
        None::<fn() -> std::future::Ready<Result<Vec<ActiveJobInfo>>>>,
        DEFAULT_JOB_WAIT_POLL_INTERVAL,
    )
    .await
}

pub async fn finish_after_install_with_probe<F, Fut>(
    req: &ChatUpdateRequest,
    outcome: &UpdateOutcome,
    service: &dyn ServiceManager,
    notifier: &dyn UpdateNotifier,
    active_jobs_probe: Option<F>,
    poll_interval: Duration,
) -> ChatUpdateEnd
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<ActiveJobInfo>>>,
{
    let summary = format_install_summary(outcome);
    let active = match service.is_active().await {
        Ok(a) => a,
        Err(err) => {
            warn!(error = %err, "could not query service state after /update install");
            false
        }
    };
    if !active {
        notifier
            .notify(&format!(
                "{summary}ℹ️ Service `{}` is not active, so tau was not restarted — restart it manually to load the new binary.",
                service.describe()
            ))
            .await;
        return ChatUpdateEnd::Finished;
    }

    if !req.no_wait_jobs {
        if let Some(probe) = active_jobs_probe {
            let self_job_id = std::env::var(crate::jobs::JOB_ID_ENV)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let _ = wait_for_active_jobs_to_drain(
                req.wait_jobs_timeout,
                poll_interval,
                self_job_id.as_deref(),
                probe,
                |msg| async move {
                    notifier.notify(&msg).await;
                },
            )
            .await;
        }
    }

    let marker = RestartMarker {
        profile: req.profile.clone(),
        chat_id: req.chat_id,
        thread_id: req.thread_id,
        old_version: display_version(&outcome.current_version),
        new_version: outcome.target_version.as_deref().map(display_version),
        sha256: resolve_installed_binary_sha256(outcome),
        created_at: unix_now(),
    };
    let marker_note = match write_marker(&req.marker_path, &marker) {
        Ok(()) => String::new(),
        Err(err) => {
            warn!(error = %err, "failed to write update restart marker");
            "\n(couldn't write the restart marker, so there will be no back-online ping)"
                .to_string()
        }
    };

    notifier
        .notify(&format!(
            "{summary}🔄 Restarting `{}` in ~2s…{marker_note}",
            service.describe()
        ))
        .await;

    match service.restart(true).await {
        Ok(()) => {
            info!(service = %service.describe(), "/update scheduled detached restart");
            ChatUpdateEnd::RestartScheduled
        }
        Err(err) => {
            remove_marker(&req.marker_path);
            let detail = scrub_secrets(&format!("{err:#}"), &req.secrets);
            notifier
                .notify(&format!(
                    "⚠️ New binary installed, but scheduling the restart failed: `{detail}`. Restart `{}` manually.",
                    service.describe()
                ))
                .await;
            ChatUpdateEnd::Finished
        }
    }
}

/// Run the full `/update` flow (install / check / force) and report every outcome to chat.
pub async fn run_chat_update(
    req: &ChatUpdateRequest,
    runtime: &UpdateRuntime,
    service: &dyn ServiceManager,
    notifier: &dyn UpdateNotifier,
) -> ChatUpdateEnd {
    run_chat_update_with_jobs(req, runtime, service, notifier, None).await
}

pub async fn run_chat_update_with_jobs(
    req: &ChatUpdateRequest,
    runtime: &UpdateRuntime,
    service: &dyn ServiceManager,
    notifier: &dyn UpdateNotifier,
    jobs: Option<Arc<JobManager>>,
) -> ChatUpdateEnd {
    if let (ChatUpdateMode::Check, ChatUpdateSource::LocalSource(dir)) = (req.mode, &req.source) {
        let msg = check_local_source(dir, &runtime.current_version).await;
        notifier.notify(&msg).await;
        return ChatUpdateEnd::Finished;
    }

    let opts = build_update_options(req.mode, &req.source, &req.config_path);
    let outcome = match run_update_with_runtime(&opts, runtime, service).await {
        Ok(o) => o,
        Err(err) => {
            warn!(error = %err, "/update failed");
            notifier
                .notify(&format_update_error(&req.source, &err, &req.secrets))
                .await;
            return ChatUpdateEnd::Finished;
        }
    };

    let current = display_version(&outcome.current_version);
    let target = outcome
        .target_version
        .as_deref()
        .map(display_version)
        .unwrap_or_else(|| "unknown".to_string());
    match outcome.status {
        UpdateStatus::CheckUpdateAvailable => {
            notifier
                .notify(&format!(
                    "⬆️ Update available: {current} → {target} (`{}`). Send `/update` to install.",
                    outcome.source_desc
                ))
                .await;
            ChatUpdateEnd::Finished
        }
        UpdateStatus::CheckUpToDate | UpdateStatus::UpToDate => {
            notifier
                .notify(&format!(
                    "✅ tau is already up to date ({current}; latest {target} from `{}`). Use `/update force` to reinstall.",
                    outcome.source_desc
                ))
                .await;
            ChatUpdateEnd::Finished
        }
        UpdateStatus::Updated => match jobs {
            Some(jm) => {
                finish_after_install_with_probe(
                    req,
                    &outcome,
                    service,
                    notifier,
                    Some(|| {
                        let jm = Arc::clone(&jm);
                        async move { Ok(jm.active_jobs_info().await) }
                    }),
                    runtime.job_wait_poll_interval,
                )
                .await
            }
            None => finish_after_install(req, &outcome, service, notifier).await,
        },
    }
}

pub fn collect_known_secrets(cfg: &ResolvedConfig) -> Vec<String> {
    let mut secrets: Vec<String> = cfg.gateway_secrets.values().cloned().collect();
    for profile in cfg.raw.profiles.values() {
        if let Some(ref tg) = profile.telegram {
            if let Ok(v) = std::env::var(&tg.token_env) {
                if !v.trim().is_empty() {
                    secrets.push(v);
                }
            }
        }
    }
    for var in [
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
    ] {
        if let Ok(v) = std::env::var(var) {
            if !v.trim().is_empty() {
                secrets.push(v);
            }
        }
    }
    secrets
}

/// Telegram entry point for `/update [check|force] [--no-wait-jobs]`. Replies immediately and runs
/// the update in a spawned task so the chat surface stays responsive.
pub async fn handle_update_command(
    tg: Arc<TelegramClient>,
    cfg: Arc<ResolvedConfig>,
    jobs: Arc<JobManager>,
    profile: String,
    chat_id: i64,
    thread_id: Option<i64>,
    arg: &str,
) {
    let notifier = TelegramNotifier {
        tg,
        chat_id,
        thread_id,
    };

    let (mode, no_wait_jobs) = match parse_update_args_with_flags(arg) {
        Ok(m) => m,
        Err(msg) => {
            notifier.notify(&msg).await;
            return;
        }
    };

    let env_repo = std::env::var("TAU_UPDATE_REPO").ok();
    let source = match resolve_update_source(
        cfg.raw.hub.update_source.as_deref(),
        cfg.raw.hub.update_repo.as_deref(),
        env_repo.as_deref(),
    ) {
        Ok(s) => s,
        Err(err) => {
            notifier.notify(&format!("⚠️ Can't update: {err:#}")).await;
            return;
        }
    };

    let Some(guard) = CHAT_UPDATE_LOCK.try_acquire() else {
        notifier.notify(BUSY_MSG).await;
        return;
    };

    notifier
        .notify(&match mode {
            ChatUpdateMode::Check => {
                format!("🔎 Checking for tau updates from {}…", source.describe())
            }
            ChatUpdateMode::Install | ChatUpdateMode::Force => {
                format!("⏳ Updating tau from {}…", source.describe())
            }
        })
        .await;

    let req = ChatUpdateRequest {
        profile,
        chat_id,
        thread_id,
        mode,
        source,
        config_path: daemon_config_path(),
        marker_path: marker_path(&cfg.state_db_path),
        secrets: collect_known_secrets(&cfg),
        no_wait_jobs,
        wait_jobs_timeout: Duration::from_secs(cfg.raw.hub.update_job_wait_secs),
    };

    tokio::spawn(async move {
        let _guard = guard;
        let service = OsServiceManager::resolve(None, cfg.raw.hub.service_name.as_deref());
        let end = run_chat_update_with_jobs(
            &req,
            &UpdateRuntime::default(),
            &service,
            &notifier,
            Some(jobs),
        )
        .await;
        if end == ChatUpdateEnd::RestartScheduled {
            tokio::time::sleep(RESTART_LOCK_HOLD).await;
        }
    });
}

/// Startup hook: if a fresh restart marker for `profile` exists, announce that tau is back online
/// in the chat that issued `/update`, then delete the marker. Stale markers are dropped silently.
pub async fn announce_back_online(tg: &TelegramClient, state_db_path: &Path, profile: &str) {
    let path = marker_path(state_db_path);
    let profile_owned = profile.to_string();
    let consumed = tokio::task::spawn_blocking(move || {
        consume_marker(&path, &profile_owned, unix_now(), MARKER_MAX_AGE)
    })
    .await
    .ok()
    .flatten();
    let Some(marker) = consumed else {
        return;
    };

    let running_sha = tokio::task::spawn_blocking(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| sha256_file(&p).ok())
    })
    .await
    .ok()
    .flatten();
    let text = format_back_online(env!("CARGO_PKG_VERSION"), running_sha.as_deref(), &marker);
    if let Err(err) = tg
        .send_message_in_thread(marker.chat_id, &text, true, None, marker.thread_id)
        .await
    {
        warn!(profile, error = %err, "failed to send post-update back-online message");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // ---- arg parsing ----

    #[test]
    fn parse_args_accepts_keywords() {
        assert_eq!(parse_update_args(""), Ok(ChatUpdateMode::Install));
        assert_eq!(parse_update_args("   "), Ok(ChatUpdateMode::Install));
        assert_eq!(parse_update_args("check"), Ok(ChatUpdateMode::Check));
        assert_eq!(parse_update_args("CHECK"), Ok(ChatUpdateMode::Check));
        assert_eq!(parse_update_args("--check"), Ok(ChatUpdateMode::Check));
        assert_eq!(parse_update_args(" force "), Ok(ChatUpdateMode::Force));
        assert_eq!(parse_update_args("--force"), Ok(ChatUpdateMode::Force));
    }

    #[test]
    fn parse_args_rejects_paths_and_extras() {
        for bad in [
            "/tmp/evil",
            "~/src/tau",
            "owner/repo",
            "v1.2.3",
            "check force",
            "force /tmp/x",
            "--from-source",
        ] {
            let err = parse_update_args(bad).unwrap_err();
            assert!(err.contains("Usage"), "{bad}: {err}");
        }
        // Markdown-breaking characters from user input are not echoed back.
        let err = parse_update_args("`rm`*").unwrap_err();
        assert!(err.contains("`rm`."), "{err}");
    }

    // ---- source resolution ----

    fn fake_checkout() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"tau\"\nversion = \"9.9.9\"\n",
        )
        .unwrap();
        dir
    }

    #[test]
    fn source_dir_takes_precedence_over_repo() {
        let dir = fake_checkout();
        let src = resolve_update_source(
            Some(dir.path().to_str().unwrap()),
            Some("owner/tau"),
            Some("other/tau"),
        )
        .unwrap();
        assert_eq!(src, ChatUpdateSource::LocalSource(dir.path().to_path_buf()));
        assert!(src.describe().starts_with("source `"));
    }

    #[test]
    fn repo_resolution_env_then_config() {
        assert_eq!(
            resolve_update_source(None, Some("owner/tau"), Some("env/tau")).unwrap(),
            ChatUpdateSource::GitHub("env/tau".into())
        );
        assert_eq!(
            resolve_update_source(Some("  "), Some("owner/tau"), Some("")).unwrap(),
            ChatUpdateSource::GitHub("owner/tau".into())
        );
        assert!(resolve_update_source(None, Some("not a repo;rm"), None).is_err());
    }

    #[test]
    fn no_source_configured_is_a_clear_error() {
        let err = resolve_update_source(None, None, None).unwrap_err();
        assert!(format!("{err}").contains("no update source configured"));
        let err = resolve_update_source(Some(""), Some(" "), Some("")).unwrap_err();
        assert!(format!("{err}").contains("no update source configured"));
    }

    #[test]
    fn invalid_source_dir_errors_instead_of_falling_back() {
        let missing =
            resolve_update_source(Some("/definitely/not/here/tau"), Some("owner/tau"), None);
        assert!(format!("{}", missing.unwrap_err()).contains("does not exist"));
        assert!(validate_update_source_dir("relative/dir").is_err());
        let empty = tempfile::tempdir().unwrap();
        let err = validate_update_source_dir(empty.path().to_str().unwrap()).unwrap_err();
        assert!(format!("{err}").contains("Cargo.toml"));
    }

    #[test]
    fn options_always_skip_inline_restart() {
        let dir = PathBuf::from("/src/tau");
        let cfg = PathBuf::from("/cfg.toml");
        let o = build_update_options(
            ChatUpdateMode::Install,
            &ChatUpdateSource::LocalSource(dir.clone()),
            &cfg,
        );
        assert_eq!(o.from_source, Some(dir));
        assert!(o.repo.is_none() && o.no_restart && !o.check && !o.force);
        let o = build_update_options(
            ChatUpdateMode::Check,
            &ChatUpdateSource::GitHub("a/b".into()),
            &cfg,
        );
        assert_eq!(o.repo.as_deref(), Some("a/b"));
        assert!(o.check && !o.force && o.from_source.is_none());
        let o = build_update_options(
            ChatUpdateMode::Force,
            &ChatUpdateSource::GitHub("a/b".into()),
            &cfg,
        );
        assert!(o.force && !o.check && o.no_restart && o.no_auto_detach);
        assert_eq!(o.config_path, cfg);
    }

    // ---- concurrency guard ----

    #[test]
    fn lock_rejects_second_acquire_until_dropped() {
        let lock = UpdateLock::new();
        let g = lock.try_acquire().expect("first acquire");
        assert!(lock.is_busy());
        assert!(lock.try_acquire().is_none());
        drop(g);
        assert!(!lock.is_busy());
        assert!(lock.try_acquire().is_some());
    }

    #[test]
    fn lock_released_on_panic() {
        static LOCK: UpdateLock = UpdateLock::new();
        let r = std::panic::catch_unwind(|| {
            let _g = LOCK.try_acquire().unwrap();
            panic!("boom");
        });
        assert!(r.is_err());
        assert!(!LOCK.is_busy());
    }

    #[test]
    fn lock_single_winner_across_threads() {
        static LOCK: UpdateLock = UpdateLock::new();
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let winners = Arc::new(Mutex::new(Vec::new()));
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let b = Arc::clone(&barrier);
                let w = Arc::clone(&winners);
                std::thread::spawn(move || {
                    b.wait();
                    if let Some(g) = LOCK.try_acquire() {
                        w.lock().unwrap().push(i);
                        std::thread::sleep(Duration::from_millis(50));
                        drop(g);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(winners.lock().unwrap().len(), 1);
    }

    // ---- marker ----

    fn sample_marker(profile: &str, created_at: u64) -> RestartMarker {
        RestartMarker {
            profile: profile.into(),
            chat_id: 42,
            thread_id: Some(7),
            old_version: "0.1.0".into(),
            new_version: Some("0.2.0".into()),
            sha256: Some("ab".repeat(32)),
            created_at,
        }
    }

    #[test]
    fn marker_path_lives_in_state_dir() {
        assert_eq!(
            marker_path(Path::new("/state/tau/tau.sqlite")),
            PathBuf::from("/state/tau").join(MARKER_FILE_NAME)
        );
    }

    #[test]
    fn marker_write_then_consume_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join(MARKER_FILE_NAME);
        let now = unix_now();
        let m = sample_marker("main", now);
        write_marker(&path, &m).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(
            consume_marker(&path, "main", now + 5, MARKER_MAX_AGE),
            Some(m)
        );
        assert!(!path.exists());
        assert_eq!(consume_marker(&path, "main", now + 5, MARKER_MAX_AGE), None);
    }

    #[test]
    fn marker_for_other_profile_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let now = 1_000_000;
        write_marker(&path, &sample_marker("other", now)).unwrap();
        assert_eq!(consume_marker(&path, "main", now + 1, MARKER_MAX_AGE), None);
        assert!(path.exists());
        assert!(consume_marker(&path, "other", now + 1, MARKER_MAX_AGE).is_some());
    }

    #[test]
    fn stale_future_and_corrupt_markers_are_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let now = 10_000_000;

        // Exactly at the limit is still fresh; one second past is stale.
        write_marker(&path, &sample_marker("main", now - 15 * 60)).unwrap();
        assert!(consume_marker(&path, "main", now, MARKER_MAX_AGE).is_some());

        write_marker(&path, &sample_marker("main", now - 15 * 60 - 1)).unwrap();
        assert_eq!(consume_marker(&path, "main", now, MARKER_MAX_AGE), None);
        assert!(!path.exists());

        // Stale markers are removed even if they belong to another profile.
        write_marker(&path, &sample_marker("other", now - 3600)).unwrap();
        assert_eq!(consume_marker(&path, "main", now, MARKER_MAX_AGE), None);
        assert!(!path.exists());

        write_marker(&path, &sample_marker("main", now + 3600)).unwrap();
        assert_eq!(consume_marker(&path, "main", now, MARKER_MAX_AGE), None);
        assert!(!path.exists());

        std::fs::write(&path, "{not json").unwrap();
        assert_eq!(consume_marker(&path, "main", now, MARKER_MAX_AGE), None);
        assert!(!path.exists());
    }

    #[test]
    fn back_online_message_formats() {
        let m = sample_marker("main", 0);
        let sha = "ab".repeat(32);
        assert_eq!(
            format_back_online("0.2.0", Some(&sha), &m),
            "✅ tau back online: 0.2.0 (abababababab)"
        );
        assert_eq!(
            format_back_online("0.2.0", None, &m),
            "✅ tau back online: 0.2.0 (abababababab)"
        );
        let other = "cd".repeat(32);
        let warn = format_back_online("0.1.0", Some(&other), &m);
        assert!(
            warn.starts_with("⚠️ tau back online: 0.1.0 (cdcdcdcdcdcd)"),
            "{warn}"
        );
        let mut no_sha = m.clone();
        no_sha.sha256 = None;
        assert_eq!(
            format_back_online("0.2.0", None, &no_sha),
            "✅ tau back online: 0.2.0"
        );
    }

    #[test]
    fn version_and_sha_helpers() {
        assert_eq!(display_version("tau 0.1.0"), "0.1.0");
        assert_eq!(display_version(" v0.2.0 "), "v0.2.0");
        assert_eq!(short_sha("abc"), "abc");
        assert_eq!(short_sha(&"f".repeat(64)).len(), 12);
    }

    // ---- error scrubbing ----

    #[test]
    fn scrub_removes_secrets() {
        let known = vec!["supersecretvalue123".to_string(), "short".to_string()];
        // Fake token fixtures are assembled at runtime so secret scanners don't flag the repo.
        let gh = format!("{}{}", "ghp", "_FAKEfakeFAKEfake0123456789");
        let tg = format!("123456789:{}", "AAEfake".repeat(5));
        let text = format!(
            "error: auth failed with supersecretvalue123\n\
             Authorization: Bearer abc.def.ghi\n\
             GITHUB_TOKEN=fakevalue123 then {gh}\n\
             url https://user:hunter2@example.com/repo.git\n\
             bot {tg} here\n\
             {{\"api_key\":\"zzz\"}} password: hunter3\n\
             error[E0425]: cannot find value `x` in this scope (short stays)"
        );
        let out = scrub_secrets(&text, &known);
        for leaked in [
            "supersecretvalue123",
            "abc.def.ghi",
            "fakevalue123",
            "FAKEfakeFAKE",
            "hunter2",
            "AAEfake",
            "zzz",
            "hunter3",
        ] {
            assert!(!out.contains(leaked), "leaked {leaked}: {out}");
        }
        assert!(out.contains("error[E0425]: cannot find value `x` in this scope (short stays)"));
        assert!(out.contains("https://[REDACTED]@example.com/repo.git"));
    }

    #[test]
    fn error_report_keeps_tail_only() {
        let lines: Vec<String> = (1..=50).map(|i| format!("line {i}")).collect();
        let err = anyhow::anyhow!("{}", lines.join("\n")).context("cargo build --release failed");
        let msg = format_update_error(
            &ChatUpdateSource::LocalSource(PathBuf::from("/src/tau")),
            &err,
            &[],
        );
        assert!(msg.starts_with("❌ tau update from source `/src/tau` failed"));
        assert!(msg.contains("line 50") && msg.contains("line 31"));
        assert!(!msg.contains("line 30\n") && !msg.contains("cargo build --release failed"));
        assert!(msg.contains("earlier lines omitted"));
        assert_eq!(tail_lines("a\nb", 20), "a\nb");
    }

    // ---- install → marker → restart ordering ----

    struct MockService {
        active: bool,
        fail_restart: bool,
        marker_path: PathBuf,
        restarts: Mutex<Vec<(bool, bool)>>, // (detach, marker_existed)
    }

    #[async_trait]
    impl ServiceManager for MockService {
        fn describe(&self) -> String {
            "mock:tau".into()
        }
        async fn is_active(&self) -> Result<bool> {
            Ok(self.active)
        }
        async fn restart(&self, detach: bool) -> Result<()> {
            self.restarts
                .lock()
                .unwrap()
                .push((detach, self.marker_path.exists()));
            if self.fail_restart {
                bail!("launchctl exploded token=abc123456789");
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct CaptureNotifier {
        msgs: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl UpdateNotifier for CaptureNotifier {
        async fn notify(&self, text: &str) {
            self.msgs.lock().unwrap().push(text.to_string());
        }
    }

    fn sample_outcome() -> UpdateOutcome {
        UpdateOutcome {
            status: UpdateStatus::Updated,
            current_version: "0.1.0".into(),
            target_version: Some("tau 0.2.0".into()),
            source_desc: "source:/src/tau".into(),
            asset_name: None,
            install_path: Some(PathBuf::from("/bin/tau")),
            backup_path: Some(PathBuf::from("/bin/.tau.prev")),
            sha256: Some("12".repeat(32)),
            installed_sha256: Some("12".repeat(32)),
            service_action: None,
            builtin_skills_synced: None,
            builtin_skills_warning: None,
        }
    }

    fn sample_request(marker_path: PathBuf) -> ChatUpdateRequest {
        ChatUpdateRequest {
            profile: "main".into(),
            chat_id: 99,
            thread_id: None,
            mode: ChatUpdateMode::Install,
            source: ChatUpdateSource::LocalSource(PathBuf::from("/src/tau")),
            config_path: PathBuf::from("/cfg.toml"),
            marker_path,
            secrets: vec![],
            no_wait_jobs: false,
            wait_jobs_timeout: crate::update::DEFAULT_JOB_WAIT_TIMEOUT,
        }
    }

    fn mock_service(active: bool, fail_restart: bool, marker_path: &Path) -> MockService {
        MockService {
            active,
            fail_restart,
            marker_path: marker_path.to_path_buf(),
            restarts: Mutex::new(Vec::new()),
        }
    }

    #[tokio::test]
    async fn install_writes_marker_and_replies_before_detached_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let req = sample_request(path.clone());
        let svc = mock_service(true, false, &path);
        let notifier = CaptureNotifier::default();

        let end = finish_after_install(&req, &sample_outcome(), &svc, &notifier).await;
        assert_eq!(end, ChatUpdateEnd::RestartScheduled);
        assert_eq!(*svc.restarts.lock().unwrap(), vec![(true, true)]);

        let msgs = notifier.msgs.lock().unwrap();
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("0.1.0 → 0.2.0"), "{}", msgs[0]);
        assert!(msgs[0].contains("`121212121212`"));
        assert!(msgs[0].contains("/bin/.tau.prev"));
        assert!(msgs[0].contains("Restarting `mock:tau`"));

        let m = consume_marker(&path, "main", unix_now(), MARKER_MAX_AGE).unwrap();
        assert_eq!(m.chat_id, 99);
        assert_eq!(m.old_version, "0.1.0");
        assert_eq!(m.new_version.as_deref(), Some("0.2.0"));
        assert_eq!(m.sha256, Some("12".repeat(32)));
    }

    #[tokio::test]
    async fn inactive_service_skips_restart_and_marker() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let svc = mock_service(false, false, &path);
        let notifier = CaptureNotifier::default();
        let end = finish_after_install(
            &sample_request(path.clone()),
            &sample_outcome(),
            &svc,
            &notifier,
        )
        .await;
        assert_eq!(end, ChatUpdateEnd::Finished);
        assert!(svc.restarts.lock().unwrap().is_empty());
        assert!(!path.exists());
        assert!(notifier.msgs.lock().unwrap()[0].contains("not active"));
    }

    #[tokio::test]
    async fn failed_restart_removes_marker_and_reports_scrubbed_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let svc = mock_service(true, true, &path);
        let notifier = CaptureNotifier::default();
        let end = finish_after_install(
            &sample_request(path.clone()),
            &sample_outcome(),
            &svc,
            &notifier,
        )
        .await;
        assert_eq!(end, ChatUpdateEnd::Finished);
        assert!(!path.exists());
        let msgs = notifier.msgs.lock().unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(msgs[1].contains("scheduling the restart failed"));
        assert!(!msgs[1].contains("abc123456789"), "{}", msgs[1]);
    }

    #[tokio::test]
    async fn source_check_never_installs() {
        let dir = fake_checkout();
        let marker_dir = tempfile::tempdir().unwrap();
        let path = marker_dir.path().join(MARKER_FILE_NAME);
        let mut req = sample_request(path.clone());
        req.mode = ChatUpdateMode::Check;
        req.source = ChatUpdateSource::LocalSource(dir.path().to_path_buf());
        let svc = mock_service(true, false, &path);
        let notifier = CaptureNotifier::default();
        let end = run_chat_update(&req, &UpdateRuntime::default(), &svc, &notifier).await;
        assert_eq!(end, ChatUpdateEnd::Finished);
        assert!(svc.restarts.lock().unwrap().is_empty());
        assert!(!path.exists());
        let msgs = notifier.msgs.lock().unwrap();
        assert!(msgs[0].contains("tau update check"), "{}", msgs[0]);
        assert!(msgs[0].contains("9.9.9"));
    }

    #[tokio::test]
    async fn update_errors_are_reported_without_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let mut req = sample_request(path.clone());
        // A checkout dir that vanished after resolution → build error surfaces in chat.
        req.source = ChatUpdateSource::LocalSource(dir.path().join("gone"));
        let svc = mock_service(true, false, &path);
        let notifier = CaptureNotifier::default();
        let end = run_chat_update(&req, &UpdateRuntime::default(), &svc, &notifier).await;
        assert_eq!(end, ChatUpdateEnd::Finished);
        assert!(svc.restarts.lock().unwrap().is_empty());
        let msgs = notifier.msgs.lock().unwrap();
        assert!(
            msgs[0].starts_with("❌ tau update from source"),
            "{}",
            msgs[0]
        );
        assert!(msgs[0].contains("Cargo.toml not found"));
    }

    #[test]
    fn parse_update_args_with_flags_supports_no_wait_jobs() {
        assert_eq!(
            parse_update_args_with_flags("--no-wait-jobs"),
            Ok((ChatUpdateMode::Install, true))
        );
        assert_eq!(
            parse_update_args_with_flags("force --no-wait-jobs"),
            Ok((ChatUpdateMode::Force, true))
        );
        assert_eq!(
            parse_update_args_with_flags("check"),
            Ok((ChatUpdateMode::Check, false))
        );
        assert!(parse_update_args_with_flags("check force").is_err());
    }

    #[tokio::test]
    async fn tarball_release_marker_uses_extracted_binary_sha_not_tarball_sha() {
        let dir = tempfile::tempdir().unwrap();
        let install_path = dir.path().join("tau");
        let binary_bytes = b"#!/bin/sh\necho 'tau 0.3.0'\n";
        std::fs::write(&install_path, binary_bytes).unwrap();
        let binary_sha = crate::update::sha256_bytes(binary_bytes);
        let tarball_sha = "ab".repeat(32);
        assert_ne!(binary_sha, tarball_sha);

        // Case 1: UpdateOutcome carries installed_sha256 (set by run_update_with_runtime).
        let marker_path_1 = dir.path().join("marker1.json");
        let req1 = sample_request(marker_path_1.clone());
        let svc1 = mock_service(true, false, &marker_path_1);
        let notifier1 = CaptureNotifier::default();
        let outcome1 = UpdateOutcome {
            status: UpdateStatus::Updated,
            current_version: "0.2.1".into(),
            target_version: Some("v0.3.0".into()),
            source_desc: "github:owner/tau@v0.3.0".into(),
            asset_name: Some("tau-v0.3.0-aarch64-apple-darwin.tar.gz".into()),
            install_path: Some(install_path.clone()),
            backup_path: None,
            sha256: Some(tarball_sha.clone()),
            installed_sha256: Some(binary_sha.clone()),
            service_action: None,
            builtin_skills_synced: None,
            builtin_skills_warning: None,
        };
        let end = finish_after_install(&req1, &outcome1, &svc1, &notifier1).await;
        assert_eq!(end, ChatUpdateEnd::RestartScheduled);

        let m1 = consume_marker(&marker_path_1, "main", unix_now(), MARKER_MAX_AGE).unwrap();
        assert_eq!(
            m1.sha256.as_deref(),
            Some(binary_sha.as_str()),
            "RestartMarker must store extracted binary sha256, NOT tarball sha256"
        );
        let online1 = format_back_online("0.3.0", Some(&binary_sha), &m1);
        assert!(online1.contains("tau back online"), "{online1}");
        assert!(
            !online1.contains("⚠️"),
            "matching installed binary sha must NOT trigger mismatch warning: {online1}"
        );

        // Case 2: Even if installed_sha256 is None, fallback hashes install_path on disk
        // rather than reusing the tarball's sha256.
        let marker_path_2 = dir.path().join("marker2.json");
        let req2 = sample_request(marker_path_2.clone());
        let svc2 = mock_service(true, false, &marker_path_2);
        let notifier2 = CaptureNotifier::default();
        let outcome2 = UpdateOutcome {
            installed_sha256: None,
            ..outcome1
        };
        let end2 = finish_after_install(&req2, &outcome2, &svc2, &notifier2).await;
        assert_eq!(end2, ChatUpdateEnd::RestartScheduled);
        let m2 = consume_marker(&marker_path_2, "main", unix_now(), MARKER_MAX_AGE).unwrap();
        assert_eq!(m2.sha256.as_deref(), Some(binary_sha.as_str()));
    }

    #[tokio::test]
    async fn chat_update_drain_wait_posts_notices_and_restarts_after_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MARKER_FILE_NAME);
        let mut req = sample_request(path.clone());
        req.wait_jobs_timeout = Duration::from_millis(90);
        let svc = mock_service(true, false, &path);
        let notifier = CaptureNotifier::default();

        let end = finish_after_install_with_probe(
            &req,
            &sample_outcome(),
            &svc,
            &notifier,
            Some(|| async {
                Ok(vec![ActiveJobInfo {
                    job_id: "job-stuck01".into(),
                    profile_name: "main".into(),
                    status: "running".into(),
                    prompt_preview: "Long build".into(),
                }])
            }),
            Duration::from_millis(20),
        )
        .await;
        assert_eq!(end, ChatUpdateEnd::RestartScheduled);
        assert_eq!(*svc.restarts.lock().unwrap(), vec![(true, true)]);
        let msgs = notifier.msgs.lock().unwrap();
        assert!(
            msgs.iter().any(|m| m.contains("Waiting for 1 active background job") && m.contains("job-stuck01")),
            "expected waiting notice naming job-stuck01; got: {msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m.contains("Timed out") && m.contains("job-stuck01") && m.contains("restarting anyway")),
            "expected timeout warning; got: {msgs:?}"
        );
    }
}
