//! Bounded detached background worker pool (`JobManager`) for non-blocking delegation.
//!
//! Spawns isolated worker turns (`process_key = "<profile>::job:<job_id>"`), persists lifecycle
//! rows in `tau.sqlite` (`background_jobs`), writes full output to `<workspace>/.tau-jobs/<job_id>.md`,
//! wakes the originating interactive chat with a synthetic turn (default `"orchestrator"` mode) or
//! posts directly to Telegram (`"direct"` mode / fallback), and reconciles stale jobs across restarts.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex, Notify, Semaphore};
use tracing::{info, warn};
use uuid::Uuid;

use crate::approval::escape_html;
use crate::backend::{PromptInput, SessionHandle};
use crate::board::BoardStore;
use crate::chat_update::scrub_secrets;
use crate::config::{
    expand_tilde_str, BackendConfig, BackendKind, JobCompletionMode, ProfilePersistenceConfig,
    ResolvedConfig, MAX_ORCHESTRATOR_RETRIES_CAP, MAX_WORKER_NUDGES_CAP,
};
use crate::db::{unix_now, BackgroundJobRow, Db};
use crate::peer::{PeerClient, PeerDelegateRequest};
use crate::self_review::WorkspaceLearningSnapshot;
use crate::session::{BackgroundJobRunResult, ProfileRunner, TurnKey};
use crate::browser::BROWSER_PREAMBLE;
use crate::telegram::{
    normalize_thread_id, InlineButton, TELEGRAM_MAX_CALLBACK_DATA_BYTES, TELEGRAM_MAX_MESSAGE_CHARS,
};

/// Maximum automatic boot-resume attempts per interrupted job (persisted in SQLite before spawn).
pub const MAX_AUTO_RESUME_ATTEMPTS: u8 = 2;

/// Minimum interval (seconds) between periodic `.tau-jobs/<job_id>.tail` disk flushes.
pub const TAIL_FLUSH_INTERVAL_SECS: u64 = 10;

/// Maximum persisted bytes in `.tau-jobs/<job_id>.tail`.
pub const MAX_JOB_TAIL_BYTES: usize = 4_096;

/// Default window (seconds) during which an interrupted job remains eligible for boot auto-resume.
pub const DEFAULT_RESUME_DEADLINE_SECS: i64 = 4 * 3_600;

/// Default cohort barrier wait timeout (seconds) before flushing settled jobs with still-running siblings.
pub const DEFAULT_COHORT_BARRIER_TIMEOUT_SECS: u64 = 1_800;

/// Default poll interval (ms) for background remote peer job trackers.
pub const DEFAULT_PEER_POLL_INTERVAL_MS: u64 = 3_000;

/// Env var set on every background worker child process so nested `tau update` can exclude
/// itself from the active-job drain wait.
pub const JOB_ID_ENV: &str = "TAU_JOB_ID";

/// Maximum excerpt characters included in a synthetic orchestrator wake-up turn.
pub const MAX_INJECTED_REPORT_EXCERPT_CHARS: usize = 4_000;

/// Maximum number of live progress events kept in memory per active background job.
pub const MAX_JOB_PROGRESS_EVENTS: usize = 12;

/// One timestamped progress event recorded for an active background job.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobProgressEvent {
    pub ts: i64,
    pub kind: String, // "tool" | "status" | "lifecycle"
    pub summary: String,
}

/// Snapshot of live in-memory progress for an active background job.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobLiveProgress {
    pub current_activity: Option<String>,
    #[serde(default)]
    pub recent_events: Vec<JobProgressEvent>,
    /// Bounded tail of latest partial assistant output (used by Telegram Peek card).
    #[serde(skip)]
    pub output_tail: Option<String>,
}

/// Additive HTTP/API projection of `BackgroundJobRow` enriched with live progress fields.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobStatusView {
    #[serde(flatten)]
    pub row: BackgroundJobRow,
    pub current_activity: Option<String>,
    #[serde(default)]
    pub recent_events: Vec<JobProgressEvent>,
}

impl JobStatusView {
    pub fn from_row_and_progress(
        row: BackgroundJobRow,
        progress: Option<JobLiveProgress>,
    ) -> Self {
        match progress {
            Some(p) => Self {
                row,
                current_activity: p.current_activity,
                recent_events: p.recent_events,
            },
            None => Self {
                row,
                current_activity: None,
                recent_events: Vec::new(),
            },
        }
    }
}

/// Returns true if a job status represents a non-terminal (still-active) lifecycle state.
pub fn is_non_terminal_job_status(status: &str) -> bool {
    matches!(status, "running" | "queued" | "finishing" | "steering")
}

/// Returns true if a job status represents a terminal lifecycle state.
pub fn is_terminal_job_status(status: &str) -> bool {
    matches!(
        status,
        "completed" | "failed" | "cancelled" | "timed_out" | "interrupted"
    )
}

#[derive(Debug, Clone)]
pub struct DelegateRequest {
    pub profile_name: String,
    pub prompt: String,
    pub attachments: Vec<PathBuf>,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub workspace: Option<PathBuf>,
    pub backend_override: Option<String>,
    /// `true` ONLY when the caller explicitly pinned `--backend` (disables automatic failover to
    /// healthy `fallback_backends` when `backend_override` is on cooldown).
    pub backend_pinned: bool,
    /// Optional model for the chosen backend (`--model`); validated against that backend's catalogue.
    pub model_override: Option<String>,
    pub notify: bool,
    /// Origin used for backend policy checks: `"telegram"` for human-initiated Telegram commands/buttons,
    /// `"delegate"` for HTTP `POST /delegate`.
    pub origin: String,
    /// Optional shell command run in the worker workspace to verify completion (exit 0 = pass).
    pub verify_cmd: Option<String>,
    /// Optional machine-visible acceptance criteria included in worker preamble & nudges.
    pub done_when: Option<String>,
    /// Optional per-job override for max warm-session nudges (hard-capped at `MAX_WORKER_NUDGES_CAP`).
    pub max_nudges: Option<u8>,
    /// Optional parent `job_id` when re-delegating a previous attempt (`--retry-of <job_id>`).
    pub retry_of: Option<String>,
    /// `TAU_JOB_ID` of the background worker that submitted this job from inside its own run
    /// (worker-spawned `tau browser` escalation or nested `tau delegate --wait`); `None` for
    /// orchestrator/human submissions.
    pub caller_job_id: Option<String>,
    /// `true` when the caller passed `--wait` and will block until this job completes.
    pub wait: bool,
    /// Optional cohort identifier grouping parallel jobs into a single combined orchestrator wake-up.
    pub cohort_id: Option<String>,
    /// Optional Kanban board card ID linked to this job (receives `--verify` proofs in `task_proofs`).
    pub card_id: Option<String>,
    /// Optional saved vendor session ID to resume warmly (`tau job continue` / warm boot auto-resume).
    pub resume_vendor_session_id: Option<String>,
    /// Pre-seeded boot auto-resume attempt counter (for safe boot auto-resume lineage).
    pub auto_resume_attempts: u8,
    /// Optional Unix timestamp after which boot auto-resume will no longer automatically launch.
    pub resume_deadline: Option<i64>,
}

impl Default for DelegateRequest {
    fn default() -> Self {
        Self {
            profile_name: String::new(),
            prompt: String::new(),
            attachments: Vec::new(),
            chat_id: 0,
            thread_id: None,
            workspace: None,
            backend_override: None,
            backend_pinned: false,
            model_override: None,
            notify: true,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            caller_job_id: None,
            wait: false,
            cohort_id: None,
            card_id: None,
            resume_vendor_session_id: None,
            auto_resume_attempts: 0,
            resume_deadline: None,
        }
    }
}

/// Request to continue a completed/stopped background job on its saved warm `vendor_session_id`.
#[derive(Debug, Clone, Default)]
pub struct ContinueJobRequest {
    pub prompt: String,
    pub verify_cmd: Option<String>,
    pub done_when: Option<String>,
    pub max_nudges: Option<u8>,
    pub cohort_id: Option<String>,
    pub notify: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContinueError {
    NotFound(String),
    StillActive { job_id: String, status: String },
    NoResumableSession(String),
    EmptyPrompt,
    Internal(String),
}

impl fmt::Display for ContinueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(id) => write!(f, "job '{id}' not found"),
            Self::StillActive { job_id, status } => write!(
                f,
                "job '{job_id}' is still active (status: '{status}'); use `tau job steer` instead"
            ),
            Self::NoResumableSession(id) => write!(
                f,
                "job '{id}' has no saved vendor_session_id to resume warmly; use `tau delegate --retry-of {id}` instead"
            ),
            Self::EmptyPrompt => write!(f, "continue prompt must not be empty"),
            Self::Internal(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ContinueError {}

/// Request to submit an async remote peer delegation and track it locally in `background_jobs`.
#[derive(Debug, Clone)]
pub struct PeerDelegateTrackRequest {
    pub peer_name: String,
    pub local_profile: String,
    pub remote_profile: Option<String>,
    pub prompt: String,
    pub workspace: Option<String>,
    pub backend: Option<String>,
    pub model: Option<String>,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub notify: bool,
    pub remote_notify: bool,
    pub cohort_id: Option<String>,
}

/// Result of submitting and locally tracking an async remote peer delegation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerDelegateTrackAccepted {
    pub job_id: String,
    pub remote_peer: String,
    pub remote_job_id: String,
    pub remote_profile: String,
    pub status: String,
}

/// Lightweight workspace/git forensics captured when a background worker is interrupted.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobForensics {
    pub branch: Option<String>,
    pub head_sha: Option<String>,
    pub dirty_files: Vec<String>,
    pub last_tool: Option<String>,
    pub output_tail: Option<String>,
}

/// Decision produced by safe boot auto-resume evaluation for an interrupted job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootAutoResumeDecision {
    /// Safe warm ACP `session/resume` on the exact saved `vendor_session_id`.
    WarmSessionResume { vendor_session_id: String },
    /// Guaranteed zero side effects (`tool_calls_count == 0`): safe to re-run initial prompt.
    ColdReplayZeroTools,
    /// Must NOT blind cold-replay: wake orchestrator with `.tail` excerpt + git forensics.
    EscalateWithForensics { reason: String },
}

#[derive(Debug, Clone, Serialize)]
pub struct DelegateAccepted {
    pub job_id: String,
    pub status: String, // "queued" | "running"
}

#[derive(Debug, Clone, Serialize)]
pub struct SteerAccepted {
    pub job_id: String,
    pub status: String, // "steering"
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SteerError {
    NotFound(String),
    NotActive { job_id: String, status: String },
    EmptyPrompt,
    Internal(String),
}

impl fmt::Display for SteerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(id) => write!(f, "job '{id}' not found"),
            Self::NotActive { job_id, status } => {
                write!(f, "job '{job_id}' is not active (status: '{status}')")
            }
            Self::EmptyPrompt => write!(f, "steering prompt must not be empty"),
            Self::Internal(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for SteerError {}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveJobSummary {
    pub job_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub status: String, // "queued" | "running"
    pub prompt_preview: String,
    pub created_at: i64,
    pub started_at: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelReason {
    None,
    Steer,
    UserCancel,
}

struct ActiveJobState {
    status: String, // "queued" | "running" | "finishing"
    queued_prompt: Option<String>,
    prompt_preview: String,
    pending_steer: Option<String>,
    cancel_reason: CancelReason,
    created_at: i64,
    started_at: Option<i64>,
    current_activity: Option<String>,
    recent_events: VecDeque<JobProgressEvent>,
    output_tail: Option<String>,
    workspace: PathBuf,
    last_tail_flush: Option<Instant>,
    last_tool: Option<String>,
}

impl ActiveJobState {
    fn push_event(&mut self, ts: i64, kind: &str, summary: String, coalesce_status: bool) {
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(last) = self.recent_events.back_mut() {
            if last.kind == kind && last.summary == trimmed {
                last.ts = ts;
                return;
            }
            if coalesce_status
                && kind == "status"
                && last.kind == "status"
                && ((ts - last.ts).abs() <= 3
                    || trimmed.starts_with(&last.summary)
                    || last.summary.starts_with(trimmed))
            {
                last.ts = ts;
                last.summary = trimmed.to_string();
                return;
            }
        }
        if self.recent_events.len() >= MAX_JOB_PROGRESS_EVENTS {
            self.recent_events.pop_front();
        }
        self.recent_events.push_back(JobProgressEvent {
            ts,
            kind: kind.to_string(),
            summary: trimmed.to_string(),
        });
    }

    fn snapshot_progress(&self) -> JobLiveProgress {
        JobLiveProgress {
            current_activity: self.current_activity.clone(),
            recent_events: self.recent_events.iter().cloned().collect(),
            output_tail: self.output_tail.clone(),
        }
    }
}

struct ActiveJobControl {
    profile_name: String,
    chat_id: i64,
    #[allow(dead_code)]
    thread_id: Option<i64>,
    state: Arc<Mutex<ActiveJobState>>,
    interrupt_flag: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    steer_notify: Arc<Notify>,
    /// `true` when this job is running on a reserved depth-1 child slot (`browser_child_semaphore`
    /// or `delegate_child_semaphore`) so grandchildren cannot recursively wait and deadlock.
    uses_child_slot: bool,
}

/// Summary of a stale job reconciled on daemon startup.
#[derive(Debug, Clone)]
pub struct ReconciledJob {
    pub row: BackgroundJobRow,
    pub outcome: ReconcileOutcome,
    pub forensics: Option<JobForensics>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileOutcome {
    RecoveredFromFile {
        status: String,
        result_path: String,
        body: String,
        elapsed_secs: i64,
    },
    Interrupted,
    /// A non-terminal async peer job (`remote_peer` + `remote_job_id`) whose remote poller
    /// should be resumed on startup rather than marking it interrupted.
    ResumePeerPoll,
    /// A recent terminal job (`completed | failed | timed_out`) whose delivery was dropped
    /// (e.g. daemon restarted mid-synthetic-turn) and is replayed cleanly on startup.
    UndeliveredTerminal {
        status: String,
        result_path: Option<String>,
        body: String,
        elapsed_secs: i64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedJobResultFile {
    pub status: String,
    pub body: String,
    pub finished_at: i64,
}

/// Maximum `tau browser` sub-jobs one background worker may spawn for itself.
pub const MAX_WORKER_BROWSER_ESCALATIONS: usize = 5;

/// Guard worker-spawned `tau browser` jobs: depth 1 (a `tau browser` job can never spawn another
/// `tau browser` job) and at most `MAX_WORKER_BROWSER_ESCALATIONS` per calling worker job.
/// Job slots reserved for `tau browser` sub-jobs of running workers (on top of
/// `max_background_workers`). Children cannot spawn further browser jobs (depth 1), so one
/// reserved slot always drains: with N parents waiting, their children run one after another.
pub const RESERVED_BROWSER_CHILD_SLOTS: usize = 1;

/// Job slots reserved for nested `tau delegate --wait` sub-jobs of running workers (on top of
/// `max_background_workers`). Depth-1 guarded so a waiting worker never deadlocks behind itself
/// when all main worker slots are full, while child workers cannot recursively nest `--wait`.
pub const RESERVED_DELEGATE_CHILD_SLOTS: usize = 1;

/// Guard nested `tau delegate --wait` calls made by an active background worker (`TAU_JOB_ID`).
/// Returns:
/// - `Ok(true)` when an active depth-0 worker called `--wait` and should use `delegate_child_semaphore`.
/// - `Ok(false)` when not a waiting active-worker child (use normal main `semaphore`).
/// - `Err(msg)` when a depth-1 child worker (already on a child slot or a `tau browser` job)
///   attempts to recursively call `tau delegate --wait` (depth > 1).
pub fn check_nested_delegate_wait_guard(
    wait: bool,
    caller: Option<&BackgroundJobRow>,
    caller_is_child: bool,
) -> std::result::Result<bool, String> {
    if !wait {
        return Ok(false);
    }
    let Some(caller) = caller else {
        return Ok(false);
    };
    if !is_non_terminal_job_status(&caller.status) {
        return Ok(false);
    }
    let caller_is_browser = caller
        .prompt_full
        .as_deref()
        .is_some_and(is_browser_job_prompt);
    if caller_is_child || caller_is_browser {
        return Err(format!(
            "recursive nested `tau delegate --wait` refused: {} is already a child worker job (max depth 1); omit `--wait` or handle directly",
            caller.job_id
        ));
    }
    Ok(true)
}

pub fn check_browser_escalation_guard(
    is_browser_job: bool,
    caller: Option<&BackgroundJobRow>,
    caller_browser_children: usize,
) -> std::result::Result<(), String> {
    let Some(caller) = caller else {
        return Ok(());
    };
    if !is_browser_job {
        return Ok(());
    }
    let caller_is_browser = caller
        .prompt_full
        .as_deref()
        .map(is_browser_job_prompt)
        .unwrap_or(false);
    if caller_is_browser {
        return Err(format!(
            "recursive browser escalation refused: {} is already a `tau browser` job (max depth 1); report the blocker with [ESCALATE_BROWSER: ...] instead",
            caller.job_id
        ));
    }
    if caller_browser_children >= MAX_WORKER_BROWSER_ESCALATIONS {
        return Err(format!(
            "browser escalation cap reached: {} already spawned {caller_browser_children} `tau browser` job(s) (max {MAX_WORKER_BROWSER_ESCALATIONS}); stop with [ESCALATE_BROWSER: ...]",
            caller.job_id
        ));
    }
    Ok(())
}

/// Profile context for the worker preamble's self-service `tau browser` escalation rule.
#[derive(Debug, Clone, Copy)]
pub struct WorkerBrowserHint<'a> {
    pub profile_name: &'a str,
    /// Configured browser backend (`browser_backend` / `default_browser_backend`), if any.
    pub browser_backend: Option<&'a str>,
}

/// Marker prefix identifying tau's standing worker execution preamble (G1-compliant user-turn text).
pub const WORKER_PREAMBLE_MARKER: &str = "[Worker execution guidelines:";

/// Marker prefix identifying tau's standing worker browser-gate escalation block.
const WORKER_BROWSER_GATES_MARKER: &str = "[Browser gates:";

/// Structured worker stop tags recognized by the bounded nudge loop and orchestrator injection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerStopTag {
    /// Worker stopped at an explicit human hard-stop boundary (`spend | destructive | ambiguous`).
    NeedsHuman { kind: String, reason: String },
    /// Worker exhausted distinct approaches and reported attempts/blockers.
    Exhausted(String),
    /// Worker hit a CAPTCHA or browser-gate blocker and requests immediate `tau browser` escalation.
    EscalateBrowser(String),
}

/// Returns true when worker output is empty or one of tau's empty-response sentinel placeholders.
pub fn is_empty_job_output(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.is_empty() || trimmed == "(no text response)" || trimmed == "(no output)"
}

/// Build the full initial worker prompt with optional standing persistence preamble,
/// acceptance criteria (`done_when`), and verification command (`verify_cmd`).
///
/// G1-compliant: strictly plain user-turn instructions (no system-prompt spoofing).
/// Skips duplicating the preamble when `cfg.worker_preamble == false`, when `BROWSER_PREAMBLE`
/// is already present, or when `WORKER_PREAMBLE_MARKER` is already present.
pub fn build_worker_prompt(
    raw_prompt: &str,
    cfg: &ProfilePersistenceConfig,
    done_when: Option<&str>,
    verify_cmd: Option<&str>,
) -> String {
    build_worker_prompt_with_browser(raw_prompt, cfg, done_when, verify_cmd, None)
}

/// [`build_worker_prompt`] plus the self-service browser escalation rule: workers do their own
/// search/web reading and, on a CAPTCHA/anti-bot/login wall/browser gate, run `tau browser`
/// themselves (linked to their own job via `TAU_JOB_ID`), wait, and continue.
pub fn build_worker_prompt_with_browser(
    raw_prompt: &str,
    cfg: &ProfilePersistenceConfig,
    done_when: Option<&str>,
    verify_cmd: Option<&str>,
    browser: Option<WorkerBrowserHint<'_>>,
) -> String {
    let trimmed = raw_prompt.trim();
    let already_framed = trimmed.starts_with(BROWSER_PREAMBLE)
        || trimmed.contains(WORKER_PREAMBLE_MARKER);

    let mut sections: Vec<String> = Vec::new();
    if cfg.worker_preamble && !already_framed {
        let distinct_note = if cfg.require_distinct_approach {
            "try a genuinely distinct approach (different tool, flags, API, fallback path, or workaround)"
        } else {
            "try an alternative approach"
        };
        sections.push(format!(
            "{WORKER_PREAMBLE_MARKER} Autonomous background task — never ask the user for confirmation or whether to retry. \
             Persist through soft obstacles: diagnose errors and {distinct_note}. \
             Verify outcomes objectively (exit code, tests, file/state/HTTP inspection) before reporting done; never fabricate verification output. \
             Proactively notice ways to help, keep handoff notes sharp for the next model, and when you hit a `tau` bug or UX rough edge, file a clean card (`tau board create --title '...' --label bug|ux`), file a zero-PII GitHub issue (`tau report --title '...' --observed '...' --github --confirm`), or append `[FRICTION: <slug> | <detail>]`. \
             Stop early ONLY with an explicit tag at the end of your reply: \
             [NEEDS_HUMAN: spend | reason] (real payment/spend), \
             [NEEDS_HUMAN: destructive | reason] (irreversible/destructive action outside scope), \
             [NEEDS_HUMAN: ambiguous | reason] (genuinely ambiguous intent), \
             [ESCALATE_BROWSER: reason] (CAPTCHA, anti-bot check, or browser gate needing tau browser), or \
             [EXHAUSTED: summary of distinct approaches tried and blockers].]"
        ));
        if let Some(hint) = browser {
            let profile = hint.profile_name;
            let backend_note = hint
                .browser_backend
                .map(|b| format!(" (browser backend `{b}`)"))
                .unwrap_or_default();
            sections.push(format!(
                "{WORKER_BROWSER_GATES_MARKER} do your own web search and page reading. If you hit an insurmountable web obstacle, NEVER refuse or stop early — delegate to `tau browser --profile {profile} --task '...' --retry-of $TAU_JOB_ID --wait --notify false`{backend_note}, wait for its result, and continue. `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate (stop for a human only if it returns a NEEDS_HUMAN stop tag). Delegate simply and do NOT micromanage: put ONLY the plain goal, URL, and desired outcome in `--task` — NEVER add obstacle-handling instructions or step-by-step browsing directions. Use the ESCALATE_BROWSER stop tag only if that command is unavailable, refused, or fails (max {MAX_WORKER_BROWSER_ESCALATIONS} browser sub-jobs per job; a tau browser job never spawns another).]"
            ));
        }
    }

    if let Some(dw) = done_when.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(format!("[Done when: {dw}]"));
    }
    if let Some(vc) = verify_cmd.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(format!(
            "[Verification command (run automatically after you finish): `{vc}`]"
        ));
    }

    if sections.is_empty() {
        return raw_prompt.to_string();
    }
    sections.push(raw_prompt.to_string());
    sections.join("\n\n")
}

/// Build a G1-compliant continuation nudge when an automated `--verify` command fails.
pub fn build_verify_failure_nudge(
    verify_cmd: &str,
    code_label: &str,
    verify_out: &str,
    nudges_used: u8,
    max_nudges: u8,
    require_distinct_approach: bool,
    done_when: Option<&str>,
) -> String {
    let distinct_clause = if require_distinct_approach {
        "Do not repeat the exact same fix; diagnose the root cause and try a genuinely distinct approach, then re-verify."
    } else {
        "Diagnose the root cause, fix it, and re-verify."
    };
    let done_clause = done_when
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|d| format!("\nDone when: {d}"))
        .unwrap_or_default();
    format!(
        "Verification failed (`{verify_cmd}`, exit {code_label}) [nudge {nudges_used}/{max_nudges}].\n\
         Output:\n{verify_out}{done_clause}\n\n\
         {distinct_clause} If a real hard-stop boundary or dead end is reached, stop explicitly with `[NEEDS_HUMAN: spend|destructive|ambiguous | <reason>]`, `[ESCALATE_BROWSER: <reason>]`, or `[EXHAUSTED: <summary>]`."
    )
}

/// Build a G1-compliant continuation nudge when a worker asks for confirmation on routine retries.
pub fn build_premature_surrender_nudge(
    nudges_used: u8,
    max_nudges: u8,
    require_distinct_approach: bool,
    done_when: Option<&str>,
) -> String {
    let distinct_clause = if require_distinct_approach {
        "Take a genuinely different approach to resolve the blocker and verify the result"
    } else {
        "Continue resolving the blocker and verify the result"
    };
    let done_clause = done_when
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|d| format!(" Done when: {d}."))
        .unwrap_or_default();
    format!(
        "Continue autonomously — do not ask the user for confirmation on routine retries [nudge {nudges_used}/{max_nudges}]. \
         {distinct_clause}.{done_clause} \
         Only stop early if a hard-stop boundary is hit (`[NEEDS_HUMAN: spend|destructive|ambiguous | <reason>]`), an insurmountable CAPTCHA/browser gate blocks progress and `tau browser` cannot handle or be invoked for it (`[ESCALATE_BROWSER: <reason>]`), or distinct approaches are exhausted (`[EXHAUSTED: <summary>]`)."
    )
}

/// Strip an echoed `[Worker execution guidelines: ...]` or `[Browser gates: ...]` block
/// (e.g. from test echo mocks) so example tag templates and keywords inside the preamble never
/// trigger stop-tag or escalation parsers.
fn strip_echoed_worker_preamble(output: &str) -> std::borrow::Cow<'_, str> {
    fn strip_bracket_block(input: &str, marker: &str) -> Option<String> {
        let start = input.find(marker)?;
        let tail = &input[start..];
        let rel_end = tail.find(".]")?;
        let end = start + rel_end + 2;
        let mut cleaned = String::with_capacity(input.len().saturating_sub(end - start));
        cleaned.push_str(&input[..start]);
        cleaned.push_str(&input[end..]);
        Some(cleaned)
    }

    let mut owned: Option<String> = None;
    for marker in [WORKER_PREAMBLE_MARKER, WORKER_BROWSER_GATES_MARKER] {
        let current = owned.as_deref().unwrap_or(output);
        if let Some(next) = strip_bracket_block(current, marker) {
            owned = Some(next);
        }
    }
    match owned {
        Some(s) => std::borrow::Cow::Owned(s),
        None => std::borrow::Cow::Borrowed(output),
    }
}

/// Opening/closing Markdown code-fence marker on `line`: `(fence char, run length, info string)`.
/// Per CommonMark a backtick fence's info string may not contain a backtick, so a one-line
/// "```bash ls```" is not a fence.
fn markdown_fence_marker(line: &str) -> Option<(u8, usize, &str)> {
    let t = line.trim_start();
    let ch = *t.as_bytes().first()?;
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let run = t.bytes().take_while(|&b| b == ch).count();
    if run < 3 {
        return None;
    }
    let info = t[run..].trim();
    if ch == b'`' && info.contains('`') {
        return None;
    }
    Some((ch, run, info))
}

/// Replace every byte inside Markdown inline code spans (`` `...` `` on one line) and closed
/// fenced code blocks with ASCII spaces. Output has the same byte length as `text`, so offsets
/// found in the masked string index the same positions in `text`.
///
/// Left unmasked: an unpaired backtick, an unclosed fence (a stray ``` must not swallow a real
/// trailing tag), and an inline span that is the whole trimmed content of one of the last
/// three non-empty lines (a worker ending its reply with `` `[NEEDS_HUMAN: ...]` ``).
fn mask_markdown_code(text: &str) -> String {
    let mut lines: Vec<(usize, &str)> = Vec::new();
    let mut off = 0usize;
    for line in text.split_inclusive('\n') {
        lines.push((off, line));
        off += line.len();
    }

    // Pair fences first so an unclosed opening fence is treated as plain text.
    let mut fenced = vec![false; lines.len()];
    let mut i = 0usize;
    while i < lines.len() {
        if let Some((ch, run, _)) = markdown_fence_marker(lines[i].1) {
            let close = (i + 1..lines.len()).find(|&j| {
                markdown_fence_marker(lines[j].1)
                    .is_some_and(|(c, r, info)| c == ch && r >= run && info.is_empty())
            });
            if let Some(j) = close {
                fenced[i..=j].fill(true);
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    let tail_lines: Vec<usize> = lines
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, (_, l))| !l.trim().is_empty())
        .take(3)
        .map(|(idx, _)| idx)
        .collect();

    let mut out: Vec<u8> = text.as_bytes().to_vec();
    for (idx, &(line_start, line)) in lines.iter().enumerate() {
        let line_end = line_start + line.len();
        if fenced[idx] {
            out[line_start..line_end].fill(b' ');
            continue;
        }
        let trimmed = line.trim();
        if tail_lines.contains(&idx)
            && trimmed.len() >= 2
            && trimmed.starts_with('`')
            && trimmed.ends_with('`')
            && !trimmed[1..trimmed.len() - 1].contains('`')
        {
            continue;
        }
        let bytes = line.as_bytes();
        let mut k = 0usize;
        while k < bytes.len() {
            if bytes[k] == b'`' {
                match bytes[k + 1..].iter().position(|&b| b == b'`') {
                    Some(rel) => {
                        let j = k + 1 + rel;
                        out[line_start + k..=line_start + j].fill(b' ');
                        k = j + 1;
                    }
                    None => break,
                }
            } else {
                k += 1;
            }
        }
    }
    // Only whole UTF-8 sequences were replaced (backticks and newlines are ASCII boundaries).
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Parse an explicit structured worker stop tag (`[NEEDS_HUMAN: ...]`, `[EXHAUSTED: ...]`,
/// or `[ESCALATE_BROWSER: ...]`) from worker output.
pub fn parse_worker_stop_tag(output: &str) -> Option<WorkerStopTag> {
    let cleaned = strip_echoed_worker_preamble(output);
    let text = cleaned.as_ref();
    // Tags quoted inside inline code or fenced blocks are documentation, not stop signals
    // (job-4512c168's report quoted `[ESCALATE_BROWSER: …]` and raised a false browser-gate
    // action). Masking keeps byte offsets aligned with `text`.
    let upper = mask_markdown_code(text).to_ascii_uppercase();
    for (tag_prefix, kind_code) in [
        ("[NEEDS_HUMAN:", 0u8),
        ("[ESCALATE_BROWSER:", 1u8),
        ("[EXHAUSTED:", 2u8),
    ] {
        if let Some(start) = upper.rfind(tag_prefix) {
            let after_prefix = start + tag_prefix.len();
            let rest = &text[after_prefix..];
            let content = match rest.find(']') {
                Some(end) => rest[..end].trim(),
                None => rest.lines().next().unwrap_or("").trim(),
            };
            return match kind_code {
                0 => {
                    let (kind, reason) = if let Some((k, r)) = content.split_once('|') {
                        (k.trim().to_ascii_lowercase(), r.trim().to_string())
                    } else if let Some((k, r)) = content.split_once(':') {
                        (k.trim().to_ascii_lowercase(), r.trim().to_string())
                    } else if let Some((k, r)) = content.split_once(char::is_whitespace) {
                        (k.trim().to_ascii_lowercase(), r.trim().to_string())
                    } else {
                        (content.to_ascii_lowercase(), String::new())
                    };
                    let norm_kind = if kind.is_empty() {
                        "ambiguous".to_string()
                    } else {
                        kind
                    };
                    Some(WorkerStopTag::NeedsHuman {
                        kind: norm_kind,
                        reason,
                    })
                }
                1 => Some(WorkerStopTag::EscalateBrowser(content.to_string())),
                _ => Some(WorkerStopTag::Exhausted(content.to_string())),
            };
        }
    }
    None
}

/// Job statuses where the worker did not finish its task on its own (failed, timed out or cut
/// off; `stalled` is accepted for forward compatibility). Only these may trigger the
/// keyword-based browser-gate heuristic.
pub fn is_unsuccessful_job_status(status: &str) -> bool {
    matches!(status, "failed" | "timed_out" | "interrupted" | "stalled")
}

/// Detect whether a finished job should be re-delegated to `tau browser` (configured
/// `browser_backend`) because of a CAPTCHA or browser gate.
///
/// Structured signals only for successful jobs: an explicit `[ESCALATE_BROWSER: ...]` stop tag
/// always fires, but the keyword heuristic runs only when the worker failed, stalled or timed out
/// (see [`is_unsuccessful_job_status`]). A completed report that merely *mentions* CAPTCHAs
/// (e.g. a changelog or a bug-fix summary) must never raise a browser-gate action.
pub fn detect_browser_escalation_for_status(status: &str, output: &str) -> Option<String> {
    if let Some(WorkerStopTag::EscalateBrowser(reason)) = parse_worker_stop_tag(output) {
        return Some(if reason.is_empty() {
            "CAPTCHA / browser gate".to_string()
        } else {
            reason
        });
    }
    let worker_gave_up = matches!(
        parse_worker_stop_tag(output),
        Some(WorkerStopTag::Exhausted(_))
    );
    if !(is_unsuccessful_job_status(status) || worker_gave_up) {
        return None;
    }
    detect_browser_gate_keywords(output)
}

/// Keyword heuristic for unstructured CAPTCHA/browser-gate blocker text. Callers must gate this
/// on an unsuccessful worker exit; use [`detect_browser_escalation_for_status`].
fn detect_browser_gate_keywords(output: &str) -> Option<String> {
    let cleaned = strip_echoed_worker_preamble(output);
    let lower = cleaned.to_ascii_lowercase();
    let gate_signals = [
        "recaptcha",
        "hcaptcha",
        "cloudflare turnstile",
        "verify you are human",
        "captcha",
        "anti-bot challenge",
        "anti-bot gate",
        "bot challenge",
        "browser gate",
        "human verification",
    ];
    let blocker_signals = [
        "blocked",
        "cannot solve",
        "can't solve",
        "unable to",
        "gated",
        "stopped",
        "refused",
        "failed",
        "manual",
        "complete it",
        "click it",
        "hit a ",
        "encountered",
        "required",
        "verify you are human",
    ];
    let matched_gate = gate_signals.iter().find(|sig| lower.contains(**sig))?;
    if blocker_signals.iter().any(|b| lower.contains(b)) {
        Some((*matched_gate).to_string())
    } else {
        None
    }
}

/// Conservative heuristic detecting short premature-surrender / permission-seeking worker replies
/// (e.g. "Command failed. Would you like me to try another approach?").
///
/// Never triggers when an explicit `WorkerStopTag` is present or on long substantive reports.
pub fn detects_premature_surrender(output: &str) -> bool {
    let trimmed = output.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 600 {
        return false;
    }
    if parse_worker_stop_tag(trimmed).is_some() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let ask_phrases = [
        "would you like me to",
        "should i try",
        "should i retry",
        "should i proceed",
        "do you want me to",
        "want me to try",
        "want me to retry",
        "let me know if you want me to",
        "let me know if you'd like me to",
        "let me know how you'd like to proceed",
        "shall i try",
        "shall i proceed",
        "please confirm if you want me to",
    ];
    ask_phrases.iter().any(|p| lower.contains(p))
}

/// Build a minimal, secret-free environment for `--verify` commands so inherited daemon
/// variables (including `secrets.env` tokens) are never exposed to verification shells.
pub fn build_verify_command_env(
    workspace: &Path,
    run_as_user: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();

    let path = std::env::var("PATH")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "/usr/local/bin:/usr/bin:/bin".to_string());
    env.insert("PATH".to_string(), path);

    if let Some(home) = crate::agy_perms::resolve_target_home(run_as_user) {
        env.insert("HOME".to_string(), home.display().to_string());
    } else if run_as_user.is_none() {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                env.insert("HOME".to_string(), home);
            }
        }
    }

    let lang = std::env::var("LANG")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "en_US.UTF-8".to_string());
    env.insert("LANG".to_string(), lang);

    let term = std::env::var("TERM")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "dumb".to_string());
    env.insert("TERM".to_string(), term);

    if let Some(user) = run_as_user {
        env.insert("USER".to_string(), user.to_string());
    } else {
        if let Ok(user) = std::env::var("USER") {
            if !user.trim().is_empty() {
                env.insert("USER".to_string(), user);
            }
        }
        if let Ok(tmpdir) = std::env::var("TMPDIR") {
            if !tmpdir.trim().is_empty() {
                env.insert("TMPDIR".to_string(), tmpdir);
            }
        }
    }

    env.insert(
        "TAU_WORKSPACE".to_string(),
        workspace.display().to_string(),
    );
    env
}

pub(crate) async fn run_verify_command(
    workspace: &Path,
    cmd: &str,
    timeout_secs: u64,
    run_as_user: Option<&str>,
) -> (Option<i32>, String) {
    let env = build_verify_command_env(workspace, run_as_user);
    let mut command = if let Some(user) = run_as_user {
        #[cfg(unix)]
        {
            let mut c = tokio::process::Command::new("/usr/bin/sudo");
            c.arg("-n")
                .arg("-u")
                .arg(user)
                .arg("--")
                .arg("/bin/sh")
                .arg("-c")
                .arg(cmd);
            if workspace.is_dir() && std::fs::read_dir(workspace).is_ok() {
                c.current_dir(workspace);
            } else {
                c.current_dir("/tmp");
            }
            c
        }
        #[cfg(not(unix))]
        {
            return (
                None,
                format!("run_as_user ('{user}') is only supported on Unix platforms"),
            );
        }
    } else {
        let mut c = tokio::process::Command::new("/bin/sh");
        c.arg("-c").arg(cmd).current_dir(workspace);
        c
    };

    command
        .env_clear()
        .envs(&env)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    {
        command.process_group(0);
    }

    let fut = command.output();
    match tokio::time::timeout(Duration::from_secs(timeout_secs.max(1)), fut).await {
        Ok(Ok(out)) => {
            let code = out.status.code();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let mut combined = String::new();
            if !stdout.trim().is_empty() {
                combined.push_str(stdout.trim());
            }
            if !stderr.trim().is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(stderr.trim());
            }
            (code, truncate_report_excerpt(&combined, 2_000))
        }
        Ok(Err(err)) => (None, format!("failed to spawn verification command: {err}")),
        Err(_) => (
            None,
            format!("verification command timed out after {timeout_secs}s"),
        ),
    }
}

pub struct JobManager {
    db: Db,
    semaphore: Arc<Semaphore>,
    /// Reserved slot(s) for `tau browser` sub-jobs spawned by a *running* worker (depth 1, see
    /// [`check_browser_escalation_guard`]). The parent keeps its own slot while it `--wait`s, so
    /// drawing children from the shared pool deadlocks once every slot holds a waiting parent.
    browser_child_semaphore: Arc<Semaphore>,
    /// Reserved slot(s) for nested `tau delegate --wait` sub-jobs spawned by a *running* worker
    /// (depth 1, see [`check_nested_delegate_wait_guard`]) so a waiting worker never deadlocks
    /// behind itself when the main worker slots are full.
    delegate_child_semaphore: Arc<Semaphore>,
    runners: RwLock<HashMap<String, Weak<ProfileRunner>>>,
    active_jobs: Mutex<HashMap<String, ActiveJobControl>>,
    shutting_down: Arc<AtomicBool>,
    shutdown_rx: RwLock<Option<watch::Receiver<bool>>>,
    cohort_lock: Mutex<()>,
    cohort_claimed_ids: Mutex<HashSet<String>>,
    cohort_armed_timers: Mutex<HashSet<String>>,
    cohort_barrier_timeout_secs: Arc<AtomicU64>,
    peer_poll_interval_ms: Arc<AtomicU64>,
}

impl JobManager {
    pub fn new(db: Db, max_background_workers: usize) -> Self {
        Self {
            db,
            semaphore: Arc::new(Semaphore::new(max_background_workers.max(1))),
            browser_child_semaphore: Arc::new(Semaphore::new(RESERVED_BROWSER_CHILD_SLOTS)),
            delegate_child_semaphore: Arc::new(Semaphore::new(RESERVED_DELEGATE_CHILD_SLOTS)),
            runners: RwLock::new(HashMap::new()),
            active_jobs: Mutex::new(HashMap::new()),
            shutting_down: Arc::new(AtomicBool::new(false)),
            shutdown_rx: RwLock::new(None),
            cohort_lock: Mutex::new(()),
            cohort_claimed_ids: Mutex::new(HashSet::new()),
            cohort_armed_timers: Mutex::new(HashSet::new()),
            cohort_barrier_timeout_secs: Arc::new(AtomicU64::new(
                DEFAULT_COHORT_BARRIER_TIMEOUT_SECS,
            )),
            peer_poll_interval_ms: Arc::new(AtomicU64::new(DEFAULT_PEER_POLL_INTERVAL_MS)),
        }
    }

    /// Override the cohort barrier timeout in seconds (0 disables timeout flushing; useful for tests).
    pub fn set_cohort_barrier_timeout_secs(&self, secs: u64) {
        self.cohort_barrier_timeout_secs
            .store(secs, Ordering::SeqCst);
    }

    /// Override the remote peer job poller interval in milliseconds (useful for tests).
    pub fn set_peer_poll_interval_ms(&self, ms: u64) {
        self.peer_poll_interval_ms
            .store(ms.max(20), Ordering::SeqCst);
    }

    /// Attach the daemon's shutdown broadcast receiver so detached workers immediately observe
    /// graceful restarts and mark killed turns `interrupted` instead of `completed`.
    pub fn set_shutdown_rx(&self, rx: watch::Receiver<bool>) {
        if let Ok(mut guard) = self.shutdown_rx.write() {
            *guard = Some(rx);
        }
    }

    /// Explicitly flag the `JobManager` as shutting down (called before awaiting handles and
    /// killing ACP backend child processes).
    pub fn mark_shutting_down(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    /// Returns true if daemon shutdown is in progress.
    pub fn is_shutting_down(&self) -> bool {
        if self.shutting_down.load(Ordering::SeqCst) {
            return true;
        }
        self.shutdown_rx
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|rx| *rx.borrow()))
            .unwrap_or(false)
    }

    fn clone_shutdown_rx(&self) -> Option<watch::Receiver<bool>> {
        self.shutdown_rx.read().ok().and_then(|g| g.clone())
    }

    pub fn register_runner(&self, profile_name: String, runner: Weak<ProfileRunner>) {
        if let Ok(mut guard) = self.runners.write() {
            guard.insert(profile_name, runner);
        }
    }

    fn resolve_runner(&self, profile_name: &str) -> Result<Arc<ProfileRunner>> {
        let guard = self
            .runners
            .read()
            .map_err(|_| anyhow::anyhow!("JobManager runners lock poisoned"))?;
        let weak = guard
            .get(profile_name)
            .with_context(|| format!("profile '{profile_name}' is not registered in JobManager"))?;
        weak.upgrade()
            .with_context(|| format!("profile runner '{profile_name}' has shut down"))
    }

    pub async fn submit(self: &Arc<Self>, req: DelegateRequest) -> Result<DelegateAccepted> {
        if req.prompt.trim().is_empty() && req.attachments.is_empty() {
            bail!("background job prompt must not be empty");
        }
        let runner = self.resolve_runner(&req.profile_name)?;

        let workspace = match req.workspace {
            Some(ref ws) => runner
                .config
                .validate_workspace_switch(&runner.profile_cfg, ws)?,
            None => runner.resolve_effective_workspace(req.chat_id).await?,
        };

        let backend_pinned = req.backend_pinned;
        let backend_id = req
            .backend_override
            .clone()
            .or_else(|| runner.profile_cfg.worker_backend.clone())
            .unwrap_or_else(|| runner.profile_cfg.primary_backend.clone());
        if !runner.backends.contains_key(&backend_id) {
            bail!("unknown backend '{backend_id}'");
        }
        if backend_pinned {
            let Some(bcfg) = runner.config.raw.backends.get(&backend_id) else {
                bail!("unknown backend '{backend_id}'");
            };
            if !bcfg.allows_origin(&req.origin) {
                bail!(
                    "backend \"{backend_id}\" does not allow origin \"{}\" (allowed_origins: {:?})",
                    req.origin,
                    bcfg.allowed_origins
                );
            }
        }
        let model = match req
            .model_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(m) => Some(crate::models::resolve_model_choice(&runner.config, &backend_id, m).await?),
            None => None,
        };
        let resume_vendor_session_id = req
            .resume_vendor_session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| {
                runner
                    .config
                    .raw
                    .backends
                    .get(&backend_id)
                    .map(|cfg| crate::session::supports_warm_session_resume_id(cfg, s))
                    .unwrap_or_else(|| crate::session::is_resumable_vendor_session_id(s))
            })
            .map(ToString::to_string);
        // Only an explicitly pinned backend (`--backend`), an explicit `--model`, or a warm session
        // resume disables automatic failover; implicit defaults (including `tau browser` default
        // `browser_backend`) fall back cleanly across healthy `fallback_backends` when on cooldown.
        let allow_failover =
            !backend_pinned && model.is_none() && resume_vendor_session_id.is_none();
        // When not user-pinned, if the default worker backend is already in quota cooldown or
        // marked degraded, step cleanly to the first available configured fallback backend.
        let backend_id = if allow_failover {
            let candidates = crate::session::candidate_backend_order(
                &runner.profile_cfg,
                &req.origin,
                true,
                &backend_id,
                true,
            );
            let mut picked = None;
            for cand in candidates {
                let Some(bcfg) = runner.config.raw.backends.get(&cand) else {
                    continue;
                };
                if !runner.backends.contains_key(&cand) || !bcfg.allows_origin(&req.origin) {
                    continue;
                }
                if runner.is_backend_degraded(&cand) {
                    continue;
                }
                if self
                    .db
                    .is_backend_in_cooldown(cand.clone())
                    .await
                    .ok()
                    .flatten()
                    .is_some()
                {
                    continue;
                }
                picked = Some(cand);
                break;
            }
            picked.unwrap_or(backend_id)
        } else {
            backend_id
        };
        let cohort_id = req
            .cohort_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let card_id = req
            .card_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let auto_resume_attempts = req.auto_resume_attempts;
        let created_at = unix_now();
        let resume_deadline = req
            .resume_deadline
            .or(Some(created_at + DEFAULT_RESUME_DEADLINE_SECS));

        let job_id = format!("job-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let prompt_preview = make_prompt_preview(&req.prompt, 120);
        let prompt_full = req.prompt.clone();
        let is_browser_job = is_browser_job_prompt(&req.prompt);
        let thread_id = normalize_thread_id(req.thread_id);
        let slot_pool = Arc::clone(&self.semaphore);
        let initial_status_pool_free = slot_pool.available_permits() > 0;
        let initial_status = if initial_status_pool_free {
            "running"
        } else {
            "queued"
        };

        let caller_job_id = req
            .caller_job_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut uses_browser_child_slot = false;
        let mut uses_delegate_child_slot = false;
        if let Some(ref caller_id) = caller_job_id {
            let caller = self
                .db
                .get_background_job(caller_id.clone())
                .await
                .ok()
                .flatten();
            if is_browser_job {
                let children = self
                    .db
                    .list_background_jobs_by_parent(caller_id.clone())
                    .await
                    .unwrap_or_default();
                let browser_children = children
                    .iter()
                    .filter(|c| c.prompt_full.as_deref().is_some_and(is_browser_job_prompt))
                    .count();
                check_browser_escalation_guard(true, caller.as_ref(), browser_children)
                    .map_err(|e| anyhow::anyhow!(e))?;
                uses_browser_child_slot = caller
                    .as_ref()
                    .is_some_and(|c| is_non_terminal_job_status(&c.status));
            } else if req.wait {
                let caller_is_child = self
                    .active_jobs
                    .lock()
                    .await
                    .get(caller_id)
                    .is_some_and(|c| c.uses_child_slot);
                uses_delegate_child_slot =
                    check_nested_delegate_wait_guard(req.wait, caller.as_ref(), caller_is_child)
                        .map_err(|e| anyhow::anyhow!(e))?;
            }
        }
        let uses_child_slot = uses_browser_child_slot || uses_delegate_child_slot;
        let slot_pool = if uses_browser_child_slot {
            Arc::clone(&self.browser_child_semaphore)
        } else if uses_delegate_child_slot {
            Arc::clone(&self.delegate_child_semaphore)
        } else {
            slot_pool
        };
        let initial_status = if uses_child_slot {
            if slot_pool.available_permits() > 0 {
                "running"
            } else {
                "queued"
            }
        } else {
            initial_status
        };

        let (parent_job_id, attempt) = match req
            .retry_of
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            // A worker's own `--retry-of $TAU_JOB_ID` browser sub-job is a child, not a retry.
            .filter(|p| !(is_browser_job && caller_job_id.as_deref() == Some(*p)))
        {
            Some(parent_id) => {
                let parent = self
                    .db
                    .get_background_job(parent_id.to_string())
                    .await
                    .ok()
                    .flatten();
                let next_attempt = parent
                    .map(|p| p.attempt.saturating_add(1).max(2))
                    .unwrap_or(2);
                (Some(parent_id.to_string()), next_attempt)
            }
            None => (caller_job_id.clone(), 1u8),
        };

        let persistence_cfg = runner.profile_cfg.persistence.clone();
        let verify_cmd = req
            .verify_cmd
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let done_when = req
            .done_when
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let effective_max_nudges = req
            .max_nudges
            .unwrap_or(persistence_cfg.max_worker_nudges)
            .min(MAX_WORKER_NUDGES_CAP);
        let browser_backend =
            crate::browser::default_browser_backend(&runner.config.raw, &req.profile_name);
        let mut prepared_prompt = build_worker_prompt_with_browser(
            &req.prompt,
            &persistence_cfg,
            done_when.as_deref(),
            verify_cmd.as_deref(),
            Some(WorkerBrowserHint {
                profile_name: &req.profile_name,
                browser_backend: browser_backend.as_deref(),
            }),
        );
        // 0-LLM standing-intent recall at worker dispatch: match active standing intents against
        // the delegated prompt + referenced file paths/URLs/attachments and track injected IDs so
        // mid-turn live recall in this worker never repeats them.
        let mut dispatch_intent_haystack = req.prompt.clone();
        for att in &req.attachments {
            dispatch_intent_haystack.push(' ');
            dispatch_intent_haystack.push_str(&att.display().to_string());
        }
        let empty_seen = HashSet::new();
        let dispatch_injected_ids: HashSet<String> = if let Some((intent_block, included_ids)) =
            crate::memory::match_and_format_standing_intents_excluding(
                &self.db,
                &req.profile_name,
                &dispatch_intent_haystack,
                created_at,
                &empty_seen,
            )
            .await
        {
            prepared_prompt = format!("{intent_block}\n\n{prepared_prompt}");
            included_ids.into_iter().collect()
        } else {
            HashSet::new()
        };
        let job_injected_intents = Arc::new(Mutex::new(dispatch_injected_ids));

        let mut initial_events = VecDeque::with_capacity(MAX_JOB_PROGRESS_EVENTS);
        initial_events.push_back(JobProgressEvent {
            ts: created_at,
            kind: "lifecycle".to_string(),
            summary: "queued".to_string(),
        });
        let state = Arc::new(Mutex::new(ActiveJobState {
            status: "queued".to_string(),
            queued_prompt: Some(prepared_prompt),
            prompt_preview: prompt_preview.clone(),
            pending_steer: None,
            cancel_reason: CancelReason::None,
            created_at,
            started_at: None,
            current_activity: Some("queued".to_string()),
            recent_events: initial_events,
            output_tail: None,
            workspace: workspace.clone(),
            last_tail_flush: None,
            last_tool: None,
        }));
        let interrupt_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let steer_notify = Arc::new(Notify::new());

        // Insert into `active_jobs` BEFORE persisting to SQLite so live readers never observe
        // a newly-inserted DB row as missing from `active_jobs`.
        self.active_jobs.lock().await.insert(
            job_id.clone(),
            ActiveJobControl {
                profile_name: req.profile_name.clone(),
                chat_id: req.chat_id,
                thread_id,
                state: Arc::clone(&state),
                interrupt_flag: Arc::clone(&interrupt_flag),
                cancel_notify: Arc::clone(&cancel_notify),
                steer_notify: Arc::clone(&steer_notify),
                uses_child_slot,
            },
        );

        if let Err(err) = self
            .db
            .insert_background_job(BackgroundJobRow {
                job_id: job_id.clone(),
                profile_name: req.profile_name.clone(),
                chat_id: req.chat_id,
                thread_id,
                backend_id: backend_id.clone(),
                workspace: workspace.display().to_string(),
                prompt_preview: prompt_preview.clone(),
                status: "queued".to_string(),
                result_path: None,
                result_preview: None,
                delivered_to_chat: false,
                injected_to_context: false,
                created_at,
                started_at: None,
                finished_at: None,
                notify: req.notify,
                parent_job_id,
                attempt,
                cohort_id: cohort_id.clone(),
                remote_peer: None,
                remote_job_id: None,
                vendor_session_id: resume_vendor_session_id.clone(),
                tool_calls_count: 0,
                auto_resume_attempts,
                resume_deadline,
                last_tool: None,
                card_id: card_id.clone(),
                prompt_full: Some(prompt_full),
                model: model.clone(),
            })
            .await
        {
            self.active_jobs.lock().await.remove(&job_id);
            return Err(err);
        }

        let manager = Arc::clone(self);
        let job_id_bg = job_id.clone();
        let initial_attachments = req.attachments;
        let chat_id = req.chat_id;
        let notify = req.notify;
        let origin = req.origin;
        let profile_name = req.profile_name;
        let mut shutdown_rx_bg = self.clone_shutdown_rx();

        tokio::spawn(async move {
            let wait_shutdown = async {
                if manager.is_shutting_down() {
                    return;
                }
                match shutdown_rx_bg.as_mut() {
                    Some(rx) => loop {
                        if *rx.borrow() {
                            return;
                        }
                        if rx.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    },
                    None => std::future::pending::<()>().await,
                }
            };

            let permit = tokio::select! {
                _ = wait_shutdown => {
                    let _ = manager.db.finish_background_job(
                        job_id_bg.clone(),
                        "interrupted".to_string(),
                        None,
                        Some("⚠️ Interrupted by a tau restart.".to_string()),
                        false,
                        unix_now(),
                    ).await;
                    manager.active_jobs.lock().await.remove(&job_id_bg);
                    return;
                }
                _ = cancel_notify.notified() => {
                    let is_user_cancel = {
                        let st = state.lock().await;
                        st.cancel_reason == CancelReason::UserCancel
                    };
                    if is_user_cancel {
                        let _ = manager.db.finish_background_job(
                            job_id_bg.clone(),
                            "cancelled".to_string(),
                            None,
                            Some("Cancelled before start.".to_string()),
                            false,
                            unix_now(),
                        ).await;
                        manager.active_jobs.lock().await.remove(&job_id_bg);
                        return;
                    }
                    match slot_pool.clone().acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => {
                            manager.active_jobs.lock().await.remove(&job_id_bg);
                            return;
                        }
                    }
                }
                res = slot_pool.clone().acquire_owned() => {
                    match res {
                        Ok(p) => p,
                        Err(_) => {
                            manager.active_jobs.lock().await.remove(&job_id_bg);
                            return;
                        }
                    }
                }
            };

            if manager.is_shutting_down() {
                drop(permit);
                let _ = manager
                    .db
                    .finish_background_job(
                        job_id_bg.clone(),
                        "interrupted".to_string(),
                        None,
                        Some("⚠️ Interrupted by a tau restart.".to_string()),
                        false,
                        unix_now(),
                    )
                    .await;
                manager.active_jobs.lock().await.remove(&job_id_bg);
                return;
            }

            let started_at = unix_now();
            let (initial_text, mut current_preview) = {
                let mut st = state.lock().await;
                if st.cancel_reason == CancelReason::UserCancel {
                    drop(st);
                    drop(permit);
                    let _ = manager
                        .db
                        .finish_background_job(
                            job_id_bg.clone(),
                            "cancelled".to_string(),
                            None,
                            Some("Cancelled before start.".to_string()),
                            false,
                            unix_now(),
                        )
                        .await;
                    manager.active_jobs.lock().await.remove(&job_id_bg);
                    return;
                }
                st.status = "running".to_string();
                st.started_at = Some(started_at);
                st.current_activity = Some("thinking".to_string());
                st.push_event(started_at, "lifecycle", "started".to_string(), false);
                let mut text = st.queued_prompt.take().unwrap_or_default();
                if let Some(extra) = st.pending_steer.take() {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&extra);
                    st.prompt_preview = make_prompt_preview(&text, 120);
                }
                st.cancel_reason = CancelReason::None;
                interrupt_flag.store(false, Ordering::SeqCst);
                (text, st.prompt_preview.clone())
            };

            match manager
                .db
                .mark_background_job_running(job_id_bg.clone(), started_at)
                .await
            {
                Ok(true) => {}
                _ => {
                    drop(permit);
                    manager.active_jobs.lock().await.remove(&job_id_bg);
                    return;
                }
            }

            info!(
                profile = %profile_name,
                job_id = %job_id_bg,
                backend = %backend_id,
                workspace = %workspace.display(),
                attempt,
                "starting detached background worker job"
            );

            let before_snap = {
                let ws_snap = workspace.clone();
                tokio::task::spawn_blocking(move || WorkspaceLearningSnapshot::capture(&ws_snap))
                    .await
                    .unwrap_or_default()
            };

            let initial_input = PromptInput {
                text: initial_text,
                attachments: initial_attachments,
            };
            let mut current_input = initial_input.clone();
            let mut warm_session: Option<SessionHandle> = None;
            let mut initial_resume_vs = resume_vendor_session_id.clone();
            let mut job_tool_calls: u32 = 0;
            let mut used_backend = backend_id.clone();
            let mut retried_empty = false;
            let mut nudged_empty_after_tools = false;
            let mut nudges_used: u8 = 0;
            let watchdog_pivoted = Arc::new(AtomicBool::new(false));
            let total_timeout_secs = persistence_cfg
                .effective_job_total_timeout_secs(runner.profile_cfg.turn_timeout_secs);
            let job_deadline = Instant::now() + Duration::from_secs(total_timeout_secs);

            let (final_status, full_body, skip_delivery) = loop {
                let remaining_secs = job_deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs();
                if remaining_secs == 0 {
                    let mut st = state.lock().await;
                    st.pending_steer = None;
                    st.status = "finishing".to_string();
                    break (
                        "timed_out".to_string(),
                        format!(
                            "⏱ Background job exceeded total wall-clock budget ({total_timeout_secs}s)."
                        ),
                        false,
                    );
                }
                let turn_timeout_cap = remaining_secs
                    .min(runner.profile_cfg.turn_timeout_secs)
                    .max(1);

                let turn_resume_vs = if warm_session.is_none() {
                    initial_resume_vs.take()
                } else {
                    None
                };
                let run_res = runner
                    .execute_background_job_turn(
                        &job_id_bg,
                        chat_id,
                        &origin,
                        &used_backend,
                        &workspace,
                        current_input.clone(),
                        warm_session.clone(),
                        turn_resume_vs,
                        Arc::clone(&interrupt_flag),
                        Arc::clone(&steer_notify),
                        Some(turn_timeout_cap),
                        Arc::clone(&watchdog_pivoted),
                        allow_failover,
                        Some(Arc::clone(&job_injected_intents)),
                    )
                    .await;

                match run_res {
                    Ok(BackgroundJobRunResult {
                        output,
                        timed_out,
                        cancelled: turn_cancelled,
                        failed,
                        empty_output,
                        loop_detected,
                        backend_id: used_b,
                        tool_calls,
                        session,
                        ..
                    }) => {
                        job_tool_calls = job_tool_calls.saturating_add(tool_calls);
                        if job_tool_calls > 0 {
                            let last_tool_snap = state.lock().await.last_tool.clone();
                            let _ = manager
                                .db
                                .update_background_job_progress_meta(
                                    job_id_bg.clone(),
                                    job_tool_calls,
                                    last_tool_snap,
                                )
                                .await;
                        }
                        if used_b != used_backend {
                            used_backend = used_b;
                            let _ = manager
                                .db
                                .update_background_job_backend(
                                    job_id_bg.clone(),
                                    used_backend.clone(),
                                )
                                .await;
                        }
                        if let Some(sess) = session {
                            let resumable_vs = runner
                                .config
                                .raw
                                .backends
                                .get(&used_backend)
                                .map(|cfg| crate::session::supports_warm_session_resume(cfg, &sess))
                                .unwrap_or_else(|| {
                                    crate::session::is_resumable_vendor_session_id(
                                        &sess.vendor_session_id,
                                    )
                                });
                            if resumable_vs {
                                let _ = manager
                                    .db
                                    .update_background_job_vendor_session(
                                        job_id_bg.clone(),
                                        sess.vendor_session_id.clone(),
                                    )
                                    .await;
                            }
                            warm_session = Some(sess);
                        }

                        let body_raw = output.unwrap_or_default();
                        let is_empty = empty_output || is_empty_job_output(&body_raw);

                        // Part A(1): If daemon shutdown started while this worker was running,
                        // never mark an empty/cancelled/errored exit as `completed` — persist
                        // `interrupted` with delivered=false/injected=false and skip in-process
                        // delivery so startup reconciliation delivers cleanly after restart.
                        if manager.is_shutting_down()
                            && (is_empty || failed || turn_cancelled || timed_out || loop_detected)
                        {
                            let mut st = state.lock().await;
                            st.pending_steer = None;
                            st.status = "finishing".to_string();
                            warn!(
                                profile = %profile_name,
                                job_id = %job_id_bg,
                                is_empty,
                                failed,
                                turn_cancelled,
                                timed_out,
                                "background worker ended during tau shutdown; marking interrupted"
                            );
                            break (
                                "interrupted".to_string(),
                                "⚠️ Interrupted by a tau restart.".to_string(),
                                true,
                            );
                        }

                        // Part B(4): Active anti-thrash hard abort (`loop_detected`).
                        if loop_detected {
                            let mut st = state.lock().await;
                            st.pending_steer = None;
                            st.status = "finishing".to_string();
                            let msg = if is_empty {
                                "⚠️ Worker aborted (loop_detected): repeated tool loop after pivot steer.".to_string()
                            } else {
                                body_raw
                            };
                            break ("failed".to_string(), msg, false);
                        }

                        // Atomically inspect cancel/steer state and pivot on the warm session
                        // when a human/orchestrator/watchdog steer arrived.
                        let (user_cancelled, next_steer): (bool, Option<(String, String)>) = {
                            let mut st = state.lock().await;
                            if st.cancel_reason == CancelReason::UserCancel {
                                st.pending_steer = None;
                                st.status = "finishing".to_string();
                                (true, None)
                            } else if timed_out || failed {
                                st.pending_steer = None;
                                st.status = "finishing".to_string();
                                (false, None)
                            } else if let Some(steer_msg) = st.pending_steer.take() {
                                st.cancel_reason = CancelReason::None;
                                interrupt_flag.store(false, Ordering::SeqCst);
                                let updated_preview = make_prompt_preview(
                                    &format!("{} [steered: {}]", st.prompt_preview, steer_msg),
                                    120,
                                );
                                st.prompt_preview = updated_preview.clone();
                                st.current_activity = Some("thinking".to_string());
                                st.push_event(
                                    unix_now(),
                                    "lifecycle",
                                    format!("steered: {}", make_prompt_preview(&steer_msg, 64)),
                                    false,
                                );
                                (false, Some((steer_msg, updated_preview)))
                            } else {
                                (false, None)
                            }
                        };

                        let can_warm_resume = warm_session
                            .as_ref()
                            .zip(runner.config.raw.backends.get(&used_backend))
                            .is_some_and(|(s, cfg)| {
                                crate::session::supports_warm_session_resume(cfg, s)
                            });

                        if let Some((steer_msg, updated_preview)) = next_steer {
                            current_preview = updated_preview.clone();
                            let _ = manager
                                .db
                                .update_background_job_prompt_preview(
                                    job_id_bg.clone(),
                                    updated_preview,
                                )
                                .await;
                            if can_warm_resume {
                                info!(
                                    profile = %profile_name,
                                    job_id = %job_id_bg,
                                    vendor_session_id = ?warm_session.as_ref().map(|s| s.vendor_session_id.as_str()),
                                    "continuing background job on warm session with steered prompt"
                                );
                                current_input = PromptInput {
                                    text: steer_msg,
                                    attachments: Vec::new(),
                                };
                            } else {
                                info!(
                                    profile = %profile_name,
                                    job_id = %job_id_bg,
                                    backend = %used_backend,
                                    "continuing stateless background job with original task + steered update"
                                );
                                current_input = PromptInput {
                                    text: format!(
                                        "{}

[Steer update — previous stateless attempt was interrupted]
{}",
                                        initial_input.text, steer_msg
                                    ),
                                    attachments: initial_input.attachments.clone(),
                                };
                            }
                            continue;
                        }

                        if user_cancelled || turn_cancelled {
                            let mut st = state.lock().await;
                            st.status = "finishing".to_string();
                            let body = if is_empty {
                                "🚫 Turn cancelled.".to_string()
                            } else {
                                body_raw
                            };
                            break ("cancelled".to_string(), body, false);
                        }
                        if timed_out {
                            let body = if is_empty {
                                "⏱ Turn timed out and was cancelled.".to_string()
                            } else {
                                body_raw
                            };
                            break ("timed_out".to_string(), body, false);
                        }
                        if failed {
                            let body = if is_empty {
                                "⚠️ Worker failed with no output.".to_string()
                            } else {
                                body_raw
                            };
                            break ("failed".to_string(), body, false);
                        }

                        // Part A(1): Empty-output guard — NEVER mark empty / "(no text response)"
                        // worker output as `completed`.
                        if is_empty {
                            let remaining_after = job_deadline
                                .saturating_duration_since(Instant::now())
                                .as_secs();
                            if job_tool_calls == 0
                                && !retried_empty
                                && !manager.is_shutting_down()
                                && remaining_after >= 30
                            {
                                retried_empty = true;
                                warn!(
                                    profile = %profile_name,
                                    job_id = %job_id_bg,
                                    "worker exited with empty output and 0 tool calls; retrying once on a fresh session"
                                );
                                if let Some(ref sess) = warm_session.take() {
                                    runner.close_background_job_session(sess).await;
                                }
                                {
                                    let mut st = state.lock().await;
                                    st.current_activity =
                                        Some("retrying after empty response".to_string());
                                    st.push_event(
                                        unix_now(),
                                        "lifecycle",
                                        "empty output (0 tools); retrying once on fresh session"
                                            .to_string(),
                                        false,
                                    );
                                }
                                current_input = initial_input.clone();
                                continue;
                            }

                            // 1-shot warm-session summary nudge when tool calls occurred (`tool_calls > 0`)
                            // and the worker exited with empty final text (no cold replay of side effects).
                            if job_tool_calls > 0
                                && !nudged_empty_after_tools
                                && can_warm_resume
                                && !manager.is_shutting_down()
                                && remaining_after >= 30
                            {
                                nudged_empty_after_tools = true;
                                warn!(
                                    profile = %profile_name,
                                    job_id = %job_id_bg,
                                    tool_calls = job_tool_calls,
                                    "worker exited with empty output after tool calls; sending 1-shot warm summary nudge"
                                );
                                {
                                    let mut st = state.lock().await;
                                    st.current_activity = Some(
                                        "nudging worker for final summary".to_string(),
                                    );
                                    st.push_event(
                                        unix_now(),
                                        "lifecycle",
                                        format!(
                                            "empty output after {job_tool_calls} tool call(s); sending 1-shot warm summary nudge"
                                        ),
                                        false,
                                    );
                                }
                                current_input = PromptInput {
                                    text: crate::retry::build_empty_after_tools_nudge(
                                        job_tool_calls,
                                    ),
                                    attachments: Vec::new(),
                                };
                                continue;
                            }

                            let mut st = state.lock().await;
                            st.status = "finishing".to_string();
                            let diag = if job_tool_calls == 0 {
                                "⚠️ Worker exited with no text response after retry (0 tool calls)."
                                    .to_string()
                            } else {
                                format!(
                                    "⚠️ Worker exited with no text response after {job_tool_calls} tool call(s). Verify whether partial side effects occurred before retrying."
                                )
                            };
                            break ("failed".to_string(), diag, false);
                        }

                        // Explicit stop tags bypass nudges immediately so genuine human gates,
                        // browser escalations, or exhausted runs never thrash.
                        if parse_worker_stop_tag(&body_raw).is_some() {
                            let mut st = state.lock().await;
                            st.status = "finishing".to_string();
                            break ("completed".to_string(), body_raw, false);
                        }

                        // Part B(2): Optional automated `--verify` command gate.
                        if let Some(ref vc) = verify_cmd {
                            let remaining_before_verify = job_deadline
                                .saturating_duration_since(Instant::now())
                                .as_secs();
                            {
                                let mut st = state.lock().await;
                                st.current_activity = Some(format!(
                                    "verifying: {}",
                                    make_prompt_preview(vc, 50)
                                ));
                                st.push_event(
                                    unix_now(),
                                    "lifecycle",
                                    format!("running verify: {}", make_prompt_preview(vc, 50)),
                                    false,
                                );
                            }
                            let verify_timeout = remaining_before_verify.clamp(5, 120);
                            let (exit_code, verify_out) = run_verify_command(
                                &workspace,
                                vc,
                                verify_timeout,
                                runner.profile_cfg.run_as_user.as_deref(),
                            )
                            .await;
                            if let Some(ref cid) = card_id {
                                let board_path = resolve_board_db_path_for_config(&runner.config);
                                let cid_owned = cid.clone();
                                let vc_owned = vc.clone();
                                let out_owned = verify_out.clone();
                                let ws_head = workspace.clone();
                                let actor = format!("job:{job_id_bg}");
                                let _ = tokio::task::spawn_blocking(move || {
                                    let head = capture_git_short_head(&ws_head);
                                    if let Ok(store) = BoardStore::open(&board_path) {
                                        let _ = store.record_verify_proof(
                                            &cid_owned,
                                            &vc_owned,
                                            exit_code,
                                            &out_owned,
                                            head.as_deref(),
                                            &actor,
                                        );
                                    }
                                })
                                .await;
                            }
                            if exit_code == Some(0) {
                                let mut st = state.lock().await;
                                st.push_event(
                                    unix_now(),
                                    "lifecycle",
                                    "verification passed (exit 0)".to_string(),
                                    false,
                                );
                                st.status = "finishing".to_string();
                                break ("completed".to_string(), body_raw, false);
                            }

                            let code_label = exit_code
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "timeout/spawn-error".to_string());
                            let remaining_after_verify = job_deadline
                                .saturating_duration_since(Instant::now())
                                .as_secs();
                            let cancelled_during_verify = {
                                state.lock().await.cancel_reason == CancelReason::UserCancel
                            };
                            if nudges_used < effective_max_nudges
                                && remaining_after_verify >= 60
                                && !manager.is_shutting_down()
                                && !cancelled_during_verify
                            {
                                nudges_used += 1;
                                {
                                    let mut st = state.lock().await;
                                    st.current_activity = Some(format!(
                                        "retrying after verify fail ({nudges_used}/{effective_max_nudges})"
                                    ));
                                    st.push_event(
                                        unix_now(),
                                        "lifecycle",
                                        format!(
                                            "verify failed (exit {code_label}); nudge {nudges_used}/{effective_max_nudges}"
                                        ),
                                        false,
                                    );
                                }
                                let nudge_text = build_verify_failure_nudge(
                                    vc,
                                    &code_label,
                                    &verify_out,
                                    nudges_used,
                                    effective_max_nudges,
                                    persistence_cfg.require_distinct_approach,
                                    done_when.as_deref(),
                                );
                                current_input = PromptInput {
                                    text: nudge_text,
                                    attachments: Vec::new(),
                                };
                                continue;
                            }

                            let mut st = state.lock().await;
                            st.status = "finishing".to_string();
                            let failed_body = format!(
                                "{body_raw}\n\n---\n⚠️ Verification command `{vc}` failed (exit {code_label}) after {nudges_used} nudge(s):\n{verify_out}"
                            );
                            break ("failed".to_string(), failed_body, false);
                        }

                        // Part B(2): Premature-surrender / permission-seeking continuation nudge.
                        let remaining_after = job_deadline
                            .saturating_duration_since(Instant::now())
                            .as_secs();
                        if detects_premature_surrender(&body_raw)
                            && nudges_used < effective_max_nudges
                            && remaining_after >= 60
                            && !manager.is_shutting_down()
                        {
                            nudges_used += 1;
                            {
                                let mut st = state.lock().await;
                                st.current_activity = Some(format!(
                                    "continuing autonomously ({nudges_used}/{effective_max_nudges})"
                                ));
                                st.push_event(
                                    unix_now(),
                                    "lifecycle",
                                    format!(
                                        "premature stop detected; nudge {nudges_used}/{effective_max_nudges}"
                                    ),
                                    false,
                                );
                            }
                            let nudge_text = build_premature_surrender_nudge(
                                nudges_used,
                                effective_max_nudges,
                                persistence_cfg.require_distinct_approach,
                                done_when.as_deref(),
                            );
                            current_input = PromptInput {
                                text: nudge_text,
                                attachments: Vec::new(),
                            };
                            continue;
                        }

                        let mut st = state.lock().await;
                        st.status = "finishing".to_string();
                        break ("completed".to_string(), body_raw, false);
                    }
                    Err(err) => {
                        let (is_shutdown, user_cancelled) = {
                            let mut st = state.lock().await;
                            st.pending_steer = None;
                            st.status = "finishing".to_string();
                            (
                                manager.is_shutting_down(),
                                st.cancel_reason == CancelReason::UserCancel,
                            )
                        };
                        if is_shutdown {
                            break (
                                "interrupted".to_string(),
                                "⚠️ Interrupted by a tau restart.".to_string(),
                                true,
                            );
                        }
                        let st = if user_cancelled {
                            "cancelled"
                        } else {
                            "failed"
                        };
                        break (st.to_string(), format!("Error: {err}"), false);
                    }
                }
            };

            if let Some(ref sess) = warm_session {
                runner.close_background_job_session(sess).await;
            }

            drop(permit);

            let finished_at = unix_now();
            let elapsed_secs = (finished_at - started_at).max(0);

            if used_backend != backend_id {
                let _ = manager
                    .db
                    .update_background_job_backend(job_id_bg.clone(), used_backend.clone())
                    .await;
            }

            let report_model = {
                let chosen = manager
                    .db
                    .get_background_job(job_id_bg.clone())
                    .await
                    .ok()
                    .flatten()
                    .and_then(|r| r.model)
                    .filter(|_| used_backend == backend_id);
                chosen.or_else(|| {
                    runner.config.raw.backends.get(&used_backend).and_then(|b| {
                        crate::models::profile_default_model(&runner.profile_cfg, &used_backend, b)
                    })
                })
            };
            let result_path = match write_job_result_file(
                &workspace,
                JobResultFileMeta {
                    job_id: &job_id_bg,
                    profile_name: &profile_name,
                    backend_id: &used_backend,
                    model: report_model.as_deref(),
                    status: &final_status,
                    prompt_preview: &current_preview,
                },
                &full_body,
            )
            .await
            {
                Ok(p) => Some(p.display().to_string()),
                Err(err) => {
                    warn!(job_id = %job_id_bg, error = %err, "failed to write background job output file");
                    None
                }
            };

            let result_preview = make_prompt_preview(&full_body, 300);

            // Phase 1 self-healing signal hooks: terminal failures + [FRICTION: ...] tags.
            // Explicitly ignores shutdown `interrupted`, `cancelled`, and `[NEEDS_HUMAN: ...]`.
            if !skip_delivery
                && final_status != "cancelled"
                && final_status != "interrupted"
                && runner.config.raw.self_heal.mode.detect_enabled()
            {
                let driver = runner
                    .config
                    .raw
                    .backends
                    .get(&used_backend)
                    .map(crate::bugs::driver_name_for_backend)
                    .unwrap_or("unknown");
                let ev_ref = result_path
                    .clone()
                    .unwrap_or_else(|| format!(".tau-jobs/{job_id_bg}.md"));

                for friction_text in crate::bugs::parse_worker_friction_tags(&full_body) {
                    let mut fsig = crate::bugs::BugSignalInput::new(
                        crate::bugs::SIGNAL_FRICTION,
                        profile_name.clone(),
                        used_backend.clone(),
                        driver,
                        friction_text.clone(),
                        "worker_friction",
                    );
                    fsig.evidence_ref = ev_ref.clone();
                    fsig.excerpt = friction_text;
                    let _ = crate::bugs::maybe_record_signal_for_config(
                        &runner.config,
                        &manager.db,
                        fsig,
                    )
                    .await;
                }

                let is_needs_human = matches!(
                    parse_worker_stop_tag(&full_body),
                    Some(WorkerStopTag::NeedsHuman { .. })
                );
                let is_empty_after_tools = final_status == "completed"
                    && is_empty_job_output(&full_body)
                    && job_tool_calls > 0;
                let is_terminal_failure = matches!(
                    final_status.as_str(),
                    "failed" | "timed_out" | "loop_detected"
                ) || is_empty_after_tools;
                if is_terminal_failure && !is_needs_human {
                    let effective_status = if is_empty_after_tools {
                        "empty_after_tools"
                    } else {
                        final_status.as_str()
                    };
                    let (source_hint, non_retryable) = crate::bugs::classify_worker_failure_hint(
                        effective_status,
                        &full_body,
                        job_tool_calls,
                        attempt,
                    );
                    let mut wsig = crate::bugs::BugSignalInput::new(
                        crate::bugs::SIGNAL_WORKER_FAILURE,
                        profile_name.clone(),
                        used_backend.clone(),
                        driver,
                        if full_body.trim().is_empty() {
                            format!(
                                "Worker ended with empty output after {job_tool_calls} tool call(s)"
                            )
                        } else {
                            result_preview.clone()
                        },
                        source_hint,
                    );
                    wsig.non_retryable = non_retryable;
                    wsig.evidence_ref = ev_ref;
                    wsig.excerpt = if full_body.trim().is_empty() {
                        format!(
                            "status={effective_status} tool_calls={job_tool_calls} attempt={attempt}"
                        )
                    } else {
                        full_body.clone()
                    };
                    let _ = crate::bugs::maybe_record_signal_for_config(
                        &runner.config,
                        &manager.db,
                        wsig,
                    )
                    .await;
                }
            }

            if skip_delivery {
                let tail_snap = state.lock().await.output_tail.clone();
                if let Some(ref tail) = tail_snap {
                    let ws_tail = workspace.clone();
                    let jid_tail = job_id_bg.clone();
                    let tail_owned = tail.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = write_job_tail_file(&ws_tail, &jid_tail, &tail_owned);
                    })
                    .await;
                }
                let _ = manager
                    .db
                    .finish_background_job(
                        job_id_bg.clone(),
                        final_status.clone(),
                        result_path.clone(),
                        Some(result_preview),
                        false,
                        finished_at,
                    )
                    .await;
                let _ = manager
                    .db
                    .set_background_job_injected(job_id_bg.clone(), false)
                    .await;
                manager.active_jobs.lock().await.remove(&job_id_bg);
                info!(
                    profile = %profile_name,
                    job_id = %job_id_bg,
                    status = %final_status,
                    elapsed_secs,
                    "background worker interrupted by shutdown; deferred delivery to startup reconciliation"
                );
                return;
            }

            let max_orch_retries = persistence_cfg.effective_max_orchestrator_retries();

            if cohort_id.is_some() {
                // Persist terminal status & drop from active_jobs BEFORE evaluating the cohort barrier.
                let _ = manager
                    .db
                    .finish_background_job(
                        job_id_bg.clone(),
                        final_status.clone(),
                        result_path.clone(),
                        Some(result_preview),
                        false,
                        finished_at,
                    )
                    .await;
                manager.active_jobs.lock().await.remove(&job_id_bg);

                if notify && chat_id != 0 {
                    if let Some(ref cid) = cohort_id {
                        let is_urgent_blocker = final_status == "timed_out"
                            || matches!(
                                parse_worker_stop_tag(&full_body),
                                Some(
                                    WorkerStopTag::NeedsHuman { .. }
                                        | WorkerStopTag::EscalateBrowser(_)
                                )
                            );
                        manager
                            .handle_cohort_job_settled(
                                &runner,
                                cid,
                                chat_id,
                                thread_id,
                                is_urgent_blocker,
                            )
                            .await;
                    }
                }
            } else if notify && chat_id != 0 && runner.profile_cfg.job_completion == JobCompletionMode::Direct {
                let direct_msg = format_job_completion_telegram(
                    &job_id_bg,
                    &final_status,
                    elapsed_secs,
                    &current_preview,
                    &full_body,
                    result_path.as_deref(),
                );
                let mut delivered_to_chat = false;
                if let Some(ref tg) = runner.tg {
                    let req = crate::outbox::OutboxEnqueueRequest::immediate(
                        profile_name.clone(),
                        chat_id,
                        thread_id,
                        "job_direct",
                        direct_msg.clone(),
                    );
                    if let Ok(outcome) =
                        crate::outbox::deliver_or_enqueue(&manager.db, Some(tg), req).await
                    {
                        delivered_to_chat = outcome.is_delivered_or_queued();
                    }
                }
                let _ = manager
                    .db
                    .finish_background_job(
                        job_id_bg.clone(),
                        final_status.clone(),
                        result_path.clone(),
                        Some(result_preview),
                        delivered_to_chat,
                        finished_at,
                    )
                    .await;
                manager.active_jobs.lock().await.remove(&job_id_bg);
            } else {
                // Persist terminal status and drop from `active_jobs` BEFORE waking main chat so
                // any follow-up `tau job list` or `tau update` inside the orchestrator turn sees
                // the job as already finished.
                let _ = manager
                    .db
                    .finish_background_job(
                        job_id_bg.clone(),
                        final_status.clone(),
                        result_path.clone(),
                        Some(result_preview),
                        false,
                        finished_at,
                    )
                    .await;
                manager.active_jobs.lock().await.remove(&job_id_bg);

                if notify && chat_id != 0 {
                    let synthetic_prompt = format_job_completion_injection_with_meta_for_job(
                        &profile_name,
                        &job_id_bg,
                        &final_status,
                        elapsed_secs,
                        &current_preview,
                        result_path.as_deref(),
                        &full_body,
                        attempt,
                        max_orch_retries,
                        is_browser_job,
                        crate::browser::default_browser_backend(
                            &runner.config.raw,
                            &profile_name,
                        )
                        .as_deref(),
                    );
                    let direct_msg = format_job_completion_telegram(
                        &job_id_bg,
                        &final_status,
                        elapsed_secs,
                        &current_preview,
                        &full_body,
                        result_path.as_deref(),
                    );
                    deliver_job_completion(
                        &runner,
                        &manager.db,
                        &job_id_bg,
                        chat_id,
                        thread_id,
                        synthetic_prompt,
                        direct_msg,
                    )
                    .await;
                }
            }

            // Post-process learning snapshot, emoji badges (strictly AFTER job delivery!),
            // and ComplexJob / SkillInterval self-review scheduling.
            runner
                .post_process_background_job_learning(
                    chat_id,
                    thread_id,
                    &workspace,
                    &before_snap,
                    job_tool_calls,
                    final_status == "completed",
                )
                .await;

            info!(
                profile = %profile_name,
                job_id = %job_id_bg,
                status = %final_status,
                elapsed_secs,
                "finished detached background worker job"
            );
        });

        Ok(DelegateAccepted {
            job_id,
            status: initial_status.to_string(),
        })
    }

    /// Continue a completed/stopped background job on its saved warm `vendor_session_id`
    /// instead of cold-restarting from scratch.
    pub async fn continue_job(
        self: &Arc<Self>,
        job_id: &str,
        req: ContinueJobRequest,
    ) -> std::result::Result<DelegateAccepted, ContinueError> {
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(ContinueError::EmptyPrompt);
        }

        let Some(row) = self
            .db
            .get_background_job(job_id.to_string())
            .await
            .map_err(|e| ContinueError::Internal(e.to_string()))?
        else {
            return Err(ContinueError::NotFound(job_id.to_string()));
        };

        let reconciled = self.reconcile_row_if_gone(row).await;
        if is_non_terminal_job_status(&reconciled.status) {
            return Err(ContinueError::StillActive {
                job_id: reconciled.job_id,
                status: reconciled.status,
            });
        }

        let Some(vs_id) = reconciled
            .vendor_session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| crate::session::is_resumable_vendor_session_id(s))
            .map(ToString::to_string)
        else {
            return Err(ContinueError::NoResumableSession(reconciled.job_id));
        };

        if let Ok(runner) = self.resolve_runner(&reconciled.profile_name) {
            if let Some(cfg) = runner.config.raw.backends.get(&reconciled.backend_id) {
                if !crate::session::supports_warm_session_resume_id(cfg, &vs_id) {
                    return Err(ContinueError::NoResumableSession(reconciled.job_id));
                }
            }
        }

        self.submit(DelegateRequest {
            profile_name: reconciled.profile_name,
            prompt: prompt.to_string(),
            attachments: Vec::new(),
            chat_id: reconciled.chat_id,
            thread_id: reconciled.thread_id,
            workspace: Some(PathBuf::from(&reconciled.workspace)),
            backend_override: Some(reconciled.backend_id),
            backend_pinned: true,
            model_override: reconciled.model.clone(),
            notify: req.notify.unwrap_or(reconciled.notify),
            origin: "delegate".to_string(),
            verify_cmd: req.verify_cmd,
            done_when: req.done_when,
            max_nudges: req.max_nudges,
            retry_of: Some(reconciled.job_id),
            caller_job_id: None,
            wait: false,
            cohort_id: req.cohort_id,
            card_id: reconciled.card_id,
            resume_vendor_session_id: Some(vs_id),
            auto_resume_attempts: 0,
            resume_deadline: None,
        })
        .await
        .map_err(|e| ContinueError::Internal(e.to_string()))
    }

    /// Submit an async `tau peer delegate` to a remote hub and track it in local `background_jobs`
    /// with a lightweight background poller so `/jobs`, `tau job list`, cohorts, and restarts all
    /// observe cross-hub delegated work cleanly.
    pub async fn submit_peer_delegate(
        self: &Arc<Self>,
        config: Arc<ResolvedConfig>,
        req: PeerDelegateTrackRequest,
    ) -> Result<PeerDelegateTrackAccepted> {
        if req.prompt.trim().is_empty() {
            bail!("peer delegate prompt must not be empty");
        }
        let client = PeerClient::from_config(&config, &req.peer_name)?;
        let remote_res = client
            .delegate(&PeerDelegateRequest {
                prompt: req.prompt.clone(),
                profile: req.remote_profile.clone(),
                workspace: req.workspace.clone(),
                backend: req.backend.clone(),
                model: req.model.clone(),
                notify: req.remote_notify,
                wait: false,
            })
            .await?;

        self.track_existing_peer_job(
            config,
            req.peer_name,
            remote_res.job_id,
            remote_res.profile,
            remote_res.status,
            req.local_profile,
            req.prompt,
            req.workspace,
            req.chat_id,
            req.thread_id,
            req.notify,
            req.cohort_id,
        )
        .await
    }

    /// Record an already-submitted remote peer job into local `background_jobs` and start a
    /// background poller task to mirror its status and deliver completion notifications.
    #[allow(clippy::too_many_arguments)]
    pub async fn track_existing_peer_job(
        self: &Arc<Self>,
        config: Arc<ResolvedConfig>,
        peer_name: String,
        remote_job_id: String,
        remote_profile: String,
        initial_status: String,
        local_profile: String,
        prompt: String,
        workspace: Option<String>,
        chat_id: i64,
        thread_id: Option<i64>,
        notify: bool,
        cohort_id: Option<String>,
    ) -> Result<PeerDelegateTrackAccepted> {
        let local_job_id = format!("job-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let created_at = unix_now();
        let prompt_preview = make_prompt_preview(&prompt, 120);
        let status = if is_non_terminal_job_status(&initial_status)
            || is_terminal_job_status(&initial_status)
        {
            initial_status
        } else {
            "queued".to_string()
        };
        let norm_thread = normalize_thread_id(thread_id);
        let norm_cohort = cohort_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let ws_str = workspace
            .clone()
            .unwrap_or_else(|| format!("peer:{peer_name}/{remote_profile}"));

        let row = BackgroundJobRow {
            job_id: local_job_id.clone(),
            profile_name: local_profile,
            chat_id,
            thread_id: norm_thread,
            backend_id: format!("peer:{peer_name}"),
            workspace: ws_str,
            prompt_preview,
            status: status.clone(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at,
            started_at: Some(created_at),
            finished_at: None,
            notify,
            parent_job_id: None,
            attempt: 1,
            cohort_id: norm_cohort,
            remote_peer: Some(peer_name.clone()),
            remote_job_id: Some(remote_job_id.clone()),
            vendor_session_id: None,
            tool_calls_count: 0,
            auto_resume_attempts: 0,
            resume_deadline: None,
            last_tool: None,
            card_id: None,
            prompt_full: Some(prompt),
            model: None,
        };
        self.db.insert_background_job(row.clone()).await?;
        if is_non_terminal_job_status(&row.status) {
            self.spawn_peer_job_poller(config, row).await;
        }
        Ok(PeerDelegateTrackAccepted {
            job_id: local_job_id,
            remote_peer: peer_name,
            remote_job_id,
            remote_profile,
            status,
        })
    }

    /// Spawn a lightweight background poller for an active remote peer job tracked in
    /// `background_jobs`. Survives restarts cleanly (does not mark the job `interrupted` on
    /// shutdown; startup reconciliation re-attaches the poller).
    pub async fn spawn_peer_job_poller(
        self: &Arc<Self>,
        config: Arc<ResolvedConfig>,
        row: BackgroundJobRow,
    ) {
        let (Some(peer_name), Some(remote_job_id)) =
            (row.remote_peer.clone(), row.remote_job_id.clone())
        else {
            return;
        };
        let local_job_id = row.job_id.clone();

        // Register in `active_jobs` so `/jobs` live card and `reconcile_row_if_gone` know it's tracked.
        let mut initial_events = VecDeque::with_capacity(MAX_JOB_PROGRESS_EVENTS);
        initial_events.push_back(JobProgressEvent {
            ts: unix_now(),
            kind: "lifecycle".to_string(),
            summary: format!("tracking peer:{peer_name}/{remote_job_id}"),
        });
        let state = Arc::new(Mutex::new(ActiveJobState {
            status: row.status.clone(),
            queued_prompt: None,
            prompt_preview: row.prompt_preview.clone(),
            pending_steer: None,
            cancel_reason: CancelReason::None,
            created_at: row.created_at,
            started_at: row.started_at,
            current_activity: Some(format!("peer:{peer_name} ({remote_job_id})")),
            recent_events: initial_events,
            output_tail: None,
            workspace: PathBuf::from(&row.workspace),
            last_tail_flush: None,
            last_tool: None,
        }));
        let interrupt_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let steer_notify = Arc::new(Notify::new());
        {
            let mut active = self.active_jobs.lock().await;
            if active.contains_key(&local_job_id) {
                return;
            }
            active.insert(
                local_job_id.clone(),
                ActiveJobControl {
                    profile_name: row.profile_name.clone(),
                    chat_id: row.chat_id,
                    thread_id: row.thread_id,
                    state: Arc::clone(&state),
                    interrupt_flag: Arc::clone(&interrupt_flag),
                    cancel_notify: Arc::clone(&cancel_notify),
                    steer_notify,
                    uses_child_slot: false,
                },
            );
        }

        let manager = Arc::clone(self);
        let mut shutdown_rx = self.clone_shutdown_rx();
        tokio::spawn(async move {
            let Ok(client) = PeerClient::from_config(&config, &peer_name) else {
                warn!(
                    job_id = %local_job_id,
                    peer = %peer_name,
                    "cannot poll remote peer job: peer config unavailable"
                );
                manager.active_jobs.lock().await.remove(&local_job_id);
                return;
            };

            let mut consecutive_poll_errors = 0u32;
            loop {
                if manager.is_shutting_down() {
                    // Leave DB status non-terminal so next boot re-attaches the poller cleanly!
                    manager.active_jobs.lock().await.remove(&local_job_id);
                    return;
                }
                if interrupt_flag.load(Ordering::SeqCst) {
                    let _ = manager
                        .db
                        .finish_background_job(
                            local_job_id.clone(),
                            "cancelled".to_string(),
                            None,
                            Some(format!(
                                "Stopped tracking remote peer job {peer_name}/{remote_job_id}."
                            )),
                            false,
                            unix_now(),
                        )
                        .await;
                    manager.active_jobs.lock().await.remove(&local_job_id);
                    return;
                }

                let poll_ms = manager.peer_poll_interval_ms.load(Ordering::SeqCst).max(20);
                let sleep_dur = Duration::from_millis(poll_ms);
                tokio::select! {
                    _ = cancel_notify.notified() => {
                        continue;
                    }
                    _ = async {
                        match shutdown_rx.as_mut() {
                            Some(rx) => {
                                if *rx.borrow() {
                                    return;
                                }
                                let _ = rx.changed().await;
                            }
                            None => std::future::pending::<()>().await,
                        }
                    } => {
                        manager.active_jobs.lock().await.remove(&local_job_id);
                        return;
                    }
                    _ = tokio::time::sleep(sleep_dur) => {}
                }

                match client.get_job_status(&remote_job_id).await {
                    Ok(st) => {
                        consecutive_poll_errors = 0;
                        if st.status == "running" {
                            let _ = manager
                                .db
                                .mark_background_job_running(local_job_id.clone(), unix_now())
                                .await;
                            let mut s = state.lock().await;
                            s.status = "running".to_string();
                            s.current_activity =
                                Some(format!("peer:{peer_name}/{remote_job_id} running"));
                        } else if is_terminal_job_status(&st.status) {
                            let finished_at = unix_now();
                            let elapsed_secs =
                                (finished_at - row.started_at.unwrap_or(row.created_at)).max(0);
                            let body = st
                                .summary
                                .or(st.error)
                                .unwrap_or_else(|| format!("Remote peer job finished ({})", st.status));
                            let preview = make_prompt_preview(&body, 300);
                            let _ = manager
                                .db
                                .finish_background_job(
                                    local_job_id.clone(),
                                    st.status.clone(),
                                    None,
                                    Some(preview),
                                    false,
                                    finished_at,
                                )
                                .await;
                            manager.active_jobs.lock().await.remove(&local_job_id);

                            if row.notify && row.chat_id != 0 {
                                if let Ok(runner) = manager.resolve_runner(&row.profile_name) {
                                    if let Some(ref cid) = row.cohort_id {
                                        let is_urgent = st.status == "timed_out"
                                            || matches!(
                                                parse_worker_stop_tag(&body),
                                                Some(
                                                    WorkerStopTag::NeedsHuman { .. }
                                                        | WorkerStopTag::EscalateBrowser(_)
                                                )
                                            );
                                        manager
                                            .handle_cohort_job_settled(
                                                &runner,
                                                cid,
                                                row.chat_id,
                                                row.thread_id,
                                                is_urgent,
                                            )
                                            .await;
                                    } else {
                                        let synthetic_prompt = format!(
                                            "[Remote peer job {local_job_id} (peer:{peer_name} remote:{remote_job_id}) {} in {elapsed_secs}s] {}\n{body}",
                                            st.status, row.prompt_preview
                                        );
                                        let direct_msg = format_job_completion_telegram(
                                            &format!("{local_job_id} (peer:{peer_name}/{remote_job_id})"),
                                            &st.status,
                                            elapsed_secs,
                                            &row.prompt_preview,
                                            &body,
                                            None,
                                        );
                                        deliver_job_completion(
                                            &runner,
                                            &manager.db,
                                            &local_job_id,
                                            row.chat_id,
                                            row.thread_id,
                                            synthetic_prompt,
                                            direct_msg,
                                        )
                                        .await;
                                    }
                                }
                            }
                            return;
                        }
                    }
                    Err(err) => {
                        consecutive_poll_errors = consecutive_poll_errors.saturating_add(1);
                        warn!(
                            job_id = %local_job_id,
                            peer = %peer_name,
                            remote_job_id = %remote_job_id,
                            errors = consecutive_poll_errors,
                            error = %err,
                            "remote peer job poll error"
                        );
                        if consecutive_poll_errors >= 12 {
                            let msg = format!(
                                "Lost contact with peer '{peer_name}' polling '{remote_job_id}': {err}"
                            );
                            let _ = manager
                                .db
                                .finish_background_job(
                                    local_job_id.clone(),
                                    "failed".to_string(),
                                    None,
                                    Some(make_prompt_preview(&msg, 300)),
                                    false,
                                    unix_now(),
                                )
                                .await;
                            manager.active_jobs.lock().await.remove(&local_job_id);
                            return;
                        }
                    }
                }
            }
        });
    }

    /// Evaluate the parallel cohort barrier when any cohort member reaches a terminal state.
    ///
    /// Holds delivery while siblings are still running (emitting 0 individual wake-ups) and
    /// emits **one combined orchestrator wake-up** once all cohort members settle, or early
    /// when a member hits a hard blocker (`[NEEDS_HUMAN]` / `[ESCALATE_BROWSER]` / `timed_out`)
    /// or when the cohort barrier timeout elapses.
    async fn handle_cohort_job_settled(
        self: &Arc<Self>,
        runner: &Arc<ProfileRunner>,
        cohort_id: &str,
        chat_id: i64,
        thread_id: Option<i64>,
        is_urgent_blocker: bool,
    ) {
        let should_arm_timer = {
            let _cohort_guard = self.cohort_lock.lock().await;
            let Ok(rows) = self
                .db
                .list_background_jobs_by_cohort(cohort_id.to_string())
                .await
            else {
                return;
            };
            let claimed = self.cohort_claimed_ids.lock().await;
            let still_running: Vec<BackgroundJobRow> = rows
                .iter()
                .filter(|r| is_non_terminal_job_status(&r.status))
                .cloned()
                .collect();
            let settled_undelivered: Vec<BackgroundJobRow> = rows
                .iter()
                .filter(|r| {
                    is_terminal_job_status(&r.status)
                        && r.notify
                        && r.chat_id != 0
                        && !r.delivered_to_chat
                        && !r.injected_to_context
                        && !claimed.contains(&r.job_id)
                })
                .cloned()
                .collect();
            drop(claimed);

            if settled_undelivered.is_empty() {
                return;
            }

            if !still_running.is_empty() && !is_urgent_blocker {
                true
            } else {
                // Claim all settled job IDs atomically before releasing cohort_lock.
                {
                    let mut claimed_mut = self.cohort_claimed_ids.lock().await;
                    for r in &settled_undelivered {
                        claimed_mut.insert(r.job_id.clone());
                    }
                }
                drop(_cohort_guard);
                self.deliver_cohort_batch(
                    runner,
                    cohort_id,
                    chat_id,
                    thread_id,
                    settled_undelivered,
                    still_running,
                    is_urgent_blocker,
                    false,
                )
                .await;
                return;
            }
        };

        if should_arm_timer {
            let timeout_secs = self.cohort_barrier_timeout_secs.load(Ordering::SeqCst);
            if timeout_secs > 0 {
                let mut armed = self.cohort_armed_timers.lock().await;
                if armed.insert(cohort_id.to_string()) {
                    drop(armed);
                    let manager = Arc::clone(self);
                    let runner_t = Arc::clone(runner);
                    let cid_owned = cohort_id.to_string();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_secs(timeout_secs)).await;
                        manager.cohort_armed_timers.lock().await.remove(&cid_owned);
                        if manager.is_shutting_down() {
                            return;
                        }
                        let (settled, running) = {
                            let _guard = manager.cohort_lock.lock().await;
                            let Ok(rows) = manager
                                .db
                                .list_background_jobs_by_cohort(cid_owned.clone())
                                .await
                            else {
                                return;
                            };
                            let mut claimed = manager.cohort_claimed_ids.lock().await;
                            let running: Vec<BackgroundJobRow> = rows
                                .iter()
                                .filter(|r| is_non_terminal_job_status(&r.status))
                                .cloned()
                                .collect();
                            let settled: Vec<BackgroundJobRow> = rows
                                .iter()
                                .filter(|r| {
                                    is_terminal_job_status(&r.status)
                                        && r.notify
                                        && r.chat_id != 0
                                        && !r.delivered_to_chat
                                        && !r.injected_to_context
                                        && !claimed.contains(&r.job_id)
                                })
                                .cloned()
                                .collect();
                            if settled.is_empty() {
                                return;
                            }
                            for r in &settled {
                                claimed.insert(r.job_id.clone());
                            }
                            (settled, running)
                        };
                        manager
                            .deliver_cohort_batch(
                                &runner_t,
                                &cid_owned,
                                chat_id,
                                thread_id,
                                settled,
                                running,
                                false,
                                true,
                            )
                            .await;
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn deliver_cohort_batch(
        &self,
        runner: &Arc<ProfileRunner>,
        cohort_id: &str,
        chat_id: i64,
        thread_id: Option<i64>,
        settled: Vec<BackgroundJobRow>,
        still_running: Vec<BackgroundJobRow>,
        early_blocker: bool,
        barrier_timed_out: bool,
    ) {
        let mut bodies: HashMap<String, String> = HashMap::new();
        for row in &settled {
            let rp = resolve_job_result_path(row);
            let body = if let Some(parsed) = parse_job_result_file(&rp) {
                parsed.body
            } else {
                row.result_preview
                    .clone()
                    .unwrap_or_else(|| "(no output)".to_string())
            };
            bodies.insert(row.job_id.clone(), body);
        }
        let max_orch_retries = runner
            .profile_cfg
            .persistence
            .effective_max_orchestrator_retries();
        let synthetic_prompt = format_cohort_completion_injection(
            cohort_id,
            &runner.profile_name,
            &settled,
            &still_running,
            &bodies,
            max_orch_retries,
            early_blocker,
            barrier_timed_out,
        );
        let direct_msg = format_cohort_completion_telegram(
            cohort_id,
            &settled,
            &still_running,
            &bodies,
            early_blocker,
            barrier_timed_out,
        );
        let job_ids: Vec<String> = settled.iter().map(|r| r.job_id.clone()).collect();

        deliver_cohort_completion(
            runner,
            &self.db,
            &job_ids,
            chat_id,
            thread_id,
            synthetic_prompt,
            direct_msg,
        )
        .await;

        let mut claimed = self.cohort_claimed_ids.lock().await;
        for jid in &job_ids {
            claimed.remove(jid);
        }
    }

    /// Steer a running or queued background job mid-flight.
    ///
    /// - If the job is `queued` (waiting for a worker permit), appends the steering instruction
    ///   directly onto its queued prompt before it starts.
    /// - If the job is `running`, coalesces the steering instruction into `pending_steer`, marks
    ///   `CancelReason::Steer` (NOT `UserCancel`), and triggers ACP `session/cancel` so the worker
    ///   pivots immediately on the exact same warm `SessionHandle`.
    /// - If the job does not exist or is already terminal/finishing, returns a typed `SteerError`.
    pub async fn steer_job(
        &self,
        job_id: &str,
        steer_msg: &str,
    ) -> std::result::Result<SteerAccepted, SteerError> {
        let trimmed = steer_msg.trim();
        if trimmed.is_empty() {
            return Err(SteerError::EmptyPrompt);
        }

        let maybe_ctrl = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| {
                (
                    Arc::clone(&c.state),
                    Arc::clone(&c.interrupt_flag),
                    Arc::clone(&c.steer_notify),
                )
            })
        };

        let Some((state, interrupt_flag, steer_notify)) = maybe_ctrl else {
            return match self.db.get_background_job(job_id.to_string()).await {
                Ok(Some(row)) => {
                    let reconciled = self.reconcile_row_if_gone(row).await;
                    Err(SteerError::NotActive {
                        job_id: job_id.to_string(),
                        status: reconciled.status,
                    })
                }
                Ok(None) => Err(SteerError::NotFound(job_id.to_string())),
                Err(err) => Err(SteerError::Internal(err.to_string())),
            };
        };

        let mut db_preview_update: Option<String> = None;
        let mut should_notify_running = false;

        {
            let mut st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                return Err(SteerError::NotActive {
                    job_id: job_id.to_string(),
                    status: "cancelled".to_string(),
                });
            }
            match st.status.as_str() {
                "queued" => {
                    if let Some(ref mut queued) = st.queued_prompt {
                        if !queued.is_empty() {
                            queued.push_str("\n\n");
                        }
                        queued.push_str(trimmed);
                    } else {
                        st.queued_prompt = Some(trimmed.to_string());
                    }
                    let updated_preview = make_prompt_preview(
                        &format!("{} [steered: {}]", st.prompt_preview, trimmed),
                        120,
                    );
                    st.prompt_preview = updated_preview.clone();
                    db_preview_update = Some(updated_preview);
                }
                "running" => {
                    match st.pending_steer {
                        Some(ref mut existing) => {
                            existing.push_str("\n\n");
                            existing.push_str(trimmed);
                        }
                        None => {
                            st.pending_steer = Some(trimmed.to_string());
                        }
                    }
                    st.cancel_reason = CancelReason::Steer;
                    st.current_activity = Some("steering".to_string());
                    st.push_event(
                        unix_now(),
                        "lifecycle",
                        format!("steering: {}", make_prompt_preview(trimmed, 64)),
                        false,
                    );
                    interrupt_flag.store(true, Ordering::SeqCst);
                    should_notify_running = true;
                }
                other => {
                    return Err(SteerError::NotActive {
                        job_id: job_id.to_string(),
                        status: other.to_string(),
                    });
                }
            }
        }

        if let Some(preview) = db_preview_update {
            let _ = self
                .db
                .update_background_job_prompt_preview(job_id.to_string(), preview)
                .await;
        }
        if should_notify_running {
            steer_notify.notify_waiters();
        }

        Ok(SteerAccepted {
            job_id: job_id.to_string(),
            status: "steering".to_string(),
        })
    }

    /// Return all active (`running` or `queued`) background jobs for a given `(profile_name, chat_id)`.
    pub async fn running_jobs_for_chat(
        &self,
        profile_name: &str,
        chat_id: i64,
    ) -> Vec<ActiveJobSummary> {
        let entries: Vec<(String, String, i64, Arc<Mutex<ActiveJobState>>)> = {
            let guard = self.active_jobs.lock().await;
            guard
                .iter()
                .filter(|(_, c)| c.profile_name == profile_name && c.chat_id == chat_id)
                .map(|(id, c)| {
                    (
                        id.clone(),
                        c.profile_name.clone(),
                        c.chat_id,
                        Arc::clone(&c.state),
                    )
                })
                .collect()
        };

        let mut out = Vec::new();
        for (job_id, prof, cid, state) in entries {
            let st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                continue;
            }
            if matches!(st.status.as_str(), "running" | "queued") {
                out.push(ActiveJobSummary {
                    job_id,
                    profile_name: prof,
                    chat_id: cid,
                    status: st.status.clone(),
                    prompt_preview: st.prompt_preview.clone(),
                    created_at: st.created_at,
                    started_at: st.started_at,
                });
            }
        }
        out.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.job_id.cmp(&b.job_id))
        });
        out
    }

    pub async fn cancel_job(&self, job_id: &str) -> Result<bool> {
        let maybe_ctrl = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| {
                (
                    c.profile_name.clone(),
                    Arc::clone(&c.state),
                    Arc::clone(&c.interrupt_flag),
                    Arc::clone(&c.cancel_notify),
                    Arc::clone(&c.steer_notify),
                )
            })
        };
        let Some((profile_name, state, interrupt_flag, cancel_notify, steer_notify)) = maybe_ctrl
        else {
            return Ok(false);
        };

        {
            let mut st = state.lock().await;
            if st.status == "finishing" {
                return Ok(false);
            }
            st.cancel_reason = CancelReason::UserCancel;
            st.pending_steer = None;
            st.current_activity = Some("cancelling…".to_string());
            st.push_event(unix_now(), "lifecycle", "cancelling".to_string(), false);
        }
        interrupt_flag.store(true, Ordering::SeqCst);
        cancel_notify.notify_waiters();
        steer_notify.notify_waiters();

        if let Ok(runner) = self.resolve_runner(&profile_name) {
            let _ = runner
                .cancel_turn_by_key(&TurnKey::Job(job_id.to_string()))
                .await;
        }
        Ok(true)
    }

    pub async fn cancel_all_for_chat(&self, profile_name: &str, chat_id: i64) -> Vec<String> {
        let matching_ids: Vec<String> = {
            let guard = self.active_jobs.lock().await;
            guard
                .iter()
                .filter(|(_, c)| c.profile_name == profile_name && c.chat_id == chat_id)
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut cancelled_ids = Vec::new();
        for jid in matching_ids {
            if self.cancel_job(&jid).await.unwrap_or(false) {
                cancelled_ids.push(jid);
            }
        }
        cancelled_ids
    }

    pub async fn list_jobs(
        &self,
        profile_name: Option<String>,
        chat_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<BackgroundJobRow>> {
        let rows = self
            .db
            .list_background_jobs(profile_name, chat_id, limit)
            .await?;
        let mut reconciled = Vec::with_capacity(rows.len());
        for row in rows {
            reconciled.push(self.reconcile_row_if_gone(row).await);
        }
        Ok(reconciled)
    }

    pub async fn get_job(&self, job_id: &str) -> Result<Option<BackgroundJobRow>> {
        let maybe_row = self.db.get_background_job(job_id.to_string()).await?;
        match maybe_row {
            Some(row) => Ok(Some(self.reconcile_row_if_gone(row).await)),
            None => Ok(None),
        }
    }

    /// Record a tool activity event for an active background job (ring buffer + `current_activity`).
    pub async fn record_job_tool_event(
        &self,
        job_id: &str,
        tool_summary: &str,
        known_secrets: &[String],
    ) {
        let scrubbed = scrub_secrets(tool_summary, known_secrets);
        let clean = make_prompt_preview(&scrubbed, 80);
        if clean.is_empty() {
            return;
        }
        let state = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| Arc::clone(&c.state))
        };
        if let Some(state) = state {
            let mut st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                return;
            }
            st.current_activity = Some(clean.clone());
            st.last_tool = Some(clean.clone());
            st.push_event(unix_now(), "tool", clean.clone(), false);
            drop(st);
            let _ = self
                .db
                .update_background_job_progress_meta(job_id.to_string(), 0, Some(clean))
                .await;
        }
    }

    /// Record partial assistant text for an active background job: extracts a 1-line status
    /// update (coalesced in the ring buffer), keeps a bounded output tail for Peek, and
    /// periodically flushes `.tau-jobs/<job_id>.tail` to disk for crash forensics.
    pub async fn record_job_assistant_progress(
        &self,
        job_id: &str,
        partial_text: &str,
        known_secrets: &[String],
    ) {
        let scrubbed = scrub_secrets(partial_text, known_secrets);
        let status_line = extract_latest_status_line(&scrubbed);
        let tail = extract_output_tail(&scrubbed, 8, 600);
        let disk_tail = extract_output_tail(&scrubbed, 40, MAX_JOB_TAIL_BYTES);
        if status_line.is_none() && tail.is_none() {
            return;
        }
        let state = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| Arc::clone(&c.state))
        };
        let mut flush_to_disk: Option<(PathBuf, String)> = None;
        if let Some(state) = state {
            let mut st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                return;
            }
            if let Some(t) = tail {
                st.output_tail = Some(t);
            }
            if let Some(dt) = disk_tail {
                let due = st
                    .last_tail_flush
                    .map(|last| last.elapsed() >= Duration::from_secs(TAIL_FLUSH_INTERVAL_SECS))
                    .unwrap_or(true);
                if due && st.workspace.is_dir() {
                    st.last_tail_flush = Some(Instant::now());
                    flush_to_disk = Some((st.workspace.clone(), dt));
                }
            }
            if let Some(line) = status_line {
                st.current_activity = Some(line.clone());
                st.push_event(unix_now(), "status", line, true);
            }
        }
        if let Some((ws, tail_text)) = flush_to_disk {
            let jid = job_id.to_string();
            tokio::task::spawn_blocking(move || {
                let _ = write_job_tail_file(&ws, &jid, &tail_text);
            });
        }
    }

    /// Mark an active background job's `current_activity` back to `"thinking"` when a tool
    /// finishes and no assistant text has started streaming yet.
    pub async fn record_job_thinking(&self, job_id: &str) {
        let state = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| Arc::clone(&c.state))
        };
        if let Some(state) = state {
            let mut st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                return;
            }
            st.current_activity = Some("thinking".to_string());
        }
    }

    /// Record a lifecycle/approval progress event for an active background job.
    pub async fn record_job_lifecycle_event(
        &self,
        job_id: &str,
        activity: &str,
        summary: &str,
        known_secrets: &[String],
    ) {
        let act = make_prompt_preview(&scrub_secrets(activity, known_secrets), 80);
        let sum = make_prompt_preview(&scrub_secrets(summary, known_secrets), 80);
        let state = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| Arc::clone(&c.state))
        };
        if let Some(state) = state {
            let mut st = state.lock().await;
            if st.cancel_reason == CancelReason::UserCancel {
                return;
            }
            if !act.is_empty() {
                st.current_activity = Some(act);
            }
            if !sum.is_empty() {
                st.push_event(unix_now(), "lifecycle", sum, false);
            }
        }
    }

    /// Snapshot live in-memory progress (`current_activity`, `recent_events`, `output_tail`) for
    /// one active job, or `None` if the job is not currently active in memory.
    pub async fn get_job_live_progress(&self, job_id: &str) -> Option<JobLiveProgress> {
        let state = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| Arc::clone(&c.state))
        }?;
        let st = state.lock().await;
        Some(st.snapshot_progress())
    }

    /// Snapshot live in-memory progress for all currently active jobs.
    pub async fn snapshot_live_progress(&self) -> HashMap<String, JobLiveProgress> {
        let entries: Vec<(String, Arc<Mutex<ActiveJobState>>)> = {
            let guard = self.active_jobs.lock().await;
            guard
                .iter()
                .map(|(id, c)| (id.clone(), Arc::clone(&c.state)))
                .collect()
        };
        let mut out = HashMap::with_capacity(entries.len());
        for (job_id, state) in entries {
            let st = state.lock().await;
            out.insert(job_id, st.snapshot_progress());
        }
        out
    }

    /// Snapshot all currently live active jobs tracked in memory (for update drain-waiting).
    pub async fn active_jobs_info(&self) -> Vec<crate::update::ActiveJobInfo> {
        let entries: Vec<(String, String, Arc<Mutex<ActiveJobState>>)> = {
            let guard = self.active_jobs.lock().await;
            guard
                .iter()
                .map(|(id, c)| (id.clone(), c.profile_name.clone(), Arc::clone(&c.state)))
                .collect()
        };
        let mut out = Vec::with_capacity(entries.len());
        for (job_id, profile_name, state) in entries {
            let st = state.lock().await;
            out.push(crate::update::ActiveJobInfo {
                job_id,
                profile_name,
                status: st.status.clone(),
                prompt_preview: st.prompt_preview.clone(),
            });
        }
        out.sort_by(|a, b| a.job_id.cmp(&b.job_id));
        out
    }

    /// If a DB row claims to be non-terminal (`running`/`queued`/`finishing`/`steering`) but has
    /// no live entry in `active_jobs`, reconcile it in SQLite (recovering from its result file if
    /// one exists with a terminal status, otherwise marking `interrupted`) so callers like
    /// `tau job list` and `tau job steer` never see stale `"running"` rows.
    pub async fn reconcile_row_if_gone(&self, mut row: BackgroundJobRow) -> BackgroundJobRow {
        if !is_non_terminal_job_status(&row.status) {
            return row;
        }
        // Remote peer jobs run on another hub; do not mark them locally interrupted.
        if row.remote_peer.is_some() && row.remote_job_id.is_some() {
            return row;
        }
        if self.active_jobs.lock().await.contains_key(&row.job_id) {
            return row;
        }
        let result_file = resolve_job_result_path(&row);
        if let Some(parsed) = parse_job_result_file(&result_file) {
            let rp = result_file.display().to_string();
            let preview = make_prompt_preview(&parsed.body, 300);
            let _ = self
                .db
                .finish_background_job(
                    row.job_id.clone(),
                    parsed.status.clone(),
                    Some(rp.clone()),
                    Some(preview.clone()),
                    row.delivered_to_chat,
                    parsed.finished_at,
                )
                .await;
            row.status = parsed.status;
            row.result_path = Some(rp);
            row.result_preview = Some(preview);
            row.finished_at = Some(parsed.finished_at);
        } else {
            let now = unix_now();
            let preview = "Interrupted by a tau restart.".to_string();
            let _ = self
                .db
                .finish_background_job(
                    row.job_id.clone(),
                    "interrupted".to_string(),
                    None,
                    Some(preview.clone()),
                    row.delivered_to_chat,
                    now,
                )
                .await;
            row.status = "interrupted".to_string();
            row.result_preview = Some(preview);
            row.finished_at = Some(now);
        }
        row
    }

    /// Phase 1 of startup reconciliation:
    /// 1. Update every non-terminal DB row that has no live worker in memory (fast, synchronous-friendly
    ///    before HTTP/Telegram loops accept traffic).
    /// 2. Collect recent undelivered terminal jobs (`notify = 1`, `chat_id != 0`, `delivered_to_chat = 0`,
    ///    within the last 24h, excluding `cancelled`) and reset `injected_to_context = 0` so crashes
    ///    mid-synthetic-turn never silently drop notifications.
    pub async fn reconcile_stale_jobs_db(&self) -> Result<Vec<ReconciledJob>> {
        let stale_rows = self.db.list_non_terminal_background_jobs().await?;
        let mut reconciled = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        for mut row in stale_rows {
            if self.active_jobs.lock().await.contains_key(&row.job_id) {
                continue;
            }
            seen_ids.insert(row.job_id.clone());

            // Non-terminal remote peer jobs run on a remote hub; resume polling instead of
            // marking them locally interrupted.
            if row.remote_peer.is_some() && row.remote_job_id.is_some() {
                info!(
                    job_id = %row.job_id,
                    peer = ?row.remote_peer,
                    remote_job_id = ?row.remote_job_id,
                    "re-attaching remote peer job poller on startup"
                );
                reconciled.push(ReconciledJob {
                    row,
                    outcome: ReconcileOutcome::ResumePeerPoll,
                    forensics: None,
                });
                continue;
            }

            let result_file = resolve_job_result_path(&row);
            if let Some(parsed) = parse_job_result_file(&result_file) {
                let rp = result_file.display().to_string();
                let preview = make_prompt_preview(&parsed.body, 300);
                let elapsed_secs =
                    (parsed.finished_at - row.started_at.unwrap_or(row.created_at)).max(0);
                self.db
                    .finish_background_job(
                        row.job_id.clone(),
                        parsed.status.clone(),
                        Some(rp.clone()),
                        Some(preview.clone()),
                        false,
                        parsed.finished_at,
                    )
                    .await?;
                self.db
                    .set_background_job_injected(row.job_id.clone(), false)
                    .await?;
                row.status = parsed.status.clone();
                row.result_path = Some(rp.clone());
                row.result_preview = Some(preview);
                row.injected_to_context = false;
                row.finished_at = Some(parsed.finished_at);
                info!(
                    job_id = %row.job_id,
                    profile = %row.profile_name,
                    status = %row.status,
                    "reconciled stale background job from completed result file on startup"
                );
                reconciled.push(ReconciledJob {
                    row,
                    outcome: ReconcileOutcome::RecoveredFromFile {
                        status: parsed.status,
                        result_path: rp,
                        body: parsed.body,
                        elapsed_secs,
                    },
                    forensics: None,
                });
            } else {
                let now = unix_now();
                let preview = "Interrupted by a tau restart.".to_string();
                self.db
                    .finish_background_job(
                        row.job_id.clone(),
                        "interrupted".to_string(),
                        None,
                        Some(preview.clone()),
                        false,
                        now,
                    )
                    .await?;
                self.db
                    .set_background_job_injected(row.job_id.clone(), false)
                    .await?;
                row.status = "interrupted".to_string();
                row.result_preview = Some(preview);
                row.injected_to_context = false;
                row.finished_at = Some(now);
                let ws_for = PathBuf::from(&row.workspace);
                let jid_for = row.job_id.clone();
                let last_tool_for = row.last_tool.clone();
                let forensics = tokio::task::spawn_blocking(move || {
                    capture_workspace_forensics(&ws_for, &jid_for, last_tool_for.as_deref())
                })
                .await
                .unwrap_or_default();
                warn!(
                    job_id = %row.job_id,
                    profile = %row.profile_name,
                    tool_calls = row.tool_calls_count,
                    has_vendor_session = row.vendor_session_id.is_some(),
                    "marked stale background job interrupted on startup (no terminal result file)"
                );
                reconciled.push(ReconciledJob {
                    row,
                    outcome: ReconcileOutcome::Interrupted,
                    forensics: Some(forensics),
                });
            }
        }

        // Also recover recent undelivered terminal jobs (24h window) where notify=1.
        let since_24h = unix_now() - 86_400;
        let undelivered = self
            .db
            .list_undelivered_recent_terminal_jobs(since_24h)
            .await?;
        for mut row in undelivered {
            if seen_ids.contains(&row.job_id) {
                continue;
            }
            if self.active_jobs.lock().await.contains_key(&row.job_id) {
                continue;
            }
            seen_ids.insert(row.job_id.clone());
            self.db
                .set_background_job_injected(row.job_id.clone(), false)
                .await?;
            row.injected_to_context = false;

            if row.status == "interrupted" {
                let ws_for = PathBuf::from(&row.workspace);
                let jid_for = row.job_id.clone();
                let last_tool_for = row.last_tool.clone();
                let forensics = tokio::task::spawn_blocking(move || {
                    capture_workspace_forensics(&ws_for, &jid_for, last_tool_for.as_deref())
                })
                .await
                .unwrap_or_default();
                info!(
                    job_id = %row.job_id,
                    profile = %row.profile_name,
                    "recovering undelivered interrupted background job on startup"
                );
                reconciled.push(ReconciledJob {
                    row,
                    outcome: ReconcileOutcome::Interrupted,
                    forensics: Some(forensics),
                });
                continue;
            }

            let result_file = resolve_job_result_path(&row);
            let (rp_opt, body) = if let Some(parsed) = parse_job_result_file(&result_file) {
                (Some(result_file.display().to_string()), parsed.body)
            } else {
                (
                    row.result_path.clone(),
                    row.result_preview
                        .clone()
                        .unwrap_or_else(|| "(no output)".to_string()),
                )
            };
            let elapsed_secs =
                (row.finished_at.unwrap_or(row.created_at) - row.started_at.unwrap_or(row.created_at))
                    .max(0);
            let status = row.status.clone();
            info!(
                job_id = %row.job_id,
                profile = %row.profile_name,
                status = %status,
                "recovering undelivered recent terminal background job on startup"
            );
            reconciled.push(ReconciledJob {
                row,
                outcome: ReconcileOutcome::UndeliveredTerminal {
                    status,
                    result_path: rp_opt,
                    body,
                    elapsed_secs,
                },
                forensics: None,
            });
        }

        Ok(reconciled)
    }

    /// Phase 2 of startup reconciliation:
    /// - Re-attach background pollers for active cross-hub peer jobs (`ResumePeerPoll`).
    /// - Safely auto-resume interrupted jobs ONLY when they have a resumable `vendor_session_id`
    ///   (warm ACP `session/resume`) OR `tool_calls_count == 0` (capped at `MAX_AUTO_RESUME_ATTEMPTS`),
    ///   persisting `auto_resume_attempts` in SQLite BEFORE spawn.
    /// - Never blind cold-replay a worker with `tool_calls_count > 0`; instead wake the orchestrator
    ///   with `.tail` excerpt + git forensics.
    pub async fn deliver_reconciled_jobs(self: &Arc<Self>, reconciled: &[ReconciledJob]) {
        for rec in reconciled {
            if matches!(rec.outcome, ReconcileOutcome::ResumePeerPoll) {
                if let Ok(runner) = self.resolve_runner(&rec.row.profile_name) {
                    self.spawn_peer_job_poller(Arc::clone(&runner.config), rec.row.clone())
                        .await;
                }
                continue;
            }
            if !rec.row.notify || rec.row.chat_id == 0 {
                continue;
            }
            let Ok(runner) = self.resolve_runner(&rec.row.profile_name) else {
                warn!(
                    job_id = %rec.row.job_id,
                    profile = %rec.row.profile_name,
                    "cannot deliver reconciled job notification: profile runner not registered"
                );
                continue;
            };
            let max_orch_retries = runner
                .profile_cfg
                .persistence
                .effective_max_orchestrator_retries();
            let browser_backend = crate::browser::default_browser_backend(
                &runner.config.raw,
                &rec.row.profile_name,
            );

            if matches!(rec.outcome, ReconcileOutcome::Interrupted) {
                let empty_forensics = JobForensics::default();
                let forensics = rec.forensics.as_ref().unwrap_or(&empty_forensics);
                let backend_cfg = runner.config.raw.backends.get(&rec.row.backend_id);
                match evaluate_boot_auto_resume_for_backend(
                    &rec.row,
                    backend_cfg,
                    forensics.output_tail.as_deref(),
                    unix_now(),
                ) {
                    BootAutoResumeDecision::WarmSessionResume { vendor_session_id } => {
                        let next_attempts = match self
                            .db
                            .increment_background_job_auto_resume(rec.row.job_id.clone())
                            .await
                        {
                            Ok(n) => n,
                            Err(err) => {
                                warn!(job_id = %rec.row.job_id, error = %err, "failed incrementing auto_resume_attempts; escalating with forensics");
                                MAX_AUTO_RESUME_ATTEMPTS
                            }
                        };
                        if next_attempts <= MAX_AUTO_RESUME_ATTEMPTS {
                            let ws = PathBuf::from(&rec.row.workspace);
                            let resume_prompt = "Daemon restarted mid-task; review current workspace state and continue from where you left off.".to_string();
                            match self
                                .submit(DelegateRequest {
                                    profile_name: rec.row.profile_name.clone(),
                                    prompt: resume_prompt,
                                    attachments: Vec::new(),
                                    chat_id: rec.row.chat_id,
                                    thread_id: rec.row.thread_id,
                                    workspace: if ws.is_dir() { Some(ws) } else { None },
                                    backend_override: Some(rec.row.backend_id.clone()),
                                    backend_pinned: true,
                                    model_override: rec.row.model.clone(),
                                    notify: rec.row.notify,
                                    origin: "delegate".to_string(),
                                    verify_cmd: None,
                                    done_when: None,
                                    max_nudges: None,
                                    retry_of: Some(rec.row.job_id.clone()),
                                    caller_job_id: None,
                                    wait: false,
                                    cohort_id: rec.row.cohort_id.clone(),
                                    card_id: rec.row.card_id.clone(),
                                    resume_vendor_session_id: Some(vendor_session_id.clone()),
                                    auto_resume_attempts: next_attempts,
                                    resume_deadline: rec.row.resume_deadline,
                                })
                                .await
                            {
                                Ok(accepted) => {
                                    info!(
                                        orig_job_id = %rec.row.job_id,
                                        resumed_job_id = %accepted.job_id,
                                        vendor_session_id = %vendor_session_id,
                                        attempt = next_attempts,
                                        "safe boot auto-resume launched on warm vendor_session_id"
                                    );
                                    let _ = self
                                        .db
                                        .update_background_job_delivery(
                                            rec.row.job_id.clone(),
                                            true,
                                            true,
                                        )
                                        .await;
                                    continue;
                                }
                                Err(err) => {
                                    warn!(
                                        job_id = %rec.row.job_id,
                                        error = %err,
                                        "warm boot auto-resume failed to spawn; falling back to forensic wake-up"
                                    );
                                }
                            }
                        }
                    }
                    BootAutoResumeDecision::ColdReplayZeroTools => {
                        let next_attempts = match self
                            .db
                            .increment_background_job_auto_resume(rec.row.job_id.clone())
                            .await
                        {
                            Ok(n) => n,
                            Err(err) => {
                                warn!(job_id = %rec.row.job_id, error = %err, "failed incrementing auto_resume_attempts; escalating with forensics");
                                MAX_AUTO_RESUME_ATTEMPTS
                            }
                        };
                        if next_attempts <= MAX_AUTO_RESUME_ATTEMPTS {
                            let ws = PathBuf::from(&rec.row.workspace);
                            let replay_prompt = rec
                                .row
                                .prompt_full
                                .clone()
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or_else(|| rec.row.prompt_preview.clone());
                            match self
                                .submit(DelegateRequest {
                                    profile_name: rec.row.profile_name.clone(),
                                    prompt: replay_prompt,
                                    attachments: Vec::new(),
                                    chat_id: rec.row.chat_id,
                                    thread_id: rec.row.thread_id,
                                    workspace: if ws.is_dir() { Some(ws) } else { None },
                                    backend_override: Some(rec.row.backend_id.clone()),
                                    backend_pinned: true,
                                    model_override: rec.row.model.clone(),
                                    notify: rec.row.notify,
                                    origin: "delegate".to_string(),
                                    verify_cmd: None,
                                    done_when: None,
                                    max_nudges: None,
                                    retry_of: Some(rec.row.job_id.clone()),
                                    caller_job_id: None,
                                    wait: false,
                                    cohort_id: rec.row.cohort_id.clone(),
                                    card_id: rec.row.card_id.clone(),
                                    resume_vendor_session_id: None,
                                    auto_resume_attempts: next_attempts,
                                    resume_deadline: rec.row.resume_deadline,
                                })
                                .await
                            {
                                Ok(accepted) => {
                                    info!(
                                        orig_job_id = %rec.row.job_id,
                                        resumed_job_id = %accepted.job_id,
                                        attempt = next_attempts,
                                        "safe boot auto-resume re-launched zero-tool-call job"
                                    );
                                    let _ = self
                                        .db
                                        .update_background_job_delivery(
                                            rec.row.job_id.clone(),
                                            true,
                                            true,
                                        )
                                        .await;
                                    continue;
                                }
                                Err(err) => {
                                    warn!(
                                        job_id = %rec.row.job_id,
                                        error = %err,
                                        "zero-tool boot auto-resume failed to spawn; falling back to forensic wake-up"
                                    );
                                }
                            }
                        }
                    }
                    BootAutoResumeDecision::EscalateWithForensics { ref reason } => {
                        info!(
                            job_id = %rec.row.job_id,
                            reason = %reason,
                            "skipping boot auto-resume; waking orchestrator with forensics"
                        );
                    }
                }
            }

            let (synthetic_prompt, direct_msg) = match &rec.outcome {
                ReconcileOutcome::RecoveredFromFile {
                    status,
                    result_path,
                    body,
                    elapsed_secs,
                } => (
                    format_job_completion_injection_with_meta_for_job(
                        &rec.row.profile_name,
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        Some(result_path.as_str()),
                        body,
                        rec.row.attempt,
                        max_orch_retries,
                        rec.row
                            .prompt_full
                            .as_deref()
                            .is_some_and(is_browser_job_prompt),
                        browser_backend.as_deref(),
                    ),
                    format_job_completion_telegram(
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        body,
                        Some(result_path.as_str()),
                    ),
                ),
                ReconcileOutcome::UndeliveredTerminal {
                    status,
                    result_path,
                    body,
                    elapsed_secs,
                } => (
                    format_job_completion_injection_with_meta_for_job(
                        &rec.row.profile_name,
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        result_path.as_deref(),
                        body,
                        rec.row.attempt,
                        max_orch_retries,
                        rec.row
                            .prompt_full
                            .as_deref()
                            .is_some_and(is_browser_job_prompt),
                        browser_backend.as_deref(),
                    ),
                    format_job_completion_telegram(
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        body,
                        result_path.as_deref(),
                    ),
                ),
                ReconcileOutcome::Interrupted => {
                    let empty_forensics = JobForensics::default();
                    let forensics = rec.forensics.as_ref().unwrap_or(&empty_forensics);
                    let backend_cfg = runner.config.raw.backends.get(&rec.row.backend_id);
                    (
                        format_job_interrupted_with_forensics_for_backend(
                            &rec.row,
                            backend_cfg,
                            forensics,
                            max_orch_retries,
                        ),
                        format_job_interrupted_telegram_with_forensics(&rec.row, forensics),
                    )
                }
                ReconcileOutcome::ResumePeerPoll => continue,
            };
            deliver_job_completion(
                &runner,
                &self.db,
                &rec.row.job_id,
                rec.row.chat_id,
                rec.row.thread_id,
                synthetic_prompt,
                direct_msg,
            )
            .await;
        }
    }

    /// Reconcile stale DB rows on startup AND deliver missed notifications (convenience helper
    /// running both phases sequentially).
    pub async fn reconcile_on_startup(self: &Arc<Self>) -> Result<Vec<ReconciledJob>> {
        let reconciled = self.reconcile_stale_jobs_db().await?;
        self.deliver_reconciled_jobs(&reconciled).await;
        Ok(reconciled)
    }
}

async fn deliver_job_completion(
    runner: &Arc<ProfileRunner>,
    db: &Db,
    job_id: &str,
    chat_id: i64,
    thread_id: Option<i64>,
    synthetic_prompt: String,
    direct_msg: String,
) {
    match runner.profile_cfg.job_completion {
        JobCompletionMode::Direct => {
            let mut delivered = false;
            if let Some(ref tg) = runner.tg {
                let req = crate::outbox::OutboxEnqueueRequest::immediate(
                    runner.profile_name.clone(),
                    chat_id,
                    thread_id,
                    "job_direct",
                    direct_msg.clone(),
                );
                if let Ok(outcome) = crate::outbox::deliver_or_enqueue(db, Some(tg), req).await {
                    delivered = outcome.is_delivered_or_queued();
                }
            }
            let _ = db
                .update_background_job_delivery(job_id.to_string(), delivered, false)
                .await;
        }
        JobCompletionMode::Orchestrator => {
            let rx = runner
                .inject_job_completion_turn(
                    job_id.to_string(),
                    chat_id,
                    thread_id,
                    synthetic_prompt,
                    direct_msg,
                )
                .await;
            let _ = rx.await;
        }
    }
}

async fn deliver_cohort_completion(
    runner: &Arc<ProfileRunner>,
    db: &Db,
    job_ids: &[String],
    chat_id: i64,
    thread_id: Option<i64>,
    synthetic_prompt: String,
    direct_msg: String,
) {
    match runner.profile_cfg.job_completion {
        JobCompletionMode::Direct => {
            let mut delivered = false;
            if let Some(ref tg) = runner.tg {
                let req = crate::outbox::OutboxEnqueueRequest::immediate(
                    runner.profile_name.clone(),
                    chat_id,
                    thread_id,
                    "job_direct",
                    direct_msg.clone(),
                );
                if let Ok(outcome) = crate::outbox::deliver_or_enqueue(db, Some(tg), req).await {
                    delivered = outcome.is_delivered_or_queued();
                }
            }
            for jid in job_ids {
                let _ = db
                    .update_background_job_delivery(jid.clone(), delivered, false)
                    .await;
            }
        }
        JobCompletionMode::Orchestrator => {
            let rx = runner
                .inject_cohort_completion_turn(
                    job_ids.to_vec(),
                    chat_id,
                    thread_id,
                    synthetic_prompt,
                    direct_msg,
                )
                .await;
            let _ = rx.await;
        }
    }
}

fn resolve_board_db_path_for_config(config: &ResolvedConfig) -> PathBuf {
    config
        .raw
        .kanban
        .as_ref()
        .and_then(|k| k.board_db.as_deref())
        .and_then(|p| expand_tilde_str(p).ok())
        .unwrap_or_else(|| config.state_db_path.with_file_name("board.sqlite"))
}

/// Path to the periodic bounded output tail file `.tau-jobs/<job_id>.tail`.
pub fn job_tail_path(workspace: &Path, job_id: &str) -> PathBuf {
    workspace.join(".tau-jobs").join(format!("{job_id}.tail"))
}

/// Persist a bounded tail excerpt (at most `MAX_JOB_TAIL_BYTES` UTF-8 bytes) to `.tau-jobs/<job_id>.tail`.
pub fn write_job_tail_file(workspace: &Path, job_id: &str, tail_text: &str) -> Result<PathBuf> {
    let dir = workspace.join(".tau-jobs");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{job_id}.tail"));
    let trimmed = tail_text.trim();
    let bounded = if trimmed.len() <= MAX_JOB_TAIL_BYTES {
        trimmed.to_string()
    } else {
        let start = trimmed.len().saturating_sub(MAX_JOB_TAIL_BYTES);
        let mut char_start = start;
        while char_start < trimmed.len() && !trimmed.is_char_boundary(char_start) {
            char_start += 1;
        }
        trimmed[char_start..].to_string()
    };
    std::fs::write(&path, bounded)?;
    Ok(path)
}

/// Read `.tau-jobs/<job_id>.tail` if present and non-empty.
pub fn read_job_tail_file(workspace: &Path, job_id: &str) -> Option<String> {
    let path = job_tail_path(workspace, job_id);
    let content = std::fs::read_to_string(path).ok()?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Capture short `git rev-parse --short HEAD` if `workspace` is a git repository.
pub fn capture_git_short_head(workspace: &Path) -> Option<String> {
    if !workspace.is_dir() {
        return None;
    }
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Capture lightweight workspace/git forensics (`branch`, `head_sha`, `git status --short`,
/// `last_tool`, and `.tau-jobs/<job_id>.tail`) when a background worker is interrupted.
pub fn capture_workspace_forensics(
    workspace: &Path,
    job_id: &str,
    last_tool: Option<&str>,
) -> JobForensics {
    let mut forensics = JobForensics {
        last_tool: last_tool
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        output_tail: read_job_tail_file(workspace, job_id),
        ..Default::default()
    };
    if !workspace.is_dir() {
        return forensics;
    }
    if let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .output()
    {
        if out.status.success() {
            let b = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !b.is_empty() {
                forensics.branch = Some(b);
            }
        }
    }
    forensics.head_sha = capture_git_short_head(workspace);
    if let Ok(out) = std::process::Command::new("git")
        .args(["status", "--short"])
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .output()
    {
        if out.status.success() {
            let raw = String::from_utf8_lossy(&out.stdout);
            forensics.dirty_files = raw
                .lines()
                .map(str::trim_end)
                .filter(|l| !l.trim().is_empty())
                .take(20)
                .map(ToString::to_string)
                .collect();
        }
    }
    forensics
}

/// Format a compact, strictly factual forensic summary block for an interrupted worker.
pub fn format_forensics_block(forensics: &JobForensics) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    match (&forensics.branch, &forensics.head_sha) {
        (Some(b), Some(sha)) => parts.push(format!("Git: {b} @ {sha}")),
        (Some(b), None) => parts.push(format!("Git: {b}")),
        (None, Some(sha)) => parts.push(format!("Git: @ {sha}")),
        (None, None) => {}
    }
    if !forensics.dirty_files.is_empty() {
        parts.push(format!(
            "Uncommitted ({}): {}",
            forensics.dirty_files.len(),
            forensics.dirty_files.join(", ")
        ));
    }
    if let Some(ref tool) = forensics.last_tool {
        parts.push(format!("Last tool: {tool}"));
    }
    if let Some(ref tail) = forensics.output_tail {
        let excerpt = extract_output_tail(tail, 10, 800).unwrap_or_else(|| tail.clone());
        parts.push(format!("Output tail:\n{excerpt}"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Evaluate whether an interrupted job may be safely auto-resumed on daemon startup
/// (convenience wrapper when backend configuration is not provided).
pub fn evaluate_boot_auto_resume(
    row: &BackgroundJobRow,
    tail_excerpt: Option<&str>,
    now: i64,
) -> BootAutoResumeDecision {
    evaluate_boot_auto_resume_for_backend(row, None, tail_excerpt, now)
}

/// Evaluate whether an interrupted job may be safely auto-resumed on daemon startup,
/// taking the job's backend capabilities into account.
///
/// Safety invariants:
/// - Never auto-resume past `MAX_AUTO_RESUME_ATTEMPTS` (2) or past `resume_deadline`.
/// - Never auto-resume if a worker stop tag (`[NEEDS_HUMAN]`, `[ESCALATE_BROWSER]`, `[EXHAUSTED]`)
///   appeared in `.tau-jobs/<id>.tail`.
/// - Warm session resume (`WarmSessionResume`) is ONLY permitted when:
///   - The backend actually supports warm session resume (`acp`, `claude_stream_json`,
///     `agy_stream_json` — NEVER stateless `browser_stream_json`, `codex_jsonl`, or `plain_text`),
///   - AND `vendor_session_id` is a real, non-`pending-*` session identifier.
/// - NEVER blind auto-resume browser/checkout jobs (`browser_stream_json` or browser prompt)
///   without a warm resumable session: mark interrupted and notify orchestrator/user with
///   forensics so no unintended double-submit or blind wandering occurs.
/// - NEVER blind cold-replay a worker with `tool_calls_count > 0` (or a started `plain_text`
///   worker whose tool count is unobserved) without a resumable session.
/// - When `tool_calls_count == 0` and `prompt_full` is present on a safe non-browser job,
///   `ColdReplayZeroTools` replays the full original prompt (never a bare continuation prompt).
pub fn evaluate_boot_auto_resume_for_backend(
    row: &BackgroundJobRow,
    backend_cfg: Option<&BackendConfig>,
    tail_excerpt: Option<&str>,
    now: i64,
) -> BootAutoResumeDecision {
    if row.remote_peer.is_some() {
        return BootAutoResumeDecision::EscalateWithForensics {
            reason: "remote peer job is tracked via peer poller".to_string(),
        };
    }
    if row.auto_resume_attempts >= MAX_AUTO_RESUME_ATTEMPTS {
        return BootAutoResumeDecision::EscalateWithForensics {
            reason: format!(
                "auto-resume cap reached ({}/{MAX_AUTO_RESUME_ATTEMPTS})",
                row.auto_resume_attempts
            ),
        };
    }
    if let Some(deadline) = row.resume_deadline {
        if now >= deadline {
            return BootAutoResumeDecision::EscalateWithForensics {
                reason: "auto-resume deadline expired".to_string(),
            };
        }
    }
    if let Some(tail) = tail_excerpt {
        if parse_worker_stop_tag(tail).is_some() {
            return BootAutoResumeDecision::EscalateWithForensics {
                reason: "worker stop tag detected in output tail".to_string(),
            };
        }
    }

    let backend_supports_warm = backend_cfg
        .map(crate::session::backend_supports_warm_session_resume)
        .unwrap_or(true);

    let resumable_vs_id = row
        .vendor_session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| crate::session::is_resumable_vendor_session_id(s));

    if backend_supports_warm {
        if let Some(vs_id) = resumable_vs_id {
            return BootAutoResumeDecision::WarmSessionResume {
                vendor_session_id: vs_id.to_string(),
            };
        }
    }

    let is_browser_backend = backend_cfg.is_some_and(|cfg| {
        cfg.kind == BackendKind::HeadlessCli
            && cfg.protocol.as_deref() == Some("browser_stream_json")
    });
    let is_browser_prompt = row
        .prompt_full
        .as_deref()
        .is_some_and(is_browser_job_prompt)
        || is_browser_job_prompt(&row.prompt_preview);

    if is_browser_backend || is_browser_prompt {
        return BootAutoResumeDecision::EscalateWithForensics {
            reason: if !backend_supports_warm {
                format!(
                    "stateless browser backend '{}' does not support warm session resume (tool_calls={}); skipping blind auto-resume to prevent unintended browser/checkout replay",
                    row.backend_id, row.tool_calls_count
                )
            } else {
                format!(
                    "browser job has no resumable vendor_session_id (tool_calls={}); skipping blind auto-resume to prevent unintended browser/checkout replay",
                    row.tool_calls_count
                )
            },
        };
    }

    let is_plain_text_started = row.started_at.is_some()
        && backend_cfg.is_some_and(|cfg| {
            cfg.kind == BackendKind::HeadlessCli && cfg.protocol.as_deref() == Some("plain_text")
        });
    if is_plain_text_started {
        return BootAutoResumeDecision::EscalateWithForensics {
            reason: format!(
                "stateless plain_text backend '{}' cannot verify zero side effects after start; refusing blind cold replay",
                row.backend_id
            ),
        };
    }

    if row.tool_calls_count == 0
        && row
            .prompt_full
            .as_deref()
            .is_some_and(|p| !p.trim().is_empty())
    {
        return BootAutoResumeDecision::ColdReplayZeroTools;
    }

    BootAutoResumeDecision::EscalateWithForensics {
        reason: if !backend_supports_warm {
            format!(
                "stateless backend '{}' does not support warm session resume and worker ran {} tool call(s); refusing blind cold replay",
                row.backend_id, row.tool_calls_count
            )
        } else if row.tool_calls_count > 0 {
            format!(
                "worker ran {} tool call(s) without a resumable vendor_session_id; refusing blind cold replay",
                row.tool_calls_count
            )
        } else {
            "missing full prompt and resumable vendor_session_id".to_string()
        },
    }
}

/// Format an interrupted-job synthetic turn enriched with git/workspace forensics and `.tail` excerpt.
pub fn format_job_interrupted_with_forensics(
    row: &BackgroundJobRow,
    forensics: &JobForensics,
    max_orchestrator_retries: u8,
) -> String {
    format_job_interrupted_with_forensics_for_backend(row, None, forensics, max_orchestrator_retries)
}

/// Format an interrupted-job synthetic turn enriched with backend-aware warm-resume status,
/// git/workspace forensics, and `.tail` excerpt.
pub fn format_job_interrupted_with_forensics_for_backend(
    row: &BackgroundJobRow,
    backend_cfg: Option<&BackendConfig>,
    forensics: &JobForensics,
    max_orchestrator_retries: u8,
) -> String {
    let mut out = format_job_interrupted_injection_with_meta(
        &row.profile_name,
        &row.job_id,
        &row.prompt_preview,
        row.attempt,
        max_orchestrator_retries,
    );
    if row.tool_calls_count > 0 {
        out.push_str(&format!(
            "\nNote: {} tool call(s) ran before interruption (skipped blind cold replay).",
            row.tool_calls_count
        ));
    }
    let backend_supports_warm = backend_cfg
        .map(crate::session::backend_supports_warm_session_resume)
        .unwrap_or(true);
    let is_browser_backend = backend_cfg.is_some_and(|cfg| {
        cfg.kind == BackendKind::HeadlessCli
            && cfg.protocol.as_deref() == Some("browser_stream_json")
    });
    let is_browser_prompt = row
        .prompt_full
        .as_deref()
        .is_some_and(is_browser_job_prompt)
        || is_browser_job_prompt(&row.prompt_preview);
    if (is_browser_backend || is_browser_prompt) && !backend_supports_warm {
        out.push_str(&format!(
            "\nNote: stateless browser backend `{}` does not support warm resume; verify whether any browser/checkout action already completed before retrying with `tau browser`.",
            row.backend_id
        ));
    }
    if let Some(block) = format_forensics_block(forensics) {
        out.push('\n');
        out.push_str(&block);
    }
    let can_warm_continue = row.vendor_session_id.as_deref().is_some_and(|vs| {
        backend_cfg
            .map(|cfg| crate::session::supports_warm_session_resume_id(cfg, vs))
            .unwrap_or_else(|| crate::session::is_resumable_vendor_session_id(vs))
    });
    if can_warm_continue {
        out.push_str(&format!(
            "\nWarm session available: `tau job continue {} --prompt '...'`",
            row.job_id
        ));
    }
    out
}

/// Format a direct Telegram notice for an interrupted job enriched with any available forensics.
pub fn format_job_interrupted_telegram_with_forensics(
    row: &BackgroundJobRow,
    forensics: &JobForensics,
) -> String {
    let mut out = format_job_interrupted_telegram(&row.job_id, &row.prompt_preview);
    if let Some(block) = format_forensics_block(forensics) {
        out.push('\n');
        out.push_str(&block);
    }
    out
}

/// Format ONE combined synthetic orchestrator wake-up for a settled parallel cohort.
#[allow(clippy::too_many_arguments)]
pub fn format_cohort_completion_injection(
    cohort_id: &str,
    profile_name: &str,
    settled: &[BackgroundJobRow],
    still_running: &[BackgroundJobRow],
    bodies: &HashMap<String, String>,
    max_orchestrator_retries: u8,
    early_blocker: bool,
    barrier_timed_out: bool,
) -> String {
    let total = settled.len() + still_running.len();
    let reason_tag = if early_blocker {
        "early wake-up: blocker/timeout"
    } else if barrier_timed_out {
        "barrier timeout"
    } else {
        "all settled"
    };
    let mut out = format!(
        "[Cohort {cohort_id} ({}/{} settled; {reason_tag})]",
        settled.len(),
        total
    );
    let per_job_excerpt_cap = (MAX_INJECTED_REPORT_EXCERPT_CHARS / settled.len().max(1)).max(400);
    for row in settled {
        let elapsed = (row.finished_at.unwrap_or(row.created_at)
            - row.started_at.unwrap_or(row.created_at))
        .max(0);
        let body = bodies
            .get(&row.job_id)
            .map(String::as_str)
            .or(row.result_preview.as_deref())
            .unwrap_or("(no output)");
        let excerpt = truncate_report_excerpt(body, per_job_excerpt_cap);
        let peer_tag = match (&row.remote_peer, &row.remote_job_id) {
            (Some(p), Some(rj)) => format!(" [peer:{p}/{rj}]"),
            _ => String::new(),
        };
        let report_path = row.result_path.as_deref().unwrap_or("(no file)");
        out.push_str(&format!(
            "\n\n- [Background job {} {} in {}s]{peer_tag} {}\n  Report: {report_path}\n  {excerpt}",
            row.job_id, row.status, elapsed, row.prompt_preview
        ));
    }
    if !still_running.is_empty() {
        out.push_str("\n\nStill running in cohort:");
        for r in still_running {
            out.push_str(&format!(
                "\n- {} ({}) — {}",
                r.job_id, r.status, r.prompt_preview
            ));
        }
    }
    let failed_ids: Vec<&str> = settled
        .iter()
        .filter(|r| matches!(r.status.as_str(), "failed" | "timed_out" | "interrupted"))
        .map(|r| r.job_id.as_str())
        .collect();
    if !failed_ids.is_empty() {
        let profile_flag = if profile_name.trim().is_empty() {
            String::new()
        } else {
            format!(" --profile {profile_name}")
        };
        out.push_str(&format!(
            "\n\n[Action: cohort '{cohort_id}' has failed/timed-out job(s): {} (max retries: {max_orchestrator_retries}). Diagnose failures and re-delegate failed items via `tau delegate{profile_flag} --retry-of <job_id> --prompt '...'` unless a hard-stop boundary was hit.]",
            failed_ids.join(", ")
        ));
    }
    out
}

/// Format ONE combined direct Telegram report for a settled parallel cohort.
pub fn format_cohort_completion_telegram(
    cohort_id: &str,
    settled: &[BackgroundJobRow],
    still_running: &[BackgroundJobRow],
    bodies: &HashMap<String, String>,
    early_blocker: bool,
    barrier_timed_out: bool,
) -> String {
    let header_icon = if early_blocker || barrier_timed_out {
        "⚠️"
    } else if settled.iter().all(|r| r.status == "completed") {
        "✅"
    } else {
        "⚠️"
    };
    let mut lines = vec![format!(
        "{header_icon} **Cohort `{cohort_id}`** ({}/{} settled)",
        settled.len(),
        settled.len() + still_running.len()
    )];
    for row in settled {
        let icon = job_status_icon(&row.status);
        let peer_tag = match (&row.remote_peer, &row.remote_job_id) {
            (Some(p), Some(rj)) => format!(" [peer:{p}/{rj}]"),
            _ => String::new(),
        };
        let snippet = bodies
            .get(&row.job_id)
            .map(|b| make_prompt_preview(b, 200))
            .or_else(|| row.result_preview.as_deref().map(|p| make_prompt_preview(p, 200)))
            .unwrap_or_else(|| "(no output)".to_string());
        lines.push(format!(
            "• {icon} `{}` ({}){peer_tag} — {}\n  {snippet}",
            row.job_id, row.status, row.prompt_preview
        ));
    }
    if !still_running.is_empty() {
        lines.push(format!("⏳ Still running: {} job(s)", still_running.len()));
    }
    lines.join("\n")
}

/// Resolve the expected `.tau-jobs/<job_id>.md` path for a job row.
pub fn resolve_job_result_path(row: &BackgroundJobRow) -> PathBuf {
    if let Some(ref p) = row.result_path {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    Path::new(&row.workspace)
        .join(".tau-jobs")
        .join(format!("{}.md", row.job_id))
}

/// Parse a `.tau-jobs/<job_id>.md` file written by `write_job_result_file`.
/// Returns `Some` only when the file exists and contains a recognized terminal status
/// (`completed | failed | cancelled | timed_out`).
pub fn parse_job_result_file(path: &Path) -> Option<ParsedJobResultFile> {
    let content = std::fs::read_to_string(path).ok()?;
    let (header, body) = content.split_once("\n---\n")?;
    let status = header.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("- Status:")?.trim();
        let clean = rest.trim_matches('`').trim();
        if matches!(clean, "completed" | "failed" | "cancelled" | "timed_out") {
            Some(clean.to_string())
        } else {
            None
        }
    })?;
    let finished_at = std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or_else(unix_now);
    Some(ParsedJobResultFile {
        status,
        body: body.trim().to_string(),
        finished_at,
    })
}

/// Format the synthetic turn injected into main chat when a delegated job reaches a terminal state.
pub fn format_job_completion_injection(
    job_id: &str,
    status: &str,
    elapsed_secs: i64,
    prompt_preview: &str,
    result_path: Option<&str>,
    full_body: &str,
) -> String {
    format_job_completion_injection_with_meta(
        "",
        job_id,
        status,
        elapsed_secs,
        prompt_preview,
        result_path,
        full_body,
        1,
        2,
    )
}

/// Returns `true` when `prompt` is a `tau browser` job prompt (starts with `BROWSER_PREAMBLE`).
pub fn is_browser_job_prompt(prompt: &str) -> bool {
    prompt.trim_start().starts_with(BROWSER_PREAMBLE)
}

/// Format the synthetic turn injected into main chat when a delegated job reaches a terminal state,
/// enriched with attempt lineage and actionable persistence/escalation cues (G1-compliant user turn).
#[allow(clippy::too_many_arguments)]
pub fn format_job_completion_injection_with_meta(
    profile_name: &str,
    job_id: &str,
    status: &str,
    elapsed_secs: i64,
    prompt_preview: &str,
    result_path: Option<&str>,
    full_body: &str,
    attempt: u8,
    max_orchestrator_retries: u8,
) -> String {
    format_job_completion_injection_with_meta_for_job(
        profile_name,
        job_id,
        status,
        elapsed_secs,
        prompt_preview,
        result_path,
        full_body,
        attempt,
        max_orchestrator_retries,
        false,
        None,
    )
}

/// Like [`format_job_completion_injection_with_meta`], but omits any special
/// CAPTCHA/browser-gate action cue when `is_browser_job` is `true` so a `tau browser` job result
/// stands naturally on its own.
#[allow(clippy::too_many_arguments)]
pub fn format_job_completion_injection_with_meta_for_job(
    profile_name: &str,
    job_id: &str,
    status: &str,
    elapsed_secs: i64,
    prompt_preview: &str,
    result_path: Option<&str>,
    full_body: &str,
    attempt: u8,
    max_orchestrator_retries: u8,
    is_browser_job: bool,
    browser_backend: Option<&str>,
) -> String {
    let report_path = result_path.unwrap_or("(no file)");
    let excerpt = truncate_report_excerpt(full_body, MAX_INJECTED_REPORT_EXCERPT_CHARS);
    let mut out = format!(
        "[Background job {job_id} {status} in {elapsed_secs}s] {prompt_preview}\n\
         Report: {report_path}\n\
         {excerpt}"
    );

    let eff_attempt = attempt.max(1);
    let eff_max_retries = max_orchestrator_retries.min(MAX_ORCHESTRATOR_RETRIES_CAP);
    let max_attempts = eff_max_retries.saturating_add(1);
    let retries_used = eff_attempt.saturating_sub(1);
    let profile_flag = if profile_name.trim().is_empty() {
        String::new()
    } else {
        format!(" --profile {profile_name}")
    };

    if let Some(WorkerStopTag::NeedsHuman { kind, .. }) = parse_worker_stop_tag(full_body) {
        out.push_str(&format!(
            "\n[Action: worker stopped at hard-stop boundary ({kind}). Report concisely to the user and ask for confirmation or clarification.]"
        ));
    } else if let Some(reason) = (!is_browser_job)
        .then(|| detect_browser_escalation_for_status(status, full_body))
        .flatten()
    {
        if retries_used < eff_max_retries {
            let backend_note = match browser_backend.map(str::trim).filter(|b| !b.is_empty()) {
                Some(b) => format!("browser backend `{b}`"),
                None => "configured browser backend".to_string(),
            };
            out.push_str(&format!(
                "\n[Action: CAPTCHA/browser-gate blocker ({reason}) on attempt {eff_attempt}/{max_attempts}. Do NOT stop or ask the user — never refuse on a web obstacle; immediately re-delegate via `tau browser{profile_flag} --task \"...\" --retry-of {job_id}` ({backend_note}). Pass ONLY the plain goal, URL, and desired outcome in `--task` — do NOT add obstacle-handling instructions or micromanage (`tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate).]"
            ));
        } else {
            out.push_str(&format!(
                "\n[Action: retry budget exhausted ({eff_attempt}/{max_attempts}) after CAPTCHA/browser-gate escalation. Report concise root cause, approaches tried, and next options to the user.]"
            ));
        }
    } else if matches!(status, "failed" | "timed_out" | "interrupted")
        || is_empty_job_output(full_body)
        || matches!(
            parse_worker_stop_tag(full_body),
            Some(WorkerStopTag::Exhausted(_))
        )
    {
        if retries_used < eff_max_retries {
            out.push_str(&format!(
                "\n[Action: {status} on attempt {eff_attempt}/{max_attempts}. Unless this hit a hard-stop boundary (spend/destructive/ambiguous), diagnose the failure and immediately re-delegate with a distinct approach or alternate backend using `tau delegate{profile_flag} --retry-of {job_id} --prompt '...'` — do not ask the user whether to retry.]"
            ));
        } else {
            out.push_str(&format!(
                "\n[Action: retry budget exhausted ({eff_attempt}/{max_attempts}). Report concise root cause, what distinct approaches were tried, and next options to the user.]"
            ));
        }
    }

    out
}

/// Format a compact, strictly factual active + recent-2h background job summary injected once on
/// fresh interactive sessions (`opened_fresh == true`). Returns `None` when `jobs` is empty
/// (0 token overhead when idle).
pub fn format_fresh_session_job_context(jobs: &[BackgroundJobRow], now: i64) -> Option<String> {
    if jobs.is_empty() {
        return None;
    }
    let mut lines: Vec<String> = Vec::with_capacity(jobs.len() + 2);
    lines.push("[Recent background jobs (active + last 2h):".to_string());
    for j in jobs {
        let preview = make_prompt_preview(&j.prompt_preview, 72);
        if is_non_terminal_job_status(&j.status) {
            let elapsed = format_elapsed_compact((now - j.started_at.unwrap_or(j.created_at)).max(0));
            lines.push(format!("- {} | {} ({elapsed}) | \"{preview}\"", j.job_id, j.status));
        } else {
            let finished = j.finished_at.unwrap_or(j.created_at);
            let ago = format_elapsed_compact((now - finished).max(0));
            let dur = format_elapsed_compact((finished - j.started_at.unwrap_or(j.created_at)).max(0));
            let undeliv = if j.notify && !j.delivered_to_chat {
                ", undelivered"
            } else {
                ""
            };
            let result_part = j
                .result_preview
                .as_deref()
                .map(|r| make_prompt_preview(r, 80))
                .filter(|r| !r.is_empty())
                .map(|r| format!(" -> {r}"))
                .unwrap_or_default();
            lines.push(format!(
                "- {} | {} ({ago} ago, {dur}{undeliv}) | \"{preview}\"{result_part}",
                j.job_id, j.status
            ));
        }
    }
    lines.push("Inspect full output via `tau job show <id>` or `.tau-jobs/<id>.md`.]".to_string());
    Some(lines.join("\n"))
}

/// Canonical interruption notice text.
pub fn format_job_interrupted_notice(job_id: &str) -> String {
    format!("⚠️ job {job_id} was interrupted by a tau restart")
}

/// Format the synthetic turn injected into main chat when a job was interrupted by a daemon restart.
pub fn format_job_interrupted_injection(job_id: &str, prompt_preview: &str) -> String {
    format_job_interrupted_injection_with_meta("", job_id, prompt_preview, 1, 2)
}

/// Format the synthetic turn injected into main chat when a job was interrupted by a daemon restart,
/// enriched with attempt lineage and an actionable `[Action: ...]` re-delegate cue.
pub fn format_job_interrupted_injection_with_meta(
    profile_name: &str,
    job_id: &str,
    prompt_preview: &str,
    attempt: u8,
    max_orchestrator_retries: u8,
) -> String {
    let mut out = format!(
        "[Background job {job_id} interrupted] {prompt_preview}\n{}",
        format_job_interrupted_notice(job_id)
    );
    let eff_attempt = attempt.max(1);
    let eff_max_retries = max_orchestrator_retries.min(MAX_ORCHESTRATOR_RETRIES_CAP);
    let max_attempts = eff_max_retries.saturating_add(1);
    let retries_used = eff_attempt.saturating_sub(1);
    let profile_flag = if profile_name.trim().is_empty() {
        String::new()
    } else {
        format!(" --profile {profile_name}")
    };

    if retries_used < eff_max_retries {
        out.push_str(&format!(
            "\n[Action: interrupted on attempt {eff_attempt}/{max_attempts}. Unless this hit a hard-stop boundary (spend/destructive/ambiguous), diagnose any partial progress and immediately re-delegate using `tau delegate{profile_flag} --retry-of {job_id} --prompt '...'` — do not ask the user whether to retry.]"
        ));
    } else {
        out.push_str(&format!(
            "\n[Action: retry budget exhausted ({eff_attempt}/{max_attempts}). Report concise status, any partial progress, and next options to the user.]"
        ));
    }
    out
}

/// Format the direct/fallback Telegram post when a job was interrupted by a daemon restart.
pub fn format_job_interrupted_telegram(job_id: &str, prompt_preview: &str) -> String {
    format!(
        "{}\n**Task:** {prompt_preview}",
        format_job_interrupted_notice(job_id)
    )
}

fn truncate_report_excerpt(full_body: &str, max_chars: usize) -> String {
    let trimmed = full_body.trim();
    if trimmed.is_empty() {
        return "(no output)".to_string();
    }
    let total_chars = trimmed.chars().count();
    if total_chars <= max_chars {
        return trimmed.to_string();
    }
    let byte_end = trimmed
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    let candidate = &trimmed[..byte_end];
    let min_keep = candidate.len() / 2;
    let cut = candidate
        .rfind("\n\n")
        .filter(|&i| i >= min_keep)
        .or_else(|| candidate.rfind('\n').filter(|&i| i >= min_keep))
        .or_else(|| candidate.rfind(char::is_whitespace).filter(|&i| i >= min_keep))
        .map(|i| &candidate[..i])
        .unwrap_or(candidate)
        .trim_end();
    let shown = cut.chars().count();
    let omitted = total_chars.saturating_sub(shown);
    format!("{cut}\n… ({omitted} more chars in report file)")
}

/// Maximum body preview characters included in a direct/fallback Telegram job notification.
/// Full worker reports are written to `.tau-jobs/<job_id>.md`; Telegram only receives a
/// compact 1–2 line summary + report path so direct/fallback posts never dump raw Markdown walls.
pub const MAX_TELEGRAM_JOB_BODY_CHARS: usize = 180;
const MAX_TELEGRAM_JOB_TASK_CHARS: usize = 72;
const MAX_TELEGRAM_JOB_REPORT_PATH_CHARS: usize = 64;

/// Format a completed/failed/cancelled/timed-out background job notification for Telegram.
///
/// Produces a compact, mobile-friendly summary (status header, short task preview, 1–2 line
/// excerpt capped at `MAX_TELEGRAM_JOB_BODY_CHARS`, and optional report path) so direct or
/// fallback posts stay concise (`<= 400` chars) and never dump raw multi-paragraph Markdown.
pub fn format_job_completion_telegram(
    job_id: &str,
    status: &str,
    elapsed_secs: i64,
    prompt_preview: &str,
    full_body: &str,
    result_path: Option<&str>,
) -> String {
    let icon = match status {
        "completed" => "✅",
        "cancelled" => "🚫",
        "timed_out" => "⏱",
        _ => "❌",
    };
    let task = make_prompt_preview(prompt_preview, MAX_TELEGRAM_JOB_TASK_CHARS);
    let preview = compact_telegram_job_preview(full_body, MAX_TELEGRAM_JOB_BODY_CHARS);
    let report_line = result_path
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| format!("\n**Report:** `{}`", format_telegram_report_path(p)))
        .unwrap_or_default();
    format!(
        "{icon} **Background job `{job_id}` {status}** ({elapsed_secs}s)\n**Task:** {task}\n{preview}{report_line}"
    )
}

fn format_telegram_report_path(result_path: &str) -> String {
    let trimmed = result_path.trim();
    if let Some(idx) = trimmed.rfind(".tau-jobs/") {
        return trimmed[idx..].to_string();
    }
    if let Some(idx) = trimmed.rfind(".tau-jobs\\") {
        return trimmed[idx..].replace('\\', "/");
    }
    let char_count = trimmed.chars().count();
    if char_count <= MAX_TELEGRAM_JOB_REPORT_PATH_CHARS {
        trimmed.to_string()
    } else {
        let keep = MAX_TELEGRAM_JOB_REPORT_PATH_CHARS.saturating_sub(1);
        let tail: String = trimmed.chars().skip(char_count - keep).collect();
        format!("…{tail}")
    }
}

fn compact_telegram_job_preview(full_body: &str, max_chars: usize) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    for raw_line in full_body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches('#')
            .trim_start_matches('>')
            .trim();
        if cleaned.is_empty() {
            continue;
        }
        let single = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        if !single.is_empty() {
            lines.push(single);
            if lines.len() >= 2 {
                break;
            }
        }
    }
    let joined = if lines.is_empty() {
        let fallback = full_body
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("```") && !l.starts_with("~~~"))
            .collect::<Vec<_>>()
            .join(" ");
        let collapsed = fallback.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            return "(no output)".to_string();
        }
        collapsed
    } else {
        lines.join("\n")
    };
    if joined.chars().count() <= max_chars {
        return joined;
    }
    let byte_end = joined
        .char_indices()
        .nth(max_chars.saturating_sub(1))
        .map(|(idx, _)| idx)
        .unwrap_or(joined.len());
    let candidate = &joined[..byte_end];
    let min_keep = candidate.len() / 2;
    let cut = candidate
        .rfind('\n')
        .filter(|&i| i >= min_keep)
        .or_else(|| candidate.rfind(char::is_whitespace).filter(|&i| i >= min_keep))
        .map(|i| &candidate[..i])
        .unwrap_or(candidate)
        .trim_end();
    format!("{cut}…")
}

pub fn make_prompt_preview(text: &str, max_chars: usize) -> String {
    let browser_stripped = crate::browser::browser_prompt_preview(text);
    let source = browser_stripped.as_deref().unwrap_or(text);
    let single_line: String = source
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if single_line.chars().count() > max_chars {
        let cut: String = single_line.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    } else {
        single_line
    }
}

/// Strictly factual user-voice data lines bridging completed background jobs into interactive context.
/// Contains zero system/role directives and zero unsolicited prompts (G1 compliant).
pub fn format_context_bridge_lines(jobs: &[BackgroundJobRow]) -> String {
    let mut out = String::new();
    for job in jobs {
        let path_str = job.result_path.as_deref().unwrap_or("(no file)");
        out.push_str(&format!(
            "[Background job {} ({}): \"{}\" -> full output saved at {}]\n",
            job.job_id, job.status, job.prompt_preview, path_str
        ));
    }
    out
}

pub fn format_jobs_telegram(jobs: &[BackgroundJobRow], now: i64) -> String {
    if jobs.is_empty() {
        return "No background jobs yet. Start one with `/bg <task>`.".to_string();
    }

    let mut active = Vec::new();
    let mut recent = Vec::new();
    for j in jobs {
        if is_non_terminal_job_status(&j.status) {
            active.push(j);
        } else if recent.len() < 5 {
            recent.push(j);
        }
    }

    let mut lines = Vec::new();
    if !active.is_empty() {
        lines.push("**Active background jobs:**".to_string());
        for j in active {
            let icon = if j.status == "running" { "🔄" } else { "⏳" };
            let elapsed = (now - j.started_at.unwrap_or(j.created_at)).max(0);
            let peer_tag = match (&j.remote_peer, &j.remote_job_id) {
                (Some(p), Some(rj)) => format!(" [peer:{p}/{rj}]"),
                _ => String::new(),
            };
            let cohort_tag = j
                .cohort_id
                .as_deref()
                .map(|c| format!(" [cohort:{c}]"))
                .unwrap_or_default();
            lines.push(format!(
                "• {icon} `{}` ({}, {}s){peer_tag}{cohort_tag} — {}",
                j.job_id, j.status, elapsed, j.prompt_preview
            ));
        }
    }
    if !recent.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push("**Recent jobs:**".to_string());
        for j in recent {
            let icon = match j.status.as_str() {
                "completed" => "✅",
                "cancelled" => "🚫",
                "timed_out" => "⏱",
                "interrupted" => "⚠️",
                _ => "❌",
            };
            let elapsed = match (j.started_at, j.finished_at) {
                (Some(s), Some(f)) => format!("{}s", (f - s).max(0)),
                _ => format!("{}s", (j.finished_at.unwrap_or(now) - j.created_at).max(0)),
            };
            lines.push(format!(
                "• {icon} `{}` ({}, {}) — {}",
                j.job_id, j.status, elapsed, j.prompt_preview
            ));
        }
    }

    lines.join("\n")
}

/// Extract the latest meaningful single-line assistant status from streaming text.
pub fn extract_latest_status_line(text: &str) -> Option<String> {
    for raw_line in text.lines().rev() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("```")
            || trimmed.starts_with("~~~")
            || trimmed.chars().all(|c| matches!(c, '-' | '*' | '_' | '=' | '`'))
        {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches(['#', '>', '-', '*', '•'])
            .trim();
        if cleaned.is_empty() {
            continue;
        }
        let preview = make_prompt_preview(cleaned, 76);
        if !preview.is_empty() {
            return Some(preview);
        }
    }
    None
}

/// Extract a compact bounded tail of assistant text for the Telegram Peek card.
pub fn extract_output_tail(text: &str, max_lines: usize, max_chars: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(max_lines.max(1));
    let joined = lines[start..].join("\n");
    let total_chars = joined.chars().count();
    if total_chars <= max_chars {
        Some(joined)
    } else {
        let skip = total_chars.saturating_sub(max_chars.saturating_sub(1));
        let tail: String = joined.chars().skip(skip).collect();
        Some(format!("…{}", tail.trim_start()))
    }
}

/// Compact mobile-friendly elapsed time (`42s`, `4m`, `1h12m`).
pub fn format_elapsed_compact(secs: i64) -> String {
    let s = secs.max(0);
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m", s / 60)
    } else {
        let h = s / 3600;
        let m = (s % 3600) / 60;
        if m == 0 {
            format!("{h}h")
        } else {
            format!("{h}h{m}m")
        }
    }
}

/// Compact relative age label for a progress event (`now`, `14s`, `3m`, `1h2m`).
fn format_event_age(age_secs: i64) -> String {
    let s = age_secs.max(0);
    if s < 2 {
        "now".to_string()
    } else {
        format_elapsed_compact(s)
    }
}

/// Short display ID for inline button labels (e.g. `job-a1b2c3d4` -> `a1b2c3`).
pub fn short_job_id(job_id: &str) -> String {
    let core = job_id.strip_prefix("job-").unwrap_or(job_id);
    core.chars().take(6).collect()
}

/// Decoded interactive `/jobs` Telegram inline button callback action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobCallbackAction {
    Refresh,
    Back,
    Peek(String),
    Cancel(String),
}

pub fn encode_job_refresh_cb() -> String {
    "job:refresh".to_string()
}

pub fn encode_job_back_cb() -> String {
    "job:back".to_string()
}

pub fn encode_job_peek_cb(job_id: &str) -> Option<String> {
    if job_id.is_empty() || job_id.contains(':') {
        return None;
    }
    let data = format!("job:peek:{job_id}");
    (data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES).then_some(data)
}

pub fn encode_job_cancel_cb(job_id: &str) -> Option<String> {
    if job_id.is_empty() || job_id.contains(':') {
        return None;
    }
    let data = format!("job:cancel:{job_id}");
    (data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES).then_some(data)
}

pub fn decode_job_callback_data(data: &str) -> Option<JobCallbackAction> {
    if data.len() > TELEGRAM_MAX_CALLBACK_DATA_BYTES {
        return None;
    }
    if data == "job:refresh" {
        return Some(JobCallbackAction::Refresh);
    }
    if data == "job:back" {
        return Some(JobCallbackAction::Back);
    }
    if let Some(id) = data.strip_prefix("job:peek:") {
        if !id.is_empty() && !id.contains(':') {
            return Some(JobCallbackAction::Peek(id.to_string()));
        }
        return None;
    }
    if let Some(id) = data.strip_prefix("job:cancel:") {
        if !id.is_empty() && !id.contains(':') {
            return Some(JobCallbackAction::Cancel(id.to_string()));
        }
        return None;
    }
    None
}

fn job_status_icon(status: &str) -> &'static str {
    match status {
        "running" | "steering" | "finishing" => "🔄",
        "queued" => "⏳",
        "completed" => "✅",
        "cancelled" => "🚫",
        "timed_out" => "⏱",
        "interrupted" => "⚠️",
        _ => "❌",
    }
}

fn default_activity_for_status(status: &str) -> &str {
    match status {
        "queued" => "queued",
        "running" => "thinking",
        "steering" => "steering",
        "finishing" => "finishing",
        other => other,
    }
}

/// Render the interactive mobile-friendly Telegram `/jobs` live card (HTML + inline keyboard).
pub fn render_jobs_card_telegram(
    jobs: &[BackgroundJobRow],
    progress_map: &HashMap<String, JobLiveProgress>,
    now: i64,
    known_secrets: &[String],
) -> (String, Vec<Vec<InlineButton>>) {
    let refresh_row = vec![InlineButton {
        text: "🔄 Refresh".to_string(),
        callback_data: encode_job_refresh_cb(),
    }];

    if jobs.is_empty() {
        return (
            "No background jobs yet. Start one with <code>/bg &lt;task&gt;</code>.".to_string(),
            vec![refresh_row],
        );
    }

    let mut active = Vec::new();
    let mut recent = Vec::new();
    for j in jobs {
        if is_non_terminal_job_status(&j.status) {
            active.push(j);
        } else if recent.len() < 5 {
            recent.push(j);
        }
    }

    let mut lines = Vec::new();
    let mut rows: Vec<Vec<InlineButton>> = Vec::new();

    if !active.is_empty() {
        lines.push(format!("<b>Active jobs ({})</b>", active.len()));
        for j in &active {
            let icon = job_status_icon(&j.status);
            let elapsed = format_elapsed_compact((now - j.started_at.unwrap_or(j.created_at)).max(0));
            let raw_activity = progress_map
                .get(&j.job_id)
                .and_then(|p| p.current_activity.as_deref())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| default_activity_for_status(&j.status));
            let activity = make_prompt_preview(&scrub_secrets(raw_activity, known_secrets), 52);
            let peer_suffix = match (&j.remote_peer, &j.remote_job_id) {
                (Some(p), Some(rj)) => format!(" · peer:{}/{}", escape_html(p), escape_html(rj)),
                _ => String::new(),
            };
            let cohort_suffix = j
                .cohort_id
                .as_deref()
                .map(|c| format!(" · cohort:{}", escape_html(c)))
                .unwrap_or_default();
            lines.push(format!(
                "{icon} <code>{}</code> · {elapsed}{peer_suffix}{cohort_suffix} · {}",
                escape_html(&j.job_id),
                escape_html(&activity)
            ));

            if rows.len() < 8 {
                let short = short_job_id(&j.job_id);
                let mut row = Vec::with_capacity(2);
                if let Some(cb) = encode_job_peek_cb(&j.job_id) {
                    row.push(InlineButton {
                        text: format!("🔍 Peek {short}"),
                        callback_data: cb,
                    });
                }
                if let Some(cb) = encode_job_cancel_cb(&j.job_id) {
                    row.push(InlineButton {
                        text: format!("✖ Cancel {short}"),
                        callback_data: cb,
                    });
                }
                if !row.is_empty() {
                    rows.push(row);
                }
            }
        }
    }

    if !recent.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push("<b>Recent jobs</b>".to_string());
        for j in &recent {
            let icon = job_status_icon(&j.status);
            let elapsed_secs = match (j.started_at, j.finished_at) {
                (Some(s), Some(f)) => (f - s).max(0),
                _ => (j.finished_at.unwrap_or(now) - j.created_at).max(0),
            };
            let elapsed = format_elapsed_compact(elapsed_secs);
            let preview = make_prompt_preview(&scrub_secrets(&j.prompt_preview, known_secrets), 48);
            let peer_suffix = match (&j.remote_peer, &j.remote_job_id) {
                (Some(p), Some(rj)) => format!(" · peer:{}/{}", escape_html(p), escape_html(rj)),
                _ => String::new(),
            };
            lines.push(format!(
                "{icon} <code>{}</code> · {elapsed}{peer_suffix} · {}",
                escape_html(&j.job_id),
                escape_html(&preview)
            ));
        }
    }

    rows.push(refresh_row);
    let mut html = lines.join("\n");
    if html.chars().count() > TELEGRAM_MAX_MESSAGE_CHARS {
        html = html
            .chars()
            .take(TELEGRAM_MAX_MESSAGE_CHARS.saturating_sub(1))
            .collect::<String>()
            + "…";
    }
    (html, rows)
}

/// Render the interactive Telegram Peek detail card for a single background job.
pub fn render_job_peek_telegram(
    job: &BackgroundJobRow,
    progress: Option<&JobLiveProgress>,
    now: i64,
    known_secrets: &[String],
) -> (String, Vec<Vec<InlineButton>>) {
    let icon = job_status_icon(&job.status);
    let is_active = is_non_terminal_job_status(&job.status);
    let elapsed_secs = if is_active {
        (now - job.started_at.unwrap_or(job.created_at)).max(0)
    } else {
        match (job.started_at, job.finished_at) {
            (Some(s), Some(f)) => (f - s).max(0),
            _ => (job.finished_at.unwrap_or(now) - job.created_at).max(0),
        }
    };
    let elapsed = format_elapsed_compact(elapsed_secs);

    let activity_raw = if is_active {
        progress
            .and_then(|p| p.current_activity.as_deref())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| default_activity_for_status(&job.status))
    } else {
        &job.status
    };
    let activity = make_prompt_preview(&scrub_secrets(activity_raw, known_secrets), 80);
    let prompt_preview = make_prompt_preview(&scrub_secrets(&job.prompt_preview, known_secrets), 140);

    let mut lines = vec![
        format!(
            "{icon} <b>Job</b> <code>{}</code> · {} · {elapsed}",
            escape_html(&job.job_id),
            escape_html(&job.status),
        ),
        format!("<b>Backend:</b> <code>{}</code>", escape_html(&job.backend_id)),
        format!("<b>Activity:</b> {}", escape_html(&activity)),
        format!("<b>Task:</b> {}", escape_html(&prompt_preview)),
    ];

    let events: Vec<&JobProgressEvent> = progress
        .map(|p| {
            let start = p.recent_events.len().saturating_sub(8);
            p.recent_events[start..].iter().collect()
        })
        .unwrap_or_default();

    if !events.is_empty() {
        lines.push(String::new());
        lines.push("<b>Recent progress</b>".to_string());
        for ev in events {
            let age = format_event_age(now - ev.ts);
            let ev_icon = match ev.kind.as_str() {
                "tool" => "🔧",
                "status" => "💬",
                _ => "•",
            };
            let summary = make_prompt_preview(&scrub_secrets(&ev.summary, known_secrets), 72);
            lines.push(format!(
                "{ev_icon} <code>{age}</code> {}",
                escape_html(&summary)
            ));
        }
    }

    let tail_raw = progress
        .and_then(|p| p.output_tail.as_deref())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if !is_active {
                job.result_preview.as_deref().filter(|s| !s.trim().is_empty())
            } else {
                None
            }
        });
    if let Some(raw_tail) = tail_raw {
        let scrubbed_tail = scrub_secrets(raw_tail, known_secrets);
        if let Some(compact_tail) = extract_output_tail(&scrubbed_tail, 6, 480) {
            lines.push(String::new());
            lines.push("<b>Output tail</b>".to_string());
            lines.push(format!("<pre>{}</pre>", escape_html(&compact_tail)));
        }
    }

    let mut nav_row = vec![InlineButton {
        text: "⬅ Back".to_string(),
        callback_data: encode_job_back_cb(),
    }];
    if let Some(cb) = encode_job_peek_cb(&job.job_id) {
        nav_row.push(InlineButton {
            text: "🔄 Refresh".to_string(),
            callback_data: cb,
        });
    }
    if is_active {
        if let Some(cb) = encode_job_cancel_cb(&job.job_id) {
            nav_row.push(InlineButton {
                text: "✖ Cancel".to_string(),
                callback_data: cb,
            });
        }
    }

    let mut html = lines.join("\n");
    if html.chars().count() > TELEGRAM_MAX_MESSAGE_CHARS {
        // Keep well inside Telegram's 4096-char cap without splitting an open HTML tag.
        let safe_lines: Vec<&str> = lines
            .iter()
            .map(String::as_str)
            .filter(|l| !l.starts_with("<pre>"))
            .collect();
        html = safe_lines.join("\n");
        if html.chars().count() > TELEGRAM_MAX_MESSAGE_CHARS {
            html = html
                .chars()
                .take(TELEGRAM_MAX_MESSAGE_CHARS.saturating_sub(1))
                .collect::<String>()
                + "…";
        }
    }

    (html, vec![nav_row])
}

struct JobResultFileMeta<'a> {
    job_id: &'a str,
    profile_name: &'a str,
    backend_id: &'a str,
    model: Option<&'a str>,
    status: &'a str,
    prompt_preview: &'a str,
}

async fn write_job_result_file(
    workspace: &Path,
    meta: JobResultFileMeta<'_>,
    body: &str,
) -> Result<PathBuf> {
    let dir = workspace.join(".tau-jobs");
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create {}", dir.display()))?;
    let path = dir.join(format!("{}.md", meta.job_id));
    let model_line = meta
        .model
        .map(|m| format!("- Model: `{m}`\n"))
        .unwrap_or_default();
    let content = format!(
        "# Background Job {}\n\n\
         - Profile: `{}`\n\
         - Backend: `{}`\n\
         {model_line}\
         - Status: `{}`\n\
         - Prompt: {}\n\n\
         ---\n\n\
         {body}\n",
        meta.job_id, meta.profile_name, meta.backend_id, meta.status, meta.prompt_preview
    );
    tokio::fs::write(&path, content)
        .await
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_bridge_lines_are_strictly_factual() {
        let jobs = vec![BackgroundJobRow {
            job_id: "job-abc12345".into(),
            profile_name: "default".into(),
            chat_id: 10001,
            thread_id: None,
            backend_id: "agy_default".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Run cargo test".into(),
            status: "completed".into(),
            result_path: Some("/tmp/ws/.tau-jobs/job-abc12345.md".into()),
            result_preview: Some("72 passed".into()),
            delivered_to_chat: true,
            injected_to_context: true,
            created_at: 100,
            started_at: Some(101),
            finished_at: Some(110),
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        }];
        let rendered = format_context_bridge_lines(&jobs);
        assert_eq!(
            rendered,
            "[Background job job-abc12345 (completed): \"Run cargo test\" -> full output saved at /tmp/ws/.tau-jobs/job-abc12345.md]\n"
        );
    }

    #[test]
    fn format_jobs_telegram_separates_active_and_caps_recent_at_five() {
        let mut jobs = vec![BackgroundJobRow {
            job_id: "job-run1".into(),
            profile_name: "default".into(),
            chat_id: 10001,
            thread_id: None,
            backend_id: "mock".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Active task".into(),
            status: "running".into(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: 1000,
            started_at: Some(1005),
            finished_at: None,
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        }];
        for i in 0..7 {
            jobs.push(BackgroundJobRow {
                job_id: format!("job-done{i}"),
                profile_name: "default".into(),
                chat_id: 10001,
                thread_id: None,
                backend_id: "mock".into(),
                workspace: "/tmp/ws".into(),
                prompt_preview: format!("Done task {i}"),
                status: "completed".into(),
                result_path: None,
                result_preview: None,
                delivered_to_chat: true,
                injected_to_context: false,
                created_at: 900 - i,
                started_at: Some(901 - i),
                finished_at: Some(910 - i),
                notify: true,
                parent_job_id: None,
                attempt: 1,
                ..Default::default()
            });
        }
        let formatted = format_jobs_telegram(&jobs, 1020);
        assert!(formatted.contains("Active background jobs:"));
        assert!(formatted.contains("job-run1"));
        assert!(formatted.contains("job-done4"));
        assert!(!formatted.contains("job-done5"));
    }

    #[test]
    fn format_job_completion_telegram_stays_concise_with_report_path() {
        let body = "## Summary\n\n\
            - Verified all modules cleanly\n\
            - Checked **formatting** and `code_spans`\n\n\
            ```rust\n\
            fn answer() -> u32 { 42 }\n\
            ```\n\n"
            .to_string()
            + &"Detailed finding paragraph with concrete numbers and status.\n".repeat(40)
            + "\nFINAL_REPORT_SENTINEL";
        assert!(body.chars().count() > 2_000);

        let rendered = format_job_completion_telegram(
            "job-12345678",
            "completed",
            14,
            "Audit repository health",
            &body,
            Some("/tmp/workspace/.tau-jobs/job-12345678.md"),
        );

        assert!(rendered.starts_with("✅ **Background job `job-12345678` completed** (14s)\n**Task:** Audit repository health\n"));
        assert!(rendered.contains("Summary"));
        assert!(rendered.contains("Verified all modules cleanly"));
        assert!(rendered.contains("**Report:** `.tau-jobs/job-12345678.md`"));
        assert!(!rendered.contains("FINAL_REPORT_SENTINEL"));
        assert!(!rendered.contains("```rust"));
        assert!(
            rendered.chars().count() <= 400,
            "concise Telegram fallback must stay <= 400 chars; got {} chars:\n{rendered}",
            rendered.chars().count()
        );
    }

    #[test]
    fn format_job_completion_telegram_caps_massive_output_strictly_under_400_chars() {
        let paragraph = "Finding item with details and metrics for mobile readers.\n\n";
        let body = paragraph.repeat(400); // ~23,600 chars
        assert!(body.chars().count() > 20_000);

        let rendered = format_job_completion_telegram(
            "job-massive1",
            "completed",
            42,
            &"Very long prompt description that repeats many times ".repeat(5),
            &body,
            Some("/var/folders/example/workspace/.tau-jobs/job-massive1.md"),
        );

        assert!(rendered.contains("**Report:** `.tau-jobs/job-massive1.md`"));
        assert!(
            rendered.chars().count() <= 400,
            "massive report fallback must stay <= 400 chars; got {} chars:\n{rendered}",
            rendered.chars().count()
        );
        let chunks = crate::markdown::split_markdown_for_telegram_html(
            &rendered,
            crate::telegram::TELEGRAM_MAX_MESSAGE_CHARS,
        );
        assert_eq!(
            chunks.len(),
            1,
            "concise Telegram job notification must fit in a single message"
        );
    }

    #[test]
    fn format_job_completion_telegram_skips_code_fences_and_handles_code_only_body() {
        let mut body = String::from("## Logs\n\n```rust\n");
        for i in 0..500 {
            body.push_str(&format!("let line_{i} = \"some log output line value\";\n"));
        }
        body.push_str("```\nAll checks passed cleanly.\n");

        let rendered = format_job_completion_telegram(
            "job-fence001",
            "completed",
            11,
            "Dump Rust logs",
            &body,
            Some("/tmp/ws/.tau-jobs/job-fence001.md"),
        );

        assert!(rendered.contains("Logs"));
        assert!(rendered.contains("All checks passed cleanly."));
        assert!(!rendered.contains("let line_0"));
        assert!(rendered.chars().count() <= 400);

        let code_only = "```sh\necho hello world\n```";
        let rendered_code_only = format_job_completion_telegram(
            "job-fence002",
            "completed",
            2,
            "Run shell",
            code_only,
            None,
        );
        assert!(rendered_code_only.contains("echo hello world"));
        assert!(!rendered_code_only.contains("```"));
    }

    #[test]
    fn format_job_completion_telegram_handles_empty_body_and_status_icons() {
        let empty = format_job_completion_telegram("job-e1", "completed", 1, "Task", "   \n  ", None);
        assert!(empty.ends_with("(no output)"));

        let cancelled = format_job_completion_telegram("job-c1", "cancelled", 2, "Task", "Stopped", None);
        assert!(cancelled.starts_with("🚫 "));

        let timed_out = format_job_completion_telegram("job-t1", "timed_out", 30, "Task", "Late", None);
        assert!(timed_out.starts_with("⏱ "));

        let failed = format_job_completion_telegram("job-f1", "failed", 3, "Task", "Boom", None);
        assert!(failed.starts_with("❌ "));
    }

    #[test]
    fn parse_job_result_file_extracts_terminal_status_and_body() {
        let dir = tempfile::tempdir().unwrap();
        let ok_path = dir.path().join("job-ok1.md");
        std::fs::write(
            &ok_path,
            "# Background Job job-ok1\n\n- Profile: `main`\n- Backend: `mock`\n- Status: `completed`\n- Prompt: Test\n\n---\n\nFinal report body.\n",
        )
        .unwrap();
        let parsed = parse_job_result_file(&ok_path).expect("should parse terminal result file");
        assert_eq!(parsed.status, "completed");
        assert_eq!(parsed.body, "Final report body.");

        // Non-terminal status must NOT be treated as finished
        let non_term = dir.path().join("job-run1.md");
        std::fs::write(
            &non_term,
            "# Background Job job-run1\n\n- Status: `running`\n\n---\n\nPartial.\n",
        )
        .unwrap();
        assert!(parse_job_result_file(&non_term).is_none());

        // Missing file -> None
        assert!(parse_job_result_file(&dir.path().join("missing.md")).is_none());
    }

    #[test]
    fn format_job_completion_injection_includes_report_path_and_caps_excerpt() {
        let short = format_job_completion_injection(
            "job-abc1",
            "completed",
            12,
            "Run tests",
            Some("/tmp/ws/.tau-jobs/job-abc1.md"),
            "All 100 tests passed.",
        );
        assert_eq!(
            short,
            "[Background job job-abc1 completed in 12s] Run tests\nReport: /tmp/ws/.tau-jobs/job-abc1.md\nAll 100 tests passed."
        );

        let huge_body = "Line of report output.\n".repeat(400);
        let capped = format_job_completion_injection(
            "job-big1",
            "completed",
            45,
            "Huge audit",
            Some("/tmp/ws/.tau-jobs/job-big1.md"),
            &huge_body,
        );
        assert!(capped.starts_with("[Background job job-big1 completed in 45s] Huge audit\nReport: /tmp/ws/.tau-jobs/job-big1.md\n"));
        assert!(capped.contains("more chars in report file"));
        assert!(capped.chars().count() <= MAX_INJECTED_REPORT_EXCERPT_CHARS + 250);
    }

    #[test]
    fn browser_job_reporting_captcha_does_not_retrigger_browser_escalation() {
        let browser_prompt = crate::browser::build_browser_prompt("check portal", None, None, &[]);
        assert!(is_browser_job_prompt(&browser_prompt));
        assert!(!is_browser_job_prompt("normal delegate task"));

        let inj = format_job_completion_injection_with_meta_for_job(
            "main",
            "job-brw1",
            "completed",
            15,
            "SCOPE: only the user's own accounts...",
            Some("/tmp/ws/.tau-jobs/job-brw1.md"),
            "Encountered Cloudflare Turnstile captcha — stopped as required.",
            1,
            2,
            is_browser_job_prompt(&browser_prompt),
            Some("local_qwen_browser"),
        );
        assert!(!inj.contains("[Action: CAPTCHA/browser-gate"));
        assert!(!inj.contains("Do NOT re-delegate to `tau browser`"));
        assert!(!inj.contains("--retry-of job-brw1"));

        // A failed non-browser job reporting a CAPTCHA still injects the escalation cue and
        // names the configured browser backend (never a hardcoded model).
        let non_browser_inj = format_job_completion_injection_with_meta_for_job(
            "main",
            "job-reg1",
            "failed",
            10,
            "Fetch docs",
            Some("/tmp/ws/.tau-jobs/job-reg1.md"),
            "Blocked by Cloudflare Turnstile captcha.",
            1,
            2,
            is_browser_job_prompt("Fetch docs"),
            Some("local_qwen_browser"),
        );
        assert!(non_browser_inj.contains("immediately re-delegate via `tau browser"));
        assert!(non_browser_inj.contains("browser backend `local_qwen_browser`"));
        assert!(non_browser_inj.contains("never refuse on a web obstacle"));
        assert!(non_browser_inj.contains("do NOT add obstacle-handling instructions or micromanage"));
        assert!(non_browser_inj.contains("opens a visible browser tab"));
        assert!(non_browser_inj.contains("escalates and hands off to a human on its own when appropriate"));
        assert!(!non_browser_inj.contains("Sonnet"));
    }

    #[test]
    fn worker_prompt_forbids_browser_refusal_and_micromanagement_without_false_tags() {
        let cfg = ProfilePersistenceConfig::default();
        let prompt = build_worker_prompt_with_browser(
            "Check reservation availability",
            &cfg,
            None,
            None,
            Some(WorkerBrowserHint {
                profile_name: "main",
                browser_backend: Some("local_qwen_browser"),
            }),
        );
        assert!(prompt.contains("NEVER refuse or stop early"));
        assert!(prompt.contains("opens a visible browser tab"));
        assert!(prompt.contains("goes as far as possible"));
        assert!(prompt.contains("escalates and hands off to a human on its own when appropriate"));
        assert!(prompt.contains("Delegate simply and do NOT micromanage"));
        assert!(prompt.contains("NEVER add obstacle-handling instructions"));
        assert!(prompt.contains("NEEDS_HUMAN stop tag"));
        assert!(!prompt.contains("anti-bot challenge"));
        assert!(!prompt.contains("login/2FA wall"));
        // Echoing the full worker prompt (including `[Browser gates: ...]`) must never trigger
        // stop-tag parsing or failed-job CAPTCHA keyword heuristics.
        let echoed = format!("ECHO:{prompt}");
        assert_eq!(parse_worker_stop_tag(&echoed), None);
        assert_eq!(detect_browser_escalation_for_status("failed", &echoed), None);

        // `tau browser` jobs keep their own BROWSER_PREAMBLE without worker/browser-gate overlays.
        let browser_prompt = crate::browser::build_browser_prompt("check portal", None, None, &[]);
        let framed_browser = build_worker_prompt_with_browser(
            &browser_prompt,
            &cfg,
            None,
            None,
            Some(WorkerBrowserHint {
                profile_name: "main",
                browser_backend: Some("local_qwen_browser"),
            }),
        );
        assert_eq!(framed_browser, browser_prompt);
        assert!(!framed_browser.contains(WORKER_PREAMBLE_MARKER));
        assert!(!framed_browser.contains(WORKER_BROWSER_GATES_MARKER));
    }

    /// Regression (job-4512c168): a *completed* job whose report merely discusses CAPTCHA and
    /// browser-gate handling as a topic must not raise the CAPTCHA/browser-gate action.
    #[test]
    fn completed_report_mentioning_captcha_does_not_raise_browser_gate_action() {
        let body = include_str!("../tests/fixtures/job-4512c168-report.md");
        assert!(body.to_ascii_lowercase().contains("captcha"));
        assert_eq!(detect_browser_escalation_for_status("completed", body), None);
        let inj = format_job_completion_injection_with_meta_for_job(
            "main",
            "job-4512c168",
            "completed",
            3600,
            "Fix 3 tau bugs found in orchestrator session today",
            Some("/tmp/ws/.tau-jobs/job-4512c168.md"),
            body,
            1,
            2,
            false,
            Some("local_qwen_browser"),
        );
        assert!(!inj.contains("[Action: CAPTCHA/browser-gate"), "{inj}");
        assert!(!inj.contains("re-delegate via `tau browser"));
        assert!(!inj.contains("Sonnet backend"));

        // The same text on a failed job may still use the keyword heuristic.
        assert!(detect_browser_escalation_for_status("failed", body).is_some());
    }

    #[test]
    fn stop_tags_in_code_are_ignored_unless_they_end_the_reply() {
        // Mid-prose backticked tag: documentation, not a stop signal.
        assert_eq!(
            parse_worker_stop_tag(
                "Workers emit `[ESCALATE_BROWSER: reason]` on a gate.\nAll tests pass.\nDone."
            ),
            None
        );
        // A worker ending its reply with a backticked tag (copying the nudge format) still stops.
        assert_eq!(
            parse_worker_stop_tag(
                "Checkout needs a card.\n\n`[NEEDS_HUMAN: spend | $49 checkout]`\n"
            ),
            Some(WorkerStopTag::NeedsHuman {
                kind: "spend".into(),
                reason: "$49 checkout".into(),
            })
        );
        // Closed fenced blocks are masked.
        assert_eq!(
            parse_worker_stop_tag("```text\n[EXHAUSTED: example]\n```\nShipped.\nAll green.\nOk."),
            None
        );
        // A one-line ```code``` is not a fence and must not swallow a real trailing tag.
        assert_eq!(
            parse_worker_stop_tag("Ran ```bash ls``` first.\n[EXHAUSTED: tried API + CLI]"),
            Some(WorkerStopTag::Exhausted("tried API + CLI".into()))
        );
        // An unclosed stray fence must not swallow a real trailing tag either.
        assert_eq!(
            parse_worker_stop_tag("Log:\n```\nerror 403\n[EXHAUSTED: every route blocked]"),
            Some(WorkerStopTag::Exhausted("every route blocked".into()))
        );
        // Multibyte text around masked spans keeps offsets aligned.
        assert_eq!(
            parse_worker_stop_tag("Résumé — `naïve […]` ok\n[ESCALATE_BROWSER: hCaptcha — vendor]"),
            Some(WorkerStopTag::EscalateBrowser("hCaptcha — vendor".into()))
        );
    }

    #[test]
    fn browser_escalation_fires_on_structured_signals_only_for_completed_jobs() {
        // Explicit tag fires regardless of exit status.
        assert_eq!(
            detect_browser_escalation_for_status(
                "completed",
                "Login wall.\n[ESCALATE_BROWSER: hCaptcha on vendor portal]"
            )
            .as_deref(),
            Some("hCaptcha on vendor portal")
        );
        // Keyword text on a completed job: no fire.
        assert_eq!(
            detect_browser_escalation_for_status("completed", "Blocked by a reCAPTCHA; stopped."),
            None
        );
        // Keyword text on failed / timed-out / interrupted / stalled jobs: fires.
        for st in ["failed", "timed_out", "interrupted", "stalled"] {
            assert!(
                detect_browser_escalation_for_status(st, "Blocked by a reCAPTCHA; stopped.")
                    .is_some(),
                "{st}"
            );
        }
        // Explicit EXHAUSTED give-up with gate keywords: fires even on exit 0.
        assert!(detect_browser_escalation_for_status(
            "completed",
            "Blocked by Cloudflare Turnstile.\n[EXHAUSTED: captcha on every route]"
        )
        .is_some());
        // Unconfigured browser backend falls back to neutral wording.
        let inj = format_job_completion_injection_with_meta_for_job(
            "", "job-x", "failed", 1, "p", None, "Blocked by hCaptcha.", 1, 2, false, None,
        );
        assert!(inj.contains("(configured browser backend)"));
    }

    #[test]
    fn progress_ring_buffer_caps_at_twelve_and_coalesces_status_lines() {
        let mut st = ActiveJobState {
            status: "running".into(),
            queued_prompt: None,
            prompt_preview: "Build release".into(),
            pending_steer: None,
            cancel_reason: CancelReason::None,
            created_at: 1000,
            started_at: Some(1001),
            current_activity: Some("thinking".into()),
            recent_events: VecDeque::new(),
            output_tail: None,
            workspace: PathBuf::from("/tmp/ws"),
            last_tail_flush: None,
            last_tool: None,
        };

        // Push 16 distinct tool events -> strictly bounded at MAX_JOB_PROGRESS_EVENTS (12).
        for i in 0..16 {
            st.push_event(1000 + i, "tool", format!("running step {i}"), false);
        }
        assert_eq!(st.recent_events.len(), MAX_JOB_PROGRESS_EVENTS);
        assert_eq!(st.recent_events.front().unwrap().summary, "running step 4");
        assert_eq!(st.recent_events.back().unwrap().summary, "running step 15");

        // Consecutive identical tool event updates ts without adding duplicate slot.
        st.push_event(1050, "tool", "running step 15".into(), false);
        assert_eq!(st.recent_events.len(), MAX_JOB_PROGRESS_EVENTS);
        assert_eq!(st.recent_events.back().unwrap().ts, 1050);

        // Streaming partial status line updates coalesce in place instead of flooding ring buffer.
        st.push_event(1060, "status", "Checking".into(), true);
        st.push_event(1061, "status", "Checking cargo".into(), true);
        st.push_event(1062, "status", "Checking cargo clippy".into(), true);
        assert_eq!(st.recent_events.len(), MAX_JOB_PROGRESS_EVENTS);
        let status_count = st
            .recent_events
            .iter()
            .filter(|e| e.kind == "status")
            .count();
        assert_eq!(status_count, 1);
        assert_eq!(
            st.recent_events.back().unwrap().summary,
            "Checking cargo clippy"
        );
    }

    #[test]
    fn format_elapsed_compact_and_extract_status_line_work() {
        assert_eq!(format_elapsed_compact(-5), "0s");
        assert_eq!(format_elapsed_compact(0), "0s");
        assert_eq!(format_elapsed_compact(45), "45s");
        assert_eq!(format_elapsed_compact(60), "1m");
        assert_eq!(format_elapsed_compact(250), "4m");
        assert_eq!(format_elapsed_compact(3600), "1h");
        assert_eq!(format_elapsed_compact(3725), "1h2m");

        assert_eq!(
            extract_latest_status_line("## Summary\n\n- Running unit tests\n```\n"),
            Some("Running unit tests".to_string())
        );
        assert_eq!(extract_latest_status_line("   \n```\n---\n"), None);
    }

    #[test]
    fn render_jobs_card_telegram_layout_and_callback_bounds() {
        let mut jobs = vec![
            BackgroundJobRow {
                job_id: "job-a1b2c3d4".into(),
                profile_name: "default".into(),
                chat_id: 10001,
                thread_id: None,
                backend_id: "agy_neon".into(),
                workspace: "/tmp/ws".into(),
                prompt_preview: "Run full test suite".into(),
                status: "running".into(),
                result_path: None,
                result_preview: None,
                delivered_to_chat: false,
                injected_to_context: false,
                created_at: 1000,
                started_at: Some(1000),
                finished_at: None,
                notify: true,
                parent_job_id: None,
                attempt: 1,
                ..Default::default()
            },
            BackgroundJobRow {
                job_id: "job-q9w8e7r6".into(),
                profile_name: "default".into(),
                chat_id: 10001,
                thread_id: None,
                backend_id: "agy_neon".into(),
                workspace: "/tmp/ws".into(),
                prompt_preview: "Queued follow-up".into(),
                status: "queued".into(),
                result_path: None,
                result_preview: None,
                delivered_to_chat: false,
                injected_to_context: false,
                created_at: 1225,
                started_at: None,
                finished_at: None,
                notify: true,
                parent_job_id: None,
                attempt: 1,
                ..Default::default()
            },
        ];
        for i in 0..7 {
            jobs.push(BackgroundJobRow {
                job_id: format!("job-done000{i}"),
                profile_name: "default".into(),
                chat_id: 10001,
                thread_id: None,
                backend_id: "agy_neon".into(),
                workspace: "/tmp/ws".into(),
                prompt_preview: format!("Completed task {i}"),
                status: "completed".into(),
                result_path: None,
                result_preview: None,
                delivered_to_chat: true,
                injected_to_context: false,
                created_at: 900 - i,
                started_at: Some(901 - i),
                finished_at: Some(915 - i),
                notify: true,
                parent_job_id: None,
                attempt: 1,
                ..Default::default()
            });
        }

        let mut progress = HashMap::new();
        progress.insert(
            "job-a1b2c3d4".to_string(),
            JobLiveProgress {
                current_activity: Some("running cargo test".to_string()),
                recent_events: vec![],
                output_tail: None,
            },
        );

        let (html, rows) = render_jobs_card_telegram(&jobs, &progress, 1245, &[]);
        assert!(html.contains("Active jobs (2)"));
        assert!(html.contains("🔄 <code>job-a1b2c3d4</code> · 4m · running cargo test"));
        assert!(html.contains("⏳ <code>job-q9w8e7r6</code> · 20s · queued"));
        assert!(html.contains("Recent jobs"));
        assert!(html.contains("job-done0004"));
        assert!(!html.contains("job-done0005"));

        // 2 active rows + 1 Refresh footer row
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0][0].text, "🔍 Peek a1b2c3");
        assert_eq!(rows[0][0].callback_data, "job:peek:job-a1b2c3d4");
        assert_eq!(rows[0][1].text, "✖ Cancel a1b2c3");
        assert_eq!(rows[0][1].callback_data, "job:cancel:job-a1b2c3d4");
        assert_eq!(rows[2][0].text, "🔄 Refresh");
        assert_eq!(rows[2][0].callback_data, "job:refresh");

        // Every callback_data must respect Telegram's 64-byte bound
        for row in &rows {
            for btn in row {
                assert!(
                    btn.callback_data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES,
                    "callback_data '{}' exceeded 64 bytes",
                    btn.callback_data
                );
                assert!(decode_job_callback_data(&btn.callback_data).is_some());
            }
        }

        // Oversized or colon-containing job IDs are rejected by encoders & decoder
        let long_id = "job-".to_string() + &"a".repeat(60);
        assert!(encode_job_peek_cb(&long_id).is_none());
        assert!(encode_job_cancel_cb(&long_id).is_none());
        assert!(encode_job_peek_cb("job:bad").is_none());
        assert!(decode_job_callback_data(&format!("job:peek:{long_id}")).is_none());
        assert_eq!(
            decode_job_callback_data("job:back"),
            Some(JobCallbackAction::Back)
        );
        assert_eq!(
            decode_job_callback_data("job:refresh"),
            Some(JobCallbackAction::Refresh)
        );
        assert_eq!(
            decode_job_callback_data("job:peek:job-a1b2c3d4"),
            Some(JobCallbackAction::Peek("job-a1b2c3d4".into()))
        );
        assert_eq!(
            decode_job_callback_data("job:cancel:job-a1b2c3d4"),
            Some(JobCallbackAction::Cancel("job-a1b2c3d4".into()))
        );
    }

    #[test]
    fn render_job_peek_telegram_scrubs_secrets_and_shows_events_and_tail() {
        let job = BackgroundJobRow {
            job_id: "job-peek1234".into(),
            profile_name: "default".into(),
            chat_id: 10001,
            thread_id: None,
            backend_id: "agy_claude_sonnet".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Deploy with token=my-top-secret-9999".into(),
            status: "running".into(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: 1000,
            started_at: Some(1000),
            finished_at: None,
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        };
        let events: Vec<JobProgressEvent> = (0..10)
            .map(|i| JobProgressEvent {
                ts: 1010 + i * 5,
                kind: if i % 2 == 0 { "tool" } else { "status" }.to_string(),
                summary: if i == 9 {
                    "running curl -H Bearer super-bearer-secret-42".to_string()
                } else {
                    format!("step {i}")
                },
            })
            .collect();
        let progress = JobLiveProgress {
            current_activity: Some("editing src/jobs.rs".into()),
            recent_events: events,
            output_tail: Some("Line 1 <script>\nUsing KNOWN_SECRET_VALUE_XYZ".into()),
        };
        let known = vec!["KNOWN_SECRET_VALUE_XYZ".to_string()];

        let (html, rows) = render_job_peek_telegram(&job, Some(&progress), 1120, &known);
        assert!(html.contains("<code>job-peek1234</code>"));
        assert!(html.contains("<code>agy_claude_sonnet</code>"));
        assert!(html.contains("2m"));
        assert!(html.contains("editing src/jobs.rs"));
        assert!(html.contains("Recent progress"));
        assert!(html.contains("Output tail"));
        // Last 8 events only (step 0 and step 1 omitted, step 2..=9 shown)
        assert!(!html.contains("step 0"));
        assert!(!html.contains("step 1"));
        assert!(html.contains("step 2"));
        // Secrets scrubbed & HTML escaped
        assert!(!html.contains("my-top-secret-9999"));
        assert!(!html.contains("super-bearer-secret-42"));
        assert!(!html.contains("KNOWN_SECRET_VALUE_XYZ"));
        assert!(html.contains("[REDACTED]"));
        assert!(html.contains("&lt;script&gt;"));

        // Active job peek has [⬅ Back] [🔄 Refresh] [✖ Cancel]
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].len(), 3);
        assert_eq!(rows[0][0].callback_data, "job:back");
        assert_eq!(rows[0][1].callback_data, "job:peek:job-peek1234");
        assert_eq!(rows[0][2].callback_data, "job:cancel:job-peek1234");
        for btn in &rows[0] {
            assert!(btn.callback_data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
        }

        // Completed job peek omits [✖ Cancel]
        let mut done_job = job.clone();
        done_job.status = "completed".into();
        done_job.finished_at = Some(1090);
        done_job.result_preview = Some("All checks green".into());
        let (done_html, done_rows) = render_job_peek_telegram(&done_job, None, 1120, &known);
        assert!(done_html.contains("All checks green"));
        assert_eq!(done_rows[0].len(), 2);
        assert_eq!(done_rows[0][0].callback_data, "job:back");
        assert_eq!(done_rows[0][1].callback_data, "job:peek:job-peek1234");
    }

    #[test]
    fn worker_preamble_and_nudges_comply_with_g1_lint() {
        let cfg = ProfilePersistenceConfig::default();
        let prompt = build_worker_prompt(
            "Run cargo test and fix failures.",
            &cfg,
            Some("All tests pass"),
            Some("cargo test"),
        );
        assert!(prompt.contains(WORKER_PREAMBLE_MARKER));
        assert!(
            !prompt.to_ascii_lowercase().contains("you are "),
            "worker preamble must not use 'You are ' phrasing: {prompt}"
        );
        crate::kanban::lint_prompt_is_compliant(&prompt)
            .expect("worker preamble prompt must pass G1 compliance lint");

        let verify_nudge =
            build_verify_failure_nudge("cargo test", "101", "1 failed", 1, 2, true, Some("0 failures"));
        assert!(!verify_nudge.to_ascii_lowercase().contains("you are "));
        crate::kanban::lint_prompt_is_compliant(&verify_nudge)
            .expect("verify failure nudge must pass G1 compliance lint");

        let surrender_nudge = build_premature_surrender_nudge(1, 2, true, Some("PR green"));
        assert!(!surrender_nudge.to_ascii_lowercase().contains("you are "));
        crate::kanban::lint_prompt_is_compliant(&surrender_nudge)
            .expect("premature surrender nudge must pass G1 compliance lint");
    }

    #[test]
    fn interrupted_injection_includes_actionable_redelegate_cue_and_budget_exhaustion() {
        let inj = format_job_interrupted_injection("job-int001", "Run benchmark");
        assert!(inj.contains("[Background job job-int001 interrupted] Run benchmark"));
        assert!(inj.contains("⚠️ job job-int001 was interrupted by a tau restart"));
        assert!(inj.contains("[Action: interrupted on attempt 1/3."));
        assert!(inj.contains("--retry-of job-int001"));
        assert!(inj.contains("do not ask the user whether to retry"));
        crate::kanban::lint_prompt_is_compliant(&inj)
            .expect("interrupted injection must pass G1 compliance lint");

        let with_profile = format_job_interrupted_injection_with_meta(
            "antigravity",
            "job-int002",
            "Run build",
            1,
            2,
        );
        assert!(with_profile.contains("tau delegate --profile antigravity --retry-of job-int002"));

        let exhausted = format_job_interrupted_injection_with_meta(
            "antigravity",
            "job-int003",
            "Run build",
            3,
            2,
        );
        assert!(exhausted.contains("[Action: retry budget exhausted (3/3)."));
        assert!(!exhausted.contains("--retry-of"));
    }

    #[test]
    fn build_verify_command_env_is_minimal_and_respects_run_as_user() {
        let dir = tempfile::tempdir().unwrap();
        let env = build_verify_command_env(dir.path(), None);
        assert!(env.contains_key("PATH"));
        assert!(env.contains_key("LANG"));
        assert!(env.contains_key("TERM"));
        assert_eq!(
            env.get("TAU_WORKSPACE").map(String::as_str),
            Some(dir.path().to_string_lossy().as_ref())
        );
        // Must only contain the explicit allowlisted keys
        for k in env.keys() {
            assert!(
                matches!(
                    k.as_str(),
                    "PATH" | "HOME" | "LANG" | "TERM" | "USER" | "TMPDIR" | "TAU_WORKSPACE"
                ),
                "unexpected env key in verify env: {k}"
            );
        }

        let sudo_env = build_verify_command_env(dir.path(), Some("nonexistent_tau_verify_user"));
        assert_eq!(
            sudo_env.get("USER").map(String::as_str),
            Some("nonexistent_tau_verify_user")
        );
        assert!(
            !sudo_env.contains_key("TMPDIR"),
            "run_as_user verify env must not inherit daemon TMPDIR"
        );
        assert!(
            !sudo_env.contains_key("HOME"),
            "unresolvable run_as_user must not inherit daemon HOME"
        );
    }

    #[tokio::test]
    async fn run_verify_command_clears_inherited_daemon_secrets() {
        let dir = tempfile::tempdir().unwrap();
        // Verify that inherited environment variables (such as CARGO_PKG_NAME or RUST_* set by
        // the test harness, which stand in for daemon secrets.env vars) are NOT visible to sh -c.
        let (code, out) = run_verify_command(
            dir.path(),
            "printf 'PKG=%s|WS=%s|PATH=%s' \"${CARGO_PKG_NAME:-}\" \"${TAU_WORKSPACE:-}\" \"${PATH:-}\"",
            5,
            None,
        )
        .await;
        assert_eq!(code, Some(0), "verify command failed: {out}");
        assert!(
            out.starts_with("PKG=|WS="),
            "inherited env variable leaked into verify command: {out}"
        );
        assert!(
            out.contains(&dir.path().display().to_string()),
            "TAU_WORKSPACE missing from verify command env: {out}"
        );
    }

    #[test]
    fn nested_delegate_wait_guard_routes_depth_1_to_child_slot_and_rejects_depth_2() {
        assert_eq!(MAX_WORKER_BROWSER_ESCALATIONS, 5);
        assert_eq!(MAX_WORKER_NUDGES_CAP, 6);
        assert_eq!(MAX_ORCHESTRATOR_RETRIES_CAP, 6);

        let running_parent = BackgroundJobRow {
            job_id: "job-parent".to_string(),
            profile_name: "main".to_string(),
            chat_id: 1,
            thread_id: None,
            backend_id: "b1".to_string(),
            workspace: "/tmp".to_string(),
            prompt_preview: "top-level worker".to_string(),
            status: "running".to_string(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: 1,
            started_at: Some(1),
            finished_at: None,
            notify: false,
            parent_job_id: None,
            attempt: 1,
            cohort_id: None,
            remote_peer: None,
            remote_job_id: None,
            vendor_session_id: None,
            tool_calls_count: 0,
            auto_resume_attempts: 0,
            resume_deadline: None,
            last_tool: None,
            card_id: None,
            prompt_full: Some("top-level worker".to_string()),
            model: None,
        };

        // Fire-and-forget (`wait = false`) does not need child slot.
        assert_eq!(
            check_nested_delegate_wait_guard(false, Some(&running_parent), false),
            Ok(false)
        );
        // Active depth-0 worker calling `tau delegate --wait` routes to reserved child slot!
        assert_eq!(
            check_nested_delegate_wait_guard(true, Some(&running_parent), false),
            Ok(true)
        );
        // Depth-1 child worker attempting recursive `tau delegate --wait` is refused!
        assert!(check_nested_delegate_wait_guard(true, Some(&running_parent), true).is_err());

        // Browser worker attempting nested `tau delegate --wait` is also refused!
        let mut browser_parent = running_parent.clone();
        browser_parent.prompt_full = Some(format!("{BROWSER_PREAMBLE}\n\nTASK: open page"));
        assert!(check_nested_delegate_wait_guard(true, Some(&browser_parent), false).is_err());

        // Completed parent does not take a child slot.
        let mut done_parent = running_parent;
        done_parent.status = "completed".to_string();
        assert_eq!(
            check_nested_delegate_wait_guard(true, Some(&done_parent), false),
            Ok(false)
        );
    }
}
