//! Bounded detached background worker pool (`JobManager`) for non-blocking delegation.
//!
//! Spawns isolated worker turns (`process_key = "<profile>::job:<job_id>"`), persists lifecycle
//! rows in `tau.sqlite` (`background_jobs`), writes full output to `<workspace>/.tau-jobs/<job_id>.md`,
//! wakes the originating interactive chat with a synthetic turn (default `"orchestrator"` mode) or
//! posts directly to Telegram (`"direct"` mode / fallback), and reconciles stale jobs across restarts.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::UNIX_EPOCH;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Notify, Semaphore};
use tracing::{info, warn};
use uuid::Uuid;

use crate::approval::escape_html;
use crate::backend::{PromptInput, SessionHandle};
use crate::chat_update::scrub_secrets;
use crate::config::JobCompletionMode;
use crate::db::{unix_now, BackgroundJobRow, Db};
use crate::self_review::WorkspaceLearningSnapshot;
use crate::session::{BackgroundJobRunResult, ProfileRunner, TurnKey};
use crate::telegram::{
    normalize_thread_id, InlineButton, TELEGRAM_MAX_CALLBACK_DATA_BYTES, TELEGRAM_MAX_MESSAGE_CHARS,
};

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
    pub notify: bool,
    /// Origin used for backend policy checks: `"telegram"` for human-initiated Telegram commands/buttons,
    /// `"delegate"` for HTTP `POST /delegate`.
    pub origin: String,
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
}

/// Summary of a stale job reconciled on daemon startup.
#[derive(Debug, Clone)]
pub struct ReconciledJob {
    pub row: BackgroundJobRow,
    pub outcome: ReconcileOutcome,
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedJobResultFile {
    pub status: String,
    pub body: String,
    pub finished_at: i64,
}

pub struct JobManager {
    db: Db,
    semaphore: Arc<Semaphore>,
    runners: RwLock<HashMap<String, Weak<ProfileRunner>>>,
    active_jobs: Mutex<HashMap<String, ActiveJobControl>>,
}

impl JobManager {
    pub fn new(db: Db, max_background_workers: usize) -> Self {
        Self {
            db,
            semaphore: Arc::new(Semaphore::new(max_background_workers.max(1))),
            runners: RwLock::new(HashMap::new()),
            active_jobs: Mutex::new(HashMap::new()),
        }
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

        let backend_id = req
            .backend_override
            .clone()
            .or_else(|| runner.profile_cfg.worker_backend.clone())
            .unwrap_or_else(|| runner.profile_cfg.primary_backend.clone());
        if !runner.backends.contains_key(&backend_id) {
            bail!("unknown backend '{backend_id}'");
        }

        let job_id = format!("job-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let prompt_preview = make_prompt_preview(&req.prompt, 120);
        let thread_id = normalize_thread_id(req.thread_id);
        let initial_status = if self.semaphore.available_permits() > 0 {
            "running"
        } else {
            "queued"
        };
        let created_at = unix_now();

        let mut initial_events = VecDeque::with_capacity(MAX_JOB_PROGRESS_EVENTS);
        initial_events.push_back(JobProgressEvent {
            ts: created_at,
            kind: "lifecycle".to_string(),
            summary: "queued".to_string(),
        });
        let state = Arc::new(Mutex::new(ActiveJobState {
            status: "queued".to_string(),
            queued_prompt: Some(req.prompt),
            prompt_preview: prompt_preview.clone(),
            pending_steer: None,
            cancel_reason: CancelReason::None,
            created_at,
            started_at: None,
            current_activity: Some("queued".to_string()),
            recent_events: initial_events,
            output_tail: None,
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

        tokio::spawn(async move {
            let permit = tokio::select! {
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
                    match manager.semaphore.clone().acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => {
                            manager.active_jobs.lock().await.remove(&job_id_bg);
                            return;
                        }
                    }
                }
                res = manager.semaphore.clone().acquire_owned() => {
                    match res {
                        Ok(p) => p,
                        Err(_) => {
                            manager.active_jobs.lock().await.remove(&job_id_bg);
                            return;
                        }
                    }
                }
            };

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
                "starting detached background worker job"
            );

            let before_snap = {
                let ws_snap = workspace.clone();
                tokio::task::spawn_blocking(move || WorkspaceLearningSnapshot::capture(&ws_snap))
                    .await
                    .unwrap_or_default()
            };

            let mut current_input = PromptInput {
                text: initial_text,
                attachments: initial_attachments,
            };
            let mut warm_session: Option<SessionHandle> = None;
            let mut job_tool_calls: u32 = 0;
            let mut used_backend = backend_id.clone();

            let (final_status, full_body) = loop {
                let run_res = runner
                    .execute_background_job_turn(
                        &job_id_bg,
                        chat_id,
                        &origin,
                        &backend_id,
                        &workspace,
                        current_input,
                        warm_session.clone(),
                        Arc::clone(&interrupt_flag),
                        Arc::clone(&steer_notify),
                    )
                    .await;

                match run_res {
                    Ok(BackgroundJobRunResult {
                        output,
                        timed_out,
                        cancelled: turn_cancelled,
                        failed,
                        backend_id: used_b,
                        tool_calls,
                        session,
                    }) => {
                        job_tool_calls = job_tool_calls.saturating_add(tool_calls);
                        used_backend = used_b;
                        if let Some(sess) = session {
                            warm_session = Some(sess);
                        }

                        // Atomically inspect cancel/steer state and either pivot on the warm
                        // session or latch `status = "finishing"` so no late steer is lost.
                        let next_steer: Option<(String, String)> = {
                            let mut st = state.lock().await;
                            if st.cancel_reason == CancelReason::UserCancel || timed_out || failed {
                                st.pending_steer = None;
                                st.status = "finishing".to_string();
                                None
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
                                Some((steer_msg, updated_preview))
                            } else {
                                st.status = "finishing".to_string();
                                None
                            }
                        };

                        if let Some((steer_msg, updated_preview)) = next_steer {
                            current_preview = updated_preview.clone();
                            let _ = manager
                                .db
                                .update_background_job_prompt_preview(
                                    job_id_bg.clone(),
                                    updated_preview,
                                )
                                .await;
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
                            continue;
                        }

                        let user_cancelled = {
                            state.lock().await.cancel_reason == CancelReason::UserCancel
                        };
                        let st = if user_cancelled || turn_cancelled {
                            "cancelled"
                        } else if timed_out {
                            "timed_out"
                        } else if failed {
                            "failed"
                        } else {
                            "completed"
                        };
                        let body = output.unwrap_or_else(|| "(no output)".to_string());
                        break (st.to_string(), body);
                    }
                    Err(err) => {
                        let user_cancelled = {
                            let mut st = state.lock().await;
                            st.pending_steer = None;
                            st.status = "finishing".to_string();
                            st.cancel_reason == CancelReason::UserCancel
                        };
                        let st = if user_cancelled {
                            "cancelled"
                        } else {
                            "failed"
                        };
                        break (st.to_string(), format!("Error: {err}"));
                    }
                }
            };

            if let Some(ref sess) = warm_session {
                runner.close_background_job_session(sess).await;
            }

            drop(permit);

            let finished_at = unix_now();
            let elapsed_secs = (finished_at - started_at).max(0);

            let result_path = match write_job_result_file(
                &workspace,
                &job_id_bg,
                &profile_name,
                &used_backend,
                &final_status,
                &current_preview,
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

            if notify && chat_id != 0 && runner.profile_cfg.job_completion == JobCompletionMode::Direct {
                let direct_msg = format_job_completion_telegram(
                    &job_id_bg,
                    &final_status,
                    elapsed_secs,
                    &current_preview,
                    &full_body,
                );
                let mut delivered_to_chat = false;
                if let Some(ref tg) = runner.tg {
                    if tg
                        .send_long_message_in_thread(chat_id, &direct_msg, None, None, thread_id)
                        .await
                        .is_ok()
                    {
                        delivered_to_chat = true;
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
                    let synthetic_prompt = format_job_completion_injection(
                        &job_id_bg,
                        &final_status,
                        elapsed_secs,
                        &current_preview,
                        result_path.as_deref(),
                        &full_body,
                    );
                    let direct_msg = format_job_completion_telegram(
                        &job_id_bg,
                        &final_status,
                        elapsed_secs,
                        &current_preview,
                        &full_body,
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
            st.push_event(unix_now(), "tool", clean, false);
        }
    }

    /// Record partial assistant text for an active background job: extracts a 1-line status
    /// update (coalesced in the ring buffer) and keeps a bounded output tail for Peek.
    pub async fn record_job_assistant_progress(
        &self,
        job_id: &str,
        partial_text: &str,
        known_secrets: &[String],
    ) {
        let scrubbed = scrub_secrets(partial_text, known_secrets);
        let status_line = extract_latest_status_line(&scrubbed);
        let tail = extract_output_tail(&scrubbed, 8, 600);
        if status_line.is_none() && tail.is_none() {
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
            if let Some(t) = tail {
                st.output_tail = Some(t);
            }
            if let Some(line) = status_line {
                st.current_activity = Some(line.clone());
                st.push_event(unix_now(), "status", line, true);
            }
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

    /// Phase 1 of startup reconciliation: update every non-terminal DB row that has no live
    /// worker in memory (fast, synchronous-friendly before HTTP/Telegram loops accept traffic).
    pub async fn reconcile_stale_jobs_db(&self) -> Result<Vec<ReconciledJob>> {
        let stale_rows = self.db.list_non_terminal_background_jobs().await?;
        let mut reconciled = Vec::new();
        for mut row in stale_rows {
            if self.active_jobs.lock().await.contains_key(&row.job_id) {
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
                row.status = parsed.status.clone();
                row.result_path = Some(rp.clone());
                row.result_preview = Some(preview);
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
                row.status = "interrupted".to_string();
                row.result_preview = Some(preview);
                row.finished_at = Some(now);
                warn!(
                    job_id = %row.job_id,
                    profile = %row.profile_name,
                    "marked stale background job interrupted on startup (no terminal result file)"
                );
                reconciled.push(ReconciledJob {
                    row,
                    outcome: ReconcileOutcome::Interrupted,
                });
            }
        }
        Ok(reconciled)
    }

    /// Phase 2 of startup reconciliation: deliver missed completion or interruption notifications
    /// through the same orchestrator-or-direct path used by live job completions.
    pub async fn deliver_reconciled_jobs(self: &Arc<Self>, reconciled: &[ReconciledJob]) {
        for rec in reconciled {
            if rec.row.chat_id == 0 {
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
            let (synthetic_prompt, direct_msg) = match &rec.outcome {
                ReconcileOutcome::RecoveredFromFile {
                    status,
                    result_path,
                    body,
                    elapsed_secs,
                } => (
                    format_job_completion_injection(
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        Some(result_path.as_str()),
                        body,
                    ),
                    format_job_completion_telegram(
                        &rec.row.job_id,
                        status,
                        *elapsed_secs,
                        &rec.row.prompt_preview,
                        body,
                    ),
                ),
                ReconcileOutcome::Interrupted => (
                    format_job_interrupted_injection(&rec.row.job_id, &rec.row.prompt_preview),
                    format_job_interrupted_telegram(&rec.row.job_id, &rec.row.prompt_preview),
                ),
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
                if tg
                    .send_long_message_in_thread(chat_id, &direct_msg, None, None, thread_id)
                    .await
                    .is_ok()
                {
                    delivered = true;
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
    let report_path = result_path.unwrap_or("(no file)");
    let excerpt = truncate_report_excerpt(full_body, MAX_INJECTED_REPORT_EXCERPT_CHARS);
    format!(
        "[Background job {job_id} {status} in {elapsed_secs}s] {prompt_preview}\n\
         Report: {report_path}\n\
         {excerpt}"
    )
}

/// Canonical interruption notice text.
pub fn format_job_interrupted_notice(job_id: &str) -> String {
    format!("⚠️ job {job_id} was interrupted by a tau restart")
}

/// Format the synthetic turn injected into main chat when a job was interrupted by a daemon restart.
pub fn format_job_interrupted_injection(job_id: &str, prompt_preview: &str) -> String {
    format!(
        "[Background job {job_id} interrupted] {prompt_preview}\n{}",
        format_job_interrupted_notice(job_id)
    )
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

/// Maximum body characters delivered in full to Telegram (~3 Telegram chunks).
/// Reports up to this limit are sent verbatim; massive outputs above it are cleanly
/// truncated at a paragraph/newline boundary so mobile users still receive ~3 readable
/// chunks directly in chat without pointing to unusable local file paths.
pub const MAX_TELEGRAM_JOB_BODY_CHARS: usize = 12_000;
const TRUNCATED_TELEGRAM_JOB_BODY_CHARS: usize = 11_400;

/// Format a completed/failed/cancelled/timed-out background job notification for Telegram.
///
/// Delivers the full clean Markdown report directly in chat (for `TelegramClient::send_long_message`
/// to split cleanly with Markdown->HTML rendering) and never tells mobile users to open local
/// `.tau-jobs/<id>.md` file paths.
pub fn format_job_completion_telegram(
    job_id: &str,
    status: &str,
    elapsed_secs: i64,
    prompt_preview: &str,
    full_body: &str,
) -> String {
    let icon = match status {
        "completed" => "✅",
        "cancelled" => "🚫",
        "timed_out" => "⏱",
        _ => "❌",
    };
    let body = prepare_job_body_for_telegram(full_body, MAX_TELEGRAM_JOB_BODY_CHARS);
    format!(
        "{icon} **Background job `{job_id}` {status}** ({elapsed_secs}s)\n**Task:** {prompt_preview}\n\n{body}"
    )
}

fn prepare_job_body_for_telegram(full_body: &str, max_full_chars: usize) -> String {
    let trimmed = full_body.trim();
    if trimmed.is_empty() {
        return "(no output)".to_string();
    }

    let total_chars = trimmed.chars().count();
    if total_chars <= max_full_chars {
        return trimmed.to_string();
    }

    let target_chars = max_full_chars.clamp(1, TRUNCATED_TELEGRAM_JOB_BODY_CHARS);
    let byte_end = trimmed
        .char_indices()
        .nth(target_chars)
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

    let mut out = cut.to_string();
    if let Some((fence_ch, fence_len)) = find_unclosed_code_fence(cut) {
        out.push('\n');
        for _ in 0..fence_len {
            out.push(fence_ch);
        }
    }

    let shown_chars = cut.chars().count();
    let omitted_chars = total_chars.saturating_sub(shown_chars);
    out.push_str(&format!(
        "\n\n… *(output truncated after ~{shown_chars} chars; {omitted_chars} more chars omitted — reply if you want specific remaining sections)*"
    ));
    out
}

fn find_unclosed_code_fence(md: &str) -> Option<(char, usize)> {
    let mut open: Option<(char, usize)> = None;
    for line in md.lines() {
        let trimmed = line.trim_start();
        if let Some((fence_ch, fence_len)) = open {
            let run = trimmed.chars().take_while(|&c| c == fence_ch).count();
            if run >= fence_len && trimmed[run * fence_ch.len_utf8()..].trim().is_empty() {
                open = None;
            }
        } else if let Some(first) = trimmed.chars().next() {
            if first == '`' || first == '~' {
                let run = trimmed.chars().take_while(|&c| c == first).count();
                if run >= 3 {
                    open = Some((first, run));
                }
            }
        }
    }
    open
}

pub fn make_prompt_preview(text: &str, max_chars: usize) -> String {
    let single_line: String = text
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
            lines.push(format!(
                "• {icon} `{}` ({}, {}s) — {}",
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
            lines.push(format!(
                "{icon} <code>{}</code> · {elapsed} · {}",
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
            lines.push(format!(
                "{icon} <code>{}</code> · {elapsed} · {}",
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

async fn write_job_result_file(
    workspace: &Path,
    job_id: &str,
    profile_name: &str,
    backend_id: &str,
    status: &str,
    prompt_preview: &str,
    body: &str,
) -> Result<PathBuf> {
    let dir = workspace.join(".tau-jobs");
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create {}", dir.display()))?;
    let path = dir.join(format!("{job_id}.md"));
    let content = format!(
        "# Background Job {job_id}\n\n\
         - Profile: `{profile_name}`\n\
         - Backend: `{backend_id}`\n\
         - Status: `{status}`\n\
         - Prompt: {prompt_preview}\n\n\
         ---\n\n\
         {body}\n"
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
            });
        }
        let formatted = format_jobs_telegram(&jobs, 1020);
        assert!(formatted.contains("Active background jobs:"));
        assert!(formatted.contains("job-run1"));
        assert!(formatted.contains("job-done4"));
        assert!(!formatted.contains("job-done5"));
    }

    #[test]
    fn format_job_completion_telegram_delivers_full_markdown_without_local_path() {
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
        );

        assert!(rendered.starts_with("✅ **Background job `job-12345678` completed** (14s)\n**Task:** Audit repository health\n\n"));
        assert!(rendered.contains("## Summary"));
        assert!(rendered.contains("```rust\nfn answer() -> u32 { 42 }\n```"));
        assert!(rendered.contains("FINAL_REPORT_SENTINEL"));
        assert!(!rendered.contains(".tau-jobs"));
        assert!(!rendered.contains("**Output:**"));
        assert!(!rendered.contains("output truncated"));
    }

    #[test]
    fn format_job_completion_telegram_delivers_reports_up_to_limit_in_full() {
        let body = format!(
            "{}\n\nTAIL_UNDER_LIMIT_MARKER",
            "A".repeat(MAX_TELEGRAM_JOB_BODY_CHARS - 30)
        );
        assert!(body.chars().count() <= MAX_TELEGRAM_JOB_BODY_CHARS);

        let rendered = format_job_completion_telegram(
            "job-abcdef12",
            "completed",
            9,
            "Long analysis",
            &body,
        );

        assert!(rendered.contains("TAIL_UNDER_LIMIT_MARKER"));
        assert!(!rendered.contains("output truncated"));
        assert!(!rendered.contains(".tau-jobs"));
    }

    #[test]
    fn format_job_completion_telegram_caps_massive_output_into_clean_chunks() {
        let paragraph = "Finding item with details and metrics for mobile readers.\n\n";
        let body = paragraph.repeat(400); // ~23,600 chars
        assert!(body.chars().count() > 20_000);

        let rendered = format_job_completion_telegram(
            "job-massive1",
            "completed",
            42,
            "Massive log dump",
            &body,
        );

        assert!(rendered.contains("output truncated"));
        assert!(!rendered.contains(".tau-jobs"));
        assert!(!rendered.contains("**Output:**"));
        assert!(
            rendered.chars().count() <= MAX_TELEGRAM_JOB_BODY_CHARS + 300,
            "capped Telegram notification should stay near 3 chunks; got {} chars",
            rendered.chars().count()
        );

        let chunks = crate::markdown::split_markdown_for_telegram_html(
            &rendered,
            crate::telegram::TELEGRAM_MAX_MESSAGE_CHARS,
        );
        assert!(
            chunks.len() <= 3,
            "massive capped output should split into <= 3 Telegram chunks; got {}",
            chunks.len()
        );
        assert!(chunks.last().unwrap().contains("output truncated"));
    }

    #[test]
    fn format_job_completion_telegram_closes_open_code_fence_on_truncation() {
        let mut body = String::from("## Logs\n\n```rust\n");
        for i in 0..500 {
            body.push_str(&format!("let line_{i} = \"some log output line value\";\n"));
        }
        body.push_str("```\n");
        assert!(body.chars().count() > MAX_TELEGRAM_JOB_BODY_CHARS);

        let rendered = format_job_completion_telegram(
            "job-fence001",
            "completed",
            11,
            "Dump Rust logs",
            &body,
        );

        assert!(rendered.contains("\n```\n\n… *(output truncated"));
        let html = crate::markdown::markdown_to_telegram_html(&rendered);
        assert!(
            html.contains("</pre>\n\n… <i>(output truncated"),
            "truncation notice must render outside closed <pre> block; got tail:\n{}",
            &html[html.len().saturating_sub(300)..]
        );
    }

    #[test]
    fn format_job_completion_telegram_handles_empty_body_and_status_icons() {
        let empty = format_job_completion_telegram("job-e1", "completed", 1, "Task", "   \n  ");
        assert!(empty.ends_with("(no output)"));

        let cancelled = format_job_completion_telegram("job-c1", "cancelled", 2, "Task", "Stopped");
        assert!(cancelled.starts_with("🚫 "));

        let timed_out = format_job_completion_telegram("job-t1", "timed_out", 30, "Task", "Late");
        assert!(timed_out.starts_with("⏱ "));

        let failed = format_job_completion_telegram("job-f1", "failed", 3, "Task", "Boom");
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
}
