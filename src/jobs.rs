//! Bounded detached background worker pool (`JobManager`) for non-blocking delegation.
//!
//! Spawns isolated worker turns (`process_key = "<profile>::job:<job_id>"`), persists lifecycle
//! rows in `tau.sqlite` (`background_jobs`), writes full output to `<workspace>/.tau-jobs/<job_id>.md`,
//! delivers the full clean Markdown report directly in Telegram on completion (splitting cleanly across
//! messages when long), and supplies strictly factual user-voice context-bridge notes for the next
//! interactive main-chat turn.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use tokio::sync::{Mutex, Notify, Semaphore};
use tracing::{info, warn};
use uuid::Uuid;

use crate::backend::{PromptInput, SessionHandle};
use crate::db::{unix_now, BackgroundJobRow, Db};
use crate::self_review::WorkspaceLearningSnapshot;
use crate::session::{BackgroundJobRunResult, ProfileRunner, TurnKey};

#[derive(Debug, Clone)]
pub struct DelegateRequest {
    pub profile_name: String,
    pub prompt: String,
    pub attachments: Vec<PathBuf>,
    pub chat_id: i64,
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
}

struct ActiveJobControl {
    profile_name: String,
    chat_id: i64,
    state: Arc<Mutex<ActiveJobState>>,
    interrupt_flag: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    steer_notify: Arc<Notify>,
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
        let initial_status = if self.semaphore.available_permits() > 0 {
            "running"
        } else {
            "queued"
        };
        let created_at = unix_now();

        self.db
            .insert_background_job(BackgroundJobRow {
                job_id: job_id.clone(),
                profile_name: req.profile_name.clone(),
                chat_id: req.chat_id,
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
            .await?;

        let state = Arc::new(Mutex::new(ActiveJobState {
            status: "queued".to_string(),
            queued_prompt: Some(req.prompt),
            prompt_preview: prompt_preview.clone(),
            pending_steer: None,
            cancel_reason: CancelReason::None,
            created_at,
            started_at: None,
        }));
        let interrupt_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let steer_notify = Arc::new(Notify::new());
        self.active_jobs.lock().await.insert(
            job_id.clone(),
            ActiveJobControl {
                profile_name: req.profile_name.clone(),
                chat_id: req.chat_id,
                state: Arc::clone(&state),
                interrupt_flag: Arc::clone(&interrupt_flag),
                cancel_notify: Arc::clone(&cancel_notify),
                steer_notify: Arc::clone(&steer_notify),
            },
        );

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

            let mut delivered_to_chat = false;
            if notify && chat_id != 0 {
                if let Some(ref tg) = runner.tg {
                    let msg = format_job_completion_telegram(
                        &job_id_bg,
                        &final_status,
                        elapsed_secs,
                        &current_preview,
                        &full_body,
                    );
                    if tg.send_long_message(chat_id, &msg, None, None).await.is_ok() {
                        delivered_to_chat = true;
                    }
                }
            }

            let _ = manager
                .db
                .finish_background_job(
                    job_id_bg.clone(),
                    final_status.clone(),
                    result_path,
                    Some(result_preview),
                    delivered_to_chat,
                    finished_at,
                )
                .await;

            // Post-process learning snapshot, emoji badges (strictly AFTER job delivery!),
            // and ComplexJob / SkillInterval self-review scheduling.
            runner
                .post_process_background_job_learning(
                    chat_id,
                    &workspace,
                    &before_snap,
                    job_tool_calls,
                    final_status == "completed",
                )
                .await;

            manager.active_jobs.lock().await.remove(&job_id_bg);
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
                Ok(Some(row)) => Err(SteerError::NotActive {
                    job_id: job_id.to_string(),
                    status: row.status,
                }),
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
        self.db.list_background_jobs(profile_name, chat_id, limit).await
    }

    pub async fn get_job(&self, job_id: &str) -> Result<Option<BackgroundJobRow>> {
        self.db.get_background_job(job_id.to_string()).await
    }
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
        if matches!(j.status.as_str(), "running" | "queued") {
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
}
