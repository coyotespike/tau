//! Bounded detached background worker pool (`JobManager`) for non-blocking delegation.
//!
//! Spawns isolated worker turns (`process_key = "<profile>::job:<job_id>"`), persists lifecycle
//! rows in `tau.sqlite` (`background_jobs`), writes full output to `<workspace>/.tau-jobs/<job_id>.md`,
//! notifies Telegram concisely on completion, and supplies strictly factual user-voice context-bridge
//! notes for the next interactive main-chat turn.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use tokio::sync::{Mutex, Notify, Semaphore};
use tracing::{info, warn};
use uuid::Uuid;

use crate::backend::PromptInput;
use crate::db::{unix_now, BackgroundJobRow, Db};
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

struct ActiveJobControl {
    profile_name: String,
    chat_id: i64,
    cancelled: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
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

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        self.active_jobs.lock().await.insert(
            job_id.clone(),
            ActiveJobControl {
                profile_name: req.profile_name.clone(),
                chat_id: req.chat_id,
                cancelled: Arc::clone(&cancelled),
                cancel_notify: Arc::clone(&cancel_notify),
            },
        );

        let manager = Arc::clone(self);
        let job_id_bg = job_id.clone();
        let prompt_preview_bg = prompt_preview.clone();
        let prompt_input = PromptInput {
            text: req.prompt,
            attachments: req.attachments,
        };
        let chat_id = req.chat_id;
        let notify = req.notify;
        let origin = req.origin;
        let profile_name = req.profile_name;

        tokio::spawn(async move {
            let permit = tokio::select! {
                _ = cancel_notify.notified() => {
                    if cancelled.load(Ordering::SeqCst) {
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

            if cancelled.load(Ordering::SeqCst) {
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

            let started_at = unix_now();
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

            let run_res = runner
                .execute_background_job(
                    &job_id_bg,
                    chat_id,
                    &origin,
                    &backend_id,
                    &workspace,
                    prompt_input,
                )
                .await;

            drop(permit);

            let finished_at = unix_now();
            let elapsed_secs = (finished_at - started_at).max(0);

            let (final_status, full_body, used_backend) = match run_res {
                Ok(BackgroundJobRunResult {
                    output,
                    timed_out,
                    cancelled: turn_cancelled,
                    failed,
                    backend_id: used_b,
                }) => {
                    let st = if cancelled.load(Ordering::SeqCst) || turn_cancelled {
                        "cancelled"
                    } else if timed_out {
                        "timed_out"
                    } else if failed {
                        "failed"
                    } else {
                        "completed"
                    };
                    let body = output.unwrap_or_else(|| "(no output)".to_string());
                    (st.to_string(), body, used_b)
                }
                Err(err) => {
                    let st = if cancelled.load(Ordering::SeqCst) {
                        "cancelled"
                    } else {
                        "failed"
                    };
                    (st.to_string(), format!("Error: {err}"), backend_id.clone())
                }
            };

            let result_path = match write_job_result_file(
                &workspace,
                &job_id_bg,
                &profile_name,
                &used_backend,
                &final_status,
                &prompt_preview_bg,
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
                    let icon = match final_status.as_str() {
                        "completed" => "✅",
                        "cancelled" => "🚫",
                        "timed_out" => "⏱",
                        _ => "❌",
                    };
                    let mut msg = format!(
                        "{icon} **Background job `{job_id_bg}` {final_status}** ({elapsed_secs}s)\n**Task:** {prompt_preview_bg}\n\n{result_preview}"
                    );
                    if let Some(ref rp) = result_path {
                        msg.push_str(&format!("\n\n**Output:** `{rp}`"));
                    }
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

    pub async fn cancel_job(&self, job_id: &str) -> Result<bool> {
        let maybe_ctrl = {
            let guard = self.active_jobs.lock().await;
            guard.get(job_id).map(|c| {
                (
                    c.profile_name.clone(),
                    Arc::clone(&c.cancelled),
                    Arc::clone(&c.cancel_notify),
                )
            })
        };
        let Some((profile_name, cancelled, notify)) = maybe_ctrl else {
            return Ok(false);
        };

        cancelled.store(true, Ordering::SeqCst);
        notify.notify_waiters();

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
}
