//! SessionManager: per-(profile, chat) prompt queue, control-plane bypass, approval broker wiring, and slash commands.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{debug, error, info, warn};

use crate::agy_perms::resolve_managed_plan;
use crate::approval::{
    decode_callback_data, encode_callback_data, escape_html, evaluate_policy, new_perm_token,
    record_audit, reject_or_cancel_decision, PolicyResolution,
};
use crate::backend::{
    AgentBackend, AsyncSessionEvent, ControlEvent, PermissionDecision, PermissionOption,
    PromptInput, RequestId, SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView,
};
use crate::config::{
    ensure_agent_doc_symlinks, expand_tilde_str, ApprovalPolicy, BackendConfig, ProfileConfig,
    ResolvedConfig,
};
use crate::db::{unix_now, Db, PendingPermissionRow, SessionRow, VendorSessionRow};
use crate::http::{is_no_reply, quiet_hours_defer_until};
use crate::jobs::{
    format_context_bridge_lines, format_jobs_telegram, DelegateRequest, JobManager,
};
use crate::markdown::truncate_streaming_preview;
use crate::telegram::{
    is_authorized_callback, is_authorized_private_message, prune_inbox_dir, InlineButton,
    TelegramClient, TgCallbackQuery, TgMessage, TELEGRAM_MAX_MESSAGE_CHARS,
};

#[derive(Debug, Clone)]
pub struct TriggerRequest {
    pub target: String, // "active_chat" | "isolated"
    pub prompt: String,
    pub source: String,
    pub respect_quiet_hours: bool,
    pub suppress_no_reply: bool,
    pub allow_failover: bool,
    pub allow_fresh: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TurnKey {
    Interactive(i64),
    Job(String),
}

#[derive(Debug, Clone)]
pub struct BackgroundJobRunResult {
    pub output: Option<String>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub failed: bool,
    pub backend_id: String,
}

#[derive(Debug, Clone)]
struct PendingPrompt {
    text: String,
    attachments: Vec<PathBuf>,
    last_message_id: i64,
    busy_notice_msg_id: Option<i64>,
    prompt_count: usize,
}

#[derive(Default)]
struct ChatQueueState {
    running: bool,
    pending: Option<PendingPrompt>,
}

struct TurnOptions {
    chat_id: i64,
    reply_to: Option<i64>,
    origin: String,
    turn_key: TurnKey,
    process_key: Option<String>,
    preferred_backend: Option<String>,
    persist_session: bool,
    allow_failover: bool,
    allow_fresh_on_load_fail: bool,
    stream_to_telegram: bool,
    send_final_reply_to_telegram: bool,
    send_typing: bool,
    close_session_on_finish: bool,
    job_id: Option<String>,
    allow_mode_override: bool,
}

struct ActiveTurnMeta {
    chat_id: i64,
    turn_id: i64,
    session: SessionHandle,
    backend_id: String,
    /// Pending permission tokens belonging to this turn (for instant Telegram message edits on `/cancel`).
    pending_perm_messages: Vec<(String, i64)>, // (token, message_id)
}

#[derive(Clone)]
struct LivePermEntry {
    session: SessionHandle,
    backend_id: String,
    tool_name: String,
    tool_kind: String,
    raw_input: serde_json::Value,
    options: Vec<PermissionOption>,
    message_id: i64,
}

type IdleObserverMap = HashMap<String, (u64, tokio::task::JoinHandle<()>)>;

pub struct ProfileRunner {
    pub profile_name: String,
    pub profile_cfg: ProfileConfig,
    pub config: Arc<ResolvedConfig>,
    pub db: Db,
    pub backends: Arc<HashMap<String, Arc<dyn AgentBackend>>>,
    pub tg: Option<Arc<TelegramClient>>,
    pub jobs: Arc<JobManager>,
    chat_locks: Mutex<HashMap<i64, Arc<Mutex<()>>>>,
    chat_queues: Arc<Mutex<HashMap<i64, ChatQueueState>>>,
    active_turns: Arc<Mutex<HashMap<TurnKey, ActiveTurnMeta>>>,
    live_perms: Arc<Mutex<HashMap<String, LivePermEntry>>>,
    idle_observers: Arc<Mutex<IdleObserverMap>>,
    idle_flush_debounce_ms: Arc<AtomicU64>,
    seen_callback_updates: Mutex<HashSet<i64>>,
    turn_seq: AtomicI64,
}

impl ProfileRunner {
    pub fn new(
        profile_name: String,
        profile_cfg: ProfileConfig,
        config: Arc<ResolvedConfig>,
        db: Db,
        backends: Arc<HashMap<String, Arc<dyn AgentBackend>>>,
        tg: Option<Arc<TelegramClient>>,
    ) -> Arc<Self> {
        let jobs = Arc::new(JobManager::new(
            db.clone(),
            config.raw.hub.max_background_workers,
        ));
        Self::new_with_jobs(profile_name, profile_cfg, config, db, backends, tg, jobs)
    }

    pub fn new_with_jobs(
        profile_name: String,
        profile_cfg: ProfileConfig,
        config: Arc<ResolvedConfig>,
        db: Db,
        backends: Arc<HashMap<String, Arc<dyn AgentBackend>>>,
        tg: Option<Arc<TelegramClient>>,
        jobs: Arc<JobManager>,
    ) -> Arc<Self> {
        let runner = Arc::new(Self {
            profile_name: profile_name.clone(),
            profile_cfg,
            config,
            db,
            backends,
            tg,
            jobs: Arc::clone(&jobs),
            chat_locks: Mutex::new(HashMap::new()),
            chat_queues: Arc::new(Mutex::new(HashMap::new())),
            active_turns: Arc::new(Mutex::new(HashMap::new())),
            live_perms: Arc::new(Mutex::new(HashMap::new())),
            idle_observers: Arc::new(Mutex::new(HashMap::new())),
            idle_flush_debounce_ms: Arc::new(AtomicU64::new(2000)),
            seen_callback_updates: Mutex::new(HashSet::new()),
            turn_seq: AtomicI64::new(1),
        });
        jobs.register_runner(profile_name, Arc::downgrade(&runner));
        runner
    }

    /// Override idle unsolicited-update quiescence flush delay (defaults to 2000ms).
    pub fn set_idle_flush_debounce_ms(&self, ms: u64) {
        self.idle_flush_debounce_ms
            .store(ms.max(10), Ordering::SeqCst);
    }

    pub async fn resolve_effective_workspace(&self, chat_id: i64) -> Result<PathBuf> {
        let session = self.load_or_default_session(chat_id).await?;
        self.effective_workspace(&session)
    }

    async fn chat_lock(&self, chat_id: i64) -> Arc<Mutex<()>> {
        let mut map = self.chat_locks.lock().await;
        map.entry(chat_id)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn load_or_default_session(&self, chat_id: i64) -> Result<SessionRow> {
        if let Some(row) = self
            .db
            .get_session(self.profile_name.clone(), chat_id)
            .await?
        {
            return Ok(row);
        }
        let row = SessionRow {
            profile_name: self.profile_name.clone(),
            chat_id,
            active_backend_id: self.profile_cfg.primary_backend.clone(),
            workspace: None,
            model_override: None,
            effort_override: None,
            approval_policy_override: None,
            last_activity_at: unix_now(),
        };
        self.db.upsert_session(row.clone()).await?;
        Ok(row)
    }

    fn effective_workspace(&self, session: &SessionRow) -> Result<PathBuf> {
        let raw = session
            .workspace
            .as_deref()
            .unwrap_or(&self.profile_cfg.workspace);
        expand_tilde_str(raw)
    }

    fn effective_policy(&self, session: &SessionRow) -> ApprovalPolicy {
        if self.profile_cfg.policy_locked {
            return self.profile_cfg.approval_policy;
        }
        match session.approval_policy_override.as_deref() {
            Some("interactive") | Some("telegram_interactive") => ApprovalPolicy::TelegramInteractive,
            Some("auto") | Some("auto_sandbox") => ApprovalPolicy::AutoSandbox,
            Some("deny") | Some("deny_all") => ApprovalPolicy::DenyAll,
            _ => self.profile_cfg.approval_policy,
        }
    }

    /// On startup, void any leftover unresolved permissions from a previous run and edit their Telegram messages.
    pub async fn startup_void_stale_permissions(&self) {
        let Some(ref tg) = self.tg else {
            return;
        };
        match self.db.void_all_pending_permissions().await {
            Ok(stale) => {
                for row in stale {
                    if row.bot_id == tg.bot_id() {
                        let _ = tg
                            .edit_message(
                                row.chat_id,
                                row.message_id,
                                "⚠️ tau restarted — permission request void.",
                                false,
                                true,
                            )
                            .await;
                    }
                }
            }
            Err(err) => warn!(error = %err, "failed to sweep stale pending permissions"),
        }
    }

    /// Control-plane bypass: `/cancel`, `/status`, `/usage`, `/pause`, `/resume_hub`, and `callback_query`
    /// execute IMMEDIATELY without waiting for any active turn lock (P0-6 / §4.1).
    pub async fn handle_telegram_message(self: &Arc<Self>, msg: TgMessage) {
        if !is_authorized_private_message(&msg, &self.config.allowed_users) {
            warn!(
                profile = %self.profile_name,
                chat_id = msg.chat.id,
                chat_type = %msg.chat.chat_type,
                from_id = ?msg.from.as_ref().map(|u| u.id),
                "dropping unauthorized or non-private Telegram message"
            );
            return;
        }

        let chat_id = msg.chat.id;
        let raw_text = msg.text.as_deref().unwrap_or("").trim();

        // Immediate control commands (never block behind an active turn!)
        if raw_text.starts_with('/') {
            let cmd = raw_text
                .split_whitespace()
                .next()
                .unwrap_or("")
                .split('@')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let arg = raw_text
                .split_once(char::is_whitespace)
                .map(|(_, r)| r.trim())
                .unwrap_or("");

            if self.try_handle_command(chat_id, &cmd, arg, msg.message_id).await {
                return;
            }
        }

        // Enqueue prompt execution in a spawned task so `getUpdates` loop never blocks!
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(err) = runner.process_user_prompt(msg).await {
                error!(profile = %runner.profile_name, chat_id, error = %err, "prompt turn failed");
                if let Some(ref tg) = runner.tg {
                    let _ = tg
                        .send_message(chat_id, &format!("⚠️ Turn error: `{err}`"), true, None)
                        .await;
                }
            }
        });
    }

    async fn try_handle_command(
        self: &Arc<Self>,
        chat_id: i64,
        cmd: &str,
        arg: &str,
        message_id: i64,
    ) -> bool {
        let Some(ref tg) = self.tg else {
            return false;
        };
        match cmd {
            "/start" | "/help" => {
                let text = format!(
                    "**tau — {}**\n\n\
                    Send any message, photo, file, or voice note to talk to your agent.\n\n\
                    **Commands:**\n\
                    • `/new` — start a fresh conversation\n\
                    • `/resume <id> [--force]` — attach to a saved session ID\n\
                    • `/status` — active backend, session, workspace, policy\n\
                    • `/usage [text]` — show live quota usage card (or text) and active cooldowns\n\
                    • `/backend [id|auto]` — view or pin backend\n\
                    • `/model [name|default]` — switch model (e.g. `gemini-4-neon`, `claude-sonnet-5-5`)\n\
                    • `/effort [low|medium|high|xhigh|default]` — switch thinking level\n\
                    • `/mode [interactive|auto|deny]` — switch approval policy\n\
                    • `/workspace [path|default]` — switch working directory (forces `/new`)\n\
                    • `/bg <task>` / `/delegate <task>` — run a task in a detached background worker\n\
                    • `/jobs` — list active and recent background jobs\n\
                    • `/steer <msg>` — cancel current turn and send a new message immediately\n\
                    • `/cancel [job_id|all]` — abort active turn, a specific job, or all\n\
                    • `/pause` / `/resume_hub` — pause or resume background dispatch",
                    self.profile_name
                );
                let _ = tg.send_message(chat_id, &text, true, None).await;
                true
            }
            "/bg" | "/delegate" => {
                if arg.is_empty() {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Usage: `/bg <task>` (or `/delegate <task>`) — runs a task in a detached background worker.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                match self
                    .jobs
                    .submit(DelegateRequest {
                        profile_name: self.profile_name.clone(),
                        prompt: arg.to_string(),
                        attachments: Vec::new(),
                        chat_id,
                        workspace: None,
                        backend_override: None,
                        notify: true,
                        origin: "telegram".to_string(),
                    })
                    .await
                {
                    Ok(accepted) => {
                        let _ = tg
                            .send_message(
                                chat_id,
                                &format!(
                                    "🚀 Background job `{}` ({}).\nUse `/jobs` to inspect or `/cancel {}` to abort.",
                                    accepted.job_id, accepted.status, accepted.job_id
                                ),
                                true,
                                Some(message_id),
                            )
                            .await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message(
                                chat_id,
                                &format!("⚠️ Failed to start background job: `{err}`"),
                                true,
                                Some(message_id),
                            )
                            .await;
                    }
                }
                true
            }
            "/jobs" => {
                match self
                    .jobs
                    .list_jobs(Some(self.profile_name.clone()), Some(chat_id), 20)
                    .await
                {
                    Ok(jobs) => {
                        let text = format_jobs_telegram(&jobs, unix_now());
                        let _ = tg.send_message(chat_id, &text, true, None).await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message(
                                chat_id,
                                &format!("⚠️ Failed to list jobs: `{err}`"),
                                true,
                                None,
                            )
                            .await;
                    }
                }
                true
            }
            "/steer" => {
                if arg.is_empty() {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Usage: `/steer <message>` — cancels the active turn and immediately submits your new message.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let (was_running, old_busy_mid) = {
                    let mut map = self.chat_queues.lock().await;
                    let entry = map.entry(chat_id).or_default();
                    if entry.running {
                        let old_mid = entry.pending.as_ref().and_then(|p| p.busy_notice_msg_id);
                        entry.pending = Some(PendingPrompt {
                            text: arg.to_string(),
                            attachments: Vec::new(),
                            last_message_id: message_id,
                            busy_notice_msg_id: None,
                            prompt_count: 1,
                        });
                        (true, old_mid)
                    } else {
                        entry.running = true;
                        (false, None)
                    }
                };
                if was_running {
                    if let Some(mid) = old_busy_mid {
                        let _ = tg
                            .edit_message(chat_id, mid, "🔀 Replaced by `/steer`.", true, true)
                            .await;
                    }
                    let _ = tg
                        .send_message(
                            chat_id,
                            "🔀 Steering — cancelling current turn and running your new message next.",
                            false,
                            Some(message_id),
                        )
                        .await;
                    let _ = self.cancel_active_turn(chat_id).await;
                } else {
                    let runner = Arc::clone(self);
                    let prompt_input = PromptInput {
                        text: arg.to_string(),
                        attachments: Vec::new(),
                    };
                    tokio::spawn(async move {
                        runner
                            .run_interactive_drain_loop(chat_id, prompt_input, Some(message_id))
                            .await;
                    });
                }
                true
            }
            "/cancel" => {
                if arg.is_empty() {
                    let msg = self.cancel_active_turn(chat_id).await;
                    let _ = tg.send_message(chat_id, &msg, false, None).await;
                } else if arg.eq_ignore_ascii_case("all") {
                    let cleared_pending = {
                        let mut map = self.chat_queues.lock().await;
                        map.get_mut(&chat_id)
                            .and_then(|s| s.pending.take())
                    };
                    if let Some(p) = cleared_pending {
                        if let Some(mid) = p.busy_notice_msg_id {
                            let _ = tg
                                .edit_message(chat_id, mid, "🚫 Cancelled queued prompt.", false, true)
                                .await;
                        }
                    }
                    let interactive_msg = self.cancel_active_turn(chat_id).await;
                    let cancelled_jobs = self
                        .jobs
                        .cancel_all_for_chat(&self.profile_name, chat_id)
                        .await;
                    let reply = if cancelled_jobs.is_empty() {
                        format!("{interactive_msg}\nNo active background jobs.")
                    } else {
                        format!(
                            "{interactive_msg}\nCancelled {} background job(s): {}",
                            cancelled_jobs.len(),
                            cancelled_jobs
                                .iter()
                                .map(|id| format!("`{id}`"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    };
                    let _ = tg.send_message(chat_id, &reply, true, None).await;
                } else {
                    match self.jobs.cancel_job(arg).await {
                        Ok(true) => {
                            let _ = tg
                                .send_message(
                                    chat_id,
                                    &format!("🚫 Cancelled background job `{arg}`."),
                                    true,
                                    None,
                                )
                                .await;
                        }
                        Ok(false) => {
                            let _ = tg
                                .send_message(
                                    chat_id,
                                    &format!("No active background job `{arg}` found."),
                                    true,
                                    None,
                                )
                                .await;
                        }
                        Err(err) => {
                            let _ = tg
                                .send_message(
                                    chat_id,
                                    &format!("⚠️ Cancel error for `{arg}`: `{err}`"),
                                    true,
                                    None,
                                )
                                .await;
                        }
                    }
                }
                true
            }
            "/pause" => {
                let _ = self.db.set_paused(true).await;
                let _ = tg
                    .send_message(chat_id, "⏸ tau background dispatch paused.", false, None)
                    .await;
                true
            }
            "/resume_hub" => {
                let _ = self.db.set_paused(false).await;
                let _ = tg
                    .send_message(chat_id, "▶️ tau background dispatch resumed.", false, None)
                    .await;
                true
            }
            "/status" => {
                let Ok(session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                let vs = self
                    .db
                    .get_vendor_session(
                        self.profile_name.clone(),
                        chat_id,
                        session.active_backend_id.clone(),
                    )
                    .await
                    .ok()
                    .flatten();
                let ws = self
                    .effective_workspace(&session)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| self.profile_cfg.workspace.clone());
                let running = self
                    .active_turns
                    .lock()
                    .await
                    .contains_key(&TurnKey::Interactive(chat_id));
                let paused = self.db.is_paused().await.unwrap_or(false);
                let policy = self.effective_policy(&session);
                let text = format!(
                    "**Profile:** `{}` ({}{})\n\
                    **Backend:** `{}`\n\
                    **Session:** `{}`\n\
                    **Workspace:** `{}`\n\
                    **Model override:** `{}`\n\
                    **Effort override:** `{}`\n\
                    **Approval policy:** `{:?}` (locked: `{}`)",
                    self.profile_name,
                    if running { "running" } else { "idle" },
                    if paused { ", PAUSED" } else { "" },
                    session.active_backend_id,
                    vs.map(|v| v.vendor_session_id)
                        .unwrap_or_else(|| "(new on next message)".to_string()),
                    ws,
                    session.model_override.as_deref().unwrap_or("(backend default)"),
                    session.effort_override.as_deref().unwrap_or("(backend default)"),
                    policy,
                    self.profile_cfg.policy_locked,
                );
                let _ = tg.send_message(chat_id, &text, true, None).await;
                true
            }
            "/usage" => {
                let report = crate::usage::collect_usage_report(&self.config, &self.db).await;
                if arg.trim().eq_ignore_ascii_case("text") {
                    let text = crate::usage::format_usage_telegram(&report);
                    let _ = tg.send_message(chat_id, &text, true, None).await;
                    return true;
                }

                let report_clone = report.clone();
                let rendered = tokio::task::spawn_blocking(move || {
                    crate::usage_card::render_usage_card_png(&report_clone)
                })
                .await;

                match rendered {
                    Ok(Ok(png)) => {
                        if let Err(err) = tg
                            .send_photo_bytes(chat_id, "usage.png", &png, None)
                            .await
                        {
                            warn!(error = %err, "failed to send /usage PNG card; falling back to text");
                            let text = crate::usage::format_usage_telegram(&report);
                            let _ = tg.send_message(chat_id, &text, true, None).await;
                        }
                    }
                    Ok(Err(err)) => {
                        warn!(error = %err, "failed to render /usage PNG card; falling back to text");
                        let text = crate::usage::format_usage_telegram(&report);
                        let _ = tg.send_message(chat_id, &text, true, None).await;
                    }
                    Err(err) => {
                        warn!(error = %err, "usage card render task panicked; falling back to text");
                        let text = crate::usage::format_usage_telegram(&report);
                        let _ = tg.send_message(chat_id, &text, true, None).await;
                    }
                }
                true
            }
            "/new" => {
                let _ = self
                    .db
                    .delete_all_vendor_sessions_for_chat(self.profile_name.clone(), chat_id)
                    .await;
                let _ = tg
                    .send_message(chat_id, "Started a fresh conversation.", false, None)
                    .await;
                true
            }
            "/resume" => {
                let mut parts = arg.split_whitespace();
                let Some(sid) = parts.next() else {
                    let _ = tg
                        .send_message(chat_id, "Usage: `/resume <session-id> [--force]`", true, None)
                        .await;
                    return true;
                };
                let force = parts.any(|p| p == "--force");
                let Ok(session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                let known = self
                    .db
                    .has_vendor_session_id(
                        self.profile_name.clone(),
                        session.active_backend_id.clone(),
                        sid.to_string(),
                    )
                    .await
                    .unwrap_or(false);
                if !known && !force {
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!(
                                "Session `{sid}` is not in this profile's history. Pass `/resume {sid} --force` to attach anyway."
                            ),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let ws = self
                    .effective_workspace(&session)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| self.profile_cfg.workspace.clone());
                let now = unix_now();
                let _ = self
                    .db
                    .upsert_vendor_session(VendorSessionRow {
                        profile_name: self.profile_name.clone(),
                        chat_id,
                        backend_id: session.active_backend_id.clone(),
                        vendor_session_id: sid.to_string(),
                        cwd: ws,
                        load_may_fail: false,
                        created_at: now,
                        last_used_at: now,
                    })
                    .await;
                let _ = tg
                    .send_message(chat_id, &format!("Attached to session `{sid}`."), true, None)
                    .await;
                true
            }
            "/backend" => {
                let Ok(mut session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                if arg.is_empty() {
                    let mut list = vec![self.profile_cfg.primary_backend.clone()];
                    list.extend(self.profile_cfg.fallback_backends.clone());
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!(
                                "Active backend: `{}`\nConfigured chain: `{}`\nSwitch with `/backend <id>` or `/backend auto`.",
                                session.active_backend_id,
                                list.join(" -> ")
                            ),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let chosen = if arg.eq_ignore_ascii_case("auto") {
                    self.profile_cfg.primary_backend.clone()
                } else {
                    if !self.backends.contains_key(arg) {
                        let _ = tg
                            .send_message(chat_id, &format!("Unknown backend `{arg}`."), true, None)
                            .await;
                        return true;
                    }
                    arg.to_string()
                };
                session.active_backend_id = chosen.clone();
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session).await;
                let _ = tg
                    .send_message(chat_id, &format!("Backend set to `{chosen}`."), true, None)
                    .await;
                true
            }
            "/model" => {
                let Ok(mut session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                if arg.is_empty() {
                    let cur = session
                        .model_override
                        .as_deref()
                        .unwrap_or("(backend default)");
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!("Current model: `{cur}`\nExamples: `gemini-4-neon`, `gemini-4-hydrogen`, `claude-sonnet-5-5`, `claude-opus-5-5`, or `default`."),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                session.model_override = if arg.eq_ignore_ascii_case("default") {
                    None
                } else {
                    Some(arg.to_string())
                };
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                let _ = tg
                    .send_message(
                        chat_id,
                        &format!(
                            "Model set to `{}`.",
                            session.model_override.as_deref().unwrap_or("(backend default)")
                        ),
                        true,
                        None,
                    )
                    .await;
                true
            }
            "/effort" => {
                let Ok(mut session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                if arg.is_empty() {
                    let cur = session
                        .effort_override
                        .as_deref()
                        .unwrap_or("(backend default)");
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!("Current effort: `{cur}`\nOptions: `low`, `medium`, `high`, `xhigh`, or `default`."),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let lower = arg.to_ascii_lowercase();
                if !matches!(lower.as_str(), "low" | "medium" | "high" | "xhigh" | "default") {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Invalid effort. Choose: `low`, `medium`, `high`, `xhigh`, or `default`.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                session.effort_override = if lower == "default" { None } else { Some(lower) };
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                let _ = tg
                    .send_message(
                        chat_id,
                        &format!(
                            "Thinking level set to `{}`.",
                            session.effort_override.as_deref().unwrap_or("(backend default)")
                        ),
                        true,
                        None,
                    )
                    .await;
                true
            }
            "/mode" => {
                if self.profile_cfg.policy_locked {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Approval policy is locked (`policy_locked = true`) for this profile.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let Ok(mut session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                if arg.is_empty() {
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!(
                                "Current approval policy: `{:?}`\nOptions: `interactive`, `auto`, `deny`, or `default`.",
                                self.effective_policy(&session)
                            ),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let lower = arg.to_ascii_lowercase();
                if !matches!(lower.as_str(), "interactive" | "auto" | "deny" | "default") {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Invalid mode. Choose `interactive`, `auto`, `deny`, or `default`.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                session.approval_policy_override = if lower == "default" { None } else { Some(lower) };
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                let _ = tg
                    .send_message(
                        chat_id,
                        &format!("Approval policy set to `{:?}`.", self.effective_policy(&session)),
                        true,
                        None,
                    )
                    .await;
                true
            }
            "/workspace" => {
                let Ok(mut session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                if arg.is_empty() {
                    let ws = self
                        .effective_workspace(&session)
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|_| self.profile_cfg.workspace.clone());
                    let _ = tg
                        .send_message(
                            chat_id,
                            &format!("Current workspace: `{ws}`\nSet with `/workspace <path>` or `/workspace default`."),
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                if arg.eq_ignore_ascii_case("default") {
                    session.workspace = None;
                } else {
                    match self
                        .config
                        .validate_workspace_switch(&self.profile_cfg, std::path::Path::new(arg))
                    {
                        Ok(canon) => session.workspace = Some(canon.display().to_string()),
                        Err(err) => {
                            let _ = tg
                                .send_message(chat_id, &format!("Rejected workspace: `{err}`"), true, None)
                                .await;
                            return true;
                        }
                    }
                }
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                // Changing workspace forces a fresh session (P1-12)
                let _ = self
                    .db
                    .delete_all_vendor_sessions_for_chat(self.profile_name.clone(), chat_id)
                    .await;
                let ws = self
                    .effective_workspace(&session)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| self.profile_cfg.workspace.clone());
                let _ = tg
                    .send_message(
                        chat_id,
                        &format!("Workspace set to `{ws}` (started fresh session)."),
                        true,
                        None,
                    )
                    .await;
                true
            }
            _ => false,
        }
    }

    async fn cancel_active_turn(&self, chat_id: i64) -> String {
        self.cancel_turn_by_key(&TurnKey::Interactive(chat_id)).await
    }

    pub async fn cancel_turn_by_key(&self, key: &TurnKey) -> String {
        let maybe_turn = {
            let guard = self.active_turns.lock().await;
            guard.get(key).map(|t| {
                (
                    t.chat_id,
                    t.turn_id,
                    t.session.clone(),
                    t.backend_id.clone(),
                    t.pending_perm_messages.clone(),
                )
            })
        };
        let Some((chat_id, captured_turn_id, session, backend_id, perm_msgs)) = maybe_turn else {
            return "No active turn to cancel.".to_string();
        };

        // Mark pending Telegram permission prompts as cancelled
        for (tok, msg_id) in perm_msgs {
            let _ = self
                .db
                .force_resolve_permission(tok.clone(), "cancelled_by_user".to_string())
                .await;
            self.live_perms.lock().await.remove(&tok);
            if let Some(ref tg) = self.tg {
                let _ = tg
                    .edit_message(chat_id, msg_id, "🚫 Cancelled by `/cancel`.", true, true)
                    .await;
            }
        }

        // Verify turn_id didn't advance before cancelling backend (P0-7)
        let still_same = self
            .active_turns
            .lock()
            .await
            .get(key)
            .map(|t| t.turn_id == captured_turn_id)
            .unwrap_or(false);
        if !still_same {
            return "Turn already completed.".to_string();
        }

        if let Some(backend) = self.backends.get(&backend_id) {
            match backend.cancel(&session).await {
                Ok(true) => "Cancelled the running turn.".to_string(),
                Ok(false) => "Turn already finished.".to_string(),
                Err(err) => format!("Cancel error: {err}"),
            }
        } else {
            "Backend not found.".to_string()
        }
    }

    /// Handle Telegram inline button callback queries immediately (P1-2: answerCallbackQuery first, then atomic CAS).
    pub async fn handle_callback_query(self: &Arc<Self>, update_id: i64, cb: TgCallbackQuery) {
        let Some(ref tg) = self.tg else {
            return;
        };
        if !is_authorized_callback(&cb, &self.config.allowed_users) {
            warn!(from_id = cb.from.id, "dropping unauthorized callback_query");
            return;
        }
        {
            let mut seen = self.seen_callback_updates.lock().await;
            if !seen.insert(update_id) {
                return;
            }
            if seen.len() > 2048 {
                seen.clear();
            }
        }

        let Some(data) = cb.data.as_deref() else {
            tg.answer_callback_query(&cb.id, Some("Invalid button")).await;
            return;
        };
        let Some(ref msg) = cb.message else {
            tg.answer_callback_query(&cb.id, Some("Missing message context")).await;
            return;
        };
        let chat_id = msg.chat.id;

        if let Some((target_chat_id, action)) = decode_busy_callback_data(data) {
            if target_chat_id != chat_id {
                tg.answer_callback_query(&cb.id, Some("Chat mismatch")).await;
                return;
            }
            match action {
                "bg" => {
                    tg.answer_callback_query(&cb.id, Some("Moving to background")).await;
                    let popped = {
                        let mut map = self.chat_queues.lock().await;
                        map.get_mut(&chat_id).and_then(|s| s.pending.take())
                    };
                    let Some(pending) = popped else {
                        let _ = tg
                            .edit_message(
                                chat_id,
                                msg.message_id,
                                "⏱ Queued message already started or cleared.",
                                false,
                                true,
                            )
                            .await;
                        return;
                    };
                    match self
                        .jobs
                        .submit(DelegateRequest {
                            profile_name: self.profile_name.clone(),
                            prompt: pending.text,
                            attachments: pending.attachments,
                            chat_id,
                            workspace: None,
                            backend_override: None,
                            notify: true,
                            origin: "telegram".to_string(),
                        })
                        .await
                    {
                        Ok(accepted) => {
                            let _ = tg
                                .edit_message(
                                    chat_id,
                                    msg.message_id,
                                    &format!(
                                        "🚀 Moved to background job `{}` ({}).\nUse `/jobs` to inspect or `/cancel {}` to abort.",
                                        accepted.job_id, accepted.status, accepted.job_id
                                    ),
                                    true,
                                    true,
                                )
                                .await;
                        }
                        Err(err) => {
                            let _ = tg
                                .edit_message(
                                    chat_id,
                                    msg.message_id,
                                    &format!("⚠️ Failed to move to background: `{err}`"),
                                    true,
                                    true,
                                )
                                .await;
                        }
                    }
                }
                "cancel" => {
                    tg.answer_callback_query(&cb.id, Some("Cancelling current turn")).await;
                    let _ = tg
                        .edit_message(
                            chat_id,
                            msg.message_id,
                            "🚫 Cancelling current turn — your queued message will run next.",
                            false,
                            true,
                        )
                        .await;
                    let _ = self.cancel_active_turn(chat_id).await;
                }
                _ => {
                    tg.answer_callback_query(&cb.id, Some("Unknown action")).await;
                }
            }
            return;
        }

        let Some((token, opt_idx)) = decode_callback_data(data) else {
            tg.answer_callback_query(&cb.id, Some("Unknown action")).await;
            return;
        };

        // Answer spinner immediately so iPhone doesn't double-tap (P1-2)
        tg.answer_callback_query(&cb.id, Some("Recorded")).await;

        let live = self.live_perms.lock().await.get(&token).cloned();
        let Some(entry) = live else {
            let _ = tg
                .edit_message(chat_id, msg.message_id, "⏱ Already handled or expired.", false, true)
                .await;
            return;
        };
        let Some(chosen) = entry.options.get(opt_idx) else {
            warn!(token, opt_idx, "callback option index out of bounds");
            return;
        };

        let won = self
            .db
            .resolve_permission_cas(
                token.clone(),
                tg.bot_id().to_string(),
                chat_id,
                chosen.option_id.clone(),
            )
            .await
            .ok()
            .flatten();

        let Some(row) = won else {
            return;
        };

        self.live_perms.lock().await.remove(&token);
        let req_id = match RequestId::from_canonical_json(&row.vendor_request_id) {
            Ok(id) => id,
            Err(err) => {
                error!(token, error = %err, "corrupt vendor_request_id in pending_permissions");
                return;
            }
        };

        if let Some(backend) = self.backends.get(&entry.backend_id) {
            if let Err(err) = backend
                .respond_permission(
                    &entry.session,
                    row.process_epoch,
                    &req_id,
                    PermissionDecision::Selected {
                        option_id: chosen.option_id.clone(),
                    },
                )
                .await
            {
                warn!(token, error = %err, "failed delivering permission decision to backend");
            }
        }

        let _ = record_audit(
            &self.db,
            &token,
            &self.profile_name,
            chat_id,
            &entry.tool_name,
            &entry.tool_kind,
            &entry.raw_input,
            &chosen.option_id,
            &format!("telegram:{}", cb.from.id),
        )
        .await;

        let icon = if chosen.kind.contains("reject") { "❌" } else { "✅" };
        let summary = format!(
            "{icon} <b>{}</b> — <code>{}</code>",
            crate::approval::escape_html(&chosen.name),
            crate::approval::escape_html(&entry.tool_name),
        );
        let _ = tg
            .edit_raw_html(chat_id, entry.message_id, &summary, true)
            .await;
    }

    async fn extract_prompt(&self, msg: &TgMessage, workspace: &Path) -> Result<Option<PromptInput>> {
        let Some(ref tg) = self.tg else {
            return Ok(None);
        };
        let mut text = msg
            .text
            .as_deref()
            .or(msg.caption.as_deref())
            .unwrap_or("")
            .trim()
            .to_string();
        let mut attachments = Vec::new();
        let inbox = workspace.join(".inbox");

        if let Some(ref photos) = msg.photo {
            if let Some(largest) = photos.last() {
                let saved = tg
                    .download_attachment(&largest.file_id, &inbox, "photo")
                    .await?;
                attachments.push(saved);
            }
        }
        if let Some(ref doc) = msg.document {
            let name = doc.file_name.as_deref().unwrap_or("document");
            let saved = tg
                .download_attachment(&doc.file_id, &inbox, name)
                .await?;
            attachments.push(saved);
        }
        if let Some(ref voice) = msg.voice {
            let saved = tg
                .download_attachment(&voice.file_id, &inbox, "voice.ogg")
                .await?;
            attachments.push(saved);
            if text.is_empty() {
                text = "I sent a voice message saved at the attached path. Please listen/transcribe and respond.".to_string();
            }
        }

        if text.is_empty() && attachments.is_empty() {
            return Ok(None);
        }
        Ok(Some(PromptInput { text, attachments }))
    }

    async fn select_candidate_backends(
        &self,
        origin: &str,
        preferred: &str,
        allow_failover: bool,
    ) -> Vec<String> {
        let mut raw_order = vec![preferred.to_string()];
        if allow_failover {
            if self.profile_cfg.primary_backend != preferred {
                raw_order.push(self.profile_cfg.primary_backend.clone());
            }
            for fb in &self.profile_cfg.fallback_backends {
                if !raw_order.contains(fb) {
                    raw_order.push(fb.clone());
                }
            }
        }

        let mut eligible = Vec::new();
        for bid in raw_order {
            let Some(bcfg) = self.config.raw.backends.get(&bid) else {
                continue;
            };
            if !self.backends.contains_key(&bid) {
                continue;
            }
            let origin_ok = if origin == "delegate" {
                bcfg.allowed_origins
                    .iter()
                    .any(|o| o == "delegate" || o == "trigger")
            } else {
                bcfg.allowed_origins.iter().any(|o| o == origin)
            };
            if !origin_ok {
                continue;
            }
            if self
                .db
                .is_backend_in_cooldown(bid.clone())
                .await
                .ok()
                .flatten()
                .is_some()
            {
                continue;
            }
            eligible.push(bid);
        }
        eligible
    }

    pub async fn handle_trigger(self: &Arc<Self>, req: TriggerRequest) -> Result<Option<String>> {
        let is_isolated = req.target == "isolated";
        let default_chat_id = self
            .profile_cfg
            .telegram
            .as_ref()
            .and_then(|t| t.default_chat_id);

        if !is_isolated && default_chat_id.is_none() {
            anyhow::bail!(
                "profile '{}' has no telegram.default_chat_id for active_chat trigger delivery",
                self.profile_name
            );
        }
        let chat_id = default_chat_id.unwrap_or(0);

        let lock = self.chat_lock(chat_id).await;
        let _guard = if !is_isolated {
            Some(lock.lock().await)
        } else {
            None
        };

        let session_row = self.load_or_default_session(chat_id).await?;
        let workspace = self.effective_workspace(&session_row)?;
        let prompt_input = PromptInput {
            text: req.prompt,
            attachments: Vec::new(),
        };
        let origin = if req.source.starts_with("kanban:") {
            "kanban"
        } else {
            "trigger"
        };

        let (turn_key, process_key, close_on_finish) = if is_isolated {
            let suffix = &uuid::Uuid::new_v4().simple().to_string()[..8];
            let key_id = format!("trig-{suffix}");
            (
                TurnKey::Job(key_id.clone()),
                Some(format!("{}::job:{key_id}", self.profile_name)),
                true,
            )
        } else {
            (TurnKey::Interactive(chat_id), None, false)
        };

        let run_outcome = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id,
                    reply_to: None,
                    origin: origin.to_string(),
                    turn_key,
                    process_key,
                    preferred_backend: None,
                    persist_session: !is_isolated,
                    allow_failover: req.allow_failover,
                    allow_fresh_on_load_fail: req.allow_fresh,
                    stream_to_telegram: false,
                    send_final_reply_to_telegram: false,
                    send_typing: false,
                    close_session_on_finish: close_on_finish,
                    job_id: None,
                    allow_mode_override: false,
                },
                prompt_input,
                &session_row,
                &workspace,
            )
            .await?;
        let output = run_outcome.output;

        let Some(reply_text) = output else {
            return Ok(None);
        };
        if req.suppress_no_reply && is_no_reply(&reply_text) {
            info!(profile = %self.profile_name, source = %req.source, "suppressed NO_REPLY trigger output");
            return Ok(None);
        }

        if let (Some(ref tg), Some(cid)) = (&self.tg, default_chat_id) {
            if req.respect_quiet_hours {
                if let Some(deliver_after) = quiet_hours_defer_until(
                    &self.config.raw.hub.timezone,
                    &self.config.raw.hub.quiet_hours_start,
                    &self.config.raw.hub.quiet_hours_end,
                    chrono::Utc::now(),
                ) {
                    info!(profile = %self.profile_name, deliver_after, "deferring trigger output for quiet hours");
                    self.db
                        .enqueue_deferred_notification(
                            self.profile_name.clone(),
                            cid,
                            reply_text.clone(),
                            deliver_after,
                        )
                        .await?;
                    return Ok(Some(reply_text));
                }
            }

            tg.send_long_message(cid, &reply_text, None, None).await?;
        }
        Ok(Some(reply_text))
    }

    pub async fn execute_background_job(
        self: &Arc<Self>,
        job_id: &str,
        chat_id: i64,
        origin: &str,
        backend_id: &str,
        workspace: &Path,
        prompt_input: PromptInput,
    ) -> Result<BackgroundJobRunResult> {
        let session_row = self.load_or_default_session(chat_id).await?;
        let ws_buf = workspace.to_path_buf();
        let allow_mode_override = origin == "telegram";
        self.execute_turn_with_failover(
            TurnOptions {
                chat_id,
                reply_to: None,
                origin: origin.to_string(),
                turn_key: TurnKey::Job(job_id.to_string()),
                process_key: Some(format!("{}::job:{job_id}", self.profile_name)),
                preferred_backend: Some(backend_id.to_string()),
                persist_session: false,
                allow_failover: true,
                allow_fresh_on_load_fail: true,
                stream_to_telegram: false,
                send_final_reply_to_telegram: false,
                send_typing: false,
                close_session_on_finish: true,
                job_id: Some(job_id.to_string()),
                allow_mode_override,
            },
            prompt_input,
            &session_row,
            &ws_buf,
        )
        .await
    }

    async fn process_user_prompt(self: &Arc<Self>, msg: TgMessage) -> Result<()> {
        let Some(ref tg) = self.tg else {
            return Ok(());
        };
        let chat_id = msg.chat.id;
        let reply_to = Some(msg.message_id);

        let session_row = self.load_or_default_session(chat_id).await?;
        let workspace = self.effective_workspace(&session_row)?;
        let Some(prompt_input) = self.extract_prompt(&msg, &workspace).await? else {
            return Ok(());
        };

        // Atomically claim the chat turn slot or coalesce into PendingPrompt when busy.
        let (run_prompt, send_busy_notice) = {
            let mut map = self.chat_queues.lock().await;
            let entry = map.entry(chat_id).or_default();
            if entry.running {
                let is_first = match entry.pending.as_mut() {
                    Some(existing) => {
                        if !prompt_input.text.is_empty() {
                            if !existing.text.is_empty() {
                                existing.text.push_str("\n\n");
                            }
                            existing.text.push_str(&prompt_input.text);
                        }
                        existing.attachments.extend(prompt_input.attachments);
                        existing.last_message_id = msg.message_id;
                        existing.prompt_count += 1;
                        false
                    }
                    None => {
                        entry.pending = Some(PendingPrompt {
                            text: prompt_input.text,
                            attachments: prompt_input.attachments,
                            last_message_id: msg.message_id,
                            busy_notice_msg_id: None,
                            prompt_count: 1,
                        });
                        true
                    }
                };
                (None, is_first)
            } else {
                entry.running = true;
                (Some(prompt_input), false)
            }
        };

        let Some(first_prompt) = run_prompt else {
            if send_busy_notice {
                let buttons = vec![
                    InlineButton {
                        text: "🚀 Run in background".to_string(),
                        callback_data: format!("busy:{chat_id}:bg"),
                    },
                    InlineButton {
                        text: "🚫 Cancel current & run now".to_string(),
                        callback_data: format!("busy:{chat_id}:cancel"),
                    },
                ];
                let html = "⏳ <b>Queued</b> — waiting for the current turn to finish.\nSend more messages to append, or choose an action:";
                if let Ok(sent) = tg.send_html_with_keyboard(chat_id, html, &buttons, None).await {
                    let mut map = self.chat_queues.lock().await;
                    if let Some(pending) = map.get_mut(&chat_id).and_then(|s| s.pending.as_mut()) {
                        pending.busy_notice_msg_id = Some(sent.message_id);
                    }
                }
            }
            return Ok(());
        };

        self.run_interactive_drain_loop(chat_id, first_prompt, reply_to)
            .await;
        Ok(())
    }

    async fn run_interactive_drain_loop(
        self: &Arc<Self>,
        chat_id: i64,
        first_prompt: PromptInput,
        first_reply_to: Option<i64>,
    ) {
        let mut current = (first_prompt, first_reply_to);
        loop {
            if let Err(err) = self
                .run_single_interactive_turn(chat_id, current.0, current.1)
                .await
            {
                error!(profile = %self.profile_name, chat_id, error = %err, "prompt turn failed");
                if let Some(ref tg) = self.tg {
                    let _ = tg
                        .send_message(chat_id, &format!("⚠️ Turn error: `{err}`"), true, None)
                        .await;
                }
            }

            let next = {
                let mut map = self.chat_queues.lock().await;
                let entry = map.entry(chat_id).or_default();
                if let Some(p) = entry.pending.take() {
                    Some(p)
                } else {
                    entry.running = false;
                    None
                }
            };

            match next {
                Some(p) => {
                    if let (Some(ref tg), Some(mid)) = (&self.tg, p.busy_notice_msg_id) {
                        let _ = tg
                            .edit_message(chat_id, mid, "▶️ Starting queued message…", false, true)
                            .await;
                    }
                    current = (
                        PromptInput {
                            text: p.text,
                            attachments: p.attachments,
                        },
                        Some(p.last_message_id),
                    );
                }
                None => break,
            }
        }
    }

    async fn run_single_interactive_turn(
        self: &Arc<Self>,
        chat_id: i64,
        mut prompt_input: PromptInput,
        reply_to: Option<i64>,
    ) -> Result<()> {
        let lock = self.chat_lock(chat_id).await;
        let _guard = lock.lock().await;

        let mut session_row = self.load_or_default_session(chat_id).await?;
        let now = unix_now();
        if self.profile_cfg.idle_reset_minutes > 0
            && (now - session_row.last_activity_at)
                > (self.profile_cfg.idle_reset_minutes as i64 * 60)
        {
            info!(profile = %self.profile_name, chat_id, "idle_reset_minutes exceeded; starting fresh session");
            let _ = self
                .db
                .delete_all_vendor_sessions_for_chat(self.profile_name.clone(), chat_id)
                .await;
        }

        let workspace = self.effective_workspace(&session_row)?;

        // Context bridge: atomically prepend strictly factual user-voice data lines for any
        // newly completed background jobs for this (profile, chat_id).
        if let Ok(completed_jobs) = self
            .db
            .take_uninjected_completed_jobs(self.profile_name.clone(), chat_id)
            .await
        {
            if !completed_jobs.is_empty() {
                let prefix = format_context_bridge_lines(&completed_jobs);
                prompt_input.text = format!("{prefix}\n{}", prompt_input.text);
            }
        }

        session_row.last_activity_at = now;
        self.db.upsert_session(session_row.clone()).await?;

        let stream_edits = self
            .profile_cfg
            .telegram
            .as_ref()
            .map(|t| t.stream_edits)
            .unwrap_or(true);

        let _ = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id,
                    reply_to,
                    origin: "telegram".to_string(),
                    turn_key: TurnKey::Interactive(chat_id),
                    process_key: None,
                    preferred_backend: None,
                    persist_session: true,
                    allow_failover: true,
                    allow_fresh_on_load_fail: true,
                    stream_to_telegram: stream_edits,
                    send_final_reply_to_telegram: true,
                    send_typing: true,
                    close_session_on_finish: false,
                    job_id: None,
                    allow_mode_override: true,
                },
                prompt_input,
                &session_row,
                &workspace,
            )
            .await?;
        Ok(())
    }

    async fn execute_turn_with_failover(
        self: &Arc<Self>,
        opts: TurnOptions,
        prompt_input: PromptInput,
        session_row: &SessionRow,
        workspace: &Path,
    ) -> Result<BackgroundJobRunResult> {
        let chat_id = opts.chat_id;
        let reply_to = opts.reply_to;
        let preferred_backend = opts
            .preferred_backend
            .as_deref()
            .unwrap_or(&session_row.active_backend_id);
        let candidates = self
            .select_candidate_backends(&opts.origin, preferred_backend, opts.allow_failover)
            .await;
        if candidates.is_empty() {
            let msg = format!(
                "⚠️ All eligible backends for `{}` (origin `{}`) are currently in cooldown or disallowed.",
                self.profile_name, opts.origin
            );
            if opts.send_final_reply_to_telegram {
                if let Some(ref tg) = self.tg {
                    let _ = tg.send_message(chat_id, &msg, true, reply_to).await;
                }
            }
            return Ok(BackgroundJobRunResult {
                output: Some(msg),
                timed_out: false,
                cancelled: false,
                failed: true,
                backend_id: preferred_backend.to_string(),
            });
        }

        for (idx, backend_id) in candidates.iter().enumerate() {
            let backend = self
                .backends
                .get(backend_id)
                .cloned()
                .with_context(|| format!("unknown backend '{backend_id}'"))?;
            let backend_cfg = self
                .config
                .raw
                .backends
                .get(backend_id)
                .with_context(|| format!("missing backend config '{backend_id}'"))?;

            let existing_vs = if opts.persist_session {
                self.db
                    .get_vendor_session(self.profile_name.clone(), chat_id, backend_id.clone())
                    .await?
            } else {
                None
            };

            let resume_id = existing_vs.as_ref().map(|v| v.vendor_session_id.as_str());
            let env = self.config.build_child_env(&self.profile_cfg, backend_cfg)?;
            let acp_args = resolve_managed_plan(
                &self.config,
                &self.profile_name,
                &self.profile_cfg,
                backend_id,
                backend_cfg,
                None,
                None,
            )?
            .map(|plan| plan.build_effective_args(&backend_cfg.args));
            let overrides = SessionOverrides {
                model: session_row.model_override.clone(),
                thought_level: session_row.effort_override.clone(),
                mode: None,
                run_as_user: self.profile_cfg.run_as_user.clone(),
                acp_args,
                process_key: opts.process_key.clone(),
            };

            if let Err(err) = ensure_agent_doc_symlinks(workspace) {
                debug!(
                    profile = %self.profile_name,
                    workspace = %workspace.display(),
                    error = %err,
                    "skipping agent doc symlink sync"
                );
            }

            let handle = backend
                .open_session(&self.profile_name, workspace, resume_id, &overrides, &env)
                .await?;

            // P0-8: explicit notice on failed load; reject active_chat trigger unless allow_fresh=true
            if resume_id.is_some() && !handle.resumed {
                if !opts.allow_fresh_on_load_fail {
                    anyhow::bail!(
                        "active_chat trigger aborted: previous session could not be restored and allow_fresh=false"
                    );
                }
                if opts.send_final_reply_to_telegram {
                    if let Some(ref tg) = self.tg {
                        let _ = tg
                            .send_message(
                                chat_id,
                                "⚠️ Previous session could not be restored; started a fresh session.",
                                false,
                                None,
                            )
                            .await;
                    }
                }
            }

            let now = unix_now();
            if opts.persist_session {
                self.db
                    .upsert_vendor_session(VendorSessionRow {
                        profile_name: self.profile_name.clone(),
                        chat_id,
                        backend_id: backend_id.clone(),
                        vendor_session_id: handle.vendor_session_id.clone(),
                        cwd: workspace.display().to_string(),
                        load_may_fail: false,
                        created_at: existing_vs.map(|v| v.created_at).unwrap_or(now),
                        last_used_at: now,
                    })
                    .await?;

                // Layer 2: attach unsolicited idle observer for persistent interactive sessions.
                self.ensure_idle_observer(
                    chat_id,
                    &handle,
                    &backend,
                    backend_id,
                    backend_cfg,
                    workspace,
                )
                .await;
            }

            let turn_id = self.turn_seq.fetch_add(1, Ordering::SeqCst);
            self.active_turns.lock().await.insert(
                opts.turn_key.clone(),
                ActiveTurnMeta {
                    chat_id,
                    turn_id,
                    session: handle.clone(),
                    backend_id: backend_id.clone(),
                    pending_perm_messages: Vec::new(),
                },
            );

            let (view_tx, view_rx) = watch::channel(TurnView::default());
            let (control_tx, mut control_rx) = mpsc::unbounded_channel::<ControlEvent>();

            let typing_handle = if opts.send_typing {
                self.tg.as_ref().map(|tg| {
                    let tg_typing = Arc::clone(tg);
                    tokio::spawn(async move {
                        loop {
                            tg_typing.send_chat_action(chat_id, "typing").await;
                            tokio::time::sleep(Duration::from_secs(4)).await;
                        }
                    })
                })
            } else {
                None
            };

            let edit_interval = Duration::from_millis(
                self.profile_cfg
                    .telegram
                    .as_ref()
                    .map(|t| t.edit_interval_ms)
                    .unwrap_or(1800)
                    .max(1200),
            );
            let placeholder_id: Arc<Mutex<Option<i64>>> = Arc::new(Mutex::new(None));
            let stream_handle = if opts.stream_to_telegram {
                self.tg.as_ref().map(|tg| {
                    let tg_stream = Arc::clone(tg);
                    let ph_stream = Arc::clone(&placeholder_id);
                    tokio::spawn(async move {
                        let mut rx = view_rx;
                        let mut last_sent = String::new();
                        let mut last_edit = Instant::now() - edit_interval;
                        while rx.changed().await.is_ok() {
                            let elapsed = last_edit.elapsed();
                            if elapsed < edit_interval {
                                tokio::time::sleep(edit_interval - elapsed).await;
                            }
                            let snap = rx.borrow().clone();
                            let preview = if !snap.text.trim().is_empty() {
                                truncate_streaming_preview(&snap.text, TELEGRAM_MAX_MESSAGE_CHARS)
                            } else if let Some(ref tool) = snap.active_tool {
                                format!("⏳ {tool}…")
                            } else {
                                continue;
                            };
                            if preview == last_sent {
                                continue;
                            }
                            let mut ph = ph_stream.lock().await;
                            if let Some(mid) = *ph {
                                if tg_stream
                                    .edit_message(chat_id, mid, &preview, true, false)
                                    .await
                                    .is_ok()
                                {
                                    last_sent = preview;
                                    last_edit = Instant::now();
                                }
                            } else if let Ok(sent) =
                                tg_stream.send_message(chat_id, &preview, true, reply_to).await
                            {
                                *ph = Some(sent.message_id);
                                last_sent = preview;
                                last_edit = Instant::now();
                            }
                        }
                    })
                })
            } else {
                None
            };

            let mut attempt_input = prompt_input.clone();
            if idx > 0 {
                attempt_input.text = format!(
                    "[Fallback from {} due to quota cooldown; read STATE.md / daily note if needed]\n\n{}",
                    candidates[idx - 1],
                    attempt_input.text
                );
            }

            let backend_run = Arc::clone(&backend);
            let handle_run = handle.clone();
            let prompt_task = tokio::spawn(async move {
                backend_run
                    .prompt(&handle_run, attempt_input, TurnSink { view_tx, control_tx })
                    .await
            });

            let timeout_dur = Duration::from_secs(self.profile_cfg.turn_timeout_secs.max(1));
            let timeout_sleep = tokio::time::sleep(timeout_dur);
            tokio::pin!(timeout_sleep);

            // Triggers & HTTP delegate never relax approval policy via `/mode` override (P1-4)
            let policy = if opts.allow_mode_override {
                self.effective_policy(session_row)
            } else {
                self.profile_cfg.approval_policy
            };

            let mut tool_seen = false;
            let mut rate_limited: Option<(u64, String)> = None;
            let mut final_output: Option<String> = None;
            let mut timed_out = false;
            let mut cancelled = false;
            let mut failed = false;

            loop {
                tokio::select! {
                    _ = &mut timeout_sleep => {
                        warn!(
                            profile = %self.profile_name,
                            chat_id,
                            turn_id,
                            turn_key = ?opts.turn_key,
                            "turn exceeded turn_timeout_secs; cancelling strictly its own TurnKey"
                        );
                        let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                        timed_out = true;
                        final_output = Some(format!(
                            "⏱ Turn timed out after {}s and was cancelled.",
                            self.profile_cfg.turn_timeout_secs
                        ));
                        break;
                    }
                    maybe_ev = control_rx.recv() => {
                        let Some(ev) = maybe_ev else {
                            break;
                        };
                        match ev {
                            ControlEvent::ToolActivitySeen => {
                                tool_seen = true;
                            }
                            ControlEvent::PermissionRequest {
                                process_epoch,
                                request_id,
                                tool_name,
                                tool_kind,
                                title,
                                raw_input,
                                locations,
                                options,
                            } => {
                                tool_seen = true;
                                self.handle_permission_request(
                                    chat_id,
                                    reply_to,
                                    turn_id,
                                    Some(&opts.turn_key),
                                    opts.job_id.as_deref(),
                                    policy,
                                    &backend,
                                    backend_id,
                                    backend_cfg,
                                    &handle,
                                    workspace,
                                    process_epoch,
                                    request_id,
                                    tool_name,
                                    tool_kind,
                                    title,
                                    raw_input,
                                    locations,
                                    options,
                                )
                                .await;
                            }
                            ControlEvent::TurnComplete { final_text, stop_reason, .. } => {
                                if stop_reason == StopReason::Cancelled {
                                    cancelled = true;
                                }
                                let body = if final_text.trim().is_empty() && stop_reason == StopReason::Cancelled {
                                    "🚫 Turn cancelled.".to_string()
                                } else if final_text.trim().is_empty() {
                                    "(no text response)".to_string()
                                } else {
                                    final_text
                                };
                                final_output = Some(body);
                                break;
                            }
                            ControlEvent::RateLimited { retry_after_secs, message } => {
                                let secs = retry_after_secs.unwrap_or(backend_cfg.cooldown_secs_on_rate_limit);
                                rate_limited = Some((secs, message));
                                break;
                            }
                            ControlEvent::FatalError { message } => {
                                failed = true;
                                final_output = Some(format!("⚠️ Backend `{backend_id}` error: `{message}`"));
                                break;
                            }
                        }
                    }
                }
            }

            let _ = prompt_task.await;
            if let Some(h) = typing_handle {
                h.abort();
            }
            if let Some(h) = stream_handle {
                h.abort();
            }
            self.active_turns.lock().await.remove(&opts.turn_key);

            if opts.close_session_on_finish {
                if let Err(err) = backend.close_session(&handle).await {
                    debug!(
                        profile = %self.profile_name,
                        backend = %backend_id,
                        process_key = %handle.process_key,
                        error = %err,
                        "best-effort close_session error"
                    );
                }
            }

            if let Some((cooldown_secs, rl_msg)) = rate_limited {
                let _ = self
                    .db
                    .set_backend_cooldown(backend_id.clone(), rl_msg.clone(), cooldown_secs)
                    .await;

                // Zero-side-effect failover rule (P1-8): retry ONLY if zero tool/permission events occurred!
                if !tool_seen && opts.allow_failover && idx + 1 < candidates.len() {
                    let next_bid = &candidates[idx + 1];
                    warn!(from = %backend_id, to = %next_bid, "failing over to next backend after zero-side-effect rate limit");
                    if opts.send_final_reply_to_telegram {
                        if let Some(ref tg) = self.tg {
                            let _ = tg
                                .send_message(
                                    chat_id,
                                    &format!("⚠️ `{backend_id}` hit quota limit; failing over to `{next_bid}`."),
                                    true,
                                    None,
                                )
                                .await;
                        }
                    }
                    continue;
                }

                let notice = if tool_seen {
                    format!(
                        "⚠️ `{backend_id}` hit quota limit after tool activity started (`{rl_msg}`). Not auto-retrying to prevent duplicate side effects."
                    )
                } else {
                    format!("⚠️ `{backend_id}` hit quota limit (`{rl_msg}`) and no fallback backend is available.")
                };
                if opts.send_final_reply_to_telegram {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        tg.send_long_message(chat_id, &notice, ph_id, reply_to)
                            .await?;
                    }
                }
                return Ok(BackgroundJobRunResult {
                    output: Some(notice),
                    timed_out: false,
                    cancelled: false,
                    failed: true,
                    backend_id: backend_id.clone(),
                });
            }

            if let Some(reply_text) = final_output {
                if opts.send_final_reply_to_telegram {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        tg.send_long_message(chat_id, &reply_text, ph_id, reply_to)
                            .await?;
                    }
                }
                return Ok(BackgroundJobRunResult {
                    output: Some(reply_text),
                    timed_out,
                    cancelled,
                    failed,
                    backend_id: backend_id.clone(),
                });
            }
            return Ok(BackgroundJobRunResult {
                output: None,
                timed_out,
                cancelled,
                failed,
                backend_id: backend_id.clone(),
            });
        }

        Ok(BackgroundJobRunResult {
            output: None,
            timed_out: false,
            cancelled: false,
            failed: true,
            backend_id: preferred_backend.to_string(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_permission_request(
        self: &Arc<Self>,
        chat_id: i64,
        reply_to: Option<i64>,
        turn_id: i64,
        turn_key: Option<&TurnKey>,
        job_id: Option<&str>,
        policy: ApprovalPolicy,
        backend: &Arc<dyn AgentBackend>,
        backend_id: &str,
        backend_cfg: &BackendConfig,
        handle: &SessionHandle,
        workspace: &Path,
        process_epoch: u64,
        request_id: RequestId,
        tool_name: String,
        tool_kind: String,
        title: String,
        raw_input: serde_json::Value,
        locations: Vec<PathBuf>,
        options: Vec<PermissionOption>,
    ) {
        let resolution = evaluate_policy(
            policy,
            self.profile_cfg.effective_allow_always_mode(Some(backend_cfg)),
            workspace,
            &tool_name,
            &tool_kind,
            &title,
            &raw_input,
            &locations,
            &options,
        );
        match resolution {
            PolicyResolution::Immediate { decision, label } => {
                let need_cancel = matches!(decision, PermissionDecision::Cancelled);
                let _ = backend
                    .respond_permission(handle, process_epoch, &request_id, decision)
                    .await;
                if need_cancel {
                    let _ = backend.cancel(handle).await;
                }
                let _ = record_audit(
                    &self.db,
                    "auto",
                    &self.profile_name,
                    chat_id,
                    &tool_name,
                    &tool_kind,
                    &raw_input,
                    &label,
                    "policy",
                )
                .await;
            }
            PolicyResolution::PromptTelegram {
                filtered_options,
                preview_html,
            } => {
                let Some(ref tg) = self.tg else {
                    warn!(profile = %self.profile_name, tool = %tool_name, "headless profile cannot prompt Telegram; failing closed");
                    let decision = reject_or_cancel_decision(&filtered_options);
                    let need_cancel = matches!(decision, PermissionDecision::Cancelled);
                    let _ = backend
                        .respond_permission(handle, process_epoch, &request_id, decision)
                        .await;
                    if need_cancel {
                        let _ = backend.cancel(handle).await;
                    }
                    return;
                };
                let tagged_html = match job_id {
                    Some(jid) => format!("<b>[Job {}]</b> {preview_html}", escape_html(jid)),
                    None => preview_html,
                };
                let token = new_perm_token();
                let buttons: Vec<InlineButton> = filtered_options
                    .iter()
                    .enumerate()
                    .map(|(opt_i, opt)| {
                        let icon = if opt.kind.contains("reject") { "❌" } else { "✅" };
                        InlineButton {
                            text: format!("{icon} {}", opt.name),
                            callback_data: encode_callback_data(&token, opt_i),
                        }
                    })
                    .collect();

                match tg
                    .send_html_with_keyboard(chat_id, &tagged_html, &buttons, reply_to)
                    .await
                {
                    Ok(sent) => {
                        let expires_at = unix_now() + self.profile_cfg.approval_timeout_secs as i64;
                        let options_json = serde_json::to_string(&filtered_options)
                            .unwrap_or_else(|_| "[]".to_string());
                        let _ = self
                            .db
                            .insert_pending_permission(PendingPermissionRow {
                                token: token.clone(),
                                bot_id: tg.bot_id().to_string(),
                                profile_name: self.profile_name.clone(),
                                chat_id,
                                turn_id,
                                process_epoch,
                                message_id: sent.message_id,
                                vendor_request_id: request_id.to_canonical_json(),
                                options_json,
                                expires_at,
                                resolved_at: None,
                                decision: None,
                            })
                            .await;

                        self.live_perms.lock().await.insert(
                            token.clone(),
                            LivePermEntry {
                                session: handle.clone(),
                                backend_id: backend_id.to_string(),
                                tool_name: tool_name.clone(),
                                tool_kind: tool_kind.clone(),
                                raw_input: raw_input.clone(),
                                options: filtered_options.clone(),
                                message_id: sent.message_id,
                            },
                        );
                        if let Some(tk) = turn_key {
                            if let Some(meta) = self.active_turns.lock().await.get_mut(tk) {
                                meta.pending_perm_messages
                                    .push((token.clone(), sent.message_id));
                            }
                        }

                        let runner_to = Arc::clone(self);
                        let tok_to = token.clone();
                        let req_to = request_id.clone();
                        let handle_to = handle.clone();
                        let backend_to = Arc::clone(backend);
                        let timeout_secs = self.profile_cfg.approval_timeout_secs;
                        let msg_id_to = sent.message_id;
                        let options_to = filtered_options.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_secs(timeout_secs)).await;
                            if runner_to
                                .db
                                .force_resolve_permission(
                                    tok_to.clone(),
                                    "timeout_denied".to_string(),
                                )
                                .await
                                .unwrap_or(false)
                            {
                                runner_to.live_perms.lock().await.remove(&tok_to);
                                let decision = reject_or_cancel_decision(&options_to);
                                let need_cancel =
                                    matches!(decision, PermissionDecision::Cancelled);
                                let _ = backend_to
                                    .respond_permission(
                                        &handle_to,
                                        process_epoch,
                                        &req_to,
                                        decision,
                                    )
                                    .await;
                                if need_cancel {
                                    let _ = backend_to.cancel(&handle_to).await;
                                }
                                if let Some(ref tg_to) = runner_to.tg {
                                    let _ = tg_to
                                        .edit_message(
                                            chat_id,
                                            msg_id_to,
                                            "⏱ Timed out — denied.",
                                            false,
                                            true,
                                        )
                                        .await;
                                }
                            }
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "failed sending Telegram permission prompt; denying");
                        let decision = reject_or_cancel_decision(&filtered_options);
                        let need_cancel = matches!(decision, PermissionDecision::Cancelled);
                        let _ = backend
                            .respond_permission(handle, process_epoch, &request_id, decision)
                            .await;
                        if need_cancel {
                            let _ = backend.cancel(handle).await;
                        }
                    }
                }
            }
        }
    }

    /// Layer 2: register a lightweight async observer for unsolicited ACP notifications and
    /// permission requests arriving while a persistent interactive session is `Idle`.
    async fn ensure_idle_observer(
        self: &Arc<Self>,
        chat_id: i64,
        handle: &SessionHandle,
        backend: &Arc<dyn AgentBackend>,
        backend_id: &str,
        backend_cfg: &BackendConfig,
        workspace: &Path,
    ) {
        if self.tg.is_none() || chat_id == 0 {
            return;
        }
        {
            let guard = self.idle_observers.lock().await;
            if let Some((epoch, jh)) = guard.get(&handle.vendor_session_id) {
                if *epoch == handle.process_epoch && !jh.is_finished() {
                    return;
                }
            }
        }

        let (tx, mut rx) = mpsc::unbounded_channel::<AsyncSessionEvent>();
        if let Err(err) = backend.register_idle_observer(handle, Some(tx)).await {
            debug!(
                profile = %self.profile_name,
                session_id = %handle.vendor_session_id,
                error = %err,
                "skipping idle observer registration"
            );
            return;
        }

        let runner = Arc::clone(self);
        let handle_obs = handle.clone();
        let backend_obs = Arc::clone(backend);
        let backend_id_obs = backend_id.to_string();
        let backend_cfg_obs = backend_cfg.clone();
        let workspace_obs = workspace.to_path_buf();
        let debounce_ms_ref = Arc::clone(&self.idle_flush_debounce_ms);

        let jh = tokio::spawn(async move {
            let mut buf = String::new();
            let mut deadline: Option<tokio::time::Instant> = None;

            loop {
                if let Some(dl) = deadline {
                    tokio::select! {
                        _ = tokio::time::sleep_until(dl) => {
                            deadline = None;
                            let trimmed = buf.trim().to_string();
                            buf.clear();
                            if !trimmed.is_empty() {
                                if let Some(ref tg) = runner.tg {
                                    let _ = tg.send_long_message(chat_id, &trimmed, None, None).await;
                                }
                            }
                        }
                        maybe_ev = rx.recv() => {
                            let Some(ev) = maybe_ev else {
                                break;
                            };
                            match ev {
                                AsyncSessionEvent::MessageChunk { text, .. } => {
                                    buf.push_str(&text);
                                    let ms = debounce_ms_ref.load(Ordering::SeqCst);
                                    deadline = Some(tokio::time::Instant::now() + Duration::from_millis(ms));
                                }
                                AsyncSessionEvent::ToolActivity { label, .. } => {
                                    debug!(profile = %runner.profile_name, chat_id, tool = %label, "unsolicited idle tool activity");
                                }
                                AsyncSessionEvent::PermissionRequest { request_id, req, .. } => {
                                    if !buf.trim().is_empty() {
                                        let trimmed = buf.trim().to_string();
                                        buf.clear();
                                        deadline = None;
                                        if let Some(ref tg) = runner.tg {
                                            let _ = tg.send_long_message(chat_id, &trimmed, None, None).await;
                                        }
                                    }
                                    let policy = match runner.load_or_default_session(chat_id).await {
                                        Ok(sr) => runner.effective_policy(&sr),
                                        Err(_) => runner.profile_cfg.approval_policy,
                                    };
                                    let turn_id = runner.turn_seq.fetch_add(1, Ordering::SeqCst);
                                    runner.handle_permission_request(
                                        chat_id,
                                        None,
                                        turn_id,
                                        None,
                                        None,
                                        policy,
                                        &backend_obs,
                                        &backend_id_obs,
                                        &backend_cfg_obs,
                                        &handle_obs,
                                        &workspace_obs,
                                        req.process_epoch,
                                        request_id,
                                        req.tool_name,
                                        req.tool_kind,
                                        req.title,
                                        req.raw_input,
                                        req.locations,
                                        req.options,
                                    ).await;
                                }
                            }
                        }
                    }
                } else {
                    let Some(ev) = rx.recv().await else {
                        break;
                    };
                    match ev {
                        AsyncSessionEvent::MessageChunk { text, .. } => {
                            buf.push_str(&text);
                            let ms = debounce_ms_ref.load(Ordering::SeqCst);
                            deadline =
                                Some(tokio::time::Instant::now() + Duration::from_millis(ms));
                        }
                        AsyncSessionEvent::ToolActivity { label, .. } => {
                            debug!(profile = %runner.profile_name, chat_id, tool = %label, "unsolicited idle tool activity");
                        }
                        AsyncSessionEvent::PermissionRequest {
                            request_id, req, ..
                        } => {
                            let policy = match runner.load_or_default_session(chat_id).await {
                                Ok(sr) => runner.effective_policy(&sr),
                                Err(_) => runner.profile_cfg.approval_policy,
                            };
                            let turn_id = runner.turn_seq.fetch_add(1, Ordering::SeqCst);
                            runner
                                .handle_permission_request(
                                    chat_id,
                                    None,
                                    turn_id,
                                    None,
                                    None,
                                    policy,
                                    &backend_obs,
                                    &backend_id_obs,
                                    &backend_cfg_obs,
                                    &handle_obs,
                                    &workspace_obs,
                                    req.process_epoch,
                                    request_id,
                                    req.tool_name,
                                    req.tool_kind,
                                    req.title,
                                    req.raw_input,
                                    req.locations,
                                    req.options,
                                )
                                .await;
                        }
                    }
                }
            }

            let remaining = buf.trim().to_string();
            if !remaining.is_empty() {
                if let Some(ref tg) = runner.tg {
                    let _ = tg.send_long_message(chat_id, &remaining, None, None).await;
                }
            }
        });

        let mut guard = self.idle_observers.lock().await;
        if let Some((_, old_jh)) =
            guard.insert(handle.vendor_session_id.clone(), (handle.process_epoch, jh))
        {
            old_jh.abort();
        }
    }

    pub async fn run_polling_loop(self: Arc<Self>, mut shutdown_rx: watch::Receiver<bool>) -> Result<()> {
        let tg = self
            .tg
            .as_ref()
            .context("run_polling_loop requires a configured Telegram client")?;
        let me = tg.get_me().await?;
        if let Err(err) = tg.register_commands().await {
            warn!(profile = %self.profile_name, error = %err, "failed to register Telegram commands");
        }
        self.startup_void_stale_permissions().await;

        info!(
            profile = %self.profile_name,
            bot = ?me.username,
            workspace = %self.profile_cfg.workspace,
            "tau Telegram surface connected"
        );

        let mut offset = self.db.get_offset(self.profile_name.clone()).await?;
        let mut backoff = Duration::from_secs(1);

        // Background janitor for DB + `.inbox` attachments + `.tau-jobs` outputs
        let janitor_db = self.db.clone();
        let janitor_ws = expand_tilde_str(&self.profile_cfg.workspace)?;
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(3600)).await;
                let _ = janitor_db.prune_old_rows().await;
                let _ = prune_inbox_dir(&janitor_ws.join(".inbox")).await;
                let _ = prune_inbox_dir(&janitor_ws.join(".tau-jobs")).await;
            }
        });

        while !*shutdown_rx.borrow() {
            let updates = tokio::select! {
                _ = shutdown_rx.changed() => break,
                res = tg.get_updates(offset, 30) => res,
            };

            match updates {
                Ok(list) => {
                    backoff = Duration::from_secs(1);
                    for upd in list {
                        // Persist offset BEFORE dispatching prompts (at-most-once semantics, P1-10)
                        offset = Some(upd.update_id + 1);
                        let _ = self.db.set_offset(self.profile_name.clone(), upd.update_id + 1).await;

                        if let Some(cb) = upd.callback_query {
                            let r = Arc::clone(&self);
                            let uid = upd.update_id;
                            tokio::spawn(async move {
                                r.handle_callback_query(uid, cb).await;
                            });
                        } else if let Some(msg) = upd.message {
                            let r = Arc::clone(&self);
                            tokio::spawn(async move {
                                r.handle_telegram_message(msg).await;
                            });
                        }
                    }
                }
                Err(err) => {
                    warn!(profile = %self.profile_name, error = %err, retry_secs = backoff.as_secs(), "Telegram polling error");
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff * 2).min(Duration::from_secs(30));
                }
            }
        }
        Ok(())
    }
}

fn decode_busy_callback_data(data: &str) -> Option<(i64, &str)> {
    let mut parts = data.split(':');
    if parts.next()? != "busy" {
        return None;
    }
    let chat_id: i64 = parts.next()?.parse().ok()?;
    let action = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some((chat_id, action))
}
