//! SessionManager: per-(profile, chat) prompt queue, control-plane bypass, approval broker wiring, and slash commands.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{debug, error, info, warn};

use crate::approval::{
    decode_callback_data, encode_callback_data, evaluate_policy, new_perm_token, record_audit,
    PolicyResolution,
};
use crate::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PermissionOption, PromptInput, RequestId,
    SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView,
};
use crate::config::{
    ensure_agent_doc_symlinks, expand_tilde_str, ApprovalPolicy, ProfileConfig, ResolvedConfig,
};
use crate::db::{unix_now, Db, PendingPermissionRow, SessionRow, VendorSessionRow};
use crate::http::{is_no_reply, quiet_hours_defer_until};
use crate::telegram::{
    is_authorized_callback, is_authorized_private_message, prune_inbox_dir, InlineButton,
    TelegramClient, TgCallbackQuery, TgMessage,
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

struct ActiveTurnMeta {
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

pub struct ProfileRunner {
    pub profile_name: String,
    pub profile_cfg: ProfileConfig,
    pub config: Arc<ResolvedConfig>,
    pub db: Db,
    pub backends: Arc<HashMap<String, Arc<dyn AgentBackend>>>,
    pub tg: Option<Arc<TelegramClient>>,
    chat_locks: Mutex<HashMap<i64, Arc<Mutex<()>>>>,
    active_turns: Arc<Mutex<HashMap<i64, ActiveTurnMeta>>>,
    live_perms: Arc<Mutex<HashMap<String, LivePermEntry>>>,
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
        Arc::new(Self {
            profile_name,
            profile_cfg,
            config,
            db,
            backends,
            tg,
            chat_locks: Mutex::new(HashMap::new()),
            active_turns: Arc::new(Mutex::new(HashMap::new())),
            live_perms: Arc::new(Mutex::new(HashMap::new())),
            seen_callback_updates: Mutex::new(HashSet::new()),
            turn_seq: AtomicI64::new(1),
        })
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

            if self.try_handle_command(chat_id, &cmd, arg).await {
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

    async fn try_handle_command(&self, chat_id: i64, cmd: &str, arg: &str) -> bool {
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
                    • `/usage` — show live quota usage and active cooldowns\n\
                    • `/backend [id|auto]` — view or pin backend\n\
                    • `/model [name|default]` — switch model (e.g. `gemini-4-neon`, `claude-sonnet-5-5`)\n\
                    • `/effort [low|medium|high|xhigh|default]` — switch thinking level\n\
                    • `/mode [interactive|auto|deny]` — switch approval policy\n\
                    • `/workspace [path|default]` — switch working directory (forces `/new`)\n\
                    • `/cancel` — abort the running turn immediately\n\
                    • `/pause` / `/resume_hub` — pause or resume background dispatch",
                    self.profile_name
                );
                let _ = tg.send_message(chat_id, &text, true, None).await;
                true
            }
            "/cancel" => {
                let msg = self.cancel_active_turn(chat_id).await;
                let _ = tg.send_message(chat_id, &msg, false, None).await;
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
                let running = self.active_turns.lock().await.contains_key(&chat_id);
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
                let text = crate::usage::format_usage_telegram(&report);
                let _ = tg.send_message(chat_id, &text, true, None).await;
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
        let maybe_turn = {
            let guard = self.active_turns.lock().await;
            guard
                .get(&chat_id)
                .map(|t| (t.turn_id, t.session.clone(), t.backend_id.clone(), t.pending_perm_messages.clone()))
        };
        let Some((captured_turn_id, session, backend_id, perm_msgs)) = maybe_turn else {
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
            .get(&chat_id)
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
        let Some((token, opt_idx)) = decode_callback_data(data) else {
            tg.answer_callback_query(&cb.id, Some("Unknown action")).await;
            return;
        };
        let Some(ref msg) = cb.message else {
            tg.answer_callback_query(&cb.id, Some("Missing message context")).await;
            return;
        };
        let chat_id = msg.chat.id;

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
            .edit_message(chat_id, entry.message_id, &summary, true, true)
            .await;
    }

    async fn extract_prompt(&self, msg: &TgMessage, workspace: &PathBuf) -> Result<Option<PromptInput>> {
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
            if !bcfg.allowed_origins.iter().any(|o| o == origin) {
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

        let output = self
            .execute_turn_with_failover(
                chat_id,
                None,
                origin,
                prompt_input,
                &session_row,
                &workspace,
                !is_isolated,
                req.allow_failover,
                req.allow_fresh,
                false,
            )
            .await?;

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

    async fn process_user_prompt(self: &Arc<Self>, msg: TgMessage) -> Result<()> {
        let Some(ref tg) = self.tg else {
            return Ok(());
        };
        let chat_id = msg.chat.id;
        let reply_to = Some(msg.message_id);

        let lock = self.chat_lock(chat_id).await;
        if lock.try_lock().is_err() {
            let _ = tg
                .send_message(
                    chat_id,
                    "Queued — waiting for the current turn to finish (send `/cancel` to abort).",
                    true,
                    None,
                )
                .await;
        }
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
        let Some(prompt_input) = self.extract_prompt(&msg, &workspace).await? else {
            return Ok(());
        };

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
                chat_id,
                reply_to,
                "telegram",
                prompt_input,
                &session_row,
                &workspace,
                true,
                true,
                true,
                stream_edits,
            )
            .await?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_turn_with_failover(
        self: &Arc<Self>,
        chat_id: i64,
        reply_to: Option<i64>,
        origin: &str,
        prompt_input: PromptInput,
        session_row: &SessionRow,
        workspace: &PathBuf,
        persist_session: bool,
        allow_failover: bool,
        allow_fresh_on_load_fail: bool,
        stream_to_telegram: bool,
    ) -> Result<Option<String>> {
        let candidates = self
            .select_candidate_backends(origin, &session_row.active_backend_id, allow_failover)
            .await;
        if candidates.is_empty() {
            let msg = format!(
                "⚠️ All eligible backends for `{}` (origin `{origin}`) are currently in cooldown or disallowed.",
                self.profile_name
            );
            if origin == "telegram" {
                if let Some(ref tg) = self.tg {
                    let _ = tg.send_message(chat_id, &msg, true, reply_to).await;
                }
            }
            return Ok(Some(msg));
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

            let existing_vs = if persist_session {
                self.db
                    .get_vendor_session(self.profile_name.clone(), chat_id, backend_id.clone())
                    .await?
            } else {
                None
            };

            let resume_id = existing_vs.as_ref().map(|v| v.vendor_session_id.as_str());
            let env = self.config.build_child_env(&self.profile_cfg, backend_cfg)?;
            let overrides = SessionOverrides {
                model: session_row.model_override.clone(),
                thought_level: session_row.effort_override.clone(),
                mode: None,
                run_as_user: self.profile_cfg.run_as_user.clone(),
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
                if !allow_fresh_on_load_fail {
                    anyhow::bail!(
                        "active_chat trigger aborted: previous session could not be restored and allow_fresh=false"
                    );
                }
                if origin == "telegram" {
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
            if persist_session {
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
            }

            let turn_id = self.turn_seq.fetch_add(1, Ordering::SeqCst);
            if persist_session {
                self.active_turns.lock().await.insert(
                    chat_id,
                    ActiveTurnMeta {
                        turn_id,
                        session: handle.clone(),
                        backend_id: backend_id.clone(),
                        pending_perm_messages: Vec::new(),
                    },
                );
            }

            let (view_tx, view_rx) = watch::channel(TurnView::default());
            let (control_tx, mut control_rx) = mpsc::unbounded_channel::<ControlEvent>();

            let typing_handle = if origin == "telegram" {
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
            let stream_handle = if stream_to_telegram {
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
                                let t = snap.text.trim();
                                if t.chars().count() > 3800 {
                                    format!("{}…", t.chars().take(3800).collect::<String>())
                                } else {
                                    format!("{t} ▍")
                                }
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
                                    .edit_message(chat_id, mid, &preview, false, false)
                                    .await
                                    .is_ok()
                                {
                                    last_sent = preview;
                                    last_edit = Instant::now();
                                }
                            } else if let Ok(sent) =
                                tg_stream.send_message(chat_id, &preview, false, reply_to).await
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

            let timeout_dur = Duration::from_secs(self.profile_cfg.turn_timeout_secs.max(30));
            let timeout_sleep = tokio::time::sleep(timeout_dur);
            tokio::pin!(timeout_sleep);

            // Triggers never relax approval policy via `/mode` override (P1-4)
            let policy = if origin == "telegram" {
                self.effective_policy(session_row)
            } else {
                self.profile_cfg.approval_policy
            };

            let mut tool_seen = false;
            let mut rate_limited: Option<(u64, String)> = None;
            let mut final_output: Option<String> = None;

            loop {
                tokio::select! {
                    _ = &mut timeout_sleep => {
                        warn!(profile = %self.profile_name, chat_id, turn_id, "turn exceeded turn_timeout_secs; cancelling");
                        let _ = self.cancel_active_turn(chat_id).await;
                        final_output = Some(format!("⏱ Turn timed out after {}s and was cancelled.", self.profile_cfg.turn_timeout_secs));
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
                                let resolution = evaluate_policy(
                                    policy,
                                    self.profile_cfg.approval_allow_always,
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
                                        let _ = backend
                                            .respond_permission(&handle, process_epoch, &request_id, decision)
                                            .await;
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
                                    PolicyResolution::PromptTelegram { filtered_options, preview_html } => {
                                        let Some(ref tg) = self.tg else {
                                            warn!(profile = %self.profile_name, tool = %tool_name, "headless profile cannot prompt Telegram; failing closed");
                                            let _ = backend
                                                .respond_permission(&handle, process_epoch, &request_id, PermissionDecision::Cancelled)
                                                .await;
                                            continue;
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

                                        match tg.send_html_with_keyboard(chat_id, &preview_html, &buttons, reply_to).await {
                                            Ok(sent) => {
                                                let expires_at = unix_now() + self.profile_cfg.approval_timeout_secs as i64;
                                                let options_json = serde_json::to_string(&filtered_options).unwrap_or_else(|_| "[]".to_string());
                                                let _ = self.db.insert_pending_permission(PendingPermissionRow {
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
                                                }).await;

                                                self.live_perms.lock().await.insert(token.clone(), LivePermEntry {
                                                    session: handle.clone(),
                                                    backend_id: backend_id.clone(),
                                                    tool_name: tool_name.clone(),
                                                    tool_kind: tool_kind.clone(),
                                                    raw_input: raw_input.clone(),
                                                    options: filtered_options.clone(),
                                                    message_id: sent.message_id,
                                                });
                                                if let Some(meta) = self.active_turns.lock().await.get_mut(&chat_id) {
                                                    meta.pending_perm_messages.push((token.clone(), sent.message_id));
                                                }

                                                let runner_to = Arc::clone(self);
                                                let tok_to = token.clone();
                                                let req_to = request_id.clone();
                                                let handle_to = handle.clone();
                                                let backend_to = Arc::clone(&backend);
                                                let timeout_secs = self.profile_cfg.approval_timeout_secs;
                                                let msg_id_to = sent.message_id;
                                                tokio::spawn(async move {
                                                    tokio::time::sleep(Duration::from_secs(timeout_secs)).await;
                                                    if runner_to.db.force_resolve_permission(tok_to.clone(), "timeout_denied".to_string()).await.unwrap_or(false) {
                                                        runner_to.live_perms.lock().await.remove(&tok_to);
                                                        let _ = backend_to
                                                            .respond_permission(&handle_to, process_epoch, &req_to, PermissionDecision::Cancelled)
                                                            .await;
                                                        if let Some(ref tg_to) = runner_to.tg {
                                                            let _ = tg_to
                                                                .edit_message(chat_id, msg_id_to, "⏱ Timed out — denied.", false, true)
                                                                .await;
                                                        }
                                                    }
                                                });
                                            }
                                            Err(err) => {
                                                warn!(error = %err, "failed sending Telegram permission prompt; denying");
                                                let _ = backend
                                                    .respond_permission(&handle, process_epoch, &request_id, PermissionDecision::Cancelled)
                                                    .await;
                                            }
                                        }
                                    }
                                }
                            }
                            ControlEvent::TurnComplete { final_text, stop_reason, .. } => {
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
            if persist_session {
                self.active_turns.lock().await.remove(&chat_id);
            }

            if let Some((cooldown_secs, rl_msg)) = rate_limited {
                let _ = self
                    .db
                    .set_backend_cooldown(backend_id.clone(), rl_msg.clone(), cooldown_secs)
                    .await;

                // Zero-side-effect failover rule (P1-8): retry ONLY if zero tool/permission events occurred!
                if !tool_seen && allow_failover && idx + 1 < candidates.len() {
                    let next_bid = &candidates[idx + 1];
                    warn!(from = %backend_id, to = %next_bid, "failing over to next backend after zero-side-effect rate limit");
                    if origin == "telegram" {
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
                if origin == "telegram" {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        tg.send_long_message(chat_id, &notice, ph_id, reply_to)
                            .await?;
                    }
                }
                return Ok(Some(notice));
            }

            if let Some(reply_text) = final_output {
                if origin == "telegram" {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        tg.send_long_message(chat_id, &reply_text, ph_id, reply_to)
                            .await?;
                    }
                }
                return Ok(Some(reply_text));
            }
            return Ok(None);
        }

        Ok(None)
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

        // Background janitor for DB + `.inbox` attachments
        let janitor_db = self.db.clone();
        let janitor_ws = expand_tilde_str(&self.profile_cfg.workspace)?;
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(3600)).await;
                let _ = janitor_db.prune_old_rows().await;
                let _ = prune_inbox_dir(&janitor_ws.join(".inbox")).await;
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
                            self.handle_telegram_message(msg).await;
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
