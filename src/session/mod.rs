//! SessionManager: per-(profile, chat) prompt queue, control-plane bypass, approval broker wiring, and slash commands.

mod commands;
mod queue;
mod stream;

pub use commands::*;
pub use crate::config::QueueMode;
pub use queue::InboundBatchSettings;
pub use stream::*;

use commands::ModelMenuSnapshot;
use queue::{decode_busy_callback_data, ChatQueueState, PendingPrompt};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::sync::{watch, Mutex, Notify};
use tracing::{debug, info, warn};

use crate::agy_perms::resolve_worker_managed_plan;
use crate::backend::{
    AgentBackend, PermissionOption, PromptInput, RequestId, SessionHandle, TurnView,
};
use crate::config::{
    ensure_agent_doc_symlinks, expand_tilde_str, ApprovalPolicy, ProfileConfig, ResolvedConfig,
};
use crate::db::{
    unix_now, Db, PendingRuleProposalRow, SelfReviewLedgerRow, SessionRow,
};
use crate::http::{is_no_reply, quiet_hours_defer_until};
use crate::jobs::{is_empty_job_output, JobManager};
use crate::memory::MemoryStore;
use crate::self_review::{
    build_self_review_prompt, create_review_snapshot, diff_learning_snapshots,
    evaluate_auto_triggers, format_rule_proposal_card_html, list_workspace_skills, new_review_id,
    new_rule_proposal_token, rule_proposal_buttons, state_dir_from_db_path, LearningDiffSummary,
    ReviewScheduler, ReviewTriggerKind, SelfReviewPromptInput, WorkspaceLearningSnapshot,
    RULE_PROPOSAL_TTL_SECS,
};
use crate::telegram::{normalize_thread_id, prune_inbox_dir, TelegramClient, TgMessage};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChatTarget {
    pub chat_id: i64,
    pub thread_id: Option<i64>,
}

impl ChatTarget {
    pub fn new(chat_id: i64, thread_id: Option<i64>) -> Self {
        Self {
            chat_id,
            thread_id: normalize_thread_id(thread_id),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TurnKey {
    Interactive(ChatTarget),
    Job(String),
}

/// Typed reason why an active turn was interrupted/cancelled so Telegram, logs, and recovery
/// logic distinguish user steering, explicit cancellation, watchdogs, timeouts, updates, and shutdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptCause {
    UserCancel,
    UserSteer,
    LoopWatchdog,
    Timeout,
    UpdateDrain,
    Shutdown,
}

impl InterruptCause {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UserCancel => "user_cancel",
            Self::UserSteer => "user_steer",
            Self::LoopWatchdog => "loop_watchdog",
            Self::Timeout => "timeout",
            Self::UpdateDrain => "update_drain",
            Self::Shutdown => "shutdown",
        }
    }

    pub fn is_user_steer(&self) -> bool {
        matches!(self, Self::UserSteer)
    }

    pub fn is_user_cancel(&self) -> bool {
        matches!(self, Self::UserCancel)
    }

    pub fn cancel_notice(&self) -> &'static str {
        match self {
            Self::UserCancel => "🚫 Turn cancelled.",
            Self::UserSteer => "🔀 Turn steered.",
            Self::LoopWatchdog => "⚠️ Turn stopped by loop watchdog.",
            Self::Timeout => "⏱ Turn timed out and was cancelled.",
            Self::UpdateDrain => "🔄 Turn interrupted for tau update.",
            Self::Shutdown => "⚠️ Turn interrupted by tau shutdown.",
        }
    }

    pub fn perm_resolution_reason(&self) -> &'static str {
        match self {
            Self::UserCancel => "cancelled_by_user",
            Self::UserSteer => "steered_by_user",
            Self::LoopWatchdog => "loop_watchdog",
            Self::Timeout => "timed_out",
            Self::UpdateDrain => "update_drain",
            Self::Shutdown => "shutdown",
        }
    }

    pub fn perm_card_notice(&self) -> &'static str {
        match self {
            Self::UserCancel => "🚫 Cancelled by `/cancel`.",
            Self::UserSteer => "🔀 Steered by user.",
            Self::LoopWatchdog => "⚠️ Stopped by loop watchdog.",
            Self::Timeout => "⏱ Turn timed out — permission request cancelled.",
            Self::UpdateDrain => "🔄 Interrupted for tau update — permission request cancelled.",
            Self::Shutdown => "⚠️ Interrupted by tau shutdown — permission request cancelled.",
        }
    }
}

/// Default maximum time (ms) tool-boundary soft steer waits for an active tool to settle before cancelling.
pub const DEFAULT_STEER_TOOL_SETTLE_MS: u64 = 3_000;

#[derive(Debug, Clone)]
pub struct BackgroundJobRunResult {
    pub output: Option<String>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub failed: bool,
    pub empty_output: bool,
    pub loop_detected: bool,
    pub backend_id: String,
    pub tool_calls: u32,
    pub session: Option<SessionHandle>,
    pub interrupt_cause: Option<InterruptCause>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SelfReviewRunSummary {
    pub review_id: String,
    pub trigger_kind: String,
    pub changed: bool,
    pub summary: String,
    pub changed_files: Vec<String>,
    pub proposals_created: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticTurnOutcome {
    /// Main chat accepted the synthetic turn and sent a reply to Telegram.
    Replied,
    /// Main chat accepted the synthetic turn and answered NO_REPLY (nothing sent).
    SuppressedNoReply,
    /// Main chat could not accept/complete the synthetic turn; fell back to direct Telegram post.
    FallbackDirect { delivered: bool },
}



struct TurnOptions {
    chat_id: i64,
    thread_id: Option<i64>,
    session_scope: String,
    is_private_chat: bool,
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
    timeout_secs_override: Option<u64>,
    reuse_session: Option<SessionHandle>,
    resume_vendor_session_id: Option<String>,
    interrupt_flag: Option<Arc<AtomicBool>>,
    interrupt_notify: Option<Arc<Notify>>,
    use_worker_permissions: bool,
    inject_fresh_job_context: bool,
    already_bridged_job_ids: Vec<String>,
    watchdog_pivoted: Option<Arc<AtomicBool>>,
    already_injected_intent_ids: Option<Arc<Mutex<HashSet<String>>>>,
}

struct ActiveTurnMeta {
    chat_id: i64,
    turn_id: i64,
    session: SessionHandle,
    backend_id: String,
    /// Pending permission tokens belonging to this turn (for instant Telegram message edits & ACP rejection on cancel/steer).
    pending_perm_messages: Vec<(String, i64)>, // (token, message_id)
    /// Typed cause when `/cancel`, `/steer`, timeout, watchdog, update drain, or shutdown interrupted this turn.
    interrupt_cause: Option<InterruptCause>,
    /// Interrupt flag & notify woken immediately by `/cancel` / `/steer` (also aborts retry countdowns).
    cancel_flag: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    /// Live turn view receiver used by tool-boundary soft steer to wait briefly for an active tool to settle.
    view_rx: Option<watch::Receiver<TurnView>>,
}


#[derive(Clone)]
struct LivePermEntry {
    session: SessionHandle,
    backend_id: String,
    process_epoch: u64,
    request_id: RequestId,
    tool_name: String,
    tool_kind: String,
    raw_input: serde_json::Value,
    options: Vec<PermissionOption>,
    message_id: i64,
}

type IdleObserverMap = HashMap<String, (u64, tokio::task::JoinHandle<()>)>;


/// Build a strictly factual user-voice pre-reset memory flush prompt (G1/ACP compliant:
/// zero system/role/persona directives or tool schemas).
pub fn build_memory_flush_prompt(today_ymd: &str) -> String {
    format!(
        "Before resetting this session, please save any durable facts, decisions, or open loops worth keeping into MEMORY.md, STATE.md, or memory/{today_ymd}.md, then reply NO_REPLY."
    )
}

/// Evaluate whether an idle-reset rotation should run a pre-reset memory flush turn first.
pub fn should_flush_on_idle_reset(
    profile_cfg: &ProfileConfig,
    session_row: &SessionRow,
    has_vendor_session: bool,
    now: i64,
) -> bool {
    has_vendor_session
        && profile_cfg.idle_reset_minutes > 0
        && (now - session_row.last_activity_at) > (profile_cfg.idle_reset_minutes as i64 * 60)
        && profile_cfg.effective_flush_on_idle_reset()
        && session_row.turn_count >= profile_cfg.effective_flush_min_turns()
}


type LiveSessionMap = HashMap<(String, i64, String), SessionHandle>;
type ModelMenuMap = HashMap<(String, i64, i64), ModelMenuSnapshot>;
type SessionInjectedIntentsMap = HashMap<(String, i64), HashSet<String>>;
type PendingNextTurnIntentsMap = HashMap<(String, i64), Vec<crate::db::StandingIntentRow>>;

pub struct ProfileRunner {
    pub profile_name: String,
    pub profile_cfg: ProfileConfig,
    pub config: Arc<ResolvedConfig>,
    pub db: Db,
    pub memory: Option<Arc<MemoryStore>>,
    pub backends: Arc<HashMap<String, Arc<dyn AgentBackend>>>,
    pub tg: Option<Arc<TelegramClient>>,
    pub jobs: Arc<JobManager>,
    pub review_scheduler: Arc<ReviewScheduler>,
    chat_locks: Mutex<HashMap<ChatTarget, Arc<Mutex<()>>>>,
    chat_queues: Arc<Mutex<HashMap<ChatTarget, ChatQueueState>>>,
    active_turns: Arc<Mutex<HashMap<TurnKey, ActiveTurnMeta>>>,
    live_sessions: Arc<Mutex<LiveSessionMap>>,
    model_menus: Arc<Mutex<ModelMenuMap>>,
    live_perms: Arc<Mutex<HashMap<String, LivePermEntry>>>,
    idle_observers: Arc<Mutex<IdleObserverMap>>,
    idle_flush_debounce_ms: Arc<AtomicU64>,
    steer_tool_settle_ms: Arc<AtomicU64>,
    inbound_batch_override: std::sync::RwLock<Option<InboundBatchSettings>>,
    retry_ladder_override: std::sync::RwLock<Option<crate::retry::RetryLadder>>,
    chat_queue_modes: std::sync::RwLock<HashMap<ChatTarget, QueueMode>>,
    degraded_backends: std::sync::RwLock<HashSet<String>>,
    seen_callback_updates: Mutex<HashSet<i64>>,
    in_flight_synthetic_jobs: Arc<Mutex<HashSet<String>>>,
    session_injected_intents: Arc<Mutex<SessionInjectedIntentsMap>>,
    pending_next_turn_intents: Arc<Mutex<PendingNextTurnIntentsMap>>,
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
        let memory = if config.raw.memory.enabled {
            match MemoryStore::open(&config.memory_db_path) {
                Ok(store) => Some(Arc::new(store)),
                Err(err) => {
                    warn!(
                        profile = %profile_name,
                        path = %config.memory_db_path.display(),
                        error = %err,
                        "failed to open memory.sqlite; memory auto-recording disabled"
                    );
                    None
                }
            }
        } else {
            None
        };
        let runner = Arc::new(Self {
            profile_name: profile_name.clone(),
            profile_cfg,
            config,
            db,
            memory,
            backends,
            tg,
            jobs: Arc::clone(&jobs),
            review_scheduler: Arc::new(ReviewScheduler::new()),
            chat_locks: Mutex::new(HashMap::new()),
            chat_queues: Arc::new(Mutex::new(HashMap::new())),
            active_turns: Arc::new(Mutex::new(HashMap::new())),
            live_sessions: Arc::new(Mutex::new(HashMap::new())),
            model_menus: Arc::new(Mutex::new(HashMap::new())),
            live_perms: Arc::new(Mutex::new(HashMap::new())),
            idle_observers: Arc::new(Mutex::new(HashMap::new())),
            idle_flush_debounce_ms: Arc::new(AtomicU64::new(2000)),
            steer_tool_settle_ms: Arc::new(AtomicU64::new(DEFAULT_STEER_TOOL_SETTLE_MS)),
            inbound_batch_override: std::sync::RwLock::new(None),
            retry_ladder_override: std::sync::RwLock::new(None),
            chat_queue_modes: std::sync::RwLock::new(HashMap::new()),
            degraded_backends: std::sync::RwLock::new(HashSet::new()),
            seen_callback_updates: Mutex::new(HashSet::new()),
            in_flight_synthetic_jobs: Arc::new(Mutex::new(HashSet::new())),
            session_injected_intents: Arc::new(Mutex::new(HashMap::new())),
            pending_next_turn_intents: Arc::new(Mutex::new(HashMap::new())),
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

    /// Override maximum tool-boundary settle wait (ms) for soft steer (defaults to 3000ms).
    pub fn set_steer_tool_settle_ms(&self, ms: u64) {
        self.steer_tool_settle_ms.store(ms, Ordering::SeqCst);
    }

    /// Replace the set of backends marked degraded by startup `tau selftest` for this profile.
    pub fn set_degraded_backends(&self, degraded: HashSet<String>) {
        if let Ok(mut guard) = self.degraded_backends.write() {
            *guard = degraded;
        }
    }

    /// Return whether `backend_id` is currently marked degraded by startup `tau selftest`.
    pub fn is_backend_degraded(&self, backend_id: &str) -> bool {
        self.degraded_backends
            .read()
            .ok()
            .is_some_and(|g| g.contains(backend_id))
    }

    pub(super) async fn session_injected_intent_ids(
        &self,
        scope_key: &str,
        chat_id: i64,
    ) -> HashSet<String> {
        self.session_injected_intents
            .lock()
            .await
            .get(&(scope_key.to_string(), chat_id))
            .cloned()
            .unwrap_or_default()
    }

    pub(super) async fn record_session_injected_intents(
        &self,
        scope_key: &str,
        chat_id: i64,
        ids: &[String],
    ) {
        if ids.is_empty() {
            return;
        }
        let mut guard = self.session_injected_intents.lock().await;
        let entry = guard.entry((scope_key.to_string(), chat_id)).or_default();
        for id in ids {
            entry.insert(id.clone());
        }
    }

    pub(super) async fn queue_next_turn_live_intents(
        &self,
        scope_key: &str,
        chat_id: i64,
        rows: Vec<crate::db::StandingIntentRow>,
    ) {
        if rows.is_empty() {
            return;
        }
        let mut guard = self.pending_next_turn_intents.lock().await;
        let entry = guard.entry((scope_key.to_string(), chat_id)).or_default();
        for row in rows {
            if entry.len() >= crate::memory::STANDING_INTENT_MAX_HITS {
                break;
            }
            if !entry.iter().any(|existing| existing.id == row.id) {
                entry.push(row);
            }
        }
    }

    pub(super) async fn take_next_turn_live_intents(
        &self,
        scope_key: &str,
        chat_id: i64,
    ) -> Vec<crate::db::StandingIntentRow> {
        self.pending_next_turn_intents
            .lock()
            .await
            .remove(&(scope_key.to_string(), chat_id))
            .unwrap_or_default()
    }

    pub(super) async fn clear_session_intent_state(&self, scope_key: &str, chat_id: i64) {
        let key = (scope_key.to_string(), chat_id);
        self.session_injected_intents.lock().await.remove(&key);
        self.pending_next_turn_intents.lock().await.remove(&key);
    }

    /// Effective per-chat queue mode (`Followup` default, or `Steer`).
    pub fn effective_queue_mode(&self, target: ChatTarget) -> QueueMode {
        if let Ok(guard) = self.chat_queue_modes.read() {
            if let Some(&mode) = guard.get(&target) {
                return mode;
            }
        }
        self.profile_cfg
            .telegram
            .as_ref()
            .map(|t| t.queue_mode)
            .unwrap_or_default()
    }

    /// Set a runtime per-chat queue mode override (`Followup` or `Steer`).
    pub fn set_chat_queue_mode(&self, target: ChatTarget, mode: QueueMode) {
        if let Ok(mut guard) = self.chat_queue_modes.write() {
            guard.insert(target, mode);
        }
    }

    /// Return `true` when no interactive/synthetic turn is running or queued for `target`
    /// and no inbound burst debounce buffer is pending.
    pub async fn is_chat_idle(&self, target: ChatTarget) -> bool {
        let map = self.chat_queues.lock().await;
        map.get(&target).is_none_or(|entry| {
            !entry.running
                && entry.pending.is_none()
                && entry.pending_synthetic.is_none()
                && entry.inbound_burst.is_none()
        })
    }

    /// Override inbound burst-batching timings (primarily for deterministic tests).
    pub fn set_inbound_batch_settings(&self, settings: InboundBatchSettings) {
        if let Ok(mut guard) = self.inbound_batch_override.write() {
            *guard = Some(settings);
        }
    }

    /// Resolve effective inbound burst-batching settings from override or profile config.
    pub fn effective_inbound_batch_settings(&self) -> InboundBatchSettings {
        if let Ok(guard) = self.inbound_batch_override.read() {
            if let Some(s) = *guard {
                return s;
            }
        }
        self.profile_cfg
            .telegram
            .as_ref()
            .map(InboundBatchSettings::from_telegram_config)
            .unwrap_or_default()
    }

    /// Override the interactive transient-outage retry ladder (primarily for deterministic tests).
    pub fn set_retry_ladder(&self, ladder: crate::retry::RetryLadder) {
        if let Ok(mut guard) = self.retry_ladder_override.write() {
            *guard = Some(ladder);
        }
    }

    /// Resolve effective interactive transient-outage retry ladder.
    pub fn effective_retry_ladder(&self) -> crate::retry::RetryLadder {
        if let Ok(guard) = self.retry_ladder_override.read() {
            if let Some(ref ladder) = *guard {
                return ladder.clone();
            }
        }
        crate::retry::RetryLadder::interactive()
    }

    /// Topic-scoped profile key stored in `sessions`, `vendor_sessions`, and `review_counters`.
    /// Private DMs and forum General topic (`None` / `Some(1)`) map cleanly to `profile_name`;
    /// non-General forum topics map to `<profile>:topic:<thread_id>`.
    pub fn session_profile_key(&self, thread_id: Option<i64>) -> String {
        match normalize_thread_id(thread_id) {
            Some(tid) => format!("{}:topic:{tid}", self.profile_name),
            None => self.profile_name.clone(),
        }
    }

    fn allowed_group_chats(&self) -> &[i64] {
        self.profile_cfg
            .telegram
            .as_ref()
            .map(|t| t.allowed_group_chat_ids.as_slice())
            .unwrap_or(&[])
    }

    fn resolve_board_db_path(&self) -> PathBuf {
        self.config
            .raw
            .kanban
            .as_ref()
            .and_then(|k| k.board_db.as_deref())
            .and_then(|p| expand_tilde_str(p).ok())
            .unwrap_or_else(|| self.config.state_db_path.with_file_name("board.sqlite"))
    }

    pub async fn resolve_effective_workspace(&self, chat_id: i64) -> Result<PathBuf> {
        let session = self.load_or_default_session(chat_id).await?;
        self.effective_workspace(&session)
    }

    async fn chat_lock(&self, target: ChatTarget) -> Arc<Mutex<()>> {
        let mut map = self.chat_locks.lock().await;
        map.entry(target)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn load_or_default_session(&self, chat_id: i64) -> Result<SessionRow> {
        self.load_or_default_session_for_scope(&self.profile_name, chat_id)
            .await
    }

    async fn load_or_default_session_for_scope(
        &self,
        scope_key: &str,
        chat_id: i64,
    ) -> Result<SessionRow> {
        if let Some(row) = self
            .db
            .get_session(scope_key.to_string(), chat_id)
            .await?
        {
            return Ok(row);
        }
        let row = SessionRow {
            profile_name: scope_key.to_string(),
            chat_id,
            active_backend_id: self.profile_cfg.primary_backend.clone(),
            workspace: None,
            model_override: None,
            effort_override: None,
            approval_policy_override: None,
            last_activity_at: unix_now(),
            turn_count: 0,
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
        is_worker: bool,
    ) -> Vec<String> {
        let raw_order = candidate_backend_order(
            &self.profile_cfg,
            origin,
            is_worker,
            preferred,
            allow_failover,
        );

        let mut healthy = Vec::new();
        let mut degraded_fallback = Vec::new();
        for bid in raw_order {
            let Some(bcfg) = self.config.raw.backends.get(&bid) else {
                continue;
            };
            if !self.backends.contains_key(&bid) {
                continue;
            }
            if !bcfg.allows_origin(origin) {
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
            if allow_failover && self.is_backend_degraded(&bid) {
                degraded_fallback.push(bid);
            } else {
                healthy.push(bid);
            }
        }
        if !healthy.is_empty() {
            healthy
        } else {
            degraded_fallback
        }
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

        let target = ChatTarget::new(chat_id, None);
        let lock = self.chat_lock(target).await;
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
            (TurnKey::Interactive(target), None, false)
        };

        let run_outcome = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id,
                    thread_id: None,
                    session_scope: self.profile_name.clone(),
                    is_private_chat: false,
                    reply_to: None,
                    origin: origin.to_string(),
                    turn_key,
                    process_key,
                    preferred_backend: if origin == "kanban" {
                        self.profile_cfg.worker_backend.clone()
                    } else {
                        None
                    },
                    persist_session: !is_isolated,
                    allow_failover: req.allow_failover,
                    allow_fresh_on_load_fail: req.allow_fresh,
                    stream_to_telegram: false,
                    send_final_reply_to_telegram: false,
                    send_typing: false,
                    close_session_on_finish: close_on_finish,
                    job_id: None,
                    allow_mode_override: false,
                    timeout_secs_override: None,
                    reuse_session: None,
                    resume_vendor_session_id: None,
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: is_isolated,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
                    already_injected_intent_ids: None,
                },
                prompt_input,
                &session_row,
                &workspace,
            )
            .await?;
        if req.source.starts_with("schedule:") && (run_outcome.failed || run_outcome.timed_out) {
            let detail = run_outcome
                .output
                .unwrap_or_else(|| "scheduled turn failed without output".to_string());
            anyhow::bail!("{detail}");
        }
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
                thread_id: None,
                session_scope: self.profile_name.clone(),
                is_private_chat: false,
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
                timeout_secs_override: None,
                reuse_session: None,
                resume_vendor_session_id: None,
                interrupt_flag: None,
                interrupt_notify: None,
                use_worker_permissions: true,
                inject_fresh_job_context: false,
                already_bridged_job_ids: Vec::new(),
                watchdog_pivoted: None,
                already_injected_intent_ids: None,
            },
            prompt_input,
            &session_row,
            &ws_buf,
        )
        .await
    }

    /// Execute one turn of a detached background job while keeping the isolated worker
    /// `SessionHandle` warm (`close_session_on_finish = false`) so mid-flight steers and
    /// bounded continuation nudges can run on the exact same `SessionHandle`.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_background_job_turn(
        self: &Arc<Self>,
        job_id: &str,
        chat_id: i64,
        origin: &str,
        backend_id: &str,
        workspace: &Path,
        prompt_input: PromptInput,
        reuse_session: Option<SessionHandle>,
        resume_vendor_session_id: Option<String>,
        interrupt_flag: Arc<AtomicBool>,
        interrupt_notify: Arc<Notify>,
        timeout_secs_override: Option<u64>,
        watchdog_pivoted: Arc<AtomicBool>,
        allow_failover: bool,
        already_injected_intent_ids: Option<Arc<Mutex<HashSet<String>>>>,
    ) -> Result<BackgroundJobRunResult> {
        let session_row = self.load_or_default_session(chat_id).await?;
        let ws_buf = workspace.to_path_buf();
        let allow_mode_override = origin == "telegram";
        let effective_allow_failover =
            allow_failover && reuse_session.is_none() && resume_vendor_session_id.is_none();
        self.execute_turn_with_failover(
            TurnOptions {
                chat_id,
                thread_id: None,
                session_scope: self.profile_name.clone(),
                is_private_chat: false,
                reply_to: None,
                origin: origin.to_string(),
                turn_key: TurnKey::Job(job_id.to_string()),
                process_key: Some(format!("{}::job:{job_id}", self.profile_name)),
                preferred_backend: Some(backend_id.to_string()),
                persist_session: false,
                allow_failover: effective_allow_failover,
                allow_fresh_on_load_fail: true,
                stream_to_telegram: false,
                send_final_reply_to_telegram: false,
                send_typing: false,
                close_session_on_finish: false,
                job_id: Some(job_id.to_string()),
                allow_mode_override,
                timeout_secs_override,
                reuse_session,
                resume_vendor_session_id,
                interrupt_flag: Some(interrupt_flag),
                interrupt_notify: Some(interrupt_notify),
                use_worker_permissions: true,
                inject_fresh_job_context: false,
                already_bridged_job_ids: Vec::new(),
                watchdog_pivoted: Some(watchdog_pivoted),
                already_injected_intent_ids,
            },
            prompt_input,
            &session_row,
            &ws_buf,
        )
        .await
    }

    pub async fn close_background_job_session(&self, session: &SessionHandle) {
        if let Some(backend) = self.backends.get(&session.backend_id) {
            if let Err(err) = backend.close_session(session).await {
                debug!(
                    profile = %self.profile_name,
                    backend = %session.backend_id,
                    process_key = %session.process_key,
                    error = %err,
                    "best-effort close_background_job_session error"
                );
            }
        }
    }


    /// Post-process workspace learning diffs, counters, emoji badges, rule proposals, and
    /// coalesced automatic self-review scheduling after a completed interactive turn or job.
    #[allow(clippy::too_many_arguments)]
    async fn finalize_turn_learning(
        self: &Arc<Self>,
        scope_key: &str,
        target: ChatTarget,
        workspace: &Path,
        before_snap: &WorkspaceLearningSnapshot,
        origin: &str,
        tool_calls: u32,
        succeeded: bool,
        is_background_job: bool,
    ) {
        if origin == "self_review" || origin == "memory_flush" {
            return;
        }
        let cfg = &self.profile_cfg.self_review;
        let ws_buf = workspace.to_path_buf();
        let after_snap = tokio::task::spawn_blocking(move || WorkspaceLearningSnapshot::capture(&ws_buf))
            .await
            .unwrap_or_default();

        let diff = diff_learning_snapshots(before_snap, &after_snap, cfg.notifications, false);
        let memory_written = diff.as_ref().map(|d| d.memory_changed).unwrap_or(false);
        let skill_written = diff.as_ref().map(|d| d.skill_changed).unwrap_or(false);

        if let Some(ref _d) = diff {
            if let Some(ref mem) = self.memory {
                let mem_clone = Arc::clone(mem);
                let prof = self.profile_name.clone();
                let ws_re = workspace.to_path_buf();
                tokio::task::spawn_blocking(move || {
                    let _ = mem_clone.reindex_workspace(&prof, &ws_re);
                });
            }
        }

        // Update review counters BEFORE posting Telegram badges so DB state is consistent
        // as soon as the badge is visible (with early reset on organic memory/skill writes).
        let counters = if succeeded {
            let turns_delta = if is_background_job || memory_written { 0 } else { 1 };
            let tools_delta = if skill_written { 0 } else { tool_calls };

            if memory_written || skill_written {
                let _ = self
                    .db
                    .reset_review_counters(
                        scope_key.to_string(),
                        target.chat_id,
                        memory_written,
                        skill_written,
                        None,
                        None,
                    )
                    .await;
            }

            if turns_delta > 0 || tools_delta > 0 {
                self.db
                    .increment_review_counters(
                        scope_key.to_string(),
                        target.chat_id,
                        turns_delta,
                        tools_delta,
                    )
                    .await
                    .ok()
            } else {
                self.db
                    .get_review_counters(scope_key.to_string(), target.chat_id)
                    .await
                    .ok()
            }
        } else {
            None
        };

        if let Some(ref d) = diff {
            self.deliver_learning_notifications(target, d, cfg.notify_on_normal_turns)
                .await;
        }

        let Some(counters) = counters else {
            return;
        };

        let triggers = evaluate_auto_triggers(cfg, &counters, is_background_job, tool_calls);
        if triggers.is_empty() {
            return;
        }

        let runner = Arc::clone(self);
        let scope_owned = scope_key.to_string();
        let last_review_at_hint = counters.last_review_at;
        let _ = self
            .review_scheduler
            .schedule_coalesced(
                origin,
                cfg,
                scope_owned.clone(),
                target.chat_id,
                triggers,
                move || last_review_at_hint,
                move |claimed_triggers| {
                    let runner = Arc::clone(&runner);
                    let scope_owned = scope_owned.clone();
                    async move {
                        // Re-check latest `last_review_at` in SQLite for strict cooldown enforcement
                        if let Ok(fresh) = runner
                            .db
                            .get_review_counters(scope_owned.clone(), target.chat_id)
                            .await
                        {
                            let cd = runner.profile_cfg.self_review.cooldown_secs as i64;
                            if fresh.last_review_at > 0 && (unix_now() - fresh.last_review_at) < cd {
                                return;
                            }
                        }
                        let label = claimed_triggers
                            .iter()
                            .map(|t| t.as_str())
                            .collect::<Vec<_>>()
                            .join("+");
                        if let Err(err) = runner
                            .execute_self_review_claimed(
                                target,
                                &label,
                                &claimed_triggers,
                                None,
                                false,
                                false,
                            )
                            .await
                        {
                            warn!(
                                profile = %runner.profile_name,
                                chat_id = target.chat_id,
                                error = %err,
                                "automatic self-review failed"
                            );
                        }
                    }
                },
            )
            .await;
    }

    /// Hook called by `JobManager` right after delivering a background job report.
    pub async fn post_process_background_job_learning(
        self: &Arc<Self>,
        chat_id: i64,
        thread_id: Option<i64>,
        workspace: &Path,
        before_snap: &WorkspaceLearningSnapshot,
        tool_calls: u32,
        succeeded: bool,
    ) {
        let target = ChatTarget::new(chat_id, thread_id);
        let scope_key = self.session_profile_key(target.thread_id);
        self.finalize_turn_learning(
            &scope_key,
            target,
            workspace,
            before_snap,
            "delegate",
            tool_calls,
            succeeded,
            true,
        )
        .await;
    }

    async fn deliver_learning_notifications(
        &self,
        target: ChatTarget,
        diff: &LearningDiffSummary,
        send_badge: bool,
    ) {
        let Some(ref tg) = self.tg else {
            return;
        };
        if target.chat_id == 0 {
            return;
        }
        if send_badge {
            if let Some(ref badge) = diff.badge_text {
                let _ = tg
                    .send_message_in_thread(target.chat_id, badge, false, None, target.thread_id)
                    .await;
            }
        }
        let now = unix_now();
        for prop in &diff.proposals {
            let token = new_rule_proposal_token();
            let row = PendingRuleProposalRow {
                token: token.clone(),
                profile_name: self.profile_name.clone(),
                chat_id: target.chat_id,
                target_file: prop.target_file.clone(),
                proposal_path: prop.rel_path.clone(),
                rationale: prop.rationale.clone(),
                diff_preview: prop.diff_preview.clone(),
                status: "pending".to_string(),
                created_at: now,
                expires_at: now + RULE_PROPOSAL_TTL_SECS,
            };
            if self.db.insert_pending_rule_proposal(row.clone()).await.is_ok() {
                let html = format_rule_proposal_card_html(&row);
                let buttons = rule_proposal_buttons(&token);
                let _ = tg
                    .send_html_with_keyboard_in_thread(
                        target.chat_id,
                        &html,
                        &buttons,
                        None,
                        target.thread_id,
                    )
                    .await;
            }
        }
    }

    /// Trigger an immediate manual self-review (used by Telegram `/refine`, HTTP `/review`, and `tau review`).
    pub async fn run_self_review_now(
        self: &Arc<Self>,
        chat_id: i64,
        thread_id: Option<i64>,
        trigger_kind: &str,
        focus: Option<String>,
        consolidate: bool,
        notify_if_no_changes: bool,
    ) -> Result<SelfReviewRunSummary> {
        let target = ChatTarget::new(chat_id, thread_id);
        let scope_key = self.session_profile_key(target.thread_id);
        if !self
            .review_scheduler
            .try_claim_manual(&scope_key, target.chat_id)
            .await
        {
            anyhow::bail!("a self-review is already in progress for '{}'", self.profile_name);
        }
        let res = self
            .execute_self_review_claimed(
                target,
                trigger_kind,
                &[ReviewTriggerKind::Manual],
                focus,
                consolidate,
                notify_if_no_changes,
            )
            .await;
        self.review_scheduler.finish(&scope_key, target.chat_id).await;
        res
    }

    async fn execute_self_review_claimed(
        self: &Arc<Self>,
        target: ChatTarget,
        trigger_kind: &str,
        triggers: &[ReviewTriggerKind],
        focus: Option<String>,
        consolidate: bool,
        notify_if_no_changes: bool,
    ) -> Result<SelfReviewRunSummary> {
        let scope_key = self.session_profile_key(target.thread_id);
        let session_row = self
            .load_or_default_session_for_scope(&scope_key, target.chat_id)
            .await?;
        let workspace = self.effective_workspace(&session_row)?;
        let cfg = &self.profile_cfg.self_review;
        let review_id = new_review_id();
        let today = self.today_ymd_in_hub_tz();

        let recent_turns = if let Some(ref mem) = self.memory {
            let mem_clone = Arc::clone(mem);
            let prof = self.profile_name.clone();
            tokio::task::spawn_blocking(move || mem_clone.recent_turns(&prof, 10))
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let recent_jobs = self
            .db
            .list_background_jobs(Some(self.profile_name.clone()), None, 5)
            .await
            .unwrap_or_default();

        let ws_skills = workspace.clone();
        let existing_skills = tokio::task::spawn_blocking(move || list_workspace_skills(&ws_skills))
            .await
            .unwrap_or_default();

        let prompt = build_self_review_prompt(&SelfReviewPromptInput {
            review_id: &review_id,
            trigger_kind,
            today_ymd: &today,
            focus: focus.as_deref(),
            consolidate,
            protect_agents_md: cfg.protect_agents_md,
            recent_turns: &recent_turns,
            recent_jobs: &recent_jobs,
            existing_skills: &existing_skills,
        })?;

        let state_dir = state_dir_from_db_path(&self.config.state_db_path)?;
        let ws_snap = workspace.clone();
        let rid_snap = review_id.clone();
        let keep_snaps = cfg.keep_snapshots;
        let snapshot_dir = tokio::task::spawn_blocking(move || {
            create_review_snapshot(&state_dir, &rid_snap, &ws_snap, keep_snaps)
        })
        .await
        .context("review snapshot task panicked")??;

        let agents_before = if cfg.protect_agents_md {
            std::fs::read_to_string(workspace.join("AGENTS.md")).ok()
        } else {
            None
        };

        let ws_before = workspace.clone();
        let before_snap = tokio::task::spawn_blocking(move || {
            WorkspaceLearningSnapshot::capture(&ws_before)
        })
        .await
        .unwrap_or_default();

        let review_token = self
            .review_scheduler
            .current_in_flight_token(&scope_key, target.chat_id)
            .await;

        let review_backend = self.profile_cfg.effective_self_review_backend();
        let run_res = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id: target.chat_id,
                    thread_id: target.thread_id,
                    session_scope: scope_key.clone(),
                    is_private_chat: false,
                    reply_to: None,
                    origin: "self_review".to_string(),
                    turn_key: TurnKey::Job(format!("review-{review_id}")),
                    process_key: Some(format!("{}::review:{review_id}", self.profile_name)),
                    preferred_backend: Some(review_backend),
                    persist_session: false,
                    allow_failover: true,
                    allow_fresh_on_load_fail: true,
                    stream_to_telegram: false,
                    send_final_reply_to_telegram: false,
                    send_typing: false,
                    close_session_on_finish: true,
                    job_id: Some(review_id.clone()),
                    allow_mode_override: false,
                    timeout_secs_override: Some(cfg.max_review_timeout_secs.max(10)),
                    reuse_session: None,
                    resume_vendor_session_id: None,
                    interrupt_flag: review_token.as_ref().map(|t| Arc::clone(&t.cancel_flag)),
                    interrupt_notify: review_token.as_ref().map(|t| Arc::clone(&t.cancel_notify)),
                    use_worker_permissions: true,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
                    already_injected_intent_ids: None,
                },
                PromptInput {
                    text: prompt,
                    attachments: Vec::new(),
                },
                &session_row,
                &workspace,
            )
            .await?;

        // Defense-in-depth: if protect_agents_md = true and AGENTS.md was altered directly, restore it.
        if cfg.protect_agents_md {
            let agents_path = workspace.join("AGENTS.md");
            let agents_after = std::fs::read_to_string(&agents_path).ok();
            if agents_before != agents_after {
                warn!(
                    profile = %self.profile_name,
                    review_id = %review_id,
                    "self-review modified protected AGENTS.md directly; restoring from snapshot"
                );
                match agents_before {
                    Some(orig) => {
                        let _ = std::fs::write(&agents_path, orig);
                    }
                    None => {
                        let _ = std::fs::remove_file(&agents_path);
                    }
                }
            }
        }

        // If an interactive user message preempted this in-flight background self-review,
        // exit cleanly without resetting counters so the deferred triggers run on the next idle window.
        if review_token
            .as_ref()
            .is_some_and(|t| t.preempted.load(Ordering::SeqCst))
        {
            let _ = std::fs::remove_dir_all(&snapshot_dir);
            info!(
                profile = %self.profile_name,
                chat_id = target.chat_id,
                review_id = %review_id,
                "in-flight self-review preempted by interactive user activity; deferred"
            );
            return Ok(SelfReviewRunSummary {
                review_id,
                trigger_kind: trigger_kind.to_string(),
                changed: false,
                summary: "deferred: preempted by interactive user activity".to_string(),
                changed_files: Vec::new(),
                proposals_created: 0,
            });
        }

        let ws_after = workspace.clone();
        let after_snap = tokio::task::spawn_blocking(move || {
            WorkspaceLearningSnapshot::capture(&ws_after)
        })
        .await
        .unwrap_or_default();

        let diff = diff_learning_snapshots(&before_snap, &after_snap, cfg.notifications, true);
        let now = unix_now();
        let last_turn_id = recent_turns.last().map(|t| t.id);

        let reset_mem = triggers.contains(&ReviewTriggerKind::MemoryInterval)
            || triggers.contains(&ReviewTriggerKind::Manual)
            || diff.as_ref().map(|d| d.memory_changed).unwrap_or(false);
        let reset_skill = triggers.contains(&ReviewTriggerKind::SkillInterval)
            || triggers.contains(&ReviewTriggerKind::ComplexJob)
            || triggers.contains(&ReviewTriggerKind::Manual)
            || diff.as_ref().map(|d| d.skill_changed).unwrap_or(false);

        let _ = self
            .db
            .reset_review_counters(
                scope_key.clone(),
                target.chat_id,
                reset_mem,
                reset_skill,
                last_turn_id,
                Some(now),
            )
            .await;

        let reply_is_no_reply = run_res
            .output
            .as_deref()
            .map(is_no_reply)
            .unwrap_or(false);

        if let Some(ref d) = diff {
            if let Some(ref mem) = self.memory {
                let mem_clone = Arc::clone(mem);
                let prof = self.profile_name.clone();
                let ws_re = workspace.clone();
                tokio::task::spawn_blocking(move || {
                    let _ = mem_clone.reindex_workspace(&prof, &ws_re);
                });
            }

            let summary = d
                .badge_text
                .clone()
                .unwrap_or_else(|| format!("Updated {} file(s)", d.changed_files.len()));

            let _ = self
                .db
                .insert_self_review_ledger(SelfReviewLedgerRow {
                    id: review_id.clone(),
                    profile_name: scope_key,
                    chat_id: target.chat_id,
                    trigger_kind: trigger_kind.to_string(),
                    summary: summary.clone(),
                    changed_files_json: serde_json::to_string(&d.changed_files)
                        .unwrap_or_else(|_| "[]".to_string()),
                    snapshot_dir: Some(snapshot_dir.display().to_string()),
                    created_at: now,
                })
                .await;

            self.deliver_learning_notifications(target, d, true).await;

            Ok(SelfReviewRunSummary {
                review_id,
                trigger_kind: trigger_kind.to_string(),
                changed: true,
                summary,
                changed_files: d.changed_files.clone(),
                proposals_created: d.proposals.len(),
            })
        } else {
            // No files changed -> clean up unused snapshot dir and suppress Telegram spam!
            let _ = std::fs::remove_dir_all(&snapshot_dir);
            let summary = if reply_is_no_reply {
                "NO_REPLY (no changes)".to_string()
            } else {
                "No workspace changes".to_string()
            };
            let _ = self
                .db
                .insert_self_review_ledger(SelfReviewLedgerRow {
                    id: review_id.clone(),
                    profile_name: scope_key,
                    chat_id: target.chat_id,
                    trigger_kind: trigger_kind.to_string(),
                    summary: summary.clone(),
                    changed_files_json: "[]".to_string(),
                    snapshot_dir: None,
                    created_at: now,
                })
                .await;

            if notify_if_no_changes && target.chat_id != 0 {
                if let Some(ref tg) = self.tg {
                    let _ = tg
                        .send_message_in_thread(
                            target.chat_id,
                            "✨ Self-review complete — no changes needed.",
                            false,
                            None,
                            target.thread_id,
                        )
                        .await;
                }
            }

            Ok(SelfReviewRunSummary {
                review_id,
                trigger_kind: trigger_kind.to_string(),
                changed: false,
                summary,
                changed_files: Vec::new(),
                proposals_created: 0,
            })
        }
    }

}

/// Compute the ordered candidate backend list for a turn before origin/cooldown filtering.
///
/// For worker/delegate origins (`is_worker || origin in {"delegate", "kanban", "self_review"}`),
/// `worker_backend` and `fallback_backends` are placed ahead of `primary_backend` so worker
/// failover never silently downgrades onto a lightweight chat/orchestrator primary backend.
pub fn candidate_backend_order(
    profile_cfg: &ProfileConfig,
    origin: &str,
    is_worker: bool,
    preferred: &str,
    allow_failover: bool,
) -> Vec<String> {
    let mut raw_order = vec![preferred.to_string()];
    if !allow_failover {
        return raw_order;
    }

    let worker_origin = is_worker || matches!(origin, "delegate" | "kanban" | "self_review");
    if worker_origin {
        if let Some(ref wb) = profile_cfg.worker_backend {
            if !raw_order.contains(wb) {
                raw_order.push(wb.clone());
            }
        }
        for fb in &profile_cfg.fallback_backends {
            if !raw_order.contains(fb) {
                raw_order.push(fb.clone());
            }
        }
        if !raw_order.contains(&profile_cfg.primary_backend) {
            raw_order.push(profile_cfg.primary_backend.clone());
        }
    } else {
        if !raw_order.contains(&profile_cfg.primary_backend) {
            raw_order.push(profile_cfg.primary_backend.clone());
        }
        for fb in &profile_cfg.fallback_backends {
            if !raw_order.contains(fb) {
                raw_order.push(fb.clone());
            }
        }
    }
    raw_order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::{find_allow_once_option, find_reject_option};

    #[test]
    fn orchestrator_empty_turn_notice_replaces_silent_no_text_response() {
        let msg = format_orchestrator_empty_turn_notice(
            "main",
            &[("run_command".to_string(), "cargo test --locked".to_string())],
        );
        assert!(msg.contains("Orchestrator mode auto-denied"));
        assert!(msg.contains("`run_command` (`cargo test --locked`)"));
        assert!(msg.contains("tau delegate --profile main --prompt"));
        assert!(msg.contains("/bg"));
        assert!(!msg.contains("(no text response)"));
    }

    #[test]
    fn policy_denial_empty_turn_notice_formats_deduplicated_summary() {
        let msg = format_policy_denial_empty_turn_notice(&[
            ("run_command".to_string(), "git push".to_string()),
            ("run_command".to_string(), "git push".to_string()),
        ]);
        assert!(msg.contains("Permission policy auto-denied `run_command` (`git push`)"));
        assert!(!msg.contains("(no text response)"));
    }

    #[test]
    fn find_allow_once_option_never_selects_allow_always() {
        let only_always = vec![
            PermissionOption {
                option_id: "always".into(),
                name: "Always Allow".into(),
                kind: "allow_always".into(),
            },
            PermissionOption {
                option_id: "deny".into(),
                name: "Deny".into(),
                kind: "reject_once".into(),
            },
        ];
        assert!(
            find_allow_once_option(&only_always).is_none(),
            "must never select allow_always when allow_once is absent"
        );

        let with_once = vec![
            PermissionOption {
                option_id: "always".into(),
                name: "Always Allow".into(),
                kind: "allow_always".into(),
            },
            PermissionOption {
                option_id: "allow".into(),
                name: "Allow".into(),
                kind: "allow_once".into(),
            },
            PermissionOption {
                option_id: "deny".into(),
                name: "Deny".into(),
                kind: "reject_once".into(),
            },
        ];
        assert_eq!(
            find_allow_once_option(&with_once).map(|o| o.option_id.as_str()),
            Some("allow")
        );
        assert_eq!(
            find_reject_option(&with_once).map(|o| o.option_id.as_str()),
            Some("deny")
        );
    }

    #[test]
    fn candidate_backend_order_prefers_worker_and_fallbacks_ahead_of_primary_for_worker_origins() {
        let profile: ProfileConfig = toml::from_str(
            r#"
enabled = true
workspace = "/tmp/ws"
primary_backend = "agy_neon_low"
worker_backend = "agy_neon_high"
fallback_backends = ["agy_claude_sonnet", "claude_pro"]
"#,
        )
        .unwrap();

        // Worker delegate failover must prefer worker_backend & fallback_backends ahead of lightweight primary_backend
        assert_eq!(
            candidate_backend_order(&profile, "delegate", true, "agy_neon_high", true),
            vec!["agy_neon_high", "agy_claude_sonnet", "claude_pro", "agy_neon_low"]
        );
        // When a delegate/worker job prefers a different backend, worker_backend comes right after it, before primary_backend
        assert_eq!(
            candidate_backend_order(&profile, "delegate", true, "agy_claude_sonnet", true),
            vec!["agy_claude_sonnet", "agy_neon_high", "claude_pro", "agy_neon_low"]
        );
        // Explicit backend_override sets allow_failover = false -> never substitutes another backend
        assert_eq!(
            candidate_backend_order(&profile, "delegate", true, "agy_claude_sonnet", false),
            vec!["agy_claude_sonnet"]
        );
        // Interactive main chat (non-worker) keeps primary_backend ahead of fallback_backends
        assert_eq!(
            candidate_backend_order(&profile, "telegram", false, "agy_claude_sonnet", true),
            vec!["agy_claude_sonnet", "agy_neon_low", "claude_pro"]
        );
    }
}
