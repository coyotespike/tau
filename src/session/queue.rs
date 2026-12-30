//! Per-chat inbound message handling, prompt queuing, synthetic turn draining, and polling loop.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::watch;
use tracing::{error, info, warn};

use crate::backend::PromptInput;
use crate::config::TelegramProfileConfig;
use crate::db::unix_now;
use crate::http::is_no_reply;
use crate::jobs::format_context_bridge_lines;
use crate::self_review::WorkspaceLearningSnapshot;
use crate::telegram::{is_authorized_message, normalize_thread_id, InlineButton, TgMessage};

use super::*;

/// Default cap on messages coalesced into a single inbound burst batch.
pub const INBOUND_BATCH_MAX_MESSAGES: usize = 12;
/// Default cap on characters coalesced into a single inbound burst batch.
pub const INBOUND_BATCH_MAX_CHARS: usize = 50_000;

/// Tunable inbound burst-batching parameters for idle Telegram chats.
/// Slash commands always bypass burst batching immediately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InboundBatchSettings {
    /// Quiet window after the most recent message before flushing (0 disables batching).
    pub coalesce_ms: u64,
    /// Maximum total wall-clock wait since the first message in the burst.
    pub max_wait_ms: u64,
    /// Extended quiet window when any message in the burst carries media/album attachments.
    pub media_grace_ms: u64,
    pub max_messages: usize,
    pub max_chars: usize,
}

impl Default for InboundBatchSettings {
    fn default() -> Self {
        Self {
            coalesce_ms: 300,
            max_wait_ms: 1_500,
            media_grace_ms: 500,
            max_messages: INBOUND_BATCH_MAX_MESSAGES,
            max_chars: INBOUND_BATCH_MAX_CHARS,
        }
    }
}

impl InboundBatchSettings {
    pub fn from_telegram_config(cfg: &TelegramProfileConfig) -> Self {
        Self {
            coalesce_ms: cfg.inbound_batch_coalesce_ms,
            max_wait_ms: cfg.inbound_batch_max_wait_ms,
            media_grace_ms: cfg.inbound_batch_media_grace_ms,
            max_messages: INBOUND_BATCH_MAX_MESSAGES,
            max_chars: INBOUND_BATCH_MAX_CHARS,
        }
    }
}

/// Compute how long to wait before flushing the current idle inbound burst buffer.
/// Returns `Duration::ZERO` when batching is disabled, caps are hit, or `max_wait_ms` elapsed.
pub fn compute_burst_wait(
    settings: InboundBatchSettings,
    first_at: Instant,
    now: Instant,
    msg_count: usize,
    total_chars: usize,
    has_media: bool,
) -> Duration {
    if settings.coalesce_ms == 0
        || msg_count >= settings.max_messages.max(1)
        || total_chars >= settings.max_chars.max(1)
    {
        return Duration::ZERO;
    }
    let elapsed_ms = now.saturating_duration_since(first_at).as_millis() as u64;
    let effective_max_ms = settings
        .max_wait_ms
        .max(settings.coalesce_ms)
        .max(if has_media { settings.media_grace_ms } else { 0 });
    if elapsed_ms >= effective_max_ms {
        return Duration::ZERO;
    }
    let remaining_max = effective_max_ms - elapsed_ms;
    let debounce_ms = if has_media {
        settings.media_grace_ms.max(settings.coalesce_ms)
    } else {
        settings.coalesce_ms
    };
    Duration::from_millis(debounce_ms.min(remaining_max))
}

fn message_has_media_or_album(msg: &TgMessage) -> bool {
    msg.media_group_id.is_some()
        || msg.photo.as_ref().is_some_and(|p| !p.is_empty())
        || msg.document.is_some()
        || msg.voice.is_some()
}

fn message_text_len(msg: &TgMessage) -> usize {
    msg.text
        .as_deref()
        .or(msg.caption.as_deref())
        .map(str::len)
        .unwrap_or(0)
}

#[derive(Debug)]
pub(super) struct InboundBurstBuffer {
    pub(super) messages: Vec<TgMessage>,
    pub(super) first_at: Instant,
    pub(super) has_media: bool,
    pub(super) total_chars: usize,
    pub(super) generation: u64,
}

#[derive(Debug, Clone)]
pub(super) struct PendingPrompt {
    pub(super) text: String,
    pub(super) attachments: Vec<PathBuf>,
    pub(super) last_message_id: i64,
    pub(super) busy_notice_msg_id: Option<i64>,
    pub(super) prompt_count: usize,
    pub(super) is_private_chat: bool,
}

#[derive(Debug)]
pub(super) struct PendingSyntheticTurn {
    pub(super) job_ids: Vec<String>,
    pub(super) text: String,
    pub(super) fallback_messages: Vec<String>,
    pub(super) done_txs: Vec<tokio::sync::oneshot::Sender<SyntheticTurnOutcome>>,
}

#[derive(Default)]
pub(super) struct ChatQueueState {
    pub(super) running: bool,
    pub(super) pending: Option<PendingPrompt>,
    pub(super) pending_synthetic: Option<PendingSyntheticTurn>,
    pub(super) inbound_burst: Option<InboundBurstBuffer>,
}

pub(super) enum DrainTurnItem {
    User {
        prompt: PromptInput,
        reply_to: Option<i64>,
        is_private_chat: bool,
    },
    Synthetic(PendingSyntheticTurn),
}

impl ProfileRunner {
    /// Control-plane bypass: `/cancel`, `/status`, `/usage`, `/pause`, `/resume_hub`, `/update`, and `callback_query`
    /// execute IMMEDIATELY without waiting for any active turn lock (P0-6 / §4.1).
    pub async fn handle_telegram_message(self: &Arc<Self>, msg: TgMessage) {
        if !is_authorized_message(&msg, &self.config.allowed_users, self.allowed_group_chats()) {
            warn!(
                profile = %self.profile_name,
                chat_id = msg.chat.id,
                chat_type = %msg.chat.chat_type,
                from_id = ?msg.from.as_ref().map(|u| u.id),
                "dropping unauthorized or non-allowed Telegram message"
            );
            return;
        }

        let chat_id = msg.chat.id;
        let thread_id = normalize_thread_id(msg.message_thread_id);
        let is_private_chat = msg.chat.chat_type == "private";
        let scope_key = self.session_profile_key(thread_id);
        let raw_text = msg.text.as_deref().unwrap_or("").trim();

        // Any live human activity resets pending automatic self-review settle timers.
        self.review_scheduler.bump_activity(&scope_key, chat_id).await;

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

            if self
                .try_handle_command(
                    chat_id,
                    thread_id,
                    is_private_chat,
                    msg.from.as_ref().map(|u| u.id),
                    &cmd,
                    arg,
                    msg.message_id,
                )
                .await
            {
                return;
            }
        }

        // Best-effort non-blocking reaction ack (e.g. 👀) on receipt of user prompt
        if let (Some(ref tg), Some(emoji)) = (
            &self.tg,
            self.profile_cfg
                .telegram
                .as_ref()
                .and_then(|t| t.effective_ack_reaction())
                .map(str::to_string),
        ) {
            let tg_ack = Arc::clone(tg);
            let mid = msg.message_id;
            tokio::spawn(async move {
                let _ = tg_ack.set_message_reaction(chat_id, mid, &emoji).await;
            });
        }

        // Enqueue prompt execution in a spawned task so `getUpdates` loop never blocks!
        // When the chat is idle (`!entry.running`) and burst batching is enabled, debounce
        // rapid multi-message bursts and media-group albums into a single turn instead of
        // starting prematurely on fragment #1 and spamming `⏳ Queued` cards.
        let batch_settings = self.effective_inbound_batch_settings();
        let target = ChatTarget::new(chat_id, thread_id);
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            let immediate_batch: Option<Vec<TgMessage>> = if batch_settings.coalesce_ms == 0 {
                Some(vec![msg])
            } else {
                let now = Instant::now();
                let mut map = runner.chat_queues.lock().await;
                let entry = map.entry(target).or_default();
                if entry.running {
                    // Busy chat: bypass idle burst buffer and immediately coalesce into `entry.pending`
                    // so queued notices and `busy:bg` / `busy:cancel` buttons react instantaneously.
                    Some(vec![msg])
                } else {
                    let msg_media = message_has_media_or_album(&msg);
                    let msg_len = message_text_len(&msg);
                    let (gen_id, wait, hit_cap) = match entry.inbound_burst.as_mut() {
                        Some(buf) => {
                            buf.messages.push(msg);
                            buf.has_media |= msg_media;
                            buf.total_chars = buf.total_chars.saturating_add(msg_len);
                            buf.generation = buf.generation.wrapping_add(1);
                            let wait = compute_burst_wait(
                                batch_settings,
                                buf.first_at,
                                now,
                                buf.messages.len(),
                                buf.total_chars,
                                buf.has_media,
                            );
                            (buf.generation, wait, wait.is_zero())
                        }
                        None => {
                            let wait = compute_burst_wait(
                                batch_settings,
                                now,
                                now,
                                1,
                                msg_len,
                                msg_media,
                            );
                            entry.inbound_burst = Some(InboundBurstBuffer {
                                messages: vec![msg],
                                first_at: now,
                                has_media: msg_media,
                                total_chars: msg_len,
                                generation: 1,
                            });
                            (1, wait, wait.is_zero())
                        }
                    };
                    if hit_cap {
                        entry.inbound_burst.take().map(|b| b.messages)
                    } else {
                        drop(map);
                        tokio::time::sleep(wait).await;
                        let mut map = runner.chat_queues.lock().await;
                        if let Some(entry) = map.get_mut(&target) {
                            let should_flush = entry.inbound_burst.as_ref().is_some_and(|b| {
                                b.generation == gen_id
                                    || compute_burst_wait(
                                        batch_settings,
                                        b.first_at,
                                        Instant::now(),
                                        b.messages.len(),
                                        b.total_chars,
                                        b.has_media,
                                    )
                                    .is_zero()
                            });
                            if should_flush {
                                entry.inbound_burst.take().map(|b| b.messages)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
            };

            let Some(batch) = immediate_batch else {
                return;
            };
            if batch.is_empty() {
                return;
            }
            if let Err(err) = runner.process_user_prompt_batch(batch).await {
                error!(profile = %runner.profile_name, chat_id, error = %err, "prompt turn failed");
                if let Some(ref tg) = runner.tg {
                    let gloss = crate::retry::gloss_vendor_error("tau", &err.to_string());
                    let _ = tg
                        .send_message_in_thread(chat_id, &gloss, true, None, thread_id)
                        .await;
                }
            }
        });
    }


    pub(super) async fn process_user_prompt_batch(
        self: &Arc<Self>,
        msgs: Vec<TgMessage>,
    ) -> Result<()> {
        let Some(ref tg) = self.tg else {
            return Ok(());
        };
        let Some(last_msg) = msgs.last() else {
            return Ok(());
        };
        let chat_id = last_msg.chat.id;
        let thread_id = normalize_thread_id(last_msg.message_thread_id);
        let is_private_chat = last_msg.chat.chat_type == "private";
        let last_message_id = last_msg.message_id;
        let target = ChatTarget::new(chat_id, thread_id);
        let scope_key = self.session_profile_key(thread_id);
        let reply_to = Some(last_message_id);

        let session_row = self
            .load_or_default_session_for_scope(&scope_key, chat_id)
            .await?;
        let workspace = self.effective_workspace(&session_row)?;

        let mut combined_text = String::new();
        let mut combined_attachments = Vec::new();
        for m in &msgs {
            if let Some(part) = self.extract_prompt(m, &workspace).await? {
                if !part.text.is_empty() {
                    if !combined_text.is_empty() {
                        combined_text.push_str("\n\n");
                    }
                    combined_text.push_str(&part.text);
                }
                combined_attachments.extend(part.attachments);
            }
        }
        if combined_text.is_empty() && combined_attachments.is_empty() {
            return Ok(());
        }
        let prompt_input = PromptInput {
            text: combined_text,
            attachments: combined_attachments,
        };

        let queue_mode = self.effective_queue_mode(target);

        // Atomically claim the chat turn slot or coalesce into PendingPrompt when busy.
        let (run_prompt, send_busy_notice, should_soft_steer, replaced_busy_mid) = {
            let mut map = self.chat_queues.lock().await;
            let entry = map.entry(target).or_default();
            if entry.running {
                if queue_mode == QueueMode::Steer {
                    let old_mid = entry.pending.as_ref().and_then(|p| p.busy_notice_msg_id);
                    entry.pending = Some(PendingPrompt {
                        text: prompt_input.text,
                        attachments: prompt_input.attachments,
                        last_message_id,
                        busy_notice_msg_id: None,
                        prompt_count: msgs.len(),
                        is_private_chat,
                    });
                    (None, false, true, old_mid)
                } else {
                    let is_first = match entry.pending.as_mut() {
                        Some(existing) => {
                            if !prompt_input.text.is_empty() {
                                if !existing.text.is_empty() {
                                    existing.text.push_str("\n\n");
                                }
                                existing.text.push_str(&prompt_input.text);
                            }
                            existing.attachments.extend(prompt_input.attachments);
                            existing.last_message_id = last_message_id;
                            existing.prompt_count += msgs.len();
                            false
                        }
                        None => {
                            entry.pending = Some(PendingPrompt {
                                text: prompt_input.text,
                                attachments: prompt_input.attachments,
                                last_message_id,
                                busy_notice_msg_id: None,
                                prompt_count: msgs.len(),
                                is_private_chat,
                            });
                            true
                        }
                    };
                    (None, is_first, false, None)
                }
            } else {
                entry.running = true;
                (Some(prompt_input), false, false, None)
            }
        };

        let Some(first_prompt) = run_prompt else {
            if should_soft_steer {
                if let Some(mid) = replaced_busy_mid {
                    let _ = tg
                        .edit_message(chat_id, mid, "🔀 Replaced by steering message.", false, true)
                        .await;
                }
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        "🔀 Steering — settling current tool boundary and running your message next on this warm session.",
                        false,
                        Some(last_message_id),
                        thread_id,
                    )
                    .await;
                let _ = self.steer_active_interactive_turn(target).await;
            } else if send_busy_notice {
                let buttons = vec![
                    InlineButton {
                        text: "🔀 Steer now".to_string(),
                        callback_data: format!("busy:{chat_id}:steer"),
                    },
                    InlineButton {
                        text: "🚀 Run in background".to_string(),
                        callback_data: format!("busy:{chat_id}:bg"),
                    },
                    InlineButton {
                        text: "🚫 Cancel current & run now".to_string(),
                        callback_data: format!("busy:{chat_id}:cancel"),
                    },
                ];
                let html = "⏳ <b>Queued (follow-up)</b> — waiting for the current turn to finish.\nSend more messages to append, or choose an action:";
                if let Ok(sent) = tg
                    .send_html_with_keyboard_in_thread(chat_id, html, &buttons, None, thread_id)
                    .await
                {
                    let mut map = self.chat_queues.lock().await;
                    if let Some(pending) = map.get_mut(&target).and_then(|s| s.pending.as_mut()) {
                        pending.busy_notice_msg_id = Some(sent.message_id);
                    }
                }
            }
            return Ok(());
        };

        self.run_interactive_drain_loop(target, is_private_chat, first_prompt, reply_to)
            .await;
        Ok(())
    }

    /// Inject a synthetic background-job completion turn into the originating chat/topic's
    /// main interactive session, queuing behind any in-flight user turn without interrupting it.
    ///
    /// Falls back to posting `fallback_direct_msg` directly to Telegram in the same chat/topic
    /// when the profile has no interactive session or when executing the synthetic turn fails.
    pub async fn inject_job_completion_turn(
        self: &Arc<Self>,
        job_id: String,
        chat_id: i64,
        thread_id: Option<i64>,
        synthetic_prompt: String,
        fallback_direct_msg: String,
    ) -> tokio::sync::oneshot::Receiver<SyntheticTurnOutcome> {
        self.inject_cohort_completion_turn(
            vec![job_id],
            chat_id,
            thread_id,
            synthetic_prompt,
            fallback_direct_msg,
        )
        .await
    }

    /// Inject a single combined synthetic completion turn for one or more jobs (e.g. a parallel
    /// cohort barrier), atomically marking all `job_ids` delivered/injected once completed.
    pub async fn inject_cohort_completion_turn(
        self: &Arc<Self>,
        job_ids: Vec<String>,
        chat_id: i64,
        thread_id: Option<i64>,
        synthetic_prompt: String,
        fallback_direct_msg: String,
    ) -> tokio::sync::oneshot::Receiver<SyntheticTurnOutcome> {
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let target = ChatTarget::new(chat_id, thread_id);

        if chat_id == 0 {
            let _ = done_tx.send(SyntheticTurnOutcome::FallbackDirect { delivered: false });
            return done_rx;
        }

        // Profile has no interactive Telegram session -> fall back immediately to direct post (if tg exists).
        if self.profile_cfg.telegram.is_none() || self.tg.is_none() {
            let delivered = self
                .send_direct_job_fallbacks(
                    target,
                    &job_ids,
                    std::slice::from_ref(&fallback_direct_msg),
                )
                .await;
            let _ = done_tx.send(SyntheticTurnOutcome::FallbackDirect { delivered });
            return done_rx;
        }

        // Track in-flight synthetic job IDs strictly in memory (NEVER flip `injected_to_context = 1`
        // in SQLite before delivery succeeds!) so intervening user turns do not double-bridge while
        // a crash or restart mid-turn leaves `injected_to_context = 0, delivered_to_chat = 0` for
        // startup reconciliation.
        {
            let mut in_flight = self.in_flight_synthetic_jobs.lock().await;
            for jid in &job_ids {
                in_flight.insert(jid.clone());
            }
        }

        let start_now = {
            let mut map = self.chat_queues.lock().await;
            let entry = map.entry(target).or_default();
            if entry.running {
                match entry.pending_synthetic.as_mut() {
                    Some(existing) => {
                        existing.job_ids.extend(job_ids);
                        if !existing.text.is_empty() {
                            existing.text.push_str("\n\n");
                        }
                        existing.text.push_str(&synthetic_prompt);
                        existing.fallback_messages.push(fallback_direct_msg);
                        existing.done_txs.push(done_tx);
                    }
                    None => {
                        entry.pending_synthetic = Some(PendingSyntheticTurn {
                            job_ids,
                            text: synthetic_prompt,
                            fallback_messages: vec![fallback_direct_msg],
                            done_txs: vec![done_tx],
                        });
                    }
                }
                None
            } else {
                entry.running = true;
                Some(PendingSyntheticTurn {
                    job_ids,
                    text: synthetic_prompt,
                    fallback_messages: vec![fallback_direct_msg],
                    done_txs: vec![done_tx],
                })
            }
        };

        if let Some(item) = start_now {
            let runner = Arc::clone(self);
            tokio::spawn(async move {
                runner
                    .run_interactive_drain_loop_item(target, DrainTurnItem::Synthetic(item))
                    .await;
            });
        }

        done_rx
    }

    pub(super) async fn run_interactive_drain_loop(
        self: &Arc<Self>,
        target: ChatTarget,
        initial_private: bool,
        first_prompt: PromptInput,
        first_reply_to: Option<i64>,
    ) {
        self.run_interactive_drain_loop_item(
            target,
            DrainTurnItem::User {
                prompt: first_prompt,
                reply_to: first_reply_to,
                is_private_chat: initial_private,
            },
        )
        .await;
    }

    async fn run_interactive_drain_loop_item(
        self: &Arc<Self>,
        target: ChatTarget,
        first_item: DrainTurnItem,
    ) {
        let mut current = first_item;
        let mut warm_steer_session: Option<SessionHandle> = None;
        loop {
            match current {
                DrainTurnItem::User {
                    prompt,
                    reply_to,
                    is_private_chat,
                } => {
                    match self
                        .run_single_interactive_turn(
                            target,
                            is_private_chat,
                            prompt,
                            reply_to,
                            warm_steer_session.take(),
                        )
                        .await
                    {
                        Ok(steered_session) => {
                            warm_steer_session = steered_session;
                        }
                        Err(err) => {
                            error!(profile = %self.profile_name, chat_id = target.chat_id, error = %err, "prompt turn failed");
                            if let Some(ref tg) = self.tg {
                                let _ = tg
                                    .send_message_in_thread(
                                        target.chat_id,
                                        &format!("⚠️ Turn error: `{err}`"),
                                        true,
                                        None,
                                        target.thread_id,
                                    )
                                    .await;
                            }
                        }
                    }
                }
                DrainTurnItem::Synthetic(item) => {
                    warm_steer_session = None;
                    self.run_single_synthetic_turn(target, item).await;
                }
            }

            let next = {
                let mut map = self.chat_queues.lock().await;
                let entry = map.entry(target).or_default();
                if let Some(p) = entry.pending.take() {
                    Some((Some(p.busy_notice_msg_id), DrainTurnItem::User {
                        prompt: PromptInput {
                            text: p.text,
                            attachments: p.attachments,
                        },
                        reply_to: Some(p.last_message_id),
                        is_private_chat: p.is_private_chat,
                    }))
                } else if let Some(s) = entry.pending_synthetic.take() {
                    Some((None, DrainTurnItem::Synthetic(s)))
                } else {
                    entry.running = false;
                    None
                }
            };

            match next {
                Some((busy_mid_opt, item)) => {
                    if let (Some(ref tg), Some(Some(mid))) = (&self.tg, busy_mid_opt) {
                        let _ = tg
                            .edit_message(target.chat_id, mid, "▶️ Starting queued message…", false, true)
                            .await;
                    }
                    current = item;
                }
                None => break,
            }
        }
    }

    async fn run_single_synthetic_turn(
        self: &Arc<Self>,
        target: ChatTarget,
        item: PendingSyntheticTurn,
    ) {
        let chat_id = target.chat_id;
        let thread_id = target.thread_id;
        let scope_key = self.session_profile_key(thread_id);
        let is_private_chat = chat_id > 0;
        let lock = self.chat_lock(target).await;
        let _guard = lock.lock().await;

        if self.jobs.is_shutting_down() {
            info!(
                profile = %self.profile_name,
                chat_id,
                thread_id = ?thread_id,
                jobs = ?item.job_ids,
                "daemon shutting down; deferring synthetic job completion turn to startup reconciliation"
            );
            {
                let mut in_flight = self.in_flight_synthetic_jobs.lock().await;
                for jid in &item.job_ids {
                    in_flight.remove(jid);
                }
            }
            for tx in item.done_txs {
                let _ = tx.send(SyntheticTurnOutcome::FallbackDirect { delivered: false });
            }
            return;
        }

        let run_attempt: Result<BackgroundJobRunResult> = async {
            let mut session_row = self
                .load_or_default_session_for_scope(&scope_key, chat_id)
                .await?;
            let workspace = self.effective_workspace(&session_row)?;
            session_row.last_activity_at = unix_now();
            self.db.upsert_session(session_row.clone()).await?;

            self.execute_turn_with_failover(
                TurnOptions {
                    chat_id,
                    thread_id,
                    session_scope: scope_key.clone(),
                    is_private_chat,
                    reply_to: None,
                    origin: "job_completion".to_string(),
                    turn_key: TurnKey::Interactive(target),
                    process_key: None,
                    preferred_backend: None,
                    persist_session: true,
                    allow_failover: true,
                    allow_fresh_on_load_fail: true,
                    stream_to_telegram: false,
                    send_final_reply_to_telegram: false,
                    send_typing: false,
                    close_session_on_finish: false,
                    job_id: None,
                    allow_mode_override: true,
                    timeout_secs_override: None,
                    reuse_session: None,
                    resume_vendor_session_id: None,
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: false,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
                    already_injected_intent_ids: None,
                },
                PromptInput {
                    text: item.text.clone(),
                    attachments: Vec::new(),
                },
                &session_row,
                &workspace,
            )
            .await
        }
        .await;

        let outcome = match run_attempt {
            Ok(res) if !res.failed && !res.timed_out && !res.cancelled => {
                let reply_text = res.output.unwrap_or_default();
                if res.empty_output || is_empty_job_output(&reply_text) {
                    if self.jobs.is_shutting_down() {
                        info!(
                            profile = %self.profile_name,
                            chat_id,
                            thread_id = ?thread_id,
                            jobs = ?item.job_ids,
                            "daemon shutting down during empty synthetic completion turn; skipping direct Telegram fallback"
                        );
                        SyntheticTurnOutcome::FallbackDirect { delivered: false }
                    } else {
                        warn!(
                            profile = %self.profile_name,
                            chat_id,
                            thread_id = ?thread_id,
                            jobs = ?item.job_ids,
                            "orchestrator synthetic turn returned empty text response; falling back to direct Telegram post"
                        );
                        let delivered = self
                            .send_direct_job_fallbacks(
                                target,
                                &item.job_ids,
                                &item.fallback_messages,
                            )
                            .await;
                        SyntheticTurnOutcome::FallbackDirect { delivered }
                    }
                } else if is_no_reply(&reply_text) {
                    let allow_suppress = self
                        .synthetic_batch_allows_no_reply_suppression(&item.job_ids, &item.text)
                        .await;
                    if !allow_suppress {
                        warn!(
                            profile = %self.profile_name,
                            chat_id,
                            thread_id = ?thread_id,
                            jobs = ?item.job_ids,
                            "overriding NO_REPLY from synthetic turn (fail-closed: not every job in batch has status=completed); posting direct Telegram alert"
                        );
                        let delivered = self
                            .send_direct_job_fallbacks(
                                target,
                                &item.job_ids,
                                &item.fallback_messages,
                            )
                            .await;
                        SyntheticTurnOutcome::FallbackDirect { delivered }
                    } else {
                        info!(
                            profile = %self.profile_name,
                            chat_id,
                            thread_id = ?thread_id,
                            jobs = ?item.job_ids,
                            "suppressed NO_REPLY from background-job orchestrator turn"
                        );
                        for jid in &item.job_ids {
                            let _ = self
                                .db
                                .update_background_job_delivery(jid.clone(), true, true)
                                .await;
                        }
                        SyntheticTurnOutcome::SuppressedNoReply
                    }
                } else if let Some(ref tg) = self.tg {
                    let req = crate::outbox::OutboxEnqueueRequest::immediate(
                        self.profile_name.clone(),
                        chat_id,
                        thread_id,
                        "interactive",
                        reply_text.clone(),
                    );
                    match crate::outbox::deliver_or_enqueue(&self.db, Some(tg), req).await {
                        Ok(outcome) if outcome.is_delivered_or_queued() => {
                            for jid in &item.job_ids {
                                let _ = self
                                    .db
                                    .update_background_job_delivery(jid.clone(), true, true)
                                    .await;
                            }
                            SyntheticTurnOutcome::Replied
                        }
                        Ok(outcome) => {
                            warn!(
                                profile = %self.profile_name,
                                chat_id,
                                outcome = ?outcome,
                                "permanent delivery failure sending orchestrator reply for background job; falling back to direct post"
                            );
                            let delivered = self
                                .send_direct_job_fallbacks(
                                    target,
                                    &item.job_ids,
                                    &item.fallback_messages,
                                )
                                .await;
                            SyntheticTurnOutcome::FallbackDirect { delivered }
                        }
                        Err(err) => {
                            warn!(
                                profile = %self.profile_name,
                                chat_id,
                                error = %err,
                                "failed enqueuing orchestrator reply for background job; falling back to direct post"
                            );
                            let delivered = self
                                .send_direct_job_fallbacks(
                                    target,
                                    &item.job_ids,
                                    &item.fallback_messages,
                                )
                                .await;
                            SyntheticTurnOutcome::FallbackDirect { delivered }
                        }
                    }
                } else {
                    SyntheticTurnOutcome::FallbackDirect { delivered: false }
                }
            }
            Ok(res) => {
                if self.jobs.is_shutting_down() {
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        failed = res.failed,
                        timed_out = res.timed_out,
                        cancelled = res.cancelled,
                        jobs = ?item.job_ids,
                        "daemon shutting down during interrupted synthetic completion turn; skipping direct Telegram fallback"
                    );
                    SyntheticTurnOutcome::FallbackDirect { delivered: false }
                } else {
                    warn!(
                        profile = %self.profile_name,
                        chat_id,
                        failed = res.failed,
                        timed_out = res.timed_out,
                        cancelled = res.cancelled,
                        jobs = ?item.job_ids,
                        "orchestrator synthetic turn did not complete cleanly; falling back to direct Telegram post"
                    );
                    let delivered = self
                        .send_direct_job_fallbacks(target, &item.job_ids, &item.fallback_messages)
                        .await;
                    SyntheticTurnOutcome::FallbackDirect { delivered }
                }
            }
            Err(err) => {
                if self.jobs.is_shutting_down() {
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        error = %err,
                        jobs = ?item.job_ids,
                        "daemon shutting down during synthetic completion turn error; skipping direct Telegram fallback"
                    );
                    SyntheticTurnOutcome::FallbackDirect { delivered: false }
                } else {
                    warn!(
                        profile = %self.profile_name,
                        chat_id,
                        error = %err,
                        jobs = ?item.job_ids,
                        "orchestrator synthetic turn errored; falling back to direct Telegram post"
                    );
                    let delivered = self
                        .send_direct_job_fallbacks(target, &item.job_ids, &item.fallback_messages)
                        .await;
                    SyntheticTurnOutcome::FallbackDirect { delivered }
                }
            }
        };

        {
            let mut in_flight = self.in_flight_synthetic_jobs.lock().await;
            for jid in &item.job_ids {
                in_flight.remove(jid);
            }
        }

        for tx in item.done_txs {
            let _ = tx.send(outcome);
        }
    }

    /// Fail-closed gate for suppressing `NO_REPLY` on synthetic job-completion wakeups:
    /// returns `true` ONLY when `job_ids` is non-empty, EVERY job row exists in SQLite with
    /// `status == "completed"`, AND the synthetic header text contains no failure/interruption
    /// indicator (secondary veto). Any unknown/non-completed status (e.g. `failed`, `timed_out`,
    /// `interrupted`, `cancelled`, future statuses) or missing/unreadable DB row fails closed.
    async fn synthetic_batch_allows_no_reply_suppression(
        &self,
        job_ids: &[String],
        synthetic_text: &str,
    ) -> bool {
        if job_ids.is_empty() {
            return false;
        }
        for jid in job_ids {
            match self.db.get_background_job(jid.clone()).await {
                Ok(Some(row)) if row.status == "completed" => {}
                _ => return false,
            }
        }
        // Secondary veto: header scan rejects any failure/timeout/interrupted/cancelled line.
        let header_has_failure = synthetic_text.lines().any(|line| {
            let trimmed = line.trim();
            trimmed.starts_with("[Background job ")
                && (trimmed.contains(" failed in ")
                    || trimmed.contains(" timed_out in ")
                    || trimmed.contains(" interrupted]")
                    || trimmed.contains(" interrupted in ")
                    || trimmed.contains(" cancelled in ")
                    || trimmed.contains(" cancelled]"))
        });
        !header_has_failure
    }

    async fn send_direct_job_fallbacks(
        &self,
        target: ChatTarget,
        job_ids: &[String],
        fallback_messages: &[String],
    ) -> bool {
        if self.jobs.is_shutting_down() {
            info!(
                profile = %self.profile_name,
                chat_id = target.chat_id,
                thread_id = ?target.thread_id,
                jobs = ?job_ids,
                "daemon shutting down; skipping direct job fallback Telegram post"
            );
            return false;
        }
        let Some(ref tg) = self.tg else {
            for jid in job_ids {
                let _ = self
                    .db
                    .update_background_job_delivery(jid.clone(), false, false)
                    .await;
            }
            return false;
        };
        let mut all_ok = true;
        for (idx, msg) in fallback_messages.iter().enumerate() {
            let req = crate::outbox::OutboxEnqueueRequest::immediate(
                self.profile_name.clone(),
                target.chat_id,
                target.thread_id,
                "job_fallback",
                msg.clone(),
            );
            let ok = crate::outbox::deliver_or_enqueue(&self.db, Some(tg), req)
                .await
                .map(|o| o.is_delivered_or_queued())
                .unwrap_or(false);
            if !ok {
                all_ok = false;
            }
            if let Some(jid) = job_ids.get(idx) {
                let _ = self
                    .db
                    .update_background_job_delivery(jid.clone(), ok, false)
                    .await;
            }
        }
        // If a single combined fallback message covered multiple cohort job IDs, mark all of them.
        if fallback_messages.len() == 1 && job_ids.len() > 1 {
            for jid in job_ids.iter().skip(1) {
                let _ = self
                    .db
                    .update_background_job_delivery(jid.clone(), all_ok, false)
                    .await;
            }
        }
        all_ok
    }

    async fn run_single_interactive_turn(
        self: &Arc<Self>,
        target: ChatTarget,
        is_private_chat: bool,
        mut prompt_input: PromptInput,
        reply_to: Option<i64>,
        reuse_session: Option<SessionHandle>,
    ) -> Result<Option<SessionHandle>> {
        let chat_id = target.chat_id;
        let thread_id = target.thread_id;
        let scope_key = self.session_profile_key(thread_id);
        let lock = self.chat_lock(target).await;
        let _guard = lock.lock().await;

        let mut session_row = self
            .load_or_default_session_for_scope(&scope_key, chat_id)
            .await?;
        let workspace = self.effective_workspace(&session_row)?;
        let now = unix_now();
        if self.profile_cfg.idle_reset_minutes > 0
            && (now - session_row.last_activity_at)
                > (self.profile_cfg.idle_reset_minutes as i64 * 60)
        {
            let has_vs = self
                .db
                .get_vendor_session(
                    scope_key.clone(),
                    chat_id,
                    session_row.active_backend_id.clone(),
                )
                .await
                .ok()
                .flatten()
                .is_some();

            if should_flush_on_idle_reset(&self.profile_cfg, &session_row, has_vs, now) {
                info!(
                    profile = %self.profile_name,
                    chat_id,
                    turns = session_row.turn_count,
                    "idle_reset_minutes exceeded with sufficient turns; flushing memories before session reset"
                );
                if let Err(err) = self
                    .run_silent_memory_flush_turn(target, &session_row, &workspace)
                    .await
                {
                    warn!(
                        profile = %self.profile_name,
                        chat_id,
                        error = %err,
                        "pre-reset memory flush failed; proceeding with clean session reset"
                    );
                }
            } else {
                info!(profile = %self.profile_name, chat_id, "idle_reset_minutes exceeded; starting fresh session");
            }
            let _ = self
                .db
                .delete_all_vendor_sessions_for_chat(scope_key.clone(), chat_id)
                .await;
            self.clear_session_intent_state(&scope_key, chat_id).await;
            session_row.turn_count = 0;
        }

        // Context bridge: atomically prepend strictly factual user-voice data lines for any
        // newly completed background jobs for this (profile, chat_id), excluding any job IDs
        // currently queued/running in an in-flight synthetic turn so we never double-bridge.
        // Deterministic 0-LLM prospective memory: match standing intents strictly against
        // incoming human user text (skipped on synthetic/trigger/schedule/peer/self-review turns),
        // excluding IDs already injected earlier in this session.
        let session_seen_intents = self.session_injected_intent_ids(&scope_key, chat_id).await;
        let standing_intent_match = crate::memory::match_and_format_standing_intents_excluding(
            &self.db,
            &self.profile_name,
            &prompt_input.text,
            now,
            &session_seen_intents,
        )
        .await;
        let standing_intent_block = if let Some((block, included_ids)) = standing_intent_match {
            self.record_session_injected_intents(&scope_key, chat_id, &included_ids)
                .await;
            Some(block)
        } else {
            None
        };
        let queued_live_intents = self.take_next_turn_live_intents(&scope_key, chat_id).await;
        let queued_live_intent_block =
            crate::memory::format_live_intent_block(&queued_live_intents).map(|(b, _)| b);

        let in_flight_ids: Vec<String> = self
            .in_flight_synthetic_jobs
            .lock()
            .await
            .iter()
            .cloned()
            .collect();
        let mut already_bridged_job_ids: Vec<String> = Vec::new();
        if let Ok(completed_jobs) = self
            .db
            .take_uninjected_completed_jobs_excluding(
                self.profile_name.clone(),
                chat_id,
                in_flight_ids,
            )
            .await
        {
            if !completed_jobs.is_empty() {
                already_bridged_job_ids = completed_jobs.iter().map(|j| j.job_id.clone()).collect();
                let prefix = format_context_bridge_lines(&completed_jobs);
                prompt_input.text = format!("{prefix}\n{}", prompt_input.text);
            }
        }
        if let Some(live_block) = queued_live_intent_block {
            prompt_input.text = format!("{live_block}\n\n{}", prompt_input.text);
        }
        if let Some(intent_block) = standing_intent_block {
            prompt_input.text = format!("{intent_block}\n\n{}", prompt_input.text);
        }

        session_row.last_activity_at = now;
        self.db.upsert_session(session_row.clone()).await?;

        let stream_edits = self
            .profile_cfg
            .telegram
            .as_ref()
            .map(|t| t.stream_edits)
            .unwrap_or(true);

        let before_snap = {
            let ws_snap = workspace.clone();
            tokio::task::spawn_blocking(move || WorkspaceLearningSnapshot::capture(&ws_snap))
                .await
                .unwrap_or_default()
        };

        let run_res = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id,
                    thread_id,
                    session_scope: scope_key.clone(),
                    is_private_chat,
                    reply_to,
                    origin: "telegram".to_string(),
                    turn_key: TurnKey::Interactive(target),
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
                    timeout_secs_override: None,
                    reuse_session,
                    resume_vendor_session_id: None,
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: false,
                    inject_fresh_job_context: true,
                    already_bridged_job_ids,
                    watchdog_pivoted: None,
                    already_injected_intent_ids: None,
                },
                prompt_input,
                &session_row,
                &workspace,
            )
            .await?;

        let steered_warm_session = if run_res.interrupt_cause == Some(InterruptCause::UserSteer) {
            run_res.session.clone()
        } else {
            None
        };
        let ok = !run_res.failed && !run_res.cancelled && !run_res.timed_out;
        self.finalize_turn_learning(
            &scope_key,
            target,
            &workspace,
            &before_snap,
            "telegram",
            run_res.tool_calls,
            ok,
            false,
        )
        .await;
        Ok(steered_warm_session)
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
        crate::chat_update::announce_back_online(tg, &self.config.state_db_path, &self.profile_name)
            .await;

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

pub(super) fn decode_busy_callback_data(data: &str) -> Option<(i64, &str)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inbound_burst_wait_respects_coalesce_media_grace_max_wait_and_caps() {
        let settings = InboundBatchSettings::default();
        let t0 = Instant::now();

        // Normal message: 300ms coalesce
        assert_eq!(
            compute_burst_wait(settings, t0, t0, 1, 20, false),
            Duration::from_millis(300)
        );
        // Media-group / attachment message: 500ms grace
        assert_eq!(
            compute_burst_wait(settings, t0, t0, 1, 20, true),
            Duration::from_millis(500)
        );
        // Clamped to remaining max_wait_ms (1500ms - 1350ms = 150ms)
        assert_eq!(
            compute_burst_wait(
                settings,
                t0,
                t0 + Duration::from_millis(1_350),
                3,
                100,
                false
            ),
            Duration::from_millis(150)
        );
        // Past max_wait_ms -> immediate flush (0ms)
        assert_eq!(
            compute_burst_wait(
                settings,
                t0,
                t0 + Duration::from_millis(1_600),
                3,
                100,
                false
            ),
            Duration::ZERO
        );
        // Message cap or char cap -> immediate flush (0ms)
        assert_eq!(
            compute_burst_wait(settings, t0, t0, settings.max_messages, 100, false),
            Duration::ZERO
        );
        assert_eq!(
            compute_burst_wait(settings, t0, t0, 2, settings.max_chars, false),
            Duration::ZERO
        );
        // Disabled (coalesce_ms == 0) -> immediate flush (0ms)
        let disabled = InboundBatchSettings {
            coalesce_ms: 0,
            ..settings
        };
        assert_eq!(
            compute_burst_wait(disabled, t0, t0, 1, 10, true),
            Duration::ZERO
        );
    }
}

