//! Telegram Bot API client (reqwest rustls), chunk-before-HTML renderer, rate limiter, and attachment hygiene.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::markdown::{
    markdown_to_telegram_html, split_markdown_chunks, split_markdown_for_telegram_html,
};

pub const TELEGRAM_MAX_MESSAGE_CHARS: usize = 4096;
pub const TELEGRAM_CHUNK_MAX_CHARS: usize = 4000;
pub const TELEGRAM_MAX_CALLBACK_DATA_BYTES: usize = 64;
pub const MAX_ATTACHMENT_BYTES: u64 = 20 * 1024 * 1024; // 20 MiB cap (P1-11)
pub const MAX_VIDEO_UPLOAD_BYTES: u64 = 50 * 1024 * 1024; // Telegram Bot API 50 MiB upload cap
pub const MAX_VIDEO_THUMBNAIL_BYTES: u64 = 200 * 1024; // Telegram Bot API 200 KiB thumbnail cap
pub const INBOX_RETENTION_SECS: u64 = 7 * 86_400;

#[derive(Debug, Clone, Deserialize)]
pub struct TgUpdate {
    pub update_id: i64,
    #[serde(default)]
    pub message: Option<TgMessage>,
    #[serde(default)]
    pub callback_query: Option<TgCallbackQuery>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgMessage {
    pub message_id: i64,
    #[serde(default)]
    pub message_thread_id: Option<i64>,
    #[serde(default)]
    pub media_group_id: Option<String>,
    #[serde(default)]
    pub from: Option<TgUser>,
    pub chat: TgChat,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub caption: Option<String>,
    #[serde(default)]
    pub photo: Option<Vec<TgPhotoSize>>,
    #[serde(default)]
    pub document: Option<TgDocument>,
    #[serde(default)]
    pub voice: Option<TgVoice>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgCallbackQuery {
    pub id: String,
    pub from: TgUser,
    #[serde(default)]
    pub message: Option<TgMessage>,
    #[serde(default)]
    pub data: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgUser {
    pub id: i64,
    #[serde(default)]
    pub username: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgChat {
    pub id: i64,
    #[serde(rename = "type")]
    pub chat_type: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgPhotoSize {
    pub file_id: String,
    #[serde(default)]
    pub file_size: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgDocument {
    pub file_id: String,
    #[serde(default)]
    pub file_name: Option<String>,
    #[serde(default)]
    pub file_size: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TgVoice {
    pub file_id: String,
    #[serde(default)]
    pub file_size: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InlineButton {
    pub text: String,
    pub callback_data: String,
}

#[derive(Debug, Deserialize)]
struct TgEnvelope<T> {
    ok: bool,
    result: Option<T>,
    description: Option<String>,
    error_code: Option<i64>,
    parameters: Option<TgErrorParams>,
}

#[derive(Debug, Deserialize)]
struct TgErrorParams {
    retry_after: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TgFileInfo {
    file_path: String,
    #[serde(default)]
    file_size: Option<u64>,
}

/// Normalize Telegram `message_thread_id`:
/// In Telegram forum supergroups, the General topic uses `thread_id == 1` (or omitted).
/// Normalizing `Some(1)` and non-positive values to `None` prevents splitting General topic
/// sessions and avoids Telegram 400 errors on `message_thread_id=1`.
pub fn normalize_thread_id(thread_id: Option<i64>) -> Option<i64> {
    thread_id.filter(|&id| id > 1)
}

/// Canonical topic-aware session key: `"<chat_id>"` for DMs / General topic,
/// or `"<chat_id>:topic:<thread_id>"` for isolated forum topics.
pub fn format_topic_session_key(chat_id: i64, thread_id: Option<i64>) -> String {
    match normalize_thread_id(thread_id) {
        Some(tid) => format!("{chat_id}:topic:{tid}"),
        None => chat_id.to_string(),
    }
}

/// Strictly validates private-chat ownership (P1-3):
/// `chat.type == "private"` AND `from.id ∈ allowed` AND `chat.id ∈ allowed`.
pub fn is_authorized_private_message(msg: &TgMessage, allowed: &HashSet<i64>) -> bool {
    if msg.chat.chat_type != "private" {
        return false;
    }
    let Some(ref from) = msg.from else {
        return false;
    };
    allowed.contains(&from.id) && allowed.contains(&msg.chat.id)
}

/// Validates inbound Telegram messages, allowing either authorized private chats OR
/// explicitly allowlisted forum/supergroup chats when `from.id ∈ allowed_users`.
pub fn is_authorized_message(
    msg: &TgMessage,
    allowed_users: &HashSet<i64>,
    allowed_group_chats: &[i64],
) -> bool {
    if is_authorized_private_message(msg, allowed_users) {
        return true;
    }
    if matches!(msg.chat.chat_type.as_str(), "supergroup" | "group")
        && allowed_group_chats.contains(&msg.chat.id)
    {
        if let Some(ref from) = msg.from {
            return allowed_users.contains(&from.id);
        }
    }
    false
}

pub fn is_authorized_callback(cb: &TgCallbackQuery, allowed: &HashSet<i64>) -> bool {
    if !allowed.contains(&cb.from.id) {
        return false;
    }
    match cb.message {
        Some(ref msg) => msg.chat.chat_type == "private" && allowed.contains(&msg.chat.id),
        None => false,
    }
}

pub fn is_authorized_callback_with_groups(
    cb: &TgCallbackQuery,
    allowed_users: &HashSet<i64>,
    allowed_group_chats: &[i64],
) -> bool {
    if is_authorized_callback(cb, allowed_users) {
        return true;
    }
    if !allowed_users.contains(&cb.from.id) {
        return false;
    }
    match cb.message {
        Some(ref msg) => {
            matches!(msg.chat.chat_type.as_str(), "supergroup" | "group")
                && allowed_group_chats.contains(&msg.chat.id)
        }
        None => false,
    }
}

/// Sanitize an inbound Telegram filename against path traversal and odd characters (P1-11).
pub fn sanitize_filename(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("attachment");
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_start_matches('.');
    let limited: String = trimmed.chars().take(100).collect();
    if limited.is_empty() {
        "attachment".to_string()
    } else {
        limited
    }
}

/// Split Markdown at clean boundaries BEFORE HTML rendering, preserving fenced code blocks across chunks.
pub fn split_message_chunks(text: &str, max_chars: usize) -> Vec<String> {
    split_markdown_chunks(text, max_chars)
}

/// Safe Markdown -> Telegram HTML conversion (escapes all raw HTML first to prevent injection).
pub fn markdown_to_safe_html(input: &str) -> String {
    markdown_to_telegram_html(input)
}

fn is_message_not_modified(err: &anyhow::Error) -> bool {
    err.to_string()
        .to_ascii_lowercase()
        .contains("message is not modified")
}

/// Returns true if a Telegram API error is a 400 Bad Request caused by HTML entity/tag/URL parsing
/// or rendered HTML length, where retrying without `parse_mode` can safely deliver the message.
pub fn is_telegram_html_fallback_error(err: &anyhow::Error) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    if !msg.contains("(code some(400))") {
        return false;
    }
    msg.contains("parse")
        || msg.contains("entit")
        || msg.contains("tag")
        || msg.contains("href")
        || msg.contains("url")
        || msg.contains("too long")
}

/// Priority class for outbound Telegram API calls.
/// `High` calls (final replies, media, approval cards) are paced reliably and retry once on 429.
/// `Expendable` calls (typing indicators, live `sendMessageDraft` frames, streaming preview edits)
/// are dropped/coalesced under rate pressure or whenever high-priority sends are queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendPriority {
    High,
    Expendable,
}

const EXPENDABLE_DRAFT_MIN_GAP_MS: u64 = 800;
const EXPENDABLE_TYPING_MIN_GAP_MS: u64 = 3_500;
const EXPENDABLE_MAX_PER_CHAT_PER_MIN: usize = 15;

#[derive(Default)]
struct FloodBudgetState {
    rate_pressure_until: Option<Instant>,
    per_chat_last_draft: HashMap<i64, Instant>,
    per_chat_last_typing: HashMap<i64, Instant>,
    per_chat_window: HashMap<i64, VecDeque<Instant>>,
}

/// Priority-aware flood controller that protects high-priority final Telegram deliveries from
/// being stalled or rate-limited by expendable streaming drafts and typing indicators.
pub struct DraftFloodController {
    high_priority_waiters: AtomicUsize,
    dropped_expendable: AtomicU64,
    state: std::sync::Mutex<FloodBudgetState>,
}

struct HighPriorityGuard<'a>(&'a DraftFloodController);

impl Drop for HighPriorityGuard<'_> {
    fn drop(&mut self) {
        self.0
            .high_priority_waiters
            .fetch_sub(1, Ordering::Release);
    }
}

impl Default for DraftFloodController {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftFloodController {
    pub fn new() -> Self {
        Self {
            high_priority_waiters: AtomicUsize::new(0),
            dropped_expendable: AtomicU64::new(0),
            state: std::sync::Mutex::new(FloodBudgetState::default()),
        }
    }

    fn begin_high_priority(&self) -> HighPriorityGuard<'_> {
        self.high_priority_waiters.fetch_add(1, Ordering::AcqRel);
        HighPriorityGuard(self)
    }

    pub fn record_rate_pressure(&self, retry_after_secs: u64, now: Instant) {
        let dur = Duration::from_secs(retry_after_secs.clamp(5, 60));
        let until = now + dur;
        if let Ok(mut st) = self.state.lock() {
            match st.rate_pressure_until {
                Some(existing) if existing >= until => {}
                _ => st.rate_pressure_until = Some(until),
            }
        }
    }

    pub fn is_under_rate_pressure(&self, now: Instant) -> bool {
        self.state
            .lock()
            .ok()
            .and_then(|st| st.rate_pressure_until)
            .is_some_and(|until| now < until)
    }

    pub fn record_dropped_expendable(&self) {
        self.dropped_expendable.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dropped_expendable_count(&self) -> u64 {
        self.dropped_expendable.load(Ordering::Relaxed)
    }

    /// Decide whether an expendable draft/preview/typing frame may be transmitted right now.
    /// Returns `false` (dropping/coalescing the frame) if:
    /// - any high-priority send is queued/in-flight,
    /// - the bot is in a post-429 rate-pressure cooldown window,
    /// - the per-chat min interval (800ms draft / 3.5s typing) has not elapsed, or
    /// - the per-chat rolling 60s expendable budget (15 frames) is exhausted.
    pub fn try_acquire_expendable(&self, chat_id: i64, is_typing: bool, now: Instant) -> bool {
        if self.high_priority_waiters.load(Ordering::Acquire) > 0 {
            self.record_dropped_expendable();
            return false;
        }
        let Ok(mut st) = self.state.lock() else {
            self.record_dropped_expendable();
            return false;
        };
        if st.rate_pressure_until.is_some_and(|until| now < until) {
            self.record_dropped_expendable();
            return false;
        }
        let min_gap = Duration::from_millis(if is_typing {
            EXPENDABLE_TYPING_MIN_GAP_MS
        } else {
            EXPENDABLE_DRAFT_MIN_GAP_MS
        });
        let last_map = if is_typing {
            &st.per_chat_last_typing
        } else {
            &st.per_chat_last_draft
        };
        if let Some(prev) = last_map.get(&chat_id) {
            if now.saturating_duration_since(*prev) < min_gap {
                self.record_dropped_expendable();
                return false;
            }
        }

        let window = st.per_chat_window.entry(chat_id).or_default();
        let cutoff = now.checked_sub(Duration::from_secs(60));
        if let Some(c) = cutoff {
            while window.front().is_some_and(|&ts| ts < c) {
                window.pop_front();
            }
        }
        if window.len() >= EXPENDABLE_MAX_PER_CHAT_PER_MIN {
            self.record_dropped_expendable();
            return false;
        }
        window.push_back(now);
        if is_typing {
            st.per_chat_last_typing.insert(chat_id, now);
        } else {
            st.per_chat_last_draft.insert(chat_id, now);
        }
        true
    }
}

fn is_loopback_base_url(api_base: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(api_base) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

pub struct TelegramClient {
    bot_id: String,
    token: String,
    api_base: String,
    is_loopback: bool,
    http: Client,
    rate_lock: Mutex<Instant>,
    flood: DraftFloodController,
}

impl TelegramClient {
    pub fn new(bot_id: String, token: String) -> Result<Self> {
        Self::with_base_url(bot_id, token, "https://api.telegram.org".to_string())
    }

    pub fn with_base_url(bot_id: String, token: String, api_base: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(50))
            .build()
            .context("failed to build reqwest client")?;
        let api_base = api_base.trim_end_matches('/').to_string();
        let is_loopback = is_loopback_base_url(&api_base);
        Ok(Self {
            bot_id,
            token,
            api_base,
            is_loopback,
            http,
            rate_lock: Mutex::new(Instant::now() - Duration::from_secs(5)),
            flood: DraftFloodController::new(),
        })
    }

    pub fn bot_id(&self) -> &str {
        &self.bot_id
    }

    pub fn flood_controller(&self) -> &DraftFloodController {
        &self.flood
    }

    fn endpoint(&self, method: &str) -> String {
        format!("{}/bot{}/{method}", self.api_base, self.token)
    }

    async fn pace_send(&self) {
        if self.is_loopback {
            return;
        }
        let mut last = self.rate_lock.lock().await;
        let elapsed = last.elapsed();
        let min_gap = Duration::from_millis(350);
        if elapsed < min_gap {
            tokio::time::sleep(min_gap - elapsed).await;
        }
        *last = Instant::now();
    }

    /// Execute an expendable Telegram API call (typing action, draft frame, preview edit).
    /// Drops immediately (returning `Ok(None)`) under rate pressure, per-chat budget exhaustion,
    /// or whenever any high-priority send is active so final replies are never delayed.
    /// Intentionally does NOT acquire or mutate `rate_lock`, so expendable typing/draft frames
    /// neither delay high-priority sends nor starve each other on turn start.
    async fn call_expendable<T: for<'de> Deserialize<'de>>(
        &self,
        method: &str,
        chat_id: i64,
        is_typing: bool,
        body: &Value,
    ) -> Result<Option<T>> {
        let now = Instant::now();
        if !self.flood.try_acquire_expendable(chat_id, is_typing, now) {
            debug!(method, chat_id, "dropped expendable Telegram frame under flood control");
            return Ok(None);
        }

        let resp = self
            .http
            .post(self.endpoint(method))
            .timeout(Duration::from_secs(10))
            .json(body)
            .send()
            .await
            .with_context(|| format!("Telegram HTTP error on {method}"))?;

        let status = resp.status();
        let env: TgEnvelope<T> = resp
            .json()
            .await
            .with_context(|| format!("Telegram invalid JSON on {method} ({status})"))?;

        if env.ok {
            return Ok(env.result);
        }

        if env.error_code == Some(429) {
            let wait = env
                .parameters
                .and_then(|p| p.retry_after)
                .unwrap_or(5)
                .min(60);
            self.flood.record_rate_pressure(wait, Instant::now());
            warn!(
                method,
                chat_id,
                retry_after = wait,
                "Telegram 429 on expendable frame; suppressing drafts during cooldown"
            );
            return Ok(None);
        }

        bail!(
            "Telegram API error on {method} (code {:?}): {}",
            env.error_code,
            env.description.unwrap_or_else(|| "unknown".to_string())
        );
    }

    async fn call<T: for<'de> Deserialize<'de>>(&self, method: &str, body: &Value) -> Result<T> {
        let _hp_guard = if method != "getUpdates" {
            let g = self.flood.begin_high_priority();
            self.pace_send().await;
            Some(g)
        } else {
            None
        };
        for attempt in 0..2 {
            let resp = self
                .http
                .post(self.endpoint(method))
                .json(body)
                .send()
                .await
                .with_context(|| format!("Telegram HTTP error on {method}"))?;

            let status = resp.status();
            let env: TgEnvelope<T> = resp
                .json()
                .await
                .with_context(|| format!("Telegram invalid JSON on {method} ({status})"))?;

            if env.ok {
                return env
                    .result
                    .ok_or_else(|| anyhow!("Telegram ok=true without result on {method}"));
            }

            if env.error_code == Some(429) && attempt == 0 {
                let wait = env
                    .parameters
                    .and_then(|p| p.retry_after)
                    .unwrap_or(3)
                    .min(30);
                self.flood.record_rate_pressure(wait, Instant::now());
                warn!(method, retry_after = wait, "Telegram 429 rate limited; backing off");
                tokio::time::sleep(Duration::from_secs(wait)).await;
                continue;
            }

            bail!(
                "Telegram API error on {method} (code {:?}): {}",
                env.error_code,
                env.description.unwrap_or_else(|| "unknown".to_string())
            );
        }
        bail!("Telegram API retries exhausted on {method}")
    }

    pub async fn get_me(&self) -> Result<TgUser> {
        self.call("getMe", &json!({})).await
    }

    pub async fn register_commands(&self) -> Result<()> {
        for scope in [
            "all_private_chats",
            "all_group_chats",
            "all_chat_administrators",
        ] {
            let body = json!({ "scope": { "type": scope } });
            if let Err(err) = self.call::<Value>("deleteMyCommands", &body).await {
                warn!(
                    bot_id = %self.bot_id,
                    scope,
                    error = %err,
                    "Failed to clear overriding Telegram command scope; continuing"
                );
            }
        }
        let cmds = json!({
            "commands": [
                { "command": "new", "description": "Start a fresh conversation (use --flush to save memories)" },
                { "command": "flush", "description": "Save session memories to workspace notes, then reset" },
                { "command": "resume", "description": "Attach to an existing session ID" },
                { "command": "search", "description": "Instant 0-LLM search across notes, turns, and board" },
                { "command": "memory", "description": "Show memory index stats and file budgets" },
                { "command": "board", "description": "Instant 0-LLM summary of open Kanban board cards" },
                { "command": "bug", "description": "File a Kanban bug card immediately (0-LLM)" },
                { "command": "feedback", "description": "File a Kanban UX feedback card immediately (0-LLM)" },
                { "command": "refine", "description": "Run a manual self-review pass on recent work" },
                { "command": "learning", "description": "Show self-review status, skills, and recent updates" },
                { "command": "status", "description": "Show active session, backend, and mode" },
                { "command": "usage", "description": "Show live quota usage and active cooldowns" },
                { "command": "model", "description": "Open interactive model, backend & effort picker" },
                { "command": "effort", "description": "View or switch thinking level" },
                { "command": "mode", "description": "View or switch approval policy" },
                { "command": "workspace", "description": "View or switch working directory" },
                { "command": "bg", "description": "Run a task in a detached background worker" },
                { "command": "delegate", "description": "Alias for /bg (run task in background)" },
                { "command": "browser", "description": "Background browser worker for browser/checkout tasks" },
                { "command": "jobs", "description": "Inspect, peek, and cancel background jobs" },
                { "command": "steer", "description": "Steer active turn or background job mid-flight" },
                { "command": "cancel", "description": "Cancel active turn, job ID, or all" },
                { "command": "pause", "description": "Pause background dispatch" },
                { "command": "resume_hub", "description": "Resume background dispatch" },
                { "command": "update", "description": "Update tau (check | force) with detached restart" },
                { "command": "help", "description": "Show tau commands" }
            ]
        });
        let _: Value = self.call("setMyCommands", &cmds).await?;
        Ok(())
    }

    pub async fn get_updates(&self, offset: Option<i64>, timeout_secs: u64) -> Result<Vec<TgUpdate>> {
        let mut payload = json!({
            "timeout": timeout_secs,
            "allowed_updates": ["message", "callback_query"]
        });
        if let Some(off) = offset {
            payload["offset"] = json!(off);
        }
        self.call("getUpdates", &payload).await
    }

    pub async fn send_chat_action(&self, chat_id: i64, action: &str) {
        self.send_chat_action_in_thread(chat_id, action, None).await;
    }

    pub async fn send_chat_action_in_thread(
        &self,
        chat_id: i64,
        action: &str,
        thread_id: Option<i64>,
    ) {
        let mut body = json!({ "chat_id": chat_id, "action": action });
        if let Some(tid) = normalize_thread_id(thread_id) {
            body["message_thread_id"] = json!(tid);
        }
        let _ = self
            .call_expendable::<Value>("sendChatAction", chat_id, true, &body)
            .await;
    }

    /// Best-effort non-blocking reaction ack (`setMessageReaction`).
    /// Uses a short timeout and bypasses `rate_lock` so receipt reactions never delay replies.
    pub async fn set_message_reaction(
        &self,
        chat_id: i64,
        message_id: i64,
        emoji: &str,
    ) -> Result<()> {
        let body = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "reaction": [{ "type": "emoji", "emoji": emoji }],
        });
        let resp = self
            .http
            .post(self.endpoint("setMessageReaction"))
            .timeout(Duration::from_secs(5))
            .json(&body)
            .send()
            .await
            .context("Telegram HTTP error on setMessageReaction")?;
        let env: TgEnvelope<Value> = resp
            .json()
            .await
            .context("Telegram invalid JSON on setMessageReaction")?;
        if env.ok {
            Ok(())
        } else {
            bail!(
                "Telegram API error on setMessageReaction (code {:?}): {}",
                env.error_code,
                env.description.unwrap_or_else(|| "unknown".to_string())
            )
        }
    }

    /// Native DM draft streaming via Bot API 9.3+ `sendMessageDraft`.
    /// Runs under expendable priority flood control so rate pressure drops frames cleanly
    /// without delaying high-priority final replies or falsely triggering fallback mode.
    pub async fn send_message_draft(
        &self,
        chat_id: i64,
        draft_id: i64,
        text: &str,
        parse_html: bool,
        thread_id: Option<i64>,
    ) -> Result<()> {
        let norm_thread = normalize_thread_id(thread_id);
        if parse_html {
            let html = markdown_to_telegram_html(text);
            if html.chars().count() <= TELEGRAM_MAX_MESSAGE_CHARS {
                let mut body = json!({
                    "chat_id": chat_id,
                    "draft_id": draft_id,
                    "text": html,
                    "parse_mode": "HTML",
                });
                if let Some(tid) = norm_thread {
                    body["message_thread_id"] = json!(tid);
                }
                match self
                    .call_expendable::<Value>("sendMessageDraft", chat_id, false, &body)
                    .await
                {
                    Ok(_) => return Ok(()),
                    Err(e) if is_telegram_html_fallback_error(&e) => {
                        warn!(error = %e, "Telegram HTML sendMessageDraft rejected; retrying as plain text");
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let plain: String = text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect();
        let mut body = json!({
            "chat_id": chat_id,
            "draft_id": draft_id,
            "text": plain,
        });
        if let Some(tid) = norm_thread {
            body["message_thread_id"] = json!(tid);
        }
        let _ = self
            .call_expendable::<Value>("sendMessageDraft", chat_id, false, &body)
            .await?;
        Ok(())
    }

    /// Expendable streaming preview edit (`editMessageText`) subject to priority flood control.
    /// Dropped cleanly under rate pressure or high-priority contention.
    pub async fn edit_message_preview(
        &self,
        chat_id: i64,
        message_id: i64,
        text: &str,
        parse_html: bool,
    ) -> Result<()> {
        if parse_html {
            let html = markdown_to_telegram_html(text);
            if html.chars().count() <= TELEGRAM_MAX_MESSAGE_CHARS {
                let body = json!({
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": html,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": true,
                });
                match self
                    .call_expendable::<Value>("editMessageText", chat_id, false, &body)
                    .await
                {
                    Ok(_) => return Ok(()),
                    Err(e) if is_telegram_html_fallback_error(&e) => {
                        warn!(error = %e, "Telegram HTML preview edit rejected; retrying as plain text");
                    }
                    Err(e) if e.to_string().contains("message is not modified") => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
        }
        let plain: String = text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect();
        let body = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": plain,
            "disable_web_page_preview": true,
        });
        match self
            .call_expendable::<Value>("editMessageText", chat_id, false, &body)
            .await
        {
            Ok(_) => Ok(()),
            Err(e) if e.to_string().contains("message is not modified") => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub async fn send_message(
        &self,
        chat_id: i64,
        text: &str,
        parse_html: bool,
        reply_to: Option<i64>,
    ) -> Result<TgMessage> {
        self.send_message_in_thread(chat_id, text, parse_html, reply_to, None)
            .await
    }

    pub async fn send_message_in_thread(
        &self,
        chat_id: i64,
        text: &str,
        parse_html: bool,
        reply_to: Option<i64>,
        thread_id: Option<i64>,
    ) -> Result<TgMessage> {
        let norm_thread = normalize_thread_id(thread_id);
        if parse_html {
            let html = markdown_to_telegram_html(text);
            if html.chars().count() <= TELEGRAM_MAX_MESSAGE_CHARS {
                let mut body = json!({
                    "chat_id": chat_id,
                    "text": html,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": true,
                });
                if let Some(r) = reply_to {
                    body["reply_to_message_id"] = json!(r);
                }
                if let Some(tid) = norm_thread {
                    body["message_thread_id"] = json!(tid);
                }
                match self.call::<TgMessage>("sendMessage", &body).await {
                    Ok(msg) => return Ok(msg),
                    Err(e) if is_telegram_html_fallback_error(&e) => {
                        warn!(error = %e, "Telegram HTML sendMessage rejected; retrying as plain text");
                    }
                    Err(e) => return Err(e),
                }
            } else {
                warn!(
                    html_chars = html.chars().count(),
                    "Rendered HTML exceeded 4096 chars in send_message; falling back to plain text"
                );
            }
        }
        let plain: String = text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect();
        let mut body = json!({
            "chat_id": chat_id,
            "text": plain,
            "disable_web_page_preview": true,
        });
        if let Some(r) = reply_to {
            body["reply_to_message_id"] = json!(r);
        }
        if let Some(tid) = norm_thread {
            body["message_thread_id"] = json!(tid);
        }
        self.call("sendMessage", &body).await
    }

    pub async fn send_html_with_keyboard(
        &self,
        chat_id: i64,
        html_text: &str,
        buttons: &[InlineButton],
        reply_to: Option<i64>,
    ) -> Result<TgMessage> {
        self.send_html_with_keyboard_in_thread(chat_id, html_text, buttons, reply_to, None)
            .await
    }

    pub async fn send_html_with_keyboard_in_thread(
        &self,
        chat_id: i64,
        html_text: &str,
        buttons: &[InlineButton],
        reply_to: Option<i64>,
        thread_id: Option<i64>,
    ) -> Result<TgMessage> {
        self.send_html_with_keyboard_rows_in_thread(
            chat_id,
            html_text,
            &[buttons.to_vec()],
            reply_to,
            thread_id,
        )
        .await
    }

    /// Send a pre-rendered Telegram HTML message with a multi-row inline keyboard.
    pub async fn send_html_with_keyboard_rows_in_thread(
        &self,
        chat_id: i64,
        html_text: &str,
        rows: &[Vec<InlineButton>],
        reply_to: Option<i64>,
        thread_id: Option<i64>,
    ) -> Result<TgMessage> {
        let mut body = json!({
            "chat_id": chat_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": true,
            "reply_markup": {
                "inline_keyboard": rows
            }
        });
        if let Some(r) = reply_to {
            body["reply_to_message_id"] = json!(r);
        }
        if let Some(tid) = normalize_thread_id(thread_id) {
            body["message_thread_id"] = json!(tid);
        }
        self.call("sendMessage", &body).await
    }

    pub async fn edit_message(
        &self,
        chat_id: i64,
        message_id: i64,
        text: &str,
        parse_html: bool,
        clear_keyboard: bool,
    ) -> Result<()> {
        if parse_html {
            let html = markdown_to_telegram_html(text);
            if html.chars().count() <= TELEGRAM_MAX_MESSAGE_CHARS {
                let mut body = json!({
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": html,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": true,
                });
                if clear_keyboard {
                    body["reply_markup"] = json!({ "inline_keyboard": [] });
                }
                match self.call::<Value>("editMessageText", &body).await {
                    Ok(_) => return Ok(()),
                    Err(e) if is_message_not_modified(&e) => return Ok(()),
                    Err(e) if is_telegram_html_fallback_error(&e) => {
                        warn!(error = %e, "Telegram HTML editMessageText rejected; retrying as plain text");
                    }
                    Err(e) => return Err(e),
                }
            } else {
                debug!(
                    html_chars = html.chars().count(),
                    "Rendered HTML exceeded 4096 chars in edit_message; falling back to plain text"
                );
            }
        }
        let plain: String = text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect();
        let mut body = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": plain,
            "disable_web_page_preview": true,
        });
        if clear_keyboard {
            body["reply_markup"] = json!({ "inline_keyboard": [] });
        }
        match self.call::<Value>("editMessageText", &body).await {
            Ok(_) => Ok(()),
            Err(e) if is_message_not_modified(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Edit a message with pre-rendered Telegram HTML (without running Markdown conversion again).
    pub async fn edit_raw_html(
        &self,
        chat_id: i64,
        message_id: i64,
        html_text: &str,
        clear_keyboard: bool,
    ) -> Result<()> {
        let mut body = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": true,
        });
        if clear_keyboard {
            body["reply_markup"] = json!({ "inline_keyboard": [] });
        }
        match self.call::<Value>("editMessageText", &body).await {
            Ok(_) => Ok(()),
            Err(e) if is_message_not_modified(&e) => Ok(()),
            Err(e) if is_telegram_html_fallback_error(&e) => {
                warn!(error = %e, "Telegram raw HTML editMessageText rejected; retrying as plain text");
                let mut plain_body = json!({
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": html_text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect::<String>(),
                    "disable_web_page_preview": true,
                });
                if clear_keyboard {
                    plain_body["reply_markup"] = json!({ "inline_keyboard": [] });
                }
                match self.call::<Value>("editMessageText", &plain_body).await {
                    Ok(_) => Ok(()),
                    Err(err) if is_message_not_modified(&err) => Ok(()),
                    Err(err) => Err(err),
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Edit a message in-place with pre-rendered Telegram HTML and a multi-row inline keyboard.
    pub async fn edit_raw_html_with_keyboard_rows(
        &self,
        chat_id: i64,
        message_id: i64,
        html_text: &str,
        rows: &[Vec<InlineButton>],
    ) -> Result<()> {
        let body = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": true,
            "reply_markup": {
                "inline_keyboard": rows
            }
        });
        match self.call::<Value>("editMessageText", &body).await {
            Ok(_) => Ok(()),
            Err(e) if is_message_not_modified(&e) => Ok(()),
            Err(e) if is_telegram_html_fallback_error(&e) => {
                warn!(error = %e, "Telegram raw HTML editMessageText (with keyboard) rejected; retrying as plain text");
                let plain_body = json!({
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": html_text.chars().take(TELEGRAM_MAX_MESSAGE_CHARS).collect::<String>(),
                    "disable_web_page_preview": true,
                    "reply_markup": {
                        "inline_keyboard": rows
                    }
                });
                match self.call::<Value>("editMessageText", &plain_body).await {
                    Ok(_) => Ok(()),
                    Err(err) if is_message_not_modified(&err) => Ok(()),
                    Err(err) => Err(err),
                }
            }
            Err(e) => Err(e),
        }
    }

    pub async fn answer_callback_query(&self, callback_query_id: &str, text: Option<&str>) {
        let mut body = json!({ "callback_query_id": callback_query_id });
        if let Some(t) = text {
            body["text"] = json!(t);
        }
        let _ = self.call::<Value>("answerCallbackQuery", &body).await;
    }

    pub async fn send_long_message(
        &self,
        chat_id: i64,
        text: &str,
        edit_first: Option<i64>,
        reply_to: Option<i64>,
    ) -> Result<()> {
        self.send_long_message_in_thread(chat_id, text, edit_first, reply_to, None)
            .await
    }

    pub async fn send_long_message_in_thread(
        &self,
        chat_id: i64,
        text: &str,
        edit_first: Option<i64>,
        reply_to: Option<i64>,
        thread_id: Option<i64>,
    ) -> Result<()> {
        let chunks = split_markdown_for_telegram_html(text, TELEGRAM_MAX_MESSAGE_CHARS);
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx == 0 {
                if let Some(msg_id) = edit_first {
                    if self.edit_message(chat_id, msg_id, chunk, true, false).await.is_ok() {
                        continue;
                    }
                }
            }
            self.send_message_in_thread(
                chat_id,
                chunk,
                true,
                if idx == 0 { reply_to } else { None },
                thread_id,
            )
            .await?;
        }
        Ok(())
    }

    pub async fn send_photo(
        &self,
        chat_id: i64,
        path: &Path,
        caption: Option<&str>,
    ) -> Result<TgMessage> {
        self.send_media("sendPhoto", "photo", chat_id, path, caption)
            .await
    }

    pub async fn send_photo_bytes(
        &self,
        chat_id: i64,
        filename: &str,
        bytes: &[u8],
        caption: Option<&str>,
    ) -> Result<()> {
        self.send_media_bytes("sendPhoto", "photo", chat_id, filename, bytes, caption)
            .await?;
        Ok(())
    }

    pub async fn send_document(
        &self,
        chat_id: i64,
        path: &Path,
        caption: Option<&str>,
    ) -> Result<TgMessage> {
        self.send_media("sendDocument", "document", chat_id, path, caption)
            .await
    }

    /// Send an inline streamable video (`sendVideo` with `supports_streaming=true`) and optional
    /// JPEG thumbnail so vertical 9:16 Shorts play natively inline in Telegram.
    pub async fn send_video(
        &self,
        chat_id: i64,
        path: &Path,
        caption: Option<&str>,
        thumbnail: Option<&Path>,
    ) -> Result<TgMessage> {
        let meta = tokio::fs::metadata(path)
            .await
            .with_context(|| format!("failed to stat video file {}", path.display()))?;
        if !meta.is_file() {
            bail!("video path is not a regular file: {}", path.display());
        }
        if meta.len() > MAX_VIDEO_UPLOAD_BYTES {
            bail!(
                "video file exceeds 50 MiB Telegram upload cap ({} bytes)",
                meta.len()
            );
        }
        let file_bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("failed to read video file {}", path.display()))?;
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("video.mp4");

        let thumb_part: Option<(String, Vec<u8>)> = if let Some(tp) = thumbnail {
            let tmeta = tokio::fs::metadata(tp)
                .await
                .with_context(|| format!("failed to stat thumbnail file {}", tp.display()))?;
            if !tmeta.is_file() {
                bail!("thumbnail path is not a regular file: {}", tp.display());
            }
            if tmeta.len() > MAX_VIDEO_THUMBNAIL_BYTES {
                bail!(
                    "thumbnail file exceeds 200 KiB Telegram cap ({} bytes)",
                    tmeta.len()
                );
            }
            let tbytes = tokio::fs::read(tp)
                .await
                .with_context(|| format!("failed to read thumbnail file {}", tp.display()))?;
            let tname = tp
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("thumb.jpg")
                .to_string();
            Some((tname, tbytes))
        } else {
            None
        };

        let thumb_ref = thumb_part
            .as_ref()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()));
        let extra_fields = [("supports_streaming", "true")];
        self.send_media_bytes_ext(
            "sendVideo",
            "video",
            chat_id,
            filename,
            &file_bytes,
            caption,
            &extra_fields,
            thumb_ref,
            MAX_VIDEO_UPLOAD_BYTES,
        )
        .await
    }

    async fn send_media(
        &self,
        method: &str,
        field_name: &str,
        chat_id: i64,
        path: &Path,
        caption: Option<&str>,
    ) -> Result<TgMessage> {
        let meta = tokio::fs::metadata(path)
            .await
            .with_context(|| format!("failed to stat media file {}", path.display()))?;
        if !meta.is_file() {
            bail!("media path is not a regular file: {}", path.display());
        }
        if meta.len() > MAX_ATTACHMENT_BYTES {
            bail!("media file exceeds 20 MiB cap ({} bytes)", meta.len());
        }
        let file_bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("failed to read media file {}", path.display()))?;
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(field_name);
        self.send_media_bytes(method, field_name, chat_id, filename, &file_bytes, caption)
            .await
    }

    async fn send_media_bytes(
        &self,
        method: &str,
        field_name: &str,
        chat_id: i64,
        filename: &str,
        file_bytes: &[u8],
        caption: Option<&str>,
    ) -> Result<TgMessage> {
        self.send_media_bytes_ext(
            method,
            field_name,
            chat_id,
            filename,
            file_bytes,
            caption,
            &[],
            None,
            MAX_ATTACHMENT_BYTES,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_media_bytes_ext(
        &self,
        method: &str,
        field_name: &str,
        chat_id: i64,
        filename: &str,
        file_bytes: &[u8],
        caption: Option<&str>,
        extra_fields: &[(&str, &str)],
        thumbnail: Option<(&str, &[u8])>,
        max_bytes: u64,
    ) -> Result<TgMessage> {
        if file_bytes.len() as u64 > max_bytes {
            bail!(
                "media payload exceeds {} MiB cap ({} bytes)",
                max_bytes / (1024 * 1024),
                file_bytes.len()
            );
        }
        let boundary = format!("----tau-boundary-{}", uuid::Uuid::new_v4().simple());
        let body = build_multipart_media_body_ext(
            &boundary,
            chat_id,
            field_name,
            filename,
            file_bytes,
            caption,
            extra_fields,
            thumbnail,
        );
        let content_type = format!("multipart/form-data; boundary={boundary}");

        self.pace_send().await;
        for attempt in 0..2 {
            let resp = self
                .http
                .post(self.endpoint(method))
                .header(reqwest::header::CONTENT_TYPE, &content_type)
                .body(body.clone())
                .send()
                .await
                .with_context(|| format!("Telegram HTTP error on {method}"))?;

            let status = resp.status();
            let env: TgEnvelope<TgMessage> = resp
                .json()
                .await
                .with_context(|| format!("Telegram invalid JSON on {method} ({status})"))?;

            if env.ok {
                return env
                    .result
                    .ok_or_else(|| anyhow!("Telegram ok=true without result on {method}"));
            }

            if env.error_code == Some(429) && attempt == 0 {
                let wait = env
                    .parameters
                    .and_then(|p| p.retry_after)
                    .unwrap_or(3)
                    .min(30);
                warn!(method, retry_after = wait, "Telegram 429 rate limited; backing off");
                tokio::time::sleep(Duration::from_secs(wait)).await;
                continue;
            }

            bail!(
                "Telegram API error on {method} (code {:?}): {}",
                env.error_code,
                env.description.unwrap_or_else(|| "unknown".to_string())
            );
        }
        bail!("Telegram API retries exhausted on {method}")
    }

    pub async fn download_attachment(
        &self,
        file_id: &str,
        inbox_dir: &Path,
        preferred_name: &str,
    ) -> Result<PathBuf> {
        let info: TgFileInfo = self.call("getFile", &json!({ "file_id": file_id })).await?;
        if let Some(size) = info.file_size {
            if size > MAX_ATTACHMENT_BYTES {
                bail!("attachment exceeds 20 MiB cap ({size} bytes)");
            }
        }
        let url = format!("{}/file/bot{}/{}", self.api_base, self.token, info.file_path);
        let resp = self.http.get(&url).send().await?;
        let bytes = resp.bytes().await?;
        if bytes.len() as u64 > MAX_ATTACHMENT_BYTES {
            bail!("downloaded attachment exceeds 20 MiB cap");
        }

        tokio::fs::create_dir_all(inbox_dir).await?;
        let ext = Path::new(&info.file_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        let mut safe = sanitize_filename(preferred_name);
        if !ext.is_empty() && !safe.ends_with(&format!(".{ext}")) {
            safe = format!("{safe}.{ext}");
        }
        let stamp = crate::db::unix_now();
        let dest = inbox_dir.join(format!("{stamp}_{safe}"));
        tokio::fs::write(&dest, &bytes).await?;
        Ok(dest)
    }
}

/// Build an RFC-7578 `multipart/form-data` payload for Telegram `sendPhoto` / `sendDocument`.
pub fn build_multipart_media_body(
    boundary: &str,
    chat_id: i64,
    field_name: &str,
    filename: &str,
    file_bytes: &[u8],
    caption: Option<&str>,
) -> Vec<u8> {
    build_multipart_media_body_ext(
        boundary,
        chat_id,
        field_name,
        filename,
        file_bytes,
        caption,
        &[],
        None,
    )
}

/// Build an RFC-7578 `multipart/form-data` payload supporting extra form fields (e.g.
/// `supports_streaming=true`) and an optional `thumbnail` part for Telegram `sendVideo`.
#[allow(clippy::too_many_arguments)]
pub fn build_multipart_media_body_ext(
    boundary: &str,
    chat_id: i64,
    field_name: &str,
    filename: &str,
    file_bytes: &[u8],
    caption: Option<&str>,
    extra_fields: &[(&str, &str)],
    thumbnail: Option<(&str, &[u8])>,
) -> Vec<u8> {
    let safe_name = sanitize_filename(filename);
    let mime = guess_media_mime(&safe_name);
    let thumb_len = thumbnail.map(|(_, b)| b.len() + 256).unwrap_or(0);
    let mut out = Vec::with_capacity(file_bytes.len() + thumb_len + 512);

    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n"
        )
        .as_bytes(),
    );

    if let Some(cap) = caption {
        if !cap.is_empty() {
            let trimmed: String = cap.chars().take(1024).collect();
            out.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{trimmed}\r\n"
                )
                .as_bytes(),
            );
        }
    }

    for (k, v) in extra_fields {
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
            )
            .as_bytes(),
        );
    }

    if let Some((thumb_name, thumb_bytes)) = thumbnail {
        let safe_thumb = sanitize_filename(thumb_name);
        let thumb_mime = guess_media_mime(&safe_thumb);
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"thumbnail\"; filename=\"{safe_thumb}\"\r\nContent-Type: {thumb_mime}\r\n\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(thumb_bytes);
        out.extend_from_slice(b"\r\n");
    }

    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{safe_name}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(file_bytes);
    out.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    out
}

fn guess_media_mime(filename: &str) -> &'static str {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("mp4") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        Some("m4v") => "video/x-m4v",
        Some("pdf") => "application/pdf",
        Some("txt") | Some("md") | Some("log") => "text/plain",
        Some("json") => "application/json",
        Some("csv") => "text/csv",
        _ => "application/octet-stream",
    }
}

/// Prune attachments older than 7 days from `<workspace>/.inbox` (P1-11).
pub async fn prune_inbox_dir(inbox_dir: &Path) -> usize {
    let mut removed = 0usize;
    let Ok(mut entries) = tokio::fs::read_dir(inbox_dir).await else {
        return 0;
    };
    let cutoff = std::time::SystemTime::now() - Duration::from_secs(INBOX_RETENTION_SECS);
    while let Ok(Some(entry)) = entries.next_entry().await {
        if let Ok(meta) = entry.metadata().await {
            if meta.is_file() {
                if let Ok(modified) = meta.modified() {
                    if modified < cutoff && tokio::fs::remove_file(entry.path()).await.is_ok() {
                        removed += 1;
                    }
                }
            }
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex as StdMutex};
    use axum::{routing::post, Json, Router};

    #[tokio::test]
    async fn send_and_edit_fallback_to_plain_text_on_telegram_400_parse_error() {
        let send_requests: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let edit_requests: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));

        let s_log = Arc::clone(&send_requests);
        let e_log = Arc::clone(&edit_requests);

        let app = Router::new()
            .route(
                "/botMOCK_TOKEN/sendMessage",
                post(move |Json(body): Json<Value>| {
                    let s_log = Arc::clone(&s_log);
                    async move {
                        s_log.lock().unwrap().push(body.clone());
                        if body.get("parse_mode").and_then(|v| v.as_str()) == Some("HTML") {
                            return Json(json!({
                                "ok": false,
                                "error_code": 400,
                                "description": "Bad Request: can't parse entities: Unsupported start tag \"x\" at byte offset 5"
                            }));
                        }
                        Json(json!({
                            "ok": true,
                            "result": {
                                "message_id": 77,
                                "chat": { "id": 12345, "type": "private" },
                                "text": body.get("text").and_then(|v| v.as_str()).unwrap_or("")
                            }
                        }))
                    }
                }),
            )
            .route(
                "/botMOCK_TOKEN/editMessageText",
                post(move |Json(body): Json<Value>| {
                    let e_log = Arc::clone(&e_log);
                    async move {
                        e_log.lock().unwrap().push(body.clone());
                        if body.get("parse_mode").and_then(|v| v.as_str()) == Some("HTML") {
                            return Json(json!({
                                "ok": false,
                                "error_code": 400,
                                "description": "Bad Request: can't parse entities: Can't find end tag corresponding to start tag"
                            }));
                        }
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TelegramClient::with_base_url(
            "testbot".to_string(),
            "MOCK_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap();

        let sent = client
            .send_message(12345, "Hello **world**", true, None)
            .await
            .expect("send_message should succeed via plain-text fallback");
        assert_eq!(sent.message_id, 77);

        client
            .edit_message(12345, 77, "Updated `code`", true, false)
            .await
            .expect("edit_message should succeed via plain-text fallback");

        let s_calls = send_requests.lock().unwrap();
        assert_eq!(s_calls.len(), 2);
        assert_eq!(s_calls[0]["parse_mode"], "HTML");
        assert_eq!(s_calls[0]["text"], "Hello <b>world</b>");
        assert!(s_calls[1].get("parse_mode").is_none());
        assert_eq!(s_calls[1]["text"], "Hello **world**");

        let e_calls = edit_requests.lock().unwrap();
        assert_eq!(e_calls.len(), 2);
        assert_eq!(e_calls[0]["parse_mode"], "HTML");
        assert_eq!(e_calls[0]["text"], "Updated <code>code</code>");
        assert!(e_calls[1].get("parse_mode").is_none());
        assert_eq!(e_calls[1]["text"], "Updated `code`");

        srv.abort();
    }

    #[tokio::test]
    async fn send_message_does_not_duplicate_on_non_parse_403_error() {
        let attempts: Arc<StdMutex<usize>> = Arc::new(StdMutex::new(0));
        let a_ref = Arc::clone(&attempts);

        let app = Router::new().route(
            "/botMOCK_TOKEN/sendMessage",
            post(move |Json(_body): Json<Value>| {
                let a_ref = Arc::clone(&a_ref);
                async move {
                    *a_ref.lock().unwrap() += 1;
                    Json(json!({
                        "ok": false,
                        "error_code": 403,
                        "description": "Forbidden: bot was blocked by the user"
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TelegramClient::with_base_url(
            "testbot".to_string(),
            "MOCK_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap();

        let err = client
            .send_message(12345, "Hello **world**", true, None)
            .await
            .expect_err("403 must fail without plain-text retry");
        assert!(err.to_string().contains("403"));
        assert_eq!(*attempts.lock().unwrap(), 1);

        srv.abort();
    }

    #[tokio::test]
    async fn send_long_message_delivers_all_chunks_as_valid_html_under_4096() {
        let requests: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let r_log = Arc::clone(&requests);

        let app = Router::new().route(
            "/botMOCK_TOKEN/sendMessage",
            post(move |Json(body): Json<Value>| {
                let r_log = Arc::clone(&r_log);
                async move {
                    r_log.lock().unwrap().push(body.clone());
                    Json(json!({
                        "ok": true,
                        "result": {
                            "message_id": 88,
                            "chat": { "id": 12345, "type": "private" },
                            "text": body.get("text").and_then(|v| v.as_str()).unwrap_or("")
                        }
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TelegramClient::with_base_url(
            "testbot".to_string(),
            "MOCK_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap();

        let mut msg = String::from("# Report\n\n```rust\n");
        for i in 0..140 {
            msg.push_str(&format!("let v_{i}: Result<Vec<String>, Error> = run({i}); // a < b && c > d\n"));
        }
        msg.push_str("```\n\n**Done!**");

        client
            .send_long_message(12345, &msg, None, None)
            .await
            .expect("send_long_message should succeed");

        let sent = requests.lock().unwrap();
        assert!(sent.len() >= 3, "expected >=3 chunks, got {}", sent.len());
        for (i, req) in sent.iter().enumerate() {
            assert_eq!(
                req.get("parse_mode").and_then(|v| v.as_str()),
                Some("HTML"),
                "chunk {i} should be sent with parse_mode=HTML"
            );
            let txt = req.get("text").and_then(|v| v.as_str()).unwrap();
            assert!(
                txt.chars().count() <= TELEGRAM_MAX_MESSAGE_CHARS,
                "chunk {i} exceeded 4096 chars: {}",
                txt.chars().count()
            );
        }
        assert!(sent
            .last()
            .unwrap()
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap()
            .contains("<b>Done!</b>"));

        srv.abort();
    }

    #[tokio::test]
    async fn register_commands_clears_overriding_scopes_and_sets_default_commands() {
        let calls: Arc<StdMutex<Vec<(String, Value)>>> = Arc::new(StdMutex::new(Vec::new()));
        let del_log = Arc::clone(&calls);
        let set_log = Arc::clone(&calls);

        let app = Router::new()
            .route(
                "/botMOCK_TOKEN/deleteMyCommands",
                post(move |Json(body): Json<Value>| {
                    let del_log = Arc::clone(&del_log);
                    async move {
                        del_log
                            .lock()
                            .unwrap()
                            .push(("deleteMyCommands".to_string(), body));
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            )
            .route(
                "/botMOCK_TOKEN/setMyCommands",
                post(move |Json(body): Json<Value>| {
                    let set_log = Arc::clone(&set_log);
                    async move {
                        set_log
                            .lock()
                            .unwrap()
                            .push(("setMyCommands".to_string(), body));
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TelegramClient::with_base_url(
            "testbot".to_string(),
            "MOCK_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap();

        client
            .register_commands()
            .await
            .expect("register_commands should succeed");

        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0].0, "deleteMyCommands");
        assert_eq!(recorded[0].1, json!({ "scope": { "type": "all_private_chats" } }));
        assert_eq!(recorded[1].0, "deleteMyCommands");
        assert_eq!(recorded[1].1, json!({ "scope": { "type": "all_group_chats" } }));
        assert_eq!(recorded[2].0, "deleteMyCommands");
        assert_eq!(
            recorded[2].1,
            json!({ "scope": { "type": "all_chat_administrators" } })
        );

        assert_eq!(recorded[3].0, "setMyCommands");
        assert!(
            recorded[3].1.get("scope").is_none(),
            "setMyCommands should target Telegram default scope"
        );
        let cmds = recorded[3].1["commands"]
            .as_array()
            .expect("commands array");
        let names: Vec<&str> = cmds
            .iter()
            .filter_map(|c| c.get("command").and_then(|v| v.as_str()))
            .collect();
        assert!(names.contains(&"jobs"), "expected /jobs in {names:?}");
        assert!(names.contains(&"update"), "expected /update in {names:?}");

        srv.abort();
    }

    #[tokio::test]
    async fn register_commands_continues_when_scope_delete_fails() {
        let delete_scopes: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
        let set_calls: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let d_log = Arc::clone(&delete_scopes);
        let s_log = Arc::clone(&set_calls);

        let app = Router::new()
            .route(
                "/botMOCK_TOKEN/deleteMyCommands",
                post(move |Json(body): Json<Value>| {
                    let d_log = Arc::clone(&d_log);
                    async move {
                        let scope = body["scope"]["type"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string();
                        d_log.lock().unwrap().push(scope.clone());
                        if scope == "all_group_chats" {
                            return Json(json!({
                                "ok": false,
                                "error_code": 400,
                                "description": "Bad Request: simulated scope delete failure"
                            }));
                        }
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            )
            .route(
                "/botMOCK_TOKEN/setMyCommands",
                post(move |Json(body): Json<Value>| {
                    let s_log = Arc::clone(&s_log);
                    async move {
                        s_log.lock().unwrap().push(body);
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TelegramClient::with_base_url(
            "testbot".to_string(),
            "MOCK_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap();

        client
            .register_commands()
            .await
            .expect("scope delete error must be non-fatal");

        let scopes = delete_scopes.lock().unwrap();
        assert_eq!(
            *scopes,
            vec![
                "all_private_chats".to_string(),
                "all_group_chats".to_string(),
                "all_chat_administrators".to_string(),
            ]
        );
        assert_eq!(set_calls.lock().unwrap().len(), 1);

        srv.abort();
    }

    #[test]
    fn draft_flood_controller_prioritizes_high_sends_and_coalesces_drafts() {
        let fc = DraftFloodController::new();
        let t0 = Instant::now();

        // 1. First draft succeeds; rapid duplicate within 800ms is dropped/coalesced
        assert!(fc.try_acquire_expendable(100, false, t0));
        assert!(!fc.try_acquire_expendable(100, false, t0 + Duration::from_millis(200)));
        assert!(fc.try_acquire_expendable(100, false, t0 + Duration::from_millis(850)));

        // 2. Typing has its own 3.5s min gap
        assert!(fc.try_acquire_expendable(100, true, t0 + Duration::from_millis(900)));
        assert!(!fc.try_acquire_expendable(100, true, t0 + Duration::from_millis(2_000)));

        // 3. Active high-priority waiter immediately drops expendable frames on any chat
        {
            let _guard = fc.begin_high_priority();
            assert!(!fc.try_acquire_expendable(200, false, t0 + Duration::from_secs(5)));
            assert!(!fc.try_acquire_expendable(200, true, t0 + Duration::from_secs(5)));
        }
        assert!(fc.try_acquire_expendable(200, false, t0 + Duration::from_secs(5)));

        // 4. Rate-limit pressure suppresses all expendable frames until cooldown expires
        fc.record_rate_pressure(10, t0 + Duration::from_secs(6));
        assert!(fc.is_under_rate_pressure(t0 + Duration::from_secs(10)));
        assert!(!fc.try_acquire_expendable(300, false, t0 + Duration::from_secs(10)));
        assert!(fc.try_acquire_expendable(300, false, t0 + Duration::from_secs(17)));

        // 5. Rolling 60s per-chat budget caps at 15 expendable frames
        let base = t0 + Duration::from_secs(100);
        for i in 0..EXPENDABLE_MAX_PER_CHAT_PER_MIN {
            assert!(
                fc.try_acquire_expendable(999, false, base + Duration::from_secs(i as u64)),
                "frame {i} should fit in rolling budget"
            );
        }
        assert!(
            !fc.try_acquire_expendable(999, false, base + Duration::from_secs(20)),
            "16th expendable frame within 60s must be dropped"
        );
        // After 61s the rolling window slides and allows again
        assert!(fc.try_acquire_expendable(999, false, base + Duration::from_secs(61)));
        assert!(fc.dropped_expendable_count() >= 6);
    }

    #[test]
    fn loopback_base_url_detection_skips_pacing_only_for_local_hosts() {
        assert!(is_loopback_base_url("http://127.0.0.1:8080"));
        assert!(is_loopback_base_url("http://localhost:8080"));
        assert!(is_loopback_base_url("http://LOCALHOST:9000"));
        assert!(is_loopback_base_url("http://[::1]:8080"));
        assert!(!is_loopback_base_url("https://api.telegram.org"));
        assert!(!is_loopback_base_url("https://127.0.0.1.example.com"));
        assert!(!is_loopback_base_url("not-a-url"));
    }
}
