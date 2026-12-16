//! Telegram Bot API client (reqwest rustls), chunk-before-HTML renderer, rate limiter, and attachment hygiene.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::approval::escape_html;

pub const TELEGRAM_CHUNK_MAX_CHARS: usize = 4000;
pub const MAX_ATTACHMENT_BYTES: u64 = 20 * 1024 * 1024; // 20 MiB cap (P1-11)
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

#[derive(Debug, Clone, Serialize)]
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

pub fn is_authorized_callback(cb: &TgCallbackQuery, allowed: &HashSet<i64>) -> bool {
    if !allowed.contains(&cb.from.id) {
        return false;
    }
    match cb.message {
        Some(ref msg) => msg.chat.chat_type == "private" && allowed.contains(&msg.chat.id),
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

/// Split plain text at clean boundaries BEFORE HTML rendering so tags are never split mid-chunk.
pub fn split_message_chunks(text: &str, max_chars: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return vec!["(empty response)".to_string()];
    }
    let chars_len = text.chars().count();
    if chars_len <= max_chars {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut remaining = text;
    while remaining.chars().count() > max_chars {
        let byte_cut = remaining
            .char_indices()
            .nth(max_chars)
            .map(|(idx, _)| idx)
            .unwrap_or(remaining.len());
        let window = &remaining[..byte_cut];

        let split_at = window
            .rfind("\n\n")
            .filter(|&p| p >= byte_cut / 2)
            .or_else(|| window.rfind('\n').filter(|&p| p >= byte_cut / 2))
            .or_else(|| window.rfind(' ').filter(|&p| p >= byte_cut / 2))
            .unwrap_or(byte_cut);

        chunks.push(remaining[..split_at].trim_end().to_string());
        remaining = remaining[split_at..].trim_start_matches('\n');
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_string());
    }
    chunks
}

/// Safe Markdown -> Telegram HTML conversion (escapes all raw HTML first to prevent injection).
pub fn markdown_to_safe_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 64);
    let mut in_code_block = false;
    let mut code_buf = String::new();

    for line in input.lines() {
        if line.trim_start().starts_with("```") {
            if in_code_block {
                out.push_str("<pre><code>");
                out.push_str(&escape_html(code_buf.trim_end_matches('\n')));
                out.push_str("</code></pre>\n");
                code_buf.clear();
                in_code_block = false;
            } else {
                in_code_block = true;
            }
            continue;
        }
        if in_code_block {
            code_buf.push_str(line);
            code_buf.push('\n');
            continue;
        }
        out.push_str(&render_inline_markdown(line));
        out.push('\n');
    }
    if in_code_block {
        out.push_str("<pre><code>");
        out.push_str(&escape_html(code_buf.trim_end_matches('\n')));
        out.push_str("</code></pre>");
    }
    out.trim_end_matches('\n').to_string()
}

fn render_inline_markdown(line: &str) -> String {
    let trimmed = line.trim_start();
    if let Some(rest) = trimmed
        .strip_prefix("### ")
        .or_else(|| trimmed.strip_prefix("## "))
        .or_else(|| trimmed.strip_prefix("# "))
    {
        return format!("<b>{}</b>", render_inline_spans(rest));
    }
    render_inline_spans(line)
}

fn render_inline_spans(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // Inline code `...`
        if chars[i] == '`' {
            if let Some(end) = chars[i + 1..].iter().position(|&c| c == '`') {
                let code: String = chars[i + 1..i + 1 + end].iter().collect();
                out.push_str("<code>");
                out.push_str(&escape_html(&code));
                out.push_str("</code>");
                i += end + 2;
                continue;
            }
        }
        // Bold **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(end) = find_double_star(&chars[i + 2..]) {
                let inner: String = chars[i + 2..i + 2 + end].iter().collect();
                out.push_str("<b>");
                out.push_str(&escape_html(&inner));
                out.push_str("</b>");
                i += end + 4;
                continue;
            }
        }
        match chars[i] {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
        i += 1;
    }
    out
}

fn find_double_star(slice: &[char]) -> Option<usize> {
    for idx in 0..slice.len().saturating_sub(1) {
        if slice[idx] == '*' && slice[idx + 1] == '*' {
            return Some(idx);
        }
    }
    None
}

pub struct TelegramClient {
    bot_id: String,
    token: String,
    http: Client,
    rate_lock: Mutex<Instant>,
}

impl TelegramClient {
    pub fn new(bot_id: String, token: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(50))
            .build()
            .context("failed to build reqwest client")?;
        Ok(Self {
            bot_id,
            token,
            http,
            rate_lock: Mutex::new(Instant::now() - Duration::from_secs(5)),
        })
    }

    pub fn bot_id(&self) -> &str {
        &self.bot_id
    }

    fn endpoint(&self, method: &str) -> String {
        format!("https://api.telegram.org/bot{}/{method}", self.token)
    }

    async fn pace_send(&self) {
        let mut last = self.rate_lock.lock().await;
        let elapsed = last.elapsed();
        let min_gap = Duration::from_millis(350);
        if elapsed < min_gap {
            tokio::time::sleep(min_gap - elapsed).await;
        }
        *last = Instant::now();
    }

    async fn call<T: for<'de> Deserialize<'de>>(&self, method: &str, body: &Value) -> Result<T> {
        if method != "getUpdates" {
            self.pace_send().await;
        }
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
        let cmds = json!({
            "commands": [
                { "command": "new", "description": "Start a fresh agent conversation" },
                { "command": "resume", "description": "Attach to an existing session ID" },
                { "command": "status", "description": "Show active session, backend, and mode" },
                { "command": "usage", "description": "Show live quota usage and active cooldowns" },
                { "command": "model", "description": "View or switch model" },
                { "command": "effort", "description": "View or switch thinking level" },
                { "command": "mode", "description": "View or switch approval policy" },
                { "command": "workspace", "description": "View or switch working directory" },
                { "command": "cancel", "description": "Cancel the running turn immediately" },
                { "command": "pause", "description": "Pause background dispatch" },
                { "command": "resume_hub", "description": "Resume background dispatch" },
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
        let _ = self
            .call::<Value>("sendChatAction", &json!({ "chat_id": chat_id, "action": action }))
            .await;
    }

    pub async fn send_message(
        &self,
        chat_id: i64,
        text: &str,
        parse_html: bool,
        reply_to: Option<i64>,
    ) -> Result<TgMessage> {
        if parse_html {
            let html = markdown_to_safe_html(text);
            if html.chars().count() <= 4096 {
                let mut body = json!({
                    "chat_id": chat_id,
                    "text": html,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": true,
                });
                if let Some(r) = reply_to {
                    body["reply_to_message_id"] = json!(r);
                }
                if let Ok(msg) = self.call::<TgMessage>("sendMessage", &body).await {
                    return Ok(msg);
                }
            }
        }
        let plain: String = text.chars().take(4096).collect();
        let mut body = json!({
            "chat_id": chat_id,
            "text": plain,
            "disable_web_page_preview": true,
        });
        if let Some(r) = reply_to {
            body["reply_to_message_id"] = json!(r);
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
        let mut body = json!({
            "chat_id": chat_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": true,
            "reply_markup": {
                "inline_keyboard": [buttons]
            }
        });
        if let Some(r) = reply_to {
            body["reply_to_message_id"] = json!(r);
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
            let html = markdown_to_safe_html(text);
            if html.chars().count() <= 4096 {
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
                    Err(e) if e.to_string().to_ascii_lowercase().contains("message is not modified") => {
                        return Ok(());
                    }
                    Err(e) => debug!(error = %e, "HTML edit failed; falling back to plain text"),
                }
            }
        }
        let plain: String = text.chars().take(4096).collect();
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
            Err(e) if e.to_string().to_ascii_lowercase().contains("message is not modified") => Ok(()),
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
        let chunks = split_message_chunks(text, TELEGRAM_CHUNK_MAX_CHARS);
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx == 0 {
                if let Some(msg_id) = edit_first {
                    if self.edit_message(chat_id, msg_id, chunk, true, false).await.is_ok() {
                        continue;
                    }
                }
            }
            self.send_message(chat_id, chunk, true, if idx == 0 { reply_to } else { None })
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

    pub async fn send_document(
        &self,
        chat_id: i64,
        path: &Path,
        caption: Option<&str>,
    ) -> Result<TgMessage> {
        self.send_media("sendDocument", "document", chat_id, path, caption)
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
        if file_bytes.len() as u64 > MAX_ATTACHMENT_BYTES {
            bail!(
                "media file exceeds 20 MiB cap ({} bytes)",
                file_bytes.len()
            );
        }
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(field_name);
        let boundary = format!("----tau-boundary-{}", uuid::Uuid::new_v4().simple());
        let body = build_multipart_media_body(
            &boundary,
            chat_id,
            field_name,
            filename,
            &file_bytes,
            caption,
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
        let url = format!("https://api.telegram.org/file/bot{}/{}", self.token, info.file_path);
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
    let safe_name = sanitize_filename(filename);
    let mime = guess_media_mime(&safe_name);
    let mut out = Vec::with_capacity(file_bytes.len() + 512);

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
