//! Generic, zero-PII, owner-only 1-Tap Telegram Action Approval Cards (`action_approvals`).
//!
//! Security invariants:
//! - Only config-allowlisted handlers in `[approvals.handlers.<name>]` may ever be created or executed.
//! - There is ZERO CLI or HTTP approve/execute path: ONLY an authenticated owner private-chat
//!   Telegram inline-button callback (`actapp:<token>:<mode>`) can claim and trigger execution.
//! - Atomic SQLite `BEGIN IMMEDIATE` CAS guarantees single-use execution, chat binding, button-mode
//!   binding, and TTL enforcement.
//! - Approved executions write an immutable `0600` JSON manifest to
//!   `<state_dir>/approvals/<approval_id>.json` and pass ONLY that manifest path to the configured
//!   handler binary with bounded timeout and process-group reaping (`killpg`).

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tracing::warn;
use uuid::Uuid;

use crate::approval::escape_html;
use crate::chat_update::{collect_known_secrets, scrub_secrets};
use crate::config::{expand_tilde_str, ResolvedConfig};
use crate::db::{unix_now, ActionApprovalRow, Db};
use crate::self_review::state_dir_from_db_path;
use crate::telegram::{InlineButton, TelegramClient};

pub const ACTION_APPROVAL_CALLBACK_PREFIX: &str = "actapp:";
pub const DEFAULT_ACTION_APPROVAL_TTL_SECS: u64 = 86_400;
pub const MAX_ACTION_APPROVAL_TTL_SECS: u64 = 7 * 86_400;
pub const MAX_BUTTON_MODE_LEN: usize = 24;
pub const MAX_BUTTON_LABEL_LEN: usize = 64;
pub const MAX_BUTTONS_PER_CARD: usize = 6;
pub const MAX_TITLE_CHARS: usize = 200;
pub const MAX_SUMMARY_CHARS: usize = 2500;
pub const MAX_RESULT_SUMMARY_CHARS: usize = 1200;
const TOKEN_HEX_LEN: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActionApprovalButton {
    pub mode: String,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct CreateActionApprovalInput {
    pub profile_name: String,
    pub chat_id: i64,
    pub handler_name: String,
    pub title: String,
    pub summary: String,
    pub payload: Value,
    pub buttons: Vec<ActionApprovalButton>,
    pub ttl_secs: u64,
}

/// Public API / CLI view of an action approval card (intentionally omits internal callback `token`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActionApprovalView {
    pub approval_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub handler_name: String,
    pub title: String,
    pub summary: String,
    pub payload_sha256: String,
    pub buttons: Vec<ActionApprovalButton>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approved_by_user_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approved_at: Option<i64>,
    pub expires_at: i64,
    pub created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_id: Option<i64>,
}

impl ActionApprovalView {
    pub fn from_row(row: &ActionApprovalRow) -> Self {
        let buttons = serde_json::from_str(&row.buttons_json).unwrap_or_default();
        Self {
            approval_id: row.approval_id.clone(),
            profile_name: row.profile_name.clone(),
            chat_id: row.chat_id,
            handler_name: row.handler_name.clone(),
            title: row.title.clone(),
            summary: row.summary.clone(),
            payload_sha256: row.payload_sha256.clone(),
            buttons,
            status: row.status.clone(),
            selected_mode: row.selected_mode.clone(),
            approved_by_user_id: row.approved_by_user_id,
            approved_at: row.approved_at,
            expires_at: row.expires_at,
            created_at: row.created_at,
            result_summary: row.result_summary.clone(),
            message_id: row.message_id,
        }
    }
}

/// Immutable `0600` JSON manifest written on owner approval and passed to the allowlisted handler.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionApprovalManifest {
    pub approval_id: String,
    pub handler_name: String,
    pub mode: String,
    pub approved_by_telegram_id: i64,
    pub approved_at_utc: String,
    pub payload_sha256: String,
    pub payload: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalExecutionOutcome {
    pub approval_id: String,
    pub status: String,
    pub summary: String,
    pub manifest_path: Option<PathBuf>,
}

/// Returns true iff `mode` is a valid action button mode (`[A-Za-z0-9_]{1,24}`, not `"cancel"`).
pub fn is_valid_button_mode(mode: &str) -> bool {
    !mode.is_empty()
        && mode.len() <= MAX_BUTTON_MODE_LEN
        && mode != "cancel"
        && mode
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parse a CLI `--button "mode:Label"` specification.
pub fn parse_button_spec(raw: &str) -> Result<ActionApprovalButton> {
    let Some((mode_raw, label_raw)) = raw.split_once(':') else {
        bail!("invalid button spec '{raw}' (expected 'mode:Label')");
    };
    let mode = mode_raw.trim();
    let label = label_raw.trim();
    if !is_valid_button_mode(mode) {
        bail!(
            "invalid button mode '{mode}' (expected [A-Za-z0-9_]{{1,{MAX_BUTTON_MODE_LEN}}}, not 'cancel')"
        );
    }
    if label.is_empty() || label.chars().count() > MAX_BUTTON_LABEL_LEN {
        bail!(
            "invalid button label for mode '{mode}' (must be 1..={MAX_BUTTON_LABEL_LEN} chars)"
        );
    }
    Ok(ActionApprovalButton {
        mode: mode.to_string(),
        label: label.to_string(),
    })
}

/// Compute lowercase hex SHA-256 of `payload_json`.
pub fn compute_payload_sha256(payload_json: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(payload_json.as_bytes());
    hex::encode(hasher.finalize())
}

/// Generate a 48-bit (12 lowercase hex char) random token using OS CSPRNG via UUIDv4.
pub fn generate_approval_token() -> String {
    let bytes = Uuid::new_v4();
    hex::encode(&bytes.as_bytes()[..6])
}

/// Generate a unique approval ID (`appr-<12 hex>`).
pub fn generate_approval_id() -> String {
    let bytes = Uuid::new_v4();
    format!("appr-{}", hex::encode(&bytes.as_bytes()[..6]))
}

/// Encode a Telegram callback payload: `actapp:<token12>:<action>` (max 44 bytes <= 64-byte limit).
pub fn encode_action_approval_cb(token: &str, action: &str) -> String {
    format!("{ACTION_APPROVAL_CALLBACK_PREFIX}{token}:{action}")
}

/// Decode and structurally validate a Telegram `actapp:<token>:<action>` callback payload.
pub fn decode_action_approval_cb(data: &str) -> Option<(&str, &str)> {
    let rest = data.strip_prefix(ACTION_APPROVAL_CALLBACK_PREFIX)?;
    let (token, action) = rest.split_once(':')?;
    if action.contains(':') {
        return None;
    }
    if token.len() != TOKEN_HEX_LEN || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    if action != "cancel" && !is_valid_button_mode(action) {
        return None;
    }
    Some((token, action))
}

/// Build multi-row inline keyboard: up to 2 action buttons per row + dedicated Cancel row.
pub fn build_action_approval_keyboard(
    token: &str,
    buttons: &[ActionApprovalButton],
) -> Vec<Vec<InlineButton>> {
    let mut rows: Vec<Vec<InlineButton>> = Vec::new();
    for chunk in buttons.chunks(2) {
        let row = chunk
            .iter()
            .map(|b| InlineButton {
                text: b.label.clone(),
                callback_data: encode_action_approval_cb(token, &b.mode),
            })
            .collect();
        rows.push(row);
    }
    rows.push(vec![InlineButton {
        text: "❌ Cancel".to_string(),
        callback_data: encode_action_approval_cb(token, "cancel"),
    }]);
    rows
}

fn format_utc_ts(unix_secs: i64) -> String {
    DateTime::<Utc>::from_timestamp(unix_secs, 0)
        .map(|dt| dt.format("%Y-%m-%d %H:%M UTC").to_string())
        .unwrap_or_else(|| unix_secs.to_string())
}

fn format_rfc3339_utc(unix_secs: i64) -> String {
    DateTime::<Utc>::from_timestamp(unix_secs, 0)
        .map(|dt| dt.to_rfc3339())
        .unwrap_or_else(|| Utc::now().to_rfc3339())
}

pub fn render_action_approval_card_html(
    title: &str,
    summary: &str,
    handler_name: &str,
    payload_sha256: &str,
    expires_at: i64,
) -> String {
    let sha_short = &payload_sha256[..payload_sha256.len().min(12)];
    let expiry = format_utc_ts(expires_at);
    format!(
        "🔐 <b>{}</b>\n\n{}\n\n<b>Handler:</b> <code>{}</code>\n<b>SHA-256:</b> <code>{}…</code> · <b>Expires:</b> {}",
        escape_html(title),
        escape_html(summary),
        escape_html(handler_name),
        escape_html(sha_short),
        escape_html(&expiry),
    )
}

pub fn render_action_approval_running_html(title: &str, mode: &str) -> String {
    format!(
        "⏳ <b>Running:</b> {} (<code>{}</code>)…",
        escape_html(title),
        escape_html(mode),
    )
}

pub fn render_action_approval_cancelled_html(title: &str, detail: &str) -> String {
    format!(
        "🚫 <b>Cancelled:</b> {}\n{}",
        escape_html(title),
        escape_html(detail),
    )
}

pub fn render_action_approval_result_html(
    title: &str,
    mode: &str,
    succeeded: bool,
    summary: &str,
) -> String {
    let icon = if succeeded { "✅" } else { "⚠️" };
    let verb = if succeeded { "Completed" } else { "Failed" };
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        format!(
            "{icon} <b>{verb}:</b> {} (<code>{}</code>)",
            escape_html(title),
            escape_html(mode),
        )
    } else {
        format!(
            "{icon} <b>{verb}:</b> {} (<code>{}</code>)\n<pre>{}</pre>",
            escape_html(title),
            escape_html(mode),
            escape_html(trimmed),
        )
    }
}

/// Validate inputs, persist a `pending` `action_approvals` row, send the owner-only Telegram
/// inline-keyboard card (when `tg` is provided), and store `message_id`.
pub async fn create_action_approval(
    cfg: &ResolvedConfig,
    db: &Db,
    tg: Option<&TelegramClient>,
    input: CreateActionApprovalInput,
) -> Result<ActionApprovalRow> {
    let handler_name = input.handler_name.trim().to_string();
    let Some(handler_cfg) = cfg.raw.approvals.handlers.get(&handler_name) else {
        bail!(
            "approval handler '{}' is not configured in [approvals.handlers]",
            handler_name
        );
    };

    if input.chat_id <= 0 || !cfg.allowed_users.contains(&input.chat_id) {
        bail!(
            "action approvals may only target an allowlisted owner private chat (chat_id={})",
            input.chat_id
        );
    }

    let title = input.title.trim().to_string();
    if title.is_empty() || title.chars().count() > MAX_TITLE_CHARS {
        bail!("title must be 1..={MAX_TITLE_CHARS} chars");
    }
    let summary = input.summary.trim().to_string();
    if summary.is_empty() || summary.chars().count() > MAX_SUMMARY_CHARS {
        bail!("summary must be 1..={MAX_SUMMARY_CHARS} chars");
    }

    if input.ttl_secs == 0 || input.ttl_secs > MAX_ACTION_APPROVAL_TTL_SECS {
        bail!(
            "ttl_secs must be between 1 and {} (got {})",
            MAX_ACTION_APPROVAL_TTL_SECS,
            input.ttl_secs
        );
    }

    if input.buttons.is_empty() || input.buttons.len() > MAX_BUTTONS_PER_CARD {
        bail!(
            "buttons must contain 1..={MAX_BUTTONS_PER_CARD} entries (got {})",
            input.buttons.len()
        );
    }

    let mut seen_modes = HashSet::new();
    let mut normalized_buttons = Vec::with_capacity(input.buttons.len());
    for btn in &input.buttons {
        let mode = btn.mode.trim();
        let label = btn.label.trim();
        if !is_valid_button_mode(mode) {
            bail!(
                "invalid button mode '{mode}' (expected [A-Za-z0-9_]{{1,{MAX_BUTTON_MODE_LEN}}}, not 'cancel')"
            );
        }
        if label.is_empty() || label.chars().count() > MAX_BUTTON_LABEL_LEN {
            bail!(
                "invalid button label for mode '{mode}' (must be 1..={MAX_BUTTON_LABEL_LEN} chars)"
            );
        }
        if !seen_modes.insert(mode.to_string()) {
            bail!("duplicate button mode '{mode}'");
        }
        if !handler_cfg.allowed_modes.is_empty()
            && !handler_cfg.allowed_modes.iter().any(|m| m == mode)
        {
            bail!(
                "button mode '{mode}' is not in approvals.handlers.{handler_name}.allowed_modes"
            );
        }
        normalized_buttons.push(ActionApprovalButton {
            mode: mode.to_string(),
            label: label.to_string(),
        });
    }

    let payload_json =
        serde_json::to_string(&input.payload).context("failed serializing payload JSON")?;
    let payload_sha256 = compute_payload_sha256(&payload_json);
    let buttons_json =
        serde_json::to_string(&normalized_buttons).context("failed serializing buttons JSON")?;

    let now = unix_now();
    let expires_at = now.saturating_add(input.ttl_secs as i64);
    let approval_id = generate_approval_id();
    let token = generate_approval_token();

    let mut row = ActionApprovalRow {
        approval_id: approval_id.clone(),
        token: token.clone(),
        profile_name: input.profile_name,
        chat_id: input.chat_id,
        handler_name: handler_name.clone(),
        title: title.clone(),
        summary: summary.clone(),
        payload_json,
        payload_sha256: payload_sha256.clone(),
        buttons_json,
        status: "pending".to_string(),
        selected_mode: None,
        approved_by_user_id: None,
        approved_at: None,
        expires_at,
        created_at: now,
        result_summary: None,
        message_id: None,
    };

    db.insert_action_approval(row.clone()).await?;

    if let Some(tg_client) = tg {
        let html = render_action_approval_card_html(
            &title,
            &summary,
            &handler_name,
            &payload_sha256,
            expires_at,
        );
        let keyboard = build_action_approval_keyboard(&token, &normalized_buttons);
        match tg_client
            .send_html_with_keyboard_rows_in_thread(row.chat_id, &html, &keyboard, None, None)
            .await
        {
            Ok(msg) => {
                db.set_action_approval_message_id(approval_id.clone(), msg.message_id)
                    .await?;
                row.message_id = Some(msg.message_id);
            }
            Err(err) => {
                let err_msg = format!("Telegram card delivery failed: {err}");
                let _ = db
                    .complete_action_approval(
                        approval_id.clone(),
                        "failed".to_string(),
                        truncate_summary(&err_msg, MAX_RESULT_SUMMARY_CHARS),
                    )
                    .await;
                return Err(err).context("failed sending action approval card to Telegram");
            }
        }
    }

    Ok(row)
}

fn write_immutable_manifest_0600(
    state_dir: &Path,
    approval_id: &str,
    manifest: &ActionApprovalManifest,
) -> Result<PathBuf> {
    if approval_id.is_empty()
        || approval_id.contains('/')
        || approval_id.contains('\\')
        || approval_id.contains("..")
    {
        bail!("invalid approval_id '{approval_id}' for manifest path");
    }
    let approvals_dir = state_dir.join("approvals");
    fs::create_dir_all(&approvals_dir)
        .with_context(|| format!("failed creating {}", approvals_dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&approvals_dir, fs::Permissions::from_mode(0o700));
    }

    let manifest_path = approvals_dir.join(format!("{approval_id}.json"));
    let json_bytes =
        serde_json::to_vec_pretty(manifest).context("failed serializing approval manifest")?;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let mut file = opts
        .open(&manifest_path)
        .with_context(|| format!("failed creating immutable manifest {}", manifest_path.display()))?;
    file.write_all(&json_bytes)
        .with_context(|| format!("failed writing manifest {}", manifest_path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed syncing manifest {}", manifest_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed chmod 0600 on {}", manifest_path.display()))?;
    }
    Ok(manifest_path)
}

#[cfg(unix)]
async fn terminate_process_group_async(pid: u32) {
    use nix::sys::signal::{killpg, Signal};
    use nix::unistd::Pid;
    let pgid = Pid::from_raw(pid as i32);
    let _ = killpg(pgid, Signal::SIGTERM);
    tokio::time::sleep(Duration::from_millis(250)).await;
    let _ = killpg(pgid, Signal::SIGKILL);
}

fn truncate_summary(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn format_process_summary(stdout: &str, stderr: &str, exit_code: Option<i32>) -> String {
    let out = stdout.trim();
    let err = stderr.trim();
    let combined = match (out.is_empty(), err.is_empty()) {
        (false, true) => out.to_string(),
        (true, false) => format!("stderr: {err}"),
        (false, false) => format!("{out}\nstderr: {err}"),
        (true, true) => match exit_code {
            Some(0) => "OK".to_string(),
            Some(code) => format!("Handler exited with status {code}"),
            None => "Handler terminated by signal".to_string(),
        },
    };
    truncate_summary(&combined, MAX_RESULT_SUMMARY_CHARS)
}

async fn run_handler_with_timeout(
    program: &Path,
    args: &[String],
    manifest_path: &Path,
    timeout: Duration,
    scrub_env_keys: &HashSet<String>,
) -> Result<(bool, String)> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .arg(manifest_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for key in scrub_env_keys {
        cmd.env_remove(key);
    }
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning approval handler '{}'", program.display()))?;
    let pid = child.id();

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf).await;
        }
        buf
    });
    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf).await;
        }
        buf
    });

    match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            let out_bytes = out_task.await.unwrap_or_default();
            let err_bytes = err_task.await.unwrap_or_default();
            let stdout_str = String::from_utf8_lossy(&out_bytes);
            let stderr_str = String::from_utf8_lossy(&err_bytes);
            let summary = format_process_summary(&stdout_str, &stderr_str, status.code());
            Ok((status.success(), summary))
        }
        Ok(Err(err)) => {
            #[cfg(unix)]
            if let Some(p) = pid {
                terminate_process_group_async(p).await;
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            Err(anyhow!("failed waiting for approval handler: {err}"))
        }
        Err(_) => {
            #[cfg(unix)]
            if let Some(p) = pid {
                terminate_process_group_async(p).await;
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), out_task).await;
            let _ = tokio::time::timeout(Duration::from_millis(500), err_task).await;
            Ok((
                false,
                format!(
                    "Handler timed out after {}s (process group reaped)",
                    timeout.as_secs()
                ),
            ))
        }
    }
}

/// Execute an already-claimed (`status == "executing"`) action approval after owner Telegram CAS.
///
/// Always updates DB `status` (`executed` / `failed`) + `result_summary` and updates the Telegram
/// card so a claimed approval never remains stuck in `executing`.
pub async fn execute_claimed_approval(
    cfg: &ResolvedConfig,
    db: &Db,
    tg: Option<&TelegramClient>,
    row: ActionApprovalRow,
) -> Result<ApprovalExecutionOutcome> {
    let known_secrets = collect_known_secrets(cfg);
    let mode_for_ui = row
        .selected_mode
        .clone()
        .unwrap_or_else(|| "unknown".to_string());

    let exec_result: Result<(bool, String, Option<PathBuf>)> = async {
        if row.status != "executing" {
            bail!(
                "refusing to execute approval '{}' with status '{}' (expected 'executing')",
                row.approval_id,
                row.status
            );
        }
        let mode = row
            .selected_mode
            .as_deref()
            .filter(|m| is_valid_button_mode(m))
            .ok_or_else(|| anyhow!("missing or invalid selected_mode on claimed approval"))?;
        let approved_by = row
            .approved_by_user_id
            .ok_or_else(|| anyhow!("missing approved_by_user_id on claimed approval"))?;
        let approved_at = row.approved_at.unwrap_or_else(unix_now);

        if !cfg.allowed_users.contains(&approved_by) || row.chat_id <= 0 {
            bail!("approved_by_user_id is not an allowlisted owner");
        }

        let handler_cfg = cfg
            .raw
            .approvals
            .handlers
            .get(&row.handler_name)
            .ok_or_else(|| {
                anyhow!(
                    "approval handler '{}' is not configured in [approvals.handlers]",
                    row.handler_name
                )
            })?;

        let buttons: Vec<ActionApprovalButton> =
            serde_json::from_str(&row.buttons_json).context("invalid buttons_json on approval")?;
        if !buttons.iter().any(|b| b.mode == mode) {
            bail!("mode '{mode}' was not declared on this approval card");
        }
        if !handler_cfg.allowed_modes.is_empty()
            && !handler_cfg.allowed_modes.iter().any(|m| m == mode)
        {
            bail!(
                "mode '{mode}' is not permitted by approvals.handlers.{}.allowed_modes",
                row.handler_name
            );
        }

        // Re-verify payload digest before touching handler
        let actual_sha = compute_payload_sha256(&row.payload_json);
        if actual_sha != row.payload_sha256 {
            bail!("payload SHA-256 mismatch (refusing to execute tampered payload)");
        }
        let payload: Value =
            serde_json::from_str(&row.payload_json).context("invalid payload_json on approval")?;

        let state_dir = state_dir_from_db_path(&cfg.state_db_path)?;
        let manifest = ActionApprovalManifest {
            approval_id: row.approval_id.clone(),
            handler_name: row.handler_name.clone(),
            mode: mode.to_string(),
            approved_by_telegram_id: approved_by,
            approved_at_utc: format_rfc3339_utc(approved_at),
            payload_sha256: row.payload_sha256.clone(),
            payload,
        };
        let manifest_path =
            write_immutable_manifest_0600(&state_dir, &row.approval_id, &manifest)?;

        let program = expand_tilde_str(&handler_cfg.command)?;
        let scrub_keys: HashSet<String> = cfg.gateway_secrets.keys().cloned().collect();
        let timeout = Duration::from_secs(handler_cfg.timeout_secs.max(1));

        let (succeeded, raw_summary) = run_handler_with_timeout(
            &program,
            &handler_cfg.args,
            &manifest_path,
            timeout,
            &scrub_keys,
        )
        .await?;

        let clean_summary = truncate_summary(
            &scrub_secrets(&raw_summary, &known_secrets),
            MAX_RESULT_SUMMARY_CHARS,
        );
        Ok((succeeded, clean_summary, Some(manifest_path)))
    }
    .await;

    let (final_status, final_summary, manifest_path, succeeded) = match exec_result {
        Ok((true, summary, mpath)) => ("executed".to_string(), summary, mpath, true),
        Ok((false, summary, mpath)) => ("failed".to_string(), summary, mpath, false),
        Err(err) => {
            let safe_err = truncate_summary(
                &scrub_secrets(&err.to_string(), &known_secrets),
                MAX_RESULT_SUMMARY_CHARS,
            );
            warn!(
                approval_id = %row.approval_id,
                error = %safe_err,
                "action approval execution failed"
            );
            ("failed".to_string(), safe_err, None, false)
        }
    };

    db.complete_action_approval(
        row.approval_id.clone(),
        final_status.clone(),
        final_summary.clone(),
    )
    .await?;

    if let Some(tg_client) = tg {
        let html =
            render_action_approval_result_html(&row.title, &mode_for_ui, succeeded, &final_summary);
        let fallback_plain = format!(
            "{} {}: {} ({})\n{}",
            if succeeded { "✅" } else { "⚠️" },
            if succeeded { "Completed" } else { "Failed" },
            row.title,
            mode_for_ui,
            final_summary
        );
        if let Some(mid) = row.message_id {
            if let Err(err) = tg_client.edit_raw_html(row.chat_id, mid, &html, true).await {
                warn!(
                    approval_id = %row.approval_id,
                    error = %err,
                    "failed editing approval card with final result; sending follow-up message"
                );
                let _ = tg_client
                    .send_message(row.chat_id, &fallback_plain, false, Some(mid))
                    .await;
            }
        } else {
            let _ = tg_client
                .send_message(row.chat_id, &fallback_plain, false, None)
                .await;
        }
    }

    Ok(ApprovalExecutionOutcome {
        approval_id: row.approval_id,
        status: final_status,
        summary: final_summary,
        manifest_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TauConfig;
    use serde_json::json;
    use tempfile::TempDir;

    fn test_config_with_handler(
        dir: &Path,
        handler_cmd: &Path,
        timeout_secs: u64,
        allowed_modes: &[&str],
    ) -> ResolvedConfig {
        let state_db = dir.join("state").join("tau.sqlite");
        let ws = dir.join("ws");
        fs::create_dir_all(&ws).unwrap();
        let modes_toml = allowed_modes
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let raw_toml = format!(
            r#"
[hub]
name = "approval-unit-test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [123456789]
[backends.cli]
kind = "headless_cli"
command = "/usr/local/bin/claude"
[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "cli"
[approvals.handlers.demo_handler]
command = {:?}
args = ["--flag"]
timeout_secs = {timeout_secs}
allowed_modes = [{modes_toml}]
"#,
            state_db.display().to_string(),
            ws.display().to_string(),
            handler_cmd.display().to_string(),
        );
        let raw: TauConfig = toml::from_str(&raw_toml).unwrap();
        ResolvedConfig::from_raw(raw).unwrap()
    }

    #[test]
    fn callback_encoding_decoding_and_button_spec() {
        let tok = generate_approval_token();
        assert_eq!(tok.len(), 12);
        let cb = encode_action_approval_cb(&tok, "sign_and_email");
        assert!(cb.len() <= 64);
        assert_eq!(decode_action_approval_cb(&cb), Some((tok.as_str(), "sign_and_email")));

        let cancel_cb = encode_action_approval_cb(&tok, "cancel");
        assert_eq!(decode_action_approval_cb(&cancel_cb), Some((tok.as_str(), "cancel")));

        // Reject malformed callback strings
        assert_eq!(decode_action_approval_cb("actapp:short:sign"), None);
        assert_eq!(decode_action_approval_cb("actapp:zzzzzzzzzzzz:sign"), None);
        assert_eq!(decode_action_approval_cb("actapp:aabbccddeeff:bad-mode"), None);
        assert_eq!(decode_action_approval_cb("actapp:aabbccddeeff:a:b"), None);
        assert_eq!(decode_action_approval_cb("other:aabbccddeeff:sign"), None);

        // Button spec parsing
        let btn = parse_button_spec("sign_only:Sign Only").unwrap();
        assert_eq!(btn.mode, "sign_only");
        assert_eq!(btn.label, "Sign Only");
        assert!(parse_button_spec("cancel:Cancel").is_err());
        assert!(parse_button_spec("missing_colon").is_err());
        assert!(parse_button_spec("bad-mode:Bad").is_err());
    }

    #[tokio::test]
    async fn create_action_approval_validates_handler_modes_and_owner_chat() {
        let dir = TempDir::new().unwrap();
        let cfg = test_config_with_handler(dir.path(), Path::new("/bin/echo"), 30, &["sign_only"]);
        let db = Db::open(&cfg.state_db_path).unwrap();

        // Unknown handler rejected
        let err = create_action_approval(
            &cfg,
            &db,
            None,
            CreateActionApprovalInput {
                profile_name: "main".into(),
                chat_id: 123456789,
                handler_name: "missing".into(),
                title: "Doc".into(),
                summary: "Summary".into(),
                payload: json!({"a": 1}),
                buttons: vec![ActionApprovalButton {
                    mode: "sign_only".into(),
                    label: "Sign".into(),
                }],
                ttl_secs: 600,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not configured"));

        // Mode not in allowed_modes rejected
        let err = create_action_approval(
            &cfg,
            &db,
            None,
            CreateActionApprovalInput {
                profile_name: "main".into(),
                chat_id: 123456789,
                handler_name: "demo_handler".into(),
                title: "Doc".into(),
                summary: "Summary".into(),
                payload: json!({"a": 1}),
                buttons: vec![ActionApprovalButton {
                    mode: "sign_and_email".into(),
                    label: "Sign & Email".into(),
                }],
                ttl_secs: 600,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("allowed_modes"));

        // Non-owner or group chat_id rejected
        for bad_chat in [-100123456i64, 999999i64] {
            assert!(create_action_approval(
                &cfg,
                &db,
                None,
                CreateActionApprovalInput {
                    profile_name: "main".into(),
                    chat_id: bad_chat,
                    handler_name: "demo_handler".into(),
                    title: "Doc".into(),
                    summary: "Summary".into(),
                    payload: json!({"a": 1}),
                    buttons: vec![ActionApprovalButton {
                        mode: "sign_only".into(),
                        label: "Sign".into(),
                    }],
                    ttl_secs: 600,
                },
            )
            .await
            .is_err());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn execute_claimed_approval_writes_0600_manifest_and_runs_handler() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let script_path = dir.path().join("handler.sh");
        let capture_path = dir.path().join("captured_args.txt");
        fs::write(
            &script_path,
            format!(
                "#!/bin/sh\necho \"$1|$2\" > {:?}\ncat \"$2\" > {:?}\necho \"Signed successfully\"\n",
                capture_path.display().to_string(),
                dir.path().join("manifest_copy.json").display().to_string(),
            ),
        )
        .unwrap();
        fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = test_config_with_handler(
            dir.path(),
            &script_path,
            30,
            &["sign_only", "sign_and_email"],
        );
        let db = Db::open(&cfg.state_db_path).unwrap();

        let created = create_action_approval(
            &cfg,
            &db,
            None,
            CreateActionApprovalInput {
                profile_name: "main".into(),
                chat_id: 123456789,
                handler_name: "demo_handler".into(),
                title: "Sample NDA".into(),
                summary: "2-year mutual NDA".into(),
                payload: json!({"document": "sample.pdf", "pages": 3}),
                buttons: vec![
                    ActionApprovalButton {
                        mode: "sign_only".into(),
                        label: "Sign Only".into(),
                    },
                    ActionApprovalButton {
                        mode: "sign_and_email".into(),
                        label: "Sign & Email".into(),
                    },
                ],
                ttl_secs: 3600,
            },
        )
        .await
        .unwrap();

        let claimed = db
            .try_claim_action_approval(
                created.token.clone(),
                123456789,
                123456789,
                "sign_and_email".into(),
                unix_now(),
            )
            .await
            .unwrap()
            .expect("claim must succeed");

        let outcome = execute_claimed_approval(&cfg, &db, None, claimed)
            .await
            .unwrap();
        assert_eq!(outcome.status, "executed");
        assert!(outcome.summary.contains("Signed successfully"));

        // Verify manifest path, permissions (0600), and full JSON fields
        let mpath = outcome.manifest_path.expect("manifest path present");
        let mode = fs::metadata(&mpath).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "manifest must be chmod 0600");

        let manifest: ActionApprovalManifest =
            serde_json::from_str(&fs::read_to_string(&mpath).unwrap()).unwrap();
        assert_eq!(manifest.approval_id, created.approval_id);
        assert_eq!(manifest.handler_name, "demo_handler");
        assert_eq!(manifest.mode, "sign_and_email");
        assert_eq!(manifest.approved_by_telegram_id, 123456789);
        assert_eq!(manifest.payload_sha256, created.payload_sha256);
        assert_eq!(manifest.payload, json!({"document": "sample.pdf", "pages": 3}));
        assert!(!manifest.approved_at_utc.is_empty());

        // Verify handler received configured arg + manifest path
        let captured = fs::read_to_string(&capture_path).unwrap();
        assert_eq!(captured.trim(), format!("--flag|{}", mpath.display()));

        // Verify DB row updated to `executed`
        let stored = db
            .get_action_approval(created.approval_id.clone())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.status, "executed");
        assert!(stored
            .result_summary
            .as_deref()
            .unwrap_or("")
            .contains("Signed successfully"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn execute_claimed_approval_reaps_timed_out_handler_and_rejects_tampered_sha() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let slow_script = dir.path().join("slow.sh");
        fs::write(&slow_script, "#!/bin/sh\nsleep 15\n").unwrap();
        fs::set_permissions(&slow_script, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = test_config_with_handler(dir.path(), &slow_script, 1, &["run"]);
        let db = Db::open(&cfg.state_db_path).unwrap();

        // Case 1: Timeout reaping
        let created = create_action_approval(
            &cfg,
            &db,
            None,
            CreateActionApprovalInput {
                profile_name: "main".into(),
                chat_id: 123456789,
                handler_name: "demo_handler".into(),
                title: "Slow Task".into(),
                summary: "Times out".into(),
                payload: json!({"x": 1}),
                buttons: vec![ActionApprovalButton {
                    mode: "run".into(),
                    label: "Run".into(),
                }],
                ttl_secs: 3600,
            },
        )
        .await
        .unwrap();
        let claimed = db
            .try_claim_action_approval(
                created.token.clone(),
                123456789,
                123456789,
                "run".into(),
                unix_now(),
            )
            .await
            .unwrap()
            .unwrap();
        let outcome = execute_claimed_approval(&cfg, &db, None, claimed)
            .await
            .unwrap();
        assert_eq!(outcome.status, "failed");
        assert!(outcome.summary.contains("timed out"));

        // Case 2: Tampered payload SHA-256 fails before execution
        let created2 = create_action_approval(
            &cfg,
            &db,
            None,
            CreateActionApprovalInput {
                profile_name: "main".into(),
                chat_id: 123456789,
                handler_name: "demo_handler".into(),
                title: "Tampered Task".into(),
                summary: "Tampered".into(),
                payload: json!({"x": 2}),
                buttons: vec![ActionApprovalButton {
                    mode: "run".into(),
                    label: "Run".into(),
                }],
                ttl_secs: 3600,
            },
        )
        .await
        .unwrap();
        let mut claimed2 = db
            .try_claim_action_approval(
                created2.token.clone(),
                123456789,
                123456789,
                "run".into(),
                unix_now(),
            )
            .await
            .unwrap()
            .unwrap();
        claimed2.payload_sha256 = "f".repeat(64);
        let outcome2 = execute_claimed_approval(&cfg, &db, None, claimed2)
            .await
            .unwrap();
        assert_eq!(outcome2.status, "failed");
        assert!(outcome2.summary.contains("SHA-256 mismatch"));
        assert!(outcome2.manifest_path.is_none());
    }
}
