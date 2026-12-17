//! ApprovalBroker: policy evaluation, Telegram interactive inline keyboards, CAS resolution, and audit logging.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::backend::{PermissionDecision, PermissionOption};
use crate::config::{AllowAlwaysMode, ApprovalPolicy};
use crate::db::{unix_now, Db, PermissionAuditEntry};

/// Evaluated policy action for an inbound `session/request_permission`.
#[derive(Debug, Clone)]
pub enum PolicyResolution {
    /// Immediately answer the backend without prompting the user.
    Immediate {
        decision: PermissionDecision,
        label: String,
    },
    /// Render interactive buttons in Telegram with the filtered options list.
    PromptTelegram {
        filtered_options: Vec<PermissionOption>,
        preview_html: String,
    },
}

pub fn hash_raw_input(raw_input: &Value) -> String {
    let serialized = serde_json::to_string(raw_input).unwrap_or_default();
    let digest = Sha256::digest(serialized.as_bytes());
    hex::encode(digest)
}

pub fn filter_options(
    options: &[PermissionOption],
    allow_always_mode: AllowAlwaysMode,
) -> Vec<PermissionOption> {
    let mut out = Vec::new();
    let has_allow_once = options.iter().any(|o| o.kind == "allow_once");

    for opt in options {
        if opt.kind == "allow_always" {
            match allow_always_mode {
                AllowAlwaysMode::Hide => continue,
                AllowAlwaysMode::DowngradeToOnce => {
                    if !has_allow_once {
                        let mut downgraded = opt.clone();
                        downgraded.name = format!("{} (once)", opt.name);
                        out.push(downgraded);
                    }
                    continue;
                }
                AllowAlwaysMode::Show => out.push(opt.clone()),
            }
        } else {
            out.push(opt.clone());
        }
    }

    if out.is_empty() {
        options.to_vec()
    } else {
        out
    }
}

pub fn find_option_by_kind<'a>(
    options: &'a [PermissionOption],
    kind: &str,
) -> Option<&'a PermissionOption> {
    options.iter().find(|o| o.kind == kind)
}

/// Find a single-use allow option (`allow_once`), strictly never selecting `allow_always`.
pub fn find_allow_once_option(options: &[PermissionOption]) -> Option<&PermissionOption> {
    options
        .iter()
        .find(|o| o.kind.eq_ignore_ascii_case("allow_once"))
        .or_else(|| {
            options.iter().find(|o| {
                let kind_l = o.kind.to_ascii_lowercase();
                !kind_l.contains("always")
                    && !kind_l.contains("reject")
                    && !kind_l.contains("deny")
                    && (o.option_id.eq_ignore_ascii_case("allow_once")
                        || o.option_id.eq_ignore_ascii_case("allow"))
            })
        })
        .or_else(|| {
            options.iter().find(|o| {
                let kind_l = o.kind.to_ascii_lowercase();
                kind_l.contains("allow") && !kind_l.contains("always")
            })
        })
}

/// Find the best reject option in priority order:
/// 1. `kind == "reject_once"` (case-insensitive)
/// 2. any non-always `kind` containing `"reject"`
/// 3. any `kind` containing `"reject"` (e.g. `reject_always`)
/// 4. `option_id` matching `"reject_once"`, `"reject"`, or `"deny"` (non-allow kind)
/// 5. `kind` containing `"deny"` or `name` matching `"deny"` / `"reject"` (non-allow kind)
pub fn find_reject_option(options: &[PermissionOption]) -> Option<&PermissionOption> {
    let is_allow = |o: &PermissionOption| o.kind.to_ascii_lowercase().contains("allow");

    options
        .iter()
        .find(|o| o.kind.eq_ignore_ascii_case("reject_once"))
        .or_else(|| {
            options.iter().find(|o| {
                let kind_l = o.kind.to_ascii_lowercase();
                kind_l.contains("reject") && !kind_l.contains("always")
            })
        })
        .or_else(|| {
            options
                .iter()
                .find(|o| o.kind.to_ascii_lowercase().contains("reject"))
        })
        .or_else(|| {
            options.iter().find(|o| {
                !is_allow(o)
                    && (o.option_id.eq_ignore_ascii_case("reject_once")
                        || o.option_id.eq_ignore_ascii_case("reject")
                        || o.option_id.eq_ignore_ascii_case("deny"))
            })
        })
        .or_else(|| {
            options.iter().find(|o| {
                !is_allow(o)
                    && (o.kind.to_ascii_lowercase().contains("deny")
                        || o.name.trim().eq_ignore_ascii_case("deny")
                        || o.name.trim().eq_ignore_ascii_case("reject"))
            })
        })
}

/// Fail-closed decision helper: prefer selecting a reject option so ACP servers
/// deny the single tool call and complete the turn immediately; fall back to
/// `Cancelled` only when no reject option is offered.
pub fn reject_or_cancel_decision(options: &[PermissionOption]) -> PermissionDecision {
    match find_reject_option(options) {
        Some(opt) => PermissionDecision::Selected {
            option_id: opt.option_id.clone(),
        },
        None => PermissionDecision::Cancelled,
    }
}

/// Fail-closed check for `auto_sandbox` (P1-5):
/// Auto-allows ONLY if `tool_kind ∈ {read, search, think}` AND every `location`
/// canonicalizes inside `workspace_root`.
pub fn is_auto_sandbox_safe(tool_kind: &str, locations: &[PathBuf], workspace_root: &Path) -> bool {
    let kind_ok = matches!(tool_kind, "read" | "search" | "think");
    if !kind_ok {
        return false;
    }
    if locations.is_empty() {
        return tool_kind == "think";
    }
    let Ok(ws_canon) = std::fs::canonicalize(workspace_root) else {
        return false;
    };
    locations.iter().all(|loc| {
        std::fs::canonicalize(loc)
            .map(|c| c.starts_with(&ws_canon))
            .unwrap_or(false)
    })
}

/// Format the Telegram approval card showing HTML-escaped verbatim `rawInput` as primary content (P1-6).
pub fn format_permission_html(
    tool_name: &str,
    tool_kind: &str,
    title: &str,
    raw_input: &Value,
) -> String {
    let primary = if let Some(cmd) = raw_input.get("CommandLine").and_then(|v| v.as_str()) {
        cmd.to_string()
    } else if let Some(path) = raw_input.get("Path").and_then(|v| v.as_str()) {
        path.to_string()
    } else if !raw_input.is_null() {
        serde_json::to_string_pretty(raw_input).unwrap_or_else(|_| raw_input.to_string())
    } else {
        title.to_string()
    };

    let truncated: String = if primary.chars().count() > 800 {
        format!("{}…", primary.chars().take(800).collect::<String>())
    } else {
        primary
    };

    format!(
        "🔐 <b>Permission requested</b> (<code>{}</code> · <code>{}</code>)\n<pre>{}</pre>\n<i>{}</i>",
        escape_html(tool_name),
        escape_html(tool_kind),
        escape_html(&truncated),
        escape_html(title),
    )
}

pub fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_policy(
    policy: ApprovalPolicy,
    allow_always_mode: AllowAlwaysMode,
    workspace_root: &Path,
    tool_name: &str,
    tool_kind: &str,
    title: &str,
    raw_input: &Value,
    locations: &[PathBuf],
    options: &[PermissionOption],
) -> PolicyResolution {
    match policy {
        ApprovalPolicy::DenyAll => PolicyResolution::Immediate {
            decision: reject_or_cancel_decision(options),
            label: "policy_deny_all".to_string(),
        },
        ApprovalPolicy::AutoSandbox => {
            if is_auto_sandbox_safe(tool_kind, locations, workspace_root) {
                if let Some(opt) = find_option_by_kind(options, "allow_once") {
                    return PolicyResolution::Immediate {
                        decision: PermissionDecision::Selected {
                            option_id: opt.option_id.clone(),
                        },
                        label: "policy_auto_sandbox_allow".to_string(),
                    };
                }
            }
            PolicyResolution::Immediate {
                decision: reject_or_cancel_decision(options),
                label: "policy_auto_sandbox_reject".to_string(),
            }
        }
        ApprovalPolicy::TelegramInteractive => {
            let filtered = filter_options(options, allow_always_mode);
            let preview_html = format_permission_html(tool_name, tool_kind, title, raw_input);
            PolicyResolution::PromptTelegram {
                filtered_options: filtered,
                preview_html,
            }
        }
    }
}

/// Generate a compact callback token (8 hex chars = 32 bits; callback_data stays well under 64 bytes).
pub fn new_perm_token() -> String {
    let raw = uuid::Uuid::new_v4().simple().to_string();
    raw[..8].to_string()
}

pub fn encode_callback_data(token: &str, option_idx: usize) -> String {
    format!("perm:{token}:{option_idx}")
}

pub fn decode_callback_data(data: &str) -> Option<(String, usize)> {
    let mut parts = data.split(':');
    if parts.next()? != "perm" {
        return None;
    }
    let token = parts.next()?.to_string();
    let idx: usize = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((token, idx))
}

#[allow(clippy::too_many_arguments)]
pub async fn record_audit(
    db: &Db,
    token: &str,
    profile_name: &str,
    chat_id: i64,
    tool_name: &str,
    tool_kind: &str,
    raw_input: &Value,
    decision: &str,
    decided_by: &str,
) -> Result<()> {
    db.record_permission_audit(PermissionAuditEntry {
        token: token.to_string(),
        profile_name: profile_name.to_string(),
        chat_id,
        tool_name: tool_name.to_string(),
        tool_kind: tool_kind.to_string(),
        raw_input_hash: hash_raw_input(raw_input),
        decision: decision.to_string(),
        decided_by: decided_by.to_string(),
        decided_at: unix_now(),
    })
    .await
}
