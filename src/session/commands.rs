//! Slash commands, status card rendering, model picker, memory flush, and Telegram callback queries.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use tracing::{error, warn};

use crate::agy_perms::resolve_managed_plan;
use crate::approval::{decode_callback_data, escape_html, record_audit};
use crate::approvals::{
    decode_action_approval_cb, execute_claimed_approval, render_action_approval_cancelled_html,
    render_action_approval_running_html,
};
use crate::backend::{PermissionDecision, PromptInput, RequestId};
use crate::board::{format_board_telegram, BoardStore};
use crate::chat_update::{
    collect_known_secrets, display_version, marker_path, remove_marker, scrub_secrets, short_sha,
    unix_now as chat_update_unix_now, write_marker, RestartMarker, BUSY_MSG, CHAT_UPDATE_LOCK,
};
use crate::config::{AgyPermissionMode, ApprovalPolicy, BackendConfig, BackendKind};
use crate::db::{unix_now, SessionRow, VendorSessionRow};
use crate::jobs::{
    decode_job_callback_data, render_job_peek_telegram, render_jobs_card_telegram, short_job_id,
    ActiveJobSummary, DelegateRequest, JobCallbackAction, SteerError,
};
use crate::memory::{
    format_search_telegram, format_stats_telegram, resolve_optional_board_db, SearchRequest,
    MEMORY_MD_WARN_BYTES, STATE_MD_WARN_WORDS,
};
use crate::self_heal::{
    clear_kill_switch, collect_heal_status, decode_heal_callback_data, format_heal_status_text,
    resolve_and_execute_heal_callback, resolve_self_heal_repo_path, set_kill_switch_off,
    HealCallbackOutcome,
};
use crate::self_review::{
    apply_rule_proposal_to_workspace, decode_rule_callback_data, format_learning_status_telegram,
    list_workspace_skills,
};
use crate::telegram::{
    is_authorized_callback, is_authorized_callback_with_groups, normalize_thread_id, InlineButton,
    TgCallbackQuery, TELEGRAM_MAX_CALLBACK_DATA_BYTES,
};

use super::*;

fn split_first_token(s: &str) -> (&str, &str) {
    let trimmed = s.trim();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim_start()),
        None => (trimmed, ""),
    }
}

fn format_multiple_active_jobs_for_steer(jobs: &[ActiveJobSummary]) -> String {
    let mut lines = Vec::with_capacity(jobs.len() + 1);
    lines.push(
        "Multiple background jobs are active — pick one with `/steer <job_id> <message>`:"
            .to_string(),
    );
    for j in jobs {
        let icon = if j.status == "running" { "🔄" } else { "⏳" };
        lines.push(format!(
            "• {icon} `{}` ({}) — {}",
            j.job_id, j.status, j.prompt_preview
        ));
    }
    lines.join("\n")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusMemorySummary {
    pub doc_count: usize,
    pub memory_md_bytes: Option<usize>,
    pub state_md_words: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusReviewSummary {
    pub turns_since_memory: u32,
    pub memory_turn_interval: u32,
    pub tools_since_skill: u32,
    pub skill_tool_interval: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusBoardSummary {
    pub ready: usize,
    pub in_progress: usize,
    pub needs_human: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusCardData {
    pub hub_name: String,
    pub version: String,
    pub paused: bool,
    pub profile_name: String,
    pub permission_tier: String,
    pub cli_dir_name: Option<String>,
    pub session_id: Option<String>,
    pub session_age_secs: Option<i64>,
    pub turn_count: u32,
    pub model: String,
    pub thought_level: String,
    pub running: bool,
    pub active_cooldowns: usize,
    pub bg_running: usize,
    pub bg_recent_24h: usize,
    pub memory: Option<StatusMemorySummary>,
    pub self_review: Option<StatusReviewSummary>,
    pub board: Option<StatusBoardSummary>,
    pub surfaces: Vec<String>,
}

pub fn shorten_session_id(id: &str) -> String {
    let trimmed = id.trim();
    let count = trimmed.chars().count();
    if count <= 14 {
        return trimmed.to_string();
    }
    let head: String = trimmed.chars().take(8).collect();
    let tail: String = trimmed.chars().skip(count.saturating_sub(4)).collect();
    format!("{head}…{tail}")
}

pub fn format_relative_age(delta_secs: i64) -> String {
    let s = delta_secs.max(0);
    if s <= 5 {
        "just now".to_string()
    } else if s < 60 {
        format!("{s}s ago")
    } else if s < 3600 {
        format!("{}m ago", s / 60)
    } else if s < 86_400 {
        let h = s / 3600;
        let m = (s % 3600) / 60;
        if m == 0 {
            format!("{h}h ago")
        } else {
            format!("{h}h {m}m ago")
        }
    } else {
        let d = s / 86_400;
        let h = (s % 86_400) / 3600;
        if h == 0 {
            format!("{d}d ago")
        } else {
            format!("{d}d {h}h ago")
        }
    }
}

pub fn format_status_card_telegram(data: &StatusCardData) -> String {
    let mut lines: Vec<String> = Vec::with_capacity(10);

    let pause_badge = if data.paused { " · ⏸ PAUSED" } else { "" };
    lines.push(format!(
        "⚡ **τ tau Status** · `{}` (`tau v{}`){}",
        data.hub_name, data.version, pause_badge
    ));

    let tier_str = match data.cli_dir_name.as_deref() {
        Some(dir) if !dir.is_empty() => format!("{} (`{dir}`)", data.permission_tier),
        _ => data.permission_tier.clone(),
    };
    lines.push(format!(
        "• **Profile:** `{}` · {}",
        data.profile_name, tier_str
    ));

    let session_str = match data.session_id.as_deref() {
        Some(sid) if !sid.trim().is_empty() => format!("`{}`", shorten_session_id(sid)),
        _ => "`(new)`".to_string(),
    };
    let turn_word = if data.turn_count == 1 { "turn" } else { "turns" };
    let age_part = match data.session_age_secs {
        Some(secs) => format!(" · active {}", format_relative_age(secs)),
        None => String::new(),
    };
    lines.push(format!(
        "• **Session:** {} · {} {}{}",
        session_str, data.turn_count, turn_word, age_part
    ));

    let state_str = if data.running {
        "🔄 (running)"
    } else {
        "🟢 (idle)"
    };
    let cd_word = if data.active_cooldowns == 1 {
        "cooldown"
    } else {
        "cooldowns"
    };
    let cd_str = if data.active_cooldowns > 0 {
        format!("⚠️ {} {}", data.active_cooldowns, cd_word)
    } else {
        format!("0 {cd_word}")
    };
    lines.push(format!(
        "• **Model:** `{}` (`{}`) · {} · {}",
        data.model, data.thought_level, state_str, cd_str
    ));

    lines.push(format!(
        "• **Jobs (/bg):** {} running · {} in 24h",
        data.bg_running, data.bg_recent_24h
    ));

    if let Some(ref mem) = data.memory {
        let mem_part = match mem.memory_md_bytes {
            Some(b) => {
                let kib = b as f64 / 1024.0;
                let max_kib = MEMORY_MD_WARN_BYTES as f64 / 1024.0;
                let warn = if b * 100 >= MEMORY_MD_WARN_BYTES * 95 { " ⚠️ compact" } else { "" };
                format!("{kib:.1}/{max_kib:.1} KiB{warn}")
            }
            None => "—".to_string(),
        };
        let state_part = match mem.state_md_words {
            Some(w) => {
                let warn = if w > STATE_MD_WARN_WORDS { " ⚠️" } else { "" };
                format!("{w}/{STATE_MD_WARN_WORDS}w{warn}")
            }
            None => "—".to_string(),
        };
        lines.push(format!(
            "• **Memory:** {} docs · MEMORY {} · STATE {}",
            mem.doc_count, mem_part, state_part
        ));
    }

    if let Some(ref sr) = data.self_review {
        lines.push(format!(
            "• **Self-review:** {}/{} turns · {}/{} tools",
            sr.turns_since_memory,
            sr.memory_turn_interval,
            sr.tools_since_skill,
            sr.skill_tool_interval
        ));
    }

    if let Some(ref board) = data.board {
        lines.push(format!(
            "• **Board:** {} ready · {} in_progress · {} needs_human",
            board.ready, board.in_progress, board.needs_human
        ));
    }

    let surfaces_str = if data.surfaces.is_empty() {
        "`none`".to_string()
    } else {
        data.surfaces
            .iter()
            .map(|s| format!("`{s}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    lines.push(format!("• **Surfaces:** {surfaces_str}"));

    lines.join("\n")
}


pub const MODEL_PICKER_MAX_MODELS: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMenuChoice {
    pub value: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMenuData {
    pub chat_id: i64,
    pub active_backend_id: String,
    /// Optional concise provider display label (e.g. `"agy"` when multiple configured presets
    /// share `agy acp`). Falls back to the matching `backends` choice label or `active_backend_id`.
    pub active_provider_label: Option<String>,
    pub active_backend_is_acp: bool,
    pub active_model: Option<String>,
    pub active_effort: Option<String>,
    pub backends: Vec<ModelMenuChoice>,
    pub acp_models: Vec<ModelMenuChoice>,
    pub thought_levels: Vec<ModelMenuChoice>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct ModelMenuSnapshot {
    backends: Vec<String>,
    acp_models: Vec<String>,
    thought_levels: Vec<String>,
}

impl ModelMenuSnapshot {
    fn from_data(data: &ModelMenuData) -> Self {
        Self {
            backends: data.backends.iter().map(|b| b.value.clone()).collect(),
            acp_models: data.acp_models.iter().map(|m| m.value.clone()).collect(),
            thought_levels: data.thought_levels.iter().map(|e| e.value.clone()).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelCallbackAction {
    Backend(String),
    BackendIndex(usize),
    AcpModel(String),
    AcpModelIndex(usize),
    Effort(String),
    EffortIndex(usize),
    Reset,
    Close,
}

pub fn format_effort_label(level: &str) -> String {
    match level.trim().to_ascii_lowercase().as_str() {
        "low" => "Low".to_string(),
        "medium" => "Medium".to_string(),
        "high" => "High".to_string(),
        "xhigh" | "max" => "Max".to_string(),
        other if !other.is_empty() => {
            let trimmed = level.trim();
            let mut chars = trimmed.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => trimmed.to_string(),
            }
        }
        _ => "Default".to_string(),
    }
}

pub fn normalize_effort_level(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Some("low".to_string()),
        "medium" => Some("medium".to_string()),
        "high" => Some("high".to_string()),
        "xhigh" | "max" => Some("xhigh".to_string()),
        _ => None,
    }
}

pub fn default_acp_thought_levels() -> Vec<ModelMenuChoice> {
    vec![
        ModelMenuChoice {
            value: "low".to_string(),
            label: "Low".to_string(),
        },
        ModelMenuChoice {
            value: "medium".to_string(),
            label: "Medium".to_string(),
        },
        ModelMenuChoice {
            value: "high".to_string(),
            label: "High".to_string(),
        },
        ModelMenuChoice {
            value: "xhigh".to_string(),
            label: "Max".to_string(),
        },
    ]
}

fn truncate_button_label(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

pub fn encode_model_backend_cb(chat_id: i64, backend_id: &str, idx: usize) -> String {
    let direct = format!("model:{chat_id}:backend:{backend_id}");
    if direct.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES && !backend_id.contains(':') {
        direct
    } else {
        format!("model:{chat_id}:b:{idx}")
    }
}

pub fn encode_model_acp_cb(chat_id: i64, model_id: &str, idx: usize) -> String {
    let direct = format!("model:{chat_id}:acp_model:{model_id}");
    if direct.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES && !model_id.contains(':') {
        direct
    } else {
        format!("model:{chat_id}:m:{idx}")
    }
}

pub fn encode_model_effort_cb(chat_id: i64, level: &str, idx: usize) -> String {
    let direct = format!("model:{chat_id}:effort:{level}");
    if direct.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES && !level.contains(':') {
        direct
    } else {
        format!("model:{chat_id}:e:{idx}")
    }
}

pub fn encode_model_reset_cb(chat_id: i64) -> String {
    format!("model:{chat_id}:reset")
}

pub fn encode_model_close_cb(chat_id: i64) -> String {
    format!("model:{chat_id}:close")
}

pub fn decode_model_callback_data(data: &str) -> Option<(i64, ModelCallbackAction)> {
    let rest = data.strip_prefix("model:")?;
    let (chat_str, tail) = rest.split_once(':')?;
    let chat_id: i64 = chat_str.parse().ok()?;
    let action = match tail {
        "reset" => ModelCallbackAction::Reset,
        "close" => ModelCallbackAction::Close,
        _ => {
            let (kind, val) = tail.split_once(':')?;
            if val.is_empty() {
                return None;
            }
            match kind {
                "backend" => ModelCallbackAction::Backend(val.to_string()),
                "b" => ModelCallbackAction::BackendIndex(val.parse().ok()?),
                "acp_model" => ModelCallbackAction::AcpModel(val.to_string()),
                "m" => ModelCallbackAction::AcpModelIndex(val.parse().ok()?),
                "effort" => ModelCallbackAction::Effort(val.to_string()),
                "e" => ModelCallbackAction::EffortIndex(val.parse().ok()?),
                _ => return None,
            }
        }
    };
    Some((chat_id, action))
}

fn is_generic_acp_wrapper(stem: &str) -> bool {
    matches!(
        stem,
        "python"
            | "python3"
            | "node"
            | "npx"
            | "uv"
            | "bun"
            | "deno"
            | "sh"
            | "bash"
            | "zsh"
            | "env"
            | "echo"
            | "true"
            | "false"
    )
}

fn acp_driver_group_key(bcfg: &BackendConfig) -> (String, String) {
    let raw_stem = Path::new(bcfg.command.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let stem = raw_stem
        .strip_suffix(".exe")
        .unwrap_or(&raw_stem)
        .to_string();

    if is_generic_acp_wrapper(&stem) {
        if let Some(script_arg) = bcfg.args.iter().find(|a| {
            let t = a.trim();
            !t.is_empty() && !t.starts_with('-') && !t.eq_ignore_ascii_case("acp")
        }) {
            return (format!("acp:{stem}:{}", script_arg.trim()), stem);
        }
    }
    (format!("acp:{stem}"), stem)
}

fn common_underscore_prefix(ids: &[String]) -> Option<String> {
    let first = ids.first()?;
    let mut prefix: Vec<&str> = first.split('_').collect();
    for id in &ids[1..] {
        let parts: Vec<&str> = id.split('_').collect();
        let common_len = prefix
            .iter()
            .zip(parts.iter())
            .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
            .count();
        prefix.truncate(common_len);
        if prefix.is_empty() {
            return None;
        }
    }
    let joined = prefix.join("_");
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn derive_provider_label(
    bcfg: &BackendConfig,
    members: &[String],
    rep_id: &str,
    exe_stem: &str,
) -> String {
    if bcfg.kind == BackendKind::HeadlessCli {
        return rep_id.to_string();
    }
    if bcfg.is_agy_backend() {
        return "agy".to_string();
    }
    if members.len() > 1 {
        if !exe_stem.is_empty() && !is_generic_acp_wrapper(exe_stem) {
            return exe_stem.to_string();
        }
        if let Some(prefix) = common_underscore_prefix(members) {
            return prefix;
        }
    }
    rep_id.to_string()
}

fn format_model_menu_active_line(data: &ModelMenuData) -> String {
    let provider_display = data
        .active_provider_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            data.backends
                .iter()
                .find(|b| b.value == data.active_backend_id)
                .map(|b| b.label.trim())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(&data.active_backend_id);
    let mut parts = vec![format!("<code>{}</code>", escape_html(provider_display))];
    if let Some(ref model) = data.active_model {
        let trimmed = model.trim();
        if !trimmed.is_empty()
            && !trimmed.eq_ignore_ascii_case(provider_display)
            && trimmed != data.active_backend_id
        {
            parts.push(format!("<code>{}</code>", escape_html(trimmed)));
        }
    }
    if data.active_backend_is_acp {
        if let Some(ref effort) = data.active_effort {
            let trimmed = effort.trim();
            if !trimmed.is_empty() {
                parts.push(format!(
                    "<code>{}</code>",
                    escape_html(&format_effort_label(trimmed))
                ));
            }
        }
    }
    parts.join(" · ")
}

/// Render the interactive Telegram `/model` picker message HTML and inline keyboard rows.
pub fn render_model_menu_telegram(data: &ModelMenuData) -> (String, Vec<Vec<InlineButton>>) {
    let html = format!(
        "🤖 <b>Model Picker</b>\nActive: {}",
        format_model_menu_active_line(data)
    );

    let mut rows: Vec<Vec<InlineButton>> = Vec::new();

    // 1. Distinct providers allowed for this profile (omitted cleanly when <= 1 provider exists; 2 per row)
    if data.backends.len() > 1 {
        let backend_buttons: Vec<InlineButton> = data
            .backends
            .iter()
            .enumerate()
            .map(|(idx, b)| {
                let is_active = b.value == data.active_backend_id;
                let label = truncate_button_label(&b.label, 24);
                InlineButton {
                    text: if is_active {
                        format!("✅ {label}")
                    } else {
                        label
                    },
                    callback_data: encode_model_backend_cb(data.chat_id, &b.value, idx),
                }
            })
            .collect();
        for chunk in backend_buttons.chunks(2) {
            rows.push(chunk.to_vec());
        }
    }

    // 2. Models for the active backend (ACP live catalogue or headless driver list; 2 per row)
    if !data.acp_models.is_empty() {
        let model_buttons: Vec<InlineButton> = data
            .acp_models
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let is_active = data.active_model.as_deref() == Some(m.value.as_str());
                let label = truncate_button_label(&m.label, 24);
                InlineButton {
                    text: if is_active {
                        format!("✅ {label}")
                    } else {
                        label
                    },
                    callback_data: encode_model_acp_cb(data.chat_id, &m.value, idx),
                }
            })
            .collect();
        for chunk in model_buttons.chunks(2) {
            rows.push(chunk.to_vec());
        }
    }

    // 3. Thinking / Effort toggle row (when active backend is ACP with thought levels)
    if data.active_backend_is_acp && !data.thought_levels.is_empty() {
        let effort_buttons: Vec<InlineButton> = data
            .thought_levels
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let is_active = data
                    .active_effort
                    .as_deref()
                    .map(|cur| cur.eq_ignore_ascii_case(&e.value))
                    .unwrap_or(false);
                let label = truncate_button_label(&format_effort_label(&e.label), 16);
                InlineButton {
                    text: if is_active {
                        format!("✅ {label}")
                    } else {
                        label
                    },
                    callback_data: encode_model_effort_cb(data.chat_id, &e.value, idx),
                }
            })
            .collect();
        for chunk in effort_buttons.chunks(4) {
            rows.push(chunk.to_vec());
        }
    }

    // 4. Footer row
    rows.push(vec![
        InlineButton {
            text: "🔄 Reset to default".to_string(),
            callback_data: encode_model_reset_cb(data.chat_id),
        },
        InlineButton {
            text: "✖️ Close".to_string(),
            callback_data: encode_model_close_cb(data.chat_id),
        },
    ]);

    (html, rows)
}

pub fn render_model_menu_closed_html(data: &ModelMenuData) -> String {
    format!(
        "🤖 <b>Model Picker closed</b> — {}",
        format_model_menu_active_line(data)
    )
}


impl ProfileRunner {
    /// Gather zero-LLM (<5ms) status card metrics for Telegram `/status`.
    pub async fn build_status_card_data(
        &self,
        scope_key: &str,
        target: ChatTarget,
    ) -> Result<StatusCardData> {
        let chat_id = target.chat_id;
        let now = unix_now();
        let session = self
            .load_or_default_session_for_scope(scope_key, chat_id)
            .await?;
        let vs = self
            .db
            .get_vendor_session(
                scope_key.to_string(),
                chat_id,
                session.active_backend_id.clone(),
            )
            .await
            .ok()
            .flatten();

        let running = self
            .active_turns
            .lock()
            .await
            .contains_key(&TurnKey::Interactive(target));
        let paused = self.db.is_paused().await.unwrap_or(false);
        let cooldowns = self.db.list_active_cooldowns().await.unwrap_or_default();
        let (bg_running, bg_recent_24h) = self
            .db
            .count_background_jobs_summary(Some(self.profile_name.clone()), now - 86_400)
            .await
            .unwrap_or((0, 0));

        let backend_cfg = self.config.raw.backends.get(&session.active_backend_id);
        let (permission_tier, cli_dir_name) = if let Some(bcfg) = backend_cfg {
            match resolve_managed_plan(
                &self.config,
                &self.profile_name,
                &self.profile_cfg,
                &session.active_backend_id,
                bcfg,
                None,
                None,
            ) {
                Ok(Some(plan)) => {
                    let tier = match plan.mode {
                        AgyPermissionMode::Trusted => "Trusted".to_string(),
                        AgyPermissionMode::Managed => "Managed".to_string(),
                        AgyPermissionMode::Locked => "Locked".to_string(),
                        AgyPermissionMode::Orchestrator => {
                            let worker_label = resolve_worker_managed_plan(
                                &self.config,
                                &self.profile_name,
                                &self.profile_cfg,
                                &session.active_backend_id,
                                bcfg,
                                None,
                                None,
                            )
                            .ok()
                            .flatten()
                            .filter(|wp| wp.is_worker)
                            .map(|wp| match wp.mode {
                                AgyPermissionMode::Trusted => "Trusted",
                                AgyPermissionMode::Managed => "Managed",
                                AgyPermissionMode::Locked => "Locked",
                                AgyPermissionMode::Orchestrator => "Orchestrator",
                            });
                            match worker_label {
                                Some(w) => format!("Orchestrator (workers: {w})"),
                                None => "Orchestrator".to_string(),
                            }
                        }
                    };
                    (tier, Some(plan.cli_dir_name))
                }
                _ => match crate::claude_perms::resolve_claude_managed_plan(
                    &self.config,
                    &self.profile_name,
                    &self.profile_cfg,
                    &session.active_backend_id,
                    bcfg,
                    None,
                    None,
                ) {
                    Ok(Some(cplan)) => {
                        let tier = match cplan.mode {
                            AgyPermissionMode::Trusted => "Trusted".to_string(),
                            AgyPermissionMode::Managed => "Managed".to_string(),
                            AgyPermissionMode::Locked => "Locked".to_string(),
                            AgyPermissionMode::Orchestrator => {
                                let worker_label = crate::claude_perms::resolve_claude_worker_plan(
                                    &self.config,
                                    &self.profile_name,
                                    &self.profile_cfg,
                                    &session.active_backend_id,
                                    bcfg,
                                    None,
                                    None,
                                )
                                .ok()
                                .flatten()
                                .map(|wp| match wp.mode {
                                    AgyPermissionMode::Trusted => "Trusted",
                                    AgyPermissionMode::Managed => "Managed",
                                    AgyPermissionMode::Locked => "Locked",
                                    AgyPermissionMode::Orchestrator => "Orchestrator",
                                });
                                match worker_label {
                                    Some(w) => format!("Orchestrator (workers: {w})"),
                                    None => "Orchestrator".to_string(),
                                }
                            }
                        };
                        (tier, None)
                    }
                    _ => {
                        let tier = if self.profile_cfg.approval_policy == ApprovalPolicy::DenyAll
                            && self.profile_cfg.policy_locked
                        {
                            "Locked"
                        } else if bcfg
                            .args
                            .iter()
                            .any(|a| a == "--dangerously-skip-permissions")
                        {
                            "Trusted"
                        } else {
                            "Managed"
                        };
                        (tier.to_string(), None)
                    }
                },
            }
        } else {
            let tier = if self.profile_cfg.policy_locked
                && self.effective_policy(&session) == ApprovalPolicy::DenyAll
            {
                "Locked"
            } else {
                "Managed"
            };
            (tier.to_string(), None)
        };

        let model = session
            .model_override
            .clone()
            .or_else(|| backend_cfg.and_then(|b| b.acp_model.clone()))
            .unwrap_or_else(|| session.active_backend_id.clone());
        let thought_level = session
            .effort_override
            .clone()
            .or_else(|| backend_cfg.and_then(|b| b.acp_thought_level.clone()))
            .unwrap_or_else(|| "default".to_string());

        let (session_id, session_age_secs) = match vs {
            Some(ref v) => {
                let ts = v.last_used_at.max(session.last_activity_at);
                let age = if ts > 0 { Some((now - ts).max(0)) } else { None };
                (Some(v.vendor_session_id.clone()), age)
            }
            None => {
                let age = if session.turn_count > 0 && session.last_activity_at > 0 {
                    Some((now - session.last_activity_at).max(0))
                } else {
                    None
                };
                (None, age)
            }
        };

        let ws_path = self
            .effective_workspace(&session)
            .unwrap_or_else(|_| PathBuf::from(&self.profile_cfg.workspace));

        let memory = if self.config.raw.memory.enabled {
            if let Some(ref mem_store) = self.memory {
                let prof = self.profile_name.clone();
                let ws_clone = ws_path.clone();
                let store = Arc::clone(mem_store);
                tokio::task::spawn_blocking(move || {
                    store.stats(None, &[(prof, ws_clone)]).ok().map(|st| {
                        let mut memory_md_bytes = None;
                        let mut state_md_words = None;
                        if let Some(ws_sum) = st.workspaces.first() {
                            for f in &ws_sum.files {
                                if f.exists && f.name == "MEMORY.md" {
                                    memory_md_bytes = Some(f.bytes);
                                } else if f.exists && f.name == "STATE.md" {
                                    state_md_words = Some(f.words);
                                }
                            }
                        }
                        StatusMemorySummary {
                            doc_count: st.total_docs,
                            memory_md_bytes,
                            state_md_words,
                        }
                    })
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            }
        } else {
            None
        };

        let self_review = if self.profile_cfg.self_review.enabled {
            let counters = self
                .db
                .get_review_counters(scope_key.to_string(), chat_id)
                .await
                .ok();
            Some(StatusReviewSummary {
                turns_since_memory: counters.as_ref().map(|c| c.turns_since_memory).unwrap_or(0),
                memory_turn_interval: self.profile_cfg.self_review.memory_turn_interval,
                tools_since_skill: counters.as_ref().map(|c| c.tools_since_skill).unwrap_or(0),
                skill_tool_interval: self.profile_cfg.self_review.skill_tool_interval,
            })
        } else {
            None
        };

        let board = if let Some(board_path) = resolve_optional_board_db(&self.config) {
            if board_path.is_file() {
                tokio::task::spawn_blocking(move || {
                    let store = BoardStore::open(&board_path).ok()?;
                    let cards = store.list(None, None, None).ok()?;
                    let mut ready = 0usize;
                    let mut in_progress = 0usize;
                    let mut needs_human = 0usize;
                    for c in &cards {
                        if matches!(c.status.as_str(), "done" | "archived") {
                            continue;
                        }
                        let is_human = c.status == "triage"
                            || c.labels.iter().any(|l| {
                                matches!(
                                    l.trim().to_ascii_lowercase().as_str(),
                                    "needs-human"
                                        | "needs_human"
                                        | "needs-approval"
                                        | "needs_approval"
                                )
                            });
                        if is_human {
                            needs_human += 1;
                        } else {
                            match c.status.as_str() {
                                "ready" => ready += 1,
                                "running" | "in_progress" | "review" => in_progress += 1,
                                _ => {}
                            }
                        }
                    }
                    Some(StatusBoardSummary {
                        ready,
                        in_progress,
                        needs_human,
                    })
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            }
        } else {
            None
        };

        let mut surfaces = Vec::new();
        if self.tg.is_some() || self.profile_cfg.telegram.is_some() {
            surfaces.push("telegram".to_string());
        }
        if self
            .config
            .raw
            .http
            .as_ref()
            .map(|h| h.enabled)
            .unwrap_or(false)
        {
            surfaces.push("http".to_string());
        }

        Ok(StatusCardData {
            hub_name: self.config.raw.hub.name.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            paused,
            profile_name: scope_key.to_string(),
            permission_tier,
            cli_dir_name,
            session_id,
            session_age_secs,
            turn_count: session.turn_count,
            model,
            thought_level,
            running,
            active_cooldowns: cooldowns.len(),
            bg_running,
            bg_recent_24h,
            memory,
            self_review,
            board,
            surfaces,
        })
    }


    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_handle_command(
        self: &Arc<Self>,
        chat_id: i64,
        thread_id: Option<i64>,
        is_private_chat: bool,
        from_user_id: Option<i64>,
        cmd: &str,
        arg: &str,
        message_id: i64,
    ) -> bool {
        let Some(ref tg) = self.tg else {
            return false;
        };
        let target = ChatTarget::new(chat_id, thread_id);
        let scope_key = self.session_profile_key(thread_id);
        match cmd {
            "/start" | "/help" => {
                let text = format!(
                    "**tau — {}**\n\n\
                    Send any message, photo, file, or voice note to talk to your agent.\n\n\
                    **Commands:**\n\
                    • `/new [--flush]` — start a fresh conversation (optionally flush memories first)\n\
                    • `/flush` — save session memories to workspace notes, then reset conversation\n\
                    • `/resume <id> [--force]` — attach to a saved session ID\n\
                    • `/search <query>` — instant 0-LLM search across workspace notes, turns, and board\n\
                    • `/memory` — instant 0-LLM memory index stats and file budgets\n\
                    • `/board [approve <id> [note]]` — instant 0-LLM board summary or owner card approval\n\
                    • `/bug <text>` — file a Kanban `bug` card immediately (0-LLM)\n\
                    • `/feedback <text>` — file a Kanban `ux` feedback card immediately (0-LLM)\n\
                    • `/refine [focus]` — run a manual self-review pass on recent work\n\
                    • `/learning` — show self-review counters, skills, and recent updates\n\
                    • `/status` — active backend, session, workspace, policy\n\
                    • `/usage [text]` — show live quota usage card (or text) and active cooldowns\n\
                    • `/backend [id|auto]` — view or pin backend\n\
                    • `/model [name|reset|default]` — open interactive model, backend & effort picker (or switch directly)\n\
                    • `/effort [low|medium|high|xhigh|max|default]` — switch thinking level\n\
                    • `/mode [interactive|auto|deny]` — switch approval policy\n\
                    • `/workspace [path|default]` — switch working directory (forces `/new`)\n\
                    • `/bg <task>` / `/delegate <task>` — run a task in a detached background worker\n\
                    • `/browser [--backend <name>] <task>` — background browser worker (defaults to the profile `browser_backend`)\n\
                    • `/jobs` — live background jobs card (peek, refresh, cancel)\n\
                    • `/steer [job_id|bg] <msg>` — soft-steer active turn or running background job mid-flight\n\
                    • `/followup <msg>` — queue a follow-up message to run right after the current turn without interrupting\n\
                    • `/queue [followup|steer]` — view or switch busy-chat queue mode (`followup` default | `steer`)\n\
                    • `/cancel [job_id|all]` — abort active turn, a specific job, or all\n\
                    • `/pause` / `/resume_hub` — pause or resume background dispatch\n\
                    • `/heal [status|off|on]` — inspect or toggle self-heal kill switch\n\
                    • `/update [check|force|rollback]` — update tau or restore `.tau.prev` (owner-only rollback; detached restart)",
                    self.profile_name
                );
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, None, thread_id)
                    .await;
                true
            }
            "/board" => {
                let board_path = self.resolve_board_db_path();
                let trimmed_arg = arg.trim();
                let sub = trimmed_arg.split_whitespace().next().unwrap_or("");
                if sub.eq_ignore_ascii_case("approve") {
                    let rest = trimmed_arg[sub.len()..].trim_start();
                    let (raw_card_id, raw_note) = rest
                        .split_once(char::is_whitespace)
                        .map(|(a, b)| (a, b.trim()))
                        .unwrap_or((rest, ""));
                    let card_id = raw_card_id.trim_matches('`').trim();
                    let note = (!raw_note.is_empty()).then(|| raw_note.to_string());
                    let text = if card_id.is_empty() {
                        "Usage: `/board approve <card_id> [optional note]`".to_string()
                    } else if !from_user_id
                        .is_some_and(|uid| self.config.allowed_users.contains(&uid))
                    {
                        "⛔ Owner approval requires an authorized Telegram owner user ID."
                            .to_string()
                    } else {
                        let actor = format!("telegram:user:{}", from_user_id.unwrap_or(chat_id));
                        let cid = card_id.to_string();
                        let res = tokio::task::spawn_blocking(move || -> Result<String> {
                            if !board_path.is_file() {
                                anyhow::bail!("no board database found yet");
                            }
                            let store = BoardStore::open(&board_path)?;
                            let card = store.approve(&cid, &actor, note.as_deref())?;
                            let safe_title = crate::markdown::sanitize_alert_field(&card.title, 120);
                            Ok(format!(
                                "✅ Approved card `{}` ({} → `{}`) by `{}`.",
                                card.id, safe_title, card.status, actor
                            ))
                        })
                        .await;
                        match res {
                            Ok(Ok(s)) => s,
                            Ok(Err(err)) => format!(
                                "⚠️ Board approve error: {}",
                                crate::markdown::sanitize_alert_field(&err.to_string(), 240)
                            ),
                            Err(err) => format!(
                                "⚠️ Board approve task failed: {}",
                                crate::markdown::sanitize_alert_field(&err.to_string(), 240)
                            ),
                        }
                    };
                    let _ = tg
                        .send_message_in_thread(chat_id, &text, true, None, thread_id)
                        .await;
                    return true;
                }
                let res = tokio::task::spawn_blocking(move || -> Result<String> {
                    if !board_path.is_file() {
                        return Ok("📋 **Board Summary**\nNo board database found yet.".to_string());
                    }
                    let store = BoardStore::open(&board_path)?;
                    let cards = store.list(None, None, None)?;
                    Ok(format_board_telegram(&cards))
                })
                .await;
                let text = match res {
                    Ok(Ok(s)) => s,
                    Ok(Err(err)) => format!("⚠️ Board error: `{err}`"),
                    Err(err) => format!("⚠️ Board task failed: `{err}`"),
                };
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, None, thread_id)
                    .await;
                true
            }
            "/bug" | "/feedback" => {
                let is_bug = cmd == "/bug";
                let trimmed = arg.trim();
                if trimmed.is_empty() {
                    let usage = if is_bug {
                        "Usage: `/bug <description>` — file a Kanban `bug` card immediately (0-LLM)."
                    } else {
                        "Usage: `/feedback <idea or friction>` — file a Kanban `ux` feedback card immediately (0-LLM)."
                    };
                    let _ = tg
                        .send_message_in_thread(chat_id, usage, true, Some(message_id), thread_id)
                        .await;
                    return true;
                }
                let board_path = self.resolve_board_db_path();
                let profile_name = self.profile_name.clone();
                let actor = format!("telegram:user:{}", from_user_id.unwrap_or(chat_id));
                let raw_text = trimmed.to_string();
                let res = tokio::task::spawn_blocking(move || -> Result<String> {
                    if let Some(parent) = board_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    let store = BoardStore::open(&board_path)?;
                    let card = create_quick_feedback_card(
                        &store,
                        &profile_name,
                        &actor,
                        &raw_text,
                        is_bug,
                    )?;
                    let safe_title = crate::markdown::sanitize_alert_field(&card.title, 120);
                    let (icon, kind_label) = if is_bug {
                        ("🐛", "bug")
                    } else {
                        ("💡", "ux")
                    };
                    Ok(format!(
                        "{icon} Filed `{kind_label}` card `{}`: {safe_title}",
                        card.id
                    ))
                })
                .await;
                let text = match res {
                    Ok(Ok(s)) => s,
                    Ok(Err(err)) => format!(
                        "⚠️ Failed to file card: {}",
                        crate::markdown::sanitize_alert_field(&err.to_string(), 240)
                    ),
                    Err(err) => format!(
                        "⚠️ Card filing task failed: {}",
                        crate::markdown::sanitize_alert_field(&err.to_string(), 240)
                    ),
                };
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, Some(message_id), thread_id)
                    .await;
                true
            }
            "/learning" => {
                let Ok(session) = self
                    .load_or_default_session_for_scope(&scope_key, chat_id)
                    .await
                else {
                    return true;
                };
                let workspace = self
                    .effective_workspace(&session)
                    .unwrap_or_else(|_| PathBuf::from(&self.profile_cfg.workspace));
                let counters = self
                    .db
                    .get_review_counters(scope_key.clone(), chat_id)
                    .await
                    .unwrap_or(crate::db::ReviewCountersRow {
                        profile_name: scope_key.clone(),
                        chat_id,
                        turns_since_memory: 0,
                        tools_since_skill: 0,
                        last_reviewed_turn_id: 0,
                        last_review_at: 0,
                    });
                let recent_ledger = self
                    .db
                    .list_self_review_ledger(Some(self.profile_name.clone()), 5)
                    .await
                    .unwrap_or_default();
                let pending_props = self
                    .db
                    .list_pending_rule_proposals(Some(self.profile_name.clone()), true)
                    .await
                    .unwrap_or_default();
                let skills = tokio::task::spawn_blocking(move || list_workspace_skills(&workspace))
                    .await
                    .unwrap_or_default();
                let text = format_learning_status_telegram(
                    &self.profile_name,
                    &self.profile_cfg.self_review,
                    &self.profile_cfg.effective_self_review_backend(),
                    &counters,
                    &skills,
                    &recent_ledger,
                    &pending_props,
                );
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, None, thread_id)
                    .await;
                true
            }
            "/refine" => {
                let focus = if arg.trim().is_empty() {
                    None
                } else {
                    Some(arg.trim().to_string())
                };
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        "🔎 Running manual self-review…",
                        false,
                        Some(message_id),
                        thread_id,
                    )
                    .await;
                let runner = Arc::clone(self);
                tokio::spawn(async move {
                    if let Err(err) = runner
                        .run_self_review_now(chat_id, thread_id, "manual", focus, false, true)
                        .await
                    {
                        if let Some(ref tg_bg) = runner.tg {
                            let _ = tg_bg
                                .send_message_in_thread(
                                    chat_id,
                                    &format!("⚠️ Self-review failed: `{err}`"),
                                    true,
                                    None,
                                    thread_id,
                                )
                                .await;
                        }
                    }
                });
                true
            }
            "/bg" | "/delegate" | "/browser" => {
                let is_browser = cmd == "/browser";
                if arg.is_empty() {
                    let usage = if is_browser {
                        "Usage: `/browser [--backend <name>] <task>` — runs a task in a detached background worker with the browser/checkout preamble."
                    } else {
                        "Usage: `/bg <task>` (or `/delegate <task>`) — runs a task in a detached background worker."
                    };
                    let _ = tg.send_message(chat_id, usage, true, None).await;
                    return true;
                }
                let (prompt, backend_override, backend_pinned) = if is_browser {
                    let (explicit_backend, task) = match parse_browser_command_args(arg) {
                        Ok(parsed) => parsed,
                        Err(msg) => {
                            let _ = tg.send_message(chat_id, msg, true, None).await;
                            return true;
                        }
                    };
                    let backend_pinned = explicit_backend.is_some();
                    let backend_override = if let Some(b) = explicit_backend {
                        if !self.config.raw.backends.contains_key(b) {
                            let available = self
                                .config
                                .raw
                                .backends
                                .keys()
                                .map(String::as_str)
                                .collect::<Vec<_>>()
                                .join(", ");
                            let msg = if available.is_empty() {
                                format!("Unknown backend `{b}` (no backends configured).")
                            } else {
                                format!("Unknown backend `{b}`. Available: {available}")
                            };
                            let _ = tg.send_message(chat_id, &msg, true, None).await;
                            return true;
                        }
                        Some(b.to_string())
                    } else {
                        crate::browser::default_browser_backend(
                            &self.config.raw,
                            &self.profile_name,
                        )
                    };
                    let sites = crate::browser::configured_browser_sites(&self.config.raw);
                    (
                        crate::browser::build_browser_prompt(task, None, None, &sites),
                        backend_override,
                        backend_pinned,
                    )
                } else {
                    (arg.to_string(), None, false)
                };
                match self
                    .jobs
                    .submit(DelegateRequest {
                        profile_name: self.profile_name.clone(),
                        prompt,
                        attachments: Vec::new(),
                        chat_id,
                        thread_id,
                        workspace: None,
                        backend_override,
                        backend_pinned,
                        notify: true,
                        origin: "telegram".to_string(),
                        verify_cmd: None,
                        done_when: None,
                        max_nudges: None,
                        retry_of: None,
                        ..Default::default()
                    })
                    .await
                {
                    Ok(accepted) => {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!(
                                    "🚀 Background job `{}` ({}).\nUse `/jobs` to inspect or `/cancel {}` to abort.",
                                    accepted.job_id, accepted.status, accepted.job_id
                                ),
                                true,
                                Some(message_id),
                                thread_id,
                            )
                            .await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!("⚠️ Failed to start background job: `{err}`"),
                                true,
                                Some(message_id),
                                thread_id,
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
                        let progress = self.jobs.snapshot_live_progress().await;
                        let known_secrets = collect_known_secrets(&self.config);
                        let (html, rows) =
                            render_jobs_card_telegram(&jobs, &progress, unix_now(), &known_secrets);
                        let _ = tg
                            .send_html_with_keyboard_rows_in_thread(
                                chat_id, &html, &rows, None, thread_id,
                            )
                            .await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!("⚠️ Failed to list jobs: `{err}`"),
                                true,
                                None,
                                thread_id,
                            )
                            .await;
                    }
                }
                true
            }
            "/steer" => {
                if arg.is_empty() {
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "Usage: `/steer [job_id|bg] <message>` — steers the active turn or a running background job mid-flight.",
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }

                let (first_tok, rest) = split_first_token(arg);

                // 1. Explicit `/steer <job_id> <msg>` targeting a `job-...` ID
                if first_tok.starts_with("job-") {
                    if rest.is_empty() {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                "Usage: `/steer <job_id> <message>` — provide a steering instruction after the job ID.",
                                true,
                                Some(message_id),
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    let owned_by_chat = match self.jobs.get_job(first_tok).await {
                        Ok(Some(row)) => {
                            row.profile_name == self.profile_name && row.chat_id == chat_id
                        }
                        _ => false,
                    };
                    if !owned_by_chat {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!("⚠️ No active background job `{first_tok}` found."),
                                true,
                                Some(message_id),
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    let reply = match self.jobs.steer_job(first_tok, rest).await {
                        Ok(acc) => format!("🎯 Steering `{}`...", acc.job_id),
                        Err(SteerError::NotFound(id)) => {
                            format!("⚠️ No active background job `{id}` found.")
                        }
                        Err(SteerError::NotActive { job_id, status }) => {
                            format!("⚠️ Background job `{job_id}` is not active (status: `{status}`).")
                        }
                        Err(err) => format!("⚠️ Failed to steer `{first_tok}`: `{err}`"),
                    };
                    let _ = tg
                        .send_message_in_thread(chat_id, &reply, true, Some(message_id), thread_id)
                        .await;
                    return true;
                }

                // 2. Explicit `/steer bg <msg>` targeting this chat's active background job
                if first_tok.eq_ignore_ascii_case("bg") {
                    if rest.is_empty() {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                "Usage: `/steer bg <message>` — steers the active background job.",
                                true,
                                Some(message_id),
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    let active_bg = self
                        .jobs
                        .running_jobs_for_chat(&self.profile_name, chat_id)
                        .await;
                    let reply = match active_bg.as_slice() {
                        [] => "No active background jobs to steer.".to_string(),
                        [single] => match self.jobs.steer_job(&single.job_id, rest).await {
                            Ok(acc) => format!("🎯 Steering `{}`...", acc.job_id),
                            Err(err) => {
                                format!("⚠️ Failed to steer `{}`: `{err}`", single.job_id)
                            }
                        },
                        many => format_multiple_active_jobs_for_steer(many),
                    };
                    let _ = tg
                        .send_message_in_thread(chat_id, &reply, true, Some(message_id), thread_id)
                        .await;
                    return true;
                }

                // 3. Default `/steer <msg>`:
                //    - If main chat has an active interactive turn -> steer main chat.
                //    - If main chat is idle AND background job(s) are active -> auto-steer single job
                //      or list multiple active jobs cleanly.
                //    - If main chat is idle AND 0 background jobs are active -> submit immediately in main chat.
                let interactive_busy = {
                    let mut map = self.chat_queues.lock().await;
                    let entry = map.entry(target).or_default();
                    if entry.running {
                        let old_mid = entry.pending.as_ref().and_then(|p| p.busy_notice_msg_id);
                        entry.pending = Some(PendingPrompt {
                            text: arg.to_string(),
                            attachments: Vec::new(),
                            last_message_id: message_id,
                            busy_notice_msg_id: None,
                            prompt_count: 1,
                            is_private_chat,
                        });
                        Some(old_mid)
                    } else {
                        None
                    }
                };
                if let Some(old_busy_mid) = interactive_busy {
                    if let Some(mid) = old_busy_mid {
                        let _ = tg
                            .edit_message(chat_id, mid, "🔀 Replaced by `/steer`.", true, true)
                            .await;
                    }
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "🔀 Steering — settling current tool boundary and running your new message next on this warm session.",
                            false,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    let _ = self.steer_active_interactive_turn(target).await;
                    return true;
                }

                let active_bg = self
                    .jobs
                    .running_jobs_for_chat(&self.profile_name, chat_id)
                    .await;
                if active_bg.len() == 1 {
                    let single = &active_bg[0];
                    let reply = match self.jobs.steer_job(&single.job_id, arg).await {
                        Ok(acc) => format!("🎯 Steering `{}`...", acc.job_id),
                        Err(err) => format!("⚠️ Failed to steer `{}`: `{err}`", single.job_id),
                    };
                    let _ = tg
                        .send_message_in_thread(chat_id, &reply, true, Some(message_id), thread_id)
                        .await;
                    return true;
                } else if active_bg.len() > 1 {
                    let reply = format_multiple_active_jobs_for_steer(&active_bg);
                    let _ = tg
                        .send_message_in_thread(chat_id, &reply, true, Some(message_id), thread_id)
                        .await;
                    return true;
                }

                // Main chat is idle and no background jobs are running: claim main chat queue.
                let (became_busy, old_busy_mid) = {
                    let mut map = self.chat_queues.lock().await;
                    let entry = map.entry(target).or_default();
                    if entry.running {
                        let old_mid = entry.pending.as_ref().and_then(|p| p.busy_notice_msg_id);
                        entry.pending = Some(PendingPrompt {
                            text: arg.to_string(),
                            attachments: Vec::new(),
                            last_message_id: message_id,
                            busy_notice_msg_id: None,
                            prompt_count: 1,
                            is_private_chat,
                        });
                        (true, old_mid)
                    } else {
                        entry.running = true;
                        (false, None)
                    }
                };
                if became_busy {
                    if let Some(mid) = old_busy_mid {
                        let _ = tg
                            .edit_message(chat_id, mid, "🔀 Replaced by `/steer`.", true, true)
                            .await;
                    }
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "🔀 Steering — settling current tool boundary and running your new message next on this warm session.",
                            false,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    let _ = self.steer_active_interactive_turn(target).await;
                } else {
                    let runner = Arc::clone(self);
                    let prompt_input = PromptInput {
                        text: arg.to_string(),
                        attachments: Vec::new(),
                    };
                    tokio::spawn(async move {
                        runner
                            .run_interactive_drain_loop(
                                target,
                                is_private_chat,
                                prompt_input,
                                Some(message_id),
                            )
                            .await;
                    });
                }
                true
            }
            "/followup" => {
                if arg.is_empty() {
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "Usage: `/followup <message>` — queues a follow-up prompt to run immediately after the active turn finishes without interrupting it.",
                            true,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    return true;
                }
                let (run_now, send_notice) = {
                    let mut map = self.chat_queues.lock().await;
                    let entry = map.entry(target).or_default();
                    if entry.running {
                        let is_first = match entry.pending.as_mut() {
                            Some(existing) => {
                                if !existing.text.is_empty() {
                                    existing.text.push_str("\n\n");
                                }
                                existing.text.push_str(arg);
                                existing.last_message_id = message_id;
                                existing.prompt_count += 1;
                                false
                            }
                            None => {
                                entry.pending = Some(PendingPrompt {
                                    text: arg.to_string(),
                                    attachments: Vec::new(),
                                    last_message_id: message_id,
                                    busy_notice_msg_id: None,
                                    prompt_count: 1,
                                    is_private_chat,
                                });
                                true
                            }
                        };
                        (false, is_first)
                    } else {
                        entry.running = true;
                        (true, false)
                    }
                };
                if run_now {
                    let runner = Arc::clone(self);
                    let prompt_input = PromptInput {
                        text: arg.to_string(),
                        attachments: Vec::new(),
                    };
                    tokio::spawn(async move {
                        runner
                            .run_interactive_drain_loop(
                                target,
                                is_private_chat,
                                prompt_input,
                                Some(message_id),
                            )
                            .await;
                    });
                } else if send_notice {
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
                    let html = "📝 <b>Follow-up queued</b> — will run right after the current turn completes without interrupting it.";
                    if let Ok(sent) = tg
                        .send_html_with_keyboard_in_thread(chat_id, html, &buttons, None, thread_id)
                        .await
                    {
                        let mut map = self.chat_queues.lock().await;
                        if let Some(pending) = map.get_mut(&target).and_then(|s| s.pending.as_mut())
                        {
                            pending.busy_notice_msg_id = Some(sent.message_id);
                        }
                    }
                } else {
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "📝 Appended to queued follow-up message.",
                            false,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                }
                true
            }
            "/queue" => {
                if arg.is_empty() {
                    let mode = self.effective_queue_mode(target);
                    let label = match mode {
                        QueueMode::Followup => "followup (queue without interrupting)",
                        QueueMode::Steer => "steer (soft-steer active turn at tool boundary)",
                    };
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!(
                                "📬 Queue mode: `{label}`.\nSwitch with `/queue followup` or `/queue steer`."
                            ),
                            true,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    return true;
                }
                let new_mode = match arg.trim().to_ascii_lowercase().as_str() {
                    "followup" | "follow-up" | "queue" | "default" => Some(QueueMode::Followup),
                    "steer" | "interrupt" => Some(QueueMode::Steer),
                    _ => None,
                };
                match new_mode {
                    Some(m) => {
                        self.set_chat_queue_mode(target, m);
                        let desc = match m {
                            QueueMode::Followup => {
                                "✅ Queue mode set to `followup` — new messages wait until the active turn finishes."
                            }
                            QueueMode::Steer => {
                                "✅ Queue mode set to `steer` — new messages soft-steer the active turn at the next tool boundary."
                            }
                        };
                        let _ = tg
                            .send_message_in_thread(chat_id, desc, true, Some(message_id), thread_id)
                            .await;
                    }
                    None => {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                "Usage: `/queue [followup|steer]`",
                                true,
                                Some(message_id),
                                thread_id,
                            )
                            .await;
                    }
                }
                true
            }
            "/cancel" => {
                if arg.is_empty() {
                    let msg = self.cancel_active_turn(target).await;
                    let _ = tg
                        .send_message_in_thread(chat_id, &msg, false, None, thread_id)
                        .await;
                } else if arg.eq_ignore_ascii_case("all") {
                    let cleared_pending = {
                        let mut map = self.chat_queues.lock().await;
                        map.get_mut(&target)
                            .and_then(|s| s.pending.take())
                    };
                    if let Some(p) = cleared_pending {
                        if let Some(mid) = p.busy_notice_msg_id {
                            let _ = tg
                                .edit_message(chat_id, mid, "🚫 Cancelled queued prompt.", false, true)
                                .await;
                        }
                    }
                    let interactive_msg = self.cancel_active_turn(target).await;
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
            "/heal" => {
                let sub = arg
                    .split_whitespace()
                    .next()
                    .unwrap_or("status")
                    .to_ascii_lowercase();
                let is_owner = from_user_id
                    .is_some_and(|uid| self.config.allowed_users.contains(&uid));
                let reply = match sub.as_str() {
                    "status" => match collect_heal_status(&self.config, &self.db).await {
                        Ok(report) => format!("🩺 **Self-Heal**\n```\n{}\n```", format_heal_status_text(&report)),
                        Err(err) => format!("⚠️ Failed to collect self-heal status: `{err}`"),
                    },
                    "off" => {
                        if !is_owner {
                            "⛔ `/heal off` requires an allowlisted owner.".to_string()
                        } else if let Err(err) = set_kill_switch_off(&self.db).await {
                            format!("⚠️ Failed setting self-heal kill switch: `{err}`")
                        } else {
                            "🛑 Self-heal kill switch engaged (`mode = off` in `hub_kv`). Dispatch halted immediately.".to_string()
                        }
                    }
                    "on" => {
                        if !is_owner {
                            "⛔ `/heal on` requires an allowlisted owner.".to_string()
                        } else if let Err(err) = clear_kill_switch(&self.db).await {
                            format!("⚠️ Failed clearing self-heal kill switch: `{err}`")
                        } else {
                            let mode = self.config.raw.self_heal.mode.as_str();
                            format!("✅ Self-heal kill switch cleared (effective mode: `{mode}`).")
                        }
                    }
                    _ => "Usage: `/heal [status|off|on]`".to_string(),
                };
                let _ = tg
                    .send_message_in_thread(chat_id, &reply, true, None, thread_id)
                    .await;
                true
            }
            "/update" => {
                // Native owner-only `/update rollback`: ZERO `background_jobs` SQLite queries and
                // ZERO `tau delegate` dependency so emergency recovery works even if the DB schema
                // or job engine is degraded.
                if let Some(rollback_parse) = parse_update_rollback_command(arg) {
                    if let Err(usage) = rollback_parse {
                        let _ = tg
                            .send_message_in_thread(chat_id, usage, true, None, thread_id)
                            .await;
                        return true;
                    }
                    if !is_owner_authorized(from_user_id, &self.config.allowed_users) {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                "⛔ `/update rollback` requires an allowlisted owner.",
                                true,
                                None,
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    let Some(guard) = CHAT_UPDATE_LOCK.try_acquire() else {
                        let _ = tg
                            .send_message_in_thread(chat_id, BUSY_MSG, true, None, thread_id)
                            .await;
                        return true;
                    };

                    let tg_bg = Arc::clone(tg);
                    let cfg_bg = Arc::clone(&self.config);
                    let profile_bg = self.profile_name.clone();
                    tokio::spawn(async move {
                        let _guard = guard;
                        let secrets = collect_known_secrets(&cfg_bg);
                        let install_path = match std::env::current_exe() {
                            Ok(p) => p,
                            Err(err) => {
                                let detail = scrub_secrets(&format!("{err:#}"), &secrets);
                                let _ = tg_bg
                                    .send_message_in_thread(
                                        chat_id,
                                        &format!(
                                            "❌ Rollback failed — could not resolve current binary path: `{detail}`"
                                        ),
                                        true,
                                        None,
                                        thread_id,
                                    )
                                    .await;
                                return;
                            }
                        };

                        let restored = match crate::update::restore_from_prev_binary(&install_path)
                            .await
                        {
                            Ok(r) => r,
                            Err(err) => {
                                let detail = scrub_secrets(&format!("{err:#}"), &secrets);
                                let _ = tg_bg
                                    .send_message_in_thread(
                                        chat_id,
                                        &format!(
                                            "❌ Rollback failed — running binary was not changed: `{detail}`"
                                        ),
                                        true,
                                        None,
                                        thread_id,
                                    )
                                    .await;
                                return;
                            }
                        };

                        let restored_ver = display_version(&restored.restored_version);
                        let sha_note = restored
                            .restored_sha256
                            .as_deref()
                            .map(|s| format!(" (`{}`)", short_sha(s)))
                            .unwrap_or_default();
                        let current_ver = display_version(env!("CARGO_PKG_VERSION"));

                        let service = crate::update::OsServiceManager::resolve(
                            None,
                            cfg_bg.raw.hub.service_name.as_deref(),
                        );
                        let active = service.is_active().await.unwrap_or(false);
                        if !active {
                            let _ = tg_bg
                                .send_message_in_thread(
                                    chat_id,
                                    &format!(
                                        "⏪ **tau rolled back**: {current_ver} → {restored_ver}{sha_note}\nℹ️ Service `{}` is not active — restart it manually to load the restored binary.",
                                        service.describe()
                                    ),
                                    true,
                                    None,
                                    thread_id,
                                )
                                .await;
                            return;
                        }

                        let mpath = marker_path(&cfg_bg.state_db_path);
                        let marker = RestartMarker {
                            profile: profile_bg,
                            chat_id,
                            thread_id,
                            old_version: current_ver.clone(),
                            new_version: Some(restored_ver.clone()),
                            sha256: restored.restored_sha256.clone(),
                            created_at: chat_update_unix_now(),
                        };
                        let marker_note = match write_marker(&mpath, &marker) {
                            Ok(()) => String::new(),
                            Err(err) => {
                                warn!(error = %err, "failed to write rollback restart marker");
                                "\n(couldn't write restart marker, so there will be no back-online ping)"
                                    .to_string()
                            }
                        };

                        let _ = tg_bg
                            .send_message_in_thread(
                                chat_id,
                                &format!(
                                    "⏪ **tau rolled back**: {current_ver} → {restored_ver}{sha_note}\n🔄 Restarting `{}` in ~2s…{marker_note}",
                                    service.describe()
                                ),
                                true,
                                None,
                                thread_id,
                            )
                            .await;

                        use crate::update::ServiceManager;
                        match service.restart(true).await {
                            Ok(()) => {
                                // Keep the update lock held while the detached restart takes effect.
                                tokio::time::sleep(Duration::from_secs(60)).await;
                            }
                            Err(err) => {
                                remove_marker(&mpath);
                                let detail = scrub_secrets(&format!("{err:#}"), &secrets);
                                let _ = tg_bg
                                    .send_message_in_thread(
                                        chat_id,
                                        &format!(
                                            "⚠️ Binary restored to {restored_ver}, but scheduling the restart failed: `{detail}`. Restart `{}` manually.",
                                            service.describe()
                                        ),
                                        true,
                                        None,
                                        thread_id,
                                    )
                                    .await;
                            }
                        }
                    });
                    return true;
                }

                // Non-blocking: replies immediately, runs the update in a spawned task.
                crate::chat_update::handle_update_command(
                    Arc::clone(tg),
                    Arc::clone(&self.config),
                    Arc::clone(&self.jobs),
                    self.profile_name.clone(),
                    chat_id,
                    thread_id,
                    arg,
                )
                .await;
                true
            }
            "/status" => {
                let Ok(card) = self.build_status_card_data(&scope_key, target).await else {
                    return true;
                };
                let text = format_status_card_telegram(&card);
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, None, thread_id)
                    .await;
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
                let wants_flush = arg.split_whitespace().any(|t| t == "--flush");
                if wants_flush {
                    self.spawn_flush_command(target);
                    return true;
                }
                let _ = self
                    .db
                    .delete_all_vendor_sessions_for_chat(scope_key.clone(), chat_id)
                    .await;
                self.live_sessions
                    .lock()
                    .await
                    .retain(|(sk, cid, _), _| !(sk == &scope_key && *cid == chat_id));
                let _ = self
                    .db
                    .reset_session_turn_count(scope_key, chat_id)
                    .await;
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        "Started a fresh conversation.",
                        false,
                        None,
                        thread_id,
                    )
                    .await;
                true
            }
            "/flush" => {
                self.spawn_flush_command(target);
                true
            }
            "/search" => {
                if arg.is_empty() {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "Usage: `/search <query>` — instant 0-LLM search across workspace notes, turns, and board cards.",
                            true,
                            None,
                        )
                        .await;
                    return true;
                }
                let Some(ref mem) = self.memory else {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "⚠️ Memory index is disabled (`[memory] enabled = false`).",
                            true,
                            None,
                        )
                        .await;
                    return true;
                };
                let Ok(session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                let workspace = self
                    .effective_workspace(&session)
                    .unwrap_or_else(|_| PathBuf::from(&self.profile_cfg.workspace));
                let mem_clone = Arc::clone(mem);
                let profile = self.profile_name.clone();
                let query = arg.to_string();
                let half_life = self.config.raw.memory.decay_half_life_days;
                let res = tokio::task::spawn_blocking(move || -> Result<Vec<crate::memory::SearchHit>> {
                    let _ = mem_clone.reindex_workspace(&profile, &workspace);
                    let mut req = SearchRequest::new(&query);
                    req.limit = 8;
                    req.decay_half_life_days = half_life;
                    mem_clone.search(&req)
                })
                .await;
                match res {
                    Ok(Ok(hits)) => {
                        let text = format_search_telegram(arg, &hits);
                        let _ = tg.send_message(chat_id, &text, true, None).await;
                    }
                    Ok(Err(err)) => {
                        let _ = tg
                            .send_message(chat_id, &format!("⚠️ Memory search error: `{err}`"), true, None)
                            .await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message(chat_id, &format!("⚠️ Memory search task failed: `{err}`"), true, None)
                            .await;
                    }
                }
                true
            }
            "/memory" => {
                let Some(ref mem) = self.memory else {
                    let _ = tg
                        .send_message(
                            chat_id,
                            "⚠️ Memory index is disabled (`[memory] enabled = false`).",
                            true,
                            None,
                        )
                        .await;
                    return true;
                };
                let Ok(session) = self.load_or_default_session(chat_id).await else {
                    return true;
                };
                let workspace = self
                    .effective_workspace(&session)
                    .unwrap_or_else(|_| PathBuf::from(&self.profile_cfg.workspace));
                let mem_clone = Arc::clone(mem);
                let profile = self.profile_name.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let _ = mem_clone.reindex_workspace(&profile, &workspace);
                    mem_clone.stats(Some(&profile), &[(profile.clone(), workspace)])
                })
                .await;
                match res {
                    Ok(Ok(stats)) => {
                        let text = format_stats_telegram(&stats);
                        let _ = tg.send_message(chat_id, &text, true, None).await;
                    }
                    Ok(Err(err)) => {
                        let _ = tg
                            .send_message(chat_id, &format!("⚠️ Memory stats error: `{err}`"), true, None)
                            .await;
                    }
                    Err(err) => {
                        let _ = tg
                            .send_message(chat_id, &format!("⚠️ Memory stats task failed: `{err}`"), true, None)
                            .await;
                    }
                }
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
                let Ok(mut session) = self
                    .load_or_default_session_for_scope(&scope_key, chat_id)
                    .await
                else {
                    return true;
                };
                if arg.is_empty() {
                    let mut list = vec![self.profile_cfg.primary_backend.clone()];
                    list.extend(self.profile_cfg.fallback_backends.clone());
                    let model = session
                        .model_override
                        .clone()
                        .or_else(|| {
                            self.config
                                .raw
                                .backends
                                .get(&session.active_backend_id)
                                .and_then(|b| {
                                    crate::models::profile_default_model(
                                        &self.profile_cfg,
                                        &session.active_backend_id,
                                        b,
                                    )
                                })
                        })
                        .unwrap_or_else(|| "(backend default)".to_string());
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!(
                                "Active backend: `{}` · model `{model}`\nConfigured chain: `{}`\nSwitch with `/backend <id> [model]`, `/backend <id> search <text>`, `/backend auto`, or `/model`.",
                                session.active_backend_id,
                                list.join(" -> ")
                            ),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }
                let (backend_arg, model_arg) = match arg.split_once(char::is_whitespace) {
                    Some((b, rest)) => (b.trim(), rest.trim()),
                    None => (arg, ""),
                };
                let chosen = if backend_arg.eq_ignore_ascii_case("auto") {
                    self.profile_cfg.primary_backend.clone()
                } else {
                    if !self.backends.contains_key(backend_arg) {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!("Unknown backend `{backend_arg}`."),
                                true,
                                None,
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    backend_arg.to_string()
                };
                let search = model_arg
                    .strip_prefix("search")
                    .filter(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
                    .map(str::trim);
                let model_choice = if model_arg.is_empty() || search.is_some() {
                    None
                } else {
                    match crate::models::resolve_model_choice(&self.config, &chosen, model_arg).await {
                        Ok(m) => Some(m),
                        Err(err) => {
                            let _ = tg
                                .send_message_in_thread(
                                    chat_id,
                                    &format!("⚠️ {err}\nTry `/backend {chosen} search <text>` to browse models."),
                                    true,
                                    None,
                                    thread_id,
                                )
                                .await;
                            return true;
                        }
                    }
                };
                if session.active_backend_id != chosen {
                    session.active_backend_id = chosen.clone();
                    session.model_override = None;
                }
                if model_choice.is_some() {
                    session.model_override = model_choice.clone();
                }
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                if let Some(ref m) = model_choice {
                    let _ = self
                        .apply_live_session_config(&scope_key, chat_id, thread_id, &chosen, "model", m)
                        .await;
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!("Backend set to `{chosen}` · model `{m}`."),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }
                // No model given: show the backend's model list as an inline keyboard.
                if let Some(b) = self.config.raw.backends.get(&chosen) {
                    if crate::models::ModelFamily::of(b) == crate::models::ModelFamily::OpenRouter {
                        let _ = crate::models::load_openrouter_catalog(
                            &crate::models::state_dir(&self.config),
                            false,
                        )
                        .await;
                    }
                }
                let menu_data = self
                    .collect_model_menu_data_filtered(&scope_key, chat_id, &session, search.filter(|q| !q.is_empty()))
                    .await;
                let (html, rows) = render_model_menu_telegram(&menu_data);
                let header = match search.filter(|q| !q.is_empty()) {
                    Some(q) => format!("Backend set to <code>{}</code> · models matching <code>{}</code>:\n", escape_html(&chosen), escape_html(q)),
                    None => format!("Backend set to <code>{}</code>. Pick a model:\n", escape_html(&chosen)),
                };
                if let Ok(sent) = tg
                    .send_html_with_keyboard_rows_in_thread(
                        chat_id,
                        &format!("{header}{html}"),
                        &rows,
                        None,
                        thread_id,
                    )
                    .await
                {
                    self.store_model_menu_snapshot(&scope_key, chat_id, sent.message_id, &menu_data)
                        .await;
                }
                true
            }
            "/model" => {
                let Ok(mut session) = self
                    .load_or_default_session_for_scope(&scope_key, chat_id)
                    .await
                else {
                    return true;
                };
                if arg.is_empty() {
                    let menu_data = self
                        .collect_model_menu_data(&scope_key, chat_id, &session)
                        .await;
                    let (html, rows) = render_model_menu_telegram(&menu_data);
                    if let Ok(sent) = tg
                        .send_html_with_keyboard_rows_in_thread(
                            chat_id, &html, &rows, None, thread_id,
                        )
                        .await
                    {
                        self.store_model_menu_snapshot(
                            &scope_key,
                            chat_id,
                            sent.message_id,
                            &menu_data,
                        )
                        .await;
                    }
                    return true;
                }
                if arg.eq_ignore_ascii_case("reset") {
                    session.active_backend_id = self.profile_cfg.primary_backend.clone();
                    session.model_override = None;
                    session.effort_override = None;
                    session.last_activity_at = unix_now();
                    let _ = self.db.upsert_session(session.clone()).await;
                    self.reapply_backend_defaults_live(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        None,
                    )
                    .await;
                    let menu_data = self
                        .collect_model_menu_data(&scope_key, chat_id, &session)
                        .await;
                    let model_label = menu_data
                        .active_model
                        .as_deref()
                        .unwrap_or("(backend default)");
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!(
                                "Reset to profile defaults: backend `{}`, model `{model_label}`.",
                                session.active_backend_id
                            ),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }
                if arg.eq_ignore_ascii_case("default") {
                    session.model_override = None;
                    session.last_activity_at = unix_now();
                    let _ = self.db.upsert_session(session.clone()).await;
                    if let Some(default_model) = self
                        .config
                        .raw
                        .backends
                        .get(&session.active_backend_id)
                        .and_then(|b| b.acp_model.as_deref())
                    {
                        let _ = self
                            .apply_live_session_config(
                                &scope_key,
                                chat_id,
                                thread_id,
                                &session.active_backend_id,
                                "model",
                                default_model,
                            )
                            .await;
                    }
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "Model set to `(backend default)`.",
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }

                // If `arg` names a telegram-allowed configured backend (and is not an advertised ACP
                // model on the active backend), switch directly to that backend cleanly.
                let is_advertised_acp_model = if let Some(b) =
                    self.backends.get(&session.active_backend_id)
                {
                    b.cached_config_catalog(&self.profile_name)
                        .await
                        .models
                        .iter()
                        .any(|m| m.value == arg)
                } else {
                    false
                };
                let is_telegram_backend = self.backends.contains_key(arg)
                    && self
                        .config
                        .raw
                        .backends
                        .get(arg)
                        .map(|b| b.allowed_origins.iter().any(|o| o == "telegram"))
                        .unwrap_or(false);

                if !is_advertised_acp_model && is_telegram_backend {
                    session.active_backend_id = arg.to_string();
                    session.model_override = None;
                    session.last_activity_at = unix_now();
                    let _ = self.db.upsert_session(session.clone()).await;
                    self.reapply_backend_defaults_live(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        session.effort_override.as_deref(),
                    )
                    .await;
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!("Switched backend to `{arg}`."),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }

                let is_headless_backend = self
                    .config
                    .raw
                    .backends
                    .get(&session.active_backend_id)
                    .is_some_and(|b| b.kind != BackendKind::Acp);
                if is_headless_backend {
                    if let Err(err) = crate::models::resolve_model_choice(
                        &self.config,
                        &session.active_backend_id,
                        arg,
                    )
                    .await
                    {
                        let _ = tg
                            .send_message_in_thread(chat_id, &format!("⚠️ {err}"), true, None, thread_id)
                            .await;
                        return true;
                    }
                }
                session.model_override = Some(arg.to_string());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                let live_note = match self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "model",
                        arg,
                    )
                    .await
                {
                    Ok(true) => " (applied live)",
                    Ok(false) => "",
                    Err(err) => {
                        warn!(
                            profile = %self.profile_name,
                            model = arg,
                            error = %err,
                            "live ACP model switch failed after saving override"
                        );
                        " (saved; live apply failed)"
                    }
                };
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        &format!("Model set to `{arg}`{live_note}."),
                        true,
                        None,
                        thread_id,
                    )
                    .await;
                true
            }
            "/effort" => {
                let Ok(mut session) = self
                    .load_or_default_session_for_scope(&scope_key, chat_id)
                    .await
                else {
                    return true;
                };
                if arg.is_empty() {
                    let cur = session
                        .effort_override
                        .as_deref()
                        .unwrap_or("(backend default)");
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!("Current effort: `{cur}`\nOptions: `low`, `medium`, `high`, `xhigh` (`max`), or `default`."),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }
                let lower = arg.to_ascii_lowercase();
                if lower == "default" {
                    session.effort_override = None;
                    session.last_activity_at = unix_now();
                    let _ = self.db.upsert_session(session.clone()).await;
                    if let Some(default_effort) = self
                        .config
                        .raw
                        .backends
                        .get(&session.active_backend_id)
                        .and_then(|b| b.acp_thought_level.as_deref())
                    {
                        let _ = self
                            .apply_live_session_config(
                                &scope_key,
                                chat_id,
                                thread_id,
                                &session.active_backend_id,
                                "thought_level",
                                default_effort,
                            )
                            .await;
                    }
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "Thinking level set to `(backend default)`.",
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                }
                let Some(norm) = normalize_effort_level(&lower) else {
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            "Invalid effort. Choose: `low`, `medium`, `high`, `xhigh` (`max`), or `default`.",
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                    return true;
                };
                session.effort_override = Some(norm.clone());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                let _ = self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "thought_level",
                        &norm,
                    )
                    .await;
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        &format!("Thinking level set to `{norm}`."),
                        true,
                        None,
                        thread_id,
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
                session.turn_count = 0;
                let _ = self.db.upsert_session(session.clone()).await;
                // Changing workspace forces a fresh session (P1-12)
                let _ = self
                    .db
                    .delete_all_vendor_sessions_for_chat(self.profile_name.clone(), chat_id)
                    .await;
                self.live_sessions
                    .lock()
                    .await
                    .retain(|(sk, cid, _), _| !(sk == &self.profile_name && *cid == chat_id));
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

    pub(super) fn today_ymd_in_hub_tz(&self) -> String {
        let now_utc = chrono::Utc::now();
        if let Ok(tz) = self.config.raw.hub.timezone.trim().parse::<chrono_tz::Tz>() {
            now_utc.with_timezone(&tz).format("%Y-%m-%d").to_string()
        } else {
            now_utc.format("%Y-%m-%d").to_string()
        }
    }

    pub(super) async fn run_silent_memory_flush_turn(
        self: &Arc<Self>,
        target: ChatTarget,
        session_row: &SessionRow,
        workspace: &Path,
    ) -> Result<()> {
        let today = self.today_ymd_in_hub_tz();
        let prompt = build_memory_flush_prompt(&today);
        let scope_key = self.session_profile_key(target.thread_id);
        let _ = self
            .execute_turn_with_failover(
                TurnOptions {
                    chat_id: target.chat_id,
                    thread_id: target.thread_id,
                    session_scope: scope_key,
                    is_private_chat: false,
                    reply_to: None,
                    origin: "memory_flush".to_string(),
                    turn_key: TurnKey::Interactive(target),
                    process_key: None,
                    preferred_backend: None,
                    persist_session: true,
                    allow_failover: false,
                    allow_fresh_on_load_fail: false,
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
                },
                PromptInput {
                    text: prompt,
                    attachments: Vec::new(),
                },
                session_row,
                workspace,
            )
            .await?;
        Ok(())
    }

    /// Flush active warm session memories into workspace files (if an active session exists),
    /// then reset vendor sessions and `turn_count`. Returns `true` if a flush turn ran.
    pub async fn flush_and_reset_session(self: &Arc<Self>, chat_id: i64) -> Result<bool> {
        self.flush_and_reset_session_target(ChatTarget::new(chat_id, None))
            .await
    }

    async fn flush_and_reset_session_target(
        self: &Arc<Self>,
        target: ChatTarget,
    ) -> Result<bool> {
        let lock = self.chat_lock(target).await;
        let _guard = lock.lock().await;

        let scope_key = self.session_profile_key(target.thread_id);
        let session_row = self
            .load_or_default_session_for_scope(&scope_key, target.chat_id)
            .await?;
        let workspace = self.effective_workspace(&session_row)?;
        let has_vs = self
            .db
            .get_vendor_session(
                scope_key.clone(),
                target.chat_id,
                session_row.active_backend_id.clone(),
            )
            .await
            .ok()
            .flatten()
            .is_some();

        let mut flushed = false;
        if has_vs {
            match self
                .run_silent_memory_flush_turn(target, &session_row, &workspace)
                .await
            {
                Ok(()) => flushed = true,
                Err(err) => {
                    warn!(
                        profile = %self.profile_name,
                        chat_id = target.chat_id,
                        error = %err,
                        "manual memory flush turn failed; resetting session anyway"
                    );
                }
            }
        }

        let _ = self
            .db
            .delete_all_vendor_sessions_for_chat(scope_key.clone(), target.chat_id)
            .await;
        self.live_sessions
            .lock()
            .await
            .retain(|(sk, cid, _), _| !(sk == &scope_key && *cid == target.chat_id));
        let _ = self
            .db
            .reset_session_turn_count(scope_key, target.chat_id)
            .await;
        Ok(flushed)
    }

    fn spawn_flush_command(self: &Arc<Self>, target: ChatTarget) {
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            if let Some(ref tg) = runner.tg {
                let _ = tg
                    .send_message_in_thread(
                        target.chat_id,
                        "🧠 Flushing session memories before reset…",
                        false,
                        None,
                        target.thread_id,
                    )
                    .await;
            }
            match runner.flush_and_reset_session_target(target).await {
                Ok(true) => {
                    if let Some(ref tg) = runner.tg {
                        let _ = tg
                            .send_message_in_thread(
                                target.chat_id,
                                "✅ Memory flush complete. Started a fresh conversation.",
                                false,
                                None,
                                target.thread_id,
                            )
                            .await;
                    }
                }
                Ok(false) => {
                    if let Some(ref tg) = runner.tg {
                        let _ = tg
                            .send_message_in_thread(
                                target.chat_id,
                                "No active session to flush. Started a fresh conversation.",
                                false,
                                None,
                                target.thread_id,
                            )
                            .await;
                    }
                }
                Err(err) => {
                    if let Some(ref tg) = runner.tg {
                        let _ = tg
                            .send_message_in_thread(
                                target.chat_id,
                                &format!("⚠️ Memory flush error: `{err}`"),
                                true,
                                None,
                                target.thread_id,
                            )
                            .await;
                    }
                }
            }
        });
    }


    async fn store_model_menu_snapshot(
        &self,
        scope_key: &str,
        chat_id: i64,
        message_id: i64,
        data: &ModelMenuData,
    ) {
        let mut menus = self.model_menus.lock().await;
        if menus.len() >= 256 {
            menus.clear();
        }
        menus.insert(
            (scope_key.to_string(), chat_id, message_id),
            ModelMenuSnapshot::from_data(data),
        );
    }

    pub async fn collect_model_menu_data(
        &self,
        scope_key: &str,
        chat_id: i64,
        session: &SessionRow,
    ) -> ModelMenuData {
        self.collect_model_menu_data_filtered(scope_key, chat_id, session, None)
            .await
    }

    /// Same as [`Self::collect_model_menu_data`], filtering headless model lists by `model_filter`
    /// (e.g. `/backend openrouter_deepseek_flash search astra`).
    pub async fn collect_model_menu_data_filtered(
        &self,
        _scope_key: &str,
        chat_id: i64,
        session: &SessionRow,
        model_filter: Option<&str>,
    ) -> ModelMenuData {
        let mut ordered_eligible: Vec<String> = Vec::new();
        let mut seen_backends: HashSet<String> = HashSet::new();
        let mut push_backend = |bid: &str, require_telegram_origin: bool| {
            if seen_backends.contains(bid) || !self.backends.contains_key(bid) {
                return;
            }
            let Some(bcfg) = self.config.raw.backends.get(bid) else {
                return;
            };
            let allowed = !require_telegram_origin
                || bcfg.allowed_origins.iter().any(|o| o == "telegram");
            if allowed {
                seen_backends.insert(bid.to_string());
                ordered_eligible.push(bid.to_string());
            }
        };

        push_backend(&self.profile_cfg.primary_backend, true);
        for fb in &self.profile_cfg.fallback_backends {
            push_backend(fb, true);
        }
        for bid in self.config.raw.backends.keys() {
            push_backend(bid, true);
        }
        // Always ensure the active backend is represented.
        push_backend(&session.active_backend_id, false);

        // Collapse multiple ACP presets sharing the same underlying ACP CLI/driver into one
        // concise Provider choice (e.g. `agy_neon_low`, `agy_neon_high`, `agy_claude_sonnet`
        // -> single `agy` provider), while keeping distinct CLIs (`claude_pro`, `codex`) separate.
        struct ProviderGroup {
            key: String,
            exe_stem: String,
            members: Vec<String>,
        }
        let mut groups: Vec<ProviderGroup> = Vec::new();
        let mut group_idx_by_key: HashMap<String, usize> = HashMap::new();
        for bid in &ordered_eligible {
            let Some(bcfg) = self.config.raw.backends.get(bid) else {
                continue;
            };
            let (key, exe_stem) = if bcfg.kind == BackendKind::Acp {
                acp_driver_group_key(bcfg)
            } else {
                (format!("headless:{bid}"), String::new())
            };
            if let Some(&gidx) = group_idx_by_key.get(&key) {
                groups[gidx].members.push(bid.clone());
            } else {
                let gidx = groups.len();
                group_idx_by_key.insert(key.clone(), gidx);
                groups.push(ProviderGroup {
                    key,
                    exe_stem,
                    members: vec![bid.clone()],
                });
            }
        }

        let mut backends: Vec<ModelMenuChoice> = Vec::with_capacity(groups.len());
        let mut active_provider_label: Option<String> = None;
        let mut active_group_members: Vec<String> = Vec::new();
        for group in &groups {
            let contains_active = group.members.iter().any(|m| m == &session.active_backend_id);
            let rep_id = if contains_active {
                session.active_backend_id.clone()
            } else {
                group.members[0].clone()
            };
            let Some(rep_cfg) = self.config.raw.backends.get(&rep_id) else {
                continue;
            };
            let label = derive_provider_label(rep_cfg, &group.members, &rep_id, &group.exe_stem);
            if contains_active {
                active_provider_label = Some(label.clone());
                active_group_members = group.members.clone();
            }
            let _ = &group.key;
            backends.push(ModelMenuChoice {
                value: rep_id,
                label,
            });
        }

        let active_bcfg = self.config.raw.backends.get(&session.active_backend_id);
        let active_backend_is_acp = active_bcfg
            .map(|b| b.kind == BackendKind::Acp)
            .unwrap_or(false);
        let active_model = session.model_override.clone().or_else(|| {
            active_bcfg.and_then(|b| {
                crate::models::profile_default_model(
                    &self.profile_cfg,
                    &session.active_backend_id,
                    b,
                )
            })
        });
        let active_effort = session
            .effort_override
            .clone()
            .or_else(|| active_bcfg.and_then(|b| b.acp_thought_level.clone()));

        let mut acp_models: Vec<ModelMenuChoice> = Vec::new();
        let mut thought_levels: Vec<ModelMenuChoice> = Vec::new();

        if active_backend_is_acp {
            let mut catalog = if let Some(backend) = self.backends.get(&session.active_backend_id) {
                backend.cached_config_catalog(&self.profile_name).await
            } else {
                Default::default()
            };
            // If the active preset hasn't opened a session yet, reuse a cached dynamic catalog
            // from any sibling preset sharing the same underlying ACP CLI/driver.
            if catalog.models.is_empty() || catalog.thought_levels.is_empty() {
                for sibling_id in &active_group_members {
                    if sibling_id == &session.active_backend_id {
                        continue;
                    }
                    if let Some(sibling_backend) = self.backends.get(sibling_id) {
                        let sib_cat = sibling_backend
                            .cached_config_catalog(&self.profile_name)
                            .await;
                        if catalog.models.is_empty() && !sib_cat.models.is_empty() {
                            catalog.models = sib_cat.models;
                        }
                        if catalog.thought_levels.is_empty() && !sib_cat.thought_levels.is_empty() {
                            catalog.thought_levels = sib_cat.thought_levels;
                        }
                        if !catalog.models.is_empty() && !catalog.thought_levels.is_empty() {
                            break;
                        }
                    }
                }
            }

            let mut seen_models: HashSet<String> = HashSet::new();
            let mut push_model = |val: &str, label: &str| {
                let trimmed = val.trim();
                if trimmed.is_empty()
                    || acp_models.len() >= MODEL_PICKER_MAX_MODELS
                    || !seen_models.insert(trimmed.to_string())
                {
                    return;
                }
                let clean_label = if label.trim().is_empty() {
                    trimmed
                } else {
                    label.trim()
                };
                acp_models.push(ModelMenuChoice {
                    value: trimmed.to_string(),
                    label: clean_label.to_string(),
                });
            };

            if !catalog.models.is_empty() {
                for m in &catalog.models {
                    push_model(&m.value, &m.label);
                }
            } else {
                // Collect configured ACP models across presets sharing this ACP provider without
                // duplicates, prioritizing active backend -> sibling presets in provider order.
                if let Some(m) = active_bcfg.and_then(|b| b.acp_model.as_deref()) {
                    push_model(m, m);
                }
                for bid in &active_group_members {
                    if let Some(bcfg) = self.config.raw.backends.get(bid) {
                        if bcfg.kind == BackendKind::Acp {
                            if let Some(m) = bcfg.acp_model.as_deref() {
                                push_model(m, m);
                            }
                        }
                    }
                }
            }

            if let Some(ref cur_model) = active_model {
                let trimmed = cur_model.trim();
                if !trimmed.is_empty() && !seen_models.contains(trimmed) {
                    if acp_models.len() >= MODEL_PICKER_MAX_MODELS {
                        acp_models.pop();
                    }
                    acp_models.push(ModelMenuChoice {
                        value: trimmed.to_string(),
                        label: trimmed.to_string(),
                    });
                }
            }

            if !catalog.thought_levels.is_empty() {
                let mut seen_levels: HashSet<String> = HashSet::new();
                for lvl in &catalog.thought_levels {
                    let norm = lvl.value.trim().to_ascii_lowercase();
                    if !norm.is_empty() && seen_levels.insert(norm) {
                        thought_levels.push(ModelMenuChoice {
                            value: lvl.value.trim().to_string(),
                            label: lvl.label.trim().to_string(),
                        });
                    }
                }
            } else if catalog.models.is_empty() || active_effort.is_some() {
                thought_levels = default_acp_thought_levels();
            }
        } else if let Some(b) = active_bcfg {
            // Headless drivers (Claude Code, OpenRouter, codex): static/cached catalogues.
            for m in crate::models::list_models(
                &self.config,
                b,
                model_filter,
                MODEL_PICKER_MAX_MODELS,
            ) {
                acp_models.push(ModelMenuChoice {
                    value: m.id,
                    label: m.label,
                });
            }
        }

        ModelMenuData {
            chat_id,
            active_backend_id: session.active_backend_id.clone(),
            active_provider_label,
            active_backend_is_acp,
            active_model,
            active_effort,
            backends,
            acp_models,
            thought_levels,
        }
    }

    async fn apply_live_session_config(
        &self,
        scope_key: &str,
        chat_id: i64,
        thread_id: Option<i64>,
        backend_id: &str,
        config_id: &str,
        value: &str,
    ) -> Result<bool> {
        let key = (scope_key.to_string(), chat_id, backend_id.to_string());
        let maybe_handle = {
            let guard = self.live_sessions.lock().await;
            guard.get(&key).cloned()
        };
        let handle = match maybe_handle {
            Some(h) => Some(h),
            None => {
                let target = ChatTarget::new(chat_id, thread_id);
                let turns = self.active_turns.lock().await;
                turns
                    .get(&TurnKey::Interactive(target))
                    .filter(|m| m.backend_id == backend_id)
                    .map(|m| m.session.clone())
            }
        };
        let Some(handle) = handle else {
            return Ok(false);
        };
        let Some(backend) = self.backends.get(backend_id) else {
            return Ok(false);
        };
        match tokio::time::timeout(
            Duration::from_secs(5),
            backend.set_config_option(&handle, config_id, value),
        )
        .await
        {
            Ok(Ok(())) => Ok(true),
            Ok(Err(err)) => {
                let lower = err.to_string().to_ascii_lowercase();
                if lower.contains("no live acp process")
                    || lower.contains("process dead")
                    || lower.contains("closed")
                {
                    self.live_sessions.lock().await.remove(&key);
                    Ok(false)
                } else {
                    Err(err)
                }
            }
            Err(_) => anyhow::bail!("timed out applying '{config_id}' on live session"),
        }
    }

    async fn reapply_backend_defaults_live(
        &self,
        scope_key: &str,
        chat_id: i64,
        thread_id: Option<i64>,
        backend_id: &str,
        effort_override: Option<&str>,
    ) {
        let Some(bcfg) = self.config.raw.backends.get(backend_id) else {
            return;
        };
        if bcfg.kind != BackendKind::Acp {
            return;
        }
        if let Some(default_model) = bcfg.acp_model.as_deref() {
            let _ = self
                .apply_live_session_config(
                    scope_key,
                    chat_id,
                    thread_id,
                    backend_id,
                    "model",
                    default_model,
                )
                .await;
        }
        if let Some(eff) = effort_override.or(bcfg.acp_thought_level.as_deref()) {
            let _ = self
                .apply_live_session_config(
                    scope_key,
                    chat_id,
                    thread_id,
                    backend_id,
                    "thought_level",
                    eff,
                )
                .await;
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_model_callback_query(
        &self,
        tg: &TelegramClient,
        cb_id: &str,
        chat_id: i64,
        thread_id: Option<i64>,
        message_id: i64,
        target_chat_id: i64,
        action: ModelCallbackAction,
    ) {
        if target_chat_id != chat_id {
            tg.answer_callback_query(cb_id, Some("Chat mismatch")).await;
            return;
        }
        let scope_key = self.session_profile_key(thread_id);
        let Ok(mut session) = self
            .load_or_default_session_for_scope(&scope_key, chat_id)
            .await
        else {
            tg.answer_callback_query(cb_id, Some("Session error")).await;
            return;
        };

        let snapshot_key = (scope_key.clone(), chat_id, message_id);
        let snapshot = self.model_menus.lock().await.get(&snapshot_key).cloned();

        let toast: String = match action {
            ModelCallbackAction::Close => {
                self.model_menus.lock().await.remove(&snapshot_key);
                let data = self
                    .collect_model_menu_data(&scope_key, chat_id, &session)
                    .await;
                let closed_html = render_model_menu_closed_html(&data);
                tg.answer_callback_query(cb_id, Some("Closed")).await;
                let _ = tg
                    .edit_raw_html(chat_id, message_id, &closed_html, true)
                    .await;
                return;
            }
            ModelCallbackAction::Backend(bid) => {
                let allowed = self.backends.contains_key(&bid)
                    && self
                        .config
                        .raw
                        .backends
                        .get(&bid)
                        .map(|b| {
                            b.allowed_origins.iter().any(|o| o == "telegram")
                                || bid == session.active_backend_id
                        })
                        .unwrap_or(false);
                if !allowed {
                    tg.answer_callback_query(cb_id, Some("Backend unavailable"))
                        .await;
                    return;
                }
                if session.active_backend_id != bid {
                    session.active_backend_id = bid.clone();
                    session.model_override = None;
                }
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                self.reapply_backend_defaults_live(
                    &scope_key,
                    chat_id,
                    thread_id,
                    &session.active_backend_id,
                    session.effort_override.as_deref(),
                )
                .await;
                format!("Switched to {bid}")
            }
            ModelCallbackAction::BackendIndex(idx) => {
                let resolved = snapshot
                    .as_ref()
                    .and_then(|s| s.backends.get(idx).cloned());
                let bid = match resolved {
                    Some(b) => Some(b),
                    None => self
                        .collect_model_menu_data(&scope_key, chat_id, &session)
                        .await
                        .backends
                        .get(idx)
                        .map(|b| b.value.clone()),
                };
                let Some(bid) = bid else {
                    tg.answer_callback_query(cb_id, Some("Option expired — run /model again"))
                        .await;
                    return;
                };
                let allowed = self.backends.contains_key(&bid)
                    && self
                        .config
                        .raw
                        .backends
                        .get(&bid)
                        .map(|b| {
                            b.allowed_origins.iter().any(|o| o == "telegram")
                                || bid == session.active_backend_id
                        })
                        .unwrap_or(false);
                if !allowed {
                    tg.answer_callback_query(cb_id, Some("Backend unavailable"))
                        .await;
                    return;
                }
                if session.active_backend_id != bid {
                    session.active_backend_id = bid.clone();
                    session.model_override = None;
                }
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                self.reapply_backend_defaults_live(
                    &scope_key,
                    chat_id,
                    thread_id,
                    &session.active_backend_id,
                    session.effort_override.as_deref(),
                )
                .await;
                format!("Switched to {bid}")
            }
            ModelCallbackAction::AcpModel(mid) => {
                if self
                    .config
                    .raw
                    .backends
                    .get(&session.active_backend_id)
                    .is_some_and(|b| {
                        crate::models::ModelFamily::of(b) == crate::models::ModelFamily::OpenRouter
                    })
                {
                    let _ = crate::models::resolve_model_choice(
                        &self.config,
                        &session.active_backend_id,
                        &mid,
                    )
                    .await;
                }
                session.model_override = Some(mid.clone());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                match self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "model",
                        &mid,
                    )
                    .await
                {
                    Ok(_) => format!("Switched to {mid}"),
                    Err(err) => {
                        warn!(
                            profile = %self.profile_name,
                            model = %mid,
                            error = %err,
                            "live ACP model switch failed from /model menu"
                        );
                        format!("Saved {mid} (live apply failed)")
                    }
                }
            }
            ModelCallbackAction::AcpModelIndex(idx) => {
                let resolved = snapshot
                    .as_ref()
                    .and_then(|s| s.acp_models.get(idx).cloned());
                let mid = match resolved {
                    Some(m) => Some(m),
                    None => self
                        .collect_model_menu_data(&scope_key, chat_id, &session)
                        .await
                        .acp_models
                        .get(idx)
                        .map(|m| m.value.clone()),
                };
                let Some(mid) = mid else {
                    tg.answer_callback_query(cb_id, Some("Option expired — run /model again"))
                        .await;
                    return;
                };
                if self
                    .config
                    .raw
                    .backends
                    .get(&session.active_backend_id)
                    .is_some_and(|b| {
                        crate::models::ModelFamily::of(b) == crate::models::ModelFamily::OpenRouter
                    })
                {
                    let _ = crate::models::resolve_model_choice(
                        &self.config,
                        &session.active_backend_id,
                        &mid,
                    )
                    .await;
                }
                session.model_override = Some(mid.clone());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                match self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "model",
                        &mid,
                    )
                    .await
                {
                    Ok(_) => format!("Switched to {mid}"),
                    Err(err) => {
                        warn!(
                            profile = %self.profile_name,
                            model = %mid,
                            error = %err,
                            "live ACP model switch failed from /model menu"
                        );
                        format!("Saved {mid} (live apply failed)")
                    }
                }
            }
            ModelCallbackAction::Effort(raw_level) => {
                let resolved_level = if let Some(norm) = normalize_effort_level(&raw_level) {
                    Some(norm)
                } else if let Some(b) = self.backends.get(&session.active_backend_id) {
                    b.cached_config_catalog(&self.profile_name)
                        .await
                        .thought_levels
                        .into_iter()
                        .find(|l| l.value.eq_ignore_ascii_case(&raw_level))
                        .map(|l| l.value)
                } else {
                    None
                };
                let Some(level) = resolved_level else {
                    tg.answer_callback_query(cb_id, Some("Invalid effort level"))
                        .await;
                    return;
                };
                session.effort_override = Some(level.clone());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                match self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "thought_level",
                        &level,
                    )
                    .await
                {
                    Ok(_) => format!("Switched to {} thinking", format_effort_label(&level)),
                    Err(err) => {
                        warn!(
                            profile = %self.profile_name,
                            effort = %level,
                            error = %err,
                            "live ACP thought_level switch failed from /model menu"
                        );
                        format!("Saved {} (live apply failed)", format_effort_label(&level))
                    }
                }
            }
            ModelCallbackAction::EffortIndex(idx) => {
                let resolved = snapshot
                    .as_ref()
                    .and_then(|s| s.thought_levels.get(idx).cloned());
                let raw_level = match resolved {
                    Some(l) => Some(l),
                    None => self
                        .collect_model_menu_data(&scope_key, chat_id, &session)
                        .await
                        .thought_levels
                        .get(idx)
                        .map(|l| l.value.clone()),
                };
                let Some(raw_level) = raw_level else {
                    tg.answer_callback_query(cb_id, Some("Option expired — run /model again"))
                        .await;
                    return;
                };
                let level = normalize_effort_level(&raw_level).unwrap_or(raw_level);
                session.effort_override = Some(level.clone());
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                match self
                    .apply_live_session_config(
                        &scope_key,
                        chat_id,
                        thread_id,
                        &session.active_backend_id,
                        "thought_level",
                        &level,
                    )
                    .await
                {
                    Ok(_) => format!("Switched to {} thinking", format_effort_label(&level)),
                    Err(err) => {
                        warn!(
                            profile = %self.profile_name,
                            effort = %level,
                            error = %err,
                            "live ACP thought_level switch failed from /model menu"
                        );
                        format!("Saved {} (live apply failed)", format_effort_label(&level))
                    }
                }
            }
            ModelCallbackAction::Reset => {
                session.active_backend_id = self.profile_cfg.primary_backend.clone();
                session.model_override = None;
                session.effort_override = None;
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session.clone()).await;
                self.reapply_backend_defaults_live(
                    &scope_key,
                    chat_id,
                    thread_id,
                    &session.active_backend_id,
                    None,
                )
                .await;
                "Reset to profile defaults".to_string()
            }
        };

        tg.answer_callback_query(cb_id, Some(&toast)).await;

        let updated_data = self
            .collect_model_menu_data(&scope_key, chat_id, &session)
            .await;
        self.store_model_menu_snapshot(&scope_key, chat_id, message_id, &updated_data)
            .await;
        let (html, rows) = render_model_menu_telegram(&updated_data);
        let _ = tg
            .edit_raw_html_with_keyboard_rows(chat_id, message_id, &html, &rows)
            .await;
    }

    async fn handle_job_callback_query(
        &self,
        tg: &TelegramClient,
        cb_id: &str,
        chat_id: i64,
        message_id: i64,
        action: JobCallbackAction,
    ) {
        let known_secrets = collect_known_secrets(&self.config);
        match action {
            JobCallbackAction::Refresh | JobCallbackAction::Back => {
                let toast = if matches!(action, JobCallbackAction::Back) {
                    "Back to /jobs"
                } else {
                    "Refreshed"
                };
                tg.answer_callback_query(cb_id, Some(toast)).await;
                if let Ok(jobs) = self
                    .jobs
                    .list_jobs(Some(self.profile_name.clone()), Some(chat_id), 20)
                    .await
                {
                    let progress = self.jobs.snapshot_live_progress().await;
                    let (html, rows) =
                        render_jobs_card_telegram(&jobs, &progress, unix_now(), &known_secrets);
                    let _ = tg
                        .edit_raw_html_with_keyboard_rows(chat_id, message_id, &html, &rows)
                        .await;
                }
            }
            JobCallbackAction::Peek(job_id) => {
                let maybe_job = self.jobs.get_job(&job_id).await.ok().flatten();
                let Some(job) = maybe_job
                    .filter(|j| j.profile_name == self.profile_name && j.chat_id == chat_id)
                else {
                    tg.answer_callback_query(cb_id, Some("Job not found")).await;
                    return;
                };
                let progress = self.jobs.get_job_live_progress(&job_id).await;
                tg.answer_callback_query(cb_id, Some("Updated peek")).await;
                let (html, rows) = render_job_peek_telegram(
                    &job,
                    progress.as_ref(),
                    unix_now(),
                    &known_secrets,
                );
                let _ = tg
                    .edit_raw_html_with_keyboard_rows(chat_id, message_id, &html, &rows)
                    .await;
            }
            JobCallbackAction::Cancel(job_id) => {
                let maybe_job = self.jobs.get_job(&job_id).await.ok().flatten();
                let Some(_job) = maybe_job
                    .filter(|j| j.profile_name == self.profile_name && j.chat_id == chat_id)
                else {
                    tg.answer_callback_query(cb_id, Some("Job not found")).await;
                    return;
                };
                match self.jobs.cancel_job(&job_id).await {
                    Ok(true) => {
                        let toast = format!("Cancelling {}", short_job_id(&job_id));
                        tg.answer_callback_query(cb_id, Some(&toast)).await;
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                    Ok(false) => {
                        tg.answer_callback_query(cb_id, Some("Job already finished"))
                            .await;
                    }
                    Err(_) => {
                        tg.answer_callback_query(cb_id, Some("Cancel failed")).await;
                    }
                }
                if let Ok(jobs) = self
                    .jobs
                    .list_jobs(Some(self.profile_name.clone()), Some(chat_id), 20)
                    .await
                {
                    let progress = self.jobs.snapshot_live_progress().await;
                    let (html, rows) =
                        render_jobs_card_telegram(&jobs, &progress, unix_now(), &known_secrets);
                    let _ = tg
                        .edit_raw_html_with_keyboard_rows(chat_id, message_id, &html, &rows)
                        .await;
                }
            }
        }
    }

    /// Handle Telegram inline button callback queries immediately (P1-2: answerCallbackQuery first, then atomic CAS).
    pub async fn handle_callback_query(self: &Arc<Self>, update_id: i64, cb: TgCallbackQuery) {
        let Some(ref tg) = self.tg else {
            return;
        };
        if !is_authorized_callback_with_groups(
            &cb,
            &self.config.allowed_users,
            self.allowed_group_chats(),
        ) {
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
        let thread_id = normalize_thread_id(msg.message_thread_id);
        let target = ChatTarget::new(chat_id, thread_id);

        if let Some((target_chat_id, action)) = decode_model_callback_data(data) {
            self.handle_model_callback_query(
                tg,
                &cb.id,
                chat_id,
                thread_id,
                msg.message_id,
                target_chat_id,
                action,
            )
            .await;
            return;
        }

        if let Some(action) = decode_job_callback_data(data) {
            self.handle_job_callback_query(tg, &cb.id, chat_id, msg.message_id, action)
                .await;
            return;
        }

        if let Some((token, action)) = decode_action_approval_cb(data) {
            if !is_authorized_callback(&cb, &self.config.allowed_users) || chat_id <= 0 {
                warn!(
                    from_id = cb.from.id,
                    chat_id,
                    "rejecting non-owner or non-private action approval callback"
                );
                tg.answer_callback_query(&cb.id, Some("Owner-only private action"))
                    .await;
                return;
            }
            let now = unix_now();
            if action == "cancel" {
                tg.answer_callback_query(&cb.id, Some("Cancelling…")).await;
                match self
                    .db
                    .cancel_action_approval_by_token(
                        token.to_string(),
                        chat_id,
                        cb.from.id,
                        now,
                    )
                    .await
                {
                    Ok(Some(row)) => {
                        let html = render_action_approval_cancelled_html(
                            &row.title,
                            "Cancelled by owner.",
                        );
                        let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                    }
                    Ok(None) => {
                        let _ = tg
                            .edit_message(
                                chat_id,
                                msg.message_id,
                                "⏱ Action approval already handled or expired.",
                                false,
                                true,
                            )
                            .await;
                    }
                    Err(err) => {
                        warn!(token, error = %err, "failed cancelling action approval");
                        let _ = tg
                            .edit_message(
                                chat_id,
                                msg.message_id,
                                &format!("⚠️ Failed cancelling action approval: {err}"),
                                false,
                                true,
                            )
                            .await;
                    }
                }
                return;
            }

            tg.answer_callback_query(&cb.id, Some("Running…")).await;
            let claimed = match self
                .db
                .try_claim_action_approval(
                    token.to_string(),
                    chat_id,
                    cb.from.id,
                    action.to_string(),
                    now,
                )
                .await
            {
                Ok(Some(mut row)) => {
                    if row.message_id.is_none() {
                        row.message_id = Some(msg.message_id);
                    }
                    row
                }
                Ok(None) => {
                    let _ = tg
                        .edit_message(
                            chat_id,
                            msg.message_id,
                            "⏱ Action approval already handled, invalid, or expired.",
                            false,
                            true,
                        )
                        .await;
                    return;
                }
                Err(err) => {
                    warn!(token, error = %err, "failed claiming action approval CAS");
                    let _ = tg
                        .edit_message(
                            chat_id,
                            msg.message_id,
                            &format!("⚠️ Failed claiming action approval: {err}"),
                            false,
                            true,
                        )
                        .await;
                    return;
                }
            };

            let running_html = render_action_approval_running_html(&claimed.title, action);
            let _ = tg
                .edit_raw_html(chat_id, msg.message_id, &running_html, true)
                .await;

            let cfg_clone = Arc::clone(&self.config);
            let db_clone = self.db.clone();
            let tg_clone = Arc::clone(tg);
            tokio::spawn(async move {
                if let Err(err) =
                    execute_claimed_approval(&cfg_clone, &db_clone, Some(tg_clone.as_ref()), claimed)
                        .await
                {
                    warn!(error = %err, "background action approval execution returned error");
                }
            });
            return;
        }

        if let Some((token, sha_prefix, action)) = decode_heal_callback_data(data) {
            if !self.config.allowed_users.contains(&cb.from.id) {
                warn!(
                    from_id = cb.from.id,
                    "rejecting non-owner self-heal approval callback"
                );
                tg.answer_callback_query(&cb.id, Some("Owner-only action")).await;
                return;
            }
            let toast = if action == "merge" {
                "Verifying SHA & squash-merging…"
            } else {
                "Rejecting self-heal fix…"
            };
            tg.answer_callback_query(&cb.id, Some(toast)).await;

            let board_opt = BoardStore::open(&self.resolve_board_db_path()).ok();
            let repo_path = resolve_self_heal_repo_path(&self.config);
            let now = unix_now();
            match resolve_and_execute_heal_callback(
                &self.db,
                board_opt.as_ref(),
                &repo_path,
                token,
                sha_prefix,
                action,
                chat_id,
                now,
            )
            .await
            {
                Ok(HealCallbackOutcome::Merged {
                    card_id,
                    head_sha,
                    merge_commit_sha,
                }) => {
                    let html = format!(
                        "✅ <b>Self-Heal Fix Squash-Merged to</b> <code>main</code>\n\
                         <b>Card:</b> <code>{}</code>\n\
                         <b>Approved Branch Head:</b> <code>{}</code>\n\
                         <b>Merge Commit:</b> <code>{}</code>\n\
                         <i>Merged only — not tagged, pushed, updated, or restarted. Revert anytime with</i> <code>tau heal revert {}</code>.",
                        escape_html(&card_id),
                        escape_html(&head_sha[..head_sha.len().min(12)]),
                        escape_html(&merge_commit_sha[..merge_commit_sha.len().min(12)]),
                        escape_html(&card_id),
                    );
                    let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                }
                Ok(HealCallbackOutcome::Rejected { card_id, head_sha }) => {
                    let html = format!(
                        "🚫 <b>Self-Heal Fix Rejected</b>\n\
                         <b>Card:</b> <code>{}</code> · <b>SHA:</b> <code>{}</code>",
                        escape_html(&card_id),
                        escape_html(&head_sha[..head_sha.len().min(12)]),
                    );
                    let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                }
                Ok(HealCallbackOutcome::InvalidOrExpired(reason)) => {
                    let html = format!(
                        "⏱ <b>Self-Heal Approval Rejected:</b> {}",
                        escape_html(&reason)
                    );
                    let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                }
                Err(err) => {
                    warn!(token, error = %err, "failed executing self-heal approval callback");
                    let html = format!(
                        "⚠️ <b>Self-Heal Merge Failed:</b> <code>{}</code>",
                        escape_html(&err.to_string())
                    );
                    let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                }
            }
            return;
        }

        if let Some((token, action)) = decode_rule_callback_data(data) {
            let new_status = if action == "apply" {
                "applied"
            } else {
                "dismissed"
            };
            let toast = if action == "apply" {
                "Applying rule…"
            } else {
                "Dismissed"
            };
            tg.answer_callback_query(&cb.id, Some(toast)).await;

            let won = self
                .db
                .resolve_rule_proposal_cas(token.to_string(), chat_id, new_status.to_string())
                .await
                .ok()
                .flatten();

            let Some(row) = won else {
                let _ = tg
                    .edit_message(
                        chat_id,
                        msg.message_id,
                        "⏱ Rule proposal already handled or expired.",
                        false,
                        true,
                    )
                    .await;
                return;
            };

            if action == "apply" {
                let scope_key = self.session_profile_key(thread_id);
                let workspace = match self
                    .load_or_default_session_for_scope(&scope_key, chat_id)
                    .await
                    .and_then(|s| self.effective_workspace(&s))
                {
                    Ok(ws) => ws,
                    Err(_) => expand_tilde_str(&self.profile_cfg.workspace)
                        .unwrap_or_else(|_| PathBuf::from(&self.profile_cfg.workspace)),
                };
                match apply_rule_proposal_to_workspace(
                    &workspace,
                    &row.target_file,
                    &row.proposal_path,
                    &row.diff_preview,
                ) {
                    Ok(_) => {
                        let html = format!(
                            "✅ <b>Applied rule update to</b> <code>{}</code>\n<i>{}</i>",
                            escape_html(&row.target_file),
                            escape_html(&row.rationale)
                        );
                        let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                    }
                    Err(err) => {
                        warn!(token, error = %err, "failed applying approved rule proposal");
                        let html = format!(
                            "⚠️ <b>Failed to apply rule to</b> <code>{}</code>: <code>{}</code>",
                            escape_html(&row.target_file),
                            escape_html(&err.to_string())
                        );
                        let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
                    }
                }
            } else {
                let html = format!(
                    "🚫 <b>Dismissed rule proposal for</b> <code>{}</code>",
                    escape_html(&row.target_file)
                );
                let _ = tg.edit_raw_html(chat_id, msg.message_id, &html, true).await;
            }
            return;
        }

        if let Some((target_chat_id, action)) = decode_busy_callback_data(data) {
            if target_chat_id != chat_id {
                tg.answer_callback_query(&cb.id, Some("Chat mismatch")).await;
                return;
            }
            match action {
                "steer" => {
                    tg.answer_callback_query(&cb.id, Some("Steering active turn")).await;
                    let _ = tg
                        .edit_message(
                            chat_id,
                            msg.message_id,
                            "🔀 Soft-steering at tool boundary — running your queued message next on this warm session.",
                            false,
                            true,
                        )
                        .await;
                    let _ = self.steer_active_interactive_turn(target).await;
                }
                "bg" => {
                    tg.answer_callback_query(&cb.id, Some("Moving to background")).await;
                    let popped = {
                        let mut map = self.chat_queues.lock().await;
                        map.get_mut(&target).and_then(|s| s.pending.take())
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
                            thread_id: target.thread_id,
                            workspace: None,
                            backend_override: None,
                            notify: true,
                            origin: "telegram".to_string(),
                            verify_cmd: None,
                            done_when: None,
                            max_nudges: None,
                            retry_of: None,
                            ..Default::default()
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
                    let _ = self.cancel_active_turn(target).await;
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

}

/// Parse an optional leading `--backend <name>` (or `--backend=<name>`) flag from Telegram
/// `/browser` arguments, returning `(backend_override, task)`.
fn parse_browser_command_args(arg: &str) -> std::result::Result<(Option<&str>, &str), &'static str> {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return Err(
            "Usage: `/browser [--backend <name>] <task>` — runs a task in a detached background worker with the browser/checkout preamble.",
        );
    }
    let after_flag = if let Some(rest) = trimmed.strip_prefix("--backend=") {
        Some(rest)
    } else if trimmed == "--backend" {
        return Err(
            "Usage: `/browser [--backend <name>] <task>` — `--backend` requires a backend name.",
        );
    } else {
        trimmed
            .strip_prefix("--backend")
            .filter(|rest| rest.starts_with(char::is_whitespace))
            .map(str::trim_start)
    };
    if let Some(rest) = after_flag {
        let (backend, task) = match rest.split_once(char::is_whitespace) {
            Some((b, t)) => (b.trim(), t.trim()),
            None => (rest.trim(), ""),
        };
        if backend.is_empty() {
            return Err(
                "Usage: `/browser [--backend <name>] <task>` — `--backend` requires a backend name.",
            );
        }
        if task.is_empty() {
            return Err(
                "Usage: `/browser [--backend <name>] <task>` — please provide a task after `--backend <name>`.",
            );
        }
        return Ok((Some(backend), task));
    }
    Ok((None, trimmed))
}

fn parse_update_rollback_command(arg: &str) -> Option<std::result::Result<(), &'static str>> {
    let mut tokens = arg.split_whitespace();
    let first = tokens.next()?;
    if !first
        .trim_start_matches("--")
        .eq_ignore_ascii_case("rollback")
    {
        return None;
    }
    if tokens.next().is_some() {
        return Some(Err("⚠️ Usage: `/update rollback` (takes no extra arguments)."));
    }
    Some(Ok(()))
}

/// Create a 0-LLM Kanban `bug` or `ux` card directly from Telegram `/bug` or `/feedback`.
pub fn create_quick_feedback_card(
    store: &BoardStore,
    profile_name: &str,
    actor: &str,
    raw_text: &str,
    is_bug: bool,
) -> Result<crate::board::BoardCard> {
    let trimmed = raw_text.trim();
    anyhow::ensure!(!trimmed.is_empty(), "card text must not be empty");
    let first_line = trimmed
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or(trimmed)
        .trim();
    let title: String = if first_line.chars().count() > 120 {
        let mut s: String = first_line.chars().take(119).collect();
        s.push('…');
        s
    } else {
        first_line.to_string()
    };
    let (label, origin) = if is_bug {
        ("bug", "owner:bug")
    } else {
        ("ux", "owner:ux")
    };
    let notes = format!("Filed via Telegram (`/{}`) on profile `{profile_name}`:\n\n{trimmed}", if is_bug { "bug" } else { "feedback" });
    store.create(crate::board::CreateTaskInput {
        id: None,
        title,
        notes,
        status: Some("ready".to_string()),
        assignee: String::new(),
        priority: Some("normal".to_string()),
        origin: Some(origin.to_string()),
        idempotency_key: None,
        scheduled_at: None,
        deadline_at: None,
        max_retries: None,
        created_by_card_id: None,
        labels: vec![label.to_string()],
        parent_ids: Vec::new(),
        actor: Some(actor.to_string()),
        verify_cmd: None,
    })
}

fn is_owner_authorized(from_user_id: Option<i64>, allowed_users: &HashSet<i64>) -> bool {
    from_user_id.is_some_and(|uid| allowed_users.contains(&uid))
}

#[cfg(test)]
mod quick_feedback_tests {
    use super::*;

    #[test]
    fn quick_bug_and_feedback_cards_create_clean_kanban_entries() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = BoardStore::open(&tmp.path().join("board.sqlite")).unwrap();

        let bug = create_quick_feedback_card(
            &store,
            "main",
            "telegram:user:123456",
            "Browser job failed in 0s when local backend was on cooldown\nSecond line detail.",
            true,
        )
        .unwrap();
        assert_eq!(bug.title, "Browser job failed in 0s when local backend was on cooldown");
        assert!(bug.labels.contains(&"bug".to_string()));
        assert_eq!(bug.origin.as_deref(), Some("owner:bug"));
        assert!(bug.notes.contains("Second line detail."));

        let ux = create_quick_feedback_card(
            &store,
            "main",
            "telegram:user:123456",
            "Keep cross-model handoff capsule compact on /model switches",
            false,
        )
        .unwrap();
        assert!(ux.labels.contains(&"ux".to_string()));
        assert_eq!(ux.origin.as_deref(), Some("owner:ux"));
        assert!(ux.notes.contains("/feedback"));
    }
}

#[cfg(test)]
mod tests {
    use super::{is_owner_authorized, parse_browser_command_args, parse_update_rollback_command};
    use std::collections::HashSet;

    #[test]
    fn parse_update_rollback_command_accepts_only_rollback_keyword() {
        assert_eq!(parse_update_rollback_command("rollback"), Some(Ok(())));
        assert_eq!(parse_update_rollback_command("  ROLLBACK  "), Some(Ok(())));
        assert_eq!(parse_update_rollback_command("--rollback"), Some(Ok(())));
        // Extra arguments must be rejected (no arbitrary paths/options).
        assert!(matches!(
            parse_update_rollback_command("rollback /tmp/evil"),
            Some(Err(_))
        ));
        assert!(matches!(
            parse_update_rollback_command("--rollback force"),
            Some(Err(_))
        ));
        // Non-rollback /update arguments pass through to the normal /update handler.
        assert_eq!(parse_update_rollback_command(""), None);
        assert_eq!(parse_update_rollback_command("check"), None);
        assert_eq!(parse_update_rollback_command("force"), None);
        assert_eq!(parse_update_rollback_command("--no-wait-jobs"), None);
    }

    #[test]
    fn update_rollback_owner_gate_requires_allowlisted_user_id() {
        let mut allowed = HashSet::new();
        allowed.insert(1001);
        assert!(is_owner_authorized(Some(1001), &allowed));
        assert!(!is_owner_authorized(Some(9999), &allowed));
        assert!(!is_owner_authorized(None, &allowed));
        assert!(!is_owner_authorized(Some(1001), &HashSet::new()));
    }

    #[test]
    fn parse_browser_command_args_handles_optional_backend_flag() {
        assert_eq!(
            parse_browser_command_args("check portal"),
            Ok((None, "check portal"))
        );
        assert_eq!(
            parse_browser_command_args("--backend claude_pro check portal status"),
            Ok((Some("claude_pro"), "check portal status"))
        );
        assert_eq!(
            parse_browser_command_args("--backend=codex   inspect checkout"),
            Ok((Some("codex"), "inspect checkout"))
        );
        // Non-flag prefix that merely starts with `--backend` stays part of the task.
        assert_eq!(
            parse_browser_command_args("--backendless check"),
            Ok((None, "--backendless check"))
        );
        assert!(parse_browser_command_args("").is_err());
        assert!(parse_browser_command_args("--backend").is_err());
        assert!(parse_browser_command_args("--backend=").is_err());
        assert!(parse_browser_command_args("--backend= check").is_err());
        assert!(parse_browser_command_args("--backend claude_pro").is_err());
        assert!(parse_browser_command_args("--backend=claude_pro   ").is_err());
    }
}
