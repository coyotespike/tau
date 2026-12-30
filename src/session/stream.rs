//! Streaming turn execution, failover, loop watchdog, permission prompts, and idle observers.

use std::collections::{HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, watch};
use tracing::{debug, info, warn};

use crate::agy_perms::{
    default_allowed_tau_exes, describe_orchestrator_denial_reason, extract_permission_command_line,
    format_orchestrator_session_note_for, OrchestratorToolDialect,
    is_orchestrator_allowed_tau_permission_request, resolve_effective_plan_for_turn,
    resolve_managed_plan, resolve_target_home,
};
use crate::approval::{
    encode_callback_data, escape_html, evaluate_policy, find_allow_once_option, new_perm_token,
    record_audit, reject_or_cancel_decision, PolicyResolution,
};
use crate::backend::acp::detect_plain_text_rate_limit;
use crate::backend::{
    AgentBackend, AsyncSessionEvent, ControlEvent, PermissionDecision, PermissionOption,
    PromptInput, RequestId, SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView,
};
use crate::chat_update::scrub_secrets;
use crate::config::{AgyPermissionMode, ApprovalPolicy, BackendConfig, BackendKind, DraftPreviewMode};
use crate::db::{unix_now, PendingPermissionRow, SessionRow, TurnMetricRow, VendorSessionRow};
use crate::jobs::{
    format_fresh_session_job_context, JobProgressEvent, MAX_JOB_PROGRESS_EVENTS,
};
use crate::markdown::truncate_streaming_preview;
use crate::memory::RecentTurnRow;
use crate::report::collect_known_secrets;
use crate::telegram::{InlineButton, TELEGRAM_MAX_MESSAGE_CHARS};

use super::*;

/// Maximum automatic silent tool-allowed recovery retries for distinct denied tool calls
/// in an orchestrator-mode ACP turn.
///
/// Identical repeated denial signatures still abort tool retries immediately to avoid loops.
pub const MAX_ORCHESTRATOR_DENIAL_RECOVERIES: u8 = 4;

/// Maximum automatic silent recovery retries for non-orchestrator permission policy denials.
pub const MAX_POLICY_DENIAL_RECOVERIES: u8 = 2;

/// Maximum bytes of `MEMORY.md` embedded into the turn-1 `<session-handoff>` capsule (4 KiB).
pub const HANDOFF_MEMORY_MAX_BYTES: usize = 4 * 1024;
/// Maximum bytes of `STATE.md` embedded into the turn-1 `<session-handoff>` capsule (3 KiB).
pub const HANDOFF_STATE_MAX_BYTES: usize = 3 * 1024;
/// Number of recent cross-backend turns embedded into `<session-handoff>`.
pub const HANDOFF_RECENT_TURNS_LIMIT: usize = 6;
/// Maximum bytes allocated to recent cross-backend turns in `<session-handoff>`.
pub const HANDOFF_TURNS_MAX_BYTES: usize = 2_560;

const HANDOFF_OPEN_TAG: &str = "<session-handoff>";
const HANDOFF_CLOSE_TAG: &str = "</session-handoff>";

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn read_capped_workspace_file(workspace: &Path, filename: &str, max_bytes: usize) -> Option<String> {
    let path = workspace.join(filename);
    let raw = std::fs::read_to_string(&path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= max_bytes {
        Some(trimmed.to_string())
    } else {
        let slice = truncate_utf8_bytes(trimmed, max_bytes);
        Some(format!("{slice}\n...(truncated)"))
    }
}

fn collapse_turn_snippet(raw: &str, max_chars: usize) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut s: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

fn parse_recent_turn_fields(content: &str) -> (String, String, String) {
    let mut backend = String::new();
    if let Some(first_line) = content.lines().next() {
        if let Some((_, rest)) = first_line.split_once("Backend:") {
            backend = rest.trim().to_string();
        }
    }
    let user_part = content
        .split_once("\n\nUser:\n")
        .map(|(_, rest)| {
            rest.split_once("\n\nAssistant:\n")
                .map(|(u, _)| u)
                .unwrap_or(rest)
        })
        .unwrap_or("");
    let assistant_part = content
        .split_once("\n\nAssistant:\n")
        .map(|(_, a)| a)
        .unwrap_or("");
    let clean_user = crate::memory::strip_injected_runtime_envelopes(user_part);
    let clean_assistant = crate::memory::strip_echoed_runtime_envelopes(assistant_part);
    (
        backend,
        collapse_turn_snippet(&clean_user, 200),
        collapse_turn_snippet(&clean_assistant, 240),
    )
}

fn dedupe_handoff_lines(input: &str) -> String {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            out.push(line);
            continue;
        }
        let key = trimmed.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(line);
        }
    }
    out.join("\n")
}

/// Build a compact, ToS-safe, zero-tool-call `<session-handoff>...</session-handoff>` capsule
/// for turn 1 of a fresh interactive session (`/new`, `/model` swap, `/backend` swap, or cooldown
/// fallback).
///
/// Combines bounded `MEMORY.md` (<= 4 KiB), `STATE.md` (<= 3 KiB), and the last 4–6 turns across
/// ANY backend from `memory.sqlite`, deduplicates repeated lines, and scrubs known secrets.
/// Returns `None` when none of those sources have content.
pub fn build_session_handoff_capsule(
    workspace: &Path,
    recent_turns: &[RecentTurnRow],
    current_backend: &str,
    known_secrets: &[String],
) -> Option<String> {
    let mem_text = read_capped_workspace_file(workspace, "MEMORY.md", HANDOFF_MEMORY_MAX_BYTES);
    let state_text = read_capped_workspace_file(workspace, "STATE.md", HANDOFF_STATE_MAX_BYTES);

    let mut turn_lines: Vec<String> = Vec::new();
    let mut prior_backends: Vec<String> = Vec::new();
    let mut turn_bytes = 0usize;
    let slice_start = recent_turns.len().saturating_sub(HANDOFF_RECENT_TURNS_LIMIT);
    for row in &recent_turns[slice_start..] {
        let (bid, user_s, asst_s) = parse_recent_turn_fields(&row.content);
        if user_s.is_empty() && asst_s.is_empty() {
            continue;
        }
        if !bid.is_empty() && bid != current_backend && !prior_backends.contains(&bid) {
            prior_backends.push(bid.clone());
        }
        let tag = if bid.is_empty() {
            "turn".to_string()
        } else {
            bid
        };
        let entry = if asst_s.is_empty() {
            format!("- [{tag}] User: {user_s}")
        } else if user_s.is_empty() {
            format!("- [{tag}] Assistant: {asst_s}")
        } else {
            format!("- [{tag}] User: {user_s} | Assistant: {asst_s}")
        };
        if !turn_lines.is_empty() && turn_bytes + entry.len() + 1 > HANDOFF_TURNS_MAX_BYTES {
            break;
        }
        turn_bytes += entry.len() + 1;
        turn_lines.push(entry);
    }

    if mem_text.is_none() && state_text.is_none() && turn_lines.is_empty() {
        return None;
    }

    let mut sections: Vec<String> = Vec::new();
    sections.push(
        "Frozen turn-1 context (already loaded — no need to read MEMORY.md or STATE.md unless editing them):"
            .to_string(),
    );
    if let Some(mem) = mem_text {
        sections.push(format!("## MEMORY.md\n{mem}"));
    }
    if let Some(st) = state_text {
        sections.push(format!("## STATE.md\n{st}"));
    }
    if !turn_lines.is_empty() {
        let header = if prior_backends.is_empty() {
            format!("## Recent Turns (last {})", turn_lines.len())
        } else {
            format!(
                "## Recent Cross-Model Turns (last {}; prior backend: {})",
                turn_lines.len(),
                prior_backends.join(", ")
            )
        };
        sections.push(format!("{header}\n{}", turn_lines.join("\n")));
    }

    let combined = sections.join("\n\n");
    let deduped = dedupe_handoff_lines(&combined);
    let scrubbed = scrub_secrets(&deduped, known_secrets);
    let sanitized = scrubbed
        .replace(HANDOFF_OPEN_TAG, "")
        .replace(HANDOFF_CLOSE_TAG, "");
    Some(format!("{HANDOFF_OPEN_TAG}\n{sanitized}\n{HANDOFF_CLOSE_TAG}"))
}

/// Strip any accidentally echoed `<session-handoff>`, `<standing_intents>`, or `<live_intent>`
/// blocks from an assistant reply before saving to `memory.sqlite` or sending to Telegram.
pub fn strip_session_handoff_echo(text: &str) -> String {
    crate::memory::strip_echoed_runtime_envelopes(text)
}

/// Return whether a backend configuration supports resuming a previous conversation across
/// turns or daemon restarts (`acp`, or `headless_cli` with `claude_stream_json` /
/// `agy_stream_json`). Stateless backends (`browser_stream_json`, `codex_jsonl`, `plain_text`)
/// return `false`.
pub fn backend_supports_warm_session_resume(backend_cfg: &BackendConfig) -> bool {
    match backend_cfg.kind {
        BackendKind::Acp => true,
        BackendKind::HeadlessCli => {
            let proto = backend_cfg
                .protocol
                .as_deref()
                .unwrap_or("claude_stream_json");
            matches!(proto, "claude_stream_json" | "agy_stream_json")
        }
    }
}

/// Return whether `tau`'s external loop watchdog should monitor tool calls for this backend.
/// `browser_stream_json` runners (`tau-local-browser` `runner.py`) enforce their own in-process
/// dead-spin fuse and duplicate `read_text` handling, so bypassing `tau`'s duplicate external
/// watchdog avoids false loop aborts during legitimate multi-step browsing while keeping all
/// other backends (`acp`, `claude_stream_json`, `agy_stream_json`, `codex_jsonl`, `plain_text`)
/// protected.
pub fn backend_uses_external_loop_watchdog(backend_cfg: &BackendConfig) -> bool {
    !matches!(
        (&backend_cfg.kind, backend_cfg.protocol.as_deref()),
        (BackendKind::HeadlessCli, Some("browser_stream_json"))
    )
}

/// Return whether a `vendor_session_id` string is a real, non-placeholder session identifier
/// (non-empty and not a synthetic `pending-*` placeholder).
pub fn is_resumable_vendor_session_id(vendor_session_id: &str) -> bool {
    let trimmed = vendor_session_id.trim();
    !trimmed.is_empty() && !trimmed.starts_with("pending-")
}

/// Return whether the given backend config + `vendor_session_id` supports resuming the same
/// conversation context across turns or daemon restarts (`agy` ACP, or
/// `claude_stream_json`/`agy_stream_json` with an observed non-`pending-*` vendor session ID).
/// Stateless backends (`browser_stream_json`, `codex_jsonl`, `plain_text`) and synthetic
/// `pending-*` placeholders always return `false`.
pub fn supports_warm_session_resume_id(
    backend_cfg: &BackendConfig,
    vendor_session_id: &str,
) -> bool {
    backend_supports_warm_session_resume(backend_cfg)
        && is_resumable_vendor_session_id(vendor_session_id)
}

/// Return whether the active backend + session handle supports resuming the same conversation
/// context across turns (`agy` ACP, or `claude_stream_json`/`agy_stream_json` with an observed
/// non-pending vendor session ID). Stateless backends (`browser_stream_json`, `codex_jsonl`,
/// `plain_text`, or headless sessions without an observed session ID) return `false`.
pub fn supports_warm_session_resume(
    backend_cfg: &BackendConfig,
    handle: &SessionHandle,
) -> bool {
    supports_warm_session_resume_id(backend_cfg, &handle.vendor_session_id)
}

/// Return whether the active backend + session handle supports a clean, non-disruptive warm
/// follow-up prompt on the same conversation context.
pub fn supports_warm_live_intent_followup(
    backend_cfg: &BackendConfig,
    handle: &SessionHandle,
) -> bool {
    supports_warm_session_resume(backend_cfg, handle)
}

/// Extract the first `http://` or `https://` URL observed in a tool label or watchdog signature
/// so stateless-backend loop aborts preserve Turn 1's last known page URL.
pub(crate) fn extract_url_from_tool_event(label: &str, signature: Option<&str>) -> Option<String> {
    for candidate in [Some(label), signature].into_iter().flatten() {
        for scheme in ["https://", "http://"] {
            if let Some(start) = candidate.find(scheme) {
                let tail = &candidate[start..];
                let raw: String = tail
                    .chars()
                    .take_while(|c| {
                        !c.is_whitespace()
                            && !matches!(c, '"' | '\'' | '`' | '<' | '>' | '}' | ']' | ')' | ',')
                    })
                    .take(240)
                    .collect();
                let cleaned = raw.trim_end_matches(['.', ';', ':']);
                if cleaned.len() > scheme.len() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

/// Build a concise, G1-compliant warm follow-up prompt carrying newly matched `<live_intent>`
/// standing reminders without noisy attribution lines.
pub fn format_live_intent_followup_prompt(live_block: &str) -> String {
    format!(
        "{live_block}\n\nA saved standing reminder matched a tool target in this turn. Apply it if relevant and provide your updated final response concisely."
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeniedToolCall {
    pub tool_name: String,
    pub title: String,
    pub reason: String,
    pub signature: String,
}

/// Deterministic action chosen when an ACP turn terminates with empty text after a tool denial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenialRecoveryAction {
    /// Send a warm-session recovery follow-up allowing compliant tool use.
    RetryWithTools,
    /// Send one final plain-text-only recovery nudge forbidding all tool calls.
    PlainTextOnlyNudge,
    /// Fall back immediately to the actionable user-facing notice.
    FallbackNotice,
}

/// Build a privacy-safe canonical deduplication signature (`tool_name|<16-hex-sha256>`)
/// from the whitespace-normalized tool target (capped at 256 chars on raw JSON fallback),
/// so repeated identical attempts (including whitespace variants like `ls  /etc` vs `ls /etc`)
/// abort retries immediately without storing raw command/file payloads in signatures or logs (M9).
pub fn build_denied_call_signature(
    tool_name: &str,
    title: &str,
    raw_input: &serde_json::Value,
    locations: &[PathBuf],
) -> String {
    let tool = tool_name.trim().to_ascii_lowercase();
    let raw_target = extract_permission_command_line(raw_input)
        .or_else(|| {
            raw_input
                .get("Path")
                .or_else(|| raw_input.get("path"))
                .or_else(|| raw_input.get("file_path"))
                .and_then(|v| v.as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            locations
                .first()
                .map(|p| p.display().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            let t = title.trim();
            if !t.is_empty() {
                Some(t.to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| raw_input.to_string().chars().take(256).collect());
    let normalized = raw_target.split_whitespace().collect::<Vec<_>>().join(" ");
    let digest = Sha256::digest(normalized.as_bytes());
    let hex_digest = format!("{digest:x}");
    let short_hash = &hex_digest[..16.min(hex_digest.len())];
    format!("{tool}|{short_hash}")
}

fn redacted_denial_signatures(denials: &[DeniedToolCall]) -> Vec<&str> {
    denials.iter().map(|d| d.signature.as_str()).collect()
}

/// Decide the next recovery action when an ACP turn ends with empty text right after
/// one or more denied tool calls in the just-completed sub-turn.
pub fn decide_denial_recovery_action(
    orchestrator_enforce: bool,
    denial_recoveries: u8,
    plain_text_nudge_sent: bool,
    current_denials: &[DeniedToolCall],
    seen_signatures: &mut HashSet<String>,
) -> DenialRecoveryAction {
    if current_denials.is_empty() || plain_text_nudge_sent {
        return DenialRecoveryAction::FallbackNotice;
    }

    let mut repeated_signature = false;
    for d in current_denials {
        if !d.signature.is_empty() && !seen_signatures.insert(d.signature.clone()) {
            repeated_signature = true;
        }
    }

    let budget = if orchestrator_enforce {
        MAX_ORCHESTRATOR_DENIAL_RECOVERIES
    } else {
        MAX_POLICY_DENIAL_RECOVERIES
    };

    if !repeated_signature && denial_recoveries < budget {
        DenialRecoveryAction::RetryWithTools
    } else if orchestrator_enforce {
        // One bounded plain-text-only nudge (zero tool calls) before leaking a raw denial banner.
        DenialRecoveryAction::PlainTextOnlyNudge
    } else {
        DenialRecoveryAction::FallbackNotice
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PermissionHandlingOutcome {
    /// Auto-approved allowlisted `tau` CLI command in orchestrator mode.
    OrchestratorAllowed,
    /// Auto-denied a non-allowlisted tool call in orchestrator mode.
    OrchestratorDenied(DeniedToolCall),
    /// Auto-denied by `deny_all` / `auto_sandbox` / headless fail-closed policy.
    PolicyDenied(DeniedToolCall),
    /// Allowed or queued for interactive Telegram approval.
    PolicyHandled,
}

fn format_denied_calls_summary(denied_calls: &[(String, String)]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (tool_name, title) in denied_calls.iter().rev() {
        let clean_tool = tool_name.trim();
        let clean_title = truncate_watchdog_label(title, 80);
        let entry = if !clean_title.is_empty() && !clean_title.eq_ignore_ascii_case(clean_tool) {
            format!("`{clean_tool}` (`{clean_title}`)")
        } else if !clean_tool.is_empty() {
            format!("`{clean_tool}`")
        } else {
            "`tool`".to_string()
        };
        if !parts.contains(&entry) {
            parts.push(entry);
            if parts.len() >= 2 {
                break;
            }
        }
    }
    parts.reverse();
    if parts.is_empty() {
        "a blocked tool call".to_string()
    } else {
        parts.join(", ")
    }
}

/// Turn-level fallback message when an orchestrator-mode turn ends with empty output right after
/// one or more non-allowlisted tool calls were auto-denied, preventing a bare `(no text response)`.
pub fn format_orchestrator_empty_turn_notice(
    profile_name: &str,
    denied_calls: &[(String, String)],
) -> String {
    let summary = format_denied_calls_summary(denied_calls);
    format!(
        "⚠️ Orchestrator mode auto-denied {summary} and the model ended without replying. Ask me to delegate or run `/bg <task>` (or `tau delegate --profile {profile_name} --prompt '...'`) so a background worker can execute it."
    )
}

/// Turn-level fallback message when a non-orchestrator policy auto-denied a tool call and the
/// model ended the turn with empty output.
pub fn format_policy_denial_empty_turn_notice(denied_calls: &[(String, String)]) -> String {
    let summary = format_denied_calls_summary(denied_calls);
    format!("⚠️ Permission policy auto-denied {summary} and the model ended without replying.")
}

/// Build the bounded 1-shot internal recovery follow-up prompt sent on the same warm ACP session
/// when a turn finishes with empty text output after an orchestrator or policy permission denial.
pub fn format_permission_denial_recovery_prompt(
    profile_name: &str,
    orchestrator_enforce: bool,
    denied_calls: &[DeniedToolCall],
    dialect: OrchestratorToolDialect,
) -> String {
    let mut reasons: Vec<String> = Vec::new();
    for call in denied_calls {
        let r = call.reason.trim();
        if !r.is_empty() && !reasons.iter().any(|existing| existing == r) {
            reasons.push(r.to_string());
            if reasons.len() >= 2 {
                break;
            }
        }
    }
    let reason_summary = if reasons.is_empty() {
        "a tool call was auto-denied".to_string()
    } else {
        reasons.join("; ")
    };

    if orchestrator_enforce {
        let shell_tool = dialect.shell_tool();
        let read_tool = dialect.read_tool();
        format!(
            "[System recovery: Your previous turn ended with no reply after a tool call was auto-denied in orchestrator mode ({reason_summary}). Do not repeat the blocked call. Remember: strictly one allowlisted `tau` command per `{shell_tool}` call (no `&&`, `;`, `|`), never `{read_tool}` on `~/.config/tau`. Either reply directly to the user now, or delegate cleanly via single-quoted `tau delegate --profile {profile_name} --prompt '...'` (always wrap prompts containing backticks, `<`/`>`, `;`, `|`, or `$(...)` in POSIX single quotes — never double quotes). {coaching}]",
            coaching = crate::agy_perms::orchestrator_delegation_coaching(profile_name)
        )
    } else {
        format!(
            "[System recovery: Your previous turn ended with no reply after a tool call was auto-denied by the active permission policy ({reason_summary}). Do not repeat the blocked call. Reply directly to the user or continue without that tool.]"
        )
    }
}

/// Heuristic: an orchestrator reply that tells the user something cannot be done (after a
/// denied tool call) instead of delegating it. Only consulted when the same turn had at least one
/// orchestrator denial, and only triggers a single coaching follow-up per user turn.
pub fn looks_like_capability_dead_end(text: &str) -> bool {
    let lower = text.to_ascii_lowercase().replace('\u{2019}', "'");
    if lower.contains("tau delegate") || lower.contains("tau browser") || lower.contains("job-") {
        return false;
    }
    [
        "i can't",
        "i cannot",
        "i can not",
        "i'm unable",
        "i am unable",
        "i'm not able",
        "i am not able",
        "unable to",
        "not allowed",
        "not permitted",
        "don't have access",
        "do not have access",
        "no access to",
        "was denied",
        "were denied",
        "is blocked",
        "permission denied",
        "unreachable",
        "can't reach",
        "cannot reach",
        "you'll need to",
        "you will need to",
        "please sign in",
        "you could run",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

/// One-shot follow-up sent when an orchestrator turn hit a denial and the reply reported a dead
/// end: names `tau delegate` as the route for edits, shell and web work (G1 user-turn text).
pub fn format_orchestrator_denial_coaching_prompt(
    profile_name: &str,
    denied_calls: &[DeniedToolCall],
) -> String {
    let mut tools: Vec<&str> = Vec::new();
    for c in denied_calls {
        if !tools.contains(&c.tool_name.as_str()) {
            tools.push(c.tool_name.as_str());
        }
        if tools.len() >= 4 {
            break;
        }
    }
    let tools = if tools.is_empty() {
        "a tool call".to_string()
    } else {
        tools
            .iter()
            .map(|t| format!("`{t}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "[System coaching: {tools} was denied in orchestrator mode, and your reply told the user it can't be done. A denial here is not a dead end. {coaching} Do that now (or explain the concrete hard-stop reason if one applies), then give the user a short updated reply.]",
        coaching = crate::agy_perms::orchestrator_delegation_coaching(profile_name)
    )
}

/// Build the final bounded plain-text-only recovery nudge (instructing ZERO tool calls)
/// attempted before falling back to `format_orchestrator_empty_turn_notice()`.
pub fn format_permission_denial_plain_text_nudge(
    profile_name: &str,
    denied_calls: &[DeniedToolCall],
) -> String {
    let mut reasons: Vec<String> = Vec::new();
    for call in denied_calls {
        let r = call.reason.trim();
        if !r.is_empty() && !reasons.iter().any(|existing| existing == r) {
            reasons.push(r.to_string());
            if reasons.len() >= 2 {
                break;
            }
        }
    }
    let reason_summary = if reasons.is_empty() {
        "a tool call was auto-denied".to_string()
    } else {
        reasons.join("; ")
    };
    format!(
        "[System recovery — PLAIN TEXT ONLY: Do NOT call any tools in this turn (zero tool calls). Your previous tool attempt was auto-denied in orchestrator mode ({reason_summary}). Reply directly to the user now in concise plain English with what you know, or tell them to run `/bg <task>` (profile `{profile_name}`) if background execution is needed.]"
    )
}


/// Consecutive identical tool or approval calls within one turn before posting a loop warning.
pub const LOOP_WATCHDOG_THRESHOLD: u32 = 5;
/// Worker anti-thrash soft threshold: consecutive identical calls before auto-pivoting.
pub const WORKER_LOOP_SOFT_IDENTICAL: u32 = 4;
/// Worker anti-thrash ping-pong threshold: repeated A-B cycles (`A,B,A,B,A,B`) in the sliding window.
pub const WORKER_LOOP_PING_PONG_CYCLES: usize = 3;
const WORKER_LOOP_WINDOW_CAP: usize = 10;
/// Minimum new assistant text bytes between observations that counts as forward progress.
const LOOP_WATCHDOG_PROGRESS_TEXT_DELTA: usize = 200;

/// Action emitted by the active anti-thrash watchdog for background workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchdogAction {
    /// Soft trigger: auto-steer the warm worker session onto a distinct approach (max 1 per job).
    SoftPivot { label: String, reason: String },
    /// Hard trigger: worker kept looping after pivot steer; abort cleanly with `loop_detected`.
    HardAbort { label: String, reason: String },
}

#[derive(Debug, Default, Clone)]
struct StreakState {
    last_signature: Option<String>,
    last_label: String,
    consecutive: u32,
}

impl StreakState {
    fn reset(&mut self) {
        self.last_signature = None;
        self.last_label.clear();
        self.consecutive = 0;
    }

    fn record(&mut self, signature: &str, label: &str) -> u32 {
        if self.last_signature.as_deref() == Some(signature) {
            self.consecutive = self.consecutive.saturating_add(1);
        } else {
            self.last_signature = Some(signature.to_string());
            self.last_label = label.to_string();
            self.consecutive = 1;
        }
        self.consecutive
    }
}

fn push_sliding_window(window: &mut VecDeque<(String, String)>, sig: String, label: String) {
    if window.len() >= WORKER_LOOP_WINDOW_CAP {
        window.pop_front();
    }
    window.push_back((sig, label));
}

/// Detect `cycles` consecutive alternating `A, B, A, B, ...` pairs (with `A != B`) at the tail
/// of `window`. Returns `Some((label_a, label_b))` when detected.
fn detect_ping_pong_cycle(
    window: &VecDeque<(String, String)>,
    cycles: usize,
) -> Option<(String, String)> {
    let needed = cycles.saturating_mul(2);
    if cycles < 2 || window.len() < needed {
        return None;
    }
    let start = window.len() - needed;
    let (sig_a, lbl_a) = &window[start];
    let (sig_b, lbl_b) = &window[start + 1];
    if sig_a == sig_b {
        return None;
    }
    for i in 0..needed {
        let expected = if i % 2 == 0 { sig_a } else { sig_b };
        if &window[start + i].0 != expected {
            return None;
        }
    }
    Some((lbl_a.clone(), lbl_b.clone()))
}

/// Per-turn ACP stuck-loop detector:
/// - Interactive turns: tracks consecutive identical tool/approval calls and alerts Telegram once.
/// - Background workers: sliding-window detector catching both repeated identical calls (`4x`)
///   and `A-B-A-B-A-B` ping-pong cycles (`3x`), emitting `WatchdogAction::SoftPivot` (max 1)
///   followed by `WatchdogAction::HardAbort` (`loop_detected`).
#[derive(Debug, Clone)]
pub struct TurnLoopWatchdog {
    threshold: u32,
    tool_streak: StreakState,
    approval_streak: StreakState,
    tool_window: VecDeque<(String, String)>,
    approval_window: VecDeque<(String, String)>,
    last_text_len: usize,
    alerted: bool,
    worker_pivoted: bool,
}

impl Default for TurnLoopWatchdog {
    fn default() -> Self {
        Self::new(LOOP_WATCHDOG_THRESHOLD)
    }
}

impl TurnLoopWatchdog {
    pub fn new(threshold: u32) -> Self {
        Self {
            threshold: threshold.max(2),
            tool_streak: StreakState::default(),
            approval_streak: StreakState::default(),
            tool_window: VecDeque::with_capacity(WORKER_LOOP_WINDOW_CAP),
            approval_window: VecDeque::with_capacity(WORKER_LOOP_WINDOW_CAP),
            last_text_len: 0,
            alerted: false,
            worker_pivoted: false,
        }
    }

    /// Construct an active anti-thrash watchdog for a background worker turn.
    /// Pass `pivoted_already = true` on turns running after the 1-shot soft pivot steer.
    pub fn new_worker(pivoted_already: bool) -> Self {
        let mut wd = Self::new(WORKER_LOOP_SOFT_IDENTICAL);
        wd.worker_pivoted = pivoted_already;
        wd
    }

    fn check_text_progress(&mut self, current_text_len: usize) {
        if current_text_len.saturating_sub(self.last_text_len) >= LOOP_WATCHDOG_PROGRESS_TEXT_DELTA
        {
            self.tool_streak.reset();
            self.approval_streak.reset();
            self.tool_window.clear();
            self.approval_window.clear();
            self.last_text_len = current_text_len;
        }
    }

    /// Observe a tool call label (e.g. `active_tool` / `ToolLabelObserved`).
    /// Returns `Some((label, count))` once per turn when the threshold is reached.
    pub fn observe_tool(&mut self, label: &str, current_text_len: usize) -> Option<(String, u32)> {
        self.observe_tool_with_signature(label, None, current_text_len)
    }

    /// Observe a tool call label along with an optional argument-aware watchdog signature
    /// (e.g. including line ranges for `read_file` slices so sequential reads of a large file
    /// count as progress while genuinely identical repeated calls still trigger the watchdog).
    pub fn observe_tool_with_signature(
        &mut self,
        label: &str,
        signature: Option<&str>,
        current_text_len: usize,
    ) -> Option<(String, u32)> {
        self.check_text_progress(current_text_len);
        let sig = signature
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| label.trim().to_ascii_lowercase());
        if sig.is_empty() {
            return None;
        }
        let clean_label = truncate_watchdog_label(label.trim(), 60);
        let count = self.tool_streak.record(&sig, &clean_label);
        push_sliding_window(&mut self.tool_window, sig, clean_label);
        if !self.alerted && count >= self.threshold {
            self.alerted = true;
            return Some((self.tool_streak.last_label.clone(), count));
        }
        None
    }

    /// Active anti-thrash observer for background worker tool calls.
    /// Detects both repeated identical calls (`>= WORKER_LOOP_SOFT_IDENTICAL`) and `A-B-A-B-A-B`
    /// ping-pong cycles (`WORKER_LOOP_PING_PONG_CYCLES`). Emits `SoftPivot` on first trigger
    /// (resetting streak/window) and `HardAbort` if the worker loops again after pivoting.
    pub fn observe_worker_tool_with_signature(
        &mut self,
        label: &str,
        signature: Option<&str>,
        current_text_len: usize,
    ) -> Option<WatchdogAction> {
        self.check_text_progress(current_text_len);
        let sig = signature
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| label.trim().to_ascii_lowercase());
        if sig.is_empty() {
            return None;
        }
        let clean_label = truncate_watchdog_label(label.trim(), 60);
        let count = self.tool_streak.record(&sig, &clean_label);
        push_sliding_window(&mut self.tool_window, sig, clean_label);

        let triggered = if count >= self.threshold {
            Some((
                self.tool_streak.last_label.clone(),
                format!("repeated identical call {count}x"),
            ))
        } else if let Some((la, lb)) =
            detect_ping_pong_cycle(&self.tool_window, WORKER_LOOP_PING_PONG_CYCLES)
        {
            Some((
                format!("{la} <-> {lb}"),
                format!("A-B ping-pong cycle ({WORKER_LOOP_PING_PONG_CYCLES}x)"),
            ))
        } else {
            None
        };

        let (trig_label, reason) = triggered?;
        self.tool_streak.reset();
        self.tool_window.clear();
        if !self.worker_pivoted {
            self.worker_pivoted = true;
            Some(WatchdogAction::SoftPivot {
                label: trig_label,
                reason,
            })
        } else {
            Some(WatchdogAction::HardAbort {
                label: trig_label,
                reason,
            })
        }
    }

    /// Observe an approval request target `(tool_name, title, raw_input)`.
    /// Returns `Some((label, count))` once per turn when the threshold is reached.
    pub fn observe_approval(
        &mut self,
        tool_name: &str,
        title: &str,
        raw_input: &serde_json::Value,
        current_text_len: usize,
    ) -> Option<(String, u32)> {
        self.check_text_progress(current_text_len);
        let (sig, clean_label) = approval_watchdog_signature(tool_name, title, raw_input);
        if sig.is_empty() {
            return None;
        }
        let count = self.approval_streak.record(&sig, &clean_label);
        push_sliding_window(&mut self.approval_window, sig, clean_label);
        if !self.alerted && count >= self.threshold {
            self.alerted = true;
            return Some((self.approval_streak.last_label.clone(), count));
        }
        None
    }

    /// Active anti-thrash observer for background worker approval requests.
    pub fn observe_worker_approval(
        &mut self,
        tool_name: &str,
        title: &str,
        raw_input: &serde_json::Value,
        current_text_len: usize,
    ) -> Option<WatchdogAction> {
        self.check_text_progress(current_text_len);
        let (sig, clean_label) = approval_watchdog_signature(tool_name, title, raw_input);
        if sig.is_empty() {
            return None;
        }
        let count = self.approval_streak.record(&sig, &clean_label);
        push_sliding_window(&mut self.approval_window, sig, clean_label);

        let triggered = if count >= self.threshold {
            Some((
                self.approval_streak.last_label.clone(),
                format!("repeated approval request {count}x"),
            ))
        } else if let Some((la, lb)) =
            detect_ping_pong_cycle(&self.approval_window, WORKER_LOOP_PING_PONG_CYCLES)
        {
            Some((
                format!("{la} <-> {lb}"),
                format!("A-B approval ping-pong cycle ({WORKER_LOOP_PING_PONG_CYCLES}x)"),
            ))
        } else {
            None
        };

        let (trig_label, reason) = triggered?;
        self.approval_streak.reset();
        self.approval_window.clear();
        if !self.worker_pivoted {
            self.worker_pivoted = true;
            Some(WatchdogAction::SoftPivot {
                label: trig_label,
                reason,
            })
        } else {
            Some(WatchdogAction::HardAbort {
                label: trig_label,
                reason,
            })
        }
    }

    pub fn has_alerted(&self) -> bool {
        self.alerted
    }
}

pub fn approval_watchdog_signature(
    tool_name: &str,
    title: &str,
    raw_input: &serde_json::Value,
) -> (String, String) {
    let norm_tool = tool_name.trim().to_ascii_lowercase();
    let norm_title = title.trim().to_ascii_lowercase();
    let input_compact = serde_json::to_string(raw_input).unwrap_or_default();
    let sig = format!("{norm_tool}|{norm_title}|{input_compact}");
    let display = if !title.trim().is_empty() {
        title.trim()
    } else if !tool_name.trim().is_empty() {
        tool_name.trim()
    } else {
        "approval"
    };
    (sig, truncate_watchdog_label(display, 60))
}

fn truncate_watchdog_label(raw: &str, max_chars: usize) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

pub fn format_loop_warning(label: &str, count: u32) -> String {
    format!("⚠️ Possible loop detected ({label} repeated {count}×) — send /cancel to abort.")
}

/// Sanitize a raw tool label for compact interactive progress previews:
/// scrubs known secrets, collapses newlines, and hides raw bash/shell command arguments.
pub fn sanitize_progress_tool_label(raw_tool: &str, known_secrets: &[String]) -> String {
    let scrubbed = scrub_secrets(raw_tool, known_secrets);
    let single_line: String = scrubbed
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    if trimmed.is_empty() {
        return "Running tool".to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    // Hide raw shell/bash payloads in mobile progress drafts while keeping the step legible.
    if lower.starts_with("run_command")
        || lower.starts_with("bash")
        || lower.starts_with("sh ")
        || lower.starts_with("/bin/sh")
        || lower.starts_with("zsh ")
        || lower.starts_with("execute:")
        || lower.starts_with("terminal")
    {
        return "Running command".to_string();
    }
    if trimmed.chars().count() <= 60 {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(59).collect();
        s.push('…');
        s
    }
}

/// Reusable ring buffer of `JobProgressEvent` entries for compact mobile `progress`-mode drafts.
pub struct InteractiveProgressBuffer {
    events: VecDeque<JobProgressEvent>,
    last_raw_tool: Option<String>,
    tool_count: u32,
}

impl Default for InteractiveProgressBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl InteractiveProgressBuffer {
    pub fn new() -> Self {
        Self {
            events: VecDeque::with_capacity(MAX_JOB_PROGRESS_EVENTS),
            last_raw_tool: None,
            tool_count: 0,
        }
    }

    pub fn observe(&mut self, snap: &TurnView, now_unix: i64, known_secrets: &[String]) {
        if let Some(ref tool) = snap.active_tool {
            let trimmed = tool.trim();
            if !trimmed.is_empty() && self.last_raw_tool.as_deref() != Some(trimmed) {
                self.last_raw_tool = Some(trimmed.to_string());
                self.tool_count = self.tool_count.saturating_add(1);
                let summary = sanitize_progress_tool_label(trimmed, known_secrets);
                if self.events.len() >= MAX_JOB_PROGRESS_EVENTS {
                    self.events.pop_front();
                }
                self.events.push_back(JobProgressEvent {
                    ts: now_unix,
                    kind: "tool".to_string(),
                    summary,
                });
            }
        }
    }

    pub fn events(&self) -> &VecDeque<JobProgressEvent> {
        &self.events
    }

    pub fn tool_count(&self) -> u32 {
        self.tool_count
    }

    /// Render the live streaming preview for `mode`.
    /// - In `DraftPreviewMode::Progress`: shows a compact status headline + last 4 `JobProgressEvent`
    ///   steps during tool execution, and smoothly includes streamed text once assistant prose begins.
    /// - In `DraftPreviewMode::Text`: shows streamed text directly (falling back to compact progress
    ///   if tools are running before text arrives).
    pub fn render_preview(
        &self,
        snap: &TurnView,
        elapsed_secs: u64,
        mode: DraftPreviewMode,
    ) -> Option<String> {
        let has_text = !snap.text.trim().is_empty();
        if has_text {
            if mode == DraftPreviewMode::Text || self.tool_count == 0 {
                return Some(truncate_streaming_preview(
                    &snap.text,
                    TELEGRAM_MAX_MESSAGE_CHARS,
                ));
            }
            // Progress mode after tools ran: compact 1-line progress header + live text preview.
            let header = format!(
                "✍️ Drafting… ({}s · {} tool{})\n\n",
                elapsed_secs,
                self.tool_count,
                if self.tool_count == 1 { "" } else { "s" }
            );
            let budget = TELEGRAM_MAX_MESSAGE_CHARS.saturating_sub(header.chars().count());
            let body = truncate_streaming_preview(&snap.text, budget);
            return Some(format!("{header}{body}"));
        }

        if self.events.is_empty() {
            return snap.active_tool.as_ref().map(|t| {
                let clean = sanitize_progress_tool_label(t, &[]);
                format!("⚙️ Working… ({elapsed_secs}s)\n• {clean}")
            });
        }

        let mut lines = Vec::with_capacity(6);
        lines.push(format!(
            "⚙️ Working… ({}s · {} tool{})",
            elapsed_secs,
            self.tool_count,
            if self.tool_count == 1 { "" } else { "s" }
        ));
        let skip = self.events.len().saturating_sub(4);
        for ev in self.events.iter().skip(skip) {
            lines.push(format!("• {}", ev.summary));
        }
        Some(lines.join("\n"))
    }
}


impl ProfileRunner {
    pub(super) async fn cancel_active_turn(&self, target: ChatTarget) -> String {
        self.cancel_turn_by_key_with_cause(&TurnKey::Interactive(target), InterruptCause::UserCancel)
            .await
    }

    pub async fn cancel_active_turn_with_cause(
        &self,
        target: ChatTarget,
        cause: InterruptCause,
    ) -> String {
        self.cancel_turn_by_key_with_cause(&TurnKey::Interactive(target), cause)
            .await
    }

    pub async fn cancel_turn_by_key(&self, key: &TurnKey) -> String {
        self.cancel_turn_by_key_with_cause(key, InterruptCause::UserCancel)
            .await
    }

    /// Gently soft-steer an active interactive turn at the nearest safe tool boundary:
    /// 1. If a permission request is pending, reject it cleanly with ACP-valid `reject_once` /
    ///    `cancelled` (never sending a wire-invalid denial reason string) so the unstarted tool
    ///    never executes, and edit the card to `🔀 Steered by user.`.
    /// 2. Otherwise, if a tool is currently executing, allow a brief bounded settle window
    ///    (`steer_tool_settle_ms`) for the tool call to finish cleanly.
    /// 3. Cancel the active turn with `InterruptCause::UserSteer`, keeping the warm ACP session
    ///    intact so the drain loop immediately submits the steer prompt on the same warm session.
    pub async fn steer_active_interactive_turn(&self, target: ChatTarget) -> String {
        let key = TurnKey::Interactive(target);
        let maybe_meta = {
            let guard = self.active_turns.lock().await;
            guard.get(&key).map(|t| {
                (
                    t.chat_id,
                    t.turn_id,
                    t.pending_perm_messages.clone(),
                    t.view_rx.clone(),
                    Arc::clone(&t.cancel_flag),
                )
            })
        };
        let Some((chat_id, captured_turn_id, perm_msgs, view_rx, cancel_flag)) = maybe_meta else {
            return "No active turn to steer.".to_string();
        };

        let mut rejected_any_perm = false;
        for (tok, msg_id) in perm_msgs {
            if self
                .resolve_pending_perm_on_interrupt(
                    chat_id,
                    &tok,
                    msg_id,
                    InterruptCause::UserSteer,
                )
                .await
            {
                rejected_any_perm = true;
            }
        }

        // If no permission was pending and a tool is actively executing, wait briefly for a clean
        // tool boundary before cancelling the turn so side-effecting tools don't get cut mid-write.
        if !rejected_any_perm {
            let settle_ms = self.steer_tool_settle_ms.load(Ordering::SeqCst);
            if settle_ms > 0 {
                if let Some(mut rx) = view_rx {
                    let tool_active = rx.borrow().active_tool.is_some();
                    if tool_active && !cancel_flag.load(Ordering::SeqCst) {
                        let settle_dur = Duration::from_millis(settle_ms);
                        let _ = tokio::time::timeout(
                            settle_dur,
                            rx.wait_for(|v| v.active_tool.is_none()),
                        )
                        .await;
                    }
                }
            }
        }

        // Verify the same turn is still active before cancelling.
        let still_same = self
            .active_turns
            .lock()
            .await
            .get(&key)
            .map(|t| t.turn_id == captured_turn_id)
            .unwrap_or(false);
        if !still_same {
            return "Turn already completed.".to_string();
        }

        self.cancel_turn_by_key_with_cause(&key, InterruptCause::UserSteer)
            .await
    }

    async fn resolve_pending_perm_on_interrupt(
        &self,
        chat_id: i64,
        tok: &str,
        msg_id: i64,
        cause: InterruptCause,
    ) -> bool {
        let resolved_db = self
            .db
            .force_resolve_permission(tok.to_string(), cause.perm_resolution_reason().to_string())
            .await
            .unwrap_or(false);
        let live = self.live_perms.lock().await.remove(tok);
        if let Some(live_entry) = live {
            if let Some(backend) = self.backends.get(&live_entry.backend_id) {
                let decision = reject_or_cancel_decision(&live_entry.options);
                let _ = backend
                    .respond_permission(
                        &live_entry.session,
                        live_entry.process_epoch,
                        &live_entry.request_id,
                        decision,
                    )
                    .await;
            }
        } else if !resolved_db {
            return false;
        }
        if let Some(ref tg) = self.tg {
            let _ = tg
                .edit_message(chat_id, msg_id, cause.perm_card_notice(), true, true)
                .await;
        }
        true
    }

    pub async fn cancel_turn_by_key_with_cause(
        &self,
        key: &TurnKey,
        cause: InterruptCause,
    ) -> String {
        let maybe_turn = {
            let mut guard = self.active_turns.lock().await;
            guard.get_mut(key).map(|t| {
                if t.interrupt_cause.is_none() || matches!(cause, InterruptCause::Shutdown) {
                    t.interrupt_cause = Some(cause);
                }
                t.cancel_flag.store(true, Ordering::SeqCst);
                t.cancel_notify.notify_waiters();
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

        // Resolve any remaining pending Telegram permission prompts cleanly with ACP-valid rejection.
        for (tok, msg_id) in perm_msgs {
            let _ = self
                .resolve_pending_perm_on_interrupt(chat_id, &tok, msg_id, cause)
                .await;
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
                Ok(true) => match cause {
                    InterruptCause::UserSteer => "Steered the running turn.".to_string(),
                    _ => "Cancelled the running turn.".to_string(),
                },
                Ok(false) => "Turn already finished.".to_string(),
                Err(err) => format!("Cancel error: {err}"),
            }
        } else {
            "Backend not found.".to_string()
        }
    }


    pub(super) async fn execute_turn_with_failover(
        self: &Arc<Self>,
        opts: TurnOptions,
        prompt_input: PromptInput,
        session_row: &SessionRow,
        workspace: &Path,
    ) -> Result<BackgroundJobRunResult> {
        let chat_id = opts.chat_id;
        let thread_id = opts.thread_id;
        let reply_to = opts.reply_to;
        let preferred_backend = opts
            .preferred_backend
            .as_deref()
            .unwrap_or(&session_row.active_backend_id);
        let candidates = if let Some(ref existing) = opts.reuse_session {
            vec![existing.backend_id.clone()]
        } else {
            let is_worker = opts.use_worker_permissions
                || matches!(opts.origin.as_str(), "delegate" | "kanban" | "self_review");
            self.select_candidate_backends(
                &opts.origin,
                preferred_backend,
                opts.allow_failover,
                is_worker,
            )
            .await
        };
        if candidates.is_empty() {
            let _ = self
                .db
                .record_turn_metric(TurnMetricRow {
                    id: 0,
                    ts: unix_now(),
                    profile: self.profile_name.clone(),
                    backend: preferred_backend.to_string(),
                    origin: opts.origin.clone(),
                    duration_ms: 0,
                    outcome: "rate_limited".to_string(),
                    cooldown_hit: true,
                })
                .await;
            let msg = format!(
                "⚠️ All eligible backends for `{}` (origin `{}`) are currently in cooldown or disallowed.",
                self.profile_name, opts.origin
            );
            if opts.send_final_reply_to_telegram {
                if let Some(ref tg) = self.tg {
                    let _ = tg
                        .send_message_in_thread(chat_id, &msg, true, reply_to, thread_id)
                        .await;
                }
            }
            return Ok(BackgroundJobRunResult {
                output: Some(msg),
                timed_out: false,
                cancelled: false,
                failed: true,
                empty_output: false,
                loop_detected: false,
                backend_id: preferred_backend.to_string(),
                tool_calls: 0,
                session: None,
                interrupt_cause: None,
            });
        }

        // A job's `--model` (or the chat's `/backend <id> <model>`) belongs to one backend only.
        let job_model_choice: Option<(String, String)> = match opts.job_id {
            Some(ref jid) => self
                .db
                .get_background_job(jid.clone())
                .await
                .ok()
                .flatten()
                .and_then(|row| row.model.map(|m| (row.backend_id, m))),
            None => None,
        };
        let chat_model_choice: Option<(String, String)> = if opts.job_id.is_some() {
            None
        } else {
            session_row
                .model_override
                .clone()
                .map(|m| (session_row.active_backend_id.clone(), m))
        };
        let model_choice = job_model_choice.or(chat_model_choice);

        for (idx, backend_id) in candidates.iter().enumerate() {
            let attempt_started = Instant::now();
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

            let effective_plan = resolve_effective_plan_for_turn(
                &self.config,
                &self.profile_name,
                &self.profile_cfg,
                backend_id,
                backend_cfg,
                opts.use_worker_permissions,
                None,
                None,
            )?;
            let claude_plan = crate::claude_perms::resolve_claude_plan_for_turn(
                &self.config,
                &self.profile_name,
                &self.profile_cfg,
                backend_id,
                backend_cfg,
                opts.use_worker_permissions,
                Some(workspace),
                None,
            )?;
            // Deliver the generated instruction bundle via `--append-system-prompt-file`
            // (workspace doc + fresh managed block + quick facts) unless the vendor CLI runs as
            // another OS user that cannot read tau's state dir.
            let claude_plan = match claude_plan {
                Some(mut cplan) if self.profile_cfg.run_as_user.is_none() => {
                    match crate::instructions::sync_claude_bundle(
                        &self.config,
                        &self.profile_name,
                        &self.profile_cfg,
                        cplan.instruction_doc_path.as_deref(),
                    ) {
                        Ok(path) => cplan.instruction_doc_path = Some(path),
                        Err(err) => warn!(
                            profile = %self.profile_name,
                            error = %err,
                            "failed to write Claude instruction bundle; using workspace doc"
                        ),
                    }
                    Some(cplan)
                }
                other => other,
            };
            let claude_auto_memory_dir = claude_plan
                .as_ref()
                .and_then(|p| p.effective_auto_memory_dir());
            let perms_hash = if let Some(ref cplan) = claude_plan {
                let _ = cplan.sync_settings_file()?;
                crate::selfcheck::compute_str_sha256_short(&cplan.settings_json)
            } else if let Some(ref aplan) = effective_plan {
                crate::selfcheck::compute_agy_plan_hash(aplan)
            } else {
                String::new()
            };
            let driver_name = crate::bugs::driver_name_for_backend(backend_cfg);
            let turn_model = crate::models::resolve_turn_model(
                &self.profile_cfg,
                backend_id,
                model_choice
                    .as_ref()
                    .map(|(b, m)| (b.as_str(), m.as_str())),
            );
            let effective_plan_mode = effective_plan
                .as_ref()
                .map(|p| p.mode)
                .or_else(|| claude_plan.as_ref().map(|p| p.mode));
            let orchestrator_enforce = !opts.use_worker_permissions
                && effective_plan_mode == Some(AgyPermissionMode::Orchestrator);

            let mut session_created_at = unix_now();
            let (mut handle, opened_fresh) = if let Some(ref existing) = opts.reuse_session {
                (existing.clone(), false)
            } else {
                let existing_vs = if opts.persist_session {
                    self.db
                        .get_vendor_session(opts.session_scope.clone(), chat_id, backend_id.clone())
                        .await?
                } else {
                    None
                };
                if let Some(ref evs) = existing_vs {
                    session_created_at = evs.created_at;
                }

                let resume_id = opts
                    .resume_vendor_session_id
                    .as_deref()
                    .filter(|sid| supports_warm_session_resume_id(backend_cfg, sid))
                    .or_else(|| {
                        existing_vs
                            .as_ref()
                            .map(|v| v.vendor_session_id.as_str())
                            .filter(|sid| supports_warm_session_resume_id(backend_cfg, sid))
                    });
                let mut env = self.config.build_child_env(&self.profile_cfg, backend_cfg)?;
                if let Some(ref jid) = opts.job_id {
                    env.insert(crate::jobs::JOB_ID_ENV.to_string(), jid.clone());
                }
                if let Some(ref m) = turn_model {
                    crate::models::apply_model_to_env(
                        &crate::models::state_dir(&self.config),
                        backend_cfg,
                        &mut env,
                        m,
                    );
                }
                if crate::instructions::InstructionChannel::of(backend_cfg)
                    == crate::instructions::InstructionChannel::CodexDeveloperInstructions
                {
                    match crate::instructions::sync_codex_bundle(
                        &self.config,
                        &self.profile_name,
                        &self.profile_cfg,
                    ) {
                        Ok(path) => {
                            env.insert(
                                crate::instructions::INSTRUCTION_BUNDLE_ENV.to_string(),
                                path.display().to_string(),
                            );
                        }
                        Err(err) => warn!(
                            profile = %self.profile_name,
                            error = %err,
                            "failed to write codex instruction bundle"
                        ),
                    }
                }
                let acp_args = effective_plan
                    .as_ref()
                    .map(|plan| plan.build_effective_args(&backend_cfg.args));
                let mode_override = if orchestrator_enforce {
                    // Prevent a shared backend's `acp_mode = "auto"` or `"accept-edits"` from
                    // bypassing orchestrator permission guardrails on interactive main chat.
                    Some("default".to_string())
                } else {
                    None
                };
                let overrides = SessionOverrides {
                    model: turn_model.clone(),
                    thought_level: session_row.effort_override.clone(),
                    mode: mode_override,
                    run_as_user: self.profile_cfg.run_as_user.clone(),
                    acp_args,
                    claude_plan,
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

                let opened = match backend
                    .open_session(&self.profile_name, workspace, resume_id, &overrides, &env)
                    .await
                {
                    Ok(o) => o,
                    Err(err) => {
                        let msg = err.to_string();
                        let lower = msg.to_ascii_lowercase();
                        let is_quota = lower.contains("429")
                            || lower.contains("resource_exhausted")
                            || lower.contains("quota")
                            || lower.contains("rate_limit")
                            || lower.contains("rate limit")
                            || lower.contains("usage limit");
                        if is_quota && opts.allow_failover && idx + 1 < candidates.len() {
                            let cooldown_secs = backend_cfg.cooldown_secs_on_rate_limit;
                            let _ = self
                                .db
                                .record_turn_metric(TurnMetricRow {
                                    id: 0,
                                    ts: unix_now(),
                                    profile: self.profile_name.clone(),
                                    backend: backend_id.clone(),
                                    origin: opts.origin.clone(),
                                    duration_ms: attempt_started.elapsed().as_millis() as u64,
                                    outcome: "rate_limited".to_string(),
                                    cooldown_hit: true,
                                })
                                .await;
                            let _ = self
                                .db
                                .set_backend_cooldown(
                                    backend_id.clone(),
                                    msg.clone(),
                                    cooldown_secs,
                                )
                                .await;
                            warn!(
                                from = %backend_id,
                                to = %candidates[idx + 1],
                                error = %msg,
                                "failing over to next backend after rate limit during open_session"
                            );
                            continue;
                        }
                        return Err(err);
                    }
                };
                let fresh = !opened.resumed;

                // P0-8: explicit notice on failed load; reject active_chat trigger unless allow_fresh=true
                if resume_id.is_some() && !opened.resumed {
                    if !opts.allow_fresh_on_load_fail {
                        anyhow::bail!(
                            "active_chat trigger aborted: previous session could not be restored and allow_fresh=false"
                        );
                    }
                    if opts.send_final_reply_to_telegram {
                        if let Some(ref tg) = self.tg {
                            let _ = tg
                                .send_message_in_thread(
                                    chat_id,
                                    "⚠️ Previous session could not be restored; started a fresh session.",
                                    false,
                                    None,
                                    thread_id,
                                )
                                .await;
                        }
                    }
                }

                let now = unix_now();
                if opts.persist_session {
                    self.live_sessions.lock().await.insert(
                        (opts.session_scope.clone(), chat_id, backend_id.clone()),
                        opened.clone(),
                    );
                    self.db
                        .upsert_vendor_session(VendorSessionRow {
                            profile_name: opts.session_scope.clone(),
                            chat_id,
                            backend_id: backend_id.clone(),
                            vendor_session_id: opened.vendor_session_id.clone(),
                            cwd: workspace.display().to_string(),
                            load_may_fail: false,
                            created_at: existing_vs.map(|v| v.created_at).unwrap_or(now),
                            last_used_at: now,
                        })
                        .await?;

                    // Layer 2: attach unsolicited idle observer for persistent interactive sessions.
                    self.ensure_idle_observer(
                        chat_id,
                        &opened,
                        &backend,
                        backend_id,
                        backend_cfg,
                        workspace,
                    )
                    .await;
                } else if let Some(ref jid) = opts.job_id {
                    if supports_warm_session_resume(backend_cfg, &opened) {
                        let _ = self
                            .db
                            .update_background_job_vendor_session(
                                jid.clone(),
                                opened.vendor_session_id.clone(),
                            )
                            .await;
                    }
                }

                (opened, fresh)
            };

            if opts
                .interrupt_flag
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst))
            {
                if opts.close_session_on_finish {
                    let _ = backend.close_session(&handle).await;
                }
                return Ok(BackgroundJobRunResult {
                    output: Some("🚫 Turn cancelled.".to_string()),
                    timed_out: false,
                    cancelled: true,
                    failed: false,
                    empty_output: false,
                    loop_detected: false,
                    backend_id: backend_id.clone(),
                    tool_calls: 0,
                    session: if opts.close_session_on_finish {
                        None
                    } else {
                        Some(handle)
                    },
                    interrupt_cause: Some(InterruptCause::UserCancel),
                });
            }

            let turn_id = self.turn_seq.fetch_add(1, Ordering::SeqCst);
            let turn_cancel_flag = opts
                .interrupt_flag
                .clone()
                .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            let turn_cancel_notify = opts
                .interrupt_notify
                .clone()
                .unwrap_or_else(|| Arc::new(Notify::new()));
            self.active_turns.lock().await.insert(
                opts.turn_key.clone(),
                ActiveTurnMeta {
                    chat_id,
                    turn_id,
                    session: handle.clone(),
                    backend_id: backend_id.clone(),
                    pending_perm_messages: Vec::new(),
                    interrupt_cause: None,
                    cancel_flag: Arc::clone(&turn_cancel_flag),
                    cancel_notify: Arc::clone(&turn_cancel_notify),
                    view_rx: None,
                },
            );

            let known_secrets = if opts.job_id.is_some() || opts.stream_to_telegram {
                collect_known_secrets(&self.config)
            } else {
                Vec::new()
            };

            let typing_handle = if opts.send_typing {
                self.tg.as_ref().map(|tg| {
                    let tg_typing = Arc::clone(tg);
                    tokio::spawn(async move {
                        loop {
                            tg_typing
                                .send_chat_action_in_thread(chat_id, "typing", thread_id)
                                .await;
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
            let use_draft_streaming = opts.is_private_chat
                && self
                    .profile_cfg
                    .telegram
                    .as_ref()
                    .map(|t| t.use_draft_streaming)
                    .unwrap_or(false);
            let draft_preview_mode = self
                .profile_cfg
                .telegram
                .as_ref()
                .map(|t| t.draft_preview_mode)
                .unwrap_or_default();
            let draft_id = turn_id.max(1);
            let placeholder_id: Arc<Mutex<Option<i64>>> = Arc::new(Mutex::new(None));

            let mut attempt_input = prompt_input.clone();
            if opened_fresh && opts.inject_fresh_job_context {
                // Zero-tool-call Cross-Model Handoff Capsule: preload MEMORY.md (<= 4 KiB),
                // STATE.md (<= 3 KiB), and last 4–6 cross-backend turns from memory.sqlite once
                // on turn 1 so /new, /model, /backend swaps, and cooldown fallbacks have instant
                // continuity while preserving prefix cache on subsequent turns.
                let turn_key_str = match &opts.turn_key {
                    TurnKey::Interactive(t) => match t.thread_id {
                        Some(tid) => format!("chat-{}:topic:{tid}", t.chat_id),
                        None => format!("chat-{}", t.chat_id),
                    },
                    TurnKey::Job(jid) => format!("job-{jid}"),
                };
                let recent_turns = if let Some(ref mem) = self.memory {
                    let mem_clone = Arc::clone(mem);
                    let prof = self.profile_name.clone();
                    let tkey = turn_key_str.clone();
                    tokio::task::spawn_blocking(move || {
                        mem_clone.recent_turns_for_key(&prof, &tkey, HANDOFF_RECENT_TURNS_LIMIT)
                    })
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let ws_for_handoff = workspace.to_path_buf();
                let cur_bid = backend_id.clone();
                let handoff_secrets = if known_secrets.is_empty() {
                    collect_known_secrets(&self.config)
                } else {
                    known_secrets.clone()
                };
                if let Some(handoff_block) = tokio::task::spawn_blocking(move || {
                    build_session_handoff_capsule(
                        &ws_for_handoff,
                        &recent_turns,
                        &cur_bid,
                        &handoff_secrets,
                    )
                })
                .await
                .ok()
                .flatten()
                {
                    attempt_input.text = format!("{handoff_block}\n\n{}", attempt_input.text);
                }

                let now_ctx = unix_now();
                if let Ok(ctx_rows) = self
                    .db
                    .list_session_context_jobs(self.profile_name.clone(), chat_id, now_ctx - 7_200, 6)
                    .await
                {
                    let bridged: HashSet<&str> = opts
                        .already_bridged_job_ids
                        .iter()
                        .map(String::as_str)
                        .collect();
                    let mut filtered = Vec::with_capacity(ctx_rows.len());
                    for row in ctx_rows {
                        if bridged.contains(row.job_id.as_str()) {
                            continue;
                        }
                        filtered.push(self.jobs.reconcile_row_if_gone(row).await);
                    }
                    if let Some(job_ctx_block) =
                        format_fresh_session_job_context(&filtered, now_ctx)
                    {
                        attempt_input.text = format!("{job_ctx_block}\n\n{}", attempt_input.text);
                    }
                }
            }
            if orchestrator_enforce && opened_fresh {
                let worker_mode = resolve_worker_managed_plan(
                    &self.config,
                    &self.profile_name,
                    &self.profile_cfg,
                    backend_id,
                    backend_cfg,
                    None,
                    None,
                )
                .ok()
                .flatten()
                .map(|wp| wp.mode)
                .or_else(|| {
                    crate::claude_perms::resolve_claude_worker_plan(
                        &self.config,
                        &self.profile_name,
                        &self.profile_cfg,
                        backend_id,
                        backend_cfg,
                        Some(workspace),
                        None,
                    )
                    .ok()
                    .flatten()
                    .map(|wp| wp.mode)
                });
                let note = format_orchestrator_session_note_for(
                    &self.profile_name,
                    worker_mode,
                    OrchestratorToolDialect::for_backend(backend_cfg),
                );
                attempt_input.text = format!("{note}\n\n{}", attempt_input.text);
                let mut selfcheck = crate::selfcheck::run_orchestrator_selfcheck_for_backend(
                    &self.config,
                    &self.profile_name,
                    &self.profile_cfg,
                    backend_id,
                    backend_cfg,
                );
                if let Some(f) = crate::selfcheck::check_memory_md_budget(workspace) {
                    selfcheck.push(f);
                }
                for f in &selfcheck {
                    warn!(
                        profile = %self.profile_name,
                        backend = %backend_id,
                        check = f.check,
                        detail = %f.detail,
                        "orchestrator startup self-check"
                    );
                }
                if let Some(block) = crate::selfcheck::format_selfcheck_session_warning(&selfcheck)
                {
                    attempt_input.text = format!("{block}\n\n{}", attempt_input.text);
                }
            }
            if idx > 0 {
                attempt_input.text = format!(
                    "[Fallback from {} due to quota cooldown; read STATE.md / daily note if needed]\n\n{}",
                    candidates[idx - 1],
                    attempt_input.text
                );
            } else if backend_id != preferred_backend {
                let reason = if self.is_backend_degraded(preferred_backend) {
                    "degraded startup selftest"
                } else {
                    "quota cooldown"
                };
                warn!(
                    profile = %self.profile_name,
                    requested = %preferred_backend,
                    actual = %backend_id,
                    reason,
                    "substituting fallback backend for unavailable preferred backend"
                );
                attempt_input.text = format!(
                    "[Fallback from {preferred_backend} to {backend_id} due to {reason}; read STATE.md / daily note if needed]\n\n{}",
                    attempt_input.text
                );
            }

            let timeout_secs = opts
                .timeout_secs_override
                .unwrap_or(self.profile_cfg.turn_timeout_secs)
                .max(1);
            let timeout_dur = Duration::from_secs(timeout_secs);
            let timeout_sleep = tokio::time::sleep(timeout_dur);
            tokio::pin!(timeout_sleep);

            // Triggers & HTTP delegate never relax approval policy via `/mode` override (P1-4)
            let policy = if opts.allow_mode_override {
                self.effective_policy(session_row)
            } else {
                self.profile_cfg.approval_policy
            };

            let mut tool_seen = false;
            let mut tool_calls: u32 = 0;
            let is_worker_turn = opts.job_id.is_some();
            let external_watchdog_enabled = backend_uses_external_loop_watchdog(backend_cfg);
            let already_pivoted = opts
                .watchdog_pivoted
                .as_ref()
                .is_some_and(|f| f.load(Ordering::SeqCst));
            let mut loop_watchdog = if is_worker_turn {
                TurnLoopWatchdog::new_worker(already_pivoted)
            } else {
                TurnLoopWatchdog::default()
            };
            let mut soft_pivot_pending = false;
            let mut last_observed_url: Option<String> = None;
            let mut watchdog_alert_handle: Option<tokio::task::JoinHandle<()>> = None;
            let mut rate_limited: Option<(u64, String)> = None;
            let mut final_output: Option<String> = None;
            let mut timed_out = false;
            let mut cancelled = false;
            let mut failed = false;
            let mut empty_output = false;
            let mut loop_detected = false;
            let mut final_interrupt_cause: Option<InterruptCause> = None;
            let mut interrupt_cancel_sent = false;
            let mut interrupt_cancel_handle: Option<tokio::task::JoinHandle<()>> = None;
            let mut prior_orchestrator_denials: Vec<DeniedToolCall> = Vec::new();
            let mut prior_policy_denials: Vec<DeniedToolCall> = Vec::new();
            let mut seen_denial_signatures: HashSet<String> = HashSet::new();
            let mut current_input = attempt_input;
            let mut denial_recoveries: u8 = 0;
            let mut plain_text_nudge_sent = false;
            let mut empty_after_tools_nudges: u8 = 0;
            let mut denial_coaching_sent = false;
            let mut transient_retries: usize = 0;
            let live_intent_enabled =
                opts.origin != "memory_flush" && opts.origin != "self_review";
            let eligible_live_intents = if live_intent_enabled {
                self.db
                    .list_eligible_standing_intents(self.profile_name.clone(), unix_now())
                    .await
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let mut seen_live_intent_ids: HashSet<String> = HashSet::new();
            if let Some(ref shared_ids) = opts.already_injected_intent_ids {
                seen_live_intent_ids.extend(shared_ids.lock().await.iter().cloned());
            }
            if opts.persist_session && opts.job_id.is_none() {
                seen_live_intent_ids.extend(
                    self.session_injected_intent_ids(&opts.session_scope, chat_id)
                        .await,
                );
            }
            let mut pending_live_intents: Vec<crate::db::StandingIntentRow> = Vec::new();
            let mut live_intent_followups: u8 = 0;
            let mut fallback_pre_live_intent_output: Option<String> = None;
            let interactive_retry_ladder = self.effective_retry_ladder();
            let allow_interactive_retry_ladder =
                opts.origin == "telegram" && opts.send_final_reply_to_telegram && opts.job_id.is_none();

            // Inner warm-session loop handling:
            // - Bounded silent recovery after distinct orchestrator/policy denials (up to 2 distinct
            //   orchestrator denials + 1 plain-text-only nudge; immediate anti-thrash stop on repeats),
            // - At most 1 warm-session summary nudge after empty interactive output with `tool_calls > 0`,
            // - Interactive transient outage countdown retry ladder (`RetryLadder`).
            loop {
                let (view_tx, view_rx) = watch::channel(TurnView::default());
                if let Some(meta) = self.active_turns.lock().await.get_mut(&opts.turn_key) {
                    meta.view_rx = Some(view_rx.clone());
                }
                let view_rx_watchdog = view_rx.clone();
                let job_progress_handle = opts.job_id.as_ref().map(|jid| {
                    let mut rx = view_rx.clone();
                    let jobs = Arc::clone(&self.jobs);
                    let job_id_owned = jid.clone();
                    let secrets = known_secrets.clone();
                    tokio::spawn(async move {
                        while rx.changed().await.is_ok() {
                            let snap = rx.borrow().clone();
                            if let Some(ref tool) = snap.active_tool {
                                jobs.record_job_tool_event(&job_id_owned, tool, &secrets)
                                    .await;
                            } else if !snap.text.trim().is_empty() {
                                jobs.record_job_assistant_progress(
                                    &job_id_owned,
                                    &snap.text,
                                    &secrets,
                                )
                                .await;
                            } else {
                                jobs.record_job_thinking(&job_id_owned).await;
                            }
                        }
                    })
                });
                let (control_tx, mut control_rx) = mpsc::unbounded_channel::<ControlEvent>();

                let stream_handle = if opts.stream_to_telegram {
                    self.tg.as_ref().map(|tg| {
                        let tg_stream = Arc::clone(tg);
                        let ph_stream = Arc::clone(&placeholder_id);
                        let stream_secrets = known_secrets.clone();
                        let stream_started = attempt_started;
                        tokio::spawn(async move {
                            let mut rx = view_rx;
                            let mut last_sent = String::new();
                            let mut last_edit = Instant::now() - edit_interval;
                            let mut draft_enabled = use_draft_streaming;
                            let mut progress_buf = InteractiveProgressBuffer::new();
                            while rx.changed().await.is_ok() {
                                let snap_now = rx.borrow().clone();
                                progress_buf.observe(&snap_now, unix_now(), &stream_secrets);
                                let elapsed = last_edit.elapsed();
                                if elapsed < edit_interval {
                                    tokio::time::sleep(edit_interval - elapsed).await;
                                }
                                let snap = rx.borrow().clone();
                                progress_buf.observe(&snap, unix_now(), &stream_secrets);
                                let Some(preview) = progress_buf.render_preview(
                                    &snap,
                                    stream_started.elapsed().as_secs(),
                                    draft_preview_mode,
                                ) else {
                                    continue;
                                };
                                if preview == last_sent {
                                    continue;
                                }
                                if draft_enabled {
                                    match tg_stream
                                        .send_message_draft(
                                            chat_id, draft_id, &preview, true, thread_id,
                                        )
                                        .await
                                    {
                                        Ok(()) => {
                                            last_sent = preview;
                                            last_edit = Instant::now();
                                            continue;
                                        }
                                        Err(err) => {
                                            debug!(
                                                chat_id,
                                                error = %err,
                                                "sendMessageDraft rejected; falling back to editMessageText"
                                            );
                                            draft_enabled = false;
                                        }
                                    }
                                }
                                let mut ph = ph_stream.lock().await;
                                if let Some(mid) = *ph {
                                    if tg_stream
                                        .edit_message_preview(chat_id, mid, &preview, true)
                                        .await
                                        .is_ok()
                                    {
                                        last_sent = preview;
                                        last_edit = Instant::now();
                                    }
                                } else if let Ok(sent) = tg_stream
                                    .send_message_in_thread(
                                        chat_id, &preview, true, reply_to, thread_id,
                                    )
                                    .await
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

                let backend_run = Arc::clone(&backend);
                let handle_run = handle.clone();
                let iter_input = current_input.clone();
                let prompt_task = tokio::spawn(async move {
                    backend_run
                        .prompt(&handle_run, iter_input, TurnSink { view_tx, control_tx })
                        .await
                });

                let mut orchestrator_denials: Vec<DeniedToolCall> = Vec::new();
                let mut policy_denials: Vec<DeniedToolCall> = Vec::new();
                let mut pending_denial_action: Option<DenialRecoveryAction> = None;
                let mut trigger_empty_after_tools_nudge = false;
                let mut pending_denial_coaching = false;
                let mut fatal_err_raw: Option<String> = None;

                loop {
                    let wait_interrupt = async {
                        if interrupt_cancel_sent {
                            std::future::pending::<()>().await;
                        }
                        match (&opts.interrupt_flag, &opts.interrupt_notify) {
                            (Some(flag), Some(notify)) => loop {
                                let fut = notify.notified();
                                tokio::pin!(fut);
                                fut.as_mut().enable();
                                if flag.load(Ordering::SeqCst) {
                                    return;
                                }
                                fut.await;
                                if flag.load(Ordering::SeqCst) {
                                    return;
                                }
                            },
                            _ => std::future::pending::<()>().await,
                        }
                    };
                    tokio::select! {
                        _ = wait_interrupt => {
                            interrupt_cancel_sent = true;
                            let runner_cancel = Arc::clone(self);
                            let key_cancel = opts.turn_key.clone();
                            interrupt_cancel_handle = Some(tokio::spawn(async move {
                                let _ = runner_cancel.cancel_turn_by_key(&key_cancel).await;
                            }));
                        }
                        _ = &mut timeout_sleep => {
                            warn!(
                                profile = %self.profile_name,
                                chat_id,
                                turn_id,
                                turn_key = ?opts.turn_key,
                                "turn exceeded turn_timeout_secs; cancelling strictly its own TurnKey"
                            );
                            let _ = self
                                .cancel_turn_by_key_with_cause(
                                    &opts.turn_key,
                                    InterruptCause::Timeout,
                                )
                                .await;
                            timed_out = true;
                            final_interrupt_cause = Some(InterruptCause::Timeout);
                            final_output = Some(format!(
                                "⏱ Turn timed out after {}s and was cancelled.",
                                timeout_secs
                            ));
                            break;
                        }
                        maybe_ev = control_rx.recv() => {
                            let Some(ev) = maybe_ev else {
                                break;
                            };
                            match ev {
                                ControlEvent::SessionIdObserved { session_id } => {
                                    let trimmed = session_id.trim();
                                    if !trimmed.is_empty()
                                        && !trimmed.starts_with("pending-")
                                        && handle.vendor_session_id != trimmed
                                    {
                                        let expected_vendor_id = handle.vendor_session_id.clone();
                                        let now_sid = unix_now();
                                        let persist_allowed = if opts.persist_session {
                                            let key = (
                                                opts.session_scope.clone(),
                                                chat_id,
                                                backend_id.clone(),
                                            );
                                            let mut live = self.live_sessions.lock().await;
                                            match live.get(&key) {
                                                Some(existing)
                                                    if existing.process_epoch
                                                        == handle.process_epoch
                                                        && existing.vendor_session_id
                                                            == expected_vendor_id =>
                                                {
                                                    let mut updated = handle.clone();
                                                    updated.vendor_session_id = trimmed.to_string();
                                                    updated.resumed = true;
                                                    live.insert(key, updated);
                                                    true
                                                }
                                                _ => false,
                                            }
                                        } else {
                                            false
                                        };
                                        handle.vendor_session_id = trimmed.to_string();
                                        handle.resumed = true;
                                        if let Some(meta) =
                                            self.active_turns.lock().await.get_mut(&opts.turn_key)
                                        {
                                            meta.session.vendor_session_id = trimmed.to_string();
                                            meta.session.resumed = true;
                                        }
                                        if persist_allowed {
                                            let _ = self
                                                .db
                                                .upsert_vendor_session(VendorSessionRow {
                                                    profile_name: opts.session_scope.clone(),
                                                    chat_id,
                                                    backend_id: backend_id.clone(),
                                                    vendor_session_id: trimmed.to_string(),
                                                    cwd: workspace.display().to_string(),
                                                    load_may_fail: false,
                                                    created_at: session_created_at,
                                                    last_used_at: now_sid,
                                                })
                                                .await;
                                        }
                                        if let Some(ref jid) = opts.job_id {
                                            if supports_warm_session_resume_id(backend_cfg, trimmed)
                                            {
                                                let _ = self
                                                    .db
                                                    .update_background_job_vendor_session(
                                                        jid.clone(),
                                                        trimmed.to_string(),
                                                    )
                                                    .await;
                                            }
                                        }
                                    }
                                }
                                ControlEvent::ToolActivitySeen => {
                                    tool_seen = true;
                                }
                                ControlEvent::ToolCallCounted => {
                                    tool_seen = true;
                                    tool_calls = tool_calls.saturating_add(1);
                                    if let Some(ref jid) = opts.job_id {
                                        let _ = self
                                            .db
                                            .update_background_job_progress_meta(
                                                jid.clone(),
                                                tool_calls,
                                                None,
                                            )
                                            .await;
                                    }
                                }
                                ControlEvent::ToolLabelObserved { label, signature } => {
                                    tool_seen = true;
                                    if let Some(url) =
                                        extract_url_from_tool_event(&label, signature.as_deref())
                                    {
                                        last_observed_url = Some(url);
                                    }
                                    if !eligible_live_intents.is_empty()
                                        && live_intent_followups
                                            < crate::memory::MAX_LIVE_INTENT_FOLLOWUPS_PER_TURN
                                        && pending_live_intents.len()
                                            < crate::memory::STANDING_INTENT_MAX_HITS
                                    {
                                        let tool_text = crate::memory::extract_tool_call_intent_text(
                                            &label,
                                            signature.as_deref(),
                                        );
                                        let hits = crate::memory::match_standing_intents_in_memory(
                                            &eligible_live_intents,
                                            &tool_text,
                                            &seen_live_intent_ids,
                                            true,
                                        );
                                        for hit in hits {
                                            if pending_live_intents.len()
                                                >= crate::memory::STANDING_INTENT_MAX_HITS
                                            {
                                                break;
                                            }
                                            if seen_live_intent_ids.insert(hit.id.clone()) {
                                                pending_live_intents.push(hit);
                                            }
                                        }
                                    }
                                    if let Some(ref jid) = opts.job_id {
                                        self.jobs
                                            .record_job_tool_event(jid, &label, &known_secrets)
                                            .await;
                                    }
                                    let text_len = view_rx_watchdog.borrow().text.len();
                                    if !external_watchdog_enabled {
                                        // browser_stream_json enforces its own in-process dead-spin fuse.
                                    } else if let Some(ref jid) = opts.job_id {
                                        if !soft_pivot_pending {
                                            if let Some(action) = loop_watchdog
                                                .observe_worker_tool_with_signature(
                                                    &label,
                                                    signature.as_deref(),
                                                    text_len,
                                                )
                                            {
                                                match action {
                                                    WatchdogAction::SoftPivot {
                                                        label: rep_label,
                                                        reason,
                                                    } => {
                                                        let can_warm_pivot =
                                                            supports_warm_session_resume(
                                                                backend_cfg,
                                                                &handle,
                                                            );
                                                        let claimed = can_warm_pivot
                                                            && opts
                                                                .watchdog_pivoted
                                                                .as_ref()
                                                                .map(|f| !f.swap(true, Ordering::SeqCst))
                                                                .unwrap_or(true);
                                                        if claimed {
                                                            soft_pivot_pending = true;
                                                            warn!(
                                                                profile = %self.profile_name,
                                                                job_id = %jid,
                                                                label = %rep_label,
                                                                reason = %reason,
                                                                "worker loop watchdog soft trigger; auto-steering onto distinct approach"
                                                            );
                                                            let pivot_msg = format!(
                                                                "Loop detected ({reason} on `{rep_label}`). Stop repeating this call; diagnose why it is not making progress and switch to a fundamentally different approach, or stop cleanly with [EXHAUSTED: <summary>]."
                                                            );
                                                            let _ = self
                                                                .jobs
                                                                .record_job_lifecycle_event(
                                                                    jid,
                                                                    &format!("loop pivot: {rep_label}"),
                                                                    &format!("watchdog pivot ({reason})"),
                                                                    &known_secrets,
                                                                )
                                                                .await;
                                                            let _ = self.jobs.steer_job(jid, &pivot_msg).await;
                                                        } else {
                                                            let abort_detail = if !can_warm_pivot {
                                                                format!(
                                                                    "watchdog abort on stateless backend ({reason})"
                                                                )
                                                            } else {
                                                                format!("watchdog abort ({reason})")
                                                            };
                                                            warn!(
                                                                profile = %self.profile_name,
                                                                job_id = %jid,
                                                                backend = %handle.backend_id,
                                                                can_warm_pivot,
                                                                label = %rep_label,
                                                                reason = %reason,
                                                                "worker loop watchdog hard trigger; aborting job (loop_detected)"
                                                            );
                                                            let _ = self
                                                                .jobs
                                                                .record_job_lifecycle_event(
                                                                    jid,
                                                                    "loop_detected (aborted)",
                                                                    &abort_detail,
                                                                    &known_secrets,
                                                                )
                                                                .await;
                                                            let _ = self
                                                                .cancel_turn_by_key_with_cause(
                                                                    &opts.turn_key,
                                                                    InterruptCause::LoopWatchdog,
                                                                )
                                                                .await;
                                                            loop_detected = true;
                                                            failed = true;
                                                            final_interrupt_cause =
                                                                Some(InterruptCause::LoopWatchdog);
                                                            let msg = if !can_warm_pivot {
                                                                let mut ctx = vec![format!(
                                                                    "tool_calls={tool_calls}"
                                                                )];
                                                                if let Some(ref url) =
                                                                    last_observed_url
                                                                {
                                                                    ctx.push(format!(
                                                                        "last_url={url}"
                                                                    ));
                                                                }
                                                                let mut m = format!(
                                                                    "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` (stateless backend `{}` cannot soft-pivot without dropping turn context; {}).",
                                                                    handle.backend_id,
                                                                    ctx.join(", ")
                                                                );
                                                                let partial = view_rx_watchdog
                                                                    .borrow()
                                                                    .text
                                                                    .trim()
                                                                    .to_string();
                                                                if !partial.is_empty() {
                                                                    let excerpt: String = partial
                                                                        .chars()
                                                                        .take(400)
                                                                        .collect();
                                                                    m.push_str(&format!(
                                                                        "
Partial output before abort: {excerpt}"
                                                                    ));
                                                                }
                                                                m
                                                            } else {
                                                                format!(
                                                                    "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                                )
                                                            };
                                                            final_output = Some(msg);
                                                            break;
                                                        }
                                                    }
                                                    WatchdogAction::HardAbort {
                                                        label: rep_label,
                                                        reason,
                                                    } => {
                                                        warn!(
                                                            profile = %self.profile_name,
                                                            job_id = %jid,
                                                            label = %rep_label,
                                                            reason = %reason,
                                                            "worker loop watchdog hard trigger; aborting job (loop_detected)"
                                                        );
                                                        let _ = self
                                                            .jobs
                                                            .record_job_lifecycle_event(
                                                                jid,
                                                                "loop_detected (aborted)",
                                                                &format!("watchdog abort ({reason})"),
                                                                &known_secrets,
                                                            )
                                                            .await;
                                                        let _ = self
                                                            .cancel_turn_by_key_with_cause(
                                                                &opts.turn_key,
                                                                InterruptCause::LoopWatchdog,
                                                            )
                                                            .await;
                                                        loop_detected = true;
                                                        failed = true;
                                                        final_interrupt_cause =
                                                            Some(InterruptCause::LoopWatchdog);
                                                        final_output = Some(format!(
                                                            "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                        ));
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    } else if let Some((rep_label, count)) = loop_watchdog
                                        .observe_tool_with_signature(
                                            &label,
                                            signature.as_deref(),
                                            text_len,
                                        )
                                    {
                                        warn!(
                                            profile = %self.profile_name,
                                            chat_id,
                                            turn_id,
                                            label = %rep_label,
                                            count,
                                            "ACP stuck-loop watchdog triggered on repeated tool call"
                                        );
                                        if let Some(ref tg) = self.tg {
                                            let tg_alert = Arc::clone(tg);
                                            let msg = format_loop_warning(&rep_label, count);
                                            watchdog_alert_handle = Some(tokio::spawn(async move {
                                                let _ = tg_alert
                                                    .send_message_in_thread(
                                                        chat_id, &msg, false, None, thread_id,
                                                    )
                                                    .await;
                                            }));
                                        }
                                    }
                                }
                                ControlEvent::HintDriftObserved { detail } => {
                                    let mut sig = crate::bugs::BugSignalInput::new(
                                        crate::bugs::SIGNAL_HINT_DRIFT,
                                        self.profile_name.clone(),
                                        backend_id.clone(),
                                        driver_name,
                                        detail.clone(),
                                        "clap_exit_2",
                                    );
                                    sig.perms_hash = perms_hash.clone();
                                    sig.evidence_ref = opts
                                        .job_id
                                        .as_deref()
                                        .map(|j| format!(".tau-jobs/{j}.md"))
                                        .unwrap_or_default();
                                    sig.excerpt = detail;
                                    let _ = crate::bugs::maybe_record_signal_for_config(
                                        &self.config,
                                        &self.db,
                                        sig,
                                    )
                                    .await;
                                }
                                ControlEvent::ToolDenied {
                                    tool_name,
                                    raw_input,
                                } => {
                                    tool_seen = true;
                                    let claimed_allowed = crate::bugs::is_claimed_allowed_denial(
                                        &tool_name,
                                        &raw_input,
                                        workspace,
                                        claude_auto_memory_dir.as_deref(),
                                    );
                                    let mut sig = crate::bugs::BugSignalInput::new(
                                        crate::bugs::SIGNAL_PERMISSION_DENIAL,
                                        self.profile_name.clone(),
                                        backend_id.clone(),
                                        driver_name,
                                        format!("Tool `{tool_name}` denied by vendor permission rules"),
                                        if claimed_allowed {
                                            "claimed_allowed_denial"
                                        } else {
                                            "vendor_settings_deny"
                                        },
                                    );
                                    sig.claimed_allowed = claimed_allowed;
                                    sig.perms_hash = perms_hash.clone();
                                    sig.evidence_ref = opts
                                        .job_id
                                        .as_deref()
                                        .map(|j| format!(".tau-jobs/{j}.md"))
                                        .unwrap_or_default();
                                    sig.excerpt = format!(
                                        "tool={tool_name} claimed_allowed={claimed_allowed} input={raw_input}"
                                    );
                                    let _ = crate::bugs::maybe_record_signal_for_config(
                                        &self.config,
                                        &self.db,
                                        sig,
                                    )
                                    .await;
                                    let signature = build_denied_call_signature(
                                        &tool_name,
                                        "",
                                        &raw_input,
                                        &[],
                                    );
                                    let _ = record_audit(
                                        &self.db,
                                        "auto",
                                        &self.profile_name,
                                        chat_id,
                                        &tool_name,
                                        "",
                                        &raw_input,
                                        "vendor_settings_deny",
                                        "policy",
                                    )
                                    .await;
                                    let denied = DeniedToolCall {
                                        title: tool_name.clone(),
                                        reason: format!(
                                            "`{tool_name}` denied by the generated permission rules"
                                        ),
                                        tool_name,
                                        signature,
                                    };
                                    if orchestrator_enforce {
                                        orchestrator_denials.push(denied);
                                    } else {
                                        policy_denials.push(denied);
                                    }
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
                                    if !eligible_live_intents.is_empty()
                                        && live_intent_followups
                                            < crate::memory::MAX_LIVE_INTENT_FOLLOWUPS_PER_TURN
                                        && pending_live_intents.len()
                                            < crate::memory::STANDING_INTENT_MAX_HITS
                                    {
                                        let perm_text =
                                            crate::memory::extract_permission_intent_text(
                                                &title,
                                                &raw_input,
                                                &locations,
                                            );
                                        let hits = crate::memory::match_standing_intents_in_memory(
                                            &eligible_live_intents,
                                            &perm_text,
                                            &seen_live_intent_ids,
                                            true,
                                        );
                                        for hit in hits {
                                            if pending_live_intents.len()
                                                >= crate::memory::STANDING_INTENT_MAX_HITS
                                            {
                                                break;
                                            }
                                            if seen_live_intent_ids.insert(hit.id.clone()) {
                                                pending_live_intents.push(hit);
                                            }
                                        }
                                    }
                                    if let Some(ref jid) = opts.job_id {
                                        let detail = if !title.trim().is_empty() {
                                            title.as_str()
                                        } else {
                                            tool_name.as_str()
                                        };
                                        let msg = format!("awaiting approval: {detail}");
                                        self.jobs
                                            .record_job_lifecycle_event(
                                                jid,
                                                &msg,
                                                &msg,
                                                &known_secrets,
                                            )
                                            .await;
                                    }
                                    let text_len = view_rx_watchdog.borrow().text.len();
                                    if !external_watchdog_enabled {
                                        // browser_stream_json enforces its own in-process dead-spin fuse.
                                    } else if let Some(ref jid) = opts.job_id {
                                        if !soft_pivot_pending {
                                            if let Some(action) = loop_watchdog
                                                .observe_worker_approval(
                                                    &tool_name,
                                                    &title,
                                                    &raw_input,
                                                    text_len,
                                                )
                                            {
                                                match action {
                                                    WatchdogAction::SoftPivot {
                                                        label: rep_label,
                                                        reason,
                                                    } => {
                                                        let can_warm_pivot =
                                                            supports_warm_session_resume(
                                                                backend_cfg,
                                                                &handle,
                                                            );
                                                        let claimed = can_warm_pivot
                                                            && opts
                                                                .watchdog_pivoted
                                                                .as_ref()
                                                                .map(|f| !f.swap(true, Ordering::SeqCst))
                                                                .unwrap_or(true);
                                                        if claimed {
                                                            soft_pivot_pending = true;
                                                            warn!(
                                                                profile = %self.profile_name,
                                                                job_id = %jid,
                                                                label = %rep_label,
                                                                reason = %reason,
                                                                "worker loop watchdog soft trigger on approval; auto-steering"
                                                            );
                                                            let pivot_msg = format!(
                                                                "Loop detected ({reason} on `{rep_label}`). Stop repeating this approval-gated action; switch to a fundamentally different approach, or stop cleanly with [EXHAUSTED: <summary>]."
                                                            );
                                                            let _ = self.jobs.steer_job(jid, &pivot_msg).await;
                                                        } else {
                                                            warn!(
                                                                profile = %self.profile_name,
                                                                job_id = %jid,
                                                                backend = %handle.backend_id,
                                                                can_warm_pivot,
                                                                label = %rep_label,
                                                                reason = %reason,
                                                                "worker loop watchdog hard trigger on approval; aborting job (loop_detected)"
                                                            );
                                                            let _ = self
                                                                .cancel_turn_by_key_with_cause(
                                                                    &opts.turn_key,
                                                                    InterruptCause::LoopWatchdog,
                                                                )
                                                                .await;
                                                            loop_detected = true;
                                                            failed = true;
                                                            final_interrupt_cause =
                                                                Some(InterruptCause::LoopWatchdog);
                                                            let msg = if !can_warm_pivot {
                                                                format!(
                                                                    "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` (stateless backend `{}` cannot soft-pivot without dropping turn context; tool_calls={tool_calls}).",
                                                                    handle.backend_id
                                                                )
                                                            } else {
                                                                format!(
                                                                    "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                                )
                                                            };
                                                            final_output = Some(msg);
                                                            break;
                                                        }
                                                    }
                                                    WatchdogAction::HardAbort {
                                                        label: rep_label,
                                                        reason,
                                                    } => {
                                                        warn!(
                                                            profile = %self.profile_name,
                                                            job_id = %jid,
                                                            label = %rep_label,
                                                            reason = %reason,
                                                            "worker loop watchdog hard trigger on approval; aborting job (loop_detected)"
                                                        );
                                                        let _ = self
                                                            .cancel_turn_by_key_with_cause(
                                                                &opts.turn_key,
                                                                InterruptCause::LoopWatchdog,
                                                            )
                                                            .await;
                                                        loop_detected = true;
                                                        failed = true;
                                                        final_interrupt_cause =
                                                            Some(InterruptCause::LoopWatchdog);
                                                        final_output = Some(format!(
                                                            "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                        ));
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    } else if let Some((rep_label, count)) = loop_watchdog
                                        .observe_approval(&tool_name, &title, &raw_input, text_len)
                                    {
                                        warn!(
                                            profile = %self.profile_name,
                                            chat_id,
                                            turn_id,
                                            label = %rep_label,
                                            count,
                                            "ACP stuck-loop watchdog triggered on repeated approval request"
                                        );
                                        if let Some(ref tg) = self.tg {
                                            let tg_alert = Arc::clone(tg);
                                            let msg = format_loop_warning(&rep_label, count);
                                            watchdog_alert_handle = Some(tokio::spawn(async move {
                                                let _ = tg_alert
                                                    .send_message_in_thread(
                                                        chat_id, &msg, false, None, thread_id,
                                                    )
                                                    .await;
                                            }));
                                        }
                                    }
                                    let perm_tool_for_sig = tool_name.clone();
                                    let perm_input_for_sig = raw_input.clone();
                                    match self
                                        .handle_permission_request(
                                            chat_id,
                                            reply_to,
                                            turn_id,
                                            Some(&opts.turn_key),
                                            opts.job_id.as_deref(),
                                            policy,
                                            orchestrator_enforce,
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
                                        .await
                                    {
                                        PermissionHandlingOutcome::OrchestratorDenied(denied) => {
                                            let claimed_allowed =
                                                crate::bugs::is_claimed_allowed_denial(
                                                    &perm_tool_for_sig,
                                                    &perm_input_for_sig,
                                                    workspace,
                                                    claude_auto_memory_dir.as_deref(),
                                                );
                                            let mut sig = crate::bugs::BugSignalInput::new(
                                                crate::bugs::SIGNAL_PERMISSION_DENIAL,
                                                self.profile_name.clone(),
                                                backend_id.clone(),
                                                driver_name,
                                                format!(
                                                    "Tool `{perm_tool_for_sig}` denied in orchestrator mode"
                                                ),
                                                if claimed_allowed {
                                                    "claimed_allowed_denial"
                                                } else {
                                                    "orchestrator_policy_deny"
                                                },
                                            );
                                            sig.claimed_allowed = claimed_allowed;
                                            sig.perms_hash = perms_hash.clone();
                                            sig.evidence_ref = opts
                                                .job_id
                                                .as_deref()
                                                .map(|j| format!(".tau-jobs/{j}.md"))
                                                .unwrap_or_default();
                                            sig.excerpt = denied.reason.clone();
                                            let _ = crate::bugs::maybe_record_signal_for_config(
                                                &self.config,
                                                &self.db,
                                                sig,
                                            )
                                            .await;
                                            orchestrator_denials.push(denied);
                                        }
                                        PermissionHandlingOutcome::PolicyDenied(denied) => {
                                            let claimed_allowed =
                                                crate::bugs::is_claimed_allowed_denial(
                                                    &perm_tool_for_sig,
                                                    &perm_input_for_sig,
                                                    workspace,
                                                    claude_auto_memory_dir.as_deref(),
                                                );
                                            let mut sig = crate::bugs::BugSignalInput::new(
                                                crate::bugs::SIGNAL_PERMISSION_DENIAL,
                                                self.profile_name.clone(),
                                                backend_id.clone(),
                                                driver_name,
                                                format!(
                                                    "Tool `{perm_tool_for_sig}` denied by permission policy"
                                                ),
                                                if claimed_allowed {
                                                    "claimed_allowed_denial"
                                                } else {
                                                    "policy_deny"
                                                },
                                            );
                                            sig.claimed_allowed = claimed_allowed;
                                            sig.perms_hash = perms_hash.clone();
                                            sig.evidence_ref = opts
                                                .job_id
                                                .as_deref()
                                                .map(|j| format!(".tau-jobs/{j}.md"))
                                                .unwrap_or_default();
                                            sig.excerpt = denied.reason.clone();
                                            let _ = crate::bugs::maybe_record_signal_for_config(
                                                &self.config,
                                                &self.db,
                                                sig,
                                            )
                                            .await;
                                            policy_denials.push(denied);
                                        }
                                        PermissionHandlingOutcome::OrchestratorAllowed
                                        | PermissionHandlingOutcome::PolicyHandled => {}
                                    }
                                }
                                ControlEvent::TurnComplete {
                                    final_text,
                                    stop_reason,
                                    ..
                                } => {
                                    let recorded_cause = self
                                        .active_turns
                                        .lock()
                                        .await
                                        .get(&opts.turn_key)
                                        .and_then(|m| m.interrupt_cause);
                                    let effective_cause = recorded_cause.or(
                                        interrupt_cancel_sent.then_some(InterruptCause::UserCancel),
                                    );
                                    let user_cancelled = effective_cause.is_some();

                                    if !user_cancelled && stop_reason != StopReason::Cancelled {
                                        if let Some((parsed_secs, summary)) =
                                            detect_plain_text_rate_limit(&final_text)
                                        {
                                            let secs = parsed_secs
                                                .unwrap_or(backend_cfg.cooldown_secs_on_rate_limit);
                                            warn!(
                                                profile = %self.profile_name,
                                                backend = %backend_id,
                                                cooldown_secs = secs,
                                                banner = %summary,
                                                "detected plain-text usage/rate-limit banner on TurnComplete; triggering cooldown/failover"
                                            );
                                            rate_limited = Some((secs, summary));
                                            break;
                                        }
                                    }

                                    if final_text.trim().is_empty() {
                                        if let Some(cause) = effective_cause {
                                            cancelled = true;
                                            final_interrupt_cause = Some(cause);
                                            final_output = if cause.is_user_steer() {
                                                None
                                            } else {
                                                Some(cause.cancel_notice().to_string())
                                            };
                                        } else if !orchestrator_denials.is_empty()
                                            || !policy_denials.is_empty()
                                        {
                                            let is_orch = !orchestrator_denials.is_empty();
                                            let active_denials = if is_orch {
                                                &orchestrator_denials
                                            } else {
                                                &policy_denials
                                            };
                                            let action = decide_denial_recovery_action(
                                                is_orch,
                                                denial_recoveries,
                                                plain_text_nudge_sent,
                                                active_denials,
                                                &mut seen_denial_signatures,
                                            );
                                            match action {
                                                DenialRecoveryAction::RetryWithTools
                                                | DenialRecoveryAction::PlainTextOnlyNudge => {
                                                    pending_denial_action = Some(action);
                                                }
                                                DenialRecoveryAction::FallbackNotice => {
                                                    let pairs: Vec<(String, String)> =
                                                        active_denials
                                                            .iter()
                                                            .map(|d| {
                                                                (
                                                                    d.tool_name.clone(),
                                                                    d.title.clone(),
                                                                )
                                                            })
                                                            .collect();
                                                    let denial_sigs =
                                                        redacted_denial_signatures(active_denials);
                                                    warn!(
                                                        profile = %self.profile_name,
                                                        chat_id,
                                                        turn_id,
                                                        denial_recoveries,
                                                        plain_text_nudge_sent,
                                                        orchestrator = is_orch,
                                                        denials = ?denial_sigs,
                                                        stop_reason = ?stop_reason,
                                                        "turn ended with empty text after permission denial recovery exhausted; sending actionable notice"
                                                    );
                                                    final_output = Some(if is_orch {
                                                        format_orchestrator_empty_turn_notice(
                                                            &self.profile_name,
                                                            &pairs,
                                                        )
                                                    } else {
                                                        format_policy_denial_empty_turn_notice(
                                                            &pairs,
                                                        )
                                                    });
                                                }
                                            }
                                        } else if !prior_orchestrator_denials.is_empty() {
                                            let pairs: Vec<(String, String)> =
                                                prior_orchestrator_denials
                                                    .iter()
                                                    .map(|d| (d.tool_name.clone(), d.title.clone()))
                                                    .collect();
                                            let denial_sigs = redacted_denial_signatures(
                                                &prior_orchestrator_denials,
                                            );
                                            warn!(
                                                profile = %self.profile_name,
                                                chat_id,
                                                turn_id,
                                                denial_recoveries,
                                                plain_text_nudge_sent,
                                                denials = ?denial_sigs,
                                                stop_reason = ?stop_reason,
                                                "turn ended with empty text after orchestrator permission denial; sending actionable notice"
                                            );
                                            final_output = Some(
                                                format_orchestrator_empty_turn_notice(
                                                    &self.profile_name,
                                                    &pairs,
                                                ),
                                            );
                                        } else if !prior_policy_denials.is_empty() {
                                            let pairs: Vec<(String, String)> = prior_policy_denials
                                                .iter()
                                                .map(|d| (d.tool_name.clone(), d.title.clone()))
                                                .collect();
                                            let denial_sigs =
                                                redacted_denial_signatures(&prior_policy_denials);
                                            warn!(
                                                profile = %self.profile_name,
                                                chat_id,
                                                turn_id,
                                                denial_recoveries,
                                                denials = ?denial_sigs,
                                                stop_reason = ?stop_reason,
                                                "turn ended with empty text after policy permission denial; sending actionable notice"
                                            );
                                            final_output =
                                                Some(format_policy_denial_empty_turn_notice(&pairs));
                                        } else if stop_reason == StopReason::Cancelled {
                                            cancelled = true;
                                            final_output = Some("🚫 Turn cancelled.".to_string());
                                        } else if empty_after_tools_nudges == 0
                                            && tool_calls > 0
                                            && opts.job_id.is_none()
                                            && backend_cfg.kind == BackendKind::Acp
                                        {
                                            trigger_empty_after_tools_nudge = true;
                                        } else {
                                            warn!(
                                                profile = %self.profile_name,
                                                chat_id,
                                                turn_id,
                                                job_id = ?opts.job_id,
                                                stop_reason = ?stop_reason,
                                                tool_calls,
                                                "ACP TurnComplete returned empty text with non-cancelled stop_reason"
                                            );
                                            empty_output = true;
                                            final_output = Some("(no text response)".to_string());
                                        }
                                    } else {
                                        if let Some(cause) = effective_cause {
                                            final_interrupt_cause = Some(cause);
                                            if cause.is_user_steer()
                                                || stop_reason == StopReason::Cancelled
                                            {
                                                cancelled = true;
                                            }
                                        } else if stop_reason == StopReason::Cancelled
                                            && orchestrator_denials.is_empty()
                                            && prior_orchestrator_denials.is_empty()
                                        {
                                            cancelled = true;
                                        } else if !denial_coaching_sent
                                            && !orchestrator_denials.is_empty()
                                            && looks_like_capability_dead_end(&final_text)
                                        {
                                            pending_denial_coaching = true;
                                        }
                                        final_output = Some(final_text);
                                    }
                                    break;
                                }
                                ControlEvent::RateLimited {
                                    retry_after_secs,
                                    message,
                                } => {
                                    let secs = retry_after_secs
                                        .unwrap_or(backend_cfg.cooldown_secs_on_rate_limit);
                                    rate_limited = Some((secs, message));
                                    break;
                                }
                                ControlEvent::FatalError { message } => {
                                    if interrupt_cancel_sent {
                                        cancelled = true;
                                        let recorded_cause = self
                                            .active_turns
                                            .lock()
                                            .await
                                            .get(&opts.turn_key)
                                            .and_then(|m| m.interrupt_cause);
                                        let effective_cause =
                                            recorded_cause.unwrap_or(InterruptCause::UserCancel);
                                        final_interrupt_cause = Some(effective_cause);
                                        final_output = if effective_cause.is_user_steer() {
                                            None
                                        } else {
                                            Some(effective_cause.cancel_notice().to_string())
                                        };
                                        break;
                                    }
                                    failed = true;
                                    fatal_err_raw = Some(message.clone());
                                    final_output = Some(crate::retry::gloss_vendor_error(
                                        backend_id, &message,
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                }

                let prompt_res = prompt_task.await;
                if let Some(h) = stream_handle {
                    h.abort();
                }
                if let Some(h) = job_progress_handle {
                    h.abort();
                }

                if let Some(action) = pending_denial_action {
                    if !cancelled
                        && !timed_out
                        && !interrupt_cancel_sent
                        && rate_limited.is_none()
                    {
                        let is_orch = !orchestrator_denials.is_empty();
                        let active_denials = if is_orch {
                            &orchestrator_denials
                        } else {
                            &policy_denials
                        };
                        let denial_sigs = redacted_denial_signatures(active_denials);
                        let recovery_prompt = match action {
                            DenialRecoveryAction::RetryWithTools => {
                                denial_recoveries = denial_recoveries.saturating_add(1);
                                info!(
                                    profile = %self.profile_name,
                                    chat_id,
                                    turn_id,
                                    orchestrator = is_orch,
                                    attempt = denial_recoveries,
                                    denials = ?denial_sigs,
                                    "empty turn after permission denial; sending bounded automatic silent recovery follow-up on warm ACP session"
                                );
                                format_permission_denial_recovery_prompt(
                                    &self.profile_name,
                                    is_orch,
                                    active_denials,
                                    OrchestratorToolDialect::for_backend(backend_cfg),
                                )
                            }
                            DenialRecoveryAction::PlainTextOnlyNudge => {
                                plain_text_nudge_sent = true;
                                info!(
                                    profile = %self.profile_name,
                                    chat_id,
                                    turn_id,
                                    denial_recoveries,
                                    denials = ?denial_sigs,
                                    "denial tool-retry budget exhausted or repeated signature detected; sending 1-shot plain-text-only recovery nudge"
                                );
                                format_permission_denial_plain_text_nudge(
                                    &self.profile_name,
                                    active_denials,
                                )
                            }
                            DenialRecoveryAction::FallbackNotice => unreachable!(),
                        };
                        if is_orch {
                            prior_orchestrator_denials = orchestrator_denials;
                        } else {
                            prior_policy_denials = policy_denials;
                        }
                        current_input = PromptInput {
                            text: recovery_prompt,
                            attachments: Vec::new(),
                        };
                        continue;
                    }
                }

                if pending_denial_coaching
                    && !cancelled
                    && !timed_out
                    && !interrupt_cancel_sent
                    && rate_limited.is_none()
                {
                    denial_coaching_sent = true;
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        turn_id,
                        denials = ?redacted_denial_signatures(&orchestrator_denials),
                        "orchestrator reply reported a dead end after a denied tool call; sending 1-shot delegation coaching follow-up"
                    );
                    let coaching = format_orchestrator_denial_coaching_prompt(
                        &self.profile_name,
                        &orchestrator_denials,
                    );
                    prior_orchestrator_denials = orchestrator_denials;
                    current_input = PromptInput {
                        text: coaching,
                        attachments: Vec::new(),
                    };
                    continue;
                }

                if trigger_empty_after_tools_nudge
                    && empty_after_tools_nudges == 0
                    && !cancelled
                    && !timed_out
                    && !interrupt_cancel_sent
                    && rate_limited.is_none()
                {
                    empty_after_tools_nudges += 1;
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        turn_id,
                        tool_calls,
                        "interactive turn ended with empty text after tool calls; sending 1-shot warm summary nudge"
                    );
                    current_input = PromptInput {
                        text: crate::retry::build_empty_after_tools_nudge(tool_calls),
                        attachments: Vec::new(),
                    };
                    continue;
                }

                // 0-LLM "Live Thoughts Lite": if streaming tool calls matched a NEW active
                // standing intent not already injected at turn start or earlier in this session,
                // run at most ONE clean warm-session `<live_intent>` follow-up (or stage it for
                // the next turn on stateless backends like `codex_jsonl`).
                if !pending_live_intents.is_empty()
                    && live_intent_followups < crate::memory::MAX_LIVE_INTENT_FOLLOWUPS_PER_TURN
                    && !cancelled
                    && !timed_out
                    && !failed
                    && !interrupt_cancel_sent
                    && rate_limited.is_none()
                    && final_output
                        .as_deref()
                        .is_some_and(|t| !t.trim().is_empty() && !is_no_reply(t))
                {
                    let matched_rows = std::mem::take(&mut pending_live_intents);
                    if let Some((live_block, included_ids)) =
                        crate::memory::format_live_intent_block(&matched_rows)
                    {
                        let _ = self
                            .db
                            .record_standing_intent_fires(included_ids.clone(), unix_now())
                            .await;
                        if let Some(ref shared_ids) = opts.already_injected_intent_ids {
                            let mut guard = shared_ids.lock().await;
                            for id in &included_ids {
                                guard.insert(id.clone());
                            }
                        }
                        if opts.persist_session && opts.job_id.is_none() {
                            self.record_session_injected_intents(
                                &opts.session_scope,
                                chat_id,
                                &included_ids,
                            )
                            .await;
                        }
                        if supports_warm_live_intent_followup(backend_cfg, &handle) {
                            live_intent_followups = live_intent_followups.saturating_add(1);
                            info!(
                                profile = %self.profile_name,
                                chat_id,
                                turn_id,
                                backend = %backend_id,
                                intents = ?included_ids,
                                "mid-turn tool activity matched standing intent(s); sending bounded 1-shot warm-session <live_intent> follow-up"
                            );
                            fallback_pre_live_intent_output = final_output.take();
                            current_input = PromptInput {
                                text: format_live_intent_followup_prompt(&live_block),
                                attachments: Vec::new(),
                            };
                            continue;
                        } else if opts.persist_session && opts.job_id.is_none() {
                            info!(
                                profile = %self.profile_name,
                                chat_id,
                                turn_id,
                                backend = %backend_id,
                                intents = ?included_ids,
                                "mid-turn tool activity matched standing intent(s) on stateless backend; queuing <live_intent> for next turn"
                            );
                            self.queue_next_turn_live_intents(
                                &opts.session_scope,
                                chat_id,
                                matched_rows,
                            )
                            .await;
                        }
                    }
                }

                if final_output.is_none() && !cancelled && !timed_out && rate_limited.is_none() {
                    if let Ok(Err(err)) = prompt_res {
                        if interrupt_cancel_sent {
                            cancelled = true;
                            let recorded_cause = self
                                .active_turns
                                .lock()
                                .await
                                .get(&opts.turn_key)
                                .and_then(|m| m.interrupt_cause);
                            let effective_cause =
                                recorded_cause.unwrap_or(InterruptCause::UserCancel);
                            final_interrupt_cause = Some(effective_cause);
                            final_output = if effective_cause.is_user_steer() {
                                None
                            } else {
                                Some(effective_cause.cancel_notice().to_string())
                            };
                        } else {
                            let raw = err.to_string();
                            failed = true;
                            fatal_err_raw = Some(raw.clone());
                            final_output = Some(crate::retry::gloss_vendor_error(backend_id, &raw));
                        }
                    }
                }

                // If the optional 1-shot `<live_intent>` follow-up failed or returned empty
                // without being cancelled/timed out, preserve the clean sub-turn-1 reply.
                if (failed || empty_output || final_output.is_none())
                    && !cancelled
                    && !timed_out
                    && !interrupt_cancel_sent
                    && rate_limited.is_none()
                {
                    if let Some(prev) = fallback_pre_live_intent_output.take() {
                        warn!(
                            profile = %self.profile_name,
                            chat_id,
                            turn_id,
                            backend = %backend_id,
                            "warm <live_intent> follow-up did not yield a reply; preserving pre-followup response"
                        );
                        failed = false;
                        empty_output = false;
                        fatal_err_raw = None;
                        final_output = Some(prev);
                    }
                }

                // Unified interactive transient outage retry countdown (`RetryLadder`):
                // retries transient 5xx/network outages (or short rate limits when no fallback
                // backend is available) with a `/cancel`-abortable countdown and warm-session
                // continuation if tools had already started.
                if allow_interactive_retry_ladder
                    && !cancelled
                    && !timed_out
                    && !interrupt_cancel_sent
                {
                    let has_fallback_backend =
                        !tool_seen && opts.allow_failover && idx + 1 < candidates.len();
                    let transient_reason: Option<(String, Option<u64>)> =
                        if let Some((rl_secs, ref rl_msg)) = rate_limited {
                            if !has_fallback_backend
                                && rl_secs <= crate::retry::MAX_HONORED_RETRY_AFTER_SECS
                            {
                                Some((rl_msg.clone(), Some(rl_secs)))
                            } else {
                                None
                            }
                        } else if let Some(ref raw_err) = fatal_err_raw {
                            if crate::retry::is_transient_error(raw_err) {
                                Some((
                                    raw_err.clone(),
                                    crate::retry::extract_retry_after_secs(raw_err),
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                    if let Some((reason, retry_after_hint)) = transient_reason {
                        if let Some(delay) = interactive_retry_ladder
                            .delay_for_attempt(transient_retries, retry_after_hint)
                        {
                            transient_retries += 1;
                            let max_r = interactive_retry_ladder.max_attempts();
                            let wait_secs = delay.as_secs().max(1);
                            warn!(
                                profile = %self.profile_name,
                                backend = %backend_id,
                                chat_id,
                                attempt = transient_retries,
                                max_attempts = max_r,
                                delay_ms = delay.as_millis() as u64,
                                tool_seen,
                                reason = %reason,
                                "transient interactive backend outage; starting retry countdown"
                            );
                            if let Some(ref tg) = self.tg {
                                let countdown_msg = format!(
                                    "⏳ `{backend_id}` temporarily unavailable — retrying in {wait_secs}s (attempt {transient_retries}/{max_r}). Send /cancel to abort."
                                );
                                let mut ph = placeholder_id.lock().await;
                                if let Some(mid) = *ph {
                                    let _ = tg
                                        .edit_message_preview(chat_id, mid, &countdown_msg, true)
                                        .await;
                                } else if let Ok(sent) = tg
                                    .send_message_in_thread(
                                        chat_id,
                                        &countdown_msg,
                                        true,
                                        reply_to,
                                        thread_id,
                                    )
                                    .await
                                {
                                    *ph = Some(sent.message_id);
                                }
                            }

                            let completed_sleep = crate::retry::sleep_with_cancel(
                                delay,
                                Some(&turn_cancel_flag),
                                Some(&turn_cancel_notify),
                                None,
                            )
                            .await;
                            if !completed_sleep {
                                let recorded_cause = self
                                    .active_turns
                                    .lock()
                                    .await
                                    .get(&opts.turn_key)
                                    .and_then(|m| m.interrupt_cause)
                                    .unwrap_or(InterruptCause::UserCancel);
                                cancelled = true;
                                failed = false;
                                rate_limited = None;
                                final_interrupt_cause = Some(recorded_cause);
                                final_output = if recorded_cause.is_user_steer() {
                                    None
                                } else {
                                    Some(recorded_cause.cancel_notice().to_string())
                                };
                                break;
                            }

                            // Reset per-attempt failure markers and retry safely.
                            failed = false;
                            rate_limited = None;
                            final_output = None;
                            empty_output = false;
                            if tool_seen {
                                current_input = PromptInput {
                                    text: crate::retry::build_transient_continue_prompt(),
                                    attachments: Vec::new(),
                                };
                            }
                            continue;
                        }
                    }
                }
                break;
            }

            if let Some(cancel_h) = interrupt_cancel_handle {
                let _ = tokio::time::timeout(Duration::from_secs(2), cancel_h).await;
            }
            if let Some(alert_h) = watchdog_alert_handle {
                let _ = tokio::time::timeout(Duration::from_secs(2), alert_h).await;
            }
            if let Some(h) = typing_handle {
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

            let attempt_duration_ms = attempt_started.elapsed().as_millis() as u64;

            if let Some((cooldown_secs, rl_msg)) = rate_limited {
                let _ = self
                    .db
                    .record_turn_metric(TurnMetricRow {
                        id: 0,
                        ts: unix_now(),
                        profile: self.profile_name.clone(),
                        backend: backend_id.clone(),
                        origin: opts.origin.clone(),
                        duration_ms: attempt_duration_ms,
                        outcome: "rate_limited".to_string(),
                        cooldown_hit: true,
                    })
                    .await;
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
                            let failover_notice = format!(
                                "⚠️ `{backend_id}` hit quota limit; failing over to `{next_bid}`."
                            );
                            let ph_id = *placeholder_id.lock().await;
                            if let Some(mid) = ph_id {
                                let _ = tg
                                    .edit_message(chat_id, mid, &failover_notice, true, false)
                                    .await;
                            } else {
                                let _ = tg
                                    .send_message_in_thread(
                                        chat_id,
                                        &failover_notice,
                                        true,
                                        None,
                                        thread_id,
                                    )
                                    .await;
                            }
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
                        let req = crate::outbox::OutboxEnqueueRequest::immediate(
                            self.profile_name.clone(),
                            chat_id,
                            thread_id,
                            "interactive",
                            notice.clone(),
                        )
                        .with_reply_and_edit(reply_to, ph_id);
                        let _ = crate::outbox::deliver_or_enqueue(&self.db, Some(tg), req).await?;
                    }
                }
                return Ok(BackgroundJobRunResult {
                    output: Some(notice),
                    timed_out: false,
                    cancelled: false,
                    failed: true,
                    empty_output: false,
                    loop_detected: false,
                    backend_id: backend_id.clone(),
                    tool_calls,
                    session: if opts.close_session_on_finish {
                        None
                    } else {
                        Some(handle)
                    },
                    interrupt_cause: final_interrupt_cause,
                });
            }

            let outcome = if timed_out {
                "timeout"
            } else if cancelled {
                "cancelled"
            } else if failed {
                "error"
            } else {
                "ok"
            };
            let _ = self
                .db
                .record_turn_metric(TurnMetricRow {
                    id: 0,
                    ts: unix_now(),
                    profile: self.profile_name.clone(),
                    backend: backend_id.clone(),
                    origin: opts.origin.clone(),
                    duration_ms: attempt_duration_ms,
                    outcome: outcome.to_string(),
                    cooldown_hit: false,
                })
                .await;

            // Strip any echoed runtime envelope tags (`<session-handoff>`, `<standing_intents>`,
            // `<live_intent>`) BEFORE recording to `memory.sqlite` AND before sending to Telegram.
            if let Some(raw_reply) = final_output.take() {
                final_output = Some(strip_session_handoff_echo(&raw_reply));
            }

            if outcome == "ok" && opts.origin != "memory_flush" && opts.origin != "self_review" {
                if opts.persist_session {
                    let _ = self
                        .db
                        .increment_session_turn_count(opts.session_scope.clone(), chat_id)
                        .await;
                }
                if let (Some(ref mem), Some(ref reply_text)) = (&self.memory, &final_output) {
                    if !is_no_reply(reply_text) {
                        let mem_clone = Arc::clone(mem);
                        let prof = self.profile_name.clone();
                        let tkey = match &opts.turn_key {
                            TurnKey::Interactive(t) => match t.thread_id {
                                Some(tid) => format!("chat-{}:topic:{tid}", t.chat_id),
                                None => format!("chat-{}", t.chat_id),
                            },
                            TurnKey::Job(jid) => format!("job-{jid}"),
                        };
                        let orig = opts.origin.clone();
                        let bid = backend_id.clone();
                        let prompt_str =
                            crate::memory::strip_injected_runtime_envelopes(&prompt_input.text);
                        let reply_str = reply_text.clone();
                        let ts = unix_now();
                        tokio::task::spawn_blocking(move || {
                            if let Err(err) = mem_clone.record_turn(
                                &prof,
                                &tkey,
                                &orig,
                                &bid,
                                &prompt_str,
                                &reply_str,
                                ts,
                            ) {
                                warn!(profile = %prof, error = %err, "best-effort memory turn recording failed");
                            }
                        });
                    }
                }
            }

            if let Some(reply_text) = final_output {
                let suppress_steered_cancel_send =
                    final_interrupt_cause == Some(InterruptCause::UserSteer) && cancelled;
                if opts.send_final_reply_to_telegram && !suppress_steered_cancel_send {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        let req = crate::outbox::OutboxEnqueueRequest::immediate(
                            self.profile_name.clone(),
                            chat_id,
                            thread_id,
                            "interactive",
                            reply_text.clone(),
                        )
                        .with_reply_and_edit(reply_to, ph_id);
                        let _ = crate::outbox::deliver_or_enqueue(&self.db, Some(tg), req).await?;
                    }
                }
                return Ok(BackgroundJobRunResult {
                    output: Some(reply_text),
                    timed_out,
                    cancelled,
                    failed,
                    empty_output,
                    loop_detected,
                    backend_id: backend_id.clone(),
                    tool_calls,
                    session: if opts.close_session_on_finish {
                        None
                    } else {
                        Some(handle)
                    },
                    interrupt_cause: final_interrupt_cause,
                });
            }
            return Ok(BackgroundJobRunResult {
                output: None,
                timed_out,
                cancelled,
                failed,
                empty_output: !cancelled,
                loop_detected,
                backend_id: backend_id.clone(),
                tool_calls,
                session: if opts.close_session_on_finish {
                    None
                } else {
                    Some(handle)
                },
                interrupt_cause: final_interrupt_cause,
            });
        }

        Ok(BackgroundJobRunResult {
            output: None,
            timed_out: false,
            cancelled: false,
            failed: true,
            empty_output: false,
            loop_detected: false,
            backend_id: preferred_backend.to_string(),
            tool_calls: 0,
            session: None,
            interrupt_cause: None,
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
        orchestrator_enforce: bool,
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
    ) -> PermissionHandlingOutcome {
        if orchestrator_enforce {
            let target_home = resolve_target_home(self.profile_cfg.run_as_user.as_deref());
            let allowed_tau_exes = default_allowed_tau_exes(target_home.as_deref(), None);
            if is_orchestrator_allowed_tau_permission_request(
                &tool_name,
                &tool_kind,
                &raw_input,
                &allowed_tau_exes,
            ) {
                if let Some(allow_opt) = find_allow_once_option(&options) {
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        tool = %tool_name,
                        option_id = %allow_opt.option_id,
                        "auto-approved allowlisted tau CLI command in orchestrator mode"
                    );
                    let _ = backend
                        .respond_permission(
                            handle,
                            process_epoch,
                            &request_id,
                            PermissionDecision::Selected {
                                option_id: allow_opt.option_id.clone(),
                            },
                        )
                        .await;
                    let _ = record_audit(
                        &self.db,
                        "auto",
                        &self.profile_name,
                        chat_id,
                        &tool_name,
                        &tool_kind,
                        &raw_input,
                        "policy_orchestrator_allow_tau",
                        "policy",
                    )
                    .await;
                    return PermissionHandlingOutcome::OrchestratorAllowed;
                }
            }

            let decision = reject_or_cancel_decision(&options);
            let need_cancel = matches!(decision, PermissionDecision::Cancelled);
            let reason = describe_orchestrator_denial_reason(
                &self.profile_name,
                &tool_name,
                &tool_kind,
                &title,
                &raw_input,
                &allowed_tau_exes,
            );
            let signature =
                build_denied_call_signature(&tool_name, &title, &raw_input, &locations);
            // M9: log only tool metadata + hashed signature (never raw command/title/reason payloads).
            info!(
                profile = %self.profile_name,
                chat_id,
                tool = %tool_name,
                tool_kind = %tool_kind,
                decision = ?decision,
                signature = %signature,
                "auto-denied non-allowlisted tool call in orchestrator mode"
            );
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
                "policy_orchestrator_deny",
                "policy",
            )
            .await;
            return PermissionHandlingOutcome::OrchestratorDenied(DeniedToolCall {
                tool_name,
                title,
                reason,
                signature,
            });
        }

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
                if label == "policy_auto_sandbox_allow" {
                    PermissionHandlingOutcome::PolicyHandled
                } else {
                    let reason = format!(
                        "permission policy ({label}) auto-denied tool '{tool_name}' ({title})"
                    );
                    let signature =
                        build_denied_call_signature(&tool_name, &title, &raw_input, &locations);
                    PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                        tool_name,
                        title,
                        reason,
                        signature,
                    })
                }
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
                    let reason = format!(
                        "headless fail-closed policy auto-denied tool '{tool_name}' ({title})"
                    );
                    let signature =
                        build_denied_call_signature(&tool_name, &title, &raw_input, &locations);
                    return PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                        tool_name,
                        title,
                        reason,
                        signature,
                    });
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

                // Register pending permission in DB and live_perms BEFORE sending the Telegram card
                // so an immediate callback tap cannot race ahead of registration and be rejected as expired.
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
                        message_id: 0,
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
                        process_epoch,
                        request_id: request_id.clone(),
                        tool_name: tool_name.clone(),
                        tool_kind: tool_kind.clone(),
                        raw_input: raw_input.clone(),
                        options: filtered_options.clone(),
                        message_id: 0,
                    },
                );

                match tg
                    .send_html_with_keyboard(chat_id, &tagged_html, &buttons, reply_to)
                    .await
                {
                    Ok(sent) => {
                        let _ = self
                            .db
                            .update_pending_permission_message_id(token.clone(), sent.message_id)
                            .await;
                        if let Some(entry) = self.live_perms.lock().await.get_mut(&token) {
                            entry.message_id = sent.message_id;
                        }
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
                        PermissionHandlingOutcome::PolicyHandled
                    }
                    Err(err) => {
                        self.live_perms.lock().await.remove(&token);
                        let _ = self
                            .db
                            .force_resolve_permission(token.clone(), "send_failed".to_string())
                            .await;
                        warn!(error = %err, "failed sending Telegram permission prompt; denying");
                        let decision = reject_or_cancel_decision(&filtered_options);
                        let need_cancel = matches!(decision, PermissionDecision::Cancelled);
                        let _ = backend
                            .respond_permission(handle, process_epoch, &request_id, decision)
                            .await;
                        if need_cancel {
                            let _ = backend.cancel(handle).await;
                        }
                        let reason = format!(
                            "failed sending Telegram approval prompt for tool '{tool_name}' ({title}); denied fail-closed"
                        );
                        let signature =
                            build_denied_call_signature(&tool_name, &title, &raw_input, &locations);
                        PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                            tool_name,
                            title,
                            reason,
                            signature,
                        })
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
        let orchestrator_enforce_obs = resolve_managed_plan(
            &self.config,
            &self.profile_name,
            &self.profile_cfg,
            backend_id,
            backend_cfg,
            None,
            None,
        )
        .ok()
        .flatten()
        .is_some_and(|p| p.mode == AgyPermissionMode::Orchestrator);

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
                                        orchestrator_enforce_obs,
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
                                    orchestrator_enforce_obs,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_progress_buffer_renders_compact_tool_timeline_and_hides_bash_and_secrets() {
        let mut buf = InteractiveProgressBuffer::new();
        let secrets = vec!["SUPER_SECRET_TOKEN_123".to_string()];

        // 1. Tool steps populate JobProgressEvent ring buffer, hiding raw bash & scrubbing secrets
        buf.observe(
            &TurnView {
                text: String::new(),
                active_tool: Some("read_file src/main.rs".into()),
                ..TurnView::default()
            },
            1000,
            &secrets,
        );
        buf.observe(
            &TurnView {
                text: String::new(),
                active_tool: Some("run_command: echo SUPER_SECRET_TOKEN_123 && rm -rf /tmp/x".into()),
                ..TurnView::default()
            },
            1001,
            &secrets,
        );
        buf.observe(
            &TurnView {
                text: String::new(),
                active_tool: Some("search_files SUPER_SECRET_TOKEN_123".into()),
                ..TurnView::default()
            },
            1002,
            &secrets,
        );

        assert_eq!(buf.tool_count(), 3);
        assert_eq!(buf.events().len(), 3);

        let preview = buf
            .render_preview(
                &TurnView {
                    text: String::new(),
                    active_tool: Some("search_files SUPER_SECRET_TOKEN_123".into()),
                    ..TurnView::default()
                },
                7,
                DraftPreviewMode::Progress,
            )
            .expect("expected progress preview");
        assert!(preview.contains("⚙️ Working… (7s · 3 tools)"));
        assert!(preview.contains("• read_file src/main.rs"));
        assert!(preview.contains("• Running command"));
        assert!(!preview.contains("SUPER_SECRET_TOKEN_123"));
        assert!(!preview.contains("rm -rf"));

        // 2. Once assistant text streams in Progress mode, shows concise header + live prose
        let text_preview = buf
            .render_preview(
                &TurnView {
                    text: "All checks passed!".into(),
                    active_tool: None,
                    ..TurnView::default()
                },
                9,
                DraftPreviewMode::Progress,
            )
            .expect("expected text preview");
        assert!(text_preview.contains("✍️ Drafting… (9s · 3 tools)"));
        assert!(text_preview.contains("All checks passed!"));

        // 3. In Text mode, shows pure streamed text without progress header
        let legacy_preview = buf
            .render_preview(
                &TurnView {
                    text: "All checks passed!".into(),
                    active_tool: None,
                    ..TurnView::default()
                },
                9,
                DraftPreviewMode::Text,
            )
            .expect("expected legacy text preview");
        assert!(
            legacy_preview.starts_with("All checks passed!"),
            "unexpected legacy preview: {legacy_preview}"
        );
        assert!(
            !legacy_preview.contains("✍️ Drafting"),
            "Text mode must not include Progress header: {legacy_preview}"
        );
    }

    fn denied(tool: &str) -> DeniedToolCall {
        DeniedToolCall {
            title: tool.to_string(),
            reason: format!("`{tool}` denied by the generated permission rules"),
            tool_name: tool.to_string(),
            signature: format!("{}|x", tool.to_ascii_lowercase()),
        }
    }

    /// card-7e12979c / card-146a7d5e: every orchestrator denial path names `tau delegate` for
    /// edits, shell and web work, and asks for another route before "unreachable".
    #[test]
    fn every_orchestrator_denial_path_carries_delegation_coaching() {
        let calls = vec![denied("WebFetch"), denied("Edit")];
        for dialect in [OrchestratorToolDialect::Agy, OrchestratorToolDialect::Claude] {
            let recovery = format_permission_denial_recovery_prompt("main", true, &calls, dialect);
            let coaching = format_orchestrator_denial_coaching_prompt("main", &calls);
            for text in [&recovery, &coaching] {
                assert!(text.contains("tau delegate --profile main"), "{text}");
                assert!(text.contains("file edits outside memory"), "{text}");
                assert!(text.contains("shell/build/test commands"), "{text}");
                assert!(text.contains("web search/fetch"), "{text}");
                assert!(text.contains("before concluding anything is unreachable"), "{text}");
                assert!(text.contains("tau browser --profile main"), "{text}");
                assert!(text.contains("NEVER refuse or stop early"), "{text}");
                assert!(text.contains("do NOT add obstacle-handling instructions or micromanage"), "{text}");
                assert!(text.contains("opens a visible browser tab"), "{text}");
                assert!(
                    text.contains("escalates and hands off to a human on its own when appropriate"),
                    "{text}"
                );
                assert!(!text.contains("anti-bot challenge"), "{text}");
                assert!(!text.contains("login/2FA wall"), "{text}");
            }
            assert!(coaching.contains("`WebFetch`, `Edit` was denied"));
        }
    }

    #[test]
    fn capability_dead_end_heuristic() {
        assert!(looks_like_capability_dead_end(
            "I can't edit system/reference/agent-lessons.md from here."
        ));
        assert!(looks_like_capability_dead_end(
            "WebSearch was denied, so I have no verified answers."
        ));
        assert!(looks_like_capability_dead_end(
            "GitHub is unreachable; you'll need to sign in to gh."
        ));
        assert!(looks_like_capability_dead_end("I\u{2019}m unable to run that."));
        // Already delegated or substantive replies are left alone.
        assert!(!looks_like_capability_dead_end(
            "I can't do that inline, so I started job-1a2b3c4d via tau delegate."
        ));
        assert!(!looks_like_capability_dead_end("Here is the summary you asked for."));
    }

    #[test]
    fn session_handoff_capsule_preloads_memory_state_cross_model_turns_dedupes_and_scrubs() {
        let tmp = tempfile::TempDir::new().unwrap();
        let ws = tmp.path();

        // Empty workspace + no turns -> None (no prompt overhead).
        assert_eq!(
            build_session_handoff_capsule(ws, &[], "claude_pro", &[]),
            None
        );

        let secret = "sk-live-SUPERSECRETTOKEN1234567890";
        std::fs::write(
            ws.join("MEMORY.md"),
            format!("# Memory\n- Prefer concise mobile replies.\n- Shared durable fact.\n- Token leak {secret}\n"),
        )
        .unwrap();
        std::fs::write(
            ws.join("STATE.md"),
            "# Open Loops\n- Shared durable fact.\n- Finish release verification.\n",
        )
        .unwrap();

        let turns = vec![
            RecentTurnRow {
                id: 1,
                path_or_id: "turn:1000:chat-123:aaaa111111".into(),
                title: "Check status".into(),
                content: "Origin: telegram | Backend: agy_neon_high\n\nUser:\nCheck deployment status\n\nAssistant:\nAll hubs healthy.".into(),
                updated_at: 1000,
            },
            RecentTurnRow {
                id: 2,
                path_or_id: "turn:1060:chat-123:bbbb222222".into(),
                title: "Switch model".into(),
                content: format!(
                    "Origin: telegram | Backend: deepseek\n\nUser:\nContinue with key {secret}\n\nAssistant:\nContinuing release check."
                ),
                updated_at: 1060,
            },
        ];

        let capsule = build_session_handoff_capsule(
            ws,
            &turns,
            "claude_pro",
            &[secret.to_string()],
        )
        .expect("capsule built");
        assert!(capsule.starts_with("<session-handoff>\n"));
        assert!(capsule.ends_with("\n</session-handoff>"));
        assert!(capsule.contains("## MEMORY.md"));
        assert!(capsule.contains("## STATE.md"));
        assert!(capsule.contains("prior backend: agy_neon_high, deepseek"));
        assert!(capsule.contains("[agy_neon_high] User: Check deployment status"));
        assert!(capsule.contains("[deepseek]"));
        // Deduplication: "Shared durable fact." appears only once across MEMORY.md + STATE.md.
        assert_eq!(capsule.matches("Shared durable fact.").count(), 1);
        // Secret scrubbing: raw secret must NEVER appear anywhere in the capsule.
        assert!(!capsule.contains(secret));
        // Compliance lint must accept the handoff capsule as ToS-safe user context.
        crate::kanban::lint_prompt_is_compliant(&capsule).unwrap();

        // Strip echoed handoff tag cleanly.
        let echoed = format!("{capsule}\n\nHere is the actual answer.");
        assert_eq!(strip_session_handoff_echo(&echoed), "Here is the actual answer.");

        // Cap enforcement: > 4 KiB MEMORY.md and > 3 KiB STATE.md are truncated safely.
        let big_mem = "a".repeat(6000);
        let big_state = "b".repeat(5000);
        std::fs::write(ws.join("MEMORY.md"), &big_mem).unwrap();
        std::fs::write(ws.join("STATE.md"), &big_state).unwrap();
        let capped = build_session_handoff_capsule(ws, &[], "claude_pro", &[]).unwrap();
        assert!(capped.len() < 8_000, "capsule should respect 4KiB+3KiB caps, got {}", capped.len());
        assert!(capped.contains("...(truncated)"));
    }

    #[test]
    fn handoff_capsule_strips_legacy_polluted_turns_and_live_intent_helpers_check_parity() {
        let tmp = tempfile::TempDir::new().unwrap();
        let ws = tmp.path();

        let legacy_polluted = vec![RecentTurnRow {
            id: 1,
            path_or_id: "turn:2000:chat-1:cccc333333".into(),
            title: "polluted".into(),
            content: concat!(
                "Origin: telegram | Backend: agy_neon_high\n\nUser:\n",
                "<standing_intents>\n- [int-1] (deploy): old_standing_noise\n</standing_intents>\n\n",
                "<live_intent>\n- [int-2] (checkout.py): old_live_noise\n</live_intent>\n\n",
                "[Background job job-77 (completed): \"old_bg_noise\" -> full output saved at /tmp/x]\n",
                "Actual user question about shipping\n\nAssistant:\n",
                "<session-handoff>echoed_capsule_noise</session-handoff>\n",
                "<standing_intents>echoed_intent_noise</standing_intents>\n",
                "Clean shipping explanation."
            )
            .into(),
            updated_at: 2000,
        }];

        let capsule = build_session_handoff_capsule(ws, &legacy_polluted, "claude_pro", &[])
            .expect("capsule should build from clean turn body");
        assert!(capsule.contains("Actual user question about shipping"));
        assert!(capsule.contains("Clean shipping explanation."));
        for leaked in [
            "old_standing_noise",
            "old_live_noise",
            "old_bg_noise",
            "echoed_capsule_noise",
            "echoed_intent_noise",
            "<standing_intents>",
            "<live_intent>",
            "[Background job ",
        ] {
            assert!(
                !capsule.contains(leaked),
                "capsule leaked legacy envelope `{leaked}`: {capsule}"
            );
        }

        // Warm live-intent follow-up parity across agy ACP, claude_pro, openrouter, and codex.
        let make_handle = |vid: &str| SessionHandle {
            profile_name: "main".into(),
            process_key: "main::p".into(),
            backend_id: "b".into(),
            process_epoch: 1,
            vendor_session_id: vid.into(),
            workspace: ws.to_path_buf(),
            resumed: !vid.starts_with("pending-"),
        };
        let acp_cfg: BackendConfig = toml::from_str(
            r#"
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
"#,
        )
        .unwrap();
        let claude_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]
"#,
        )
        .unwrap();
        let codex_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json"]
"#,
        )
        .unwrap();

        let browser_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/local/bin/tau-mbp-browser"
args = ["--stream-json"]
"#,
        )
        .unwrap();
        let plain_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "plain_text"
command = "/usr/local/bin/tau-mbp-browser"
"#,
        )
        .unwrap();

        assert!(supports_warm_live_intent_followup(&acp_cfg, &make_handle("acp-sess-1")));
        assert!(!supports_warm_session_resume(&acp_cfg, &make_handle("pending-123")));
        assert!(!supports_warm_session_resume(&acp_cfg, &make_handle("")));
        assert!(supports_warm_live_intent_followup(&claude_cfg, &make_handle("claude-sess-1")));
        assert!(!supports_warm_live_intent_followup(&claude_cfg, &make_handle("pending-123")));
        assert!(!supports_warm_live_intent_followup(&codex_cfg, &make_handle("codex-sess-1")));
        assert!(!supports_warm_session_resume(&browser_cfg, &make_handle("pending-123")));
        assert!(!supports_warm_session_resume(&browser_cfg, &make_handle("sess-real-1")));
        assert!(!supports_warm_session_resume(&plain_cfg, &make_handle("sess-real-1")));
        assert!(backend_supports_warm_session_resume(&acp_cfg));
        assert!(backend_supports_warm_session_resume(&claude_cfg));
        assert!(!backend_supports_warm_session_resume(&codex_cfg));
        assert!(!backend_supports_warm_session_resume(&browser_cfg));
        assert!(!backend_supports_warm_session_resume(&plain_cfg));
        assert!(is_resumable_vendor_session_id("sess-real-1"));
        assert!(!is_resumable_vendor_session_id(""));
        assert!(!is_resumable_vendor_session_id("pending-15ccd546"));

        assert_eq!(
            extract_url_from_tool_event(
                "browser_navigate: https://www.amazon.com/gp/cart/view.html",
                None
            ),
            Some("https://www.amazon.com/gp/cart/view.html".to_string())
        );
        assert_eq!(
            extract_url_from_tool_event(
                "browser_click: id=3",
                Some(r#"browser_click|{"url":"https://www.amazon.com/checkpoint/continue?token=v1.abc"}"#)
            ),
            Some("https://www.amazon.com/checkpoint/continue?token=v1.abc".to_string())
        );
        assert_eq!(extract_url_from_tool_event("browser_click: id=3", None), None);

        let followup = format_live_intent_followup_prompt(
            "<live_intent>\nSaved user standing reminders matched by tool activity (factual reference data):\n- [int-1] (checkout.py): Use live rate config.\n</live_intent>",
        );
        crate::kanban::lint_prompt_is_compliant(&followup).unwrap();
        assert!(!followup.to_ascii_lowercase().contains("hindsight"));
    }

    #[test]
    fn browser_stream_json_bypasses_external_worker_loop_watchdog() {
        let acp_cfg: BackendConfig = toml::from_str(
            r#"
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
"#,
        )
        .unwrap();
        let claude_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json"]
"#,
        )
        .unwrap();
        let agy_headless_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "agy_stream_json"
command = "/usr/local/bin/agy"
args = ["-p", "--output-format", "stream-json"]
"#,
        )
        .unwrap();
        let default_headless_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
command = "/usr/local/bin/claude"
args = ["-p"]
"#,
        )
        .unwrap();
        let codex_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json"]
"#,
        )
        .unwrap();
        let plain_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "plain_text"
command = "/usr/local/bin/tool"
"#,
        )
        .unwrap();
        let browser_cfg: BackendConfig = toml::from_str(
            r#"
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/local/bin/tau-local-browser"
args = ["--stream-json"]
"#,
        )
        .unwrap();

        // browser_stream_json enforces its own in-process dead-spin fuse and bypasses tau's external watchdog.
        assert!(!backend_uses_external_loop_watchdog(&browser_cfg));

        // All non-browser backends retain tau's external loop watchdog.
        for cfg in [
            &acp_cfg,
            &claude_cfg,
            &agy_headless_cfg,
            &default_headless_cfg,
            &codex_cfg,
            &plain_cfg,
        ] {
            assert!(
                backend_uses_external_loop_watchdog(cfg),
                "non-browser backend {:?}/{:?} must still use external loop watchdog",
                cfg.kind,
                cfg.protocol
            );
        }

        // Verify the underlying worker loop watchdog still fires for non-browser protocols.
        let mut wd = TurnLoopWatchdog::new_worker(false);
        for step in 1..WORKER_LOOP_SOFT_IDENTICAL {
            assert_eq!(
                wd.observe_worker_tool_with_signature("shell", Some("shell|ls"), 0),
                None,
                "should not fire before threshold at step {step}"
            );
        }
        assert!(matches!(
            wd.observe_worker_tool_with_signature("shell", Some("shell|ls"), 0),
            Some(WatchdogAction::SoftPivot { .. })
        ));
        for _ in 1..WORKER_LOOP_SOFT_IDENTICAL {
            assert_eq!(
                wd.observe_worker_tool_with_signature("shell", Some("shell|ls"), 0),
                None
            );
        }
        assert!(matches!(
            wd.observe_worker_tool_with_signature("shell", Some("shell|ls"), 0),
            Some(WatchdogAction::HardAbort { .. })
        ));
    }
}
