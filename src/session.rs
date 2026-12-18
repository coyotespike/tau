//! SessionManager: per-(profile, chat) prompt queue, control-plane bypass, approval broker wiring, and slash commands.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, watch, Mutex, Notify};
use tracing::{debug, error, info, warn};

use crate::agy_perms::{
    default_allowed_tau_exes, describe_orchestrator_denial_reason, format_orchestrator_denial_hint,
    format_orchestrator_session_note, is_orchestrator_allowed_tau_permission_request,
    resolve_effective_plan_for_turn, resolve_managed_plan, resolve_target_home,
    resolve_worker_managed_plan,
};
use crate::approval::{
    decode_callback_data, encode_callback_data, escape_html, evaluate_policy,
    find_allow_once_option, new_perm_token, record_audit, reject_or_cancel_decision,
    PolicyResolution,
};
use crate::backend::acp::detect_plain_text_rate_limit;
use crate::backend::{
    AgentBackend, AsyncSessionEvent, ControlEvent, PermissionDecision, PermissionOption,
    PromptInput, RequestId, SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView,
};
use crate::board::{format_board_telegram, BoardStore};
use crate::chat_update::collect_known_secrets;
use crate::config::{
    ensure_agent_doc_symlinks, expand_tilde_str, AgyPermissionMode, ApprovalPolicy, BackendConfig,
    BackendKind, ProfileConfig, ResolvedConfig,
};
use crate::db::{
    unix_now, Db, PendingPermissionRow, PendingRuleProposalRow, SelfReviewLedgerRow, SessionRow,
    TurnMetricRow, VendorSessionRow,
};
use crate::http::{is_no_reply, quiet_hours_defer_until};
use crate::jobs::{
    decode_job_callback_data, format_context_bridge_lines, format_fresh_session_job_context,
    is_empty_job_output, render_job_peek_telegram, render_jobs_card_telegram, short_job_id,
    ActiveJobSummary, DelegateRequest, JobCallbackAction, JobManager, SteerError,
};
use crate::markdown::truncate_streaming_preview;
use crate::memory::{
    format_search_telegram, format_stats_telegram, resolve_optional_board_db, MemoryStore,
    SearchRequest, MEMORY_MD_WARN_BYTES, STATE_MD_WARN_WORDS,
};
use crate::self_review::{
    apply_rule_proposal_to_workspace, build_self_review_prompt, create_review_snapshot,
    decode_rule_callback_data, diff_learning_snapshots, evaluate_auto_triggers,
    format_learning_status_telegram, format_rule_proposal_card_html, list_workspace_skills,
    new_review_id, new_rule_proposal_token, rule_proposal_buttons, state_dir_from_db_path,
    LearningDiffSummary, ReviewScheduler, ReviewTriggerKind, SelfReviewPromptInput,
    WorkspaceLearningSnapshot, RULE_PROPOSAL_TTL_SECS,
};
use crate::telegram::{
    is_authorized_callback_with_groups, is_authorized_message, normalize_thread_id,
    prune_inbox_dir, InlineButton, TelegramClient, TgCallbackQuery, TgMessage,
    TELEGRAM_MAX_CALLBACK_DATA_BYTES, TELEGRAM_MAX_MESSAGE_CHARS,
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

#[derive(Debug, Clone)]
struct PendingPrompt {
    text: String,
    attachments: Vec<PathBuf>,
    last_message_id: i64,
    busy_notice_msg_id: Option<i64>,
    prompt_count: usize,
    is_private_chat: bool,
}

#[derive(Debug)]
struct PendingSyntheticTurn {
    job_ids: Vec<String>,
    text: String,
    fallback_messages: Vec<String>,
    done_txs: Vec<tokio::sync::oneshot::Sender<SyntheticTurnOutcome>>,
}

#[derive(Default)]
struct ChatQueueState {
    running: bool,
    pending: Option<PendingPrompt>,
    pending_synthetic: Option<PendingSyntheticTurn>,
}

enum DrainTurnItem {
    User {
        prompt: PromptInput,
        reply_to: Option<i64>,
        is_private_chat: bool,
    },
    Synthetic(PendingSyntheticTurn),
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
    interrupt_flag: Option<Arc<AtomicBool>>,
    interrupt_notify: Option<Arc<Notify>>,
    use_worker_permissions: bool,
    inject_fresh_job_context: bool,
    already_bridged_job_ids: Vec<String>,
    watchdog_pivoted: Option<Arc<AtomicBool>>,
}

struct ActiveTurnMeta {
    chat_id: i64,
    turn_id: i64,
    session: SessionHandle,
    backend_id: String,
    /// Pending permission tokens belonging to this turn (for instant Telegram message edits on `/cancel`).
    pending_perm_messages: Vec<(String, i64)>, // (token, message_id)
    /// True when `/cancel` or a turn timeout explicitly cancelled this turn.
    user_cancelled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeniedToolCall {
    pub tool_name: String,
    pub title: String,
    pub reason: String,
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
        format!(
            "[System recovery: Your previous turn ended with no reply after a tool call was auto-denied in orchestrator mode ({reason_summary}). Do not repeat the blocked call. Either reply directly to the user now, or delegate cleanly via single-quoted `tau delegate --profile {profile_name} --prompt '...'` (always wrap prompts containing backticks, `<`/`>`, `;`, `|`, or `$(...)` in POSIX single quotes — never double quotes).]"
        )
    } else {
        format!(
            "[System recovery: Your previous turn ended with no reply after a tool call was auto-denied by the active permission policy ({reason_summary}). Do not repeat the blocked call. Reply directly to the user or continue without that tool.]"
        )
    }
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
                let warn = if b > MEMORY_MD_WARN_BYTES { " ⚠️" } else { "" };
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
struct ModelMenuSnapshot {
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

    // 2. ACP models (when active backend is ACP and models are available; 2 per row)
    if data.active_backend_is_acp && !data.acp_models.is_empty() {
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

type LiveSessionMap = HashMap<(String, i64, String), SessionHandle>;
type ModelMenuMap = HashMap<(String, i64, i64), ModelMenuSnapshot>;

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
    seen_callback_updates: Mutex<HashSet<i64>>,
    in_flight_synthetic_jobs: Arc<Mutex<HashSet<String>>>,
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
            seen_callback_updates: Mutex::new(HashSet::new()),
            in_flight_synthetic_jobs: Arc::new(Mutex::new(HashSet::new())),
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
                .try_handle_command(chat_id, thread_id, is_private_chat, &cmd, arg, msg.message_id)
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
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(err) = runner.process_user_prompt(msg).await {
                error!(profile = %runner.profile_name, chat_id, error = %err, "prompt turn failed");
                if let Some(ref tg) = runner.tg {
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!("⚠️ Turn error: `{err}`"),
                            true,
                            None,
                            thread_id,
                        )
                        .await;
                }
            }
        });
    }

    async fn try_handle_command(
        self: &Arc<Self>,
        chat_id: i64,
        thread_id: Option<i64>,
        is_private_chat: bool,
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
                    • `/board` — instant 0-LLM summary of open Kanban board cards\n\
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
                    • `/solveit <task>` — background Sonnet worker, captcha clicks authorized\n\
                    • `/jobs` — live background jobs card (peek, refresh, cancel)\n\
                    • `/steer [job_id|bg] <msg>` — steer active turn or running background job mid-flight\n\
                    • `/cancel [job_id|all]` — abort active turn, a specific job, or all\n\
                    • `/pause` / `/resume_hub` — pause or resume background dispatch\n\
                    • `/update [check|force]` — update tau from the configured source (detached restart)",
                    self.profile_name
                );
                let _ = tg
                    .send_message_in_thread(chat_id, &text, true, None, thread_id)
                    .await;
                true
            }
            "/board" => {
                let board_path = self.resolve_board_db_path();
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
            "/bg" | "/delegate" | "/solveit" => {
                let is_solveit = cmd == "/solveit";
                if arg.is_empty() {
                    let usage = if is_solveit {
                        "Usage: `/solveit <task>` — runs a task in a detached Sonnet background worker with the captcha-authorization preamble."
                    } else {
                        "Usage: `/bg <task>` (or `/delegate <task>`) — runs a task in a detached background worker."
                    };
                    let _ = tg.send_message(chat_id, usage, true, None).await;
                    return true;
                }
                let (prompt, backend_override) = if is_solveit {
                    (
                        crate::solveit::build_solveit_prompt(arg, None, None),
                        crate::solveit::default_solveit_backend(
                            &self.config.raw,
                            &self.profile_name,
                        ),
                    )
                } else {
                    (arg.to_string(), None)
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
                        notify: true,
                        origin: "telegram".to_string(),
                        verify_cmd: None,
                        done_when: None,
                        max_nudges: None,
                        retry_of: None,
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
                            "🔀 Steering — cancelling current turn and running your new message next.",
                            false,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    let _ = self.cancel_active_turn(target).await;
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
                            "🔀 Steering — cancelling current turn and running your new message next.",
                            false,
                            Some(message_id),
                            thread_id,
                        )
                        .await;
                    let _ = self.cancel_active_turn(target).await;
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
            "/update" => {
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
                    let _ = tg
                        .send_message_in_thread(
                            chat_id,
                            &format!(
                                "Active backend: `{}`\nConfigured chain: `{}`\nSwitch with `/backend <id>`, `/backend auto`, or `/model`.",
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
                let chosen = if arg.eq_ignore_ascii_case("auto") {
                    self.profile_cfg.primary_backend.clone()
                } else {
                    if !self.backends.contains_key(arg) {
                        let _ = tg
                            .send_message_in_thread(
                                chat_id,
                                &format!("Unknown backend `{arg}`."),
                                true,
                                None,
                                thread_id,
                            )
                            .await;
                        return true;
                    }
                    arg.to_string()
                };
                if session.active_backend_id != chosen {
                    session.active_backend_id = chosen.clone();
                    session.model_override = None;
                }
                session.last_activity_at = unix_now();
                let _ = self.db.upsert_session(session).await;
                let _ = tg
                    .send_message_in_thread(
                        chat_id,
                        &format!("Backend set to `{chosen}`."),
                        true,
                        None,
                        thread_id,
                    )
                    .await;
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

    fn today_ymd_in_hub_tz(&self) -> String {
        let now_utc = chrono::Utc::now();
        if let Ok(tz) = self.config.raw.hub.timezone.trim().parse::<chrono_tz::Tz>() {
            now_utc.with_timezone(&tz).format("%Y-%m-%d").to_string()
        } else {
            now_utc.format("%Y-%m-%d").to_string()
        }
    }

    async fn run_silent_memory_flush_turn(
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

    async fn cancel_active_turn(&self, target: ChatTarget) -> String {
        self.cancel_turn_by_key(&TurnKey::Interactive(target)).await
    }

    pub async fn cancel_turn_by_key(&self, key: &TurnKey) -> String {
        let maybe_turn = {
            let mut guard = self.active_turns.lock().await;
            guard.get_mut(key).map(|t| {
                t.user_cancelled = true;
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
        _scope_key: &str,
        chat_id: i64,
        session: &SessionRow,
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
        let active_model = session
            .model_override
            .clone()
            .or_else(|| active_bcfg.and_then(|b| b.acp_model.clone()));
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

        let mut eligible = Vec::new();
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
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: is_isolated,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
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
                interrupt_flag: None,
                interrupt_notify: None,
                use_worker_permissions: true,
                inject_fresh_job_context: false,
                already_bridged_job_ids: Vec::new(),
                watchdog_pivoted: None,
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
        interrupt_flag: Arc<AtomicBool>,
        interrupt_notify: Arc<Notify>,
        timeout_secs_override: Option<u64>,
        watchdog_pivoted: Arc<AtomicBool>,
        allow_failover: bool,
    ) -> Result<BackgroundJobRunResult> {
        let session_row = self.load_or_default_session(chat_id).await?;
        let ws_buf = workspace.to_path_buf();
        let allow_mode_override = origin == "telegram";
        let effective_allow_failover = allow_failover && reuse_session.is_none();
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
                interrupt_flag: Some(interrupt_flag),
                interrupt_notify: Some(interrupt_notify),
                use_worker_permissions: true,
                inject_fresh_job_context: false,
                already_bridged_job_ids: Vec::new(),
                watchdog_pivoted: Some(watchdog_pivoted),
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

    async fn process_user_prompt(self: &Arc<Self>, msg: TgMessage) -> Result<()> {
        let Some(ref tg) = self.tg else {
            return Ok(());
        };
        let chat_id = msg.chat.id;
        let thread_id = normalize_thread_id(msg.message_thread_id);
        let is_private_chat = msg.chat.chat_type == "private";
        let target = ChatTarget::new(chat_id, thread_id);
        let scope_key = self.session_profile_key(thread_id);
        let reply_to = Some(msg.message_id);

        let session_row = self
            .load_or_default_session_for_scope(&scope_key, chat_id)
            .await?;
        let workspace = self.effective_workspace(&session_row)?;
        let Some(prompt_input) = self.extract_prompt(&msg, &workspace).await? else {
            return Ok(());
        };

        // Atomically claim the chat turn slot or coalesce into PendingPrompt when busy.
        let (run_prompt, send_busy_notice) = {
            let mut map = self.chat_queues.lock().await;
            let entry = map.entry(target).or_default();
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
                            is_private_chat,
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
                    std::slice::from_ref(&job_id),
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
        self.in_flight_synthetic_jobs
            .lock()
            .await
            .insert(job_id.clone());

        let start_now = {
            let mut map = self.chat_queues.lock().await;
            let entry = map.entry(target).or_default();
            if entry.running {
                match entry.pending_synthetic.as_mut() {
                    Some(existing) => {
                        existing.job_ids.push(job_id);
                        if !existing.text.is_empty() {
                            existing.text.push_str("\n\n");
                        }
                        existing.text.push_str(&synthetic_prompt);
                        existing.fallback_messages.push(fallback_direct_msg);
                        existing.done_txs.push(done_tx);
                    }
                    None => {
                        entry.pending_synthetic = Some(PendingSyntheticTurn {
                            job_ids: vec![job_id],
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
                    job_ids: vec![job_id],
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

    async fn run_interactive_drain_loop(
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
        loop {
            match current {
                DrainTurnItem::User {
                    prompt,
                    reply_to,
                    is_private_chat,
                } => {
                    if let Err(err) = self
                        .run_single_interactive_turn(target, is_private_chat, prompt, reply_to)
                        .await
                    {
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
                DrainTurnItem::Synthetic(item) => {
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
                    origin: "telegram".to_string(),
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
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: false,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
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
                    warn!(
                        profile = %self.profile_name,
                        chat_id,
                        thread_id = ?thread_id,
                        jobs = ?item.job_ids,
                        "orchestrator synthetic turn returned empty text response; falling back to direct Telegram post"
                    );
                    let delivered = self
                        .send_direct_job_fallbacks(target, &item.job_ids, &item.fallback_messages)
                        .await;
                    SyntheticTurnOutcome::FallbackDirect { delivered }
                } else if is_no_reply(&reply_text) {
                    let has_alert_job = self
                        .synthetic_batch_has_failure_alert(&item.job_ids, &item.text)
                        .await;
                    if has_alert_job {
                        warn!(
                            profile = %self.profile_name,
                            chat_id,
                            thread_id = ?thread_id,
                            jobs = ?item.job_ids,
                            "overriding NO_REPLY from synthetic turn because batch contains failed/timed_out/interrupted job; posting direct Telegram alert"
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
                    match tg
                        .send_long_message_in_thread(chat_id, &reply_text, None, None, thread_id)
                        .await
                    {
                        Ok(_) => {
                            for jid in &item.job_ids {
                                let _ = self
                                    .db
                                    .update_background_job_delivery(jid.clone(), true, true)
                                    .await;
                            }
                            SyntheticTurnOutcome::Replied
                        }
                        Err(err) => {
                            warn!(
                                profile = %self.profile_name,
                                chat_id,
                                error = %err,
                                "failed sending orchestrator reply for background job; falling back to direct post"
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
            Err(err) => {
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

    async fn synthetic_batch_has_failure_alert(&self, job_ids: &[String], synthetic_text: &str) -> bool {
        for jid in job_ids {
            if let Ok(Some(row)) = self.db.get_background_job(jid.clone()).await {
                if matches!(row.status.as_str(), "failed" | "timed_out" | "interrupted") {
                    return true;
                }
            }
        }
        // Fallback header scan for tests or synthetic turns whose DB row wasn't pre-inserted.
        synthetic_text.lines().any(|line| {
            let trimmed = line.trim();
            trimmed.starts_with("[Background job ")
                && (trimmed.contains(" failed in ")
                    || trimmed.contains(" timed_out in ")
                    || trimmed.contains(" interrupted]")
                    || trimmed.contains(" interrupted in "))
        })
    }

    async fn send_direct_job_fallbacks(
        &self,
        target: ChatTarget,
        job_ids: &[String],
        fallback_messages: &[String],
    ) -> bool {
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
            let ok = tg
                .send_long_message_in_thread(target.chat_id, msg, None, None, target.thread_id)
                .await
                .is_ok();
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
        all_ok
    }

    async fn run_single_interactive_turn(
        self: &Arc<Self>,
        target: ChatTarget,
        is_private_chat: bool,
        mut prompt_input: PromptInput,
        reply_to: Option<i64>,
    ) -> Result<()> {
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
            session_row.turn_count = 0;
        }

        // Context bridge: atomically prepend strictly factual user-voice data lines for any
        // newly completed background jobs for this (profile, chat_id), excluding any job IDs
        // currently queued/running in an in-flight synthetic turn so we never double-bridge.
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

        session_row.last_activity_at = now;
        self.db.upsert_session(session_row.clone()).await?;

        let stream_edits = self
            .profile_cfg
            .telegram
            .as_ref()
            .map(|t| t.stream_edits)
            .unwrap_or(true);

        let before_snap = WorkspaceLearningSnapshot::capture(&workspace);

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
                    reuse_session: None,
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: false,
                    inject_fresh_job_context: true,
                    already_bridged_job_ids,
                    watchdog_pivoted: None,
                },
                prompt_input,
                &session_row,
                &workspace,
            )
            .await?;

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
        Ok(())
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
                move |claimed_triggers| async move {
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
                    interrupt_flag: None,
                    interrupt_notify: None,
                    use_worker_permissions: true,
                    inject_fresh_job_context: false,
                    already_bridged_job_ids: Vec::new(),
                    watchdog_pivoted: None,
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

    async fn execute_turn_with_failover(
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
            });
        }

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
            let effective_plan_mode = effective_plan.as_ref().map(|p| p.mode);
            let orchestrator_enforce = !opts.use_worker_permissions
                && effective_plan_mode == Some(AgyPermissionMode::Orchestrator);

            let (handle, opened_fresh) = if let Some(ref existing) = opts.reuse_session {
                (existing.clone(), false)
            } else {
                let existing_vs = if opts.persist_session {
                    self.db
                        .get_vendor_session(opts.session_scope.clone(), chat_id, backend_id.clone())
                        .await?
                } else {
                    None
                };

                let resume_id = existing_vs.as_ref().map(|v| v.vendor_session_id.as_str());
                let mut env = self.config.build_child_env(&self.profile_cfg, backend_cfg)?;
                if let Some(ref jid) = opts.job_id {
                    env.insert(crate::jobs::JOB_ID_ENV.to_string(), jid.clone());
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
                    model: session_row.model_override.clone(),
                    thought_level: session_row.effort_override.clone(),
                    mode: mode_override,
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

                let opened = backend
                    .open_session(&self.profile_name, workspace, resume_id, &overrides, &env)
                    .await?;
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
                });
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
                    user_cancelled: false,
                },
            );

            let known_secrets = if opts.job_id.is_some() {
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
            let draft_id = turn_id.max(1);
            let placeholder_id: Arc<Mutex<Option<i64>>> = Arc::new(Mutex::new(None));

            let mut attempt_input = prompt_input.clone();
            if opened_fresh && opts.inject_fresh_job_context {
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
                .map(|wp| wp.mode);
                let note = format_orchestrator_session_note(&self.profile_name, worker_mode);
                attempt_input.text = format!("{note}\n\n{}", attempt_input.text);
            }
            if idx > 0 {
                attempt_input.text = format!(
                    "[Fallback from {} due to quota cooldown; read STATE.md / daily note if needed]\n\n{}",
                    candidates[idx - 1],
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
            let mut watchdog_alert_handle: Option<tokio::task::JoinHandle<()>> = None;
            let mut rate_limited: Option<(u64, String)> = None;
            let mut final_output: Option<String> = None;
            let mut timed_out = false;
            let mut cancelled = false;
            let mut failed = false;
            let mut empty_output = false;
            let mut loop_detected = false;
            let mut interrupt_cancel_sent = false;
            let mut interrupt_cancel_handle: Option<tokio::task::JoinHandle<()>> = None;
            let mut prior_orchestrator_denials: Vec<DeniedToolCall> = Vec::new();
            let mut prior_policy_denials: Vec<DeniedToolCall> = Vec::new();
            let mut current_input = attempt_input;

            // Bounded to at most 1 automatic silent recovery follow-up on the same warm ACP session
            // when a turn ends with empty output right after an orchestrator/policy denial.
            for recovery_attempt in 0..=1u8 {
                let (view_tx, view_rx) = watch::channel(TurnView::default());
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
                        tokio::spawn(async move {
                            let mut rx = view_rx;
                            let mut last_sent = String::new();
                            let mut last_edit = Instant::now() - edit_interval;
                            let mut draft_enabled = use_draft_streaming;
                            while rx.changed().await.is_ok() {
                                let elapsed = last_edit.elapsed();
                                if elapsed < edit_interval {
                                    tokio::time::sleep(edit_interval - elapsed).await;
                                }
                                let snap = rx.borrow().clone();
                                let preview = if !snap.text.trim().is_empty() {
                                    truncate_streaming_preview(
                                        &snap.text,
                                        TELEGRAM_MAX_MESSAGE_CHARS,
                                    )
                                } else if let Some(ref tool) = snap.active_tool {
                                    format!("⏳ {tool}…")
                                } else {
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
                                        .edit_message(chat_id, mid, &preview, true, false)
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
                let mut trigger_denial_recovery = false;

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
                            let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                            timed_out = true;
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
                                ControlEvent::ToolActivitySeen => {
                                    tool_seen = true;
                                }
                                ControlEvent::ToolCallCounted => {
                                    tool_seen = true;
                                    tool_calls = tool_calls.saturating_add(1);
                                }
                                ControlEvent::ToolLabelObserved { label, signature } => {
                                    tool_seen = true;
                                    if let Some(ref jid) = opts.job_id {
                                        self.jobs
                                            .record_job_tool_event(jid, &label, &known_secrets)
                                            .await;
                                    }
                                    let text_len = view_rx_watchdog.borrow().text.len();
                                    if let Some(ref jid) = opts.job_id {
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
                                                        let claimed = opts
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
                                                            let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                                                            loop_detected = true;
                                                            failed = true;
                                                            final_output = Some(format!(
                                                                "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                            ));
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
                                                        let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                                                        loop_detected = true;
                                                        failed = true;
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
                                    if let Some(ref jid) = opts.job_id {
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
                                                        let claimed = opts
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
                                                                label = %rep_label,
                                                                reason = %reason,
                                                                "worker loop watchdog hard trigger on approval; aborting job (loop_detected)"
                                                            );
                                                            let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                                                            loop_detected = true;
                                                            failed = true;
                                                            final_output = Some(format!(
                                                                "⚠️ Worker aborted (loop_detected): {reason} on `{rep_label}` after pivot steer."
                                                            ));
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
                                                        let _ = self.cancel_turn_by_key(&opts.turn_key).await;
                                                        loop_detected = true;
                                                        failed = true;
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
                                            orchestrator_denials.push(denied);
                                        }
                                        PermissionHandlingOutcome::PolicyDenied(denied) => {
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
                                    let user_cancelled = interrupt_cancel_sent
                                        || self
                                            .active_turns
                                            .lock()
                                            .await
                                            .get(&opts.turn_key)
                                            .map(|m| m.user_cancelled)
                                            .unwrap_or(false);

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
                                        if user_cancelled {
                                            cancelled = true;
                                            final_output = Some("🚫 Turn cancelled.".to_string());
                                        } else if recovery_attempt == 0
                                            && backend_cfg.kind == BackendKind::Acp
                                            && (!orchestrator_denials.is_empty()
                                                || !policy_denials.is_empty())
                                        {
                                            trigger_denial_recovery = true;
                                        } else if !orchestrator_denials.is_empty()
                                            || !prior_orchestrator_denials.is_empty()
                                        {
                                            let eff_denials = if !orchestrator_denials.is_empty() {
                                                &orchestrator_denials
                                            } else {
                                                &prior_orchestrator_denials
                                            };
                                            let pairs: Vec<(String, String)> = eff_denials
                                                .iter()
                                                .map(|d| (d.tool_name.clone(), d.title.clone()))
                                                .collect();
                                            warn!(
                                                profile = %self.profile_name,
                                                chat_id,
                                                turn_id,
                                                recovery_attempt,
                                                denials = ?pairs,
                                                stop_reason = ?stop_reason,
                                                "turn ended with empty text after orchestrator permission denial; sending actionable notice"
                                            );
                                            final_output = Some(
                                                format_orchestrator_empty_turn_notice(
                                                    &self.profile_name,
                                                    &pairs,
                                                ),
                                            );
                                        } else if !policy_denials.is_empty()
                                            || !prior_policy_denials.is_empty()
                                        {
                                            let eff_denials = if !policy_denials.is_empty() {
                                                &policy_denials
                                            } else {
                                                &prior_policy_denials
                                            };
                                            let pairs: Vec<(String, String)> = eff_denials
                                                .iter()
                                                .map(|d| (d.tool_name.clone(), d.title.clone()))
                                                .collect();
                                            warn!(
                                                profile = %self.profile_name,
                                                chat_id,
                                                turn_id,
                                                recovery_attempt,
                                                denials = ?pairs,
                                                stop_reason = ?stop_reason,
                                                "turn ended with empty text after policy permission denial; sending actionable notice"
                                            );
                                            final_output =
                                                Some(format_policy_denial_empty_turn_notice(&pairs));
                                        } else if stop_reason == StopReason::Cancelled {
                                            cancelled = true;
                                            final_output = Some("🚫 Turn cancelled.".to_string());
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
                                        if stop_reason == StopReason::Cancelled
                                            && (user_cancelled
                                                || (orchestrator_denials.is_empty()
                                                    && prior_orchestrator_denials.is_empty()))
                                        {
                                            cancelled = true;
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
                                    failed = true;
                                    final_output =
                                        Some(format!("⚠️ Backend `{backend_id}` error: `{message}`"));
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

                if trigger_denial_recovery
                    && !cancelled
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
                    let recovery_prompt = format_permission_denial_recovery_prompt(
                        &self.profile_name,
                        is_orch,
                        active_denials,
                    );
                    info!(
                        profile = %self.profile_name,
                        chat_id,
                        turn_id,
                        orchestrator = is_orch,
                        denials = ?active_denials,
                        "empty turn after permission denial; sending 1 automatic silent recovery follow-up on warm ACP session"
                    );
                    prior_orchestrator_denials = orchestrator_denials;
                    prior_policy_denials = policy_denials;
                    current_input = PromptInput {
                        text: recovery_prompt,
                        attachments: Vec::new(),
                    };
                    continue;
                }

                if final_output.is_none() && !cancelled && !timed_out && rate_limited.is_none() {
                    if let Ok(Err(err)) = prompt_res {
                        failed = true;
                        final_output = Some(format!("⚠️ Backend `{backend_id}` error: `{err}`"));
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
                        tg.send_long_message_in_thread(chat_id, &notice, ph_id, reply_to, thread_id)
                            .await?;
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
                        let prompt_str = prompt_input.text.clone();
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
                if opts.send_final_reply_to_telegram {
                    if let Some(ref tg) = self.tg {
                        let ph_id = *placeholder_id.lock().await;
                        tg.send_long_message_in_thread(
                            chat_id,
                            &reply_text,
                            ph_id,
                            reply_to,
                            thread_id,
                        )
                        .await?;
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
                });
            }
            return Ok(BackgroundJobRunResult {
                output: None,
                timed_out,
                cancelled,
                failed,
                empty_output: true,
                loop_detected,
                backend_id: backend_id.clone(),
                tool_calls,
                session: if opts.close_session_on_finish {
                    None
                } else {
                    Some(handle)
                },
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
            let hint = format_orchestrator_denial_hint(&self.profile_name, &tool_name, &title);
            let reason = describe_orchestrator_denial_reason(
                &self.profile_name,
                &tool_name,
                &tool_kind,
                &title,
                &raw_input,
                &allowed_tau_exes,
            );
            info!(
                profile = %self.profile_name,
                chat_id,
                tool = %tool_name,
                tool_kind = %tool_kind,
                decision = ?decision,
                reason = %reason,
                hint = %hint,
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
                    PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                        tool_name,
                        title,
                        reason,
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
                    return PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                        tool_name,
                        title,
                        reason,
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
                        PermissionHandlingOutcome::PolicyHandled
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
                        let reason = format!(
                            "failed sending Telegram approval prompt for tool '{tool_name}' ({title}); denied fail-closed"
                        );
                        PermissionHandlingOutcome::PolicyDenied(DeniedToolCall {
                            tool_name,
                            title,
                            reason,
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
