//! Self-Healing Phase 1: deterministic bug signal ingestion, deduplication, PII-safe
//! Kanban bug-card filing, `[FRICTION: ...]` parsing, and doctor auto-close tracking.
//!
//! All bugs are tracked per `driver` (`acp`, `claude_stream_json`, `codex_jsonl`, `headless_cli`)
//! in addition to `backend` so low-traffic paths (like `claude_pro`) surface immediately rather
//! than being drowned out by high-traffic defaults.
//!
//! Self-heal and bug-tracker code itself is NOT exempt from bug cards: failures in `self_heal*`
//! or `bugs.rs` still file deduplicated cards (tagged `risk:high`).

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::agy_perms::is_orchestrator_allowed_tau_command_line;
use crate::board::{BoardStore, CreateTaskInput};
use crate::config::{BackendConfig, BackendKind, ResolvedConfig};
use crate::db::{unix_now, BugSignalRow, Db};
use crate::report::{collect_current_os_usernames, scan_text_for_pii, strip_ansi_and_control};

pub const SIGNAL_WORKER_FAILURE: &str = "worker_failure";
pub const SIGNAL_PERMISSION_DENIAL: &str = "permission_denial";
pub const SIGNAL_HINT_DRIFT: &str = "hint_drift";
pub const SIGNAL_DOCTOR: &str = "doctor";
pub const SIGNAL_FRICTION: &str = "friction";
pub const SIGNAL_CI_FAILURE: &str = "ci_failure";
pub const SIGNAL_SELFTEST: &str = "selftest";
pub const SIGNAL_PARITY: &str = "parity";
pub const SIGNAL_CANARY: &str = "canary";
pub const SIGNAL_DETECTOR: &str = "detector";

pub const MAX_FRICTION_TAGS_PER_JOB: usize = 3;
pub const FRICTION_WINDOW_SECS: i64 = 7 * 86_400;
pub const WORKER_RETRYABLE_WINDOW_SECS: i64 = 86_400;
pub const PERMISSION_FRICTION_WINDOW_SECS: i64 = 7 * 86_400;
pub const DOCTOR_AUTO_CLOSE_STREAK: u32 = 2;
pub const REPEAT_COMMENT_COOLDOWN_SECS: i64 = 3600;
pub const REOPEN_COOLDOWN_SECS: i64 = 6 * 3600;
pub const BUG_SIGNAL_RETENTION_SECS: i64 = 30 * 86_400;

const BUG_LAST_COMMENT_PREFIX: &str = "self_heal:bug_last_comment:";
const BUG_LAST_REOPEN_PREFIX: &str = "self_heal:bug_last_reopen:";
const BUG_LAST_PRUNE_KEY: &str = "self_heal:bug_last_prune_ts";

const MAX_EXCERPT_CHARS: usize = 600;
const MAX_TITLE_CHARS: usize = 120;

/// Returns `true` if `origin` uses the daemon-reserved `self_heal:*` namespace.
pub fn is_reserved_self_heal_origin(origin: &str) -> bool {
    origin.trim().to_ascii_lowercase().starts_with("self_heal:")
}

/// Returns `true` if `label` is a daemon/owner-reserved self-heal trigger label (`p0`, `signal:*`).
/// Local non-`untrusted:*` agents may label cards `bug` and `ux`.
pub fn is_reserved_self_heal_add_label(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    lower == "p0" || lower.starts_with("signal:")
}

/// Returns `true` if `origin` marks an untrusted external origin (`untrusted:*`).
pub fn is_untrusted_card_origin(origin: Option<&str>) -> bool {
    origin
        .map(|o| o.trim().to_ascii_lowercase().starts_with("untrusted:"))
        .unwrap_or(false)
}

/// Normalize a structured `[FRICTION: <slug> | <detail>]` tag into `(Some(slug), detail)`,
/// or `(None, raw)` when no `|` separator is present.
pub fn parse_friction_slug_and_detail(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim();
    if let Some((left, right)) = trimmed.split_once('|') {
        let mut slug = String::with_capacity(left.len());
        let mut prev_dash = false;
        for ch in left.trim().chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_dash = false;
            } else if !prev_dash && !slug.is_empty() {
                slug.push('-');
                prev_dash = true;
            }
        }
        let slug = slug.trim_matches('-').to_string();
        let detail = right.trim().to_string();
        if !slug.is_empty() {
            return (
                Some(slug),
                if detail.is_empty() {
                    left.trim().to_string()
                } else {
                    detail
                },
            );
        }
    }
    (None, trimmed.to_string())
}

/// Returns `true` if `label` is a self-heal stop/guardrail label that agents must not remove.
pub fn is_reserved_self_heal_stop_label(label: &str) -> bool {
    matches!(
        label.trim().to_ascii_lowercase().as_str(),
        "needs-owner"
            | "heal-exhausted"
            | "heal-reverted"
            | "self-heal-ready"
            | "needs-owner-approval"
            | "signal:detector"
    )
}

/// Canonical driver name tracked on every bug signal and card (`driver:<name>`).
pub fn driver_name_for_backend(backend: &BackendConfig) -> &'static str {
    if backend.is_claude_stream_json_backend() {
        "claude_stream_json"
    } else if backend.kind == BackendKind::HeadlessCli {
        match backend.protocol.as_deref() {
            Some("codex_jsonl") => "codex_jsonl",
            Some("agy_stream_json") => "agy_stream_json",
            _ => "headless_cli",
        }
    } else {
        "acp"
    }
}

/// Normalize a raw error/diagnostic message for deterministic fingerprinting:
/// strips ISO timestamps, job IDs, card IDs, UUIDs, filesystem paths, and raw digit runs,
/// collapsing whitespace and lowercasing so repeat occurrences of the same root cause merge.
pub fn normalize_signal_message(msg: &str) -> String {
    let cleaned = strip_ansi_and_control(msg, 2000);
    let mut out = String::with_capacity(cleaned.len());
    let mut tokens = Vec::new();
    for raw_tok in cleaned.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '`'));
        if tok.is_empty() {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if is_timestamp_token(&lower) {
            tokens.push("<ts>".to_string());
            continue;
        }
        if is_job_or_card_id(&lower) {
            tokens.push("<id>".to_string());
            continue;
        }
        if is_uuid_like(&lower) {
            tokens.push("<uuid>".to_string());
            continue;
        }
        if is_path_like(tok) {
            tokens.push("<path>".to_string());
            continue;
        }
        // Strip digits within remaining tokens (e.g. `line:123` -> `line:<n>`, `5321ms` -> `<n>ms`)
        let mut stripped = String::with_capacity(lower.len());
        let mut in_digits = false;
        for ch in lower.chars() {
            if ch.is_ascii_digit() {
                if !in_digits {
                    stripped.push_str("<n>");
                    in_digits = true;
                }
            } else {
                in_digits = false;
                stripped.push(ch);
            }
        }
        if !stripped.is_empty() {
            tokens.push(stripped);
        }
    }
    for (i, t) in tokens.into_iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&t);
    }
    out
}

fn is_timestamp_token(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    // YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS...
    if bytes.len() >= 10
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // HH:MM:SS(.sss)?Z?
    if bytes.len() >= 8
        && bytes[0..2].iter().all(|b| b.is_ascii_digit())
        && bytes[2] == b':'
        && bytes[3..5].iter().all(|b| b.is_ascii_digit())
        && bytes[5] == b':'
        && bytes[6..8].iter().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

fn is_job_or_card_id(lower: &str) -> bool {
    for prefix in ["job-", "card-", "trig-"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.len() >= 6 && rest.chars().all(|c| c.is_ascii_hexdigit()) {
                return true;
            }
        }
    }
    false
}

fn is_uuid_like(lower: &str) -> bool {
    let parts: Vec<&str> = lower.split('-').collect();
    parts.len() == 5
        && parts[0].len() == 8
        && parts[1].len() == 4
        && parts[2].len() == 4
        && parts[3].len() == 4
        && parts[4].len() == 12
        && parts
            .iter()
            .all(|p| p.chars().all(|c| c.is_ascii_hexdigit()))
}

fn is_path_like(tok: &str) -> bool {
    if tok.starts_with('/') || tok.starts_with("~/") || tok.starts_with("./") || tok.starts_with("../") {
        return tok.len() > 2 && tok.contains('/');
    }
    if tok.contains("/Users/")
        || tok.contains("/home/")
        || tok.contains("/tmp/")
        || tok.contains("/var/")
        || tok.contains(".tau-jobs/")
    {
        return true;
    }
    false
}

/// Deterministic SHA-256 fingerprint over `kind | driver | normalized_msg | source_hint`.
pub fn compute_fingerprint(kind: &str, driver: &str, msg: &str, source_hint: &str) -> String {
    let norm_msg = normalize_signal_message(msg);
    let norm_hint = source_hint.trim().to_ascii_lowercase();
    let payload = format!(
        "{}|{}|{}|{}",
        kind.trim().to_ascii_lowercase(),
        driver.trim().to_ascii_lowercase(),
        norm_msg,
        norm_hint
    );
    hex::encode(Sha256::digest(payload.as_bytes()))
}

/// Sanitize an evidence path so it never embeds `/Users/<user>` or `/home/<user>` PII.
/// Preserves `.tau-jobs/...` relative suffixes whenever present.
pub fn sanitize_evidence_ref(evidence_ref: &str, os_usernames: &[String]) -> String {
    let trimmed = evidence_ref.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let candidate = if let Some(idx) = trimmed.find(".tau-jobs/") {
        trimmed[idx..].to_string()
    } else if let Some(idx) = trimmed.find(".agents/") {
        trimmed[idx..].to_string()
    } else {
        trimmed.to_string()
    };
    let findings = scan_text_for_pii(&candidate, "evidence_ref", os_usernames);
    if findings.is_empty() {
        candidate
    } else {
        // Keep only the basename if safe, otherwise redact completely.
        if let Some(base) = Path::new(&candidate).file_name().and_then(|s| s.to_str()) {
            let base_ref = format!(".tau-jobs/{base}");
            if scan_text_for_pii(&base_ref, "evidence_ref", os_usernames).is_empty() {
                return base_ref;
            }
        }
        "<redacted-evidence-ref>".to_string()
    }
}

/// Pass `excerpt` through the `report.rs` zero-PII/secret gate.
///
/// Returns `(safe_evidence_ref, safe_excerpt)`. If the PII gate rejects the excerpt, falls back
/// to storing ONLY the safe `.tau-jobs/` evidence path (never the rejected excerpt).
pub fn scrub_evidence_excerpt(
    excerpt: &str,
    evidence_ref: &str,
    os_usernames: &[String],
) -> (String, String) {
    let safe_ref = sanitize_evidence_ref(evidence_ref, os_usernames);
    let cleaned = strip_ansi_and_control(excerpt, MAX_EXCERPT_CHARS);
    if cleaned.is_empty() {
        return (safe_ref, String::new());
    }
    let findings = scan_text_for_pii(&cleaned, "bug_excerpt", os_usernames);
    if findings.is_empty() {
        (safe_ref, cleaned)
    } else if !safe_ref.is_empty() {
        (safe_ref.clone(), format!("evidence: {safe_ref}"))
    } else {
        (String::new(), "<redacted by zero-PII gate>".to_string())
    }
}

/// Deterministic risk tier classifier (`low` | `medium` | `high`) based on signal kind and source hint.
///
/// Note: `self_heal*` and `bugs.rs` are classified `high` (requires human approval before merge),
/// and are explicitly allowed to receive bug cards without exemption.
pub fn classify_risk_tier(kind: &str, source_hint: &str) -> &'static str {
    let hint_lower = source_hint.to_ascii_lowercase();
    const HIGH_RISK_TOKENS: &[&str] = &[
        "claude_perms",
        "agy_perms",
        "approval",
        "http.rs",
        "update.rs",
        "config.rs",
        "kanban.rs",
        "report.rs",
        "self_heal",
        "bugs.rs",
        "deploy/",
        ".github/",
        "install.sh",
        "cargo.toml",
        "cargo.lock",
        "security.md",
        "setting_sources",
        "auto_memory",
    ];
    if HIGH_RISK_TOKENS.iter().any(|t| hint_lower.contains(t)) {
        return "high";
    }
    match kind {
        SIGNAL_SELFTEST | SIGNAL_PERMISSION_DENIAL => "high",
        SIGNAL_HINT_DRIFT | SIGNAL_DOCTOR => "low",
        _ => "medium",
    }
}

/// Parse up to `MAX_FRICTION_TAGS_PER_JOB` `[FRICTION: ...]` annotations from a worker's output.
/// Ignores lines inside fenced code blocks (`` ``` ``), echoed worker preambles, and placeholder
/// examples (`<slug>` / `<detail>`) so quoted examples never fire false signals.
pub fn parse_worker_friction_tags(output: &str) -> Vec<String> {
    // Strip echoed `[Worker execution guidelines: ... .]` block if present.
    let cleaned_cow: std::borrow::Cow<'_, str> =
        if let Some(start) = output.find(crate::jobs::WORKER_PREAMBLE_MARKER) {
            let tail = &output[start..];
            if let Some(rel_end) = tail.find(".]") {
                let end = start + rel_end + 2;
                let mut s = String::with_capacity(output.len().saturating_sub(end - start));
                s.push_str(&output[..start]);
                s.push_str(&output[end..]);
                std::borrow::Cow::Owned(s)
            } else {
                std::borrow::Cow::Borrowed(output)
            }
        } else {
            std::borrow::Cow::Borrowed(output)
        };

    let mut tags = Vec::new();
    let mut in_fence = false;
    for raw_line in cleaned_cow.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut cursor = trimmed;
        while let Some(start) = cursor.find("[FRICTION:") {
            let rest = &cursor[start + "[FRICTION:".len()..];
            let Some(end) = rest.find(']') else {
                break;
            };
            let body = rest[..end].trim();
            let lower = body.to_ascii_lowercase();
            let is_placeholder = lower.contains("<slug>") || lower.contains("<detail>");
            if !body.is_empty()
                && !is_placeholder
                && !tags.iter().any(|t: &String| t.eq_ignore_ascii_case(body))
            {
                tags.push(body.to_string());
                if tags.len() >= MAX_FRICTION_TAGS_PER_JOB {
                    return tags;
                }
            }
            cursor = &rest[end + 1..];
        }
    }
    tags
}

/// Classify whether a worker failure output represents a non-retryable error class that should
/// file a bug card on its first occurrence (`exit 143`, parse error, spawn error, etc.).
pub fn classify_worker_failure_hint(
    status: &str,
    body: &str,
    tool_calls: u32,
    attempt: u8,
) -> (&'static str, bool) {
    let lower = body.to_ascii_lowercase();
    if status == "timed_out" {
        return ("timed_out", attempt >= 2);
    }
    if status == "loop_detected" {
        return ("loop_detected", true);
    }
    if status == "empty_after_tools" || (body.trim().is_empty() && tool_calls > 0) {
        return ("empty_after_tools", true);
    }
    if lower.contains("exit 143")
        || lower.contains("exited some(143)")
        || lower.contains("status 143")
        || lower.contains("code 143")
        || lower.contains("sigterm")
    {
        return ("exit_143", true);
    }
    if lower.contains("parse error")
        || lower.contains("failed to parse")
        || lower.contains("invalid json")
        || lower.contains("serde_json")
    {
        return ("parse_error", true);
    }
    if lower.contains("failed to spawn")
        || lower.contains("spawn error")
        || lower.contains("no such file or directory")
        || lower.contains("executable file not found")
    {
        return ("spawn_error", true);
    }
    if attempt >= 2 {
        return ("retry_lineage", true);
    }
    ("worker_failed", false)
}

/// Detect an unknown `tau` subcommand or clap exit-2 error in a tool output string.
/// Returns a concise normalized snippet describing the clap failure when detected.
pub fn detect_unknown_tau_subcommand_error(tool_output: &str) -> Option<String> {
    let trimmed = tool_output.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let has_clap_error = lower.contains("unrecognized subcommand")
        || (lower.contains("error: unexpected argument") && lower.contains("usage: tau"))
        || (lower.contains("usage: tau")
            && (lower.contains("exit code 2") || lower.contains("exited with code 2")));
    if !has_clap_error {
        return None;
    }
    // Extract the most diagnostic line (prefer the `error:` line).
    for line in trimmed.lines() {
        let l = line.trim();
        let ll = l.to_ascii_lowercase();
        if ll.starts_with("error:") && (ll.contains("subcommand") || ll.contains("unexpected argument")) {
            return Some(strip_ansi_and_control(l, 200));
        }
    }
    Some(strip_ansi_and_control(
        trimmed.lines().next().unwrap_or(trimmed),
        200,
    ))
}

/// Determine whether a denied tool call was **claimed as allowed** by orchestrator hints/docs:
/// - Reading/writing/editing `MEMORY.md`, `STATE.md`, `memory/**`, or the driver's auto-memory dir
/// - Running a single allowlisted tau subcommand in `ORCHESTRATOR_TAU_SUBCOMMANDS`
pub fn is_claimed_allowed_denial(
    tool_name: &str,
    raw_input: &serde_json::Value,
    workspace: &Path,
    auto_memory_dir: Option<&Path>,
) -> bool {
    let tool_lower = tool_name.trim().to_ascii_lowercase();
    let is_file_tool = matches!(
        tool_lower.as_str(),
        "read" | "write" | "edit" | "multiedit" | "read_file" | "write_file" | "edit_file"
    );
    if is_file_tool {
        let path_str = raw_input
            .get("file_path")
            .or_else(|| raw_input.get("path"))
            .or_else(|| raw_input.get("Path"))
            .or_else(|| raw_input.get("TargetFile"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if path_str.is_empty() {
            return false;
        }
        let path = Path::new(path_str);
        if let Some(auto_dir) = auto_memory_dir {
            if path.starts_with(auto_dir) {
                return true;
            }
        }
        // Historical job-f7e9ef58 class: Claude's built-in auto-memory path under `~/.claude/projects/.../memory/...`
        if path_str.contains("/.claude/projects/") && path_str.contains("/memory/") {
            return true;
        }
        let promised = [
            workspace.join("MEMORY.md"),
            workspace.join("STATE.md"),
            workspace.join("memory"),
        ];
        if promised.iter().any(|p| path == p || path.starts_with(p)) {
            return true;
        }
        // Relative paths inside workspace
        if matches!(path_str, "MEMORY.md" | "STATE.md") || path_str.starts_with("memory/") {
            return true;
        }
        return false;
    }

    let is_shell_tool = matches!(
        tool_lower.as_str(),
        "bash" | "run_command" | "shell" | "execute" | "command"
    );
    if is_shell_tool {
        let cmd = raw_input
            .get("command")
            .or_else(|| raw_input.get("CommandLine"))
            .or_else(|| raw_input.get("cmd"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if !cmd.is_empty() && is_orchestrator_allowed_tau_command_line(cmd, &[]) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
pub struct BugSignalInput {
    pub kind: String,
    pub profile: String,
    pub backend: String,
    pub driver: String,
    pub perms_hash: String,
    pub cli_version: String,
    pub tau_version: String,
    pub message: String,
    pub source_hint: String,
    pub evidence_ref: String,
    pub excerpt: String,
    /// Worker failure non-retryable class (`exit_143`, `parse_error`, `spawn_error`, etc.).
    pub non_retryable: bool,
    /// Permission denial on an action claimed as allowed by managed docs/skills.
    pub claimed_allowed: bool,
    /// Optional explicit priority override (`urgent` | `high` | `normal` | `low`).
    pub priority_override: Option<String>,
    /// Optional explicit fingerprint override (e.g. `doctor:<check>` or `parity:<backend>`).
    pub fingerprint_override: Option<String>,
    /// Optional timestamp override (for deterministic unit/replay tests).
    pub ts_override: Option<i64>,
    /// Optional extra labels beyond the standard set.
    pub extra_labels: Vec<String>,
}

impl BugSignalInput {
    pub fn new(
        kind: impl Into<String>,
        profile: impl Into<String>,
        backend: impl Into<String>,
        driver: impl Into<String>,
        message: impl Into<String>,
        source_hint: impl Into<String>,
    ) -> Self {
        Self {
            kind: kind.into(),
            profile: profile.into(),
            backend: backend.into(),
            driver: driver.into(),
            perms_hash: String::new(),
            cli_version: String::new(),
            tau_version: env!("CARGO_PKG_VERSION").to_string(),
            message: message.into(),
            source_hint: source_hint.into(),
            evidence_ref: String::new(),
            excerpt: String::new(),
            non_retryable: false,
            claimed_allowed: false,
            priority_override: None,
            fingerprint_override: None,
            ts_override: None,
            extra_labels: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BugSignalOutcome {
    pub signal_id: i64,
    pub fingerprint: String,
    pub occurrences_in_window: usize,
    pub threshold_met: bool,
    pub card_id: Option<String>,
    pub card_created: bool,
    pub card_commented: bool,
}

/// Record a bug signal in `bug_signals` and, once its threshold is met, file (or comment on)
/// ONE deduplicated bug card via `board.create` with `idempotency_key = "bug:<fingerprint>"`.
pub async fn record_bug_signal_and_maybe_file(
    db: &Db,
    board: Option<&BoardStore>,
    input: BugSignalInput,
    os_usernames: &[String],
) -> Result<BugSignalOutcome> {
    let now = input.ts_override.unwrap_or_else(unix_now);
    let fingerprint = input
        .fingerprint_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            if input.kind == SIGNAL_FRICTION {
                if let (Some(slug), _) = parse_friction_slug_and_detail(&input.message) {
                    return compute_fingerprint(
                        SIGNAL_FRICTION,
                        "slug",
                        &slug,
                        &input.source_hint,
                    );
                }
            }
            compute_fingerprint(&input.kind, &input.driver, &input.message, &input.source_hint)
        });

    let (safe_ref, safe_excerpt) =
        scrub_evidence_excerpt(&input.excerpt, &input.evidence_ref, os_usernames);

    let signal_id = db
        .record_bug_signal(BugSignalRow {
            id: 0,
            ts: now,
            kind: input.kind.clone(),
            profile: input.profile.clone(),
            backend: input.backend.clone(),
            driver: input.driver.clone(),
            perms_hash: input.perms_hash.clone(),
            cli_version: input.cli_version.clone(),
            tau_version: input.tau_version.clone(),
            fingerprint: fingerprint.clone(),
            evidence_ref: safe_ref.clone(),
            excerpt: safe_excerpt.clone(),
        })
        .await?;

    // M5: Periodic bounded retention pruning (>30d bug_signals & expired/old self_heal_approvals).
    let last_prune = db
        .get_kv(BUG_LAST_PRUNE_KEY.to_string())
        .await
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0);
    if now.saturating_sub(last_prune) >= 86_400 {
        let cutoff = now - BUG_SIGNAL_RETENTION_SECS;
        let _ = db.prune_old_bug_signals(cutoff).await;
        let _ = db.prune_old_self_heal_approvals(cutoff).await;
        let _ = db.set_kv(BUG_LAST_PRUNE_KEY.to_string(), now.to_string()).await;
    }

    let (occurrences, threshold_met) = match input.kind.as_str() {
        SIGNAL_FRICTION => {
            let distinct = db
                .count_distinct_evidence_for_fingerprint_since(
                    fingerprint.clone(),
                    now - FRICTION_WINDOW_SECS,
                )
                .await?;
            (distinct, distinct >= 2)
        }
        SIGNAL_WORKER_FAILURE => {
            let count = db
                .count_bug_signals_for_fingerprint_since(
                    fingerprint.clone(),
                    now - WORKER_RETRYABLE_WINDOW_SECS,
                )
                .await?;
            (count, input.non_retryable || count >= 2)
        }
        SIGNAL_PERMISSION_DENIAL => {
            let count = db
                .count_bug_signals_for_fingerprint_since(
                    fingerprint.clone(),
                    now - PERMISSION_FRICTION_WINDOW_SECS,
                )
                .await?;
            (count, input.claimed_allowed || count >= 3)
        }
        _ => {
            let count = db
                .count_bug_signals_for_fingerprint_since(
                    fingerprint.clone(),
                    now - PERMISSION_FRICTION_WINDOW_SECS,
                )
                .await?;
            (count.max(1), true)
        }
    };

    if !threshold_met {
        return Ok(BugSignalOutcome {
            signal_id,
            fingerprint,
            occurrences_in_window: occurrences,
            threshold_met: false,
            card_id: None,
            card_created: false,
            card_commented: false,
        });
    }

    let Some(store) = board else {
        return Ok(BugSignalOutcome {
            signal_id,
            fingerprint,
            occurrences_in_window: occurrences,
            threshold_met: true,
            card_id: None,
            card_created: false,
            card_commented: false,
        });
    };

    let idemp_key = format!("bug:{fingerprint}");
    let risk_tier = classify_risk_tier(&input.kind, &input.source_hint);

    if let Some(existing) = store.find_by_idempotency_key(&idemp_key)? {
        if !input.backend.trim().is_empty() {
            let _ = store.add_label(&existing.id, &format!("backend:{}", input.backend.trim()));
        }
        if !input.driver.trim().is_empty() {
            let _ = store.add_label(&existing.id, &format!("driver:{}", input.driver.trim()));
        }

        // M5: Rate-limit reopening done/archived cards (and never auto-reopen reverted cards).
        if matches!(existing.status.as_str(), "done" | "archived") {
            let is_reverted = existing
                .labels
                .iter()
                .any(|l| l.eq_ignore_ascii_case("heal-reverted"));
            if !is_reverted {
                let reopen_key = format!("{BUG_LAST_REOPEN_PREFIX}{}", existing.id);
                let last_reopen = db
                    .get_kv(reopen_key.clone())
                    .await
                    .ok()
                    .flatten()
                    .and_then(|s| s.trim().parse::<i64>().ok());
                let completed_at = store.task_completed_at(&existing.id).ok().flatten();
                let within_reopen_cooldown = last_reopen
                    .is_some_and(|ts| now >= ts && now.saturating_sub(ts) < REOPEN_COOLDOWN_SECS);
                let within_close_cooldown = completed_at
                    .is_some_and(|ts| now >= ts && now.saturating_sub(ts) < REOPEN_COOLDOWN_SECS);
                if !within_reopen_cooldown && !within_close_cooldown {
                    let _ = store.set_status(
                        &existing.id,
                        "ready",
                        "self-heal",
                        Some("Re-opened after signal recurred"),
                    );
                    let _ = db.set_kv(reopen_key, now.to_string()).await;
                }
            }
        }

        // M5: Rate-limit repeat comments on the same card (max 1 per hour).
        let comment_key = format!("{BUG_LAST_COMMENT_PREFIX}{}", existing.id);
        let last_comment = db
            .get_kv(comment_key.clone())
            .await
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<i64>().ok());
        let allow_comment = match last_comment {
            Some(ts) => now.saturating_sub(ts) >= REPEAT_COMMENT_COOLDOWN_SECS,
            None => true,
        };
        let card_commented = if allow_comment {
            let comment = format_repeat_comment(
                occurrences,
                &input.backend,
                &input.driver,
                &safe_ref,
                &safe_excerpt,
            );
            store.comment(&existing.id, "self-heal", &comment)?;
            let _ = db.set_kv(comment_key, now.to_string()).await;
            true
        } else {
            false
        };

        return Ok(BugSignalOutcome {
            signal_id,
            fingerprint,
            occurrences_in_window: occurrences,
            threshold_met: true,
            card_id: Some(existing.id),
            card_created: false,
            card_commented,
        });
    }

    let priority = input
        .priority_override
        .clone()
        .unwrap_or_else(|| match input.kind.as_str() {
            SIGNAL_SELFTEST => "urgent".to_string(),
            SIGNAL_PARITY | SIGNAL_CI_FAILURE => "high".to_string(),
            _ => "normal".to_string(),
        });

    let mut label_set: BTreeSet<String> = BTreeSet::new();
    label_set.insert("bug".to_string());
    label_set.insert(format!("signal:{}", input.kind.trim()));
    if !input.driver.trim().is_empty() {
        label_set.insert(format!("driver:{}", input.driver.trim()));
    }
    if !input.backend.trim().is_empty() {
        label_set.insert(format!("backend:{}", input.backend.trim()));
    }
    label_set.insert(format!("risk:{risk_tier}"));
    if priority == "urgent" {
        label_set.insert("p0".to_string());
    }
    for extra in &input.extra_labels {
        let trimmed = extra.trim();
        if !trimmed.is_empty()
            && scan_text_for_pii(trimmed, "bug_label", os_usernames).is_empty()
        {
            label_set.insert(trimmed.to_string());
        }
    }

    let title = build_safe_card_title(&input, os_usernames);
    let notes = build_safe_card_notes(
        &input,
        &fingerprint,
        &safe_ref,
        &safe_excerpt,
        risk_tier,
        os_usernames,
    );

    let card = store.create(CreateTaskInput {
        title,
        notes,
        status: Some("ready".to_string()),
        assignee: "self-heal".to_string(),
        priority: Some(priority),
        origin: Some(format!("self_heal:{}", input.kind)),
        idempotency_key: Some(idemp_key),
        labels: label_set.into_iter().collect(),
        actor: Some("self-heal".to_string()),
        ..Default::default()
    })?;

    Ok(BugSignalOutcome {
        signal_id,
        fingerprint,
        occurrences_in_window: occurrences,
        threshold_met: true,
        card_id: Some(card.id),
        card_created: true,
        card_commented: false,
    })
}

fn scrub_inline_field(val: &str, os_usernames: &[String]) -> String {
    let cleaned = strip_ansi_and_control(val, 160);
    if cleaned.is_empty() {
        return String::new();
    }
    if scan_text_for_pii(&cleaned, "bug_field", os_usernames).is_empty() {
        cleaned
    } else {
        "<redacted>".to_string()
    }
}

fn build_safe_card_title(input: &BugSignalInput, os_usernames: &[String]) -> String {
    let (_, scrubbed_msg) = scrub_evidence_excerpt(&input.message, "", os_usernames);
    let safe_hint = scrub_inline_field(&input.source_hint, os_usernames);
    let safe_driver = scrub_inline_field(&input.driver, os_usernames);
    let safe_backend = scrub_inline_field(&input.backend, os_usernames);
    let summary_part = if scrubbed_msg.is_empty() || scrubbed_msg.starts_with("<redacted") {
        safe_hint.clone()
    } else {
        scrubbed_msg
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let raw = format!(
        "[bug/{}] {}: {}",
        input.kind,
        if safe_backend.is_empty() {
            &safe_driver
        } else {
            &safe_backend
        },
        summary_part
    );
    let truncated: String = raw.chars().take(MAX_TITLE_CHARS).collect();
    if scan_text_for_pii(&truncated, "bug_title", os_usernames).is_empty() {
        truncated
    } else {
        format!("[bug/{}] {} ({})", input.kind, safe_driver, safe_hint)
    }
}

fn build_safe_card_notes(
    input: &BugSignalInput,
    fingerprint: &str,
    safe_ref: &str,
    safe_excerpt: &str,
    risk_tier: &str,
    os_usernames: &[String],
) -> String {
    let safe_driver = scrub_inline_field(&input.driver, os_usernames);
    let safe_backend = scrub_inline_field(&input.backend, os_usernames);
    let safe_profile = scrub_inline_field(&input.profile, os_usernames);
    let safe_hint = scrub_inline_field(&input.source_hint, os_usernames);
    let safe_cli_ver = scrub_inline_field(&input.cli_version, os_usernames);
    let mut lines = vec![
        format!("fingerprint: `{fingerprint}`"),
        format!("kind: `{}` | driver: `{safe_driver}` | backend: `{safe_backend}` | profile: `{safe_profile}`", input.kind),
        format!("source_hint: `{safe_hint}` | risk: `{risk_tier}` | tau_version: `{}`", input.tau_version),
    ];
    if !input.perms_hash.trim().is_empty() {
        lines.push(format!("perms_hash: `{}`", input.perms_hash.trim()));
    }
    if !safe_cli_ver.is_empty() {
        lines.push(format!("cli_version: `{safe_cli_ver}`"));
    }
    if !safe_ref.is_empty() {
        lines.push(format!("evidence: `{safe_ref}`"));
    }
    if !safe_excerpt.is_empty() {
        lines.push(String::new());
        lines.push("Excerpt (zero-PII gated):".to_string());
        lines.push(safe_excerpt.to_string());
    }
    lines.join("\n")
}

fn format_repeat_comment(
    occurrences: usize,
    backend: &str,
    driver: &str,
    safe_ref: &str,
    safe_excerpt: &str,
) -> String {
    let mut parts = vec![format!(
        "repeat hit #{occurrences} (backend={backend}, driver={driver})"
    )];
    if !safe_ref.is_empty() {
        parts.push(format!("evidence={safe_ref}"));
    }
    if !safe_excerpt.is_empty() {
        let preview: String = safe_excerpt.chars().take(240).collect();
        parts.push(format!("excerpt: {preview}"));
    }
    parts.join(" | ")
}

/// Convenience helper for daemon paths: honors `cfg.raw.self_heal.mode.detect_enabled()` and
/// opens `board.sqlite` from `cfg.resolve_board_db_path()`.
pub async fn maybe_record_signal_for_config(
    cfg: &ResolvedConfig,
    db: &Db,
    input: BugSignalInput,
) -> Option<BugSignalOutcome> {
    if !cfg.raw.self_heal.mode.detect_enabled() {
        return None;
    }
    let board = cfg
        .resolve_board_db_path()
        .ok()
        .and_then(|p| BoardStore::open(&p).ok());
    let usernames = collect_current_os_usernames();
    record_bug_signal_and_maybe_file(db, board.as_ref(), input, &usernames)
        .await
        .ok()
}

/// Record a `tau doctor` check PASS/WARN/FAIL outcome.
/// - WARN/FAIL: resets OK streak to 0 and files/comments `doctor:<check_name>`.
/// - PASS: increments OK streak; auto-closes open `bug:doctor:<check_name>` card after
///   2 consecutive OK runs.
pub async fn record_doctor_check_outcome(
    db: &Db,
    board: Option<&BoardStore>,
    check_name: &str,
    is_ok: bool,
    detail: &str,
    os_usernames: &[String],
) -> Result<Option<String>> {
    let kv_key = format!("self_heal:doctor_ok_streak:{check_name}");
    let fp = format!("doctor:{check_name}");
    let idemp_key = format!("bug:{fp}");

    if !is_ok {
        let _ = db.set_kv(kv_key, "0".to_string()).await;
        let mut input = BugSignalInput::new(
            SIGNAL_DOCTOR,
            "hub",
            "hub",
            "hub",
            detail.to_string(),
            format!("doctor:{check_name}"),
        );
        input.fingerprint_override = Some(fp);
        input.excerpt = detail.to_string();
        let out = record_bug_signal_and_maybe_file(db, board, input, os_usernames).await?;
        return Ok(out.card_id);
    }

    let prev_streak: u32 = db
        .get_kv(kv_key.clone())
        .await?
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let next_streak = prev_streak.saturating_add(1);
    let _ = db.set_kv(kv_key, next_streak.to_string()).await;

    if next_streak >= DOCTOR_AUTO_CLOSE_STREAK {
        if let Some(store) = board {
            if let Some(card) = store.find_by_idempotency_key(&idemp_key)? {
                if !matches!(card.status.as_str(), "done" | "archived") {
                    let _ = store.set_status(
                        &card.id,
                        "done",
                        "self-heal",
                        Some(&format!(
                            "Auto-closed after {next_streak} consecutive OK doctor runs for `{check_name}`"
                        )),
                    );
                    return Ok(Some(card.id));
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn fingerprint_normalizes_digits_paths_job_ids_and_timestamps() {
        let fp1 = compute_fingerprint(
            SIGNAL_WORKER_FAILURE,
            "claude_stream_json",
            "2026-12-20T12:00:01Z job-447e7796 failed at /Users/alice/ws/.tau-jobs/job-447e7796.md with exit 143",
            "exit_143",
        );
        let fp2 = compute_fingerprint(
            SIGNAL_WORKER_FAILURE,
            "claude_stream_json",
            "2026-12-21T08:15:44Z job-99aa11bb failed at /home/bob/proj/.tau-jobs/job-99aa11bb.md with exit 143",
            "exit_143",
        );
        assert_eq!(fp1, fp2);

        // Different driver produces a distinct fingerprint
        let fp_acp = compute_fingerprint(
            SIGNAL_WORKER_FAILURE,
            "acp",
            "2026-12-21T08:15:44Z job-99aa11bb failed at /home/bob/proj/.tau-jobs/job-99aa11bb.md with exit 143",
            "exit_143",
        );
        assert_ne!(fp1, fp_acp);
    }

    #[test]
    fn pii_gate_falls_back_to_tau_jobs_path_when_excerpt_contains_secret_or_user() {
        let users = vec!["alice".to_string()];
        let fake_tok = format!(
            "{}{}{}",
            "sk", "-ant-api03-", "abcdefghijklmnopqrstuvwxyz0123456789"
        );
        let raw_excerpt = format!("failed with token {fake_tok} in /Users/alice/ws");
        let (safe_ref, safe_excerpt) = scrub_evidence_excerpt(
            &raw_excerpt,
            "/Users/alice/ws/.tau-jobs/job-1234abcd.md",
            &users,
        );
        assert_eq!(safe_ref, ".tau-jobs/job-1234abcd.md");
        assert_eq!(safe_excerpt, "evidence: .tau-jobs/job-1234abcd.md");
        assert!(!safe_excerpt.contains("api03"));
        assert!(!safe_excerpt.contains("alice"));
    }

    #[test]
    fn parses_up_to_three_friction_tags_ignoring_code_fences() {
        let output = r#"
Finished the check.
```text
[FRICTION: quoted example inside fence must be ignored]
```
[FRICTION: first pain point]
[FRICTION: second pain point]
[FRICTION: third pain point]
[FRICTION: fourth pain point exceeds cap]
"#;
        let tags = parse_worker_friction_tags(output);
        assert_eq!(
            tags,
            vec![
                "first pain point".to_string(),
                "second pain point".to_string(),
                "third pain point".to_string()
            ]
        );
    }

    #[test]
    fn self_heal_and_bugs_paths_are_not_exempt_and_get_high_risk() {
        assert_eq!(classify_risk_tier(SIGNAL_WORKER_FAILURE, "src/self_heal.rs"), "high");
        assert_eq!(classify_risk_tier(SIGNAL_WORKER_FAILURE, "src/bugs.rs"), "high");
    }

    #[tokio::test]
    async fn friction_files_card_at_two_distinct_jobs_and_fingerprints_on_slug() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        // Two distinct jobs with different wording/drivers but the same normalized `<slug>`
        // must coalesce onto one fingerprint and file at threshold == 2.
        let samples = [
            (
                ".tau-jobs/job-aaaa1111.md",
                "claude_pro",
                "claude_stream_json",
                "Quote Escape | double quotes rejected > operator",
            ),
            (
                ".tau-jobs/job-bbbb2222.md",
                "agy_neon_high",
                "acp",
                "quote-escape | different wording describing same double-quote friction",
            ),
            (
                ".tau-jobs/job-cccc3333.md",
                "codex",
                "codex_jsonl",
                "quote_escape | third occurrence appends repeat comment",
            ),
        ];
        for (idx, (job_ref, backend, driver, msg)) in samples.iter().enumerate() {
            let mut input = BugSignalInput::new(
                SIGNAL_FRICTION,
                "main",
                *backend,
                *driver,
                *msg,
                "worker_friction",
            );
            input.evidence_ref = (*job_ref).to_string();
            input.excerpt = (*msg).to_string();
            let out = record_bug_signal_and_maybe_file(&db, Some(&board), input, &[])
                .await
                .unwrap();
            match idx {
                0 => {
                    assert!(!out.threshold_met);
                    assert!(out.card_id.is_none());
                }
                1 => {
                    assert!(out.threshold_met);
                    assert!(out.card_created);
                    assert!(out.card_id.is_some());
                }
                _ => {
                    assert!(out.threshold_met);
                    assert!(!out.card_created);
                    assert!(out.card_commented);
                }
            }
        }
        let cards = board.list(None, None, Some("bug")).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].comments.len(), 1);
    }

    #[test]
    fn friction_slug_parser_and_echoed_preamble_filtering() {
        assert_eq!(
            parse_friction_slug_and_detail("  Quote_Escape! | detail text "),
            (Some("quote-escape".to_string()), "detail text".to_string())
        );
        assert_eq!(
            parse_friction_slug_and_detail("plain prose without pipe"),
            (None, "plain prose without pipe".to_string())
        );
        let echoed = "[Worker execution guidelines: append [FRICTION: <slug> | <detail>] on rough edges.]\n\nDone!\n[FRICTION: browser-pin | browser backend did not fall back]";
        let tags = parse_worker_friction_tags(echoed);
        assert_eq!(
            tags,
            vec!["browser-pin | browser backend did not fall back".to_string()]
        );
    }

    #[tokio::test]
    async fn doctor_signal_auto_closes_after_two_consecutive_ok_runs() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        let cid = record_doctor_check_outcome(
            &db,
            Some(&board),
            "workspace_docs",
            false,
            "managed block stale",
            &[],
        )
        .await
        .unwrap()
        .expect("card filed");
        assert_eq!(board.show(&cid).unwrap().status, "ready");

        // 1st OK run: still open
        record_doctor_check_outcome(&db, Some(&board), "workspace_docs", true, "ok", &[])
            .await
            .unwrap();
        assert_eq!(board.show(&cid).unwrap().status, "ready");

        // 2nd consecutive OK run: auto-closed
        record_doctor_check_outcome(&db, Some(&board), "workspace_docs", true, "ok", &[])
            .await
            .unwrap();
        assert_eq!(board.show(&cid).unwrap().status, "done");
    }

    #[tokio::test]
    async fn repeat_comments_and_reopenings_are_rate_limited_and_old_rows_pruned() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        let t0 = unix_now();
        let make_sig = |ts: i64| {
            let mut input = BugSignalInput::new(
                SIGNAL_DOCTOR,
                "hub",
                "hub",
                "hub",
                "managed block drift",
                "doctor:drift",
            );
            input.fingerprint_override = Some("doctor:drift".to_string());
            input.ts_override = Some(ts);
            input
        };

        // 1. Initial filing creates card (0 comments)
        let r1 = record_bug_signal_and_maybe_file(&db, Some(&board), make_sig(t0), &[])
            .await
            .unwrap();
        assert!(r1.card_created);
        let cid = r1.card_id.unwrap();
        assert_eq!(board.show(&cid).unwrap().created_by.as_deref(), Some("self-heal"));

        // 2. First repeat posts comment #1
        let r2 = record_bug_signal_and_maybe_file(&db, Some(&board), make_sig(t0 + 60), &[])
            .await
            .unwrap();
        assert!(r2.card_commented);
        assert_eq!(board.show(&cid).unwrap().comments.len(), 1);

        // 3. Immediate second repeat within 1h is rate-limited (no comment spam)
        let r3 = record_bug_signal_and_maybe_file(&db, Some(&board), make_sig(t0 + 120), &[])
            .await
            .unwrap();
        assert!(!r3.card_commented);
        assert_eq!(board.show(&cid).unwrap().comments.len(), 1);

        // 4. Repeat after >1h posts comment #2
        let r4 = record_bug_signal_and_maybe_file(
            &db,
            Some(&board),
            make_sig(t0 + REPEAT_COMMENT_COOLDOWN_SECS + 120),
            &[],
        )
        .await
        .unwrap();
        assert!(r4.card_commented);
        assert_eq!(board.show(&cid).unwrap().comments.len(), 2);

        // 5. Close card -> immediate recurrence within reopen cooldown does NOT reopen it!
        board.set_status(&cid, "done", "owner", Some("fixed")).unwrap();
        let _ = record_bug_signal_and_maybe_file(&db, Some(&board), make_sig(t0 + 200), &[])
            .await
            .unwrap();
        assert_eq!(board.show(&cid).unwrap().status, "done");

        // 6. Recurrence well after reopen cooldown (>6h) reopens it cleanly
        let _ = record_bug_signal_and_maybe_file(
            &db,
            Some(&board),
            make_sig(t0 + REOPEN_COOLDOWN_SECS + 500),
            &[],
        )
        .await
        .unwrap();
        assert_eq!(board.show(&cid).unwrap().status, "ready");

        // 7. Retention pruning deletes >30d bug_signals while keeping recent rows
        let old_ts = t0 - BUG_SIGNAL_RETENTION_SECS - 100;
        let mut old_sig = make_sig(old_ts);
        old_sig.fingerprint_override = Some("doctor:ancient".to_string());
        let _ = record_bug_signal_and_maybe_file(&db, None, old_sig, &[])
            .await
            .unwrap();
        let pruned = db
            .prune_old_bug_signals(t0 - BUG_SIGNAL_RETENTION_SECS)
            .await
            .unwrap();
        assert_eq!(pruned, 1);
    }
}
