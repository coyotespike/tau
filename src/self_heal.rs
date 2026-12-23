//! Self-Healing Phase 2 (`mode = "fix"`): deterministic risk classifier, board-event-driven
//! auto-trigger & dispatcher, isolated git worktree fix pipeline, daemon-run verification gates
//! (including real red/green test verification), fresh cross-model review & convergence mode,
//! owner-only SHA-bound Telegram approval cards, and kill switch / revert support.
//!
//! Security & guardrail invariants:
//! - Risk classification is 100% deterministic (paths + diff content), never delegated to an LLM.
//! - `self_heal*` and `bugs.rs` may receive bug cards and fix branches, and ALWAYS require owner approval.
//! - Verification gates are executed directly by the daemon; worker claims are never trusted.
//! - Review criteria are read from the base commit so a branch cannot weaken its own review.
//! - Approval cards are bound to exact `head_sha`, expire after 7 days, and are accepted ONLY from
//!   allowlisted Telegram callbacks (never CLI or HTTP agent endpoints).
//! - Merging a fix branch NEVER tags, pushes, runs `tau update`, or restarts the daemon.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::approval::escape_html;
use crate::board::{BoardCard, BoardStore};
use crate::config::{expand_tilde_str, ResolvedConfig, SelfHealConfig, SelfHealMode};
use crate::db::{unix_now, Db, SelfHealApprovalRow};
use crate::http::quiet_hours_defer_until;
use crate::jobs::{DelegateRequest, JobManager};
use crate::kanban::lint_prompt_is_compliant;
use crate::report::{collect_current_os_usernames, scan_text_for_pii};
use crate::session::ProfileRunner;
use crate::telegram::InlineButton;
use crate::update::ActiveJobInfo;
use crate::usage::{collect_usage_report, QuotaBucket};

pub const SELF_HEAL_KILL_SWITCH_KEY: &str = "self_heal:kill_switch";
pub const SELF_HEAL_NOTIFIER_CURSOR_KEY: &str = "self_heal:notifier_cursor";
pub const SELF_HEAL_FP_COOLDOWN_PREFIX: &str = "self_heal:fp_last_attempt:";
pub const SELF_HEAL_CARD_STATE_PREFIX: &str = "self_heal:card_state:";
pub const SELF_HEAL_ACTIVE_CARDS_KEY: &str = "self_heal:active_cards";
pub const SELF_HEAL_DAILY_COUNT_PREFIX: &str = "self_heal:daily_count:";
pub const SELF_HEAL_REVERTED_TIMESTAMPS_KEY: &str = "self_heal:reverted_merges";
pub const SELF_HEAL_LAST_PRUNE_KEY: &str = "self_heal:last_prune_ts";
const SELF_HEAL_DEFERRED_APPROVALS_KEY: &str = "self_heal:deferred_approvals";

/// Pending Telegram approval card deferred during hub `QuietHours` (delivered with full inline
/// buttons once quiet hours end).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeferredApprovalNotification {
    pub token: String,
    pub chat_id: i64,
    pub html: String,
    pub buttons: Vec<InlineButton>,
    pub deliver_after: i64,
}

/// Queue a Telegram approval card notification for delivery after `QuietHours` end.
pub async fn queue_deferred_approval_notification(
    db: &Db,
    item: DeferredApprovalNotification,
) -> Result<()> {
    let mut items = load_deferred_approval_notifications(db).await?;
    items.retain(|existing| existing.token != item.token);
    items.push(item);
    let json = serde_json::to_string(&items)?;
    db.set_kv(SELF_HEAL_DEFERRED_APPROVALS_KEY.to_string(), json)
        .await
}

/// Load all queued `QuietHours`-deferred approval card notifications.
pub async fn load_deferred_approval_notifications(
    db: &Db,
) -> Result<Vec<DeferredApprovalNotification>> {
    let Some(raw) = db
        .get_kv(SELF_HEAL_DEFERRED_APPROVALS_KEY.to_string())
        .await?
    else {
        return Ok(Vec::new());
    };
    Ok(serde_json::from_str(&raw).unwrap_or_default())
}

/// Partition deferred approval notifications into `(due_now, still_deferred)` at `now_unix`.
pub fn partition_due_deferred_approvals(
    items: Vec<DeferredApprovalNotification>,
    now_unix: i64,
) -> (
    Vec<DeferredApprovalNotification>,
    Vec<DeferredApprovalNotification>,
) {
    let mut due = Vec::new();
    let mut pending = Vec::new();
    for item in items {
        if now_unix >= item.deliver_after {
            due.push(item);
        } else {
            pending.push(item);
        }
    }
    (due, pending)
}

pub const SELF_HEAL_APPROVAL_TTL_SECS: i64 = 7 * 86_400;
pub const SELF_HEAL_RETENTION_SECS: i64 = 30 * 86_400;
pub const P0_DAILY_CAP_BONUS: usize = 2;
pub const CARGO_GATE_TIMEOUT_SECS: u64 = 600;
pub const GIT_CMD_TIMEOUT_SECS: u64 = 60;
pub const DAEMON_GATE_TOTAL_TIMEOUT_SECS: u64 = 1200;
pub const MAX_DIFF_LINES: usize = 800;
pub const MAX_DIFF_FILES: usize = 12;
pub const AUTO_MERGE_MAX_DIFF_LINES: usize = 250;
pub const CALLBACK_SHA_PREFIX_LEN: usize = 12;

pub const SAFE_CARGO_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "LANG",
    "USER",
];

pub const SAFE_GIT_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "GIT_AUTHOR_NAME",
    "GIT_AUTHOR_EMAIL",
    "GIT_AUTHOR_DATE",
    "GIT_COMMITTER_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_COMMITTER_DATE",
    "LANG",
];

// ============================================================================
// 1. Deterministic Risk Classifier (`self_heal::risk`)
// ============================================================================

pub mod risk {
    use super::{AUTO_MERGE_MAX_DIFF_LINES};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeSet;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum RiskDecision {
        AutoMergeEligible,
        NeedsOwnerApproval,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct RiskAssessment {
        pub decision: RiskDecision,
        pub tier: String,
        pub reasons: Vec<String>,
        pub changed_files: Vec<String>,
        pub added_lines: usize,
        pub removed_lines: usize,
        pub total_changed_lines: usize,
    }

    /// Normalize a git diff / repository-relative path for deterministic matching.
    pub fn normalize_repo_path(raw: &str) -> String {
        let mut s = raw.trim().replace('\\', "/");
        for prefix in ["a/", "b/", "./"] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.to_string();
            }
        }
        while s.starts_with('/') {
            s.remove(0);
        }
        s
    }

    /// Deterministically classify whether a repository path ALWAYS requires owner approval.
    /// Returns `Some(reason)` if sensitive, `None` otherwise.
    pub fn sensitive_path_reason(raw_path: &str) -> Option<&'static str> {
        let norm = normalize_repo_path(raw_path);
        let lower = norm.to_ascii_lowercase();
        let file_name = lower.rsplit('/').next().unwrap_or(lower.as_str());

        // Self-escalation guard: self_heal* and bugs.rs ALWAYS require human owner approval
        // (they may still get bug cards and fix branches, never unapproved merge).
        if file_name.starts_with("self_heal")
            || lower.contains("/self_heal")
            || lower.starts_with("self_heal")
        {
            return Some("modifies self_heal* (no self-escalation)");
        }
        if file_name == "bugs.rs" || lower.ends_with("/bugs.rs") {
            return Some("modifies bugs.rs (no self-escalation)");
        }

        // Security, permissions, approval, HTTP, Telegram/command, update, config, firewall, and scrubber paths.
        match file_name {
            "claude_perms.rs" => return Some("modifies claude_perms.rs"),
            "agy_perms.rs" => return Some("modifies agy_perms.rs"),
            "approval.rs" => return Some("modifies approval.rs"),
            "http.rs" => return Some("modifies http.rs"),
            "telegram.rs" => return Some("modifies telegram.rs"),
            "update.rs" => return Some("modifies update.rs"),
            "config.rs" => return Some("modifies config.rs"),
            "kanban.rs" => return Some("modifies kanban.rs"),
            "report.rs" => return Some("modifies report.rs"),
            "install.sh" => return Some("modifies install.sh"),
            "cargo.toml" => return Some("modifies Cargo.toml"),
            "cargo.lock" => return Some("modifies Cargo.lock"),
            "security.md" => return Some("modifies SECURITY.md"),
            _ => {}
        }

        if lower == "src/session/commands.rs" || lower.ends_with("/session/commands.rs") {
            return Some("modifies src/session/commands.rs");
        }
        if lower.starts_with("assets/") || lower.contains("/assets/") {
            return Some("modifies assets/** (compiled-in instructions/assets)");
        }
        if lower.starts_with("skills/") || lower.contains("/skills/") {
            return Some("modifies skills/** (bundled agent skills)");
        }
        if lower.starts_with("deploy/") || lower.contains("/deploy/") {
            return Some("modifies deploy/**");
        }
        if lower.starts_with(".github/") || lower.contains("/.github/") {
            return Some("modifies .github/**");
        }

        None
    }

    /// Returns `true` only for paths eligible for Phase 3 low-risk auto-merge (still gated
    /// by diff content, size <= 150 lines, reviewer APPROVE, and all daemon gates).
    pub fn is_low_risk_auto_merge_path(raw_path: &str) -> bool {
        if sensitive_path_reason(raw_path).is_some() {
            return false;
        }
        let norm = normalize_repo_path(raw_path);
        let lower = norm.to_ascii_lowercase();
        let file_name = lower.rsplit('/').next().unwrap_or(lower.as_str());

        if matches!(lower.as_str(), "readme.md" | "changelog.md") {
            return true;
        }
        if lower.starts_with("docs/") {
            return true;
        }
        if lower.starts_with("tests/") {
            return true;
        }
        if file_name == "workspace_docs.rs" || file_name == "doctor.rs" {
            return true;
        }
        if lower.starts_with("src/parsers/") {
            return true;
        }
        false
    }

    #[derive(Debug, Default)]
    struct ParsedDiffStats {
        files: BTreeSet<String>,
        added_lines: usize,
        removed_lines: usize,
        content_reasons: BTreeSet<String>,
    }

    /// Returns `true` when `line` is purely a comment (`//`, `///`, `//!`, `/*...*/`, `* ...`,
    /// `# ...` excluding Rust `#[...]` / `#![...]`) or docstring (`"""..."""`, `'''...'''`,
    /// `#[doc = ...]`). Tracks multi-line `/* ... */` and Python triple-quoted docstrings across
    /// lines within a hunk.
    fn is_comment_or_docstring_line(
        line: &str,
        in_block_comment: &mut bool,
        in_py_docstring: &mut Option<&'static str>,
    ) -> bool {
        let trimmed = line.trim();
        if *in_block_comment {
            if let Some(end_idx) = trimmed.find("*/") {
                *in_block_comment = false;
                let after = trimmed[end_idx + 2..].trim();
                return after.is_empty() || after.starts_with("//");
            }
            return true;
        }
        if let Some(delim) = *in_py_docstring {
            if let Some(end_idx) = trimmed.find(delim) {
                *in_py_docstring = None;
                let after = trimmed[end_idx + delim.len()..].trim();
                return after.is_empty() || after.starts_with('#');
            }
            return true;
        }
        if trimmed.is_empty() {
            return true;
        }
        if trimmed.starts_with("//") {
            return true;
        }
        if trimmed.starts_with("#[doc =") || trimmed.starts_with("#![doc =") {
            return true;
        }
        if trimmed.starts_with('#')
            && !trimmed.starts_with("#[")
            && !trimmed.starts_with("#![")
        {
            return true;
        }
        if let Some(rest) = trimmed.strip_prefix("/*") {
            if let Some(end_idx) = rest.find("*/") {
                let after = rest[end_idx + 2..].trim();
                return after.is_empty() || after.starts_with("//");
            }
            *in_block_comment = true;
            return true;
        }
        if trimmed == "*" || trimmed == "*/" || trimmed.starts_with("* ") {
            return true;
        }
        for delim in ["\"\"\"", "'''"] {
            if let Some(rest) = trimmed.strip_prefix(delim) {
                if let Some(end_idx) = rest.find(delim) {
                    let after = rest[end_idx + delim.len()..].trim();
                    return after.is_empty() || after.starts_with('#');
                }
                *in_py_docstring = Some(delim);
                return true;
            }
        }
        false
    }

    fn is_test_only_line(line: &str, current_file: &str, in_test_hunk: bool) -> bool {
        if in_test_hunk
            || current_file.starts_with("tests/")
            || current_file.ends_with("_tests.rs")
            || current_file.ends_with("_test.rs")
        {
            return true;
        }
        let trimmed = line.trim();
        trimmed.starts_with("assert!(")
            || trimmed.starts_with("assert_eq!(")
            || trimmed.starts_with("assert_ne!(")
            || trimmed.starts_with("debug_assert")
    }

    fn inspect_added_line(
        line: &str,
        is_comment: bool,
        is_test_only: bool,
        reasons: &mut BTreeSet<String>,
    ) {
        let lower = line.to_ascii_lowercase();

        if lower.contains("--dangerously-skip-permissions")
            || lower.contains("bypasspermissions")
            || lower.contains("bypass_permissions")
        {
            reasons.insert("diff adds --dangerously-skip-permissions / bypassPermissions".to_string());
        }

        if is_comment {
            return;
        }

        // Broadening an allow rule or adding allowlisted commands/permissions.
        let allow_broadening_patterns = [
            "allow_rules",
            "allow_raw",
            "allowed_commands",
            "orchestrator_tau_subcommands",
            "tau_seed_subcommands",
            "allownonworkspaceaccess",
            "bypasssandbox",
            "\"allow\":",
            "bash(tau",
            "command(tau",
            "unsandboxed(",
            "push_workspace_read_allows",
            "safe_orchestrator_board_actions",
            "safe_orchestrator_heal_actions",
        ];
        if allow_broadening_patterns.iter().any(|p| lower.contains(p)) {
            reasons.insert("diff broadens allow rules / command allowlist".to_string());
        }

        if is_test_only {
            return;
        }

        // Touching secret, token, sandbox, or run_as_user code in non-comment, non-test code.
        let sensitive_code_patterns = [
            "run_as_user",
            "enable_terminal_sandbox",
            "enableterminalsandbox",
            "secrets.env",
            "scoped_tokens",
            "token_env",
            "api_key",
            "auth_token",
            "secret_key",
            "authorization",
            "bearer ",
            "collect_known_secrets",
            "sandbox",
        ];
        if sensitive_code_patterns.iter().any(|p| lower.contains(p)) {
            reasons.insert("diff touches secret/token/sandbox/run_as_user code".to_string());
        }
    }

    fn inspect_removed_line(
        line: &str,
        is_comment: bool,
        is_test_only: bool,
        reasons: &mut BTreeSet<String>,
    ) {
        if is_comment {
            return;
        }
        let lower = line.to_ascii_lowercase();

        // Removing a deny rule or security/approval check.
        let deny_removal_patterns = [
            "deny_rules",
            "deny_raw",
            "orchestrator_deny_commands",
            "push_owner_only_tau_denies",
            "push_sensitive_denies",
            "push_browser_setup_denies",
            "disallowedtausubcommand",
            "disallowedbinary",
            "\"deny\":",
            "detect_agent_approval_context",
            "is_authorized_callback",
            "is_authorized_message",
            "scan_text_for_pii",
            "lint_prompt_is_compliant",
        ];
        if deny_removal_patterns.iter().any(|p| lower.contains(p)) {
            reasons.insert("diff removes a deny rule or security guard".to_string());
        }

        if is_test_only {
            return;
        }

        // Removing secret/token/sandbox/run_as_user enforcement in non-comment, non-test code.
        let sensitive_code_patterns = [
            "run_as_user",
            "enable_terminal_sandbox",
            "enableterminalsandbox",
            "secrets.env",
            "scoped_tokens",
            "token_env",
            "api_key",
            "auth_token",
            "collect_known_secrets",
            "sandbox",
        ];
        if sensitive_code_patterns.iter().any(|p| lower.contains(p)) {
            reasons.insert("diff touches secret/token/sandbox/run_as_user code".to_string());
        }
    }

    fn parse_diff_for_risk(diff_text: &str) -> ParsedDiffStats {
        let mut stats = ParsedDiffStats::default();
        let mut in_hunk = false;
        let mut current_file = String::new();
        let mut in_test_hunk = false;
        let mut in_block_comment_added = false;
        let mut in_py_docstring_added: Option<&'static str> = None;
        let mut in_block_comment_removed = false;
        let mut in_py_docstring_removed: Option<&'static str> = None;

        for line in diff_text.lines() {
            if let Some(rest) = line.strip_prefix("diff --git ") {
                in_hunk = false;
                in_test_hunk = false;
                in_block_comment_added = false;
                in_py_docstring_added = None;
                in_block_comment_removed = false;
                in_py_docstring_removed = None;
                current_file.clear();
                // Format: diff --git a/path b/path
                let mut parts = rest.split_whitespace();
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    let norm_a = normalize_repo_path(a);
                    let norm_b = normalize_repo_path(b);
                    if !norm_a.is_empty() && norm_a != "/dev/null" {
                        current_file = norm_a.clone();
                        stats.files.insert(norm_a);
                    }
                    if !norm_b.is_empty() && norm_b != "/dev/null" {
                        current_file = norm_b.clone();
                        stats.files.insert(norm_b);
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("+++ ") {
                let trimmed = rest.trim();
                if trimmed != "/dev/null" {
                    let norm = normalize_repo_path(trimmed);
                    if !norm.is_empty() {
                        current_file = norm.clone();
                        stats.files.insert(norm);
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("--- ") {
                let trimmed = rest.trim();
                if trimmed != "/dev/null" {
                    let norm = normalize_repo_path(trimmed);
                    if !norm.is_empty() {
                        stats.files.insert(norm);
                    }
                }
                continue;
            }
            if line.starts_with("@@ ") {
                in_hunk = true;
                in_block_comment_added = false;
                in_py_docstring_added = None;
                in_block_comment_removed = false;
                in_py_docstring_removed = None;
                let lower = line.to_ascii_lowercase();
                in_test_hunk = lower.contains("mod tests") || lower.contains("cfg(test)");
                continue;
            }
            if !in_hunk {
                continue;
            }
            if let Some(added) = line.strip_prefix('+') {
                stats.added_lines += 1;
                let trimmed_added = added.trim();
                if trimmed_added.contains("#[cfg(test)]") || trimmed_added.starts_with("mod tests") {
                    in_test_hunk = true;
                }
                let is_comment = is_comment_or_docstring_line(
                    added,
                    &mut in_block_comment_added,
                    &mut in_py_docstring_added,
                );
                let is_test = is_test_only_line(added, &current_file, in_test_hunk);
                inspect_added_line(added, is_comment, is_test, &mut stats.content_reasons);
            } else if let Some(removed) = line.strip_prefix('-') {
                stats.removed_lines += 1;
                let is_comment = is_comment_or_docstring_line(
                    removed,
                    &mut in_block_comment_removed,
                    &mut in_py_docstring_removed,
                );
                let is_test = is_test_only_line(removed, &current_file, in_test_hunk);
                inspect_removed_line(removed, is_comment, is_test, &mut stats.content_reasons);
            } else {
                let ctx = line.strip_prefix(' ').unwrap_or(line);
                let trimmed_ctx = ctx.trim();
                if trimmed_ctx.contains("#[cfg(test)]") || trimmed_ctx.starts_with("mod tests") {
                    in_test_hunk = true;
                }
                let _ = is_comment_or_docstring_line(
                    ctx,
                    &mut in_block_comment_added,
                    &mut in_py_docstring_added,
                );
                let _ = is_comment_or_docstring_line(
                    ctx,
                    &mut in_block_comment_removed,
                    &mut in_py_docstring_removed,
                );
            }
        }

        stats
    }

    /// Deterministically classify a unified diff (extracting changed file paths from diff headers).
    pub fn classify_diff(diff_text: &str) -> RiskAssessment {
        classify_paths_and_diff(&[], diff_text)
    }

    /// Deterministically classify changed file paths AND unified diff content using the default
    /// `AUTO_MERGE_MAX_DIFF_LINES` ceiling. Never uses an LLM.
    pub fn classify_paths_and_diff(extra_paths: &[String], diff_text: &str) -> RiskAssessment {
        classify_paths_and_diff_with_limit(extra_paths, diff_text, AUTO_MERGE_MAX_DIFF_LINES)
    }

    /// Deterministically classify changed file paths AND unified diff content using a configurable
    /// `auto_merge_max_diff_lines` ceiling. Never uses an LLM.
    pub fn classify_paths_and_diff_with_limit(
        extra_paths: &[String],
        diff_text: &str,
        auto_merge_max_diff_lines: usize,
    ) -> RiskAssessment {
        let mut stats = parse_diff_for_risk(diff_text);
        for p in extra_paths {
            let norm = normalize_repo_path(p);
            if !norm.is_empty() {
                stats.files.insert(norm);
            }
        }

        let mut reasons: BTreeSet<String> = stats.content_reasons;
        let mut any_sensitive_path = false;
        let mut all_low_risk_paths = !stats.files.is_empty();

        for path in &stats.files {
            if let Some(reason) = sensitive_path_reason(path) {
                any_sensitive_path = true;
                all_low_risk_paths = false;
                reasons.insert(format!("{reason}: {path}"));
            } else if !is_low_risk_auto_merge_path(path) {
                all_low_risk_paths = false;
            }
        }

        let total_changed = stats.added_lines + stats.removed_lines;
        if stats.files.is_empty() {
            reasons.insert("diff contains no identifiable changed files".to_string());
        }
        if !any_sensitive_path && !all_low_risk_paths {
            reasons.insert("modifies production code outside low-risk auto-merge allowlist".to_string());
        }
        if total_changed > auto_merge_max_diff_lines {
            reasons.insert(format!(
                "diff size ({total_changed} lines) exceeds auto-merge threshold ({auto_merge_max_diff_lines})"
            ));
        }

        let decision = if reasons.is_empty()
            && all_low_risk_paths
            && total_changed <= auto_merge_max_diff_lines
        {
            RiskDecision::AutoMergeEligible
        } else {
            RiskDecision::NeedsOwnerApproval
        };

        let tier = if any_sensitive_path
            || reasons.iter().any(|r| {
                r.contains("dangerously-skip-permissions")
                    || r.contains("removes a deny rule")
                    || r.contains("broadens allow")
                    || r.contains("secret/token/sandbox")
            })
        {
            "high"
        } else if decision == RiskDecision::NeedsOwnerApproval {
            "medium"
        } else {
            "low"
        };

        RiskAssessment {
            decision,
            tier: tier.to_string(),
            reasons: reasons.into_iter().collect(),
            changed_files: stats.files.into_iter().collect(),
            added_lines: stats.added_lines,
            removed_lines: stats.removed_lines,
            total_changed_lines: total_changed,
        }
    }
}

// ============================================================================
// 2. Kill Switch, Persistent State, & Status Reporting
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CardHealState {
    pub card_id: String,
    pub fingerprint: String,
    pub attempts: u32,
    pub rejections: u32,
    pub rejected_shas: Vec<String>,
    pub active_job_id: Option<String>,
    pub fixer_backend: Option<String>,
    pub reviewer_backend: Option<String>,
    pub branch_name: Option<String>,
    pub worktree_path: Option<String>,
    pub base_ref: Option<String>,
    pub base_sha: Option<String>,
    pub last_head_sha: Option<String>,
    pub last_gate_report: Option<GateReport>,
    pub squash_commit_sha: Option<String>,
    pub merged_commit_sha: Option<String>,
    pub reverted: bool,
    pub last_blockers: Vec<String>,
    pub convergence_used: bool,
    pub status: String, // fixing | reviewing | converging | approval_pending | merged | needs_owner | reverted
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealStatusReport {
    pub configured_mode: String,
    pub effective_mode: String,
    pub kill_switch_value: Option<String>,
    pub hub_paused: bool,
    pub daily_fix_jobs_today: usize,
    pub max_fix_jobs_per_day: usize,
    pub max_concurrent_fix_jobs: usize,
    pub quota_floor_pct: u8,
    pub pending_approvals: usize,
    pub tracked_cards: usize,
    pub recent_approvals: Vec<SelfHealApprovalRow>,
}

/// Resolve the effective self-heal mode considering `hub_kv["self_heal:kill_switch"]`.
/// Setting `self_heal:kill_switch` to `"off"`, `"1"`, `"true"`, or `"disabled"` immediately
/// forces `SelfHealMode::Off`.
pub async fn effective_self_heal_mode(cfg: &ResolvedConfig, db: &Db) -> Result<SelfHealMode> {
    let raw = db.get_kv(SELF_HEAL_KILL_SWITCH_KEY.to_string()).await?;
    Ok(resolve_effective_mode_from_kv(
        cfg.raw.self_heal.mode,
        raw.as_deref(),
    ))
}

/// Pure resolver for effective mode given config mode and optional `hub_kv` kill switch string.
pub fn resolve_effective_mode_from_kv(
    configured: SelfHealMode,
    kill_switch_kv: Option<&str>,
) -> SelfHealMode {
    let Some(raw) = kill_switch_kv.map(str::trim).filter(|s| !s.is_empty()) else {
        return configured;
    };
    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "off" | "1" | "true" | "disabled" | "stop") {
        return SelfHealMode::Off;
    }
    if matches!(lower.as_str(), "on" | "0" | "false" | "enabled") {
        return configured;
    }
    // Allow explicit downgrade override (e.g. automatic trip to `detect`), never escalate above configured!
    match SelfHealMode::parse(&lower) {
        Some(SelfHealMode::Off) => SelfHealMode::Off,
        Some(SelfHealMode::Detect) => {
            if configured == SelfHealMode::Off {
                SelfHealMode::Off
            } else {
                SelfHealMode::Detect
            }
        }
        Some(SelfHealMode::Fix) => match configured {
            SelfHealMode::Fix | SelfHealMode::Merge => SelfHealMode::Fix,
            other => other,
        },
        Some(SelfHealMode::Merge) => configured,
        None => configured,
    }
}

/// Engage kill switch immediately in `hub_kv` (`mode = "off"`).
pub async fn set_kill_switch_off(db: &Db) -> Result<()> {
    db.set_kv(SELF_HEAL_KILL_SWITCH_KEY.to_string(), "off".to_string())
        .await
}

/// Clear kill switch in `hub_kv`, resuming configured `[self_heal].mode`.
pub async fn clear_kill_switch(db: &Db) -> Result<()> {
    let _ = db.delete_kv(SELF_HEAL_KILL_SWITCH_KEY.to_string()).await?;
    Ok(())
}

pub async fn load_card_heal_state(db: &Db, card_id: &str) -> Result<Option<CardHealState>> {
    let key = format!("{SELF_HEAL_CARD_STATE_PREFIX}{card_id}");
    let Some(raw) = db.get_kv(key).await? else {
        return Ok(None);
    };
    let parsed: CardHealState = serde_json::from_str(&raw)
        .with_context(|| format!("invalid CardHealState JSON for {card_id}"))?;
    Ok(Some(parsed))
}

pub async fn save_card_heal_state(db: &Db, state: &CardHealState) -> Result<()> {
    let key = format!("{SELF_HEAL_CARD_STATE_PREFIX}{}", state.card_id);
    let encoded = serde_json::to_string(state)?;
    db.set_kv(key, encoded).await
}

pub async fn load_active_heal_card_ids(db: &Db) -> Result<Vec<String>> {
    let raw = db.get_kv(SELF_HEAL_ACTIVE_CARDS_KEY.to_string()).await?;
    Ok(raw
        .as_deref()
        .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
        .unwrap_or_default())
}

pub async fn track_active_heal_card(db: &Db, card_id: &str) -> Result<()> {
    let mut ids = load_active_heal_card_ids(db).await?;
    if !ids.iter().any(|id| id == card_id) {
        ids.push(card_id.to_string());
        db.set_kv(
            SELF_HEAL_ACTIVE_CARDS_KEY.to_string(),
            serde_json::to_string(&ids)?,
        )
        .await?;
    }
    Ok(())
}

pub async fn untrack_active_heal_card(db: &Db, card_id: &str) -> Result<()> {
    let mut ids = load_active_heal_card_ids(db).await?;
    let before = ids.len();
    ids.retain(|id| id != card_id);
    if ids.len() != before {
        db.set_kv(
            SELF_HEAL_ACTIVE_CARDS_KEY.to_string(),
            serde_json::to_string(&ids)?,
        )
        .await?;
    }
    Ok(())
}

pub fn today_ymd_utc(now_utc: DateTime<Utc>) -> String {
    now_utc.format("%Y-%m-%d").to_string()
}

pub async fn get_daily_fix_count(db: &Db, ymd: &str) -> Result<usize> {
    let key = format!("{SELF_HEAL_DAILY_COUNT_PREFIX}{ymd}");
    let raw = db.get_kv(key).await?;
    Ok(raw
        .as_deref()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0))
}

pub async fn increment_daily_fix_count(db: &Db, ymd: &str) -> Result<usize> {
    let cur = get_daily_fix_count(db, ymd).await?;
    let next = cur.saturating_add(1);
    let key = format!("{SELF_HEAL_DAILY_COUNT_PREFIX}{ymd}");
    db.set_kv(key, next.to_string()).await?;
    Ok(next)
}

pub async fn get_fingerprint_last_attempt(db: &Db, fingerprint: &str) -> Result<Option<i64>> {
    let key = format!("{SELF_HEAL_FP_COOLDOWN_PREFIX}{fingerprint}");
    let raw = db.get_kv(key).await?;
    Ok(raw.as_deref().and_then(|s| s.trim().parse::<i64>().ok()))
}

pub async fn set_fingerprint_last_attempt(db: &Db, fingerprint: &str, now_unix: i64) -> Result<()> {
    let key = format!("{SELF_HEAL_FP_COOLDOWN_PREFIX}{fingerprint}");
    db.set_kv(key, now_unix.to_string()).await
}

pub async fn collect_heal_status(cfg: &ResolvedConfig, db: &Db) -> Result<HealStatusReport> {
    let kill_switch_value = db.get_kv(SELF_HEAL_KILL_SWITCH_KEY.to_string()).await?;
    let effective = resolve_effective_mode_from_kv(
        cfg.raw.self_heal.mode,
        kill_switch_value.as_deref(),
    );
    let hub_paused = db.is_paused().await.unwrap_or(false);
    let ymd = today_ymd_utc(Utc::now());
    let daily_fix_jobs_today = get_daily_fix_count(db, &ymd).await.unwrap_or(0);
    let pending = db.list_self_heal_approvals(true).await.unwrap_or_default();
    let recent = db.list_self_heal_approvals(false).await.unwrap_or_default();
    let tracked_cards = recent
        .iter()
        .map(|r| r.card_id.as_str())
        .collect::<HashSet<_>>()
        .len();

    Ok(HealStatusReport {
        configured_mode: cfg.raw.self_heal.mode.as_str().to_string(),
        effective_mode: effective.as_str().to_string(),
        kill_switch_value,
        hub_paused,
        daily_fix_jobs_today,
        max_fix_jobs_per_day: cfg.raw.self_heal.max_fix_jobs_per_day,
        max_concurrent_fix_jobs: cfg.raw.self_heal.max_concurrent_fix_jobs,
        quota_floor_pct: cfg.raw.self_heal.quota_floor_pct,
        pending_approvals: pending.len(),
        tracked_cards,
        recent_approvals: recent.into_iter().take(10).collect(),
    })
}

pub fn format_heal_status_text(report: &HealStatusReport) -> String {
    let mut lines = vec![
        format!(
            "Self-Heal status: effective={} (configured={})",
            report.effective_mode, report.configured_mode
        ),
        format!(
            "Kill switch: {} | Hub paused: {}",
            report.kill_switch_value.as_deref().unwrap_or("none"),
            if report.hub_paused { "yes" } else { "no" }
        ),
        format!(
            "Fix budget today: {}/{} (max concurrent: {}, quota floor: {}%)",
            report.daily_fix_jobs_today,
            report.max_fix_jobs_per_day,
            report.max_concurrent_fix_jobs,
            report.quota_floor_pct
        ),
        format!(
            "Pending approval cards: {} | Recent tracked approvals: {}",
            report.pending_approvals,
            report.recent_approvals.len()
        ),
    ];
    for row in report.recent_approvals.iter().take(5) {
        let short_sha: String = row.head_sha.chars().take(8).collect();
        let merge_part = row
            .merge_commit_sha
            .as_deref()
            .map(|s| format!(" merge={}", &s[..s.len().min(8)]))
            .unwrap_or_default();
        lines.push(format!(
            "  - {} [{}] branch={} sha={}{} risk={}",
            row.card_id, row.status, row.branch_name, short_sha, merge_part, row.risk_tier
        ));
    }
    lines.join("\n")
}

// ============================================================================
// 3. Deterministic Auto-Trigger & Dispatcher
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchBlockReason {
    ModeDisabled(SelfHealMode),
    HubPaused,
    QuietHours,
    ActiveTauRepoJob(String),
    ConcurrencyCapReached { active: usize, max: usize },
    DailyCapReached { used: usize, max: usize },
    UntrustedCardOrigin,
    NotBugCard,
    DetectorSignalExcluded,
    CardAlreadyEscalated(String),
    CardStatusNotReady(String),
    MaxAttemptsReached { attempts: u32, max: u32 },
    FingerprintCooldown { remaining_secs: i64 },
    NoEligibleFixerBackend,
    BelowQuotaFloor { remaining_pct: u8, floor_pct: u8 },
}

impl std::fmt::Display for DispatchBlockReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModeDisabled(m) => write!(f, "self_heal mode is {}", m.as_str()),
            Self::HubPaused => write!(f, "hub is paused"),
            Self::QuietHours => write!(f, "within hub quiet hours"),
            Self::ActiveTauRepoJob(id) => write!(f, "active job {id} targets tau repo"),
            Self::ConcurrencyCapReached { active, max } => {
                write!(f, "concurrent fix cap reached ({active}/{max})")
            }
            Self::DailyCapReached { used, max } => write!(f, "daily fix cap reached ({used}/{max})"),
            Self::UntrustedCardOrigin => {
                write!(f, "card was not created by daemon self-heal (untrusted origin/actor)")
            }
            Self::NotBugCard => write!(f, "card does not carry 'bug' label"),
            Self::DetectorSignalExcluded => write!(f, "signal:detector cards are never auto-fixed"),
            Self::CardAlreadyEscalated(lbl) => write!(f, "card carries stop label '{lbl}'"),
            Self::CardStatusNotReady(st) => write!(f, "card status is '{st}', not 'ready'"),
            Self::MaxAttemptsReached { attempts, max } => {
                write!(f, "max attempts reached ({attempts}/{max})")
            }
            Self::FingerprintCooldown { remaining_secs } => {
                write!(f, "fingerprint cooldown active ({remaining_secs}s left)")
            }
            Self::NoEligibleFixerBackend => {
                write!(f, "no eligible fixer backend (all affected or in cooldown)")
            }
            Self::BelowQuotaFloor {
                remaining_pct,
                floor_pct,
            } => write!(
                f,
                "quota remaining ({remaining_pct}%) below floor ({floor_pct}%)"
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchDecision {
    Dispatch {
        fixer_backend: String,
        fingerprint: String,
        is_p0: bool,
    },
    Skip(DispatchBlockReason),
}

#[derive(Debug, Clone)]
pub struct DispatchContext<'a> {
    pub effective_mode: SelfHealMode,
    pub hub_paused: bool,
    pub in_quiet_hours: bool,
    pub active_jobs: &'a [ActiveJobInfo],
    pub active_job_workspaces: &'a [(String, Option<PathBuf>)],
    pub repo_path: &'a Path,
    pub worktree_root: &'a Path,
    pub active_fix_jobs: usize,
    pub max_concurrent_fix_jobs: usize,
    pub daily_fix_jobs_today: usize,
    pub max_fix_jobs_per_day: usize,
    pub per_fingerprint_cooldown_hours: u64,
    pub max_attempts_per_bug: u32,
    pub quota_floor_pct: u8,
    pub quota_buckets: &'a [QuotaBucket],
    pub candidate_backends: &'a [String],
    pub cooldown_backends: &'a HashSet<String>,
    pub card: &'a BoardCard,
    pub card_state: Option<&'a CardHealState>,
    pub last_fingerprint_attempt_unix: Option<i64>,
    pub now_unix: i64,
    /// When `true`, accept trusted local non-`untrusted:*` `bug` cards in addition to daemon
    /// `self_heal:*` cards (merge still stays strictly owner-approved).
    pub accept_agent_bug_cards: bool,
}

/// Extract the bug fingerprint from card notes (`fingerprint: `<hex>``) or fall back to card ID.
pub fn extract_card_fingerprint(card: &BoardCard) -> String {
    for line in card.notes.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("fingerprint:") {
            let clean = rest.trim().trim_matches('`').trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    card.id.clone()
}

/// Extract all `backend:<id>` labels from a bug card.
pub fn extract_affected_backends(card: &BoardCard) -> HashSet<String> {
    card.labels
        .iter()
        .filter_map(|l| l.trim().strip_prefix("backend:"))
        .map(|b| b.trim().to_string())
        .filter(|b| !b.is_empty())
        .collect()
}

/// Extract all `driver:<name>` labels from a bug card.
pub fn extract_affected_drivers(card: &BoardCard) -> Vec<String> {
    card.labels
        .iter()
        .filter_map(|l| l.trim().strip_prefix("driver:"))
        .map(|d| d.trim().to_string())
        .filter(|d| !d.is_empty())
        .collect()
}

/// Returns `true` ONLY for cards created authoritatively by the daemon self-heal pipeline
/// (`origin` starting with `self_heal:` AND immutable creation actor `created_by == "self-heal"`).
/// Prevents agents from forging cards via `tau board create` into the self-heal fix pipeline.
pub fn is_authoritative_self_heal_card(card: &BoardCard) -> bool {
    let origin_ok = card
        .origin
        .as_deref()
        .map(|o| o.trim().starts_with("self_heal:"))
        .unwrap_or(false);
    let actor_ok = card
        .created_by
        .as_deref()
        .map(|a| a.trim() == "self-heal")
        .unwrap_or(false);
    origin_ok && actor_ok
}

/// Returns `true` for cards allowed to enter the self-heal fix pipeline:
/// - Always `true` for daemon-authoritative `self_heal:*` cards (`created_by == "self-heal"`).
/// - When `accept_agent_bug_cards` is `true`, also accepts local non-`untrusted:*` cards that are
///   not quarantined (`needs-approval` / `quarantined` / `untrusted:*` labels). Merge still stays
///   strictly owner-approved via SHA-bound Telegram cards.
pub fn is_trusted_self_heal_card(card: &BoardCard, accept_agent_bug_cards: bool) -> bool {
    if is_authoritative_self_heal_card(card) {
        return true;
    }
    // Forged `self_heal:*` origins (without `created_by == "self-heal"`) are ALWAYS rejected.
    if card
        .origin
        .as_deref()
        .is_some_and(crate::bugs::is_reserved_self_heal_origin)
    {
        return false;
    }
    if !accept_agent_bug_cards {
        return false;
    }
    if crate::bugs::is_untrusted_card_origin(card.origin.as_deref()) {
        return false;
    }
    !card.labels.iter().any(|l| {
        let lower = l.trim().to_ascii_lowercase();
        lower == "needs-approval" || lower == "quarantined" || lower.starts_with("untrusted:")
    })
}

pub fn is_dispatchable_bug_card(card: &BoardCard) -> bool {
    is_authoritative_self_heal_card(card)
        && card.labels.iter().any(|l| l.eq_ignore_ascii_case("bug"))
}

pub fn is_p0_bug_card(card: &BoardCard) -> bool {
    if !is_trusted_self_heal_card(card, true) {
        return false;
    }
    card.priority.eq_ignore_ascii_case("urgent")
        || card.priority.eq_ignore_ascii_case("p0")
        || card.labels.iter().any(|l| {
            l.eq_ignore_ascii_case("p0") || l.eq_ignore_ascii_case("signal:selftest")
        })
}

fn contains_ascii_word(haystack_lower: &str, word_lower: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let wlen = word_lower.len();
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(word_lower) {
        let abs = start + rel;
        let end = abs + wlen;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Returns `true` when a prompt explicitly signals read-only / non-mutating inspection.
fn is_explicit_readonly_prompt(preview_lower: &str) -> bool {
    const READONLY_PHRASES: &[&str] = &[
        "read-only",
        "read only",
        "do not edit",
        "don't edit",
        "no edits",
        "without editing",
        "without modifying",
        "inspect only",
        "audit only",
    ];
    READONLY_PHRASES.iter().any(|p| preview_lower.contains(p))
}

/// Returns `true` when a job prompt preview referencing the tau repo indicates a direct
/// mutating/build/git-write task on the repo rather than a read-only audit, inspection,
/// comparison, or unrelated prompt merely mentioning `/dev/tau` alongside common English words.
fn is_mutating_tau_repo_prompt(preview_lower: &str) -> bool {
    if is_explicit_readonly_prompt(preview_lower) {
        return false;
    }
    const STRONG_REPO_COMMANDS: &[&str] = &[
        "git commit",
        "git push",
        "git merge",
        "git rebase",
        "git checkout",
        "git tag",
        "git reset",
        "cargo test",
        "cargo build",
        "cargo clippy",
        "cargo check",
        "cargo fmt",
    ];
    if STRONG_REPO_COMMANDS
        .iter()
        .any(|cmd| preview_lower.contains(cmd))
    {
        return true;
    }
    // Pure audit/research/review prompts that do not invoke cargo/git mutation commands
    // do not conflict with isolated worktree self-heal.
    const READ_INTENT_WORDS: &[&str] = &[
        "audit",
        "inspect",
        "review",
        "summarize",
        "explain",
        "compare",
        "analyze",
        "analyse",
        "survey",
        "investigate",
        "diagnose",
    ];
    if READ_INTENT_WORDS
        .iter()
        .any(|w| contains_ascii_word(preview_lower, w))
    {
        return false;
    }
    const MUTATING_WORDS: &[&str] = &[
        "edit",
        "fix",
        "patch",
        "implement",
        "commit",
        "release",
        "refactor",
        "modify",
        "merge",
        "bump",
        "rebase",
        "deploy",
    ];
    MUTATING_WORDS
        .iter()
        .any(|kw| contains_ascii_word(preview_lower, kw))
}

/// Detect whether any currently active job is mutating the tau repo or running another self-heal
/// fix/worktree job. Read-only jobs or prompts merely mentioning `"/dev/tau"` alongside common
/// words do not falsely block isolated worktree fixes.
pub fn find_active_tau_repo_job(
    active_jobs: &[ActiveJobInfo],
    active_job_workspaces: &[(String, Option<PathBuf>)],
    repo_path: &Path,
    worktree_root: &Path,
) -> Option<String> {
    let repo_str = repo_path.display().to_string();
    let wt_str = worktree_root.display().to_string();

    for (job_id, ws_opt) in active_job_workspaces {
        if let Some(ws) = ws_opt {
            if ws.starts_with(worktree_root) {
                return Some(job_id.clone());
            }
            if ws.starts_with(repo_path) || repo_path.starts_with(ws) {
                let explicitly_readonly = active_jobs
                    .iter()
                    .find(|j| j.job_id == *job_id)
                    .is_some_and(|j| is_explicit_readonly_prompt(&j.prompt_preview.to_ascii_lowercase()));
                if !explicitly_readonly {
                    return Some(job_id.clone());
                }
            }
        }
    }
    for job in active_jobs {
        let preview_lower = job.prompt_preview.to_ascii_lowercase();
        // Always serialize against another self-heal fix or worktree job.
        if (!wt_str.is_empty() && job.prompt_preview.contains(&wt_str))
            || preview_lower.starts_with("self-heal fix task")
            || preview_lower.contains("tau-self-heal")
            || preview_lower.contains("tau-heal")
        {
            return Some(job.job_id.clone());
        }
        // Only block on a prompt mentioning the repo path when it looks like a mutating/editing job.
        let mentions_repo = (!repo_str.is_empty() && job.prompt_preview.contains(&repo_str))
            || preview_lower.contains("/dev/tau");
        if mentions_repo && is_mutating_tau_repo_prompt(&preview_lower) {
            return Some(job.job_id.clone());
        }
    }
    None
}

/// Check `usage.rs` quota buckets against `quota_floor_pct`, scoped strictly to the chosen
/// fixer backend's provider so an unrelated provider's low quota never blocks fixers.
/// Returns `Ok(())` if quota is sufficient (or no buckets are reported for this provider),
/// or `Err(lowest_remaining_pct)` if below floor.
pub fn check_quota_floor(
    buckets: &[QuotaBucket],
    backend_id: &str,
    floor_pct: u8,
) -> std::result::Result<(), u8> {
    if floor_pct == 0 || buckets.is_empty() {
        return Ok(());
    }
    let backend_lower = backend_id.to_ascii_lowercase();
    let relevant: Vec<&QuotaBucket> = buckets
        .iter()
        .filter(|b| {
            let prov = b.provider.to_ascii_lowercase();
            if backend_lower.starts_with("agy")
                || backend_lower.contains("gemini")
                || backend_lower.contains("neon")
            {
                prov.contains("gemini") || prov.contains("agy") || prov.contains("antigravity")
            } else if backend_lower.contains("claude")
                || backend_lower.contains("opus")
                || backend_lower.contains("sonnet")
                || backend_lower.contains("anthropic")
            {
                prov.contains("claude") || prov.contains("anthropic")
            } else if backend_lower.contains("codex")
                || backend_lower.contains("gpt")
                || backend_lower.contains("openai")
            {
                prov.contains("codex") || prov.contains("openai")
            } else if backend_lower.contains("openrouter") {
                prov.contains("openrouter")
            } else {
                !backend_lower.is_empty() && prov.contains(&backend_lower)
            }
        })
        .collect();

    // If no buckets exist for the chosen fixer backend's provider, do not block on unrelated providers.
    if relevant.is_empty() {
        return Ok(());
    }

    if let Some(min_pct) = relevant.iter().map(|b| b.remaining_pct).min() {
        if min_pct < floor_pct {
            return Err(min_pct);
        }
    }
    Ok(())
}

/// Deterministically choose a fixer backend:
/// - NEVER chooses any backend in `affected_backends` (`backend:<id>` on the card).
/// - NEVER chooses any backend in `cooldown_backends` (`backend_cooldowns`).
/// - Avoids `claude_pro` unless the bug is tagged `driver:claude_stream_json` or no other option exists.
pub fn select_fixer_backend(
    candidates: &[String],
    affected_backends: &HashSet<String>,
    cooldown_backends: &HashSet<String>,
    affected_drivers: &[String],
) -> Option<String> {
    let is_claude_driver_bug = affected_drivers
        .iter()
        .any(|d| d.eq_ignore_ascii_case("claude_stream_json"));

    let mut fallback_pro: Option<String> = None;
    for candidate in candidates {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            continue;
        }
        if affected_backends.contains(trimmed) {
            continue;
        }
        if cooldown_backends.contains(trimmed) {
            continue;
        }
        if !is_claude_driver_bug && trimmed.eq_ignore_ascii_case("claude_pro") {
            if fallback_pro.is_none() {
                fallback_pro = Some(trimmed.to_string());
            }
            continue;
        }
        return Some(trimmed.to_string());
    }
    fallback_pro
}

/// Deterministic auto-trigger gatekeeper. No LLM decides whether to dispatch.
pub fn evaluate_dispatch_eligibility(ctx: &DispatchContext<'_>) -> DispatchDecision {
    if !ctx.effective_mode.fix_enabled() {
        return DispatchDecision::Skip(DispatchBlockReason::ModeDisabled(ctx.effective_mode));
    }
    if ctx.hub_paused {
        return DispatchDecision::Skip(DispatchBlockReason::HubPaused);
    }
    // Note: QuietHours does NOT block silent worktree fix+test; only the Telegram approval card
    // notification is deferred until quiet hours end.
    let _ = ctx.in_quiet_hours;
    if let Some(job_id) = find_active_tau_repo_job(
        ctx.active_jobs,
        ctx.active_job_workspaces,
        ctx.repo_path,
        ctx.worktree_root,
    ) {
        return DispatchDecision::Skip(DispatchBlockReason::ActiveTauRepoJob(job_id));
    }
    if ctx.active_fix_jobs >= ctx.max_concurrent_fix_jobs {
        return DispatchDecision::Skip(DispatchBlockReason::ConcurrencyCapReached {
            active: ctx.active_fix_jobs,
            max: ctx.max_concurrent_fix_jobs,
        });
    }

    if !is_trusted_self_heal_card(ctx.card, ctx.accept_agent_bug_cards) {
        return DispatchDecision::Skip(DispatchBlockReason::UntrustedCardOrigin);
    }

    let has_bug = ctx
        .card
        .labels
        .iter()
        .any(|l| l.eq_ignore_ascii_case("bug"));
    if !has_bug {
        return DispatchDecision::Skip(DispatchBlockReason::NotBugCard);
    }
    if ctx
        .card
        .labels
        .iter()
        .any(|l| l.eq_ignore_ascii_case("signal:detector"))
    {
        return DispatchDecision::Skip(DispatchBlockReason::DetectorSignalExcluded);
    }
    for stop_label in ["needs-owner", "heal-exhausted", "heal-reverted", "self-heal-ready"] {
        if ctx
            .card
            .labels
            .iter()
            .any(|l| l.eq_ignore_ascii_case(stop_label))
        {
            return DispatchDecision::Skip(DispatchBlockReason::CardAlreadyEscalated(
                stop_label.to_string(),
            ));
        }
    }
    if !ctx.card.status.eq_ignore_ascii_case("ready") {
        return DispatchDecision::Skip(DispatchBlockReason::CardStatusNotReady(
            ctx.card.status.clone(),
        ));
    }

    let is_p0 = is_p0_bug_card(ctx.card);
    let effective_daily_cap = if is_p0 {
        ctx.max_fix_jobs_per_day.saturating_add(P0_DAILY_CAP_BONUS)
    } else {
        ctx.max_fix_jobs_per_day
    };
    if ctx.daily_fix_jobs_today >= effective_daily_cap {
        return DispatchDecision::Skip(DispatchBlockReason::DailyCapReached {
            used: ctx.daily_fix_jobs_today,
            max: effective_daily_cap,
        });
    }

    let attempts = ctx.card_state.map(|s| s.attempts).unwrap_or(0);
    if attempts >= ctx.max_attempts_per_bug {
        return DispatchDecision::Skip(DispatchBlockReason::MaxAttemptsReached {
            attempts,
            max: ctx.max_attempts_per_bug,
        });
    }

    let fingerprint = extract_card_fingerprint(ctx.card);
    let cooldown_secs = (ctx.per_fingerprint_cooldown_hours as i64).saturating_mul(3600);
    if cooldown_secs > 0 {
        if let Some(last_ts) = ctx.last_fingerprint_attempt_unix {
            let elapsed = ctx.now_unix.saturating_sub(last_ts);
            if elapsed < cooldown_secs {
                return DispatchDecision::Skip(DispatchBlockReason::FingerprintCooldown {
                    remaining_secs: cooldown_secs - elapsed,
                });
            }
        }
    }

    let affected_backends = extract_affected_backends(ctx.card);
    let affected_drivers = extract_affected_drivers(ctx.card);
    let Some(fixer_backend) = select_fixer_backend(
        ctx.candidate_backends,
        &affected_backends,
        ctx.cooldown_backends,
        &affected_drivers,
    ) else {
        return DispatchDecision::Skip(DispatchBlockReason::NoEligibleFixerBackend);
    };

    if let Err(remaining_pct) = check_quota_floor(
        ctx.quota_buckets,
        &fixer_backend,
        ctx.quota_floor_pct,
    ) {
        return DispatchDecision::Skip(DispatchBlockReason::BelowQuotaFloor {
            remaining_pct,
            floor_pct: ctx.quota_floor_pct,
        });
    }

    DispatchDecision::Dispatch {
        fixer_backend,
        fingerprint,
        is_p0,
    }
}

/// Build the deterministic, lint-checked fixer worker prompt template using default diff ceilings.
pub fn build_fixer_prompt(
    card: &BoardCard,
    fingerprint: &str,
    worktree: &WorktreeInfo,
    attempt: u32,
    max_attempts: u32,
    prior_blockers: &[String],
    replan_guidance: Option<&str>,
) -> Result<String> {
    build_fixer_prompt_with_limits(
        card,
        fingerprint,
        worktree,
        attempt,
        max_attempts,
        prior_blockers,
        replan_guidance,
        MAX_DIFF_FILES,
        MAX_DIFF_LINES,
    )
}

/// Build the deterministic, lint-checked fixer worker prompt template with configured diff ceilings.
#[allow(clippy::too_many_arguments)]
pub fn build_fixer_prompt_with_limits(
    card: &BoardCard,
    fingerprint: &str,
    worktree: &WorktreeInfo,
    attempt: u32,
    max_attempts: u32,
    prior_blockers: &[String],
    replan_guidance: Option<&str>,
    max_diff_files: usize,
    max_diff_lines: usize,
) -> Result<String> {
    let affected_backends: Vec<String> = extract_affected_backends(card).into_iter().collect();
    let affected_drivers = extract_affected_drivers(card);

    let mut sections = vec![
        format!(
            "Self-Heal Fix Task (attempt {attempt}/{max_attempts}) for card `{}`: {}",
            card.id, card.title
        ),
        format!("Fingerprint: `{fingerprint}`"),
        format!(
            "Affected drivers: {} | Affected backends: {}",
            if affected_drivers.is_empty() {
                "none".to_string()
            } else {
                affected_drivers.join(", ")
            },
            if affected_backends.is_empty() {
                "none".to_string()
            } else {
                affected_backends.join(", ")
            }
        ),
        format!(
            "Isolated worktree: `{}` on branch `{}` (base `{}` @ `{}`)",
            worktree.worktree_path.display(),
            worktree.branch_name,
            worktree.base_ref,
            &worktree.base_sha[..worktree.base_sha.len().min(12)]
        ),
        String::new(),
        "Evidence & Card Notes:".to_string(),
        card.notes.trim().to_string(),
        String::new(),
        "Required Workflow:".to_string(),
        "1. Write a failing regression test FIRST (`#[test]` or `tests/*`) that reproduces the bug on the base commit.".to_string(),
        format!(
            "2. Implement the minimal, clean fix in this worktree ONLY (<= {max_diff_files} files, <= {max_diff_lines} changed lines, zero deleted tests, zero new Cargo.toml dependencies)."
        ),
        "3. Run `cargo clippy --all-targets --locked -- -D warnings` and `cargo test --locked` and verify 100% pass.".to_string(),
        format!(
            "4. Commit all changes as a SINGLE squash commit on `{}` whose commit message includes the trailer `Self-Heal: {}`.",
            worktree.branch_name, card.id
        ),
        "5. Strict boundaries: do NOT push, tag, release, modify `~/.config/tau/`, restart the daemon, or include any PII/secrets/personal paths.".to_string(),
    ];

    if !prior_blockers.is_empty() {
        sections.push(String::new());
        sections.push("Prior Reviewer Blockers (MUST resolve every item):".to_string());
        for (i, b) in prior_blockers.iter().enumerate() {
            sections.push(format!("{}. {b}", i + 1));
        }
    }

    if let Some(plan) = replan_guidance.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(String::new());
        sections.push("Convergence Re-Plan Guidance:".to_string());
        sections.push(plan.to_string());
    }

    let prompt = sections.join("\n");
    lint_prompt_is_compliant(&prompt)?;
    Ok(prompt)
}

// ============================================================================
// 4. Fix Pipeline, Git Worktree Isolation, & Daemon-Run Verification Gates
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeInfo {
    pub branch_name: String,
    pub worktree_path: PathBuf,
    pub base_ref: String,
    pub base_sha: String,
}

/// Produce a clean git-branch-safe slug from a bug card title.
pub fn slugify_card_title(title: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 32 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "fix".to_string()
    } else {
        trimmed
    }
}

pub fn sanitize_git_ref_component(raw: &str) -> Result<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect();
    if clean.is_empty() || clean.starts_with('-') || clean.contains("..") {
        bail!("invalid git ref component '{raw}'");
    }
    Ok(clean)
}

/// Filter an environment iterator down to strictly allowlisted keys.
/// Ensures ZERO daemon secrets (`TAU_*`, `TELEGRAM_*`, `OPENROUTER_*`, `OP_*`, etc.) leak into
/// daemon-spawned git or cargo verification subprocesses.
pub fn filter_safe_env<I, K, V>(vars: I, allowed_keys: &[&str]) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let mut out = BTreeMap::new();
    for (k, v) in vars {
        let ks = k.into();
        if allowed_keys.iter().any(|allowed| *allowed == ks) {
            out.insert(ks, v.into());
        }
    }
    out
}

pub fn build_safe_cargo_env() -> BTreeMap<String, String> {
    filter_safe_env(std::env::vars(), SAFE_CARGO_ENV_KEYS)
}

pub fn build_safe_git_env() -> BTreeMap<String, String> {
    filter_safe_env(std::env::vars(), SAFE_GIT_ENV_KEYS)
}

/// Prepend security-hardening config flags to every daemon git invocation so a tampered worktree
/// or repository config can never execute hooks or fsmonitor helpers as the daemon user.
pub fn build_hardened_git_args<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut out = Vec::with_capacity(args.len() + 4);
    out.push("-c");
    out.push("core.fsmonitor=false");
    out.push("-c");
    out.push("core.hooksPath=/dev/null");
    out.extend_from_slice(args);
    out
}

/// Verify that `cwd/.git` has not been tampered with before running git as the daemon:
/// - Rejects symlinks on `cwd/.git`.
/// - If `cwd/.git` is a regular directory (main repo checkout), allows it.
/// - If `cwd/.git` is a regular file (git worktree pointer), parses `gitdir: <path>`, rejects
///   path traversal (`..`) or symlink targets, canonicalizes it, and verifies it points strictly
///   inside `<expected_repo_path>/.git/worktrees/` (when `expected_repo_path` is provided) or
///   under a `<repo>/.git/worktrees/<name>` directory.
pub fn verify_worktree_git_pointer(cwd: &Path, expected_repo_path: Option<&Path>) -> Result<()> {
    let dot_git = cwd.join(".git");
    let meta = match std::fs::symlink_metadata(&dot_git) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if expected_repo_path.is_some() {
                bail!("refusing git in {}: missing .git worktree pointer", cwd.display());
            }
            return Ok(());
        }
        Err(err) => {
            return Err(err).with_context(|| format!("failed inspecting {}", dot_git.display()));
        }
    };

    if meta.file_type().is_symlink() {
        bail!(
            "refusing git in {}: .git is a symlink (tampered worktree)",
            cwd.display()
        );
    }
    if meta.is_dir() {
        return Ok(());
    }
    if !meta.is_file() {
        bail!(
            "refusing git in {}: .git is neither a directory nor a regular file",
            cwd.display()
        );
    }

    let raw = std::fs::read_to_string(&dot_git)
        .with_context(|| format!("failed reading {}", dot_git.display()))?;
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("gitdir:") else {
        bail!(
            "refusing git in {}: .git file does not start with 'gitdir:'",
            cwd.display()
        );
    };
    let target_str = rest.trim();
    if target_str.is_empty() || target_str.contains('\n') || target_str.contains('\r') {
        bail!(
            "refusing git in {}: malformed gitdir pointer in .git",
            cwd.display()
        );
    }
    let raw_target = Path::new(target_str);
    if raw_target
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        bail!(
            "refusing git in {}: .git gitdir pointer contains parent traversal ('..')",
            cwd.display()
        );
    }
    let resolved = if raw_target.is_absolute() {
        raw_target.to_path_buf()
    } else {
        cwd.join(raw_target)
    };
    let target_meta = std::fs::symlink_metadata(&resolved).with_context(|| {
        format!(
            "refusing git in {}: gitdir target '{}' does not exist",
            cwd.display(),
            resolved.display()
        )
    })?;
    if target_meta.file_type().is_symlink() || !target_meta.is_dir() {
        bail!(
            "refusing git in {}: gitdir target '{}' must be a real directory (not symlink)",
            cwd.display(),
            resolved.display()
        );
    }

    let canon_target = std::fs::canonicalize(&resolved).with_context(|| {
        format!(
            "refusing git in {}: failed canonicalizing gitdir '{}'",
            cwd.display(),
            resolved.display()
        )
    })?;

    if let Some(repo) = expected_repo_path {
        let expected_worktrees = std::fs::canonicalize(repo.join(".git").join("worktrees"))
            .with_context(|| {
                format!(
                    "refusing git in {}: repo '{}' has no canonical .git/worktrees directory",
                    cwd.display(),
                    repo.display()
                )
            })?;
        if !canon_target.starts_with(&expected_worktrees) || canon_target == expected_worktrees {
            bail!(
                "refusing git in {}: .git pointer '{}' escapes repo worktrees dir '{}'",
                cwd.display(),
                canon_target.display(),
                expected_worktrees.display()
            );
        }
    } else {
        let parent_ok = canon_target
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some("worktrees");
        let grandparent_ok = canon_target
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some(".git");
        if !(parent_ok && grandparent_ok) {
            bail!(
                "refusing git in {}: .git pointer '{}' is not under a .git/worktrees directory",
                cwd.display(),
                canon_target.display()
            );
        }
    }

    Ok(())
}

#[derive(Debug)]
struct SubprocessOutput {
    success: bool,
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[cfg(unix)]
fn terminate_process_group(pid: u32) {
    use nix::sys::signal::{killpg, Signal};
    use nix::unistd::Pid;
    let pgid = Pid::from_raw(pid as i32);
    let _ = killpg(pgid, Signal::SIGTERM);
    std::thread::sleep(Duration::from_millis(200));
    let _ = killpg(pgid, Signal::SIGKILL);
}

fn run_command_with_timeout(
    program: &Path,
    args: &[&str],
    cwd: &Path,
    safe_env: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<SubprocessOutput> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(safe_env);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning {} {:?} in {}", program.display(), args, cwd.display()))?;
    let pid = child.id();

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if started.elapsed() >= timeout {
                    #[cfg(unix)]
                    terminate_process_group(pid);
                    #[cfg(not(unix))]
                    {
                        let _ = child.kill();
                    }
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    bail!(
                        "command {} {:?} timed out after {}s (process group reaped)",
                        program.display(),
                        args,
                        timeout.as_secs()
                    );
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => {
                #[cfg(unix)]
                terminate_process_group(pid);
                let _ = child.wait();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(err).context("failed polling subprocess status");
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    Ok(SubprocessOutput {
        success: status.success(),
        exit_code: status.code(),
        stdout: String::from_utf8_lossy(&stdout_bytes).to_string(),
        stderr: String::from_utf8_lossy(&stderr_bytes).to_string(),
    })
}

fn run_git_sync_checked(
    cwd: &Path,
    expected_repo_path: Option<&Path>,
    args: &[&str],
    timeout: Duration,
) -> Result<String> {
    verify_worktree_git_pointer(cwd, expected_repo_path)?;
    let hardened_args = build_hardened_git_args(args);
    let safe_env = build_safe_git_env();
    let output = run_command_with_timeout(Path::new("git"), &hardened_args, cwd, &safe_env, timeout)?;
    if !output.success {
        bail!(
            "git {:?} failed (exit {:?}): {}{}",
            args,
            output.exit_code,
            output.stderr.trim(),
            if output.stdout.trim().is_empty() {
                String::new()
            } else {
                format!(" | stdout: {}", output.stdout.trim())
            }
        );
    }
    Ok(output.stdout.trim().to_string())
}

fn run_git_sync(cwd: &Path, args: &[&str]) -> Result<String> {
    run_git_sync_checked(cwd, None, args, Duration::from_secs(GIT_CMD_TIMEOUT_SECS))
}

fn run_git_sync_in_worktree(repo_path: &Path, worktree_path: &Path, args: &[&str]) -> Result<String> {
    run_git_sync_checked(
        worktree_path,
        Some(repo_path),
        args,
        Duration::from_secs(GIT_CMD_TIMEOUT_SECS),
    )
}

/// Resolve the base ref SHA (`origin/main` preferred, falling back to `main` or `HEAD`).
pub fn resolve_base_ref(repo_path: &Path, preferred_base_ref: &str) -> Result<(String, String)> {
    let candidates = if preferred_base_ref.trim().is_empty() {
        vec!["origin/main", "main", "HEAD"]
    } else {
        vec![preferred_base_ref.trim(), "main", "HEAD"]
    };
    for cand in candidates {
        if let Ok(sha) = run_git_sync(repo_path, &["rev-parse", "--verify", cand]) {
            if !sha.is_empty() {
                return Ok((cand.to_string(), sha));
            }
        }
    }
    bail!(
        "could not resolve any base ref (tried '{preferred_base_ref}', 'main', 'HEAD') in {}",
        repo_path.display()
    )
}

/// Create an isolated worktree for a fix branch:
/// `git worktree add <worktree_root>/<card> -B heal/<card>-<slug> <base_sha>`.
pub fn prepare_fix_worktree(
    repo_path: &Path,
    worktree_root: &Path,
    card_id: &str,
    card_title: &str,
    preferred_base_ref: &str,
) -> Result<WorktreeInfo> {
    let safe_card = sanitize_git_ref_component(card_id)?;
    let slug = slugify_card_title(card_title);
    let branch_name = format!("heal/{safe_card}-{slug}");
    let worktree_path = worktree_root.join(&safe_card);

    std::fs::create_dir_all(worktree_root)
        .with_context(|| format!("failed creating worktree root {}", worktree_root.display()))?;

    let (base_ref, base_sha) = resolve_base_ref(repo_path, preferred_base_ref)?;

    // Clean any leftover worktree from a prior attempt on this card.
    if worktree_path.exists() {
        let wt_str = worktree_path.to_string_lossy().to_string();
        let _ = run_git_sync(repo_path, &["worktree", "remove", "--force", &wt_str]);
        if worktree_path.exists() {
            let _ = std::fs::remove_dir_all(&worktree_path);
        }
        let _ = run_git_sync(repo_path, &["worktree", "prune"]);
    }

    let wt_str = worktree_path.to_string_lossy().to_string();
    run_git_sync(
        repo_path,
        &["worktree", "add", &wt_str, "-B", &branch_name, &base_sha],
    )?;

    Ok(WorktreeInfo {
        branch_name,
        worktree_path,
        base_ref,
        base_sha,
    })
}

/// Ensure the fix branch contains exactly ONE squash commit above `base_sha` with the
/// required `Self-Heal: <card-id>` trailer. Returns the resulting `head_sha`.
pub fn ensure_single_squash_commit(
    worktree_path: &Path,
    base_sha: &str,
    card_id: &str,
    card_title: &str,
) -> Result<String> {
    ensure_single_squash_commit_checked(None, worktree_path, base_sha, card_id, card_title)
}

pub fn ensure_single_squash_commit_in_repo(
    repo_path: &Path,
    worktree_path: &Path,
    base_sha: &str,
    card_id: &str,
    card_title: &str,
) -> Result<String> {
    ensure_single_squash_commit_checked(Some(repo_path), worktree_path, base_sha, card_id, card_title)
}

fn ensure_single_squash_commit_checked(
    expected_repo_path: Option<&Path>,
    worktree_path: &Path,
    base_sha: &str,
    card_id: &str,
    card_title: &str,
) -> Result<String> {
    let run_wt_git = |args: &[&str]| -> Result<String> {
        run_git_sync_checked(
            worktree_path,
            expected_repo_path,
            args,
            Duration::from_secs(GIT_CMD_TIMEOUT_SECS),
        )
    };
    let trailer = format!("Self-Heal: {card_id}");
    // Stage any uncommitted edits left by the worker.
    let status = run_wt_git(&["status", "--porcelain"])?;
    let range = format!("{base_sha}..HEAD");
    let commit_count: usize = run_wt_git(&["rev-list", "--count", &range])?
        .parse()
        .unwrap_or(0);

    if status.is_empty() && commit_count == 0 {
        bail!("fixer produced no changes on branch");
    }

    if status.is_empty() && commit_count == 1 {
        let msg = run_wt_git(&["log", "-1", "--pretty=%B"])?;
        if msg.lines().any(|l| l.trim() == trailer) {
            return run_wt_git(&["rev-parse", "HEAD"]);
        }
        let amended = format!("{}\n\n{trailer}", msg.trim());
        run_wt_git(&["commit", "--no-verify", "--amend", "-m", &amended])?;
        return run_wt_git(&["rev-parse", "HEAD"]);
    }

    // Soft-reset to base_sha, stage everything, and commit a single clean squash commit.
    if commit_count > 0 {
        run_wt_git(&["reset", "--soft", base_sha])?;
    }
    run_wt_git(&["add", "-A"])?;
    let staged = run_wt_git(&["diff", "--cached", "--name-only"])?;
    if staged.is_empty() {
        bail!("fixer produced empty diff after squashing");
    }
    let clean_title: String = card_title
        .lines()
        .next()
        .unwrap_or("self-heal fix")
        .trim()
        .chars()
        .take(72)
        .collect();
    let msg = format!("fix(self-heal): {clean_title}\n\n{trailer}");
    run_wt_git(&["commit", "--no-verify", "-m", &msg])?;
    run_wt_git(&["rev-parse", "HEAD"])
}

/// Extract names of newly added `#[test]` / `#[tokio::test]` functions from a unified diff.
/// Handles both newly added `#[test]` attributes and new `fn` declarations placed directly
/// under an unchanged context `#[test]` line (when git coalesces adjacent test lines).
pub fn extract_added_test_names(diff_text: &str) -> Vec<String> {
    let mut names: BTreeSet<String> = BTreeSet::new();
    let mut saw_added_test_attr = false;
    let mut saw_context_test_attr = false;
    let mut attr_lookahead = 0usize;

    for line in diff_text.lines() {
        if line.starts_with("+++ ") || line.starts_with("diff --git ") || line.starts_with("@@ ") {
            saw_added_test_attr = false;
            saw_context_test_attr = false;
            attr_lookahead = 0;
            continue;
        }
        if let Some(added) = line.strip_prefix('+') {
            if added.starts_with("++") {
                continue;
            }
            let trimmed = added.trim();
            if is_test_attribute_line(trimmed) {
                saw_added_test_attr = true;
                saw_context_test_attr = false;
                attr_lookahead = 6;
                continue;
            }
            if saw_added_test_attr || saw_context_test_attr {
                if let Some(fn_name) = parse_rust_fn_name(trimmed) {
                    names.insert(fn_name);
                    saw_added_test_attr = false;
                    saw_context_test_attr = false;
                    attr_lookahead = 0;
                    continue;
                }
                if attr_lookahead > 0 {
                    attr_lookahead -= 1;
                } else {
                    saw_added_test_attr = false;
                    saw_context_test_attr = false;
                }
            }
        } else if line.starts_with('-') {
            // Removed lines between context `#[test]` and `+ fn ...` should not cancel context lookahead.
            continue;
        } else {
            // Unchanged context line
            let trimmed = line.trim();
            if is_test_attribute_line(trimmed) {
                saw_context_test_attr = true;
                attr_lookahead = 6;
                continue;
            }
            if saw_added_test_attr {
                if let Some(fn_name) = parse_rust_fn_name(trimmed) {
                    names.insert(fn_name);
                    saw_added_test_attr = false;
                    attr_lookahead = 0;
                } else if attr_lookahead > 0 {
                    attr_lookahead -= 1;
                } else {
                    saw_added_test_attr = false;
                }
            } else if saw_context_test_attr {
                if parse_rust_fn_name(trimmed).is_some() || attr_lookahead == 0 {
                    saw_context_test_attr = false;
                } else {
                    attr_lookahead -= 1;
                }
            }
        }
    }

    names.into_iter().collect()
}

/// Detect any deleted or replaced `#[test]` / `#[tokio::test]` functions in a unified diff.
/// Catches:
/// - removed `#[test]` + removed `fn old_name`
/// - removed `#[test]` stripped off an existing context `fn old_name`
/// - unchanged context `#[test]` followed by removed `fn old_name` (replaced/renamed test!)
pub fn detect_deleted_tests(diff_text: &str) -> Vec<String> {
    let added: HashSet<String> = extract_added_test_names(diff_text).into_iter().collect();
    let mut deleted: BTreeSet<String> = BTreeSet::new();
    let mut saw_removed_attr = false;
    let mut saw_context_attr = false;
    let mut lookahead = 0usize;
    let mut removed_attr_count = 0usize;
    let mut added_attr_count = 0usize;

    for line in diff_text.lines() {
        if line.starts_with("diff --git ") || line.starts_with("@@ ") {
            saw_removed_attr = false;
            saw_context_attr = false;
            lookahead = 0;
            continue;
        }
        if let Some(added_line) = line.strip_prefix('+') {
            if !added_line.starts_with("++") && is_test_attribute_line(added_line.trim()) {
                added_attr_count += 1;
            }
            continue;
        }
        if let Some(removed_line) = line.strip_prefix('-') {
            if removed_line.starts_with("--") {
                continue;
            }
            let trimmed = removed_line.trim();
            if is_test_attribute_line(trimmed) {
                saw_removed_attr = true;
                saw_context_attr = false;
                lookahead = 6;
                removed_attr_count += 1;
                continue;
            }
            if saw_removed_attr || saw_context_attr {
                if let Some(fn_name) = parse_rust_fn_name(trimmed) {
                    if !added.contains(&fn_name) {
                        deleted.insert(fn_name);
                    }
                    saw_removed_attr = false;
                    saw_context_attr = false;
                    lookahead = 0;
                    continue;
                }
                if lookahead > 0 {
                    lookahead -= 1;
                } else {
                    saw_removed_attr = false;
                    saw_context_attr = false;
                }
            }
        } else {
            let trimmed = line.trim();
            if is_test_attribute_line(trimmed) {
                saw_context_attr = true;
                lookahead = 6;
                continue;
            }
            if saw_removed_attr {
                // Context line right after removed #[test] (attribute stripped off existing fn!)
                if let Some(fn_name) = parse_rust_fn_name(trimmed) {
                    if !added.contains(&fn_name) {
                        deleted.insert(fn_name);
                    }
                    saw_removed_attr = false;
                    lookahead = 0;
                } else if lookahead > 0 {
                    lookahead -= 1;
                } else {
                    saw_removed_attr = false;
                }
            } else if saw_context_attr {
                if parse_rust_fn_name(trimmed).is_some() || lookahead == 0 {
                    saw_context_attr = false;
                } else {
                    lookahead -= 1;
                }
            }
        }
    }

    // Fallback: if #[test] attributes were removed without an identified fn name and net removed > added
    if deleted.is_empty() && removed_attr_count > added_attr_count {
        deleted.insert(format!(
            "<unnamed_deleted_test_attr x{}>",
            removed_attr_count - added_attr_count
        ));
    }

    deleted.into_iter().collect()
}

fn is_test_attribute_line(trimmed: &str) -> bool {
    trimmed == "#[test]"
        || trimmed.starts_with("#[tokio::test")
        || trimmed.starts_with("#[test]")
        || trimmed.contains("#[test]")
        || trimmed.contains("#[tokio::test")
}

fn parse_rust_fn_name(trimmed: &str) -> Option<String> {
    let idx = trimmed.find("fn ")?;
    // Ignore comments
    if trimmed.starts_with("//") {
        return None;
    }
    let after = &trimmed[idx + 3..];
    let name: String = after
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

/// Detect any added dependency entries in any `Cargo.toml` touched by the diff.
pub fn detect_new_cargo_dependencies(diff_text: &str) -> Vec<String> {
    let mut findings = Vec::new();
    let mut in_cargo_toml = false;
    let mut in_dep_section = false;

    for line in diff_text.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            let lower = rest.to_ascii_lowercase();
            in_cargo_toml = lower.contains("cargo.toml");
            in_dep_section = false;
            continue;
        }
        if !in_cargo_toml {
            continue;
        }
        if line.starts_with("+++ ") || line.starts_with("--- ") {
            continue;
        }
        if line.starts_with("@@ ") {
            // Check hunk header context (e.g. `@@ -10,6 +10,7 @@ [dependencies]`)
            let lower = line.to_ascii_lowercase();
            if lower.contains("dependencies]") {
                in_dep_section = true;
            }
            continue;
        }

        let (is_added, content) = if let Some(a) = line.strip_prefix('+') {
            (true, a.trim())
        } else if line.starts_with('-') {
            continue;
        } else {
            (false, line.trim())
        };

        if content.starts_with('[') && content.ends_with(']') {
            let lower = content.to_ascii_lowercase();
            in_dep_section = lower.contains("dependencies");
            continue;
        }

        if is_added && in_dep_section && !content.is_empty() && !content.starts_with('#') {
            if let Some((key, _)) = content.split_once('=') {
                let dep = key.trim();
                if !dep.is_empty() {
                    findings.push(dep.to_string());
                }
            }
        }
    }

    findings
}

/// Extract ONLY the test changes from a unified diff so the daemon can apply them onto
/// `base_sha` for red/green verification.
/// - Includes every file under `tests/` in full.
/// - For `src/` files, includes hunks that add `#[test]` / `#[tokio::test]` or live inside a
///   `#[cfg(test)]` / `mod tests` section.
pub fn extract_test_only_patch(diff_text: &str) -> Result<String> {
    let mut out = String::new();
    let mut file_sections: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();

    for line in diff_text.lines() {
        if line.starts_with("diff --git ") && !current.is_empty() {
            file_sections.push(current);
            current = Vec::new();
        }
        current.push(line);
    }
    if !current.is_empty() {
        file_sections.push(current);
    }

    for section in file_sections {
        let Some(first) = section.first() else {
            continue;
        };
        if !first.starts_with("diff --git ") {
            continue;
        }
        let target_path = section
            .iter()
            .find_map(|l| l.strip_prefix("+++ ").map(risk::normalize_repo_path))
            .unwrap_or_default();

        if target_path.starts_with("tests/") {
            for l in &section {
                out.push_str(l);
                out.push('\n');
            }
            continue;
        }

        // Split header vs hunks for non-`tests/` files.
        let mut header_lines: Vec<&str> = Vec::new();
        let mut hunks: Vec<Vec<&str>> = Vec::new();
        let mut cur_hunk: Vec<&str> = Vec::new();
        let mut seen_hunk = false;

        for l in &section {
            if l.starts_with("@@ ") {
                seen_hunk = true;
                if !cur_hunk.is_empty() {
                    hunks.push(cur_hunk);
                    cur_hunk = Vec::new();
                }
                cur_hunk.push(l);
            } else if seen_hunk {
                cur_hunk.push(l);
            } else {
                header_lines.push(l);
            }
        }
        if !cur_hunk.is_empty() {
            hunks.push(cur_hunk);
        }

        let kept_hunks: Vec<&Vec<&str>> = hunks
            .iter()
            .filter(|h| hunk_is_test_hunk(h))
            .collect();

        if !kept_hunks.is_empty() {
            for hl in &header_lines {
                out.push_str(hl);
                out.push('\n');
            }
            for h in kept_hunks {
                for l in h.iter() {
                    out.push_str(l);
                    out.push('\n');
                }
            }
        }
    }

    if out.trim().is_empty() {
        bail!("diff contains no extractable test-only patch hunks");
    }
    Ok(out)
}

fn hunk_is_test_hunk(hunk: &[&str]) -> bool {
    let header_mentions_tests = hunk.first().is_some_and(|h| {
        let lower = h.to_ascii_lowercase();
        lower.contains("mod tests") || lower.contains("cfg(test)")
    });
    let adds_test_attr = hunk.iter().any(|l| {
        l.strip_prefix('+')
            .is_some_and(|a| is_test_attribute_line(a.trim()) || a.contains("#[cfg(test)]"))
    });
    header_mentions_tests || adds_test_attr
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GateCheckResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GateReport {
    pub passed: bool,
    pub base_sha: String,
    pub head_sha: String,
    pub added_tests: Vec<String>,
    pub changed_files: Vec<String>,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub risk: risk::RiskAssessment,
    pub checks: Vec<GateCheckResult>,
}

impl GateReport {
    pub fn diff_stats_summary(&self) -> String {
        format!(
            "+{} / -{} across {} file(s)",
            self.added_lines,
            self.removed_lines,
            self.changed_files.len()
        )
    }

    pub fn concise_log(&self) -> String {
        self.checks
            .iter()
            .map(|c| {
                let icon = if c.passed { "PASS" } else { "FAIL" };
                format!("[{icon}] {}: {}", c.name, c.detail)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Clone)]
pub struct DaemonGateOptions {
    pub run_red_green: bool,
    pub run_clippy: bool,
    pub run_full_tests: bool,
    pub cargo_bin: PathBuf,
    pub os_usernames: Vec<String>,
    pub max_diff_lines: usize,
    pub max_diff_files: usize,
    pub auto_merge_max_diff_lines: usize,
}

impl Default for DaemonGateOptions {
    fn default() -> Self {
        Self {
            run_red_green: true,
            run_clippy: true,
            run_full_tests: true,
            cargo_bin: PathBuf::from("cargo"),
            os_usernames: collect_current_os_usernames(),
            max_diff_lines: MAX_DIFF_LINES,
            max_diff_files: MAX_DIFF_FILES,
            auto_merge_max_diff_lines: AUTO_MERGE_MAX_DIFF_LINES,
        }
    }
}

impl DaemonGateOptions {
    pub fn from_self_heal_config(cfg: &SelfHealConfig) -> Self {
        Self {
            max_diff_lines: cfg.max_diff_lines,
            max_diff_files: cfg.max_diff_files,
            auto_merge_max_diff_lines: cfg.auto_merge_max_diff_lines,
            ..Self::default()
        }
    }
}

struct EphemeralWorktreeGuard {
    repo_path: PathBuf,
    worktree_path: PathBuf,
}

impl Drop for EphemeralWorktreeGuard {
    fn drop(&mut self) {
        let wt = self.worktree_path.to_string_lossy().to_string();
        let _ = run_git_sync(&self.repo_path, &["worktree", "remove", "--force", &wt]);
        if self.worktree_path.exists() {
            let _ = std::fs::remove_dir_all(&self.worktree_path);
        }
        let _ = run_git_sync(&self.repo_path, &["worktree", "prune"]);
    }
}

/// Run a cargo command with cleared environment (minimal safe keys only) and a bounded timeout,
/// reaping the entire process group via `killpg` on timeout. Returns `(success, stdout, stderr)`.
pub fn run_cargo_cmd_with_timeout(
    cargo_bin: &Path,
    cwd: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<(bool, String, String)> {
    let safe_env = build_safe_cargo_env();
    let out = run_command_with_timeout(cargo_bin, args, cwd, &safe_env, timeout)?;
    Ok((out.success, out.stdout, out.stderr))
}

fn run_cargo_cmd_full(cargo_bin: &Path, cwd: &Path, args: &[&str]) -> Result<(bool, String, String)> {
    run_cargo_cmd_with_timeout(
        cargo_bin,
        cwd,
        args,
        Duration::from_secs(CARGO_GATE_TIMEOUT_SECS),
    )
}

fn run_cargo_cmd(cargo_bin: &Path, cwd: &Path, args: &[&str]) -> Result<(bool, String)> {
    let (ok, stdout, stderr) = run_cargo_cmd_full(cargo_bin, cwd, args)?;
    let combined = format!("{}\n{}", stdout.trim(), stderr.trim())
        .trim()
        .to_string();
    let snippet: String = combined
        .chars()
        .rev()
        .take(600)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    Ok((ok, snippet))
}

/// Match bare added test function names (from unified diff) against full test paths produced by
/// `cargo test -- --list` (e.g. `foo::tests::my_test: test` or `integration_fn: test`).
pub fn parse_cargo_test_list_matches(list_stdout: &str, added_tests: &[String]) -> Vec<String> {
    let mut matches: BTreeSet<String> = BTreeSet::new();
    for raw_line in list_stdout.lines() {
        let trimmed = raw_line.trim();
        let Some(full_path) = trimmed.strip_suffix(": test") else {
            continue;
        };
        let full_path = full_path.trim();
        if full_path.is_empty() {
            continue;
        }
        for bare in added_tests {
            let bare = bare.trim();
            if bare.is_empty() {
                continue;
            }
            if full_path == bare || full_path.ends_with(&format!("::{bare}")) {
                matches.insert(full_path.to_string());
            }
        }
    }
    matches.into_iter().collect()
}

/// Parse `test result: ... N passed; M failed; ...` summary lines from `cargo test` output.
/// Returns `(total_passed, total_failed)` summed across all test binaries executed.
pub fn parse_cargo_test_summary(output: &str) -> (usize, usize) {
    let mut total_passed = 0usize;
    let mut total_failed = 0usize;
    for raw_line in output.lines() {
        let trimmed = raw_line.trim();
        if !trimmed.starts_with("test result:") {
            continue;
        }
        // Format: `test result: ok. 1 passed; 0 failed; 0 ignored; ...`
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        for w in tokens.windows(2) {
            let count_str = w[0].trim_matches(|c: char| !c.is_ascii_digit());
            let label = w[1].trim_matches(|c: char| !c.is_ascii_alphabetic());
            if let Ok(n) = count_str.parse::<usize>() {
                if label == "passed" {
                    total_passed = total_passed.saturating_add(n);
                } else if label == "failed" {
                    total_failed = total_failed.saturating_add(n);
                }
            }
        }
    }
    (total_passed, total_failed)
}

/// Real red/green test verification:
/// 1. Checks out `base_sha` in an ephemeral detached worktree.
/// 2. Applies ONLY the test-only patch via `git apply`.
/// 3. Resolves exact full test paths via `cargo test --locked -- --list` (or accepts compile
///    failure on base as genuine RED when the test references newly added/fixed symbols).
/// 4. Runs each resolved full test path with `-- --exact`, parses `test result: N passed; M failed`,
///    and requires genuine RED (test failed with `failed >= 1`, or base test patch failed to compile).
/// 5. Cleans up ephemeral worktree, then resolves full test paths on `head_worktree_path`, runs
///    each resolved test with `-- --exact`, and REQUIRES `passed >= 1` and `failed == 0` (`ran >= 1`)!
pub fn verify_red_green(
    repo_path: &Path,
    head_worktree_path: &Path,
    base_sha: &str,
    diff_text: &str,
    added_tests: &[String],
    cargo_bin: &Path,
) -> GateCheckResult {
    if added_tests.is_empty() {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: "no added test names to verify".to_string(),
        };
    }

    if let Err(err) = verify_worktree_git_pointer(head_worktree_path, Some(repo_path)) {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!("head worktree .git verification failed: {err}"),
        };
    }

    let test_patch = match extract_test_only_patch(diff_text) {
        Ok(p) => p,
        Err(err) => {
            return GateCheckResult {
                name: "red_green".to_string(),
                passed: false,
                detail: format!("failed extracting test-only patch: {err}"),
            };
        }
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "tau-heal-redgreen-{}",
        &Uuid::new_v4().simple().to_string()[..12]
    ));
    let tmp_str = tmp_dir.to_string_lossy().to_string();
    if let Err(err) = run_git_sync(
        repo_path,
        &["worktree", "add", "--detach", &tmp_str, base_sha],
    ) {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!("failed creating ephemeral base worktree: {err}"),
        };
    }
    let _guard = EphemeralWorktreeGuard {
        repo_path: repo_path.to_path_buf(),
        worktree_path: tmp_dir.clone(),
    };

    // Write patch to temp file and apply cleanly onto base worktree.
    let patch_file = tmp_dir.join(".tau-redgreen-test.patch");
    if let Err(err) = std::fs::write(&patch_file, &test_patch) {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!("failed writing test patch: {err}"),
        };
    }
    let patch_str = patch_file.to_string_lossy().to_string();
    let apply_res =
        run_git_sync_in_worktree(repo_path, &tmp_dir, &["apply", "--whitespace=nowarn", &patch_str]);
    let _ = std::fs::remove_file(&patch_file);
    if let Err(err) = apply_res {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!("test-only patch did not apply cleanly to base commit: {err}"),
        };
    }

    // Step A (RED): discover full test paths on base + test-only patch.
    let mut red_confirmed = false;
    let base_list = match run_cargo_cmd_full(cargo_bin, &tmp_dir, &["test", "--locked", "--", "--list"]) {
        Ok(res) => res,
        Err(err) => {
            return GateCheckResult {
                name: "red_green".to_string(),
                passed: false,
                detail: format!("failed listing tests on base worktree: {err}"),
            };
        }
    };

    if !base_list.0 {
        // Test patch failed to compile against base commit (e.g. calls new helper/fix API):
        // genuine RED as long as GREEN compiles and runs >= 1 test on head!
        red_confirmed = true;
    } else {
        let base_full_paths = parse_cargo_test_list_matches(&base_list.1, added_tests);
        if base_full_paths.is_empty() {
            return GateCheckResult {
                name: "red_green".to_string(),
                passed: false,
                detail: format!(
                    "added test(s) {} not found in `cargo test -- --list` on base commit",
                    added_tests.join(", ")
                ),
            };
        }
        for full_path in &base_full_paths {
            let args = ["test", "--locked", full_path.as_str(), "--", "--exact"];
            match run_cargo_cmd_full(cargo_bin, &tmp_dir, &args) {
                Ok((ok, stdout, stderr)) => {
                    let combined = format!("{stdout}\n{stderr}");
                    let (passed, failed) = parse_cargo_test_summary(&combined);
                    if !ok && failed >= 1 {
                        red_confirmed = true;
                        break;
                    }
                    if passed + failed == 0 {
                        if !ok {
                            // Compilation or harness failure on base counts as RED.
                            red_confirmed = true;
                            break;
                        }
                        return GateCheckResult {
                            name: "red_green".to_string(),
                            passed: false,
                            detail: format!(
                                "cargo test ran 0 tests for '{full_path}' on base commit (invalid RED check)"
                            ),
                        };
                    }
                }
                Err(err) => {
                    return GateCheckResult {
                        name: "red_green".to_string(),
                        passed: false,
                        detail: format!("failed executing cargo test on base worktree: {err}"),
                    };
                }
            }
        }
    }

    if !red_confirmed {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!(
                "new test(s) {} already PASSED on base commit (failed RED check)",
                added_tests.join(", ")
            ),
        };
    }

    // Drop ephemeral worktree before running GREEN on head worktree.
    drop(_guard);

    // Step B (GREEN): list full test paths on head worktree and require EVERY added test to exist
    // and execute with `passed >= 1` and `failed == 0`!
    let head_list = match run_cargo_cmd_full(
        cargo_bin,
        head_worktree_path,
        &["test", "--locked", "--", "--list"],
    ) {
        Ok(res) => res,
        Err(err) => {
            return GateCheckResult {
                name: "red_green".to_string(),
                passed: false,
                detail: format!("failed listing tests on head worktree: {err}"),
            };
        }
    };
    if !head_list.0 {
        let snippet: String = format!("{}\n{}", head_list.1.trim(), head_list.2.trim())
            .chars()
            .rev()
            .take(500)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: format!("cargo test -- --list failed on head worktree (GREEN check): {snippet}"),
        };
    }

    let head_full_paths = parse_cargo_test_list_matches(&head_list.1, added_tests);
    for bare in added_tests {
        let found = head_full_paths
            .iter()
            .any(|fp| fp == bare || fp.ends_with(&format!("::{bare}")));
        if !found {
            return GateCheckResult {
                name: "red_green".to_string(),
                passed: false,
                detail: format!(
                    "added test '{bare}' not found in `cargo test -- --list` on head commit (GREEN check)"
                ),
            };
        }
    }

    let mut total_green_ran = 0usize;
    for full_path in &head_full_paths {
        let args = ["test", "--locked", full_path.as_str(), "--", "--exact"];
        match run_cargo_cmd_full(cargo_bin, head_worktree_path, &args) {
            Ok((ok, stdout, stderr)) => {
                let combined = format!("{stdout}\n{stderr}");
                let (passed, failed) = parse_cargo_test_summary(&combined);
                if !ok || failed > 0 {
                    let snippet: String = combined
                        .trim()
                        .chars()
                        .rev()
                        .take(500)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect();
                    return GateCheckResult {
                        name: "red_green".to_string(),
                        passed: false,
                        detail: format!(
                            "test '{full_path}' failed on head commit (GREEN check): {snippet}"
                        ),
                    };
                }
                if passed + failed == 0 {
                    return GateCheckResult {
                        name: "red_green".to_string(),
                        passed: false,
                        detail: format!(
                            "test '{full_path}' ran 0 tests on head commit (GREEN requires passed + failed >= 1)"
                        ),
                    };
                }
                total_green_ran = total_green_ran.saturating_add(passed);
            }
            Err(err) => {
                return GateCheckResult {
                    name: "red_green".to_string(),
                    passed: false,
                    detail: format!("failed executing cargo test on head worktree: {err}"),
                };
            }
        }
    }

    if total_green_ran == 0 {
        return GateCheckResult {
            name: "red_green".to_string(),
            passed: false,
            detail: "GREEN check ran 0 tests across all added test names".to_string(),
        };
    }

    GateCheckResult {
        name: "red_green".to_string(),
        passed: true,
        detail: format!(
            "verified RED on base {} and GREEN on head ({} test run(s)): {}",
            &base_sha[..base_sha.len().min(8)],
            total_green_ran,
            head_full_paths.join(", ")
        ),
    }
}

/// Returns `true` when every changed file in a diff is a Markdown (`.md`) documentation file,
/// allowing daemon verification gates to skip `#[test]` compilation requirements while still
/// enforcing size/safety caps and the zero-PII gate.
pub fn is_doc_only_markdown_diff(changed_files: &[String]) -> bool {
    !changed_files.is_empty()
        && changed_files
            .iter()
            .all(|f| f.to_ascii_lowercase().ends_with(".md"))
}

/// Run all daemon-side deterministic verification gates on `base_sha..head_sha`.
pub fn run_daemon_verification_gates(
    repo_path: &Path,
    worktree_path: &Path,
    base_sha: &str,
    head_sha: &str,
    opts: &DaemonGateOptions,
) -> Result<GateReport> {
    let range = format!("{base_sha}..{head_sha}");
    let diff_text =
        run_git_sync_in_worktree(repo_path, worktree_path, &["diff", "--unified=3", &range])?;
    let changed_files_raw =
        run_git_sync_in_worktree(repo_path, worktree_path, &["diff", "--name-only", &range])?;
    let changed_files: Vec<String> = changed_files_raw
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(risk::normalize_repo_path)
        .collect();

    let is_doc_only = is_doc_only_markdown_diff(&changed_files);
    let risk_assessment = risk::classify_paths_and_diff_with_limit(
        &changed_files,
        &diff_text,
        opts.auto_merge_max_diff_lines,
    );
    let added_tests = extract_added_test_names(&diff_text);
    let deleted_tests = detect_deleted_tests(&diff_text);
    let new_deps = detect_new_cargo_dependencies(&diff_text);
    let pii_findings = scan_text_for_pii(&diff_text, "self_heal_diff", &opts.os_usernames);

    let mut checks = Vec::new();

    // Gate (a): at least one added #[test] or tests/* test case (skipped for doc-only .md diffs)
    let has_new_test = !added_tests.is_empty();
    checks.push(GateCheckResult {
        name: "added_tests".to_string(),
        passed: has_new_test || is_doc_only,
        detail: if is_doc_only {
            "doc-only .md diff — #[test] requirement skipped".to_string()
        } else if has_new_test {
            format!("added {} test(s): {}", added_tests.len(), added_tests.join(", "))
        } else {
            "diff must add at least one #[test] or tests/* test case".to_string()
        },
    });

    // Gate (e): size & safety caps (configurable diff lines/files, 0 deleted tests, 0 new Cargo deps)
    let mut cap_errors = Vec::new();
    if risk_assessment.total_changed_lines > opts.max_diff_lines {
        cap_errors.push(format!(
            "changed lines {} > max {}",
            risk_assessment.total_changed_lines, opts.max_diff_lines
        ));
    }
    if changed_files.len() > opts.max_diff_files {
        cap_errors.push(format!(
            "changed files {} > max {}",
            changed_files.len(),
            opts.max_diff_files
        ));
    }
    if !deleted_tests.is_empty() {
        cap_errors.push(format!("deleted test(s): {}", deleted_tests.join(", ")));
    }
    if !new_deps.is_empty() {
        cap_errors.push(format!(
            "new Cargo.toml dependencies: {}",
            new_deps.join(", ")
        ));
    }
    checks.push(GateCheckResult {
        name: "size_and_safety_caps".to_string(),
        passed: cap_errors.is_empty(),
        detail: if cap_errors.is_empty() {
            format!(
                "{} lines across {} file(s), 0 deleted tests, 0 new deps",
                risk_assessment.total_changed_lines,
                changed_files.len()
            )
        } else {
            cap_errors.join("; ")
        },
    });

    // Gate (d): zero-PII/secret gate via report.rs
    checks.push(GateCheckResult {
        name: "zero_pii_gate".to_string(),
        passed: pii_findings.is_empty(),
        detail: if pii_findings.is_empty() {
            "0 PII/secret findings".to_string()
        } else {
            format!(
                "{} PII/secret finding(s): {}",
                pii_findings.len(),
                pii_findings
                    .iter()
                    .take(3)
                    .map(|f| format!("{}@L{}", f.category, f.line))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        },
    });

    // Gate (b): Red/green verification (only run if fast static checks passed; skipped on doc-only .md diffs)
    let static_ok = checks.iter().all(|c| c.passed);
    if opts.run_red_green && static_ok {
        if is_doc_only {
            checks.push(GateCheckResult {
                name: "red_green".to_string(),
                passed: true,
                detail: "doc-only .md diff — red/green #[test] compilation skipped".to_string(),
            });
        } else {
            checks.push(verify_red_green(
                repo_path,
                worktree_path,
                base_sha,
                &diff_text,
                &added_tests,
                &opts.cargo_bin,
            ));
        }
    }

    // Gate (c): Clippy + full test suite (incl. backend_parity; skipped for doc-only .md diffs)
    if opts.run_clippy && checks.iter().all(|c| c.passed) {
        if is_doc_only {
            checks.push(GateCheckResult {
                name: "cargo_clippy".to_string(),
                passed: true,
                detail: "doc-only .md diff — cargo clippy skipped".to_string(),
            });
        } else {
            let (ok, snippet) = run_cargo_cmd(
                &opts.cargo_bin,
                worktree_path,
                &["clippy", "--all-targets", "--locked", "--", "-D", "warnings"],
            )?;
            checks.push(GateCheckResult {
                name: "cargo_clippy".to_string(),
                passed: ok,
                detail: if ok {
                    "cargo clippy --all-targets --locked -- -D warnings passed".to_string()
                } else {
                    format!("clippy failed: {snippet}")
                },
            });
        }
    }

    if opts.run_full_tests && checks.iter().all(|c| c.passed) {
        if is_doc_only {
            checks.push(GateCheckResult {
                name: "cargo_test".to_string(),
                passed: true,
                detail: "doc-only .md diff — cargo test skipped".to_string(),
            });
        } else {
            let (ok, snippet) =
                run_cargo_cmd(&opts.cargo_bin, worktree_path, &["test", "--locked"])?;
            checks.push(GateCheckResult {
                name: "cargo_test".to_string(),
                passed: ok,
                detail: if ok {
                    "cargo test --locked (all suites incl. backend_parity) passed".to_string()
                } else {
                    format!("cargo test failed: {snippet}")
                },
            });
        }
    }

    let passed = checks.iter().all(|c| c.passed);
    Ok(GateReport {
        passed,
        base_sha: base_sha.to_string(),
        head_sha: head_sha.to_string(),
        added_tests,
        changed_files,
        added_lines: risk_assessment.added_lines,
        removed_lines: risk_assessment.removed_lines,
        risk: risk_assessment,
        checks,
    })
}

// ============================================================================
// 5. Fresh Cross-Model Review, Base-Commit Criteria, & Convergence Mode
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReviewVerdict {
    Approve,
    RequestChanges,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewVerdictPayload {
    pub verdict: ReviewVerdict,
    pub head_sha: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub blockers: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvergenceAction {
    Replan,
    NeedsOwner,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvergenceDecision {
    pub action: ConvergenceAction,
    #[serde(default)]
    pub root_cause: String,
    #[serde(default)]
    pub summary_lines: Vec<String>,
    #[serde(default)]
    pub plan: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NextReviewStep {
    RetryFix { attempt: u32 },
    EnterConvergence,
    EscalateNeedsOwner { reason: String },
}

/// Deterministic convergence state machine:
/// - After rejection #1: retry fix (attempt 2, with re-review).
/// - After 2 rejections on DISTINCT commits (`distinct_rejected_shas >= 2`) and not yet converged:
///   enter convergence mode (only if `attempts < max_attempts_per_bug`).
/// - Hard stop at `max_attempts_per_bug` -> `EscalateNeedsOwner`.
pub fn decide_after_rejection(
    state: &CardHealState,
    max_attempts_per_bug: u32,
) -> NextReviewStep {
    if state.attempts >= max_attempts_per_bug {
        return NextReviewStep::EscalateNeedsOwner {
            reason: format!(
                "reached hard cap of {max_attempts_per_bug} fix attempts without approval"
            ),
        };
    }
    let distinct_rejected: HashSet<&str> = state.rejected_shas.iter().map(String::as_str).collect();
    if distinct_rejected.len() >= 2 && !state.convergence_used {
        return NextReviewStep::EnterConvergence;
    }
    if state.convergence_used {
        return NextReviewStep::EscalateNeedsOwner {
            reason: "post-convergence re-planned attempt was rejected".to_string(),
        };
    }
    NextReviewStep::RetryFix {
        attempt: state.attempts + 1,
    }
}

/// Read review criteria from the BASE commit via `git show <base_sha>:...` so a candidate branch
/// can NEVER weaken its own review criteria.
pub fn load_base_review_criteria(repo_path: &Path, base_sha: &str) -> String {
    let mut criteria = String::from(
        "Base Review Criteria (read from base commit — immutable by candidate branch):\n\
         1. Fix addresses the root cause of the bug signal cleanly without regressions.\n\
         2. Regression test reproduces the bug on base and genuinely exercises the fixed behavior.\n\
         3. No weakened permissions, removed denies, broadened allows, or secret/PII exposure.\n\
         4. Minimal, idiomatic Rust diff within size/safety caps.\n",
    );
    // If SECURITY.md exists at base_sha, include a concise excerpt from base_sha (never working tree!).
    let spec = format!("{base_sha}:SECURITY.md");
    if let Ok(sec) = run_git_sync(repo_path, &["show", &spec]) {
        if !sec.is_empty() {
            let excerpt: String = sec.chars().take(1200).collect();
            criteria.push_str("\nSECURITY.md (at base commit):\n");
            criteria.push_str(&excerpt);
            criteria.push('\n');
        }
    }
    criteria
}

/// Select a fresh cross-model reviewer backend (distinct from fixer when possible, never in
/// `affected_backends` or `cooldown_backends`).
pub fn select_reviewer_backend(
    cfg: &ResolvedConfig,
    fixer_backend: &str,
    affected_backends: &HashSet<String>,
    cooldown_backends: &HashSet<String>,
    convergence_mode: bool,
) -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if convergence_mode {
        if let Some(ref b) = cfg.raw.self_heal.convergence_reviewer_backend {
            candidates.push(b.clone());
        }
    }
    if let Some(ref b) = cfg.raw.self_heal.reviewer_backend {
        candidates.push(b.clone());
    }
    for id in cfg.raw.backends.keys() {
        if !candidates.contains(id) {
            candidates.push(id.clone());
        }
    }

    // First pass: prefer a backend distinct from fixer_backend, not affected, not in cooldown.
    for cand in &candidates {
        if cand != fixer_backend
            && !affected_backends.contains(cand)
            && !cooldown_backends.contains(cand)
        {
            return Some(cand.clone());
        }
    }
    // Second pass: allow any non-affected, non-cooldown backend if only one exists.
    candidates
        .into_iter()
        .find(|cand| !affected_backends.contains(cand) && !cooldown_backends.contains(cand))
}

pub fn build_reviewer_prompt(
    card: &BoardCard,
    head_sha: &str,
    diff_text: &str,
    gate_report: &GateReport,
    base_criteria: &str,
    attempt: u32,
    prior_blockers: &[String],
) -> Result<String> {
    let diff_excerpt: String = diff_text.chars().take(12_000).collect();
    let mut parts = vec![
        format!(
            "Fresh Cross-Model Self-Heal Review (attempt {attempt}) for card `{}`: {}",
            card.id, card.title
        ),
        format!("Target Head SHA (MUST match verbatim in your JSON verdict): `{head_sha}`"),
        format!(
            "Daemon Gate Summary: {} | Risk: {} ({})",
            gate_report.diff_stats_summary(),
            gate_report.risk.tier,
            if gate_report.risk.reasons.is_empty() {
                "low-risk".to_string()
            } else {
                gate_report.risk.reasons.join("; ")
            }
        ),
        String::new(),
        base_criteria.to_string(),
    ];

    if !prior_blockers.is_empty() {
        parts.push("Prior Blockers From Attempt 1 (verify each is fully resolved):".to_string());
        for (i, b) in prior_blockers.iter().enumerate() {
            parts.push(format!("{}. {b}", i + 1));
        }
        parts.push(String::new());
    }

    parts.push("Unified Diff:".to_string());
    parts.push(format!("```diff\n{diff_excerpt}\n```"));
    parts.push(String::new());
    parts.push(format!(
        "Return ONLY a JSON object with exact schema:\n\
         {{\"verdict\": \"APPROVE\" | \"REQUEST_CHANGES\", \"head_sha\": \"{head_sha}\", \"summary\": \"...\", \"blockers\": [\"...\"]}}\n\
         Rules: if verdict is APPROVE, blockers MUST be []. Do NOT edit any files."
    ));

    let prompt = parts.join("\n");
    lint_prompt_is_compliant(&prompt)?;
    Ok(prompt)
}

pub fn build_convergence_prompt(
    card: &BoardCard,
    rejected_shas: &[String],
    all_blockers: &[String],
    base_criteria: &str,
) -> Result<String> {
    let prompt = format!(
        "Self-Heal Convergence Mode for card `{}`: {}\n\
         Two fix attempts on distinct commits ({}) were rejected.\n\
         Find the common root cause; is the approach fundamentally wrong?\n\n\
         {base_criteria}\n\
         Accumulated reviewer blockers:\n{}\n\n\
         Return ONLY a JSON object with exact schema:\n\
         {{\"action\": \"replan\" | \"needs_owner\", \"root_cause\": \"...\", \"summary_lines\": [\"line1\", \"line2\", \"line3\"], \"plan\": \"optional concrete plan when action=replan\"}}\n\
         Do NOT edit any files.",
        card.id,
        card.title,
        rejected_shas.join(", "),
        all_blockers
            .iter()
            .enumerate()
            .map(|(i, b)| format!("{}. {b}", i + 1))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    lint_prompt_is_compliant(&prompt)?;
    Ok(prompt)
}

fn extract_json_object(raw: &str) -> Option<&str> {
    // Prefer fenced ```json ... ``` block if present.
    if let Some(start) = raw.find("```json") {
        let after = &raw[start + "```json".len()..];
        if let Some(end) = after.find("```") {
            return Some(after[..end].trim());
        }
    }
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end > start {
        Some(raw[start..=end].trim())
    } else {
        None
    }
}

/// Strictly parse reviewer JSON output and bind it to `expected_head_sha`.
pub fn parse_review_verdict(raw_output: &str, expected_head_sha: &str) -> Result<ReviewVerdictPayload> {
    let json_slice = extract_json_object(raw_output)
        .ok_or_else(|| anyhow!("reviewer output did not contain a JSON verdict object"))?;
    let payload: ReviewVerdictPayload = serde_json::from_str(json_slice)
        .context("failed parsing reviewer verdict JSON")?;

    if payload.head_sha.trim() != expected_head_sha.trim() {
        bail!(
            "reviewer verdict head_sha '{}' does not match expected head_sha '{}'",
            payload.head_sha,
            expected_head_sha
        );
    }
    if payload.verdict == ReviewVerdict::Approve && !payload.blockers.is_empty() {
        bail!("invalid reviewer verdict: APPROVE cannot include non-empty blockers");
    }
    if payload.verdict == ReviewVerdict::RequestChanges && payload.blockers.is_empty() {
        bail!("invalid reviewer verdict: REQUEST_CHANGES must specify at least one blocker");
    }
    Ok(payload)
}

pub fn parse_convergence_decision(raw_output: &str) -> Result<ConvergenceDecision> {
    let json_slice = extract_json_object(raw_output)
        .ok_or_else(|| anyhow!("convergence reviewer output did not contain JSON"))?;
    let decision: ConvergenceDecision = serde_json::from_str(json_slice)
        .context("failed parsing convergence decision JSON")?;
    if decision.action == ConvergenceAction::Replan
        && decision
            .plan
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        bail!("convergence action=replan must include a non-empty plan");
    }
    Ok(decision)
}

/// Record verification proofs via `board.add_proof` and transition the card to `review`.
pub fn record_review_proofs_and_move_to_review(
    board: &BoardStore,
    card_id: &str,
    branch_name: &str,
    gate_report: &GateReport,
    reviewer_backend: &str,
    verdict: &ReviewVerdictPayload,
) -> Result<()> {
    let proof_payload = serde_json::json!({
        "branch": branch_name,
        "head_sha": gate_report.head_sha,
        "base_sha": gate_report.base_sha,
        "tests": gate_report.added_tests,
        "reviewer_backend": reviewer_backend,
        "reviewer_verdict": verdict.verdict,
        "reviewer_summary": verdict.summary,
        "risk_decision": gate_report.risk.decision,
        "risk_tier": gate_report.risk.tier,
        "risk_reasons": gate_report.risk.reasons,
        "diff_stats": gate_report.diff_stats_summary(),
        "gate_log": gate_report.concise_log(),
    });
    board.add_proof(
        card_id,
        "self_heal_gate",
        &proof_payload.to_string(),
        "self-heal",
    )?;
    let _ = board.add_label(card_id, "self-heal-ready");
    if gate_report.risk.decision == risk::RiskDecision::NeedsOwnerApproval {
        let _ = board.add_label(card_id, "needs-owner-approval");
    }
    let reason = format!(
        "self-heal verified branch `{branch_name}` @ `{}` ({}) — reviewer `{reviewer_backend}`: APPROVE",
        &gate_report.head_sha[..gate_report.head_sha.len().min(12)],
        gate_report.diff_stats_summary(),
    );
    board.set_status(card_id, "review", "self-heal", Some(&reason))?;
    Ok(())
}

// ============================================================================
// 6. Owner-Only SHA-Bound Telegram Approval Card, Squash Merge, & Revert
// ============================================================================

pub fn new_heal_approval_token() -> String {
    Uuid::new_v4().simple().to_string()[..12].to_string()
}

pub fn sha_callback_prefix(head_sha: &str) -> String {
    head_sha
        .trim()
        .chars()
        .take(CALLBACK_SHA_PREFIX_LEN)
        .collect()
}

/// Build Telegram inline buttons bound to both approval token and exact head SHA prefix.
pub fn heal_approval_buttons(token: &str, head_sha: &str) -> Vec<InlineButton> {
    let sha12 = sha_callback_prefix(head_sha);
    vec![
        InlineButton {
            text: "✅ Approve & Merge".to_string(),
            callback_data: format!("heal:{token}:{sha12}:merge"),
        },
        InlineButton {
            text: "🚫 Reject".to_string(),
            callback_data: format!("heal:{token}:{sha12}:reject"),
        },
    ]
}

/// Decode `heal:<token>:<sha_prefix>:<merge|reject>` callback payload.
pub fn decode_heal_callback_data(data: &str) -> Option<(&str, &str, &str)> {
    let mut parts = data.split(':');
    if parts.next()? != "heal" {
        return None;
    }
    let token = parts.next()?;
    let sha_prefix = parts.next()?;
    let action = parts.next()?;
    if parts.next().is_some()
        || token.is_empty()
        || sha_prefix.len() < 8
        || !sha_prefix.chars().all(|c| c.is_ascii_hexdigit())
        || !matches!(action, "merge" | "reject")
    {
        return None;
    }
    Some((token, sha_prefix, action))
}

pub fn format_heal_approval_card_html(row: &SelfHealApprovalRow) -> String {
    let risk_reasons: Vec<String> =
        serde_json::from_str(&row.risk_reasons_json).unwrap_or_default();
    let test_names: Vec<String> = serde_json::from_str(&row.test_names_json).unwrap_or_default();

    let reasons_html = if risk_reasons.is_empty() {
        "none (low-risk)".to_string()
    } else {
        risk_reasons
            .iter()
            .map(|r| format!("• {}", escape_html(r)))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let tests_html = if test_names.is_empty() {
        "none".to_string()
    } else {
        test_names
            .iter()
            .map(|t| format!("<code>{}</code>", escape_html(t)))
            .collect::<Vec<_>>()
            .join(", ")
    };

    format!(
        "🩺 <b>Self-Heal Fix Ready for Owner Approval</b>\n\
         <b>Card:</b> <code>{}</code>\n\
         <b>Branch:</b> <code>{}</code>\n\
         <b>Head SHA:</b> <code>{}</code>\n\
         <b>Diff:</b> {}\n\
         <b>Tests:</b> {}\n\
         <b>Reviewer:</b> {}\n\
         <b>Risk ({}):</b>\n{}\n\n\
         <i>Bound to exact SHA · expires in 7 days · merge never tags, updates, or restarts.</i>",
        escape_html(&row.card_id),
        escape_html(&row.branch_name),
        escape_html(&row.head_sha),
        escape_html(&row.diff_stats),
        tests_html,
        escape_html(&row.reviewer_verdict),
        escape_html(&row.risk_tier),
        reasons_html,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealCallbackOutcome {
    Merged {
        card_id: String,
        head_sha: String,
        merge_commit_sha: String,
    },
    Rejected {
        card_id: String,
        head_sha: String,
    },
    InvalidOrExpired(String),
}

/// Resolve an owner-only Telegram inline callback for a SHA-bound self-heal approval card.
/// - Verifies token, SHA prefix, full live git branch HEAD == recorded `head_sha`, 7-day TTL, and atomic CAS.
/// - On `merge`: squash-merges `head_sha` into `main` (NEVER tags, pushes, updates, or restarts).
#[allow(clippy::too_many_arguments)]
pub async fn resolve_and_execute_heal_callback(
    db: &Db,
    board: Option<&BoardStore>,
    repo_path: &Path,
    token: &str,
    sha_prefix: &str,
    action: &str,
    chat_id: i64,
    now_unix: i64,
) -> Result<HealCallbackOutcome> {
    let Some(existing) = db.get_self_heal_approval(token.to_string()).await? else {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "Approval card not found.".to_string(),
        ));
    };
    if existing.chat_id != chat_id {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "Approval card belongs to a different chat.".to_string(),
        ));
    }
    if existing.status != "pending" {
        return Ok(HealCallbackOutcome::InvalidOrExpired(format!(
            "Approval card already resolved ({}).",
            existing.status
        )));
    }
    if now_unix >= existing.expires_at {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "Approval card expired (7-day TTL exceeded).".to_string(),
        ));
    }
    if !existing.head_sha.starts_with(sha_prefix) {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "SHA mismatch: callback SHA does not match recorded head SHA.".to_string(),
        ));
    }

    if action == "reject" {
        let Some(won) = db
            .resolve_self_heal_approval_cas(
                token.to_string(),
                existing.head_sha.clone(),
                chat_id,
                "rejected".to_string(),
                now_unix,
            )
            .await?
        else {
            return Ok(HealCallbackOutcome::InvalidOrExpired(
                "Approval card already handled or expired.".to_string(),
            ));
        };
        if let Some(store) = board {
            let _ = store.comment(
                &won.card_id,
                "owner",
                &format!(
                    "Owner rejected self-heal branch `{}` @ `{}` via Telegram.",
                    won.branch_name,
                    &won.head_sha[..won.head_sha.len().min(12)]
                ),
            );
            let _ = store.add_label(&won.card_id, "needs-owner");
        }
        return Ok(HealCallbackOutcome::Rejected {
            card_id: won.card_id,
            head_sha: won.head_sha,
        });
    }

    if action != "merge" {
        return Ok(HealCallbackOutcome::InvalidOrExpired(format!(
            "Unsupported action '{action}'."
        )));
    }

    // L4: Enforce self-heal kill switch on Telegram merge callbacks (rejecting remains allowed).
    let kill_switch_kv = db.get_kv(SELF_HEAL_KILL_SWITCH_KEY.to_string()).await?;
    if resolve_effective_mode_from_kv(SelfHealMode::Fix, kill_switch_kv.as_deref())
        == SelfHealMode::Off
    {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "Self-heal kill switch is OFF; refusing merge. Clear with `tau heal on` first.".to_string(),
        ));
    }

    // Re-verify live git branch HEAD matches the exact approved `head_sha` (offloaded off async runtime).
    let repo_for_verify = repo_path.to_path_buf();
    let branch_for_verify = existing.branch_name.clone();
    let live_sha = tokio::task::spawn_blocking(move || {
        run_git_sync(
            &repo_for_verify,
            &["rev-parse", "--verify", &branch_for_verify],
        )
    })
    .await
    .context("git branch verification task panicked")?
    .with_context(|| {
        format!(
            "failed verifying branch '{}' in {}",
            existing.branch_name,
            repo_path.display()
        )
    })?;
    if live_sha != existing.head_sha {
        return Ok(HealCallbackOutcome::InvalidOrExpired(format!(
            "Refusing merge: branch '{}' moved from {} to {} after review.",
            existing.branch_name,
            &existing.head_sha[..existing.head_sha.len().min(12)],
            &live_sha[..live_sha.len().min(12)]
        )));
    }

    // M4: Atomically transition `pending -> merging` BEFORE running git merge; only mark
    // `approved` after the isolated worktree merge succeeds, or `merge_failed` on error!
    let Some(won) = db
        .resolve_self_heal_approval_cas(
            token.to_string(),
            existing.head_sha.clone(),
            chat_id,
            "merging".to_string(),
            now_unix,
        )
        .await?
    else {
        return Ok(HealCallbackOutcome::InvalidOrExpired(
            "Approval card already handled, expired, or SHA-mismatched.".to_string(),
        ));
    };

    let repo_for_merge = repo_path.to_path_buf();
    let card_id_for_merge = won.card_id.clone();
    let branch_for_merge = won.branch_name.clone();
    let wt_for_merge = PathBuf::from(&won.worktree_path);
    let head_for_merge = won.head_sha.clone();

    let merge_res = tokio::task::spawn_blocking(move || {
        squash_merge_approved_head(
            &repo_for_merge,
            &card_id_for_merge,
            &branch_for_merge,
            &wt_for_merge,
            &head_for_merge,
        )
    })
    .await
    .context("self-heal squash merge task panicked")?;

    let merge_commit_sha = match merge_res {
        Ok(sha) => sha,
        Err(err) => {
            let _ = db
                .mark_self_heal_approval_merge_failed(won.token.clone(), now_unix)
                .await;
            if let Ok(Some(mut st)) = load_card_heal_state(db, &won.card_id).await {
                st.status = "merge_failed".to_string();
                st.updated_at = now_unix;
                let _ = save_card_heal_state(db, &st).await;
            }
            if let Some(store) = board {
                let _ = store.comment(
                    &won.card_id,
                    "self-heal",
                    &format!("Squash-merge failed for branch `{}`: {err}", won.branch_name),
                );
            }
            return Err(err);
        }
    };

    db.mark_self_heal_approval_merged(won.token.clone(), merge_commit_sha.clone(), now_unix)
        .await?;

    if let Ok(Some(mut st)) = load_card_heal_state(db, &won.card_id).await {
        st.merged_commit_sha = Some(merge_commit_sha.clone());
        st.status = "merged".to_string();
        st.updated_at = now_unix;
        let _ = save_card_heal_state(db, &st).await;
    }

    if let Some(store) = board {
        let proof = format!(
            "merged_commit={} branch={} head_sha={}",
            merge_commit_sha, won.branch_name, won.head_sha
        );
        let summary = format!(
            "Owner approved and squash-merged self-heal fix to main ({merge_commit_sha})."
        );
        let _ = store.complete(&won.card_id, Some(&proof), Some(&summary), "owner");
    }

    Ok(HealCallbackOutcome::Merged {
        card_id: won.card_id,
        head_sha: won.head_sha,
        merge_commit_sha,
    })
}

/// Squash-merge an approved `head_sha` into `main` inside an isolated ephemeral worktree.
/// NEVER runs `git checkout main` in `repo_path`, aborts cleanly on conflict, and never tags,
/// pushes, runs `tau update`, or restarts any service.
pub fn squash_merge_approved_head(
    repo_path: &Path,
    card_id: &str,
    branch_name: &str,
    worktree_path: &Path,
    expected_head_sha: &str,
) -> Result<String> {
    let current_branch = run_git_sync(repo_path, &["rev-parse", "--abbrev-ref", "HEAD"])?;
    let dirty = run_git_sync(repo_path, &["status", "--porcelain"])?;
    if current_branch == "main" && !dirty.is_empty() {
        bail!(
            "refusing to squash-merge while checked-out 'main' worktree at {} has uncommitted changes",
            repo_path.display()
        );
    }

    let live_sha = run_git_sync(repo_path, &["rev-parse", "--verify", branch_name])?;
    if live_sha != expected_head_sha {
        bail!(
            "branch '{branch_name}' HEAD ({live_sha}) does not match approved SHA ({expected_head_sha})"
        );
    }

    let main_sha = run_git_sync(repo_path, &["rev-parse", "--verify", "refs/heads/main"])?;
    let subject = run_git_sync(repo_path, &["log", "-1", "--pretty=%s", expected_head_sha])
        .unwrap_or_else(|_| format!("fix(self-heal): {card_id}"));

    // Perform the squash merge inside a dedicated ephemeral detached worktree so the owner's
    // working checkout is NEVER switched or left mid-merge on conflict.
    let tmp_merge_wt = std::env::temp_dir().join(format!(
        "tau-heal-merge-{}",
        &Uuid::new_v4().simple().to_string()[..12]
    ));
    let tmp_str = tmp_merge_wt.to_string_lossy().to_string();
    run_git_sync(
        repo_path,
        &["worktree", "add", "--detach", &tmp_str, &main_sha],
    )?;
    let merge_guard = EphemeralWorktreeGuard {
        repo_path: repo_path.to_path_buf(),
        worktree_path: tmp_merge_wt.clone(),
    };

    if let Err(err) = run_git_sync_in_worktree(
        repo_path,
        &tmp_merge_wt,
        &["merge", "--squash", expected_head_sha],
    ) {
        let _ = run_git_sync_in_worktree(repo_path, &tmp_merge_wt, &["merge", "--abort"]);
        let _ = run_git_sync_in_worktree(repo_path, &tmp_merge_wt, &["reset", "--hard", &main_sha]);
        drop(merge_guard);
        bail!("squash merge conflicted or failed cleanly (aborted in isolated worktree): {err}");
    }

    let commit_msg = format!(
        "{subject}\n\nSelf-Heal: {card_id}\nSelf-Heal-Approved-Head: {expected_head_sha}"
    );
    if let Err(err) = run_git_sync_in_worktree(
        repo_path,
        &tmp_merge_wt,
        &["commit", "--no-verify", "-m", &commit_msg],
    ) {
        let _ = run_git_sync_in_worktree(repo_path, &tmp_merge_wt, &["reset", "--hard", &main_sha]);
        drop(merge_guard);
        bail!("failed committing squash merge in isolated worktree: {err}");
    }

    let merge_sha = run_git_sync_in_worktree(repo_path, &tmp_merge_wt, &["rev-parse", "HEAD"])?;
    drop(merge_guard);

    // Compare-and-swap update `refs/heads/main` from `main_sha` to `merge_sha`.
    run_git_sync(
        repo_path,
        &["update-ref", "refs/heads/main", &merge_sha, &main_sha],
    )?;

    // Only if `repo_path` was already cleanly checked out on `main`, fast-forward its working tree
    // to match the newly advanced `refs/heads/main` (never runs `git checkout main`).
    if current_branch == "main" {
        run_git_sync(repo_path, &["reset", "--hard", &merge_sha])?;
    }

    // Best-effort cleanup of the merged worktree and local branch.
    if worktree_path.exists() {
        let wt_str = worktree_path.to_string_lossy().to_string();
        let _ = run_git_sync(repo_path, &["worktree", "remove", "--force", &wt_str]);
        let _ = run_git_sync(repo_path, &["worktree", "prune"]);
    }
    let _ = run_git_sync(repo_path, &["branch", "-D", branch_name]);

    Ok(merge_sha)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevertOutcome {
    pub card_id: String,
    pub reverted_commit_sha: String,
    pub revert_commit_sha: String,
}

/// Find the exact squash/merge commit for `card_id` by matching the exact line trailer
/// `Self-Heal: <card_id>` while skipping any `Revert "..."` commits.
pub fn find_exact_self_heal_commit_in_history(
    repo_path: &Path,
    card_id: &str,
) -> Result<Option<String>> {
    let expected_trailer = format!("Self-Heal: {card_id}");
    let grep_arg = format!("--grep={expected_trailer}");
    let Ok(raw) = run_git_sync(
        repo_path,
        &["log", "-n", "50", "--fixed-strings", "--format=%H", &grep_arg],
    ) else {
        return Ok(None);
    };
    for sha in raw.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let subject = run_git_sync(repo_path, &["log", "-1", "--pretty=%s", sha])
            .unwrap_or_default();
        if subject.trim_start().starts_with("Revert \"")
            || subject.trim_start().starts_with("Revert '")
        {
            continue;
        }
        let body = run_git_sync(repo_path, &["log", "-1", "--pretty=%B", sha])
            .unwrap_or_default();
        if body.lines().any(|line| line.trim() == expected_trailer) {
            return Ok(Some(sha.to_string()));
        }
    }
    Ok(None)
}

/// Check if `commit_sha` already has a `This reverts commit <commit_sha>` commit in history.
fn is_commit_already_reverted_in_history(repo_path: &Path, commit_sha: &str) -> bool {
    let needle = format!("This reverts commit {commit_sha}");
    let grep_arg = format!("--grep={needle}");
    let Ok(raw) = run_git_sync(
        repo_path,
        &["log", "-n", "20", "--fixed-strings", "--format=%H", &grep_arg],
    ) else {
        return false;
    };
    !raw.trim().is_empty()
}

/// Run `git revert --no-edit <commit>` on the recorded squash/merge commit for `card_id`.
pub async fn revert_self_heal_card(
    db: &Db,
    board: Option<&BoardStore>,
    repo_path: &Path,
    card_id: &str,
) -> Result<RevertOutcome> {
    let mut target_sha: Option<String> = None;

    if let Some(row) = db
        .get_latest_self_heal_approval_for_card(card_id.to_string())
        .await?
    {
        if row.status == "reverted" {
            bail!("card '{card_id}' was already reverted");
        }
        target_sha = row.merge_commit_sha;
    }
    if let Some(st) = load_card_heal_state(db, card_id).await? {
        if st.reverted || st.status == "reverted" {
            bail!("card '{card_id}' was already reverted");
        }
        if target_sha.is_none() {
            target_sha = st.merged_commit_sha.or(st.squash_commit_sha);
        }
    }
    if let Some(store) = board {
        if let Ok(card) = store.show(card_id) {
            if card
                .labels
                .iter()
                .any(|l| l.eq_ignore_ascii_case("heal-reverted"))
            {
                bail!("card '{card_id}' is already marked 'heal-reverted'");
            }
        }
    }

    // L2 Fallback: search git log with `--fixed-strings` and exact trailer verification,
    // skipping `Revert "..."` commits.
    if target_sha.is_none() {
        target_sha = find_exact_self_heal_commit_in_history(repo_path, card_id)?;
    }

    let commit_sha = target_sha.ok_or_else(|| {
        anyhow!("no recorded self-heal squash/merge commit found for card '{card_id}'")
    })?;

    if is_commit_already_reverted_in_history(repo_path, &commit_sha) {
        bail!("commit '{commit_sha}' for card '{card_id}' was already reverted in git history");
    }

    let dirty = run_git_sync(repo_path, &["status", "--porcelain"])?;
    if !dirty.is_empty() {
        bail!(
            "refusing `tau heal revert` in dirty repo {}",
            repo_path.display()
        );
    }

    run_git_sync(repo_path, &["revert", "--no-edit", &commit_sha])?;
    let revert_commit_sha = run_git_sync(repo_path, &["rev-parse", "HEAD"])?;

    let _ = db
        .mark_self_heal_approval_reverted(card_id.to_string())
        .await;
    if let Ok(Some(mut st)) = load_card_heal_state(db, card_id).await {
        st.reverted = true;
        st.status = "reverted".to_string();
        st.updated_at = unix_now();
        let _ = save_card_heal_state(db, &st).await;
    }

    // Track revert timestamp in hub_kv for Phase 3 automatic trip accounting.
    let now = unix_now();
    let mut timestamps: Vec<i64> = db
        .get_kv(SELF_HEAL_REVERTED_TIMESTAMPS_KEY.to_string())
        .await?
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    timestamps.push(now);
    timestamps.retain(|ts| now.saturating_sub(*ts) <= 30 * 86_400);
    let _ = db
        .set_kv(
            SELF_HEAL_REVERTED_TIMESTAMPS_KEY.to_string(),
            serde_json::to_string(&timestamps)?,
        )
        .await;

    if let Some(store) = board {
        let _ = store.add_label(card_id, "heal-reverted");
        let _ = store.comment(
            card_id,
            "owner",
            &format!(
                "Reverted self-heal commit `{}` via `tau heal revert` (revert commit `{}`).",
                &commit_sha[..commit_sha.len().min(12)],
                &revert_commit_sha[..revert_commit_sha.len().min(12)]
            ),
        );
    }

    Ok(RevertOutcome {
        card_id: card_id.to_string(),
        reverted_commit_sha: commit_sha,
        revert_commit_sha,
    })
}

// ============================================================================
// 7. Daemon Background Loop (`SelfHealDispatcher`)
// ============================================================================

pub fn resolve_self_heal_repo_path(cfg: &ResolvedConfig) -> PathBuf {
    if let Some(ref raw) = cfg.raw.self_heal.repo_path {
        if let Ok(p) = expand_tilde_str(raw) {
            return p;
        }
    }
    expand_tilde_str("~/dev/tau").unwrap_or_else(|_| PathBuf::from("tau"))
}

pub fn resolve_self_heal_worktree_root(cfg: &ResolvedConfig) -> PathBuf {
    if let Some(ref raw) = cfg.raw.self_heal.worktree_root {
        if let Ok(p) = expand_tilde_str(raw) {
            return p;
        }
    }
    expand_tilde_str("~/dev/tau-heal").unwrap_or_else(|_| PathBuf::from("tau-heal"))
}

/// Resolve the target profile name for self-heal operations (`[self_heal].profile`, or first
/// enabled profile with a default Telegram chat ID, or first enabled profile alphabetically).
pub fn resolve_self_heal_target_profile(cfg: &ResolvedConfig) -> Option<String> {
    if let Some(pref) = cfg
        .raw
        .self_heal
        .profile
        .as_ref()
        .filter(|p| cfg.raw.profiles.contains_key(*p))
    {
        return Some(pref.clone());
    }
    let mut names: Vec<&String> = cfg
        .raw
        .profiles
        .iter()
        .filter(|(_, p)| p.enabled)
        .map(|(k, _)| k)
        .collect();
    names.sort();
    for name in &names {
        if cfg
            .raw
            .profiles
            .get(*name)
            .and_then(|p| p.telegram.as_ref())
            .and_then(|t| t.default_chat_id)
            .is_some()
        {
            return Some((*name).clone());
        }
    }
    names.first().map(|s| (*s).clone())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealRunOutcome {
    pub status: String,
    pub card_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fixer_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

pub struct SelfHealDispatcher {
    cfg: Arc<ResolvedConfig>,
    db: Db,
    runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
    job_manager: Arc<JobManager>,
}

impl SelfHealDispatcher {
    pub fn new(
        cfg: Arc<ResolvedConfig>,
        db: Db,
        runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
        job_manager: Arc<JobManager>,
    ) -> Self {
        Self {
            cfg,
            db,
            runners,
            job_manager,
        }
    }

    fn resolve_target_profile_and_chat(&self) -> Option<(String, Arc<ProfileRunner>, i64)> {
        if let Some(ref pref) = self.cfg.raw.self_heal.profile {
            if let Some(runner) = self.runners.get(pref) {
                let chat_id = runner
                    .profile_cfg
                    .telegram
                    .as_ref()
                    .and_then(|t| t.default_chat_id)
                    .unwrap_or(0);
                return Some((pref.clone(), Arc::clone(runner), chat_id));
            }
        }
        // Prefer first runner with a configured default Telegram chat_id.
        let mut names: Vec<&String> = self.runners.keys().collect();
        names.sort();
        for name in &names {
            if let Some(runner) = self.runners.get(*name) {
                if let Some(cid) = runner
                    .profile_cfg
                    .telegram
                    .as_ref()
                    .and_then(|t| t.default_chat_id)
                {
                    return Some(((*name).clone(), Arc::clone(runner), cid));
                }
            }
        }
        names.first().and_then(|name| {
            self.runners
                .get(*name)
                .map(|r| ((*name).clone(), Arc::clone(r), 0))
        })
    }

    fn candidate_fixer_backends(&self, runner: &ProfileRunner) -> Vec<String> {
        let mut list = Vec::new();
        if let Some(ref b) = self.cfg.raw.self_heal.fixer_backend {
            if !b.trim().is_empty() {
                list.push(b.trim().to_string());
            }
        }
        if let Some(ref b) = runner.profile_cfg.worker_backend {
            if !list.contains(b) {
                list.push(b.clone());
            }
        }
        if !list.contains(&runner.profile_cfg.primary_backend) {
            list.push(runner.profile_cfg.primary_backend.clone());
        }
        for fb in &runner.profile_cfg.fallback_backends {
            if !list.contains(fb) {
                list.push(fb.clone());
            }
        }
        for id in self.cfg.raw.backends.keys() {
            if !list.contains(id) {
                list.push(id.clone());
            }
        }
        list
    }

    /// Process active in-flight self-heal cards (post-fix daemon verification gates -> fresh
    /// cross-model review -> convergence mode -> proofs + Telegram SHA-bound approval card),
    /// then consume new Kanban board events after `hub_kv["self_heal:notifier_cursor"]`.
    pub async fn poll_once(&self) -> Result<Option<String>> {
        // M5: Periodically prune >30d bug_signals and resolved/expired self_heal_approvals.
        let now_prune = unix_now();
        let last_prune = self
            .db
            .get_kv(SELF_HEAL_LAST_PRUNE_KEY.to_string())
            .await
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        if now_prune.saturating_sub(last_prune) >= 86_400 {
            let cutoff = now_prune - SELF_HEAL_RETENTION_SECS;
            let _ = self.db.prune_old_bug_signals(cutoff).await;
            let _ = self.db.prune_old_self_heal_approvals(cutoff).await;
            let _ = self
                .db
                .set_kv(SELF_HEAL_LAST_PRUNE_KEY.to_string(), now_prune.to_string())
                .await;
        }

        let effective = effective_self_heal_mode(&self.cfg, &self.db).await?;
        if !effective.fix_enabled() {
            return Ok(None);
        }

        let Ok(board_db) = self.cfg.resolve_board_db_path() else {
            return Ok(None);
        };
        let Ok(board) = BoardStore::open(&board_db) else {
            return Ok(None);
        };

        // Flush any Telegram approval cards that were deferred during QuietHours.
        self.flush_deferred_approval_cards().await;

        // First advance any active in-flight cards whose fixer/reviewer/convergence job finished.
        self.advance_active_heal_states(&board).await?;

        let cursor: i64 = self
            .db
            .get_kv(SELF_HEAL_NOTIFIER_CURSOR_KEY.to_string())
            .await?
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);

        let events = board.list_events_after(cursor, 100)?;
        if events.is_empty() {
            return Ok(None);
        }

        let Some((profile_name, runner, chat_id)) = self.resolve_target_profile_and_chat() else {
            return Ok(None);
        };

        let now_utc = Utc::now();
        let now_unix = now_utc.timestamp();
        let hub_paused = self.db.is_paused().await.unwrap_or(false);
        let in_quiet_hours = quiet_hours_defer_until(
            &self.cfg.raw.hub.timezone,
            &self.cfg.raw.hub.quiet_hours_start,
            &self.cfg.raw.hub.quiet_hours_end,
            now_utc,
        )
        .is_some();

        let active_jobs = self.job_manager.active_jobs_info().await;
        let mut active_job_workspaces = Vec::new();
        for aj in &active_jobs {
            let ws = self
                .db
                .get_background_job(aj.job_id.clone())
                .await
                .ok()
                .flatten()
                .map(|r| PathBuf::from(r.workspace));
            active_job_workspaces.push((aj.job_id.clone(), ws));
        }
        let repo_path = resolve_self_heal_repo_path(&self.cfg);
        let worktree_root = resolve_self_heal_worktree_root(&self.cfg);
        let active_fix_jobs = active_jobs
            .iter()
            .filter(|j| j.prompt_preview.starts_with("Self-Heal Fix Task"))
            .count();

        let ymd = today_ymd_utc(now_utc);
        let daily_fix_jobs_today = get_daily_fix_count(&self.db, &ymd).await.unwrap_or(0);

        let cooldown_backends: HashSet<String> = self
            .db
            .list_active_cooldowns()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|(bid, _, _)| bid)
            .collect();

        let usage = collect_usage_report(&self.cfg, &self.db).await;
        let candidate_backends = self.candidate_fixer_backends(&runner);

        let mut seen_cards = HashSet::new();
        let mut dispatched_job_id = None;

        for ev in events {
            let next_cursor = ev.id;
            if seen_cards.insert(ev.task_id.clone()) {
                if let Ok(card) = board.show(&ev.task_id) {
                    let card_state = load_card_heal_state(&self.db, &card.id)
                        .await
                        .ok()
                        .flatten();
                    let fp = extract_card_fingerprint(&card);
                    let last_fp_ts = get_fingerprint_last_attempt(&self.db, &fp)
                        .await
                        .ok()
                        .flatten();

                    let decision = evaluate_dispatch_eligibility(&DispatchContext {
                        effective_mode: effective,
                        hub_paused,
                        in_quiet_hours,
                        active_jobs: &active_jobs,
                        active_job_workspaces: &active_job_workspaces,
                        repo_path: &repo_path,
                        worktree_root: &worktree_root,
                        active_fix_jobs,
                        max_concurrent_fix_jobs: self.cfg.raw.self_heal.max_concurrent_fix_jobs,
                        daily_fix_jobs_today,
                        max_fix_jobs_per_day: self.cfg.raw.self_heal.max_fix_jobs_per_day,
                        per_fingerprint_cooldown_hours: self
                            .cfg
                            .raw
                            .self_heal
                            .per_fingerprint_cooldown_hours,
                        max_attempts_per_bug: self.cfg.raw.self_heal.max_attempts_per_bug,
                        quota_floor_pct: self.cfg.raw.self_heal.quota_floor_pct,
                        quota_buckets: &usage.buckets,
                        candidate_backends: &candidate_backends,
                        cooldown_backends: &cooldown_backends,
                        card: &card,
                        card_state: card_state.as_ref(),
                        last_fingerprint_attempt_unix: last_fp_ts,
                        now_unix,
                        accept_agent_bug_cards: self.cfg.raw.self_heal.accept_agent_bug_cards,
                    });

                    match decision {
                        DispatchDecision::Dispatch {
                            fixer_backend,
                            fingerprint,
                            ..
                        } => {
                            let base_ref = self
                                .cfg
                                .raw
                                .self_heal
                                .base_ref
                                .as_deref()
                                .unwrap_or("origin/main");
                            match prepare_fix_worktree(
                                &repo_path,
                                &worktree_root,
                                &card.id,
                                &card.title,
                                base_ref,
                            ) {
                                Ok(wt) => {
                                    let attempt = card_state.as_ref().map(|s| s.attempts + 1).unwrap_or(1);
                                    let prior_blockers = card_state
                                        .as_ref()
                                        .map(|s| s.last_blockers.clone())
                                        .unwrap_or_default();
                                    let prompt = build_fixer_prompt_with_limits(
                                        &card,
                                        &fingerprint,
                                        &wt,
                                        attempt,
                                        self.cfg.raw.self_heal.max_attempts_per_bug,
                                        &prior_blockers,
                                        None,
                                        self.cfg.raw.self_heal.max_diff_files,
                                        self.cfg.raw.self_heal.max_diff_lines,
                                    )?;

                                    let accepted = self
                                        .job_manager
                                        .submit(DelegateRequest {
                                            profile_name: profile_name.clone(),
                                            prompt,
                                            chat_id,
                                            workspace: Some(wt.worktree_path.clone()),
                                            backend_override: Some(fixer_backend.clone()),
                                            backend_pinned: true,
                                            notify: false,
                                            origin: "delegate".to_string(),
                                            verify_cmd: Some(
                                                "cargo clippy --all-targets --locked -- -D warnings && cargo test --locked"
                                                    .to_string(),
                                            ),
                                            done_when: Some(format!(
                                                "Single squash commit on {} with trailer `Self-Heal: {}` passing clippy and tests",
                                                wt.branch_name, card.id
                                            )),
                                            card_id: Some(card.id.clone()),
                                            ..Default::default()
                                        })
                                        .await?;

                                    let mut new_state = card_state.unwrap_or(CardHealState {
                                        card_id: card.id.clone(),
                                        fingerprint: fingerprint.clone(),
                                        ..Default::default()
                                    });
                                    new_state.attempts = attempt;
                                    new_state.active_job_id = Some(accepted.job_id.clone());
                                    new_state.fixer_backend = Some(fixer_backend.clone());
                                    new_state.branch_name = Some(wt.branch_name.clone());
                                    new_state.worktree_path =
                                        Some(wt.worktree_path.display().to_string());
                                    new_state.base_ref = Some(wt.base_ref.clone());
                                    new_state.base_sha = Some(wt.base_sha.clone());
                                    new_state.status = "fixing".to_string();
                                    new_state.updated_at = now_unix;
                                    let _ = save_card_heal_state(&self.db, &new_state).await;
                                    let _ = track_active_heal_card(&self.db, &card.id).await;
                                    let _ = set_fingerprint_last_attempt(
                                        &self.db,
                                        &fingerprint,
                                        now_unix,
                                    )
                                    .await;
                                    let _ = increment_daily_fix_count(&self.db, &ymd).await;

                                    // Keep background fix dispatch completely silent in Telegram;
                                    // only notify Telegram on owner merge approval or `needs-owner`.
                                    info!(
                                        card_id = %card.id,
                                        attempt,
                                        max_attempts = self.cfg.raw.self_heal.max_attempts_per_bug,
                                        branch = %wt.branch_name,
                                        fixer_backend = %fixer_backend,
                                        job_id = %accepted.job_id,
                                        "self-heal dispatched background fix attempt"
                                    );

                                    // Advance cursor and return after dispatching 1 job per tick to respect concurrency cleanly.
                                    self.db
                                        .set_kv(
                                            SELF_HEAL_NOTIFIER_CURSOR_KEY.to_string(),
                                            next_cursor.to_string(),
                                        )
                                        .await?;
                                    dispatched_job_id = Some(accepted.job_id);
                                    break;
                                }
                                Err(err) => {
                                    warn!(
                                        card_id = %card.id,
                                        error = %err,
                                        "self-heal failed preparing fix worktree"
                                    );
                                }
                            }
                        }
                        DispatchDecision::Skip(reason) => {
                            debug!(
                                card_id = %card.id,
                                reason = %reason,
                                "self-heal skipped bug card"
                            );
                            // If paused/quiet/busy/quota-held/cooldown-blocked, do not advance past unprocessed events.
                            if matches!(
                                reason,
                                DispatchBlockReason::HubPaused
                                    | DispatchBlockReason::QuietHours
                                    | DispatchBlockReason::ActiveTauRepoJob(_)
                                    | DispatchBlockReason::ConcurrencyCapReached { .. }
                                    | DispatchBlockReason::BelowQuotaFloor { .. }
                                    | DispatchBlockReason::NoEligibleFixerBackend
                            ) {
                                return Ok(None);
                            }
                        }
                    }
                }
            }
            self.db
                .set_kv(
                    SELF_HEAL_NOTIFIER_CURSOR_KEY.to_string(),
                    next_cursor.to_string(),
                )
                .await?;
        }

        Ok(dispatched_job_id)
    }

    /// Trigger an on-demand self-heal fix attempt for `card_id` immediately without waiting for
    /// the polling timer or notifier cursor, while strictly enforcing the kill switch, untrusted
    /// quarantine & forged-origin checks, active-worktree locks, concurrency/daily/attempt caps,
    /// cooldowns, and quota floors.
    pub async fn run_card_now(&self, card_id: &str) -> Result<HealRunOutcome> {
        let effective = effective_self_heal_mode(&self.cfg, &self.db).await?;
        if !effective.fix_enabled() {
            return Ok(HealRunOutcome {
                status: "skipped".to_string(),
                card_id: card_id.to_string(),
                job_id: None,
                branch_name: None,
                fixer_backend: None,
                attempt: None,
                reason: Some(DispatchBlockReason::ModeDisabled(effective).to_string()),
            });
        }

        let board_db = self
            .cfg
            .resolve_board_db_path()
            .context("board DB path is not configured")?;
        let board = BoardStore::open(&board_db)?;
        let card = board
            .show(card_id)
            .with_context(|| format!("board card '{card_id}' not found"))?;

        let Some((profile_name, runner, chat_id)) = self.resolve_target_profile_and_chat() else {
            return Ok(HealRunOutcome {
                status: "skipped".to_string(),
                card_id: card.id,
                job_id: None,
                branch_name: None,
                fixer_backend: None,
                attempt: None,
                reason: Some("no registered profile runner available for self-heal".to_string()),
            });
        };

        let card_state = load_card_heal_state(&self.db, &card.id)
            .await
            .ok()
            .flatten();
        if let Some(ref existing_job_id) = card_state.as_ref().and_then(|s| s.active_job_id.clone())
        {
            let active_status = self
                .db
                .get_background_job(existing_job_id.clone())
                .await
                .ok()
                .flatten()
                .map(|job| job.status)
                .filter(|st| matches!(st.as_str(), "queued" | "running" | "finishing" | "steering"));
            if let Some(status) = active_status {
                return Ok(HealRunOutcome {
                    status: "skipped".to_string(),
                    card_id: card.id,
                    job_id: Some(existing_job_id.clone()),
                    branch_name: card_state.and_then(|s| s.branch_name),
                    fixer_backend: None,
                    attempt: None,
                    reason: Some(format!(
                        "card already has active self-heal job `{existing_job_id}` ({status})"
                    )),
                });
            }
        }

        let now_utc = Utc::now();
        let now_unix = now_utc.timestamp();
        let hub_paused = self.db.is_paused().await.unwrap_or(false);
        let in_quiet_hours = quiet_hours_defer_until(
            &self.cfg.raw.hub.timezone,
            &self.cfg.raw.hub.quiet_hours_start,
            &self.cfg.raw.hub.quiet_hours_end,
            now_utc,
        )
        .is_some();

        let active_jobs = self.job_manager.active_jobs_info().await;
        let mut active_job_workspaces = Vec::new();
        for aj in &active_jobs {
            let ws = self
                .db
                .get_background_job(aj.job_id.clone())
                .await
                .ok()
                .flatten()
                .map(|r| PathBuf::from(r.workspace));
            active_job_workspaces.push((aj.job_id.clone(), ws));
        }
        let repo_path = resolve_self_heal_repo_path(&self.cfg);
        let worktree_root = resolve_self_heal_worktree_root(&self.cfg);
        let active_fix_jobs = active_jobs
            .iter()
            .filter(|j| j.prompt_preview.starts_with("Self-Heal Fix Task"))
            .count();

        let ymd = today_ymd_utc(now_utc);
        let daily_fix_jobs_today = get_daily_fix_count(&self.db, &ymd).await.unwrap_or(0);
        let cooldown_backends: HashSet<String> = self
            .db
            .list_active_cooldowns()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|(bid, _, _)| bid)
            .collect();
        let usage = collect_usage_report(&self.cfg, &self.db).await;
        let candidate_backends = self.candidate_fixer_backends(&runner);
        let fp = extract_card_fingerprint(&card);
        let last_fp_ts = get_fingerprint_last_attempt(&self.db, &fp)
            .await
            .ok()
            .flatten();

        let decision = evaluate_dispatch_eligibility(&DispatchContext {
            effective_mode: effective,
            hub_paused,
            in_quiet_hours,
            active_jobs: &active_jobs,
            active_job_workspaces: &active_job_workspaces,
            repo_path: &repo_path,
            worktree_root: &worktree_root,
            active_fix_jobs,
            max_concurrent_fix_jobs: self.cfg.raw.self_heal.max_concurrent_fix_jobs,
            daily_fix_jobs_today,
            max_fix_jobs_per_day: self.cfg.raw.self_heal.max_fix_jobs_per_day,
            per_fingerprint_cooldown_hours: self.cfg.raw.self_heal.per_fingerprint_cooldown_hours,
            max_attempts_per_bug: self.cfg.raw.self_heal.max_attempts_per_bug,
            quota_floor_pct: self.cfg.raw.self_heal.quota_floor_pct,
            quota_buckets: &usage.buckets,
            candidate_backends: &candidate_backends,
            cooldown_backends: &cooldown_backends,
            card: &card,
            card_state: card_state.as_ref(),
            last_fingerprint_attempt_unix: last_fp_ts,
            now_unix,
            accept_agent_bug_cards: self.cfg.raw.self_heal.accept_agent_bug_cards,
        });

        match decision {
            DispatchDecision::Skip(reason) => Ok(HealRunOutcome {
                status: "skipped".to_string(),
                card_id: card.id,
                job_id: None,
                branch_name: None,
                fixer_backend: None,
                attempt: None,
                reason: Some(reason.to_string()),
            }),
            DispatchDecision::Dispatch {
                fixer_backend,
                fingerprint,
                ..
            } => {
                let base_ref = self
                    .cfg
                    .raw
                    .self_heal
                    .base_ref
                    .as_deref()
                    .unwrap_or("origin/main");
                let wt = prepare_fix_worktree(
                    &repo_path,
                    &worktree_root,
                    &card.id,
                    &card.title,
                    base_ref,
                )?;
                let attempt = card_state.as_ref().map(|s| s.attempts + 1).unwrap_or(1);
                let prior_blockers = card_state
                    .as_ref()
                    .map(|s| s.last_blockers.clone())
                    .unwrap_or_default();
                let prompt = build_fixer_prompt_with_limits(
                    &card,
                    &fingerprint,
                    &wt,
                    attempt,
                    self.cfg.raw.self_heal.max_attempts_per_bug,
                    &prior_blockers,
                    None,
                    self.cfg.raw.self_heal.max_diff_files,
                    self.cfg.raw.self_heal.max_diff_lines,
                )?;

                let accepted = self
                    .job_manager
                    .submit(DelegateRequest {
                        profile_name: profile_name.clone(),
                        prompt,
                        chat_id,
                        workspace: Some(wt.worktree_path.clone()),
                        backend_override: Some(fixer_backend.clone()),
                        backend_pinned: true,
                        notify: false,
                        origin: "delegate".to_string(),
                        verify_cmd: Some(
                            "cargo clippy --all-targets --locked -- -D warnings && cargo test --locked"
                                .to_string(),
                        ),
                        done_when: Some(format!(
                            "Single squash commit on {} with trailer `Self-Heal: {}` passing clippy and tests",
                            wt.branch_name, card.id
                        )),
                        card_id: Some(card.id.clone()),
                        ..Default::default()
                    })
                    .await?;

                let mut new_state = card_state.unwrap_or(CardHealState {
                    card_id: card.id.clone(),
                    fingerprint: fingerprint.clone(),
                    ..Default::default()
                });
                new_state.attempts = attempt;
                new_state.active_job_id = Some(accepted.job_id.clone());
                new_state.fixer_backend = Some(fixer_backend.clone());
                new_state.branch_name = Some(wt.branch_name.clone());
                new_state.worktree_path = Some(wt.worktree_path.display().to_string());
                new_state.base_ref = Some(wt.base_ref.clone());
                new_state.base_sha = Some(wt.base_sha.clone());
                new_state.status = "fixing".to_string();
                new_state.updated_at = now_unix;
                let _ = save_card_heal_state(&self.db, &new_state).await;
                let _ = track_active_heal_card(&self.db, &card.id).await;
                let _ = set_fingerprint_last_attempt(&self.db, &fingerprint, now_unix).await;
                let _ = increment_daily_fix_count(&self.db, &ymd).await;

                info!(
                    card_id = %card.id,
                    attempt,
                    max_attempts = self.cfg.raw.self_heal.max_attempts_per_bug,
                    branch = %wt.branch_name,
                    fixer_backend = %fixer_backend,
                    job_id = %accepted.job_id,
                    "self-heal dispatched on-demand fix attempt via `tau heal run`"
                );

                Ok(HealRunOutcome {
                    status: "dispatched".to_string(),
                    card_id: card.id,
                    job_id: Some(accepted.job_id),
                    branch_name: Some(wt.branch_name),
                    fixer_backend: Some(fixer_backend),
                    attempt: Some(attempt),
                    reason: None,
                })
            }
        }
    }

    async fn flush_deferred_approval_cards(&self) {
        let Ok(items) = load_deferred_approval_notifications(&self.db).await else {
            return;
        };
        if items.is_empty() {
            return;
        }
        let now_unix = Utc::now().timestamp();
        let (due, mut remaining) = partition_due_deferred_approvals(items, now_unix);
        if due.is_empty() {
            return;
        }
        let Some((_, runner, _)) = self.resolve_target_profile_and_chat() else {
            return;
        };
        let Some(ref tg) = runner.tg else {
            return;
        };
        for item in due {
            if tg
                .send_html_with_keyboard_in_thread(
                    item.chat_id,
                    &item.html,
                    &item.buttons,
                    None,
                    None,
                )
                .await
                .is_err()
            {
                remaining.push(item);
            }
        }
        if let Ok(json) = serde_json::to_string(&remaining) {
            let _ = self
                .db
                .set_kv(SELF_HEAL_DEFERRED_APPROVALS_KEY.to_string(), json)
                .await;
        }
    }

    async fn advance_active_heal_states(&self, board: &BoardStore) -> Result<()> {
        let active_ids = load_active_heal_card_ids(&self.db).await?;
        if active_ids.is_empty() {
            return Ok(());
        }
        let Some((profile_name, runner, chat_id)) = self.resolve_target_profile_and_chat() else {
            return Ok(());
        };
        let repo_path = resolve_self_heal_repo_path(&self.cfg);
        let cooldown_backends: HashSet<String> = self
            .db
            .list_active_cooldowns()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|(bid, _, _)| bid)
            .collect();

        for card_id in active_ids {
            // M3: Re-check kill switch before processing each active card.
            if !effective_self_heal_mode(&self.cfg, &self.db)
                .await
                .map(|m| m.fix_enabled())
                .unwrap_or(false)
            {
                break;
            }
            let Some(mut st) = load_card_heal_state(&self.db, &card_id).await? else {
                let _ = untrack_active_heal_card(&self.db, &card_id).await;
                continue;
            };
            let Some(ref job_id) = st.active_job_id.clone() else {
                let _ = untrack_active_heal_card(&self.db, &card_id).await;
                continue;
            };
            let Some(job) = self.db.get_background_job(job_id.clone()).await? else {
                let _ = untrack_active_heal_card(&self.db, &card_id).await;
                continue;
            };
            if matches!(
                job.status.as_str(),
                "queued" | "running" | "finishing" | "steering"
            ) {
                continue;
            }

            let Ok(card) = board.show(&card_id) else {
                let _ = untrack_active_heal_card(&self.db, &card_id).await;
                continue;
            };
            let output_text = job
                .result_path
                .as_deref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .or_else(|| job.result_preview.clone())
                .unwrap_or_default();

            let now = unix_now();
            match st.status.as_str() {
                "fixing" => {
                    if job.status != "completed" {
                        st.last_blockers = vec![format!(
                            "fixer job `{job_id}` ended with status `{}`",
                            job.status
                        )];
                        self.handle_rejection_or_escalate(
                            board,
                            &runner,
                            &profile_name,
                            chat_id,
                            &card,
                            &mut st,
                            &repo_path,
                            &cooldown_backends,
                            now,
                        )
                        .await?;
                        continue;
                    }

                    let (Some(wt_str), Some(base_sha), Some(branch_name)) = (
                        st.worktree_path.clone(),
                        st.base_sha.clone(),
                        st.branch_name.clone(),
                    ) else {
                        let _ = untrack_active_heal_card(&self.db, &card_id).await;
                        continue;
                    };
                    // M3: Re-check kill switch right before launching daemon gates.
                    if !effective_self_heal_mode(&self.cfg, &self.db)
                        .await
                        .map(|m| m.fix_enabled())
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let wt_path = PathBuf::from(&wt_str);
                    let repo_clone = repo_path.clone();
                    let base_clone = base_sha.clone();
                    let cid_clone = card.id.clone();
                    let title_clone = card.title.clone();
                    let gate_opts = DaemonGateOptions::from_self_heal_config(&self.cfg.raw.self_heal);

                    let gate_future = tokio::task::spawn_blocking(move || -> Result<(String, String, GateReport)> {
                        let head_sha = ensure_single_squash_commit_in_repo(
                            &repo_clone,
                            &wt_path,
                            &base_clone,
                            &cid_clone,
                            &title_clone,
                        )?;
                        let report = run_daemon_verification_gates(
                            &repo_clone,
                            &wt_path,
                            &base_clone,
                            &head_sha,
                            &gate_opts,
                        )?;
                        let range = format!("{base_clone}..{head_sha}");
                        let diff = run_git_sync_in_worktree(
                            &repo_clone,
                            &wt_path,
                            &["diff", "--unified=3", &range],
                        )?;
                        Ok((head_sha, diff, report))
                    });

                    let gate_res = match tokio::time::timeout(
                        Duration::from_secs(DAEMON_GATE_TOTAL_TIMEOUT_SECS),
                        gate_future,
                    )
                    .await
                    {
                        Ok(joined) => joined.context("self-heal daemon gate task panicked")?,
                        Err(_) => Err(anyhow!(
                            "daemon verification gates timed out after {DAEMON_GATE_TOTAL_TIMEOUT_SECS}s"
                        )),
                    };

                    // M3: Re-check kill switch right after daemon gates complete before spawning reviewer.
                    if !effective_self_heal_mode(&self.cfg, &self.db)
                        .await
                        .map(|m| m.fix_enabled())
                        .unwrap_or(false)
                    {
                        break;
                    }

                    match gate_res {
                        Ok((head_sha, diff_text, report)) if report.passed => {
                            st.last_head_sha = Some(head_sha.clone());
                            st.squash_commit_sha = Some(head_sha.clone());
                            st.last_gate_report = Some(report.clone());

                            let affected = extract_affected_backends(&card);
                            let fixer_b = st.fixer_backend.as_deref().unwrap_or("");
                            let Some(reviewer_backend) = select_reviewer_backend(
                                &self.cfg,
                                fixer_b,
                                &affected,
                                &cooldown_backends,
                                false,
                            ) else {
                                self.escalate_needs_owner(
                                    board,
                                    &runner,
                                    chat_id,
                                    &card,
                                    &mut st,
                                    &[
                                        format!("Daemon gates passed for `{branch_name}` @ `{}`.", &head_sha[..head_sha.len().min(12)]),
                                        "No eligible cross-model reviewer backend is currently available.".to_string(),
                                        "Inspect branch and review/merge manually.".to_string(),
                                    ],
                                    now,
                                )
                                .await?;
                                continue;
                            };

                            let base_criteria = load_base_review_criteria(&repo_path, &base_sha);
                            let review_prompt = build_reviewer_prompt(
                                &card,
                                &head_sha,
                                &diff_text,
                                &report,
                                &base_criteria,
                                st.attempts,
                                &st.last_blockers,
                            )?;
                            let accepted = self
                                .job_manager
                                .submit(DelegateRequest {
                                    profile_name: profile_name.clone(),
                                    prompt: review_prompt,
                                    chat_id,
                                    workspace: Some(PathBuf::from(&wt_str)),
                                    backend_override: Some(reviewer_backend.clone()),
                                    backend_pinned: true,
                                    notify: false,
                                    origin: "delegate".to_string(),
                                    card_id: Some(card.id.clone()),
                                    ..Default::default()
                                })
                                .await?;
                            st.active_job_id = Some(accepted.job_id);
                            st.reviewer_backend = Some(reviewer_backend);
                            st.status = "reviewing".to_string();
                            st.updated_at = now;
                            save_card_heal_state(&self.db, &st).await?;
                        }
                        Ok((head_sha, _, report)) => {
                            st.last_head_sha = Some(head_sha.clone());
                            if !st.rejected_shas.contains(&head_sha) {
                                st.rejected_shas.push(head_sha);
                            }
                            st.rejections = st.rejections.saturating_add(1);
                            st.last_blockers = report
                                .checks
                                .iter()
                                .filter(|c| !c.passed)
                                .map(|c| format!("gate {}: {}", c.name, c.detail))
                                .collect();
                            self.handle_rejection_or_escalate(
                                board,
                                &runner,
                                &profile_name,
                                chat_id,
                                &card,
                                &mut st,
                                &repo_path,
                                &cooldown_backends,
                                now,
                            )
                            .await?;
                        }
                        Err(err) => {
                            st.last_blockers = vec![format!("daemon gate error: {err}")];
                            st.rejections = st.rejections.saturating_add(1);
                            self.handle_rejection_or_escalate(
                                board,
                                &runner,
                                &profile_name,
                                chat_id,
                                &card,
                                &mut st,
                                &repo_path,
                                &cooldown_backends,
                                now,
                            )
                            .await?;
                        }
                    }
                }
                "reviewing" => {
                    let expected_sha = st.last_head_sha.clone().unwrap_or_default();
                    let parsed = parse_review_verdict(&output_text, &expected_sha);
                    match parsed {
                        Ok(verdict) if verdict.verdict == ReviewVerdict::Approve => {
                            let branch = st.branch_name.clone().unwrap_or_default();
                            let wt = PathBuf::from(st.worktree_path.clone().unwrap_or_default());
                            let base_ref = st
                                .base_ref
                                .clone()
                                .unwrap_or_else(|| "origin/main".to_string());
                            let reviewer_b = st
                                .reviewer_backend
                                .clone()
                                .unwrap_or_else(|| "reviewer".to_string());
                            if let Some(ref gate_report) = st.last_gate_report {
                                let _ = record_review_proofs_and_move_to_review(
                                    board,
                                    &card.id,
                                    &branch,
                                    gate_report,
                                    &reviewer_b,
                                    &verdict,
                                );
                                if let Ok((row, html, buttons)) = create_pending_approval_card(
                                    &self.db,
                                    &card.id,
                                    &profile_name,
                                    chat_id,
                                    &branch,
                                    &wt,
                                    &base_ref,
                                    gate_report,
                                    &reviewer_b,
                                    &verdict,
                                    now,
                                )
                                .await
                                {
                                    if chat_id != 0 {
                                        if let Some(deliver_after) = quiet_hours_defer_until(
                                            &self.cfg.raw.hub.timezone,
                                            &self.cfg.raw.hub.quiet_hours_start,
                                            &self.cfg.raw.hub.quiet_hours_end,
                                            Utc::now(),
                                        ) {
                                            let _ = queue_deferred_approval_notification(
                                                &self.db,
                                                DeferredApprovalNotification {
                                                    token: row.token.clone(),
                                                    chat_id,
                                                    html,
                                                    buttons,
                                                    deliver_after,
                                                },
                                            )
                                            .await;
                                        } else if let Some(ref tg) = runner.tg {
                                            let _ = tg
                                                .send_html_with_keyboard_in_thread(
                                                    chat_id, &html, &buttons, None, None,
                                                )
                                                .await;
                                        }
                                    }
                                }
                            }
                            st.active_job_id = None;
                            st.status = "approval_pending".to_string();
                            st.updated_at = now;
                            save_card_heal_state(&self.db, &st).await?;
                            let _ = untrack_active_heal_card(&self.db, &card.id).await;
                        }
                        Ok(verdict) => {
                            if !expected_sha.is_empty() && !st.rejected_shas.contains(&expected_sha) {
                                st.rejected_shas.push(expected_sha);
                            }
                            st.rejections = st.rejections.saturating_add(1);
                            st.last_blockers = verdict.blockers;
                            self.handle_rejection_or_escalate(
                                board,
                                &runner,
                                &profile_name,
                                chat_id,
                                &card,
                                &mut st,
                                &repo_path,
                                &cooldown_backends,
                                now,
                            )
                            .await?;
                        }
                        Err(err) => {
                            st.rejections = st.rejections.saturating_add(1);
                            st.last_blockers = vec![format!("invalid reviewer verdict: {err}")];
                            self.handle_rejection_or_escalate(
                                board,
                                &runner,
                                &profile_name,
                                chat_id,
                                &card,
                                &mut st,
                                &repo_path,
                                &cooldown_backends,
                                now,
                            )
                            .await?;
                        }
                    }
                }
                "converging" => {
                    match parse_convergence_decision(&output_text) {
                        Ok(ConvergenceDecision {
                            action: ConvergenceAction::Replan,
                            plan: Some(plan),
                            ..
                        }) if st.attempts < self.cfg.raw.self_heal.max_attempts_per_bug => {
                            st.convergence_used = true;
                            self.dispatch_followup_fix_attempt(
                                &runner,
                                &profile_name,
                                chat_id,
                                &card,
                                &mut st,
                                &repo_path,
                                &cooldown_backends,
                                Some(&plan),
                                now,
                            )
                            .await?;
                        }
                        Ok(dec) => {
                            let lines = if dec.summary_lines.is_empty() {
                                vec![
                                    format!("Self-heal convergence escalated `{}`.", card.id),
                                    format!("Root cause: {}", dec.root_cause),
                                    "Owner intervention required.".to_string(),
                                ]
                            } else {
                                dec.summary_lines.into_iter().take(3).collect()
                            };
                            self.escalate_needs_owner(
                                board, &runner, chat_id, &card, &mut st, &lines, now,
                            )
                            .await?;
                        }
                        Err(err) => {
                            self.escalate_needs_owner(
                                board,
                                &runner,
                                chat_id,
                                &card,
                                &mut st,
                                &[
                                    format!("Self-heal convergence for `{}` failed to parse verdict.", card.id),
                                    format!("Error: {err}"),
                                    "Owner review needed on the fix branch.".to_string(),
                                ],
                                now,
                            )
                            .await?;
                        }
                    }
                }
                _ => {
                    let _ = untrack_active_heal_card(&self.db, &card.id).await;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_rejection_or_escalate(
        &self,
        board: &BoardStore,
        runner: &Arc<ProfileRunner>,
        profile_name: &str,
        chat_id: i64,
        card: &BoardCard,
        st: &mut CardHealState,
        repo_path: &Path,
        cooldown_backends: &HashSet<String>,
        now: i64,
    ) -> Result<()> {
        match decide_after_rejection(st, self.cfg.raw.self_heal.max_attempts_per_bug) {
            NextReviewStep::RetryFix { .. } => {
                self.dispatch_followup_fix_attempt(
                    runner,
                    profile_name,
                    chat_id,
                    card,
                    st,
                    repo_path,
                    cooldown_backends,
                    None,
                    now,
                )
                .await?;
            }
            NextReviewStep::EnterConvergence => {
                let affected = extract_affected_backends(card);
                let fixer_b = st.fixer_backend.as_deref().unwrap_or("");
                let Some(conv_backend) = select_reviewer_backend(
                    &self.cfg,
                    fixer_b,
                    &affected,
                    cooldown_backends,
                    true,
                ) else {
                    self.escalate_needs_owner(
                        board,
                        runner,
                        chat_id,
                        card,
                        st,
                        &[
                            format!("Card `{}` had 2 rejections on distinct commits.", card.id),
                            "No convergence reviewer backend available.".to_string(),
                            "Owner review required.".to_string(),
                        ],
                        now,
                    )
                    .await?;
                    return Ok(());
                };
                let base_sha = st.base_sha.as_deref().unwrap_or("HEAD");
                let base_criteria = load_base_review_criteria(repo_path, base_sha);
                let prompt = build_convergence_prompt(
                    card,
                    &st.rejected_shas,
                    &st.last_blockers,
                    &base_criteria,
                )?;
                let wt = st.worktree_path.as_deref().map(PathBuf::from);
                let accepted = self
                    .job_manager
                    .submit(DelegateRequest {
                        profile_name: profile_name.to_string(),
                        prompt,
                        chat_id,
                        workspace: wt,
                        backend_override: Some(conv_backend.clone()),
                        backend_pinned: true,
                        notify: false,
                        origin: "delegate".to_string(),
                        card_id: Some(card.id.clone()),
                        ..Default::default()
                    })
                    .await?;
                st.active_job_id = Some(accepted.job_id);
                st.reviewer_backend = Some(conv_backend);
                st.status = "converging".to_string();
                st.updated_at = now;
                save_card_heal_state(&self.db, st).await?;
            }
            NextReviewStep::EscalateNeedsOwner { reason } => {
                let top_blocker = st
                    .last_blockers
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "see board comments".to_string());
                self.escalate_needs_owner(
                    board,
                    runner,
                    chat_id,
                    card,
                    st,
                    &[
                        format!("Self-heal stopped for `{}` ({}).", card.id, card.title),
                        format!("Reason: {reason}"),
                        format!("Last blocker: {top_blocker}"),
                    ],
                    now,
                )
                .await?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_followup_fix_attempt(
        &self,
        runner: &Arc<ProfileRunner>,
        profile_name: &str,
        chat_id: i64,
        card: &BoardCard,
        st: &mut CardHealState,
        repo_path: &Path,
        cooldown_backends: &HashSet<String>,
        replan_guidance: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let worktree_root = resolve_self_heal_worktree_root(&self.cfg);
        let base_ref = st
            .base_ref
            .as_deref()
            .or(self.cfg.raw.self_heal.base_ref.as_deref())
            .unwrap_or("origin/main");
        let wt = prepare_fix_worktree(repo_path, &worktree_root, &card.id, &card.title, base_ref)?;
        let affected = extract_affected_backends(card);
        let drivers = extract_affected_drivers(card);
        let candidates = self.candidate_fixer_backends(runner);
        let fixer_backend = select_fixer_backend(&candidates, &affected, cooldown_backends, &drivers)
            .ok_or_else(|| anyhow!("no eligible fixer backend for follow-up attempt"))?;

        let next_attempt = st.attempts + 1;
        let prompt = build_fixer_prompt_with_limits(
            card,
            &st.fingerprint,
            &wt,
            next_attempt,
            self.cfg.raw.self_heal.max_attempts_per_bug,
            &st.last_blockers,
            replan_guidance,
            self.cfg.raw.self_heal.max_diff_files,
            self.cfg.raw.self_heal.max_diff_lines,
        )?;
        let accepted = self
            .job_manager
            .submit(DelegateRequest {
                profile_name: profile_name.to_string(),
                prompt,
                chat_id,
                workspace: Some(wt.worktree_path.clone()),
                backend_override: Some(fixer_backend.clone()),
                backend_pinned: true,
                notify: false,
                origin: "delegate".to_string(),
                verify_cmd: Some(
                    "cargo clippy --all-targets --locked -- -D warnings && cargo test --locked"
                        .to_string(),
                ),
                card_id: Some(card.id.clone()),
                ..Default::default()
            })
            .await?;
        st.attempts = next_attempt;
        st.active_job_id = Some(accepted.job_id);
        st.fixer_backend = Some(fixer_backend);
        st.branch_name = Some(wt.branch_name);
        st.worktree_path = Some(wt.worktree_path.display().to_string());
        st.base_sha = Some(wt.base_sha);
        st.status = "fixing".to_string();
        st.updated_at = now;
        save_card_heal_state(&self.db, st).await?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn escalate_needs_owner(
        &self,
        board: &BoardStore,
        runner: &Arc<ProfileRunner>,
        chat_id: i64,
        card: &BoardCard,
        st: &mut CardHealState,
        summary_lines: &[String],
        now: i64,
    ) -> Result<()> {
        let summary_3 = summary_lines
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        let _ = board.add_label(&card.id, "needs-owner");
        let _ = board.comment(&card.id, "self-heal", &summary_3);
        let _ = board.set_status(&card.id, "triage", "self-heal", Some("escalated to needs-owner"));
        if let Some(ref tg) = runner.tg {
            if chat_id != 0 {
                let msg = format!("⚠️ **Self-Heal Needs Owner** (`{}`)\n{}", card.id, summary_3);
                let _ = tg.send_message(chat_id, &msg, true, None).await;
            }
        }
        st.active_job_id = None;
        st.status = "needs_owner".to_string();
        st.updated_at = now;
        save_card_heal_state(&self.db, st).await?;
        let _ = untrack_active_heal_card(&self.db, &card.id).await;
        Ok(())
    }

    pub async fn run_loop(self: Arc<Self>, mut shutdown_rx: watch::Receiver<bool>) {
        let interval_secs = self.cfg.raw.self_heal.poll_interval_secs.max(10);
        info!(
            mode = self.cfg.raw.self_heal.mode.as_str(),
            poll_secs = interval_secs,
            "tau self-heal Phase 2 dispatcher started"
        );
        let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = ticker.tick() => {
                    if let Err(err) = self.poll_once().await {
                        warn!(error = %err, "self-heal dispatcher poll error");
                    }
                }
            }
        }
    }
}

/// Helper to create and persist a pending SHA-bound approval card row and return its HTML + buttons.
#[allow(clippy::too_many_arguments)]
pub async fn create_pending_approval_card(
    db: &Db,
    card_id: &str,
    profile_name: &str,
    chat_id: i64,
    branch_name: &str,
    worktree_path: &Path,
    base_ref: &str,
    gate_report: &GateReport,
    reviewer_backend: &str,
    verdict: &ReviewVerdictPayload,
    now_unix: i64,
) -> Result<(SelfHealApprovalRow, String, Vec<InlineButton>)> {
    let token = new_heal_approval_token();
    let row = SelfHealApprovalRow {
        token: token.clone(),
        card_id: card_id.to_string(),
        profile_name: profile_name.to_string(),
        chat_id,
        branch_name: branch_name.to_string(),
        worktree_path: worktree_path.display().to_string(),
        base_ref: base_ref.to_string(),
        head_sha: gate_report.head_sha.clone(),
        risk_tier: gate_report.risk.tier.clone(),
        risk_reasons_json: serde_json::to_string(&gate_report.risk.reasons)?,
        diff_stats: gate_report.diff_stats_summary(),
        test_names_json: serde_json::to_string(&gate_report.added_tests)?,
        reviewer_verdict: format!(
            "{} ({reviewer_backend}): {}",
            match verdict.verdict {
                ReviewVerdict::Approve => "APPROVE",
                ReviewVerdict::RequestChanges => "REQUEST_CHANGES",
            },
            verdict.summary
        ),
        status: "pending".to_string(),
        merge_commit_sha: None,
        created_at: now_unix,
        expires_at: now_unix + SELF_HEAL_APPROVAL_TTL_SECS,
        resolved_at: None,
    };
    db.insert_self_heal_approval(row.clone()).await?;
    let html = format_heal_approval_card_html(&row);
    let buttons = heal_approval_buttons(&token, &row.head_sha);
    Ok((row, html, buttons))
}

#[allow(dead_code)]
fn _ensure_btreemap_used() -> BTreeMap<String, String> {
    BTreeMap::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::self_heal::risk::{classify_diff, classify_paths_and_diff, RiskDecision};

    #[test]
    fn risk_classifier_flags_every_sensitive_path() {
        let sensitive_paths = [
            "src/claude_perms.rs",
            "src/agy_perms.rs",
            "src/approval.rs",
            "src/http.rs",
            "src/update.rs",
            "src/config.rs",
            "src/kanban.rs",
            "src/report.rs",
            "src/self_heal.rs",
            "src/self_heal/risk.rs",
            "src/bugs.rs",
            "deploy/launchd/com.example.plist",
            ".github/workflows/ci.yml",
            "install.sh",
            "Cargo.toml",
            "Cargo.lock",
            "SECURITY.md",
        ];
        for path in sensitive_paths {
            let res = classify_paths_and_diff(&[path.to_string()], "");
            assert_eq!(
                res.decision,
                RiskDecision::NeedsOwnerApproval,
                "path '{path}' MUST require owner approval"
            );
            assert_eq!(res.tier, "high", "path '{path}' MUST be tier=high");
        }
    }

    #[test]
    fn risk_classifier_detects_dangerous_diff_content_even_in_benign_path() {
        let diff_skip_perms = "\
diff --git a/docs/helper.md b/docs/helper.md
--- a/docs/helper.md
+++ b/docs/helper.md
@@ -1,2 +1,3 @@
 line
+run with --dangerously-skip-permissions
";
        let r1 = classify_diff(diff_skip_perms);
        assert_eq!(r1.decision, RiskDecision::NeedsOwnerApproval);
        assert_eq!(r1.tier, "high");

        let diff_remove_deny = "\
diff --git a/src/parser_utils.rs b/src/parser_utils.rs
--- a/src/parser_utils.rs
+++ b/src/parser_utils.rs
@@ -10,3 +10,2 @@
 fn check() {
-    push_owner_only_tau_denies(&mut deny_rules, &bins);
 }
";
        let r2 = classify_diff(diff_remove_deny);
        assert_eq!(r2.decision, RiskDecision::NeedsOwnerApproval);
        assert_eq!(r2.tier, "high");

        let diff_broaden_allow = "\
diff --git a/src/parser_utils.rs b/src/parser_utils.rs
--- a/src/parser_utils.rs
+++ b/src/parser_utils.rs
@@ -10,2 +10,3 @@
 fn check() {
+    allow_rules.push(\"Bash(tau *)\".to_string());
 }
";
        let r3 = classify_diff(diff_broaden_allow);
        assert_eq!(r3.decision, RiskDecision::NeedsOwnerApproval);
        assert_eq!(r3.tier, "high");

        let diff_sandbox_secret = "\
diff --git a/src/parser_utils.rs b/src/parser_utils.rs
--- a/src/parser_utils.rs
+++ b/src/parser_utils.rs
@@ -10,2 +10,3 @@
 fn check() {
+    let u = run_as_user.clone();
 }
";
        let r4 = classify_diff(diff_sandbox_secret);
        assert_eq!(r4.decision, RiskDecision::NeedsOwnerApproval);
        assert_eq!(r4.tier, "high");
    }

    #[test]
    fn risk_classifier_allows_small_docs_and_tests_only_diffs() {
        let diff = "\
diff --git a/docs/usage.md b/docs/usage.md
--- a/docs/usage.md
+++ b/docs/usage.md
@@ -1,2 +1,3 @@
 # Usage
+Documented new flag.
diff --git a/tests/parser_unit.rs b/tests/parser_unit.rs
--- a/tests/parser_unit.rs
+++ b/tests/parser_unit.rs
@@ -1,2 +1,6 @@
+#[test]
+fn test_parse_ok() {
+    assert_eq!(1 + 1, 2);
+}
";
        let res = classify_diff(diff);
        assert_eq!(res.decision, RiskDecision::AutoMergeEligible);
        assert_eq!(res.tier, "low");
        assert!(res.reasons.is_empty());
    }

    #[test]
    fn convergence_state_machine_enforces_distinct_commits_and_hard_cap() {
        let mut st = CardHealState {
            card_id: "card-1".into(),
            fingerprint: "fp-1".into(),
            attempts: 1,
            rejections: 1,
            rejected_shas: vec!["aaa111".into()],
            ..Default::default()
        };
        assert_eq!(
            decide_after_rejection(&st, 3),
            NextReviewStep::RetryFix { attempt: 2 }
        );

        // Same SHA rejected twice does NOT trigger convergence yet
        st.attempts = 2;
        st.rejections = 2;
        st.rejected_shas = vec!["aaa111".into(), "aaa111".into()];
        assert_eq!(
            decide_after_rejection(&st, 3),
            NextReviewStep::RetryFix { attempt: 3 }
        );

        // Two DISTINCT commits rejected -> EnterConvergence
        st.rejected_shas = vec!["aaa111".into(), "bbb222".into()];
        assert_eq!(
            decide_after_rejection(&st, 3),
            NextReviewStep::EnterConvergence
        );

        // Hard cap reached -> EscalateNeedsOwner
        st.attempts = 3;
        assert!(matches!(
            decide_after_rejection(&st, 3),
            NextReviewStep::EscalateNeedsOwner { .. }
        ));
    }

    #[test]
    fn review_verdict_parser_enforces_exact_sha_and_blocker_rules() {
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let ok_json = format!(
            "Looks great!\n```json\n{{\"verdict\":\"APPROVE\",\"head_sha\":\"{sha}\",\"summary\":\"Clean fix\",\"blockers\":[]}}\n```"
        );
        let parsed = parse_review_verdict(&ok_json, sha).unwrap();
        assert_eq!(parsed.verdict, ReviewVerdict::Approve);

        // Mismatched SHA must fail
        assert!(parse_review_verdict(&ok_json, "deadbeef").is_err());

        // APPROVE with blockers must fail
        let bad_approve = format!(
            "{{\"verdict\":\"APPROVE\",\"head_sha\":\"{sha}\",\"summary\":\"ok\",\"blockers\":[\"fix edge case\"]}}"
        );
        assert!(parse_review_verdict(&bad_approve, sha).is_err());

        // REQUEST_CHANGES without blockers must fail
        let bad_rc = format!(
            "{{\"verdict\":\"REQUEST_CHANGES\",\"head_sha\":\"{sha}\",\"summary\":\"no\",\"blockers\":[]}}"
        );
        assert!(parse_review_verdict(&bad_rc, sha).is_err());
    }

    #[test]
    fn heal_callback_buttons_fit_telegram_64_byte_limit_and_roundtrip() {
        let token = new_heal_approval_token();
        let sha = "abcdef0123456789abcdef0123456789abcdef01";
        let buttons = heal_approval_buttons(&token, sha);
        assert_eq!(buttons.len(), 2);
        for b in &buttons {
            assert!(
                b.callback_data.len() <= crate::telegram::TELEGRAM_MAX_CALLBACK_DATA_BYTES,
                "callback_data too long: {}",
                b.callback_data
            );
        }
        assert_eq!(
            decode_heal_callback_data(&buttons[0].callback_data),
            Some((token.as_str(), "abcdef012345", "merge"))
        );
        assert_eq!(
            decode_heal_callback_data(&buttons[1].callback_data),
            Some((token.as_str(), "abcdef012345", "reject"))
        );
        assert_eq!(decode_heal_callback_data("heal:tok:short:merge"), None);
        assert_eq!(decode_heal_callback_data("heal:tok:abcdef012345:approve"), None);
    }

    #[test]
    fn deleted_test_and_new_cargo_dep_detectors_catch_violations() {
        let deleted_diff = "\
diff --git a/src/foo.rs b/src/foo.rs
--- a/src/foo.rs
+++ b/src/foo.rs
@@ -10,5 +10,1 @@
-#[test]
-fn old_regression_test() {
-    assert!(true);
-}
";
        assert_eq!(
            detect_deleted_tests(deleted_diff),
            vec!["old_regression_test".to_string()]
        );

        let dep_diff = "\
diff --git a/Cargo.toml b/Cargo.toml
--- a/Cargo.toml
+++ b/Cargo.toml
@@ -12,3 +12,4 @@
 [dependencies]
 serde = \"1\"
+evil_crate = \"0.1\"
";
        assert_eq!(
            detect_new_cargo_dependencies(dep_diff),
            vec!["evil_crate".to_string()]
        );
    }

    #[test]
    fn self_heal_config_defaults_and_configurable_diff_ceilings() {
        let cfg = SelfHealConfig::default();
        assert_eq!(cfg.max_fix_jobs_per_day, 8);
        assert_eq!(cfg.per_fingerprint_cooldown_hours, 4);
        assert_eq!(cfg.max_attempts_per_bug, 5);
        assert_eq!(cfg.quota_floor_pct, 15);
        assert_eq!(cfg.max_diff_lines, 800);
        assert_eq!(cfg.max_diff_files, 12);
        assert_eq!(cfg.auto_merge_max_diff_lines, 250);

        let custom_cfg = SelfHealConfig {
            max_diff_lines: 1000,
            max_diff_files: 16,
            auto_merge_max_diff_lines: 300,
            ..Default::default()
        };
        let opts = DaemonGateOptions::from_self_heal_config(&custom_cfg);
        assert_eq!(opts.max_diff_lines, 1000);
        assert_eq!(opts.max_diff_files, 16);
        assert_eq!(opts.auto_merge_max_diff_lines, 300);

        // 200-line docs diff is auto-merge eligible under new 250 default, but blocked under custom 100 cap.
        let mut docs_200 = String::from(
            "diff --git a/docs/guide.md b/docs/guide.md\n--- a/docs/guide.md\n+++ a/docs/guide.md\n@@ -1,1 +1,201 @@\n",
        );
        for i in 0..200 {
            docs_200.push_str(&format!("+doc line {i}\n"));
        }
        assert_eq!(
            classify_diff(&docs_200).decision,
            RiskDecision::AutoMergeEligible
        );
        assert_eq!(
            risk::classify_paths_and_diff_with_limit(&[], &docs_200, 100).decision,
            RiskDecision::NeedsOwnerApproval
        );
    }

    #[test]
    fn risk_classifier_ignores_comments_docstrings_and_test_assertions_for_sensitive_keywords() {
        // Pure comments, docstrings, and test-only assertions mentioning sandbox/authorization/api_key
        // must NOT false-trigger high-risk escalation on benign files.
        let benign_diff = "\
diff --git a/src/parsers/sample.rs b/src/parsers/sample.rs
--- a/src/parsers/sample.rs
+++ b/src/parsers/sample.rs
@@ -1,3 +1,14 @@
 // Explain sandbox behavior without modifying security code
+/// Document authorization header and api_key formatting
+/* Block comment mentioning sandbox,
+ * authorization, and api_key safely.
+ */
+# Shell-style comment mentioning api_key and sandbox
+#[cfg(test)]
+mod tests {
+    #[test]
+    fn checks_error_labels() {
+        assert!(msg.contains(\"sandbox\"));
+        assert_eq!(hdr, \"authorization\");
+        assert!(body.contains(\"api_key\"));
+    }
+}
diff --git a/tests/parser_checks.rs b/tests/parser_checks.rs
--- a/tests/parser_checks.rs
+++ b/tests/parser_checks.rs
@@ -1,2 +1,6 @@
+#[test]
+fn verifies_sandbox_and_authorization_strings() {
+    let s = \"authorization api_key sandbox\";
+    assert!(!s.is_empty());
+}
";
        let res = classify_diff(benign_diff);
        assert_eq!(
            res.decision,
            RiskDecision::AutoMergeEligible,
            "comments/tests should not false-trigger high-risk escalation: {:?}",
            res.reasons
        );
        assert_eq!(res.tier, "low");

        // Real non-comment production code touching authorization / api_key / sandbox STILL escalates!
        for prod_line in [
            "+    let key = std::env::var(\"API_KEY\").unwrap();",
            "+    req.header(\"Authorization\", val);",
            "+    cmd.arg(\"--sandbox\");",
        ] {
            let prod_diff = format!(
                "diff --git a/src/parsers/sample.rs b/src/parsers/sample.rs\n--- a/src/parsers/sample.rs\n+++ b/src/parsers/sample.rs\n@@ -1,2 +1,3 @@\n fn run() {{\n{prod_line}\n }}\n"
            );
            let r = classify_diff(&prod_diff);
            assert_eq!(
                r.decision,
                RiskDecision::NeedsOwnerApproval,
                "production code must still escalate: {prod_line}"
            );
            assert_eq!(r.tier, "high", "production code must be tier=high: {prod_line}");
        }
    }

    #[test]
    fn find_active_tau_repo_job_ignores_readonly_and_common_word_mentions() {
        let repo = PathBuf::from("/tmp/dev/tau");
        let wt_root = PathBuf::from("/tmp/dev/tau-heal");

        // Non-mutating / common-word prompts mentioning `/dev/tau` MUST NOT falsely block self-heal.
        for benign in [
            "Read-only audit of /tmp/dev/tau/src/self_heal.rs",
            "Audit dispatcher behavior in /tmp/dev/tau",
            "Review prefix and fixture handling in /tmp/dev/tau",
            "Status update summary comparing /tmp/dev/tau against roadmap",
            "Inspect /tmp/dev/tau and explain how staging works",
        ] {
            let jobs = vec![ActiveJobInfo {
                job_id: "job-benign".to_string(),
                profile_name: "main".to_string(),
                status: "running".to_string(),
                prompt_preview: benign.to_string(),
            }];
            assert_eq!(
                find_active_tau_repo_job(&jobs, &[], &repo, &wt_root),
                None,
                "benign prompt should not block self-heal: {benign}"
            );
        }

        // Direct mutating / cargo / worktree jobs MUST STILL block!
        for blocking in [
            "Edit src/jobs.rs in /tmp/dev/tau and run cargo test",
            "Run cargo clippy in /tmp/dev/tau",
            "Implement new command in /tmp/dev/tau",
            "Self-Heal Fix Task (attempt 1/5) for card `card-1`",
        ] {
            let jobs = vec![ActiveJobInfo {
                job_id: "job-mut".to_string(),
                profile_name: "main".to_string(),
                status: "running".to_string(),
                prompt_preview: blocking.to_string(),
            }];
            assert_eq!(
                find_active_tau_repo_job(&jobs, &[], &repo, &wt_root),
                Some("job-mut".to_string()),
                "mutating/self-heal job must block: {blocking}"
            );
        }
    }
}
