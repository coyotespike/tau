//! Idempotent, non-destructive workspace instruction doc sync (`GEMINI.md` / `CLAUDE.md`).
//!
//! Keeps a concise, version-tagged managed block (`<!-- tau:managed:start vX.Y.Z -->` ...
//! `<!-- tau:managed:end -->`) in each enabled profile's workspace synchronized with the
//! installed `tau` version and that profile's effective runtime capabilities (permission mode,
//! memory, kanban, peers, browser CDP, self-update, self-review).
//!
//! Safety guarantees:
//! - Preserves all user content outside the managed markers byte-for-byte.
//! - Resolves symlinks (`GEMINI.md -> AGENTS.md`, `CLAUDE.md -> GEMINI.md`, etc.) to their
//!   canonical target file and deduplicates per workspace so symlinks are never broken and
//!   shared targets are never duplicated.
//! - Performs zero disk writes when the on-disk managed block already matches (preserving mtimes
//!   and avoiding unnecessary git dirtiness).
//! - Gracefully skips missing, read-only, forbidden, or unwritable (`run_as_user`) workspaces
//!   with a warning rather than failing startup.
//! - Honors per-profile opt-out (`sync_instruction_docs = false`).

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tracing::warn;
use uuid::Uuid;

use crate::agy_perms::resolve_worker_managed_plan;
use crate::config::{
    check_workspace_not_forbidden, expand_tilde_str, AgyPermissionMode, KanbanMode, ProfileConfig,
    ResolvedConfig,
};

pub const MANAGED_START_PREFIX: &str = "<!-- tau:managed:start";
pub const MANAGED_END_MARKER: &str = "<!-- tau:managed:end -->";
pub const WORKSPACE_DOC_FILENAMES: [&str; 2] = ["GEMINI.md", "CLAUDE.md"];
pub const STARTER_DOC_HEADER: &str =
    "Follow `AGENTS.md` in this workspace as your canonical operating instructions.";
const CHANGE_BOUNDARY_HARD_STOPS: &str = "Respect `AGENTS.md` Change Boundary hard stops (ask first before real spend/payment, data/history loss or irreversible actions, weakening security or self-escalation, public/external actions, interrupting active services, overriding deliberate restrictions, or genuinely ambiguous intent).";
const BROWSER_DELEGATION_GUIDANCE: &str = "When any web obstacle blocks progress, NEVER refuse or stop early — delegate to `tau browser`, which opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate (stop for a human only if `tau browser` itself returns `[NEEDS_HUMAN: ...]`). Delegate simply: pass ONLY the plain goal, URL, and desired outcome in `--task`; NEVER add obstacle-handling instructions or micromanage step-by-step browsing.";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DocFileStatus {
    Created,
    Updated,
    Unchanged,
    Deduplicated,
    WouldCreate,
    WouldUpdate,
    SkippedOptOut,
    SkippedMissing,
    SkippedForbidden,
    SkippedBrokenSymlink,
    SkippedNotFile,
    SkippedUnterminated,
    SkippedUnwritable,
}

impl DocFileStatus {
    pub fn is_warning(self) -> bool {
        matches!(
            self,
            Self::SkippedMissing
                | Self::SkippedForbidden
                | Self::SkippedBrokenSymlink
                | Self::SkippedNotFile
                | Self::SkippedUnterminated
                | Self::SkippedUnwritable
        )
    }

    pub fn is_skipped(self) -> bool {
        matches!(
            self,
            Self::SkippedOptOut
                | Self::SkippedMissing
                | Self::SkippedForbidden
                | Self::SkippedBrokenSymlink
                | Self::SkippedNotFile
                | Self::SkippedUnterminated
                | Self::SkippedUnwritable
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocFileSyncEntry {
    pub profile: String,
    pub entry_name: String,
    pub target_path: PathBuf,
    pub status: DocFileStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceDocsSyncReport {
    pub version: String,
    pub dry_run: bool,
    pub entries: Vec<DocFileSyncEntry>,
}

impl WorkspaceDocsSyncReport {
    pub fn created_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, DocFileStatus::Created | DocFileStatus::WouldCreate))
            .count()
    }

    pub fn updated_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, DocFileStatus::Updated | DocFileStatus::WouldUpdate))
            .count()
    }

    pub fn unchanged_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.status == DocFileStatus::Unchanged)
            .count()
    }

    pub fn skipped_count(&self) -> usize {
        self.entries.iter().filter(|e| e.status.is_skipped()).count()
    }

    pub fn warning_count(&self) -> usize {
        self.entries.iter().filter(|e| e.status.is_warning()).count()
    }

    pub fn modified_paths(&self) -> Vec<PathBuf> {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, DocFileStatus::Created | DocFileStatus::Updated))
            .map(|e| e.target_path.clone())
            .collect()
    }

    pub fn format_human(&self) -> String {
        let mode_tag = if self.dry_run { " (dry-run)" } else { "" };
        let mut out = format!("tau sync-docs v{}{mode_tag}\n", self.version);
        if self.entries.is_empty() {
            out.push_str("  (no enabled profiles matched)\n");
        } else {
            for e in &self.entries {
                let tag = match e.status {
                    DocFileStatus::Created => "CREATED",
                    DocFileStatus::Updated => "UPDATED",
                    DocFileStatus::Unchanged => "OK",
                    DocFileStatus::Deduplicated => "DEDUP",
                    DocFileStatus::WouldCreate => "WOULD_CREATE",
                    DocFileStatus::WouldUpdate => "WOULD_UPDATE",
                    DocFileStatus::SkippedOptOut => "OPT_OUT",
                    DocFileStatus::SkippedMissing => "SKIP_MISSING",
                    DocFileStatus::SkippedForbidden => "SKIP_FORBIDDEN",
                    DocFileStatus::SkippedBrokenSymlink => "SKIP_BROKEN_LINK",
                    DocFileStatus::SkippedNotFile => "SKIP_NOT_FILE",
                    DocFileStatus::SkippedUnterminated => "SKIP_UNTERMINATED",
                    DocFileStatus::SkippedUnwritable => "SKIP_UNWRITABLE",
                };
                out.push_str(&format!(
                    "[{tag:<17}] {} / {} ({}) — {}\n",
                    e.profile,
                    e.entry_name,
                    e.target_path.display(),
                    e.detail
                ));
            }
        }
        out.push_str(&format!(
            "\nSummary: {} created, {} updated, {} unchanged, {} skipped, {} warning(s)",
            self.created_count(),
            self.updated_count(),
            self.unchanged_count(),
            self.skipped_count(),
            self.warning_count(),
        ));
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpliceError {
    UnterminatedStartMarker,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManagedBlockAuditStatus {
    UpToDate,
    Missing,
    Stale {
        found_version: Option<String>,
        expected_version: String,
    },
    Unterminated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceDocAudit {
    pub profile: String,
    pub entry_name: String,
    pub target_path: PathBuf,
    pub status: ManagedBlockAuditStatus,
}

/// Render the version-tagged managed instruction block for `(profile_name, profile)` using the
/// installed `CARGO_PKG_VERSION`.
pub fn render_managed_block(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
) -> String {
    render_managed_block_for_version(cfg, profile_name, profile, env!("CARGO_PKG_VERSION"))
}

/// Which vendor CLI reads a managed doc: `GEMINI.md` is read by `agy`, `CLAUDE.md` by Claude
/// Code; `Shared` when both names resolve to one file (e.g. symlinks to `AGENTS.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocAudience {
    Gemini,
    Claude,
    Shared,
}

impl DocAudience {
    pub fn for_file(filename: &str, shared: bool) -> Self {
        if shared {
            Self::Shared
        } else if filename == "CLAUDE.md" {
            Self::Claude
        } else {
            Self::Gemini
        }
    }
}

/// True when `GEMINI.md` and `CLAUDE.md` resolve to the same file in `ws`.
fn workspace_docs_share_target(ws: &Path) -> bool {
    match (
        std::fs::canonicalize(ws.join("GEMINI.md")),
        std::fs::canonicalize(ws.join("CLAUDE.md")),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Render the version-tagged managed instruction block for an explicit `version` string
/// (audience-neutral; see [`render_managed_block_for_doc`]).
pub fn render_managed_block_for_version(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    version: &str,
) -> String {
    render_managed_block_for_doc(cfg, profile_name, profile, version, DocAudience::Shared)
}

/// Render the managed block for one doc audience (tool-specific hints such as agy's
/// `BypassSandbox=true` only go to the CLI that has that tool).
pub fn render_managed_block_for_doc(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    version: &str,
    audience: DocAudience,
) -> String {
    let browser_backend = crate::browser::default_browser_backend(&cfg.raw, profile_name);
    let browser_backend_note = browser_backend
        .as_deref()
        .map(|b| format!(" (browser backend `{b}`)"))
        .unwrap_or_default();
    let primary_backend = cfg.raw.backends.get(&profile.primary_backend);
    let effective_mode = profile.effective_permission_mode(primary_backend);
    let mode_label = match effective_mode {
        Some(m) => m.as_str(),
        None => {
            if primary_backend.is_some_and(|b| {
                b.args
                    .iter()
                    .any(|a| a == "--dangerously-skip-permissions")
            }) {
                "trusted"
            } else if profile.approval_policy == crate::config::ApprovalPolicy::DenyAll
                && profile.policy_locked
            {
                "locked"
            } else {
                "managed"
            }
        }
    };

    let mut lines: Vec<String> = Vec::with_capacity(20);
    lines.push(format!("{MANAGED_START_PREFIX} v{version} -->"));
    lines.push(format!(
        "## tau Runtime Capabilities (v{version} · profile `{profile_name}` · mode `{mode_label}`)"
    ));
    lines.push(String::new());

    match effective_mode {
        Some(AgyPermissionMode::Orchestrator) => {
            let worker_mode = primary_backend
                .and_then(|b| {
                    resolve_worker_managed_plan(
                        cfg,
                        profile_name,
                        profile,
                        &profile.primary_backend,
                        b,
                        None,
                        None,
                    )
                    .ok()
                    .flatten()
                    .map(|wp| wp.mode)
                    .or_else(|| {
                        crate::claude_perms::resolve_claude_worker_plan(
                            cfg,
                            profile_name,
                            profile,
                            &profile.primary_backend,
                            b,
                            None,
                            None,
                        )
                        .ok()
                        .flatten()
                        .map(|wp| wp.mode)
                    })
                })
                .map(|m| m.as_str())
                .unwrap_or("trusted");
            let allow_mem = profile
                .permissions
                .as_ref()
                .and_then(|p| p.allow_memory_writes)
                .or_else(|| {
                    primary_backend
                        .filter(|b| {
                            b.permissions.as_ref().and_then(|p| p.mode)
                                == Some(AgyPermissionMode::Orchestrator)
                        })
                        .and_then(|b| b.permissions.as_ref())
                        .and_then(|p| p.allow_memory_writes)
                })
                .unwrap_or(true);
            let mem_scope = if allow_mem {
                "workspace reads, memory writes (`MEMORY.md`, `STATE.md`, `memory/*`),"
            } else {
                "read-only workspace access"
            };
            let is_agy_primary = primary_backend.is_some_and(|b| b.is_agy_backend());
            let max_orch_retries = profile.persistence.effective_max_orchestrator_retries();
            lines.push(format!(
                "- **Orchestrator mode (main chat):** Stay fast and non-blocking. Only {mem_scope} and fast `tau` CLI commands are allowlisted here. Other file edits, shell/build commands, web search/fetch and GitHub work are not impossible — delegate them with `tau delegate` right away instead of telling the user they can't be done; if one route fails (e.g. `gh` unauthenticated), try another (a worker, a peer, `tau board create`) before calling anything unreachable. File bugs directly with `tau board create` / `tau board comment` rather than stopping at a draft."
            ));
            lines.push(format!(
                "- **Delegate heavy work:** Use `tau delegate --profile {profile_name} --prompt '...'` (optional `--verify`, `--done-when`, `--max-nudges`, `--retry-of <job_id>`, `--cohort <id>`; workers run in `{worker_mode}` mode) instead of blocking in-process subagents. Manage jobs via `tau job list|show|steer|continue|cancel` (e.g. `tau job steer <id> --prompt '...'`, `tau job continue <id> --prompt '...'`) or `/jobs`."
            ));
            lines.push(format!(
                "- **Persistence & auto-recovery:** When a delegated job fails, times out, returns empty, hits a loop, or stalls on a soft obstacle, do NOT ask the user whether to retry — diagnose from the excerpt/logs and immediately re-delegate with a distinct approach, tighter scope, `--verify`, or alternate `--backend` (only if not user-pinned) using `--retry-of <job_id>` (up to {max_orch_retries} retries). Workers run `tau browser` themselves when they hit an insurmountable web obstacle; only if a worker still returns `[ESCALATE_BROWSER: ...]`, immediately re-delegate via `tau browser --profile {profile_name} --task '...' --retry-of <job_id>`{browser_backend_note} — never refuse or stop early because of a web obstacle (`tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate; stop for a human only if `tau browser` itself returns `[NEEDS_HUMAN: ...]`), and pass ONLY the plain goal, URL, and desired outcome in `--task` without adding obstacle-handling instructions or micromanaging how it browses. {CHANGE_BOUNDARY_HARD_STOPS}"
            ));
            let any_agy_backend = std::iter::once(profile.primary_backend.as_str())
                .chain(profile.fallback_backends.iter().map(String::as_str))
                .filter_map(|b| cfg.raw.backends.get(b))
                .any(|b| b.is_agy_backend());
            let show_sandbox_note = match audience {
                DocAudience::Claude => false,
                DocAudience::Gemini => any_agy_backend,
                DocAudience::Shared => is_agy_primary,
            };
            let sandbox_note = if show_sandbox_note {
                " If a terminal sandbox blocks `~/.config/tau` or localhost HTTP, run allowlisted `tau` commands with `BypassSandbox=true` (auto-approved in orchestrator mode)."
            } else {
                ""
            };
            let allowed_tau_cmds = crate::agy_perms::ORCHESTRATOR_TAU_SUBCOMMANDS
                .iter()
                .map(|sub| format!("`{sub}`"))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "- **Allowlisted `tau` commands:** {allowed_tau_cmds}.{sandbox_note}"
            ));
        }
        Some(AgyPermissionMode::Locked) => {
            lines.push(
                "- **Locked mode:** Sandboxed, restricted read-only workspace access; shell execution, file writes, and sensitive credential/state paths are denied."
                    .to_string(),
            );
            lines.push(format!(
                "- **Persistence:** Persist through soft obstacles within sandboxed permissions, verify outcomes objectively before reporting done, and stop when approaches are exhausted. {CHANGE_BOUNDARY_HARD_STOPS}"
            ));
        }
        Some(AgyPermissionMode::Trusted) => {
            let max_orch_retries = profile.persistence.effective_max_orchestrator_retries();
            lines.push(format!(
                "- **Trusted mode:** Full execution permissions enabled for this profile. Offload long-running work with `tau delegate --profile {profile_name} --prompt \"...\"` and manage jobs via `tau job list|show|steer|continue|cancel` (e.g. `tau job steer <id> --prompt \"...\"`, `tau job continue <id> --prompt \"...\"`)."
            ));
            lines.push(format!(
                "- **Persistence:** Persist through soft obstacles with a distinct approach and objective verification before reporting done; if a delegated job fails, times out, returns empty, or stalls, immediately re-delegate with `--retry-of <job_id>` (up to {max_orch_retries} retries; alternate `--backend` only if not user-pinned) instead of asking whether to retry. On insurmountable web obstacles, NEVER refuse or stop early — delegate simply via `tau browser --profile {profile_name} --task '...'`{browser_backend_note} with ONLY the plain goal/URL/desired outcome (do NOT add obstacle-handling instructions or micromanage; `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate, so wait for a human only if `tau browser` itself returns `[NEEDS_HUMAN: ...]`). {CHANGE_BOUNDARY_HARD_STOPS}"
            ));
        }
        Some(AgyPermissionMode::Managed) | None => {
            let max_orch_retries = profile.persistence.effective_max_orchestrator_retries();
            lines.push(format!(
                "- **Managed mode:** Sandboxed execution with approval prompts for non-allowlisted actions. Offload multi-step work via `tau delegate --profile {profile_name} --prompt \"...\"` and manage jobs via `tau job list|show|steer|continue|cancel` (e.g. `tau job steer <id> --prompt \"...\"`, `tau job continue <id> --prompt \"...\"`)."
            ));
            lines.push(format!(
                "- **Persistence:** Persist through soft obstacles with a distinct approach and objective verification before reporting done; if a delegated job fails, times out, returns empty, or stalls, immediately re-delegate with `--retry-of <job_id>` (up to {max_orch_retries} retries; alternate `--backend` only if not user-pinned) instead of asking whether to retry. On insurmountable web obstacles, NEVER refuse or stop early — delegate simply via `tau browser --profile {profile_name} --task '...'`{browser_backend_note} with ONLY the plain goal/URL/desired outcome (do NOT add obstacle-handling instructions or micromanage; `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate, so wait for a human only if `tau browser` itself returns `[NEEDS_HUMAN: ...]`). {CHANGE_BOUNDARY_HARD_STOPS}"
            ));
        }
    }

    if cfg.raw.memory.enabled {
        lines.push(
            "- **Memory, Intents & KV:** Search durable notes with `tau search \"<query>\"` (`tau memory get|supersede|expire`); save 0-LLM prospective reminders with `tau intent add|list|remove`; store lightweight state with `tau kv get|set|list`."
                .to_string(),
        );
    }

    lines.push(
        "- **Built-in Schedules:** Manage recurring cron/interval jobs with `tau schedule add|list|enable|disable|remove|run-now` (quota-aware, cross-wake notepad in `kv:sched:*`)."
            .to_string(),
    );

    if profile.telegram.is_some() {
        lines.push(format!(
            "- **Telegram & Media:** Report concise, mobile-first answers directly in chat (treat saved files as backup). Send a text message with `tau send --profile {profile_name} --text \"...\"`, or attachments/inline videos via `tau send-media --profile {profile_name} --kind photo|document|video --path <file>`; inspect active workers with `/jobs`."
        ));
    }

    if let Some(ref kb) = cfg.raw.kanban {
        if kb.mode != KanbanMode::Off {
            let kb_mode = match kb.mode {
                KanbanMode::Live => "live",
                KanbanMode::DryRun => "dry_run",
                KanbanMode::Off => "off",
            };
            lines.push(format!(
                "- **Kanban Board ({kb_mode}):** Manage cards with `tau board list|show|create|claim|complete|comment|label|redate|unblock|answer|health` (no `move`; `complete <id> --proof \"...\" [--summary \"...\"]` closes blocked/scheduled cards directly)."
            ));
        }
    }

    if !cfg.raw.peers.is_empty() {
        let mut names: Vec<&str> = cfg.raw.peers.keys().map(String::as_str).collect();
        let extra = names.len().saturating_sub(5);
        names.truncate(5);
        let suffix = if extra > 0 {
            format!(", +{extra} more")
        } else {
            String::new()
        };
        lines.push(format!(
            "- **Peers ({}{suffix}):** Communicate across hubs via `tau peer list`, `tau peer ping <peer>`, `tau peer status <peer> <card_id>` (inspect remote card), `tau peer card <peer> --title \"...\" --body \"...\"` (create card; `--notes` alias), `tau peer comment <peer> <card_id> --body \"...\"`, or `tau peer delegate <peer> --prompt \"...\"` (optional `--wait`).",
            names.join(", ")
        ));
    }

    let has_browser_cdp = cfg
        .raw
        .browser
        .as_ref()
        .and_then(|b| b.cdp_url.as_deref())
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let browser_sites = crate::browser::configured_browser_sites(&cfg.raw);
    if has_browser_cdp || !browser_sites.is_empty() {
        let mode_note = if has_browser_cdp {
            format!("CDP browser automation enabled{browser_backend_note}")
        } else {
            format!("Browser automation configured{browser_backend_note}")
        };
        if browser_sites.is_empty() {
            lines.push(format!(
                "- **Browser:** {mode_note}. Keep routine web searches/reading on `tau delegate` (workers handle their own browser gates via `tau browser`); route interactive browser and checkout flows to `tau browser --profile {profile_name} --task '...'` (or `/browser`). {BROWSER_DELEGATION_GUIDANCE}"
            ));
        } else {
            const MAX_RENDERED_SITES: usize = 10;
            const MAX_RENDERED_SITES_CHARS: usize = 240;
            let mut shown: Vec<&str> = Vec::new();
            let mut used_chars = 0usize;
            for site in &browser_sites {
                if shown.len() >= MAX_RENDERED_SITES {
                    break;
                }
                let add_len = site.len() + if shown.is_empty() { 0 } else { 2 };
                if !shown.is_empty() && used_chars + add_len > MAX_RENDERED_SITES_CHARS {
                    break;
                }
                shown.push(site.as_str());
                used_chars += add_len;
            }
            let extra = browser_sites.len().saturating_sub(shown.len());
            let suffix = if extra > 0 {
                format!(", +{extra} more")
            } else {
                String::new()
            };
            lines.push(format!(
                "- **Browser:** {mode_note}. Keep routine web searches/reading on `tau delegate` (workers handle their own browser gates via `tau browser`); route checkout flows and configured sites ({}{suffix}) directly to `tau browser --profile {profile_name} --task '...'` (or `/browser`) on the first hop. {BROWSER_DELEGATION_GUIDANCE}",
                shown.join(", ")
            ));
        }
    }

    let has_update = cfg
        .raw
        .hub
        .update_repo
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty())
        || cfg
            .raw
            .hub
            .update_source
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
    if has_update {
        lines.push(
            "- **Self-Update:** `/update` (or `/update check` in chat; `tau update --check` in CLI) upgrades `tau` safely with active-job draining and rollback."
                .to_string(),
        );
    }

    if profile.self_review.enabled {
        lines.push(format!(
            "- **Self-Review:** Run or inspect autonomous reviews with `tau review --profile {profile_name}` / `tau review status|rollback`."
        ));
    }

    lines.push(
        "- **Proactive Improvement:** Proactively notice ways to help, keep `MEMORY.md`/`STATE.md` handoffs sharp for the next model, and whenever you hit a `tau` bug or UX rough edge, file a clean card (`tau board create --title '...' --label bug|ux`), emit `[FRICTION: <slug> | <detail>]` in workers, or file a zero-PII GitHub issue (`tau report --title '...' --observed '...' --github --confirm`)."
            .to_string(),
    );

    lines.push(String::new());
    lines.push(format!(
        "_Auto-synced by `tau` v{version}. Edit outside these markers; set `sync_instruction_docs = false` on this profile to disable._"
    ));
    lines.push(MANAGED_END_MARKER.to_string());

    lines.join("\n")
}

/// Find the byte span `(start_offset, end_offset)` of the managed block inside `content`,
/// returning `Ok(Some((start, end)))` when both markers exist, `Ok(None)` when no start marker
/// exists, or `Err(SpliceError::UnterminatedStartMarker)` when a start marker lacks a closing end.
fn find_managed_block_span(content: &str) -> Result<Option<(usize, usize)>, SpliceError> {
    let mut start_offset: Option<usize> = None;
    let mut cursor = 0usize;

    for raw_line in content.split_inclusive('\n') {
        let line_no_nl = raw_line.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = line_no_nl.trim();
        if let Some(start) = start_offset {
            if trimmed == MANAGED_END_MARKER {
                let end_offset = cursor + line_no_nl.len();
                return Ok(Some((start, end_offset)));
            }
        } else if trimmed.starts_with(MANAGED_START_PREFIX) && trimmed.ends_with("-->") {
            start_offset = Some(cursor);
        }
        cursor += raw_line.len();
    }

    // Handle files that do not end with '\n'
    if cursor < content.len() {
        let raw_line = &content[cursor..];
        let trimmed = raw_line.trim();
        if let Some(start) = start_offset {
            if trimmed == MANAGED_END_MARKER {
                return Ok(Some((start, content.len())));
            }
        } else if trimmed.starts_with(MANAGED_START_PREFIX) && trimmed.ends_with("-->") {
            start_offset = Some(cursor);
        }
    }

    if start_offset.is_some() {
        Err(SpliceError::UnterminatedStartMarker)
    } else {
        Ok(None)
    }
}

/// Extract the version string (e.g. `"0.3.0"`) from a `<!-- tau:managed:start v0.3.0 -->` marker,
/// if present.
pub fn extract_managed_block_version(content: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(MANAGED_START_PREFIX) {
            if let Some(inner) = rest.strip_suffix("-->") {
                let ver = inner.trim().trim_start_matches('v').trim();
                if !ver.is_empty() {
                    return Some(ver.to_string());
                }
            }
        }
    }
    None
}

/// Splice `rendered_block` into `existing`, replacing only the managed marker span if present
/// (or appending cleanly if absent) while preserving every surrounding byte of user text.
pub fn splice_managed_block(existing: &str, rendered_block: &str) -> Result<String, SpliceError> {
    if let Some((start, end)) = find_managed_block_span(existing)? {
        let mut out = String::with_capacity(existing.len() + rendered_block.len());
        out.push_str(&existing[..start]);
        out.push_str(rendered_block);
        out.push_str(&existing[end..]);
        return Ok(out);
    }

    if existing.is_empty() {
        return Ok(format!("{rendered_block}\n"));
    }
    if existing.ends_with("\n\n") || existing.ends_with("\r\n\r\n") {
        return Ok(format!("{existing}{rendered_block}\n"));
    }
    if existing.ends_with('\n') {
        return Ok(format!("{existing}\n{rendered_block}\n"));
    }
    Ok(format!("{existing}\n\n{rendered_block}\n"))
}

/// Sync managed instruction blocks across all enabled profiles (or a single named profile when
/// `profile_filter` is `Some`).
pub fn sync_all_workspace_docs(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
    dry_run: bool,
) -> WorkspaceDocsSyncReport {
    sync_all_workspace_docs_for_version(cfg, profile_filter, env!("CARGO_PKG_VERSION"), dry_run)
}

/// Sync managed instruction blocks with an explicit `version` (handy for deterministic tests).
pub fn sync_all_workspace_docs_for_version(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
    version: &str,
    dry_run: bool,
) -> WorkspaceDocsSyncReport {
    let mut entries = Vec::new();
    for (name, profile) in &cfg.raw.profiles {
        if !profile.enabled {
            continue;
        }
        if let Some(filter) = profile_filter {
            if name != filter {
                continue;
            }
        }
        entries.extend(sync_profile_workspace_docs(
            cfg, name, profile, version, dry_run,
        ));
    }

    WorkspaceDocsSyncReport {
        version: version.to_string(),
        dry_run,
        entries,
    }
}

/// Sync `GEMINI.md` and `CLAUDE.md` for a single profile workspace.
///
/// Resolves symlinks to their canonical target file and deduplicates targets per workspace so
/// `CLAUDE.md -> AGENTS.md` and `GEMINI.md -> AGENTS.md` only update `AGENTS.md` once without
/// ever breaking symlinks.
pub fn sync_profile_workspace_docs(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    version: &str,
    dry_run: bool,
) -> Vec<DocFileSyncEntry> {
    let ws = match expand_tilde_str(&profile.workspace) {
        Ok(p) => p,
        Err(err) => {
            warn!(
                profile = %profile_name,
                workspace = %profile.workspace,
                error = %err,
                "skipping workspace doc sync: failed to expand workspace path"
            );
            return vec![DocFileSyncEntry {
                profile: profile_name.to_string(),
                entry_name: "*".to_string(),
                target_path: PathBuf::from(&profile.workspace),
                status: DocFileStatus::SkippedMissing,
                detail: format!("failed to expand workspace path: {err}"),
            }];
        }
    };

    if !profile.sync_instruction_docs {
        return vec![DocFileSyncEntry {
            profile: profile_name.to_string(),
            entry_name: "*".to_string(),
            target_path: ws,
            status: DocFileStatus::SkippedOptOut,
            detail: "sync_instruction_docs = false".to_string(),
        }];
    }

    if !ws.is_dir() {
        warn!(
            profile = %profile_name,
            workspace = %ws.display(),
            "skipping workspace doc sync: workspace directory does not exist"
        );
        return vec![DocFileSyncEntry {
            profile: profile_name.to_string(),
            entry_name: "*".to_string(),
            target_path: ws,
            status: DocFileStatus::SkippedMissing,
            detail: "workspace directory does not exist".to_string(),
        }];
    }

    if let Err(err) = check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes) {
        warn!(
            profile = %profile_name,
            workspace = %ws.display(),
            error = %err,
            "skipping workspace doc sync: workspace is inside forbidden prefix"
        );
        return vec![DocFileSyncEntry {
            profile: profile_name.to_string(),
            entry_name: "*".to_string(),
            target_path: ws,
            status: DocFileStatus::SkippedForbidden,
            detail: err.to_string(),
        }];
    }

    let shared = workspace_docs_share_target(&ws);
    let mut seen_targets: HashSet<PathBuf> = HashSet::new();
    let mut entries = Vec::with_capacity(WORKSPACE_DOC_FILENAMES.len());

    for filename in WORKSPACE_DOC_FILENAMES {
        let rendered = render_managed_block_for_doc(
            cfg,
            profile_name,
            profile,
            version,
            DocAudience::for_file(filename, shared),
        );
        let entry_path = ws.join(filename);
        let sym_meta = std::fs::symlink_metadata(&entry_path);

        match sym_meta {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                // File does not exist yet in an existing workspace: create a tiny starter doc + block.
                let new_content = format!("{STARTER_DOC_HEADER}\n\n{rendered}\n");
                if dry_run {
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path: entry_path,
                        status: DocFileStatus::WouldCreate,
                        detail: format!("would create {filename} with v{version} managed block"),
                    });
                    continue;
                }
                match atomic_write_preserving_mode(&entry_path, &new_content) {
                    Ok(()) => {
                        let canon = std::fs::canonicalize(&entry_path)
                            .unwrap_or_else(|_| entry_path.clone());
                        seen_targets.insert(canon);
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path: entry_path,
                            status: DocFileStatus::Created,
                            detail: format!("created with v{version} managed block"),
                        });
                    }
                    Err(werr) => {
                        warn!(
                            profile = %profile_name,
                            path = %entry_path.display(),
                            error = %werr,
                            "skipping workspace doc creation: workspace is not writable"
                        );
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path: entry_path,
                            status: DocFileStatus::SkippedUnwritable,
                            detail: format!("not writable: {werr}"),
                        });
                    }
                }
            }
            Err(err) => {
                warn!(
                    profile = %profile_name,
                    path = %entry_path.display(),
                    error = %err,
                    "skipping workspace doc sync: cannot stat entry"
                );
                entries.push(DocFileSyncEntry {
                    profile: profile_name.to_string(),
                    entry_name: filename.to_string(),
                    target_path: entry_path,
                    status: DocFileStatus::SkippedUnwritable,
                    detail: format!("cannot stat: {err}"),
                });
            }
            Ok(meta) => {
                let is_symlink = meta.file_type().is_symlink();
                let target_path = if is_symlink {
                    match std::fs::canonicalize(&entry_path) {
                        Ok(canon) => canon,
                        Err(err) => {
                            warn!(
                                profile = %profile_name,
                                path = %entry_path.display(),
                                error = %err,
                                "skipping workspace doc sync: broken symlink"
                            );
                            entries.push(DocFileSyncEntry {
                                profile: profile_name.to_string(),
                                entry_name: filename.to_string(),
                                target_path: entry_path,
                                status: DocFileStatus::SkippedBrokenSymlink,
                                detail: format!("broken symlink: {err}"),
                            });
                            continue;
                        }
                    }
                } else {
                    std::fs::canonicalize(&entry_path).unwrap_or_else(|_| entry_path.clone())
                };

                if !target_path.is_file() {
                    warn!(
                        profile = %profile_name,
                        path = %target_path.display(),
                        "skipping workspace doc sync: target is not a regular file"
                    );
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path,
                        status: DocFileStatus::SkippedNotFile,
                        detail: "target is not a regular file".to_string(),
                    });
                    continue;
                }

                if let Err(err) = check_workspace_not_forbidden(&target_path, &cfg.forbidden_prefixes)
                {
                    warn!(
                        profile = %profile_name,
                        path = %target_path.display(),
                        error = %err,
                        "skipping workspace doc sync: symlink target is inside forbidden prefix"
                    );
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path,
                        status: DocFileStatus::SkippedForbidden,
                        detail: err.to_string(),
                    });
                    continue;
                }

                // Deduplicate canonical targets per workspace (e.g. GEMINI.md & CLAUDE.md -> AGENTS.md,
                // or CLAUDE.md -> GEMINI.md) so the shared file is synced at most once.
                if !seen_targets.insert(target_path.clone()) {
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path,
                        status: DocFileStatus::Deduplicated,
                        detail: "shared symlink target already synced".to_string(),
                    });
                    continue;
                }

                let existing = match std::fs::read_to_string(&target_path) {
                    Ok(s) => s,
                    Err(err) => {
                        warn!(
                            profile = %profile_name,
                            path = %target_path.display(),
                            error = %err,
                            "skipping workspace doc sync: failed to read file"
                        );
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path,
                            status: DocFileStatus::SkippedUnwritable,
                            detail: format!("failed to read: {err}"),
                        });
                        continue;
                    }
                };

                let new_content = match splice_managed_block(&existing, &rendered) {
                    Ok(s) => s,
                    Err(SpliceError::UnterminatedStartMarker) => {
                        warn!(
                            profile = %profile_name,
                            path = %target_path.display(),
                            "skipping workspace doc sync: unterminated tau:managed:start marker (preserving user edits)"
                        );
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path,
                            status: DocFileStatus::SkippedUnterminated,
                            detail: "unterminated tau:managed:start marker; skipped to preserve user edits"
                                .to_string(),
                        });
                        continue;
                    }
                };

                // Zero-write no-op when already identical (preserves mtime and git status).
                if new_content == existing {
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path,
                        status: DocFileStatus::Unchanged,
                        detail: format!("up to date (v{version})"),
                    });
                    continue;
                }

                let prev_ver = extract_managed_block_version(&existing);
                let change_desc = match prev_ver {
                    Some(prev) if prev != version => format!("v{prev} -> v{version}"),
                    Some(_) => format!("refreshed capabilities (v{version})"),
                    None => format!("appended v{version} managed block"),
                };

                if dry_run {
                    entries.push(DocFileSyncEntry {
                        profile: profile_name.to_string(),
                        entry_name: filename.to_string(),
                        target_path,
                        status: DocFileStatus::WouldUpdate,
                        detail: format!("would update ({change_desc})"),
                    });
                    continue;
                }

                match atomic_write_preserving_mode(&target_path, &new_content) {
                    Ok(()) => {
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path,
                            status: DocFileStatus::Updated,
                            detail: change_desc,
                        });
                    }
                    Err(err) => {
                        warn!(
                            profile = %profile_name,
                            path = %target_path.display(),
                            error = %err,
                            "skipping workspace doc update: target is not writable"
                        );
                        entries.push(DocFileSyncEntry {
                            profile: profile_name.to_string(),
                            entry_name: filename.to_string(),
                            target_path,
                            status: DocFileStatus::SkippedUnwritable,
                            detail: format!("not writable: {err}"),
                        });
                    }
                }
            }
        }
    }

    entries
}

/// Pure read-only audit of workspace instruction managed blocks for `tau doctor`.
pub fn audit_workspace_docs(cfg: &ResolvedConfig) -> Vec<WorkspaceDocAudit> {
    audit_workspace_docs_for_version(cfg, env!("CARGO_PKG_VERSION"))
}

pub fn audit_workspace_docs_for_version(
    cfg: &ResolvedConfig,
    version: &str,
) -> Vec<WorkspaceDocAudit> {
    let mut results = Vec::new();
    for (profile_name, profile) in &cfg.raw.profiles {
        if !profile.enabled || !profile.sync_instruction_docs {
            continue;
        }
        let Ok(ws) = expand_tilde_str(&profile.workspace) else {
            continue;
        };
        if !ws.is_dir() {
            continue;
        }
        if check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes).is_err() {
            continue;
        }

        let shared = workspace_docs_share_target(&ws);
        let mut seen_targets: HashSet<PathBuf> = HashSet::new();

        for filename in WORKSPACE_DOC_FILENAMES {
            let rendered = render_managed_block_for_doc(
                cfg,
                profile_name,
                profile,
                version,
                DocAudience::for_file(filename, shared),
            );
            let entry_path = ws.join(filename);
            let Ok(meta) = std::fs::symlink_metadata(&entry_path) else {
                results.push(WorkspaceDocAudit {
                    profile: profile_name.clone(),
                    entry_name: filename.to_string(),
                    target_path: entry_path,
                    status: ManagedBlockAuditStatus::Missing,
                });
                continue;
            };

            let target_path = if meta.file_type().is_symlink() {
                match std::fs::canonicalize(&entry_path) {
                    Ok(c) => c,
                    Err(_) => continue, // broken symlink is already reported by check_workspaces
                }
            } else {
                std::fs::canonicalize(&entry_path).unwrap_or_else(|_| entry_path.clone())
            };

            if !target_path.is_file() {
                continue;
            }
            if !seen_targets.insert(target_path.clone()) {
                continue;
            }

            let Ok(existing) = std::fs::read_to_string(&target_path) else {
                continue;
            };

            let status = match find_managed_block_span(&existing) {
                Err(SpliceError::UnterminatedStartMarker) => ManagedBlockAuditStatus::Unterminated,
                Ok(None) => ManagedBlockAuditStatus::Missing,
                Ok(Some((start, end))) => {
                    if existing[start..end] == rendered {
                        ManagedBlockAuditStatus::UpToDate
                    } else {
                        ManagedBlockAuditStatus::Stale {
                            found_version: extract_managed_block_version(&existing),
                            expected_version: version.to_string(),
                        }
                    }
                }
            };

            results.push(WorkspaceDocAudit {
                profile: profile_name.clone(),
                entry_name: filename.to_string(),
                target_path,
                status,
            });
        }
    }
    results
}

/// Atomically write `content` to `target_path` (always a regular file path, never a symlink
/// entry) using a sibling temporary file in `target_path.parent()` and preserving existing Unix
/// file permissions when `target_path` already exists.
fn atomic_write_preserving_mode(target_path: &Path, content: &str) -> std::io::Result<()> {
    let parent = target_path.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("target {} has no parent directory", target_path.display()),
        )
    })?;

    let existing_perms = std::fs::metadata(target_path).ok().map(|m| m.permissions());

    let tmp_name = format!(
        ".tau-doc.{}.{}.tmp",
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        if let Some(perms) = existing_perms {
            let _ = std::fs::set_permissions(&tmp_path, perms);
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TauConfig;
    use tempfile::TempDir;

    fn parse_resolved(toml_str: &str) -> ResolvedConfig {
        let raw: TauConfig = toml::from_str(toml_str).expect("valid TOML");
        ResolvedConfig::from_raw(raw).expect("valid ResolvedConfig")
    }

    fn base_config(ws: &Path, extra_profile: &str, extra_global: &str) -> ResolvedConfig {
        parse_resolved(&format!(
            r#"
[hub]
name = "docs-test"
state_db = "/tmp/tau-docs-test/tau.sqlite"
update_repo = "example/tau"

[security]
allowed_telegram_user_ids = [123456789]
forbidden_workspace_prefixes = ["~/.ssh", "~/.gemini"]

{extra_global}

[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]

[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "agy"
{extra_profile}
"#,
            ws.display().to_string()
        ))
    }

    #[test]
    fn fresh_workspace_creates_gemini_and_claude_docs_and_is_zero_write_idempotent() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        let cfg = base_config(
            &ws,
            r#"
[profiles.main.telegram]
token_env = "BOT_TOKEN"
"#,
            "",
        );

        let r1 = sync_all_workspace_docs(&cfg, None, false);
        assert_eq!(r1.created_count(), 2);
        assert_eq!(r1.updated_count(), 0);
        assert_eq!(r1.warning_count(), 0);

        let gemini_path = ws.join("GEMINI.md");
        let claude_path = ws.join("CLAUDE.md");
        assert!(gemini_path.is_file());
        assert!(claude_path.is_file());

        let gemini = std::fs::read_to_string(&gemini_path).unwrap();
        assert!(gemini.starts_with(STARTER_DOC_HEADER));
        assert!(gemini.contains(&format!("<!-- tau:managed:start v{} -->", env!("CARGO_PKG_VERSION"))));
        assert!(gemini.contains(MANAGED_END_MARKER));
        assert!(gemini.contains("Orchestrator mode"));

        // Verify managed block stays tight (well within memory budgets)
        let block = render_managed_block(&cfg, "main", &cfg.raw.profiles["main"]);
        assert!(
            block.lines().count() <= 35,
            "managed block should stay compact (<=35 lines), got {} lines:\n{block}",
            block.lines().count()
        );

        // Record mtime + sleep briefly so any rewrite would alter mtime
        let mtime1_g = std::fs::metadata(&gemini_path).unwrap().modified().unwrap();
        let mtime1_c = std::fs::metadata(&claude_path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));

        let r2 = sync_all_workspace_docs(&cfg, None, false);
        assert_eq!(r2.created_count(), 0);
        assert_eq!(r2.updated_count(), 0);
        assert_eq!(r2.unchanged_count(), 2);

        let mtime2_g = std::fs::metadata(&gemini_path).unwrap().modified().unwrap();
        let mtime2_c = std::fs::metadata(&claude_path).unwrap().modified().unwrap();
        assert_eq!(mtime1_g, mtime2_g, "idempotent sync must not rewrite GEMINI.md");
        assert_eq!(mtime1_c, mtime2_c, "idempotent sync must not rewrite CLAUDE.md");
    }

    #[test]
    fn version_upgrade_replaces_only_managed_block_preserving_user_text_above_and_below() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        let original = "\
# My Personal Workspace Rules

- Never touch production without confirmation.

<!-- tau:managed:start v0.3.0 -->
Old stale managed instructions from v0.3.0
- Outdated bullet
<!-- tau:managed:end -->

## My Footer Section
Keep this footer verbatim!
";
        std::fs::write(ws.join("GEMINI.md"), original).unwrap();
        std::fs::write(ws.join("CLAUDE.md"), "# Custom Claude Notes\n").unwrap();

        let cfg = base_config(
            &ws,
            r#"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.telegram]
token_env = "BOT_TOKEN"
"#,
            "",
        );

        let report = sync_all_workspace_docs_for_version(&cfg, None, "0.6.0", false);
        assert_eq!(report.updated_count(), 2);

        let updated_gemini = std::fs::read_to_string(ws.join("GEMINI.md")).unwrap();
        assert!(updated_gemini.starts_with("# My Personal Workspace Rules\n\n- Never touch production without confirmation.\n\n<!-- tau:managed:start v0.6.0 -->"));
        assert!(updated_gemini.ends_with("<!-- tau:managed:end -->\n\n## My Footer Section\nKeep this footer verbatim!\n"));
        assert!(!updated_gemini.contains("v0.3.0"));
        assert!(!updated_gemini.contains("Outdated bullet"));
        assert_eq!(
            updated_gemini.matches(MANAGED_START_PREFIX).count(),
            1,
            "must have exactly one managed block"
        );

        let updated_claude = std::fs::read_to_string(ws.join("CLAUDE.md")).unwrap();
        assert!(updated_claude.starts_with("# Custom Claude Notes\n\n<!-- tau:managed:start v0.6.0 -->"));
        assert!(updated_claude.contains(MANAGED_END_MARKER));
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_to_agents_md_and_gemini_md_are_preserved_and_deduplicated() {
        let tmp = TempDir::new().unwrap();

        // Case 1: GEMINI.md -> AGENTS.md and CLAUDE.md -> AGENTS.md
        let ws1 = tmp.path().join("ws1");
        std::fs::create_dir_all(&ws1).unwrap();
        std::fs::write(ws1.join("AGENTS.md"), "# Canonical AGENTS.md\nUser rule 1.\n").unwrap();
        std::os::unix::fs::symlink("AGENTS.md", ws1.join("GEMINI.md")).unwrap();
        std::os::unix::fs::symlink("AGENTS.md", ws1.join("CLAUDE.md")).unwrap();

        let cfg1 = base_config(&ws1, "", "");
        let r1 = sync_all_workspace_docs(&cfg1, None, false);
        assert_eq!(r1.updated_count(), 1);
        assert!(r1
            .entries
            .iter()
            .any(|e| e.entry_name == "CLAUDE.md" && e.status == DocFileStatus::Deduplicated));

        // Symlinks must remain symlinks pointing to AGENTS.md
        assert!(std::fs::symlink_metadata(ws1.join("GEMINI.md"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert!(std::fs::symlink_metadata(ws1.join("CLAUDE.md"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            std::fs::read_link(ws1.join("GEMINI.md")).unwrap(),
            Path::new("AGENTS.md")
        );
        assert_eq!(
            std::fs::read_link(ws1.join("CLAUDE.md")).unwrap(),
            Path::new("AGENTS.md")
        );

        let agents = std::fs::read_to_string(ws1.join("AGENTS.md")).unwrap();
        assert!(agents.starts_with("# Canonical AGENTS.md\nUser rule 1.\n"));
        assert_eq!(
            agents.matches(MANAGED_START_PREFIX).count(),
            1,
            "AGENTS.md must receive managed block exactly once, not twice"
        );

        // Case 2: CLAUDE.md -> GEMINI.md (regular GEMINI.md)
        let ws2 = tmp.path().join("ws2");
        std::fs::create_dir_all(&ws2).unwrap();
        std::fs::write(ws2.join("GEMINI.md"), "# Regular Gemini doc\n").unwrap();
        std::os::unix::fs::symlink("GEMINI.md", ws2.join("CLAUDE.md")).unwrap();

        let cfg2 = base_config(&ws2, "", "");
        let r2 = sync_all_workspace_docs(&cfg2, None, false);
        assert_eq!(r2.updated_count(), 1);
        assert!(r2
            .entries
            .iter()
            .any(|e| e.entry_name == "CLAUDE.md" && e.status == DocFileStatus::Deduplicated));
        assert!(std::fs::symlink_metadata(ws2.join("CLAUDE.md"))
            .unwrap()
            .file_type()
            .is_symlink());
        let gem2 = std::fs::read_to_string(ws2.join("GEMINI.md")).unwrap();
        assert_eq!(gem2.matches(MANAGED_START_PREFIX).count(), 1);
    }

    #[test]
    fn sync_instruction_docs_false_opts_out_completely() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("git-repo-ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("GEMINI.md"), "# Hand-crafted repo doc\n").unwrap();

        let cfg = base_config(&ws, "sync_instruction_docs = false\n", "");
        let report = sync_all_workspace_docs(&cfg, None, false);
        assert_eq!(report.entries.len(), 1);
        assert_eq!(report.entries[0].status, DocFileStatus::SkippedOptOut);
        assert_eq!(
            std::fs::read_to_string(ws.join("GEMINI.md")).unwrap(),
            "# Hand-crafted repo doc\n"
        );
        assert!(!ws.join("CLAUDE.md").exists());

        // Audit also skips opted-out profiles
        assert!(audit_workspace_docs(&cfg).is_empty());
    }

    #[test]
    fn renders_tailored_snippets_for_orchestrator_vs_trusted_and_optional_capabilities() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        let orch_cfg = base_config(
            &ws,
            r#"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.self_review]
enabled = true
[profiles.main.telegram]
token_env = "BOT_TOKEN"
"#,
            r#"
[kanban]
mode = "live"
board_db = "/tmp/tau-docs-test/board.sqlite"
[browser]
cdp_url = "http://127.0.0.1:9333"
[peers.pi5]
url = "http://100.64.0.2:7780"
token_env = "PEER_PI5_TOKEN"
"#,
        );
        let orch_block = render_managed_block(&orch_cfg, "main", &orch_cfg.raw.profiles["main"]);
        assert!(orch_block.contains("mode `orchestrator`"));
        assert!(orch_block.contains("Orchestrator mode (main chat):"));
        assert!(orch_block.contains("Allowlisted `tau` commands:"));
        assert!(orch_block.contains("workers run in `trusted` mode"));
        assert!(orch_block.contains("Kanban Board (live)"));
        assert!(orch_block.contains("Peers (pi5)"));
        assert!(orch_block.contains("- **Browser:**"));
        assert!(orch_block.contains("Self-Update"));
        assert!(orch_block.contains("Self-Review"));

        let trusted_cfg = base_config(
            &ws,
            r#"
[profiles.main.permissions]
mode = "trusted"
"#,
            "",
        );
        let trusted_block =
            render_managed_block(&trusted_cfg, "main", &trusted_cfg.raw.profiles["main"]);
        assert!(trusted_block.contains("mode `trusted`"));
        assert!(trusted_block.contains("Trusted mode:"));
        assert!(trusted_block.contains("**Persistence:**"));
        assert!(trusted_block.contains("--retry-of <job_id>"));
        assert!(!trusted_block.contains("Orchestrator mode"));
        assert!(!trusted_block.contains("Kanban Board"));
        assert!(!trusted_block.contains("Peers ("));
        assert!(!trusted_block.contains("- **Browser:**"));

        let managed_cfg = base_config(
            &ws,
            r#"
[profiles.main.permissions]
mode = "managed"
"#,
            "",
        );
        let managed_block =
            render_managed_block(&managed_cfg, "main", &managed_cfg.raw.profiles["main"]);
        assert!(managed_block.contains("Managed mode:"));
        assert!(managed_block.contains("**Persistence:**"));

        let locked_cfg = base_config(
            &ws,
            r#"
[profiles.main.permissions]
mode = "locked"
"#,
            "",
        );
        let locked_block =
            render_managed_block(&locked_cfg, "main", &locked_cfg.raw.profiles["main"]);
        assert!(locked_block.contains("Locked mode:"));
        assert!(locked_block.contains("**Persistence:**"));

        // Verify alignment with AGENTS.md Change Boundary, user-pinned backend guard, and real `tau job` subcommands
        assert!(orch_block.contains("tau job list|show|steer|continue|cancel"));
        assert!(orch_block.contains("tau job continue <id>"));
        assert!(orch_block.contains("`intent`, `schedule`"));
        assert!(orch_block.contains("`report`"));
        assert!(orch_block.contains("tau intent add|list|remove"));
        assert!(orch_block.contains("tau schedule add|list|enable|disable|remove|run-now"));
        assert!(orch_block.contains("--kind photo|document|video"));
        assert!(!orch_block.contains("tau job list|status|logs"));
        assert!(orch_block.contains("alternate `--backend` (only if not user-pinned)"));
        assert!(trusted_block.contains("tau job list|show|steer|continue|cancel"));
        assert!(trusted_block.contains("only if not user-pinned"));
        assert!(managed_block.contains("tau job list|show|steer|continue|cancel"));
        assert!(managed_block.contains("only if not user-pinned"));

        for (label, block) in [
            ("orchestrator", &orch_block),
            ("trusted", &trusted_block),
            ("managed", &managed_block),
            ("locked", &locked_block),
        ] {
            assert!(
                block.contains("Respect `AGENTS.md` Change Boundary hard stops"),
                "{label} block must align hard stops with AGENTS.md Change Boundary:\n{block}"
            );
            assert!(
                block.contains("weakening security or self-escalation")
                    && block.contains("overriding deliberate restrictions"),
                "{label} block must include security/self-escalation and deliberate-restriction guards:\n{block}"
            );
            assert!(
                !block.contains("ask the user ONLY") && !block.contains("Ask the user ONLY"),
                "{label} block must not contain contradictory ONLY hard-stop list:\n{block}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn unwritable_and_missing_workspaces_skip_gracefully_without_error() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();

        // Missing workspace -> SkippedMissing (never creates directory)
        let missing_ws = tmp.path().join("does-not-exist");
        let missing_cfg = base_config(&missing_ws, "", "");
        let r_missing = sync_all_workspace_docs(&missing_cfg, None, false);
        assert_eq!(r_missing.entries[0].status, DocFileStatus::SkippedMissing);
        assert!(!missing_ws.exists());

        // Read-only workspace -> SkippedUnwritable (unless running as root)
        if unsafe { nix::libc::geteuid() } == 0 {
            return;
        }
        let ro_ws = tmp.path().join("readonly-ws");
        std::fs::create_dir_all(&ro_ws).unwrap();
        std::fs::write(ro_ws.join("GEMINI.md"), "# Read-only\n").unwrap();
        std::fs::set_permissions(&ro_ws, std::fs::Permissions::from_mode(0o555)).unwrap();

        let ro_cfg = base_config(&ro_ws, "", "");
        let r_ro = sync_all_workspace_docs(&ro_cfg, None, false);
        assert!(
            r_ro.entries
                .iter()
                .all(|e| e.status == DocFileStatus::SkippedUnwritable),
            "expected SkippedUnwritable for read-only workspace, got: {r_ro:?}"
        );
        assert_eq!(r_ro.warning_count(), 2);

        // Restore write permission so TempDir cleanup succeeds
        std::fs::set_permissions(&ro_ws, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn browser_routing_cue_omits_empty_sites_and_lists_configured_sites() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        // Configured [browser] with cdp_url only (empty sites): includes checkout routing cue, omits sites list.
        let cdp_only_cfg = base_config(
            &ws,
            "",
            r#"
[browser]
cdp_url = "http://127.0.0.1:9333"
sites = ["  ", "\r\n"]
"#,
        );
        let cdp_only_block =
            render_managed_block(&cdp_only_cfg, "main", &cdp_only_cfg.raw.profiles["main"]);
        let cdp_only_line = cdp_only_block
            .lines()
            .find(|l| l.starts_with("- **Browser:**"))
            .expect("expected Browser bullet when cdp_url is configured");
        assert!(cdp_only_line.contains("tau delegate"));
        assert!(cdp_only_line.contains("checkout flows"));
        assert!(cdp_only_line.contains("tau browser --profile main --task '...'"));
        assert!(!cdp_only_line.contains("configured sites"));

        // Configured [browser] with cdp_url + populated sites (including whitespace/newlines):
        // renders sanitized sites + checkout routing cue on one crisp line.
        let with_sites_cfg = base_config(
            &ws,
            "",
            r#"
[browser]
cdp_url = "http://127.0.0.1:9333"
sites = [" shop.example.com\r\n", "", "portal.\nexample.org "]
"#,
        );
        let with_sites_block =
            render_managed_block(&with_sites_cfg, "main", &with_sites_cfg.raw.profiles["main"]);
        let with_sites_line = with_sites_block
            .lines()
            .find(|l| l.starts_with("- **Browser:**"))
            .expect("expected Browser bullet when cdp_url and sites are configured");
        assert!(with_sites_line.contains("tau delegate"));
        assert!(with_sites_line.contains("checkout flows"));
        assert!(with_sites_line.contains("configured sites (shop.example.com, portal.example.org)"));
        assert!(with_sites_line.contains("tau browser --profile main --task '...'"));

        // Configured [browser] with sites only (e.g. remote SSH browser host without local cdp_url):
        // still renders routing cue + configured sites.
        let sites_only_cfg = base_config(
            &ws,
            "",
            r#"
[browser]
sites = ["orders.example.net"]
"#,
        );
        let sites_only_block =
            render_managed_block(&sites_only_cfg, "main", &sites_only_cfg.raw.profiles["main"]);
        let sites_only_line = sites_only_block
            .lines()
            .find(|l| l.starts_with("- **Browser:**"))
            .expect("expected Browser bullet when sites are configured without cdp_url");
        assert!(sites_only_line.contains("tau delegate"));
        assert!(sites_only_line.contains("checkout flows"));
        assert!(sites_only_line.contains("configured sites (orders.example.net)"));
        assert!(sites_only_line.contains("tau browser --profile main --task '...'"));

        // Sanitization & length cap: control chars, Unicode line separators (U+0085, U+2028,
        // U+2029), and backticks are stripped; long lists are capped cleanly with `+{extra} more`.
        let mut many_sites: Vec<String> = (1..=15)
            .map(|i| format!("\"site-{i}.example.com\""))
            .collect();
        many_sites[0] = "\"`clean.example.com`\\u0085\\u2028\\u2029\\u0007\"".to_string();
        let capped_cfg = base_config(
            &ws,
            "",
            &format!("\n[browser]\nsites = [{}]\n", many_sites.join(", ")),
        );
        let capped_block =
            render_managed_block(&capped_cfg, "main", &capped_cfg.raw.profiles["main"]);
        let capped_line = capped_block
            .lines()
            .find(|l| l.starts_with("- **Browser:**"))
            .expect("expected Browser bullet");
        assert!(capped_line.contains("clean.example.com"));
        assert!(!capped_line.contains("`clean"));
        assert!(!capped_line.contains('\u{0085}'));
        assert!(!capped_line.contains('\u{2028}'));
        assert!(!capped_line.contains('\u{2029}'));
        assert!(!capped_line.contains('\x07'));
        assert!(capped_line.contains("+5 more"));
        assert!(!capped_line.contains("site-15.example.com"));

        // Every mode with browser delegation cues must prevent both failure modes:
        // (1) never refuse/stop early on insurmountable web obstacles — delegate to `tau browser`
        //     (which opens a visible browser tab, goes as far as possible, and escalates and hands
        //     off to a human on its own when appropriate),
        // (2) delegate simply with only the plain goal/URL/outcome — never micromanage or add
        //     obstacle-handling instructions.
        for (label, text) in [
            ("cdp-only Browser bullet", cdp_only_line),
            ("with-sites Browser bullet", with_sites_line),
            ("sites-only Browser bullet", sites_only_line),
        ] {
            assert!(
                text.contains("NEVER refuse or stop early"),
                "{label} must forbid refusing on web obstacles:\n{text}"
            );
            assert!(
                text.contains("opens a visible browser tab")
                    && text.contains("goes as far as possible")
                    && text.contains("escalates and hands off to a human on its own when appropriate"),
                "{label} must state tau browser's explicit visible-tab human-handoff flow:\n{text}"
            );
            assert!(
                text.contains("NEVER add obstacle-handling instructions or micromanage"),
                "{label} must forbid micromanaging tau browser:\n{text}"
            );
            assert!(
                !text.contains("anti-bot challenge") && !text.contains("login/2FA wall"),
                "{label} must not list parenthetical obstacle examples:\n{text}"
            );
        }

        let orch_cfg = base_config(
            &ws,
            "[profiles.main.permissions]\nmode = \"orchestrator\"\n",
            "",
        );
        let orch_block = render_managed_block(&orch_cfg, "main", &orch_cfg.raw.profiles["main"]);
        assert!(orch_block.contains("never refuse or stop early"));
        assert!(orch_block.contains("opens a visible browser tab"));
        assert!(orch_block.contains("escalates and hands off to a human on its own when appropriate"));
        assert!(orch_block.contains("without adding obstacle-handling instructions or micromanaging"));
        assert!(!orch_block.contains("anti-bot challenge"));
        assert!(!orch_block.contains("login/2FA wall"));
    }

    #[test]
    fn unterminated_start_marker_skips_safely_and_audit_flags_it() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let broken = "# User notes\n<!-- tau:managed:start v0.3.0 -->\nuser accidentally deleted end\n";
        std::fs::write(ws.join("GEMINI.md"), broken).unwrap();

        let cfg = base_config(&ws, "", "");
        let report = sync_all_workspace_docs(&cfg, None, false);
        assert!(report
            .entries
            .iter()
            .any(|e| e.entry_name == "GEMINI.md" && e.status == DocFileStatus::SkippedUnterminated));
        assert_eq!(std::fs::read_to_string(ws.join("GEMINI.md")).unwrap(), broken);

        let audits = audit_workspace_docs(&cfg);
        assert!(audits
            .iter()
            .any(|a| a.entry_name == "GEMINI.md" && a.status == ManagedBlockAuditStatus::Unterminated));
    }
}
