//! Hermes-style 100% G1-compliant Auto-Self-Improvement, Workspace Learning Snapshots,
//! Telegram Emoji Badges, Pre-Review Rollback Snapshots, and `AGENTS.md` Rule Proposals.
//!
//! All prompts generated here are strictly plain factual user-voice task data and verified
//! against `crate::kanban::lint_prompt_is_compliant` (zero system-prompt injection, zero
//! tool-schema injection, zero direct LLM APIs).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, Notify};
use uuid::Uuid;

use crate::approval::escape_html;
use crate::config::{ProfileSelfReviewConfig, ReviewNotificationMode};
use crate::db::{
    unix_now, BackgroundJobRow, PendingRuleProposalRow, ReviewCountersRow, SelfReviewLedgerRow,
};
use crate::kanban::lint_prompt_is_compliant;
use crate::memory::RecentTurnRow;
use crate::telegram::InlineButton;

pub const SKILL_MD_SOFT_WARN_BYTES: usize = 8 * 1024;
pub const RULE_PROPOSAL_TTL_SECS: i64 = 7 * 86_400;
const MAX_SNAPSHOT_FILE_BYTES: u64 = 512 * 1024;
const EVERGREEN_MEMORY_FILES: &[&str] = &["MEMORY.md", "STATE.md", "USER.md", "LEARNINGS.md"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotFile {
    pub rel_path: String,
    pub sha256: String,
    pub content: String,
    pub bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct WorkspaceLearningSnapshot {
    pub memory_files: BTreeMap<String, SnapshotFile>,
    pub skill_files: BTreeMap<String, SnapshotFile>,
    pub proposal_files: BTreeMap<String, SnapshotFile>,
}

impl WorkspaceLearningSnapshot {
    /// Capture hashes & contents of workspace learning artifacts in <1ms:
    /// `MEMORY.md`, `STATE.md`, `USER.md`, `LEARNINGS.md`, `memory/*.md`,
    /// `.agents/skills/*/SKILL.md`, and `.tau-proposals/*.md`.
    pub fn capture(workspace: &Path) -> Self {
        let mut snap = Self::default();
        if !workspace.is_dir() {
            return snap;
        }

        // 1. Evergreen root memory files
        for name in EVERGREEN_MEMORY_FILES {
            let p = workspace.join(name);
            if let Some(sf) = read_snapshot_file(&p, name) {
                snap.memory_files.insert(sf.rel_path.clone(), sf);
            }
        }

        // 2. Daily logs in `memory/*.md` (excluding `memory-archive/`)
        let mem_dir = workspace.join("memory");
        if mem_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&mem_dir) {
                for ent in entries.flatten() {
                    let path = ent.path();
                    if is_markdown_file(&path) {
                        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                            let rel = format!("memory/{fname}");
                            if let Some(sf) = read_snapshot_file(&path, &rel) {
                                snap.memory_files.insert(sf.rel_path.clone(), sf);
                            }
                        }
                    }
                }
            }
        }

        // 3. Skills in `.agents/skills/*/SKILL.md`
        let skills_dir = workspace.join(".agents").join("skills");
        if skills_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&skills_dir) {
                for ent in entries.flatten() {
                    let dir_path = ent.path();
                    if dir_path.is_dir() {
                        let skill_md = dir_path.join("SKILL.md");
                        if skill_md.is_file() {
                            if let Some(dir_name) = dir_path.file_name().and_then(|s| s.to_str()) {
                                let rel = format!(".agents/skills/{dir_name}/SKILL.md");
                                if let Some(sf) = read_snapshot_file(&skill_md, &rel) {
                                    snap.skill_files.insert(sf.rel_path.clone(), sf);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Rule proposals in `.tau-proposals/*.md`
        let prop_dir = workspace.join(".tau-proposals");
        if prop_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&prop_dir) {
                for ent in entries.flatten() {
                    let path = ent.path();
                    if is_markdown_file(&path) {
                        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                            let rel = format!(".tau-proposals/{fname}");
                            if let Some(sf) = read_snapshot_file(&path, &rel) {
                                snap.proposal_files.insert(sf.rel_path.clone(), sf);
                            }
                        }
                    }
                }
            }
        }

        snap
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillFrontmatterCheck {
    pub valid: bool,
    pub name: Option<String>,
    pub description: Option<String>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceSkillSummary {
    pub dir_name: String,
    pub rel_path: String,
    pub name: String,
    pub description: String,
    pub bytes: usize,
    #[serde(default)]
    pub age_days: Option<u64>,
    pub check: SkillFrontmatterCheck,
}

/// Validate `SKILL.md` YAML frontmatter:
/// - Must open with `---` and close with `---`
/// - `name`: non-empty kebab-case (`[a-z0-9]+(-[a-z0-9]+)*`)
/// - `description`: non-empty
/// - Soft warning when file size >= 8 KiB
pub fn validate_skill_frontmatter(content: &str) -> SkillFrontmatterCheck {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;

    if content.len() >= SKILL_MD_SOFT_WARN_BYTES {
        warnings.push(format!(
            "SKILL.md is {} bytes (soft limit: {} bytes)",
            content.len(),
            SKILL_MD_SOFT_WARN_BYTES
        ));
    }

    let trimmed = content.trim_start_matches('\u{feff}');
    let mut lines = trimmed.lines();
    let first = lines.next().map(str::trim);
    if first != Some("---") {
        errors.push("missing opening YAML frontmatter delimiter '---'".to_string());
    } else {
        let mut closed = false;
        for line in lines {
            let t = line.trim();
            if t == "---" || t == "..." {
                closed = true;
                break;
            }
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = t.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = unquote_yaml_scalar(v.trim());
                match key.as_str() {
                    "name" => name = Some(val),
                    "description" => description = Some(val),
                    _ => {}
                }
            }
        }
        if !closed {
            errors.push("unterminated YAML frontmatter (missing closing '---')".to_string());
        }
    }

    match name.as_deref().map(str::trim) {
        Some(n) if !n.is_empty() => {
            if !is_kebab_case(n) {
                errors.push(format!(
                    "frontmatter 'name' must be lowercase kebab-case (got '{n}')"
                ));
            }
        }
        _ => errors.push("frontmatter missing non-empty 'name'".to_string()),
    }

    match description.as_deref().map(str::trim) {
        Some(d) if !d.is_empty() => {}
        _ => errors.push("frontmatter missing non-empty 'description'".to_string()),
    }

    SkillFrontmatterCheck {
        valid: errors.is_empty(),
        name,
        description,
        errors,
        warnings,
    }
}

pub fn list_workspace_skills(workspace: &Path) -> Vec<WorkspaceSkillSummary> {
    let snap = WorkspaceLearningSnapshot::capture(workspace);
    let mut out = Vec::new();
    for (rel, sf) in &snap.skill_files {
        let dir_name = skill_dir_name_from_rel(rel).unwrap_or("skill").to_string();
        let check = validate_skill_frontmatter(&sf.content);
        let name = check
            .name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| dir_name.clone());
        let description = check
            .description
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "(no description)".to_string());
        let age_days = std::fs::metadata(workspace.join(rel))
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .map(|d| d.as_secs() / 86_400);
        out.push(WorkspaceSkillSummary {
            dir_name,
            rel_path: rel.clone(),
            name,
            description,
            bytes: sf.bytes,
            age_days,
            check,
        });
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryFileChange {
    pub rel_path: String,
    pub created: bool,
    pub added_bullets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillFileChange {
    pub rel_path: String,
    pub skill_name: String,
    pub created: bool,
    pub patched_sections: Vec<String>,
    pub frontmatter: SkillFrontmatterCheck,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleProposalEdit {
    /// Replace an exact verbatim snippet in the target file with replacement text.
    Replace { find: String, replace: String },
    /// Insert clean rule content under a specific Markdown heading (e.g. `## Style & Guardrails`).
    AppendToSection { section: String, content: String },
    /// Append clean rule content to the target file (before any managed block).
    Append { content: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRuleProposal {
    pub rel_path: String,
    pub target_file: String,
    pub rationale: String,
    pub proposed_content: String,
    pub diff_preview: String,
    pub edit: RuleProposalEdit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearningDiffSummary {
    pub memory_changed: bool,
    pub skill_changed: bool,
    pub changed_files: Vec<String>,
    pub created_files: Vec<String>,
    pub memory_updates: Vec<MemoryFileChange>,
    pub skill_updates: Vec<SkillFileChange>,
    pub proposals: Vec<ParsedRuleProposal>,
    pub warnings: Vec<String>,
    pub badge_text: Option<String>,
}

/// Compare pre-turn and post-turn workspace learning snapshots and render Telegram emoji badges.
///
/// Returns `None` when nothing changed (zero spam!).
pub fn diff_learning_snapshots(
    before: &WorkspaceLearningSnapshot,
    after: &WorkspaceLearningSnapshot,
    mode: ReviewNotificationMode,
    is_review: bool,
) -> Option<LearningDiffSummary> {
    let mut memory_updates = Vec::new();
    let mut skill_updates = Vec::new();
    let mut proposals = Vec::new();
    let mut changed_files = Vec::new();
    let mut created_files = Vec::new();
    let mut warnings = Vec::new();

    for (rel, after_sf) in &after.memory_files {
        let prev = before.memory_files.get(rel);
        let changed = prev.map(|p| p.sha256 != after_sf.sha256).unwrap_or(true);
        if changed {
            let created = prev.is_none();
            let prev_content = prev.map(|p| p.content.as_str()).unwrap_or("");
            let added_bullets = extract_added_bullet_previews(prev_content, &after_sf.content, 3, 100);
            changed_files.push(rel.clone());
            if created {
                created_files.push(rel.clone());
            }
            memory_updates.push(MemoryFileChange {
                rel_path: rel.clone(),
                created,
                added_bullets,
            });
        }
    }

    for (rel, after_sf) in &after.skill_files {
        let prev = before.skill_files.get(rel);
        let changed = prev.map(|p| p.sha256 != after_sf.sha256).unwrap_or(true);
        if changed {
            let created = prev.is_none();
            let prev_content = prev.map(|p| p.content.as_str()).unwrap_or("");
            let frontmatter = validate_skill_frontmatter(&after_sf.content);
            let skill_name = frontmatter
                .name
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| skill_dir_name_from_rel(rel).map(str::to_string))
                .unwrap_or_else(|| "skill".to_string());
            let patched_sections = extract_patched_sections(prev_content, &after_sf.content);
            for err in &frontmatter.errors {
                warnings.push(format!("Skill '{skill_name}': {err}"));
            }
            for w in &frontmatter.warnings {
                warnings.push(format!("Skill '{skill_name}': {w}"));
            }
            changed_files.push(rel.clone());
            if created {
                created_files.push(rel.clone());
            }
            skill_updates.push(SkillFileChange {
                rel_path: rel.clone(),
                skill_name,
                created,
                patched_sections,
                frontmatter,
            });
        }
    }

    for (rel, after_sf) in &after.proposal_files {
        let prev = before.proposal_files.get(rel);
        let changed = prev.map(|p| p.sha256 != after_sf.sha256).unwrap_or(true);
        if changed {
            let created = prev.is_none();
            changed_files.push(rel.clone());
            if created {
                created_files.push(rel.clone());
            }
            proposals.push(parse_rule_proposal(rel, &after_sf.content));
        }
    }

    if memory_updates.is_empty() && skill_updates.is_empty() && proposals.is_empty() {
        return None;
    }

    let badge_text = format_learning_badge(
        &memory_updates,
        &skill_updates,
        &warnings,
        mode,
        is_review,
    );

    Some(LearningDiffSummary {
        memory_changed: !memory_updates.is_empty(),
        skill_changed: !skill_updates.is_empty(),
        changed_files,
        created_files,
        memory_updates,
        skill_updates,
        proposals,
        warnings,
        badge_text,
    })
}

fn format_learning_badge(
    memory_updates: &[MemoryFileChange],
    skill_updates: &[SkillFileChange],
    warnings: &[String],
    mode: ReviewNotificationMode,
    is_review: bool,
) -> Option<String> {
    if mode == ReviewNotificationMode::Off {
        return None;
    }
    if memory_updates.is_empty() && skill_updates.is_empty() {
        return None;
    }

    let prefix = if is_review {
        "💾 Self-improvement:"
    } else {
        "💾 Learned:"
    };

    let mut segments = Vec::new();
    for m in memory_updates {
        let verb = if m.created { "created" } else { "updated" };
        segments.push(format!("🧠 {} {verb}", m.rel_path));
    }
    for s in skill_updates {
        if s.created {
            segments.push(format!("✨ Skill '{}' created", s.skill_name));
        } else {
            segments.push(format!("📝 Skill '{}' improved", s.skill_name));
        }
    }

    let header = format!("{prefix} {}", segments.join(" · "));
    match mode {
        ReviewNotificationMode::Off => None,
        ReviewNotificationMode::Concise => {
            if warnings.is_empty() {
                Some(header)
            } else {
                Some(format!("{header} · ⚠️ {}", warnings[0]))
            }
        }
        ReviewNotificationMode::Verbose => {
            let mut lines = vec![header];
            for m in memory_updates {
                for bullet in &m.added_bullets {
                    lines.push(format!("  + {bullet}"));
                }
            }
            for s in skill_updates {
                if !s.patched_sections.is_empty() {
                    lines.push(format!(
                        "  • Skill '{}' sections: {}",
                        s.skill_name,
                        s.patched_sections.join(", ")
                    ));
                }
            }
            for w in warnings.iter().take(2) {
                lines.push(format!("  ⚠️ {w}"));
            }
            Some(lines.join("\n"))
        }
    }
}

/// Parse a `.tau-proposals/<id>.md` file into target, rationale, proposed content, edit, and preview.
pub fn parse_rule_proposal(rel_path: &str, content: &str) -> ParsedRuleProposal {
    let mut target_file = "AGENTS.md".to_string();
    let mut rationale = String::new();
    let mut section_hint: Option<String> = None;
    let mut body = content.trim().to_string();

    // Support optional YAML frontmatter (`target:`, `rationale:`, `section:`)
    let trimmed = content.trim_start_matches('\u{feff}');
    if let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            let after_fm = rest[end_idx + 4..]
                .trim_start_matches(['\r', '\n'])
                .trim();
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = unquote_yaml_scalar(v.trim());
                    match key.as_str() {
                        "target" | "target_file" if !val.is_empty() => target_file = val,
                        "rationale" | "reason" if !val.is_empty() => rationale = val,
                        "section" | "heading" if !val.is_empty() => section_hint = Some(val),
                        _ => {}
                    }
                }
            }
            body = after_fm.to_string();
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActiveSection {
        None,
        Rationale,
        Proposed,
        Find,
        Replace,
    }

    // Inspect top-level key/value lines and structured sections (`## Find` / `## Replace`,
    // `## Rationale`, `## Proposed`, etc.)
    let mut active = ActiveSection::None;
    let mut saw_proposed_section = false;
    let mut saw_find_section = false;
    let mut saw_replace_section = false;
    let mut rationale_section_lines = Vec::new();
    let mut proposed_lines = Vec::new();
    let mut find_lines = Vec::new();
    let mut replace_lines = Vec::new();
    let mut loose_body_lines = Vec::new();

    for line in body.lines() {
        let t = line.trim();
        let lower = t.to_ascii_lowercase();
        if active == ActiveSection::None {
            if let Some(rest) = lower.strip_prefix("target:") {
                let raw = line.split_once(':').map(|(_, v)| v.trim()).unwrap_or(rest);
                let clean = unquote_yaml_scalar(raw);
                if !clean.is_empty() {
                    target_file = clean;
                }
                continue;
            }
            if lower.starts_with("rationale:") {
                if let Some((_, v)) = line.split_once(':') {
                    let clean = unquote_yaml_scalar(v.trim());
                    if !clean.is_empty() && rationale.is_empty() {
                        rationale = clean;
                    }
                }
                continue;
            }
            if lower.starts_with("section:") || lower.starts_with("heading:") {
                if let Some((_, v)) = line.split_once(':') {
                    let clean = unquote_yaml_scalar(v.trim());
                    if !clean.is_empty() && section_hint.is_none() {
                        section_hint = Some(clean);
                    }
                }
                continue;
            }
        }
        if t.starts_with("## ") || t.starts_with("### ") {
            let heading = t.trim_start_matches('#').trim().to_ascii_lowercase();
            if heading.contains("rationale") || heading.contains("why") {
                active = ActiveSection::Rationale;
                continue;
            }
            if matches!(
                heading.as_str(),
                "find" | "old" | "before" | "target" | "current" | "existing" | "search"
            ) {
                active = ActiveSection::Find;
                saw_find_section = true;
                continue;
            }
            if matches!(
                heading.as_str(),
                "replace" | "replacement" | "new" | "after" | "with"
            ) {
                active = ActiveSection::Replace;
                saw_replace_section = true;
                continue;
            }
            if heading.contains("proposed")
                || heading.contains("rule")
                || heading.contains("addition")
                || heading.contains("diff")
                || heading.contains("change")
            {
                active = ActiveSection::Proposed;
                saw_proposed_section = true;
                continue;
            }
            if active == ActiveSection::Rationale {
                active = ActiveSection::None;
            }
        }
        match active {
            ActiveSection::Rationale => {
                if !t.is_empty() {
                    rationale_section_lines.push(t.to_string());
                }
            }
            ActiveSection::Find => find_lines.push(line.to_string()),
            ActiveSection::Replace => replace_lines.push(line.to_string()),
            ActiveSection::Proposed => proposed_lines.push(line.to_string()),
            ActiveSection::None => loose_body_lines.push(line.to_string()),
        }
    }

    if rationale.is_empty() && !rationale_section_lines.is_empty() {
        rationale = rationale_section_lines.join(" ");
    }

    let (edit, proposed_content, diff_preview) = if saw_find_section && saw_replace_section {
        let find = strip_outer_code_fence(&find_lines.join("\n"))
            .trim()
            .to_string();
        let replace = strip_outer_code_fence(&replace_lines.join("\n"))
            .trim()
            .to_string();
        let preview = build_replace_diff_preview(&find, &replace, 600);
        (
            RuleProposalEdit::Replace {
                find,
                replace: replace.clone(),
            },
            replace,
            preview,
        )
    } else {
        let raw_content = if saw_proposed_section {
            proposed_lines.join("\n")
        } else {
            loose_body_lines.join("\n")
        };
        if let Some((find, replace)) = parse_unified_diff_replacement(&raw_content) {
            let preview = build_replace_diff_preview(&find, &replace, 600);
            (
                RuleProposalEdit::Replace {
                    find,
                    replace: replace.clone(),
                },
                replace,
                preview,
            )
        } else {
            let clean = strip_outer_code_fence(&raw_content).trim().to_string();
            let preview = build_proposal_diff_preview(&clean, 600);
            let edit = match section_hint {
                Some(section) => RuleProposalEdit::AppendToSection {
                    section,
                    content: clean.clone(),
                },
                None => RuleProposalEdit::Append {
                    content: clean.clone(),
                },
            };
            (edit, clean, preview)
        }
    };

    if rationale.is_empty() {
        rationale = proposed_content
            .lines()
            .find(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
            .map(|l| truncate_chars(l.trim(), 120))
            .unwrap_or_else(|| "Proposed workspace instruction update".to_string());
    }

    let sanitized_target = sanitize_target_file(&target_file);

    ParsedRuleProposal {
        rel_path: rel_path.to_string(),
        target_file: sanitized_target,
        rationale: truncate_chars(&rationale, 240),
        proposed_content,
        diff_preview,
        edit,
    }
}

pub fn new_rule_proposal_token() -> String {
    Uuid::new_v4().simple().to_string()[..12].to_string()
}

pub fn rule_proposal_buttons(token: &str) -> Vec<InlineButton> {
    vec![
        InlineButton {
            text: "✅ Apply".to_string(),
            callback_data: format!("rule:{token}:apply"),
        },
        InlineButton {
            text: "🚫 Dismiss".to_string(),
            callback_data: format!("rule:{token}:dismiss"),
        },
    ]
}

pub fn decode_rule_callback_data(data: &str) -> Option<(&str, &str)> {
    let mut parts = data.split(':');
    if parts.next()? != "rule" {
        return None;
    }
    let token = parts.next()?;
    let action = parts.next()?;
    if parts.next().is_some() || token.is_empty() || !matches!(action, "apply" | "dismiss") {
        return None;
    }
    Some((token, action))
}

pub fn format_rule_proposal_card_html(row: &PendingRuleProposalRow) -> String {
    format!(
        "🛡️ <b>Proposed {} rule update</b>\n\
         <b>Rationale:</b> {}\n\n\
         <pre>{}</pre>",
        escape_html(&row.target_file),
        escape_html(&row.rationale),
        escape_html(&row.diff_preview),
    )
}

/// Apply an approved rule proposal cleanly to `<workspace>/<target_file>`.
/// Strictly confines writes inside `workspace`, rejects traversal paths and raw meta-instruction
/// prose (e.g. "Replace the first bullet..."), supports structured exact replacement and
/// section-scoped updates, and performs idempotent duplicate detection.
pub fn apply_rule_proposal_to_workspace(
    workspace: &Path,
    target_file: &str,
    proposal_path: &str,
    fallback_diff_preview: &str,
) -> Result<PathBuf> {
    let clean_target = sanitize_target_file(target_file);
    let target_path = workspace.join(&clean_target);
    if !is_safe_relative_path(Path::new(&clean_target)) {
        bail!("invalid rule proposal target path '{target_file}'");
    }

    let edit = {
        let p = Path::new(proposal_path);
        let full_prop = if p.is_absolute() {
            p.to_path_buf()
        } else {
            workspace.join(p)
        };
        if let Ok(raw) = std::fs::read_to_string(&full_prop) {
            let parsed = parse_rule_proposal(proposal_path, &raw);
            if !parsed.proposed_content.trim().is_empty() {
                parsed.edit
            } else {
                parse_fallback_diff_preview_edit(fallback_diff_preview)
            }
        } else {
            parse_fallback_diff_preview_edit(fallback_diff_preview)
        }
    };

    let existing = std::fs::read_to_string(&target_path).unwrap_or_default();
    let updated = apply_rule_edit_to_text(&existing, &clean_target, &edit)?;

    if updated == existing && target_path.is_file() {
        return Ok(target_path);
    }

    if let Some(parent) = target_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&target_path, updated)
        .with_context(|| format!("failed updating {}", target_path.display()))?;
    Ok(target_path)
}

fn parse_fallback_diff_preview_edit(preview: &str) -> RuleProposalEdit {
    if let Some((find, replace)) = parse_unified_diff_replacement(preview) {
        RuleProposalEdit::Replace { find, replace }
    } else {
        RuleProposalEdit::Append {
            content: strip_diff_prefixes(preview).trim().to_string(),
        }
    }
}

fn apply_rule_edit_to_text(
    existing: &str,
    target_label: &str,
    edit: &RuleProposalEdit,
) -> Result<String> {
    match edit {
        RuleProposalEdit::Replace { find, replace } => {
            let find = find.trim();
            let replace = replace.trim();
            if find.is_empty() || replace.is_empty() {
                bail!("rule proposal replacement requires non-empty Find and Replace sections");
            }
            if let Some(meta_line) = detect_meta_instruction_line(replace) {
                bail!(
                    "rule proposal contains meta-instruction prose ({meta_line:?}) instead of directly applicable rule text"
                );
            }
            if let Some(pos) = existing.find(find) {
                let mut out = String::with_capacity(existing.len() + replace.len());
                out.push_str(&existing[..pos]);
                out.push_str(replace);
                out.push_str(&existing[pos + find.len()..]);
                return Ok(out);
            }
            if let Some((start, end)) = find_trimmed_line_span(existing, find) {
                let mut out = String::with_capacity(existing.len() + replace.len());
                out.push_str(&existing[..start]);
                out.push_str(replace);
                out.push_str(&existing[end..]);
                return Ok(out);
            }
            if contains_normalized_block(existing, replace) {
                return Ok(existing.to_string());
            }
            bail!(
                "rule proposal Find snippet not found in '{target_label}'; refusing to append verbatim"
            );
        }
        RuleProposalEdit::AppendToSection { section, content } => {
            let content = content.trim();
            if content.is_empty() {
                bail!("rule proposal has empty content");
            }
            if let Some(meta_line) = detect_meta_instruction_line(content) {
                bail!(
                    "rule proposal contains meta-instruction prose ({meta_line:?}); use `## Find` / `## Replace` or plain rule lines"
                );
            }
            if contains_normalized_block(existing, content) {
                return Ok(existing.to_string());
            }
            Ok(insert_into_markdown_section(existing, section, content))
        }
        RuleProposalEdit::Append { content } => {
            let content = content.trim();
            if content.is_empty() {
                bail!("rule proposal has empty content");
            }
            if let Some(meta_line) = detect_meta_instruction_line(content) {
                bail!(
                    "rule proposal contains meta-instruction prose ({meta_line:?}); use `## Find` / `## Replace` or `section:` with plain rule lines"
                );
            }
            if contains_normalized_block(existing, content) {
                return Ok(existing.to_string());
            }
            Ok(append_before_managed_block(existing, content))
        }
    }
}

/// Detect natural-language edit meta-instructions (e.g. "Replace the first bullet under
/// `## Style & Guardrails` with:") so `apply_rule_proposal_to_workspace` never appends them
/// verbatim into `AGENTS.md`.
fn detect_meta_instruction_line(content: &str) -> Option<&str> {
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("- ")
            || t.starts_with("* ")
            || t.starts_with("+ ")
            || t.starts_with('#')
            || t.starts_with('>')
            || starts_with_numbered_list(t)
        {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        let is_replace_meta = lower.starts_with("replace ")
            && (lower.contains(" with")
                || lower.contains(" bullet")
                || lower.contains(" line")
                || lower.contains(" section")
                || lower.contains(" rule")
                || lower.ends_with(':'));
        let is_update_meta = (lower.starts_with("update ")
            || lower.starts_with("change ")
            || lower.starts_with("modify ")
            || lower.starts_with("edit ")
            || lower.starts_with("rewrite "))
            && (lower.contains(" bullet")
                || lower.contains(" line")
                || lower.contains(" section")
                || lower.contains(" under ")
                || lower.ends_with(':'));
        let is_delete_meta = (lower.starts_with("remove ") || lower.starts_with("delete "))
            && (lower.contains(" bullet")
                || lower.contains(" line")
                || lower.contains(" section")
                || lower.contains(" under "));
        let is_insert_meta = (lower.starts_with("insert ")
            || lower.starts_with("add the following")
            || lower.starts_with("append the following")
            || lower.starts_with("add under ")
            || lower.starts_with("append under ")
            || lower.starts_with("in section ")
            || lower.starts_with("under section "))
            && (lower.contains(" under ")
                || lower.contains(" section")
                || lower.contains(" bullet")
                || lower.contains(" to ")
                || lower.ends_with(':'));
        if is_replace_meta || is_update_meta || is_delete_meta || is_insert_meta {
            return Some(t);
        }
    }
    None
}

fn starts_with_numbered_list(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > 0 && i + 1 < bytes.len() && matches!(bytes[i], b'.' | b')') && bytes[i + 1] == b' '
}

fn contains_normalized_block(existing: &str, candidate: &str) -> bool {
    let cand_trimmed = candidate.trim();
    if cand_trimmed.is_empty() {
        return true;
    }
    if existing.contains(cand_trimmed) {
        return true;
    }
    let existing_lines: HashSet<String> = existing
        .lines()
        .map(collapse_whitespace)
        .filter(|l| !l.is_empty())
        .collect();
    let cand_lines: Vec<String> = cand_trimmed
        .lines()
        .map(collapse_whitespace)
        .filter(|l| !l.is_empty())
        .collect();
    !cand_lines.is_empty() && cand_lines.iter().all(|l| existing_lines.contains(l))
}

fn find_trimmed_line_span(existing: &str, needle: &str) -> Option<(usize, usize)> {
    let needle_lines: Vec<&str> = needle.lines().map(str::trim_end).collect();
    if needle_lines.is_empty() {
        return None;
    }
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for chunk in existing.split_inclusive('\n') {
        let stripped = chunk.trim_end_matches(['\r', '\n']);
        spans.push((offset, offset + stripped.len(), stripped.trim_end()));
        offset += chunk.len();
    }
    if offset < existing.len() {
        let rest = &existing[offset..];
        spans.push((offset, existing.len(), rest.trim_end()));
    }
    if needle_lines.len() > spans.len() {
        return None;
    }
    for start_idx in 0..=spans.len() - needle_lines.len() {
        let matched = needle_lines
            .iter()
            .enumerate()
            .all(|(i, nl)| spans[start_idx + i].2 == *nl);
        if matched {
            let byte_start = spans[start_idx].0;
            let byte_end = spans[start_idx + needle_lines.len() - 1].1;
            return Some((byte_start, byte_end));
        }
    }
    None
}

fn split_user_and_managed_block(existing: &str) -> (&str, &str) {
    let mut offset = 0usize;
    for chunk in existing.split_inclusive('\n') {
        let trimmed = chunk.trim();
        if trimmed.starts_with(crate::workspace_docs::MANAGED_START_PREFIX)
            && trimmed.ends_with("-->")
        {
            return (&existing[..offset], &existing[offset..]);
        }
        offset += chunk.len();
    }
    (existing, "")
}

fn append_before_managed_block(existing: &str, addition: &str) -> String {
    let (user_part, managed_part) = split_user_and_managed_block(existing);
    let mut out = user_part.trim_end_matches(['\r', '\n']).to_string();
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(addition.trim());
    out.push('\n');
    if !managed_part.is_empty() {
        out.push('\n');
        out.push_str(managed_part);
    }
    out
}

fn normalize_heading_text(raw: &str) -> String {
    raw.trim()
        .trim_matches('`')
        .trim_start_matches('#')
        .trim()
        .to_ascii_lowercase()
}

fn markdown_heading_level(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = trimmed[hashes..].strip_prefix(' ')?;
    Some((hashes, rest.trim()))
}

fn insert_into_markdown_section(existing: &str, section: &str, addition: &str) -> String {
    let target_norm = normalize_heading_text(section);
    let (user_part, managed_part) = split_user_and_managed_block(existing);

    let mut target_level: Option<usize> = None;
    let mut insert_at: Option<usize> = None;
    let mut offset = 0usize;

    for chunk in user_part.split_inclusive('\n') {
        if let Some((level, heading_text)) = markdown_heading_level(chunk) {
            if let Some(t_lvl) = target_level {
                if level <= t_lvl {
                    insert_at = Some(offset);
                    break;
                }
            } else if normalize_heading_text(heading_text) == target_norm {
                target_level = Some(level);
            }
        }
        offset += chunk.len();
    }

    let updated_user = if target_level.is_some() {
        let idx = insert_at.unwrap_or(user_part.len());
        let before = user_part[..idx].trim_end_matches(['\r', '\n']);
        let after = user_part[idx..].trim_start_matches(['\r', '\n']);
        let mut s = String::with_capacity(user_part.len() + addition.len() + 4);
        s.push_str(before);
        s.push('\n');
        s.push_str(addition.trim());
        s.push('\n');
        if !after.is_empty() {
            s.push('\n');
            s.push_str(after);
            if !after.ends_with('\n') {
                s.push('\n');
            }
        }
        s
    } else {
        let heading_line = {
            let cleaned = section.trim().trim_matches('`').trim();
            if cleaned.starts_with('#') {
                cleaned.to_string()
            } else {
                format!("## {cleaned}")
            }
        };
        let mut s = user_part.trim_end_matches(['\r', '\n']).to_string();
        if !s.is_empty() {
            s.push_str("\n\n");
        }
        s.push_str(&heading_line);
        s.push('\n');
        s.push_str(addition.trim());
        s.push('\n');
        s
    };

    if managed_part.is_empty() {
        updated_user
    } else {
        let mut out = updated_user.trim_end_matches(['\r', '\n']).to_string();
        out.push_str("\n\n");
        out.push_str(managed_part);
        out
    }
}

/// Extract `(find, replace)` from a unified diff or `-` / `+` replacement preview block.
/// Only triggers when BOTH `- ` removals and `+ ` additions are present (so plain Markdown
/// bullet lists starting with `- ` are never misclassified as diffs).
fn parse_unified_diff_replacement(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let inner = strip_outer_code_fence(trimmed);
    let mut find_lines = Vec::new();
    let mut replace_lines = Vec::new();
    let mut saw_minus = false;
    let mut saw_plus = false;

    for line in inner.lines() {
        if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("@@ ") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("- ") {
            saw_minus = true;
            find_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("+ ") {
            saw_plus = true;
            replace_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("  ") {
            find_lines.push(rest.to_string());
            replace_lines.push(rest.to_string());
        } else if !line.trim().is_empty() {
            return None;
        }
    }

    if saw_minus && saw_plus {
        let find = find_lines.join("\n").trim().to_string();
        let replace = replace_lines.join("\n").trim().to_string();
        if !find.is_empty() && !replace.is_empty() {
            return Some((find, replace));
        }
    }
    None
}

fn build_replace_diff_preview(find: &str, replace: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for line in find.lines() {
        let prefixed = format!("- {line}\n");
        if out.chars().count() + prefixed.chars().count() > max_chars {
            out.push('…');
            return out.trim_end().to_string();
        }
        out.push_str(&prefixed);
    }
    for line in replace.lines() {
        let prefixed = format!("+ {line}\n");
        if out.chars().count() + prefixed.chars().count() > max_chars {
            out.push('…');
            return out.trim_end().to_string();
        }
        out.push_str(&prefixed);
    }
    out.trim_end().to_string()
}

// ---------------------------------------------------------------------------
// Pre-review rollback snapshots
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewSnapshotManifest {
    pub id: String,
    pub workspace: String,
    pub created_at: i64,
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RollbackReport {
    pub review_id: String,
    pub workspace: String,
    pub restored_files: Vec<String>,
    pub removed_created_files: Vec<String>,
}

/// Snapshot all workspace learning files + `AGENTS.md` to `<state_dir>/review-snapshots/<id>/`
/// and prune oldest snapshot directories exceeding `keep_snapshots`.
pub fn create_review_snapshot(
    state_dir: &Path,
    review_id: &str,
    workspace: &Path,
    keep_snapshots: usize,
) -> Result<PathBuf> {
    let snapshots_root = state_dir.join("review-snapshots");
    std::fs::create_dir_all(&snapshots_root)
        .with_context(|| format!("failed creating {}", snapshots_root.display()))?;

    let snap_dir = snapshots_root.join(review_id);
    std::fs::create_dir_all(&snap_dir)
        .with_context(|| format!("failed creating {}", snap_dir.display()))?;

    let snap = WorkspaceLearningSnapshot::capture(workspace);
    let mut files = Vec::new();

    // Snapshot all learning files
    for rel in snap
        .memory_files
        .keys()
        .chain(snap.skill_files.keys())
        .chain(snap.proposal_files.keys())
    {
        copy_relative_into_snapshot(workspace, &snap_dir, rel)?;
        files.push(rel.clone());
    }

    // Also snapshot AGENTS.md for defense-in-depth rollback
    if workspace.join("AGENTS.md").is_file() {
        copy_relative_into_snapshot(workspace, &snap_dir, "AGENTS.md")?;
        files.push("AGENTS.md".to_string());
    }

    let manifest = ReviewSnapshotManifest {
        id: review_id.to_string(),
        workspace: workspace.display().to_string(),
        created_at: unix_now(),
        files,
    };
    let manifest_path = snap_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)
        .with_context(|| format!("failed writing {}", manifest_path.display()))?;

    prune_old_snapshots(&snapshots_root, keep_snapshots.max(1));
    Ok(snap_dir)
}

/// Restore a workspace back to its pre-review snapshot for `review_id`.
/// Optionally removes files newly created during that review (from `changed_files` not in manifest).
pub fn rollback_review_snapshot(
    state_dir: &Path,
    review_id: &str,
    workspace_override: Option<&Path>,
    changed_files: &[String],
) -> Result<RollbackReport> {
    let snap_dir = state_dir.join("review-snapshots").join(review_id);
    let manifest_path = snap_dir.join("manifest.json");
    if !manifest_path.is_file() {
        bail!(
            "review snapshot '{}' not found at {}",
            review_id,
            snap_dir.display()
        );
    }

    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed reading {}", manifest_path.display()))?;
    let manifest: ReviewSnapshotManifest = serde_json::from_str(&raw)
        .with_context(|| format!("invalid manifest JSON in {}", manifest_path.display()))?;

    let workspace = workspace_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&manifest.workspace));

    let mut restored_files = Vec::new();
    let manifest_set: HashSet<String> = manifest.files.iter().cloned().collect();

    for rel in &manifest.files {
        if !is_safe_relative_path(Path::new(rel)) {
            continue;
        }
        let src = snap_dir.join("files").join(rel);
        let dst = workspace.join(rel);
        if src.is_file() {
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(&src, &dst).with_context(|| {
                format!("failed restoring {} to {}", src.display(), dst.display())
            })?;
            restored_files.push(rel.clone());
        }
    }

    let mut removed_created_files = Vec::new();
    for rel in changed_files {
        if manifest_set.contains(rel) || !is_allowed_learning_rel_path(rel) {
            continue;
        }
        let dst = workspace.join(rel);
        if dst.is_file() && std::fs::remove_file(&dst).is_ok() {
            removed_created_files.push(rel.clone());
        }
    }

    Ok(RollbackReport {
        review_id: review_id.to_string(),
        workspace: workspace.display().to_string(),
        restored_files,
        removed_created_files,
    })
}

fn copy_relative_into_snapshot(workspace: &Path, snap_dir: &Path, rel: &str) -> Result<()> {
    let src = workspace.join(rel);
    let dst = snap_dir.join("files").join(rel);
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(&src, &dst)
        .with_context(|| format!("failed snapshotting {}", src.display()))?;
    Ok(())
}

fn prune_old_snapshots(snapshots_root: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(snapshots_root) else {
        return;
    };
    let mut dirs: Vec<(i64, PathBuf)> = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let created_at = std::fs::read_to_string(p.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<ReviewSnapshotManifest>(&s).ok())
            .map(|m| m.created_at)
            .unwrap_or_else(|| {
                p.metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0)
            });
        dirs.push((created_at, p));
    }
    if dirs.len() <= keep {
        return;
    }
    // Sort oldest first
    dirs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let to_remove = dirs.len().saturating_sub(keep);
    for (_, path) in dirs.into_iter().take(to_remove) {
        let _ = std::fs::remove_dir_all(path);
    }
}

// ---------------------------------------------------------------------------
// Plain G1-compliant self-review prompt builder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SelfReviewPromptInput<'a> {
    pub review_id: &'a str,
    pub trigger_kind: &'a str,
    pub today_ymd: &'a str,
    pub focus: Option<&'a str>,
    pub consolidate: bool,
    pub protect_agents_md: bool,
    pub recent_turns: &'a [RecentTurnRow],
    pub recent_jobs: &'a [BackgroundJobRow],
    pub existing_skills: &'a [WorkspaceSkillSummary],
}

/// Build a strictly plain factual user-voice review prompt verified against
/// `crate::kanban::lint_prompt_is_compliant` (Section 6(b) / G1 compliant).
pub fn build_self_review_prompt(input: &SelfReviewPromptInput<'_>) -> Result<String> {
    let mut prompt = String::new();
    prompt.push_str(&format!(
        "Workspace self-review request (id: {}, trigger: {}, date: {}).\n",
        input.review_id, input.trigger_kind, input.today_ymd
    ));

    if let Some(focus) = input.focus.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str(&format!("Focus topic: {}\n", sanitize_for_compliance(focus)));
    }
    if input.consolidate {
        prompt.push_str("Mode: consolidate and deduplicate durable notes across MEMORY.md and recent daily logs.\n");
    }

    prompt.push_str("\nRecent conversation turns:\n");
    if input.recent_turns.is_empty() {
        prompt.push_str("- (none recorded)\n");
    } else {
        for turn in input.recent_turns.iter().rev().take(8).rev() {
            let excerpt = sanitize_for_compliance(&truncate_chars(
                &collapse_whitespace(&turn.content),
                280,
            ));
            prompt.push_str(&format!(
                "- [{}] {}\n",
                sanitize_for_compliance(&truncate_chars(&turn.title, 80)),
                excerpt
            ));
        }
    }

    prompt.push_str("\nRecent background jobs:\n");
    if input.recent_jobs.is_empty() {
        prompt.push_str("- (none)\n");
    } else {
        for job in input.recent_jobs.iter().take(5) {
            let preview = job.result_preview.as_deref().unwrap_or("(no summary)");
            prompt.push_str(&format!(
                "- {} ({}): {} -> {}\n",
                job.job_id,
                job.status,
                sanitize_for_compliance(&truncate_chars(&job.prompt_preview, 100)),
                sanitize_for_compliance(&truncate_chars(preview, 140)),
            ));
        }
    }

    prompt.push_str("\nExisting workspace skills (.agents/skills/):\n");
    if input.existing_skills.is_empty() {
        prompt.push_str("- (none)\n");
    } else {
        for sk in input.existing_skills {
            let staleness_tag = match sk.age_days {
                Some(d) if d >= crate::skills_audit::SKILL_ARCHIVE_HINT_DAYS => {
                    format!(" [archive candidate: {d}d untouched — verify or archive]")
                }
                Some(d) if d >= crate::skills_audit::SKILL_STALE_WARN_DAYS => {
                    format!(" [stale: {d}d untouched — refresh if outdated]")
                }
                _ => String::new(),
            };
            prompt.push_str(&format!(
                "- {}: {}{}\n",
                sanitize_for_compliance(&sk.name),
                sanitize_for_compliance(&truncate_chars(&sk.description, 120)),
                staleness_tag
            ));
        }
    }

    prompt.push_str("\nTask:\n");
    prompt.push_str(
        "1. Review the recent turns and jobs above for durable facts, user preferences, architectural decisions, or recurring gotchas.\n",
    );
    prompt.push_str(&format!(
        "2. If anything durable is worth keeping, update MEMORY.md (keep concise, under 4 KiB) or memory/{}.md.\n",
        input.today_ymd
    ));
    prompt.push_str(
        "3. If a repeatable multi-step workflow or debugging procedure emerged, create or refine .agents/skills/<kebab-name>/SKILL.md with valid YAML frontmatter (name in kebab-case, non-empty description) and keep it under 8 KiB. If any existing skill above is marked stale (>= 14d) or archive candidate (>= 30d), refresh outdated instructions or note it for archival.\n",
    );
    if input.protect_agents_md {
        prompt.push_str(&format!(
            "4. Do not modify AGENTS.md directly. If an AGENTS.md instruction update is warranted, write a proposal file to .tau-proposals/{}.md with YAML frontmatter (`target: AGENTS.md`, `rationale: ...`, and optional `section: \"## Heading\"`). For a new rule, write only the exact Markdown bullet/rule lines to add (never write meta-instructions like \"Replace the first bullet...\"). To modify an existing rule, use exact `## Find` and `## Replace` sections containing verbatim lines from AGENTS.md.\n",
            input.review_id
        ));
    } else {
        prompt.push_str(
            "4. Only update AGENTS.md if a clear, durable operating rule change is warranted.\n",
        );
    }
    prompt.push_str(
        "5. Proactively notice `tau` bugs or UX rough edges in recent turns/jobs; if a concrete, non-duplicate issue surfaced, file ONE concise Kanban card via `tau board create --title '...' --notes '...' --label ux` (or `--label bug`).\n",
    );
    prompt.push_str(
        "6. If nothing durable, reusable, or worth filing surfaced, make no file edits and reply exactly NO_REPLY.\n",
    );

    lint_prompt_is_compliant(&prompt)?;
    Ok(prompt)
}

// ---------------------------------------------------------------------------
// Coalescing ReviewScheduler (idle settle + cooldown + recursion firewall)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReviewTriggerKind {
    MemoryInterval,
    SkillInterval,
    ComplexJob,
    Manual,
}

impl ReviewTriggerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MemoryInterval => "memory_interval",
            Self::SkillInterval => "skill_interval",
            Self::ComplexJob => "complex_job",
            Self::Manual => "manual",
        }
    }
}

/// Cancellation and preemption handle attached to an in-flight `self_review` turn.
#[derive(Debug, Clone)]
pub struct InFlightReviewToken {
    pub cancel_flag: Arc<AtomicBool>,
    pub cancel_notify: Arc<Notify>,
    pub preempted: Arc<AtomicBool>,
}

#[derive(Debug)]
struct InFlightReviewControl {
    token: InFlightReviewToken,
    claimed_triggers: Vec<ReviewTriggerKind>,
    is_manual: bool,
}

#[derive(Debug, Default)]
struct PendingReviewSlot {
    triggers: BTreeSet<ReviewTriggerKind>,
    generation: u64,
    in_flight: bool,
    in_flight_ctrl: Option<InFlightReviewControl>,
}

/// Coalesces automatic self-review triggers per `(profile_scope, chat_id)`, enforces
/// `idle_settle_secs`, `cooldown_secs`, single in-flight execution, interactive preemption,
/// and the recursion firewall.
#[derive(Default)]
pub struct ReviewScheduler {
    slots: Mutex<HashMap<(String, i64), PendingReviewSlot>>,
}

impl ReviewScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `false` if `origin == "self_review"` (recursion firewall) or `enabled == false`.
    pub fn is_auto_trigger_allowed(origin: &str, cfg: &ProfileSelfReviewConfig) -> bool {
        cfg.enabled && origin != "self_review" && origin != "memory_flush"
    }

    /// Coalesce one or more automatic triggers and return `(generation, coalesced_label)` if
    /// accepted; returns `None` if blocked by recursion firewall or disabled config.
    pub async fn enqueue_auto(
        &self,
        origin: &str,
        cfg: &ProfileSelfReviewConfig,
        scope_key: &str,
        chat_id: i64,
        triggers: &[ReviewTriggerKind],
    ) -> Option<u64> {
        if !Self::is_auto_trigger_allowed(origin, cfg) || triggers.is_empty() {
            return None;
        }
        let mut map = self.slots.lock().await;
        let slot = map.entry((scope_key.to_string(), chat_id)).or_default();
        for &t in triggers {
            slot.triggers.insert(t);
        }
        slot.generation = slot.generation.wrapping_add(1);
        Some(slot.generation)
    }

    /// Notify scheduler of new interactive activity:
    /// 1. Resets any pending idle settle timer.
    /// 2. Preempts any in-flight automatic `self_review` turn cleanly so user chat never waits
    ///    on background self-review, re-queuing its claimed triggers to run on the next idle window.
    ///
    /// Returns `true` if an in-flight automatic self-review was preempted.
    pub async fn bump_activity(&self, scope_key: &str, chat_id: i64) -> bool {
        let mut map = self.slots.lock().await;
        let Some(slot) = map.get_mut(&(scope_key.to_string(), chat_id)) else {
            return false;
        };
        if !slot.triggers.is_empty() {
            slot.generation = slot.generation.wrapping_add(1);
        }
        if slot.in_flight {
            if let Some(ref ctrl) = slot.in_flight_ctrl {
                if !ctrl.is_manual && !ctrl.token.preempted.swap(true, Ordering::SeqCst) {
                    ctrl.token.cancel_flag.store(true, Ordering::SeqCst);
                    ctrl.token.cancel_notify.notify_waiters();
                    for &t in &ctrl.claimed_triggers {
                        slot.triggers.insert(t);
                    }
                    slot.generation = slot.generation.wrapping_add(1);
                    return true;
                }
            }
        }
        false
    }

    /// Retrieve the cancellation/preemption token for the currently in-flight review, if any.
    pub async fn current_in_flight_token(
        &self,
        scope_key: &str,
        chat_id: i64,
    ) -> Option<InFlightReviewToken> {
        let map = self.slots.lock().await;
        map.get(&(scope_key.to_string(), chat_id))
            .and_then(|s| s.in_flight_ctrl.as_ref().map(|c| c.token.clone()))
    }

    /// Attempt to claim a coalesced automatic review after `idle_settle_secs` has elapsed.
    /// Returns `Some(triggers)` iff `generation` is still current, no review is `in_flight`,
    /// and cooldown (`now - last_review_at >= cooldown_secs`) has elapsed.
    pub async fn try_claim_after_settle(
        &self,
        scope_key: &str,
        chat_id: i64,
        expected_generation: u64,
        last_review_at: i64,
        cooldown_secs: u64,
        now: i64,
    ) -> Option<Vec<ReviewTriggerKind>> {
        let mut map = self.slots.lock().await;
        let slot = map.get_mut(&(scope_key.to_string(), chat_id))?;
        if slot.generation != expected_generation || slot.in_flight || slot.triggers.is_empty() {
            return None;
        }
        if last_review_at > 0 && (now - last_review_at) < cooldown_secs as i64 {
            slot.triggers.clear();
            return None;
        }
        let claimed: Vec<ReviewTriggerKind> = slot.triggers.iter().copied().collect();
        slot.triggers.clear();
        slot.in_flight = true;
        slot.in_flight_ctrl = Some(InFlightReviewControl {
            token: InFlightReviewToken {
                cancel_flag: Arc::new(AtomicBool::new(false)),
                cancel_notify: Arc::new(Notify::new()),
                preempted: Arc::new(AtomicBool::new(false)),
            },
            claimed_triggers: claimed.clone(),
            is_manual: false,
        });
        Some(claimed)
    }

    /// Claim an immediate manual review slot (`false` if a review is already in flight).
    pub async fn try_claim_manual(&self, scope_key: &str, chat_id: i64) -> bool {
        let mut map = self.slots.lock().await;
        let slot = map.entry((scope_key.to_string(), chat_id)).or_default();
        if slot.in_flight {
            return false;
        }
        slot.triggers.clear();
        slot.in_flight = true;
        slot.in_flight_ctrl = Some(InFlightReviewControl {
            token: InFlightReviewToken {
                cancel_flag: Arc::new(AtomicBool::new(false)),
                cancel_notify: Arc::new(Notify::new()),
                preempted: Arc::new(AtomicBool::new(false)),
            },
            claimed_triggers: vec![ReviewTriggerKind::Manual],
            is_manual: true,
        });
        true
    }

    /// Release the in-flight lock after a review finishes.
    pub async fn finish(&self, scope_key: &str, chat_id: i64) {
        let mut map = self.slots.lock().await;
        if let Some(slot) = map.get_mut(&(scope_key.to_string(), chat_id)) {
            slot.in_flight = false;
            slot.in_flight_ctrl = None;
        }
    }

    /// Release the in-flight lock and return `Some(next_generation)` if the review was preempted
    /// by interactive user activity and still has deferred triggers waiting to re-arm.
    pub async fn finish_and_rearm_if_preempted(
        &self,
        scope_key: &str,
        chat_id: i64,
    ) -> Option<u64> {
        let mut map = self.slots.lock().await;
        let slot = map.get_mut(&(scope_key.to_string(), chat_id))?;
        let was_preempted = slot
            .in_flight_ctrl
            .as_ref()
            .is_some_and(|c| c.token.preempted.load(Ordering::SeqCst));
        slot.in_flight = false;
        slot.in_flight_ctrl = None;
        if was_preempted && !slot.triggers.is_empty() {
            slot.generation = slot.generation.wrapping_add(1);
            Some(slot.generation)
        } else {
            None
        }
    }

    /// Spawn a coalesced delayed review runner. Only the final generation after `idle_settle_secs`
    /// invokes `on_ready`. If an in-flight automatic review is preempted by interactive user
    /// activity, its triggers automatically re-arm for the next idle settle window (bounded).
    #[allow(clippy::too_many_arguments)]
    pub async fn schedule_coalesced<F, Fut>(
        self: &Arc<Self>,
        origin: &str,
        cfg: &ProfileSelfReviewConfig,
        scope_key: String,
        chat_id: i64,
        triggers: Vec<ReviewTriggerKind>,
        mut get_last_review_at: impl FnMut() -> i64 + Send + 'static,
        mut on_ready: F,
    ) -> bool
    where
        F: FnMut(Vec<ReviewTriggerKind>) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let Some(gen) = self
            .enqueue_auto(origin, cfg, &scope_key, chat_id, &triggers)
            .await
        else {
            return false;
        };
        let settle = Duration::from_secs(cfg.idle_settle_secs);
        let cooldown = cfg.cooldown_secs;
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            let mut expected_gen = gen;
            for _attempt in 0..5 {
                if !settle.is_zero() {
                    tokio::time::sleep(settle).await;
                }
                let last_at = get_last_review_at();
                let Some(claimed) = sched
                    .try_claim_after_settle(
                        &scope_key,
                        chat_id,
                        expected_gen,
                        last_at,
                        cooldown,
                        unix_now(),
                    )
                    .await
                else {
                    return;
                };
                on_ready(claimed).await;
                match sched
                    .finish_and_rearm_if_preempted(&scope_key, chat_id)
                    .await
                {
                    Some(next_gen) => {
                        expected_gen = next_gen;
                    }
                    None => return,
                }
            }
        });
        true
    }
}

/// Evaluate which automatic triggers have fired given current counters & turn tool calls.
pub fn evaluate_auto_triggers(
    cfg: &ProfileSelfReviewConfig,
    counters: &ReviewCountersRow,
    is_background_job: bool,
    job_tool_calls: u32,
) -> Vec<ReviewTriggerKind> {
    if !cfg.enabled {
        return Vec::new();
    }
    let mut triggers = Vec::new();
    if cfg.memory_turn_interval > 0 && counters.turns_since_memory >= cfg.memory_turn_interval {
        triggers.push(ReviewTriggerKind::MemoryInterval);
    }
    if cfg.skill_tool_interval > 0 && counters.tools_since_skill >= cfg.skill_tool_interval {
        triggers.push(ReviewTriggerKind::SkillInterval);
    }
    if is_background_job
        && cfg.review_on_complex_job
        && cfg.complex_job_min_tools > 0
        && job_tool_calls >= cfg.complex_job_min_tools
    {
        triggers.push(ReviewTriggerKind::ComplexJob);
    }
    triggers
}

// ---------------------------------------------------------------------------
// Mobile-friendly status formatters (`/learning` & `tau review status`)
// ---------------------------------------------------------------------------

pub fn format_learning_status_telegram(
    profile_name: &str,
    cfg: &ProfileSelfReviewConfig,
    effective_backend: &str,
    counters: &ReviewCountersRow,
    skills: &[WorkspaceSkillSummary],
    recent_ledger: &[SelfReviewLedgerRow],
    pending_proposals: &[PendingRuleProposalRow],
) -> String {
    let mut lines = Vec::new();
    lines.push(format!("🧠 **Learning & Self-Review — `{profile_name}`**"));
    lines.push(format!(
        "• **Auto-review:** `{}` (backend: `{}`, notify: `{:?}`)",
        if cfg.enabled { "enabled" } else { "disabled" },
        effective_backend,
        cfg.notifications
    ));
    lines.push(format!(
        "• **Counters:** turns `{}/{}` · tools `{}/{}`",
        counters.turns_since_memory,
        cfg.memory_turn_interval,
        counters.tools_since_skill,
        cfg.skill_tool_interval
    ));

    if skills.is_empty() {
        lines.push("• **Skills:** none yet".to_string());
    } else {
        let names: Vec<String> = skills.iter().take(8).map(|s| format!("`{}`", s.name)).collect();
        let extra = if skills.len() > 8 {
            format!(" (+{} more)", skills.len() - 8)
        } else {
            String::new()
        };
        let archive_cnt = skills
            .iter()
            .filter(|s| {
                s.age_days
                    .is_some_and(|d| d >= crate::skills_audit::SKILL_ARCHIVE_HINT_DAYS)
            })
            .count();
        let stale_cnt = skills
            .iter()
            .filter(|s| {
                s.age_days.is_some_and(|d| {
                    (crate::skills_audit::SKILL_STALE_WARN_DAYS
                        ..crate::skills_audit::SKILL_ARCHIVE_HINT_DAYS)
                        .contains(&d)
                })
            })
            .count();
        let hygiene = match (stale_cnt, archive_cnt) {
            (0, 0) => String::new(),
            (s, 0) => format!(" · {s} stale >=14d"),
            (0, a) => format!(" · {a} archive-candidate >=30d"),
            (s, a) => format!(" · {s} stale >=14d, {a} archive-candidate >=30d"),
        };
        lines.push(format!(
            "• **Skills ({}):** {}{}{}",
            skills.len(),
            names.join(", "),
            extra,
            hygiene
        ));
    }

    if !pending_proposals.is_empty() {
        lines.push(format!(
            "• **Pending rule proposals:** {} (awaiting tap approval)",
            pending_proposals.len()
        ));
    }

    if !recent_ledger.is_empty() {
        lines.push(String::new());
        lines.push("**Recent reviews:**".to_string());
        for row in recent_ledger.iter().take(5) {
            lines.push(format!(
                "• `{}` ({}) — {}",
                row.id,
                row.trigger_kind,
                truncate_chars(&row.summary, 100)
            ));
        }
    }

    lines.push(String::new());
    lines.push("Run `/refine [focus]` to trigger a manual self-review now.".to_string());
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn read_snapshot_file(path: &Path, rel_path: &str) -> Option<SnapshotFile> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_SNAPSHOT_FILE_BYTES {
        return None;
    }
    let content = std::fs::read_to_string(path).ok()?;
    let bytes = content.len();
    let sha256 = sha256_hex(&content);
    Some(SnapshotFile {
        rel_path: rel_path.to_string(),
        sha256,
        content,
        bytes,
    })
}

fn is_markdown_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("md"))
            .unwrap_or(false)
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn is_kebab_case(s: &str) -> bool {
    if s.is_empty() || s.starts_with('-') || s.ends_with('-') || s.contains("--") {
        return false;
    }
    s.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn unquote_yaml_scalar(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].trim().to_string()
    } else {
        trimmed.to_string()
    }
}

fn skill_dir_name_from_rel(rel: &str) -> Option<&str> {
    // `.agents/skills/<name>/SKILL.md`
    let rest = rel.strip_prefix(".agents/skills/")?;
    rest.split('/').next().filter(|s| !s.is_empty())
}

fn extract_added_bullet_previews(
    before: &str,
    after: &str,
    max_items: usize,
    max_chars: usize,
) -> Vec<String> {
    let prev_lines: HashSet<&str> = before.lines().map(str::trim).collect();
    let mut bullets = Vec::new();
    let mut fallback = Vec::new();
    for line in after.lines() {
        let t = line.trim();
        if t.is_empty() || prev_lines.contains(t) || t.starts_with('#') || t == "---" {
            continue;
        }
        if let Some(rest) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            let clean = rest.trim();
            if !clean.is_empty() {
                bullets.push(truncate_chars(clean, max_chars));
                if bullets.len() >= max_items {
                    return bullets;
                }
            }
        } else if fallback.len() < max_items {
            fallback.push(truncate_chars(t, max_chars));
        }
    }
    if !bullets.is_empty() {
        bullets
    } else {
        fallback
    }
}

fn extract_patched_sections(before: &str, after: &str) -> Vec<String> {
    let prev_lines: HashSet<&str> = before.lines().map(str::trim).collect();
    let mut sections = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut current_section: Option<String> = None;
    let mut in_frontmatter = false;
    let mut line_idx = 0usize;

    for line in after.lines() {
        let t = line.trim();
        if line_idx == 0 && t == "---" {
            in_frontmatter = true;
            line_idx += 1;
            continue;
        }
        line_idx += 1;
        if in_frontmatter {
            if t == "---" || t == "..." {
                in_frontmatter = false;
            }
            continue;
        }

        if t.starts_with('#') {
            let heading = t.trim_start_matches('#').trim();
            if !heading.is_empty() {
                current_section = Some(heading.to_string());
            }
            if !prev_lines.contains(t) {
                if let Some(ref sec) = current_section {
                    if seen.insert(sec.clone()) {
                        sections.push(sec.clone());
                    }
                }
            }
        } else if !t.is_empty() && !prev_lines.contains(t) {
            if let Some(ref sec) = current_section {
                if seen.insert(sec.clone()) {
                    sections.push(sec.clone());
                }
            }
        }
    }
    sections
}

fn strip_outer_code_fence(s: &str) -> &str {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let inner = &rest[nl + 1..];
            if let Some(end) = inner.rfind("```") {
                return inner[..end].trim();
            }
        }
    }
    t
}

fn strip_diff_prefixes(preview: &str) -> String {
    preview
        .lines()
        .map(|l| l.strip_prefix("+ ").unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_proposal_diff_preview(content: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for line in content.lines() {
        let prefixed = format!("+ {line}\n");
        if out.chars().count() + prefixed.chars().count() > max_chars {
            out.push('…');
            break;
        }
        out.push_str(&prefixed);
    }
    out.trim_end().to_string()
}

fn sanitize_target_file(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches("./");
    if trimmed.is_empty() || !is_safe_relative_path(Path::new(trimmed)) {
        "AGENTS.md".to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_safe_relative_path(path: &Path) -> bool {
    if path.is_absolute() {
        return false;
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    saw_normal
}

fn is_allowed_learning_rel_path(rel: &str) -> bool {
    if !is_safe_relative_path(Path::new(rel)) {
        return false;
    }
    EVERGREEN_MEMORY_FILES.contains(&rel)
        || (rel.starts_with("memory/") && rel.ends_with(".md"))
        || (rel.starts_with(".agents/skills/") && rel.ends_with("/SKILL.md"))
        || (rel.starts_with(".tau-proposals/") && rel.ends_with(".md"))
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

/// Prevent arbitrary historical user transcript snippets from tripping `lint_prompt_is_compliant`
/// while preserving readability.
fn sanitize_for_compliance(input: &str) -> String {
    let mut out = input.to_string();
    for (needle, replacement) in [
        ("you are ", "user noted: "),
        ("You are ", "user noted: "),
        ("YOU ARE ", "user noted: "),
        ("<tool_call>", "[tool_call]"),
        ("system prompt:", "prompt note:"),
        ("System prompt:", "prompt note:"),
        ("function_declarations", "fn_decl"),
    ] {
        if out.contains(needle) {
            out = out.replace(needle, replacement);
        }
    }
    // Case-insensitive sweep in case of mixed casing
    let lower = out.to_ascii_lowercase();
    for forbidden in ["you are ", "<tool_call>", "system prompt:", "function_declarations"] {
        if lower.contains(forbidden) {
            out = replace_case_insensitive(&out, forbidden, "[redacted]");
        }
    }
    out
}

fn replace_case_insensitive(haystack: &str, needle_lower: &str, replacement: &str) -> String {
    let mut result = String::with_capacity(haystack.len());
    let mut rest = haystack;
    while let Some(pos) = rest.to_ascii_lowercase().find(needle_lower) {
        result.push_str(&rest[..pos]);
        result.push_str(replacement);
        rest = &rest[pos + needle_lower.len()..];
    }
    result.push_str(rest);
    result
}

/// Helper to make an anyhow error when `review_id` is empty.
pub fn new_review_id() -> String {
    format!("rev-{}", &Uuid::new_v4().simple().to_string()[..8])
}

/// Resolve state directory (parent of `tau.sqlite`) for review snapshots.
pub fn state_dir_from_db_path(state_db_path: &Path) -> Result<PathBuf> {
    state_db_path
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| anyhow!("state_db path has no parent directory"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn apply_rule_proposal_rejects_meta_instruction_prose_and_leaves_file_untouched() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();
        let orig = "# Workspace Rules\n\n## Style & Guardrails\n- **Keep main chat responsive:** Delegate slow tasks.\n- Keep replies concise.\n";
        std::fs::write(ws.join("AGENTS.md"), orig).unwrap();

        let prop_dir = ws.join(".tau-proposals");
        std::fs::create_dir_all(&prop_dir).unwrap();
        let prop_rel = ".tau-proposals/rev-meta.md";
        std::fs::write(
            ws.join(prop_rel),
            "---\ntarget: AGENTS.md\nrationale: Tighten delegate rule\n---\n\n\
             Replace the first bullet under `## Style & Guardrails` with:\n\n\
             - **Keep main chat responsive — delegate immediately:** Never run inline pre-checks.\n",
        )
        .unwrap();

        let err = apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, "")
            .expect_err("must reject raw meta-instruction prose instead of appending verbatim");
        assert!(
            err.to_string().contains("meta-instruction prose"),
            "unexpected error: {err}"
        );
        assert_eq!(
            std::fs::read_to_string(ws.join("AGENTS.md")).unwrap(),
            orig,
            "AGENTS.md must remain untouched on rejected meta-instruction proposal"
        );
    }

    #[test]
    fn apply_rule_proposal_supports_structured_find_replace_and_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();
        let orig = "# Workspace Rules\n\n## Style & Guardrails\n- **Keep main chat responsive:** Delegate slow tasks.\n- Keep replies concise.\n";
        std::fs::write(ws.join("AGENTS.md"), orig).unwrap();

        let prop_dir = ws.join(".tau-proposals");
        std::fs::create_dir_all(&prop_dir).unwrap();
        let prop_rel = ".tau-proposals/rev-replace.md";
        let prop_text = "\
---
target: AGENTS.md
rationale: Delegate immediately with zero inline pre-checks
---

## Find
- **Keep main chat responsive:** Delegate slow tasks.

## Replace
- **Keep main chat responsive — delegate immediately:** Zero inline pre-checks.
";
        std::fs::write(ws.join(prop_rel), prop_text).unwrap();

        let parsed = parse_rule_proposal(prop_rel, prop_text);
        assert!(matches!(parsed.edit, RuleProposalEdit::Replace { .. }));
        assert!(parsed.diff_preview.contains("- - **Keep main chat responsive:**"));
        assert!(parsed
            .diff_preview
            .contains("+ - **Keep main chat responsive — delegate immediately:**"));

        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, &parsed.diff_preview)
            .expect("structured Find/Replace must apply cleanly");

        let after_first = std::fs::read_to_string(ws.join("AGENTS.md")).unwrap();
        assert!(!after_first.contains("Delegate slow tasks."));
        assert_eq!(
            after_first
                .matches("Keep main chat responsive — delegate immediately")
                .count(),
            1
        );
        assert!(after_first.contains("- Keep replies concise."));

        // Second application must be an idempotent no-op (no error, no duplicate).
        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, &parsed.diff_preview)
            .expect("re-applying already applied Replace must be idempotent");
        let after_second = std::fs::read_to_string(ws.join("AGENTS.md")).unwrap();
        assert_eq!(after_second, after_first);
    }

    #[test]
    fn apply_rule_proposal_find_missing_refuses_to_append() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();
        let orig = "# Workspace Rules\n- Existing rule.\n";
        std::fs::write(ws.join("AGENTS.md"), orig).unwrap();

        let prop_dir = ws.join(".tau-proposals");
        std::fs::create_dir_all(&prop_dir).unwrap();
        let prop_rel = ".tau-proposals/rev-missing.md";
        std::fs::write(
            ws.join(prop_rel),
            "---\ntarget: AGENTS.md\nrationale: Update nonexistent rule\n---\n\n\
             ## Find\n- Nonexistent line.\n\n## Replace\n- New replacement line.\n",
        )
        .unwrap();

        let err = apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, "")
            .expect_err("missing Find target must fail rather than blindly appending");
        assert!(err.to_string().contains("not found"));
        assert_eq!(
            std::fs::read_to_string(ws.join("AGENTS.md")).unwrap(),
            orig
        );
    }

    #[test]
    fn apply_rule_proposal_supports_section_insert_before_managed_block_and_deduplicates() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();
        let orig = "\
# Workspace Rules

## Style & Guardrails
- Keep replies concise.

## Other Notes
- Something else.

<!-- tau:managed:start v0.5.5 -->
## tau Runtime Capabilities
<!-- tau:managed:end -->
";
        std::fs::write(ws.join("AGENTS.md"), orig).unwrap();

        let prop_dir = ws.join(".tau-proposals");
        std::fs::create_dir_all(&prop_dir).unwrap();
        let prop_rel = ".tau-proposals/rev-sec.md";
        std::fs::write(
            ws.join(prop_rel),
            "---\ntarget: AGENTS.md\nrationale: Add verification rule\nsection: \"## Style & Guardrails\"\n---\n\n\
             - Always verify builds with `cargo test --locked`.\n",
        )
        .unwrap();

        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, "")
            .expect("section-scoped insert must succeed");
        let after_first = std::fs::read_to_string(ws.join("AGENTS.md")).unwrap();

        let idx_style = after_first.find("## Style & Guardrails").unwrap();
        let idx_new = after_first
            .find("- Always verify builds with `cargo test --locked`.")
            .unwrap();
        let idx_other = after_first.find("## Other Notes").unwrap();
        let idx_managed = after_first.find("<!-- tau:managed:start").unwrap();
        assert!(idx_style < idx_new && idx_new < idx_other && idx_other < idx_managed);

        // Re-applying must be idempotent (no duplicate)
        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_rel, "")
            .expect("duplicate section insert must be idempotent");
        let after_second = std::fs::read_to_string(ws.join("AGENTS.md")).unwrap();
        assert_eq!(after_second, after_first);
        assert_eq!(
            after_second
                .matches("Always verify builds with `cargo test --locked`.")
                .count(),
            1
        );

        // Plain append also inserts strictly before the managed block and deduplicates
        let prop_append = ".tau-proposals/rev-append.md";
        std::fs::write(
            ws.join(prop_append),
            "---\ntarget: AGENTS.md\nrationale: Add general note\n---\n\n- Keep diffs small.\n",
        )
        .unwrap();
        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_append, "")
            .expect("plain append must succeed");
        let after_append = std::fs::read_to_string(ws.join("AGENTS.md")).unwrap();
        let idx_small = after_append.find("- Keep diffs small.").unwrap();
        let idx_managed2 = after_append.find("<!-- tau:managed:start").unwrap();
        assert!(idx_small < idx_managed2);

        apply_rule_proposal_to_workspace(ws, "AGENTS.md", prop_append, "")
            .expect("re-applying plain append must be idempotent");
        assert_eq!(
            std::fs::read_to_string(ws.join("AGENTS.md"))
                .unwrap()
                .matches("- Keep diffs small.")
                .count(),
            1
        );
    }

    #[test]
    fn build_self_review_prompt_instructs_structured_proposals_and_passes_g1_lint() {
        let prompt = build_self_review_prompt(&SelfReviewPromptInput {
            review_id: "rev-struct01",
            trigger_kind: "manual",
            today_ymd: "2026-12-18",
            focus: None,
            consolidate: false,
            protect_agents_md: true,
            recent_turns: &[],
            recent_jobs: &[],
            existing_skills: &[],
        })
        .expect("build_self_review_prompt must pass G1 lint");

        assert!(prompt.contains(".tau-proposals/rev-struct01.md"));
        assert!(prompt.contains("## Find"));
        assert!(prompt.contains("## Replace"));
        assert!(prompt.contains("section:"));
        assert!(prompt.contains("never write meta-instructions"));
    }
}
