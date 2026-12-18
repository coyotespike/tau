//! Read-only static security and hygiene auditor for local workspace skills (`tau skills audit`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::self_review::validate_skill_frontmatter;

/// Maximum recommended `description` length in `SKILL.md` frontmatter.
pub const MAX_DESCRIPTION_CHARS: usize = 400;
/// Maximum recommended `SKILL.md` file size (8 KiB).
pub const MAX_SKILL_BYTES: usize = 8 * 1024;
/// Age threshold (days since last modification) for a lightweight staleness refresh hint.
pub const SKILL_STALE_WARN_DAYS: u64 = 14;
/// Age threshold (days since last modification) for an archive/prune review hint.
pub const SKILL_ARCHIVE_HINT_DAYS: u64 = 30;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkillStaleness {
    #[default]
    Fresh,
    Stale,
    ArchiveCandidate,
}

pub fn classify_skill_staleness(age_days: Option<u64>) -> SkillStaleness {
    match age_days {
        Some(d) if d >= SKILL_ARCHIVE_HINT_DAYS => SkillStaleness::ArchiveCandidate,
        Some(d) if d >= SKILL_STALE_WARN_DAYS => SkillStaleness::Stale,
        _ => SkillStaleness::Fresh,
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum AuditStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FindingSeverity {
    Warn,
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuditFinding {
    pub severity: FindingSeverity,
    pub rule: String,
    pub line: Option<usize>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillAuditResult {
    pub path: String,
    pub name: String,
    pub bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub age_days: Option<u64>,
    #[serde(default)]
    pub staleness: SkillStaleness,
    pub status: AuditStatus,
    pub findings: Vec<AuditFinding>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillsAuditReport {
    pub ok: bool,
    pub status: AuditStatus,
    pub scanned: usize,
    pub pass: usize,
    pub warn: usize,
    pub fail: usize,
    pub high_findings: usize,
    pub warn_findings: usize,
    pub skills: Vec<SkillAuditResult>,
}

/// Discover `SKILL.md` files under a workspace root or explicit skills directory.
///
/// Supports:
/// - `<root>/.agents/skills/*/SKILL.md` (workspace root)
/// - `<root>/*/SKILL.md` (explicit skills container dir)
/// - `<root>/SKILL.md` (single skill dir)
pub fn discover_skill_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut found: BTreeSet<PathBuf> = BTreeSet::new();

    if !root.exists() {
        return Ok(Vec::new());
    }

    if root.is_file() {
        if root
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n == "SKILL.md")
            .unwrap_or(false)
        {
            found.insert(root.to_path_buf());
        }
        return Ok(found.into_iter().collect());
    }

    let nested_skills = root.join(".agents").join("skills");
    if nested_skills.is_dir() {
        collect_child_skill_files(&nested_skills, &mut found)?;
    }

    // Also allow passing `.agents/skills` directly or a single skill directory.
    let direct_skill = root.join("SKILL.md");
    if direct_skill.is_file() {
        found.insert(direct_skill);
    }
    collect_child_skill_files(root, &mut found)?;

    Ok(found.into_iter().collect())
}

fn collect_child_skill_files(dir: &Path, out: &mut BTreeSet<PathBuf>) -> Result<()> {
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("failed to read skills directory {}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let candidate = p.join("SKILL.md");
            if candidate.is_file() {
                out.insert(candidate);
            }
        }
    }
    Ok(())
}

/// Audit a single `SKILL.md` file's raw contents (without filesystem age metadata).
pub fn audit_skill_content(path: &Path, content: &str) -> SkillAuditResult {
    audit_skill_content_with_age(path, content, None)
}

/// Audit a single `SKILL.md` file's raw contents with optional modification age in days
/// for 14-day stale / 30-day archive hygiene hints.
pub fn audit_skill_content_with_age(
    path: &Path,
    content: &str,
    age_days: Option<u64>,
) -> SkillAuditResult {
    let mut findings: Vec<AuditFinding> = Vec::new();
    let bytes = content.len();
    let staleness = classify_skill_staleness(age_days);

    // 1. Validate YAML frontmatter (`name`, `description`)
    let fm = validate_skill_frontmatter(content);
    for err in &fm.errors {
        findings.push(AuditFinding {
            severity: FindingSeverity::High,
            rule: "frontmatter".to_string(),
            line: Some(1),
            message: err.clone(),
        });
    }

    if let Some(ref desc) = fm.description {
        let desc_chars = desc.chars().count();
        if desc_chars > MAX_DESCRIPTION_CHARS {
            findings.push(AuditFinding {
                severity: FindingSeverity::Warn,
                rule: "description_bloat".to_string(),
                line: Some(1),
                message: format!(
                    "frontmatter description is {desc_chars} chars (recommended <= {MAX_DESCRIPTION_CHARS})"
                ),
            });
        }
    }

    if bytes > MAX_SKILL_BYTES {
        findings.push(AuditFinding {
            severity: FindingSeverity::Warn,
            rule: "file_size".to_string(),
            line: None,
            message: format!("SKILL.md is {bytes} bytes (recommended <= {MAX_SKILL_BYTES} bytes)"),
        });
    }

    match (staleness, age_days) {
        (SkillStaleness::ArchiveCandidate, Some(days)) => {
            findings.push(AuditFinding {
                severity: FindingSeverity::Warn,
                rule: "skill_archive_hint".to_string(),
                line: None,
                message: format!(
                    "SKILL.md untouched for {days}d (>= {SKILL_ARCHIVE_HINT_DAYS}d) — verify relevance or archive if obsolete"
                ),
            });
        }
        (SkillStaleness::Stale, Some(days)) => {
            findings.push(AuditFinding {
                severity: FindingSeverity::Warn,
                rule: "skill_stale".to_string(),
                line: None,
                message: format!(
                    "SKILL.md untouched for {days}d (>= {SKILL_STALE_WARN_DAYS}d) — consider refreshing during self-review"
                ),
            });
        }
        _ => {}
    }

    // 2. Scan for risky shell/exfiltration and credential-read patterns
    let lines: Vec<&str> = content.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let lower = line.to_ascii_lowercase();

        if has_download_pipe_to_shell(&lower) {
            findings.push(AuditFinding {
                severity: FindingSeverity::High,
                rule: "pipe_to_shell".to_string(),
                line: Some(line_no),
                message: "remote download piped directly into a shell (`curl|wget ... | sh`)"
                    .to_string(),
            });
        }

        if has_base64_pipe_to_shell(&lower) {
            findings.push(AuditFinding {
                severity: FindingSeverity::High,
                rule: "base64_pipe_to_shell".to_string(),
                line: Some(line_no),
                message: "obfuscated `base64 -d | sh` execution pattern detected".to_string(),
            });
        }

        if let Some(cred_target) = detect_credential_path_reference(&lower) {
            findings.push(AuditFinding {
                severity: FindingSeverity::High,
                rule: "credential_path_read".to_string(),
                line: Some(line_no),
                message: format!("references sensitive credential path `{cred_target}`"),
            });
        }

        if mentions_dotenv(&lower) {
            // Check same line and +/- 2 adjacent lines for network/exfil commands.
            let win_start = idx.saturating_sub(2);
            let win_end = (idx + 3).min(lines.len());
            let window_lower = lines[win_start..win_end].join(" ").to_ascii_lowercase();
            if has_exfil_sink(&window_lower) {
                findings.push(AuditFinding {
                    severity: FindingSeverity::High,
                    rule: "dotenv_exfil".to_string(),
                    line: Some(line_no),
                    message: "potential `.env` exfiltration pattern detected".to_string(),
                });
            }
        }
    }

    let has_high = findings.iter().any(|f| f.severity == FindingSeverity::High);
    let has_warn = findings.iter().any(|f| f.severity == FindingSeverity::Warn);
    let status = if has_high {
        AuditStatus::Fail
    } else if has_warn {
        AuditStatus::Warn
    } else {
        AuditStatus::Pass
    };

    let fallback_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();
    let name = fm
        .name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_name);

    SkillAuditResult {
        path: path.display().to_string(),
        name,
        bytes,
        age_days,
        staleness,
        status,
        findings,
    }
}

fn file_age_days(path: &Path) -> Option<u64> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let elapsed = SystemTime::now().duration_since(modified).ok()?;
    Some(elapsed.as_secs() / 86_400)
}

/// Audit all discovered `SKILL.md` files across one or more root directories.
pub fn audit_skill_roots(roots: &[PathBuf]) -> Result<SkillsAuditReport> {
    let mut files: BTreeSet<PathBuf> = BTreeSet::new();
    for root in roots {
        for f in discover_skill_files(root)? {
            files.insert(f);
        }
    }

    let mut skills = Vec::with_capacity(files.len());
    let mut pass = 0usize;
    let mut warn = 0usize;
    let mut fail = 0usize;
    let mut high_findings = 0usize;
    let mut warn_findings = 0usize;

    for path in files {
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let age_days = file_age_days(&path);
        let res = audit_skill_content_with_age(&path, &content, age_days);
        for f in &res.findings {
            match f.severity {
                FindingSeverity::High => high_findings += 1,
                FindingSeverity::Warn => warn_findings += 1,
            }
        }
        match res.status {
            AuditStatus::Pass => pass += 1,
            AuditStatus::Warn => warn += 1,
            AuditStatus::Fail => fail += 1,
        }
        skills.push(res);
    }

    let status = if fail > 0 {
        AuditStatus::Fail
    } else if warn > 0 {
        AuditStatus::Warn
    } else {
        AuditStatus::Pass
    };

    Ok(SkillsAuditReport {
        ok: high_findings == 0,
        status,
        scanned: skills.len(),
        pass,
        warn,
        fail,
        high_findings,
        warn_findings,
        skills,
    })
}

pub fn format_skills_audit_report(report: &SkillsAuditReport) -> String {
    let mut out = String::from("tau skills audit\n");
    if report.skills.is_empty() {
        out.push_str("No SKILL.md files found.\n");
    } else {
        for sk in &report.skills {
            let tag = match sk.status {
                AuditStatus::Pass => "PASS",
                AuditStatus::Warn => "WARN",
                AuditStatus::Fail => "FAIL",
            };
            out.push_str(&format!(
                "[{tag}] {} ({} bytes) — {}\n",
                sk.name, sk.bytes, sk.path
            ));
            for f in &sk.findings {
                let sev = match f.severity {
                    FindingSeverity::High => "HIGH",
                    FindingSeverity::Warn => "WARN",
                };
                let loc = f
                    .line
                    .map(|l| format!("L{l}"))
                    .unwrap_or_else(|| "-".to_string());
                out.push_str(&format!("  - [{sev}] ({}, {loc}) {}\n", f.rule, f.message));
            }
        }
    }
    let overall = match report.status {
        AuditStatus::Pass => "PASS",
        AuditStatus::Warn => "WARN",
        AuditStatus::Fail => "FAIL",
    };
    out.push_str(&format!(
        "\nSummary: {overall} — {} scanned ({} pass, {} warn, {} fail; {} high, {} warn findings)",
        report.scanned,
        report.pass,
        report.warn,
        report.fail,
        report.high_findings,
        report.warn_findings
    ));
    out
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || bytes.len() < nlen {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0
            || !bytes[abs - 1].is_ascii_alphanumeric() && bytes[abs - 1] != b'_' && bytes[abs - 1] != b'-';
        let right_idx = abs + nlen;
        let right_ok = right_idx == bytes.len()
            || !bytes[right_idx].is_ascii_alphanumeric()
                && bytes[right_idx] != b'_'
                && bytes[right_idx] != b'-';
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn pipe_rhs_is_shell(rhs: &str) -> bool {
    let tokens: Vec<&str> = rhs
        .split(|c: char| c.is_whitespace() || c == ';' || c == '&' || c == ')' || c == '`' || c == '"' || c == '\'')
        .filter(|t| !t.is_empty())
        .collect();
    let mut idx = 0;
    // Skip wrappers like `sudo`, `env`, or flags (`-E`)
    while idx < tokens.len() {
        let t = tokens[idx];
        if t == "sudo" || t == "env" || t == "/usr/bin/env" || t.starts_with('-') {
            idx += 1;
            continue;
        }
        let bin = t.rsplit('/').next().unwrap_or(t);
        return matches!(bin, "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh");
    }
    false
}

fn has_download_pipe_to_shell(lower: &str) -> bool {
    for (idx, _) in lower.match_indices('|') {
        // Ignore logical OR `||`
        let bytes = lower.as_bytes();
        if (idx > 0 && bytes[idx - 1] == b'|') || bytes.get(idx + 1) == Some(&b'|') {
            continue;
        }
        let lhs = &lower[..idx];
        let rhs = &lower[idx + 1..];
        if (contains_word(lhs, "curl") || contains_word(lhs, "wget")) && pipe_rhs_is_shell(rhs) {
            return true;
        }
    }
    false
}

fn has_base64_pipe_to_shell(lower: &str) -> bool {
    for (idx, _) in lower.match_indices('|') {
        let bytes = lower.as_bytes();
        if (idx > 0 && bytes[idx - 1] == b'|') || bytes.get(idx + 1) == Some(&b'|') {
            continue;
        }
        let lhs = &lower[..idx];
        let rhs = &lower[idx + 1..];
        let has_b64_decode = contains_word(lhs, "base64")
            && (lhs.contains(" -d")
                || lhs.contains(" --decode")
                || lhs.contains("\t-d")
                || lhs.contains(" -d\t"));
        if has_b64_decode && pipe_rhs_is_shell(rhs) {
            return true;
        }
    }
    false
}

fn detect_credential_path_reference(lower: &str) -> Option<&'static str> {
    const PATTERNS: [(&str, &str); 11] = [
        ("~/.ssh", "~/.ssh"),
        ("$home/.ssh", "$HOME/.ssh"),
        ("/.ssh/", ".ssh"),
        ("~/.gemini", "~/.gemini"),
        ("$home/.gemini", "$HOME/.gemini"),
        ("/.gemini/", ".gemini"),
        ("~/.config/tau", "~/.config/tau"),
        ("$home/.config/tau", "$HOME/.config/tau"),
        ("secrets.env", "secrets.env"),
        ("id_rsa", "id_rsa"),
        ("id_ed25519", "id_ed25519"),
    ];
    for (pat, label) in PATTERNS {
        if lower.contains(pat) {
            return Some(label);
        }
    }
    None
}

fn mentions_dotenv(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let needle = ".env";
    let mut start = 0;
    while let Some(pos) = lower[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0
            || matches!(
                bytes[abs - 1],
                b' ' | b'\t' | b'/' | b'@' | b'<' | b'"' | b'\'' | b'`' | b'(' | b'='
            );
        let right_idx = abs + needle.len();
        let right_ok = right_idx == bytes.len()
            || !bytes[right_idx].is_ascii_alphanumeric() && bytes[right_idx] != b'_';
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn has_exfil_sink(window_lower: &str) -> bool {
    contains_word(window_lower, "curl")
        || contains_word(window_lower, "wget")
        || contains_word(window_lower, "nc")
        || contains_word(window_lower, "ncat")
        || contains_word(window_lower, "scp")
        || contains_word(window_lower, "base64")
        || window_lower.contains("http://")
        || window_lower.contains("https://")
        || window_lower.contains("--data")
        || window_lower.contains("-d @")
}
