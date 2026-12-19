//! Shared quota and usage aggregator backing Telegram `/usage`, CLI `tau usage`,
//! HTTP `GET /usage`, and future usage dashboards.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use chrono::DateTime;
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::{debug, warn};

use crate::config::{expand_tilde_str, BackendConfig, BackendKind, ResolvedConfig};
use crate::db::{unix_now, Db};

const AGY_USAGE_TIMEOUT: Duration = Duration::from_secs(12);
const MAX_NOTE_SNIPPET_CHARS: usize = 200;

const KNOWN_WINDOWS: &[&str] = &[
    "Weekly Limit Remaining",
    "Five Hour Limit Remaining",
    "5-Hour Limit Remaining",
    "5 Hour Limit Remaining",
    "Daily Limit Remaining",
    "Hourly Limit Remaining",
    "Monthly Limit Remaining",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaBucket {
    pub provider: String,
    pub window: String,
    pub remaining_pct: u8,
    pub resets_at: String,
}

impl QuotaBucket {
    /// Percentage of quota consumed (`0..=100`), derived from `remaining_pct`.
    pub fn used_pct(&self) -> u8 {
        100u8.saturating_sub(self.remaining_pct.min(100))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CooldownInfo {
    pub backend_id: String,
    pub until_unix: i64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageReport {
    pub hub: String,
    pub collected_at_unix: i64,
    pub buckets: Vec<QuotaBucket>,
    pub cooldowns: Vec<CooldownInfo>,
    pub notes: Vec<String>,
}

/// Strip ANSI escape sequences (CSI/OSC/ESC) and carriage-return or Braille spinner frames.
pub fn strip_ansi_and_spinner(raw: &str) -> String {
    // Normalize CRLF first so `\r\x1b[2K\n` keeps its `\r` after ANSI stripping.
    let normalized = raw.replace("\r\n", "\n");
    let no_ansi = strip_ansi_sequences(&normalized);
    let trimmed = no_ansi.strip_suffix('\n').unwrap_or(&no_ansi);

    if trimmed.is_empty() {
        return String::new();
    }

    let mut out_lines: Vec<&str> = Vec::new();
    for line in trimmed.split('\n') {
        let resolved = if line.contains('\r') {
            let after_cr = line.rsplit('\r').next().unwrap_or("");
            if after_cr.trim().is_empty() {
                continue;
            }
            after_cr
        } else {
            line
        };

        if is_braille_spinner_line(resolved) {
            continue;
        }
        out_lines.push(resolved);
    }

    out_lines.join("\n")
}

/// Parse `agy usage` tabular output into structured [`QuotaBucket`] entries.
pub fn parse_agy_usage_output(raw: &str) -> Vec<QuotaBucket> {
    let cleaned = strip_ansi_and_spinner(raw);
    let mut buckets = Vec::new();

    for raw_line in cleaned.lines() {
        let normalized_line = if raw_line.contains('|') || raw_line.contains('│') {
            raw_line.replace(['|', '│'], "  ")
        } else {
            raw_line.to_string()
        };
        let line = normalized_line.trim();
        if line.is_empty() {
            continue;
        }

        let Some((tok_start, tok_end, remaining_pct)) = find_percent_token(line) else {
            continue;
        };

        let left = line[..tok_start].trim();
        if left.is_empty() {
            continue;
        }

        let (provider, window) = split_provider_and_window(left);
        if provider.is_empty() {
            continue;
        }

        let resets_at = collapse_whitespace(&line[tok_end..]);
        buckets.push(QuotaBucket {
            provider,
            window,
            remaining_pct,
            resets_at,
        });
    }

    buckets
}

/// Format a [`UsageReport`] as crisp, mobile-friendly Markdown for Telegram and CLI output.
pub fn format_usage_telegram(report: &UsageReport) -> String {
    let mut out = String::new();

    if report.hub.is_empty() {
        out.push_str("**Usage & Quotas**\n");
    } else {
        out.push_str(&format!("**Usage & Quotas** (`{}`)\n", report.hub));
    }

    if report.buckets.is_empty() {
        out.push_str("\nNo quota buckets reported.\n");
    } else {
        let mut providers: Vec<&str> = Vec::new();
        for bucket in &report.buckets {
            if !providers.contains(&bucket.provider.as_str()) {
                providers.push(bucket.provider.as_str());
            }
        }

        for provider in providers {
            out.push_str(&format!("\n**{provider}**\n"));
            for bucket in report
                .buckets
                .iter()
                .filter(|b| b.provider.as_str() == provider)
            {
                let used = bucket.used_pct();
                let bar = render_progress_bar(used);
                let label = display_window_label(&bucket.window);
                out.push_str(&format!("• {label}\n"));
                if bucket.resets_at.is_empty() {
                    out.push_str(&format!("  `{bar} {used}% used`\n"));
                } else {
                    out.push_str(&format!(
                        "  `{bar} {used}% used` · resets {}\n",
                        bucket.resets_at
                    ));
                }
            }
        }
    }

    out.push_str("\n**Active Cooldowns**\n");
    if report.cooldowns.is_empty() {
        out.push_str("None active\n");
    } else {
        for cd in &report.cooldowns {
            let remaining_secs = (cd.until_unix - report.collected_at_unix).max(0);
            let dur = format_duration_short(remaining_secs);
            let until_str = format_unix_utc(cd.until_unix);
            if cd.reason.trim().is_empty() {
                out.push_str(&format!(
                    "• `{}`: {dur} left (until {until_str})\n",
                    cd.backend_id
                ));
            } else {
                out.push_str(&format!(
                    "• `{}`: {dur} left (until {until_str}) — {}\n",
                    cd.backend_id,
                    cd.reason.trim()
                ));
            }
        }
    }

    if !report.notes.is_empty() {
        out.push_str("\n**Notes**\n");
        for note in &report.notes {
            out.push_str(&format!("• {note}\n"));
        }
    }

    out.trim_end().to_string()
}

/// Collect a [`UsageReport`] by probing the configured ACP `agy` CLI (bounded by a 12s timeout)
/// and querying active backend cooldowns from SQLite. Never fails the overall report.
pub async fn collect_usage_report(cfg: &ResolvedConfig, db: &Db) -> UsageReport {
    let mut buckets = Vec::new();
    let mut notes = Vec::new();

    match find_agy_acp_backend(cfg) {
        Some((backend_id, cmd_path, backend_cfg)) => {
            probe_agy_usage(
                backend_id,
                &cmd_path,
                backend_cfg,
                &mut buckets,
                &mut notes,
            )
            .await;
        }
        None => {
            notes.push("No ACP agy backend configured; skipped CLI quota probe.".to_string());
        }
    }

    let mut cooldowns = Vec::new();
    match db.list_active_cooldowns().await {
        Ok(rows) => {
            cooldowns = rows
                .into_iter()
                .map(|(backend_id, reason, until_unix)| CooldownInfo {
                    backend_id,
                    until_unix,
                    reason,
                })
                .collect();
            cooldowns.sort_by(|a, b| {
                a.until_unix
                    .cmp(&b.until_unix)
                    .then_with(|| a.backend_id.cmp(&b.backend_id))
            });
        }
        Err(err) => {
            warn!(error = %err, "failed to query active backend cooldowns");
            notes.push(format!("Failed to query active cooldowns: {err}"));
        }
    }

    UsageReport {
        hub: cfg.raw.hub.name.clone(),
        collected_at_unix: unix_now(),
        buckets,
        cooldowns,
        notes,
    }
}

fn find_agy_acp_backend(cfg: &ResolvedConfig) -> Option<(&str, PathBuf, &BackendConfig)> {
    let mut partial_match: Option<(&str, PathBuf, &BackendConfig)> = None;

    for (id, backend) in &cfg.raw.backends {
        if backend.kind != BackendKind::Acp {
            continue;
        }
        let expanded =
            expand_tilde_str(&backend.command).unwrap_or_else(|_| PathBuf::from(&backend.command));
        let basename = expanded
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if basename == "agy" {
            return Some((id.as_str(), expanded, backend));
        }
        if partial_match.is_none() && basename.contains("agy") {
            partial_match = Some((id.as_str(), expanded, backend));
        }
    }

    partial_match
}

async fn probe_agy_usage(
    backend_id: &str,
    cmd_path: &Path,
    backend_cfg: &BackendConfig,
    buckets: &mut Vec<QuotaBucket>,
    notes: &mut Vec<String>,
) {
    let mut cmd = Command::new(cmd_path);
    cmd.arg("usage")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .env(
            crate::update::SERVICE_PID_ENV,
            std::process::id().to_string(),
        );

    for key in ["HOME", "USER", "PATH"] {
        if let Some(val) = backend_cfg.env.get(key) {
            cmd.env(key, val);
        } else if let Ok(val) = std::env::var(key) {
            cmd.env(key, val);
        }
    }

    debug!(backend_id, command = %cmd_path.display(), "probing agy usage");

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            warn!(backend_id, error = %err, "failed to spawn agy usage probe");
            notes.push(format!(
                "Quota probe ({backend_id}) unavailable: failed to spawn {}: {err}",
                cmd_path.display()
            ));
            return;
        }
    };

    let output = match tokio::time::timeout(AGY_USAGE_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => {
            warn!(backend_id, error = %err, "agy usage probe I/O error");
            notes.push(format!("Quota probe ({backend_id}) failed: {err}"));
            return;
        }
        Err(_) => {
            warn!(
                backend_id,
                timeout_secs = AGY_USAGE_TIMEOUT.as_secs(),
                "agy usage probe timed out"
            );
            notes.push(format!(
                "Quota probe ({backend_id}) timed out after {}s.",
                AGY_USAGE_TIMEOUT.as_secs()
            ));
            return;
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let parsed = parse_agy_usage_output(&stdout);
    buckets.extend(parsed);

    if !output.status.success() {
        let code = output
            .status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal".to_string());
        let detail = compact_snippet(&strip_ansi_and_spinner(&stderr));
        if detail.is_empty() {
            notes.push(format!(
                "Quota probe ({backend_id}) exited with status {code}."
            ));
        } else {
            notes.push(format!(
                "Quota probe ({backend_id}) exited with status {code}: {detail}"
            ));
        }
    } else if buckets.is_empty() {
        let detail = compact_snippet(&strip_ansi_and_spinner(&stderr));
        if detail.is_empty() {
            notes.push(format!(
                "Quota probe ({backend_id}) succeeded but returned no quota buckets."
            ));
        } else {
            notes.push(format!(
                "Quota probe ({backend_id}) returned no quota buckets: {detail}"
            ));
        }
    }
}

fn strip_ansi_sequences(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == 0x1b {
            if seg_start < i {
                out.push_str(&input[seg_start..i]);
            }
            i += 1;
            if i >= bytes.len() {
                seg_start = i;
                break;
            }
            match bytes[i] {
                // CSI: ESC [ params intermediates final
                b'[' => {
                    i += 1;
                    while i < bytes.len() && (0x30..=0x3f).contains(&bytes[i]) {
                        i += 1;
                    }
                    while i < bytes.len() && (0x20..=0x2f).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() && (0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                }
                // OSC: ESC ] ... (BEL | ESC \)
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                // Intermediate bytes followed by final byte (e.g. ESC ( B)
                0x20..=0x2f => {
                    while i < bytes.len() && (0x20..=0x2f).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() && (0x30..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                }
                // Two-byte escape sequence
                _ => {
                    i += 1;
                }
            }
            seg_start = i;
        } else {
            i += 1;
        }
    }

    if seg_start < bytes.len() {
        out.push_str(&input[seg_start..]);
    }
    out
}

fn is_braille_spinner_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let Some(first) = trimmed.chars().next() else {
        return false;
    };
    ('\u{2800}'..='\u{28ff}').contains(&first)
}

fn find_percent_token(line: &str) -> Option<(usize, usize, u8)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let end = i;
        if start < end {
            let tok = &line[start..end];
            if let Some(num_str) = tok.strip_suffix('%') {
                if !num_str.is_empty() {
                    if num_str.bytes().all(|b| b.is_ascii_digit()) {
                        if let Ok(val) = num_str.parse::<u32>() {
                            return Some((start, end, val.min(100) as u8));
                        }
                    } else if num_str
                        .bytes()
                        .all(|b| b.is_ascii_digit() || b == b'.')
                        && num_str.bytes().filter(|&b| b == b'.').count() == 1
                    {
                        if let Ok(val) = num_str.parse::<f32>() {
                            if val.is_finite() && val >= 0.0 {
                                return Some((start, end, val.round().clamp(0.0, 100.0) as u8));
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

fn split_provider_and_window(left: &str) -> (String, String) {
    for &pat in KNOWN_WINDOWS {
        if left.len() > pat.len() {
            let split_at = left.len() - pat.len();
            if left.is_char_boundary(split_at)
                && left[split_at..].eq_ignore_ascii_case(pat)
                && left[..split_at].ends_with(char::is_whitespace)
            {
                let provider = collapse_whitespace(&left[..split_at]);
                let window = left[split_at..].trim().to_string();
                if !provider.is_empty() {
                    return (provider, window);
                }
            }
        }
    }

    let cols = split_double_space_columns(left);
    if cols.len() >= 2 {
        let provider = cols[0].clone();
        let window = cols[1..].join(" ");
        return (provider, window);
    }

    (collapse_whitespace(left), String::new())
}

fn split_double_space_columns(s: &str) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut space_run = 0usize;

    for ch in s.chars() {
        if ch == '\t' {
            if !cur.trim().is_empty() {
                cols.push(cur.trim().to_string());
                cur.clear();
            }
            space_run = 0;
        } else if ch == ' ' {
            space_run += 1;
            if space_run >= 2 {
                if !cur.trim().is_empty() {
                    cols.push(cur.trim().to_string());
                    cur.clear();
                }
            } else {
                cur.push(' ');
            }
        } else {
            space_run = 0;
            cur.push(ch);
        }
    }

    if !cur.trim().is_empty() {
        cols.push(cur.trim().to_string());
    }
    cols
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_snippet(s: &str) -> String {
    let flat = collapse_whitespace(s);
    if flat.chars().count() <= MAX_NOTE_SNIPPET_CHARS {
        flat
    } else {
        let truncated: String = flat.chars().take(MAX_NOTE_SNIPPET_CHARS).collect();
        format!("{truncated}...")
    }
}

fn display_window_label(window: &str) -> &str {
    let trimmed = window.trim();
    if trimmed.is_empty() {
        return "Quota";
    }
    const SUFFIX: &str = " remaining";
    let stripped = if trimmed.len() >= SUFFIX.len() {
        let split_at = trimmed.len() - SUFFIX.len();
        if trimmed.is_char_boundary(split_at)
            && trimmed[split_at..].eq_ignore_ascii_case(SUFFIX)
        {
            trimmed[..split_at].trim_end()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    if stripped.is_empty() {
        "Quota"
    } else {
        stripped
    }
}

fn render_progress_bar(pct: u8) -> String {
    let clamped = pct.min(100) as usize;
    let filled = ((clamped + 5) / 10).min(10);
    let empty = 10 - filled;
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

fn format_duration_short(secs: i64) -> String {
    let total = secs.max(0);
    let hours = total / 3600;
    let mins = (total % 3600) / 60;
    let rem_secs = total % 60;

    if hours > 0 {
        if mins > 0 {
            format!("{hours}h {mins}m")
        } else {
            format!("{hours}h")
        }
    } else if mins > 0 {
        if rem_secs > 0 {
            format!("{mins}m {rem_secs}s")
        } else {
            format!("{mins}m")
        }
    } else {
        format!("{rem_secs}s")
    }
}

fn format_unix_utc(unix_ts: i64) -> String {
    DateTime::from_timestamp(unix_ts, 0)
        .map(|dt| dt.format("%Y-%m-%d %H:%M UTC").to_string())
        .unwrap_or_else(|| format!("unix {unix_ts}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{HubConfig, SecurityConfig, TauConfig};
    use std::collections::BTreeMap;

    #[test]
    fn strip_ansi_and_spinner_cleans_csi_osc_and_cr_frames() {
        let raw = "\x1b[?25l\x1b[36m⠋ Fetching usage...\x1b[0m\r\x1b[2K\
                   \x1b[36m⠙ Fetching usage...\x1b[0m\r\x1b[2K\x1b[?25h\
                   \x1b[1;32mGemini Models\x1b[0m          Weekly Limit Remaining     95%  2026-12-20 16:42 CST\r\n\
                   \x1b]0;agy usage\x07Claude and GPT models  Five Hour Limit Remaining  96%  2026-12-16 15:28 CST\n";

        let cleaned = strip_ansi_and_spinner(raw);
        assert_eq!(
            cleaned,
            "Gemini Models          Weekly Limit Remaining     95%  2026-12-20 16:42 CST\n\
             Claude and GPT models  Five Hour Limit Remaining  96%  2026-12-16 15:28 CST"
        );
    }

    #[test]
    fn strip_ansi_and_spinner_discards_cleared_spinner_lines() {
        let raw = "⠋ Fetching usage...\r\x1b[2K\n⠙ Still loading...\nActual line\n";
        assert_eq!(strip_ansi_and_spinner(raw), "Actual line");
    }

    #[test]
    fn parse_agy_usage_output_parses_standard_table() {
        let sample = "\
⠋ Fetching usage...\r\x1b[2K\
Model                  Window                     Remaining  Resets At\n\
-------------------------------------------------------------------------------\n\
Gemini Models          Weekly Limit Remaining     95%  2026-12-20 16:42 CST\n\
Gemini Models          Five Hour Limit Remaining  79%  2026-12-16 13:53 CST\n\
Claude and GPT models  Weekly Limit Remaining     98%  2026-12-23 10:28 CST\n\
Claude and GPT models  Five Hour Limit Remaining  96%  2026-12-16 15:28 CST\n";

        let buckets = parse_agy_usage_output(sample);
        assert_eq!(
            buckets,
            vec![
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 95,
                    resets_at: "2026-12-20 16:42 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 79,
                    resets_at: "2026-12-16 13:53 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 98,
                    resets_at: "2026-12-23 10:28 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 96,
                    resets_at: "2026-12-16 15:28 CST".to_string(),
                },
            ]
        );
    }

    #[test]
    fn parse_agy_usage_output_handles_custom_windows_and_pipe_tables() {
        let sample = "\
│ Example Provider │ Rolling 24h Quota │ 42% │ 2026-12-17 00:00 UTC │\n\
Single Space Provider Weekly Limit Remaining 100% 2026-12-24 00:00 UTC\n";

        let buckets = parse_agy_usage_output(sample);
        assert_eq!(
            buckets,
            vec![
                QuotaBucket {
                    provider: "Example Provider".to_string(),
                    window: "Rolling 24h Quota".to_string(),
                    remaining_pct: 42,
                    resets_at: "2026-12-17 00:00 UTC".to_string(),
                },
                QuotaBucket {
                    provider: "Single Space Provider".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 100,
                    resets_at: "2026-12-24 00:00 UTC".to_string(),
                },
            ]
        );
    }

    #[test]
    fn format_usage_telegram_renders_bars_cooldowns_and_notes() {
        let report = UsageReport {
            hub: "demo-hub".to_string(),
            collected_at_unix: 1_797_446_400,
            buckets: vec![
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 69,
                    resets_at: "2026-12-16 13:53 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Weekly Limit remaining".to_string(),
                    remaining_pct: 20,
                    resets_at: "2026-12-20 16:42 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 100,
                    resets_at: String::new(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 0,
                    resets_at: "2026-12-23 10:28 CST".to_string(),
                },
            ],
            cooldowns: vec![CooldownInfo {
                backend_id: "agy_primary".to_string(),
                until_unix: 1_797_447_330,
                reason: "rate_limited".to_string(),
            }],
            notes: vec!["Sample probe note".to_string()],
        };

        assert_eq!(report.buckets[0].used_pct(), 31);
        assert_eq!(report.buckets[1].used_pct(), 80);
        assert_eq!(report.buckets[2].used_pct(), 0);
        assert_eq!(report.buckets[3].used_pct(), 100);

        let rendered = format_usage_telegram(&report);
        assert!(rendered.contains("**Usage & Quotas** (`demo-hub`)"));
        assert!(rendered.contains("**Gemini Models**"));
        assert!(rendered.contains("• Five Hour Limit\n  `███░░░░░░░ 31% used` · resets 2026-12-16 13:53 CST"));
        assert!(rendered.contains("• Weekly Limit\n  `████████░░ 80% used` · resets 2026-12-20 16:42 CST"));
        assert!(rendered.contains("• Five Hour Limit\n  `░░░░░░░░░░ 0% used`\n"));
        assert!(rendered.contains("• Weekly Limit\n  `██████████ 100% used` · resets 2026-12-23 10:28 CST"));
        assert!(!rendered.contains("Remaining"));
        assert!(!rendered.contains("remaining"));
        assert!(rendered.contains("**Active Cooldowns**"));
        assert!(rendered.contains("`agy_primary`: 15m 30s left"));
        assert!(rendered.contains("rate_limited"));
        assert!(rendered.contains("**Notes**\n• Sample probe note"));
    }

    #[test]
    fn format_usage_telegram_shows_none_active_when_no_cooldowns() {
        let report = UsageReport {
            hub: "demo-hub".to_string(),
            collected_at_unix: 1_797_446_400,
            buckets: vec![],
            cooldowns: vec![],
            notes: vec![],
        };

        let rendered = format_usage_telegram(&report);
        assert!(rendered.contains("No quota buckets reported."));
        assert!(rendered.contains("**Active Cooldowns**\nNone active"));
        assert!(!rendered.contains("**Notes**"));
    }

    #[tokio::test]
    async fn collect_usage_report_runs_mock_agy_and_reads_cooldowns() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("agy");
        std::fs::write(
            &script_path,
            "#!/bin/sh\n\
             if [ \"$1\" = \"usage\" ]; then\n\
               printf '\\033[36m⠋ Fetching usage...\\033[0m\\r\\033[2K'\n\
               printf 'Gemini Models          Five Hour Limit Remaining  79%%  2026-12-16 13:53 CST\\n'\n\
             fi\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();

        let db_path = dir.path().join("state.db");
        let db = Db::open(&db_path).unwrap();
        db.set_backend_cooldown(
            "acp_agy".to_string(),
            "rate_limit".to_string(),
            600,
        )
        .await
        .unwrap();

        let mut backends = BTreeMap::new();
        backends.insert(
            "acp_agy".to_string(),
            BackendConfig {
                kind: BackendKind::Acp,
                command: script_path.to_string_lossy().to_string(),
                args: vec![],
                protocol: None,
                acp_model: None,
                acp_thought_level: None,
                acp_mode: None,
                cooldown_secs_on_rate_limit: 1800,
                daily_turn_budget: None,
                allowed_origins: vec!["telegram".to_string()],
                env: BTreeMap::new(),
                permissions: None,
            },
        );

        let raw_cfg = TauConfig {
            hub: HubConfig {
                name: "test-hub".to_string(),
                state_db: db_path.to_string_lossy().to_string(),
                log_level: "info".to_string(),
                timezone: "UTC".to_string(),
                quiet_hours_start: "23:00".to_string(),
                quiet_hours_end: "05:00".to_string(),
                max_warm_processes: 2,
                process_idle_ttl_secs: 1800,
                max_background_workers: 2,
                update_job_wait_secs: 600,
                update_repo: None,
                update_source: None,
                service_name: None,
                codesign_identity: None,
                auto_update: false,
                auto_update_hour: 4,
                auto_update_jitter_mins: 15,
            },
            security: SecurityConfig {
                allowed_telegram_user_ids: vec![10001],
                gateway_secrets_file: None,
                forbidden_workspace_prefixes: vec![],
            },
            http: None,
            backends,
            profiles: BTreeMap::new(),
            kanban: None,
            memory: Default::default(),
            browser: None,
            peers: BTreeMap::new(),
        };
        let cfg = ResolvedConfig::from_raw(raw_cfg).unwrap();

        let report = collect_usage_report(&cfg, &db).await;
        assert_eq!(report.hub, "test-hub");
        assert_eq!(report.buckets.len(), 1);
        assert_eq!(report.buckets[0].provider, "Gemini Models");
        assert_eq!(report.buckets[0].window, "Five Hour Limit Remaining");
        assert_eq!(report.buckets[0].remaining_pct, 79);
        assert_eq!(report.buckets[0].resets_at, "2026-12-16 13:53 CST");
        assert_eq!(report.cooldowns.len(), 1);
        assert_eq!(report.cooldowns[0].backend_id, "acp_agy");
        assert_eq!(report.cooldowns[0].reason, "rate_limit");
        assert!(report.notes.is_empty());
    }

    #[tokio::test]
    async fn collect_usage_report_degrades_gracefully_without_agy_backend() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let db = Db::open(&db_path).unwrap();

        let raw_cfg = TauConfig {
            hub: HubConfig {
                name: "empty-hub".to_string(),
                state_db: db_path.to_string_lossy().to_string(),
                log_level: "info".to_string(),
                timezone: "UTC".to_string(),
                quiet_hours_start: "23:00".to_string(),
                quiet_hours_end: "05:00".to_string(),
                max_warm_processes: 2,
                process_idle_ttl_secs: 1800,
                max_background_workers: 2,
                update_job_wait_secs: 600,
                update_repo: None,
                update_source: None,
                service_name: None,
                codesign_identity: None,
                auto_update: false,
                auto_update_hour: 4,
                auto_update_jitter_mins: 15,
            },
            security: SecurityConfig {
                allowed_telegram_user_ids: vec![10001],
                gateway_secrets_file: None,
                forbidden_workspace_prefixes: vec![],
            },
            http: None,
            backends: BTreeMap::new(),
            profiles: BTreeMap::new(),
            kanban: None,
            memory: Default::default(),
            browser: None,
            peers: BTreeMap::new(),
        };
        let cfg = ResolvedConfig::from_raw(raw_cfg).unwrap();

        let report = collect_usage_report(&cfg, &db).await;
        assert_eq!(report.hub, "empty-hub");
        assert!(report.buckets.is_empty());
        assert!(report.cooldowns.is_empty());
        assert_eq!(report.notes.len(), 1);
        assert!(report.notes[0].contains("No ACP agy backend configured"));
    }
}
