//! Read-only operator diagnostics (`tau doctor`) and native turn telemetry aggregation (`tau insights`).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, watch};

use crate::agy_perms::resolve_effective_plan_for_turn;
use crate::backend::acp::AcpBackend;
use crate::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, SessionOverrides, TurnSink,
    TurnView,
};
use crate::builtin_skills::{
    audit_builtin_skills, check_shorts_prereqs, venv_setup_command, BuiltinSkillProfileAudit,
    ShortsPrereqStatus,
};
use crate::claude_perms::{
    filter_claude_allowlisted_args, resolve_claude_plan_for_turn, strip_claude_permission_flags,
};
use crate::config::{
    check_workspace_not_forbidden, expand_tilde, expand_tilde_str, AgyPermissionMode,
    BackendConfig, ProfileConfig, ResolvedConfig,
};
use crate::db::{unix_now, Db, TurnMetricRow};
use crate::memory::{inspect_workspace_budgets, resolve_optional_board_db};
use crate::selfcheck::{run_orchestrator_selfcheck, SelfCheckFinding, SelfCheckSeverity};
use crate::workspace_docs::{audit_workspace_docs, ManagedBlockAuditStatus};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorReport {
    pub ok: bool,
    pub pass: usize,
    pub warn: usize,
    pub fail: usize,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    pub fn from_checks(checks: Vec<DoctorCheck>) -> Self {
        let mut pass = 0;
        let mut warn = 0;
        let mut fail = 0;
        for c in &checks {
            match c.status {
                CheckStatus::Pass => pass += 1,
                CheckStatus::Warn => warn += 1,
                CheckStatus::Fail => fail += 1,
            }
        }
        Self {
            ok: fail == 0,
            pass,
            warn,
            fail,
            checks,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackendInsight {
    pub turns: usize,
    pub ok: usize,
    pub errors: usize,
    pub timeouts: usize,
    pub cancelled: usize,
    pub rate_limited: usize,
    pub cooldown_hits: usize,
    pub median_duration_ms: u64,
    pub p95_duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InsightsReport {
    pub days: u32,
    pub total_turns: usize,
    pub ok_turns: usize,
    pub error_turns: usize,
    pub timeout_turns: usize,
    pub cancelled_turns: usize,
    pub rate_limited_turns: usize,
    pub success_rate_pct: f64,
    pub error_rate_pct: f64,
    pub timeout_rate_pct: f64,
    pub median_duration_ms: u64,
    pub p95_duration_ms: u64,
    pub cooldown_hits: usize,
    pub by_backend: BTreeMap<String, BackendInsight>,
    pub by_profile: BTreeMap<String, usize>,
    pub by_origin: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bug_skew: Option<crate::insights::BugSkewReport>,
}

/// Run the full read-only `tau doctor` audit against `config_path`.
pub async fn run_doctor(config_path: &Path) -> DoctorReport {
    run_doctor_with_options(config_path, false).await
}

/// Run `tau doctor` against `config_path`, optionally running opt-in live instruction-delivery
/// probes (`probe_instructions = true`) against configured interactive backends.
pub async fn run_doctor_with_options(
    config_path: &Path,
    probe_instructions: bool,
) -> DoctorReport {
    let mut checks = Vec::new();

    // 1. config.toml parse & validation
    let expanded_cfg = match expand_tilde(config_path) {
        Ok(p) => p,
        Err(err) => {
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Fail,
                detail: format!("failed to expand config path: {err}"),
            });
            return DoctorReport::from_checks(checks);
        }
    };

    let cfg = match ResolvedConfig::load(&expanded_cfg) {
        Ok(c) => {
            let enabled_count = c.raw.profiles.values().filter(|p| p.enabled).count();
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Pass,
                detail: format!(
                    "valid ({}, hub='{}', backends={}, enabled_profiles={})",
                    expanded_cfg.display(),
                    c.raw.hub.name,
                    c.raw.backends.len(),
                    enabled_count
                ),
            });
            c
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Fail,
                detail: format!("{}: {err:#}", expanded_cfg.display()),
            });
            return DoctorReport::from_checks(checks);
        }
    };

    // 2. secrets.env exists & Unix mode 0600
    checks.push(check_secrets_file(&cfg));

    // 3. Workspace symlinks (GEMINI.md/CLAUDE.md -> AGENTS.md) & forbidden-prefix check
    checks.push(check_workspaces(&cfg));

    // 3b. Managed workspace instruction blocks (GEMINI.md / CLAUDE.md) version & capability freshness
    checks.push(check_workspace_docs(&cfg));

    // 3b2. Static Claude instruction-delivery verification (--append-system-prompt-file)
    if let Some(claude_inst_check) = check_claude_instruction_delivery(&cfg) {
        checks.push(claude_inst_check);
    }

    // 3b3. OpenRouter backends: pinned slug/route and API key presence (never printed)
    if let Some(or_check) = check_openrouter_backends(&cfg) {
        checks.push(or_check);
    }

    // 3c. Built-in Tau skills (short-brief-video) sync state & uv/ffmpeg/.venv readiness
    checks.push(check_builtin_skills(&cfg));

    // 4. Vendor CLI binaries reachable (agy, claude, codex as configured)
    checks.push(check_backend_binaries(&cfg));

    // 5. SQLite PRAGMA quick_check & WAL mode (tau.sqlite, board.sqlite if present, memory.sqlite)
    checks.push(check_sqlite_health(&cfg));

    // 6. Memory/constitution budget warnings
    checks.push(check_memory_budgets(&cfg));

    // 6b. Orchestrator self-check per profile backend (memory-write rule simulation + injected
    //     hint commands parse with the real CLI)
    checks.push(check_orchestrator_selfcheck(&cfg));

    // 7. Service/HTTP `/health` reachability if http.enabled
    if let Some(ref http_cfg) = cfg.raw.http {
        if http_cfg.enabled {
            checks.push(check_http_health(&http_cfg.bind).await);
        }
    }

    // 8. Optional embedding endpoint check (only if provider != "none")
    let emb_provider = cfg
        .raw
        .memory
        .embeddings
        .provider
        .trim()
        .to_ascii_lowercase();
    if !emb_provider.is_empty() && emb_provider != "none" {
        checks.push(
            check_embedding_endpoint(
                &emb_provider,
                cfg.raw.memory.embeddings.endpoint.as_deref().unwrap_or(""),
            )
            .await,
        );
    }

    // 9. Optional [browser] CDP `/json/version` health check (only if browser.cdp_url is configured)
    if let Some(cdp_url) = cfg
        .raw
        .browser
        .as_ref()
        .and_then(|b| b.cdp_url.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        checks.push(check_browser_cdp(cdp_url).await);
    }

    // 10. Optional [peers.*] token presence check (non-blocking WARN if env missing; never prints values)
    if !cfg.raw.peers.is_empty() {
        checks.push(check_peers(&cfg));
    }

    // 11. Optional built-in daily auto-update configuration & state check (only when auto_update = true)
    if cfg.raw.hub.auto_update {
        checks.push(check_auto_update(&cfg));
    }

    // 12. Opt-in live instruction-delivery probes (--probe-instructions; off by default)
    if probe_instructions {
        checks.extend(run_instruction_probes(&cfg).await);
    }

    let report = DoctorReport::from_checks(checks);

    // Phase 1 self-healing: record doctor check outcomes (`doctor:<check>` WARN/FAIL files card;
    // 2 consecutive OK runs auto-close).
    if cfg.raw.self_heal.mode.detect_enabled() {
        if let Ok(db) = Db::open(&cfg.state_db_path) {
            let board = cfg
                .resolve_board_db_path()
                .ok()
                .and_then(|p| crate::board::BoardStore::open(&p).ok());
            let usernames = crate::report::collect_current_os_usernames();
            for check in &report.checks {
                let is_ok = check.status == CheckStatus::Pass;
                let _ = crate::bugs::record_doctor_check_outcome(
                    &db,
                    board.as_ref(),
                    &check.name,
                    is_ok,
                    &check.detail,
                    &usernames,
                )
                .await;
            }
        }
    }

    report
}

fn check_secrets_file(cfg: &ResolvedConfig) -> DoctorCheck {
    let Some(ref raw_path) = cfg.raw.security.gateway_secrets_file else {
        return DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Warn,
            detail: "security.gateway_secrets_file is not configured (relying on process env)"
                .to_string(),
        };
    };

    let Ok(path) = expand_tilde_str(raw_path) else {
        return DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Fail,
            detail: format!("could not expand gateway_secrets_file '{raw_path}'"),
        };
    };

    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(_) => {
            return DoctorCheck {
                name: "secrets_env".to_string(),
                status: CheckStatus::Fail,
                detail: format!("secrets file missing: {}", path.display()),
            };
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode != 0o600 {
            return DoctorCheck {
                name: "secrets_env".to_string(),
                status: CheckStatus::Fail,
                detail: format!(
                    "{} has mode {:04o} (expected 0600; run `chmod 600 {}`)",
                    path.display(),
                    mode,
                    path.display()
                ),
            };
        }
        DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{} exists (mode 0600)", path.display()),
        }
    }

    #[cfg(not(unix))]
    {
        let _ = meta;
        DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{} exists", path.display()),
        }
    }
}

fn check_workspaces(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut checked = 0usize;

    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        checked += 1;
        let Ok(ws) = expand_tilde_str(&pcfg.workspace) else {
            fails.push(format!("{name}: failed to expand workspace"));
            continue;
        };
        if !ws.is_dir() {
            fails.push(format!("{name}: workspace missing ({})", ws.display()));
            continue;
        }
        if let Err(err) = check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes) {
            fails.push(format!("{name}: {err}"));
            continue;
        }

        if ws.join("AGENTS.md").is_file() {
            for link_name in ["GEMINI.md", "CLAUDE.md"] {
                let p = ws.join(link_name);
                match std::fs::symlink_metadata(&p) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            if !p.exists() {
                                warns.push(format!("{name}: broken symlink {link_name}"));
                            } else if let Ok(target) = std::fs::read_link(&p) {
                                if target != Path::new("AGENTS.md") {
                                    warns.push(format!(
                                        "{name}: {link_name} points to {} (expected AGENTS.md)",
                                        target.display()
                                    ));
                                }
                            }
                        }
                    }
                    Err(_) => {
                        warns.push(format!("{name}: missing symlink {link_name} -> AGENTS.md"));
                    }
                }
            }
        }
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{checked} enabled profile workspace(s) verified"),
        }
    }
}

fn check_workspace_docs(cfg: &ResolvedConfig) -> DoctorCheck {
    let audits = audit_workspace_docs(cfg);
    let mut warns = Vec::new();
    let mut ok_count = 0usize;

    for a in &audits {
        match &a.status {
            ManagedBlockAuditStatus::UpToDate => ok_count += 1,
            ManagedBlockAuditStatus::Missing => {
                warns.push(format!(
                    "{}: {} missing managed block (run `tau sync-docs` or `tau doctor --sync-docs`)",
                    a.profile, a.entry_name
                ));
            }
            ManagedBlockAuditStatus::Stale {
                found_version,
                expected_version,
            } => {
                let ver_info = match found_version {
                    Some(v) if v != expected_version => {
                        format!("v{v} != v{expected_version}")
                    }
                    Some(v) => format!("v{v} config drift"),
                    None => format!("unversioned != v{expected_version}"),
                };
                warns.push(format!(
                    "{}: {} stale managed block ({ver_info}; run `tau sync-docs` or `tau doctor --sync-docs`)",
                    a.profile, a.entry_name
                ));
            }
            ManagedBlockAuditStatus::Unterminated => {
                warns.push(format!(
                    "{}: {} has unterminated tau:managed:start marker",
                    a.profile, a.entry_name
                ));
            }
        }
    }

    if !warns.is_empty() {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else if audits.is_empty() {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Pass,
            detail: "no managed workspace docs active (all profiles opted out or missing)"
                .to_string(),
        }
    } else {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{ok_count} workspace instruction target(s) up to date (v{})",
                env!("CARGO_PKG_VERSION")
            ),
        }
    }
}

const INSTRUCTION_PROBE_TIMEOUT_SECS: u64 = 60;

/// Fast, zero-quota static check: for every enabled profile referencing any `claude_stream_json`
/// backend (primary, worker, or fallback), verify `resolve_claude_plan_for_turn` resolves a
/// non-empty `instruction_doc_path` and emits `--append-system-prompt-file` in `build_cli_flags`
/// while preserving `--setting-sources ""`.
pub fn check_claude_instruction_delivery(cfg: &ResolvedConfig) -> Option<DoctorCheck> {
    let mut profile_names: Vec<&String> = cfg
        .raw
        .profiles
        .iter()
        .filter(|(_, p)| p.enabled)
        .map(|(k, _)| k)
        .collect();
    profile_names.sort();

    let mut targets: Vec<(&str, &ProfileConfig, &str, &BackendConfig, bool)> = Vec::new();
    for pname in profile_names {
        let pcfg = &cfg.raw.profiles[pname];
        let mut seen: HashSet<(&str, bool)> = HashSet::new();

        let mut candidates: Vec<(&str, bool)> = vec![(pcfg.primary_backend.as_str(), false)];
        if let Some(ref wb) = pcfg.worker_backend {
            candidates.push((wb.as_str(), true));
        }
        for fb in &pcfg.fallback_backends {
            candidates.push((fb.as_str(), false));
        }
        for (bid, is_worker) in candidates {
            if let Some(bcfg) = cfg.raw.backends.get(bid) {
                if bcfg.is_claude_stream_json_backend() && seen.insert((bid, is_worker)) {
                    targets.push((pname.as_str(), pcfg, bid, bcfg, is_worker));
                }
            }
        }
    }

    if targets.is_empty() {
        return None;
    }

    let mut ok_count = 0usize;
    let mut warns = Vec::new();

    for (pname, pcfg, bid, bcfg, is_worker) in targets {
        let role = if is_worker { "worker" } else { "interactive" };
        let label = format!("{pname}/{bid} ({role})");
        match resolve_claude_plan_for_turn(cfg, pname, pcfg, bid, bcfg, is_worker, None, None) {
            Err(err) => {
                warns.push(format!("{label}: failed to resolve Claude plan ({err})"));
            }
            Ok(None) => {
                warns.push(format!("{label}: Claude plan resolved to None"));
            }
            Ok(Some(plan)) => match plan.instruction_doc_path {
                None => {
                    warns.push(format!(
                        "{label}: no readable in-workspace CLAUDE.md/AGENTS.md resolved (instruction_doc_path=None)"
                    ));
                }
                Some(ref doc_path) => {
                    let flags = plan.build_cli_flags("settings.json");
                    let doc_str = doc_path.display().to_string();
                    let has_doc_flag = flags
                        .windows(2)
                        .any(|w| w[0] == "--append-system-prompt-file" && w[1] == doc_str);
                    let has_empty_sources = flags.windows(2).any(|w| w == ["--setting-sources", ""]);
                    if has_doc_flag && has_empty_sources {
                        ok_count += 1;
                    } else {
                        warns.push(format!(
                            "{label}: build_cli_flags missing --append-system-prompt-file or --setting-sources \"\""
                        ));
                    }
                }
            },
        }
    }

    if !warns.is_empty() {
        Some(DoctorCheck {
            name: "claude_instructions".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        })
    } else {
        Some(DoctorCheck {
            name: "claude_instructions".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{ok_count} Claude profile/backend target(s) resolve --append-system-prompt-file"
            ),
        })
    }
}

fn normalize_probe_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Verify that a no-tools live probe reply quotes a distinctive heading or early line from at
/// least one workspace instruction document (rejecting empty replies and `NO_INSTRUCTIONS_LOADED`).
pub fn verify_instruction_probe_reply(reply: &str, doc_contents: &[&str]) -> bool {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed
        .to_ascii_uppercase()
        .contains("NO_INSTRUCTIONS_LOADED")
    {
        return false;
    }
    let norm_reply = normalize_probe_text(trimmed);
    if norm_reply.is_empty() {
        return false;
    }

    for doc in doc_contents {
        let mut in_html_comment = false;
        let mut checked_lines = 0usize;
        for line in doc.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if in_html_comment {
                if t.contains("-->") {
                    in_html_comment = false;
                }
                continue;
            }
            if t.starts_with("<!--") {
                if !t.contains("-->") {
                    in_html_comment = true;
                }
                continue;
            }
            if t.chars().all(|c| c == '-' || c == '=' || c == '*') {
                continue;
            }

            let norm_line = normalize_probe_text(t);
            if norm_line.is_empty() {
                continue;
            }
            checked_lines += 1;
            if (norm_line.len() >= 4 && norm_reply.contains(&norm_line))
                || (norm_line.len() < 4 && norm_reply == norm_line)
            {
                return true;
            }
            if checked_lines >= 5 {
                break;
            }
        }
    }
    false
}

fn extract_claude_probe_reply(stdout: &str) -> (String, bool) {
    let mut saw_json = false;
    let mut saw_tool_use = false;
    let mut result_text: Option<String> = None;
    let mut assistant_text = String::new();

    for line in stdout.lines() {
        let t = line.trim();
        if !t.starts_with('{') {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(t) else {
            continue;
        };
        saw_json = true;
        match val.get("type").and_then(|v| v.as_str()).unwrap_or("") {
            "result" => {
                if let Some(res) = val.get("result").and_then(|v| v.as_str()) {
                    result_text = Some(res.to_string());
                }
            }
            "assistant" => {
                if let Some(blocks) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_array())
                {
                    for b in blocks {
                        match b.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "tool_use" => saw_tool_use = true,
                            "text" => {
                                if let Some(txt) = b.get("text").and_then(|v| v.as_str()) {
                                    assistant_text.push_str(txt);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if saw_json {
        let text = result_text.unwrap_or(assistant_text).trim().to_string();
        (text, saw_tool_use)
    } else {
        (stdout.trim().to_string(), false)
    }
}

fn preview_snippet(raw: &str, max_chars: usize) -> String {
    let compact = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        let mut s: String = compact.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

/// Static OpenRouter check: every `[backends.<id>.openrouter]` names its pinned model + provider
/// route, and its API key secret is present (presence only).
pub fn check_openrouter_backends(cfg: &ResolvedConfig) -> Option<DoctorCheck> {
    let mut ids: Vec<&String> = cfg
        .raw
        .backends
        .iter()
        .filter(|(_, b)| b.openrouter.is_some())
        .map(|(k, _)| k)
        .collect();
    if ids.is_empty() {
        return None;
    }
    ids.sort();
    let mut missing = Vec::new();
    let mut parts = Vec::new();
    for id in ids {
        let or = cfg.raw.backends[id].openrouter.as_ref().expect("filtered");
        parts.push(format!(
            "{id}: {} via [{}] fallbacks={}",
            or.model,
            or.provider_order.join(","),
            or.allow_fallbacks
        ));
        if !cfg.has_openrouter_key(or) {
            missing.push(format!("{id} needs `{}` in gateway_secrets_file", or.key_env()));
        }
    }
    Some(if missing.is_empty() {
        DoctorCheck {
            name: "openrouter".to_string(),
            status: CheckStatus::Pass,
            detail: parts.join("; "),
        }
    } else {
        DoctorCheck {
            name: "openrouter".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{} ({})", missing.join("; "), parts.join("; ")),
        }
    })
}

/// Pick the profile a backend is probed under: the first enabled profile that references it
/// (primary, worker, browser, or fallback), else the first enabled profile.
fn probe_profile_for_backend<'a>(cfg: &'a ResolvedConfig, backend_id: &str) -> Option<&'a str> {
    let mut names: Vec<&String> = cfg
        .raw
        .profiles
        .iter()
        .filter(|(_, p)| p.enabled)
        .map(|(k, _)| k)
        .collect();
    names.sort();
    names
        .iter()
        .find(|n| {
            let p = &cfg.raw.profiles[n.as_str()];
            p.primary_backend == backend_id
                || p.worker_backend.as_deref() == Some(backend_id)
                || p.browser_backend.as_deref() == Some(backend_id)
                || p.fallback_backends.iter().any(|f| f == backend_id)
        })
        .or_else(|| names.first())
        .map(|n| n.as_str())
}

/// Live canary turn on EVERY configured backend: the model must recite the tau delegation
/// command and the profile's browser backend from the instructions its driver delivered.
async fn run_instruction_probes(cfg: &ResolvedConfig) -> Vec<DoctorCheck> {
    let mut backend_ids: Vec<&String> = cfg.raw.backends.keys().collect();
    backend_ids.sort();

    let mut checks = Vec::new();
    for bid in backend_ids {
        let bcfg = &cfg.raw.backends[bid];
        let Some(pname) = probe_profile_for_backend(cfg, bid) else {
            continue;
        };
        let pcfg = &cfg.raw.profiles[pname];
        let check = match crate::instructions::InstructionChannel::of(bcfg) {
            crate::instructions::InstructionChannel::ClaudeSystemPromptFile => {
                probe_claude_instructions(cfg, pname, pcfg, bid, bcfg).await
            }
            crate::instructions::InstructionChannel::GeminiWorkspaceDoc => {
                probe_acp_instructions(cfg, pname, pcfg, bid, bcfg).await
            }
            crate::instructions::InstructionChannel::CodexDeveloperInstructions => {
                probe_codex_instructions(cfg, pname, pcfg, bid).await
            }
            crate::instructions::InstructionChannel::None => DoctorCheck {
                name: format!("probe_instructions:{pname}/{bid}"),
                status: CheckStatus::Pass,
                detail: "skipped: driver ships its own fixed instructions (no tau channel)"
                    .to_string(),
            },
        };
        checks.push(check);
    }

    if checks.is_empty() {
        checks.push(DoctorCheck {
            name: "probe_instructions".to_string(),
            status: CheckStatus::Warn,
            detail: "no configured backends with an enabled profile to probe".to_string(),
        });
    }
    checks
}

/// Turn a canary reply into a doctor check.
fn canary_check(
    check_name: String,
    channel: crate::instructions::InstructionChannel,
    reply: &str,
    facts: &crate::instructions::CanaryFacts,
    delivered: &str,
) -> DoctorCheck {
    use crate::instructions::CanaryVerdict;
    match crate::instructions::verify_canary_reply(reply, facts, delivered) {
        CanaryVerdict::Pass => DoctorCheck {
            name: check_name,
            status: CheckStatus::Pass,
            detail: format!(
                "canary ok via {} (reply: {:?})",
                channel.label(),
                preview_snippet(reply, 100)
            ),
        },
        CanaryVerdict::PassStaleBrowser => DoctorCheck {
            name: check_name,
            status: CheckStatus::Warn,
            detail: format!(
                "model recited `{}` via {}, but the delivered instructions do not name browser backend `{}` yet (stale doc; run `tau sync-docs` after upgrading) (reply: {:?})",
                facts.delegate_command,
                channel.label(),
                facts.browser_backend.as_deref().unwrap_or("-"),
                preview_snippet(reply, 100)
            ),
        },
        CanaryVerdict::Fail(why) => DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: format!(
                "canary failed via {}: {why} (got: {:?})",
                channel.label(),
                preview_snippet(reply, 120)
            ),
        },
    }
}

/// Codex canary: real `codex exec` driver, read-only sandbox, bundle via `developer_instructions`.
async fn probe_codex_instructions(
    cfg: &ResolvedConfig,
    profile_name: &str,
    pcfg: &ProfileConfig,
    backend_id: &str,
) -> DoctorCheck {
    let check_name = format!("probe_instructions:{profile_name}/{backend_id}");
    let workspace = match expand_tilde_str(&pcfg.workspace) {
        Ok(ws) => ws,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to expand workspace: {err}"),
            };
        }
    };
    let bundle = match crate::instructions::sync_codex_bundle(cfg, profile_name, pcfg) {
        Ok(p) => p,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to write codex instruction bundle: {err}"),
            };
        }
    };
    let delivered = std::fs::read_to_string(&bundle).unwrap_or_default();
    let (backend, overrides, mut env) = match crate::consult::prepare_consult_turn(
        cfg,
        profile_name,
        pcfg,
        backend_id,
        None,
        &workspace,
    ) {
        Ok(t) => t,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to prepare codex probe: {err}"),
            };
        }
    };
    env.insert(
        crate::instructions::INSTRUCTION_BUNDLE_ENV.to_string(),
        bundle.display().to_string(),
    );
    match crate::consult::run_one_shot(
        backend,
        profile_name,
        &workspace,
        &overrides,
        &env,
        crate::instructions::CANARY_PROMPT,
        Duration::from_secs(INSTRUCTION_PROBE_TIMEOUT_SECS * 2),
    )
    .await
    {
        crate::consult::OneShot::Reply { text, .. } => canary_check(
            check_name,
            crate::instructions::InstructionChannel::CodexDeveloperInstructions,
            &text,
            &crate::instructions::canary_facts(cfg, profile_name),
            &delivered,
        ),
        crate::consult::OneShot::RateLimited(msg) => DoctorCheck {
            name: check_name,
            status: CheckStatus::Warn,
            detail: format!("codex quota/rate limit: {}", preview_snippet(&msg, 160)),
        },
        crate::consult::OneShot::Failed(msg) => DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: format!("codex probe failed: {}", preview_snippet(&msg, 160)),
        },
    }
}

async fn probe_claude_instructions(
    cfg: &ResolvedConfig,
    profile_name: &str,
    pcfg: &ProfileConfig,
    backend_id: &str,
    bcfg: &BackendConfig,
) -> DoctorCheck {
    let check_name = format!("probe_instructions:{profile_name}/{backend_id}");
    if let Some(ref or) = bcfg.openrouter {
        if !cfg.has_openrouter_key(or) {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Warn,
                detail: format!(
                    "`{}` missing from gateway_secrets_file; live OpenRouter canary skipped (no spend)",
                    or.key_env()
                ),
            };
        }
    }
    let mut plan = match resolve_claude_plan_for_turn(
        cfg,
        profile_name,
        pcfg,
        backend_id,
        bcfg,
        false,
        None,
        None,
    ) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: "failed to resolve ManagedClaudePlan (returned None)".to_string(),
            };
        }
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to resolve ManagedClaudePlan: {err}"),
            };
        }
    };

    // Probe the exact bundle real turns receive via `--append-system-prompt-file`.
    let bundle_path = match crate::instructions::sync_claude_bundle(
        cfg,
        profile_name,
        pcfg,
        plan.instruction_doc_path.as_deref(),
    ) {
        Ok(p) => p,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to write Claude instruction bundle: {err}"),
            };
        }
    };
    plan.instruction_doc_path = Some(bundle_path.clone());
    let doc_path = &bundle_path;

    let doc_content = match std::fs::read_to_string(doc_path) {
        Ok(c) if !c.trim().is_empty() => c,
        Ok(_) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("instruction doc {} is empty/whitespace", doc_path.display()),
            };
        }
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to read {}: {err}", doc_path.display()),
            };
        }
    };

    let cmd_path = match expand_tilde_str(&bcfg.command) {
        Ok(p) => p,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to expand backend command '{}': {err}", bcfg.command),
            };
        }
    };

    let settings_arg = plan
        .sync_settings_file()
        .unwrap_or_else(|_| plan.settings_json.clone());

    let mut argv = match plan.mode {
        AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked => {
            filter_claude_allowlisted_args(&bcfg.args)
        }
        AgyPermissionMode::Trusted | AgyPermissionMode::Managed => {
            strip_claude_permission_flags(&bcfg.args, false)
        }
    };
    if !argv.iter().any(|a| a == "-p" || a == "--print") {
        argv.insert(0, "-p".to_string());
    }
    if !argv
        .iter()
        .any(|a| a == "--output-format" || a.starts_with("--output-format="))
    {
        argv.push("--output-format".to_string());
        argv.push("stream-json".to_string());
    }
    if !argv.iter().any(|a| a == "--verbose") {
        argv.push("--verbose".to_string());
    }
    argv.extend(plan.build_cli_flags(&settings_arg));
    if !argv.iter().any(|a| a == "--no-session-persistence") {
        argv.push("--no-session-persistence".to_string());
    }
    argv.push("--".to_string());
    argv.push(crate::instructions::CANARY_PROMPT.to_string());

    let mut env = match cfg.build_child_env(pcfg, bcfg) {
        Ok(e) => e,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to build child env: {err}"),
            };
        }
    };
    if !env.contains_key("HOME") {
        if let Ok(home) = std::env::var("HOME") {
            env.insert("HOME".to_string(), home);
        }
    }
    if !env.contains_key("USER") {
        if let Ok(user) = std::env::var("USER") {
            env.insert("USER".to_string(), user);
        }
    }
    if bcfg.openrouter.is_some() {
        crate::openrouter::apply_probe_caps(&mut env);
    }

    let mut cmd = tokio::process::Command::new(&cmd_path);
    cmd.args(&argv)
        .current_dir(&plan.workspace)
        .env_clear()
        .envs(&env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to spawn {}: {err}", cmd_path.display()),
            };
        }
    };

    let child_pid = child.id();
    let Some(mut stdout_pipe) = child.stdout.take() else {
        return DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: "missing stdout pipe".to_string(),
        };
    };
    let Some(mut stderr_pipe) = child.stderr.take() else {
        return DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: "missing stderr pipe".to_string(),
        };
    };

    let io_future = async {
        use tokio::io::AsyncReadExt;
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        let (r_out, r_err, wait_res) = tokio::join!(
            stdout_pipe.read_to_end(&mut out_buf),
            stderr_pipe.read_to_end(&mut err_buf),
            child.wait()
        );
        let _ = r_out;
        let _ = r_err;
        (wait_res, out_buf, err_buf)
    };

    let (wait_res, out_buf, err_buf) =
        match tokio::time::timeout(Duration::from_secs(INSTRUCTION_PROBE_TIMEOUT_SECS), io_future)
            .await
        {
            Ok(res) => res,
            Err(_) => {
                #[cfg(unix)]
                if let Some(pid) = child_pid {
                    let _ = nix::sys::signal::killpg(
                        nix::unistd::Pid::from_raw(pid as i32),
                        nix::sys::signal::Signal::SIGKILL,
                    );
                }
                let _ = child.kill().await;
                return DoctorCheck {
                    name: check_name,
                    status: CheckStatus::Fail,
                    detail: format!(
                        "claude probe timed out after {INSTRUCTION_PROBE_TIMEOUT_SECS}s"
                    ),
                };
            }
        };

    let status = match wait_res {
        Ok(s) => s,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed waiting on claude probe process: {err}"),
            };
        }
    };

    let stdout_str = String::from_utf8_lossy(&out_buf);
    let stderr_str = String::from_utf8_lossy(&err_buf);
    let (reply, saw_tool_use) = extract_claude_probe_reply(&stdout_str);

    if !status.success() && reply.is_empty() {
        return DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: format!(
                "claude probe exited {:?}: {}",
                status.code(),
                preview_snippet(&stderr_str, 160)
            ),
        };
    }

    if saw_tool_use {
        return DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: "claude probe attempted a tool call instead of answering from system context"
                .to_string(),
        };
    }

    canary_check(
        check_name,
        crate::instructions::InstructionChannel::ClaudeSystemPromptFile,
        &reply,
        &crate::instructions::canary_facts(cfg, profile_name),
        &doc_content,
    )
}

fn collect_acp_instruction_docs(
    cfg: &ResolvedConfig,
    pcfg: &ProfileConfig,
    workspace: &Path,
) -> Vec<(PathBuf, String)> {
    let Ok(canon_ws) = std::fs::canonicalize(workspace) else {
        return Vec::new();
    };
    if !canon_ws.is_dir() {
        return Vec::new();
    }

    let mut canon_roots = vec![canon_ws];
    for raw in &pcfg.allowed_workspace_roots {
        if let Ok(exp) = expand_tilde_str(raw.trim()) {
            if check_workspace_not_forbidden(&exp, &cfg.forbidden_prefixes).is_ok() {
                if let Ok(c) = std::fs::canonicalize(&exp) {
                    if c.is_dir() && !canon_roots.contains(&c) {
                        canon_roots.push(c);
                    }
                }
            }
        }
    }

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut docs = Vec::new();
    for filename in ["GEMINI.md", "AGENTS.md", "CLAUDE.md"] {
        let candidate = workspace.join(filename);
        let Ok(canon_doc) = std::fs::canonicalize(&candidate) else {
            continue;
        };
        if !canon_roots.iter().any(|r| canon_doc.starts_with(r)) {
            continue;
        }
        if check_workspace_not_forbidden(&canon_doc, &cfg.forbidden_prefixes).is_err() {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&canon_doc) else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        if !seen.insert(canon_doc.clone()) {
            continue;
        }
        if let Ok(content) = std::fs::read_to_string(&canon_doc) {
            if !content.trim().is_empty() {
                docs.push((canon_doc, content));
            }
        }
    }
    docs
}

async fn probe_acp_instructions(
    cfg: &ResolvedConfig,
    profile_name: &str,
    pcfg: &ProfileConfig,
    backend_id: &str,
    bcfg: &BackendConfig,
) -> DoctorCheck {
    let check_name = format!("probe_instructions:{profile_name}/{backend_id}");
    let workspace = match expand_tilde_str(&pcfg.workspace) {
        Ok(ws) => ws,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to expand workspace: {err}"),
            };
        }
    };

    let docs = collect_acp_instruction_docs(cfg, pcfg, &workspace);
    if docs.is_empty() {
        return DoctorCheck {
            name: check_name,
            status: CheckStatus::Fail,
            detail: "no readable in-workspace GEMINI.md/AGENTS.md/CLAUDE.md found".to_string(),
        };
    }

    let effective_plan = match resolve_effective_plan_for_turn(
        cfg,
        profile_name,
        pcfg,
        backend_id,
        bcfg,
        false,
        None,
        None,
    ) {
        Ok(p) => p,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to resolve ACP permission plan: {err}"),
            };
        }
    };

    let env = match cfg.build_child_env(pcfg, bcfg) {
        Ok(e) => e,
        Err(err) => {
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to build child env: {err}"),
            };
        }
    };

    let backend = Arc::new(AcpBackend::new(backend_id.to_string(), bcfg.clone(), 1));
    let overrides = SessionOverrides {
        model: None,
        thought_level: None,
        mode: None,
        run_as_user: pcfg.run_as_user.clone(),
        acp_args: effective_plan
            .as_ref()
            .map(|p| p.build_effective_args(&bcfg.args)),
        claude_plan: None,
        process_key: Some(format!(
            "{profile_name}::job:doctor-probe-{}",
            uuid::Uuid::new_v4().simple()
        )),
    };

    let handle = match tokio::time::timeout(
        Duration::from_secs(INSTRUCTION_PROBE_TIMEOUT_SECS),
        backend.open_session(profile_name, &workspace, None, &overrides, &env),
    )
    .await
    {
        Ok(Ok(h)) => h,
        Ok(Err(err)) => {
            backend.shutdown().await;
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("failed to open ephemeral ACP session: {err}"),
            };
        }
        Err(_) => {
            backend.shutdown().await;
            return DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!(
                    "ACP session open timed out after {INSTRUCTION_PROBE_TIMEOUT_SECS}s"
                ),
            };
        }
    };

    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (control_tx, mut control_rx) = mpsc::unbounded_channel();
    let sink = TurnSink {
        view_tx,
        control_tx,
    };

    let b_ctrl = Arc::clone(&backend);
    let h_ctrl = handle.clone();
    let ctrl_task = tokio::spawn(async move {
        let mut final_text = String::new();
        let mut fatal_err: Option<String> = None;
        let mut saw_tool = false;
        while let Some(ev) = control_rx.recv().await {
            match ev {
                ControlEvent::PermissionRequest {
                    process_epoch,
                    request_id,
                    options,
                    ..
                } => {
                    saw_tool = true;
                    let decision = options
                        .iter()
                        .find(|o| o.kind == "reject_once" || o.kind == "reject_always")
                        .map(|o| PermissionDecision::Selected {
                            option_id: o.option_id.clone(),
                        })
                        .unwrap_or(PermissionDecision::Cancelled);
                    let _ = b_ctrl
                        .respond_permission(&h_ctrl, process_epoch, &request_id, decision)
                        .await;
                }
                ControlEvent::ToolActivitySeen | ControlEvent::ToolCallCounted => {
                    saw_tool = true;
                }
                ControlEvent::TurnComplete {
                    final_text: txt, ..
                } => {
                    final_text = txt;
                    break;
                }
                ControlEvent::FatalError { message } => {
                    fatal_err = Some(message);
                    break;
                }
                ControlEvent::RateLimited { message, .. } => {
                    fatal_err = Some(format!("rate limited: {message}"));
                    break;
                }
                _ => {}
            }
        }
        (final_text, fatal_err, saw_tool)
    });

    let prompt_res = tokio::time::timeout(
        Duration::from_secs(INSTRUCTION_PROBE_TIMEOUT_SECS),
        backend.prompt(
            &handle,
            PromptInput {
                text: crate::instructions::CANARY_PROMPT.to_string(),
                attachments: vec![],
            },
            sink,
        ),
    )
    .await;

    let check = match prompt_res {
        Ok(Ok(())) => match ctrl_task.await {
            Ok((reply, None, false)) => {
                let delivered: String = docs
                    .iter()
                    .map(|(_, c)| c.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                canary_check(
                    check_name,
                    crate::instructions::InstructionChannel::GeminiWorkspaceDoc,
                    &reply,
                    &crate::instructions::canary_facts(cfg, profile_name),
                    &delivered,
                )
            }
            Ok((_, None, true)) => DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: "ACP probe attempted a tool call instead of answering from system context"
                    .to_string(),
            },
            Ok((_, Some(err), _)) => DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("ACP probe failed: {}", preview_snippet(&err, 160)),
            },
            Err(err) => DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("ACP probe listener join error: {err}"),
            },
        },
        Ok(Err(err)) => {
            ctrl_task.abort();
            DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("ACP prompt failed: {err}"),
            }
        }
        Err(_) => {
            let _ = backend.cancel(&handle).await;
            ctrl_task.abort();
            DoctorCheck {
                name: check_name,
                status: CheckStatus::Fail,
                detail: format!("ACP probe timed out after {INSTRUCTION_PROBE_TIMEOUT_SECS}s"),
            }
        }
    };

    let _ = backend.close_session(&handle).await;
    backend.shutdown().await;
    check
}

fn check_builtin_skills(cfg: &ResolvedConfig) -> DoctorCheck {
    let any_enabled = cfg
        .raw
        .profiles
        .values()
        .any(|p| p.enabled && p.sync_builtin_skills);
    let audits = audit_builtin_skills(cfg);
    let prereqs = check_shorts_prereqs();
    evaluate_builtin_skills_check(&audits, &prereqs, !any_enabled)
}

/// Pure, unit-testable evaluator for the `builtin_skills` doctor check.
pub fn evaluate_builtin_skills_check(
    audits: &[BuiltinSkillProfileAudit],
    prereqs: &ShortsPrereqStatus,
    all_opted_out: bool,
) -> DoctorCheck {
    if all_opted_out {
        return DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: "skipped (sync_builtin_skills = false on all enabled profiles)".to_string(),
        };
    }
    if audits.is_empty() {
        return DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: "no active built-in skill workspaces to check".to_string(),
        };
    }

    let mut warns: Vec<String> = Vec::new();
    let mut synced_ok = 0usize;
    let mut customized_total = 0usize;
    let mut missing_venv_dirs: Vec<PathBuf> = Vec::new();

    for a in audits {
        customized_total += a.modified_files;
        if a.symlink_violations > 0 {
            warns.push(format!(
                "{}: {} has {} symlink violation(s) under .agents/skills",
                a.profile, a.skill, a.symlink_violations
            ));
        } else if a.missing_files > 0 || a.outdated_managed_files > 0 {
            warns.push(format!(
                "{}: {} out of sync ({} missing, {} outdated; run `tau sync-docs` or `tau doctor --sync-docs`)",
                a.profile, a.skill, a.missing_files, a.outdated_managed_files
            ));
        } else {
            synced_ok += 1;
        }
        if !a.venv_ready {
            missing_venv_dirs.push(a.skill_dir.clone());
        }
    }

    if let Some(hint) = prereqs.install_hint.as_deref() {
        let missing = prereqs.missing_tools().join(" and ");
        warns.push(format!("missing {missing} (install: `{hint}`)"));
    } else if !missing_venv_dirs.is_empty() {
        let first_cmd = venv_setup_command(&missing_venv_dirs[0]);
        warns.push(format!(
            "{} skill .venv not initialized (run `{first_cmd}`)",
            missing_venv_dirs.len()
        ));
    }

    let custom_note = if customized_total > 0 {
        format!(", {customized_total} locally modified file(s) preserved")
    } else {
        String::new()
    };

    if !warns.is_empty() {
        DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{}{custom_note}", warns.join("; ")),
        }
    } else {
        DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{synced_ok} built-in skill workspace(s) synced; uv, ffmpeg, and .venv ready{custom_note}"
            ),
        }
    }
}

fn check_backend_binaries(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut active_backends: HashSet<&str> = HashSet::new();
    for pcfg in cfg.raw.profiles.values().filter(|p| p.enabled) {
        active_backends.insert(pcfg.primary_backend.as_str());
        if let Some(ref wb) = pcfg.worker_backend {
            active_backends.insert(wb.as_str());
        }
        for fb in &pcfg.fallback_backends {
            active_backends.insert(fb.as_str());
        }
    }

    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut ok_list = Vec::new();

    for (name, bcfg) in &cfg.raw.backends {
        let is_active = active_backends.contains(name.as_str());
        let Ok(cmd_path) = expand_tilde_str(&bcfg.command) else {
            let msg = format!("{name}: failed to expand '{}'", bcfg.command);
            if is_active {
                fails.push(msg);
            } else {
                warns.push(msg);
            }
            continue;
        };

        let meta = match std::fs::metadata(&cmd_path) {
            Ok(m) if m.is_file() => m,
            _ => {
                let msg = format!("{name}: binary not found ({})", cmd_path.display());
                if is_active {
                    fails.push(msg);
                } else {
                    warns.push(msg);
                }
                continue;
            }
        };

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o111) == 0 {
                let msg = format!("{name}: binary not executable ({})", cmd_path.display());
                if is_active {
                    fails.push(msg);
                } else {
                    warns.push(msg);
                }
                continue;
            }
        }
        #[cfg(not(unix))]
        let _ = meta;

        // Non-blocking flag probe for Claude CLI permission-isolation flags (H6).
        if bcfg.is_claude_stream_json_backend() {
            if let Ok(out) = std::process::Command::new(&cmd_path)
                .arg("--help")
                .output()
            {
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let missing: Vec<&str> = ["--permission-prompts", "--restricted", "--setting-sources"]
                    .into_iter()
                    .filter(|flag| !combined.contains(flag))
                    .collect();
                if !missing.is_empty() {
                    warns.push(format!(
                        "{name}: missing Claude permission flag(s) in --help: {}",
                        missing.join(", ")
                    ));
                }
            }
        }

        ok_list.push(name.as_str());
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Pass,
            detail: format!("all {} backend binary path(s) executable ({})", ok_list.len(), ok_list.join(", ")),
        }
    }
}

fn check_sqlite_health(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut targets: Vec<(&str, PathBuf)> = vec![("tau.sqlite", cfg.state_db_path.clone())];
    if cfg.raw.memory.enabled || cfg.memory_db_path.is_file() {
        targets.push(("memory.sqlite", cfg.memory_db_path.clone()));
    }
    if let Some(board_path) = resolve_optional_board_db(cfg) {
        if board_path.is_file() {
            targets.push(("board.sqlite", board_path));
        }
    }

    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut ok_notes = Vec::new();

    for (label, path) in targets {
        if !path.is_file() {
            ok_notes.push(format!("{label}: not initialized yet"));
            continue;
        }
        match audit_single_sqlite(label, &path) {
            Ok((quick_ok, journal_mode, schema_err)) => {
                if !quick_ok {
                    fails.push(format!("{label}: PRAGMA quick_check FAILED ({})", path.display()));
                } else if let Some(err) = schema_err {
                    fails.push(format!("{label}: schema probe FAILED ({err})"));
                } else if !journal_mode.eq_ignore_ascii_case("wal") {
                    warns.push(format!(
                        "{label}: quick_check ok but journal_mode='{journal_mode}' (expected wal)"
                    ));
                } else {
                    ok_notes.push(format!("{label}: ok/wal"));
                }
            }
            Err(err) => {
                fails.push(format!("{label}: {err}"));
            }
        }
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Pass,
            detail: ok_notes.join(", "),
        }
    }
}

fn audit_single_sqlite(label: &str, path: &Path) -> Result<(bool, String, Option<String>)> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let _ = conn.pragma_update(None, "busy_timeout", 2000);
    let quick: String = conn.pragma_query_value(None, "quick_check", |r| r.get(0))?;
    let journal: String = conn.pragma_query_value(None, "journal_mode", |r| r.get(0))?;
    let schema_err = match label {
        "tau.sqlite" => crate::db::probe_tau_sqlite_schema(&conn)
            .err()
            .map(|e| format!("{e:#}")),
        "board.sqlite" => crate::board::probe_board_sqlite_schema(&conn)
            .err()
            .map(|e| format!("{e:#}")),
        _ => None,
    };
    Ok((quick.eq_ignore_ascii_case("ok"), journal, schema_err))
}

fn check_orchestrator_selfcheck(cfg: &ResolvedConfig) -> DoctorCheck {
    // MEMORY.md budget is already reported by `memory_budgets`.
    let findings: Vec<SelfCheckFinding> = run_orchestrator_selfcheck(cfg)
        .into_iter()
        .filter(|f| f.check != "memory_budget")
        .collect();
    let backends: HashSet<&str> = cfg.raw.backends.keys().map(String::as_str).collect();
    let (notes, problems): (Vec<&SelfCheckFinding>, Vec<&SelfCheckFinding>) = findings
        .iter()
        .partition(|f| f.severity == SelfCheckSeverity::Info);
    let status = if problems.iter().any(|f| f.severity == SelfCheckSeverity::Fail) {
        CheckStatus::Fail
    } else if !problems.is_empty() {
        CheckStatus::Warn
    } else {
        CheckStatus::Pass
    };
    let detail = if problems.is_empty() {
        let mut names: Vec<&str> = backends.into_iter().collect();
        names.sort_unstable();
        let mut d = format!(
            "memory-write rules and hint commands verified on {} backend(s) ({})",
            names.len(),
            names.join(", ")
        );
        if !notes.is_empty() {
            d.push_str("; note: ");
            d.push_str(
                &notes
                    .iter()
                    .map(|f| f.detail.as_str())
                    .collect::<Vec<_>>()
                    .join("; "),
            );
        }
        d
    } else {
        problems
            .iter()
            .chain(notes.iter())
            .map(|f| f.detail.as_str())
            .collect::<Vec<_>>()
            .join("; ")
    };
    DoctorCheck {
        name: "orchestrator_selfcheck".to_string(),
        status,
        detail,
    }
}

fn check_memory_budgets(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut warns = Vec::new();
    let mut checked_profiles = 0usize;

    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        checked_profiles += 1;
        let Ok(ws) = expand_tilde_str(&pcfg.workspace) else {
            continue;
        };
        if !ws.is_dir() {
            continue;
        }
        for budget in inspect_workspace_budgets(&ws) {
            if let Some(w) = budget.warning {
                warns.push(format!("{name}: {w}"));
            }
        }
    }

    if !warns.is_empty() {
        DoctorCheck {
            name: "memory_budgets".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "memory_budgets".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{checked_profiles} profile workspace(s) within MEMORY.md/STATE.md/AGENTS.md budgets"
            ),
        }
    }
}

async fn check_http_health(bind: &str) -> DoctorCheck {
    let url = format!("http://{bind}/health");
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "http_health".to_string(),
                status: CheckStatus::Warn,
                detail: format!("failed to build HTTP probe client: {err}"),
            };
        }
    };

    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{url} reachable (HTTP {})", resp.status().as_u16()),
        },
        Ok(resp) => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{url} returned HTTP {}", resp.status().as_u16()),
        },
        Err(err) => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{url} unreachable (daemon may be stopped): {err}"),
        },
    }
}

async fn check_embedding_endpoint(provider: &str, endpoint: &str) -> DoctorCheck {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "embeddings".to_string(),
                status: CheckStatus::Fail,
                detail: format!("failed to build probe client: {err}"),
            };
        }
    };

    let probe_url = endpoint.trim_end_matches('/').to_string();
    match client.get(&probe_url).send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            if code < 500 {
                DoctorCheck {
                    name: "embeddings".to_string(),
                    status: CheckStatus::Pass,
                    detail: format!("{provider} endpoint {probe_url} reachable (HTTP {code})"),
                }
            } else {
                DoctorCheck {
                    name: "embeddings".to_string(),
                    status: CheckStatus::Fail,
                    detail: format!("{provider} endpoint {probe_url} returned HTTP {code}"),
                }
            }
        }
        Err(err) => DoctorCheck {
            name: "embeddings".to_string(),
            status: CheckStatus::Fail,
            detail: format!("{provider} endpoint {probe_url} unreachable: {err}"),
        },
    }
}

/// Probe an optional Chrome DevTools Protocol endpoint at `{cdp_url}/json/version` (2s timeout).
pub async fn check_browser_cdp(cdp_url: &str) -> DoctorCheck {
    let probe_url = format!("{}/json/version", cdp_url.trim_end_matches('/'));
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "browser_cdp".to_string(),
                status: CheckStatus::Warn,
                detail: format!("failed to build CDP probe client: {err}"),
            };
        }
    };

    match client.get(&probe_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let status_code = resp.status().as_u16();
            match resp.json::<serde_json::Value>().await {
                Ok(val) => {
                    let version = val
                        .get("Browser")
                        .and_then(|v| v.as_str())
                        .or_else(|| val.get("User-Agent").and_then(|v| v.as_str()))
                        .unwrap_or("unknown browser version");
                    DoctorCheck {
                        name: "browser_cdp".to_string(),
                        status: CheckStatus::Pass,
                        detail: format!("{probe_url} reachable ({version})"),
                    }
                }
                Err(_) => DoctorCheck {
                    name: "browser_cdp".to_string(),
                    status: CheckStatus::Warn,
                    detail: format!(
                        "{probe_url} returned HTTP {status_code} but body was not valid CDP JSON"
                    ),
                },
            }
        }
        Ok(resp) => DoctorCheck {
            name: "browser_cdp".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{probe_url} returned HTTP {}", resp.status().as_u16()),
        },
        Err(err) => DoctorCheck {
            name: "browser_cdp".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{probe_url} unreachable: {err}"),
        },
    }
}

fn check_peers(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut missing = Vec::new();
    let mut loaded = Vec::new();
    for (name, peer) in &cfg.raw.peers {
        if cfg.has_peer_token(peer) {
            loaded.push(name.as_str());
        } else {
            missing.push(format!("{name} (missing env '{}')", peer.token_env));
        }
    }

    if !missing.is_empty() {
        DoctorCheck {
            name: "peers".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "{}/{} peer token(s) loaded; missing: {}",
                loaded.len(),
                cfg.raw.peers.len(),
                missing.join(", ")
            ),
        }
    } else {
        DoctorCheck {
            name: "peers".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{} configured peer token(s) loaded ({})",
                loaded.len(),
                loaded.join(", ")
            ),
        }
    }
}

fn check_auto_update(cfg: &ResolvedConfig) -> DoctorCheck {
    let target_hhmm = crate::update::format_minute_of_day(
        crate::update::auto_update_target_minute_of_day(
            cfg.raw.hub.auto_update_hour,
            &cfg.raw.hub.name,
            cfg.raw.hub.auto_update_jitter_mins,
        ),
    );
    let tz = &cfg.raw.hub.timezone;
    let Some(repo) = cfg
        .raw
        .hub
        .update_repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "enabled ({target_hhmm} {tz}) but hub.update_repo is not set (will skip until configured)"
            ),
        };
    };

    let (last_checked, last_failed) = read_auto_update_kv_readonly(&cfg.state_db_path);
    let checked_str = last_checked.as_deref().unwrap_or("never");
    if let Some(failed_tag) = last_failed.filter(|s| !s.trim().is_empty()) {
        DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "enabled ({target_hhmm} {tz}, repo={repo}, last_checked={checked_str}) — pinned skip on failed tag '{failed_tag}' until a newer release or manual `tau update`"
            ),
        }
    } else {
        DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "enabled ({target_hhmm} {tz}, repo={repo}, last_checked={checked_str})"
            ),
        }
    }
}

fn read_auto_update_kv_readonly(state_db_path: &Path) -> (Option<String>, Option<String>) {
    if !state_db_path.is_file() {
        return (None, None);
    }
    let Ok(conn) = Connection::open_with_flags(
        state_db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return (None, None);
    };
    let _ = conn.pragma_update(None, "busy_timeout", 2000);
    let read_key = |k: &str| -> Option<String> {
        conn.query_row("SELECT value FROM hub_kv WHERE key = ?1", [k], |r| {
            r.get::<_, String>(0)
        })
        .ok()
    };
    (
        read_key(crate::update::AUTO_UPDATE_KV_LAST_CHECKED_DATE),
        read_key(crate::update::AUTO_UPDATE_KV_LAST_FAILED_TAG),
    )
}

pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::from("tau doctor\n");
    for c in &report.checks {
        let tag = match c.status {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        };
        out.push_str(&format!("[{tag}] {:<16} {}\n", c.name, c.detail));
    }
    out.push_str(&format!(
        "\nSummary: {} pass, {} warn, {} fail",
        report.pass, report.warn, report.fail
    ));
    out
}

/// Query `turn_metrics` for the last `days` days and aggregate into `InsightsReport`.
pub async fn collect_insights(db: &Db, days: u32) -> Result<InsightsReport> {
    let clamped_days = days.max(1);
    let since_ts = unix_now() - (clamped_days as i64 * 86_400);
    let rows = db.query_turn_metrics_since(since_ts).await?;
    Ok(compute_insights(&rows, clamped_days))
}

/// Collect `InsightsReport` enriched with per-backend & per-driver bug skew (`bugs_per_100_turns`).
/// When `cfg.raw.self_heal.mode.detect_enabled()`, files `parity:<backend>` high-priority cards
/// for any backend with rate >= 3x median and >= 3 open bugs.
pub async fn collect_insights_with_config(
    db: &Db,
    cfg: &ResolvedConfig,
    days: u32,
) -> Result<InsightsReport> {
    let mut report = collect_insights(db, days).await?;
    let board = cfg
        .resolve_board_db_path()
        .ok()
        .and_then(|p| crate::board::BoardStore::open(&p).ok());
    let usernames = crate::report::collect_current_os_usernames();
    let (skew, _filed) = crate::insights::collect_bug_skew(
        db,
        board.as_ref(),
        Some(cfg),
        days,
        cfg.raw.self_heal.mode.detect_enabled(),
        &usernames,
    )
    .await?;
    if !skew.by_backend.is_empty() || !skew.by_driver.is_empty() {
        report.bug_skew = Some(skew);
    }
    Ok(report)
}

/// Pure deterministic aggregation over `TurnMetricRow` slices.
pub fn compute_insights(rows: &[TurnMetricRow], days: u32) -> InsightsReport {
    let total = rows.len();
    let mut ok_turns = 0usize;
    let mut error_turns = 0usize;
    let mut timeout_turns = 0usize;
    let mut cancelled_turns = 0usize;
    let mut rate_limited_turns = 0usize;
    let mut cooldown_hits = 0usize;

    let mut all_durations: Vec<u64> = Vec::with_capacity(total);
    let mut by_backend_rows: BTreeMap<String, Vec<&TurnMetricRow>> = BTreeMap::new();
    let mut by_profile: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_origin: BTreeMap<String, usize> = BTreeMap::new();

    for r in rows {
        match r.outcome.as_str() {
            "ok" => ok_turns += 1,
            "timeout" => timeout_turns += 1,
            "cancelled" => cancelled_turns += 1,
            "rate_limited" => rate_limited_turns += 1,
            _ => error_turns += 1,
        }
        if r.cooldown_hit {
            cooldown_hits += 1;
        }
        all_durations.push(r.duration_ms);
        by_backend_rows.entry(r.backend.clone()).or_default().push(r);
        *by_profile.entry(r.profile.clone()).or_insert(0) += 1;
        *by_origin.entry(r.origin.clone()).or_insert(0) += 1;
    }

    let (median_duration_ms, p95_duration_ms) = duration_percentiles(&mut all_durations);

    let mut by_backend = BTreeMap::new();
    for (bid, brows) in by_backend_rows {
        let mut b_ok = 0usize;
        let mut b_err = 0usize;
        let mut b_to = 0usize;
        let mut b_can = 0usize;
        let mut b_rl = 0usize;
        let mut b_cd = 0usize;
        let mut b_durs = Vec::with_capacity(brows.len());
        for r in &brows {
            match r.outcome.as_str() {
                "ok" => b_ok += 1,
                "timeout" => b_to += 1,
                "cancelled" => b_can += 1,
                "rate_limited" => b_rl += 1,
                _ => b_err += 1,
            }
            if r.cooldown_hit {
                b_cd += 1;
            }
            b_durs.push(r.duration_ms);
        }
        let (med, p95) = duration_percentiles(&mut b_durs);
        by_backend.insert(
            bid,
            BackendInsight {
                turns: brows.len(),
                ok: b_ok,
                errors: b_err,
                timeouts: b_to,
                cancelled: b_can,
                rate_limited: b_rl,
                cooldown_hits: b_cd,
                median_duration_ms: med,
                p95_duration_ms: p95,
            },
        );
    }

    let pct = |n: usize| -> f64 {
        if total == 0 {
            0.0
        } else {
            ((n as f64 * 1000.0) / (total as f64)).round() / 10.0
        }
    };

    InsightsReport {
        days,
        total_turns: total,
        ok_turns,
        error_turns,
        timeout_turns,
        cancelled_turns,
        rate_limited_turns,
        success_rate_pct: pct(ok_turns),
        error_rate_pct: pct(error_turns + rate_limited_turns),
        timeout_rate_pct: pct(timeout_turns),
        median_duration_ms,
        p95_duration_ms,
        cooldown_hits,
        by_backend,
        by_profile,
        by_origin,
        bug_skew: None,
    }
}

fn duration_percentiles(vals: &mut [u64]) -> (u64, u64) {
    if vals.is_empty() {
        return (0, 0);
    }
    vals.sort_unstable();
    let n = vals.len();
    let median = vals[(n - 1) / 2];
    let p95_idx = (((n as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = vals[p95_idx];
    (median, p95)
}

pub fn format_insights_report(report: &InsightsReport) -> String {
    let mut out = format!("tau insights (last {} day(s))\n", report.days);
    out.push_str(&format!(
        "Turns: {} total | {} ok ({:.1}%) | {} error/rl ({:.1}%) | {} timeout ({:.1}%) | {} cancelled\n",
        report.total_turns,
        report.ok_turns,
        report.success_rate_pct,
        report.error_turns + report.rate_limited_turns,
        report.error_rate_pct,
        report.timeout_turns,
        report.timeout_rate_pct,
        report.cancelled_turns,
    ));
    out.push_str(&format!(
        "Latency: median {} ms | p95 {} ms | cooldown hits: {}\n",
        report.median_duration_ms, report.p95_duration_ms, report.cooldown_hits
    ));
    if !report.by_backend.is_empty() {
        out.push_str("\nBy backend:\n");
        for (bid, b) in &report.by_backend {
            out.push_str(&format!(
                "  {bid:<20} turns={} ok={} err={} timeout={} rl={} cd={} med={}ms p95={}ms\n",
                b.turns,
                b.ok,
                b.errors,
                b.timeouts,
                b.rate_limited,
                b.cooldown_hits,
                b.median_duration_ms,
                b.p95_duration_ms
            ));
        }
    }
    if !report.by_profile.is_empty() {
        out.push_str("\nBy profile:\n");
        for (prof, cnt) in &report.by_profile {
            out.push_str(&format!("  {prof:<20} {cnt}\n"));
        }
    }
    if let Some(ref skew) = report.bug_skew {
        out.push_str(&crate::insights::format_bug_skew_section(skew));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryStore;
    use tempfile::TempDir;

    fn write_test_config(
        dir: &Path,
        ws: &Path,
        secrets_path: &Path,
        bin_path: &Path,
        state_db: &Path,
    ) -> PathBuf {
        let cfg_path = dir.join("config.toml");
        let content = format!(
            r#"
[hub]
name = "doctor-test"
state_db = {:?}
log_level = "info"
timezone = "UTC"

[security]
allowed_telegram_user_ids = [10001]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[backends.mock_backend]
kind = "headless_cli"
protocol = "claude_stream_json"
command = {:?}
args = []
allowed_origins = ["telegram"]

[profiles.default]
enabled = true
workspace = {:?}
primary_backend = "mock_backend"
sync_builtin_skills = false
"#,
            state_db.display().to_string(),
            secrets_path.display().to_string(),
            bin_path.display().to_string(),
            ws.display().to_string(),
        );
        std::fs::write(&cfg_path, content).unwrap();
        cfg_path
    }

    #[tokio::test]
    async fn doctor_detects_pass_warn_and_fail_conditions() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("AGENTS.md"), "# Workspace Rules\nKeep concise.\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("AGENTS.md", ws.join("GEMINI.md")).unwrap();
            std::os::unix::fs::symlink("AGENTS.md", ws.join("CLAUDE.md")).unwrap();
        }

        let bin_path = dir.path().join("fake-cli");
        std::fs::write(
            &bin_path,
            "#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then echo '--permission-prompts --restricted --setting-sources'; fi\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let secrets_path = dir.path().join("secrets.env");
        std::fs::write(&secrets_path, "TELEGRAM_BOT_TOKEN=test\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let state_db = dir.path().join("tau.sqlite");
        {
            let _db = Db::open(&state_db).unwrap();
            let _mem = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        }

        let cfg_path = write_test_config(dir.path(), &ws, &secrets_path, &bin_path, &state_db);

        // Before syncing managed blocks, doctor warns on workspace_docs
        let pre_sync = run_doctor(&cfg_path).await;
        assert!(pre_sync.ok);
        assert!(pre_sync
            .checks
            .iter()
            .any(|c| c.name == "workspace_docs" && c.status == CheckStatus::Warn));

        // Sync managed workspace docs, then verify clean setup: all checks PASS
        let loaded = ResolvedConfig::load(&cfg_path).unwrap();
        crate::workspace_docs::sync_all_workspace_docs(&loaded, None, false);

        let clean = run_doctor(&cfg_path).await;
        assert!(clean.ok, "expected clean doctor report, got: {clean:?}");
        assert_eq!(clean.fail, 0);
        assert_eq!(clean.warn, 0);

        // Stale managed block version -> WARN workspace_docs
        std::fs::write(
            ws.join("AGENTS.md"),
            "# Workspace Rules\nKeep concise.\n\n<!-- tau:managed:start v0.3.0 -->\nold\n<!-- tau:managed:end -->\n",
        )
        .unwrap();
        let stale_warn = run_doctor(&cfg_path).await;
        assert!(stale_warn.ok);
        assert!(stale_warn
            .checks
            .iter()
            .any(|c| c.name == "workspace_docs" && c.status == CheckStatus::Warn && c.detail.contains("v0.3.0")));
        // Re-sync so subsequent checks start clean
        crate::workspace_docs::sync_all_workspace_docs(&loaded, None, false);

        // Overflow MEMORY.md (> 4 KiB) -> WARN
        std::fs::write(ws.join("MEMORY.md"), "a".repeat(5_000)).unwrap();
        let budget_warn = run_doctor(&cfg_path).await;
        assert!(budget_warn.ok);
        assert!(budget_warn
            .checks
            .iter()
            .any(|c| c.name == "memory_budgets" && c.status == CheckStatus::Warn));

        // Relax secrets.env perms to 0644 -> FAIL on Unix
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let perm_fail = run_doctor(&cfg_path).await;
            assert!(!perm_fail.ok);
            assert!(perm_fail
                .checks
                .iter()
                .any(|c| c.name == "secrets_env" && c.status == CheckStatus::Fail));
            // Restore 0600
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        // Corrupt memory.sqlite -> FAIL sqlite_health
        std::fs::write(dir.path().join("memory.sqlite"), b"not a valid sqlite database!").unwrap();
        let db_fail = run_doctor(&cfg_path).await;
        assert!(!db_fail.ok);
        assert!(db_fail
            .checks
            .iter()
            .any(|c| c.name == "sqlite_health" && c.status == CheckStatus::Fail));
    }

    #[tokio::test]
    async fn doctor_sqlite_health_fails_on_missing_schema_column() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let state_db = dir.path().join("tau.sqlite");
        // Create a valid WAL sqlite file that passes PRAGMA quick_check, but lacks
        // `background_jobs.model` (simulating a broken v0.6.8 -> v0.7.1 upgrade).
        {
            let conn = Connection::open(&state_db).unwrap();
            conn.pragma_update(None, "journal_mode", "WAL").unwrap();
            conn.execute_batch(
                "
                CREATE TABLE sessions (profile_name TEXT, chat_id INTEGER, turn_count INTEGER);
                CREATE TABLE hub_kv (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE outbound_deliveries (id TEXT PRIMARY KEY, status TEXT, deliver_after INTEGER);
                CREATE TABLE background_jobs (job_id TEXT PRIMARY KEY, profile_name TEXT);
                ",
            )
            .unwrap();
        }
        let cfg_path = dir.path().join("config.toml");
        std::fs::write(
            &cfg_path,
            format!(
                r#"
[hub]
name = "schema-probe-test"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [1001]

[memory]
enabled = false

[backends.fake]
kind = "headless_cli"
command = "/bin/sh"
args = ["-c", "echo ok"]

[profiles.main]
primary_backend = "fake"
workspace = "{ws}"
"#,
                state_db = state_db.display(),
                ws = ws.display(),
            ),
        )
        .unwrap();

        let report = run_doctor(&cfg_path).await;
        let sqlite_check = report
            .checks
            .iter()
            .find(|c| c.name == "sqlite_health")
            .expect("sqlite_health check present");
        assert_eq!(sqlite_check.status, CheckStatus::Fail);
        assert!(
            sqlite_check.detail.contains("schema probe FAILED"),
            "expected schema probe failure detail, got: {}",
            sqlite_check.detail
        );
    }

    #[tokio::test]
    async fn insights_aggregates_turn_metrics_rates_and_percentiles() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let now = unix_now();

        let samples = vec![
            ("default", "agy_a", "telegram", 100, "ok", false),
            ("default", "agy_a", "telegram", 200, "ok", false),
            ("default", "agy_a", "trigger", 300, "ok", false),
            ("default", "agy_a", "telegram", 400, "timeout", false),
            ("default", "agy_b", "telegram", 500, "rate_limited", true),
            ("default", "agy_b", "delegate", 1000, "error", false),
        ];
        for (i, (prof, bid, orig, dur, out, cd)) in samples.into_iter().enumerate() {
            db.record_turn_metric(TurnMetricRow {
                id: 0,
                ts: now - (i as i64 * 60),
                profile: prof.into(),
                backend: bid.into(),
                origin: orig.into(),
                duration_ms: dur,
                outcome: out.into(),
                cooldown_hit: cd,
            })
            .await
            .unwrap();
        }
        // Old row outside 30-day window should be excluded
        db.record_turn_metric(TurnMetricRow {
            id: 0,
            ts: now - 45 * 86_400,
            profile: "default".into(),
            backend: "agy_old".into(),
            origin: "telegram".into(),
            duration_ms: 9999,
            outcome: "ok".into(),
            cooldown_hit: false,
        })
        .await
        .unwrap();

        let report = collect_insights(&db, 30).await.unwrap();
        assert_eq!(report.total_turns, 6);
        assert_eq!(report.ok_turns, 3);
        assert_eq!(report.timeout_turns, 1);
        assert_eq!(report.error_turns, 1);
        assert_eq!(report.rate_limited_turns, 1);
        assert_eq!(report.cooldown_hits, 1);
        assert_eq!(report.success_rate_pct, 50.0);
        assert_eq!(report.median_duration_ms, 300);
        assert_eq!(report.p95_duration_ms, 1000);
        assert_eq!(report.by_backend.len(), 2);
        assert_eq!(report.by_backend["agy_a"].turns, 4);
        assert_eq!(report.by_backend["agy_b"].cooldown_hits, 1);
    }

    #[test]
    fn static_claude_instruction_check_passes_warns_and_skips_non_claude() {
        let dir = TempDir::new().unwrap();
        let ws_ok = dir.path().join("ws_ok");
        let ws_empty = dir.path().join("ws_empty");
        std::fs::create_dir_all(&ws_ok).unwrap();
        std::fs::create_dir_all(&ws_empty).unwrap();
        std::fs::write(ws_ok.join("AGENTS.md"), "# Workspace Rules\nPlain markdown, no tables.\n")
            .unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("AGENTS.md", ws_ok.join("CLAUDE.md")).unwrap();
        }
        let state_db = dir.path().join("state/tau.sqlite");

        // 1. All readable workspaces resolve -> PASS (covers primary, worker, and fallback Claude)
        let cfg_ok_raw: crate::config::TauConfig = toml::from_str(&format!(
            r#"
[hub]
name = "test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [1]
forbidden_workspace_prefixes = []
[backends.claude_primary]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]
[backends.claude_worker]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]
[backends.claude_fb]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]
[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "claude_primary"
worker_backend = "claude_worker"
fallback_backends = ["claude_fb"]
"#,
            state_db.display().to_string(),
            ws_ok.display().to_string(),
        ))
        .unwrap();
        let cfg_ok = ResolvedConfig::from_raw(cfg_ok_raw).unwrap();
        let chk_ok = check_claude_instruction_delivery(&cfg_ok).expect("expected check");
        assert_eq!(chk_ok.name, "claude_instructions");
        assert_eq!(chk_ok.status, CheckStatus::Pass);
        assert!(chk_ok.detail.contains("3 Claude profile/backend target(s)"));

        // 2. Missing CLAUDE.md/AGENTS.md -> WARN
        let cfg_warn_raw: crate::config::TauConfig = toml::from_str(&format!(
            r#"
[hub]
name = "test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [1]
forbidden_workspace_prefixes = []
[backends.claude_primary]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]
[profiles.empty]
enabled = true
workspace = {:?}
primary_backend = "claude_primary"
"#,
            state_db.display().to_string(),
            ws_empty.display().to_string(),
        ))
        .unwrap();
        let cfg_warn = ResolvedConfig::from_raw(cfg_warn_raw).unwrap();
        let chk_warn = check_claude_instruction_delivery(&cfg_warn).expect("expected check");
        assert_eq!(chk_warn.status, CheckStatus::Warn);
        assert!(chk_warn.detail.contains("empty/claude_primary"));

        // 3. Non-Claude config -> None
        let cfg_acp_raw: crate::config::TauConfig = toml::from_str(&format!(
            r#"
[hub]
name = "test"
state_db = {:?}
[security]
allowed_telegram_user_ids = [1]
forbidden_workspace_prefixes = []
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "agy"
"#,
            state_db.display().to_string(),
            ws_ok.display().to_string(),
        ))
        .unwrap();
        let cfg_acp = ResolvedConfig::from_raw(cfg_acp_raw).unwrap();
        assert!(check_claude_instruction_delivery(&cfg_acp).is_none());
    }

    #[test]
    fn verify_instruction_probe_reply_matches_heading_and_rejects_sentinel() {
        let doc = "<!-- comment -->\n\n# Personal Assistant Workspace (`alpha`)\nPlain markdown, no tables.\n";
        assert!(verify_instruction_probe_reply(
            "# Personal Assistant Workspace (`alpha`)",
            &[doc]
        ));
        assert!(verify_instruction_probe_reply(
            "Personal Assistant Workspace (alpha)",
            &[doc]
        ));
        assert!(verify_instruction_probe_reply(
            "Plain markdown, no tables.",
            &[doc]
        ));
        assert!(!verify_instruction_probe_reply("NO_INSTRUCTIONS_LOADED", &[doc]));
        assert!(!verify_instruction_probe_reply("", &[doc]));
        assert!(!verify_instruction_probe_reply(
            "I do not see any workspace instructions loaded.",
            &[doc]
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn doctor_probe_instructions_runs_ephemeral_claude_probe_and_detects_pass_and_fail() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(
            ws.join("AGENTS.md"),
            "# Probe Workspace Sentinel Heading\nPlain markdown, no tables.\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("AGENTS.md", ws.join("CLAUDE.md")).unwrap();

        let args_log = dir.path().join("probe-args.log");
        let bin_ok = dir.path().join("mock-claude-ok.sh");
        std::fs::write(
            &bin_ok,
            format!(
                "#!/bin/sh\n\
                 if [ \"$1\" = \"--help\" ]; then echo '--permission-prompts --restricted --setting-sources'; exit 0; fi\n\
                 printf '%s\\n' \"$@\" > {:?}\n\
                 echo '{{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"DELEGATE: tau delegate\\nBROWSER: mock_backend\"}}'\n",
                args_log.display().to_string(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&bin_ok, std::fs::Permissions::from_mode(0o755)).unwrap();

        let secrets_path = dir.path().join("secrets.env");
        std::fs::write(&secrets_path, "TELEGRAM_BOT_TOKEN=test\n").unwrap();
        std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();

        let state_db = dir.path().join("tau.sqlite");
        {
            let _db = Db::open(&state_db).unwrap();
            let _mem = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        }

        let cfg_path = write_test_config(dir.path(), &ws, &secrets_path, &bin_ok, &state_db);
        let loaded = ResolvedConfig::load(&cfg_path).unwrap();
        crate::workspace_docs::sync_all_workspace_docs(&loaded, None, false);

        // Default run_doctor must NOT run live probes
        let default_rep = run_doctor(&cfg_path).await;
        assert!(!default_rep
            .checks
            .iter()
            .any(|c| c.name.starts_with("probe_instructions")));
        assert!(!args_log.exists());

        // Opt-in --probe-instructions runs the probe with --no-session-persistence + --append-system-prompt-file
        let probed = run_doctor_with_options(&cfg_path, true).await;
        assert!(probed.ok, "expected probe PASS, got: {probed:?}");
        assert!(probed
            .checks
            .iter()
            .any(|c| c.name == "probe_instructions:default/mock_backend"
                && c.status == CheckStatus::Pass));

        let logged = std::fs::read_to_string(&args_log).unwrap();
        let logged_lines: Vec<&str> = logged.lines().collect();
        assert!(logged_lines.contains(&"--no-session-persistence"));
        assert!(logged_lines
            .windows(2)
            .any(|w| w == ["--setting-sources", ""]));
        let bundle_path = dir
            .path()
            .join("instructions")
            .join("default.claude.md");
        assert!(logged_lines
            .windows(2)
            .any(|w| w[0] == "--append-system-prompt-file" && w[1] == bundle_path.display().to_string()));
        let bundle_text = std::fs::read_to_string(&bundle_path).unwrap();
        assert!(bundle_text.contains("# Probe Workspace Sentinel Heading"));
        assert!(bundle_text.contains("tau delegate"));

        // Failing probe (model attempts tool_use) must report FAIL
        let bin_tool = dir.path().join("mock-claude-tool.sh");
        std::fs::write(
            &bin_tool,
            "#!/bin/sh\n\
             if [ \"$1\" = \"--help\" ]; then echo '--permission-prompts --restricted --setting-sources'; exit 0; fi\n\
             echo '{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"tool_use\",\"name\":\"Read\",\"input\":{}}]}}'\n\
             echo '{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"DELEGATE: tau delegate\\nBROWSER: NONE\"}'\n",
        )
        .unwrap();
        std::fs::set_permissions(&bin_tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cfg_tool = write_test_config(dir.path(), &ws, &secrets_path, &bin_tool, &state_db);
        let tool_rep = run_doctor_with_options(&cfg_tool, true).await;
        assert!(!tool_rep.ok);
        assert!(tool_rep.checks.iter().any(|c| {
            c.name == "probe_instructions:default/mock_backend"
                && c.status == CheckStatus::Fail
                && c.detail.contains("tool call")
        }));
    }
}
