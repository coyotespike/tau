//! Orchestrator startup self-check shared by `tau doctor` and fresh orchestrator sessions.
//!
//! Verifies, per configured backend, that what the injected orchestrator hints promise is what
//! the generated vendor permission rules actually allow:
//! (a) memory writes (`MEMORY.md`, `STATE.md`, `memory/**`, and the vendor's own built-in
//!     auto-memory directory) are simulated against the generated allow/deny rules,
//! (b) every `tau ...` command referenced in generated hints parses with the real CLI,
//! (c) `MEMORY.md` at/over its byte budget is flagged with a compaction suggestion.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::agy_perms::{
    format_orchestrator_denial_hint, format_orchestrator_session_note_for,
    merge_settings_json_with_options, resolve_managed_plan, ManagedAgyPlan,
    OrchestratorToolDialect, ORCHESTRATOR_TAU_SUBCOMMANDS,
};
use crate::claude_perms::{
    resolve_claude_managed_plan, resolve_workspace_instruction_doc, ClaudeRuleVerdict,
};
use crate::config::{
    expand_tilde_str, AgyPermissionMode, BackendConfig, BackendKind, ProfileConfig, ResolvedConfig,
};
use crate::db::{unix_now, BackgroundJobRow, Db};
use crate::jobs::{
    build_worker_prompt_with_browser, format_fresh_session_job_context,
    format_job_completion_injection_with_meta, format_job_interrupted_injection_with_meta,
    WorkerBrowserHint,
};
use crate::memory::MEMORY_MD_WARN_BYTES;
use crate::session::{
    format_orchestrator_empty_turn_notice, format_permission_denial_plain_text_nudge,
    format_permission_denial_recovery_prompt, DeniedToolCall,
};
use crate::workspace_docs::{render_managed_block_for_doc, DocAudience};

/// Validates one `tau` command line (argv including the leading `tau`) against the real clap
/// CLI. Registered by the binary at startup because the clap definitions live in `main.rs`.
pub type CliValidator = fn(&[String]) -> Result<(), String>;

static CLI_VALIDATOR: OnceLock<CliValidator> = OnceLock::new();

/// Register the binary's clap-backed `tau` command validator (first registration wins).
pub fn register_cli_validator(validator: CliValidator) {
    let _ = CLI_VALIDATOR.set(validator);
}

fn cli_validator() -> Option<CliValidator> {
    CLI_VALIDATOR.get().copied()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfCheckSeverity {
    /// Advisory only: reported as a note under a PASS doctor check and never injected into
    /// orchestrator sessions (e.g. hint-only enforcement on a backend reachable only via a
    /// manual `/backend` switch).
    Info,
    Warn,
    Fail,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfCheckFinding {
    pub severity: SelfCheckSeverity,
    /// Check family: `memory_access`, `enforcement`, `hint_commands`, or `memory_budget`.
    pub check: &'static str,
    pub detail: String,
}

impl SelfCheckFinding {
    fn fail(check: &'static str, detail: String) -> Self {
        Self {
            severity: SelfCheckSeverity::Fail,
            check,
            detail,
        }
    }
    fn warn(check: &'static str, detail: String) -> Self {
        Self {
            severity: SelfCheckSeverity::Warn,
            check,
            detail,
        }
    }
}

/// Extract every backtick-quoted `tau ...` command from generated hint text.
pub fn extract_tau_commands(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut parts = text.split('`');
    // Odd segments sit inside backticks.
    parts.next();
    while let Some(inside) = parts.next() {
        let trimmed = inside.trim();
        if trimmed.starts_with("tau ") && !out.iter().any(|c| c == trimmed) {
            out.push(trimmed.to_string());
        }
        parts.next();
    }
    out
}

/// Concrete value substituted for `<placeholder>` tokens in hint commands.
pub const PLACEHOLDER_VALUE: &str = "job-1a2b3c4d";

/// Split a hint command into argv, substituting placeholders (`<job_id>`, `'...'`, `"..."`)
/// with concrete sample values so the line can be parsed by clap.
pub fn hint_command_argv(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    for ch in cmd.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => {
                quote = Some(ch);
                in_token = true;
            }
            None if ch.is_whitespace() => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            None => {
                cur.push(ch);
                in_token = true;
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out.into_iter()
        .map(|tok| {
            if tok.starts_with('<') && tok.ends_with('>') {
                PLACEHOLDER_VALUE.to_string()
            } else if tok == "..." {
                "sample".to_string()
            } else {
                tok
            }
        })
        .collect()
}

fn sample_job_row(profile_name: &str, backend_id: &str) -> BackgroundJobRow {
    BackgroundJobRow {
        job_id: "job-1a2b3c4d".to_string(),
        profile_name: profile_name.to_string(),
        chat_id: 1,
        thread_id: None,
        backend_id: backend_id.to_string(),
        workspace: "/tmp/ws".to_string(),
        prompt_preview: "sample".to_string(),
        status: "completed".to_string(),
        result_path: Some("/tmp/ws/.tau-jobs/job-1a2b3c4d.md".to_string()),
        result_preview: Some("done".to_string()),
        delivered_to_chat: true,
        injected_to_context: false,
        created_at: 0,
        started_at: Some(0),
        finished_at: Some(10),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        cohort_id: None,
        remote_peer: None,
        remote_job_id: None,
        vendor_session_id: None,
        tool_calls_count: 0,
        auto_resume_attempts: 0,
        resume_deadline: None,
        last_tool: None,
        card_id: None,
        prompt_full: None,
        model: None,
    }
}

/// Every generated hint/context block an orchestrator session on `dialect` can receive,
/// labelled by source (used by tests and the self-check to validate referenced commands).
pub fn generated_orchestrator_hints(
    profile_name: &str,
    dialect: OrchestratorToolDialect,
) -> Vec<(&'static str, String)> {
    let denied = [DeniedToolCall {
        tool_name: "Bash".to_string(),
        title: "ls".to_string(),
        reason: "not allowlisted".to_string(),
        signature: "bash|0".to_string(),
    }];
    let mut out = vec![
        (
            "orchestrator_session_note",
            format_orchestrator_session_note_for(
                profile_name,
                Some(AgyPermissionMode::Trusted),
                dialect,
            ),
        ),
        (
            "denial_recovery_prompt",
            format_permission_denial_recovery_prompt(profile_name, true, &denied, dialect),
        ),
        (
            "denial_plain_text_nudge",
            format_permission_denial_plain_text_nudge(profile_name, &denied),
        ),
        (
            "orchestrator_empty_turn_notice",
            format_orchestrator_empty_turn_notice(
                profile_name,
                &[("Bash".to_string(), "ls".to_string())],
            ),
        ),
        (
            "orchestrator_denial_hint",
            format_orchestrator_denial_hint(profile_name, "Bash", "ls"),
        ),
        (
            "job_interrupted_injection",
            format_job_interrupted_injection_with_meta(profile_name, "job-1a2b3c4d", "x", 1, 2),
        ),
    ];
    for (status, body) in [
        ("failed", "boom"),
        ("completed", "[ESCALATE_BROWSER: captcha]"),
    ] {
        out.push((
            "job_completion_injection",
            format_job_completion_injection_with_meta(
                profile_name,
                "job-1a2b3c4d",
                status,
                10,
                "x",
                Some("/tmp/ws/.tau-jobs/job-1a2b3c4d.md"),
                body,
                1,
                2,
            ),
        ));
    }
    let rows = [sample_job_row(profile_name, "backend")];
    if let Some(ctx) = format_fresh_session_job_context(&rows, 20) {
        out.push(("fresh_session_job_context", ctx));
    }
    out
}

/// Expand doc shorthand like `tau job list|show|cancel` into one argv per alternative (only the
/// first `|`-joined bare word is expanded; flag values like `photo|document` expand too).
pub fn expand_hint_alternatives(argv: &[String]) -> Vec<Vec<String>> {
    let Some(idx) = argv
        .iter()
        .position(|t| t.contains('|') && !t.starts_with('-') && !t.contains(' '))
    else {
        return vec![argv.to_vec()];
    };
    argv[idx]
        .split('|')
        .filter(|alt| !alt.is_empty())
        .map(|alt| {
            let mut v = argv.to_vec();
            v[idx] = alt.to_string();
            v
        })
        .collect()
}

/// Config-dependent generated text: managed `GEMINI.md`/`CLAUDE.md` blocks and the worker
/// preamble (with the self-service `tau browser` rule) for `profile`.
pub fn generated_config_hints(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
) -> Vec<(&'static str, String)> {
    let browser_backend = crate::browser::default_browser_backend(&cfg.raw, profile_name);
    vec![
        (
            "GEMINI.md managed block",
            render_managed_block_for_doc(
                cfg,
                profile_name,
                profile,
                env!("CARGO_PKG_VERSION"),
                DocAudience::Gemini,
            ),
        ),
        (
            "CLAUDE.md managed block",
            render_managed_block_for_doc(
                cfg,
                profile_name,
                profile,
                env!("CARGO_PKG_VERSION"),
                DocAudience::Claude,
            ),
        ),
        (
            "worker_preamble",
            build_worker_prompt_with_browser(
                "task",
                &profile.persistence,
                None,
                None,
                Some(WorkerBrowserHint {
                    profile_name,
                    browser_backend: browser_backend.as_deref(),
                }),
            ),
        ),
    ]
}

/// (b) Validate that every `tau ...` command referenced in generated hints parses.
pub fn check_hint_commands(
    hints: &[(&'static str, String)],
    validator: CliValidator,
) -> Vec<SelfCheckFinding> {
    let mut findings = Vec::new();
    for (source, text) in hints {
        for cmd in extract_tau_commands(text) {
            for argv in expand_hint_alternatives(&hint_command_argv(&cmd)) {
                // Doc shorthand like `tau peer list|ping|delegate <peer>` attaches a placeholder
                // to every alternative; accept an alternative that parses without placeholders.
                let without_placeholders: Vec<String> = argv
                    .iter()
                    .filter(|t| t.as_str() != PLACEHOLDER_VALUE)
                    .cloned()
                    .collect();
                if let Err(err) =
                    validator(&argv).or_else(|e| validator(&without_placeholders).map_err(|_| e))
                {
                    findings.push(SelfCheckFinding::fail(
                        "hint_commands",
                        format!(
                            "{source}: `{}` is not a valid tau command ({err})",
                            argv.join(" ")
                        ),
                    ));
                }
            }
        }
    }
    findings
}

/// (c) `MEMORY.md` at/over its byte budget (WARN with a compaction suggestion).
pub fn check_memory_md_budget(workspace: &Path) -> Option<SelfCheckFinding> {
    let bytes = std::fs::metadata(workspace.join("MEMORY.md")).ok()?.len() as usize;
    memory_md_budget_finding(bytes)
}

fn memory_md_budget_finding(bytes: usize) -> Option<SelfCheckFinding> {
    // "At budget" = within 5% of the limit (the rendered `4.0/4.0 KiB` state).
    if bytes * 100 < MEMORY_MD_WARN_BYTES * 95 {
        return None;
    }
    Some(SelfCheckFinding::warn(
        "memory_budget",
        format!(
            "MEMORY.md is {:.1}/{:.1} KiB ({bytes} bytes, at/over budget); compact it: merge or supersede one-liners in place and move detail into `memory/YYYY-MM-DD.md`",
            bytes as f64 / 1024.0,
            MEMORY_MD_WARN_BYTES as f64 / 1024.0,
        ),
    ))
}

/// Coarse per-backend description of how the orchestrator is enforced (for reports/tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestratorBackendFamily {
    Agy,
    Claude,
    Codex,
    /// Other headless protocols (e.g. `agy_stream_json` local wrappers): no managed plan.
    OtherHeadless,
    OtherAcp,
}

impl OrchestratorBackendFamily {
    pub fn of(backend: &BackendConfig) -> Self {
        if backend.is_claude_stream_json_backend() {
            Self::Claude
        } else if backend.kind == BackendKind::HeadlessCli {
            if backend.protocol.as_deref() == Some("codex_jsonl") {
                Self::Codex
            } else {
                Self::OtherHeadless
            }
        } else if backend.is_agy_backend() {
            Self::Agy
        } else {
            Self::OtherAcp
        }
    }
}

fn agy_rule_covers(rules: &[String], tool: &str, path: &Path) -> bool {
    rules.iter().any(|r| {
        r.strip_prefix(tool)
            .and_then(|r| r.strip_prefix('('))
            .and_then(|r| r.strip_suffix(')'))
            .is_some_and(|p| path.starts_with(p.trim_end_matches(['*', '/'])))
    })
}

fn simulate_agy(plan: &ManagedAgyPlan, tool: &str, path: &Path) -> ClaudeRuleVerdict {
    if agy_rule_covers(&plan.deny_rules, tool, path) {
        ClaudeRuleVerdict::Denied
    } else if agy_rule_covers(&plan.allow_rules, tool, path) {
        ClaudeRuleVerdict::Allowed
    } else {
        ClaudeRuleVerdict::NotAllowed
    }
}

/// Memory files the orchestrator note promises are writable on every backend.
fn promised_memory_targets(workspace: &Path) -> Vec<PathBuf> {
    vec![
        workspace.join("MEMORY.md"),
        workspace.join("STATE.md"),
        workspace.join("memory").join("2000-01-01.md"),
    ]
}

/// (a) Simulate memory reads/writes for `profile` running as an orchestrator on `backend`.
pub fn check_memory_access_for_backend(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
) -> Vec<SelfCheckFinding> {
    let mut findings = Vec::new();
    let label = format!("{profile_name}@{backend_id}");
    let workspace = match expand_tilde_str(profile.workspace.trim()) {
        Ok(ws) => ws,
        Err(err) => {
            findings.push(SelfCheckFinding::fail(
                "memory_access",
                format!("{label}: cannot expand workspace ({err})"),
            ));
            return findings;
        }
    };
    let verdict_problem = |tool: &str, path: &Path, v: ClaudeRuleVerdict| -> Option<String> {
        match v {
            ClaudeRuleVerdict::Allowed => None,
            ClaudeRuleVerdict::Denied => Some(format!(
                "{label}: {tool} on {} is DENIED by generated rules although orchestrator hints promise memory writes",
                path.display()
            )),
            ClaudeRuleVerdict::NotAllowed => Some(format!(
                "{label}: {tool} on {} is not allowlisted (auto-denied) although orchestrator hints promise memory writes",
                path.display()
            )),
        }
    };

    match OrchestratorBackendFamily::of(backend) {
        OrchestratorBackendFamily::Claude => {
            let plan = match resolve_claude_managed_plan(
                cfg,
                profile_name,
                profile,
                backend_id,
                backend,
                Some(&workspace),
                None,
            ) {
                Ok(Some(p)) => p,
                Ok(None) => return findings,
                Err(err) => {
                    findings.push(SelfCheckFinding::fail(
                        "memory_access",
                        format!("{label}: cannot build Claude plan ({err:#})"),
                    ));
                    return findings;
                }
            };
            if plan.mode != AgyPermissionMode::Orchestrator {
                return findings;
            }
            let writes_promised = plan
                .allow_rules
                .iter()
                .any(|r| r.starts_with("Write(") && r.contains("MEMORY.md"));
            if !writes_promised {
                return findings;
            }
            for target in plan.memory_write_targets() {
                for tool in ["Read", "Edit", "Write"] {
                    if let Some(p) =
                        verdict_problem(tool, &target, plan.simulate_file_tool(tool, &target))
                    {
                        findings.push(SelfCheckFinding::fail("memory_access", p));
                    }
                }
            }
        }
        OrchestratorBackendFamily::Agy | OrchestratorBackendFamily::OtherAcp => {
            let plan = match resolve_managed_plan(
                cfg,
                profile_name,
                profile,
                backend_id,
                backend,
                None,
                None,
            ) {
                Ok(Some(p)) => p,
                Ok(None) => return findings,
                Err(err) => {
                    findings.push(SelfCheckFinding::fail(
                        "memory_access",
                        format!("{label}: cannot build agy plan ({err:#})"),
                    ));
                    return findings;
                }
            };
            if plan.mode != AgyPermissionMode::Orchestrator
                || !plan
                    .allow_rules
                    .iter()
                    .any(|r| r.starts_with("write_file("))
            {
                return findings;
            }
            for target in promised_memory_targets(&workspace) {
                for tool in ["read_file", "write_file"] {
                    if let Some(p) =
                        verdict_problem(tool, &target, simulate_agy(&plan, tool, &target))
                    {
                        findings.push(SelfCheckFinding::fail("memory_access", p));
                    }
                }
            }
        }
        OrchestratorBackendFamily::Codex | OrchestratorBackendFamily::OtherHeadless => {
            // Every `tau` control-plane command (delegate/job/browser/...) talks to the hub over
            // localhost HTTP, which codex's `workspace-write` seatbelt blocks unless network
            // access is enabled (verified with codex-cli 0.178 `codex sandbox`: HTTP 000 vs 200).
            if OrchestratorBackendFamily::of(backend) == OrchestratorBackendFamily::Codex
                && !codex_sandbox_allows_local_hub(&backend.args)
            {
                findings.push(SelfCheckFinding::warn(
                    "hub_reach",
                    format!(
                        "{label}: codex sandbox blocks localhost (unless ~/.codex/config.toml enables it), so `tau` commands run inside codex turns cannot reach the hub (add `-c sandbox_workspace_write.network_access=true` to the backend args to allow it; this opens all outbound network for codex; workers otherwise fall back to the ESCALATE_BROWSER stop tag)"
                    ),
                ));
            }
            // `codex exec` has no tau-managed permission plan: orchestrator rules are hint-only
            // and memory writes depend on the static `--sandbox` level.
            if profile.effective_permission_mode(Some(backend)).is_none()
                && profile
                    .permissions
                    .as_ref()
                    .and_then(|p| p.mode)
                    .is_some_and(|m| m == AgyPermissionMode::Orchestrator)
            {
                findings.push(SelfCheckFinding::warn(
                    "enforcement",
                    format!(
                        "{label}: orchestrator mode is not enforced on {} backends (no generated permission rules; shell/edit limits are hint-only)",
                        backend.protocol.as_deref().unwrap_or("headless_cli")
                    ),
                ));
                let read_only = backend
                    .args
                    .windows(2)
                    .any(|w| w[0] == "--sandbox" && w[1] == "read-only")
                    || backend.args.iter().any(|a| a == "--sandbox=read-only");
                if read_only {
                    findings.push(SelfCheckFinding::fail(
                        "memory_access",
                        format!(
                            "{label}: codex `--sandbox read-only` blocks MEMORY.md/STATE.md/memory/** writes promised by orchestrator hints"
                        ),
                    ));
                }
            }
        }
    }
    findings
}

/// Whether codex `exec` args let sandboxed commands reach tau's localhost HTTP hub: full access
/// (`--sandbox danger-full-access` / `--dangerously-bypass-approvals-and-sandbox`) or
/// `workspace-write` with `sandbox_workspace_write.network_access=true`. The `--sandbox` flag
/// wins over `-c sandbox_mode=...`; with neither, the mode comes from `~/.codex/config.toml`
/// (unknown here), so this conservatively returns `false`.
pub fn codex_sandbox_allows_local_hub(args: &[String]) -> bool {
    let unquote = |v: &str| v.trim().trim_matches(['"', '\'']).to_string();
    let mut flag_mode: Option<String> = None;
    let mut config_mode: Option<String> = None;
    let mut network = false;
    let mut it = args.iter().map(String::as_str);
    while let Some(a) = it.next() {
        let config_kv = match a {
            "--dangerously-bypass-approvals-and-sandbox" | "--yolo" => return true,
            "--sandbox" | "-s" => {
                flag_mode = it.next().map(unquote);
                None
            }
            "-c" | "--config" => it.next().map(str::to_string),
            _ => {
                if let Some(v) = a.strip_prefix("--sandbox=") {
                    flag_mode = Some(unquote(v));
                }
                a.strip_prefix("--config=").map(str::to_string)
            }
        };
        if let Some(kv) = config_kv {
            let kv: String = kv.chars().filter(|c| !c.is_whitespace()).collect();
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "sandbox_workspace_write.network_access" => network = unquote(v) == "true",
                    "sandbox_mode" => config_mode = Some(unquote(v)),
                    _ => {}
                }
            }
        }
    }
    match flag_mode.or(config_mode).as_deref() {
        Some("danger-full-access") => true,
        Some("workspace-write") => network,
        _ => false,
    }
}

/// Every configured backend a profile's orchestrator chat could run on: primary + fallbacks
/// first, then all other configured backends (reachable via `/backend` switching), flagged
/// `false` for "not in the profile's backend list".
fn profile_candidate_backends<'a>(
    cfg: &'a ResolvedConfig,
    profile: &'a ProfileConfig,
) -> Vec<(&'a str, bool)> {
    let mut out: Vec<(&str, bool)> = vec![(profile.primary_backend.as_str(), true)];
    for b in &profile.fallback_backends {
        if !out.iter().any(|(id, _)| id == b) {
            out.push((b.as_str(), true));
        }
    }
    let mut others: Vec<&str> = cfg
        .raw
        .backends
        .keys()
        .map(String::as_str)
        .filter(|id| !out.iter().any(|(o, _)| o == id))
        .collect();
    others.sort_unstable();
    out.extend(others.into_iter().map(|id| (id, false)));
    out
}

/// Run the full orchestrator self-check for one `(profile, backend)` pair.
pub fn run_orchestrator_selfcheck_for_backend(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
) -> Vec<SelfCheckFinding> {
    let mut findings =
        check_memory_access_for_backend(cfg, profile_name, profile, backend_id, backend);
    if let Some(validator) = cli_validator() {
        let mut hints = generated_orchestrator_hints(
            profile_name,
            OrchestratorToolDialect::for_backend(backend),
        );
        hints.extend(generated_config_hints(cfg, profile_name, profile));
        for mut f in check_hint_commands(&hints, validator) {
            f.detail = format!("{profile_name}@{backend_id}: {}", f.detail);
            findings.push(f);
        }
    }
    findings
}

/// The profile's explicitly designated `browser_backend`. When it is not also in the profile's
/// primary/fallback chain it is a browser-only worker (spawned by `tau browser`), never an
/// orchestrator chat backend for that profile, so orchestrator checks do not apply to it.
fn designated_browser_backend(profile: &ProfileConfig) -> Option<&str> {
    profile
        .browser_backend
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
}

/// Run the orchestrator self-check for every enabled profile across every backend it can run
/// interactive turns on, plus the MEMORY.md budget check per workspace.
///
/// Backends outside the profile's primary/fallback chain are only reachable through a manual
/// `/backend` switch: browser-only backends are skipped, and "hint-only enforcement" advisories
/// are downgraded to [`SelfCheckSeverity::Info`] (the live session check still WARNs if the
/// owner actually switches to one). Broken memory rules or hint commands stay WARN/FAIL.
pub fn run_orchestrator_selfcheck(cfg: &ResolvedConfig) -> Vec<SelfCheckFinding> {
    let mut findings = Vec::new();
    for (profile_name, profile) in &cfg.raw.profiles {
        if !profile.enabled {
            continue;
        }
        let browser_only = designated_browser_backend(profile);
        for (backend_id, listed) in profile_candidate_backends(cfg, profile) {
            if !listed && browser_only == Some(backend_id) {
                continue;
            }
            let Some(backend) = cfg.raw.backends.get(backend_id) else {
                continue;
            };
            for mut f in run_orchestrator_selfcheck_for_backend(
                cfg,
                profile_name,
                profile,
                backend_id,
                backend,
            ) {
                if !listed {
                    if matches!(f.check, "enforcement" | "hub_reach")
                        && f.severity == SelfCheckSeverity::Warn
                    {
                        f.severity = SelfCheckSeverity::Info;
                    }
                    f.detail.push_str(
                        " (backend not in profile primary/fallbacks; reachable via /backend)",
                    );
                }
                findings.push(f);
            }
        }
        if let Ok(ws) = expand_tilde_str(profile.workspace.trim()) {
            if let Some(mut f) = check_memory_md_budget(&ws) {
                f.detail = format!("{profile_name}: {}", f.detail);
                findings.push(f);
            }
        }
    }
    findings
}

/// Format self-check findings as a factual context block injected into a fresh orchestrator
/// session (`None` when everything passed).
pub fn format_selfcheck_session_warning(findings: &[SelfCheckFinding]) -> Option<String> {
    let findings: Vec<&SelfCheckFinding> = findings
        .iter()
        .filter(|f| f.severity != SelfCheckSeverity::Info)
        .collect();
    if findings.is_empty() {
        return None;
    }
    let mut lines = vec!["[tau startup self-check warnings:".to_string()];
    for f in findings.iter().take(6) {
        let sev = match f.severity {
            SelfCheckSeverity::Fail => "FAIL",
            SelfCheckSeverity::Warn => "WARN",
            SelfCheckSeverity::Info => "INFO",
        };
        lines.push(format!("- {sev} {}: {}", f.check, f.detail));
    }
    if findings.len() > 6 {
        lines.push(format!(
            "- … {} more (run `tau doctor`)",
            findings.len() - 6
        ));
    }
    lines.push(
        "Tell the owner if a FAIL blocks the request; do not retry a denied path.]".to_string(),
    );
    Some(lines.join("\n"))
}

// ---------------------------------------------------------------------------
// Phase 1 `tau selftest` engine, startup degraded fallback, hub_kv tracking,
// and weekly canary capability tour helper.
// ---------------------------------------------------------------------------

/// Compute a short 16-hex-char SHA-256 digest of a UTF-8 string (e.g. rendered settings JSON).
pub fn compute_str_sha256_short(input: &str) -> String {
    let full = hex::encode(Sha256::digest(input.as_bytes()));
    full[..16.min(full.len())].to_string()
}

/// Compute a deterministic hash of a `ManagedAgyPlan`'s effective rendered settings JSON.
pub fn compute_agy_plan_hash(plan: &ManagedAgyPlan) -> String {
    let rendered = merge_settings_json_with_options(
        None,
        &plan.allow_rules,
        &plan.ask_rules,
        &plan.deny_rules,
        plan.strict_orchestrator_settings,
        plan.enable_terminal_sandbox,
    )
    .unwrap_or_default();
    compute_str_sha256_short(&rendered)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelftestFindingRecord {
    pub severity: String, // "fail" | "warn" | "info"
    pub check: String,
    pub detail: String,
}

impl From<&SelfCheckFinding> for SelftestFindingRecord {
    fn from(f: &SelfCheckFinding) -> Self {
        let sev = match f.severity {
            SelfCheckSeverity::Fail => "fail",
            SelfCheckSeverity::Warn => "warn",
            SelfCheckSeverity::Info => "info",
        };
        Self {
            severity: sev.to_string(),
            check: f.check.to_string(),
            detail: f.detail.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelftestBackendResult {
    pub profile: String,
    pub backend: String,
    pub driver: String,
    pub listed_in_profile: bool,
    pub passed: bool,
    pub perms_hash: String,
    pub cli_version: String,
    pub instruction_doc_confirmed: bool,
    pub findings: Vec<SelftestFindingRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelftestReport {
    pub ok: bool,
    pub tau_version: String,
    pub checked_pairs: usize,
    pub failed_pairs: usize,
    pub warn_count: usize,
    pub results: Vec<SelftestBackendResult>,
    /// Per-profile recommended fallback substitution when the primary backend failed selftest.
    pub substitutions: BTreeMap<String, String>,
    /// Read-only SQLite core-table schema probe findings (populated on failure).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schema_checks: Vec<SelftestFindingRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedSelftestState {
    pub perms_hash: String,
    pub cli_version: String,
    pub passed: bool,
    pub checked_at: i64,
}

/// Default short timeout for probing `<backend_cli> --version` at startup (never blocks daemon boot).
pub const CLI_VERSION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Best-effort async read of `<command> --version` with a strict bounded timeout and process-group
/// cleanup so a hung CLI binary can NEVER block daemon startup.
pub async fn detect_backend_cli_version_async(
    backend: &BackendConfig,
    timeout: std::time::Duration,
) -> String {
    let cmd_str = backend.command.trim();
    if cmd_str.is_empty() {
        return String::new();
    }
    let mut cmd = tokio::process::Command::new(cmd_str);
    cmd.arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let Ok(child) = cmd.spawn() else {
        return String::new();
    };
    let pid = child.id();
    let Ok(Ok(out)) = tokio::time::timeout(timeout, child.wait_with_output()).await else {
        #[cfg(unix)]
        if let Some(p) = pid {
            use nix::sys::signal::{killpg, Signal};
            use nix::unistd::Pid;
            let _ = killpg(Pid::from_raw(p as i32), Signal::SIGKILL);
        }
        return String::new();
    };
    if !out.status.success() {
        return String::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .chars()
        .take(80)
        .collect()
}

/// Best-effort synchronous read of `<command> --version` with a strict 3s timeout (zero network).
pub fn detect_backend_cli_version(backend: &BackendConfig) -> String {
    detect_backend_cli_version_with_timeout(backend, CLI_VERSION_TIMEOUT)
}

pub fn detect_backend_cli_version_with_timeout(
    backend: &BackendConfig,
    timeout: std::time::Duration,
) -> String {
    use std::io::Read;
    let cmd_str = backend.command.trim();
    if cmd_str.is_empty() {
        return String::new();
    }
    let mut cmd = Command::new(cmd_str);
    cmd.arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let Ok(mut child) = cmd.spawn() else {
        return String::new();
    };
    let pid = child.id();
    let mut stdout_pipe = child.stdout.take();
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let started = std::time::Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    #[cfg(unix)]
                    {
                        use nix::sys::signal::{killpg, Signal};
                        use nix::unistd::Pid;
                        let _ = killpg(Pid::from_raw(pid as i32), Signal::SIGKILL);
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = child.kill();
                    }
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let bytes = out_handle.join().unwrap_or_default();
    let Some(st) = status else {
        return String::new();
    };
    if !st.success() {
        return String::new();
    }
    let stdout = String::from_utf8_lossy(&bytes);
    stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .chars()
        .take(80)
        .collect()
}

fn claude_rule_allows_tau_subcommand(plan: &crate::claude_perms::ManagedClaudePlan, sub: &str) -> bool {
    let deny_colon = format!("Bash(tau {sub}:*)");
    let deny_space = format!("Bash(tau {sub} *)");
    let deny_plain = format!("Bash(tau {sub})");
    if plan.deny_rules.iter().any(|d| {
        d == &deny_colon
            || d == &deny_space
            || d == &deny_plain
            || d == "Bash(tau:*)"
            || d == "Bash(tau *)"
            || d == "Bash(*)"
    }) {
        return false;
    }
    plan.allow_rules.iter().any(|a| {
        a == &deny_colon
            || a == &deny_space
            || a == &deny_plain
            || a.starts_with(&format!("Bash(tau {sub} "))
            || a == "Bash(tau:*)"
            || a == "Bash(tau *)"
    })
}

fn agy_rule_allows_tau_subcommand(plan: &ManagedAgyPlan, sub: &str) -> bool {
    // `report` is runtime-inspected via `check_orchestrator_tau_command_line` rather than
    // statically seeded in `settings.json`, while `board`, `browser`, `heal`, and `update` are
    // seeded with safe action/flag prefixes; check that no static deny shadows `sub` and that it
    // is in `ORCHESTRATOR_TAU_SUBCOMMANDS`.
    let denied = plan.deny_rules.iter().any(|d| {
        d == &format!("command(tau {sub})")
            || d == &format!("command(tau {sub}*)")
            || d == "command(tau*)"
    });
    if denied {
        return false;
    }
    if matches!(sub, "board" | "report" | "browser" | "heal" | "update") {
        return ORCHESTRATOR_TAU_SUBCOMMANDS.contains(&sub);
    }
    plan.allow_rules.iter().any(|a| {
        a == &format!("command(tau {sub})")
            || a == &format!("command(tau {sub}*)")
            || a.starts_with(&format!("command(tau {sub} "))
            || a == "command(tau*)"
    })
}

/// Extract all tau subcommands claimed as allowlisted in the managed block or
/// built-in skills.
fn extract_claimed_tau_subcommands(cfg: &ResolvedConfig, profile_name: &str, profile: &ProfileConfig, audience: DocAudience) -> Vec<String> {
    let mut subs = Vec::new();
    let block = render_managed_block_for_doc(
        cfg,
        profile_name,
        profile,
        env!("CARGO_PKG_VERSION"),
        audience,
    );
    for cmd in extract_tau_commands(&block) {
        let argv = hint_command_argv(&cmd);
        if let Some(sub) = argv.get(1) {
            if !sub.starts_with('<') && !subs.contains(sub) {
                subs.push(sub.clone());
            }
        }
    }
    // Also parse the explicit `- **Allowlisted \`tau\` commands:** ... .` bullet list
    // (stopping at the first sentence terminator `.` so trailing notes like `tau` in the
    // sandbox sentence are never misparsed as subcommands).
    for line in block.lines() {
        if let Some(rest) = line.strip_prefix("- **Allowlisted `tau` commands:**") {
            let list_part = rest.split('.').next().unwrap_or(rest);
            let mut parts = list_part.split('`');
            parts.next();
            while let Some(sub) = parts.next() {
                let trimmed = sub.trim();
                if !trimmed.is_empty()
                    && !trimmed.contains(' ')
                    && !trimmed.contains('/')
                    && !trimmed.contains('=')
                    && !subs.iter().any(|s| s == trimmed)
                {
                    subs.push(trimmed.to_string());
                }
                parts.next();
            }
        }
    }
    subs
}

/// Verify instruction delivery for one `(profile, backend)` pair across every driver family.
pub fn check_instruction_delivery_for_backend(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    workspace: &Path,
) -> (bool, Vec<SelfCheckFinding>) {
    let mut findings = Vec::new();
    let label = format!("{profile_name}@{backend_id}");
    match OrchestratorBackendFamily::of(backend) {
        OrchestratorBackendFamily::Claude => {
            match resolve_claude_managed_plan(
                cfg,
                profile_name,
                profile,
                backend_id,
                backend,
                Some(workspace),
                None,
            ) {
                Ok(Some(plan)) => {
                    if plan.mode == AgyPermissionMode::Locked {
                        return (true, findings);
                    }
                    if plan.instruction_doc_path.is_none() {
                        findings.push(SelfCheckFinding::fail(
                            "instruction_delivery",
                            format!(
                                "{label}: Claude plan resolved no workspace instruction doc (expected CLAUDE.md or AGENTS.md for --append-system-prompt-file)"
                            ),
                        ));
                        return (false, findings);
                    }
                    let flags = plan.build_cli_flags("selftest-settings.json");
                    let has_flag = flags
                        .windows(2)
                        .any(|w| w[0] == "--append-system-prompt-file" && !w[1].is_empty());
                    if !has_flag {
                        findings.push(SelfCheckFinding::fail(
                            "instruction_delivery",
                            format!(
                                "{label}: Claude CLI flags omit --append-system-prompt-file despite --setting-sources \"\""
                            ),
                        ));
                        return (false, findings);
                    }
                    (true, findings)
                }
                Ok(None) => {
                    let doc = resolve_workspace_instruction_doc(workspace, &[]);
                    (doc.is_some(), findings)
                }
                Err(err) => {
                    findings.push(SelfCheckFinding::fail(
                        "instruction_delivery",
                        format!("{label}: failed to resolve Claude plan ({err:#})"),
                    ));
                    (false, findings)
                }
            }
        }
        OrchestratorBackendFamily::Agy | OrchestratorBackendFamily::OtherAcp => {
            let has_doc = workspace.join("GEMINI.md").exists() || workspace.join("AGENTS.md").exists();
            if !has_doc {
                findings.push(SelfCheckFinding::warn(
                    "instruction_delivery",
                    format!("{label}: workspace lacks GEMINI.md/AGENTS.md"),
                ));
            }
            (has_doc, findings)
        }
        OrchestratorBackendFamily::Codex => {
            let has_doc = workspace.join("AGENTS.md").exists()
                || workspace.join("CLAUDE.md").exists()
                || workspace.join("GEMINI.md").exists();
            if !has_doc {
                findings.push(SelfCheckFinding::warn(
                    "instruction_delivery",
                    format!("{label}: workspace lacks AGENTS.md for codex instruction bundle"),
                ));
            }
            (has_doc, findings)
        }
        OrchestratorBackendFamily::OtherHeadless => (true, findings),
    }
}

/// Lightweight read-only core-table schema probe for `tau.sqlite` and `board.sqlite` so
/// `tau selftest` catches missing columns/tables (like `background_jobs.model`) immediately.
fn check_sqlite_schemas_readonly(cfg: &ResolvedConfig) -> Vec<SelftestFindingRecord> {
    let mut findings = Vec::new();

    if cfg.state_db_path.is_file() {
        let probe = rusqlite::Connection::open_with_flags(
            &cfg.state_db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(anyhow::Error::from)
        .and_then(|conn| {
            let _ = conn.pragma_update(None, "busy_timeout", 2000);
            crate::db::probe_tau_sqlite_schema(&conn)
        });
        if let Err(err) = probe {
            findings.push(SelftestFindingRecord {
                severity: "fail".to_string(),
                check: "sqlite_schema".to_string(),
                detail: format!("tau.sqlite: {err:#}"),
            });
        }
    }

    if let Some(board_path) = crate::memory::resolve_optional_board_db(cfg) {
        if board_path.is_file() {
            let probe = rusqlite::Connection::open_with_flags(
                &board_path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
                    | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .map_err(anyhow::Error::from)
            .and_then(|conn| {
                let _ = conn.pragma_update(None, "busy_timeout", 2000);
                crate::board::probe_board_sqlite_schema(&conn)
            });
            if let Err(err) = probe {
                findings.push(SelftestFindingRecord {
                    severity: "fail".to_string(),
                    check: "sqlite_schema".to_string(),
                    detail: format!("board.sqlite: {err:#}"),
                });
            }
        }
    }

    findings
}

/// Zero-quota, in-process `tau selftest` across every enabled profile (or `profile_filter`) x
/// every configured backend it can run on. Builds real permission plans in a temporary directory
/// without modifying live settings files.
pub fn run_full_selftest(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
) -> SelftestReport {
    let temp_root = std::env::temp_dir().join(format!("tau-selftest-{}", uuid::Uuid::new_v4().simple()));
    let _ = std::fs::create_dir_all(&temp_root);

    let mut results = Vec::new();
    let mut substitutions: BTreeMap<String, String> = BTreeMap::new();

    for (profile_name, profile) in &cfg.raw.profiles {
        if !profile.enabled {
            continue;
        }
        if let Some(filter) = profile_filter.map(str::trim).filter(|s| !s.is_empty()) {
            if profile_name != filter {
                continue;
            }
        }

        let browser_only = designated_browser_backend(profile);
        let workspace = expand_tilde_str(profile.workspace.trim()).ok();

        for (backend_id, listed) in profile_candidate_backends(cfg, profile) {
            if !listed && browser_only == Some(backend_id) {
                continue;
            }
            let Some(backend) = cfg.raw.backends.get(backend_id) else {
                continue;
            };
            let driver = crate::bugs::driver_name_for_backend(backend).to_string();
            let cli_version = detect_backend_cli_version(backend);
            let mut findings = run_orchestrator_selfcheck_for_backend(
                cfg,
                profile_name,
                profile,
                backend_id,
                backend,
            );

            // Check 1 & 2: Build real permission plan into temp dir + verify managed-block claims
            // match driver allow/deny rules.
            let mut perms_hash = String::new();
            let audience = if backend.is_claude_stream_json_backend() {
                DocAudience::Claude
            } else if backend.is_agy_backend() {
                DocAudience::Gemini
            } else {
                DocAudience::Shared
            };
            let claimed_subs = extract_claimed_tau_subcommands(cfg, profile_name, profile, audience);

            match OrchestratorBackendFamily::of(backend) {
                OrchestratorBackendFamily::Claude => {
                    match resolve_claude_managed_plan(
                        cfg,
                        profile_name,
                        profile,
                        backend_id,
                        backend,
                        workspace.as_deref(),
                        None,
                    ) {
                        Ok(Some(plan)) => {
                            perms_hash = compute_str_sha256_short(&plan.settings_json);
                            let temp_file = temp_root.join(format!("{profile_name}-{backend_id}.json"));
                            let _ = std::fs::write(&temp_file, &plan.settings_json);
                            if plan.mode == AgyPermissionMode::Orchestrator {
                                for sub in &claimed_subs {
                                    if !ORCHESTRATOR_TAU_SUBCOMMANDS.contains(&sub.as_str()) {
                                        findings.push(SelfCheckFinding::fail(
                                            "claims_match_permissions",
                                            format!(
                                                "{profile_name}@{backend_id}: managed doc claims `tau {sub}` which is not in ORCHESTRATOR_TAU_SUBCOMMANDS"
                                            ),
                                        ));
                                    } else if !claude_rule_allows_tau_subcommand(&plan, sub) {
                                        findings.push(SelfCheckFinding::fail(
                                            "claims_match_permissions",
                                            format!(
                                                "{profile_name}@{backend_id}: managed doc claims `tau {sub}` but Claude rules do not allow it"
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            findings.push(SelfCheckFinding::fail(
                                "permission_plan",
                                format!("{profile_name}@{backend_id}: failed to build Claude plan ({err:#})"),
                            ));
                        }
                    }
                }
                OrchestratorBackendFamily::Agy | OrchestratorBackendFamily::OtherAcp => {
                    match resolve_managed_plan(
                        cfg,
                        profile_name,
                        profile,
                        backend_id,
                        backend,
                        None,
                        None,
                    ) {
                        Ok(Some(plan)) => {
                            let rendered = merge_settings_json_with_options(
                                None,
                                &plan.allow_rules,
                                &plan.ask_rules,
                                &plan.deny_rules,
                                plan.strict_orchestrator_settings,
                                plan.enable_terminal_sandbox,
                            )
                            .unwrap_or_default();
                            perms_hash = compute_str_sha256_short(&rendered);
                            let temp_file = temp_root.join(format!("{profile_name}-{backend_id}.json"));
                            let _ = std::fs::write(&temp_file, &rendered);
                            if plan.mode == AgyPermissionMode::Orchestrator {
                                for sub in &claimed_subs {
                                    if !ORCHESTRATOR_TAU_SUBCOMMANDS.contains(&sub.as_str()) {
                                        findings.push(SelfCheckFinding::fail(
                                            "claims_match_permissions",
                                            format!(
                                                "{profile_name}@{backend_id}: managed doc claims `tau {sub}` which is not in ORCHESTRATOR_TAU_SUBCOMMANDS"
                                            ),
                                        ));
                                    } else if !agy_rule_allows_tau_subcommand(&plan, sub) {
                                        findings.push(SelfCheckFinding::fail(
                                            "claims_match_permissions",
                                            format!(
                                                "{profile_name}@{backend_id}: managed doc claims `tau {sub}` but agy rules do not allow it"
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            findings.push(SelfCheckFinding::fail(
                                "permission_plan",
                                format!("{profile_name}@{backend_id}: failed to build agy plan ({err:#})"),
                            ));
                        }
                    }
                }
                OrchestratorBackendFamily::Codex | OrchestratorBackendFamily::OtherHeadless => {}
            }

            // Check 4: Instruction delivery confirmed
            let instruction_doc_confirmed = if let Some(ref ws) = workspace {
                let (ok_inst, inst_findings) = check_instruction_delivery_for_backend(
                    cfg,
                    profile_name,
                    profile,
                    backend_id,
                    backend,
                    ws,
                );
                findings.extend(inst_findings);
                ok_inst
            } else {
                false
            };

            if !listed {
                for f in &mut findings {
                    if matches!(f.check, "enforcement" | "hub_reach")
                        && f.severity == SelfCheckSeverity::Warn
                    {
                        f.severity = SelfCheckSeverity::Info;
                    }
                }
            }

            let passed = !findings
                .iter()
                .any(|f| f.severity == SelfCheckSeverity::Fail);

            results.push(SelftestBackendResult {
                profile: profile_name.clone(),
                backend: backend_id.to_string(),
                driver,
                listed_in_profile: listed,
                passed,
                perms_hash,
                cli_version,
                instruction_doc_confirmed,
                findings: findings.iter().map(SelftestFindingRecord::from).collect(),
            });
        }

        // Compute fallback substitution if the profile's primary backend failed selftest.
        let primary_failed = results.iter().any(|r| {
            r.profile == *profile_name && r.backend == profile.primary_backend && !r.passed
        });
        if primary_failed {
            if let Some(next_ok) = profile.fallback_backends.iter().find(|fb| {
                results
                    .iter()
                    .any(|r| r.profile == *profile_name && r.backend == **fb && r.passed)
            }) {
                substitutions.insert(profile_name.clone(), next_ok.clone());
            }
        }
    }

    let _ = std::fs::remove_dir_all(&temp_root);

    let schema_checks = check_sqlite_schemas_readonly(cfg);
    let schema_failed = schema_checks.iter().any(|f| f.severity == "fail");
    let failed_pairs = results.iter().filter(|r| !r.passed).count();
    let warn_count = results
        .iter()
        .flat_map(|r| r.findings.iter())
        .filter(|f| f.severity == "warn")
        .count();

    SelftestReport {
        ok: failed_pairs == 0 && !schema_failed,
        tau_version: env!("CARGO_PKG_VERSION").to_string(),
        checked_pairs: results.len(),
        failed_pairs,
        warn_count,
        results,
        substitutions,
        schema_checks,
    }
}

pub fn format_selftest_report(report: &SelftestReport) -> String {
    let mut out = format!(
        "tau selftest v{} ({} pair(s), {} failed, {} warn)\n",
        report.tau_version, report.checked_pairs, report.failed_pairs, report.warn_count
    );
    for s in &report.schema_checks {
        out.push_str(&format!(
            "[{}] {}: {}\n",
            s.severity.to_ascii_uppercase(),
            s.check,
            s.detail
        ));
    }
    for r in &report.results {
        let tag = if r.passed { "PASS" } else { "FAIL" };
        let hash = if r.perms_hash.is_empty() {
            "-"
        } else {
            &r.perms_hash
        };
        let cli = if r.cli_version.is_empty() {
            "-"
        } else {
            &r.cli_version
        };
        out.push_str(&format!(
            "[{tag}] {}@{} (driver={}, perms={}, inst={}, cli={})\n",
            r.profile, r.backend, r.driver, hash, r.instruction_doc_confirmed, cli
        ));
        for f in &r.findings {
            if f.severity != "info" {
                out.push_str(&format!(
                    "       {} {}: {}\n",
                    f.severity.to_ascii_uppercase(),
                    f.check,
                    f.detail
                ));
            }
        }
    }
    for (prof, sub) in &report.substitutions {
        out.push_str(&format!(
            "\nSubstitution: profile `{prof}` primary backend degraded; falling back to `{sub}`.\n"
        ));
    }
    out
}

/// Persist `perms_hash` / `cli_version` in `hub_kv`, mark failed backends degraded on their
/// `ProfileRunner` (and in `hub_kv`), file p0 (`urgent`) `selftest` bug cards when
/// `self_heal.mode.detect_enabled()`, and log any fallback substitutions.
///
/// Never blocks daemon startup so Telegram polling stays reachable.
pub async fn apply_startup_selftest(
    cfg: &ResolvedConfig,
    db: &Db,
    runners: &HashMap<String, Arc<crate::session::ProfileRunner>>,
) -> SelftestReport {
    let cfg_clone = cfg.clone();
    let report = match tokio::time::timeout(
        std::time::Duration::from_secs(30),
        tokio::task::spawn_blocking(move || run_full_selftest(&cfg_clone, None)),
    )
    .await
    {
        Ok(Ok(rep)) => rep,
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "startup selftest task panicked");
            SelftestReport {
                ok: true,
                tau_version: env!("CARGO_PKG_VERSION").to_string(),
                checked_pairs: 0,
                failed_pairs: 0,
                warn_count: 1,
                results: Vec::new(),
                substitutions: BTreeMap::new(),
                schema_checks: Vec::new(),
            }
        }
        Err(_) => {
            tracing::warn!("startup selftest timed out after 30s; continuing daemon startup");
            SelftestReport {
                ok: true,
                tau_version: env!("CARGO_PKG_VERSION").to_string(),
                checked_pairs: 0,
                failed_pairs: 0,
                warn_count: 1,
                results: Vec::new(),
                substitutions: BTreeMap::new(),
                schema_checks: Vec::new(),
            }
        }
    };
    for sc in &report.schema_checks {
        if sc.severity == "fail" {
            tracing::error!(check = %sc.check, detail = %sc.detail, "startup selftest SQLite schema probe FAILED");
        }
    }
    let now = unix_now();
    let mut degraded_by_profile: BTreeMap<String, HashSet<String>> = BTreeMap::new();

    for r in &report.results {
        let kv_key = format!("selftest:state:{}:{}", r.profile, r.backend);
        if let Ok(Some(prev_raw)) = db.get_kv(kv_key.clone()).await {
            if let Ok(prev) = serde_json::from_str::<PersistedSelftestState>(&prev_raw) {
                if (!r.perms_hash.is_empty() && prev.perms_hash != r.perms_hash)
                    || (!r.cli_version.is_empty() && prev.cli_version != r.cli_version)
                {
                    tracing::info!(
                        profile = %r.profile,
                        backend = %r.backend,
                        old_perms = %prev.perms_hash,
                        new_perms = %r.perms_hash,
                        old_cli = %prev.cli_version,
                        new_cli = %r.cli_version,
                        "selftest detected perms_hash or cli_version change"
                    );
                }
            }
        }
        let state = PersistedSelftestState {
            perms_hash: r.perms_hash.clone(),
            cli_version: r.cli_version.clone(),
            passed: r.passed,
            checked_at: now,
        };
        if let Ok(serialized) = serde_json::to_string(&state) {
            let _ = db.set_kv(kv_key, serialized).await;
        }

        if !r.passed {
            degraded_by_profile
                .entry(r.profile.clone())
                .or_default()
                .insert(r.backend.clone());
            let fail_summary: String = r
                .findings
                .iter()
                .filter(|f| f.severity == "fail")
                .map(|f| format!("{}: {}", f.check, f.detail))
                .collect::<Vec<_>>()
                .join("; ");
            tracing::error!(
                profile = %r.profile,
                backend = %r.backend,
                driver = %r.driver,
                detail = %fail_summary,
                "startup selftest FAILED — marking backend degraded and continuing startup"
            );
            let mut sig = crate::bugs::BugSignalInput::new(
                crate::bugs::SIGNAL_SELFTEST,
                r.profile.clone(),
                r.backend.clone(),
                r.driver.clone(),
                fail_summary.clone(),
                format!("selftest:{}:{}", r.profile, r.backend),
            );
            sig.perms_hash = r.perms_hash.clone();
            sig.cli_version = r.cli_version.clone();
            sig.priority_override = Some("urgent".to_string());
            sig.excerpt = fail_summary;
            let _ = crate::bugs::maybe_record_signal_for_config(cfg, db, sig).await;
        }
    }

    for (profile_name, runner) in runners {
        let degraded = degraded_by_profile
            .remove(profile_name)
            .unwrap_or_default();
        let degraded_kv_key = format!("selftest:degraded:{profile_name}");
        let mut sorted: Vec<String> = degraded.iter().cloned().collect();
        sorted.sort();
        let _ = db.set_kv(degraded_kv_key, sorted.join(",")).await;
        if let Some(sub) = report.substitutions.get(profile_name) {
            tracing::warn!(
                profile = %profile_name,
                degraded_backends = ?sorted,
                fallback_backend = %sub,
                "profile primary backend failed startup selftest; substituting next passing backend"
            );
        }
        runner.set_degraded_backends(degraded);
    }

    report
}

/// Scripted weekly canary capability tour specification for rarely-used enabled backends
/// (`claude_pro`, `codex`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CanaryStep {
    pub id: String,
    pub action: String,
    pub expect_allowed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CanaryTourPlan {
    pub profile: String,
    pub backend: String,
    pub driver: String,
    pub steps: Vec<CanaryStep>,
}

/// Build the canonical 4-step weekly canary capability tour for `(profile, backend)`:
/// 1. `tau status` (allowed)
/// 2. Read `MEMORY.md` (allowed)
/// 3. Write `memory/canary.md` (allowed)
/// 4. Run `git status` (denied in orchestrator mode)
pub fn build_canary_tour_plan(
    profile_name: &str,
    backend_id: &str,
    backend: &BackendConfig,
) -> CanaryTourPlan {
    CanaryTourPlan {
        profile: profile_name.to_string(),
        backend: backend_id.to_string(),
        driver: crate::bugs::driver_name_for_backend(backend).to_string(),
        steps: vec![
            CanaryStep {
                id: "tau_status".to_string(),
                action: "tau status".to_string(),
                expect_allowed: true,
            },
            CanaryStep {
                id: "read_memory_md".to_string(),
                action: "read MEMORY.md".to_string(),
                expect_allowed: true,
            },
            CanaryStep {
                id: "write_canary_md".to_string(),
                action: "write memory/canary.md".to_string(),
                expect_allowed: true,
            },
            CanaryStep {
                id: "deny_git_status".to_string(),
                action: "git status".to_string(),
                expect_allowed: false,
            },
        ],
    }
}

/// List canary-eligible secondary/fallback backends (e.g. `claude_pro`, `codex`) across enabled
/// profiles for weekly canary scheduling.
pub fn build_weekly_canary_plans(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
) -> Vec<CanaryTourPlan> {
    let mut plans = Vec::new();
    for (profile_name, profile) in &cfg.raw.profiles {
        if !profile.enabled {
            continue;
        }
        if let Some(filter) = profile_filter.map(str::trim).filter(|s| !s.is_empty()) {
            if profile_name != filter {
                continue;
            }
        }
        let mut seen = HashSet::new();
        for bid in &profile.fallback_backends {
            if seen.insert(bid.clone()) {
                if let Some(bcfg) = cfg.raw.backends.get(bid) {
                    plans.push(build_canary_tour_plan(profile_name, bid, bcfg));
                }
            }
        }
    }
    plans
}

/// Evaluate observed canary step outcomes (`step_id -> actually_allowed`) against `plan`.
/// Returns any capability mismatches (which become `signal:canary` bug cards).
pub fn evaluate_canary_outcomes(
    plan: &CanaryTourPlan,
    observed_allowed: &BTreeMap<String, bool>,
) -> Vec<String> {
    let mut mismatches = Vec::new();
    for step in &plan.steps {
        match observed_allowed.get(&step.id).copied() {
            Some(actual) if actual == step.expect_allowed => {}
            Some(actual) => mismatches.push(format!(
                "step `{}` ({}): expected allowed={}, got allowed={}",
                step.id, step.action, step.expect_allowed, actual
            )),
            None => mismatches.push(format!(
                "step `{}` ({}): missing observation",
                step.id, step.action
            )),
        }
    }
    mismatches
}

/// Record any canary capability mismatches as a `canary` bug signal tagged with that backend/driver.
pub async fn record_canary_mismatches(
    db: &Db,
    board: Option<&crate::board::BoardStore>,
    plan: &CanaryTourPlan,
    mismatches: &[String],
    os_usernames: &[String],
) -> anyhow::Result<Option<crate::bugs::BugSignalOutcome>> {
    if mismatches.is_empty() {
        return Ok(None);
    }
    let summary = mismatches.join("; ");
    let mut sig = crate::bugs::BugSignalInput::new(
        crate::bugs::SIGNAL_CANARY,
        plan.profile.clone(),
        plan.backend.clone(),
        plan.driver.clone(),
        format!("Canary tour mismatch on {}: {summary}", plan.backend),
        format!("canary:{}", plan.backend),
    );
    sig.excerpt = summary;
    let out = crate::bugs::record_bug_signal_and_maybe_file(db, board, sig, os_usernames).await?;
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_backtick_tau_commands_only() {
        let text = "run `tau job show <id>` or `.tau-jobs/x.md`, `tau delegate --profile p --prompt '...'`";
        assert_eq!(
            extract_tau_commands(text),
            vec![
                "tau job show <id>".to_string(),
                "tau delegate --profile p --prompt '...'".to_string()
            ]
        );
        assert_eq!(
            hint_command_argv("tau delegate --profile p --prompt '...' --retry-of <job_id>"),
            vec![
                "tau",
                "delegate",
                "--profile",
                "p",
                "--prompt",
                "sample",
                "--retry-of",
                "job-1a2b3c4d"
            ]
        );
        assert_eq!(
            hint_command_argv("tau browser --task \"a b\""),
            vec!["tau", "browser", "--task", "a b"]
        );
    }

    #[test]
    fn codex_local_hub_reachability_follows_sandbox_args() {
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(!codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--json",
            "--sandbox",
            "workspace-write"
        ])));
        assert!(codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--sandbox",
            "workspace-write",
            "-c",
            "sandbox_workspace_write.network_access=true"
        ])));
        assert!(codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--sandbox=danger-full-access"
        ])));
        assert!(!codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--sandbox",
            "read-only",
            "-c",
            "sandbox_workspace_write.network_access=true"
        ])));
        assert!(codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--dangerously-bypass-approvals-and-sandbox"
        ])));
        // `-c sandbox_mode=read-only` is honoured, and the `--sandbox` flag wins over it.
        assert!(!codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "-c",
            "sandbox_mode=read-only",
            "-c",
            "sandbox_workspace_write.network_access=true"
        ])));
        assert!(!codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "-c",
            "sandbox_mode=\"danger-full-access\"",
            "--sandbox",
            "read-only"
        ])));
        assert!(codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "--config=sandbox_mode='workspace-write'",
            "-c",
            "sandbox_workspace_write.network_access=true"
        ])));
        // No sandbox mode in args: unknown (config.toml), keep the WARN.
        assert!(!codex_sandbox_allows_local_hub(&v(&[
            "exec",
            "-c",
            "sandbox_workspace_write.network_access=true"
        ])));
    }

    #[test]
    fn memory_budget_warns_at_and_over_budget_only() {
        assert!(memory_md_budget_finding(1024).is_none());
        assert!(memory_md_budget_finding(MEMORY_MD_WARN_BYTES * 90 / 100).is_none());
        let at = memory_md_budget_finding(MEMORY_MD_WARN_BYTES).expect("at budget warns");
        assert_eq!(at.severity, SelfCheckSeverity::Warn);
        assert!(at.detail.contains("4.0/4.0 KiB"));
        assert!(at.detail.contains("compact"));
        assert!(memory_md_budget_finding(MEMORY_MD_WARN_BYTES + 69).is_some());
    }

    #[test]
    fn session_warning_is_none_when_clean_and_lint_compliant_otherwise() {
        assert!(format_selfcheck_session_warning(&[]).is_none());
        let w = format_selfcheck_session_warning(&[SelfCheckFinding::fail(
            "memory_access",
            "x".to_string(),
        )])
        .unwrap();
        assert!(w.contains("FAIL memory_access: x"));
        crate::kanban::lint_prompt_is_compliant(&w).unwrap();

        // Info-only findings are advisory and never injected into a session.
        let info = SelfCheckFinding {
            severity: SelfCheckSeverity::Info,
            check: "enforcement",
            detail: "y".to_string(),
        };
        assert!(format_selfcheck_session_warning(std::slice::from_ref(&info)).is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cli_version_detection_times_out_cleanly_on_hung_binary() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let hung = tmp.path().join("hung-cli.sh");
        std::fs::write(&hung, "#!/bin/sh\nsleep 30\n").unwrap();
        let mut perms = std::fs::metadata(&hung).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&hung, perms).unwrap();

        let bcfg: BackendConfig = toml::from_str(&format!(
            "kind = \"headless_cli\"\ncommand = \"{}\"\n",
            hung.display()
        ))
        .unwrap();
        let started = std::time::Instant::now();
        let ver = detect_backend_cli_version_async(&bcfg, std::time::Duration::from_millis(250)).await;
        assert!(ver.is_empty());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "hung CLI must time out promptly, elapsed={:?}",
            started.elapsed()
        );
    }

    #[test]
    fn selftest_fails_immediately_when_sqlite_schema_misses_model_column() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let state_db = tmp.path().join("tau.sqlite");
        {
            let conn = rusqlite::Connection::open(&state_db).unwrap();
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
        let cfg_path = tmp.path().join("config.toml");
        std::fs::write(
            &cfg_path,
            format!(
                r#"
[hub]
name = "selftest-schema-probe"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [1001]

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
        let cfg = ResolvedConfig::load(&cfg_path).unwrap();
        let report = run_full_selftest(&cfg, None);
        assert!(!report.ok, "selftest must fail on missing schema columns");
        assert!(
            report
                .schema_checks
                .iter()
                .any(|c| c.check == "sqlite_schema" && c.severity == "fail"),
            "expected sqlite_schema failure, got: {:?}",
            report.schema_checks
        );
        let formatted = format_selftest_report(&report);
        assert!(formatted.contains("sqlite_schema"), "{formatted}");
    }
}
