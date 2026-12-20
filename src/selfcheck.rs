//! Orchestrator startup self-check shared by `tau doctor` and fresh orchestrator sessions.
//!
//! Verifies, per configured backend, that what the injected orchestrator hints promise is what
//! the generated vendor permission rules actually allow:
//! (a) memory writes (`MEMORY.md`, `STATE.md`, `memory/**`, and the vendor's own built-in
//!     auto-memory directory) are simulated against the generated allow/deny rules,
//! (b) every `tau ...` command referenced in generated hints parses with the real CLI,
//! (c) `MEMORY.md` at/over its byte budget is flagged with a compaction suggestion.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::agy_perms::{
    format_orchestrator_denial_hint, format_orchestrator_session_note_for, resolve_managed_plan,
    ManagedAgyPlan, OrchestratorToolDialect,
};
use crate::claude_perms::{resolve_claude_managed_plan, ClaudeRuleVerdict};
use crate::config::{
    expand_tilde_str, AgyPermissionMode, BackendConfig, BackendKind, ProfileConfig, ResolvedConfig,
};
use crate::db::BackgroundJobRow;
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
}
