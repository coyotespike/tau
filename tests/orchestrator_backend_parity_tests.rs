//! Orchestrator setup parity across backend kinds (agy ACP, Claude `claude_stream_json`, codex
//! `codex_jsonl`). The Claude path historically drifted from the agy default; every check here
//! runs per backend so a Claude-only regression fails CI.

use std::path::Path;

use tau::agy_perms::{
    format_orchestrator_session_note_for, resolve_worker_managed_plan, OrchestratorToolDialect,
};
use tau::claude_perms::{resolve_claude_plan_for_turn, ClaudeRuleVerdict};
use tau::config::{AgyPermissionMode, ResolvedConfig, TauConfig};
use tau::db::BackgroundJobRow;
use tau::jobs::{
    build_worker_prompt_with_browser, check_browser_escalation_guard, WorkerBrowserHint,
    MAX_WORKER_BROWSER_ESCALATIONS,
};
use tau::selfcheck::{
    check_memory_access_for_backend, run_orchestrator_selfcheck, OrchestratorBackendFamily,
    SelfCheckSeverity,
};
use tau::workspace_docs::{render_managed_block_for_doc, DocAudience};
use tempfile::TempDir;

const BACKENDS: [(&str, OrchestratorBackendFamily); 3] = [
    ("agy_neon", OrchestratorBackendFamily::Agy),
    ("claude_pro", OrchestratorBackendFamily::Claude),
    ("codex", OrchestratorBackendFamily::Codex),
];

fn config_for(primary: &str, ws: &Path, state: &Path) -> ResolvedConfig {
    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "parity-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]
[browser]
cdp_url = "http://127.0.0.1:9333"

[backends.agy_neon]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]

[backends.codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json", "--sandbox", "workspace-write"]

[backends.local_qwen_browser]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "{primary}"
browser_backend = "local_qwen_browser"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
        state.display(),
        ws.display()
    ))
    .expect("valid parity toml");
    ResolvedConfig::from_raw(raw).expect("valid parity config")
}

fn setup(primary: &str) -> (TempDir, std::path::PathBuf, ResolvedConfig) {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    std::fs::write(ws.join("AGENTS.md"), "# Parity rules\n").unwrap();
    std::fs::write(ws.join("CLAUDE.md"), "# Claude parity rules\n").unwrap();
    std::fs::write(ws.join("GEMINI.md"), "# Gemini parity rules\n").unwrap();
    let cfg = config_for(primary, &ws, &tmp.path().join("state/tau.sqlite"));
    (tmp, ws, cfg)
}

#[test]
fn orchestrator_memory_writes_promised_by_hints_are_allowed_on_every_backend() {
    for (backend_id, family) in BACKENDS {
        let (_tmp, _ws, cfg) = setup(backend_id);
        let profile = &cfg.raw.profiles["main"];
        let backend = &cfg.raw.backends[backend_id];
        assert_eq!(OrchestratorBackendFamily::of(backend), family);
        let findings = check_memory_access_for_backend(&cfg, "main", profile, backend_id, backend);
        let fails: Vec<_> = findings
            .iter()
            .filter(|f| f.severity == SelfCheckSeverity::Fail)
            .collect();
        assert!(fails.is_empty(), "{backend_id}: {fails:#?}");
        if family == OrchestratorBackendFamily::Codex {
            assert!(
                findings.iter().any(|f| f.detail.contains("not enforced")),
                "codex must surface that orchestrator rules are hint-only"
            );
        }
    }
}

#[test]
fn doctor_selfcheck_skips_browser_only_and_downgrades_unlisted_hint_only_backends() {
    // agy primary: codex is only reachable via `/backend` (advisory INFO, not WARN) and the
    // designated browser backend is a browser-only worker (no orchestrator findings at all).
    let (_tmp, _ws, cfg) = setup("agy_neon");
    let findings = run_orchestrator_selfcheck(&cfg);
    assert!(
        !findings
            .iter()
            .any(|f| f.detail.contains("@local_qwen_browser")),
        "browser-only backend must not be orchestrator-checked: {findings:#?}"
    );
    let codex: Vec<_> = findings
        .iter()
        .filter(|f| f.detail.contains("main@codex"))
        .collect();
    assert!(!codex.is_empty(), "codex advisory still surfaced");
    assert!(
        codex.iter().all(|f| f.severity == SelfCheckSeverity::Info),
        "{codex:#?}"
    );
    assert!(
        !findings.iter().any(|f| f.severity != SelfCheckSeverity::Info),
        "{findings:#?}"
    );

    // codex as the primary chat backend: hint-only enforcement and the sandbox blocking the
    // localhost hub (every `tau` CLI call) are real WARNs.
    let (_tmp, _ws, cfg) = setup("codex");
    let findings = run_orchestrator_selfcheck(&cfg);
    for check in ["enforcement", "hub_reach"] {
        assert!(
            findings.iter().any(|f| f.check == check
                && f.detail.starts_with("main@codex")
                && f.severity == SelfCheckSeverity::Warn),
            "{check}: {findings:#?}"
        );
    }
}

#[test]
fn claude_orchestrator_memory_targets_include_redirected_auto_memory() {
    let (_tmp, ws, cfg) = setup("claude_pro");
    let profile = &cfg.raw.profiles["main"];
    let backend = &cfg.raw.backends["claude_pro"];
    let plan = resolve_claude_plan_for_turn(
        &cfg,
        "main",
        profile,
        "claude_pro",
        backend,
        false,
        None,
        None,
    )
    .unwrap()
    .unwrap();
    let auto = plan
        .effective_auto_memory_dir()
        .expect("auto-memory redirected");
    assert!(
        auto.starts_with(&ws),
        "auto-memory must live in the workspace"
    );
    for target in plan.memory_write_targets() {
        assert_eq!(
            plan.simulate_file_tool("Write", &target),
            ClaudeRuleVerdict::Allowed,
            "{}",
            target.display()
        );
    }
}

#[test]
fn orchestrator_note_names_only_tools_the_backend_has() {
    for (backend_id, _) in BACKENDS {
        let (_tmp, _ws, cfg) = setup(backend_id);
        let dialect = OrchestratorToolDialect::for_backend(&cfg.raw.backends[backend_id]);
        let note =
            format_orchestrator_session_note_for("main", Some(AgyPermissionMode::Trusted), dialect);
        tau::kanban::lint_prompt_is_compliant(&note).unwrap();
        assert!(note.contains("tau job show <id>"), "{backend_id}");
        assert!(!note.contains("tau job status"), "{backend_id}");
        match dialect {
            OrchestratorToolDialect::Claude => {
                for agy_only in ["run_command", "read_file", "BypassSandbox"] {
                    assert!(
                        !note.contains(agy_only),
                        "Claude note mentions agy-only `{agy_only}`"
                    );
                }
                assert!(note.contains("`Bash`"));
                assert!(note.contains("memory/claude-auto/"));
            }
            OrchestratorToolDialect::Agy | OrchestratorToolDialect::Codex => {
                assert!(note.contains("run_command"));
            }
        }
    }
}

#[test]
fn claude_orchestrator_and_workers_receive_workspace_instruction_doc() {
    let (_tmp, ws, cfg) = setup("claude_pro");
    let profile = &cfg.raw.profiles["main"];
    let backend = &cfg.raw.backends["claude_pro"];
    let canon_claude_md = std::fs::canonicalize(ws.join("CLAUDE.md")).unwrap();
    for is_worker in [false, true] {
        let plan = resolve_claude_plan_for_turn(
            &cfg,
            "main",
            profile,
            "claude_pro",
            backend,
            is_worker,
            None,
            None,
        )
        .unwrap()
        .expect("claude plan");
        assert_eq!(
            plan.instruction_doc_path.as_deref(),
            Some(canon_claude_md.as_path()),
            "is_worker={is_worker}"
        );
        let flags = plan.build_cli_flags("settings.json");
        assert!(
            flags
                .windows(2)
                .any(|w| w[0] == "--append-system-prompt-file"
                    && Path::new(&w[1]) == canon_claude_md),
            "is_worker={is_worker}: {flags:?}"
        );
        assert!(flags.windows(2).any(|w| w == ["--setting-sources", ""]));
    }

    // Without CLAUDE.md the AGENTS.md fallback is delivered.
    std::fs::remove_file(ws.join("CLAUDE.md")).unwrap();
    let plan = resolve_claude_plan_for_turn(
        &cfg,
        "main",
        profile,
        "claude_pro",
        backend,
        true,
        None,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        plan.instruction_doc_path,
        Some(std::fs::canonicalize(ws.join("AGENTS.md")).unwrap())
    );
}

#[test]
fn trusted_workers_can_run_tau_browser_on_every_managed_backend() {
    // Claude trusted worker: bypassPermissions, so only denies matter.
    let (_tmp, _ws, cfg) = setup("claude_pro");
    let profile = &cfg.raw.profiles["main"];
    let plan = resolve_claude_plan_for_turn(
        &cfg,
        "main",
        profile,
        "claude_pro",
        &cfg.raw.backends["claude_pro"],
        true,
        None,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(plan.mode, AgyPermissionMode::Trusted);
    let blocked: Vec<_> = plan
        .deny_rules
        .iter()
        .filter(|r| r.contains(" browser") && !r.contains("browser setup"))
        .collect();
    assert!(
        blocked.is_empty(),
        "claude worker denies tau browser: {blocked:?}"
    );

    // agy trusted worker: `tau browser*` is seeded.
    let (_tmp, _ws, cfg) = setup("agy_neon");
    let profile = &cfg.raw.profiles["main"];
    let plan = resolve_worker_managed_plan(
        &cfg,
        "main",
        profile,
        "agy_neon",
        &cfg.raw.backends["agy_neon"],
        None,
        None,
    )
    .unwrap()
    .expect("agy worker plan");
    assert_eq!(plan.mode, AgyPermissionMode::Trusted);
    assert!(
        plan.allow_rules
            .iter()
            .any(|r| r == "command(tau browser*)"),
        "agy worker must allow tau browser: {:?}",
        plan.allow_rules
    );
    assert!(!plan.deny_rules.iter().any(|r| r == "command(tau browser*)"));
}

#[test]
fn generated_docs_name_the_configured_browser_backend_for_every_audience() {
    for (backend_id, _) in BACKENDS {
        let (_tmp, _ws, cfg) = setup(backend_id);
        let profile = &cfg.raw.profiles["main"];
        let configured = profile.browser_backend.clone().unwrap();
        for audience in [
            DocAudience::Gemini,
            DocAudience::Claude,
            DocAudience::Shared,
        ] {
            let block = render_managed_block_for_doc(&cfg, "main", profile, "9.9.9", audience);
            assert!(
                block.contains(&format!("browser backend `{configured}`")),
                "{backend_id}/{audience:?} must name `{configured}`:\n{block}"
            );
            assert!(
                !block.contains("Sonnet"),
                "{backend_id}/{audience:?} hardcodes a model"
            );
            if audience == DocAudience::Claude {
                assert!(
                    !block.contains("BypassSandbox"),
                    "CLAUDE.md must not mention agy-only BypassSandbox"
                );
            }
        }
        let gemini =
            render_managed_block_for_doc(&cfg, "main", profile, "9.9.9", DocAudience::Gemini);
        assert_eq!(
            gemini.contains("BypassSandbox"),
            backend_id == "agy_neon",
            "{backend_id}: GEMINI.md sandbox hint must follow the agy backend set"
        );
    }
}

#[test]
fn worker_preamble_self_escalates_browser_gates_on_all_backends() {
    let (_tmp, _ws, cfg) = setup("agy_neon");
    let profile = &cfg.raw.profiles["main"];
    let prompt = build_worker_prompt_with_browser(
        "do the thing",
        &profile.persistence,
        None,
        None,
        Some(WorkerBrowserHint {
            profile_name: "main",
            browser_backend: Some("local_qwen_browser"),
        }),
    );
    assert!(
        prompt.contains("tau browser --profile main --task '...' --retry-of $TAU_JOB_ID --wait")
    );
    assert!(prompt.contains("browser backend `local_qwen_browser`"));
    assert!(prompt.contains("only if that command is unavailable"));
    // An echoed preamble must never parse as a worker stop tag (mock agents echo prompts).
    assert_eq!(tau::jobs::parse_worker_stop_tag(&prompt), None);
    tau::kanban::lint_prompt_is_compliant(&prompt).unwrap();
}

fn job_row(job_id: &str, prompt_full: &str) -> BackgroundJobRow {
    BackgroundJobRow {
        job_id: job_id.to_string(),
        profile_name: "main".to_string(),
        chat_id: 1,
        thread_id: None,
        backend_id: "agy_neon".to_string(),
        workspace: "/tmp/ws".to_string(),
        prompt_preview: String::new(),
        status: "running".to_string(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: 0,
        started_at: None,
        finished_at: None,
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
        prompt_full: Some(prompt_full.to_string()),
        model: None,
    }
}

#[test]
fn browser_escalation_is_depth_one_and_capped_per_job() {
    let worker = job_row("job-worker01", "normal task");
    let browser_prompt = tau::browser::build_browser_prompt("log in", None, None, &[]);
    let browser_job = job_row("job-browser1", &browser_prompt);

    // Orchestrator/human submissions (no caller) are never limited.
    assert!(check_browser_escalation_guard(true, None, 99).is_ok());
    // Non-browser sub-jobs are not limited by this guard.
    assert!(check_browser_escalation_guard(false, Some(&browser_job), 0).is_ok());
    // A worker may self-escalate up to the cap.
    for n in 0..MAX_WORKER_BROWSER_ESCALATIONS {
        assert!(check_browser_escalation_guard(true, Some(&worker), n).is_ok());
    }
    let capped =
        check_browser_escalation_guard(true, Some(&worker), MAX_WORKER_BROWSER_ESCALATIONS)
            .unwrap_err();
    assert!(capped.contains("cap"));
    // A `tau browser` job can never spawn another `tau browser` job.
    let recursive = check_browser_escalation_guard(true, Some(&browser_job), 0).unwrap_err();
    assert!(recursive.contains("depth 1"));
}

/// Vendor built-in memory parity (Bug 1 class): Claude auto-memory is redirected into the
/// workspace, and agy is steered off its native `memory_write` store under the denied `~/.gemini`
/// toward the workspace memory files. Every backend's note frames denials as "delegate", never
/// "impossible" (card-bb69af0d), and tells the orchestrator to file cards directly
/// (card-0bb634ac).
#[test]
fn orchestrator_note_steers_vendor_memory_and_delegation_on_every_backend() {
    for (backend_id, _) in BACKENDS {
        let (_tmp, _ws, cfg) = setup(backend_id);
        let dialect = OrchestratorToolDialect::for_backend(&cfg.raw.backends[backend_id]);
        let note =
            format_orchestrator_session_note_for("main", Some(AgyPermissionMode::Trusted), dialect);
        assert!(note.contains("`MEMORY.md`, `STATE.md`, and `memory/**`"), "{backend_id}");
        match dialect {
            OrchestratorToolDialect::Claude => assert!(note.contains("memory/claude-auto/")),
            _ => assert!(note.contains("not agy's built-in `memory_write` store under `~/.gemini`")),
        }
        assert!(note.contains("does NOT make them impossible"), "{backend_id}");
        assert!(!note.contains("are auto-denied here"), "{backend_id}");
        assert!(note.contains("tau delegate --profile main"), "{backend_id}");
        assert!(note.contains("before concluding anything is unreachable"), "{backend_id}");
        assert!(note.contains("tau board create --title"), "{backend_id}");
        assert!(note.contains("`tau board approve` stays owner-only"), "{backend_id}");
    }
}

/// card-83a8f659: CLAUDE.md (and GEMINI.md) as symlinks to the tau-managed AGENTS.md, as on the
/// reporting hub. The Claude main chat (orchestrator) and workers must get the canonical
/// AGENTS.md via `--append-system-prompt-file`, including its tau-managed block.
#[cfg(unix)]
#[test]
fn claude_main_chat_resolves_claude_md_symlinked_to_agents_md() {
    let (_tmp, ws, cfg) = setup("claude_pro");
    std::fs::write(
        ws.join("AGENTS.md"),
        "# Rules\n<!-- tau:managed:start -->\n- use `tau job show <id>`\n<!-- tau:managed:end -->\n",
    )
    .unwrap();
    for link in ["CLAUDE.md", "GEMINI.md"] {
        std::fs::remove_file(ws.join(link)).unwrap();
        std::os::unix::fs::symlink("AGENTS.md", ws.join(link)).unwrap();
    }
    let canon_agents = std::fs::canonicalize(ws.join("AGENTS.md")).unwrap();
    let profile = &cfg.raw.profiles["main"];
    let backend = &cfg.raw.backends["claude_pro"];
    for is_worker in [false, true] {
        let plan = resolve_claude_plan_for_turn(
            &cfg,
            "main",
            profile,
            "claude_pro",
            backend,
            is_worker,
            None,
            None,
        )
        .unwrap()
        .expect("claude plan");
        let doc = plan.instruction_doc_path.clone().expect("instruction doc");
        assert_eq!(doc, canon_agents, "is_worker={is_worker}");
        assert!(std::fs::read_to_string(&doc)
            .unwrap()
            .contains("tau job show <id>"));
        let flags = plan.build_cli_flags("settings.json");
        assert!(
            flags
                .windows(2)
                .any(|w| w[0] == "--append-system-prompt-file" && Path::new(&w[1]) == canon_agents),
            "is_worker={is_worker}: {flags:?}"
        );
    }
}
