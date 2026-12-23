//! Self-Healing Phase 1: Backend Parity Matrix, Mock Claude Stream-JSON Full Turn Tests,
//! Phase-1 Historical Bug Replay Test, Startup Selftest & Degraded Fallback, Quota Fallback,
//! and Weekly Canary Tour Tests.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use tau::agy_perms::{
    merge_settings_json_with_options, resolve_managed_plan, ORCHESTRATOR_TAU_SUBCOMMANDS,
};
use tau::backend::headless::HeadlessCliBackend;
use tau::backend::{
    AgentBackend, ControlEvent, PromptInput, SessionOverrides, TurnSink, TurnView,
};
use tau::board::BoardStore;
use tau::bugs::{
    classify_worker_failure_hint, driver_name_for_backend, is_claimed_allowed_denial,
    record_bug_signal_and_maybe_file, BugSignalInput, SIGNAL_PERMISSION_DENIAL,
    SIGNAL_SELFTEST, SIGNAL_WORKER_FAILURE,
};
use tau::claude_perms::{resolve_claude_managed_plan, ClaudeRuleVerdict};
use tau::config::{AgyPermissionMode, BackendConfig, BackendKind, ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::jobs::{DelegateRequest, JobManager};
use tau::report::scan_text_for_pii;
use tau::selfcheck::{
    apply_startup_selftest, build_weekly_canary_plans, check_instruction_delivery_for_backend,
    evaluate_canary_outcomes, record_canary_mismatches, run_full_selftest,
    PersistedSelftestState,
};
use tau::session::{candidate_backend_order, ProfileRunner};
use tau::workspace_docs::{render_managed_block_for_doc, DocAudience};
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

const MODES: [AgyPermissionMode; 4] = [
    AgyPermissionMode::Orchestrator,
    AgyPermissionMode::Trusted,
    AgyPermissionMode::Managed,
    AgyPermissionMode::Locked,
];

fn parity_config_for_mode(
    mode: AgyPermissionMode,
    primary: &str,
    ws: &Path,
    state: &Path,
    self_heal_mode: &str,
) -> ResolvedConfig {
    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "parity-matrix-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]
forbidden_workspace_prefixes = []
[self_heal]
mode = "{self_heal_mode}"
canary_enabled = true

[backends.agy_neon_high]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]

[backends.codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json", "--sandbox", "workspace-write"]
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "{primary}"
worker_backend = "{primary}"
fallback_backends = ["claude_pro", "codex"]
[profiles.main.permissions]
mode = "{}"
worker_mode = "trusted"
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
        state.display(),
        ws.display(),
        mode.as_str()
    ))
    .expect("valid parity matrix toml");
    ResolvedConfig::from_raw(raw).expect("valid parity matrix config")
}

fn setup_workspace(create_docs: bool) -> (TempDir, PathBuf, PathBuf) {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    let state = tmp.path().join("state").join("tau.sqlite");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    if create_docs {
        std::fs::write(ws.join("AGENTS.md"), "# Parity AGENTS\n").unwrap();
        std::fs::write(ws.join("CLAUDE.md"), "# Parity CLAUDE\n").unwrap();
        std::fs::write(ws.join("GEMINI.md"), "# Parity GEMINI\n").unwrap();
    }
    (tmp, ws, state)
}

fn normalize_fixture_json(raw: &str, ws: &Path, state_dir: &Path) -> Value {
    let mut s = raw.to_string();
    let ws_canon = std::fs::canonicalize(ws).unwrap_or_else(|_| ws.to_path_buf());
    let state_canon = std::fs::canonicalize(state_dir).unwrap_or_else(|_| state_dir.to_path_buf());
    for (needle, repl) in [
        (ws_canon.display().to_string(), "<WORKSPACE>".to_string()),
        (ws.display().to_string(), "<WORKSPACE>".to_string()),
        (state_canon.display().to_string(), "<STATE>".to_string()),
        (state_dir.display().to_string(), "<STATE>".to_string()),
    ] {
        if !needle.is_empty() {
            s = s.replace(&needle, &repl);
        }
    }
    // Strip macOS `/private` prefix around normalized placeholders so fixtures match macOS & Linux.
    s = s.replace("/private<WORKSPACE>", "<WORKSPACE>");
    s = s.replace("/private<STATE>", "<STATE>");
    // Replace `current_exe` BEFORE `$HOME` so absolute test-binary paths under `$HOME`
    // normalize cleanly to `<TAU_BIN>` and get stripped identically across worktrees & CI.
    if let Ok(exe) = std::env::current_exe() {
        let exe_s = exe.display().to_string();
        if !exe_s.is_empty() {
            s = s.replace(&exe_s, "<TAU_BIN>");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            s = s.replace(&home, "<HOME>");
        }
    }
    let mut val: Value = serde_json::from_str(&s).expect("valid rendered settings json");
    // Strip machine-specific absolute tau binary rules and macOS-only `/private/etc` mirrors
    // so golden snapshots stay identical across macOS and Linux CI.
    if let Some(perms) = val.get_mut("permissions").and_then(|p| p.as_object_mut()) {
        for key in ["allow", "deny", "ask"] {
            if let Some(arr) = perms.get_mut(key).and_then(|a| a.as_array_mut()) {
                arr.retain(|v| {
                    !v.as_str().is_some_and(|r| {
                        r.contains("<TAU_BIN>")
                            || r.contains("/private/etc")
                            || r.contains("<HOME>/.local/bin/tau")
                    })
                });
                // Deduplicate identical normalized rules (e.g. symlinked `/var` vs `/private/var`)
                let mut seen = std::collections::HashSet::new();
                arr.retain(|v| seen.insert(v.to_string()));
            }
        }
    }
    val
}

fn fixture_path(driver: &str, mode: AgyPermissionMode) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("perms")
        .join(format!("{driver}-{}.json", mode.as_str()))
}

#[test]
fn shared_capability_matrix_across_drivers_and_modes() {
    let (_tmp, ws, state) = setup_workspace(true);
    let mem_target = ws.join("memory").join("2026-12-20.md");
    let state_target = ws.join("STATE.md");
    let mem_md = ws.join("MEMORY.md");

    for mode in MODES {
        let cfg = parity_config_for_mode(mode, "agy_neon_high", &ws, &state, "detect");
        let profile = &cfg.raw.profiles["main"];

        // 1. agy ACP driver
        let agy_cfg = &cfg.raw.backends["agy_neon_high"];
        assert_eq!(driver_name_for_backend(agy_cfg), "acp");
        let agy_plan = resolve_managed_plan(
            &cfg,
            "main",
            profile,
            "agy_neon_high",
            agy_cfg,
            None,
            None,
        )
        .unwrap()
        .expect("agy plan");
        assert_eq!(agy_plan.mode, mode);
        let (agy_inst_ok, agy_inst_findings) = check_instruction_delivery_for_backend(
            &cfg,
            "main",
            profile,
            "agy_neon_high",
            agy_cfg,
            &ws,
        );
        assert!(agy_inst_ok, "agy {mode:?}: {agy_inst_findings:?}");

        // 2. claude_stream_json driver
        let claude_cfg = &cfg.raw.backends["claude_pro"];
        assert_eq!(driver_name_for_backend(claude_cfg), "claude_stream_json");
        let claude_plan = resolve_claude_managed_plan(
            &cfg,
            "main",
            profile,
            "claude_pro",
            claude_cfg,
            Some(&ws),
            None,
        )
        .unwrap()
        .expect("claude plan");
        assert_eq!(claude_plan.mode, mode);
        let (claude_inst_ok, claude_inst_findings) = check_instruction_delivery_for_backend(
            &cfg,
            "main",
            profile,
            "claude_pro",
            claude_cfg,
            &ws,
        );
        assert!(claude_inst_ok, "claude {mode:?}: {claude_inst_findings:?}");

        // 3. codex_jsonl driver
        let codex_cfg = &cfg.raw.backends["codex"];
        assert_eq!(driver_name_for_backend(codex_cfg), "codex_jsonl");
        let (codex_inst_ok, codex_inst_findings) = check_instruction_delivery_for_backend(
            &cfg,
            "main",
            profile,
            "codex",
            codex_cfg,
            &ws,
        );
        assert!(codex_inst_ok, "codex {mode:?}: {codex_inst_findings:?}");

        // Mode-specific capability matrix assertions shared across managed drivers
        match mode {
            AgyPermissionMode::Orchestrator => {
                // `tau delegate` allowed on both agy & claude
                assert!(
                    agy_plan
                        .allow_rules
                        .iter()
                        .any(|r| r == "command(tau delegate)" || r == "command(tau delegate*)"),
                    "agy orchestrator must allow tau delegate"
                );
                assert!(
                    claude_plan
                        .allow_rules
                        .iter()
                        .any(|r| r == "Bash(tau delegate *)" || r == "Bash(tau delegate)"),
                    "claude orchestrator must allow tau delegate"
                );
                // `git` denied on both agy & claude
                assert!(agy_plan.deny_rules.iter().any(|r| r.contains("git")));
                assert!(claude_plan.deny_rules.iter().any(|r| r.contains("git")));
                // Memory targets writable on both agy & claude
                for target in [&mem_md, &state_target, &mem_target] {
                    assert_eq!(
                        claude_plan.simulate_file_tool("Write", target),
                        ClaudeRuleVerdict::Allowed,
                        "claude orchestrator must allow Write({})",
                        target.display()
                    );
                }
                assert!(
                    agy_plan
                        .allow_rules
                        .iter()
                        .any(|r| r.starts_with("write_file(") && r.contains("memory")),
                    "agy orchestrator must allow memory writes"
                );
                // Managed doc claims match ORCHESTRATOR_TAU_SUBCOMMANDS with zero drift
                for audience in [DocAudience::Gemini, DocAudience::Claude] {
                    let block =
                        render_managed_block_for_doc(&cfg, "main", profile, "0.6.8", audience);
                    for sub in ORCHESTRATOR_TAU_SUBCOMMANDS {
                        assert!(
                            block.contains(&format!("`{sub}`")),
                            "managed block ({audience:?}) missing allowlisted subcommand `{sub}`"
                        );
                    }
                }
            }
            AgyPermissionMode::Locked => {
                assert_eq!(
                    claude_plan.simulate_file_tool("Write", &mem_md),
                    ClaudeRuleVerdict::Denied,
                    "claude locked must deny memory writes"
                );
                assert!(
                    !agy_plan
                        .allow_rules
                        .iter()
                        .any(|r| r.starts_with("write_file(")),
                    "agy locked must not allow write_file"
                );
            }
            AgyPermissionMode::Managed => {
                assert!(
                    agy_plan
                        .allow_rules
                        .iter()
                        .any(|r| r == "command(tau selftest*)"),
                    "agy managed must seed unified subcommands including selftest"
                );
                assert!(
                    claude_plan
                        .allow_rules
                        .iter()
                        .any(|r| r == "Bash(tau selftest *)" || r == "Bash(tau selftest)"),
                    "claude managed must seed selftest"
                );
            }
            AgyPermissionMode::Trusted => {
                assert!(
                    agy_plan
                        .allow_rules
                        .iter()
                        .any(|r| r == "command(tau browser*)"),
                    "agy trusted must allow tau browser"
                );
                assert!(
                    claude_plan
                        .build_cli_flags("settings.json")
                        .iter()
                        .any(|f| f == "bypassPermissions"),
                    "claude trusted must use bypassPermissions"
                );
            }
        }
    }
}

#[test]
fn golden_permission_snapshots_match_or_verify_zero_pii() {
    let (_tmp, ws, state) = setup_workspace(true);
    let state_dir = state.parent().unwrap();
    let update_goldens = std::env::var("TAU_UPDATE_GOLDENS").as_deref() == Ok("1");

    for mode in MODES {
        let cfg = parity_config_for_mode(mode, "agy_neon_high", &ws, &state, "detect");
        let profile = &cfg.raw.profiles["main"];

        // agy snapshot
        let agy_plan = resolve_managed_plan(
            &cfg,
            "main",
            profile,
            "agy_neon_high",
            &cfg.raw.backends["agy_neon_high"],
            None,
            None,
        )
        .unwrap()
        .unwrap();
        let agy_raw = merge_settings_json_with_options(
            None,
            &agy_plan.allow_rules,
            &agy_plan.ask_rules,
            &agy_plan.deny_rules,
            agy_plan.strict_orchestrator_settings,
            agy_plan.enable_terminal_sandbox,
        )
        .unwrap();
        let agy_norm = normalize_fixture_json(&agy_raw, &ws, state_dir);

        // claude snapshot
        let claude_plan = resolve_claude_managed_plan(
            &cfg,
            "main",
            profile,
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            Some(&ws),
            None,
        )
        .unwrap()
        .unwrap();
        let claude_norm = normalize_fixture_json(&claude_plan.settings_json, &ws, state_dir);

        for (driver, norm_val) in [("acp", agy_norm), ("claude_stream_json", claude_norm)] {
            let pretty = serde_json::to_string_pretty(&norm_val).unwrap() + "\n";
            // Every golden snapshot must be 100% zero-PII
            let pii = scan_text_for_pii(&pretty, "golden_fixture", &[]);
            assert!(pii.is_empty(), "{driver}-{mode:?} leaked PII: {pii:?}");

            let path = fixture_path(driver, mode);
            if update_goldens || !path.exists() {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, &pretty).unwrap();
            } else {
                let expected: Value =
                    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                assert_eq!(
                    norm_val, expected,
                    "golden snapshot drift in {} (run TAU_UPDATE_GOLDENS=1 cargo test --test backend_parity if intentional)",
                    path.display()
                );
            }
        }
    }
}

fn mock_claude_backend(scenario: &str) -> HeadlessCliBackend {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mock_claude_stream.py");
    let mut env = BTreeMap::new();
    env.insert("MOCK_CLAUDE_SCENARIO".to_string(), scenario.to_string());
    let cfg = BackendConfig {
        kind: BackendKind::HeadlessCli,
        command: script.display().to_string(),
        args: vec![
            "-p".to_string(),
            "--output-format".to_string(),
            "stream-json".to_string(),
            "--verbose".to_string(),
        ],
        protocol: Some("claude_stream_json".to_string()),
        acp_mode: None,
        acp_model: None,
        acp_thought_level: None,
        cooldown_secs_on_rate_limit: 60,
        daily_turn_budget: None,
        allowed_origins: vec!["telegram".to_string(), "delegate".to_string()],
        env,
        permissions: None,
        openrouter: None,
        models: Vec::new(),
    };
    HeadlessCliBackend::new("claude_pro".to_string(), cfg)
}

async fn run_mock_claude_turn(
    backend: &HeadlessCliBackend,
    cfg: &ResolvedConfig,
    ws: &Path,
    resume_id: Option<&str>,
    scenario: &str,
) -> (anyhow::Result<()>, Vec<ControlEvent>, String) {
    let mut env = BTreeMap::new();
    env.insert("MOCK_CLAUDE_SCENARIO".to_string(), scenario.to_string());
    let claude_plan = resolve_claude_managed_plan(
        cfg,
        "main",
        &cfg.raw.profiles["main"],
        "claude_pro",
        &cfg.raw.backends["claude_pro"],
        Some(ws),
        None,
    )
    .unwrap()
    .expect("resolved claude plan");
    let overrides = SessionOverrides {
        claude_plan: Some(claude_plan),
        ..Default::default()
    };
    let handle = backend
        .open_session("main", ws, resume_id, &overrides, &env)
        .await
        .expect("open_session");
    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (control_tx, mut control_rx) = mpsc::unbounded_channel();
    let sink = TurnSink {
        view_tx,
        control_tx,
    };
    let res = backend
        .prompt(
            &handle,
            PromptInput {
                text: "hello".to_string(),
                attachments: Vec::new(),
            },
            sink,
        )
        .await;
    let mut events = Vec::new();
    while let Ok(ev) = control_rx.try_recv() {
        events.push(ev);
    }
    (res, events, handle.vendor_session_id)
}

#[tokio::test]
async fn mock_claude_stream_json_drives_resume_exit_143_denials_and_hint_drift() {
    let (_tmp, ws, state) = setup_workspace(true);
    let cfg = parity_config_for_mode(
        AgyPermissionMode::Orchestrator,
        "claude_pro",
        &ws,
        &state,
        "detect",
    );

    // 1. Normal turn + resume continuity
    let normal = mock_claude_backend("normal");
    let (r1, ev1, _) = run_mock_claude_turn(&normal, &cfg, &ws, None, "normal").await;
    assert!(r1.is_ok(), "turn 1 failed: {r1:?}");
    let observed_sid = ev1
        .iter()
        .find_map(|e| match e {
            ControlEvent::SessionIdObserved { session_id } => Some(session_id.clone()),
            _ => None,
        })
        .expect("observed session id");
    assert_eq!(observed_sid, "mock-claude-sess-001");
    let (r2, ev2, _) =
        run_mock_claude_turn(&normal, &cfg, &ws, Some(&observed_sid), "normal").await;
    assert!(r2.is_ok(), "turn 2 failed: {r2:?}");
    let reply2 = ev2
        .iter()
        .find_map(|e| match e {
            ControlEvent::TurnComplete { final_text, .. } => Some(final_text.clone()),
            _ => None,
        })
        .expect("turn 2 complete");
    assert!(
        reply2.contains("resumed=mock-claude-sess-001"),
        "expected --resume to propagate: {reply2}"
    );

    // 2. Exit 143 (job-447e7796 class)
    let exit143 = mock_claude_backend("exit_143");
    let (r3, ev3, _) = run_mock_claude_turn(&exit143, &cfg, &ws, None, "exit_143").await;
    assert!(r3.is_err(), "exit 143 must return error");
    let fatal = ev3
        .iter()
        .find_map(|e| match e {
            ControlEvent::FatalError { message } => Some(message.clone()),
            _ => None,
        })
        .expect("FatalError emitted on exit 143");
    assert!(fatal.contains("143"), "expected exit 143 in fatal: {fatal}");
    let (hint, non_retryable) = classify_worker_failure_hint("failed", &fatal, 0, 1);
    assert_eq!(hint, "exit_143");
    assert!(non_retryable);

    // 3. permission_denials result event (job-f7e9ef58 class)
    let denials = mock_claude_backend("permission_denials");
    let (r4, ev4, _) =
        run_mock_claude_turn(&denials, &cfg, &ws, None, "permission_denials").await;
    assert!(r4.is_ok(), "permission_denials turn failed: {r4:?}");
    let denied = ev4
        .iter()
        .find_map(|e| match e {
            ControlEvent::ToolDenied {
                tool_name,
                raw_input,
            } => Some((tool_name.clone(), raw_input.clone())),
            _ => None,
        })
        .expect("ToolDenied emitted from result.permission_denials");
    assert_eq!(denied.0, "Write");
    assert!(
        is_claimed_allowed_denial(&denied.0, &denied.1, &ws, None),
        "auto-memory Write denial must be classified as claimed-allowed"
    );

    // 4. hint_drift (unknown tau subcommand clap exit-2 in user tool_result)
    let drift = mock_claude_backend("hint_drift");
    let (r5, ev5, _) = run_mock_claude_turn(&drift, &cfg, &ws, None, "hint_drift").await;
    assert!(r5.is_ok(), "hint_drift turn failed: {r5:?}");
    let drift_detail = ev5
        .iter()
        .find_map(|e| match e {
            ControlEvent::HintDriftObserved { detail } => Some(detail.clone()),
            _ => None,
        })
        .expect("HintDriftObserved emitted on clap exit-2 tool_result");
    assert!(drift_detail.contains("unrecognized subcommand"));
}

/// Phase-1 exit gate replay test: replaying the three known historical `claude_pro` bugs
/// (`job-f7e9ef58` auto-memory deny, `job-447e7796` exit 143, and `--setting-sources ""`
/// dropping `CLAUDE.md`) — including duplicate repeat hits with different timestamps/paths/IDs —
/// must produce EXACTLY 3 deduplicated bug cards with zero PII.
#[tokio::test]
async fn phase1_replay_produces_exactly_three_deduplicated_bug_cards() {
    let dir = TempDir::new().unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();
    let fake_users = vec!["alice".to_string()];

    // Bug 1 (f7e9ef58): blanket ~/.claude/** deny blocking Claude auto-memory (replayed twice!)
    for (jid, ts, path) in [
        ("job-f7e9ef58", 1_760_000_100, "/Users/alice/.claude/projects/-ws/memory/MEMORY.md"),
        ("job-f7e99999", 1_760_000_900, "/Users/alice/.claude/projects/-ws2/memory/MEMORY.md"),
    ] {
        let mut s = BugSignalInput::new(
            SIGNAL_PERMISSION_DENIAL,
            "main",
            "claude_pro",
            "claude_stream_json",
            format!("Write denied on auto-memory path {path} during {jid}"),
            "auto_memory_deny",
        );
        s.claimed_allowed = true;
        s.ts_override = Some(ts);
        s.evidence_ref = format!("/Users/alice/ws/.tau-jobs/{jid}.md");
        s.excerpt = format!("2026-12-20T10:00:00Z Write denied on {path}");
        let out = record_bug_signal_and_maybe_file(&db, Some(&board), s, &fake_users)
            .await
            .unwrap();
        assert!(out.threshold_met);
        assert!(out.card_id.is_some());
    }

    // Bug 2 (447e7796): headless Claude exit 143 (replayed twice!)
    for (jid, ts) in [("job-447e7796", 1_760_001_100), ("job-447e8888", 1_760_002_200)] {
        let mut s = BugSignalInput::new(
            SIGNAL_WORKER_FAILURE,
            "main",
            "claude_pro",
            "claude_stream_json",
            format!("headless CLI exited Some(143) on {jid}"),
            "exit_143",
        );
        s.non_retryable = true;
        s.ts_override = Some(ts);
        s.evidence_ref = format!("/Users/alice/ws/.tau-jobs/{jid}.md");
        s.excerpt = format!("headless CLI exited Some(143) on {jid}: SIGTERM");
        let out = record_bug_signal_and_maybe_file(&db, Some(&board), s, &fake_users)
            .await
            .unwrap();
        assert!(out.threshold_met);
        assert!(out.card_id.is_some());
    }

    // Bug 3 (--setting-sources "" dropping CLAUDE.md instruction delivery; replayed twice!)
    for ts in [1_760_003_100, 1_760_004_100] {
        let mut s = BugSignalInput::new(
            SIGNAL_SELFTEST,
            "main",
            "claude_pro",
            "claude_stream_json",
            "Claude CLI flags omit --append-system-prompt-file despite --setting-sources \"\"",
            "setting_sources",
        );
        s.priority_override = Some("urgent".to_string());
        s.ts_override = Some(ts);
        s.excerpt = "CLAUDE.md dropped when --setting-sources \"\" passed without --append-system-prompt-file".to_string();
        let out = record_bug_signal_and_maybe_file(&db, Some(&board), s, &fake_users)
            .await
            .unwrap();
        assert!(out.threshold_met);
        assert!(out.card_id.is_some());
    }

    let cards = board.list(None, None, Some("bug")).unwrap();
    assert_eq!(
        cards.len(),
        3,
        "replaying f7e9ef58, 447e7796, and --setting-sources (2x each) must yield exactly 3 deduplicated cards: {cards:#?}"
    );
    for card in &cards {
        assert_eq!(card.comments.len(), 1, "each replayed bug should have 1 repeat comment");
        assert!(card.labels.contains(&"driver:claude_stream_json".to_string()));
        assert!(card.labels.contains(&"backend:claude_pro".to_string()));
        assert!(!card.title.contains("alice"), "title leaked PII: {}", card.title);
        assert!(!card.notes.contains("alice"), "notes leaked PII: {}", card.notes);
    }
}

#[tokio::test]
async fn startup_selftest_tracks_kv_marks_degraded_files_p0_and_substitutes_fallback() {
    // Workspace WITHOUT CLAUDE.md/AGENTS.md so claude_pro primary fails instruction_delivery
    let (_tmp, ws, state) = setup_workspace(false);
    // Provide GEMINI.md so agy_neon_high passes while claude_pro (which requires CLAUDE.md or AGENTS.md) fails
    std::fs::write(ws.join("GEMINI.md"), "# Gemini only\n").unwrap();

    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "selftest-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]
forbidden_workspace_prefixes = []
[self_heal]
mode = "detect"

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]

[backends.agy_neon_high]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
fallback_backends = ["agy_neon_high"]
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
        state.display(),
        ws.display()
    ))
    .unwrap();
    let cfg = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&cfg.state_db_path).unwrap();
    let backends: Arc<HashMap<String, Arc<dyn AgentBackend>>> = Arc::new(HashMap::new());
    let runner = ProfileRunner::new(
        "main".to_string(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        backends,
        None,
    );
    let mut runners = HashMap::new();
    runners.insert("main".to_string(), Arc::clone(&runner));

    let report = apply_startup_selftest(&cfg, &db, &runners).await;
    assert!(!report.ok, "missing CLAUDE.md/AGENTS.md must fail claude_pro selftest");
    assert_eq!(
        report.substitutions.get("main").map(String::as_str),
        Some("agy_neon_high"),
        "must recommend agy_neon_high fallback substitution"
    );
    assert!(runner.is_backend_degraded("claude_pro"));
    assert!(!runner.is_backend_degraded("agy_neon_high"));

    // Verify hub_kv tracks perms_hash & degraded state
    let kv_state = db
        .get_kv("selftest:state:main:claude_pro".to_string())
        .await
        .unwrap()
        .expect("persisted selftest state");
    let parsed: PersistedSelftestState = serde_json::from_str(&kv_state).unwrap();
    assert!(!parsed.passed);
    assert!(!parsed.perms_hash.is_empty());

    // Verify p0 (urgent) bug card was filed
    let board = BoardStore::open(&cfg.resolve_board_db_path().unwrap()).unwrap();
    let cards = board.list(None, None, Some("signal:selftest")).unwrap();
    assert_eq!(cards.len(), 1);
    assert_eq!(cards[0].priority, "urgent");
    assert!(cards[0].labels.contains(&"p0".to_string()));
}

#[tokio::test]
async fn quota_cooldown_on_agy_steps_worker_to_configured_claude_pro_fallback() {
    let (_tmp, ws, state) = setup_workspace(true);
    let cfg = Arc::new(parity_config_for_mode(
        AgyPermissionMode::Orchestrator,
        "agy_neon_high",
        &ws,
        &state,
        "detect",
    ));
    let db = Db::open(&cfg.state_db_path).unwrap();

    // Put agy_neon_high into quota cooldown
    db.set_backend_cooldown(
        "agy_neon_high".to_string(),
        "quota exhausted".to_string(),
        600,
    )
    .await
    .unwrap();

    // Candidate order puts fallback_backends (`claude_pro`) directly behind `agy_neon_high`
    let order = candidate_backend_order(
        &cfg.raw.profiles["main"],
        "delegate",
        true,
        "agy_neon_high",
        true,
    );
    assert_eq!(order, vec!["agy_neon_high", "claude_pro", "codex"]);

    // Verify JobManager non-pinned submit selects `claude_pro` when `agy_neon_high` is in cooldown
    let mut bmap: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    let claude = Arc::new(mock_claude_backend("normal"));
    bmap.insert("agy_neon_high".to_string(), claude.clone());
    bmap.insert("claude_pro".to_string(), claude);
    let backends = Arc::new(bmap);
    let jm = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "main".to_string(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        backends,
        None,
        Arc::clone(&jm),
    );

    let unpinned = jm
        .submit(DelegateRequest {
            profile_name: "main".to_string(),
            prompt: "quick check".to_string(),
            attachments: Vec::new(),
            chat_id: 0,
            thread_id: None,
            workspace: None,
            backend_override: None,
            backend_pinned: false,
            model_override: None,
            notify: false,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            caller_job_id: None,
            wait: false,
            cohort_id: None,
            card_id: None,
            resume_vendor_session_id: None,
            auto_resume_attempts: 0,
            resume_deadline: None,
        })
        .await
        .unwrap();
    let unpinned_row = db
        .get_background_job(unpinned.job_id.clone())
        .await
        .unwrap()
        .expect("unpinned job row");
    assert_eq!(
        unpinned_row.backend_id, "claude_pro",
        "non-pinned job must cleanly step from cooldown agy_neon_high to claude_pro"
    );

    // Implicit default backend (e.g. `tau browser` default `browser_backend`, backend_pinned = false)
    // MUST also step cleanly across healthy fallback_backends when on cooldown instead of failing in 0s!
    let implicit_browser = jm
        .submit(DelegateRequest {
            profile_name: "main".to_string(),
            prompt: "implicit browser default check".to_string(),
            attachments: Vec::new(),
            chat_id: 0,
            thread_id: None,
            workspace: None,
            backend_override: Some("agy_neon_high".to_string()),
            backend_pinned: false,
            model_override: None,
            notify: false,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            caller_job_id: None,
            wait: false,
            cohort_id: None,
            card_id: None,
            resume_vendor_session_id: None,
            auto_resume_attempts: 0,
            resume_deadline: None,
        })
        .await
        .unwrap();
    let implicit_browser_row = db
        .get_background_job(implicit_browser.job_id.clone())
        .await
        .unwrap()
        .expect("implicit browser job row");
    assert_eq!(
        implicit_browser_row.backend_id, "claude_pro",
        "implicit browser default (backend_pinned=false) must fall back from cooldown agy_neon_high to claude_pro"
    );

    // Pinned backend_override (backend_pinned = true) must NEVER silently substitute
    let pinned = jm
        .submit(DelegateRequest {
            profile_name: "main".to_string(),
            prompt: "pinned check".to_string(),
            attachments: Vec::new(),
            chat_id: 0,
            thread_id: None,
            workspace: None,
            backend_override: Some("agy_neon_high".to_string()),
            backend_pinned: true,
            model_override: None,
            notify: false,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            caller_job_id: None,
            wait: false,
            cohort_id: None,
            card_id: None,
            resume_vendor_session_id: None,
            auto_resume_attempts: 0,
            resume_deadline: None,
        })
        .await
        .unwrap();
    let pinned_row = db
        .get_background_job(pinned.job_id.clone())
        .await
        .unwrap()
        .expect("pinned job row");
    assert_eq!(pinned_row.backend_id, "agy_neon_high");
}

#[tokio::test]
async fn weekly_canary_tour_and_self_heal_self_bug_cards_work_without_exemption() {
    let (_tmp, ws, state) = setup_workspace(true);
    let cfg = parity_config_for_mode(
        AgyPermissionMode::Orchestrator,
        "agy_neon_high",
        &ws,
        &state,
        "detect",
    );
    let db = Db::open(&cfg.state_db_path).unwrap();
    let board = BoardStore::open(&cfg.resolve_board_db_path().unwrap()).unwrap();

    // Full selftest passes on a healthy workspace
    let report = run_full_selftest(&cfg, None);
    assert!(report.ok, "healthy selftest failed: {report:#?}");

    // Weekly canary plans cover secondary backends (`claude_pro`, `codex`)
    let plans = build_weekly_canary_plans(&cfg, None);
    assert_eq!(plans.len(), 2);
    let claude_plan = plans.iter().find(|p| p.backend == "claude_pro").unwrap();
    let mut observed = BTreeMap::new();
    observed.insert("tau_status".to_string(), true);
    observed.insert("read_memory_md".to_string(), true);
    observed.insert("write_canary_md".to_string(), false); // mismatch!
    observed.insert("deny_git_status".to_string(), false);
    let mismatches = evaluate_canary_outcomes(claude_plan, &observed);
    assert_eq!(mismatches.len(), 1);
    let outcome = record_canary_mismatches(&db, Some(&board), claude_plan, &mismatches, &[])
        .await
        .unwrap()
        .expect("canary card filed");
    let card = board.show(&outcome.card_id.unwrap()).unwrap();
    assert!(card.labels.contains(&"signal:canary".to_string()));
    assert!(card.labels.contains(&"backend:claude_pro".to_string()));

    // Self-heal / bugs.rs paths themselves are NOT exempt from bug cards and get `risk:high`
    let mut self_bug = BugSignalInput::new(
        SIGNAL_WORKER_FAILURE,
        "main",
        "claude_pro",
        "claude_stream_json",
        "panic in src/bugs.rs fingerprint normalizer",
        "src/bugs.rs",
    );
    self_bug.non_retryable = true;
    self_bug.excerpt = "panic in src/bugs.rs".to_string();
    let self_out = record_bug_signal_and_maybe_file(&db, Some(&board), self_bug, &[])
        .await
        .unwrap();
    let self_card = board.show(&self_out.card_id.unwrap()).unwrap();
    assert!(self_card.labels.contains(&"risk:high".to_string()));
    assert!(self_card.labels.contains(&"bug".to_string()));

    // Ensure `json!` macro import stays used for any future test assertions
    let _ = json!({"ok": true});
}
