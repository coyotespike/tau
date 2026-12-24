//! Comprehensive unit & integration tests for tau v0.6.4 Part 2:
//! 1. Built-in `short-brief-video` skill pack embedding, sync, opt-out, user-modified preservation
//!    (no clobber), symlink confinement, `tau init` integration, and `tau doctor` `builtin_skills` check.
//! 2. `NO_REPLY` / `SKIP_NOTIFY` / `HEARTBEAT_OK` (including multi-chunk `"NO_REPLY\n\n\nNO_REPLY\n"`)
//!    suppression on successful synthetic background-job completion wakeups (`origin = "job_completion"`)
//!    while strictly preserving failure/timeout/interrupted alert overrides.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Mutex;

use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink,
};
use tau::builtin_skills::{
    audit_builtin_skills, check_shorts_prereqs_in_dirs, has_skill_venv, is_skill_venv_ready,
    is_skill_venv_stale, skill_dir_for_workspace, sync_all_builtin_skills,
    sync_all_builtin_skills_for_version, sync_skill_pack_into_workspace,
    try_prewarm_skill_venv_with_timeout, venv_pyproject_hash_path, BuiltinSkillFile,
    BuiltinSkillFileStatus, BuiltinSkillPack, ShortsPrereqStatus, MANAGED_MANIFEST_FILENAME,
    SHORT_BRIEF_VIDEO_SKILL_NAME,
};
use tau::config::ResolvedConfig;
use tau::db::{unix_now, BackgroundJobRow, Db};
use tau::doctor::{evaluate_builtin_skills_check, run_doctor, CheckStatus};
use tau::http::is_no_reply;
use tau::init::{run_init, InitOptions};
use tau::jobs::JobManager;
use tau::session::{ProfileRunner, SyntheticTurnOutcome};
use tau::skills_audit::{audit_skill_roots, AuditStatus, MAX_SKILL_BYTES};
use tau::telegram::TelegramClient;

// ---------------------------------------------------------------------------
// Helpers: Config & Mock Telegram / Scripted Backend
// ---------------------------------------------------------------------------

fn write_test_config(
    root: &Path,
    profile_toml: &str,
    extra_profiles: &str,
) -> (PathBuf, PathBuf) {
    let secrets_path = root.join("secrets.env");
    std::fs::write(&secrets_path, "TELEGRAM_BOT_TOKEN=TESTTOKEN\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let state_db = root.join("tau.sqlite");
    let cfg_path = root.join("config.toml");
    let toml_str = format!(
        r#"[hub]
name = "v064-test-hub"
state_db = {:?}
log_level = "info"
timezone = "UTC"
auto_update = false

[security]
allowed_telegram_user_ids = [123456789]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[backends.mock_backend]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/bin/echo"
args = []
allowed_origins = ["telegram"]

{profile_toml}
{extra_profiles}
"#,
        state_db.display().to_string(),
        secrets_path.display().to_string(),
    );
    std::fs::write(&cfg_path, toml_str).unwrap();
    (cfg_path, state_db)
}

#[derive(Clone, Default)]
struct MockTgCapture {
    sent: Arc<Mutex<Vec<Value>>>,
    next_msg_id: Arc<Mutex<i64>>,
}

async fn mock_send_message(
    State(state): State<MockTgCapture>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut id_guard = state.next_msg_id.lock().await;
    *id_guard += 1;
    let mid = *id_guard;
    let chat_id = body
        .get("chat_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(123456789);
    state.sent.lock().await.push(body);
    Json(json!({
        "ok": true,
        "result": {
            "message_id": mid,
            "chat": { "id": chat_id, "type": "private" }
        }
    }))
}

async fn mock_ok() -> Json<Value> {
    Json(json!({ "ok": true, "result": true }))
}

struct MockTgServer {
    client: Arc<TelegramClient>,
    capture: MockTgCapture,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTgServer {
    async fn start() -> Self {
        let capture = MockTgCapture {
            next_msg_id: Arc::new(Mutex::new(100)),
            ..Default::default()
        };
        let app = Router::new()
            .route("/botTESTTOKEN/sendMessage", post(mock_send_message))
            .route("/botTESTTOKEN/editMessageText", post(mock_ok))
            .route("/botTESTTOKEN/answerCallbackQuery", post(mock_ok))
            .route("/botTESTTOKEN/sendChatAction", post(mock_ok))
            .route("/botTESTTOKEN/setMessageReaction", post(mock_ok))
            .with_state(capture.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = Arc::new(
            TelegramClient::with_base_url(
                "dev".to_string(),
                "TESTTOKEN".to_string(),
                format!("http://{addr}"),
            )
            .unwrap(),
        );
        Self {
            client,
            capture,
            handle,
        }
    }

    async fn sent_texts(&self) -> Vec<String> {
        self.capture
            .sent
            .lock()
            .await
            .iter()
            .filter_map(|v| v.get("text").and_then(|t| t.as_str()).map(ToString::to_string))
            .collect()
    }

    async fn wait_for_text_containing(&self, needle: &str, timeout: Duration) -> Value {
        let dl = Instant::now() + timeout;
        loop {
            {
                let guard = self.capture.sent.lock().await;
                if let Some(found) = guard.iter().find(|v| {
                    v.get("text")
                        .and_then(|t| t.as_str())
                        .is_some_and(|s| s.contains(needle))
                }) {
                    return found.clone();
                }
            }
            assert!(
                Instant::now() < dl,
                "timed out waiting for Telegram message containing '{needle}'; saw: {:?}",
                self.sent_texts().await
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

impl Drop for MockTgServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

struct ScriptedBackend {
    id: String,
    replies: Mutex<VecDeque<String>>,
    next_sid: AtomicU64,
}

impl ScriptedBackend {
    fn new(id: &str, replies: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_string(),
            replies: Mutex::new(replies.into_iter().map(ToString::to_string).collect()),
            next_sid: AtomicU64::new(1),
        })
    }
}

#[async_trait]
impl AgentBackend for ScriptedBackend {
    fn id(&self) -> &str {
        &self.id
    }

    async fn open_session(
        &self,
        profile_name: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        let (sid, resumed) = match resume_id {
            Some(existing) if !existing.is_empty() => (existing.to_string(), true),
            _ => {
                let n = self.next_sid.fetch_add(1, Ordering::SeqCst);
                (format!("sess-{n}"), false)
            }
        };
        Ok(SessionHandle {
            profile_name: profile_name.to_string(),
            process_key: overrides
                .process_key
                .clone()
                .unwrap_or_else(|| profile_name.to_string()),
            backend_id: self.id.clone(),
            process_epoch: 1,
            vendor_session_id: sid,
            workspace: workspace.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(
        &self,
        _session: &SessionHandle,
        _input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        let text = self
            .replies
            .lock()
            .await
            .pop_front()
            .unwrap_or_else(|| "fallback reply".to_string());
        if !text.is_empty() {
            sink.view_tx.send_modify(|v| {
                v.text = text.clone();
            });
        }
        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            stop_reason: StopReason::EndTurn,
            final_text: text,
            usage: None,
        });
        Ok(())
    }

    async fn respond_permission(
        &self,
        _session: &SessionHandle,
        _expected_epoch: u64,
        _request_id: &RequestId,
        _decision: PermissionDecision,
    ) -> Result<()> {
        Ok(())
    }

    async fn set_config_option(
        &self,
        _session: &SessionHandle,
        _config_id: &str,
        _value: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn cancel(&self, _session: &SessionHandle) -> Result<bool> {
        Ok(true)
    }

    async fn close_session(&self, _session: &SessionHandle) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

// ---------------------------------------------------------------------------
// Part A: Built-in Skills Sync, Opt-Out, No-Clobber, Symlink Safety & Doctor
// ---------------------------------------------------------------------------

#[test]
fn builtin_skill_install_idempotency_opt_out_and_no_clobber() {
    let tmp = TempDir::new().unwrap();
    let ws_main = tmp.path().join("ws-main");
    let ws_optout = tmp.path().join("ws-optout");
    std::fs::create_dir_all(&ws_main).unwrap();
    std::fs::create_dir_all(&ws_optout).unwrap();

    let (cfg_path, _) = write_test_config(
        tmp.path(),
        &format!(
            "[profiles.main]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\n[profiles.main.telegram]\ntoken_env = \"TELEGRAM_BOT_TOKEN\"\ndefault_chat_id = 123456789\n",
            ws_main.display().to_string()
        ),
        &format!(
            "[profiles.optout]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\nsync_builtin_skills = false\n",
            ws_optout.display().to_string()
        ),
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();

    // 1. First sync installs all short-brief-video files + .tau-managed.json into main, skips optout
    let r1 = sync_all_builtin_skills(&cfg, None, false);
    assert!(r1.created_count() >= 12, "expected >=12 created files: {r1:?}");
    assert_eq!(r1.warning_count(), 0);

    let skill_dir = skill_dir_for_workspace(&ws_main, SHORT_BRIEF_VIDEO_SKILL_NAME);
    assert!(skill_dir.join("SKILL.md").is_file());
    assert!(skill_dir.join("pyproject.toml").is_file());
    assert!(skill_dir.join("scripts/audio.py").is_file());
    assert!(skill_dir.join("scripts/themes.py").is_file());
    assert!(skill_dir.join(MANAGED_MANIFEST_FILENAME).is_file());

    // Opt-out profile was completely untouched
    assert!(!ws_optout.join(".agents").exists());
    assert!(r1
        .entries
        .iter()
        .any(|e| e.profile == "optout" && e.status == BuiltinSkillFileStatus::SkippedOptOut));

    // Synced SKILL.md passes `tau skills audit` cleanly (0 warnings, <= 8192 bytes)
    let audit = audit_skill_roots(std::slice::from_ref(&ws_main)).unwrap();
    assert_eq!(audit.status, AuditStatus::Pass, "skills audit failed: {audit:?}");
    assert_eq!(audit.warn_findings, 0);
    assert_eq!(audit.high_findings, 0);
    assert!(audit.skills[0].bytes <= MAX_SKILL_BYTES);

    // 2. Second sync is 100% no-op (preserves file mtimes)
    let skill_md_path = skill_dir.join("SKILL.md");
    let mtime_before = std::fs::metadata(&skill_md_path).unwrap().modified().unwrap();
    std::thread::sleep(Duration::from_millis(25));
    let r2 = sync_all_builtin_skills(&cfg, None, false);
    assert_eq!(r2.created_count(), 0);
    assert_eq!(r2.updated_count(), 0);
    assert!(r2.unchanged_count() >= 12);
    let mtime_after = std::fs::metadata(&skill_md_path).unwrap().modified().unwrap();
    assert_eq!(mtime_before, mtime_after, "no-op sync must not rewrite unchanged files");

    // 3. User modifies SKILL.md locally -> sync MUST NEVER clobber user edits!
    let custom_skill = "---\nname: short-brief-video\ndescription: Custom local edition.\n---\n# Custom user notes\n";
    std::fs::write(&skill_md_path, custom_skill).unwrap();

    let r3 = sync_all_builtin_skills_for_version(&cfg, None, "0.9.9", false);
    assert_eq!(r3.modified_preserved_count(), 1);
    assert!(r3.entries.iter().any(|e| {
        e.profile == "main"
            && e.rel_path == "SKILL.md"
            && e.status == BuiltinSkillFileStatus::SkippedModified
    }));
    assert_eq!(
        std::fs::read_to_string(&skill_md_path).unwrap(),
        custom_skill,
        "locally modified built-in skill file MUST NOT be clobbered!"
    );

    // 4. Simulated upgrade: untouched managed file upgrades cleanly while user-modified file stays preserved!
    let ws_upgrade = tmp.path().join("ws-upgrade");
    std::fs::create_dir_all(&ws_upgrade).unwrap();
    let ws_upgrade_canon = std::fs::canonicalize(&ws_upgrade).unwrap();

    static PACK_V1_FILES: &[BuiltinSkillFile] = &[
        BuiltinSkillFile {
            rel_path: "SKILL.md",
            content: "v1-skill",
        },
        BuiltinSkillFile {
            rel_path: "scripts/tool.py",
            content: "v1-tool",
        },
    ];
    static PACK_V2_FILES: &[BuiltinSkillFile] = &[
        BuiltinSkillFile {
            rel_path: "SKILL.md",
            content: "v2-skill",
        },
        BuiltinSkillFile {
            rel_path: "scripts/tool.py",
            content: "v2-tool",
        },
    ];
    let pack_v1 = BuiltinSkillPack {
        name: "demo-skill",
        files: PACK_V1_FILES,
        requires_uv: false,
        requires_ffmpeg: false,
    };
    let pack_v2 = BuiltinSkillPack {
        name: "demo-skill",
        files: PACK_V2_FILES,
        requires_uv: false,
        requires_ffmpeg: false,
    };

    let init_entries =
        sync_skill_pack_into_workspace("dev", &ws_upgrade, &ws_upgrade_canon, &pack_v1, "0.6.3", false);
    assert_eq!(init_entries.len(), 2);
    assert!(init_entries
        .iter()
        .all(|e| e.status == BuiltinSkillFileStatus::Created));

    // User customizes SKILL.md, leaves scripts/tool.py untouched
    let demo_dir = skill_dir_for_workspace(&ws_upgrade, "demo-skill");
    std::fs::write(demo_dir.join("SKILL.md"), "user-custom-skill").unwrap();

    let upg_entries =
        sync_skill_pack_into_workspace("dev", &ws_upgrade, &ws_upgrade_canon, &pack_v2, "0.6.4", false);
    assert!(upg_entries.iter().any(|e| {
        e.rel_path == "SKILL.md" && e.status == BuiltinSkillFileStatus::SkippedModified
    }));
    assert!(upg_entries.iter().any(|e| {
        e.rel_path == "scripts/tool.py" && e.status == BuiltinSkillFileStatus::Updated
    }));
    assert_eq!(
        std::fs::read_to_string(demo_dir.join("SKILL.md")).unwrap(),
        "user-custom-skill"
    );
    assert_eq!(
        std::fs::read_to_string(demo_dir.join("scripts/tool.py")).unwrap(),
        "v2-tool"
    );
}

#[cfg(unix)]
#[test]
fn builtin_skill_sync_refuses_symlink_escape() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    let outside = tmp.path().join("outside-target");
    std::fs::create_dir_all(ws.join(".agents/skills")).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    // Symlink `.agents/skills/short-brief-video` -> `outside`
    std::os::unix::fs::symlink(
        &outside,
        ws.join(".agents/skills").join(SHORT_BRIEF_VIDEO_SKILL_NAME),
    )
    .unwrap();

    let (cfg_path, _) = write_test_config(
        tmp.path(),
        &format!(
            "[profiles.main]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\n",
            ws.display().to_string()
        ),
        "",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let report = sync_all_builtin_skills(&cfg, None, false);

    assert!(
        report
            .entries
            .iter()
            .any(|e| e.status == BuiltinSkillFileStatus::SkippedSymlink),
        "symlinked skill dir must be refused: {report:?}"
    );
    assert!(
        !outside.join("SKILL.md").exists(),
        "sync must NEVER write through a symlink outside the workspace!"
    );
}

#[tokio::test]
async fn builtin_skills_init_and_doctor_checks_cover_pass_warn_and_opt_out() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config/tau/config.toml");
    let ws_path = tmp.path().join("tau-workspaces/default");
    let gemini_dir = tmp.path().join(".gemini");

    let summary = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(123_456_789),
        force: false,
        gemini_dir: Some(gemini_dir),
    })
    .expect("tau init must succeed even if uv/ffmpeg missing");

    let skill_dir = skill_dir_for_workspace(&ws_path, SHORT_BRIEF_VIDEO_SKILL_NAME);
    assert!(
        summary.synced_builtin_skills.contains(&skill_dir),
        "tau init must sync short-brief-video into workspace: {:?}",
        summary.synced_builtin_skills
    );
    assert!(skill_dir.join("SKILL.md").is_file());
    assert!(skill_dir.join(MANAGED_MANIFEST_FILENAME).is_file());

    // Simulate missing uv/ffmpeg on macOS & Linux -> WARN with exact actionable install hints
    let empty_bin = tmp.path().join("empty-bin");
    std::fs::create_dir_all(&empty_bin).unwrap();
    let mac_missing = check_shorts_prereqs_in_dirs(std::slice::from_ref(&empty_bin), true);
    assert!(!mac_missing.all_present());
    assert_eq!(
        mac_missing.install_hint.as_deref(),
        Some("brew install ffmpeg uv")
    );
    let linux_missing = check_shorts_prereqs_in_dirs(std::slice::from_ref(&empty_bin), false);
    assert_eq!(
        linux_missing.install_hint.as_deref(),
        Some("sudo apt install ffmpeg && curl -LsSf https://astral.sh/uv/install.sh | sh")
    );

    let resolved = ResolvedConfig::load(&cfg_path).unwrap();
    let audits_no_venv = audit_builtin_skills(&resolved);
    assert_eq!(audits_no_venv.len(), 1);
    assert!(audits_no_venv[0].is_synced());
    assert!(!audits_no_venv[0].venv_ready);

    let warn_missing_tools = evaluate_builtin_skills_check(&audits_no_venv, &mac_missing, false);
    assert_eq!(warn_missing_tools.name, "builtin_skills");
    assert_eq!(warn_missing_tools.status, CheckStatus::Warn);
    assert!(warn_missing_tools.detail.contains("brew install ffmpeg uv"));

    // Simulate uv + ffmpeg present, but .venv missing -> WARN with `uv sync` command
    let ready_prereqs = ShortsPrereqStatus {
        uv_path: Some(PathBuf::from("/usr/local/bin/uv")),
        ffmpeg_path: Some(PathBuf::from("/usr/local/bin/ffmpeg")),
        install_hint: None,
    };
    let warn_missing_venv = evaluate_builtin_skills_check(&audits_no_venv, &ready_prereqs, false);
    assert_eq!(warn_missing_venv.status, CheckStatus::Warn);
    assert!(warn_missing_venv.detail.contains("uv sync --project"));

    // Create a mock `.venv/bin/python` -> PASS!
    #[cfg(unix)]
    {
        let venv_py = skill_dir.join(".venv/bin/python");
        std::fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
        std::fs::write(&venv_py, "#!/bin/sh\nexit 0\n").unwrap();
    }
    #[cfg(windows)]
    {
        let venv_py = skill_dir.join(".venv/Scripts/python.exe");
        std::fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
        std::fs::write(&venv_py, "").unwrap();
    }
    assert!(has_skill_venv(&skill_dir));
    let audits_ready = audit_builtin_skills(&resolved);
    assert!(audits_ready[0].venv_ready);

    let pass_check = evaluate_builtin_skills_check(&audits_ready, &ready_prereqs, false);
    assert_eq!(pass_check.status, CheckStatus::Pass, "{pass_check:?}");
    assert!(pass_check.detail.contains("synced"));

    // Opted-out doctor check -> PASS
    let optout_check = evaluate_builtin_skills_check(&[], &mac_missing, true);
    assert_eq!(optout_check.status, CheckStatus::Pass);
    assert!(optout_check.detail.contains("sync_builtin_skills = false"));

    // Real `run_doctor` includes `builtin_skills` check
    let full_doc = run_doctor(&cfg_path).await;
    assert!(
        full_doc.checks.iter().any(|c| c.name == "builtin_skills"),
        "tau doctor must include builtin_skills check: {full_doc:?}"
    );
}

// ---------------------------------------------------------------------------
// Part B: NO_REPLY Suppression on Successful Job Wakeups & Failure Override
// ---------------------------------------------------------------------------

#[test]
fn is_no_reply_recognizes_single_repeated_and_wrapped_sentinels_only() {
    for sentinel in [
        "",
        "   \n\t ",
        "NO_REPLY",
        "no_reply",
        "SKIP_NOTIFY",
        "HEARTBEAT_OK",
        "NO_REPLY\n\n\nNO_REPLY\n",
        "NO_REPLY\n\n\n\nNO_REPLY\n",
        "NO_REPLY NO_REPLY",
        "NO_REPLY\nSKIP_NOTIFY\nHEARTBEAT_OK",
        "`NO_REPLY`",
        "**NO_REPLY**",
        "_NO_REPLY_",
        "NO_REPLY.",
        "NO_REPLY!",
        "NO_REPLY,",
        "(NO_REPLY)",
        "- NO_REPLY",
        "> NO_REPLY",
        "```\nNO_REPLY\n```",
        "`SKIP_NOTIFY`\n`NO_REPLY`",
    ] {
        assert!(
            is_no_reply(sentinel),
            "expected is_no_reply({sentinel:?}) == true"
        );
    }

    for substantive in [
        "Actual update",
        "-",
        "()",
        "---",
        "NO_REPLY (no changes)",
        "Done. NO_REPLY",
        "NO_REPLY — job failed",
        "NO_REPLY\nHere is the summary",
        "Actionable alert: service down",
        "Already sent: short.mp4",
    ] {
        assert!(
            !is_no_reply(substantive),
            "expected is_no_reply({substantive:?}) == false"
        );
    }
}

#[tokio::test]
async fn job_completion_suppresses_noreply_on_success_and_preserves_override_on_failures() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    let (cfg_path, state_db) = write_test_config(
        tmp.path(),
        &format!(
            "[profiles.dev]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\njob_completion = \"orchestrator\"\nsync_builtin_skills = false\n[profiles.dev.telegram]\ntoken_env = \"TELEGRAM_BOT_TOKEN\"\ndefault_chat_id = 123456789\n",
            ws.display().to_string()
        ),
        "",
    );
    let cfg = Arc::new(ResolvedConfig::load(&cfg_path).unwrap());
    let db = Db::open(&state_db).unwrap();
    let tg = MockTgServer::start().await;

    // Scripted main-chat replies for 7 synthetic job completion wakeups:
    // 1. completed + exact "NO_REPLY"                  -> SuppressedNoReply (0 TG msgs)
    // 2. completed + multi-chunk "NO_REPLY\n\n\n\nNO_REPLY\n" -> SuppressedNoReply (0 TG msgs)
    // 3. completed + "SKIP_NOTIFY"                     -> SuppressedNoReply (0 TG msgs)
    // 4. completed + "HEARTBEAT_OK"                    -> SuppressedNoReply (0 TG msgs)
    // 5. failed + "NO_REPLY\n\n\nNO_REPLY\n"           -> FallbackDirect (alert sent!)
    // 6. timed_out + "SKIP_NOTIFY"                     -> FallbackDirect (alert sent!)
    // 7. interrupted + "HEARTBEAT_OK"                  -> FallbackDirect (alert sent!)
    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            "NO_REPLY",
            "NO_REPLY\n\n\n\nNO_REPLY\n",
            "SKIP_NOTIFY",
            "HEARTBEAT_OK",
            "NO_REPLY\n\n\nNO_REPLY\n",
            "SKIP_NOTIFY",
            "HEARTBEAT_OK",
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend);

    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let now = unix_now();

    // Helper to insert a terminal job row
    let seed_job = |job_id: &str, status: &str| {
        let db = db.clone();
        let ws_s = ws.display().to_string();
        let jid = job_id.to_string();
        let st = status.to_string();
        async move {
            db.insert_background_job(BackgroundJobRow {
                job_id: jid,
                profile_name: "dev".into(),
                chat_id: 123456789,
                thread_id: None,
                backend_id: "mock_backend".into(),
                workspace: ws_s,
                prompt_preview: "Test task".into(),
                status: st,
                result_path: None,
                result_preview: Some("Already sent: video".into()),
                delivered_to_chat: false,
                injected_to_context: false,
                created_at: now - 5,
                started_at: Some(now - 4),
                finished_at: Some(now - 1),
                notify: true,
                parent_job_id: None,
                attempt: 1,
                ..Default::default()
            })
            .await
            .unwrap();
        }
    };

    // --- Cases 1..4: Successful completions MUST suppress NO_REPLY / multi-line NO_REPLY / SKIP_NOTIFY / HEARTBEAT_OK ---
    for jid in ["job-ok-1", "job-ok-2", "job-ok-3", "job-ok-4"] {
        seed_job(jid, "completed").await;
        let rx = runner
            .inject_job_completion_turn(
                jid.into(),
                123456789,
                None,
                format!("[Background job {jid} completed in 3s] Render short\nAlready sent: short.mp4"),
                format!("SHOULD_NOT_SEND_{jid}"),
            )
            .await;
        assert_eq!(
            rx.await.unwrap(),
            SyntheticTurnOutcome::SuppressedNoReply,
            "successful job {jid} with sentinel reply must suppress Telegram output"
        );
        let row = db.get_background_job(jid.into()).await.unwrap().unwrap();
        assert!(row.delivered_to_chat && row.injected_to_context);
    }

    assert!(
        tg.sent_texts().await.is_empty(),
        "successful job completions with NO_REPLY/SKIP_NOTIFY/HEARTBEAT_OK must send ZERO Telegram messages; got: {:?}",
        tg.sent_texts().await
    );

    // --- Cases 5..7: Failed / timed_out / interrupted jobs MUST override NO_REPLY & deliver alerts ---
    for (jid, status, marker) in [
        ("job-fail-1", "failed", "ALERT_FAILED_JOB_1"),
        ("job-timeout-1", "timed_out", "ALERT_TIMED_OUT_JOB_1"),
        ("job-int-1", "interrupted", "ALERT_INTERRUPTED_JOB_1"),
    ] {
        seed_job(jid, status).await;
        let rx = runner
            .inject_job_completion_turn(
                jid.into(),
                123456789,
                None,
                format!("[Background job {jid} {status} in 3s] Critical task\nBoom"),
                marker.into(),
            )
            .await;
        assert_eq!(
            rx.await.unwrap(),
            SyntheticTurnOutcome::FallbackDirect { delivered: true },
            "{status} job {jid} MUST override NO_REPLY and fall back to direct Telegram alert"
        );
        tg.wait_for_text_containing(marker, Duration::from_secs(3))
            .await;
    }

    // Verify zero literal NO_REPLY/SKIP_NOTIFY/HEARTBEAT_OK ever reached Telegram
    let all_sent = tg.sent_texts().await;
    assert_eq!(all_sent.len(), 3, "expected exactly 3 failure alerts, got: {all_sent:?}");
    for msg in &all_sent {
        assert!(
            !is_no_reply(msg),
            "literal NO_REPLY sentinel leaked to Telegram: {msg:?}"
        );
    }

    // Verify turn_metrics recorded origin = "job_completion" cleanly (allowed by allowed_origins = ["telegram"])
    let metrics = db
        .query_turn_metrics_since(now - 60)
        .await
        .unwrap();
    let job_comp_count = metrics
        .iter()
        .filter(|m| m.origin == "job_completion")
        .count();
    assert_eq!(
        job_comp_count, 7,
        "expected 7 job_completion turn_metrics entries, got {job_comp_count} (all: {metrics:?})"
    );
}

#[test]
fn m8_skips_plain_code_repos_without_agents_or_telegram_and_handles_venv_timeout_and_resync() {
    let tmp = TempDir::new().unwrap();
    let ws_repo = tmp.path().join("plain-code-repo");
    let ws_with_agents = tmp.path().join("agent-repo");
    std::fs::create_dir_all(&ws_repo).unwrap();
    std::fs::create_dir_all(ws_with_agents.join(".agents")).unwrap();

    let (cfg_path, _) = write_test_config(
        tmp.path(),
        &format!(
            "[profiles.code_repo]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\n",
            ws_repo.display().to_string()
        ),
        &format!(
            "[profiles.agent_ws]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\n",
            ws_with_agents.display().to_string()
        ),
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();

    // 1. Plain code repo (no Telegram, no `.agents/`) must NOT get untracked files dropped into it!
    let rep = sync_all_builtin_skills(&cfg, None, false);
    assert!(
        !ws_repo.join(".agents").exists(),
        "plain code repo without .agents/ or Telegram must not be dirtied"
    );
    assert!(rep
        .entries
        .iter()
        .any(|e| e.profile == "code_repo" && e.status == BuiltinSkillFileStatus::SkippedOptOut));

    // Profile whose workspace already has `.agents/` DOES receive built-in skills cleanly
    let skill_dir = skill_dir_for_workspace(&ws_with_agents, SHORT_BRIEF_VIDEO_SKILL_NAME);
    assert!(skill_dir.join("SKILL.md").is_file());
    assert!(skill_dir.join("pyproject.toml").is_file());

    // `audit_builtin_skills` also skips the plain code repo so `tau doctor` stays clean
    let audits = audit_builtin_skills(&cfg);
    assert_eq!(audits.len(), 1);
    assert_eq!(audits[0].profile, "agent_ws");

    // 2. Bounded timeout on `try_prewarm_skill_venv_with_timeout`: hung `uv` is killed promptly!
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let hang_uv = tmp.path().join("hang-uv");
        std::fs::write(&hang_uv, "#!/bin/sh\nsleep 30\n").unwrap();
        std::fs::set_permissions(&hang_uv, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let err = try_prewarm_skill_venv_with_timeout(&skill_dir, &hang_uv, Duration::from_millis(120))
            .unwrap_err();
        assert!(
            err.contains("timed out"),
            "expected timeout error, got: {err}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timed-out uv sync must be killed promptly"
        );

        // 3. Re-sync `.venv` when `pyproject.toml` hash changes!
        let sync_log = tmp.path().join("uv-sync.count");
        let mock_uv = tmp.path().join("mock-uv");
        std::fs::write(
            &mock_uv,
            format!(
                "#!/bin/sh\n\
                 echo sync >> {:?}\n\
                 mkdir -p {:?}\n\
                 printf '#!/bin/sh\\nexit 0\\n' > {:?}\n\
                 chmod 0755 {:?}\n\
                 exit 0\n",
                sync_log.display().to_string(),
                skill_dir.join(".venv/bin").display().to_string(),
                skill_dir.join(".venv/bin/python").display().to_string(),
                skill_dir.join(".venv/bin/python").display().to_string(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&mock_uv, std::fs::Permissions::from_mode(0o755)).unwrap();

        // First prewarm runs mock_uv once and records `.tau-pyproject.sha256`
        assert_eq!(
            try_prewarm_skill_venv_with_timeout(&skill_dir, &mock_uv, Duration::from_secs(5)),
            Ok(true)
        );
        assert!(is_skill_venv_ready(&skill_dir));
        assert!(!is_skill_venv_stale(&skill_dir));
        assert!(venv_pyproject_hash_path(&skill_dir).is_file());
        assert_eq!(std::fs::read_to_string(&sync_log).unwrap().lines().count(), 1);

        // Second prewarm with unchanged pyproject.toml is a no-op (0 extra uv calls)
        assert_eq!(
            try_prewarm_skill_venv_with_timeout(&skill_dir, &mock_uv, Duration::from_secs(5)),
            Ok(true)
        );
        assert_eq!(std::fs::read_to_string(&sync_log).unwrap().lines().count(), 1);

        // Mutate pyproject.toml -> `.venv` becomes stale -> prewarm re-syncs automatically!
        std::fs::write(skill_dir.join("pyproject.toml"), "[project]\nname = \"v2\"\n").unwrap();
        assert!(is_skill_venv_stale(&skill_dir));
        assert!(!is_skill_venv_ready(&skill_dir));

        assert_eq!(
            try_prewarm_skill_venv_with_timeout(&skill_dir, &mock_uv, Duration::from_secs(5)),
            Ok(true)
        );
        assert!(!is_skill_venv_stale(&skill_dir));
        assert!(is_skill_venv_ready(&skill_dir));
        assert_eq!(std::fs::read_to_string(&sync_log).unwrap().lines().count(), 2);
    }
}

#[tokio::test]
async fn m3_noreply_suppression_fails_closed_on_cancelled_unknown_or_missing_job_rows() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    let (cfg_path, state_db) = write_test_config(
        tmp.path(),
        &format!(
            "[profiles.dev]\nenabled = true\nworkspace = {:?}\nprimary_backend = \"mock_backend\"\njob_completion = \"orchestrator\"\nsync_builtin_skills = false\n[profiles.dev.telegram]\ntoken_env = \"TELEGRAM_BOT_TOKEN\"\ndefault_chat_id = 123456789\n",
            ws.display().to_string()
        ),
        "",
    );
    let cfg = Arc::new(ResolvedConfig::load(&cfg_path).unwrap());
    let db = Db::open(&state_db).unwrap();
    let tg = MockTgServer::start().await;

    let backend = ScriptedBackend::new("mock_backend", vec!["NO_REPLY", "NO_REPLY", "NO_REPLY"]);
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend);

    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let now = unix_now();
    for (jid, status) in [("job-cancel-1", "cancelled"), ("job-stalled-1", "stalled")] {
        db.insert_background_job(BackgroundJobRow {
            job_id: jid.into(),
            profile_name: "dev".into(),
            chat_id: 123456789,
            thread_id: None,
            backend_id: "mock_backend".into(),
            workspace: ws.display().to_string(),
            prompt_preview: "Task".into(),
            status: status.into(),
            result_path: None,
            result_preview: Some("stopped".into()),
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: now - 5,
            started_at: Some(now - 4),
            finished_at: Some(now - 1),
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        })
        .await
        .unwrap();
    }

    // 1. `cancelled` job -> MUST fail closed (not suppress NO_REPLY)
    let rx1 = runner
        .inject_job_completion_turn(
            "job-cancel-1".into(),
            123456789,
            None,
            "[Background job job-cancel-1 completed in 3s] Neutral header".into(),
            "ALERT_CANCELLED_FAIL_CLOSED".into(),
        )
        .await;
    assert_eq!(
        rx1.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: true }
    );
    tg.wait_for_text_containing("ALERT_CANCELLED_FAIL_CLOSED", Duration::from_secs(3))
        .await;

    // 2. Unknown future status (`stalled`) -> MUST fail closed (not suppress NO_REPLY)
    let rx2 = runner
        .inject_job_completion_turn(
            "job-stalled-1".into(),
            123456789,
            None,
            "[Background job job-stalled-1 finished in 3s] Neutral header".into(),
            "ALERT_STALLED_FAIL_CLOSED".into(),
        )
        .await;
    assert_eq!(
        rx2.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: true }
    );
    tg.wait_for_text_containing("ALERT_STALLED_FAIL_CLOSED", Duration::from_secs(3))
        .await;

    // 3. Missing DB row (never inserted) -> MUST fail closed (not suppress NO_REPLY)
    let rx3 = runner
        .inject_job_completion_turn(
            "job-missing-row-99".into(),
            123456789,
            None,
            "[Background job job-missing-row-99 completed in 3s] Neutral header".into(),
            "ALERT_MISSING_ROW_FAIL_CLOSED".into(),
        )
        .await;
    assert_eq!(
        rx3.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: true }
    );
    tg.wait_for_text_containing("ALERT_MISSING_ROW_FAIL_CLOSED", Duration::from_secs(3))
        .await;
}
