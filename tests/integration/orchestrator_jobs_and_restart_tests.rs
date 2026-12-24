//! Integration tests for orchestrator-driven background job completion, restart-safe jobs,
//! stale-status reconciliation, `tau update` drain-wait with self-exclusion/timeout, and
//! tarball-vs-binary SHA-256 verification.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::Notify;

use tau::backend::acp::AcpBackend;
use tau::backend::AgentBackend;
use tau::chat_update::{
    consume_marker, finish_after_install, format_back_online, ChatUpdateEnd, ChatUpdateMode,
    ChatUpdateRequest, ChatUpdateSource, UpdateNotifier, MARKER_FILE_NAME, MARKER_MAX_AGE,
};
use tau::config::{BackendConfig, BackendKind, HttpTokenConfig, ResolvedConfig, TauConfig};
use tau::db::{unix_now, BackgroundJobRow, Db};
use tau::http::{build_router, HttpState};
use tau::jobs::{DelegateRequest, JobManager, ReconcileOutcome, SteerError};
use tau::session::{ProfileRunner, SyntheticTurnOutcome};
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};
use tau::update::{
    run_update_with_runtime, sha256_bytes, sha256_file, ServiceManager, UpdateOptions,
    UpdateRuntime, UpdateStatus, DEFAULT_JOB_WAIT_TIMEOUT,
};

fn which_python3() -> String {
    for candidate in [
        "/usr/bin/python3",
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
    ] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "python3".to_string()
}

#[derive(Debug, Clone)]
struct RecordedTgMsg {
    chat_id: i64,
    thread_id: Option<i64>,
    text: String,
}

struct MockTelegramHarness {
    client: Arc<TelegramClient>,
    sent: Arc<Mutex<Vec<RecordedTgMsg>>>,
    edited: Arc<Mutex<Vec<String>>>,
    notify: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTelegramHarness {
    async fn start(profile_name: &str) -> Self {
        let sent: Arc<Mutex<Vec<RecordedTgMsg>>> = Arc::new(Mutex::new(Vec::new()));
        let edited: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(Notify::new());
        let next_mid = Arc::new(std::sync::atomic::AtomicI64::new(100));

        let sent_send = Arc::clone(&sent);
        let notify_send = Arc::clone(&notify);
        let next_mid_send = Arc::clone(&next_mid);

        let edited_edit = Arc::clone(&edited);
        let notify_edit = Arc::clone(&notify);

        let app = Router::new()
            .route(
                "/botTEST_TOKEN/sendMessage",
                post(move |Json(body): Json<serde_json::Value>| {
                    let s = Arc::clone(&sent_send);
                    let n = Arc::clone(&notify_send);
                    let nm = Arc::clone(&next_mid_send);
                    async move {
                        let chat_id = body.get("chat_id").and_then(|v| v.as_i64()).unwrap_or(0);
                        let thread_id = body.get("message_thread_id").and_then(|v| v.as_i64());
                        let text = body
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mid = nm.fetch_add(1, Ordering::SeqCst);
                        s.lock().unwrap().push(RecordedTgMsg {
                            chat_id,
                            thread_id,
                            text: text.clone(),
                        });
                        n.notify_waiters();
                        Json(json!({
                            "ok": true,
                            "result": {
                                "message_id": mid,
                                "chat": { "id": chat_id, "type": "private" },
                                "text": text,
                            }
                        }))
                    }
                }),
            )
            .route(
                "/botTEST_TOKEN/editMessageText",
                post(move |Json(body): Json<serde_json::Value>| {
                    let e = Arc::clone(&edited_edit);
                    let n = Arc::clone(&notify_edit);
                    async move {
                        let text = body
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        e.lock().unwrap().push(text);
                        n.notify_waiters();
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            )
            .route(
                "/botTEST_TOKEN/sendChatAction",
                post(|| async { Json(json!({ "ok": true, "result": true })) }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = Arc::new(
            TelegramClient::with_base_url(
                profile_name.to_string(),
                "TEST_TOKEN".to_string(),
                format!("http://{addr}"),
            )
            .unwrap(),
        );

        Self {
            client,
            sent,
            edited,
            notify,
            handle,
        }
    }

    fn clear(&self) {
        self.sent.lock().unwrap().clear();
        self.edited.lock().unwrap().clear();
    }

    fn sent_messages(&self) -> Vec<RecordedTgMsg> {
        self.sent.lock().unwrap().clone()
    }

    async fn wait_for_sent_containing(&self, needle: &str, timeout: Duration) -> RecordedTgMsg {
        let deadline = Instant::now() + timeout;
        loop {
            let notified = self.notify.notified();
            if let Some(found) = self
                .sent
                .lock()
                .unwrap()
                .iter()
                .find(|m| m.text.contains(needle))
                .cloned()
            {
                return found;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                panic!(
                    "timed out waiting for Telegram message containing '{needle}'; saw: {:?}",
                    self.sent_messages()
                );
            }
            let _ = tokio::time::timeout(rem, notified).await;
        }
    }
}

fn make_tg_msg(chat_id: i64, thread_id: Option<i64>, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        message_thread_id: thread_id,
        media_group_id: None,
        from: Some(TgUser {
            id: 123456789,
            username: Some("tester".to_string()),
        }),
        chat: TgChat {
            id: chat_id,
            chat_type: if chat_id < 0 {
                "supergroup".to_string()
            } else {
                "private".to_string()
            },
        },
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn build_runner_env(
    tmp: &TempDir,
    tg_client: Option<Arc<TelegramClient>>,
    allowed_origins: &[&str],
    with_telegram_cfg: bool,
    job_completion: &str,
) -> (Arc<ProfileRunner>, Arc<JobManager>, Arc<dyn AgentBackend>, Db, PathBuf) {
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db_path = tmp.path().join("tau.sqlite");
    let db = Db::open(&db_path).unwrap();

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_acp_agent.py");
    let py = which_python3();

    let origins_toml = allowed_origins
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(", ");

    let tg_block = if with_telegram_cfg {
        r#"
[profiles.orch.telegram]
token_env = "TEST_BOT_TOKEN"
stream_edits = false
edit_interval_ms = 1200
default_chat_id = 123456789
allowed_group_chat_ids = [-100999888]
"#
    } else {
        ""
    };

    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "test-orch"
state_db = "{}"
max_warm_processes = 2
max_background_workers = 2

[security]
allowed_telegram_user_ids = [123456789]

[backends.mock_acp]
kind = "acp"
command = "{}"
args = ["{}"]
allowed_origins = [{origins_toml}]

[profiles.orch]
enabled = true
workspace = "{}"
allowed_workspace_roots = ["{}"]
primary_backend = "mock_acp"
approval_policy = "auto_sandbox"
turn_timeout_secs = 20
job_completion = "{job_completion}"
{tg_block}
"#,
        db_path.display(),
        py,
        script.display(),
        ws.display(),
        tmp.path().display(),
    ))
    .unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let profile_cfg = resolved.raw.profiles["orch"].clone();

    let mut env = BTreeMap::new();
    env.insert(
        "PATH".into(),
        "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".into(),
    );
    env.insert("MOCK_ACP_MODE".into(), "resume".into());
    if let Ok(home) = std::env::var("HOME") {
        env.insert("HOME".into(), home);
    }
    let bcfg = BackendConfig {
        kind: BackendKind::Acp,
        command: py,
        args: vec![script.display().to_string()],
        protocol: None,
        acp_model: None,
        acp_thought_level: None,
        acp_mode: None,
        cooldown_secs_on_rate_limit: 60,
        daily_turn_budget: None,
        allowed_origins: allowed_origins.iter().map(|s| s.to_string()).collect(),
        env,
        permissions: None,
        openrouter: None,
        models: Vec::new(),
    };
    let acp: Arc<dyn AgentBackend> = Arc::new(AcpBackend::new("mock_acp".into(), bcfg, 2));
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".to_string(), Arc::clone(&acp));

    let job_manager = Arc::new(JobManager::new(db.clone(), 2));
    let runner = ProfileRunner::new_with_jobs(
        "orch".to_string(),
        profile_cfg,
        resolved,
        db.clone(),
        Arc::new(backends),
        tg_client,
        Arc::clone(&job_manager),
    );
    (runner, job_manager, acp, db, ws)
}

async fn wait_for_job_terminal(db: &Db, job_id: &str, timeout: Duration) -> BackgroundJobRow {
    let dl = Instant::now() + timeout;
    loop {
        if let Some(row) = db.get_background_job(job_id.to_string()).await.unwrap() {
            if matches!(
                row.status.as_str(),
                "completed" | "failed" | "cancelled" | "timed_out" | "interrupted"
            ) {
                return row;
            }
        }
        assert!(Instant::now() < dl, "timed out waiting for job {job_id}");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
}

#[tokio::test]
async fn orchestrator_job_completion_wakes_main_chat_in_same_topic_sets_tau_job_id_and_suppresses_no_reply() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("orch").await;
    let (runner, jobs, acp, db, ws) = build_runner_env(
        &tmp,
        Some(Arc::clone(&tg.client)),
        &["telegram", "trigger", "delegate"],
        true,
        "orchestrator",
    );

    // 1. Delegate a job in forum topic 42 that echoes TAU_JOB_ID from its worker env.
    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "orch".into(),
            prompt: "TRIGGER_ENV:TAU_JOB_ID".into(),
            attachments: Vec::new(),
            chat_id: -100999888,
            thread_id: Some(42),
            workspace: None,
            backend_override: None,
            notify: true,
            origin: "telegram".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    // Main chat receives the synthetic turn and replies in topic 42 (mock echoes the synthetic prompt).
    let expected_env_line = format!("ENV:TAU_JOB_ID={}", acc.job_id);
    let reply = tg
        .wait_for_sent_containing(&expected_env_line, Duration::from_secs(10))
        .await;
    assert_eq!(reply.chat_id, -100999888);
    assert_eq!(
        reply.thread_id,
        Some(42),
        "orchestrator reply must target the same forum topic"
    );
    assert!(
        reply.text.contains(&format!("[Background job {} completed in ", acc.job_id)),
        "synthetic turn header must reach main interactive session; got: {}",
        reply.text
    );
    assert!(
        reply.text.contains("Report: "),
        "synthetic turn must include Report: file path; got: {}",
        reply.text
    );
    // Direct Telegram report format must NOT have been posted.
    assert!(
        !tg.sent_messages()
            .iter()
            .any(|m| m.text.contains("Background job") && m.text.starts_with('✅')),
        "orchestrator mode must NOT post the direct full report to Telegram"
    );

    // Result file saved on disk with the worker's output.
    let row = wait_for_job_terminal(&db, &acc.job_id, Duration::from_secs(5)).await;
    assert_eq!(row.status, "completed");
    assert_eq!(row.thread_id, Some(42));
    let rp = row.result_path.as_deref().expect("result_path must be set");
    assert!(rp.starts_with(&ws.join(".tau-jobs").display().to_string()));
    assert!(std::fs::read_to_string(rp).unwrap().contains(&expected_env_line));

    // Wait briefly for DB delivery update to settle.
    let dl = Instant::now() + Duration::from_secs(3);
    loop {
        let fresh = db.get_background_job(acc.job_id.clone()).await.unwrap().unwrap();
        if fresh.delivered_to_chat && fresh.injected_to_context {
            break;
        }
        assert!(Instant::now() < dl, "expected delivered_to_chat & injected_to_context");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // 2. Job whose orchestrator reply is `NO_REPLY` -> sends NOTHING to Telegram!
    tg.clear();
    let acc_nr = jobs
        .submit(DelegateRequest {
            profile_name: "orch".into(),
            prompt: "TRIGGER_NO_REPLY_ON_INJECT silent background check".into(),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: true,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let dl2 = Instant::now() + Duration::from_secs(8);
    loop {
        let fresh = db
            .get_background_job(acc_nr.job_id.clone())
            .await
            .unwrap()
            .unwrap();
        if fresh.status == "completed" && fresh.delivered_to_chat {
            break;
        }
        assert!(Instant::now() < dl2, "NO_REPLY job did not finish & deliver");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        tg.sent_messages().is_empty(),
        "NO_REPLY from orchestrator synthetic turn must send NOTHING to Telegram; got: {:?}",
        tg.sent_messages()
    );

    acp.shutdown().await;
    tg.handle.abort();
    drop(runner);
}

#[tokio::test]
async fn orchestrator_synthetic_turn_queues_behind_in_flight_user_turn_without_interrupting() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("orch").await;
    let (runner, jobs, acp, db, _ws) = build_runner_env(
        &tmp,
        Some(Arc::clone(&tg.client)),
        &["telegram", "trigger", "delegate"],
        true,
        "orchestrator",
    );

    let ready_file = tmp.path().join("user_turn_started.txt");
    let user_prompt = format!("TRIGGER_DELAY_MS:700:USER_FIRST:{}", ready_file.display());

    // Start an in-flight user turn in the background.
    let runner_user = Arc::clone(&runner);
    let user_handle = tokio::spawn(async move {
        runner_user
            .handle_telegram_message(make_tg_msg(123456789, None, 1, &user_prompt))
            .await;
    });

    // Wait until the user turn is genuinely executing inside the ACP backend.
    let dl = Instant::now() + Duration::from_secs(5);
    while !ready_file.exists() {
        assert!(Instant::now() < dl, "user turn never started");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Submit a fast background job WHILE the user turn is in-flight!
    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "orch".into(),
            prompt: "fast delegated work while user busy".into(),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: true,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    // Job finishes quickly while the 700ms user turn is still running.
    let row = wait_for_job_terminal(&db, &acc.job_id, Duration::from_secs(5)).await;
    assert_eq!(row.status, "completed");

    // Wait for BOTH the user turn and the queued synthetic turn to complete.
    user_handle.await.unwrap();
    tg.wait_for_sent_containing(&acc.job_id, Duration::from_secs(8))
        .await;

    let msgs = tg.sent_messages();
    let user_idx = msgs
        .iter()
        .position(|m| m.text.contains("DELAYED:USER_FIRST"))
        .unwrap_or_else(|| panic!("in-flight user turn must finish uninterrupted; saw: {msgs:?}"));
    let job_idx = msgs
        .iter()
        .position(|m| m.text.contains(&format!("[Background job {} completed", acc.job_id)))
        .unwrap_or_else(|| panic!("synthetic job turn must run after user turn; saw: {msgs:?}"));
    assert!(
        user_idx < job_idx,
        "synthetic turn (idx {job_idx}) must run STRICTLY AFTER in-flight user turn (idx {user_idx}); saw: {msgs:?}"
    );

    acp.shutdown().await;
    tg.handle.abort();
}

#[tokio::test]
async fn orchestrator_falls_back_to_direct_post_when_main_session_unavailable() {
    // Case A: Backend disallows `"telegram"` origin (simulating unusable/dead main session)
    // while `"delegate"` worker still completes -> orchestrator injection fails and falls back
    // to direct Telegram post in the same chat/topic!
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("orch").await;
    let (runner, jobs, acp, db, _ws) = build_runner_env(
        &tmp,
        Some(Arc::clone(&tg.client)),
        &["delegate"],
        true,
        "orchestrator",
    );

    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "orch".into(),
            prompt: "delegate job needing direct fallback".into(),
            attachments: Vec::new(),
            chat_id: -100999888,
            thread_id: Some(77),
            workspace: None,
            backend_override: None,
            notify: true,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let fallback_msg = tg
        .wait_for_sent_containing(&acc.job_id, Duration::from_secs(8))
        .await;
    assert_eq!(fallback_msg.chat_id, -100999888);
    assert_eq!(fallback_msg.thread_id, Some(77));
    assert!(
        fallback_msg.text.contains("Background job")
            && fallback_msg.text.contains("ECHO:")
            && fallback_msg.text.contains("delegate job needing direct fallback"),
        "fallback must post direct completion report to Telegram; got: {}",
        fallback_msg.text
    );

    let dl = Instant::now() + Duration::from_secs(3);
    loop {
        let row = db.get_background_job(acc.job_id.clone()).await.unwrap().unwrap();
        if row.delivered_to_chat {
            assert!(
                !row.injected_to_context,
                "direct fallback must leave injected_to_context=false for future context bridge"
            );
            break;
        }
        assert!(Instant::now() < dl, "fallback row never marked delivered_to_chat");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    acp.shutdown().await;
    tg.handle.abort();
    drop(runner);

    // Case B: Profile has no interactive Telegram config (`telegram = None`) -> immediately
    // falls back to direct post without attempting an interactive turn.
    let tmp2 = TempDir::new().unwrap();
    let tg2 = MockTelegramHarness::start("orch").await;
    let (runner2, _jobs2, acp2, _db2, _ws2) = build_runner_env(
        &tmp2,
        Some(Arc::clone(&tg2.client)),
        &["telegram", "delegate"],
        false,
        "orchestrator",
    );
    let rx = runner2
        .inject_job_completion_turn(
            "job-nointeractive".into(),
            123456789,
            None,
            "synthetic".into(),
            "✅ Direct fallback body".into(),
        )
        .await;
    let outcome = rx.await.unwrap();
    assert_eq!(outcome, SyntheticTurnOutcome::FallbackDirect { delivered: true });
    let direct = tg2
        .wait_for_sent_containing("Direct fallback body", Duration::from_secs(3))
        .await;
    assert_eq!(direct.chat_id, 123456789);

    acp2.shutdown().await;
    tg2.handle.abort();
}

#[tokio::test]
async fn startup_reconciliation_delivers_finished_file_and_notifies_interrupted_jobs() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("orch").await;
    let (_runner, jobs, acp, db, ws) = build_runner_env(
        &tmp,
        Some(Arc::clone(&tg.client)),
        &["telegram", "trigger", "delegate"],
        true,
        "orchestrator",
    );

    let now = unix_now();

    // Job 1: marked `running` in DB, but has a completed result file on disk -> recover & deliver!
    let jobs_dir = ws.join(".tau-jobs");
    std::fs::create_dir_all(&jobs_dir).unwrap();
    let recovered_file = jobs_dir.join("job-recov001.md");
    std::fs::write(
        &recovered_file,
        "# Background Job job-recov001\n\n\
         - Profile: `orch`\n\
         - Backend: `mock_acp`\n\
         - Status: `completed`\n\
         - Prompt: Build release artifacts\n\n\
         ---\n\n\
         RECOVERED_REPORT_BODY_OK\n",
    )
    .unwrap();

    db.insert_background_job(BackgroundJobRow {
        job_id: "job-recov001".into(),
        profile_name: "orch".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Build release artifacts".into(),
        status: "running".into(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 30,
        started_at: Some(now - 25),
        finished_at: None,
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // Job 2: marked `running` in DB, NO result file -> mark `interrupted` & notify!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-inter002".into(),
        profile_name: "orch".into(),
        chat_id: -100999888,
        thread_id: Some(55),
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Long migration".into(),
        status: "running".into(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 20,
        started_at: Some(now - 18),
        finished_at: None,
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // Job 3: marked `steering` in DB, NO result file -> also marked `interrupted`!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-steer003".into(),
        profile_name: "orch".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Steered task".into(),
        status: "steering".into(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 10,
        started_at: Some(now - 9),
        finished_at: None,
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    let reconciled = jobs.reconcile_on_startup().await.unwrap();
    assert_eq!(reconciled.len(), 3);
    assert!(matches!(
        reconciled[0].outcome,
        ReconcileOutcome::RecoveredFromFile { ref status, .. } if status == "completed"
    ));
    assert_eq!(reconciled[1].outcome, ReconcileOutcome::Interrupted);
    assert_eq!(reconciled[2].outcome, ReconcileOutcome::Interrupted);

    // Check DB rows updated properly.
    let row1 = db.get_background_job("job-recov001".into()).await.unwrap().unwrap();
    assert_eq!(row1.status, "completed");
    assert_eq!(row1.result_path.as_deref(), Some(recovered_file.to_str().unwrap()));
    assert!(row1.delivered_to_chat);

    let row2 = db.get_background_job("job-inter002".into()).await.unwrap().unwrap();
    assert_eq!(row2.status, "interrupted");
    assert!(row2.delivered_to_chat);

    let row3 = db.get_background_job("job-steer003".into()).await.unwrap().unwrap();
    assert_eq!(row3.status, "interrupted");
    assert!(row3.delivered_to_chat);

    // Verify all missed notifications were delivered through Step 1's orchestrator path!
    tg.wait_for_sent_containing("RECOVERED_REPORT_BODY_OK", Duration::from_secs(6))
        .await;
    let inter2_msg = tg
        .wait_for_sent_containing(
            "⚠️ job job-inter002 was interrupted by a tau restart",
            Duration::from_secs(6),
        )
        .await;
    assert_eq!(inter2_msg.chat_id, -100999888);
    assert_eq!(inter2_msg.thread_id, Some(55));
    tg.wait_for_sent_containing(
        "⚠️ job job-steer003 was interrupted by a tau restart",
        Duration::from_secs(6),
    )
    .await;

    acp.shutdown().await;
    tg.handle.abort();
}

#[tokio::test]
async fn stale_running_jobs_reconciled_by_http_jobs_list_get_and_steer() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("orch").await;
    let (runner, jobs, acp, db, ws) = build_runner_env(
        &tmp,
        Some(Arc::clone(&tg.client)),
        &["telegram", "delegate"],
        true,
        "orchestrator",
    );

    let now = unix_now();
    // Insert a stale `running` row directly in DB (no live worker in `JobManager::active_jobs`).
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-stale01".into(),
        profile_name: "orch".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Ghost job".into(),
        status: "running".into(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 100,
        started_at: Some(now - 95),
        finished_at: None,
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // Direct JobManager::steer_job must reconcile stale status instead of saying `(status: 'running')`!
    let err = jobs.steer_job("job-stale01", "hello").await.unwrap_err();
    assert_eq!(
        err,
        SteerError::NotActive {
            job_id: "job-stale01".into(),
            status: "interrupted".into(),
        }
    );

    // Insert a second stale `running` row and hit HTTP GET /jobs, GET /jobs/{id}, POST /jobs/{id}/steer.
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-stale02".into(),
        profile_name: "orch".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Second ghost job".into(),
        status: "running".into(),
        result_path: None,
        result_preview: None,
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 50,
        started_at: Some(now - 45),
        finished_at: None,
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    let mut runners = HashMap::new();
    runners.insert("orch".to_string(), Arc::clone(&runner));
    let token_cfg = HttpTokenConfig {
        name: "job-tok".into(),
        token_env: "TAU_JOB_TOK".into(),
        profiles: vec!["orch".into()],
        targets: vec!["delegate".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let host_str = format!("127.0.0.1:{}", addr.port());
    let state = HttpState {
        config: Arc::clone(&runner.config),
        db: db.clone(),
        runners: Arc::new(runners),
        allowed_hosts: vec![host_str.clone()],
        scoped_tokens: vec![(token_cfg, "sec-job".into())],
    };
    let app = build_router(state, 65_536);
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{host_str}");

    // GET /jobs (used by `tau job list`) must reconcile job-stale02 to `interrupted`, NOT `running`!
    let list_resp = client
        .get(format!("{base}/jobs?profile=orch"))
        .header("Authorization", "Bearer sec-job")
        .send()
        .await
        .unwrap();
    assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
    let list_json: serde_json::Value = list_resp.json().await.unwrap();
    let stale2 = list_json["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["job_id"].as_str() == Some("job-stale02"))
        .expect("job-stale02 must be in /jobs list");
    assert_eq!(stale2["status"].as_str(), Some("interrupted"));

    // POST /jobs/job-stale02/steer must return 409 Conflict with status `interrupted`.
    let steer_resp = client
        .post(format!("{base}/jobs/job-stale02/steer"))
        .header("Authorization", "Bearer sec-job")
        .json(&json!({ "prompt": "nudge" }))
        .send()
        .await
        .unwrap();
    assert_eq!(steer_resp.status(), reqwest::StatusCode::CONFLICT);
    let steer_json: serde_json::Value = steer_resp.json().await.unwrap();
    assert_eq!(steer_json["status"].as_str(), Some("interrupted"));

    srv.abort();
    acp.shutdown().await;
    tg.handle.abort();
}

struct MockUpdateService {
    restarts: Mutex<Vec<bool>>,
}

#[async_trait]
impl ServiceManager for MockUpdateService {
    fn describe(&self) -> String {
        "mock:tau".into()
    }
    async fn is_active(&self) -> anyhow::Result<bool> {
        Ok(true)
    }
    async fn restart(&self, detach: bool) -> anyhow::Result<()> {
        self.restarts.lock().unwrap().push(detach);
        Ok(())
    }
}

#[derive(Default)]
struct CaptureNotifier {
    msgs: Mutex<Vec<String>>,
}

#[async_trait]
impl UpdateNotifier for CaptureNotifier {
    async fn notify(&self, text: &str) {
        self.msgs.lock().unwrap().push(text.to_string());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn tau_update_drain_wait_and_tarball_installed_binary_sha256() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    let cfg_path = tmp.path().join("config.toml");

    // Create a mock executable `tau` binary that answers `--version` and pack it in a `.tar.gz`.
    let payload_dir = tmp.path().join("payload");
    std::fs::create_dir_all(&payload_dir).unwrap();
    let new_bin = payload_dir.join("tau");
    std::fs::write(&new_bin, "#!/bin/sh\necho 'tau 0.3.0'\n").unwrap();
    std::fs::set_permissions(&new_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let binary_sha = sha256_file(&new_bin).unwrap();

    let asset_name = "tau-v0.3.0-aarch64-apple-darwin.tar.gz";
    let archive_path = tmp.path().join(asset_name);
    let tar_status = std::process::Command::new("tar")
        .args(["-C", payload_dir.to_str().unwrap(), "-czf", archive_path.to_str().unwrap(), "tau"])
        .status()
        .unwrap();
    assert!(tar_status.success());
    let archive_bytes = std::fs::read(&archive_path).unwrap();
    let tarball_sha = sha256_bytes(&archive_bytes);
    assert_ne!(
        tarball_sha, binary_sha,
        "tar.gz archive sha256 must differ from extracted binary sha256"
    );
    let sums_text = format!("{tarball_sha}  {asset_name}\n");

    // Local mock GitHub Releases + mock `/jobs` endpoint.
    let jobs_polls = Arc::new(AtomicUsize::new(0));
    let other_job_active = Arc::new(AtomicBool::new(true));
    let release_bytes = Arc::new(archive_bytes);
    let sums_body = Arc::new(sums_text);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let base_for_meta = base_url.clone();
    let release_bytes_dl = Arc::clone(&release_bytes);
    let sums_dl = Arc::clone(&sums_body);
    let polls_srv = Arc::clone(&jobs_polls);
    let other_active_srv = Arc::clone(&other_job_active);

    let app = Router::new()
        .route(
            "/repos/owner/tau/releases/latest",
            get(move || {
                let base = base_for_meta.clone();
                async move {
                    Json(json!({
                        "tag_name": "v0.3.0",
                        "assets": [
                            { "name": asset_name, "browser_download_url": format!("{base}/dl/{asset_name}") },
                            { "name": "SHA256SUMS", "browser_download_url": format!("{base}/dl/SHA256SUMS") },
                        ]
                    }))
                }
            }),
        )
        .route(
            &format!("/dl/{asset_name}"),
            get(move || {
                let b = Arc::clone(&release_bytes_dl);
                async move { (*b).clone() }
            }),
        )
        .route(
            "/dl/SHA256SUMS",
            get(move || {
                let s = Arc::clone(&sums_dl);
                async move { (*s).clone() }
            }),
        )
        .route(
            "/jobs",
            get(move || {
                let p = Arc::clone(&polls_srv);
                let act = Arc::clone(&other_active_srv);
                async move {
                    p.fetch_add(1, Ordering::SeqCst);
                    let mut jobs = vec![json!({
                        "job_id": "job-self001",
                        "profile_name": "main",
                        "status": "running",
                        "prompt_preview": "self job"
                    })];
                    if act.load(Ordering::SeqCst) {
                        jobs.push(json!({
                            "job_id": "job-busy002",
                            "profile_name": "main",
                            "status": "running",
                            "prompt_preview": "busy worker"
                        }));
                    }
                    Json(json!({ "jobs": jobs }))
                }
            }),
        );

    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. Timeout case: job-busy002 stays active past wait_jobs_timeout -> warns and restarts anyway,
    //    AND outcome.installed_sha256 equals binary_sha (NOT tarball_sha)!
    let mut opts = UpdateOptions::default_with_config(cfg_path.clone());
    opts.repo = Some("owner/tau".into());
    opts.target = Some("aarch64-apple-darwin".into());
    opts.install_path = Some(install_path.clone());
    opts.detach_restart = true;
    opts.skip_config_check = true;
    opts.wait_jobs_timeout_secs = Some(1);

    let runtime = UpdateRuntime {
        github_api_base: base_url.clone(),
        current_version: "0.2.1".into(),
        health_url_override: None,
        health_timeout: Duration::from_secs(2),
        health_poll_interval: Duration::from_millis(50),
        job_wait_poll_interval: Duration::from_millis(30),
        self_job_id_override: Some(Some("job-self001".into())),
        jobs_url_override: Some((format!("{base_url}/jobs"), None)),
    };
    let svc = MockUpdateService {
        restarts: Mutex::new(Vec::new()),
    };

    let outcome = run_update_with_runtime(&opts, &runtime, &svc).await.unwrap();
    assert_eq!(outcome.status, UpdateStatus::Updated);
    assert_eq!(outcome.sha256.as_deref(), Some(tarball_sha.as_str()));
    assert_eq!(
        outcome.installed_sha256.as_deref(),
        Some(binary_sha.as_str()),
        "installed_sha256 must match extracted binary, not tar.gz archive"
    );
    assert_eq!(*svc.restarts.lock().unwrap(), vec![true]);
    assert!(
        outcome
            .service_action
            .as_deref()
            .unwrap_or("")
            .contains("timed out"),
        "expected timeout drain note; got: {:?}",
        outcome.service_action
    );

    // Verify RestartMarker + format_back_online using this real UpdateOutcome emits NO sha mismatch warning!
    let marker_path = tmp.path().join(MARKER_FILE_NAME);
    let chat_req = ChatUpdateRequest {
        profile: "main".into(),
        chat_id: 99,
        thread_id: None,
        mode: ChatUpdateMode::Install,
        source: ChatUpdateSource::GitHub("owner/tau".into()),
        config_path: cfg_path.clone(),
        marker_path: marker_path.clone(),
        secrets: Vec::new(),
        no_wait_jobs: true,
        wait_jobs_timeout: DEFAULT_JOB_WAIT_TIMEOUT,
    };
    let notifier = CaptureNotifier::default();
    let end = finish_after_install(&chat_req, &outcome, &svc, &notifier).await;
    assert_eq!(end, ChatUpdateEnd::RestartScheduled);
    let marker = consume_marker(&marker_path, "main", unix_now() as u64, MARKER_MAX_AGE).unwrap();
    assert_eq!(marker.sha256.as_deref(), Some(binary_sha.as_str()));
    let online = format_back_online("0.3.0", Some(&binary_sha), &marker);
    assert!(online.contains("tau back online"), "{online}");
    assert!(!online.contains("⚠️"), "must NOT warn on matching binary sha: {online}");

    // 2. Self-exclusion case: job-busy002 is done, ONLY job-self001 is still running -> instant restart!
    other_job_active.store(false, Ordering::SeqCst);
    jobs_polls.store(0, Ordering::SeqCst);
    opts.force = true;
    opts.wait_jobs_timeout_secs = Some(30);
    let t0 = Instant::now();
    let outcome_self = run_update_with_runtime(&opts, &runtime, &svc).await.unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "self job must be excluded from drain wait"
    );
    assert_eq!(jobs_polls.load(Ordering::SeqCst), 1);
    assert!(
        !outcome_self
            .service_action
            .as_deref()
            .unwrap_or("")
            .contains("timed out")
    );

    // 3. --no-wait-jobs skips polling completely even when job-busy002 IS active!
    other_job_active.store(true, Ordering::SeqCst);
    jobs_polls.store(0, Ordering::SeqCst);
    opts.no_wait_jobs = true;
    let outcome_nowait = run_update_with_runtime(&opts, &runtime, &svc).await.unwrap();
    assert_eq!(outcome_nowait.status, UpdateStatus::Updated);
    assert_eq!(
        jobs_polls.load(Ordering::SeqCst),
        0,
        "--no-wait-jobs must skip polling /jobs completely"
    );

    srv.abort();
}
