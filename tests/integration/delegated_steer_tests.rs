//! Integration tests for Hermes-Style Delegated Steering:
//! - Warm-session mid-flight steering (`session/cancel` + follow-up `session/prompt` on same `vendor_session_id`)
//! - Queued-job steering & error handling on missing/finished jobs
//! - HTTP `POST /jobs/{job_id}/steer` and `POST /jobs/{job_id}/cancel` auth/scope/status codes
//! - Telegram `/steer <job_id> <msg>`, `/steer bg <msg>`, and idle-main-chat single-job `/steer <msg>` routing
//! - Managed `agy` permissions seeding `command(tau job*)`

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::routing::post;
use axum::{Json, Router};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::Notify;

use tau::agy_perms::resolve_managed_plan;
use tau::backend::acp::AcpBackend;
use tau::backend::AgentBackend;
use tau::config::{BackendConfig, BackendKind, HttpTokenConfig, ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::http::{build_router, HttpState};
use tau::jobs::{DelegateRequest, SteerError};
use tau::session::ProfileRunner;
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

fn which_python3() -> String {
    for candidate in ["/usr/bin/python3", "/opt/homebrew/bin/python3", "/usr/local/bin/python3"] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "python3".to_string()
}

struct MockTelegramHarness {
    client: Arc<TelegramClient>,
    sent: Arc<Mutex<Vec<String>>>,
    edited: Arc<Mutex<Vec<String>>>,
    notify: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTelegramHarness {
    async fn start(profile_name: &str) -> Self {
        let sent: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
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
                        let text = body
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mid = nm.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        s.lock().unwrap().push(text.clone());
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

    fn all_texts(&self) -> Vec<String> {
        let mut out = self.sent.lock().unwrap().clone();
        out.extend(self.edited.lock().unwrap().clone());
        out
    }

    fn clear(&self) {
        self.sent.lock().unwrap().clear();
        self.edited.lock().unwrap().clear();
    }

    async fn wait_for_text(&self, needle: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            let notified = self.notify.notified();
            if self.all_texts().iter().any(|t| t.contains(needle)) {
                return;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                panic!(
                    "timed out waiting for Telegram text containing '{needle}'; saw: {:?}",
                    self.all_texts()
                );
            }
            let _ = tokio::time::timeout(rem, notified).await;
        }
    }
}

fn make_tg_msg(chat_id: i64, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: chat_id,
            username: Some("tester".to_string()),
        }),
        chat: TgChat {
            id: chat_id,
            chat_type: "private".to_string(),
        },
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn build_steer_test_runner(
    tmp: &TempDir,
    tg_client: Arc<TelegramClient>,
    max_background_workers: usize,
) -> (Arc<ProfileRunner>, Arc<dyn AgentBackend>, Db, PathBuf) {
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db_path = tmp.path().join("tau.sqlite");
    let db = Db::open(&db_path).unwrap();

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_acp_agent.py");
    let py = which_python3();

    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "test-steer"
state_db = "{}"
max_warm_processes = 4
max_background_workers = {}

[security]
allowed_telegram_user_ids = [123456789]

[backends.mock_acp]
kind = "acp"
command = "{}"
args = ["{}"]
allowed_origins = ["telegram", "trigger", "delegate"]

[profiles.worker_prof]
enabled = true
workspace = "{}"
allowed_workspace_roots = ["{}"]
primary_backend = "mock_acp"
approval_policy = "telegram_interactive"
approval_timeout_secs = 15
turn_timeout_secs = 30

[profiles.worker_prof.telegram]
token_env = "TEST_BOT_TOKEN"
stream_edits = true
edit_interval_ms = 1200
default_chat_id = 123456789
"#,
        db_path.display(),
        max_background_workers,
        py,
        script.display(),
        ws.display(),
        tmp.path().display(),
    ))
    .unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let profile_cfg = resolved.raw.profiles["worker_prof"].clone();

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
        acp_model: Some("gemini-4-neon".into()),
        acp_thought_level: Some("high".into()),
        acp_mode: Some("default".into()),
        cooldown_secs_on_rate_limit: 60,
        daily_turn_budget: None,
        allowed_origins: vec!["telegram".into(), "trigger".into(), "delegate".into()],
        env,
        permissions: None,
        openrouter: None,
        models: Vec::new(),
    };
    let acp_arc: Arc<dyn AgentBackend> = Arc::new(AcpBackend::new("mock_acp".into(), bcfg, 4));
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".to_string(), Arc::clone(&acp_arc));

    let runner = ProfileRunner::new(
        "worker_prof".to_string(),
        profile_cfg,
        resolved,
        db.clone(),
        Arc::new(backends),
        Some(tg_client),
    );
    (runner, acp_arc, db, ws)
}

async fn wait_for_ready_file(path: &Path, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(contents) = std::fs::read_to_string(path) {
            let trimmed = contents.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for slow-turn ready marker {}",
            path.display()
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

async fn wait_for_job_terminal(
    db: &Db,
    job_id: &str,
    timeout: Duration,
) -> tau::db::BackgroundJobRow {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(row) = db.get_background_job(job_id.to_string()).await.unwrap() {
            if matches!(
                row.status.as_str(),
                "completed" | "failed" | "cancelled" | "timed_out"
            ) {
                return row;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for job {job_id} to finish"
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
}

#[tokio::test]
async fn job_manager_steer_reuses_warm_vendor_session_and_handles_queued_jobs() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("worker_prof").await;
    // max_background_workers = 1 so we test BOTH mid-flight warm steering AND queued-job steering!
    let (runner, acp, db, _ws) = build_steer_test_runner(&tmp, Arc::clone(&tg.client), 1);

    let ready1 = tmp.path().join("job1_ready.txt");
    let accepted1 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready1.display()),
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

    // Wait until worker 1 is genuinely inside `session/prompt` and capture its initial vendor_session_id
    let initial_sid = wait_for_ready_file(&ready1, Duration::from_secs(6)).await;
    assert_eq!(initial_sid, "mock-sess-1");

    // Submit a second job while worker pool (1 permit) is saturated -> starts in `queued` state!
    let accepted2 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: "queued initial task".into(),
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
    assert_eq!(accepted2.status, "queued");

    // Verify running_jobs_for_chat reports both active jobs (1 running, 1 queued)
    let active = runner
        .jobs
        .running_jobs_for_chat("worker_prof", 123456789)
        .await;
    assert_eq!(active.len(), 2);

    // Steer the QUEUED job before it even acquires a permit!
    let queued_steer = runner
        .jobs
        .steer_job(&accepted2.job_id, "and include extra queued note")
        .await
        .unwrap();
    assert_eq!(queued_steer.status, "steering");

    // Now steer the RUNNING job mid-flight!
    let running_steer = runner
        .jobs
        .steer_job(&accepted1.job_id, "SHOW_SESSION_INFO pivot to warm steer")
        .await
        .unwrap();
    assert_eq!(running_steer.status, "steering");

    // Wait for job 1 to finish cleanly after pivoting on the SAME warm session
    let row1 = wait_for_job_terminal(&db, &accepted1.job_id, Duration::from_secs(8)).await;
    assert_eq!(row1.status, "completed");
    let rp1 = row1.result_path.expect("job1 result_path missing");
    let body1 = std::fs::read_to_string(&rp1).unwrap();
    assert!(
        body1.contains(&format!("SID={initial_sid}|CANCELLED=1|HISTORY_COUNT=2")),
        "expected same warm vendor_session_id with 1 cancel and 2 turns in history; got:\n{body1}"
    );
    assert!(
        body1.contains("ECHO:SHOW_SESSION_INFO pivot to warm steer"),
        "expected steered prompt output; got:\n{body1}"
    );

    // Telegram must receive the full steered output directly
    tg.wait_for_text(
        &format!("SID={initial_sid}|CANCELLED=1|HISTORY_COUNT=2"),
        Duration::from_secs(5),
    )
    .await;

    // Wait for job 2 (steered while queued) to acquire permit and complete with combined prompt
    let row2 = wait_for_job_terminal(&db, &accepted2.job_id, Duration::from_secs(8)).await;
    assert_eq!(row2.status, "completed");
    let rp2 = row2.result_path.expect("job2 result_path missing");
    let body2 = std::fs::read_to_string(&rp2).unwrap();
    assert!(
        body2.contains("queued initial task") && body2.contains("and include extra queued note"),
        "expected queued job to include appended steer text; got:\n{body2}"
    );

    // Steering a completed job or non-existent job returns clean typed errors
    let err_done = runner
        .jobs
        .steer_job(&accepted1.job_id, "too late")
        .await
        .unwrap_err();
    assert!(matches!(err_done, SteerError::NotActive { .. }));

    let err_missing = runner
        .jobs
        .steer_job("job-deadbeef", "missing")
        .await
        .unwrap_err();
    assert!(matches!(err_missing, SteerError::NotFound(_)));

    acp.shutdown().await;
    tg.handle.abort();
}

#[tokio::test]
async fn http_steer_and_cancel_endpoints_enforce_auth_scope_and_status_codes() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("worker_prof").await;
    let (runner, acp, db, _ws) = build_steer_test_runner(&tmp, Arc::clone(&tg.client), 2);

    let mut runners = HashMap::new();
    runners.insert("worker_prof".to_string(), Arc::clone(&runner));

    let delegate_token = HttpTokenConfig {
        name: "delegate-tok".into(),
        token_env: "TAU_TOK_DEL".into(),
        profiles: vec!["worker_prof".into()],
        targets: vec!["delegate".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let active_only_token = HttpTokenConfig {
        name: "active-only".into(),
        token_env: "TAU_TOK_ACT".into(),
        profiles: vec!["worker_prof".into()],
        targets: vec!["active_chat".into()],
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
        scoped_tokens: vec![
            (delegate_token, "sec-del".into()),
            (active_only_token, "sec-act".into()),
        ],
    };
    let app = build_router(state, 65_536);
    let http_srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{host_str}");

    // Launch slow job via POST /delegate
    let ready_file = tmp.path().join("http_steer_ready.txt");
    let del_resp = client
        .post(format!("{base}/delegate"))
        .header("Authorization", "Bearer sec-del")
        .json(&json!({
            "profile": "worker_prof",
            "prompt": format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready_file.display()),
            "notify": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(del_resp.status(), reqwest::StatusCode::ACCEPTED);
    let del_json: serde_json::Value = del_resp.json().await.unwrap();
    let job_id = del_json["job_id"].as_str().unwrap().to_string();

    let initial_sid = wait_for_ready_file(&ready_file, Duration::from_secs(6)).await;

    // 1. Missing Bearer -> 401
    let r = client
        .post(format!("{base}/jobs/{job_id}/steer"))
        .json(&json!({ "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Bad Host -> 403
    let r = client
        .post(format!("{base}/jobs/{job_id}/steer"))
        .header("Host", "evil.example")
        .header("Authorization", "Bearer sec-del")
        .json(&json!({ "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. Wrong scope (`active_chat` only) -> 403
    let r = client
        .post(format!("{base}/jobs/{job_id}/steer"))
        .header("Authorization", "Bearer sec-act")
        .json(&json!({ "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 4. Non-existent job -> 404
    let r = client
        .post(format!("{base}/jobs/job-nope9999/steer"))
        .header("Authorization", "Bearer sec-del")
        .json(&json!({ "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::NOT_FOUND);

    // 5. Valid `POST /jobs/{job_id}/steer` -> 200 OK { ok: true, job_id, status: "steering" }
    let r = client
        .post(format!("{base}/jobs/{job_id}/steer"))
        .header("Authorization", "Bearer sec-del")
        .json(&json!({ "prompt": "SHOW_SESSION_INFO steered over http" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::OK);
    let steer_json: serde_json::Value = r.json().await.unwrap();
    assert_eq!(steer_json["ok"].as_bool(), Some(true));
    assert_eq!(steer_json["job_id"].as_str(), Some(job_id.as_str()));
    assert_eq!(steer_json["status"].as_str(), Some("steering"));

    // Confirm job finishes with warm-reused session output
    let row = wait_for_job_terminal(&db, &job_id, Duration::from_secs(8)).await;
    assert_eq!(row.status, "completed");
    let body = std::fs::read_to_string(row.result_path.unwrap()).unwrap();
    assert!(body.contains(&format!("SID={initial_sid}|CANCELLED=1|HISTORY_COUNT=2")));
    assert!(body.contains("ECHO:SHOW_SESSION_INFO steered over http"));

    // 6. Steering an already-completed job -> 409 Conflict
    let r = client
        .post(format!("{base}/jobs/{job_id}/steer"))
        .header("Authorization", "Bearer sec-del")
        .json(&json!({ "prompt": "after finish" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::CONFLICT);

    // 7. Cancelling an already-completed job -> 409 Conflict
    let r = client
        .post(format!("{base}/jobs/{job_id}/cancel"))
        .header("Authorization", "Bearer sec-del")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::CONFLICT);

    http_srv.abort();
    acp.shutdown().await;
    tg.handle.abort();
}

#[tokio::test]
async fn telegram_steer_routes_job_id_bg_and_idle_single_job() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("worker_prof").await;
    let (runner, acp, db, _ws) = build_steer_test_runner(&tmp, Arc::clone(&tg.client), 2);

    // 1. `/steer bg <msg>` with 0 active jobs tells user cleanly
    runner
        .handle_telegram_message(make_tg_msg(123456789, 1, "/steer bg check status"))
        .await;
    tg.wait_for_text("No active background jobs", Duration::from_secs(3))
        .await;

    // 2. `/steer <job_id> <msg>` steers that specific job and replies `🎯 Steering `<job_id>`...`
    tg.clear();
    let ready1 = tmp.path().join("tg_ready1.txt");
    let acc1 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready1.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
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
    let sid1 = wait_for_ready_file(&ready1, Duration::from_secs(6)).await;

    runner
        .handle_telegram_message(make_tg_msg(
            123456789,
            2,
            &format!("/steer {} SHOW_SESSION_INFO explicit id steer", acc1.job_id),
        ))
        .await;
    tg.wait_for_text(
        &format!("🎯 Steering <code>{}</code>...", acc1.job_id),
        Duration::from_secs(3),
    )
    .await;
    let row1 = wait_for_job_terminal(&db, &acc1.job_id, Duration::from_secs(8)).await;
    assert_eq!(row1.status, "completed");
    tg.wait_for_text(
        &format!("SID={sid1}|CANCELLED=1|HISTORY_COUNT=2"),
        Duration::from_secs(5),
    )
    .await;

    // 3. `/steer bg <msg>` when exactly 1 background job is active
    tg.clear();
    let ready2 = tmp.path().join("tg_ready2.txt");
    let acc2 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready2.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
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
    let _sid2 = wait_for_ready_file(&ready2, Duration::from_secs(6)).await;

    runner
        .handle_telegram_message(make_tg_msg(123456789, 3, "/steer bg routed via bg"))
        .await;
    tg.wait_for_text(
        &format!("🎯 Steering <code>{}</code>...", acc2.job_id),
        Duration::from_secs(3),
    )
    .await;
    let row2 = wait_for_job_terminal(&db, &acc2.job_id, Duration::from_secs(8)).await;
    assert_eq!(row2.status, "completed");
    tg.wait_for_text("ECHO:routed via bg", Duration::from_secs(5))
        .await;

    // 4. `/steer <msg>` when main chat is IDLE and exactly 1 background job is running -> auto-steers that job!
    tg.clear();
    let ready3 = tmp.path().join("tg_ready3.txt");
    let acc3 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready3.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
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
    let _sid3 = wait_for_ready_file(&ready3, Duration::from_secs(6)).await;

    runner
        .handle_telegram_message(make_tg_msg(123456789, 4, "/steer auto idle single bg"))
        .await;
    tg.wait_for_text(
        &format!("🎯 Steering <code>{}</code>...", acc3.job_id),
        Duration::from_secs(3),
    )
    .await;
    let row3 = wait_for_job_terminal(&db, &acc3.job_id, Duration::from_secs(8)).await;
    assert_eq!(row3.status, "completed");
    tg.wait_for_text("ECHO:auto idle single bg", Duration::from_secs(5))
        .await;

    // 5. When >1 background jobs are active and main chat is idle, both `/steer bg` and `/steer <msg>` list job IDs
    tg.clear();
    let ready4 = tmp.path().join("tg_ready4.txt");
    let ready5 = tmp.path().join("tg_ready5.txt");
    let acc4 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready4.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "telegram".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let acc5 = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready5.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "telegram".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let _ = wait_for_ready_file(&ready4, Duration::from_secs(6)).await;
    let _ = wait_for_ready_file(&ready5, Duration::from_secs(6)).await;

    runner
        .handle_telegram_message(make_tg_msg(123456789, 5, "/steer ambiguous direction"))
        .await;
    tg.wait_for_text("Multiple background jobs are active", Duration::from_secs(3))
        .await;
    let all = tg.all_texts().join("\n");
    assert!(all.contains(&acc4.job_id), "expected {} in:\n{all}", acc4.job_id);
    assert!(all.contains(&acc5.job_id), "expected {} in:\n{all}", acc5.job_id);

    // Clean up both running jobs
    let _ = runner.jobs.cancel_job(&acc4.job_id).await;
    let _ = runner.jobs.cancel_job(&acc5.job_id).await;
    let _ = wait_for_job_terminal(&db, &acc4.job_id, Duration::from_secs(6)).await;
    let _ = wait_for_job_terminal(&db, &acc5.job_id, Duration::from_secs(6)).await;

    // 6. When main chat HAS an active interactive turn (even with a bg job running), `/steer <msg>` steers main chat!
    tg.clear();
    let ready_bg = tmp.path().join("tg_ready_bg_busy.txt");
    let acc_bg = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "worker_prof".into(),
            prompt: format!("TRIGGER_SLOW_TURN TRIGGER_SLOW_TURN_READY:{}", ready_bg.display()),
            attachments: Vec::new(),
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "telegram".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let _ = wait_for_ready_file(&ready_bg, Duration::from_secs(6)).await;

    // Start slow interactive turn in main chat
    runner
        .handle_telegram_message(make_tg_msg(123456789, 6, "TRIGGER_SLOW_TURN"))
        .await;
    tg.wait_for_text("SLOW_TURN_STARTED", Duration::from_secs(5))
        .await;

    runner
        .handle_telegram_message(make_tg_msg(123456789, 7, "/steer main chat wins when busy"))
        .await;
    tg.wait_for_text("ECHO:main chat wins when busy", Duration::from_secs(6))
        .await;

    // Background job should still be running (untouched by main-chat steer)
    let still_active = runner
        .jobs
        .running_jobs_for_chat("worker_prof", 123456789)
        .await;
    assert_eq!(still_active.len(), 1);
    assert_eq!(still_active[0].job_id, acc_bg.job_id);

    let _ = runner.jobs.cancel_job(&acc_bg.job_id).await;
    let _ = wait_for_job_terminal(&db, &acc_bg.job_id, Duration::from_secs(6)).await;

    acp.shutdown().await;
    tg.handle.abort();
}

#[test]
fn agy_perms_seeds_job_subcommand_for_sandbox() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db_path = tmp.path().join("tau.sqlite");

    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "test-perms"
state_db = "{}"

[security]
allowed_telegram_user_ids = [123456789]

[backends.agy_default]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy_default.permissions]
mode = "managed"
seed_tau_commands = true

[profiles.default]
enabled = true
workspace = "{}"
allowed_workspace_roots = ["{}"]
primary_backend = "agy_default"
"#,
        db_path.display(),
        ws.display(),
        tmp.path().display(),
    ))
    .unwrap();
    let resolved = ResolvedConfig::from_raw(raw).unwrap();
    let plan = resolve_managed_plan(
        &resolved,
        "default",
        &resolved.raw.profiles["default"],
        "agy_default",
        &resolved.raw.backends["agy_default"],
        Some(tmp.path()),
        Some(Path::new("/usr/local/bin/tau")),
    )
    .unwrap()
    .expect("managed plan must resolve");

    assert!(
        plan.allow_rules.iter().any(|r| r == "command(tau job*)"),
        "expected command(tau job*) in allow_rules; got {:?}",
        plan.allow_rules
    );
    assert!(
        plan.allow_rules
            .iter()
            .any(|r| r == "command(/usr/local/bin/tau job*)"),
        "expected command(/usr/local/bin/tau job*) in allow_rules; got {:?}",
        plan.allow_rules
    );
}

/// Browser-slot deadlock: both job slots are held by workers that each run
/// `tau browser ... --retry-of $TAU_JOB_ID --wait`. The browser sub-jobs must still start (reserved
/// child slot) and complete while both parents are still holding their slots.
#[tokio::test]
async fn busy_workers_waiting_on_browser_sub_jobs_do_not_deadlock() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("worker_prof").await;
    let (runner, _acp, db, _ws) = build_steer_test_runner(&tmp, Arc::clone(&tg.client), 2);

    let base = DelegateRequest {
        profile_name: "worker_prof".into(),
        attachments: Vec::new(),
        chat_id: 123456789,
        notify: false,
        origin: "delegate".into(),
        ..Default::default()
    };
    let mut parents = Vec::new();
    let mut ready_files = Vec::new();
    for i in 0..2 {
        let ready = tmp.path().join(format!("parent{i}_ready.txt"));
        let accepted = runner
            .jobs
            .submit(DelegateRequest {
                prompt: format!("parent task TRIGGER_DELAY_MS:750:P{i}:{}", ready.display()),
                ..base.clone()
            })
            .await
            .unwrap();
        ready_files.push(ready);
        parents.push(accepted.job_id);
    }
    for ready in &ready_files {
        wait_for_ready_file(ready, Duration::from_secs(6)).await;
    }

    let mut children = Vec::new();
    for parent in &parents {
        let accepted = runner
            .jobs
            .submit(DelegateRequest {
                prompt: tau::browser::build_browser_prompt("read the page title", None, None, &[]),
                caller_job_id: Some(parent.clone()),
                retry_of: Some(parent.clone()),
                ..base.clone()
            })
            .await
            .unwrap();
        children.push(accepted.job_id);
    }

    for child in &children {
        let row = wait_for_job_terminal(&db, child, Duration::from_secs(5)).await;
        assert_eq!(row.status, "completed", "{child}: {row:?}");
    }
    // Both parents still hold their slots: the children did not wait for a parent to finish.
    for parent in &parents {
        let row = db.get_background_job(parent.clone()).await.unwrap().unwrap();
        assert_eq!(row.status, "running", "{parent}");
    }
    for parent in &parents {
        let row = wait_for_job_terminal(&db, parent, Duration::from_secs(15)).await;
        assert_eq!(row.status, "completed");
    }
}

/// Nested `tau delegate --wait` deadlock prevention: both main worker slots are held by running
/// parents that each invoke `tau delegate --wait` (sending `caller_job_id` + `wait: true`).
/// Depth-1 child jobs must run on the reserved `delegate_child_semaphore` and complete while both
/// parents still occupy the main worker pool, while depth-2 nesting from an active child is refused.
#[tokio::test]
async fn busy_workers_waiting_on_nested_delegate_sub_jobs_do_not_deadlock() {
    let tmp = TempDir::new().unwrap();
    let tg = MockTelegramHarness::start("worker_prof").await;
    let (runner, _acp, db, _ws) = build_steer_test_runner(&tmp, Arc::clone(&tg.client), 2);

    let base = DelegateRequest {
        profile_name: "worker_prof".into(),
        attachments: Vec::new(),
        chat_id: 123456789,
        notify: false,
        origin: "delegate".into(),
        ..Default::default()
    };
    let mut parents = Vec::new();
    let mut ready_files = Vec::new();
    for i in 0..2 {
        let ready = tmp.path().join(format!("nested_parent{i}_ready.txt"));
        let accepted = runner
            .jobs
            .submit(DelegateRequest {
                prompt: format!(
                    "parent task TRIGGER_DELAY_MS:750:NP{i}:{}",
                    ready.display()
                ),
                ..base.clone()
            })
            .await
            .unwrap();
        ready_files.push(ready);
        parents.push(accepted.job_id);
    }
    for ready in &ready_files {
        wait_for_ready_file(ready, Duration::from_secs(6)).await;
    }

    // Spawn a slow depth-1 child to also verify depth-2 recursive `--wait` is refused.
    let child0_ready = tmp.path().join("nested_child0_ready.txt");
    let child0 = runner
        .jobs
        .submit(DelegateRequest {
            prompt: format!(
                "child task TRIGGER_DELAY_MS:150:NC0:{}",
                child0_ready.display()
            ),
            caller_job_id: Some(parents[0].clone()),
            wait: true,
            ..base.clone()
        })
        .await
        .unwrap();
    wait_for_ready_file(&child0_ready, Duration::from_secs(5)).await;

    // Depth-2 recursive `tau delegate --wait` from active child0 MUST be refused!
    let grandchild_err = runner
        .jobs
        .submit(DelegateRequest {
            prompt: "grandchild task".into(),
            caller_job_id: Some(child0.job_id.clone()),
            wait: true,
            ..base.clone()
        })
        .await
        .expect_err("depth-2 nested delegate --wait must be refused");
    assert!(
        grandchild_err.to_string().contains("max depth 1"),
        "unexpected error: {grandchild_err}"
    );

    // Second parent's depth-1 child queues behind child0 on the reserved child slot and completes.
    let child1 = runner
        .jobs
        .submit(DelegateRequest {
            prompt: "quick child task".into(),
            caller_job_id: Some(parents[1].clone()),
            wait: true,
            ..base.clone()
        })
        .await
        .unwrap();

    for child in [&child0.job_id, &child1.job_id] {
        let row = wait_for_job_terminal(&db, child, Duration::from_secs(6)).await;
        assert_eq!(row.status, "completed", "{child}: {row:?}");
    }
    // Both parents still hold their slots: neither child deadlocked behind the main worker pool.
    for parent in &parents {
        let row = db.get_background_job(parent.clone()).await.unwrap().unwrap();
        assert_eq!(row.status, "running", "{parent}");
    }
    for parent in &parents {
        let row = wait_for_job_terminal(&db, parent, Duration::from_secs(15)).await;
        assert_eq!(row.status, "completed");
    }
}
