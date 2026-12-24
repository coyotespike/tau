//! Integration tests for live background-job progress tracking, HTTP `/jobs` additive fields,
//! interactive Telegram `/jobs` peek/refresh/cancel card, and callback auth/chat scoping.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::{mpsc, Mutex, Notify};

use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink, TurnView,
};
use tau::config::{HttpTokenConfig, ResolvedConfig};
use tau::db::{unix_now, BackgroundJobRow, Db};
use tau::http::{build_router, HttpState};
use tau::jobs::{DelegateRequest, MAX_JOB_PROGRESS_EVENTS};
use tau::session::ProfileRunner;
use tau::telegram::{
    TelegramClient, TgCallbackQuery, TgChat, TgMessage, TgUser, TELEGRAM_MAX_CALLBACK_DATA_BYTES,
};

#[derive(Clone, Default)]
struct MockTgCapture {
    sent: Arc<Mutex<Vec<Value>>>,
    edited: Arc<Mutex<Vec<Value>>>,
    callbacks: Arc<Mutex<Vec<Value>>>,
    next_msg_id: Arc<Mutex<i64>>,
}

async fn mock_send_message(
    State(state): State<MockTgCapture>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut id_guard = state.next_msg_id.lock().await;
    *id_guard += 1;
    let mid = *id_guard;
    let chat_id = body.get("chat_id").and_then(|v| v.as_i64()).unwrap_or(123456789);
    state.sent.lock().await.push(body);
    Json(json!({
        "ok": true,
        "result": {
            "message_id": mid,
            "chat": { "id": chat_id, "type": "private" }
        }
    }))
}

async fn mock_edit_message(
    State(state): State<MockTgCapture>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.edited.lock().await.push(body);
    Json(json!({ "ok": true, "result": true }))
}

async fn mock_answer_callback(
    State(state): State<MockTgCapture>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.callbacks.lock().await.push(body);
    Json(json!({ "ok": true, "result": true }))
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
            next_msg_id: Arc::new(Mutex::new(200)),
            ..Default::default()
        };
        let app = Router::new()
            .route("/botTESTTOKEN/sendMessage", post(mock_send_message))
            .route("/botTESTTOKEN/editMessageText", post(mock_edit_message))
            .route("/botTESTTOKEN/answerCallbackQuery", post(mock_answer_callback))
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
}

enum ScriptStep {
    Tool(String),
    TextChunk(String),
    Finish(String),
}

struct ControllableProgressBackend {
    id: String,
    step_rx: Mutex<Option<mpsc::UnboundedReceiver<ScriptStep>>>,
    started_notify: Arc<Notify>,
    cancel_notify: Arc<Notify>,
    cancelled_flag: Arc<AtomicBool>,
}

impl ControllableProgressBackend {
    fn new(id: &str) -> (Arc<Self>, mpsc::UnboundedSender<ScriptStep>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let backend = Arc::new(Self {
            id: id.to_string(),
            step_rx: Mutex::new(Some(rx)),
            started_notify: Arc::new(Notify::new()),
            cancel_notify: Arc::new(Notify::new()),
            cancelled_flag: Arc::new(AtomicBool::new(false)),
        });
        (backend, tx)
    }
}

#[async_trait]
impl AgentBackend for ControllableProgressBackend {
    fn id(&self) -> &str {
        &self.id
    }

    async fn open_session(
        &self,
        profile_name: &str,
        workspace: &Path,
        _resume_id: Option<&str>,
        overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        Ok(SessionHandle {
            profile_name: profile_name.to_string(),
            process_key: overrides
                .process_key
                .clone()
                .unwrap_or_else(|| profile_name.to_string()),
            backend_id: self.id.clone(),
            process_epoch: 1,
            vendor_session_id: "sess-live-progress".to_string(),
            workspace: workspace.to_path_buf(),
            resumed: false,
        })
    }

    async fn prompt(
        &self,
        _session: &SessionHandle,
        _input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        self.started_notify.notify_waiters();
        let mut rx = self
            .step_rx
            .lock()
            .await
            .take()
            .expect("ControllableProgressBackend supports one active turn per test");
        let mut acc_text = String::new();
        loop {
            tokio::select! {
                _ = self.cancel_notify.notified() => {
                    let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                        final_text: acc_text,
                        stop_reason: StopReason::Cancelled,
                        usage: None,
                    });
                    return Ok(());
                }
                maybe_step = rx.recv() => {
                    match maybe_step {
                        Some(ScriptStep::Tool(label)) => {
                            let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                            let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                                label: label.clone(),
                                signature: None,
                            });
                            let _ = sink.view_tx.send(TurnView {
                                text: acc_text.clone(),
                                active_tool: Some(label),
                                updated_at: Some(Instant::now()),
                            });
                        }
                        Some(ScriptStep::TextChunk(chunk)) => {
                            acc_text.push_str(&chunk);
                            let _ = sink.view_tx.send(TurnView {
                                text: acc_text.clone(),
                                active_tool: None,
                                updated_at: Some(Instant::now()),
                            });
                        }
                        Some(ScriptStep::Finish(final_text)) => {
                            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                                final_text,
                                stop_reason: StopReason::EndTurn,
                                usage: None,
                            });
                            return Ok(());
                        }
                        None => {
                            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                                final_text: acc_text,
                                stop_reason: StopReason::EndTurn,
                                usage: None,
                            });
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    async fn respond_permission(
        &self,
        _session: &SessionHandle,
        _process_epoch: u64,
        _request_id: &RequestId,
        _decision: PermissionDecision,
    ) -> Result<()> {
        Ok(())
    }

    async fn cancel(&self, _session: &SessionHandle) -> Result<bool> {
        self.cancelled_flag.store(true, Ordering::SeqCst);
        self.cancel_notify.notify_waiters();
        Ok(true)
    }

    async fn set_config_option(
        &self,
        _session: &SessionHandle,
        _config_id: &str,
        _value: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

fn make_test_config(tmp: &TempDir) -> (Arc<ResolvedConfig>, PathBuf, Db) {
    make_test_config_with_users(tmp, &[123456789])
}

fn make_test_config_with_users(tmp: &TempDir, users: &[i64]) -> (Arc<ResolvedConfig>, PathBuf, Db) {
    let ws = tmp.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("tau.sqlite");
    let users_list = users
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let cfg_toml = format!(
        r#"
[hub]
name = "test-hub"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [{users_list}]

[backends.mock_worker]
kind = "acp"
command = "/usr/bin/true"
allowed_origins = ["telegram", "delegate", "trigger"]

[profiles.dev]
workspace = "{ws}"
primary_backend = "mock_worker"
worker_backend = "mock_worker"
job_completion = "direct"

[profiles.dev.telegram]
token_env = "TEST_BOT_TOKEN"
ack_reaction = "none"
"#,
        state_db = state_db.display(),
        ws = ws.display()
    );
    let raw: tau::config::TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();
    (resolved, ws, db)
}

fn make_tg_msg(chat_id: i64, user_id: i64, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        chat: TgChat {
            id: chat_id,
            chat_type: "private".to_string(),
        },
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: user_id,
            username: Some("tester".to_string()),
        }),
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn make_tg_cb(
    cb_id: &str,
    user_id: i64,
    chat_id: i64,
    message_id: i64,
    data: &str,
) -> TgCallbackQuery {
    TgCallbackQuery {
        id: cb_id.to_string(),
        from: TgUser {
            id: user_id,
            username: Some("tester".to_string()),
        },
        message: Some(TgMessage {
            message_id,
            chat: TgChat {
                id: chat_id,
                chat_type: "private".to_string(),
            },
            message_thread_id: None,
            media_group_id: None,
            from: None,
            text: None,
            caption: None,
            photo: None,
            document: None,
            voice: None,
        }),
        data: Some(data.to_string()),
    }
}

#[tokio::test]
async fn live_job_progress_http_endpoints_and_ring_buffer_updates() {
    let tmp = TempDir::new().unwrap();
    let (resolved, ws, db) = make_test_config(&tmp);
    let (backend, step_tx) = ControllableProgressBackend::new("mock_worker");

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_worker".to_string(), backend.clone());

    let runner = ProfileRunner::new(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        None,
    );

    let mut runners_map = HashMap::new();
    runners_map.insert("dev".to_string(), Arc::clone(&runner));
    let token_cfg = HttpTokenConfig {
        name: "test".to_string(),
        token_env: "TEST_HTTP_TOKEN".to_string(),
        profiles: vec!["dev".to_string()],
        targets: vec!["delegate".to_string()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let http_state = HttpState {
        config: Arc::clone(&resolved),
        db: db.clone(),
        runners: Arc::new(runners_map),
        allowed_hosts: vec!["127.0.0.1".to_string()],
        scoped_tokens: vec![(token_cfg, "http-test-secret".to_string())],
    };
    let router = build_router(http_state, 65_536);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    let client = reqwest::Client::new();

    // Submit a background job
    let accepted = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "dev".to_string(),
            prompt: "Run checks and summarize".to_string(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: Some(ws.clone()),
            backend_override: None,
            notify: false,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let job_id = accepted.job_id;
    backend.started_notify.notified().await;

    // Emit 14 tool calls (exceeding ring buffer size 12) + a secret-bearing command + partial assistant text
    for i in 0..12 {
        step_tx
            .send(ScriptStep::Tool(format!("running step-{i}")))
            .unwrap();
    }
    step_tx
        .send(ScriptStep::Tool(
            "running curl -H 'Authorization: Bearer leaked-token-999999'".to_string(),
        ))
        .unwrap();
    step_tx
        .send(ScriptStep::Tool("editing src/jobs.rs".to_string()))
        .unwrap();

    // Poll GET /jobs/{id} until current_activity reflects "editing src/jobs.rs"
    let deadline = Instant::now() + Duration::from_secs(4);
    let job_json = loop {
        let resp = client
            .get(format!("http://{addr}/jobs/{job_id}"))
            .header("Host", "127.0.0.1")
            .header("Authorization", "Bearer http-test-secret")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        if body["current_activity"].as_str() == Some("editing src/jobs.rs") {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for live current_activity; last body={body}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    };

    // Backward-compatible row fields + additive progress fields
    assert_eq!(job_json["job_id"], job_id);
    assert_eq!(job_json["status"], "running");
    assert_eq!(job_json["current_activity"], "editing src/jobs.rs");
    let events = job_json["recent_events"].as_array().unwrap();
    assert!(
        events.len() <= MAX_JOB_PROGRESS_EVENTS && events.len() >= 2,
        "expected bounded ring buffer <= 12, got {}",
        events.len()
    );
    let serialized_events = serde_json::to_string(events).unwrap();
    assert!(
        !serialized_events.contains("leaked-token-999999"),
        "secrets must be scrubbed from recent_events: {serialized_events}"
    );
    assert!(serialized_events.contains("[REDACTED]"));

    // Emit streaming assistant text and check GET /jobs list endpoint
    step_tx
        .send(ScriptStep::TextChunk(
            "All checks passed.\nPreparing final notes".to_string(),
        ))
        .unwrap();
    let deadline2 = Instant::now() + Duration::from_secs(4);
    let list_json = loop {
        let resp = client
            .get(format!("http://{addr}/jobs?profile=dev&limit=10"))
            .header("Host", "127.0.0.1")
            .header("Authorization", "Bearer http-test-secret")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        let first = &body["jobs"][0];
        if first["current_activity"].as_str() == Some("Preparing final notes") {
            break body;
        }
        assert!(
            Instant::now() < deadline2,
            "timed out waiting for assistant status line in GET /jobs; last body={body}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert_eq!(list_json["jobs"][0]["job_id"], job_id);
    assert!(list_json["jobs"][0]["recent_events"].is_array());

    // Finish the worker and confirm GET /jobs/{id} transitions cleanly to terminal
    step_tx
        .send(ScriptStep::Finish("Done!".to_string()))
        .unwrap();
    let deadline3 = Instant::now() + Duration::from_secs(4);
    loop {
        let resp = client
            .get(format!("http://{addr}/jobs/{job_id}"))
            .header("Host", "127.0.0.1")
            .header("Authorization", "Bearer http-test-secret")
            .send()
            .await
            .unwrap();
        let body: Value = resp.json().await.unwrap();
        if body["status"] == "completed" {
            assert!(body["current_activity"].is_null());
            assert_eq!(body["recent_events"].as_array().unwrap().len(), 0);
            break;
        }
        assert!(Instant::now() < deadline3, "job did not finish: {body}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    srv.abort();
}

#[tokio::test]
async fn telegram_jobs_card_peek_refresh_back_and_cancel_callbacks() {
    let tmp = TempDir::new().unwrap();
    let (resolved, ws, db) = make_test_config(&tmp);
    let tg_srv = MockTgServer::start().await;
    let (backend, step_tx) = ControllableProgressBackend::new("mock_worker");

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_worker".to_string(), backend.clone());

    let runner = ProfileRunner::new(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg_srv.client)),
    );

    // Seed one completed job in SQLite so Recent jobs section renders below Active jobs.
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-done1234".to_string(),
        profile_name: "dev".to_string(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_worker".to_string(),
        workspace: ws.display().to_string(),
        prompt_preview: "Previous completed audit".to_string(),
        status: "completed".to_string(),
        result_path: None,
        result_preview: Some("OK".to_string()),
        delivered_to_chat: true,
        injected_to_context: false,
        created_at: unix_now() - 120,
        started_at: Some(unix_now() - 119),
        finished_at: Some(unix_now() - 105),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // Start an active job and emit tool + partial text progress (including a secret to verify scrubbing)
    let accepted = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "dev".to_string(),
            prompt: "Run cargo test and verify release".to_string(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: Some(ws.clone()),
            backend_override: None,
            notify: false,
            origin: "telegram".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let job_id = accepted.job_id;
    backend.started_notify.notified().await;

    step_tx
        .send(ScriptStep::Tool("running cargo test".to_string()))
        .unwrap();
    step_tx
        .send(ScriptStep::Tool(
            "running curl -H Bearer top-secret-xyz-12345".to_string(),
        ))
        .unwrap();
    step_tx
        .send(ScriptStep::TextChunk(
            "Compiling test suite...\nDrafting report with api_key=supersecret999".to_string(),
        ))
        .unwrap();

    // Wait for progress watcher to observe the assistant status line
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        if let Some(p) = runner.jobs.get_job_live_progress(&job_id).await {
            if p.output_tail.is_some() {
                break;
            }
        }
        assert!(Instant::now() < deadline, "timed out waiting for live progress");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // 1. `/jobs` renders mobile-friendly live card with Peek, Cancel, and Refresh buttons
    runner
        .handle_telegram_message(make_tg_msg(123456789, 123456789, 10, "/jobs"))
        .await;
    let sent = tg_srv.capture.sent.lock().await.clone();
    assert_eq!(sent.len(), 1);
    let card = &sent[0];
    assert_eq!(card["parse_mode"], "HTML");
    let card_text = card["text"].as_str().unwrap();
    assert!(card_text.contains("Active jobs (1)"));
    assert!(card_text.contains(&job_id));
    assert!(card_text.contains("Recent jobs"));
    assert!(card_text.contains("job-done1234"));
    assert!(!card_text.contains("supersecret999"));

    let kb = card["reply_markup"]["inline_keyboard"].as_array().unwrap();
    assert_eq!(kb.len(), 2); // 1 active job row + 1 Refresh row
    let peek_cb = kb[0][0]["callback_data"].as_str().unwrap().to_string();
    let cancel_cb = kb[0][1]["callback_data"].as_str().unwrap().to_string();
    let refresh_cb = kb[1][0]["callback_data"].as_str().unwrap().to_string();
    assert_eq!(peek_cb, format!("job:peek:{job_id}"));
    assert_eq!(cancel_cb, format!("job:cancel:{job_id}"));
    assert_eq!(refresh_cb, "job:refresh");
    for cb in [&peek_cb, &cancel_cb, &refresh_cb] {
        assert!(cb.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    }

    // 2. Tap `[🔍 Peek <short>]` -> edits card in place with prompt preview, backend, events, scrubbed tail
    runner
        .handle_callback_query(1, make_tg_cb("cb-peek", 123456789, 123456789, 201, &peek_cb))
        .await;
    let edits = tg_srv.capture.edited.lock().await.clone();
    assert_eq!(edits.len(), 1);
    let peek_text = edits[0]["text"].as_str().unwrap();
    assert!(peek_text.contains(&job_id));
    assert!(peek_text.contains("mock_worker"));
    assert!(peek_text.contains("Run cargo test and verify release"));
    assert!(peek_text.contains("Recent progress"));
    assert!(peek_text.contains("running cargo test"));
    assert!(peek_text.contains("Output tail"));
    assert!(!peek_text.contains("top-secret-xyz-12345"));
    assert!(!peek_text.contains("supersecret999"));
    assert!(peek_text.contains("[REDACTED]"));

    let peek_kb = edits[0]["reply_markup"]["inline_keyboard"]
        .as_array()
        .unwrap();
    assert_eq!(peek_kb.len(), 1);
    assert_eq!(peek_kb[0][0]["callback_data"], "job:back");
    assert_eq!(peek_kb[0][1]["callback_data"], peek_cb);
    assert_eq!(peek_kb[0][2]["callback_data"], cancel_cb);

    // 3. Tap `[⬅ Back]` -> edits back to main `/jobs` list
    runner
        .handle_callback_query(2, make_tg_cb("cb-back", 123456789, 123456789, 201, "job:back"))
        .await;
    let edits2 = tg_srv.capture.edited.lock().await.clone();
    assert_eq!(edits2.len(), 2);
    assert!(edits2[1]["text"].as_str().unwrap().contains("Active jobs (1)"));

    // 4. Emit a new tool event and tap `[🔄 Refresh]` -> edits card in place with new activity
    step_tx
        .send(ScriptStep::Tool("editing src/telegram.rs".to_string()))
        .unwrap();
    let deadline_tool = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(p) = runner.jobs.get_job_live_progress(&job_id).await {
            if p.current_activity.as_deref() == Some("editing src/telegram.rs") {
                break;
            }
        }
        assert!(Instant::now() < deadline_tool);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    runner
        .handle_callback_query(
            3,
            make_tg_cb("cb-refresh", 123456789, 123456789, 201, "job:refresh"),
        )
        .await;
    let edits3 = tg_srv.capture.edited.lock().await.clone();
    assert_eq!(edits3.len(), 3);
    assert!(edits3[2]["text"]
        .as_str()
        .unwrap()
        .contains("editing src/telegram.rs"));

    // 5. Tap `[✖ Cancel <short>]` -> cancels worker and refreshes card in place
    runner
        .handle_callback_query(
            4,
            make_tg_cb("cb-cancel", 123456789, 123456789, 201, &cancel_cb),
        )
        .await;
    assert!(backend.cancelled_flag.load(Ordering::SeqCst));
    let cancel_deadline = Instant::now() + Duration::from_secs(4);
    loop {
        let row = db.get_background_job(job_id.clone()).await.unwrap().unwrap();
        if row.status == "cancelled" {
            break;
        }
        assert!(
            Instant::now() < cancel_deadline,
            "job did not transition to cancelled (got {})",
            row.status
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let edits4 = tg_srv.capture.edited.lock().await.clone();
    assert_eq!(edits4.len(), 4);
    assert!(tg_srv.capture.callbacks.lock().await.len() >= 4);

    tg_srv.handle.abort();
}

#[tokio::test]
async fn telegram_jobs_callbacks_enforce_auth_and_chat_scoping() {
    let tmp = TempDir::new().unwrap();
    let (resolved, ws, db) = make_test_config_with_users(&tmp, &[123456789, 222222]);
    let tg_srv = MockTgServer::start().await;
    let (backend, step_tx) = ControllableProgressBackend::new("mock_worker");

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_worker".to_string(), backend.clone());

    let runner = ProfileRunner::new(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg_srv.client)),
    );

    let accepted = runner
        .jobs
        .submit(DelegateRequest {
            profile_name: "dev".to_string(),
            prompt: "Confidential worker task".to_string(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: Some(ws.clone()),
            backend_override: None,
            notify: false,
            origin: "telegram".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let job_id = accepted.job_id;
    backend.started_notify.notified().await;

    // 1. Unauthorized user tapping peek/cancel/refresh is dropped silently (0 answers, 0 edits, not cancelled)
    for (uid, data) in [
        (10, format!("job:peek:{job_id}")),
        (11, format!("job:cancel:{job_id}")),
        (12, "job:refresh".to_string()),
    ] {
        runner
            .handle_callback_query(uid, make_tg_cb("cb-unauth", 999999, 123456789, 201, &data))
            .await;
    }
    assert!(tg_srv.capture.callbacks.lock().await.is_empty());
    assert!(tg_srv.capture.edited.lock().await.is_empty());
    assert!(!backend.cancelled_flag.load(Ordering::SeqCst));

    // 2. Second allowlisted user in a DIFFERENT chat (222222) cannot peek or cancel chat 123456789's job
    runner
        .handle_callback_query(
            20,
            make_tg_cb(
                "cb-other-peek",
                222222,
                222222,
                301,
                &format!("job:peek:{job_id}"),
            ),
        )
        .await;
    runner
        .handle_callback_query(
            21,
            make_tg_cb(
                "cb-other-cancel",
                222222,
                222222,
                301,
                &format!("job:cancel:{job_id}"),
            ),
        )
        .await;
    assert!(
        tg_srv.capture.edited.lock().await.is_empty(),
        "cross-chat peek/cancel must never edit message or leak job details"
    );
    assert!(
        !backend.cancelled_flag.load(Ordering::SeqCst),
        "cross-chat cancel must never cancel another chat's job"
    );
    let cbs = tg_srv.capture.callbacks.lock().await.clone();
    assert_eq!(cbs.len(), 2);
    assert_eq!(cbs[0]["text"], "Job not found");
    assert_eq!(cbs[1]["text"], "Job not found");

    // Cleanly finish job so test exits cleanly
    step_tx.send(ScriptStep::Finish("ok".to_string())).unwrap();
    tg_srv.handle.abort();
}
