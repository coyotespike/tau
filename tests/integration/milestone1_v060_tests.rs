//! Integration tests for Milestone 1 (`tau v0.6.0`):
//! - Inbound burst batching (idle debounce coalescing + slash-command bypass)
//! - Interactive transient outage retry countdown + `/cancel` abort
//! - Kanban in-place transient retry with claim-lease verification (and abort on lost lease)
//! - Empty-output-after-tools (`tool_calls > 0`) warm-session summary nudge in `JobManager`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;

use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink, TurnView,
};
use tau::board::{BoardStore, CreateTaskInput};
use tau::config::{KanbanConfig, KanbanMode, ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::jobs::{DelegateRequest, JobManager};
use tau::kanban::KanbanDispatcher;
use tau::retry::RetryLadder;
use tau::session::{InboundBatchSettings, ProfileRunner};
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

struct MockTgServer {
    client: Arc<TelegramClient>,
    sent_texts: Arc<Mutex<Vec<String>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTgServer {
    async fn start() -> Self {
        let sent_texts = Arc::new(Mutex::new(Vec::<String>::new()));
        let s1 = Arc::clone(&sent_texts);
        let s2 = Arc::clone(&sent_texts);
        let msg_seq = Arc::new(AtomicUsize::new(100));
        let m1 = Arc::clone(&msg_seq);

        let app = Router::new()
            .route(
                "/botMOCK_TOKEN/sendMessage",
                post(move |Json(body): Json<Value>| {
                    let s1 = Arc::clone(&s1);
                    let m1 = Arc::clone(&m1);
                    async move {
                        let txt = body["text"].as_str().unwrap_or("").to_string();
                        s1.lock().unwrap().push(txt);
                        let mid = m1.fetch_add(1, Ordering::SeqCst) as i64;
                        Json(json!({
                            "ok": true,
                            "result": {
                                "message_id": mid,
                                "chat": { "id": 10001, "type": "private" }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/botMOCK_TOKEN/editMessageText",
                post(move |Json(body): Json<Value>| {
                    let s2 = Arc::clone(&s2);
                    async move {
                        let txt = body["text"].as_str().unwrap_or("").to_string();
                        s2.lock().unwrap().push(txt);
                        Json(json!({ "ok": true, "result": true }))
                    }
                }),
            )
            .route(
                "/botMOCK_TOKEN/sendChatAction",
                post(|| async { Json(json!({ "ok": true, "result": true })) }),
            )
            .route(
                "/botMOCK_TOKEN/setMessageReaction",
                post(|| async { Json(json!({ "ok": true, "result": true })) }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = Arc::new(
            TelegramClient::with_base_url(
                "mockbot".into(),
                "MOCK_TOKEN".into(),
                format!("http://{addr}"),
            )
            .unwrap(),
        );
        Self {
            client,
            sent_texts,
            handle,
        }
    }

    async fn wait_for_text(&self, needle: &str, timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(found) = self
                .sent_texts
                .lock()
                .unwrap()
                .iter()
                .find(|t| t.contains(needle))
                .cloned()
            {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let all = self.sent_texts.lock().unwrap().clone();
        panic!("timed out waiting for Telegram text containing {needle:?}; saw: {all:?}");
    }
}

fn make_tg_msg(chat_id: i64, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 10001,
            username: Some("tester".into()),
        }),
        chat: TgChat {
            id: chat_id,
            chat_type: "private".into(),
        },
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn build_resolved_config(db_path: &Path, ws_path: &Path) -> Arc<ResolvedConfig> {
    let toml_str = format!(
        r#"
[hub]
name = "m1-test-hub"
state_db = "{db}"
timezone = "UTC"

[security]
allowed_telegram_user_ids = [10001]

[backends.mock]
kind = "acp"
command = "/bin/echo"
allowed_origins = ["telegram", "trigger", "delegate", "kanban"]

[profiles.main]
workspace = "{ws}"
primary_backend = "mock"
turn_timeout_secs = 30
approval_policy = "auto_sandbox"
job_completion = "direct"

[profiles.main.telegram]
token_env = "UNUSED_TEST_TOKEN"
stream_edits = false
ack_reaction = "off"
default_chat_id = 10001
"#,
        db = db_path.display(),
        ws = ws_path.display()
    );
    let raw: TauConfig = toml::from_str(&toml_str).unwrap();
    Arc::new(ResolvedConfig::from_raw(raw).unwrap())
}

enum ScriptStep {
    Reply(String),
    TransientFatal(String),
    EmptyAfterTool,
}

struct ScriptedBackend {
    id: String,
    steps: Mutex<Vec<ScriptStep>>,
    prompts_seen: Arc<Mutex<Vec<String>>>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedBackend {
    fn new(
        id: &str,
        mut steps: Vec<ScriptStep>,
    ) -> (Arc<Self>, Arc<Mutex<Vec<String>>>, Arc<AtomicUsize>) {
        steps.reverse();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Self {
                id: id.to_string(),
                steps: Mutex::new(steps),
                prompts_seen: Arc::clone(&prompts),
                calls: Arc::clone(&calls),
            }),
            prompts,
            calls,
        )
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
        _overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        Ok(SessionHandle {
            backend_id: self.id.clone(),
            profile_name: profile_name.to_string(),
            process_key: profile_name.to_string(),
            vendor_session_id: resume_id
                .map(str::to_string)
                .unwrap_or_else(|| format!("sess-{}", uuid::Uuid::new_v4().simple())),
            workspace: workspace.to_path_buf(),
            resumed: resume_id.is_some(),
            process_epoch: 1,
        })
    }

    async fn prompt(
        &self,
        _session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.prompts_seen.lock().unwrap().push(input.text);
        let step = self.steps.lock().unwrap().pop();
        match step {
            Some(ScriptStep::Reply(text)) => {
                let _ = sink.view_tx.send(TurnView {
                    text: text.clone(),
                    active_tool: None,
                    ..TurnView::default()
                });
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    stop_reason: StopReason::EndTurn,
                    final_text: text,
                    usage: None,
                });
            }
            Some(ScriptStep::TransientFatal(msg)) => {
                let _ = sink
                    .control_tx
                    .send(ControlEvent::FatalError { message: msg });
            }
            Some(ScriptStep::EmptyAfterTool) => {
                let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    stop_reason: StopReason::EndTurn,
                    final_text: String::new(),
                    usage: None,
                });
            }
            None => {
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    stop_reason: StopReason::EndTurn,
                    final_text: "DEFAULT_OK".into(),
                    usage: None,
                });
            }
        }
        Ok(())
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

#[tokio::test]
async fn inbound_burst_batching_merges_idle_burst_and_bypasses_slash_commands() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let cfg = build_resolved_config(&dir.path().join("tau.sqlite"), &ws);
    let tg = MockTgServer::start().await;

    let (backend, prompts, calls) =
        ScriptedBackend::new("mock", vec![ScriptStep::Reply("MERGED_REPLY_OK".into())]);
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock".into(), backend);

    let runner = ProfileRunner::new(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        cfg,
        db,
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
    );
    runner.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 150,
        max_wait_ms: 600,
        media_grace_ms: 250,
        max_messages: 12,
        max_chars: 50_000,
    });

    // 1. Slash command bypasses burst batching immediately
    let t_cmd = Instant::now();
    runner
        .handle_telegram_message(make_tg_msg(10001, 1, "/help"))
        .await;
    tg.wait_for_text("/status", Duration::from_secs(2)).await;
    assert!(
        t_cmd.elapsed() < Duration::from_secs(1),
        "slash command must bypass burst batching immediately"
    );

    // 2. Three rapid messages to idle chat coalesce into ONE single turn with ZERO `Queued` card
    runner
        .handle_telegram_message(make_tg_msg(10001, 2, "Part one"))
        .await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    runner
        .handle_telegram_message(make_tg_msg(10001, 3, "Part two"))
        .await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    runner
        .handle_telegram_message(make_tg_msg(10001, 4, "Part three"))
        .await;

    tg.wait_for_text("MERGED_REPLY_OK", Duration::from_secs(5))
        .await;

    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "burst of 3 messages must trigger exactly 1 backend turn"
    );
    let seen = prompts.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].contains("Part one"));
    assert!(seen[0].contains("Part two"));
    assert!(seen[0].contains("Part three"));

    let all_tg = tg.sent_texts.lock().unwrap();
    assert!(
        !all_tg.iter().any(|t| t.contains("Queued")),
        "idle burst batching must not spam Queued notices; saw: {all_tg:?}"
    );

    tg.handle.abort();
}

#[tokio::test]
async fn interactive_transient_outage_retries_with_countdown_and_cancel_aborts() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let cfg = build_resolved_config(&dir.path().join("tau.sqlite"), &ws);
    let tg = MockTgServer::start().await;

    // Part A: transient 503 followed by success -> recovers automatically after countdown
    let (backend, _prompts, calls) = ScriptedBackend::new(
        "mock",
        vec![
            ScriptStep::TransientFatal("HTTP 503 Service Unavailable: upstream overloaded".into()),
            ScriptStep::Reply("RECOVERED_AFTER_503".into()),
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock".into(), backend);

    let runner = ProfileRunner::new(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
    );
    runner.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 0,
        ..InboundBatchSettings::default()
    });
    runner.set_retry_ladder(RetryLadder::from_millis(vec![25, 50], 120));

    runner
        .handle_telegram_message(make_tg_msg(10001, 10, "Please check status"))
        .await;

    tg.wait_for_text("RECOVERED_AFTER_503", Duration::from_secs(5))
        .await;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(
        tg.sent_texts
            .lock()
            .unwrap()
            .iter()
            .any(|t| t.contains("retrying in")),
        "expected retry countdown notice before recovery"
    );

    // Part B: `/cancel` during a long countdown aborts immediately without a 2nd attempt
    let (backend_c, _, calls_c) = ScriptedBackend::new(
        "mock",
        vec![
            ScriptStep::TransientFatal("HTTP 503 Service Unavailable".into()),
            ScriptStep::Reply("SHOULD_NOT_RUN".into()),
        ],
    );
    let mut backends_c: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends_c.insert("mock".into(), backend_c);
    let tg_c = MockTgServer::start().await;
    let runner_c = ProfileRunner::new(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        cfg,
        db,
        Arc::new(backends_c),
        Some(Arc::clone(&tg_c.client)),
    );
    runner_c.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 0,
        ..InboundBatchSettings::default()
    });
    runner_c.set_retry_ladder(RetryLadder::from_secs(&[30], 120));

    let t0 = Instant::now();
    runner_c
        .handle_telegram_message(make_tg_msg(10001, 20, "Trigger countdown"))
        .await;
    tg_c.wait_for_text("retrying in 30s", Duration::from_secs(3))
        .await;
    runner_c
        .handle_telegram_message(make_tg_msg(10001, 21, "/cancel"))
        .await;
    tg_c.wait_for_text("Turn cancelled", Duration::from_secs(3))
        .await;
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "/cancel must abort retry countdown immediately"
    );
    assert_eq!(calls_c.load(Ordering::SeqCst), 1);

    tg.handle.abort();
    tg_c.handle.abort();
}

#[tokio::test]
async fn kanban_in_place_retry_succeeds_with_valid_lease_and_aborts_on_lost_lease() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let board_path = dir.path().join("board.sqlite");
    let store = Arc::new(BoardStore::open(&board_path).unwrap());
    let cfg = build_resolved_config(&dir.path().join("tau.sqlite"), &ws);

    let card_a = store
        .create(CreateTaskInput {
            title: "Transient retry card".into(),
            status: Some("ready".into()),
            assignee: "main".into(),
            ..Default::default()
        })
        .unwrap();

    struct FailingOnceBackend {
        calls: Arc<AtomicUsize>,
        store: Arc<BoardStore>,
        card_id: String,
        expire_lease_after_first: bool,
        board_path: std::path::PathBuf,
    }

    #[async_trait]
    impl AgentBackend for FailingOnceBackend {
        fn id(&self) -> &str {
            "mock"
        }
        async fn open_session(
            &self,
            profile_name: &str,
            workspace: &Path,
            _resume_id: Option<&str>,
            _overrides: &SessionOverrides,
            _env: &BTreeMap<String, String>,
        ) -> Result<SessionHandle> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                if self.expire_lease_after_first {
                    let conn = rusqlite::Connection::open(&self.board_path).unwrap();
                    conn.execute(
                        "UPDATE tasks SET claim_expires_at = 1 WHERE id = ?1",
                        rusqlite::params![self.card_id],
                    )
                    .unwrap();
                }
                anyhow::bail!("HTTP 503 Service Unavailable: temporary upstream outage");
            }
            Ok(SessionHandle {
                backend_id: "mock".into(),
                profile_name: profile_name.to_string(),
                process_key: profile_name.to_string(),
                vendor_session_id: "kb-sess-2".into(),
                workspace: workspace.to_path_buf(),
                resumed: false,
                process_epoch: 1,
            })
        }
        async fn prompt(
            &self,
            _session: &SessionHandle,
            _input: PromptInput,
            sink: TurnSink,
        ) -> Result<()> {
            self.store
                .complete(&self.card_id, Some("ok"), Some("done"), "worker")
                .unwrap();
            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                stop_reason: StopReason::EndTurn,
                final_text: "done".into(),
                usage: None,
            });
            Ok(())
        }
        async fn respond_permission(
            &self,
            _s: &SessionHandle,
            _epoch: u64,
            _r: &RequestId,
            _d: PermissionDecision,
        ) -> Result<()> {
            Ok(())
        }
        async fn cancel(&self, _s: &SessionHandle) -> Result<bool> {
            Ok(true)
        }
        async fn set_config_option(
            &self,
            _s: &SessionHandle,
            _k: &str,
            _v: &str,
        ) -> Result<()> {
            Ok(())
        }
        async fn reap_idle(&self, _ttl: u64) -> usize {
            0
        }
        async fn shutdown(&self) {}
    }

    let calls_a = Arc::new(AtomicUsize::new(0));
    let mut backends_a: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends_a.insert(
        "mock".into(),
        Arc::new(FailingOnceBackend {
            calls: Arc::clone(&calls_a),
            store: Arc::clone(&store),
            card_id: card_a.id.clone(),
            expire_lease_after_first: false,
            board_path: board_path.clone(),
        }),
    );
    let runner_a = ProfileRunner::new(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends_a),
        None,
    );
    let mut runners_a = HashMap::new();
    runners_a.insert("main".into(), runner_a);

    let kb_cfg = KanbanConfig {
        mode: KanbanMode::Live,
        board_db: Some(board_path.display().to_string()),
        board_cli: None,
        worker_id_prefix: "test-kb".into(),
        poll_interval_secs: 60,
        max_concurrent_workers: 2,
        claim_lease_secs: 300,
        owner_label: "from-owner".into(),
        quarantine_label: "needs-approval".into(),
        assignee_map: BTreeMap::new(),
        default_profile: Some("main".into()),
        ignore_assignees: vec![],
        notify_on_complete: false,
        notify_transitions: false,
    };

    let dispatcher_a = KanbanDispatcher::with_native_store(
        kb_cfg.clone(),
        Arc::clone(&store),
        db.clone(),
        Arc::new(runners_a),
    )
    .with_retry_ladder(RetryLadder::from_millis(vec![20, 40], 120));

    let summary_a = dispatcher_a.tick_once().await.unwrap();
    assert_eq!(summary_a.dispatched, 1);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if store.show(&card_a.id).unwrap().status == "done" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(store.show(&card_a.id).unwrap().status, "done");
    assert_eq!(
        calls_a.load(Ordering::SeqCst),
        2,
        "valid lease must retry in place once and succeed"
    );

    // Case B: lease expires during backoff -> MUST abort retry (only 1 attempt, no duplicate!)
    let card_b = store
        .create(CreateTaskInput {
            title: "Expired lease card".into(),
            status: Some("ready".into()),
            assignee: "main".into(),
            ..Default::default()
        })
        .unwrap();
    let calls_b = Arc::new(AtomicUsize::new(0));
    let mut backends_b: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends_b.insert(
        "mock".into(),
        Arc::new(FailingOnceBackend {
            calls: Arc::clone(&calls_b),
            store: Arc::clone(&store),
            card_id: card_b.id.clone(),
            expire_lease_after_first: true,
            board_path: board_path.clone(),
        }),
    );
    let runner_b = ProfileRunner::new(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends_b),
        None,
    );
    let mut runners_b = HashMap::new();
    runners_b.insert("main".into(), runner_b);

    let dispatcher_b = KanbanDispatcher::with_native_store(
        kb_cfg,
        Arc::clone(&store),
        db,
        Arc::new(runners_b),
    )
    .with_retry_ladder(RetryLadder::from_millis(vec![30, 60], 120));

    let summary_b = dispatcher_b.tick_once().await.unwrap();
    assert_eq!(summary_b.dispatched, 1);

    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(
        calls_b.load(Ordering::SeqCst),
        1,
        "expired claim lease MUST abort in-place retry without executing a second attempt"
    );
}

#[tokio::test]
async fn worker_empty_output_after_tools_sends_one_shot_warm_summary_nudge() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let cfg = build_resolved_config(&dir.path().join("tau.sqlite"), &ws);
    let tg = MockTgServer::start().await;

    // Turn 1: executes a tool (`tool_calls = 1`) then returns empty text.
    // Turn 2 (warm nudge): emits final summary text -> job completes cleanly!
    let (backend, prompts, calls) = ScriptedBackend::new(
        "mock",
        vec![
            ScriptStep::EmptyAfterTool,
            ScriptStep::Reply("Completed tool check and verified Cargo.toml.".into()),
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock".into(), backend);

    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        cfg.raw.profiles["main"].clone(),
        cfg,
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let accepted = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            chat_id: 10001,
            thread_id: None,
            prompt: "Inspect Cargo.toml and report.".into(),
            attachments: Vec::new(),
            backend_override: None,
            workspace: None,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(2),
            retry_of: None,
            notify: true,
            ..Default::default()
        })
        .await
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let row = loop {
        let r = db
            .get_background_job(accepted.job_id.clone())
            .await
            .unwrap()
            .unwrap();
        if r.status == "completed" || r.status == "failed" {
            break r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for job");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };

    assert_eq!(row.status, "completed");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    {
        let seen = prompts.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(
            seen[1].contains("without outputting a final text summary"),
            "expected warm summary nudge on turn 2, got: {:?}",
            seen[1]
        );
    }
    tg.wait_for_text(
        "Completed tool check and verified Cargo.toml.",
        Duration::from_secs(3),
    )
    .await;

    tg.handle.abort();
}
