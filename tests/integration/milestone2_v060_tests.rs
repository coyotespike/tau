//! Integration tests for Milestone 2 (`tau v0.6.0`):
//! 1. Typed `InterruptCause`, tool-boundary soft steer (ACP-valid permission rejection + tool settle
//!    + same warm session), and `followup` vs `steer` queue modes.
//! 2. Parallel `--cohort` barrier (single combined orchestrator wake-up, early blocker/timeout flush)
//!    and async `tau peer delegate` tracking in `background_jobs` (poller + restart survival).
//! 3. `tau job continue` (CLI/HTTP/`JobManager::continue_job` resuming saved `vendor_session_id`),
//!    `.tau-jobs/<id>.tail` + git/workspace forensics, and safe boot auto-resume (warm session or
//!    `tool_calls == 0` capped at 2; NEVER blind cold-replay side-effecting workers).
//! 4. Kanban transition notifier (`task_events` cursor + `task_subscriptions` -> `outbox.rs`,
//!    deduplicated) and `--verify` execution proofs in `task_proofs`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Notify;

use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PermissionOption, PromptInput, RequestId,
    SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView,
};
use tau::board::{BoardStore, CreateTaskInput};
use tau::config::{
    BackendConfig, HttpTokenConfig, KanbanConfig, KanbanMode, QueueMode, ResolvedConfig, TauConfig,
};
use tau::db::{unix_now, BackgroundJobRow, Db};
use tau::http::{build_router, HttpState};
use tau::jobs::{
    capture_workspace_forensics, evaluate_boot_auto_resume, evaluate_boot_auto_resume_for_backend,
    format_jobs_telegram, render_jobs_card_telegram, write_job_tail_file, BootAutoResumeDecision,
    ContinueError, ContinueJobRequest, DelegateRequest, JobManager, PeerDelegateTrackRequest,
    ReconcileOutcome,
};
use tau::kanban::KanbanDispatcher;
use tau::session::{ChatTarget, InboundBatchSettings, InterruptCause, ProfileRunner};
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

struct MockTgServer {
    client: Arc<TelegramClient>,
    sent_messages: Arc<Mutex<Vec<Value>>>,
    edited_messages: Arc<Mutex<Vec<Value>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTgServer {
    async fn start() -> Self {
        let sent_messages = Arc::new(Mutex::new(Vec::<Value>::new()));
        let edited_messages = Arc::new(Mutex::new(Vec::<Value>::new()));
        let s1 = Arc::clone(&sent_messages);
        let e1 = Arc::clone(&edited_messages);
        let msg_seq = Arc::new(AtomicUsize::new(100));
        let m1 = Arc::clone(&msg_seq);

        let app = Router::new()
            .route(
                "/botMOCK_TOKEN/sendMessage",
                post(move |Json(body): Json<Value>| {
                    let s1 = Arc::clone(&s1);
                    let m1 = Arc::clone(&m1);
                    async move {
                        s1.lock().unwrap().push(body);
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
                    let e1 = Arc::clone(&e1);
                    async move {
                        e1.lock().unwrap().push(body);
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
            )
            .route(
                "/botMOCK_TOKEN/answerCallbackQuery",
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
            sent_messages,
            edited_messages,
            handle,
        }
    }

    fn all_texts(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .sent_messages
            .lock()
            .unwrap()
            .iter()
            .filter_map(|v| v["text"].as_str().map(ToString::to_string))
            .collect();
        out.extend(
            self.edited_messages
                .lock()
                .unwrap()
                .iter()
                .filter_map(|v| v["text"].as_str().map(ToString::to_string)),
        );
        out
    }

    async fn wait_for_text(&self, needle: &str, timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(found) = self
                .all_texts()
                .into_iter()
                .find(|t| t.contains(needle))
            {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "timed out waiting for Telegram text containing '{needle}'; saw: {:?}",
            self.all_texts()
        );
    }
}

impl Drop for MockTgServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn make_tg_msg(chat_id: i64, msg_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id: msg_id,
        chat: TgChat {
            id: chat_id,
            chat_type: "private".to_string(),
        },
        from: Some(TgUser {
            id: chat_id,
            username: Some("tester".to_string()),
        }),
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
        media_group_id: None,
        message_thread_id: None,
    }
}

fn build_resolved_config(
    tmp: &TempDir,
    ws: &Path,
    extra_toml: &str,
) -> (Arc<ResolvedConfig>, Db) {
    let state_db = tmp.path().join("tau.sqlite");
    let toml_str = format!(
        r#"
[hub]
name = "test-hub"
state_db = "{state_db}"
timezone = "UTC"
quiet_hours_start = "00:00"
quiet_hours_end = "00:00"
max_background_workers = 4

[security]
allowed_telegram_user_ids = [10001]

[backends.mock_acp]
kind = "acp"
command = "/usr/bin/true"
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]

[profiles.main]
enabled = true
workspace = "{ws}"
primary_backend = "mock_acp"
worker_backend = "mock_acp"
approval_policy = "telegram_interactive"
job_completion = "orchestrator"

[profiles.main.telegram]
token_env = "MOCK_TG_TOKEN"
default_chat_id = 10001
stream_edits = false
inbound_batch_coalesce_ms = 0

{extra_toml}
"#,
        state_db = state_db.display(),
        ws = ws.display()
    );
    let raw: TauConfig = toml::from_str(&toml_str).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();
    (resolved, db)
}

// ============================================================================
// 1. Typed InterruptCause, Tool-Boundary Soft Steer & Followup Queue Mode
// ============================================================================

#[test]
fn interrupt_cause_distinguishes_notices_and_permission_reasons() {
    assert_eq!(InterruptCause::UserSteer.perm_resolution_reason(), "steered_by_user");
    assert_eq!(InterruptCause::UserCancel.perm_resolution_reason(), "cancelled_by_user");
    assert_eq!(InterruptCause::LoopWatchdog.perm_resolution_reason(), "loop_watchdog");
    assert_eq!(InterruptCause::Timeout.perm_resolution_reason(), "timed_out");
    assert_eq!(InterruptCause::UpdateDrain.perm_resolution_reason(), "update_drain");
    assert_eq!(InterruptCause::Shutdown.perm_resolution_reason(), "shutdown");

    // Non-cancel causes must never blame `/cancel`!
    for cause in [
        InterruptCause::UserSteer,
        InterruptCause::LoopWatchdog,
        InterruptCause::Timeout,
        InterruptCause::UpdateDrain,
        InterruptCause::Shutdown,
    ] {
        assert!(!cause.cancel_notice().contains("/cancel"));
        assert!(!cause.perm_card_notice().contains("/cancel"));
    }
    assert!(InterruptCause::UserSteer.is_user_steer());
    assert!(InterruptCause::UserCancel.is_user_cancel());
}

/// Mock ACP backend for interactive soft-steer & queue-mode tests.
struct SoftSteerMockBackend {
    open_calls: AtomicUsize,
    session_counter: AtomicUsize,
    cancel_calls: AtomicUsize,
    prompt_calls: Mutex<Vec<(String, String)>>, // (vendor_session_id, prompt_text)
    permission_decisions: Mutex<Vec<PermissionDecision>>,
    cancel_notify: Arc<Notify>,
    turn1_started: Arc<Notify>,
    tool_settled_at: Mutex<Option<Instant>>,
    cancelled_at: Mutex<Option<Instant>>,
    mode: SoftSteerScenario,
}

#[derive(Clone, Copy)]
enum SoftSteerScenario {
    PendingPermission,
    ActiveToolSettle,
    SlowTurnNoTool,
}

#[async_trait]
impl AgentBackend for SoftSteerMockBackend {
    fn id(&self) -> &str {
        "mock_acp"
    }

    async fn open_session(
        &self,
        profile: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        self.open_calls.fetch_add(1, Ordering::SeqCst);
        let (sid, resumed) = match resume_id {
            Some(id) => (id.to_string(), true),
            None => {
                let n = self.session_counter.fetch_add(1, Ordering::SeqCst) + 1;
                (format!("warm-acp-sess-{n}"), false)
            }
        };
        Ok(SessionHandle {
            backend_id: "mock_acp".to_string(),
            profile_name: profile.to_string(),
            vendor_session_id: sid,
            process_key: overrides
                .process_key
                .clone()
                .unwrap_or_else(|| "main".to_string()),
            process_epoch: 1,
            workspace: workspace.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(&self, handle: &SessionHandle, input: PromptInput, sink: TurnSink) -> Result<()> {
        let turn_idx = {
            let mut calls = self.prompt_calls.lock().unwrap();
            calls.push((handle.vendor_session_id.clone(), input.text.clone()));
            calls.len()
        };

        if turn_idx == 1 {
            match self.mode {
                SoftSteerScenario::PendingPermission => {
                    let _ = sink.control_tx.send(ControlEvent::PermissionRequest {
                        request_id: RequestId::from_canonical_json("77").unwrap(),
                        process_epoch: handle.process_epoch,
                        tool_name: "run_command".to_string(),
                        tool_kind: "execute".to_string(),
                        title: "rm -rf /tmp/scratch".to_string(),
                        raw_input: json!({ "command": "rm -rf /tmp/scratch" }),
                        locations: Vec::new(),
                        options: vec![
                            PermissionOption {
                                option_id: "allow".to_string(),
                                name: "Allow once".to_string(),
                                kind: "allow_once".to_string(),
                            },
                            PermissionOption {
                                option_id: "reject".to_string(),
                                name: "Reject".to_string(),
                                kind: "reject_once".to_string(),
                            },
                        ],
                    });
                    self.turn1_started.notify_waiters();
                    self.cancel_notify.notified().await;
                    let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                        final_text: String::new(),
                        stop_reason: StopReason::Cancelled,
                        usage: None,
                    });
                }
                SoftSteerScenario::ActiveToolSettle => {
                    let _ = sink.view_tx.send(TurnView {
                        text: String::new(),
                        active_tool: Some("write_file src/demo.rs".to_string()),
                        updated_at: Some(Instant::now()),
                    });
                    self.turn1_started.notify_waiters();
                    tokio::time::sleep(Duration::from_millis(180)).await;
                    *self.tool_settled_at.lock().unwrap() = Some(Instant::now());
                    let _ = sink.view_tx.send(TurnView {
                        text: String::new(),
                        active_tool: None,
                        updated_at: Some(Instant::now()),
                    });
                    self.cancel_notify.notified().await;
                    let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                        final_text: String::new(),
                        stop_reason: StopReason::Cancelled,
                        usage: None,
                    });
                }
                SoftSteerScenario::SlowTurnNoTool => {
                    self.turn1_started.notify_waiters();
                    tokio::select! {
                        _ = self.cancel_notify.notified() => {
                            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                                final_text: String::new(),
                                stop_reason: StopReason::Cancelled,
                                usage: None,
                            });
                        }
                        _ = tokio::time::sleep(Duration::from_millis(250)) => {
                            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                                final_text: format!("TURN1_DONE:{}", input.text),
                                stop_reason: StopReason::EndTurn,
                                usage: None,
                            });
                        }
                    }
                }
            }
            return Ok(());
        }

        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: format!("REPLY_{turn_idx}:{}", input.text),
            stop_reason: StopReason::EndTurn,
            usage: None,
        });
        Ok(())
    }

    async fn respond_permission(
        &self,
        _handle: &SessionHandle,
        _process_epoch: u64,
        _request_id: &RequestId,
        decision: PermissionDecision,
    ) -> Result<()> {
        self.permission_decisions.lock().unwrap().push(decision);
        Ok(())
    }

    async fn cancel(&self, _handle: &SessionHandle) -> Result<bool> {
        self.cancel_calls.fetch_add(1, Ordering::SeqCst);
        *self.cancelled_at.lock().unwrap() = Some(Instant::now());
        self.cancel_notify.notify_waiters();
        Ok(true)
    }

    async fn set_config_option(
        &self,
        _handle: &SessionHandle,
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
async fn soft_steer_rejects_pending_permission_with_valid_acp_and_reuses_warm_session() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(SoftSteerMockBackend {
        open_calls: AtomicUsize::new(0),
        session_counter: AtomicUsize::new(0),
        cancel_calls: AtomicUsize::new(0),
        prompt_calls: Mutex::new(Vec::new()),
        permission_decisions: Mutex::new(Vec::new()),
        cancel_notify: Arc::new(Notify::new()),
        turn1_started: Arc::new(Notify::new()),
        tool_settled_at: Mutex::new(None),
        cancelled_at: Mutex::new(None),
        mode: SoftSteerScenario::PendingPermission,
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let runner = ProfileRunner::new(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db,
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
    );
    runner.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 0,
        ..Default::default()
    });

    // Turn 1 starts and posts an interactive permission prompt.
    runner
        .handle_telegram_message(make_tg_msg(10001, 1, "start risky task"))
        .await;
    backend.turn1_started.notified().await;
    // Wait briefly for the Telegram permission card to register in `active_turns`.
    tg.wait_for_text("rm -rf /tmp/scratch", Duration::from_secs(3))
        .await;

    // User sends `/steer` mid-turn!
    runner
        .handle_telegram_message(make_tg_msg(10001, 2, "/steer Switch to plan B"))
        .await;

    tg.wait_for_text("REPLY_2:Switch to plan B", Duration::from_secs(5))
        .await;

    // 1. Permission was rejected via ACP-valid `Selected { option_id: "reject" }` (no wire-invalid reason field).
    let decisions = backend.permission_decisions.lock().unwrap().clone();
    assert_eq!(decisions.len(), 1);
    assert!(matches!(
        &decisions[0],
        PermissionDecision::Selected { option_id } if option_id == "reject"
    ));

    // 2. Telegram permission card edited cleanly with steer notice, and NO spurious "🚫 Turn cancelled." post!
    let texts = tg.all_texts();
    assert!(
        texts.iter().any(|t| t.contains("Steered by user")),
        "expected permission card edit on steer; saw: {texts:?}"
    );
    assert!(
        !texts.iter().any(|t| t.contains("🚫 Turn cancelled.")),
        "soft steer must suppress redundant user-cancel message; saw: {texts:?}"
    );

    // 3. Steered prompt executed on the EXACT same warm ACP session (only 1 open_session call!).
    assert_eq!(backend.open_calls.load(Ordering::SeqCst), 1);
    let calls = backend.prompt_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, calls[1].0, "must reuse exact same warm vendor_session_id");
    assert_eq!(calls[1].1, "Switch to plan B");
}

#[tokio::test]
async fn soft_steer_waits_for_active_tool_boundary_before_cancelling_warm_session() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(SoftSteerMockBackend {
        open_calls: AtomicUsize::new(0),
        session_counter: AtomicUsize::new(0),
        cancel_calls: AtomicUsize::new(0),
        prompt_calls: Mutex::new(Vec::new()),
        permission_decisions: Mutex::new(Vec::new()),
        cancel_notify: Arc::new(Notify::new()),
        turn1_started: Arc::new(Notify::new()),
        tool_settled_at: Mutex::new(None),
        cancelled_at: Mutex::new(None),
        mode: SoftSteerScenario::ActiveToolSettle,
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let runner = ProfileRunner::new(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db,
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
    );
    runner.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 0,
        ..Default::default()
    });
    runner.set_steer_tool_settle_ms(1_500);

    runner
        .handle_telegram_message(make_tg_msg(10001, 10, "write file first"))
        .await;
    backend.turn1_started.notified().await;

    // Steer while `active_tool` is still executing (tool finishes at ~180ms).
    runner
        .handle_telegram_message(make_tg_msg(10001, 11, "/steer now check tests"))
        .await;

    tg.wait_for_text("REPLY_2:now check tests", Duration::from_secs(5))
        .await;

    let settled = backend.tool_settled_at.lock().unwrap().unwrap();
    let cancelled = backend.cancelled_at.lock().unwrap().unwrap();
    assert!(
        cancelled >= settled,
        "soft steer must wait for active tool boundary to settle before cancelling"
    );
    assert_eq!(backend.open_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn followup_queue_mode_runs_after_current_turn_and_steer_mode_interrupts() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(SoftSteerMockBackend {
        open_calls: AtomicUsize::new(0),
        session_counter: AtomicUsize::new(0),
        cancel_calls: AtomicUsize::new(0),
        prompt_calls: Mutex::new(Vec::new()),
        permission_decisions: Mutex::new(Vec::new()),
        cancel_notify: Arc::new(Notify::new()),
        turn1_started: Arc::new(Notify::new()),
        tool_settled_at: Mutex::new(None),
        cancelled_at: Mutex::new(None),
        mode: SoftSteerScenario::SlowTurnNoTool,
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let runner = ProfileRunner::new(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db,
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
    );
    runner.set_inbound_batch_settings(InboundBatchSettings {
        coalesce_ms: 0,
        ..Default::default()
    });
    let target = ChatTarget::new(10001, None);
    assert_eq!(runner.effective_queue_mode(target), QueueMode::Followup);

    // In default `followup` mode, msg #2 queues without cancelling msg #1!
    runner
        .handle_telegram_message(make_tg_msg(10001, 20, "first task"))
        .await;
    backend.turn1_started.notified().await;
    runner
        .handle_telegram_message(make_tg_msg(10001, 21, "second followup"))
        .await;

    tg.wait_for_text("TURN1_DONE:first task", Duration::from_secs(5))
        .await;
    tg.wait_for_text("REPLY_2:second followup", Duration::from_secs(5))
        .await;
    assert_eq!(
        backend.cancel_calls.load(Ordering::SeqCst),
        0,
        "followup queue mode must never interrupt the active turn"
    );

    // Switch queue mode via `/queue steer` and verify effective_queue_mode updates.
    runner
        .handle_telegram_message(make_tg_msg(10001, 22, "/queue steer"))
        .await;
    tg.wait_for_text("Queue mode set to <code>steer</code>", Duration::from_secs(3))
        .await;
    assert_eq!(runner.effective_queue_mode(target), QueueMode::Steer);

    // Switch back via `/queue followup`.
    runner
        .handle_telegram_message(make_tg_msg(10001, 23, "/queue followup"))
        .await;
    tg.wait_for_text(
        "Queue mode set to <code>followup</code>",
        Duration::from_secs(3),
    )
    .await;
    assert_eq!(runner.effective_queue_mode(target), QueueMode::Followup);
}

// ============================================================================
// 2. Parallel Cohort Barrier & Async Peer Tracking (P1-5)
// ============================================================================

struct GateWorkerBackend {
    gates: Mutex<HashMap<String, Arc<Notify>>>,
    results: Mutex<HashMap<String, String>>,
    orchestrator_prompts: Mutex<Vec<String>>,
    open_calls: Mutex<Vec<Option<String>>>,
    session_seq: AtomicUsize,
}

impl GateWorkerBackend {
    fn new() -> Self {
        Self {
            gates: Mutex::new(HashMap::new()),
            results: Mutex::new(HashMap::new()),
            orchestrator_prompts: Mutex::new(Vec::new()),
            open_calls: Mutex::new(Vec::new()),
            session_seq: AtomicUsize::new(0),
        }
    }

    fn add_gate(&self, token: &str, result_text: &str) -> Arc<Notify> {
        let n = Arc::new(Notify::new());
        self.gates.lock().unwrap().insert(token.to_string(), Arc::clone(&n));
        self.results
            .lock()
            .unwrap()
            .insert(token.to_string(), result_text.to_string());
        n
    }
}

#[async_trait]
impl AgentBackend for GateWorkerBackend {
    fn id(&self) -> &str {
        "mock_acp"
    }

    async fn open_session(
        &self,
        profile: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        self.open_calls
            .lock()
            .unwrap()
            .push(resume_id.map(ToString::to_string));
        let (sid, resumed) = match resume_id {
            Some(id) => (id.to_string(), true),
            None => {
                let n = self.session_seq.fetch_add(1, Ordering::SeqCst) + 1;
                (format!("vs-worker-{n}"), false)
            }
        };
        Ok(SessionHandle {
            backend_id: "mock_acp".to_string(),
            profile_name: profile.to_string(),
            vendor_session_id: sid,
            process_key: overrides
                .process_key
                .clone()
                .unwrap_or_else(|| "main".to_string()),
            process_epoch: 1,
            workspace: workspace.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(&self, handle: &SessionHandle, input: PromptInput, sink: TurnSink) -> Result<()> {
        // Distinguish worker turns (`process_key` contains `::job:`) from orchestrator synthetic turns.
        if !handle.process_key.contains("::job:") {
            self.orchestrator_prompts
                .lock()
                .unwrap()
                .push(input.text.clone());
            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                final_text: format!("ORCH_ACK:{}", input.text.lines().next().unwrap_or("")),
                stop_reason: StopReason::EndTurn,
                usage: None,
            });
            return Ok(());
        }

        let matched = {
            let gates = self.gates.lock().unwrap();
            gates
                .iter()
                .find(|(k, _)| input.text.contains(k.as_str()))
                .map(|(k, n)| (k.clone(), Arc::clone(n)))
        };
        if let Some((key, gate)) = matched {
            gate.notified().await;
            let text = self
                .results
                .lock()
                .unwrap()
                .get(&key)
                .cloned()
                .unwrap_or_else(|| format!("DONE:{key}"));
            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                final_text: text,
                stop_reason: StopReason::EndTurn,
                usage: None,
            });
            return Ok(());
        }

        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: format!("WORKER_DONE:{}:{}", handle.vendor_session_id, input.text),
            stop_reason: StopReason::EndTurn,
            usage: None,
        });
        Ok(())
    }

    async fn respond_permission(
        &self,
        _handle: &SessionHandle,
        _process_epoch: u64,
        _request_id: &RequestId,
        _decision: PermissionDecision,
    ) -> Result<()> {
        Ok(())
    }

    async fn cancel(&self, _handle: &SessionHandle) -> Result<bool> {
        Ok(true)
    }

    async fn set_config_option(
        &self,
        _handle: &SessionHandle,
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
async fn cohort_barrier_emits_one_combined_orchestrator_wakeup_for_parallel_jobs() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(GateWorkerBackend::new());
    let g1 = backend.add_gate("TASK_A", "RESULT_ALPHA");
    let g2 = backend.add_gate("TASK_B", "RESULT_BETA");
    let g3 = backend.add_gate("TASK_C", "RESULT_GAMMA");

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let a1 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run TASK_A".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-1".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let a2 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run TASK_B".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-1".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let a3 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run TASK_C".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-1".into()),
            ..Default::default()
        })
        .await
        .unwrap();

    // Let all 3 workers enter their gates.
    tokio::time::sleep(Duration::from_millis(80)).await;

    // Release job 1 and job 2 — cohort barrier must HOLD (0 orchestrator wake-ups!).
    g1.notify_waiters();
    g2.notify_waiters();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        backend.orchestrator_prompts.lock().unwrap().len(),
        0,
        "cohort barrier must hold wake-up while sibling job 3 is still running"
    );

    // Release job 3 -> ONE combined orchestrator wake-up covering all 3 jobs!
    g3.notify_waiters();
    tg.wait_for_text("ORCH_ACK:[Cohort cohort-1 (3/3 settled; all settled)]", Duration::from_secs(5))
        .await;

    tokio::time::sleep(Duration::from_millis(100)).await;
    let orch = backend.orchestrator_prompts.lock().unwrap().clone();
    assert_eq!(orch.len(), 1, "expected exactly ONE combined orchestrator wake-up");
    assert!(orch[0].contains(&a1.job_id));
    assert!(orch[0].contains(&a2.job_id));
    assert!(orch[0].contains(&a3.job_id));
    assert!(orch[0].contains("RESULT_ALPHA"));
    assert!(orch[0].contains("RESULT_BETA"));
    assert!(orch[0].contains("RESULT_GAMMA"));

    for jid in [&a1.job_id, &a2.job_id, &a3.job_id] {
        let row = db.get_background_job(jid.clone()).await.unwrap().unwrap();
        assert!(row.delivered_to_chat && row.injected_to_context);
    }
}

#[tokio::test]
async fn cohort_barrier_flushes_early_on_blocker_and_on_timeout() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(GateWorkerBackend::new());
    let g_block = backend.add_gate("BLK_1", "Cannot proceed [NEEDS_HUMAN: spend | paid API]");
    let g_slow = backend.add_gate("BLK_2", "SLOW_DONE");

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let _b1 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run BLK_1".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-blk".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let _b2 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run BLK_2".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-blk".into()),
            ..Default::default()
        })
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(80)).await;
    g_block.notify_waiters();

    // Early blocker wake-up fires immediately even while BLK_2 is still running!
    tg.wait_for_text("early wake-up: blocker/timeout", Duration::from_secs(5))
        .await;
    g_slow.notify_waiters();

    // Also verify cohort barrier timeout flushes settled jobs when a sibling stalls past timeout.
    jobs.set_cohort_barrier_timeout_secs(1);
    let g_fast = backend.add_gate("TO_FAST", "FAST_OK");
    let g_stall = backend.add_gate("TO_STALL", "STALL_DONE");
    let _t1 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run TO_FAST".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-to".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let _t2 = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Run TO_STALL".into(),
            chat_id: 10001,
            cohort_id: Some("cohort-to".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    g_fast.notify_waiters();
    tg.wait_for_text("barrier timeout", Duration::from_secs(5))
        .await;
    g_stall.notify_waiters();
}

#[tokio::test]
async fn async_peer_delegate_tracked_in_background_jobs_polls_and_survives_restart() {
    // Local mock peer hub HTTP server.
    let remote_done = Arc::new(AtomicBool::new(false));
    let rd1 = Arc::clone(&remote_done);
    let peer_app = Router::new()
        .route(
            "/delegate",
            post(|| async {
                Json(json!({
                    "job_id": "job-remote77",
                    "status": "running",
                }))
            }),
        )
        .route(
            "/jobs/job-remote77",
            get(move || {
                let rd1 = Arc::clone(&rd1);
                async move {
                    if rd1.load(Ordering::SeqCst) {
                        Json(json!({
                            "job_id": "job-remote77",
                            "status": "completed",
                            "summary": "REMOTE_BUILD_GREEN",
                        }))
                    } else {
                        Json(json!({
                            "job_id": "job-remote77",
                            "status": "running",
                        }))
                    }
                }
            }),
        );
    let peer_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer_addr = peer_listener.local_addr().unwrap();
    let peer_srv = tokio::spawn(async move {
        let _ = axum::serve(peer_listener, peer_app).await;
    });

    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;

    let peer_toml = format!(
        r#"
[peers.mockpeer]
url = "http://{peer_addr}"
token_env = "PEER_TEST_TOK"
default_profile = "worker"
timeout_secs = 5
"#
    );
    let (mut resolved_arc, db) = build_resolved_config(&tmp, &ws, &peer_toml);
    {
        let cfg = Arc::make_mut(&mut resolved_arc);
        cfg.gateway_secrets
            .insert("PEER_TEST_TOK".into(), "secret-peer-tok".into());
    }

    let backend = Arc::new(GateWorkerBackend::new());
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    jobs.set_peer_poll_interval_ms(40);
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved_arc.raw.profiles["main"].clone(),
        Arc::clone(&resolved_arc),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let accepted = jobs
        .submit_peer_delegate(
            Arc::clone(&resolved_arc),
            PeerDelegateTrackRequest {
                peer_name: "mockpeer".into(),
                local_profile: "main".into(),
                remote_profile: None,
                prompt: "Run cross-hub release check".into(),
                workspace: None,
                backend: None,
                model: None,
                chat_id: 10001,
                thread_id: None,
                notify: true,
                remote_notify: false,
                cohort_id: None,
            },
        )
        .await
        .unwrap();

    assert_eq!(accepted.remote_peer, "mockpeer");
    assert_eq!(accepted.remote_job_id, "job-remote77");

    let row = db
        .get_background_job(accepted.job_id.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row.backend_id, "peer:mockpeer");
    assert_eq!(row.remote_peer.as_deref(), Some("mockpeer"));
    assert_eq!(row.remote_job_id.as_deref(), Some("job-remote77"));

    // Verify `/jobs` renderers show peer badge cleanly!
    let text_list = format_jobs_telegram(std::slice::from_ref(&row), unix_now());
    assert!(text_list.contains("[peer:mockpeer/job-remote77]"));
    let (card_html, _) = render_jobs_card_telegram(
        std::slice::from_ref(&row),
        &HashMap::new(),
        unix_now(),
        &[],
    );
    assert!(card_html.contains("peer:mockpeer/job-remote77"));

    // Simulate a fresh daemon's startup reconciliation on the same DB -> must NOT mark
    // the remote peer job `interrupted`; must return `ReconcileOutcome::ResumePeerPoll`!
    let fresh_jobs = Arc::new(JobManager::new(db.clone(), 4));
    let reconciled = fresh_jobs.reconcile_stale_jobs_db().await.unwrap();
    assert_eq!(reconciled.len(), 1);
    assert_eq!(reconciled[0].outcome, ReconcileOutcome::ResumePeerPoll);

    // Now finish the remote job -> live poller updates local DB and wakes orchestrator!
    remote_done.store(true, Ordering::SeqCst);
    tg.wait_for_text("ORCH_ACK:[Remote peer job", Duration::from_secs(5))
        .await;
    let final_row = db
        .get_background_job(accepted.job_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(final_row.status, "completed");
    assert!(final_row
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("REMOTE_BUILD_GREEN"));

    peer_srv.abort();
}

// ============================================================================
// 3. `tau job continue`, Forensics, & Safe Boot Auto-Resume (Adapted P0-3)
// ============================================================================

#[tokio::test]
async fn job_continue_resumes_saved_vendor_session_via_manager_and_http() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(GateWorkerBackend::new());
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    // 1. Run initial job and confirm `vendor_session_id` is persisted on `background_jobs`.
    let first = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Phase 1 analysis".into(),
            chat_id: 10001,
            notify: false,
            ..Default::default()
        })
        .await
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let first_row = loop {
        let r = db
            .get_background_job(first.job_id.clone())
            .await
            .unwrap()
            .unwrap();
        if r.status == "completed" {
            break r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for job 1");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let saved_vs = first_row
        .vendor_session_id
        .clone()
        .expect("vendor_session_id must be persisted on background_jobs");
    assert!(saved_vs.starts_with("vs-worker-"));

    // 2. Continue via HTTP `POST /jobs/{job_id}/continue`!
    let mut runners_map = HashMap::new();
    runners_map.insert("main".to_string(), Arc::clone(&runner));
    let token_cfg = HttpTokenConfig {
        name: "dev".into(),
        token_env: "DEV_TOK".into(),
        profiles: vec!["main".into()],
        targets: vec!["delegate".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = HttpState {
        config: Arc::clone(&resolved),
        db: db.clone(),
        runners: Arc::new(runners_map),
        allowed_hosts: vec![format!("127.0.0.1:{}", addr.port())],
        scoped_tokens: vec![(token_cfg, "sec-dev".into())],
    };
    let app = build_router(state, 65_536);
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/jobs/{}/continue", first.job_id))
        .header("Authorization", "Bearer sec-dev")
        .json(&json!({ "prompt": "Phase 2 implementation" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 202);
    let body: Value = resp.json().await.unwrap();
    let continued_id = body["job_id"].as_str().unwrap().to_string();

    let deadline2 = Instant::now() + Duration::from_secs(5);
    let cont_row = loop {
        let r = db
            .get_background_job(continued_id.clone())
            .await
            .unwrap()
            .unwrap();
        if r.status == "completed" {
            break r;
        }
        assert!(Instant::now() < deadline2, "timed out waiting for continued job");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(cont_row.parent_job_id.as_deref(), Some(first.job_id.as_str()));
    assert_eq!(cont_row.attempt, 2);
    assert_eq!(cont_row.vendor_session_id.as_deref(), Some(saved_vs.as_str()));

    // Verify backend `open_session` was called WITH `resume_id = Some(saved_vs)`!
    let open_calls = backend.open_calls.lock().unwrap().clone();
    assert!(
        open_calls.contains(&Some(saved_vs.clone())),
        "continue_job must pass saved vendor_session_id to open_session; saw {open_calls:?}"
    );

    // 3. Job with no saved vendor_session_id returns `ContinueError::NoResumableSession` (HTTP 422).
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-novs001".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "No session".into(),
        status: "completed".into(),
        created_at: unix_now(),
        vendor_session_id: None,
        ..Default::default()
    })
    .await
    .unwrap();
    let err = jobs
        .continue_job(
            "job-novs001",
            ContinueJobRequest {
                prompt: "keep going".into(),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err, ContinueError::NoResumableSession("job-novs001".into()));

    srv.abort();
}

#[test]
fn tail_file_git_forensics_and_safe_boot_auto_resume_decision_matrix() {
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();

    // Initialize a minimal local git repo with 1 commit + 1 dirty file + 1 `.tail` file.
    let run_git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    run_git(&["init", "-b", "main"]);
    run_git(&["config", "user.email", "test@example.com"]);
    run_git(&["config", "user.name", "Test Bot"]);
    std::fs::write(repo.join("tracked.txt"), "v1\n").unwrap();
    run_git(&["add", "tracked.txt"]);
    run_git(&["commit", "-m", "initial"]);
    std::fs::write(repo.join("tracked.txt"), "v2-dirty\n").unwrap();
    write_job_tail_file(&repo, "job-crash99", "Step 1 done\nStep 2 partial output").unwrap();

    let forensics = capture_workspace_forensics(&repo, "job-crash99", Some("edit_file tracked.txt"));
    assert_eq!(forensics.branch.as_deref(), Some("main"));
    assert!(forensics.head_sha.is_some());
    assert!(forensics.dirty_files.iter().any(|f| f.contains("tracked.txt")));
    assert_eq!(forensics.last_tool.as_deref(), Some("edit_file tracked.txt"));
    assert!(forensics
        .output_tail
        .as_deref()
        .unwrap_or("")
        .contains("Step 2 partial output"));

    let now = 2_000_000;
    let base = BackgroundJobRow {
        job_id: "job-eval".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_acp".into(),
        workspace: repo.display().to_string(),
        prompt_preview: "Work".into(),
        prompt_full: Some("Full work prompt".into()),
        status: "interrupted".into(),
        resume_deadline: Some(now + 3600),
        ..Default::default()
    };

    // Case 1: warm vendor_session_id present even with tool_calls > 0 -> WarmSessionResume
    let mut r1 = base.clone();
    r1.vendor_session_id = Some("vs-warm-1".into());
    r1.tool_calls_count = 5;
    assert_eq!(
        evaluate_boot_auto_resume(&r1, None, now),
        BootAutoResumeDecision::WarmSessionResume {
            vendor_session_id: "vs-warm-1".into()
        }
    );

    // Case 2: tool_calls == 0 without vendor_session_id -> ColdReplayZeroTools
    let r2 = base.clone();
    assert_eq!(
        evaluate_boot_auto_resume(&r2, None, now),
        BootAutoResumeDecision::ColdReplayZeroTools
    );

    // Case 3: tool_calls > 0 WITHOUT vendor_session_id -> NEVER blind cold-replay!
    let mut r3 = base.clone();
    r3.tool_calls_count = 3;
    assert!(matches!(
        evaluate_boot_auto_resume(&r3, None, now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));

    // Case 4: capped at 2 auto-resume attempts
    let mut r4 = r1.clone();
    r4.auto_resume_attempts = 2;
    assert!(matches!(
        evaluate_boot_auto_resume(&r4, None, now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));

    // Case 5: expired deadline -> escalate
    let mut r5 = r1.clone();
    r5.resume_deadline = Some(now - 1);
    assert!(matches!(
        evaluate_boot_auto_resume(&r5, None, now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));

    // Case 6: stop tag in `.tail` -> escalate
    assert!(matches!(
        evaluate_boot_auto_resume(&r1, Some("Blocked [NEEDS_HUMAN: spend | requires card]"), now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));

    // Case 7: synthetic `pending-*` vendor_session_id must NEVER trigger WarmSessionResume!
    let mut r_pending_tools = base.clone();
    r_pending_tools.vendor_session_id = Some("pending-15ccd546b6fe4101b29d7b1730b4d487".into());
    r_pending_tools.tool_calls_count = 4;
    assert!(matches!(
        evaluate_boot_auto_resume(&r_pending_tools, None, now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));
    let mut r_pending_zero = base.clone();
    r_pending_zero.vendor_session_id = Some("pending-15ccd546b6fe4101b29d7b1730b4d487".into());
    r_pending_zero.tool_calls_count = 0;
    assert_eq!(
        evaluate_boot_auto_resume(&r_pending_zero, None, now),
        BootAutoResumeDecision::ColdReplayZeroTools
    );

    // Case 8: stateless `browser_stream_json` backend must NEVER WarmSessionResume OR blind
    // cold-replay (whether pending or real-looking session id, 0 or >0 tool calls).
    let browser_cfg: BackendConfig = toml::from_str(
        r#"
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/local/bin/tau-mbp-browser"
args = ["--stream-json"]
"#,
    )
    .unwrap();
    let codex_cfg: BackendConfig = toml::from_str(
        r#"
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/local/bin/codex"
args = ["exec", "--json"]
"#,
    )
    .unwrap();
    let claude_cfg: BackendConfig = toml::from_str(
        r#"
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json"]
"#,
    )
    .unwrap();
    let plain_cfg: BackendConfig = toml::from_str(
        r#"
kind = "headless_cli"
protocol = "plain_text"
command = "/usr/local/bin/tau-mbp-browser"
"#,
    )
    .unwrap();

    let mut r_browser_mid = base.clone();
    r_browser_mid.backend_id = "mbp_qwen_browser".into();
    r_browser_mid.vendor_session_id = Some("pending-15ccd546b6fe4101b29d7b1730b4d487".into());
    r_browser_mid.tool_calls_count = 4;
    r_browser_mid.prompt_full = Some(
        "SCOPE: only the user's own accounts...

TASK: Open https://www.amazon.com/gp/cart/view.html and submit requisition."
            .into(),
    );
    assert!(matches!(
        evaluate_boot_auto_resume_for_backend(&r_browser_mid, Some(&browser_cfg), None, now),
        BootAutoResumeDecision::EscalateWithForensics { ref reason }
            if reason.contains("stateless browser backend")
    ));

    let mut r_browser_zero = r_browser_mid.clone();
    r_browser_zero.vendor_session_id = Some("real-looking-session-id".into());
    r_browser_zero.tool_calls_count = 0;
    assert!(matches!(
        evaluate_boot_auto_resume_for_backend(&r_browser_zero, Some(&browser_cfg), None, now),
        BootAutoResumeDecision::EscalateWithForensics { ref reason }
            if reason.contains("stateless browser backend")
    ));

    // Case 9: stateless `codex_jsonl` with tool_calls == 0 (non-browser) replays full prompt;
    // with tool_calls > 0 it escalates with forensics (never WarmSessionResume).
    let mut r_codex_zero = base.clone();
    r_codex_zero.backend_id = "codex".into();
    r_codex_zero.vendor_session_id = Some("pending-codex-1".into());
    r_codex_zero.tool_calls_count = 0;
    assert_eq!(
        evaluate_boot_auto_resume_for_backend(&r_codex_zero, Some(&codex_cfg), None, now),
        BootAutoResumeDecision::ColdReplayZeroTools
    );
    let mut r_codex_tools = r_codex_zero.clone();
    r_codex_tools.vendor_session_id = Some("codex-sess-real".into());
    r_codex_tools.tool_calls_count = 2;
    assert!(matches!(
        evaluate_boot_auto_resume_for_backend(&r_codex_tools, Some(&codex_cfg), None, now),
        BootAutoResumeDecision::EscalateWithForensics { ref reason }
            if reason.contains("stateless backend")
    ));

    // Case 10: stateful `claude_stream_json` warm-resumes real session id, but never `pending-*`.
    let mut r_claude_real = base.clone();
    r_claude_real.backend_id = "claude".into();
    r_claude_real.vendor_session_id = Some("sess-claude-real-1".into());
    r_claude_real.tool_calls_count = 3;
    assert_eq!(
        evaluate_boot_auto_resume_for_backend(&r_claude_real, Some(&claude_cfg), None, now),
        BootAutoResumeDecision::WarmSessionResume {
            vendor_session_id: "sess-claude-real-1".into()
        }
    );
    let mut r_claude_pending = r_claude_real.clone();
    r_claude_pending.vendor_session_id = Some("pending-claude-1".into());
    assert!(matches!(
        evaluate_boot_auto_resume_for_backend(&r_claude_pending, Some(&claude_cfg), None, now),
        BootAutoResumeDecision::EscalateWithForensics { .. }
    ));

    // Case 11: started `plain_text` cannot prove zero side effects; queued `plain_text` can replay.
    let mut r_plain_started = base.clone();
    r_plain_started.backend_id = "plain".into();
    r_plain_started.started_at = Some(now - 10);
    r_plain_started.tool_calls_count = 0;
    assert!(matches!(
        evaluate_boot_auto_resume_for_backend(&r_plain_started, Some(&plain_cfg), None, now),
        BootAutoResumeDecision::EscalateWithForensics { ref reason }
            if reason.contains("plain_text")
    ));
    let mut r_plain_queued = r_plain_started.clone();
    r_plain_queued.started_at = None;
    assert_eq!(
        evaluate_boot_auto_resume_for_backend(&r_plain_queued, Some(&plain_cfg), None, now),
        BootAutoResumeDecision::ColdReplayZeroTools
    );
}

#[tokio::test]
async fn boot_reconciliation_auto_resumes_warm_or_zero_tool_and_escalates_side_effecting_with_forensics() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let (resolved, db) = build_resolved_config(&tmp, &ws, "");

    let backend = Arc::new(GateWorkerBackend::new());
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let now = unix_now();

    // Job A: interrupted with saved `vendor_session_id` -> safe warm auto-resume!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-boot-warm".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Warm job".into(),
        prompt_full: Some("Warm job full".into()),
        status: "running".into(),
        created_at: now - 30,
        started_at: Some(now - 25),
        vendor_session_id: Some("vs-saved-boot".into()),
        tool_calls_count: 4,
        resume_deadline: Some(now + 3600),
        ..Default::default()
    })
    .await
    .unwrap();

    // Job B: interrupted with `tool_calls == 3` and NO `vendor_session_id` -> MUST NOT auto-resume;
    // must wake orchestrator with `.tail` excerpt + `last_tool` forensics!
    write_job_tail_file(&ws, "job-boot-dirty", "Modified config.toml\nRunning deploy step").unwrap();
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-boot-dirty".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Side-effecting job".into(),
        prompt_full: Some("Side-effecting job full".into()),
        status: "running".into(),
        created_at: now - 20,
        started_at: Some(now - 15),
        vendor_session_id: None,
        tool_calls_count: 3,
        last_tool: Some("write_file config.toml".into()),
        resume_deadline: Some(now + 3600),
        ..Default::default()
    })
    .await
    .unwrap();

    let reconciled = jobs.reconcile_on_startup().await.unwrap();
    assert_eq!(reconciled.len(), 2);

    // Wait for both: warm auto-resume completion AND dirty job's forensic orchestrator wake-up.
    tg.wait_for_text("ORCH_ACK:", Duration::from_secs(5)).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // 1. Job A incremented `auto_resume_attempts` to 1 BEFORE spawning and resumed `vs-saved-boot`!
    let row_a = db
        .get_background_job("job-boot-warm".into())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row_a.auto_resume_attempts, 1);
    assert!(
        backend
            .open_calls
            .lock()
            .unwrap()
            .contains(&Some("vs-saved-boot".to_string())),
        "warm boot auto-resume must resume exact saved vendor_session_id"
    );

    // 2. Job B was NOT auto-resumed (`auto_resume_attempts == 0`) and its orchestrator wake-up
    //    included both `.tail` excerpt and `last_tool` forensics!
    let row_b = db
        .get_background_job("job-boot-dirty".into())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row_b.auto_resume_attempts, 0);
    let orch_prompts = backend.orchestrator_prompts.lock().unwrap().clone();
    assert!(
        orch_prompts.iter().any(|p| {
            p.contains("job-boot-dirty")
                && p.contains("Running deploy step")
                && p.contains("write_file config.toml")
                && p.contains("skipped blind cold replay")
        }),
        "expected forensic orchestrator wake-up for dirty interrupted job; saw: {orch_prompts:?}"
    );
}

struct RecordingStatelessBackend {
    backend_id: String,
    open_calls: Mutex<Vec<Option<String>>>,
    prompts: Mutex<Vec<String>>,
}

impl RecordingStatelessBackend {
    fn new(id: &str) -> Self {
        Self {
            backend_id: id.to_string(),
            open_calls: Mutex::new(Vec::new()),
            prompts: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl AgentBackend for RecordingStatelessBackend {
    fn id(&self) -> &str {
        &self.backend_id
    }

    async fn open_session(
        &self,
        profile: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        self.open_calls
            .lock()
            .unwrap()
            .push(resume_id.map(ToString::to_string));
        Ok(SessionHandle {
            backend_id: self.backend_id.clone(),
            profile_name: profile.to_string(),
            vendor_session_id: format!("pending-{}", uuid::Uuid::new_v4().simple()),
            process_key: overrides
                .process_key
                .clone()
                .unwrap_or_else(|| "main".to_string()),
            process_epoch: 1,
            workspace: workspace.to_path_buf(),
            resumed: false,
        })
    }

    async fn prompt(&self, _handle: &SessionHandle, input: PromptInput, sink: TurnSink) -> Result<()> {
        self.prompts.lock().unwrap().push(input.text.clone());
        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: format!("STATELESS_OK:{}", input.text),
            stop_reason: StopReason::EndTurn,
            usage: None,
        });
        Ok(())
    }

    async fn cancel(&self, _handle: &SessionHandle) -> Result<bool> {
        Ok(true)
    }

    async fn respond_permission(
        &self,
        _handle: &SessionHandle,
        _process_epoch: u64,
        _request_id: &RequestId,
        _decision: PermissionDecision,
    ) -> Result<()> {
        Ok(())
    }

    async fn set_config_option(
        &self,
        _handle: &SessionHandle,
        _config_id: &str,
        _value: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn close_session(&self, _handle: &SessionHandle) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

#[tokio::test]
async fn boot_reconciliation_never_sends_bare_resume_to_stateless_browser_backend() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let tg = MockTgServer::start().await;
    let extra = r#"
[backends.mock_browser]
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/usr/bin/true"
args = ["--stream-json"]
allowed_origins = ["delegate", "trigger", "kanban"]

[backends.mock_codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/bin/true"
args = ["exec", "--json"]
allowed_origins = ["delegate", "trigger", "kanban"]
"#;
    let (resolved, db) = build_resolved_config(&tmp, &ws, extra);

    let orch_backend = Arc::new(GateWorkerBackend::new());
    let browser_backend = Arc::new(RecordingStatelessBackend::new("mock_browser"));
    let codex_backend = Arc::new(RecordingStatelessBackend::new("mock_codex"));
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), orch_backend.clone());
    backends.insert("mock_browser".into(), browser_backend.clone());
    backends.insert("mock_codex".into(), codex_backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let _runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let now = unix_now();

    // Job 1: exact reproduction of job-8a1cf56d — interrupted mid-checkout on stateless
    // `browser_stream_json` with a synthetic `pending-*` vendor_session_id and 4 tool calls.
    write_job_tail_file(
        &ws,
        "job-browser-int",
        "Clicked proceed to checkout on https://www.amazon.com/gp/cart/view.html",
    )
    .unwrap();
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-browser-int".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_browser".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "SCOPE: only the user's own accounts...".into(),
        prompt_full: Some(
            "SCOPE: only the user's own accounts, registrations, filings, and purchases they explicitly directed.

TASK: Open https://www.amazon.com/gp/cart/view.html and submit Amazon Business requisition."
                .into(),
        ),
        status: "interrupted".into(),
        created_at: now - 40,
        started_at: Some(now - 35),
        finished_at: Some(now - 5),
        vendor_session_id: Some("pending-15ccd546b6fe4101b29d7b1730b4d487".into()),
        tool_calls_count: 4,
        last_tool: Some("browser_click: id=11".into()),
        resume_deadline: Some(now + 3600),
        ..Default::default()
    })
    .await
    .unwrap();

    // Job 2: stateless `codex_jsonl` non-browser job interrupted BEFORE any tool call with
    // synthetic `pending-*` -> MUST replay full original prompt (NEVER bare resume prompt).
    let codex_original_prompt = "Run cargo test --lib and summarize any failures cleanly.";
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-codex-zero".into(),
        profile_name: "main".into(),
        chat_id: 10001,
        backend_id: "mock_codex".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Run cargo test --lib...".into(),
        prompt_full: Some(codex_original_prompt.into()),
        status: "running".into(),
        created_at: now - 25,
        started_at: Some(now - 20),
        vendor_session_id: Some("pending-99999999".into()),
        tool_calls_count: 0,
        resume_deadline: Some(now + 3600),
        ..Default::default()
    })
    .await
    .unwrap();

    let reconciled = jobs.reconcile_on_startup().await.unwrap();
    assert_eq!(reconciled.len(), 2);

    // Wait for orchestrator wake-up(s) to land on mock Telegram.
    tg.wait_for_text("ORCH_ACK:", Duration::from_secs(5)).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !codex_backend.prompts.lock().unwrap().is_empty()
            && orch_backend
                .orchestrator_prompts
                .lock()
                .unwrap()
                .iter()
                .any(|p| p.contains("job-browser-int"))
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 1. Stateless browser job was NOT auto-resumed (0 spawns, 0 blind prompts!).
    let browser_row = db
        .get_background_job("job-browser-int".into())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        browser_row.auto_resume_attempts, 0,
        "stateless browser job must not auto-resume"
    );
    assert!(
        browser_backend.prompts.lock().unwrap().is_empty(),
        "stateless browser backend must NEVER receive a bare restart continuation prompt; got: {:?}",
        browser_backend.prompts.lock().unwrap()
    );
    assert!(
        browser_backend.open_calls.lock().unwrap().is_empty(),
        "stateless browser backend must not be re-opened on boot"
    );

    // Orchestrator wake-up for browser job includes forensics + stateless warning, and NEVER
    // falsely advertises `Warm session available: tau job continue`.
    let orch_prompts = orch_backend.orchestrator_prompts.lock().unwrap().clone();
    let browser_wakeup = orch_prompts
        .iter()
        .find(|p| p.contains("job-browser-int"))
        .expect("expected orchestrator forensic wake-up for interrupted browser job");
    assert!(
        browser_wakeup.contains("browser_click: id=11")
            && browser_wakeup.contains("stateless browser backend `mock_browser`")
            && browser_wakeup.contains("verify whether any browser/checkout action already completed"),
        "expected stateless browser forensics in wake-up; got:
{browser_wakeup}"
    );
    assert!(
        !browser_wakeup.contains("Warm session available:"),
        "stateless browser job must NOT advertise warm session continue; got:
{browser_wakeup}"
    );

    // `continue_job` on the stateless/pending browser job must return NoResumableSession.
    let cont_err = jobs
        .continue_job(
            "job-browser-int",
            ContinueJobRequest {
                prompt: "Continue checkout".into(),
                notify: None,
                verify_cmd: None,
                done_when: None,
                max_nudges: None,
                cohort_id: None,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(cont_err, ContinueError::NoResumableSession(_)),
        "expected NoResumableSession for stateless browser job, got: {cont_err:?}"
    );

    // 2. Zero-tool non-browser `codex_jsonl` job replayed FULL original prompt with no resume ID!
    let codex_row = db
        .get_background_job("job-codex-zero".into())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(codex_row.auto_resume_attempts, 1);
    let codex_prompts = codex_backend.prompts.lock().unwrap().clone();
    assert_eq!(codex_prompts.len(), 1);
    assert!(
        codex_prompts[0].contains(codex_original_prompt),
        "zero-tool stateless replay must pass full original prompt; got: {:?}",
        codex_prompts[0]
    );
    assert!(
        !codex_prompts[0].contains("Daemon restarted mid-task"),
        "stateless backend must NEVER receive bare continuation prompt; got: {:?}",
        codex_prompts[0]
    );
    assert_eq!(
        *codex_backend.open_calls.lock().unwrap(),
        vec![None],
        "stateless cold replay must not pass pending-* resume_id"
    );

    // Verify that running the stateless `codex_jsonl` replay job NEVER persisted a synthetic
    // `pending-*` vendor_session_id into `background_jobs` (via either stream.rs or jobs.rs).
    let all_jobs = db
        .list_background_jobs(Some("main".into()), Some(10001), 20)
        .await
        .unwrap();
    let replayed_codex = all_jobs
        .iter()
        .find(|j| j.parent_job_id.as_deref() == Some("job-codex-zero"))
        .expect("expected replayed codex child job row");
    assert_eq!(
        replayed_codex.vendor_session_id, None,
        "stateless backend must NEVER persist pending-* vendor_session_id in background_jobs"
    );
}

// ============================================================================
// 4. Kanban Transition Notifier & `--verify` Proofs (P0-4)
// ============================================================================

#[tokio::test]
async fn kanban_transition_notifier_delivers_deduplicated_outbox_alerts_and_records_verify_proofs() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let board_path = tmp.path().join("board.sqlite");
    let tg = MockTgServer::start().await;

    let kanban_toml = format!(
        r#"
[kanban]
mode = "live"
board_db = "{}"
poll_interval_secs = 60
max_concurrent_workers = 2
default_profile = "main"
notify_on_complete = true
notify_transitions = true
"#,
        board_path.display()
    );
    let (resolved, db) = build_resolved_config(&tmp, &ws, &kanban_toml);

    let backend = Arc::new(GateWorkerBackend::new());
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 4));
    let runner = ProfileRunner::new_with_jobs(
        "main".into(),
        resolved.raw.profiles["main"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );
    let mut runners = HashMap::new();
    runners.insert("main".to_string(), Arc::clone(&runner));

    let store = BoardStore::open(&board_path).unwrap();
    let kb_cfg = resolved.raw.kanban.clone().unwrap_or_else(|| KanbanConfig {
        mode: KanbanMode::Live,
        board_db: Some(board_path.display().to_string()),
        board_cli: None,
        poll_interval_secs: 60,
        max_concurrent_workers: 2,
        claim_lease_secs: 1800,
        worker_id_prefix: "tau".into(),
        owner_label: "from:owner".into(),
        quarantine_label: "needs-approval".into(),
        assignee_map: BTreeMap::new(),
        default_profile: Some("main".into()),
        ignore_assignees: Vec::new(),
        notify_on_complete: true,
        notify_transitions: true,
    });
    let dispatcher = KanbanDispatcher::new(kb_cfg, db.clone(), Arc::new(runners)).unwrap();

    // 1. Create a card and subscribe `(main, 10001, Some(42))`.
    let card = store
        .create(CreateTaskInput {
            title: "Ship Milestone 2".into(),
            status: Some("ready".into()),
            ..Default::default()
        })
        .unwrap();
    store.subscribe_task(&card.id, "main", 10001, Some(42)).unwrap();
    assert_eq!(store.list_task_subscriptions(&card.id).unwrap().len(), 1);

    // 2. Trigger transitions into `blocked`, `needs-approval`, `review`, and worker failure!
    // Poll after each transition while that state is active (stale superseded alerts are now filtered).
    store.record_block(&card.id, "dependency", "waiting on upstream API").unwrap();
    let sent_blocked = dispatcher.process_transition_notifications().await.unwrap();
    assert_eq!(sent_blocked, 1, "expected blocked transition notification");

    store.quarantine(&card.id, "external payload needs sign-off", "needs-approval").unwrap();
    let sent_quarantined = dispatcher.process_transition_notifications().await.unwrap();
    assert_eq!(sent_quarantined, 1, "expected needs-approval transition notification");

    store.set_status(&card.id, "review", "worker", Some("PR ready")).unwrap();
    let sent_review = dispatcher.process_transition_notifications().await.unwrap();
    assert_eq!(sent_review, 1, "expected review transition notification");

    store.record_failure(&card.id, "worker crashed with exit 137").unwrap();
    let sent_failure = dispatcher.process_transition_notifications().await.unwrap();
    assert_eq!(sent_failure, 1, "expected worker failure transition notification");

    let sent = sent_blocked + sent_quarantined + sent_review + sent_failure;
    assert_eq!(sent, 4, "expected 4 transition notifications, got {sent}");

    // Verify deduplication by event cursor: immediate second pass emits ZERO duplicates!
    let sent_again = dispatcher.process_transition_notifications().await.unwrap();
    assert_eq!(
        sent_again, 0,
        "transition notifier must deduplicate strictly by task_events cursor"
    );

    // Verify all 4 notifications went through `outbox.rs` (`outbound_deliveries`) preserving `thread_id = 42`!
    let texts = tg.all_texts();
    assert!(texts.iter().any(|t| t.contains("blocked") && t.contains("[Action:")));
    assert!(texts.iter().any(|t| t.contains("needs approval") && t.contains("[Action:")));
    assert!(texts.iter().any(|t| t.contains("ready for review")));
    assert!(texts.iter().any(|t| t.contains("Worker failure")));

    // Verify archiving cleans up `task_subscriptions`!
    store.set_status(&card.id, "archived", "owner", None).unwrap();
    assert!(store.list_task_subscriptions(&card.id).unwrap().is_empty());

    // 3. Test `--verify` proof recording via Kanban card execution (`verify_cmd` on card)!
    let verify_card = store
        .create(CreateTaskInput {
            title: "Run automated verify check".into(),
            status: Some("ready".into()),
            verify_cmd: Some("echo KANBAN_VERIFY_PROOF_OK".into()),
            ..Default::default()
        })
        .unwrap();
    let tick = dispatcher.tick_once().await.unwrap();
    assert_eq!(tick.dispatched, 1);

    let deadline = Instant::now() + Duration::from_secs(5);
    let proofs = loop {
        let p = store.list_proofs(&verify_card.id).unwrap();
        if !p.is_empty() {
            break p;
        }
        assert!(Instant::now() < deadline, "timed out waiting for kanban verify proof");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert_eq!(proofs[0].kind, "verify_exec");
    assert!(proofs[0].value.contains("exit=0"));
    assert!(proofs[0].value.contains("KANBAN_VERIFY_PROOF_OK"));
    assert!(proofs[0].value.contains("output_sha256="));

    // 4. Test `--verify` proof recording via delegated job linked with `--card-id`!
    let linked_card = store
        .create(CreateTaskInput {
            title: "Delegated verify card".into(),
            status: Some("todo".into()),
            ..Default::default()
        })
        .unwrap();
    let _del = jobs
        .submit(DelegateRequest {
            profile_name: "main".into(),
            prompt: "Do work and verify".into(),
            chat_id: 10001,
            notify: false,
            verify_cmd: Some("echo DELEGATED_CARD_PROOF_789".into()),
            card_id: Some(linked_card.id.clone()),
            ..Default::default()
        })
        .await
        .unwrap();

    let deadline2 = Instant::now() + Duration::from_secs(5);
    let del_proofs = loop {
        let p = store.list_proofs(&linked_card.id).unwrap();
        if !p.is_empty() {
            break p;
        }
        assert!(Instant::now() < deadline2, "timed out waiting for delegated card verify proof");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert_eq!(del_proofs[0].kind, "verify_exec");
    assert!(del_proofs[0].value.contains("DELEGATED_CARD_PROOF_789"));
}
