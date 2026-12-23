//! Stage 1 of tau v0.7.7 integration tests:
//! 1. Clean Memory Saves (card-374f3d22): standing intents, live intents, session handoff
//!    capsules, and background-job context bridges never pollute `memory.sqlite`, FTS search
//!    results, or subsequent Cross-Model Handoff Capsules; echoed tags are stripped before saving.
//! 2. 0-LLM "Live Thoughts Lite" (Reactive Mid-Turn Standing Intent Recall):
//!    - ParcelGo / `checkout.py` scenario: tool call opens a file/domain NOT mentioned in the
//!      user prompt -> bounded 1-shot warm-session `<live_intent>` follow-up fires cleanly,
//!      Telegram gets ONE final message, zero infinite loops, clean `memory.sqlite` save.
//!    - Strict per-session and per-worker deduplication: intents injected at turn start, earlier
//!      in the session, or at worker dispatch NEVER re-fire.
//!    - Worker dispatch standing-intent recall (`JobManager`) + mid-turn live recall.
//!    - Stateless `codex_jsonl` backend stages mid-turn `<live_intent>` for the next turn without
//!      re-running a stateless exec command.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::Notify;

use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink, TurnView,
};
use tau::config::{ResolvedConfig, TauConfig};
use tau::db::{unix_now, BackgroundJobRow, Db, StandingIntentRow};
use tau::jobs::{DelegateRequest, JobManager};
use tau::memory::{MemoryStore, SearchRequest};
use tau::session::ProfileRunner;
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

type PromptScriptFn =
    dyn Fn(usize, &str, &TurnSink) -> String + Send + Sync + 'static;

struct ScriptedBackend {
    id: String,
    prompts: Arc<Mutex<Vec<String>>>,
    call_count: AtomicUsize,
    script: Box<PromptScriptFn>,
}

impl ScriptedBackend {
    fn new<F>(id: &str, script: F) -> (Self, Arc<Mutex<Vec<String>>>)
    where
        F: Fn(usize, &str, &TurnSink) -> String + Send + Sync + 'static,
    {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                id: id.to_string(),
                prompts: Arc::clone(&prompts),
                call_count: AtomicUsize::new(0),
                script: Box::new(script),
            },
            prompts,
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
        profile: &str,
        cwd: &Path,
        resume_id: Option<&str>,
        _overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        let (sid, resumed) = match resume_id {
            Some(existing) if !existing.is_empty() => (existing.to_string(), true),
            _ => (format!("sess-{}", uuid::Uuid::new_v4().simple()), false),
        };
        Ok(SessionHandle {
            profile_name: profile.to_string(),
            process_key: format!("{profile}::{}", self.id),
            backend_id: self.id.clone(),
            process_epoch: 1,
            vendor_session_id: sid,
            workspace: cwd.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(
        &self,
        _session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
        self.prompts.lock().unwrap().push(input.text.clone());
        let reply = (self.script)(idx, &input.text, &sink);
        let _ = sink.view_tx.send(TurnView {
            text: reply.clone(),
            active_tool: None,
            updated_at: Some(std::time::Instant::now()),
        });
        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: reply,
            stop_reason: StopReason::EndTurn,
            usage: None,
        });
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

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

#[derive(Clone)]
struct FakeTgState {
    sent_texts: Arc<Mutex<Vec<String>>>,
    notify: Arc<Notify>,
}

async fn start_fake_telegram() -> (String, Arc<Mutex<Vec<String>>>, Arc<Notify>) {
    let sent_texts = Arc::new(Mutex::new(Vec::new()));
    let notify = Arc::new(Notify::new());
    let state = FakeTgState {
        sent_texts: Arc::clone(&sent_texts),
        notify: Arc::clone(&notify),
    };
    let app = Router::new()
        .route(
            "/botTEST_TOKEN/sendMessage",
            post(|State(st): State<FakeTgState>, Json(body): Json<Value>| async move {
                if let Some(t) = body.get("text").and_then(|v| v.as_str()) {
                    st.sent_texts.lock().unwrap().push(t.to_string());
                    st.notify.notify_waiters();
                }
                Json(json!({ "ok": true, "result": { "message_id": 100 } }))
            }),
        )
        .route(
            "/botTEST_TOKEN/editMessageText",
            post(|State(st): State<FakeTgState>, Json(body): Json<Value>| async move {
                if let Some(t) = body.get("text").and_then(|v| v.as_str()) {
                    st.sent_texts.lock().unwrap().push(t.to_string());
                    st.notify.notify_waiters();
                }
                Json(json!({ "ok": true, "result": { "message_id": 100 } }))
            }),
        )
        .route(
            "/botTEST_TOKEN/sendChatAction",
            post(|| async { Json(json!({ "ok": true, "result": true })) }),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), sent_texts, notify)
}

fn make_tg_msg(chat_id: i64, msg_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id: msg_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: chat_id,
            username: Some("owner".into()),
        }),
        chat: TgChat {
            id: chat_id,
            chat_type: "private".into(),
        },
        text: Some(text.into()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn build_test_config(ws: &Path, state_db: &Path, backend_id: &str, backend_block: &str) -> Arc<ResolvedConfig> {
    let toml_str = format!(
        r#"
[hub]
name = "v077-test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [10001]
forbidden_workspace_prefixes = []
[memory]
enabled = true

{backend_block}

[profiles.default]
enabled = true
workspace = "{}"
primary_backend = "{backend_id}"
worker_backend = "{backend_id}"
[profiles.default.permissions]
mode = "trusted"
worker_mode = "trusted"
[profiles.default.telegram]
token_env = "TG_TOKEN"
default_chat_id = 10001
stream_edits = false
"#,
        state_db.display(),
        ws.display()
    );
    let raw: TauConfig = toml::from_str(&toml_str).unwrap();
    Arc::new(ResolvedConfig::from_raw(raw).unwrap())
}

async fn wait_for_tg_text(
    sent_texts: &Arc<Mutex<Vec<String>>>,
    notify: &Arc<Notify>,
    needle: &str,
) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let n = notify.notified();
            if sent_texts.lock().unwrap().iter().any(|t| t.contains(needle)) {
                break;
            }
            n.await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "timed out waiting for Telegram text containing `{needle}`; got: {:?}",
            sent_texts.lock().unwrap()
        )
    });
}

#[tokio::test]
async fn clean_memory_saves_never_pollute_sqlite_fts_or_cross_model_handoff() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    std::fs::write(ws.join("MEMORY.md"), "# Memory\n- Durable workspace fact alpha.\n").unwrap();
    let state_db = tmp.path().join("state").join("tau.sqlite");

    let acp_block = r#"
[backends.mock_acp]
kind = "acp"
command = "/usr/bin/true"
args = []
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#;
    let resolved = build_test_config(&ws, &state_db, "mock_acp", acp_block);
    let db = Db::open(&resolved.state_db_path).unwrap();
    let now = unix_now();

    // Seed a standing intent and a completed uninjected background job so turn 1 receives
    // `<session-handoff>`, `<standing_intents>`, AND `[Background job ...]`.
    db.insert_standing_intent(StandingIntentRow {
        id: "int-deploy-clean".into(),
        profile_name: "default".into(),
        trigger_terms: "deploy".into(),
        action_note: "standing_note_never_in_turn_memory".into(),
        max_fires: 5,
        fire_count: 0,
        cooldown_secs: 0,
        last_fired_at: 0,
        created_at: now - 10,
        expires_at: 0,
        enabled: true,
    })
    .await
    .unwrap();
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-clean123".into(),
        profile_name: "default".into(),
        chat_id: 10001,
        thread_id: None,
        backend_id: "mock_acp".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "bg_job_bridge_never_in_turn_memory".into(),
        status: "completed".into(),
        result_path: Some(ws.join(".tau-jobs/job-clean123.md").display().to_string()),
        result_preview: Some("ok".into()),
        delivered_to_chat: true,
        injected_to_context: false,
        created_at: now - 60,
        started_at: Some(now - 55),
        finished_at: Some(now - 30),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        cohort_id: None,
        remote_peer: None,
        remote_job_id: None,
        vendor_session_id: None,
        tool_calls_count: 1,
        auto_resume_attempts: 0,
        resume_deadline: None,
        last_tool: None,
        card_id: None,
        prompt_full: None,
        model: None,
    })
    .await
    .unwrap();

    // Model intentionally echoes `<session-handoff>` and `<standing_intents>` on turn 1.
    let (mock, captured_prompts) = ScriptedBackend::new("mock_acp", |idx, _prompt, _sink| {
        if idx == 0 {
            "<session-handoff>\nechoed_handoff_leak\n</session-handoff>\n<standing_intents>\nechoed_intent_leak\n</standing_intents>\nDeploy checklist confirmed cleanly.".to_string()
        } else {
            "Fresh session follow-up reply.".to_string()
        }
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), Arc::new(mock));

    let (base_url, sent_texts, tg_notify) = start_fake_telegram().await;
    let tg = Arc::new(
        TelegramClient::with_base_url("default".into(), "TEST_TOKEN".into(), base_url).unwrap(),
    );
    let runner = ProfileRunner::new(
        "default".into(),
        resolved.raw.profiles["default"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(tg),
    );

    runner
        .handle_telegram_message(make_tg_msg(10001, 1, "Ready to deploy staging release?"))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Deploy checklist confirmed cleanly.").await;

    // Telegram reply must NOT contain echoed tags.
    let tg_all = sent_texts.lock().unwrap().join("\n");
    assert!(!tg_all.contains("<session-handoff>"));
    assert!(!tg_all.contains("<standing_intents>"));
    assert!(!tg_all.contains("echoed_handoff_leak"));

    // Verify turn 1 prompt actually received the envelopes (proving our test exercised them).
    {
        let prompts = captured_prompts.lock().unwrap();
        assert!(prompts[0].contains("<standing_intents>"));
        assert!(prompts[0].contains("<session-handoff>"));
        assert!(prompts[0].contains("[Background job job-clean123"));
    }

    // Wait for non-blocking memory.record_turn task.
    let mem_store = MemoryStore::open(&resolved.memory_db_path).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let turns = mem_store.recent_turns("default", 5).unwrap();
            if !turns.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("turn should be recorded to memory.sqlite");

    let turns = mem_store.recent_turns("default", 5).unwrap();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].title, "Ready to deploy staging release?");
    assert!(turns[0].content.contains("Ready to deploy staging release?"));
    assert!(turns[0].content.contains("Deploy checklist confirmed cleanly."));

    // ZERO envelope pollution in stored row or FTS search results.
    for forbidden in [
        "<standing_intents>",
        "<live_intent>",
        "<session-handoff>",
        "[Background job ",
        "standing_note_never_in_turn_memory",
        "bg_job_bridge_never_in_turn_memory",
        "echoed_handoff_leak",
        "echoed_intent_leak",
    ] {
        assert!(
            !turns[0].content.contains(forbidden),
            "memory.sqlite turn leaked `{forbidden}`: {}",
            turns[0].content
        );
        let mut req = SearchRequest::new(forbidden);
        req.source = Some("turn".into());
        assert!(
            mem_store.search(&req).unwrap().is_empty(),
            "FTS turn search unexpectedly matched `{forbidden}`"
        );
    }

    // Reset session via `/new` and send turn 2 -> inspect the generated Cross-Model Handoff Capsule!
    runner
        .handle_telegram_message(make_tg_msg(10001, 2, "/new"))
        .await;
    runner
        .handle_telegram_message(make_tg_msg(10001, 3, "What did we decide?"))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Fresh session follow-up reply.").await;

    let prompts = captured_prompts.lock().unwrap();
    let turn2_prompt = prompts.last().unwrap();
    let handoff_start = turn2_prompt
        .find("<session-handoff>")
        .expect("turn 2 after /new should receive <session-handoff>");
    let handoff_end = turn2_prompt[handoff_start..]
        .find("</session-handoff>")
        .map(|rel| handoff_start + rel + "</session-handoff>".len())
        .expect("closing </session-handoff> tag");
    let handoff_capsule = &turn2_prompt[handoff_start..handoff_end];
    assert!(handoff_capsule.contains("Ready to deploy staging release?"));
    assert!(handoff_capsule.contains("Deploy checklist confirmed cleanly."));
    assert!(!handoff_capsule.contains("standing_note_never_in_turn_memory"));
    assert!(!handoff_capsule.contains("bg_job_bridge_never_in_turn_memory"));
    assert!(!handoff_capsule.contains("echoed_handoff_leak"));
    assert!(!handoff_capsule.contains("<standing_intents>"));
    assert!(!handoff_capsule.contains("[Background job "));
}

#[tokio::test]
async fn live_intent_reactive_mid_turn_recall_parcelgo_checkout_py_and_dedup() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    let state_db = tmp.path().join("state").join("tau.sqlite");

    let acp_block = r#"
[backends.mock_acp]
kind = "acp"
command = "/usr/bin/true"
args = []
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#;
    let resolved = build_test_config(&ws, &state_db, "mock_acp", acp_block);
    let db = Db::open(&resolved.state_db_path).unwrap();
    let now = unix_now();

    // Seed standing intent for checkout.py / parcelgo.com with cooldown=0 & high max_fires
    // to prove per-turn and per-session dedup works even WITHOUT DB cooldown!
    db.insert_standing_intent(StandingIntentRow {
        id: "int-parcelgo".into(),
        profile_name: "default".into(),
        trigger_terms: "checkout.py parcelgo.com".into(),
        action_note: "Never hardcode ParcelGo shipping rates in checkout.py; read live rate config."
            .into(),
        max_fires: 10,
        fire_count: 0,
        cooldown_secs: 0,
        last_fired_at: 0,
        created_at: now - 5,
        expires_at: 0,
        enabled: true,
    })
    .await
    .unwrap();

    let (mock, captured_prompts) = ScriptedBackend::new("mock_acp", |idx, prompt, sink| {
        match idx {
            0 => {
                // Sub-turn 1: user prompt did NOT mention checkout.py or parcelgo.com,
                // but the model opens checkout.py twice and curls api.parcelgo.com!
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: "reading billing/checkout.py".into(),
                    signature: Some(
                        r#"read_file|read||/repo/services/billing/checkout.py|{"Path":"/repo/services/billing/checkout.py"}"#
                            .into(),
                    ),
                });
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: "running curl https://api.parcelgo.com/v2/rates".into(),
                    signature: Some(
                        r#"run_command|execute||{"CommandLine":"curl -s https://api.parcelgo.com/v2/rates"}"#
                            .into(),
                    ),
                });
                "Initial draft before live intent.".to_string()
            }
            1 => {
                // Sub-turn 2: warm-session `<live_intent>` follow-up! Even if this sub-turn
                // touches checkout.py again, it MUST NOT trigger a 3rd follow-up (no infinite loop!).
                assert!(prompt.contains("<live_intent>"));
                assert!(prompt.contains("Never hardcode ParcelGo shipping rates"));
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: "editing billing/checkout.py".into(),
                    signature: Some(
                        r#"edit_file|edit||/repo/services/billing/checkout.py|{"Path":"/repo/services/billing/checkout.py"}"#
                            .into(),
                    ),
                });
                "<live_intent>echoed_live_tag</live_intent>\nUpdated answer applying live ParcelGo rate config.".to_string()
            }
            _ => {
                // Turn 2 in the SAME session: touching checkout.py again must NOT re-fire int-parcelgo!
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: "reading billing/checkout.py".into(),
                    signature: Some(
                        r#"read_file|read||/repo/services/billing/checkout.py|{"Path":"/repo/services/billing/checkout.py"}"#
                            .into(),
                    ),
                });
                "Second turn complete without repeat.".to_string()
            }
        }
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), Arc::new(mock));

    let (base_url, sent_texts, tg_notify) = start_fake_telegram().await;
    let tg = Arc::new(
        TelegramClient::with_base_url("default".into(), "TEST_TOKEN".into(), base_url).unwrap(),
    );
    let runner = ProfileRunner::new(
        "default".into(),
        resolved.raw.profiles["default"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(tg),
    );

    // Turn 1: user prompt mentions neither `checkout.py` nor `parcelgo.com`.
    runner
        .handle_telegram_message(make_tg_msg(
            10001,
            1,
            "Investigate why shipping totals look wrong in the order pipeline.",
        ))
        .await;
    wait_for_tg_text(
        &sent_texts,
        &tg_notify,
        "Updated answer applying live ParcelGo rate config.",
    )
    .await;

    // Wait briefly to be sure no extra loop or duplicate Telegram post occurs.
    tokio::time::sleep(Duration::from_millis(80)).await;
    {
        let prompts = captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2, "expected initial turn + exactly 1 live_intent follow-up");
        assert!(!prompts[0].contains("<standing_intents>"));
        assert!(!prompts[0].contains("<live_intent>"));
        assert!(prompts[1].contains("<live_intent>"));
        assert!(prompts[1].contains("int-parcelgo"));
        assert!(!prompts[1].to_ascii_lowercase().contains("hindsight"));
    }
    {
        let tg_msgs = sent_texts.lock().unwrap();
        assert_eq!(tg_msgs.len(), 1, "Telegram must receive only ONE final message, got {tg_msgs:?}");
        assert!(!tg_msgs[0].contains("<live_intent>"));
        assert!(!tg_msgs[0].contains("echoed_live_tag"));
    }

    // Verify clean memory.sqlite save (ZERO `<live_intent>` leakage).
    let mem_store = MemoryStore::open(&resolved.memory_db_path).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if !mem_store.recent_turns("default", 5).unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let turns = mem_store.recent_turns("default", 5).unwrap();
    assert_eq!(turns.len(), 1);
    assert!(turns[0]
        .content
        .contains("Investigate why shipping totals look wrong in the order pipeline."));
    assert!(turns[0]
        .content
        .contains("Updated answer applying live ParcelGo rate config."));
    assert!(!turns[0].content.contains("<live_intent>"));
    assert!(!turns[0].content.contains("echoed_live_tag"));
    assert!(!turns[0]
        .content
        .contains("Never hardcode ParcelGo shipping rates"));

    // Turn 2 in the SAME session: prompt explicitly mentions `checkout.py` AND tool opens it ->
    // `int-parcelgo` MUST NOT re-fire at turn start OR mid-turn (strict session dedup)!
    runner
        .handle_telegram_message(make_tg_msg(
            10001,
            2,
            "Double-check checkout.py formatting please.",
        ))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Second turn complete without repeat.").await;

    {
        let prompts = captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 3, "turn 2 must run in 1 shot without re-firing int-parcelgo");
        assert!(!prompts[2].contains("<standing_intents>"));
        assert!(!prompts[2].contains("<live_intent>"));
    }

    // DB fire_count incremented strictly once!
    let intents = db.list_standing_intents(Some("default".into()), true).await.unwrap();
    assert_eq!(intents[0].fire_count, 1);
}

#[tokio::test]
async fn worker_dispatch_and_mid_turn_live_intent_recall_with_dedup() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    let state_db = tmp.path().join("state").join("tau.sqlite");

    let acp_block = r#"
[backends.mock_acp]
kind = "acp"
command = "/usr/bin/true"
args = []
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#;
    let resolved = build_test_config(&ws, &state_db, "mock_acp", acp_block);
    let db = Db::open(&resolved.state_db_path).unwrap();
    let now = unix_now();

    // Intent A matches at worker dispatch; Intent B only matches mid-turn when worker opens checkout.py.
    db.insert_standing_intent(StandingIntentRow {
        id: "int-worker-dispatch".into(),
        profile_name: "default".into(),
        trigger_terms: "deploy_script.sh".into(),
        action_note: "Run deploy_script.sh with --dry-run first.".into(),
        max_fires: 10,
        fire_count: 0,
        cooldown_secs: 0,
        last_fired_at: 0,
        created_at: now - 10,
        expires_at: 0,
        enabled: true,
    })
    .await
    .unwrap();
    db.insert_standing_intent(StandingIntentRow {
        id: "int-worker-midturn".into(),
        profile_name: "default".into(),
        trigger_terms: "checkout.py".into(),
        action_note: "Use live ParcelGo rate config inside checkout.py.".into(),
        max_fires: 10,
        fire_count: 0,
        cooldown_secs: 0,
        last_fired_at: 0,
        created_at: now - 5,
        expires_at: 0,
        enabled: true,
    })
    .await
    .unwrap();

    let (mock, captured_prompts) = ScriptedBackend::new("mock_acp", |idx, prompt, sink| {
        if idx == 0 {
            // Worker opens BOTH deploy_script.sh (already injected at dispatch!) and checkout.py (NEW!).
            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
            let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                label: "reading scripts/deploy_script.sh".into(),
                signature: Some(
                    r#"read_file|read||/repo/scripts/deploy_script.sh|{"Path":"/repo/scripts/deploy_script.sh"}"#
                        .into(),
                ),
            });
            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
            let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                label: "reading billing/checkout.py".into(),
                signature: Some(
                    r#"read_file|read||/repo/billing/checkout.py|{"Path":"/repo/billing/checkout.py"}"#
                        .into(),
                ),
            });
            "Worker sub-turn 1 complete.".to_string()
        } else {
            assert!(prompt.contains("<live_intent>"));
            assert!(prompt.contains("int-worker-midturn"));
            assert!(
                !prompt.contains("int-worker-dispatch"),
                "dispatch-injected intent must NOT re-fire mid-turn: {prompt}"
            );
            "Worker final verified report.".to_string()
        }
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".into(), Arc::new(mock));

    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "default".into(),
        resolved.raw.profiles["default"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        None,
        Arc::clone(&jobs),
    );

    let accepted = jobs
        .submit(DelegateRequest {
            profile_name: "default".into(),
            chat_id: 10001,
            origin: "delegate".into(),
            prompt: "Audit scripts/deploy_script.sh and check order shipping pipeline.".into(),
            backend_override: Some("mock_acp".into()),
            workspace: Some(ws.clone()),
            notify: false,
            max_nudges: Some(0),
            ..Default::default()
        })
        .await
        .unwrap();

    // Wait for job completion.
    let done_row = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(Some(row)) = db.get_background_job(accepted.job_id.clone()).await {
                if row.status == "completed" || row.status == "failed" {
                    break row;
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("worker job should complete");

    assert_eq!(done_row.status, "completed");
    assert!(done_row
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("Worker final verified report."));

    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 2);
    // Turn 1 prompt has dispatch-matched Intent A, NOT Intent B.
    assert!(prompts[0].contains("<standing_intents>"));
    assert!(prompts[0].contains("int-worker-dispatch"));
    assert!(!prompts[0].contains("int-worker-midturn"));
    // Sub-turn 2 prompt has mid-turn Intent B ONLY (Intent A deduplicated).
    assert!(prompts[1].contains("<live_intent>"));
    assert!(prompts[1].contains("int-worker-midturn"));
    assert!(!prompts[1].contains("int-worker-dispatch"));
}

#[tokio::test]
async fn stateless_codex_backend_queues_mid_turn_live_intent_for_next_turn_without_disruption() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("memory")).unwrap();
    let state_db = tmp.path().join("state").join("tau.sqlite");

    let codex_block = r#"
[backends.codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/usr/bin/true"
args = ["exec", "--json"]
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#;
    let resolved = build_test_config(&ws, &state_db, "codex", codex_block);
    let db = Db::open(&resolved.state_db_path).unwrap();
    let now = unix_now();

    db.insert_standing_intent(StandingIntentRow {
        id: "int-codex-checkout".into(),
        profile_name: "default".into(),
        trigger_terms: "checkout.py".into(),
        action_note: "Use live ParcelGo rate config in checkout.py.".into(),
        max_fires: 10,
        fire_count: 0,
        cooldown_secs: 0,
        last_fired_at: 0,
        created_at: now - 5,
        expires_at: 0,
        enabled: true,
    })
    .await
    .unwrap();

    let (mock, captured_prompts) = ScriptedBackend::new("codex", |idx, _prompt, sink| {
        if idx == 0 {
            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
            let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                label: "command_execution: cat billing/checkout.py".into(),
                signature: Some(
                    r#"command_execution|{"command":"cat billing/checkout.py"}"#.into(),
                ),
            });
            "Codex turn 1 reply.".to_string()
        } else if idx == 1 {
            "Codex turn 2 reply.".to_string()
        } else {
            "Codex turn 3 reply.".to_string()
        }
    });
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("codex".into(), Arc::new(mock));

    let (base_url, sent_texts, tg_notify) = start_fake_telegram().await;
    let tg = Arc::new(
        TelegramClient::with_base_url("default".into(), "TEST_TOKEN".into(), base_url).unwrap(),
    );
    let runner = ProfileRunner::new(
        "default".into(),
        resolved.raw.profiles["default"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(tg),
    );

    // Turn 1: stateless codex touches checkout.py -> must NOT re-run a blind 2nd stateless exec!
    runner
        .handle_telegram_message(make_tg_msg(10001, 1, "Inspect shipping pipeline"))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Codex turn 1 reply.").await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(captured_prompts.lock().unwrap().len(), 1);

    // Turn 2: automatically receives the staged `<live_intent>` block at turn start!
    runner
        .handle_telegram_message(make_tg_msg(10001, 2, "Now summarize findings"))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Codex turn 2 reply.").await;

    // Turn 3: does NOT repeat `<live_intent>`.
    runner
        .handle_telegram_message(make_tg_msg(10001, 3, "One more question"))
        .await;
    wait_for_tg_text(&sent_texts, &tg_notify, "Codex turn 3 reply.").await;

    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 3);
    assert!(!prompts[0].contains("<live_intent>"));
    assert!(prompts[1].contains("<live_intent>"));
    assert!(prompts[1].contains("int-codex-checkout"));
    assert!(!prompts[2].contains("<live_intent>"));
}
