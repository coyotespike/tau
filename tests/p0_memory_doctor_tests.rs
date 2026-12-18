//! P0 integration tests: native memory turn auto-recording, Telegram `/search` & `/memory`,
//! pre-reset / idle-reset memory flush & `/flush`, managed `agy` permission seeding,
//! and `tau doctor` + `tau insights`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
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
use tokio::sync::{mpsc, Notify};

use tau::agy_perms::collect_managed_plans;
use tau::backend::{
    AgentBackend, AsyncSessionEvent, ControlEvent, PermissionDecision, PromptInput, RequestId,
    SessionHandle, SessionOverrides, StopReason, TurnSink,
};
use tau::config::{ResolvedConfig, TauConfig};
use tau::db::{unix_now, Db, SessionRow, VendorSessionRow};
use tau::doctor::{collect_insights, run_doctor, CheckStatus};
use tau::kanban::lint_prompt_is_compliant;
use tau::memory::{MemoryStore, SearchRequest};
use tau::session::{build_memory_flush_prompt, should_flush_on_idle_reset, ProfileRunner};
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

struct RecordingBackend {
    prompts: Arc<Mutex<Vec<String>>>,
    session_counter: Arc<Mutex<u64>>,
    reply_text: String,
}

impl RecordingBackend {
    fn new(reply_text: &str) -> (Self, Arc<Mutex<Vec<String>>>) {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                prompts: Arc::clone(&prompts),
                session_counter: Arc::new(Mutex::new(0)),
                reply_text: reply_text.to_string(),
            },
            prompts,
        )
    }
}

#[async_trait]
impl AgentBackend for RecordingBackend {
    fn id(&self) -> &str {
        "mock_acp"
    }

    async fn open_session(
        &self,
        profile: &str,
        cwd: &Path,
        resume_id: Option<&str>,
        _overrides: &SessionOverrides,
        _env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        let (sid, resumed) = if let Some(existing) = resume_id {
            (existing.to_string(), true)
        } else {
            let mut c = self.session_counter.lock().unwrap();
            *c += 1;
            (format!("sess-{}", *c), false)
        };
        Ok(SessionHandle {
            profile_name: profile.to_string(),
            process_key: format!("{profile}::mock"),
            backend_id: "mock_acp".to_string(),
            process_epoch: 1,
            vendor_session_id: sid,
            workspace: cwd.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(&self, _session: &SessionHandle, input: PromptInput, sink: TurnSink) -> Result<()> {
        self.prompts.lock().unwrap().push(input.text.clone());
        let reply = if input.text.contains("Before resetting this session") {
            "NO_REPLY".to_string()
        } else {
            self.reply_text.clone()
        };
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

    async fn register_idle_observer(
        &self,
        _session: &SessionHandle,
        _tx: Option<mpsc::UnboundedSender<AsyncSessionEvent>>,
    ) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }
    async fn shutdown(&self) {}
}

#[derive(Clone)]
struct FakeTgState {
    sent: Arc<Mutex<Vec<String>>>,
    notify: Arc<Notify>,
}

async fn start_fake_telegram() -> (String, Arc<Mutex<Vec<String>>>, Arc<Notify>) {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let notify = Arc::new(Notify::new());
    let state = FakeTgState {
        sent: Arc::clone(&sent),
        notify: Arc::clone(&notify),
    };

    let app = Router::new()
        .route(
            "/botTEST_TOKEN/sendMessage",
            post(|State(st): State<FakeTgState>, Json(body): Json<Value>| async move {
                if let Some(txt) = body.get("text").and_then(|v| v.as_str()) {
                    st.sent.lock().unwrap().push(txt.to_string());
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
    (format!("http://{addr}"), sent, notify)
}

fn make_tg_msg(chat_id: i64, msg_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id: msg_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: chat_id,
            username: None,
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

#[test]
fn flush_prompt_passes_compliance_lint_and_trigger_conditions_match_spec() {
    let prompt = build_memory_flush_prompt("2026-12-17");
    assert!(
        lint_prompt_is_compliant(&prompt).is_ok(),
        "flush prompt must pass Section 6(b) compliance lint: {prompt}"
    );
    assert!(prompt.contains("MEMORY.md"));
    assert!(prompt.contains("STATE.md"));
    assert!(prompt.contains("memory/2026-12-17.md"));
    assert!(prompt.contains("NO_REPLY"));

    let raw: TauConfig = toml::from_str(
        r#"
[hub]
name = "flush-test"
state_db = "/tmp/tau-flush-test.sqlite"
[security]
allowed_telegram_user_ids = [10001]
forbidden_workspace_prefixes = []
[backends.mock_acp]
kind = "acp"
command = "/bin/echo"
allowed_origins = ["telegram"]
[profiles.p1]
enabled = true
workspace = "/tmp/ws-flush-test"
primary_backend = "mock_acp"
idle_reset_minutes = 30
[profiles.p1.memory]
flush_on_idle_reset = true
flush_min_turns = 4
"#,
    )
    .unwrap();
    let resolved = ResolvedConfig::from_raw(raw).unwrap();
    let pcfg = &resolved.raw.profiles["p1"];
    let now = 2_000_000;

    let mut row = SessionRow {
        profile_name: "p1".into(),
        chat_id: 10001,
        active_backend_id: "mock_acp".into(),
        workspace: None,
        model_override: None,
        effort_override: None,
        approval_policy_override: None,
        last_activity_at: now - 31 * 60,
        turn_count: 3,
    };

    // Turns < flush_min_turns (3 < 4) -> false
    assert!(!should_flush_on_idle_reset(pcfg, &row, true, now));
    // Turns >= flush_min_turns (4 >= 4), idle exceeded, active vendor session -> true
    row.turn_count = 4;
    assert!(should_flush_on_idle_reset(pcfg, &row, true, now));
    // No active vendor session -> false
    assert!(!should_flush_on_idle_reset(pcfg, &row, false, now));
    // Not idle long enough -> false
    row.last_activity_at = now - 10 * 60;
    assert!(!should_flush_on_idle_reset(pcfg, &row, true, now));
}

#[test]
fn agy_managed_permissions_seed_memory_search_doctor_and_insights() {
    let raw: TauConfig = toml::from_str(
        r#"
[hub]
name = "perm-seed-test"
state_db = "/tmp/tau-perm-seed/tau.sqlite"
[security]
allowed_telegram_user_ids = [10001]
forbidden_workspace_prefixes = []
[backends.agy_default]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy_default.permissions]
mode = "managed"
seed_tau_commands = true
[profiles.default]
enabled = true
workspace = "/tmp/ws-perm-seed"
primary_backend = "agy_default"
"#,
    )
    .unwrap();
    let resolved = ResolvedConfig::from_raw(raw).unwrap();
    let plans = collect_managed_plans(&resolved, None, None).unwrap();
    assert_eq!(plans.len(), 1);
    for sub in ["memory", "search", "doctor", "insights"] {
        let expected = format!("command(tau {sub}*)");
        assert!(
            plans[0].allow_rules.contains(&expected),
            "managed agy allow_rules must seed '{expected}'; got: {:?}",
            plans[0].allow_rules
        );
    }
}

#[tokio::test]
async fn live_runner_auto_records_turns_metrics_idle_flush_and_telegram_commands() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::write(
        ws.join("MEMORY.md"),
        "# Durable Memory\n- Primary telemetry database uses WAL mode.\n",
    )
    .unwrap();

    let state_db = tmp.path().join("tau.sqlite");
    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "p0-live"
state_db = {:?}
timezone = "UTC"
[security]
allowed_telegram_user_ids = [10001]
forbidden_workspace_prefixes = []
[backends.mock_acp]
kind = "acp"
command = "/bin/echo"
allowed_origins = ["telegram", "trigger"]
[profiles.default]
enabled = true
workspace = {:?}
primary_backend = "mock_acp"
idle_reset_minutes = 30
[profiles.default.memory]
flush_on_idle_reset = true
flush_min_turns = 2
[profiles.default.telegram]
token_env = "TEST_BOT_TOKEN"
stream_edits = false
default_chat_id = 10001
"#,
        state_db.display().to_string(),
        ws.display().to_string(),
    ))
    .unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();

    let (mock, captured_prompts) =
        RecordingBackend::new("Recorded answer mentioning phoenix_deploy_token.");
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".to_string(), Arc::new(mock));

    let (base_url, sent_texts, tg_notify) = start_fake_telegram().await;
    let tg = Arc::new(
        TelegramClient::with_base_url("default".into(), "TEST_TOKEN".into(), base_url).unwrap(),
    );
    let profile_cfg = resolved.raw.profiles["default"].clone();
    let runner = ProfileRunner::new(
        "default".into(),
        profile_cfg,
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(tg),
    );

    // 1. Send a normal turn -> verify reply, turn_count=1, turn_metrics, and memory.sqlite turn record
    runner
        .handle_telegram_message(make_tg_msg(10001, 1, "Explain phoenix_deploy_token"))
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let n = tg_notify.notified();
            if sent_texts
                .lock()
                .unwrap()
                .iter()
                .any(|t| t.contains("phoenix_deploy_token"))
            {
                break;
            }
            n.await;
        }
    })
    .await
    .expect("timed out waiting for turn reply");

    // Wait briefly for non-blocking memory.record_turn spawn_blocking task
    let mem_store = MemoryStore::open(&resolved.memory_db_path).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let hits = mem_store
                .search(&SearchRequest::new("phoenix_deploy_token"))
                .unwrap();
            if !hits.is_empty() {
                assert_eq!(hits[0].source, "turn");
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("turn should be auto-recorded into memory.sqlite");

    // Verify turn_metrics & insights
    let insights = collect_insights(&db, 30).await.unwrap();
    assert_eq!(insights.total_turns, 1);
    assert_eq!(insights.ok_turns, 1);

    // 2. Test 0-LLM `/search` and `/memory` Telegram commands
    let before_count = sent_texts.lock().unwrap().len();
    runner
        .handle_telegram_message(make_tg_msg(10001, 2, "/search telemetry WAL"))
        .await;
    let after_search = sent_texts.lock().unwrap()[before_count..].join("\n");
    assert!(
        after_search.contains("Memory search"),
        "expected /search response, got: {after_search}"
    );
    assert!(
        after_search.contains("MEMORY.md") || after_search.contains("Durable Memory"),
        "expected MEMORY.md hit in /search response, got: {after_search}"
    );

    let before_mem = sent_texts.lock().unwrap().len();
    runner
        .handle_telegram_message(make_tg_msg(10001, 3, "/memory"))
        .await;
    let after_mem = sent_texts.lock().unwrap()[before_mem..].join("\n");
    assert!(
        after_mem.contains("Memory Index Stats") && after_mem.contains("MEMORY.md"),
        "expected /memory stats summary, got: {after_mem}"
    );

    // 3. Simulate idle-reset threshold exceeded with turns >= flush_min_turns (2 >= 2)
    let mut sess = db.get_session("default".into(), 10001).await.unwrap().unwrap();
    sess.turn_count = 2;
    sess.last_activity_at = unix_now() - 45 * 60;
    db.upsert_session(sess).await.unwrap();

    let prompts_before_idle = captured_prompts.lock().unwrap().len();
    runner
        .handle_telegram_message(make_tg_msg(10001, 4, "Next morning prompt"))
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if captured_prompts.lock().unwrap().len() >= prompts_before_idle + 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("expected idle-reset flush turn followed by user turn");

    {
        let p = captured_prompts.lock().unwrap();
        assert!(
            p[prompts_before_idle].contains("Before resetting this session"),
            "expected pre-reset memory flush prompt first; got: {:?}",
            &p[prompts_before_idle..]
        );
        assert!(
            p[prompts_before_idle + 1].contains("Next morning prompt"),
            "expected user prompt second; got: {:?}",
            &p[prompts_before_idle..]
        );
    }

    // 4. Test explicit `/flush` command resets session after running flush turn
    // Ensure vendor session is present
    let vs = db
        .get_vendor_session("default".into(), 10001, "mock_acp".into())
        .await
        .unwrap();
    assert!(vs.is_some());

    let prompts_before_manual_flush = captured_prompts.lock().unwrap().len();
    runner
        .handle_telegram_message(make_tg_msg(10001, 5, "/flush"))
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let n = tg_notify.notified();
            if sent_texts
                .lock()
                .unwrap()
                .iter()
                .any(|t| t.contains("Memory flush complete"))
            {
                break;
            }
            n.await;
        }
    })
    .await
    .expect("timed out waiting for /flush completion notice");

    assert_eq!(
        captured_prompts.lock().unwrap().len(),
        prompts_before_manual_flush + 1
    );
    assert!(captured_prompts.lock().unwrap()[prompts_before_manual_flush]
        .contains("Before resetting this session"));
    // Vendor session must be cleared and turn_count reset to 0
    assert!(db
        .get_vendor_session("default".into(), 10001, "mock_acp".into())
        .await
        .unwrap()
        .is_none());
    let reset_sess = db.get_session("default".into(), 10001).await.unwrap().unwrap();
    assert_eq!(reset_sess.turn_count, 0);

    // 5. Verify `/new --flush` also triggers flush when a vendor session exists
    db.upsert_vendor_session(VendorSessionRow {
        profile_name: "default".into(),
        chat_id: 10001,
        backend_id: "mock_acp".into(),
        vendor_session_id: "sess-manual".into(),
        cwd: ws.display().to_string(),
        load_may_fail: false,
        created_at: unix_now(),
        last_used_at: unix_now(),
    })
    .await
    .unwrap();
    let count_before_new_flush = captured_prompts.lock().unwrap().len();
    runner
        .handle_telegram_message(make_tg_msg(10001, 6, "/new --flush"))
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if captured_prompts.lock().unwrap().len() > count_before_new_flush {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("expected /new --flush to dispatch flush prompt");
}

#[tokio::test]
async fn doctor_reports_http_health_and_missing_config_cleanly() {
    let tmp = TempDir::new().unwrap();
    let missing = tmp.path().join("does-not-exist.toml");
    let missing_report = run_doctor(&missing).await;
    assert!(!missing_report.ok);
    assert_eq!(missing_report.fail, 1);
    assert_eq!(missing_report.checks[0].name, "config");
    assert_eq!(missing_report.checks[0].status, CheckStatus::Fail);

    // Spin up a tiny mock `/health` HTTP server and verify doctor checks it as PASS
    let health_app = Router::new().route(
        "/health",
        axum::routing::get(|| async { Json(json!({ "ok": true })) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bind = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        let _ = axum::serve(listener, health_app).await;
    });

    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let secrets = tmp.path().join("secrets.env");
    std::fs::write(&secrets, "TELEGRAM_BOT_TOKEN=abc\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secrets, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let bin = tmp.path().join("cli");
    std::fs::write(&bin, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        format!(
            r#"
[hub]
name = "doc-http"
state_db = {:?}
[security]
allowed_telegram_user_ids = [10001]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []
[http]
enabled = true
bind = {:?}
[backends.b1]
kind = "headless_cli"
protocol = "claude_stream_json"
command = {:?}
[profiles.default]
enabled = true
workspace = {:?}
primary_backend = "b1"
"#,
            tmp.path().join("tau.sqlite").display().to_string(),
            secrets.display().to_string(),
            bind,
            bin.display().to_string(),
            ws.display().to_string(),
        ),
    )
    .unwrap();

    let report = run_doctor(&cfg_path).await;
    assert!(report.ok, "doctor should pass with live /health: {report:?}");
    assert!(report
        .checks
        .iter()
        .any(|c| c.name == "http_health" && c.status == CheckStatus::Pass));
}
