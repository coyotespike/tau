//! Comprehensive unit + integration tests for v0.5.5:
//! Part A: Crash-proof job delivery, shutdown-aware worker exit, empty-output guard,
//!         startup undelivered recovery, and fresh-session compact job context.
//! Part B: 3-layer agent persistence (worker preamble, `[profiles.<name>.persistence]`,
//!         bounded warm-session nudges + `--verify` / `--done-when` / `--max-nudges`,
//!         `--retry-of` lineage, actionable completion injection, orchestrator guidance,
//!         CAPTCHA -> `tau browser` escalation, and active anti-thrash loop watchdog).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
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
use tokio::sync::{watch, Mutex, Notify};

use tau::agy_perms::format_orchestrator_session_note;
use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink,
};
use tau::config::{
    AgyPermissionMode, HttpTokenConfig, ProfilePersistenceConfig, ResolvedConfig, TauConfig,
    MAX_ORCHESTRATOR_RETRIES_CAP, MAX_WORKER_NUDGES_CAP,
};
use tau::db::{unix_now, BackgroundJobRow, Db};
use tau::http::{build_router, HttpState};
use tau::jobs::{
    build_worker_prompt, detect_browser_escalation_for_status, detects_premature_surrender,
    format_fresh_session_job_context, format_job_completion_injection_with_meta,
    is_empty_job_output, parse_worker_stop_tag, DelegateRequest, JobManager, ReconcileOutcome,
    WorkerStopTag, WORKER_PREAMBLE_MARKER,
};
use tau::session::{
    ProfileRunner, SyntheticTurnOutcome, TurnLoopWatchdog, WatchdogAction,
    WORKER_LOOP_PING_PONG_CYCLES, WORKER_LOOP_SOFT_IDENTICAL,
};
use tau::browser::BROWSER_PREAMBLE;
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};
use tau::workspace_docs::render_managed_block_for_version;

// ---------------------------------------------------------------------------
// Test Harnesses: Mock Telegram + Scripted In-Process AgentBackend
// ---------------------------------------------------------------------------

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

#[derive(Debug, Clone)]
struct RecordedPrompt {
    session_id: String,
    resumed: bool,
    text: String,
}

#[derive(Clone)]
enum ScriptedTurn {
    Reply {
        text: String,
        tool_calls: u32,
        stop_reason: StopReason,
        write_file: Option<(String, String)>,
    },
    /// Emit repeated tool labels and wait for `cancel()` (used to test active watchdog).
    LoopToolsUntilCancel {
        tools: Vec<(String, String)>,
    },
    /// Emit a sequence of tool labels and then finish cleanly with a reply.
    EmitToolsThenReply {
        tools: Vec<(String, String)>,
        text: String,
    },
    /// Wait on a gate before completing (used to test in-flight synthetic turns or shutdown).
    WaitThenReply {
        started: Arc<Notify>,
        release: Arc<Notify>,
        text: String,
    },
    /// Emit a zero-side-effect rate-limit error (used to test backend failover & override guards).
    RateLimit {
        message: String,
    },
}

struct ScriptedBackend {
    id: String,
    turns: Mutex<VecDeque<ScriptedTurn>>,
    recorded: Mutex<Vec<RecordedPrompt>>,
    next_sid: AtomicU64,
    cancel_notifies: Mutex<HashMap<String, Arc<Notify>>>,
}

impl ScriptedBackend {
    fn new(id: &str, turns: Vec<ScriptedTurn>) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_string(),
            turns: Mutex::new(turns.into()),
            recorded: Mutex::new(Vec::new()),
            next_sid: AtomicU64::new(1),
            cancel_notifies: Mutex::new(HashMap::new()),
        })
    }

    async fn push_turn(&self, turn: ScriptedTurn) {
        self.turns.lock().await.push_back(turn);
    }

    async fn recorded_prompts(&self) -> Vec<RecordedPrompt> {
        self.recorded.lock().await.clone()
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
        session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        self.recorded.lock().await.push(RecordedPrompt {
            session_id: session.vendor_session_id.clone(),
            resumed: session.resumed,
            text: input.text.clone(),
        });

        let cancel_notify = Arc::new(Notify::new());
        self.cancel_notifies
            .lock()
            .await
            .insert(session.vendor_session_id.clone(), Arc::clone(&cancel_notify));

        let step = self.turns.lock().await.pop_front().unwrap_or(ScriptedTurn::Reply {
            text: format!("DEFAULT_OK: {}", input.text),
            tool_calls: 0,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        });

        match step {
            ScriptedTurn::Reply {
                text,
                tool_calls,
                stop_reason,
                write_file,
            } => {
                for _ in 0..tool_calls {
                    let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                }
                if let Some((rel, content)) = write_file {
                    let _ = std::fs::write(session.workspace.join(rel), content);
                }
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    final_text: text,
                    stop_reason,
                    usage: None,
                });
            }
            ScriptedTurn::LoopToolsUntilCancel { tools } => {
                for (label, sig) in tools {
                    let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                    let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                        label,
                        signature: Some(sig),
                    });
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                let _ = tokio::time::timeout(Duration::from_secs(5), cancel_notify.notified()).await;
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    final_text: String::new(),
                    stop_reason: StopReason::Cancelled,
                    usage: None,
                });
            }
            ScriptedTurn::EmitToolsThenReply { tools, text } => {
                for (label, sig) in tools {
                    let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                    let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                        label,
                        signature: Some(sig),
                    });
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    final_text: text,
                    stop_reason: StopReason::EndTurn,
                    usage: None,
                });
            }
            ScriptedTurn::WaitThenReply {
                started,
                release,
                text,
            } => {
                started.notify_waiters();
                release.notified().await;
                let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                    final_text: text,
                    stop_reason: StopReason::EndTurn,
                    usage: None,
                });
            }
            ScriptedTurn::RateLimit { message } => {
                let _ = sink.control_tx.send(ControlEvent::RateLimited {
                    retry_after_secs: Some(600),
                    message,
                });
            }
        }

        self.cancel_notifies
            .lock()
            .await
            .remove(&session.vendor_session_id);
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

    async fn cancel(&self, session: &SessionHandle) -> Result<bool> {
        if let Some(n) = self
            .cancel_notifies
            .lock()
            .await
            .get(&session.vendor_session_id)
            .cloned()
        {
            n.notify_one();
            return Ok(true);
        }
        Ok(false)
    }

    async fn set_config_option(
        &self,
        _session: &SessionHandle,
        _config_id: &str,
        _value: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn close_session(&self, _session: &SessionHandle) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

fn build_test_config(tmp: &TempDir, extra_persistence_toml: &str) -> (Arc<ResolvedConfig>, std::path::PathBuf) {
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("tau.sqlite");
    let secrets = tmp.path().join("secrets.env");
    std::fs::write(&secrets, "TEST_TG_TOKEN=TESTTOKEN\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secrets, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let toml_str = format!(
        r#"
[hub]
name = "test-hub"
state_db = {:?}
timezone = "UTC"

[security]
allowed_telegram_user_ids = [123456789, -100999888]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[backends.mock_backend]
kind = "acp"
command = "/bin/true"
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]

[profiles.dev]
enabled = true
workspace = {:?}
allowed_workspace_roots = [{:?}]
primary_backend = "mock_backend"
turn_timeout_secs = 60
approval_policy = "auto_sandbox"
job_completion = "orchestrator"
sync_instruction_docs = false

{extra_persistence_toml}

[profiles.dev.telegram]
token_env = "TEST_TG_TOKEN"
default_chat_id = 123456789
stream_edits = false
"#,
        state_db.display().to_string(),
        secrets.display().to_string(),
        ws.display().to_string(),
        tmp.path().display().to_string(),
    );
    let raw: TauConfig = toml::from_str(&toml_str).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    (resolved, ws)
}

fn make_tg_msg(chat_id: i64, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 123456789,
            username: Some("tester".into()),
        }),
        chat: TgChat {
            id: chat_id,
            chat_type: "private".into(),
        },
        text: Some(text.to_string()),
        caption: None,
        document: None,
        photo: None,
        voice: None,
    }
}

async fn wait_job_terminal(db: &Db, job_id: &str, timeout: Duration) -> BackgroundJobRow {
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
        assert!(
            Instant::now() < dl,
            "timed out waiting for job '{job_id}' to reach terminal state"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ===========================================================================
// 1. Unit Tests: Config, Preamble, Stop Tags, Actionable Injection, Docs, Watchdog
// ===========================================================================

#[test]
fn persistence_config_defaults_parsing_and_hard_caps() {
    let def = ProfilePersistenceConfig::default();
    assert!(def.worker_preamble);
    assert_eq!(def.max_worker_nudges, 2);
    assert_eq!(def.effective_max_worker_nudges(), 2);
    assert_eq!(def.max_orchestrator_retries, 2);
    assert_eq!(def.effective_max_orchestrator_retries(), 2);
    assert!(def.require_distinct_approach);
    assert_eq!(def.effective_job_total_timeout_secs(300), 900);
    assert_eq!(def.effective_job_total_timeout_secs(1800), 1800);

    let tmp = TempDir::new().unwrap();
    let (cfg, _) = build_test_config(
        &tmp,
        r#"
[profiles.dev.persistence]
worker_preamble = false
max_worker_nudges = 99
max_orchestrator_retries = 42
job_total_timeout_secs = 1200
require_distinct_approach = false
"#,
    );
    let p = &cfg.raw.profiles["dev"].persistence;
    assert!(!p.worker_preamble);
    assert_eq!(p.effective_max_worker_nudges(), MAX_WORKER_NUDGES_CAP);
    assert_eq!(
        p.effective_max_orchestrator_retries(),
        MAX_ORCHESTRATOR_RETRIES_CAP
    );
    assert_eq!(p.effective_job_total_timeout_secs(60), 1200);
    assert!(!p.require_distinct_approach);
}

#[test]
fn worker_preamble_stop_tags_escalation_and_surrender_heuristics() {
    let cfg = ProfilePersistenceConfig::default();
    let framed = build_worker_prompt(
        "Fix parser bug",
        &cfg,
        Some("cargo test passes"),
        Some("cargo test --locked"),
    );
    assert!(framed.starts_with(WORKER_PREAMBLE_MARKER));
    assert!(framed.contains("[NEEDS_HUMAN: spend | reason]"));
    assert!(framed.contains("[NEEDS_HUMAN: destructive | reason]"));
    assert!(framed.contains("[NEEDS_HUMAN: ambiguous | reason]"));
    assert!(framed.contains("[ESCALATE_BROWSER: reason]"));
    assert!(framed.contains("[EXHAUSTED:"));
    assert!(framed.contains("[Done when: cargo test passes]"));
    assert!(framed.contains("cargo test --locked"));
    assert!(framed.ends_with("Fix parser bug"));
    // No duplicate framing when already present or browser preamble present.
    let double = build_worker_prompt(&framed, &cfg, None, None);
    assert_eq!(double.matches(WORKER_PREAMBLE_MARKER).count(), 1);
    let browser_p = format!("{BROWSER_PREAMBLE}\n\nTASK: reserve item");
    let after_browser = build_worker_prompt(&browser_p, &cfg, None, None);
    assert!(!after_browser.contains(WORKER_PREAMBLE_MARKER));

    // Echoed preamble must NOT false-trigger stop-tag or browser escalation parsers!
    let echoed = format!("ECHO:{framed}");
    assert_eq!(parse_worker_stop_tag(&echoed), None);
    assert_eq!(detect_browser_escalation_for_status("failed", &echoed), None);

    // Explicit stop tags parse cleanly.
    assert_eq!(
        parse_worker_stop_tag("Need approval\n[NEEDS_HUMAN: spend | $49 checkout]"),
        Some(WorkerStopTag::NeedsHuman {
            kind: "spend".into(),
            reason: "$49 checkout".into(),
        })
    );
    assert_eq!(
        parse_worker_stop_tag("Hit wall\n[ESCALATE_BROWSER: Cloudflare Turnstile]"),
        Some(WorkerStopTag::EscalateBrowser(
            "Cloudflare Turnstile".into()
        ))
    );
    assert_eq!(
        parse_worker_stop_tag("Done trying.\n[EXHAUSTED: tried API + CLI + fallback]"),
        Some(WorkerStopTag::Exhausted(
            "tried API + CLI + fallback".into()
        ))
    );

    // CAPTCHA / browser-gate detection: explicit tag always; prose blocker only when the
    // worker failed/stalled (a completed report that mentions CAPTCHAs never escalates).
    assert_eq!(
        detect_browser_escalation_for_status(
            "failed",
            "Blocked by reCAPTCHA on the reservation page."
        ),
        Some("recaptcha".into())
    );
    assert_eq!(
        detect_browser_escalation_for_status(
            "timed_out",
            "Page showed Verify you are human challenge and stopped."
        ),
        Some("verify you are human".into())
    );
    assert_eq!(
        detect_browser_escalation_for_status(
            "completed",
            "Blocked by reCAPTCHA on the reservation page."
        ),
        None
    );
    assert_eq!(
        detect_browser_escalation_for_status(
            "failed",
            "Documented captcha configuration in README."
        ),
        None
    );

    // Premature surrender heuristic is conservative.
    assert!(detects_premature_surrender(
        "The build failed with exit 1. Would you like me to try another approach?"
    ));
    assert!(detects_premature_surrender(
        "Curl returned 403. Should I try using the API endpoint instead?"
    ));
    assert!(!detects_premature_surrender(
        "All 42 tests passed cleanly."
    ));
    assert!(!detects_premature_surrender(
        "Requires payment. Would you like me to proceed?\n[NEEDS_HUMAN: spend | $10 fee]"
    ));
    assert!(is_empty_job_output(""));
    assert!(is_empty_job_output("   "));
    assert!(is_empty_job_output("(no text response)"));
    assert!(is_empty_job_output("(no output)"));
    assert!(!is_empty_job_output("ok"));
}

#[test]
fn actionable_completion_injection_and_orchestrator_guidance_cover_retry_and_browser() {
    // 1. Clean completed job -> no extra retry action line.
    let ok_inj = format_job_completion_injection_with_meta(
        "dev",
        "job-ok1",
        "completed",
        10,
        "Run tests",
        Some("/tmp/ws/.tau-jobs/job-ok1.md"),
        "All green.",
        1,
        2,
    );
    assert!(!ok_inj.contains("[Action:"));

    // 2. Failed job on attempt 1 of max_retries=2 (1/3) -> re-delegate with --retry-of.
    let fail_inj = format_job_completion_injection_with_meta(
        "dev",
        "job-fail1",
        "failed",
        12,
        "Fetch metrics",
        None,
        "HTTP 503 upstream timeout",
        1,
        2,
    );
    assert!(fail_inj.contains("attempt 1/3"));
    assert!(fail_inj.contains("--retry-of job-fail1"));
    assert!(fail_inj.contains("do not ask the user whether to retry"));

    // 3. Budget exhausted on attempt 3/3 -> report root cause, no more blind retries.
    let exhausted_inj = format_job_completion_injection_with_meta(
        "dev",
        "job-fail3",
        "failed",
        15,
        "Fetch metrics",
        None,
        "Still failing",
        3,
        2,
    );
    assert!(exhausted_inj.contains("retry budget exhausted (3/3)"));

    // 4. CAPTCHA / [ESCALATE_BROWSER: ...] -> immediate tau browser re-delegation.
    let captcha_inj = format_job_completion_injection_with_meta(
        "dev",
        "job-cap1",
        "completed",
        8,
        "Reserve item",
        None,
        "Hit Turnstile gate.\n[ESCALATE_BROWSER: Cloudflare Turnstile on reservation form]",
        1,
        2,
    );
    assert!(captcha_inj.contains("tau browser --profile dev"));
    assert!(captcha_inj.contains("--retry-of job-cap1"));
    assert!(captcha_inj.contains("Do NOT stop or ask the user"));

    // 5. Real hard-stop boundary -> stop and ask human.
    let human_inj = format_job_completion_injection_with_meta(
        "dev",
        "job-pay1",
        "completed",
        5,
        "Upgrade tier",
        None,
        "Ready to pay.\n[NEEDS_HUMAN: spend | $99/mo subscription]",
        1,
        2,
    );
    assert!(human_inj.contains("hard-stop boundary (spend)"));

    // 6. Managed workspace docs & fresh orchestrator session note include persistence & browser rules.
    let tmp = TempDir::new().unwrap();
    let (cfg, _) = build_test_config(
        &tmp,
        r#"
[profiles.dev.permissions]
mode = "orchestrator"
"#,
    );
    let block = render_managed_block_for_version(&cfg, "dev", &cfg.raw.profiles["dev"], "0.5.5");
    assert!(block.contains("Persistence & auto-recovery"));
    assert!(block.contains("--retry-of <job_id>"));
    assert!(block.contains("tau browser --profile dev"));
    assert!(block.contains("[ESCALATE_BROWSER:"));
    assert!(block.contains("real spend/payment"));

    let note = format_orchestrator_session_note("dev", Some(AgyPermissionMode::Trusted));
    assert!(note.contains("tau delegate --profile dev"));
    assert!(note.contains("tau browser --profile dev"));
    assert!(note.contains("Tool dialect:"));
}

#[test]
fn fresh_session_job_context_returns_none_when_empty_and_formats_compact_lines() {
    let now = 2_000_000;
    assert_eq!(format_fresh_session_job_context(&[], now), None);

    let rows = vec![
        BackgroundJobRow {
            job_id: "job-active1".into(),
            profile_name: "dev".into(),
            chat_id: 123456789,
            thread_id: None,
            backend_id: "mock".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Check inventory".into(),
            status: "running".into(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: now - 14,
            started_at: Some(now - 14),
            finished_at: None,
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        },
        BackgroundJobRow {
            job_id: "job-fail001".into(),
            profile_name: "dev".into(),
            chat_id: 123456789,
            thread_id: None,
            backend_id: "mock".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Reserve board".into(),
            status: "failed".into(),
            result_path: None,
            result_preview: Some("(no text response)".into()),
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: now - 243,
            started_at: Some(now - 243),
            finished_at: Some(now - 180),
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        },
    ];
    let rendered = format_fresh_session_job_context(&rows, now).unwrap();
    assert!(rendered.starts_with("[Recent background jobs (active + last 2h):"));
    assert!(rendered.contains("job-active1 | running (14s)"));
    assert!(rendered.contains("job-fail001 | failed (3m ago, 1m, undelivered)"));
    assert!(rendered.contains("-> (no text response)"));
    assert!(rendered.ends_with("Inspect full output via `tau job show <id>` or `.tau-jobs/<id>.md`.]"));
}

#[test]
fn worker_anti_thrash_watchdog_detects_identical_and_ping_pong_then_hard_aborts() {
    // 1. Identical repeats -> SoftPivot at 4x, then HardAbort at next 4x.
    let mut wd = TurnLoopWatchdog::new_worker(false);
    for _ in 0..(WORKER_LOOP_SOFT_IDENTICAL - 1) {
        assert_eq!(
            wd.observe_worker_tool_with_signature("run_command", Some("run_command|ls"), 0),
            None
        );
    }
    let soft = wd.observe_worker_tool_with_signature("run_command", Some("run_command|ls"), 0);
    assert!(matches!(soft, Some(WatchdogAction::SoftPivot { .. })));

    // After soft pivot, next 3 repeats are below threshold; 4th triggers HardAbort.
    for _ in 0..(WORKER_LOOP_SOFT_IDENTICAL - 1) {
        assert_eq!(
            wd.observe_worker_tool_with_signature("run_command", Some("run_command|ls"), 0),
            None
        );
    }
    let hard = wd.observe_worker_tool_with_signature("run_command", Some("run_command|ls"), 0);
    assert!(matches!(hard, Some(WatchdogAction::HardAbort { .. })));

    // 2. A-B-A-B-A-B ping-pong cycles -> SoftPivot at 3 cycles, then HardAbort on next 3 cycles.
    let mut wd_pp = TurnLoopWatchdog::new_worker(false);
    for i in 0..(WORKER_LOOP_PING_PONG_CYCLES * 2 - 1) {
        let (lbl, sig) = if i % 2 == 0 {
            ("tool_a", "sig_a")
        } else {
            ("tool_b", "sig_b")
        };
        assert_eq!(
            wd_pp.observe_worker_tool_with_signature(lbl, Some(sig), 0),
            None
        );
    }
    let soft_pp = wd_pp.observe_worker_tool_with_signature("tool_b", Some("sig_b"), 0);
    assert!(matches!(
        soft_pp,
        Some(WatchdogAction::SoftPivot { ref reason, .. }) if reason.contains("ping-pong")
    ));

    // Meaningful text progress resets window cleanly.
    assert_eq!(
        wd_pp.observe_worker_tool_with_signature("tool_a", Some("sig_a"), 0),
        None
    );
    assert_eq!(
        wd_pp.observe_worker_tool_with_signature("tool_b", Some("sig_b"), 250),
        None
    );
    // Distinct advancing slices never false-trigger.
    for slice in 0..8 {
        assert_eq!(
            wd_pp.observe_worker_tool_with_signature(
                "read_file",
                Some(&format!("read_file|slice-{slice}")),
                250
            ),
            None
        );
    }
}

// ===========================================================================
// 2. Integration Tests: Part A (Empty Guard, Shutdown, Delivery, Recovery, Fresh Context)
// ===========================================================================

#[tokio::test]
async fn part_a_empty_output_guard_retries_once_on_zero_tools_and_fails_loud_after_tools() {
    let tmp = TempDir::new().unwrap();
    let (cfg, _ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    // Case 1: Empty with 0 tool calls -> retries ONCE on a fresh session and succeeds!
    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            ScriptedTurn::Reply {
                text: String::new(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            ScriptedTurn::Reply {
                text: "Recovered on fresh retry!".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());
    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let acc1 = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Empty once then recover".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let row1 = wait_job_terminal(&db, &acc1.job_id, Duration::from_secs(5)).await;
    assert_eq!(row1.status, "completed");
    assert!(row1
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("Recovered on fresh retry!"));
    let prompts1 = backend.recorded_prompts().await;
    assert_eq!(prompts1.len(), 2);
    assert_ne!(
        prompts1[0].session_id, prompts1[1].session_id,
        "0-tool empty retry must open a fresh session"
    );

    // Case 2: Empty twice with 0 tool calls -> marked `failed` (never `completed`)!
    backend
        .push_turn(ScriptedTurn::Reply {
            text: String::new(),
            tool_calls: 0,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        })
        .await;
    backend
        .push_turn(ScriptedTurn::Reply {
            text: "(no text response)".into(),
            tool_calls: 0,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        })
        .await;
    let acc2 = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Always empty zero tools".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let row2 = wait_job_terminal(&db, &acc2.job_id, Duration::from_secs(5)).await;
    assert_eq!(row2.status, "failed");
    assert!(row2
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("after retry (0 tool calls)"));

    // Case 3: Empty after tool_calls > 0 -> sends 1-shot warm-session summary nudge (never cold-replays
    // original prompt); if the warm nudge also returns empty, fails loud immediately!
    let before_count = backend.recorded_prompts().await.len();
    backend
        .push_turn(ScriptedTurn::Reply {
            text: String::new(),
            tool_calls: 2,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        })
        .await;
    backend
        .push_turn(ScriptedTurn::Reply {
            text: String::new(),
            tool_calls: 0,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        })
        .await;
    let acc3 = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Empty after side-effecting tools".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let row3 = wait_job_terminal(&db, &acc3.job_id, Duration::from_secs(5)).await;
    assert_eq!(row3.status, "failed");
    assert!(row3
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("after 2 tool call(s)"));
    let recorded = backend.recorded_prompts().await;
    assert_eq!(
        recorded.len(),
        before_count + 2,
        "must send exactly 1 warm summary nudge when tool_calls > 0 and fail loud if still empty"
    );
    assert_eq!(
        recorded[before_count + 1].session_id,
        recorded[before_count].session_id,
        "follow-up must stay on the same warm session (never cold-replay on a fresh session)"
    );
    assert!(
        recorded[before_count + 1]
            .text
            .contains("without outputting a final text summary"),
        "follow-up must be a warm summary nudge, never a cold replay of initial prompt: {:?}",
        recorded[before_count + 1].text
    );

    tg.handle.abort();
}

#[tokio::test]
async fn part_a_shutdown_aware_worker_marks_interrupted_and_skips_in_process_delivery() {
    let tmp = TempDir::new().unwrap();
    let (cfg, _ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![ScriptedTurn::WaitThenReply {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
            text: String::new(), // simulates agy replying empty on SIGTERM
        }],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    jobs.set_shutdown_rx(shutdown_rx);

    let _runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "In-flight worker during restart".into(),
            attachments: vec![],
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

    started.notified().await;
    // Simulate daemon shutdown starting before worker turn returns empty.
    let _ = shutdown_tx.send(true);
    release.notify_waiters();

    let row = wait_job_terminal(&db, &acc.job_id, Duration::from_secs(5)).await;
    assert_eq!(row.status, "interrupted");
    assert!(!row.delivered_to_chat);
    assert!(!row.injected_to_context);
    assert!(row.notify);
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        tg.sent_texts().await.is_empty(),
        "shutdown-interrupted job must skip in-process delivery (deferred to startup reconciliation)"
    );

    tg.handle.abort();
}

#[tokio::test]
async fn part_a_crash_proof_delivery_no_premature_injected_empty_and_no_reply_guards_and_startup_recovery()
{
    let tmp = TempDir::new().unwrap();
    let (cfg, ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let synth_started = Arc::new(Notify::new());
    let synth_release = Arc::new(Notify::new());
    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            // 1. Synthetic turn for job-inflight waits so we can verify DB still has injected=0!
            ScriptedTurn::WaitThenReply {
                started: Arc::clone(&synth_started),
                release: Arc::clone(&synth_release),
                text: "Orchestrator summary delivered".into(),
            },
            // 2. Synthetic turn returning empty "(no text response)" -> MUST fallback to direct Telegram!
            ScriptedTurn::Reply {
                text: String::new(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            // 3. Synthetic turn returning NO_REPLY on a FAILED job -> MUST override & fallback to Telegram!
            ScriptedTurn::Reply {
                text: "NO_REPLY".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());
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
    // Seed job-inflight as terminal undelivered.
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-inflight".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "In-flight check".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("Done".into()),
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 10,
        started_at: Some(now - 9),
        finished_at: Some(now - 1),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    let rx1 = runner
        .inject_job_completion_turn(
            "job-inflight".into(),
            123456789,
            None,
            "[Background job job-inflight completed in 8s] In-flight check\nDone".into(),
            "✅ Direct fallback".into(),
        )
        .await;
    synth_started.notified().await;

    // While synthetic turn is in-flight, SQLite MUST still have injected_to_context = false & delivered = false!
    let mid_row = db
        .get_background_job("job-inflight".into())
        .await
        .unwrap()
        .unwrap();
    assert!(
        !mid_row.injected_to_context && !mid_row.delivered_to_chat,
        "must NOT flip injected_to_context=1 prematurely before delivery succeeds!"
    );

    synth_release.notify_waiters();
    assert_eq!(rx1.await.unwrap(), SyntheticTurnOutcome::Replied);
    let post_row = db
        .get_background_job("job-inflight".into())
        .await
        .unwrap()
        .unwrap();
    assert!(post_row.delivered_to_chat && post_row.injected_to_context);

    // Case 2: Empty synthetic reply falls back to direct Telegram message (never SuppressedNoReply!).
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-empty-synth".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Empty synth task".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("Finished".into()),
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
    let rx2 = runner
        .inject_job_completion_turn(
            "job-empty-synth".into(),
            123456789,
            None,
            "[Background job job-empty-synth completed in 3s] Empty synth task\nFinished".into(),
            "DIRECT_FALLBACK_EMPTY_SYNTH".into(),
        )
        .await;
    assert_eq!(
        rx2.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: true }
    );
    tg.wait_for_text_containing("DIRECT_FALLBACK_EMPTY_SYNTH", Duration::from_secs(3))
        .await;

    // Case 3: NO_REPLY on a failed job MUST NOT suppress the alert!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-fail-noreply".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Failed job alert".into(),
        status: "failed".into(),
        result_path: None,
        result_preview: Some("Boom".into()),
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
    let rx3 = runner
        .inject_job_completion_turn(
            "job-fail-noreply".into(),
            123456789,
            None,
            "[Background job job-fail-noreply failed in 3s] Failed job alert\nBoom".into(),
            "DIRECT_FALLBACK_FAILED_ALERT".into(),
        )
        .await;
    assert_eq!(
        rx3.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: true }
    );
    tg.wait_for_text_containing("DIRECT_FALLBACK_FAILED_ALERT", Duration::from_secs(3))
        .await;

    // Case 4: Startup undelivered-job recovery replays recent notify=1 undelivered terminal job
    // (preserving thread_id) and skips notify=0, cancelled, and >24h old jobs!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-undeliv-ok".into(),
        profile_name: "dev".into(),
        chat_id: -100999888,
        thread_id: Some(88),
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Crash mid-delivery".into(),
        status: "failed".into(),
        result_path: None,
        result_preview: Some("REPLAYED_CRASH_FAILURE".into()),
        delivered_to_chat: false,
        injected_to_context: true, // even if an older binary flipped this prematurely!
        created_at: now - 60,
        started_at: Some(now - 55),
        finished_at: Some(now - 30),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    // Should be skipped: notify=false
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-silent-skip".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Silent job".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("SILENT_BODY".into()),
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 40,
        started_at: Some(now - 39),
        finished_at: Some(now - 20),
        notify: false,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    // Should be skipped: >24h old
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-stale-old".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Ancient job".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("OLD_BODY".into()),
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 90_000,
        started_at: Some(now - 89_990),
        finished_at: Some(now - 89_900),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    // Should be skipped: cancelled
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-cancelled-skip".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Cancelled job".into(),
        status: "cancelled".into(),
        result_path: None,
        result_preview: Some("Cancelled".into()),
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 30,
        started_at: Some(now - 29),
        finished_at: Some(now - 10),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    backend
        .push_turn(ScriptedTurn::Reply {
            text: "REPLAYED_CRASH_FAILURE_DELIVERED".into(),
            tool_calls: 0,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        })
        .await;

    let reconciled = jobs.reconcile_on_startup().await.unwrap();
    assert_eq!(reconciled.len(), 1);
    assert_eq!(reconciled[0].row.job_id, "job-undeliv-ok");
    assert!(matches!(
        reconciled[0].outcome,
        ReconcileOutcome::UndeliveredTerminal { ref status, .. } if status == "failed"
    ));
    let sent = tg
        .wait_for_text_containing("REPLAYED_CRASH_FAILURE_DELIVERED", Duration::from_secs(5))
        .await;
    assert_eq!(sent["chat_id"].as_i64(), Some(-100999888));
    assert_eq!(sent["message_thread_id"].as_i64(), Some(88));

    let recovered = db
        .get_background_job("job-undeliv-ok".into())
        .await
        .unwrap()
        .unwrap();
    assert!(recovered.delivered_to_chat && recovered.injected_to_context);

    tg.handle.abort();
}

#[tokio::test]
async fn shutdown_guard_skips_direct_job_fallbacks_during_daemon_exit() {
    let tmp = TempDir::new().unwrap();
    let (cfg, ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![ScriptedTurn::WaitThenReply {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
            text: "   ".into(),
        }],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());

    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    jobs.set_shutdown_rx(shutdown_rx);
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
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-shutdown-race".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Long background report".into(),
        status: "completed".into(),
        result_path: Some(ws.join(".tau-jobs/job-shutdown-race.md").display().to_string()),
        result_preview: Some("Finished".into()),
        delivered_to_chat: false,
        injected_to_context: false,
        created_at: now - 10,
        started_at: Some(now - 9),
        finished_at: Some(now - 1),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // Case 1: Mid-turn shutdown race — synthetic completion turn is in-flight when SIGTERM/shutdown
    // triggers, then returns empty text. Must NOT fire `send_direct_job_fallbacks`.
    let rx = runner
        .inject_job_completion_turn(
            "job-shutdown-race".into(),
            123456789,
            None,
            "[Background job job-shutdown-race completed in 8s] Long background report\nFinished"
                .into(),
            "SHOULD_NEVER_POST_DURING_SHUTDOWN".into(),
        )
        .await;
    started.notified().await;
    let _ = shutdown_tx.send(true);
    release.notify_one();

    assert_eq!(
        rx.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: false },
        "mid-turn shutdown guard must skip send_direct_job_fallbacks"
    );

    // Case 2: Subsequent synthetic turn arriving while shutdown is already active also skips fallback.
    let rx2 = runner
        .inject_job_completion_turn(
            "job-shutdown-race".into(),
            123456789,
            None,
            "[Background job job-shutdown-race completed in 8s] Long background report\nFinished"
                .into(),
            "SHOULD_ALSO_NEVER_POST_DURING_SHUTDOWN".into(),
        )
        .await;
    assert_eq!(
        rx2.await.unwrap(),
        SyntheticTurnOutcome::FallbackDirect { delivered: false },
        "pre-turn shutdown guard must skip send_direct_job_fallbacks"
    );

    // Zero Telegram messages should have been posted, and the DB row must stay undelivered for boot reconciliation.
    assert!(
        tg.sent_texts().await.is_empty(),
        "no direct fallback message may be sent during shutdown; got: {:?}",
        tg.sent_texts().await
    );
    let row = db
        .get_background_job("job-shutdown-race".into())
        .await
        .unwrap()
        .unwrap();
    assert!(!row.delivered_to_chat && !row.injected_to_context);

    tg.handle.abort();
}

#[tokio::test]
async fn part_a_fresh_session_compact_job_context_skips_idle_resumed_and_already_bridged() {
    let tmp = TempDir::new().unwrap();
    let (cfg, ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            ScriptedTurn::Reply {
                text: "reply-1".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            ScriptedTurn::Reply {
                text: "reply-2".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            ScriptedTurn::Reply {
                text: "reply-3".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());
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

    // 1. Idle fresh session (0 jobs in DB) -> ZERO extra job-context tokens!
    runner
        .handle_telegram_message(make_tg_msg(123456789, 1, "hello idle"))
        .await;
    tg.wait_for_text_containing("reply-1", Duration::from_secs(3))
        .await;
    let p1 = &backend.recorded_prompts().await[0];
    assert!(!p1.text.contains("[Recent background jobs"));

    // Seed two jobs: one already delivered/injected within 2h, and one uninjected (will be bridged).
    let now = unix_now();
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-recent2h".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Already delivered 2h job".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("All ok".into()),
        delivered_to_chat: true,
        injected_to_context: true,
        created_at: now - 300,
        started_at: Some(now - 295),
        finished_at: Some(now - 200),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-unbridged".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Will be context bridged".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("Done".into()),
        delivered_to_chat: true,
        injected_to_context: false,
        created_at: now - 60,
        started_at: Some(now - 55),
        finished_at: Some(now - 10),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();

    // 2. Resumed session turn -> does NOT inject [Recent background jobs] (only context bridge for unbridged).
    runner
        .handle_telegram_message(make_tg_msg(123456789, 2, "follow up resumed"))
        .await;
    tg.wait_for_text_containing("reply-2", Duration::from_secs(3))
        .await;
    let p2 = &backend.recorded_prompts().await[1];
    assert!(p2.resumed);
    assert!(!p2.text.contains("[Recent background jobs"));

    // Reset session via /new -> next turn is opened_fresh = true!
    // Also insert another uninjected job so we verify already-bridged exclusion on fresh turn!
    db.insert_background_job(BackgroundJobRow {
        job_id: "job-bridged-now".into(),
        profile_name: "dev".into(),
        chat_id: 123456789,
        thread_id: None,
        backend_id: "mock_backend".into(),
        workspace: ws.display().to_string(),
        prompt_preview: "Bridged right now".into(),
        status: "completed".into(),
        result_path: None,
        result_preview: Some("Ready".into()),
        delivered_to_chat: true,
        injected_to_context: false,
        created_at: now - 20,
        started_at: Some(now - 19),
        finished_at: Some(now - 5),
        notify: true,
        parent_job_id: None,
        attempt: 1,
        ..Default::default()
    })
    .await
    .unwrap();
    runner
        .handle_telegram_message(make_tg_msg(123456789, 3, "/new"))
        .await;
    tg.wait_for_text_containing("Started a fresh conversation", Duration::from_secs(3))
        .await;

    runner
        .handle_telegram_message(make_tg_msg(123456789, 4, "is pi reserved?"))
        .await;
    tg.wait_for_text_containing("reply-3", Duration::from_secs(3))
        .await;
    let p3 = &backend.recorded_prompts().await[2];
    assert!(!p3.resumed);
    assert!(
        p3.text.contains("[Recent background jobs (active + last 2h):"),
        "fresh interactive turn must include compact recent job context; got:\n{}",
        p3.text
    );
    assert!(p3.text.contains("job-recent2h"));
    assert!(p3.text.contains("job-unbridged"));
    // `job-bridged-now` was bridged via `[Background job job-bridged-now ...]` in the same turn,
    // so it must NOT be duplicated inside `[Recent background jobs ...]`.
    let recent_block = p3
        .text
        .split("[Recent background jobs (active + last 2h):")
        .nth(1)
        .unwrap()
        .split(']')
        .next()
        .unwrap();
    assert!(
        !recent_block.contains("job-bridged-now"),
        "already-bridged job must not be duplicated in fresh-session block; got:\n{recent_block}"
    );

    tg.handle.abort();
}

// ===========================================================================
// 3. Integration Tests: Part B (Verify/Nudge Loop, Stop Tags, Lineage, Active Watchdog)
// ===========================================================================

#[tokio::test]
async fn part_b_verify_nudge_premature_surrender_stop_tag_and_retry_of_lineage_via_http() {
    let tmp = TempDir::new().unwrap();
    let (cfg, ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            // Job 1 (--verify): Turn 1 writes "bad" -> verify fails -> warm-session nudge -> Turn 2 writes "ok" -> verify passes!
            ScriptedTurn::Reply {
                text: "Attempted first fix".into(),
                tool_calls: 1,
                stop_reason: StopReason::EndTurn,
                write_file: Some(("status.txt".into(), "bad".into())),
            },
            ScriptedTurn::Reply {
                text: "Applied distinct second fix".into(),
                tool_calls: 1,
                stop_reason: StopReason::EndTurn,
                write_file: Some(("status.txt".into(), "ok".into())),
            },
            // Job 2 (premature surrender): Turn 1 asks permission -> warm-session nudge -> Turn 2 finishes!
            ScriptedTurn::Reply {
                text: "Curl failed with 403. Would you like me to try the fallback API?".into(),
                tool_calls: 1,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            ScriptedTurn::Reply {
                text: "Used fallback API and verified 200 OK.".into(),
                tool_calls: 1,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
            // Job 3 (explicit [NEEDS_HUMAN: spend | ...] tag): MUST bypass nudges (1 turn only)!
            ScriptedTurn::Reply {
                text: "Checkout needs $29 payment. Would you like me to pay?\n[NEEDS_HUMAN: spend | $29 order]".into(),
                tool_calls: 0,
                stop_reason: StopReason::EndTurn,
                write_file: None,
            },
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());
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

    let mut runners = HashMap::new();
    runners.insert("dev".to_string(), Arc::clone(&runner));
    let tok_cfg = HttpTokenConfig {
        name: "dev-tok".into(),
        token_env: "TAU_TEST_TOK".into(),
        profiles: vec!["dev".into()],
        targets: vec!["delegate".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let host_str = format!("127.0.0.1:{}", addr.port());
    let app = build_router(
        HttpState {
            config: Arc::clone(&cfg),
            db: db.clone(),
            runners: Arc::new(runners),
            allowed_hosts: vec![host_str.clone()],
            scoped_tokens: vec![(tok_cfg, "sec-123".into())],
        },
        65_536,
    );
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{host_str}");

    // 1. POST /delegate with verify_cmd + done_when + max_nudges
    let r1 = client
        .post(format!("{base}/delegate"))
        .header("Authorization", "Bearer sec-123")
        .json(&json!({
            "profile": "dev",
            "prompt": "Make status.txt contain ok",
            "notify": false,
            "verify_cmd": "grep -qx ok status.txt",
            "done_when": "status.txt equals ok",
            "max_nudges": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), reqwest::StatusCode::ACCEPTED);
    let j1_id = r1.json::<Value>().await.unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let row1 = wait_job_terminal(&db, &j1_id, Duration::from_secs(5)).await;
    assert_eq!(row1.status, "completed");
    assert_eq!(row1.attempt, 1);
    assert_eq!(row1.parent_job_id, None);
    assert_eq!(std::fs::read_to_string(ws.join("status.txt")).unwrap(), "ok");
    let rec1 = backend.recorded_prompts().await;
    assert_eq!(rec1.len(), 2);
    assert_eq!(
        rec1[0].session_id, rec1[1].session_id,
        "verify nudge must reuse the exact same warm SessionHandle"
    );
    assert!(rec1[1].text.contains("Verification failed"));
    assert!(rec1[1].text.contains("Done when: status.txt equals ok"));

    // 2. POST /delegate with retry_of = j1_id (also tests premature-surrender nudge!)
    let r2 = client
        .post(format!("{base}/delegate"))
        .header("Authorization", "Bearer sec-123")
        .json(&json!({
            "profile": "dev",
            "prompt": "Fetch report via API",
            "notify": false,
            "retry_of": j1_id
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), reqwest::StatusCode::ACCEPTED);
    let j2_id = r2.json::<Value>().await.unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let row2 = wait_job_terminal(&db, &j2_id, Duration::from_secs(5)).await;
    assert_eq!(row2.status, "completed");
    assert_eq!(row2.parent_job_id.as_deref(), Some(j1_id.as_str()));
    assert_eq!(row2.attempt, 2);
    assert!(row2
        .result_preview
        .as_deref()
        .unwrap_or("")
        .contains("Used fallback API"));
    let rec2 = backend.recorded_prompts().await;
    assert_eq!(rec2.len(), 4);
    assert_eq!(rec2[2].session_id, rec2[3].session_id);
    assert!(rec2[3]
        .text
        .contains("do not ask the user for confirmation on routine retries"));

    // 3. POST /delegate with retry_of = j2_id (attempt 3) + [NEEDS_HUMAN: spend] short-circuits nudges!
    let r3 = client
        .post(format!("{base}/delegate"))
        .header("Authorization", "Bearer sec-123")
        .json(&json!({
            "profile": "dev",
            "prompt": "Complete paid order",
            "notify": false,
            "retry_of": j2_id
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), reqwest::StatusCode::ACCEPTED);
    let j3_id = r3.json::<Value>().await.unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let row3 = wait_job_terminal(&db, &j3_id, Duration::from_secs(5)).await;
    assert_eq!(row3.status, "completed");
    assert_eq!(row3.parent_job_id.as_deref(), Some(j2_id.as_str()));
    assert_eq!(row3.attempt, 3);
    assert_eq!(
        backend.recorded_prompts().await.len(),
        5,
        "[NEEDS_HUMAN: ...] must immediately short-circuit nudges"
    );

    srv.abort();
    tg.handle.abort();
}

#[tokio::test]
async fn part_b_active_anti_thrash_watchdog_pivots_once_then_hard_aborts_with_loop_detected() {
    let tmp = TempDir::new().unwrap();
    let (cfg, _ws) = build_test_config(&tmp, "");
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let ping_pong_tools: Vec<(String, String)> = (0..6)
        .map(|i| {
            if i % 2 == 0 {
                ("curl_a".into(), "curl_a|same".into())
            } else {
                ("curl_b".into(), "curl_b|same".into())
            }
        })
        .collect();
    let repeated_tools: Vec<(String, String)> = (0..4)
        .map(|_| ("retry_c".into(), "retry_c|same".into()))
        .collect();

    let backend = ScriptedBackend::new(
        "mock_backend",
        vec![
            // Turn 1: A-B-A-B-A-B ping-pong -> SoftPivot steers warm session!
            ScriptedTurn::LoopToolsUntilCancel {
                tools: ping_pong_tools,
            },
            // Turn 2 (after pivot steer): repeats C 4x -> HardAbort with loop_detected!
            ScriptedTurn::LoopToolsUntilCancel {
                tools: repeated_tools,
            },
        ],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), backend.clone());
    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Thrashing worker test".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(2),
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let row = wait_job_terminal(&db, &acc.job_id, Duration::from_secs(8)).await;
    assert_eq!(row.status, "failed");
    assert!(
        row.result_preview
            .as_deref()
            .unwrap_or("")
            .contains("loop_detected"),
        "hard watchdog abort must report loop_detected; got: {:?}",
        row.result_preview
    );

    let rec = backend.recorded_prompts().await;
    assert_eq!(
        rec.len(),
        2,
        "must execute exactly 1 soft pivot steer then hard-abort on second loop"
    );
    assert_eq!(
        rec[0].session_id, rec[1].session_id,
        "soft pivot steer must continue on the same warm session"
    );
    assert!(rec[1].text.contains("Loop detected"));
    assert!(rec[1].text.contains("fundamentally different approach"));

    tg.handle.abort();
}

// ===========================================================================
// Backend override validation, failover isolation, worker failover order,
// and persisting `used_backend` back to `background_jobs.backend_id`.
// ===========================================================================

#[tokio::test]
async fn delegate_backend_override_validates_origin_disables_failover_and_worker_failover_persists_used_backend() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("tau.sqlite");

    let raw_toml = format!(
        r#"
[hub]
name = "override-test"
state_db = {:?}

[security]
allowed_telegram_user_ids = [123456789]
forbidden_workspace_prefixes = ["~/.ssh", "~/.gemini"]

[backends.chat_low]
kind = "acp"
command = "/usr/local/bin/agy"
allowed_origins = ["telegram", "delegate", "trigger"]

[backends.worker_high]
kind = "acp"
command = "/usr/local/bin/agy"
allowed_origins = ["telegram", "delegate", "trigger"]

[backends.fallback_sonnet]
kind = "acp"
command = "/usr/local/bin/agy"
allowed_origins = ["telegram", "delegate", "trigger"]

[backends.telegram_only]
kind = "acp"
command = "/usr/local/bin/agy"
allowed_origins = ["telegram"]

[profiles.dev]
enabled = true
workspace = {:?}
primary_backend = "chat_low"
worker_backend = "worker_high"
fallback_backends = ["fallback_sonnet"]
turn_timeout_secs = 60

[profiles.dev.telegram]
token_env = "BOT_TOKEN"
default_chat_id = 123456789
"#,
        state_db.display().to_string(),
        ws.display().to_string(),
    );
    let raw: TauConfig = toml::from_str(&raw_toml).unwrap();
    let cfg = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let chat_low = ScriptedBackend::new("chat_low", vec![]);
    let worker_high = ScriptedBackend::new(
        "worker_high",
        vec![
            // Turn 1: explicit override hits 429 -> must NOT silently fail over
            ScriptedTurn::RateLimit {
                message: "429 quota exhausted on worker_high".into(),
            },
            // Turn 2: default worker job hits 429 -> must fail over to fallback_sonnet (NOT chat_low!)
            ScriptedTurn::RateLimit {
                message: "429 quota exhausted on worker_high again".into(),
            },
        ],
    );
    let fallback_sonnet = ScriptedBackend::new(
        "fallback_sonnet",
        vec![ScriptedTurn::Reply {
            text: "Handled by fallback_sonnet cleanly.".into(),
            tool_calls: 1,
            stop_reason: StopReason::EndTurn,
            write_file: None,
        }],
    );
    let telegram_only = ScriptedBackend::new("telegram_only", vec![]);

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("chat_low".into(), chat_low.clone());
    backends.insert("worker_high".into(), worker_high.clone());
    backends.insert("fallback_sonnet".into(), fallback_sonnet.clone());
    backends.insert("telegram_only".into(), telegram_only.clone());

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

    // 1. Direct JobManager::submit rejects backend_override that does not allow origin "delegate".
    let err = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Should be rejected".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: Some("telegram_only".into()),
            backend_pinned: true,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .expect_err("JobManager::submit must reject backend not allowing origin delegate");
    assert!(
        err.to_string()
            .contains("backend \"telegram_only\" does not allow origin \"delegate\""),
        "unexpected submit error: {err}"
    );

    // 2. HTTP POST /delegate fails fast with HTTP 403 when backend_override disallows "delegate".
    let mut runners = HashMap::new();
    runners.insert("dev".to_string(), Arc::clone(&runner));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let host_str = format!("127.0.0.1:{}", addr.port());
    let app = build_router(
        HttpState {
            config: Arc::clone(&cfg),
            db: db.clone(),
            runners: Arc::new(runners),
            scoped_tokens: vec![(
                HttpTokenConfig {
                    name: "local".into(),
                    token_env: "LOCAL_TOK".into(),
                    profiles: vec!["dev".into()],
                    targets: vec!["delegate".into()],
                    allow_quiet_hours_override: false,
                    side_effectful: false,
                },
                "secret-delegate-token".into(),
            )],
            allowed_hosts: vec![host_str.clone()],
        },
        65_536,
    );
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{host_str}/delegate"))
        .header("Authorization", "Bearer secret-delegate-token")
        .json(&json!({
            "profile": "dev",
            "prompt": "Try telegram_only backend",
            "backend": "telegram_only"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);
    let body_json: Value = resp.json().await.unwrap();
    assert!(
        body_json["detail"]
            .as_str()
            .unwrap_or("")
            .contains("backend \"telegram_only\" does not allow origin \"delegate\""),
        "unexpected HTTP error detail: {body_json}"
    );
    srv.abort();

    // 3. Explicit backend_override sets allow_failover = false -> never silently substitutes fallback_sonnet or chat_low!
    let acc_override = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Must run strictly on worker_high".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: Some("worker_high".into()),
            backend_pinned: true,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(0),
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let row_override = wait_job_terminal(&db, &acc_override.job_id, Duration::from_secs(8)).await;
    assert_eq!(row_override.status, "failed");
    assert_eq!(row_override.backend_id, "worker_high");
    assert_eq!(
        fallback_sonnet.recorded_prompts().await.len(),
        0,
        "explicit backend_override must never fail over to fallback_sonnet"
    );
    assert_eq!(
        chat_low.recorded_prompts().await.len(),
        0,
        "explicit backend_override must never fail over to chat_low"
    );

    // 4. Default worker job (no backend_override) with worker_high in cooldown/rate-limited fails over to
    //    fallback_sonnet (NOT lightweight chat_low) AND persists `fallback_sonnet` into background_jobs.backend_id!
    let acc_default = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Default worker job with failover".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(0),
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();
    let row_default = wait_job_terminal(&db, &acc_default.job_id, Duration::from_secs(8)).await;
    assert_eq!(row_default.status, "completed");
    assert_eq!(
        row_default.backend_id, "fallback_sonnet",
        "used_backend from failover must be persisted to background_jobs.backend_id"
    );
    assert_eq!(
        fallback_sonnet.recorded_prompts().await.len(),
        1,
        "worker failover must route to fallback_sonnet ahead of primary chat_low"
    );
    assert_eq!(
        chat_low.recorded_prompts().await.len(),
        0,
        "worker failover must not downgrade onto lightweight primary_backend chat_low"
    );

    tg.handle.abort();
}


#[tokio::test]
async fn stateless_codex_jsonl_watchdog_hard_aborts_without_soft_pivot_or_context_loss() {
    let tmp = TempDir::new().unwrap();
    let (cfg, _ws) = build_test_config(
        &tmp,
        r#"
[backends.mock_codex]
kind = "headless_cli"
protocol = "codex_jsonl"
command = "/bin/true"
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#,
    );
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    let loop_tools: Vec<(String, String)> = vec![
        (
            "fetch: https://shop.example/gp/cart/view.html".into(),
            r#"fetch|{"url":"https://shop.example/gp/cart/view.html"}"#.into(),
        ),
        (
            "shell: retry_step".into(),
            r#"shell|{"command":"retry_step"}"#.into(),
        ),
        (
            "shell: retry_step".into(),
            r#"shell|{"command":"retry_step"}"#.into(),
        ),
        (
            "shell: retry_step".into(),
            r#"shell|{"command":"retry_step"}"#.into(),
        ),
        (
            "shell: retry_step".into(),
            r#"shell|{"command":"retry_step"}"#.into(),
        ),
    ];

    let backend = ScriptedBackend::new(
        "mock_codex",
        vec![ScriptedTurn::LoopToolsUntilCancel {
            tools: loop_tools,
        }],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), ScriptedBackend::new("mock_backend", vec![]));
    backends.insert("mock_codex".into(), backend.clone());
    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Check cart".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: Some("mock_codex".into()),
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(0),
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let row = wait_job_terminal(&db, &acc.job_id, Duration::from_secs(8)).await;
    assert_eq!(row.status, "failed");
    let report = row.result_preview.as_deref().unwrap_or("");
    assert!(
        report.contains("loop_detected"),
        "stateless watchdog abort must report loop_detected; got: {report}"
    );
    assert!(
        report.contains("stateless backend"),
        "stateless watchdog abort must explain why SoftPivot was skipped; got: {report}"
    );
    assert!(
        report.contains("https://shop.example/gp/cart/view.html"),
        "stateless watchdog abort must preserve Turn 1 last_url; got: {report}"
    );

    let rec = backend.recorded_prompts().await;
    assert_eq!(
        rec.len(),
        1,
        "stateless codex_jsonl backend must NOT run a Turn 2 SoftPivot steer"
    );

    tg.handle.abort();
}

#[tokio::test]
async fn browser_stream_json_bypasses_external_worker_loop_watchdog() {
    let tmp = TempDir::new().unwrap();
    let (cfg, _ws) = build_test_config(
        &tmp,
        r#"
[backends.mock_browser]
kind = "headless_cli"
protocol = "browser_stream_json"
command = "/bin/true"
allowed_origins = ["telegram", "delegate", "trigger", "kanban"]
"#,
    );
    let db = Db::open(&cfg.state_db_path).unwrap();
    let tg = MockTgServer::start().await;

    // Emit 5 consecutive identical tool calls + 3x A-B ping-pong cycles: both would trip
    // tau's external worker loop watchdog on non-browser backends, but browser_stream_json
    // relies on runner.py's own dead-spin fuse and must complete cleanly.
    let browser_tools: Vec<(String, String)> = vec![
        (
            "browser_click: id=3".into(),
            r#"browser_click|{"command":"id=3"}"#.into(),
        ),
        (
            "browser_click: id=3".into(),
            r#"browser_click|{"command":"id=3"}"#.into(),
        ),
        (
            "browser_click: id=3".into(),
            r#"browser_click|{"command":"id=3"}"#.into(),
        ),
        (
            "browser_click: id=3".into(),
            r#"browser_click|{"command":"id=3"}"#.into(),
        ),
        (
            "browser_click: id=3".into(),
            r#"browser_click|{"command":"id=3"}"#.into(),
        ),
        ("browser_scroll: down".into(), "browser_scroll|down".into()),
        ("browser_click: id=7".into(), "browser_click|id=7".into()),
        ("browser_scroll: down".into(), "browser_scroll|down".into()),
        ("browser_click: id=7".into(), "browser_click|id=7".into()),
        ("browser_scroll: down".into(), "browser_scroll|down".into()),
        ("browser_click: id=7".into(), "browser_click|id=7".into()),
    ];

    let backend = ScriptedBackend::new(
        "mock_browser",
        vec![ScriptedTurn::EmitToolsThenReply {
            tools: browser_tools,
            text: "Browser task completed cleanly.".into(),
        }],
    );
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_backend".into(), ScriptedBackend::new("mock_backend", vec![]));
    backends.insert("mock_browser".into(), backend.clone());
    let jobs = Arc::new(JobManager::new(db.clone(), 2));
    let _runner = ProfileRunner::new_with_jobs(
        "dev".into(),
        cfg.raw.profiles["dev"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&jobs),
    );

    let acc = jobs
        .submit(DelegateRequest {
            profile_name: "dev".into(),
            prompt: "Browse multi-step cart".into(),
            attachments: vec![],
            chat_id: 123456789,
            thread_id: None,
            workspace: None,
            backend_override: Some("mock_browser".into()),
            notify: false,
            origin: "delegate".into(),
            verify_cmd: None,
            done_when: None,
            max_nudges: Some(0),
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let row = wait_job_terminal(&db, &acc.job_id, Duration::from_secs(8)).await;
    assert_eq!(
        row.status, "completed",
        "browser_stream_json must bypass external loop watchdog; got preview: {:?}",
        row.result_preview
    );
    let report = row.result_preview.as_deref().unwrap_or("");
    assert!(report.contains("Browser task completed cleanly."));

    tg.handle.abort();
}
