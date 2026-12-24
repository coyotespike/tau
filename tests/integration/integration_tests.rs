//! Phase 1 unit, wire-trace fixture, security, DB CAS, and mock ACP integration tests.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;

use serde_json::json;
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

use tau::approval::{
    decode_callback_data, encode_callback_data, evaluate_policy, format_permission_html,
    is_auto_sandbox_safe, PolicyResolution,
};
use tau::backend::acp::{wire, AcpBackend};
use tau::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PermissionOption, PromptInput, RequestId,
    SessionOverrides, StopReason, TurnSink, TurnView,
};
use tau::config::{AllowAlwaysMode, ApprovalPolicy, BackendConfig, BackendKind, ResolvedConfig};
use tau::db::{unix_now, Db, PendingPermissionRow};
use tau::telegram::{
    is_authorized_private_message, markdown_to_safe_html, sanitize_filename, split_message_chunks,
    TgChat, TgMessage, TgUser,
};

#[test]
fn wire_trace_phase0_deserialization() {
    // Exact Phase 0 captured initialize result
    let init_json = json!({
        "protocolVersion": 1,
        "agentInfo": { "name": "Antigravity ACP Server", "version": "1.5.32" },
        "agentCapabilities": {
            "loadSession": true,
            "sessionCapabilities": { "resume": {}, "load": {}, "list": {} }
        }
    });
    let init: wire::InitializeResult = serde_json::from_value(init_json).unwrap();
    assert_eq!(init.protocol_version, 1);
    assert!(init.agent_capabilities.load_session);
    assert!(init.agent_capabilities.session_capabilities.resume.is_some());

    // Exact Phase 0 captured string RequestId ("1") vs numeric RequestId (1)
    let str_id: RequestId = serde_json::from_str("\"1\"").unwrap();
    let num_id: RequestId = serde_json::from_str("1").unwrap();
    assert_eq!(str_id, RequestId::Str("1".to_string()));
    assert_eq!(num_id, RequestId::Num(1));
    assert_ne!(str_id, num_id);
    assert_eq!(str_id.to_canonical_json(), "\"1\"");
    assert_eq!(num_id.to_canonical_json(), "1");

    // Unknown sessionUpdate variant must deserialize cleanly without error
    let unknown_upd = json!({
        "sessionId": "abc",
        "update": { "sessionUpdate": "brand_new_future_event", "extra": [1, 2, 3] }
    });
    let parsed: wire::SessionUpdateParams = serde_json::from_value(unknown_upd).unwrap();
    assert!(matches!(parsed.update, wire::SessionUpdateKind::Unknown));
}

#[test]
fn config_rejects_forbidden_workspace_and_relative_command() {
    let bad_ws = r#"
[hub]
name = "test"
state_db = "/tmp/tau-test.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/Users/alice/.local/bin/agy"
[profiles.bad]
enabled = true
workspace = "~/.gemini/antigravity-cli/scratch"
primary_backend = "agy"
"#;
    let raw: tau::config::TauConfig = toml::from_str(bad_ws).unwrap();
    let err = ResolvedConfig::from_raw(raw).unwrap_err();
    assert!(err.to_string().contains("invalid workspace"), "got: {err}");

    let bad_cmd = r#"
[hub]
name = "test"
state_db = "/tmp/tau-test.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.codex]
kind = "headless_cli"
command = "codex"
[profiles.ok]
enabled = true
workspace = "/tmp/tau-ok-ws"
primary_backend = "codex"
"#;
    let raw2: tau::config::TauConfig = toml::from_str(bad_cmd).unwrap();
    let err2 = ResolvedConfig::from_raw(raw2).unwrap_err();
    assert!(err2.to_string().contains("absolute path"), "got: {err2}");
}

#[test]
fn config_mac_example_parses_and_validates() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config.mac.example.toml");
    let resolved = ResolvedConfig::load(&path).expect("config.mac.example.toml must validate");
    assert_eq!(resolved.raw.hub.name, "mac-hub");
    assert!(resolved.allowed_users.contains(&123456789));
    let agy = resolved.raw.backends.get("agy_neon_low");
    assert_eq!(resolved.raw.profiles["antigravity"].primary_backend, "agy_neon_low");
    assert_eq!(
        resolved.raw.profiles["antigravity"].worker_backend.as_deref(),
        Some("agy_neon_high")
    );
    assert_eq!(
        resolved.raw.profiles["antigravity"].effective_agy_permission_mode(agy),
        Some(tau::config::AgyPermissionMode::Orchestrator)
    );
    assert_eq!(
        resolved.raw.profiles["antigravity"].effective_allow_always_mode(agy),
        AllowAlwaysMode::Hide
    );
}

#[test]
fn config_pi_example_parses_and_validates() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config.pi.example.toml");
    let resolved = ResolvedConfig::load(&path).expect("config.pi.example.toml must validate");
    assert_eq!(resolved.raw.hub.name, "pi5-hub");
    let chief_backend = resolved.raw.backends.get("agy_neon_low");
    let gmail_backend = resolved.raw.backends.get("agy_neon_low");
    assert_eq!(resolved.raw.profiles["chief"].primary_backend, "agy_neon_low");
    assert_eq!(
        resolved.raw.profiles["chief"].worker_backend.as_deref(),
        Some("agy_neon_high")
    );
    assert_eq!(resolved.raw.profiles["gmail"].primary_backend, "agy_neon_low");
    assert_eq!(
        resolved.raw.profiles["chief"].effective_agy_permission_mode(chief_backend),
        Some(tau::config::AgyPermissionMode::Orchestrator)
    );
    assert_eq!(
        resolved.raw.profiles["chief"].effective_allow_always_mode(chief_backend),
        AllowAlwaysMode::Hide
    );
    assert_eq!(
        resolved.raw.profiles["gmail"].effective_agy_permission_mode(gmail_backend),
        Some(tau::config::AgyPermissionMode::Locked)
    );
    assert_eq!(
        resolved.raw.profiles["gmail"].effective_allow_always_mode(gmail_backend),
        AllowAlwaysMode::Hide
    );
}

#[test]
fn telegram_security_and_formatting() {
    let allowed: HashSet<i64> = [123456789].into_iter().collect();

    // Private chat from owner -> allowed
    let ok_msg = TgMessage {
        message_id: 1,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser { id: 123456789, username: None }),
        chat: TgChat { id: 123456789, chat_type: "private".to_string() },
        text: Some("hi".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };
    assert!(is_authorized_private_message(&ok_msg, &allowed));

    // Group chat containing owner -> REJECTED (P1-3)
    let mut group_msg = ok_msg.clone();
    group_msg.chat = TgChat { id: -100123456, chat_type: "supergroup".to_string() };
    assert!(!is_authorized_private_message(&group_msg, &allowed));

    // Filename traversal sanitization (P1-11)
    assert_eq!(sanitize_filename("../../.ssh/authorized_keys"), "authorized_keys");
    assert_eq!(sanitize_filename("..hidden.txt"), "hidden.txt");
    assert_eq!(sanitize_filename("report (final) #1.pdf"), "report__final___1.pdf");

    // HTML injection escaped before bold/code wrapping
    let rendered = markdown_to_safe_html("Run **<script>alert(1)</script>** and `a < b`");
    assert!(rendered.contains("<b>&lt;script&gt;alert(1)&lt;/script&gt;</b>"));
    assert!(rendered.contains("<code>a &lt; b</code>"));

    // Clean chunk splitting
    let long = "Line one.\n\n".repeat(40);
    let chunks = split_message_chunks(&long, 120);
    assert!(chunks.len() > 2);
    assert!(chunks.iter().all(|c| c.chars().count() <= 120));
}

#[test]
fn approval_policy_and_allow_always_hiding() {
    let ws = TempDir::new().unwrap();
    let inside_file = ws.path().join("README.md");
    std::fs::write(&inside_file, "hello").unwrap();

    // auto_sandbox fail-closed checks
    assert!(is_auto_sandbox_safe("read", std::slice::from_ref(&inside_file), ws.path()));
    assert!(!is_auto_sandbox_safe("execute", std::slice::from_ref(&inside_file), ws.path()));
    assert!(!is_auto_sandbox_safe("read", &[PathBuf::from("/etc/hosts")], ws.path()));

    // allow_always hidden by default (P0-12)
    let opts = vec![
        PermissionOption { option_id: "allow".into(), name: "Allow".into(), kind: "allow_once".into() },
        PermissionOption { option_id: "always".into(), name: "Allow Always".into(), kind: "allow_always".into() },
        PermissionOption { option_id: "deny".into(), name: "Deny".into(), kind: "reject_once".into() },
    ];
    let res = evaluate_policy(
        ApprovalPolicy::TelegramInteractive,
        AllowAlwaysMode::Hide,
        ws.path(),
        "run_command",
        "execute",
        "Innocent title",
        &json!({ "CommandLine": "rm -rf /tmp/x <bad>" }),
        &[],
        &opts,
    );
    match res {
        PolicyResolution::PromptTelegram { filtered_options, preview_html } => {
            assert_eq!(filtered_options.len(), 2);
            assert!(filtered_options.iter().all(|o| o.kind != "allow_always"));
            assert!(preview_html.contains("<pre>rm -rf /tmp/x &lt;bad&gt;</pre>"));
        }
        _ => panic!("expected PromptTelegram"),
    }

    // Callback data roundtrip & <= 64 bytes
    let data = encode_callback_data("a1b2c3d4", 1);
    assert!(data.len() <= 64);
    assert_eq!(decode_callback_data(&data), Some(("a1b2c3d4".to_string(), 1)));

    let html = format_permission_html("run_command", "execute", "t", &json!({ "CommandLine": "echo 1" }));
    assert!(html.contains("<pre>echo 1</pre>"));
}

#[tokio::test]
async fn db_permission_cas_and_startup_void() {
    let dir = TempDir::new().unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
    let now = unix_now();

    db.insert_pending_permission(PendingPermissionRow {
        token: "abcd1234".into(),
        bot_id: "antigravity".into(),
        profile_name: "antigravity".into(),
        chat_id: 123456789,
        turn_id: 1,
        process_epoch: 1,
        message_id: 42,
        vendor_request_id: "\"1\"".into(),
        options_json: "[]".into(),
        expires_at: now + 300,
        resolved_at: None,
        decision: None,
    })
    .await
    .unwrap();

    // First tap wins CAS
    let first = db
        .resolve_permission_cas("abcd1234".into(), "antigravity".into(), 123456789, "allow".into())
        .await
        .unwrap();
    assert!(first.is_some());

    // Double-tap loses CAS
    let second = db
        .resolve_permission_cas("abcd1234".into(), "antigravity".into(), 123456789, "deny".into())
        .await
        .unwrap();
    assert!(second.is_none());

    // Unresolved row gets voided on startup sweep
    db.insert_pending_permission(PendingPermissionRow {
        token: "stale999".into(),
        bot_id: "antigravity".into(),
        profile_name: "antigravity".into(),
        chat_id: 123456789,
        turn_id: 2,
        process_epoch: 1,
        message_id: 99,
        vendor_request_id: "\"2\"".into(),
        options_json: "[]".into(),
        expires_at: now + 300,
        resolved_at: None,
        decision: None,
    })
    .await
    .unwrap();

    let voided = db.void_all_pending_permissions().await.unwrap();
    assert_eq!(voided.len(), 1);
    assert_eq!(voided[0].token, "stale999");
}

fn mock_acp_backend(mode: &str) -> (AcpBackend, BTreeMap<String, String>) {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_acp_agent.py");
    let py = which_python3();
    let mut env = BTreeMap::new();
    env.insert("PATH".into(), "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".into());
    env.insert("MOCK_ACP_MODE".into(), mode.into());
    if let Ok(home) = std::env::var("HOME") {
        env.insert("HOME".into(), home);
    }

    let cfg = BackendConfig {
        kind: BackendKind::Acp,
        command: py,
        args: vec![script.display().to_string()],
        protocol: None,
        acp_model: Some("gemini-4-neon".into()),
        acp_thought_level: Some("high".into()),
        acp_mode: Some("default".into()),
        cooldown_secs_on_rate_limit: 60,
        daily_turn_budget: None,
        allowed_origins: vec!["telegram".into()],
        env: env.clone(),
        permissions: None,
        openrouter: None,
        models: Vec::new(),
    };
    (AcpBackend::new("mock_acp".into(), cfg, 2), env)
}

fn which_python3() -> String {
    for candidate in ["/opt/homebrew/bin/python3", "/usr/bin/python3"] {
        if std::path::Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "/usr/bin/python3".to_string()
}

#[tokio::test]
async fn acp_backend_end_to_end_streaming_permissions_cancel_and_resume() {
    let ws = TempDir::new().unwrap();
    let (backend, env) = mock_acp_backend("resume");
    let backend = std::sync::Arc::new(backend);

    // 1. Open session + apply config_option + prompt streaming
    let handle = backend
        .open_session("antigravity", ws.path(), None, &SessionOverrides::default(), &env)
        .await
        .unwrap();
    assert!(!handle.resumed);

    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    backend
        .prompt(
            &handle,
            PromptInput { text: "hello".into(), attachments: vec![] },
            TurnSink { view_tx, control_tx: ctrl_tx },
        )
        .await
        .unwrap();
    match ctrl_rx.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, stop_reason, .. } => {
            assert_eq!(stop_reason, StopReason::EndTurn);
            assert_eq!(final_text, "ECHO:hello|MODEL=gemini-4-neon");
        }
        other => panic!("unexpected event: {other:?}"),
    }

    // 2. Unknown inbound agent->client request (`fs/read_text_file`) must receive -32601 without hanging
    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    backend
        .prompt(
            &handle,
            PromptInput { text: "TRIGGER_UNKNOWN_INBOUND".into(), attachments: vec![] },
            TurnSink { view_tx, control_tx: ctrl_tx },
        )
        .await
        .unwrap();
    match ctrl_rx.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, .. } => assert_eq!(final_text, "REJECTED_32601_OK"),
        other => panic!("unexpected: {other:?}"),
    }

    // 3. Permission request with STRING id `"1"` -> Approve
    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    let b_clone = std::sync::Arc::clone(&backend);
    let h_clone = handle.clone();
    let task = tokio::spawn(async move {
        b_clone
            .prompt(
                &h_clone,
                PromptInput { text: "TRIGGER_PERM".into(), attachments: vec![] },
                TurnSink { view_tx, control_tx: ctrl_tx },
            )
            .await
    });

    let mut saw_tool_latch = false;
    let mut final_perm_text = String::new();
    while let Some(ev) = ctrl_rx.recv().await {
        match ev {
            ControlEvent::ToolActivitySeen => saw_tool_latch = true,
            ControlEvent::ToolCallCounted | ControlEvent::ToolLabelObserved { .. } => {}
            ControlEvent::PermissionRequest { process_epoch, request_id, .. } => {
                assert_eq!(request_id, RequestId::Str("1".into()));
                backend
                    .respond_permission(
                        &handle,
                        process_epoch,
                        &request_id,
                        PermissionDecision::Selected { option_id: "allow".into() },
                    )
                    .await
                    .unwrap();
            }
            ControlEvent::TurnComplete { final_text, .. } => {
                final_perm_text = final_text;
                break;
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
    task.await.unwrap().unwrap();
    assert!(saw_tool_latch);
    assert_eq!(final_perm_text, "PERM_OUTCOME=allow");

    // 4. Cancel mid-permission must resolve pending permission as `cancelled` + send `session/cancel`
    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    let b_clone = std::sync::Arc::clone(&backend);
    let h_clone = handle.clone();
    let cancel_task = tokio::spawn(async move {
        b_clone
            .prompt(
                &h_clone,
                PromptInput { text: "TRIGGER_PERM".into(), attachments: vec![] },
                TurnSink { view_tx, control_tx: ctrl_tx },
            )
            .await
    });

    let mut cancelled_stop = None;
    while let Some(ev) = ctrl_rx.recv().await {
        match ev {
            ControlEvent::PermissionRequest { .. } => {
                let did_cancel = backend.cancel(&handle).await.unwrap();
                assert!(did_cancel);
            }
            ControlEvent::TurnComplete { stop_reason, .. } => {
                cancelled_stop = Some(stop_reason);
                break;
            }
            _ => {}
        }
    }
    cancel_task.await.unwrap().unwrap();
    assert_eq!(cancelled_stop, Some(StopReason::Cancelled));

    // 5. Shutdown + respawn + `session/resume` + re-apply config override
    let saved_sid = handle.vendor_session_id.clone();
    backend.shutdown().await;
    let resumed = backend
        .open_session(
            "antigravity",
            ws.path(),
            Some(&saved_sid),
            &SessionOverrides {
                model: Some("claude-sonnet-5-5".into()),
                ..Default::default()
            },
            &env,
        )
        .await
        .unwrap();
    assert!(resumed.resumed);
    assert_eq!(resumed.vendor_session_id, saved_sid);
    assert!(resumed.process_epoch > handle.process_epoch);

    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    backend
        .prompt(
            &resumed,
            PromptInput { text: "after_resume".into(), attachments: vec![] },
            TurnSink { view_tx, control_tx: ctrl_tx },
        )
        .await
        .unwrap();
    match ctrl_rx.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, .. } => {
            assert_eq!(final_text, "ECHO:after_resume|MODEL=claude-sonnet-5-5");
        }
        other => panic!("unexpected: {other:?}"),
    }
    backend.shutdown().await;
}

#[tokio::test]
async fn acp_backend_session_load_suppresses_history_replay() {
    let ws = TempDir::new().unwrap();
    let (backend, env) = mock_acp_backend("load_only");

    let resumed = backend
        .open_session("antigravity", ws.path(), Some("existing-99"), &SessionOverrides::default(), &env)
        .await
        .unwrap();
    assert!(resumed.resumed);

    let (view_tx, view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    backend
        .prompt(
            &resumed,
            PromptInput { text: "fresh_turn".into(), attachments: vec![] },
            TurnSink { view_tx, control_tx: ctrl_tx },
        )
        .await
        .unwrap();
    match tokio::time::timeout(Duration::from_secs(10), ctrl_rx.recv())
        .await
        .unwrap()
        .unwrap()
    {
        ControlEvent::TurnComplete { final_text, .. } => {
            assert!(!final_text.contains("STALE_REPLAY_MUST_BE_SUPPRESSED"));
            assert_eq!(final_text, "ECHO:fresh_turn|MODEL=gemini-4-neon");
            assert!(!view_rx.borrow().text.contains("STALE_REPLAY_MUST_BE_SUPPRESSED"));
        }
        other => panic!("unexpected: {other:?}"),
    }
    backend.shutdown().await;
}

#[tokio::test]
async fn phase2_http_trigger_scoping_host_check_idempotency_and_quiet_hours() {
    use std::collections::HashMap;
    use std::sync::Arc;
    use tau::config::{HttpTokenConfig, TauConfig};
    use tau::http::{build_router, is_no_reply, quiet_hours_defer_until, HttpState};

    assert!(is_no_reply("NO_REPLY"));
    assert!(is_no_reply("  no_reply \n"));
    assert!(!is_no_reply("Actual update"));

    // 2026-12-16T06:30:00Z = 00:30 CT (inside 23:00-05:00 quiet hours)
    let midnight_ct = chrono::DateTime::parse_from_rfc3339("2026-12-16T06:30:00Z")
        .unwrap()
        .with_timezone(&chrono::Utc);
    assert!(quiet_hours_defer_until("America/Chicago", "23:00", "05:00", midnight_ct).is_some());

    // 2026-12-16T18:00:00Z = 12:00 CT (outside quiet hours)
    let noon_ct = chrono::DateTime::parse_from_rfc3339("2026-12-16T18:00:00Z")
        .unwrap()
        .with_timezone(&chrono::Utc);
    assert!(quiet_hours_defer_until("America/Chicago", "23:00", "05:00", noon_ct).is_none());

    let dir = TempDir::new().unwrap();
    let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();

    // Test cooldown & idempotency DB methods
    assert!(db.is_backend_in_cooldown("agy_neon_high".into()).await.unwrap().is_none());
    db.set_backend_cooldown("agy_neon_high".into(), "429".into(), 300).await.unwrap();
    assert!(db.is_backend_in_cooldown("agy_neon_high".into()).await.unwrap().is_some());

    assert!(db.claim_trigger_idempotency("k1".into(), "antigravity".into(), "timer".into()).await.unwrap());
    assert!(!db.claim_trigger_idempotency("k1".into(), "antigravity".into(), "timer".into()).await.unwrap());

    // Start real ephemeral axum server to test Host check, Bearer auth, and scope enforcement
    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "test-http"
state_db = "{}"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/Users/alice/.local/bin/agy"
[profiles.antigravity]
enabled = true
workspace = "{}"
primary_backend = "agy"
"#,
        dir.path().join("tau.sqlite").display(),
        dir.path().display(),
    ))
    .unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let host_str = format!("127.0.0.1:{}", addr.port());

    let state = HttpState {
        config: resolved,
        db: db.clone(),
        runners: Arc::new(HashMap::new()),
        allowed_hosts: vec![host_str.clone()],
        scoped_tokens: vec![(
            HttpTokenConfig {
                name: "gmail-only".into(),
                token_env: "UNUSED".into(),
                profiles: vec!["gmail".into()],
                targets: vec!["isolated".into()],
                allow_quiet_hours_override: false,
                side_effectful: false,
            },
            "super-secret-token".into(),
        )],
    };
    let app = build_router(state, 65_536);
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Unauthenticated /health returns minimal ok=true
    let h_resp = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(h_resp.status(), 200);
    let h_body: serde_json::Value = h_resp.json().await.unwrap();
    assert_eq!(h_body, json!({ "ok": true }));

    // 2. Bad Host header -> 403 (DNS rebinding guard)
    let bad_host = client
        .get(format!("{base}/health"))
        .header("Host", "evil.example.com")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_host.status(), 403);

    // 3. Missing Bearer on /trigger -> 401
    let unauth = client
        .post(format!("{base}/trigger"))
        .json(&json!({ "profile": "gmail", "target": "isolated", "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);

    // 4. Out-of-scope profile (`chief` with `gmail-only` token) -> 403
    let cross_profile = client
        .post(format!("{base}/trigger"))
        .header("Authorization", "Bearer super-secret-token")
        .json(&json!({ "profile": "chief", "target": "isolated", "prompt": "buy stuff" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_profile.status(), 403);

    // 5. Out-of-scope target (`active_chat` with `isolated`-only token) -> 403
    let cross_target = client
        .post(format!("{base}/trigger"))
        .header("Authorization", "Bearer super-secret-token")
        .json(&json!({ "profile": "gmail", "target": "active_chat", "prompt": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_target.status(), 403);

    // 6. Quiet hours override denied -> 403
    let qh_denied = client
        .post(format!("{base}/trigger"))
        .header("Authorization", "Bearer super-secret-token")
        .json(&json!({
            "profile": "gmail",
            "target": "isolated",
            "prompt": "hi",
            "respect_quiet_hours": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(qh_denied.status(), 403);

    // 7. Duplicate idempotency key returns 200 duplicate
    let dup = client
        .post(format!("{base}/trigger"))
        .header("Authorization", "Bearer super-secret-token")
        .json(&json!({
            "profile": "gmail",
            "target": "isolated",
            "prompt": "hi",
            "idempotency_key": "k1"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dup.status(), 200);
    let dup_json: serde_json::Value = dup.json().await.unwrap();
    assert_eq!(dup_json["status"], "duplicate");

    srv.abort();
}

#[tokio::test]
async fn codex_jsonl_headless_backend_parses_events() {
    use tau::backend::headless::HeadlessCliBackend;

    let ws = TempDir::new().unwrap();
    let mock_codex = ws.path().join("mock_codex.py");
    std::fs::write(
        &mock_codex,
        r#"#!/usr/bin/env python3
import json, sys
prompt = sys.argv[-1]
print(json.dumps({"id": "1", "msg": {"type": "agent_message", "message": "CODEX_OK:" + prompt}}), flush=True)
"#,
    )
    .unwrap();

    let mut env = BTreeMap::new();
    env.insert("PATH".into(), "/opt/homebrew/bin:/usr/bin:/bin".into());
    let cfg = BackendConfig {
        kind: BackendKind::HeadlessCli,
        command: which_python3(),
        args: vec![mock_codex.display().to_string(), "exec".into()],
        protocol: Some("codex_jsonl".into()),
        acp_model: None,
        acp_thought_level: None,
        acp_mode: None,
        cooldown_secs_on_rate_limit: 60,
        daily_turn_budget: None,
        allowed_origins: vec!["telegram".into()],
        env: env.clone(),
        permissions: None,
        openrouter: None,
        models: Vec::new(),
    };
    let backend = HeadlessCliBackend::new("codex".into(), cfg);
    let handle = backend
        .open_session("antigravity", ws.path(), None, &SessionOverrides::default(), &env)
        .await
        .unwrap();

    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (ctrl_tx, mut ctrl_rx) = mpsc::unbounded_channel();
    backend
        .prompt(
            &handle,
            PromptInput { text: "ping".into(), attachments: vec![] },
            TurnSink { view_tx, control_tx: ctrl_tx },
        )
        .await
        .unwrap();

    match ctrl_rx.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, .. } => assert_eq!(final_text, "CODEX_OK:ping"),
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn init_scaffolds_valid_config_secrets_and_workspace() {
    use tau::init::{run_init, InitOptions};

    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config/tau/config.toml");
    let ws_path = tmp.path().join("tau-workspaces/default");
    let gemini_dir = tmp.path().join(".gemini");

    let summary = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(987_654_321),
        force: false,
        gemini_dir: Some(gemini_dir.clone()),
    })
    .expect("tau init must succeed");

    assert!(summary.config_path.exists());
    assert!(summary.secrets_path.exists());
    assert!(ws_path.join("AGENTS.md").exists());
    assert!(ws_path.join("GEMINI.md").exists());
    assert!(ws_path.join("CLAUDE.md").exists());
    if summary.primary_backend == "agy_neon_low" {
        let resolved_init = ResolvedConfig::load(&summary.config_path).unwrap();
        assert_eq!(
            resolved_init.raw.profiles["default"].worker_backend.as_deref(),
            Some("agy_neon_high")
        );
        let orch_settings =
            gemini_dir.join("antigravity-cli/tau-default-orchestrator/settings.json");
        let worker_settings = gemini_dir.join("antigravity-cli/tau-default-worker/settings.json");
        assert!(
            orch_settings.exists(),
            "tau init must sync isolated orchestrator settings.json"
        );
        assert!(
            worker_settings.exists(),
            "tau init must sync isolated worker settings.json"
        );
        assert!(summary.synced_agy_settings.contains(&orch_settings));
        assert!(summary.synced_agy_settings.contains(&worker_settings));
        assert!(
            !gemini_dir.join("antigravity-cli/settings.json").exists(),
            "tau init must never touch personal global settings.json"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&orch_settings).unwrap()).unwrap();
        let allow = parsed["permissions"]["allow"].as_array().unwrap();
        assert!(allow.iter().any(|v| v.as_str() == Some("command(tau delegate*)")));
        assert!(
            !allow.iter().any(|v| v.as_str() == Some("command(tau board*)")),
            "M4/P0-2: tau board* must NOT be statically allowlisted so flag-first approve hits runtime ACP check"
        );
    }

    #[cfg(unix)]
    {
        assert_eq!(
            std::fs::read_link(ws_path.join("GEMINI.md")).unwrap(),
            std::path::Path::new("AGENTS.md")
        );
        assert_eq!(
            std::fs::read_link(ws_path.join("CLAUDE.md")).unwrap(),
            std::path::Path::new("AGENTS.md")
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&summary.secrets_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "secrets.env must be chmod 600");
    }

    let resolved = ResolvedConfig::load(&cfg_path).expect("generated config must validate");
    assert!(resolved.allowed_users.contains(&987_654_321));
    assert_eq!(
        resolved.raw.profiles["default"]
            .permissions
            .as_ref()
            .and_then(|p| p.mode),
        Some(tau::config::AgyPermissionMode::Orchestrator)
    );
    assert_eq!(
        resolved.raw.profiles["default"]
            .permissions
            .as_ref()
            .and_then(|p| p.worker_mode),
        Some(tau::config::AgyPermissionMode::Trusted)
    );
    assert_eq!(
        resolved.raw.profiles["default"]
            .effective_allow_always_mode(resolved.raw.backends.get(&summary.primary_backend)),
        AllowAlwaysMode::Hide
    );

    // Re-running without --force must refuse to overwrite existing config
    let err = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(111_222_333),
        force: false,
        gemini_dir: Some(gemini_dir.clone()),
    })
    .unwrap_err();
    assert!(err.to_string().contains("--force"), "got: {err}");

    // Re-running with --force succeeds and updates config
    run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path,
        telegram_user_id: Some(111_222_333),
        force: true,
        gemini_dir: Some(gemini_dir),
    })
    .expect("tau init --force must succeed");
    let updated = ResolvedConfig::load(&cfg_path).unwrap();
    assert!(updated.allowed_users.contains(&111_222_333));
}

#[test]
fn reject_or_cancel_decision_prefers_reject_once_then_reject_then_deny() {
    use tau::approval::reject_or_cancel_decision;

    // 1. Prefers exact `reject_once` over other reject kinds
    let opts = vec![
        PermissionOption { option_id: "allow".into(), name: "Allow".into(), kind: "allow_once".into() },
        PermissionOption { option_id: "never".into(), name: "Reject Always".into(), kind: "reject_always".into() },
        PermissionOption { option_id: "deny".into(), name: "Deny".into(), kind: "reject_once".into() },
    ];
    assert_eq!(
        reject_or_cancel_decision(&opts),
        PermissionDecision::Selected { option_id: "deny".into() }
    );

    // 2. Falls back to any kind containing "reject"
    let opts_reject_other = vec![
        PermissionOption { option_id: "allow".into(), name: "Allow".into(), kind: "allow_once".into() },
        PermissionOption { option_id: "block".into(), name: "Block".into(), kind: "reject_always".into() },
    ];
    assert_eq!(
        reject_or_cancel_decision(&opts_reject_other),
        PermissionDecision::Selected { option_id: "block".into() }
    );

    // 3. Falls back to case-insensitive `option_id == "deny"`
    let opts_deny_id = vec![
        PermissionOption { option_id: "allow".into(), name: "Allow".into(), kind: "allow_once".into() },
        PermissionOption { option_id: "DENY".into(), name: "No".into(), kind: "custom".into() },
    ];
    assert_eq!(
        reject_or_cancel_decision(&opts_deny_id),
        PermissionDecision::Selected { option_id: "DENY".into() }
    );

    // 4. Falls back to Cancelled when no reject option exists
    let opts_none = vec![
        PermissionOption { option_id: "allow".into(), name: "Allow".into(), kind: "allow_once".into() },
    ];
    assert_eq!(reject_or_cancel_decision(&opts_none), PermissionDecision::Cancelled);
}

#[tokio::test]
async fn permission_timeout_sends_reject_once_and_completes_without_hanging() {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex as StdMutex};
    use axum::{routing::post, Json, Router};
    use tau::config::TauConfig;
    use tau::session::ProfileRunner;
    use tau::telegram::TelegramClient;

    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let db = Db::open(&tmp.path().join("tau.sqlite")).unwrap();

    // Ephemeral mock Telegram Bot API recording all sent & edited messages
    let sent_texts: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let edited_texts: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let tg_notify = Arc::new(tokio::sync::Notify::new());
    let msg_seq: Arc<std::sync::atomic::AtomicI64> = Arc::new(std::sync::atomic::AtomicI64::new(100));

    let st_send = Arc::clone(&sent_texts);
    let seq_send = Arc::clone(&msg_seq);
    let n_send = Arc::clone(&tg_notify);
    let st_edit = Arc::clone(&edited_texts);
    let n_edit = Arc::clone(&tg_notify);

    let app = Router::new()
        .route(
            "/botTEST_TOKEN/sendMessage",
            post(move |Json(body): Json<serde_json::Value>| {
                let st_send = Arc::clone(&st_send);
                let seq_send = Arc::clone(&seq_send);
                let n_send = Arc::clone(&n_send);
                async move {
                    if let Some(t) = body.get("text").and_then(|v| v.as_str()) {
                        st_send.lock().unwrap().push(t.to_string());
                    }
                    n_send.notify_waiters();
                    let mid = seq_send.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let chat_id = body.get("chat_id").and_then(|v| v.as_i64()).unwrap_or(123456789);
                    Json(json!({
                        "ok": true,
                        "result": {
                            "message_id": mid,
                            "chat": { "id": chat_id, "type": "private" },
                            "text": body.get("text").and_then(|v| v.as_str()).unwrap_or("")
                        }
                    }))
                }
            }),
        )
        .route(
            "/botTEST_TOKEN/editMessageText",
            post(move |Json(body): Json<serde_json::Value>| {
                let st_edit = Arc::clone(&st_edit);
                let n_edit = Arc::clone(&n_edit);
                async move {
                    if let Some(t) = body.get("text").and_then(|v| v.as_str()) {
                        st_edit.lock().unwrap().push(t.to_string());
                    }
                    n_edit.notify_waiters();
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
    let tg_srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_acp_agent.py");
    let py = which_python3();

    let raw: TauConfig = toml::from_str(&format!(
        r#"
[hub]
name = "test-perm-timeout"
state_db = "{}"

[security]
allowed_telegram_user_ids = [123456789]

[backends.mock_acp]
kind = "acp"
command = "{}"
args = ["{}"]
allowed_origins = ["telegram"]

[profiles.testprof]
enabled = true
workspace = "{}"
primary_backend = "mock_acp"
approval_policy = "telegram_interactive"
approval_timeout_secs = 1
turn_timeout_secs = 30
"#,
        tmp.path().join("tau.sqlite").display(),
        py,
        script.display(),
        ws.display(),
    ))
    .unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let profile_cfg = resolved.raw.profiles.get("testprof").unwrap().clone();

    let (acp_backend, _env) = mock_acp_backend("resume");
    let acp_arc: Arc<dyn AgentBackend> = Arc::new(acp_backend);
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".to_string(), Arc::clone(&acp_arc));

    let tg_client = Arc::new(
        TelegramClient::with_base_url(
            "testprof".to_string(),
            "TEST_TOKEN".to_string(),
            format!("http://{addr}"),
        )
        .unwrap(),
    );

    let runner = ProfileRunner::new(
        "testprof".to_string(),
        profile_cfg,
        resolved,
        db,
        Arc::new(backends),
        Some(tg_client),
    );

    // Case 1: Permission prompt WITH `reject_once` ("deny") times out after 1s ->
    // tau sends Selected { option_id: "deny" }, mock ACP completes immediately with PERM_OUTCOME=deny!
    let msg1 = TgMessage {
        message_id: 1,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser { id: 123456789, username: None }),
        chat: TgChat { id: 123456789, chat_type: "private".to_string() },
        text: Some("TRIGGER_PERM".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };
    runner.handle_telegram_message(msg1).await;

    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let notified = tg_notify.notified();
            let got_outcome = sent_texts.lock().unwrap().iter().any(|t| t.contains("PERM_OUTCOME=deny"))
                || edited_texts.lock().unwrap().iter().any(|t| t.contains("PERM_OUTCOME=deny"));
            let got_timeout_edit = edited_texts.lock().unwrap().iter().any(|t| t.contains("Timed out"));
            if got_outcome && got_timeout_edit {
                break;
            }
            notified.await;
        }
    })
    .await
    .expect("turn with reject_once permission timeout must receive 'deny' and complete immediately without hanging");

    // Case 2: Permission prompt WITHOUT any reject option times out after 1s ->
    // tau sends Cancelled + calls backend.cancel() (`session/cancel`), completing immediately without hanging!
    sent_texts.lock().unwrap().clear();
    edited_texts.lock().unwrap().clear();
    let msg2 = TgMessage {
        message_id: 2,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser { id: 123456789, username: None }),
        chat: TgChat { id: 123456789, chat_type: "private".to_string() },
        text: Some("TRIGGER_PERM_NO_REJECT".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };
    runner.handle_telegram_message(msg2).await;

    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let notified = tg_notify.notified();
            let got_cancel = sent_texts.lock().unwrap().iter().any(|t| t.contains("Turn cancelled"))
                || edited_texts.lock().unwrap().iter().any(|t| t.contains("Turn cancelled"));
            let got_timeout_edit = edited_texts.lock().unwrap().iter().any(|t| t.contains("Timed out"));
            if got_cancel && got_timeout_edit {
                break;
            }
            notified.await;
        }
    })
    .await
    .expect("turn with no-reject-option timeout must cancel cleanly without hanging");

    acp_arc.shutdown().await;
    tg_srv.abort();
}

#[tokio::test]
async fn acp_backend_passes_managed_agy_args_per_profile() {
    use tau::agy_perms::resolve_managed_plan;

    let tmp = TempDir::new().unwrap();
    let script = tmp.path().join("echo_argv_acp.py");
    std::fs::write(
        &script,
        r#"#!/usr/bin/env python3
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": False, "sessionCapabilities": {}},
                "agentInfo": {"name": "argv-probe", "version": "1.0"}
            }
        }), flush=True)
    elif method == "session/new":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"sessionId": "s-1"}
        }), flush=True)
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        print(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": json.dumps(sys.argv[1:])}
                }
            }
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"stopReason": "end_turn"}
        }), flush=True)
"#,
    )
    .unwrap();

    let py = which_python3();
    let cfg_toml = format!(
        r#"
[hub]
name = "argv-test"
state_db = "{state_db}"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = {py:?}
args = [{script:?}, "acp", "--stdio", "--sandbox"]
[backends.agy.permissions]
mode = "managed"
extra_dirs = [{extra:?}]

[profiles.managed_prof]
enabled = true
workspace = {ws1:?}
primary_backend = "agy"

[profiles.trusted_prof]
enabled = true
workspace = {ws2:?}
primary_backend = "agy"
[profiles.trusted_prof.permissions]
cli_dir_name = "tau-trusted-dev"
mode = "trusted"
"#,
        state_db = tmp.path().join("state/tau.sqlite").display(),
        script = script.display().to_string(),
        extra = tmp.path().join("extra").display().to_string(),
        ws1 = tmp.path().join("ws1").display().to_string(),
        ws2 = tmp.path().join("ws2").display().to_string(),
    );
    let raw: tau::config::TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = ResolvedConfig::from_raw(raw).unwrap();
    let backend_cfg = &resolved.raw.backends["agy"];
    let backend = AcpBackend::new("agy".into(), backend_cfg.clone(), 4);

    let mut env = BTreeMap::new();
    env.insert("PATH".into(), "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".into());

    // Profile 1: managed (--sandbox + auto cli_dir_name + extra dir + state dir)
    let p1 = &resolved.raw.profiles["managed_prof"];
    let plan1 = resolve_managed_plan(&resolved, "managed_prof", p1, "agy", backend_cfg, None, None)
        .unwrap()
        .unwrap();
    let h1 = backend
        .open_session(
            "managed_prof",
            &tmp.path().join("ws1"),
            None,
            &SessionOverrides {
                acp_args: Some(plan1.build_effective_args(&backend_cfg.args)),
                ..Default::default()
            },
            &env,
        )
        .await
        .unwrap();
    let (vtx1, _) = watch::channel(TurnView::default());
    let (ctx1, mut crx1) = mpsc::unbounded_channel();
    backend
        .prompt(
            &h1,
            PromptInput { text: "argv".into(), attachments: vec![] },
            TurnSink { view_tx: vtx1, control_tx: ctx1 },
        )
        .await
        .unwrap();
    let argv1: Vec<String> = match crx1.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, .. } => serde_json::from_str(&final_text).unwrap(),
        other => panic!("unexpected: {other:?}"),
    };
    assert!(argv1.contains(&"--sandbox".to_string()));
    assert!(!argv1.contains(&"--dangerously-skip-permissions".to_string()));
    assert!(argv1.windows(2).any(|w| w == ["--cli_dir_name", "tau-managed_prof"]));
    assert!(argv1
        .windows(2)
        .any(|w| w[0] == "--add-dir" && w[1] == tmp.path().join("state").display().to_string()));
    assert!(argv1
        .windows(2)
        .any(|w| w[0] == "--add-dir" && w[1] == tmp.path().join("extra").display().to_string()));

    // Profile 2: trusted (--dangerously-skip-permissions, NO --sandbox, distinct cli_dir_name)
    let p2 = &resolved.raw.profiles["trusted_prof"];
    let plan2 = resolve_managed_plan(&resolved, "trusted_prof", p2, "agy", backend_cfg, None, None)
        .unwrap()
        .unwrap();
    let h2 = backend
        .open_session(
            "trusted_prof",
            &tmp.path().join("ws2"),
            None,
            &SessionOverrides {
                acp_args: Some(plan2.build_effective_args(&backend_cfg.args)),
                ..Default::default()
            },
            &env,
        )
        .await
        .unwrap();
    let (vtx2, _) = watch::channel(TurnView::default());
    let (ctx2, mut crx2) = mpsc::unbounded_channel();
    backend
        .prompt(
            &h2,
            PromptInput { text: "argv".into(), attachments: vec![] },
            TurnSink { view_tx: vtx2, control_tx: ctx2 },
        )
        .await
        .unwrap();
    let argv2: Vec<String> = match crx2.recv().await.unwrap() {
        ControlEvent::TurnComplete { final_text, .. } => serde_json::from_str(&final_text).unwrap(),
        other => panic!("unexpected: {other:?}"),
    };
    assert!(argv2.contains(&"--dangerously-skip-permissions".to_string()));
    assert!(!argv2.contains(&"--sandbox".to_string()));
    assert!(argv2.windows(2).any(|w| w == ["--cli_dir_name", "tau-trusted-dev"]));

    backend.shutdown().await;
}

fn write_fake_tau_binary(path: &std::path::Path, version: &str, check_config_ok: bool) {
    let exit_code = if check_config_ok { 0 } else { 1 };
    let script = format!(
        "#!/bin/sh\n\
         if [ \"$1\" = \"--version\" ]; then\n\
           echo \"tau {version}\"\n\
           exit 0\n\
         fi\n\
         for arg in \"$@\"; do\n\
           if [ \"$arg\" = \"check-config\" ]; then\n\
             if [ \"{exit_code}\" -eq 0 ]; then\n\
               echo \"OK: fake check-config ({version})\"\n\
             else\n\
               echo \"ERROR: invalid config ({version})\" >&2\n\
             fi\n\
             exit {exit_code}\n\
           fi\n\
         done\n\
         echo \"tau {version}\"\n"
    );
    std::fs::write(path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

struct MockService {
    active: bool,
    restarts: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    fail_first_restart: bool,
}

#[async_trait::async_trait]
impl tau::update::ServiceManager for MockService {
    fn describe(&self) -> String {
        "mock-service".to_string()
    }

    async fn is_active(&self) -> anyhow::Result<bool> {
        Ok(self.active)
    }

    async fn restart(&self, _detach: bool) -> anyhow::Result<()> {
        let prev = self
            .restarts
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.fail_first_restart && prev == 0 {
            anyhow::bail!("simulated restart failure");
        }
        Ok(())
    }
}

#[tokio::test]
async fn update_github_releases_mock_check_install_and_tamper_rejection() {
    use axum::{http::StatusCode, routing::get, Json, Router};
    use std::sync::Arc;
    use tau::update::{
        run_update_with_runtime, sha256_bytes, UpdateOptions, UpdateRuntime, UpdateStatus,
    };

    let tmp = TempDir::new().unwrap();
    let target = "aarch64-apple-darwin";
    let asset_name = format!("tau-v0.2.0-{target}.tar.gz");

    // Build a real .tar.gz archive containing a valid fake `tau` binary
    let pkg_dir = tmp.path().join("pkg");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    write_fake_tau_binary(&pkg_dir.join("tau"), "0.2.0", true);

    let archive_path = tmp.path().join(&asset_name);
    let tar_status = std::process::Command::new("/usr/bin/tar")
        .args([
            "-czf",
            archive_path.to_str().unwrap(),
            "-C",
            pkg_dir.to_str().unwrap(),
            "tau",
        ])
        .status()
        .unwrap();
    assert!(tar_status.success(), "tar archive creation must succeed");
    let good_archive_bytes = Arc::new(std::fs::read(&archive_path).unwrap());
    let good_sha256 = sha256_bytes(&good_archive_bytes);

    // 1-byte tampered copy of the archive
    let mut tampered = (*good_archive_bytes).clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    let tampered_bytes = Arc::new(tampered);

    let sums_body = Arc::new(format!("{good_sha256}  {asset_name}\n"));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let base_for_latest = base_url.clone();
    let base_for_tampered = base_url.clone();
    let asset_for_latest = asset_name.clone();
    let asset_for_tampered = asset_name.clone();
    let good_dl = Arc::clone(&good_archive_bytes);
    let bad_dl = Arc::clone(&tampered_bytes);
    let sums_dl = Arc::clone(&sums_body);

    let app = Router::new()
        .route(
            "/repos/example-org/tau/releases/latest",
            get(move || {
                let base = base_for_latest.clone();
                let asset = asset_for_latest.clone();
                async move {
                    Json(json!({
                        "tag_name": "v0.2.0",
                        "assets": [
                            {
                                "name": asset,
                                "browser_download_url": format!("{base}/download/good.tar.gz")
                            },
                            {
                                "name": "SHA256SUMS",
                                "browser_download_url": format!("{base}/download/SHA256SUMS")
                            }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/repos/example-org/tau/releases/tags/v0.2.0-tampered",
            get(move || {
                let base = base_for_tampered.clone();
                let asset = asset_for_tampered.clone();
                async move {
                    Json(json!({
                        "tag_name": "v0.2.0",
                        "assets": [
                            {
                                "name": asset,
                                "browser_download_url": format!("{base}/download/tampered.tar.gz")
                            },
                            {
                                "name": "SHA256SUMS",
                                "browser_download_url": format!("{base}/download/SHA256SUMS")
                            }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/download/good.tar.gz",
            get(move || {
                let bytes = Arc::clone(&good_dl);
                async move { (StatusCode::OK, (*bytes).clone()) }
            }),
        )
        .route(
            "/download/tampered.tar.gz",
            get(move || {
                let bytes = Arc::clone(&bad_dl);
                async move { (StatusCode::OK, (*bytes).clone()) }
            }),
        )
        .route(
            "/download/SHA256SUMS",
            get(move || {
                let body = Arc::clone(&sums_dl);
                async move { (StatusCode::OK, (*body).clone()) }
            }),
        );

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.1.0", true);
    let original_bytes = std::fs::read(&install_path).unwrap();

    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(&cfg_path, "[hub]\nname = \"test\"\n").unwrap();

    let runtime = UpdateRuntime {
        github_api_base: base_url.clone(),
        current_version: "0.1.0".to_string(),
        ..Default::default()
    };
    let svc = MockService {
        active: true,
        restarts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        fail_first_restart: false,
    };

    // 1. `--check` reports update available without modifying the installed binary
    let mut check_opts = UpdateOptions::default_with_config(cfg_path.clone());
    check_opts.repo = Some("example-org/tau".to_string());
    check_opts.target = Some(target.to_string());
    check_opts.install_path = Some(install_path.clone());
    check_opts.check = true;
    check_opts.no_restart = true;

    let check_out = run_update_with_runtime(&check_opts, &runtime, &svc)
        .await
        .unwrap();
    assert_eq!(check_out.status, UpdateStatus::CheckUpdateAvailable);
    assert_eq!(check_out.target_version.as_deref(), Some("v0.2.0"));
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);
    assert!(!bin_dir.join(".tau.prev").exists());

    // 2. 1-byte tampered archive fails SHA-256 verification hard and leaves live binary untouched
    let mut tamper_opts = UpdateOptions::default_with_config(cfg_path.clone());
    tamper_opts.repo = Some("example-org/tau".to_string());
    tamper_opts.version = Some("v0.2.0-tampered".to_string());
    tamper_opts.target = Some(target.to_string());
    tamper_opts.install_path = Some(install_path.clone());
    tamper_opts.no_restart = true;

    let tamper_err = run_update_with_runtime(&tamper_opts, &runtime, &svc)
        .await
        .unwrap_err();
    assert!(
        tamper_err.to_string().contains("SHA-256 verification failed"),
        "expected SHA-256 mismatch error, got: {tamper_err}"
    );
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);

    // 3. Full download + SHA-256 verify + tar extraction + atomic swap (`--no-restart`)
    let mut install_opts = UpdateOptions::default_with_config(cfg_path.clone());
    install_opts.repo = Some("example-org/tau".to_string());
    install_opts.target = Some(target.to_string());
    install_opts.install_path = Some(install_path.clone());
    install_opts.no_restart = true;

    let out = run_update_with_runtime(&install_opts, &runtime, &svc)
        .await
        .unwrap();
    assert_eq!(out.status, UpdateStatus::Updated);
    assert_eq!(out.target_version.as_deref(), Some("v0.2.0"));
    assert_eq!(out.sha256.as_deref(), Some(good_sha256.as_str()));
    assert_eq!(std::fs::read(bin_dir.join(".tau.prev")).unwrap(), original_bytes);

    let ver_out = std::process::Command::new(&install_path)
        .arg("--version")
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&ver_out.stdout).trim(), "tau 0.2.0");

    // No stray .tau.update.*.tmp files left behind
    let stray: Vec<_> = std::fs::read_dir(&bin_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tau.update."))
        .collect();
    assert!(stray.is_empty(), "found stray staging files: {stray:?}");

    server.abort();
}

#[tokio::test]
async fn update_from_binary_swaps_good_and_rejects_bad_check_config() {
    use std::sync::Arc;
    use tau::update::{
        run_update_with_runtime, sha256_file, UpdateOptions, UpdateRuntime, UpdateStatus,
    };

    let tmp = TempDir::new().unwrap();
    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.1.0", true);
    let original_bytes = std::fs::read(&install_path).unwrap();

    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(&cfg_path, "[hub]\nname = \"test\"\n").unwrap();

    let svc = MockService {
        active: false,
        restarts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        fail_first_restart: false,
    };
    let runtime = UpdateRuntime::default();

    // 1. Bad fake binary failing `check-config` must leave live binary untouched & clean up staging
    let bad_candidate = tmp.path().join("tau-bad");
    write_fake_tau_binary(&bad_candidate, "0.2.0", false);

    let mut bad_opts = UpdateOptions::default_with_config(cfg_path.clone());
    bad_opts.from_binary = Some(bad_candidate);
    bad_opts.install_path = Some(install_path.clone());
    bad_opts.no_restart = true;

    let err = run_update_with_runtime(&bad_opts, &runtime, &svc)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("check-config failed"),
        "expected check-config failure, got: {err}"
    );
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);
    assert!(!bin_dir.join(".tau.prev").exists());
    let stray: Vec<_> = std::fs::read_dir(&bin_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tau.update."))
        .collect();
    assert!(stray.is_empty(), "staging temp file must be cleaned up on failure");

    // 2. Good fake binary with matching `--sha256` swaps cleanly and creates `.tau.prev`
    let good_candidate = tmp.path().join("tau-good");
    write_fake_tau_binary(&good_candidate, "0.2.5", true);
    let good_bytes = std::fs::read(&good_candidate).unwrap();
    let good_digest = sha256_file(&good_candidate).unwrap();

    let mut good_opts = UpdateOptions::default_with_config(cfg_path.clone());
    good_opts.from_binary = Some(good_candidate);
    good_opts.sha256 = Some(good_digest);
    good_opts.install_path = Some(install_path.clone());
    good_opts.no_restart = true;

    let out = run_update_with_runtime(&good_opts, &runtime, &svc)
        .await
        .unwrap();
    assert_eq!(out.status, UpdateStatus::Updated);
    assert_eq!(std::fs::read(&install_path).unwrap(), good_bytes);
    assert_eq!(std::fs::read(bin_dir.join(".tau.prev")).unwrap(), original_bytes);
}

#[tokio::test]
async fn update_healthcheck_failure_triggers_automatic_rollback() {
    use axum::{http::StatusCode, routing::get, Json, Router};
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc,
    };
    use tau::update::{run_update_with_runtime, UpdateOptions, UpdateRuntime, UpdateStatus};

    let tmp = TempDir::new().unwrap();
    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.1.0", true);
    let original_bytes = std::fs::read(&install_path).unwrap();

    let new_candidate = tmp.path().join("tau-v2");
    write_fake_tau_binary(&new_candidate, "0.2.0", true);
    let new_bytes = std::fs::read(&new_candidate).unwrap();

    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(&cfg_path, "[hub]\nname = \"test\"\n").unwrap();

    // Unhealthy mock /health server (always 503)
    let bad_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bad_addr = bad_listener.local_addr().unwrap();
    let bad_app = Router::new().route(
        "/health",
        get(|| async { (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "ok": false }))) }),
    );
    let bad_server = tokio::spawn(async move {
        let _ = axum::serve(bad_listener, bad_app).await;
    });

    let restarts = Arc::new(AtomicUsize::new(0));
    let svc = MockService {
        active: true,
        restarts: Arc::clone(&restarts),
        fail_first_restart: false,
    };
    let runtime = UpdateRuntime {
        health_url_override: Some(format!("http://{bad_addr}/health")),
        health_timeout: Duration::from_millis(400),
        health_poll_interval: Duration::from_millis(80),
        ..Default::default()
    };

    let mut opts = UpdateOptions::default_with_config(cfg_path.clone());
    opts.from_binary = Some(new_candidate.clone());
    opts.install_path = Some(install_path.clone());
    opts.no_restart = false;

    let err = run_update_with_runtime(&opts, &runtime, &svc)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("rolled back"),
        "expected rollback error message, got: {err}"
    );
    // Original binary bytes MUST be restored over install_path!
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);
    // Restart called twice: once for the update, once to bring back the rolled-back binary
    assert_eq!(restarts.load(AtomicOrdering::SeqCst), 2);
    bad_server.abort();

    // Now test healthy /health server (200 OK {"ok": true}) -> succeeds with 1 restart
    let ok_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ok_addr = ok_listener.local_addr().unwrap();
    let ok_app = Router::new().route(
        "/health",
        get(|| async { (StatusCode::OK, Json(json!({ "ok": true }))) }),
    );
    let ok_server = tokio::spawn(async move {
        let _ = axum::serve(ok_listener, ok_app).await;
    });

    let restarts2 = Arc::new(AtomicUsize::new(0));
    let svc2 = MockService {
        active: true,
        restarts: Arc::clone(&restarts2),
        fail_first_restart: false,
    };
    let runtime2 = UpdateRuntime {
        health_url_override: Some(format!("http://{ok_addr}/health")),
        health_timeout: Duration::from_secs(2),
        health_poll_interval: Duration::from_millis(50),
        ..Default::default()
    };

    let out = run_update_with_runtime(&opts, &runtime2, &svc2)
        .await
        .unwrap();
    assert_eq!(out.status, UpdateStatus::Updated);
    assert_eq!(std::fs::read(&install_path).unwrap(), new_bytes);
    assert_eq!(restarts2.load(AtomicOrdering::SeqCst), 1);
    ok_server.abort();
}



