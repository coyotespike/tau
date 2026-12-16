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
}

#[test]
fn telegram_security_and_formatting() {
    let allowed: HashSet<i64> = [123456789].into_iter().collect();

    // Private chat from owner -> allowed
    let ok_msg = TgMessage {
        message_id: 1,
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
    assert!(is_auto_sandbox_safe("read", &[inside_file.clone()], ws.path()));
    assert!(!is_auto_sandbox_safe("execute", &[inside_file.clone()], ws.path()));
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

    let summary = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(987_654_321),
        force: false,
    })
    .expect("tau init must succeed");

    assert!(summary.config_path.exists());
    assert!(summary.secrets_path.exists());
    assert!(ws_path.join("AGENTS.md").exists());
    assert!(ws_path.join("GEMINI.md").exists());
    assert!(ws_path.join("CLAUDE.md").exists());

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

    // Re-running without --force must refuse to overwrite existing config
    let err = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(111_222_333),
        force: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("--force"), "got: {err}");

    // Re-running with --force succeeds and updates config
    run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path,
        telegram_user_id: Some(111_222_333),
        force: true,
    })
    .expect("tau init --force must succeed");
    let updated = ResolvedConfig::load(&cfg_path).unwrap();
    assert!(updated.allowed_users.contains(&111_222_333));
}

