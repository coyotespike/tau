//! End-to-end integration tests for generic, zero-PII, owner-only 1-Tap Action Approval Cards:
//! - HTTP API (`POST /approvals`, `GET /approvals`, `POST /approvals/{id}/cancel`, auth & ZERO approve path)
//! - Owner-only private-chat Telegram callback enforcement (`actapp:<token>:<mode>` & `:cancel`)
//! - Atomic CAS double-tap rejection, `0600` manifest JSON verification, and handler execution
//! - Orchestrator `tau approval` subcommand allowlisting

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;

use tau::agy_perms::{
    check_orchestrator_tau_command_line, OrchestratorCommandCheck, ORCHESTRATOR_TAU_SUBCOMMANDS,
};
use tau::approvals::{decode_action_approval_cb, ActionApprovalManifest};
use tau::backend::AgentBackend;
use tau::config::{ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::http::{build_router, resolve_http_tokens, HttpState};
use tau::session::ProfileRunner;
use tau::telegram::{TelegramClient, TgCallbackQuery, TgChat, TgMessage, TgUser};

#[derive(Debug, Clone)]
struct RecordedTgCall {
    method: String,
    body: Value,
}

async fn spawn_mock_telegram() -> (String, Arc<StdMutex<Vec<RecordedTgCall>>>) {
    let calls: Arc<StdMutex<Vec<RecordedTgCall>>> = Arc::new(StdMutex::new(Vec::new()));
    let msg_seq = Arc::new(std::sync::atomic::AtomicI64::new(100));

    let calls_ref = Arc::clone(&calls);
    let seq_ref = Arc::clone(&msg_seq);
    let app = Router::new().route(
        "/bot{token}/{method}",
        post(
            move |axum::extract::Path((_token, method)): axum::extract::Path<(String, String)>,
                  Json(body): Json<Value>| {
                let calls = Arc::clone(&calls_ref);
                let seq = Arc::clone(&seq_ref);
                async move {
                    calls.lock().unwrap().push(RecordedTgCall {
                        method: method.clone(),
                        body: body.clone(),
                    });
                    if method == "sendMessage" {
                        let mid = seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let chat_id = body
                            .get("chat_id")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(123456789);
                        return Json(json!({
                            "ok": true,
                            "result": {
                                "message_id": mid,
                                "chat": { "id": chat_id, "type": "private" },
                                "text": body.get("text").and_then(|v| v.as_str()).unwrap_or("")
                            }
                        }));
                    }
                    Json(json!({ "ok": true, "result": true }))
                }
            },
        ),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), calls)
}

fn make_tg_msg(chat_id: i64, chat_type: &str, message_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id,
        chat: TgChat {
            id: chat_id,
            chat_type: chat_type.to_string(),
        },
        message_thread_id: None,
        from: Some(TgUser {
            id: 123456789,
            username: Some("owner".to_string()),
        }),
        text: Some(text.to_string()),
        caption: None,
        document: None,
        photo: None,
        voice: None,
        media_group_id: None,
    }
}

fn build_test_config(dir: &Path, handler_script: &Path) -> ResolvedConfig {
    let state_db = dir.join("state").join("tau.sqlite");
    let ws = dir.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let secrets = dir.join("secrets.env");
    std::fs::write(
        &secrets,
        "LOCAL_HTTP_TOKEN=tok-local-test-secret\nBOARD_READ_TOKEN=tok-board-read-only\nTG_BOT_TOKEN=fake-bot-token\n",
    )
    .unwrap();

    let raw_toml = format!(
        r#"
[hub]
name = "approval-it-hub"
state_db = {:?}

[security]
allowed_telegram_user_ids = [123456789]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[http]
enabled = true
bind = "127.0.0.1:0"

[[http.tokens]]
name = "local-worker"
token_env = "LOCAL_HTTP_TOKEN"
profiles = ["main"]
targets = ["delegate", "isolated", "active_chat"]

[[http.tokens]]
name = "board-reader"
token_env = "BOARD_READ_TOKEN"
profiles = ["main"]
targets = ["board_read"]

[backends.cli]
kind = "headless_cli"
command = "/usr/local/bin/claude"

[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "cli"
[profiles.main.telegram]
token_env = "TG_BOT_TOKEN"
default_chat_id = 123456789
allowed_group_chat_ids = [-100999888]

[approvals.handlers.pdf_sign]
command = {:?}
args = ["--verify-sha"]
timeout_secs = 30
allowed_modes = ["sign_only", "sign_and_email"]
"#,
        state_db.display().to_string(),
        secrets.display().to_string(),
        ws.display().to_string(),
        handler_script.display().to_string(),
    );
    let raw: TauConfig = toml::from_str(&raw_toml).expect("valid integration TOML");
    ResolvedConfig::from_raw(raw).expect("valid resolved config")
}

#[cfg(unix)]
#[tokio::test]
async fn approvals_http_and_owner_only_telegram_callback_end_to_end() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().unwrap();
    let run_count_file = dir.path().join("run_count.log");
    let manifest_dump_file = dir.path().join("manifest_dump.json");
    let handler_script = dir.path().join("sign_handler.sh");
    std::fs::write(
        &handler_script,
        format!(
            "#!/bin/sh\necho \"run:$1:$2\" >> {:?}\ncat \"$2\" > {:?}\necho \"Signed PDF OK\"\n",
            run_count_file.display().to_string(),
            manifest_dump_file.display().to_string(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&handler_script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let cfg = Arc::new(build_test_config(dir.path(), &handler_script));
    let db = Db::open(&cfg.state_db_path).unwrap();
    let (tg_base, tg_calls) = spawn_mock_telegram().await;
    let tg = Arc::new(
        TelegramClient::with_base_url("test-bot".into(), "fake-bot-token".into(), tg_base)
            .unwrap(),
    );

    let backends: Arc<HashMap<String, Arc<dyn AgentBackend>>> = Arc::new(HashMap::new());
    let runner = ProfileRunner::new(
        "main".to_string(),
        cfg.raw.profiles["main"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        backends,
        Some(Arc::clone(&tg)),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = listener.local_addr().unwrap();

    let mut runners = HashMap::new();
    runners.insert("main".to_string(), Arc::clone(&runner));
    let http_state = HttpState {
        config: Arc::clone(&cfg),
        db: db.clone(),
        runners: Arc::new(runners),
        allowed_hosts: vec![http_addr.to_string()],
        scoped_tokens: resolve_http_tokens(&cfg),
    };
    let app = build_router(http_state, 65_536);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base_url = format!("http://{http_addr}");

    // 1. Auth checks: missing bearer -> 401; board_read-only token -> 403
    let sample_body = json!({
        "profile": "main",
        "handler": "pdf_sign",
        "title": "Blocked",
        "summary": "Blocked",
        "payload": {"doc": "x.pdf"},
        "buttons": [{"mode": "sign_only", "label": "Sign Only"}]
    });
    let unauth = client
        .post(format!("{base_url}/approvals"))
        .json(&sample_body)
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    let read_only = client
        .post(format!("{base_url}/approvals"))
        .header("Authorization", "Bearer tok-board-read-only")
        .json(&sample_body)
        .send()
        .await
        .unwrap();
    assert_eq!(read_only.status(), reqwest::StatusCode::FORBIDDEN);

    // 2. Create approval card via POST /approvals
    let create_resp = client
        .post(format!("{base_url}/approvals"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .json(&json!({
            "profile": "main",
            "handler": "pdf_sign",
            "title": "Vendor NDA",
            "summary": "Standard mutual NDA, $0 obligation.",
            "payload": {"doc": "nda.pdf", "unsigned_sha256": "abc123"},
            "buttons": [
                {"mode": "sign_only", "label": "Sign Only"},
                {"mode": "sign_and_email", "label": "Sign & Email"}
            ],
            "ttl_secs": 3600
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_resp.status(), reqwest::StatusCode::CREATED);
    let created_json: Value = create_resp.json().await.unwrap();
    let approval_id = created_json["approval_id"].as_str().unwrap().to_string();
    assert_eq!(created_json["status"], "pending");
    assert!(created_json.get("token").is_none(), "HTTP view must not leak callback token");
    let card_msg_id = created_json["message_id"].as_i64().expect("message_id stored");

    // 3. ZERO HTTP approve path: POST /approvals/{id}/approve does not exist (404)
    let no_http_approve = client
        .post(format!("{base_url}/approvals/{approval_id}/approve"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(no_http_approve.status(), reqwest::StatusCode::NOT_FOUND);

    // 4. List approvals via GET /approvals
    let list_resp: Value = client
        .get(format!("{base_url}/approvals?profile=main&status=pending"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_resp["approvals"].as_array().unwrap().len(), 1);
    assert_eq!(list_resp["approvals"][0]["approval_id"], approval_id);

    // Extract callback_data from the Telegram inline keyboard sent by POST /approvals
    let sign_cb_data = {
        let calls = tg_calls.lock().unwrap();
        let send_call = calls
            .iter()
            .find(|c| c.method == "sendMessage")
            .expect("expected Telegram sendMessage");
        let rows = send_call.body["reply_markup"]["inline_keyboard"]
            .as_array()
            .unwrap();
        assert_eq!(rows.len(), 2, "expected action row + cancel row");
        let btn0 = rows[0][0]["callback_data"].as_str().unwrap().to_string();
        let cancel_btn = rows[1][0]["callback_data"].as_str().unwrap();
        assert!(decode_action_approval_cb(&btn0).is_some());
        assert_eq!(decode_action_approval_cb(cancel_btn).unwrap().1, "cancel");
        btn0
    };

    // 5. Non-owner callback rejected (DB stays pending, script never runs)
    runner
        .handle_callback_query(
            1001,
            TgCallbackQuery {
                id: "cb-nonowner".into(),
                from: TgUser {
                    id: 999999,
                    username: Some("intruder".into()),
                },
                message: Some(make_tg_msg(123456789, "private", card_msg_id, "card")),
                data: Some(sign_cb_data.clone()),
            },
        )
        .await;
    assert_eq!(
        db.get_action_approval(approval_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        "pending"
    );
    assert!(!run_count_file.exists());

    // 6. Group-chat callback rejected even when from owner!
    runner
        .handle_callback_query(
            1002,
            TgCallbackQuery {
                id: "cb-group".into(),
                from: TgUser {
                    id: 123456789,
                    username: Some("owner".into()),
                },
                message: Some(make_tg_msg(-100999888, "supergroup", card_msg_id, "card")),
                data: Some(sign_cb_data.clone()),
            },
        )
        .await;
    assert_eq!(
        db.get_action_approval(approval_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        "pending"
    );
    assert!(!run_count_file.exists());

    // 7. Owner private-chat tap claims atomically, edits to "⏳ Running...", spawns handler, completes!
    runner
        .handle_callback_query(
            1003,
            TgCallbackQuery {
                id: "cb-owner-1".into(),
                from: TgUser {
                    id: 123456789,
                    username: Some("owner".into()),
                },
                message: Some(make_tg_msg(123456789, "private", card_msg_id, "card")),
                data: Some(sign_cb_data.clone()),
            },
        )
        .await;

    // Immediate double-tap replay must lose CAS and NOT execute handler twice
    runner
        .handle_callback_query(
            1004,
            TgCallbackQuery {
                id: "cb-owner-dup".into(),
                from: TgUser {
                    id: 123456789,
                    username: Some("owner".into()),
                },
                message: Some(make_tg_msg(123456789, "private", card_msg_id, "card")),
                data: Some(sign_cb_data.clone()),
            },
        )
        .await;

    // Wait briefly for the spawned background handler to finish
    let mut final_row = None;
    for _ in 0..40 {
        let row = db
            .get_action_approval(approval_id.clone())
            .await
            .unwrap()
            .unwrap();
        if row.status == "executed" || row.status == "failed" {
            final_row = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let final_row = final_row.expect("approval should finish executing");
    assert_eq!(final_row.status, "executed");
    assert_eq!(final_row.selected_mode.as_deref(), Some("sign_only"));
    assert_eq!(final_row.approved_by_user_id, Some(123456789));
    assert!(final_row
        .result_summary
        .as_deref()
        .unwrap_or("")
        .contains("Signed PDF OK"));

    // Verify handler ran EXACTLY ONCE
    let run_lines: Vec<String> = std::fs::read_to_string(&run_count_file)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(run_lines.len(), 1, "handler must run exactly once");

    // Verify 0600 immutable manifest JSON
    let manifest_path = dir
        .path()
        .join("state")
        .join("approvals")
        .join(format!("{approval_id}.json"));
    let perms = std::fs::metadata(&manifest_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(perms, 0o600);
    let manifest: ActionApprovalManifest =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest.approval_id, approval_id);
    assert_eq!(manifest.handler_name, "pdf_sign");
    assert_eq!(manifest.mode, "sign_only");
    assert_eq!(manifest.approved_by_telegram_id, 123456789);
    assert_eq!(manifest.payload_sha256, final_row.payload_sha256);
    assert_eq!(manifest.payload["doc"], "nda.pdf");

    // Verify Telegram saw both "⏳" running edit and "✅" completed edit
    {
        let calls = tg_calls.lock().unwrap();
        let edits: Vec<String> = calls
            .iter()
            .filter(|c| c.method == "editMessageText")
            .map(|c| c.body["text"].as_str().unwrap_or("").to_string())
            .collect();
        assert!(
            edits.iter().any(|t| t.contains("⏳")),
            "expected running status edit; edits={edits:?}"
        );
        assert!(
            edits.iter().any(|t| t.contains("✅") && t.contains("Signed PDF OK")),
            "expected final completed edit; edits={edits:?}"
        );
    }

    // 8. Create a second approval and cancel via HTTP POST /approvals/{id}/cancel
    let created2: Value = client
        .post(format!("{base_url}/approvals"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .json(&json!({
            "profile": "main",
            "handler": "pdf_sign",
            "title": "Cancel Me",
            "summary": "Will cancel via API",
            "payload": {"doc": "cancel.pdf"},
            "buttons": [{"mode": "sign_only", "label": "Sign Only"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let aid2 = created2["approval_id"].as_str().unwrap();
    let cancel_resp = client
        .post(format!("{base_url}/approvals/{aid2}/cancel"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        db.get_action_approval(aid2.into())
            .await
            .unwrap()
            .unwrap()
            .status,
        "cancelled"
    );

    // Second cancel returns 409 Conflict
    let cancel_again = client
        .post(format!("{base_url}/approvals/{aid2}/cancel"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(cancel_again.status(), reqwest::StatusCode::CONFLICT);

    // 9. Create a third approval and cancel via owner Telegram `:cancel` inline button
    let created3: Value = client
        .post(format!("{base_url}/approvals"))
        .header("Authorization", "Bearer tok-local-test-secret")
        .json(&json!({
            "profile": "main",
            "handler": "pdf_sign",
            "title": "Telegram Cancel Test",
            "summary": "Will cancel via inline button",
            "payload": {"doc": "tg-cancel.pdf"},
            "buttons": [{"mode": "sign_only", "label": "Sign Only"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let aid3 = created3["approval_id"].as_str().unwrap();
    let msg3 = created3["message_id"].as_i64().unwrap();
    let cancel_cb3 = {
        let calls = tg_calls.lock().unwrap();
        let send_call = calls
            .iter()
            .rev()
            .find(|c| c.method == "sendMessage")
            .expect("expected 3rd sendMessage");
        let rows = send_call.body["reply_markup"]["inline_keyboard"]
            .as_array()
            .unwrap();
        rows[1][0]["callback_data"].as_str().unwrap().to_string()
    };
    runner
        .handle_callback_query(
            1005,
            TgCallbackQuery {
                id: "cb-cancel-tg".into(),
                from: TgUser {
                    id: 123456789,
                    username: Some("owner".into()),
                },
                message: Some(make_tg_msg(123456789, "private", msg3, "card")),
                data: Some(cancel_cb3),
            },
        )
        .await;
    let row3 = db.get_action_approval(aid3.into()).await.unwrap().unwrap();
    assert_eq!(row3.status, "cancelled");
    assert_eq!(row3.selected_mode.as_deref(), Some("cancel"));
}

#[test]
fn orchestrator_allowlists_tau_approval_subcommand() {
    assert!(ORCHESTRATOR_TAU_SUBCOMMANDS.contains(&"approval"));
    assert_eq!(
        check_orchestrator_tau_command_line(
            "tau approval create --profile main --handler pdf_sign --title T --summary S --payload-file /tmp/p.json --button sign:Sign",
            &[],
        ),
        OrchestratorCommandCheck::Allowed
    );
    assert_eq!(
        check_orchestrator_tau_command_line("tau approval list --status pending", &[]),
        OrchestratorCommandCheck::Allowed
    );
    assert_eq!(
        check_orchestrator_tau_command_line("tau approval cancel appr-1234567890ab", &[]),
        OrchestratorCommandCheck::Allowed
    );
}
