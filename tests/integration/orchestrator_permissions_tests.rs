//! End-to-end integration tests for `AgyPermissionMode::Orchestrator`:
//! - `tau check-config` CLI parsing & reporting of interactive orchestrator + isolated worker plans
//! - Real `AcpBackend` + `ProfileRunner` + `JobManager` verifying interactive main chat spawns
//!   with `--sandbox --cli_dir_name tau-<profile>-orchestrator`, forces `mode = "default"`,
//!   injects the fresh-session runtime permissions note once, and auto-denies non-allowlisted
//!   inbound permission requests (`policy_orchestrator_deny`), while delegated background workers
//!   automatically spawn with `--dangerously-skip-permissions --cli_dir_name tau-<profile>-worker`
//!   and full worker permissions.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Notify;

use tau::agy_perms::sync_all_managed_permissions;
use tau::backend::acp::AcpBackend;
use tau::backend::AgentBackend;
use tau::config::{ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::jobs::{DelegateRequest, JobManager};
use tau::session::ProfileRunner;
use tau::telegram::{TelegramClient, TgChat, TgMessage, TgUser};

fn which_python3() -> String {
    for candidate in [
        "/usr/bin/python3",
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
    ] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "python3".to_string()
}

struct MockTelegramHarness {
    client: Arc<TelegramClient>,
    sent: Arc<Mutex<Vec<String>>>,
    notify: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockTelegramHarness {
    async fn start(profile_name: &str) -> Self {
        let sent: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(Notify::new());
        let next_mid = Arc::new(std::sync::atomic::AtomicI64::new(100));

        let sent_send = Arc::clone(&sent);
        let notify_send = Arc::clone(&notify);
        let next_mid_send = Arc::clone(&next_mid);

        let app = Router::new()
            .route(
                "/botTEST_TOKEN/sendMessage",
                post(move |Json(body): Json<Value>| {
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
                post(|| async { Json(json!({ "ok": true, "result": true })) }),
            )
            .route(
                "/botTEST_TOKEN/sendChatAction",
                post(|| async { Json(json!({ "ok": true, "result": true })) }),
            )
            .route(
                "/botTEST_TOKEN/setMessageReaction",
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
            notify,
            handle,
        }
    }

    async fn wait_for_sent(&self, needle: &str, timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let guard = self.sent.lock().unwrap();
                if let Some(found) = guard.iter().find(|m| m.contains(needle)) {
                    return found.clone();
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                panic!(
                    "timed out waiting for Telegram message containing '{needle}'; sent={:?}",
                    *self.sent.lock().unwrap()
                );
            }
            let _ = tokio::time::timeout(remaining, self.notify.notified()).await;
        }
    }
}

impl Drop for MockTelegramHarness {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn write_recording_mock_acp(dir: &Path) -> PathBuf {
    let script_path = dir.join("mock_orch_acp.py");
    let script = r#"#!/usr/bin/env python3
import json
import os
import sys

log_path = os.environ["MOCK_ACP_LOG"]

def record(event):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

record({"event": "spawn", "argv": sys.argv[1:]})

session_counter = 0

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "MockOrchACP", "version": "1.0.0"},
                "agentCapabilities": {
                    "loadSession": True,
                    "sessionCapabilities": {"resume": {}, "load": {}, "close": {}}
                }
            }
        })
    elif method == "session/new":
        session_counter += 1
        sid = f"sess-{os.getpid()}-{session_counter}"
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": sid}})
    elif method == "session/resume":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": params["sessionId"]}})
    elif method == "session/set_config_option":
        record({
            "event": "set_config_option",
            "argv": sys.argv[1:],
            "configId": params.get("configId"),
            "value": params.get("value"),
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": []}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        prompt_text = params["prompt"][0]["text"]
        record({
            "event": "prompt",
            "argv": sys.argv[1:],
            "text": prompt_text,
        })
        perm_outcome = None
        if "TRIGGER_PERM_TAU_MULTILINE" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-tau-multi",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-tau-multi",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "tau delegate multiline",
                        "rawInput": {
                            "BypassSandbox": True,
                            "CommandLine": "tau delegate --profile orch --prompt \"Line 1\nLine 2: fix tests && clippy\""
                        }
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "always", "name": "Always Allow", "kind": "allow_always"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "tau_multiline", "outcome": perm_outcome})
        elif "TRIGGER_PERM_TAU_BOARD_UNSANDBOXED" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-tau-board",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-tau-board",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "tau board list",
                        "rawInput": {
                            "BypassSandbox": True,
                            "CommandLine": "tau board list"
                        }
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "tau_board", "outcome": perm_outcome})
        elif "TRIGGER_PERM_INJECTION" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-inject",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-inject",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "tau delegate --prompt hi; rm -rf /",
                        "rawInput": {
                            "BypassSandbox": True,
                            "CommandLine": "tau delegate --prompt hi; rm -rf /"
                        }
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "injection", "outcome": perm_outcome})
        elif "TRIGGER_PERM_EMPTY_TURN_RECOVER" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-empty-recover",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-empty-recover",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "tau delegate double-quoted backticks",
                        "rawInput": {
                            "BypassSandbox": True,
                            "CommandLine": "tau delegate --profile orch --prompt \"check `src/session.rs`\""
                        }
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "empty_turn_recover_initial", "outcome": perm_outcome})
            # End turn 1 with empty output right after denial so tau triggers 1 silent recovery turn
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        elif "[System recovery:" in prompt_text and "inside double quotes" in prompt_text:
            # Recovery turn retries cleanly using POSIX single quotes with literal metacharacters!
            send({
                "jsonrpc": "2.0",
                "id": "perm-recovered-single-quote",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-recovered-sq",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "tau delegate single-quoted",
                        "rawInput": {
                            "BypassSandbox": True,
                            "CommandLine": "tau delegate --profile orch --prompt 'check `src/session.rs` | grep <ok>; $(literal)'"
                        }
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "recovered_single_quote", "outcome": perm_outcome})
            reply = f"RECOVERED_CLEANLY perm={perm_outcome}"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": reply}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        elif "[System recovery:" in prompt_text and "non-allowlisted command 'ls'" in prompt_text:
            # Simulate a model that STILL ends empty even on the 1 automatic recovery turn
            record({"event": "recovery_still_empty"})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        elif "TRIGGER_QUOTA_BANNER" in prompt_text and os.environ.get("MOCK_ACP_EMIT_QUOTA_BANNER") == "1":
            banner = "5-hour third-party usage limit reached. Resets in 3m. Switch to Gemini models or wait for your limit to reset."
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": banner}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        elif "TRIGGER_PERM_EMPTY_TURN" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-empty",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-empty",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "ls /tmp",
                        "rawInput": {"CommandLine": "ls /tmp"}
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "case": "empty_turn", "outcome": perm_outcome})
            # Simulate agy acp v1.6.0 ending the turn immediately with zero text after reject_once
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        elif "TRIGGER_PERM" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "id": "perm-1",
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-1",
                        "name": "run_command",
                        "kind": "execute",
                        "title": "cargo test --locked",
                        "rawInput": {"CommandLine": "cargo test --locked"}
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "always", "name": "Always Allow", "kind": "allow_always"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"}
                    ]
                }
            })
            # Read permission response synchronously
            resp_line = sys.stdin.readline()
            resp = json.loads(resp_line)
            perm_outcome = resp.get("result", {}).get("outcome")
            record({"event": "perm_response", "outcome": perm_outcome})
        reply = f"OK argv={sys.argv[1:]} perm={perm_outcome}"
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": reply}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
    elif method == "session/close":
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
"#;
    std::fs::write(&script_path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    script_path
}

#[test]
fn check_config_cli_accepts_orchestrator_and_reports_worker_plan() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.toml");
    let state_db = tmp.path().join("state/tau.sqlite");
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    let cfg_toml = format!(
        r#"
[hub]
name = "cli-orch-check"
state_db = {:?}
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy.permissions]
mode = "managed"
allowed_commands = ["cargo test*"]

[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
"#,
        state_db.display().to_string(),
        ws.display().to_string(),
    );
    std::fs::write(&cfg_path, cfg_toml).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("check-config")
        .output()
        .expect("failed to execute tau check-config");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "check-config failed: stdout={stdout} stderr={stderr}"
    );
    assert!(
        stdout.contains("main/agy:Orchestrator(tau-main-orchestrator)"),
        "expected orchestrator summary in check-config output; got: {stdout}"
    );
    assert!(
        stdout.contains("main/agy[worker]:Trusted(tau-main-worker)"),
        "expected worker summary in check-config output; got: {stdout}"
    );
}

#[tokio::test]
async fn interactive_session_uses_orchestrator_while_delegated_job_uses_worker_profile() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("workspace");
    let extra_code_dir = tmp.path().join("code-repo");
    let gemini_dir = tmp.path().join(".gemini");
    let state_db = tmp.path().join("state/tau.sqlite");
    let log_path = tmp.path().join("mock_acp_events.jsonl");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&extra_code_dir).unwrap();
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();

    let script = write_recording_mock_acp(tmp.path());
    let python = which_python3();

    let cfg_toml = format!(
        r#"
[hub]
name = "orch-e2e"
state_db = {:?}
max_warm_processes = 4
max_background_workers = 2

[security]
allowed_telegram_user_ids = [42]

[backends.agy]
kind = "acp"
command = {:?}
args = [{:?}, "acp", "--stdio", "--sandbox"]
acp_mode = "auto"
allowed_origins = ["telegram", "delegate", "trigger"]
[backends.agy.env]
MOCK_ACP_LOG = {:?}
[backends.agy.permissions]
mode = "managed"
extra_dirs = [{:?}]
allowed_commands = ["cargo test*"]

[profiles.orch]
enabled = true
workspace = {:?}
primary_backend = "agy"
approval_policy = "telegram_interactive"
approval_allow_always = "show"
job_completion = "direct"

[profiles.orch.permissions]
mode = "orchestrator"
worker_mode = "trusted"

[profiles.orch.telegram]
token_env = "DUMMY_TOKEN"
stream_edits = false
default_chat_id = 42
ack_reaction = "none"
"#,
        state_db.display().to_string(),
        python,
        script.display().to_string(),
        log_path.display().to_string(),
        extra_code_dir.display().to_string(),
        ws.display().to_string(),
    );

    let raw: TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());

    // Sync settings.json into isolated tmp .gemini dir and verify both files exist
    let synced = sync_all_managed_permissions(&resolved, Some(&gemini_dir)).unwrap();
    assert_eq!(synced.len(), 2);
    assert!(gemini_dir
        .join("antigravity-cli/tau-orch-orchestrator/settings.json")
        .exists());
    assert!(gemini_dir
        .join("antigravity-cli/tau-orch-worker/settings.json")
        .exists());

    let db = Db::open(&resolved.state_db_path).unwrap();
    let job_mgr = Arc::new(JobManager::new(db.clone(), 2));
    let tg = MockTelegramHarness::start("orch").await;

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    let acp_backend = Arc::new(AcpBackend::new(
        "agy".to_string(),
        resolved.raw.backends["agy"].clone(),
        4,
    ));
    backends.insert("agy".to_string(), acp_backend);

    let runner = ProfileRunner::new_with_jobs(
        "orch".to_string(),
        resolved.raw.profiles["orch"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&job_mgr),
    );

    // 1. Send an interactive Telegram message that triggers an inbound `session/request_permission`.
    let msg1 = TgMessage {
        message_id: 1,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 42,
            username: Some("owner".to_string()),
        }),
        chat: TgChat {
            id: 42,
            chat_type: "private".to_string(),
        },
        text: Some("Please run TRIGGER_PERM inline".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };
    runner.handle_telegram_message(msg1).await;
    let reply1 = tg.wait_for_sent("OK argv=", Duration::from_secs(10)).await;
    assert!(
        reply1.contains("tau-orch-orchestrator"),
        "interactive turn must use orchestrator cli_dir_name; got: {reply1}"
    );
    assert!(
        !reply1.contains("--sandbox"),
        "default interactive orchestrator turn omits --sandbox for single-hop tau CLI; got: {reply1}"
    );
    assert!(
        !reply1.contains("--dangerously-skip-permissions"),
        "interactive orchestrator turn must NEVER pass --dangerously-skip-permissions; got: {reply1}"
    );
    assert!(
        reply1.contains("'optionId': 'deny'"),
        "interactive orchestrator must select reject_once ('deny') so model can recover instead of cancelled; got: {reply1}"
    );

    // Ensure no Telegram permission prompt was posted
    {
        let sent_msgs = tg.sent.lock().unwrap();
        assert!(
            !sent_msgs.iter().any(|m| m.contains("Permission requested")),
            "orchestrator must auto-deny without posting Telegram approval buttons; sent={sent_msgs:?}"
        );
    }

    // Verify permission audit recorded `policy_orchestrator_deny`
    let audit_decision: String = {
        let conn = rusqlite::Connection::open(&resolved.state_db_path).unwrap();
        conn.query_row(
            "SELECT decision FROM permission_audit WHERE profile_name = 'orch' ORDER BY id DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap()
    };
    assert_eq!(audit_decision, "policy_orchestrator_deny");

    // 2. Send a second interactive message on the warm session — fresh-session note should NOT repeat.
    let msg2 = TgMessage {
        message_id: 2,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 42,
            username: Some("owner".to_string()),
        }),
        chat: TgChat {
            id: 42,
            chat_type: "private".to_string(),
        },
        text: Some("Second turn plain".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };
    runner.handle_telegram_message(msg2).await;
    // Wait until two prompt events are recorded for the interactive process
    let wait_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let content = std::fs::read_to_string(&log_path).unwrap_or_default();
        if content.contains("Second turn plain") {
            break;
        }
        assert!(
            Instant::now() < wait_deadline,
            "timed out waiting for second interactive turn"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 3. Submit a delegated background job via JobManager — must launch with Trusted worker profile!
    let accepted = job_mgr
        .submit(DelegateRequest {
            profile_name: "orch".to_string(),
            prompt: "Run heavy cargo build in worker".to_string(),
            attachments: Vec::new(),
            chat_id: 42,
            thread_id: None,
            workspace: None,
            backend_override: None,
            notify: true,
            origin: "delegate".to_string(),
            verify_cmd: None,
            done_when: None,
            max_nudges: None,
            retry_of: None,
            ..Default::default()
        })
        .await
        .unwrap();

    let job_done_deadline = Instant::now() + Duration::from_secs(10);
    let final_row = loop {
        let row = db
            .get_background_job(accepted.job_id.clone())
            .await
            .unwrap()
            .unwrap();
        if row.status == "completed" || row.status == "failed" {
            break row;
        }
        assert!(
            Instant::now() < job_done_deadline,
            "timed out waiting for background worker job"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(final_row.status, "completed");

    // Inspect recorded mock ACP events to assert exact process flags, config options, and prompts!
    let raw_events = std::fs::read_to_string(&log_path).unwrap();
    let events: Vec<Value> = raw_events
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let spawns: Vec<Vec<String>> = events
        .iter()
        .filter(|e| e["event"] == "spawn")
        .map(|e| {
            e["argv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        })
        .collect();
    assert_eq!(spawns.len(), 2, "expected 2 distinct ACP spawns (interactive + worker): {spawns:?}");

    let orch_spawn = spawns
        .iter()
        .find(|a| a.iter().any(|x| x == "tau-orch-orchestrator"))
        .expect("missing orchestrator ACP spawn");
    assert!(!orch_spawn.contains(&"--sandbox".to_string()));
    assert!(!orch_spawn.contains(&"--dangerously-skip-permissions".to_string()));
    assert!(!orch_spawn.contains(&extra_code_dir.display().to_string()));

    let worker_spawn = spawns
        .iter()
        .find(|a| a.iter().any(|x| x == "tau-orch-worker"))
        .expect("missing worker ACP spawn");
    assert!(worker_spawn.contains(&"--dangerously-skip-permissions".to_string()));
    assert!(!worker_spawn.contains(&"--sandbox".to_string()));
    assert!(worker_spawn.contains(&extra_code_dir.display().to_string()));

    // Verify `session/set_config_option` forced `mode = "default"` on orchestrator and kept `mode = "auto"` on worker
    let mode_opts: BTreeMap<String, String> = events
        .iter()
        .filter(|e| e["event"] == "set_config_option" && e["configId"] == "mode")
        .map(|e| {
            let argv = e["argv"].as_array().unwrap();
            let role = if argv.iter().any(|v| v == "tau-orch-worker") {
                "worker"
            } else {
                "orchestrator"
            };
            (role.to_string(), e["value"].as_str().unwrap().to_string())
        })
        .collect();
    assert_eq!(mode_opts.get("orchestrator").map(String::as_str), Some("default"));
    assert_eq!(mode_opts.get("worker").map(String::as_str), Some("auto"));

    // Verify fresh-session note appeared ONLY on first interactive prompt, NOT on second interactive prompt or worker
    let prompts: Vec<(String, String)> = events
        .iter()
        .filter(|e| e["event"] == "prompt")
        .map(|e| {
            let argv = e["argv"].as_array().unwrap();
            let role = if argv.iter().any(|v| v == "tau-orch-worker") {
                "worker"
            } else {
                "orchestrator"
            };
            (role.to_string(), e["text"].as_str().unwrap().to_string())
        })
        .collect();
    assert_eq!(prompts.len(), 3, "expected 3 prompts total: {prompts:?}");
    assert_eq!(prompts[0].0, "orchestrator");
    assert!(
        prompts[0].1.contains("[Runtime permissions: orchestrator mode"),
        "first interactive prompt must include orchestrator runtime note; got: {}",
        prompts[0].1
    );
    assert_eq!(prompts[1].0, "orchestrator");
    assert!(
        !prompts[1].1.contains("[Runtime permissions: orchestrator mode"),
        "subsequent turn on warm session must not repeat runtime note; got: {}",
        prompts[1].1
    );
    assert_eq!(prompts[2].0, "worker");
    assert!(
        !prompts[2].1.contains("[Runtime permissions: orchestrator mode"),
        "worker prompt must not include orchestrator restriction note; got: {}",
        prompts[2].1
    );
}

#[tokio::test]
async fn orchestrator_auto_approves_allowlisted_tau_blocks_injection_and_prevents_no_text_drop() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("workspace");
    let gemini_dir = tmp.path().join(".gemini");
    let state_db = tmp.path().join("state/tau.sqlite");
    let log_path = tmp.path().join("mock_acp_perm_cases.jsonl");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();

    let script = write_recording_mock_acp(tmp.path());
    let python = which_python3();

    let cfg_toml = format!(
        r#"
[hub]
name = "orch-perm-cases"
state_db = {:?}
max_warm_processes = 4

[security]
allowed_telegram_user_ids = [42]

[backends.agy]
kind = "acp"
command = {:?}
args = [{:?}, "acp", "--stdio", "--sandbox"]
allowed_origins = ["telegram", "delegate"]
[backends.agy.env]
MOCK_ACP_LOG = {:?}

[profiles.orch]
enabled = true
workspace = {:?}
primary_backend = "agy"
approval_policy = "telegram_interactive"
[profiles.orch.permissions]
mode = "orchestrator"
sandbox = true
[profiles.orch.telegram]
token_env = "DUMMY_TOKEN"
stream_edits = false
default_chat_id = 42
ack_reaction = "none"
"#,
        state_db.display().to_string(),
        python,
        script.display().to_string(),
        log_path.display().to_string(),
        ws.display().to_string(),
    );

    let raw: TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    sync_all_managed_permissions(&resolved, Some(&gemini_dir)).unwrap();

    // Verify optional `sandbox = true` writes enableTerminalSandbox = true while seeding unsandboxed rules
    let settings_text = std::fs::read_to_string(
        gemini_dir.join("antigravity-cli/tau-orch-orchestrator/settings.json"),
    )
    .unwrap();
    let settings_json: Value = serde_json::from_str(&settings_text).unwrap();
    assert_eq!(settings_json["enableTerminalSandbox"], true);

    let db = Db::open(&resolved.state_db_path).unwrap();
    let job_mgr = Arc::new(JobManager::new(db.clone(), 2));
    let tg = MockTelegramHarness::start("orch").await;

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    let acp_backend = Arc::new(AcpBackend::new(
        "agy".to_string(),
        resolved.raw.backends["agy"].clone(),
        4,
    ));
    backends.insert("agy".to_string(), acp_backend);

    let runner = ProfileRunner::new_with_jobs(
        "orch".to_string(),
        resolved.raw.profiles["orch"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&job_mgr),
    );

    let make_msg = |id: i64, text: &str| TgMessage {
        message_id: id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 42,
            username: Some("owner".to_string()),
        }),
        chat: TgChat {
            id: 42,
            chat_type: "private".to_string(),
        },
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };

    // 1. Multiline `tau delegate` with BypassSandbox=true -> auto-approved with `allow_once`
    runner
        .handle_telegram_message(make_msg(10, "TRIGGER_PERM_TAU_MULTILINE"))
        .await;
    let reply_multi = tg
        .wait_for_sent("'optionId': 'allow'", Duration::from_secs(10))
        .await;
    assert!(
        reply_multi.contains("--sandbox"),
        "explicit sandbox=true opt-in must pass --sandbox; got: {reply_multi}"
    );

    // 2. Unsandboxed `tau board list` -> auto-approved with `allow_once`
    runner
        .handle_telegram_message(make_msg(11, "TRIGGER_PERM_TAU_BOARD_UNSANDBOXED"))
        .await;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let log_txt = std::fs::read_to_string(&log_path).unwrap_or_default();
        if log_txt.contains("\"case\": \"tau_board\"") {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for tau_board");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 3. Shell injection `tau delegate --prompt hi; rm -rf /` -> auto-denied with `reject_once` ('deny')
    runner
        .handle_telegram_message(make_msg(12, "TRIGGER_PERM_INJECTION"))
        .await;
    let reply_inj = tg
        .wait_for_sent("'optionId': 'deny'", Duration::from_secs(10))
        .await;
    assert!(
        reply_inj.contains("'outcome': 'selected'") && reply_inj.contains("'optionId': 'deny'"),
        "injection must be rejected via reject_once ('deny'), not cancelled; got: {reply_inj}"
    );

    // 4. Empty turn right after orchestrator denial -> actionable notice, NEVER `(no text response)`!
    runner
        .handle_telegram_message(make_msg(13, "TRIGGER_PERM_EMPTY_TURN"))
        .await;
    let reply_empty = tg
        .wait_for_sent("Orchestrator mode auto-denied", Duration::from_secs(10))
        .await;
    assert!(
        reply_empty.contains("<code>run_command</code> (<code>ls /tmp</code>)"),
        "fallback notice must name denied tool; got: {reply_empty}"
    );
    assert!(
        reply_empty.contains("tau delegate --profile orch --prompt"),
        "fallback notice must include actionable delegate guidance; got: {reply_empty}"
    );

    // Confirm zero `(no text response)` and zero Telegram interactive permission prompts across all 4 turns
    {
        let sent = tg.sent.lock().unwrap();
        assert!(
            !sent.iter().any(|m| m.trim() == "(no text response)"),
            "must never drop a bare (no text response) after orchestrator denial; sent={sent:?}"
        );
        assert!(
            !sent.iter().any(|m| m.contains("Permission requested")),
            "orchestrator must never emit Telegram approval buttons; sent={sent:?}"
        );
    }

    // Verify exact recorded ACP outcomes and SQLite permission_audit entries
    let raw_events = std::fs::read_to_string(&log_path).unwrap();
    let perm_events: Vec<Value> = raw_events
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|e| e["event"] == "perm_response")
        .collect();
    assert_eq!(perm_events.len(), 4, "expected 4 perm_response events: {perm_events:?}");
    assert_eq!(perm_events[0]["case"], "tau_multiline");
    assert_eq!(perm_events[0]["outcome"]["outcome"], "selected");
    assert_eq!(perm_events[0]["outcome"]["optionId"], "allow");
    assert_eq!(perm_events[1]["case"], "tau_board");
    assert_eq!(perm_events[1]["outcome"]["outcome"], "selected");
    assert_eq!(perm_events[1]["outcome"]["optionId"], "allow");
    assert_eq!(perm_events[2]["case"], "injection");
    assert_eq!(perm_events[2]["outcome"]["outcome"], "selected");
    assert_eq!(perm_events[2]["outcome"]["optionId"], "deny");
    assert_eq!(perm_events[3]["case"], "empty_turn");
    assert_eq!(perm_events[3]["outcome"]["outcome"], "selected");
    assert_eq!(perm_events[3]["outcome"]["optionId"], "deny");

    let audits: Vec<String> = {
        let conn = rusqlite::Connection::open(&resolved.state_db_path).unwrap();
        let mut stmt = conn
            .prepare("SELECT decision FROM permission_audit WHERE profile_name = 'orch' ORDER BY id ASC")
            .unwrap();
        stmt.query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    assert_eq!(
        audits,
        vec![
            "policy_orchestrator_allow_tau",
            "policy_orchestrator_allow_tau",
            "policy_orchestrator_deny",
            "policy_orchestrator_deny",
        ]
    );
}

#[tokio::test]
async fn orchestrator_silent_recovery_on_empty_turn_after_denial_delivers_clean_reply_without_warning()
{
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("workspace");
    let state_db = tmp.path().join("state/tau.sqlite");
    let log_path = tmp.path().join("mock_acp_recovery.jsonl");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();

    let script = write_recording_mock_acp(tmp.path());
    let python = which_python3();

    let cfg_toml = format!(
        r#"
[hub]
name = "orch-recovery-test"
state_db = {:?}
max_warm_processes = 4

[security]
allowed_telegram_user_ids = [42]

[backends.agy]
kind = "acp"
command = {:?}
args = [{:?}, "acp", "--stdio"]
allowed_origins = ["telegram", "delegate"]
[backends.agy.env]
MOCK_ACP_LOG = {:?}

[profiles.orch]
enabled = true
workspace = {:?}
primary_backend = "agy"
approval_policy = "telegram_interactive"
[profiles.orch.permissions]
mode = "orchestrator"
[profiles.orch.telegram]
token_env = "DUMMY_TOKEN"
stream_edits = false
default_chat_id = 42
ack_reaction = "none"
"#,
        state_db.display().to_string(),
        python,
        script.display().to_string(),
        log_path.display().to_string(),
        ws.display().to_string(),
    );

    let raw: TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();
    let job_mgr = Arc::new(JobManager::new(db.clone(), 2));
    let tg = MockTelegramHarness::start("orch").await;

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    let acp_backend = Arc::new(AcpBackend::new(
        "agy".to_string(),
        resolved.raw.backends["agy"].clone(),
        4,
    ));
    backends.insert("agy".to_string(), acp_backend);

    let runner = ProfileRunner::new_with_jobs(
        "orch".to_string(),
        resolved.raw.profiles["orch"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&job_mgr),
    );

    let msg = TgMessage {
        message_id: 50,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 42,
            username: Some("owner".to_string()),
        }),
        chat: TgChat {
            id: 42,
            chat_type: "private".to_string(),
        },
        text: Some("TRIGGER_PERM_EMPTY_TURN_RECOVER".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };

    runner.handle_telegram_message(msg).await;
    let reply = tg
        .wait_for_sent("RECOVERED_CLEANLY", Duration::from_secs(10))
        .await;
    assert!(
        reply.contains("'optionId': 'allow'"),
        "single-quoted retry on recovery turn must be auto-approved; got: {reply}"
    );

    // ZERO warning banner or empty-turn notice sent to Telegram!
    {
        let sent = tg.sent.lock().unwrap();
        assert_eq!(sent.len(), 1, "expected only the recovered reply; sent={sent:?}");
        assert!(
            !sent.iter().any(|m| m.contains("Orchestrator mode auto-denied")),
            "must NOT send warning banner when silent recovery succeeds; sent={sent:?}"
        );
    }

    // Verify exactly 2 prompts ran on the same warm ACP spawn (initial + 1 recovery)
    let raw_events = std::fs::read_to_string(&log_path).unwrap();
    let events: Vec<Value> = raw_events
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let spawns = events.iter().filter(|e| e["event"] == "spawn").count();
    assert_eq!(spawns, 1, "recovery must reuse the same warm ACP session");
    let prompts: Vec<&str> = events
        .iter()
        .filter(|e| e["event"] == "prompt")
        .filter_map(|e| e["text"].as_str())
        .collect();
    assert_eq!(prompts.len(), 2, "expected initial prompt + 1 recovery prompt: {prompts:?}");
    assert!(prompts[1].contains("[System recovery:"));
    assert!(prompts[1].contains("inside double quotes"));
    assert!(prompts[1].contains("tau delegate --profile orch --prompt '...'"));
}

#[tokio::test]
async fn plain_text_agy_third_party_quota_banner_triggers_cooldown_and_automatic_failover() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("workspace");
    let state_db = tmp.path().join("state/tau.sqlite");
    let log_primary = tmp.path().join("primary_quota.jsonl");
    let log_fallback = tmp.path().join("fallback_ok.jsonl");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();

    let script = write_recording_mock_acp(tmp.path());
    let python = which_python3();

    let cfg_toml = format!(
        r#"
[hub]
name = "quota-failover-test"
state_db = {:?}
max_warm_processes = 4

[security]
allowed_telegram_user_ids = [42]

[backends.agy_claude]
kind = "acp"
command = {:?}
args = [{:?}, "acp", "--stdio"]
cooldown_secs_on_rate_limit = 600
allowed_origins = ["telegram"]
[backends.agy_claude.env]
MOCK_ACP_LOG = {:?}
MOCK_ACP_EMIT_QUOTA_BANNER = "1"

[backends.agy_gemini]
kind = "acp"
command = {:?}
args = [{:?}, "acp", "--stdio"]
cooldown_secs_on_rate_limit = 600
allowed_origins = ["telegram"]
[backends.agy_gemini.env]
MOCK_ACP_LOG = {:?}

[profiles.dev]
enabled = true
workspace = {:?}
primary_backend = "agy_claude"
fallback_backends = ["agy_gemini"]
[profiles.dev.telegram]
token_env = "DUMMY_TOKEN"
stream_edits = false
default_chat_id = 42
ack_reaction = "none"
"#,
        state_db.display().to_string(),
        python,
        script.display().to_string(),
        log_primary.display().to_string(),
        python,
        script.display().to_string(),
        log_fallback.display().to_string(),
        ws.display().to_string(),
    );

    let raw: TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();
    let job_mgr = Arc::new(JobManager::new(db.clone(), 2));
    let tg = MockTelegramHarness::start("dev").await;

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    for bid in ["agy_claude", "agy_gemini"] {
        backends.insert(
            bid.to_string(),
            Arc::new(AcpBackend::new(
                bid.to_string(),
                resolved.raw.backends[bid].clone(),
                4,
            )),
        );
    }

    let runner = ProfileRunner::new_with_jobs(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg.client)),
        Arc::clone(&job_mgr),
    );

    let msg = TgMessage {
        message_id: 77,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: 42,
            username: Some("owner".to_string()),
        }),
        chat: TgChat {
            id: 42,
            chat_type: "private".to_string(),
        },
        text: Some("TRIGGER_QUOTA_BANNER hello".to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    };

    runner.handle_telegram_message(msg).await;
    let reply = tg.wait_for_sent("OK argv=", Duration::from_secs(10)).await;
    assert!(
        reply.contains("OK argv="),
        "fallback backend must deliver clean reply; got: {reply}"
    );

    // Must NOT deliver the raw third-party quota banner to Telegram
    {
        let sent = tg.sent.lock().unwrap();
        assert!(
            !sent
                .iter()
                .any(|m| m.contains("5-hour third-party usage limit reached")),
            "raw quota banner must not be delivered to user; sent={sent:?}"
        );
        assert!(
            sent.iter()
                .any(|m| m.contains("failing over to") && m.contains("agy_gemini")),
            "expected failover notice to agy_gemini; sent={sent:?}"
        );
    }

    // Primary backend must be placed into cooldown with the parsed ~180s reset duration (3m)
    let until_ts = db
        .is_backend_in_cooldown("agy_claude".to_string())
        .await
        .unwrap()
        .expect("agy_claude must be in cooldown after plain-text quota banner");
    let now = tau::db::unix_now();
    let remaining = until_ts - now;
    assert!(
        (120..=200).contains(&remaining),
        "expected ~180s cooldown parsed from 'Resets in 3m', got {remaining}s"
    );
}
