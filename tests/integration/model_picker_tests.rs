//! Interactive Telegram `/model` inline-button picker menu unit & integration tests.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Mutex;

use tau::backend::acp::{parse_acp_config_catalog, AcpBackend};
use tau::backend::{
    AgentBackend, BackendConfigCatalog, ConfigOptionChoice, ControlEvent, PermissionDecision,
    PromptInput, RequestId, SessionHandle, SessionOverrides, StopReason, TurnSink,
};
use tau::config::ResolvedConfig;
use tau::db::Db;
use tau::session::{
    decode_model_callback_data, default_acp_thought_levels, encode_model_acp_cb,
    encode_model_backend_cb, encode_model_close_cb, encode_model_effort_cb, encode_model_reset_cb,
    render_model_menu_telegram, ModelCallbackAction, ModelMenuChoice, ModelMenuData, ProfileRunner,
};
use tau::telegram::{
    TelegramClient, TgCallbackQuery, TgChat, TgMessage, TgUser, TELEGRAM_MAX_CALLBACK_DATA_BYTES,
};

#[derive(Clone, Default)]
struct MockTgCapture {
    sent: Arc<Mutex<Vec<Value>>>,
    edited: Arc<Mutex<Vec<Value>>>,
    callbacks: Arc<Mutex<Vec<Value>>>,
    commands: Arc<Mutex<Vec<Value>>>,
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

async fn mock_set_commands(
    State(state): State<MockTgCapture>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.commands.lock().await.push(body);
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
            next_msg_id: Arc::new(Mutex::new(100)),
            ..Default::default()
        };
        let app = Router::new()
            .route("/botTESTTOKEN/sendMessage", post(mock_send_message))
            .route("/botTESTTOKEN/editMessageText", post(mock_edit_message))
            .route("/botTESTTOKEN/answerCallbackQuery", post(mock_answer_callback))
            .route("/botTESTTOKEN/setMyCommands", post(mock_set_commands))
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
                "default".to_string(),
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

    async fn wait_sent_text_contains(&self, needle: &str, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let guard = self.capture.sent.lock().await;
                if let Some(found) = guard.iter().find(|v| {
                    v.get("text")
                        .and_then(|t| t.as_str())
                        .map(|t| t.contains(needle))
                        .unwrap_or(false)
                }) {
                    return found.clone();
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for sent message containing {needle:?}; saw: {:?}",
                self.capture.sent.lock().await
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

fn make_tg_msg(user_id: i64, msg_id: i64, text: &str) -> TgMessage {
    TgMessage {
        message_id: msg_id,
        message_thread_id: None,
        media_group_id: None,
        from: Some(TgUser {
            id: user_id,
            username: Some("operator".to_string()),
        }),
        chat: TgChat {
            id: user_id,
            chat_type: "private".to_string(),
        },
        text: Some(text.to_string()),
        caption: None,
        photo: None,
        document: None,
        voice: None,
    }
}

fn make_cb(user_id: i64, msg_id: i64, cb_id: &str, data: &str) -> TgCallbackQuery {
    TgCallbackQuery {
        id: cb_id.to_string(),
        from: TgUser {
            id: user_id,
            username: Some("operator".to_string()),
        },
        message: Some(make_tg_msg(user_id, msg_id, "menu")),
        data: Some(data.to_string()),
    }
}

fn extract_keyboard_buttons(payload: &Value) -> Vec<Vec<(String, String)>> {
    payload
        .get("reply_markup")
        .and_then(|rm| rm.get("inline_keyboard"))
        .and_then(|kb| kb.as_array())
        .map(|rows| {
            rows.iter()
                .map(|row| {
                    row.as_array()
                        .map(|btns| {
                            btns.iter()
                                .map(|b| {
                                    (
                                        b.get("text")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string(),
                                        b.get("callback_data")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string(),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

struct RecordingMockBackend {
    id: String,
    catalog: BackendConfigCatalog,
    recorded_options: Arc<Mutex<Vec<(String, String)>>>,
}

impl RecordingMockBackend {
    fn new(id: &str, catalog: BackendConfigCatalog) -> Self {
        Self {
            id: id.to_string(),
            catalog,
            recorded_options: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl AgentBackend for RecordingMockBackend {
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
            profile_name: profile_name.to_string(),
            process_key: format!("{profile_name}::{}", self.id),
            backend_id: self.id.clone(),
            process_epoch: 1,
            vendor_session_id: resume_id
                .map(str::to_string)
                .unwrap_or_else(|| format!("sess-{}", self.id)),
            workspace: workspace.to_path_buf(),
            resumed: resume_id.is_some(),
        })
    }

    async fn prompt(
        &self,
        _session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: format!("OK:{}:{}", self.id, input.text),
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

    async fn cancel(&self, _session: &SessionHandle) -> Result<bool> {
        Ok(true)
    }

    async fn set_config_option(
        &self,
        _session: &SessionHandle,
        config_id: &str,
        value: &str,
    ) -> Result<()> {
        self.recorded_options
            .lock()
            .await
            .push((config_id.to_string(), value.to_string()));
        Ok(())
    }

    async fn cached_config_catalog(&self, _profile_name: &str) -> BackendConfigCatalog {
        self.catalog.clone()
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn shutdown(&self) {}
}

#[test]
fn render_model_menu_displays_active_checkmarks_effort_row_and_footer() {
    let data = ModelMenuData {
        chat_id: 123456789,
        active_backend_id: "agy_primary".to_string(),
        active_provider_label: Some("agy".to_string()),
        active_backend_is_acp: true,
        active_model: Some("gemini-4-neon".to_string()),
        active_effort: Some("high".to_string()),
        backends: vec![
            ModelMenuChoice {
                value: "agy_primary".to_string(),
                label: "agy".to_string(),
            },
            ModelMenuChoice {
                value: "claude_cli".to_string(),
                label: "claude_cli".to_string(),
            },
        ],
        acp_models: vec![
            ModelMenuChoice {
                value: "gemini-4-neon".to_string(),
                label: "Gemini 4 Neon".to_string(),
            },
            ModelMenuChoice {
                value: "claude-sonnet-5-5".to_string(),
                label: "Claude Sonnet 5.5".to_string(),
            },
        ],
        thought_levels: default_acp_thought_levels(),
    };

    let (html, rows) = render_model_menu_telegram(&data);
    assert!(html.contains("🤖 <b>Model Picker</b>"));
    assert!(html.contains("Active: <code>agy</code> · <code>gemini-4-neon</code> · <code>High</code>"));
    assert!(!html.contains("agy_primary"));

    // Row 0: Providers (2 per row)
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0][0].text, "✅ agy");
    assert_eq!(rows[0][0].callback_data, "model:123456789:backend:agy_primary");
    assert_eq!(rows[0][1].text, "claude_cli");
    assert_eq!(rows[0][1].callback_data, "model:123456789:backend:claude_cli");

    // Row 1: ACP Models (2 per row)
    assert_eq!(rows[1][0].text, "✅ Gemini 4 Neon");
    assert_eq!(
        rows[1][0].callback_data,
        "model:123456789:acp_model:gemini-4-neon"
    );
    assert_eq!(rows[1][1].text, "Claude Sonnet 5.5");
    assert_eq!(
        rows[1][1].callback_data,
        "model:123456789:acp_model:claude-sonnet-5-5"
    );

    // Row 2: Effort toggle row
    assert_eq!(rows[2].len(), 4);
    assert_eq!(rows[2][0].text, "Low");
    assert_eq!(rows[2][1].text, "Medium");
    assert_eq!(rows[2][2].text, "✅ High");
    assert_eq!(rows[2][3].text, "Max");
    assert_eq!(rows[2][3].callback_data, "model:123456789:effort:xhigh");

    // Row 3: Footer row
    assert_eq!(rows[3][0].text, "🔄 Reset to default");
    assert_eq!(rows[3][0].callback_data, "model:123456789:reset");
    assert_eq!(rows[3][1].text, "✖️ Close");
    assert_eq!(rows[3][1].callback_data, "model:123456789:close");

    for row in &rows {
        for btn in row {
            assert!(
                btn.callback_data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES,
                "callback_data exceeded 64 bytes: {}",
                btn.callback_data
            );
        }
    }

    // Non-ACP backend omits ACP models & effort rows cleanly
    let non_acp = ModelMenuData {
        active_backend_id: "claude_cli".to_string(),
        active_provider_label: Some("claude_cli".to_string()),
        active_backend_is_acp: false,
        active_model: None,
        active_effort: None,
        acp_models: Vec::new(),
        thought_levels: Vec::new(),
        ..data.clone()
    };
    let (html2, rows2) = render_model_menu_telegram(&non_acp);
    assert!(html2.contains("<code>claude_cli</code>"));
    assert_eq!(rows2.len(), 2); // providers + footer only
    assert_eq!(rows2[0][1].text, "✅ claude_cli");

    // Single provider omits the Provider row completely (Model + Effort + Footer only)
    let single_provider = ModelMenuData {
        backends: vec![ModelMenuChoice {
            value: "agy_hydrogen_low".to_string(),
            label: "agy".to_string(),
        }],
        active_backend_id: "agy_hydrogen_low".to_string(),
        active_provider_label: Some("agy".to_string()),
        active_model: Some("gemini-4-hydrogen".to_string()),
        active_effort: Some("low".to_string()),
        ..data
    };
    let (html3, rows3) = render_model_menu_telegram(&single_provider);
    assert!(html3.contains("Active: <code>agy</code> · <code>gemini-4-hydrogen</code> · <code>Low</code>"));
    assert_eq!(rows3.len(), 3); // models + effort + footer (NO provider row!)
    assert_eq!(rows3[0][0].text, "Gemini 4 Neon");
    assert_eq!(rows3[1][0].text, "✅ Low");
    assert_eq!(rows3[2][0].text, "🔄 Reset to default");
}

#[test]
fn callback_data_encoding_respects_64_byte_limit_for_long_ids_and_colons() {
    let supergroup_chat_id = -1001234567890i64;
    let long_backend = "very_long_custom_acp_backend_identifier_that_exceeds_telegram_sixty_four_bytes";
    let long_model = "providers/enterprise/experimental-super-long-model-name-2026-12-17-extended-v9";
    let colon_model = "vendor:custom:model";

    let short_b = encode_model_backend_cb(supergroup_chat_id, "agy_primary", 0);
    assert_eq!(short_b, "model:-1001234567890:backend:agy_primary");
    assert!(short_b.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&short_b),
        Some((
            supergroup_chat_id,
            ModelCallbackAction::Backend("agy_primary".to_string())
        ))
    );

    let compact_b = encode_model_backend_cb(supergroup_chat_id, long_backend, 3);
    assert!(compact_b.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&compact_b),
        Some((supergroup_chat_id, ModelCallbackAction::BackendIndex(3)))
    );

    let compact_m = encode_model_acp_cb(supergroup_chat_id, long_model, 7);
    assert!(compact_m.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&compact_m),
        Some((supergroup_chat_id, ModelCallbackAction::AcpModelIndex(7)))
    );

    let colon_m = encode_model_acp_cb(supergroup_chat_id, colon_model, 2);
    assert!(colon_m.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&colon_m),
        Some((supergroup_chat_id, ModelCallbackAction::AcpModelIndex(2)))
    );

    let effort_cb = encode_model_effort_cb(supergroup_chat_id, "xhigh", 3);
    assert!(effort_cb.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&effort_cb),
        Some((
            supergroup_chat_id,
            ModelCallbackAction::Effort("xhigh".to_string())
        ))
    );

    let reset_cb = encode_model_reset_cb(supergroup_chat_id);
    assert!(reset_cb.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&reset_cb),
        Some((supergroup_chat_id, ModelCallbackAction::Reset))
    );

    let close_cb = encode_model_close_cb(supergroup_chat_id);
    assert!(close_cb.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES);
    assert_eq!(
        decode_model_callback_data(&close_cb),
        Some((supergroup_chat_id, ModelCallbackAction::Close))
    );

    // Invalid payloads rejected cleanly
    assert_eq!(decode_model_callback_data("perm:abc:0"), None);
    assert_eq!(decode_model_callback_data("model:notanint:reset"), None);
    assert_eq!(decode_model_callback_data("model:123:backend:"), None);
    assert_eq!(decode_model_callback_data("model:123:unknown:foo"), None);
}

#[test]
fn parse_acp_config_catalog_handles_flat_grouped_and_available_models_without_duplicates() {
    let payload = json!({
        "sessionId": "sess-1",
        "configOptions": [
            {
                "id": "model",
                "options": [
                    {
                        "group": "Gemini",
                        "options": [
                            { "value": "gemini-4-neon", "name": "Gemini 4 Neon" },
                            { "value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen" }
                        ]
                    },
                    { "value": "claude-sonnet-5-5", "name": "Claude Sonnet 5.5" }
                ]
            },
            {
                "configId": "thought_level",
                "options": [
                    { "value": "low", "name": "Low" },
                    { "value": "medium", "name": "Medium" },
                    { "value": "high", "name": "High" },
                    { "value": "xhigh", "name": "Max" }
                ]
            }
        ],
        "models": {
            "availableModels": [
                { "modelId": "gemini-4-neon", "name": "Duplicate Ignored" },
                { "modelId": "claude-opus-5-5", "name": "Claude Opus 5.5" }
            ]
        }
    });

    let catalog = parse_acp_config_catalog(&payload);
    let model_ids: Vec<&str> = catalog.models.iter().map(|m| m.value.as_str()).collect();
    assert_eq!(
        model_ids,
        vec![
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "claude-sonnet-5-5",
            "claude-opus-5-5"
        ]
    );
    assert_eq!(catalog.models[0].label, "Gemini 4 Neon");
    assert_eq!(catalog.thought_levels.len(), 4);
    assert_eq!(catalog.thought_levels[3].value, "xhigh");
    assert_eq!(catalog.thought_levels[3].label, "Max");
}

#[tokio::test]
async fn interactive_model_picker_callbacks_switch_backend_model_effort_reset_and_close_in_place() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("state.sqlite");

    let cfg_toml = format!(
        r#"
[hub]
name = "lab-hub"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [123456789]

[memory]
enabled = false

[backends.agy_primary]
kind = "acp"
command = "/bin/echo"
acp_model = "gemini-4-neon"
acp_thought_level = "high"
allowed_origins = ["telegram", "trigger"]

[backends.agy_claude]
kind = "acp"
command = "/bin/echo"
acp_model = "claude-sonnet-5-5"
acp_thought_level = "medium"
allowed_origins = ["telegram"]

[backends.claude_cli]
kind = "headless_cli"
command = "/bin/echo"
allowed_origins = ["telegram"]

[backends.cron_only]
kind = "headless_cli"
command = "/bin/echo"
allowed_origins = ["trigger"]

[profiles.dev]
workspace = "{ws}"
primary_backend = "agy_primary"
fallback_backends = ["agy_claude"]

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

    let long_model_id =
        "providers/enterprise/very-long-experimental-model-identifier-beyond-64-bytes";
    let agy_primary = Arc::new(RecordingMockBackend::new(
        "agy_primary",
        BackendConfigCatalog {
            models: vec![
                ConfigOptionChoice {
                    value: "gemini-4-neon".to_string(),
                    label: "Gemini 4 Neon".to_string(),
                },
                ConfigOptionChoice {
                    value: "claude-sonnet-5-5".to_string(),
                    label: "Claude Sonnet 5.5".to_string(),
                },
                ConfigOptionChoice {
                    value: long_model_id.to_string(),
                    label: "Long Model".to_string(),
                },
            ],
            thought_levels: vec![
                ConfigOptionChoice {
                    value: "low".to_string(),
                    label: "Low".to_string(),
                },
                ConfigOptionChoice {
                    value: "medium".to_string(),
                    label: "Medium".to_string(),
                },
                ConfigOptionChoice {
                    value: "high".to_string(),
                    label: "High".to_string(),
                },
                ConfigOptionChoice {
                    value: "xhigh".to_string(),
                    label: "Max".to_string(),
                },
            ],
        },
    ));
    let agy_claude = Arc::new(RecordingMockBackend::new(
        "agy_claude",
        BackendConfigCatalog::default(),
    ));
    let claude_cli = Arc::new(RecordingMockBackend::new(
        "claude_cli",
        BackendConfigCatalog::default(),
    ));
    let cron_only = Arc::new(RecordingMockBackend::new(
        "cron_only",
        BackendConfigCatalog::default(),
    ));

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("agy_primary".to_string(), agy_primary.clone());
    backends.insert("agy_claude".to_string(), agy_claude.clone());
    backends.insert("claude_cli".to_string(), claude_cli.clone());
    backends.insert("cron_only".to_string(), cron_only.clone());

    let tg_srv = MockTgServer::start().await;

    // 1. Verify setMyCommands description for /model
    tg_srv.client.register_commands().await.unwrap();
    let cmds = tg_srv.capture.commands.lock().await;
    let model_cmd = cmds[0]["commands"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["command"] == "model")
        .unwrap();
    assert!(
        model_cmd["description"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("picker")
    );
    drop(cmds);

    let profile_cfg = resolved.raw.profiles["dev"].clone();
    let runner = ProfileRunner::new(
        "dev".to_string(),
        profile_cfg,
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg_srv.client)),
    );

    // 2. Verify /help mentions interactive picker and reset
    runner
        .handle_telegram_message(make_tg_msg(123456789, 1, "/help"))
        .await;
    let help_msg = tg_srv
        .wait_sent_text_contains("/model [name|reset|default]", Duration::from_secs(3))
        .await;
    assert!(help_msg["text"].as_str().unwrap().contains("picker"));

    // 3. Run one interactive prompt so `agy_primary` has a live cached SessionHandle
    runner
        .handle_telegram_message(make_tg_msg(123456789, 2, "hello"))
        .await;
    let _ = tg_srv
        .wait_sent_text_contains("OK:agy_primary:hello", Duration::from_secs(5))
        .await;

    // 4. Open `/model` (no args) and inspect rendered interactive keyboard
    runner
        .handle_telegram_message(make_tg_msg(123456789, 3, "/model"))
        .await;
    let menu_sent = tg_srv
        .wait_sent_text_contains("Model Picker", Duration::from_secs(3))
        .await;
    let menu_msg_id = *tg_srv.capture.next_msg_id.lock().await;
    let rows = extract_keyboard_buttons(&menu_sent);

    let flat_texts: Vec<&str> = rows
        .iter()
        .flat_map(|r| r.iter().map(|(t, _)| t.as_str()))
        .collect();
    // Same-driver ACP presets (`agy_primary` + `agy_claude`) collapse into one `agy` provider button
    assert!(flat_texts.contains(&"✅ agy"));
    assert!(
        !flat_texts.contains(&"agy_claude") && !flat_texts.contains(&"✅ agy_primary"),
        "redundant same-driver ACP preset buttons must be collapsed; got {flat_texts:?}"
    );
    assert!(flat_texts.contains(&"claude_cli"));
    assert!(
        !flat_texts.iter().any(|t| t.contains("cron_only")),
        "trigger-only backend must not appear in Telegram /model menu"
    );
    assert!(flat_texts.contains(&"✅ Gemini 4 Neon"));
    assert!(flat_texts.contains(&"Claude Sonnet 5.5"));
    assert!(flat_texts.contains(&"Long Model"));
    assert!(flat_texts.contains(&"Low"));
    assert!(flat_texts.contains(&"Medium"));
    assert!(flat_texts.contains(&"✅ High"));
    assert!(flat_texts.contains(&"Max"));
    assert!(flat_texts.contains(&"🔄 Reset to default"));
    assert!(flat_texts.contains(&"✖️ Close"));

    // Verify 64-byte callback_data limit across EVERY button
    let mut long_model_cb = String::new();
    for row in &rows {
        for (text, cb_data) in row {
            assert!(
                cb_data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES,
                "button {text:?} callback_data exceeded 64 bytes: {cb_data:?}"
            );
            if text == "Long Model" {
                long_model_cb = cb_data.clone();
            }
        }
    }
    assert!(
        long_model_cb.starts_with("model:123456789:m:"),
        "expected compact index callback_data for long model, got {long_model_cb}"
    );

    // 5. Tap ACP model button (`claude-sonnet-5-5`) -> live set_config_option + toast + in-place edit
    runner
        .handle_callback_query(
            1001,
            make_cb(
                123456789,
                menu_msg_id,
                "cb-1",
                "model:123456789:acp_model:claude-sonnet-5-5",
            ),
        )
        .await;
    {
        let opts = agy_primary.recorded_options.lock().await;
        assert!(opts.contains(&("model".to_string(), "claude-sonnet-5-5".to_string())));
    }
    {
        let cbs = tg_srv.capture.callbacks.lock().await;
        assert_eq!(cbs.last().unwrap()["text"], "Switched to claude-sonnet-5-5");
    }
    {
        let edits = tg_srv.capture.edited.lock().await;
        let last = edits.last().unwrap();
        assert!(last["text"].as_str().unwrap().contains("claude-sonnet-5-5"));
        let edit_texts: Vec<String> = extract_keyboard_buttons(last)
            .into_iter()
            .flatten()
            .map(|(t, _)| t)
            .collect();
        assert!(edit_texts.contains(&"✅ Claude Sonnet 5.5".to_string()));
        assert!(edit_texts.contains(&"Gemini 4 Neon".to_string()));
    }

    // 6. Tap compact-indexed long ACP model button -> resolves full ID via snapshot!
    runner
        .handle_callback_query(
            1002,
            make_cb(123456789, menu_msg_id, "cb-2", &long_model_cb),
        )
        .await;
    {
        let opts = agy_primary.recorded_options.lock().await;
        assert!(opts.contains(&("model".to_string(), long_model_id.to_string())));
    }
    {
        let sess = db
            .get_session("dev".to_string(), 123456789)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sess.model_override.as_deref(), Some(long_model_id));
    }

    // 7. Tap effort button (`xhigh` / Max) -> live set_config_option + in-place `✅ Max`
    runner
        .handle_callback_query(
            1003,
            make_cb(123456789, menu_msg_id, "cb-3", "model:123456789:effort:xhigh"),
        )
        .await;
    {
        let opts = agy_primary.recorded_options.lock().await;
        assert!(opts.contains(&("thought_level".to_string(), "xhigh".to_string())));
    }
    {
        let edits = tg_srv.capture.edited.lock().await;
        let last = edits.last().unwrap();
        let edit_texts: Vec<String> = extract_keyboard_buttons(last)
            .into_iter()
            .flatten()
            .map(|(t, _)| t)
            .collect();
        assert!(edit_texts.contains(&"✅ Max".to_string()));
        assert!(edit_texts.contains(&"High".to_string()));
    }

    // 8. Tap non-ACP backend (`claude_cli`) -> switches active backend, clears model_override, hides ACP rows
    runner
        .handle_callback_query(
            1004,
            make_cb(
                123456789,
                menu_msg_id,
                "cb-4",
                "model:123456789:backend:claude_cli",
            ),
        )
        .await;
    {
        let sess = db
            .get_session("dev".to_string(), 123456789)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sess.active_backend_id, "claude_cli");
        assert_eq!(sess.model_override, None);
    }
    {
        let edits = tg_srv.capture.edited.lock().await;
        let last = edits.last().unwrap();
        let edit_texts: Vec<String> = extract_keyboard_buttons(last)
            .into_iter()
            .flatten()
            .map(|(t, _)| t)
            .collect();
        assert!(edit_texts.contains(&"✅ claude_cli".to_string()));
        assert!(!edit_texts.contains(&"Low".to_string()));
        assert!(!edit_texts.contains(&"Gemini 4 Neon".to_string()));
    }

    // 9. Tap Reset -> restores primary backend + clears overrides + reapplies defaults live
    agy_primary.recorded_options.lock().await.clear();
    runner
        .handle_callback_query(
            1005,
            make_cb(123456789, menu_msg_id, "cb-5", "model:123456789:reset"),
        )
        .await;
    {
        let sess = db
            .get_session("dev".to_string(), 123456789)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sess.active_backend_id, "agy_primary");
        assert_eq!(sess.model_override, None);
        assert_eq!(sess.effort_override, None);
    }
    {
        let opts = agy_primary.recorded_options.lock().await;
        assert!(opts.contains(&("model".to_string(), "gemini-4-neon".to_string())));
        assert!(opts.contains(&("thought_level".to_string(), "high".to_string())));
    }
    {
        let edits = tg_srv.capture.edited.lock().await;
        let last = edits.last().unwrap();
        let edit_texts: Vec<String> = extract_keyboard_buttons(last)
            .into_iter()
            .flatten()
            .map(|(t, _)| t)
            .collect();
        assert!(edit_texts.contains(&"✅ agy".to_string()));
        assert!(edit_texts.contains(&"✅ Gemini 4 Neon".to_string()));
        assert!(edit_texts.contains(&"✅ High".to_string()));
    }

    // 10. Tap Close -> clears keyboard and edits to closed summary
    runner
        .handle_callback_query(
            1006,
            make_cb(123456789, menu_msg_id, "cb-6", "model:123456789:close"),
        )
        .await;
    {
        let edits = tg_srv.capture.edited.lock().await;
        let last = edits.last().unwrap();
        assert!(last["text"]
            .as_str()
            .unwrap()
            .contains("Model Picker closed"));
        assert!(extract_keyboard_buttons(last).is_empty());
    }

    // 11. Direct slash shortcuts `/model <name>` and `/model reset` remain intact
    agy_primary.recorded_options.lock().await.clear();
    runner
        .handle_telegram_message(make_tg_msg(123456789, 10, "/model claude-opus-5-5"))
        .await;
    let _ = tg_srv
        .wait_sent_text_contains("claude-opus-5-5", Duration::from_secs(3))
        .await;
    {
        let opts = agy_primary.recorded_options.lock().await;
        assert!(opts.contains(&("model".to_string(), "claude-opus-5-5".to_string())));
    }

    runner
        .handle_telegram_message(make_tg_msg(123456789, 11, "/model reset"))
        .await;
    let _ = tg_srv
        .wait_sent_text_contains("Reset to profile defaults", Duration::from_secs(3))
        .await;
    {
        let sess = db
            .get_session("dev".to_string(), 123456789)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sess.active_backend_id, "agy_primary");
        assert_eq!(sess.model_override, None);
        assert_eq!(sess.effort_override, None);
    }

    tg_srv.handle.abort();
}

#[tokio::test]
async fn real_acp_backend_advertises_dynamic_catalog_and_applies_live_model_picker_switch() {
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("state.sqlite");

    let mock_script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_acp_agent.py");
    let python = if Path::new("/usr/bin/python3").exists() {
        "/usr/bin/python3"
    } else {
        "/opt/homebrew/bin/python3"
    };

    let cfg_toml = format!(
        r#"
[hub]
name = "acp-lab"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [123456789]

[memory]
enabled = false

[backends.mock_acp]
kind = "acp"
command = "{python}"
args = ["{script}"]
acp_model = "gemini-4-neon"
acp_thought_level = "high"
allowed_origins = ["telegram"]

[backends.mock_acp.env]
MOCK_ACP_ADVERTISE_CATALOG = "1"

[profiles.dev]
workspace = "{ws}"
primary_backend = "mock_acp"

[profiles.dev.telegram]
token_env = "TEST_BOT_TOKEN"
ack_reaction = "none"
"#,
        state_db = state_db.display(),
        python = python,
        script = mock_script.display(),
        ws = ws.display()
    );
    let raw: tau::config::TauConfig = toml::from_str(&cfg_toml).unwrap();
    let resolved = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
    let db = Db::open(&resolved.state_db_path).unwrap();

    let acp_backend = Arc::new(AcpBackend::new(
        "mock_acp".to_string(),
        resolved.raw.backends["mock_acp"].clone(),
        2,
    ));
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("mock_acp".to_string(), acp_backend.clone());

    let tg_srv = MockTgServer::start().await;
    let runner = ProfileRunner::new(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg_srv.client)),
    );

    // 1. First prompt opens real ACP session and populates dynamic catalog from `session/new`
    runner
        .handle_telegram_message(make_tg_msg(123456789, 1, "ping-1"))
        .await;
    let first_reply = tg_srv
        .wait_sent_text_contains("ECHO:ping-1|MODEL=gemini-4-neon|EFFORT=high", Duration::from_secs(10))
        .await;
    assert!(first_reply["text"]
        .as_str()
        .unwrap()
        .contains("MODEL=gemini-4-neon|EFFORT=high"));

    // 2. `/model` renders dynamically advertised models from the live ACP session
    runner
        .handle_telegram_message(make_tg_msg(123456789, 2, "/model"))
        .await;
    let menu_sent = tg_srv
        .wait_sent_text_contains("Model Picker", Duration::from_secs(3))
        .await;
    let menu_msg_id = *tg_srv.capture.next_msg_id.lock().await;
    let btn_texts: Vec<String> = extract_keyboard_buttons(&menu_sent)
        .into_iter()
        .flatten()
        .map(|(t, _)| t)
        .collect();
    assert!(btn_texts.contains(&"✅ Gemini 4 Neon".to_string()));
    assert!(btn_texts.contains(&"Gemini 4 Hydrogen".to_string()));
    assert!(btn_texts.contains(&"Claude Sonnet 5.5".to_string()));
    assert!(btn_texts.contains(&"Claude Opus 5.5".to_string()));

    // 3. Tap Claude Sonnet 5.5 and Max effort -> real JSON-RPC `session/set_config_option` calls!
    runner
        .handle_callback_query(
            2001,
            make_cb(
                123456789,
                menu_msg_id,
                "acp-cb-1",
                "model:123456789:acp_model:claude-sonnet-5-5",
            ),
        )
        .await;
    runner
        .handle_callback_query(
            2002,
            make_cb(123456789, menu_msg_id, "acp-cb-2", "model:123456789:effort:xhigh"),
        )
        .await;

    // 4. Subsequent prompt immediately uses the live-switched model & thought level!
    runner
        .handle_telegram_message(make_tg_msg(123456789, 3, "ping-2"))
        .await;
    let second_reply = tg_srv
        .wait_sent_text_contains(
            "ECHO:ping-2|MODEL=claude-sonnet-5-5|EFFORT=xhigh",
            Duration::from_secs(10),
        )
        .await;
    assert!(second_reply["text"]
        .as_str()
        .unwrap()
        .contains("MODEL=claude-sonnet-5-5|EFFORT=xhigh"));

    acp_backend.shutdown().await;
    tg_srv.handle.abort();
}

#[tokio::test]
async fn model_picker_collapses_same_driver_agy_presets_omits_single_provider_row_and_keeps_text_switch()
{
    let tmp = TempDir::new().unwrap();
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let state_db = tmp.path().join("state.sqlite");

    // 1. Multi-provider config: 4 `agy_*` presets sharing `/usr/local/bin/agy acp` + 2 distinct CLIs
    let cfg_toml = format!(
        r#"
[hub]
name = "clean-picker"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [123456789]

[memory]
enabled = false

[backends.agy_hydrogen_low]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "gemini-4-hydrogen"
acp_thought_level = "low"
allowed_origins = ["telegram"]

[backends.agy_neon_low]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "gemini-4-neon"
acp_thought_level = "low"
allowed_origins = ["telegram"]

[backends.agy_neon_high]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "gemini-4-neon"
acp_thought_level = "high"
allowed_origins = ["telegram"]

[backends.agy_claude_sonnet]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "claude-sonnet-5-5"
acp_thought_level = "medium"
allowed_origins = ["telegram"]

[backends.claude_pro]
kind = "headless_cli"
command = "/usr/local/bin/claude"
allowed_origins = ["telegram"]

[backends.codex]
kind = "headless_cli"
command = "/usr/local/bin/codex"
allowed_origins = ["telegram"]

[profiles.dev]
workspace = "{ws}"
primary_backend = "agy_hydrogen_low"
fallback_backends = ["agy_neon_low", "agy_neon_high", "agy_claude_sonnet", "claude_pro", "codex"]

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

    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    for bid in [
        "agy_hydrogen_low",
        "agy_neon_low",
        "agy_neon_high",
        "agy_claude_sonnet",
        "claude_pro",
        "codex",
    ] {
        backends.insert(
            bid.to_string(),
            Arc::new(RecordingMockBackend::new(
                bid,
                BackendConfigCatalog::default(),
            )),
        );
    }

    let tg_srv = MockTgServer::start().await;
    let runner = ProfileRunner::new(
        "dev".to_string(),
        resolved.raw.profiles["dev"].clone(),
        Arc::clone(&resolved),
        db.clone(),
        Arc::new(backends),
        Some(Arc::clone(&tg_srv.client)),
    );

    runner
        .handle_telegram_message(make_tg_msg(123456789, 1, "/model"))
        .await;
    let menu_sent = tg_srv
        .wait_sent_text_contains("Model Picker", Duration::from_secs(3))
        .await;
    let menu_text = menu_sent["text"].as_str().unwrap();
    assert!(
        menu_text.contains(
            "Active: <code>agy</code> · <code>gemini-4-hydrogen</code> · <code>Low</code>"
        ),
        "expected concise Active header without preset repetition; got: {menu_text}"
    );
    let rows = extract_keyboard_buttons(&menu_sent);
    let flat_texts: Vec<&str> = rows
        .iter()
        .flat_map(|r| r.iter().map(|(t, _)| t.as_str()))
        .collect();
    assert!(flat_texts.contains(&"✅ agy"));
    assert!(flat_texts.contains(&"claude_pro"));
    assert!(flat_texts.contains(&"codex"));
    for preset in [
        "agy_hydrogen_low",
        "agy_neon_low",
        "agy_neon_high",
        "agy_claude_sonnet",
    ] {
        assert!(
            !flat_texts.iter().any(|t| t.contains(preset)),
            "preset {preset} must be collapsed into agy provider; got {flat_texts:?}"
        );
    }
    // Models collected across collapsed agy presets without duplicates
    assert!(flat_texts.contains(&"✅ gemini-4-hydrogen"));
    assert!(flat_texts.contains(&"gemini-4-neon"));
    assert!(flat_texts.contains(&"claude-sonnet-5-5"));
    assert!(flat_texts.contains(&"✅ Low"));

    for row in &rows {
        for (text, cb_data) in row {
            assert!(
                cb_data.len() <= TELEGRAM_MAX_CALLBACK_DATA_BYTES,
                "button {text:?} exceeded 64 bytes: {cb_data:?}"
            );
        }
    }

    // Callback chat-mismatch auth still enforced
    let menu_msg_id = *tg_srv.capture.next_msg_id.lock().await;
    runner
        .handle_callback_query(
            3001,
            make_cb(123456789, menu_msg_id, "cb-mismatch", "model:999999:backend:codex"),
        )
        .await;
    {
        let cbs = tg_srv.capture.callbacks.lock().await;
        assert_eq!(cbs.last().unwrap()["text"], "Chat mismatch");
    }

    // Text `/model agy_neon_high` still switches backend directly!
    runner
        .handle_telegram_message(make_tg_msg(123456789, 2, "/model agy_neon_high"))
        .await;
    let _ = tg_srv
        .wait_sent_text_contains("Switched backend to", Duration::from_secs(3))
        .await;
    let sess = db
        .get_session("dev".to_string(), 123456789)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(sess.active_backend_id, "agy_neon_high");

    // Re-collecting menu data after text switch still shows concise Active header (`agy · gemini-4-neon · High`)
    let data_after = runner
        .collect_model_menu_data("dev", 123456789, &sess)
        .await;
    let (html_after, _) = render_model_menu_telegram(&data_after);
    assert!(
        html_after.contains(
            "Active: <code>agy</code> · <code>gemini-4-neon</code> · <code>High</code>"
        ),
        "expected concise Active header after text switch; got: {html_after}"
    );

    tg_srv.handle.abort();

    // 2. Single-provider config (ONLY `agy_*` presets) -> Provider row omitted completely!
    let single_db = tmp.path().join("single.sqlite");
    let single_toml = format!(
        r#"
[hub]
name = "single-provider"
state_db = "{single_db}"

[security]
allowed_telegram_user_ids = [123456789]

[memory]
enabled = false

[backends.agy_hydrogen_low]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "gemini-4-hydrogen"
acp_thought_level = "low"
allowed_origins = ["telegram"]

[backends.agy_neon_high]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
acp_model = "gemini-4-neon"
acp_thought_level = "high"
allowed_origins = ["telegram"]

[profiles.solo]
workspace = "{ws}"
primary_backend = "agy_hydrogen_low"
fallback_backends = ["agy_neon_high"]

[profiles.solo.telegram]
token_env = "TEST_BOT_TOKEN"
ack_reaction = "none"
"#,
        single_db = single_db.display(),
        ws = ws.display()
    );
    let raw_single: tau::config::TauConfig = toml::from_str(&single_toml).unwrap();
    let res_single = Arc::new(ResolvedConfig::from_raw(raw_single).unwrap());
    let db_single = Db::open(&res_single.state_db_path).unwrap();
    let mut single_backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    for bid in ["agy_hydrogen_low", "agy_neon_high"] {
        single_backends.insert(
            bid.to_string(),
            Arc::new(RecordingMockBackend::new(
                bid,
                BackendConfigCatalog::default(),
            )),
        );
    }
    let solo_runner = ProfileRunner::new(
        "solo".to_string(),
        res_single.raw.profiles["solo"].clone(),
        Arc::clone(&res_single),
        db_single.clone(),
        Arc::new(single_backends),
        None,
    );
    let solo_sess = tau::db::SessionRow {
        profile_name: "solo".to_string(),
        chat_id: 123456789,
        active_backend_id: "agy_hydrogen_low".to_string(),
        workspace: None,
        model_override: None,
        effort_override: None,
        approval_policy_override: None,
        turn_count: 0,
        last_activity_at: 0,
    };
    let solo_data = solo_runner
        .collect_model_menu_data("solo", 123456789, &solo_sess)
        .await;
    assert_eq!(solo_data.backends.len(), 1);
    let (solo_html, solo_rows) = render_model_menu_telegram(&solo_data);
    assert!(solo_html.contains(
        "Active: <code>agy</code> · <code>gemini-4-hydrogen</code> · <code>Low</code>"
    ));
    let solo_flat: Vec<&str> = solo_rows
        .iter()
        .flat_map(|r| r.iter().map(|b| b.text.as_str()))
        .collect();
    assert!(
        !solo_flat.iter().any(|t| *t == "✅ agy" || *t == "agy"),
        "single-provider picker must omit the Provider row; got {solo_flat:?}"
    );
    assert!(solo_flat.contains(&"✅ gemini-4-hydrogen"));
    assert!(solo_flat.contains(&"gemini-4-neon"));
    assert!(solo_flat.contains(&"✅ Low"));
}
