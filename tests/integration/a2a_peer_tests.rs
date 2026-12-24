//! End-to-end integration tests for A2A Peer Comms (`tau peer` + scoped peer board HTTP endpoints).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::process::Command;

use tau::agy_perms::collect_managed_plans;
use tau::backend::headless::HeadlessCliBackend;
use tau::backend::AgentBackend;
use tau::board::BoardStore;
use tau::config::{HttpTokenConfig, PeerConfig, ResolvedConfig, TauConfig};
use tau::db::Db;
use tau::doctor::{run_doctor, CheckStatus};
use tau::http::{build_router, HttpState};
use tau::jobs::JobManager;
use tau::peer::{
    format_peer_list, list_peers, PeerCardRequest, PeerClient, PeerDelegateRequest,
};
use tau::session::ProfileRunner;

fn build_peer_hub_config(
    dir: &TempDir,
    board_db_path: &std::path::Path,
    peer_url: Option<&str>,
    secrets_file: Option<&std::path::Path>,
) -> ResolvedConfig {
    let state_db = dir.path().join("tau.sqlite");
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    let secrets_line = secrets_file
        .map(|p| format!("gateway_secrets_file = {:?}\n", p.display().to_string()))
        .unwrap_or_default();

    let peers_block = peer_url
        .map(|url| {
            format!(
                r#"
[peers.peer-alpha]
url = "{url}/"
token_env = "TAU_PEER_ALPHA_TOKEN"
default_profile = "worker"
timeout_secs = 15
"#
            )
        })
        .unwrap_or_default();

    let toml_str = format!(
        r#"
[hub]
name = "hub-alpha"
state_db = "{state_db}"
timezone = "UTC"

[security]
allowed_telegram_user_ids = [123456789]
{secrets_line}
[kanban]
mode = "dry_run"
board_db = "{board_db}"

[backends.echo_cli]
kind = "headless_cli"
protocol = "plain_text"
command = "/bin/echo"
args = ["peer-delegate-ok"]
allowed_origins = ["telegram", "trigger", "delegate", "kanban"]

[profiles.worker]
enabled = true
workspace = "{ws}"
primary_backend = "echo_cli"
approval_policy = "auto_sandbox"
{peers_block}
"#,
        state_db = state_db.display(),
        board_db = board_db_path.display(),
        ws = ws.display(),
    );

    let raw: TauConfig = toml::from_str(&toml_str).expect("valid peer hub config");
    ResolvedConfig::from_raw(raw).expect("resolved peer hub config")
}

async fn start_mock_peer_hub(
    dir: &TempDir,
    board_db_path: &std::path::Path,
) -> (String, tokio::task::JoinHandle<()>, Arc<ResolvedConfig>) {
    let cfg = Arc::new(build_peer_hub_config(dir, board_db_path, None, None));
    let db = Db::open(&cfg.state_db_path).unwrap();

    let echo_cfg = cfg.raw.backends["echo_cli"].clone();
    let echo_backend: Arc<dyn AgentBackend> = Arc::new(HeadlessCliBackend::new(
        "echo_cli".to_string(),
        echo_cfg,
    ));
    let mut backends: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    backends.insert("echo_cli".to_string(), echo_backend);

    let job_manager = Arc::new(JobManager::new(db.clone(), 2));
    let runner = ProfileRunner::new_with_jobs(
        "worker".to_string(),
        cfg.raw.profiles["worker"].clone(),
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(backends),
        None,
        job_manager,
    );
    let mut runners = HashMap::new();
    runners.insert("worker".to_string(), runner);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());

    let peer_alpha_token = HttpTokenConfig {
        name: "peer-alpha".into(),
        token_env: "TAU_PEER_ALPHA_TOKEN".into(),
        profiles: vec!["worker".into()],
        targets: vec!["board".into(), "delegate".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let board_reader_token = HttpTokenConfig {
        name: "peer-reader".into(),
        token_env: "TAU_PEER_READER_TOKEN".into(),
        profiles: vec![],
        targets: vec!["board_read".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };
    let active_only_token = HttpTokenConfig {
        name: "active-only".into(),
        token_env: "TAU_ACTIVE_ONLY_TOKEN".into(),
        profiles: vec!["worker".into()],
        targets: vec!["active_chat".into()],
        allow_quiet_hours_override: false,
        side_effectful: false,
    };

    let state = HttpState {
        config: Arc::clone(&cfg),
        db,
        runners: Arc::new(runners),
        allowed_hosts: vec![host.clone()],
        scoped_tokens: vec![
            (peer_alpha_token, "tok-peer-alpha-secret".into()),
            (board_reader_token, "tok-peer-reader-secret".into()),
            (active_only_token, "tok-active-only-secret".into()),
        ],
    };

    let app = build_router(state, 65_536);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    (format!("http://{host}"), handle, cfg)
}

#[tokio::test]
async fn peer_board_http_scoping_origin_tagging_and_roundtrip() {
    let dir = TempDir::new().unwrap();
    let board_db = dir.path().join("custom-board.sqlite");
    let (base, srv, _cfg) = start_mock_peer_hub(&dir, &board_db).await;

    let http = reqwest::Client::new();

    // 1. Missing Bearer token -> 401
    let r = http
        .post(format!("{base}/board/cards"))
        .json(&json!({ "title": "Unauthorized card" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Bad Host header -> 403
    let r = http
        .post(format!("{base}/board/cards"))
        .header("Host", "evil.example")
        .header("Authorization", "Bearer tok-peer-alpha-secret")
        .json(&json!({ "title": "DNS rebind attempt" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. Token lacking "board" / "board_write" scope -> 403
    let r = http
        .post(format!("{base}/board/cards"))
        .header("Authorization", "Bearer tok-active-only-secret")
        .json(&json!({ "title": "Out-of-scope token" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 4. Read-only board token cannot create cards -> 403
    let r = http
        .post(format!("{base}/board/cards"))
        .header("Authorization", "Bearer tok-peer-reader-secret")
        .json(&json!({ "title": "Read-only cannot write" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 5. Valid "board" token creates card -> 201 Created with non-spoofable origin="peer:peer-alpha"
    let r = http
        .post(format!("{base}/board/cards"))
        .header("Authorization", "Bearer tok-peer-alpha-secret")
        .json(&json!({
            "title": "Sync deployment metrics",
            "body": "Collect weekly metrics from peer hub.",
            "priority": "high",
            "owner": "worker",
            "labels": ["a2a", "metrics"],
            "reply_to_peer": "peer-beta",
            "reply_to_card_id": "card-9999aaaa",
            "origin": "trusted:spoofed"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::CREATED);
    let created: Value = r.json().await.unwrap();
    let card_id = created["card_id"].as_str().unwrap().to_string();
    assert!(card_id.starts_with("card-"));
    assert_eq!(created["status"].as_str(), Some("ready"));
    assert_eq!(created["origin"].as_str(), Some("peer:peer-alpha"));

    // Confirm durable storage in the configured temp board.sqlite
    let store = BoardStore::open(&board_db).unwrap();
    let stored = store.show(&card_id).unwrap();
    assert_eq!(stored.origin.as_deref(), Some("peer:peer-alpha"));
    assert_eq!(stored.assignee, "worker");
    assert_eq!(stored.priority, "high");
    assert!(stored.labels.contains(&"a2a".to_string()));
    assert!(stored.labels.contains(&"reply-to-peer:peer-beta".to_string()));
    assert!(stored.labels.contains(&"reply-to-card:card-9999aaaa".to_string()));

    // 6. Read-only token cannot comment -> 403
    let r = http
        .post(format!("{base}/board/cards/{card_id}/comments"))
        .header("Authorization", "Bearer tok-peer-reader-secret")
        .json(&json!({ "body": "should fail" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 7. Board write token comments -> 200 OK with peer identity tagged
    let r = http
        .post(format!("{base}/board/cards/{card_id}/comments"))
        .header("Authorization", "Bearer tok-peer-alpha-secret")
        .json(&json!({ "body": "Progress checkpoint reached", "author": "runner-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::OK);
    let cbody: Value = r.json().await.unwrap();
    assert_eq!(cbody["ok"].as_bool(), Some(true));
    assert_eq!(cbody["card_id"].as_str(), Some(card_id.as_str()));
    assert_eq!(cbody["author"].as_str(), Some("peer:peer-alpha:runner-1"));

    // 8. Missing card comment / get -> 404
    let r = http
        .get(format!("{base}/board/cards/card-nonexistent"))
        .header("Authorization", "Bearer tok-peer-reader-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::NOT_FOUND);

    // 9. Active-only token cannot GET /board/cards/{id} -> 403
    let r = http
        .get(format!("{base}/board/cards/{card_id}"))
        .header("Authorization", "Bearer tok-active-only-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::FORBIDDEN);

    // 10. Read-only token GET /board/cards/{id} -> 200 OK with full metadata + comments
    let r = http
        .get(format!("{base}/board/cards/{card_id}"))
        .header("Authorization", "Bearer tok-peer-reader-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::OK);
    let fetched: Value = r.json().await.unwrap();
    assert_eq!(fetched["card_id"].as_str(), Some(card_id.as_str()));
    assert_eq!(fetched["title"].as_str(), Some("Sync deployment metrics"));
    assert_eq!(fetched["status"].as_str(), Some("ready"));
    assert_eq!(fetched["owner"].as_str(), Some("worker"));
    assert_eq!(fetched["priority"].as_str(), Some("high"));
    assert_eq!(fetched["origin"].as_str(), Some("peer:peer-alpha"));
    assert_eq!(fetched["reply_to_peer"].as_str(), Some("peer-beta"));
    assert_eq!(fetched["reply_to_card_id"].as_str(), Some("card-9999aaaa"));
    let comments = fetched["comments"].as_array().unwrap();
    assert_eq!(comments.len(), 1);
    assert!(comments[0]
        .as_str()
        .unwrap()
        .contains("peer:peer-alpha:runner-1: Progress checkpoint reached"));

    srv.abort();
}

#[tokio::test]
async fn peer_client_and_cli_end_to_end_card_comment_status_ping_delegate() {
    let server_dir = TempDir::new().unwrap();
    let board_db = server_dir.path().join("board.sqlite");
    let (base, srv, _server_cfg) = start_mock_peer_hub(&server_dir, &board_db).await;

    // Client config with secrets.env holding TAU_PEER_ALPHA_TOKEN
    let client_dir = TempDir::new().unwrap();
    let secrets_path = client_dir.path().join("secrets.env");
    std::fs::write(&secrets_path, "TAU_PEER_ALPHA_TOKEN=tok-peer-alpha-secret\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let client_board_db = client_dir.path().join("client-board.sqlite");
    let client_cfg = build_peer_hub_config(&client_dir, &client_board_db, Some(&base), Some(&secrets_path));

    // Verify URL normalization stripped trailing slash
    assert_eq!(client_cfg.peer("peer-alpha").unwrap().url, base);

    // Verify list_peers never leaks secret value
    let summaries = list_peers(&client_cfg);
    assert_eq!(summaries.len(), 1);
    assert!(summaries[0].token_loaded);
    let rendered_list = format_peer_list(&summaries);
    assert!(rendered_list.contains("peer-alpha"));
    assert!(rendered_list.contains("loaded"));
    assert!(!rendered_list.contains("tok-peer-alpha-secret"));

    // 1. Direct PeerClient round-trip: ping, card, comment, status, delegate --wait
    let pc = PeerClient::from_config(&client_cfg, "peer-alpha").unwrap();

    let ping = pc.ping().await.unwrap();
    assert!(ping.ok);
    assert_eq!(ping.http_status, 200);
    assert!(ping.authenticated);
    assert_eq!(ping.hub.as_deref(), Some("hub-alpha"));

    let created = pc
        .create_card(&PeerCardRequest {
            title: "Run peer diagnostics".into(),
            body: Some("Check disk & queue depth".into()),
            priority: Some("normal".into()),
            owner: Some("worker".into()),
            labels: vec!["peer-test".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(created.status, "ready");
    assert_eq!(created.origin.as_deref(), Some("peer:peer-alpha"));

    let commented = pc
        .comment_card(&created.card_id, "Diagnostics queued", None)
        .await
        .unwrap();
    assert!(commented.ok);
    assert_eq!(commented.card_id, created.card_id);

    let status = pc.get_card_status(&created.card_id).await.unwrap();
    assert_eq!(status.card_id, created.card_id);
    assert_eq!(status.title, "Run peer diagnostics");
    assert_eq!(status.owner, "worker");
    assert_eq!(status.comments.len(), 1);
    assert!(status.comments[0].contains("peer:peer-alpha: Diagnostics queued"));

    let del = pc
        .delegate(&PeerDelegateRequest {
            prompt: "hello from peer".into(),
            profile: None, // uses default_profile = "worker"
            workspace: None,
            backend: None,
            model: None,
            notify: false,
            wait: true,
        })
        .await
        .unwrap();
    assert_eq!(del.profile, "worker");
    assert_eq!(del.status, "completed");
    assert!(del.waited);
    assert!(del.job_id.starts_with("job-"));

    // 2. End-to-end CLI binary verification (`tau peer list|ping|card|comment|status|delegate`)
    let config_file = client_dir.path().join("config.toml");
    let client_ws = client_dir.path().join("ws");
    std::fs::create_dir_all(&client_ws).unwrap();
    std::fs::write(
        &config_file,
        format!(
            r#"
[hub]
name = "hub-beta"
state_db = "{state_db}"
timezone = "UTC"

[security]
allowed_telegram_user_ids = [123456789]
gateway_secrets_file = "{secrets}"

[backends.echo_cli]
kind = "headless_cli"
protocol = "plain_text"
command = "/bin/echo"

[profiles.worker]
enabled = true
workspace = "{ws}"
primary_backend = "echo_cli"

[peers.peer-alpha]
url = "{base}"
token_env = "TAU_PEER_ALPHA_TOKEN"
default_profile = "worker"
timeout_secs = 15
"#,
            state_db = client_dir.path().join("cli-state.sqlite").display(),
            secrets = secrets_path.display(),
            ws = client_ws.display(),
        ),
    )
    .unwrap();

    let tau_bin = env!("CARGO_BIN_EXE_tau");

    // `tau peer list --json`
    let out = Command::new(tau_bin)
        .args(["--config", config_file.to_str().unwrap(), "peer", "list", "--json"])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer list failed: {}", String::from_utf8_lossy(&out.stderr));
    let list_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!list_stdout.contains("tok-peer-alpha-secret"));
    let list_json: Value = serde_json::from_str(&list_stdout).unwrap();
    assert_eq!(list_json[0]["name"], "peer-alpha");
    assert_eq!(list_json[0]["token_loaded"], true);

    // `tau peer ping peer-alpha --json`
    let out = Command::new(tau_bin)
        .args(["--config", config_file.to_str().unwrap(), "peer", "ping", "peer-alpha", "--json"])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer ping failed: {}", String::from_utf8_lossy(&out.stderr));
    let ping_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(ping_json["ok"], true);
    assert_eq!(ping_json["hub"], "hub-alpha");

    // `tau peer card peer-alpha ... --json`
    let out = Command::new(tau_bin)
        .args([
            "--config",
            config_file.to_str().unwrap(),
            "peer",
            "card",
            "peer-alpha",
            "--title",
            "CLI peer card",
            "--body",
            "Filed via CLI",
            "--priority",
            "urgent",
            "--owner",
            "worker",
            "--label",
            "cli-a2a",
            "--json",
        ])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer card failed: {}", String::from_utf8_lossy(&out.stderr));
    let card_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    let cli_card_id = card_json["card_id"].as_str().unwrap().to_string();
    assert_eq!(card_json["origin"], "peer:peer-alpha");

    // `tau peer comment peer-alpha <id> --body ... --json`
    let out = Command::new(tau_bin)
        .args([
            "--config",
            config_file.to_str().unwrap(),
            "peer",
            "comment",
            "peer-alpha",
            &cli_card_id,
            "--body",
            "CLI comment text",
            "--json",
        ])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer comment failed: {}", String::from_utf8_lossy(&out.stderr));
    let comment_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(comment_json["ok"], true);

    // `tau peer status peer-alpha <id> --json`
    let out = Command::new(tau_bin)
        .args([
            "--config",
            config_file.to_str().unwrap(),
            "peer",
            "status",
            "peer-alpha",
            &cli_card_id,
            "--json",
        ])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer status failed: {}", String::from_utf8_lossy(&out.stderr));
    let status_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(status_json["title"], "CLI peer card");
    assert_eq!(status_json["priority"], "urgent");
    assert_eq!(status_json["comments"].as_array().unwrap().len(), 1);

    // `tau peer delegate peer-alpha --prompt ... --notify false --wait --json`
    let out = Command::new(tau_bin)
        .args([
            "--config",
            config_file.to_str().unwrap(),
            "peer",
            "delegate",
            "peer-alpha",
            "--prompt",
            "CLI delegated task",
            "--notify",
            "false",
            "--wait",
            "--json",
        ])
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "peer delegate failed: {}", String::from_utf8_lossy(&out.stderr));
    let del_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(del_json["status"], "completed");
    assert_eq!(del_json["profile"], "worker");

    // 3. `tau doctor` checks peer token presence (PASS when loaded, non-blocking WARN when missing)
    let report_ok = run_doctor(&config_file).await;
    let peer_check = report_ok
        .checks
        .iter()
        .find(|c| c.name == "peers")
        .expect("doctor must report peers check when [peers.*] configured");
    assert_eq!(peer_check.status, CheckStatus::Pass);
    assert!(!peer_check.detail.contains("tok-peer-alpha-secret"));

    // Empty secrets file -> non-blocking WARN (report.ok remains true)
    std::fs::write(&secrets_path, "# empty\n").unwrap();
    let report_warn = run_doctor(&config_file).await;
    assert!(report_warn.ok, "missing peer token must be a non-blocking WARN");
    let peer_warn = report_warn
        .checks
        .iter()
        .find(|c| c.name == "peers")
        .expect("doctor must report peers check");
    assert_eq!(peer_warn.status, CheckStatus::Warn);
    assert!(peer_warn.detail.contains("TAU_PEER_ALPHA_TOKEN"));
    assert!(!peer_warn.detail.contains("tok-peer-alpha-secret"));

    srv.abort();
}

#[test]
fn peer_subcommand_seeded_in_agy_perms_and_example_configs_valid() {
    // 1. Validate both example configs cleanly
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mac_cfg = ResolvedConfig::load(&manifest_dir.join("config.mac.example.toml"))
        .expect("config.mac.example.toml must validate");
    let pi_cfg = ResolvedConfig::load(&manifest_dir.join("config.pi.example.toml"))
        .expect("config.pi.example.toml must validate");

    // 2. Verify `tau peer*` is seeded into managed agy permissions
    let plans = collect_managed_plans(&mac_cfg, None, Some(std::path::Path::new("/usr/local/bin/tau")))
        .expect("collect_managed_plans");
    assert!(!plans.is_empty());
    assert!(
        plans[0].allow_rules.iter().any(|r| r == "command(tau peer*)"),
        "expected command(tau peer*) in seeded agy allow_rules: {:?}",
        plans[0].allow_rules
    );
    assert!(
        plans[0]
            .allow_rules
            .iter()
            .any(|r| r == "command(/usr/local/bin/tau peer*)"),
        "expected absolute-path peer seed rule"
    );
    assert!(!pi_cfg.raw.profiles.is_empty());
}

#[test]
fn peer_config_and_http_token_target_validation() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let base_toml = format!(
        r#"
[hub]
name = "hub-validate"
state_db = "{state_db}"

[security]
allowed_telegram_user_ids = [123456789]

[backends.echo_cli]
kind = "headless_cli"
command = "/bin/echo"

[profiles.worker]
enabled = true
workspace = "{ws}"
primary_backend = "echo_cli"
"#,
        state_db = dir.path().join("tau.sqlite").display(),
        ws = ws.display(),
    );

    // Valid board / board_write / board_read token targets + valid peer config
    let valid_toml = format!(
        r#"{base_toml}
[http]
enabled = true
bind = "127.0.0.1:7780"
allowed_hosts = ["127.0.0.1:7780"]

[[http.tokens]]
name = "peer-alpha"
token_env = "TAU_PEER_ALPHA_TOKEN"
targets = ["board", "board_write", "board_read", "delegate"]
profiles = ["worker"]

[peers.peer-alpha]
url = "http://100.64.0.2:7780/"
token_env = "TAU_PEER_ALPHA_TOKEN"
default_profile = "worker"
"#
    );
    let raw: TauConfig = toml::from_str(&valid_toml).unwrap();
    let resolved = ResolvedConfig::from_raw(raw).expect("valid peer & board scopes");
    assert_eq!(
        resolved.raw.peers["peer-alpha"],
        PeerConfig {
            url: "http://100.64.0.2:7780".to_string(),
            token_env: "TAU_PEER_ALPHA_TOKEN".to_string(),
            default_profile: Some("worker".to_string()),
            timeout_secs: 15,
        }
    );

    // Invalid peer URL scheme -> error
    let bad_url_toml = format!(
        r#"{base_toml}
[peers.peer-alpha]
url = "ftp://100.64.0.2:7780"
token_env = "TAU_PEER_ALPHA_TOKEN"
"#
    );
    let raw: TauConfig = toml::from_str(&bad_url_toml).unwrap();
    assert!(ResolvedConfig::from_raw(raw).is_err());

    // Invalid token_env (looks like inline plaintext secret) -> error
    let bad_env_toml = format!(
        r#"{base_toml}
[peers.peer-alpha]
url = "http://100.64.0.2:7780"
token_env = "not-an-env-var=secret"
"#
    );
    let raw: TauConfig = toml::from_str(&bad_env_toml).unwrap();
    assert!(ResolvedConfig::from_raw(raw).is_err());

    // Invalid http token target -> error
    let bad_target_toml = format!(
        r#"{base_toml}
[http]
enabled = true
bind = "127.0.0.1:7780"

[[http.tokens]]
name = "bad-scope"
token_env = "TAU_BAD_TOKEN"
targets = ["superadmin"]
"#
    );
    let raw: TauConfig = toml::from_str(&bad_target_toml).unwrap();
    assert!(ResolvedConfig::from_raw(raw).is_err());
}
