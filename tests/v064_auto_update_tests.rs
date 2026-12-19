//! Integration tests for built-in daily auto-update (`tau v0.6.4`).
//!
//! Covers:
//! 1. Config parsing & `tau check-config` validation (`auto_update_hour > 23` rejected).
//! 2. Deterministic per-hub stagger offset & `[hub].timezone` window gating.
//! 3. Once-per-day date gating via `hub_kv` (`auto_update:last_checked_date`).
//! 4. `tau pause` skip & empty `update_repo` skip (zero GitHub API calls).
//! 5. No-op silence when already up to date (zero outbox rows).
//! 6. `auto_update:last_failed_tag` anti-loop guard + automatic pickup on newer release tag.
//! 7. Active background job drain timeout skip (binary untouched, zero restarts, zero noise).
//! 8. Verified release install, `.tau.prev` backup, detached rollback plan, immediate rollback
//!    on restart failure, and post-restart boot reconciliation (success vs rollback notices +
//!    quiet-hours deferral via `outbox`).
//! 9. `tau doctor` and `tau status` surfacing of `auto_update` state.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::http::StatusCode;
use axum::{routing::get, Json, Router};
use chrono::{DateTime, Utc};
use serde_json::json;
use tempfile::TempDir;

use tau::chat_update::UpdateLock;
use tau::config::ResolvedConfig;
use tau::db::Db;
use tau::doctor::{run_doctor, CheckStatus};
use tau::jobs::JobManager;
use tau::update::{
    auto_update_target_minute_of_day, auto_update_verdict_path, build_linux_systemd_run_args,
    deterministic_auto_update_jitter_mins, reconcile_pending_auto_update, run_auto_update_loop,
    run_auto_update_tick_with, run_update_with_runtime, sha256_bytes, sha256_file, ActiveJobInfo,
    AutoUpdateReconcileOutcome, AutoUpdateTickOptions, AutoUpdateTickOutcome, DetachedRollbackPlan,
    PendingAutoUpdate, ProcessUpdateLock, ServiceManager, UpdateOptions, UpdateRuntime,
    AUTO_UPDATE_KV_LAST_CHECKED_DATE, AUTO_UPDATE_KV_LAST_FAILED_TAG, AUTO_UPDATE_KV_PENDING,
};

const TEST_TARGET: &str = "aarch64-apple-darwin";

fn write_fake_tau_binary(path: &Path, version: &str, check_config_ok: bool) {
    let cfg_exit = if check_config_ok { 0 } else { 1 };
    let script = format!(
        "#!/bin/sh\n\
         if [ \"$1\" = \"--version\" ]; then\n\
           echo \"tau {version}\"\n\
           exit 0\n\
         fi\n\
         for arg in \"$@\"; do\n\
           if [ \"$arg\" = \"check-config\" ]; then\n\
             exit {cfg_exit}\n\
           fi\n\
         done\n\
         exit 0\n"
    );
    std::fs::write(path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn build_release_tarball(tmp: &Path, tag: &str, version: &str, check_config_ok: bool) -> (String, Vec<u8>, String) {
    let asset_name = format!("tau-{tag}-{TEST_TARGET}.tar.gz");
    let pkg_dir = tmp.join(format!("pkg-{tag}"));
    std::fs::create_dir_all(&pkg_dir).unwrap();
    let bin_path = pkg_dir.join("tau");
    write_fake_tau_binary(&bin_path, version, check_config_ok);
    let bin_sha = sha256_file(&bin_path).unwrap();

    let archive_path = tmp.join(&asset_name);
    let tar_bin = if Path::new("/usr/bin/tar").is_file() {
        "/usr/bin/tar"
    } else {
        "tar"
    };
    let status = std::process::Command::new(tar_bin)
        .args([
            "-czf",
            archive_path.to_str().unwrap(),
            "-C",
            pkg_dir.to_str().unwrap(),
            "tau",
        ])
        .status()
        .unwrap();
    assert!(status.success(), "tar archive creation must succeed");
    let bytes = std::fs::read(&archive_path).unwrap();
    (asset_name, bytes, bin_sha)
}

#[derive(Clone)]
struct MockReleaseState {
    tag: String,
    asset_name: String,
    archive_bytes: Vec<u8>,
    checksum_manifest: String,
}

struct MockGitHubServer {
    base_url: String,
    state: Arc<Mutex<MockReleaseState>>,
    release_hits: Arc<AtomicUsize>,
    download_hits: Arc<AtomicUsize>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockGitHubServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn spawn_mock_github_server(initial: MockReleaseState) -> MockGitHubServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let state = Arc::new(Mutex::new(initial));
    let release_hits = Arc::new(AtomicUsize::new(0));
    let download_hits = Arc::new(AtomicUsize::new(0));

    let base_for_latest = base_url.clone();
    let state_latest = Arc::clone(&state);
    let hits_latest = Arc::clone(&release_hits);

    let state_bin = Arc::clone(&state);
    let hits_bin = Arc::clone(&download_hits);

    let state_sums = Arc::clone(&state);

    let app = Router::new()
        .route(
            "/repos/owner/tau/releases/latest",
            get(move || {
                let base = base_for_latest.clone();
                let st = Arc::clone(&state_latest);
                let hits = Arc::clone(&hits_latest);
                async move {
                    hits.fetch_add(1, AtomicOrdering::SeqCst);
                    let guard = st.lock().unwrap().clone();
                    Json(json!({
                        "tag_name": guard.tag,
                        "assets": [
                            {
                                "name": guard.asset_name,
                                "browser_download_url": format!("{base}/download/archive.tar.gz")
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
            "/download/archive.tar.gz",
            get(move || {
                let st = Arc::clone(&state_bin);
                let hits = Arc::clone(&hits_bin);
                async move {
                    hits.fetch_add(1, AtomicOrdering::SeqCst);
                    let bytes = st.lock().unwrap().archive_bytes.clone();
                    (StatusCode::OK, bytes)
                }
            }),
        )
        .route(
            "/download/SHA256SUMS",
            get(move || {
                let st = Arc::clone(&state_sums);
                async move {
                    let body = st.lock().unwrap().checksum_manifest.clone();
                    (StatusCode::OK, body)
                }
            }),
        );

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    MockGitHubServer {
        base_url,
        state,
        release_hits,
        download_hits,
        handle,
    }
}

struct MockAutoService {
    active: bool,
    fail_is_active: AtomicBool,
    fail_restart: AtomicBool,
    plain_restarts: AtomicUsize,
    rollback_plans: Mutex<Vec<DetachedRollbackPlan>>,
}

impl MockAutoService {
    fn new(active: bool) -> Self {
        Self {
            active,
            fail_is_active: AtomicBool::new(false),
            fail_restart: AtomicBool::new(false),
            plain_restarts: AtomicUsize::new(0),
            rollback_plans: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl ServiceManager for MockAutoService {
    fn describe(&self) -> String {
        "mock:tau.service".to_string()
    }

    async fn is_active(&self) -> anyhow::Result<bool> {
        if self.fail_is_active.load(AtomicOrdering::SeqCst) {
            anyhow::bail!("simulated service status probe error");
        }
        Ok(self.active)
    }

    async fn restart(&self, _detach: bool) -> anyhow::Result<()> {
        self.plain_restarts.fetch_add(1, AtomicOrdering::SeqCst);
        if self.fail_restart.load(AtomicOrdering::SeqCst) {
            anyhow::bail!("simulated detached restart failure");
        }
        Ok(())
    }

    async fn restart_detached_with_rollback(&self, plan: &DetachedRollbackPlan) -> anyhow::Result<()> {
        self.rollback_plans.lock().unwrap().push(plan.clone());
        if self.fail_restart.load(AtomicOrdering::SeqCst) {
            anyhow::bail!("simulated detached rollback restart failure");
        }
        Ok(())
    }
}

fn write_test_hub_config(
    dir: &Path,
    hub_name: &str,
    auto_update: bool,
    auto_update_hour: u8,
    auto_update_jitter_mins: u16,
    update_repo: Option<&str>,
    timezone: &str,
) -> (PathBuf, PathBuf) {
    let ws = dir.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let bin_path = dir.join("fake-backend");
    std::fs::write(&bin_path, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let secrets_path = dir.join("secrets.env");
    std::fs::write(&secrets_path, "TELEGRAM_BOT_TOKEN=test-token\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let state_db = dir.join("tau.sqlite");
    let repo_line = match update_repo {
        Some(r) => format!("update_repo = {r:?}"),
        None => String::new(),
    };

    let cfg_path = dir.join("config.toml");
    let content = format!(
        r#"
[hub]
name = {hub_name:?}
state_db = {state_db:?}
log_level = "info"
timezone = {timezone:?}
quiet_hours_start = "23:00"
quiet_hours_end = "05:00"
auto_update = {auto_update}
auto_update_hour = {auto_update_hour}
auto_update_jitter_mins = {auto_update_jitter_mins}
{repo_line}

[security]
allowed_telegram_user_ids = [10001]
gateway_secrets_file = {secrets_path:?}
forbidden_workspace_prefixes = []

[http]
enabled = true
bind = "127.0.0.1:7780"
allowed_hosts = ["127.0.0.1:7780", "localhost:7780"]

[backends.cli]
kind = "headless_cli"
protocol = "claude_stream_json"
command = {bin_path:?}
args = []
allowed_origins = ["telegram"]

[profiles.default]
enabled = true
workspace = {ws:?}
primary_backend = "cli"

[profiles.default.telegram]
token_env = "TELEGRAM_BOT_TOKEN"
default_chat_id = 10001
"#,
        state_db = state_db.display().to_string(),
        secrets_path = secrets_path.display().to_string(),
        bin_path = bin_path.display().to_string(),
        ws = ws.display().to_string(),
    );
    std::fs::write(&cfg_path, content).unwrap();
    (cfg_path, state_db)
}

fn utc_for_chicago(date: &str, minute_of_day: u32) -> DateTime<Utc> {
    // December dates in America/Chicago are CST (UTC-6).
    let hh = minute_of_day / 60;
    let mm = minute_of_day % 60;
    DateTime::parse_from_rfc3339(&format!("{date}T{hh:02}:{mm:02}:00-06:00"))
        .unwrap()
        .with_timezone(&Utc)
}

#[test]
fn check_config_cli_rejects_invalid_auto_update_hour_and_accepts_valid() {
    let tmp = TempDir::new().unwrap();
    let (bad_cfg, _) = write_test_hub_config(
        tmp.path(),
        "cli-check-hub",
        true,
        24,
        15,
        Some("owner/tau"),
        "UTC",
    );

    let bin = env!("CARGO_BIN_EXE_tau");
    let bad_out = std::process::Command::new(bin)
        .args(["--config", bad_cfg.to_str().unwrap(), "check-config"])
        .output()
        .unwrap();
    assert!(
        !bad_out.status.success(),
        "check-config must reject auto_update_hour=24"
    );
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        stderr.contains("auto_update_hour"),
        "expected auto_update_hour error, got: {stderr}"
    );

    let tmp_ok = TempDir::new().unwrap();
    let (ok_cfg, _) = write_test_hub_config(
        tmp_ok.path(),
        "cli-check-hub",
        true,
        4,
        15,
        Some("owner/tau"),
        "America/Chicago",
    );
    let ok_out = std::process::Command::new(bin)
        .args(["--config", ok_cfg.to_str().unwrap(), "check-config"])
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "check-config must accept valid auto_update config; stderr={}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
}

#[tokio::test]
async fn auto_update_respects_pause_empty_repo_stagger_once_per_day_and_silent_noop() {
    let tmp = TempDir::new().unwrap();
    let hub_name = "stagger-hub-alpha";
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        hub_name,
        true,
        4,
        15,
        Some("owner/tau"),
        "America/Chicago",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    // Release is same version (v0.6.3) -> already up to date
    let (asset_name, archive_bytes, _) = build_release_tarball(tmp.path(), "v0.6.3", "0.6.3", true);
    let manifest = format!("{}  {asset_name}\n", sha256_bytes(&archive_bytes));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.3".to_string(),
        asset_name,
        archive_bytes,
        checksum_manifest: manifest,
    })
    .await;

    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.3".to_string(),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let svc = MockAutoService::new(true);
    let lock = UpdateLock::new();
    let mut tick_opts = AutoUpdateTickOptions::with_config(cfg_path.clone());
    tick_opts.target = Some(TEST_TARGET.to_string());

    let target_min = auto_update_target_minute_of_day(4, hub_name, 15);
    assert_eq!(
        target_min,
        4 * 60 + deterministic_auto_update_jitter_mins(hub_name, 15) as u32
    );

    // 1. Before staggered target minute -> NotDue, zero GitHub calls
    let before_utc = utc_for_chicago("2026-12-18", target_min - 1);
    let out_before = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        before_utc,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(matches!(out_before, AutoUpdateTickOutcome::NotDue { .. }));
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 0);

    // 2. When `tau pause` is active -> SkippedPaused, zero GitHub calls, last_checked_date untouched
    let due_utc = utc_for_chicago("2026-12-18", target_min);
    db.set_paused(true).await.unwrap();
    let out_paused = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        due_utc,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(out_paused, AutoUpdateTickOutcome::SkippedPaused);
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string())
            .await
            .unwrap(),
        None
    );

    // 3. Unpause -> checks GitHub once, finds already up to date, records date, stays 100% silent
    db.set_paused(false).await.unwrap();
    let out_noop = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        due_utc,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        out_noop,
        AutoUpdateTickOutcome::UpToDate {
            current_version: "0.6.3".to_string(),
            latest_tag: "v0.6.3".to_string(),
        }
    );
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(gh.download_hits.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("2026-12-18")
    );
    assert!(
        db.list_outbound_deliveries(None, 10)
            .await
            .unwrap()
            .is_empty(),
        "already-up-to-date check must enqueue ZERO outbox notices"
    );

    // 4. Second tick on the same calendar day -> SkippedAlreadyChecked, zero additional GitHub calls
    let later_same_day = utc_for_chicago("2026-12-18", target_min + 5);
    let out_dup = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        later_same_day,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        out_dup,
        AutoUpdateTickOutcome::SkippedAlreadyChecked {
            local_date: "2026-12-18".to_string(),
        }
    );
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 1);

    // 5. Next calendar day -> checks again cleanly!
    let next_day = utc_for_chicago("2026-12-19", target_min);
    let out_next = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        next_day,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(matches!(out_next, AutoUpdateTickOutcome::UpToDate { .. }));
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 2);
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("2026-12-19")
    );

    // 6. Empty update_repo -> SkippedNoRepo, zero GitHub calls
    let tmp_norepo = TempDir::new().unwrap();
    let (norepo_cfg_path, norepo_db_path) = write_test_hub_config(
        tmp_norepo.path(),
        hub_name,
        true,
        4,
        15,
        None,
        "America/Chicago",
    );
    let norepo_cfg = ResolvedConfig::load(&norepo_cfg_path).unwrap();
    let norepo_db = Db::open(&norepo_db_path).unwrap();
    let out_norepo = run_auto_update_tick_with(
        &norepo_cfg,
        &norepo_db,
        None,
        &AutoUpdateTickOptions::with_config(norepo_cfg_path),
        &runtime,
        &svc,
        &lock,
        due_utc,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(out_norepo, AutoUpdateTickOutcome::SkippedNoRepo);
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 2);
}

#[tokio::test]
async fn auto_update_last_failed_tag_prevents_retry_loop_and_recovers_on_newer_tag() {
    let tmp = TempDir::new().unwrap();
    let hub_name = "anti-loop-hub";
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        hub_name,
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.3", true);
    let original_bytes = std::fs::read(&install_path).unwrap();

    // Release v0.6.4 has a deliberately mismatched SHA-256 checksum!
    let (asset_bad, bytes_bad, _) = build_release_tarball(tmp.path(), "v0.6.4", "0.6.4", true);
    let bad_manifest = format!("{}  {asset_bad}\n", "0".repeat(64));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.4".to_string(),
        asset_name: asset_bad,
        archive_bytes: bytes_bad,
        checksum_manifest: bad_manifest,
    })
    .await;

    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.3".to_string(),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let svc = MockAutoService::new(true);
    let lock = UpdateLock::new();
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(50)),
    };

    // Day 1: v0.6.4 fails SHA-256 verification -> InstallFailed, live binary untouched, pins last_failed_tag!
    let day1 = DateTime::parse_from_rfc3339("2026-12-18T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let res1 = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        day1,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(
        matches!(res1, AutoUpdateTickOutcome::InstallFailed { ref tag, .. } if tag == "v0.6.4"),
        "expected InstallFailed for v0.6.4, got: {res1:?}"
    );
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("v0.6.4")
    );
    assert_eq!(gh.download_hits.load(AtomicOrdering::SeqCst), 1);

    // Day 2: still v0.6.4 -> SkippedFailedTag with ZERO download attempts!
    let day2 = DateTime::parse_from_rfc3339("2026-12-19T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let res2 = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        day2,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        res2,
        AutoUpdateTickOutcome::SkippedFailedTag {
            tag: "v0.6.4".to_string(),
        }
    );
    assert_eq!(
        gh.download_hits.load(AtomicOrdering::SeqCst),
        1,
        "skipped failed tag must NOT re-download archive"
    );

    // Day 3: newer verified release v0.6.5 published -> installs cleanly and schedules detached restart!
    let (asset_good, bytes_good, good_bin_sha) =
        build_release_tarball(tmp.path(), "v0.6.5", "0.6.5", true);
    let good_manifest = format!("{}  {asset_good}\n", sha256_bytes(&bytes_good));
    *gh.state.lock().unwrap() = MockReleaseState {
        tag: "v0.6.5".to_string(),
        asset_name: asset_good,
        archive_bytes: bytes_good,
        checksum_manifest: good_manifest,
    };

    let day3 = DateTime::parse_from_rfc3339("2026-12-20T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let res3 = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        day3,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        res3,
        AutoUpdateTickOutcome::RestartScheduled {
            from_version: "v0.6.3".to_string(),
            target_tag: "v0.6.5".to_string(),
        }
    );
    assert_eq!(sha256_file(&install_path).unwrap(), good_bin_sha);
    assert_eq!(std::fs::read(bin_dir.join(".tau.prev")).unwrap(), original_bytes);

    let plans = svc.rollback_plans.lock().unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].install_path, install_path);
    assert_eq!(plans[0].backup_path, bin_dir.join(".tau.prev"));
    assert_eq!(plans[0].health_url, "http://127.0.0.1:7780/health");
}

#[tokio::test]
async fn auto_update_skips_cleanly_on_active_job_drain_timeout_without_touching_binary() {
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "busy-jobs-hub",
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.3", true);
    let original_bytes = std::fs::read(&install_path).unwrap();

    let (asset_good, bytes_good, _) = build_release_tarball(tmp.path(), "v0.6.4", "0.6.4", true);
    let manifest = format!("{}  {asset_good}\n", sha256_bytes(&bytes_good));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.4".to_string(),
        asset_name: asset_good,
        archive_bytes: bytes_good,
        checksum_manifest: manifest,
    })
    .await;

    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.3".to_string(),
        job_wait_poll_interval: Duration::from_millis(15),
        ..Default::default()
    };
    let svc = MockAutoService::new(true);
    let lock = UpdateLock::new();
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(60)),
    };

    let due = DateTime::parse_from_rfc3339("2026-12-18T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &lock,
        due,
        || async {
            Ok(vec![ActiveJobInfo {
                job_id: "job-long-1".to_string(),
                profile_name: "default".to_string(),
                status: "running".to_string(),
                prompt_preview: "long running task".to_string(),
            }])
        },
    )
    .await
    .unwrap();

    assert_eq!(
        out,
        AutoUpdateTickOutcome::SkippedActiveJobsTimeout {
            tag: "v0.6.4".to_string(),
            remaining_jobs: 1,
        }
    );
    // Binary untouched, zero downloads, zero restarts, last_failed_tag NOT set, zero outbox noise
    assert_eq!(std::fs::read(&install_path).unwrap(), original_bytes);
    assert_eq!(gh.download_hits.load(AtomicOrdering::SeqCst), 0);
    assert!(svc.rollback_plans.lock().unwrap().is_empty());
    assert_eq!(svc.plain_restarts.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap(),
        None
    );
    assert!(db.list_outbound_deliveries(None, 10).await.unwrap().is_empty());
}

#[tokio::test]
async fn auto_update_boot_reconciliation_handles_success_rollback_and_immediate_restart_failure() {
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "reconcile-hub",
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    // 1. Reconcile SUCCESS on upgraded boot during quiet hours (04:05 UTC inside 23:00..05:00)
    db.set_kv(
        AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string(),
        "v0.6.4-old".to_string(),
    )
    .await
    .unwrap();
    let boot_time = DateTime::parse_from_rfc3339("2026-12-18T04:05:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let verdict_path = auto_update_verdict_path(&state_db);
    let pending_ok = PendingAutoUpdate {
        from_version: "0.6.3".to_string(),
        target_tag: "v0.6.4".to_string(),
        installed_sha256: Some("a".repeat(64)),
        created_at: boot_time.timestamp() - 5,
        health_timeout_secs: Some(15),
        verdict_path: Some(verdict_path.display().to_string()),
        phase: Some("restarting".to_string()),
    };
    db.set_kv(
        AUTO_UPDATE_KV_PENDING.to_string(),
        serde_json::to_string(&pending_ok).unwrap(),
    )
    .await
    .unwrap();

    // C1: Before watchdog writes verdict file, reconcile MUST stay Pending (never premature victory!)
    let rec_early = reconcile_pending_auto_update(
        &cfg,
        &db,
        None,
        "0.6.4",
        Some(&"a".repeat(64)),
        boot_time,
    )
    .await
    .unwrap();
    assert_eq!(rec_early, AutoUpdateReconcileOutcome::Pending);
    assert!(
        db.get_kv(AUTO_UPDATE_KV_PENDING.to_string())
            .await
            .unwrap()
            .is_some(),
        "pending marker must stay intact until watchdog verdict resolves"
    );
    assert!(db.list_outbound_deliveries(None, 10).await.unwrap().is_empty());

    // Watchdog confirms `/health` 200 OK and writes `ok` verdict -> now reconcile succeeds!
    std::fs::write(&verdict_path, "ok\n").unwrap();
    let rec_ok = reconcile_pending_auto_update(
        &cfg,
        &db,
        None,
        "0.6.4",
        Some(&"a".repeat(64)),
        boot_time + chrono::Duration::seconds(3),
    )
    .await
    .unwrap();
    assert_eq!(
        rec_ok,
        AutoUpdateReconcileOutcome::Succeeded {
            from_version: "v0.6.3".to_string(),
            to_version: "v0.6.4".to_string(),
            notified: true,
        }
    );
    // Pending marker & verdict consumed, old last_failed_tag cleared, 1 quiet-hours-deferred outbox row created
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_PENDING.to_string()).await.unwrap(),
        None
    );
    assert!(!verdict_path.exists());
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap(),
        None
    );
    let rows = db.list_outbound_deliveries(None, 10).await.unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].kind, "auto_update");
    assert!(rows[0].text.contains("v0.6.3 → v0.6.4"));
    assert!(
        rows[0].deliver_after > boot_time.timestamp(),
        "04:05 UTC notice should defer to quiet_hours_end (05:00 UTC)"
    );

    // 2. Reconcile ROLLBACK via explicit watchdog verdict `rolled_back`
    let pending_rb = PendingAutoUpdate {
        from_version: "0.6.4".to_string(),
        target_tag: "v0.6.5".to_string(),
        installed_sha256: Some("b".repeat(64)),
        created_at: boot_time.timestamp() - 10,
        health_timeout_secs: Some(15),
        verdict_path: Some(verdict_path.display().to_string()),
        phase: Some("restarting".to_string()),
    };
    db.set_kv(
        AUTO_UPDATE_KV_PENDING.to_string(),
        serde_json::to_string(&pending_rb).unwrap(),
    )
    .await
    .unwrap();
    std::fs::write(&verdict_path, "rolled_back\n").unwrap();

    let rec_rb = reconcile_pending_auto_update(
        &cfg,
        &db,
        None,
        "0.6.4",
        Some(&"c".repeat(64)),
        boot_time,
    )
    .await
    .unwrap();
    assert_eq!(
        rec_rb,
        AutoUpdateReconcileOutcome::RolledBack {
            target_tag: "v0.6.5".to_string(),
            running_version: "v0.6.4".to_string(),
            notified: true,
        }
    );
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("v0.6.5")
    );
    let rows_after = db.list_outbound_deliveries(None, 10).await.unwrap();
    assert_eq!(rows_after.len(), 2);
    assert!(
        rows_after
            .iter()
            .any(|r| r.text.contains("rolled back") && r.text.contains("v0.6.5")),
        "expected rollback outbox notice, got: {:?}",
        rows_after
    );

    // 3. Immediate rollback when scheduling detached restart fails synchronously
    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.4", true);
    let orig_bytes = std::fs::read(&install_path).unwrap();

    let (asset_v6, bytes_v6, _) = build_release_tarball(tmp.path(), "v0.6.6", "0.6.6", true);
    let manifest_v6 = format!("{}  {asset_v6}\n", sha256_bytes(&bytes_v6));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.6".to_string(),
        asset_name: asset_v6,
        archive_bytes: bytes_v6,
        checksum_manifest: manifest_v6,
    })
    .await;

    let svc = MockAutoService::new(true);
    svc.fail_restart.store(true, AtomicOrdering::SeqCst);
    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.4".to_string(),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(50)),
    };
    let next_day = DateTime::parse_from_rfc3339("2026-12-19T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let rb_out = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &UpdateLock::new(),
        next_day,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(
        matches!(rb_out, AutoUpdateTickOutcome::RolledBack { ref tag, .. } if tag == "v0.6.6"),
        "expected RolledBack, got: {rb_out:?}"
    );
    assert_eq!(
        std::fs::read(&install_path).unwrap(),
        orig_bytes,
        "binary must be restored from .tau.prev on restart failure"
    );
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("v0.6.6")
    );
}

#[tokio::test]
async fn doctor_and_status_surface_auto_update_state_cleanly() {
    // 1. auto_update = true with repo -> doctor PASS; with last_failed_tag -> doctor WARN
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "doctor-au-hub",
        true,
        4,
        15,
        Some("owner/tau"),
        "UTC",
    );
    let db = Db::open(&state_db).unwrap();
    db.set_kv(
        AUTO_UPDATE_KV_LAST_CHECKED_DATE.to_string(),
        "2026-12-18".to_string(),
    )
    .await
    .unwrap();

    let report_pass = run_doctor(&cfg_path).await;
    let au_check = report_pass
        .checks
        .iter()
        .find(|c| c.name == "auto_update")
        .expect("doctor must include auto_update check when enabled");
    assert_eq!(au_check.status, CheckStatus::Pass);
    assert!(au_check.detail.contains("owner/tau"));
    assert!(au_check.detail.contains("2026-12-18"));

    // Pin failed tag -> WARN in doctor & shown in `tau status`
    db.set_kv(
        AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string(),
        "v0.6.4".to_string(),
    )
    .await
    .unwrap();
    let report_warn = run_doctor(&cfg_path).await;
    let au_warn = report_warn
        .checks
        .iter()
        .find(|c| c.name == "auto_update")
        .unwrap();
    assert_eq!(au_warn.status, CheckStatus::Warn);
    assert!(au_warn.detail.contains("v0.6.4"));

    let bin = env!("CARGO_BIN_EXE_tau");
    let status_out = std::process::Command::new(bin)
        .args(["--config", cfg_path.to_str().unwrap(), "status"])
        .output()
        .unwrap();
    assert!(status_out.status.success());
    let stdout = String::from_utf8_lossy(&status_out.stdout);
    assert!(
        stdout.contains("auto_update=on(")
            && stdout.contains("last=2026-12-18")
            && stdout.contains("failed=v0.6.4"),
        "unexpected tau status output: {stdout}"
    );

    // 2. auto_update = true without update_repo -> doctor WARN (low-noise actionable guidance)
    let tmp2 = TempDir::new().unwrap();
    let (cfg_norepo, _) = write_test_hub_config(
        tmp2.path(),
        "doctor-au-norepo",
        true,
        4,
        15,
        None,
        "UTC",
    );
    let report_norepo = run_doctor(&cfg_norepo).await;
    let au_norepo = report_norepo
        .checks
        .iter()
        .find(|c| c.name == "auto_update")
        .unwrap();
    assert_eq!(au_norepo.status, CheckStatus::Warn);
    assert!(au_norepo.detail.contains("update_repo"));

    // 3. auto_update = false -> omitted from doctor, `auto_update=off` in status
    let tmp3 = TempDir::new().unwrap();
    let (cfg_off, _) = write_test_hub_config(
        tmp3.path(),
        "doctor-au-off",
        false,
        4,
        15,
        Some("owner/tau"),
        "UTC",
    );
    let report_off = run_doctor(&cfg_off).await;
    assert!(
        !report_off.checks.iter().any(|c| c.name == "auto_update"),
        "doctor should omit auto_update check when disabled"
    );
    let status_off = std::process::Command::new(bin)
        .args(["--config", cfg_off.to_str().unwrap(), "status"])
        .output()
        .unwrap();
    assert!(status_off.status.success());
    assert!(String::from_utf8_lossy(&status_off.stdout).contains("auto_update=off"));
}

#[tokio::test]
async fn c1_e2e_new_binary_boots_reconciles_then_rolls_back_and_old_binary_reboots() {
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "c1-e2e-hub",
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.3", true);
    let old_sha = sha256_file(&install_path).unwrap();

    // Publish v0.6.4 (passes --version and check-config, but will fail runtime /health)
    let (asset_v4, bytes_v4, new_sha) = build_release_tarball(tmp.path(), "v0.6.4", "0.6.4", true);
    let manifest_v4 = format!("{}  {asset_v4}\n", sha256_bytes(&bytes_v4));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.4".to_string(),
        asset_name: asset_v4,
        archive_bytes: bytes_v4,
        checksum_manifest: manifest_v4,
    })
    .await;

    let svc = MockAutoService::new(true);
    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.3".to_string(),
        health_timeout: Duration::from_secs(15),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(50)),
    };

    // Step 1: Day 1 auto-update installs v0.6.4 and schedules detached rollback watchdog
    let t0 = DateTime::parse_from_rfc3339("2026-12-18T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let sched = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &UpdateLock::new(),
        t0,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        sched,
        AutoUpdateTickOutcome::RestartScheduled {
            from_version: "v0.6.3".to_string(),
            target_tag: "v0.6.4".to_string(),
        }
    );
    let plan = svc.rollback_plans.lock().unwrap()[0].clone();
    assert!(plan.strict_watchdog, "auto-update must require strict cgroup watchdog");
    let verdict_path = plan
        .verdict_path
        .clone()
        .expect("auto-update rollback plan must include verdict_path");
    assert_eq!(sha256_file(&install_path).unwrap(), new_sha);

    // Step 2: Broken new binary v0.6.4 boots and runs reconcile BEFORE `/health` answers!
    // MUST stay Pending: marker stays intact, ZERO "✅" notices sent, last_failed_tag untouched.
    let new_boot = reconcile_pending_auto_update(
        &cfg,
        &db,
        None,
        "0.6.4",
        Some(&new_sha),
        t0 + chrono::Duration::seconds(3),
    )
    .await
    .unwrap();
    assert_eq!(new_boot, AutoUpdateReconcileOutcome::Pending);
    assert!(db.get_kv(AUTO_UPDATE_KV_PENDING.to_string()).await.unwrap().is_some());
    assert!(db.list_outbound_deliveries(None, 10).await.unwrap().is_empty());

    // Step 3: Watchdog `/health` times out -> restores `.tau.prev` over `install_path`,
    // writes `rolled_back` to `verdict_path`, and restarts old binary `0.6.3`.
    std::fs::copy(&plan.backup_path, &plan.install_path).unwrap();
    std::fs::write(&verdict_path, "rolled_back\n").unwrap();
    assert_eq!(sha256_file(&install_path).unwrap(), old_sha);

    // Step 4: Old binary `0.6.3` boots and runs reconcile -> detects `rolled_back` verdict,
    // pins `last_failed_tag = "v0.6.4"`, emits ONLY a ⚠️ rollback notice (zero ✅ notices!).
    let old_reboot = reconcile_pending_auto_update(
        &cfg,
        &db,
        None,
        "0.6.3",
        Some(&old_sha),
        t0 + chrono::Duration::seconds(20),
    )
    .await
    .unwrap();
    assert_eq!(
        old_reboot,
        AutoUpdateReconcileOutcome::RolledBack {
            target_tag: "v0.6.4".to_string(),
            running_version: "v0.6.3".to_string(),
            notified: true,
        }
    );
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_PENDING.to_string()).await.unwrap(),
        None
    );
    assert!(!verdict_path.exists());
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("v0.6.4")
    );
    let notices = db.list_outbound_deliveries(None, 10).await.unwrap();
    assert_eq!(notices.len(), 1);
    assert!(
        notices[0].text.contains("rolled back") && !notices[0].text.contains("✅"),
        "must only send rollback alert, never false success: {:?}",
        notices
    );

    // Step 5: Day 2 auto-update sees pinned `v0.6.4` and skips with ZERO archive downloads!
    let day2 = DateTime::parse_from_rfc3339("2026-12-19T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let dl_before = gh.download_hits.load(AtomicOrdering::SeqCst);
    let day2_out = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &UpdateLock::new(),
        day2,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(
        day2_out,
        AutoUpdateTickOutcome::SkippedFailedTag {
            tag: "v0.6.4".to_string(),
        }
    );
    assert_eq!(gh.download_hits.load(AtomicOrdering::SeqCst), dl_before);
}

#[test]
fn c2_linux_systemd_run_args_isolate_watchdog_unit_with_verdict() {
    let plan = DetachedRollbackPlan {
        install_path: PathBuf::from("/home/user/.local/bin/tau"),
        backup_path: PathBuf::from("/home/user/.local/bin/.tau.prev"),
        health_url: "http://127.0.0.1:7780/health".to_string(),
        health_timeout_secs: 20,
        verdict_path: Some(PathBuf::from("/home/user/.local/state/tau/auto_update.verdict")),
        strict_watchdog: true,
    };
    let args = build_linux_systemd_run_args("tau-update-guard-abc", "tau.service", &plan).unwrap();
    assert_eq!(args[0], "--user");
    assert_eq!(args[1], "--collect");
    assert_eq!(args[2], "--quiet");
    assert_eq!(args[3], "--unit=tau-update-guard-abc");
    assert_eq!(args[4], "/bin/sh");
    assert_eq!(args[5], "-c");
    assert!(args[6].contains("write_verdict ok") && args[6].contains("write_verdict rolled_back"));
    assert_eq!(args[7], "_");
    assert_eq!(args[8], "tau.service");
    assert_eq!(args[9], "http://127.0.0.1:7780/health");
    assert_eq!(args[10], "/home/user/.local/bin/.tau.prev");
    assert_eq!(args[11], "/home/user/.local/bin/tau");
    assert_eq!(args[12], "20");
    assert_eq!(args[13], "/home/user/.local/state/tau/auto_update.verdict");
}

#[tokio::test]
async fn m1_transient_error_does_not_pin_tag_while_verification_failure_pins_and_notifies() {
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "m1-pin-hub",
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = ResolvedConfig::load(&cfg_path).unwrap();
    let db = Db::open(&state_db).unwrap();

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.3", true);

    // Mock server that returns HTTP 502 on archive download (transient network error)
    let fail_download = Arc::new(AtomicBool::new(true));
    let (asset_v4, bytes_v4, _) = build_release_tarball(tmp.path(), "v0.6.4", "0.6.4", true);
    let bad_manifest = format!("{}  {asset_v4}\n", "f".repeat(64));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let base_for_latest = base_url.clone();
    let asset_for_latest = asset_v4.clone();
    let fail_dl_c = Arc::clone(&fail_download);
    let bytes_c = bytes_v4.clone();
    let manifest_c = bad_manifest.clone();
    let app = Router::new()
        .route(
            "/repos/owner/tau/releases/latest",
            get(move || {
                let base = base_for_latest.clone();
                let asset = asset_for_latest.clone();
                async move {
                    Json(json!({
                        "tag_name": "v0.6.4",
                        "assets": [
                            {"name": asset, "browser_download_url": format!("{base}/download/archive.tar.gz")},
                            {"name": "SHA256SUMS", "browser_download_url": format!("{base}/download/SHA256SUMS")}
                        ]
                    }))
                }
            }),
        )
        .route(
            "/download/archive.tar.gz",
            get(move || {
                let fail = Arc::clone(&fail_dl_c);
                let data = bytes_c.clone();
                async move {
                    if fail.load(AtomicOrdering::SeqCst) {
                        (StatusCode::BAD_GATEWAY, Vec::new())
                    } else {
                        (StatusCode::OK, data)
                    }
                }
            }),
        )
        .route(
            "/download/SHA256SUMS",
            get(move || {
                let body = manifest_c.clone();
                async move { (StatusCode::OK, body) }
            }),
        );
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let runtime = UpdateRuntime {
        github_api_base: base_url,
        current_version: "0.6.3".to_string(),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let svc = MockAutoService::new(true);
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(50)),
    };

    // Day 1: HTTP 502 transient download error -> pinned=false, last_failed_tag NOT set, 0 notices!
    let day1 = DateTime::parse_from_rfc3339("2026-12-18T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out1 = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &UpdateLock::new(),
        day1,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(
        matches!(out1, AutoUpdateTickOutcome::InstallFailed { ref tag, pinned: false, .. } if tag == "v0.6.4"),
        "transient HTTP 502 must NOT pin tag: {out1:?}"
    );
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap(),
        None
    );
    assert!(db.list_outbound_deliveries(None, 10).await.unwrap().is_empty());

    // Day 2: Network recovers, download succeeds, SHA-256 verification fails -> pinned=true + 1 quiet-hours notice!
    fail_download.store(false, AtomicOrdering::SeqCst);
    let day2 = DateTime::parse_from_rfc3339("2026-12-19T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out2 = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &svc,
        &UpdateLock::new(),
        day2,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert!(
        matches!(out2, AutoUpdateTickOutcome::InstallFailed { ref tag, pinned: true, .. } if tag == "v0.6.4"),
        "checksum mismatch MUST pin tag: {out2:?}"
    );
    assert_eq!(
        db.get_kv(AUTO_UPDATE_KV_LAST_FAILED_TAG.to_string())
            .await
            .unwrap()
            .as_deref(),
        Some("v0.6.4")
    );
    let notices = db.list_outbound_deliveries(None, 10).await.unwrap();
    assert_eq!(notices.len(), 1);
    assert!(notices[0].text.contains("v0.6.4") && notices[0].text.contains("failed verification"));
    assert!(
        notices[0].deliver_after > day2.timestamp(),
        "04:00 UTC verification failure notice should honor quiet hours"
    );

    srv.abort();
}

#[tokio::test]
async fn m2_m5_m6_inactive_service_skips_cleanly_process_lock_blocks_and_shutdown_interrupts_loop() {
    let tmp = TempDir::new().unwrap();
    let (cfg_path, state_db) = write_test_hub_config(
        tmp.path(),
        "m2-m5-m6-hub",
        true,
        4,
        0,
        Some("owner/tau"),
        "UTC",
    );
    let cfg = Arc::new(ResolvedConfig::load(&cfg_path).unwrap());
    let db = Db::open(&state_db).unwrap();

    let bin_dir = tmp.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let install_path = bin_dir.join("tau");
    write_fake_tau_binary(&install_path, "0.6.3", true);
    let orig_bytes = std::fs::read(&install_path).unwrap();

    let (asset_v4, bytes_v4, _) = build_release_tarball(tmp.path(), "v0.6.4", "0.6.4", true);
    let manifest_v4 = format!("{}  {asset_v4}\n", sha256_bytes(&bytes_v4));
    let gh = spawn_mock_github_server(MockReleaseState {
        tag: "v0.6.4".to_string(),
        asset_name: asset_v4,
        archive_bytes: bytes_v4,
        checksum_manifest: manifest_v4,
    })
    .await;

    let runtime = UpdateRuntime {
        github_api_base: gh.base_url.clone(),
        current_version: "0.6.3".to_string(),
        job_wait_poll_interval: Duration::from_millis(10),
        ..Default::default()
    };
    let tick_opts = AutoUpdateTickOptions {
        config_path: cfg_path.clone(),
        install_path: Some(install_path.clone()),
        target: Some(TEST_TARGET.to_string()),
        drain_timeout_override: Some(Duration::from_millis(50)),
    };

    // M2a: Inactive service (foreground dev daemon) -> SkippedNotService, zero GitHub calls, binary untouched!
    let inactive_svc = MockAutoService::new(false);
    let day1 = DateTime::parse_from_rfc3339("2026-12-18T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out_inactive = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &inactive_svc,
        &UpdateLock::new(),
        day1,
        || async { panic!("active jobs probe must not run when service is inactive") },
    )
    .await
    .unwrap();
    assert_eq!(out_inactive, AutoUpdateTickOutcome::SkippedNotService);
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(std::fs::read(&install_path).unwrap(), orig_bytes);

    // M2b: Errored service status probe -> SkippedNotService, binary untouched!
    let err_svc = MockAutoService::new(true);
    err_svc.fail_is_active.store(true, AtomicOrdering::SeqCst);
    let day2 = DateTime::parse_from_rfc3339("2026-12-19T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out_err = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &err_svc,
        &UpdateLock::new(),
        day2,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(out_err, AutoUpdateTickOutcome::SkippedNotService);
    assert_eq!(gh.release_hits.load(AtomicOrdering::SeqCst), 0);

    // M5: Cross-process flock held on `<install_dir>` blocks BOTH daemon tick AND CLI `run_update_with_runtime`!
    let held_lock = ProcessUpdateLock::try_acquire(&bin_dir)
        .unwrap()
        .expect("initial flock acquisition must succeed");
    assert!(
        ProcessUpdateLock::try_acquire(&bin_dir).unwrap().is_none(),
        "second flock acquisition while first is held must return None"
    );

    let active_svc = MockAutoService::new(true);
    let day3 = DateTime::parse_from_rfc3339("2026-12-20T04:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let out_busy = run_auto_update_tick_with(
        &cfg,
        &db,
        None,
        &tick_opts,
        &runtime,
        &active_svc,
        &UpdateLock::new(),
        day3,
        || async { Ok(vec![]) },
    )
    .await
    .unwrap();
    assert_eq!(out_busy, AutoUpdateTickOutcome::SkippedBusy);
    assert_eq!(std::fs::read(&install_path).unwrap(), orig_bytes);

    let mut cli_opts = UpdateOptions::default_with_config(cfg_path.clone());
    cli_opts.repo = Some("owner/tau".to_string());
    cli_opts.target = Some(TEST_TARGET.to_string());
    cli_opts.install_path = Some(install_path.clone());
    cli_opts.no_restart = true;
    let cli_err = run_update_with_runtime(&cli_opts, &runtime, &active_svc)
        .await
        .unwrap_err();
    assert!(
        cli_err.to_string().contains("already in progress"),
        "CLI update must fail cleanly while cross-process lock is held, got: {cli_err}"
    );
    drop(held_lock);

    // M6: `run_auto_update_loop` exits immediately when `shutdown_rx` fires (without
    // needlessly hashing `current_exe()` when no `auto_update:pending` marker exists).
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let loop_handle = tokio::spawn(run_auto_update_loop(
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(std::collections::HashMap::new()),
        Arc::new(JobManager::new(db.clone(), 1)),
        cfg_path.clone(),
        shutdown_rx,
    ));
    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(2), loop_handle)
        .await
        .expect("run_auto_update_loop must exit promptly on shutdown")
        .unwrap();

    // Also verify already-signaled shutdown exits immediately without sleeping.
    let (_pre_tx, pre_rx) = tokio::sync::watch::channel(true);
    let pre_handle = tokio::spawn(run_auto_update_loop(
        Arc::clone(&cfg),
        db.clone(),
        Arc::new(std::collections::HashMap::new()),
        Arc::new(JobManager::new(db.clone(), 1)),
        cfg_path.clone(),
        pre_rx,
    ));
    tokio::time::timeout(Duration::from_secs(1), pre_handle)
        .await
        .expect("run_auto_update_loop must exit immediately when shutdown is already signaled")
        .unwrap();
}
