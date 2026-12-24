use std::path::Path;
use std::process::Command;

use tempfile::TempDir;

use tau::config::{AgyPermissionMode, ResolvedConfig};
use tau::init::{run_init, InitOptions};
use tau::workspace_docs::{
    sync_all_workspace_docs, DocFileStatus, MANAGED_END_MARKER, MANAGED_START_PREFIX,
};

fn write_exec(path: &Path) {
    std::fs::write(path, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn write_secrets(path: &Path) {
    std::fs::write(path, "TELEGRAM_BOT_TOKEN=test-token\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
}

#[test]
fn cli_sync_docs_and_doctor_sync_docs_upgrade_stale_blocks_preserving_symlinks_and_user_edits() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.toml");
    let secrets = tmp.path().join("secrets.env");
    let state_db = tmp.path().join("state/tau.sqlite");
    let agy_bin = tmp.path().join("agy");
    let ws_symlink = tmp.path().join("ws-symlink");
    let ws_regular = tmp.path().join("ws-regular");
    let ws_optout = tmp.path().join("ws-optout");

    std::fs::create_dir_all(state_db.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&ws_symlink).unwrap();
    std::fs::create_dir_all(&ws_regular).unwrap();
    std::fs::create_dir_all(&ws_optout).unwrap();
    write_exec(&agy_bin);
    write_secrets(&secrets);

    // Profile 1: AGENTS.md with stale v0.3.0 managed block + user content above/below,
    // symlinked by both GEMINI.md and CLAUDE.md
    let agents_before = "\
# Custom Canonical Rules
- Keep responses brief.

<!-- tau:managed:start v0.3.0 -->
Old v0.3.0 runtime notes
<!-- tau:managed:end -->

## User Footer
Do not touch this footer.
";
    std::fs::write(ws_symlink.join("AGENTS.md"), agents_before).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("AGENTS.md", ws_symlink.join("GEMINI.md")).unwrap();
        std::os::unix::fs::symlink("AGENTS.md", ws_symlink.join("CLAUDE.md")).unwrap();
    }

    // Profile 2: regular GEMINI.md with no block yet, CLAUDE.md missing
    std::fs::write(ws_regular.join("GEMINI.md"), "# Worker Notes\nStay focused.\n").unwrap();

    // Profile 3: opt-out profile (git repo)
    std::fs::write(ws_optout.join("GEMINI.md"), "# Git Repo Custom\n").unwrap();

    let cfg_toml = format!(
        r#"
[hub]
name = "sync-docs-cli-test"
state_db = {:?}
update_repo = "example/tau"

[security]
allowed_telegram_user_ids = [123456789]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[backends.agy]
kind = "acp"
command = {:?}
args = ["acp", "--stdio", "--sandbox"]

[profiles.main]
enabled = true
workspace = {:?}
primary_backend = "agy"
[profiles.main.telegram]
token_env = "TELEGRAM_BOT_TOKEN"

[profiles.worker]
enabled = true
workspace = {:?}
primary_backend = "agy"
[profiles.worker.permissions]
mode = "trusted"

[profiles.git_repo]
enabled = true
workspace = {:?}
primary_backend = "agy"
sync_instruction_docs = false
"#,
        state_db.display().to_string(),
        secrets.display().to_string(),
        agy_bin.display().to_string(),
        ws_symlink.display().to_string(),
        ws_regular.display().to_string(),
        ws_optout.display().to_string(),
    );
    std::fs::write(&cfg_path, cfg_toml).unwrap();

    // 1. `tau check-config` validates and shows minimal Telegram profile auto-promoted to Orchestrator
    let check_out = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("check-config")
        .output()
        .expect("run tau check-config");
    let check_stdout = String::from_utf8_lossy(&check_out.stdout);
    assert!(
        check_out.status.success(),
        "check-config failed: stdout={check_stdout} stderr={}",
        String::from_utf8_lossy(&check_out.stderr)
    );
    assert!(
        check_stdout.contains("main/agy:Orchestrator(tau-main-orchestrator)"),
        "minimal Telegram profile must auto-promote to Orchestrator; got: {check_stdout}"
    );
    assert!(
        check_stdout.contains("main/agy[worker]:Trusted(tau-main-worker)"),
        "minimal Telegram profile must derive Trusted worker; got: {check_stdout}"
    );
    assert!(
        check_stdout.contains("worker/agy:Trusted(tau-worker)"),
        "explicit trusted headless profile must remain Trusted; got: {check_stdout}"
    );

    // 2. `tau doctor --json` before sync reports WARN on workspace_docs
    let doc_pre = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("doctor")
        .arg("--json")
        .output()
        .expect("run tau doctor --json");
    assert!(doc_pre.status.success());
    let doc_pre_json: serde_json::Value = serde_json::from_slice(&doc_pre.stdout).unwrap();
    let ws_docs_check = doc_pre_json["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "workspace_docs")
        .expect("workspace_docs check must exist");
    assert_eq!(ws_docs_check["status"], "WARN");
    assert!(
        ws_docs_check["detail"].as_str().unwrap().contains("v0.3.0"),
        "doctor should report stale v0.3.0 block: {ws_docs_check}"
    );

    // 3. `tau sync-docs --dry-run --json` previews without mutating disk
    let dry_out = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("sync-docs")
        .arg("--dry-run")
        .arg("--json")
        .output()
        .expect("run tau sync-docs --dry-run --json");
    assert!(dry_out.status.success());
    let dry_json: serde_json::Value = serde_json::from_slice(&dry_out.stdout).unwrap();
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(
        std::fs::read_to_string(ws_symlink.join("AGENTS.md")).unwrap(),
        agents_before,
        "--dry-run must not modify AGENTS.md"
    );
    assert!(
        !ws_regular.join("CLAUDE.md").exists(),
        "--dry-run must not create CLAUDE.md"
    );

    // 4. `tau doctor --sync-docs --json` syncs everything AND passes workspace_docs audit
    let doc_post = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("doctor")
        .arg("--sync-docs")
        .arg("--json")
        .output()
        .expect("run tau doctor --sync-docs --json");
    assert!(
        doc_post.status.success(),
        "doctor --sync-docs failed: stderr={}",
        String::from_utf8_lossy(&doc_post.stderr)
    );
    let doc_post_json: serde_json::Value = serde_json::from_slice(&doc_post.stdout).unwrap();
    let ws_docs_after = doc_post_json["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "workspace_docs")
        .unwrap();
    assert_eq!(
        ws_docs_after["status"], "PASS",
        "workspace_docs must PASS after --sync-docs: {ws_docs_after}"
    );

    // Verify AGENTS.md preserved user header/footer, replaced v0.3.0 once, and kept symlinks intact
    let agents_after = std::fs::read_to_string(ws_symlink.join("AGENTS.md")).unwrap();
    let cur_ver = env!("CARGO_PKG_VERSION");
    assert!(agents_after.starts_with("# Custom Canonical Rules\n- Keep responses brief.\n\n"));
    assert!(agents_after.ends_with("## User Footer\nDo not touch this footer.\n"));
    assert!(agents_after.contains(&format!("{MANAGED_START_PREFIX} v{cur_ver} -->")));
    assert!(agents_after.contains(MANAGED_END_MARKER));
    assert!(agents_after.contains("Orchestrator mode (main chat):"));
    assert!(!agents_after.contains("v0.3.0"));
    assert_eq!(agents_after.matches(MANAGED_START_PREFIX).count(), 1);
    #[cfg(unix)]
    {
        assert!(std::fs::symlink_metadata(ws_symlink.join("GEMINI.md"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert!(std::fs::symlink_metadata(ws_symlink.join("CLAUDE.md"))
            .unwrap()
            .file_type()
            .is_symlink());
    }

    // Verify worker profile got Trusted snippet in GEMINI.md + created CLAUDE.md
    let worker_gem = std::fs::read_to_string(ws_regular.join("GEMINI.md")).unwrap();
    assert!(worker_gem.starts_with("# Worker Notes\nStay focused.\n"));
    assert!(worker_gem.contains("Trusted mode:"));
    assert!(ws_regular.join("CLAUDE.md").is_file());

    // Verify opted-out git_repo profile was completely untouched
    assert_eq!(
        std::fs::read_to_string(ws_optout.join("GEMINI.md")).unwrap(),
        "# Git Repo Custom\n"
    );
    assert!(!ws_optout.join("CLAUDE.md").exists());

    // 5. Re-running `tau sync-docs --json` is 100% no-op (zero writes)
    let mtime_before = std::fs::metadata(ws_symlink.join("AGENTS.md"))
        .unwrap()
        .modified()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));

    let resync = Command::new(env!("CARGO_BIN_EXE_tau"))
        .arg("--config")
        .arg(&cfg_path)
        .arg("sync-docs")
        .arg("--json")
        .output()
        .expect("run second tau sync-docs");
    assert!(resync.status.success());
    let resync_json: serde_json::Value = serde_json::from_slice(&resync.stdout).unwrap();
    let entries = resync_json["entries"].as_array().unwrap();
    assert!(
        entries.iter().all(|e| matches!(
            e["status"].as_str(),
            Some("unchanged" | "deduplicated" | "skipped_opt_out")
        )),
        "second sync-docs must be pure no-op, got: {entries:?}"
    );
    let mtime_after = std::fs::metadata(ws_symlink.join("AGENTS.md"))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(mtime_before, mtime_after);
}

#[test]
fn tau_init_produces_consistent_orchestrator_config_and_zero_drift_workspace_docs() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config/tau/config.toml");
    let ws_path = tmp.path().join("tau-workspaces/default");
    let gemini_dir = tmp.path().join(".gemini");

    let summary = run_init(&InitOptions {
        config_path: cfg_path.clone(),
        workspace_dir: ws_path.clone(),
        telegram_user_id: Some(123_456_789),
        force: false,
        gemini_dir: Some(gemini_dir),
    })
    .expect("tau init must succeed");

    let resolved = ResolvedConfig::load(&cfg_path).unwrap();
    let prof = &resolved.raw.profiles["default"];
    assert_eq!(
        prof.permissions.as_ref().and_then(|p| p.mode),
        Some(AgyPermissionMode::Orchestrator)
    );
    assert_eq!(
        prof.permissions.as_ref().and_then(|p| p.worker_mode),
        Some(AgyPermissionMode::Trusted)
    );
    assert!(!summary.synced_workspace_docs.is_empty());

    // Immediately running sync_all_workspace_docs after tau init must be a 100% zero-write no-op
    let post_init_sync = sync_all_workspace_docs(&resolved, None, false);
    assert_eq!(post_init_sync.created_count(), 0);
    assert_eq!(post_init_sync.updated_count(), 0);
    assert!(post_init_sync
        .entries
        .iter()
        .any(|e| e.status == DocFileStatus::Unchanged));
}
