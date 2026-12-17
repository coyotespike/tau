//! `tau` CLI entrypoint: `init`, `run`, `check-config`, `usage`, `trigger`, `send`, `send-media`,
//! `watch`, `board`, `update`, `pause`, `resume`, `status`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, NaiveDate, Utc};
use chrono_tz::Tz;
use clap::{ArgAction, Parser, Subcommand};
use serde_json::json;
use tokio::sync::watch;
use tracing::{error, info, warn};

use tau::agy_perms::{collect_managed_plans, sync_all_managed_permissions};
use tau::backend::acp::AcpBackend;
use tau::backend::headless::HeadlessCliBackend;
use tau::backend::AgentBackend;
use tau::board::{BoardCard, BoardStore, CreateTaskInput};
use tau::config::{expand_tilde, expand_tilde_str, BackendKind, KanbanMode, ResolvedConfig};
use tau::db::Db;
use tau::http::{resolve_http_tokens, run_deferred_delivery_loop, serve_http, HttpState};
use tau::init::{run_init, InitOptions};
use tau::jobs::JobManager;
use tau::kanban::KanbanDispatcher;
use tau::session::ProfileRunner;
use tau::telegram::TelegramClient;
use tau::update::{run_update, UpdateOptions, UpdateStatus};
use tau::usage::{collect_usage_report, format_usage_telegram};
use tau::usage_card::render_usage_card_png;
use tau::watch::{render_watch_prompt, run_watch, validate_watch_path, WatchConfig};

#[derive(Debug, Parser)]
#[command(name = "tau", version, about = "Compliant Rust ACP control plane")]
struct Cli {
    /// Path to config.toml
    #[arg(short, long, default_value = "~/.config/tau/config.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Initialize ~/.config/tau/config.toml, secrets.env (chmod 600), and default workspace
    Init {
        /// Your numeric Telegram user ID (ask @userinfobot)
        #[arg(long)]
        telegram_user_id: Option<i64>,
        /// Starter workspace directory
        #[arg(long, default_value = "~/tau-workspaces/default")]
        workspace: PathBuf,
        /// Overwrite existing config/secrets/workspace files
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Start the tau daemon (Telegram surfaces + localhost HTTP API)
    Run,
    /// Validate config paths, workspaces, backends, and security constraints
    CheckConfig,
    /// Show live quota usage and active backend cooldowns
    Usage {
        /// Emit machine-readable UsageReport JSON
        #[arg(long, default_value_t = false)]
        json: bool,
        /// Render a 2x Retina PNG usage card and write it to PATH
        #[arg(long, value_name = "PATH")]
        png: Option<PathBuf>,
    },
    /// Trigger a profile via localhost HTTP `/trigger` (designed for OS timers + `--gate`)
    Trigger {
        #[arg(long)]
        profile: String,
        #[arg(long, default_value = "active_chat")]
        target: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "timer")]
        source: String,
        #[arg(long)]
        token_name: Option<String>,
        #[arg(long)]
        idempotency_key: Option<String>,
        /// Prefix for period-scoped idempotency key (requires `--idempotency-period`)
        #[arg(long)]
        idempotency_prefix: Option<String>,
        /// Idempotency period in hub timezone: daily | hourly | weekly
        #[arg(long)]
        idempotency_period: Option<String>,
        /// Optional inclusive expiry date (YYYY-MM-DD in hub timezone); exit 0 if past
        #[arg(long)]
        until: Option<String>,
        /// Optional deterministic gate shell command
        #[arg(long)]
        gate: Option<String>,
        /// Gate evaluation mode: exit-code | json-key-change | int-gt-zero
        #[arg(long, default_value = "exit-code")]
        gate_mode: String,
        /// Dot-separated JSON key path for `--gate-mode json-key-change`
        #[arg(long)]
        gate_json_key: Option<String>,
        /// Persistent gate state name in tau.sqlite for `--gate-mode json-key-change`
        #[arg(long)]
        gate_state: Option<String>,
        /// Block until the triggered turn finishes and print its response JSON
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(
            long,
            default_value_t = true,
            default_missing_value = "true",
            num_args = 0..=1,
            action = ArgAction::Set
        )]
        respect_quiet_hours: bool,
        #[arg(
            long,
            default_value_t = true,
            default_missing_value = "true",
            num_args = 0..=1,
            action = ArgAction::Set
        )]
        suppress_no_reply: bool,
        #[arg(long, default_value_t = false)]
        allow_fresh: bool,
    },
    /// Delegate a task to a detached background worker via localhost HTTP `/delegate`
    Delegate {
        #[arg(long)]
        profile: String,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long)]
        chat_id: Option<i64>,
        #[arg(
            long,
            default_value_t = true,
            default_missing_value = "true",
            num_args = 0..=1,
            action = ArgAction::Set
        )]
        notify: bool,
        /// Poll `/jobs/{job_id}` until the background job finishes
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(long)]
        token_name: Option<String>,
        /// Optional env var name holding the Bearer token directly
        #[arg(long)]
        token_env: Option<String>,
    },
    /// Send a direct Telegram text notification via localhost HTTP `/send-message`
    Send {
        #[arg(long)]
        profile: String,
        #[arg(long)]
        text: String,
        #[arg(long)]
        chat_id: Option<i64>,
        #[arg(
            long,
            default_value_t = true,
            default_missing_value = "true",
            num_args = 0..=1,
            action = ArgAction::Set
        )]
        respect_quiet_hours: bool,
        #[arg(long)]
        idempotency_key: Option<String>,
        #[arg(long)]
        token_name: Option<String>,
    },
    /// Send a photo or document via localhost HTTP `/send-media`
    SendMedia {
        #[arg(long)]
        profile: String,
        /// Media kind: photo | document
        #[arg(long)]
        kind: String,
        #[arg(long)]
        path: PathBuf,
        #[arg(long)]
        caption: Option<String>,
        #[arg(long)]
        chat_id: Option<i64>,
        #[arg(long)]
        token_name: Option<String>,
    },
    /// Tail a log file and trigger a profile on matching lines via localhost HTTP `/trigger`
    Watch {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        pattern: String,
        #[arg(long, default_value_t = false)]
        ignore_case: bool,
        #[arg(long, default_value_t = false)]
        from_start: bool,
        #[arg(long, default_value_t = 500)]
        poll_interval_ms: u64,
        #[arg(long)]
        profile: String,
        #[arg(long, default_value = "isolated")]
        target: String,
        #[arg(long, default_value = "New matched log event:\n{{line}}")]
        prompt_template: String,
        #[arg(long, default_value = "watch")]
        source: String,
        #[arg(long, default_value_t = false)]
        no_fence: bool,
        #[arg(long)]
        token_name: Option<String>,
    },
    /// Manage the native embedded SQLite Stigmergy Kanban board
    Board {
        /// Override path to board SQLite database
        #[arg(long)]
        db: Option<PathBuf>,

        #[command(subcommand)]
        action: BoardAction,
    },
    /// Self-update tau from GitHub Releases, local source, or a prebuilt binary (with atomic swap & rollback)
    Update {
        /// GitHub repository (owner/repo) for Releases
        #[arg(long)]
        repo: Option<String>,
        /// Specific release tag to install (defaults to latest release)
        #[arg(long)]
        version: Option<String>,
        /// Build and install from a local tau source directory
        #[arg(long)]
        from_source: Option<PathBuf>,
        /// Install from a local prebuilt binary path
        #[arg(long)]
        from_binary: Option<PathBuf>,
        /// Expected SHA-256 hex digest (optional for --from-binary)
        #[arg(long)]
        sha256: Option<String>,
        /// Destination binary path (defaults to current executable)
        #[arg(long)]
        install_path: Option<PathBuf>,
        /// Override release target triple (e.g. aarch64-apple-darwin, aarch64-unknown-linux-gnu)
        #[arg(long)]
        target: Option<String>,
        /// Check for updates without installing or restarting
        #[arg(long, default_value_t = false)]
        check: bool,
        /// Force reinstall even if already at the target version
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Skip restarting the background LaunchAgent / systemd user service
        #[arg(long, default_value_t = false)]
        no_restart: bool,
        /// Spawn a detached background restart after a 2s delay (safe when invoked by an agent inside tau)
        #[arg(long, default_value_t = false)]
        detach_restart: bool,
        /// Override service name (macOS LaunchAgent label or Linux systemd --user unit)
        #[arg(long)]
        service: Option<String>,
        /// macOS codesign identity (e.g. tau-local) to preserve TCC/Local Network grants across updates
        #[arg(long)]
        codesign_identity: Option<String>,
        /// Skip running `<new-binary> --config <path> check-config` before swapping
        #[arg(long, default_value_t = false)]
        skip_config_check: bool,
    },
    /// Pause background dispatch in tau.sqlite
    Pause,
    /// Resume background dispatch in tau.sqlite
    Resume,
    /// Print hub status from tau.sqlite
    Status,
}

#[derive(Debug, Subcommand)]
enum BoardAction {
    /// Create a new task card
    Create {
        #[arg(long)]
        title: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long, default_value = "")]
        notes: String,
        #[arg(long, default_value = "")]
        assignee: String,
        #[arg(long, default_value = "normal")]
        priority: String,
        #[arg(long)]
        origin: Option<String>,
        #[arg(long = "label")]
        labels: Vec<String>,
        #[arg(long = "parent")]
        parents: Vec<String>,
        /// Schedule card for a future time (RFC3339, Unix seconds, or YYYY-MM-DD)
        #[arg(long)]
        schedule: Option<String>,
        /// Optional deadline (RFC3339, Unix seconds, or YYYY-MM-DD)
        #[arg(long)]
        deadline: Option<String>,
        #[arg(long)]
        idempotency_key: Option<String>,
        #[arg(long)]
        status: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List task cards with optional status/assignee/label filters
    List {
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        assignee: Option<String>,
        #[arg(long)]
        label: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long, default_value_t = false)]
        exit_nonzero_if_empty: bool,
    },
    /// Show full details of a task card
    Show {
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Atomically claim a ready card with a lease
    Claim {
        id: String,
        #[arg(long)]
        worker: String,
        #[arg(long, default_value_t = 1800)]
        lease_secs: u64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Mark a card done (enforces require-proof and promotes unblocked children)
    Complete {
        id: String,
        #[arg(long)]
        proof: Option<String>,
        #[arg(long)]
        summary: Option<String>,
        #[arg(long, default_value = "cli")]
        actor: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Append a comment to a card
    Comment {
        id: String,
        text: String,
        #[arg(long, default_value = "cli")]
        author: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Add or remove labels on a card
    Label {
        id: String,
        #[arg(long = "add")]
        add: Vec<String>,
        #[arg(long = "rm")]
        rm: Vec<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Reschedule a card to a new timestamp (RFC3339, Unix seconds, or YYYY-MM-DD)
    Redate {
        id: String,
        #[arg(long)]
        at: String,
        #[arg(long, default_value = "cli")]
        actor: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Move a blocked or triage card back to ready (or todo if parents unfinished)
    Unblock {
        id: String,
        #[arg(long, default_value = "cli")]
        actor: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Record an answer comment on a card and unblock it
    Answer {
        id: String,
        text: String,
        #[arg(long, default_value = "cli")]
        actor: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Quarantine an untrusted or suspicious card for owner approval
    Quarantine {
        id: String,
        #[arg(long)]
        reason: String,
        #[arg(long, default_value = "needs-approval")]
        label: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Release all running leases held by a worker prefix back to ready
    Release {
        #[arg(long)]
        worker: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Promote due scheduled cards to ready
    WakeDue {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Reap expired running leases
    ReapExpired {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print task counts grouped by status
    Stats {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Idempotently import cards from a legacy SQLite kanban DB
    ImportHermes {
        #[arg(long)]
        kanban_db: PathBuf,
        #[arg(long)]
        meta_db: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Commands::Init {
        telegram_user_id,
        workspace,
        force,
    } = cli.command
    {
        let summary = run_init(&InitOptions {
            config_path: cli.config,
            workspace_dir: workspace,
            telegram_user_id,
            force,
            gemini_dir: None,
        })?;

        println!("Initialized tau!\n");
        println!("Detected agent CLIs:");
        println!(
            "  agy:    {}",
            summary
                .detected_agy
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found (default template written)".to_string())
        );
        println!(
            "  claude: {}",
            summary
                .detected_claude
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".to_string())
        );
        println!(
            "  codex:  {}",
            summary
                .detected_codex
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".to_string())
        );
        println!("  primary_backend: {}\n", summary.primary_backend);

        println!("Created:");
        for p in &summary.created_files {
            println!("  {}", p.display());
        }
        if !summary.kept_files.is_empty() {
            println!("Kept existing (use --force to overwrite):");
            for p in &summary.kept_files {
                println!("  {}", p.display());
            }
        }
        if !summary.synced_agy_settings.is_empty() {
            println!("Synced managed agy permission profiles:");
            for p in &summary.synced_agy_settings {
                println!("  {}", p.display());
            }
        }

        println!("\nNext steps:");
        println!(
            "  1. Add your Telegram bot token (from @BotFather) to {}",
            summary.secrets_path.display()
        );
        if telegram_user_id.is_none() {
            println!(
                "  2. Set `allowed_telegram_user_ids` and `default_chat_id` in {}",
                summary.config_path.display()
            );
            println!("  3. Run: tau check-config && tau run");
        } else {
            println!("  2. Run: tau check-config && tau run");
        }
        return Ok(());
    }

    // Handle `tau board` before loading config so `--db <PATH>` works standalone.
    if let Commands::Board { db, action } = cli.command {
        let board_db_path = resolve_board_db_path(db, &cli.config)?;
        return run_board_command(&board_db_path, action);
    }

    // Handle `tau update` before strict config loading so updates work before `tau init` or during config migrations.
    if let Commands::Update {
        repo,
        version,
        from_source,
        from_binary,
        sha256,
        install_path,
        target,
        check,
        force,
        no_restart,
        detach_restart,
        service,
        codesign_identity,
        skip_config_check,
    } = cli.command
    {
        let opts = UpdateOptions {
            config_path: cli.config,
            repo,
            version,
            from_source,
            from_binary,
            sha256,
            install_path,
            target,
            check,
            force,
            no_restart,
            detach_restart,
            service,
            codesign_identity,
            skip_config_check,
        };
        let outcome = run_update(&opts).await?;
        match outcome.status {
            UpdateStatus::CheckUpdateAvailable => {
                println!(
                    "Update available: {} -> {} (source: {}{})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc,
                    outcome
                        .asset_name
                        .as_deref()
                        .map(|a| format!(", asset: {a}"))
                        .unwrap_or_default()
                );
            }
            UpdateStatus::CheckUpToDate | UpdateStatus::UpToDate => {
                println!(
                    "tau is already up to date ({} >= {}, source: {})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc
                );
            }
            UpdateStatus::Updated => {
                println!(
                    "Updated tau: {} -> {} (source: {})",
                    outcome.current_version,
                    outcome.target_version.as_deref().unwrap_or("unknown"),
                    outcome.source_desc
                );
                if let Some(ref path) = outcome.install_path {
                    println!("  installed: {}", path.display());
                }
                if let Some(ref backup) = outcome.backup_path {
                    println!("  backup:    {}", backup.display());
                }
                if let Some(ref digest) = outcome.sha256 {
                    println!("  sha256:    {digest}");
                }
                if let Some(ref svc) = outcome.service_action {
                    println!("  service:   {svc}");
                }
            }
        }
        return Ok(());
    }

    let cfg = ResolvedConfig::load(&cli.config)?;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(&cfg.raw.hub.log_level)),
        )
        .init();

    match cli.command {
        Commands::CheckConfig => {
            let enabled_profiles: Vec<&String> = cfg
                .raw
                .profiles
                .iter()
                .filter(|(_, p)| p.enabled)
                .map(|(k, _)| k)
                .collect();
            let kanban_mode = cfg
                .raw
                .kanban
                .as_ref()
                .map(|k| format!("{:?}", k.mode))
                .unwrap_or_else(|| "Off".to_string());
            let managed_plans = collect_managed_plans(&cfg, None, None)?;
            let agy_summary: Vec<String> = managed_plans
                .iter()
                .map(|p| {
                    format!(
                        "{}/{}:{:?}({})",
                        p.profile_name, p.backend_id, p.mode, p.cli_dir_name
                    )
                })
                .collect();
            println!(
                "OK: hub='{}' backends={} enabled_profiles={:?} agy_permissions={:?} kanban={} state_db={}",
                cfg.raw.hub.name,
                cfg.raw.backends.len(),
                enabled_profiles,
                agy_summary,
                kanban_mode,
                cfg.state_db_path.display()
            );
            Ok(())
        }
        Commands::Usage { json: as_json, png } => {
            let db = Db::open(&cfg.state_db_path)?;
            let report = collect_usage_report(&cfg, &db).await;
            if let Some(png_path) = png {
                let report_clone = report.clone();
                let bytes = tokio::task::spawn_blocking(move || render_usage_card_png(&report_clone))
                    .await
                    .context("usage card render task failed")??;
                if let Some(parent) = png_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                }
                tokio::fs::write(&png_path, &bytes)
                    .await
                    .with_context(|| format!("failed to write PNG to {}", png_path.display()))?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "Wrote usage card PNG ({} bytes) to {}",
                        bytes.len(),
                        png_path.display()
                    );
                }
            } else if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_usage_telegram(&report));
            }
            Ok(())
        }
        Commands::Trigger {
            profile,
            target,
            mut prompt,
            source,
            token_name,
            idempotency_key,
            idempotency_prefix,
            idempotency_period,
            until,
            gate,
            gate_mode,
            gate_json_key,
            gate_state,
            wait,
            respect_quiet_hours,
            suppress_no_reply,
            allow_fresh,
        } => {
            let tz = parse_hub_tz(&cfg.raw.hub.timezone)?;
            let now_utc = Utc::now();

            if let Some(ref until_raw) = until {
                if is_past_until_date(until_raw, tz, now_utc)? {
                    info!(until = %until_raw, "skipped trigger past --until date");
                    return Ok(());
                }
            }

            let effective_idempotency_key = match idempotency_key {
                Some(explicit) => Some(explicit),
                None => match (idempotency_prefix.as_deref(), idempotency_period.as_deref()) {
                    (Some(prefix), Some(period)) => {
                        Some(compute_period_idempotency_key(prefix, period, tz, now_utc)?)
                    }
                    (None, None) => None,
                    _ => bail!(
                        "--idempotency-prefix and --idempotency-period must be specified together"
                    ),
                },
            };

            let mut pending_gate_update: Option<(Db, String, String)> = None;
            if let Some(ref gate_cmd) = gate {
                if !gate_cmd.trim().is_empty() {
                    let out = StdCommand::new("/bin/sh")
                        .arg("-c")
                        .arg(gate_cmd)
                        .output()
                        .with_context(|| format!("failed executing gate command '{gate_cmd}'"))?;
                    let gate_stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();

                    match gate_mode.trim().to_ascii_lowercase().as_str() {
                        "exit-code" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (exit-code)"
                                );
                                return Ok(());
                            }
                        }
                        "int-gt-zero" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (int-gt-zero non-zero exit)"
                                );
                                return Ok(());
                            }
                            let parsed = gate_stdout.parse::<i64>().unwrap_or(0);
                            if parsed <= 0 {
                                info!(
                                    gate = %gate_cmd,
                                    value = parsed,
                                    "skipped trigger by gate command (int-gt-zero <= 0)"
                                );
                                return Ok(());
                            }
                        }
                        "json-key-change" => {
                            if !out.status.success() {
                                info!(
                                    gate = %gate_cmd,
                                    code = ?out.status.code(),
                                    "skipped trigger by gate command (json-key-change non-zero exit)"
                                );
                                return Ok(());
                            }
                            let state_name = gate_state
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .context("--gate-state is required for --gate-mode json-key-change")?
                                .to_string();

                            let extracted = match gate_json_key
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                Some(key_path) => {
                                    let val: serde_json::Value =
                                        serde_json::from_str(&gate_stdout).with_context(|| {
                                            "gate stdout is not valid JSON for --gate-mode json-key-change"
                                        })?;
                                    extract_json_dot_path(&val, key_path)?
                                }
                                None => gate_stdout.clone(),
                            };

                            let db = Db::open(&cfg.state_db_path)?;
                            let prev = db.get_gate_state(state_name.clone()).await?;
                            if prev.as_deref() == Some(extracted.as_str()) {
                                info!(
                                    gate_state = %state_name,
                                    "skipped trigger: gate value unchanged"
                                );
                                return Ok(());
                            }
                            pending_gate_update = Some((db, state_name, extracted));
                        }
                        other => {
                            bail!(
                                "invalid --gate-mode '{other}' (expected exit-code|json-key-change|int-gt-zero)"
                            );
                        }
                    }

                    if prompt.contains("{{gate_output}}") {
                        prompt = prompt.replace("{{gate_output}}", &gate_stdout);
                    }
                }
            }

            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &profile,
                Some(&target),
                !respect_quiet_hours,
            )?;

            let url = format!("http://{bind}/trigger");
            let body = json!({
                "profile": profile,
                "target": target,
                "prompt": prompt,
                "source": source,
                "idempotency_key": effective_idempotency_key,
                "respect_quiet_hours": respect_quiet_hours,
                "suppress_no_reply": suppress_no_reply,
                "allow_fresh": allow_fresh,
                "wait": wait,
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("trigger failed ({status}): {text}");
            }

            if let Some((db, state_name, val)) = pending_gate_update {
                db.set_gate_state(state_name, val).await?;
            }

            println!("{text}");
            Ok(())
        }
        Commands::Delegate {
            profile,
            prompt,
            workspace,
            backend,
            chat_id,
            notify,
            wait,
            token_name,
            token_env,
        } => {
            let (bind, secret) = if let Some(ref env_key) = token_env {
                let http_cfg = cfg
                    .raw
                    .http
                    .as_ref()
                    .filter(|h| h.enabled)
                    .context("http.enabled is false in config")?;
                let tok = cfg
                    .gateway_secrets
                    .get(env_key)
                    .cloned()
                    .or_else(|| std::env::var(env_key).ok())
                    .filter(|v| !v.is_empty())
                    .with_context(|| format!("missing token in env/secrets '{env_key}'"))?;
                (http_cfg.bind.clone(), tok)
            } else {
                resolve_delegate_token(&cfg, token_name.as_deref(), &profile)?
            };

            let workspace_str = match workspace {
                Some(ref p) if p.to_string_lossy().starts_with('~') => {
                    Some(expand_tilde(p)?.display().to_string())
                }
                Some(ref p) if p.is_relative() => Some(
                    std::env::current_dir()
                        .context("failed to read current working directory")?
                        .join(p)
                        .display()
                        .to_string(),
                ),
                Some(ref p) => Some(p.display().to_string()),
                None => None,
            };

            let client = reqwest::Client::new();
            let url = format!("http://{bind}/delegate");
            let body = json!({
                "profile": profile,
                "prompt": prompt,
                "workspace": workspace_str,
                "backend": backend,
                "chat_id": chat_id,
                "notify": notify,
            });
            let resp = client
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("delegate failed ({status}): {text}");
            }

            if !wait {
                println!("{text}");
                return Ok(());
            }

            let parsed: serde_json::Value = serde_json::from_str(&text)
                .with_context(|| format!("invalid JSON from /delegate: {text}"))?;
            let job_id = parsed
                .get("job_id")
                .and_then(|v| v.as_str())
                .context("missing job_id in /delegate response")?
                .to_string();

            let poll_url = format!("http://{bind}/jobs/{job_id}");
            loop {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let poll_resp = client
                    .get(&poll_url)
                    .header("Authorization", format!("Bearer {secret}"))
                    .send()
                    .await
                    .with_context(|| format!("failed GET to {poll_url}"))?;
                let poll_status = poll_resp.status();
                let poll_text = poll_resp.text().await.unwrap_or_default();
                if !poll_status.is_success() {
                    bail!("job poll failed ({poll_status}): {poll_text}");
                }
                let job_val: serde_json::Value = serde_json::from_str(&poll_text)
                    .with_context(|| format!("invalid JSON from /jobs/{job_id}: {poll_text}"))?;
                let st = job_val
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if matches!(st, "completed" | "failed" | "cancelled" | "timed_out") {
                    println!("{poll_text}");
                    return Ok(());
                }
            }
        }
        Commands::Send {
            profile,
            text,
            chat_id,
            respect_quiet_hours,
            idempotency_key,
            token_name,
        } => {
            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &profile,
                None,
                !respect_quiet_hours,
            )?;
            let url = format!("http://{bind}/send-message");
            let body = json!({
                "profile": profile,
                "text": text,
                "chat_id": chat_id,
                "respect_quiet_hours": respect_quiet_hours,
                "idempotency_key": idempotency_key,
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("send failed ({status}): {resp_text}");
            }
            println!("{resp_text}");
            Ok(())
        }
        Commands::SendMedia {
            profile,
            kind,
            path,
            caption,
            chat_id,
            token_name,
        } => {
            let norm_kind = kind.trim().to_ascii_lowercase();
            if norm_kind != "photo" && norm_kind != "document" {
                bail!("invalid --kind '{kind}' (expected photo|document)");
            }
            let path_str = if path.to_string_lossy().starts_with('~') {
                expand_tilde(&path)?.display().to_string()
            } else if path.is_relative() {
                std::env::current_dir()
                    .context("failed to read current working directory")?
                    .join(&path)
                    .display()
                    .to_string()
            } else {
                path.display().to_string()
            };

            let (bind, secret) =
                resolve_scoped_token(&cfg, token_name.as_deref(), &profile, None, false)?;
            let url = format!("http://{bind}/send-media");
            let body = json!({
                "profile": profile,
                "kind": norm_kind,
                "path": path_str,
                "caption": caption,
                "chat_id": chat_id,
            });
            let resp = reqwest::Client::new()
                .post(&url)
                .header("Authorization", format!("Bearer {secret}"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("failed POST to {url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("send-media failed ({status}): {resp_text}");
            }
            println!("{resp_text}");
            Ok(())
        }
        Commands::Watch {
            file,
            pattern,
            ignore_case,
            from_start,
            poll_interval_ms,
            profile,
            target,
            prompt_template,
            source,
            no_fence,
            token_name,
        } => {
            let expanded_file = expand_tilde(&file)?;
            let validated = validate_watch_path(&expanded_file, &cfg.forbidden_prefixes, &[])?;
            let (bind, secret) = resolve_scoped_token(
                &cfg,
                token_name.as_deref(),
                &profile,
                Some(&target),
                false,
            )?;

            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                let _ = shutdown_tx.send(true);
            });

            let client = reqwest::Client::new();
            let url = format!("http://{bind}/trigger");
            let auth_header = format!("Bearer {secret}");
            let fence_untrusted = !no_fence;

            let watch_cfg = WatchConfig {
                file: validated,
                pattern,
                ignore_case,
                from_start,
                poll_interval_ms,
                max_line_bytes: 32_768,
                fence_untrusted,
            };

            run_watch(watch_cfg, shutdown_rx, move |line| {
                let client = client.clone();
                let url = url.clone();
                let auth_header = auth_header.clone();
                let profile = profile.clone();
                let target = target.clone();
                let source = source.clone();
                let prompt = render_watch_prompt(&prompt_template, &line, fence_untrusted);
                async move {
                    let body = json!({
                        "profile": profile,
                        "target": target,
                        "prompt": prompt,
                        "source": source,
                        "respect_quiet_hours": true,
                        "suppress_no_reply": true,
                        "allow_fresh": true,
                    });
                    match client
                        .post(&url)
                        .header("Authorization", &auth_header)
                        .json(&body)
                        .send()
                        .await
                    {
                        Ok(resp) => {
                            let st = resp.status();
                            let resp_text = resp.text().await.unwrap_or_default();
                            if st.is_success() {
                                info!(status = %st, "watch trigger dispatched");
                            } else {
                                warn!(status = %st, body = %resp_text, "watch trigger rejected");
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "failed posting watch trigger");
                        }
                    }
                }
            })
            .await
        }
        Commands::Pause => {
            let db = Db::open(&cfg.state_db_path)?;
            db.set_paused(true).await?;
            println!("tau paused ({})", cfg.state_db_path.display());
            Ok(())
        }
        Commands::Resume => {
            let db = Db::open(&cfg.state_db_path)?;
            db.set_paused(false).await?;
            println!("tau resumed ({})", cfg.state_db_path.display());
            Ok(())
        }
        Commands::Status => {
            let db = Db::open(&cfg.state_db_path)?;
            let paused = db.is_paused().await?;
            let cooldowns = db.list_active_cooldowns().await?;
            println!(
                "hub={} paused={} cooldowns={} db={}",
                cfg.raw.hub.name,
                paused,
                cooldowns.len(),
                cfg.state_db_path.display()
            );
            Ok(())
        }
        Commands::Init { .. } | Commands::Board { .. } | Commands::Update { .. } => unreachable!(),
        Commands::Run => run_daemon(Arc::new(cfg)).await,
    }
}

fn resolve_scoped_token(
    cfg: &ResolvedConfig,
    token_name: Option<&str>,
    profile: &str,
    target: Option<&str>,
    needs_quiet_override: bool,
) -> Result<(String, String)> {
    let http_cfg = cfg
        .raw
        .http
        .as_ref()
        .filter(|h| h.enabled)
        .context("http.enabled is false in config")?;
    let tokens = resolve_http_tokens(cfg);
    let found = if let Some(want) = token_name {
        tokens.iter().find(|(t, _)| t.name == want)
    } else {
        tokens
            .iter()
            .find(|(t, _)| {
                t.profiles.iter().any(|p| p == profile)
                    && target
                        .map(|tgt| t.targets.iter().any(|allowed| allowed == tgt))
                        .unwrap_or(true)
                    && (!needs_quiet_override || t.allow_quiet_hours_override)
            })
            .or_else(|| {
                tokens.iter().find(|(t, _)| {
                    t.profiles.iter().any(|p| p == profile)
                        && target
                            .map(|tgt| t.targets.iter().any(|allowed| allowed == tgt))
                            .unwrap_or(true)
                })
            })
    };
    let (_, secret) = found.context("no matching scoped HTTP token found in config/secrets.env")?;
    Ok((http_cfg.bind.clone(), secret.clone()))
}

fn resolve_delegate_token(
    cfg: &ResolvedConfig,
    token_name: Option<&str>,
    profile: &str,
) -> Result<(String, String)> {
    let http_cfg = cfg
        .raw
        .http
        .as_ref()
        .filter(|h| h.enabled)
        .context("http.enabled is false in config")?;
    let tokens = resolve_http_tokens(cfg);
    let found = if let Some(want) = token_name {
        tokens.iter().find(|(t, _)| t.name == want)
    } else {
        tokens.iter().find(|(t, _)| {
            t.profiles.iter().any(|p| p == profile)
                && t.targets
                    .iter()
                    .any(|allowed| allowed == "delegate" || allowed == "isolated")
        })
    };
    let (_, secret) = found.context(
        "no matching scoped HTTP token for delegate/isolated target found in config/secrets.env",
    )?;
    Ok((http_cfg.bind.clone(), secret.clone()))
}

fn parse_hub_tz(tz_name: &str) -> Result<Tz> {
    tz_name
        .trim()
        .parse::<Tz>()
        .map_err(|_| anyhow::anyhow!("invalid hub.timezone '{tz_name}'"))
}

fn is_past_until_date(until_raw: &str, tz: Tz, now_utc: DateTime<Utc>) -> Result<bool> {
    let until_date = NaiveDate::parse_from_str(until_raw.trim(), "%Y-%m-%d")
        .with_context(|| format!("invalid --until date '{until_raw}' (expected YYYY-MM-DD)"))?;
    let today = now_utc.with_timezone(&tz).date_naive();
    Ok(today > until_date)
}

fn compute_period_idempotency_key(
    prefix: &str,
    period: &str,
    tz: Tz,
    now_utc: DateTime<Utc>,
) -> Result<String> {
    let local = now_utc.with_timezone(&tz);
    let suffix = match period.trim().to_ascii_lowercase().as_str() {
        "daily" => local.format("%Y-%m-%d").to_string(),
        "hourly" => local.format("%Y-%m-%d-%H").to_string(),
        "weekly" => local.format("%G-W%V").to_string(),
        other => bail!("invalid --idempotency-period '{other}' (expected daily|hourly|weekly)"),
    };
    Ok(format!("{}:{suffix}", prefix.trim()))
}

fn extract_json_dot_path(val: &serde_json::Value, key_path: &str) -> Result<String> {
    let mut cur = val;
    for seg in key_path.split('.') {
        if seg.is_empty() {
            bail!("invalid empty segment in --gate-json-key '{key_path}'");
        }
        cur = match cur {
            serde_json::Value::Object(map) => map
                .get(seg)
                .with_context(|| format!("JSON key segment '{seg}' not found in '{key_path}'"))?,
            serde_json::Value::Array(arr) => {
                let idx: usize = seg.parse().with_context(|| {
                    format!("expected array index for segment '{seg}' in '{key_path}'")
                })?;
                arr.get(idx)
                    .with_context(|| format!("array index {idx} out of bounds in '{key_path}'"))?
            }
            _ => bail!(
                "cannot traverse segment '{seg}' on non-container JSON value in '{key_path}'"
            ),
        };
    }
    Ok(match cur {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    })
}

fn parse_timestamp_arg(raw: &str) -> Result<i64> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("timestamp must not be empty");
    }
    if let Ok(unix_secs) = s.parse::<i64>() {
        return Ok(unix_secs);
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(dt.timestamp());
    }
    if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let dt = date
            .and_hms_opt(0, 0, 0)
            .context("failed to construct midnight UTC timestamp")?;
        return Ok(dt.and_utc().timestamp());
    }
    bail!("invalid timestamp '{raw}' (expected Unix seconds, RFC3339, or YYYY-MM-DD)")
}

fn resolve_board_db_path(explicit_db: Option<PathBuf>, config_path: &Path) -> Result<PathBuf> {
    if let Some(p) = explicit_db {
        return expand_tilde(&p);
    }
    if let Ok(cfg) = ResolvedConfig::load(config_path) {
        if let Some(board_db) = cfg.raw.kanban.as_ref().and_then(|k| k.board_db.as_deref()) {
            return expand_tilde_str(board_db);
        }
    }
    expand_tilde_str("~/.local/state/tau/board.sqlite")
}

fn run_board_command(board_db_path: &Path, action: BoardAction) -> Result<()> {
    let store = BoardStore::open(board_db_path)?;

    match action {
        BoardAction::Create {
            title,
            id,
            notes,
            assignee,
            priority,
            origin,
            labels,
            parents,
            schedule,
            deadline,
            idempotency_key,
            status,
            json: as_json,
        } => {
            let scheduled_at = match schedule.as_deref() {
                Some(raw) => Some(parse_timestamp_arg(raw)?),
                None => None,
            };
            let deadline_at = match deadline.as_deref() {
                Some(raw) => Some(parse_timestamp_arg(raw)?),
                None => None,
            };
            let card = store.create(CreateTaskInput {
                id,
                title,
                notes,
                status,
                assignee,
                priority: Some(priority),
                origin,
                idempotency_key,
                scheduled_at,
                deadline_at,
                max_retries: None,
                created_by_card_id: None,
                labels,
                parent_ids: parents,
                actor: Some("cli".to_string()),
            })?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::List {
            status,
            assignee,
            label,
            json: as_json,
            exit_nonzero_if_empty,
        } => {
            let cards = store.list(status.as_deref(), assignee.as_deref(), label.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&cards)?);
            } else if cards.is_empty() {
                println!("(no cards)");
            } else {
                for card in &cards {
                    print_card_brief(card);
                }
            }
            if exit_nonzero_if_empty && cards.is_empty() {
                std::process::exit(1);
            }
            Ok(())
        }
        BoardAction::Show { id, json: as_json } => {
            let card = store.show(&id)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_detail(&card);
            }
            Ok(())
        }
        BoardAction::Claim {
            id,
            worker,
            lease_secs,
            json: as_json,
        } => {
            let claimed = store.claim(&id, &worker, lease_secs)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "worker": worker,
                        "claimed": claimed,
                    }))?
                );
            } else if claimed {
                println!("claimed {id} for {worker} (lease {lease_secs}s)");
            } else {
                println!("not claimed: {id}");
            }
            Ok(())
        }
        BoardAction::Complete {
            id,
            proof,
            summary,
            actor,
            json: as_json,
        } => {
            let card = store.complete(&id, proof.as_deref(), summary.as_deref(), &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Comment {
            id,
            text,
            author,
            json: as_json,
        } => {
            store.comment(&id, &author, &text)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "id": id,
                        "author": author,
                    }))?
                );
            } else {
                println!("commented on {id}");
            }
            Ok(())
        }
        BoardAction::Label {
            id,
            add,
            rm,
            json: as_json,
        } => {
            if add.is_empty() && rm.is_empty() {
                bail!("specify at least one --add or --rm label");
            }
            for lbl in &add {
                store.add_label(&id, lbl)?;
            }
            for lbl in &rm {
                store.remove_label(&id, lbl)?;
            }
            let card = store.show(&id)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                println!("{}: labels={:?}", card.id, card.labels);
            }
            Ok(())
        }
        BoardAction::Redate {
            id,
            at,
            actor,
            json: as_json,
        } => {
            let ts = parse_timestamp_arg(&at)?;
            let card = store.redate(&id, ts, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Unblock {
            id,
            actor,
            json: as_json,
        } => {
            let card = store.unblock(&id, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Answer {
            id,
            text,
            actor,
            json: as_json,
        } => {
            let card = store.answer(&id, &text, &actor)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&card)?);
            } else {
                print_card_brief(&card);
            }
            Ok(())
        }
        BoardAction::Quarantine {
            id,
            reason,
            label,
            json: as_json,
        } => {
            store.quarantine(&id, &reason, &label)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "id": id,
                        "label": label,
                    }))?
                );
            } else {
                println!("quarantined {id} ({label})");
            }
            Ok(())
        }
        BoardAction::Release {
            worker,
            json: as_json,
        } => {
            let released = store.release_for_worker(&worker)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "worker": worker,
                        "released": released,
                    }))?
                );
            } else {
                println!("released {released} card(s) for {worker}");
            }
            Ok(())
        }
        BoardAction::WakeDue {
            limit,
            json: as_json,
        } => {
            let woken = store.wake_due(limit)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json!({ "woken": woken }))?);
            } else {
                println!("woken {woken} scheduled card(s)");
            }
            Ok(())
        }
        BoardAction::ReapExpired { json: as_json } => {
            let reaped = store.reap_expired(None)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "reaped": reaped }))?
                );
            } else {
                println!("reaped {reaped} expired lease(s)");
            }
            Ok(())
        }
        BoardAction::Stats { json: as_json } => {
            let stats = store.stats()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!("total={}", stats.total);
                for (status, count) in &stats.by_status {
                    println!("  {status}: {count}");
                }
            }
            Ok(())
        }
        BoardAction::ImportHermes {
            kanban_db,
            meta_db,
            json: as_json,
        } => {
            let kanban_expanded = expand_tilde(&kanban_db)?;
            let meta_expanded = match meta_db {
                Some(p) => Some(expand_tilde(&p)?),
                None => None,
            };
            let report = store.import_legacy_hermes(&kanban_expanded, meta_expanded.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "imported tasks={} skipped={} labels={} comments={} proofs={} links={}",
                    report.tasks_imported,
                    report.tasks_skipped,
                    report.labels_imported,
                    report.comments_imported,
                    report.proofs_imported,
                    report.links_imported,
                );
            }
            Ok(())
        }
    }
}

fn print_card_brief(card: &BoardCard) {
    let assignee = if card.assignee.is_empty() {
        "-"
    } else {
        card.assignee.as_str()
    };
    println!(
        "{}\t[{}]\t({})\t{}\t{}",
        card.id, card.status, card.priority, assignee, card.title
    );
}

fn print_card_detail(card: &BoardCard) {
    println!("ID:       {}", card.id);
    println!("Title:    {}", card.title);
    println!("Status:   {}", card.status);
    println!("Priority: {}", card.priority);
    if !card.assignee.is_empty() {
        println!("Assignee: {}", card.assignee);
    }
    if let Some(ref origin) = card.origin {
        println!("Origin:   {origin}");
    }
    if !card.labels.is_empty() {
        println!("Labels:   {}", card.labels.join(", "));
    }
    if !card.parent_ids.is_empty() {
        println!("Parents:  {}", card.parent_ids.join(", "));
    }
    if !card.child_ids.is_empty() {
        println!("Children: {}", card.child_ids.join(", "));
    }
    if let Some(ts) = card.scheduled_at {
        println!("Schedule: {ts}");
    }
    if let Some(ts) = card.deadline_at {
        println!("Deadline: {ts}");
    }
    if !card.notes.trim().is_empty() {
        println!("\nNotes:\n{}", card.notes.trim());
    }
    if !card.proofs.is_empty() {
        println!("\nProofs:");
        for p in &card.proofs {
            println!("  - {p}");
        }
    }
    if !card.comments.is_empty() {
        println!("\nComments:");
        for c in &card.comments {
            println!("  - {c}");
        }
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = sigterm.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

async fn run_daemon(cfg: Arc<ResolvedConfig>) -> Result<()> {
    let db = Db::open(&cfg.state_db_path)?;

    // Sync isolated managed `agy` permission profiles BEFORE spawning any ACP child processes.
    sync_all_managed_permissions(&cfg, None)
        .context("failed to synchronize managed agy permission profiles on startup")?;

    // Build all configured backends (ACP + HeadlessCli)
    let mut backend_map: HashMap<String, Arc<dyn AgentBackend>> = HashMap::new();
    for (id, bcfg) in &cfg.raw.backends {
        match bcfg.kind {
            BackendKind::Acp => {
                backend_map.insert(
                    id.clone(),
                    Arc::new(AcpBackend::new(
                        id.clone(),
                        bcfg.clone(),
                        cfg.raw.hub.max_warm_processes,
                    )),
                );
            }
            BackendKind::HeadlessCli => {
                backend_map.insert(
                    id.clone(),
                    Arc::new(HeadlessCliBackend::new(id.clone(), bcfg.clone())),
                );
            }
        }
    }
    let backends = Arc::new(backend_map);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // Idle ACP process reaper task
    let reaper_backends = Arc::clone(&backends);
    let idle_ttl = cfg.raw.hub.process_idle_ttl_secs;
    let mut reaper_rx = shutdown_rx.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = reaper_rx.changed() => break,
                _ = tokio::time::sleep(Duration::from_secs(60)) => {
                    for b in reaper_backends.values() {
                        b.reap_idle(idle_ttl).await;
                    }
                }
            }
        }
    });

    // Hub-wide bounded detached background worker pool shared by all profiles
    let job_manager = Arc::new(JobManager::new(
        db.clone(),
        cfg.raw.hub.max_background_workers,
    ));

    // Build runners for all enabled profiles (Telegram-interactive + headless webhook/Kanban profiles)
    let mut runners_map: HashMap<String, Arc<ProfileRunner>> = HashMap::new();
    let mut handles = Vec::new();
    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        let tg = if pcfg.telegram.is_some() {
            let token = cfg.telegram_token(name)?;
            Some(Arc::new(TelegramClient::new(name.clone(), token)?))
        } else {
            None
        };
        let has_telegram = tg.is_some();
        let runner = ProfileRunner::new_with_jobs(
            name.clone(),
            pcfg.clone(),
            Arc::clone(&cfg),
            db.clone(),
            Arc::clone(&backends),
            tg,
            Arc::clone(&job_manager),
        );
        runners_map.insert(name.clone(), Arc::clone(&runner));
        if has_telegram {
            let rx = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                if let Err(err) = runner.run_polling_loop(rx).await {
                    error!(error = %err, "profile runner exited with error");
                }
            }));
        } else {
            info!(profile = %name, run_as_user = ?pcfg.run_as_user, "headless profile active (HTTP trigger / Kanban only)");
        }
    }

    if runners_map.is_empty() {
        bail!("no enabled profiles found in config");
    }

    let runners = Arc::new(runners_map);

    // Phase 4 Kanban dispatcher (native BoardStore or external board CLI; off by default)
    if let Some(ref kb_cfg) = cfg.raw.kanban {
        if kb_cfg.mode != KanbanMode::Off {
            let dispatcher = Arc::new(KanbanDispatcher::new(
                kb_cfg.clone(),
                db.clone(),
                Arc::clone(&runners),
            )?);
            let rx = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                dispatcher.run_loop(rx).await;
            }));
        }
    }

    // Deferred quiet-hours notification delivery task
    tokio::spawn(run_deferred_delivery_loop(
        db.clone(),
        Arc::clone(&runners),
        shutdown_rx.clone(),
    ));

    // Localhost HTTP `/trigger`, `/send-message`, `/send-media`, `/usage`, and `/health` API
    if let Some(ref http_cfg) = cfg.raw.http {
        if http_cfg.enabled {
            let scoped_tokens = resolve_http_tokens(&cfg);
            let state = HttpState {
                config: Arc::clone(&cfg),
                db: db.clone(),
                runners: Arc::clone(&runners),
                allowed_hosts: http_cfg.allowed_hosts.clone(),
                scoped_tokens,
            };
            let bind = http_cfg.bind.clone();
            let max_body = http_cfg.max_body_bytes;
            let rx = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                if let Err(err) = serve_http(state, &bind, max_body, rx).await {
                    error!(error = %err, "HTTP server exited with error");
                }
            }));
        }
    }

    info!(hub = %cfg.raw.hub.name, profiles = runners.len(), "tau daemon running");

    wait_for_shutdown_signal().await;

    info!("shutting down tau...");
    let _ = shutdown_tx.send(true);
    for h in handles {
        let _ = h.await;
    }
    for b in backends.values() {
        b.shutdown().await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_timestamp_arg_accepts_unix_rfc3339_and_date() {
        assert_eq!(parse_timestamp_arg("1797446400").unwrap(), 1_797_446_400);
        assert_eq!(
            parse_timestamp_arg("2026-12-16T00:00:00Z").unwrap(),
            1_797_379_200
        );
        assert_eq!(parse_timestamp_arg("2026-12-16").unwrap(), 1_797_379_200);
        assert!(parse_timestamp_arg("not-a-date").is_err());
    }

    #[test]
    fn extract_json_dot_path_traverses_objects_and_arrays() {
        let val = json!({
            "release": {
                "tag": "v1.2.3",
                "count": 42,
                "items": ["alpha", "beta"]
            }
        });
        assert_eq!(extract_json_dot_path(&val, "release.tag").unwrap(), "v1.2.3");
        assert_eq!(extract_json_dot_path(&val, "release.count").unwrap(), "42");
        assert_eq!(extract_json_dot_path(&val, "release.items.1").unwrap(), "beta");
        assert!(extract_json_dot_path(&val, "release.missing").is_err());
    }

    #[test]
    fn idempotency_period_and_until_respect_timezone() {
        let tz: Tz = "America/Chicago".parse().unwrap();
        // 2026-12-16T03:30:00Z is 2026-12-15 21:30 CST in America/Chicago.
        let dt = DateTime::parse_from_rfc3339("2026-12-16T03:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(
            compute_period_idempotency_key("digest", "daily", tz, dt).unwrap(),
            "digest:2026-12-15"
        );
        assert_eq!(
            compute_period_idempotency_key("digest", "hourly", tz, dt).unwrap(),
            "digest:2026-12-15-21"
        );
        assert_eq!(
            compute_period_idempotency_key("digest", "weekly", tz, dt).unwrap(),
            "digest:2026-W51"
        );
        assert!(!is_past_until_date("2026-12-15", tz, dt).unwrap());
        assert!(is_past_until_date("2026-12-14", tz, dt).unwrap());
    }

    #[test]
    fn cli_parses_update_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "--config",
            "/tmp/custom.toml",
            "update",
            "--repo",
            "owner/tau",
            "--version",
            "v0.2.0",
            "--target",
            "aarch64-apple-darwin",
            "--install-path",
            "/tmp/tau-bin",
            "--check",
            "--force",
            "--no-restart",
            "--detach-restart",
            "--service",
            "com.example.tau",
            "--codesign-identity",
            "tau-local",
            "--skip-config-check",
        ])
        .unwrap();

        assert_eq!(cli.config, PathBuf::from("/tmp/custom.toml"));
        match cli.command {
            Commands::Update {
                repo,
                version,
                target,
                install_path,
                check,
                force,
                no_restart,
                detach_restart,
                service,
                codesign_identity,
                skip_config_check,
                ..
            } => {
                assert_eq!(repo.as_deref(), Some("owner/tau"));
                assert_eq!(version.as_deref(), Some("v0.2.0"));
                assert_eq!(target.as_deref(), Some("aarch64-apple-darwin"));
                assert_eq!(install_path, Some(PathBuf::from("/tmp/tau-bin")));
                assert!(check);
                assert!(force);
                assert!(no_restart);
                assert!(detach_restart);
                assert_eq!(service.as_deref(), Some("com.example.tau"));
                assert_eq!(codesign_identity.as_deref(), Some("tau-local"));
                assert!(skip_config_check);
            }
            other => panic!("expected Update subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_delegate_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "tau",
            "delegate",
            "--profile",
            "default",
            "--prompt",
            "run full test suite",
            "--workspace",
            "/tmp/ws",
            "--backend",
            "agy_default",
            "--notify",
            "false",
            "--wait",
            "--token-env",
            "TAU_TOKEN",
        ])
        .unwrap();

        match cli.command {
            Commands::Delegate {
                profile,
                prompt,
                workspace,
                backend,
                notify,
                wait,
                token_env,
                ..
            } => {
                assert_eq!(profile, "default");
                assert_eq!(prompt, "run full test suite");
                assert_eq!(workspace, Some(PathBuf::from("/tmp/ws")));
                assert_eq!(backend.as_deref(), Some("agy_default"));
                assert!(!notify);
                assert!(wait);
                assert_eq!(token_env.as_deref(), Some("TAU_TOKEN"));
            }
            other => panic!("expected Delegate subcommand, got {other:?}"),
        }
    }
}
