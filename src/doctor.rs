//! Read-only operator diagnostics (`tau doctor`) and native turn telemetry aggregation (`tau insights`).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};

use crate::builtin_skills::{
    audit_builtin_skills, check_shorts_prereqs, venv_setup_command, BuiltinSkillProfileAudit,
    ShortsPrereqStatus,
};
use crate::config::{
    check_workspace_not_forbidden, expand_tilde, expand_tilde_str, ResolvedConfig,
};
use crate::db::{unix_now, Db, TurnMetricRow};
use crate::memory::{inspect_workspace_budgets, resolve_optional_board_db};
use crate::workspace_docs::{audit_workspace_docs, ManagedBlockAuditStatus};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorReport {
    pub ok: bool,
    pub pass: usize,
    pub warn: usize,
    pub fail: usize,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    pub fn from_checks(checks: Vec<DoctorCheck>) -> Self {
        let mut pass = 0;
        let mut warn = 0;
        let mut fail = 0;
        for c in &checks {
            match c.status {
                CheckStatus::Pass => pass += 1,
                CheckStatus::Warn => warn += 1,
                CheckStatus::Fail => fail += 1,
            }
        }
        Self {
            ok: fail == 0,
            pass,
            warn,
            fail,
            checks,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackendInsight {
    pub turns: usize,
    pub ok: usize,
    pub errors: usize,
    pub timeouts: usize,
    pub cancelled: usize,
    pub rate_limited: usize,
    pub cooldown_hits: usize,
    pub median_duration_ms: u64,
    pub p95_duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InsightsReport {
    pub days: u32,
    pub total_turns: usize,
    pub ok_turns: usize,
    pub error_turns: usize,
    pub timeout_turns: usize,
    pub cancelled_turns: usize,
    pub rate_limited_turns: usize,
    pub success_rate_pct: f64,
    pub error_rate_pct: f64,
    pub timeout_rate_pct: f64,
    pub median_duration_ms: u64,
    pub p95_duration_ms: u64,
    pub cooldown_hits: usize,
    pub by_backend: BTreeMap<String, BackendInsight>,
    pub by_profile: BTreeMap<String, usize>,
    pub by_origin: BTreeMap<String, usize>,
}

/// Run the full read-only `tau doctor` audit against `config_path`.
pub async fn run_doctor(config_path: &Path) -> DoctorReport {
    let mut checks = Vec::new();

    // 1. config.toml parse & validation
    let expanded_cfg = match expand_tilde(config_path) {
        Ok(p) => p,
        Err(err) => {
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Fail,
                detail: format!("failed to expand config path: {err}"),
            });
            return DoctorReport::from_checks(checks);
        }
    };

    let cfg = match ResolvedConfig::load(&expanded_cfg) {
        Ok(c) => {
            let enabled_count = c.raw.profiles.values().filter(|p| p.enabled).count();
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Pass,
                detail: format!(
                    "valid ({}, hub='{}', backends={}, enabled_profiles={})",
                    expanded_cfg.display(),
                    c.raw.hub.name,
                    c.raw.backends.len(),
                    enabled_count
                ),
            });
            c
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "config".to_string(),
                status: CheckStatus::Fail,
                detail: format!("{}: {err:#}", expanded_cfg.display()),
            });
            return DoctorReport::from_checks(checks);
        }
    };

    // 2. secrets.env exists & Unix mode 0600
    checks.push(check_secrets_file(&cfg));

    // 3. Workspace symlinks (GEMINI.md/CLAUDE.md -> AGENTS.md) & forbidden-prefix check
    checks.push(check_workspaces(&cfg));

    // 3b. Managed workspace instruction blocks (GEMINI.md / CLAUDE.md) version & capability freshness
    checks.push(check_workspace_docs(&cfg));

    // 3c. Built-in Tau skills (short-brief-video) sync state & uv/ffmpeg/.venv readiness
    checks.push(check_builtin_skills(&cfg));

    // 4. Vendor CLI binaries reachable (agy, claude, codex as configured)
    checks.push(check_backend_binaries(&cfg));

    // 5. SQLite PRAGMA quick_check & WAL mode (tau.sqlite, board.sqlite if present, memory.sqlite)
    checks.push(check_sqlite_health(&cfg));

    // 6. Memory/constitution budget warnings
    checks.push(check_memory_budgets(&cfg));

    // 7. Service/HTTP `/health` reachability if http.enabled
    if let Some(ref http_cfg) = cfg.raw.http {
        if http_cfg.enabled {
            checks.push(check_http_health(&http_cfg.bind).await);
        }
    }

    // 8. Optional embedding endpoint check (only if provider != "none")
    let emb_provider = cfg
        .raw
        .memory
        .embeddings
        .provider
        .trim()
        .to_ascii_lowercase();
    if !emb_provider.is_empty() && emb_provider != "none" {
        checks.push(
            check_embedding_endpoint(
                &emb_provider,
                cfg.raw.memory.embeddings.endpoint.as_deref().unwrap_or(""),
            )
            .await,
        );
    }

    // 9. Optional [browser] CDP `/json/version` health check (only if browser.cdp_url is configured)
    if let Some(cdp_url) = cfg
        .raw
        .browser
        .as_ref()
        .and_then(|b| b.cdp_url.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        checks.push(check_browser_cdp(cdp_url).await);
    }

    // 10. Optional [peers.*] token presence check (non-blocking WARN if env missing; never prints values)
    if !cfg.raw.peers.is_empty() {
        checks.push(check_peers(&cfg));
    }

    // 11. Optional built-in daily auto-update configuration & state check (only when auto_update = true)
    if cfg.raw.hub.auto_update {
        checks.push(check_auto_update(&cfg));
    }

    DoctorReport::from_checks(checks)
}

fn check_secrets_file(cfg: &ResolvedConfig) -> DoctorCheck {
    let Some(ref raw_path) = cfg.raw.security.gateway_secrets_file else {
        return DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Warn,
            detail: "security.gateway_secrets_file is not configured (relying on process env)"
                .to_string(),
        };
    };

    let Ok(path) = expand_tilde_str(raw_path) else {
        return DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Fail,
            detail: format!("could not expand gateway_secrets_file '{raw_path}'"),
        };
    };

    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(_) => {
            return DoctorCheck {
                name: "secrets_env".to_string(),
                status: CheckStatus::Fail,
                detail: format!("secrets file missing: {}", path.display()),
            };
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode != 0o600 {
            return DoctorCheck {
                name: "secrets_env".to_string(),
                status: CheckStatus::Fail,
                detail: format!(
                    "{} has mode {:04o} (expected 0600; run `chmod 600 {}`)",
                    path.display(),
                    mode,
                    path.display()
                ),
            };
        }
        DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{} exists (mode 0600)", path.display()),
        }
    }

    #[cfg(not(unix))]
    {
        let _ = meta;
        DoctorCheck {
            name: "secrets_env".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{} exists", path.display()),
        }
    }
}

fn check_workspaces(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut checked = 0usize;

    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        checked += 1;
        let Ok(ws) = expand_tilde_str(&pcfg.workspace) else {
            fails.push(format!("{name}: failed to expand workspace"));
            continue;
        };
        if !ws.is_dir() {
            fails.push(format!("{name}: workspace missing ({})", ws.display()));
            continue;
        }
        if let Err(err) = check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes) {
            fails.push(format!("{name}: {err}"));
            continue;
        }

        if ws.join("AGENTS.md").is_file() {
            for link_name in ["GEMINI.md", "CLAUDE.md"] {
                let p = ws.join(link_name);
                match std::fs::symlink_metadata(&p) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            if !p.exists() {
                                warns.push(format!("{name}: broken symlink {link_name}"));
                            } else if let Ok(target) = std::fs::read_link(&p) {
                                if target != Path::new("AGENTS.md") {
                                    warns.push(format!(
                                        "{name}: {link_name} points to {} (expected AGENTS.md)",
                                        target.display()
                                    ));
                                }
                            }
                        }
                    }
                    Err(_) => {
                        warns.push(format!("{name}: missing symlink {link_name} -> AGENTS.md"));
                    }
                }
            }
        }
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "workspaces".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{checked} enabled profile workspace(s) verified"),
        }
    }
}

fn check_workspace_docs(cfg: &ResolvedConfig) -> DoctorCheck {
    let audits = audit_workspace_docs(cfg);
    let mut warns = Vec::new();
    let mut ok_count = 0usize;

    for a in &audits {
        match &a.status {
            ManagedBlockAuditStatus::UpToDate => ok_count += 1,
            ManagedBlockAuditStatus::Missing => {
                warns.push(format!(
                    "{}: {} missing managed block (run `tau sync-docs` or `tau doctor --sync-docs`)",
                    a.profile, a.entry_name
                ));
            }
            ManagedBlockAuditStatus::Stale {
                found_version,
                expected_version,
            } => {
                let ver_info = match found_version {
                    Some(v) if v != expected_version => {
                        format!("v{v} != v{expected_version}")
                    }
                    Some(v) => format!("v{v} config drift"),
                    None => format!("unversioned != v{expected_version}"),
                };
                warns.push(format!(
                    "{}: {} stale managed block ({ver_info}; run `tau sync-docs` or `tau doctor --sync-docs`)",
                    a.profile, a.entry_name
                ));
            }
            ManagedBlockAuditStatus::Unterminated => {
                warns.push(format!(
                    "{}: {} has unterminated tau:managed:start marker",
                    a.profile, a.entry_name
                ));
            }
        }
    }

    if !warns.is_empty() {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else if audits.is_empty() {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Pass,
            detail: "no managed workspace docs active (all profiles opted out or missing)"
                .to_string(),
        }
    } else {
        DoctorCheck {
            name: "workspace_docs".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{ok_count} workspace instruction target(s) up to date (v{})",
                env!("CARGO_PKG_VERSION")
            ),
        }
    }
}

fn check_builtin_skills(cfg: &ResolvedConfig) -> DoctorCheck {
    let any_enabled = cfg
        .raw
        .profiles
        .values()
        .any(|p| p.enabled && p.sync_builtin_skills);
    let audits = audit_builtin_skills(cfg);
    let prereqs = check_shorts_prereqs();
    evaluate_builtin_skills_check(&audits, &prereqs, !any_enabled)
}

/// Pure, unit-testable evaluator for the `builtin_skills` doctor check.
pub fn evaluate_builtin_skills_check(
    audits: &[BuiltinSkillProfileAudit],
    prereqs: &ShortsPrereqStatus,
    all_opted_out: bool,
) -> DoctorCheck {
    if all_opted_out {
        return DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: "skipped (sync_builtin_skills = false on all enabled profiles)".to_string(),
        };
    }
    if audits.is_empty() {
        return DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: "no active built-in skill workspaces to check".to_string(),
        };
    }

    let mut warns: Vec<String> = Vec::new();
    let mut synced_ok = 0usize;
    let mut customized_total = 0usize;
    let mut missing_venv_dirs: Vec<PathBuf> = Vec::new();

    for a in audits {
        customized_total += a.modified_files;
        if a.symlink_violations > 0 {
            warns.push(format!(
                "{}: {} has {} symlink violation(s) under .agents/skills",
                a.profile, a.skill, a.symlink_violations
            ));
        } else if a.missing_files > 0 || a.outdated_managed_files > 0 {
            warns.push(format!(
                "{}: {} out of sync ({} missing, {} outdated; run `tau sync-docs` or `tau doctor --sync-docs`)",
                a.profile, a.skill, a.missing_files, a.outdated_managed_files
            ));
        } else {
            synced_ok += 1;
        }
        if !a.venv_ready {
            missing_venv_dirs.push(a.skill_dir.clone());
        }
    }

    if let Some(hint) = prereqs.install_hint.as_deref() {
        let missing = prereqs.missing_tools().join(" and ");
        warns.push(format!("missing {missing} (install: `{hint}`)"));
    } else if !missing_venv_dirs.is_empty() {
        let first_cmd = venv_setup_command(&missing_venv_dirs[0]);
        warns.push(format!(
            "{} skill .venv not initialized (run `{first_cmd}`)",
            missing_venv_dirs.len()
        ));
    }

    let custom_note = if customized_total > 0 {
        format!(", {customized_total} locally modified file(s) preserved")
    } else {
        String::new()
    };

    if !warns.is_empty() {
        DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{}{custom_note}", warns.join("; ")),
        }
    } else {
        DoctorCheck {
            name: "builtin_skills".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{synced_ok} built-in skill workspace(s) synced; uv, ffmpeg, and .venv ready{custom_note}"
            ),
        }
    }
}

fn check_backend_binaries(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut active_backends: HashSet<&str> = HashSet::new();
    for pcfg in cfg.raw.profiles.values().filter(|p| p.enabled) {
        active_backends.insert(pcfg.primary_backend.as_str());
        if let Some(ref wb) = pcfg.worker_backend {
            active_backends.insert(wb.as_str());
        }
        for fb in &pcfg.fallback_backends {
            active_backends.insert(fb.as_str());
        }
    }

    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut ok_list = Vec::new();

    for (name, bcfg) in &cfg.raw.backends {
        let is_active = active_backends.contains(name.as_str());
        let Ok(cmd_path) = expand_tilde_str(&bcfg.command) else {
            let msg = format!("{name}: failed to expand '{}'", bcfg.command);
            if is_active {
                fails.push(msg);
            } else {
                warns.push(msg);
            }
            continue;
        };

        let meta = match std::fs::metadata(&cmd_path) {
            Ok(m) if m.is_file() => m,
            _ => {
                let msg = format!("{name}: binary not found ({})", cmd_path.display());
                if is_active {
                    fails.push(msg);
                } else {
                    warns.push(msg);
                }
                continue;
            }
        };

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o111) == 0 {
                let msg = format!("{name}: binary not executable ({})", cmd_path.display());
                if is_active {
                    fails.push(msg);
                } else {
                    warns.push(msg);
                }
                continue;
            }
        }
        #[cfg(not(unix))]
        let _ = meta;

        // Non-blocking flag probe for Claude CLI permission-isolation flags (H6).
        if bcfg.is_claude_stream_json_backend() {
            if let Ok(out) = std::process::Command::new(&cmd_path)
                .arg("--help")
                .output()
            {
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let missing: Vec<&str> = ["--permission-prompts", "--restricted", "--setting-sources"]
                    .into_iter()
                    .filter(|flag| !combined.contains(flag))
                    .collect();
                if !missing.is_empty() {
                    warns.push(format!(
                        "{name}: missing Claude permission flag(s) in --help: {}",
                        missing.join(", ")
                    ));
                }
            }
        }

        ok_list.push(name.as_str());
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "binaries".to_string(),
            status: CheckStatus::Pass,
            detail: format!("all {} backend binary path(s) executable ({})", ok_list.len(), ok_list.join(", ")),
        }
    }
}

fn check_sqlite_health(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut targets: Vec<(&str, PathBuf)> = vec![("tau.sqlite", cfg.state_db_path.clone())];
    if cfg.raw.memory.enabled || cfg.memory_db_path.is_file() {
        targets.push(("memory.sqlite", cfg.memory_db_path.clone()));
    }
    if let Some(board_path) = resolve_optional_board_db(cfg) {
        if board_path.is_file() {
            targets.push(("board.sqlite", board_path));
        }
    }

    let mut fails = Vec::new();
    let mut warns = Vec::new();
    let mut ok_notes = Vec::new();

    for (label, path) in targets {
        if !path.is_file() {
            ok_notes.push(format!("{label}: not initialized yet"));
            continue;
        }
        match audit_single_sqlite(&path) {
            Ok((quick_ok, journal_mode)) => {
                if !quick_ok {
                    fails.push(format!("{label}: PRAGMA quick_check FAILED ({})", path.display()));
                } else if !journal_mode.eq_ignore_ascii_case("wal") {
                    warns.push(format!(
                        "{label}: quick_check ok but journal_mode='{journal_mode}' (expected wal)"
                    ));
                } else {
                    ok_notes.push(format!("{label}: ok/wal"));
                }
            }
            Err(err) => {
                fails.push(format!("{label}: {err}"));
            }
        }
    }

    if !fails.is_empty() {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Fail,
            detail: fails.join("; "),
        }
    } else if !warns.is_empty() {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "sqlite_health".to_string(),
            status: CheckStatus::Pass,
            detail: ok_notes.join(", "),
        }
    }
}

fn audit_single_sqlite(path: &Path) -> Result<(bool, String)> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let _ = conn.pragma_update(None, "busy_timeout", 2000);
    let quick: String = conn.pragma_query_value(None, "quick_check", |r| r.get(0))?;
    let journal: String = conn.pragma_query_value(None, "journal_mode", |r| r.get(0))?;
    Ok((quick.eq_ignore_ascii_case("ok"), journal))
}

fn check_memory_budgets(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut warns = Vec::new();
    let mut checked_profiles = 0usize;

    for (name, pcfg) in &cfg.raw.profiles {
        if !pcfg.enabled {
            continue;
        }
        checked_profiles += 1;
        let Ok(ws) = expand_tilde_str(&pcfg.workspace) else {
            continue;
        };
        if !ws.is_dir() {
            continue;
        }
        for budget in inspect_workspace_budgets(&ws) {
            if let Some(w) = budget.warning {
                warns.push(format!("{name}: {w}"));
            }
        }
    }

    if !warns.is_empty() {
        DoctorCheck {
            name: "memory_budgets".to_string(),
            status: CheckStatus::Warn,
            detail: warns.join("; "),
        }
    } else {
        DoctorCheck {
            name: "memory_budgets".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{checked_profiles} profile workspace(s) within MEMORY.md/STATE.md/AGENTS.md budgets"
            ),
        }
    }
}

async fn check_http_health(bind: &str) -> DoctorCheck {
    let url = format!("http://{bind}/health");
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "http_health".to_string(),
                status: CheckStatus::Warn,
                detail: format!("failed to build HTTP probe client: {err}"),
            };
        }
    };

    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Pass,
            detail: format!("{url} reachable (HTTP {})", resp.status().as_u16()),
        },
        Ok(resp) => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{url} returned HTTP {}", resp.status().as_u16()),
        },
        Err(err) => DoctorCheck {
            name: "http_health".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{url} unreachable (daemon may be stopped): {err}"),
        },
    }
}

async fn check_embedding_endpoint(provider: &str, endpoint: &str) -> DoctorCheck {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "embeddings".to_string(),
                status: CheckStatus::Fail,
                detail: format!("failed to build probe client: {err}"),
            };
        }
    };

    let probe_url = endpoint.trim_end_matches('/').to_string();
    match client.get(&probe_url).send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            if code < 500 {
                DoctorCheck {
                    name: "embeddings".to_string(),
                    status: CheckStatus::Pass,
                    detail: format!("{provider} endpoint {probe_url} reachable (HTTP {code})"),
                }
            } else {
                DoctorCheck {
                    name: "embeddings".to_string(),
                    status: CheckStatus::Fail,
                    detail: format!("{provider} endpoint {probe_url} returned HTTP {code}"),
                }
            }
        }
        Err(err) => DoctorCheck {
            name: "embeddings".to_string(),
            status: CheckStatus::Fail,
            detail: format!("{provider} endpoint {probe_url} unreachable: {err}"),
        },
    }
}

/// Probe an optional Chrome DevTools Protocol endpoint at `{cdp_url}/json/version` (2s timeout).
pub async fn check_browser_cdp(cdp_url: &str) -> DoctorCheck {
    let probe_url = format!("{}/json/version", cdp_url.trim_end_matches('/'));
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return DoctorCheck {
                name: "browser_cdp".to_string(),
                status: CheckStatus::Warn,
                detail: format!("failed to build CDP probe client: {err}"),
            };
        }
    };

    match client.get(&probe_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let status_code = resp.status().as_u16();
            match resp.json::<serde_json::Value>().await {
                Ok(val) => {
                    let version = val
                        .get("Browser")
                        .and_then(|v| v.as_str())
                        .or_else(|| val.get("User-Agent").and_then(|v| v.as_str()))
                        .unwrap_or("unknown browser version");
                    DoctorCheck {
                        name: "browser_cdp".to_string(),
                        status: CheckStatus::Pass,
                        detail: format!("{probe_url} reachable ({version})"),
                    }
                }
                Err(_) => DoctorCheck {
                    name: "browser_cdp".to_string(),
                    status: CheckStatus::Warn,
                    detail: format!(
                        "{probe_url} returned HTTP {status_code} but body was not valid CDP JSON"
                    ),
                },
            }
        }
        Ok(resp) => DoctorCheck {
            name: "browser_cdp".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{probe_url} returned HTTP {}", resp.status().as_u16()),
        },
        Err(err) => DoctorCheck {
            name: "browser_cdp".to_string(),
            status: CheckStatus::Warn,
            detail: format!("{probe_url} unreachable: {err}"),
        },
    }
}

fn check_peers(cfg: &ResolvedConfig) -> DoctorCheck {
    let mut missing = Vec::new();
    let mut loaded = Vec::new();
    for (name, peer) in &cfg.raw.peers {
        if cfg.has_peer_token(peer) {
            loaded.push(name.as_str());
        } else {
            missing.push(format!("{name} (missing env '{}')", peer.token_env));
        }
    }

    if !missing.is_empty() {
        DoctorCheck {
            name: "peers".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "{}/{} peer token(s) loaded; missing: {}",
                loaded.len(),
                cfg.raw.peers.len(),
                missing.join(", ")
            ),
        }
    } else {
        DoctorCheck {
            name: "peers".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{} configured peer token(s) loaded ({})",
                loaded.len(),
                loaded.join(", ")
            ),
        }
    }
}

fn check_auto_update(cfg: &ResolvedConfig) -> DoctorCheck {
    let target_hhmm = crate::update::format_minute_of_day(
        crate::update::auto_update_target_minute_of_day(
            cfg.raw.hub.auto_update_hour,
            &cfg.raw.hub.name,
            cfg.raw.hub.auto_update_jitter_mins,
        ),
    );
    let tz = &cfg.raw.hub.timezone;
    let Some(repo) = cfg
        .raw
        .hub
        .update_repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "enabled ({target_hhmm} {tz}) but hub.update_repo is not set (will skip until configured)"
            ),
        };
    };

    let (last_checked, last_failed) = read_auto_update_kv_readonly(&cfg.state_db_path);
    let checked_str = last_checked.as_deref().unwrap_or("never");
    if let Some(failed_tag) = last_failed.filter(|s| !s.trim().is_empty()) {
        DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Warn,
            detail: format!(
                "enabled ({target_hhmm} {tz}, repo={repo}, last_checked={checked_str}) — pinned skip on failed tag '{failed_tag}' until a newer release or manual `tau update`"
            ),
        }
    } else {
        DoctorCheck {
            name: "auto_update".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "enabled ({target_hhmm} {tz}, repo={repo}, last_checked={checked_str})"
            ),
        }
    }
}

fn read_auto_update_kv_readonly(state_db_path: &Path) -> (Option<String>, Option<String>) {
    if !state_db_path.is_file() {
        return (None, None);
    }
    let Ok(conn) = Connection::open_with_flags(
        state_db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return (None, None);
    };
    let _ = conn.pragma_update(None, "busy_timeout", 2000);
    let read_key = |k: &str| -> Option<String> {
        conn.query_row("SELECT value FROM hub_kv WHERE key = ?1", [k], |r| {
            r.get::<_, String>(0)
        })
        .ok()
    };
    (
        read_key(crate::update::AUTO_UPDATE_KV_LAST_CHECKED_DATE),
        read_key(crate::update::AUTO_UPDATE_KV_LAST_FAILED_TAG),
    )
}

pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::from("tau doctor\n");
    for c in &report.checks {
        let tag = match c.status {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        };
        out.push_str(&format!("[{tag}] {:<16} {}\n", c.name, c.detail));
    }
    out.push_str(&format!(
        "\nSummary: {} pass, {} warn, {} fail",
        report.pass, report.warn, report.fail
    ));
    out
}

/// Query `turn_metrics` for the last `days` days and aggregate into `InsightsReport`.
pub async fn collect_insights(db: &Db, days: u32) -> Result<InsightsReport> {
    let clamped_days = days.max(1);
    let since_ts = unix_now() - (clamped_days as i64 * 86_400);
    let rows = db.query_turn_metrics_since(since_ts).await?;
    Ok(compute_insights(&rows, clamped_days))
}

/// Pure deterministic aggregation over `TurnMetricRow` slices.
pub fn compute_insights(rows: &[TurnMetricRow], days: u32) -> InsightsReport {
    let total = rows.len();
    let mut ok_turns = 0usize;
    let mut error_turns = 0usize;
    let mut timeout_turns = 0usize;
    let mut cancelled_turns = 0usize;
    let mut rate_limited_turns = 0usize;
    let mut cooldown_hits = 0usize;

    let mut all_durations: Vec<u64> = Vec::with_capacity(total);
    let mut by_backend_rows: BTreeMap<String, Vec<&TurnMetricRow>> = BTreeMap::new();
    let mut by_profile: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_origin: BTreeMap<String, usize> = BTreeMap::new();

    for r in rows {
        match r.outcome.as_str() {
            "ok" => ok_turns += 1,
            "timeout" => timeout_turns += 1,
            "cancelled" => cancelled_turns += 1,
            "rate_limited" => rate_limited_turns += 1,
            _ => error_turns += 1,
        }
        if r.cooldown_hit {
            cooldown_hits += 1;
        }
        all_durations.push(r.duration_ms);
        by_backend_rows.entry(r.backend.clone()).or_default().push(r);
        *by_profile.entry(r.profile.clone()).or_insert(0) += 1;
        *by_origin.entry(r.origin.clone()).or_insert(0) += 1;
    }

    let (median_duration_ms, p95_duration_ms) = duration_percentiles(&mut all_durations);

    let mut by_backend = BTreeMap::new();
    for (bid, brows) in by_backend_rows {
        let mut b_ok = 0usize;
        let mut b_err = 0usize;
        let mut b_to = 0usize;
        let mut b_can = 0usize;
        let mut b_rl = 0usize;
        let mut b_cd = 0usize;
        let mut b_durs = Vec::with_capacity(brows.len());
        for r in &brows {
            match r.outcome.as_str() {
                "ok" => b_ok += 1,
                "timeout" => b_to += 1,
                "cancelled" => b_can += 1,
                "rate_limited" => b_rl += 1,
                _ => b_err += 1,
            }
            if r.cooldown_hit {
                b_cd += 1;
            }
            b_durs.push(r.duration_ms);
        }
        let (med, p95) = duration_percentiles(&mut b_durs);
        by_backend.insert(
            bid,
            BackendInsight {
                turns: brows.len(),
                ok: b_ok,
                errors: b_err,
                timeouts: b_to,
                cancelled: b_can,
                rate_limited: b_rl,
                cooldown_hits: b_cd,
                median_duration_ms: med,
                p95_duration_ms: p95,
            },
        );
    }

    let pct = |n: usize| -> f64 {
        if total == 0 {
            0.0
        } else {
            ((n as f64 * 1000.0) / (total as f64)).round() / 10.0
        }
    };

    InsightsReport {
        days,
        total_turns: total,
        ok_turns,
        error_turns,
        timeout_turns,
        cancelled_turns,
        rate_limited_turns,
        success_rate_pct: pct(ok_turns),
        error_rate_pct: pct(error_turns + rate_limited_turns),
        timeout_rate_pct: pct(timeout_turns),
        median_duration_ms,
        p95_duration_ms,
        cooldown_hits,
        by_backend,
        by_profile,
        by_origin,
    }
}

fn duration_percentiles(vals: &mut [u64]) -> (u64, u64) {
    if vals.is_empty() {
        return (0, 0);
    }
    vals.sort_unstable();
    let n = vals.len();
    let median = vals[(n - 1) / 2];
    let p95_idx = (((n as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = vals[p95_idx];
    (median, p95)
}

pub fn format_insights_report(report: &InsightsReport) -> String {
    let mut out = format!("tau insights (last {} day(s))\n", report.days);
    out.push_str(&format!(
        "Turns: {} total | {} ok ({:.1}%) | {} error/rl ({:.1}%) | {} timeout ({:.1}%) | {} cancelled\n",
        report.total_turns,
        report.ok_turns,
        report.success_rate_pct,
        report.error_turns + report.rate_limited_turns,
        report.error_rate_pct,
        report.timeout_turns,
        report.timeout_rate_pct,
        report.cancelled_turns,
    ));
    out.push_str(&format!(
        "Latency: median {} ms | p95 {} ms | cooldown hits: {}\n",
        report.median_duration_ms, report.p95_duration_ms, report.cooldown_hits
    ));
    if !report.by_backend.is_empty() {
        out.push_str("\nBy backend:\n");
        for (bid, b) in &report.by_backend {
            out.push_str(&format!(
                "  {bid:<20} turns={} ok={} err={} timeout={} rl={} cd={} med={}ms p95={}ms\n",
                b.turns,
                b.ok,
                b.errors,
                b.timeouts,
                b.rate_limited,
                b.cooldown_hits,
                b.median_duration_ms,
                b.p95_duration_ms
            ));
        }
    }
    if !report.by_profile.is_empty() {
        out.push_str("\nBy profile:\n");
        for (prof, cnt) in &report.by_profile {
            out.push_str(&format!("  {prof:<20} {cnt}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryStore;
    use tempfile::TempDir;

    fn write_test_config(
        dir: &Path,
        ws: &Path,
        secrets_path: &Path,
        bin_path: &Path,
        state_db: &Path,
    ) -> PathBuf {
        let cfg_path = dir.join("config.toml");
        let content = format!(
            r#"
[hub]
name = "doctor-test"
state_db = {:?}
log_level = "info"
timezone = "UTC"

[security]
allowed_telegram_user_ids = [10001]
gateway_secrets_file = {:?}
forbidden_workspace_prefixes = []

[backends.mock_backend]
kind = "headless_cli"
protocol = "claude_stream_json"
command = {:?}
args = []
allowed_origins = ["telegram"]

[profiles.default]
enabled = true
workspace = {:?}
primary_backend = "mock_backend"
sync_builtin_skills = false
"#,
            state_db.display().to_string(),
            secrets_path.display().to_string(),
            bin_path.display().to_string(),
            ws.display().to_string(),
        );
        std::fs::write(&cfg_path, content).unwrap();
        cfg_path
    }

    #[tokio::test]
    async fn doctor_detects_pass_warn_and_fail_conditions() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("AGENTS.md"), "# Workspace Rules\nKeep concise.\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("AGENTS.md", ws.join("GEMINI.md")).unwrap();
            std::os::unix::fs::symlink("AGENTS.md", ws.join("CLAUDE.md")).unwrap();
        }

        let bin_path = dir.path().join("fake-cli");
        std::fs::write(
            &bin_path,
            "#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then echo '--permission-prompts --restricted --setting-sources'; fi\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let secrets_path = dir.path().join("secrets.env");
        std::fs::write(&secrets_path, "TELEGRAM_BOT_TOKEN=test\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let state_db = dir.path().join("tau.sqlite");
        {
            let _db = Db::open(&state_db).unwrap();
            let _mem = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        }

        let cfg_path = write_test_config(dir.path(), &ws, &secrets_path, &bin_path, &state_db);

        // Before syncing managed blocks, doctor warns on workspace_docs
        let pre_sync = run_doctor(&cfg_path).await;
        assert!(pre_sync.ok);
        assert!(pre_sync
            .checks
            .iter()
            .any(|c| c.name == "workspace_docs" && c.status == CheckStatus::Warn));

        // Sync managed workspace docs, then verify clean setup: all checks PASS
        let loaded = ResolvedConfig::load(&cfg_path).unwrap();
        crate::workspace_docs::sync_all_workspace_docs(&loaded, None, false);

        let clean = run_doctor(&cfg_path).await;
        assert!(clean.ok, "expected clean doctor report, got: {clean:?}");
        assert_eq!(clean.fail, 0);
        assert_eq!(clean.warn, 0);

        // Stale managed block version -> WARN workspace_docs
        std::fs::write(
            ws.join("AGENTS.md"),
            "# Workspace Rules\nKeep concise.\n\n<!-- tau:managed:start v0.3.0 -->\nold\n<!-- tau:managed:end -->\n",
        )
        .unwrap();
        let stale_warn = run_doctor(&cfg_path).await;
        assert!(stale_warn.ok);
        assert!(stale_warn
            .checks
            .iter()
            .any(|c| c.name == "workspace_docs" && c.status == CheckStatus::Warn && c.detail.contains("v0.3.0")));
        // Re-sync so subsequent checks start clean
        crate::workspace_docs::sync_all_workspace_docs(&loaded, None, false);

        // Overflow MEMORY.md (> 4 KiB) -> WARN
        std::fs::write(ws.join("MEMORY.md"), "a".repeat(5_000)).unwrap();
        let budget_warn = run_doctor(&cfg_path).await;
        assert!(budget_warn.ok);
        assert!(budget_warn
            .checks
            .iter()
            .any(|c| c.name == "memory_budgets" && c.status == CheckStatus::Warn));

        // Relax secrets.env perms to 0644 -> FAIL on Unix
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let perm_fail = run_doctor(&cfg_path).await;
            assert!(!perm_fail.ok);
            assert!(perm_fail
                .checks
                .iter()
                .any(|c| c.name == "secrets_env" && c.status == CheckStatus::Fail));
            // Restore 0600
            std::fs::set_permissions(&secrets_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        // Corrupt memory.sqlite -> FAIL sqlite_health
        std::fs::write(dir.path().join("memory.sqlite"), b"not a valid sqlite database!").unwrap();
        let db_fail = run_doctor(&cfg_path).await;
        assert!(!db_fail.ok);
        assert!(db_fail
            .checks
            .iter()
            .any(|c| c.name == "sqlite_health" && c.status == CheckStatus::Fail));
    }

    #[tokio::test]
    async fn insights_aggregates_turn_metrics_rates_and_percentiles() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let now = unix_now();

        let samples = vec![
            ("default", "agy_a", "telegram", 100, "ok", false),
            ("default", "agy_a", "telegram", 200, "ok", false),
            ("default", "agy_a", "trigger", 300, "ok", false),
            ("default", "agy_a", "telegram", 400, "timeout", false),
            ("default", "agy_b", "telegram", 500, "rate_limited", true),
            ("default", "agy_b", "delegate", 1000, "error", false),
        ];
        for (i, (prof, bid, orig, dur, out, cd)) in samples.into_iter().enumerate() {
            db.record_turn_metric(TurnMetricRow {
                id: 0,
                ts: now - (i as i64 * 60),
                profile: prof.into(),
                backend: bid.into(),
                origin: orig.into(),
                duration_ms: dur,
                outcome: out.into(),
                cooldown_hit: cd,
            })
            .await
            .unwrap();
        }
        // Old row outside 30-day window should be excluded
        db.record_turn_metric(TurnMetricRow {
            id: 0,
            ts: now - 45 * 86_400,
            profile: "default".into(),
            backend: "agy_old".into(),
            origin: "telegram".into(),
            duration_ms: 9999,
            outcome: "ok".into(),
            cooldown_hit: false,
        })
        .await
        .unwrap();

        let report = collect_insights(&db, 30).await.unwrap();
        assert_eq!(report.total_turns, 6);
        assert_eq!(report.ok_turns, 3);
        assert_eq!(report.timeout_turns, 1);
        assert_eq!(report.error_turns, 1);
        assert_eq!(report.rate_limited_turns, 1);
        assert_eq!(report.cooldown_hits, 1);
        assert_eq!(report.success_rate_pct, 50.0);
        assert_eq!(report.median_duration_ms, 300);
        assert_eq!(report.p95_duration_ms, 1000);
        assert_eq!(report.by_backend.len(), 2);
        assert_eq!(report.by_backend["agy_a"].turns, 4);
        assert_eq!(report.by_backend["agy_b"].cooldown_hits, 1);
    }
}
