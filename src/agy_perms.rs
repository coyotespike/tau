//! Permanent Managed `agy` Permission Profiles.
//!
//! Synchronizes isolated per-profile / per-trust-tier Antigravity CLI (`agy`) `settings.json`
//! files under `<gemini-dir>/<app-data-dir>/<cli_dir_name>/settings.json` without ever touching
//! personal `~/.gemini/antigravity-cli/settings.json`, merges managed rules without clobbering
//! user-added Telegram `Always Allow` grants, and injects `--cli_dir_name`, `--add-dir`, and
//! trust-tier flags (`--sandbox` vs `--dangerously-skip-permissions`) cleanly without duplicates.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{Map, Value};
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{
    expand_tilde_str, AgyPermissionMode, AgyPermissionsConfig, ApprovalPolicy, BackendConfig,
    BackendKind, ProfileConfig, ResolvedConfig,
};

const TAU_SEED_SUBCOMMANDS: [&str; 14] = [
    "board",
    "usage",
    "send-media",
    "status",
    "delegate",
    "job",
    "memory",
    "search",
    "doctor",
    "insights",
    "review",
    "kv",
    "skills",
    "peer",
];

/// Fully resolved managed `agy` permission plan for one `(profile, backend)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedAgyPlan {
    pub profile_name: String,
    pub backend_id: String,
    pub mode: AgyPermissionMode,
    pub cli_dir_name: String,
    pub run_as_user: Option<String>,
    pub settings_path: Option<PathBuf>,
    pub extra_dirs: Vec<PathBuf>,
    pub allow_rules: Vec<String>,
    pub ask_rules: Vec<String>,
    pub deny_rules: Vec<String>,
}

/// Result summary for a synced managed `agy` settings file.
#[derive(Debug, Clone)]
pub struct SyncedAgyProfile {
    pub profile_name: String,
    pub backend_id: String,
    pub mode: AgyPermissionMode,
    pub cli_dir_name: String,
    pub settings_path: PathBuf,
}

impl ManagedAgyPlan {
    /// Construct the effective argv for spawning `agy acp` without duplicating flags:
    /// - `Trusted`: removes `--sandbox`, ensures `--dangerously-skip-permissions`.
    /// - `Managed` / `Locked`: removes `--dangerously-skip-permissions`, ensures `--sandbox`.
    /// - Ensures `--cli_dir_name <cli_dir_name>` appears once (updating in-place if overridden).
    /// - Appends repeatable `--add-dir <dir>` for each `extra_dirs` entry not already present.
    pub fn build_effective_args(&self, base_args: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::with_capacity(base_args.len() + 4 + self.extra_dirs.len() * 2);
        let mut seen_cli_dir_name = false;
        let mut seen_add_dirs: HashSet<PathBuf> = HashSet::new();
        let mut has_sandbox = false;
        let mut has_skip_perms = false;

        let mut i = 0;
        while i < base_args.len() {
            let arg = &base_args[i];

            // Handle trust-tier mutually exclusive flags
            if arg == "--sandbox" {
                if self.mode == AgyPermissionMode::Trusted {
                    i += 1;
                    continue;
                }
                if has_sandbox {
                    i += 1;
                    continue;
                }
                has_sandbox = true;
                out.push(arg.clone());
                i += 1;
                continue;
            }
            if arg == "--dangerously-skip-permissions" {
                if self.mode != AgyPermissionMode::Trusted {
                    i += 1;
                    continue;
                }
                if has_skip_perms {
                    i += 1;
                    continue;
                }
                has_skip_perms = true;
                out.push(arg.clone());
                i += 1;
                continue;
            }

            // Handle `--cli_dir_name <val>` or `--cli_dir_name=<val>`
            if arg == "--cli_dir_name" {
                if !seen_cli_dir_name {
                    out.push("--cli_dir_name".to_string());
                    out.push(self.cli_dir_name.clone());
                    seen_cli_dir_name = true;
                }
                i += if i + 1 < base_args.len() { 2 } else { 1 };
                continue;
            }
            if arg.starts_with("--cli_dir_name=") {
                if !seen_cli_dir_name {
                    out.push("--cli_dir_name".to_string());
                    out.push(self.cli_dir_name.clone());
                    seen_cli_dir_name = true;
                }
                i += 1;
                continue;
            }

            // Track existing `--add-dir` entries so we never duplicate them
            if arg == "--add-dir" {
                if let Some(val) = base_args.get(i + 1) {
                    let norm = expand_tilde_str(val).unwrap_or_else(|_| PathBuf::from(val));
                    if seen_add_dirs.insert(norm) {
                        out.push(arg.clone());
                        out.push(val.clone());
                    }
                    i += 2;
                } else {
                    out.push(arg.clone());
                    i += 1;
                }
                continue;
            }
            if let Some(val) = arg.strip_prefix("--add-dir=") {
                let norm = expand_tilde_str(val).unwrap_or_else(|_| PathBuf::from(val));
                if seen_add_dirs.insert(norm) {
                    out.push(arg.clone());
                }
                i += 1;
                continue;
            }

            out.push(arg.clone());
            i += 1;
        }

        // Inject trust-tier flag if missing
        match self.mode {
            AgyPermissionMode::Trusted => {
                if !has_skip_perms {
                    out.push("--dangerously-skip-permissions".to_string());
                }
            }
            AgyPermissionMode::Managed | AgyPermissionMode::Locked => {
                if !has_sandbox {
                    out.push("--sandbox".to_string());
                }
            }
        }

        // Inject `--cli_dir_name` if missing
        if !seen_cli_dir_name {
            out.push("--cli_dir_name".to_string());
            out.push(self.cli_dir_name.clone());
        }

        // Inject missing `--add-dir` entries
        for dir in &self.extra_dirs {
            if seen_add_dirs.insert(dir.clone()) {
                out.push("--add-dir".to_string());
                out.push(dir.display().to_string());
            }
        }

        out
    }
}

/// Validate a single `[backends.<name>.permissions]` or `[profiles.<name>.permissions]` block.
pub fn validate_permissions_config(scope: &str, perms: &AgyPermissionsConfig) -> Result<()> {
    if let Some(ref name) = perms.cli_dir_name {
        validate_cli_dir_name(scope, name)?;
    }

    for (field, paths) in [
        ("extra_dirs", &perms.extra_dirs),
        ("read_paths", &perms.read_paths),
        ("write_paths", &perms.write_paths),
    ] {
        for raw in paths {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
                bail!("{scope}.{field} contains an empty or multiline path entry");
            }
            let expanded = expand_tilde_str(trimmed)
                .with_context(|| format!("{scope}.{field} failed to expand '{trimmed}'"))?;
            if !expanded.is_absolute() {
                bail!(
                    "{scope}.{field} entry '{trimmed}' must be an absolute path (or start with '~/')"
                );
            }
        }
    }

    for (field, items) in [
        ("allowed_domains", &perms.allowed_domains),
        ("allowed_commands", &perms.allowed_commands),
        ("unsandboxed_commands", &perms.unsandboxed_commands),
        ("deny", &perms.deny),
        ("allow_raw", &perms.allow_raw),
        ("ask_raw", &perms.ask_raw),
    ] {
        for raw in items {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
                bail!("{scope}.{field} contains an empty or multiline rule entry");
            }
        }
    }

    Ok(())
}

/// Validate a `cli_dir_name` value so it can NEVER escape or collide with personal
/// `~/.gemini/antigravity-cli/settings.json`.
pub fn validate_cli_dir_name(scope: &str, name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || name.starts_with('-')
        || name.contains('/')
        || name.contains('\\')
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    {
        bail!(
            "{scope}.cli_dir_name '{name}' is invalid (must match [A-Za-z0-9][A-Za-z0-9._-]* with no path separators)"
        );
    }
    Ok(())
}

/// Read-only cross-profile validation run by `ResolvedConfig::from_raw` (and `tau check-config`).
pub fn validate_resolved_permissions(cfg: &ResolvedConfig) -> Result<()> {
    let plans = collect_managed_plans(cfg, None, None)?;

    // Ensure no locked profile shares the same (user, cli_dir_name) as a non-locked profile.
    type ProfileModeList<'a> = Vec<(&'a str, AgyPermissionMode)>;
    let mut by_key: BTreeMap<(Option<String>, String), ProfileModeList<'_>> = BTreeMap::new();
    for plan in &plans {
        validate_cli_dir_name(
            &format!("profile '{}' / backend '{}'", plan.profile_name, plan.backend_id),
            &plan.cli_dir_name,
        )?;
        by_key
            .entry((plan.run_as_user.clone(), plan.cli_dir_name.clone()))
            .or_default()
            .push((plan.profile_name.as_str(), plan.mode));
    }

    for ((user, cli_dir), entries) in by_key {
        let has_locked = entries.iter().any(|(_, m)| *m == AgyPermissionMode::Locked);
        let has_non_locked = entries.iter().any(|(_, m)| *m != AgyPermissionMode::Locked);
        if has_locked && has_non_locked {
            let names: Vec<&str> = entries.iter().map(|(n, _)| *n).collect();
            bail!(
                "cli_dir_name '{}' (run_as_user={:?}) is shared by both locked and non-locked profiles: {:?}. Assign distinct cli_dir_name values for trust-tier isolation.",
                cli_dir,
                user,
                names
            );
        }
    }

    Ok(())
}

/// Collect all resolved managed `agy` plans across enabled profiles and their ACP backends.
/// Pure read-only (never touches disk).
pub fn collect_managed_plans(
    cfg: &ResolvedConfig,
    gemini_dir_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Vec<ManagedAgyPlan>> {
    let mut plans = Vec::new();
    for (profile_name, profile) in &cfg.raw.profiles {
        if !profile.enabled {
            continue;
        }
        let mut backend_ids: Vec<&str> = Vec::with_capacity(1 + profile.fallback_backends.len());
        backend_ids.push(profile.primary_backend.as_str());
        for fb in &profile.fallback_backends {
            if !backend_ids.contains(&fb.as_str()) {
                backend_ids.push(fb.as_str());
            }
        }
        for backend_id in backend_ids {
            if let Some(backend) = cfg.raw.backends.get(backend_id) {
                if let Some(plan) = resolve_managed_plan(
                    cfg,
                    profile_name,
                    profile,
                    backend_id,
                    backend,
                    gemini_dir_override,
                    tau_exe_override,
                )? {
                    plans.push(plan);
                }
            }
        }
    }
    Ok(plans)
}

/// Resolve the effective managed `agy` permission plan for a single `(profile, backend)` pair.
/// Returns `Ok(None)` when managed permissions are not configured for this pair (preserving
/// 100% backward compatibility with existing configs and non-`agy` ACP backends).
pub fn resolve_managed_plan(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    gemini_dir_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Option<ManagedAgyPlan>> {
    if backend.kind != BackendKind::Acp {
        return Ok(None);
    }
    if backend.permissions.is_none() && profile.permissions.is_none() {
        return Ok(None);
    }

    let b_perms = backend.permissions.as_ref();
    let p_perms = profile.permissions.as_ref();

    // Determine effective trust mode
    let mode = p_perms
        .and_then(|p| p.mode)
        .or_else(|| b_perms.and_then(|b| b.mode))
        .unwrap_or_else(|| {
            if profile.approval_policy == ApprovalPolicy::DenyAll && profile.policy_locked {
                AgyPermissionMode::Locked
            } else {
                AgyPermissionMode::Managed
            }
        });

    // Determine effective cli_dir_name (auto-derived if omitted so personal settings.json is never touched)
    let cli_dir_name = p_perms
        .and_then(|p| p.cli_dir_name.clone())
        .or_else(|| b_perms.and_then(|b| b.cli_dir_name.clone()))
        .or_else(|| extract_flag_value(&backend.args, "--cli_dir_name"))
        .unwrap_or_else(|| format!("tau-{}", sanitize_cli_dir_component(profile_name)));

    validate_cli_dir_name(
        &format!("profile '{profile_name}' / backend '{backend_id}'"),
        &cli_dir_name,
    )?;

    // Resolve target user's $HOME (respecting `run_as_user` when set)
    let target_home: Option<PathBuf> = match profile.run_as_user.as_deref() {
        Some(user) => lookup_user_home(user),
        None => std::env::var("HOME").ok().map(PathBuf::from),
    };

    // Determine boolean defaults based on mode
    let (auto_add_state_dir, seed_tau_commands) = match mode {
        AgyPermissionMode::Locked => {
            let src = p_perms.or(b_perms);
            (
                src.and_then(|s| s.auto_add_state_dir).unwrap_or(false),
                src.and_then(|s| s.seed_tau_commands).unwrap_or(false),
            )
        }
        AgyPermissionMode::Managed | AgyPermissionMode::Trusted => (
            p_perms
                .and_then(|p| p.auto_add_state_dir)
                .or_else(|| b_perms.and_then(|b| b.auto_add_state_dir))
                .unwrap_or(true),
            p_perms
                .and_then(|p| p.seed_tau_commands)
                .or_else(|| b_perms.and_then(|b| b.seed_tau_commands))
                .unwrap_or(true),
        ),
    };

    // In `Locked` mode on a profile, NEVER inherit permissive allowlists from a shared backend.
    let inherit_backend_allowlists =
        !(mode == AgyPermissionMode::Locked && p_perms.is_some());

    let collect_merged = |f: fn(&AgyPermissionsConfig) -> &[String], inherit_backend: bool| -> Vec<String> {
        let mut combined = Vec::new();
        if inherit_backend {
            if let Some(b) = b_perms {
                combined.extend(f(b).iter().cloned());
            }
        }
        if let Some(p) = p_perms {
            combined.extend(f(p).iter().cloned());
        }
        combined
    };

    let raw_extra_dirs = collect_merged(|c| &c.extra_dirs, inherit_backend_allowlists);
    let raw_read_paths = collect_merged(|c| &c.read_paths, inherit_backend_allowlists);
    let raw_write_paths = collect_merged(|c| &c.write_paths, inherit_backend_allowlists);
    let raw_domains = collect_merged(|c| &c.allowed_domains, inherit_backend_allowlists);
    let raw_commands = collect_merged(|c| &c.allowed_commands, inherit_backend_allowlists);
    let raw_unsandboxed = collect_merged(|c| &c.unsandboxed_commands, inherit_backend_allowlists);
    let raw_allow = collect_merged(|c| &c.allow_raw, inherit_backend_allowlists);
    let raw_ask = collect_merged(|c| &c.ask_raw, true);
    let raw_deny = collect_merged(|c| &c.deny, true);

    // Build deduplicated `extra_dirs`
    let mut extra_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    for raw in &raw_extra_dirs {
        let expanded = expand_path_for_home(raw.trim(), target_home.as_deref())?;
        if seen_dirs.insert(expanded.clone()) {
            extra_dirs.push(expanded);
        }
    }
    if auto_add_state_dir {
        if let Some(state_dir) = cfg.state_db_path.parent() {
            if !state_dir.as_os_str().is_empty() && seen_dirs.insert(state_dir.to_path_buf()) {
                extra_dirs.push(state_dir.to_path_buf());
            }
        }
        if let Some(board_db) = cfg
            .raw
            .kanban
            .as_ref()
            .and_then(|k| k.board_db.as_deref())
        {
            if let Ok(expanded_board) = expand_tilde_str(board_db) {
                if let Some(board_dir) = expanded_board.parent() {
                    if !board_dir.as_os_str().is_empty()
                        && seen_dirs.insert(board_dir.to_path_buf())
                    {
                        extra_dirs.push(board_dir.to_path_buf());
                    }
                }
            }
        }
    }

    // Build `allow_rules`
    let mut allow_rules: Vec<String> = Vec::new();
    for raw in &raw_read_paths {
        let expanded = expand_path_for_home(raw.trim(), target_home.as_deref())?;
        push_unique(&mut allow_rules, format!("read_file({})", expanded.display()));
    }
    for raw in &raw_write_paths {
        let expanded = expand_path_for_home(raw.trim(), target_home.as_deref())?;
        push_unique(
            &mut allow_rules,
            format!("write_file({})", expanded.display()),
        );
    }
    for raw in &raw_domains {
        push_unique(&mut allow_rules, format!("read_url({})", raw.trim()));
    }
    for raw in &raw_commands {
        push_unique(&mut allow_rules, format!("command({})", raw.trim()));
    }
    for raw in &raw_unsandboxed {
        push_unique(&mut allow_rules, format!("unsandboxed({})", raw.trim()));
    }
    if seed_tau_commands {
        let detected_exe = tau_exe_override
            .map(PathBuf::from)
            .or_else(|| std::env::current_exe().ok());
        for sub in TAU_SEED_SUBCOMMANDS {
            push_unique(&mut allow_rules, format!("command(tau {sub}*)"));
        }
        if let Some(ref exe) = detected_exe {
            let exe_str = exe.display().to_string();
            if !exe_str.is_empty() && exe_str != "tau" {
                for sub in TAU_SEED_SUBCOMMANDS {
                    push_unique(&mut allow_rules, format!("command({exe_str} {sub}*)"));
                }
            }
        }
    }
    for raw in &raw_allow {
        push_unique(&mut allow_rules, raw.trim().to_string());
    }

    // Build `ask_rules`
    let mut ask_rules: Vec<String> = Vec::new();
    for raw in &raw_ask {
        push_unique(&mut ask_rules, raw.trim().to_string());
    }

    // Build `deny_rules`
    let mut deny_rules: Vec<String> = Vec::new();
    for raw in &raw_deny {
        push_unique(&mut deny_rules, raw.trim().to_string());
    }
    if mode == AgyPermissionMode::Locked {
        if let Some(ref home) = target_home {
            for rel in [".ssh", ".gemini", ".config/tau"] {
                let sensitive = home.join(rel);
                push_unique(
                    &mut deny_rules,
                    format!("read_file({})", sensitive.display()),
                );
                push_unique(
                    &mut deny_rules,
                    format!("write_file({})", sensitive.display()),
                );
            }
        }
    }

    // Ensure deny rules never remain in allow_rules
    if !deny_rules.is_empty() {
        let deny_set: HashSet<&str> = deny_rules.iter().map(String::as_str).collect();
        allow_rules.retain(|r| !deny_set.contains(r.as_str()));
    }

    // Resolve settings.json target path: <gemini_dir>/<app_data_dir>/<cli_dir_name>/settings.json
    let settings_path = resolve_settings_path(
        &backend.args,
        &cli_dir_name,
        target_home.as_deref(),
        gemini_dir_override,
        profile.run_as_user.as_deref(),
    );

    Ok(Some(ManagedAgyPlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        mode,
        cli_dir_name,
        run_as_user: profile.run_as_user.clone(),
        settings_path,
        extra_dirs,
        allow_rules,
        ask_rules,
        deny_rules,
    }))
}

/// Sync all managed `agy` `settings.json` files for enabled profiles.
/// Runs on daemon startup (before spawning any `agy acp` process) and via `tau init`.
pub fn sync_all_managed_permissions(
    cfg: &ResolvedConfig,
    gemini_dir_override: Option<&Path>,
) -> Result<Vec<SyncedAgyProfile>> {
    let plans = collect_managed_plans(cfg, gemini_dir_override, None)?;
    let mut synced = Vec::new();

    for plan in plans {
        let Some(ref path) = plan.settings_path else {
            if let Some(ref user) = plan.run_as_user {
                warn!(
                    profile = %plan.profile_name,
                    backend = %plan.backend_id,
                    run_as_user = %user,
                    cli_dir_name = %plan.cli_dir_name,
                    "skipping managed agy settings.json sync: could not resolve home directory for run_as_user"
                );
                continue;
            }
            bail!(
                "cannot resolve managed agy settings.json path for profile '{}' (HOME is not set)",
                plan.profile_name
            );
        };

        match sync_settings_file(path, &plan.allow_rules, &plan.ask_rules, &plan.deny_rules) {
            Ok(()) => {
                info!(
                    profile = %plan.profile_name,
                    backend = %plan.backend_id,
                    mode = ?plan.mode,
                    cli_dir_name = %plan.cli_dir_name,
                    settings_path = %path.display(),
                    allow_count = plan.allow_rules.len(),
                    ask_count = plan.ask_rules.len(),
                    deny_count = plan.deny_rules.len(),
                    "synced managed agy permissions"
                );
                synced.push(SyncedAgyProfile {
                    profile_name: plan.profile_name,
                    backend_id: plan.backend_id,
                    mode: plan.mode,
                    cli_dir_name: plan.cli_dir_name,
                    settings_path: path.clone(),
                });
            }
            Err(err) if plan.run_as_user.is_some() && is_permission_denied(&err) => {
                warn!(
                    profile = %plan.profile_name,
                    backend = %plan.backend_id,
                    run_as_user = ?plan.run_as_user,
                    settings_path = %path.display(),
                    error = %err,
                    "cannot write managed agy settings.json into run_as_user home (permission denied); continuing with CLI isolation flags"
                );
            }
            Err(err) => return Err(err),
        }
    }

    Ok(synced)
}

/// Merge managed `allow`, `ask`, and `deny` rules into an existing `settings.json` document
/// without clobbering any other JSON fields or user-added Telegram `Always Allow` rules.
pub fn merge_settings_json(
    existing: Option<&str>,
    managed_allow: &[String],
    managed_ask: &[String],
    managed_deny: &[String],
) -> Result<String> {
    let mut root: Map<String, Value> = match existing {
        Some(raw) if !raw.trim().is_empty() => {
            let val: Value =
                serde_json::from_str(raw).context("existing settings.json is not valid JSON")?;
            match val {
                Value::Object(map) => map,
                _ => bail!("existing settings.json root must be a JSON object"),
            }
        }
        _ => Map::new(),
    };

    let perms_entry = root
        .entry("permissions".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let perms_obj = perms_entry
        .as_object_mut()
        .ok_or_else(|| anyhow!("existing settings.json 'permissions' field must be a JSON object"))?;

    let deny_set: HashSet<&str> = managed_deny.iter().map(String::as_str).collect();

    let mut merged_allow = merge_rule_array(perms_obj.get("allow"), managed_allow)?;
    if !deny_set.is_empty() {
        merged_allow.retain(|r| !deny_set.contains(r.as_str()));
    }
    let merged_ask = merge_rule_array(perms_obj.get("ask"), managed_ask)?;
    let merged_deny = merge_rule_array(perms_obj.get("deny"), managed_deny)?;

    perms_obj.insert(
        "allow".to_string(),
        Value::Array(merged_allow.into_iter().map(Value::String).collect()),
    );
    perms_obj.insert(
        "ask".to_string(),
        Value::Array(merged_ask.into_iter().map(Value::String).collect()),
    );
    perms_obj.insert(
        "deny".to_string(),
        Value::Array(merged_deny.into_iter().map(Value::String).collect()),
    );

    let mut serialized = serde_json::to_string_pretty(&Value::Object(root))?;
    serialized.push('\n');
    Ok(serialized)
}

/// Atomically read-merge-write a managed `settings.json` file with `0600` permissions on Unix.
pub fn sync_settings_file(
    path: &Path,
    managed_allow: &[String],
    managed_ask: &[String],
    managed_deny: &[String],
) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("settings path {} has no parent directory", path.display()))?;

    let existing = if path.exists() {
        Some(
            std::fs::read_to_string(path)
                .with_context(|| format!("failed to read existing {}", path.display()))?,
        )
    } else {
        None
    };

    let merged = merge_settings_json(
        existing.as_deref(),
        managed_allow,
        managed_ask,
        managed_deny,
    )
    .with_context(|| format!("failed to merge managed permissions into {}", path.display()))?;

    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let tmp_name = format!(
        ".settings.json.{}.{}.tmp",
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);

    let write_res = (|| -> Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.write_all(merged.as_bytes())
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to fsync temp file {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("failed to atomically replace {}", path.display()));
    }

    Ok(())
}

fn merge_rule_array(existing: Option<&Value>, managed: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(val) = existing {
        let arr = val
            .as_array()
            .ok_or_else(|| anyhow!("permissions rule list must be a JSON array"))?;
        for item in arr {
            if let Some(s) = item.as_str() {
                if seen.insert(s.to_string()) {
                    out.push(s.to_string());
                }
            }
        }
    }

    for rule in managed {
        if seen.insert(rule.clone()) {
            out.push(rule.clone());
        }
    }

    Ok(out)
}

fn resolve_settings_path(
    backend_args: &[String],
    cli_dir_name: &str,
    target_home: Option<&Path>,
    gemini_dir_override: Option<&Path>,
    run_as_user: Option<&str>,
) -> Option<PathBuf> {
    if run_as_user.is_some() && target_home.is_none() {
        return None;
    }
    let gemini_dir = if let Some(ov) = gemini_dir_override {
        ov.to_path_buf()
    } else if let Some(arg_val) = extract_flag_value(backend_args, "--gemini-dir")
        .or_else(|| extract_flag_value(backend_args, "--gemini_dir"))
    {
        let p = PathBuf::from(&arg_val);
        if p.is_absolute() {
            p
        } else if let Some(rest) = arg_val.strip_prefix("~/") {
            target_home?.join(rest)
        } else {
            target_home?.join(p)
        }
    } else {
        target_home?.join(".gemini")
    };

    let app_data_dir = extract_flag_value(backend_args, "--app-data-dir")
        .or_else(|| extract_flag_value(backend_args, "--app_data_dir"))
        .unwrap_or_else(|| "antigravity-cli".to_string());

    let app_data_path = PathBuf::from(&app_data_dir);
    let base = if app_data_path.is_absolute() {
        app_data_path
    } else {
        gemini_dir.join(app_data_path)
    };

    Some(base.join(cli_dir_name).join("settings.json"))
}

fn extract_flag_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(val) = args[i].strip_prefix(&prefix) {
            return Some(val.to_string());
        }
        i += 1;
    }
    None
}

fn expand_path_for_home(raw: &str, target_home: Option<&Path>) -> Result<PathBuf> {
    if raw == "~" {
        if let Some(home) = target_home {
            return Ok(home.to_path_buf());
        }
        return expand_tilde_str(raw);
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = target_home {
            return Ok(home.join(rest));
        }
        return expand_tilde_str(raw);
    }
    Ok(PathBuf::from(raw))
}

fn sanitize_cli_dir_component(profile_name: &str) -> String {
    let mut out = String::with_capacity(profile_name.len());
    for ch in profile_name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !vec.iter().any(|existing| existing == &item) {
        vec.push(item);
    }
}

fn is_permission_denied(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .map(|io_err| io_err.kind() == std::io::ErrorKind::PermissionDenied)
            .unwrap_or(false)
    })
}

/// Thread-safe lookup of a Unix user's home directory via `getpwnam_r`.
#[cfg(unix)]
pub fn lookup_user_home(username: &str) -> Option<PathBuf> {
    use std::ffi::{CStr, CString};

    let c_user = CString::new(username).ok()?;
    let mut pwd = std::mem::MaybeUninit::<nix::libc::passwd>::uninit();
    let mut buf = vec![0u8; 4096];
    let mut result: *mut nix::libc::passwd = std::ptr::null_mut();

    let rc = unsafe {
        nix::libc::getpwnam_r(
            c_user.as_ptr(),
            pwd.as_mut_ptr(),
            buf.as_mut_ptr() as *mut nix::libc::c_char,
            buf.len(),
            &mut result,
        )
    };
    if rc != 0 || result.is_null() {
        return None;
    }
    let pwd_ref = unsafe { &*result };
    if pwd_ref.pw_dir.is_null() {
        return None;
    }
    let dir_cstr = unsafe { CStr::from_ptr(pwd_ref.pw_dir) };
    let dir_str = dir_cstr.to_str().ok()?;
    if dir_str.is_empty() {
        return None;
    }
    Some(PathBuf::from(dir_str))
}

#[cfg(not(unix))]
pub fn lookup_user_home(_username: &str) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AllowAlwaysMode, TauConfig};
    use tempfile::TempDir;

    fn parse_resolved(toml_str: &str) -> ResolvedConfig {
        let raw: TauConfig = toml::from_str(toml_str).expect("valid TOML");
        ResolvedConfig::from_raw(raw).expect("valid ResolvedConfig")
    }

    #[test]
    fn backward_compatible_config_without_permissions_produces_no_managed_plan() {
        let cfg = parse_resolved(
            r#"
[hub]
name = "legacy"
state_db = "/tmp/tau-legacy/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[profiles.main]
enabled = true
workspace = "/tmp/tau-legacy-ws"
primary_backend = "agy"
"#,
        );
        let plans = collect_managed_plans(&cfg, None, None).unwrap();
        assert!(plans.is_empty());
    }

    #[test]
    fn rule_generation_and_tau_cli_seeding() {
        let tmp = TempDir::new().unwrap();
        let cfg = parse_resolved(
            r#"
[hub]
name = "test"
state_db = "/tmp/tau-state-dir/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[kanban]
mode = "dry_run"
board_db = "/tmp/tau-board-dir/board.sqlite"
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy.permissions]
mode = "managed"
extra_dirs = ["/tmp/shared-extra"]
read_paths = ["/tmp/read-only"]
write_paths = ["/tmp/write-ok"]
allowed_domains = ["docs.rs", "github.com"]
allowed_commands = ["cargo test*", "git status*"]
unsandboxed_commands = ["git push*"]
deny = ["command(rm -rf /*)"]
allow_raw = ["mcp(custom_tool)"]
ask_raw = ["command(git push --force*)"]
[profiles.dev]
enabled = true
workspace = "/tmp/tau-dev-ws"
primary_backend = "agy"
"#,
        );

        let plans = collect_managed_plans(
            &cfg,
            Some(&tmp.path().join(".gemini")),
            Some(Path::new("/opt/bin/tau")),
        )
        .unwrap();
        assert_eq!(plans.len(), 1);
        let plan = &plans[0];
        assert_eq!(plan.cli_dir_name, "tau-dev");
        assert_eq!(plan.mode, AgyPermissionMode::Managed);
        assert_eq!(
            plan.settings_path.as_deref(),
            Some(
                tmp.path()
                    .join(".gemini/antigravity-cli/tau-dev/settings.json")
                    .as_path()
            )
        );

        // extra_dirs includes configured dir + hub state dir + distinct kanban board dir
        assert_eq!(
            plan.extra_dirs,
            vec![
                PathBuf::from("/tmp/shared-extra"),
                PathBuf::from("/tmp/tau-state-dir"),
                PathBuf::from("/tmp/tau-board-dir"),
            ]
        );

        // Verify generated rules
        assert!(plan.allow_rules.contains(&"read_file(/tmp/read-only)".to_string()));
        assert!(plan.allow_rules.contains(&"write_file(/tmp/write-ok)".to_string()));
        assert!(plan.allow_rules.contains(&"read_url(docs.rs)".to_string()));
        assert!(plan.allow_rules.contains(&"read_url(github.com)".to_string()));
        assert!(plan.allow_rules.contains(&"command(cargo test*)".to_string()));
        assert!(plan.allow_rules.contains(&"command(git status*)".to_string()));
        assert!(plan.allow_rules.contains(&"unsandboxed(git push*)".to_string()));
        assert!(plan.allow_rules.contains(&"mcp(custom_tool)".to_string()));

        // Verify tau CLI command seeding (both `tau ...` and `<tau-exe> ...`)
        for sub in ["board", "usage", "send-media", "status", "delegate"] {
            assert!(
                plan.allow_rules.contains(&format!("command(tau {sub}*)")),
                "missing tau {sub} seed"
            );
            assert!(
                plan.allow_rules
                    .contains(&format!("command(/opt/bin/tau {sub}*)")),
                "missing /opt/bin/tau {sub} seed"
            );
        }

        assert_eq!(plan.ask_rules, vec!["command(git push --force*)"]);
        assert_eq!(plan.deny_rules, vec!["command(rm -rf /*)"]);
    }

    #[test]
    fn merge_preserves_telegram_always_allow_deduplicates_and_keeps_other_keys() {
        let tmp = TempDir::new().unwrap();
        let settings_path = tmp
            .path()
            .join(".gemini/antigravity-cli/tau-dev/settings.json");
        std::fs::create_dir_all(settings_path.parent().unwrap()).unwrap();

        let preexisting = r#"{
  "theme": "dark",
  "telemetry": { "enabled": false },
  "permissions": {
    "defaultMode": "default",
    "allow": [
      "command(pytest *)",
      "command(tau board*)",
      "command(pytest *)",
      "command(rm -rf /*)"
    ],
    "ask": [
      "command(docker rm*)"
    ],
    "deny": [
      "read_file(/etc/shadow)"
    ]
  }
}"#;
        std::fs::write(&settings_path, preexisting).unwrap();

        sync_settings_file(
            &settings_path,
            &[
                "command(tau board*)".to_string(),
                "command(cargo test*)".to_string(),
            ],
            &["command(git push*)".to_string()],
            &["command(rm -rf /*)".to_string()],
        )
        .unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&settings_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "settings.json must be chmod 0600");
        }

        let after_str = std::fs::read_to_string(&settings_path).unwrap();
        let after: Value = serde_json::from_str(&after_str).unwrap();

        // Non-permission fields preserved verbatim
        assert_eq!(after["theme"], "dark");
        assert_eq!(after["telemetry"]["enabled"], false);
        assert_eq!(after["permissions"]["defaultMode"], "default");

        let allow: Vec<&str> = after["permissions"]["allow"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        // Existing user Telegram Always Allow rule preserved & deduplicated; newly denied rule stripped
        assert_eq!(
            allow,
            vec![
                "command(pytest *)",
                "command(tau board*)",
                "command(cargo test*)",
            ]
        );

        let ask: Vec<&str> = after["permissions"]["ask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(ask, vec!["command(docker rm*)", "command(git push*)"]);

        let deny: Vec<&str> = after["permissions"]["deny"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(deny, vec!["read_file(/etc/shadow)", "command(rm -rf /*)"]);
    }

    #[test]
    fn cli_arg_injection_respects_trust_tiers_and_avoids_duplicates() {
        let managed_plan = ManagedAgyPlan {
            profile_name: "dev".into(),
            backend_id: "agy".into(),
            mode: AgyPermissionMode::Managed,
            cli_dir_name: "tau-dev".into(),
            run_as_user: None,
            settings_path: None,
            extra_dirs: vec![
                PathBuf::from("/tmp/work"),
                PathBuf::from("/tmp/state"),
            ],
            allow_rules: vec![],
            ask_rules: vec![],
            deny_rules: vec![],
        };
        let base = vec![
            "acp".into(),
            "--stdio".into(),
            "--sandbox".into(),
            "--cli_dir_name".into(),
            "tau-dev".into(),
            "--add-dir".into(),
            "/tmp/work".into(),
            "--dangerously-skip-permissions".into(),
        ];
        let eff = managed_plan.build_effective_args(&base);
        assert_eq!(
            eff,
            vec![
                "acp",
                "--stdio",
                "--sandbox",
                "--cli_dir_name",
                "tau-dev",
                "--add-dir",
                "/tmp/work",
                "--add-dir",
                "/tmp/state",
            ]
        );

        // Trusted mode strips --sandbox and injects --dangerously-skip-permissions
        let mut trusted_plan = managed_plan.clone();
        trusted_plan.mode = AgyPermissionMode::Trusted;
        trusted_plan.cli_dir_name = "tau-trusted".into();
        let eff_trusted = trusted_plan.build_effective_args(&[
            "acp".into(),
            "--stdio".into(),
            "--sandbox".into(),
        ]);
        assert_eq!(
            eff_trusted,
            vec![
                "acp",
                "--stdio",
                "--dangerously-skip-permissions",
                "--cli_dir_name",
                "tau-trusted",
                "--add-dir",
                "/tmp/work",
                "--add-dir",
                "/tmp/state",
            ]
        );

        // Locked mode strips --dangerously-skip-permissions and enforces --sandbox
        let locked_plan = ManagedAgyPlan {
            profile_name: "gmail".into(),
            backend_id: "agy".into(),
            mode: AgyPermissionMode::Locked,
            cli_dir_name: "tau-gmail".into(),
            run_as_user: None,
            settings_path: None,
            extra_dirs: vec![],
            allow_rules: vec![],
            ask_rules: vec![],
            deny_rules: vec![],
        };
        let eff_locked = locked_plan.build_effective_args(&[
            "acp".into(),
            "--stdio".into(),
            "--dangerously-skip-permissions".into(),
        ]);
        assert_eq!(
            eff_locked,
            vec!["acp", "--stdio", "--sandbox", "--cli_dir_name", "tau-gmail"]
        );
    }

    #[test]
    fn locked_profile_sharing_backend_does_not_inherit_permissive_allowlists() {
        let cfg = parse_resolved(
            r#"
[hub]
name = "tiers"
state_db = "/tmp/tau-tiers/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy.permissions]
mode = "managed"
allowed_commands = ["cargo test*"]
extra_dirs = ["/tmp/dev-projects"]

[profiles.dev]
enabled = true
workspace = "/tmp/tau-dev"
primary_backend = "agy"

[profiles.gmail]
enabled = true
workspace = "/tmp/tau-gmail"
primary_backend = "agy"
approval_policy = "deny_all"
policy_locked = true
[profiles.gmail.permissions]
mode = "locked"
deny = ["command(curl *)"]
"#,
        );

        let plans = collect_managed_plans(&cfg, None, Some(Path::new("/usr/local/bin/tau"))).unwrap();
        let dev = plans.iter().find(|p| p.profile_name == "dev").unwrap();
        let gmail = plans.iter().find(|p| p.profile_name == "gmail").unwrap();

        assert_eq!(dev.cli_dir_name, "tau-dev");
        assert_eq!(dev.mode, AgyPermissionMode::Managed);
        assert!(dev.allow_rules.contains(&"command(cargo test*)".to_string()));
        assert!(dev.extra_dirs.contains(&PathBuf::from("/tmp/dev-projects")));

        assert_eq!(gmail.cli_dir_name, "tau-gmail");
        assert_eq!(gmail.mode, AgyPermissionMode::Locked);
        assert!(gmail.allow_rules.is_empty());
        assert!(gmail.extra_dirs.is_empty());
        assert!(gmail.deny_rules.contains(&"command(curl *)".to_string()));
    }

    #[test]
    fn allow_always_defaults_and_overrides() {
        let cfg = parse_resolved(
            r#"
[hub]
name = "allow-always"
state_db = "/tmp/tau-aa/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]

[profiles.interactive_default]
enabled = true
workspace = "/tmp/tau-aa-1"
primary_backend = "agy"
approval_policy = "telegram_interactive"
policy_locked = false

[profiles.interactive_explicit_hide]
enabled = true
workspace = "/tmp/tau-aa-2"
primary_backend = "agy"
approval_policy = "telegram_interactive"
approval_allow_always = "hide"

[profiles.interactive_downgrade]
enabled = true
workspace = "/tmp/tau-aa-3"
primary_backend = "agy"
approval_policy = "telegram_interactive"
approval_allow_always = "downgrade_to_once"

[profiles.policy_locked_interactive]
enabled = true
workspace = "/tmp/tau-aa-4"
primary_backend = "agy"
approval_policy = "telegram_interactive"
policy_locked = true

[profiles.non_interactive_auto]
enabled = true
workspace = "/tmp/tau-aa-5"
primary_backend = "agy"
approval_policy = "auto_sandbox"

[profiles.locked_perm_mode]
enabled = true
workspace = "/tmp/tau-aa-6"
primary_backend = "agy"
approval_policy = "telegram_interactive"
approval_allow_always = "show"
[profiles.locked_perm_mode.permissions]
mode = "locked"
"#,
        );

        let b = cfg.raw.backends.get("agy");
        assert_eq!(
            cfg.raw.profiles["interactive_default"].effective_allow_always_mode(b),
            AllowAlwaysMode::Show
        );
        assert_eq!(
            cfg.raw.profiles["interactive_explicit_hide"].effective_allow_always_mode(b),
            AllowAlwaysMode::Hide
        );
        assert_eq!(
            cfg.raw.profiles["interactive_downgrade"].effective_allow_always_mode(b),
            AllowAlwaysMode::DowngradeToOnce
        );
        assert_eq!(
            cfg.raw.profiles["policy_locked_interactive"].effective_allow_always_mode(b),
            AllowAlwaysMode::Hide
        );
        assert_eq!(
            cfg.raw.profiles["non_interactive_auto"].effective_allow_always_mode(b),
            AllowAlwaysMode::Hide
        );
        assert_eq!(
            cfg.raw.profiles["locked_perm_mode"].effective_allow_always_mode(b),
            AllowAlwaysMode::Hide
        );
    }

    #[test]
    fn rejects_invalid_cli_dir_name_and_locked_collision() {
        let bad_dir = r#"
[hub]
name = "bad"
state_db = "/tmp/tau-bad/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
[backends.agy.permissions]
cli_dir_name = "../escape"
[profiles.p]
enabled = true
workspace = "/tmp/tau-bad-ws"
primary_backend = "agy"
"#;
        let raw: TauConfig = toml::from_str(bad_dir).unwrap();
        let err = ResolvedConfig::from_raw(raw).unwrap_err();
        assert!(err.to_string().contains("cli_dir_name"), "got: {err}");

        let collision = r#"
[hub]
name = "bad-collide"
state_db = "/tmp/tau-bad/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
[profiles.dev]
enabled = true
workspace = "/tmp/tau-bad-1"
primary_backend = "agy"
[profiles.dev.permissions]
cli_dir_name = "tau-shared"
mode = "managed"
[profiles.untrusted]
enabled = true
workspace = "/tmp/tau-bad-2"
primary_backend = "agy"
[profiles.untrusted.permissions]
cli_dir_name = "tau-shared"
mode = "locked"
"#;
        let raw2: TauConfig = toml::from_str(collision).unwrap();
        let err2 = ResolvedConfig::from_raw(raw2).unwrap_err();
        assert!(
            err2.to_string().contains("locked and non-locked"),
            "got: {err2}"
        );

        let headless_perms = r#"
[hub]
name = "bad-headless"
state_db = "/tmp/tau-bad/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.codex]
kind = "headless_cli"
command = "/usr/local/bin/codex"
[backends.codex.permissions]
mode = "managed"
[profiles.p]
enabled = true
workspace = "/tmp/tau-bad-ws"
primary_backend = "codex"
"#;
        let raw3: TauConfig = toml::from_str(headless_perms).unwrap();
        let err3 = ResolvedConfig::from_raw(raw3).unwrap_err();
        assert!(
            err3.to_string().contains("only supported on ACP"),
            "got: {err3}"
        );
    }

    #[test]
    fn sync_all_isolates_profiles_skips_unresolvable_run_as_user_and_never_touches_global_settings() {
        let tmp = TempDir::new().unwrap();
        let gemini_dir = tmp.path().join(".gemini");
        let cfg = parse_resolved(
            r#"
[hub]
name = "multi"
state_db = "/tmp/tau-multi-state/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy.permissions]
mode = "managed"
allowed_commands = ["cargo test*"]

[profiles.dev]
enabled = true
workspace = "/tmp/tau-multi-dev"
primary_backend = "agy"

[profiles.fast]
enabled = true
workspace = "/tmp/tau-multi-fast"
primary_backend = "agy"
[profiles.fast.permissions]
cli_dir_name = "tau-fast-tier"
mode = "trusted"

[profiles.untrusted]
enabled = true
run_as_user = "nonexistent_tau_test_user_xyz"
workspace = "/tmp/tau-multi-untrusted"
primary_backend = "agy"
approval_policy = "deny_all"
policy_locked = true
[profiles.untrusted.permissions]
cli_dir_name = "tau-untrusted"
mode = "locked"
"#,
        );

        let synced = sync_all_managed_permissions(&cfg, Some(&gemini_dir)).unwrap();
        assert_eq!(synced.len(), 2);

        let dev_path = gemini_dir.join("antigravity-cli/tau-dev/settings.json");
        let fast_path = gemini_dir.join("antigravity-cli/tau-fast-tier/settings.json");
        assert!(dev_path.exists());
        assert!(fast_path.exists());
        assert!(
            !gemini_dir.join("antigravity-cli/settings.json").exists(),
            "global personal settings.json must never be created or modified"
        );

        // Simulate a Telegram "Always Allow" grant appended to dev settings.json
        let mut dev_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&dev_path).unwrap()).unwrap();
        dev_doc["permissions"]["allow"]
            .as_array_mut()
            .unwrap()
            .push(Value::String("command(rg *)".into()));
        std::fs::write(&dev_path, serde_json::to_string_pretty(&dev_doc).unwrap()).unwrap();

        // Re-sync must preserve the Telegram grant without duplicating managed rules
        sync_all_managed_permissions(&cfg, Some(&gemini_dir)).unwrap();
        let after: Value =
            serde_json::from_str(&std::fs::read_to_string(&dev_path).unwrap()).unwrap();
        let allow: Vec<&str> = after["permissions"]["allow"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(allow.contains(&"command(rg *)"));
        assert_eq!(
            allow.iter().filter(|r| **r == "command(cargo test*)").count(),
            1
        );
    }
}
