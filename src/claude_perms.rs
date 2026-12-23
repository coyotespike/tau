//! Mode-aware Claude Code CLI (`protocol = "claude_stream_json"`) permission isolation.
//!
//! Generates isolated managed Claude settings JSON files under `<state_dir>/claude-settings/`
//! (never touching personal `~/.claude/settings.json`), strips static `--permission-mode` /
//! `--dangerously-skip-permissions` flags from backend `args`, and injects mode-exact CLI flags
//! (`Orchestrator`, `Trusted`, `Managed`, `Locked`) while keeping macOS Keychain OAuth working
//! (never passing `--bare`, always disabling personal hooks via `--setting-sources ""` and
//! `"disableAllHooks": true`).

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::agy_perms::{
    resolve_process_home, resolve_target_home, ORCHESTRATOR_DENY_COMMANDS,
    ORCHESTRATOR_TAU_SUBCOMMANDS,
};
pub use crate::agy_perms::{SAFE_ORCHESTRATOR_BOARD_ACTIONS, SAFE_ORCHESTRATOR_HEAL_ACTIONS};
use crate::config::{
    check_workspace_not_forbidden, expand_tilde_str, AgyPermissionMode, AgyPermissionsConfig,
    ApprovalPolicy, BackendConfig, ProfileConfig, ResolvedConfig,
};

/// Sensitive home-relative directories denied to Claude file tools in `Orchestrator` and `Locked`
/// modes (resolved dynamically from both the target user's and current process user's home dirs).
const SENSITIVE_HOME_DIRS: [&str; 8] = [
    ".ssh",
    ".gemini",
    ".claude",
    ".config/tau",
    ".aws",
    ".config/gh",
    ".docker",
    ".kube",
];

/// Sensitive home-relative files denied to Claude file tools in `Orchestrator` and `Locked` modes.
const SENSITIVE_HOME_FILES: [&str; 5] = [
    ".netrc",
    ".npmrc",
    ".bash_history",
    ".zsh_history",
    ".histfile",
];

/// Fully resolved mode-aware Claude CLI permission plan for one `(profile, backend, role)` turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedClaudePlan {
    pub profile_name: String,
    pub backend_id: String,
    pub is_worker: bool,
    pub mode: AgyPermissionMode,
    pub workspace: PathBuf,
    pub extra_dirs: Vec<PathBuf>,
    pub allow_rules: Vec<String>,
    pub deny_rules: Vec<String>,
    pub settings_path: Option<PathBuf>,
    pub settings_json: String,
    pub strict_mcp_config: bool,
    pub restricted: bool,
    /// Canonical path to the workspace instruction doc (`CLAUDE.md` or fallback `AGENTS.md`)
    /// injected via `--append-system-prompt-file` so `--setting-sources ""` still delivers
    /// workspace instructions without leaking personal `.claude/settings.json` hooks/rules.
    pub instruction_doc_path: Option<PathBuf>,
    /// Claude Code built-in auto-memory directory redirected into the workspace (`Orchestrator`
    /// with memory writes). The default `~/.claude/projects/<slug>/memory/` sits under the denied
    /// `~/.claude/**` tree, so the model could never read or write it.
    pub auto_memory_dir: Option<PathBuf>,
}

/// Workspace-relative Claude Code auto-memory directory used in `Orchestrator` mode (a subfolder
/// so Claude's own `MEMORY.md` index never mixes with tau's daily `memory/YYYY-MM-DD.md` logs).
pub const CLAUDE_AUTO_MEMORY_SUBDIR: &str = "memory/claude-auto";

/// Resolve the redirected Claude Code auto-memory directory for a workspace.
pub fn claude_auto_memory_dir(workspace: &Path) -> PathBuf {
    workspace.join(CLAUDE_AUTO_MEMORY_SUBDIR)
}

impl ManagedClaudePlan {
    /// Atomically write the managed Claude settings JSON file with `0600` permissions on Unix,
    /// returning the `--settings` argument value (file path when persisted, or inline JSON
    /// fallback if `settings_path` is `None`).
    pub fn sync_settings_file(&self) -> Result<String> {
        if let Some(ref dir) = self.auto_memory_dir {
            std::fs::create_dir_all(dir).with_context(|| {
                format!("failed to create Claude auto-memory dir {}", dir.display())
            })?;
        }
        let Some(ref path) = self.settings_path else {
            return Ok(self.settings_json.clone());
        };
        write_atomic_settings_file(path, &self.settings_json)?;
        Ok(path.display().to_string())
    }

    /// Build the mode-exact Claude CLI flags to inject after stripping static permission flags.
    pub fn build_cli_flags(&self, settings_arg: &str) -> Vec<String> {
        let mut flags = Vec::new();
        match self.mode {
            AgyPermissionMode::Orchestrator => {
                flags.push("--permission-mode".to_string());
                flags.push("dontAsk".to_string());
                flags.push("--permission-prompts".to_string());
                flags.push("none".to_string());
                flags.push("--setting-sources".to_string());
                flags.push(String::new());
                if self.strict_mcp_config {
                    flags.push("--strict-mcp-config".to_string());
                }
                flags.push("--settings".to_string());
                flags.push(settings_arg.to_string());
            }
            AgyPermissionMode::Trusted => {
                flags.push("--permission-mode".to_string());
                flags.push("bypassPermissions".to_string());
                flags.push("--setting-sources".to_string());
                flags.push(String::new());
                flags.push("--settings".to_string());
                flags.push(settings_arg.to_string());
                for dir in &self.extra_dirs {
                    flags.push("--add-dir".to_string());
                    flags.push(dir.display().to_string());
                }
            }
            AgyPermissionMode::Managed => {
                flags.push("--permission-mode".to_string());
                flags.push("dontAsk".to_string());
                flags.push("--permission-prompts".to_string());
                flags.push("none".to_string());
                flags.push("--setting-sources".to_string());
                flags.push(String::new());
                flags.push("--settings".to_string());
                flags.push(settings_arg.to_string());
                for dir in &self.extra_dirs {
                    flags.push("--add-dir".to_string());
                    flags.push(dir.display().to_string());
                }
            }
            AgyPermissionMode::Locked => {
                if self.restricted {
                    flags.push("--restricted".to_string());
                }
                flags.push("--permission-mode".to_string());
                flags.push("dontAsk".to_string());
                flags.push("--permission-prompts".to_string());
                flags.push("none".to_string());
                flags.push("--setting-sources".to_string());
                flags.push(String::new());
                if self.strict_mcp_config {
                    flags.push("--strict-mcp-config".to_string());
                }
                flags.push("--settings".to_string());
                flags.push(settings_arg.to_string());
            }
        }
        if let Some(ref doc_path) = self.instruction_doc_path {
            flags.push("--append-system-prompt-file".to_string());
            flags.push(doc_path.display().to_string());
        }
        flags
    }
}

/// Resolve the workspace instruction document (`CLAUDE.md`, falling back to `AGENTS.md`)
/// to inject via `--append-system-prompt-file`.
///
/// Canonicalizes the candidate, `workspace`, and `allowed_roots`, requiring the canonical file
/// to stay inside canonical `workspace` or one of `allowed_roots` (blocking symlink escapes to
/// `/etc`, `~/.ssh`, `~/.config/tau`, etc.), be a regular non-empty file (`is_file()` and
/// `len() > 0`), and be readable by the current process. Gracefully returns `None` when missing,
/// empty, outside allowed roots, sensitive, or unreadable (e.g. `run_as_user` boundary).
pub fn resolve_workspace_instruction_doc(
    workspace: &Path,
    allowed_roots: &[PathBuf],
) -> Option<PathBuf> {
    let canon_ws = std::fs::canonicalize(workspace).ok()?;
    if !canon_ws.is_dir() {
        return None;
    }

    let mut canon_roots = vec![canon_ws];
    for root in allowed_roots {
        if let Ok(canon_root) = std::fs::canonicalize(root) {
            if canon_root.is_dir() && !canon_roots.contains(&canon_root) {
                canon_roots.push(canon_root);
            }
        }
    }

    let process_home =
        resolve_process_home().filter(|h| !h.as_os_str().is_empty() && h.is_absolute());

    for filename in ["CLAUDE.md", "AGENTS.md"] {
        let candidate = workspace.join(filename);
        let Ok(canon_doc) = std::fs::canonicalize(&candidate) else {
            continue;
        };
        if !canon_roots.iter().any(|root| canon_doc.starts_with(root)) {
            continue;
        }
        if is_sensitive_instruction_doc_path(&canon_doc, process_home.as_deref()) {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&canon_doc) else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        // Check openability strictly AFTER confirming `is_file()` so FIFOs/sockets never block.
        if std::fs::File::open(&canon_doc).is_err() {
            continue;
        }
        return Some(canon_doc);
    }
    None
}

fn is_sensitive_instruction_doc_path(canon_doc: &Path, home: Option<&Path>) -> bool {
    for etc_variant in path_with_canonical_variant(Path::new("/etc")) {
        if canon_doc.starts_with(&etc_variant) {
            return true;
        }
    }
    if let Some(h) = home {
        for home_variant in path_with_canonical_variant(h) {
            for rel in SENSITIVE_HOME_DIRS {
                if canon_doc.starts_with(home_variant.join(rel)) {
                    return true;
                }
            }
            for rel in SENSITIVE_HOME_FILES {
                if canon_doc == home_variant.join(rel) {
                    return true;
                }
            }
        }
    }
    false
}

/// Strip static permission/settings/isolation/tool-widening flags from `args` before injecting
/// mode-exact Claude CLI flags. When `strip_add_dir` is true (`Orchestrator` and `Locked` modes),
/// also removes all values of static `--add-dir` entries so shared backend configs cannot widen
/// access.
pub fn strip_claude_permission_flags(args: &[String], strip_add_dir: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        // Standalone boolean flags
        if matches!(
            tok,
            "--dangerously-skip-permissions"
                | "--allow-dangerously-skip-permissions"
                | "--restricted"
                | "--strict-mcp-config"
        ) {
            i += 1;
            continue;
        }
        // Variadic multi-value flags (`--flag v1 v2 ...` until next flag token starting with `-`)
        if matches!(
            tok,
            "--allowedTools"
                | "--allowed-tools"
                | "--disallowedTools"
                | "--disallowed-tools"
                | "--mcp-config"
                | "--tools"
        ) || (strip_add_dir && tok == "--add-dir")
        {
            i += 1;
            while i < args.len() && !args[i].starts_with('-') {
                i += 1;
            }
            continue;
        }
        // Single-value flags in `--flag value` form
        if matches!(
            tok,
            "--permission-mode"
                | "--permission-prompts"
                | "--permission-prompt-tool"
                | "--setting-sources"
                | "--settings"
                | "--plugin-dir"
                | "--plugin-url"
                | "--agent"
                | "--agents"
        ) {
            i += 2;
            continue;
        }
        // Value-taking flags in `--flag=value` form
        if tok.starts_with("--permission-mode=")
            || tok.starts_with("--permission-prompts=")
            || tok.starts_with("--permission-prompt-tool=")
            || tok.starts_with("--setting-sources=")
            || tok.starts_with("--settings=")
            || tok.starts_with("--allowedTools=")
            || tok.starts_with("--allowed-tools=")
            || tok.starts_with("--disallowedTools=")
            || tok.starts_with("--disallowed-tools=")
            || tok.starts_with("--mcp-config=")
            || tok.starts_with("--plugin-dir=")
            || tok.starts_with("--plugin-url=")
            || tok.starts_with("--agent=")
            || tok.starts_with("--agents=")
            || tok.starts_with("--tools=")
            || (strip_add_dir && tok.starts_with("--add-dir="))
        {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

/// Rebuild Claude CLI args from a strict allowlist for `Orchestrator` and `Locked` modes so no
/// unknown or tool-widening flags from shared backend configs can leak through.
pub fn filter_claude_allowlisted_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if matches!(
            tok,
            "-p" | "--print" | "--verbose" | "--no-session-persistence"
        ) {
            out.push(args[i].clone());
            i += 1;
            continue;
        }
        if matches!(tok, "--model" | "--output-format" | "--input-format") {
            if i + 1 < args.len() {
                out.push(args[i].clone());
                out.push(args[i + 1].clone());
            }
            i += 2;
            continue;
        }
        if tok.starts_with("--model=")
            || tok.starts_with("--output-format=")
            || tok.starts_with("--input-format=")
        {
            out.push(args[i].clone());
            i += 1;
            continue;
        }
        i += 1;
    }
    out
}

/// Resolve the effective `ManagedClaudePlan` for a turn (`is_worker == true` for delegated
/// background workers, `false` for interactive turns). Returns `Ok(None)` for non-Claude backends.
#[allow(clippy::too_many_arguments)]
pub fn resolve_claude_plan_for_turn(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    is_worker: bool,
    workspace_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Option<ManagedClaudePlan>> {
    if is_worker {
        resolve_claude_worker_plan(
            cfg,
            profile_name,
            profile,
            backend_id,
            backend,
            workspace_override,
            tau_exe_override,
        )
    } else {
        resolve_claude_managed_plan(
            cfg,
            profile_name,
            profile,
            backend_id,
            backend,
            workspace_override,
            tau_exe_override,
        )
    }
}

/// Resolve the interactive `ManagedClaudePlan` for a `(profile, backend)` pair.
#[allow(clippy::too_many_arguments)]
pub fn resolve_claude_managed_plan(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    workspace_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Option<ManagedClaudePlan>> {
    let Some(mode) = profile.effective_claude_permission_mode(Some(backend)) else {
        return Ok(None);
    };

    build_claude_plan_from_sources(
        cfg,
        profile_name,
        profile,
        backend_id,
        false,
        mode,
        backend.permissions.as_ref(),
        profile.permissions.as_ref(),
        &[],
        workspace_override,
        tau_exe_override,
    )
    .map(Some)
}

/// Resolve the delegated background worker `ManagedClaudePlan` for a `(profile, backend)` pair.
#[allow(clippy::too_many_arguments)]
pub fn resolve_claude_worker_plan(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    workspace_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Option<ManagedClaudePlan>> {
    if !backend.is_claude_stream_json_backend() {
        return Ok(None);
    }

    let b_perms = backend.permissions.as_ref();
    let p_perms = profile.permissions.as_ref();
    let w_perms = profile.worker_permissions.as_ref();

    let locked_by_policy =
        profile.approval_policy == ApprovalPolicy::DenyAll && profile.policy_locked;

    let main_mode = profile
        .effective_claude_permission_mode(Some(backend))
        .unwrap_or(AgyPermissionMode::Managed);

    // Locked policy, profile-locked mode, or backend-locked mode can NEVER be elevated to
    // Trusted/Managed for workers.
    let worker_mode = if locked_by_policy
        || p_perms.and_then(|p| p.mode) == Some(AgyPermissionMode::Locked)
        || b_perms.and_then(|b| b.mode) == Some(AgyPermissionMode::Locked)
    {
        AgyPermissionMode::Locked
    } else {
        w_perms
            .and_then(|w| w.mode)
            .or_else(|| p_perms.and_then(|p| p.worker_mode))
            .or_else(|| b_perms.and_then(|b| b.worker_mode))
            .unwrap_or_else(|| {
                if main_mode == AgyPermissionMode::Orchestrator {
                    AgyPermissionMode::Trusted
                } else {
                    main_mode
                }
            })
    };

    let effective_profile_perms = if w_perms.is_some() { w_perms } else { p_perms };
    let extra_profile_denies: &[String] = if w_perms.is_some() {
        p_perms.map(|p| p.deny.as_slice()).unwrap_or(&[])
    } else {
        &[]
    };

    build_claude_plan_from_sources(
        cfg,
        profile_name,
        profile,
        backend_id,
        true,
        worker_mode,
        b_perms,
        effective_profile_perms,
        extra_profile_denies,
        workspace_override,
        tau_exe_override,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn build_claude_plan_from_sources(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    is_worker: bool,
    mode: AgyPermissionMode,
    b_perms: Option<&AgyPermissionsConfig>,
    p_perms: Option<&AgyPermissionsConfig>,
    extra_profile_denies: &[String],
    workspace_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<ManagedClaudePlan> {
    let target_home = resolve_target_home(profile.run_as_user.as_deref())
        .filter(|h| !h.as_os_str().is_empty() && h.is_absolute());
    let process_home =
        resolve_process_home().filter(|h| !h.as_os_str().is_empty() && h.is_absolute());

    // Refuse Orchestrator and Locked plans when no valid absolute home directory is resolvable
    // (otherwise sensitive home denies would silently disappear).
    if matches!(
        mode,
        AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked
    ) && target_home.is_none()
        && process_home.is_none()
    {
        return Err(anyhow!(
            "cannot build Claude {:?} plan for profile '{}' without a valid absolute home directory",
            mode,
            profile_name
        ));
    }

    let workspace = match workspace_override {
        Some(ws) => ws.to_path_buf(),
        None => expand_path_for_home(profile.workspace.trim(), target_home.as_deref())?,
    };

    let (auto_add_state_dir, seed_tau_commands, allow_memory_writes) = match mode {
        AgyPermissionMode::Locked => (false, false, false),
        AgyPermissionMode::Orchestrator => {
            let src = p_perms.or_else(|| {
                if b_perms.and_then(|b| b.mode) == Some(AgyPermissionMode::Orchestrator) {
                    b_perms
                } else {
                    None
                }
            });
            (
                false,
                src.and_then(|s| s.seed_tau_commands).unwrap_or(true),
                src.and_then(|s| s.allow_memory_writes).unwrap_or(true),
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
            false,
        ),
    };

    // Never inherit permissive backend allowlists/extra_dirs in Locked or Orchestrator modes.
    let inherit_backend_allowlists = matches!(
        mode,
        AgyPermissionMode::Managed | AgyPermissionMode::Trusted
    );

    let collect_merged =
        |f: fn(&AgyPermissionsConfig) -> &[String], inherit_backend: bool| -> Vec<String> {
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
    let raw_commands = collect_merged(|c| &c.allowed_commands, inherit_backend_allowlists);
    let raw_allow = collect_merged(|c| &c.allow_raw, inherit_backend_allowlists);
    let mut raw_deny = collect_merged(|c| &c.deny, true);
    raw_deny.extend(extra_profile_denies.iter().cloned());

    // Extra dirs only apply to Trusted and Managed modes (Orchestrator and Locked stay confined
    // strictly to the profile workspace).
    let mut extra_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    if matches!(
        mode,
        AgyPermissionMode::Trusted | AgyPermissionMode::Managed
    ) {
        for raw in &raw_extra_dirs {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let expanded = expand_path_for_home(trimmed, target_home.as_deref())?;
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
            // Do NOT auto-add the kanban board DB directory for delegated workers so workers
            // cannot bypass `tau board` owner-only approval gates with direct SQLite writes.
            if !is_worker {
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
        }
    }

    let tau_bins = collect_tau_command_names(tau_exe_override);

    let mut allow_rules: Vec<String> = Vec::new();
    let mut deny_rules: Vec<String> = Vec::new();

    match mode {
        AgyPermissionMode::Orchestrator => {
            // Workspace-confined read-only tools (+ canonical path variant).
            push_workspace_read_allows(&mut allow_rules, &workspace)?;

            // Memory writes ONLY on <ws>/MEMORY.md, <ws>/STATE.md, and <ws>/memory/**.
            if allow_memory_writes {
                for ws_variant in path_with_canonical_variant(&workspace) {
                    for file in ["MEMORY.md", "STATE.md"] {
                        let p = ws_variant.join(file);
                        let pat = try_claude_abs_path_pattern(&p)?;
                        push_unique(&mut allow_rules, format!("Edit({pat})"));
                        push_unique(&mut allow_rules, format!("Write({pat})"));
                    }
                    let mem_dir = ws_variant.join("memory");
                    let mem_pat = format!("{}/**", try_claude_abs_path_pattern(&mem_dir)?);
                    push_unique(&mut allow_rules, format!("Edit({mem_pat})"));
                    push_unique(&mut allow_rules, format!("Write({mem_pat})"));
                }
            }

            // Allowlisted safe `tau` subcommands (never `tau board approve`, never bare `tau board *`,
            // never bare `tau update *`).
            if seed_tau_commands {
                push_safe_tau_allows(&mut allow_rules, &tau_bins);
            }

            // Explicit denies for owner-only `tau` commands/flags & flag-first evasions.
            push_owner_only_tau_denies(&mut deny_rules, &tau_bins);
            push_report_repo_denies(&mut deny_rules, &tau_bins);
            push_browser_setup_denies(&mut deny_rules, &tau_bins);
            push_update_mutation_denies(&mut deny_rules, &tau_bins);

            // Explicitly deny heavy/shell/build/mutation commands.
            for cmd in ORCHESTRATOR_DENY_COMMANDS {
                push_unique(&mut deny_rules, format!("Bash({cmd})"));
                push_unique(&mut deny_rules, format!("Bash({cmd} *)"));
            }

            // Deny reads & writes to sensitive home, state, board DB, and /etc paths.
            push_sensitive_denies(
                &mut deny_rules,
                &workspace,
                cfg,
                target_home.as_deref(),
                process_home.as_deref(),
            );

            for raw in &raw_deny {
                for translated in translate_configured_rule(raw, target_home.as_deref()) {
                    push_unique(&mut deny_rules, translated);
                }
            }
        }
        AgyPermissionMode::Trusted => {
            // `bypassPermissions` handles tool approval; still enforce owner-only `tau` denies
            // and preserve explicit deny rules.
            push_owner_only_tau_denies(&mut deny_rules, &tau_bins);
            for raw in &raw_deny {
                for translated in translate_configured_rule(raw, target_home.as_deref()) {
                    push_unique(&mut deny_rules, translated);
                }
            }
        }
        AgyPermissionMode::Managed => {
            push_unique(&mut allow_rules, "Read".to_string());
            push_unique(&mut allow_rules, "Glob".to_string());
            push_unique(&mut allow_rules, "Grep".to_string());

            for raw in &raw_read_paths {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let expanded = expand_path_for_home(trimmed, target_home.as_deref())?;
                for variant in path_with_canonical_variant(&expanded) {
                    if let Ok(pat) = try_claude_abs_path_pattern(&variant) {
                        push_unique(&mut allow_rules, format!("Read({pat})"));
                        push_unique(&mut allow_rules, format!("Read({pat}/**)"));
                    }
                }
            }
            for raw in &raw_write_paths {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let expanded = expand_path_for_home(trimmed, target_home.as_deref())?;
                for variant in path_with_canonical_variant(&expanded) {
                    if let Ok(pat) = try_claude_abs_path_pattern(&variant) {
                        push_unique(&mut allow_rules, format!("Edit({pat})"));
                        push_unique(&mut allow_rules, format!("Edit({pat}/**)"));
                        push_unique(&mut allow_rules, format!("Write({pat})"));
                        push_unique(&mut allow_rules, format!("Write({pat}/**)"));
                    }
                }
            }
            for raw in &raw_commands {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                push_unique(&mut allow_rules, format!("Bash({trimmed})"));
                if !trimmed.ends_with('*') {
                    push_unique(&mut allow_rules, format!("Bash({trimmed} *)"));
                }
            }
            if seed_tau_commands {
                push_safe_tau_allows(&mut allow_rules, &tau_bins);
            }
            // Enforce owner-only `tau` denies even if configured via `allowed_commands` / `allow_raw`.
            push_owner_only_tau_denies(&mut deny_rules, &tau_bins);
            push_report_repo_denies(&mut deny_rules, &tau_bins);
            push_browser_setup_denies(&mut deny_rules, &tau_bins);
            push_update_mutation_denies(&mut deny_rules, &tau_bins);
            for raw in &raw_allow {
                for translated in translate_configured_rule(raw, target_home.as_deref()) {
                    push_unique(&mut allow_rules, translated);
                }
            }
            for raw in &raw_deny {
                for translated in translate_configured_rule(raw, target_home.as_deref()) {
                    push_unique(&mut deny_rules, translated);
                }
            }
        }
        AgyPermissionMode::Locked => {
            // Strictly read-only inside workspace (`--restricted` also strips Bash/WebFetch
            // and refuses `bypassPermissions`).
            push_workspace_read_allows(&mut allow_rules, &workspace)?;

            push_unique(&mut deny_rules, "Bash(*)".to_string());
            push_unique(&mut deny_rules, "Edit(*)".to_string());
            push_unique(&mut deny_rules, "Write(*)".to_string());

            push_sensitive_denies(
                &mut deny_rules,
                &workspace,
                cfg,
                target_home.as_deref(),
                process_home.as_deref(),
            );
            for raw in &raw_deny {
                for translated in translate_configured_rule(raw, target_home.as_deref()) {
                    push_unique(&mut deny_rules, translated);
                }
            }
        }
    }

    // Never keep any explicitly denied rule in `allow_rules`.
    if !deny_rules.is_empty() {
        let deny_set: HashSet<&str> = deny_rules.iter().map(String::as_str).collect();
        allow_rules.retain(|r| !deny_set.contains(r.as_str()));
    }

    // Claude Code built-in auto-memory defaults to `~/.claude/projects/<slug>/memory/`, which the
    // sensitive `~/.claude/**` deny blocks in Orchestrator/Locked. Redirect it into the workspace
    // memory tree for Orchestrator (covered by the workspace Read and `<ws>/memory/**` Edit/Write
    // allows) and disable it wherever the model cannot write memory at all. Managed/Trusted keep
    // the CLI default (tau adds no `~/.claude` deny there) unless an owner-configured deny rule
    // covers it, in which case they get the same workspace redirect (or Disabled if that is
    // denied too), so built-in memory is never silently pointed at a denied path. Only explicit
    // denies are considered (deny always wins in Claude Code); tau adds no allow rule here, so
    // Managed's allowlist is never widened by this redirect.
    let auto_memory = match mode {
        AgyPermissionMode::Orchestrator if allow_memory_writes => {
            AutoMemorySetting::Directory(claude_auto_memory_dir(&workspace))
        }
        AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked => AutoMemorySetting::Disabled,
        AgyPermissionMode::Managed | AgyPermissionMode::Trusted => {
            let default_denied = resolve_process_home().is_some_and(|home| {
                memory_index_denied(
                    &deny_rules,
                    &home
                        .join(".claude")
                        .join("projects")
                        .join(claude_project_slug(&workspace))
                        .join("memory"),
                )
            });
            let redirected = claude_auto_memory_dir(&workspace);
            if !default_denied {
                AutoMemorySetting::Default
            } else if memory_index_denied(&deny_rules, &redirected) {
                AutoMemorySetting::Disabled
            } else {
                AutoMemorySetting::Directory(redirected)
            }
        }
    };
    let auto_memory_dir = match auto_memory {
        AutoMemorySetting::Directory(ref dir) => Some(dir.clone()),
        _ => None,
    };

    let settings_json = render_claude_settings_json(&allow_rules, &deny_rules, &auto_memory)?;

    // Content-addressed filename eliminates TOCTOU overwrites across colliding sanitized profile
    // names (`a.b` vs `a_b`) and concurrent chats in different workspaces.
    let role_slug = if is_worker { "worker" } else { mode.as_str() };
    let content_hash = hex::encode(Sha256::digest(settings_json.as_bytes()));
    let short_hash = &content_hash[..16];
    let settings_path = cfg.state_db_path.parent().and_then(|parent| {
        if parent.as_os_str().is_empty() {
            None
        } else {
            let fname = format!(
                "{}-{}-{}-{}.json",
                sanitize_filename_component(profile_name),
                sanitize_filename_component(backend_id),
                sanitize_filename_component(role_slug),
                short_hash,
            );
            Some(parent.join("claude-settings").join(fname))
        }
    });

    let instruction_allowed_roots: Vec<PathBuf> = if mode == AgyPermissionMode::Locked {
        Vec::new()
    } else {
        profile
            .allowed_workspace_roots
            .iter()
            .filter_map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let expanded = expand_path_for_home(trimmed, target_home.as_deref()).ok()?;
                check_workspace_not_forbidden(&expanded, &cfg.forbidden_prefixes).ok()?;
                Some(expanded)
            })
            .collect()
    };

    let instruction_doc_path =
        resolve_workspace_instruction_doc(&workspace, &instruction_allowed_roots).filter(|doc| {
            if is_sensitive_instruction_doc_path(doc, target_home.as_deref()) {
                return false;
            }
            if check_workspace_not_forbidden(doc, &cfg.forbidden_prefixes).is_err() {
                return false;
            }
            true
        });

    Ok(ManagedClaudePlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        is_worker,
        mode,
        workspace,
        extra_dirs,
        allow_rules,
        deny_rules,
        settings_path,
        settings_json,
        strict_mcp_config: matches!(
            mode,
            AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked
        ),
        restricted: mode == AgyPermissionMode::Locked,
        instruction_doc_path,
        auto_memory_dir,
    })
}

/// Claude Code built-in auto-memory setting emitted into the managed settings JSON.
enum AutoMemorySetting {
    /// Leave Claude Code's default (Trusted/Managed: `~/.claude/**` is not denied).
    Default,
    /// `"autoMemoryEnabled": false` (Locked, or Orchestrator with memory writes disabled).
    Disabled,
    /// `"autoMemoryDirectory": "<ws>/memory/claude-auto"` (Orchestrator).
    Directory(PathBuf),
}

fn render_claude_settings_json(
    allow_rules: &[String],
    deny_rules: &[String],
    auto_memory: &AutoMemorySetting,
) -> Result<String> {
    let mut root = Map::new();
    root.insert("disableAllHooks".to_string(), Value::Bool(true));
    match auto_memory {
        AutoMemorySetting::Default => {}
        AutoMemorySetting::Disabled => {
            root.insert("autoMemoryEnabled".to_string(), Value::Bool(false));
        }
        AutoMemorySetting::Directory(dir) => {
            root.insert(
                "autoMemoryDirectory".to_string(),
                Value::String(dir.display().to_string()),
            );
        }
    }

    if !allow_rules.is_empty() || !deny_rules.is_empty() {
        let mut perms = Map::new();
        if !allow_rules.is_empty() {
            perms.insert(
                "allow".to_string(),
                Value::Array(allow_rules.iter().cloned().map(Value::String).collect()),
            );
        }
        if !deny_rules.is_empty() {
            perms.insert(
                "deny".to_string(),
                Value::Array(deny_rules.iter().cloned().map(Value::String).collect()),
            );
        }
        root.insert("permissions".to_string(), Value::Object(perms));
    } else {
        root.insert("permissions".to_string(), json!({}));
    }

    let mut out = serde_json::to_string_pretty(&Value::Object(root))?;
    out.push('\n');
    Ok(out)
}

/// Seed safe allowlisted `tau` subcommands for Claude `Orchestrator` and `Managed` modes:
/// - `board`: only `SAFE_ORCHESTRATOR_BOARD_ACTIONS` (never `approve` or `import-hermes`)
/// - `heal`: only `SAFE_ORCHESTRATOR_HEAL_ACTIONS` (`status`, `off`, `on`, `run`; never `revert`)
/// - `update`: only read-only `tau update --check` (never install or `--rollback`)
/// - `report`: allowed (`--repo` stays denied statically in Orchestrator/Managed; `--observed-file`
///   is guarded by `report::read_observed_file`'s credential/system denylist & 256 KiB cap)
fn push_safe_tau_allows(allow_rules: &mut Vec<String>, tau_bins: &[String]) {
    for bin in tau_bins {
        for sub in ORCHESTRATOR_TAU_SUBCOMMANDS {
            if sub == "board" {
                for action in SAFE_ORCHESTRATOR_BOARD_ACTIONS {
                    push_unique(allow_rules, format!("Bash({bin} board {action})"));
                    push_unique(allow_rules, format!("Bash({bin} board {action} *)"));
                }
            } else if sub == "heal" {
                for action in SAFE_ORCHESTRATOR_HEAL_ACTIONS {
                    push_unique(allow_rules, format!("Bash({bin} heal {action})"));
                    push_unique(allow_rules, format!("Bash({bin} heal {action} *)"));
                }
            } else if sub == "update" {
                push_unique(allow_rules, format!("Bash({bin} update --check)"));
                push_unique(allow_rules, format!("Bash({bin} update --check *)"));
            } else {
                push_unique(allow_rules, format!("Bash({bin} {sub})"));
                push_unique(allow_rules, format!("Bash({bin} {sub} *)"));
            }
        }
    }
}

/// Shared owner-only `tau` deny rules applied across `Orchestrator`, `Managed`, and `Trusted`
/// modes so neither interactive sessions nor delegated workers can approve board cards or run
/// `tau heal revert`.
///
/// Note: `Trusted` workers are intentionally NOT statically denied `tau report --repo` so explicit
/// `--repo coyotespike/tau` (`DEFAULT_REPORT_REPO`) succeeds (matching `agy_perms.rs`), while
/// `report.rs` strictly enforces `policy.allowed_repo` against non-default external `--repo` targets.
fn push_owner_only_tau_denies(deny_rules: &mut Vec<String>, tau_bins: &[String]) {
    for bin in tau_bins {
        // `--db` is the only option `tau board` takes before its action, so only that form needs
        // a gap glob; a bare `board * approve*` also denied `tau board comment <id> 'approve …'`.
        push_unique(deny_rules, format!("Bash({bin} board approve*)"));
        push_unique(deny_rules, format!("Bash({bin} board --db * approve*)"));
        push_unique(deny_rules, format!("Bash({bin} board --db=* approve*)"));
        push_unique(deny_rules, format!("Bash({bin} -c * board approve*)"));
        push_unique(deny_rules, format!("Bash({bin} --config * board approve*)"));
        push_unique(deny_rules, format!("Bash({bin} --config=* board approve*)"));
        push_unique(deny_rules, format!("Bash({bin} heal revert*)"));
        push_unique(deny_rules, format!("Bash({bin} -c * heal revert*)"));
        push_unique(deny_rules, format!("Bash({bin} --config * heal revert*)"));
        push_unique(deny_rules, format!("Bash({bin} --config=* heal revert*)"));
    }
}

/// Deny `tau report --repo` overrides in `Orchestrator` and `Managed` modes (in `Trusted` workers,
/// `report.rs` allows `--repo coyotespike/tau` while strictly rejecting non-default external repos).
fn push_report_repo_denies(deny_rules: &mut Vec<String>, tau_bins: &[String]) {
    for bin in tau_bins {
        push_unique(deny_rules, format!("Bash({bin} report --repo*)"));
        push_unique(deny_rules, format!("Bash({bin} report *--repo*)"));
    }
}

/// Deny mutating `tau update` flags in `Orchestrator` and `Managed` modes even if combined with
/// `--check` (e.g. `tau update --check --rollback`).
fn push_update_mutation_denies(deny_rules: &mut Vec<String>, tau_bins: &[String]) {
    for bin in tau_bins {
        for flag in [
            "--rollback",
            "--from-source",
            "--from-binary",
            "--force",
            "--install-path",
        ] {
            push_unique(deny_rules, format!("Bash({bin} update {flag}*)"));
            push_unique(deny_rules, format!("Bash({bin} update *{flag}*)"));
        }
    }
}

/// Deny `tau browser setup` in `Orchestrator` and `Managed` modes (allowed in `Trusted`).
fn push_browser_setup_denies(deny_rules: &mut Vec<String>, tau_bins: &[String]) {
    for bin in tau_bins {
        push_unique(deny_rules, format!("Bash({bin} browser setup)"));
        push_unique(deny_rules, format!("Bash({bin} browser setup *)"));
        push_unique(deny_rules, format!("Bash({bin} -c * browser setup*)"));
        push_unique(deny_rules, format!("Bash({bin} --config * browser setup*)"));
        push_unique(deny_rules, format!("Bash({bin} --config=* browser setup*)"));
    }
}

/// Build a strictly read-only, secret-isolated `ManagedClaudePlan` for `tau consult`.
/// - Scopes `Read`, `Grep`, `Glob` strictly to `workspace` (+ canonical variant), NEVER bare global reads.
/// - Denies all mutation/shell/network tools AND calls `push_sensitive_denies` (`.ssh`, `.gemini`,
///   `.claude`, `.config/tau`, `.aws`, `.config/gh`, state dir, board DB dir, `/etc`).
/// - Disables hooks (`disableAllHooks: true`) and auto-memory (`autoMemoryEnabled: false`).
pub fn build_read_only_consult_claude_plan(
    cfg: Option<&ResolvedConfig>,
    profile_name: &str,
    profile: Option<&ProfileConfig>,
    backend_id: &str,
    workspace: &Path,
) -> Result<ManagedClaudePlan> {
    let target_home = resolve_target_home(profile.and_then(|p| p.run_as_user.as_deref()));
    let process_home = resolve_process_home();

    let mut allow_rules: Vec<String> = Vec::new();
    push_workspace_read_allows(&mut allow_rules, workspace)?;

    let mut deny_rules: Vec<String> = Vec::new();
    for tool in [
        "Bash",
        "Bash(*)",
        "Edit",
        "Edit(*)",
        "Write",
        "Write(*)",
        "MultiEdit",
        "NotebookEdit",
        "WebFetch",
        "WebSearch",
        "Task",
    ] {
        push_unique(&mut deny_rules, tool.to_string());
    }

    if let Some(resolved_cfg) = cfg {
        push_sensitive_denies(
            &mut deny_rules,
            workspace,
            resolved_cfg,
            target_home.as_deref(),
            process_home.as_deref(),
        );
    } else {
        if let Some(ref home) = target_home {
            push_sensitive_home_denies(&mut deny_rules, home);
        }
        if let Some(ref phome) = process_home {
            if target_home.as_deref() != Some(phome.as_path()) {
                push_sensitive_home_denies(&mut deny_rules, phome);
            }
        }
        let etc_path = Path::new("/etc");
        let ws_variants = path_with_canonical_variant(workspace);
        if !ws_variants.iter().any(|ws| ws.starts_with(etc_path)) {
            push_sensitive_dir_deny(&mut deny_rules, etc_path);
        }
    }

    let deny_set: HashSet<&str> = deny_rules.iter().map(String::as_str).collect();
    allow_rules.retain(|r| !deny_set.contains(r.as_str()));

    let settings = json!({
        "permissions": {
            "allow": allow_rules,
            "deny": deny_rules,
            "defaultMode": "dontAsk"
        },
        "disableAllHooks": true,
        "autoMemoryEnabled": false
    });

    Ok(ManagedClaudePlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        is_worker: false,
        mode: AgyPermissionMode::Locked,
        workspace: workspace.to_path_buf(),
        extra_dirs: Vec::new(),
        allow_rules,
        deny_rules,
        settings_path: None,
        settings_json: settings.to_string(),
        strict_mcp_config: true,
        restricted: false,
        instruction_doc_path: None,
        auto_memory_dir: None,
    })
}

fn push_workspace_read_allows(allow_rules: &mut Vec<String>, workspace: &Path) -> Result<()> {
    for ws_variant in path_with_canonical_variant(workspace) {
        let pat = try_claude_abs_path_pattern(&ws_variant)?;
        let tree = format!("{pat}/**");
        for tool in ["Read", "Glob", "Grep"] {
            push_unique(allow_rules, format!("{tool}({pat})"));
            push_unique(allow_rules, format!("{tool}({tree})"));
        }
    }
    Ok(())
}

fn push_sensitive_denies(
    deny_rules: &mut Vec<String>,
    workspace: &Path,
    cfg: &ResolvedConfig,
    target_home: Option<&Path>,
    process_home: Option<&Path>,
) {
    if let Some(home) = target_home {
        push_sensitive_home_denies(deny_rules, home);
    }
    if let Some(phome) = process_home {
        if target_home != Some(phome) {
            push_sensitive_home_denies(deny_rules, phome);
        }
    }

    let ws_variants = path_with_canonical_variant(workspace);
    let overlaps_workspace = |p: &Path| -> bool {
        let cand_variants = path_with_canonical_variant(p);
        ws_variants.iter().any(|ws| {
            cand_variants
                .iter()
                .any(|cand| ws.starts_with(cand))
        })
    };

    if let Some(state_dir) = cfg.state_db_path.parent() {
        if !state_dir.as_os_str().is_empty()
            && state_dir.is_absolute()
            && !overlaps_workspace(state_dir)
        {
            push_sensitive_dir_deny(deny_rules, state_dir);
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
                    && board_dir.is_absolute()
                    && !overlaps_workspace(board_dir)
                {
                    push_sensitive_dir_deny(deny_rules, board_dir);
                }
            }
        }
    }
    let etc_path = Path::new("/etc");
    if !overlaps_workspace(etc_path) {
        push_sensitive_dir_deny(deny_rules, etc_path);
    }
}

fn push_sensitive_dir_deny(deny_rules: &mut Vec<String>, dir: &Path) {
    for variant in path_with_canonical_variant(dir) {
        if let Ok(base) = try_claude_abs_path_pattern(&variant) {
            let pat = format!("{base}/**");
            push_unique(deny_rules, format!("Read({pat})"));
            push_unique(deny_rules, format!("Edit({pat})"));
            push_unique(deny_rules, format!("Write({pat})"));
        }
    }
}

fn push_sensitive_home_denies(deny_rules: &mut Vec<String>, home: &Path) {
    for home_variant in path_with_canonical_variant(home) {
        for rel in SENSITIVE_HOME_DIRS {
            let p = home_variant.join(rel);
            if let Ok(base) = try_claude_abs_path_pattern(&p) {
                let pat = format!("{base}/**");
                push_unique(deny_rules, format!("Read({pat})"));
                push_unique(deny_rules, format!("Edit({pat})"));
                push_unique(deny_rules, format!("Write({pat})"));
            }
        }
        for rel in SENSITIVE_HOME_FILES {
            let p = home_variant.join(rel);
            if let Ok(pat) = try_claude_abs_path_pattern(&p) {
                push_unique(deny_rules, format!("Read({pat})"));
                push_unique(deny_rules, format!("Edit({pat})"));
                push_unique(deny_rules, format!("Write({pat})"));
            }
        }
    }
}

fn collect_tau_command_names(tau_exe_override: Option<&Path>) -> Vec<String> {
    let mut out = vec!["tau".to_string()];
    let candidate = match tau_exe_override {
        Some(p) => Some(p.to_path_buf()),
        None => std::env::current_exe().ok().filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "tau")
        }),
    };
    // Also the `tau` the model finds on `PATH` (e.g. `/usr/local/bin/tau` next to a per-user
    // install), so calling tau by its install path matches the same allow and deny rules as bare
    // `tau` (card-7e12979c). Skipped with an explicit override to keep tests deterministic.
    let on_path = if tau_exe_override.is_none() {
        std::env::var_os("PATH")
            .and_then(|paths| {
                std::env::split_paths(&paths)
                    .map(|d| d.join("tau"))
                    .find(|p| p.is_file())
            })
            .filter(|p| p.is_absolute())
    } else {
        None
    };
    for exe in candidate.into_iter().chain(on_path) {
        for variant in path_with_canonical_variant(&exe) {
            let s = variant.display().to_string();
            if !s.is_empty() && s != "tau" {
                push_unique(&mut out, s);
            }
        }
    }
    out
}

/// Escape glob/rule metacharacters (`*`, `?`, `(`, `)`) in a literal filesystem path segment.
fn escape_claude_path_chars(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '*' | '?' | '(' | ')' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Format an absolute path using Claude Code's `//abs/path` permission rule syntax
/// (a single leading `/` in Claude permission rules means relative to project root).
/// Rejects empty or relative paths and escapes glob/rule metacharacters (`*`, `?`, `(`, `)`).
pub fn try_claude_abs_path_pattern(path: &Path) -> Result<String> {
    if !path.is_absolute() {
        return Err(anyhow!(
            "refusing to emit Claude permission rule for relative path '{}'",
            path.display()
        ));
    }
    let raw = path.display().to_string();
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok("//".to_string());
    }
    let escaped = escape_claude_path_chars(trimmed);
    if escaped.starts_with("//") {
        Ok(escaped)
    } else {
        Ok(format!("/{escaped}"))
    }
}

/// Format an absolute path using Claude Code's `//abs/path` permission rule syntax.
pub fn claude_abs_path_pattern(path: &Path) -> String {
    try_claude_abs_path_pattern(path).unwrap_or_else(|_| {
        let raw = path.display().to_string();
        escape_claude_path_chars(raw.trim_end_matches('/'))
    })
}

fn path_with_canonical_variant(path: &Path) -> Vec<PathBuf> {
    let mut out = vec![path.to_path_buf()];
    if let Ok(canon) = std::fs::canonicalize(path) {
        if canon != path {
            out.push(canon);
        }
    } else if let (Some(parent), Some(fname)) = (path.parent(), path.file_name()) {
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let joined = canon_parent.join(fname);
            if joined != path {
                out.push(joined);
            }
        }
    }
    out
}

fn translate_configured_rule(raw: &str, target_home: Option<&Path>) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Some(inner) = trimmed
        .strip_prefix("command(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return vec![format!("Bash({})", inner.trim())];
    }
    if let Some(inner) = trimmed
        .strip_prefix("read_file(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let Ok(p) = expand_path_for_home(inner.trim(), target_home) else {
            return Vec::new();
        };
        let Ok(pat) = try_claude_abs_path_pattern(&p) else {
            return Vec::new();
        };
        return vec![format!("Read({pat})"), format!("Read({pat}/**)")];
    }
    if let Some(inner) = trimmed
        .strip_prefix("write_file(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let Ok(p) = expand_path_for_home(inner.trim(), target_home) else {
            return Vec::new();
        };
        let Ok(pat) = try_claude_abs_path_pattern(&p) else {
            return Vec::new();
        };
        return vec![
            format!("Edit({pat})"),
            format!("Edit({pat}/**)"),
            format!("Write({pat})"),
            format!("Write({pat}/**)"),
        ];
    }
    vec![trimmed.to_string()]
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
    expand_tilde_str(raw)
}

fn sanitize_filename_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !item.is_empty() && !vec.contains(&item) {
        vec.push(item);
    }
}

fn write_atomic_settings_file(path: &Path, content: &str) -> Result<()> {
    // Content-addressed filenames are immutable: skip rewriting if identical bytes are already on disk.
    if let Ok(existing) = std::fs::read_to_string(path) {
        if existing == content {
            return Ok(());
        }
    }
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("settings path {} has no parent directory", path.display()))?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let tmp_name = format!(
        ".claude-settings.{}.{}.tmp",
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
        file.write_all(content.as_bytes())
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

/// Outcome of simulating a Claude Code file-tool call against a plan's permission rules
/// (`dontAsk`: anything not explicitly allowed is denied; deny always beats allow).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeRuleVerdict {
    Allowed,
    /// Matched an explicit `permissions.deny` rule.
    Denied,
    /// No allow rule matched (auto-denied under `dontAsk`).
    NotAllowed,
}

impl ManagedClaudePlan {
    /// Simulate a Claude file tool (`Read`, `Edit`, `Write`, `Glob`, `Grep`) on an absolute path
    /// against this plan's generated rules. `Trusted` (`bypassPermissions`) only honours denies.
    pub fn simulate_file_tool(&self, tool: &str, path: &Path) -> ClaudeRuleVerdict {
        if claude_file_rules_cover(&self.deny_rules, tool, path) {
            return ClaudeRuleVerdict::Denied;
        }
        if self.mode == AgyPermissionMode::Trusted
            || claude_file_rules_cover(&self.allow_rules, tool, path)
        {
            ClaudeRuleVerdict::Allowed
        } else {
            ClaudeRuleVerdict::NotAllowed
        }
    }

    /// Memory files the model is told it may write (tau's `MEMORY.md` / `STATE.md` / daily log)
    /// plus the Claude Code built-in auto-memory index this plan points the CLI at.
    pub fn memory_write_targets(&self) -> Vec<PathBuf> {
        let ws = &self.workspace;
        let mut out = vec![
            ws.join("MEMORY.md"),
            ws.join("STATE.md"),
            ws.join("memory").join("2000-01-01.md"),
        ];
        if let Some(dir) = self.effective_auto_memory_dir() {
            out.push(dir.join("MEMORY.md"));
        }
        out
    }

    /// Directory Claude Code built-in auto-memory will write to under this plan (`None` when
    /// disabled via `"autoMemoryEnabled": false`).
    pub fn effective_auto_memory_dir(&self) -> Option<PathBuf> {
        if let Some(ref dir) = self.auto_memory_dir {
            return Some(dir.clone());
        }
        if self.settings_json.contains("\"autoMemoryEnabled\": false") {
            return None;
        }
        let home = resolve_process_home()?;
        Some(
            home.join(".claude")
                .join("projects")
                .join(claude_project_slug(&self.workspace))
                .join("memory"),
        )
    }
}

/// Whether any rule in `rules` covers Claude file tool `tool` on absolute `path` (bare tool
/// name, `Tool(*)`, or a matching `Tool(//abs/glob)` rule).
fn claude_file_rules_cover(rules: &[String], tool: &str, path: &Path) -> bool {
    let wildcard = format!("{tool}(*)");
    rules
        .iter()
        .any(|r| r == tool || *r == wildcard || claude_file_rule_matches(r, tool, path))
}

/// Whether `deny_rules` block Read/Edit/Write of the `MEMORY.md` index inside `memory_dir`.
fn memory_index_denied(deny_rules: &[String], memory_dir: &Path) -> bool {
    let index = memory_dir.join("MEMORY.md");
    ["Read", "Edit", "Write"]
        .iter()
        .any(|tool| claude_file_rules_cover(deny_rules, tool, &index))
}

/// Claude Code's per-project directory slug (every non-alphanumeric character becomes `-`).
pub fn claude_project_slug(workspace: &Path) -> String {
    workspace
        .display()
        .to_string()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

fn claude_file_rule_matches(rule: &str, tool: &str, path: &Path) -> bool {
    let Some(inner) = rule
        .strip_prefix(tool)
        .and_then(|r| r.strip_prefix('('))
        .and_then(|r| r.strip_suffix(')'))
    else {
        return false;
    };
    // `//abs/path` means absolute; anything else is not an absolute file rule.
    let Some(abs) = inner.strip_prefix('/').filter(|p| p.starts_with('/')) else {
        return false;
    };
    let target = path.display().to_string();
    glob_match(abs.as_bytes(), target.as_bytes())
}

/// Minimal Claude permission glob: `**` spans `/`, `*` and `?` stay within one segment, and
/// backslash escapes a literal metacharacter.
fn glob_match(pat: &[u8], text: &[u8]) -> bool {
    match pat.first() {
        None => text.is_empty(),
        Some(b'\\') if pat.len() > 1 => {
            text.first() == Some(&pat[1]) && glob_match(&pat[2..], &text[1..])
        }
        // Trailing `/**` also matches the directory itself.
        Some(b'/') if &pat[1..] == b"**" => text.is_empty() || text[0] == b'/',
        Some(b'*') if pat.get(1) == Some(&b'*') => {
            let rest = &pat[2..];
            if rest.is_empty() {
                return true;
            }
            (0..=text.len()).any(|k| glob_match(rest, &text[k..]))
        }
        Some(b'*') => {
            let rest = &pat[1..];
            for k in 0..=text.len() {
                if glob_match(rest, &text[k..]) {
                    return true;
                }
                if text.get(k) == Some(&b'/') {
                    break;
                }
            }
            false
        }
        Some(b'?') => {
            matches!(text.first(), Some(c) if *c != b'/') && glob_match(&pat[1..], &text[1..])
        }
        Some(c) => text.first() == Some(c) && glob_match(&pat[1..], &text[1..]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agy_perms::{check_orchestrator_tau_command_line, OrchestratorCommandCheck};
    use crate::config::TauConfig;
    use tempfile::TempDir;

    fn parse_resolved(toml_str: &str) -> ResolvedConfig {
        let raw: TauConfig = toml::from_str(toml_str).expect("valid test toml");
        ResolvedConfig::from_raw(raw).expect("valid resolved config")
    }

    #[test]
    fn strip_claude_permission_flags_removes_static_overrides_and_tool_wideners() {
        let args = vec![
            "-p".to_string(),
            "--model".to_string(),
            "opus".to_string(),
            "--output-format".to_string(),
            "stream-json".to_string(),
            "--verbose".to_string(),
            "--permission-mode".to_string(),
            "acceptEdits".to_string(),
            "--dangerously-skip-permissions".to_string(),
            "--allow-dangerously-skip-permissions".to_string(),
            "--permission-prompts=host".to_string(),
            "--permission-prompt-tool".to_string(),
            "mcp__x".to_string(),
            "--allowedTools".to_string(),
            "Bash".to_string(),
            "Write".to_string(),
            "--disallowedTools".to_string(),
            "Read".to_string(),
            "--mcp-config".to_string(),
            "a.json".to_string(),
            "b.json".to_string(),
            "--plugin-dir".to_string(),
            "/tmp/plug".to_string(),
            "--setting-sources".to_string(),
            "user,project".to_string(),
            "--settings".to_string(),
            "/tmp/old.json".to_string(),
            "--add-dir".to_string(),
            "/tmp/extra1".to_string(),
            "/tmp/extra2".to_string(),
        ];

        let kept_with_add_dir = strip_claude_permission_flags(&args, false);
        assert_eq!(
            kept_with_add_dir,
            vec![
                "-p",
                "--model",
                "opus",
                "--output-format",
                "stream-json",
                "--verbose",
                "--add-dir",
                "/tmp/extra1",
                "/tmp/extra2",
            ]
        );

        let stripped_all = strip_claude_permission_flags(&args, true);
        assert_eq!(
            stripped_all,
            vec![
                "-p",
                "--model",
                "opus",
                "--output-format",
                "stream-json",
                "--verbose",
            ]
        );

        let mut with_unknown = args.clone();
        with_unknown.push("--unknown-widener".to_string());
        with_unknown.push("foo".to_string());
        with_unknown.push("--input-format=stream-json".to_string());
        with_unknown.push("--no-session-persistence".to_string());
        assert_eq!(
            filter_claude_allowlisted_args(&with_unknown),
            vec![
                "-p",
                "--model",
                "opus",
                "--output-format",
                "stream-json",
                "--verbose",
                "--input-format=stream-json",
                "--no-session-persistence",
            ]
        );
    }

    #[test]
    fn orchestrator_mode_generates_strict_settings_and_denies_approve_and_arbitrary_bash() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let state_db = tmp.path().join("state/tau.sqlite");
        let fake_tau = tmp.path().join("bin/tau");

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--model", "opus", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits"]

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.main.permissions]
mode = "orchestrator"
worker_mode = "trusted"
[profiles.main.worker_permissions]
mode = "trusted"
extra_dirs = ["{}"]
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
            state_db.display(),
            ws.display(),
            tmp.path().join("repo").display(),
        ));

        let profile = &cfg.raw.profiles["main"];
        let backend = &cfg.raw.backends["claude_pro"];
        let plan = resolve_claude_plan_for_turn(
            &cfg,
            "main",
            profile,
            "claude_pro",
            backend,
            false,
            None,
            Some(&fake_tau),
        )
        .unwrap()
        .expect("orchestrator plan");

        assert_eq!(plan.mode, AgyPermissionMode::Orchestrator);
        assert!(plan.strict_mcp_config);
        assert!(!plan.restricted);
        assert!(plan.extra_dirs.is_empty());

        let settings_arg = plan.sync_settings_file().unwrap();
        let flags = plan.build_cli_flags(&settings_arg);
        assert!(flags.windows(2).any(|w| w == ["--permission-mode", "dontAsk"]));
        assert!(flags.windows(2).any(|w| w == ["--permission-prompts", "none"]));
        assert!(flags.windows(2).any(|w| w == ["--setting-sources", ""]));
        assert!(flags.iter().any(|f| f == "--strict-mcp-config"));
        assert!(!flags.iter().any(|f| f == "--bare"));
        assert!(!flags.iter().any(|f| f == "bypassPermissions"));

        let parsed: Value = serde_json::from_str(&plan.settings_json).unwrap();
        assert_eq!(parsed["disableAllHooks"], Value::Bool(true));

        let allow = parsed["permissions"]["allow"].as_array().unwrap();
        let deny = parsed["permissions"]["deny"].as_array().unwrap();
        let has_allow = |s: &str| allow.iter().any(|v| v.as_str() == Some(s));
        let has_deny = |s: &str| deny.iter().any(|v| v.as_str() == Some(s));

        // Bare whole-filesystem Read/Glob/Grep MUST NOT be emitted; scoped to workspace instead.
        assert!(!has_allow("Read"));
        assert!(!has_allow("Glob"));
        assert!(!has_allow("Grep"));
        let ws_pat = claude_abs_path_pattern(&ws);
        assert!(has_allow(&format!("Read({ws_pat})")));
        assert!(has_allow(&format!("Read({ws_pat}/**)")));
        assert!(has_allow(&format!("Glob({ws_pat}/**)")));
        assert!(has_allow(&format!("Grep({ws_pat}/**)")));
        assert!(has_allow(&format!(
            "Write({})",
            claude_abs_path_pattern(&ws.join("MEMORY.md"))
        )));
        assert!(has_allow(&format!(
            "Edit({})",
            claude_abs_path_pattern(&ws.join("STATE.md"))
        )));
        assert!(has_allow(&format!(
            "Write({}/**)",
            claude_abs_path_pattern(&ws.join("memory"))
        )));
        assert!(has_allow("Bash(tau status)"));
        assert!(has_allow("Bash(tau delegate *)"));
        assert!(has_allow(&format!("Bash({} status)", fake_tau.display())));
        assert!(has_allow("Bash(tau board list)"));
        // Bare `tau board *` and `tau board approve` MUST NOT be allowed.
        assert!(!has_allow("Bash(tau board *)"));
        assert!(!has_allow("Bash(tau board approve)"));
        assert!(!has_allow("Bash(tau board approve *)"));
        // Explicit denies block approve (incl. flag-first), dangerous report flags, and arbitrary bash.
        assert!(has_deny("Bash(tau board approve*)"));
        assert!(has_deny("Bash(tau browser setup)"));
        assert!(has_deny("Bash(tau browser setup *)"));
        assert!(has_deny("Bash(tau -c * browser setup*)"));
        assert!(has_deny("Bash(tau --config * browser setup*)"));
        assert!(has_deny("Bash(tau --config=* browser setup*)"));
        assert!(!has_deny("Bash(tau browser --config * setup*)"));
        assert!(!has_deny("Bash(tau browser -c * setup*)"));
        assert!(has_deny("Bash(tau board --db * approve*)"));
        assert!(has_deny("Bash(tau board --db=* approve*)"));
        assert!(has_deny("Bash(tau -c * board approve*)"));
        // A comment that merely mentions "approve" is not caught by a gap glob (card-7e12979c).
        assert!(!has_deny("Bash(tau board * approve*)"));
        assert!(has_allow("Bash(tau board comment *)"));
        assert!(has_allow("Bash(tau board create *)"));
        assert!(has_allow("Bash(tau heal run)"));
        assert!(has_allow("Bash(tau check-config)"));
        assert!(has_allow("Bash(tau sync-docs)"));
        assert!(has_allow("Bash(tau update --check)"));
        assert!(!has_allow("Bash(tau update)"));
        assert!(!has_allow("Bash(tau update *)"));
        assert!(!has_deny("Bash(tau report *--confirm*)"));
        assert!(!has_deny("Bash(tau report *--observed-file*)"));
        assert!(has_deny("Bash(tau report *--repo*)"));
        assert!(has_deny("Bash(tau update --rollback*)"));
        assert!(has_deny("Bash(tau update *--rollback*)"));
        assert!(has_deny("Bash(rm *)"));
        assert!(has_deny("Bash(bash *)"));
        assert!(has_deny("Bash(git *)"));

        // Verify parity with `check_orchestrator_tau_command_line` on flag-first evasion.
        assert_eq!(
            check_orchestrator_tau_command_line("tau board --db /tmp/b.sqlite approve c1", &[]),
            OrchestratorCommandCheck::DisallowedTauSubcommand("board approve".to_string())
        );

        // Verify dynamic home/state/etc denies exist (never hardcoded username).
        assert!(has_deny(&format!(
            "Read({}/**)",
            claude_abs_path_pattern(state_db.parent().unwrap())
        )));
        assert!(has_deny("Read(//etc/**)"));
        if let Some(home) = resolve_process_home() {
            for rel in SENSITIVE_HOME_DIRS {
                let pat = format!("{}/**", claude_abs_path_pattern(&home.join(rel)));
                assert!(has_deny(&format!("Read({pat})")), "missing Read deny for {rel}");
                assert!(has_deny(&format!("Write({pat})")), "missing Write deny for {rel}");
            }
            for rel in SENSITIVE_HOME_FILES {
                let pat = claude_abs_path_pattern(&home.join(rel));
                assert!(has_deny(&format!("Read({pat})")), "missing Read deny for {rel}");
            }
        }
    }

    #[test]
    fn trusted_worker_mode_uses_bypass_permissions_and_add_dir() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let repo = tmp.path().join("repo");
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&state_dir).unwrap();

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--model", "opus", "--permission-mode", "acceptEdits"]

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.main.permissions]
mode = "orchestrator"
[profiles.main.worker_permissions]
mode = "trusted"
extra_dirs = ["{}"]
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
            state_dir.join("tau.sqlite").display(),
            ws.display(),
            repo.display(),
        ));

        let plan = resolve_claude_plan_for_turn(
            &cfg,
            "main",
            &cfg.raw.profiles["main"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            true,
            None,
            None,
        )
        .unwrap()
        .expect("trusted worker plan");

        assert_eq!(plan.mode, AgyPermissionMode::Trusted);
        assert!(plan.extra_dirs.contains(&repo));
        assert!(plan.extra_dirs.contains(&state_dir));
        // Owner-only tau denies (`board approve`, `heal revert`) apply to Trusted workers too,
        // while `tau browser setup`, `tau report --confirm`, `tau report --observed-file`, and
        // `tau report --repo coyotespike/tau` are allowed (non-default `--repo` is enforced by `report.rs`).
        assert!(plan.deny_rules.contains(&"Bash(tau board approve*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau heal revert*)".to_string()));
        assert!(
            !plan.deny_rules.iter().any(|r| r.contains("--repo")),
            "Trusted workers must not be statically blocked from `--repo coyotespike/tau`: {:?}",
            plan.deny_rules
        );
        assert!(
            !plan.deny_rules.iter().any(|r| r.contains("--confirm")),
            "Trusted workers must be allowed to run zero-PII `tau report --confirm`: {:?}",
            plan.deny_rules
        );
        assert!(
            !plan
                .deny_rules
                .iter()
                .any(|r| r.contains("--observed-file")),
            "Trusted workers must be allowed to run `tau report --observed-file`: {:?}",
            plan.deny_rules
        );
        assert!(
            !plan
                .deny_rules
                .iter()
                .any(|r| r.contains("browser setup")),
            "Trusted workers must be allowed to run `tau browser setup`: {:?}",
            plan.deny_rules
        );

        let settings_arg = plan.sync_settings_file().unwrap();
        let flags = plan.build_cli_flags(&settings_arg);
        assert!(flags
            .windows(2)
            .any(|w| w == ["--permission-mode", "bypassPermissions"]));
        assert!(flags.windows(2).any(|w| w == ["--setting-sources", ""]));
        assert!(flags
            .windows(2)
            .any(|w| w == ["--add-dir", repo.to_string_lossy().as_ref()]));
        assert!(flags
            .windows(2)
            .any(|w| w == ["--add-dir", state_dir.to_string_lossy().as_ref()]));
        assert!(!flags.iter().any(|f| f == "--bare"));
        assert!(!flags.iter().any(|f| f == "--restricted"));

        let parsed: Value = serde_json::from_str(&plan.settings_json).unwrap();
        assert_eq!(parsed["disableAllHooks"], Value::Bool(true));
    }

    #[test]
    fn managed_mode_translates_paths_commands_and_denies() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let docs = tmp.path().join("docs");
        let out_dir = tmp.path().join("out");
        std::fs::create_dir_all(&ws).unwrap();

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]

[profiles.managed_prof]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.managed_prof.permissions]
mode = "managed"
extra_dirs = ["{}"]
read_paths = ["{}"]
write_paths = ["{}"]
allowed_commands = ["cargo test"]
deny = ["command(rm -rf*)"]
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws.display(),
            docs.display(),
            docs.display(),
            out_dir.display(),
        ));

        let plan = resolve_claude_plan_for_turn(
            &cfg,
            "managed_prof",
            &cfg.raw.profiles["managed_prof"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            false,
            None,
            None,
        )
        .unwrap()
        .expect("managed plan");

        assert_eq!(plan.mode, AgyPermissionMode::Managed);
        let flags = plan.build_cli_flags("/tmp/m.json");
        assert!(flags.windows(2).any(|w| w == ["--permission-mode", "dontAsk"]));
        assert!(flags.windows(2).any(|w| w == ["--permission-prompts", "none"]));
        assert!(flags
            .windows(2)
            .any(|w| w == ["--add-dir", docs.to_string_lossy().as_ref()]));

        assert!(plan.allow_rules.contains(&"Bash(cargo test)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(cargo test *)".to_string()));
        assert!(plan
            .allow_rules
            .contains(&format!("Read({})", claude_abs_path_pattern(&docs))));
        assert!(plan
            .allow_rules
            .contains(&format!("Write({})", claude_abs_path_pattern(&out_dir))));
        assert!(plan.deny_rules.contains(&"Bash(rm -rf*)".to_string()));
        // Managed mode seeds safe board/heal/report/check-config/sync-docs/update --check
        // while keeping owner-only denies strictly intact.
        assert!(plan.allow_rules.contains(&"Bash(tau board list)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(tau board create *)".to_string()));
        assert!(!plan.allow_rules.contains(&"Bash(tau board *)".to_string()));
        assert!(!plan.allow_rules.iter().any(|r| r.contains("board approve")));
        assert!(plan.allow_rules.contains(&"Bash(tau heal run)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(tau report)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(tau check-config)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(tau sync-docs)".to_string()));
        assert!(plan.allow_rules.contains(&"Bash(tau update --check)".to_string()));
        assert!(!plan.allow_rules.contains(&"Bash(tau update *)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau board approve*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau heal revert*)".to_string()));
        assert!(!plan.deny_rules.iter().any(|r| r.contains("--confirm")));
        assert!(!plan.deny_rules.iter().any(|r| r.contains("--observed-file")));
        assert!(plan.deny_rules.contains(&"Bash(tau report *--repo*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau update --rollback*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau browser setup)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau browser setup *)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau -c * browser setup*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau --config * browser setup*)".to_string()));
        assert!(plan.deny_rules.contains(&"Bash(tau --config=* browser setup*)".to_string()));
    }

    #[test]
    fn worker_inherits_profile_locked_merges_profile_deny_and_skips_board_dir() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let board_dir = tmp.path().join("board-only");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&board_dir).unwrap();

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[kanban]
mode = "live"
board_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]

[profiles.locked_prof]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.locked_prof.permissions]
mode = "locked"
deny = ["command(curl *)"]
[profiles.locked_prof.worker_permissions]
mode = "trusted"

[profiles.orch_prof]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.orch_prof.permissions]
mode = "orchestrator"
deny = ["command(wget *)"]
[profiles.orch_prof.worker_permissions]
mode = "trusted"
deny = ["command(nc *)"]
"#,
            tmp.path().join("state/tau.sqlite").display(),
            board_dir.join("board.sqlite").display(),
            ws.display(),
            ws.display(),
        ));

        let locked_w = resolve_claude_plan_for_turn(
            &cfg,
            "locked_prof",
            &cfg.raw.profiles["locked_prof"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            true,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(locked_w.mode, AgyPermissionMode::Locked);
        assert!(locked_w.deny_rules.contains(&"Bash(curl *)".to_string()));

        let orch_w = resolve_claude_plan_for_turn(
            &cfg,
            "orch_prof",
            &cfg.raw.profiles["orch_prof"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            true,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(orch_w.mode, AgyPermissionMode::Trusted);
        assert!(orch_w.deny_rules.contains(&"Bash(wget *)".to_string()));
        assert!(orch_w.deny_rules.contains(&"Bash(nc *)".to_string()));
        assert!(!orch_w.extra_dirs.contains(&board_dir));
    }

    #[test]
    fn path_rules_escape_metachars_reject_relative_and_hash_settings_filenames() {
        assert!(try_claude_abs_path_pattern(Path::new("rel/path")).is_err());
        assert_eq!(
            try_claude_abs_path_pattern(Path::new("/tmp/a*b?c(d)")).unwrap(),
            "//tmp/a\\*b\\?c\\(d\\)"
        );

        let tmp = TempDir::new().unwrap();
        let ws1 = tmp.path().join("ws1");
        let ws2 = tmp.path().join("ws2");
        std::fs::create_dir_all(&ws1).unwrap();
        std::fs::create_dir_all(&ws2).unwrap();

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p"]

[profiles."a.b"]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles."a.b".permissions]
mode = "orchestrator"

[profiles."a_b"]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles."a_b".permissions]
mode = "orchestrator"
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws1.display(),
            ws2.display(),
        ));

        let p1 = resolve_claude_plan_for_turn(
            &cfg,
            "a.b",
            &cfg.raw.profiles["a.b"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            false,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        let p2 = resolve_claude_plan_for_turn(
            &cfg,
            "a_b",
            &cfg.raw.profiles["a_b"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            false,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_ne!(p1.settings_path, p2.settings_path);
    }

    #[test]
    fn locked_and_deny_all_policy_locked_strictly_refuse_bypass_permissions() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--dangerously-skip-permissions", "--permission-mode", "bypassPermissions"]

[profiles.untrusted_peer]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
approval_policy = "deny_all"
policy_locked = true
[profiles.untrusted_peer.permissions]
mode = "trusted"
worker_mode = "trusted"
[profiles.untrusted_peer.worker_permissions]
mode = "trusted"
extra_dirs = ["/tmp/should-not-pass"]
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws.display(),
        ));

        let profile = &cfg.raw.profiles["untrusted_peer"];
        let backend = &cfg.raw.backends["claude_pro"];

        // Both interactive AND worker turns must be forced to Locked!
        for is_worker in [false, true] {
            let plan = resolve_claude_plan_for_turn(
                &cfg,
                "untrusted_peer",
                profile,
                "claude_pro",
                backend,
                is_worker,
                None,
                None,
            )
            .unwrap()
            .expect("locked plan");

            assert_eq!(plan.mode, AgyPermissionMode::Locked);
            assert!(plan.restricted);
            assert!(plan.strict_mcp_config);
            assert!(plan.extra_dirs.is_empty());

            let flags = plan.build_cli_flags("/tmp/locked.json");
            assert!(flags.iter().any(|f| f == "--restricted"));
            assert!(flags.windows(2).any(|w| w == ["--permission-mode", "dontAsk"]));
            assert!(flags.windows(2).any(|w| w == ["--permission-prompts", "none"]));
            assert!(flags.windows(2).any(|w| w == ["--setting-sources", ""]));
            assert!(flags.iter().any(|f| f == "--strict-mcp-config"));
            assert!(!flags.iter().any(|f| f == "bypassPermissions"));
            assert!(!flags.iter().any(|f| f == "--dangerously-skip-permissions"));
            assert!(!flags.iter().any(|f| f == "--add-dir"));

            assert!(plan.deny_rules.contains(&"Bash(*)".to_string()));
            assert!(plan.deny_rules.contains(&"Write(*)".to_string()));
            assert!(plan.deny_rules.contains(&"Edit(*)".to_string()));
            assert!(!plan.allow_rules.contains(&"Read".to_string()));
            let ws_pat = claude_abs_path_pattern(&ws);
            assert!(plan.allow_rules.contains(&format!("Read({ws_pat}/**)")));
            if let Some(home) = resolve_process_home() {
                for rel in SENSITIVE_HOME_DIRS {
                    let pat = format!("{}/**", claude_abs_path_pattern(&home.join(rel)));
                    assert!(plan.deny_rules.contains(&format!("Read({pat})")));
                    assert!(plan.deny_rules.contains(&format!("Write({pat})")));
                }
            }
        }
    }

    #[test]
    fn instruction_doc_resolution_handles_symlink_fallback_escape_empty_and_all_four_modes() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let outside = tmp.path().join("outside");
        let allowed_shared = tmp.path().join("shared-docs");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&allowed_shared).unwrap();

        // 1. Missing both CLAUDE.md and AGENTS.md -> None
        assert_eq!(resolve_workspace_instruction_doc(&ws, &[]), None);

        // 2. Empty AGENTS.md -> None
        let agents = ws.join("AGENTS.md");
        std::fs::write(&agents, "").unwrap();
        assert_eq!(resolve_workspace_instruction_doc(&ws, &[]), None);

        // 3. Non-empty AGENTS.md fallback when CLAUDE.md missing -> canonical AGENTS.md
        std::fs::write(&agents, "# Workspace Rules\nPlain markdown, no tables.\n").unwrap();
        let canon_agents = std::fs::canonicalize(&agents).unwrap();
        assert_eq!(
            resolve_workspace_instruction_doc(&ws, &[]),
            Some(canon_agents.clone())
        );

        // 4. CLAUDE.md -> AGENTS.md symlink inside workspace -> resolves to canonical AGENTS.md
        #[cfg(unix)]
        {
            let claude_link = ws.join("CLAUDE.md");
            std::os::unix::fs::symlink("AGENTS.md", &claude_link).unwrap();
            assert_eq!(
                resolve_workspace_instruction_doc(&ws, &[]),
                Some(canon_agents.clone())
            );

            // 5. Symlink escape outside workspace (and outside allowed_roots) is rejected!
            let secret_outside = outside.join("secret.md");
            std::fs::write(&secret_outside, "TOP SECRET\n").unwrap();
            let escape_ws = tmp.path().join("ws-escape");
            std::fs::create_dir_all(&escape_ws).unwrap();
            std::os::unix::fs::symlink(&secret_outside, escape_ws.join("CLAUDE.md")).unwrap();
            assert_eq!(resolve_workspace_instruction_doc(&escape_ws, &[]), None);

            // Symlink to /etc/hosts (if present) is rejected even if /etc were somehow passed in allowed_roots
            let etc_hosts = Path::new("/etc/hosts");
            if etc_hosts.is_file() {
                let etc_ws = tmp.path().join("ws-etc");
                std::fs::create_dir_all(&etc_ws).unwrap();
                std::os::unix::fs::symlink(etc_hosts, etc_ws.join("CLAUDE.md")).unwrap();
                assert_eq!(
                    resolve_workspace_instruction_doc(&etc_ws, &[PathBuf::from("/etc")]),
                    None
                );
            }

            // Symlink inside explicit allowed_roots succeeds when allowed, fails when empty
            let shared_doc = allowed_shared.join("SHARED_AGENTS.md");
            std::fs::write(&shared_doc, "# Shared Rules\n").unwrap();
            let shared_ws = tmp.path().join("ws-shared");
            std::fs::create_dir_all(&shared_ws).unwrap();
            std::os::unix::fs::symlink(&shared_doc, shared_ws.join("CLAUDE.md")).unwrap();
            assert_eq!(resolve_workspace_instruction_doc(&shared_ws, &[]), None);
            assert_eq!(
                resolve_workspace_instruction_doc(&shared_ws, std::slice::from_ref(&allowed_shared)),
                Some(std::fs::canonicalize(&shared_doc).unwrap())
            );

            // Unreadable file (0000) returns None gracefully (skip assertion if running as root)
            {
                use std::os::unix::fs::PermissionsExt;
                let unrd_ws = tmp.path().join("ws-unreadable");
                std::fs::create_dir_all(&unrd_ws).unwrap();
                let unrd_doc = unrd_ws.join("CLAUDE.md");
                std::fs::write(&unrd_doc, "# Secret\n").unwrap();
                std::fs::set_permissions(&unrd_doc, std::fs::Permissions::from_mode(0o000))
                    .unwrap();
                if std::fs::File::open(&unrd_doc).is_err() {
                    assert_eq!(resolve_workspace_instruction_doc(&unrd_ws, &[]), None);
                }
                // Restore permissions so TempDir cleans up cleanly
                let _ =
                    std::fs::set_permissions(&unrd_doc, std::fs::Permissions::from_mode(0o600));
            }
        }

        // 6. All 4 modes (Orchestrator, Trusted, Managed, Locked) emit --append-system-prompt-file
        //    while keeping --setting-sources "" intact.
        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--model", "opus"]

[profiles.p_orch]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.p_orch.permissions]
mode = "orchestrator"

[profiles.p_trusted]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.p_trusted.permissions]
mode = "trusted"

[profiles.p_managed]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.p_managed.permissions]
mode = "managed"

[profiles.p_locked]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.p_locked.permissions]
mode = "locked"
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws.display(),
            ws.display(),
            ws.display(),
            ws.display(),
        ));

        let backend = &cfg.raw.backends["claude_pro"];
        let expected_str = canon_agents.display().to_string();
        for (prof_name, expected_mode) in [
            ("p_orch", AgyPermissionMode::Orchestrator),
            ("p_trusted", AgyPermissionMode::Trusted),
            ("p_managed", AgyPermissionMode::Managed),
            ("p_locked", AgyPermissionMode::Locked),
        ] {
            let plan = resolve_claude_plan_for_turn(
                &cfg,
                prof_name,
                &cfg.raw.profiles[prof_name],
                "claude_pro",
                backend,
                false,
                None,
                None,
            )
            .unwrap()
            .expect("claude plan");
            assert_eq!(plan.mode, expected_mode);
            assert_eq!(plan.instruction_doc_path, Some(canon_agents.clone()));

            let flags = plan.build_cli_flags("/tmp/s.json");
            assert!(
                flags.windows(2).any(|w| w == ["--setting-sources", ""]),
                "{prof_name}: must preserve --setting-sources \"\""
            );
            assert!(
                flags
                    .windows(2)
                    .any(|w| w[0] == "--append-system-prompt-file" && w[1] == expected_str),
                "{prof_name}: must emit --append-system-prompt-file {expected_str}, got {flags:?}"
            );
        }

        // 7. When workspace has no instruction doc, flag is omitted cleanly.
        let empty_ws = tmp.path().join("empty-ws");
        std::fs::create_dir_all(&empty_ws).unwrap();
        let no_doc_plan = resolve_claude_plan_for_turn(
            &cfg,
            "p_orch",
            &cfg.raw.profiles["p_orch"],
            "claude_pro",
            backend,
            false,
            Some(&empty_ws),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(no_doc_plan.instruction_doc_path, None);
        let no_doc_flags = no_doc_plan.build_cli_flags("/tmp/s.json");
        assert!(no_doc_flags
            .windows(2)
            .any(|w| w == ["--setting-sources", ""]));
        assert!(!no_doc_flags
            .iter()
            .any(|f| f == "--append-system-prompt-file"));
    }

    fn claude_plan_for_mode(
        tmp: &TempDir,
        mode: &str,
        extra_perms: &str,
    ) -> (ManagedClaudePlan, PathBuf) {
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let cfg = parse_resolved(&format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [12345]

[backends.claude_pro]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/usr/local/bin/claude"
args = ["-p", "--output-format", "stream-json", "--verbose"]

[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "claude_pro"
[profiles.main.permissions]
mode = "{mode}"
{extra_perms}
[profiles.main.telegram]
token_env = "TG_TOKEN"
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws.display(),
        ));
        let plan = resolve_claude_managed_plan(
            &cfg,
            "main",
            &cfg.raw.profiles["main"],
            "claude_pro",
            &cfg.raw.backends["claude_pro"],
            None,
            Some(&tmp.path().join("bin/tau")),
        )
        .unwrap()
        .expect("claude plan");
        (plan, ws)
    }

    #[test]
    fn orchestrator_redirects_auto_memory_into_writable_workspace_dir() {
        let tmp = TempDir::new().unwrap();
        let (plan, ws) = claude_plan_for_mode(&tmp, "orchestrator", "");
        let expected = ws.join(CLAUDE_AUTO_MEMORY_SUBDIR);
        assert_eq!(plan.auto_memory_dir.as_deref(), Some(expected.as_path()));

        let parsed: Value = serde_json::from_str(&plan.settings_json).unwrap();
        assert_eq!(
            parsed["autoMemoryDirectory"],
            Value::String(expected.display().to_string())
        );
        assert!(parsed.get("autoMemoryEnabled").is_none());

        // The `~/.claude/**` deny is kept.
        let home = resolve_process_home().expect("test HOME");
        let claude_pat = claude_abs_path_pattern(&home.join(".claude"));
        assert!(plan.deny_rules.contains(&format!("Write({claude_pat}/**)")));

        plan.sync_settings_file().unwrap();
        assert!(expected.is_dir(), "sync must create the auto-memory dir");

        for target in plan.memory_write_targets() {
            for tool in ["Read", "Edit", "Write"] {
                assert_eq!(
                    plan.simulate_file_tool(tool, &target),
                    ClaudeRuleVerdict::Allowed,
                    "{tool} on {} must be allowed",
                    target.display()
                );
            }
        }
    }

    #[test]
    fn auto_memory_dir_is_never_under_a_denied_path() {
        for (mode, extra) in [
            ("orchestrator", ""),
            ("orchestrator", "allow_memory_writes = false"),
            ("locked", ""),
            ("managed", ""),
            ("trusted", ""),
        ] {
            let tmp = TempDir::new().unwrap();
            let (plan, _ws) = claude_plan_for_mode(&tmp, mode, extra);
            let Some(dir) = plan.effective_auto_memory_dir() else {
                assert!(
                    plan.settings_json.contains("\"autoMemoryEnabled\": false"),
                    "{mode}: auto-memory off must be explicit"
                );
                continue;
            };
            for tool in ["Read", "Edit", "Write"] {
                assert_ne!(
                    plan.simulate_file_tool(tool, &dir.join("MEMORY.md")),
                    ClaudeRuleVerdict::Denied,
                    "{mode} {extra}: {tool} on auto-memory dir {} is denied",
                    dir.display()
                );
            }
        }
    }

    #[test]
    fn managed_and_trusted_redirect_auto_memory_only_when_owner_deny_covers_default() {
        let home = resolve_process_home().expect("process home");
        let claude_home = home.join(".claude");
        for mode in ["managed", "trusted"] {
            // Default: tau adds no `~/.claude` deny here, so Claude keeps its own default.
            let tmp = TempDir::new().unwrap();
            let (plan, _ws) = claude_plan_for_mode(&tmp, mode, "");
            assert!(plan.auto_memory_dir.is_none(), "{mode}");
            let default_dir = plan.effective_auto_memory_dir().expect("default on");
            assert!(default_dir.starts_with(&claude_home), "{mode}");

            // Owner deny over `~/.claude`: same workspace redirect as Orchestrator.
            let tmp = TempDir::new().unwrap();
            let deny = format!("deny = [\"write_file({})\"]", claude_home.display());
            let (plan, ws) = claude_plan_for_mode(&tmp, mode, &deny);
            let expected = claude_auto_memory_dir(&ws);
            assert_eq!(plan.auto_memory_dir.as_deref(), Some(expected.as_path()), "{mode}");
            let parsed: Value = serde_json::from_str(&plan.settings_json).unwrap();
            assert_eq!(
                parsed["autoMemoryDirectory"],
                Value::String(expected.display().to_string()),
                "{mode}"
            );
            for tool in ["Read", "Edit", "Write"] {
                assert_ne!(
                    plan.simulate_file_tool(tool, &expected.join("MEMORY.md")),
                    ClaudeRuleVerdict::Denied,
                    "{mode} {tool}"
                );
            }

            // Workspace denied as well: built-in memory is switched off, never left dangling.
            let tmp = TempDir::new().unwrap();
            let ws = tmp.path().join("ws");
            let deny = format!(
                "deny = [\"write_file({})\", \"write_file({})\"]",
                claude_home.display(),
                ws.join("memory").display()
            );
            let (plan, _ws) = claude_plan_for_mode(&tmp, mode, &deny);
            assert!(plan.auto_memory_dir.is_none(), "{mode}");
            assert!(plan.effective_auto_memory_dir().is_none(), "{mode}");
        }
    }

    #[test]
    fn locked_and_memoryless_orchestrator_disable_auto_memory() {
        for (mode, extra) in [
            ("locked", ""),
            ("orchestrator", "allow_memory_writes = false"),
        ] {
            let tmp = TempDir::new().unwrap();
            let (plan, _ws) = claude_plan_for_mode(&tmp, mode, extra);
            let parsed: Value = serde_json::from_str(&plan.settings_json).unwrap();
            assert_eq!(parsed["autoMemoryEnabled"], Value::Bool(false), "{mode}");
            assert!(parsed.get("autoMemoryDirectory").is_none(), "{mode}");
            assert!(plan.auto_memory_dir.is_none());
            assert!(plan.effective_auto_memory_dir().is_none());
        }
    }

    #[test]
    fn simulator_flags_default_auto_memory_path_under_claude_home_deny() {
        // Regression guard for the original bug: without the redirect, the default
        // `~/.claude/projects/<slug>/memory/` is denied by the sensitive-home rules.
        let tmp = TempDir::new().unwrap();
        let (mut plan, ws) = claude_plan_for_mode(&tmp, "orchestrator", "");
        plan.auto_memory_dir = None;
        plan.settings_json = "{}".to_string();
        let home = resolve_process_home().expect("test HOME");
        let default_dir = plan.effective_auto_memory_dir().unwrap();
        assert!(default_dir.starts_with(home.join(".claude")));
        assert!(default_dir.ends_with(Path::new(&claude_project_slug(&ws)).join("memory")));
        assert_eq!(
            plan.simulate_file_tool("Write", &default_dir.join("MEMORY.md")),
            ClaudeRuleVerdict::Denied
        );
        // Outside the workspace and not denied => still not allowed under dontAsk.
        assert_eq!(
            plan.simulate_file_tool("Write", Path::new("/tmp/elsewhere.md")),
            ClaudeRuleVerdict::NotAllowed
        );
    }

    #[test]
    fn glob_match_handles_double_star_single_star_and_escapes() {
        assert!(glob_match(b"/a/b/**", b"/a/b"));
        assert!(glob_match(b"/a/b/**", b"/a/b/c/d.md"));
        assert!(!glob_match(b"/a/b/**", b"/a/bc"));
        assert!(glob_match(b"/a/*.md", b"/a/x.md"));
        assert!(!glob_match(b"/a/*.md", b"/a/x/y.md"));
        assert!(glob_match(br"/a/\(x\)", b"/a/(x)"));
        assert!(!glob_match(br"/a/\*", b"/a/b"));
        assert_eq!(claude_project_slug(Path::new("/u/x/ws.a")), "-u-x-ws-a");
    }
}
