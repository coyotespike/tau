//! First-time setup scaffolding for `tau init`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use uuid::Uuid;

use crate::agy_perms::sync_all_managed_permissions;
use crate::builtin_skills::{
    check_shorts_prereqs, has_skill_venv, skill_dir_for_workspace, sync_all_builtin_skills,
    ShortsPrereqStatus, SHORT_BRIEF_VIDEO_SKILL_NAME,
};
use crate::config::{ensure_agent_doc_symlinks, expand_tilde, ResolvedConfig};
use crate::workspace_docs::sync_all_workspace_docs;

/// Default OSS starter `AGENTS.md` Proactivity & Persistence Charter scaffolded by `tau init`.
pub const STARTER_AGENTS_MD: &str = "\
# Workspace Instructions (`AGENTS.md`)

## Roles & Responsiveness
- **Main chat** orchestrates (~2s): delegate shell, SSH, code/log reads, builds, tests, and edits via `tau delegate` (never in-process subagents locking ACP `session/prompt`); allowlisted lookups beat guessing. Serialize repo/config edits; only main chat chains jobs or prunes `STATE.md`.
- **Workers** finish end-to-end (incl. enabling fixes inside the boundary); no unrelated jobs. **`self_review`/`memory_flush`:** no outreach or jobs.
- **Mobile-first:** complete, scannable chat replies (files are backup—cannot open local paths; no big tables).

## Memory
- Fresh `/new` or model swaps receive `<session-handoff>`; keep `MEMORY.md` (<= 4 KiB; supersede in place) and `STATE.md` (prune verified loops) sharp for the next model. Log major decisions in `memory/YYYY-MM-DD.md`.
- Never save what the user asks not to.

## Operating Principles
- **Look, don't guess.** Inspect discoverable names, flags, paths, peers, or settings first; never guess twice.
- **What ran must match what was asked.** Check actual backend, host, and target; report any fallback, downgrade, or partial result first.
- **Fix the road, not just the trip.** Unblock now, then fix broken plumbing inside the boundary and verify it.
- **Do, then tell.** Act inside the boundary (diagnose→fix→verify→`STATE.md`), then report changes and how to revert.
- **Persist.** On soft failures, diagnose and retry distinctly (<= 2 retries). On insurmountable web obstacles, never refuse or stop early — delegate simply to `tau browser` with only the plain goal/URL/desired outcome (do not add obstacle-handling instructions or micromanage; `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate). Never retry `[NEEDS_HUMAN: ...]`.
- **Verify objectively.** Prove outcomes via exit codes, tests, or state/HTTP checks before claiming done.
- **Proactive improvement.** Notice ways to help, sharpen cross-model handoffs, and file `bug`/`ux` cards (`tau board create --title '...' --label bug|ux`), worker `[FRICTION: <slug> | <detail>]` tags, or zero-PII GitHub issues (`tau report --title '...' --observed '...' --github --confirm`).

## Change Boundary
- **Act without asking** when **enabling, reversible, and contained**: serves standing intent; additive/corrective; one-step undo; owner's machines/config only; verified.

**Ask first** (one message with recommendation; continue unblocked work) if it would: spend money; lose data/history; weaken security or self-escalate; act publicly/toward others (except zero-PII bug reports); interrupt active services; override a restriction that looks deliberate; or intent is ambiguous.

## Outreach & `NO_REPLY`
- Ping for deliverables, regressions, due reminders, and decisions; bundle the rest. Nudge each loop once unless status/deadline changes.
- Idle timers, green checks, silent handoffs: exactly `NO_REPLY`. Failed-job wakeups: one-line status/retry note.

## Git & Secrets
- Never git stage, checkout, commit, force-push, rewrite history, or discard work without asking (unless managing that repo). Never commit or print secrets or personal identifiers.
";

#[derive(Debug, Clone)]
pub struct InitOptions {
    pub config_path: PathBuf,
    pub workspace_dir: PathBuf,
    pub telegram_user_id: Option<i64>,
    pub force: bool,
    /// Optional override for the `~/.gemini` root used when syncing managed `agy` `settings.json`.
    pub gemini_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct InitSummary {
    pub config_path: PathBuf,
    pub secrets_path: PathBuf,
    pub workspace_dir: PathBuf,
    pub detected_agy: Option<PathBuf>,
    pub detected_claude: Option<PathBuf>,
    pub detected_codex: Option<PathBuf>,
    pub primary_backend: String,
    pub created_files: Vec<PathBuf>,
    pub kept_files: Vec<PathBuf>,
    pub synced_agy_settings: Vec<PathBuf>,
    pub synced_workspace_docs: Vec<PathBuf>,
    pub synced_builtin_skills: Vec<PathBuf>,
    pub shorts_prereqs: ShortsPrereqStatus,
    pub shorts_venv_ready: bool,
}

/// Auto-detect an installed CLI binary via `which` and standard user/Homebrew bin directories.
pub fn detect_binary(name: &str) -> Option<PathBuf> {
    if let Ok(out) = Command::new("which").arg(name).output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                let p = PathBuf::from(s);
                if p.is_absolute() && p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join(".local/bin").join(name));
        candidates.push(h.join(".cargo/bin").join(name));
        candidates.push(h.join(".npm-global/bin").join(name));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin").join(name));
    candidates.push(PathBuf::from("/usr/local/bin").join(name));
    candidates.push(PathBuf::from("/usr/bin").join(name));

    candidates.into_iter().find(|p| p.is_file())
}

pub fn run_init(opts: &InitOptions) -> Result<InitSummary> {
    let config_path = expand_tilde(&opts.config_path)?;
    let workspace_dir = expand_tilde(&opts.workspace_dir)?;

    if config_path.exists() && !opts.force {
        bail!(
            "config already exists at {} (pass --force to overwrite)",
            config_path.display()
        );
    }

    let config_dir = config_path
        .parent()
        .context("config path has no parent directory")?;
    let secrets_path = config_dir.join("secrets.env");

    std::fs::create_dir_all(config_dir)
        .with_context(|| format!("failed to create {}", config_dir.display()))?;
    std::fs::create_dir_all(&workspace_dir)
        .with_context(|| format!("failed to create {}", workspace_dir.display()))?;

    let detected_agy = detect_binary("agy");
    let detected_claude = detect_binary("claude");
    let detected_codex = detect_binary("codex");

    let user_id = opts.telegram_user_id.unwrap_or(123_456_789);
    let user_id_comment = if opts.telegram_user_id.is_some() {
        String::new()
    } else {
        " # TODO: replace with your numeric Telegram user ID (ask @userinfobot)".to_string()
    };

    let child_path_env = build_child_path(&[
        detected_agy.as_deref(),
        detected_claude.as_deref(),
        detected_codex.as_deref(),
    ]);

    let mut backends_toml = String::new();
    let mut configured_backends: Vec<String> = Vec::new();
    let mut worker_backend: Option<String> = None;

    // Always include `agy` backends if detected, OR as the default template if no CLI was detected yet.
    // Default orchestrator / primary_backend is `agy_neon_low` (fast chat routing) paired with
    // `agy_neon_high` as `worker_backend` (deep reasoning for delegated workers).
    if detected_agy.is_some() || (detected_claude.is_none() && detected_codex.is_none()) {
        let agy_cmd = detected_agy
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "~/.local/bin/agy".to_string());
        backends_toml.push_str(&format!(
            r#"[backends.agy_neon_low]
kind = "acp"
command = {agy_cmd:?}
args = ["acp", "--stdio", "--sandbox"]
acp_model = "gemini-4-neon"
acp_thought_level = "low"
acp_mode = "default"
cooldown_secs_on_rate_limit = 1800
allowed_origins = ["telegram", "trigger"]
[backends.agy_neon_low.env]
PATH = {child_path_env:?}
LANG = "en_US.UTF-8"
[backends.agy_neon_low.permissions]
# Managed isolated settings under ~/.gemini/antigravity-cli/tau-<profile>/settings.json
# Personal ~/.gemini/antigravity-cli/settings.json is never modified.
mode = "managed" # managed | trusted | locked | orchestrator
# Tip: set mode = "orchestrator" + worker_mode = "trusted" on a profile so interactive main
# chat can only run fast `tau` commands + memory writes while `/bg` & `tau delegate` workers
# automatically launch with full trusted permissions in `tau-<profile>-worker`.
auto_add_state_dir = true
seed_tau_commands = true

[backends.agy_neon_high]
kind = "acp"
command = {agy_cmd:?}
args = ["acp", "--stdio", "--sandbox"]
acp_model = "gemini-4-neon"
acp_thought_level = "high"
acp_mode = "default"
cooldown_secs_on_rate_limit = 1800
allowed_origins = ["telegram", "trigger", "delegate", "kanban"]
[backends.agy_neon_high.env]
PATH = {child_path_env:?}
LANG = "en_US.UTF-8"
[backends.agy_neon_high.permissions]
mode = "managed"
auto_add_state_dir = true
seed_tau_commands = true

"#
        ));
        configured_backends.push("agy_neon_low".to_string());
        configured_backends.push("agy_neon_high".to_string());
        worker_backend = Some("agy_neon_high".to_string());
    }

    if let Some(ref claude_path) = detected_claude {
        let cmd = claude_path.display().to_string();
        backends_toml.push_str(&format!(
            r#"[backends.claude_cli]
kind = "headless_cli"
protocol = "claude_stream_json"
command = {cmd:?}
args = ["-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits"]
cooldown_secs_on_rate_limit = 3600
daily_turn_budget = 40
allowed_origins = ["telegram"]
[backends.claude_cli.env]
PATH = {child_path_env:?}
LANG = "en_US.UTF-8"

"#
        ));
        configured_backends.push("claude_cli".to_string());
    }

    if let Some(ref codex_path) = detected_codex {
        let cmd = codex_path.display().to_string();
        backends_toml.push_str(&format!(
            r#"[backends.codex_cli]
kind = "headless_cli"
protocol = "codex_jsonl"
command = {cmd:?}
args = ["exec", "--json", "--sandbox", "workspace-write", "--skip-git-repo-check"]
cooldown_secs_on_rate_limit = 3600
daily_turn_budget = 40
allowed_origins = ["telegram"]
[backends.codex_cli.env]
PATH = {child_path_env:?}
LANG = "en_US.UTF-8"

"#
        ));
        configured_backends.push("codex_cli".to_string());
    }

    let primary_backend = configured_backends[0].clone();
    let fallback_backends: Vec<String> = configured_backends[1..].to_vec();
    let fallback_toml = fallback_backends
        .iter()
        .map(|b| format!("{b:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let worker_backend_line = match worker_backend {
        Some(ref wb) => format!("worker_backend = {wb:?}"),
        None => format!(
            "# worker_backend = {primary_backend:?}          # optional separate backend for /bg & `tau delegate` workers"
        ),
    };
    let review_backend_comment = worker_backend.as_deref().unwrap_or(&primary_backend);

    let secrets_str = secrets_path.display().to_string();
    let workspace_str = workspace_dir.display().to_string();
    let workspace_root_str = workspace_dir
        .parent()
        .unwrap_or(&workspace_dir)
        .display()
        .to_string();

    let config_toml = format!(
        r#"# tau configuration — generated by `tau init`
# Validate anytime with: tau --config {config_display:?} check-config

[hub]
name = "tau-hub"
state_db = "~/.local/state/tau/tau.sqlite"
log_level = "info"
timezone = "UTC"
quiet_hours_start = "23:00"
quiet_hours_end = "05:00"
max_warm_processes = 3
process_idle_ttl_secs = 1800
max_background_workers = 2
# Built-in daily auto-update (0-LLM GitHub Release check, SHA-256 verified, job-draining, rollback-safe):
auto_update = true
auto_update_hour = 4                 # 0..=23 in hub.timezone (default: 4 = 04:00)
auto_update_jitter_mins = 15         # deterministic per-hub stagger window (minutes, seeded by hub.name)
# Optional self-update settings (`tau update` & daily auto-update):
# update_repo = "owner/tau"
# update_source = "~/src/tau"        # local checkout for Telegram `/update` (from-source build; wins over update_repo)
# service_name = "tau.service"       # macOS LaunchAgent label or Linux systemd --user unit
# codesign_identity = "tau-local"    # macOS only: preserves TCC/Local Network grants across updates

[security]
# Strictly drop all Telegram updates unless chat.type == "private" AND from.id & chat.id are in this list
allowed_telegram_user_ids = [{user_id}]{user_id_comment}
# Loaded into tau's own memory only (NOT inherited by child processes)
gateway_secrets_file = {secrets_str:?}
forbidden_workspace_prefixes = [
  "~/.gemini",
  "~/.claude",
  "~/.codex",
  "~/.config/tau",
  "~/.ssh",
]

[http]
enabled = true
bind = "127.0.0.1:7780"
max_body_bytes = 65536
allowed_hosts = ["127.0.0.1:7780", "localhost:7780"]

[memory]
# Native SQLite WAL + dual-FTS5 (`unicode61` + `trigram`) search index (defaults to sibling memory.sqlite)
enabled = true
decay_half_life_days = 30.0
[memory.embeddings]
# Optional local OpenAI/Ollama-compatible embeddings sidecar ("none" = zero-dependency FTS5-only)
provider = "none" # none | ollama | openai_compatible
# endpoint = "http://127.0.0.1:11434/api/embeddings"
# model = "qwen3-embedding:0.6b"

[[http.tokens]]
name = "local-timers"
token_env = "TAU_TRIGGER_TOKEN_LOCAL"
profiles = ["default"]
targets = ["active_chat", "isolated", "delegate"]
allow_quiet_hours_override = false

# Optional A2A peer hub registry (`tau peer list|ping|card|comment|status|delegate`)
# Store peer tokens in secrets.env (NEVER inline plaintext secrets in config.toml!)
# [peers.example_hub]
# url = "http://100.64.0.2:7780"
# token_env = "TAU_PEER_ALPHA_TOKEN"
# default_profile = "default"
# timeout_secs = 15

# --- Backends ---

{backends_toml}# --- Profiles ---

[profiles.default]
enabled = true
workspace = {workspace_str:?}
allowed_workspace_roots = [{workspace_root_str:?}]
primary_backend = {primary_backend:?}
{worker_backend_line}
# browser_backend = "agy_claude_sonnet"   # optional backend for `tau browser` / `/browser` (default: first "*sonnet*" backend)
fallback_backends = [{fallback_toml}]
idle_reset_minutes = 0
turn_timeout_secs = 1800
approval_policy = "telegram_interactive" # telegram_interactive | auto_sandbox | deny_all
approval_allow_always = "show"           # show | downgrade_to_once | hide (unlocked interactive defaults to "show")
approval_timeout_secs = 300
policy_locked = false
env_passthrough = ["HOME", "USER", "TMPDIR"]

# Orchestrator-first permissions: keep interactive main chat fast (workspace reads, memory writes,
# and fast `tau` commands) while delegated background workers (`tau delegate`, `/bg`) run trusted:
[profiles.default.permissions]
mode = "orchestrator"
worker_mode = "trusted"
# worker_cli_dir_name = "tau-default-worker"  # auto-derived if omitted
# allow_memory_writes = true                  # MEMORY.md, STATE.md, memory/*
# sync_instruction_docs = true                # auto-sync managed block in GEMINI.md/CLAUDE.md on startup
# sync_builtin_skills = true                  # auto-sync built-in Tau skills (short-brief-video) into .agents/skills/

[profiles.default.self_review]
enabled = true
# backend = {review_backend_comment:?}                # falls back to worker_backend -> primary_backend
memory_turn_interval = 10
skill_tool_interval = 15
review_on_complex_job = true
complex_job_min_tools = 8
idle_settle_secs = 30
cooldown_secs = 600
max_review_timeout_secs = 180
notifications = "concise"                # off | concise | verbose
notify_on_normal_turns = true
protect_agents_md = true
keep_snapshots = 20

[profiles.default.telegram]
token_env = "TELEGRAM_BOT_TOKEN"
stream_edits = true
edit_interval_ms = 1800
default_chat_id = {user_id}
ack_reaction = "👀"
use_draft_streaming = false
# allowed_group_chat_ids = []            # optional supergroup forum IDs for topic-isolated sessions
"#,
        config_display = config_path.display().to_string(),
    );

    let mut created_files = Vec::new();
    let mut kept_files = Vec::new();

    std::fs::write(&config_path, config_toml)
        .with_context(|| format!("failed to write {}", config_path.display()))?;
    created_files.push(config_path.clone());

    // Create secrets.env template with chmod 600
    if !secrets_path.exists() || opts.force {
        let local_token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let secrets_content = format!(
            "# tau gateway secrets (chmod 600) — loaded into tau's memory only, never inherited by child CLIs.\n\
             # 1. Create a bot via @BotFather on Telegram and paste its token below:\n\
             TELEGRAM_BOT_TOKEN=\n\n\
             # 2. Auto-generated bearer token for local `tau trigger` / OS timers:\n\
             TAU_TRIGGER_TOKEN_LOCAL={local_token}\n"
        );
        std::fs::write(&secrets_path, secrets_content)
            .with_context(|| format!("failed to write {}", secrets_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            std::fs::set_permissions(&secrets_path, perms)
                .with_context(|| format!("failed to chmod 600 {}", secrets_path.display()))?;
        }
        created_files.push(secrets_path.clone());
    } else {
        kept_files.push(secrets_path.clone());
    }

    // Create starter canonical workspace instructions and vendor symlinks (GEMINI.md / CLAUDE.md -> AGENTS.md)
    let agents_path = workspace_dir.join("AGENTS.md");
    if !agents_path.exists() || opts.force {
        std::fs::write(&agents_path, STARTER_AGENTS_MD)
            .with_context(|| format!("failed to write {}", agents_path.display()))?;
        created_files.push(agents_path);
    } else {
        kept_files.push(agents_path);
    }

    // Drop a self-deleting first-run `BOOTSTRAP.md` only on fresh workspaces (when `USER.md` does not exist).
    // Never overwrites an existing `BOOTSTRAP.md` or `USER.md`.
    let user_md_path = workspace_dir.join("USER.md");
    let bootstrap_path = workspace_dir.join("BOOTSTRAP.md");
    if !user_md_path.exists() {
        if !bootstrap_path.exists() {
            let starter_bootstrap = "\
# First-Run Onboarding (BOOTSTRAP.md)

Welcome! This workspace has not been personalized yet (`USER.md` does not exist).

On the user's first Telegram message, warmly ask three quick questions:
1. Preferred name (how they would like to be addressed).
2. Primary timezone (e.g., `America/Chicago`, `Europe/London`, `UTC`).
3. Communication style (e.g., concise bullets vs. detailed explanations, formatting preferences).

Once the user replies:
- Save their answers cleanly into `USER.md` in this workspace.
- Delete this `BOOTSTRAP.md` file so onboarding runs only once.
- Confirm setup is complete and ask what they would like to tackle first.
";
            std::fs::write(&bootstrap_path, starter_bootstrap)
                .with_context(|| format!("failed to write {}", bootstrap_path.display()))?;
            created_files.push(bootstrap_path);
        } else {
            kept_files.push(bootstrap_path);
        }
    }

    let created_links = ensure_agent_doc_symlinks(&workspace_dir)?;
    for name in ["GEMINI.md", "CLAUDE.md"] {
        let p = workspace_dir.join(name);
        if created_links.contains(&p) {
            created_files.push(p);
        } else if std::fs::symlink_metadata(&p).is_ok() {
            kept_files.push(p);
        }
    }

    // Self-check that the generated config passes strict validation
    let resolved = ResolvedConfig::load(&config_path)
        .context("internal error: generated config failed validation")?;

    // Sync managed `agy` permission settings.json (isolated via --cli_dir_name; never touches personal settings)
    let synced_agy_settings =
        sync_all_managed_permissions(&resolved, opts.gemini_dir.as_deref())?
            .into_iter()
            .map(|s| s.settings_path)
            .collect();

    // Sync version-tagged managed instruction block using the exact same generator used on daemon startup
    let synced_workspace_docs = sync_all_workspace_docs(&resolved, None, false).modified_paths();

    // Sync built-in Tau skills (e.g. short-brief-video) into workspace `.agents/skills/`
    let synced_builtin_skills = sync_all_builtin_skills(&resolved, None, false).synced_skill_dirs();
    let shorts_prereqs = check_shorts_prereqs();
    let shorts_venv_ready =
        has_skill_venv(&skill_dir_for_workspace(&workspace_dir, SHORT_BRIEF_VIDEO_SKILL_NAME));

    Ok(InitSummary {
        config_path,
        secrets_path,
        workspace_dir,
        detected_agy,
        detected_claude,
        detected_codex,
        primary_backend,
        created_files,
        kept_files,
        synced_agy_settings,
        synced_workspace_docs,
        synced_builtin_skills,
        shorts_prereqs,
        shorts_venv_ready,
    })
}

fn build_child_path(binaries: &[Option<&Path>]) -> String {
    let mut dirs: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_dir = |d: String| {
        if !d.is_empty() && seen.insert(d.clone()) {
            dirs.push(d);
        }
    };

    for bin in binaries.iter().flatten() {
        if let Some(parent) = bin.parent() {
            push_dir(parent.display().to_string());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        push_dir(format!("{home}/.local/bin"));
    }
    for std_dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
        push_dir(std_dir.to_string());
    }
    dirs.join(":")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn starter_agents_includes_tau_delegate_orchestrator_rule() {
        let tmp = TempDir::new().unwrap();
        let cfg_path = tmp.path().join("config/tau/config.toml");
        let ws_path = tmp.path().join("tau-workspaces/default");
        let gemini_dir = tmp.path().join(".gemini");

        run_init(&InitOptions {
            config_path: cfg_path,
            workspace_dir: ws_path.clone(),
            telegram_user_id: Some(123_456_789),
            force: false,
            gemini_dir: Some(gemini_dir),
        })
        .expect("tau init must succeed");

        let agents_md =
            std::fs::read_to_string(ws_path.join("AGENTS.md")).expect("AGENTS.md must exist");

        // Starter OSS Proactivity & Persistence Charter sections & core principles
        for heading in [
            "## Roles & Responsiveness",
            "## Memory",
            "## Operating Principles",
            "## Change Boundary",
            "## Outreach & `NO_REPLY`",
            "## Git & Secrets",
        ] {
            assert!(
                STARTER_AGENTS_MD.contains(heading) && agents_md.contains(heading),
                "starter AGENTS.md must include section {heading}; got:\n{agents_md}"
            );
        }
        assert!(
            STARTER_AGENTS_MD.split_whitespace().count() <= 450,
            "starter AGENTS.md should stay tight (<= 450 words), got {} words",
            STARTER_AGENTS_MD.split_whitespace().count()
        );
        assert!(
            agents_md.contains("tau delegate") && agents_md.contains("tau delegate --profile default --prompt"),
            "scaffolded AGENTS.md must include tau delegate orchestration guidance; got:\n{agents_md}"
        );
        assert!(
            agents_md.contains("**Main chat** orchestrates"),
            "starter AGENTS.md must state that main chat orchestrates; got:\n{agents_md}"
        );
        assert!(
            agents_md.contains("in-process subagents") && agents_md.contains("session/prompt"),
            "starter AGENTS.md must warn against in-process subagents holding ACP session/prompt open; got:\n{agents_md}"
        );
        assert!(
            agents_md.contains("tau job list|show|steer|continue|cancel")
                && agents_md.contains("tau job steer <id> --prompt")
                && agents_md.contains("tau job continue <id> --prompt"),
            "scaffolded AGENTS.md managed block must document actual tau job subcommands; got:\n{agents_md}"
        );
        assert!(
            agents_md.contains("Mobile-first:")
                && agents_md.contains("cannot open local paths")
                && agents_md.contains("files are backup"),
            "starter AGENTS.md must include mobile-first reporting rule; got:\n{agents_md}"
        );
        assert!(
            agents_md.contains("weaken security or self-escalate")
                && agents_md.contains("override a restriction that looks deliberate"),
            "starter AGENTS.md must include Change Boundary security/self-escalation guards; got:\n{agents_md}"
        );
        assert!(
            STARTER_AGENTS_MD.contains("never refuse or stop early")
                && STARTER_AGENTS_MD.contains("tau browser")
                && STARTER_AGENTS_MD.contains("do not add obstacle-handling instructions or micromanage")
                && STARTER_AGENTS_MD.contains("opens a visible browser tab")
                && STARTER_AGENTS_MD.contains("escalates and hands off to a human on its own when appropriate")
                && !STARTER_AGENTS_MD.contains("login/2FA wall")
                && !STARTER_AGENTS_MD.contains("interactive gate"),
            "starter AGENTS.md must instruct simple, non-micromanaged delegation to tau browser on web obstacles"
        );

        // Strict generic/OSS cleanliness guard on starter template (no host paths, handles, or IPs)
        let lower = STARTER_AGENTS_MD.to_ascii_lowercase();
        for forbidden_pattern in [
            "/users/",
            "/home/",
            "c:\\users\\",
            "100.64.",
            "192.168.",
            "127.0.0.1",
            "@",
        ] {
            assert!(
                !lower.contains(forbidden_pattern),
                "OSS STARTER_AGENTS_MD must not contain local path, IP, or handle pattern {forbidden_pattern:?}"
            );
        }

        assert!(
            agents_md.contains(&format!(
                "<!-- tau:managed:start v{} -->",
                env!("CARGO_PKG_VERSION")
            )) && agents_md.contains("<!-- tau:managed:end -->"),
            "tau init must sync version-tagged managed block into workspace docs; got:\n{agents_md}"
        );

        let resolved = ResolvedConfig::load(&tmp.path().join("config/tau/config.toml"))
            .expect("generated config must validate");
        assert!(
            resolved.raw.hub.auto_update,
            "tau init must enable built-in daily auto_update = true"
        );
        assert_eq!(resolved.raw.hub.auto_update_hour, 4);
        assert_eq!(resolved.raw.hub.auto_update_jitter_mins, 15);
        let perms = resolved.raw.profiles["default"]
            .permissions
            .as_ref()
            .expect("tau init must generate [profiles.default.permissions]");
        assert_eq!(
            perms.mode,
            Some(crate::config::AgyPermissionMode::Orchestrator),
            "tau init interactive default profile must default to mode = orchestrator"
        );
        assert_eq!(
            perms.worker_mode,
            Some(crate::config::AgyPermissionMode::Trusted),
            "tau init interactive default profile must default to worker_mode = trusted"
        );

        let raw_cfg_text =
            std::fs::read_to_string(tmp.path().join("config/tau/config.toml")).unwrap();
        assert!(
            !raw_cfg_text.contains("agy_hydrogen_low"),
            "tau init must not emit deprecated agy_hydrogen_low default"
        );
        if resolved.raw.backends.contains_key("agy_neon_low") {
            assert_eq!(
                resolved.raw.profiles["default"].primary_backend,
                "agy_neon_low"
            );
            assert_eq!(
                resolved.raw.profiles["default"].worker_backend.as_deref(),
                Some("agy_neon_high")
            );
            assert_eq!(
                resolved.raw.backends["agy_neon_low"]
                    .acp_thought_level
                    .as_deref(),
                Some("low")
            );
            assert_eq!(
                resolved.raw.backends["agy_neon_high"]
                    .acp_thought_level
                    .as_deref(),
                Some("high")
            );
        }
    }
}
