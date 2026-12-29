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
    expand_tilde_str, AgyPermissionMode, AgyPermissionsConfig, BackendConfig, BackendKind,
    ProfileConfig, ResolvedConfig,
};

/// Fast, non-blocking `tau` subcommands allowlisted in `mode = "orchestrator"` (`consult` is a
/// single read-only second-opinion turn run by the hub, not a worker; `update` is restricted to
/// read-only `--check`).
/// Also used as the single source of truth for `TAU_SEED_SUBCOMMANDS` and the generated managed
/// workspace doc block so the three can never drift apart.
pub const ORCHESTRATOR_TAU_SUBCOMMANDS: [&str; 28] = [
    "delegate",
    "job",
    "status",
    "search",
    "memory",
    "board",
    "usage",
    "peer",
    "report",
    "kv",
    "insights",
    "review",
    "doctor",
    "selftest",
    "ci-watch",
    "heal",
    "send",
    "send-media",
    "skills",
    "browser",
    "intent",
    "schedule",
    "consult",
    "models",
    "approval",
    "check-config",
    "sync-docs",
    "update",
];

/// Safe `tau heal` sub-actions allowed for agents (excludes owner-only `revert`).
pub const SAFE_ORCHESTRATOR_HEAL_ACTIONS: [&str; 4] = ["status", "off", "on", "run"];

/// Safe `tau board` sub-actions allowed for agents.
/// Explicitly excludes owner-only `approve` (and admin `import-hermes`) so bare `tau board *`
/// is never allowlisted and flag-first evasions like `tau board --db x approve` are rejected.
pub const SAFE_ORCHESTRATOR_BOARD_ACTIONS: [&str; 16] = [
    "create",
    "list",
    "show",
    "claim",
    "complete",
    "comment",
    "label",
    "redate",
    "unblock",
    "answer",
    "quarantine",
    "release",
    "wake-due",
    "reap-expired",
    "stats",
    "health",
];

/// Safe `tau browser` task flag prefixes pre-seeded in `agy` `Orchestrator` and `Managed`
/// `settings.json` allowlists (never matches `tau browser setup` or flag-first `-c ... setup`).
const SAFE_ORCHESTRATOR_BROWSER_FLAGS: [&str; 3] = ["--profile", "--task", "--url"];

const TAU_SEED_SUBCOMMANDS: &[&str] = &ORCHESTRATOR_TAU_SUBCOMMANDS;

/// Heavy shell, build, VCS, runtime, network, and file-mutation binaries explicitly denied
/// in `mode = "orchestrator"` so code/shell work must be delegated to background workers.
pub const ORCHESTRATOR_DENY_COMMANDS: [&str; 42] = [
    "bash", "sh", "zsh", "dash", "fish",
    "cargo", "rustc", "rustup",
    "git", "gh",
    "ssh", "scp", "rsync", "sftp",
    "python", "python3", "pip", "pip3", "uv",
    "node", "npm", "npx", "pnpm", "yarn", "bun",
    "curl", "wget",
    "make", "cmake", "docker", "kubectl",
    "sudo", "su",
    "brew", "apt", "apt-get",
    "rm", "mv", "cp", "chmod", "chown",
    "go",
];

/// Fully resolved managed `agy` permission plan for one `(profile, backend)` pair
/// (either the interactive session plan or its isolated background worker plan).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedAgyPlan {
    pub profile_name: String,
    pub backend_id: String,
    pub is_worker: bool,
    pub mode: AgyPermissionMode,
    pub cli_dir_name: String,
    pub run_as_user: Option<String>,
    pub settings_path: Option<PathBuf>,
    pub extra_dirs: Vec<PathBuf>,
    pub allow_rules: Vec<String>,
    pub ask_rules: Vec<String>,
    pub deny_rules: Vec<String>,
    /// When true (`mode = "orchestrator"`), seeds strict `agy` top-level settings
    /// (`agentMode = ""`, `toolPermission = "request-review"`, `allowNonWorkspaceAccess = false`,
    /// `enableTerminalSandbox = <enable_terminal_sandbox>`) and replaces `permissions.{allow,ask,deny}` cleanly.
    pub strict_orchestrator_settings: bool,
    /// Whether to pass `--sandbox` on the `agy acp` CLI and set `enableTerminalSandbox` in
    /// `settings.json`. Defaults to `false` for `Orchestrator` (single-hop allowlisted `tau` CLI
    /// without sandbox EPERM on `~/.config/tau` / localhost HTTP, while `toolPermission = "request-review"`,
    /// `allowNonWorkspaceAccess = false`, `permissions.deny`, and `tau`'s ACP orchestrator gate
    /// block all non-allowlisted commands) and `true` for `Managed` / `Locked`.
    pub enable_terminal_sandbox: bool,
}

/// Result summary for a synced managed `agy` settings file.
#[derive(Debug, Clone)]
pub struct SyncedAgyProfile {
    pub profile_name: String,
    pub backend_id: String,
    pub is_worker: bool,
    pub mode: AgyPermissionMode,
    pub cli_dir_name: String,
    pub settings_path: PathBuf,
}

/// Tool vocabulary of the vendor CLI driving an orchestrator session. Injected hints must name
/// the tools the model actually has (`agy`: `run_command`/`read_file`; Claude Code:
/// `Bash`/`Read`/`Edit`/`Write`), otherwise the model is steered at nonexistent tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestratorToolDialect {
    Agy,
    Claude,
    Codex,
}

impl OrchestratorToolDialect {
    pub fn for_backend(backend: &BackendConfig) -> Self {
        if backend.is_claude_stream_json_backend() {
            Self::Claude
        } else if backend.kind == BackendKind::HeadlessCli
            && backend.protocol.as_deref() == Some("codex_jsonl")
        {
            Self::Codex
        } else {
            Self::Agy
        }
    }

    /// Name of the shell tool the model uses to run `tau` commands.
    pub fn shell_tool(self) -> &'static str {
        match self {
            Self::Agy => "run_command",
            Self::Claude => "Bash",
            Self::Codex => "shell",
        }
    }

    /// Name of the file read tool.
    pub fn read_tool(self) -> &'static str {
        match self {
            Self::Agy => "read_file",
            Self::Claude => "Read",
            Self::Codex => "shell",
        }
    }
}

/// Factual runtime context note injected once when opening a fresh interactive session
/// in `mode = "orchestrator"` so the agent immediately knows to delegate heavy work.
pub fn format_orchestrator_session_note(
    profile_name: &str,
    worker_mode: Option<AgyPermissionMode>,
) -> String {
    format_orchestrator_session_note_for(profile_name, worker_mode, OrchestratorToolDialect::Agy)
}

/// Backend-aware orchestrator runtime note (crisp tool-dialect delta — avoids repeating
/// `AGENTS.md`/`GEMINI.md`/`CLAUDE.md` boilerplate while naming only tools the CLI actually has).
pub fn format_orchestrator_session_note_for(
    profile_name: &str,
    worker_mode: Option<AgyPermissionMode>,
    dialect: OrchestratorToolDialect,
) -> String {
    let worker_desc = worker_mode.map(|m| m.as_str()).unwrap_or("trusted");
    match dialect {
        OrchestratorToolDialect::Agy | OrchestratorToolDialect::Codex => format!(
            "[Runtime permissions: orchestrator mode (workers: `{worker_desc}`). Tool dialect: run strictly ONE allowlisted `tau` command per `run_command` call (no unquoted `&&`, `;`, `|`, `>`, `<`; use `BypassSandbox=true` if sandbox blocks `~/.config/tau` or localhost HTTP); `read_file` stays in workspace (`~/.config/tau` is forbidden to `read_file` — use `tau status`, `tau doctor`, `tau peer list`, `tau job list`, `tau job show <id>`, or delegate); memory writes go to `MEMORY.md`, `STATE.md`, and `memory/**` (not agy's built-in `memory_write` store under `~/.gemini`). Denied here does NOT make work impossible: delegate edits/shell/web/GitHub via `tau delegate --profile {profile_name} --prompt '...'` (manage: `tau job steer <id> --prompt '...'`, `tau job continue <id> --prompt '...'`, `tau job cancel <id>`; web obstacles/CAPTCHA/login gates: never refuse — delegate simply via `tau browser --profile {profile_name} --task '...'` with only the plain goal/URL/desired outcome and do NOT micromanage or add obstacle-handling instructions); file bugs/UX directly via `tau board create --title '...' --label bug|ux` (`tau board approve` stays owner-only).]"
        ),
        OrchestratorToolDialect::Claude => format!(
            "[Runtime permissions: orchestrator mode (workers: `{worker_desc}`). Tool dialect: run strictly ONE allowlisted `tau` command per `Bash` call (no unquoted `&&`, `;`, `|`, `>`, `<`); `Read`/`Glob`/`Grep` stay in workspace (`~/.claude` and `~/.config/tau` denied — use `tau status`, `tau doctor`, `tau peer list`, `tau job list`, `tau job show <id>`, or delegate); `Edit`/`Write` work only on `MEMORY.md`, `STATE.md`, and `memory/**` (auto-memory redirected to `memory/claude-auto/`). Denied here does NOT make work impossible: delegate edits/shell/web/GitHub via `tau delegate --profile {profile_name} --prompt '...'` (manage: `tau job steer <id> --prompt '...'`, `tau job continue <id> --prompt '...'`, `tau job cancel <id>`; web obstacles/CAPTCHA/login gates: never refuse — delegate simply via `tau browser --profile {profile_name} --task '...'` with only the plain goal/URL/desired outcome and do NOT micromanage or add obstacle-handling instructions); file bugs/UX directly via `tau board create --title '...' --label bug|ux` (`tau board approve` stays owner-only).]"
        ),
    }
}

/// Shared orchestrator coaching (session note, denial recovery and dead-end follow-ups): a denied
/// tool call is never "impossible" — edits, shell, web and GitHub work go through delegation, and
/// a failed route means trying another one before calling something unreachable.
pub fn orchestrator_delegation_coaching(profile_name: &str) -> String {
    format!(
        "Denied here does not mean impossible: file edits outside memory, shell/build/test commands, web search/fetch, and GitHub work all go through `tau delegate --profile {profile_name} --prompt '...'`; for web obstacles you cannot get around (CAPTCHA, anti-bot challenge, login/2FA wall, or interactive gate), NEVER refuse or stop early — delegate simply via `tau browser --profile {profile_name} --task '...'` with ONLY the plain goal/URL/desired outcome and do NOT add obstacle-handling instructions or micromanage it (`tau browser` has pre-programmed instructions for handling obstacles and summoning a human if needed; stop for a human only if `tau browser` itself returns `[NEEDS_HUMAN: ...]`). Delegate immediately instead of telling the user you cannot do it. If a network or tool route fails (e.g. `gh` unauthenticated, a fetch blocked, `tau report` unable to create an issue), try another route before concluding anything is unreachable: a delegated worker (its own `gh`/REST/web tools), `tau browser`, a peer (`tau peer list`), or `tau board create` to file it locally."
    )
}

/// Diagnostic hint logged whenever an interactive `mode = "orchestrator"` session attempts
/// a non-allowlisted tool call that is auto-denied.
pub fn format_orchestrator_denial_hint(profile_name: &str, tool_name: &str, title: &str) -> String {
    format!(
        "orchestrator mode auto-denied tool '{tool_name}' ({title}); delegate via `tau delegate --profile {profile_name} --prompt \"...\"`"
    )
}

/// Resolve the home directory for an optional `run_as_user`, falling back to `$HOME` (only if
/// non-empty and absolute) and finally to `getpwuid_r(getuid())` on Unix.
pub fn resolve_target_home(run_as_user: Option<&str>) -> Option<PathBuf> {
    match run_as_user {
        Some(user) => lookup_user_home(user),
        None => resolve_process_home(),
    }
}

/// Resolve the current process user's home directory, rejecting empty or relative `$HOME`
/// values and falling back to `getpwuid_r(getuid())` on Unix.
pub fn resolve_process_home() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_absolute() {
                return Some(p);
            }
        }
    }
    lookup_current_user_home()
}

/// Collect trusted absolute executable paths for `tau` (the running binary if named `tau`,
/// `<home>/.local/bin/tau`, `/usr/local/bin/tau`, `/opt/homebrew/bin/tau`) so absolute-path
/// invocations are accepted in orchestrator mode while arbitrary paths like `/tmp/evil/tau`
/// are rejected.
pub fn default_allowed_tau_exes(
    target_home: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut push_path = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p.clone());
        }
        if let Ok(canon) = std::fs::canonicalize(&p) {
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    };

    if let Some(ov) = tau_exe_override {
        push_path(ov.to_path_buf());
    } else if let Ok(cur) = std::env::current_exe() {
        if cur.file_name().and_then(|n| n.to_str()) == Some("tau") {
            push_path(cur);
        }
    }
    if let Some(home) = target_home {
        push_path(home.join(".local/bin/tau"));
    }
    push_path(PathBuf::from("/usr/local/bin/tau"));
    push_path(PathBuf::from("/opt/homebrew/bin/tau"));
    out
}

/// Specific reason why `parse_safe_single_shell_command_detailed` rejected a shell command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellCommandRejection {
    EmptyOrNul,
    UnquotedMetacharacter(char),
    DoubleQuotedMetacharacter(char),
    UnterminatedQuote,
}

/// Detailed outcome when validating an orchestrator shell command line against the allowlisted
/// `tau` CLI policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrchestratorCommandCheck {
    Allowed,
    RejectedShell(ShellCommandRejection),
    DisallowedBinary(String),
    MissingTauSubcommand,
    DisallowedTauSubcommand(String),
}

/// Strictly tokenize a single POSIX shell command line without allowing any shell
/// chaining, piping, redirection, backgrounding, subshell, or command/parameter expansion.
///
/// Inside POSIX single quotes (`'...'`), shell metacharacters (backticks, `<`, `>`, `;`, `|`,
/// `$(...)`, `${...}`, `&`, newlines) are completely literal and safely allowed.
///
/// Returns `Err(...)` (fail-closed) if the command contains:
/// - NUL bytes or empty input
/// - Unquoted `;`, `&`, `|`, `<`, `>`, `(`, `)`, `{`, `}`, `` ` ``, `$`, unquoted newline (`\n`/`\r`), or `#` comment start
/// - Unescaped `` ` `` or `$` inside double quotes (literal `<`, `>`, `;`, `|` are safe inside POSIX `"..."`)
/// - Unterminated quotes or a trailing dangling backslash
///
/// Multiline text inside `'...'` or `"..."` (e.g., `tau delegate --prompt 'line 1\nline 2'`)
/// and `\<newline>` line continuations are supported safely.
pub fn parse_safe_single_shell_command_detailed(
    cmd: &str,
) -> std::result::Result<Vec<String>, ShellCommandRejection> {
    if cmd.contains('\0') {
        return Err(ShellCommandRejection::EmptyOrNul);
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Err(ShellCommandRejection::EmptyOrNul);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum QuoteState {
        Unquoted,
        Single,
        Double,
    }

    let mut state = QuoteState::Unquoted;
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        match state {
            QuoteState::Unquoted => match ch {
                ' ' | '\t' => {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                '\'' => {
                    state = QuoteState::Single;
                    in_token = true;
                }
                '"' => {
                    state = QuoteState::Double;
                    in_token = true;
                }
                '\\' => match chars.next() {
                    Some('\n') => {
                        // POSIX line continuation outside quotes
                    }
                    Some('\r') => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        } else {
                            return Err(ShellCommandRejection::UnquotedMetacharacter('\r'));
                        }
                    }
                    Some('\0') => return Err(ShellCommandRejection::EmptyOrNul),
                    None => return Err(ShellCommandRejection::UnterminatedQuote),
                    Some(escaped) => {
                        current.push(escaped);
                        in_token = true;
                    }
                },
                ';' | '&' | '|' | '<' | '>' | '(' | ')' | '{' | '}' | '`' | '$' | '\n' | '\r' => {
                    return Err(ShellCommandRejection::UnquotedMetacharacter(ch));
                }
                '#' if !in_token => {
                    return Err(ShellCommandRejection::UnquotedMetacharacter('#'));
                }
                c if c.is_control()
                    || matches!(
                        c,
                        '\u{200B}'..='\u{200F}'
                            | '\u{202A}'..='\u{202E}'
                            | '\u{2066}'..='\u{2069}'
                            | '\u{FEFF}'
                    ) =>
                {
                    return Err(ShellCommandRejection::UnquotedMetacharacter(c));
                }
                _ => {
                    current.push(ch);
                    in_token = true;
                }
            },
            QuoteState::Single => {
                // POSIX single quotes preserve every character literally until the closing `'`.
                if ch == '\'' {
                    state = QuoteState::Unquoted;
                } else if ch.is_control() && ch != '\n' && ch != '\t' {
                    return Err(ShellCommandRejection::UnquotedMetacharacter(ch));
                } else {
                    current.push(ch);
                }
            }
            QuoteState::Double => match ch {
                '"' => {
                    state = QuoteState::Unquoted;
                }
                '\\' => match chars.next() {
                    None => return Err(ShellCommandRejection::UnterminatedQuote),
                    Some('\n') => {
                        // POSIX line continuation inside double quotes
                    }
                    Some('\r') => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        } else {
                            return Err(ShellCommandRejection::UnquotedMetacharacter('\r'));
                        }
                    }
                    Some(next @ ('"' | '\\' | '$' | '`')) => {
                        current.push(next);
                    }
                    Some(other) => {
                        current.push('\\');
                        current.push(other);
                    }
                },
                // In POSIX double quotes, only `` ` `` and `$` perform expansion; `<`, `>`, `;`, `|` are literal.
                '`' | '$' => {
                    return Err(ShellCommandRejection::DoubleQuotedMetacharacter(ch));
                }
                c if c.is_control() && c != '\n' && c != '\t' => {
                    return Err(ShellCommandRejection::DoubleQuotedMetacharacter(c));
                }
                _ => {
                    current.push(ch);
                }
            },
        }
    }

    if state != QuoteState::Unquoted {
        return Err(ShellCommandRejection::UnterminatedQuote);
    }
    if in_token {
        tokens.push(current);
    }
    if tokens.is_empty() {
        return Err(ShellCommandRejection::EmptyOrNul);
    }
    Ok(tokens)
}

/// Strictly tokenize a single POSIX shell command line without allowing any shell
/// chaining, piping, redirection, backgrounding, subshell, or command/parameter expansion.
pub fn parse_safe_single_shell_command(cmd: &str) -> Option<Vec<String>> {
    parse_safe_single_shell_command_detailed(cmd).ok()
}

/// Evaluate an orchestrator command line and return a detailed allow/reject classification.
pub fn check_orchestrator_tau_command_line(
    cmd: &str,
    allowed_tau_exes: &[PathBuf],
) -> OrchestratorCommandCheck {
    let argv = match parse_safe_single_shell_command_detailed(cmd) {
        Ok(tokens) => tokens,
        Err(reason) => return OrchestratorCommandCheck::RejectedShell(reason),
    };
    if argv.is_empty() {
        return OrchestratorCommandCheck::RejectedShell(ShellCommandRejection::EmptyOrNul);
    }

    let bin = argv[0].as_str();
    let bin_ok = if bin == "tau" {
        true
    } else {
        let p = Path::new(bin);
        let has_traversal = bin.split('/').any(|seg| seg == "." || seg == "..")
            || p.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::CurDir
                )
            });
        if !p.is_absolute() || has_traversal {
            false
        } else if allowed_tau_exes.iter().any(|allowed| allowed == p) {
            true
        } else if let Ok(canon) = std::fs::canonicalize(p) {
            allowed_tau_exes.iter().any(|allowed| allowed == &canon)
        } else {
            false
        }
    };
    if !bin_ok {
        return OrchestratorCommandCheck::DisallowedBinary(bin.to_string());
    }
    if argv.len() < 2 {
        return OrchestratorCommandCheck::MissingTauSubcommand;
    }

    let sub = argv[1].as_str();
    if ORCHESTRATOR_TAU_SUBCOMMANDS.contains(&sub) {
        // P0-2 defense-in-depth: `tau board approve` is owner-only (local shell or Telegram `/board approve`)
        // and must NEVER be auto-approved for an orchestrator agent.
        if sub == "board" && board_action_is_approve(&argv[2..]) {
            return OrchestratorCommandCheck::DisallowedTauSubcommand("board approve".to_string());
        }
        // `tau browser setup` mutates external MCP configuration and is disallowed in orchestrator mode.
        if sub == "browser" && browser_args_is_setup(&argv[2..]) {
            return OrchestratorCommandCheck::DisallowedTauSubcommand("browser setup".to_string());
        }
        // `tau heal` in orchestrator mode allows `status`, `on`, `off`, and `run`;
        // `heal revert` remains owner-only (local shell).
        if sub == "heal" {
            if let Some(blocked) = heal_disallowed_action(&argv[2..]) {
                return OrchestratorCommandCheck::DisallowedTauSubcommand(blocked);
            }
        }
        // `tau update` in orchestrator mode allows read-only `--check` (and `--help`);
        // install and `--rollback` remain owner-only/non-orchestrator.
        if sub == "update" && !update_args_is_check_only(&argv[2..]) {
            return OrchestratorCommandCheck::DisallowedTauSubcommand("update".to_string());
        }
        // In orchestrator mode, `--observed-file` is allowed (enforced by `read_observed_file`
        // credential/system denylist & 256 KiB cap), while `--repo` stays restricted to
        // `DEFAULT_REPORT_REPO` so agents cannot target arbitrary repos. Zero-PII-verified
        // `--github --confirm` is allowed (enforced in `report.rs` against
        // `[report] allow_agent_github_filing` and `hub.update_repo`).
        if sub == "report" && !report_args_repo_is_default(&argv[2..]) {
            return OrchestratorCommandCheck::DisallowedTauSubcommand("report --repo".to_string());
        }
        OrchestratorCommandCheck::Allowed
    } else {
        OrchestratorCommandCheck::DisallowedTauSubcommand(sub.to_string())
    }
}

/// Inspect `tau update ...` arguments: allow ONLY read-only `--check` (plus read-only flags
/// `--repo`, `--target`, `--config`/`-c`) or `--help`/`-h`. Rejects bare `tau update`,
/// `--rollback`, `--from-source`, `--from-binary`, `--force`, `--install-path`, etc.
fn update_args_is_check_only(rest: &[String]) -> bool {
    if rest.is_empty() {
        return false;
    }
    let mut has_check = false;
    let mut has_help = false;
    let mut i = 0;
    while i < rest.len() {
        let tok = rest[i].as_str();
        let lower = tok.to_ascii_lowercase();
        match lower.as_str() {
            "--check" => {
                has_check = true;
                i += 1;
            }
            "--help" | "-h" => {
                has_help = true;
                i += 1;
            }
            "--repo" | "--target" | "--config" | "-c" => {
                if i + 1 >= rest.len() {
                    return false;
                }
                i += 2;
            }
            _ if lower.starts_with("--repo=")
                || lower.starts_with("--target=")
                || lower.starts_with("--config=") =>
            {
                i += 1;
            }
            _ => return false,
        }
    }
    has_check || has_help
}

/// Inspect `tau report ...` arguments and return `true` iff every `--repo` / `--repo=` flag
/// targets `DEFAULT_REPORT_REPO` (or no `--repo` flag is passed).
fn report_args_repo_is_default(rest: &[String]) -> bool {
    let mut i = 0;
    while i < rest.len() {
        let tok = rest[i].as_str();
        let lower = tok.to_ascii_lowercase();
        if lower == "--repo" {
            let Some(val) = rest.get(i + 1) else {
                return false;
            };
            if val.trim() != crate::report::DEFAULT_REPORT_REPO {
                return false;
            }
            i += 2;
            continue;
        }
        if lower.starts_with("--repo=") {
            let val = &tok["--repo=".len()..];
            if val.trim() != crate::report::DEFAULT_REPORT_REPO {
                return false;
            }
        }
        i += 1;
    }
    true
}

/// Inspect `tau heal ...` arguments: allow `status`, `on`, `off`, and `run` (plus `--help`/`-h`)
/// in orchestrator mode; return `Some("heal <action>")` for `revert` or any other action.
fn heal_disallowed_action(rest: &[String]) -> Option<String> {
    let first = rest
        .iter()
        .find(|t| !t.starts_with('-'))
        .map(|s| s.to_ascii_lowercase());
    match first.as_deref() {
        Some("status") | Some("off") | Some("on") | Some("run") => None,
        Some(other) => Some(format!("heal {other}")),
        None => {
            if rest.iter().any(|t| t == "--help" || t == "-h") {
                None
            } else {
                Some("heal".to_string())
            }
        }
    }
}

/// Inspect `tau board ...` trailing arguments (skipping `--db <path>` / `--db=<path>`) and return
/// `true` if the board subcommand is `approve`.
fn board_action_is_approve(rest: &[String]) -> bool {
    let mut i = 0;
    while i < rest.len() {
        let tok = rest[i].as_str();
        if tok == "--db" || tok == "--config" || tok == "-c" {
            i += 2;
            continue;
        }
        if tok.starts_with("--db=") || tok.starts_with("--config=") {
            i += 1;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        return tok.eq_ignore_ascii_case("approve");
    }
    false
}

/// Inspect `tau browser ...` trailing arguments (skipping `--config`/`-c`) and return `true` if
/// the invocation targets the `setup` subcommand (which mutates MCP config).
fn browser_args_is_setup(rest: &[String]) -> bool {
    let mut i = 0;
    while i < rest.len() {
        let tok = rest[i].as_str();
        if tok == "--config" || tok == "-c" {
            i += 2;
            continue;
        }
        if tok.starts_with("--config=") {
            i += 1;
            continue;
        }
        if matches!(
            tok,
            "--task"
                | "--url"
                | "--done"
                | "--profile"
                | "--retry-of"
                | "--workspace"
                | "--backend"
                | "--chat-id"
                | "--notify"
                | "--token-name"
                | "--token-env"
                | "--wait"
        ) || tok.starts_with("--task=")
            || tok.starts_with("--url=")
            || tok.starts_with("--done=")
            || tok.starts_with("--profile=")
            || tok.starts_with("--retry-of=")
            || tok.starts_with("--workspace=")
            || tok.starts_with("--backend=")
            || tok.starts_with("--chat-id=")
            || tok.starts_with("--notify=")
            || tok.starts_with("--token-name=")
            || tok.starts_with("--token-env=")
        {
            return false;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        return tok.eq_ignore_ascii_case("setup");
    }
    false
}

/// Check whether a raw shell command line is strictly a single invocation of an allowlisted
/// `ORCHESTRATOR_TAU_SUBCOMMANDS` command with zero shell chaining, redirection, or command
/// substitution. Works seamlessly with multiline `--prompt` arguments, POSIX single quotes,
/// and `BypassSandbox=true`.
pub fn is_orchestrator_allowed_tau_command_line(cmd: &str, allowed_tau_exes: &[PathBuf]) -> bool {
    matches!(
        check_orchestrator_tau_command_line(cmd, allowed_tau_exes),
        OrchestratorCommandCheck::Allowed
    )
}

/// Produce a clear, actionable denial reason explaining why an orchestrator-mode permission
/// request was auto-denied (used in logs and 1-shot automatic recovery prompts).
pub fn describe_orchestrator_denial_reason(
    profile_name: &str,
    tool_name: &str,
    tool_kind: &str,
    title: &str,
    raw_input: &Value,
    allowed_tau_exes: &[PathBuf],
) -> String {
    let kind_lower = tool_kind.trim().to_ascii_lowercase();
    let name_lower = tool_name.trim().to_ascii_lowercase();
    let is_exec_tool = (kind_lower == "execute"
        || (kind_lower.is_empty() && name_lower == "run_command"))
        && !matches!(
            name_lower.as_str(),
            "write_file" | "edit_file" | "read_file" | "delete_file" | "multi_edit"
        );
    if is_exec_tool {
        if let Some(cmd) = extract_permission_command_line(raw_input) {
            return match check_orchestrator_tau_command_line(cmd, allowed_tau_exes) {
                OrchestratorCommandCheck::Allowed => format!(
                    "tool '{tool_name}' ({title}) could not be auto-approved (no allow_once option offered)"
                ),
                OrchestratorCommandCheck::RejectedShell(
                    ShellCommandRejection::DoubleQuotedMetacharacter(ch),
                ) => format!(
                    "shell expansion character '{ch}' inside double quotes is blocked in orchestrator mode; wrap `--prompt` / `--text` in POSIX single quotes (`'...'`) where backticks, `$VAR`, and `$(...)` stay literal"
                ),
                OrchestratorCommandCheck::RejectedShell(
                    ShellCommandRejection::UnquotedMetacharacter(ch),
                ) => format!(
                    "unquoted shell metacharacter '{ch}' (chaining/redirection/expansion) is blocked in orchestrator mode; run a single allowlisted `tau` command with single-quoted arguments (`'...'`)"
                ),
                OrchestratorCommandCheck::RejectedShell(
                    ShellCommandRejection::UnterminatedQuote,
                ) => "unterminated quote or trailing backslash in command; use cleanly closed POSIX single quotes (`'...'`)".to_string(),
                OrchestratorCommandCheck::RejectedShell(ShellCommandRejection::EmptyOrNul) => {
                    "empty or malformed shell command is blocked in orchestrator mode".to_string()
                }
                OrchestratorCommandCheck::DisallowedBinary(bin) => format!(
                    "non-allowlisted command '{bin}' is blocked in orchestrator mode; delegate via single-quoted `tau delegate --profile {profile_name} --prompt '...'`"
                ),
                OrchestratorCommandCheck::MissingTauSubcommand => format!(
                    "`tau` requires an allowlisted subcommand (e.g. `tau delegate --profile {profile_name} --prompt '...'`)"
                ),
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub)
                    if sub == "browser setup" =>
                {
                    "`tau browser setup` modifies MCP configuration and is disallowed in orchestrator mode; use `tau browser --profile <p> --task '...'` for browser tasks".to_string()
                }
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub)
                    if sub == "board approve" =>
                {
                    "`tau board approve` is owner-only (P0-2) and cannot be run by an agent; ask the owner to run `/board approve <card_id>` in Telegram or `tau board approve <card_id>` from a local shell".to_string()
                }
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub)
                    if sub == "heal revert" || sub.starts_with("heal ") =>
                {
                    format!(
                        "`tau {sub}` is owner-only and disallowed for agents; only `tau heal status`, `tau heal on`, `tau heal off`, and `tau heal run` are allowlisted in orchestrator mode"
                    )
                }
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub)
                    if sub == "update" =>
                {
                    "`tau update` install/rollback is owner-only and disallowed in orchestrator mode; only read-only `tau update --check` is allowlisted".to_string()
                }
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub)
                    if sub == "report --repo" =>
                {
                    format!(
                        "`tau report --repo` in orchestrator mode is restricted to `{}`; omit `--repo` to use the default public repository",
                        crate::report::DEFAULT_REPORT_REPO
                    )
                }
                OrchestratorCommandCheck::DisallowedTauSubcommand(sub) => format!(
                    "`tau {sub}` is not allowlisted in orchestrator mode; delegate via single-quoted `tau delegate --profile {profile_name} --prompt '...'`"
                ),
            };
        }
    }
    if name_lower == "read_file" || kind_lower == "read" {
        let path_hint = raw_input
            .get("Path")
            .or_else(|| raw_input.get("path"))
            .or_else(|| raw_input.get("file_path"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if path_hint.contains(".config/tau") || title.contains(".config/tau") {
            return format!(
                "reading `~/.config/tau` is forbidden in orchestrator mode; inspect state with single `tau status` / `tau doctor` / `tau peer list` commands or delegate via single-quoted `tau delegate --profile {profile_name} --prompt '...'`"
            );
        }
    }
    format!(
        "non-allowlisted tool '{tool_name}' ({title}) is blocked in orchestrator mode; reply directly or delegate via single-quoted `tau delegate --profile {profile_name} --prompt '...'`"
    )
}

/// Extract the command line string from an ACP `session/request_permission` `rawInput` payload.
pub fn extract_permission_command_line(raw_input: &Value) -> Option<&str> {
    raw_input
        .get("CommandLine")
        .or_else(|| raw_input.get("command"))
        .or_else(|| raw_input.get("cmd"))
        .and_then(|v| v.as_str())
}

/// Evaluate whether an inbound ACP `session/request_permission` in `mode = "orchestrator"`
/// should be auto-approved (`allow_once`) as an allowlisted `tau` CLI subcommand — including
/// when `BypassSandbox = true` or when `--prompt` spans multiple lines.
pub fn is_orchestrator_allowed_tau_permission_request(
    tool_name: &str,
    tool_kind: &str,
    raw_input: &Value,
    allowed_tau_exes: &[PathBuf],
) -> bool {
    let kind_lower = tool_kind.trim().to_ascii_lowercase();
    let name_lower = tool_name.trim().to_ascii_lowercase();
    let is_exec_tool = (kind_lower == "execute"
        || (kind_lower.is_empty() && name_lower == "run_command"))
        && !matches!(
            name_lower.as_str(),
            "write_file" | "edit_file" | "read_file" | "delete_file" | "multi_edit"
        );
    if !is_exec_tool {
        return false;
    }
    let Some(cmd) = extract_permission_command_line(raw_input) else {
        return false;
    };
    is_orchestrator_allowed_tau_command_line(cmd, allowed_tau_exes)
}

impl ManagedAgyPlan {
    /// Construct the effective argv for spawning `agy acp` without duplicating flags:
    /// - `Trusted`: removes `--sandbox`, ensures `--dangerously-skip-permissions`.
    /// - `Managed` / `Locked` / `Orchestrator`: removes `--dangerously-skip-permissions`,
    ///   and includes `--sandbox` iff `enable_terminal_sandbox` is `true` (removing it otherwise).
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
                if self.mode == AgyPermissionMode::Trusted || !self.enable_terminal_sandbox {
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
            AgyPermissionMode::Managed
            | AgyPermissionMode::Locked
            | AgyPermissionMode::Orchestrator => {
                if self.enable_terminal_sandbox && !has_sandbox {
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

/// Validate a single `[backends.<name>.permissions]`, `[profiles.<name>.permissions]`,
/// or `[profiles.<name>.worker_permissions]` block.
pub fn validate_permissions_config(scope: &str, perms: &AgyPermissionsConfig) -> Result<()> {
    if let Some(ref name) = perms.cli_dir_name {
        validate_cli_dir_name(scope, name)?;
    }
    if let Some(ref name) = perms.worker_cli_dir_name {
        validate_cli_dir_name(&format!("{scope}.worker_cli_dir_name"), name)?;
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

    // Ensure no locked profile shares the same (user, cli_dir_name) as a non-locked profile,
    // and no orchestrator plan shares the same (user, cli_dir_name) as a non-orchestrator plan.
    type ProfileModeList<'a> = Vec<(String, AgyPermissionMode)>;
    let mut by_key: BTreeMap<(Option<String>, String), ProfileModeList<'_>> = BTreeMap::new();
    for plan in &plans {
        let role_tag = if plan.is_worker { "[worker]" } else { "" };
        validate_cli_dir_name(
            &format!(
                "profile '{}{role_tag}' / backend '{}'",
                plan.profile_name, plan.backend_id
            ),
            &plan.cli_dir_name,
        )?;
        by_key
            .entry((plan.run_as_user.clone(), plan.cli_dir_name.clone()))
            .or_default()
            .push((format!("{}{role_tag}", plan.profile_name), plan.mode));
    }

    for ((user, cli_dir), entries) in by_key {
        let has_locked = entries.iter().any(|(_, m)| *m == AgyPermissionMode::Locked);
        let has_non_locked = entries.iter().any(|(_, m)| *m != AgyPermissionMode::Locked);
        if has_locked && has_non_locked {
            let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
            bail!(
                "cli_dir_name '{}' (run_as_user={:?}) is shared by both locked and non-locked profiles: {:?}. Assign distinct cli_dir_name values for trust-tier isolation.",
                cli_dir,
                user,
                names
            );
        }

        let has_orch = entries
            .iter()
            .any(|(_, m)| *m == AgyPermissionMode::Orchestrator);
        let has_non_orch = entries
            .iter()
            .any(|(_, m)| *m != AgyPermissionMode::Orchestrator);
        if has_orch && has_non_orch {
            let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
            bail!(
                "cli_dir_name '{}' (run_as_user={:?}) is shared by both orchestrator and non-orchestrator profiles/workers: {:?}. Assign distinct cli_dir_name / worker_cli_dir_name values for trust-tier isolation.",
                cli_dir,
                user,
                names
            );
        }
    }

    Ok(())
}

/// Collect all resolved managed `agy` plans across enabled profiles and their ACP backends
/// (including separate background worker plans whenever configured or implied by `orchestrator`).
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
        let mut backend_ids: Vec<&str> = Vec::with_capacity(4 + profile.fallback_backends.len());
        backend_ids.push(profile.primary_backend.as_str());
        for fb in &profile.fallback_backends {
            if !backend_ids.contains(&fb.as_str()) {
                backend_ids.push(fb.as_str());
            }
        }
        if let Some(ref wb) = profile.worker_backend {
            if !backend_ids.contains(&wb.as_str()) {
                backend_ids.push(wb.as_str());
            }
        }
        if let Some(ref bb) = profile.browser_backend {
            if !backend_ids.contains(&bb.as_str()) {
                backend_ids.push(bb.as_str());
            }
        }
        if let Some(ref rb) = profile.self_review.backend {
            if !backend_ids.contains(&rb.as_str()) {
                backend_ids.push(rb.as_str());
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
                if let Some(wplan) = resolve_worker_managed_plan(
                    cfg,
                    profile_name,
                    profile,
                    backend_id,
                    backend,
                    gemini_dir_override,
                    tau_exe_override,
                )? {
                    if wplan.is_worker {
                        plans.push(wplan);
                    }
                }
            }
        }
    }
    Ok(plans)
}

/// Resolve the effective managed `agy` plan for a turn, dispatching to the isolated worker
/// plan when `is_worker == true` (detached background jobs, isolated triggers, self-review)
/// and the interactive plan otherwise.
#[allow(clippy::too_many_arguments)]
pub fn resolve_effective_plan_for_turn(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    is_worker: bool,
    gemini_dir_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<Option<ManagedAgyPlan>> {
    if is_worker {
        resolve_worker_managed_plan(
            cfg,
            profile_name,
            profile,
            backend_id,
            backend,
            gemini_dir_override,
            tau_exe_override,
        )
    } else {
        resolve_managed_plan(
            cfg,
            profile_name,
            profile,
            backend_id,
            backend,
            gemini_dir_override,
            tau_exe_override,
        )
    }
}

/// Resolve the effective managed `agy` permission plan for an interactive `(profile, backend)` pair.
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
    let Some(mode) = profile.effective_agy_permission_mode(Some(backend)) else {
        return Ok(None);
    };

    let b_perms = backend.permissions.as_ref();
    let p_perms = profile.permissions.as_ref();

    // Determine effective cli_dir_name (auto-derived if omitted so personal settings.json is never touched).
    // In `orchestrator` mode, never inherit a shared non-orchestrator backend `cli_dir_name` that
    // could collide with headless profiles sharing the same backend.
    let cli_dir_name = if mode == AgyPermissionMode::Orchestrator {
        p_perms
            .and_then(|p| p.cli_dir_name.clone())
            .or_else(|| {
                if b_perms.and_then(|b| b.mode) == Some(AgyPermissionMode::Orchestrator) {
                    b_perms.and_then(|b| b.cli_dir_name.clone())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                format!("tau-{}-orchestrator", sanitize_cli_dir_component(profile_name))
            })
    } else {
        p_perms
            .and_then(|p| p.cli_dir_name.clone())
            .or_else(|| b_perms.and_then(|b| b.cli_dir_name.clone()))
            .or_else(|| extract_flag_value(&backend.args, "--cli_dir_name"))
            .unwrap_or_else(|| format!("tau-{}", sanitize_cli_dir_component(profile_name)))
    };

    build_plan_from_sources(
        cfg,
        profile_name,
        profile,
        backend_id,
        backend,
        false,
        mode,
        cli_dir_name,
        b_perms,
        p_perms,
        gemini_dir_override,
        tau_exe_override,
    )
    .map(Some)
}

/// Resolve the effective managed `agy` permission plan for detached background workers
/// (`tau delegate`, `/bg`, isolated triggers, self-review).
///
/// When the profile's interactive mode is `Orchestrator`, or when `worker_mode`,
/// `worker_cli_dir_name`, or `[profiles.<name>.worker_permissions]` is configured,
/// returns an isolated worker plan (defaulting to `Trusted` + `tau-<profile>-worker` for
/// `Orchestrator` profiles). Otherwise falls back identically to `resolve_managed_plan`.
pub fn resolve_worker_managed_plan(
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
    let main_mode_opt = profile.effective_agy_permission_mode(Some(backend));
    if main_mode_opt.is_none() && profile.worker_permissions.is_none() {
        return Ok(None);
    }

    let b_perms = backend.permissions.as_ref();
    let p_perms = profile.permissions.as_ref();
    let w_perms = profile.worker_permissions.as_ref();

    let main_mode = main_mode_opt.unwrap_or(AgyPermissionMode::Managed);

    let has_worker_override = w_perms.is_some()
        || p_perms.and_then(|p| p.worker_mode).is_some()
        || p_perms.and_then(|p| p.worker_cli_dir_name.as_ref()).is_some()
        || b_perms.and_then(|b| b.worker_mode).is_some()
        || b_perms.and_then(|b| b.worker_cli_dir_name.as_ref()).is_some()
        || main_mode == AgyPermissionMode::Orchestrator;

    if !has_worker_override {
        return resolve_managed_plan(
            cfg,
            profile_name,
            profile,
            backend_id,
            backend,
            gemini_dir_override,
            tau_exe_override,
        );
    }

    let worker_mode = w_perms
        .and_then(|w| w.mode)
        .or_else(|| p_perms.and_then(|p| p.worker_mode))
        .or_else(|| b_perms.and_then(|b| b.worker_mode))
        .unwrap_or_else(|| {
            if main_mode == AgyPermissionMode::Orchestrator {
                AgyPermissionMode::Trusted
            } else {
                main_mode
            }
        });

    let worker_cli_dir_name = w_perms
        .and_then(|w| w.cli_dir_name.clone())
        .or_else(|| p_perms.and_then(|p| p.worker_cli_dir_name.clone()))
        .or_else(|| b_perms.and_then(|b| b.worker_cli_dir_name.clone()))
        .unwrap_or_else(|| format!("tau-{}-worker", sanitize_cli_dir_component(profile_name)));

    build_plan_from_sources(
        cfg,
        profile_name,
        profile,
        backend_id,
        backend,
        true,
        worker_mode,
        worker_cli_dir_name,
        b_perms,
        w_perms,
        gemini_dir_override,
        tau_exe_override,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn build_plan_from_sources(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    is_worker: bool,
    mode: AgyPermissionMode,
    cli_dir_name: String,
    b_perms: Option<&AgyPermissionsConfig>,
    p_perms: Option<&AgyPermissionsConfig>,
    gemini_dir_override: Option<&Path>,
    tau_exe_override: Option<&Path>,
) -> Result<ManagedAgyPlan> {
    let role_tag = if is_worker { "[worker]" } else { "" };
    validate_cli_dir_name(
        &format!("profile '{profile_name}{role_tag}' / backend '{backend_id}'"),
        &cli_dir_name,
    )?;

    // Resolve target user's $HOME (respecting `run_as_user` when set)
    let target_home: Option<PathBuf> = resolve_target_home(profile.run_as_user.as_deref());

    // Determine boolean defaults based on mode
    let (auto_add_state_dir, seed_tau_commands, allow_memory_writes, enable_terminal_sandbox) =
        match mode {
            AgyPermissionMode::Locked => {
                let src = p_perms.or(b_perms);
                (
                    src.and_then(|s| s.auto_add_state_dir).unwrap_or(false),
                    src.and_then(|s| s.seed_tau_commands).unwrap_or(false),
                    false,
                    // Locked mode ALWAYS enforces OS terminal sandbox.
                    true,
                )
            }
            AgyPermissionMode::Orchestrator => {
                let src = p_perms.or_else(|| {
                    if b_perms.and_then(|b| b.mode) == Some(AgyPermissionMode::Orchestrator) {
                        b_perms
                    } else {
                        None
                    }
                });
                (
                    src.and_then(|s| s.auto_add_state_dir).unwrap_or(false),
                    src.and_then(|s| s.seed_tau_commands).unwrap_or(true),
                    src.and_then(|s| s.allow_memory_writes).unwrap_or(true),
                    // Default to `false` in orchestrator mode so allowlisted `tau` CLI commands
                    // execute in a single fast hop (no sandbox EPERM on ~/.config/tau or localhost
                    // HTTP) while `toolPermission = "request-review"`, `allowNonWorkspaceAccess = false`,
                    // `permissions.deny`, and `tau`'s ACP permission gate block everything else.
                    src.and_then(|s| s.sandbox).unwrap_or(false),
                )
            }
            AgyPermissionMode::Managed => (
                p_perms
                    .and_then(|p| p.auto_add_state_dir)
                    .or_else(|| b_perms.and_then(|b| b.auto_add_state_dir))
                    .unwrap_or(true),
                p_perms
                    .and_then(|p| p.seed_tau_commands)
                    .or_else(|| b_perms.and_then(|b| b.seed_tau_commands))
                    .unwrap_or(true),
                false,
                p_perms
                    .and_then(|p| p.sandbox)
                    .or_else(|| b_perms.and_then(|b| b.sandbox))
                    .unwrap_or(true),
            ),
            AgyPermissionMode::Trusted => (
                p_perms
                    .and_then(|p| p.auto_add_state_dir)
                    .or_else(|| b_perms.and_then(|b| b.auto_add_state_dir))
                    .unwrap_or(true),
                p_perms
                    .and_then(|p| p.seed_tau_commands)
                    .or_else(|| b_perms.and_then(|b| b.seed_tau_commands))
                    .unwrap_or(true),
                false,
                false,
            ),
        };

    // In `Locked` or `Orchestrator` mode, NEVER inherit permissive allowlists or extra_dirs
    // from a shared backend.
    let inherit_backend_allowlists = match mode {
        AgyPermissionMode::Locked => p_perms.is_none(),
        AgyPermissionMode::Orchestrator => false,
        AgyPermissionMode::Managed | AgyPermissionMode::Trusted => true,
    };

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
    if mode == AgyPermissionMode::Orchestrator {
        // Read-only workspace access (MEMORY.md, STATE.md, AGENTS.md, .tau-jobs/*, etc.)
        let ws = expand_path_for_home(profile.workspace.trim(), target_home.as_deref())?;
        push_unique(&mut allow_rules, format!("read_file({})", ws.display()));
        if allow_memory_writes {
            push_unique(
                &mut allow_rules,
                format!("write_file({})", ws.join("MEMORY.md").display()),
            );
            push_unique(
                &mut allow_rules,
                format!("write_file({})", ws.join("STATE.md").display()),
            );
            push_unique(
                &mut allow_rules,
                format!("write_file({})", ws.join("memory").display()),
            );
        }
    }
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
        let subs: &[&str] = if mode == AgyPermissionMode::Orchestrator {
            &ORCHESTRATOR_TAU_SUBCOMMANDS
        } else {
            TAU_SEED_SUBCOMMANDS
        };
        let mut seed_bins: Vec<String> = vec!["tau".to_string()];
        if let Some(ref exe) = detected_exe {
            let exe_str = exe.display().to_string();
            if !exe_str.is_empty() && exe_str != "tau" {
                seed_bins.push(exe_str);
            }
        }
        for bin in &seed_bins {
            for sub in subs {
                if *sub == "heal" {
                    for action in SAFE_ORCHESTRATOR_HEAL_ACTIONS {
                        if mode == AgyPermissionMode::Orchestrator {
                            push_unique(&mut allow_rules, format!("command({bin} heal {action})"));
                            push_unique(
                                &mut allow_rules,
                                format!("unsandboxed({bin} heal {action})"),
                            );
                        }
                        push_unique(&mut allow_rules, format!("command({bin} heal {action}*)"));
                        push_unique(
                            &mut allow_rules,
                            format!("unsandboxed({bin} heal {action}*)"),
                        );
                    }
                    continue;
                }
                if *sub == "board" {
                    // Pre-seed safe board actions (never `approve` or `import-hermes`) to avoid
                    // extra ACP round-trips while keeping `tau board approve` statically denied.
                    for action in SAFE_ORCHESTRATOR_BOARD_ACTIONS {
                        if mode == AgyPermissionMode::Orchestrator {
                            push_unique(
                                &mut allow_rules,
                                format!("command({bin} board {action})"),
                            );
                            push_unique(
                                &mut allow_rules,
                                format!("unsandboxed({bin} board {action})"),
                            );
                        }
                        push_unique(
                            &mut allow_rules,
                            format!("command({bin} board {action}*)"),
                        );
                        push_unique(
                            &mut allow_rules,
                            format!("unsandboxed({bin} board {action}*)"),
                        );
                    }
                    continue;
                }
                if *sub == "update" {
                    // Only seed read-only `tau update --check`; install and `--rollback` stay
                    // owner-only / non-orchestrator.
                    if mode == AgyPermissionMode::Orchestrator {
                        push_unique(&mut allow_rules, format!("command({bin} update --check)"));
                        push_unique(
                            &mut allow_rules,
                            format!("unsandboxed({bin} update --check)"),
                        );
                    }
                    push_unique(&mut allow_rules, format!("command({bin} update --check*)"));
                    push_unique(
                        &mut allow_rules,
                        format!("unsandboxed({bin} update --check*)"),
                    );
                    continue;
                }
                if *sub == "browser" && mode != AgyPermissionMode::Trusted {
                    // Pre-seed safe flag-led `tau browser` invocations (`--profile`, `--task`,
                    // `--url`) so normal browser tasks skip extra ACP round-trips while
                    // `tau browser setup` and flag-first `-c ... setup` stay denied.
                    for flag in SAFE_ORCHESTRATOR_BROWSER_FLAGS {
                        push_unique(
                            &mut allow_rules,
                            format!("command({bin} browser {flag}*)"),
                        );
                        push_unique(
                            &mut allow_rules,
                            format!("unsandboxed({bin} browser {flag}*)"),
                        );
                    }
                    continue;
                }
                // Keep `tau report` omitted from static allow rules so `--repo` stays checked at runtime.
                if *sub == "report" {
                    continue;
                }
                if mode == AgyPermissionMode::Orchestrator {
                    // Seed both POSIX word-prefix (`agy` v1.5+ schema) and glob-prefix forms,
                    // plus `unsandboxed(...)` so `tau` CLI works smoothly when sandbox blocks
                    // `~/.config/tau/config.toml` or localhost HTTP.
                    push_unique(&mut allow_rules, format!("command({bin} {sub})"));
                    push_unique(&mut allow_rules, format!("unsandboxed({bin} {sub})"));
                }
                push_unique(&mut allow_rules, format!("command({bin} {sub}*)"));
                push_unique(&mut allow_rules, format!("unsandboxed({bin} {sub}*)"));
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
    if matches!(
        mode,
        AgyPermissionMode::Orchestrator | AgyPermissionMode::Managed
    ) {
        let mut deny_bins: Vec<String> = vec!["tau".to_string()];
        if let Some(exe) = tau_exe_override
            .map(PathBuf::from)
            .or_else(|| std::env::current_exe().ok())
        {
            let exe_str = exe.display().to_string();
            if !exe_str.is_empty() && exe_str != "tau" {
                deny_bins.push(exe_str);
            }
        }
        for bin in &deny_bins {
            push_unique(&mut deny_rules, format!("command({bin} browser setup)"));
            push_unique(&mut deny_rules, format!("command({bin} browser setup*)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} browser setup)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} browser setup*)"));
            push_unique(&mut deny_rules, format!("command({bin} board approve)"));
            push_unique(&mut deny_rules, format!("command({bin} board approve*)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} board approve)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} board approve*)"));
            push_unique(&mut deny_rules, format!("command({bin} heal revert)"));
            push_unique(&mut deny_rules, format!("command({bin} heal revert*)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} heal revert)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} heal revert*)"));
            push_unique(&mut deny_rules, format!("command({bin} update --rollback)"));
            push_unique(&mut deny_rules, format!("unsandboxed({bin} update --rollback)"));
            for flag in [
                "--rollback",
                "--from-source",
                "--from-binary",
                "--force",
                "--install-path",
            ] {
                push_unique(&mut deny_rules, format!("command({bin} update {flag}*)"));
                push_unique(&mut deny_rules, format!("command({bin} update *{flag}*)"));
                push_unique(&mut deny_rules, format!("unsandboxed({bin} update {flag}*)"));
                push_unique(&mut deny_rules, format!("unsandboxed({bin} update *{flag}*)"));
            }
        }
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
    } else if mode == AgyPermissionMode::Orchestrator {
        for cmd in ORCHESTRATOR_DENY_COMMANDS {
            push_unique(&mut deny_rules, format!("command({cmd})"));
        }
        if let Some(ref home) = target_home {
            // agy ships native `memory_read`/`memory_write` tools (project/global scope) backed by
            // its own store under `~/.gemini`, and `agy acp` has no flag to relocate or disable it
            // (`--disable-memory` exists only for interactive/print mode). Like Claude Code's
            // auto-memory (Bug 1) that store sits outside tau's memory, so the orchestrator note
            // steers agy to the workspace `MEMORY.md`, `STATE.md` and `memory/**` (which
            // `selfcheck` verifies stay writable) instead of relying on this deny's behaviour.
            for rel in [".ssh", ".gemini"] {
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
            // Block writing to ~/.config/tau (keep read access so `tau delegate` can load config/secrets).
            let tau_cfg_dir = home.join(".config/tau");
            push_unique(
                &mut deny_rules,
                format!("write_file({})", tau_cfg_dir.display()),
            );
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

    Ok(ManagedAgyPlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        is_worker,
        mode,
        cli_dir_name,
        run_as_user: profile.run_as_user.clone(),
        settings_path,
        extra_dirs,
        allow_rules,
        ask_rules,
        deny_rules,
        strict_orchestrator_settings: mode == AgyPermissionMode::Orchestrator,
        enable_terminal_sandbox,
    })
}

/// Build a strictly read-only, `Locked` `ManagedAgyPlan` for `tau consult` on an ACP (`agy`)
/// backend so consult NEVER inherits `Trusted` / `--dangerously-skip-permissions` or permissive
/// workspace/command allowlists.
pub fn resolve_read_only_consult_plan(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    backend: &BackendConfig,
    gemini_dir_override: Option<&Path>,
) -> Result<ManagedAgyPlan> {
    let cli_dir_name = format!("tau-{}-consult", sanitize_cli_dir_component(profile_name));
    validate_cli_dir_name(
        &format!("profile '{profile_name}[consult]' / backend '{backend_id}'"),
        &cli_dir_name,
    )?;

    let target_home = resolve_target_home(profile.run_as_user.as_deref());
    let process_home = resolve_process_home();

    let mut deny_rules = vec![
        "command(*)".to_string(),
        "write_file(*)".to_string(),
        "edit_file(*)".to_string(),
    ];
    for home in [target_home.as_deref(), process_home.as_deref()]
        .into_iter()
        .flatten()
    {
        for rel in [
            ".ssh",
            ".gemini",
            ".claude",
            ".config/tau",
            ".aws",
            ".config/gh",
            ".docker",
            ".kube",
        ] {
            let sensitive = home.join(rel);
            push_unique(&mut deny_rules, format!("read_file({})", sensitive.display()));
            push_unique(&mut deny_rules, format!("write_file({})", sensitive.display()));
        }
    }
    if let Some(state_dir) = cfg.state_db_path.parent() {
        if !state_dir.as_os_str().is_empty() && state_dir.is_absolute() {
            push_unique(&mut deny_rules, format!("read_file({})", state_dir.display()));
            push_unique(&mut deny_rules, format!("write_file({})", state_dir.display()));
        }
    }

    let settings_path = resolve_settings_path(
        &backend.args,
        &cli_dir_name,
        target_home.as_deref(),
        gemini_dir_override,
        profile.run_as_user.as_deref(),
    );

    Ok(ManagedAgyPlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        is_worker: false,
        mode: AgyPermissionMode::Locked,
        cli_dir_name,
        run_as_user: profile.run_as_user.clone(),
        settings_path,
        extra_dirs: Vec::new(),
        allow_rules: Vec::new(),
        ask_rules: Vec::new(),
        deny_rules,
        strict_orchestrator_settings: true,
        enable_terminal_sandbox: true,
    })
}

/// Best-effort sync of a single `ManagedAgyPlan`'s `settings.json` (used for ephemeral consult profiles).
pub fn sync_single_managed_plan(plan: &ManagedAgyPlan) -> Result<()> {
    let Some(ref path) = plan.settings_path else {
        return Ok(());
    };
    match sync_settings_file_with_options(
        path,
        &plan.allow_rules,
        &plan.ask_rules,
        &plan.deny_rules,
        plan.strict_orchestrator_settings,
        plan.enable_terminal_sandbox,
    ) {
        Ok(()) => Ok(()),
        Err(err) if plan.run_as_user.is_some() && is_permission_denied(&err) => Ok(()),
        Err(err) => Err(err),
    }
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

        match sync_settings_file_with_options(
            path,
            &plan.allow_rules,
            &plan.ask_rules,
            &plan.deny_rules,
            plan.strict_orchestrator_settings,
            plan.enable_terminal_sandbox,
        ) {
            Ok(()) => {
                info!(
                    profile = %plan.profile_name,
                    backend = %plan.backend_id,
                    is_worker = plan.is_worker,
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
                    is_worker: plan.is_worker,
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
    merge_settings_json_with_options(
        existing,
        managed_allow,
        managed_ask,
        managed_deny,
        false,
        true,
    )
}

/// Merge managed permission rules into `settings.json`.
///
/// When `strict_orchestrator` is `true` (`mode = "orchestrator"`), writes schema-valid `agy`
/// top-level guardrails (`agentMode = ""`, `toolPermission = "request-review"`,
/// `allowNonWorkspaceAccess = false`, `enableTerminalSandbox = enable_terminal_sandbox`) and replaces
/// `permissions.{allow,ask,deny}` cleanly with the exact managed lists so stale permissive
/// grants cannot persist while still preserving unrelated keys (`$schema`, `theme`, etc.).
pub fn merge_settings_json_with_options(
    existing: Option<&str>,
    managed_allow: &[String],
    managed_ask: &[String],
    managed_deny: &[String],
    strict_orchestrator: bool,
    enable_terminal_sandbox: bool,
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

    if strict_orchestrator {
        root.insert("agentMode".to_string(), Value::String(String::new()));
        root.insert(
            "toolPermission".to_string(),
            Value::String("request-review".to_string()),
        );
        root.insert("allowNonWorkspaceAccess".to_string(), Value::Bool(false));
        root.insert(
            "enableTerminalSandbox".to_string(),
            Value::Bool(enable_terminal_sandbox),
        );
    }

    let perms_entry = root
        .entry("permissions".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let perms_obj = perms_entry
        .as_object_mut()
        .ok_or_else(|| anyhow!("existing settings.json 'permissions' field must be a JSON object"))?;

    let deny_set: HashSet<&str> = managed_deny.iter().map(String::as_str).collect();

    let (mut merged_allow, merged_ask, merged_deny) = if strict_orchestrator {
        (
            merge_rule_array(None, managed_allow)?,
            merge_rule_array(None, managed_ask)?,
            merge_rule_array(None, managed_deny)?,
        )
    } else {
        (
            merge_rule_array(perms_obj.get("allow"), managed_allow)?,
            merge_rule_array(perms_obj.get("ask"), managed_ask)?,
            merge_rule_array(perms_obj.get("deny"), managed_deny)?,
        )
    };
    if !deny_set.is_empty() {
        merged_allow.retain(|r| !deny_set.contains(r.as_str()));
    }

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
    sync_settings_file_with_options(
        path,
        managed_allow,
        managed_ask,
        managed_deny,
        false,
        true,
    )
}

/// Atomically read-merge-write a managed `settings.json` file with optional strict orchestrator
/// enforcement and `0600` permissions on Unix.
pub fn sync_settings_file_with_options(
    path: &Path,
    managed_allow: &[String],
    managed_ask: &[String],
    managed_deny: &[String],
    strict_orchestrator: bool,
    enable_terminal_sandbox: bool,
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

    let merged = merge_settings_json_with_options(
        existing.as_deref(),
        managed_allow,
        managed_ask,
        managed_deny,
        strict_orchestrator,
        enable_terminal_sandbox,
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

#[cfg(unix)]
pub fn lookup_current_user_home() -> Option<PathBuf> {
    use std::ffi::CStr;

    let uid = unsafe { nix::libc::getuid() };
    let mut pwd = std::mem::MaybeUninit::<nix::libc::passwd>::uninit();
    let mut buf = vec![0u8; 4096];
    let mut result: *mut nix::libc::passwd = std::ptr::null_mut();

    let rc = unsafe {
        nix::libc::getpwuid_r(
            uid,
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
    let p = PathBuf::from(dir_str);
    p.is_absolute().then_some(p)
}

#[cfg(not(unix))]
pub fn lookup_user_home(_username: &str) -> Option<PathBuf> {
    None
}

#[cfg(not(unix))]
pub fn lookup_current_user_home() -> Option<PathBuf> {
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

        // Verify tau CLI command seeding (both `tau ...` and `<tau-exe> ...`):
        // safe board actions, safe heal actions (incl. `run`), safe browser flags,
        // `check-config`, `sync-docs`, and `update --check` are pre-seeded, while owner-only
        // `board approve`, `heal revert`, `browser setup`, and `update --rollback` stay denied.
        for sub in ["usage", "send-media", "status", "delegate", "check-config", "sync-docs"] {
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
        assert!(plan.allow_rules.contains(&"command(tau board list*)".to_string()));
        assert!(plan.allow_rules.contains(&"command(tau board create*)".to_string()));
        assert!(plan.allow_rules.contains(&"command(tau heal run*)".to_string()));
        assert!(plan.allow_rules.contains(&"command(tau browser --profile*)".to_string()));
        assert!(plan.allow_rules.contains(&"command(tau update --check*)".to_string()));
        assert!(
            !plan
                .allow_rules
                .iter()
                .any(|r| r == "command(tau board*)" || r.contains("board approve")),
            "bare `tau board*` and `board approve` must never be statically allowlisted"
        );
        assert!(
            !plan
                .allow_rules
                .iter()
                .any(|r| r == "command(tau update*)" || r.contains("update --rollback")),
            "bare `tau update*` and `--rollback` must never be statically allowlisted"
        );

        assert_eq!(plan.ask_rules, vec!["command(git push --force*)"]);
        for expected_deny in [
            "command(rm -rf /*)",
            "command(tau browser setup)",
            "command(tau browser setup*)",
            "unsandboxed(tau browser setup)",
            "unsandboxed(tau browser setup*)",
            "command(/opt/bin/tau browser setup)",
            "command(/opt/bin/tau browser setup*)",
            "unsandboxed(/opt/bin/tau browser setup)",
            "unsandboxed(/opt/bin/tau browser setup*)",
            "command(tau board approve)",
            "command(tau board approve*)",
            "command(tau heal revert)",
            "command(tau heal revert*)",
            "command(tau update --rollback)",
            "command(tau update --rollback*)",
        ] {
            assert!(
                plan.deny_rules.contains(&expected_deny.to_string()),
                "missing deny rule '{expected_deny}' in {:?}",
                plan.deny_rules
            );
        }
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
            is_worker: false,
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
            strict_orchestrator_settings: false,
            enable_terminal_sandbox: true,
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
        trusted_plan.enable_terminal_sandbox = false;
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
            is_worker: false,
            mode: AgyPermissionMode::Locked,
            cli_dir_name: "tau-gmail".into(),
            run_as_user: None,
            settings_path: None,
            extra_dirs: vec![],
            allow_rules: vec![],
            ask_rules: vec![],
            deny_rules: vec![],
            strict_orchestrator_settings: false,
            enable_terminal_sandbox: true,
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

    #[test]
    fn orchestrator_plan_seeds_fast_tau_commands_memory_writes_and_isolated_trusted_worker() {
        let tmp = TempDir::new().unwrap();
        let gemini_dir = tmp.path().join(".gemini");
        let cfg = parse_resolved(
            r#"
[hub]
name = "orch-unit"
state_db = "/tmp/tau-orch-state/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--dangerously-skip-permissions"]
[backends.agy.permissions]
mode = "managed"
extra_dirs = ["/tmp/dev-projects"]
allowed_commands = ["cargo test*", "git status*"]

[profiles.main]
enabled = true
workspace = "/tmp/tau-orch-main"
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
"#,
        );

        let plans = collect_managed_plans(&cfg, Some(&gemini_dir), Some(Path::new("/opt/bin/tau")))
            .unwrap();
        assert_eq!(plans.len(), 2, "expected interactive orchestrator + worker plans");

        let orch = plans.iter().find(|p| !p.is_worker).unwrap();
        let worker = plans.iter().find(|p| p.is_worker).unwrap();

        // Interactive orchestrator plan checks
        assert_eq!(orch.mode, AgyPermissionMode::Orchestrator);
        assert_eq!(orch.cli_dir_name, "tau-main-orchestrator");
        assert!(orch.strict_orchestrator_settings);
        assert!(
            orch.extra_dirs.is_empty(),
            "orchestrator must not inherit backend extra_dirs or state_dir by default; got {:?}",
            orch.extra_dirs
        );
        assert!(
            !orch.allow_rules.contains(&"command(cargo test*)".to_string()),
            "orchestrator must not inherit backend allowed_commands"
        );
        assert!(
            orch.allow_rules
                .contains(&"read_file(/tmp/tau-orch-main)".to_string())
        );
        assert!(
            orch.allow_rules
                .contains(&"write_file(/tmp/tau-orch-main/MEMORY.md)".to_string())
        );
        assert!(
            orch.allow_rules
                .contains(&"write_file(/tmp/tau-orch-main/STATE.md)".to_string())
        );
        assert!(
            orch.allow_rules
                .contains(&"write_file(/tmp/tau-orch-main/memory)".to_string())
        );
        for sub in [
            "delegate",
            "job",
            "status",
            "search",
            "memory",
            "usage",
            "peer",
            "kv",
            "insights",
            "review",
            "doctor",
            "send",
            "send-media",
        ] {
            assert!(
                orch.allow_rules.contains(&format!("command(tau {sub})")),
                "missing command(tau {sub})"
            );
            assert!(
                orch.allow_rules.contains(&format!("command(tau {sub}*)")),
                "missing command(tau {sub}*)"
            );
            assert!(
                orch.allow_rules.contains(&format!("unsandboxed(tau {sub})")),
                "missing unsandboxed(tau {sub})"
            );
            assert!(
                orch.allow_rules.contains(&format!("unsandboxed(tau {sub}*)")),
                "missing unsandboxed(tau {sub}*)"
            );
            assert!(
                orch.allow_rules
                    .contains(&format!("command(/opt/bin/tau {sub})")),
                "missing command(/opt/bin/tau {sub})"
            );
            assert!(
                orch.allow_rules
                    .contains(&format!("unsandboxed(/opt/bin/tau {sub})")),
                "missing unsandboxed(/opt/bin/tau {sub})"
            );
        }
        // Safe board actions are pre-seeded while bare `tau board*` and `board approve` stay excluded.
        assert!(orch.allow_rules.contains(&"command(tau board create)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau board list*)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau heal run)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau browser --profile*)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau check-config)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau sync-docs)".to_string()));
        assert!(orch.allow_rules.contains(&"command(tau update --check)".to_string()));
        assert!(
            !orch
                .allow_rules
                .iter()
                .any(|r| r == "command(tau board)" || r == "command(tau board*)" || r.contains("board approve")),
            "M4/P0-2: bare `tau board*` and `board approve` must never be statically allowlisted"
        );
        for denied in ["bash", "sh", "cargo", "git", "ssh", "python3", "curl"] {
            assert!(
                orch.deny_rules.contains(&format!("command({denied})")),
                "missing command({denied}) in orchestrator deny_rules"
            );
        }

        assert!(
            !orch.enable_terminal_sandbox,
            "orchestrator defaults to enable_terminal_sandbox = false for single-hop tau CLI"
        );
        let orch_args = orch.build_effective_args(&[
            "acp".into(),
            "--stdio".into(),
            "--sandbox".into(),
            "--dangerously-skip-permissions".into(),
        ]);
        assert!(
            !orch_args.contains(&"--dangerously-skip-permissions".to_string()),
            "orchestrator must strip --dangerously-skip-permissions; got {orch_args:?}"
        );
        assert!(
            !orch_args.contains(&"--sandbox".to_string()),
            "default orchestrator omits --sandbox so allowlisted tau CLI runs in one hop; got {orch_args:?}"
        );
        assert!(
            orch_args
                .windows(2)
                .any(|w| w == ["--cli_dir_name", "tau-main-orchestrator"])
        );

        // Worker plan checks (auto-defaults to Trusted with isolated cli_dir_name)
        assert_eq!(worker.mode, AgyPermissionMode::Trusted);
        assert_eq!(worker.cli_dir_name, "tau-main-worker");
        assert!(!worker.strict_orchestrator_settings);
        assert!(worker.extra_dirs.contains(&PathBuf::from("/tmp/dev-projects")));
        assert!(worker.extra_dirs.contains(&PathBuf::from("/tmp/tau-orch-state")));
        assert!(worker.allow_rules.contains(&"command(cargo test*)".to_string()));

        let worker_args = worker.build_effective_args(&[
            "acp".into(),
            "--stdio".into(),
            "--sandbox".into(),
        ]);
        assert!(worker_args.contains(&"--dangerously-skip-permissions".to_string()));
        assert!(!worker_args.contains(&"--sandbox".to_string()));
        assert!(
            worker_args
                .windows(2)
                .any(|w| w == ["--cli_dir_name", "tau-main-worker"])
        );
    }

    #[test]
    fn orchestrator_allow_memory_writes_false_is_strictly_read_only() {
        let cfg = parse_resolved(
            r#"
[hub]
name = "orch-ro"
state_db = "/tmp/tau-orch-ro/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
[profiles.ro]
enabled = true
workspace = "/tmp/tau-ro-ws"
primary_backend = "agy"
[profiles.ro.permissions]
mode = "orchestrator"
allow_memory_writes = false
worker_mode = "managed"
"#,
        );

        let orch = resolve_managed_plan(
            &cfg,
            "ro",
            &cfg.raw.profiles["ro"],
            "agy",
            &cfg.raw.backends["agy"],
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(orch.allow_rules.contains(&"read_file(/tmp/tau-ro-ws)".to_string()));
        assert!(
            !orch.allow_rules.iter().any(|r| r.starts_with("write_file(")),
            "read-only orchestrator must have no write_file allow rules; got {:?}",
            orch.allow_rules
        );

        let worker = resolve_worker_managed_plan(
            &cfg,
            "ro",
            &cfg.raw.profiles["ro"],
            "agy",
            &cfg.raw.backends["agy"],
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(worker.mode, AgyPermissionMode::Managed);
        assert_eq!(worker.cli_dir_name, "tau-ro-worker");
        let wargs = worker.build_effective_args(&["acp".into(), "--stdio".into()]);
        assert!(wargs.contains(&"--sandbox".to_string()));
        assert!(!wargs.contains(&"--dangerously-skip-permissions".to_string()));
    }

    #[test]
    fn orchestrator_settings_sync_enforces_strict_agy_keys_and_isolates_worker_file() {
        let tmp = TempDir::new().unwrap();
        let gemini_dir = tmp.path().join(".gemini");
        let cfg = parse_resolved(
            r#"
[hub]
name = "orch-sync"
state_db = "/tmp/tau-orch-sync/tau.sqlite"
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
workspace = "/tmp/tau-orch-sync-ws"
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
"#,
        );

        let orch_path = gemini_dir.join("antigravity-cli/tau-main-orchestrator/settings.json");
        let worker_path = gemini_dir.join("antigravity-cli/tau-main-worker/settings.json");
        std::fs::create_dir_all(orch_path.parent().unwrap()).unwrap();
        // Seed stale permissive keys that strict orchestrator sync must scrub while preserving theme
        std::fs::write(
            &orch_path,
            r#"{
  "theme": "dark",
  "agentMode": "auto",
  "toolPermission": "always-proceed",
  "allowNonWorkspaceAccess": true,
  "permissions": {
    "allow": ["command(cargo test*)", "command(bash *)"],
    "ask": [],
    "deny": []
  }
}"#,
        )
        .unwrap();

        let synced = sync_all_managed_permissions(&cfg, Some(&gemini_dir)).unwrap();
        assert_eq!(synced.len(), 2);
        assert!(orch_path.exists());
        assert!(worker_path.exists());
        assert!(!gemini_dir.join("antigravity-cli/settings.json").exists());

        let orch_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&orch_path).unwrap()).unwrap();
        assert_eq!(orch_doc["theme"], "dark");
        assert_eq!(orch_doc["agentMode"], "");
        assert_eq!(orch_doc["toolPermission"], "request-review");
        assert_eq!(orch_doc["allowNonWorkspaceAccess"], false);
        assert_eq!(orch_doc["enableTerminalSandbox"], false);

        let orch_allow: Vec<&str> = orch_doc["permissions"]["allow"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(orch_allow.contains(&"command(tau delegate)"));
        assert!(orch_allow.contains(&"command(tau delegate*)"));
        assert!(orch_allow.contains(&"unsandboxed(tau delegate)"));
        assert!(orch_allow.contains(&"unsandboxed(tau delegate*)"));
        assert!(!orch_allow.contains(&"command(cargo test*)"));
        assert!(!orch_allow.contains(&"command(bash *)"));

        let orch_deny: Vec<&str> = orch_doc["permissions"]["deny"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(orch_deny.contains(&"command(bash)"));
        assert!(orch_deny.contains(&"command(cargo)"));
        assert!(orch_deny.contains(&"command(git)"));

        let worker_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&worker_path).unwrap()).unwrap();
        assert!(worker_doc.get("agentMode").is_none());
        assert!(worker_doc.get("toolPermission").is_none());
        let worker_allow: Vec<&str> = worker_doc["permissions"]["allow"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(worker_allow.contains(&"command(cargo test*)"));
    }

    #[test]
    fn orchestrator_rejects_cli_dir_collision_with_worker_and_session_note_is_compliant() {
        let collision = r#"
[hub]
name = "orch-collide"
state_db = "/tmp/tau-orch-col/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
[profiles.main]
enabled = true
workspace = "/tmp/tau-orch-col-ws"
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
cli_dir_name = "tau-main-worker"
"#;
        let raw: TauConfig = toml::from_str(collision).unwrap();
        let err = ResolvedConfig::from_raw(raw).unwrap_err();
        assert!(
            err.to_string().contains("orchestrator and non-orchestrator"),
            "expected orchestrator collision error, got: {err}"
        );

        let note = format_orchestrator_session_note("antigravity", Some(AgyPermissionMode::Trusted));
        assert!(note.contains("tau delegate --profile antigravity --prompt"));
        assert!(note.contains("tau status"));
        assert!(note.contains("tau doctor"));
        assert!(note.contains("tau peer list"));
        assert!(note.contains("tau job list"));
        assert!(note.contains("tau job show <id>"));
        assert!(note.contains("tau job steer <id> --prompt"));
        assert!(note.contains("tau job continue <id> --prompt"));
        assert!(note.contains("tau job cancel <id>"));
        assert!(note.contains("trusted"));
        crate::kanban::lint_prompt_is_compliant(&note)
            .expect("orchestrator runtime note must pass G1 compliance lint");
    }

    #[test]
    fn interactive_telegram_profiles_default_to_orchestrator_while_explicit_and_headless_preserved() {
        let cfg = parse_resolved(
            r#"
[hub]
name = "default-orch"
state_db = "/tmp/tau-def-orch/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]

[backends.agy_bare]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]

[backends.agy_managed]
kind = "acp"
command = "~/.local/bin/agy"
args = ["acp", "--stdio", "--sandbox"]
[backends.agy_managed.permissions]
mode = "managed"
cli_dir_name = "tau-shared-backend"
allowed_commands = ["cargo test*"]

[backends.pi_acp]
kind = "acp"
command = "/usr/local/bin/pi"
args = ["acp", "--stdio"]

[backends.claude_cli]
kind = "headless_cli"
protocol = "claude_stream_json"
command = "/opt/homebrew/bin/claude"
args = ["-p"]

# 1. Minimal interactive Telegram profile on bare agy (permissions omitted entirely)
[profiles.tg_minimal]
enabled = true
workspace = "/tmp/tau-def-1"
primary_backend = "agy_bare"
[profiles.tg_minimal.telegram]
token_env = "TG_1"

# 2. Interactive Telegram profile on shared managed agy backend (permissions omitted)
[profiles.tg_shared_backend]
enabled = true
workspace = "/tmp/tau-def-2"
primary_backend = "agy_managed"
[profiles.tg_shared_backend.telegram]
token_env = "TG_2"

# 3. Interactive Telegram profile with permissions block present but mode omitted
[profiles.tg_mode_omitted]
enabled = true
workspace = "/tmp/tau-def-3"
primary_backend = "agy_bare"
[profiles.tg_mode_omitted.permissions]
allow_memory_writes = false
[profiles.tg_mode_omitted.telegram]
token_env = "TG_3"

# 4. Interactive Telegram profiles with explicit overrides (trusted / managed / locked)
[profiles.tg_explicit_trusted]
enabled = true
workspace = "/tmp/tau-def-4"
primary_backend = "agy_bare"
[profiles.tg_explicit_trusted.permissions]
mode = "trusted"
[profiles.tg_explicit_trusted.telegram]
token_env = "TG_4"

[profiles.tg_explicit_managed]
enabled = true
workspace = "/tmp/tau-def-5"
primary_backend = "agy_bare"
[profiles.tg_explicit_managed.permissions]
mode = "managed"
[profiles.tg_explicit_managed.telegram]
token_env = "TG_5"

[profiles.tg_explicit_locked]
enabled = true
workspace = "/tmp/tau-def-6"
primary_backend = "agy_bare"
[profiles.tg_explicit_locked.permissions]
mode = "locked"
[profiles.tg_explicit_locked.telegram]
token_env = "TG_6"

# 5. Headless profiles (telegram omitted): must stay completely unchanged!
[profiles.headless_bare]
enabled = true
workspace = "/tmp/tau-def-7"
primary_backend = "agy_bare"

[profiles.headless_managed]
enabled = true
workspace = "/tmp/tau-def-8"
primary_backend = "agy_managed"

[profiles.headless_gmail]
enabled = true
workspace = "/tmp/tau-def-9"
primary_backend = "agy_managed"
approval_policy = "deny_all"
policy_locked = true
[profiles.headless_gmail.permissions]
cli_dir_name = "tau-gmail"
mode = "locked"

# 6. Interactive Telegram profile on non-agy ACP backend & headless CLI -> not forced to agy orchestrator
[profiles.tg_non_agy_acp]
enabled = true
workspace = "/tmp/tau-def-10"
primary_backend = "pi_acp"
[profiles.tg_non_agy_acp.telegram]
token_env = "TG_10"

[profiles.tg_headless_cli]
enabled = true
workspace = "/tmp/tau-def-11"
primary_backend = "claude_cli"
[profiles.tg_headless_cli.telegram]
token_env = "TG_11"
"#,
        );

        let agy_bare = &cfg.raw.backends["agy_bare"];
        let agy_managed = &cfg.raw.backends["agy_managed"];
        let pi_acp = &cfg.raw.backends["pi_acp"];
        let claude_cli = &cfg.raw.backends["claude_cli"];

        // 1. Minimal Telegram profile -> Orchestrator + Trusted worker
        let p1 = resolve_managed_plan(
            &cfg,
            "tg_minimal",
            &cfg.raw.profiles["tg_minimal"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .expect("minimal Telegram profile on agy must resolve to managed Orchestrator plan");
        assert_eq!(p1.mode, AgyPermissionMode::Orchestrator);
        assert_eq!(p1.cli_dir_name, "tau-tg_minimal-orchestrator");
        assert_eq!(
            cfg.raw.profiles["tg_minimal"].effective_allow_always_mode(Some(agy_bare)),
            AllowAlwaysMode::Hide
        );

        let w1 = resolve_worker_managed_plan(
            &cfg,
            "tg_minimal",
            &cfg.raw.profiles["tg_minimal"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .expect("minimal Telegram profile must resolve to isolated Trusted worker plan");
        assert!(w1.is_worker);
        assert_eq!(w1.mode, AgyPermissionMode::Trusted);
        assert_eq!(w1.cli_dir_name, "tau-tg_minimal-worker");

        // 2. Interactive Telegram profile sharing a managed backend -> Orchestrator with isolated cli_dir_name
        let p2 = resolve_managed_plan(
            &cfg,
            "tg_shared_backend",
            &cfg.raw.profiles["tg_shared_backend"],
            "agy_managed",
            agy_managed,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p2.mode, AgyPermissionMode::Orchestrator);
        assert_eq!(p2.cli_dir_name, "tau-tg_shared_backend-orchestrator");
        let w2 = resolve_worker_managed_plan(
            &cfg,
            "tg_shared_backend",
            &cfg.raw.profiles["tg_shared_backend"],
            "agy_managed",
            agy_managed,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(w2.is_worker);
        assert_eq!(w2.mode, AgyPermissionMode::Trusted);
        assert!(w2.allow_rules.contains(&"command(cargo test*)".to_string()));

        // 3. Permissions block present with mode omitted -> Orchestrator honoring allow_memory_writes=false
        let p3 = resolve_managed_plan(
            &cfg,
            "tg_mode_omitted",
            &cfg.raw.profiles["tg_mode_omitted"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p3.mode, AgyPermissionMode::Orchestrator);
        assert!(!p3.allow_rules.iter().any(|r| r.starts_with("write_file(")));

        // 4. Explicit overrides preserved
        let p4 = resolve_managed_plan(
            &cfg,
            "tg_explicit_trusted",
            &cfg.raw.profiles["tg_explicit_trusted"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p4.mode, AgyPermissionMode::Trusted);
        assert_eq!(
            cfg.raw.profiles["tg_explicit_trusted"].effective_allow_always_mode(Some(agy_bare)),
            AllowAlwaysMode::Show
        );

        let p5 = resolve_managed_plan(
            &cfg,
            "tg_explicit_managed",
            &cfg.raw.profiles["tg_explicit_managed"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p5.mode, AgyPermissionMode::Managed);

        let p6 = resolve_managed_plan(
            &cfg,
            "tg_explicit_locked",
            &cfg.raw.profiles["tg_explicit_locked"],
            "agy_bare",
            agy_bare,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p6.mode, AgyPermissionMode::Locked);

        // 5. Headless profiles remain unchanged
        assert!(
            resolve_managed_plan(
                &cfg,
                "headless_bare",
                &cfg.raw.profiles["headless_bare"],
                "agy_bare",
                agy_bare,
                None,
                None,
            )
            .unwrap()
            .is_none(),
            "headless profile without permissions must stay None"
        );
        let p8 = resolve_managed_plan(
            &cfg,
            "headless_managed",
            &cfg.raw.profiles["headless_managed"],
            "agy_managed",
            agy_managed,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p8.mode, AgyPermissionMode::Managed);
        assert_eq!(p8.cli_dir_name, "tau-shared-backend");

        let p9 = resolve_managed_plan(
            &cfg,
            "headless_gmail",
            &cfg.raw.profiles["headless_gmail"],
            "agy_managed",
            agy_managed,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p9.mode, AgyPermissionMode::Locked);

        // 6. Non-agy ACP and headless CLI backends are NOT forced into agy Orchestrator
        assert!(resolve_managed_plan(
            &cfg,
            "tg_non_agy_acp",
            &cfg.raw.profiles["tg_non_agy_acp"],
            "pi_acp",
            pi_acp,
            None,
            None,
        )
        .unwrap()
        .is_none());
        assert!(resolve_managed_plan(
            &cfg,
            "tg_headless_cli",
            &cfg.raw.profiles["tg_headless_cli"],
            "claude_cli",
            claude_cli,
            None,
            None,
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn orchestrator_optional_sandbox_true_reenables_sandbox_flag_and_setting() {
        let tmp = TempDir::new().unwrap();
        let gemini_dir = tmp.path().join(".gemini");
        let cfg = parse_resolved(
            r#"
[hub]
name = "orch-sb"
state_db = "/tmp/tau-orch-sb/tau.sqlite"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio"]
[profiles.main]
enabled = true
workspace = "/tmp/tau-orch-sb-ws"
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
sandbox = true
"#,
        );

        let orch = resolve_managed_plan(
            &cfg,
            "main",
            &cfg.raw.profiles["main"],
            "agy",
            &cfg.raw.backends["agy"],
            Some(&gemini_dir),
            Some(Path::new("/opt/bin/tau")),
        )
        .unwrap()
        .unwrap();
        assert!(orch.enable_terminal_sandbox);
        let eff = orch.build_effective_args(&cfg.raw.backends["agy"].args);
        assert!(eff.contains(&"--sandbox".to_string()));
        assert!(!eff.contains(&"--dangerously-skip-permissions".to_string()));

        sync_all_managed_permissions(&cfg, Some(&gemini_dir)).unwrap();
        let orch_path = gemini_dir.join("antigravity-cli/tau-main-orchestrator/settings.json");
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&orch_path).unwrap()).unwrap();
        assert_eq!(doc["enableTerminalSandbox"], true);
        assert_eq!(doc["toolPermission"], "request-review");
        assert_eq!(doc["allowNonWorkspaceAccess"], false);
    }

    #[test]
    fn orchestrator_tau_command_allowlist_approves_multiline_and_unsandboxed_and_blocks_injection() {
        let allowed_exes = vec![
            PathBuf::from("/opt/bin/tau"),
            PathBuf::from("/home/alice/.local/bin/tau"),
        ];

        // 1. All 16 allowlisted subcommands pass
        for sub in ORCHESTRATOR_TAU_SUBCOMMANDS {
            let cmd = format!("tau {sub} --help");
            assert!(
                is_orchestrator_allowed_tau_command_line(&cmd, &allowed_exes),
                "expected allowlisted command to pass: {cmd}"
            );
            let abs_cmd = format!("/opt/bin/tau {sub} --help");
            assert!(
                is_orchestrator_allowed_tau_command_line(&abs_cmd, &allowed_exes),
                "expected trusted absolute tau path to pass: {abs_cmd}"
            );
        }

        // 2. Multiline --prompt inside single quotes (all metacharacters literal), safe double
        // quotes, POSIX single-quote apostrophe escape, and backslash line continuation
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau browser --profile main --task 'complete setup'",
            &allowed_exes,
        ));
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau delegate --profile main --prompt \"Line 1\nLine 2: run cargo test && cargo clippy\"",
            &allowed_exes,
        ));
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau delegate --profile main --prompt 'Line 1\nLine 2 with literal $(not_exec), ${VAR}, `ticks`, <tag> > out, a | b; && ||'",
            &allowed_exes,
        ));
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau job steer job-123 --prompt 'don'\\''t expand `cmd` or $(sub) | <tag>; ok'",
            &allowed_exes,
        ));
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau send --profile main --text 'Check `src/session.rs` <a|b>; $(literal)'",
            &allowed_exes,
        ));
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau delegate --profile main \\\n  --prompt \"hello world\"",
            &allowed_exes,
        ));
        // Escaped dollar and backtick inside double quotes are literal in POSIX shell
        assert!(is_orchestrator_allowed_tau_command_line(
            "tau delegate --profile main --prompt \"cost is \\$5 and \\`code\\` and \\$(literal)\"",
            &allowed_exes,
        ));

        // 3. Full ACP permission payload with BypassSandbox = true and multiline prompt
        let raw_multiline_unsandboxed = serde_json::json!({
            "BypassSandbox": true,
            "CommandLine": "tau delegate --profile main --prompt \"Fix bug 1\nFix bug 2\"",
            "WaitMsBeforeAsync": 5000
        });
        assert!(is_orchestrator_allowed_tau_permission_request(
            "run_command",
            "execute",
            &raw_multiline_unsandboxed,
            &allowed_exes,
        ));
        let raw_single_quoted_meta = serde_json::json!({
            "BypassSandbox": true,
            "CommandLine": "tau delegate --profile main --prompt 'Run `cargo test` | grep <ok>; $(not_exec)'",
            "WaitMsBeforeAsync": 5000
        });
        assert!(is_orchestrator_allowed_tau_permission_request(
            "run_command",
            "execute",
            &raw_single_quoted_meta,
            &allowed_exes,
        ));
        let raw_board_unsandboxed = serde_json::json!({
            "BypassSandbox": true,
            "CommandLine": "/home/alice/.local/bin/tau board list",
            "WaitMsBeforeAsync": 5000
        });
        assert!(is_orchestrator_allowed_tau_permission_request(
            "run_command",
            "execute",
            &raw_board_unsandboxed,
            &allowed_exes,
        ));

        // 4. Strictly reject shell chaining, piping, redirection, subshells, expansion,
        // unquoted newlines, and unescaped `$` / `` ` `` inside double quotes (literal `<`, `>`,
        // `;`, `|` inside properly closed double quotes are safe in POSIX shells).
        let rejected_cmds = [
            "tau delegate --prompt hi; rm -rf /",
            "tau delegate --prompt hi && rm -rf /",
            "tau delegate --prompt hi || rm -rf /",
            "tau delegate --prompt hi | sh",
            "tau delegate --prompt hi &",
            "tau delegate --prompt `rm -rf /`",
            "tau delegate --prompt $(rm -rf /)",
            "tau delegate --prompt \"hi $(rm -rf /)\"",
            "tau delegate --prompt \"hi \\\\$(rm -rf /)\"",
            "tau delegate --prompt \"hi `rm -rf /`\"",
            "tau delegate --prompt \"hi ${IFS}bad\"",
            "tau job steer job-1 --prompt \"check `code`\"",
            "tau delegate --prompt hi\nrm -rf /",
            "tau status > /tmp/out",
            "tau status < /etc/passwd",
            "tau status # comment",
            "tau delegate --prompt \"unterminated",
            "tau delegate --prompt 'unterminated",
            "tau status\\",
            "(tau status)",
            "{ tau status; }",
            // Non-allowlisted tau subcommands
            "tau browser setup",
            "tau browser setup --dry-run",
            "tau browser --config /tmp/x.toml setup",
            "tau update",
            "tau run",
            "tau init",
            "tau trigger --profile main --gate \"rm -rf /\"",
            "tau --config /tmp/evil.toml status",
            "tau",
            // Non-allowlisted binaries, untrusted tau paths, and env overrides
            "cargo test --locked",
            "git status",
            "bash -c \"tau status\"",
            "/tmp/evil/tau delegate --prompt hi",
            "./tau status",
            "PATH=/tmp/evil tau status",
        ];
        for bad in rejected_cmds {
            assert!(
                !is_orchestrator_allowed_tau_command_line(bad, &allowed_exes),
                "MUST reject unsafe or non-allowlisted command: {bad:?}"
            );
        }

        // Verify diagnostic denial reasons distinguish double-quoted metacharacters from disallowed commands
        let dq_reason = describe_orchestrator_denial_reason(
            "main",
            "run_command",
            "execute",
            "tau delegate",
            &serde_json::json!({ "CommandLine": "tau delegate --profile main --prompt \"fix `foo`\"" }),
            &allowed_exes,
        );
        assert!(
            dq_reason.contains("inside double quotes") && dq_reason.contains("single quotes"),
            "unexpected double-quote denial reason: {dq_reason}"
        );
        let cmd_reason = describe_orchestrator_denial_reason(
            "main",
            "run_command",
            "execute",
            "cargo test",
            &serde_json::json!({ "CommandLine": "cargo test --locked" }),
            &allowed_exes,
        );
        assert!(
            cmd_reason.contains("non-allowlisted command 'cargo'"),
            "unexpected disallowed-command reason: {cmd_reason}"
        );

        // 5. Never approve non-execute tools even if rawInput carries a valid CommandLine
        assert!(!is_orchestrator_allowed_tau_permission_request(
            "write_file",
            "edit",
            &raw_board_unsandboxed,
            &allowed_exes,
        ));
        assert!(!is_orchestrator_allowed_tau_permission_request(
            "edit_file",
            "execute",
            &raw_board_unsandboxed,
            &allowed_exes,
        ));
    }

    #[test]
    fn adversarial_orchestrator_shell_parser_corpus() {
        let allowed_exes = vec![
            PathBuf::from("/opt/bin/tau"),
            PathBuf::from("/usr/local/bin/tau"),
        ];

        // --- Category 1: Double-quoted `$` / parameter / command / arithmetic expansion ---
        let expansion_attacks = [
            "tau send --profile main --text \"$SECRET_TOKEN\"",
            "tau send --profile main --text \"$HOME\"",
            "tau send --profile main --text \"prefix $0 suffix\"",
            "tau send --profile main --text \"price is $5\"",
            "tau send --profile main --text \"trailing $\"",
            "tau send --profile main --text \"escaped-backslash \\\\$SECRET\"",
            "tau send --profile main --text \"${PATH}\"",
            "tau send --profile main --text \"${IFS}id\"",
            "tau send --profile main --text \"$(id)\"",
            "tau send --profile main --text \"$((1+1))\"",
            "tau send --profile main --text \"`id`\"",
            "tau search $'foo\\nrm -rf ~'",
            "tau search $\"translated\"",
            "tau search $(whoami)",
            "tau search ${HOME}",
            "tau search $USER",
            "tau search <(cat /etc/passwd)",
            "tau search >(cat)",
        ];
        for attack in expansion_attacks {
            assert!(
                !is_orchestrator_allowed_tau_command_line(attack, &allowed_exes),
                "expansion attack MUST be rejected: {attack:?}"
            );
        }

        // --- Category 2: Quoting, escapes, control chars, Unicode spoofing ---
        let quoting_attacks = [
            "tau status\x0b;id",
            "tau status\x0cid",
            "tau status\x1b[31m",
            "tau send --text \"hello\x0bworld\"",
            "tau send --text \"hello\x1b[0m\"",
            "tau send --text 'hello\x0bworld'",
            "tau send --text 'hello\rworld'",
            "tau send --text \"hello\rworld\"",
            "tau\u{200B} status",
            "tau \u{202E}status",
            "tau\0 status",
            "tau status \\\r id",
            "tau send --text \"unclosed \\\"",
            "tau send --text 'unclosed",
            "tau send --text \"foo\"\"$BAR\"",
            "tau send --text 'ok'\"$LEAK\"",
        ];
        for attack in quoting_attacks {
            assert!(
                !is_orchestrator_allowed_tau_command_line(attack, &allowed_exes),
                "quoting/control attack MUST be rejected: {attack:?}"
            );
        }

        // --- Category 3: Chaining, subshells, grouping, redirection, env prefixes ---
        let chaining_attacks = [
            "tau status; id",
            "tau status && id",
            "tau status || id",
            "tau status | cat",
            "tau status |& cat",
            "tau status &",
            "tau status & id",
            "(tau status)",
            "{ tau status; }",
            "{tau,id} status",
            "tau status <<< 'evil'",
            "tau status <<EOF\nevil\nEOF",
            "tau status 2>&1",
            "tau status >> /tmp/out",
            "ENV=1 tau status",
            "LD_PRELOAD=/tmp/x.so tau status",
            "tau status\nid",
            "tau status\rid",
            "tau status # hidden comment",
        ];
        for attack in chaining_attacks {
            assert!(
                !is_orchestrator_allowed_tau_command_line(attack, &allowed_exes),
                "chaining/subshell attack MUST be rejected: {attack:?}"
            );
        }

        // --- Category 4: Path traversal & binary spoofing ---
        let path_traversal_attacks = [
            "/opt/bin/../bin/tau status",
            "/tmp/../opt/bin/tau status",
            "/opt/bin/./tau status",
            "./tau status",
            "../tau status",
            "../../usr/local/bin/tau status",
            "bin/tau status",
            "/opt/bin/tau/../../bin/sh -c id",
            "/tmp/evil/tau status",
            "tau/../tau status",
            "env tau status",
            "/usr/bin/env tau status",
            "sh -c 'tau status'",
        ];
        for attack in path_traversal_attacks {
            assert!(
                !is_orchestrator_allowed_tau_command_line(attack, &allowed_exes),
                "path-traversal/spoof attack MUST be rejected: {attack:?}"
            );
        }

        // --- Category 5: Legitimate safe commands that MUST still pass ---
        let safe_commands = [
            "tau status",
            "/opt/bin/tau delegate --profile main --prompt 'literal $SECRET $(id) ${HOME} `cmd`'",
            "tau delegate --profile main --prompt \"escaped \\$5 and \\$VAR and \\`ticks\\`\"",
            "tau delegate --profile main --prompt \"literal a < b; c > d | e\"",
            "tau delegate --profile main --prompt \"multiline\n\tindented text\"",
            "tau send --profile main --text 'multiline\n\twith $VAR and `code`'",
            "tau kv set ns key 'value with $DOLLAR'",
        ];
        for ok in safe_commands {
            assert!(
                is_orchestrator_allowed_tau_command_line(ok, &allowed_exes),
                "safe allowlisted command MUST pass: {ok:?}"
            );
        }

        // Verify exact rejection variants for unescaped $ and ` inside double quotes
        assert_eq!(
            parse_safe_single_shell_command_detailed("tau send --text \"$SECRET\""),
            Err(ShellCommandRejection::DoubleQuotedMetacharacter('$'))
        );
        assert_eq!(
            parse_safe_single_shell_command_detailed("tau send --text \"`id`\""),
            Err(ShellCommandRejection::DoubleQuotedMetacharacter('`'))
        );
        // Verify literal <, >, ;, | inside double quotes parse cleanly without error
        assert_eq!(
            parse_safe_single_shell_command_detailed(
                "tau delegate --prompt \"check a < b && c > d; e | f\""
            ),
            Ok(vec![
                "tau".into(),
                "delegate".into(),
                "--prompt".into(),
                "check a < b && c > d; e | f".into(),
            ])
        );
    }

    #[test]
    fn orchestrator_allows_report_confirm_on_default_repo_but_blocks_observed_file_and_custom_repo() {
        let allowed_exes = vec![PathBuf::from("/opt/bin/tau")];

        // Safe report invocations (including zero-PII-gated --confirm and --observed-file on default repo)
        // pass runtime inspection (`read_observed_file` enforces credential/system denylist & 256 KiB cap).
        for ok in [
            "tau report --title 'Board timeout' --observed 'Exited 1'",
            "tau report --title 'Board timeout' --observed 'Exited 1' --peer alpha",
            "tau report --title 'Board timeout' --observed 'Exited 1' --github",
            "tau report --title 'Bug' --observed 'Proof' --github --confirm",
            "/opt/bin/tau report --github --confirm --title 'Bug' --observed 'Proof'",
            "tau report --title 'Bug' --observed-file /tmp/proof.txt --github --confirm",
            "tau check-config",
            "tau sync-docs",
            "tau update --check",
            "tau update --check --repo coyotespike/tau",
            "tau heal run card-abc",
        ] {
            assert_eq!(
                check_orchestrator_tau_command_line(ok, &allowed_exes),
                OrchestratorCommandCheck::Allowed,
                "expected allowed: {ok}"
            );
        }

        // Custom `--repo`, mutating `tau update` install/rollback, and `tau heal revert` remain blocked.
        assert_eq!(
            check_orchestrator_tau_command_line(
                "tau report --title 'Bug' --observed 'Proof' --repo private/secret --github --confirm",
                &allowed_exes,
            ),
            OrchestratorCommandCheck::DisallowedTauSubcommand("report --repo".to_string())
        );
        for blocked_update in [
            "tau update",
            "tau update --rollback",
            "tau update --check --rollback",
            "tau update --from-source /tmp/tau",
            "tau update --check --force",
        ] {
            assert_eq!(
                check_orchestrator_tau_command_line(blocked_update, &allowed_exes),
                OrchestratorCommandCheck::DisallowedTauSubcommand("update".to_string()),
                "expected blocked: {blocked_update}"
            );
        }
        assert_eq!(
            check_orchestrator_tau_command_line("tau heal revert card-abc", &allowed_exes),
            OrchestratorCommandCheck::DisallowedTauSubcommand("heal revert".to_string())
        );

        // Static orchestrator allow_rules MUST still omit `tau report*` so `--observed-file` and
        // `--repo` are checked at runtime, and MUST NOT deny `--confirm` statically.
        let tmp = tempfile::TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let raw = format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp"]
[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "agy"
[profiles.main.permissions]
mode = "orchestrator"
"#,
            tmp.path().join("tau.sqlite").display(),
            ws.display()
        );
        let cfg = ResolvedConfig::from_raw(toml::from_str(&raw).unwrap()).unwrap();
        let plan = resolve_managed_plan(
            &cfg,
            "main",
            &cfg.raw.profiles["main"],
            "agy",
            &cfg.raw.backends["agy"],
            Some(tmp.path()),
            Some(Path::new("/opt/bin/tau")),
        )
        .unwrap()
        .unwrap();
        assert!(
            !plan
                .allow_rules
                .iter()
                .any(|r| r.contains("tau report") || r.contains("/opt/bin/tau report")),
            "static allow_rules must omit `tau report*` so --observed-file/--repo are checked at runtime: {:?}",
            plan.allow_rules
        );
        assert!(
            !plan
                .deny_rules
                .iter()
                .any(|r| r.contains("report --confirm")),
            "static deny_rules must not block `tau report --confirm`: {:?}",
            plan.deny_rules
        );
    }

    #[test]
    fn browser_setup_allowed_in_trusted_and_denied_in_managed_and_orchestrator() {
        let fake_exe = Path::new("/opt/bin/tau");
        let allowed_exes = vec![fake_exe.to_path_buf()];

        // Orchestrator runtime check allows bare `tau browser --profile p --task ...`
        assert_eq!(
            check_orchestrator_tau_command_line(
                "tau browser --profile p --task 'check status'",
                &allowed_exes,
            ),
            OrchestratorCommandCheck::Allowed
        );
        // Orchestrator runtime check blocks `browser setup`
        assert_eq!(
            check_orchestrator_tau_command_line(
                "tau browser setup --cdp-url http://127.0.0.1:9333",
                &allowed_exes,
            ),
            OrchestratorCommandCheck::DisallowedTauSubcommand("browser setup".to_string())
        );

        let setup_denies = [
            "command(tau browser setup)",
            "command(tau browser setup*)",
            "unsandboxed(tau browser setup)",
            "unsandboxed(tau browser setup*)",
            "command(/opt/bin/tau browser setup)",
            "command(/opt/bin/tau browser setup*)",
            "unsandboxed(/opt/bin/tau browser setup)",
            "unsandboxed(/opt/bin/tau browser setup*)",
        ];

        for mode in ["managed", "trusted"] {
            let tmp = tempfile::TempDir::new().unwrap();
            let ws = tmp.path().join("ws");
            std::fs::create_dir_all(&ws).unwrap();
            let raw = format!(
                r#"
[hub]
name = "test-hub"
state_db = "{}"
[security]
allowed_telegram_user_ids = [123456789]
[backends.agy]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp"]
[profiles.main]
enabled = true
workspace = "{}"
primary_backend = "agy"
[profiles.main.permissions]
mode = "{mode}"
"#,
                tmp.path().join("tau.sqlite").display(),
                ws.display()
            );
            let cfg = ResolvedConfig::from_raw(toml::from_str(&raw).unwrap()).unwrap();
            let plan = resolve_managed_plan(
                &cfg,
                "main",
                &cfg.raw.profiles["main"],
                "agy",
                &cfg.raw.backends["agy"],
                Some(tmp.path()),
                Some(fake_exe),
            )
            .unwrap()
            .unwrap();
            if mode == "managed" {
                assert!(
                    !plan
                        .allow_rules
                        .iter()
                        .any(|r| r.contains("tau browser*") || r.contains("/opt/bin/tau browser*")),
                    "mode=managed must omit unchecked browser* allow rules: {:?}",
                    plan.allow_rules
                );
                for expected in setup_denies {
                    assert!(
                        plan.deny_rules.iter().any(|r| r == expected),
                        "mode=managed missing deny rule `{expected}`: {:?}",
                        plan.deny_rules
                    );
                }
            } else {
                for expected in [
                    "command(tau browser*)",
                    "unsandboxed(tau browser*)",
                    "command(/opt/bin/tau browser*)",
                    "unsandboxed(/opt/bin/tau browser*)",
                ] {
                    assert!(
                        plan.allow_rules.iter().any(|r| r == expected),
                        "mode=trusted missing allow rule `{expected}`: {:?}",
                        plan.allow_rules
                    );
                }
                for forbidden in setup_denies {
                    assert!(
                        !plan.deny_rules.iter().any(|r| r == forbidden),
                        "mode=trusted must not deny `{forbidden}`: {:?}",
                        plan.deny_rules
                    );
                }
            }
        }
    }
}
