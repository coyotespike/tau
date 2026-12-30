//! Local MLX Qwen3.5-9B Vision+DOM browser harness installer (`tau browser setup --local`)
//! and remote SSH browser wrapper installer (`tau browser setup --ssh <target>`).
//!
//! `--local` bootstraps a standalone local browser agent on macOS Apple Silicon:
//! - Creates an isolated Python venv at `~/.local/lib/tau-local-browser/.venv` (`uv` preferred,
//!   `python3 -m venv` fallback) with `mlx-vlm`, `pillow`, `websockets`, and `huggingface-hub`.
//! - Atomically installs embedded zero-PII harness scripts (`cdp_client.py`, `reaper.py`,
//!   `runner.py` as `0644`), wrapper `~/.local/bin/tau-local-browser` (`0755`), and starter
//!   `~/.config/tau/browser-instructions.md` (create-if-missing; never overwrites user edits).
//! - Backs up `config.toml` and idempotently inserts `[backends.local_qwen_browser]` (preserving
//!   comments and formatting), plus optionally sets `browser_backend = "local_qwen_browser"` when
//!   `--set-default` is passed.
//! - Verifies Chrome CDP reachability and prints the exact Chrome launch command if unreachable.
//!
//! `--ssh <target>` installs a lightweight remote SSH wrapper (`~/.local/bin/tau-remote-browser-<backend_name>`)
//! that pipes prompts over stdin to a remote host's `tau-local-browser` binary with zero remote
//! shell-quoting injection, registers `[backends.<backend_name>]`, and checks SSH reachability.

use anyhow::{bail, Context, Result};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::config::{expand_tilde, expand_tilde_str, ResolvedConfig};
use crate::doctor::{check_browser_cdp, CheckStatus};
use crate::init::detect_binary;

pub const DEFAULT_LOCAL_BROWSER_MODEL: &str = "mlx-community/Qwen3.5-9B-4bit";
pub const DEFAULT_LOCAL_BROWSER_IDLE_TIMEOUT_SECS: u64 = 600;
pub const DEFAULT_LOCAL_BROWSER_CDP_URL: &str = "http://127.0.0.1:9333";
pub const LOCAL_BROWSER_BACKEND_NAME: &str = "local_qwen_browser";
pub const DEFAULT_REMOTE_BROWSER_CMD: &str = "$HOME/.local/bin/tau-local-browser";
pub const DEFAULT_REMOTE_BROWSER_BACKEND_NAME: &str = "remote_browser";
pub const LOCAL_BROWSER_PIP_PACKAGES: &[&str] = &[
    "mlx-vlm>=0.8.5",
    "pillow>=10",
    "websockets>=13",
    "huggingface-hub>=0.25",
];

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub const EMBEDDED_CDP_CLIENT_PY: &str = include_str!("../assets/browser_local/cdp_client.py");
pub const EMBEDDED_REAPER_PY: &str = include_str!("../assets/browser_local/reaper.py");
pub const EMBEDDED_RUNNER_PY: &str = include_str!("../assets/browser_local/runner.py");
pub const EMBEDDED_BROWSER_INSTRUCTIONS_MD: &str =
    include_str!("../assets/browser_local/browser-instructions.md");

#[derive(Debug, Clone)]
pub struct LocalBrowserSetupOptions {
    pub config_path: PathBuf,
    pub cdp_url: Option<String>,
    pub model: String,
    pub idle_timeout: u64,
    pub op_vault: Option<String>,
    pub set_default: bool,
    pub profile: Option<String>,
    pub download: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct RemoteBrowserSetupOptions {
    pub config_path: PathBuf,
    pub ssh_target: String,
    pub remote_cmd: String,
    pub backend_name: String,
    pub set_default: bool,
    pub profile: Option<String>,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct RemoteConfigUpsertParams {
    pub backend_name: String,
    pub ssh_target: String,
    pub remote_cmd: String,
    pub wrapper_path: PathBuf,
    pub child_path_env: String,
    pub set_default: bool,
    pub profile: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LocalBrowserPaths {
    pub lib_dir: PathBuf,
    pub venv_dir: PathBuf,
    pub venv_python: PathBuf,
    pub wrapper_path: PathBuf,
    pub instructions_path: PathBuf,
}

impl LocalBrowserPaths {
    pub fn resolve(config_path: &Path) -> Result<Self> {
        let lib_dir = expand_tilde_str("~/.local/lib/tau-local-browser")?;
        let venv_dir = lib_dir.join(".venv");
        let venv_python = venv_dir.join("bin").join("python");
        let wrapper_path = expand_tilde_str("~/.local/bin/tau-local-browser")?;
        let expanded_cfg = expand_tilde(config_path)?;
        let instructions_path = expanded_cfg
            .parent()
            .map(|p| p.join("browser-instructions.md"))
            .unwrap_or(expand_tilde_str("~/.config/tau/browser-instructions.md")?);
        Ok(Self {
            lib_dir,
            venv_dir,
            venv_python,
            wrapper_path,
            instructions_path,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetInstallReport {
    pub installed_files: Vec<PathBuf>,
    pub instructions_created: bool,
}

#[derive(Debug, Clone)]
pub struct ConfigUpsertParams {
    pub wrapper_path: PathBuf,
    pub instructions_path: PathBuf,
    pub model: String,
    pub cdp_url: String,
    pub idle_timeout: u64,
    pub op_vault: Option<String>,
    pub child_path_env: String,
    pub set_default: bool,
    pub profile: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigEditReport {
    pub backend_added: bool,
    pub browser_backend_profile: Option<String>,
    pub browser_backend_updated: bool,
    pub browser_cdp_url_updated: bool,
}

impl ConfigEditReport {
    pub fn changed(&self) -> bool {
        self.backend_added || self.browser_backend_updated || self.browser_cdp_url_updated
    }
}

#[derive(Debug, Clone)]
pub struct ConfigUpdateOutcome {
    pub report: ConfigEditReport,
    pub backup_path: Option<PathBuf>,
}

pub fn is_supported_apple_silicon() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

fn sh_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn toml_escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                out.push_str(&format!("\\u{:04X}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Validate an optional `--op-vault` name/ID (rejects empty, leading `-`, and control characters).
pub fn validate_op_vault(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--op-vault must not be empty");
    }
    if trimmed.starts_with('-') {
        bail!("--op-vault must not start with '-' (got '{trimmed}')");
    }
    if trimmed.chars().any(char::is_control) {
        bail!("--op-vault must not contain control characters (got '{trimmed}')");
    }
    Ok(trimmed.to_string())
}

/// Validate a `--model` Hugging Face / MLX model ID (rejects empty, leading `-` option
/// injection, whitespace, and control characters).
pub fn validate_model_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--model must not be empty");
    }
    if trimmed.starts_with('-') {
        bail!("--model must not start with '-' (got '{trimmed}')");
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("--model must not contain whitespace or control characters (got '{trimmed}')");
    }
    Ok(trimmed.to_string())
}

/// Validate an SSH destination (`user@host` or SSH config alias) against whitespace, leading
/// `-` (option injection), and shell metacharacters.
pub fn validate_ssh_target(raw: &str) -> Result<String> {
    if raw.is_empty() {
        bail!("--ssh target must not be empty");
    }
    if raw.chars().any(char::is_whitespace) {
        bail!("--ssh target must not contain whitespace (got '{raw}')");
    }
    if raw.starts_with('-') {
        bail!("--ssh target must not start with '-' (got '{raw}')");
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'@' | b':'))
    {
        bail!(
            "--ssh target contains invalid or unsafe shell characters (allowed: letters, digits, '.', '_', '-', ':', '@'; got '{raw}')"
        );
    }
    if let Some((user, host)) = raw.split_once('@') {
        if user.is_empty() || host.is_empty() {
            bail!("--ssh target '{raw}' must have non-empty user and host around '@'");
        }
        if user.starts_with('-') || user.contains(':') {
            bail!("--ssh target '{raw}' has an invalid username component");
        }
        if host.starts_with('-') || host.contains('@') {
            bail!("--ssh target '{raw}' has an invalid host component");
        }
    }
    Ok(raw.to_string())
}

/// Validate a remote command path (default `$HOME/.local/bin/tau-local-browser`) so it can never
/// inject arbitrary remote shell commands or metacharacters.
pub fn validate_remote_cmd(raw: &str) -> Result<String> {
    if raw.is_empty() {
        bail!("--remote-cmd must not be empty");
    }
    if raw.chars().any(char::is_whitespace) {
        bail!("--remote-cmd must not contain whitespace (got '{raw}')");
    }
    if raw.starts_with('-') {
        bail!("--remote-cmd must not start with '-' (got '{raw}')");
    }
    let rest = raw
        .strip_prefix("$HOME/")
        .or_else(|| raw.strip_prefix("~/"))
        .unwrap_or(raw);
    if rest.is_empty() {
        bail!("--remote-cmd must include a command path after prefix (got '{raw}')");
    }
    if !rest
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'/'))
    {
        bail!(
            "--remote-cmd contains invalid or unsafe shell characters (got '{raw}')"
        );
    }
    Ok(raw.to_string())
}

/// Validate a `[backends.<name>]` key so it is a safe bare TOML identifier.
pub fn validate_backend_name(raw: &str) -> Result<String> {
    if raw.is_empty() {
        bail!("--backend-name must not be empty");
    }
    if raw.starts_with('-') {
        bail!("--backend-name must not start with '-' (got '{raw}')");
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        bail!(
            "--backend-name may only contain ASCII letters, digits, '_' and '-' (got '{raw}')"
        );
    }
    Ok(raw.to_string())
}

/// Render the standalone `~/.local/bin/tau-local-browser` shell wrapper invoking the isolated venv.
pub fn render_wrapper_script(venv_python: &Path, runner_py: &Path) -> String {
    let py = sh_single_quote(&venv_python.display().to_string());
    let runner = sh_single_quote(&runner_py.display().to_string());
    format!("#!/bin/sh\nset -eu\nexec {py} \\\n  {runner} \"$@\"\n")
}

/// Render `~/.local/bin/tau-remote-browser` which reads the prompt from `-p ... -- <prompt>`,
/// positional arguments, or stdin and pipes it safely over stdin to the remote host via SSH
/// (zero remote shell-quoting injection), forwards `--stream-json` when passed, and propagates
/// local `INT`/`TERM`/`HUP` cancellation to the remote runner via `TAU_BROWSER_RUN_ID`.
pub fn render_remote_wrapper_script(target: &str, remote_cmd: &str) -> Result<String> {
    let target = validate_ssh_target(target)?;
    let remote_cmd = validate_remote_cmd(remote_cmd)?;
    let target_q = sh_single_quote(&target);
    let cmd_q = sh_single_quote(&remote_cmd);
    Ok(format!(
        r#"#!/bin/sh
set -eu
IFS=' '

TARGET={target_q}
REMOTE_CMD={cmd_q}
STREAM_FLAG=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --)
      shift
      break
      ;;
    --stream-json)
      STREAM_FLAG=" --stream-json"
      shift
      ;;
    -p|--print)
      shift
      ;;
    --resume=*)
      shift
      ;;
    --resume)
      shift
      if [ "$#" -gt 0 ]; then
        shift
      fi
      ;;
    *)
      break
      ;;
  esac
done

RUN_ID="$(date +%s)x$$"
SSH_PID=""
cleanup() {{
  trap - INT TERM HUP
  if [ -n "$SSH_PID" ]; then
    kill -TERM "$SSH_PID" 2>/dev/null || true
  fi
  ssh -T -o BatchMode=yes -o ConnectTimeout=5 -- "$TARGET" \
    "p=\$HOME/.local/state/tau-local-browser/run.$RUN_ID.pid; if [ -f \"\$p\" ]; then pid=\$(cat \"\$p\" 2>/dev/null || true); case \"\$pid\" in ''|*[!0-9]*) ;; *) kill -TERM \"\$pid\" 2>/dev/null || true ;; esac; rm -f \"\$p\"; fi" \
    </dev/null >/dev/null 2>&1 || true
  exit 143
}}
trap cleanup INT TERM HUP

REMOTE_EXEC="TAU_BROWSER_RUN_ID=$RUN_ID exec $REMOTE_CMD$STREAM_FLAG"
if [ "$#" -gt 0 ]; then
  PROMPT="$*"
  printf '%s\n' "$PROMPT" | ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -- "$TARGET" "$REMOTE_EXEC" &
  SSH_PID=$!
else
  exec 3<&0
  ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -- "$TARGET" "$REMOTE_EXEC" <&3 &
  SSH_PID=$!
  exec 3<&-
fi

wait "$SSH_PID"
rc=$?
trap - INT TERM HUP
exit "$rc"
"#
    ))
}

/// Compute the per-backend remote SSH wrapper path (`~/.local/bin/tau-remote-browser-<backend_name>`).
pub fn remote_wrapper_path_for_backend(backend_name: &str) -> Result<PathBuf> {
    let valid = validate_backend_name(backend_name)?;
    expand_tilde_str(&format!("~/.local/bin/tau-remote-browser-{valid}"))
}

/// Atomically install the executable `~/.local/bin/tau-remote-browser-<backend_name>` SSH wrapper (`0755`).
pub fn install_remote_wrapper(wrapper_path: &Path, target: &str, remote_cmd: &str) -> Result<()> {
    let script = render_remote_wrapper_script(target, remote_cmd)?;
    atomic_write_file(wrapper_path, script.as_bytes(), 0o755)
}

/// Resolve symlinks when `path` exists so atomic writes and config backups update the real
/// target file in place rather than replacing a symlink (e.g. a dotfiles symlink).
fn resolve_target_path(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        fs::canonicalize(path)
            .with_context(|| format!("failed to resolve target path {}", path.display()))
    } else {
        Ok(path.to_path_buf())
    }
}

/// Atomically write `content` to `path` with POSIX `mode` (e.g. `0o600`, `0o644`, or `0o755`).
/// Preserves symlinks by canonicalizing existing targets, creates temp files exclusively with
/// `create_new(true)` + mode set at creation, syncs and drops the handle before rename.
pub fn atomic_write_file(path: &Path, content: &[u8], mode: u32) -> Result<()> {
    let target = resolve_target_path(path)?;
    let parent = target
        .parent()
        .with_context(|| format!("path '{}' has no parent directory", target.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("asset");
    let tmp_path = parent.join(format!(
        ".{file_name}.tau-tmp.{}.{nanos}.{seq}",
        std::process::id()
    ));

    let write_res = (|| -> Result<()> {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(mode);
        }
        let mut f = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        f.write_all(content)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(fs::Permissions::from_mode(mode))
                .with_context(|| format!("failed to chmod {:o} {}", mode, tmp_path.display()))?;
        }
        drop(f);

        fs::rename(&tmp_path, &target).with_context(|| {
            format!(
                "failed to atomically move {} -> {}",
                tmp_path.display(),
                target.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Atomically install embedded Python harness scripts (`0644`), wrapper (`0755`), and
/// starter `browser-instructions.md` (ONLY when missing so user edits are preserved).
pub fn install_harness_assets(paths: &LocalBrowserPaths) -> Result<AssetInstallReport> {
    let cdp_path = paths.lib_dir.join("cdp_client.py");
    let reaper_path = paths.lib_dir.join("reaper.py");
    let runner_path = paths.lib_dir.join("runner.py");

    atomic_write_file(&cdp_path, EMBEDDED_CDP_CLIENT_PY.as_bytes(), 0o644)?;
    atomic_write_file(&reaper_path, EMBEDDED_REAPER_PY.as_bytes(), 0o644)?;
    atomic_write_file(&runner_path, EMBEDDED_RUNNER_PY.as_bytes(), 0o644)?;

    let wrapper = render_wrapper_script(&paths.venv_python, &runner_path);
    atomic_write_file(&paths.wrapper_path, wrapper.as_bytes(), 0o755)?;

    let mut installed_files = vec![
        cdp_path,
        reaper_path,
        runner_path,
        paths.wrapper_path.clone(),
    ];

    let instructions_created = if paths.instructions_path.exists() {
        false
    } else {
        atomic_write_file(
            &paths.instructions_path,
            EMBEDDED_BROWSER_INSTRUCTIONS_MD.as_bytes(),
            0o644,
        )?;
        installed_files.push(paths.instructions_path.clone());
        true
    };

    Ok(AssetInstallReport {
        installed_files,
        instructions_created,
    })
}

fn build_child_path(wrapper_path: &Path) -> String {
    let mut dirs: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut push = |d: String| {
        if !d.is_empty() && seen.insert(d.clone()) {
            dirs.push(d);
        }
    };
    if let Some(parent) = wrapper_path.parent() {
        push(parent.display().to_string());
    }
    if let Ok(home) = std::env::var("HOME") {
        push(format!("{home}/.local/bin"));
    }
    for std_dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
        push(std_dir.to_string());
    }
    dirs.join(":")
}

pub fn build_local_backend_toml(params: &ConfigUpsertParams) -> String {
    let cmd = toml_escape_string(&params.wrapper_path.display().to_string());
    let model = toml_escape_string(&params.model);
    let cdp = toml_escape_string(&params.cdp_url);
    let instr = toml_escape_string(&params.instructions_path.display().to_string());
    let idle = toml_escape_string(&params.idle_timeout.to_string());
    let path_env = toml_escape_string(&params.child_path_env);
    let op_vault_line = match params
        .op_vault
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(v) => format!("  \"--op-vault\", {},\n", toml_escape_string(v)),
        None => String::new(),
    };

    format!(
        r#"[backends.{LOCAL_BROWSER_BACKEND_NAME}]
# Local Qwen3.5-9B Text/DOM-first + on-demand Vision browser agent over visible Chrome CDP
# Starts mlx_vlm.server on demand and auto-unloads after idle timeout
kind = "headless_cli"
protocol = "browser_stream_json"
command = {cmd}
args = [
  "--stream-json",
  "--model", {model},
  "--cdp-url", {cdp},
  "--instructions-file", {instr},
  "--idle-timeout", {idle},
{op_vault_line}]
cooldown_secs_on_rate_limit = 60
allowed_origins = ["telegram", "delegate", "trigger"]

[backends.{LOCAL_BROWSER_BACKEND_NAME}.env]
PATH = {path_env}
"#
    )
}

pub fn build_remote_backend_toml(params: &RemoteConfigUpsertParams) -> Result<String> {
    let backend_name = validate_backend_name(&params.backend_name)?;
    let ssh_target = validate_ssh_target(&params.ssh_target)?;
    let remote_cmd = validate_remote_cmd(&params.remote_cmd)?;
    let cmd = toml_escape_string(&params.wrapper_path.display().to_string());
    let path_env = toml_escape_string(&params.child_path_env);

    Ok(format!(
        r#"[backends.{backend_name}]
# Remote browser agent over SSH ({ssh_target} -> {remote_cmd})
kind = "headless_cli"
protocol = "browser_stream_json"
command = {cmd}
args = ["--stream-json"]
allowed_origins = ["telegram", "delegate", "trigger"]

[backends.{backend_name}.env]
PATH = {path_env}
"#
    ))
}

fn parse_table_header(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if !trimmed.starts_with('[') || trimmed.starts_with("[[") {
        return None;
    }
    let close = trimmed.find(']')?;
    let after = trimmed[close + 1..].trim();
    if !after.is_empty() && !after.starts_with('#') {
        return None;
    }
    Some(trimmed[1..close].trim())
}

fn header_matches_profile(header: &str, profile: &str) -> bool {
    let rest = match header.strip_prefix("profiles.") {
        Some(r) => r.trim(),
        None => return false,
    };
    if rest == profile {
        return true;
    }
    if let Some(unquoted) = rest
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| rest.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
    {
        return unquoted == profile;
    }
    false
}

fn key_name_on_line(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('[') {
        return None;
    }
    let eq = trimmed.find('=')?;
    Some(trimmed[..eq].trim())
}

fn resolve_target_profile(parsed: &toml::Value, explicit: Option<&str>) -> Result<String> {
    let profiles_tbl = parsed
        .get("profiles")
        .and_then(|v| v.as_table())
        .context("config.toml has no [profiles.<name>] sections")?;
    if profiles_tbl.is_empty() {
        bail!("config.toml has no configured profiles");
    }

    if let Some(name) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        if profiles_tbl.contains_key(name) {
            return Ok(name.to_string());
        }
        let avail: Vec<&str> = profiles_tbl.keys().map(String::as_str).collect();
        bail!(
            "profile '{}' not found in config.toml (available: {})",
            name,
            avail.join(", ")
        );
    }

    if profiles_tbl.contains_key("default") {
        return Ok("default".to_string());
    }
    if profiles_tbl.len() == 1 {
        return Ok(profiles_tbl.keys().next().unwrap().clone());
    }

    let enabled: Vec<&String> = profiles_tbl
        .iter()
        .filter(|(_, v)| v.get("enabled").and_then(|e| e.as_bool()).unwrap_or(true))
        .map(|(k, _)| k)
        .collect();
    if enabled.len() == 1 {
        return Ok(enabled[0].clone());
    }

    let avail: Vec<&str> = profiles_tbl.keys().map(String::as_str).collect();
    bail!(
        "multiple profiles configured ({}); pass --profile <name> with --set-default",
        avail.join(", ")
    );
}

fn upsert_browser_backend_config(
    original: &str,
    backend_name: &str,
    backend_toml_block: &str,
    set_default: bool,
    profile: Option<&str>,
    persist_cdp_url: Option<&str>,
) -> Result<(String, ConfigEditReport)> {
    let parsed: toml::Value =
        toml::from_str(original).context("existing config.toml is not valid TOML")?;

    let has_backend = parsed
        .get("backends")
        .and_then(|b| b.as_table())
        .is_some_and(|t| t.contains_key(backend_name));

    let had_trailing_newline = original.ends_with('\n');
    let mut lines: Vec<String> = original.lines().map(ToString::to_string).collect();

    let mut browser_backend_profile: Option<String> = None;
    let mut browser_backend_updated = false;
    let mut browser_cdp_url_updated = false;

    if set_default {
        let target = resolve_target_profile(&parsed, profile)?;
        browser_backend_profile = Some(target.clone());

        let current_val = parsed
            .get("profiles")
            .and_then(|p| p.get(&target))
            .and_then(|p| p.get("browser_backend"))
            .and_then(|v| v.as_str());

        if current_val != Some(backend_name) {
            let mut section_start: Option<usize> = None;
            let mut section_end = lines.len();

            for (idx, line) in lines.iter().enumerate() {
                if let Some(header) = parse_table_header(line) {
                    if section_start.is_none() {
                        if header_matches_profile(header, &target) {
                            section_start = Some(idx);
                        }
                    } else {
                        section_end = idx;
                        break;
                    }
                }
            }

            let start = section_start.with_context(|| {
                format!("could not locate [profiles.{target}] table header in config.toml")
            })?;

            let replacement = format!("browser_backend = {}", toml_escape_string(backend_name));
            let mut existing_idx: Option<usize> = None;
            let mut anchor_idx: Option<usize> = None;

            for (idx, line) in lines.iter().enumerate().take(section_end).skip(start + 1) {
                if let Some(key) = key_name_on_line(line) {
                    if key == "browser_backend" {
                        existing_idx = Some(idx);
                        break;
                    }
                    if key == "worker_backend" || key == "primary_backend" {
                        anchor_idx = Some(idx);
                    }
                }
            }

            if let Some(idx) = existing_idx {
                let indent: String = lines[idx]
                    .chars()
                    .take_while(|c| *c == ' ' || *c == '\t')
                    .collect();
                lines[idx] = format!("{indent}{replacement}");
            } else if let Some(anchor) = anchor_idx {
                let indent: String = lines[anchor]
                    .chars()
                    .take_while(|c| *c == ' ' || *c == '\t')
                    .collect();
                lines.insert(anchor + 1, format!("{indent}{replacement}"));
            } else {
                // Insert before trailing blank lines of the section.
                let mut insert_at = section_end;
                while insert_at > start + 1 && lines[insert_at - 1].trim().is_empty() {
                    insert_at -= 1;
                }
                lines.insert(insert_at, replacement);
            }
            browser_backend_updated = true;
        }
    }

    // Persist `[browser].cdp_url` for `--local` when `[browser]` is absent or its `cdp_url` is unset/empty.
    let mut append_browser_table: Option<String> = None;
    if let Some(cdp_url) = persist_cdp_url.map(str::trim).filter(|s| !s.is_empty()) {
        let existing_cdp = parsed
            .get("browser")
            .and_then(|b| b.get("cdp_url"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if existing_cdp.is_none() {
            let cdp_line = format!("cdp_url = {}", toml_escape_string(cdp_url));
            let mut browser_start: Option<usize> = None;
            let mut browser_end = lines.len();
            for (idx, line) in lines.iter().enumerate() {
                if let Some(header) = parse_table_header(line) {
                    if browser_start.is_some() {
                        browser_end = idx;
                        break;
                    } else if header == "browser" {
                        browser_start = Some(idx);
                    }
                }
            }

            if let Some(start) = browser_start {
                let mut existing_cdp_idx: Option<usize> = None;
                for (idx, line) in lines.iter().enumerate().take(browser_end).skip(start + 1) {
                    if key_name_on_line(line) == Some("cdp_url") {
                        existing_cdp_idx = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = existing_cdp_idx {
                    let indent: String = lines[idx]
                        .chars()
                        .take_while(|c| *c == ' ' || *c == '\t')
                        .collect();
                    lines[idx] = format!("{indent}{cdp_line}");
                } else {
                    lines.insert(start + 1, cdp_line);
                }
            } else {
                append_browser_table = Some(format!("[browser]\n{cdp_line}\n"));
            }
            browser_cdp_url_updated = true;
        }
    }

    let mut updated = lines.join("\n");
    if had_trailing_newline || !updated.is_empty() {
        updated.push('\n');
    }

    if let Some(browser_block) = append_browser_table {
        if !updated.trim().is_empty() && !updated.ends_with("\n\n") {
            updated.push('\n');
        }
        updated.push_str(&browser_block);
    }

    let backend_added = if has_backend {
        false
    } else {
        if !updated.trim().is_empty() && !updated.ends_with("\n\n") {
            updated.push('\n');
        }
        updated.push_str(backend_toml_block);
        true
    };

    // Validate the resulting TOML before returning so config.toml can never be corrupted.
    let reparsed: toml::Value = toml::from_str(&updated)
        .context("internal error: updated config.toml failed TOML syntax validation")?;
    if reparsed
        .get("backends")
        .and_then(|b| b.get(backend_name))
        .is_none()
    {
        bail!("internal error: [backends.{backend_name}] missing after update");
    }
    if let Some(ref target) = browser_backend_profile {
        let actual = reparsed
            .get("profiles")
            .and_then(|p| p.get(target))
            .and_then(|p| p.get("browser_backend"))
            .and_then(|v| v.as_str());
        if actual != Some(backend_name) {
            bail!(
                "internal error: profiles.{target}.browser_backend did not update to '{backend_name}'"
            );
        }
    }
    if browser_cdp_url_updated {
        let expected_cdp = persist_cdp_url.map(str::trim);
        let actual_cdp = reparsed
            .get("browser")
            .and_then(|b| b.get("cdp_url"))
            .and_then(|v| v.as_str());
        if actual_cdp != expected_cdp {
            bail!(
                "internal error: [browser].cdp_url did not update to '{:?}'",
                expected_cdp
            );
        }
    }

    let report = ConfigEditReport {
        backend_added,
        browser_backend_profile,
        browser_backend_updated,
        browser_cdp_url_updated,
    };
    if !report.changed() {
        return Ok((original.to_string(), report));
    }
    Ok((updated, report))
}

/// Comment- and formatting-preserving idempotent TOML updater for `tau browser setup --local`.
pub fn upsert_local_browser_config(
    original: &str,
    params: &ConfigUpsertParams,
) -> Result<(String, ConfigEditReport)> {
    let block = build_local_backend_toml(params);
    upsert_browser_backend_config(
        original,
        LOCAL_BROWSER_BACKEND_NAME,
        &block,
        params.set_default,
        params.profile.as_deref(),
        Some(&params.cdp_url),
    )
}

/// Comment- and formatting-preserving idempotent TOML updater for `tau browser setup --ssh`.
pub fn upsert_remote_browser_config(
    original: &str,
    params: &RemoteConfigUpsertParams,
) -> Result<(String, ConfigEditReport)> {
    let backend_name = validate_backend_name(&params.backend_name)?;
    let block = build_remote_backend_toml(params)?;
    upsert_browser_backend_config(
        original,
        &backend_name,
        &block,
        params.set_default,
        params.profile.as_deref(),
        None,
    )
}

fn backup_and_write_config_update(
    config_path: &Path,
    backend_name: &str,
    backend_toml_block: &str,
    set_default: bool,
    profile: Option<&str>,
    persist_cdp_url: Option<&str>,
) -> Result<ConfigUpdateOutcome> {
    let target_path = resolve_target_path(config_path)?;
    let original = fs::read_to_string(&target_path)
        .with_context(|| format!("failed to read {}", target_path.display()))?;
    let (updated, report) = upsert_browser_backend_config(
        &original,
        backend_name,
        backend_toml_block,
        set_default,
        profile,
        persist_cdp_url,
    )?;
    if !report.changed() {
        return Ok(ConfigUpdateOutcome {
            report,
            backup_path: None,
        });
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let parent = target_path.parent().unwrap_or_else(|| Path::new("."));

    // Create a unique private backup file with `create_new(true)` + mode 0600 so we never follow
    // symlinks or overwrite an earlier backup taken within the same second.
    let mut backup_path = parent.join(format!("{file_name}.bak.{ts}"));
    let mut backup_file = None;
    for attempt in 0u32..100 {
        let candidate = if attempt == 0 {
            parent.join(format!("{file_name}.bak.{ts}"))
        } else {
            parent.join(format!("{file_name}.bak.{ts}.{attempt}"))
        };
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(f) => {
                backup_path = candidate;
                backup_file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "failed to create backup file {} for {}",
                        candidate.display(),
                        target_path.display()
                    )
                });
            }
        }
    }
    let mut bf = backup_file.with_context(|| {
        format!(
            "failed to allocate unique backup path near {}",
            target_path.display()
        )
    })?;
    bf.write_all(original.as_bytes())
        .with_context(|| format!("failed to write backup {}", backup_path.display()))?;
    bf.sync_all()
        .with_context(|| format!("failed to sync backup {}", backup_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        bf.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to chmod 0600 {}", backup_path.display()))?;
    }
    drop(bf);

    atomic_write_file(&target_path, updated.as_bytes(), 0o600)?;

    Ok(ConfigUpdateOutcome {
        report,
        backup_path: Some(backup_path),
    })
}

/// Back up `config_path` and atomically write the updated TOML when changes are needed (`--local`).
pub fn backup_and_update_config(
    config_path: &Path,
    params: &ConfigUpsertParams,
) -> Result<ConfigUpdateOutcome> {
    let block = build_local_backend_toml(params);
    backup_and_write_config_update(
        config_path,
        LOCAL_BROWSER_BACKEND_NAME,
        &block,
        params.set_default,
        params.profile.as_deref(),
        Some(&params.cdp_url),
    )
}

/// Back up `config_path` and atomically write the updated TOML when changes are needed (`--ssh`).
pub fn backup_and_update_remote_config(
    config_path: &Path,
    params: &RemoteConfigUpsertParams,
) -> Result<ConfigUpdateOutcome> {
    let backend_name = validate_backend_name(&params.backend_name)?;
    let block = build_remote_backend_toml(params)?;
    backup_and_write_config_update(
        config_path,
        &backend_name,
        &block,
        params.set_default,
        params.profile.as_deref(),
        None,
    )
}

/// Extract port from a CDP HTTP URL (defaults to 9333) and return the Chrome launch command.
pub fn chrome_cdp_launch_command(cdp_url: &str) -> String {
    let port = extract_cdp_port(cdp_url).unwrap_or(9333);
    format!(
        "\"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome\" --remote-debugging-port={port} --user-data-dir=\"$HOME/.local/share/tau/chrome-profile\""
    )
}

fn extract_cdp_port(cdp_url: &str) -> Option<u16> {
    let rest = cdp_url
        .trim()
        .strip_prefix("http://")
        .or_else(|| cdp_url.trim().strip_prefix("https://"))?;
    let host_port = rest.split('/').next()?;
    let port_str = host_port.rsplit_once(':')?.1;
    port_str.parse::<u16>().ok()
}

fn run_checked_command(program: &Path, args: &[String], label: &str) -> Result<()> {
    println!("Running: {} {}", program.display(), args.join(" "));
    let status = Command::new(program)
        .args(args)
        .status()
        .with_context(|| format!("failed to execute `{}` ({label})", program.display()))?;
    if !status.success() {
        bail!(
            "`{}` ({label}) exited with status {:?}",
            program.display(),
            status.code()
        );
    }
    Ok(())
}

fn setup_python_venv(
    paths: &LocalBrowserPaths,
    uv_bin: Option<&Path>,
    python3_bin: Option<&Path>,
) -> Result<()> {
    fs::create_dir_all(&paths.lib_dir)
        .with_context(|| format!("failed to create {}", paths.lib_dir.display()))?;

    if let Some(uv) = uv_bin {
        if !paths.venv_python.is_file() {
            run_checked_command(
                uv,
                &["venv".to_string(), paths.venv_dir.display().to_string()],
                "create venv with uv",
            )?;
        }
        let mut pip_args = vec![
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            paths.venv_python.display().to_string(),
        ];
        pip_args.extend(LOCAL_BROWSER_PIP_PACKAGES.iter().map(|s| (*s).to_string()));
        run_checked_command(uv, &pip_args, "install Python packages with uv")?;
        return Ok(());
    }

    let py3 = python3_bin.context(
        "neither `uv` nor `python3` was found on PATH; install `uv` (recommended: `brew install uv`) or Python 3.10+",
    )?;
    if !paths.venv_python.is_file() {
        run_checked_command(
            py3,
            &[
                "-m".to_string(),
                "venv".to_string(),
                paths.venv_dir.display().to_string(),
            ],
            "create venv with python3",
        )?;
    }
    let mut pip_args = vec![
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
    ];
    pip_args.extend(LOCAL_BROWSER_PIP_PACKAGES.iter().map(|s| (*s).to_string()));
    run_checked_command(
        &paths.venv_python,
        &pip_args,
        "install Python packages with pip",
    )?;
    Ok(())
}

fn predownload_hf_model(venv_python: &Path, model: &str) -> Result<()> {
    let py_snippet = "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1]))";
    run_checked_command(
        venv_python,
        &[
            "-c".to_string(),
            py_snippet.to_string(),
            model.to_string(),
        ],
        "pre-download Hugging Face model",
    )
}

fn resolve_cdp_url_for_local(config_path: &Path, explicit: Option<&str>) -> Result<String> {
    let url = match explicit.map(str::trim).filter(|s| !s.is_empty()) {
        Some(u) => u.to_string(),
        None => ResolvedConfig::load(config_path)
            .ok()
            .and_then(|c| c.raw.browser)
            .and_then(|b| b.cdp_url)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_LOCAL_BROWSER_CDP_URL.to_string()),
    };
    let trimmed = url.trim().trim_end_matches('/').to_string();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        bail!("--cdp-url must start with http:// or https:// (got '{url}')");
    }
    Ok(trimmed)
}

/// Entry point for `tau browser setup --local`.
pub async fn run_local_browser_setup(opts: &LocalBrowserSetupOptions) -> Result<()> {
    let model = validate_model_id(&opts.model)?;
    if opts.idle_timeout == 0 {
        bail!("--idle-timeout must be greater than 0 seconds");
    }
    let op_vault = match opts
        .op_vault
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(v) => Some(validate_op_vault(v)?),
        None => None,
    };

    let config_path = expand_tilde(&opts.config_path)?;
    let cdp_url = resolve_cdp_url_for_local(&config_path, opts.cdp_url.as_deref())?;
    let paths = LocalBrowserPaths::resolve(&config_path)?;
    let uv_bin = detect_binary("uv");
    let python3_bin = detect_binary("python3");
    let supported_platform = is_supported_apple_silicon();

    let cfg_params = ConfigUpsertParams {
        wrapper_path: paths.wrapper_path.clone(),
        instructions_path: paths.instructions_path.clone(),
        model: model.clone(),
        cdp_url: cdp_url.clone(),
        idle_timeout: opts.idle_timeout,
        op_vault,
        child_path_env: build_child_path(&paths.wrapper_path),
        set_default: opts.set_default,
        profile: opts.profile.clone(),
    };

    if opts.dry_run {
        println!("[dry-run] tau browser setup --local");
        println!(
            "  platform:     {} ({}/{})",
            if supported_platform {
                "supported (macOS Apple Silicon)"
            } else {
                "UNSUPPORTED (requires macOS Apple Silicon aarch64 for MLX)"
            },
            std::env::consts::OS,
            std::env::consts::ARCH,
        );
        if let Some(ref uv) = uv_bin {
            println!(
                "  venv:         {} venv {}",
                uv.display(),
                paths.venv_dir.display()
            );
            println!(
                "  packages:     {} pip install --python {} {}",
                uv.display(),
                paths.venv_python.display(),
                LOCAL_BROWSER_PIP_PACKAGES.join(" ")
            );
        } else if let Some(ref py3) = python3_bin {
            println!(
                "  venv:         {} -m venv {}",
                py3.display(),
                paths.venv_dir.display()
            );
            println!(
                "  packages:     {} -m pip install {}",
                paths.venv_python.display(),
                LOCAL_BROWSER_PIP_PACKAGES.join(" ")
            );
        } else {
            println!("  venv:         MISSING (`uv` and `python3` not found on PATH)");
        }
        if opts.download {
            println!(
                "  download:     {} -c \"...snapshot_download({model})\"",
                paths.venv_python.display()
            );
        }
        println!(
            "  harness:      {} (cdp_client.py, reaper.py, runner.py -> 0644)",
            paths.lib_dir.display()
        );
        println!(
            "  wrapper:      {} (0755 -> {})",
            paths.wrapper_path.display(),
            paths.venv_python.display()
        );
        println!(
            "  instructions: {} ({})",
            paths.instructions_path.display(),
            if paths.instructions_path.exists() {
                "keep existing file"
            } else {
                "create starter template (0644)"
            }
        );

        if config_path.exists() {
            match fs::read_to_string(&config_path)
                .ok()
                .and_then(|raw| upsert_local_browser_config(&raw, &cfg_params).ok())
            {
                Some((_, report)) => {
                    println!(
                        "  config:       {} (backup first; backend={}, set_default={})",
                        config_path.display(),
                        if report.backend_added {
                            format!("add [backends.{LOCAL_BROWSER_BACKEND_NAME}]")
                        } else {
                            format!("keep existing [backends.{LOCAL_BROWSER_BACKEND_NAME}]")
                        },
                        match (&report.browser_backend_profile, report.browser_backend_updated) {
                            (Some(p), true) => {
                                format!("set profiles.{p}.browser_backend = \"{LOCAL_BROWSER_BACKEND_NAME}\"")
                            }
                            (Some(p), false) => format!("profiles.{p}.browser_backend already set"),
                            (None, _) => "unchanged".to_string(),
                        }
                    );
                }
                None => {
                    println!(
                        "  config:       {} (would validate and update [backends.{LOCAL_BROWSER_BACKEND_NAME}])",
                        config_path.display()
                    );
                }
            }
        } else {
            println!(
                "  config:       {} not found (run `tau init` first to register backend)",
                config_path.display()
            );
        }

        let cdp_check = check_browser_cdp(&cdp_url).await;
        match cdp_check.status {
            CheckStatus::Pass => println!("  chrome CDP:   OK ({})", cdp_check.detail),
            _ => {
                println!("  chrome CDP:   UNREACHABLE ({})", cdp_check.detail);
                println!("  launch cmd:   {}", chrome_cdp_launch_command(&cdp_url));
            }
        }
        return Ok(());
    }

    if !supported_platform {
        bail!(
            "`tau browser setup --local` requires macOS on Apple Silicon (aarch64) for MLX (`mlx-vlm`), \
             but this host is {}/{}. On other platforms, use `tau browser setup --cdp-url {cdp_url}` \
             for Chrome DevTools MCP instead.",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }

    setup_python_venv(&paths, uv_bin.as_deref(), python3_bin.as_deref())?;

    if opts.download {
        predownload_hf_model(&paths.venv_python, &model)?;
    }

    let asset_report = install_harness_assets(&paths)?;
    println!(
        "Installed local browser harness to {} and wrapper {}",
        paths.lib_dir.display(),
        paths.wrapper_path.display()
    );
    if asset_report.instructions_created {
        println!(
            "Created starter browser instructions: {}",
            paths.instructions_path.display()
        );
    } else {
        println!(
            "Kept existing browser instructions (untouched): {}",
            paths.instructions_path.display()
        );
    }

    if config_path.exists() {
        let outcome = backup_and_update_config(&config_path, &cfg_params)?;
        if let Some(ref bak) = outcome.backup_path {
            println!("Backed up config.toml -> {}", bak.display());
        }
        if outcome.report.backend_added {
            println!(
                "Added [backends.{LOCAL_BROWSER_BACKEND_NAME}] to {}",
                config_path.display()
            );
        } else {
            println!(
                "[backends.{LOCAL_BROWSER_BACKEND_NAME}] already present in {} (kept as-is)",
                config_path.display()
            );
        }
        if outcome.report.browser_cdp_url_updated {
            println!("Set [browser].cdp_url = \"{cdp_url}\" in {}", config_path.display());
        }
        if let Some(ref prof) = outcome.report.browser_backend_profile {
            if outcome.report.browser_backend_updated {
                println!(
                    "Set profiles.{prof}.browser_backend = \"{LOCAL_BROWSER_BACKEND_NAME}\""
                );
            } else {
                println!(
                    "profiles.{prof}.browser_backend already set to \"{LOCAL_BROWSER_BACKEND_NAME}\""
                );
            }
        }
    } else {
        println!(
            "Note: {} does not exist yet. Run `tau init` first, then re-run `tau browser setup --local` to register [backends.{LOCAL_BROWSER_BACKEND_NAME}].",
            config_path.display()
        );
    }

    let cdp_check = check_browser_cdp(&cdp_url).await;
    match cdp_check.status {
        CheckStatus::Pass => {
            println!("Chrome CDP reachable: {}", cdp_check.detail);
        }
        _ => {
            println!("Chrome CDP not reachable at {cdp_url} ({}).", cdp_check.detail);
            println!("Launch visible Chrome with remote debugging enabled:");
            println!("  {}", chrome_cdp_launch_command(&cdp_url));
        }
    }

    Ok(())
}

async fn check_ssh_remote_cmd(target: &str, remote_cmd: &str) -> (bool, String) {
    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "--",
        target,
        "test",
        "-x",
        remote_cmd,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::piped())
    .kill_on_drop(true);

    match tokio::time::timeout(Duration::from_secs(12), cmd.output()).await {
        Ok(Ok(output)) if output.status.success() => (
            true,
            format!("{target} is reachable and `{remote_cmd}` is executable"),
        ),
        Ok(Ok(output)) => {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let detail = if stderr.is_empty() {
                format!(
                    "exited with status {:?} (remote `{remote_cmd}` missing or not executable)",
                    output.status.code()
                )
            } else {
                format!("exited with status {:?}: {stderr}", output.status.code())
            };
            (false, detail)
        }
        Ok(Err(err)) => (false, format!("failed to spawn `ssh`: {err}")),
        Err(_) => (
            false,
            "timed out after 12s checking SSH reachability".to_string(),
        ),
    }
}

/// Entry point for `tau browser setup --ssh <target>`.
pub async fn run_remote_browser_setup(opts: &RemoteBrowserSetupOptions) -> Result<()> {
    let target = validate_ssh_target(&opts.ssh_target)?;
    let remote_cmd = validate_remote_cmd(&opts.remote_cmd)?;
    let backend_name = validate_backend_name(&opts.backend_name)?;

    let config_path = expand_tilde(&opts.config_path)?;
    let wrapper_path = remote_wrapper_path_for_backend(&backend_name)?;

    let cfg_params = RemoteConfigUpsertParams {
        backend_name: backend_name.clone(),
        ssh_target: target.clone(),
        remote_cmd: remote_cmd.clone(),
        wrapper_path: wrapper_path.clone(),
        child_path_env: build_child_path(&wrapper_path),
        set_default: opts.set_default,
        profile: opts.profile.clone(),
    };

    if opts.dry_run {
        println!("[dry-run] tau browser setup --ssh {target}");
        println!("  ssh target:   {target}");
        println!("  remote cmd:   {remote_cmd}");
        println!("  backend name: {backend_name}");
        println!(
            "  wrapper:      {} (0755 -> ssh -o BatchMode=yes -o ConnectTimeout=15 -- {} {})",
            wrapper_path.display(),
            target,
            remote_cmd
        );
        if config_path.exists() {
            match fs::read_to_string(&config_path)
                .ok()
                .and_then(|raw| upsert_remote_browser_config(&raw, &cfg_params).ok())
            {
                Some((_, report)) => {
                    println!(
                        "  config:       {} (backup first; backend={}, set_default={})",
                        config_path.display(),
                        if report.backend_added {
                            format!("add [backends.{backend_name}]")
                        } else {
                            format!("keep existing [backends.{backend_name}]")
                        },
                        match (&report.browser_backend_profile, report.browser_backend_updated) {
                            (Some(p), true) => {
                                format!("set profiles.{p}.browser_backend = \"{backend_name}\"")
                            }
                            (Some(p), false) => format!("profiles.{p}.browser_backend already set"),
                            (None, _) => "unchanged".to_string(),
                        }
                    );
                }
                None => {
                    println!(
                        "  config:       {} (would validate and update [backends.{backend_name}])",
                        config_path.display()
                    );
                }
            }
        } else {
            println!(
                "  config:       {} not found (run `tau init` first to register backend)",
                config_path.display()
            );
        }
        println!(
            "  ssh check:    skipped in --dry-run (would run: ssh -o BatchMode=yes -o ConnectTimeout=10 -- {target} test -x {remote_cmd})"
        );
        return Ok(());
    }

    install_remote_wrapper(&wrapper_path, &target, &remote_cmd)?;
    println!(
        "Installed remote SSH browser wrapper: {} (-> {target} {remote_cmd})",
        wrapper_path.display()
    );

    if config_path.exists() {
        let outcome = backup_and_update_remote_config(&config_path, &cfg_params)?;
        if let Some(ref bak) = outcome.backup_path {
            println!("Backed up config.toml -> {}", bak.display());
        }
        if outcome.report.backend_added {
            println!(
                "Added [backends.{backend_name}] to {}",
                config_path.display()
            );
        } else {
            println!(
                "[backends.{backend_name}] already present in {} (kept as-is)",
                config_path.display()
            );
        }
        if let Some(ref prof) = outcome.report.browser_backend_profile {
            if outcome.report.browser_backend_updated {
                println!("Set profiles.{prof}.browser_backend = \"{backend_name}\"");
            } else {
                println!("profiles.{prof}.browser_backend already set to \"{backend_name}\"");
            }
        }
    } else {
        println!(
            "Note: {} does not exist yet. Run `tau init` first, then re-run `tau browser setup --ssh {target}` to register [backends.{backend_name}].",
            config_path.display()
        );
    }

    let (ok, detail) = check_ssh_remote_cmd(&target, &remote_cmd).await;
    if ok {
        println!("SSH reachability: PASS ({detail})");
    } else {
        println!("SSH reachability: WARN ({detail})");
        println!(
            "  Verify passwordless SSH (`ssh {target}`) and ensure `{remote_cmd}` is installed on the remote host (e.g. `tau browser setup --local`)."
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_params(tmp: &Path, set_default: bool, profile: Option<&str>) -> ConfigUpsertParams {
        ConfigUpsertParams {
            wrapper_path: tmp.join(".local/bin/tau-local-browser"),
            instructions_path: tmp.join(".config/tau/browser-instructions.md"),
            model: DEFAULT_LOCAL_BROWSER_MODEL.to_string(),
            cdp_url: DEFAULT_LOCAL_BROWSER_CDP_URL.to_string(),
            idle_timeout: DEFAULT_LOCAL_BROWSER_IDLE_TIMEOUT_SECS,
            op_vault: None,
            child_path_env: "/usr/local/bin:/usr/bin:/bin".to_string(),
            set_default,
            profile: profile.map(ToString::to_string),
        }
    }

    #[test]
    fn config_upsert_adds_backend_preserves_comments_and_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let original = r#"# Top comment must survive
[hub]
name = "test-hub" # inline comment

[backends.agy_default]
kind = "acp"
command = "/usr/local/bin/agy"

[profiles.default]
# Profile comment
workspace = "~/tau-workspaces/default"
primary_backend = "agy_default"
worker_backend = "agy_default"

[profiles.default.telegram]
enabled = false
"#;

        let params = sample_params(tmp.path(), false, None);
        let (first, r1) = upsert_local_browser_config(original, &params).unwrap();
        assert!(r1.backend_added);
        assert!(!r1.browser_backend_updated);
        assert!(first.contains("# Top comment must survive"));
        assert!(first.contains("# Profile comment"));
        assert!(first.contains("[backends.local_qwen_browser]"));
        assert!(first.contains("protocol = \"browser_stream_json\""));
        assert!(first.contains("\"--stream-json\""));
        assert!(!first.contains("browser_backend = \"local_qwen_browser\""));

        // Second run must be a complete no-op (byte-identical).
        let (second, r2) = upsert_local_browser_config(&first, &params).unwrap();
        assert!(!r2.backend_added);
        assert!(!r2.browser_backend_updated);
        assert!(!r2.changed());
        assert_eq!(second, first);
    }

    #[test]
    fn config_upsert_set_default_inserts_and_updates_browser_backend_idempotently() {
        let tmp = TempDir::new().unwrap();
        let original = r#"[backends.agy_default]
kind = "acp"
command = "/usr/local/bin/agy"

[profiles.default]
workspace = "~/tau-workspaces/default"
primary_backend = "agy_default"
worker_backend = "agy_default"

[profiles.default.telegram]
enabled = false
"#;

        // First call: adds backend + inserts browser_backend right under [profiles.default] (not under .telegram).
        let params = sample_params(tmp.path(), true, None);
        let (first, r1) = upsert_local_browser_config(original, &params).unwrap();
        assert!(r1.backend_added);
        assert!(r1.browser_backend_updated);
        assert_eq!(r1.browser_backend_profile.as_deref(), Some("default"));

        let val: toml::Value = toml::from_str(&first).unwrap();
        assert_eq!(
            val["profiles"]["default"]["browser_backend"].as_str(),
            Some("local_qwen_browser")
        );
        assert!(val["profiles"]["default"]["telegram"]
            .get("browser_backend")
            .is_none());

        // Second call: idempotent no-op.
        let (second, r2) = upsert_local_browser_config(&first, &params).unwrap();
        assert!(!r2.changed());
        assert_eq!(second, first);

        // Replacing an existing browser_backend value on an explicit --profile works cleanly.
        let with_old = original.replace(
            "worker_backend = \"agy_default\"",
            "worker_backend = \"agy_default\"\nbrowser_backend = \"agy_sonnet\"",
        );
        let params_explicit = sample_params(tmp.path(), true, Some("default"));
        let (replaced, r3) = upsert_local_browser_config(&with_old, &params_explicit).unwrap();
        assert!(r3.browser_backend_updated);
        let val3: toml::Value = toml::from_str(&replaced).unwrap();
        assert_eq!(
            val3["profiles"]["default"]["browser_backend"].as_str(),
            Some("local_qwen_browser")
        );
        assert!(!replaced.contains("agy_sonnet"));
    }

    #[test]
    fn backup_and_update_creates_backup_on_change_and_skips_when_unchanged() {
        let tmp = TempDir::new().unwrap();
        let cfg_path = tmp.path().join("config.toml");
        let original = "[profiles.default]\nworkspace = \"~/ws\"\nprimary_backend = \"a\"\n";
        fs::write(&cfg_path, original).unwrap();

        let params = sample_params(tmp.path(), true, None);
        let out1 = backup_and_update_config(&cfg_path, &params).unwrap();
        assert!(out1.report.changed());
        let bak = out1.backup_path.expect("backup must be created on change");
        assert!(bak.is_file());
        assert_eq!(fs::read_to_string(&bak).unwrap(), original);

        let out2 = backup_and_update_config(&cfg_path, &params).unwrap();
        assert!(!out2.report.changed());
        assert!(out2.backup_path.is_none());
    }

    #[test]
    fn install_harness_assets_never_overwrites_existing_instructions() {
        let tmp = TempDir::new().unwrap();
        let lib_dir = tmp.path().join("lib/tau-local-browser");
        let paths = LocalBrowserPaths {
            venv_dir: lib_dir.join(".venv"),
            venv_python: lib_dir.join(".venv/bin/python"),
            lib_dir: lib_dir.clone(),
            wrapper_path: tmp.path().join("bin/tau-local-browser"),
            instructions_path: tmp.path().join("config/tau/browser-instructions.md"),
        };

        // First install creates starter instructions and wrapper pointing to isolated .venv.
        let r1 = install_harness_assets(&paths).unwrap();
        assert!(r1.instructions_created);
        assert!(paths.lib_dir.join("cdp_client.py").is_file());
        assert!(paths.lib_dir.join("reaper.py").is_file());
        assert!(paths.lib_dir.join("runner.py").is_file());
        assert!(paths.wrapper_path.is_file());
        let wrapper_txt = fs::read_to_string(&paths.wrapper_path).unwrap();
        assert!(wrapper_txt.contains(".venv/bin/python"));
        assert!(wrapper_txt.contains("runner.py"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&paths.wrapper_path).unwrap().permissions().mode() & 0o777,
                0o755
            );
            assert_eq!(
                fs::metadata(paths.lib_dir.join("runner.py"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o644
            );
        }

        // User customizes instructions file -> second install MUST NOT overwrite it.
        let user_custom = "# My custom browser instructions\nPrefer store #999.\n";
        fs::write(&paths.instructions_path, user_custom).unwrap();
        let r2 = install_harness_assets(&paths).unwrap();
        assert!(!r2.instructions_created);
        assert_eq!(
            fs::read_to_string(&paths.instructions_path).unwrap(),
            user_custom
        );
    }

    #[test]
    fn chrome_launch_command_uses_port_and_home_profile() {
        let cmd = chrome_cdp_launch_command("http://127.0.0.1:9333");
        assert!(cmd.contains("Google Chrome"));
        assert!(cmd.contains("--remote-debugging-port=9333"));
        assert!(cmd.contains("--user-data-dir=\"$HOME/.local/share/tau/chrome-profile\""));
    }

    #[test]
    fn validate_ssh_target_accepts_valid_and_rejects_unsafe_inputs() {
        assert_eq!(
            validate_ssh_target("user@example-host").unwrap(),
            "user@example-host"
        );
        assert_eq!(
            validate_ssh_target("alice@198.51.100.10").unwrap(),
            "alice@198.51.100.10"
        );
        assert_eq!(validate_ssh_target("mac-alias").unwrap(), "mac-alias");
        assert_eq!(
            validate_ssh_target("svc_user@host.example.internal").unwrap(),
            "svc_user@host.example.internal"
        );

        for bad in [
            "",
            " ",
            "-oProxyCommand=evil",
            "-user@host",
            "user@-host",
            "user@host name",
            " user@host",
            "user@host\n",
            "user@host;id",
            "user@host|cat",
            "user@host&bg",
            "user@`id`",
            "user@$(id)",
            "user@host'quote",
            "user@host\"quote",
            "user@host\\slash",
            "@host",
            "user@",
            "a@b@c",
        ] {
            assert!(
                validate_ssh_target(bad).is_err(),
                "expected validate_ssh_target({bad:?}) to fail"
            );
        }
    }

    #[test]
    fn validate_remote_cmd_and_backend_name_reject_unsafe_inputs() {
        assert_eq!(
            validate_remote_cmd(DEFAULT_REMOTE_BROWSER_CMD).unwrap(),
            DEFAULT_REMOTE_BROWSER_CMD
        );
        assert_eq!(
            validate_remote_cmd("~/.local/bin/tau-local-browser").unwrap(),
            "~/.local/bin/tau-local-browser"
        );
        assert_eq!(
            validate_remote_cmd("/usr/local/bin/tau-local-browser").unwrap(),
            "/usr/local/bin/tau-local-browser"
        );
        for bad_cmd in [
            "",
            "-x",
            "$HOME/.local/bin/run; id",
            "$HOME/.local/bin/run|cat",
            "$(whoami)",
            "`id`",
            "/path/with spaces/bin",
            "$OTHER/bin",
            "$HOME/",
        ] {
            assert!(
                validate_remote_cmd(bad_cmd).is_err(),
                "expected validate_remote_cmd({bad_cmd:?}) to fail"
            );
        }

        assert_eq!(
            validate_backend_name("remote_browser").unwrap(),
            "remote_browser"
        );
        assert_eq!(
            validate_backend_name("remote-mac-1").unwrap(),
            "remote-mac-1"
        );
        for bad_name in ["", "-bad", "bad name", "bad.name", "bad]injected"] {
            assert!(
                validate_backend_name(bad_name).is_err(),
                "expected validate_backend_name({bad_name:?}) to fail"
            );
        }
    }

    #[test]
    fn remote_wrapper_generation_and_safe_stdin_piping() {
        let tmp = TempDir::new().unwrap();
        let wrapper_path = tmp.path().join("bin/tau-remote-browser");
        install_remote_wrapper(&wrapper_path, "user@example-host", DEFAULT_REMOTE_BROWSER_CMD)
            .unwrap();

        let script = fs::read_to_string(&wrapper_path).unwrap();
        assert!(script.starts_with("#!/bin/sh\n"));
        assert!(script.contains("TARGET='user@example-host'"));
        assert!(script.contains("REMOTE_CMD='$HOME/.local/bin/tau-local-browser'"));
        assert!(script.contains("TAU_BROWSER_RUN_ID="));
        assert!(script.contains("trap cleanup INT TERM HUP"));
        assert!(script.contains("ssh -T -o BatchMode=yes -o ConnectTimeout=15"));

        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::PermissionsExt;

            assert_eq!(
                fs::metadata(&wrapper_path).unwrap().permissions().mode() & 0o777,
                0o755
            );

            // Install a fake `ssh` binary in a temp PATH to prove exact argv & stdin piping
            // with shell metacharacters, leading dashes, `-p ... -- <prompt>`, positional, and stdin.
            // Write via temp + sync_all + drop + chmod 0755 + rename to prevent Linux CI ETXTBSY.
            let fake_bin = tmp.path().join("fake-bin");
            fs::create_dir_all(&fake_bin).unwrap();
            let argv_log = tmp.path().join("ssh_argv.txt");
            let stdin_log = tmp.path().join("ssh_stdin.txt");
            let fake_ssh = fake_bin.join("ssh");
            let fake_ssh_tmp = fake_bin.join(".ssh.tmp");
            let fake_ssh_body = format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\ncat > {}\n",
                sh_single_quote(&argv_log.display().to_string()),
                sh_single_quote(&stdin_log.display().to_string()),
            );
            {
                let mut f = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&fake_ssh_tmp)
                    .unwrap();
                f.write_all(fake_ssh_body.as_bytes()).unwrap();
                f.sync_all().unwrap();
                drop(f);
            }
            fs::set_permissions(&fake_ssh_tmp, fs::Permissions::from_mode(0o755)).unwrap();
            fs::rename(&fake_ssh_tmp, &fake_ssh).unwrap();
            let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());

            // Case 1: `--stream-json -p --resume=sess-1 -- <prompt with metacharacters & leading dash>`
            let tricky_prompt = "- check $(whoami) `id`; echo 'single' \"double\" | cat";
            let st1 = Command::new(&wrapper_path)
                .env("PATH", &path_env)
                .args(["--stream-json", "-p", "--resume=sess-1", "--", tricky_prompt])
                .status()
                .unwrap();
            assert!(st1.success());
            let captured_argv = fs::read_to_string(&argv_log).unwrap();
            let argv_lines: Vec<&str> = captured_argv.lines().collect();
            assert_eq!(argv_lines.len(), 12, "unexpected ssh argv: {argv_lines:?}");
            assert_eq!(
                &argv_lines[..11],
                &[
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=15",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "--",
                    "user@example-host",
                ]
            );
            assert!(
                argv_lines[11].starts_with("TAU_BROWSER_RUN_ID=")
                    && argv_lines[11].ends_with(" exec $HOME/.local/bin/tau-local-browser --stream-json"),
                "unexpected remote exec command: {}",
                argv_lines[11]
            );
            assert_eq!(
                fs::read_to_string(&stdin_log).unwrap(),
                format!("{tricky_prompt}\n")
            );

            // Case 2: direct positional args
            let st2 = Command::new(&wrapper_path)
                .env("PATH", &path_env)
                .args(["open", "example.com"])
                .status()
                .unwrap();
            assert!(st2.success());
            assert_eq!(fs::read_to_string(&stdin_log).unwrap(), "open example.com\n");

            // Case 3: stdin passthrough (no positional prompt)
            let mut child = Command::new(&wrapper_path)
                .env("PATH", &path_env)
                .arg("-p")
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(b"piped stdin prompt; $(nope)\n")
                .unwrap();
            let st3 = child.wait().unwrap();
            assert!(st3.success());
            assert_eq!(
                fs::read_to_string(&stdin_log).unwrap(),
                "piped stdin prompt; $(nope)\n"
            );
        }
    }

    #[test]
    fn remote_config_upsert_inserts_backend_set_default_and_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let original = r#"# Preserve comments
[hub]
name = "pi-hub"

[backends.agy_default]
kind = "acp"
command = "/usr/local/bin/agy"

[profiles.default]
workspace = "~/tau-workspaces/default"
primary_backend = "agy_default"
worker_backend = "agy_default"

[profiles.default.telegram]
enabled = false
"#;

        let params = RemoteConfigUpsertParams {
            backend_name: DEFAULT_REMOTE_BROWSER_BACKEND_NAME.to_string(),
            ssh_target: "user@example-host".to_string(),
            remote_cmd: DEFAULT_REMOTE_BROWSER_CMD.to_string(),
            wrapper_path: tmp.path().join(".local/bin/tau-remote-browser"),
            child_path_env: "/usr/local/bin:/usr/bin:/bin".to_string(),
            set_default: true,
            profile: None,
        };

        let (first, r1) = upsert_remote_browser_config(original, &params).unwrap();
        assert!(r1.backend_added);
        assert!(r1.browser_backend_updated);
        assert_eq!(r1.browser_backend_profile.as_deref(), Some("default"));
        assert!(first.contains("# Preserve comments"));
        assert!(first.contains("[backends.remote_browser]"));

        let parsed: toml::Value = toml::from_str(&first).unwrap();
        let b = &parsed["backends"]["remote_browser"];
        assert_eq!(b["kind"].as_str(), Some("headless_cli"));
        assert_eq!(b["protocol"].as_str(), Some("browser_stream_json"));
        assert_eq!(
            b["args"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["--stream-json"]
        );
        assert_eq!(
            b["command"].as_str(),
            Some(params.wrapper_path.to_str().unwrap())
        );
        let origins: Vec<&str> = b["allowed_origins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(origins, vec!["telegram", "delegate", "trigger"]);
        assert_eq!(
            parsed["profiles"]["default"]["browser_backend"].as_str(),
            Some("remote_browser")
        );

        // Second run is a byte-identical no-op.
        let (second, r2) = upsert_remote_browser_config(&first, &params).unwrap();
        assert!(!r2.changed());
        assert_eq!(second, first);

        // Backup-and-update on disk creates backup on first write and skips on second.
        let cfg_path = tmp.path().join("config.toml");
        fs::write(&cfg_path, original).unwrap();
        let out1 = backup_and_update_remote_config(&cfg_path, &params).unwrap();
        assert!(out1.report.changed());
        assert!(out1.backup_path.as_ref().is_some_and(|p| p.is_file()));
        let out2 = backup_and_update_remote_config(&cfg_path, &params).unwrap();
        assert!(!out2.report.changed());
        assert!(out2.backup_path.is_none());
    }

    #[test]
    fn remote_wrapper_path_is_scoped_per_backend_name() {
        let p1 = remote_wrapper_path_for_backend("mac_primary").unwrap();
        let p2 = remote_wrapper_path_for_backend("mac_secondary").unwrap();
        assert_ne!(p1, p2);
        assert_eq!(
            p1.file_name().and_then(|s| s.to_str()),
            Some("tau-remote-browser-mac_primary")
        );
        assert_eq!(
            p2.file_name().and_then(|s| s.to_str()),
            Some("tau-remote-browser-mac_secondary")
        );
        assert!(remote_wrapper_path_for_backend("-bad").is_err());
    }

    #[test]
    fn validate_model_id_rejects_leading_dash_and_control_chars() {
        assert_eq!(
            validate_model_id(DEFAULT_LOCAL_BROWSER_MODEL).unwrap(),
            DEFAULT_LOCAL_BROWSER_MODEL
        );
        assert_eq!(
            validate_model_id("  org/model-v1.0  ").unwrap(),
            "org/model-v1.0"
        );
        for bad in [
            "",
            "   ",
            "-flag",
            "--cdp-url",
            "org/model with space",
            "org/model\nnewline",
            "org/model\x07bell",
        ] {
            assert!(
                validate_model_id(bad).is_err(),
                "expected validate_model_id({bad:?}) to fail"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_and_config_backup_preserve_symlinks() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let tmp = TempDir::new().unwrap();
        let dotfiles_dir = tmp.path().join("dotfiles");
        let cfg_dir = tmp.path().join("config");
        fs::create_dir_all(&dotfiles_dir).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();

        let real_cfg = dotfiles_dir.join("config.toml");
        let link_cfg = cfg_dir.join("config.toml");
        let original = "[profiles.default]\nworkspace = \"~/ws\"\nprimary_backend = \"a\"\n";
        fs::write(&real_cfg, original).unwrap();
        symlink(&real_cfg, &link_cfg).unwrap();

        let params = sample_params(tmp.path(), true, None);
        let outcome = backup_and_update_config(&link_cfg, &params).unwrap();
        assert!(outcome.report.changed());

        // Symlink MUST remain a symlink pointing to the real dotfiles target.
        assert!(fs::symlink_metadata(&link_cfg)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(fs::read_link(&link_cfg).unwrap(), real_cfg);

        // Real target file received the update with 0600 permissions.
        let updated = fs::read_to_string(&real_cfg).unwrap();
        assert!(updated.contains("[backends.local_qwen_browser]"));
        assert_eq!(
            fs::metadata(&real_cfg).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Backup was created alongside the canonical real target with 0600 permissions.
        let bak = outcome.backup_path.expect("expected backup path");
        let canonical_dotfiles = fs::canonicalize(&dotfiles_dir).unwrap();
        assert_eq!(bak.parent(), Some(canonical_dotfiles.as_path()));
        assert_eq!(fs::read_to_string(&bak).unwrap(), original);
        assert_eq!(
            fs::metadata(&bak).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn embedded_python_assets_enforce_security_invariants() {
        // H1: No shared /tmp/tau-local-browser state dir in embedded scripts; runner.py may only
        // reference it once as LEGACY_STATE_DIR for read-only/unlink retirement guarded by lstat,
        // uid, non-writable mode, and ps cmdline verification.
        let legacy_refs: Vec<&str> = EMBEDDED_RUNNER_PY
            .lines()
            .filter(|l| l.contains("/tmp/tau-local-browser"))
            .collect();
        assert_eq!(
            legacy_refs,
            vec!["LEGACY_STATE_DIR = Path(\"/tmp/tau-local-browser\")"],
            "only LEGACY_STATE_DIR retirement constant may reference /tmp/tau-local-browser"
        );
        assert!(EMBEDDED_RUNNER_PY.contains("def retire_legacy_state_dir_server"));
        assert!(!EMBEDDED_REAPER_PY.contains("/tmp/tau-local-browser"));
        assert!(!EMBEDDED_CDP_CLIENT_PY.contains("/tmp/tau-local-browser"));
        assert!(EMBEDDED_RUNNER_PY.contains("os.lstat"));
        assert!(EMBEDDED_RUNNER_PY.contains("O_NOFOLLOW"));
        assert!(EMBEDDED_REAPER_PY.contains("os.lstat"));
        assert!(EMBEDDED_REAPER_PY.contains("O_NOFOLLOW"));

        // H2, H3, M4, M5, M7, M8 markers present in embedded assets.
        assert!(EMBEDDED_RUNNER_PY.contains("server.port"));
        assert!(EMBEDDED_RUNNER_PY.contains("validate_navigation_url"));
        assert!(EMBEDDED_RUNNER_PY.contains("<untrusted_page_content>"));
        assert!(EMBEDDED_RUNNER_PY.contains("signal.SIGTERM"));
        assert!(EMBEDDED_RUNNER_PY.contains("attached_host"));
        assert!(EMBEDDED_RUNNER_PY.contains("data-tau-redacted"));
        assert!(EMBEDDED_CDP_CLIENT_PY.contains("\"accept\": False"));
        assert!(EMBEDDED_CDP_CLIENT_PY.contains("match_attach_target"));
        assert!(EMBEDDED_CDP_CLIENT_PY.contains("owns_target"));
        assert!(EMBEDDED_REAPER_PY.contains("is_owned_mlx_server_pid"));

        // Skydive-speed + zero-secret 1Password invariants.
        assert!(EMBEDDED_RUNNER_PY.contains("chat_template_kwargs"));
        assert!(EMBEDDED_RUNNER_PY.contains("\"screenshot\""));
        assert!(EMBEDDED_RUNNER_PY.contains("\"list_1pw\""));
        assert!(EMBEDDED_RUNNER_PY.contains("\"fill_1pw\""));
        assert!(EMBEDDED_RUNNER_PY.contains("read_verified_op_token"));
        assert!(EMBEDDED_RUNNER_PY.contains("OP_SERVICE_ACCOUNT_TOKEN"));
        assert!(EMBEDDED_BROWSER_INSTRUCTIONS_MD.contains("list_1pw"));
        assert!(EMBEDDED_BROWSER_INSTRUCTIONS_MD.contains("fill_1pw"));

        // Optional --op-vault validation and omitted-by-default TOML emission.
        assert_eq!(validate_op_vault("  Work Vault  ").unwrap(), "Work Vault");
        assert!(validate_op_vault("").is_err());
        assert!(validate_op_vault("-bad").is_err());
        assert!(validate_op_vault("bad\nline").is_err());
        let tmp_vault = TempDir::new().unwrap();
        let toml_no_vault = build_local_backend_toml(&sample_params(tmp_vault.path(), false, None));
        assert!(!toml_no_vault.contains("--op-vault"));
        let mut with_vault = sample_params(tmp_vault.path(), false, None);
        with_vault.op_vault = Some("Example Vault".to_string());
        let toml_with_vault = build_local_backend_toml(&with_vault);
        assert!(toml_with_vault.contains("\"--op-vault\", \"Example Vault\""));
        let parsed_vault: toml::Value = toml::from_str(&toml_with_vault).unwrap();
        assert!(parsed_vault["backends"]["local_qwen_browser"]["args"].is_array());

        // Pinned compatible floor specs in pip packages (no --upgrade).
        assert!(LOCAL_BROWSER_PIP_PACKAGES
            .iter()
            .all(|spec| spec.contains(">=")));

        // If python3 is available on PATH, run a real Python check of validate_navigation_url.
        if let Some(py) = detect_binary("python3") {
            let tmp = TempDir::new().unwrap();
            let runner_copy = tmp.path().join("runner_check.py");
            let cdp_copy = tmp.path().join("cdp_client.py");
            fs::write(&cdp_copy, EMBEDDED_CDP_CLIENT_PY).unwrap();
            fs::write(&runner_copy, EMBEDDED_RUNNER_PY).unwrap();
            // Extract and test validate_navigation_url without requiring PIL.
            let check_script = r#"
import ast, pathlib, sys, urllib.parse
src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
tree = ast.parse(src)
fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_navigation_url")
ns = {"urllib": urllib}
exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<check>", "exec"), ns)
validate = ns["validate_navigation_url"]
assert validate("https://example.com") == "https://example.com"
assert validate("HTTP://EXAMPLE.COM/path") == "HTTP://EXAMPLE.COM/path"
assert validate("about:blank") == "about:blank"
assert validate("ABOUT:BLANK") == "about:blank"
assert validate("example.com/a") == "https://example.com/a"
for bad in [
    "file:///etc/passwd",
    "FILE:///etc/passwd",
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "data:text/html,<h1>x</h1>",
    "chrome://settings",
    "chrome-extension://abc",
    "about:srcdoc",
    "ftp://example.com",
    "https://example.com\nfoo",
    "//evil.example",
]:
    try:
        validate(bad)
    except ValueError:
        continue
    raise AssertionError(f"expected rejection for {bad!r}")
"#;
            let status = Command::new(py)
                .args(["-c", check_script, runner_copy.to_str().unwrap()])
                .status()
                .unwrap();
            assert!(status.success(), "python URL scheme rejection test failed");
        }
    }

    #[test]
    fn upsert_local_browser_config_persists_browser_cdp_url_when_absent_or_unset() {
        let tmp = TempDir::new().unwrap();
        let mut params = sample_params(tmp.path(), false, None);
        params.cdp_url = "http://127.0.0.1:9444".to_string();

        // Case 1: `[browser]` section completely absent -> appends `[browser]` with `cdp_url`.
        let cfg_no_browser = r#"
[hub]
name = "test"
state_db = "/tmp/tau.sqlite"

[profiles.default]
workspace = "/tmp/ws"
primary_backend = "agy"
"#;
        let (updated1, report1) = upsert_local_browser_config(cfg_no_browser, &params).unwrap();
        assert!(report1.backend_added);
        assert!(report1.browser_cdp_url_updated);
        let parsed1: toml::Value = toml::from_str(&updated1).unwrap();
        assert_eq!(
            parsed1["browser"]["cdp_url"].as_str(),
            Some("http://127.0.0.1:9444")
        );

        // Re-running is idempotent and keeps existing cdp_url unchanged.
        let mut params_other = params.clone();
        params_other.cdp_url = "http://127.0.0.1:9555".to_string();
        let (updated1_again, report1_again) =
            upsert_local_browser_config(&updated1, &params_other).unwrap();
        assert!(!report1_again.changed());
        assert!(!report1_again.browser_cdp_url_updated);
        assert_eq!(updated1_again, updated1);

        // Case 2: `[browser]` section exists with `sites` only (`cdp_url` unset) -> inserts `cdp_url`.
        let cfg_sites_only = r#"
[hub]
name = "test"
state_db = "/tmp/tau.sqlite"

[browser]
sites = ["example.com"]

[profiles.default]
workspace = "/tmp/ws"
primary_backend = "agy"
"#;
        let (updated2, report2) = upsert_local_browser_config(cfg_sites_only, &params).unwrap();
        assert!(report2.browser_cdp_url_updated);
        let parsed2: toml::Value = toml::from_str(&updated2).unwrap();
        assert_eq!(
            parsed2["browser"]["cdp_url"].as_str(),
            Some("http://127.0.0.1:9444")
        );
        assert_eq!(
            parsed2["browser"]["sites"][0].as_str(),
            Some("example.com")
        );
    }
}
