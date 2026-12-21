//! `tau consult`: ask a second model one read-only question without spawning a worker job.
//!
//! Each consult is a single ephemeral turn through the backend's real driver:
//! - Claude Code / OpenRouter: Locked plan allowing only `Read`/`Grep`/`Glob` (`dontAsk`, no
//!   user settings, no MCP), `--no-session-persistence`.
//! - Codex: `codex exec --json --sandbox read-only --ephemeral`.
//! - agy (ACP): `plan` mode with every permission request auto-rejected.
//!
//! On rate-limit/quota errors it falls back down the profile chain (requested backend first,
//! then `fallback_backends`, `worker_backend`, `primary_backend`); `--model` applies only to the
//! requested backend.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use crate::backend::acp::AcpBackend;
use crate::backend::headless::HeadlessCliBackend;
use crate::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, SessionOverrides, TurnSink,
    TurnView,
};
use crate::chat_update::scrub_secrets;
use crate::claude_perms::{build_read_only_consult_claude_plan, ManagedClaudePlan};
use crate::config::{expand_tilde_str, BackendConfig, ProfileConfig, ResolvedConfig};
use crate::models::ModelFamily;
use crate::report::{collect_current_os_usernames, collect_known_secrets, scan_text_for_pii};

pub const DEFAULT_CONSULT_TIMEOUT_SECS: u64 = 300;
const MAX_CONSULT_TIMEOUT_SECS: u64 = 1800;
const CONSULT_PREAMBLE: &str = "You are being consulted for a second opinion by another agent. Answer the question directly and concisely. You are read-only: do not modify files or run commands that change state.\n\nQuestion:\n";

#[derive(Debug, Clone, Deserialize)]
pub struct ConsultRequest {
    pub profile: String,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConsultAttempt {
    pub backend: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConsultResult {
    pub backend: String,
    pub model: Option<String>,
    pub reply: String,
    /// Backends skipped before `backend` answered (quota / rate limit / not startable).
    pub fallbacks: Vec<ConsultAttempt>,
}

/// Outcome of one ephemeral turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OneShot {
    Reply { text: String, saw_tool: bool },
    RateLimited(String),
    Failed(String),
}

fn is_quota_error(msg: &str) -> bool {
    let l = msg.to_ascii_lowercase();
    l.contains("429")
        || l.contains("rate limit")
        || l.contains("rate_limit")
        || l.contains("quota")
        || l.contains("usage limit")
        || l.contains("insufficient credits")
        || l.contains("402")
}

/// Ordered consult candidates: requested backend, then the profile chain (deduped), keeping only
/// backends that allow worker-style origins and have a real model driver.
pub fn consult_chain(cfg: &ResolvedConfig, profile: &ProfileConfig, requested: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |id: &str| {
        if out.iter().any(|x| x == id) {
            return;
        }
        if let Some(b) = cfg.raw.backends.get(id) {
            if ModelFamily::of(b) != ModelFamily::Fixed && b.allows_origin("delegate") {
                out.push(id.to_string());
            }
        }
    };
    if let Some(r) = requested {
        push(r);
    }
    for fb in &profile.fallback_backends {
        push(fb);
    }
    if let Some(ref w) = profile.worker_backend {
        push(w);
    }
    push(&profile.primary_backend);
    out
}

/// Read-only Claude Code plan for consults:
/// - Scopes `Read`/`Grep`/`Glob` strictly to `workspace` (+ canonical path), never global reads.
/// - Denies all mutation/shell/network tools AND all sensitive paths via `push_sensitive_denies`.
pub fn read_only_claude_plan(profile_name: &str, backend_id: &str, workspace: &Path) -> ManagedClaudePlan {
    build_read_only_consult_claude_plan(None, profile_name, None, backend_id, workspace)
        .expect("workspace path must be valid for read-only consult plan")
}

/// Config-aware read-only Claude Code plan for consults (also denies state_db & board_db dirs).
pub fn read_only_claude_plan_for_config(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    workspace: &Path,
) -> Result<ManagedClaudePlan> {
    build_read_only_consult_claude_plan(Some(cfg), profile_name, Some(profile), backend_id, workspace)
}

/// Strip `--add-dir` / `--add-dir=...` flags from backend args so consult stays strictly confined
/// to the profile workspace.
fn strip_add_dir_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--add-dir" {
            i += if i + 1 < args.len() { 2 } else { 1 };
            continue;
        }
        if args[i].starts_with("--add-dir=") {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

/// Scrub a consult reply through `scrub_secrets` (`collect_known_secrets`) and `scan_text_for_pii`,
/// redacting any secret/PII leakage (including multi-line PEM blocks) and refusing if anything
/// still triggers the PII/secret scanner after redaction.
pub fn scrub_consult_reply(
    reply: &str,
    known_secrets: &[String],
    os_usernames: &[String],
) -> Result<String> {
    let secret_scrubbed = scrub_secrets(reply, known_secrets);
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_pem_block = false;

    for line in secret_scrubbed.lines() {
        let trimmed = line.trim();
        if trimmed.contains("-----BEGIN ") && trimmed.contains("PRIVATE KEY-----") {
            in_pem_block = true;
            out_lines.push("[REDACTED: private_key]".to_string());
            continue;
        }
        if in_pem_block {
            if trimmed.contains("-----END ") && trimmed.contains("PRIVATE KEY-----") {
                in_pem_block = false;
            }
            continue;
        }
        let findings = scan_text_for_pii(line, "consult_reply", os_usernames);
        if findings.is_empty() {
            out_lines.push(line.to_string());
        } else {
            let mut cats: Vec<&str> = findings.iter().map(|f| f.category.as_str()).collect();
            cats.sort_unstable();
            cats.dedup();
            out_lines.push(format!("[REDACTED: {}]", cats.join(",")));
        }
    }

    let final_text = out_lines.join("\n").trim().to_string();
    let remaining = scan_text_for_pii(&final_text, "consult_reply", os_usernames);
    if !remaining.is_empty() {
        bail!(
            "consult reply blocked by secret/PII scrubber ({} remaining finding(s))",
            remaining.len()
        );
    }
    Ok(final_text)
}

/// Codex args for a read-only, non-persisted consult turn.
pub fn read_only_codex_args() -> Vec<String> {
    ["exec", "--json", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// Driver, overrides, and child env prepared for one read-only consult turn.
pub type PreparedConsultTurn = (
    Arc<dyn AgentBackend>,
    SessionOverrides,
    BTreeMap<String, String>,
);

/// Build the driver, overrides and child env for one read-only consult turn on `backend_id`.
pub fn prepare_consult_turn(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    backend_id: &str,
    model: Option<&str>,
    workspace: &Path,
) -> Result<PreparedConsultTurn> {
    let bcfg = cfg
        .raw
        .backends
        .get(backend_id)
        .ok_or_else(|| anyhow!("unknown backend `{backend_id}`"))?;
    let mut env = cfg.build_child_env(profile, bcfg)?;
    for k in ["HOME", "USER"] {
        if !env.contains_key(k) {
            if let Ok(v) = std::env::var(k) {
                env.insert(k.to_string(), v);
            }
        }
    }
    if let Some(m) = model {
        crate::models::apply_model_to_env(&crate::models::state_dir(cfg), bcfg, &mut env, m);
    }
    let process_key = Some(format!(
        "{profile_name}::job:consult-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let mut overrides = SessionOverrides {
        model: model.map(str::to_string),
        run_as_user: profile.run_as_user.clone(),
        process_key,
        ..Default::default()
    };
    let backend: Arc<dyn AgentBackend> = match ModelFamily::of(bcfg) {
        ModelFamily::Claude | ModelFamily::OpenRouter => {
            let mut b = bcfg.clone();
            b.args.push("--no-session-persistence".to_string());
            overrides.claude_plan = Some(read_only_claude_plan_for_config(
                cfg,
                profile_name,
                profile,
                backend_id,
                workspace,
            )?);
            Arc::new(HeadlessCliBackend::new(backend_id.to_string(), b))
        }
        ModelFamily::Codex => {
            let mut b: BackendConfig = bcfg.clone();
            b.args = read_only_codex_args();
            Arc::new(HeadlessCliBackend::new(backend_id.to_string(), b))
        }
        ModelFamily::Acp => {
            // M1: Force a Locked, read-only ManagedAgyPlan regardless of the profile's own
            // mode (never inherit Trusted / --dangerously-skip-permissions or extra_dirs!).
            let plan = crate::agy_perms::resolve_read_only_consult_plan(
                cfg,
                profile_name,
                profile,
                backend_id,
                bcfg,
                None,
            )?;
            let _ = crate::agy_perms::sync_single_managed_plan(&plan);
            let stripped_args = strip_add_dir_args(&bcfg.args);
            overrides.acp_args = Some(plan.build_effective_args(&stripped_args));
            overrides.mode = Some("plan".to_string());
            Arc::new(AcpBackend::new(backend_id.to_string(), bcfg.clone(), 1))
        }
        ModelFamily::Fixed => bail!("backend `{backend_id}` cannot be consulted (no model driver)"),
    };
    Ok((backend, overrides, env))
}

/// Run one ephemeral turn on a real driver, auto-rejecting every permission request.
pub async fn run_one_shot(
    backend: Arc<dyn AgentBackend>,
    profile_name: &str,
    workspace: &Path,
    overrides: &SessionOverrides,
    env: &BTreeMap<String, String>,
    prompt: &str,
    timeout: Duration,
) -> OneShot {
    let handle = match tokio::time::timeout(
        timeout,
        backend.open_session(profile_name, workspace, None, overrides, env),
    )
    .await
    {
        Ok(Ok(h)) => h,
        Ok(Err(err)) => {
            backend.shutdown().await;
            return OneShot::Failed(format!("failed to open session: {err}"));
        }
        Err(_) => {
            backend.shutdown().await;
            return OneShot::Failed(format!("session open timed out after {}s", timeout.as_secs()));
        }
    };

    let (view_tx, _view_rx) = watch::channel(TurnView::default());
    let (control_tx, mut control_rx) = mpsc::unbounded_channel();
    let sink = TurnSink { view_tx, control_tx };
    let b_ctrl = Arc::clone(&backend);
    let h_ctrl = handle.clone();
    let ctrl = tokio::spawn(async move {
        let mut saw_tool = false;
        while let Some(ev) = control_rx.recv().await {
            match ev {
                ControlEvent::PermissionRequest {
                    process_epoch,
                    request_id,
                    options,
                    ..
                } => {
                    saw_tool = true;
                    let decision = options
                        .iter()
                        .find(|o| o.kind == "reject_once" || o.kind == "reject_always")
                        .map(|o| PermissionDecision::Selected {
                            option_id: o.option_id.clone(),
                        })
                        .unwrap_or(PermissionDecision::Cancelled);
                    let _ = b_ctrl
                        .respond_permission(&h_ctrl, process_epoch, &request_id, decision)
                        .await;
                }
                ControlEvent::ToolActivitySeen | ControlEvent::ToolCallCounted => saw_tool = true,
                ControlEvent::TurnComplete { final_text, .. } => {
                    return OneShot::Reply {
                        text: final_text,
                        saw_tool,
                    }
                }
                ControlEvent::RateLimited { message, .. } => return OneShot::RateLimited(message),
                ControlEvent::FatalError { message } => {
                    return if is_quota_error(&message) {
                        OneShot::RateLimited(message)
                    } else {
                        OneShot::Failed(message)
                    }
                }
                _ => {}
            }
        }
        OneShot::Failed("turn ended without a result".to_string())
    });

    let prompt_res = tokio::time::timeout(
        timeout,
        backend.prompt(
            &handle,
            PromptInput {
                text: prompt.to_string(),
                attachments: vec![],
            },
            sink,
        ),
    )
    .await;
    let outcome = match prompt_res {
        Ok(Ok(())) => ctrl
            .await
            .unwrap_or_else(|e| OneShot::Failed(format!("listener join error: {e}"))),
        Ok(Err(err)) => {
            ctrl.abort();
            let msg = err.to_string();
            if is_quota_error(&msg) {
                OneShot::RateLimited(msg)
            } else {
                OneShot::Failed(msg)
            }
        }
        Err(_) => {
            let _ = backend.cancel(&handle).await;
            ctrl.abort();
            OneShot::Failed(format!("timed out after {}s", timeout.as_secs()))
        }
    };
    let _ = backend.close_session(&handle).await;
    backend.shutdown().await;
    outcome
}

/// Run a consult with quota fallback.
pub async fn run_consult(cfg: &ResolvedConfig, req: &ConsultRequest) -> Result<ConsultResult> {
    if req.prompt.trim().is_empty() {
        bail!("consult prompt must not be empty");
    }
    let profile = cfg
        .raw
        .profiles
        .get(&req.profile)
        .ok_or_else(|| anyhow!("unknown profile `{}`", req.profile))?;
    let requested = req.backend.as_deref().map(str::trim).filter(|s| !s.is_empty());
    if let Some(r) = requested {
        let b = cfg
            .raw
            .backends
            .get(r)
            .ok_or_else(|| anyhow!("unknown backend `{r}`"))?;
        if !b.allows_origin("delegate") {
            bail!("backend `{r}` does not allow worker origins (add \"delegate\" to allowed_origins)");
        }
    }
    let model = match (requested, req.model.as_deref().map(str::trim).filter(|s| !s.is_empty())) {
        (Some(b), Some(m)) => Some(crate::models::resolve_model_choice(cfg, b, m).await?),
        (None, Some(_)) => bail!("--model requires --backend"),
        _ => None,
    };
    let chain = consult_chain(cfg, profile, requested);
    if chain.is_empty() {
        bail!("no consultable backend for profile `{}`", req.profile);
    }
    let workspace: PathBuf = expand_tilde_str(&profile.workspace)?;
    let timeout = Duration::from_secs(
        req.timeout_secs
            .unwrap_or(DEFAULT_CONSULT_TIMEOUT_SECS)
            .clamp(10, MAX_CONSULT_TIMEOUT_SECS),
    );
    let prompt = format!("{CONSULT_PREAMBLE}{}", req.prompt.trim());
    let mut fallbacks = Vec::new();
    for (idx, bid) in chain.iter().enumerate() {
        let bcfg = &cfg.raw.backends[bid];
        let turn_model = if idx == 0 && requested.is_some() {
            model.clone()
        } else {
            crate::models::resolve_turn_model(profile, bid, None)
        };
        let (backend, overrides, env) = match prepare_consult_turn(
            cfg,
            &req.profile,
            profile,
            bid,
            turn_model.as_deref(),
            &workspace,
        ) {
            Ok(t) => t,
            // The requested backend must work; fallbacks that cannot start are skipped.
            Err(err) if idx == 0 && requested.is_some() => return Err(err),
            Err(err) => {
                fallbacks.push(ConsultAttempt {
                    backend: bid.clone(),
                    reason: format!("unavailable: {err}"),
                });
                continue;
            }
        };
        match run_one_shot(backend, &req.profile, &workspace, &overrides, &env, &prompt, timeout).await {
            OneShot::Reply { text, .. } if !text.trim().is_empty() => {
                let known_secrets = collect_known_secrets(cfg);
                let os_usernames = collect_current_os_usernames();
                let scrubbed = scrub_consult_reply(text.trim(), &known_secrets, &os_usernames)?;
                return Ok(ConsultResult {
                    backend: bid.clone(),
                    model: turn_model.or_else(|| crate::models::backend_default_model(bcfg)),
                    reply: scrubbed,
                    fallbacks,
                });
            }
            OneShot::Reply { .. } => bail!("`{bid}` returned an empty reply"),
            OneShot::RateLimited(msg) => fallbacks.push(ConsultAttempt {
                backend: bid.clone(),
                reason: format!("quota/rate limit: {}", crate::retry::gloss_vendor_error(bid, &msg)),
            }),
            OneShot::Failed(msg) => bail!("consult on `{bid}` failed: {msg}"),
        }
    }
    bail!(
        "every consult backend hit a quota/rate limit: {}",
        fallbacks
            .iter()
            .map(|a| format!("{} ({})", a.backend, a.reason))
            .collect::<Vec<_>>()
            .join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AgyPermissionMode;

    #[test]
    fn quota_errors_are_recognised() {
        assert!(is_quota_error("HTTP 429 Too Many Requests"));
        assert!(is_quota_error("You've hit your usage limit"));
        assert!(is_quota_error("402 insufficient credits"));
        assert!(!is_quota_error("file not found"));
    }

    #[test]
    fn read_only_plan_denies_writes_and_shell_and_scopes_reads_with_sensitive_denies() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let p = read_only_claude_plan("p", "b", &ws);
        assert_eq!(p.mode, AgyPermissionMode::Locked);
        let v: serde_json::Value = serde_json::from_str(&p.settings_json).unwrap();
        let allow: Vec<&str> = v["permissions"]["allow"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();
        let deny: Vec<&str> = v["permissions"]["deny"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();

        // H3: Never bare whole-filesystem Read/Grep/Glob
        for bare in ["Read", "Grep", "Glob"] {
            assert!(!allow.contains(&bare), "bare {bare} must not be allowed");
        }
        assert!(allow.iter().any(|r| r.starts_with("Read(//") && r.ends_with("/**)")));
        assert!(allow.iter().any(|r| r.starts_with("Grep(//") && r.ends_with("/**)")));
        assert!(allow.iter().any(|r| r.starts_with("Glob(//") && r.ends_with("/**)")));

        for t in ["Bash", "Edit", "Write"] {
            assert!(deny.contains(&t), "{t}");
        }
        // Sensitive home dirs & /etc must be denied
        assert!(
            deny.iter().any(|r| r.contains("/.config/tau/**")),
            "expected .config/tau deny in {deny:?}"
        );
        assert!(
            deny.iter().any(|r| r.contains("/.ssh/**")),
            "expected .ssh deny in {deny:?}"
        );
        assert!(
            deny.iter().any(|r| r.contains("//etc/**")),
            "expected /etc deny in {deny:?}"
        );

        let flags = p.build_cli_flags(&p.settings_json);
        assert!(flags.windows(2).any(|w| w == ["--permission-mode", "dontAsk"]));
        assert!(read_only_codex_args().windows(2).any(|w| w == ["--sandbox", "read-only"]));
    }

    #[test]
    fn consult_reply_scrubber_redacts_known_secrets_tokens_and_pem_blocks() {
        let fake_secret = "super_secret_gateway_value_9876543210";
        let fake_ant = format!("{}{}{}", "sk-", "ant-api03-", "abcdefghijklmnopqrstuvwxyz0123456789");
        let raw = format!(
            "Safe architectural answer.\n\
             Leaked gateway: {fake_secret}\n\
             Leaked key: {fake_ant}\n\
             -----BEGIN PRIVATE KEY-----\n\
             MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7\n\
             -----END PRIVATE KEY-----\n\
             Path: /Users/alice/secrets.env\n\
             Another safe line."
        );
        let scrubbed = scrub_consult_reply(
            &raw,
            &[fake_secret.to_string()],
            &["alice".to_string()],
        )
        .expect("scrubber should redact and return safe text");
        assert!(scrubbed.contains("Safe architectural answer."));
        assert!(scrubbed.contains("Another safe line."));
        assert!(!scrubbed.contains(fake_secret));
        assert!(!scrubbed.contains(&fake_ant));
        assert!(!scrubbed.contains("MIIEvgIBADAN"));
        assert!(!scrubbed.contains("/Users/alice"));
        assert!(scrubbed.contains("[REDACTED"));
    }

    #[test]
    fn consult_acp_forces_locked_plan_even_when_profile_is_trusted() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let raw_toml = format!(
            r#"
[hub]
name = "test-hub"
state_db = "{}"

[security]
allowed_telegram_user_ids = [12345]

[backends.agy_trusted]
kind = "acp"
command = "/usr/local/bin/agy"
args = ["acp", "--stdio", "--dangerously-skip-permissions", "--add-dir", "/tmp/outside"]

[profiles.main]
primary_backend = "agy_trusted"
workspace = "{}"

[profiles.main.permissions]
mode = "trusted"
extra_dirs = ["/tmp/extra"]
"#,
            tmp.path().join("state/tau.sqlite").display(),
            ws.display()
        );
        let raw: crate::config::TauConfig = toml::from_str(&raw_toml).unwrap();
        let cfg = ResolvedConfig::from_raw(raw).unwrap();
        let profile = &cfg.raw.profiles["main"];

        let (_backend, overrides, _env) =
            prepare_consult_turn(&cfg, "main", profile, "agy_trusted", None, &ws).unwrap();
        let acp_args = overrides.acp_args.expect("acp_args must be set for ACP consult");
        assert!(
            !acp_args.iter().any(|a| a == "--dangerously-skip-permissions"),
            "consult ACP must strip --dangerously-skip-permissions: {acp_args:?}"
        );
        assert!(
            !acp_args.iter().any(|a| a == "--add-dir" || a.starts_with("--add-dir=")),
            "consult ACP must strip --add-dir: {acp_args:?}"
        );
        assert!(
            acp_args.iter().any(|a| a == "--sandbox"),
            "consult ACP must enforce --sandbox: {acp_args:?}"
        );
        assert!(
            acp_args.windows(2).any(|w| w == ["--cli_dir_name", "tau-main-consult"]),
            "consult ACP must isolate cli_dir_name: {acp_args:?}"
        );
        assert_eq!(overrides.mode.as_deref(), Some("plan"));
    }
}
