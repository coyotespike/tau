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
use crate::claude_perms::ManagedClaudePlan;
use crate::config::{expand_tilde_str, AgyPermissionMode, BackendConfig, ProfileConfig, ResolvedConfig};
use crate::models::ModelFamily;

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

/// Read-only Claude Code plan for consults (only Read/Grep/Glob; everything else denied).
pub fn read_only_claude_plan(profile_name: &str, backend_id: &str, workspace: &Path) -> ManagedClaudePlan {
    let settings = serde_json::json!({
        "permissions": {
            "allow": ["Read", "Grep", "Glob"],
            "deny": ["Bash", "Edit", "Write", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch", "Task"],
            "defaultMode": "dontAsk"
        }
    });
    ManagedClaudePlan {
        profile_name: profile_name.to_string(),
        backend_id: backend_id.to_string(),
        is_worker: false,
        mode: AgyPermissionMode::Locked,
        workspace: workspace.to_path_buf(),
        extra_dirs: Vec::new(),
        allow_rules: vec!["Read".into(), "Grep".into(), "Glob".into()],
        deny_rules: Vec::new(),
        settings_path: None,
        settings_json: settings.to_string(),
        strict_mcp_config: true,
        restricted: false,
        instruction_doc_path: None,
        auto_memory_dir: None,
    }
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
            overrides.claude_plan = Some(read_only_claude_plan(profile_name, backend_id, workspace));
            Arc::new(HeadlessCliBackend::new(backend_id.to_string(), b))
        }
        ModelFamily::Codex => {
            let mut b: BackendConfig = bcfg.clone();
            b.args = read_only_codex_args();
            Arc::new(HeadlessCliBackend::new(backend_id.to_string(), b))
        }
        ModelFamily::Acp => {
            let plan = crate::agy_perms::resolve_effective_plan_for_turn(
                cfg,
                profile_name,
                profile,
                backend_id,
                bcfg,
                false,
                None,
                None,
            )?;
            overrides.acp_args = plan.map(|p| p.build_effective_args(&bcfg.args));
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
                return Ok(ConsultResult {
                    backend: bid.clone(),
                    model: turn_model.or_else(|| crate::models::backend_default_model(bcfg)),
                    reply: text.trim().to_string(),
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

    #[test]
    fn quota_errors_are_recognised() {
        assert!(is_quota_error("HTTP 429 Too Many Requests"));
        assert!(is_quota_error("You've hit your usage limit"));
        assert!(is_quota_error("402 insufficient credits"));
        assert!(!is_quota_error("file not found"));
    }

    #[test]
    fn read_only_plan_denies_writes_and_shell() {
        let p = read_only_claude_plan("p", "b", Path::new("/tmp"));
        assert_eq!(p.mode, AgyPermissionMode::Locked);
        let v: serde_json::Value = serde_json::from_str(&p.settings_json).unwrap();
        let deny: Vec<&str> = v["permissions"]["deny"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();
        for t in ["Bash", "Edit", "Write"] {
            assert!(deny.contains(&t), "{t}");
        }
        let flags = p.build_cli_flags(&p.settings_json);
        assert!(flags.windows(2).any(|w| w == ["--permission-mode", "dontAsk"]));
        assert!(read_only_codex_args().windows(2).any(|w| w == ["--sandbox", "read-only"]));
    }
}
