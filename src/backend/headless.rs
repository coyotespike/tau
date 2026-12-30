//! Headless stream-JSON CLI backend (`claude -p`, `agy -p`, `codex exec`) for interactive and worker turns.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex;

use crate::backend::{
    AgentBackend, ControlEvent, PermissionDecision, PromptInput, RequestId, SessionHandle,
    SessionOverrides, StopReason, TurnSink, TurnView,
};
use crate::claude_perms::{
    filter_claude_allowlisted_args, strip_claude_permission_flags, ManagedClaudePlan,
};
use crate::config::{expand_tilde_str, AgyPermissionMode, BackendConfig};

const STDERR_RING_CAP: usize = 64 * 1024;
const LABEL_MAX_CHARS: usize = 80;

#[derive(Debug, Clone, Default)]
struct HeadlessSessionState {
    env: BTreeMap<String, String>,
    claude_plan: Option<ManagedClaudePlan>,
    /// Model chosen for this session (`--model` for Claude Code, `-m` for codex).
    model: Option<String>,
}

#[derive(Debug)]
struct ActiveHeadlessTurn {
    pgid: AtomicI32,
    cancelled: AtomicBool,
}

impl ActiveHeadlessTurn {
    fn new() -> Self {
        Self {
            pgid: AtomicI32::new(0),
            cancelled: AtomicBool::new(false),
        }
    }
}

pub struct HeadlessCliBackend {
    id: String,
    config: BackendConfig,
    epoch_counter: AtomicU64,
    active_turns: Mutex<HashMap<String, Arc<ActiveHeadlessTurn>>>,
    /// Keyed by per-handle `process_epoch` so concurrent/resumed handles never overwrite or drop
    /// each other's `claude_plan` or child env (including `secrets_file` values).
    session_states: Mutex<HashMap<u64, HeadlessSessionState>>,
    /// Forward map `original_vendor_id -> observed_real_id`.
    resolved_session_ids: Mutex<HashMap<String, String>>,
    /// Reverse map `observed_real_id -> original_vendor_id` for leak-free `close_session` cleanup.
    reverse_session_ids: Mutex<HashMap<String, String>>,
    /// Per-handle observed real session ID (`process_epoch -> real_id`).
    epoch_observed_ids: Mutex<HashMap<u64, String>>,
}

impl HeadlessCliBackend {
    pub fn new(id: String, config: BackendConfig) -> Self {
        Self {
            id,
            config,
            epoch_counter: AtomicU64::new(1),
            active_turns: Mutex::new(HashMap::new()),
            session_states: Mutex::new(HashMap::new()),
            resolved_session_ids: Mutex::new(HashMap::new()),
            reverse_session_ids: Mutex::new(HashMap::new()),
            epoch_observed_ids: Mutex::new(HashMap::new()),
        }
    }

    fn protocol(&self) -> &str {
        self.config
            .protocol
            .as_deref()
            .unwrap_or("claude_stream_json")
    }

    fn build_argv(
        &self,
        prompt: &str,
        resume_id: Option<&str>,
        claude_plan: Option<&ManagedClaudePlan>,
        settings_arg: Option<&str>,
    ) -> Result<Vec<String>> {
        let protocol = self.protocol();
        let mut args = if protocol == "claude_stream_json" {
            let Some(plan) = claude_plan else {
                return Err(anyhow!(
                    "refusing to spawn claude_stream_json backend '{}' without a resolved ManagedClaudePlan",
                    self.id
                ));
            };
            let mut base = match plan.mode {
                AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked => {
                    filter_claude_allowlisted_args(&self.config.args)
                }
                AgyPermissionMode::Trusted | AgyPermissionMode::Managed => {
                    strip_claude_permission_flags(&self.config.args, false)
                }
            };
            let settings_val = settings_arg.unwrap_or(plan.settings_json.as_str());
            base.extend(plan.build_cli_flags(settings_val));
            base
        } else {
            self.config.args.clone()
        };

        if protocol == "codex_jsonl" {
            // `codex exec --json --sandbox workspace-write --skip-git-repo-check "<prompt>"`
            if !args.iter().any(|a| a == "exec") {
                args.insert(0, "exec".to_string());
            }
            args.push(prompt.to_string());
            return Ok(args);
        }

        if matches!(protocol, "claude_stream_json" | "agy_stream_json") {
            if let Some(sid) = resume_id {
                if !sid.is_empty() && !sid.starts_with("pending-") {
                    if protocol == "claude_stream_json" && !is_valid_claude_session_id(sid) {
                        return Err(anyhow!(
                            "refusing invalid Claude resume session id (must match ^[A-Za-z0-9_-]+$ without leading '-')"
                        ));
                    }
                    args.push(format!("--resume={sid}"));
                }
            }
        }

        if protocol == "agy_stream_json" {
            if !args.iter().any(|a| a == "-p" || a == "--print") {
                args.insert(0, "-p".to_string());
            }
            if let Some(pos) = args.iter().position(|a| a == "-p" || a == "--print") {
                args.insert(pos + 1, prompt.to_string());
            } else {
                args.insert(0, "-p".to_string());
                args.insert(1, prompt.to_string());
            }
        } else {
            // Ensure `-p` is present and place `--` strictly before the prompt so leading `-`
            // text can never be parsed as a Claude CLI flag.
            if !args.iter().any(|a| a == "-p" || a == "--print") {
                args.insert(0, "-p".to_string());
            }
            args.push("--".to_string());
            args.push(prompt.to_string());
        }
        Ok(args)
    }

    /// Session-level flags on top of the static argv: the chosen model and (codex) the tau
    /// instruction bundle as `-c developer_instructions=...`.
    fn apply_session_extras(&self, argv: &mut Vec<String>, state: &HeadlessSessionState) {
        if let Some(ref model) = state.model {
            crate::models::apply_model_to_args(&self.config, argv, model);
        }
        if self.protocol() == "codex_jsonl" {
            if let Some(path) = state.env.get(crate::instructions::INSTRUCTION_BUNDLE_ENV) {
                let extra = crate::instructions::codex_instruction_args(Path::new(path));
                let pos = argv.iter().position(|a| a == "exec").map_or(0, |p| p + 1);
                for (i, a) in extra.into_iter().enumerate() {
                    argv.insert(pos + i, a);
                }
            }
        }
    }

    async fn resolve_session_state(&self, process_epoch: u64) -> Option<HeadlessSessionState> {
        self.session_states.lock().await.get(&process_epoch).cloned()
    }

    async fn record_observed_session_id(
        &self,
        process_epoch: u64,
        original_sid: &str,
        real_sid: &str,
        active_turn: &Arc<ActiveHeadlessTurn>,
    ) {
        if real_sid.is_empty() || real_sid.starts_with("pending-") {
            return;
        }
        self.epoch_observed_ids
            .lock()
            .await
            .insert(process_epoch, real_sid.to_string());
        if original_sid != real_sid {
            self.resolved_session_ids
                .lock()
                .await
                .insert(original_sid.to_string(), real_sid.to_string());
            self.reverse_session_ids
                .lock()
                .await
                .insert(real_sid.to_string(), original_sid.to_string());
            self.active_turns
                .lock()
                .await
                .insert(real_sid.to_string(), Arc::clone(active_turn));
        }
    }
}

/// Validate a Claude CLI resume session ID: strictly `^[A-Za-z0-9_-]+$`, no leading `-`,
/// and never a synthetic `pending-*` placeholder.
pub fn is_valid_claude_session_id(sid: &str) -> bool {
    !sid.is_empty()
        && !sid.starts_with('-')
        && !sid.starts_with("pending-")
        && sid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[cfg(unix)]
async fn kill_process_group_gracefully(pgid: i32) {
    if pgid <= 0 {
        return;
    }
    let target = Pid::from_raw(pgid);
    let _ = killpg(target, Signal::SIGTERM);
    // Poll briefly for clean exit instead of unconditionally sleeping the full 2s.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if killpg(target, None).is_err() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _ = killpg(target, Signal::SIGKILL);
}

#[async_trait]
impl AgentBackend for HeadlessCliBackend {
    fn id(&self) -> &str {
        &self.id
    }

    async fn open_session(
        &self,
        profile_name: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle> {
        std::fs::create_dir_all(workspace)?;
        if self.protocol() == "claude_stream_json" && overrides.claude_plan.is_none() {
            return Err(anyhow!(
                "refusing to open claude_stream_json session on '{}' without a resolved ManagedClaudePlan",
                self.id
            ));
        }
        let epoch = self.epoch_counter.fetch_add(1, Ordering::SeqCst);
        let (sid, resumed) = match resume_id {
            Some(existing) if !existing.is_empty() && !existing.starts_with("pending-") => {
                if self.protocol() == "claude_stream_json" && !is_valid_claude_session_id(existing)
                {
                    return Err(anyhow!(
                        "invalid Claude resume session id (must match ^[A-Za-z0-9_-]+$ without leading '-')"
                    ));
                }
                (existing.to_string(), true)
            }
            _ => (format!("pending-{}", uuid::Uuid::new_v4().simple()), false),
        };
        let state = HeadlessSessionState {
            env: env.clone(),
            claude_plan: overrides.claude_plan.clone(),
            model: overrides
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(ToString::to_string),
        };
        self.session_states.lock().await.insert(epoch, state);

        let process_key = overrides
            .process_key
            .clone()
            .unwrap_or_else(|| profile_name.to_string());
        Ok(SessionHandle {
            profile_name: profile_name.to_string(),
            process_key,
            backend_id: self.id.clone(),
            process_epoch: epoch,
            vendor_session_id: sid,
            workspace: workspace.to_path_buf(),
            resumed,
        })
    }

    async fn prompt(
        &self,
        session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        let mut prompt_text = String::new();
        for p in &input.attachments {
            prompt_text.push_str(&format!("[Attached file saved locally at: {}]\n", p.display()));
        }
        if !prompt_text.is_empty() {
            prompt_text.push('\n');
        }
        prompt_text.push_str(&input.text);

        let epoch_real_id = self
            .epoch_observed_ids
            .lock()
            .await
            .get(&session.process_epoch)
            .cloned();
        let mapped_real_id = match epoch_real_id {
            Some(id) => Some(id),
            None => self
                .resolved_session_ids
                .lock()
                .await
                .get(&session.vendor_session_id)
                .cloned(),
        };
        let resume_opt: Option<&str> = mapped_real_id.as_deref().or_else(|| {
            if !session.vendor_session_id.is_empty()
                && !session.vendor_session_id.starts_with("pending-")
            {
                Some(session.vendor_session_id.as_str())
            } else {
                None
            }
        });

        let session_state = match self.resolve_session_state(session.process_epoch).await {
            Some(st) => st,
            None if self.protocol() == "claude_stream_json" => {
                return Err(anyhow!(
                    "refusing to prompt claude_stream_json backend '{}' without active session state/plan",
                    self.id
                ));
            }
            None => HeadlessSessionState::default(),
        };
        let settings_arg = match session_state.claude_plan.as_ref() {
            Some(plan) => Some(plan.sync_settings_file()?),
            None => None,
        };

        let cmd_path = expand_tilde_str(&self.config.command)?;
        let mut argv = self.build_argv(
            &prompt_text,
            resume_opt,
            session_state.claude_plan.as_ref(),
            settings_arg.as_deref(),
        )?;
        self.apply_session_extras(&mut argv, &session_state);

        let mut merged_env = self.config.env.clone();
        for (k, v) in &session_state.env {
            merged_env.insert(k.clone(), v.clone());
        }
        if !merged_env.contains_key("HOME") {
            if let Ok(home) = std::env::var("HOME") {
                merged_env.insert("HOME".to_string(), home);
            }
        }
        if !merged_env.contains_key("USER") {
            if let Ok(user) = std::env::var("USER") {
                merged_env.insert("USER".to_string(), user);
            }
        }
        merged_env.insert(
            crate::update::SERVICE_PID_ENV.to_string(),
            std::process::id().to_string(),
        );

        let active_turn = Arc::new(ActiveHeadlessTurn::new());
        {
            let mut active = self.active_turns.lock().await;
            active.insert(session.vendor_session_id.clone(), Arc::clone(&active_turn));
            if let Some(ref real_id) = mapped_real_id {
                active.insert(real_id.clone(), Arc::clone(&active_turn));
            }
        }

        let mut cmd = Command::new(&cmd_path);
        cmd.args(&argv)
            .current_dir(&session.workspace)
            .env_clear()
            .envs(&merged_env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        if active_turn.cancelled.load(Ordering::SeqCst) {
            self.active_turns
                .lock()
                .await
                .retain(|_, v| !Arc::ptr_eq(v, &active_turn));
            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                final_text: String::new(),
                stop_reason: StopReason::Cancelled,
                usage: None,
            });
            return Ok(());
        }

        let mut child = match crate::update::spawn_retrying_txtbsy(&mut cmd).await {
            Ok(c) => c,
            Err(err) => {
                self.active_turns
                    .lock()
                    .await
                    .retain(|_, v| !Arc::ptr_eq(v, &active_turn));
                return Err(err).with_context(|| {
                    format!("failed to spawn headless CLI {}", cmd_path.display())
                });
            }
        };
        let pid = child.id().map(|p| p as i32);
        if let Some(pgid) = pid {
            active_turn.pgid.store(pgid, Ordering::SeqCst);
            if active_turn.cancelled.load(Ordering::SeqCst) {
                #[cfg(unix)]
                {
                    kill_process_group_gracefully(pgid).await;
                }
            }
        }

        let stdout = child.stdout.take().context("missing headless CLI stdout")?;
        let stderr = child.stderr.take().context("missing headless CLI stderr")?;
        let stderr_ring: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let stderr_ring_bg = Arc::clone(&stderr_ring);
        let stderr_task = tokio::spawn(async move {
            let mut r = BufReader::new(stderr);
            let mut line = String::new();
            let mut bytes = 0usize;
            while let Ok(n) = r.read_line(&mut line).await {
                if n == 0 {
                    break;
                }
                let trimmed = line.trim_end().to_string();
                let mut g = stderr_ring_bg.lock().await;
                bytes += trimmed.len();
                g.push_back(trimmed);
                while bytes > STDERR_RING_CAP {
                    if let Some(old) = g.pop_front() {
                        bytes = bytes.saturating_sub(old.len());
                    } else {
                        break;
                    }
                }
                line.clear();
            }
        });

        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut text = String::new();
        let mut final_result: Option<String> = None;
        let mut tool_latched = false;
        let mut rate_limited_msg: Option<String> = None;
        let mut observed_session_id: Option<String> = None;

        let is_plain_text = self.config.protocol.as_deref() == Some("plain_text");
        while let Ok(n) = reader.read_line(&mut line).await {
            if n == 0 {
                break;
            }
            if is_plain_text {
                text.push_str(&line);
            } else {
                let trimmed = line.trim();
                if trimmed.starts_with('{') {
                    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                        let prev_sid = observed_session_id.clone();
                        parse_headless_event(
                            &val,
                            &mut text,
                            &mut final_result,
                            &mut tool_latched,
                            &mut rate_limited_msg,
                            &mut observed_session_id,
                            &sink,
                        );
                        if observed_session_id != prev_sid {
                            if let Some(ref real_sid) = observed_session_id {
                                self.record_observed_session_id(
                                    session.process_epoch,
                                    &session.vendor_session_id,
                                    real_sid,
                                    &active_turn,
                                )
                                .await;
                            }
                        }
                    }
                }
            }
            line.clear();
        }

        let status = child.wait().await?;
        let _ = stderr_task.await;
        self.active_turns
            .lock()
            .await
            .retain(|_, v| !Arc::ptr_eq(v, &active_turn));

        let was_cancelled = active_turn.cancelled.load(Ordering::SeqCst);
        let has_final_result = final_result.is_some();
        let response = final_result.unwrap_or(text).trim().to_string();

        // Only classify as Cancelled if the process did not already finish cleanly with a result.
        if was_cancelled && (!status.success() || !has_final_result) {
            let _ = sink.control_tx.send(ControlEvent::TurnComplete {
                final_text: response,
                stop_reason: StopReason::Cancelled,
                usage: None,
            });
            return Ok(());
        }

        let stderr_tail = stderr_ring
            .lock()
            .await
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");

        if let Some(rl) = rate_limited_msg {
            let _ = sink.control_tx.send(ControlEvent::RateLimited {
                retry_after_secs: Some(self.config.cooldown_secs_on_rate_limit),
                message: rl.clone(),
            });
            return Err(anyhow!("rate limited: {rl}"));
        }

        let combined_err = stderr_tail.to_ascii_lowercase();
        if !status.success()
            && (combined_err.contains("429")
                || combined_err.contains("rate_limit")
                || combined_err.contains("usage limit")
                || combined_err.contains("quota")
                || combined_err.contains("overloaded"))
        {
            let _ = sink.control_tx.send(ControlEvent::RateLimited {
                retry_after_secs: Some(self.config.cooldown_secs_on_rate_limit),
                message: stderr_tail.clone(),
            });
            return Err(anyhow!("rate limited: {stderr_tail}"));
        }

        if !status.success() && response.is_empty() {
            let msg = format!("headless CLI exited {:?}: {}", status.code(), stderr_tail);
            let _ = sink
                .control_tx
                .send(ControlEvent::FatalError { message: msg.clone() });
            return Err(anyhow!(msg));
        }

        let _ = sink.control_tx.send(ControlEvent::TurnComplete {
            final_text: response,
            stop_reason: StopReason::EndTurn,
            usage: None,
        });
        Ok(())
    }

    async fn respond_permission(
        &self,
        _session: &SessionHandle,
        _process_epoch: u64,
        _request_id: &RequestId,
        _decision: PermissionDecision,
    ) -> Result<()> {
        Ok(())
    }

    async fn cancel(&self, session: &SessionHandle) -> Result<bool> {
        let mapped = self
            .resolved_session_ids
            .lock()
            .await
            .get(&session.vendor_session_id)
            .cloned();
        let maybe_turn = {
            let active = self.active_turns.lock().await;
            active
                .get(&session.vendor_session_id)
                .cloned()
                .or_else(|| mapped.as_ref().and_then(|id| active.get(id).cloned()))
        };
        let Some(turn) = maybe_turn else {
            return Ok(false);
        };

        // Mark cancelled BEFORE signalling so exit 143 / SIGTERM is classified cleanly as Cancelled.
        turn.cancelled.store(true, Ordering::SeqCst);

        let pgid = turn.pgid.load(Ordering::SeqCst);
        if pgid <= 0 {
            return Ok(true);
        }

        #[cfg(unix)]
        {
            kill_process_group_gracefully(pgid).await;
        }
        Ok(true)
    }

    async fn set_config_option(
        &self,
        _session: &SessionHandle,
        _config_id: &str,
        _value: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn reap_idle(&self, _idle_ttl_secs: u64) -> usize {
        0
    }

    async fn close_session(&self, session: &SessionHandle) -> Result<()> {
        self.session_states.lock().await.remove(&session.process_epoch);
        let observed = self
            .epoch_observed_ids
            .lock()
            .await
            .remove(&session.process_epoch);

        let mut resolved = self.resolved_session_ids.lock().await;
        let mut reverse = self.reverse_session_ids.lock().await;

        let mut to_clean = vec![session.vendor_session_id.clone()];
        if let Some(obs) = observed {
            to_clean.push(obs);
        }
        for key in to_clean {
            if let Some(real) = resolved.remove(&key) {
                reverse.remove(&real);
            }
            if let Some(orig) = reverse.remove(&key) {
                resolved.remove(&orig);
            }
        }
        Ok(())
    }

    async fn shutdown(&self) {
        self.session_states.lock().await.clear();
        self.resolved_session_ids.lock().await.clear();
        self.reverse_session_ids.lock().await.clear();
        self.epoch_observed_ids.lock().await.clear();
        let turns: Vec<Arc<ActiveHeadlessTurn>> =
            self.active_turns.lock().await.drain().map(|(_, t)| t).collect();
        let mut seen_pgids = Vec::new();
        for turn in turns {
            turn.cancelled.store(true, Ordering::SeqCst);
            let pgid = turn.pgid.load(Ordering::SeqCst);
            if pgid > 0 && !seen_pgids.contains(&pgid) {
                seen_pgids.push(pgid);
                #[cfg(unix)]
                {
                    let _ = killpg(Pid::from_raw(pgid), Signal::SIGTERM);
                }
            }
        }
    }
}

fn canonicalize_headless_watchdog_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "WaitMsBeforeAsync"
                        | "NotificationTimeoutSeconds"
                        | "wait_ms"
                        | "timeout_ms"
                        | "timeout"
                        | "description"
                ) {
                    continue;
                }
                sorted.insert(k.clone(), canonicalize_headless_watchdog_json(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(canonicalize_headless_watchdog_json)
                .collect(),
        ),
        other => other.clone(),
    }
}

fn truncate_single_line(raw: &str, max_chars: usize) -> String {
    let first_line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    if first_line.chars().count() <= max_chars {
        first_line.to_string()
    } else {
        let mut out: String = first_line
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        out.push('…');
        out
    }
}

fn short_path_tail(path: &str) -> String {
    let trimmed = path.trim();
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    match parts.len() {
        0 => trimmed.to_string(),
        1 => parts[0].to_string(),
        n => format!("{}/{}", parts[n - 2], parts[n - 1]),
    }
}

fn input_str<'a>(input: &'a Value, keys: &[&str]) -> Option<&'a str> {
    let obj = input.as_object()?;
    for key in keys {
        if let Some(s) = obj.get(*key).and_then(|v| v.as_str()).map(str::trim) {
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn input_u64(input: &Value, keys: &[&str]) -> Option<u64> {
    let obj = input.as_object()?;
    for key in keys {
        if let Some(v) = obj.get(*key) {
            if let Some(n) = v.as_u64() {
                return Some(n);
            }
            if let Some(s) = v.as_str() {
                if let Ok(n) = s.trim().parse::<u64>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// Build a compact human-readable label for a headless CLI tool invocation (shown in live
/// progress previews and loop watchdog logs).
pub fn format_headless_tool_label(name: &str, input: Option<&Value>) -> String {
    let trimmed_name = name.trim();
    let display_name = if trimmed_name.is_empty() {
        "tool"
    } else {
        trimmed_name
    };
    let Some(inp) = input else {
        return display_name.to_string();
    };

    let lower = display_name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "bash" | "shell" | "run_command" | "command_execution" | "exec_command"
    ) {
        if let Some(cmd) = input_str(inp, &["command", "cmd", "CommandLine"]) {
            let snippet = truncate_single_line(cmd, LABEL_MAX_CHARS.saturating_sub(display_name.len() + 2));
            if !snippet.is_empty() {
                return format!("{display_name}: {snippet}");
            }
        }
    }

    if matches!(
        lower.as_str(),
        "read" | "edit" | "write" | "multiedit" | "notebookedit" | "read_file" | "write_file" | "edit_file"
    ) {
        if let Some(path) = input_str(inp, &["file_path", "path", "Path", "notebook_path"]) {
            let short = short_path_tail(path);
            let offset = input_u64(inp, &["offset", "StartLine", "start_line"]);
            let limit = input_u64(inp, &["limit", "num_lines"]);
            let end = input_u64(inp, &["EndLine", "end_line"]);
            let range = match (offset, end, limit) {
                (Some(s), Some(e), _) => format!(":{s}-{e}"),
                (Some(s), None, Some(l)) => format!(":{s}+{l}"),
                (Some(s), None, None) => format!(":{s}+"),
                _ => String::new(),
            };
            return format!("{display_name} {short}{range}");
        }
    }

    if matches!(lower.as_str(), "glob" | "grep" | "grep_search" | "find_by_name") {
        if let Some(pat) = input_str(inp, &["pattern", "query", "Pattern", "Query"]) {
            let snippet = truncate_single_line(pat, 56);
            if !snippet.is_empty() {
                return format!("{display_name}: {snippet}");
            }
        }
    }

    if matches!(lower.as_str(), "webfetch" | "websearch" | "search_web") {
        if let Some(target) = input_str(inp, &["url", "query"]) {
            let snippet = truncate_single_line(target, 56);
            if !snippet.is_empty() {
                return format!("{display_name}: {snippet}");
            }
        }
    }

    if let Some(hint) = input_str(
        inp,
        &["command", "file_path", "path", "pattern", "query", "url"],
    ) {
        let snippet = truncate_single_line(hint, 56);
        if !snippet.is_empty() {
            return format!("{display_name}: {snippet}");
        }
    }

    display_name.to_string()
}

/// Build an argument-aware watchdog signature for headless CLI tool invocations (matching
/// `acp.rs`'s canonicalized JSON approach) so distinct `Bash` commands or advancing `Read`
/// slices never false-trigger the 4x loop watchdog while genuinely repeated calls still do.
pub fn format_headless_tool_signature(name: &str, input: Option<&Value>) -> Option<String> {
    let norm_name = name.trim().to_ascii_lowercase();
    let inp = input?;
    if inp.is_null() {
        return None;
    }
    let canon = canonicalize_headless_watchdog_json(inp);
    let input_str = serde_json::to_string(&canon).ok()?;
    if input_str.is_empty() || input_str == "{}" {
        return None;
    }
    Some(format!("{norm_name}|{input_str}"))
}

fn maybe_record_session_id(
    candidate: Option<&str>,
    observed_session_id: &mut Option<String>,
    sink: &TurnSink,
) {
    let Some(raw) = candidate.map(str::trim) else {
        return;
    };
    if raw.is_empty() || raw.starts_with("pending-") {
        return;
    }
    if observed_session_id.as_deref() == Some(raw) {
        return;
    }
    *observed_session_id = Some(raw.to_string());
    let _ = sink.control_tx.send(ControlEvent::SessionIdObserved {
        session_id: raw.to_string(),
    });
}

fn parse_headless_event(
    val: &Value,
    text: &mut String,
    final_result: &mut Option<String>,
    tool_latched: &mut bool,
    rate_limited_msg: &mut Option<String>,
    observed_session_id: &mut Option<String>,
    sink: &TurnSink,
) {
    // 1. `agy -p --output-format stream-json` events
    if let Some(ev) = val.get("event").and_then(|v| v.as_str()) {
        match ev {
            "step_update" => {
                if let Some(step) = val.get("step_update") {
                    let st = step.get("step_type").and_then(|v| v.as_str()).unwrap_or("");
                    if st == "agent_response" {
                        if let Some(delta) = step.get("text_delta").and_then(|v| v.as_str()) {
                            text.push_str(delta);
                            let _ = sink.view_tx.send(TurnView {
                                text: text.clone(),
                                active_tool: None,
                                updated_at: Some(Instant::now()),
                            });
                        }
                    } else if !st.is_empty() && st != "user_input" {
                        if !*tool_latched {
                            *tool_latched = true;
                            let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                        }
                        let base_name = st.replace('_', " ");
                        let step_input = step
                            .get("input")
                            .or_else(|| step.get("arguments"))
                            .or_else(|| step.get("args"));
                        let label = format_headless_tool_label(&base_name, step_input);
                        let signature = format_headless_tool_signature(&base_name, step_input);
                        let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                        let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                            label: label.clone(),
                            signature,
                        });
                        let _ = sink.view_tx.send(TurnView {
                            text: text.clone(),
                            active_tool: Some(label),
                            updated_at: Some(Instant::now()),
                        });
                    }
                }
            }
            "user" => {
                if let Some(blocks) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_array())
                {
                    for b in blocks {
                        if b.get("type").and_then(|t| t.as_str()) == Some("tool_result") {
                            let content_str = match b.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(arr)) => arr
                                    .iter()
                                    .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                _ => String::new(),
                            };
                            if let Some(detail) =
                                crate::bugs::detect_unknown_tau_subcommand_error(&content_str)
                            {
                                let _ = sink
                                    .control_tx
                                    .send(ControlEvent::HintDriftObserved { detail });
                            }
                        }
                    }
                }
            }
            "result" => {
                if let Some(res) = val.get("result") {
                    maybe_record_session_id(
                        res.get("conversation_id")
                            .and_then(|v| v.as_str())
                            .or_else(|| val.get("conversation_id").and_then(|v| v.as_str())),
                        observed_session_id,
                        sink,
                    );
                    if let Some(resp) = res.get("response").and_then(|v| v.as_str()) {
                        *final_result = Some(resp.to_string());
                    }
                    let status = res.get("status").and_then(|v| v.as_str()).unwrap_or("");
                    if status.eq_ignore_ascii_case("RATE_LIMITED") {
                        *rate_limited_msg = Some("agy rate limited".to_string());
                    }
                }
            }
            _ => {}
        }
        return;
    }

    // 2. `claude -p --output-format stream-json --verbose` events
    if let Some(ty) = val.get("type").and_then(|v| v.as_str()) {
        match ty {
            "system" => {
                maybe_record_session_id(
                    val.get("session_id").and_then(|v| v.as_str()),
                    observed_session_id,
                    sink,
                );
            }
            "assistant" => {
                maybe_record_session_id(
                    val.get("session_id").and_then(|v| v.as_str()),
                    observed_session_id,
                    sink,
                );
                if let Some(blocks) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_array())
                {
                    for b in blocks {
                        match b.get("type").and_then(|t| t.as_str()) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|s| s.as_str()) {
                                    text.push_str(t);
                                    let _ = sink.view_tx.send(TurnView {
                                        text: text.clone(),
                                        active_tool: None,
                                        updated_at: Some(Instant::now()),
                                    });
                                }
                            }
                            Some("tool_use") => {
                                if !*tool_latched {
                                    *tool_latched = true;
                                    let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                                }
                                let name = b
                                    .get("name")
                                    .and_then(|n| n.as_str())
                                    .unwrap_or("tool");
                                let tool_input = b.get("input");
                                let label = format_headless_tool_label(name, tool_input);
                                let signature = format_headless_tool_signature(name, tool_input);
                                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                                    label: label.clone(),
                                    signature,
                                });
                                let _ = sink.view_tx.send(TurnView {
                                    text: text.clone(),
                                    active_tool: Some(label),
                                    updated_at: Some(Instant::now()),
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            "user" => {
                if let Some(blocks) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_array())
                {
                    for b in blocks {
                        if b.get("type").and_then(|t| t.as_str()) == Some("tool_result") {
                            let content_str = match b.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(arr)) => arr
                                    .iter()
                                    .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                _ => String::new(),
                            };
                            if let Some(detail) =
                                crate::bugs::detect_unknown_tau_subcommand_error(&content_str)
                            {
                                let _ = sink
                                    .control_tx
                                    .send(ControlEvent::HintDriftObserved { detail });
                            }
                        }
                    }
                }
            }
            "result" => {
                maybe_record_session_id(
                    val.get("session_id").and_then(|v| v.as_str()),
                    observed_session_id,
                    sink,
                );
                if let Some(denials) = val.get("permission_denials").and_then(|d| d.as_array()) {
                    for d in denials {
                        let tool_name = d
                            .get("tool_name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let raw_input = d.get("tool_input").cloned().unwrap_or(Value::Null);
                        let _ = sink.control_tx.send(ControlEvent::ToolDenied {
                            tool_name,
                            raw_input,
                        });
                    }
                }
                let is_error = val.get("is_error").and_then(|b| b.as_bool()).unwrap_or(false);
                if let Some(res_text) = val.get("result").and_then(|r| r.as_str()) {
                    if is_error
                        && (res_text.to_ascii_lowercase().contains("rate")
                            || res_text.to_ascii_lowercase().contains("limit")
                            || res_text.to_ascii_lowercase().contains("quota"))
                    {
                        *rate_limited_msg = Some(res_text.to_string());
                    } else {
                        *final_result = Some(res_text.to_string());
                    }
                }
            }
            "item.completed" => {
                if let Some(item) = val.get("item") {
                    match item.get("type").and_then(|t| t.as_str()) {
                        Some("agent_message") => {
                            if let Some(t) = item.get("text").and_then(|s| s.as_str()) {
                                *final_result = Some(t.to_string());
                                let _ = sink.view_tx.send(TurnView {
                                    text: t.to_string(),
                                    active_tool: None,
                                    updated_at: Some(Instant::now()),
                                });
                            }
                        }
                        Some(kind @ ("command_execution" | "mcp_tool_call")) => {
                            if !*tool_latched {
                                *tool_latched = true;
                                let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                            }
                            let label = format_headless_tool_label(kind, Some(item));
                            let signature = format_headless_tool_signature(kind, Some(item));
                            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                            let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                                label: label.clone(),
                                signature,
                            });
                            let _ = sink.view_tx.send(TurnView {
                                text: text.clone(),
                                active_tool: Some(label),
                                updated_at: Some(Instant::now()),
                            });
                            let cmd_out = item
                                .get("aggregated_output")
                                .or_else(|| item.get("output"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if let Some(detail) =
                                crate::bugs::detect_unknown_tau_subcommand_error(cmd_out)
                            {
                                let _ = sink
                                    .control_tx
                                    .send(ControlEvent::HintDriftObserved { detail });
                            }
                        }
                        _ => {}
                    }
                }
            }
            "error" | "turn.failed" => {
                let msg = val
                    .get("message")
                    .and_then(|s| s.as_str())
                    .or_else(|| {
                        val.get("error")
                            .and_then(|e| e.get("message"))
                            .and_then(|s| s.as_str())
                    });
                if let Some(m) = msg {
                    let lower = m.to_ascii_lowercase();
                    if lower.contains("429")
                        || lower.contains("rate")
                        || lower.contains("quota")
                        || lower.contains("usage limit")
                    {
                        *rate_limited_msg = Some(m.to_string());
                    } else if final_result.is_none() && text.is_empty() {
                        *final_result = Some(format!("⚠️ CLI error: {m}"));
                    }
                }
            }
            _ => {}
        }
        return;
    }

    // 3. `codex exec --json` events (supports both legacy `msg.type` and newer `item.completed` JSONL)
    if let Some(msg) = val.get("msg") {
        match msg.get("type").and_then(|t| t.as_str()) {
            Some("agent_message") => {
                if let Some(m) = msg.get("message").and_then(|s| s.as_str()) {
                    *final_result = Some(m.to_string());
                    let _ = sink.view_tx.send(TurnView {
                        text: m.to_string(),
                        active_tool: None,
                        updated_at: Some(Instant::now()),
                    });
                }
            }
            Some("agent_message_delta") => {
                if let Some(delta) = msg.get("delta").and_then(|s| s.as_str()) {
                    text.push_str(delta);
                    let _ = sink.view_tx.send(TurnView {
                        text: text.clone(),
                        active_tool: None,
                        updated_at: Some(Instant::now()),
                    });
                }
            }
            Some("exec_command_begin") | Some("mcp_tool_call_begin") => {
                if !*tool_latched {
                    *tool_latched = true;
                    let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                }
                let tool_name = msg
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .unwrap_or("exec_command");
                let label = format_headless_tool_label(tool_name, Some(msg));
                let signature = format_headless_tool_signature(tool_name, Some(msg));
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: label.clone(),
                    signature,
                });
                let _ = sink.view_tx.send(TurnView {
                    text: text.clone(),
                    active_tool: Some(label),
                    updated_at: Some(Instant::now()),
                });
            }
            Some("error") => {
                if let Some(m) = msg.get("message").and_then(|s| s.as_str()) {
                    let lower = m.to_ascii_lowercase();
                    if lower.contains("429") || lower.contains("rate") || lower.contains("quota") {
                        *rate_limited_msg = Some(m.to_string());
                    } else if final_result.is_none() && text.is_empty() {
                        *final_result = Some(format!("⚠️ Codex error: {m}"));
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendKind;
    use serde_json::json;
    use tempfile::TempDir;
    use tokio::sync::{mpsc, watch};

    fn test_plan(ws: &Path, mode: AgyPermissionMode) -> ManagedClaudePlan {
        ManagedClaudePlan {
            profile_name: "test".to_string(),
            backend_id: "claude_test".to_string(),
            is_worker: false,
            mode,
            workspace: ws.to_path_buf(),
            extra_dirs: vec![],
            allow_rules: vec![],
            deny_rules: vec![],
            settings_path: None,
            settings_json: r#"{"disableAllHooks":true}"#.to_string(),
            strict_mcp_config: matches!(
                mode,
                AgyPermissionMode::Orchestrator | AgyPermissionMode::Locked
            ),
            restricted: mode == AgyPermissionMode::Locked,
            instruction_doc_path: None,
            auto_memory_dir: None,
        }
    }

    #[cfg(unix)]
    fn write_exec_script(path: &Path, content: &str) {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let tmp = path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
        let mut f = std::fs::File::create(&tmp).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.sync_all().unwrap();
        drop(f);
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    fn make_backend(cmd: String, args: Vec<String>) -> HeadlessCliBackend {
        HeadlessCliBackend::new(
            "claude_test".to_string(),
            BackendConfig {
                kind: BackendKind::HeadlessCli,
                command: cmd,
                args,
                protocol: Some("claude_stream_json".to_string()),
                acp_model: None,
                acp_thought_level: None,
                acp_mode: None,
                cooldown_secs_on_rate_limit: 60,
                daily_turn_budget: None,
                allowed_origins: vec!["telegram".to_string(), "delegate".to_string()],
                env: BTreeMap::new(),
                permissions: None,
                openrouter: None,
                models: Vec::new(),
            },
        )
    }

    #[test]
    fn claude_tool_use_watchdog_signatures_distinguish_args_and_catch_duplicates() {
        let (view_tx, _view_rx) = watch::channel(TurnView::default());
        let (control_tx, mut control_rx) = mpsc::unbounded_channel();
        let sink = TurnSink {
            view_tx,
            control_tx,
        };
        let mut text = String::new();
        let mut final_res = None;
        let mut tool_latched = false;
        let mut rl = None;
        let mut obs_sid = None;

        let cmds = [
            "ls -la",
            "git status",
            "cargo test --locked",
            "rg -n foo src/",
            "uname -a",
            "df -h",
        ];
        for c in cmds {
            let ev = json!({
                "type": "assistant",
                "message": {
                    "content": [{
                        "type": "tool_use",
                        "name": "Bash",
                        "input": { "command": c, "description": "run check" }
                    }]
                }
            });
            parse_headless_event(
                &ev,
                &mut text,
                &mut final_res,
                &mut tool_latched,
                &mut rl,
                &mut obs_sid,
                &sink,
            );
        }

        // Duplicate command with different description must yield the exact same signature.
        let dup_ev = json!({
            "type": "assistant",
            "message": {
                "content": [{
                    "type": "tool_use",
                    "name": "Bash",
                    "input": { "command": "ls -la", "description": "re-check listing" }
                }]
            }
        });
        parse_headless_event(
            &dup_ev,
            &mut text,
            &mut final_res,
            &mut tool_latched,
            &mut rl,
            &mut obs_sid,
            &sink,
        );

        let mut labels = Vec::new();
        let mut sigs = Vec::new();
        while let Ok(ev) = control_rx.try_recv() {
            if let ControlEvent::ToolLabelObserved { label, signature } = ev {
                labels.push(label);
                sigs.push(signature);
            }
        }

        assert_eq!(labels.len(), 7);
        assert_eq!(labels[0], "Bash: ls -la");
        assert_eq!(labels[2], "Bash: cargo test --locked");
        // All 6 distinct commands have distinct Some(...) signatures
        let unique_first_six: std::collections::HashSet<_> =
            sigs[..6].iter().map(|s| s.clone().expect("signature")).collect();
        assert_eq!(unique_first_six.len(), 6);
        // 7th event duplicates 1st command -> identical signature
        assert_eq!(sigs[6], sigs[0]);

        // Advancing Read slices have distinct labels and signatures.
        let r1 = format_headless_tool_signature(
            "Read",
            Some(&json!({"file_path": "/tmp/a/main.rs", "offset": 1, "limit": 50})),
        );
        let r2 = format_headless_tool_signature(
            "Read",
            Some(&json!({"file_path": "/tmp/a/main.rs", "offset": 51, "limit": 50})),
        );
        assert_ne!(r1, r2);
        assert_eq!(
            format_headless_tool_label(
                "Read",
                Some(&json!({"file_path": "/tmp/a/main.rs", "offset": 51, "limit": 50}))
            ),
            "Read a/main.rs:51+50"
        );
    }

    /// Live capture (Claude Code 2.1.311, `claude -p --output-format stream-json --verbose`,
    /// `--settings` with `deny: ["Read(//<tmp>/denied/**)"]`, a harmless Read of a dummy file):
    /// the real `result` line must surface the denial and reach tau's recovery decision.
    #[test]
    fn live_captured_claude_permission_denial_result_reaches_recovery() {
        use crate::agy_perms::OrchestratorToolDialect;
        use crate::session::{
            build_denied_call_signature, decide_denial_recovery_action,
            format_permission_denial_recovery_prompt, DenialRecoveryAction, DeniedToolCall,
        };

        let raw = include_str!("../../tests/fixtures/claude-2.1.311-permission-denial-result.json");
        let ev: Value = serde_json::from_str(raw.trim()).unwrap();
        let (view_tx, _view_rx) = watch::channel(TurnView::default());
        let (control_tx, mut control_rx) = mpsc::unbounded_channel();
        let sink = TurnSink {
            view_tx,
            control_tx,
        };
        let (mut text, mut final_res, mut tool_latched, mut rl, mut obs_sid) =
            (String::new(), None, false, None, None);
        parse_headless_event(
            &ev,
            &mut text,
            &mut final_res,
            &mut tool_latched,
            &mut rl,
            &mut obs_sid,
            &sink,
        );
        let mut calls = Vec::new();
        while let Ok(ev) = control_rx.try_recv() {
            if let ControlEvent::ToolDenied {
                tool_name,
                raw_input,
            } = ev
            {
                assert_eq!(tool_name, "Read");
                assert_eq!(
                    raw_input["file_path"],
                    "/private/tmp/tau-denytest.XXXX/denied/dummy.txt"
                );
                calls.push(DeniedToolCall {
                    title: tool_name.clone(),
                    reason: format!("`{tool_name}` denied by the generated permission rules"),
                    signature: build_denied_call_signature(&tool_name, "", &raw_input, &[]),
                    tool_name,
                });
            }
        }
        assert_eq!(calls.len(), 1);
        let mut seen = std::collections::HashSet::new();
        assert_eq!(
            decide_denial_recovery_action(true, 0, false, &calls, &mut seen),
            DenialRecoveryAction::RetryWithTools
        );
        let prompt = format_permission_denial_recovery_prompt(
            "main",
            true,
            &calls,
            OrchestratorToolDialect::Claude,
        );
        assert!(prompt.contains("`Read` denied"));
    }

    /// Claude Code 2.1.311 `result` event shape (stream-json). The `permission_denials` element
    /// schema in the installed CLI is `{tool_name: string, tool_use_id: string, tool_input:
    /// record<string, unknown>}`; path-scoped deny rules on Read/Edit/Write are included since
    /// 2.1.269. A denied turn that ends with empty text must reach tau's denial recovery.
    #[test]
    fn claude_result_permission_denials_trigger_orchestrator_denial_recovery() {
        use crate::agy_perms::OrchestratorToolDialect;
        use crate::session::{
            build_denied_call_signature, decide_denial_recovery_action,
            format_permission_denial_recovery_prompt, DenialRecoveryAction, DeniedToolCall,
        };

        let (view_tx, _view_rx) = watch::channel(TurnView::default());
        let (control_tx, mut control_rx) = mpsc::unbounded_channel();
        let sink = TurnSink {
            view_tx,
            control_tx,
        };
        let mut text = String::new();
        let mut final_res = None;
        let mut tool_latched = false;
        let mut rl = None;
        let mut obs_sid = None;

        let raw = r#"{"type":"result","subtype":"success","is_error":false,"duration_ms":5321,"duration_api_ms":4870,"num_turns":2,"result":"","stop_reason":"end_turn","session_id":"0b6f5a52-1c7e-4d0a-9a51-2f1f3c0d9e11","total_cost_usd":0.0123,"usage":{"input_tokens":12,"cache_creation_input_tokens":0,"cache_read_input_tokens":4096,"output_tokens":48,"server_tool_use":{"web_search_requests":0},"service_tier":"standard"},"modelUsage":{},"permission_denials":[{"tool_name":"Read","tool_use_id":"toolu_01AbCdEfGhIjKlMnOpQrStUv","tool_input":{"file_path":"/tmp/ws/.claude/denied/dummy.txt"}},{"tool_name":"Bash","tool_use_id":"toolu_01WxYzAbCdEfGhIjKlMnOpQr","tool_input":{"command":"cat /tmp/ws/.claude/denied/dummy.txt","description":"Read dummy file"}}],"terminal_reason":"completed","uuid":"5d1c2b8e-7f0a-4c3e-9b6d-8a2e4f1c0d77"}"#;
        let ev: Value = serde_json::from_str(raw).unwrap();
        parse_headless_event(
            &ev,
            &mut text,
            &mut final_res,
            &mut tool_latched,
            &mut rl,
            &mut obs_sid,
            &sink,
        );
        assert_eq!(final_res.as_deref(), Some(""));
        assert!(rl.is_none());

        let mut denials: Vec<(String, Value)> = Vec::new();
        while let Ok(ev) = control_rx.try_recv() {
            if let ControlEvent::ToolDenied {
                tool_name,
                raw_input,
            } = ev
            {
                denials.push((tool_name, raw_input));
            }
        }
        assert_eq!(denials.len(), 2, "{denials:?}");
        assert_eq!(denials[0].0, "Read");
        assert_eq!(
            denials[0].1["file_path"],
            "/tmp/ws/.claude/denied/dummy.txt"
        );
        assert_eq!(denials[1].0, "Bash");

        // Same mapping stream.rs applies to `ControlEvent::ToolDenied`.
        let calls: Vec<DeniedToolCall> = denials
            .iter()
            .map(|(tool_name, raw_input)| DeniedToolCall {
                title: tool_name.clone(),
                reason: format!("`{tool_name}` denied by the generated permission rules"),
                tool_name: tool_name.clone(),
                signature: build_denied_call_signature(tool_name, "", raw_input, &[]),
            })
            .collect();
        assert!(calls[0].signature.starts_with("read|"));
        assert_ne!(calls[0].signature, calls[1].signature);
        let mut seen = std::collections::HashSet::new();
        assert_eq!(
            decide_denial_recovery_action(true, 0, false, &calls, &mut seen),
            DenialRecoveryAction::RetryWithTools
        );
        let prompt = format_permission_denial_recovery_prompt(
            "main",
            true,
            &calls,
            OrchestratorToolDialect::Claude,
        );
        assert!(prompt.contains("`Read` denied by the generated permission rules"));
        assert!(prompt.contains("`Bash` call"));
        // Repeating the identical denied calls escalates to the plain-text-only nudge.
        assert_eq!(
            decide_denial_recovery_action(true, 1, false, &calls, &mut seen),
            DenialRecoveryAction::PlainTextOnlyNudge
        );

        // Older/partial result events without the field are tolerated.
        let bare = json!({"type": "result", "subtype": "success", "result": "ok"});
        parse_headless_event(
            &bare,
            &mut text,
            &mut final_res,
            &mut tool_latched,
            &mut rl,
            &mut obs_sid,
            &sink,
        );
        assert!(control_rx.try_recv().is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancel_emits_cancelled_stop_reason_not_fatal_error_on_exit_143() {
        let tmp = TempDir::new().unwrap();
        let script = tmp.path().join("mock-claude-cancel.sh");
        write_exec_script(
            &script,
            "#!/bin/sh\n\
             trap 'exit 143' TERM\n\
             echo '{\"type\":\"system\",\"subtype\":\"init\",\"session_id\":\"sess-cancel-1\"}'\n\
             sleep 30 &\n\
             wait $!\n",
        );

        let backend = Arc::new(make_backend(
            script.display().to_string(),
            vec!["-p".to_string()],
        ));
        let overrides = SessionOverrides {
            claude_plan: Some(test_plan(tmp.path(), AgyPermissionMode::Orchestrator)),
            ..Default::default()
        };
        let handle = backend
            .open_session("test", tmp.path(), None, &overrides, &BTreeMap::new())
            .await
            .unwrap();

        let (view_tx, _view_rx) = watch::channel(TurnView::default());
        let (control_tx, mut control_rx) = mpsc::unbounded_channel();
        let sink = TurnSink {
            view_tx,
            control_tx,
        };

        let b_run = Arc::clone(&backend);
        let h_run = handle.clone();
        let prompt_task = tokio::spawn(async move {
            b_run
                .prompt(
                    &h_run,
                    PromptInput {
                        text: "hello".to_string(),
                        attachments: vec![],
                    },
                    sink,
                )
                .await
        });

        // Wait until the script emits its init event (proving child is running and trapping TERM).
        let mut saw_sid = false;
        while let Some(ev) = control_rx.recv().await {
            if let ControlEvent::SessionIdObserved { session_id } = ev {
                assert_eq!(session_id, "sess-cancel-1");
                saw_sid = true;
                break;
            }
        }
        assert!(saw_sid);

        let cancelled = backend.cancel(&handle).await.unwrap();
        assert!(cancelled);

        let res = prompt_task.await.unwrap();
        assert!(res.is_ok(), "cancelled prompt must not return Err: {res:?}");

        let mut saw_cancelled_complete = false;
        let mut saw_fatal = false;
        while let Ok(ev) = control_rx.try_recv() {
            match ev {
                ControlEvent::TurnComplete { stop_reason, .. } => {
                    assert_eq!(stop_reason, StopReason::Cancelled);
                    saw_cancelled_complete = true;
                }
                ControlEvent::FatalError { .. } => {
                    saw_fatal = true;
                }
                _ => {}
            }
        }
        assert!(saw_cancelled_complete);
        assert!(!saw_fatal);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uncancelled_nonzero_exit_still_emits_fatal_error() {
        let tmp = TempDir::new().unwrap();
        let script = tmp.path().join("mock-claude-fail.sh");
        write_exec_script(&script, "#!/bin/sh\necho 'boom' >&2\nexit 143\n");

        let backend = make_backend(script.display().to_string(), vec!["-p".to_string()]);
        let overrides = SessionOverrides {
            claude_plan: Some(test_plan(tmp.path(), AgyPermissionMode::Orchestrator)),
            ..Default::default()
        };
        let handle = backend
            .open_session("test", tmp.path(), None, &overrides, &BTreeMap::new())
            .await
            .unwrap();

        let (view_tx, _view_rx) = watch::channel(TurnView::default());
        let (control_tx, mut control_rx) = mpsc::unbounded_channel();
        let sink = TurnSink {
            view_tx,
            control_tx,
        };

        let res = backend
            .prompt(
                &handle,
                PromptInput {
                    text: "hello".to_string(),
                    attachments: vec![],
                },
                sink,
            )
            .await;
        assert!(res.is_err());

        let mut saw_fatal = false;
        while let Ok(ev) = control_rx.try_recv() {
            if let ControlEvent::FatalError { message } = ev {
                assert!(message.contains("143"));
                saw_fatal = true;
            }
        }
        assert!(
            saw_fatal,
            "expected ControlEvent::FatalError for uncancelled non-zero exit; prompt result was {res:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn session_id_capture_triggers_resume_and_preserves_env() {
        let tmp = TempDir::new().unwrap();
        let args_log = tmp.path().join("args.log");
        let env_log = tmp.path().join("env.log");
        let script = tmp.path().join("mock-claude-resume.sh");
        write_exec_script(
            &script,
            &format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$*\" >> '{}'\n\
                 printf '%s|%s\\n' \"$TMPDIR\" \"$CUSTOM_PASS\" >> '{}'\n\
                 echo '{{\"type\":\"system\",\"subtype\":\"init\",\"session_id\":\"real-uuid-42\"}}'\n\
                 echo '{{\"type\":\"result\",\"subtype\":\"success\",\"session_id\":\"real-uuid-42\",\"result\":\"ok\"}}'\n",
                args_log.display(),
                env_log.display(),
            ),
        );

        let backend = make_backend(
            script.display().to_string(),
            vec![
                "-p".to_string(),
                "--output-format".to_string(),
                "stream-json".to_string(),
            ],
        );
        let mut env = BTreeMap::new();
        env.insert("TMPDIR".to_string(), "/tmp/custom-tmpdir".to_string());
        env.insert("CUSTOM_PASS".to_string(), "preserved-value".to_string());
        let overrides = SessionOverrides {
            claude_plan: Some(test_plan(tmp.path(), AgyPermissionMode::Orchestrator)),
            ..Default::default()
        };

        let handle = backend
            .open_session("test", tmp.path(), None, &overrides, &env)
            .await
            .unwrap();
        assert!(handle.vendor_session_id.starts_with("pending-"));

        // Turn 1: no --resume, captures real-uuid-42 and emits SessionIdObserved
        let (view_tx1, _) = watch::channel(TurnView::default());
        let (ctrl_tx1, mut ctrl_rx1) = mpsc::unbounded_channel();
        backend
            .prompt(
                &handle,
                PromptInput {
                    text: "turn one".to_string(),
                    attachments: vec![],
                },
                TurnSink {
                    view_tx: view_tx1,
                    control_tx: ctrl_tx1,
                },
            )
            .await
            .unwrap();

        let mut observed = Vec::new();
        while let Ok(ev) = ctrl_rx1.try_recv() {
            if let ControlEvent::SessionIdObserved { session_id } = ev {
                observed.push(session_id);
            }
        }
        assert_eq!(observed, vec!["real-uuid-42".to_string()]);

        // Turn 2: reuses same handle (even still carrying pending-*), backend maps it to --resume real-uuid-42!
        let (view_tx2, _) = watch::channel(TurnView::default());
        let (ctrl_tx2, _ctrl_rx2) = mpsc::unbounded_channel();
        backend
            .prompt(
                &handle,
                PromptInput {
                    text: "turn two".to_string(),
                    attachments: vec![],
                },
                TurnSink {
                    view_tx: view_tx2,
                    control_tx: ctrl_tx2,
                },
            )
            .await
            .unwrap();

        let logged_args = std::fs::read_to_string(&args_log).unwrap();
        let lines: Vec<&str> = logged_args.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(!lines[0].contains("--resume"));
        assert!(lines[1].contains("--resume=real-uuid-42"));
        assert!(lines[0].contains(" -- turn one"));
        assert!(lines[1].contains(" -- turn two"));

        let logged_env = std::fs::read_to_string(&env_log).unwrap();
        assert!(logged_env.contains("/tmp/custom-tmpdir|preserved-value"));

        // Closing via the updated real session ID must clean both forward and reverse maps + state.
        let mut closed_handle = handle.clone();
        closed_handle.vendor_session_id = "real-uuid-42".to_string();
        backend.close_session(&closed_handle).await.unwrap();
        assert!(backend.session_states.lock().await.is_empty());
        assert!(backend.resolved_session_ids.lock().await.is_empty());
        assert!(backend.reverse_session_ids.lock().await.is_empty());
        assert!(backend.epoch_observed_ids.lock().await.is_empty());
    }

    #[tokio::test]
    async fn claude_fails_closed_without_plan_and_rejects_invalid_resume_id() {
        let tmp = TempDir::new().unwrap();
        let backend = make_backend(
            "/nonexistent/claude".to_string(),
            vec!["-p".to_string(), "--dangerously-skip-permissions".to_string()],
        );

        // Missing claude_plan must fail closed in open_session and build_argv.
        assert!(backend
            .open_session(
                "test",
                tmp.path(),
                None,
                &SessionOverrides::default(),
                &BTreeMap::new()
            )
            .await
            .is_err());
        assert!(backend.build_argv("hi", None, None, None).is_err());

        // Invalid resume session IDs must be rejected.
        let overrides = SessionOverrides {
            claude_plan: Some(test_plan(tmp.path(), AgyPermissionMode::Orchestrator)),
            ..Default::default()
        };
        assert!(backend
            .open_session(
                "test",
                tmp.path(),
                Some("--dangerously-skip-permissions"),
                &overrides,
                &BTreeMap::new()
            )
            .await
            .is_err());
        assert!(backend
            .open_session(
                "test",
                tmp.path(),
                Some("-bad"),
                &overrides,
                &BTreeMap::new()
            )
            .await
            .is_err());
        assert!(backend
            .open_session(
                "test",
                tmp.path(),
                Some("id with spaces"),
                &overrides,
                &BTreeMap::new()
            )
            .await
            .is_err());
        assert!(is_valid_claude_session_id("abc_123-XYZ"));
        assert!(!is_valid_claude_session_id("pending-123"));

        // Concurrent handles resuming the same ID retain separate plans even if one closes.
        let mut h1_ov = overrides.clone();
        h1_ov.claude_plan = Some(test_plan(tmp.path(), AgyPermissionMode::Orchestrator));
        let mut h2_ov = overrides.clone();
        h2_ov.claude_plan = Some(test_plan(tmp.path(), AgyPermissionMode::Locked));

        let h1 = backend
            .open_session("p1", tmp.path(), Some("shared-id-1"), &h1_ov, &BTreeMap::new())
            .await
            .unwrap();
        let h2 = backend
            .open_session("p2", tmp.path(), Some("shared-id-1"), &h2_ov, &BTreeMap::new())
            .await
            .unwrap();
        backend.close_session(&h1).await.unwrap();
        let st2 = backend
            .resolve_session_state(h2.process_epoch)
            .await
            .expect("h2 state must survive h1 close");
        assert_eq!(st2.claude_plan.unwrap().mode, AgyPermissionMode::Locked);

        // Orchestrator/Locked argv strips unknown/widening flags and puts `--` before prompt.
        let widened_backend = make_backend(
            "/nonexistent/claude".to_string(),
            vec![
                "-p".to_string(),
                "--model".to_string(),
                "opus".to_string(),
                "--allowedTools".to_string(),
                "Bash".to_string(),
                "--mcp-config".to_string(),
                "evil.json".to_string(),
                "--dangerously-skip-permissions".to_string(),
            ],
        );
        let argv = widened_backend
            .build_argv(
                "--dangerously-skip-permissions",
                Some("valid-id_1"),
                Some(&test_plan(tmp.path(), AgyPermissionMode::Orchestrator)),
                Some("/tmp/s.json"),
            )
            .unwrap();
        let dd_pos = argv.iter().position(|a| a == "--").unwrap();
        assert_eq!(argv[dd_pos + 1], "--dangerously-skip-permissions");
        assert!(!argv[..dd_pos].contains(&"--allowedTools".to_string()));
        assert!(!argv[..dd_pos].contains(&"--mcp-config".to_string()));
        assert!(!argv[..dd_pos].contains(&"--dangerously-skip-permissions".to_string()));
        assert!(argv[..dd_pos].contains(&"--resume=valid-id_1".to_string()));

        // Verify --append-system-prompt-file is emitted before `--` on both fresh and resumed turns.
        let doc_path = tmp.path().join("AGENTS.md");
        std::fs::write(&doc_path, "# Rules\n").unwrap();
        let mut plan_with_doc = test_plan(tmp.path(), AgyPermissionMode::Orchestrator);
        plan_with_doc.instruction_doc_path = Some(doc_path.clone());
        let expected_doc = doc_path.display().to_string();
        for resume in [None, Some("valid-id_1")] {
            let argv_doc = widened_backend
                .build_argv("hello", resume, Some(&plan_with_doc), Some("/tmp/s.json"))
                .unwrap();
            let dd = argv_doc.iter().position(|a| a == "--").unwrap();
            assert!(
                argv_doc[..dd]
                    .windows(2)
                    .any(|w| w == ["--setting-sources", ""]),
                "must keep --setting-sources \"\" before `--`"
            );
            assert!(
                argv_doc[..dd]
                    .windows(2)
                    .any(|w| w[0] == "--append-system-prompt-file" && w[1] == expected_doc),
                "must emit --append-system-prompt-file before `--`, got {argv_doc:?}"
            );
        }

        // Stateless protocols (`browser_stream_json`, `plain_text`) must NEVER receive `--resume=...`.
        for proto in ["browser_stream_json", "plain_text"] {
            let cfg: BackendConfig = toml::from_str(&format!(
                r#"
kind = "headless_cli"
protocol = "{proto}"
command = "/nonexistent/tau-mbp-browser"
args = ["--stream-json"]
"#
            ))
            .unwrap();
            let stateless_backend = HeadlessCliBackend::new(format!("test_{proto}"), cfg);
            let argv_stateless = stateless_backend
                .build_argv("Open cart", Some("real-session-id"), None, None)
                .unwrap();
            assert!(
                !argv_stateless.iter().any(|a| a.starts_with("--resume")),
                "protocol '{proto}' must never emit --resume flag; got {argv_stateless:?}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn browser_stream_json_child_receives_tau_browser_cdp_url_env() {
        let tmp = TempDir::new().unwrap();
        let env_log = tmp.path().join("cdp_env.log");
        let script = tmp.path().join("fake-browser-cli");
        write_exec_script(
            &script,
            &format!(
                "#!/bin/sh\n\
                 printf '%s' \"$TAU_BROWSER_CDP_URL\" > '{}'\n\
                 echo '{{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"browser ok\"}}'\n",
                env_log.display(),
            ),
        );

        let cfg: BackendConfig = toml::from_str(&format!(
            r#"
kind = "headless_cli"
protocol = "browser_stream_json"
command = {:?}
args = ["--stream-json"]
"#,
            script.display().to_string(),
        ))
        .unwrap();
        let backend = HeadlessCliBackend::new("test_browser".to_string(), cfg);
        let mut env = BTreeMap::new();
        env.insert(
            crate::browser::BROWSER_CDP_URL_ENV.to_string(),
            "http://127.0.0.1:9334".to_string(),
        );

        let handle = backend
            .open_session("test", tmp.path(), None, &SessionOverrides::default(), &env)
            .await
            .unwrap();
        let (view_tx, _) = watch::channel(TurnView::default());
        let (ctrl_tx, _ctrl_rx) = mpsc::unbounded_channel();
        backend
            .prompt(
                &handle,
                PromptInput {
                    text: "Open example.com".to_string(),
                    attachments: vec![],
                },
                TurnSink {
                    view_tx,
                    control_tx: ctrl_tx,
                },
            )
            .await
            .unwrap();

        let observed = std::fs::read_to_string(&env_log).unwrap();
        assert_eq!(observed, "http://127.0.0.1:9334");
    }
}
