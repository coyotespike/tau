//! Headless stream-JSON CLI backend (`claude -p`, `agy -p`) for controlled fallback turns.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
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
use crate::config::{expand_tilde_str, BackendConfig};

const STDERR_RING_CAP: usize = 64 * 1024;

pub struct HeadlessCliBackend {
    id: String,
    config: BackendConfig,
    epoch_counter: AtomicU64,
    active_pgids: Mutex<HashMap<String, i32>>,
    session_job_ids: Mutex<HashMap<String, String>>,
}

impl HeadlessCliBackend {
    pub fn new(id: String, config: BackendConfig) -> Self {
        Self {
            id,
            config,
            epoch_counter: AtomicU64::new(1),
            active_pgids: Mutex::new(HashMap::new()),
            session_job_ids: Mutex::new(HashMap::new()),
        }
    }

    fn build_argv(&self, prompt: &str, resume_id: Option<&str>) -> Vec<String> {
        let protocol = self
            .config
            .protocol
            .as_deref()
            .unwrap_or("claude_stream_json");
        let mut args = self.config.args.clone();

        if protocol == "codex_jsonl" {
            // `codex exec --json --sandbox workspace-write --skip-git-repo-check "<prompt>"`
            if !args.iter().any(|a| a == "exec") {
                args.insert(0, "exec".to_string());
            }
            args.push(prompt.to_string());
            return args;
        }

        if let Some(sid) = resume_id {
            if !sid.is_empty() && !sid.starts_with("pending-") {
                args.push("--resume".to_string());
                args.push(sid.to_string());
            }
        }

        if protocol == "agy_stream_json" {
            if !args.iter().any(|a| a == "-p" || a == "--print") {
                args.insert(0, "-p".to_string());
            }
            if let Some(pos) = args.iter().position(|a| a == "-p" || a == "--print") {
                args.insert(pos + 1, prompt.to_string());
            } else {
                args.push("-p".to_string());
                args.push(prompt.to_string());
            }
        } else {
            // `claude -p "<prompt>" --output-format stream-json --verbose ...`
            if let Some(pos) = args.iter().position(|a| a == "-p" || a == "--print") {
                args.insert(pos + 1, prompt.to_string());
            } else {
                args.push("-p".to_string());
                args.push(prompt.to_string());
            }
        }
        args
    }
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
        let epoch = self.epoch_counter.fetch_add(1, Ordering::SeqCst);
        let (sid, resumed) = match resume_id {
            Some(existing) if !existing.is_empty() => (existing.to_string(), true),
            _ => (format!("pending-{}", uuid::Uuid::new_v4().simple()), false),
        };
        if let Some(job_id) = env.get(crate::jobs::JOB_ID_ENV) {
            self.session_job_ids
                .lock()
                .await
                .insert(sid.clone(), job_id.clone());
        }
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

        let resume_opt = if session.resumed {
            Some(session.vendor_session_id.as_str())
        } else {
            None
        };
        let cmd_path = expand_tilde_str(&self.config.command)?;
        let argv = self.build_argv(&prompt_text, resume_opt);

        let mut cmd = Command::new(&cmd_path);
        cmd.args(&argv)
            .current_dir(&session.workspace)
            .env_clear()
            .envs(&self.config.env)
            .env(
                crate::update::SERVICE_PID_ENV,
                std::process::id().to_string(),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Ok(home) = std::env::var("HOME") {
            cmd.env("HOME", home);
        }
        if let Ok(user) = std::env::var("USER") {
            cmd.env("USER", user);
        }
        if let Some(job_id) = self
            .session_job_ids
            .lock()
            .await
            .get(&session.vendor_session_id)
            .cloned()
        {
            cmd.env(crate::jobs::JOB_ID_ENV, job_id);
        }

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn headless CLI {}", cmd_path.display()))?;
        let pid = child.id().map(|p| p as i32);
        if let Some(pgid) = pid {
            self.active_pgids
                .lock()
                .await
                .insert(session.vendor_session_id.clone(), pgid);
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
                        parse_headless_event(
                            &val,
                            &mut text,
                            &mut final_result,
                            &mut tool_latched,
                            &mut rate_limited_msg,
                            &sink,
                        );
                    }
                }
            }
            line.clear();
        }

        let status = child.wait().await?;
        let _ = stderr_task.await;
        self.active_pgids
            .lock()
            .await
            .remove(&session.vendor_session_id);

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

        let response = final_result.unwrap_or(text).trim().to_string();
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
        let maybe_pgid = self
            .active_pgids
            .lock()
            .await
            .remove(&session.vendor_session_id);
        let Some(pgid) = maybe_pgid else {
            return Ok(false);
        };
        #[cfg(unix)]
        {
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGTERM);
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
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
        self.session_job_ids
            .lock()
            .await
            .remove(&session.vendor_session_id);
        Ok(())
    }

    async fn shutdown(&self) {
        self.session_job_ids.lock().await.clear();
        let pgids: Vec<i32> = self.active_pgids.lock().await.drain().map(|(_, p)| p).collect();
        #[cfg(unix)]
        for pgid in pgids {
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGTERM);
        }
    }
}

fn parse_headless_event(
    val: &Value,
    text: &mut String,
    final_result: &mut Option<String>,
    tool_latched: &mut bool,
    rate_limited_msg: &mut Option<String>,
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
                        let label = st.replace('_', " ");
                        let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                        let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                            label: label.clone(),
                            signature: None,
                        });
                        let _ = sink.view_tx.send(TurnView {
                            text: text.clone(),
                            active_tool: Some(label),
                            updated_at: Some(Instant::now()),
                        });
                    }
                }
            }
            "result" => {
                if let Some(res) = val.get("result") {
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
            "assistant" => {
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
                                    .unwrap_or("tool")
                                    .to_string();
                                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                                    label: name.clone(),
                                    signature: None,
                                });
                                let _ = sink.view_tx.send(TurnView {
                                    text: text.clone(),
                                    active_tool: Some(name),
                                    updated_at: Some(Instant::now()),
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            "result" => {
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
                        Some("command_execution") | Some("mcp_tool_call") => {
                            if !*tool_latched {
                                *tool_latched = true;
                                let _ = sink.control_tx.send(ControlEvent::ToolActivitySeen);
                            }
                            let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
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
                let _ = sink.control_tx.send(ControlEvent::ToolCallCounted);
                let _ = sink.control_tx.send(ControlEvent::ToolLabelObserved {
                    label: "codex tool".to_string(),
                    signature: None,
                });
                let _ = sink.view_tx.send(TurnView {
                    text: text.clone(),
                    active_tool: Some("codex tool".to_string()),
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
