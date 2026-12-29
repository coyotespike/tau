//! Custom typed JSON-RPC 2.0 ACP client (`agy acp --stdio`, etc.).
//!
//! Built directly against the verified Phase 0 wire traces (`docs/acp-wire-traces.md`):
//! - `clientCapabilities = { fs: { readTextFile: false, writeTextFile: false }, terminal: false }`
//! - Opaque `RequestId` (`Num | Str`) echoed verbatim (`agy acp` sends string `"1"`)
//! - `session/resume` preferred (0 replay notifications), `session/load` fallback suppresses replay
//! - Re-applies `session/set_config_option` (`model`, `thought_level`, `mode`) after new/resume/load
//! - Non-blocking demux reader (16 MiB line cap) + continuous 64 KiB stderr ring buffer
//! - `process_group(0)` + `kill_on_drop(true)` + `killpg` (`SIGTERM` -> 2s -> `SIGKILL`)

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{debug, info, warn};

use crate::backend::{
    AgentBackend, AsyncSessionEvent, BackendConfigCatalog, ConfigOptionChoice, ControlEvent,
    IdlePermissionRequest, PermissionDecision, PermissionOption, PromptInput, RequestId,
    SessionHandle, SessionOverrides, StopReason, TurnSink, TurnView, UsageStats,
};
use crate::config::{expand_tilde_str, BackendConfig};

const MAX_NDJSON_LINE_BYTES: usize = 16 * 1024 * 1024;
const STDERR_RING_CAPACITY_BYTES: usize = 64 * 1024;
const RPC_TIMEOUT_SECS: u64 = 45;
const CANCEL_WAIT_SECS: u64 = 5;

/// Wire deserialization types (exported for Phase 0 fixture CI tests).
pub mod wire {
    use super::*;

    #[derive(Debug, Clone, Deserialize)]
    pub struct InitializeResult {
        #[serde(rename = "protocolVersion")]
        pub protocol_version: u32,
        #[serde(rename = "agentCapabilities", default)]
        pub agent_capabilities: AgentCapabilities,
        #[serde(rename = "agentInfo", default)]
        pub agent_info: Option<AgentInfo>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct AgentInfo {
        pub name: Option<String>,
        pub version: Option<String>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct AgentCapabilities {
        #[serde(rename = "loadSession", default)]
        pub load_session: bool,
        #[serde(rename = "sessionCapabilities", default)]
        pub session_capabilities: SessionCapabilities,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct SessionCapabilities {
        #[serde(default)]
        pub resume: Option<Value>,
        #[serde(default)]
        pub load: Option<Value>,
        #[serde(default)]
        pub close: Option<Value>,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct SessionOpenResult {
        #[serde(rename = "sessionId")]
        pub session_id: String,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct SessionPromptResult {
        #[serde(rename = "stopReason", default)]
        pub stop_reason: String,
        #[serde(default)]
        pub usage: Option<UsageStats>,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct SessionUpdateParams {
        #[serde(rename = "sessionId")]
        pub session_id: String,
        pub update: SessionUpdateKind,
    }

    #[derive(Debug, Clone, Deserialize)]
    #[serde(tag = "sessionUpdate")]
    pub enum SessionUpdateKind {
        #[serde(rename = "agent_message_chunk")]
        AgentMessageChunk {
            #[serde(default)]
            content: Option<ContentChunk>,
        },
        #[serde(rename = "tool_call")]
        ToolCall {
            #[serde(rename = "toolCallId", default)]
            tool_call_id: Option<String>,
            #[serde(default)]
            id: Option<String>,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            kind: Option<String>,
            #[serde(default)]
            title: Option<String>,
            #[serde(default)]
            status: Option<String>,
            #[serde(rename = "rawInput", default)]
            raw_input: Value,
            #[serde(rename = "rawOutput", default)]
            raw_output: Value,
            #[serde(default)]
            locations: Vec<ToolLocation>,
        },
        #[serde(rename = "tool_call_update")]
        ToolCallUpdate {
            #[serde(rename = "toolCallId", default)]
            tool_call_id: Option<String>,
            #[serde(default)]
            id: Option<String>,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            kind: Option<String>,
            #[serde(default)]
            title: Option<String>,
            #[serde(default)]
            status: Option<String>,
            #[serde(rename = "rawInput", default)]
            raw_input: Value,
            #[serde(rename = "rawOutput", default)]
            raw_output: Value,
            #[serde(default)]
            locations: Vec<ToolLocation>,
        },
        #[serde(other)]
        Unknown,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct ContentChunk {
        #[serde(rename = "type", default)]
        pub kind: String,
        #[serde(default)]
        pub text: Option<String>,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct RequestPermissionParams {
        #[serde(rename = "sessionId")]
        pub session_id: String,
        #[serde(rename = "toolCall", default)]
        pub tool_call: PermissionToolCall,
        #[serde(default)]
        pub options: Vec<PermissionOption>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct PermissionToolCall {
        #[serde(rename = "toolCallId", default)]
        pub tool_call_id: Option<String>,
        #[serde(default)]
        pub name: Option<String>,
        #[serde(default)]
        pub kind: Option<String>,
        #[serde(default)]
        pub title: Option<String>,
        #[serde(rename = "rawInput", default)]
        pub raw_input: Value,
        #[serde(default)]
        pub locations: Vec<ToolLocation>,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct ToolLocation {
        pub path: String,
    }

    #[derive(Debug, Serialize)]
    pub struct PermissionOutcomeEnvelope {
        pub outcome: PermissionOutcome,
    }

    #[derive(Debug, Serialize)]
    #[serde(tag = "outcome", rename_all = "snake_case")]
    pub enum PermissionOutcome {
        Selected {
            #[serde(rename = "optionId")]
            option_id: String,
        },
        Cancelled,
    }
}

struct ActiveTurnState {
    sink: TurnSink,
    text: String,
    tool_latched: bool,
    seen_tool_call_ids: HashSet<String>,
    anonymous_tool_calls: u32,
    pending_perm_ids: Vec<RequestId>,
}

fn is_ephemeral_process_key(key: &str) -> bool {
    key.contains("::job:") || key.contains("::review:")
}

enum SessionModeState {
    /// Suppressing `session/update` history replay notifications during `session/load`.
    Loading,
    Active(ActiveTurnState),
    Idle,
}

struct AcpProcess {
    epoch: u64,
    pid: Option<u32>,
    child: Mutex<Child>,
    stdin_tx: mpsc::UnboundedSender<String>,
    next_id: AtomicI64,
    pending_rpcs: Arc<Mutex<HashMap<i64, oneshot::Sender<Result<Value>>>>>,
    sessions: Arc<Mutex<HashMap<String, SessionModeState>>>,
    idle_observers: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<AsyncSessionEvent>>>>,
    stderr_ring: Arc<Mutex<VecDeque<String>>>,
    supports_resume: bool,
    supports_load: bool,
    supports_close: bool,
    last_used: Arc<Mutex<Instant>>,
    dead: Arc<std::sync::atomic::AtomicBool>,
}

impl AcpProcess {
    async fn spawn(
        epoch: u64,
        command: &Path,
        args: &[String],
        cwd: &Path,
        env: &BTreeMap<String, String>,
        run_as_user: Option<&str>,
    ) -> Result<Arc<Self>> {
        if run_as_user.is_none() {
            std::fs::create_dir_all(cwd)
                .with_context(|| format!("failed to create workspace {}", cwd.display()))?;
        }

        let mut cmd = if let Some(user) = run_as_user {
            #[cfg(unix)]
            {
                let mut c = Command::new("/usr/bin/sudo");
                c.arg("-n")
                    .arg("-u")
                    .arg(user)
                    .arg("--")
                    .arg(command)
                    .args(args);
                if cwd.is_dir() && std::fs::read_dir(cwd).is_ok() {
                    c.current_dir(cwd);
                } else {
                    c.current_dir("/tmp");
                }
                c
            }
            #[cfg(not(unix))]
            {
                bail!("run_as_user ('{user}') is only supported on Unix platforms");
            }
        } else {
            let mut c = Command::new(command);
            c.args(args).current_dir(cwd);
            c
        };

        // TAU_SERVICE_PID lets a nested `tau update` detect it runs inside the service and
        // auto-detach its restart. On the sudo path it is set on sudo's own environment (like
        // `env` above) rather than forced via `--preserve-env`/`VAR=val`, which a restrictive
        // sudoers policy may reject; it survives only if sudoers keeps it (e.g. `env_keep`).
        cmd.env_clear()
            .envs(env)
            .env(
                crate::update::SERVICE_PID_ENV,
                std::process::id().to_string(),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Spawn in its own process group so killpg terminates grandchild MCP servers & shells (P0-10).
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        // On Linux (Pi 5), ensure ACP children receive SIGTERM if tau itself is SIGKILLed.
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(|| {
                nix::libc::prctl(nix::libc::PR_SET_PDEATHSIG, nix::libc::SIGTERM);
                Ok(())
            });
        }

        let mut child = crate::update::spawn_retrying_txtbsy(&mut cmd)
            .await
            .with_context(|| format!("failed to spawn ACP server {}", command.display()))?;
        let pid = child.id();
        let stdin = child.stdin.take().context("missing ACP child stdin")?;
        let stdout = child.stdout.take().context("missing ACP child stdout")?;
        let stderr = child.stderr.take().context("missing ACP child stderr")?;

        let (stdin_tx, stdin_rx) = mpsc::unbounded_channel::<String>();
        let pending_rpcs: Arc<Mutex<HashMap<i64, oneshot::Sender<Result<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let sessions: Arc<Mutex<HashMap<String, SessionModeState>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let idle_observers: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<AsyncSessionEvent>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let stderr_ring: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let last_used: Arc<Mutex<Instant>> = Arc::new(Mutex::new(Instant::now()));
        let dead = Arc::new(std::sync::atomic::AtomicBool::new(false));

        // Writer task
        tokio::spawn(run_stdin_writer(stdin, stdin_rx));

        // Continuous stderr drain task (prevents 64 KiB pipe deadlock)
        tokio::spawn(run_stderr_drain(stderr, Arc::clone(&stderr_ring)));

        // Non-blocking stdout demux reader task
        tokio::spawn(run_stdout_demux(
            epoch,
            stdout,
            stdin_tx.clone(),
            Arc::clone(&pending_rpcs),
            Arc::clone(&sessions),
            Arc::clone(&idle_observers),
            Arc::clone(&last_used),
            Arc::clone(&dead),
        ));

        let mut proc_handle = AcpProcess {
            epoch,
            pid,
            child: Mutex::new(child),
            stdin_tx,
            next_id: AtomicI64::new(1),
            pending_rpcs,
            sessions,
            idle_observers,
            stderr_ring,
            supports_resume: false,
            supports_load: false,
            supports_close: false,
            last_used,
            dead,
        };

        // Perform ACP `initialize` handshake with strict non-tool-executor capabilities (P0-4)
        let init_val = proc_handle
            .rpc_call(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": { "readTextFile": false, "writeTextFile": false },
                        "terminal": false
                    },
                    "clientInfo": { "name": "tau", "version": env!("CARGO_PKG_VERSION") }
                }),
                Duration::from_secs(RPC_TIMEOUT_SECS),
            )
            .await
            .context("ACP initialize handshake failed")?;

        let init: wire::InitializeResult =
            serde_json::from_value(init_val).context("failed to parse ACP initialize result")?;
        proc_handle.supports_resume = init.agent_capabilities.session_capabilities.resume.is_some();
        proc_handle.supports_load =
            init.agent_capabilities.load_session || init.agent_capabilities.session_capabilities.load.is_some();
        proc_handle.supports_close = init.agent_capabilities.session_capabilities.close.is_some();

        info!(
            epoch,
            pid = ?pid,
            server = ?init.agent_info.as_ref().and_then(|i| i.name.as_deref()),
            version = ?init.agent_info.as_ref().and_then(|i| i.version.as_deref()),
            supports_resume = proc_handle.supports_resume,
            supports_load = proc_handle.supports_load,
            "ACP process initialized"
        );

        Ok(Arc::new(proc_handle))
    }

    fn is_alive(&self) -> bool {
        !self.dead.load(Ordering::SeqCst)
    }

    async fn touch(&self) {
        *self.last_used.lock().await = Instant::now();
    }

    fn send_json(&self, val: &Value) -> Result<()> {
        let mut line = serde_json::to_string(val)?;
        line.push('\n');
        self.stdin_tx
            .send(line)
            .map_err(|_| anyhow!("ACP stdin channel closed (process dead)"))
    }

    async fn rpc_call(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        self.touch().await;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending_rpcs.lock().await.insert(id, tx);

        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(err) = self.send_json(&req) {
            self.pending_rpcs.lock().await.remove(&id);
            return Err(err);
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(anyhow!("ACP process exited while awaiting '{method}' response")),
            Err(_) => {
                self.pending_rpcs.lock().await.remove(&id);
                Err(anyhow!("ACP RPC '{method}' timed out after {}s", timeout.as_secs()))
            }
        }
    }

    async fn stderr_tail(&self) -> String {
        let ring = self.stderr_ring.lock().await;
        ring.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    async fn kill_process_group(&self) {
        self.dead.store(true, Ordering::SeqCst);
        #[cfg(unix)]
        if let Some(pid) = self.pid {
            let pgid = Pid::from_raw(pid as i32);
            let _ = killpg(pgid, Signal::SIGTERM);
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut child = self.child.lock().await;
            let mut reaped = false;
            while Instant::now() < deadline {
                if !reaped {
                    if let Ok(Some(_)) = child.try_wait() {
                        reaped = true;
                    }
                }
                // Check if any member of the process group (including grandchildren) still exists.
                if reaped && killpg(pgid, None).is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let _ = killpg(pgid, Signal::SIGKILL);
            if !reaped {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
            return;
        }
        let mut child = self.child.lock().await;
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

async fn run_stdin_writer(mut stdin: ChildStdin, mut rx: mpsc::UnboundedReceiver<String>) {
    while let Some(line) = rx.recv().await {
        if let Err(err) = stdin.write_all(line.as_bytes()).await {
            debug!(error = %err, "ACP stdin write closed");
            break;
        }
        let _ = stdin.flush().await;
    }
}

async fn run_stderr_drain(
    stderr: tokio::process::ChildStderr,
    ring: Arc<Mutex<VecDeque<String>>>,
) {
    let mut reader = BufReader::new(stderr);
    let mut line = String::new();
    let mut total_bytes = 0usize;
    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) => break,
            Ok(_) => {
                let redacted = redact_stderr_line(line.trim_end());
                let mut guard = ring.lock().await;
                total_bytes += redacted.len();
                guard.push_back(redacted);
                while total_bytes > STDERR_RING_CAPACITY_BYTES {
                    if let Some(old) = guard.pop_front() {
                        total_bytes = total_bytes.saturating_sub(old.len());
                    } else {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

fn redact_stderr_line(line: &str) -> String {
    // Avoid logging raw OAuth/Bearer tokens or auth URLs from child stderr (G4 / P2-8).
    let lower = line.to_ascii_lowercase();
    if lower.contains("bearer ")
        || lower.contains("token=")
        || lower.contains("access_token")
        || lower.contains("refresh_token")
        || lower.contains("code=")
    {
        return "[redacted sensitive stderr line]".to_string();
    }
    line.to_string()
}

fn wire_reject_or_cancel_outcome(options: &[PermissionOption]) -> wire::PermissionOutcome {
    match crate::approval::reject_or_cancel_decision(options) {
        PermissionDecision::Selected { option_id } => {
            wire::PermissionOutcome::Selected { option_id }
        }
        PermissionDecision::Cancelled => wire::PermissionOutcome::Cancelled,
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_stdout_demux(
    epoch: u64,
    stdout: tokio::process::ChildStdout,
    stdin_tx: mpsc::UnboundedSender<String>,
    pending_rpcs: Arc<Mutex<HashMap<i64, oneshot::Sender<Result<Value>>>>>,
    sessions: Arc<Mutex<HashMap<String, SessionModeState>>>,
    idle_observers: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<AsyncSessionEvent>>>>,
    last_used: Arc<Mutex<Instant>>,
    dead: Arc<std::sync::atomic::AtomicBool>,
) {
    let mut reader = BufReader::new(stdout);
    let mut buf = Vec::with_capacity(8192);

    loop {
        buf.clear();
        let bytes_read = match read_line_capped(&mut reader, &mut buf, MAX_NDJSON_LINE_BYTES).await {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) => {
                warn!(epoch, error = %err, "ACP stdout framing error; marking process dead");
                break;
            }
        };
        if bytes_read == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&buf);
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                warn!(epoch, error = %err, "ignoring unparseable ACP stdout JSON line");
                continue;
            }
        };

        let has_id = msg.get("id").is_some();
        let method = msg.get("method").and_then(|m| m.as_str());

        match (has_id, method) {
            // 1. Response to an outbound client->agent RPC
            (true, None) => {
                if let Some(id_num) = msg.get("id").and_then(|v| v.as_i64()) {
                    if let Some(tx) = pending_rpcs.lock().await.remove(&id_num) {
                        if let Some(err_obj) = msg.get("error") {
                            let code = err_obj.get("code").and_then(|c| c.as_i64()).unwrap_or(-1);
                            let emsg = err_obj
                                .get("message")
                                .and_then(|m| m.as_str())
                                .unwrap_or("unknown JSON-RPC error");
                            let _ = tx.send(Err(anyhow!("JSON-RPC error {code}: {emsg}")));
                        } else {
                            let _ = tx.send(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                }
            }

            // 2. Inbound agent->client RPC request (e.g. `session/request_permission`)
            (true, Some(req_method)) => {
                let req_id: RequestId = match msg
                    .get("id")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                {
                    Some(id) => id,
                    None => continue,
                };

                if req_method == "session/request_permission" {
                    let parsed: Result<wire::RequestPermissionParams, _> =
                        serde_json::from_value(msg.get("params").cloned().unwrap_or(Value::Null));
                    match parsed {
                        Ok(params) => {
                            let mut map = sessions.lock().await;
                            match map.get_mut(&params.session_id) {
                                Some(SessionModeState::Active(turn)) => {
                                    turn.tool_latched = true;
                                    turn.pending_perm_ids.push(req_id.clone());
                                    let _ = turn.sink.control_tx.send(ControlEvent::ToolActivitySeen);
                                    if let Some(ref cid) = params.tool_call.tool_call_id {
                                        if turn.seen_tool_call_ids.insert(cid.clone()) {
                                            let _ = turn.sink.control_tx.send(ControlEvent::ToolCallCounted);
                                        }
                                    } else if turn.seen_tool_call_ids.is_empty()
                                        && turn.anonymous_tool_calls == 0
                                    {
                                        turn.anonymous_tool_calls += 1;
                                        let _ = turn.sink.control_tx.send(ControlEvent::ToolCallCounted);
                                    }
                                    let _ = turn.sink.control_tx.send(ControlEvent::PermissionRequest {
                                        process_epoch: epoch,
                                        request_id: req_id,
                                        tool_name: params
                                            .tool_call
                                            .name
                                            .unwrap_or_else(|| "tool".to_string()),
                                        tool_kind: params
                                            .tool_call
                                            .kind
                                            .unwrap_or_else(|| "execute".to_string()),
                                        title: params
                                            .tool_call
                                            .title
                                            .unwrap_or_else(|| "Tool permission request".to_string()),
                                        raw_input: params.tool_call.raw_input,
                                        locations: params
                                            .tool_call
                                            .locations
                                            .into_iter()
                                            .map(|l| PathBuf::from(l.path))
                                            .collect(),
                                        options: params.options,
                                    });
                                }
                                Some(SessionModeState::Idle) => {
                                    drop(map);
                                    let fallback_options = params.options.clone();
                                    let obs = idle_observers
                                        .lock()
                                        .await
                                        .get(&params.session_id)
                                        .cloned();
                                    let forwarded = if let Some(obs_tx) = obs {
                                        *last_used.lock().await = Instant::now();
                                        obs_tx
                                            .send(AsyncSessionEvent::PermissionRequest {
                                                session_id: params.session_id.clone(),
                                                request_id: req_id.clone(),
                                                req: IdlePermissionRequest {
                                                    process_epoch: epoch,
                                                    tool_name: params
                                                        .tool_call
                                                        .name
                                                        .unwrap_or_else(|| "tool".to_string()),
                                                    tool_kind: params
                                                        .tool_call
                                                        .kind
                                                        .unwrap_or_else(|| "execute".to_string()),
                                                    title: params
                                                        .tool_call
                                                        .title
                                                        .unwrap_or_else(|| {
                                                            "Tool permission request".to_string()
                                                        }),
                                                    raw_input: params.tool_call.raw_input,
                                                    locations: params
                                                        .tool_call
                                                        .locations
                                                        .into_iter()
                                                        .map(|l| PathBuf::from(l.path))
                                                        .collect(),
                                                    options: params.options,
                                                },
                                            })
                                            .is_ok()
                                    } else {
                                        false
                                    };
                                    if !forwarded {
                                        // No active turn or idle observer; prefer reject_once over cancelled so agent never hangs.
                                        let reply = json!({
                                            "jsonrpc": "2.0",
                                            "id": req_id,
                                            "result": wire::PermissionOutcomeEnvelope {
                                                outcome: wire_reject_or_cancel_outcome(&fallback_options),
                                            }
                                        });
                                        let _ = stdin_tx.send(format!("{}\n", reply));
                                    }
                                }
                                Some(SessionModeState::Loading) | None => {
                                    // No active turn for this session; prefer reject_once over cancelled so agent never hangs.
                                    let reply = json!({
                                        "jsonrpc": "2.0",
                                        "id": req_id,
                                        "result": wire::PermissionOutcomeEnvelope {
                                            outcome: wire_reject_or_cancel_outcome(&params.options),
                                        }
                                    });
                                    let _ = stdin_tx.send(format!("{}\n", reply));
                                }
                            }
                        }
                        Err(err) => {
                            warn!(epoch, error = %err, "malformed session/request_permission params");
                            let reply = json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": { "code": -32602, "message": format!("Invalid params: {err}") }
                            });
                            let _ = stdin_tx.send(format!("{}\n", reply));
                        }
                    }
                } else {
                    // Reject unknown inbound requests (including fs/* and terminal/*) immediately with -32601 (P0-4).
                    debug!(epoch, method = req_method, "rejecting unsupported inbound ACP request with -32601");
                    let reply = json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32601, "message": format!("Method not found: {req_method}") }
                    });
                    let _ = stdin_tx.send(format!("{}\n", reply));
                }
            }

            // 3. Inbound notification (e.g. `session/update`)
            (false, Some("session/update")) => {
                let parsed: Result<wire::SessionUpdateParams, _> =
                    serde_json::from_value(msg.get("params").cloned().unwrap_or(Value::Null));
                if let Ok(upd) = parsed {
                    let mut map = sessions.lock().await;
                    match map.get_mut(&upd.session_id) {
                        // Suppress history replay notifications while `session/load` is pending (P0-8).
                        Some(SessionModeState::Loading) | None => {}
                        Some(SessionModeState::Idle) => {
                            drop(map);
                            let obs = idle_observers.lock().await.get(&upd.session_id).cloned();
                            if let Some(obs_tx) = obs {
                                match upd.update {
                                    wire::SessionUpdateKind::AgentMessageChunk { content } => {
                                        if let Some(chunk) = content.and_then(|c| c.text) {
                                            if !chunk.is_empty() {
                                                *last_used.lock().await = Instant::now();
                                                let _ = obs_tx.send(AsyncSessionEvent::MessageChunk {
                                                    session_id: upd.session_id,
                                                    text: chunk,
                                                });
                                            }
                                        }
                                    }
                                    wire::SessionUpdateKind::ToolCall {
                                        name,
                                        kind,
                                        title,
                                        raw_input,
                                        locations,
                                        ..
                                    }
                                    | wire::SessionUpdateKind::ToolCallUpdate {
                                        name,
                                        kind,
                                        title,
                                        raw_input,
                                        locations,
                                        ..
                                    } => {
                                        *last_used.lock().await = Instant::now();
                                        let label = format_acp_tool_label(
                                            name.as_deref(),
                                            kind.as_deref(),
                                            title.as_deref(),
                                            &raw_input,
                                            &locations,
                                        );
                                        let _ = obs_tx.send(AsyncSessionEvent::ToolActivity {
                                            session_id: upd.session_id,
                                            label,
                                        });
                                    }
                                    wire::SessionUpdateKind::Unknown => {}
                                }
                            }
                        }
                        Some(SessionModeState::Active(turn)) => match upd.update {
                            wire::SessionUpdateKind::AgentMessageChunk { content } => {
                                if let Some(chunk) = content.and_then(|c| c.text) {
                                    if !chunk.is_empty() {
                                        turn.text.push_str(&chunk);
                                        let _ = turn.sink.view_tx.send(TurnView {
                                            text: turn.text.clone(),
                                            active_tool: None,
                                            updated_at: Some(Instant::now()),
                                        });
                                    }
                                }
                            }
                            wire::SessionUpdateKind::ToolCall {
                                tool_call_id,
                                id,
                                name,
                                kind,
                                title,
                                status,
                                raw_input,
                                raw_output,
                                locations,
                            } => {
                                if !turn.tool_latched {
                                    turn.tool_latched = true;
                                    let _ = turn.sink.control_tx.send(ControlEvent::ToolActivitySeen);
                                }
                                let out_text = match &raw_output {
                                    Value::String(s) => s.as_str(),
                                    Value::Object(m) => m
                                        .get("stderr")
                                        .or_else(|| m.get("output"))
                                        .or_else(|| m.get("stdout"))
                                        .and_then(|v| v.as_str())
                                        .unwrap_or(""),
                                    _ => "",
                                };
                                if let Some(detail) =
                                    crate::bugs::detect_unknown_tau_subcommand_error(out_text)
                                {
                                    let _ = turn
                                        .sink
                                        .control_tx
                                        .send(ControlEvent::HintDriftObserved { detail });
                                }
                                let label = format_acp_tool_label(
                                    name.as_deref(),
                                    kind.as_deref(),
                                    title.as_deref(),
                                    &raw_input,
                                    &locations,
                                );
                                let signature = format_acp_tool_watchdog_signature(
                                    name.as_deref(),
                                    kind.as_deref(),
                                    title.as_deref(),
                                    &raw_input,
                                    &locations,
                                );
                                let is_new_call =
                                    if let Some(cid) = tool_call_id.or(id).filter(|s| !s.is_empty()) {
                                        turn.seen_tool_call_ids.insert(cid)
                                    } else {
                                        turn.anonymous_tool_calls += 1;
                                        true
                                    };
                                if is_new_call {
                                    let _ = turn.sink.control_tx.send(ControlEvent::ToolCallCounted);
                                    let _ = turn.sink.control_tx.send(ControlEvent::ToolLabelObserved {
                                        label: label.clone(),
                                        signature: Some(signature),
                                    });
                                }
                                let active_tool = match status.as_deref() {
                                    Some("completed") | Some("failed") => None,
                                    _ => Some(label),
                                };
                                let _ = turn.sink.view_tx.send(TurnView {
                                    text: turn.text.clone(),
                                    active_tool,
                                    updated_at: Some(Instant::now()),
                                });
                            }
                            wire::SessionUpdateKind::ToolCallUpdate {
                                tool_call_id,
                                id,
                                name,
                                kind,
                                title,
                                status,
                                raw_input,
                                raw_output,
                                locations,
                            } => {
                                if !turn.tool_latched {
                                    turn.tool_latched = true;
                                    let _ = turn.sink.control_tx.send(ControlEvent::ToolActivitySeen);
                                }
                                let out_text = match &raw_output {
                                    Value::String(s) => s.as_str(),
                                    Value::Object(m) => m
                                        .get("stderr")
                                        .or_else(|| m.get("output"))
                                        .or_else(|| m.get("stdout"))
                                        .and_then(|v| v.as_str())
                                        .unwrap_or(""),
                                    _ => "",
                                };
                                if let Some(detail) =
                                    crate::bugs::detect_unknown_tau_subcommand_error(out_text)
                                {
                                    let _ = turn
                                        .sink
                                        .control_tx
                                        .send(ControlEvent::HintDriftObserved { detail });
                                }
                                let label = format_acp_tool_label(
                                    name.as_deref(),
                                    kind.as_deref(),
                                    title.as_deref(),
                                    &raw_input,
                                    &locations,
                                );
                                let signature = format_acp_tool_watchdog_signature(
                                    name.as_deref(),
                                    kind.as_deref(),
                                    title.as_deref(),
                                    &raw_input,
                                    &locations,
                                );
                                if let Some(cid) = tool_call_id.or(id).filter(|s| !s.is_empty()) {
                                    if turn.seen_tool_call_ids.insert(cid) {
                                        let _ = turn.sink.control_tx.send(ControlEvent::ToolCallCounted);
                                        let _ = turn.sink.control_tx.send(
                                            ControlEvent::ToolLabelObserved {
                                                label: label.clone(),
                                                signature: Some(signature),
                                            },
                                        );
                                    }
                                }
                                let active_tool = match status.as_deref() {
                                    Some("completed") | Some("failed") => None,
                                    _ => Some(label),
                                };
                                let _ = turn.sink.view_tx.send(TurnView {
                                    text: turn.text.clone(),
                                    active_tool,
                                    updated_at: Some(Instant::now()),
                                });
                            }
                            wire::SessionUpdateKind::Unknown => {}
                        },
                    }
                }
            }

            // Ignore unknown notifications
            (false, _) => {}
        }
    }

    // Mark process dead and fail any in-flight RPCs cleanly
    dead.store(true, Ordering::SeqCst);
    let mut pending = pending_rpcs.lock().await;
    for (_, tx) in pending.drain() {
        let _ = tx.send(Err(anyhow!("ACP subprocess closed stdout unexpectedly")));
    }
}

async fn read_line_capped<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_bytes {
                bail!("ACP NDJSON frame exceeded {max_bytes} bytes");
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            return Ok(total + take);
        }
        let len = available.len();
        if total + len > max_bytes {
            bail!("ACP NDJSON frame exceeded {max_bytes} bytes");
        }
        buf.extend_from_slice(available);
        reader.consume(len);
        total += len;
    }
}

fn push_unique_choice(
    out: &mut Vec<ConfigOptionChoice>,
    seen: &mut HashSet<String>,
    value: &str,
    label: Option<&str>,
) {
    let trimmed_val = value.trim();
    if trimmed_val.is_empty() || !seen.insert(trimmed_val.to_string()) {
        return;
    }
    let clean_label = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed_val)
        .to_string();
    out.push(ConfigOptionChoice {
        value: trimmed_val.to_string(),
        label: clean_label,
    });
}

fn extract_option_choices(
    options: &[Value],
    out: &mut Vec<ConfigOptionChoice>,
    seen: &mut HashSet<String>,
) {
    for item in options {
        if let Some(s) = item.as_str() {
            push_unique_choice(out, seen, s, None);
            continue;
        }
        let Some(obj) = item.as_object() else {
            continue;
        };
        if let Some(nested) = obj.get("options").and_then(|v| v.as_array()) {
            extract_option_choices(nested, out, seen);
            continue;
        }
        let val = obj
            .get("value")
            .or_else(|| obj.get("modelId"))
            .or_else(|| obj.get("id"))
            .and_then(|v| v.as_str());
        let label = obj
            .get("name")
            .or_else(|| obj.get("label"))
            .or_else(|| obj.get("title"))
            .and_then(|v| v.as_str());
        if let Some(v) = val {
            push_unique_choice(out, seen, v, label);
        }
    }
}

/// Extract available models and thought levels from ACP `session/new`, `session/resume`,
/// `session/load`, or `session/set_config_option` result payloads.
pub fn parse_acp_config_catalog(val: &Value) -> BackendConfigCatalog {
    let mut models = Vec::new();
    let mut seen_models = HashSet::new();
    let mut thought_levels = Vec::new();
    let mut seen_levels = HashSet::new();

    if let Some(config_options) = val.get("configOptions").and_then(|v| v.as_array()) {
        for opt in config_options {
            let Some(obj) = opt.as_object() else {
                continue;
            };
            let id = obj
                .get("id")
                .or_else(|| obj.get("configId"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let category = obj
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let Some(opts) = obj.get("options").and_then(|v| v.as_array()) else {
                continue;
            };
            if id == "model" || category == "model" {
                extract_option_choices(opts, &mut models, &mut seen_models);
            } else if matches!(
                id.as_str(),
                "thought_level" | "effort" | "reasoning_effort" | "thinking_level"
            ) || category == "thought_level"
            {
                extract_option_choices(opts, &mut thought_levels, &mut seen_levels);
            }
        }
    }

    if let Some(avail_models) = val
        .get("models")
        .and_then(|m| m.get("availableModels"))
        .and_then(|v| v.as_array())
    {
        extract_option_choices(avail_models, &mut models, &mut seen_models);
    }

    BackendConfigCatalog {
        models,
        thought_levels,
    }
}

/// Manages warm `AcpProcess` instances for a configured ACP backend with LRU eviction.
pub struct AcpBackend {
    id: String,
    config: BackendConfig,
    max_warm_processes: usize,
    epoch_counter: AtomicU64,
    /// Keyed by `process_key` (defaults to `profile_name`; background jobs use `<profile>::job:<id>`)
    /// so distinct profiles and detached workers never share or evict each other's ACP subprocess.
    processes: Mutex<HashMap<String, Arc<AcpProcess>>>,
    /// Cached dynamic ACP config options (available models & thought levels) keyed by profile name
    /// plus `"*"` for the most recently observed catalog on this backend.
    config_catalogs: Mutex<HashMap<String, BackendConfigCatalog>>,
}

impl AcpBackend {
    pub fn new(id: String, config: BackendConfig, max_warm_processes: usize) -> Self {
        Self {
            id,
            config,
            max_warm_processes: max_warm_processes.max(1),
            epoch_counter: AtomicU64::new(1),
            processes: Mutex::new(HashMap::new()),
            config_catalogs: Mutex::new(HashMap::new()),
        }
    }

    async fn record_config_catalog(&self, profile_name: &str, val: &Value) {
        let parsed = parse_acp_config_catalog(val);
        if parsed.models.is_empty() && parsed.thought_levels.is_empty() {
            return;
        }
        let mut catalogs = self.config_catalogs.lock().await;
        for key in [profile_name.to_string(), "*".to_string()] {
            let entry = catalogs.entry(key).or_default();
            if !parsed.models.is_empty() {
                entry.models = parsed.models.clone();
            }
            if !parsed.thought_levels.is_empty() {
                entry.thought_levels = parsed.thought_levels.clone();
            }
        }
    }

    async fn ensure_process(
        &self,
        process_key: &str,
        workspace: &Path,
        env: &BTreeMap<String, String>,
        run_as_user: Option<&str>,
        args_override: Option<&[String]>,
    ) -> Result<Arc<AcpProcess>> {
        let is_ephemeral = is_ephemeral_process_key(process_key);
        {
            let mut map = self.processes.lock().await;
            if let Some(existing) = map.get(process_key) {
                if existing.is_alive() {
                    existing.touch().await;
                    return Ok(Arc::clone(existing));
                }
                map.remove(process_key);
            }

            // Enforce `max_warm_processes` via LRU eviction ONLY among non-ephemeral warm processes.
            // Detached `::job:` / `::review:` workers are bounded and torn down on close,
            // so they NEVER evict an interactive main-chat ACP process.
            if !is_ephemeral {
                let warm_count = map.keys().filter(|k| !is_ephemeral_process_key(k)).count();
                if warm_count >= self.max_warm_processes {
                    let mut oldest: Option<(String, Instant)> = None;
                    for (k, proc_ref) in map.iter() {
                        if is_ephemeral_process_key(k) {
                            continue;
                        }
                        let has_active_turn = proc_ref
                            .sessions
                            .lock()
                            .await
                            .values()
                            .any(|s| matches!(s, SessionModeState::Active(_)));
                        if has_active_turn {
                            continue;
                        }
                        let ts = *proc_ref.last_used.lock().await;
                        if oldest.as_ref().map(|(_, t)| ts < *t).unwrap_or(true) {
                            oldest = Some((k.clone(), ts));
                        }
                    }
                    if let Some((evict_key, _)) = oldest {
                        if let Some(evicted) = map.remove(&evict_key) {
                            info!(backend = %self.id, evicted_key = %evict_key, "evicting LRU warm ACP process");
                            tokio::spawn(async move {
                                evicted.kill_process_group().await;
                            });
                        }
                    }
                }
            }
        }

        let epoch = self.epoch_counter.fetch_add(1, Ordering::SeqCst);
        let cmd_path = expand_tilde_str(&self.config.command)?;
        let effective_args = args_override.unwrap_or(&self.config.args);
        let proc_handle = AcpProcess::spawn(
            epoch,
            &cmd_path,
            effective_args,
            workspace,
            env,
            run_as_user,
        )
        .await?;

        let mut map = self.processes.lock().await;
        if let Some(existing) = map.get(process_key) {
            if existing.is_alive() {
                existing.touch().await;
                let keep = Arc::clone(existing);
                drop(map);
                tokio::spawn(async move {
                    proc_handle.kill_process_group().await;
                });
                return Ok(keep);
            }
        }
        map.insert(process_key.to_string(), Arc::clone(&proc_handle));
        Ok(proc_handle)
    }

    async fn get_process(&self, process_key: &str) -> Result<Arc<AcpProcess>> {
        let map = self.processes.lock().await;
        map.get(process_key)
            .filter(|p| p.is_alive())
            .cloned()
            .ok_or_else(|| anyhow!("no live ACP process for key '{process_key}'"))
    }

    async fn apply_config_options(
        &self,
        profile_name: &str,
        proc_handle: &AcpProcess,
        session_id: &str,
        overrides: &SessionOverrides,
    ) {
        let model = overrides
            .model
            .as_deref()
            .or(self.config.acp_model.as_deref());
        let thought_level = overrides
            .thought_level
            .as_deref()
            .or(self.config.acp_thought_level.as_deref());
        let mode = overrides
            .mode
            .as_deref()
            .or(self.config.acp_mode.as_deref());

        for (config_id, maybe_val) in [
            ("model", model),
            ("thought_level", thought_level),
            ("mode", mode),
        ] {
            if let Some(val) = maybe_val {
                if !val.is_empty() {
                    match proc_handle
                        .rpc_call(
                            "session/set_config_option",
                            json!({
                                "sessionId": session_id,
                                "configId": config_id,
                                "value": val,
                            }),
                            Duration::from_secs(15),
                        )
                        .await
                    {
                        Ok(resp_val) => {
                            self.record_config_catalog(profile_name, &resp_val).await;
                        }
                        Err(err) => {
                            warn!(
                                backend = %self.id,
                                config_id,
                                value = val,
                                error = %err,
                                "failed to apply ACP session/set_config_option"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[async_trait]
impl AgentBackend for AcpBackend {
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
        let process_key = overrides
            .process_key
            .clone()
            .unwrap_or_else(|| profile_name.to_string());
        let proc_handle = self
            .ensure_process(
                &process_key,
                workspace,
                env,
                overrides.run_as_user.as_deref(),
                overrides.acp_args.as_deref(),
            )
            .await?;
        let cwd_str = workspace.to_string_lossy().to_string();

        if let Some(sid) = resume_id {
            // Prefer `session/resume` (0 replay notifications verified in Phase 0)
            if proc_handle.supports_resume {
                let res = proc_handle
                    .rpc_call(
                        "session/resume",
                        json!({
                            "sessionId": sid,
                            "cwd": cwd_str,
                            "mcpServers": [],
                        }),
                        Duration::from_secs(RPC_TIMEOUT_SECS),
                    )
                    .await;
                if let Ok(val) = res {
                    self.record_config_catalog(profile_name, &val).await;
                    let opened: wire::SessionOpenResult = serde_json::from_value(val)?;
                    proc_handle
                        .sessions
                        .lock()
                        .await
                        .insert(opened.session_id.clone(), SessionModeState::Idle);
                    self.apply_config_options(
                        profile_name,
                        &proc_handle,
                        &opened.session_id,
                        overrides,
                    )
                    .await;
                    return Ok(SessionHandle {
                        profile_name: profile_name.to_string(),
                        process_key,
                        backend_id: self.id.clone(),
                        process_epoch: proc_handle.epoch,
                        vendor_session_id: opened.session_id,
                        workspace: workspace.to_path_buf(),
                        resumed: true,
                    });
                }
            } else if proc_handle.supports_load {
                // Fallback: `session/load` with replay suppression while Loading (P0-8)
                proc_handle
                    .sessions
                    .lock()
                    .await
                    .insert(sid.to_string(), SessionModeState::Loading);
                let res = proc_handle
                    .rpc_call(
                        "session/load",
                        json!({
                            "sessionId": sid,
                            "cwd": cwd_str,
                            "mcpServers": [],
                        }),
                        Duration::from_secs(RPC_TIMEOUT_SECS),
                    )
                    .await;
                match res {
                    Ok(val) => {
                        self.record_config_catalog(profile_name, &val).await;
                        let opened: wire::SessionOpenResult = serde_json::from_value(val)?;
                        proc_handle
                            .sessions
                            .lock()
                            .await
                            .insert(opened.session_id.clone(), SessionModeState::Idle);
                        self.apply_config_options(
                            profile_name,
                            &proc_handle,
                            &opened.session_id,
                            overrides,
                        )
                        .await;
                        return Ok(SessionHandle {
                            profile_name: profile_name.to_string(),
                            process_key,
                            backend_id: self.id.clone(),
                            process_epoch: proc_handle.epoch,
                            vendor_session_id: opened.session_id,
                            workspace: workspace.to_path_buf(),
                            resumed: true,
                        });
                    }
                    Err(err) => {
                        proc_handle.sessions.lock().await.remove(sid);
                        warn!(backend = %self.id, session_id = sid, error = %err, "session/load failed; opening fresh session");
                    }
                }
            }
        }

        // Open brand-new session
        let val = proc_handle
            .rpc_call(
                "session/new",
                json!({
                    "cwd": cwd_str,
                    "mcpServers": [],
                }),
                Duration::from_secs(RPC_TIMEOUT_SECS),
            )
            .await
            .context("ACP session/new failed")?;
        self.record_config_catalog(profile_name, &val).await;
        let opened: wire::SessionOpenResult = serde_json::from_value(val)?;
        proc_handle
            .sessions
            .lock()
            .await
            .insert(opened.session_id.clone(), SessionModeState::Idle);
        self.apply_config_options(profile_name, &proc_handle, &opened.session_id, overrides)
            .await;

        Ok(SessionHandle {
            profile_name: profile_name.to_string(),
            process_key,
            backend_id: self.id.clone(),
            process_epoch: proc_handle.epoch,
            vendor_session_id: opened.session_id,
            workspace: workspace.to_path_buf(),
            resumed: false,
        })
    }

    async fn prompt(
        &self,
        session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()> {
        let proc_handle = self.get_process(&session.process_key).await?;
        if proc_handle.epoch != session.process_epoch {
            bail!("ACP process epoch changed before prompt submission");
        }

        let control_tx_clone = sink.control_tx.clone();
        {
            let mut map = proc_handle.sessions.lock().await;
            map.insert(
                session.vendor_session_id.clone(),
                SessionModeState::Active(ActiveTurnState {
                    sink,
                    text: String::new(),
                    tool_latched: false,
                    seen_tool_call_ids: HashSet::new(),
                    anonymous_tool_calls: 0,
                    pending_perm_ids: Vec::new(),
                }),
            );
        }

        let mut prompt_text = String::new();
        if !input.attachments.is_empty() {
            for p in &input.attachments {
                prompt_text.push_str(&format!("[Attached file saved locally at: {}]\n", p.display()));
            }
            prompt_text.push('\n');
        }
        prompt_text.push_str(&input.text);

        // Long timeout — turn_timeout_secs is enforced by SessionManager via `cancel()`.
        let rpc_res = proc_handle
            .rpc_call(
                "session/prompt",
                json!({
                    "sessionId": session.vendor_session_id,
                    "prompt": [{ "type": "text", "text": prompt_text }],
                }),
                Duration::from_secs(3600),
            )
            .await;

        let accumulated_text = {
            let mut map = proc_handle.sessions.lock().await;
            let text = match map.get(&session.vendor_session_id) {
                Some(SessionModeState::Active(turn)) => turn.text.clone(),
                _ => String::new(),
            };
            map.insert(session.vendor_session_id.clone(), SessionModeState::Idle);
            text
        };

        match rpc_res {
            Ok(val) => {
                if let Some((parsed_secs, summary)) =
                    detect_plain_text_rate_limit(&accumulated_text)
                {
                    let retry_after = parsed_secs.unwrap_or(self.config.cooldown_secs_on_rate_limit);
                    warn!(
                        backend = %self.id,
                        retry_after_secs = retry_after,
                        banner = %summary,
                        "classified plain-text ACP usage/rate-limit banner as RateLimited"
                    );
                    let _ = control_tx_clone.send(ControlEvent::RateLimited {
                        retry_after_secs: Some(retry_after),
                        message: summary,
                    });
                    return Ok(());
                }
                let parsed: wire::SessionPromptResult =
                    serde_json::from_value(val).unwrap_or(wire::SessionPromptResult {
                        stop_reason: "end_turn".to_string(),
                        usage: None,
                    });
                let _ = control_tx_clone.send(ControlEvent::TurnComplete {
                    final_text: accumulated_text,
                    stop_reason: StopReason::from(parsed.stop_reason.as_str()),
                    usage: parsed.usage,
                });
                Ok(())
            }
            Err(err) => {
                let stderr_tail = proc_handle.stderr_tail().await;
                let msg = format!("{err}");
                let combined = format!("{msg} {stderr_tail}");
                let lower = combined.to_ascii_lowercase();
                if lower.contains("429")
                    || lower.contains("resource_exhausted")
                    || lower.contains("quota")
                    || lower.contains("rate_limit")
                    || lower.contains("rate limit")
                    || lower.contains("usage limit")
                {
                    let retry_after = parse_rate_limit_reset_secs(&combined)
                        .unwrap_or(self.config.cooldown_secs_on_rate_limit);
                    let _ = control_tx_clone.send(ControlEvent::RateLimited {
                        retry_after_secs: Some(retry_after),
                        message: msg.clone(),
                    });
                } else {
                    let _ = control_tx_clone.send(ControlEvent::FatalError {
                        message: msg.clone(),
                    });
                }
                Err(err)
            }
        }
    }

    async fn respond_permission(
        &self,
        session: &SessionHandle,
        process_epoch: u64,
        request_id: &RequestId,
        decision: PermissionDecision,
    ) -> Result<()> {
        let proc_handle = self.get_process(&session.process_key).await?;
        if proc_handle.epoch != process_epoch {
            bail!(
                "stale permission epoch {} (live epoch is {})",
                process_epoch,
                proc_handle.epoch
            );
        }

        // Remove from pending list for this turn
        {
            let mut map = proc_handle.sessions.lock().await;
            if let Some(SessionModeState::Active(turn)) = map.get_mut(&session.vendor_session_id) {
                turn.pending_perm_ids.retain(|id| id != request_id);
            }
        }

        let outcome = match decision {
            PermissionDecision::Selected { option_id } => {
                wire::PermissionOutcome::Selected { option_id }
            }
            PermissionDecision::Cancelled => wire::PermissionOutcome::Cancelled,
        };
        let reply = json!({
            "jsonrpc": "2.0",
            "id": request_id,
            "result": wire::PermissionOutcomeEnvelope { outcome },
        });
        proc_handle.send_json(&reply)
    }

    async fn cancel(&self, session: &SessionHandle) -> Result<bool> {
        let proc_handle = match self.get_process(&session.process_key).await {
            Ok(p) if p.epoch == session.process_epoch => p,
            _ => return Ok(false),
        };

        // Step 1: Resolve all outstanding `session/request_permission` callbacks with `cancelled` (P0-7).
        let outstanding: Vec<RequestId> = {
            let mut map = proc_handle.sessions.lock().await;
            if let Some(SessionModeState::Active(turn)) = map.get_mut(&session.vendor_session_id) {
                std::mem::take(&mut turn.pending_perm_ids)
            } else {
                return Ok(false);
            }
        };
        for req_id in outstanding {
            let reply = json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": wire::PermissionOutcomeEnvelope {
                    outcome: wire::PermissionOutcome::Cancelled,
                }
            });
            let _ = proc_handle.send_json(&reply);
        }

        // Step 2: Send `session/cancel` notification (no id).
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": session.vendor_session_id },
        });
        let _ = proc_handle.send_json(&notif);

        // Step 3: Wait up to 5s for `session/prompt` to return cleanly; otherwise escalate to `killpg`.
        let deadline = Instant::now() + Duration::from_secs(CANCEL_WAIT_SECS);
        while Instant::now() < deadline {
            let is_active = matches!(
                proc_handle.sessions.lock().await.get(&session.vendor_session_id),
                Some(SessionModeState::Active(_))
            );
            if !is_active {
                return Ok(true);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        warn!(
            backend = %self.id,
            profile = %session.profile_name,
            process_key = %session.process_key,
            "ACP cancel exceeded 5s; escalating to killpg"
        );
        proc_handle.kill_process_group().await;
        self.processes.lock().await.remove(&session.process_key);
        Ok(true)
    }

    async fn set_config_option(
        &self,
        session: &SessionHandle,
        config_id: &str,
        value: &str,
    ) -> Result<()> {
        let proc_handle = self.get_process(&session.process_key).await?;
        let val = proc_handle
            .rpc_call(
                "session/set_config_option",
                json!({
                    "sessionId": session.vendor_session_id,
                    "configId": config_id,
                    "value": value,
                }),
                Duration::from_secs(15),
            )
            .await?;
        self.record_config_catalog(&session.profile_name, &val).await;
        Ok(())
    }

    async fn cached_config_catalog(&self, profile_name: &str) -> BackendConfigCatalog {
        let catalogs = self.config_catalogs.lock().await;
        catalogs
            .get(profile_name)
            .or_else(|| catalogs.get("*"))
            .cloned()
            .unwrap_or_default()
    }

    async fn close_session(&self, session: &SessionHandle) -> Result<()> {
        let maybe_proc = {
            let map = self.processes.lock().await;
            map.get(&session.process_key).cloned()
        };
        let Some(proc_handle) = maybe_proc else {
            return Ok(());
        };
        if proc_handle.epoch != session.process_epoch {
            return Ok(());
        }

        proc_handle
            .idle_observers
            .lock()
            .await
            .remove(&session.vendor_session_id);
        proc_handle
            .sessions
            .lock()
            .await
            .remove(&session.vendor_session_id);

        if proc_handle.is_alive() && proc_handle.supports_close {
            let _ = proc_handle
                .rpc_call(
                    "session/close",
                    json!({ "sessionId": session.vendor_session_id }),
                    Duration::from_secs(3),
                )
                .await;
        }

        // Immediately tear down ephemeral background-job / self-review ACP worker processes to keep RSS low.
        if is_ephemeral_process_key(&session.process_key) {
            let removed = {
                let mut map = self.processes.lock().await;
                if map
                    .get(&session.process_key)
                    .map(|p| p.epoch == session.process_epoch)
                    .unwrap_or(false)
                {
                    map.remove(&session.process_key)
                } else {
                    None
                }
            };
            if let Some(p) = removed {
                debug!(
                    backend = %self.id,
                    process_key = %session.process_key,
                    "tearing down ephemeral background job ACP process"
                );
                p.kill_process_group().await;
            }
        }
        Ok(())
    }

    async fn register_idle_observer(
        &self,
        session: &SessionHandle,
        tx: Option<mpsc::UnboundedSender<AsyncSessionEvent>>,
    ) -> Result<()> {
        let proc_handle = self.get_process(&session.process_key).await?;
        if proc_handle.epoch != session.process_epoch {
            bail!("ACP process epoch changed before registering idle observer");
        }
        let mut obs = proc_handle.idle_observers.lock().await;
        match tx {
            Some(sender) => {
                obs.insert(session.vendor_session_id.clone(), sender);
            }
            None => {
                obs.remove(&session.vendor_session_id);
            }
        }
        Ok(())
    }

    async fn reap_idle(&self, idle_ttl_secs: u64) -> usize {
        if idle_ttl_secs == 0 {
            return 0;
        }
        let cutoff = Duration::from_secs(idle_ttl_secs);
        let mut to_kill = Vec::new();
        {
            let mut map = self.processes.lock().await;
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                if let Some(proc_ref) = map.get(&k) {
                    let has_active_turn = proc_ref
                        .sessions
                        .lock()
                        .await
                        .values()
                        .any(|s| matches!(s, SessionModeState::Active(_)));
                    let elapsed = proc_ref.last_used.lock().await.elapsed();
                    if !has_active_turn && elapsed >= cutoff {
                        if let Some(p) = map.remove(&k) {
                            to_kill.push((k, p));
                        }
                    }
                }
            }
        }
        let count = to_kill.len();
        for (profile, proc_ref) in to_kill {
            info!(backend = %self.id, profile, "reaping idle warm ACP process");
            proc_ref.kill_process_group().await;
        }
        count
    }

    async fn shutdown(&self) {
        let drained: Vec<Arc<AcpProcess>> = {
            let mut map = self.processes.lock().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for p in drained {
            p.kill_process_group().await;
        }
    }
}

fn compact_tool_detail(raw: &str, max_chars: usize) -> String {
    let first_non_empty = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let collapsed: String = first_non_empty
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.chars().count() > max_chars {
        let cut: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    } else {
        collapsed
    }
}

fn compact_tool_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let parts: Vec<&str> = trimmed
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    match parts.len() {
        0 => trimmed.to_string(),
        1 => parts[0].to_string(),
        n => format!("{}/{}", parts[n - 2], parts[n - 1]),
    }
}

fn extract_raw_input_str<'a>(raw_input: &'a Value, keys: &[&str]) -> Option<&'a str> {
    let obj = raw_input.as_object()?;
    for key in keys {
        if let Some(s) = obj.get(*key).and_then(|v| v.as_str()).map(str::trim) {
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn extract_raw_input_u64(raw_input: &Value, keys: &[&str]) -> Option<u64> {
    let obj = raw_input.as_object()?;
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

fn extract_read_range_suffix(raw_input: &Value) -> Option<String> {
    let start = extract_raw_input_u64(
        raw_input,
        &[
            "StartLine",
            "start_line",
            "startLine",
            "line_start",
            "from_line",
            "offset",
        ],
    );
    let end = extract_raw_input_u64(
        raw_input,
        &["EndLine", "end_line", "endLine", "line_end", "to_line"],
    );
    let limit = extract_raw_input_u64(raw_input, &["limit", "num_lines", "line_count", "max_lines"]);
    let byte_offset = extract_raw_input_u64(raw_input, &["ByteOffset", "byte_offset", "byteOffset"])
        .filter(|&b| b > 0);

    let mut range = match (start, end, limit) {
        (Some(s), Some(e), _) => format!(":{s}-{e}"),
        (Some(s), None, Some(lim)) => format!(":{s}+{lim}"),
        (Some(s), None, None) => format!(":{s}+"),
        (None, Some(e), _) => format!(":1-{e}"),
        (None, None, _) => String::new(),
    };
    if let Some(bo) = byte_offset {
        range.push_str(&format!("@{bo}"));
    }
    if range.is_empty() {
        None
    } else {
        Some(range)
    }
}

fn canonicalize_watchdog_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "WaitMsBeforeAsync" | "NotificationTimeoutSeconds" | "wait_ms" | "timeout_ms"
                ) {
                    continue;
                }
                sorted.insert(k.clone(), canonicalize_watchdog_json(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_watchdog_json).collect()),
        other => other.clone(),
    }
}

/// Build an argument-aware signature for the ACP loop watchdog so advancing `read_file`
/// slices (distinct `StartLine`/`EndLine`/`ByteOffset`/`offset`/`limit`), distinct edits,
/// or distinct long commands never false-trigger loop warnings while genuinely repeated
/// identical tool calls are still caught reliably.
pub fn format_acp_tool_watchdog_signature(
    name: Option<&str>,
    kind: Option<&str>,
    title: Option<&str>,
    raw_input: &Value,
    locations: &[wire::ToolLocation],
) -> String {
    let norm_name = name.unwrap_or("").trim().to_ascii_lowercase();
    let norm_kind = kind.unwrap_or("").trim().to_ascii_lowercase();
    let norm_title = title.unwrap_or("").trim().to_ascii_lowercase();
    let locs: Vec<String> = locations
        .iter()
        .map(|l| l.path.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let canon_input = canonicalize_watchdog_json(raw_input);
    let input_str = if canon_input.is_null() {
        String::new()
    } else {
        serde_json::to_string(&canon_input).unwrap_or_default()
    };
    if norm_name.is_empty()
        && norm_kind.is_empty()
        && locs.is_empty()
        && (input_str.is_empty() || input_str == "{}")
    {
        return format_acp_tool_label(name, kind, title, raw_input, locations)
            .trim()
            .to_ascii_lowercase();
    }
    format!(
        "{norm_name}|{norm_kind}|{norm_title}|{}|{input_str}",
        locs.join(",")
    )
}

/// Parse a relative reset/retry duration (e.g. `Resets in 2h 15m`, `Try again in 45 minutes`,
/// `Retry after 90s`, `Wait 1 hour and 30 minutes`) from a quota/rate-limit banner.
///
/// Ignores quota window descriptions like `"5-hour third-party usage limit"` that are not
/// introduced by a reset/retry cue phrase. Clamps parsed values to `[5, 86_400]` seconds.
pub fn parse_rate_limit_reset_secs(text: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    const CUES: [&str; 10] = [
        "resets in ",
        "reset in ",
        "try again in ",
        "retry in ",
        "retry after ",
        "retry-after: ",
        "retry-after ",
        "available in ",
        "wait for ",
        "wait ",
    ];

    for cue in CUES {
        let mut search_from = 0usize;
        while let Some(rel_idx) = lower[search_from..].find(cue) {
            let start = search_from + rel_idx + cue.len();
            let tail = &lower[start..];
            let clause = tail
                .split(['\n', '.', ';', '!', '?'])
                .next()
                .unwrap_or(tail);
            let clause = if clause.len() > 64 {
                let mut end = 64;
                while !clause.is_char_boundary(end) {
                    end -= 1;
                }
                &clause[..end]
            } else {
                clause
            };
            if let Some(secs) = parse_duration_clause_secs(clause) {
                return Some(secs.clamp(5, 86_400));
            }
            search_from = start;
        }
    }
    None
}

fn parse_duration_clause_secs(clause: &str) -> Option<u64> {
    let mut total: u64 = 0;
    let mut matched_any = false;
    let mut rest = clause.trim_start_matches(|c: char| c.is_whitespace() || c == '~' || c == ':');

    while !rest.is_empty() {
        if let Some(after_approx) = rest
            .strip_prefix("about ")
            .or_else(|| rest.strip_prefix("around "))
            .or_else(|| rest.strip_prefix("approximately "))
            .or_else(|| rest.strip_prefix("and "))
        {
            rest = after_approx.trim_start();
            continue;
        }
        let digit_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digit_len == 0 {
            break;
        }
        let num: u64 = rest[..digit_len].parse().ok()?;
        let after_num = rest[digit_len..].trim_start();
        let unit_len = after_num
            .bytes()
            .take_while(|b| b.is_ascii_alphabetic())
            .count();
        if unit_len == 0 {
            break;
        }
        let unit = &after_num[..unit_len];
        let mult: u64 = match unit {
            "d" | "day" | "days" => 86_400,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3_600,
            "m" | "min" | "mins" | "minute" | "minutes" => 60,
            "s" | "sec" | "secs" | "second" | "seconds" => 1,
            _ => break,
        };
        total = total.saturating_add(num.saturating_mul(mult));
        matched_any = true;
        rest = after_num[unit_len..].trim_start_matches(|c: char| c.is_whitespace() || c == ',');
    }

    if matched_any && total > 0 {
        Some(total)
    } else {
        None
    }
}

/// Detect when an ACP backend (notably `agy acp`) returns a normal JSON-RPC `end_turn` result
/// whose plain-text body is actually a third-party/provider usage or rate-limit banner
/// (e.g. `"5-hour third-party usage limit reached. Switch to Gemini models or wait for your limit to reset."`).
///
/// Returns `Some((optional_parsed_reset_secs, compact_summary))` when classified as rate-limited.
pub fn detect_plain_text_rate_limit(text: &str) -> Option<(Option<u64>, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > 1200 || trimmed.lines().count() > 12 {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();

    let is_third_party_banner = lower.contains("third-party usage limit")
        || lower.contains("third party usage limit")
        || lower.contains("wait for your limit to reset")
        || (lower.contains("switch to gemini models")
            && (lower.contains("limit") || lower.contains("quota") || lower.contains("reset")));

    let is_usage_limit_banner = (lower.contains("usage limit reached")
        || lower.contains("usage limit exceeded")
        || lower.contains("hourly usage limit")
        || lower.contains("5-hour limit"))
        && (lower.contains("reset")
            || lower.contains("try again")
            || lower.contains("switch to")
            || lower.contains("wait")
            || lower.contains("quota"));

    let is_short_quota_banner = trimmed.len() <= 320
        && trimmed.lines().count() <= 5
        && (lower.contains("rate limit exceeded")
            || lower.contains("rate limit reached")
            || lower.contains("quota exceeded")
            || lower.contains("quota limit reached")
            || lower.contains("model quota reached")
            || lower.contains("quota exhausted")
            || lower.contains("out of quota")
            || lower.contains("weekly limit reached")
            || lower.contains("daily limit reached")
            || lower.contains("credits exhausted")
            || lower.contains("out of credits")
            || lower.contains("resource_exhausted"));

    if !(is_third_party_banner || is_usage_limit_banner || is_short_quota_banner) {
        return None;
    }

    let retry_after = parse_rate_limit_reset_secs(trimmed);
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    let summary = if collapsed.chars().count() > 160 {
        let cut: String = collapsed.chars().take(159).collect();
        format!("{cut}…")
    } else {
        collapsed
    };
    Some((retry_after, summary))
}

/// Format an ACP `tool_call` / `tool_call_update` payload into a concise 1-line human activity
/// label (e.g. `"running cargo test"`, `"editing src/jobs.rs"`, `"reading README.md:1-800"`).
pub fn format_acp_tool_label(
    name: Option<&str>,
    kind: Option<&str>,
    title: Option<&str>,
    raw_input: &Value,
    locations: &[wire::ToolLocation],
) -> String {
    let name_clean = name.map(str::trim).filter(|s| !s.is_empty());
    let kind_clean = kind.map(str::trim).filter(|s| !s.is_empty());
    let title_clean = title.map(str::trim).filter(|s| !s.is_empty());
    let summary_clean = extract_raw_input_str(raw_input, &["toolSummary", "summary", "description"]);
    let cmd_clean = extract_raw_input_str(raw_input, &["CommandLine", "command", "cmd"]);
    let path_clean = locations
        .first()
        .map(|l| l.path.trim())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            extract_raw_input_str(
                raw_input,
                &["Path", "TargetFile", "path", "file_path", "target_file"],
            )
        });

    let lower_name = name_clean.map(|s| s.to_ascii_lowercase());
    let lower_kind = kind_clean.map(|s| s.to_ascii_lowercase());

    let is_exec = matches!(
        lower_name.as_deref(),
        Some("run_command" | "bash" | "shell" | "terminal" | "execute")
    ) || lower_kind.as_deref() == Some("execute");
    if is_exec {
        if let Some(cmd) = cmd_clean {
            return format!("running {}", compact_tool_detail(cmd, 64));
        }
        if let Some(t) = title_clean {
            if lower_name.as_deref() != Some(t.to_ascii_lowercase().as_str()) {
                let d = compact_tool_detail(t, 64);
                if d.to_ascii_lowercase().starts_with("running ") {
                    return d;
                }
                return format!("running {d}");
            }
        }
        if let Some(s) = summary_clean {
            return compact_tool_detail(s, 72);
        }
        return "running command".to_string();
    }

    let is_edit = matches!(
        lower_name.as_deref(),
        Some(
            "edit_file"
                | "write_file"
                | "replace_file_content"
                | "multi_replace_file_content"
                | "write_to_file"
                | "apply_patch"
        )
    ) || lower_kind.as_deref() == Some("edit");
    if is_edit {
        if let Some(p) = path_clean {
            let short = compact_tool_path(p);
            if !short.is_empty() {
                return format!("editing {short}");
            }
        }
        if let Some(t) = title_clean {
            return compact_tool_detail(t, 72);
        }
        return "editing file".to_string();
    }

    let is_read = matches!(
        lower_name.as_deref(),
        Some("read_file" | "view_file" | "view_file_outline" | "view_code_item")
    ) || lower_kind.as_deref() == Some("read");
    if is_read {
        if let Some(p) = path_clean {
            let short = compact_tool_path(p);
            if !short.is_empty() {
                if let Some(range) = extract_read_range_suffix(raw_input) {
                    return format!("reading {short}{range}");
                }
                return format!("reading {short}");
            }
        }
        if let Some(t) = title_clean {
            return compact_tool_detail(t, 72);
        }
        return "reading file".to_string();
    }

    if let Some(t) = title_clean {
        return compact_tool_detail(t, 72);
    }
    if let Some(s) = summary_clean {
        return compact_tool_detail(s, 72);
    }
    if let Some(n) = name_clean {
        return compact_tool_detail(n, 72);
    }
    "Running tool".to_string()
}

#[cfg(test)]
mod tool_label_tests {
    use super::*;

    #[test]
    fn format_acp_tool_label_formats_exec_edit_read_and_fallback() {
        let exec = format_acp_tool_label(
            Some("run_command"),
            Some("execute"),
            Some("run_command"),
            &json!({ "CommandLine": "cargo test --locked" }),
            &[],
        );
        assert_eq!(exec, "running cargo test --locked");

        let edit = format_acp_tool_label(
            Some("edit_file"),
            Some("edit"),
            None,
            &json!({ "Path": "/workspace/project/src/jobs.rs" }),
            &[],
        );
        assert_eq!(edit, "editing src/jobs.rs");

        let read = format_acp_tool_label(
            Some("read_file"),
            Some("read"),
            None,
            &json!({}),
            &[wire::ToolLocation {
                path: "/workspace/project/README.md".to_string(),
            }],
        );
        assert_eq!(read, "reading project/README.md");

        let read_slice = format_acp_tool_label(
            Some("read_file"),
            Some("read"),
            None,
            &json!({
                "Path": "/workspace/project/src/session.rs",
                "StartLine": 801,
                "EndLine": 1600
            }),
            &[],
        );
        assert_eq!(read_slice, "reading src/session.rs:801-1600");

        let sig_slice_a = format_acp_tool_watchdog_signature(
            Some("read_file"),
            Some("read"),
            Some("Read file"),
            &json!({ "Path": "/workspace/src/session.rs", "StartLine": 1, "EndLine": 800 }),
            &[],
        );
        let sig_slice_b = format_acp_tool_watchdog_signature(
            Some("read_file"),
            Some("read"),
            Some("Read file"),
            &json!({ "Path": "/workspace/src/session.rs", "StartLine": 801, "EndLine": 1600 }),
            &[],
        );
        let sig_slice_a_dup = format_acp_tool_watchdog_signature(
            Some("read_file"),
            Some("read"),
            Some("Read file"),
            &json!({ "EndLine": 800, "StartLine": 1, "Path": "/workspace/src/session.rs" }),
            &[],
        );
        assert_ne!(sig_slice_a, sig_slice_b);
        assert_eq!(sig_slice_a, sig_slice_a_dup);

        let custom = format_acp_tool_label(None, None, Some("Custom Step"), &json!({}), &[]);
        assert_eq!(custom, "Custom Step");

        let empty = format_acp_tool_label(None, None, None, &json!({}), &[]);
        assert_eq!(empty, "Running tool");
    }

    #[test]
    fn plain_text_rate_limit_classifier_detects_agy_third_party_banners_and_parses_reset() {
        // Banner without explicit reset duration -> must NOT misparse "5-hour" window as reset
        let no_reset = "5-hour third-party usage limit reached. Switch to Gemini models or wait for your limit to reset.";
        let (secs, summary) = detect_plain_text_rate_limit(no_reset).expect("must classify banner");
        assert_eq!(secs, None);
        assert!(summary.contains("5-hour third-party usage limit reached"));

        // Banner with explicit reset duration -> extracts exact seconds
        let with_reset = "5-hour third-party usage limit reached. Resets in 2h 15m. Switch to Gemini models or wait for your limit to reset.";
        let (secs2, _) = detect_plain_text_rate_limit(with_reset).expect("must classify banner");
        assert_eq!(secs2, Some(2 * 3600 + 15 * 60));

        assert_eq!(
            parse_rate_limit_reset_secs("Usage limit reached. Try again in 45 minutes."),
            Some(45 * 60)
        );
        assert_eq!(
            parse_rate_limit_reset_secs("Rate limit exceeded. Wait 1 hour and 30 minutes."),
            Some(5400)
        );
        assert_eq!(
            parse_rate_limit_reset_secs("Quota exceeded. Retry after 90s."),
            Some(90)
        );

        // Normal replies must NOT false-trigger
        assert!(detect_plain_text_rate_limit("All 142 tests passed cleanly!").is_none());
        assert!(detect_plain_text_rate_limit("").is_none());
    }
}
