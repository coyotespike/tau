//! Pluggable agent backend trait, normalized event types, and ACP wire primitives.

pub mod acp;
pub mod headless;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

/// Preserves exact JSON-RPC 2.0 request ID type (`Num` vs `Str`).
/// Phase 0 empirically verified `Antigravity ACP Server v1.5.32` sends `"id": "1"`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Num(i64),
    Str(String),
}

impl RequestId {
    pub fn to_canonical_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "null".to_string())
    }

    pub fn from_canonical_json(raw: &str) -> Result<Self> {
        Ok(serde_json::from_str(raw)?)
    }
}

#[derive(Debug, Clone)]
pub struct SessionHandle {
    pub profile_name: String,
    pub process_key: String,
    pub backend_id: String,
    pub process_epoch: u64,
    pub vendor_session_id: String,
    pub workspace: PathBuf,
    pub resumed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SessionOverrides {
    pub model: Option<String>,
    pub thought_level: Option<String>,
    pub mode: Option<String>,
    pub run_as_user: Option<String>,
    pub acp_args: Option<Vec<String>>,
    pub claude_plan: Option<crate::claude_perms::ManagedClaudePlan>,
    pub process_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PromptInput {
    pub text: String,
    pub attachments: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct TurnView {
    pub text: String,
    pub active_tool: Option<String>,
    pub updated_at: Option<Instant>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionOption {
    #[serde(rename = "optionId")]
    pub option_id: String,
    pub name: String,
    #[serde(default)]
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermissionDecision {
    Selected { option_id: String },
    Cancelled,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageStats {
    #[serde(rename = "inputTokens", default)]
    pub input_tokens: u64,
    #[serde(rename = "outputTokens", default)]
    pub output_tokens: u64,
    #[serde(rename = "cachedReadTokens", default)]
    pub cached_read_tokens: u64,
    #[serde(rename = "thoughtTokens", default)]
    pub thought_tokens: u64,
    #[serde(rename = "totalTokens", default)]
    pub total_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    Cancelled,
    MaxTokens,
    Other(String),
}

impl From<&str> for StopReason {
    fn from(s: &str) -> Self {
        match s {
            "end_turn" => Self::EndTurn,
            "cancelled" => Self::Cancelled,
            "max_tokens" => Self::MaxTokens,
            other => Self::Other(other.to_string()),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ControlEvent {
    PermissionRequest {
        process_epoch: u64,
        request_id: RequestId,
        tool_name: String,
        tool_kind: String,
        title: String,
        raw_input: serde_json::Value,
        locations: Vec<PathBuf>,
        options: Vec<PermissionOption>,
    },
    /// A tool call the vendor CLI auto-denied on its own without asking tau (Claude Code
    /// `dontAsk` + `result.permission_denials`), so orchestrator denial recovery still runs.
    ToolDenied {
        tool_name: String,
        raw_input: serde_json::Value,
    },
    /// Emitted when a tool result contains an unknown `tau` subcommand / clap exit-2 error
    /// indicating hint or doc drift.
    HintDriftObserved {
        detail: String,
    },
    /// Latched on first tool activity: once seen, automatic cross-backend failover is forbidden.
    ToolActivitySeen,
    /// Emitted once per unique tool call observed during a turn (used for self-review tool counters).
    ToolCallCounted,
    /// Emitted with the tool's human-readable label and optional argument-aware watchdog
    /// signature on each new tool call (used by job live peek and loop watchdog).
    ToolLabelObserved {
        label: String,
        signature: Option<String>,
    },
    /// Emitted when a backend observes its real vendor session ID after `open_session()`
    /// (e.g. Claude `stream-json` `system`/`init` or `result` events replacing a `pending-*` ID).
    SessionIdObserved {
        session_id: String,
    },
    TurnComplete {
        final_text: String,
        stop_reason: StopReason,
        usage: Option<UsageStats>,
    },
    RateLimited {
        retry_after_secs: Option<u64>,
        message: String,
    },
    FatalError {
        message: String,
    },
}

/// Permission request payload delivered asynchronously while an ACP session is `Idle`.
#[derive(Debug, Clone)]
pub struct IdlePermissionRequest {
    pub process_epoch: u64,
    pub tool_name: String,
    pub tool_kind: String,
    pub title: String,
    pub raw_input: serde_json::Value,
    pub locations: Vec<PathBuf>,
    pub options: Vec<PermissionOption>,
}

/// Unsolicited ACP events arriving on a persistent session while `SessionModeState::Idle`.
#[derive(Debug, Clone)]
pub enum AsyncSessionEvent {
    MessageChunk {
        session_id: String,
        text: String,
    },
    ToolActivity {
        session_id: String,
        label: String,
    },
    PermissionRequest {
        session_id: String,
        request_id: RequestId,
        req: IdlePermissionRequest,
    },
}

/// One selectable option value advertised by a backend (e.g. an ACP model or thought level).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigOptionChoice {
    pub value: String,
    pub label: String,
}

/// Dynamic model and thought-level choices advertised by a live backend session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BackendConfigCatalog {
    pub models: Vec<ConfigOptionChoice>,
    pub thought_levels: Vec<ConfigOptionChoice>,
}

/// Non-blocking per-turn output sink: streaming text goes into a `watch` state cell
/// (never backpressures the ACP reader), while rare control events go over an unbounded channel.
pub struct TurnSink {
    pub view_tx: watch::Sender<TurnView>,
    pub control_tx: mpsc::UnboundedSender<ControlEvent>,
}

#[async_trait]
pub trait AgentBackend: Send + Sync {
    fn id(&self) -> &str;

    /// Open a new session or resume an existing `vendor_session_id`.
    async fn open_session(
        &self,
        profile_name: &str,
        workspace: &Path,
        resume_id: Option<&str>,
        overrides: &SessionOverrides,
        env: &BTreeMap<String, String>,
    ) -> Result<SessionHandle>;

    /// Submit one prompt turn and drive `sink` until completion, cancellation, or error.
    async fn prompt(
        &self,
        session: &SessionHandle,
        input: PromptInput,
        sink: TurnSink,
    ) -> Result<()>;

    /// Answer an active `session/request_permission` callback bound to `process_epoch`.
    async fn respond_permission(
        &self,
        session: &SessionHandle,
        process_epoch: u64,
        request_id: &RequestId,
        decision: PermissionDecision,
    ) -> Result<()>;

    /// Cancel an in-flight turn (resolves pending permissions as `cancelled`, sends `session/cancel`, escalates to `killpg`).
    async fn cancel(&self, session: &SessionHandle) -> Result<bool>;

    /// Apply model / thought_level / mode config options on a live session.
    async fn set_config_option(
        &self,
        session: &SessionHandle,
        config_id: &str,
        value: &str,
    ) -> Result<()>;

    /// Return cached dynamic model / thought-level choices advertised by a live session (if any).
    async fn cached_config_catalog(&self, _profile_name: &str) -> BackendConfigCatalog {
        BackendConfigCatalog::default()
    }

    /// Close a session (best-effort ACP `session/close`) and tear down ephemeral `::job:` workers.
    async fn close_session(&self, _session: &SessionHandle) -> Result<()> {
        Ok(())
    }

    /// Register (or clear) an observer for unsolicited ACP notifications/permissions while Idle.
    async fn register_idle_observer(
        &self,
        _session: &SessionHandle,
        _tx: Option<mpsc::UnboundedSender<AsyncSessionEvent>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Reap warm idle subprocesses exceeding `idle_ttl_secs` or `max_warm_processes`.
    async fn reap_idle(&self, idle_ttl_secs: u64) -> usize;

    /// Shut down all warm child processes cleanly.
    async fn shutdown(&self);
}
