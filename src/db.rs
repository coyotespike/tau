//! Single-writer dedicated SQLite actor (`rusqlite` bundled, WAL mode, versioned migrations).

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Validate a user KV namespace (`[A-Za-z0-9._-]+`, never containing `:`).
pub fn validate_kv_namespace(ns: &str) -> Result<()> {
    let trimmed = ns.trim();
    if trimmed.is_empty()
        || trimmed != ns
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        bail!(
            "invalid kv namespace '{ns}' (must match [A-Za-z0-9._-]+ with no colons or whitespace)"
        );
    }
    Ok(())
}

/// Format a namespaced `hub_kv` key (`kv:{ns}:{key}`) that can never collide with internal hub keys.
pub fn format_kv_key(ns: &str, key: &str) -> Result<String> {
    validate_kv_namespace(ns)?;
    if key.is_empty()
        || key.trim() != key
        || key.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        bail!("invalid kv key '{key}' (must be non-empty without whitespace or control chars)");
    }
    Ok(format!("kv:{ns}:{key}"))
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub profile_name: String,
    pub chat_id: i64,
    pub active_backend_id: String,
    pub workspace: Option<String>,
    pub model_override: Option<String>,
    pub effort_override: Option<String>,
    pub approval_policy_override: Option<String>,
    pub last_activity_at: i64,
    pub turn_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TurnMetricRow {
    pub id: i64,
    pub ts: i64,
    pub profile: String,
    pub backend: String,
    pub origin: String,
    pub duration_ms: u64,
    pub outcome: String, // ok | error | timeout | cancelled | rate_limited
    pub cooldown_hit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BugSignalRow {
    pub id: i64,
    pub ts: i64,
    pub kind: String,
    pub profile: String,
    pub backend: String,
    pub driver: String,
    pub perms_hash: String,
    pub cli_version: String,
    pub tau_version: String,
    pub fingerprint: String,
    pub evidence_ref: String,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct VendorSessionRow {
    pub profile_name: String,
    pub chat_id: i64,
    pub backend_id: String,
    pub vendor_session_id: String,
    pub cwd: String,
    pub load_may_fail: bool,
    pub created_at: i64,
    pub last_used_at: i64,
}

#[derive(Debug, Clone)]
pub struct PendingPermissionRow {
    pub token: String,
    pub bot_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub turn_id: i64,
    pub process_epoch: u64,
    pub message_id: i64,
    pub vendor_request_id: String, // canonical JSON ("\"1\"" vs "1")
    pub options_json: String,
    pub expires_at: i64,
    pub resolved_at: Option<i64>,
    pub decision: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PermissionAuditEntry {
    pub token: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub tool_name: String,
    pub tool_kind: String,
    pub raw_input_hash: String,
    pub decision: String,
    pub decided_by: String,
    pub decided_at: i64,
}

fn default_true_bool() -> bool {
    true
}

fn default_attempt_one() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackgroundJobRow {
    pub job_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    #[serde(default)]
    pub thread_id: Option<i64>,
    pub backend_id: String,
    pub workspace: String,
    pub prompt_preview: String,
    pub status: String, // queued | running | finishing | steering | completed | failed | cancelled | timed_out | interrupted
    pub result_path: Option<String>,
    pub result_preview: Option<String>,
    pub delivered_to_chat: bool,
    pub injected_to_context: bool,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    #[serde(default = "default_true_bool")]
    pub notify: bool,
    #[serde(default)]
    pub parent_job_id: Option<String>,
    #[serde(default = "default_attempt_one")]
    pub attempt: u8,
    #[serde(default)]
    pub cohort_id: Option<String>,
    #[serde(default)]
    pub remote_peer: Option<String>,
    #[serde(default)]
    pub remote_job_id: Option<String>,
    #[serde(default)]
    pub vendor_session_id: Option<String>,
    #[serde(default)]
    pub tool_calls_count: u32,
    #[serde(default)]
    pub auto_resume_attempts: u8,
    #[serde(default)]
    pub resume_deadline: Option<i64>,
    #[serde(default)]
    pub last_tool: Option<String>,
    #[serde(default)]
    pub card_id: Option<String>,
    #[serde(default)]
    pub prompt_full: Option<String>,
    /// Model chosen for this job (`--model`); `None` = profile/backend default.
    #[serde(default)]
    pub model: Option<String>,
}

impl Default for BackgroundJobRow {
    fn default() -> Self {
        Self {
            job_id: String::new(),
            profile_name: String::new(),
            chat_id: 0,
            thread_id: None,
            backend_id: String::new(),
            workspace: String::new(),
            prompt_preview: String::new(),
            status: "queued".to_string(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: 0,
            started_at: None,
            finished_at: None,
            notify: true,
            parent_job_id: None,
            attempt: 1,
            cohort_id: None,
            remote_peer: None,
            remote_job_id: None,
            vendor_session_id: None,
            tool_calls_count: 0,
            auto_resume_attempts: 0,
            resume_deadline: None,
            last_tool: None,
            card_id: None,
            prompt_full: None,
            model: None,
        }
    }
}

const BACKGROUND_JOB_SELECT_COLS: &str = "job_id, profile_name, chat_id, thread_id, backend_id, workspace, prompt_preview, \
status, result_path, result_preview, delivered_to_chat, injected_to_context, \
created_at, started_at, finished_at, notify, parent_job_id, attempt, \
cohort_id, remote_peer, remote_job_id, vendor_session_id, tool_calls_count, \
auto_resume_attempts, resume_deadline, last_tool, card_id, prompt_full, model";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReviewCountersRow {
    pub profile_name: String,
    pub chat_id: i64,
    pub turns_since_memory: u32,
    pub tools_since_skill: u32,
    pub last_reviewed_turn_id: i64,
    pub last_review_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelfReviewLedgerRow {
    pub id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub trigger_kind: String,
    pub summary: String,
    pub changed_files_json: String,
    pub snapshot_dir: Option<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingRuleProposalRow {
    pub token: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub target_file: String,
    pub proposal_path: String,
    pub rationale: String,
    pub diff_preview: String,
    pub status: String, // pending | applied | dismissed
    pub created_at: i64,
    pub expires_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelfHealApprovalRow {
    pub token: String,
    pub card_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub branch_name: String,
    pub worktree_path: String,
    pub base_ref: String,
    pub head_sha: String,
    pub risk_tier: String,
    pub risk_reasons_json: String,
    pub diff_stats: String,
    pub test_names_json: String,
    pub reviewer_verdict: String,
    pub status: String, // pending | approved | rejected | reverted
    pub merge_commit_sha: Option<String>,
    pub created_at: i64,
    pub expires_at: i64,
    pub resolved_at: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActionApprovalRow {
    pub approval_id: String,
    pub token: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub handler_name: String,
    pub title: String,
    pub summary: String,
    pub payload_json: String,
    pub payload_sha256: String,
    pub buttons_json: String,
    pub status: String, // pending | executing | executed | failed | cancelled
    pub selected_mode: Option<String>,
    pub approved_by_user_id: Option<i64>,
    pub approved_at: Option<i64>,
    pub expires_at: i64,
    pub created_at: i64,
    pub result_summary: Option<String>,
    pub message_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StandingIntentRow {
    pub id: String,
    pub profile_name: String,
    pub trigger_terms: String,
    pub action_note: String,
    pub max_fires: u32,
    pub fire_count: u32,
    pub cooldown_secs: i64,
    pub last_fired_at: i64,
    pub created_at: i64,
    pub expires_at: i64,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduleRow {
    pub id: String,
    pub profile_name: String,
    pub target: String, // "isolated" | "active_chat"
    pub cron_expr: String,
    pub timezone: String,
    pub prompt: String,
    pub next_run_at: i64,
    pub last_run_at: i64,
    pub missed_count: u32,
    pub quota_hold_until: i64,
    pub consecutive_errors: u32,
    pub last_error_sig: Option<String>,
    pub incident_acked_until: i64,
    pub session_bound: bool,
    pub enabled: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Per-key size cap (16 KiB) for schedule notepad entries stored in `hub_kv` (`kv:sched:<id>:*`).
pub const SCHEDULE_NOTEPAD_MAX_KEY_BYTES: usize = 16 * 1024;
/// Total per-schedule size cap (64 KiB) for schedule notepad entries in `hub_kv`.
pub const SCHEDULE_NOTEPAD_MAX_TOTAL_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutboundDeliveryRow {
    pub id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub reply_to: Option<i64>,
    pub edit_message_id: Option<i64>,
    pub kind: String, // interactive | deferred | job_fallback | job_direct | notification
    pub text: String,
    pub status: String, // pending | attempting | delivered | failed
    pub attempts: u32,
    pub max_attempts: u32,
    pub deliver_after: i64,
    pub next_retry_at: i64,
    pub created_at: i64,
    pub delivered_at: Option<i64>,
    pub last_error: Option<String>,
}

type DbJob = Box<dyn FnOnce(&mut Connection) + Send + 'static>;

/// Async handle to the single dedicated SQLite worker thread.
#[derive(Clone)]
pub struct Db {
    tx: mpsc::UnboundedSender<DbJob>,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create db parent dir {}", parent.display()))?;
        }
        let mut conn = Connection::open(path)
            .with_context(|| format!("failed to open sqlite db {}", path.display()))?;
        init_schema(&mut conn)?;

        let (tx, mut rx) = mpsc::unbounded_channel::<DbJob>();
        std::thread::Builder::new()
            .name("tau-sqlite".to_string())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
                    job(&mut conn);
                }
            })
            .context("failed to spawn sqlite actor thread")?;

        Ok(Self { tx })
    }

    async fn exec<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Box::new(move |conn| {
                let _ = reply_tx.send(f(conn));
            }))
            .map_err(|_| anyhow::anyhow!("sqlite actor thread has stopped"))?;
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("sqlite actor dropped reply channel"))?
    }

    pub async fn get_offset(&self, profile: String) -> Result<Option<i64>> {
        self.exec(move |conn| {
            let val: Option<i64> = conn
                .query_row(
                    "SELECT next_update_id FROM telegram_offsets WHERE profile_name = ?1",
                    params![profile],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(val)
        })
        .await
    }

    pub async fn set_offset(&self, profile: String, next_update_id: i64) -> Result<()> {
        let now = unix_now();
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO telegram_offsets (profile_name, next_update_id, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(profile_name) DO UPDATE SET next_update_id = excluded.next_update_id, updated_at = excluded.updated_at",
                params![profile, next_update_id, now],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_session(&self, profile: String, chat_id: i64) -> Result<Option<SessionRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT profile_name, chat_id, active_backend_id, workspace, model_override,
                            effort_override, approval_policy_override, last_activity_at, turn_count
                     FROM sessions WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile, chat_id],
                    |r| {
                        Ok(SessionRow {
                            profile_name: r.get(0)?,
                            chat_id: r.get(1)?,
                            active_backend_id: r.get(2)?,
                            workspace: r.get(3)?,
                            model_override: r.get(4)?,
                            effort_override: r.get(5)?,
                            approval_policy_override: r.get(6)?,
                            last_activity_at: r.get(7)?,
                            turn_count: r.get::<_, i64>(8)?.max(0) as u32,
                        })
                    },
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn upsert_session(&self, row: SessionRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO sessions (profile_name, chat_id, active_backend_id, workspace, model_override,
                                       effort_override, approval_policy_override, last_activity_at, turn_count)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(profile_name, chat_id) DO UPDATE SET
                   active_backend_id = excluded.active_backend_id,
                   workspace = excluded.workspace,
                   model_override = excluded.model_override,
                   effort_override = excluded.effort_override,
                   approval_policy_override = excluded.approval_policy_override,
                   last_activity_at = excluded.last_activity_at,
                   turn_count = excluded.turn_count",
                params![
                    row.profile_name,
                    row.chat_id,
                    row.active_backend_id,
                    row.workspace,
                    row.model_override,
                    row.effort_override,
                    row.approval_policy_override,
                    row.last_activity_at,
                    row.turn_count as i64,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn increment_session_turn_count(&self, profile: String, chat_id: i64) -> Result<u32> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE sessions SET turn_count = turn_count + 1 WHERE profile_name = ?1 AND chat_id = ?2",
                params![profile, chat_id],
            )?;
            let count: Option<i64> = conn
                .query_row(
                    "SELECT turn_count FROM sessions WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile, chat_id],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(count.unwrap_or(0).max(0) as u32)
        })
        .await
    }

    pub async fn reset_session_turn_count(&self, profile: String, chat_id: i64) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE sessions SET turn_count = 0 WHERE profile_name = ?1 AND chat_id = ?2",
                params![profile, chat_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn record_turn_metric(&self, row: TurnMetricRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO turn_metrics (ts, profile, backend, origin, duration_ms, outcome, cooldown_hit)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    row.ts,
                    row.profile,
                    row.backend,
                    row.origin,
                    row.duration_ms as i64,
                    row.outcome,
                    if row.cooldown_hit { 1 } else { 0 },
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn query_turn_metrics_since(&self, since_ts: i64) -> Result<Vec<TurnMetricRow>> {
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, ts, profile, backend, origin, duration_ms, outcome, cooldown_hit
                 FROM turn_metrics
                 WHERE ts >= ?1
                 ORDER BY ts ASC, id ASC",
            )?;
            let rows = stmt
                .query_map(params![since_ts], |r| {
                    Ok(TurnMetricRow {
                        id: r.get(0)?,
                        ts: r.get(1)?,
                        profile: r.get(2)?,
                        backend: r.get(3)?,
                        origin: r.get(4)?,
                        duration_ms: r.get::<_, i64>(5)?.max(0) as u64,
                        outcome: r.get(6)?,
                        cooldown_hit: r.get::<_, i64>(7)? != 0,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn record_bug_signal(&self, row: BugSignalRow) -> Result<i64> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO bug_signals
                 (ts, kind, profile, backend, driver, perms_hash, cli_version, tau_version, fingerprint, evidence_ref, excerpt)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    row.ts,
                    row.kind,
                    row.profile,
                    row.backend,
                    row.driver,
                    row.perms_hash,
                    row.cli_version,
                    row.tau_version,
                    row.fingerprint,
                    row.evidence_ref,
                    row.excerpt,
                ],
            )?;
            Ok(conn.last_insert_rowid())
        })
        .await
    }

    pub async fn count_bug_signals_for_fingerprint_since(
        &self,
        fingerprint: String,
        since_ts: i64,
    ) -> Result<usize> {
        self.exec(move |conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM bug_signals WHERE fingerprint = ?1 AND ts >= ?2",
                params![fingerprint, since_ts],
                |r| r.get(0),
            )?;
            Ok(count.max(0) as usize)
        })
        .await
    }

    pub async fn count_distinct_evidence_for_fingerprint_since(
        &self,
        fingerprint: String,
        since_ts: i64,
    ) -> Result<usize> {
        self.exec(move |conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(DISTINCT CASE WHEN TRIM(evidence_ref) != '' THEN evidence_ref ELSE CAST(id AS TEXT) END)
                 FROM bug_signals
                 WHERE fingerprint = ?1 AND ts >= ?2",
                params![fingerprint, since_ts],
                |r| r.get(0),
            )?;
            Ok(count.max(0) as usize)
        })
        .await
    }

    pub async fn query_bug_signals_since(&self, since_ts: i64) -> Result<Vec<BugSignalRow>> {
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, ts, kind, profile, backend, driver, perms_hash, cli_version, tau_version, fingerprint, evidence_ref, excerpt
                 FROM bug_signals
                 WHERE ts >= ?1
                 ORDER BY ts ASC, id ASC",
            )?;
            let rows = stmt
                .query_map(params![since_ts], |r| {
                    Ok(BugSignalRow {
                        id: r.get(0)?,
                        ts: r.get(1)?,
                        kind: r.get(2)?,
                        profile: r.get(3)?,
                        backend: r.get(4)?,
                        driver: r.get(5)?,
                        perms_hash: r.get(6)?,
                        cli_version: r.get(7)?,
                        tau_version: r.get(8)?,
                        fingerprint: r.get(9)?,
                        evidence_ref: r.get(10)?,
                        excerpt: r.get(11)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn prune_old_bug_signals(&self, older_than_ts: i64) -> Result<usize> {
        self.exec(move |conn| {
            let deleted = conn.execute(
                "DELETE FROM bug_signals WHERE ts < ?1",
                params![older_than_ts],
            )?;
            Ok(deleted)
        })
        .await
    }

    pub async fn get_vendor_session(
        &self,
        profile: String,
        chat_id: i64,
        backend_id: String,
    ) -> Result<Option<VendorSessionRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT profile_name, chat_id, backend_id, vendor_session_id, cwd, load_may_fail, created_at, last_used_at
                     FROM vendor_sessions
                     WHERE profile_name = ?1 AND chat_id = ?2 AND backend_id = ?3",
                    params![profile, chat_id, backend_id],
                    |r| {
                        Ok(VendorSessionRow {
                            profile_name: r.get(0)?,
                            chat_id: r.get(1)?,
                            backend_id: r.get(2)?,
                            vendor_session_id: r.get(3)?,
                            cwd: r.get(4)?,
                            load_may_fail: r.get::<_, i64>(5)? != 0,
                            created_at: r.get(6)?,
                            last_used_at: r.get(7)?,
                        })
                    },
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn has_vendor_session_id(
        &self,
        profile: String,
        backend_id: String,
        vendor_session_id: String,
    ) -> Result<bool> {
        self.exec(move |conn| {
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM vendor_sessions WHERE profile_name = ?1 AND backend_id = ?2 AND vendor_session_id = ?3",
                    params![profile, backend_id, vendor_session_id],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(exists.is_some())
        })
        .await
    }

    pub async fn upsert_vendor_session(&self, row: VendorSessionRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO vendor_sessions (profile_name, chat_id, backend_id, vendor_session_id, cwd, load_may_fail, created_at, last_used_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(profile_name, chat_id, backend_id) DO UPDATE SET
                   vendor_session_id = excluded.vendor_session_id,
                   cwd = excluded.cwd,
                   load_may_fail = excluded.load_may_fail,
                   last_used_at = excluded.last_used_at",
                params![
                    row.profile_name,
                    row.chat_id,
                    row.backend_id,
                    row.vendor_session_id,
                    row.cwd,
                    if row.load_may_fail { 1 } else { 0 },
                    row.created_at,
                    row.last_used_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn delete_vendor_session(
        &self,
        profile: String,
        chat_id: i64,
        backend_id: String,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "DELETE FROM vendor_sessions WHERE profile_name = ?1 AND chat_id = ?2 AND backend_id = ?3",
                params![profile, chat_id, backend_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn delete_all_vendor_sessions_for_chat(
        &self,
        profile: String,
        chat_id: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "DELETE FROM vendor_sessions WHERE profile_name = ?1 AND chat_id = ?2",
                params![profile, chat_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn insert_pending_permission(&self, row: PendingPermissionRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO pending_permissions
                 (token, bot_id, profile_name, chat_id, turn_id, process_epoch, message_id, vendor_request_id, options_json, expires_at, resolved_at, decision)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL, NULL)",
                params![
                    row.token,
                    row.bot_id,
                    row.profile_name,
                    row.chat_id,
                    row.turn_id,
                    row.process_epoch as i64,
                    row.message_id,
                    row.vendor_request_id,
                    row.options_json,
                    row.expires_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_pending_permission_message_id(
        &self,
        token: String,
        message_id: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE pending_permissions SET message_id = ?1 WHERE token = ?2",
                params![message_id, token],
            )?;
            Ok(())
        })
        .await
    }

    /// Atomic compare-and-set resolution for Telegram callback races (P1-2).
    /// Returns `Some(row)` iff this call won the CAS (`changes() == 1`).
    pub async fn resolve_permission_cas(
        &self,
        token: String,
        bot_id: String,
        chat_id: i64,
        decision: String,
    ) -> Result<Option<PendingPermissionRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let changed = tx.execute(
                "UPDATE pending_permissions
                 SET resolved_at = ?1, decision = ?2
                 WHERE token = ?3 AND bot_id = ?4 AND chat_id = ?5 AND resolved_at IS NULL AND expires_at > ?1",
                params![now, decision, token, bot_id, chat_id],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT token, bot_id, profile_name, chat_id, turn_id, process_epoch, message_id,
                        vendor_request_id, options_json, expires_at, resolved_at, decision
                 FROM pending_permissions WHERE token = ?1",
                params![token],
                |r| {
                    Ok(PendingPermissionRow {
                        token: r.get(0)?,
                        bot_id: r.get(1)?,
                        profile_name: r.get(2)?,
                        chat_id: r.get(3)?,
                        turn_id: r.get(4)?,
                        process_epoch: r.get::<_, i64>(5)? as u64,
                        message_id: r.get(6)?,
                        vendor_request_id: r.get(7)?,
                        options_json: r.get(8)?,
                        expires_at: r.get(9)?,
                        resolved_at: r.get(10)?,
                        decision: r.get(11)?,
                    })
                },
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    /// Force-resolve a permission by token (timeout or `/cancel`). Returns true if it was still open.
    pub async fn force_resolve_permission(&self, token: String, decision: String) -> Result<bool> {
        let now = unix_now();
        self.exec(move |conn| {
            let changed = conn.execute(
                "UPDATE pending_permissions SET resolved_at = ?1, decision = ?2
                 WHERE token = ?3 AND resolved_at IS NULL",
                params![now, decision, token],
            )?;
            Ok(changed == 1)
        })
        .await
    }

    /// On startup, void all stale unresolved permissions and return them so Telegram messages can be edited.
    pub async fn void_all_pending_permissions(&self) -> Result<Vec<PendingPermissionRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let mut stmt = tx.prepare(
                "SELECT token, bot_id, profile_name, chat_id, turn_id, process_epoch, message_id,
                        vendor_request_id, options_json, expires_at, resolved_at, decision
                 FROM pending_permissions WHERE resolved_at IS NULL",
            )?;
            let rows: Vec<PendingPermissionRow> = stmt
                .query_map([], |r| {
                    Ok(PendingPermissionRow {
                        token: r.get(0)?,
                        bot_id: r.get(1)?,
                        profile_name: r.get(2)?,
                        chat_id: r.get(3)?,
                        turn_id: r.get(4)?,
                        process_epoch: r.get::<_, i64>(5)? as u64,
                        message_id: r.get(6)?,
                        vendor_request_id: r.get(7)?,
                        options_json: r.get(8)?,
                        expires_at: r.get(9)?,
                        resolved_at: r.get(10)?,
                        decision: r.get(11)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            drop(stmt);

            tx.execute(
                "UPDATE pending_permissions SET resolved_at = ?1, decision = 'void_restart' WHERE resolved_at IS NULL",
                params![now],
            )?;
            tx.commit()?;
            Ok(rows)
        })
        .await
    }

    pub async fn record_permission_audit(&self, entry: PermissionAuditEntry) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO permission_audit
                 (token, profile_name, chat_id, tool_name, tool_kind, raw_input_hash, decision, decided_by, decided_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    entry.token,
                    entry.profile_name,
                    entry.chat_id,
                    entry.tool_name,
                    entry.tool_kind,
                    entry.raw_input_hash,
                    entry.decision,
                    entry.decided_by,
                    entry.decided_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_kv(&self, key: String) -> Result<Option<String>> {
        self.exec(move |conn| {
            let val: Option<String> = conn
                .query_row("SELECT value FROM hub_kv WHERE key = ?1", params![key], |r| r.get(0))
                .optional()?;
            Ok(val)
        })
        .await
    }

    pub async fn set_kv(&self, key: String, value: String) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO hub_kv (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )?;
            Ok(())
        })
        .await
    }

    /// Atomically evaluate and increment a rolling-window counter stored in `hub_kv` as
    /// `<window_start_unix>:<count>`.
    ///
    /// Returns `(allowed, is_last_in_window)`:
    /// - `(true, false)` if allowed and more slots remain in the window,
    /// - `(true, true)` if this call consumes the final slot in the window,
    /// - `(false, false)` if the window cap has already been reached (counter unchanged).
    pub async fn check_and_bump_kv_rate_window(
        &self,
        key: String,
        now: i64,
        window_secs: i64,
        max_count: u32,
    ) -> Result<(bool, bool)> {
        if max_count == 0 {
            return Ok((false, false));
        }
        let win = window_secs.max(1);
        self.exec(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let raw: Option<String> = tx
                .query_row("SELECT value FROM hub_kv WHERE key = ?1", params![key], |r| {
                    r.get(0)
                })
                .optional()?;
            let parsed = raw.as_deref().and_then(|s| {
                let (ts_s, cnt_s) = s.trim().split_once(':')?;
                Some((ts_s.parse::<i64>().ok()?, cnt_s.parse::<u32>().ok()?))
            });
            let (new_start, new_count, allowed) = match parsed {
                Some((start, count)) if now >= start && now.saturating_sub(start) < win => {
                    if count >= max_count {
                        tx.commit()?;
                        return Ok((false, false));
                    }
                    (start, count.saturating_add(1), true)
                }
                _ => (now, 1u32, true),
            };
            tx.execute(
                "INSERT INTO hub_kv (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, format!("{new_start}:{new_count}")],
            )?;
            tx.commit()?;
            Ok((allowed, new_count == max_count))
        })
        .await
    }

    pub async fn delete_kv(&self, key: String) -> Result<bool> {
        self.exec(move |conn| {
            let changed = conn.execute("DELETE FROM hub_kv WHERE key = ?1", params![key])?;
            Ok(changed > 0)
        })
        .await
    }

    pub async fn kv_get(&self, ns: &str, key: &str) -> Result<Option<String>> {
        let full_key = format_kv_key(ns, key)?;
        self.get_kv(full_key).await
    }

    pub async fn kv_set(&self, ns: &str, key: &str, value: String) -> Result<()> {
        let full_key = format_kv_key(ns, key)?;
        self.set_kv(full_key, value).await
    }

    pub async fn kv_del(&self, ns: &str, key: &str) -> Result<bool> {
        let full_key = format_kv_key(ns, key)?;
        self.delete_kv(full_key).await
    }

    pub async fn kv_list(&self, ns: &str) -> Result<Vec<(String, String)>> {
        validate_kv_namespace(ns)?;
        let prefix = format!("kv:{ns}:");
        // ASCII ';' (0x3B) immediately follows ':' (0x3A), giving an exact B-tree prefix range.
        let prefix_end = format!("kv:{ns};");
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT key, value FROM hub_kv
                 WHERE key >= ?1 AND key < ?2
                 ORDER BY key ASC",
            )?;
            let rows = stmt
                .query_map(params![prefix, prefix_end], |r| {
                    let full_k: String = r.get(0)?;
                    let val: String = r.get(1)?;
                    let stripped = full_k.strip_prefix(&prefix).unwrap_or(&full_k).to_string();
                    Ok((stripped, val))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn get_gate_state(&self, gate_name: String) -> Result<Option<String>> {
        self.exec(move |conn| {
            let val: Option<String> = conn
                .query_row(
                    "SELECT last_value FROM gate_states WHERE gate_name = ?1",
                    params![gate_name],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(val)
        })
        .await
    }

    pub async fn set_gate_state(&self, gate_name: String, value: String) -> Result<()> {
        let now = unix_now();
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO gate_states (gate_name, last_value, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(gate_name) DO UPDATE SET last_value = excluded.last_value, updated_at = excluded.updated_at",
                params![gate_name, value, now],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn is_paused(&self) -> Result<bool> {
        Ok(self.get_kv("paused".to_string()).await?.as_deref() == Some("1"))
    }

    pub async fn set_paused(&self, paused: bool) -> Result<()> {
        self.set_kv("paused".to_string(), if paused { "1" } else { "0" }.to_string())
            .await
    }

    pub async fn set_backend_cooldown(&self, backend_id: String, reason: String, cooldown_secs: u64) -> Result<i64> {
        let until = unix_now() + cooldown_secs as i64;
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO backend_cooldowns (backend_id, reason, cooldown_until)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(backend_id) DO UPDATE SET reason = excluded.reason, cooldown_until = excluded.cooldown_until",
                params![backend_id, reason, until],
            )?;
            Ok(until)
        })
        .await
    }

    pub async fn is_backend_in_cooldown(&self, backend_id: String) -> Result<Option<i64>> {
        let now = unix_now();
        self.exec(move |conn| {
            let until: Option<i64> = conn
                .query_row(
                    "SELECT cooldown_until FROM backend_cooldowns WHERE backend_id = ?1 AND cooldown_until > ?2",
                    params![backend_id, now],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(until)
        })
        .await
    }

    pub async fn list_active_cooldowns(&self) -> Result<Vec<(String, String, i64)>> {
        let now = unix_now();
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT backend_id, reason, cooldown_until FROM backend_cooldowns WHERE cooldown_until > ?1",
            )?;
            let rows = stmt
                .query_map(params![now], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Atomic idempotency claim for `/trigger`. Returns `true` if newly inserted, `false` if duplicate within 24h.
    pub async fn claim_trigger_idempotency(
        &self,
        idempotency_key: String,
        profile_name: String,
        source: String,
    ) -> Result<bool> {
        let now = unix_now();
        let cutoff = now - 86_400;
        self.exec(move |conn| {
            conn.execute(
                "DELETE FROM trigger_audit WHERE idempotency_key = ?1 AND created_at < ?2",
                params![idempotency_key, cutoff],
            )?;
            let inserted = conn.execute(
                "INSERT OR IGNORE INTO trigger_audit (idempotency_key, profile_name, source, status, created_at)
                 VALUES (?1, ?2, ?3, 'accepted', ?4)",
                params![idempotency_key, profile_name, source, now],
            )?;
            Ok(inserted == 1)
        })
        .await
    }

    pub async fn enqueue_deferred_notification(
        &self,
        profile_name: String,
        chat_id: i64,
        text: String,
        deliver_after: i64,
    ) -> Result<()> {
        self.enqueue_deferred_notification_in_thread(
            profile_name,
            chat_id,
            None,
            text,
            deliver_after,
        )
        .await
    }

    pub async fn enqueue_deferred_notification_in_thread(
        &self,
        profile_name: String,
        chat_id: i64,
        thread_id: Option<i64>,
        text: String,
        deliver_after: i64,
    ) -> Result<()> {
        let now = unix_now();
        let row = OutboundDeliveryRow {
            id: format!("out-{}", uuid::Uuid::new_v4().simple()),
            profile_name,
            chat_id,
            thread_id,
            reply_to: None,
            edit_message_id: None,
            kind: "deferred".to_string(),
            text,
            status: "pending".to_string(),
            attempts: 0,
            max_attempts: 5,
            deliver_after,
            next_retry_at: deliver_after,
            created_at: now,
            delivered_at: None,
            last_error: None,
        };
        self.enqueue_outbound_delivery(row).await?;
        Ok(())
    }

    pub async fn enqueue_outbound_delivery(&self, row: OutboundDeliveryRow) -> Result<String> {
        let id = row.id.clone();
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO outbound_deliveries
                 (id, profile_name, chat_id, thread_id, reply_to, edit_message_id, kind, text,
                  status, attempts, max_attempts, deliver_after, next_retry_at, created_at,
                  delivered_at, last_error)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
                params![
                    row.id,
                    row.profile_name,
                    row.chat_id,
                    row.thread_id,
                    row.reply_to,
                    row.edit_message_id,
                    row.kind,
                    row.text,
                    row.status,
                    i64::from(row.attempts),
                    i64::from(row.max_attempts.max(1)),
                    row.deliver_after,
                    row.next_retry_at,
                    row.created_at,
                    row.delivered_at,
                    row.last_error,
                ],
            )?;
            Ok(id)
        })
        .await
    }

    /// Atomically transition a single `pending` outbox row to `attempting` (incrementing `attempts`)
    /// without setting `delivered_at`. Returns `None` if already claimed or terminal.
    pub async fn claim_outbound_delivery_by_id(
        &self,
        id: String,
    ) -> Result<Option<OutboundDeliveryRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let updated = tx.execute(
                "UPDATE outbound_deliveries
                 SET status = 'attempting', attempts = attempts + 1
                 WHERE id = ?1 AND status = 'pending'",
                params![id],
            )?;
            if updated == 0 {
                tx.commit()?;
                return Ok(None);
            }
            let row = tx
                .query_row(
                    "SELECT id, profile_name, chat_id, thread_id, reply_to, edit_message_id,
                            kind, text, status, attempts, max_attempts, deliver_after,
                            next_retry_at, created_at, delivered_at, last_error
                     FROM outbound_deliveries
                     WHERE id = ?1",
                    params![id],
                    map_outbound_delivery_row,
                )
                .optional()?;
            tx.commit()?;
            Ok(row)
        })
        .await
    }

    /// Atomically claim up to `limit` due `pending` outbox deliveries as `attempting`.
    /// Crucially NEVER marks `delivered_at` here; callers must call `mark_outbound_delivered`
    /// only after Telegram confirms delivery.
    pub async fn claim_due_outbound_deliveries(
        &self,
        now: i64,
        limit: usize,
    ) -> Result<Vec<OutboundDeliveryRow>> {
        let lim = limit.clamp(1, 200) as i64;
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let mut stmt = tx.prepare(
                "SELECT id FROM outbound_deliveries
                 WHERE status = 'pending' AND deliver_after <= ?1 AND next_retry_at <= ?1
                 ORDER BY deliver_after ASC, created_at ASC
                 LIMIT ?2",
            )?;
            let ids = stmt
                .query_map(params![now, lim], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            drop(stmt);

            let mut rows = Vec::with_capacity(ids.len());
            for id in ids {
                let updated = tx.execute(
                    "UPDATE outbound_deliveries
                     SET status = 'attempting', attempts = attempts + 1
                     WHERE id = ?1 AND status = 'pending'",
                    params![id],
                )?;
                if updated == 1 {
                    let row = tx.query_row(
                        "SELECT id, profile_name, chat_id, thread_id, reply_to, edit_message_id,
                                kind, text, status, attempts, max_attempts, deliver_after,
                                next_retry_at, created_at, delivered_at, last_error
                         FROM outbound_deliveries
                         WHERE id = ?1",
                        params![id],
                        map_outbound_delivery_row,
                    )?;
                    rows.push(row);
                }
            }
            tx.commit()?;
            Ok(rows)
        })
        .await
    }

    pub async fn mark_outbound_delivered(&self, id: String, delivered_at: i64) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE outbound_deliveries
                 SET status = 'delivered', delivered_at = ?1, last_error = NULL
                 WHERE id = ?2",
                params![delivered_at, id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn mark_outbound_retry_or_failed(
        &self,
        id: String,
        next_status: String,
        next_retry_at: i64,
        last_error: String,
        clear_edit_message_id: bool,
    ) -> Result<()> {
        self.exec(move |conn| {
            if clear_edit_message_id {
                conn.execute(
                    "UPDATE outbound_deliveries
                     SET status = ?1, next_retry_at = ?2, last_error = ?3, edit_message_id = NULL
                     WHERE id = ?4",
                    params![next_status, next_retry_at, last_error, id],
                )?;
            } else {
                conn.execute(
                    "UPDATE outbound_deliveries
                     SET status = ?1, next_retry_at = ?2, last_error = ?3
                     WHERE id = ?4",
                    params![next_status, next_retry_at, last_error, id],
                )?;
            }
            Ok(())
        })
        .await
    }

    /// On daemon startup, reset any rows stranded in `attempting` from a crash back to `pending`
    /// so the outbox loop replays them immediately (clearing stale `edit_message_id`).
    pub async fn reset_stale_attempting_deliveries_on_startup(&self, now: i64) -> Result<usize> {
        self.exec(move |conn| {
            let count = conn.execute(
                "UPDATE outbound_deliveries
                 SET status = 'pending',
                     next_retry_at = ?1,
                     edit_message_id = NULL,
                     last_error = 'recovered_after_restart'
                 WHERE status = 'attempting'",
                params![now],
            )?;
            Ok(count)
        })
        .await
    }

    pub async fn list_outbound_deliveries(
        &self,
        status_filter: Option<String>,
        limit: usize,
    ) -> Result<Vec<OutboundDeliveryRow>> {
        let lim = limit.clamp(1, 500) as i64;
        self.exec(move |conn| {
            let mut rows = Vec::new();
            if let Some(st) = status_filter {
                let mut stmt = conn.prepare(
                    "SELECT id, profile_name, chat_id, thread_id, reply_to, edit_message_id,
                            kind, text, status, attempts, max_attempts, deliver_after,
                            next_retry_at, created_at, delivered_at, last_error
                     FROM outbound_deliveries
                     WHERE status = ?1
                     ORDER BY created_at DESC
                     LIMIT ?2",
                )?;
                let mapped = stmt.query_map(params![st, lim], map_outbound_delivery_row)?;
                for r in mapped {
                    rows.push(r?);
                }
            } else {
                let mut stmt = conn.prepare(
                    "SELECT id, profile_name, chat_id, thread_id, reply_to, edit_message_id,
                            kind, text, status, attempts, max_attempts, deliver_after,
                            next_retry_at, created_at, delivered_at, last_error
                     FROM outbound_deliveries
                     ORDER BY created_at DESC
                     LIMIT ?1",
                )?;
                let mapped = stmt.query_map(params![lim], map_outbound_delivery_row)?;
                for r in mapped {
                    rows.push(r?);
                }
            }
            Ok(rows)
        })
        .await
    }

    pub async fn insert_background_job(&self, row: BackgroundJobRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO background_jobs
                 (job_id, profile_name, chat_id, thread_id, backend_id, workspace, prompt_preview, status,
                  result_path, result_preview, delivered_to_chat, injected_to_context,
                  created_at, started_at, finished_at, notify, parent_job_id, attempt,
                  cohort_id, remote_peer, remote_job_id, vendor_session_id, tool_calls_count,
                  auto_resume_attempts, resume_deadline, last_tool, card_id, prompt_full, model)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18,
                         ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28, ?29)",
                params![
                    row.job_id,
                    row.profile_name,
                    row.chat_id,
                    row.thread_id,
                    row.backend_id,
                    row.workspace,
                    row.prompt_preview,
                    row.status,
                    row.result_path,
                    row.result_preview,
                    if row.delivered_to_chat { 1 } else { 0 },
                    if row.injected_to_context { 1 } else { 0 },
                    row.created_at,
                    row.started_at,
                    row.finished_at,
                    if row.notify { 1 } else { 0 },
                    row.parent_job_id,
                    i64::from(row.attempt.max(1)),
                    row.cohort_id,
                    row.remote_peer,
                    row.remote_job_id,
                    row.vendor_session_id,
                    i64::from(row.tool_calls_count),
                    i64::from(row.auto_resume_attempts),
                    row.resume_deadline,
                    row.last_tool,
                    row.card_id,
                    row.prompt_full,
                    row.model,
                ],
            )?;
            Ok(())
        })
        .await
    }

    /// Transitions a queued job to `running`. Returns `true` if updated (not already terminal).
    pub async fn mark_background_job_running(
        &self,
        job_id: String,
        started_at: i64,
    ) -> Result<bool> {
        self.exec(move |conn| {
            let changed = conn.execute(
                "UPDATE background_jobs
                 SET status = 'running', started_at = COALESCE(started_at, ?2)
                 WHERE job_id = ?1 AND status IN ('queued', 'running')",
                params![job_id, started_at],
            )?;
            Ok(changed == 1)
        })
        .await
    }

    pub async fn update_background_job_prompt_preview(
        &self,
        job_id: String,
        prompt_preview: String,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET prompt_preview = ?2
                 WHERE job_id = ?1",
                params![job_id, prompt_preview],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_background_job_backend(
        &self,
        job_id: String,
        backend_id: String,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET backend_id = ?2
                 WHERE job_id = ?1",
                params![job_id, backend_id],
            )?;
            Ok(())
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn finish_background_job(
        &self,
        job_id: String,
        status: String,
        result_path: Option<String>,
        result_preview: Option<String>,
        delivered_to_chat: bool,
        finished_at: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET status = ?2,
                     result_path = COALESCE(?3, result_path),
                     result_preview = COALESCE(?4, result_preview),
                     delivered_to_chat = ?5,
                     finished_at = ?6
                 WHERE job_id = ?1",
                params![
                    job_id,
                    status,
                    result_path,
                    result_preview,
                    if delivered_to_chat { 1 } else { 0 },
                    finished_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_background_job_delivery(
        &self,
        job_id: String,
        delivered_to_chat: bool,
        injected_to_context: bool,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET delivered_to_chat = ?2,
                     injected_to_context = ?3
                 WHERE job_id = ?1",
                params![
                    job_id,
                    if delivered_to_chat { 1 } else { 0 },
                    if injected_to_context { 1 } else { 0 },
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn set_background_job_injected(
        &self,
        job_id: String,
        injected_to_context: bool,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET injected_to_context = ?2
                 WHERE job_id = ?1",
                params![job_id, if injected_to_context { 1 } else { 0 }],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_background_job_vendor_session(
        &self,
        job_id: String,
        vendor_session_id: String,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET vendor_session_id = ?2
                 WHERE job_id = ?1",
                params![job_id, vendor_session_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_background_job_progress_meta(
        &self,
        job_id: String,
        tool_calls_count: u32,
        last_tool: Option<String>,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET tool_calls_count = MAX(tool_calls_count, ?2),
                     last_tool = COALESCE(?3, last_tool)
                 WHERE job_id = ?1",
                params![job_id, i64::from(tool_calls_count), last_tool],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn increment_background_job_auto_resume(&self, job_id: String) -> Result<u8> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE background_jobs
                 SET auto_resume_attempts = auto_resume_attempts + 1
                 WHERE job_id = ?1",
                params![job_id],
            )?;
            let next: i64 = conn
                .query_row(
                    "SELECT auto_resume_attempts FROM background_jobs WHERE job_id = ?1",
                    params![job_id],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            Ok(next.clamp(0, u8::MAX as i64) as u8)
        })
        .await
    }

    pub async fn list_background_jobs_by_cohort(
        &self,
        cohort_id: String,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE cohort_id = ?1
                 ORDER BY created_at ASC, job_id ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![cohort_id], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// List direct child jobs linked to `parent_job_id` (retries and worker-spawned sub-jobs).
    pub async fn list_background_jobs_by_parent(
        &self,
        parent_job_id: String,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE parent_job_id = ?1
                 ORDER BY created_at ASC, job_id ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![parent_job_id], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn list_active_peer_jobs(&self) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE remote_peer IS NOT NULL
                   AND remote_job_id IS NOT NULL
                   AND status IN ('running', 'queued', 'finishing', 'steering')
                 ORDER BY created_at ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map([], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn list_non_terminal_background_jobs(&self) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE status IN ('running', 'queued', 'finishing', 'steering')
                 ORDER BY created_at ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map([], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Return recent terminal jobs (`completed | failed | timed_out | interrupted`) that requested
    /// notifications (`notify = 1`, `chat_id != 0`) but were never delivered to chat (e.g. daemon
    /// crashed or restarted mid-synthetic-turn). Excludes `cancelled` jobs and rows older than `since_ts`.
    pub async fn list_undelivered_recent_terminal_jobs(
        &self,
        since_ts: i64,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE status IN ('completed', 'failed', 'timed_out', 'interrupted')
                   AND notify = 1
                   AND chat_id != 0
                   AND delivered_to_chat = 0
                   AND COALESCE(finished_at, created_at) >= ?1
                 ORDER BY COALESCE(finished_at, created_at) ASC, created_at ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![since_ts], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Return active (`running`/`queued`/`finishing`/`steering`) + recent terminal jobs
    /// (`COALESCE(finished_at, created_at) >= since_ts`) for `(profile_name, chat_id)`,
    /// ordered active-first then newest-first, capped at `limit`.
    pub async fn list_session_context_jobs(
        &self,
        profile_name: String,
        chat_id: i64,
        since_ts: i64,
        limit: usize,
    ) -> Result<Vec<BackgroundJobRow>> {
        let cap = limit.clamp(1, 50) as i64;
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE profile_name = ?1
                   AND chat_id = ?2
                   AND (
                     status IN ('running', 'queued', 'finishing', 'steering')
                     OR COALESCE(finished_at, created_at) >= ?3
                   )
                 ORDER BY CASE WHEN status IN ('running', 'queued', 'finishing', 'steering') THEN 0 ELSE 1 END,
                          COALESCE(finished_at, created_at) DESC,
                          created_at DESC
                 LIMIT ?4"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![profile_name, chat_id, since_ts, cap], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn get_background_job(&self, job_id: String) -> Result<Option<BackgroundJobRow>> {
        self.exec(move |conn| {
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs WHERE job_id = ?1"
            );
            let row = conn
                .query_row(&sql, params![job_id], map_background_job_row)
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn list_background_jobs(
        &self,
        profile_name: Option<String>,
        chat_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<BackgroundJobRow>> {
        let cap = limit.clamp(1, 200) as i64;
        self.exec(move |conn| {
            let mut rows = Vec::new();
            match (profile_name, chat_id) {
                (Some(p), Some(cid)) => {
                    let sql = format!(
                        "SELECT {BACKGROUND_JOB_SELECT_COLS}
                         FROM background_jobs
                         WHERE profile_name = ?1 AND chat_id = ?2
                         ORDER BY CASE WHEN status IN ('running', 'queued', 'finishing', 'steering') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?3"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mapped = stmt.query_map(params![p, cid, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (Some(p), None) => {
                    let sql = format!(
                        "SELECT {BACKGROUND_JOB_SELECT_COLS}
                         FROM background_jobs
                         WHERE profile_name = ?1
                         ORDER BY CASE WHEN status IN ('running', 'queued', 'finishing', 'steering') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mapped = stmt.query_map(params![p, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (None, Some(cid)) => {
                    let sql = format!(
                        "SELECT {BACKGROUND_JOB_SELECT_COLS}
                         FROM background_jobs
                         WHERE chat_id = ?1
                         ORDER BY CASE WHEN status IN ('running', 'queued', 'finishing', 'steering') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mapped = stmt.query_map(params![cid, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (None, None) => {
                    let sql = format!(
                        "SELECT {BACKGROUND_JOB_SELECT_COLS}
                         FROM background_jobs
                         ORDER BY CASE WHEN status IN ('running', 'queued', 'finishing', 'steering') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?1"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mapped = stmt.query_map(params![cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    /// Return `(running_or_queued_count, recent_count_since)` for background jobs (optionally scoped to a profile).
    pub async fn count_background_jobs_summary(
        &self,
        profile_name: Option<String>,
        since_ts: i64,
    ) -> Result<(usize, usize)> {
        self.exec(move |conn| {
            let (running, recent): (i64, i64) = if let Some(p) = profile_name {
                let running: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM background_jobs
                     WHERE profile_name = ?1 AND status IN ('running', 'queued', 'finishing', 'steering')",
                    params![p],
                    |r| r.get(0),
                )?;
                let recent: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM background_jobs
                     WHERE profile_name = ?1 AND created_at >= ?2",
                    params![p, since_ts],
                    |r| r.get(0),
                )?;
                (running, recent)
            } else {
                let running: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM background_jobs
                     WHERE status IN ('running', 'queued', 'finishing', 'steering')",
                    [],
                    |r| r.get(0),
                )?;
                let recent: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM background_jobs
                     WHERE created_at >= ?1",
                    params![since_ts],
                    |r| r.get(0),
                )?;
                (running, recent)
            };
            Ok((running.max(0) as usize, recent.max(0) as usize))
        })
        .await
    }

    /// Atomically returns all finished background jobs for `(profile_name, chat_id)` not yet
    /// bridged into interactive context, marking `injected_to_context = 1` in the same transaction.
    pub async fn take_uninjected_completed_jobs(
        &self,
        profile_name: String,
        chat_id: i64,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.take_uninjected_completed_jobs_excluding(profile_name, chat_id, Vec::new())
            .await
    }

    /// Atomically returns all finished background jobs for `(profile_name, chat_id)` not yet
    /// bridged into interactive context—excluding any `job_id` in `exclude_ids` (e.g. currently
    /// queued/running in-flight synthetic completion turns)—and marks returned rows
    /// `injected_to_context = 1` in the same transaction.
    pub async fn take_uninjected_completed_jobs_excluding(
        &self,
        profile_name: String,
        chat_id: i64,
        exclude_ids: Vec<String>,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let excluded: std::collections::HashSet<String> = exclude_ids.into_iter().collect();
            let tx = conn.transaction()?;
            let sql = format!(
                "SELECT {BACKGROUND_JOB_SELECT_COLS}
                 FROM background_jobs
                 WHERE profile_name = ?1
                   AND chat_id = ?2
                   AND injected_to_context = 0
                   AND status IN ('completed', 'failed', 'cancelled', 'timed_out', 'interrupted')
                 ORDER BY COALESCE(finished_at, created_at) ASC, created_at ASC"
            );
            let mut stmt = tx.prepare(&sql)?;
            let mut rows: Vec<BackgroundJobRow> = stmt
                .query_map(params![profile_name, chat_id], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?
                .into_iter()
                .filter(|r| !excluded.contains(&r.job_id))
                .collect();
            drop(stmt);

            for row in &mut rows {
                tx.execute(
                    "UPDATE background_jobs SET injected_to_context = 1 WHERE job_id = ?1",
                    params![row.job_id],
                )?;
                row.injected_to_context = true;
            }
            tx.commit()?;
            Ok(rows)
        })
        .await
    }

    /// Periodic janitor pruning expired audit/permission/notification rows (P1-7).
    pub async fn prune_old_rows(&self) -> Result<usize> {
        let now = unix_now();
        let cutoff_24h = now - 86_400;
        let cutoff_7d = now - 7 * 86_400;
        self.exec(move |conn| {
            let mut total = 0usize;
            total += conn.execute(
                "DELETE FROM trigger_audit WHERE created_at < ?1",
                params![cutoff_24h],
            )?;
            total += conn.execute(
                "DELETE FROM pending_permissions WHERE resolved_at IS NOT NULL AND resolved_at < ?1",
                params![cutoff_7d],
            )?;
            total += conn.execute(
                "DELETE FROM deferred_notifications WHERE delivered_at IS NOT NULL AND delivered_at < ?1",
                params![cutoff_7d],
            )?;
            total += conn.execute(
                "DELETE FROM outbound_deliveries
                 WHERE status IN ('delivered', 'failed')
                   AND COALESCE(delivered_at, created_at) < ?1",
                params![cutoff_7d],
            )?;
            total += conn.execute(
                "DELETE FROM background_jobs WHERE finished_at IS NOT NULL AND finished_at < ?1 AND injected_to_context = 1",
                params![cutoff_7d],
            )?;
            total += conn.execute(
                "DELETE FROM pending_rule_proposals WHERE status != 'pending' AND created_at < ?1",
                params![cutoff_7d],
            )?;
            Ok(total)
        })
        .await
    }

    pub async fn get_review_counters(
        &self,
        profile_name: String,
        chat_id: i64,
    ) -> Result<ReviewCountersRow> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT profile_name, chat_id, turns_since_memory, tools_since_skill,
                            last_reviewed_turn_id, last_review_at
                     FROM review_counters
                     WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile_name, chat_id],
                    map_review_counters_row,
                )
                .optional()?;
            Ok(row.unwrap_or(ReviewCountersRow {
                profile_name,
                chat_id,
                turns_since_memory: 0,
                tools_since_skill: 0,
                last_reviewed_turn_id: 0,
                last_review_at: 0,
            }))
        })
        .await
    }

    pub async fn increment_review_counters(
        &self,
        profile_name: String,
        chat_id: i64,
        turns_delta: u32,
        tools_delta: u32,
    ) -> Result<ReviewCountersRow> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO review_counters
                 (profile_name, chat_id, turns_since_memory, tools_since_skill, last_reviewed_turn_id, last_review_at)
                 VALUES (?1, ?2, ?3, ?4, 0, 0)
                 ON CONFLICT(profile_name, chat_id) DO UPDATE SET
                   turns_since_memory = review_counters.turns_since_memory + excluded.turns_since_memory,
                   tools_since_skill = review_counters.tools_since_skill + excluded.tools_since_skill",
                params![profile_name, chat_id, turns_delta as i64, tools_delta as i64],
            )?;
            let row = conn.query_row(
                "SELECT profile_name, chat_id, turns_since_memory, tools_since_skill,
                        last_reviewed_turn_id, last_review_at
                 FROM review_counters
                 WHERE profile_name = ?1 AND chat_id = ?2",
                params![profile_name, chat_id],
                map_review_counters_row,
            )?;
            Ok(row)
        })
        .await
    }

    pub async fn reset_review_counters(
        &self,
        profile_name: String,
        chat_id: i64,
        reset_memory: bool,
        reset_skill: bool,
        last_reviewed_turn_id: Option<i64>,
        last_review_at: Option<i64>,
    ) -> Result<ReviewCountersRow> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT OR IGNORE INTO review_counters
                 (profile_name, chat_id, turns_since_memory, tools_since_skill, last_reviewed_turn_id, last_review_at)
                 VALUES (?1, ?2, 0, 0, 0, 0)",
                params![profile_name, chat_id],
            )?;
            if reset_memory {
                conn.execute(
                    "UPDATE review_counters SET turns_since_memory = 0 WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile_name, chat_id],
                )?;
            }
            if reset_skill {
                conn.execute(
                    "UPDATE review_counters SET tools_since_skill = 0 WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile_name, chat_id],
                )?;
            }
            if let Some(tid) = last_reviewed_turn_id {
                conn.execute(
                    "UPDATE review_counters SET last_reviewed_turn_id = ?3 WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile_name, chat_id, tid],
                )?;
            }
            if let Some(ts) = last_review_at {
                conn.execute(
                    "UPDATE review_counters SET last_review_at = ?3 WHERE profile_name = ?1 AND chat_id = ?2",
                    params![profile_name, chat_id, ts],
                )?;
            }
            let row = conn.query_row(
                "SELECT profile_name, chat_id, turns_since_memory, tools_since_skill,
                        last_reviewed_turn_id, last_review_at
                 FROM review_counters
                 WHERE profile_name = ?1 AND chat_id = ?2",
                params![profile_name, chat_id],
                map_review_counters_row,
            )?;
            Ok(row)
        })
        .await
    }

    pub async fn list_review_counters(
        &self,
        profile_name: Option<String>,
    ) -> Result<Vec<ReviewCountersRow>> {
        self.exec(move |conn| {
            let mut rows = Vec::new();
            match profile_name {
                Some(p) => {
                    let prefix = format!("{p}:topic:%");
                    let mut stmt = conn.prepare(
                        "SELECT profile_name, chat_id, turns_since_memory, tools_since_skill,
                                last_reviewed_turn_id, last_review_at
                         FROM review_counters
                         WHERE profile_name = ?1 OR profile_name LIKE ?2
                         ORDER BY profile_name ASC, chat_id ASC",
                    )?;
                    for item in stmt.query_map(params![p, prefix], map_review_counters_row)? {
                        rows.push(item?);
                    }
                }
                None => {
                    let mut stmt = conn.prepare(
                        "SELECT profile_name, chat_id, turns_since_memory, tools_since_skill,
                                last_reviewed_turn_id, last_review_at
                         FROM review_counters
                         ORDER BY profile_name ASC, chat_id ASC",
                    )?;
                    for item in stmt.query_map([], map_review_counters_row)? {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    pub async fn insert_self_review_ledger(&self, row: SelfReviewLedgerRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO self_review_ledger
                 (id, profile_name, chat_id, trigger_kind, summary, changed_files_json, snapshot_dir, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    row.id,
                    row.profile_name,
                    row.chat_id,
                    row.trigger_kind,
                    row.summary,
                    row.changed_files_json,
                    row.snapshot_dir,
                    row.created_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_self_review_ledger(&self, id: String) -> Result<Option<SelfReviewLedgerRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT id, profile_name, chat_id, trigger_kind, summary,
                            changed_files_json, snapshot_dir, created_at
                     FROM self_review_ledger
                     WHERE id = ?1",
                    params![id],
                    map_self_review_ledger_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn list_self_review_ledger(
        &self,
        profile_name: Option<String>,
        limit: usize,
    ) -> Result<Vec<SelfReviewLedgerRow>> {
        let cap = limit.clamp(1, 200) as i64;
        self.exec(move |conn| {
            let mut rows = Vec::new();
            match profile_name {
                Some(p) => {
                    let prefix = format!("{p}:topic:%");
                    let mut stmt = conn.prepare(
                        "SELECT id, profile_name, chat_id, trigger_kind, summary,
                                changed_files_json, snapshot_dir, created_at
                         FROM self_review_ledger
                         WHERE profile_name = ?1 OR profile_name LIKE ?2
                         ORDER BY created_at DESC, id DESC
                         LIMIT ?3",
                    )?;
                    for item in stmt.query_map(params![p, prefix, cap], map_self_review_ledger_row)? {
                        rows.push(item?);
                    }
                }
                None => {
                    let mut stmt = conn.prepare(
                        "SELECT id, profile_name, chat_id, trigger_kind, summary,
                                changed_files_json, snapshot_dir, created_at
                         FROM self_review_ledger
                         ORDER BY created_at DESC, id DESC
                         LIMIT ?1",
                    )?;
                    for item in stmt.query_map(params![cap], map_self_review_ledger_row)? {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    pub async fn insert_pending_rule_proposal(&self, row: PendingRuleProposalRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO pending_rule_proposals
                 (token, profile_name, chat_id, target_file, proposal_path, rationale, diff_preview, status, created_at, expires_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    row.token,
                    row.profile_name,
                    row.chat_id,
                    row.target_file,
                    row.proposal_path,
                    row.rationale,
                    row.diff_preview,
                    row.status,
                    row.created_at,
                    row.expires_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_pending_rule_proposal(
        &self,
        token: String,
    ) -> Result<Option<PendingRuleProposalRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT token, profile_name, chat_id, target_file, proposal_path,
                            rationale, diff_preview, status, created_at, expires_at
                     FROM pending_rule_proposals
                     WHERE token = ?1",
                    params![token],
                    map_pending_rule_proposal_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn list_pending_rule_proposals(
        &self,
        profile_name: Option<String>,
        only_pending: bool,
    ) -> Result<Vec<PendingRuleProposalRow>> {
        self.exec(move |conn| {
            let mut rows = Vec::new();
            match (profile_name, only_pending) {
                (Some(p), true) => {
                    let mut stmt = conn.prepare(
                        "SELECT token, profile_name, chat_id, target_file, proposal_path,
                                rationale, diff_preview, status, created_at, expires_at
                         FROM pending_rule_proposals
                         WHERE profile_name = ?1 AND status = 'pending'
                         ORDER BY created_at DESC",
                    )?;
                    for item in stmt.query_map(params![p], map_pending_rule_proposal_row)? {
                        rows.push(item?);
                    }
                }
                (Some(p), false) => {
                    let mut stmt = conn.prepare(
                        "SELECT token, profile_name, chat_id, target_file, proposal_path,
                                rationale, diff_preview, status, created_at, expires_at
                         FROM pending_rule_proposals
                         WHERE profile_name = ?1
                         ORDER BY created_at DESC",
                    )?;
                    for item in stmt.query_map(params![p], map_pending_rule_proposal_row)? {
                        rows.push(item?);
                    }
                }
                (None, true) => {
                    let mut stmt = conn.prepare(
                        "SELECT token, profile_name, chat_id, target_file, proposal_path,
                                rationale, diff_preview, status, created_at, expires_at
                         FROM pending_rule_proposals
                         WHERE status = 'pending'
                         ORDER BY created_at DESC",
                    )?;
                    for item in stmt.query_map([], map_pending_rule_proposal_row)? {
                        rows.push(item?);
                    }
                }
                (None, false) => {
                    let mut stmt = conn.prepare(
                        "SELECT token, profile_name, chat_id, target_file, proposal_path,
                                rationale, diff_preview, status, created_at, expires_at
                         FROM pending_rule_proposals
                         ORDER BY created_at DESC",
                    )?;
                    for item in stmt.query_map([], map_pending_rule_proposal_row)? {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    /// Atomic compare-and-set transition for rule proposals (`pending -> applied | dismissed`).
    /// Returns `Some(row)` iff this call won the CAS (`changes() == 1`).
    pub async fn resolve_rule_proposal_cas(
        &self,
        token: String,
        chat_id: i64,
        new_status: String,
    ) -> Result<Option<PendingRuleProposalRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let changed = tx.execute(
                "UPDATE pending_rule_proposals
                 SET status = ?1
                 WHERE token = ?2 AND chat_id = ?3 AND status = 'pending' AND expires_at > ?4",
                params![new_status, token, chat_id, now],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT token, profile_name, chat_id, target_file, proposal_path,
                        rationale, diff_preview, status, created_at, expires_at
                 FROM pending_rule_proposals
                 WHERE token = ?1",
                params![token],
                map_pending_rule_proposal_row,
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Self-Heal Phase 2 SHA-bound Approval Cards (schema v12)
    // -----------------------------------------------------------------------

    pub async fn insert_self_heal_approval(&self, row: SelfHealApprovalRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO self_heal_approvals
                 (token, card_id, profile_name, chat_id, branch_name, worktree_path, base_ref,
                  head_sha, risk_tier, risk_reasons_json, diff_stats, test_names_json,
                  reviewer_verdict, status, merge_commit_sha, created_at, expires_at, resolved_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
                params![
                    row.token,
                    row.card_id,
                    row.profile_name,
                    row.chat_id,
                    row.branch_name,
                    row.worktree_path,
                    row.base_ref,
                    row.head_sha,
                    row.risk_tier,
                    row.risk_reasons_json,
                    row.diff_stats,
                    row.test_names_json,
                    row.reviewer_verdict,
                    row.status,
                    row.merge_commit_sha,
                    row.created_at,
                    row.expires_at,
                    row.resolved_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_self_heal_approval(
        &self,
        token: String,
    ) -> Result<Option<SelfHealApprovalRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT token, card_id, profile_name, chat_id, branch_name, worktree_path,
                            base_ref, head_sha, risk_tier, risk_reasons_json, diff_stats,
                            test_names_json, reviewer_verdict, status, merge_commit_sha,
                            created_at, expires_at, resolved_at
                     FROM self_heal_approvals
                     WHERE token = ?1",
                    params![token],
                    map_self_heal_approval_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn get_latest_self_heal_approval_for_card(
        &self,
        card_id: String,
    ) -> Result<Option<SelfHealApprovalRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT token, card_id, profile_name, chat_id, branch_name, worktree_path,
                            base_ref, head_sha, risk_tier, risk_reasons_json, diff_stats,
                            test_names_json, reviewer_verdict, status, merge_commit_sha,
                            created_at, expires_at, resolved_at
                     FROM self_heal_approvals
                     WHERE card_id = ?1
                     ORDER BY created_at DESC
                     LIMIT 1",
                    params![card_id],
                    map_self_heal_approval_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn list_self_heal_approvals(
        &self,
        only_pending: bool,
    ) -> Result<Vec<SelfHealApprovalRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            let mut rows = Vec::new();
            if only_pending {
                let mut stmt = conn.prepare(
                    "SELECT token, card_id, profile_name, chat_id, branch_name, worktree_path,
                            base_ref, head_sha, risk_tier, risk_reasons_json, diff_stats,
                            test_names_json, reviewer_verdict, status, merge_commit_sha,
                            created_at, expires_at, resolved_at
                     FROM self_heal_approvals
                     WHERE status = 'pending' AND expires_at > ?1
                     ORDER BY created_at DESC",
                )?;
                for item in stmt.query_map(params![now], map_self_heal_approval_row)? {
                    rows.push(item?);
                }
            } else {
                let mut stmt = conn.prepare(
                    "SELECT token, card_id, profile_name, chat_id, branch_name, worktree_path,
                            base_ref, head_sha, risk_tier, risk_reasons_json, diff_stats,
                            test_names_json, reviewer_verdict, status, merge_commit_sha,
                            created_at, expires_at, resolved_at
                     FROM self_heal_approvals
                     ORDER BY created_at DESC
                     LIMIT 50",
                )?;
                for item in stmt.query_map([], map_self_heal_approval_row)? {
                    rows.push(item?);
                }
            }
            Ok(rows)
        })
        .await
    }

    /// Atomic compare-and-set transition for SHA-bound self-heal approval cards.
    /// Strictly verifies `token`, exact `head_sha`, `chat_id`, `status = 'pending'`, and `expires_at > now`.
    pub async fn resolve_self_heal_approval_cas(
        &self,
        token: String,
        expected_head_sha: String,
        chat_id: i64,
        new_status: String,
        now_unix: i64,
    ) -> Result<Option<SelfHealApprovalRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let changed = tx.execute(
                "UPDATE self_heal_approvals
                 SET status = ?1, resolved_at = ?5
                 WHERE token = ?2 AND head_sha = ?3 AND chat_id = ?4
                   AND status = 'pending' AND expires_at > ?5",
                params![new_status, token, expected_head_sha, chat_id, now_unix],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT token, card_id, profile_name, chat_id, branch_name, worktree_path,
                        base_ref, head_sha, risk_tier, risk_reasons_json, diff_stats,
                        test_names_json, reviewer_verdict, status, merge_commit_sha,
                        created_at, expires_at, resolved_at
                 FROM self_heal_approvals
                 WHERE token = ?1",
                params![token],
                map_self_heal_approval_row,
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    pub async fn record_self_heal_merge_commit(
        &self,
        token: String,
        merge_commit_sha: String,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE self_heal_approvals SET merge_commit_sha = ?1 WHERE token = ?2",
                params![merge_commit_sha, token],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn mark_self_heal_approval_merged(
        &self,
        token: String,
        merge_commit_sha: String,
        resolved_at: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE self_heal_approvals
                 SET status = 'approved', merge_commit_sha = ?1, resolved_at = ?2
                 WHERE token = ?3",
                params![merge_commit_sha, resolved_at, token],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn mark_self_heal_approval_merge_failed(
        &self,
        token: String,
        resolved_at: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE self_heal_approvals
                 SET status = 'merge_failed', resolved_at = ?1
                 WHERE token = ?2",
                params![resolved_at, token],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn prune_old_self_heal_approvals(&self, older_than_ts: i64) -> Result<usize> {
        self.exec(move |conn| {
            let deleted = conn.execute(
                "DELETE FROM self_heal_approvals
                 WHERE (status != 'pending' AND COALESCE(resolved_at, created_at) < ?1)
                    OR (status = 'pending' AND expires_at < ?1)",
                params![older_than_ts],
            )?;
            Ok(deleted)
        })
        .await
    }

    // ── Generic 1-Tap Action Approvals (`action_approvals`) ────────────────────

    pub async fn insert_action_approval(&self, row: ActionApprovalRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO action_approvals (
                    approval_id, token, profile_name, chat_id, handler_name, title, summary,
                    payload_json, payload_sha256, buttons_json, status, selected_mode,
                    approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                    message_id
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                    ?8, ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17,
                    ?18
                 )",
                params![
                    row.approval_id,
                    row.token,
                    row.profile_name,
                    row.chat_id,
                    row.handler_name,
                    row.title,
                    row.summary,
                    row.payload_json,
                    row.payload_sha256,
                    row.buttons_json,
                    row.status,
                    row.selected_mode,
                    row.approved_by_user_id,
                    row.approved_at,
                    row.expires_at,
                    row.created_at,
                    row.result_summary,
                    row.message_id,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn set_action_approval_message_id(
        &self,
        approval_id: String,
        message_id: i64,
    ) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "UPDATE action_approvals SET message_id = ?1 WHERE approval_id = ?2",
                params![message_id, approval_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_action_approval(
        &self,
        approval_id: String,
    ) -> Result<Option<ActionApprovalRow>> {
        self.exec(move |conn| {
            conn.query_row(
                "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                        payload_json, payload_sha256, buttons_json, status, selected_mode,
                        approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                        message_id
                 FROM action_approvals
                 WHERE approval_id = ?1",
                params![approval_id],
                map_action_approval_row,
            )
            .optional()
            .map_err(anyhow::Error::from)
        })
        .await
    }

    pub async fn get_action_approval_by_token(
        &self,
        token: String,
    ) -> Result<Option<ActionApprovalRow>> {
        self.exec(move |conn| {
            conn.query_row(
                "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                        payload_json, payload_sha256, buttons_json, status, selected_mode,
                        approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                        message_id
                 FROM action_approvals
                 WHERE token = ?1",
                params![token],
                map_action_approval_row,
            )
            .optional()
            .map_err(anyhow::Error::from)
        })
        .await
    }

    pub async fn list_action_approvals(
        &self,
        profile_name: Option<String>,
        status: Option<String>,
        limit: usize,
    ) -> Result<Vec<ActionApprovalRow>> {
        let lim = limit.clamp(1, 200) as i64;
        self.exec(move |conn| {
            let mut rows = Vec::new();
            match (profile_name, status) {
                (Some(p), Some(s)) => {
                    let mut stmt = conn.prepare(
                        "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                                payload_json, payload_sha256, buttons_json, status, selected_mode,
                                approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                                message_id
                         FROM action_approvals
                         WHERE profile_name = ?1 AND status = ?2
                         ORDER BY created_at DESC
                         LIMIT ?3",
                    )?;
                    for item in stmt.query_map(params![p, s, lim], map_action_approval_row)? {
                        rows.push(item?);
                    }
                }
                (Some(p), None) => {
                    let mut stmt = conn.prepare(
                        "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                                payload_json, payload_sha256, buttons_json, status, selected_mode,
                                approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                                message_id
                         FROM action_approvals
                         WHERE profile_name = ?1
                         ORDER BY created_at DESC
                         LIMIT ?2",
                    )?;
                    for item in stmt.query_map(params![p, lim], map_action_approval_row)? {
                        rows.push(item?);
                    }
                }
                (None, Some(s)) => {
                    let mut stmt = conn.prepare(
                        "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                                payload_json, payload_sha256, buttons_json, status, selected_mode,
                                approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                                message_id
                         FROM action_approvals
                         WHERE status = ?1
                         ORDER BY created_at DESC
                         LIMIT ?2",
                    )?;
                    for item in stmt.query_map(params![s, lim], map_action_approval_row)? {
                        rows.push(item?);
                    }
                }
                (None, None) => {
                    let mut stmt = conn.prepare(
                        "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                                payload_json, payload_sha256, buttons_json, status, selected_mode,
                                approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                                message_id
                         FROM action_approvals
                         ORDER BY created_at DESC
                         LIMIT ?1",
                    )?;
                    for item in stmt.query_map(params![lim], map_action_approval_row)? {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    /// Atomic `BEGIN IMMEDIATE` CAS transitioning `pending -> executing` ONLY when:
    /// - `token` and `chat_id` match
    /// - `status == 'pending'`
    /// - `expires_at > now_ts`
    /// - `mode` exists among the card's declared buttons in `buttons_json`
    pub async fn try_claim_action_approval(
        &self,
        token: String,
        chat_id: i64,
        user_id: i64,
        mode: String,
        now_ts: i64,
    ) -> Result<Option<ActionApprovalRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let existing = tx
                .query_row(
                    "SELECT buttons_json
                     FROM action_approvals
                     WHERE token = ?1 AND chat_id = ?2 AND status = 'pending' AND expires_at > ?3",
                    params![token, chat_id, now_ts],
                    |r| r.get::<_, String>(0),
                )
                .optional()?;
            let Some(buttons_json) = existing else {
                tx.rollback()?;
                return Ok(None);
            };
            let buttons: Vec<crate::approvals::ActionApprovalButton> =
                serde_json::from_str(&buttons_json).unwrap_or_default();
            if !buttons.iter().any(|b| b.mode == mode) {
                tx.rollback()?;
                return Ok(None);
            }
            let changed = tx.execute(
                "UPDATE action_approvals
                 SET status = 'executing',
                     selected_mode = ?1,
                     approved_by_user_id = ?2,
                     approved_at = ?3
                 WHERE token = ?4 AND chat_id = ?5 AND status = 'pending' AND expires_at > ?3",
                params![mode, user_id, now_ts, token, chat_id],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                        payload_json, payload_sha256, buttons_json, status, selected_mode,
                        approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                        message_id
                 FROM action_approvals
                 WHERE token = ?1",
                params![token],
                map_action_approval_row,
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    /// Atomic `BEGIN IMMEDIATE` cancellation from an owner Telegram `cancel` callback button.
    pub async fn cancel_action_approval_by_token(
        &self,
        token: String,
        chat_id: i64,
        user_id: i64,
        now_ts: i64,
    ) -> Result<Option<ActionApprovalRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let changed = tx.execute(
                "UPDATE action_approvals
                 SET status = 'cancelled',
                     selected_mode = 'cancel',
                     approved_by_user_id = ?1,
                     approved_at = ?2,
                     result_summary = 'Cancelled by owner'
                 WHERE token = ?3 AND chat_id = ?4 AND status = 'pending' AND expires_at > ?2",
                params![user_id, now_ts, token, chat_id],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                        payload_json, payload_sha256, buttons_json, status, selected_mode,
                        approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                        message_id
                 FROM action_approvals
                 WHERE token = ?1",
                params![token],
                map_action_approval_row,
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    /// Atomic `BEGIN IMMEDIATE` cancellation by `approval_id` (used by HTTP/CLI `cancel`).
    pub async fn cancel_action_approval(
        &self,
        approval_id: String,
        reason: String,
    ) -> Result<Option<ActionApprovalRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let changed = tx.execute(
                "UPDATE action_approvals
                 SET status = 'cancelled',
                     result_summary = ?1
                 WHERE approval_id = ?2 AND status = 'pending'",
                params![reason, approval_id],
            )?;
            if changed != 1 {
                tx.rollback()?;
                return Ok(None);
            }
            let row = tx.query_row(
                "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary,
                        payload_json, payload_sha256, buttons_json, status, selected_mode,
                        approved_by_user_id, approved_at, expires_at, created_at, result_summary,
                        message_id
                 FROM action_approvals
                 WHERE approval_id = ?1",
                params![approval_id],
                map_action_approval_row,
            )?;
            tx.commit()?;
            Ok(Some(row))
        })
        .await
    }

    /// Mark an `executing` (or `pending` on delivery failure) action approval as `executed` or `failed`.
    pub async fn complete_action_approval(
        &self,
        approval_id: String,
        status: String,
        result_summary: String,
    ) -> Result<bool> {
        self.exec(move |conn| {
            let changed = conn.execute(
                "UPDATE action_approvals
                 SET status = ?1, result_summary = ?2
                 WHERE approval_id = ?3 AND status IN ('executing', 'pending')",
                params![status, result_summary, approval_id],
            )?;
            Ok(changed == 1)
        })
        .await
    }

    pub async fn mark_self_heal_approval_reverted(&self, card_id: String) -> Result<bool> {
        let now = unix_now();
        self.exec(move |conn| {
            let changed = conn.execute(
                "UPDATE self_heal_approvals
                 SET status = 'reverted', resolved_at = ?2
                 WHERE card_id = ?1 AND status = 'approved'",
                params![card_id, now],
            )?;
            Ok(changed > 0)
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Standing Intents (0-LLM FTS5 prospective memory, schema v10)
    // -----------------------------------------------------------------------

    pub async fn insert_standing_intent(&self, row: StandingIntentRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO standing_intents
                 (id, profile_name, trigger_terms, action_note, max_fires, fire_count,
                  cooldown_secs, last_fired_at, created_at, expires_at, enabled)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(id) DO UPDATE SET
                   profile_name = excluded.profile_name,
                   trigger_terms = excluded.trigger_terms,
                   action_note = excluded.action_note,
                   max_fires = excluded.max_fires,
                   cooldown_secs = excluded.cooldown_secs,
                   expires_at = excluded.expires_at,
                   enabled = excluded.enabled",
                params![
                    row.id,
                    row.profile_name,
                    row.trigger_terms,
                    row.action_note,
                    row.max_fires as i64,
                    row.fire_count as i64,
                    row.cooldown_secs,
                    row.last_fired_at,
                    row.created_at,
                    row.expires_at,
                    if row.enabled { 1i64 } else { 0i64 },
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn list_standing_intents(
        &self,
        profile_name: Option<String>,
        include_inactive: bool,
    ) -> Result<Vec<StandingIntentRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            let mut rows = Vec::new();
            let base = "SELECT id, profile_name, trigger_terms, action_note, max_fires, fire_count,
                               cooldown_secs, last_fired_at, created_at, expires_at, enabled
                        FROM standing_intents";
            let sql = match (&profile_name, include_inactive) {
                (Some(_), true) => format!(
                    "{base} WHERE (profile_name = ?1 OR profile_name = '*') ORDER BY created_at DESC"
                ),
                (Some(_), false) => format!(
                    "{base} WHERE (profile_name = ?1 OR profile_name = '*')
                       AND enabled = 1
                       AND (expires_at = 0 OR expires_at > ?2)
                       AND (max_fires = 0 OR fire_count < max_fires)
                     ORDER BY created_at DESC"
                ),
                (None, true) => format!("{base} ORDER BY created_at DESC"),
                (None, false) => format!(
                    "{base} WHERE enabled = 1
                       AND (expires_at = 0 OR expires_at > ?1)
                       AND (max_fires = 0 OR fire_count < max_fires)
                     ORDER BY created_at DESC"
                ),
            };
            let mut stmt = conn.prepare(&sql)?;
            match (&profile_name, include_inactive) {
                (Some(p), true) => {
                    for item in stmt.query_map(params![p], map_standing_intent_row)? {
                        rows.push(item?);
                    }
                }
                (Some(p), false) => {
                    for item in stmt.query_map(params![p, now], map_standing_intent_row)? {
                        rows.push(item?);
                    }
                }
                (None, true) => {
                    for item in stmt.query_map([], map_standing_intent_row)? {
                        rows.push(item?);
                    }
                }
                (None, false) => {
                    for item in stmt.query_map(params![now], map_standing_intent_row)? {
                        rows.push(item?);
                    }
                }
            }
            Ok(rows)
        })
        .await
    }

    pub async fn remove_standing_intent(&self, id: String) -> Result<bool> {
        self.exec(move |conn| {
            let changed = conn.execute("DELETE FROM standing_intents WHERE id = ?1", params![id])?;
            Ok(changed > 0)
        })
        .await
    }

    /// Deterministically query eligible standing intents matching an FTS5 expression against
    /// `standing_intents_fts` (zero LLM calls), ordered by BM25 relevance.
    pub async fn match_standing_intents(
        &self,
        profile_name: String,
        fts_query: String,
        now: i64,
        limit: usize,
    ) -> Result<Vec<StandingIntentRow>> {
        if fts_query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let lim = limit.min(10) as i64;
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT s.id, s.profile_name, s.trigger_terms, s.action_note, s.max_fires,
                        s.fire_count, s.cooldown_secs, s.last_fired_at, s.created_at,
                        s.expires_at, s.enabled
                 FROM standing_intents_fts
                 JOIN standing_intents s ON s.rowid = standing_intents_fts.rowid
                 WHERE standing_intents_fts MATCH ?1
                   AND s.enabled = 1
                   AND (s.profile_name = ?2 OR s.profile_name = '*')
                   AND (s.expires_at = 0 OR s.expires_at > ?3)
                   AND (s.max_fires = 0 OR s.fire_count < s.max_fires)
                   AND (s.last_fired_at = 0 OR (?3 - s.last_fired_at) >= s.cooldown_secs)
                 ORDER BY bm25(standing_intents_fts) ASC, s.created_at DESC
                 LIMIT ?4",
            )?;
            let rows = stmt
                .query_map(params![fts_query, profile_name, now, lim], map_standing_intent_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// List all currently eligible (enabled, profile-scoped, unexpired, below `max_fires`,
    /// off cooldown) standing intents for deterministic <1 ms in-memory matching against both
    /// user prompts and streaming tool-call arguments (zero LLM calls).
    pub async fn list_eligible_standing_intents(
        &self,
        profile_name: String,
        now: i64,
    ) -> Result<Vec<StandingIntentRow>> {
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, profile_name, trigger_terms, action_note, max_fires,
                        fire_count, cooldown_secs, last_fired_at, created_at,
                        expires_at, enabled
                 FROM standing_intents
                 WHERE enabled = 1
                   AND (profile_name = ?1 OR profile_name = '*')
                   AND (expires_at = 0 OR expires_at > ?2)
                   AND (max_fires = 0 OR fire_count < max_fires)
                   AND (last_fired_at = 0 OR (?2 - last_fired_at) >= cooldown_secs)
                 ORDER BY created_at DESC
                 LIMIT 256",
            )?;
            let rows = stmt
                .query_map(params![profile_name, now], map_standing_intent_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Record fire timestamp and increment `fire_count` for injected standing intent IDs.
    pub async fn record_standing_intent_fires(&self, ids: Vec<String>, now: i64) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            for id in ids {
                tx.execute(
                    "UPDATE standing_intents
                     SET fire_count = fire_count + 1,
                         last_fired_at = ?1
                     WHERE id = ?2",
                    params![now, id],
                )?;
            }
            tx.commit()?;
            Ok(())
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Lean Built-in Schedules (1 table `schedules`, schema v10)
    // -----------------------------------------------------------------------

    pub async fn insert_schedule(&self, row: ScheduleRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO schedules
                 (id, profile_name, target, cron_expr, timezone, prompt, next_run_at, last_run_at,
                  missed_count, quota_hold_until, consecutive_errors, last_error_sig,
                  incident_acked_until, session_bound, enabled, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
                 ON CONFLICT(id) DO UPDATE SET
                   profile_name = excluded.profile_name,
                   target = excluded.target,
                   cron_expr = excluded.cron_expr,
                   timezone = excluded.timezone,
                   prompt = excluded.prompt,
                   next_run_at = excluded.next_run_at,
                   session_bound = excluded.session_bound,
                   enabled = excluded.enabled,
                   updated_at = excluded.updated_at",
                params![
                    row.id,
                    row.profile_name,
                    row.target,
                    row.cron_expr,
                    row.timezone,
                    row.prompt,
                    row.next_run_at,
                    row.last_run_at,
                    row.missed_count as i64,
                    row.quota_hold_until,
                    row.consecutive_errors as i64,
                    row.last_error_sig,
                    row.incident_acked_until,
                    if row.session_bound { 1i64 } else { 0i64 },
                    if row.enabled { 1i64 } else { 0i64 },
                    row.created_at,
                    row.updated_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_schedule(&self, id: String) -> Result<Option<ScheduleRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT id, profile_name, target, cron_expr, timezone, prompt, next_run_at,
                            last_run_at, missed_count, quota_hold_until, consecutive_errors,
                            last_error_sig, incident_acked_until, session_bound, enabled,
                            created_at, updated_at
                     FROM schedules WHERE id = ?1",
                    params![id],
                    map_schedule_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn list_schedules(
        &self,
        profile_name: Option<String>,
        include_disabled: bool,
    ) -> Result<Vec<ScheduleRow>> {
        self.exec(move |conn| {
            let base = "SELECT id, profile_name, target, cron_expr, timezone, prompt, next_run_at,
                               last_run_at, missed_count, quota_hold_until, consecutive_errors,
                               last_error_sig, incident_acked_until, session_bound, enabled,
                               created_at, updated_at
                        FROM schedules";
            let sql = match (&profile_name, include_disabled) {
                (Some(_), true) => format!("{base} WHERE profile_name = ?1 ORDER BY next_run_at ASC, id ASC"),
                (Some(_), false) => format!("{base} WHERE profile_name = ?1 AND enabled = 1 ORDER BY next_run_at ASC, id ASC"),
                (None, true) => format!("{base} ORDER BY next_run_at ASC, id ASC"),
                (None, false) => format!("{base} WHERE enabled = 1 ORDER BY next_run_at ASC, id ASC"),
            };
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = Vec::new();
            if let Some(ref p) = profile_name {
                for item in stmt.query_map(params![p], map_schedule_row)? {
                    rows.push(item?);
                }
            } else {
                for item in stmt.query_map([], map_schedule_row)? {
                    rows.push(item?);
                }
            }
            Ok(rows)
        })
        .await
    }

    pub async fn set_schedule_enabled(
        &self,
        id: String,
        enabled: bool,
        next_run_at: Option<i64>,
    ) -> Result<bool> {
        let now = unix_now();
        self.exec(move |conn| {
            let changed = if let Some(next_at) = next_run_at {
                conn.execute(
                    "UPDATE schedules
                     SET enabled = ?1, next_run_at = ?2, updated_at = ?3
                     WHERE id = ?4",
                    params![if enabled { 1i64 } else { 0i64 }, next_at, now, id],
                )?
            } else {
                conn.execute(
                    "UPDATE schedules
                     SET enabled = ?1, updated_at = ?2
                     WHERE id = ?3",
                    params![if enabled { 1i64 } else { 0i64 }, now, id],
                )?
            };
            Ok(changed > 0)
        })
        .await
    }

    pub async fn remove_schedule(&self, id: String) -> Result<bool> {
        self.exec(move |conn| {
            let changed = conn.execute("DELETE FROM schedules WHERE id = ?1", params![id])?;
            Ok(changed > 0)
        })
        .await
    }

    pub async fn list_due_schedules(&self, now: i64) -> Result<Vec<ScheduleRow>> {
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT id, profile_name, target, cron_expr, timezone, prompt, next_run_at,
                        last_run_at, missed_count, quota_hold_until, consecutive_errors,
                        last_error_sig, incident_acked_until, session_bound, enabled,
                        created_at, updated_at
                 FROM schedules
                 WHERE enabled = 1 AND next_run_at <= ?1 AND quota_hold_until <= ?1
                 ORDER BY next_run_at ASC, id ASC",
            )?;
            let rows = stmt
                .query_map(params![now], map_schedule_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    pub async fn advance_schedule_next_run(
        &self,
        id: String,
        next_run_at: i64,
        missed_delta: u32,
        last_run_at: i64,
    ) -> Result<()> {
        let now = unix_now();
        self.exec(move |conn| {
            conn.execute(
                "UPDATE schedules
                 SET next_run_at = ?1,
                     last_run_at = ?2,
                     missed_count = missed_count + ?3,
                     quota_hold_until = 0,
                     updated_at = ?4
                 WHERE id = ?5",
                params![next_run_at, last_run_at, missed_delta as i64, now, id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn set_schedule_quota_hold(&self, id: String, hold_until: i64) -> Result<()> {
        let now = unix_now();
        self.exec(move |conn| {
            conn.execute(
                "UPDATE schedules
                 SET quota_hold_until = ?1, updated_at = ?2
                 WHERE id = ?3",
                params![hold_until, now, id],
            )?;
            Ok(())
        })
        .await
    }

    /// Update consecutive error tracking and return the updated `ScheduleRow`.
    pub async fn record_schedule_outcome(
        &self,
        id: String,
        succeeded: bool,
        error_sig: Option<String>,
    ) -> Result<Option<ScheduleRow>> {
        let now = unix_now();
        self.exec(move |conn| {
            if succeeded {
                conn.execute(
                    "UPDATE schedules
                     SET consecutive_errors = 0,
                         last_error_sig = NULL,
                         updated_at = ?1
                     WHERE id = ?2",
                    params![now, id],
                )?;
            } else {
                conn.execute(
                    "UPDATE schedules
                     SET consecutive_errors = consecutive_errors + 1,
                         last_error_sig = ?1,
                         updated_at = ?2
                     WHERE id = ?3",
                    params![error_sig, now, id],
                )?;
            }
            let row = conn
                .query_row(
                    "SELECT id, profile_name, target, cron_expr, timezone, prompt, next_run_at,
                            last_run_at, missed_count, quota_hold_until, consecutive_errors,
                            last_error_sig, incident_acked_until, session_bound, enabled,
                            created_at, updated_at
                     FROM schedules WHERE id = ?1",
                    params![id],
                    map_schedule_row,
                )
                .optional()?;
            Ok(row)
        })
        .await
    }

    pub async fn ack_schedule_incident(&self, id: String, acked_until: i64) -> Result<bool> {
        let now = unix_now();
        self.exec(move |conn| {
            let changed = conn.execute(
                "UPDATE schedules
                 SET incident_acked_until = ?1, updated_at = ?2
                 WHERE id = ?3",
                params![acked_until, now, id],
            )?;
            Ok(changed > 0)
        })
        .await
    }

    /// Read all schedule notepad entries stored in `hub_kv` under `kv:sched:<schedule_id>:*`.
    pub async fn list_schedule_notepad(&self, schedule_id: &str) -> Result<Vec<(String, String)>> {
        let prefix = format!("kv:sched:{schedule_id}:");
        let prefix_end = format!("kv:sched:{schedule_id};");
        self.exec(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT key, value FROM hub_kv
                 WHERE key >= ?1 AND key < ?2
                 ORDER BY key ASC",
            )?;
            let rows = stmt
                .query_map(params![prefix, prefix_end], |r| {
                    let full_k: String = r.get(0)?;
                    let val: String = r.get(1)?;
                    let stripped = full_k.strip_prefix(&prefix).unwrap_or(&full_k).to_string();
                    Ok((stripped, val))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .await
    }

    /// Write a schedule notepad entry into `hub_kv` (`kv:sched:<schedule_id>:<key>`),
    /// enforcing 16 KiB per key and 64 KiB total per schedule.
    pub async fn set_schedule_notepad(
        &self,
        schedule_id: &str,
        key: &str,
        value: String,
    ) -> Result<()> {
        if value.len() > SCHEDULE_NOTEPAD_MAX_KEY_BYTES {
            bail!(
                "schedule notepad value for '{key}' exceeds {} byte cap ({} bytes)",
                SCHEDULE_NOTEPAD_MAX_KEY_BYTES,
                value.len()
            );
        }
        let full_key = format_kv_key("sched", &format!("{schedule_id}:{key}"))?;
        let prefix = format!("kv:sched:{schedule_id}:");
        let prefix_end = format!("kv:sched:{schedule_id};");
        self.exec(move |conn| {
            let existing_other_bytes: i64 = conn.query_row(
                "SELECT COALESCE(SUM(LENGTH(CAST(value AS BLOB))), 0)
                 FROM hub_kv
                 WHERE key >= ?1 AND key < ?2 AND key != ?3",
                params![prefix, prefix_end, full_key],
                |r| r.get(0),
            )?;
            let new_total = (existing_other_bytes.max(0) as usize) + value.len();
            if new_total > SCHEDULE_NOTEPAD_MAX_TOTAL_BYTES {
                bail!(
                    "schedule notepad total size exceeds {} byte cap ({new_total} bytes)",
                    SCHEDULE_NOTEPAD_MAX_TOTAL_BYTES
                );
            }
            conn.execute(
                "INSERT INTO hub_kv (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![full_key, value],
            )?;
            Ok(())
        })
        .await
    }
}

const BACKGROUND_JOBS_REQUIRED_COLUMNS: &[(&str, &str)] = &[
    ("thread_id", "ALTER TABLE background_jobs ADD COLUMN thread_id INTEGER"),
    (
        "notify",
        "ALTER TABLE background_jobs ADD COLUMN notify INTEGER NOT NULL DEFAULT 1",
    ),
    (
        "parent_job_id",
        "ALTER TABLE background_jobs ADD COLUMN parent_job_id TEXT",
    ),
    (
        "attempt",
        "ALTER TABLE background_jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1",
    ),
    ("cohort_id", "ALTER TABLE background_jobs ADD COLUMN cohort_id TEXT"),
    ("remote_peer", "ALTER TABLE background_jobs ADD COLUMN remote_peer TEXT"),
    ("remote_job_id", "ALTER TABLE background_jobs ADD COLUMN remote_job_id TEXT"),
    (
        "vendor_session_id",
        "ALTER TABLE background_jobs ADD COLUMN vendor_session_id TEXT",
    ),
    (
        "tool_calls_count",
        "ALTER TABLE background_jobs ADD COLUMN tool_calls_count INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "auto_resume_attempts",
        "ALTER TABLE background_jobs ADD COLUMN auto_resume_attempts INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "resume_deadline",
        "ALTER TABLE background_jobs ADD COLUMN resume_deadline INTEGER",
    ),
    ("last_tool", "ALTER TABLE background_jobs ADD COLUMN last_tool TEXT"),
    ("card_id", "ALTER TABLE background_jobs ADD COLUMN card_id TEXT"),
    ("prompt_full", "ALTER TABLE background_jobs ADD COLUMN prompt_full TEXT"),
    ("model", "ALTER TABLE background_jobs ADD COLUMN model TEXT"),
];

fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    let exists = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    Ok(exists)
}

fn table_columns(conn: &Connection, table: &str) -> Result<std::collections::HashSet<String>> {
    let pragma = format!("PRAGMA table_info({table})");
    let cols: std::collections::HashSet<String> = conn
        .prepare(&pragma)?
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    Ok(cols)
}

fn ensure_required_schema_columns_tx(tx: &rusqlite::Transaction<'_>) -> Result<()> {
    if table_exists(tx, "sessions")? {
        let cols = table_columns(tx, "sessions")?;
        if !cols.contains("turn_count") {
            tx.execute(
                "ALTER TABLE sessions ADD COLUMN turn_count INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
    }

    if table_exists(tx, "background_jobs")? {
        let cols = table_columns(tx, "background_jobs")?;
        let mut repaired = false;
        for (col, ddl) in BACKGROUND_JOBS_REQUIRED_COLUMNS {
            if !cols.contains(*col) {
                tx.execute(ddl, [])?;
                repaired = true;
            }
        }
        if repaired {
            tx.execute_batch(
                "CREATE INDEX IF NOT EXISTS idx_background_jobs_cohort
                    ON background_jobs (cohort_id)
                    WHERE cohort_id IS NOT NULL;",
            )?;
        }
    }

    if !table_exists(tx, "bug_signals")? {
        tx.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS bug_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                kind TEXT NOT NULL,
                profile TEXT NOT NULL,
                backend TEXT NOT NULL,
                driver TEXT NOT NULL,
                perms_hash TEXT NOT NULL DEFAULT '',
                cli_version TEXT NOT NULL DEFAULT '',
                tau_version TEXT NOT NULL DEFAULT '',
                fingerprint TEXT NOT NULL,
                evidence_ref TEXT NOT NULL DEFAULT '',
                excerpt TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_bug_signals_fp_ts
                ON bug_signals (fingerprint, ts DESC);

            CREATE INDEX IF NOT EXISTS idx_bug_signals_ts
                ON bug_signals (ts DESC);

            CREATE INDEX IF NOT EXISTS idx_bug_signals_backend_ts
                ON bug_signals (backend, ts DESC);
            ",
        )?;
    }

    if !table_exists(tx, "self_heal_approvals")? {
        tx.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS self_heal_approvals (
                token TEXT PRIMARY KEY,
                card_id TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                branch_name TEXT NOT NULL,
                worktree_path TEXT NOT NULL,
                base_ref TEXT NOT NULL,
                head_sha TEXT NOT NULL,
                risk_tier TEXT NOT NULL,
                risk_reasons_json TEXT NOT NULL,
                diff_stats TEXT NOT NULL,
                test_names_json TEXT NOT NULL,
                reviewer_verdict TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                merge_commit_sha TEXT,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                resolved_at INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_self_heal_approvals_card
                ON self_heal_approvals (card_id, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_self_heal_approvals_status
                ON self_heal_approvals (status, expires_at);
            ",
        )?;
    }

    if !table_exists(tx, "action_approvals")? {
        tx.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS action_approvals (
                approval_id TEXT PRIMARY KEY,
                token TEXT NOT NULL UNIQUE,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                handler_name TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                buttons_json TEXT NOT NULL,
                status TEXT NOT NULL,
                selected_mode TEXT,
                approved_by_user_id INTEGER,
                approved_at INTEGER,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                result_summary TEXT,
                message_id INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_action_approvals_profile_status_created
                ON action_approvals (profile_name, status, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_action_approvals_status_expires
                ON action_approvals (status, expires_at);
            ",
        )?;
    }

    Ok(())
}

fn schema_needs_repair(conn: &Connection) -> Result<bool> {
    if table_exists(conn, "sessions")?
        && !table_columns(conn, "sessions")?.contains("turn_count")
    {
        return Ok(true);
    }
    if table_exists(conn, "background_jobs")? {
        let cols = table_columns(conn, "background_jobs")?;
        if BACKGROUND_JOBS_REQUIRED_COLUMNS
            .iter()
            .any(|(col, _)| !cols.contains(*col))
        {
            return Ok(true);
        }
    }
    Ok(!table_exists(conn, "bug_signals")?
        || !table_exists(conn, "self_heal_approvals")?
        || !table_exists(conn, "action_approvals")?)
}

/// Idempotently add any missing columns/tables on existing databases (including databases that
/// upgraded from v0.6.8 -> v0.7.1 when `background_jobs.model` was mistakenly placed inside
/// `version < 9`, or where a column was already manually added via `ALTER TABLE`).
///
/// Performs only read-only `PRAGMA table_info` / `sqlite_master` checks when already healthy,
/// and serializes any actual DDL repair inside a `BEGIN IMMEDIATE` transaction so concurrent
/// `Db::open` calls can never race on `duplicate column name`.
fn ensure_required_schema_columns(conn: &mut Connection) -> Result<()> {
    if !schema_needs_repair(conn)? {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    ensure_required_schema_columns_tx(&tx)?;
    tx.commit()?;
    Ok(())
}

/// Lightweight read-only schema probe for `tau.sqlite` used by `tau doctor` and `tau selftest`
/// so missing core tables or columns fail health checks immediately instead of passing as `ok/wal`.
pub fn probe_tau_sqlite_schema(conn: &Connection) -> Result<()> {
    const PROBES: &[(&str, &str)] = &[
        (
            "sessions",
            "SELECT profile_name, chat_id, turn_count FROM sessions LIMIT 1",
        ),
        (
            "hub_kv",
            "SELECT key, value FROM hub_kv LIMIT 1",
        ),
        (
            "outbound_deliveries",
            "SELECT id, status, deliver_after FROM outbound_deliveries LIMIT 1",
        ),
        (
            "background_jobs",
            "SELECT job_id, thread_id, notify, parent_job_id, attempt, cohort_id, \
             remote_peer, remote_job_id, vendor_session_id, tool_calls_count, \
             auto_resume_attempts, resume_deadline, last_tool, card_id, prompt_full, model \
             FROM background_jobs LIMIT 1",
        ),
        (
            "standing_intents",
            "SELECT id, profile_name, trigger_terms FROM standing_intents LIMIT 1",
        ),
        (
            "schedules",
            "SELECT id, profile_name, cron_expr FROM schedules LIMIT 1",
        ),
        (
            "bug_signals",
            "SELECT id, ts, kind, profile, backend, driver, fingerprint FROM bug_signals LIMIT 1",
        ),
        (
            "self_heal_approvals",
            "SELECT token, card_id, head_sha, status FROM self_heal_approvals LIMIT 1",
        ),
        (
            "action_approvals",
            "SELECT approval_id, token, profile_name, chat_id, handler_name, title, summary, \
             payload_json, payload_sha256, buttons_json, status, selected_mode, \
             approved_by_user_id, approved_at, expires_at, created_at, result_summary, message_id \
             FROM action_approvals LIMIT 1",
        ),
    ];

    for (table, sql) in PROBES {
        conn.query_row(sql, [], |_| Ok(()))
            .optional()
            .with_context(|| format!("schema probe failed on `{table}`"))?;
    }
    Ok(())
}

fn init_schema(conn: &mut Connection) -> Result<()> {
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
    conn.pragma_update(None, "foreign_keys", "ON")?;

    let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    if version < 1 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS telegram_offsets (
                profile_name TEXT PRIMARY KEY,
                next_update_id INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                active_backend_id TEXT NOT NULL,
                workspace TEXT,
                model_override TEXT,
                effort_override TEXT,
                approval_policy_override TEXT,
                last_activity_at INTEGER NOT NULL,
                PRIMARY KEY (profile_name, chat_id)
            );

            CREATE TABLE IF NOT EXISTS vendor_sessions (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                backend_id TEXT NOT NULL,
                vendor_session_id TEXT NOT NULL,
                cwd TEXT NOT NULL,
                load_may_fail INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                last_used_at INTEGER NOT NULL,
                PRIMARY KEY (profile_name, chat_id, backend_id)
            );

            CREATE TABLE IF NOT EXISTS pending_permissions (
                token TEXT PRIMARY KEY,
                bot_id TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                turn_id INTEGER NOT NULL,
                process_epoch INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                vendor_request_id TEXT NOT NULL,
                options_json TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                resolved_at INTEGER,
                decision TEXT
            );

            CREATE TABLE IF NOT EXISTS permission_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                token TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                tool_kind TEXT NOT NULL,
                raw_input_hash TEXT NOT NULL,
                decision TEXT NOT NULL,
                decided_by TEXT NOT NULL,
                decided_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS backend_cooldowns (
                backend_id TEXT PRIMARY KEY,
                reason TEXT NOT NULL,
                cooldown_until INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trigger_audit (
                idempotency_key TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS deferred_notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                deliver_after INTEGER NOT NULL,
                delivered_at INTEGER
            );

            CREATE TABLE IF NOT EXISTS hub_kv (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            PRAGMA user_version = 1;
            ",
        )?;
    }
    if version < 2 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS gate_states (
                gate_name TEXT PRIMARY KEY,
                last_value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            PRAGMA user_version = 2;
            ",
        )?;
    }
    if version < 3 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS background_jobs (
                job_id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                backend_id TEXT NOT NULL,
                workspace TEXT NOT NULL,
                prompt_preview TEXT NOT NULL,
                status TEXT NOT NULL,
                result_path TEXT,
                result_preview TEXT,
                delivered_to_chat INTEGER NOT NULL DEFAULT 0,
                injected_to_context INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                started_at INTEGER,
                finished_at INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_background_jobs_profile_chat_created
                ON background_jobs (profile_name, chat_id, created_at DESC);

            PRAGMA user_version = 3;
            ",
        )?;
    }
    if version < 4 {
        let has_turn_count: bool = conn
            .prepare("PRAGMA table_info(sessions)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .any(|col| col == "turn_count");
        if !has_turn_count {
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN turn_count INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS turn_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                profile TEXT NOT NULL,
                backend TEXT NOT NULL,
                origin TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                cooldown_hit INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_turn_metrics_ts
                ON turn_metrics (ts);

            CREATE INDEX IF NOT EXISTS idx_turn_metrics_profile_ts
                ON turn_metrics (profile, ts);

            PRAGMA user_version = 4;
            ",
        )?;
    }
    if version < 5 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS review_counters (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                turns_since_memory INTEGER NOT NULL DEFAULT 0,
                tools_since_skill INTEGER NOT NULL DEFAULT 0,
                last_reviewed_turn_id INTEGER NOT NULL DEFAULT 0,
                last_review_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (profile_name, chat_id)
            );

            CREATE TABLE IF NOT EXISTS self_review_ledger (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                trigger_kind TEXT NOT NULL,
                summary TEXT NOT NULL,
                changed_files_json TEXT NOT NULL,
                snapshot_dir TEXT,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_self_review_ledger_profile_created
                ON self_review_ledger (profile_name, created_at DESC);

            CREATE TABLE IF NOT EXISTS pending_rule_proposals (
                token TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                target_file TEXT NOT NULL,
                proposal_path TEXT NOT NULL,
                rationale TEXT NOT NULL,
                diff_preview TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pending_rule_proposals_profile_status
                ON pending_rule_proposals (profile_name, status, created_at DESC);

            PRAGMA user_version = 5;
            ",
        )?;
    }
    if version < 6 {
        let has_thread_id: bool = conn
            .prepare("PRAGMA table_info(background_jobs)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .any(|col| col == "thread_id");
        if !has_thread_id {
            conn.execute(
                "ALTER TABLE background_jobs ADD COLUMN thread_id INTEGER",
                [],
            )?;
        }
        conn.execute_batch("PRAGMA user_version = 6;")?;
    }
    if version < 7 {
        let cols: std::collections::HashSet<String> = conn
            .prepare("PRAGMA table_info(background_jobs)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        if !cols.contains("notify") {
            conn.execute(
                "ALTER TABLE background_jobs ADD COLUMN notify INTEGER NOT NULL DEFAULT 1",
                [],
            )?;
        }
        if !cols.contains("parent_job_id") {
            conn.execute(
                "ALTER TABLE background_jobs ADD COLUMN parent_job_id TEXT",
                [],
            )?;
        }
        if !cols.contains("attempt") {
            conn.execute(
                "ALTER TABLE background_jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1",
                [],
            )?;
        }
        conn.execute_batch("PRAGMA user_version = 7;")?;
    }
    if version < 8 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS outbound_deliveries (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                thread_id INTEGER,
                reply_to INTEGER,
                edit_message_id INTEGER,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                deliver_after INTEGER NOT NULL,
                next_retry_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                delivered_at INTEGER,
                last_error TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_outbound_deliveries_due
                ON outbound_deliveries (status, next_retry_at, deliver_after);

            CREATE INDEX IF NOT EXISTS idx_outbound_deliveries_delivered_at
                ON outbound_deliveries (delivered_at);
            ",
        )?;

        // Migrate any undelivered legacy `deferred_notifications` rows into `outbound_deliveries`.
        let now = unix_now();
        let legacy_rows: Vec<(i64, String, i64, String, i64)> = {
            let mut stmt = conn.prepare(
                "SELECT id, profile_name, chat_id, text, deliver_after
                 FROM deferred_notifications
                 WHERE delivered_at IS NULL
                 ORDER BY id ASC",
            )?;
            let mapped = stmt.query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?;
            mapped.collect::<rusqlite::Result<Vec<_>>>()?
        };
        for (legacy_id, profile_name, chat_id, text, deliver_after) in legacy_rows {
            let out_id = format!("migrated-def-{legacy_id}");
            conn.execute(
                "INSERT OR IGNORE INTO outbound_deliveries
                 (id, profile_name, chat_id, thread_id, reply_to, edit_message_id, kind, text,
                  status, attempts, max_attempts, deliver_after, next_retry_at, created_at,
                  delivered_at, last_error)
                 VALUES (?1, ?2, ?3, NULL, NULL, NULL, 'deferred', ?4, 'pending', 0, 5, ?5, ?5, ?6, NULL, NULL)",
                params![out_id, profile_name, chat_id, text, deliver_after, now],
            )?;
            conn.execute(
                "UPDATE deferred_notifications SET delivered_at = ?1 WHERE id = ?2",
                params![now, legacy_id],
            )?;
        }

        conn.execute_batch("PRAGMA user_version = 8;")?;
    }
    if version < 9 {
        let has_bg_jobs: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'background_jobs'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if has_bg_jobs {
            let cols: std::collections::HashSet<String> = conn
                .prepare("PRAGMA table_info(background_jobs)")?
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            let additions: &[(&str, &str)] = &[
                ("cohort_id", "ALTER TABLE background_jobs ADD COLUMN cohort_id TEXT"),
                ("remote_peer", "ALTER TABLE background_jobs ADD COLUMN remote_peer TEXT"),
                ("remote_job_id", "ALTER TABLE background_jobs ADD COLUMN remote_job_id TEXT"),
                ("vendor_session_id", "ALTER TABLE background_jobs ADD COLUMN vendor_session_id TEXT"),
                (
                    "tool_calls_count",
                    "ALTER TABLE background_jobs ADD COLUMN tool_calls_count INTEGER NOT NULL DEFAULT 0",
                ),
                (
                    "auto_resume_attempts",
                    "ALTER TABLE background_jobs ADD COLUMN auto_resume_attempts INTEGER NOT NULL DEFAULT 0",
                ),
                ("resume_deadline", "ALTER TABLE background_jobs ADD COLUMN resume_deadline INTEGER"),
                ("last_tool", "ALTER TABLE background_jobs ADD COLUMN last_tool TEXT"),
                ("card_id", "ALTER TABLE background_jobs ADD COLUMN card_id TEXT"),
                ("prompt_full", "ALTER TABLE background_jobs ADD COLUMN prompt_full TEXT"),
                ("model", "ALTER TABLE background_jobs ADD COLUMN model TEXT"),
            ];
            for (col, ddl) in additions {
                if !cols.contains(*col) {
                    conn.execute(ddl, [])?;
                }
            }
            conn.execute_batch(
                "CREATE INDEX IF NOT EXISTS idx_background_jobs_cohort
                    ON background_jobs (cohort_id)
                    WHERE cohort_id IS NOT NULL;",
            )?;
        }
        conn.execute_batch("PRAGMA user_version = 9;")?;
    }
    if version < 10 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS standing_intents (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL DEFAULT '*',
                trigger_terms TEXT NOT NULL,
                action_note TEXT NOT NULL,
                max_fires INTEGER NOT NULL DEFAULT 3,
                fire_count INTEGER NOT NULL DEFAULT 0,
                cooldown_secs INTEGER NOT NULL DEFAULT 86400,
                last_fired_at INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS standing_intents_fts USING fts5(
                trigger_terms,
                action_note,
                content='standing_intents',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS standing_intents_ai AFTER INSERT ON standing_intents BEGIN
                INSERT INTO standing_intents_fts(rowid, trigger_terms, action_note)
                    VALUES (new.rowid, new.trigger_terms, new.action_note);
            END;

            CREATE TRIGGER IF NOT EXISTS standing_intents_ad AFTER DELETE ON standing_intents BEGIN
                INSERT INTO standing_intents_fts(standing_intents_fts, rowid, trigger_terms, action_note)
                    VALUES ('delete', old.rowid, old.trigger_terms, old.action_note);
            END;

            CREATE TRIGGER IF NOT EXISTS standing_intents_au AFTER UPDATE ON standing_intents BEGIN
                INSERT INTO standing_intents_fts(standing_intents_fts, rowid, trigger_terms, action_note)
                    VALUES ('delete', old.rowid, old.trigger_terms, old.action_note);
                INSERT INTO standing_intents_fts(rowid, trigger_terms, action_note)
                    VALUES (new.rowid, new.trigger_terms, new.action_note);
            END;

            CREATE INDEX IF NOT EXISTS idx_standing_intents_active
                ON standing_intents (enabled, profile_name, expires_at);

            CREATE TABLE IF NOT EXISTS schedules (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                target TEXT NOT NULL DEFAULT 'isolated',
                cron_expr TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL,
                next_run_at INTEGER NOT NULL,
                last_run_at INTEGER NOT NULL DEFAULT 0,
                missed_count INTEGER NOT NULL DEFAULT 0,
                quota_hold_until INTEGER NOT NULL DEFAULT 0,
                consecutive_errors INTEGER NOT NULL DEFAULT 0,
                last_error_sig TEXT,
                incident_acked_until INTEGER NOT NULL DEFAULT 0,
                session_bound INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_schedules_due
                ON schedules (enabled, next_run_at, quota_hold_until);

            PRAGMA user_version = 10;
            ",
        )?;
    }
    if version < 11 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS bug_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                kind TEXT NOT NULL,
                profile TEXT NOT NULL,
                backend TEXT NOT NULL,
                driver TEXT NOT NULL,
                perms_hash TEXT NOT NULL DEFAULT '',
                cli_version TEXT NOT NULL DEFAULT '',
                tau_version TEXT NOT NULL DEFAULT '',
                fingerprint TEXT NOT NULL,
                evidence_ref TEXT NOT NULL DEFAULT '',
                excerpt TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_bug_signals_fp_ts
                ON bug_signals (fingerprint, ts DESC);

            CREATE INDEX IF NOT EXISTS idx_bug_signals_ts
                ON bug_signals (ts DESC);

            CREATE INDEX IF NOT EXISTS idx_bug_signals_backend_ts
                ON bug_signals (backend, ts DESC);

            PRAGMA user_version = 11;
            ",
        )?;
    }
    if version < 12 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS self_heal_approvals (
                token TEXT PRIMARY KEY,
                card_id TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                branch_name TEXT NOT NULL,
                worktree_path TEXT NOT NULL,
                base_ref TEXT NOT NULL,
                head_sha TEXT NOT NULL,
                risk_tier TEXT NOT NULL,
                risk_reasons_json TEXT NOT NULL,
                diff_stats TEXT NOT NULL,
                test_names_json TEXT NOT NULL,
                reviewer_verdict TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                merge_commit_sha TEXT,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                resolved_at INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_self_heal_approvals_card
                ON self_heal_approvals (card_id, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_self_heal_approvals_status
                ON self_heal_approvals (status, expires_at);

            PRAGMA user_version = 12;
            ",
        )?;
    }
    if version < 13 {
        // v0.7.0/v0.7.1 mistakenly added `background_jobs.model` inside `version < 9`, so
        // databases upgraded from v0.6.8 (already at user_version = 10) skipped it.
        // Serialize the v13 repair and version bump inside BEGIN IMMEDIATE so concurrent
        // opens never race on duplicate column names.
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let tx_version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if tx_version < 13 {
            ensure_required_schema_columns_tx(&tx)?;
            tx.pragma_update(None, "user_version", 13)?;
        }
        tx.commit()?;
    }
    if version < 14 {
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let tx_version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if tx_version < 14 {
            ensure_required_schema_columns_tx(&tx)?;
            tx.pragma_update(None, "user_version", 14)?;
        }
        tx.commit()?;
    }
    // Always run the lightweight read-first self-healing check so any partially-migrated or
    // manually-altered database repairs missing columns/tables cleanly with zero errors.
    ensure_required_schema_columns(conn)?;
    Ok(())
}

fn map_outbound_delivery_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<OutboundDeliveryRow> {
    Ok(OutboundDeliveryRow {
        id: r.get(0)?,
        profile_name: r.get(1)?,
        chat_id: r.get(2)?,
        thread_id: r.get(3)?,
        reply_to: r.get(4)?,
        edit_message_id: r.get(5)?,
        kind: r.get(6)?,
        text: r.get(7)?,
        status: r.get(8)?,
        attempts: r.get::<_, i64>(9)?.max(0) as u32,
        max_attempts: r.get::<_, i64>(10)?.max(1) as u32,
        deliver_after: r.get(11)?,
        next_retry_at: r.get(12)?,
        created_at: r.get(13)?,
        delivered_at: r.get(14)?,
        last_error: r.get(15)?,
    })
}

fn map_review_counters_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ReviewCountersRow> {
    Ok(ReviewCountersRow {
        profile_name: r.get(0)?,
        chat_id: r.get(1)?,
        turns_since_memory: r.get::<_, i64>(2)?.max(0) as u32,
        tools_since_skill: r.get::<_, i64>(3)?.max(0) as u32,
        last_reviewed_turn_id: r.get(4)?,
        last_review_at: r.get(5)?,
    })
}

fn map_self_review_ledger_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<SelfReviewLedgerRow> {
    Ok(SelfReviewLedgerRow {
        id: r.get(0)?,
        profile_name: r.get(1)?,
        chat_id: r.get(2)?,
        trigger_kind: r.get(3)?,
        summary: r.get(4)?,
        changed_files_json: r.get(5)?,
        snapshot_dir: r.get(6)?,
        created_at: r.get(7)?,
    })
}

fn map_pending_rule_proposal_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<PendingRuleProposalRow> {
    Ok(PendingRuleProposalRow {
        token: r.get(0)?,
        profile_name: r.get(1)?,
        chat_id: r.get(2)?,
        target_file: r.get(3)?,
        proposal_path: r.get(4)?,
        rationale: r.get(5)?,
        diff_preview: r.get(6)?,
        status: r.get(7)?,
        created_at: r.get(8)?,
        expires_at: r.get(9)?,
    })
}

fn map_self_heal_approval_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<SelfHealApprovalRow> {
    Ok(SelfHealApprovalRow {
        token: r.get(0)?,
        card_id: r.get(1)?,
        profile_name: r.get(2)?,
        chat_id: r.get(3)?,
        branch_name: r.get(4)?,
        worktree_path: r.get(5)?,
        base_ref: r.get(6)?,
        head_sha: r.get(7)?,
        risk_tier: r.get(8)?,
        risk_reasons_json: r.get(9)?,
        diff_stats: r.get(10)?,
        test_names_json: r.get(11)?,
        reviewer_verdict: r.get(12)?,
        status: r.get(13)?,
        merge_commit_sha: r.get(14)?,
        created_at: r.get(15)?,
        expires_at: r.get(16)?,
        resolved_at: r.get(17)?,
    })
}

fn map_action_approval_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ActionApprovalRow> {
    Ok(ActionApprovalRow {
        approval_id: r.get(0)?,
        token: r.get(1)?,
        profile_name: r.get(2)?,
        chat_id: r.get(3)?,
        handler_name: r.get(4)?,
        title: r.get(5)?,
        summary: r.get(6)?,
        payload_json: r.get(7)?,
        payload_sha256: r.get(8)?,
        buttons_json: r.get(9)?,
        status: r.get(10)?,
        selected_mode: r.get(11)?,
        approved_by_user_id: r.get(12)?,
        approved_at: r.get(13)?,
        expires_at: r.get(14)?,
        created_at: r.get(15)?,
        result_summary: r.get(16)?,
        message_id: r.get(17)?,
    })
}

fn map_standing_intent_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<StandingIntentRow> {
    Ok(StandingIntentRow {
        id: r.get(0)?,
        profile_name: r.get(1)?,
        trigger_terms: r.get(2)?,
        action_note: r.get(3)?,
        max_fires: r.get::<_, i64>(4)?.max(0) as u32,
        fire_count: r.get::<_, i64>(5)?.max(0) as u32,
        cooldown_secs: r.get(6)?,
        last_fired_at: r.get(7)?,
        created_at: r.get(8)?,
        expires_at: r.get(9)?,
        enabled: r.get::<_, i64>(10)? != 0,
    })
}

fn map_schedule_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ScheduleRow> {
    Ok(ScheduleRow {
        id: r.get(0)?,
        profile_name: r.get(1)?,
        target: r.get(2)?,
        cron_expr: r.get(3)?,
        timezone: r.get(4)?,
        prompt: r.get(5)?,
        next_run_at: r.get(6)?,
        last_run_at: r.get(7)?,
        missed_count: r.get::<_, i64>(8)?.max(0) as u32,
        quota_hold_until: r.get(9)?,
        consecutive_errors: r.get::<_, i64>(10)?.max(0) as u32,
        last_error_sig: r.get(11)?,
        incident_acked_until: r.get(12)?,
        session_bound: r.get::<_, i64>(13)? != 0,
        enabled: r.get::<_, i64>(14)? != 0,
        created_at: r.get(15)?,
        updated_at: r.get(16)?,
    })
}

fn map_background_job_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BackgroundJobRow> {
    let attempt_raw: i64 = r.get(17)?;
    let tool_calls_raw: i64 = r.get(22)?;
    let auto_resume_raw: i64 = r.get(23)?;
    Ok(BackgroundJobRow {
        job_id: r.get(0)?,
        profile_name: r.get(1)?,
        chat_id: r.get(2)?,
        thread_id: r.get(3)?,
        backend_id: r.get(4)?,
        workspace: r.get(5)?,
        prompt_preview: r.get(6)?,
        status: r.get(7)?,
        result_path: r.get(8)?,
        result_preview: r.get(9)?,
        delivered_to_chat: r.get::<_, i64>(10)? != 0,
        injected_to_context: r.get::<_, i64>(11)? != 0,
        created_at: r.get(12)?,
        started_at: r.get(13)?,
        finished_at: r.get(14)?,
        notify: r.get::<_, i64>(15)? != 0,
        parent_job_id: r.get(16)?,
        attempt: attempt_raw.clamp(1, u8::MAX as i64) as u8,
        cohort_id: r.get(18)?,
        remote_peer: r.get(19)?,
        remote_job_id: r.get(20)?,
        vendor_session_id: r.get(21)?,
        tool_calls_count: tool_calls_raw.clamp(0, u32::MAX as i64) as u32,
        auto_resume_attempts: auto_resume_raw.clamp(0, u8::MAX as i64) as u8,
        resume_deadline: r.get(24)?,
        last_tool: r.get(25)?,
        card_id: r.get(26)?,
        prompt_full: r.get(27)?,
        model: r.get(28)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn gate_state_roundtrip_and_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("state.db")).unwrap();

        assert_eq!(db.get_gate_state("deploy_sha".to_string()).await.unwrap(), None);

        db.set_gate_state("deploy_sha".to_string(), "abc123".to_string())
            .await
            .unwrap();
        assert_eq!(
            db.get_gate_state("deploy_sha".to_string()).await.unwrap(),
            Some("abc123".to_string())
        );

        db.set_gate_state("deploy_sha".to_string(), "def456".to_string())
            .await
            .unwrap();
        assert_eq!(
            db.get_gate_state("deploy_sha".to_string()).await.unwrap(),
            Some("def456".to_string())
        );

        // Re-opening existing DB preserves state and schema migration is idempotent.
        drop(db);
        let db2 = Db::open(&dir.path().join("state.db")).unwrap();
        assert_eq!(
            db2.get_gate_state("deploy_sha".to_string()).await.unwrap(),
            Some("def456".to_string())
        );
    }

    #[tokio::test]
    async fn background_jobs_crud_and_atomic_context_take() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("state.db")).unwrap();

        let now = unix_now();
        db.insert_background_job(BackgroundJobRow {
            job_id: "job-001".into(),
            profile_name: "default".into(),
            chat_id: 10001,
            thread_id: None,
            backend_id: "agy_default".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Run full test suite".into(),
            status: "queued".into(),
            result_path: None,
            result_preview: None,
            delivered_to_chat: false,
            injected_to_context: false,
            created_at: now,
            started_at: None,
            finished_at: None,
            notify: true,
            parent_job_id: None,
            attempt: 1,
            ..Default::default()
        })
        .await
        .unwrap();

        assert!(db
            .mark_background_job_running("job-001".into(), now + 1)
            .await
            .unwrap());

        // Still running -> take_uninjected_completed_jobs returns empty
        let uninjected = db
            .take_uninjected_completed_jobs("default".into(), 10001)
            .await
            .unwrap();
        assert!(uninjected.is_empty());

        db.finish_background_job(
            "job-001".into(),
            "completed".into(),
            Some("/tmp/ws/.tau-jobs/job-001.md".into()),
            Some("All tests passed".into()),
            true,
            now + 5,
        )
        .await
        .unwrap();

        let fetched = db.get_background_job("job-001".into()).await.unwrap().unwrap();
        assert_eq!(fetched.status, "completed");
        assert!(fetched.delivered_to_chat);
        assert!(!fetched.injected_to_context);

        let listed = db
            .list_background_jobs(Some("default".into()), Some(10001), 10)
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].job_id, "job-001");

        // Atomic take marks injected_to_context = 1 so a second take returns empty
        let taken = db
            .take_uninjected_completed_jobs("default".into(), 10001)
            .await
            .unwrap();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].job_id, "job-001");
        assert!(taken[0].injected_to_context);

        let taken_again = db
            .take_uninjected_completed_jobs("default".into(), 10001)
            .await
            .unwrap();
        assert!(taken_again.is_empty());
    }

    fn create_v0_6_8_schema_db(path: &Path) {
        let conn = Connection::open(path).unwrap();
        conn.pragma_update(None, "journal_mode", "WAL").unwrap();
        conn.execute_batch(
            "
            CREATE TABLE telegram_offsets (
                profile_name TEXT PRIMARY KEY,
                next_update_id INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE sessions (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                active_backend_id TEXT NOT NULL,
                workspace TEXT,
                model_override TEXT,
                effort_override TEXT,
                approval_policy_override TEXT,
                last_activity_at INTEGER NOT NULL,
                turn_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (profile_name, chat_id)
            );
            CREATE TABLE vendor_sessions (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                backend_id TEXT NOT NULL,
                vendor_session_id TEXT NOT NULL,
                cwd TEXT NOT NULL,
                load_may_fail INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                last_used_at INTEGER NOT NULL,
                PRIMARY KEY (profile_name, chat_id, backend_id)
            );
            CREATE TABLE pending_permissions (
                token TEXT PRIMARY KEY,
                bot_id TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                turn_id INTEGER NOT NULL,
                process_epoch INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                vendor_request_id TEXT NOT NULL,
                options_json TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                resolved_at INTEGER,
                decision TEXT
            );
            CREATE TABLE permission_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                token TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                tool_kind TEXT NOT NULL,
                raw_input_hash TEXT NOT NULL,
                decision TEXT NOT NULL,
                decided_by TEXT NOT NULL,
                decided_at INTEGER NOT NULL
            );
            CREATE TABLE backend_cooldowns (
                backend_id TEXT PRIMARY KEY,
                reason TEXT NOT NULL,
                cooldown_until INTEGER NOT NULL
            );
            CREATE TABLE trigger_audit (
                idempotency_key TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE deferred_notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                deliver_after INTEGER NOT NULL,
                delivered_at INTEGER
            );
            CREATE TABLE hub_kv (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE gate_states (
                gate_name TEXT PRIMARY KEY,
                last_value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE turn_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                profile TEXT NOT NULL,
                backend TEXT NOT NULL,
                origin TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                cooldown_hit INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE review_counters (
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                turns_since_memory INTEGER NOT NULL DEFAULT 0,
                tools_since_skill INTEGER NOT NULL DEFAULT 0,
                last_reviewed_turn_id INTEGER NOT NULL DEFAULT 0,
                last_review_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (profile_name, chat_id)
            );
            CREATE TABLE self_review_ledger (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                trigger_kind TEXT NOT NULL,
                summary TEXT NOT NULL,
                changed_files_json TEXT NOT NULL,
                snapshot_dir TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE pending_rule_proposals (
                token TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                target_file TEXT NOT NULL,
                proposal_path TEXT NOT NULL,
                rationale TEXT NOT NULL,
                diff_preview TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE outbound_deliveries (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                thread_id INTEGER,
                reply_to INTEGER,
                edit_message_id INTEGER,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                deliver_after INTEGER NOT NULL,
                next_retry_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                delivered_at INTEGER,
                last_error TEXT
            );
            -- Exact v0.6.8 background_jobs schema (user_version = 10, NO `model` column!)
            CREATE TABLE background_jobs (
                job_id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                backend_id TEXT NOT NULL,
                workspace TEXT NOT NULL,
                prompt_preview TEXT NOT NULL,
                status TEXT NOT NULL,
                result_path TEXT,
                result_preview TEXT,
                delivered_to_chat INTEGER NOT NULL DEFAULT 0,
                injected_to_context INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                started_at INTEGER,
                finished_at INTEGER,
                thread_id INTEGER,
                notify INTEGER NOT NULL DEFAULT 1,
                parent_job_id TEXT,
                attempt INTEGER NOT NULL DEFAULT 1,
                cohort_id TEXT,
                remote_peer TEXT,
                remote_job_id TEXT,
                vendor_session_id TEXT,
                tool_calls_count INTEGER NOT NULL DEFAULT 0,
                auto_resume_attempts INTEGER NOT NULL DEFAULT 0,
                resume_deadline INTEGER,
                last_tool TEXT,
                card_id TEXT,
                prompt_full TEXT
            );
            CREATE TABLE standing_intents (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL DEFAULT '*',
                trigger_terms TEXT NOT NULL,
                action_note TEXT NOT NULL,
                max_fires INTEGER NOT NULL DEFAULT 3,
                fire_count INTEGER NOT NULL DEFAULT 0,
                cooldown_secs INTEGER NOT NULL DEFAULT 86400,
                last_fired_at INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE schedules (
                id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                target TEXT NOT NULL DEFAULT 'isolated',
                cron_expr TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL,
                next_run_at INTEGER NOT NULL,
                last_run_at INTEGER NOT NULL DEFAULT 0,
                missed_count INTEGER NOT NULL DEFAULT 0,
                quota_hold_until INTEGER NOT NULL DEFAULT 0,
                consecutive_errors INTEGER NOT NULL DEFAULT 0,
                last_error_sig TEXT,
                incident_acked_until INTEGER NOT NULL DEFAULT 0,
                session_bound INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            INSERT INTO background_jobs (
                job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                status, delivered_to_chat, injected_to_context, created_at
            ) VALUES (
                'job-legacy-068', 'default', 42, 'agy_default', '/tmp/ws', 'Legacy v0.6.8 job',
                'completed', 1, 1, 1700000000
            );
            PRAGMA user_version = 10;
            ",
        )
        .unwrap();
    }

    #[tokio::test]
    async fn v0_6_8_upgrade_migrates_model_and_self_heal_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("tau.sqlite");
        create_v0_6_8_schema_db(&db_path);

        // Before migration, read-only schema probe must catch the missing `model` column.
        {
            let ro = Connection::open_with_flags(
                &db_path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            let err = probe_tau_sqlite_schema(&ro).unwrap_err();
            assert!(
                format!("{err:#}").contains("model"),
                "expected missing model error, got: {err:#}"
            );
        }

        let db = Db::open(&db_path).unwrap();
        let now = unix_now();

        // Insert a new job with `model` set and list both legacy + new rows.
        db.insert_background_job(BackgroundJobRow {
            job_id: "job-upgraded-072".into(),
            profile_name: "default".into(),
            chat_id: 42,
            backend_id: "agy_default".into(),
            workspace: "/tmp/ws".into(),
            prompt_preview: "Post-upgrade job".into(),
            status: "queued".into(),
            created_at: now,
            model: Some("gemini-pro".into()),
            ..Default::default()
        })
        .await
        .unwrap();

        let jobs = db
            .list_background_jobs(Some("default".into()), Some(42), 10)
            .await
            .unwrap();
        assert_eq!(jobs.len(), 2);
        let new_job = jobs.iter().find(|j| j.job_id == "job-upgraded-072").unwrap();
        assert_eq!(new_job.model.as_deref(), Some("gemini-pro"));
        let legacy_job = jobs.iter().find(|j| j.job_id == "job-legacy-068").unwrap();
        assert_eq!(legacy_job.model, None);

        // bug_signals works cleanly
        let sig_id = db
            .record_bug_signal(BugSignalRow {
                id: 0,
                ts: now,
                kind: "selftest".into(),
                profile: "default".into(),
                backend: "agy_default".into(),
                driver: "acp".into(),
                perms_hash: "abcd1234".into(),
                cli_version: "1.0.0".into(),
                tau_version: "0.7.2".into(),
                fingerprint: "fp-upgrade-test".into(),
                evidence_ref: "selftest:default:agy_default".into(),
                excerpt: "probe".into(),
            })
            .await
            .unwrap();
        assert!(sig_id > 0);
        let sigs = db.query_bug_signals_since(now - 10).await.unwrap();
        assert_eq!(sigs.len(), 1);
        assert_eq!(sigs[0].fingerprint, "fp-upgrade-test");

        // self_heal_approvals works cleanly
        db.insert_self_heal_approval(SelfHealApprovalRow {
            token: "tok-upgrade-test".into(),
            card_id: "card-12345678".into(),
            profile_name: "default".into(),
            chat_id: 42,
            branch_name: "heal/test".into(),
            worktree_path: "/tmp/wt".into(),
            base_ref: "main".into(),
            head_sha: "deadbeef".into(),
            risk_tier: "low".into(),
            risk_reasons_json: "[]".into(),
            diff_stats: "1 file changed".into(),
            test_names_json: "[\"test_a\"]".into(),
            reviewer_verdict: "approve".into(),
            status: "pending".into(),
            merge_commit_sha: None,
            created_at: now,
            expires_at: now + 3600,
            resolved_at: None,
        })
        .await
        .unwrap();
        let fetched = db
            .get_self_heal_approval("tok-upgrade-test".into())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fetched.card_id, "card-12345678");

        drop(db);

        // After migration, user_version == 14 and read-only schema probe passes.
        let ro = Connection::open_with_flags(
            &db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let uv: i64 = ro
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(uv, 14);
        probe_tau_sqlite_schema(&ro).unwrap();
    }

    #[tokio::test]
    async fn v0_7_1_broken_v12_and_manually_altered_dbs_migrate_cleanly() {
        // Case A: Broken v0.7.1 DB already bumped to user_version=12 (with bug_signals &
        // self_heal_approvals) OR user_version=13/14, still missing `background_jobs.model` or `action_approvals`.
        for stuck_version in [12i64, 13i64, 14i64] {
            let dir = tempfile::tempdir().unwrap();
            let db_path = dir.path().join("tau.sqlite");
            create_v0_6_8_schema_db(&db_path);
            {
                let conn = Connection::open(&db_path).unwrap();
                conn.pragma_update(None, "user_version", stuck_version)
                    .unwrap();
            }
            let db = Db::open(&db_path).unwrap();
            db.insert_background_job(BackgroundJobRow {
                job_id: format!("job-healed-{stuck_version}"),
                profile_name: "default".into(),
                chat_id: 7,
                backend_id: "agy_default".into(),
                workspace: "/tmp/ws".into(),
                prompt_preview: "Self-healed".into(),
                status: "queued".into(),
                created_at: unix_now(),
                model: Some("opus".into()),
                ..Default::default()
            })
            .await
            .unwrap();
            let listed = db.list_background_jobs(None, None, 10).await.unwrap();
            assert!(listed
                .iter()
                .any(|j| j.job_id == format!("job-healed-{stuck_version}")
                    && j.model.as_deref() == Some("opus")));
            drop(db);
            let ro = Connection::open_with_flags(
                &db_path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            probe_tau_sqlite_schema(&ro).unwrap();
        }

        // Case B: v0.7.1 DB at user_version=12 where operator ALREADY manually ran
        // `ALTER TABLE background_jobs ADD COLUMN model TEXT;` -> must migrate cleanly with zero errors!
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("tau.sqlite");
        create_v0_6_8_schema_db(&db_path);
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute("ALTER TABLE background_jobs ADD COLUMN model TEXT", [])
                .unwrap();
            conn.pragma_update(None, "user_version", 12).unwrap();
        }
        let db = Db::open(&db_path).unwrap();
        let listed = db.list_background_jobs(None, None, 10).await.unwrap();
        assert_eq!(listed.len(), 1);
        drop(db);
        let ro = Connection::open_with_flags(
            &db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let uv: i64 = ro
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(uv, 14);
        probe_tau_sqlite_schema(&ro).unwrap();
    }

    #[tokio::test]
    async fn v13_to_v14_migration_and_action_approval_cas() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("tau.sqlite");
        // Create a fresh DB, then downgrade it to v13 by dropping `action_approvals` and setting user_version = 13.
        {
            let _db = Db::open(&db_path).unwrap();
        }
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "DROP TABLE IF EXISTS action_approvals; PRAGMA user_version = 13;",
            )
            .unwrap();
            assert!(probe_tau_sqlite_schema(&conn).is_err());
        }

        // Re-open through Db::open -> migrates v13 -> v14 cleanly.
        let db = Db::open(&db_path).unwrap();
        {
            let ro = Connection::open_with_flags(
                &db_path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            let uv: i64 = ro
                .pragma_query_value(None, "user_version", |r| r.get(0))
                .unwrap();
            assert_eq!(uv, 14);
            probe_tau_sqlite_schema(&ro).unwrap();
        }

        let now = unix_now();
        let buttons = serde_json::to_string(&vec![
            crate::approvals::ActionApprovalButton {
                mode: "sign_only".into(),
                label: "Sign Only".into(),
            },
            crate::approvals::ActionApprovalButton {
                mode: "sign_email".into(),
                label: "Sign & Email".into(),
            },
        ])
        .unwrap();

        db.insert_action_approval(ActionApprovalRow {
            approval_id: "appr-test0001".into(),
            token: "aabbccddeeff".into(),
            profile_name: "main".into(),
            chat_id: 123456789,
            handler_name: "pdf_sign".into(),
            title: "NDA Sign".into(),
            summary: "Standard mutual NDA".into(),
            payload_json: "{\"doc\":\"nda.pdf\"}".into(),
            payload_sha256: "0".repeat(64),
            buttons_json: buttons.clone(),
            status: "pending".into(),
            selected_mode: None,
            approved_by_user_id: None,
            approved_at: None,
            expires_at: now + 3600,
            created_at: now,
            result_summary: None,
            message_id: Some(77),
        })
        .await
        .unwrap();

        // Wrong chat_id rejected
        assert!(db
            .try_claim_action_approval(
                "aabbccddeeff".into(),
                999999,
                123456789,
                "sign_only".into(),
                now
            )
            .await
            .unwrap()
            .is_none());

        // Undeclared mode rejected without consuming the pending row
        assert!(db
            .try_claim_action_approval(
                "aabbccddeeff".into(),
                123456789,
                123456789,
                "evil_mode".into(),
                now
            )
            .await
            .unwrap()
            .is_none());

        // Expired timestamp rejected
        assert!(db
            .try_claim_action_approval(
                "aabbccddeeff".into(),
                123456789,
                123456789,
                "sign_only".into(),
                now + 3600
            )
            .await
            .unwrap()
            .is_none());

        // First valid claim wins atomically
        let claimed = db
            .try_claim_action_approval(
                "aabbccddeeff".into(),
                123456789,
                123456789,
                "sign_only".into(),
                now + 10,
            )
            .await
            .unwrap()
            .expect("first claim should succeed");
        assert_eq!(claimed.status, "executing");
        assert_eq!(claimed.selected_mode.as_deref(), Some("sign_only"));
        assert_eq!(claimed.approved_by_user_id, Some(123456789));

        // Second claim (double-tap) is strictly rejected
        assert!(db
            .try_claim_action_approval(
                "aabbccddeeff".into(),
                123456789,
                123456789,
                "sign_only".into(),
                now + 11
            )
            .await
            .unwrap()
            .is_none());

        // Complete transition -> executed
        assert!(db
            .complete_action_approval(
                "appr-test0001".into(),
                "executed".into(),
                "Signed OK".into()
            )
            .await
            .unwrap());
        let done = db
            .get_action_approval("appr-test0001".into())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.status, "executed");
        assert_eq!(done.result_summary.as_deref(), Some("Signed OK"));

        // Cancel on already-executed row fails
        assert!(db
            .cancel_action_approval("appr-test0001".into(), "late cancel".into())
            .await
            .unwrap()
            .is_none());
    }
}
