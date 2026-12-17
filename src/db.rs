//! Single-writer dedicated SQLite actor (`rusqlite` bundled, WAL mode, versioned migrations).

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackgroundJobRow {
    pub job_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub backend_id: String,
    pub workspace: String,
    pub prompt_preview: String,
    pub status: String, // queued | running | completed | failed | cancelled | timed_out
    pub result_path: Option<String>,
    pub result_preview: Option<String>,
    pub delivered_to_chat: bool,
    pub injected_to_context: bool,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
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
                            effort_override, approval_policy_override, last_activity_at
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
                                       effort_override, approval_policy_override, last_activity_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(profile_name, chat_id) DO UPDATE SET
                   active_backend_id = excluded.active_backend_id,
                   workspace = excluded.workspace,
                   model_override = excluded.model_override,
                   effort_override = excluded.effort_override,
                   approval_policy_override = excluded.approval_policy_override,
                   last_activity_at = excluded.last_activity_at",
                params![
                    row.profile_name,
                    row.chat_id,
                    row.active_backend_id,
                    row.workspace,
                    row.model_override,
                    row.effort_override,
                    row.approval_policy_override,
                    row.last_activity_at,
                ],
            )?;
            Ok(())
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
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO deferred_notifications (profile_name, chat_id, text, deliver_after, delivered_at)
                 VALUES (?1, ?2, ?3, ?4, NULL)",
                params![profile_name, chat_id, text, deliver_after],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn pop_due_deferred_notifications(&self) -> Result<Vec<(i64, String, i64, String)>> {
        let now = unix_now();
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let mut stmt = tx.prepare(
                "SELECT id, profile_name, chat_id, text FROM deferred_notifications
                 WHERE delivered_at IS NULL AND deliver_after <= ?1 ORDER BY id ASC",
            )?;
            let rows = stmt
                .query_map(params![now], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            drop(stmt);
            for (id, _, _, _) in &rows {
                tx.execute(
                    "UPDATE deferred_notifications SET delivered_at = ?1 WHERE id = ?2",
                    params![now, id],
                )?;
            }
            tx.commit()?;
            Ok(rows)
        })
        .await
    }

    pub async fn insert_background_job(&self, row: BackgroundJobRow) -> Result<()> {
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO background_jobs
                 (job_id, profile_name, chat_id, backend_id, workspace, prompt_preview, status,
                  result_path, result_preview, delivered_to_chat, injected_to_context,
                  created_at, started_at, finished_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                params![
                    row.job_id,
                    row.profile_name,
                    row.chat_id,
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

    pub async fn get_background_job(&self, job_id: String) -> Result<Option<BackgroundJobRow>> {
        self.exec(move |conn| {
            let row = conn
                .query_row(
                    "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                            status, result_path, result_preview, delivered_to_chat, injected_to_context,
                            created_at, started_at, finished_at
                     FROM background_jobs WHERE job_id = ?1",
                    params![job_id],
                    map_background_job_row,
                )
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
                    let mut stmt = conn.prepare(
                        "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                                status, result_path, result_preview, delivered_to_chat, injected_to_context,
                                created_at, started_at, finished_at
                         FROM background_jobs
                         WHERE profile_name = ?1 AND chat_id = ?2
                         ORDER BY CASE WHEN status IN ('running', 'queued') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?3",
                    )?;
                    let mapped = stmt.query_map(params![p, cid, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (Some(p), None) => {
                    let mut stmt = conn.prepare(
                        "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                                status, result_path, result_preview, delivered_to_chat, injected_to_context,
                                created_at, started_at, finished_at
                         FROM background_jobs
                         WHERE profile_name = ?1
                         ORDER BY CASE WHEN status IN ('running', 'queued') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?2",
                    )?;
                    let mapped = stmt.query_map(params![p, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (None, Some(cid)) => {
                    let mut stmt = conn.prepare(
                        "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                                status, result_path, result_preview, delivered_to_chat, injected_to_context,
                                created_at, started_at, finished_at
                         FROM background_jobs
                         WHERE chat_id = ?1
                         ORDER BY CASE WHEN status IN ('running', 'queued') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?2",
                    )?;
                    let mapped = stmt.query_map(params![cid, cap], map_background_job_row)?;
                    for item in mapped {
                        rows.push(item?);
                    }
                }
                (None, None) => {
                    let mut stmt = conn.prepare(
                        "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                                status, result_path, result_preview, delivered_to_chat, injected_to_context,
                                created_at, started_at, finished_at
                         FROM background_jobs
                         ORDER BY CASE WHEN status IN ('running', 'queued') THEN 0 ELSE 1 END,
                                  created_at DESC
                         LIMIT ?1",
                    )?;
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

    /// Atomically returns all finished background jobs for `(profile_name, chat_id)` not yet
    /// bridged into interactive context, marking `injected_to_context = 1` in the same transaction.
    pub async fn take_uninjected_completed_jobs(
        &self,
        profile_name: String,
        chat_id: i64,
    ) -> Result<Vec<BackgroundJobRow>> {
        self.exec(move |conn| {
            let tx = conn.transaction()?;
            let mut stmt = tx.prepare(
                "SELECT job_id, profile_name, chat_id, backend_id, workspace, prompt_preview,
                        status, result_path, result_preview, delivered_to_chat, injected_to_context,
                        created_at, started_at, finished_at
                 FROM background_jobs
                 WHERE profile_name = ?1
                   AND chat_id = ?2
                   AND injected_to_context = 0
                   AND status IN ('completed', 'failed', 'cancelled', 'timed_out')
                 ORDER BY COALESCE(finished_at, created_at) ASC, created_at ASC",
            )?;
            let mut rows: Vec<BackgroundJobRow> = stmt
                .query_map(params![profile_name, chat_id], map_background_job_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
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
                "DELETE FROM background_jobs WHERE finished_at IS NOT NULL AND finished_at < ?1 AND injected_to_context = 1",
                params![cutoff_7d],
            )?;
            Ok(total)
        })
        .await
    }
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
    Ok(())
}

fn map_background_job_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BackgroundJobRow> {
    Ok(BackgroundJobRow {
        job_id: r.get(0)?,
        profile_name: r.get(1)?,
        chat_id: r.get(2)?,
        backend_id: r.get(3)?,
        workspace: r.get(4)?,
        prompt_preview: r.get(5)?,
        status: r.get(6)?,
        result_path: r.get(7)?,
        result_preview: r.get(8)?,
        delivered_to_chat: r.get::<_, i64>(9)? != 0,
        injected_to_context: r.get::<_, i64>(10)? != 0,
        created_at: r.get(11)?,
        started_at: r.get(12)?,
        finished_at: r.get(13)?,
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
}
