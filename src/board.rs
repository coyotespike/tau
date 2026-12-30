//! Native embedded SQLite Stigmergy Kanban Board engine (`rusqlite` bundled, WAL mode).
//!
//! Provides an atomic, multi-reader/single-writer task board with:
//! - Dependency DAGs (`task_links`) and automatic `todo -> ready` promotion on parent completion
//! - Atomic compare-and-set leasing (`BEGIN IMMEDIATE` + `changes() == 1`)
//! - Lease expiry reaping, retry backoff, and repeated-block escalation to `triage`
//! - Proof-of-work enforcement (`require-proof` label) and owner-subtree completion checks
//! - Idempotent task creation (`idempotency_key`) and legacy SQLite board import

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use rusqlite::types::ValueRef;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::db::unix_now;
pub use crate::kanban::BoardCard;

pub const VALID_STATUSES: &[&str] = &[
    "todo",
    "ready",
    "scheduled",
    "running",
    "review",
    "blocked",
    "triage",
    "done",
    "archived",
];

pub const VALID_PRIORITIES: &[&str] = &["urgent", "high", "normal", "low"];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateTaskInput {
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub assignee: String,
    #[serde(default)]
    pub priority: Option<String>,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub scheduled_at: Option<i64>,
    #[serde(default)]
    pub deadline_at: Option<i64>,
    #[serde(default)]
    pub max_retries: Option<i64>,
    #[serde(default)]
    pub created_by_card_id: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub parent_ids: Vec<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub verify_cmd: Option<String>,
}

/// One durable row from `task_events`, consumed in cursor order by the Kanban transition notifier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskEventRow {
    pub id: i64,
    pub task_id: String,
    pub event_type: String,
    pub actor: String,
    pub detail: String,
    pub created_at: i64,
}

/// Per-card Telegram/profile subscriber stored in `task_subscriptions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskSubscriptionRow {
    pub id: i64,
    pub task_id: String,
    pub profile_name: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub created_at: i64,
}

/// One durable row from `task_proofs`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskProofRow {
    pub id: i64,
    pub task_id: String,
    pub kind: String,
    pub value: String,
    pub created_at: i64,
}

/// Format an objective, deterministic `--verify` execution proof string suitable for `task_proofs`.
pub fn format_verify_proof(
    cmd: &str,
    exit_code: Option<i32>,
    output: &str,
    git_head: Option<&str>,
) -> String {
    let exit_label = exit_code
        .map(|c| c.to_string())
        .unwrap_or_else(|| "timeout/spawn-error".to_string());
    let digest = Sha256::digest(output.as_bytes());
    let sha_hex = format!("{digest:x}");
    let short_sha = &sha_hex[..16.min(sha_hex.len())];
    let trimmed_out = output.trim();
    let snippet = if trimmed_out.is_empty() {
        "(no output)".to_string()
    } else if trimmed_out.chars().count() <= 400 {
        trimmed_out.replace('\n', " | ")
    } else {
        let head: String = trimmed_out.chars().take(400).collect();
        format!("{}…", head.replace('\n', " | "))
    };
    let head_part = git_head
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|h| format!(" git_head={h}"))
        .unwrap_or_default();
    format!(
        "cmd=`{}` exit={exit_label} output_sha256={short_sha}{head_part} output=\"{snippet}\"",
        cmd.trim()
    )
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardStats {
    pub total: usize,
    pub by_status: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardHealthBucket {
    pub count: usize,
    pub card_ids: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardHealthReport {
    pub checked_at: i64,
    pub blocked_no_wake: BoardHealthBucket,
    pub ready_unclaimed_gt_2h: BoardHealthBucket,
    pub done_without_proof: BoardHealthBucket,
    pub scheduled_past_due: BoardHealthBucket,
    pub needs_human_gt_24h: BoardHealthBucket,
    pub total_issues: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_cooldowns: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriggerEscalationOutcome {
    pub streak: u32,
    pub filed_card_id: Option<String>,
    pub existing_open_card_id: Option<String>,
}

impl BoardStats {
    pub fn count(&self, status: &str) -> usize {
        self.by_status.get(status).copied().unwrap_or(0)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImportReport {
    pub tasks_imported: usize,
    pub tasks_skipped: usize,
    pub labels_imported: usize,
    pub comments_imported: usize,
    pub proofs_imported: usize,
    pub links_imported: usize,
}

/// Embedded SQLite Stigmergy Kanban Board store.
///
/// Internally synchronizes access via `std::sync::Mutex<Connection>`, so `&self` methods are
/// safe to share across threads (`Arc<BoardStore>`) and invoke from CLI code or inside
/// `tokio::task::spawn_blocking`.
pub struct BoardStore {
    conn: Mutex<Connection>,
}

impl BoardStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create board db parent dir {}", parent.display())
                })?;
            }
        }
        let mut conn = Connection::open(path)
            .with_context(|| format!("failed to open board sqlite db {}", path.display()))?;
        init_schema(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow!("board sqlite connection mutex poisoned"))
    }

    /// Create a task card.
    ///
    /// - Deduplicates on non-empty `idempotency_key`, returning the existing card untouched.
    /// - Auto-selects status if `input.status` is omitted: `scheduled` when `scheduled_at` is set,
    ///   `todo` when any linked parent is not yet `done`, else `ready`.
    /// - Generates a short readable ID (`card-<8 hex>`) when `input.id` is omitted.
    pub fn create(&self, input: CreateTaskInput) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let idemp = input
            .idempotency_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if let Some(ref key) = idemp {
            let existing: Option<String> = tx
                .query_row(
                    "SELECT id FROM tasks WHERE idempotency_key = ?1",
                    params![key],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(existing_id) = existing {
                let card = load_card(&tx, &existing_id)?;
                tx.commit()?;
                return Ok(card);
            }
        }

        let title = input.title.trim();
        if title.is_empty() {
            bail!("task title must not be empty");
        }

        let id = match input
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(explicit) => explicit.to_string(),
            None => generate_card_id(),
        };

        let priority = normalize_priority(input.priority.as_deref().unwrap_or("normal"))?;
        let max_retries = input.max_retries.unwrap_or(2).max(0);
        let actor = input
            .actor
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("system");

        let mut clean_parents: Vec<String> = Vec::new();
        let mut seen_parents: HashSet<String> = HashSet::new();
        let mut has_unfinished_parent = false;
        for raw_pid in &input.parent_ids {
            let pid = raw_pid.trim();
            if pid.is_empty() {
                continue;
            }
            if pid == id {
                bail!("task '{}' cannot link to itself as parent", id);
            }
            if !seen_parents.insert(pid.to_string()) {
                continue;
            }
            let parent_status: Option<String> = tx
                .query_row(
                    "SELECT status FROM tasks WHERE id = ?1",
                    params![pid],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(pstatus) = parent_status else {
                bail!("parent task '{}' does not exist", pid);
            };
            if pstatus != "done" {
                has_unfinished_parent = true;
            }
            clean_parents.push(pid.to_string());
        }

        let status = match input
            .status
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(explicit) => validate_status(explicit)?,
            None => {
                if input.scheduled_at.is_some() {
                    "scheduled"
                } else if has_unfinished_parent {
                    "todo"
                } else {
                    "ready"
                }
            }
        };

        let now = unix_now();
        let completed_at = if status == "done" { Some(now) } else { None };
        let origin = input
            .origin
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let created_by = input
            .created_by_card_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let verify_cmd = input
            .verify_cmd
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        tx.execute(
            "INSERT INTO tasks (
                id, title, notes, status, assignee, priority, origin, idempotency_key,
                scheduled_at, deadline_at, claim_worker, claim_expires_at,
                block_kind, block_recurrences, consecutive_failures, max_retries,
                created_by_card_id, summary, created_at, updated_at, completed_at, verify_cmd,
                created_by_actor
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                ?9, ?10, NULL, NULL,
                NULL, 0, 0, ?11,
                ?12, '', ?13, ?13, ?14, ?15,
                ?16
             )",
            params![
                id,
                title,
                input.notes,
                status,
                input.assignee.trim(),
                priority,
                origin,
                idemp,
                input.scheduled_at,
                input.deadline_at,
                max_retries,
                created_by,
                now,
                completed_at,
                verify_cmd,
                actor,
            ],
        )
        .with_context(|| format!("failed to insert task '{id}'"))?;

        for raw_label in &input.labels {
            let label = raw_label.trim();
            if !label.is_empty() {
                tx.execute(
                    "INSERT OR IGNORE INTO task_labels (task_id, label) VALUES (?1, ?2)",
                    params![id, label],
                )?;
            }
        }

        for pid in &clean_parents {
            tx.execute(
                "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
                params![pid, id],
            )?;
        }

        record_event(&tx, &id, "created", actor, &format!("status={status}"), now)?;

        let card = load_card(&tx, &id)?;
        tx.commit()?;
        Ok(card)
    }

    /// List tasks optionally filtered by `status`, `assignee`, and/or `label`.
    /// Sorted by priority rank, then `deadline_at ASC NULLS LAST`, then `created_at ASC`.
    pub fn list(
        &self,
        status: Option<&str>,
        assignee: Option<&str>,
        label: Option<&str>,
    ) -> Result<Vec<BoardCard>> {
        self.list_with_limit(status, assignee, label, None)
    }

    /// List tasks optionally filtered by `status`, `assignee`, and/or `label`, bounded by an
    /// optional maximum row `limit`.
    /// Sorted by priority rank, then `deadline_at ASC NULLS LAST`, then `created_at ASC`.
    pub fn list_with_limit(
        &self,
        status: Option<&str>,
        assignee: Option<&str>,
        label: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<BoardCard>> {
        if limit == Some(0) {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn()?;
        let mut sql = String::from("SELECT t.id FROM tasks t WHERE 1 = 1");
        let mut bind_vals: Vec<rusqlite::types::Value> = Vec::new();

        if let Some(st) = status.map(str::trim).filter(|s| !s.is_empty()) {
            bind_vals.push(rusqlite::types::Value::Text(st.to_string()));
            sql.push_str(&format!(" AND t.status = ?{}", bind_vals.len()));
        }
        if let Some(asg) = assignee.map(str::trim).filter(|s| !s.is_empty()) {
            bind_vals.push(rusqlite::types::Value::Text(asg.to_string()));
            sql.push_str(&format!(" AND t.assignee = ?{}", bind_vals.len()));
        }
        if let Some(lbl) = label.map(str::trim).filter(|s| !s.is_empty()) {
            bind_vals.push(rusqlite::types::Value::Text(lbl.to_string()));
            sql.push_str(&format!(
                " AND EXISTS (SELECT 1 FROM task_labels tl WHERE tl.task_id = t.id AND tl.label = ?{})",
                bind_vals.len()
            ));
        }

        sql.push_str(
            " ORDER BY
                CASE lower(t.priority)
                  WHEN 'urgent' THEN 0 WHEN 'p0' THEN 0
                  WHEN 'high' THEN 1 WHEN 'p1' THEN 1
                  WHEN 'normal' THEN 2 WHEN 'p2' THEN 2
                  WHEN 'low' THEN 3 WHEN 'p3' THEN 3
                  ELSE 2
                END ASC,
                CASE WHEN t.deadline_at IS NULL THEN 1 ELSE 0 END ASC,
                t.deadline_at ASC,
                t.created_at ASC",
        );

        if let Some(lim) = limit {
            let lim_i64 = i64::try_from(lim).unwrap_or(i64::MAX);
            bind_vals.push(rusqlite::types::Value::Integer(lim_i64));
            sql.push_str(&format!(" LIMIT ?{}", bind_vals.len()));
        }

        let mut stmt = conn.prepare(&sql)?;
        let ids: Vec<String> = stmt
            .query_map(rusqlite::params_from_iter(bind_vals.iter()), |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            out.push(load_card(&conn, &id)?);
        }
        Ok(out)
    }

    /// List cards with `status = 'ready'` whose parents in `task_links` are all `done`.
    /// Sorted by priority rank, then `deadline_at ASC NULLS LAST`, then `created_at ASC`.
    pub fn list_ready(&self) -> Result<Vec<BoardCard>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT t.id FROM tasks t
             WHERE t.status = 'ready'
               AND NOT EXISTS (
                   SELECT 1
                   FROM task_links l
                   JOIN tasks p ON p.id = l.parent_id
                   WHERE l.child_id = t.id
                     AND p.status != 'done'
               )
             ORDER BY
               CASE lower(t.priority)
                 WHEN 'urgent' THEN 0 WHEN 'p0' THEN 0
                 WHEN 'high' THEN 1 WHEN 'p1' THEN 1
                 WHEN 'normal' THEN 2 WHEN 'p2' THEN 2
                 WHEN 'low' THEN 3 WHEN 'p3' THEN 3
                 ELSE 2
               END ASC,
               CASE WHEN t.deadline_at IS NULL THEN 1 ELSE 0 END ASC,
               t.deadline_at ASC,
               t.created_at ASC",
        )?;
        let ids: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            out.push(load_card(&conn, &id)?);
        }
        Ok(out)
    }

    /// Fetch a single task card with labels, comments, proofs, parent_ids, and child_ids populated.
    pub fn show(&self, id: &str) -> Result<BoardCard> {
        let conn = self.lock_conn()?;
        load_card(&conn, id)
    }

    /// Look up a task card by exact `idempotency_key`, if one exists.
    pub fn find_by_idempotency_key(&self, key: &str) -> Result<Option<BoardCard>> {
        let key = key.trim();
        if key.is_empty() {
            return Ok(None);
        }
        let conn = self.lock_conn()?;
        let id: Option<String> = conn
            .query_row(
                "SELECT id FROM tasks WHERE idempotency_key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        match id {
            Some(cid) => Ok(Some(load_card(&conn, &cid)?)),
            None => Ok(None),
        }
    }

    /// Return the first open (non-`done`, non-`archived`) card bearing `label`, if any.
    pub fn find_open_card_with_label(&self, label: &str) -> Result<Option<BoardCard>> {
        let conn = self.lock_conn()?;
        let id: Option<String> = conn
            .query_row(
                "SELECT t.id
                 FROM tasks t
                 JOIN task_labels tl ON tl.task_id = t.id
                 WHERE tl.label = ?1
                   AND t.status NOT IN ('done', 'archived')
                 ORDER BY t.created_at DESC
                 LIMIT 1",
                params![label],
                |r| r.get(0),
            )
            .optional()?;
        match id {
            Some(cid) => Ok(Some(load_card(&conn, &cid)?)),
            None => Ok(None),
        }
    }

    /// Deterministic 0-LLM health audit of `board.sqlite` at timestamp `now`.
    /// Optionally inspects `tau_state_db` (read-only) to attach active backend cooldown count.
    pub fn health_audit(&self, now: i64, tau_state_db: Option<&Path>) -> Result<BoardHealthReport> {
        let conn = self.lock_conn()?;

        let blocked_no_wake = query_health_bucket(
            &conn,
            "SELECT id FROM tasks
             WHERE status = 'blocked'
               AND scheduled_at IS NULL
             ORDER BY updated_at ASC, id ASC",
            &[],
        )?;

        let ready_cutoff = now - 2 * 3600;
        let ready_unclaimed_gt_2h = query_health_bucket(
            &conn,
            "SELECT id FROM tasks
             WHERE status = 'ready'
               AND (claim_worker IS NULL OR claim_worker = '')
               AND updated_at <= ?1
             ORDER BY updated_at ASC, id ASC",
            &[&ready_cutoff],
        )?;

        let done_without_proof = query_health_bucket(
            &conn,
            "SELECT t.id FROM tasks t
             WHERE t.status = 'done'
               AND NOT EXISTS (
                   SELECT 1 FROM task_proofs p WHERE p.task_id = t.id
               )
             ORDER BY COALESCE(t.completed_at, t.updated_at) ASC, t.id ASC",
            &[],
        )?;

        let scheduled_past_due = query_health_bucket(
            &conn,
            "SELECT id FROM tasks
             WHERE status = 'scheduled'
               AND scheduled_at IS NOT NULL
               AND scheduled_at <= ?1
             ORDER BY scheduled_at ASC, id ASC",
            &[&now],
        )?;

        let human_cutoff = now - 24 * 3600;
        let needs_human_gt_24h = query_health_bucket(
            &conn,
            "SELECT t.id FROM tasks t
             WHERE t.status NOT IN ('done', 'archived')
               AND (
                   t.status = 'triage'
                   OR EXISTS (
                       SELECT 1 FROM task_labels tl
                       WHERE tl.task_id = t.id
                         AND lower(tl.label) IN ('needs-human', 'needs_human', 'needs-approval', 'needs_approval')
                   )
               )
               AND t.updated_at <= ?1
             ORDER BY t.updated_at ASC, t.id ASC",
            &[&human_cutoff],
        )?;

        let total_issues = blocked_no_wake.count
            + ready_unclaimed_gt_2h.count
            + done_without_proof.count
            + scheduled_past_due.count
            + needs_human_gt_24h.count;

        let active_cooldowns = tau_state_db.and_then(|p| count_active_cooldowns_readonly(p, now));

        Ok(BoardHealthReport {
            checked_at: now,
            blocked_no_wake,
            ready_unclaimed_gt_2h,
            done_without_proof,
            scheduled_past_due,
            needs_human_gt_24h,
            total_issues,
            active_cooldowns,
        })
    }

    /// Atomically claim a `ready` card (`BEGIN IMMEDIATE` + `changes() == 1`).
    pub fn claim(&self, id: &str, worker_id: &str, lease_secs: u64) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();
        let expires_at = now + lease_secs as i64;

        let changed = tx.execute(
            "UPDATE tasks
             SET status = 'running',
                 claim_worker = ?1,
                 claim_expires_at = ?2,
                 updated_at = ?3
             WHERE id = ?4
               AND status = 'ready'
               AND NOT EXISTS (
                   SELECT 1
                   FROM task_links l
                   JOIN tasks p ON p.id = l.parent_id
                   WHERE l.child_id = tasks.id
                     AND p.status != 'done'
               )",
            params![worker_id, expires_at, now, id],
        )?;

        if changed == 1 {
            record_event(
                &tx,
                id,
                "claimed",
                worker_id,
                &format!("lease_expires_at={expires_at}"),
                now,
            )?;
            tx.commit()?;
            Ok(true)
        } else {
            tx.rollback()?;
            Ok(false)
        }
    }

    /// Verify that `card_id` is still `running`, claimed by `worker_id`, and its lease has not
    /// expired (`claim_expires_at > now`). Used to gate in-place transient retries safely.
    pub fn verify_claim_lease(&self, id: &str, worker_id: &str) -> Result<bool> {
        let now = unix_now();
        let conn = self.lock_conn()?;
        let row: Option<(String, Option<String>, Option<i64>)> = conn
            .query_row(
                "SELECT status, claim_worker, claim_expires_at FROM tasks WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        Ok(match row {
            Some((status, Some(owner), Some(expires_at))) => {
                status == "running" && owner == worker_id && expires_at > now
            }
            _ => false,
        })
    }

    /// Mark a card `done`, enforcing `require-proof`, recording optional proof & summary,
    /// clearing claim fields, and promoting any `todo` child cards whose parents are now all `done`.
    pub fn complete(
        &self,
        id: &str,
        proof: Option<&str>,
        summary: Option<&str>,
        actor: &str,
    ) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;

        let proof_clean = proof.map(str::trim).filter(|s| !s.is_empty());
        let requires_proof: bool = tx
            .query_row(
                "SELECT 1 FROM task_labels WHERE task_id = ?1 AND label = 'require-proof'",
                params![id],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);

        if requires_proof && proof_clean.is_none() {
            let existing_proofs: i64 = tx.query_row(
                "SELECT COUNT(*) FROM task_proofs WHERE task_id = ?1",
                params![id],
                |r| r.get(0),
            )?;
            if existing_proofs == 0 {
                bail!(
                    "task '{}' has label 'require-proof' and requires proof before completion",
                    id
                );
            }
        }

        let now = unix_now();
        if let Some(p) = proof_clean {
            let kind = infer_proof_kind(p);
            tx.execute(
                "INSERT INTO task_proofs (task_id, kind, value, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![id, kind, p, now],
            )?;
        }

        if let Some(sum) = summary {
            tx.execute(
                "UPDATE tasks
                 SET status = 'done',
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     summary = ?1,
                     updated_at = ?2,
                     completed_at = ?2
                 WHERE id = ?3",
                params![sum, now, id],
            )?;
        } else {
            tx.execute(
                "UPDATE tasks
                 SET status = 'done',
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     updated_at = ?1,
                     completed_at = ?1
                 WHERE id = ?2",
                params![now, id],
            )?;
        }

        let detail = proof_clean
            .map(|p| format!("proof={p}"))
            .unwrap_or_else(|| "done".to_string());
        record_event(&tx, id, "completed", actor, &detail, now)?;

        recompute_ready(&tx, id, actor, now)?;

        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    pub fn comment(&self, id: &str, author: &str, body: &str) -> Result<()> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();
        tx.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![id, author.trim(), body, now],
        )?;
        tx.execute(
            "UPDATE tasks SET updated_at = ?1 WHERE id = ?2",
            params![now, id],
        )?;
        record_event(&tx, id, "commented", author.trim(), body, now)?;
        tx.commit()?;
        Ok(())
    }

    /// Record a structured proof entry in `task_proofs` and emit a `proof_added` event.
    pub fn add_proof(&self, task_id: &str, kind: &str, value: &str, actor: &str) -> Result<i64> {
        let val = value.trim();
        if val.is_empty() {
            bail!("proof value must not be empty");
        }
        let kind_clean = kind.trim();
        let effective_kind = if kind_clean.is_empty() {
            infer_proof_kind(val)
        } else {
            kind_clean
        };
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, task_id)?;
        let now = unix_now();
        tx.execute(
            "INSERT INTO task_proofs (task_id, kind, value, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![task_id, effective_kind, val, now],
        )?;
        let proof_id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE tasks SET updated_at = ?1 WHERE id = ?2",
            params![now, task_id],
        )?;
        record_event(
            &tx,
            task_id,
            "proof_added",
            actor.trim(),
            &format!("kind={effective_kind} value={val}"),
            now,
        )?;
        tx.commit()?;
        Ok(proof_id)
    }

    /// Record an objective `--verify` execution result into `task_proofs` (`kind = "verify_exec"`).
    pub fn record_verify_proof(
        &self,
        task_id: &str,
        cmd: &str,
        exit_code: Option<i32>,
        output: &str,
        git_head: Option<&str>,
        actor: &str,
    ) -> Result<i64> {
        let formatted = format_verify_proof(cmd, exit_code, output, git_head);
        self.add_proof(task_id, "verify_exec", &formatted, actor)
    }

    /// List all proof rows stored for a task in chronological order.
    pub fn list_proofs(&self, task_id: &str) -> Result<Vec<TaskProofRow>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, task_id, kind, value, created_at
             FROM task_proofs
             WHERE task_id = ?1
             ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![task_id], |r| {
                Ok(TaskProofRow {
                    id: r.get(0)?,
                    task_id: r.get(1)?,
                    kind: r.get(2)?,
                    value: r.get(3)?,
                    created_at: r.get(4)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Transition a task's status explicitly (e.g. into `review`, `blocked`, `archived`), emitting
    /// a dedicated event in `task_events` and cleaning up subscriptions on `archived`.
    pub fn set_status(
        &self,
        id: &str,
        new_status: &str,
        actor: &str,
        reason: Option<&str>,
    ) -> Result<BoardCard> {
        let status = validate_status(new_status)?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();
        let completed_at = if status == "done" { Some(now) } else { None };
        tx.execute(
            "UPDATE tasks
             SET status = ?1,
                 claim_worker = CASE WHEN ?1 = 'running' THEN claim_worker ELSE NULL END,
                 claim_expires_at = CASE WHEN ?1 = 'running' THEN claim_expires_at ELSE NULL END,
                 updated_at = ?2,
                 completed_at = COALESCE(?3, completed_at)
             WHERE id = ?4",
            params![status, now, completed_at, id],
        )?;
        if let Some(r) = reason.map(str::trim).filter(|s| !s.is_empty()) {
            tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![id, actor.trim(), r, now],
            )?;
        }
        let event_type = match status {
            "review" => "review",
            "blocked" => "blocked",
            "archived" => "archived",
            "done" => "completed",
            _ => "status_changed",
        };
        let detail = reason
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|r| format!("status={status} reason={r}"))
            .unwrap_or_else(|| format!("status={status}"));
        record_event(&tx, id, event_type, actor.trim(), &detail, now)?;
        if status == "archived" {
            tx.execute(
                "DELETE FROM task_subscriptions WHERE task_id = ?1",
                params![id],
            )?;
        }
        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Subscribe `(profile_name, chat_id, thread_id)` to state-transition notifications for `task_id`.
    pub fn subscribe_task(
        &self,
        task_id: &str,
        profile_name: &str,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<()> {
        if chat_id == 0 {
            return Ok(());
        }
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, task_id)?;
        let now = unix_now();
        let norm_thread = crate::telegram::normalize_thread_id(thread_id);
        tx.execute(
            "INSERT OR IGNORE INTO task_subscriptions (task_id, profile_name, chat_id, thread_id, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![task_id, profile_name.trim(), chat_id, norm_thread, now],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// List all notification subscribers for a given task.
    pub fn list_task_subscriptions(&self, task_id: &str) -> Result<Vec<TaskSubscriptionRow>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, task_id, profile_name, chat_id, thread_id, created_at
             FROM task_subscriptions
             WHERE task_id = ?1
             ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![task_id], |r| {
                Ok(TaskSubscriptionRow {
                    id: r.get(0)?,
                    task_id: r.get(1)?,
                    profile_name: r.get(2)?,
                    chat_id: r.get(3)?,
                    thread_id: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Remove all notification subscriptions for `task_id`.
    pub fn unsubscribe_task(&self, task_id: &str) -> Result<usize> {
        let conn = self.lock_conn()?;
        let deleted = conn.execute(
            "DELETE FROM task_subscriptions WHERE task_id = ?1",
            params![task_id],
        )?;
        Ok(deleted)
    }

    /// Read a durable event cursor from `board_meta`.
    ///
    /// When `cursor_key` is absent (e.g. upgrading an existing DB or first start after a manual
    /// meta reset), atomically seeds it to `COALESCE(MAX(id), 0)` from `task_events` so upgrading
    /// never replays historical events as a notification burst.
    pub fn get_notifier_cursor(&self, cursor_key: &str) -> Result<i64> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let raw: Option<String> = tx
            .query_row(
                "SELECT value FROM board_meta WHERE key = ?1",
                params![cursor_key],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(val) = raw.and_then(|v| v.parse::<i64>().ok()) {
            tx.commit()?;
            return Ok(val);
        }
        let max_id: i64 = tx.query_row(
            "SELECT COALESCE(MAX(id), 0) FROM task_events",
            [],
            |r| r.get(0),
        )?;
        tx.execute(
            "INSERT INTO board_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![cursor_key, max_id.to_string()],
        )?;
        tx.commit()?;
        Ok(max_id)
    }

    /// Persist a durable event cursor into `board_meta`.
    pub fn set_notifier_cursor(&self, cursor_key: &str, event_id: i64) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO board_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![cursor_key, event_id.to_string()],
        )?;
        Ok(())
    }

    /// List `task_events` strictly after `after_id`, ordered ascending by `id`.
    pub fn list_events_after(&self, after_id: i64, limit: usize) -> Result<Vec<TaskEventRow>> {
        let conn = self.lock_conn()?;
        let cap = limit.clamp(1, 500) as i64;
        let mut stmt = conn.prepare(
            "SELECT id, task_id, event_type, actor, detail, created_at
             FROM task_events
             WHERE id > ?1
             ORDER BY id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![after_id, cap], |r| {
                Ok(TaskEventRow {
                    id: r.get(0)?,
                    task_id: r.get(1)?,
                    event_type: r.get(2)?,
                    actor: r.get(3)?,
                    detail: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn add_label(&self, id: &str, label: &str) -> Result<()> {
        let lbl = label.trim();
        if lbl.is_empty() {
            bail!("label must not be empty");
        }
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();
        tx.execute(
            "INSERT OR IGNORE INTO task_labels (task_id, label) VALUES (?1, ?2)",
            params![id, lbl],
        )?;
        tx.execute(
            "UPDATE tasks SET updated_at = ?1 WHERE id = ?2",
            params![now, id],
        )?;
        record_event(&tx, id, "label_added", "system", lbl, now)?;
        tx.commit()?;
        Ok(())
    }

    pub fn remove_label(&self, id: &str, label: &str) -> Result<()> {
        let lbl = label.trim();
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();
        tx.execute(
            "DELETE FROM task_labels WHERE task_id = ?1 AND label = ?2",
            params![id, lbl],
        )?;
        tx.execute(
            "UPDATE tasks SET updated_at = ?1 WHERE id = ?2",
            params![now, id],
        )?;
        record_event(&tx, id, "label_removed", "system", lbl, now)?;
        tx.commit()?;
        Ok(())
    }

    pub fn task_completed_at(&self, id: &str) -> Result<Option<i64>> {
        let conn = self.lock_conn()?;
        let ts: Option<i64> = conn
            .query_row(
                "SELECT completed_at FROM tasks WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        Ok(ts)
    }

    /// Reschedule a card in-place, setting `status = 'scheduled'` and clearing any active claim.
    pub fn redate(&self, id: &str, scheduled_at: i64, actor: &str) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();
        tx.execute(
            "UPDATE tasks
             SET scheduled_at = ?1,
                 status = 'scheduled',
                 claim_worker = NULL,
                 claim_expires_at = NULL,
                 updated_at = ?2
             WHERE id = ?3",
            params![scheduled_at, now, id],
        )?;
        record_event(
            &tx,
            id,
            "redated",
            actor,
            &format!("scheduled_at={scheduled_at}"),
            now,
        )?;
        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Explicitly record verified owner approval on a card (P0-2).
    ///
    /// Sets `approved_at` and `approved_by`, clears `needs-approval` / `waiting-external` labels
    /// and block/failure state, and promotes `blocked`/`triage` cards to `ready` (or `todo` if
    /// linked parents are unfinished). Keeps `origin` immutable for audit and `<untrusted_input>`
    /// prompt fencing.
    pub fn approve(&self, id: &str, actor: &str, note: Option<&str>) -> Result<BoardCard> {
        let clean_actor = actor.trim();
        if clean_actor.is_empty() {
            bail!("approval actor must not be empty");
        }
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let cur_status = get_task_status(&tx, id)?;
        if matches!(cur_status.as_str(), "done" | "archived") {
            bail!(
                "cannot approve task '{}' in terminal status '{}'",
                id,
                cur_status
            );
        }

        let target_status = if cur_status == "blocked" || cur_status == "triage" {
            if has_unfinished_parents(&tx, id)? {
                "todo".to_string()
            } else {
                "ready".to_string()
            }
        } else {
            cur_status.clone()
        };
        let now = unix_now();
        // M1: preserve live `claim_worker` / `claim_expires_at` when approving an already-`running`
        // card so a stale approval tap never strands an active worker lease, and only reset
        // `consecutive_failures` / `block_kind` when transitioning out of a non-running state.
        tx.execute(
            "UPDATE tasks
             SET status = ?1,
                 block_kind = CASE WHEN ?1 = 'running' THEN block_kind ELSE NULL END,
                 consecutive_failures = CASE WHEN ?1 = ?5 THEN consecutive_failures ELSE 0 END,
                 claim_worker = CASE WHEN ?1 = 'running' THEN claim_worker ELSE NULL END,
                 claim_expires_at = CASE WHEN ?1 = 'running' THEN claim_expires_at ELSE NULL END,
                 approved_at = ?2,
                 approved_by = ?3,
                 updated_at = ?2
             WHERE id = ?4",
            params![target_status, now, clean_actor, id, cur_status],
        )?;
        tx.execute(
            "DELETE FROM task_labels WHERE task_id = ?1 AND label IN ('needs-approval', 'waiting-external')",
            params![id],
        )?;
        let clean_note = note.map(str::trim).filter(|s| !s.is_empty());
        if let Some(body) = clean_note {
            tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![id, clean_actor, body, now],
            )?;
        }
        let detail = match clean_note {
            Some(body) => format!("from={cur_status} to={target_status} note={body}"),
            None => format!("from={cur_status} to={target_status}"),
        };
        record_event(&tx, id, "approved", clean_actor, &detail, now)?;
        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Move a `blocked` or `triage` card back to `ready` (or `todo` if parents are unfinished),
    /// clearing approval/external-wait labels and claim state.
    ///
    /// Security invariant (P0-2): never implicitly grants owner approval to `untrusted:*` cards.
    /// Attempting to unblock an unapproved `untrusted:*` card fails closed with an actionable error.
    pub fn unblock(&self, id: &str, actor: &str) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let state = get_task_approval_state(&tx, id)?;
        if state.status != "blocked" && state.status != "triage" {
            bail!(
                "cannot unblock task '{}' from status '{}' (expected blocked or triage)",
                id,
                state.status
            );
        }
        if is_untrusted_origin_str(state.origin.as_deref())
            && !is_approved_fields(state.approved_at, state.approved_by.as_deref())
        {
            bail!(
                "cannot unblock untrusted-origin task '{}' without explicit owner approval (run `/board approve {}` in Telegram or `tau board approve {}` from a local owner shell)",
                id,
                id,
                id
            );
        }
        let cur_status = state.status;

        let target_status = if has_unfinished_parents(&tx, id)? {
            "todo"
        } else {
            "ready"
        };
        let now = unix_now();
        tx.execute(
            "UPDATE tasks
             SET status = ?1,
                 block_kind = NULL,
                 consecutive_failures = 0,
                 claim_worker = NULL,
                 claim_expires_at = NULL,
                 updated_at = ?2
             WHERE id = ?3",
            params![target_status, now, id],
        )?;
        tx.execute(
            "DELETE FROM task_labels WHERE task_id = ?1 AND label IN ('needs-approval', 'waiting-external')",
            params![id],
        )?;
        record_event(
            &tx,
            id,
            "unblocked",
            actor,
            &format!("from={cur_status} to={target_status}"),
            now,
        )?;
        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Record an answer comment on a card and unblock it (`blocked|triage -> ready`).
    ///
    /// Security invariant (P0-2): never implicitly grants owner approval to `untrusted:*` cards.
    /// Attempting to answer-unblock an unapproved `untrusted:*` card in `blocked`/`triage` fails
    /// closed so it cannot enter a re-quarantine loop or bypass owner approval.
    pub fn answer(&self, id: &str, answer_text: &str, actor: &str) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let state = get_task_approval_state(&tx, id)?;
        if (state.status == "blocked" || state.status == "triage")
            && is_untrusted_origin_str(state.origin.as_deref())
            && !is_approved_fields(state.approved_at, state.approved_by.as_deref())
        {
            bail!(
                "cannot unblock untrusted-origin task '{}' via answer without explicit owner approval (run `/board approve {}` in Telegram or `tau board approve {}` from a local owner shell)",
                id,
                id,
                id
            );
        }
        let cur_status = state.status;
        let now = unix_now();

        tx.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![id, actor.trim(), answer_text, now],
        )?;

        if cur_status == "blocked" || cur_status == "triage" {
            let target_status = if has_unfinished_parents(&tx, id)? {
                "todo"
            } else {
                "ready"
            };
            tx.execute(
                "UPDATE tasks
                 SET status = ?1,
                     block_kind = NULL,
                     consecutive_failures = 0,
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     updated_at = ?2
                 WHERE id = ?3",
                params![target_status, now, id],
            )?;
            tx.execute(
                "DELETE FROM task_labels WHERE task_id = ?1 AND label IN ('needs-approval', 'waiting-external')",
                params![id],
            )?;
        } else {
            tx.execute(
                "UPDATE tasks SET updated_at = ?1 WHERE id = ?2",
                params![now, id],
            )?;
        }

        record_event(&tx, id, "answered", actor.trim(), answer_text, now)?;
        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Quarantine an untrusted card: move to `blocked`, set `block_kind = 'untrusted'`,
    /// revoke any prior owner approval, attach `quarantine_label`, and record a comment.
    pub fn quarantine(&self, id: &str, reason: &str, quarantine_label: &str) -> Result<()> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        ensure_task_exists(&tx, id)?;
        let now = unix_now();

        tx.execute(
            "UPDATE tasks
             SET status = 'blocked',
                 block_kind = 'untrusted',
                 claim_worker = NULL,
                 claim_expires_at = NULL,
                 approved_at = NULL,
                 approved_by = NULL,
                 updated_at = ?1
             WHERE id = ?2",
            params![now, id],
        )?;
        let lbl = quarantine_label.trim();
        if !lbl.is_empty() {
            tx.execute(
                "INSERT OR IGNORE INTO task_labels (task_id, label) VALUES (?1, ?2)",
                params![id, lbl],
            )?;
        }
        tx.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, 'system', ?2, ?3)",
            params![id, reason, now],
        )?;
        record_event(&tx, id, "quarantined", "system", reason, now)?;
        tx.commit()?;
        Ok(())
    }

    /// Release all `running` cards claimed by `worker_prefix` (exact match or prefix match) back to `ready`.
    pub fn release_for_worker(&self, worker_prefix: &str) -> Result<usize> {
        let trimmed = worker_prefix.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let (exact, like_pattern) = if let Some(base) = trimmed.strip_suffix('*') {
            (base.to_string(), format!("{base}%"))
        } else {
            (trimmed.to_string(), format!("{trimmed}:%"))
        };

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let mut stmt = tx.prepare(
            "SELECT id FROM tasks
             WHERE status = 'running'
               AND (claim_worker = ?1 OR claim_worker LIKE ?2)",
        )?;
        let ids: Vec<String> = stmt
            .query_map(params![exact, like_pattern], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        for id in &ids {
            tx.execute(
                "UPDATE tasks
                 SET status = 'ready',
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     updated_at = ?1
                 WHERE id = ?2",
                params![now, id],
            )?;
            record_event(
                &tx,
                id,
                "released",
                trimmed,
                "worker lease released",
                now,
            )?;
        }

        tx.commit()?;
        Ok(ids.len())
    }

    /// Record an execution failure on a card.
    ///
    /// Increments `consecutive_failures`; if `>= max_retries`, moves card to `blocked` and
    /// attaches `needs-approval`; otherwise releases back to `ready`.
    pub fn record_failure(&self, id: &str, reason: &str) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (consecutive_failures, max_retries): (i64, i64) = tx
            .query_row(
                "SELECT consecutive_failures, max_retries FROM tasks WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("task '{}' not found", id))?;

        let now = unix_now();
        let next_failures = consecutive_failures + 1;
        if next_failures >= max_retries {
            tx.execute(
                "UPDATE tasks
                 SET status = 'blocked',
                     block_kind = 'max_retries',
                     consecutive_failures = ?1,
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     updated_at = ?2
                 WHERE id = ?3",
                params![next_failures, now, id],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO task_labels (task_id, label) VALUES (?1, 'needs-approval')",
                params![id],
            )?;
            tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, 'system', ?2, ?3)",
                params![
                    id,
                    format!("Failure {next_failures}/{max_retries} (blocked): {reason}"),
                    now
                ],
            )?;
            record_event(&tx, id, "failure_blocked", "system", reason, now)?;
        } else {
            tx.execute(
                "UPDATE tasks
                 SET status = 'ready',
                     consecutive_failures = ?1,
                     claim_worker = NULL,
                     claim_expires_at = NULL,
                     updated_at = ?2
                 WHERE id = ?3",
                params![next_failures, now, id],
            )?;
            tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, 'system', ?2, ?3)",
                params![
                    id,
                    format!("Failure {next_failures}/{max_retries} (requeued): {reason}"),
                    now
                ],
            )?;
            record_event(&tx, id, "failure_requeued", "system", reason, now)?;
        }

        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Record a structured block on a card.
    ///
    /// Increments `block_recurrences`; if `>= 2`, escalates to `triage`, else moves to `blocked`.
    pub fn record_block(&self, id: &str, block_kind: &str, reason: &str) -> Result<BoardCard> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let block_recurrences: i64 = tx
            .query_row(
                "SELECT block_recurrences FROM tasks WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()?
            .ok_or_else(|| anyhow!("task '{}' not found", id))?;

        let now = unix_now();
        let next_recurrences = block_recurrences + 1;
        let next_status = if next_recurrences >= 2 {
            "triage"
        } else {
            "blocked"
        };

        tx.execute(
            "UPDATE tasks
             SET status = ?1,
                 block_kind = ?2,
                 block_recurrences = ?3,
                 claim_worker = NULL,
                 claim_expires_at = NULL,
                 updated_at = ?4
             WHERE id = ?5",
            params![next_status, block_kind.trim(), next_recurrences, now, id],
        )?;
        tx.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?1, 'system', ?2, ?3)",
            params![id, format!("[{}] {}", block_kind.trim(), reason), now],
        )?;
        let event_type = if next_status == "triage" {
            "escalated_triage"
        } else {
            "blocked"
        };
        record_event(
            &tx,
            id,
            event_type,
            "system",
            &format!("kind={} recurrences={} reason={}", block_kind.trim(), next_recurrences, reason),
            now,
        )?;

        let card = load_card(&tx, id)?;
        tx.commit()?;
        Ok(card)
    }

    /// Promote up to `limit` due `scheduled` cards (`scheduled_at <= now`) to `ready`,
    /// respecting unfinished parent dependencies.
    pub fn wake_due(&self, limit: usize) -> Result<usize> {
        if limit == 0 {
            return Ok(0);
        }
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = unix_now();

        let mut stmt = tx.prepare(
            "SELECT t.id FROM tasks t
             WHERE t.status = 'scheduled'
               AND t.scheduled_at IS NOT NULL
               AND t.scheduled_at <= ?1
               AND NOT EXISTS (
                   SELECT 1
                   FROM task_links l
                   JOIN tasks p ON p.id = l.parent_id
                   WHERE l.child_id = t.id
                     AND p.status != 'done'
               )
             ORDER BY
               CASE lower(t.priority)
                 WHEN 'urgent' THEN 0 WHEN 'p0' THEN 0
                 WHEN 'high' THEN 1 WHEN 'p1' THEN 1
                 WHEN 'normal' THEN 2 WHEN 'p2' THEN 2
                 WHEN 'low' THEN 3 WHEN 'p3' THEN 3
                 ELSE 2
               END ASC,
               CASE WHEN t.deadline_at IS NULL THEN 1 ELSE 0 END ASC,
               t.deadline_at ASC,
               t.scheduled_at ASC
             LIMIT ?2",
        )?;
        let ids: Vec<String> = stmt
            .query_map(params![now, limit as i64], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        for id in &ids {
            tx.execute(
                "UPDATE tasks SET status = 'ready', updated_at = ?1 WHERE id = ?2",
                params![now, id],
            )?;
            record_event(&tx, id, "woken", "system", "scheduled card due", now)?;
        }

        tx.commit()?;
        Ok(ids.len())
    }

    /// Reap `running` cards whose `claim_expires_at <= now`.
    ///
    /// Increments `consecutive_failures`; moves to `blocked` (+ `needs-approval`) when
    /// `consecutive_failures >= max_retries`, otherwise returns to `ready`.
    pub fn reap_expired(&self, now_override: Option<i64>) -> Result<usize> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_override.unwrap_or_else(unix_now);

        let mut stmt = tx.prepare(
            "SELECT id, consecutive_failures, max_retries, claim_worker
             FROM tasks
             WHERE status = 'running'
               AND claim_expires_at IS NOT NULL
               AND claim_expires_at <= ?1",
        )?;
        let expired: Vec<(String, i64, i64, Option<String>)> = stmt
            .query_map(params![now], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);

        for (id, failures, max_retries, prev_worker) in &expired {
            let next_failures = failures + 1;
            let worker_desc = prev_worker.as_deref().unwrap_or("unknown");
            if next_failures >= *max_retries {
                tx.execute(
                    "UPDATE tasks
                     SET status = 'blocked',
                         block_kind = 'lease_expired',
                         consecutive_failures = ?1,
                         claim_worker = NULL,
                         claim_expires_at = NULL,
                         updated_at = ?2
                     WHERE id = ?3",
                    params![next_failures, now, id],
                )?;
                tx.execute(
                    "INSERT OR IGNORE INTO task_labels (task_id, label) VALUES (?1, 'needs-approval')",
                    params![id],
                )?;
                record_event(
                    &tx,
                    id,
                    "lease_expired_blocked",
                    "system",
                    &format!("worker={worker_desc} failures={next_failures}/{max_retries}"),
                    now,
                )?;
            } else {
                tx.execute(
                    "UPDATE tasks
                     SET status = 'ready',
                         consecutive_failures = ?1,
                         claim_worker = NULL,
                         claim_expires_at = NULL,
                         updated_at = ?2
                     WHERE id = ?3",
                    params![next_failures, now, id],
                )?;
                record_event(
                    &tx,
                    id,
                    "lease_expired_requeued",
                    "system",
                    &format!("worker={worker_desc} failures={next_failures}/{max_retries}"),
                    now,
                )?;
            }
        }

        tx.commit()?;
        Ok(expired.len())
    }

    /// Walk up to root ancestor(s) via `task_links` and verify the entire root + descendants
    /// subtree is in status `done`.
    pub fn is_owner_tree_complete(&self, card_id: &str) -> Result<bool> {
        let conn = self.lock_conn()?;
        ensure_task_exists(&conn, card_id)?;

        // 1. Walk upward via task_links to discover all root ancestors (nodes with no parents).
        let mut up_visited: HashSet<String> = HashSet::new();
        let mut up_queue: VecDeque<String> = VecDeque::new();
        let mut roots: HashSet<String> = HashSet::new();
        up_visited.insert(card_id.to_string());
        up_queue.push_back(card_id.to_string());

        while let Some(curr) = up_queue.pop_front() {
            let mut stmt = conn.prepare("SELECT parent_id FROM task_links WHERE child_id = ?1")?;
            let parents: Vec<String> = stmt
                .query_map(params![curr], |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            if parents.is_empty() {
                roots.insert(curr);
            } else {
                for p in parents {
                    if up_visited.insert(p.clone()) {
                        up_queue.push_back(p);
                    }
                }
            }
        }
        if roots.is_empty() {
            roots.insert(card_id.to_string());
        }

        // 2. Walk downward from all roots to collect the entire subtree.
        let mut subtree: HashSet<String> = HashSet::new();
        let mut down_queue: VecDeque<String> = VecDeque::new();
        for r in roots {
            if subtree.insert(r.clone()) {
                down_queue.push_back(r);
            }
        }
        if subtree.insert(card_id.to_string()) {
            down_queue.push_back(card_id.to_string());
        }

        while let Some(curr) = down_queue.pop_front() {
            let mut stmt = conn.prepare("SELECT child_id FROM task_links WHERE parent_id = ?1")?;
            let children: Vec<String> = stmt
                .query_map(params![curr], |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for c in children {
                if subtree.insert(c.clone()) {
                    down_queue.push_back(c);
                }
            }
        }

        // 3. Verify every card in the subtree is `done`.
        for id in &subtree {
            let st: Option<String> = conn
                .query_row("SELECT status FROM tasks WHERE id = ?1", params![id], |r| {
                    r.get(0)
                })
                .optional()?;
            if st.as_deref() != Some("done") {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Return task counts grouped by status plus total.
    pub fn stats(&self) -> Result<BoardStats> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare("SELECT status, COUNT(*) FROM tasks GROUP BY status")?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut stats = BoardStats::default();
        for (status, count) in rows {
            let c = count.max(0) as usize;
            stats.total += c;
            stats.by_status.insert(status, c);
        }
        Ok(stats)
    }

    /// Idempotently import tasks, labels, comments, proofs, and parent/child links from a legacy
    /// read-only `kanban.db` and optional `kanban_meta.sqlite`.
    ///
    /// Gracefully introspects table columns via `PRAGMA table_info`, mapping `body -> notes`,
    /// `priority_name`/integer `priority -> string priority`, and `created_by -> origin`.
    pub fn import_legacy_hermes(
        &self,
        kanban_db: &Path,
        meta_db: Option<&Path>,
    ) -> Result<ImportReport> {
        let src = Connection::open_with_flags(
            kanban_db,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("failed to open legacy kanban db {}", kanban_db.display()))?;

        let meta_conn = match meta_db {
            Some(p) => Some(
                Connection::open_with_flags(
                    p,
                    OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
                )
                .with_context(|| format!("failed to open legacy meta db {}", p.display()))?,
            ),
            None => None,
        };

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut report = ImportReport::default();

        import_tasks_from_legacy(&src, &tx, &mut report)?;
        import_auxiliary_tables_from_legacy(&src, &tx, &mut report)?;

        if let Some(ref mconn) = meta_conn {
            backfill_meta_from_legacy(mconn, &tx, &mut report)?;
            import_auxiliary_tables_from_legacy(mconn, &tx, &mut report)?;
        }

        tx.commit()?;
        Ok(report)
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
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'todo',
                assignee TEXT NOT NULL DEFAULT '',
                priority TEXT NOT NULL DEFAULT 'normal',
                origin TEXT,
                idempotency_key TEXT UNIQUE,
                scheduled_at INTEGER,
                deadline_at INTEGER,
                claim_worker TEXT,
                claim_expires_at INTEGER,
                block_kind TEXT,
                block_recurrences INTEGER NOT NULL DEFAULT 0,
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 2,
                created_by_card_id TEXT,
                summary TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                completed_at INTEGER
            );

            CREATE TABLE IF NOT EXISTS task_labels (
                task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                label TEXT NOT NULL,
                PRIMARY KEY (task_id, label)
            );

            CREATE TABLE IF NOT EXISTS task_comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                author TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS task_links (
                parent_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                child_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                PRIMARY KEY (parent_id, child_id)
            );

            CREATE TABLE IF NOT EXISTS task_proofs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS task_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
            CREATE INDEX IF NOT EXISTS idx_tasks_scheduled ON tasks(status, scheduled_at);
            CREATE INDEX IF NOT EXISTS idx_tasks_claim_expires ON tasks(status, claim_expires_at);
            CREATE INDEX IF NOT EXISTS idx_tasks_assignee ON tasks(assignee);
            CREATE INDEX IF NOT EXISTS idx_task_labels_label ON task_labels(label);
            CREATE INDEX IF NOT EXISTS idx_task_links_child ON task_links(child_id);
            CREATE INDEX IF NOT EXISTS idx_task_comments_task ON task_comments(task_id);
            CREATE INDEX IF NOT EXISTS idx_task_proofs_task ON task_proofs(task_id);
            CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id);

            PRAGMA user_version = 1;
            ",
        )?;
    }
    if version < 2 {
        let cols: HashSet<String> = conn
            .prepare("PRAGMA table_info(tasks)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        if !cols.contains("verify_cmd") {
            conn.execute("ALTER TABLE tasks ADD COLUMN verify_cmd TEXT", [])?;
        }
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS task_subscriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                profile_name TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                thread_id INTEGER,
                created_at INTEGER NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_task_subscriptions_unique
                ON task_subscriptions (task_id, profile_name, chat_id, COALESCE(thread_id, 0));

            CREATE INDEX IF NOT EXISTS idx_task_subscriptions_task
                ON task_subscriptions (task_id);

            CREATE TABLE IF NOT EXISTS board_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            PRAGMA user_version = 2;
            ",
        )?;
    }
    if version < 3 {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tx_version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if tx_version < 3 {
            let cols: HashSet<String> = tx
                .prepare("PRAGMA table_info(tasks)")?
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            if !cols.contains("approved_at") {
                tx.execute("ALTER TABLE tasks ADD COLUMN approved_at INTEGER", [])?;
            }
            if !cols.contains("approved_by") {
                tx.execute("ALTER TABLE tasks ADD COLUMN approved_by TEXT", [])?;
            }
            // Seed transition_notifier_cursor on upgrade/init to current MAX(id) so existing
            // historical task_events are never replayed as an alert burst.
            tx.execute(
                "INSERT OR IGNORE INTO board_meta (key, value)
                 VALUES (
                     ?1,
                     CAST(COALESCE((SELECT MAX(id) FROM task_events), 0) AS TEXT)
                 )",
                params![crate::kanban::KANBAN_NOTIFIER_CURSOR_KEY],
            )?;
            tx.pragma_update(None, "user_version", 3)?;
        }
        tx.commit()?;
    }
    if version < 4 {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tx_version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if tx_version < 4 {
            let cols: HashSet<String> = tx
                .prepare("PRAGMA table_info(tasks)")?
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            if !cols.contains("created_by_actor") {
                tx.execute("ALTER TABLE tasks ADD COLUMN created_by_actor TEXT", [])?;
            }
            tx.pragma_update(None, "user_version", 4)?;
        }
        tx.commit()?;
    }
    // Idempotent read-first self-healing check for any missing `tasks` columns on upgraded DBs.
    // Only enters a BEGIN IMMEDIATE write transaction if a column is actually missing, preventing
    // concurrent `BoardStore::open` races on `duplicate column name`.
    const BOARD_REQUIRED_COLS: &[(&str, &str)] = &[
        ("verify_cmd", "ALTER TABLE tasks ADD COLUMN verify_cmd TEXT"),
        ("approved_at", "ALTER TABLE tasks ADD COLUMN approved_at INTEGER"),
        ("approved_by", "ALTER TABLE tasks ADD COLUMN approved_by TEXT"),
        (
            "created_by_actor",
            "ALTER TABLE tasks ADD COLUMN created_by_actor TEXT",
        ),
    ];
    let existing_cols: HashSet<String> = conn
        .prepare("PRAGMA table_info(tasks)")?
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    if BOARD_REQUIRED_COLS
        .iter()
        .any(|(col, _)| !existing_cols.contains(*col))
    {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tx_cols: HashSet<String> = tx
            .prepare("PRAGMA table_info(tasks)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        for (col, ddl) in BOARD_REQUIRED_COLS {
            if !tx_cols.contains(*col) {
                tx.execute(ddl, [])?;
            }
        }
        tx.commit()?;
    }
    Ok(())
}

/// Lightweight read-only schema probe for `board.sqlite` used by `tau doctor` and `tau selftest`.
pub fn probe_board_sqlite_schema(conn: &Connection) -> Result<()> {
    const PROBES: &[(&str, &str)] = &[
        (
            "tasks",
            "SELECT id, title, status, verify_cmd, approved_at, approved_by, created_by_actor FROM tasks LIMIT 1",
        ),
        (
            "task_subscriptions",
            "SELECT id, task_id, profile_name FROM task_subscriptions LIMIT 1",
        ),
        (
            "board_meta",
            "SELECT key, value FROM board_meta LIMIT 1",
        ),
    ];
    for (table, sql) in PROBES {
        conn.query_row(sql, [], |_| Ok(()))
            .optional()
            .with_context(|| format!("board schema probe failed on `{table}`"))?;
    }
    Ok(())
}

fn generate_card_id() -> String {
    let raw = uuid::Uuid::new_v4().simple().to_string();
    format!("card-{}", &raw[..8])
}

fn query_health_bucket(
    conn: &Connection,
    sql: &str,
    bind: &[&dyn rusqlite::ToSql],
) -> Result<BoardHealthBucket> {
    let mut stmt = conn.prepare(sql)?;
    let card_ids: Vec<String> = stmt
        .query_map(bind, |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(BoardHealthBucket {
        count: card_ids.len(),
        card_ids,
    })
}

fn count_active_cooldowns_readonly(tau_state_db: &Path, now: i64) -> Option<usize> {
    if !tau_state_db.is_file() {
        return None;
    }
    let conn = Connection::open_with_flags(
        tau_state_db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .ok()?;
    let cnt: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM backend_cooldowns WHERE cooldown_until > ?1",
            params![now],
            |r| r.get(0),
        )
        .ok()?;
    Some(cnt.max(0) as usize)
}

/// Format a `BoardHealthReport` into concise human-readable text.
pub fn format_board_health_text(report: &BoardHealthReport) -> String {
    let mut lines = Vec::new();
    lines.push(format!("total_issues={}", report.total_issues));
    for (name, b) in [
        ("blocked_no_wake", &report.blocked_no_wake),
        ("ready_unclaimed_gt_2h", &report.ready_unclaimed_gt_2h),
        ("done_without_proof", &report.done_without_proof),
        ("scheduled_past_due", &report.scheduled_past_due),
        ("needs_human_gt_24h", &report.needs_human_gt_24h),
    ] {
        if b.card_ids.is_empty() {
            lines.push(format!("  {name}: 0"));
        } else {
            lines.push(format!("  {name}: {} [{}]", b.count, b.card_ids.join(", ")));
        }
    }
    if let Some(cd) = report.active_cooldowns {
        lines.push(format!("  active_cooldowns: {cd}"));
    }
    lines.join("\n")
}

/// Zero-LLM mobile-friendly Telegram `/board` summary of open cards grouped by
/// `ready`, `in_progress` (`running`), `blocked`, and `needs_human`.
pub fn format_board_telegram(cards: &[BoardCard]) -> String {
    let mut ready = Vec::new();
    let mut in_progress = Vec::new();
    let mut blocked = Vec::new();
    let mut needs_human = Vec::new();

    for c in cards {
        if matches!(c.status.as_str(), "done" | "archived") {
            continue;
        }
        let is_human = c.status == "triage"
            || c.labels.iter().any(|l| {
                matches!(
                    l.trim().to_ascii_lowercase().as_str(),
                    "needs-human" | "needs_human" | "needs-approval" | "needs_approval"
                )
            });
        if is_human {
            needs_human.push(c);
        } else {
            match c.status.as_str() {
                "ready" => ready.push(c),
                "running" | "in_progress" | "review" => in_progress.push(c),
                "blocked" => blocked.push(c),
                _ => {}
            }
        }
    }

    let total_open = ready.len() + in_progress.len() + blocked.len() + needs_human.len();
    if total_open == 0 {
        return "📋 **Board Summary**\nNo open `ready`, `in_progress`, `blocked`, or `needs_human` cards.".to_string();
    }

    let mut lines = vec![format!(
        "📋 **Board Summary** — ready: `{}` · in_progress: `{}` · blocked: `{}` · needs_human: `{}`",
        ready.len(),
        in_progress.len(),
        blocked.len(),
        needs_human.len()
    )];

    for (icon, heading, group) in [
        ("🙋", "Needs Human", &needs_human),
        ("🔄", "In Progress", &in_progress),
        ("🟢", "Ready", &ready),
        ("⛔", "Blocked", &blocked),
    ] {
        if group.is_empty() {
            continue;
        }
        lines.push(String::new());
        lines.push(format!("{icon} **{heading} ({})**", group.len()));
        for card in group.iter().take(5) {
            let prio = if card.priority == "normal" {
                String::new()
            } else {
                format!(" [{}]", card.priority)
            };
            let title: String = if card.title.chars().count() > 72 {
                format!("{}…", card.title.chars().take(71).collect::<String>())
            } else {
                card.title.clone()
            };
            lines.push(format!("• `{}`{prio} — {title}", card.id));
        }
        if group.len() > 5 {
            lines.push(format!("  _… and {} more_", group.len() - 5));
        }
    }

    lines.join("\n")
}

/// Deterministic fault-to-card escalation for `tau trigger --on-consecutive-errors <N> --file-card`.
/// Tracks consecutive error streak per `job_key` in `hub_kv` (resets to `0` on success),
/// and files ONE deduplicated `ready` card on `board.sqlite` once streak >= `threshold`
/// (with zero LLM tokens!).
#[allow(clippy::too_many_arguments)]
pub async fn record_trigger_outcome_and_escalate(
    db: &crate::db::Db,
    board_db_path: &Path,
    job_key: &str,
    profile: &str,
    source: &str,
    succeeded: bool,
    error_detail: Option<&str>,
    threshold: u32,
    file_card: bool,
) -> Result<TriggerEscalationOutcome> {
    let kv_key = format!("trigger_err_streak:{job_key}");
    if succeeded {
        db.set_kv(kv_key, "0".to_string()).await?;
        return Ok(TriggerEscalationOutcome {
            streak: 0,
            filed_card_id: None,
            existing_open_card_id: None,
        });
    }

    let prev = db
        .get_kv(kv_key.clone())
        .await?
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let streak = prev.saturating_add(1);
    db.set_kv(kv_key, streak.to_string()).await?;

    if !file_card || threshold == 0 || streak < threshold {
        return Ok(TriggerEscalationOutcome {
            streak,
            filed_card_id: None,
            existing_open_card_id: None,
        });
    }

    let dedup_label = format!("trigger-fault:{}", sanitize_trigger_label_key(job_key));
    let board_path = board_db_path.to_path_buf();
    let title = format!("Trigger failure ({job_key}): {streak} consecutive errors");
    let notes = format!(
        "Automated 0-LLM fault escalation.\n- Profile: {profile}\n- Source: {source}\n- Job key: {job_key}\n- Consecutive errors: {streak} (threshold: {threshold})\n- Last error: {}",
        error_detail.unwrap_or("unknown error")
    );
    let assignee = profile.to_string();
    let dedup_clone = dedup_label.clone();

    let (filed_card_id, existing_open_card_id) =
        tokio::task::spawn_blocking(move || -> Result<(Option<String>, Option<String>)> {
            let store = BoardStore::open(&board_path)?;
            if let Some(existing) = store.find_open_card_with_label(&dedup_clone)? {
                return Ok((None, Some(existing.id)));
            }
            let card = store.create(CreateTaskInput {
                id: None,
                title,
                notes,
                status: Some("ready".to_string()),
                assignee,
                priority: Some("high".to_string()),
                origin: Some("trigger-escalation".to_string()),
                idempotency_key: None,
                scheduled_at: None,
                deadline_at: None,
                max_retries: None,
                created_by_card_id: None,
                labels: vec!["trigger-fault".to_string(), dedup_clone],
                parent_ids: Vec::new(),
                actor: Some("tau-trigger".to_string()),
                verify_cmd: None,
            })?;
            Ok((Some(card.id), None))
        })
        .await
        .context("board escalation task panicked")??;

    Ok(TriggerEscalationOutcome {
        streak,
        filed_card_id,
        existing_open_card_id,
    })
}

fn sanitize_trigger_label_key(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':') {
                c
            } else {
                '-'
            }
        })
        .take(80)
        .collect();
    if cleaned.is_empty() {
        "default".to_string()
    } else {
        cleaned
    }
}

fn validate_status(s: &str) -> Result<&'static str> {
    let lower = s.trim().to_ascii_lowercase();
    for &valid in VALID_STATUSES {
        if lower == valid {
            return Ok(valid);
        }
    }
    bail!(
        "invalid task status '{}' (expected one of {})",
        s,
        VALID_STATUSES.join("|")
    )
}

fn normalize_priority(s: &str) -> Result<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "urgent" | "p0" => Ok("urgent"),
        "high" | "p1" => Ok("high"),
        "normal" | "p2" | "" => Ok("normal"),
        "low" | "p3" => Ok("low"),
        other => bail!(
            "invalid task priority '{}' (expected urgent|high|normal|low)",
            other
        ),
    }
}

fn infer_proof_kind(value: &str) -> &'static str {
    let lower = value.trim().to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        "url"
    } else if value.starts_with('/') || value.starts_with("./") {
        "path"
    } else {
        "text"
    }
}

fn ensure_task_exists(conn: &Connection, id: &str) -> Result<()> {
    let exists: Option<i64> = conn
        .query_row("SELECT 1 FROM tasks WHERE id = ?1", params![id], |r| r.get(0))
        .optional()?;
    if exists.is_none() {
        bail!("task '{}' not found", id);
    }
    Ok(())
}

fn get_task_status(conn: &Connection, id: &str) -> Result<String> {
    conn.query_row("SELECT status FROM tasks WHERE id = ?1", params![id], |r| {
        r.get(0)
    })
    .optional()?
    .ok_or_else(|| anyhow!("task '{}' not found", id))
}

struct TaskApprovalState {
    status: String,
    origin: Option<String>,
    approved_at: Option<i64>,
    approved_by: Option<String>,
}

fn get_task_approval_state(conn: &Connection, id: &str) -> Result<TaskApprovalState> {
    conn.query_row(
        "SELECT status, origin, approved_at, approved_by FROM tasks WHERE id = ?1",
        params![id],
        |r| {
            Ok(TaskApprovalState {
                status: r.get(0)?,
                origin: r.get(1)?,
                approved_at: r.get(2)?,
                approved_by: r.get(3)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| anyhow!("task '{}' not found", id))
}

fn is_untrusted_origin_str(origin: Option<&str>) -> bool {
    origin
        .map(|o| o.to_ascii_lowercase().starts_with("untrusted:"))
        .unwrap_or(false)
}

fn is_approved_fields(approved_at: Option<i64>, approved_by: Option<&str>) -> bool {
    approved_at.is_some() && approved_by.map(str::trim).is_some_and(|s| !s.is_empty())
}

fn has_unfinished_parents(conn: &Connection, id: &str) -> Result<bool> {
    let unfinished: Option<i64> = conn
        .query_row(
            "SELECT 1
             FROM task_links l
             JOIN tasks p ON p.id = l.parent_id
             WHERE l.child_id = ?1
               AND p.status != 'done'
             LIMIT 1",
            params![id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(unfinished.is_some())
}

fn record_event(
    tx: &Transaction<'_>,
    task_id: &str,
    event_type: &str,
    actor: &str,
    detail: &str,
    created_at: i64,
) -> Result<()> {
    tx.execute(
        "INSERT INTO task_events (task_id, event_type, actor, detail, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![task_id, event_type, actor, detail, created_at],
    )?;
    Ok(())
}

fn recompute_ready(tx: &Transaction<'_>, completed_parent_id: &str, actor: &str, now: i64) -> Result<usize> {
    let mut stmt = tx.prepare(
        "SELECT t.id FROM tasks t
         WHERE t.status = 'todo'
           AND t.scheduled_at IS NULL
           AND EXISTS (
               SELECT 1 FROM task_links l
               WHERE l.child_id = t.id AND l.parent_id = ?1
           )
           AND NOT EXISTS (
               SELECT 1
               FROM task_links l2
               JOIN tasks p ON p.id = l2.parent_id
               WHERE l2.child_id = t.id
                 AND p.status != 'done'
           )",
    )?;
    let promoted: Vec<String> = stmt
        .query_map(params![completed_parent_id], |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);

    for child_id in &promoted {
        tx.execute(
            "UPDATE tasks SET status = 'ready', updated_at = ?1 WHERE id = ?2",
            params![now, child_id],
        )?;
        record_event(
            tx,
            child_id,
            "promoted_ready",
            actor,
            &format!("parent_completed={completed_parent_id}"),
            now,
        )?;
    }
    Ok(promoted.len())
}

fn load_card(conn: &Connection, id: &str) -> Result<BoardCard> {
    let mut card = conn
        .query_row(
            "SELECT id, title, notes, assignee, status, priority, origin, deadline_at, scheduled_at, verify_cmd, approved_at, approved_by, created_by_actor, created_at, updated_at
             FROM tasks WHERE id = ?1",
            params![id],
            |r| {
                Ok(BoardCard {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    notes: r.get(2)?,
                    assignee: r.get(3)?,
                    status: r.get(4)?,
                    priority: r.get(5)?,
                    origin: r.get(6)?,
                    created_by: r.get(12)?,
                    labels: Vec::new(),
                    comments: Vec::new(),
                    deadline_at: r.get(7)?,
                    scheduled_at: r.get(8)?,
                    proofs: Vec::new(),
                    parent_ids: Vec::new(),
                    child_ids: Vec::new(),
                    verify_cmd: r.get(9)?,
                    approved_at: r.get(10)?,
                    approved_by: r.get(11)?,
                    created_at: r.get(13)?,
                    updated_at: r.get(14)?,
                })
            },
        )
        .optional()?
        .ok_or_else(|| anyhow!("task '{}' not found", id))?;

    {
        let mut stmt = conn
            .prepare("SELECT label FROM task_labels WHERE task_id = ?1 ORDER BY label ASC")?;
        card.labels = stmt
            .query_map(params![id], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
    }

    {
        let mut stmt = conn.prepare(
            "SELECT author, body FROM task_comments WHERE task_id = ?1 ORDER BY id ASC",
        )?;
        card.comments = stmt
            .query_map(params![id], |r| {
                let author: String = r.get(0)?;
                let body: String = r.get(1)?;
                if author.trim().is_empty() {
                    Ok(body)
                } else {
                    Ok(format!("{}: {}", author.trim(), body))
                }
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
    }

    {
        let mut stmt = conn
            .prepare("SELECT value FROM task_proofs WHERE task_id = ?1 ORDER BY id ASC")?;
        card.proofs = stmt
            .query_map(params![id], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
    }

    {
        let mut stmt = conn.prepare(
            "SELECT parent_id FROM task_links WHERE child_id = ?1 ORDER BY parent_id ASC",
        )?;
        card.parent_ids = stmt
            .query_map(params![id], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
    }

    {
        let mut stmt = conn.prepare(
            "SELECT child_id FROM task_links WHERE parent_id = ?1 ORDER BY child_id ASC",
        )?;
        card.child_ids = stmt
            .query_map(params![id], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
    }

    Ok(card)
}

// ---------------------------------------------------------------------------
// Legacy SQLite import helpers (strictly read-only on source databases)
// ---------------------------------------------------------------------------

fn list_tables(conn: &Connection) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'table'")?;
    let names = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(names.into_iter().collect())
}

fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>> {
    // Only invoked with names verified against sqlite_master.
    let mut stmt = conn.prepare(&format!("PRAGMA table_info(\"{}\")", table.replace('"', "")))?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(cols)
}

fn val_to_string(v: ValueRef<'_>) -> Option<String> {
    match v {
        ValueRef::Null => None,
        ValueRef::Integer(i) => Some(i.to_string()),
        ValueRef::Real(f) => Some(f.to_string()),
        ValueRef::Text(b) => Some(String::from_utf8_lossy(b).into_owned()),
        ValueRef::Blob(_) => None,
    }
}

fn val_to_i64(v: ValueRef<'_>) -> Option<i64> {
    match v {
        ValueRef::Null => None,
        ValueRef::Integer(i) => Some(i),
        ValueRef::Real(f) => Some(f as i64),
        ValueRef::Text(b) => {
            let s = String::from_utf8_lossy(b);
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            if let Ok(n) = trimmed.parse::<i64>() {
                return Some(n);
            }
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
                return Some(dt.timestamp());
            }
            if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S") {
                return Some(ndt.and_utc().timestamp());
            }
            if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M:%S") {
                return Some(ndt.and_utc().timestamp());
            }
            None
        }
        ValueRef::Blob(_) => None,
    }
}

fn map_legacy_status(raw: Option<&str>) -> &'static str {
    match raw.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "todo" | "backlog" | "inbox" | "open" | "new" => "todo",
        "ready" | "queued" => "ready",
        "scheduled" | "deferred" | "snoozed" => "scheduled",
        "running" | "in_progress" | "in-progress" | "doing" | "active" | "claimed" => "running",
        "review" | "in_review" | "in-review" => "review",
        "blocked" | "waiting" | "needs_approval" | "needs-approval" => "blocked",
        "triage" => "triage",
        "done" | "completed" | "closed" | "resolved" => "done",
        "archived" | "cancelled" | "canceled" => "archived",
        _ => "todo",
    }
}

fn map_legacy_priority_str(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "urgent" | "p0" | "critical" | "0" => "urgent",
        "high" | "p1" | "1" => "high",
        "normal" | "medium" | "p2" | "2" | "" => "normal",
        "low" | "p3" | "3" => "low",
        _ => "normal",
    }
}

fn map_legacy_priority_val(v: ValueRef<'_>) -> &'static str {
    match v {
        ValueRef::Integer(i) => match i {
            i if i <= 0 => "urgent",
            1 => "high",
            2 => "normal",
            _ => "low",
        },
        ValueRef::Text(b) => map_legacy_priority_str(&String::from_utf8_lossy(b)),
        _ => "normal",
    }
}

fn parse_inline_labels(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
            return arr
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn find_col_idx(cols_lower: &[String], candidates: &[&str]) -> Option<usize> {
    for cand in candidates {
        if let Some(pos) = cols_lower.iter().position(|c| c == cand) {
            return Some(pos);
        }
    }
    None
}

fn import_tasks_from_legacy(
    src: &Connection,
    tx: &Transaction<'_>,
    report: &mut ImportReport,
) -> Result<()> {
    let tables = list_tables(src)?;
    let table_name = if tables.contains("tasks") {
        "tasks"
    } else if tables.contains("cards") {
        "cards"
    } else {
        return Ok(());
    };

    let cols = table_columns(src, table_name)?;
    let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();

    let Some(idx_id) = find_col_idx(&cols_lower, &["id", "card_id", "task_id"]) else {
        return Ok(());
    };
    let idx_title = find_col_idx(&cols_lower, &["title", "name", "subject"]);
    let idx_notes = find_col_idx(&cols_lower, &["notes", "body", "description"]);
    let idx_status = find_col_idx(&cols_lower, &["status", "column", "column_name", "state"]);
    let idx_assignee = find_col_idx(&cols_lower, &["assignee", "owner", "agent"]);
    let idx_prio_name = find_col_idx(&cols_lower, &["priority_name"]);
    let idx_prio = find_col_idx(&cols_lower, &["priority"]);
    let idx_origin = find_col_idx(&cols_lower, &["origin", "created_by", "source"]);
    let idx_idemp = find_col_idx(&cols_lower, &["idempotency_key"]);
    let idx_sched = find_col_idx(&cols_lower, &["scheduled_at", "wake_at"]);
    let idx_deadline = find_col_idx(&cols_lower, &["deadline_at", "due_at"]);
    let idx_worker = find_col_idx(&cols_lower, &["claim_worker", "claimed_by"]);
    let idx_lease = find_col_idx(&cols_lower, &["claim_expires_at", "lease_expires_at"]);
    let idx_bkind = find_col_idx(&cols_lower, &["block_kind"]);
    let idx_brec = find_col_idx(&cols_lower, &["block_recurrences"]);
    let idx_cfail = find_col_idx(&cols_lower, &["consecutive_failures"]);
    let idx_mret = find_col_idx(&cols_lower, &["max_retries"]);
    let idx_cbcard = find_col_idx(&cols_lower, &["created_by_card_id"]);
    let idx_summary = find_col_idx(&cols_lower, &["summary"]);
    let idx_created = find_col_idx(&cols_lower, &["created_at"]);
    let idx_updated = find_col_idx(&cols_lower, &["updated_at"]);
    let idx_completed = find_col_idx(&cols_lower, &["completed_at", "closed_at"]);
    let idx_labels = find_col_idx(&cols_lower, &["labels", "tags"]);

    let select_cols = cols
        .iter()
        .map(|c| format!("\"{}\"", c.replace('"', "")))
        .collect::<Vec<_>>()
        .join(", ");
    let query = format!("SELECT {select_cols} FROM \"{table_name}\"");
    let mut stmt = src.prepare(&query)?;
    let mut rows = stmt.query([])?;
    let now = unix_now();

    while let Some(row) = rows.next()? {
        let Some(id) = val_to_string(row.get_ref(idx_id)?).filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        let title = idx_title
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .unwrap_or_else(|| id.clone());
        let notes = idx_notes
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .unwrap_or_default();
        let status_raw = idx_status.and_then(|i| row.get_ref(i).ok().and_then(val_to_string));
        let status = map_legacy_status(status_raw.as_deref());
        let assignee = idx_assignee
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .unwrap_or_default();

        let priority = if let Some(pn) = idx_prio_name
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty())
        {
            map_legacy_priority_str(&pn)
        } else if let Some(i) = idx_prio {
            row.get_ref(i)
                .map(map_legacy_priority_val)
                .unwrap_or("normal")
        } else {
            "normal"
        };

        let origin = idx_origin
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty());
        let idemp = idx_idemp
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty());
        let scheduled_at = idx_sched.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64));
        let deadline_at = idx_deadline.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64));
        let claim_worker = idx_worker
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty());
        let claim_expires_at = idx_lease.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64));
        let block_kind = idx_bkind
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty());
        let block_recurrences = idx_brec
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
            .unwrap_or(0);
        let consecutive_failures = idx_cfail
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
            .unwrap_or(0);
        let max_retries = idx_mret
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
            .unwrap_or(2);
        let created_by_card_id = idx_cbcard
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .filter(|s| !s.trim().is_empty());
        let summary = idx_summary
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            .unwrap_or_default();
        let created_at = idx_created
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
            .unwrap_or(now);
        let updated_at = idx_updated
            .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
            .unwrap_or(created_at);
        let completed_at = idx_completed.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64));

        let changed = tx.execute(
            "INSERT OR IGNORE INTO tasks (
                id, title, notes, status, assignee, priority, origin, idempotency_key,
                scheduled_at, deadline_at, claim_worker, claim_expires_at,
                block_kind, block_recurrences, consecutive_failures, max_retries,
                created_by_card_id, summary, created_at, updated_at, completed_at
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                ?9, ?10, ?11, ?12,
                ?13, ?14, ?15, ?16,
                ?17, ?18, ?19, ?20, ?21
             )",
            params![
                id,
                title,
                notes,
                status,
                assignee,
                priority,
                origin,
                idemp,
                scheduled_at,
                deadline_at,
                claim_worker,
                claim_expires_at,
                block_kind,
                block_recurrences,
                consecutive_failures,
                max_retries,
                created_by_card_id,
                summary,
                created_at,
                updated_at,
                completed_at,
            ],
        )?;
        if changed == 1 {
            report.tasks_imported += 1;
        } else {
            report.tasks_skipped += 1;
        }

        if let Some(inline) = idx_labels.and_then(|i| row.get_ref(i).ok().and_then(val_to_string)) {
            for lbl in parse_inline_labels(&inline) {
                let inserted = tx.execute(
                    "INSERT OR IGNORE INTO task_labels (task_id, label)
                     SELECT ?1, ?2 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)",
                    params![id, lbl],
                )?;
                report.labels_imported += inserted;
            }
        }
    }

    Ok(())
}

fn backfill_meta_from_legacy(
    meta: &Connection,
    tx: &Transaction<'_>,
    report: &mut ImportReport,
) -> Result<()> {
    let tables = list_tables(meta)?;
    for cand in ["card_meta", "task_meta", "meta", "cards", "tasks"] {
        if !tables.contains(cand) {
            continue;
        }
        let cols = table_columns(meta, cand)?;
        let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
        let Some(idx_id) = find_col_idx(&cols_lower, &["task_id", "card_id", "id"]) else {
            continue;
        };
        let idx_origin = find_col_idx(&cols_lower, &["origin", "created_by", "source"]);
        let idx_prio_name = find_col_idx(&cols_lower, &["priority_name"]);
        let idx_sched = find_col_idx(&cols_lower, &["scheduled_at", "wake_at"]);
        let idx_deadline = find_col_idx(&cols_lower, &["deadline_at", "due_at"]);
        let idx_bkind = find_col_idx(&cols_lower, &["block_kind"]);
        let idx_summary = find_col_idx(&cols_lower, &["summary"]);
        let idx_labels = find_col_idx(&cols_lower, &["labels", "tags"]);

        let select_cols = cols
            .iter()
            .map(|c| format!("\"{}\"", c.replace('"', "")))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stmt = meta.prepare(&format!("SELECT {select_cols} FROM \"{cand}\""))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let Some(id) = val_to_string(row.get_ref(idx_id)?).filter(|s| !s.trim().is_empty())
            else {
                continue;
            };
            if let Some(origin) = idx_origin
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .filter(|s| !s.trim().is_empty())
            {
                tx.execute(
                    "UPDATE tasks SET origin = COALESCE(origin, ?1) WHERE id = ?2",
                    params![origin, id],
                )?;
            }
            if let Some(pn) = idx_prio_name
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .filter(|s| !s.trim().is_empty())
            {
                let mapped = map_legacy_priority_str(&pn);
                tx.execute(
                    "UPDATE tasks SET priority = ?1 WHERE id = ?2 AND priority = 'normal'",
                    params![mapped, id],
                )?;
            }
            if let Some(sched) = idx_sched.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64)) {
                tx.execute(
                    "UPDATE tasks SET scheduled_at = COALESCE(scheduled_at, ?1) WHERE id = ?2",
                    params![sched, id],
                )?;
            }
            if let Some(dl) = idx_deadline.and_then(|i| row.get_ref(i).ok().and_then(val_to_i64)) {
                tx.execute(
                    "UPDATE tasks SET deadline_at = COALESCE(deadline_at, ?1) WHERE id = ?2",
                    params![dl, id],
                )?;
            }
            if let Some(bk) = idx_bkind
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .filter(|s| !s.trim().is_empty())
            {
                tx.execute(
                    "UPDATE tasks SET block_kind = COALESCE(block_kind, ?1) WHERE id = ?2",
                    params![bk, id],
                )?;
            }
            if let Some(sum) = idx_summary
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .filter(|s| !s.trim().is_empty())
            {
                tx.execute(
                    "UPDATE tasks SET summary = CASE WHEN summary = '' THEN ?1 ELSE summary END WHERE id = ?2",
                    params![sum, id],
                )?;
            }
            if let Some(inline) =
                idx_labels.and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
            {
                for lbl in parse_inline_labels(&inline) {
                    let inserted = tx.execute(
                        "INSERT OR IGNORE INTO task_labels (task_id, label)
                         SELECT ?1, ?2 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)",
                        params![id, lbl],
                    )?;
                    report.labels_imported += inserted;
                }
            }
        }
    }
    Ok(())
}

fn import_auxiliary_tables_from_legacy(
    src: &Connection,
    tx: &Transaction<'_>,
    report: &mut ImportReport,
) -> Result<()> {
    let tables = list_tables(src)?;
    let now = unix_now();

    // 1. Labels
    for tbl in ["task_labels", "card_labels", "labels"] {
        if !tables.contains(tbl) {
            continue;
        }
        let cols = table_columns(src, tbl)?;
        let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
        let (Some(i_tid), Some(i_lbl)) = (
            find_col_idx(&cols_lower, &["task_id", "card_id"]),
            find_col_idx(&cols_lower, &["label", "name", "tag"]),
        ) else {
            continue;
        };
        let mut stmt = src.prepare(&format!(
            "SELECT \"{}\", \"{}\" FROM \"{tbl}\"",
            cols[i_tid].replace('"', ""),
            cols[i_lbl].replace('"', "")
        ))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let (Some(tid), Some(lbl)) = (
                val_to_string(row.get_ref(0)?).filter(|s| !s.trim().is_empty()),
                val_to_string(row.get_ref(1)?).filter(|s| !s.trim().is_empty()),
            ) else {
                continue;
            };
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO task_labels (task_id, label)
                 SELECT ?1, ?2 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)",
                params![tid, lbl.trim()],
            )?;
            report.labels_imported += inserted;
        }
    }

    // 2. Comments
    for tbl in ["task_comments", "card_comments", "comments"] {
        if !tables.contains(tbl) {
            continue;
        }
        let cols = table_columns(src, tbl)?;
        let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
        let (Some(i_tid), Some(i_body)) = (
            find_col_idx(&cols_lower, &["task_id", "card_id"]),
            find_col_idx(&cols_lower, &["body", "content", "text", "comment"]),
        ) else {
            continue;
        };
        let i_author = find_col_idx(&cols_lower, &["author", "created_by", "user"]);
        let i_created = find_col_idx(&cols_lower, &["created_at", "timestamp"]);
        let select_cols = cols
            .iter()
            .map(|c| format!("\"{}\"", c.replace('"', "")))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stmt = src.prepare(&format!("SELECT {select_cols} FROM \"{tbl}\""))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let (Some(tid), Some(body)) = (
                val_to_string(row.get_ref(i_tid)?).filter(|s| !s.trim().is_empty()),
                val_to_string(row.get_ref(i_body)?).filter(|s| !s.trim().is_empty()),
            ) else {
                continue;
            };
            let author = i_author
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .unwrap_or_else(|| "legacy".to_string());
            let created_at = i_created
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
                .unwrap_or(now);

            let inserted = tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at)
                 SELECT ?1, ?2, ?3, ?4
                 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)
                   AND NOT EXISTS (
                       SELECT 1 FROM task_comments
                       WHERE task_id = ?1 AND author = ?2 AND body = ?3 AND created_at = ?4
                   )",
                params![tid, author, body, created_at],
            )?;
            report.comments_imported += inserted;
        }
    }

    // 3. Proofs
    for tbl in ["task_proofs", "card_proofs", "proofs"] {
        if !tables.contains(tbl) {
            continue;
        }
        let cols = table_columns(src, tbl)?;
        let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
        let (Some(i_tid), Some(i_val)) = (
            find_col_idx(&cols_lower, &["task_id", "card_id"]),
            find_col_idx(&cols_lower, &["value", "proof", "url", "content"]),
        ) else {
            continue;
        };
        let i_kind = find_col_idx(&cols_lower, &["kind", "type"]);
        let i_created = find_col_idx(&cols_lower, &["created_at", "timestamp"]);
        let select_cols = cols
            .iter()
            .map(|c| format!("\"{}\"", c.replace('"', "")))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stmt = src.prepare(&format!("SELECT {select_cols} FROM \"{tbl}\""))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let (Some(tid), Some(val)) = (
                val_to_string(row.get_ref(i_tid)?).filter(|s| !s.trim().is_empty()),
                val_to_string(row.get_ref(i_val)?).filter(|s| !s.trim().is_empty()),
            ) else {
                continue;
            };
            let kind = i_kind
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_string))
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| infer_proof_kind(&val).to_string());
            let created_at = i_created
                .and_then(|i| row.get_ref(i).ok().and_then(val_to_i64))
                .unwrap_or(now);

            let inserted = tx.execute(
                "INSERT INTO task_proofs (task_id, kind, value, created_at)
                 SELECT ?1, ?2, ?3, ?4
                 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)
                   AND NOT EXISTS (
                       SELECT 1 FROM task_proofs
                       WHERE task_id = ?1 AND kind = ?2 AND value = ?3
                   )",
                params![tid, kind, val, created_at],
            )?;
            report.proofs_imported += inserted;
        }
    }

    // 4. Parent/child dependency links
    for tbl in ["task_links", "card_links", "dependencies"] {
        if !tables.contains(tbl) {
            continue;
        }
        let cols = table_columns(src, tbl)?;
        let cols_lower: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
        let (Some(i_parent), Some(i_child)) = (
            find_col_idx(&cols_lower, &["parent_id", "depends_on_id", "blocker_id"]),
            find_col_idx(&cols_lower, &["child_id", "task_id", "card_id", "blocked_id"]),
        ) else {
            continue;
        };
        let mut stmt = src.prepare(&format!(
            "SELECT \"{}\", \"{}\" FROM \"{tbl}\"",
            cols[i_parent].replace('"', ""),
            cols[i_child].replace('"', "")
        ))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let (Some(pid), Some(cid)) = (
                val_to_string(row.get_ref(0)?).filter(|s| !s.trim().is_empty()),
                val_to_string(row.get_ref(1)?).filter(|s| !s.trim().is_empty()),
            ) else {
                continue;
            };
            if pid == cid {
                continue;
            }
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO task_links (parent_id, child_id)
                 SELECT ?1, ?2
                 WHERE EXISTS (SELECT 1 FROM tasks WHERE id = ?1)
                   AND EXISTS (SELECT 1 FROM tasks WHERE id = ?2)",
                params![pid, cid],
            )?;
            report.links_imported += inserted;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn open_temp_board() -> (TempDir, BoardStore) {
        let dir = TempDir::new().unwrap();
        let store = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();
        (dir, store)
    }

    #[test]
    fn create_idempotency_and_auto_status() {
        let (_dir, store) = open_temp_board();

        let p = store
            .create(CreateTaskInput {
                title: "Parent task".into(),
                priority: Some("high".into()),
                idempotency_key: Some("k-parent".into()),
                labels: vec!["from-owner".into()],
                ..Default::default()
            })
            .unwrap();
        assert!(p.id.starts_with("card-"));
        assert_eq!(p.status, "ready");
        assert_eq!(p.priority, "high");
        assert_eq!(p.labels, vec!["from-owner"]);

        // Duplicate idempotency_key returns existing card without creating a second one.
        let p_dup = store
            .create(CreateTaskInput {
                title: "Different title".into(),
                idempotency_key: Some("k-parent".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(p_dup.id, p.id);
        assert_eq!(p_dup.title, "Parent task");

        // Child with unfinished parent starts in `todo`.
        let c = store
            .create(CreateTaskInput {
                title: "Child task".into(),
                parent_ids: vec![p.id.clone()],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(c.status, "todo");
        assert_eq!(c.parent_ids, vec![p.id.clone()]);

        // Scheduled card starts in `scheduled`.
        let s = store
            .create(CreateTaskInput {
                title: "Future task".into(),
                scheduled_at: Some(unix_now() + 3600),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(s.status, "scheduled");
        assert!(s.scheduled_at.is_some());
    }

    #[test]
    fn claim_complete_proof_and_dependency_promotion() {
        let (_dir, store) = open_temp_board();

        let p = store
            .create(CreateTaskInput {
                id: Some("card-parent".into()),
                title: "Build artifact".into(),
                labels: vec!["require-proof".into()],
                ..Default::default()
            })
            .unwrap();
        let c = store
            .create(CreateTaskInput {
                id: Some("card-child".into()),
                title: "Deploy artifact".into(),
                parent_ids: vec![p.id.clone()],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(c.status, "todo");

        // Only parent is ready; child is blocked on parent.
        let ready = store.list_ready().unwrap();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].id, "card-parent");

        // Atomic CAS claim: first succeeds, second fails.
        assert!(store.claim("card-parent", "worker-1", 300).unwrap());
        assert!(!store.claim("card-parent", "worker-2", 300).unwrap());

        // Cannot complete `require-proof` card without proof.
        assert!(store.complete("card-parent", None, None, "worker-1").is_err());

        // Complete with proof promotes child `todo -> ready`.
        let done_p = store
            .complete(
                "card-parent",
                Some("https://example.com/builds/42"),
                Some("Built cleanly"),
                "worker-1",
            )
            .unwrap();
        assert_eq!(done_p.status, "done");
        assert_eq!(done_p.proofs, vec!["https://example.com/builds/42"]);

        let promoted_c = store.show("card-child").unwrap();
        assert_eq!(promoted_c.status, "ready");
        assert!(!store.is_owner_tree_complete("card-parent").unwrap());

        // Complete child -> entire tree is now done!
        store
            .complete("card-child", Some("deploy ok"), None, "worker-1")
            .unwrap();
        assert!(store.is_owner_tree_complete("card-child").unwrap());
        assert!(store.is_owner_tree_complete("card-parent").unwrap());
    }

    #[test]
    fn failures_blocks_reap_wake_and_quarantine() {
        let (_dir, store) = open_temp_board();

        // Failure retries -> blocked + needs-approval at max_retries=2
        let f = store
            .create(CreateTaskInput {
                id: Some("card-fail".into()),
                title: "Flaky job".into(),
                max_retries: Some(2),
                ..Default::default()
            })
            .unwrap();
        let f1 = store.record_failure(&f.id, "timeout 1").unwrap();
        assert_eq!(f1.status, "ready");
        let f2 = store.record_failure(&f.id, "timeout 2").unwrap();
        assert_eq!(f2.status, "blocked");
        assert!(f2.labels.contains(&"needs-approval".to_string()));

        // Answer unblocks card and records comment.
        let ans = store
            .answer(&f.id, "Increased timeout, retry now", "owner")
            .unwrap();
        assert_eq!(ans.status, "ready");
        assert!(!ans.labels.contains(&"needs-approval".to_string()));
        assert!(ans.comments.iter().any(|c| c.contains("Increased timeout")));

        // Repeated blocks escalate to triage on recurrence >= 2.
        let b1 = store.record_block(&f.id, "external", "waiting on api").unwrap();
        assert_eq!(b1.status, "blocked");
        let b2 = store.record_block(&f.id, "external", "still down").unwrap();
        assert_eq!(b2.status, "triage");
        let unb = store.unblock(&f.id, "owner").unwrap();
        assert_eq!(unb.status, "ready");

        // Lease reap with now_override.
        assert!(store.claim(&f.id, "tau:99", 60).unwrap());
        let reaped = store.reap_expired(Some(unix_now() + 120)).unwrap();
        assert_eq!(reaped, 1);
        assert_eq!(store.show(&f.id).unwrap().status, "ready");

        // Release by worker prefix.
        assert!(store.claim(&f.id, "tau:42", 600).unwrap());
        assert_eq!(store.release_for_worker("tau").unwrap(), 1);
        assert_eq!(store.show(&f.id).unwrap().status, "ready");

        // Quarantine untrusted card.
        store
            .quarantine(&f.id, "Untrusted external input", "needs-approval")
            .unwrap();
        let q = store.show(&f.id).unwrap();
        assert_eq!(q.status, "blocked");
        assert!(q.labels.contains(&"needs-approval".to_string()));

        // Wake due scheduled card.
        let past = unix_now() - 10;
        let sched = store.redate(&f.id, past, "owner").unwrap();
        assert_eq!(sched.status, "scheduled");
        assert_eq!(store.wake_due(10).unwrap(), 1);
        assert_eq!(store.show(&f.id).unwrap().status, "ready");

        let stats = store.stats().unwrap();
        assert_eq!(stats.total, 1);
        assert_eq!(stats.count("ready"), 1);
    }

    #[test]
    fn list_sorts_by_priority_then_deadline_nulls_last() {
        let (_dir, store) = open_temp_board();

        store
            .create(CreateTaskInput {
                id: Some("normal-none".into()),
                title: "Normal no deadline".into(),
                priority: Some("normal".into()),
                ..Default::default()
            })
            .unwrap();
        store
            .create(CreateTaskInput {
                id: Some("normal-late".into()),
                title: "Normal late".into(),
                priority: Some("normal".into()),
                deadline_at: Some(2000),
                ..Default::default()
            })
            .unwrap();
        store
            .create(CreateTaskInput {
                id: Some("normal-early".into()),
                title: "Normal early".into(),
                priority: Some("normal".into()),
                deadline_at: Some(1000),
                ..Default::default()
            })
            .unwrap();
        store
            .create(CreateTaskInput {
                id: Some("urgent-none".into()),
                title: "Urgent".into(),
                priority: Some("urgent".into()),
                ..Default::default()
            })
            .unwrap();

        let ids: Vec<String> = store
            .list_ready()
            .unwrap()
            .into_iter()
            .map(|c| c.id)
            .collect();
        assert_eq!(
            ids,
            vec!["urgent-none", "normal-early", "normal-late", "normal-none"]
        );
    }

    #[test]
    fn import_legacy_hermes_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let legacy_path = dir.path().join("kanban.db");
        let meta_path = dir.path().join("kanban_meta.sqlite");

        {
            let lconn = Connection::open(&legacy_path).unwrap();
            lconn
                .execute_batch(
                    "
                    CREATE TABLE tasks (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        body TEXT NOT NULL,
                        status TEXT NOT NULL,
                        assignee TEXT,
                        priority INTEGER,
                        priority_name TEXT,
                        created_by TEXT,
                        labels TEXT,
                        created_at INTEGER
                    );
                    CREATE TABLE comments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL,
                        author TEXT NOT NULL,
                        body TEXT NOT NULL,
                        created_at INTEGER NOT NULL
                    );
                    INSERT INTO tasks VALUES ('L-1', 'Legacy parent', 'Details here', 'done', 'worker', 1, 'high', 'owner', '[\"from-owner\"]', 1700000000);
                    INSERT INTO tasks VALUES ('L-2', 'Legacy child', 'Child notes', 'ready', 'worker', 0, NULL, 'untrusted:webhook', 'require-proof,ops', 1700000001);
                    INSERT INTO comments (task_id, author, body, created_at) VALUES ('L-1', 'owner', 'Ship it', 1700000005);
                    ",
                )
                .unwrap();

            let mconn = Connection::open(&meta_path).unwrap();
            mconn
                .execute_batch(
                    "
                    CREATE TABLE card_meta (
                        card_id TEXT PRIMARY KEY,
                        deadline_at INTEGER
                    );
                    CREATE TABLE task_links (
                        parent_id TEXT NOT NULL,
                        child_id TEXT NOT NULL
                    );
                    CREATE TABLE task_proofs (
                        task_id TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        value TEXT NOT NULL,
                        created_at INTEGER NOT NULL
                    );
                    INSERT INTO card_meta VALUES ('L-2', 1700099999);
                    INSERT INTO task_links VALUES ('L-1', 'L-2');
                    INSERT INTO task_proofs VALUES ('L-1', 'url', 'https://example.com/pr/1', 1700000010);
                    ",
                )
                .unwrap();
        }

        let store = BoardStore::open(&dir.path().join("native.sqlite")).unwrap();
        let r1 = store
            .import_legacy_hermes(&legacy_path, Some(&meta_path))
            .unwrap();
        assert_eq!(r1.tasks_imported, 2);
        assert_eq!(r1.tasks_skipped, 0);
        assert_eq!(r1.labels_imported, 3);
        assert_eq!(r1.comments_imported, 1);
        assert_eq!(r1.proofs_imported, 1);
        assert_eq!(r1.links_imported, 1);

        let l1 = store.show("L-1").unwrap();
        assert_eq!(l1.notes, "Details here");
        assert_eq!(l1.priority, "high");
        assert_eq!(l1.origin.as_deref(), Some("owner"));
        assert_eq!(l1.proofs, vec!["https://example.com/pr/1"]);
        assert_eq!(l1.child_ids, vec!["L-2"]);

        let l2 = store.show("L-2").unwrap();
        assert_eq!(l2.priority, "urgent");
        assert_eq!(l2.origin.as_deref(), Some("untrusted:webhook"));
        assert_eq!(l2.deadline_at, Some(1700099999));
        assert_eq!(l2.parent_ids, vec!["L-1"]);

        // Second run is 100% idempotent.
        let r2 = store
            .import_legacy_hermes(&legacy_path, Some(&meta_path))
            .unwrap();
        assert_eq!(r2.tasks_imported, 0);
        assert_eq!(r2.tasks_skipped, 2);
        assert_eq!(r2.labels_imported, 0);
        assert_eq!(r2.comments_imported, 0);
        assert_eq!(r2.proofs_imported, 0);
        assert_eq!(r2.links_imported, 0);
    }

    #[test]
    fn verify_claim_lease_enforces_worker_status_and_expiry() {
        let dir = tempfile::tempdir().unwrap();
        let store = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();
        let card = store
            .create(CreateTaskInput {
                title: "Lease check task".into(),
                status: Some("ready".into()),
                ..Default::default()
            })
            .unwrap();

        // Unclaimed card -> false
        assert!(!store.verify_claim_lease(&card.id, "worker-a").unwrap());

        // Claimed by worker-a with 60s lease -> true for worker-a, false for worker-b
        assert!(store.claim(&card.id, "worker-a", 60).unwrap());
        assert!(store.verify_claim_lease(&card.id, "worker-a").unwrap());
        assert!(!store.verify_claim_lease(&card.id, "worker-b").unwrap());

        // Expire lease in DB -> false even for worker-a
        {
            let conn = rusqlite::Connection::open(dir.path().join("board.sqlite")).unwrap();
            conn.execute(
                "UPDATE tasks SET claim_expires_at = 1 WHERE id = ?1",
                params![card.id],
            )
            .unwrap();
        }
        assert!(!store.verify_claim_lease(&card.id, "worker-a").unwrap());
    }

    #[test]
    fn v0_6_8_board_upgrade_migrates_created_by_actor_and_passes_probe() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("board.sqlite");
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.pragma_update(None, "journal_mode", "WAL").unwrap();
            conn.execute_batch(
                "
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'todo',
                    assignee TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    origin TEXT,
                    idempotency_key TEXT UNIQUE,
                    scheduled_at INTEGER,
                    deadline_at INTEGER,
                    claim_worker TEXT,
                    claim_expires_at INTEGER,
                    block_kind TEXT,
                    block_recurrences INTEGER NOT NULL DEFAULT 0,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    created_by_card_id TEXT,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    completed_at INTEGER,
                    verify_cmd TEXT,
                    approved_at INTEGER,
                    approved_by TEXT
                );
                CREATE TABLE task_labels (
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    PRIMARY KEY (task_id, label)
                );
                CREATE TABLE task_comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    author TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE task_links (
                    parent_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    child_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    PRIMARY KEY (parent_id, child_id)
                );
                CREATE TABLE task_proofs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE task_subscriptions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    profile_name TEXT NOT NULL,
                    chat_id INTEGER NOT NULL,
                    thread_id INTEGER,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE board_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                PRAGMA user_version = 3;
                ",
            )
            .unwrap();
        }

        // Before migration, probe catches missing `created_by_actor`.
        {
            let ro = rusqlite::Connection::open_with_flags(
                &db_path,
                OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            assert!(probe_board_sqlite_schema(&ro).is_err());
        }

        let store = BoardStore::open(&db_path).unwrap();
        let card = store
            .create(CreateTaskInput {
                title: "Post-upgrade board card".into(),
                actor: Some("owner".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(card.created_by.as_deref(), Some("owner"));
        drop(store);

        let ro = rusqlite::Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        probe_board_sqlite_schema(&ro).unwrap();
    }

    #[test]
    fn list_with_limit_bounds_output_preserving_priority_and_filters() {
        let tmp = tempfile::tempdir().unwrap();
        let store = BoardStore::open(&tmp.path().join("board.sqlite")).unwrap();

        let low = store
            .create(CreateTaskInput {
                title: "Low bug".into(),
                status: Some("ready".into()),
                priority: Some("low".into()),
                labels: vec!["bug".into()],
                ..Default::default()
            })
            .unwrap();
        let urgent = store
            .create(CreateTaskInput {
                title: "Urgent bug".into(),
                status: Some("ready".into()),
                priority: Some("urgent".into()),
                labels: vec!["bug".into()],
                ..Default::default()
            })
            .unwrap();
        let high = store
            .create(CreateTaskInput {
                title: "High bug".into(),
                status: Some("ready".into()),
                priority: Some("high".into()),
                labels: vec!["bug".into()],
                ..Default::default()
            })
            .unwrap();
        let _other = store
            .create(CreateTaskInput {
                title: "Other ux".into(),
                status: Some("todo".into()),
                priority: Some("urgent".into()),
                labels: vec!["ux".into()],
                ..Default::default()
            })
            .unwrap();

        let all = store.list(None, None, None).unwrap();
        assert_eq!(all.len(), 4);

        let top2 = store
            .list_with_limit(Some("ready"), None, Some("bug"), Some(2))
            .unwrap();
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].id, urgent.id);
        assert_eq!(top2[1].id, high.id);

        let none_lim = store
            .list_with_limit(Some("ready"), None, Some("bug"), None)
            .unwrap();
        assert_eq!(none_lim.len(), 3);
        assert_eq!(none_lim[2].id, low.id);

        let zero_lim = store
            .list_with_limit(Some("ready"), None, Some("bug"), Some(0))
            .unwrap();
        assert!(zero_lim.is_empty());

        let big_lim = store
            .list_with_limit(Some("ready"), None, Some("bug"), Some(100))
            .unwrap();
        assert_eq!(big_lim.len(), 3);

        // `board list --json` / `show --json` include `created_at` and `updated_at` timestamps.
        for card in &big_lim {
            assert!(card.created_at.is_some_and(|ts| ts > 0));
            assert!(card.updated_at.is_some_and(|ts| ts > 0));
            let val = serde_json::to_value(card).unwrap();
            assert!(val["created_at"].as_i64().is_some_and(|ts| ts > 0));
            assert!(val["updated_at"].as_i64().is_some_and(|ts| ts > 0));
        }
    }
}
