//! Crash-proof unified Telegram delivery outbox (`outbound_deliveries`, schema v8).
//!
//! Absorbs interactive final replies, quiet-hours deferred notifications (preserving `thread_id`),
//! synthetic turn replies, and direct job completion / fallback deliveries into one durable SQLite
//! state machine:
//! `pending -> attempting -> delivered | pending (retry backoff) | failed (permanent/exhausted)`.
//!
//! Crucially, `delivered_at` is set **only** after Telegram acknowledges the send; any row left
//! in `attempting` across a crash is reset to `pending` on startup and replayed automatically.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::db::{unix_now, Db, OutboundDeliveryRow};
use crate::session::ProfileRunner;
use crate::telegram::TelegramClient;

/// Default maximum delivery attempts before marking an outbox row permanently `failed`.
pub const OUTBOX_MAX_ATTEMPTS: u32 = 5;

/// Poll interval for the background outbox replay / quiet-hours delivery loop.
pub const OUTBOX_POLL_INTERVAL_SECS: u64 = 10;

/// Marker stored in `last_error` when a crash-interrupted `attempting` row is recovered on boot.
pub const RECOVERED_AFTER_RESTART_MARKER: &str = "recovered_after_restart";

/// Input request for enqueuing (and optionally immediately sending) a Telegram message.
#[derive(Debug, Clone)]
pub struct OutboxEnqueueRequest {
    pub profile_name: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub reply_to: Option<i64>,
    pub edit_message_id: Option<i64>,
    pub kind: String,
    pub text: String,
    /// Earliest Unix timestamp to deliver (set to `unix_now()` for immediate, or quiet-hours end).
    pub deliver_after: i64,
    pub max_attempts: u32,
}

impl OutboxEnqueueRequest {
    pub fn immediate(
        profile_name: impl Into<String>,
        chat_id: i64,
        thread_id: Option<i64>,
        kind: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            profile_name: profile_name.into(),
            chat_id,
            thread_id,
            reply_to: None,
            edit_message_id: None,
            kind: kind.into(),
            text: text.into(),
            deliver_after: unix_now(),
            max_attempts: OUTBOX_MAX_ATTEMPTS,
        }
    }

    pub fn with_reply_and_edit(
        mut self,
        reply_to: Option<i64>,
        edit_message_id: Option<i64>,
    ) -> Self {
        self.reply_to = reply_to;
        self.edit_message_id = edit_message_id;
        self
    }

    pub fn deferred(
        profile_name: impl Into<String>,
        chat_id: i64,
        thread_id: Option<i64>,
        text: impl Into<String>,
        deliver_after: i64,
    ) -> Self {
        Self {
            profile_name: profile_name.into(),
            chat_id,
            thread_id,
            reply_to: None,
            edit_message_id: None,
            kind: "deferred".to_string(),
            text: text.into(),
            deliver_after,
            max_attempts: OUTBOX_MAX_ATTEMPTS,
        }
    }
}

/// Result of attempting immediate delivery or enqueuing into the durable outbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutboxDeliveryOutcome {
    Delivered { id: String },
    Deferred { id: String },
    QueuedForRetry { id: String, error: String },
    FailedPermanent { id: String, error: String },
}

impl OutboxDeliveryOutcome {
    pub fn is_delivered(&self) -> bool {
        matches!(self, Self::Delivered { .. })
    }

    /// True if delivered now OR safely persisted for future/retry delivery (i.e. not lost).
    pub fn is_delivered_or_queued(&self) -> bool {
        matches!(
            self,
            Self::Delivered { .. } | Self::Deferred { .. } | Self::QueuedForRetry { .. }
        )
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OutboxTickStats {
    pub claimed: usize,
    pub delivered: usize,
    pub retried: usize,
    pub failed: usize,
}

/// Retry backoff delay in seconds based on 1-based attempt count (30s -> 120s -> 300s -> 600s).
pub fn outbox_retry_delay_secs(attempts: u32) -> i64 {
    match attempts {
        0 | 1 => 30,
        2 => 120,
        3 => 300,
        _ => 600,
    }
}

/// Detect permanent Telegram delivery failures (dead chat, blocked bot, deactivated user) that
/// should be suppressed immediately instead of retrying until max attempts.
pub fn is_dead_target_telegram_error(err_msg: &str) -> bool {
    let lower = err_msg.to_ascii_lowercase();
    lower.contains("(code some(403))")
        || lower.contains("bot was blocked")
        || lower.contains("user is deactivated")
        || lower.contains("bot was kicked")
        || lower.contains("chat not found")
        || lower.contains("chat_write_forbidden")
        || lower.contains("have no rights to send")
        || lower.contains("group chat was upgraded")
}

/// Format payload text for outbox replay: if this delivery was recovered after a daemon crash
/// mid-attempt, prepend a subtle `♻️ ` marker so the recipient knows a prior partial/duplicate
/// delivery may have occurred before restart.
pub fn format_outbox_replay_text(row: &OutboundDeliveryRow) -> String {
    if row.last_error.as_deref() == Some(RECOVERED_AFTER_RESTART_MARKER)
        && !row.text.starts_with("♻️ ")
    {
        format!("♻️ {}", row.text)
    } else {
        row.text.clone()
    }
}

/// Persist an outbound message into `outbound_deliveries` first, then attempt immediate delivery
/// when `deliver_after <= now` and a `TelegramClient` is provided.
///
/// Never marks `delivered_at` until Telegram returns `Ok(_)`.
pub async fn deliver_or_enqueue(
    db: &Db,
    tg: Option<&TelegramClient>,
    req: OutboxEnqueueRequest,
) -> Result<OutboxDeliveryOutcome> {
    let now = unix_now();
    let id = format!("out-{}", uuid::Uuid::new_v4().simple());
    let row = OutboundDeliveryRow {
        id: id.clone(),
        profile_name: req.profile_name,
        chat_id: req.chat_id,
        thread_id: req.thread_id,
        reply_to: req.reply_to,
        edit_message_id: req.edit_message_id,
        kind: req.kind,
        text: req.text,
        status: "pending".to_string(),
        attempts: 0,
        max_attempts: req.max_attempts.max(1),
        deliver_after: req.deliver_after,
        next_retry_at: req.deliver_after,
        created_at: now,
        delivered_at: None,
        last_error: None,
    };

    db.enqueue_outbound_delivery(row).await?;

    if req.deliver_after > now {
        return Ok(OutboxDeliveryOutcome::Deferred { id });
    }

    let Some(tg_client) = tg else {
        return Ok(OutboxDeliveryOutcome::QueuedForRetry {
            id,
            error: "telegram client unavailable".to_string(),
        });
    };

    let Some(claimed) = db.claim_outbound_delivery_by_id(id.clone()).await? else {
        return Ok(OutboxDeliveryOutcome::Deferred { id });
    };

    Ok(attempt_claimed_delivery(db, tg_client, &claimed, unix_now()).await)
}

async fn attempt_claimed_delivery(
    db: &Db,
    tg: &TelegramClient,
    row: &OutboundDeliveryRow,
    now: i64,
) -> OutboxDeliveryOutcome {
    let send_text = format_outbox_replay_text(row);
    match tg
        .send_long_message_in_thread(
            row.chat_id,
            &send_text,
            row.edit_message_id,
            row.reply_to,
            row.thread_id,
        )
        .await
    {
        Ok(()) => {
            if let Err(err) = db.mark_outbound_delivered(row.id.clone(), unix_now()).await {
                warn!(
                    outbox_id = %row.id,
                    profile = %row.profile_name,
                    error = %err,
                    "failed to mark outbox delivery as delivered"
                );
            }
            OutboxDeliveryOutcome::Delivered { id: row.id.clone() }
        }
        Err(err) => {
            let err_str = err.to_string();
            let permanent =
                is_dead_target_telegram_error(&err_str) || row.attempts >= row.max_attempts;
            if permanent {
                warn!(
                    outbox_id = %row.id,
                    profile = %row.profile_name,
                    chat_id = row.chat_id,
                    attempts = row.attempts,
                    error = %err_str,
                    "outbox delivery permanently failed; suppressing further retries"
                );
                let _ = db
                    .mark_outbound_retry_or_failed(
                        row.id.clone(),
                        "failed".to_string(),
                        now,
                        err_str.clone(),
                        true,
                    )
                    .await;
                OutboxDeliveryOutcome::FailedPermanent {
                    id: row.id.clone(),
                    error: err_str,
                }
            } else {
                let delay = outbox_retry_delay_secs(row.attempts);
                let next_retry = now + delay;
                warn!(
                    outbox_id = %row.id,
                    profile = %row.profile_name,
                    chat_id = row.chat_id,
                    attempts = row.attempts,
                    retry_in_secs = delay,
                    error = %err_str,
                    "outbox delivery failed transiently; scheduled for background retry"
                );
                // Clear `edit_message_id` on retry so a deleted/stale placeholder never blocks resend.
                let _ = db
                    .mark_outbound_retry_or_failed(
                        row.id.clone(),
                        "pending".to_string(),
                        next_retry,
                        err_str.clone(),
                        true,
                    )
                    .await;
                OutboxDeliveryOutcome::QueuedForRetry {
                    id: row.id.clone(),
                    error: err_str,
                }
            }
        }
    }
}

/// Process one batch of due pending rows in `outbound_deliveries`.
pub async fn process_due_outbox_batch(
    db: &Db,
    runners: &HashMap<String, Arc<ProfileRunner>>,
    now: i64,
) -> OutboxTickStats {
    let mut stats = OutboxTickStats::default();
    let rows = match db.claim_due_outbound_deliveries(now, 32).await {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %err, "failed claiming due outbox deliveries");
            return stats;
        }
    };
    stats.claimed = rows.len();

    for row in rows {
        let maybe_tg = runners.get(&row.profile_name).and_then(|r| r.tg.as_ref());
        let Some(tg) = maybe_tg else {
            let err_msg = format!(
                "profile '{}' has no active Telegram client",
                row.profile_name
            );
            let exhausted = row.attempts >= row.max_attempts;
            let next_status = if exhausted { "failed" } else { "pending" };
            let next_retry = now + outbox_retry_delay_secs(row.attempts);
            let _ = db
                .mark_outbound_retry_or_failed(
                    row.id.clone(),
                    next_status.to_string(),
                    next_retry,
                    err_msg,
                    true,
                )
                .await;
            if exhausted {
                stats.failed += 1;
            } else {
                stats.retried += 1;
            }
            continue;
        };

        match attempt_claimed_delivery(db, tg, &row, now).await {
            OutboxDeliveryOutcome::Delivered { .. } => stats.delivered += 1,
            OutboxDeliveryOutcome::QueuedForRetry { .. }
            | OutboxDeliveryOutcome::Deferred { .. } => stats.retried += 1,
            OutboxDeliveryOutcome::FailedPermanent { .. } => stats.failed += 1,
        }
    }

    stats
}

/// Background outbox delivery & startup crash-recovery loop.
/// Replaces the legacy `deferred_notifications` loop.
pub async fn run_outbox_loop(
    db: Db,
    runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    match db
        .reset_stale_attempting_deliveries_on_startup(unix_now())
        .await
    {
        Ok(recovered) if recovered > 0 => {
            info!(
                recovered,
                "recovered crash-interrupted outbound deliveries on startup"
            );
        }
        Ok(_) => {}
        Err(err) => {
            warn!(error = %err, "failed to recover stale attempting outbox deliveries on startup");
        }
    }

    // Immediate boot replay pass so crash-recovered or overdue messages go out promptly.
    let boot_stats = process_due_outbox_batch(&db, &runners, unix_now()).await;
    if boot_stats.claimed > 0 {
        info!(
            claimed = boot_stats.claimed,
            delivered = boot_stats.delivered,
            retried = boot_stats.retried,
            failed = boot_stats.failed,
            "processed startup outbox replay batch"
        );
    }

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => break,
            _ = tokio::time::sleep(Duration::from_secs(OUTBOX_POLL_INTERVAL_SECS)) => {
                let stats = process_due_outbox_batch(&db, &runners, unix_now()).await;
                if stats.claimed > 0 {
                    info!(
                        claimed = stats.claimed,
                        delivered = stats.delivered,
                        retried = stats.retried,
                        failed = stats.failed,
                        "processed outbox delivery batch"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use axum::{routing::post, Json, Router};
    use serde_json::{json, Value};

    async fn spawn_mock_tg_server(
        mode: Arc<tokio::sync::Mutex<String>>,
        captured: Arc<tokio::sync::Mutex<Vec<Value>>>,
        call_count: Arc<AtomicUsize>,
    ) -> String {
        let app = Router::new().route(
            "/botTESTTOKEN/sendMessage",
            post({
                let mode = Arc::clone(&mode);
                let captured = Arc::clone(&captured);
                let call_count = Arc::clone(&call_count);
                move |Json(body): Json<Value>| {
                    let mode = Arc::clone(&mode);
                    let captured = Arc::clone(&captured);
                    let call_count = Arc::clone(&call_count);
                    async move {
                        call_count.fetch_add(1, Ordering::SeqCst);
                        captured.lock().await.push(body);
                        let m = mode.lock().await.clone();
                        match m.as_str() {
                            "ok" => Json(json!({
                                "ok": true,
                                "result": {
                                    "message_id": 42,
                                    "chat": { "id": 1001, "type": "private" }
                                }
                            })),
                            "transient_500" => Json(json!({
                                "ok": false,
                                "error_code": 500,
                                "description": "Internal Server Error"
                            })),
                            "dead_403" => Json(json!({
                                "ok": false,
                                "error_code": 403,
                                "description": "Forbidden: bot was blocked by the user"
                            })),
                            _ => Json(json!({ "ok": false, "error_code": 502, "description": "Bad Gateway" })),
                        }
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[test]
    fn dead_target_error_classifier_and_backoff_ladder() {
        assert!(is_dead_target_telegram_error(
            "Telegram API error on sendMessage (code Some(403)): Forbidden: bot was blocked by the user"
        ));
        assert!(is_dead_target_telegram_error(
            "Telegram API error on sendMessage (code Some(400)): Bad Request: chat not found"
        ));
        assert!(!is_dead_target_telegram_error(
            "Telegram HTTP error on sendMessage: connection reset"
        ));
        assert!(!is_dead_target_telegram_error(
            "Telegram API error on sendMessage (code Some(502)): Bad Gateway"
        ));

        assert_eq!(outbox_retry_delay_secs(1), 30);
        assert_eq!(outbox_retry_delay_secs(2), 120);
        assert_eq!(outbox_retry_delay_secs(3), 300);
        assert_eq!(outbox_retry_delay_secs(4), 600);
    }

    #[tokio::test]
    async fn outbox_never_marks_delivered_before_telegram_succeeds_and_preserves_thread_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();

        let mode = Arc::new(tokio::sync::Mutex::new("transient_500".to_string()));
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let base_url =
            spawn_mock_tg_server(Arc::clone(&mode), Arc::clone(&captured), Arc::clone(&calls))
                .await;
        let tg = TelegramClient::with_base_url("bot1".into(), "TESTTOKEN".into(), base_url).unwrap();

        // 1. Transient failure must leave delivered_at = NULL and status = 'pending' for retry
        let outcome = deliver_or_enqueue(
            &db,
            Some(&tg),
            OutboxEnqueueRequest::immediate("main", 1001, Some(77), "interactive", "Hello topic!"),
        )
        .await
        .unwrap();
        assert!(matches!(outcome, OutboxDeliveryOutcome::QueuedForRetry { .. }));

        let rows = db.list_outbound_deliveries(None, 10).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].status, "pending");
        assert_eq!(rows[0].delivered_at, None);
        assert_eq!(rows[0].attempts, 1);
        assert_eq!(rows[0].thread_id, Some(77));

        // 2. Once Telegram recovers and retry window passes, claiming & delivering marks delivered_at
        *mode.lock().await = "ok".to_string();
        let due = db
            .claim_due_outbound_deliveries(rows[0].next_retry_at + 1, 10)
            .await
            .unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].status, "attempting");
        assert_eq!(due[0].delivered_at, None, "claim must NEVER prematurely set delivered_at");

        let retry_outcome = attempt_claimed_delivery(&db, &tg, &due[0], unix_now()).await;
        assert!(retry_outcome.is_delivered());

        let after = db.list_outbound_deliveries(None, 10).await.unwrap();
        assert_eq!(after[0].status, "delivered");
        assert!(after[0].delivered_at.is_some());

        // Verify thread_id was preserved in the Telegram API payload
        let sent = captured.lock().await;
        assert_eq!(sent.last().unwrap()["message_thread_id"], json!(77));
    }

    #[tokio::test]
    async fn outbox_dead_target_suppresses_retries_and_startup_recovers_stale_attempting() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();

        let mode = Arc::new(tokio::sync::Mutex::new("dead_403".to_string()));
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let base_url =
            spawn_mock_tg_server(Arc::clone(&mode), Arc::clone(&captured), Arc::clone(&calls))
                .await;
        let tg = TelegramClient::with_base_url("bot1".into(), "TESTTOKEN".into(), base_url).unwrap();

        // 403 dead target immediately marks row permanently `failed`
        let outcome = deliver_or_enqueue(
            &db,
            Some(&tg),
            OutboxEnqueueRequest::immediate("main", 1001, None, "notification", "Ping"),
        )
        .await
        .unwrap();
        assert!(matches!(
            outcome,
            OutboxDeliveryOutcome::FailedPermanent { .. }
        ));
        let rows = db.list_outbound_deliveries(Some("failed".into()), 10).await.unwrap();
        assert_eq!(rows.len(), 1);

        // Simulate a crash leaving an in-flight `attempting` row
        let crash_row = OutboundDeliveryRow {
            id: "out-crash-1".into(),
            profile_name: "main".into(),
            chat_id: 1001,
            thread_id: Some(55),
            reply_to: None,
            edit_message_id: Some(999),
            kind: "interactive".into(),
            text: "Important reply before crash".into(),
            status: "attempting".into(),
            attempts: 1,
            max_attempts: 5,
            deliver_after: 1,
            next_retry_at: 1,
            created_at: 1,
            delivered_at: None,
            last_error: None,
        };
        db.enqueue_outbound_delivery(crash_row).await.unwrap();

        let recovered = db
            .reset_stale_attempting_deliveries_on_startup(unix_now())
            .await
            .unwrap();
        assert_eq!(recovered, 1);

        let due = db.claim_due_outbound_deliveries(unix_now(), 10).await.unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].id, "out-crash-1");
        assert_eq!(due[0].edit_message_id, None, "stale placeholder cleared on recovery");
        assert_eq!(
            format_outbox_replay_text(&due[0]),
            "♻️ Important reply before crash"
        );
    }

    #[tokio::test]
    async fn schema_v7_to_v8_migrates_undelivered_deferred_notifications() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("legacy_v7.sqlite");

        // Seed a v7 database manually with one undelivered and one already-delivered deferred notification
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE deferred_notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_name TEXT NOT NULL,
                    chat_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    deliver_after INTEGER NOT NULL,
                    delivered_at INTEGER
                );
                INSERT INTO deferred_notifications (profile_name, chat_id, text, deliver_after, delivered_at)
                VALUES ('main', 12345, 'Wake up reminder', 1700000000, NULL);
                INSERT INTO deferred_notifications (profile_name, chat_id, text, deliver_after, delivered_at)
                VALUES ('main', 12345, 'Already sent', 1699999000, 1699999005);
                PRAGMA user_version = 7;
                ",
            )
            .unwrap();
        }

        // Opening via Db::open triggers v7 -> v8 migration
        let db = Db::open(&db_path).unwrap();
        let rows = db.list_outbound_deliveries(None, 10).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].profile_name, "main");
        assert_eq!(rows[0].chat_id, 12345);
        assert_eq!(rows[0].text, "Wake up reminder");
        assert_eq!(rows[0].kind, "deferred");
        assert_eq!(rows[0].status, "pending");
        assert_eq!(rows[0].delivered_at, None);
    }
}
