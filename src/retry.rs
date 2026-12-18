//! Unified transient-error classifier, 1-line user-friendly error glosses, and retry ladder.
//!
//! Shared across:
//! - Interactive Telegram turns (outage countdown ladder `[15, 30, 60, 60]s`, honors `Retry-After`
//!   <= 120s, `/cancel`-abortable, warm-session `"continue"` when `tool_seen`).
//! - Kanban background workers (in-place transient retry `[15, 45, 90]s` gated by claim-lease
//!   verification before every retry).
//! - Worker & interactive empty-output-after-tools warm-session summary nudges.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::sync::{watch, Notify};

/// Default interactive outage retry delays (seconds).
pub const INTERACTIVE_RETRY_DELAYS_SECS: &[u64] = &[15, 30, 60, 60];

/// Default Kanban in-place retry delays (seconds).
pub const KANBAN_RETRY_DELAYS_SECS: &[u64] = &[15, 45, 90];

/// Maximum `Retry-After` duration (seconds) honored by the retry ladder.
pub const MAX_HONORED_RETRY_AFTER_SECS: u64 = 120;

/// Coarse failure classification driving retryability and user-facing error glosses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryErrorKind {
    RateLimited,
    ServerOverloaded,
    NetworkTransient,
    AuthOrConfig,
    Permanent,
}

impl RetryErrorKind {
    pub fn is_transient(self) -> bool {
        matches!(
            self,
            Self::RateLimited | Self::ServerOverloaded | Self::NetworkTransient
        )
    }
}

/// Classify a vendor CLI / ACP / HTTP error message into a coarse retry category.
pub fn classify_error(raw: &str) -> RetryErrorKind {
    let lower = raw.to_ascii_lowercase();

    // Auth / credential errors are never transient.
    if lower.contains("401")
        || lower.contains("403")
        || lower.contains("unauthorized")
        || lower.contains("invalid api key")
        || lower.contains("authentication failed")
        || lower.contains("not authenticated")
        || lower.contains("login required")
        || lower.contains("token expired")
        || lower.contains("permission denied")
    {
        return RetryErrorKind::AuthOrConfig;
    }

    if lower.contains("429")
        || lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("too many requests")
        || lower.contains("quota")
        || lower.contains("resource_exhausted")
        || lower.contains("capacity exhausted")
    {
        return RetryErrorKind::RateLimited;
    }

    if lower.contains("500")
        || lower.contains("502")
        || lower.contains("503")
        || lower.contains("504")
        || lower.contains("529")
        || lower.contains("overloaded")
        || lower.contains("bad gateway")
        || lower.contains("service unavailable")
        || lower.contains("gateway timeout")
        || lower.contains("upstream timeout")
        || lower.contains("internal server error")
        || lower.contains("temporarily unavailable")
    {
        return RetryErrorKind::ServerOverloaded;
    }

    if lower.contains("connection reset")
        || lower.contains("connection refused")
        || lower.contains("broken pipe")
        || lower.contains("unexpected eof")
        || lower.contains("econnreset")
        || lower.contains("etimedout")
        || lower.contains("socket hang up")
        || lower.contains("tls handshake")
        || lower.contains("dns error")
        || lower.contains("temporary failure in name resolution")
        || lower.contains("network is unreachable")
        || lower.contains("stream closed unexpectedly")
        || lower.contains("timed out")
        || lower.contains("timeout contacting")
    {
        return RetryErrorKind::NetworkTransient;
    }

    RetryErrorKind::Permanent
}

/// Convenience helper: `true` if `raw` looks like a transient outage worth retrying.
pub fn is_transient_error(raw: &str) -> bool {
    classify_error(raw).is_transient()
}

/// Best-effort extraction of a `Retry-After` / `"retry in Ns"` hint from an error string,
/// clamped to `1..=MAX_HONORED_RETRY_AFTER_SECS`.
pub fn extract_retry_after_secs(raw: &str) -> Option<u64> {
    let lower = raw.to_ascii_lowercase();
    for marker in [
        "retry-after:",
        "retry-after=",
        "retry_after:",
        "retry_after=",
        "retry after ",
        "retry in ",
        "try again in ",
    ] {
        if let Some(pos) = lower.find(marker) {
            let tail = lower[pos + marker.len()..].trim_start();
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u64>() {
                if n > 0 {
                    // Handle optional unit suffix (`m` / `min` -> minutes)
                    let rest = tail[digits.len()..].trim_start();
                    let secs = if rest.starts_with("min") || rest.starts_with('m') && !rest.starts_with("ms") {
                        n.saturating_mul(60)
                    } else {
                        n
                    };
                    return Some(secs.clamp(1, MAX_HONORED_RETRY_AFTER_SECS));
                }
            }
        }
    }
    None
}

/// Produce a concise, single-line user-friendly error gloss for Telegram (zero stack traces or raw
/// JSON dumps, max ~180 chars).
pub fn gloss_vendor_error(backend_id: &str, raw_error: &str) -> String {
    match classify_error(raw_error) {
        RetryErrorKind::RateLimited => format!(
            "⚠️ `{backend_id}` is rate-limited / out of quota right now — try again shortly or switch via /model."
        ),
        RetryErrorKind::ServerOverloaded => format!(
            "⚠️ `{backend_id}` is temporarily overloaded (upstream 5xx) — try again in a moment."
        ),
        RetryErrorKind::NetworkTransient => format!(
            "⚠️ `{backend_id}` hit a temporary network interruption — please retry."
        ),
        RetryErrorKind::AuthOrConfig => format!(
            "⚠️ `{backend_id}` authentication failed — check credentials or re-login."
        ),
        RetryErrorKind::Permanent => {
            let summary = compact_single_line_summary(raw_error, 120);
            format!("⚠️ `{backend_id}` error: {summary}")
        }
    }
}

fn compact_single_line_summary(raw: &str, max_chars: usize) -> String {
    // Take first non-empty line, collapse whitespace, strip backticks that could break Markdown.
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("unknown error");
    let collapsed: String = first_line
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('`', "'");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut s: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

/// G1-compliant user-voice warm-session prompt used after a transient outage when tool activity
/// had already begun, so the agent inspects state and continues instead of repeating side effects.
pub fn build_transient_continue_prompt() -> String {
    "The previous connection was interrupted by a transient backend outage after tool activity began. Please inspect current state and continue from where you left off without duplicating completed side effects."
        .to_string()
}

/// G1-compliant user-voice 1-shot warm-session nudge when a worker or turn completes tool calls
/// (`tool_calls > 0`) without emitting any final text response.
pub fn build_empty_after_tools_nudge(tool_calls: u32) -> String {
    format!(
        "Your previous turn finished after {tool_calls} tool call(s) without outputting a final text summary. Please provide a concise final report of what was completed, verified, or blocked."
    )
}

/// Reusable backoff retry ladder supporting interactive outage countdowns and Kanban in-place retries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryLadder {
    delays_ms: Vec<u64>,
    max_retry_after_secs: u64,
}

impl RetryLadder {
    pub fn interactive() -> Self {
        Self::from_secs(INTERACTIVE_RETRY_DELAYS_SECS, MAX_HONORED_RETRY_AFTER_SECS)
    }

    pub fn kanban() -> Self {
        Self::from_secs(KANBAN_RETRY_DELAYS_SECS, MAX_HONORED_RETRY_AFTER_SECS)
    }

    pub fn from_secs(secs: &[u64], max_retry_after_secs: u64) -> Self {
        Self {
            delays_ms: secs.iter().map(|s| s.saturating_mul(1_000)).collect(),
            max_retry_after_secs,
        }
    }

    pub fn from_millis(delays_ms: Vec<u64>, max_retry_after_secs: u64) -> Self {
        Self {
            delays_ms,
            max_retry_after_secs,
        }
    }

    pub fn max_attempts(&self) -> usize {
        self.delays_ms.len()
    }

    /// Compute the backoff delay for 0-based `attempt_idx`, honoring an optional `Retry-After`
    /// hint up to `max_retry_after_secs`. Returns `None` once the ladder is exhausted.
    pub fn delay_for_attempt(
        &self,
        attempt_idx: usize,
        retry_after_secs: Option<u64>,
    ) -> Option<Duration> {
        let base_ms = *self.delays_ms.get(attempt_idx)?;
        if let Some(ra) = retry_after_secs {
            if ra > 0 && self.max_retry_after_secs > 0 {
                let capped = ra.min(self.max_retry_after_secs);
                return Some(Duration::from_secs(capped));
            }
        }
        Some(Duration::from_millis(base_ms))
    }
}

/// Sleep for `delay`, aborting immediately if `interrupt_flag` becomes true or `shutdown_rx` fires.
/// Returns `true` if the full delay elapsed (caller should proceed with retry), or `false` if
/// cancelled/interrupted.
pub async fn sleep_with_cancel(
    delay: Duration,
    interrupt_flag: Option<&AtomicBool>,
    interrupt_notify: Option<&Notify>,
    mut shutdown_rx: Option<watch::Receiver<bool>>,
) -> bool {
    if delay.is_zero() {
        return !interrupt_flag.is_some_and(|f| f.load(Ordering::SeqCst));
    }
    if interrupt_flag.is_some_and(|f| f.load(Ordering::SeqCst)) {
        return false;
    }

    let sleep_fut = tokio::time::sleep(delay);
    tokio::pin!(sleep_fut);

    let wait_interrupt = async {
        match (interrupt_flag, interrupt_notify) {
            (Some(flag), Some(notify)) => loop {
                let fut = notify.notified();
                tokio::pin!(fut);
                fut.as_mut().enable();
                if flag.load(Ordering::SeqCst) {
                    return;
                }
                fut.await;
            },
            _ => std::future::pending::<()>().await,
        }
    };

    let wait_shutdown = async {
        match shutdown_rx.as_mut() {
            Some(rx) => {
                if *rx.borrow() {
                    return;
                }
                let _ = rx.changed().await;
            }
            None => std::future::pending::<()>().await,
        }
    };

    tokio::select! {
        _ = &mut sleep_fut => !interrupt_flag.is_some_and(|f| f.load(Ordering::SeqCst)),
        _ = wait_interrupt => false,
        _ = wait_shutdown => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_transient_vs_permanent_errors_and_extracts_retry_after() {
        assert_eq!(
            classify_error("HTTP 429 Too Many Requests: quota exhausted"),
            RetryErrorKind::RateLimited
        );
        assert_eq!(
            classify_error("upstream 503 Service Unavailable"),
            RetryErrorKind::ServerOverloaded
        );
        assert_eq!(
            classify_error("TCP connection reset by peer"),
            RetryErrorKind::NetworkTransient
        );
        assert_eq!(
            classify_error("HTTP 401 Unauthorized: invalid API key"),
            RetryErrorKind::AuthOrConfig
        );
        assert_eq!(
            classify_error("JSON schema validation failed on field foo"),
            RetryErrorKind::Permanent
        );

        assert!(is_transient_error("502 Bad Gateway"));
        assert!(!is_transient_error("401 Unauthorized"));
        assert!(!is_transient_error("invalid argument"));

        assert_eq!(extract_retry_after_secs("HTTP 429 Retry-After: 45"), Some(45));
        assert_eq!(
            extract_retry_after_secs("Overloaded, try again in 300s"),
            Some(MAX_HONORED_RETRY_AFTER_SECS)
        );
        assert_eq!(extract_retry_after_secs("Retry in 2m please"), Some(120));
        assert_eq!(extract_retry_after_secs("no hint here"), None);
    }

    #[test]
    fn error_gloss_is_always_concise_single_line() {
        let rl = gloss_vendor_error("agy_neon", "429 RESOURCE_EXHAUSTED\n{\"raw\":\"stack\"}");
        assert!(!rl.contains('\n'));
        assert!(rl.contains("`agy_neon`"));
        assert!(rl.contains("rate-limited"));

        let ov = gloss_vendor_error("claude", "HTTP 503 overloaded\nline2");
        assert!(!ov.contains('\n'));
        assert!(ov.contains("overloaded"));

        let auth = gloss_vendor_error("codex", "401 Unauthorized: token expired");
        assert!(!auth.contains('\n'));
        assert!(auth.contains("authentication failed"));

        let long_raw = format!("line 1 with `ticks` {}\nline 2 stack trace", "x".repeat(250));
        let perm = gloss_vendor_error("custom", &long_raw);
        assert!(!perm.contains('\n'));
        assert!(perm.chars().count() <= 170);
    }

    #[test]
    fn retry_ladder_delays_and_g1_prompts_compliant() {
        let interactive = RetryLadder::interactive();
        assert_eq!(interactive.delay_for_attempt(0, None), Some(Duration::from_secs(15)));
        assert_eq!(interactive.delay_for_attempt(1, None), Some(Duration::from_secs(30)));
        assert_eq!(interactive.delay_for_attempt(2, None), Some(Duration::from_secs(60)));
        assert_eq!(interactive.delay_for_attempt(3, None), Some(Duration::from_secs(60)));
        assert_eq!(interactive.delay_for_attempt(4, None), None);
        assert_eq!(
            interactive.delay_for_attempt(0, Some(42)),
            Some(Duration::from_secs(42))
        );
        assert_eq!(
            interactive.delay_for_attempt(0, Some(999)),
            Some(Duration::from_secs(120))
        );

        let kanban = RetryLadder::kanban();
        assert_eq!(kanban.delay_for_attempt(0, None), Some(Duration::from_secs(15)));
        assert_eq!(kanban.delay_for_attempt(1, None), Some(Duration::from_secs(45)));
        assert_eq!(kanban.delay_for_attempt(2, None), Some(Duration::from_secs(90)));
        assert_eq!(kanban.delay_for_attempt(3, None), None);

        // Verify G1 compliance of continuation & empty-after-tools prompts
        crate::kanban::lint_prompt_is_compliant(&build_transient_continue_prompt())
            .expect("transient continue prompt must pass G1 lint");
        crate::kanban::lint_prompt_is_compliant(&build_empty_after_tools_nudge(3))
            .expect("empty-after-tools nudge must pass G1 lint");
    }

    #[tokio::test]
    async fn sleep_with_cancel_aborts_immediately_on_interrupt() {
        let flag = AtomicBool::new(false);
        let notify = Notify::new();
        let started = std::time::Instant::now();
        let cancel_task = async {
            tokio::time::sleep(Duration::from_millis(25)).await;
            flag.store(true, Ordering::SeqCst);
            notify.notify_waiters();
        };
        let (completed, ()) = tokio::join!(
            sleep_with_cancel(Duration::from_secs(30), Some(&flag), Some(&notify), None),
            cancel_task
        );
        assert!(!completed, "sleep_with_cancel must return false when cancelled");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "cancellation must abort sleep promptly"
        );
    }
}
