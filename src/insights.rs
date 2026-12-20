//! Per-backend and per-driver bug skew analytics for `tau insights`.
//!
//! Computes `bugs_per_100_turns` normalized by `turn_metrics` volume so low-traffic backends
//! (such as `claude_pro`) surface regressions immediately instead of being masked by raw counts.
//! When a backend's rate is `>= 3x` the median across observed backends AND it has `>= 3` open
//! bug cards, files a `parity:<backend>` high-priority card (deduplicated via `idempotency_key`).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::board::BoardStore;
use crate::bugs::{
    record_bug_signal_and_maybe_file, BugSignalInput, SIGNAL_PARITY,
};
use crate::config::ResolvedConfig;
use crate::db::{unix_now, BugSignalRow, Db, TurnMetricRow};

pub const PARITY_SKEW_MULTIPLIER: f64 = 3.0;
pub const PARITY_SKEW_MIN_OPEN_BUGS: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackendBugSkewEntry {
    pub backend: String,
    pub driver: String,
    pub turns: usize,
    pub bug_signals: usize,
    pub open_bugs: usize,
    pub bugs_per_100_turns: f64,
    pub skew_flagged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DriverBugSkewEntry {
    pub driver: String,
    pub turns: usize,
    pub bug_signals: usize,
    pub bugs_per_100_turns: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct BugSkewReport {
    pub median_bugs_per_100_turns: f64,
    pub by_backend: Vec<BackendBugSkewEntry>,
    pub by_driver: Vec<DriverBugSkewEntry>,
    pub flagged_backends: Vec<String>,
}

/// Count currently open (`status NOT IN ('done', 'archived')`) `bug` cards per `backend:<id>` label.
pub fn count_open_bugs_by_backend(board: &BoardStore) -> Result<BTreeMap<String, usize>> {
    let cards = board.list(None, None, Some("bug"))?;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for card in cards {
        if matches!(card.status.as_str(), "done" | "archived") {
            continue;
        }
        // Ignore existing parity meta-cards so they don't self-amplify open bug counts.
        if card.labels.iter().any(|l| l == "signal:parity") {
            continue;
        }
        for lbl in &card.labels {
            if let Some(bid) = lbl.strip_prefix("backend:") {
                if !bid.is_empty() {
                    *counts.entry(bid.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    Ok(counts)
}

/// Deterministic computation of `bugs_per_100_turns` per backend and per driver, plus skew flags.
pub fn compute_bug_skew(
    turns: &[TurnMetricRow],
    signals: &[BugSignalRow],
    open_bugs_by_backend: &BTreeMap<String, usize>,
    backend_to_driver: &BTreeMap<String, String>,
) -> BugSkewReport {
    let mut turns_by_backend: BTreeMap<String, usize> = BTreeMap::new();
    for t in turns {
        *turns_by_backend.entry(t.backend.clone()).or_insert(0) += 1;
    }

    let mut signals_by_backend: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed_driver_by_backend: BTreeMap<String, String> = BTreeMap::new();
    let mut signals_by_driver: BTreeMap<String, usize> = BTreeMap::new();
    for s in signals {
        if s.kind == SIGNAL_PARITY {
            continue;
        }
        if !s.backend.trim().is_empty() && s.backend != "hub" {
            *signals_by_backend.entry(s.backend.clone()).or_insert(0) += 1;
            if !s.driver.trim().is_empty() {
                observed_driver_by_backend
                    .entry(s.backend.clone())
                    .or_insert_with(|| s.driver.clone());
            }
        }
        if !s.driver.trim().is_empty() && s.driver != "hub" {
            *signals_by_driver.entry(s.driver.clone()).or_insert(0) += 1;
        }
    }

    let mut all_backends: BTreeSet<String> = BTreeSet::new();
    all_backends.extend(turns_by_backend.keys().cloned());
    all_backends.extend(signals_by_backend.keys().cloned());
    all_backends.extend(open_bugs_by_backend.keys().cloned());

    let mut turns_by_driver: BTreeMap<String, usize> = BTreeMap::new();
    for (bid, &tcount) in &turns_by_backend {
        let drv = backend_to_driver
            .get(bid)
            .or_else(|| observed_driver_by_backend.get(bid))
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());
        *turns_by_driver.entry(drv).or_insert(0) += tcount;
    }

    let mut prelim: Vec<BackendBugSkewEntry> = Vec::new();
    let mut rates_for_median: Vec<f64> = Vec::new();
    for bid in all_backends {
        let tcount = turns_by_backend.get(&bid).copied().unwrap_or(0);
        let scount = signals_by_backend.get(&bid).copied().unwrap_or(0);
        let open = open_bugs_by_backend.get(&bid).copied().unwrap_or(0);
        let rate = rate_per_100(scount, tcount);
        if tcount > 0 || scount > 0 {
            rates_for_median.push(rate);
        }
        let drv = backend_to_driver
            .get(&bid)
            .or_else(|| observed_driver_by_backend.get(&bid))
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());
        prelim.push(BackendBugSkewEntry {
            backend: bid,
            driver: drv,
            turns: tcount,
            bug_signals: scount,
            open_bugs: open,
            bugs_per_100_turns: round_one_decimal(rate),
            skew_flagged: false,
        });
    }

    let median = compute_median(&mut rates_for_median);
    let mut flagged_backends = Vec::new();
    for entry in &mut prelim {
        // When median == 0.0 (e.g. other backends have zero bugs), any strictly positive rate
        // with open_bugs >= PARITY_SKEW_MIN_OPEN_BUGS exceeds 3x median.
        let exceeds_skew = if median > 0.0 {
            entry.bugs_per_100_turns >= PARITY_SKEW_MULTIPLIER * median
        } else {
            entry.bugs_per_100_turns > 0.0
        };
        if exceeds_skew && entry.open_bugs >= PARITY_SKEW_MIN_OPEN_BUGS {
            entry.skew_flagged = true;
            flagged_backends.push(entry.backend.clone());
        }
    }

    let mut all_drivers: BTreeSet<String> = BTreeSet::new();
    all_drivers.extend(turns_by_driver.keys().cloned());
    all_drivers.extend(signals_by_driver.keys().cloned());
    let by_driver: Vec<DriverBugSkewEntry> = all_drivers
        .into_iter()
        .map(|drv| {
            let tcount = turns_by_driver.get(&drv).copied().unwrap_or(0);
            let scount = signals_by_driver.get(&drv).copied().unwrap_or(0);
            DriverBugSkewEntry {
                driver: drv,
                turns: tcount,
                bug_signals: scount,
                bugs_per_100_turns: round_one_decimal(rate_per_100(scount, tcount)),
            }
        })
        .collect();

    BugSkewReport {
        median_bugs_per_100_turns: round_one_decimal(median),
        by_backend: prelim,
        by_driver,
        flagged_backends,
    }
}

fn rate_per_100(bugs: usize, turns: usize) -> f64 {
    if bugs == 0 {
        0.0
    } else {
        // Floor denominator at 1 so a backend with bugs and 0 logged turns still surfaces a high rate.
        (bugs as f64 * 100.0) / (turns.max(1) as f64)
    }
}

fn round_one_decimal(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn compute_median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) / 2.0
    }
}

/// Collect bug skew for the last `days` days and, when `file_parity_cards` is true, file
/// deduplicated high-priority `parity:<backend>` cards for any backend exceeding the skew threshold.
pub async fn collect_bug_skew(
    db: &Db,
    board: Option<&BoardStore>,
    cfg: Option<&ResolvedConfig>,
    days: u32,
    file_parity_cards: bool,
    os_usernames: &[String],
) -> Result<(BugSkewReport, Vec<String>)> {
    let clamped_days = days.max(1);
    let since_ts = unix_now() - (clamped_days as i64 * 86_400);
    let turns = db.query_turn_metrics_since(since_ts).await?;
    let signals = db.query_bug_signals_since(since_ts).await?;
    let open_bugs = match board {
        Some(store) => count_open_bugs_by_backend(store).unwrap_or_default(),
        None => BTreeMap::new(),
    };
    let mut backend_to_driver: BTreeMap<String, String> = BTreeMap::new();
    if let Some(resolved) = cfg {
        for (bid, bcfg) in &resolved.raw.backends {
            backend_to_driver.insert(
                bid.clone(),
                crate::bugs::driver_name_for_backend(bcfg).to_string(),
            );
        }
    }

    let report = compute_bug_skew(&turns, &signals, &open_bugs, &backend_to_driver);
    let mut filed_cards = Vec::new();
    if file_parity_cards {
        if let Some(store) = board {
            for entry in &report.by_backend {
                if !entry.skew_flagged {
                    continue;
                }
                let mut input = BugSignalInput::new(
                    SIGNAL_PARITY,
                    "hub",
                    entry.backend.clone(),
                    entry.driver.clone(),
                    format!(
                        "Backend '{}' bug rate {:.1}/100 turns (>= 3x median {:.1}) with {} open bugs",
                        entry.backend,
                        entry.bugs_per_100_turns,
                        report.median_bugs_per_100_turns,
                        entry.open_bugs
                    ),
                    format!("parity:{}", entry.backend),
                );
                input.fingerprint_override = Some(format!("parity:{}", entry.backend));
                input.priority_override = Some("high".to_string());
                input.extra_labels.push(format!("parity:{}", entry.backend));
                input.excerpt = format!(
                    "backend={} driver={} turns={} signals={} open_bugs={} rate={:.1}/100t median={:.1}/100t",
                    entry.backend,
                    entry.driver,
                    entry.turns,
                    entry.bug_signals,
                    entry.open_bugs,
                    entry.bugs_per_100_turns,
                    report.median_bugs_per_100_turns
                );
                if let Ok(outcome) =
                    record_bug_signal_and_maybe_file(db, Some(store), input, os_usernames).await
                {
                    if let Some(cid) = outcome.card_id {
                        filed_cards.push(cid);
                    }
                }
            }
        }
    }
    Ok((report, filed_cards))
}

pub fn format_bug_skew_section(skew: &BugSkewReport) -> String {
    if skew.by_backend.is_empty() && skew.by_driver.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "\nBug skew (median {:.1} bugs / 100 turns):\n",
        skew.median_bugs_per_100_turns
    );
    for b in &skew.by_backend {
        let flag = if b.skew_flagged { " [PARITY SKEW >=3x]" } else { "" };
        out.push_str(&format!(
            "  {:<20} driver={:<18} turns={:<4} signals={:<3} open_bugs={:<3} rate={:.1}/100t{flag}\n",
            b.backend, b.driver, b.turns, b.bug_signals, b.open_bugs, b.bugs_per_100_turns
        ));
    }
    if !skew.by_driver.is_empty() {
        out.push_str("\nBy driver:\n");
        for d in &skew.by_driver {
            out.push_str(&format!(
                "  {:<20} turns={:<4} signals={:<3} rate={:.1}/100t\n",
                d.driver, d.turns, d.bug_signals, d.bugs_per_100_turns
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::CreateTaskInput;
    use tempfile::TempDir;

    #[tokio::test]
    async fn skew_flags_low_traffic_claude_pro_and_files_high_priority_parity_card() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();
        let now = unix_now();

        // High-traffic agy_neon: 100 turns, 1 bug signal -> 1.0 bugs / 100 turns
        for _ in 0..100 {
            db.record_turn_metric(TurnMetricRow {
                id: 0,
                ts: now - 100,
                profile: "main".into(),
                backend: "agy_neon".into(),
                origin: "telegram".into(),
                duration_ms: 500,
                outcome: "ok".into(),
                cooldown_hit: false,
            })
            .await
            .unwrap();
        }
        // Medium-traffic agy_opus: 50 turns, 1 bug signal -> 2.0 bugs / 100 turns
        for _ in 0..50 {
            db.record_turn_metric(TurnMetricRow {
                id: 0,
                ts: now - 100,
                profile: "main".into(),
                backend: "agy_opus".into(),
                origin: "telegram".into(),
                duration_ms: 500,
                outcome: "ok".into(),
                cooldown_hit: false,
            })
            .await
            .unwrap();
        }
        // Low-traffic claude_pro: 10 turns, 3 bug signals -> 30.0 bugs / 100 turns (>= 3x median 2.0)
        for _ in 0..10 {
            db.record_turn_metric(TurnMetricRow {
                id: 0,
                ts: now - 100,
                profile: "main".into(),
                backend: "claude_pro".into(),
                origin: "delegate".into(),
                duration_ms: 500,
                outcome: "error".into(),
                cooldown_hit: false,
            })
            .await
            .unwrap();
        }

        for (bid, drv, count) in [
            ("agy_neon", "acp", 1),
            ("agy_opus", "acp", 1),
            ("claude_pro", "claude_stream_json", 3),
        ] {
            for i in 0..count {
                db.record_bug_signal(BugSignalRow {
                    id: 0,
                    ts: now - 50,
                    kind: "worker_failure".into(),
                    profile: "main".into(),
                    backend: bid.into(),
                    driver: drv.into(),
                    perms_hash: String::new(),
                    cli_version: String::new(),
                    tau_version: "0.6.8".into(),
                    fingerprint: format!("fp-{bid}-{i}"),
                    evidence_ref: String::new(),
                    excerpt: "err".into(),
                })
                .await
                .unwrap();
            }
        }

        // Create 3 open bug cards tagged backend:claude_pro
        for i in 0..3 {
            board
                .create(CreateTaskInput {
                    title: format!("claude bug {i}"),
                    labels: vec![
                        "bug".into(),
                        "backend:claude_pro".into(),
                        "driver:claude_stream_json".into(),
                    ],
                    ..Default::default()
                })
                .unwrap();
        }

        let (skew, filed) = collect_bug_skew(&db, Some(&board), None, 7, true, &[])
            .await
            .unwrap();
        assert_eq!(skew.median_bugs_per_100_turns, 2.0);
        assert_eq!(skew.flagged_backends, vec!["claude_pro".to_string()]);
        assert_eq!(filed.len(), 1);
        let card = board.show(&filed[0]).unwrap();
        assert_eq!(card.priority, "high");
        assert!(card.labels.contains(&"parity:claude_pro".to_string()));
        assert!(card.labels.contains(&"signal:parity".to_string()));
    }
}
