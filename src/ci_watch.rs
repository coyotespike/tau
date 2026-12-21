//! Native `tau ci-watch`: deterministic GitHub Actions run watcher replacing ad-hoc scripts.
//!
//! Enforces the two-read verification invariant before filing a `ci_failure` bug signal:
//! 1. Workflow jobs JSON reports at least one job with exact `conclusion == "failure"`
//!    (never matching job names like `"Publish GitHub Release"` or substrings in passing output).
//! 2. `gh run view <id> --log-failed` returns non-empty diagnostic output.
//!
//! Both independent reads must agree before a CI failure is reported or filed.

use std::path::Path;
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::board::BoardStore;
use crate::bugs::{record_bug_signal_and_maybe_file, BugSignalInput, SIGNAL_CI_FAILURE};
use crate::db::Db;
use crate::report::strip_ansi_and_control;

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct GhRunJob {
    pub name: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct GhRunView {
    #[serde(default, rename = "databaseId")]
    pub database_id: Option<u64>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    #[serde(default, rename = "workflowName")]
    pub workflow_name: String,
    #[serde(default, rename = "displayTitle")]
    pub display_title: String,
    #[serde(default, rename = "headSha")]
    pub head_sha: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub jobs: Vec<GhRunJob>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CiWatchVerdict {
    pub run_id: String,
    pub workflow_name: String,
    pub status: String,
    pub conclusion: String,
    pub head_sha: String,
    pub url: String,
    pub failed_jobs: Vec<String>,
    pub has_failed_logs: bool,
    pub confirmed_failure: bool,
    pub summary: String,
    pub filed_card_id: Option<String>,
}

/// Strictly validate that a GitHub Actions run ID consists solely of ASCII digits so it can
/// never be interpreted as a `gh` CLI flag (e.g. `-R` / `--repo`).
pub fn validate_run_id(run_id: &str) -> Result<&str> {
    let trimmed = run_id.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid GitHub Actions run ID '{run_id}': must be non-empty ASCII digits");
    }
    Ok(trimmed)
}

/// Returns `true` for actionable GitHub Actions failure conclusions (`failure`, `timed_out`,
/// `startup_failure`).
pub fn is_failure_conclusion(conclusion: Option<&str>) -> bool {
    conclusion
        .map(|c| {
            let trimmed = c.trim();
            trimmed.eq_ignore_ascii_case("failure")
                || trimmed.eq_ignore_ascii_case("timed_out")
                || trimmed.eq_ignore_ascii_case("startup_failure")
        })
        .unwrap_or(false)
}

/// Pure two-read evaluator:
/// - For standard `"failure"` jobs: returns `confirmed_failure = true` ONLY when BOTH a failed job
///   exists AND `log_failed` is non-empty after trimming whitespace.
/// - For `"timed_out"`: confirms failure when logs are present OR when run-level and job-level
///   (or empty-job run) both report `"timed_out"`.
/// - For `"startup_failure"`: confirms failure when run-level or job-level reports `"startup_failure"`
///   (GitHub does not produce job logs when workflow startup fails).
pub fn evaluate_ci_run(
    run_id: &str,
    view: &GhRunView,
    log_failed: Option<&str>,
) -> CiWatchVerdict {
    let mut failed_jobs: Vec<String> = view
        .jobs
        .iter()
        .filter(|j| is_failure_conclusion(j.conclusion.as_deref()))
        .map(|j| j.name.clone())
        .collect();

    let run_conclusion = view
        .conclusion
        .as_deref()
        .map(|c| c.trim().to_ascii_lowercase());
    let is_startup_failure = run_conclusion.as_deref() == Some("startup_failure")
        || view.jobs.iter().any(|j| {
            j.conclusion
                .as_deref()
                .is_some_and(|c| c.trim().eq_ignore_ascii_case("startup_failure"))
        });
    let is_timed_out_agreed = run_conclusion.as_deref() == Some("timed_out")
        && (view.jobs.is_empty()
            || view.jobs.iter().any(|j| {
                j.conclusion
                    .as_deref()
                    .is_some_and(|c| c.trim().eq_ignore_ascii_case("timed_out"))
            }));

    if failed_jobs.is_empty() && is_startup_failure {
        failed_jobs.push(format!("{} (startup_failure)", view.workflow_name));
    } else if failed_jobs.is_empty() && is_timed_out_agreed {
        failed_jobs.push(format!("{} (timed_out)", view.workflow_name));
    }

    let log_trimmed = log_failed.map(str::trim).unwrap_or("");
    let has_failed_logs = !log_trimmed.is_empty();
    let confirmed_failure =
        (!failed_jobs.is_empty() && has_failed_logs) || is_startup_failure || is_timed_out_agreed;

    let conclusion = view
        .conclusion
        .clone()
        .unwrap_or_else(|| "pending".to_string());

    let summary = if confirmed_failure {
        if has_failed_logs {
            format!(
                "CI FAILURE confirmed on run {} ({}): failed job(s) [{}] with non-empty --log-failed",
                run_id,
                view.workflow_name,
                failed_jobs.join(", ")
            )
        } else {
            format!(
                "CI FAILURE confirmed on run {} ({}) conclusion={}: [{}]",
                run_id,
                view.workflow_name,
                conclusion,
                failed_jobs.join(", ")
            )
        }
    } else if !failed_jobs.is_empty() && !has_failed_logs {
        format!(
            "CI run {} ({}) reported failed job(s) [{}] but --log-failed was empty; suppressing unverified failure signal",
            run_id,
            view.workflow_name,
            failed_jobs.join(", ")
        )
    } else {
        format!(
            "CI run {} ({}) status={} conclusion={} ({} job(s), 0 failed)",
            run_id,
            view.workflow_name,
            view.status,
            conclusion,
            view.jobs.len()
        )
    };

    CiWatchVerdict {
        run_id: run_id.to_string(),
        workflow_name: view.workflow_name.clone(),
        status: view.status.clone(),
        conclusion,
        head_sha: view.head_sha.clone(),
        url: view.url.clone(),
        failed_jobs,
        has_failed_logs,
        confirmed_failure,
        summary,
        filed_card_id: None,
    }
}

/// Evaluate a CI run and, when `confirmed_failure` is true and `file_bug_card` is enabled,
/// record a `ci_failure` bug signal and file a deduplicated card on `BoardStore`.
pub async fn evaluate_and_maybe_file_ci_run(
    run_id: &str,
    view: &GhRunView,
    log_failed: Option<&str>,
    db: Option<&Db>,
    board: Option<&BoardStore>,
    file_bug_card: bool,
    os_usernames: &[String],
) -> Result<CiWatchVerdict> {
    let mut verdict = evaluate_ci_run(run_id, view, log_failed);
    if verdict.confirmed_failure && file_bug_card {
        if let Some(db_ref) = db {
            let job_list = verdict.failed_jobs.join(", ");
            let excerpt = strip_ansi_and_control(log_failed.unwrap_or(""), 500);
            let mut input = BugSignalInput::new(
                SIGNAL_CI_FAILURE,
                "hub",
                "ci",
                "github_actions",
                format!("CI failed ({}): {}", verdict.workflow_name, job_list),
                format!("ci:{}", verdict.workflow_name),
            );
            input.priority_override = Some("high".to_string());
            input.evidence_ref = verdict.url.clone();
            input.excerpt = excerpt;
            let outcome =
                record_bug_signal_and_maybe_file(db_ref, board, input, os_usernames).await?;
            verdict.filed_card_id = outcome.card_id;
        }
    }
    Ok(verdict)
}

/// Resolve the latest GitHub Actions run ID for `repo` / `branch` via `gh run list`.
pub fn resolve_latest_run_id(
    gh_bin: &Path,
    repo: Option<&str>,
    branch: Option<&str>,
) -> Result<String> {
    let mut cmd = Command::new(gh_bin);
    cmd.args(["run", "list", "--limit", "1", "--json", "databaseId"]);
    if let Some(r) = repo.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["--repo", r]);
    }
    if let Some(b) = branch.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["--branch", b]);
    }
    let out = cmd
        .output()
        .with_context(|| format!("failed to execute {}", gh_bin.display()))?;
    if !out.status.success() {
        bail!(
            "gh run list failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout)
        .context("failed to parse gh run list JSON")?;
    let id = rows
        .first()
        .and_then(|r| r.get("databaseId"))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow::anyhow!("no GitHub Actions runs found"))?;
    Ok(id.to_string())
}

/// Fetch workflow run JSON (`gh run view <id> --json ...`).
pub fn fetch_run_view(gh_bin: &Path, repo: Option<&str>, run_id: &str) -> Result<GhRunView> {
    let run_id = validate_run_id(run_id)?;
    let mut cmd = Command::new(gh_bin);
    cmd.args([
        "run",
        "view",
        run_id,
        "--json",
        "databaseId,status,conclusion,workflowName,displayTitle,headSha,url,jobs",
    ]);
    if let Some(r) = repo.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["--repo", r]);
    }
    let out = cmd
        .output()
        .with_context(|| format!("failed to execute {}", gh_bin.display()))?;
    if !out.status.success() {
        bail!(
            "gh run view failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    serde_json::from_slice(&out.stdout).context("failed to parse gh run view JSON")
}

/// Fetch failed logs (`gh run view <id> --log-failed`).
pub fn fetch_run_log_failed(gh_bin: &Path, repo: Option<&str>, run_id: &str) -> Result<String> {
    let run_id = validate_run_id(run_id)?;
    let mut cmd = Command::new(gh_bin);
    cmd.args(["run", "view", run_id, "--log-failed"]);
    if let Some(r) = repo.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["--repo", r]);
    }
    let out = cmd
        .output()
        .with_context(|| format!("failed to execute {}", gh_bin.display()))?;
    if !out.status.success() {
        // Non-zero exit from --log-failed (e.g. no failed logs) returns empty string so the
        // two-read gate treats it as unverified rather than crashing.
        return Ok(String::new());
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_run_with_jobs(conclusion: Option<&str>, jobs: Vec<GhRunJob>) -> GhRunView {
        GhRunView {
            database_id: Some(123456789),
            status: "completed".to_string(),
            conclusion: conclusion.map(ToString::to_string),
            workflow_name: "Release".to_string(),
            display_title: "release: v0.6.8".to_string(),
            head_sha: "abcdef123456".to_string(),
            url: "https://github.com/example/tau/actions/runs/123456789".to_string(),
            jobs,
        }
    }

    #[tokio::test]
    async fn passing_publish_github_release_job_never_triggers_false_alarm() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        let view = sample_run_with_jobs(
            Some("success"),
            vec![
                GhRunJob {
                    name: "Build & Test".to_string(),
                    status: "completed".to_string(),
                    conclusion: Some("success".to_string()),
                    url: None,
                },
                GhRunJob {
                    name: "Publish GitHub Release".to_string(),
                    status: "completed".to_string(),
                    conclusion: Some("success".to_string()),
                    url: None,
                },
            ],
        );

        let verdict = evaluate_and_maybe_file_ci_run(
            "123456789",
            &view,
            Some("some unrelated text"),
            Some(&db),
            Some(&board),
            true,
            &[],
        )
        .await
        .unwrap();

        assert!(!verdict.confirmed_failure);
        assert!(verdict.failed_jobs.is_empty());
        assert!(verdict.filed_card_id.is_none());
        assert!(board.list(None, None, Some("bug")).unwrap().is_empty());
    }

    #[tokio::test]
    async fn failure_conclusion_with_empty_log_failed_does_not_file_card() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        let view = sample_run_with_jobs(
            Some("failure"),
            vec![GhRunJob {
                name: "Build & Test".to_string(),
                status: "completed".to_string(),
                conclusion: Some("failure".to_string()),
                url: None,
            }],
        );

        let verdict = evaluate_and_maybe_file_ci_run(
            "123456789",
            &view,
            Some("   \n  "),
            Some(&db),
            Some(&board),
            true,
            &[],
        )
        .await
        .unwrap();

        assert!(!verdict.confirmed_failure);
        assert_eq!(verdict.failed_jobs, vec!["Build & Test".to_string()]);
        assert!(!verdict.has_failed_logs);
        assert!(verdict.filed_card_id.is_none());
        assert!(board.list(None, None, Some("bug")).unwrap().is_empty());
    }

    #[tokio::test]
    async fn failure_conclusion_and_non_empty_log_failed_files_deduplicated_card() {
        let dir = TempDir::new().unwrap();
        let db = Db::open(&dir.path().join("tau.sqlite")).unwrap();
        let board = BoardStore::open(&dir.path().join("board.sqlite")).unwrap();

        let view = sample_run_with_jobs(
            Some("failure"),
            vec![GhRunJob {
                name: "cargo test".to_string(),
                status: "completed".to_string(),
                conclusion: Some("failure".to_string()),
                url: None,
            }],
        );

        let v1 = evaluate_and_maybe_file_ci_run(
            "123456789",
            &view,
            Some("test backend_parity::matrix ... FAILED\nassertion left == right failed"),
            Some(&db),
            Some(&board),
            true,
            &[],
        )
        .await
        .unwrap();
        assert!(v1.confirmed_failure);
        assert!(v1.filed_card_id.is_some());

        // Repeat watch of the same failure dedupes onto the existing card
        let v2 = evaluate_and_maybe_file_ci_run(
            "123456790",
            &view,
            Some("test backend_parity::matrix ... FAILED\nassertion left == right failed"),
            Some(&db),
            Some(&board),
            true,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(v1.filed_card_id, v2.filed_card_id);
        let cards = board.list(None, None, Some("bug")).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].priority, "high");
        assert!(cards[0].labels.contains(&"signal:ci_failure".to_string()));
    }

    #[test]
    fn non_numeric_run_id_is_rejected_before_invoking_gh() {
        for bad in ["", "  ", "-R", "--repo=owner/repo", "123abc", "123 456", "-123"] {
            assert!(validate_run_id(bad).is_err(), "expected error for '{bad}'");
            assert!(fetch_run_view(Path::new("gh"), None, bad).is_err());
            assert!(fetch_run_log_failed(Path::new("gh"), None, bad).is_err());
        }
        assert_eq!(validate_run_id(" 123456789 ").unwrap(), "123456789");
    }

    #[test]
    fn timed_out_and_startup_failure_conclusions_are_confirmed() {
        let timed_out = sample_run_with_jobs(
            Some("timed_out"),
            vec![GhRunJob {
                name: "Test Suite".to_string(),
                status: "completed".to_string(),
                conclusion: Some("timed_out".to_string()),
                url: None,
            }],
        );
        let v_to = evaluate_ci_run("999", &timed_out, None);
        assert!(v_to.confirmed_failure);
        assert_eq!(v_to.failed_jobs, vec!["Test Suite".to_string()]);

        let startup_fail = sample_run_with_jobs(Some("startup_failure"), vec![]);
        let v_sf = evaluate_ci_run("1000", &startup_fail, None);
        assert!(v_sf.confirmed_failure);
        assert!(v_sf.failed_jobs[0].contains("startup_failure"));
    }
}
