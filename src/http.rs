//! Hardened localhost HTTP API (`/trigger`, `/send-message`, `/send-media`, `/usage`, `/usage.png`, `/health`) with scoped Bearer tokens,
//! constant-time auth, Host-header DNS-rebinding guard, 64 KiB body cap, quiet hours, and silent-sentinel suppression.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{NaiveTime, Timelike};
use chrono_tz::Tz;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use subtle::ConstantTimeEq;
use tracing::{info, warn};

use crate::approvals::{
    create_action_approval, render_action_approval_cancelled_html, ActionApprovalButton,
    ActionApprovalView, CreateActionApprovalInput, DEFAULT_ACTION_APPROVAL_TTL_SECS,
};
use crate::board::{BoardCard, BoardStore, CreateTaskInput};
use crate::config::{
    check_workspace_not_forbidden, expand_tilde_str, HttpTokenConfig, KanbanMode, ResolvedConfig,
};
use crate::db::Db;
use crate::jobs::{
    ContinueError, ContinueJobRequest, DelegateRequest, JobStatusView, PeerDelegateTrackRequest,
    SteerError,
};
use crate::session::{ProfileRunner, TriggerRequest};
use crate::telegram::{MAX_ATTACHMENT_BYTES, MAX_VIDEO_THUMBNAIL_BYTES, MAX_VIDEO_UPLOAD_BYTES};

#[derive(Clone)]
pub struct HttpState {
    pub config: Arc<ResolvedConfig>,
    pub db: Db,
    pub runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
    pub allowed_hosts: Vec<String>,
    pub scoped_tokens: Vec<(HttpTokenConfig, String)>,
}

#[derive(Debug, Deserialize)]
pub struct TriggerPayload {
    pub profile: String,
    #[serde(default = "default_target")]
    pub target: String, // "active_chat" | "isolated"
    pub prompt: String,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default = "default_true")]
    pub respect_quiet_hours: bool,
    #[serde(default = "default_true")]
    pub suppress_no_reply: bool,
    #[serde(default)]
    pub allow_fresh: bool,
    #[serde(default)]
    pub wait: bool,
}

#[derive(Debug, Serialize)]
pub struct TriggerResponse {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SendMessagePayload {
    pub profile: String,
    pub text: String,
    #[serde(default)]
    pub chat_id: Option<i64>,
    #[serde(default = "default_true")]
    pub respect_quiet_hours: bool,
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SendMessageResponse {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SendMediaPayload {
    pub profile: String,
    pub kind: String, // "photo" | "document" | "video"
    pub path: String,
    #[serde(default)]
    pub caption: Option<String>,
    #[serde(default)]
    pub thumbnail: Option<String>,
    #[serde(default)]
    pub chat_id: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct RunSchedulePayload {
    pub schedule_id: String,
}

#[derive(Debug, Deserialize)]
pub struct HealRunPayload {
    pub card_id: String,
}

#[derive(Debug, Serialize)]
pub struct SendMediaResponse {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct DelegatePayload {
    pub profile: String,
    pub prompt: String,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    /// `true` ONLY when the caller explicitly passed `--backend`; defaults to `backend.is_some()`
    /// for legacy HTTP callers that omit this field.
    #[serde(default)]
    pub backend_pinned: Option<bool>,
    /// Optional model for `backend` (or the profile's worker backend); validated per driver.
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub chat_id: Option<i64>,
    #[serde(default)]
    pub thread_id: Option<i64>,
    #[serde(default = "default_true")]
    pub notify: bool,
    #[serde(default)]
    pub verify_cmd: Option<String>,
    #[serde(default)]
    pub done_when: Option<String>,
    #[serde(default)]
    pub max_nudges: Option<u8>,
    #[serde(default)]
    pub retry_of: Option<String>,
    /// `TAU_JOB_ID` of a background worker submitting from inside its own run.
    #[serde(default)]
    pub caller_job_id: Option<String>,
    /// `true` when the caller passed `--wait` and will block on this job's completion.
    #[serde(default)]
    pub wait: bool,
    #[serde(default, alias = "cohort")]
    pub cohort_id: Option<String>,
    #[serde(default)]
    pub card_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DelegateResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct JobsQuery {
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct SteerJobPayload {
    pub prompt: String,
}

#[derive(Debug, Deserialize)]
pub struct ContinueJobPayload {
    pub prompt: String,
    #[serde(default)]
    pub verify_cmd: Option<String>,
    #[serde(default)]
    pub done_when: Option<String>,
    #[serde(default)]
    pub max_nudges: Option<u8>,
    #[serde(default, alias = "cohort")]
    pub cohort_id: Option<String>,
    #[serde(default)]
    pub notify: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct PeerDelegateHttpPayload {
    pub peer: String,
    pub local_profile: String,
    #[serde(default)]
    pub remote_profile: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub chat_id: Option<i64>,
    #[serde(default)]
    pub thread_id: Option<i64>,
    #[serde(default = "default_true")]
    pub notify: bool,
    #[serde(default = "default_true")]
    pub remote_notify: bool,
    #[serde(default, alias = "cohort")]
    pub cohort_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ReviewPayload {
    pub profile: String,
    #[serde(default)]
    pub focus: Option<String>,
    #[serde(default)]
    pub consolidate: bool,
    #[serde(default)]
    pub chat_id: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct CreateBoardCardPayload {
    pub title: String,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub priority: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub reply_to_peer: Option<String>,
    #[serde(default)]
    pub reply_to_card_id: Option<String>,
    #[serde(default)]
    pub wake_at: Option<Value>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub verify_cmd: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateBoardCommentPayload {
    pub body: String,
    #[serde(default)]
    pub author: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateApprovalPayload {
    pub profile: String,
    pub handler: String,
    pub title: String,
    pub summary: String,
    pub payload: Value,
    pub buttons: Vec<ActionApprovalButton>,
    #[serde(default = "default_approval_ttl_secs")]
    pub ttl_secs: u64,
    #[serde(default)]
    pub chat_id: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct ApprovalsQuery {
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

fn default_approval_ttl_secs() -> u64 {
    DEFAULT_ACTION_APPROVAL_TTL_SECS
}

fn default_target() -> String {
    "active_chat".to_string()
}
fn default_source() -> String {
    "trigger".to_string()
}
fn default_true() -> bool {
    true
}

pub fn build_router(state: HttpState, max_body_bytes: usize) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/usage", get(handle_usage))
        .route("/usage.png", get(handle_usage_png))
        .route("/trigger", post(handle_trigger))
        .route("/delegate", post(handle_delegate))
        .route("/consult", post(handle_consult))
        .route("/jobs", get(handle_list_jobs))
        .route("/jobs/{job_id}", get(handle_get_job))
        .route("/jobs/{job_id}/steer", post(handle_steer_job))
        .route("/jobs/{job_id}/continue", post(handle_continue_job))
        .route("/jobs/{job_id}/cancel", post(handle_cancel_job))
        .route("/peer/delegate", post(handle_peer_delegate))
        .route("/review", post(handle_review))
        .route("/board/cards", post(handle_create_board_card))
        .route("/board/cards/{id}", get(handle_get_board_card))
        .route("/board/cards/{id}/comments", post(handle_comment_board_card))
        .route("/send-message", post(handle_send_message))
        .route("/send-media", post(handle_send_media))
        .route("/schedules/run", post(handle_run_schedule))
        .route("/heal/status", get(handle_heal_status))
        .route("/heal/on", post(handle_heal_on))
        .route("/heal/off", post(handle_heal_off))
        .route("/heal/run", post(handle_heal_run))
        .route(
            "/approvals",
            post(handle_create_approval).get(handle_list_approvals),
        )
        .route("/approvals/{id}/cancel", post(handle_cancel_approval))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(Arc::new(state))
}

pub fn resolve_http_tokens(cfg: &ResolvedConfig) -> Vec<(HttpTokenConfig, String)> {
    let Some(ref http) = cfg.raw.http else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for tok_cfg in &http.tokens {
        let val = cfg
            .gateway_secrets
            .get(&tok_cfg.token_env)
            .cloned()
            .or_else(|| std::env::var(&tok_cfg.token_env).ok())
            .unwrap_or_default();
        if !val.is_empty() {
            out.push((tok_cfg.clone(), val));
        } else {
            warn!(token = %tok_cfg.name, env = %tok_cfg.token_env, "HTTP trigger token env missing; token disabled");
        }
    }
    out
}

fn check_host_header(headers: &HeaderMap, allowed_hosts: &[String]) -> bool {
    if allowed_hosts.is_empty() {
        return true;
    }
    let Some(host) = headers.get("host").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(host))
}

fn authenticate_bearer<'a>(
    headers: &HeaderMap,
    scoped_tokens: &'a [(HttpTokenConfig, String)],
) -> Option<&'a HttpTokenConfig> {
    let auth = headers.get("authorization")?.to_str().ok()?;
    let candidate = auth.strip_prefix("Bearer ")?.as_bytes();
    for (cfg, secret) in scoped_tokens {
        let secret_bytes = secret.as_bytes();
        if candidate.len() == secret_bytes.len() && bool::from(candidate.ct_eq(secret_bytes)) {
            return Some(cfg);
        }
    }
    None
}

async fn handle_health(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (StatusCode::FORBIDDEN, Json(json!({ "error": "invalid Host header" })));
    }
    if authenticate_bearer(&headers, &state.scoped_tokens).is_none() {
        return (StatusCode::OK, Json(json!({ "ok": true })));
    }
    let paused = state.db.is_paused().await.unwrap_or(false);
    let cooldowns = state.db.list_active_cooldowns().await.unwrap_or_default();
    let profiles: Vec<&String> = state.runners.keys().collect();
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "hub": state.config.raw.hub.name,
            "paused": paused,
            "profiles": profiles,
            "cooldowns": cooldowns,
        })),
    )
}

async fn handle_usage(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    if authenticate_bearer(&headers, &state.scoped_tokens).is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    }
    let report = crate::usage::collect_usage_report(&state.config, &state.db).await;
    let body = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
    (StatusCode::OK, Json(body))
}

async fn handle_usage_png(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> Response {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        )
            .into_response();
    }
    if authenticate_bearer(&headers, &state.scoped_tokens).is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        )
            .into_response();
    }
    let report = crate::usage::collect_usage_report(&state.config, &state.db).await;
    let rendered =
        tokio::task::spawn_blocking(move || crate::usage_card::render_usage_card_png(&report))
            .await;
    match rendered {
        Ok(Ok(bytes)) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "image/png"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            bytes,
        )
            .into_response(),
        Ok(Err(err)) => {
            warn!(error = %err, "failed to render /usage.png");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "failed to render usage card" })),
            )
                .into_response()
        }
        Err(err) => {
            warn!(error = %err, "usage card render task panicked");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "usage card render task failed" })),
            )
                .into_response()
        }
    }
}

async fn handle_trigger(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<TriggerPayload>,
) -> (StatusCode, Json<TriggerResponse>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(TriggerResponse {
                status: "forbidden".into(),
                detail: Some("invalid Host header".into()),
                output: None,
            }),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(TriggerResponse {
                status: "unauthorized".into(),
                detail: Some("missing or invalid Bearer token".into()),
                output: None,
            }),
        );
    };

    // Enforce token scope (P0-3)
    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(TriggerResponse {
                status: "forbidden".into(),
                detail: Some(format!("token '{}' not scoped for profile '{}'", token_cfg.name, payload.profile)),
                output: None,
            }),
        );
    }
    if !token_cfg.targets.iter().any(|t| t == &payload.target) {
        return (
            StatusCode::FORBIDDEN,
            Json(TriggerResponse {
                status: "forbidden".into(),
                detail: Some(format!("token '{}' not scoped for target '{}'", token_cfg.name, payload.target)),
                output: None,
            }),
        );
    }
    if !payload.respect_quiet_hours && !token_cfg.allow_quiet_hours_override {
        return (
            StatusCode::FORBIDDEN,
            Json(TriggerResponse {
                status: "forbidden".into(),
                detail: Some("token may not override quiet hours".into()),
                output: None,
            }),
        );
    }

    if state.db.is_paused().await.unwrap_or(false) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(TriggerResponse {
                status: "paused".into(),
                detail: Some("tau hub is paused".into()),
                output: None,
            }),
        );
    }

    // Idempotency deduplication
    if let Some(ref key) = payload.idempotency_key {
        match state
            .db
            .claim_trigger_idempotency(key.clone(), payload.profile.clone(), payload.source.clone())
            .await
        {
            Ok(false) => {
                return (
                    StatusCode::OK,
                    Json(TriggerResponse {
                        status: "duplicate".into(),
                        detail: Some(format!("idempotency_key '{key}' already processed")),
                        output: None,
                    }),
                );
            }
            Ok(true) => {}
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(TriggerResponse {
                        status: "error".into(),
                        detail: Some(err.to_string()),
                        output: None,
                    }),
                );
            }
        }
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(TriggerResponse {
                status: "not_found".into(),
                detail: Some(format!("profile '{}' is not active", payload.profile)),
                output: None,
            }),
        );
    };

    let req = TriggerRequest {
        target: payload.target,
        prompt: payload.prompt,
        source: payload.source,
        respect_quiet_hours: payload.respect_quiet_hours,
        suppress_no_reply: payload.suppress_no_reply,
        allow_failover: !token_cfg.side_effectful,
        allow_fresh: payload.allow_fresh,
    };

    if payload.wait {
        let timeout_secs = runner.profile_cfg.turn_timeout_secs.max(1);
        return match tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            runner.handle_trigger(req),
        )
        .await
        {
            Ok(Ok(output)) => (
                StatusCode::OK,
                Json(TriggerResponse {
                    status: "completed".into(),
                    detail: None,
                    output,
                }),
            ),
            Ok(Err(err)) => {
                warn!(profile = %runner.profile_name, error = %err, "synchronous trigger execution failed");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(TriggerResponse {
                        status: "error".into(),
                        detail: Some(err.to_string()),
                        output: None,
                    }),
                )
            }
            Err(_) => {
                warn!(profile = %runner.profile_name, timeout_secs, "synchronous trigger timed out");
                (
                    StatusCode::GATEWAY_TIMEOUT,
                    Json(TriggerResponse {
                        status: "timeout".into(),
                        detail: Some(format!("trigger timed out after {timeout_secs}s")),
                        output: None,
                    }),
                )
            }
        };
    }

    tokio::spawn(async move {
        if let Err(err) = runner.handle_trigger(req).await {
            warn!(profile = %runner.profile_name, error = %err, "trigger execution failed");
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(TriggerResponse {
            status: "accepted".into(),
            detail: None,
            output: None,
        }),
    )
}

/// `POST /consult`: one read-only second-opinion turn (no worker job), with quota fallback.
async fn handle_consult(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<crate::consult::ConsultRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (StatusCode::FORBIDDEN, Json(json!({ "error": "invalid Host header" })));
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg.profiles.iter().any(|p| p == &payload.profile)
        || !token_cfg
            .targets
            .iter()
            .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": format!("token '{}' not scoped for consult on profile '{}'", token_cfg.name, payload.profile) })),
        );
    }
    if state.db.is_paused().await.unwrap_or(false) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "tau hub is paused" })),
        );
    }
    if !state.runners.contains_key(&payload.profile) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", payload.profile) })),
        );
    }
    match crate::consult::run_consult(&state.config, &payload).await {
        Ok(res) => (
            StatusCode::OK,
            Json(serde_json::to_value(res).unwrap_or_else(|_| json!({}))),
        ),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_delegate(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<DelegatePayload>,
) -> (StatusCode, Json<DelegateResponse>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(DelegateResponse {
                job_id: None,
                status: "forbidden".into(),
                detail: Some("invalid Host header".into()),
            }),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(DelegateResponse {
                job_id: None,
                status: "unauthorized".into(),
                detail: Some("missing or invalid Bearer token".into()),
            }),
        );
    };

    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(DelegateResponse {
                job_id: None,
                status: "forbidden".into(),
                detail: Some(format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, payload.profile
                )),
            }),
        );
    }

    if !token_cfg
        .targets
        .iter()
        .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(DelegateResponse {
                job_id: None,
                status: "forbidden".into(),
                detail: Some(format!(
                    "token '{}' not scoped for target 'delegate' or 'isolated'",
                    token_cfg.name
                )),
            }),
        );
    }

    if state.db.is_paused().await.unwrap_or(false) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(DelegateResponse {
                job_id: None,
                status: "paused".into(),
                detail: Some("tau hub is paused".into()),
            }),
        );
    }

    if payload.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(DelegateResponse {
                job_id: None,
                status: "bad_request".into(),
                detail: Some("prompt must not be empty".into()),
            }),
        );
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(DelegateResponse {
                job_id: None,
                status: "not_found".into(),
                detail: Some(format!("profile '{}' is not active", payload.profile)),
            }),
        );
    };

    let chat_id = if let Some(cid) = payload.chat_id {
        if !state.config.allowed_users.contains(&cid) {
            return (
                StatusCode::FORBIDDEN,
                Json(DelegateResponse {
                    job_id: None,
                    status: "forbidden".into(),
                    detail: Some("chat_id is not in allowed_telegram_user_ids".into()),
                }),
            );
        }
        cid
    } else {
        runner
            .profile_cfg
            .telegram
            .as_ref()
            .and_then(|t| t.default_chat_id)
            .unwrap_or(0)
    };

    let validated_workspace = if let Some(ref ws_str) = payload.workspace {
        match state
            .config
            .validate_workspace_switch(&runner.profile_cfg, std::path::Path::new(ws_str))
        {
            Ok(canon) => Some(canon),
            Err(err) => {
                let code = if err.to_string().contains("outside")
                    || err.to_string().contains("forbidden")
                {
                    StatusCode::FORBIDDEN
                } else {
                    StatusCode::BAD_REQUEST
                };
                return (
                    code,
                    Json(DelegateResponse {
                        job_id: None,
                        status: "rejected".into(),
                        detail: Some(err.to_string()),
                    }),
                );
            }
        }
    } else {
        None
    };

    let backend_pinned = payload.backend_pinned.unwrap_or(payload.backend.is_some());
    if let Some(ref bid) = payload.backend {
        let Some(bcfg) = runner.config.raw.backends.get(bid) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(DelegateResponse {
                    job_id: None,
                    status: "bad_request".into(),
                    detail: Some(format!("unknown backend '{bid}'")),
                }),
            );
        };
        if !runner.backends.contains_key(bid) {
            return (
                StatusCode::BAD_REQUEST,
                Json(DelegateResponse {
                    job_id: None,
                    status: "bad_request".into(),
                    detail: Some(format!("unknown backend '{bid}'")),
                }),
            );
        }
        if backend_pinned && !bcfg.allows_origin("delegate") {
            return (
                StatusCode::FORBIDDEN,
                Json(DelegateResponse {
                    job_id: None,
                    status: "forbidden".into(),
                    detail: Some(format!(
                        "backend \"{bid}\" does not allow origin \"delegate\" (allowed_origins: {:?})",
                        bcfg.allowed_origins
                    )),
                }),
            );
        }
    }

    match runner
        .jobs
        .submit(DelegateRequest {
            profile_name: payload.profile,
            prompt: payload.prompt,
            attachments: Vec::new(),
            chat_id,
            thread_id: payload.thread_id,
            workspace: validated_workspace,
            backend_override: payload.backend,
            backend_pinned,
            model_override: payload.model,
            notify: payload.notify,
            origin: "delegate".to_string(),
            verify_cmd: payload.verify_cmd,
            done_when: payload.done_when,
            max_nudges: payload.max_nudges,
            retry_of: payload.retry_of,
            caller_job_id: payload.caller_job_id,
            wait: payload.wait,
            cohort_id: payload.cohort_id,
            card_id: payload.card_id,
            resume_vendor_session_id: None,
            auto_resume_attempts: 0,
            resume_deadline: None,
        })
        .await
    {
        Ok(accepted) => (
            StatusCode::ACCEPTED,
            Json(DelegateResponse {
                job_id: Some(accepted.job_id),
                status: accepted.status,
                detail: None,
            }),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(DelegateResponse {
                job_id: None,
                status: "error".into(),
                detail: Some(err.to_string()),
            }),
        ),
    }
}

async fn handle_get_job(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };

    match state.db.get_background_job(job_id.clone()).await {
        Ok(Some(job)) => {
            if !token_cfg.profiles.iter().any(|p| p == &job.profile_name) {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "error": format!(
                            "token '{}' not scoped for profile '{}'",
                            token_cfg.name, job.profile_name
                        )
                    })),
                );
            }
            let (job, progress) = match state.runners.get(&job.profile_name) {
                Some(runner) => {
                    let row = runner.jobs.reconcile_row_if_gone(job).await;
                    let progress = runner.jobs.get_job_live_progress(&row.job_id).await;
                    (row, progress)
                }
                None => (job, None),
            };
            let view = JobStatusView::from_row_and_progress(job, progress);
            let body = serde_json::to_value(&view).unwrap_or_else(|_| json!({}));
            (StatusCode::OK, Json(body))
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("job '{job_id}' not found") })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_steer_job(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
    Json(payload): Json<SteerJobPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg
        .targets
        .iter()
        .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'delegate' or 'isolated'",
                    token_cfg.name
                )
            })),
        );
    }
    if payload.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        );
    }

    let job = match state.db.get_background_job(job_id.clone()).await {
        Ok(Some(j)) => j,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("job '{job_id}' not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            );
        }
    };

    if !token_cfg.profiles.iter().any(|p| p == &job.profile_name) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, job.profile_name
                )
            })),
        );
    }

    let Some(runner) = state.runners.get(&job.profile_name).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", job.profile_name) })),
        );
    };

    match runner.jobs.steer_job(&job_id, &payload.prompt).await {
        Ok(accepted) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "job_id": accepted.job_id,
                "status": accepted.status,
            })),
        ),
        Err(SteerError::NotFound(id)) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("job '{id}' not found") })),
        ),
        Err(SteerError::NotActive { job_id, status }) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": format!("job '{job_id}' is not active (status: '{status}')"),
                "status": status,
            })),
        ),
        Err(SteerError::EmptyPrompt) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        ),
        Err(SteerError::Internal(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": msg })),
        ),
    }
}

async fn handle_continue_job(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
    Json(payload): Json<ContinueJobPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg
        .targets
        .iter()
        .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'delegate' or 'isolated'",
                    token_cfg.name
                )
            })),
        );
    }
    if state.db.is_paused().await.unwrap_or(false) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "tau hub is paused" })),
        );
    }
    if payload.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        );
    }

    let job = match state.db.get_background_job(job_id.clone()).await {
        Ok(Some(j)) => j,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("job '{job_id}' not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            );
        }
    };

    if !token_cfg.profiles.iter().any(|p| p == &job.profile_name) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, job.profile_name
                )
            })),
        );
    }

    let Some(runner) = state.runners.get(&job.profile_name).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", job.profile_name) })),
        );
    };

    match runner
        .jobs
        .continue_job(
            &job_id,
            ContinueJobRequest {
                prompt: payload.prompt,
                verify_cmd: payload.verify_cmd,
                done_when: payload.done_when,
                max_nudges: payload.max_nudges,
                cohort_id: payload.cohort_id,
                notify: payload.notify,
            },
        )
        .await
    {
        Ok(accepted) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "ok": true,
                "job_id": accepted.job_id,
                "parent_job_id": job_id,
                "status": accepted.status,
            })),
        ),
        Err(ContinueError::NotFound(id)) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("job '{id}' not found") })),
        ),
        Err(ContinueError::StillActive { job_id, status }) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": format!("job '{job_id}' is still active (status: '{status}')"),
                "status": status,
            })),
        ),
        Err(ContinueError::NoResumableSession(id)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "error": format!("job '{id}' has no saved vendor_session_id to resume warmly")
            })),
        ),
        Err(ContinueError::EmptyPrompt) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        ),
        Err(ContinueError::Internal(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": msg })),
        ),
    }
}

async fn handle_peer_delegate(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<PeerDelegateHttpPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg
        .profiles
        .iter()
        .any(|p| p == &payload.local_profile)
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, payload.local_profile
                )
            })),
        );
    }
    if !token_cfg
        .targets
        .iter()
        .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'delegate' or 'isolated'",
                    token_cfg.name
                )
            })),
        );
    }
    if state.db.is_paused().await.unwrap_or(false) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "tau hub is paused" })),
        );
    }
    if payload.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        );
    }
    let Some(runner) = state.runners.get(&payload.local_profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", payload.local_profile) })),
        );
    };
    let chat_id = if let Some(cid) = payload.chat_id {
        if !state.config.allowed_users.contains(&cid) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "chat_id is not in allowed_telegram_user_ids" })),
            );
        }
        cid
    } else {
        runner
            .profile_cfg
            .telegram
            .as_ref()
            .and_then(|t| t.default_chat_id)
            .unwrap_or(0)
    };

    match runner
        .jobs
        .submit_peer_delegate(
            Arc::clone(&state.config),
            PeerDelegateTrackRequest {
                peer_name: payload.peer,
                local_profile: payload.local_profile,
                remote_profile: payload.remote_profile,
                prompt: payload.prompt,
                workspace: payload.workspace,
                backend: payload.backend,
                model: payload.model,
                chat_id,
                thread_id: payload.thread_id,
                notify: payload.notify,
                remote_notify: payload.remote_notify,
                cohort_id: payload.cohort_id,
            },
        )
        .await
    {
        Ok(accepted) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "ok": true,
                "job_id": accepted.job_id,
                "peer": accepted.remote_peer,
                "remote_job_id": accepted.remote_job_id,
                "profile": accepted.remote_profile,
                "status": accepted.status,
            })),
        ),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_cancel_job(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg
        .targets
        .iter()
        .any(|t| t == "delegate" || t == "isolated")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'delegate' or 'isolated'",
                    token_cfg.name
                )
            })),
        );
    }

    let job = match state.db.get_background_job(job_id.clone()).await {
        Ok(Some(j)) => j,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("job '{job_id}' not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            );
        }
    };

    if !token_cfg.profiles.iter().any(|p| p == &job.profile_name) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, job.profile_name
                )
            })),
        );
    }

    let Some(runner) = state.runners.get(&job.profile_name).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", job.profile_name) })),
        );
    };

    match runner.jobs.cancel_job(&job_id).await {
        Ok(true) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "job_id": job_id,
                "status": "cancelled",
            })),
        ),
        Ok(false) => {
            let reconciled = runner.jobs.reconcile_row_if_gone(job).await;
            (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": format!("job '{job_id}' is not active (status: '{}')", reconciled.status),
                    "status": reconciled.status,
                })),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_list_jobs(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Query(query): Query<JobsQuery>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };

    if let Some(ref prof) = query.profile {
        if !token_cfg.profiles.iter().any(|p| p == prof) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "error": format!(
                        "token '{}' not scoped for profile '{}'",
                        token_cfg.name, prof
                    )
                })),
            );
        }
    }

    let limit = query.limit.unwrap_or(20).clamp(1, 100);
    match state
        .db
        .list_background_jobs(query.profile, None, limit)
        .await
    {
        Ok(rows) => {
            let mut scoped = Vec::new();
            for row in rows {
                if !token_cfg.profiles.iter().any(|p| p == &row.profile_name) {
                    continue;
                }
                let (row, progress) = match state.runners.get(&row.profile_name) {
                    Some(runner) => {
                        let row = runner.jobs.reconcile_row_if_gone(row).await;
                        let progress = runner.jobs.get_job_live_progress(&row.job_id).await;
                        (row, progress)
                    }
                    None => (row, None),
                };
                scoped.push(JobStatusView::from_row_and_progress(row, progress));
            }
            (StatusCode::OK, Json(json!({ "jobs": scoped })))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_review(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<ReviewPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };

    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!("token '{}' not scoped for profile '{}'", token_cfg.name, payload.profile)
            })),
        );
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' not active", payload.profile) })),
        );
    };

    let chat_id = payload
        .chat_id
        .or_else(|| {
            runner
                .profile_cfg
                .telegram
                .as_ref()
                .and_then(|t| t.default_chat_id)
        })
        .unwrap_or(0);

    match runner
        .run_self_review_now(
            chat_id,
            None,
            if payload.consolidate {
                "manual_consolidate"
            } else {
                "manual"
            },
            payload.focus,
            payload.consolidate,
            false,
        )
        .await
    {
        Ok(summary) => (StatusCode::OK, Json(serde_json::to_value(summary).unwrap_or_else(|_| json!({})))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

fn parse_wake_at_value(val: &Value) -> Result<Option<i64>> {
    match val {
        Value::Null => Ok(None),
        Value::Number(n) => {
            let ts = n
                .as_i64()
                .context("wake_at number must be a valid Unix timestamp integer")?;
            Ok(Some(ts))
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            if let Ok(ts) = trimmed.parse::<i64>() {
                return Ok(Some(ts));
            }
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
                return Ok(Some(dt.timestamp()));
            }
            if let Ok(date) = chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
                let dt = date
                    .and_hms_opt(0, 0, 0)
                    .context("invalid wake_at calendar date")?;
                return Ok(Some(dt.and_utc().timestamp()));
            }
            anyhow::bail!(
                "invalid wake_at '{trimmed}' (expected Unix seconds, RFC3339, or YYYY-MM-DD)"
            );
        }
        _ => anyhow::bail!("wake_at must be an integer Unix timestamp or RFC3339/YYYY-MM-DD string"),
    }
}

fn format_peer_comment_author(token_name: &str, requested_author: Option<&str>) -> String {
    let prefix = format!("peer:{token_name}");
    match requested_author.map(str::trim).filter(|s| !s.is_empty()) {
        None => prefix,
        Some(a) => {
            if a == prefix || a.starts_with(&format!("{prefix}:")) || a.starts_with(&format!("{prefix}/")) {
                a.to_string()
            } else {
                format!("{prefix}:{a}")
            }
        }
    }
}

fn extract_prefixed_label(labels: &[String], prefix: &str) -> Option<String> {
    labels
        .iter()
        .find_map(|l| l.strip_prefix(prefix).map(str::trim).filter(|s| !s.is_empty()))
        .map(str::to_string)
}

/// Fixed window (seconds) for per-peer `POST /board/cards` Telegram visibility alerts.
pub const PEER_CARD_NOTIFY_WINDOW_SECS: i64 = 600;
/// Hard cap on Telegram visibility alerts per peer token per window (anti-spam guard).
pub const PEER_CARD_NOTIFY_MAX_PER_WINDOW: u32 = 3;

/// Emit a concise, 0-LLM, rate-limited Telegram visibility notification via `src/outbox.rs`
/// when a trusted peer creates a board card (`origin` starts with `peer:`) and either Kanban
/// dispatch is `off` or the card priority is `high`/`urgent`.
///
/// Security & anti-spam invariants:
/// - Never fires for `untrusted:*` origins (including `untrusted:peer:*` cards created by
///   `untrusted*` tokens).
/// - Never wakes an LLM (`active_chat` trigger) — strictly 0-LLM outbox delivery so `board_write`
///   tokens cannot escalate into `trigger` scope.
/// - Respects `token_cfg.profiles` scope and `allowed_users`.
/// - Deduplicates per `card.id` (`peer_card_notify:<card_id>`) so idempotent retries never re-alert.
/// - During quiet hours, caps each peer to 1 deferred summary alert per quiet window (M5).
/// - Outside quiet hours, enforces an atomic per-peer rate cap (`PEER_CARD_NOTIFY_MAX_PER_WINDOW` / 10m).
async fn notify_peer_board_card_created(
    state: &HttpState,
    token_cfg: &HttpTokenConfig,
    card: &BoardCard,
) -> bool {
    let origin_ok = card
        .origin
        .as_deref()
        .map(|o| o.starts_with("peer:"))
        .unwrap_or(false);
    if !origin_ok || card.is_untrusted_origin() {
        return false;
    }

    let kanban_is_off = state
        .config
        .raw
        .kanban
        .as_ref()
        .map(|k| k.mode == KanbanMode::Off)
        .unwrap_or(true);
    let notify_transitions = state
        .config
        .raw
        .kanban
        .as_ref()
        .map(|k| k.notify_transitions)
        .unwrap_or(false);
    let high_priority = matches!(
        card.priority.trim().to_ascii_lowercase().as_str(),
        "high" | "urgent"
    );
    let needs_owner_action = card.labels.iter().any(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "needs-owner"
                | "needs_owner"
                | "needs-approval"
                | "needs_approval"
                | "needs-human"
                | "needs_human"
        )
    });
    // Suppress Telegram spam for internal/background cards (`bug`, `ux`, `signal:*`,
    // `self_heal:*`, `auto-filed`, `parity:*`) unless they explicitly request owner action.
    if crate::kanban::is_internal_background_card(card) && !needs_owner_action {
        return false;
    }
    // Only notify for high/urgent user-facing cards, explicit owner-action requests, or
    // routine cards when Kanban is off and `notify_transitions` is explicitly enabled.
    if !(high_priority || needs_owner_action || (kanban_is_off && notify_transitions)) {
        return false;
    }

    let token_allows_profile = |prof: &str| {
        token_cfg.profiles.is_empty() || token_cfg.profiles.iter().any(|p| p == prof)
    };
    let mut candidate_profiles: Vec<String> = Vec::new();
    let assignee = card.assignee.trim();
    if !assignee.is_empty() {
        candidate_profiles.push(assignee.to_string());
    }
    if let Some(def_prof) = state
        .config
        .raw
        .kanban
        .as_ref()
        .and_then(|k| k.default_profile.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !candidate_profiles.iter().any(|p| p == def_prof) {
            candidate_profiles.push(def_prof.to_string());
        }
    }
    let mut sorted_runners: Vec<String> = state.runners.keys().cloned().collect();
    sorted_runners.sort();
    for prof in sorted_runners {
        if !candidate_profiles.iter().any(|p| p == &prof) {
            candidate_profiles.push(prof);
        }
    }

    let target = candidate_profiles.into_iter().find_map(|prof| {
        if !token_allows_profile(&prof) {
            return None;
        }
        let runner = state.runners.get(&prof)?;
        let chat_id = runner
            .profile_cfg
            .telegram
            .as_ref()
            .and_then(|t| t.default_chat_id)?;
        if !state.config.allowed_users.contains(&chat_id) {
            return None;
        }
        Some((prof, Arc::clone(runner), chat_id))
    });
    let Some((target_profile, runner, chat_id)) = target else {
        return false;
    };

    // Deduplicate strictly per card ID so idempotent retries never re-notify.
    match state
        .db
        .claim_trigger_idempotency(
            format!("peer_card_notify:{}", card.id),
            target_profile.clone(),
            "peer_card_notify".to_string(),
        )
        .await
    {
        Ok(true) => {}
        Ok(false) => return false,
        Err(err) => {
            warn!(card_id = %card.id, error = %err, "peer card notify idempotency check failed");
            return false;
        }
    }

    let clean_peer = crate::markdown::sanitize_alert_field(&token_cfg.name, 40);
    let clean_title = crate::markdown::sanitize_alert_field(&card.title, 120);
    let mut text = format!(
        "📬 Peer card `{}` [{}] from {}: {} — `tau board show {}`",
        card.id, card.priority, clean_peer, clean_title, card.id
    );

    let now_utc = chrono::Utc::now();
    let req = if let Some(deliver_after) = quiet_hours_defer_until(
        &state.config.raw.hub.timezone,
        &state.config.raw.hub.quiet_hours_start,
        &state.config.raw.hub.quiet_hours_end,
        now_utc,
    ) {
        // M5: cap quiet-hours deferral to 1 summary alert per peer per quiet window so a noisy
        // overnight peer never causes a morning burst at `quiet_hours_end`.
        // Bucket by minute (`deliver_after / 60`) so the key is invariant across the entire window,
        // including the final 60 seconds before `quiet_hours_end`.
        let quiet_slot = format!("peer_card_quiet:{}:{}", token_cfg.name, deliver_after / 60);
        match state
            .db
            .claim_trigger_idempotency(
                quiet_slot,
                target_profile.clone(),
                "peer_card_quiet".to_string(),
            )
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                warn!(
                    peer = %token_cfg.name,
                    card_id = %card.id,
                    deliver_after,
                    "suppressing additional quiet-hours peer board card alert (1 per peer per quiet window)"
                );
                return false;
            }
            Err(err) => {
                warn!(peer = %token_cfg.name, error = %err, "peer card quiet-window idempotency check failed");
                return false;
            }
        }
        text.push_str(" (quiet hours active — more peer cards may arrive overnight; see /board)");
        crate::outbox::OutboxEnqueueRequest::deferred(
            target_profile,
            chat_id,
            None,
            text,
            deliver_after,
        )
    } else {
        // Per-peer window rate limit so a noisy/buggy peer cannot flood Telegram.
        let rate_key = format!("peer_card_notify_rate:{}", token_cfg.name);
        let now_unix = crate::db::unix_now();
        let (allowed, is_last_in_window) = match state
            .db
            .check_and_bump_kv_rate_window(
                rate_key,
                now_unix,
                PEER_CARD_NOTIFY_WINDOW_SECS,
                PEER_CARD_NOTIFY_MAX_PER_WINDOW,
            )
            .await
        {
            Ok(res) => res,
            Err(err) => {
                warn!(peer = %token_cfg.name, error = %err, "peer card notify rate-limit check failed");
                return false;
            }
        };
        if !allowed {
            warn!(
                peer = %token_cfg.name,
                card_id = %card.id,
                max_per_window = PEER_CARD_NOTIFY_MAX_PER_WINDOW,
                window_secs = PEER_CARD_NOTIFY_WINDOW_SECS,
                "suppressing peer board card Telegram alert due to per-peer rate limit"
            );
            return false;
        }
        if is_last_in_window {
            text.push_str(" (peer alert rate limit reached; further alerts paused for current 10m window)");
        }
        crate::outbox::OutboxEnqueueRequest::immediate(
            target_profile,
            chat_id,
            None,
            "peer_card",
            text,
        )
    };
    match crate::outbox::deliver_or_enqueue(&state.db, runner.tg.as_deref(), req).await {
        Ok(outcome) => outcome.is_delivered_or_queued(),
        Err(err) => {
            warn!(card_id = %card.id, error = %err, "failed enqueueing peer card visibility alert");
            false
        }
    }
}

async fn handle_create_board_card(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<CreateBoardCardPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg.allows_board_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'board' or 'board_write'",
                    token_cfg.name
                )
            })),
        );
    }

    let title = payload.title.trim().to_string();
    if title.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "title must not be empty" })),
        );
    }

    let scheduled_at = match payload.wake_at.as_ref() {
        Some(val) => match parse_wake_at_value(val) {
            Ok(ts) => ts,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": err.to_string() })),
                );
            }
        },
        None => None,
    };

    let board_db_path = match state.config.resolve_board_db_path() {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to resolve board db path: {err}") })),
            );
        }
    };

    // C1 (P0-2): tokens named `untrusted*` MUST stamp `untrusted:peer:<name>` so Kanban
    // quarantine and `<untrusted_input>` fencing apply unconditionally.
    let token_untrusted = token_cfg
        .name
        .trim()
        .to_ascii_lowercase()
        .starts_with("untrusted");
    let peer_origin = if token_untrusted {
        format!("untrusted:peer:{}", token_cfg.name)
    } else {
        format!("peer:{}", token_cfg.name)
    };
    let mut labels = payload.labels;
    if let Some(rp) = payload
        .reply_to_peer
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let lbl = format!("reply-to-peer:{rp}");
        if !labels.contains(&lbl) {
            labels.push(lbl);
        }
    }
    if let Some(rc) = payload
        .reply_to_card_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let lbl = format!("reply-to-card:{rc}");
        if !labels.contains(&lbl) {
            labels.push(lbl);
        }
    }

    let input = CreateTaskInput {
        id: None,
        title,
        notes: payload.body.unwrap_or_default(),
        status: payload.status,
        assignee: payload.owner.unwrap_or_default(),
        priority: payload.priority,
        origin: Some(peer_origin.clone()),
        idempotency_key: payload.idempotency_key,
        scheduled_at,
        deadline_at: None,
        max_retries: None,
        created_by_card_id: None,
        labels,
        parent_ids: Vec::new(),
        actor: Some(peer_origin),
        verify_cmd: payload.verify_cmd,
    };

    let res = tokio::task::spawn_blocking(move || -> Result<_> {
        let store = BoardStore::open(&board_db_path)?;
        store.create(input)
    })
    .await;

    match res {
        Ok(Ok(card)) => {
            let resp_body = json!({
                "card_id": card.id,
                "status": card.status,
                "origin": card.origin,
            });
            // Deliver visibility alert asynchronously so slow Telegram sends never time out `POST /board/cards`.
            let state_bg = Arc::clone(&state);
            let token_bg = token_cfg.clone();
            tokio::spawn(async move {
                let _ = notify_peer_board_card_created(&state_bg, &token_bg, &card).await;
            });
            (StatusCode::CREATED, Json(resp_body))
        }
        Ok(Err(err)) => {
            let msg = err.to_string();
            let code = if msg.contains("invalid task") || msg.contains("must not be empty") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "error": msg })))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("board create task panicked: {err}") })),
        ),
    }
}

async fn handle_comment_board_card(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(card_id): AxumPath<String>,
    Json(payload): Json<CreateBoardCommentPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg.allows_board_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'board' or 'board_write'",
                    token_cfg.name
                )
            })),
        );
    }

    let body = payload.body.trim().to_string();
    if body.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "comment body must not be empty" })),
        );
    }

    let board_db_path = match state.config.resolve_board_db_path() {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to resolve board db path: {err}") })),
            );
        }
    };

    let effective_author = format_peer_comment_author(&token_cfg.name, payload.author.as_deref());
    let cid_for_task = card_id.clone();
    let author_for_task = effective_author.clone();

    let res = tokio::task::spawn_blocking(move || -> Result<()> {
        let store = BoardStore::open(&board_db_path)?;
        store.comment(&cid_for_task, &author_for_task, &body)
    })
    .await;

    match res {
        Ok(Ok(())) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "card_id": card_id,
                "author": effective_author,
            })),
        ),
        Ok(Err(err)) => {
            let msg = err.to_string();
            let code = if msg.contains("not found") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "error": msg })))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("board comment task panicked: {err}") })),
        ),
    }
}

async fn handle_get_board_card(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(card_id): AxumPath<String>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_cfg.allows_board_read() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for target 'board', 'board_write', or 'board_read'",
                    token_cfg.name
                )
            })),
        );
    }

    let board_db_path = match state.config.resolve_board_db_path() {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to resolve board db path: {err}") })),
            );
        }
    };

    let cid_for_task = card_id.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<_> {
        let store = BoardStore::open(&board_db_path)?;
        store.show(&cid_for_task)
    })
    .await;

    match res {
        Ok(Ok(card)) => {
            let recent_comments: Vec<String> = if card.comments.len() > 50 {
                card.comments[card.comments.len() - 50..].to_vec()
            } else {
                card.comments
            };
            let reply_to_peer = extract_prefixed_label(&card.labels, "reply-to-peer:");
            let reply_to_card_id = extract_prefixed_label(&card.labels, "reply-to-card:");
            (
                StatusCode::OK,
                Json(json!({
                    "card_id": card.id,
                    "id": card.id,
                    "title": card.title,
                    "body": card.notes,
                    "notes": card.notes,
                    "status": card.status,
                    "owner": card.assignee,
                    "assignee": card.assignee,
                    "priority": card.priority,
                    "origin": card.origin,
                    "labels": card.labels,
                    "comments": recent_comments,
                    "proofs": card.proofs,
                    "scheduled_at": card.scheduled_at,
                    "deadline_at": card.deadline_at,
                    "reply_to_peer": reply_to_peer,
                    "reply_to_card_id": reply_to_card_id,
                })),
            )
        }
        Ok(Err(err)) => {
            let msg = err.to_string();
            let code = if msg.contains("not found") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "error": msg })))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("board show task panicked: {err}") })),
        ),
    }
}

async fn handle_send_message(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<SendMessagePayload>,
) -> (StatusCode, Json<SendMessageResponse>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMessageResponse {
                status: "forbidden".into(),
                detail: Some("invalid Host header".into()),
            }),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(SendMessageResponse {
                status: "unauthorized".into(),
                detail: Some("missing or invalid Bearer token".into()),
            }),
        );
    };

    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMessageResponse {
                status: "forbidden".into(),
                detail: Some(format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, payload.profile
                )),
            }),
        );
    }

    if !payload.respect_quiet_hours && !token_cfg.allow_quiet_hours_override {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMessageResponse {
                status: "forbidden".into(),
                detail: Some("token may not override quiet hours".into()),
            }),
        );
    }

    if let Some(ref key) = payload.idempotency_key {
        match state
            .db
            .claim_trigger_idempotency(
                key.clone(),
                payload.profile.clone(),
                "send_message".to_string(),
            )
            .await
        {
            Ok(false) => {
                return (
                    StatusCode::OK,
                    Json(SendMessageResponse {
                        status: "duplicate".into(),
                        detail: Some(format!("idempotency_key '{key}' already processed")),
                    }),
                );
            }
            Ok(true) => {}
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(SendMessageResponse {
                        status: "error".into(),
                        detail: Some(err.to_string()),
                    }),
                );
            }
        }
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(SendMessageResponse {
                status: "not_found".into(),
                detail: Some(format!("profile '{}' is not active", payload.profile)),
            }),
        );
    };

    let Some(ref tg) = runner.tg else {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMessageResponse {
                status: "bad_request".into(),
                detail: Some(format!(
                    "profile '{}' has no configured Telegram client",
                    payload.profile
                )),
            }),
        );
    };

    let chat_id = if let Some(cid) = payload.chat_id {
        cid
    } else if let Some(default_cid) = runner
        .profile_cfg
        .telegram
        .as_ref()
        .and_then(|t| t.default_chat_id)
    {
        default_cid
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMessageResponse {
                status: "bad_request".into(),
                detail: Some(
                    "profile has no telegram.default_chat_id and no chat_id provided".into(),
                ),
            }),
        );
    };

    if !state.config.allowed_users.contains(&chat_id) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMessageResponse {
                status: "forbidden".into(),
                detail: Some("chat_id is not in allowed_telegram_user_ids".into()),
            }),
        );
    }

    if is_no_reply(&payload.text) {
        return (
            StatusCode::OK,
            Json(SendMessageResponse {
                status: "suppressed".into(),
                detail: None,
            }),
        );
    }

    if payload.respect_quiet_hours {
        if let Some(deliver_after) = quiet_hours_defer_until(
            &state.config.raw.hub.timezone,
            &state.config.raw.hub.quiet_hours_start,
            &state.config.raw.hub.quiet_hours_end,
            chrono::Utc::now(),
        ) {
            match state
                .db
                .enqueue_deferred_notification(
                    payload.profile.clone(),
                    chat_id,
                    payload.text.clone(),
                    deliver_after,
                )
                .await
            {
                Ok(()) => {
                    info!(
                        profile = %runner.profile_name,
                        deliver_after,
                        "deferred send-message for quiet hours"
                    );
                    return (
                        StatusCode::ACCEPTED,
                        Json(SendMessageResponse {
                            status: "deferred".into(),
                            detail: Some(format!("deferred until {deliver_after}")),
                        }),
                    );
                }
                Err(err) => {
                    warn!(
                        profile = %runner.profile_name,
                        error = %err,
                        "failed to enqueue deferred send-message notification"
                    );
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(SendMessageResponse {
                            status: "error".into(),
                            detail: Some(err.to_string()),
                        }),
                    );
                }
            }
        }
    }

    match tg.send_long_message(chat_id, &payload.text, None, None).await {
        Ok(()) => (
            StatusCode::OK,
            Json(SendMessageResponse {
                status: "sent".into(),
                detail: None,
            }),
        ),
        Err(err) => {
            warn!(profile = %runner.profile_name, error = %err, "send-message failed");
            (
                StatusCode::BAD_GATEWAY,
                Json(SendMessageResponse {
                    status: "error".into(),
                    detail: Some(err.to_string()),
                }),
            )
        }
    }
}

async fn handle_send_media(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<SendMediaPayload>,
) -> (StatusCode, Json<SendMediaResponse>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMediaResponse {
                status: "forbidden".into(),
                message_id: None,
                detail: Some("invalid Host header".into()),
            }),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(SendMediaResponse {
                status: "unauthorized".into(),
                message_id: None,
                detail: Some("missing or invalid Bearer token".into()),
            }),
        );
    };

    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMediaResponse {
                status: "forbidden".into(),
                message_id: None,
                detail: Some(format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, payload.profile
                )),
            }),
        );
    }

    let kind = payload.kind.trim().to_ascii_lowercase();
    if kind != "photo" && kind != "document" && kind != "video" {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMediaResponse {
                status: "bad_request".into(),
                message_id: None,
                detail: Some("kind must be 'photo', 'document', or 'video'".into()),
            }),
        );
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(SendMediaResponse {
                status: "not_found".into(),
                message_id: None,
                detail: Some(format!("profile '{}' is not active", payload.profile)),
            }),
        );
    };

    // Expand & canonicalize target path, then enforce forbidden prefixes + profile workspace roots
    let expanded = match expand_tilde_str(&payload.path) {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(SendMediaResponse {
                    status: "bad_request".into(),
                    message_id: None,
                    detail: Some(format!("invalid path: {err}")),
                }),
            );
        }
    };
    let canon = match std::fs::canonicalize(&expanded) {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(SendMediaResponse {
                    status: "bad_request".into(),
                    message_id: None,
                    detail: Some(format!("media path cannot be resolved: {err}")),
                }),
            );
        }
    };
    if !canon.is_file() {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMediaResponse {
                status: "bad_request".into(),
                message_id: None,
                detail: Some("media path must be a regular file".into()),
            }),
        );
    }
    if let Err(err) = check_workspace_not_forbidden(&canon, &state.config.forbidden_prefixes) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMediaResponse {
                status: "forbidden".into(),
                message_id: None,
                detail: Some(err.to_string()),
            }),
        );
    }

    let mut allowed_roots: Vec<PathBuf> = Vec::new();
    if let Ok(ws_exp) = expand_tilde_str(&runner.profile_cfg.workspace) {
        if let Ok(ws_canon) = std::fs::canonicalize(&ws_exp) {
            allowed_roots.push(ws_canon);
        }
    }
    for root_str in &runner.profile_cfg.allowed_workspace_roots {
        if let Ok(root_exp) = expand_tilde_str(root_str) {
            if let Ok(root_canon) = std::fs::canonicalize(&root_exp) {
                if !allowed_roots.contains(&root_canon) {
                    allowed_roots.push(root_canon);
                }
            }
        }
    }

    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return (
            StatusCode::FORBIDDEN,
            Json(SendMediaResponse {
                status: "forbidden".into(),
                message_id: None,
                detail: Some("media path is outside profile workspace or allowed_workspace_roots".into()),
            }),
        );
    }

    let max_bytes = if kind == "video" {
        MAX_VIDEO_UPLOAD_BYTES
    } else {
        MAX_ATTACHMENT_BYTES
    };
    match tokio::fs::metadata(&canon).await {
        Ok(meta) if meta.len() > max_bytes => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(SendMediaResponse {
                    status: "payload_too_large".into(),
                    message_id: None,
                    detail: Some(format!(
                        "media file exceeds {} MiB cap ({} bytes)",
                        max_bytes / (1024 * 1024),
                        meta.len()
                    )),
                }),
            );
        }
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(SendMediaResponse {
                    status: "bad_request".into(),
                    message_id: None,
                    detail: Some(format!("failed to stat media file: {err}")),
                }),
            );
        }
        Ok(_) => {}
    }

    // Validate optional video thumbnail with the exact same confinement & size checks.
    let canon_thumb: Option<PathBuf> = if let Some(ref thumb_raw) = payload.thumbnail {
        let thumb_exp = match expand_tilde_str(thumb_raw) {
            Ok(p) => p,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(SendMediaResponse {
                        status: "bad_request".into(),
                        message_id: None,
                        detail: Some(format!("invalid thumbnail path: {err}")),
                    }),
                );
            }
        };
        let thumb_canon = match std::fs::canonicalize(&thumb_exp) {
            Ok(p) => p,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(SendMediaResponse {
                        status: "bad_request".into(),
                        message_id: None,
                        detail: Some(format!("thumbnail path cannot be resolved: {err}")),
                    }),
                );
            }
        };
        if !thumb_canon.is_file() {
            return (
                StatusCode::BAD_REQUEST,
                Json(SendMediaResponse {
                    status: "bad_request".into(),
                    message_id: None,
                    detail: Some("thumbnail path must be a regular file".into()),
                }),
            );
        }
        if let Err(err) =
            check_workspace_not_forbidden(&thumb_canon, &state.config.forbidden_prefixes)
        {
            return (
                StatusCode::FORBIDDEN,
                Json(SendMediaResponse {
                    status: "forbidden".into(),
                    message_id: None,
                    detail: Some(err.to_string()),
                }),
            );
        }
        if !allowed_roots.iter().any(|root| thumb_canon.starts_with(root)) {
            return (
                StatusCode::FORBIDDEN,
                Json(SendMediaResponse {
                    status: "forbidden".into(),
                    message_id: None,
                    detail: Some(
                        "thumbnail path is outside profile workspace or allowed_workspace_roots"
                            .into(),
                    ),
                }),
            );
        }
        match tokio::fs::metadata(&thumb_canon).await {
            Ok(meta) if meta.len() > MAX_VIDEO_THUMBNAIL_BYTES => {
                return (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    Json(SendMediaResponse {
                        status: "payload_too_large".into(),
                        message_id: None,
                        detail: Some(format!(
                            "thumbnail file exceeds 200 KiB Telegram cap ({} bytes)",
                            meta.len()
                        )),
                    }),
                );
            }
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(SendMediaResponse {
                        status: "bad_request".into(),
                        message_id: None,
                        detail: Some(format!("failed to stat thumbnail file: {err}")),
                    }),
                );
            }
            Ok(_) => {}
        }
        Some(thumb_canon)
    } else {
        None
    };

    let chat_id = if let Some(cid) = payload.chat_id {
        if !state.config.allowed_users.contains(&cid) {
            return (
                StatusCode::FORBIDDEN,
                Json(SendMediaResponse {
                    status: "forbidden".into(),
                    message_id: None,
                    detail: Some("chat_id is not in allowed_telegram_user_ids".into()),
                }),
            );
        }
        cid
    } else if let Some(default_cid) = runner
        .profile_cfg
        .telegram
        .as_ref()
        .and_then(|t| t.default_chat_id)
    {
        default_cid
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMediaResponse {
                status: "bad_request".into(),
                message_id: None,
                detail: Some("profile has no telegram.default_chat_id and no chat_id provided".into()),
            }),
        );
    };

    let Some(ref tg) = runner.tg else {
        return (
            StatusCode::BAD_REQUEST,
            Json(SendMediaResponse {
                status: "bad_request".into(),
                message_id: None,
                detail: Some(format!("profile '{}' has no configured Telegram client", payload.profile)),
            }),
        );
    };

    let send_res = if kind == "photo" {
        tg.send_photo(chat_id, &canon, payload.caption.as_deref()).await
    } else if kind == "video" {
        tg.send_video(
            chat_id,
            &canon,
            payload.caption.as_deref(),
            canon_thumb.as_deref(),
        )
        .await
    } else {
        tg.send_document(chat_id, &canon, payload.caption.as_deref()).await
    };

    match send_res {
        Ok(msg) => (
            StatusCode::OK,
            Json(SendMediaResponse {
                status: "sent".into(),
                message_id: Some(msg.message_id),
                detail: None,
            }),
        ),
        Err(err) => {
            warn!(profile = %runner.profile_name, error = %err, "send-media failed");
            (
                StatusCode::BAD_GATEWAY,
                Json(SendMediaResponse {
                    status: "error".into(),
                    message_id: None,
                    detail: Some(err.to_string()),
                }),
            )
        }
    }
}

async fn handle_run_schedule(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<RunSchedulePayload>,
) -> (StatusCode, Json<serde_json::Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "status": "forbidden", "detail": "invalid Host header" })),
        );
    }

    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "status": "unauthorized", "detail": "missing or invalid Bearer token" })),
        );
    };

    let sched = match state.db.get_schedule(payload.schedule_id.clone()).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "status": "not_found",
                    "detail": format!("schedule '{}' not found", payload.schedule_id)
                })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "status": "error", "detail": err.to_string() })),
            );
        }
    };

    if !token_cfg.profiles.iter().any(|p| p == &sched.profile_name) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "status": "forbidden",
                "detail": format!("token '{}' not scoped for profile '{}'", token_cfg.name, sched.profile_name)
            })),
        );
    }

    match crate::schedules::run_schedule_by_id(&state.config, &state.db, &state.runners, &sched.id).await {
        Ok(outcome) => {
            let code = if outcome.status == "error" || outcome.status == "missing_profile" {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::OK
            };
            (code, Json(serde_json::to_value(&outcome).unwrap_or_default()))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "status": "error", "detail": err.to_string() })),
        ),
    }
}

fn token_allows_heal_control(
    token_cfg: &HttpTokenConfig,
    target_profile: Option<&str>,
) -> bool {
    let has_delegate = token_cfg.targets.iter().any(|t| t == "delegate");
    if !has_delegate {
        return false;
    }
    match target_profile {
        Some(prof) => token_cfg.profiles.iter().any(|p| p == prof),
        None => !token_cfg.profiles.is_empty(),
    }
}

async fn handle_heal_status(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "forbidden", "detail": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "status": "unauthorized", "detail": "missing or invalid Bearer token" })),
        );
    };
    let target_profile = crate::self_heal::resolve_self_heal_target_profile(&state.config);
    if !token_allows_heal_control(token_cfg, target_profile.as_deref()) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "status": "forbidden",
                "detail": format!("token '{}' not scoped for self-heal control", token_cfg.name)
            })),
        );
    }
    match crate::self_heal::collect_heal_status(&state.config, &state.db).await {
        Ok(report) => (StatusCode::OK, Json(serde_json::to_value(&report).unwrap_or_default())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "detail": err.to_string() })),
        ),
    }
}

async fn handle_heal_on(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "forbidden", "detail": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "status": "unauthorized", "detail": "missing or invalid Bearer token" })),
        );
    };
    let target_profile = crate::self_heal::resolve_self_heal_target_profile(&state.config);
    if !token_allows_heal_control(token_cfg, target_profile.as_deref()) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "status": "forbidden",
                "detail": format!("token '{}' not scoped for self-heal control", token_cfg.name)
            })),
        );
    }
    if let Err(err) = crate::self_heal::clear_kill_switch(&state.db).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "detail": err.to_string() })),
        );
    }
    match crate::self_heal::effective_self_heal_mode(&state.config, &state.db).await {
        Ok(effective) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "effective_mode": effective.as_str(),
                "configured_mode": state.config.raw.self_heal.mode.as_str(),
            })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "detail": err.to_string() })),
        ),
    }
}

async fn handle_heal_off(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "forbidden", "detail": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "status": "unauthorized", "detail": "missing or invalid Bearer token" })),
        );
    };
    let target_profile = crate::self_heal::resolve_self_heal_target_profile(&state.config);
    if !token_allows_heal_control(token_cfg, target_profile.as_deref()) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "status": "forbidden",
                "detail": format!("token '{}' not scoped for self-heal control", token_cfg.name)
            })),
        );
    }
    match crate::self_heal::set_kill_switch_off(&state.db).await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "effective_mode": "off",
                "kill_switch": "off",
            })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "detail": err.to_string() })),
        ),
    }
}

async fn handle_heal_run(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<HealRunPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "forbidden", "detail": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "status": "unauthorized", "detail": "missing or invalid Bearer token" })),
        );
    };
    let card_id = payload.card_id.trim();
    if card_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "status": "bad_request", "detail": "card_id must not be empty" })),
        );
    }
    let target_profile = crate::self_heal::resolve_self_heal_target_profile(&state.config);
    if !token_allows_heal_control(token_cfg, target_profile.as_deref()) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "status": "forbidden",
                "detail": format!("token '{}' not scoped for self-heal control", token_cfg.name)
            })),
        );
    }
    let Some(runner) = target_profile
        .as_deref()
        .and_then(|p| state.runners.get(p))
        .or_else(|| state.runners.values().next())
    else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "unavailable", "detail": "no active profile runner registered" })),
        );
    };

    let dispatcher = crate::self_heal::SelfHealDispatcher::new(
        Arc::clone(&state.config),
        state.db.clone(),
        Arc::clone(&state.runners),
        Arc::clone(&runner.jobs),
    );
    match dispatcher.run_card_now(card_id).await {
        Ok(outcome) => {
            let code = if outcome.status == "dispatched" {
                StatusCode::ACCEPTED
            } else {
                StatusCode::CONFLICT
            };
            (code, Json(serde_json::to_value(&outcome).unwrap_or_default()))
        }
        Err(err) => {
            let msg = err.to_string();
            let code = if msg.contains("not found") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "status": "error", "detail": msg })))
        }
    }
}

/// Evaluate whether `now_utc` falls inside `[quiet_start, quiet_end)` in `tz_name` (e.g. `America/Chicago`).
/// Returns `Some(deliver_after_unix)` if currently in quiet hours.
pub fn quiet_hours_defer_until(
    tz_name: &str,
    quiet_start: &str,
    quiet_end: &str,
    now_utc: chrono::DateTime<chrono::Utc>,
) -> Option<i64> {
    let tz: Tz = tz_name.parse().ok()?;
    let local = now_utc.with_timezone(&tz);
    let start = NaiveTime::parse_from_str(quiet_start, "%H:%M").ok()?;
    let end = NaiveTime::parse_from_str(quiet_end, "%H:%M").ok()?;
    let cur = local.time();

    let in_quiet = if start > end {
        // Overnight window e.g. 23:00 -> 05:00
        cur >= start || cur < end
    } else if start < end {
        cur >= start && cur < end
    } else {
        false
    };

    if !in_quiet {
        return None;
    }

    let secs_until_end = if cur < end {
        (end.num_seconds_from_midnight() - cur.num_seconds_from_midnight()) as i64
    } else {
        (86_400 - cur.num_seconds_from_midnight() + end.num_seconds_from_midnight()) as i64
    };
    Some(now_utc.timestamp() + secs_until_end.max(60))
}

fn clean_no_reply_token(token: &str) -> &str {
    token.trim().trim_matches(|c: char| {
        matches!(
            c,
            '`' | '*' | '_' | '"' | '\'' | '.' | ',' | '!' | ';' | ':' | '(' | ')' | '>' | '-'
        )
    })
}

fn is_no_reply_sentinel_word(word: &str) -> bool {
    word.eq_ignore_ascii_case("NO_REPLY")
        || word.eq_ignore_ascii_case("SKIP_NOTIFY")
        || word.eq_ignore_ascii_case("HEARTBEAT_OK")
}

/// Returns `true` when `text` is empty/whitespace or consists exclusively of one or more
/// `NO_REPLY` / `SKIP_NOTIFY` / `HEARTBEAT_OK` sentinels (including repeated multi-chunk lines
/// such as `"NO_REPLY\n\n\nNO_REPLY\n"`, punctuation/parentheses like `"(NO_REPLY)"` / `"NO_REPLY!"`,
/// list/quote prefixes like `"- NO_REPLY"` / `"> NO_REPLY"`, or markdown code fences).
/// Returns `false` if any substantive non-sentinel text is present or if only punctuation remains.
pub fn is_no_reply(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let mut saw_sentinel = false;
    for raw_tok in t.split_whitespace() {
        let cleaned = clean_no_reply_token(raw_tok);
        if cleaned.is_empty() {
            // Pure formatting/wrapper token (e.g. `-`, `>`, ```` ``` ````); keep scanning.
            continue;
        }
        if is_no_reply_sentinel_word(cleaned) {
            saw_sentinel = true;
        } else {
            return false;
        }
    }
    saw_sentinel
}

fn token_allows_approval_write(token_cfg: &HttpTokenConfig) -> bool {
    token_cfg
        .targets
        .iter()
        .any(|t| matches!(t.as_str(), "delegate" | "isolated" | "active_chat"))
}

async fn handle_create_approval(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(payload): Json<CreateApprovalPayload>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_allows_approval_write(token_cfg) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for action approval creation",
                    token_cfg.name
                )
            })),
        );
    }
    if !token_cfg.profiles.iter().any(|p| p == &payload.profile) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, payload.profile
                )
            })),
        );
    }

    let Some(runner) = state.runners.get(&payload.profile).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("profile '{}' is not active", payload.profile) })),
        );
    };

    let Some(ref tg) = runner.tg else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!(
                    "profile '{}' has no configured Telegram client",
                    payload.profile
                )
            })),
        );
    };

    let chat_id = if let Some(cid) = payload.chat_id {
        cid
    } else if let Some(default_cid) = runner
        .profile_cfg
        .telegram
        .as_ref()
        .and_then(|t| t.default_chat_id)
    {
        default_cid
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "chat_id required (no default_chat_id configured for profile)"
            })),
        );
    };

    let input = CreateActionApprovalInput {
        profile_name: payload.profile,
        chat_id,
        handler_name: payload.handler,
        title: payload.title,
        summary: payload.summary,
        payload: payload.payload,
        buttons: payload.buttons,
        ttl_secs: payload.ttl_secs,
    };

    match create_action_approval(&state.config, &state.db, Some(tg.as_ref()), input).await {
        Ok(row) => (
            StatusCode::CREATED,
            Json(json!(ActionApprovalView::from_row(&row))),
        ),
        Err(err) => {
            let msg = err.to_string();
            let status = if msg.contains("Telegram") {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(json!({ "error": msg })))
        }
    }
}

async fn handle_list_approvals(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Query(query): Query<ApprovalsQuery>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if let Some(ref prof) = query.profile {
        if !token_cfg.profiles.iter().any(|p| p == prof) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "error": format!(
                        "token '{}' not scoped for profile '{}'",
                        token_cfg.name, prof
                    )
                })),
            );
        }
    }

    let limit = query.limit.unwrap_or(20).clamp(1, 100);
    match state
        .db
        .list_action_approvals(query.profile, query.status, limit)
        .await
    {
        Ok(rows) => {
            let scoped: Vec<ActionApprovalView> = rows
                .iter()
                .filter(|r| token_cfg.profiles.iter().any(|p| p == &r.profile_name))
                .map(ActionApprovalView::from_row)
                .collect();
            (StatusCode::OK, Json(json!({ "approvals": scoped })))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

async fn handle_cancel_approval(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    AxumPath(approval_id): AxumPath<String>,
) -> (StatusCode, Json<Value>) {
    if !check_host_header(&headers, &state.allowed_hosts) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error": "invalid Host header" })),
        );
    }
    let Some(token_cfg) = authenticate_bearer(&headers, &state.scoped_tokens) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid Bearer token" })),
        );
    };
    if !token_allows_approval_write(token_cfg) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for action approval cancellation",
                    token_cfg.name
                )
            })),
        );
    }

    let existing = match state.db.get_action_approval(approval_id.clone()).await {
        Ok(Some(row)) => row,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("approval '{approval_id}' not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            );
        }
    };

    if !token_cfg
        .profiles
        .iter()
        .any(|p| p == &existing.profile_name)
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": format!(
                    "token '{}' not scoped for profile '{}'",
                    token_cfg.name, existing.profile_name
                )
            })),
        );
    }

    match state
        .db
        .cancel_action_approval(approval_id.clone(), "Cancelled via API/CLI".to_string())
        .await
    {
        Ok(Some(cancelled)) => {
            if let Some(mid) = cancelled.message_id {
                if let Some(tg) = state
                    .runners
                    .get(&cancelled.profile_name)
                    .and_then(|r| r.tg.as_ref())
                {
                    let html = render_action_approval_cancelled_html(
                        &cancelled.title,
                        "Cancelled before approval.",
                    );
                    let _ = tg.edit_raw_html(cancelled.chat_id, mid, &html, true).await;
                }
            }
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "approval": ActionApprovalView::from_row(&cancelled),
                })),
            )
        }
        Ok(None) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": format!(
                    "approval '{approval_id}' is not pending (status: '{}')",
                    existing.status
                ),
                "status": existing.status,
            })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn serve_http(
    state: HttpState,
    bind: &str,
    max_body_bytes: usize,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    let app = build_router(state, max_body_bytes);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("failed to bind tau HTTP listener on {bind}"))?;
    info!(bind, "tau localhost HTTP API listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.changed().await;
        })
        .await?;
    Ok(())
}

/// Periodically deliver unified outbox entries (quiet-hours deferred notifications,
/// crash-recovered replies, and transient send retries).
pub async fn run_deferred_delivery_loop(
    db: Db,
    runners: Arc<HashMap<String, Arc<ProfileRunner>>>,
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    crate::outbox::run_outbox_loop(db, runners, shutdown_rx).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TauConfig;
    use crate::telegram::TelegramClient;

    fn test_config_toml(db_path: &std::path::Path, ws: &std::path::Path, q_start: &str, q_end: &str) -> String {
        format!(
            r#"
[hub]
name = "test-hub"
state_db = "{db}"
timezone = "UTC"
quiet_hours_start = "{q_start}"
quiet_hours_end = "{q_end}"

[security]
allowed_telegram_user_ids = [10001]

[backends.mock]
kind = "headless_cli"
command = "/bin/echo"

[profiles.alerts]
workspace = "{ws}"
primary_backend = "mock"

[profiles.alerts.telegram]
token_env = "TEST_BOT_TOKEN"
default_chat_id = 10001

[profiles.headless]
workspace = "{ws}"
primary_backend = "mock"
"#,
            db = db_path.display(),
            ws = ws.display(),
        )
    }

    #[tokio::test]
    async fn send_message_auth_scope_idempotency_suppression_and_quiet_hours() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();

        // Force quiet hours to cover all 24h (00:00 -> 23:59, or compute window around current UTC hour)
        let now_utc = chrono::Utc::now();
        let start_hour = (now_utc.hour() + 23) % 24;
        let end_hour = (now_utc.hour() + 2) % 24;
        let q_start = format!("{start_hour:02}:00");
        let q_end = format!("{end_hour:02}:00");

        let raw: TauConfig = toml::from_str(&test_config_toml(&db_path, &ws, &q_start, &q_end)).unwrap();
        let cfg = Arc::new(ResolvedConfig::from_raw(raw).unwrap());
        let db = Db::open(&db_path).unwrap();

        let tg = Arc::new(TelegramClient::new("bot_test".into(), "dummy".into()).unwrap());
        let alerts_runner = ProfileRunner::new(
            "alerts".into(),
            cfg.raw.profiles["alerts"].clone(),
            Arc::clone(&cfg),
            db.clone(),
            Arc::new(HashMap::new()),
            Some(tg),
        );
        let headless_runner = ProfileRunner::new(
            "headless".into(),
            cfg.raw.profiles["headless"].clone(),
            Arc::clone(&cfg),
            db.clone(),
            Arc::new(HashMap::new()),
            None,
        );

        let mut runners = HashMap::new();
        runners.insert("alerts".to_string(), alerts_runner);
        runners.insert("headless".to_string(), headless_runner);

        let token_cfg = HttpTokenConfig {
            name: "notifier".into(),
            token_env: "TEST_HTTP_TOKEN".into(),
            profiles: vec!["alerts".into(), "headless".into(), "missing".into()],
            targets: vec!["isolated".into()],
            allow_quiet_hours_override: false,
            side_effectful: false,
        };

        let state = Arc::new(HttpState {
            config: Arc::clone(&cfg),
            db: db.clone(),
            runners: Arc::new(runners),
            allowed_hosts: vec!["127.0.0.1:8787".into()],
            scoped_tokens: vec![(token_cfg, "test-secret".into())],
        });

        let make_headers = |host: &str, auth: Option<&str>| {
            let mut h = HeaderMap::new();
            h.insert("host", host.parse().unwrap());
            if let Some(a) = auth {
                h.insert("authorization", a.parse().unwrap());
            }
            h
        };

        // 1. Bad Host -> 403
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("evil.example", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::FORBIDDEN);

        // 2. Missing Bearer -> 401
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", None),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::UNAUTHORIZED);

        // 3. Out-of-scope profile -> 403
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "other".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::FORBIDDEN);

        // 4. Quiet hours override denied -> 403
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: false,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::FORBIDDEN);

        // 5. Missing runner -> 404
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "missing".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::NOT_FOUND);

        // 6. Headless profile without Telegram -> 400
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "headless".into(),
                text: "hello".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::BAD_REQUEST);

        // 7. Unauthorized chat_id -> 403
        let (code, _) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "hello".into(),
                chat_id: Some(99999),
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::FORBIDDEN);

        // 8. NO_REPLY -> 200 suppressed
        let (code, Json(resp)) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "NO_REPLY".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: None,
            }),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(resp.status, "suppressed");

        // 9. Quiet hours -> 202 deferred + idempotency duplicate on repeat
        let (code, Json(resp)) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "nightly digest ready".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: Some("msg-key-1".into()),
            }),
        )
        .await;
        assert_eq!(code, StatusCode::ACCEPTED);
        assert_eq!(resp.status, "deferred");

        let (code, Json(dup_resp)) = handle_send_message(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
            Json(SendMessagePayload {
                profile: "alerts".into(),
                text: "nightly digest ready".into(),
                chat_id: None,
                respect_quiet_hours: true,
                idempotency_key: Some("msg-key-1".into()),
            }),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(dup_resp.status, "duplicate");

        // 10. GET /usage.png enforces Host + Bearer auth and returns valid PNG bytes
        let resp_bad_host = handle_usage_png(
            State(Arc::clone(&state)),
            make_headers("evil.example:8787", Some("Bearer test-secret")),
        )
        .await;
        assert_eq!(resp_bad_host.status(), StatusCode::FORBIDDEN);

        let resp_no_auth = handle_usage_png(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", None),
        )
        .await;
        assert_eq!(resp_no_auth.status(), StatusCode::UNAUTHORIZED);

        let resp_ok = handle_usage_png(
            State(Arc::clone(&state)),
            make_headers("127.0.0.1:8787", Some("Bearer test-secret")),
        )
        .await;
        assert_eq!(resp_ok.status(), StatusCode::OK);
        assert_eq!(
            resp_ok
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/png")
        );
        let body_bytes = axum::body::to_bytes(resp_ok.into_body(), 10 * 1024 * 1024)
            .await
            .unwrap();
        assert!(body_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
