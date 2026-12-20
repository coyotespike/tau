//! A2A Peer Comms (`tau peer`) HTTP client over Tailscale / private LAN.
//!
//! Enables a `tau` hub (or agent inside `--sandbox`) to communicate with remote
//! peer `tau` hubs via scoped Bearer tokens:
//! - `GET  /health` — liveness & latency check (`tau peer ping`)
//! - `POST /board/cards` — file durable Stigmergy board cards (`tau peer card`)
//! - `POST /board/cards/{id}/comments` — append peer-tagged comments (`tau peer comment`)
//! - `GET  /board/cards/{id}` — inspect card status & latest comments (`tau peer status`)
//! - `POST /delegate` + `GET /jobs/{job_id}` — remote background delegation (`tau peer delegate`)

use std::fmt;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{PeerConfig, ResolvedConfig};

/// Redacted metadata view for `tau peer list`. Never includes secret token values.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerSummary {
    pub name: String,
    pub url: String,
    pub token_env: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_profile: Option<String>,
    pub timeout_secs: u64,
    pub token_loaded: bool,
}

/// Result of `tau peer ping <peer>`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerPingResult {
    pub peer: String,
    pub url: String,
    pub ok: bool,
    pub http_status: u16,
    pub latency_ms: u64,
    pub authenticated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<String>,
}

/// Request payload for `POST /board/cards`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerCardRequest {
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_to_peer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_to_card_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wake_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

/// Response from `POST /board/cards`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerCardCreated {
    pub card_id: String,
    pub status: String,
    #[serde(default)]
    pub origin: Option<String>,
}

/// Response from `POST /board/cards/{id}/comments`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerCommentResult {
    pub ok: bool,
    pub card_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

/// Response from `GET /board/cards/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerCardStatus {
    pub card_id: String,
    pub title: String,
    #[serde(default)]
    pub body: String,
    pub status: String,
    #[serde(default)]
    pub owner: String,
    #[serde(default)]
    pub priority: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub comments: Vec<String>,
    #[serde(default)]
    pub proofs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_to_peer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_to_card_id: Option<String>,
}

/// Parameters for `tau peer delegate <peer>`.
#[derive(Debug, Clone)]
pub struct PeerDelegateRequest {
    pub prompt: String,
    pub profile: Option<String>,
    pub workspace: Option<String>,
    pub backend: Option<String>,
    /// Optional model passed through to the remote hub's `POST /delegate`.
    pub model: Option<String>,
    pub notify: bool,
    pub wait: bool,
}

/// Result of `tau peer delegate <peer>` (either initial acceptance or final polled state).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PeerDelegateResult {
    pub peer: String,
    pub profile: String,
    pub job_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub waited: bool,
}

/// Snapshot of a remote peer background job (`GET /jobs/{job_id}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerJobStatus {
    pub job_id: String,
    pub status: String,
    pub summary: Option<String>,
    pub error: Option<String>,
}

/// Authenticated HTTP client for a single configured peer hub.
pub struct PeerClient {
    peer_name: String,
    peer: PeerConfig,
    token: Option<String>,
    client: reqwest::Client,
}

impl fmt::Debug for PeerClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerClient")
            .field("peer_name", &self.peer_name)
            .field("url", &self.peer.url)
            .field("token_env", &self.peer.token_env)
            .field("token_loaded", &self.token.is_some())
            .field("default_profile", &self.peer.default_profile)
            .field("timeout_secs", &self.peer.timeout_secs)
            .finish()
    }
}

impl PeerClient {
    /// Construct a `PeerClient` from `ResolvedConfig` for peer `peer_name`.
    pub fn from_config(cfg: &ResolvedConfig, peer_name: &str) -> Result<Self> {
        let peer = cfg.peer(peer_name)?.clone();
        let token = cfg.peer_token_opt(peer_name);
        Self::new(peer_name.to_string(), peer, token)
    }

    /// Construct a `PeerClient` directly from a `PeerConfig` and optional resolved Bearer token.
    pub fn new(peer_name: String, mut peer: PeerConfig, token: Option<String>) -> Result<Self> {
        peer.url = normalize_peer_url(&peer.url)?;
        let timeout = Duration::from_secs(peer.timeout_secs.max(1));
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .context("failed to build peer HTTP client")?;
        let token = token.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        Ok(Self {
            peer_name,
            peer,
            token,
            client,
        })
    }

    pub fn peer_name(&self) -> &str {
        &self.peer_name
    }

    pub fn base_url(&self) -> &str {
        &self.peer.url
    }

    fn require_token(&self) -> Result<&str> {
        self.token.as_deref().with_context(|| {
            format!(
                "missing Bearer token for peer '{}' (env '{}' not found in gateway_secrets_file or process env)",
                self.peer_name, self.peer.token_env
            )
        })
    }

    /// Call `GET {peer.url}/health` and measure round-trip latency.
    pub async fn ping(&self) -> Result<PeerPingResult> {
        let url = format!("{}/health", self.peer.url);
        let mut req = self.client.get(&url);
        if let Some(tok) = self.token.as_deref() {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }

        let started = Instant::now();
        let resp = req
            .send()
            .await
            .with_context(|| format!("failed to reach peer '{}' at {url}", self.peer_name))?;
        let latency_ms = started.elapsed().as_millis() as u64;
        let status = resp.status();
        let http_status = status.as_u16();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            bail!(
                "peer '{}' health check failed (HTTP {}): {}",
                self.peer_name,
                http_status,
                text
            );
        }

        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("peer '{}' returned non-JSON from /health", self.peer_name))?;
        let ok = parsed.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let hub = parsed
            .get("hub")
            .and_then(Value::as_str)
            .map(str::to_string);
        let paused = parsed.get("paused").and_then(Value::as_bool);
        let profiles = parsed
            .get("profiles")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let authenticated = hub.is_some();

        Ok(PeerPingResult {
            peer: self.peer_name.clone(),
            url,
            ok,
            http_status,
            latency_ms,
            authenticated,
            hub,
            paused,
            profiles,
        })
    }

    /// Call `POST {peer.url}/board/cards` to file a durable card on the remote peer's board.
    pub async fn create_card(&self, req: &PeerCardRequest) -> Result<PeerCardCreated> {
        if req.title.trim().is_empty() {
            bail!("card title must not be empty");
        }
        let token = self.require_token()?;
        let url = format!("{}/board/cards", self.peer.url);

        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {token}"))
            .json(req)
            .send()
            .await
            .with_context(|| format!("failed POST to {url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "peer '{}' create card failed (HTTP {}): {}",
                self.peer_name,
                status.as_u16(),
                text
            );
        }

        serde_json::from_str::<PeerCardCreated>(&text)
            .with_context(|| format!("invalid JSON from {url}: {text}"))
    }

    /// Call `POST {peer.url}/board/cards/{card_id}/comments`.
    pub async fn comment_card(
        &self,
        card_id: &str,
        body: &str,
        author: Option<&str>,
    ) -> Result<PeerCommentResult> {
        let clean_id = validate_path_segment("card_id", card_id)?;
        if body.trim().is_empty() {
            bail!("comment body must not be empty");
        }
        let token = self.require_token()?;
        let url = format!("{}/board/cards/{clean_id}/comments", self.peer.url);

        let mut payload = json!({ "body": body });
        if let Some(a) = author.map(str::trim).filter(|s| !s.is_empty()) {
            payload["author"] = json!(a);
        }

        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {token}"))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed POST to {url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "peer '{}' comment card '{}' failed (HTTP {}): {}",
                self.peer_name,
                clean_id,
                status.as_u16(),
                text
            );
        }

        serde_json::from_str::<PeerCommentResult>(&text)
            .with_context(|| format!("invalid JSON from {url}: {text}"))
    }

    /// Call `GET {peer.url}/board/cards/{card_id}`.
    pub async fn get_card_status(&self, card_id: &str) -> Result<PeerCardStatus> {
        let clean_id = validate_path_segment("card_id", card_id)?;
        let token = self.require_token()?;
        let url = format!("{}/board/cards/{clean_id}", self.peer.url);

        let resp = self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await
            .with_context(|| format!("failed GET to {url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "peer '{}' get card '{}' failed (HTTP {}): {}",
                self.peer_name,
                clean_id,
                status.as_u16(),
                text
            );
        }

        serde_json::from_str::<PeerCardStatus>(&text)
            .with_context(|| format!("invalid JSON from {url}: {text}"))
    }

    /// Call `POST {peer.url}/delegate` and optionally poll `GET {peer.url}/jobs/{job_id}` until completion.
    pub async fn delegate(&self, req: &PeerDelegateRequest) -> Result<PeerDelegateResult> {
        if req.prompt.trim().is_empty() {
            bail!("delegate prompt must not be empty");
        }
        let target_profile = req
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.peer
                    .default_profile
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .with_context(|| {
                format!(
                    "no --profile specified and peer '{}' has no default_profile configured",
                    self.peer_name
                )
            })?
            .to_string();

        let token = self.require_token()?;
        let url = format!("{}/delegate", self.peer.url);
        let payload = json!({
            "profile": target_profile,
            "prompt": req.prompt,
            "workspace": req.workspace,
            "backend": req.backend,
            "model": req.model,
            "notify": req.notify,
        });

        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {token}"))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed POST to {url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "peer '{}' delegate failed (HTTP {}): {}",
                self.peer_name,
                status.as_u16(),
                text
            );
        }

        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("invalid JSON from {url}: {text}"))?;
        let job_id = parsed
            .get("job_id")
            .and_then(Value::as_str)
            .context("missing job_id in /delegate response")?
            .to_string();
        let initial_status = parsed
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("queued")
            .to_string();
        let initial_detail = parsed
            .get("detail")
            .and_then(Value::as_str)
            .map(str::to_string);

        if !req.wait {
            return Ok(PeerDelegateResult {
                peer: self.peer_name.clone(),
                profile: target_profile,
                job_id,
                status: initial_status,
                detail: initial_detail,
                summary: None,
                error: None,
                waited: false,
            });
        }

        let clean_job_id = validate_path_segment("job_id", &job_id)?;
        let poll_url = format!("{}/jobs/{clean_job_id}", self.peer.url);
        loop {
            tokio::time::sleep(Duration::from_millis(250)).await;
            let poll_resp = self
                .client
                .get(&poll_url)
                .header("Authorization", format!("Bearer {token}"))
                .send()
                .await
                .with_context(|| format!("failed GET to {poll_url}"))?;
            let poll_status = poll_resp.status();
            let poll_text = poll_resp.text().await.unwrap_or_default();
            if !poll_status.is_success() {
                bail!(
                    "peer '{}' job poll '{}' failed (HTTP {}): {}",
                    self.peer_name,
                    clean_job_id,
                    poll_status.as_u16(),
                    poll_text
                );
            }
            let job_val: Value = serde_json::from_str(&poll_text)
                .with_context(|| format!("invalid JSON from {poll_url}: {poll_text}"))?;
            let st = job_val
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("");
            if matches!(
                st,
                "completed" | "failed" | "cancelled" | "timed_out" | "interrupted"
            ) {
                return Ok(PeerDelegateResult {
                    peer: self.peer_name.clone(),
                    profile: target_profile,
                    job_id,
                    status: st.to_string(),
                    detail: None,
                    summary: job_val
                        .get("summary")
                        .or_else(|| job_val.get("result_preview"))
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    error: job_val
                        .get("error")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    waited: true,
                });
            }
        }
    }

    /// Fetch the current status of a remote peer job (`GET {peer.url}/jobs/{job_id}`).
    pub async fn get_job_status(&self, job_id: &str) -> Result<PeerJobStatus> {
        let token = self.require_token()?;
        let clean_job_id = validate_path_segment("job_id", job_id)?;
        let poll_url = format!("{}/jobs/{clean_job_id}", self.peer.url);
        let resp = self
            .client
            .get(&poll_url)
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await
            .with_context(|| format!("failed GET to {poll_url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "peer '{}' job status '{}' failed (HTTP {}): {}",
                self.peer_name,
                clean_job_id,
                status.as_u16(),
                text
            );
        }
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("invalid JSON from {poll_url}: {text}"))?;
        let st = val
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let summary = val
            .get("summary")
            .or_else(|| val.get("result_preview"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let error = val
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(PeerJobStatus {
            job_id: clean_job_id.to_string(),
            status: st,
            summary,
            error,
        })
    }
}

/// Collect redacted summaries for all configured `[peers.*]` entries.
pub fn list_peers(cfg: &ResolvedConfig) -> Vec<PeerSummary> {
    cfg.raw
        .peers
        .iter()
        .map(|(name, peer)| PeerSummary {
            name: name.clone(),
            url: peer.url.clone(),
            token_env: peer.token_env.clone(),
            default_profile: peer.default_profile.clone(),
            timeout_secs: peer.timeout_secs,
            token_loaded: cfg.has_peer_token(peer),
        })
        .collect()
}

pub fn format_peer_list(peers: &[PeerSummary]) -> String {
    if peers.is_empty() {
        return "No peers configured (add `[peers.<name>]` in config.toml).".to_string();
    }
    let mut out = String::new();
    for p in peers {
        let profile = p.default_profile.as_deref().unwrap_or("-");
        let tok_state = if p.token_loaded { "loaded" } else { "MISSING" };
        out.push_str(&format!(
            "{}  url={}  default_profile={}  timeout={}s  token={}({})\n",
            p.name, p.url, profile, p.timeout_secs, p.token_env, tok_state
        ));
    }
    out.trim_end().to_string()
}

pub fn format_peer_ping(res: &PeerPingResult) -> String {
    let state = if res.ok { "OK" } else { "UNHEALTHY" };
    let mut line = format!(
        "peer={} status={} http={} latency={}ms",
        res.peer, state, res.http_status, res.latency_ms
    );
    if let Some(ref hub) = res.hub {
        line.push_str(&format!(" hub={hub}"));
    }
    if let Some(paused) = res.paused {
        line.push_str(&format!(" paused={paused}"));
    }
    if !res.profiles.is_empty() {
        line.push_str(&format!(" profiles=[{}]", res.profiles.join(",")));
    }
    line
}

pub fn format_peer_card_status(card: &PeerCardStatus) -> String {
    let mut out = format!(
        "{} [{}] ({}) {}\n",
        card.card_id, card.status, card.priority, card.title
    );
    if !card.owner.trim().is_empty() {
        out.push_str(&format!("  owner:  {}\n", card.owner));
    }
    if let Some(ref origin) = card.origin {
        out.push_str(&format!("  origin: {origin}\n"));
    }
    if !card.labels.is_empty() {
        out.push_str(&format!("  labels: {}\n", card.labels.join(", ")));
    }
    if !card.body.trim().is_empty() {
        out.push_str(&format!("  body:   {}\n", card.body.trim()));
    }
    if !card.comments.is_empty() {
        out.push_str(&format!("  comments ({}):\n", card.comments.len()));
        for c in card.comments.iter().rev().take(5).rev() {
            out.push_str(&format!("    - {c}\n"));
        }
    }
    out.trim_end().to_string()
}

pub fn format_peer_delegate(res: &PeerDelegateResult) -> String {
    let mut out = format!(
        "peer={} profile={} job_id={} status={}",
        res.peer, res.profile, res.job_id, res.status
    );
    if let Some(ref sum) = res.summary {
        if !sum.trim().is_empty() {
            out.push_str(&format!("\nsummary: {}", sum.trim()));
        }
    }
    if let Some(ref err) = res.error {
        if !err.trim().is_empty() {
            out.push_str(&format!("\nerror: {}", err.trim()));
        }
    }
    out
}

/// Normalize a peer base URL (`http://` or `https://`, trimming whitespace and trailing `/`).
pub fn normalize_peer_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains(char::is_whitespace)
        || (!trimmed.starts_with("http://") && !trimmed.starts_with("https://"))
    {
        bail!("peer url must start with http:// or https:// with no whitespace (got '{raw}')");
    }
    let normalized = trimmed.trim_end_matches('/').to_string();
    let after_scheme = normalized
        .strip_prefix("http://")
        .or_else(|| normalized.strip_prefix("https://"))
        .unwrap_or("");
    if after_scheme.is_empty() || after_scheme.starts_with('/') {
        bail!("peer url must include a host (got '{raw}')");
    }
    Ok(normalized)
}

fn validate_path_segment<'a>(field: &str, raw: &'a str) -> Result<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains(char::is_whitespace)
    {
        bail!("invalid {field} '{raw}'");
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_peer_url_strips_trailing_slash_and_rejects_invalid_schemes() {
        assert_eq!(
            normalize_peer_url("http://100.64.0.2:7780/").unwrap(),
            "http://100.64.0.2:7780"
        );
        assert_eq!(
            normalize_peer_url("  https://peer-alpha.example.ts.net/// ").unwrap(),
            "https://peer-alpha.example.ts.net"
        );
        assert!(normalize_peer_url("ftp://100.64.0.2:7780").is_err());
        assert!(normalize_peer_url("http://").is_err());
        assert!(normalize_peer_url("http://100.64.0.2:7780 bad").is_err());
    }

    #[test]
    fn peer_client_debug_never_leaks_secret_token() {
        let client = PeerClient::new(
            "peer-alpha".to_string(),
            PeerConfig {
                url: "http://100.64.0.2:7780".to_string(),
                token_env: "TAU_PEER_ALPHA_TOKEN".to_string(),
                default_profile: Some("worker".to_string()),
                timeout_secs: 15,
            },
            Some("super-secret-value-12345".to_string()),
        )
        .unwrap();
        let dbg = format!("{client:?}");
        assert!(!dbg.contains("super-secret-value-12345"));
        assert!(dbg.contains("token_loaded: true"));
    }

    #[test]
    fn validate_path_segment_rejects_traversal() {
        assert_eq!(validate_path_segment("card_id", "card-1234abcd").unwrap(), "card-1234abcd");
        assert!(validate_path_segment("card_id", "../secret").is_err());
        assert!(validate_path_segment("card_id", "card/foo").is_err());
        assert!(validate_path_segment("card_id", "card?x=1").is_err());
        assert!(validate_path_segment("card_id", "").is_err());
    }
}
