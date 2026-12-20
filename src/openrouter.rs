//! OpenRouter backends driven through Claude Code's documented LLM-gateway channel.
//!
//! A `claude_stream_json` backend with an `[backends.<id>.openrouter]` table runs the official
//! `claude` CLI against OpenRouter's Anthropic-compatible endpoint, so the model gets Claude
//! Code's real tools (shell, file edits, web) under tau's managed permission plans. tau expands
//! the table into Claude Code's documented env vars only (`ANTHROPIC_BASE_URL`,
//! `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`/`ANTHROPIC_DEFAULT_*_MODEL`,
//! `CLAUDE_CODE_SUBAGENT_MODEL`, `CLAUDE_CODE_EXTRA_BODY`), pinning:
//! - the exact model slug for every Claude Code model alias (main, background, subagents), and
//! - OpenRouter provider routing (`provider.order` + `allow_fallbacks = false`) so OpenRouter
//!   can never silently route to a different checkpoint or host.
//!
//! The API key is read from `gateway_secrets_file` (or tau's own env) and injected only into
//! this backend's child env; it is never written to disk or logged.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::json;

pub const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api";
pub const DEFAULT_OPENROUTER_KEY_ENV: &str = "OPENROUTER_API_KEY";
/// Output-token ceiling applied to `tau doctor --probe-instructions` canary turns.
pub const PROBE_MAX_OUTPUT_TOKENS: u32 = 200;

/// Claude Code model env vars that must all resolve to the pinned slug so no alias, background
/// task, or subagent can fall back to an Anthropic model (or any other OpenRouter model).
const MODEL_ENV_VARS: [&str; 7] = [
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
];

/// `[backends.<id>.openrouter]`: pin one OpenRouter model + provider route for a Claude Code backend.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenRouterConfig {
    /// Exact OpenRouter model slug (e.g. `deepseek/deepseek-v4.1-flash-1214`). Floating `~`
    /// aliases, `openrouter/auto`, and `@preset/` slugs are rejected.
    pub model: String,
    /// Provider slugs OpenRouter may use, in order (sent as `provider.order`).
    pub provider_order: Vec<String>,
    /// Sent as `provider.allow_fallbacks` (default `false`: only `provider_order` may serve).
    #[serde(default)]
    pub allow_fallbacks: bool,
    /// Sent as `provider.require_parameters` (default `true`: providers must support tools etc.).
    #[serde(default = "default_true")]
    pub require_parameters: bool,
    /// Secret name holding the OpenRouter API key (default `OPENROUTER_API_KEY`).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Anthropic-compatible base URL (default `https://openrouter.ai/api`; Claude Code appends `/v1/messages`).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional `CLAUDE_CODE_MAX_OUTPUT_TOKENS` ceiling for every turn on this backend.
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    /// Pinned provider order for other slugs chosen via `--model` / `/backend` (slug -> providers).
    /// Unlisted slugs get a route resolved once from OpenRouter's endpoints list and cached.
    #[serde(default)]
    pub model_providers: BTreeMap<String, Vec<String>>,
}

fn default_true() -> bool {
    true
}

impl OpenRouterConfig {
    pub fn key_env(&self) -> &str {
        self.api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_OPENROUTER_KEY_ENV)
    }

    pub fn effective_base_url(&self) -> &str {
        self.base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_OPENROUTER_BASE_URL)
    }

    /// The `CLAUDE_CODE_EXTRA_BODY` JSON merged into every Messages request body.
    pub fn extra_body(&self) -> serde_json::Value {
        json!({
            "provider": {
                "order": self.provider_order,
                "allow_fallbacks": self.allow_fallbacks,
                "require_parameters": self.require_parameters,
            }
        })
    }

    /// Reject configs that would let OpenRouter swap the model or route unpinned.
    pub fn validate(&self, backend_id: &str) -> Result<()> {
        let model = self.model.trim();
        if model.is_empty() || model != self.model {
            bail!("backend '{backend_id}': openrouter.model must be a non-empty exact slug");
        }
        if model.starts_with('~')
            || model.starts_with("openrouter/")
            || model.contains("@preset/")
            || !model.contains('/')
            || model.chars().any(char::is_whitespace)
        {
            bail!(
                "backend '{backend_id}': openrouter.model '{model}' is not an exact vendor/model slug (floating `~` aliases, openrouter/auto and presets are not allowed)"
            );
        }
        if self.provider_order.is_empty()
            || self
                .provider_order
                .iter()
                .any(|p| p.trim().is_empty() || p.trim() != p)
        {
            bail!(
                "backend '{backend_id}': openrouter.provider_order must list at least one provider slug (e.g. [\"deepseek\"])"
            );
        }
        let base = self.effective_base_url();
        if !base.starts_with("https://") {
            bail!("backend '{backend_id}': openrouter.base_url must be https");
        }
        if base.trim_end_matches('/').ends_with("/v1") {
            bail!(
                "backend '{backend_id}': openrouter.base_url must not end in /v1 (Claude Code appends /v1/messages)"
            );
        }
        if self.max_output_tokens == Some(0) {
            bail!("backend '{backend_id}': openrouter.max_output_tokens must be > 0");
        }
        Ok(())
    }

    /// Overlay Claude Code's documented gateway env vars onto `env` (callers refuse to spawn when
    /// the key is missing; see `ResolvedConfig::build_child_env`).
    pub fn apply_env(&self, env: &mut BTreeMap<String, String>, api_key: Option<&str>) {
        env.insert(
            "ANTHROPIC_BASE_URL".to_string(),
            self.effective_base_url().trim_end_matches('/').to_string(),
        );
        env.insert(
            "ANTHROPIC_AUTH_TOKEN".to_string(),
            api_key.unwrap_or_default().to_string(),
        );
        // Must be explicitly empty so Claude Code authenticates with the Bearer token only.
        env.insert("ANTHROPIC_API_KEY".to_string(), String::new());
        for var in MODEL_ENV_VARS {
            env.insert(var.to_string(), self.model.clone());
        }
        env.insert(
            "CLAUDE_CODE_EXTRA_BODY".to_string(),
            self.extra_body().to_string(),
        );
        env.insert(
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string(),
            "1".to_string(),
        );
        if let Some(max) = self.max_output_tokens {
            env.insert("CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(), max.to_string());
        }
    }
}

/// Cap a probe/canary turn: clamp output tokens and disable extended thinking so a short answer
/// fits under the cap.
pub fn apply_probe_caps(env: &mut BTreeMap<String, String>) {
    let cap = env
        .get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")
        .and_then(|v| v.parse::<u32>().ok())
        .map_or(PROBE_MAX_OUTPUT_TOKENS, |v| v.min(PROBE_MAX_OUTPUT_TOKENS));
    env.insert("CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(), cap.to_string());
    env.insert("MAX_THINKING_TOKENS".to_string(), "0".to_string());
    if let Some(raw) = env.get("CLAUDE_CODE_EXTRA_BODY").cloned() {
        if let Ok(serde_json::Value::Object(mut body)) = serde_json::from_str(&raw) {
            body.insert("reasoning".to_string(), json!({ "effort": "none" }));
            env.insert(
                "CLAUDE_CODE_EXTRA_BODY".to_string(),
                serde_json::Value::Object(body).to_string(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> OpenRouterConfig {
        OpenRouterConfig {
            model: "deepseek/deepseek-v4.1-flash-1214".to_string(),
            provider_order: vec!["deepseek".to_string()],
            allow_fallbacks: false,
            require_parameters: true,
            api_key_env: None,
            base_url: None,
            max_output_tokens: None,
            model_providers: BTreeMap::new(),
        }
    }

    #[test]
    fn env_pins_every_model_alias_and_provider_route() {
        let mut env = BTreeMap::new();
        cfg().apply_env(&mut env, Some("sk-or-test"));
        assert_eq!(env["ANTHROPIC_BASE_URL"], "https://openrouter.ai/api");
        assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "sk-or-test");
        assert_eq!(env["ANTHROPIC_API_KEY"], "");
        for var in MODEL_ENV_VARS {
            assert_eq!(env[var], "deepseek/deepseek-v4.1-flash-1214", "{var}");
        }
        let body: serde_json::Value =
            serde_json::from_str(&env["CLAUDE_CODE_EXTRA_BODY"]).unwrap();
        assert_eq!(
            body,
            json!({"provider": {"order": ["deepseek"], "allow_fallbacks": false, "require_parameters": true}})
        );
        assert!(!env.contains_key("CLAUDE_CODE_MAX_OUTPUT_TOKENS"));
    }

    #[test]
    fn missing_key_still_blocks_subscription_fallback() {
        let mut env = BTreeMap::new();
        cfg().apply_env(&mut env, None);
        assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "");
        assert_eq!(env["ANTHROPIC_BASE_URL"], "https://openrouter.ai/api");
    }

    #[test]
    fn validate_rejects_floating_or_unpinned_routes() {
        assert!(cfg().validate("b").is_ok());
        for bad in [
            "~deepseek/deepseek-flash-latest",
            "openrouter/auto",
            "deepseek/deepseek-v4.1-flash-1214@preset/x",
            "deepseek-v4.1-flash",
            "",
        ] {
            let mut c = cfg();
            c.model = bad.to_string();
            assert!(c.validate("b").is_err(), "{bad}");
        }
        let mut c = cfg();
        c.provider_order.clear();
        assert!(c.validate("b").is_err());
        let mut c = cfg();
        c.base_url = Some("https://openrouter.ai/api/v1".to_string());
        assert!(c.validate("b").is_err());
        let mut c = cfg();
        c.base_url = Some("http://openrouter.ai/api".to_string());
        assert!(c.validate("b").is_err());
    }

    #[test]
    fn probe_caps_clamp_output_and_disable_reasoning_but_keep_route() {
        let mut env = BTreeMap::new();
        let mut c = cfg();
        c.max_output_tokens = Some(4096);
        c.apply_env(&mut env, Some("k"));
        apply_probe_caps(&mut env);
        assert_eq!(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "200");
        assert_eq!(env["MAX_THINKING_TOKENS"], "0");
        let body: serde_json::Value =
            serde_json::from_str(&env["CLAUDE_CODE_EXTRA_BODY"]).unwrap();
        assert_eq!(body["provider"]["order"], json!(["deepseek"]));
        assert_eq!(body["provider"]["allow_fallbacks"], json!(false));
        assert_eq!(body["reasoning"]["effort"], json!("none"));
    }
}
