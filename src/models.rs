//! Per-backend model choice: catalogues, validation, defaults, and delivery to each driver's
//! real CLI flags / env.
//!
//! - Claude Code (`claude_stream_json`): aliases plus full `claude-*` ids, passed as `--model`.
//! - OpenRouter (Claude Code + `[backends.<id>.openrouter]`): any slug in the cached
//!   `/api/v1/models` catalogue, delivered via the pinned model env vars and `--model`; every
//!   slug keeps a pinned `provider.order` with `allow_fallbacks = false`.
//! - Codex (`codex_jsonl`): ids from Codex's own `~/.codex/models_cache.json` (what the signed-in
//!   ChatGPT plan offers) plus backend `models = [...]`, passed as `-m`.
//! - ACP (`agy`): unchanged; live `session/set_config_option` catalogue.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::{BackendConfig, BackendKind, ProfileConfig, ResolvedConfig};

pub const OPENROUTER_MODELS_URL: &str = "https://openrouter.ai/api/v1/models";
const OPENROUTER_CATALOG_FILE: &str = "openrouter/models.json";
const OPENROUTER_ROUTES_FILE: &str = "openrouter/routes.json";
const OPENROUTER_CATALOG_TTL_SECS: u64 = 24 * 3600;
const HTTP_TIMEOUT_SECS: u64 = 20;

/// Claude Code model aliases (`claude --model <alias>`).
pub const CLAUDE_MODEL_ALIASES: [&str; 5] = ["opus", "sonnet", "haiku", "fable", "opusplan"];
/// Current full Claude model ids offered in pickers (any well-formed `claude-*` id is accepted).
pub const CLAUDE_MODEL_IDS: [&str; 4] = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-1",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Claude,
    OpenRouter,
    Codex,
    Acp,
    /// Drivers without a model flag (e.g. `plain_text` wrappers).
    Fixed,
}

impl ModelFamily {
    pub fn of(b: &BackendConfig) -> Self {
        if b.kind == BackendKind::Acp {
            return Self::Acp;
        }
        match b.protocol.as_deref().unwrap_or("claude_stream_json") {
            "claude_stream_json" if b.openrouter.is_some() => Self::OpenRouter,
            "claude_stream_json" => Self::Claude,
            "codex_jsonl" => Self::Codex,
            _ => Self::Fixed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub id: String,
    pub label: String,
}

fn valid_model_charset(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 200
        && !model.starts_with('-')
        && model
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '[' | ']'))
}

fn flag_value(args: &[String], names: &[&str]) -> Option<String> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if names.contains(&a.as_str()) {
            return it.next().cloned();
        }
        for n in names {
            if let Some(v) = a.strip_prefix(&format!("{n}=")) {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn strip_flag(args: &mut Vec<String>, names: &[&str]) {
    let mut out = Vec::with_capacity(args.len());
    let mut skip_next = false;
    for a in args.drain(..) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if names.contains(&a.as_str()) {
            skip_next = true;
            continue;
        }
        if names.iter().any(|n| a.starts_with(&format!("{n}="))) {
            continue;
        }
        out.push(a);
    }
    *args = out;
}

/// The model a backend uses when nothing overrides it.
pub fn backend_default_model(b: &BackendConfig) -> Option<String> {
    match ModelFamily::of(b) {
        ModelFamily::Claude => flag_value(&b.args, &["--model"]),
        ModelFamily::OpenRouter => b.openrouter.as_ref().map(|o| o.model.clone()),
        ModelFamily::Codex => flag_value(&b.args, &["-m", "--model"]),
        ModelFamily::Acp => b.acp_model.clone(),
        ModelFamily::Fixed => None,
    }
}

/// Profile default for a backend (`[profiles.<p>.default_models]`), falling back to the backend default.
pub fn profile_default_model(profile: &ProfileConfig, backend_id: &str, b: &BackendConfig) -> Option<String> {
    profile
        .default_models
        .get(backend_id)
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .or_else(|| backend_default_model(b))
}

/// Resolve the model for one turn on `candidate`: an explicit choice only applies to the backend
/// it was chosen for (never leaks onto a failover backend), else the profile default.
pub fn resolve_turn_model(
    profile: &ProfileConfig,
    candidate: &str,
    chosen: Option<(&str, &str)>,
) -> Option<String> {
    if let Some((bid, model)) = chosen {
        if bid == candidate && !model.trim().is_empty() {
            return Some(model.trim().to_string());
        }
    }
    profile
        .default_models
        .get(candidate)
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
}

/// Put `model` on a headless driver's real CLI flags (`--model` for Claude Code, `-m` for codex).
pub fn apply_model_to_args(b: &BackendConfig, args: &mut Vec<String>, model: &str) {
    match ModelFamily::of(b) {
        ModelFamily::Claude | ModelFamily::OpenRouter => {
            strip_flag(args, &["--model"]);
            // Before any `--` / prompt terminator.
            let pos = args.iter().position(|a| a == "--").unwrap_or(args.len());
            args.insert(pos, model.to_string());
            args.insert(pos, "--model".to_string());
        }
        ModelFamily::Codex => {
            strip_flag(args, &["-m", "--model"]);
            let pos = args.iter().position(|a| a == "exec").map_or(0, |p| p + 1);
            args.insert(pos, model.to_string());
            args.insert(pos, "-m".to_string());
        }
        ModelFamily::Acp | ModelFamily::Fixed => {}
    }
}

/// For OpenRouter backends, repoint every pinned model env var (and the provider route) at `model`.
pub fn apply_model_to_env(
    state_dir: &Path,
    b: &BackendConfig,
    env: &mut BTreeMap<String, String>,
    model: &str,
) {
    let Some(ref or) = b.openrouter else {
        return;
    };
    if model == or.model {
        return;
    }
    let mut pinned = or.clone();
    pinned.provider_order = openrouter_route_for(state_dir, or, model);
    pinned.model = model.to_string();
    let key = env.get("ANTHROPIC_AUTH_TOKEN").cloned();
    let max = env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS").cloned();
    pinned.apply_env(env, key.as_deref());
    if let Some(m) = max {
        env.insert("CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(), m);
    }
}

// ---------------------------------------------------------------------------------------------
// OpenRouter catalogue + provider routes
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OpenRouterModel {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub context_length: Option<u64>,
    /// USD per token (strings in the API).
    #[serde(default)]
    pub prompt_price: Option<String>,
    #[serde(default)]
    pub completion_price: Option<String>,
    #[serde(default)]
    pub tools: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CatalogFile {
    fetched_at: u64,
    models: Vec<OpenRouterModel>,
}

pub fn state_dir(cfg: &ResolvedConfig) -> PathBuf {
    cfg.state_db_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, serde_json::to_vec(value)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Parse the raw `/api/v1/models` response body.
pub fn parse_openrouter_catalog(body: &str) -> Result<Vec<OpenRouterModel>> {
    let v: serde_json::Value = serde_json::from_str(body).context("invalid OpenRouter catalogue JSON")?;
    let data = v
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| anyhow!("OpenRouter catalogue missing `data`"))?;
    let mut out = Vec::with_capacity(data.len());
    for m in data {
        let Some(id) = m.get("id").and_then(|x| x.as_str()) else {
            continue;
        };
        let s = |k: &str| {
            m.get("pricing")
                .and_then(|p| p.get(k))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        };
        out.push(OpenRouterModel {
            id: id.to_string(),
            name: m.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            context_length: m.get("context_length").and_then(|x| x.as_u64()),
            prompt_price: s("prompt"),
            completion_price: s("completion"),
            tools: m
                .get("supported_parameters")
                .and_then(|x| x.as_array())
                .is_some_and(|a| a.iter().any(|p| p.as_str() == Some("tools"))),
        });
    }
    Ok(out)
}

/// Read the cached catalogue (any age), if present.
pub fn cached_openrouter_catalog(state_dir: &Path) -> Option<Vec<OpenRouterModel>> {
    let raw = std::fs::read_to_string(state_dir.join(OPENROUTER_CATALOG_FILE)).ok()?;
    serde_json::from_str::<CatalogFile>(&raw).ok().map(|c| c.models)
}

fn catalog_is_fresh(state_dir: &Path) -> bool {
    std::fs::read_to_string(state_dir.join(OPENROUTER_CATALOG_FILE))
        .ok()
        .and_then(|raw| serde_json::from_str::<CatalogFile>(&raw).ok())
        .is_some_and(|c| unix_now().saturating_sub(c.fetched_at) < OPENROUTER_CATALOG_TTL_SECS)
}

fn http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .build()?)
}

/// Load the OpenRouter catalogue, refreshing the 24h cache from the public (keyless) endpoint.
/// Falls back to a stale cache when offline.
pub async fn load_openrouter_catalog(state_dir: &Path, force_refresh: bool) -> Result<Vec<OpenRouterModel>> {
    if !force_refresh && catalog_is_fresh(state_dir) {
        if let Some(models) = cached_openrouter_catalog(state_dir) {
            return Ok(models);
        }
    }
    let fetched = async {
        let body = http_client()?
            .get(OPENROUTER_MODELS_URL)
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        parse_openrouter_catalog(&body)
    }
    .await;
    match fetched {
        Ok(models) => {
            write_json_atomic(
                &state_dir.join(OPENROUTER_CATALOG_FILE),
                &CatalogFile {
                    fetched_at: unix_now(),
                    models: models.clone(),
                },
            )?;
            Ok(models)
        }
        Err(err) => cached_openrouter_catalog(state_dir)
            .ok_or_else(|| anyhow!("failed to fetch OpenRouter catalogue: {err}")),
    }
}

/// Case-insensitive substring filter over id + display name.
pub fn filter_openrouter_catalog<'a>(models: &'a [OpenRouterModel], query: &str) -> Vec<&'a OpenRouterModel> {
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|t| t.to_ascii_lowercase())
        .collect();
    models
        .iter()
        .filter(|m| {
            let hay = format!("{} {}", m.id, m.name).to_ascii_lowercase();
            terms.iter().all(|t| hay.contains(t))
        })
        .collect()
}

fn model_author(slug: &str) -> String {
    slug.trim_start_matches('~')
        .split('/')
        .next()
        .unwrap_or("")
        .to_string()
}

fn cached_routes(state_dir: &Path) -> BTreeMap<String, Vec<String>> {
    std::fs::read_to_string(state_dir.join(OPENROUTER_ROUTES_FILE))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Pinned provider order for `model` (sync; used at spawn time): configured default route,
/// explicit `model_providers` entry, cached route resolved at pick time, else the model's author.
pub fn openrouter_route_for(
    state_dir: &Path,
    or: &crate::openrouter::OpenRouterConfig,
    model: &str,
) -> Vec<String> {
    if model == or.model {
        return or.provider_order.clone();
    }
    if let Some(order) = or.model_providers.get(model).filter(|o| !o.is_empty()) {
        return order.clone();
    }
    if let Some(order) = cached_routes(state_dir).remove(model).filter(|o| !o.is_empty()) {
        return order;
    }
    vec![model_author(model)]
}

/// Pick one provider from the endpoints list: the model's first-party author when it serves the
/// model with tools, else OpenRouter's top-ranked tool-capable endpoint.
pub fn choose_openrouter_provider(model: &str, endpoints_body: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(endpoints_body).ok()?;
    let eps = v.get("data")?.get("endpoints")?.as_array()?;
    let tool_eps: Vec<String> = eps
        .iter()
        .filter(|e| {
            e.get("supported_parameters")
                .and_then(|p| p.as_array())
                .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("tools")))
        })
        .filter_map(|e| e.get("tag").and_then(|t| t.as_str()))
        .map(|t| t.split('/').next().unwrap_or(t).to_string())
        .collect();
    let author = model_author(model);
    if tool_eps.contains(&author) {
        return Some(author);
    }
    tool_eps.into_iter().next()
}

async fn resolve_and_cache_route(state_dir: &Path, model: &str) -> Result<Vec<String>> {
    let url = format!("https://openrouter.ai/api/v1/models/{model}/endpoints");
    let body = http_client()?
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let provider = choose_openrouter_provider(model, &body)
        .ok_or_else(|| anyhow!("no tool-capable OpenRouter provider serves `{model}`"))?;
    let mut routes = cached_routes(state_dir);
    routes.insert(model.to_string(), vec![provider.clone()]);
    write_json_atomic(&state_dir.join(OPENROUTER_ROUTES_FILE), &routes)?;
    Ok(vec![provider])
}

// ---------------------------------------------------------------------------------------------
// Codex catalogue
// ---------------------------------------------------------------------------------------------

/// Models Codex itself lists for the signed-in account (`$CODEX_HOME/models_cache.json`).
pub fn codex_cached_models(codex_home: &Path) -> Vec<ModelChoice> {
    let Ok(raw) = std::fs::read_to_string(codex_home.join("models_cache.json")) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    v.get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|m| m.get("visibility").and_then(|x| x.as_str()) != Some("hide"))
                .filter_map(|m| {
                    let id = m.get("slug").and_then(|x| x.as_str())?.to_string();
                    let label = m
                        .get("display_name")
                        .and_then(|x| x.as_str())
                        .unwrap_or(&id)
                        .to_string();
                    Some(ModelChoice { id, label })
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn codex_home(env: &BTreeMap<String, String>) -> Option<PathBuf> {
    env.get("CODEX_HOME")
        .map(PathBuf::from)
        .or_else(|| env.get("HOME").map(|h| Path::new(h).join(".codex")))
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".codex")))
}

// ---------------------------------------------------------------------------------------------
// Listing + validation
// ---------------------------------------------------------------------------------------------

fn push_unique(out: &mut Vec<ModelChoice>, id: &str, label: &str) {
    if !out.iter().any(|m| m.id == id) {
        out.push(ModelChoice {
            id: id.to_string(),
            label: label.to_string(),
        });
    }
}

/// Selectable models for a headless backend (`query` filters OpenRouter's catalogue). The
/// backend default comes first; ACP backends return an empty list (they advertise live).
pub fn list_models(
    cfg: &ResolvedConfig,
    b: &BackendConfig,
    query: Option<&str>,
    limit: usize,
) -> Vec<ModelChoice> {
    let mut out = Vec::new();
    let default = backend_default_model(b);
    match ModelFamily::of(b) {
        ModelFamily::Claude => {
            if let Some(ref d) = default {
                push_unique(&mut out, d, &format!("{d} (default)"));
            }
            for a in CLAUDE_MODEL_ALIASES {
                push_unique(&mut out, a, a);
            }
            for id in CLAUDE_MODEL_IDS {
                push_unique(&mut out, id, id);
            }
        }
        ModelFamily::OpenRouter => {
            if let Some(ref d) = default {
                push_unique(&mut out, d, &format!("{d} (default)"));
            }
            for m in &b.models {
                push_unique(&mut out, m, m);
            }
            if let Some(catalog) = cached_openrouter_catalog(&state_dir(cfg)) {
                let q = query.unwrap_or("");
                for m in filter_openrouter_catalog(&catalog, q) {
                    if m.tools && !m.id.starts_with('~') {
                        push_unique(&mut out, &m.id, &m.id);
                    }
                }
            }
            if let Some(q) = query {
                let terms: Vec<String> = q.split_whitespace().map(str::to_ascii_lowercase).collect();
                out.retain(|m| {
                    let hay = m.id.to_ascii_lowercase();
                    terms.iter().all(|t| hay.contains(t))
                });
            }
        }
        ModelFamily::Codex => {
            if let Some(ref d) = default {
                push_unique(&mut out, d, &format!("{d} (default)"));
            }
            let env: BTreeMap<String, String> = b.env.clone();
            if let Some(home) = codex_home(&env) {
                for m in codex_cached_models(&home) {
                    push_unique(&mut out, &m.id, &m.label);
                }
            }
            for m in &b.models {
                push_unique(&mut out, m, m);
            }
        }
        ModelFamily::Acp | ModelFamily::Fixed => {}
    }
    out.truncate(limit);
    out
}

/// Validate a model for a backend without network access (OpenRouter uses the cached catalogue).
pub fn validate_model(cfg: &ResolvedConfig, backend_id: &str, model: &str) -> Result<String> {
    let b = cfg
        .raw
        .backends
        .get(backend_id)
        .ok_or_else(|| anyhow!("unknown backend `{backend_id}`"))?;
    let model = model.trim();
    if !valid_model_charset(model) {
        bail!("invalid model id `{model}`");
    }
    match ModelFamily::of(b) {
        ModelFamily::Claude => {
            let ok = CLAUDE_MODEL_ALIASES.contains(&model)
                || CLAUDE_MODEL_IDS.contains(&model)
                || (model.starts_with("claude-") && !model.contains('/') && !model.contains(':'));
            if !ok {
                bail!(
                    "`{model}` is not a Claude Code model for `{backend_id}` (use {} or a full claude-* id)",
                    CLAUDE_MODEL_ALIASES.join("/")
                );
            }
        }
        ModelFamily::OpenRouter => {
            let or = b.openrouter.as_ref().expect("openrouter family");
            if model.starts_with('~') || model.starts_with("openrouter/") || model.contains("@preset/") {
                bail!("`{model}` is a floating alias; pick an exact OpenRouter slug");
            }
            if model != or.model && !b.models.iter().any(|m| m == model) {
                let catalog = cached_openrouter_catalog(&state_dir(cfg)).ok_or_else(|| {
                    anyhow!("OpenRouter catalogue not cached yet; run `tau models --backend {backend_id} --refresh`")
                })?;
                let Some(entry) = catalog.iter().find(|m| m.id == model) else {
                    bail!("unknown OpenRouter model `{model}` (not in the /api/v1/models catalogue)");
                };
                if !entry.tools {
                    bail!("OpenRouter model `{model}` does not support tool calling, so it cannot drive an agent");
                }
            }
        }
        ModelFamily::Codex => {
            let known = list_models(cfg, b, None, usize::MAX);
            if !known.iter().any(|m| m.id == model) {
                bail!(
                    "unknown codex model `{model}` for `{backend_id}` (known: {}; add it to `models = [...]` once your ChatGPT plan offers it)",
                    known.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ")
                );
            }
        }
        ModelFamily::Acp => {}
        ModelFamily::Fixed => bail!("backend `{backend_id}` has no selectable model"),
    }
    Ok(model.to_string())
}

/// Validate (refreshing the OpenRouter catalogue if needed) and warm the pinned provider route.
pub async fn resolve_model_choice(cfg: &ResolvedConfig, backend_id: &str, model: &str) -> Result<String> {
    let b = cfg
        .raw
        .backends
        .get(backend_id)
        .ok_or_else(|| anyhow!("unknown backend `{backend_id}`"))?;
    if ModelFamily::of(b) == ModelFamily::OpenRouter {
        let dir = state_dir(cfg);
        if validate_model(cfg, backend_id, model).is_err() {
            let _ = load_openrouter_catalog(&dir, !catalog_is_fresh(&dir)).await;
        }
        let model = validate_model(cfg, backend_id, model)?;
        let or = b.openrouter.as_ref().expect("openrouter family");
        if model != or.model
            && !or.model_providers.contains_key(&model)
            && !cached_routes(&dir).contains_key(&model)
        {
            resolve_and_cache_route(&dir, &model).await?;
        }
        return Ok(model);
    }
    validate_model(cfg, backend_id, model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn strip_and_read_model_flags() {
        let a = args(&["-p", "--model", "opus", "--verbose"]);
        assert_eq!(flag_value(&a, &["--model"]).as_deref(), Some("opus"));
        let mut a2 = args(&["exec", "--model=gpt-x", "-m", "y", "--json"]);
        strip_flag(&mut a2, &["-m", "--model"]);
        assert_eq!(a2, args(&["exec", "--json"]));
    }

    #[test]
    fn catalogue_parse_and_filter() {
        let body = r#"{"data":[
          {"id":"deepseek/deepseek-v4.1-flash-1214","name":"DeepSeek V4.1 Flash 1214","context_length":1048576,
           "pricing":{"prompt":"0.000000034","completion":"0.0000006"},"supported_parameters":["tools"]},
          {"id":"openai/gpt-6.3-astra","name":"OpenAI: GPT-6.3 Astra","supported_parameters":["tools"]},
          {"id":"x/no-tools","name":"No Tools","supported_parameters":[]}]}"#;
        let models = parse_openrouter_catalog(body).unwrap();
        assert_eq!(models.len(), 3);
        assert!(models[0].tools && !models[2].tools);
        assert_eq!(models[0].context_length, Some(1048576));
        let hits = filter_openrouter_catalog(&models, "Astra");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "openai/gpt-6.3-astra");
    }

    #[test]
    fn provider_choice_prefers_first_party_author_with_tools() {
        let body = r#"{"data":{"endpoints":[
          {"tag":"fireworks/spot","supported_parameters":["tools"]},
          {"tag":"openai","supported_parameters":["tools"]}]}}"#;
        assert_eq!(
            choose_openrouter_provider("openai/gpt-6.3-astra", body).as_deref(),
            Some("openai")
        );
        let body2 = r#"{"data":{"endpoints":[
          {"tag":"streamlake/fp8","supported_parameters":[]},
          {"tag":"fireworks/spot","supported_parameters":["tools"]}]}}"#;
        assert_eq!(
            choose_openrouter_provider("acme/model", body2).as_deref(),
            Some("fireworks")
        );
    }

    #[test]
    fn codex_cache_lists_visible_models_only() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(
            tmp.path().join("models_cache.json"),
            r#"{"models":[{"slug":"gpt-6-luna","display_name":"GPT-6-Luna","visibility":"list"},
                          {"slug":"codex-auto-review","visibility":"hide"}]}"#,
        )
        .unwrap();
        let m = codex_cached_models(tmp.path());
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].id, "gpt-6-luna");
    }

    #[test]
    fn apply_model_to_args_and_openrouter_env_updates_flags_and_route() {
        let mut model_providers = BTreeMap::new();
        model_providers.insert("openai/gpt-6.3-astra".to_string(), vec!["openai".to_string()]);
        let or = crate::openrouter::OpenRouterConfig {
            model: "deepseek/deepseek-v4.1-flash-1214".to_string(),
            provider_order: vec!["deepseek".to_string()],
            allow_fallbacks: false,
            require_parameters: true,
            api_key_env: None,
            base_url: None,
            max_output_tokens: Some(4096),
            model_providers,
        };
        let bcfg = BackendConfig {
            kind: BackendKind::HeadlessCli,
            command: "/usr/local/bin/claude".to_string(),
            args: args(&["-p", "--model", "sonnet", "--", "hi"]),
            protocol: Some("claude_stream_json".to_string()),
            acp_model: None,
            acp_mode: None,
            acp_thought_level: None,
            cooldown_secs_on_rate_limit: 0,
            daily_turn_budget: None,
            allowed_origins: vec!["telegram".to_string(), "delegate".to_string()],
            env: BTreeMap::new(),
            permissions: None,
            openrouter: Some(or.clone()),
            models: vec!["openai/gpt-6.3-astra".to_string()],
        };
        let mut argv = bcfg.args.clone();
        apply_model_to_args(&bcfg, &mut argv, "openai/gpt-6.3-astra");
        assert_eq!(
            argv,
            args(&["-p", "--model", "openai/gpt-6.3-astra", "--", "hi"])
        );

        let tmp = tempfile::TempDir::new().unwrap();
        let mut env = BTreeMap::new();
        or.apply_env(&mut env, Some("sk-or-test"));
        apply_model_to_env(tmp.path(), &bcfg, &mut env, "openai/gpt-6.3-astra");
        assert_eq!(env["ANTHROPIC_MODEL"], "openai/gpt-6.3-astra");
        assert_eq!(env["CLAUDE_CODE_SUBAGENT_MODEL"], "openai/gpt-6.3-astra");
        assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "sk-or-test");
        assert_eq!(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096");
        let body: serde_json::Value =
            serde_json::from_str(&env["CLAUDE_CODE_EXTRA_BODY"]).unwrap();
        assert_eq!(body["provider"]["order"], serde_json::json!(["openai"]));
        assert_eq!(body["provider"]["allow_fallbacks"], serde_json::json!(false));

        let codex_cfg = BackendConfig {
            protocol: Some("codex_jsonl".to_string()),
            openrouter: None,
            args: args(&["exec", "-m", "old", "--json"]),
            ..bcfg
        };
        let mut cargv = codex_cfg.args.clone();
        apply_model_to_args(&codex_cfg, &mut cargv, "gpt-6.3-astra");
        assert_eq!(cargv, args(&["exec", "-m", "gpt-6.3-astra", "--json"]));
    }
}
