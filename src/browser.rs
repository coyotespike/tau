//! `tau browser` / Telegram `/browser`: a thin wrapper over the normal delegate path.
//!
//! Task delegation under `tau browser` is not a separate execution engine. It builds a prompt
//! (standing scope, method, checkout, and report notes, optional configured `[browser].sites`,
//! and task / url / done-condition fields), resolves the implicit backend via
//! `browser_backend -> worker_backend -> primary_backend` (leaving it unpinned so healthy
//! `fallback_backends` take over if it is on cooldown), and submits through exactly the same
//! `POST /delegate` (CLI) or `JobManager::submit` (Telegram) path as `tau delegate` / `/bg`.
//! Token scoping and origin policy are unchanged.

use crate::config::TauConfig;

/// Environment variable carrying `[browser].cdp_url` into child backend processes so
/// local browser wrappers (`runner.py`, SSH wrappers) inherit `[browser].cdp_url` as their
/// default CDP endpoint unless `--cdp-url` is explicitly passed on the command line.
pub const BROWSER_CDP_URL_ENV: &str = "TAU_BROWSER_CDP_URL";

/// Standing scope, method, checkout, and reporting notes prepended to every `browser` task.
pub const BROWSER_PREAMBLE: &str = "SCOPE: only the user's own accounts, registrations, filings, and purchases they explicitly directed. Complete explicitly directed checkouts end-to-end with no confirm-before-pay pause using the operator's saved payment method (Link when configured/available): verify item, quantity, shipping, and total match the task before submitting, only purchase what was explicitly requested, and never print credentials or payment details. Never bulk/throwaway account creation, spam, high-volume scraping, or evading a rate limit or ban. METHOD: prefer a real, visible (non-headless) Chrome over CDP (see [browser] cdp_url). Re-read element rects before every click; screenshots may be at devicePixelRatio 2. Credentials come from the password manager or browser, never from chat; never print passwords. If an email/SMS verification code is needed, report exactly what is needed and stop. REPORT: final page title/URL, result or order confirmation details (confirmation number, total), and any error.";

const MAX_BROWSER_SITE_LEN: usize = 128;

fn sanitize_browser_site(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| {
            !c.is_control() && !matches!(c, '\u{0085}' | '\u{2028}' | '\u{2029}' | '`')
        })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.chars().count() > MAX_BROWSER_SITE_LEN {
        trimmed.chars().take(MAX_BROWSER_SITE_LEN).collect()
    } else {
        trimmed.to_string()
    }
}

/// Return trimmed, sanitized (control chars, Unicode line separators, backticks stripped),
/// non-empty sites from `[browser].sites`.
pub fn configured_browser_sites(cfg: &TauConfig) -> Vec<String> {
    cfg.browser
        .as_ref()
        .map(|b| {
            b.sites
                .iter()
                .map(|s| sanitize_browser_site(s))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Build the full worker prompt: preamble, optional configured sites, then the task and
/// optional URL / done condition.
pub fn build_browser_prompt(
    task: &str,
    url: Option<&str>,
    done: Option<&str>,
    sites: &[String],
) -> String {
    let mut out = String::with_capacity(BROWSER_PREAMBLE.len() + task.len() + 256);
    out.push_str(BROWSER_PREAMBLE);
    let cleaned_sites: Vec<String> = sites
        .iter()
        .map(|s| sanitize_browser_site(s))
        .filter(|s| !s.is_empty())
        .collect();
    if !cleaned_sites.is_empty() {
        out.push_str("\n\nSITES: ");
        out.push_str(&cleaned_sites.join(", "));
    }
    out.push_str("\n\nTASK: ");
    out.push_str(task.trim());
    if let Some(u) = url.map(str::trim).filter(|u| !u.is_empty()) {
        out.push_str("\nURL: ");
        out.push_str(u);
    }
    if let Some(d) = done.map(str::trim).filter(|d| !d.is_empty()) {
        out.push_str("\nDONE WHEN: ");
        out.push_str(d);
    }
    out.push('\n');
    out
}

/// Extract a clean, human-readable preview (`[browser] <TASK> (<URL>)`) from a `tau browser`
/// prompt by stripping `BROWSER_PREAMBLE` and any optional `SITES:` line while keeping the full
/// prompt intact for worker execution. Returns `None` for non-browser prompts.
pub fn browser_prompt_preview(prompt: &str) -> Option<String> {
    let trimmed = prompt.trim_start();
    let rest = trimmed.strip_prefix(BROWSER_PREAMBLE)?;
    let mut task: Option<String> = None;
    let mut url: Option<String> = None;
    let mut in_task = false;

    for raw_line in rest.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if in_task {
                in_task = false;
            }
            continue;
        }
        if line.starts_with("SITES:") {
            in_task = false;
            continue;
        }
        if let Some(after) = line.strip_prefix("TASK:") {
            let t = after.trim();
            if !t.is_empty() {
                task = Some(t.to_string());
            }
            in_task = true;
            continue;
        }
        if let Some(after) = line.strip_prefix("URL:") {
            let u = after.trim();
            if !u.is_empty() {
                url = Some(u.to_string());
            }
            in_task = false;
            continue;
        }
        if line.starts_with("DONE WHEN:") {
            in_task = false;
            continue;
        }
        if in_task {
            match task.as_mut() {
                Some(t) => {
                    t.push(' ');
                    t.push_str(line);
                }
                None => task = Some(line.to_string()),
            }
        }
    }

    match (task, url) {
        (Some(t), Some(u)) => {
            if t.contains(&u) {
                Some(format!("[browser] {t}"))
            } else {
                Some(format!("[browser] {t} ({u})"))
            }
        }
        (Some(t), None) => Some(format!("[browser] {t}")),
        (None, Some(u)) => Some(format!("[browser] {u}")),
        (None, None) => {
            let fallback = rest.trim();
            if fallback.is_empty() {
                Some("[browser]".to_string())
            } else {
                Some(format!("[browser] {fallback}"))
            }
        }
    }
}

/// Default backend for a `browser` job on `profile`, in order:
/// 1. the profile's `browser_backend`, if set;
/// 2. the profile's `worker_backend`, if set;
/// 3. the profile's `primary_backend`.
///
/// Returns `None` only when `profile` does not exist in `cfg.profiles`.
pub fn default_browser_backend(cfg: &TauConfig, profile: &str) -> Option<String> {
    let pcfg = cfg.profiles.get(profile)?;
    pcfg.browser_backend
        .clone()
        .or_else(|| pcfg.worker_backend.clone())
        .or_else(|| Some(pcfg.primary_backend.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_config() -> TauConfig {
        let raw = include_str!("../config.mac.example.toml");
        toml::from_str(raw).expect("config.mac.example.toml parses")
    }

    #[test]
    fn prompt_includes_preamble_sites_and_fields() {
        let sites = vec![" example.com ".to_string(), "".to_string(), "shop.example.org".to_string()];
        let p = build_browser_prompt(
            "  order the example item  ",
            Some("https://example.com/checkout"),
            Some("order confirmation shown"),
            &sites,
        );
        assert!(p.starts_with(BROWSER_PREAMBLE));
        assert!(p.contains("SITES: example.com, shop.example.org\n"));
        assert!(p.contains("TASK: order the example item\n"));
        assert!(p.contains("URL: https://example.com/checkout"));
        assert!(p.contains("DONE WHEN: order confirmation shown"));

        let preview = browser_prompt_preview(&p).expect("must strip BROWSER_PREAMBLE");
        assert_eq!(
            preview,
            "[browser] order the example item (https://example.com/checkout)"
        );
        assert!(!preview.contains("SCOPE:"));
        assert!(!preview.contains("SITES:"));
        assert_eq!(browser_prompt_preview("regular non-browser prompt"), None);
    }

    #[test]
    fn preamble_keeps_sections_without_captcha_bypass_wording() {
        assert!(BROWSER_PREAMBLE.starts_with("SCOPE:"));
        assert!(BROWSER_PREAMBLE.contains("METHOD:"));
        assert!(BROWSER_PREAMBLE.contains("REPORT:"));
        assert!(BROWSER_PREAMBLE.contains("no confirm-before-pay pause"));
        assert!(BROWSER_PREAMBLE.contains("Link"));
        assert!(BROWSER_PREAMBLE.contains("devicePixelRatio 2"));
        let lower = BROWSER_PREAMBLE.to_ascii_lowercase();
        assert!(!lower.contains("recaptcha"));
        assert!(!lower.contains("hcaptcha"));
        assert!(!lower.contains("turnstile"));
        assert!(!lower.contains("i'm not a robot"));
        assert!(!lower.contains("solve captcha"));
    }

    #[test]
    fn prompt_omits_empty_optional_fields_and_sites() {
        let p = build_browser_prompt("do it", None, Some("  "), &[]);
        assert!(p.contains("TASK: do it"));
        assert!(!p.contains("SITES:"));
        assert!(!p.contains("URL:"));
        assert!(!p.contains("DONE WHEN:"));
    }

    #[test]
    fn configured_browser_sites_trims_strips_newlines_and_filters() {
        let mut cfg = example_config();
        assert!(configured_browser_sites(&cfg).is_empty());
        cfg.browser = Some(crate::config::BrowserConfig {
            cdp_url: Some("http://127.0.0.1:9333".into()),
            sites: vec![
                " example.com\r\n ".into(),
                "\r\n   ".into(),
                "portal.\nexample.\rorg".into(),
                "`evil.example`\u{0085}\u{2028}\u{2029}\x07\x1b[31m".into(),
            ],
        });
        assert_eq!(
            configured_browser_sites(&cfg),
            vec!["example.com", "portal.example.org", "evil.example[31m"]
        );
        let p = build_browser_prompt(
            "check",
            None,
            None,
            &[
                "a.example\r\n".into(),
                "b.\n`example`\u{2028}".into(),
            ],
        );
        assert!(p.contains("SITES: a.example, b.example\n"));
        assert!(!p.contains('\r'));
        assert!(!p.contains('`'));
        assert!(!p.contains('\u{2028}'));
    }

    #[test]
    fn default_backend_ignores_sonnet_substring_and_follows_browser_worker_primary() {
        let mut cfg = example_config();
        let profile = cfg
            .profiles
            .keys()
            .next()
            .expect("example has a profile")
            .clone();
        // Even with an `agy_claude_sonnet` backend present in config, do NOT silently hijack!
        assert!(cfg.backends.keys().any(|k| k.contains("sonnet")));
        {
            let p = cfg.profiles.get_mut(&profile).unwrap();
            p.browser_backend = None;
            p.worker_backend = Some("codex".into());
            p.primary_backend = "agy_neon_low".into();
        }
        assert_eq!(
            default_browser_backend(&cfg, &profile).as_deref(),
            Some("codex")
        );

        // When worker_backend is also unset, resolve to primary_backend (not *sonnet*).
        cfg.profiles.get_mut(&profile).unwrap().worker_backend = None;
        assert_eq!(
            default_browser_backend(&cfg, &profile).as_deref(),
            Some("agy_neon_low")
        );

        // Unknown profile returns None.
        assert_eq!(default_browser_backend(&cfg, "nonexistent"), None);
    }

    #[test]
    fn default_backend_prefers_profile_browser_backend() {
        let mut cfg = example_config();
        let profile = cfg.profiles.keys().next().unwrap().clone();
        cfg.profiles.get_mut(&profile).unwrap().browser_backend = Some("claude_pro".into());
        assert_eq!(
            default_browser_backend(&cfg, &profile).as_deref(),
            Some("claude_pro")
        );
    }
}
