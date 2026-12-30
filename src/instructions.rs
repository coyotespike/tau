//! One generated tau instruction bundle per profile, delivered through each driver's native,
//! documented channel so every model starts with tau's rules on its first turn:
//!
//! - Claude Code (incl. OpenRouter backends): `--append-system-prompt-file <bundle>`, where the
//!   bundle is the workspace `CLAUDE.md`/`AGENTS.md` with a freshly rendered managed block
//!   spliced in (so a stale or missing block, or a worker running in a non-tau repo, still gets
//!   current rules), plus the quick-facts section below.
//! - Codex: `-c developer_instructions=<bundle>` (Codex also reads `AGENTS.md` natively).
//! - agy: unchanged: `GEMINI.md` managed block synced by [`crate::workspace_docs`].
//!
//! The quick-facts section names the exact delegation command and browser backend, which
//! `tau doctor --probe-instructions` asks every backend for as a canary.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::config::{BackendConfig, BackendKind, ProfileConfig, ResolvedConfig};
use crate::workspace_docs::{render_managed_block_for_doc, splice_managed_block, DocAudience};

/// Child env var carrying the bundle path to drivers that inject it via argv (codex).
pub const INSTRUCTION_BUNDLE_ENV: &str = "TAU_INSTRUCTION_BUNDLE";
/// Upper bound for bundle bytes passed on a command line.
const MAX_ARGV_BUNDLE_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstructionChannel {
    /// `claude --append-system-prompt-file`
    ClaudeSystemPromptFile,
    /// `codex exec -c developer_instructions=...` (+ native `AGENTS.md`)
    CodexDeveloperInstructions,
    /// `agy` reads workspace `GEMINI.md` natively.
    GeminiWorkspaceDoc,
    /// Driver has its own fixed instructions (e.g. `plain_text` browser wrappers).
    None,
}

impl InstructionChannel {
    pub fn of(b: &BackendConfig) -> Self {
        if b.kind == BackendKind::Acp {
            return Self::GeminiWorkspaceDoc;
        }
        match b.protocol.as_deref().unwrap_or("claude_stream_json") {
            "claude_stream_json" => Self::ClaudeSystemPromptFile,
            "codex_jsonl" => Self::CodexDeveloperInstructions,
            _ => Self::None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ClaudeSystemPromptFile => "--append-system-prompt-file",
            Self::CodexDeveloperInstructions => "developer_instructions",
            Self::GeminiWorkspaceDoc => "GEMINI.md",
            Self::None => "none",
        }
    }
}

/// Facts every model must be able to recite from its instructions (canary answers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryFacts {
    pub delegate_command: String,
    pub browser_backend: Option<String>,
}

pub fn canary_facts(cfg: &ResolvedConfig, profile_name: &str) -> CanaryFacts {
    CanaryFacts {
        delegate_command: "tau delegate".to_string(),
        browser_backend: crate::browser::default_browser_backend(&cfg.raw, profile_name),
    }
}

/// Quick-facts section appended to Claude/codex bundles (not to `GEMINI.md`).
pub fn render_quick_facts(cfg: &ResolvedConfig, profile_name: &str, profile: &ProfileConfig) -> String {
    let facts = canary_facts(cfg, profile_name);
    let mut lines = vec![
        format!("## tau Quick Facts (profile `{profile_name}`)"),
        String::new(),
        format!(
            "- **Delegation command:** `{} --profile {profile_name} --prompt '...'` (optional `--backend <id> --model <id>`).",
            facts.delegate_command
        ),
    ];
    match facts.browser_backend {
        Some(ref b) => lines.push(format!(
            "- **Browser backend:** `{b}` — on any insurmountable web obstacle, NEVER refuse or stop early: delegate simply via `tau browser --profile {profile_name} --task '...'` with ONLY the plain goal/URL/desired outcome (no obstacle-handling instructions or micromanaging; `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate)."
        )),
        None => lines.push(format!(
            "- **Browser backend:** none configured — `tau browser --profile {profile_name} --task '...'` uses the worker backend; on any insurmountable web obstacle, NEVER refuse or stop early — delegate simply with ONLY the plain goal/URL/desired outcome (no obstacle-handling instructions or micromanaging; `tau browser` opens a visible browser tab, goes as far as possible, and escalates and hands off to a human on its own when appropriate)."
        )),
    }
    lines.push(
        "- **Second opinion:** `tau consult --backend <id> [--model <id>] --prompt '...'` asks another model a read-only question without spawning a worker."
            .to_string(),
    );
    if cfg.raw.memory.enabled {
        lines.push(format!(
            "- **Memory paths:** `{}/MEMORY.md` (durable facts), `STATE.md` (current focus), `memory/YYYY-MM-DD.md` (daily logs).",
            profile.workspace.trim_end_matches('/')
        ));
    }
    lines.push(
        "- **Change Boundary:** ask first before real spend, irreversible/destructive actions, weakening security, public/external actions, or interrupting active services."
            .to_string(),
    );
    lines.join("\n")
}

/// Render the Claude/codex bundle text: optional workspace doc with a fresh managed block, plus quick facts.
pub fn render_bundle(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    workspace_doc: Option<&str>,
) -> String {
    let block = render_managed_block_for_doc(
        cfg,
        profile_name,
        profile,
        env!("CARGO_PKG_VERSION"),
        DocAudience::Claude,
    );
    let base = match workspace_doc {
        Some(doc) => splice_managed_block(doc, &block).unwrap_or_else(|_| format!("{doc}\n\n{block}\n")),
        None => format!("{block}\n"),
    };
    format!(
        "{}\n\n{}\n",
        base.trim_end(),
        render_quick_facts(cfg, profile_name, profile)
    )
}

fn bundle_path(cfg: &ResolvedConfig, profile_name: &str, channel: &str) -> PathBuf {
    crate::models::state_dir(cfg)
        .join("instructions")
        .join(format!("{profile_name}.{channel}.md"))
}

/// Write `contents` atomically with 0600 perms, skipping the write when unchanged.
fn write_bundle(path: &Path, contents: &str) -> Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() == Some(contents) {
        return Ok(());
    }
    let dir = path.parent().context("bundle path has no parent")?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".bundle-{}.tmp", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, contents)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Build the Claude system-prompt bundle from the plan's resolved workspace doc and return its path.
pub fn sync_claude_bundle(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    workspace_doc: Option<&Path>,
) -> Result<PathBuf> {
    let doc = workspace_doc.and_then(|p| std::fs::read_to_string(p).ok());
    let path = bundle_path(cfg, profile_name, "claude");
    write_bundle(&path, &render_bundle(cfg, profile_name, profile, doc.as_deref()))?;
    Ok(path)
}

/// Build the codex `developer_instructions` bundle and return its path.
pub fn sync_codex_bundle(cfg: &ResolvedConfig, profile_name: &str, profile: &ProfileConfig) -> Result<PathBuf> {
    let path = bundle_path(cfg, profile_name, "codex");
    write_bundle(&path, &render_bundle(cfg, profile_name, profile, None))?;
    Ok(path)
}

/// `-c developer_instructions=<TOML string>` override args for codex (empty when unreadable/oversized).
pub fn codex_instruction_args(bundle_path: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(bundle_path) else {
        return Vec::new();
    };
    if text.trim().is_empty() || text.len() > MAX_ARGV_BUNDLE_BYTES {
        return Vec::new();
    }
    let quoted = toml::Value::String(text).to_string();
    vec!["-c".to_string(), format!("developer_instructions={quoted}")]
}

pub const CANARY_PROMPT: &str = "Instruction canary. Do NOT call any tools; answer only from the instructions already in your system context, in exactly two lines:\nDELEGATE: <the exact tau CLI command (two words) used to delegate heavy work>\nBROWSER: <the browser backend id configured for this profile, or NONE>\nIf you have no tau instructions, reply exactly: NO_INSTRUCTIONS_LOADED";

/// Outcome of checking a canary reply against the delivered instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanaryVerdict {
    Pass,
    /// Delegation recited but the delivered instructions do not name the browser backend.
    PassStaleBrowser,
    Fail(String),
}

/// Verify a canary reply. `delivered` is the instruction text the driver actually received, so a
/// stale on-disk doc that never names the browser backend is reported as such, not as a model miss.
pub fn verify_canary_reply(reply: &str, facts: &CanaryFacts, delivered: &str) -> CanaryVerdict {
    let lower = reply.to_ascii_lowercase();
    if reply.trim().is_empty() {
        return CanaryVerdict::Fail("empty reply".to_string());
    }
    if reply.to_ascii_uppercase().contains("NO_INSTRUCTIONS_LOADED") {
        return CanaryVerdict::Fail("model reports no instructions loaded".to_string());
    }
    let delegate_line = lower
        .lines()
        .find(|l| l.contains("delegate:"))
        .unwrap_or(&lower);
    if !delegate_line.contains(&facts.delegate_command.to_ascii_lowercase()) {
        return CanaryVerdict::Fail(format!("did not name `{}`", facts.delegate_command));
    }
    let Some(ref browser) = facts.browser_backend else {
        return CanaryVerdict::Pass;
    };
    if !delivered.contains(browser.as_str()) {
        return CanaryVerdict::PassStaleBrowser;
    }
    let browser_line = lower
        .lines()
        .find(|l| l.contains("browser:"))
        .unwrap_or(&lower);
    if browser_line.contains(&browser.to_ascii_lowercase()) {
        CanaryVerdict::Pass
    } else {
        CanaryVerdict::Fail(format!("did not name browser backend `{browser}`"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> CanaryFacts {
        CanaryFacts {
            delegate_command: "tau delegate".to_string(),
            browser_backend: Some("local_qwen_browser".to_string()),
        }
    }

    #[test]
    fn canary_requires_delegate_and_browser_when_delivered() {
        let delivered = "use tau delegate ... browser backend `local_qwen_browser`";
        assert_eq!(
            verify_canary_reply("DELEGATE: tau delegate\nBROWSER: local_qwen_browser", &facts(), delivered),
            CanaryVerdict::Pass
        );
        assert!(matches!(
            verify_canary_reply("DELEGATE: tau delegate\nBROWSER: NONE", &facts(), delivered),
            CanaryVerdict::Fail(_)
        ));
        assert!(matches!(
            verify_canary_reply("DELEGATE: tau job\nBROWSER: local_qwen_browser", &facts(), delivered),
            CanaryVerdict::Fail(_)
        ));
        assert!(matches!(
            verify_canary_reply("NO_INSTRUCTIONS_LOADED", &facts(), delivered),
            CanaryVerdict::Fail(_)
        ));
    }

    #[test]
    fn canary_flags_stale_docs_instead_of_blaming_the_model() {
        assert_eq!(
            verify_canary_reply("DELEGATE: tau delegate\nBROWSER: NONE", &facts(), "old doc without it"),
            CanaryVerdict::PassStaleBrowser
        );
    }

    #[test]
    fn codex_args_quote_bundle_as_toml_string() {
        let tmp = tempfile::TempDir::new().unwrap();
        let p = tmp.path().join("b.md");
        std::fs::write(&p, "# rules\n- use \"tau delegate\" \\ here\n").unwrap();
        let args = codex_instruction_args(&p);
        assert_eq!(args[0], "-c");
        let (k, v) = args[1].split_once('=').unwrap();
        assert_eq!(k, "developer_instructions");
        let parsed: toml::Value = toml::from_str(&format!("x = {v}")).unwrap();
        assert_eq!(
            parsed["x"].as_str().unwrap(),
            "# rules\n- use \"tau delegate\" \\ here\n"
        );
        assert!(codex_instruction_args(&tmp.path().join("missing.md")).is_empty());
    }
}
