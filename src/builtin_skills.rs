//! Built-in Tau skill pack embedding, idempotent workspace syncing, and prerequisite checks.
//!
//! Embeds strictly zero-PII plain-text skill sources (such as `short-brief-video`) via
//! `include_str!` and synchronizes them into `<workspace>/.agents/skills/<skill>/` for
//! enabled profiles with `sync_builtin_skills = true` (default).
//!
//! Safety guarantees:
//! - Tracks managed file SHA-256 hashes in `.tau-managed.json` inside each skill directory.
//! - Untouched managed files stay cleanly synchronized across `tau` upgrades.
//! - Locally modified files are NEVER clobbered: `tau` logs a clear notice and skips them.
//! - Zero disk writes when on-disk files and `.tau-managed.json` already match.
//! - Strictly confined inside each profile workspace: never creates symlinks and refuses
//!   to traverse or overwrite any symlinked directory or file.
//! - Prerequisite checks (`uv`, `ffmpeg`, `.venv`) emit crisp actionable install hints and
//!   never fail `tau init`, `tau update`, or daemon startup.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::warn;
use uuid::Uuid;

use crate::config::{
    check_workspace_not_forbidden, expand_tilde_str, ProfileConfig, ResolvedConfig,
};

pub const SHORT_BRIEF_VIDEO_SKILL_NAME: &str = "short-brief-video";
pub const MANAGED_MANIFEST_FILENAME: &str = ".tau-managed.json";
pub const MANAGED_MANIFEST_SCHEMA_VERSION: u32 = 1;
/// Marker file stored inside `<skill_dir>/.venv/` recording the SHA-256 of `pyproject.toml`
/// from the last successful `uv sync` so dependency bumps trigger re-sync cleanly.
pub const VENV_PYPROJECT_HASH_FILENAME: &str = ".tau-pyproject.sha256";
/// Upper bound on `uv sync` during interactive `tau init` / `tau sync-docs` pre-warm so offline
/// environments or slow proxies never hang.
pub const PREWARM_VENV_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Copy)]
pub struct BuiltinSkillFile {
    pub rel_path: &'static str,
    pub content: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct BuiltinSkillPack {
    pub name: &'static str,
    pub files: &'static [BuiltinSkillFile],
    pub requires_uv: bool,
    pub requires_ffmpeg: bool,
}

const SHORT_BRIEF_VIDEO_FILES: &[BuiltinSkillFile] = &[
    BuiltinSkillFile {
        rel_path: "SKILL.md",
        content: include_str!("../skills/short-brief-video/SKILL.md"),
    },
    BuiltinSkillFile {
        rel_path: "pyproject.toml",
        content: include_str!("../skills/short-brief-video/pyproject.toml"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/__init__.py",
        content: include_str!("../skills/short-brief-video/scripts/__init__.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/audio.py",
        content: include_str!("../skills/short-brief-video/scripts/audio.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/blocks.py",
        content: include_str!("../skills/short-brief-video/scripts/blocks.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/clone_tts.py",
        content: include_str!("../skills/short-brief-video/scripts/clone_tts.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/config.py",
        content: include_str!("../skills/short-brief-video/scripts/config.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/render_short.py",
        content: include_str!("../skills/short-brief-video/scripts/render_short.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/schema.py",
        content: include_str!("../skills/short-brief-video/scripts/schema.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/shorts_state.py",
        content: include_str!("../skills/short-brief-video/scripts/shorts_state.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/test_shorts.py",
        content: include_str!("../skills/short-brief-video/scripts/test_shorts.py"),
    },
    BuiltinSkillFile {
        rel_path: "scripts/themes.py",
        content: include_str!("../skills/short-brief-video/scripts/themes.py"),
    },
];

pub const SHORT_BRIEF_VIDEO_SKILL: BuiltinSkillPack = BuiltinSkillPack {
    name: SHORT_BRIEF_VIDEO_SKILL_NAME,
    files: SHORT_BRIEF_VIDEO_FILES,
    requires_uv: true,
    requires_ffmpeg: true,
};

pub const BUILTIN_SKILLS: &[BuiltinSkillPack] = &[SHORT_BRIEF_VIDEO_SKILL];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillManagedManifest {
    pub schema_version: u32,
    pub skill: String,
    pub tau_version: String,
    pub files: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinSkillFileStatus {
    Created,
    Updated,
    Unchanged,
    WouldCreate,
    WouldUpdate,
    SkippedModified,
    SkippedOptOut,
    SkippedMissing,
    SkippedForbidden,
    SkippedSymlink,
    SkippedNotFile,
    SkippedUnwritable,
}

impl BuiltinSkillFileStatus {
    pub fn is_warning(self) -> bool {
        matches!(
            self,
            Self::SkippedMissing
                | Self::SkippedForbidden
                | Self::SkippedSymlink
                | Self::SkippedNotFile
                | Self::SkippedUnwritable
        )
    }

    pub fn is_skipped(self) -> bool {
        matches!(
            self,
            Self::SkippedModified
                | Self::SkippedOptOut
                | Self::SkippedMissing
                | Self::SkippedForbidden
                | Self::SkippedSymlink
                | Self::SkippedNotFile
                | Self::SkippedUnwritable
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuiltinSkillSyncEntry {
    pub profile: String,
    pub skill: String,
    pub rel_path: String,
    pub target_path: PathBuf,
    pub status: BuiltinSkillFileStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuiltinSkillsSyncReport {
    pub version: String,
    pub dry_run: bool,
    pub entries: Vec<BuiltinSkillSyncEntry>,
}

impl BuiltinSkillsSyncReport {
    pub fn created_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                matches!(
                    e.status,
                    BuiltinSkillFileStatus::Created | BuiltinSkillFileStatus::WouldCreate
                )
            })
            .count()
    }

    pub fn updated_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                matches!(
                    e.status,
                    BuiltinSkillFileStatus::Updated | BuiltinSkillFileStatus::WouldUpdate
                )
            })
            .count()
    }

    pub fn unchanged_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.status == BuiltinSkillFileStatus::Unchanged)
            .count()
    }

    pub fn modified_preserved_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.status == BuiltinSkillFileStatus::SkippedModified)
            .count()
    }

    pub fn skipped_count(&self) -> usize {
        self.entries.iter().filter(|e| e.status.is_skipped()).count()
    }

    pub fn warning_count(&self) -> usize {
        self.entries.iter().filter(|e| e.status.is_warning()).count()
    }

    pub fn synced_skill_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        for e in &self.entries {
            if matches!(
                e.status,
                BuiltinSkillFileStatus::Created | BuiltinSkillFileStatus::Updated
            ) {
                if let Some(dir) = skill_root_from_entry(&e.target_path, &e.rel_path) {
                    if !dirs.contains(&dir) {
                        dirs.push(dir);
                    }
                }
            }
        }
        dirs
    }

    pub fn format_human(&self) -> String {
        let mode_tag = if self.dry_run { " (dry-run)" } else { "" };
        let mut out = format!("tau built-in skills sync v{}{mode_tag}\n", self.version);
        if self.entries.is_empty() {
            out.push_str("No enabled profiles to sync.\n");
            return out;
        }

        // Group summary per (profile, skill) for clean, scannable output.
        let mut grouped: BTreeMap<(&str, &str), Vec<&BuiltinSkillSyncEntry>> = BTreeMap::new();
        for entry in &self.entries {
            grouped
                .entry((entry.profile.as_str(), entry.skill.as_str()))
                .or_default()
                .push(entry);
        }

        for ((profile, skill), items) in grouped {
            if items.len() == 1 && items[0].rel_path.is_empty() {
                let it = items[0];
                out.push_str(&format!(
                    "  [{:?}] {profile} {skill}: {}\n",
                    it.status, it.detail
                ));
                continue;
            }
            let created = items
                .iter()
                .filter(|e| {
                    matches!(
                        e.status,
                        BuiltinSkillFileStatus::Created | BuiltinSkillFileStatus::WouldCreate
                    )
                })
                .count();
            let updated = items
                .iter()
                .filter(|e| {
                    matches!(
                        e.status,
                        BuiltinSkillFileStatus::Updated | BuiltinSkillFileStatus::WouldUpdate
                    )
                })
                .count();
            let unchanged = items
                .iter()
                .filter(|e| e.status == BuiltinSkillFileStatus::Unchanged)
                .count();
            let preserved = items
                .iter()
                .filter(|e| e.status == BuiltinSkillFileStatus::SkippedModified)
                .count();
            let warnings = items.iter().filter(|e| e.status.is_warning()).count();
            out.push_str(&format!(
                "  {profile} .agents/skills/{skill}: {created} created, {updated} updated, {unchanged} unchanged, {preserved} locally modified preserved, {warnings} warnings\n"
            ));
            for it in items {
                if matches!(
                    it.status,
                    BuiltinSkillFileStatus::SkippedModified
                        | BuiltinSkillFileStatus::SkippedSymlink
                        | BuiltinSkillFileStatus::SkippedUnwritable
                        | BuiltinSkillFileStatus::SkippedNotFile
                ) {
                    out.push_str(&format!("    - {}: {}\n", it.rel_path, it.detail));
                }
            }
        }

        out.push_str(&format!(
            "Summary: {} created, {} updated, {} unchanged, {} preserved, {} warnings",
            self.created_count(),
            self.updated_count(),
            self.unchanged_count(),
            self.modified_preserved_count(),
            self.warning_count(),
        ));
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShortsPrereqStatus {
    pub uv_path: Option<PathBuf>,
    pub ffmpeg_path: Option<PathBuf>,
    pub install_hint: Option<String>,
}

impl ShortsPrereqStatus {
    pub fn all_present(&self) -> bool {
        self.uv_path.is_some() && self.ffmpeg_path.is_some()
    }

    pub fn missing_tools(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.ffmpeg_path.is_none() {
            missing.push("ffmpeg");
        }
        if self.uv_path.is_none() {
            missing.push("uv");
        }
        missing
    }

    pub fn warning_line(&self) -> Option<String> {
        let missing = self.missing_tools();
        if missing.is_empty() {
            return None;
        }
        let hint = self.install_hint.as_deref().unwrap_or("");
        Some(format!(
            "Built-in skill `short-brief-video` missing {}: install with `{hint}`",
            missing.join(" and ")
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuiltinSkillProfileAudit {
    pub profile: String,
    pub skill: String,
    pub skill_dir: PathBuf,
    pub missing_files: usize,
    pub outdated_managed_files: usize,
    pub modified_files: usize,
    pub symlink_violations: usize,
    pub venv_ready: bool,
    pub manifest_present: bool,
    pub manifest_version: Option<String>,
}

impl BuiltinSkillProfileAudit {
    pub fn is_synced(&self) -> bool {
        self.missing_files == 0 && self.outdated_managed_files == 0 && self.symlink_violations == 0
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    format!("{digest:x}")
}

/// Resolve the target skill directory `<workspace>/.agents/skills/<skill>`.
pub fn skill_dir_for_workspace(workspace: &Path, skill_name: &str) -> PathBuf {
    workspace.join(".agents").join("skills").join(skill_name)
}

/// Check whether `<skill_dir>/.venv` contains an installed Python interpreter.
pub fn has_skill_venv(skill_dir: &Path) -> bool {
    #[cfg(windows)]
    let py = skill_dir.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let py = skill_dir.join(".venv").join("bin").join("python");
    py.is_file()
}

/// Path to the `pyproject.toml` SHA-256 stamp recorded inside `<skill_dir>/.venv/`.
pub fn venv_pyproject_hash_path(skill_dir: &Path) -> PathBuf {
    skill_dir.join(".venv").join(VENV_PYPROJECT_HASH_FILENAME)
}

/// Compute SHA-256 of `<skill_dir>/pyproject.toml` if present as a regular file.
pub fn current_pyproject_hash(skill_dir: &Path) -> Option<String> {
    let path = skill_dir.join("pyproject.toml");
    let meta = std::fs::symlink_metadata(&path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    Some(sha256_hex(&bytes))
}

/// Returns `true` when `<skill_dir>/.venv` exists, has a recorded `.tau-pyproject.sha256` stamp,
/// and that stamp no longer matches `<skill_dir>/pyproject.toml` (e.g. after a dependency bump).
pub fn is_skill_venv_stale(skill_dir: &Path) -> bool {
    if !has_skill_venv(skill_dir) {
        return false;
    }
    let marker_path = venv_pyproject_hash_path(skill_dir);
    let Ok(meta) = std::fs::symlink_metadata(&marker_path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    let Ok(recorded) = std::fs::read_to_string(&marker_path) else {
        return false;
    };
    let Some(current) = current_pyproject_hash(skill_dir) else {
        return false;
    };
    !recorded.trim().eq_ignore_ascii_case(&current)
}

/// Returns `true` when `<skill_dir>/.venv` exists AND is not stale relative to `pyproject.toml`.
pub fn is_skill_venv_ready(skill_dir: &Path) -> bool {
    has_skill_venv(skill_dir) && !is_skill_venv_stale(skill_dir)
}

/// Returns `true` when a profile should automatically receive built-in skills (M8):
/// requires `profile.sync_builtin_skills == true` AND either Telegram is enabled on the profile
/// OR `<workspace>/.agents/` already exists (avoids dropping untracked files into arbitrary repos).
pub fn should_auto_sync_builtin_skills(profile: &ProfileConfig, ws: &Path) -> bool {
    profile.sync_builtin_skills && (profile.telegram.is_some() || ws.join(".agents").is_dir())
}

/// Exact 1-line command to create/sync a built-in skill's `.venv` using `uv`.
pub fn venv_setup_command(skill_dir: &Path) -> String {
    format!("uv sync --project {} --no-dev", skill_dir.display())
}

/// Build the crisp OS-appropriate 1-line install command for missing `ffmpeg` and/or `uv`.
pub fn format_prereq_install_hint(
    has_ffmpeg: bool,
    has_uv: bool,
    is_macos: bool,
) -> Option<String> {
    if has_ffmpeg && has_uv {
        return None;
    }
    if is_macos {
        match (has_ffmpeg, has_uv) {
            (false, false) => Some("brew install ffmpeg uv".to_string()),
            (false, true) => Some("brew install ffmpeg".to_string()),
            (true, false) => Some("brew install uv".to_string()),
            (true, true) => None,
        }
    } else {
        match (has_ffmpeg, has_uv) {
            (false, false) => Some(
                "sudo apt install ffmpeg && curl -LsSf https://astral.sh/uv/install.sh | sh"
                    .to_string(),
            ),
            (false, true) => Some("sudo apt install ffmpeg".to_string()),
            (true, false) => {
                Some("curl -LsSf https://astral.sh/uv/install.sh | sh".to_string())
            }
            (true, true) => None,
        }
    }
}

/// Check whether `uv` and `ffmpeg` are reachable on the current `PATH` (plus standard user/brew
/// install locations so launchd/systemd environments still find Homebrew/uv binaries).
pub fn check_shorts_prereqs() -> ShortsPrereqStatus {
    let mut dirs = collect_search_dirs(std::env::var_os("PATH").as_deref());
    if let Ok(home) = std::env::var("HOME") {
        let home_path = PathBuf::from(home);
        for extra in [home_path.join(".local/bin"), home_path.join(".cargo/bin")] {
            if !dirs.contains(&extra) {
                dirs.push(extra);
            }
        }
    }
    for std_dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
        let p = PathBuf::from(std_dir);
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    check_shorts_prereqs_in_dirs(&dirs, cfg!(target_os = "macos"))
}

/// Testable prerequisite check over an explicit list of search directories and OS flag.
pub fn check_shorts_prereqs_in_dirs(dirs: &[PathBuf], is_macos: bool) -> ShortsPrereqStatus {
    let uv_path = find_executable_in_dirs("uv", dirs);
    let ffmpeg_path = find_executable_in_dirs("ffmpeg", dirs);
    let install_hint =
        format_prereq_install_hint(ffmpeg_path.is_some(), uv_path.is_some(), is_macos);
    ShortsPrereqStatus {
        uv_path,
        ffmpeg_path,
        install_hint,
    }
}

fn collect_search_dirs(path_env: Option<&OsStr>) -> Vec<PathBuf> {
    let Some(raw) = path_env else {
        return Vec::new();
    };
    std::env::split_paths(raw)
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

fn find_executable_in_dirs(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in dirs {
        let cand = dir.join(name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Best-effort pre-warm (or re-sync when `pyproject.toml` changed) of `<skill_dir>/.venv`
/// bounded by [`PREWARM_VENV_TIMEOUT`] (120s) so offline `tau init` never hangs.
pub fn try_prewarm_skill_venv(skill_dir: &Path, uv_path: &Path) -> Result<bool, String> {
    try_prewarm_skill_venv_with_timeout(skill_dir, uv_path, PREWARM_VENV_TIMEOUT)
}

/// Testable core of [`try_prewarm_skill_venv`] with an explicit wall-clock timeout.
pub fn try_prewarm_skill_venv_with_timeout(
    skill_dir: &Path,
    uv_path: &Path,
    timeout: Duration,
) -> Result<bool, String> {
    if is_skill_venv_ready(skill_dir) {
        return Ok(true);
    }
    let Some(pyproject_hash) = current_pyproject_hash(skill_dir) else {
        return Err("pyproject.toml missing".to_string());
    };
    let mut cmd = std::process::Command::new(uv_path);
    cmd.arg("sync")
        .arg("--project")
        .arg(skill_dir)
        .arg("--no-dev")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Put `uv sync` in its own process group so timeout kills the entire subprocess tree
        // (e.g. child downloaders or build helpers) cleanly.
        // SAFETY: `setpgid(0, 0)` is async-signal-safe per POSIX.
        unsafe {
            cmd.pre_exec(|| {
                let _ = nix::unistd::setpgid(
                    nix::unistd::Pid::from_raw(0),
                    nix::unistd::Pid::from_raw(0),
                );
                Ok(())
            });
        }
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to run uv sync: {e}"))?;

    let stderr_handle = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = pipe.read_to_string(&mut buf);
            buf
        })
    });

    let kill_tree = |ch: &mut std::process::Child| {
        #[cfg(unix)]
        {
            let pgid = nix::unistd::Pid::from_raw(-(ch.id() as i32));
            let _ = nix::sys::signal::kill(pgid, nix::sys::signal::Signal::SIGKILL);
        }
        let _ = ch.kill();
        let _ = ch.wait();
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_tree(&mut child);
                    // Drop stderr_handle without blocking in case a grandchild still holds the fd.
                    drop(stderr_handle);
                    return Err(format!("uv sync timed out after {}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => {
                kill_tree(&mut child);
                drop(stderr_handle);
                return Err(format!("failed waiting on uv sync: {err}"));
            }
        }
    };

    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if status.success() && has_skill_venv(skill_dir) {
        let marker_path = venv_pyproject_hash_path(skill_dir);
        if !is_symlink(&marker_path) {
            let _ = write_file_atomic_no_symlink(&marker_path, format!("{pyproject_hash}\n").as_bytes());
        }
        Ok(true)
    } else {
        let first_line = stderr.lines().next().unwrap_or("uv sync exited non-zero");
        Err(first_line.trim().to_string())
    }
}

/// Synchronize all built-in skills across enabled profiles (or one named profile when filtered).
pub fn sync_all_builtin_skills(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
    dry_run: bool,
) -> BuiltinSkillsSyncReport {
    sync_all_builtin_skills_for_version(cfg, profile_filter, env!("CARGO_PKG_VERSION"), dry_run)
}

pub fn sync_all_builtin_skills_for_version(
    cfg: &ResolvedConfig,
    profile_filter: Option<&str>,
    version: &str,
    dry_run: bool,
) -> BuiltinSkillsSyncReport {
    let mut entries = Vec::new();
    let mut profile_names: Vec<&String> = cfg.raw.profiles.keys().collect();
    profile_names.sort();

    for profile_name in profile_names {
        if let Some(filter) = profile_filter {
            if profile_name != filter {
                continue;
            }
        }
        let profile = &cfg.raw.profiles[profile_name];
        if !profile.enabled {
            continue;
        }
        entries.extend(sync_profile_builtin_skills(
            cfg,
            profile_name,
            profile,
            version,
            dry_run,
        ));
    }

    BuiltinSkillsSyncReport {
        version: version.to_string(),
        dry_run,
        entries,
    }
}

pub fn sync_profile_builtin_skills(
    cfg: &ResolvedConfig,
    profile_name: &str,
    profile: &ProfileConfig,
    version: &str,
    dry_run: bool,
) -> Vec<BuiltinSkillSyncEntry> {
    let mut entries = Vec::new();

    if !profile.sync_builtin_skills {
        for pack in BUILTIN_SKILLS {
            entries.push(BuiltinSkillSyncEntry {
                profile: profile_name.to_string(),
                skill: pack.name.to_string(),
                rel_path: String::new(),
                target_path: PathBuf::from(&profile.workspace),
                status: BuiltinSkillFileStatus::SkippedOptOut,
                detail: "sync_builtin_skills = false".to_string(),
            });
        }
        return entries;
    }

    let ws = match expand_tilde_str(&profile.workspace) {
        Ok(p) => p,
        Err(err) => {
            warn!(
                profile = %profile_name,
                workspace = %profile.workspace,
                error = %err,
                "skipping built-in skills sync: failed to expand workspace path"
            );
            for pack in BUILTIN_SKILLS {
                entries.push(BuiltinSkillSyncEntry {
                    profile: profile_name.to_string(),
                    skill: pack.name.to_string(),
                    rel_path: String::new(),
                    target_path: PathBuf::from(&profile.workspace),
                    status: BuiltinSkillFileStatus::SkippedMissing,
                    detail: format!("failed to expand workspace: {err}"),
                });
            }
            return entries;
        }
    };

    if !ws.is_dir() {
        warn!(
            profile = %profile_name,
            workspace = %ws.display(),
            "skipping built-in skills sync: workspace directory does not exist"
        );
        for pack in BUILTIN_SKILLS {
            entries.push(BuiltinSkillSyncEntry {
                profile: profile_name.to_string(),
                skill: pack.name.to_string(),
                rel_path: String::new(),
                target_path: ws.clone(),
                status: BuiltinSkillFileStatus::SkippedMissing,
                detail: "workspace directory does not exist".to_string(),
            });
        }
        return entries;
    }

    if let Err(err) = check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes) {
        warn!(
            profile = %profile_name,
            workspace = %ws.display(),
            error = %err,
            "skipping built-in skills sync: workspace is inside a forbidden prefix"
        );
        for pack in BUILTIN_SKILLS {
            entries.push(BuiltinSkillSyncEntry {
                profile: profile_name.to_string(),
                skill: pack.name.to_string(),
                rel_path: String::new(),
                target_path: ws.clone(),
                status: BuiltinSkillFileStatus::SkippedForbidden,
                detail: format!("forbidden workspace: {err}"),
            });
        }
        return entries;
    }

    if !should_auto_sync_builtin_skills(profile, &ws) {
        for pack in BUILTIN_SKILLS {
            entries.push(BuiltinSkillSyncEntry {
                profile: profile_name.to_string(),
                skill: pack.name.to_string(),
                rel_path: String::new(),
                target_path: ws.clone(),
                status: BuiltinSkillFileStatus::SkippedOptOut,
                detail: "skipped non-Telegram workspace without .agents/ (create .agents/ or enable Telegram to auto-sync)".to_string(),
            });
        }
        return entries;
    }

    let ws_canon = match std::fs::canonicalize(&ws) {
        Ok(c) => c,
        Err(err) => {
            warn!(
                profile = %profile_name,
                workspace = %ws.display(),
                error = %err,
                "skipping built-in skills sync: failed to canonicalize workspace"
            );
            for pack in BUILTIN_SKILLS {
                entries.push(BuiltinSkillSyncEntry {
                    profile: profile_name.to_string(),
                    skill: pack.name.to_string(),
                    rel_path: String::new(),
                    target_path: ws.clone(),
                    status: BuiltinSkillFileStatus::SkippedUnwritable,
                    detail: format!("cannot canonicalize workspace: {err}"),
                });
            }
            return entries;
        }
    };

    for pack in BUILTIN_SKILLS {
        entries.extend(sync_skill_pack_into_workspace(
            profile_name,
            &ws,
            &ws_canon,
            pack,
            version,
            dry_run,
        ));
    }

    entries
}

pub fn sync_skill_pack_into_workspace(
    profile_name: &str,
    ws: &Path,
    ws_canon: &Path,
    pack: &BuiltinSkillPack,
    version: &str,
    dry_run: bool,
) -> Vec<BuiltinSkillSyncEntry> {
    let mut entries = Vec::new();
    let skill_dir = skill_dir_for_workspace(ws, pack.name);

    // Ensure `.agents/skills/<pack>` exists without ever traversing or creating symlinks.
    if let Err(err) = ensure_confined_dir(ws, ws_canon, &skill_dir, dry_run) {
        let (status, detail) = err.into_status_and_detail();
        warn!(
            profile = %profile_name,
            skill = %pack.name,
            path = %skill_dir.display(),
            detail = %detail,
            "skipping built-in skill sync due to directory safety/permission check"
        );
        entries.push(BuiltinSkillSyncEntry {
            profile: profile_name.to_string(),
            skill: pack.name.to_string(),
            rel_path: String::new(),
            target_path: skill_dir,
            status,
            detail,
        });
        return entries;
    }

    let manifest_path = skill_dir.join(MANAGED_MANIFEST_FILENAME);
    let prev_manifest = read_manifest_if_safe(&manifest_path);
    let mut next_files: BTreeMap<String, String> = BTreeMap::new();
    let mut any_file_written_or_adopted = false;

    for file in pack.files {
        if !is_safe_rel_path(file.rel_path) {
            warn!(
                profile = %profile_name,
                skill = %pack.name,
                rel_path = %file.rel_path,
                "refusing unsafe embedded relative path"
            );
            entries.push(BuiltinSkillSyncEntry {
                profile: profile_name.to_string(),
                skill: pack.name.to_string(),
                rel_path: file.rel_path.to_string(),
                target_path: skill_dir.join(file.rel_path),
                status: BuiltinSkillFileStatus::SkippedForbidden,
                detail: "unsafe relative path".to_string(),
            });
            continue;
        }

        let target_path = skill_dir.join(file.rel_path);
        if let Some(parent) = target_path.parent() {
            if let Err(err) = ensure_confined_dir(ws, ws_canon, parent, dry_run) {
                let (status, detail) = err.into_status_and_detail();
                warn!(
                    profile = %profile_name,
                    skill = %pack.name,
                    path = %parent.display(),
                    detail = %detail,
                    "skipping built-in skill file due to parent directory safety check"
                );
                entries.push(BuiltinSkillSyncEntry {
                    profile: profile_name.to_string(),
                    skill: pack.name.to_string(),
                    rel_path: file.rel_path.to_string(),
                    target_path,
                    status,
                    detail,
                });
                continue;
            }
        }

        let embedded_hash = sha256_hex(file.content.as_bytes());
        match std::fs::symlink_metadata(&target_path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if dry_run {
                    entries.push(BuiltinSkillSyncEntry {
                        profile: profile_name.to_string(),
                        skill: pack.name.to_string(),
                        rel_path: file.rel_path.to_string(),
                        target_path,
                        status: BuiltinSkillFileStatus::WouldCreate,
                        detail: format!("would create managed file (v{version})"),
                    });
                } else {
                    match write_file_atomic_no_symlink(&target_path, file.content.as_bytes()) {
                        Ok(()) => {
                            next_files.insert(file.rel_path.to_string(), embedded_hash);
                            any_file_written_or_adopted = true;
                            entries.push(BuiltinSkillSyncEntry {
                                profile: profile_name.to_string(),
                                skill: pack.name.to_string(),
                                rel_path: file.rel_path.to_string(),
                                target_path,
                                status: BuiltinSkillFileStatus::Created,
                                detail: format!("created managed file (v{version})"),
                            });
                        }
                        Err(werr) => {
                            warn!(
                                profile = %profile_name,
                                skill = %pack.name,
                                path = %target_path.display(),
                                error = %werr,
                                "skipping built-in skill file: not writable"
                            );
                            entries.push(BuiltinSkillSyncEntry {
                                profile: profile_name.to_string(),
                                skill: pack.name.to_string(),
                                rel_path: file.rel_path.to_string(),
                                target_path,
                                status: BuiltinSkillFileStatus::SkippedUnwritable,
                                detail: format!("not writable: {werr}"),
                            });
                        }
                    }
                }
            }
            Err(err) => {
                entries.push(BuiltinSkillSyncEntry {
                    profile: profile_name.to_string(),
                    skill: pack.name.to_string(),
                    rel_path: file.rel_path.to_string(),
                    target_path,
                    status: BuiltinSkillFileStatus::SkippedUnwritable,
                    detail: format!("failed to inspect file: {err}"),
                });
            }
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    warn!(
                        profile = %profile_name,
                        skill = %pack.name,
                        path = %target_path.display(),
                        "skipping built-in skill file: symlink target is not allowed"
                    );
                    entries.push(BuiltinSkillSyncEntry {
                        profile: profile_name.to_string(),
                        skill: pack.name.to_string(),
                        rel_path: file.rel_path.to_string(),
                        target_path,
                        status: BuiltinSkillFileStatus::SkippedSymlink,
                        detail: "refusing to overwrite symlink".to_string(),
                    });
                    continue;
                }
                if !meta.is_file() {
                    entries.push(BuiltinSkillSyncEntry {
                        profile: profile_name.to_string(),
                        skill: pack.name.to_string(),
                        rel_path: file.rel_path.to_string(),
                        target_path,
                        status: BuiltinSkillFileStatus::SkippedNotFile,
                        detail: "target exists and is not a regular file".to_string(),
                    });
                    continue;
                }

                let existing_bytes = match std::fs::read(&target_path) {
                    Ok(b) => b,
                    Err(rerr) => {
                        if let Some(prev_h) = prev_manifest
                            .as_ref()
                            .and_then(|m| m.files.get(file.rel_path))
                        {
                            next_files.insert(file.rel_path.to_string(), prev_h.clone());
                        }
                        entries.push(BuiltinSkillSyncEntry {
                            profile: profile_name.to_string(),
                            skill: pack.name.to_string(),
                            rel_path: file.rel_path.to_string(),
                            target_path,
                            status: BuiltinSkillFileStatus::SkippedUnwritable,
                            detail: format!("not readable: {rerr}"),
                        });
                        continue;
                    }
                };
                let disk_hash = sha256_hex(&existing_bytes);

                if disk_hash == embedded_hash {
                    next_files.insert(file.rel_path.to_string(), embedded_hash);
                    any_file_written_or_adopted = true;
                    entries.push(BuiltinSkillSyncEntry {
                        profile: profile_name.to_string(),
                        skill: pack.name.to_string(),
                        rel_path: file.rel_path.to_string(),
                        target_path,
                        status: BuiltinSkillFileStatus::Unchanged,
                        detail: "up to date".to_string(),
                    });
                    continue;
                }

                // Content differs from embedded pack: check whether on-disk bytes still match
                // the hash recorded by `tau` on the previous sync.
                let prev_recorded_hash = prev_manifest
                    .as_ref()
                    .and_then(|m| m.files.get(file.rel_path));

                if prev_recorded_hash.map(String::as_str) == Some(disk_hash.as_str()) {
                    // Untouched since last tau sync -> safe to upgrade.
                    if dry_run {
                        entries.push(BuiltinSkillSyncEntry {
                            profile: profile_name.to_string(),
                            skill: pack.name.to_string(),
                            rel_path: file.rel_path.to_string(),
                            target_path,
                            status: BuiltinSkillFileStatus::WouldUpdate,
                            detail: format!("would update untouched managed file to v{version}"),
                        });
                    } else {
                        match write_file_atomic_no_symlink(&target_path, file.content.as_bytes()) {
                            Ok(()) => {
                                next_files.insert(file.rel_path.to_string(), embedded_hash);
                                any_file_written_or_adopted = true;
                                if file.rel_path == "pyproject.toml" && has_skill_venv(&skill_dir) {
                                    // Mark existing .venv stale so `tau doctor` and `try_prewarm_skill_venv`
                                    // trigger `uv sync` to pick up updated Python dependencies.
                                    let marker = venv_pyproject_hash_path(&skill_dir);
                                    if !is_symlink(&marker) {
                                        let _ = write_file_atomic_no_symlink(
                                            &marker,
                                            b"stale-pyproject-updated\n",
                                        );
                                    }
                                }
                                entries.push(BuiltinSkillSyncEntry {
                                    profile: profile_name.to_string(),
                                    skill: pack.name.to_string(),
                                    rel_path: file.rel_path.to_string(),
                                    target_path,
                                    status: BuiltinSkillFileStatus::Updated,
                                    detail: format!("updated managed file to v{version}"),
                                });
                            }
                            Err(werr) => {
                                warn!(
                                    profile = %profile_name,
                                    skill = %pack.name,
                                    path = %target_path.display(),
                                    error = %werr,
                                    "skipping built-in skill update: not writable"
                                );
                                entries.push(BuiltinSkillSyncEntry {
                                    profile: profile_name.to_string(),
                                    skill: pack.name.to_string(),
                                    rel_path: file.rel_path.to_string(),
                                    target_path,
                                    status: BuiltinSkillFileStatus::SkippedUnwritable,
                                    detail: format!("not writable: {werr}"),
                                });
                            }
                        }
                    }
                } else {
                    // Locally modified (or pre-existing custom version): NEVER clobber!
                    if let Some(prev_h) = prev_recorded_hash {
                        next_files.insert(file.rel_path.to_string(), prev_h.clone());
                    }
                    warn!(
                        profile = %profile_name,
                        skill = %pack.name,
                        file = %file.rel_path,
                        path = %target_path.display(),
                        "skipping built-in skill file because it was locally modified (preserving user edits)"
                    );
                    entries.push(BuiltinSkillSyncEntry {
                        profile: profile_name.to_string(),
                        skill: pack.name.to_string(),
                        rel_path: file.rel_path.to_string(),
                        target_path,
                        status: BuiltinSkillFileStatus::SkippedModified,
                        detail: "locally modified — preserved without overwriting".to_string(),
                    });
                }
            }
        }
    }

    if !dry_run && any_file_written_or_adopted {
        let next_manifest = SkillManagedManifest {
            schema_version: MANAGED_MANIFEST_SCHEMA_VERSION,
            skill: pack.name.to_string(),
            tau_version: version.to_string(),
            files: next_files,
        };
        if prev_manifest.as_ref() != Some(&next_manifest) {
            if let Ok(serialized) = serde_json::to_string_pretty(&next_manifest) {
                let mut payload = serialized;
                payload.push('\n');
                if !is_symlink(&manifest_path) {
                    if let Err(err) = write_file_atomic_no_symlink(&manifest_path, payload.as_bytes())
                    {
                        warn!(
                            profile = %profile_name,
                            skill = %pack.name,
                            path = %manifest_path.display(),
                            error = %err,
                            "failed to write built-in skill managed manifest"
                        );
                    }
                }
            }
        }
    }

    entries
}

/// Pure read-only audit of built-in skills across enabled profiles for `tau doctor`.
pub fn audit_builtin_skills(cfg: &ResolvedConfig) -> Vec<BuiltinSkillProfileAudit> {
    let mut audits = Vec::new();
    let mut profile_names: Vec<&String> = cfg.raw.profiles.keys().collect();
    profile_names.sort();

    for profile_name in profile_names {
        let profile = &cfg.raw.profiles[profile_name];
        if !profile.enabled || !profile.sync_builtin_skills {
            continue;
        }
        let Ok(ws) = expand_tilde_str(&profile.workspace) else {
            continue;
        };
        if !ws.is_dir() {
            continue;
        }
        if !should_auto_sync_builtin_skills(profile, &ws) {
            continue;
        }
        if check_workspace_not_forbidden(&ws, &cfg.forbidden_prefixes).is_err() {
            continue;
        }

        for pack in BUILTIN_SKILLS {
            audits.push(audit_skill_pack_in_workspace(profile_name, &ws, pack));
        }
    }
    audits
}

pub fn audit_skill_pack_in_workspace(
    profile_name: &str,
    ws: &Path,
    pack: &BuiltinSkillPack,
) -> BuiltinSkillProfileAudit {
    let skill_dir = skill_dir_for_workspace(ws, pack.name);
    let mut missing_files = 0usize;
    let mut outdated_managed_files = 0usize;
    let mut modified_files = 0usize;
    let mut symlink_violations = 0usize;

    // Check intermediate path components (`.agents`, `.agents/skills`, `<pack>`) for symlinks.
    if has_symlink_component(ws, &skill_dir) {
        symlink_violations += 1;
    }

    let manifest_path = skill_dir.join(MANAGED_MANIFEST_FILENAME);
    let manifest = read_manifest_if_safe(&manifest_path);

    for file in pack.files {
        let target_path = skill_dir.join(file.rel_path);
        if has_symlink_component(ws, &target_path) {
            symlink_violations += 1;
            continue;
        }
        match std::fs::symlink_metadata(&target_path) {
            Err(_) => {
                missing_files += 1;
            }
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    symlink_violations += 1;
                    continue;
                }
                if !meta.is_file() {
                    missing_files += 1;
                    continue;
                }
                let Ok(bytes) = std::fs::read(&target_path) else {
                    missing_files += 1;
                    continue;
                };
                let disk_hash = sha256_hex(&bytes);
                let embedded_hash = sha256_hex(file.content.as_bytes());
                if disk_hash != embedded_hash {
                    let prev_recorded = manifest.as_ref().and_then(|m| m.files.get(file.rel_path));
                    if prev_recorded.map(String::as_str) == Some(disk_hash.as_str()) {
                        outdated_managed_files += 1;
                    } else {
                        modified_files += 1;
                    }
                }
            }
        }
    }

    BuiltinSkillProfileAudit {
        profile: profile_name.to_string(),
        skill: pack.name.to_string(),
        venv_ready: is_skill_venv_ready(&skill_dir),
        manifest_present: manifest.is_some(),
        manifest_version: manifest.map(|m| m.tau_version),
        skill_dir,
        missing_files,
        outdated_managed_files,
        modified_files,
        symlink_violations,
    }
}

fn read_manifest_if_safe(manifest_path: &Path) -> Option<SkillManagedManifest> {
    let meta = std::fs::symlink_metadata(manifest_path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn is_safe_rel_path(rel_path: &str) -> bool {
    if rel_path.is_empty() || rel_path.contains('\\') {
        return false;
    }
    let p = Path::new(rel_path);
    let mut saw_component = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => saw_component = true,
            _ => return false,
        }
    }
    saw_component
}

fn skill_root_from_entry(target_path: &Path, rel_path: &str) -> Option<PathBuf> {
    let depth = Path::new(rel_path).components().count();
    let mut cur = target_path;
    for _ in 0..depth {
        cur = cur.parent()?;
    }
    Some(cur.to_path_buf())
}

fn has_symlink_component(ws: &Path, target: &Path) -> bool {
    let Ok(rel) = target.strip_prefix(ws) else {
        return false;
    };
    let mut cur = ws.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        if is_symlink(&cur) {
            return true;
        }
    }
    false
}

enum DirCheckError {
    Symlink(String),
    NotDir(String),
    OutsideWorkspace(String),
    Io(String),
}

impl DirCheckError {
    fn into_status_and_detail(self) -> (BuiltinSkillFileStatus, String) {
        match self {
            Self::Symlink(d) => (BuiltinSkillFileStatus::SkippedSymlink, d),
            Self::NotDir(d) => (BuiltinSkillFileStatus::SkippedNotFile, d),
            Self::OutsideWorkspace(d) => (BuiltinSkillFileStatus::SkippedForbidden, d),
            Self::Io(d) => (BuiltinSkillFileStatus::SkippedUnwritable, d),
        }
    }
}

fn ensure_confined_dir(
    ws: &Path,
    ws_canon: &Path,
    target_dir: &Path,
    dry_run: bool,
) -> Result<(), DirCheckError> {
    let rel = target_dir
        .strip_prefix(ws)
        .map_err(|_| DirCheckError::OutsideWorkspace("path escapes workspace root".to_string()))?;

    let mut cur = ws.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => cur.push(seg),
            _ => {
                return Err(DirCheckError::OutsideWorkspace(
                    "invalid path component".to_string(),
                ))
            }
        }
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(DirCheckError::Symlink(format!(
                        "refusing to traverse symlink directory {}",
                        cur.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(DirCheckError::NotDir(format!(
                        "expected directory at {}",
                        cur.display()
                    )));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if !dry_run {
                    std::fs::create_dir(&cur)
                        .map_err(|e| DirCheckError::Io(format!("create_dir failed: {e}")))?;
                }
            }
            Err(err) => {
                return Err(DirCheckError::Io(format!(
                    "failed to inspect {}: {err}",
                    cur.display()
                )));
            }
        }
    }

    if !dry_run {
        let canon = std::fs::canonicalize(target_dir)
            .map_err(|e| DirCheckError::Io(format!("canonicalize failed: {e}")))?;
        if !canon.starts_with(ws_canon) {
            return Err(DirCheckError::OutsideWorkspace(
                "resolved directory escapes workspace root".to_string(),
            ));
        }
    }
    Ok(())
}

fn write_file_atomic_no_symlink(target_path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = target_path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "target has no parent")
    })?;
    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("skill-file");
    let tmp_path = parent.join(format!(".{file_name}.tau-tmp-{}", Uuid::new_v4()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_short_brief_video_is_valid_zero_pii_and_passes_skills_audit() {
        assert_eq!(SHORT_BRIEF_VIDEO_FILES.len(), 12);
        let skill_md = SHORT_BRIEF_VIDEO_FILES
            .iter()
            .find(|f| f.rel_path == "SKILL.md")
            .expect("SKILL.md must be embedded");
        assert!(
            skill_md.content.len() <= crate::skills_audit::MAX_SKILL_BYTES,
            "embedded SKILL.md must be <= {} bytes, got {}",
            crate::skills_audit::MAX_SKILL_BYTES,
            skill_md.content.len()
        );
        let audit = crate::skills_audit::audit_skill_content(
            Path::new("skills/short-brief-video/SKILL.md"),
            skill_md.content,
        );
        assert_eq!(
            audit.status,
            crate::skills_audit::AuditStatus::Pass,
            "embedded short-brief-video SKILL.md must PASS audit with 0 findings: {audit:?}"
        );
        assert!(audit.findings.is_empty());
    }

    #[test]
    fn prereq_install_hints_are_os_specific_and_concise() {
        assert_eq!(
            format_prereq_install_hint(false, false, true).as_deref(),
            Some("brew install ffmpeg uv")
        );
        assert_eq!(
            format_prereq_install_hint(false, true, true).as_deref(),
            Some("brew install ffmpeg")
        );
        assert_eq!(
            format_prereq_install_hint(true, false, true).as_deref(),
            Some("brew install uv")
        );
        assert_eq!(format_prereq_install_hint(true, true, true), None);

        assert_eq!(
            format_prereq_install_hint(false, false, false).as_deref(),
            Some("sudo apt install ffmpeg && curl -LsSf https://astral.sh/uv/install.sh | sh")
        );
        assert_eq!(
            format_prereq_install_hint(false, true, false).as_deref(),
            Some("sudo apt install ffmpeg")
        );
        assert_eq!(
            format_prereq_install_hint(true, false, false).as_deref(),
            Some("curl -LsSf https://astral.sh/uv/install.sh | sh")
        );
        assert_eq!(format_prereq_install_hint(true, true, false), None);
    }
}
