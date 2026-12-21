//! Native `tau memory` & `tau search`: WAL-mode SQLite dual-FTS5 (`unicode61` + `trigram`),
//! incremental SHA-256 workspace & board indexing, temporal decay, MMR diversity dedupe,
//! optional SHA-256-cached local embeddings schema, and deterministic Markdown hygiene primitives.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use anyhow::{anyhow, bail, Context, Result};
use chrono::{NaiveDate, Utc};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{expand_tilde_str, ResolvedConfig};
use crate::db::unix_now;

pub const MEMORY_MD_WARN_BYTES: usize = 4 * 1024;
pub const STATE_MD_WARN_WORDS: usize = 1_500;
pub const AGENTS_MD_WARN_WORDS: usize = 1_200;

const EVERGREEN_FILES: &[&str] = &["MEMORY.md", "STATE.md", "USER.md", "LEARNINGS.md"];
const MAX_READ_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB safety cap for `memory get`
const MMR_LAMBDA: f64 = 0.7;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertDocInput {
    pub source: String, // "turn" | "workspace" | "board"
    pub profile: String,
    pub path_or_id: String,
    pub title: String,
    pub content: String,
    pub updated_at: i64,
    pub mtime: i64,
    pub is_evergreen: bool,
}

#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub query: String,
    pub profile: Option<String>,
    pub source: Option<String>, // None or "all" | "turn" | "workspace" | "board"
    pub since_secs: Option<i64>,
    pub limit: usize,
    pub decay_half_life_days: f64,
    pub now: i64,
}

impl SearchRequest {
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            profile: None,
            source: None,
            since_secs: None,
            limit: 8,
            decay_half_life_days: 30.0,
            now: unix_now(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: i64,
    pub source: String,
    pub profile: String,
    pub path_or_id: String,
    pub title: String,
    pub snippet: String,
    pub score: f64,
    pub raw_bm25: f64,
    pub decay_factor: f64,
    pub updated_at: i64,
    pub is_evergreen: bool,
    pub matched_via: String, // "fts" | "trigram"
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecentTurnRow {
    pub id: i64,
    pub path_or_id: String,
    pub title: String,
    pub content: String,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReindexReport {
    pub indexed: usize,
    pub skipped: usize,
    pub removed: usize,
    pub board_indexed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemorySlice {
    pub path: String,
    pub from_line: usize,
    pub to_line: usize,
    pub total_lines: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SupersedeReport {
    pub file: String,
    pub archive_path: String,
    pub replacements: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpiredEntry {
    pub file: String,
    pub line_number: usize,
    pub expires_on: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpireReport {
    pub workspace: String,
    pub dry_run: bool,
    pub archive_path: Option<String>,
    pub expired: Vec<ExpiredEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceFileBudget {
    pub name: String,
    pub exists: bool,
    pub bytes: usize,
    pub words: usize,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceMemorySummary {
    pub profile: String,
    pub workspace: String,
    pub daily_log_count: usize,
    pub files: Vec<WorkspaceFileBudget>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryStatsReport {
    pub db_path: String,
    pub db_bytes: u64,
    pub total_docs: usize,
    pub by_source: BTreeMap<String, usize>,
    pub embed_files: usize,
    pub embed_chunks: usize,
    pub last_updated_at: Option<i64>,
    pub workspaces: Vec<WorkspaceMemorySummary>,
}

/// Thread-safe handle to `memory.sqlite` (WAL mode, dual FTS5).
pub struct MemoryStore {
    conn: Mutex<Connection>,
    path: PathBuf,
}

impl MemoryStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create memory db parent dir {}", parent.display())
                })?;
            }
        }
        let mut conn = Connection::open(path)
            .with_context(|| format!("failed to open memory sqlite db {}", path.display()))?;
        init_schema(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            path: path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow!("memory sqlite connection mutex poisoned"))
    }

    /// Upsert a document, skipping write when `(source, profile, path_or_id)` already has
    /// an identical `sha256` and `mtime`. Returns `true` if inserted or updated.
    pub fn upsert_doc(&self, input: UpsertDocInput) -> Result<bool> {
        let digest = sha256_hex(&input.content);
        let conn = self.lock_conn()?;

        let existing: Option<(String, i64, i64)> = conn
            .query_row(
                "SELECT sha256, mtime, updated_at FROM docs
                 WHERE source = ?1 AND profile = ?2 AND path_or_id = ?3",
                params![input.source, input.profile, input.path_or_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;

        if let Some((old_sha, old_mtime, old_updated)) = existing {
            if old_sha == digest && old_mtime == input.mtime && old_updated == input.updated_at {
                return Ok(false);
            }
        }

        conn.execute(
            "INSERT INTO docs (source, profile, path_or_id, title, content, sha256, updated_at, mtime, is_evergreen)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(source, profile, path_or_id) DO UPDATE SET
               title = excluded.title,
               content = excluded.content,
               sha256 = excluded.sha256,
               updated_at = excluded.updated_at,
               mtime = excluded.mtime,
               is_evergreen = excluded.is_evergreen",
            params![
                input.source,
                input.profile,
                input.path_or_id,
                input.title,
                input.content,
                digest,
                input.updated_at,
                input.mtime,
                if input.is_evergreen { 1 } else { 0 },
            ],
        )?;
        Ok(true)
    }

    /// Record a completed `tau` turn (interactive, `/bg`, or `tau trigger`) into `memory.sqlite`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_turn(
        &self,
        profile: &str,
        turn_key: &str,
        origin: &str,
        backend_id: &str,
        prompt: &str,
        reply: &str,
        now: i64,
    ) -> Result<bool> {
        let clean_prompt = prompt.trim();
        let clean_reply = reply.trim();
        if clean_prompt.is_empty() && clean_reply.is_empty() {
            return Ok(false);
        }
        let first_line = clean_prompt
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("turn")
            .trim();
        let title = truncate_chars(first_line, 120);
        let content = format!(
            "Origin: {origin} | Backend: {backend_id}\n\nUser:\n{clean_prompt}\n\nAssistant:\n{clean_reply}"
        );
        let short_hash = &sha256_hex(&format!("{now}:{turn_key}:{clean_prompt}"))[..10];
        let path_or_id = format!("turn:{now}:{turn_key}:{short_hash}");
        self.upsert_doc(UpsertDocInput {
            source: "turn".to_string(),
            profile: profile.to_string(),
            path_or_id,
            title,
            content,
            updated_at: now,
            mtime: now,
            is_evergreen: false,
        })
    }

    /// Fetch the most recent recorded turns for `profile` (ordered newest-first, then returned oldest-first).
    pub fn recent_turns(&self, profile: &str, limit: usize) -> Result<Vec<RecentTurnRow>> {
        let cap = limit.clamp(1, 50) as i64;
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, path_or_id, title, content, updated_at
             FROM docs
             WHERE source = 'turn' AND profile = ?1
             ORDER BY updated_at DESC, id DESC
             LIMIT ?2",
        )?;
        let mut rows: Vec<RecentTurnRow> = stmt
            .query_map(params![profile, cap], |r| {
                Ok(RecentTurnRow {
                    id: r.get(0)?,
                    path_or_id: r.get(1)?,
                    title: r.get(2)?,
                    content: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.reverse();
        Ok(rows)
    }

    /// Fetch the most recent recorded turns for a specific chat/topic `turn_key` across ANY
    /// backend (ordered oldest-first). Filters in Rust so special characters in `turn_key` never
    /// interact with SQL LIKE patterns.
    pub fn recent_turns_for_key(
        &self,
        profile: &str,
        turn_key: &str,
        limit: usize,
    ) -> Result<Vec<RecentTurnRow>> {
        let cap = limit.clamp(1, 20);
        let needle = format!(":{turn_key}:");
        let all = self.recent_turns(profile, 40)?;
        let mut matched: Vec<RecentTurnRow> = all
            .into_iter()
            .filter(|row| row.path_or_id.contains(&needle))
            .collect();
        if matched.len() > cap {
            let drain = matched.len() - cap;
            matched.drain(..drain);
        }
        Ok(matched)
    }

    /// Incrementally index a profile's workspace Markdown files (`MEMORY.md`, `STATE.md`, `USER.md`,
    /// `LEARNINGS.md`, and `memory/*.md`, explicitly excluding `memory-archive/`).
    pub fn reindex_workspace(&self, profile: &str, workspace: &Path) -> Result<ReindexReport> {
        let mut report = ReindexReport::default();
        if !workspace.is_dir() {
            return Ok(report);
        }

        let mut seen_paths: HashSet<String> = HashSet::new();

        // Evergreen root files
        for name in EVERGREEN_FILES {
            let p = workspace.join(name);
            if p.is_file() {
                if let Some((path_key, changed)) =
                    self.index_markdown_file(profile, workspace, &p, true)?
                {
                    seen_paths.insert(path_key);
                    if changed {
                        report.indexed += 1;
                    } else {
                        report.skipped += 1;
                    }
                }
            }
        }

        // Daily / episodic logs in `<workspace>/memory/*.md` (NEVER `memory-archive/`!)
        let mem_dir = workspace.join("memory");
        if mem_dir.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&mem_dir)
                .with_context(|| format!("failed reading {}", mem_dir.display()))?
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("md"))
                            .unwrap_or(false)
                })
                .collect();
            entries.sort();

            for path in entries {
                if let Some((path_key, changed)) =
                    self.index_markdown_file(profile, workspace, &path, false)?
                {
                    seen_paths.insert(path_key);
                    if changed {
                        report.indexed += 1;
                    } else {
                        report.skipped += 1;
                    }
                }
            }
        }

        // Prune workspace rows for this profile whose source files no longer exist
        let conn = self.lock_conn()?;
        let existing_paths: Vec<String> = {
            let mut stmt = conn.prepare(
                "SELECT path_or_id FROM docs WHERE source = 'workspace' AND profile = ?1",
            )?;
            let rows = stmt
                .query_map(params![profile], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };

        for old_path in existing_paths {
            if !seen_paths.contains(&old_path) {
                conn.execute(
                    "DELETE FROM docs WHERE source = 'workspace' AND profile = ?1 AND path_or_id = ?2",
                    params![profile, old_path],
                )?;
                report.removed += 1;
            }
        }

        Ok(report)
    }

    fn index_markdown_file(
        &self,
        profile: &str,
        workspace: &Path,
        file_path: &Path,
        is_evergreen: bool,
    ) -> Result<Option<(String, bool)>> {
        let meta = std::fs::metadata(file_path)?;
        if meta.len() > MAX_READ_BYTES {
            return Ok(None);
        }
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or_else(unix_now);

        let content = match std::fs::read_to_string(file_path) {
            Ok(s) => s,
            Err(_) => return Ok(None), // skip unreadable/non-UTF8 files cleanly
        };

        let rel = file_path
            .strip_prefix(workspace)
            .unwrap_or(file_path)
            .to_string_lossy()
            .replace('\\', "/");

        // For dated daily notes (`memory/YYYY-MM-DD.md`), anchor `updated_at` to that date
        // so temporal decay reflects log date rather than incidental filesystem touches.
        let updated_at = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|stem| NaiveDate::parse_from_str(stem, "%Y-%m-%d").ok())
            .and_then(|d| d.and_hms_opt(12, 0, 0))
            .map(|dt| dt.and_utc().timestamp())
            .unwrap_or(mtime);

        let title = extract_markdown_title(&content).unwrap_or_else(|| rel.clone());
        let path_or_id = file_path.display().to_string();

        let changed = self.upsert_doc(UpsertDocInput {
            source: "workspace".to_string(),
            profile: profile.to_string(),
            path_or_id: path_or_id.clone(),
            title,
            content,
            updated_at,
            mtime,
            is_evergreen,
        })?;
        Ok(Some((path_or_id, changed)))
    }

    /// Incrementally index cards, labels, comments, and proofs from a native `board.sqlite` DB.
    pub fn reindex_board(&self, board_db_path: &Path) -> Result<ReindexReport> {
        let mut report = ReindexReport::default();
        if !board_db_path.is_file() {
            return Ok(report);
        }

        let bconn = Connection::open_with_flags(
            board_db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("failed to open board db {}", board_db_path.display()))?;
        let _ = bconn.pragma_update(None, "busy_timeout", 2000);

        let has_tasks: bool = bconn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'tasks'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !has_tasks {
            return Ok(report);
        }

        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut stmt = bconn.prepare(
            "SELECT id, title, notes, status, assignee, priority, summary, updated_at
             FROM tasks",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, i64>(7)?,
            ))
        })?;

        for row in rows {
            let (id, title, notes, status, assignee, priority, summary, updated_at) = row?;

            let labels: Vec<String> = bconn
                .prepare("SELECT label FROM task_labels WHERE task_id = ?1 ORDER BY label")
                .and_then(|mut s| {
                    let mapped = s.query_map(params![id], |r| r.get::<_, String>(0))?;
                    mapped.collect::<rusqlite::Result<Vec<_>>>()
                })
                .unwrap_or_default();

            let comments: Vec<String> = bconn
                .prepare("SELECT author, body FROM task_comments WHERE task_id = ?1 ORDER BY id ASC")
                .and_then(|mut s| {
                    let mapped = s.query_map(params![id], |r| {
                        Ok(format!("{}: {}", r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?;
                    mapped.collect::<rusqlite::Result<Vec<_>>>()
                })
                .unwrap_or_default();

            let proofs: Vec<String> = bconn
                .prepare("SELECT kind, value FROM task_proofs WHERE task_id = ?1 ORDER BY id ASC")
                .and_then(|mut s| {
                    let mapped = s.query_map(params![id], |r| {
                        Ok(format!("{}: {}", r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?;
                    mapped.collect::<rusqlite::Result<Vec<_>>>()
                })
                .unwrap_or_default();

            let mut content = format!("Status: {status} | Priority: {priority}");
            if !assignee.is_empty() {
                content.push_str(&format!(" | Assignee: {assignee}"));
            }
            if !labels.is_empty() {
                content.push_str(&format!(" | Labels: {}", labels.join(", ")));
            }
            if !notes.trim().is_empty() {
                content.push_str("\n\n");
                content.push_str(notes.trim());
            }
            if !summary.trim().is_empty() {
                content.push_str("\n\nSummary:\n");
                content.push_str(summary.trim());
            }
            if !comments.is_empty() {
                content.push_str("\n\nComments:\n- ");
                content.push_str(&comments.join("\n- "));
            }
            if !proofs.is_empty() {
                content.push_str("\n\nProofs:\n- ");
                content.push_str(&proofs.join("\n- "));
            }

            let path_or_id = format!("board:{id}");
            seen_ids.insert(path_or_id.clone());

            let changed = self.upsert_doc(UpsertDocInput {
                source: "board".to_string(),
                profile: "board".to_string(),
                path_or_id,
                title: format!("[{status}] {id}: {title}"),
                content,
                updated_at,
                mtime: updated_at,
                is_evergreen: false,
            })?;
            if changed {
                report.board_indexed += 1;
                report.indexed += 1;
            } else {
                report.skipped += 1;
            }
        }

        // Remove board docs whose cards were deleted
        let conn = self.lock_conn()?;
        let existing_ids: Vec<String> = {
            let mut s = conn.prepare("SELECT path_or_id FROM docs WHERE source = 'board'")?;
            let rows = s
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        for old_id in existing_ids {
            if !seen_ids.contains(&old_id) {
                conn.execute(
                    "DELETE FROM docs WHERE source = 'board' AND path_or_id = ?1",
                    params![old_id],
                )?;
                report.removed += 1;
            }
        }

        Ok(report)
    }

    /// Reindex all configured enabled profile workspaces (optionally filtered to one profile)
    /// plus `board.sqlite` if present.
    pub fn reindex_from_config(
        &self,
        cfg: &ResolvedConfig,
        profile_filter: Option<&str>,
    ) -> Result<ReindexReport> {
        let mut total = ReindexReport::default();

        for (name, pcfg) in &cfg.raw.profiles {
            if !pcfg.enabled {
                continue;
            }
            if let Some(filter) = profile_filter {
                if name != filter {
                    continue;
                }
            }
            let ws = expand_tilde_str(&pcfg.workspace)?;
            let r = self.reindex_workspace(name, &ws)?;
            total.indexed += r.indexed;
            total.skipped += r.skipped;
            total.removed += r.removed;
        }

        if profile_filter.is_none() {
            if let Some(board_path) = resolve_optional_board_db(cfg) {
                if board_path.is_file() {
                    let r = self.reindex_board(&board_path)?;
                    total.indexed += r.indexed;
                    total.skipped += r.skipped;
                    total.removed += r.removed;
                    total.board_indexed += r.board_indexed;
                }
            }
        }

        Ok(total)
    }

    /// Search `memory.sqlite` using dual FTS5 (`unicode61` BM25 + `trigram` fallback/blending),
    /// exponential temporal decay on non-evergreen docs (exempting evergreen files), and MMR dedupe.
    pub fn search(&self, req: &SearchRequest) -> Result<Vec<SearchHit>> {
        let trimmed = req.query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let limit = req.limit.clamp(1, 50);
        let candidate_cap = (limit * 4).max(32) as i64;
        let source_filter = req
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
            .map(str::to_ascii_lowercase);
        let profile_filter = req
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let min_ts = req.since_secs.map(|s| req.now - s.max(0));

        let conn = self.lock_conn()?;
        let mut by_id: HashMap<i64, CandidateRow> = HashMap::new();

        // 1. Primary unicode61 BM25 search
        if let Some(fts_query) = build_fts_query(trimmed) {
            let mut stmt = conn.prepare(
                "SELECT d.id, d.source, d.profile, d.path_or_id, d.title, d.content,
                        d.updated_at, d.is_evergreen,
                        bm25(docs_fts, 3.0, 1.0, 1.5) AS rank,
                        snippet(docs_fts, 1, '[', ']', '…', 24) AS snip
                 FROM docs_fts
                 JOIN docs d ON d.id = docs_fts.rowid
                 WHERE docs_fts MATCH ?1
                   AND (?2 IS NULL OR d.profile = ?2)
                   AND (?3 IS NULL OR d.source = ?3)
                   AND (?4 IS NULL OR d.updated_at >= ?4)
                 ORDER BY rank ASC
                 LIMIT ?5",
            )?;
            let rows = stmt.query_map(
                params![
                    fts_query,
                    profile_filter.as_deref(),
                    source_filter.as_deref(),
                    min_ts,
                    candidate_cap,
                ],
                |r| {
                    Ok(CandidateRow {
                        id: r.get(0)?,
                        source: r.get(1)?,
                        profile: r.get(2)?,
                        path_or_id: r.get(3)?,
                        title: r.get(4)?,
                        content: r.get(5)?,
                        updated_at: r.get(6)?,
                        is_evergreen: r.get::<_, i64>(7)? != 0,
                        raw_bm25: r.get(8)?,
                        snippet: r.get(9)?,
                        matched_via: "fts".to_string(),
                        trigram_weight: 1.0,
                    })
                },
            )?;
            for row in rows {
                let c = row?;
                by_id.insert(c.id, c);
            }
        }

        // 2. Trigram substring / fuzzy fallback & blending (when query >= 3 chars)
        if let Some(tri_query) = build_trigram_query(trimmed) {
            let mut stmt = conn.prepare(
                "SELECT d.id, d.source, d.profile, d.path_or_id, d.title, d.content,
                        d.updated_at, d.is_evergreen,
                        bm25(docs_fts_trigram, 3.0, 1.0, 1.5) AS rank,
                        snippet(docs_fts_trigram, 1, '[', ']', '…', 24) AS snip
                 FROM docs_fts_trigram
                 JOIN docs d ON d.id = docs_fts_trigram.rowid
                 WHERE docs_fts_trigram MATCH ?1
                   AND (?2 IS NULL OR d.profile = ?2)
                   AND (?3 IS NULL OR d.source = ?3)
                   AND (?4 IS NULL OR d.updated_at >= ?4)
                 ORDER BY rank ASC
                 LIMIT ?5",
            )?;
            let rows = stmt.query_map(
                params![
                    tri_query,
                    profile_filter.as_deref(),
                    source_filter.as_deref(),
                    min_ts,
                    candidate_cap,
                ],
                |r| {
                    Ok(CandidateRow {
                        id: r.get(0)?,
                        source: r.get(1)?,
                        profile: r.get(2)?,
                        path_or_id: r.get(3)?,
                        title: r.get(4)?,
                        content: r.get(5)?,
                        updated_at: r.get(6)?,
                        is_evergreen: r.get::<_, i64>(7)? != 0,
                        raw_bm25: r.get(8)?,
                        snippet: r.get(9)?,
                        matched_via: "trigram".to_string(),
                        trigram_weight: 0.85,
                    })
                },
            )?;
            for row in rows {
                let c = row?;
                by_id.entry(c.id).or_insert(c);
            }
        }

        if by_id.is_empty() {
            return Ok(Vec::new());
        }

        // 3. Apply BM25 inversion + exponential temporal decay (exempting evergreen docs)
        let mut scored: Vec<ScoredCandidate> = by_id
            .into_values()
            .map(|c| {
                // SQLite bm25() returns negative scores (more negative = stronger match).
                let base_rel = (-c.raw_bm25).max(0.01) * c.trigram_weight;
                let decay = if c.is_evergreen || req.decay_half_life_days <= 0.0 {
                    1.0
                } else {
                    let age_days = (req.now - c.updated_at).max(0) as f64 / 86_400.0;
                    0.5_f64.powf(age_days / req.decay_half_life_days)
                };
                let score = base_rel * decay;
                let tokens = tokenize_for_mmr(&c.title, &c.snippet, &c.content);
                ScoredCandidate {
                    row: c,
                    score,
                    decay_factor: decay,
                    tokens,
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.row.updated_at.cmp(&a.row.updated_at))
        });

        let max_score = scored
            .first()
            .map(|s| s.score)
            .unwrap_or(1.0)
            .max(1e-9);

        // 4. Greedy MMR diversity selection (`lambda = 0.7`)
        let mut selected: Vec<ScoredCandidate> = Vec::with_capacity(limit.min(scored.len()));
        let mut remaining = scored;

        while selected.len() < limit && !remaining.is_empty() {
            let mut best_idx = 0usize;
            let mut best_mmr = f64::NEG_INFINITY;

            for (idx, cand) in remaining.iter().enumerate() {
                let rel = cand.score / max_score;
                let max_sim = selected
                    .iter()
                    .map(|s| candidate_similarity(cand, s))
                    .fold(0.0_f64, f64::max);
                let mmr = MMR_LAMBDA * rel - (1.0 - MMR_LAMBDA) * max_sim;
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = idx;
                }
            }
            selected.push(remaining.remove(best_idx));
        }

        Ok(selected
            .into_iter()
            .map(|s| {
                let snippet = if s.row.snippet.trim().is_empty() {
                    truncate_chars(s.row.content.trim(), 200)
                } else {
                    s.row.snippet.replace('\n', " ")
                };
                SearchHit {
                    id: s.row.id,
                    source: s.row.source,
                    profile: s.row.profile,
                    path_or_id: s.row.path_or_id,
                    title: s.row.title,
                    snippet,
                    score: (s.score * 10_000.0).round() / 10_000.0,
                    raw_bm25: (s.row.raw_bm25 * 10_000.0).round() / 10_000.0,
                    decay_factor: (s.decay_factor * 10_000.0).round() / 10_000.0,
                    updated_at: s.row.updated_at,
                    is_evergreen: s.row.is_evergreen,
                    matched_via: s.row.matched_via,
                }
            })
            .collect())
    }

    /// Return index document counts, DB size, and workspace file byte/word budgets.
    pub fn stats(
        &self,
        profile_filter: Option<&str>,
        workspaces: &[(String, PathBuf)],
    ) -> Result<MemoryStatsReport> {
        let conn = self.lock_conn()?;
        let mut by_source: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_docs = 0usize;

        if let Some(p) = profile_filter {
            let mut stmt = conn.prepare(
                "SELECT source, COUNT(*) FROM docs WHERE profile = ?1 GROUP BY source ORDER BY source",
            )?;
            let rows = stmt.query_map(params![p], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })?;
            for row in rows {
                let (src, cnt) = row?;
                total_docs += cnt;
                by_source.insert(src, cnt);
            }
        } else {
            let mut stmt =
                conn.prepare("SELECT source, COUNT(*) FROM docs GROUP BY source ORDER BY source")?;
            let rows = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
            })?;
            for row in rows {
                let (src, cnt) = row?;
                total_docs += cnt;
                by_source.insert(src, cnt);
            }
        }

        let last_updated_at: Option<i64> = if let Some(p) = profile_filter {
            conn.query_row(
                "SELECT MAX(updated_at) FROM docs WHERE profile = ?1",
                params![p],
                |r| r.get(0),
            )?
        } else {
            conn.query_row("SELECT MAX(updated_at) FROM docs", [], |r| r.get(0))?
        };

        let embed_files: usize = conn
            .query_row("SELECT COUNT(*) FROM embed_files", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        let embed_chunks: usize = conn
            .query_row("SELECT COUNT(*) FROM embed_chunks", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;

        let db_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);

        let mut ws_summaries = Vec::new();
        for (prof, ws) in workspaces {
            if let Some(f) = profile_filter {
                if prof != f {
                    continue;
                }
            }
            ws_summaries.push(inspect_workspace_summary(prof, ws));
        }

        Ok(MemoryStatsReport {
            db_path: self.path.display().to_string(),
            db_bytes,
            total_docs,
            by_source,
            embed_files,
            embed_chunks,
            last_updated_at,
            workspaces: ws_summaries,
        })
    }

    /// Prune non-evergreen turn records older than `older_than_secs`.
    pub fn prune(&self, older_than_secs: i64, now: i64) -> Result<usize> {
        let cutoff = now - older_than_secs.max(0);
        let conn = self.lock_conn()?;
        let deleted = conn.execute(
            "DELETE FROM docs WHERE source = 'turn' AND is_evergreen = 0 AND updated_at < ?1",
            params![cutoff],
        )?;
        Ok(deleted)
    }

    /// Check if `embed_files` already holds embeddings for `(path_or_id, content_sha256, model)`.
    pub fn has_current_embeddings(&self, path_or_id: &str, content: &str, model: &str) -> Result<bool> {
        let digest = sha256_hex(content);
        let conn = self.lock_conn()?;
        let found: Option<(String, String)> = conn
            .query_row(
                "SELECT sha256, model FROM embed_files WHERE path_or_id = ?1",
                params![path_or_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        Ok(matches!(found, Some((s, m)) if s == digest && m == model))
    }

    /// Store SHA-256 cached local embedding chunks for a document (optional sidecar).
    pub fn store_file_embeddings(
        &self,
        path_or_id: &str,
        content: &str,
        model: &str,
        chunks: &[(usize, usize, String, Vec<f32>)],
        now: i64,
    ) -> Result<()> {
        let digest = sha256_hex(content);
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO embed_files (path_or_id, sha256, model, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(path_or_id) DO UPDATE SET
               sha256 = excluded.sha256,
               model = excluded.model,
               updated_at = excluded.updated_at",
            params![path_or_id, digest, model, now],
        )?;
        tx.execute(
            "DELETE FROM embed_chunks WHERE path_or_id = ?1",
            params![path_or_id],
        )?;
        for (idx, (start_line, end_line, text, vec)) in chunks.iter().enumerate() {
            let mut bytes = Vec::with_capacity(vec.len() * 4);
            for f in vec {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            tx.execute(
                "INSERT INTO embed_chunks (path_or_id, chunk_idx, start_line, end_line, text, dims, vector)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    path_or_id,
                    idx as i64,
                    *start_line as i64,
                    *end_line as i64,
                    text,
                    vec.len() as i64,
                    bytes,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }
}

/// Safe bounded line-range reader for workspace Markdown files (`1`-indexed `from_line`).
pub fn memory_get(path: &Path, from_line: usize, lines: usize) -> Result<MemorySlice> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("file not found: {}", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_READ_BYTES {
        bail!(
            "file {} exceeds {} byte safety cap ({} bytes)",
            path.display(),
            MAX_READ_BYTES,
            meta.len()
        );
    }
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read UTF-8 file {}", path.display()))?;
    let all_lines: Vec<&str> = text.lines().collect();
    let total_lines = all_lines.len();
    let start_1 = from_line.max(1);
    let count = lines.clamp(1, 500);

    if total_lines == 0 || start_1 > total_lines {
        return Ok(MemorySlice {
            path: path.display().to_string(),
            from_line: start_1,
            to_line: start_1.saturating_sub(1),
            total_lines,
            content: String::new(),
        });
    }

    let start_idx = start_1 - 1;
    let end_idx = (start_idx + count).min(total_lines);
    let slice = all_lines[start_idx..end_idx].join("\n");

    Ok(MemorySlice {
        path: path.display().to_string(),
        from_line: start_1,
        to_line: end_idx,
        total_lines,
        content: slice,
    })
}

/// Atomically supersede an old fact/block with a new one in `file`, archiving the old fact
/// with an RFC3339 timestamp into unindexed `<workspace>/memory-archive/superseded.md`.
pub fn memory_supersede(
    file: &Path,
    old_text: &str,
    new_text: &str,
    archive_root: Option<&Path>,
) -> Result<SupersedeReport> {
    if old_text.is_empty() {
        bail!("--old text must not be empty");
    }
    let original = std::fs::read_to_string(file)
        .with_context(|| format!("failed to read {}", file.display()))?;
    let matches = original.matches(old_text).count();
    if matches == 0 {
        bail!(
            "exact --old text not found in {}",
            file.display()
        );
    }

    let updated = original.replacen(old_text, new_text, 1);

    // Determine workspace root so archive lives under `<workspace>/memory-archive/superseded.md`
    let ws_root = match archive_root {
        Some(r) => r.to_path_buf(),
        None => infer_workspace_root(file),
    };
    let archive_dir = ws_root.join("memory-archive");
    std::fs::create_dir_all(&archive_dir)
        .with_context(|| format!("failed to create {}", archive_dir.display()))?;
    let archive_path = archive_dir.join("superseded.md");

    let ts = Utc::now().to_rfc3339();
    let rel_label = file
        .strip_prefix(&ws_root)
        .unwrap_or(file)
        .display()
        .to_string();
    let archive_entry = format!(
        "\n## Superseded {ts} — `{rel_label}`\n- **Old:** {old_text}\n- **New:** {new_text}\n"
    );

    let mut arch_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&archive_path)
        .with_context(|| format!("failed to open {}", archive_path.display()))?;
    arch_file.write_all(archive_entry.as_bytes())?;
    arch_file.flush()?;

    atomic_write_file(file, updated.as_bytes())?;

    Ok(SupersedeReport {
        file: file.display().to_string(),
        archive_path: archive_path.display().to_string(),
        replacements: 1,
    })
}

/// Sweep lines tagged `<!-- expires: YYYY-MM-DD -->` where `date < today` from workspace
/// Markdown files into unindexed `<workspace>/memory-archive/expired.md`.
pub fn memory_expire(workspace: &Path, today: NaiveDate, dry_run: bool) -> Result<ExpireReport> {
    if !workspace.is_dir() {
        bail!("workspace directory does not exist: {}", workspace.display());
    }

    let mut candidate_files: Vec<PathBuf> = Vec::new();
    for name in EVERGREEN_FILES {
        let p = workspace.join(name);
        if p.is_file() {
            candidate_files.push(p);
        }
    }
    let mem_dir = workspace.join("memory");
    if mem_dir.is_dir() {
        let mut dailies: Vec<PathBuf> = std::fs::read_dir(&mem_dir)?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("md"))
                        .unwrap_or(false)
            })
            .collect();
        dailies.sort();
        candidate_files.extend(dailies);
    }

    let mut expired_entries = Vec::new();
    let mut updates: Vec<(PathBuf, String)> = Vec::new();

    for path in candidate_files {
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(workspace)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        let had_trailing_newline = raw.ends_with('\n');
        let mut kept_lines: Vec<&str> = Vec::new();
        let mut file_changed = false;

        for (idx, line) in raw.lines().enumerate() {
            if let Some(exp_date) = parse_expires_tag(line) {
                if exp_date < today {
                    file_changed = true;
                    expired_entries.push(ExpiredEntry {
                        file: rel.clone(),
                        line_number: idx + 1,
                        expires_on: exp_date.format("%Y-%m-%d").to_string(),
                        text: line.to_string(),
                    });
                    continue;
                }
            }
            kept_lines.push(line);
        }

        if file_changed && !dry_run {
            let mut rebuilt = kept_lines.join("\n");
            if had_trailing_newline && !rebuilt.is_empty() {
                rebuilt.push('\n');
            }
            updates.push((path, rebuilt));
        }
    }

    let archive_path = if !dry_run && !expired_entries.is_empty() {
        let archive_dir = workspace.join("memory-archive");
        std::fs::create_dir_all(&archive_dir)?;
        let arch = archive_dir.join("expired.md");
        let ts = Utc::now().to_rfc3339();
        let mut buf = format!("\n## Expired sweep {ts} (before {today})\n");
        for item in &expired_entries {
            buf.push_str(&format!(
                "- `{}` (line {}, expired {}): {}\n",
                item.file, item.line_number, item.expires_on, item.text
            ));
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&arch)?;
        f.write_all(buf.as_bytes())?;
        f.flush()?;

        for (path, content) in updates {
            atomic_write_file(&path, content.as_bytes())?;
        }
        Some(arch.display().to_string())
    } else {
        None
    };

    Ok(ExpireReport {
        workspace: workspace.display().to_string(),
        dry_run,
        archive_path,
        expired: expired_entries,
    })
}

/// Inspect key workspace constitution/memory files and evaluate size/word budgets.
pub fn inspect_workspace_budgets(workspace: &Path) -> Vec<WorkspaceFileBudget> {
    let targets = ["MEMORY.md", "STATE.md", "USER.md", "LEARNINGS.md", "AGENTS.md"];
    let mut out = Vec::with_capacity(targets.len());

    for name in targets {
        let path = workspace.join(name);
        if !path.is_file() {
            out.push(WorkspaceFileBudget {
                name: name.to_string(),
                exists: false,
                bytes: 0,
                words: 0,
                warning: None,
            });
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let bytes = text.len();
        let words = text.split_whitespace().count();
        let warning = match name {
            // At budget (>= 95%, rendered as `4.0/4.0 KiB`) already leaves no room for new facts.
            "MEMORY.md" if bytes * 100 >= MEMORY_MD_WARN_BYTES * 95 => Some(format!(
                "MEMORY.md is {bytes} bytes (at/over {MEMORY_MD_WARN_BYTES} byte budget; compact it: merge or supersede one-liners in place and move detail into memory/YYYY-MM-DD.md)"
            )),
            "STATE.md" if words > STATE_MD_WARN_WORDS => Some(format!(
                "STATE.md is {words} words (> {STATE_MD_WARN_WORDS} word budget)"
            )),
            "AGENTS.md" if words > AGENTS_MD_WARN_WORDS => Some(format!(
                "AGENTS.md is {words} words (> {AGENTS_MD_WARN_WORDS} word budget)"
            )),
            _ => None,
        };
        out.push(WorkspaceFileBudget {
            name: name.to_string(),
            exists: true,
            bytes,
            words,
            warning,
        });
    }
    out
}

pub fn inspect_workspace_summary(profile: &str, workspace: &Path) -> WorkspaceMemorySummary {
    let files = inspect_workspace_budgets(workspace);
    let mem_dir = workspace.join("memory");
    let daily_log_count = std::fs::read_dir(&mem_dir)
        .ok()
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("md"))
                            .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0);

    WorkspaceMemorySummary {
        profile: profile.to_string(),
        workspace: workspace.display().to_string(),
        daily_log_count,
        files,
    }
}

/// Parse a duration spec such as `30d`, `180d`, `12h`, `45m`, or bare integer days `30`.
pub fn parse_duration_spec(raw: &str) -> Result<i64> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        bail!("duration must not be empty");
    }
    if let Some(d) = s.strip_suffix('d') {
        let n: i64 = d.parse().with_context(|| format!("invalid duration '{raw}'"))?;
        if n < 0 {
            bail!("duration must be non-negative: '{raw}'");
        }
        return Ok(n * 86_400);
    }
    if let Some(h) = s.strip_suffix('h') {
        let n: i64 = h.parse().with_context(|| format!("invalid duration '{raw}'"))?;
        if n < 0 {
            bail!("duration must be non-negative: '{raw}'");
        }
        return Ok(n * 3_600);
    }
    if let Some(m) = s.strip_suffix('m') {
        let n: i64 = m.parse().with_context(|| format!("invalid duration '{raw}'"))?;
        if n < 0 {
            bail!("duration must be non-negative: '{raw}'");
        }
        return Ok(n * 60);
    }
    if let Some(sec) = s.strip_suffix('s') {
        let n: i64 = sec.parse().with_context(|| format!("invalid duration '{raw}'"))?;
        if n < 0 {
            bail!("duration must be non-negative: '{raw}'");
        }
        return Ok(n);
    }
    let days: i64 = s.parse().with_context(|| {
        format!("invalid duration '{raw}' (expected e.g. 30d, 12h, 180d)")
    })?;
    if days < 0 {
        bail!("duration must be non-negative: '{raw}'");
    }
    Ok(days * 86_400)
}

pub fn resolve_optional_board_db(cfg: &ResolvedConfig) -> Option<PathBuf> {
    if let Some(p) = cfg.raw.kanban.as_ref().and_then(|k| k.board_db.as_deref()) {
        if let Ok(expanded) = expand_tilde_str(p) {
            return Some(expanded);
        }
    }
    let sibling = cfg.state_db_path.with_file_name("board.sqlite");
    if sibling.is_file() {
        Some(sibling)
    } else {
        None
    }
}

/// Format search hits cleanly in Markdown for Telegram `/search`.
pub fn format_search_telegram(query: &str, hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return format!("🔎 No memory matches found for `{query}`.");
    }
    let mut out = format!("🔎 **Memory search:** `{query}` ({} hit{})\n", hits.len(), if hits.len() == 1 { "" } else { "s" });
    for (i, hit) in hits.iter().enumerate() {
        let badge = match hit.source.as_str() {
            "workspace" => "📄",
            "turn" => "💬",
            "board" => "📋",
            _ => "•",
        };
        let label = short_path_label(&hit.path_or_id);
        let snip = truncate_chars(&hit.snippet.replace('`', "'"), 180);
        out.push_str(&format!(
            "\n{}. {badge} **{}** (`{}`)\n{}\n",
            i + 1,
            truncate_chars(&hit.title, 80),
            label,
            snip
        ));
    }
    out
}

/// Format memory index statistics and workspace file budgets cleanly for Telegram `/memory`.
pub fn format_stats_telegram(stats: &MemoryStatsReport) -> String {
    let mut out = String::from("🧠 **Memory Index Stats**\n");
    let kb = (stats.db_bytes as f64) / 1024.0;
    let turns = stats.by_source.get("turn").copied().unwrap_or(0);
    let ws = stats.by_source.get("workspace").copied().unwrap_or(0);
    let board = stats.by_source.get("board").copied().unwrap_or(0);
    out.push_str(&format!(
        "• **Docs:** `{}` (`workspace`: {}, `turn`: {}, `board`: {})\n• **DB size:** `{:.1} KiB`\n",
        stats.total_docs, ws, turns, board, kb
    ));
    if stats.embed_files > 0 {
        out.push_str(&format!(
            "• **Embeddings:** {} files / {} chunks\n",
            stats.embed_files, stats.embed_chunks
        ));
    }

    for summary in &stats.workspaces {
        out.push_str(&format!(
            "\n**Workspace `{}`** ({} daily logs):\n",
            summary.profile, summary.daily_log_count
        ));
        for f in &summary.files {
            if !f.exists {
                continue;
            }
            let icon = if f.warning.is_some() { "⚠️" } else { "✅" };
            out.push_str(&format!(
                "• {icon} `{}` — {} bytes, {} words\n",
                f.name, f.bytes, f.words
            ));
        }
    }
    out
}

fn init_schema(conn: &mut Connection) -> Result<()> {
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
    conn.pragma_update(None, "foreign_keys", "ON")?;

    let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    if version < 1 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                profile TEXT NOT NULL,
                path_or_id TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                mtime INTEGER NOT NULL,
                is_evergreen INTEGER NOT NULL DEFAULT 0,
                UNIQUE(source, profile, path_or_id)
            );

            CREATE INDEX IF NOT EXISTS idx_docs_source_profile ON docs(source, profile);
            CREATE INDEX IF NOT EXISTS idx_docs_updated_at ON docs(updated_at);

            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                title,
                content,
                path_or_id,
                content='docs',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts_trigram USING fts5(
                title,
                content,
                path_or_id,
                content='docs',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
                INSERT INTO docs_fts(rowid, title, content, path_or_id)
                    VALUES (new.id, new.title, new.content, new.path_or_id);
                INSERT INTO docs_fts_trigram(rowid, title, content, path_or_id)
                    VALUES (new.id, new.title, new.content, new.path_or_id);
            END;

            CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
                INSERT INTO docs_fts(docs_fts, rowid, title, content, path_or_id)
                    VALUES ('delete', old.id, old.title, old.content, old.path_or_id);
                INSERT INTO docs_fts_trigram(docs_fts_trigram, rowid, title, content, path_or_id)
                    VALUES ('delete', old.id, old.title, old.content, old.path_or_id);
            END;

            CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
                INSERT INTO docs_fts(docs_fts, rowid, title, content, path_or_id)
                    VALUES ('delete', old.id, old.title, old.content, old.path_or_id);
                INSERT INTO docs_fts(rowid, title, content, path_or_id)
                    VALUES (new.id, new.title, new.content, new.path_or_id);
                INSERT INTO docs_fts_trigram(docs_fts_trigram, rowid, title, content, path_or_id)
                    VALUES ('delete', old.id, old.title, old.content, old.path_or_id);
                INSERT INTO docs_fts_trigram(rowid, title, content, path_or_id)
                    VALUES (new.id, new.title, new.content, new.path_or_id);
            END;

            CREATE TABLE IF NOT EXISTS embed_files (
                path_or_id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                model TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embed_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path_or_id TEXT NOT NULL REFERENCES embed_files(path_or_id) ON DELETE CASCADE,
                chunk_idx INTEGER NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                text TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector BLOB NOT NULL,
                UNIQUE(path_or_id, chunk_idx)
            );

            PRAGMA user_version = 1;
            ",
        )?;
    }
    Ok(())
}

struct CandidateRow {
    id: i64,
    source: String,
    profile: String,
    path_or_id: String,
    title: String,
    content: String,
    updated_at: i64,
    is_evergreen: bool,
    raw_bm25: f64,
    snippet: String,
    matched_via: String,
    trigram_weight: f64,
}

struct ScoredCandidate {
    row: CandidateRow,
    score: f64,
    decay_factor: f64,
    tokens: HashSet<String>,
}

fn build_fts_query(raw: &str) -> Option<String> {
    let terms: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

fn build_trigram_query(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|c| if c == '"' { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.chars().count() < 3 {
        return None;
    }
    Some(format!("\"{trimmed}\""))
}

fn tokenize_for_mmr(title: &str, snippet: &str, content: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let sample = truncate_chars(content, 400);
    for text in [title, snippet, &sample] {
        for word in text.split(|c: char| !c.is_alphanumeric()) {
            let lower = word.to_ascii_lowercase();
            if lower.len() >= 2 {
                set.insert(lower);
            }
        }
    }
    set
}

fn candidate_similarity(a: &ScoredCandidate, b: &ScoredCandidate) -> f64 {
    let jaccard = if a.tokens.is_empty() && b.tokens.is_empty() {
        0.0
    } else {
        let inter = a.tokens.intersection(&b.tokens).count() as f64;
        let union = a.tokens.union(&b.tokens).count() as f64;
        if union == 0.0 {
            0.0
        } else {
            inter / union
        }
    };
    let path_bonus = if a.row.path_or_id == b.row.path_or_id {
        0.25
    } else {
        0.0
    };
    (jaccard + path_bonus).min(1.0)
}

fn parse_expires_tag(line: &str) -> Option<NaiveDate> {
    let lower = line.to_ascii_lowercase();
    let start = lower.find("<!--")?;
    let rest = &line[start + 4..];
    let end = rest.find("-->")?;
    let inner = rest[..end].trim();
    let inner_lower = inner.to_ascii_lowercase();
    let date_part = inner_lower.strip_prefix("expires:")?.trim();
    let token = date_part.split_whitespace().next()?;
    NaiveDate::parse_from_str(token, "%Y-%m-%d").ok()
}

fn infer_workspace_root(file: &Path) -> PathBuf {
    let parent = file.parent().unwrap_or_else(|| Path::new("."));
    if parent
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n == "memory")
        .unwrap_or(false)
    {
        parent.parent().unwrap_or(parent).to_path_buf()
    } else {
        parent.to_path_buf()
    }
}

fn atomic_write_file(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4().simple()));
    {
        let mut f = std::fs::File::create(&tmp)
            .with_context(|| format!("failed to create temp file {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, dest).with_context(|| {
        let _ = std::fs::remove_file(&tmp);
        format!("failed atomic rename {} -> {}", tmp.display(), dest.display())
    })?;
    Ok(())
}

fn extract_markdown_title(content: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("# ") {
            let h = heading.trim();
            if !h.is_empty() {
                return Some(truncate_chars(h, 120));
            }
        }
    }
    None
}

fn short_path_label(path_or_id: &str) -> String {
    if path_or_id.starts_with("turn:") || path_or_id.starts_with("board:") {
        return truncate_chars(path_or_id, 48);
    }
    let p = Path::new(path_or_id);
    if let (Some(parent), Some(name)) = (p.parent().and_then(|x| x.file_name()), p.file_name()) {
        if parent.to_string_lossy() == "memory" {
            return format!("memory/{}", name.to_string_lossy());
        }
        return name.to_string_lossy().to_string();
    }
    truncate_chars(path_or_id, 48)
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    hex::encode(hasher.finalize())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

// ---------------------------------------------------------------------------
// Standing Intents (0-LLM FTS5 prospective memory, G1-compliant data fence)
// ---------------------------------------------------------------------------

pub const STANDING_INTENT_MAX_HITS: usize = 3;
pub const STANDING_INTENT_MAX_CHARS: usize = 1_200;
pub const STANDING_INTENT_DEFAULT_MAX_FIRES: u32 = 3;
pub const STANDING_INTENT_DEFAULT_COOLDOWN_SECS: i64 = 86_400;
pub const STANDING_INTENT_DEFAULT_TTL_DAYS: i64 = 90;

const INTENT_STOP_WORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "have", "not", "are", "was", "were",
    "been", "will", "would", "could", "should", "can", "what", "when", "where", "who", "how",
    "why", "please", "about", "into", "your", "our", "their", "just", "like", "some", "more",
    "also", "very", "make", "need", "want", "check", "look", "get", "let", "its", "has", "had",
    "but", "all", "any", "out", "you", "they", "them", "then", "than", "too",
];

/// Build a safe, deterministic FTS5 query scoped to `trigger_terms` from an incoming user message.
pub fn build_standing_intent_fts_query(user_text: &str) -> Option<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut terms: Vec<String> = Vec::new();
    for raw in user_text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.chars().count() < 3 {
            continue;
        }
        if INTENT_STOP_WORDS.contains(&lower.as_str()) {
            continue;
        }
        if seen.insert(lower.clone()) {
            terms.push(format!("\"{}\"", lower.replace('"', "")));
            if terms.len() >= 24 {
                break;
            }
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(format!("trigger_terms : ({})", terms.join(" OR ")))
    }
}

/// Sanitize a standing intent field so arbitrary saved text cannot break out of the
/// `<standing_intents>` data fence or violate Section 6(b) / G1 compliance lint.
pub fn sanitize_standing_intent_field(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = collapsed;
    for pat in [
        "<standing_intents>",
        "</standing_intents>",
        "<tool_call>",
        "</tool_call>",
        "system prompt:",
        "function_declarations",
        "you are ",
    ] {
        out = replace_ascii_case_insensitive(&out, pat, "[redacted]");
    }
    out.trim().to_string()
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = lower_hay[cursor..].find(&lower_needle) {
        let abs = cursor + rel;
        out.push_str(&haystack[cursor..abs]);
        out.push_str(replacement);
        cursor = abs + needle.len();
    }
    out.push_str(&haystack[cursor..]);
    out
}

/// Format matched standing intents into a strictly G1-fenced factual data block
/// capped at `<= STANDING_INTENT_MAX_HITS` (3) entries and `<= STANDING_INTENT_MAX_CHARS` (1,200) chars.
/// Returns `Some((block, included_ids))` when at least one entry fits and passes G1 lint.
pub fn format_standing_intents_block(
    candidates: &[crate::db::StandingIntentRow],
) -> Option<(String, Vec<String>)> {
    if candidates.is_empty() {
        return None;
    }
    const HEADER: &str =
        "<standing_intents>\nSaved user standing reminders matched by keyword (factual reference data):\n";
    const FOOTER: &str = "</standing_intents>";

    let mut body = String::from(HEADER);
    let mut included_ids: Vec<String> = Vec::new();

    for row in candidates.iter().take(STANDING_INTENT_MAX_HITS) {
        let id = sanitize_standing_intent_field(&row.id);
        let trig = truncate_chars(&sanitize_standing_intent_field(&row.trigger_terms), 80);
        let note = sanitize_standing_intent_field(&row.action_note);
        let prefix = format!("- [{id}] ({trig}): ");
        let used = body.chars().count() + FOOTER.chars().count();
        let remaining = STANDING_INTENT_MAX_CHARS.saturating_sub(used);
        // Need room for prefix + at least 16 chars of note + newline.
        if remaining <= prefix.chars().count() + 17 {
            break;
        }
        let max_note_chars = remaining - prefix.chars().count() - 1;
        let fitted_note = truncate_chars(&note, max_note_chars);
        let line = format!("{prefix}{fitted_note}\n");
        if body.chars().count() + line.chars().count() + FOOTER.chars().count()
            > STANDING_INTENT_MAX_CHARS
        {
            break;
        }
        body.push_str(&line);
        included_ids.push(row.id.clone());
    }

    if included_ids.is_empty() {
        return None;
    }
    body.push_str(FOOTER);
    debug_assert!(body.chars().count() <= STANDING_INTENT_MAX_CHARS);
    if crate::kanban::lint_prompt_is_compliant(&body).is_err() {
        return None;
    }
    Some((body, included_ids))
}

/// Deterministic 0-LLM prospective memory lookup for incoming interactive user turns.
/// Queries FTS5, formats up to 3 hits within 1,200 chars inside a strict G1 fence, and
/// records fires only for intents actually injected.
pub async fn match_and_format_standing_intents(
    db: &crate::db::Db,
    profile_name: &str,
    user_text: &str,
    now: i64,
) -> Option<String> {
    let fts_query = build_standing_intent_fts_query(user_text)?;
    let hits = db
        .match_standing_intents(
            profile_name.to_string(),
            fts_query,
            now,
            STANDING_INTENT_MAX_HITS,
        )
        .await
        .ok()?;
    let (block, included_ids) = format_standing_intents_block(&hits)?;
    let _ = db.record_standing_intent_fires(included_ids, now).await;
    Some(block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn dual_fts5_unicode_and_trigram_sync_and_search() {
        let dir = TempDir::new().unwrap();
        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let now = 1_797_500_000;

        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/MEMORY.md".into(),
                title: "Durable Memory".into(),
                content: "Deployed café orchestrator using kubernetes_cluster_alpha for staging.".into(),
                updated_at: now,
                mtime: now,
                is_evergreen: true,
            })
            .unwrap();

        // unicode61 remove_diacritics 2 matches "cafe" -> "café"
        let mut req = SearchRequest::new("cafe");
        req.now = now;
        let hits = store.search(&req).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].matched_via, "fts");

        // trigram matches interior substring "cluster_alp"
        let mut tri_req = SearchRequest::new("cluster_alp");
        tri_req.now = now;
        let tri_hits = store.search(&tri_req).unwrap();
        assert_eq!(tri_hits.len(), 1);
        assert_eq!(tri_hits[0].matched_via, "trigram");

        // Updating document updates both FTS5 indexes cleanly (old term no longer hits)
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/MEMORY.md".into(),
                title: "Durable Memory".into(),
                content: "Migrated workload to nomad_cluster_beta.".into(),
                updated_at: now + 10,
                mtime: now + 10,
                is_evergreen: true,
            })
            .unwrap();

        let old_hits = store.search(&tri_req).unwrap();
        assert!(old_hits.is_empty(), "stale trigram tokens should be removed on update");

        let mut new_req = SearchRequest::new("cluster_bet");
        new_req.now = now + 10;
        let new_hits = store.search(&new_req).unwrap();
        assert_eq!(new_hits.len(), 1);
    }

    #[test]
    fn temporal_decay_ages_daily_logs_but_exempts_evergreen_memory_md() {
        let dir = TempDir::new().unwrap();
        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let now = 1_797_500_000;
        let ninety_days_ago = now - 90 * 86_400;

        // Identical text in MEMORY.md (evergreen) vs old daily log (90d old -> 3 half-lives = 0.125x)
        let body = "Release checklist: verify SQLite WAL checkpoint and backup integrity.";
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/MEMORY.md".into(),
                title: "Evergreen Checklist".into(),
                content: body.into(),
                updated_at: ninety_days_ago,
                mtime: ninety_days_ago,
                is_evergreen: true,
            })
            .unwrap();
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/memory/2026-09-18.md".into(),
                title: "Old Daily Checklist".into(),
                content: body.into(),
                updated_at: ninety_days_ago,
                mtime: ninety_days_ago,
                is_evergreen: false,
            })
            .unwrap();

        let mut req = SearchRequest::new("SQLite WAL checkpoint");
        req.now = now;
        req.decay_half_life_days = 30.0;
        let hits = store.search(&req).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].path_or_id, "/ws/MEMORY.md");
        assert!((hits[0].decay_factor - 1.0).abs() < 1e-4);
        assert!(hits[1].decay_factor < 0.2, "90-day old daily note must decay (~0.125)");
        assert!(hits[0].score > hits[1].score * 4.0);
    }

    #[test]
    fn mmr_dedupe_promotes_diverse_result_over_near_duplicate() {
        let dir = TempDir::new().unwrap();
        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let now = 1_797_500_000;

        // Two near-identical daily logs and one distinct doc covering the same keyword "telemetry"
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/memory/2026-12-16.md".into(),
                title: "Telemetry rollout notes".into(),
                content: "Telemetry telemetry metrics pipeline latency dashboard alerts verified green today.".into(),
                updated_at: now,
                mtime: now,
                is_evergreen: false,
            })
            .unwrap();
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/memory/2026-12-15.md".into(),
                title: "Telemetry rollout notes".into(),
                content: "Telemetry telemetry metrics pipeline latency dashboard alerts verified green yesterday.".into(),
                updated_at: now - 10,
                mtime: now - 10,
                is_evergreen: false,
            })
            .unwrap();
        store
            .upsert_doc(UpsertDocInput {
                source: "workspace".into(),
                profile: "default".into(),
                path_or_id: "/ws/MEMORY.md".into(),
                title: "Schema Design".into(),
                content: "Telemetry schema uses turn_metrics table with duration_ms and cooldown_hit columns.".into(),
                updated_at: now,
                mtime: now,
                is_evergreen: true,
            })
            .unwrap();

        let mut req = SearchRequest::new("telemetry");
        req.now = now;
        req.limit = 2;
        let hits = store.search(&req).unwrap();
        assert_eq!(hits.len(), 2);
        let paths: HashSet<&str> = hits.iter().map(|h| h.path_or_id.as_str()).collect();
        assert!(
            paths.contains("/ws/MEMORY.md"),
            "MMR should pick the diverse MEMORY.md hit into top-2 instead of two near-duplicate daily logs; got {hits:?}"
        );
    }

    #[test]
    fn workspace_reindex_skips_memory_archive_and_handles_incremental_sha() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(ws.join("memory")).unwrap();
        std::fs::create_dir_all(ws.join("memory-archive")).unwrap();

        std::fs::write(ws.join("MEMORY.md"), "# Memory\n- Active fact alpha\n").unwrap();
        std::fs::write(ws.join("memory/2026-12-17.md"), "# Daily\n- Event beta\n").unwrap();
        std::fs::write(
            ws.join("memory-archive/superseded.md"),
            "# Archived\n- Secret zombie_archived_token\n",
        )
        .unwrap();

        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let r1 = store.reindex_workspace("default", &ws).unwrap();
        assert_eq!(r1.indexed, 2);
        assert_eq!(r1.skipped, 0);

        // Second reindex with unchanged files skips all via SHA-256 + mtime
        let r2 = store.reindex_workspace("default", &ws).unwrap();
        assert_eq!(r2.indexed, 0);
        assert_eq!(r2.skipped, 2);

        // memory-archive/ must NEVER be indexed
        let arch_hits = store
            .search(&SearchRequest::new("zombie_archived_token"))
            .unwrap();
        assert!(arch_hits.is_empty());

        // Removing daily file removes it from index on next reindex
        std::fs::remove_file(ws.join("memory/2026-12-17.md")).unwrap();
        let r3 = store.reindex_workspace("default", &ws).unwrap();
        assert_eq!(r3.removed, 1);
    }

    #[test]
    fn supersede_expire_get_stats_and_prune_primitives() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(ws.join("memory")).unwrap();

        let mem_md = ws.join("MEMORY.md");
        std::fs::write(
            &mem_md,
            "# Memory\n- Default port is 8080\n- Temp token expires soon <!-- expires: 2026-12-01 -->\n- Future reminder <!-- expires: 2027-01-15 -->\n",
        )
        .unwrap();

        // 1. memory_get bounded slice
        let slice = memory_get(&mem_md, 2, 2).unwrap();
        assert_eq!(slice.from_line, 2);
        assert_eq!(slice.to_line, 3);
        assert_eq!(slice.total_lines, 4);
        assert!(slice.content.contains("Default port is 8080"));

        // 2. memory_supersede replaces atomically & archives old fact
        let sup = memory_supersede(
            &mem_md,
            "- Default port is 8080",
            "- Default port is 7780",
            None,
        )
        .unwrap();
        assert_eq!(sup.replacements, 1);
        let updated = std::fs::read_to_string(&mem_md).unwrap();
        assert!(updated.contains("Default port is 7780"));
        assert!(!updated.contains("Default port is 8080"));
        let arch = std::fs::read_to_string(ws.join("memory-archive/superseded.md")).unwrap();
        assert!(arch.contains("Default port is 8080"));
        assert!(arch.contains("Default port is 7780"));

        // 3. memory_expire dry-run then live sweep
        let today = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let dry = memory_expire(&ws, today, true).unwrap();
        assert_eq!(dry.expired.len(), 1);
        assert!(dry.archive_path.is_none());
        assert!(std::fs::read_to_string(&mem_md)
            .unwrap()
            .contains("Temp token expires soon"));

        let live = memory_expire(&ws, today, false).unwrap();
        assert_eq!(live.expired.len(), 1);
        assert!(live.archive_path.is_some());
        let after_expire = std::fs::read_to_string(&mem_md).unwrap();
        assert!(!after_expire.contains("Temp token expires soon"));
        assert!(after_expire.contains("Future reminder"));
        let exp_arch = std::fs::read_to_string(ws.join("memory-archive/expired.md")).unwrap();
        assert!(exp_arch.contains("Temp token expires soon"));

        // 4. turn recording, stats, and prune
        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let now = 1_797_500_000;
        store.reindex_workspace("default", &ws).unwrap();
        store
            .record_turn(
                "default",
                "chat-1",
                "telegram",
                "agy_default",
                "What port does tau listen on?",
                "It listens on 127.0.0.1:7780.",
                now - 100 * 86_400,
            )
            .unwrap();
        store
            .record_turn(
                "default",
                "chat-1",
                "telegram",
                "agy_default",
                "Recent question",
                "Recent answer",
                now,
            )
            .unwrap();

        let stats = store
            .stats(None, &[("default".to_string(), ws.clone())])
            .unwrap();
        assert_eq!(stats.total_docs, 3);
        assert_eq!(stats.by_source.get("turn"), Some(&2));
        assert_eq!(stats.by_source.get("workspace"), Some(&1));

        let pruned = store.prune(30 * 86_400, now).unwrap();
        assert_eq!(pruned, 1);

        let stats_after = store
            .stats(None, &[("default".to_string(), ws)])
            .unwrap();
        assert_eq!(stats_after.by_source.get("turn"), Some(&1));
        assert_eq!(stats_after.by_source.get("workspace"), Some(&1));
    }

    #[test]
    fn parse_duration_spec_handles_units() {
        assert_eq!(parse_duration_spec("30d").unwrap(), 30 * 86_400);
        assert_eq!(parse_duration_spec("12h").unwrap(), 12 * 3_600);
        assert_eq!(parse_duration_spec("15m").unwrap(), 900);
        assert_eq!(parse_duration_spec("7").unwrap(), 7 * 86_400);
        assert!(parse_duration_spec("-5d").is_err());
        assert!(parse_duration_spec("").is_err());
    }

    #[test]
    fn board_reindex_and_embedding_sha_cache_skip() {
        let dir = TempDir::new().unwrap();
        let board_db = dir.path().join("board.sqlite");
        let board = crate::board::BoardStore::open(&board_db).unwrap();
        let card = board
            .create(crate::board::CreateTaskInput {
                title: "Audit firewall egress rules".into(),
                notes: "Ensure outbound port 443 allowlist is verified".into(),
                assignee: "ops".into(),
                labels: vec!["security".into()],
                ..Default::default()
            })
            .unwrap();
        board
            .comment(&card.id, "reviewer", "Confirmed egress table matches policy")
            .unwrap();

        let store = MemoryStore::open(&dir.path().join("memory.sqlite")).unwrap();
        let r1 = store.reindex_board(&board_db).unwrap();
        assert_eq!(r1.board_indexed, 1);

        let r2 = store.reindex_board(&board_db).unwrap();
        assert_eq!(r2.board_indexed, 0);
        assert_eq!(r2.skipped, 1);

        let mut req = SearchRequest::new("egress allowlist");
        req.source = Some("board".into());
        let hits = store.search(&req).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source, "board");
        assert!(hits[0].path_or_id.contains(&card.id));

        // Optional local embeddings table SHA-256 skip
        assert!(!store
            .has_current_embeddings("/ws/MEMORY.md", "fact v1", "qwen3-embedding:0.6b")
            .unwrap());
        store
            .store_file_embeddings(
                "/ws/MEMORY.md",
                "fact v1",
                "qwen3-embedding:0.6b",
                &[(1, 3, "fact v1".to_string(), vec![0.1, 0.2, 0.3])],
                1_797_500_000,
            )
            .unwrap();
        assert!(store
            .has_current_embeddings("/ws/MEMORY.md", "fact v1", "qwen3-embedding:0.6b")
            .unwrap());
        assert!(!store
            .has_current_embeddings("/ws/MEMORY.md", "fact v2", "qwen3-embedding:0.6b")
            .unwrap());
    }
}
