#!/usr/bin/env python3
"""
Lightweight stdlib-only state helper for Tau Shorts:
- Zero-token variety rotation (opener moves, themes, accents, ~25% music-free clips)
- short_id <-> telegram_message_id <-> parent_short_id mapping (for Victory Clip linking)
- Action vs. Consume category split (`action`: 3-strikes back-off; `consume`: silence is neutral)
- Natural idempotency keys (`--key`, e.g. `release-v0.6.1`, `sweep-2026-W51`) to prevent retry duplicates
- `tau kv` category opt-out check (`reels.<category> == off`)
- Runaway safety guard (>3 auto-Reels in trailing 24h logs & falls back to plain text)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Literal

logger = logging.getLogger("tau.shorts_state")


def _default_state_path() -> Path:
    env_override = os.environ.get("TAU_SHORTS_STATE_FILE")
    if env_override:
        return Path(env_override).expanduser()
    here = Path(__file__).resolve()
    # If installed at <workspace>/.agents/skills/<skill>/scripts/shorts_state.py, keep state in workspace memory/
    if len(here.parents) >= 5 and here.parents[2].name == "skills" and here.parents[3].name == ".agents":
        return here.parents[4] / "memory" / "shorts-state.json"
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))).expanduser()
    return xdg_data / "tau" / "shorts-state.json"


DEFAULT_STATE_PATH = _default_state_path()

RUNAWAY_LIMIT_24H = 3  # >3 auto-Reels in trailing 24h trips runaway guard (4th Reel blocked)
KV_OPT_OUT_VALUES = frozenset({"off", "false", "0", "disabled", "no", "text"})

CONSUME_CATEGORIES = frozenset(
    {"report_digest", "release", "digest", "sweep", "weekly_sweep", "research"}
)
ACTION_CATEGORIES = frozenset(
    {"project_spark", "home_fix", "diy", "habit", "action", "garage"}
)

OPENERS = ["number", "question", "photo", "quote", "verb"]
THEMES = ["dark_glass", "warm_paper"]
STYLE_PRESETS = [
    "forged_copper",
    "cyber_blueprint",
    "neon_kinetic",
    "noir_cinema",
    "beast_pop",
    "cozy_core",
    "swiss_bold",
    "retro_terminal",
    "kinetic_word_pop",
    "before_shock_doc",
    "blueprint_checklist",
    "editorial_brief",
    "contrast_flip",
    "victory_wipe",
]
TEMPLATES = ("project_spark", "victory_clip", "report_digest", "release")
PRESETS_BY_TEMPLATE = {
    "project_spark": [
        "cozy_core",
        "beast_pop",
        "cyber_blueprint",
        "swiss_bold",
        "neon_kinetic",
        "forged_copper",
        "retro_terminal",
        "contrast_flip",
    ],
    "report_digest": [
        "noir_cinema",
        "swiss_bold",
        "cyber_blueprint",
        "cozy_core",
        "retro_terminal",
        "beast_pop",
        "forged_copper",
        "neon_kinetic",
    ],
    "release": [
        "forged_copper",
        "swiss_bold",
        "beast_pop",
        "cyber_blueprint",
        "retro_terminal",
        "neon_kinetic",
    ],
    "victory_clip": ["victory_wipe"],
}
PRESET_STYLE_DEFAULTS = {
    "forged_copper": ("dark_glass", "copper", "brisk"),
    "cyber_blueprint": ("dark_glass", "cyan", "brisk"),
    "neon_kinetic": ("dark_glass", "cyan", "brisk"),
    "noir_cinema": ("dark_glass", "gold", "calm"),
    "beast_pop": ("dark_glass", "yellow", "brisk"),
    "cozy_core": ("warm_paper", "warm_terracotta", "calm"),
    "swiss_bold": ("warm_paper", "orange", "brisk"),
    "retro_terminal": ("dark_glass", "phosphor_amber", "brisk"),
    "kinetic_word_pop": ("dark_glass", "cyan", "brisk"),
    "before_shock_doc": ("warm_paper", "terracotta", "normal"),
    "blueprint_checklist": ("warm_paper", "slate", "brisk"),
    "editorial_brief": ("warm_paper", "indigo", "calm"),
    "contrast_flip": ("dark_glass", "coral", "brisk"),
    "victory_wipe": ("dark_glass", "emerald", "brisk"),
}
ACCENTS_BY_THEME = {
    "dark_glass": ["copper", "cyan", "gold", "yellow", "phosphor_amber", "phosphor_green", "amber", "violet", "emerald", "coral", "slate"],
    "warm_paper": ["warm_terracotta", "soft_sage", "orange", "terracotta", "caramel", "slate", "sage", "amber", "indigo", "emerald"],
}
VALID_OUTCOMES = ("sent", "replied", "completed", "ignored")


def classify_category_type(
    category: str | None,
    template: str | None = None,
) -> Literal["action", "consume"]:
    """Classify a Reel category into `action` (3-strikes apply) vs `consume` (silence is neutral)."""
    cat = (category or "").strip().lower()
    if cat in CONSUME_CATEGORIES or cat.startswith(("report_digest", "release", "digest", "sweep")):
        return "consume"
    if cat in ACTION_CATEGORIES or cat.startswith(("project_spark", "spark", "home_", "action")):
        return "action"
    if template in ("report_digest", "release"):
        return "consume"
    return "action"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _parse_dt(iso_str: str, fallback_tz: Any = None) -> datetime:
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None and fallback_tz is not None:
        dt = dt.replace(tzinfo=fallback_tz)
    return dt


def _resolve_now_dt(now_iso: str | None = None, date_str: str | None = None) -> datetime:
    local_tz = datetime.now().astimezone().tzinfo
    if now_iso:
        return _parse_dt(now_iso, fallback_tz=local_tz)
    if date_str:
        # Backward-compatible YYYY-MM-DD override treated as end-of-day in local tz
        if "T" in date_str:
            return _parse_dt(date_str, fallback_tz=local_tz)
        return datetime.fromisoformat(f"{date_str}T23:59:59").replace(tzinfo=local_tz)
    return datetime.now().astimezone()


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "history": {
            "openers": [],
            "style_presets": [],
            "themes": [],
            "music": [],
            "accents": [],
        },
        "shorts": {},
        "message_index": {},
        "idempotency_keys": {},
        "categories": {},
        "runaway_events": [],
    }


def load_state(path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        return _empty_state()
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = _empty_state()
    base.update(raw)
    for k in ("openers", "style_presets", "themes", "music", "accents"):
        base["history"].setdefault(k, [])
    base.setdefault("shorts", {})
    base.setdefault("message_index", {})
    base.setdefault("idempotency_keys", {})
    base.setdefault("categories", {})
    base.setdefault("runaway_events", [])
    return base


def save_state(state: dict[str, Any], path: Path = DEFAULT_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# tau kv category opt-out reader (`reels.<category> == off`)
# ---------------------------------------------------------------------------
def _find_tau_binary(tau_bin: str = "tau") -> str | None:
    found = shutil.which(tau_bin)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / tau_bin
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def read_reel_kv_value(
    category: str,
    *,
    tau_bin: str = "tau",
    db_path: Path | None = None,
) -> str | None:
    """
    Read category opt-out preference from `tau kv` (`reels.<category> == off`).
    Checks namespace `reels` (`tau kv --ns reels set <category> off` or `reels.<category>` / `all`),
    then falls back to namespace `default` (`tau kv --ns default get reels.<category>`).
    Fails open (returns None) if `tau` CLI or state DB is unavailable.
    """
    exe = _find_tau_binary(tau_bin)
    if not exe:
        return None

    db_args = ["--db", str(db_path)] if db_path is not None else []
    cat_norm = category.strip()
    cat_keys = [cat_norm, f"reels.{cat_norm}", "all", "reels.all"]

    # 1. Preferred: `tau kv --ns reels list --json` (single fast SQLite read)
    try:
        proc = subprocess.run(
            [exe, "kv", *db_args, "--ns", "reels", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            entries = payload.get("entries") or {}
            if isinstance(entries, dict):
                lower_entries = {str(k).strip().lower(): str(v).strip() for k, v in entries.items()}
                for k in cat_keys:
                    val = lower_entries.get(k.lower())
                    if val is not None:
                        return val
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    # 2. Fallback: `tau kv --ns default get reels.<category>`
    try:
        proc = subprocess.run(
            [exe, "kv", *db_args, "--ns", "default", "get", f"reels.{cat_norm}"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return None


# ---------------------------------------------------------------------------
# Zero-token variety rotation
# ---------------------------------------------------------------------------
def _pick_non_repeating(candidates: list[str], recent: list[str]) -> str:
    last_one = recent[-1] if recent else None
    last_two_same = len(recent) >= 2 and recent[-1] == recent[-2]

    def _recency_score(item: str) -> int:
        for dist, prev in enumerate(reversed(recent), start=1):
            if prev == item:
                return -dist  # smaller (more negative) = older = better
        return -999  # never used yet = highest priority

    ranked = sorted(
        candidates,
        key=lambda item: (
            2 if (last_two_same and item == last_one) else (1 if item == last_one else 0),
            _recency_score(item),
            candidates.index(item),
        ),
    )
    return ranked[0]


def suggest_variety(state: dict[str, Any], template: str = "report_digest") -> dict[str, Any]:
    hist = state["history"]
    recent_openers: list[str] = hist.get("openers", [])[-8:]
    recent_presets: list[str] = hist.get("style_presets", [])[-8:]
    recent_themes: list[str] = hist.get("themes", [])[-8:]
    recent_music: list[bool] = hist.get("music", [])[-8:]
    recent_accents: list[str] = hist.get("accents", [])[-8:]

    # 1. Opener move: never repeat immediately when alternatives exist, never 3 in a row
    if template == "project_spark":
        opener_candidates = ["photo", "verb", "number", "question", "quote"]
    elif template == "victory_clip":
        opener_candidates = ["photo", "number", "verb", "quote", "question"]
    else:
        opener_candidates = ["number", "question", "quote", "verb", "photo"]
    opener = _pick_non_repeating(opener_candidates, recent_openers)

    # 2. Style preset: rotate deterministically across template-appropriate presets
    preset_candidates = PRESETS_BY_TEMPLATE.get(template, PRESETS_BY_TEMPLATE["report_digest"])
    style_preset = _pick_non_repeating(preset_candidates, recent_presets)
    preset_theme, preset_accent, preset_pace = PRESET_STYLE_DEFAULTS[style_preset]

    # 3. Theme: always match the chosen preset's native visual world so contrasting worlds
    # (e.g. cozy_core oat-linen, swiss_bold gallery paper, beast_pop royal-cobalt, forged_copper obsidian)
    # render with their intended dedicated palette.
    theme = preset_theme

    # 4. Music flag: release & victory_clip always default to music=True;
    # other templates rotate ~25% quiet / music-free clips after 3 music-on clips in a row.
    if template in ("release", "victory_clip"):
        music = True
    elif len(recent_music) >= 3 and all(recent_music[-3:]):
        music = False
    else:
        music = True

    # 5. Accent: prefer preset's native accent when it doesn't repeat immediately
    accent_pool = ACCENTS_BY_THEME[theme]
    last_accent = recent_accents[-1] if recent_accents else None
    if preset_accent in accent_pool and preset_accent != last_accent:
        accent = preset_accent
    else:
        accent = next((a for a in accent_pool if a != last_accent), accent_pool[0])

    # 6. Pace default from chosen style preset
    pace = preset_pace

    return {
        "template": template,
        "style_preset": style_preset,
        "opener_move": opener,
        "theme": theme,
        "accent": accent,
        "music": music,
        "pace": pace,
        "avoid_repeat": recent_presets[-1] if recent_presets else None,
        "recent_openers": recent_openers[-4:],
        "recent_style_presets": recent_presets[-4:],
    }


# ---------------------------------------------------------------------------
# Record sent Short & message/parent/idempotency linking
# ---------------------------------------------------------------------------
def record_sent(
    state: dict[str, Any],
    *,
    short_id: str,
    template: str,
    category: str,
    title: str = "",
    telegram_message_id: str | None = None,
    parent_short_id: str | None = None,
    idempotency_key: str | None = None,
    category_type: Literal["action", "consume"] | None = None,
    unprompted: bool = False,
    style_preset: str | None = None,
    opener_move: str | None = None,
    theme: str | None = None,
    accent: str | None = None,
    music: bool | None = None,
    before_photo_path: str | None = None,
    sent_at: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ts = sent_at or _now_iso()
    ctype = category_type or classify_category_type(category, template=template)
    clean_key = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None

    rec: dict[str, Any] = {
        "short_id": short_id,
        "template": template,
        "category": category,
        "category_type": ctype,
        "idempotency_key": clean_key,
        "title": title,
        "telegram_message_id": str(telegram_message_id) if telegram_message_id is not None else None,
        "parent_short_id": parent_short_id,
        "unprompted": bool(unprompted),
        "style_preset": style_preset,
        "opener_move": opener_move,
        "theme": theme,
        "accent": accent,
        "music": music,
        "before_photo_path": before_photo_path,
        "sent_at": ts,
        "outcome": "sent",
        "outcome_at": ts,
        "elapsed_minutes": None,
        "note": None,
        "metrics": metrics or {},
    }
    state["shorts"][short_id] = rec
    if telegram_message_id is not None:
        state["message_index"][str(telegram_message_id)] = short_id
    if clean_key is not None:
        state.setdefault("idempotency_keys", {})[clean_key] = {
            "short_id": short_id,
            "category": category,
            "template": template,
            "sent_at": ts,
        }

    # Update variety history (keep bounded to last 32 entries)
    hist = state["history"]
    if opener_move:
        hist["openers"] = (hist["openers"] + [opener_move])[-32:]
    if style_preset:
        hist["style_presets"] = (hist["style_presets"] + [style_preset])[-32:]
    if theme:
        hist["themes"] = (hist["themes"] + [theme])[-32:]
    if accent:
        hist["accents"] = (hist["accents"] + [accent])[-32:]
    if music is not None:
        hist["music"] = (hist["music"] + [bool(music)])[-32:]

    # Ensure category slot exists
    state["categories"].setdefault(category, {
        "category_type": ctype,
        "backed_off": False,
        "backed_off_at": None,
    })
    return rec


def lookup_short(
    state: dict[str, Any],
    *,
    short_id: str | None = None,
    telegram_message_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any] | None:
    sid = short_id
    if not sid and telegram_message_id is not None:
        sid = state["message_index"].get(str(telegram_message_id))
    if not sid and idempotency_key is not None:
        entry = state.get("idempotency_keys", {}).get(idempotency_key.strip())
        if isinstance(entry, dict):
            sid = entry.get("short_id")
    if not sid:
        return None
    rec = state["shorts"].get(sid)
    if not rec:
        return None
    result = dict(rec)
    parent_id = rec.get("parent_short_id")
    if parent_id and parent_id in state["shorts"]:
        result["parent"] = state["shorts"][parent_id]
    return result


def find_active_spark(state: dict[str, Any], category: str | None = None) -> dict[str, Any] | None:
    """Return the most recently sent project_spark that isn't completed/ignored yet."""
    cands = []
    for rec in state["shorts"].values():
        if rec.get("template") != "project_spark":
            continue
        if category and rec.get("category") != category:
            continue
        if rec.get("outcome") in ("sent", "replied"):
            cands.append(rec)
    if not cands:
        return None
    cands.sort(key=lambda r: r.get("sent_at", ""), reverse=True)
    return cands[0]


# ---------------------------------------------------------------------------
# Outcome logging, action-only 3-strikes back-off, idempotency, KV opt-out,
# and >3/24h runaway safety guard
# ---------------------------------------------------------------------------
def _record_category_type(rec: dict[str, Any]) -> Literal["action", "consume"]:
    explicit = rec.get("category_type")
    if explicit in ("action", "consume"):
        return explicit
    return classify_category_type(rec.get("category"), template=rec.get("template"))


def _category_consecutive_ignored(state: dict[str, Any], category: str) -> int:
    if classify_category_type(category) == "consume":
        return 0
    unprompted_in_cat = [
        r for r in state["shorts"].values()
        if r.get("category") == category
        and r.get("unprompted") is True
        and _record_category_type(r) == "action"
    ]
    unprompted_in_cat.sort(key=lambda r: r.get("sent_at", ""))
    streak = 0
    for rec in reversed(unprompted_in_cat):
        out = rec.get("outcome")
        if out == "ignored":
            streak += 1
        elif out in ("replied", "completed"):
            break
        else:
            # Still pending 'sent' does not clear prior ignores, nor count until marked ignored
            continue
    return streak


def record_outcome(
    state: dict[str, Any],
    *,
    short_id: str,
    outcome: str,
    elapsed_minutes: float | None = None,
    note: str | None = None,
    outcome_at: str | None = None,
) -> dict[str, Any]:
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"Invalid outcome '{outcome}'. Must be one of {VALID_OUTCOMES}")
    rec = state["shorts"].get(short_id)
    if not rec:
        raise KeyError(f"Unknown short_id: {short_id}")

    ts = outcome_at or _now_iso()
    rec["outcome"] = outcome
    rec["outcome_at"] = ts
    if elapsed_minutes is not None:
        rec["elapsed_minutes"] = elapsed_minutes
    if note is not None:
        rec["note"] = note

    cat = rec["category"]
    ctype = _record_category_type(rec)
    cat_meta = state["categories"].setdefault(cat, {
        "category_type": ctype,
        "backed_off": False,
        "backed_off_at": None,
    })

    if outcome in ("replied", "completed"):
        cat_meta["backed_off"] = False
        cat_meta["backed_off_at"] = None
    elif outcome == "ignored" and rec.get("unprompted") and ctype == "action":
        # Silence counts ONLY for `action` categories; `consume` silence is neutral.
        streak = _category_consecutive_ignored(state, cat)
        if streak >= 3:
            cat_meta["backed_off"] = True
            cat_meta["backed_off_at"] = ts

    return rec


def sweep_stale_to_ignored(
    state: dict[str, Any],
    older_than_hours: float = 24.0,
    now_iso: str | None = None,
) -> list[str]:
    """
    Mark unanswered unprompted `action` Shorts older than `older_than_hours` as `ignored`.
    `consume` categories (`report_digest`, `release`, etc.) are never swept—silent watching is neutral.
    """
    now_dt = _resolve_now_dt(now_iso=now_iso)
    cutoff = now_dt - timedelta(hours=older_than_hours)
    updated: list[str] = []
    for sid, rec in state["shorts"].items():
        if not rec.get("unprompted") or rec.get("outcome") != "sent":
            continue
        if _record_category_type(rec) != "action":
            continue
        sent_dt = _parse_dt(rec["sent_at"], fallback_tz=now_dt.tzinfo)
        if sent_dt <= cutoff:
            record_outcome(
                state,
                short_id=sid,
                outcome="ignored",
                note="auto-swept unanswered",
                outcome_at=now_dt.isoformat(timespec="seconds"),
            )
            updated.append(sid)
    return updated


def _recent_auto_reels_24h(state: dict[str, Any], now_dt: datetime) -> list[str]:
    """Return short_ids of non-victory Reels sent within the trailing 24 hours."""
    window_start = now_dt - timedelta(hours=24)
    recent: list[tuple[datetime, str]] = []
    for rec in state["shorts"].values():
        # Victory clips are user-triggered celebrations after an after-photo, not auto-Reels.
        if rec.get("template") == "victory_clip":
            continue
        sent_raw = rec.get("sent_at")
        if not sent_raw:
            continue
        try:
            sent_dt = _parse_dt(str(sent_raw), fallback_tz=now_dt.tzinfo)
        except ValueError:
            continue
        if window_start < sent_dt <= now_dt:
            recent.append((sent_dt, rec["short_id"]))
    recent.sort(key=lambda pair: pair[0])
    return [sid for _, sid in recent]


def can_push(
    state: dict[str, Any],
    category: str,
    *,
    idempotency_key: str | None = None,
    category_type: Literal["action", "consume"] | None = None,
    now_iso: str | None = None,
    date_str: str | None = None,
    kv_reader: Callable[[str], str | None] | None = None,
    skip_kv: bool = False,
    tau_db: Path | None = None,
) -> dict[str, Any]:
    """
    Safety gate before rendering/sending a Reel:
    1. Natural idempotency key (`--key`): prevents duplicate Reels on retries or double-fired schedules.
    2. `tau kv` category opt-out (`reels.<category> == off`): honors instant user opt-out.
    3. Action-only 3-strikes back-off: applies to `action` categories (`project_spark`); `consume` silence is neutral.
    4. Runaway guard (>3 auto-Reels in trailing 24h): logs warning + falls back to plain text.
    """
    ctype = category_type or classify_category_type(category)
    now_dt = _resolve_now_dt(now_iso=now_iso, date_str=date_str)
    clean_key = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None

    # 1. Natural idempotency key check
    if clean_key is not None:
        existing = state.get("idempotency_keys", {}).get(clean_key)
        if existing is not None:
            return {
                "allowed": False,
                "category": category,
                "category_type": ctype,
                "reason": "already_sent",
                "idempotency_key": clean_key,
                "existing_short_id": existing.get("short_id") if isinstance(existing, dict) else None,
                "sent_at": existing.get("sent_at") if isinstance(existing, dict) else None,
                "recommendation": (
                    f"Idempotency key '{clean_key}' was already sent. "
                    "Do not render or send a duplicate Reel; exit cleanly."
                ),
            }

    # 2. `tau kv` category opt-out check (`reels.<category> == off`)
    if not skip_kv:
        reader = kv_reader or (lambda cat: read_reel_kv_value(cat, db_path=tau_db))
        kv_val = reader(category)
        if kv_val is not None and kv_val.strip().lower() in KV_OPT_OUT_VALUES:
            return {
                "allowed": False,
                "category": category,
                "category_type": ctype,
                "reason": "kv_opt_out",
                "kv_key": f"reels.{category}",
                "kv_value": kv_val.strip().lower(),
                "recommendation": (
                    f"Category '{category}' is turned off in tau kv (reels.{category}={kv_val.strip().lower()}). "
                    "Deliver concise plain text instead."
                ),
            }

    # 3. Action-only 3-strikes anti-nag back-off (`consume` silence is neutral)
    streak = _category_consecutive_ignored(state, category)
    if ctype == "action":
        cat_meta = state["categories"].get(category, {})
        backed_off = bool(cat_meta.get("backed_off")) or streak >= 3
        if backed_off:
            return {
                "allowed": False,
                "category": category,
                "category_type": ctype,
                "reason": "three_strikes_backoff",
                "consecutive_ignored": streak,
                "recommendation": (
                    f"Action category '{category}' hit 3 ignored unprompted Shorts in a row. "
                    "Drop back to plain text without nagging until the user asks for video again."
                ),
            }

    # 4. Runaway safety guard (>3 auto-Reels in trailing 24h)
    recent_24h = _recent_auto_reels_24h(state, now_dt)
    if len(recent_24h) >= RUNAWAY_LIMIT_24H:
        event = {
            "at": now_dt.isoformat(timespec="seconds"),
            "category": category,
            "idempotency_key": clean_key,
            "sent_last_24h": len(recent_24h),
            "recent_short_ids": recent_24h,
        }
        state["runaway_events"] = (state.get("runaway_events", []) + [event])[-32:]
        logger.warning(
            "Runaway safety guard tripped: %d auto-Reels already sent in trailing 24h (limit %d) "
            "for category=%s key=%s; falling back to plain text.",
            len(recent_24h),
            RUNAWAY_LIMIT_24H,
            category,
            clean_key,
        )
        return {
            "allowed": False,
            "category": category,
            "category_type": ctype,
            "reason": "runaway_24h_guard",
            "sent_last_24h": len(recent_24h),
            "limit_24h": RUNAWAY_LIMIT_24H,
            "recent_24h_short_ids": recent_24h,
            "consecutive_ignored": streak,
            "recommendation": (
                f"Runaway guard tripped ({len(recent_24h)} auto-Reels sent in last 24h; >{RUNAWAY_LIMIT_24H} blocked). "
                "Logged warning and falling back to plain text."
            ),
        }

    return {
        "allowed": True,
        "category": category,
        "category_type": ctype,
        "reason": "ok",
        "idempotency_key": clean_key,
        "sent_last_24h": len(recent_24h),
        "limit_24h": RUNAWAY_LIMIT_24H,
        "consecutive_ignored": streak,
    }


def reset_category(state: dict[str, Any], category: str) -> dict[str, Any]:
    ctype = classify_category_type(category)
    state["categories"][category] = {
        "category_type": ctype,
        "backed_off": False,
        "backed_off_at": None,
    }
    for rec in state["shorts"].values():
        if rec.get("category") == category and rec.get("outcome") == "ignored":
            rec["outcome"] = "replied"
            rec["note"] = (rec.get("note") or "") + " [category-reset]"
    return state["categories"][category]


def compute_stats(state: dict[str, Any]) -> dict[str, Any]:
    shorts = list(state["shorts"].values())
    total = len(shorts)
    sparks = [s for s in shorts if s.get("template") == "project_spark"]
    sparks_completed = [s for s in sparks if s.get("outcome") == "completed"]
    sparks_replied = [s for s in sparks if s.get("outcome") in ("replied", "completed")]
    return {
        "total_shorts": total,
        "by_template": {
            t: sum(1 for s in shorts if s.get("template") == t)
            for t in TEMPLATES
        },
        "by_outcome": {
            o: sum(1 for s in shorts if s.get("outcome") == o)
            for o in VALID_OUTCOMES
        },
        "project_spark_completion_rate": round(len(sparks_completed) / len(sparks), 3) if sparks else None,
        "project_spark_reply_rate": round(len(sparks_replied) / len(sparks), 3) if sparks else None,
        "backed_off_categories": [c for c, m in state["categories"].items() if m.get("backed_off")],
        "idempotency_keys_recorded": len(state.get("idempotency_keys", {})),
        "runaway_guard_trips": len(state.get("runaway_events", [])),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Tau Shorts variety, outcome, idempotency, KV opt-out, and safety guard state helper."
    )
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_PATH, help="Path to shorts-state.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sug = sub.add_parser("suggest", help="Suggest next non-repeating opener, theme, accent, and music flag")
    p_sug.add_argument("--template", choices=list(TEMPLATES), default="report_digest")

    p_can = sub.add_parser("can-push", help="Check idempotency key, tau kv opt-out, action 3-strikes, and >3/24h runaway guard")
    p_can.add_argument("category", help="Short category (e.g. project_spark, home_fix, report_digest, release)")
    p_can.add_argument("--key", dest="idempotency_key", default=None, help="Natural idempotency key (e.g. release-v0.6.1, sweep-2026-W51)")
    p_can.add_argument("--category-type", choices=["action", "consume"], default=None, help="Override inferred action vs consume type")
    p_can.add_argument("--now", dest="now_iso", default=None, help="Override current ISO timestamp")
    p_can.add_argument("--date", default=None, help="Legacy YYYY-MM-DD override")
    p_can.add_argument("--tau-db", type=Path, default=None, help="Optional path to tau.sqlite for tau kv reads")
    p_can.add_argument("--skip-kv", action="store_true", help="Skip tau kv opt-out check")

    p_sent = sub.add_parser("record-sent", help="Record a sent Short, idempotency key, and telegram_message_id mapping")
    p_sent.add_argument("--short-id", required=True)
    p_sent.add_argument("--template", choices=list(TEMPLATES), required=True)
    p_sent.add_argument("--category", default="general")
    p_sent.add_argument("--category-type", choices=["action", "consume"], default=None)
    p_sent.add_argument("--key", dest="idempotency_key", default=None, help="Natural idempotency key (e.g. release-v0.6.1)")
    p_sent.add_argument("--title", default="")
    p_sent.add_argument("--message-id", default=None)
    p_sent.add_argument("--parent-short-id", default=None)
    p_sent.add_argument("--unprompted", action="store_true")
    p_sent.add_argument("--style-preset", choices=STYLE_PRESETS, default=None)
    p_sent.add_argument("--opener-move", default=None)
    p_sent.add_argument("--theme", default=None)
    p_sent.add_argument("--accent", default=None)
    p_sent.add_argument("--music", choices=["true", "false"], default=None)
    p_sent.add_argument("--before-photo", default=None)
    p_sent.add_argument("--sent-at", default=None)

    p_out = sub.add_parser("record-outcome", help="Update outcome for a sent Short")
    p_out.add_argument("--short-id", required=True)
    p_out.add_argument("--outcome", choices=list(VALID_OUTCOMES), required=True)
    p_out.add_argument("--elapsed-minutes", type=float, default=None)
    p_out.add_argument("--note", default=None)

    p_lkp = sub.add_parser("lookup", help="Look up a Short by --short-id, --message-id, or --key")
    p_lkp.add_argument("--short-id", default=None)
    p_lkp.add_argument("--message-id", default=None)
    p_lkp.add_argument("--key", dest="idempotency_key", default=None)

    p_act = sub.add_parser("find-active-spark", help="Find most recent open project_spark awaiting after photo")
    p_act.add_argument("--category", default=None)

    p_swp = sub.add_parser("sweep-ignored", help="Mark unanswered unprompted action Shorts older than N hours as ignored")
    p_swp.add_argument("--older-than-hours", type=float, default=24.0)

    p_rst = sub.add_parser("reset-category", help="Re-enable an action category after 3-strikes back-off")
    p_rst.add_argument("category")

    sub.add_parser("stats", help="Print completion and outcome stats")

    args = parser.parse_args(argv)
    state = load_state(args.state_file)

    if args.cmd == "suggest":
        print(json.dumps(suggest_variety(state, template=args.template), indent=2))
    elif args.cmd == "can-push":
        res = can_push(
            state,
            args.category,
            idempotency_key=args.idempotency_key,
            category_type=args.category_type,
            now_iso=args.now_iso,
            date_str=args.date,
            skip_kv=args.skip_kv,
            tau_db=args.tau_db,
        )
        if res.get("reason") == "runaway_24h_guard":
            save_state(state, args.state_file)
        print(json.dumps(res, indent=2))
    elif args.cmd == "record-sent":
        music_val = None if args.music is None else (args.music == "true")
        rec = record_sent(
            state,
            short_id=args.short_id,
            template=args.template,
            category=args.category,
            category_type=args.category_type,
            idempotency_key=args.idempotency_key,
            title=args.title,
            telegram_message_id=args.message_id,
            parent_short_id=args.parent_short_id,
            unprompted=args.unprompted,
            style_preset=args.style_preset,
            opener_move=args.opener_move,
            theme=args.theme,
            accent=args.accent,
            music=music_val,
            before_photo_path=args.before_photo,
            sent_at=args.sent_at,
        )
        save_state(state, args.state_file)
        print(json.dumps(rec, indent=2))
    elif args.cmd == "record-outcome":
        rec = record_outcome(
            state,
            short_id=args.short_id,
            outcome=args.outcome,
            elapsed_minutes=args.elapsed_minutes,
            note=args.note,
        )
        save_state(state, args.state_file)
        print(json.dumps(rec, indent=2))
    elif args.cmd == "lookup":
        rec = lookup_short(
            state,
            short_id=args.short_id,
            telegram_message_id=args.message_id,
            idempotency_key=args.idempotency_key,
        )
        print(json.dumps(rec, indent=2))
    elif args.cmd == "find-active-spark":
        rec = find_active_spark(state, category=args.category)
        print(json.dumps(rec, indent=2))
    elif args.cmd == "sweep-ignored":
        updated = sweep_stale_to_ignored(state, older_than_hours=args.older_than_hours)
        save_state(state, args.state_file)
        print(json.dumps({"swept_to_ignored": updated}, indent=2))
    elif args.cmd == "reset-category":
        res = reset_category(state, args.category)
        save_state(state, args.state_file)
        print(json.dumps(res, indent=2))
    elif args.cmd == "stats":
        print(json.dumps(compute_stats(state), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
