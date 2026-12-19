"""Optional portable runtime configuration loader for `short-brief-video`.

Precedence (highest to lowest):
1. Explicit environment variables:
   - `TAU_SHORTS_DEFAULT_VOICE`
   - `TAU_SHORTS_VOICES_DIR`
   - `TAU_SHORTS_CLONE_PYTHON`
2. Explicit config file via `TAU_SHORTS_CONFIG_FILE` (if env var is set, ONLY that path is read).
3. Local workspace `memory/shorts-config.json` (when installed under `<workspace>/.agents/skills/<skill>/`):
   may override non-executable preferences (`default_voice`, `voices_dir`), NEVER `clone_python`.
4. Owner-owned user config `~/.config/tau/shorts.json` (trusted for `default_voice`, `voices_dir`,
   and `clone_python`).
5. Built-in portable fallback (`en-US-AvaMultilingualNeural`).

Security invariant: agent-writable workspace `memory/shorts-config.json` can NEVER set or override
the `clone_python` executable path. Only `TAU_SHORTS_CLONE_PYTHON`, `TAU_SHORTS_CONFIG_FILE`, or
owner-owned `~/.config/tau/shorts.json` may configure `clone_python`.

Zero personal paths or voice names are hardcoded; safe to import in stdlib-only environments.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PORTABLE_DEFAULT_VOICE = "en-US-AvaMultilingualNeural"


def _workspace_config_path() -> Path | None:
    here = Path(__file__).resolve()
    if len(here.parents) >= 5 and here.parents[2].name == "skills" and here.parents[3].name == ".agents":
        return here.parents[4] / "memory" / "shorts-config.json"
    return None


def _user_config_path() -> Path:
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        return Path(xdg_config).expanduser() / "tau" / "shorts.json"
    return Path.home() / ".config" / "tau" / "shorts.json"


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:
        print(f"[shorts-config] warning: ignoring unreadable config {path}: {exc}", file=sys.stderr)
        return {}


def _load_trusted_config() -> dict[str, Any]:
    """Load owner-controlled config only (`TAU_SHORTS_CONFIG_FILE` or `~/.config/tau/shorts.json`)."""
    explicit = os.environ.get("TAU_SHORTS_CONFIG_FILE")
    if explicit is not None:
        cleaned = explicit.strip()
        if not cleaned:
            return {}
        return _read_json_dict(Path(cleaned).expanduser())
    return _read_json_dict(_user_config_path())


def load_shorts_config() -> dict[str, Any]:
    """Load merged optional config (`default_voice`, `voices_dir`, `clone_python`).

    `clone_python` is strictly stripped from workspace `memory/shorts-config.json` so an
    agent-writable workspace file cannot choose an arbitrary executable for trusted workers.
    """
    explicit = os.environ.get("TAU_SHORTS_CONFIG_FILE")
    if explicit is not None:
        cleaned = explicit.strip()
        if not cleaned:
            return {}
        return _read_json_dict(Path(cleaned).expanduser())

    merged: dict[str, Any] = {}
    user_cfg = _read_json_dict(_user_config_path())
    merged.update(user_cfg)

    ws_path = _workspace_config_path()
    if ws_path is not None:
        ws_cfg = _read_json_dict(ws_path)
        if "clone_python" in ws_cfg:
            print(
                f"[shorts-config] warning: ignoring 'clone_python' in workspace config {ws_path}; "
                "set TAU_SHORTS_CLONE_PYTHON or ~/.config/tau/shorts.json instead",
                file=sys.stderr,
            )
            ws_cfg = {k: v for k, v in ws_cfg.items() if k != "clone_python"}
        merged.update(ws_cfg)

    return merged


def resolve_default_voice() -> str:
    """Resolve effective default voice (env > config > portable Ava fallback)."""
    env_voice = os.environ.get("TAU_SHORTS_DEFAULT_VOICE", "").strip()
    if env_voice:
        return env_voice
    cfg_voice = str(load_shorts_config().get("default_voice") or "").strip()
    if cfg_voice:
        return cfg_voice
    return PORTABLE_DEFAULT_VOICE


def resolve_configured_voices_dir(explicit: str | Path | None = None) -> str:
    """Resolve voices dir (explicit > TAU_SHORTS_VOICES_DIR > config `voices_dir` > '')."""
    if explicit is not None:
        return str(explicit).strip()
    env_dir = os.environ.get("TAU_SHORTS_VOICES_DIR", "").strip()
    if env_dir:
        return env_dir
    return str(load_shorts_config().get("voices_dir") or "").strip()


def resolve_configured_clone_python(explicit: str | None = None) -> str:
    """Resolve clone Python path from trusted sources only.

    Precedence: explicit > `TAU_SHORTS_CLONE_PYTHON` > `TAU_SHORTS_CONFIG_FILE` /
    `~/.config/tau/shorts.json`. Never reads `clone_python` from workspace `memory/shorts-config.json`.
    """
    if explicit is not None:
        return str(explicit).strip()
    env_py = os.environ.get("TAU_SHORTS_CLONE_PYTHON", "").strip()
    if env_py:
        return env_py
    return str(_load_trusted_config().get("clone_python") or "").strip()
