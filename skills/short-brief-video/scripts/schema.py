"""Versioned semantic Storyboard schema (`schema_version: 1`) and caption generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .config import PORTABLE_DEFAULT_VOICE, resolve_default_voice
from .themes import STYLE_PRESETS

DEFAULT_VOICE = PORTABLE_DEFAULT_VOICE

StylePresetName = Literal[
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


# ---------------------------------------------------------------------------
# Block-specific structured data models (5 composable building blocks)
# ---------------------------------------------------------------------------
class HookTile(BaseModel):
    title: str = Field(..., min_length=1, max_length=32)
    subtitle: str = Field(default="", max_length=40)
    icon: str = "spark"
    accent: str | None = None


class HookData(BaseModel):
    hero_stat: str | None = Field(default=None, max_length=24)
    headline: str = Field(..., min_length=1, max_length=96)
    subhead: str | None = Field(default=None, max_length=120)
    chips: list[str] = Field(default_factory=list, max_length=4)
    tiles: list[HookTile] = Field(default_factory=list, max_length=4)
    cta_pill: str | None = Field(default=None, max_length=48)
    icon: str | None = None


class CardItem(BaseModel):
    title: str = Field(..., min_length=1, max_length=64)
    subtitle: str = Field(default="", max_length=110)
    icon: str = "spark"
    accent: str | None = None
    badge: str | None = Field(default=None, max_length=20)
    badge_accent: str | None = None
    trigger_word: str | None = None


class CardStackData(BaseModel):
    headline: str | None = Field(default=None, max_length=72)
    subhead: str | None = Field(default=None, max_length=96)
    cards: list[CardItem] = Field(..., min_length=1, max_length=4)


class PhotoHighlight(BaseModel):
    cx: float = Field(0.5, ge=0.05, le=0.95)
    cy: float = Field(0.45, ge=0.05, le=0.95)
    radius: float = Field(0.24, ge=0.08, le=0.55)
    label: str | None = Field(default=None, max_length=40)


class PhotoFocusData(BaseModel):
    """Single user photo with soft highlight OR animated before/after wipe."""

    mode: Literal["single", "before_after"] = "single"
    photo_path: str | None = None
    before_path: str | None = None
    after_path: str | None = None
    before_label: str = Field(default="BEFORE", max_length=16)
    after_label: str = Field(default="AFTER", max_length=16)
    headline: str | None = Field(default=None, max_length=72)
    subhead: str | None = Field(default=None, max_length=100)
    payoff_stat: str | None = Field(default=None, max_length=24)
    highlight: PhotoHighlight | None = None
    wipe_start_frac: float = Field(default=0.28, ge=0.05, le=0.8)
    wipe_end_frac: float = Field(default=0.72, ge=0.2, le=0.95)

    @model_validator(mode="after")
    def validate_paths(self) -> "PhotoFocusData":
        if self.mode == "before_after" or (self.before_path and self.after_path):
            self.mode = "before_after"
            if not self.before_path or not self.after_path:
                raise ValueError("before_after mode requires both before_path and after_path")
            if self.wipe_end_frac <= self.wipe_start_frac:
                self.wipe_end_frac = min(0.95, self.wipe_start_frac + 0.35)
        else:
            if not self.photo_path and self.before_path:
                self.photo_path = self.before_path
            if not self.photo_path:
                raise ValueError("single photo_focus requires photo_path (or before_path)")
        return self


class ToolCheckItem(BaseModel):
    name: str = Field(..., min_length=1, max_length=48)
    substitute: str | None = Field(default=None, max_length=56)
    trigger_word: str | None = None


class FirstMoveSpec(BaseModel):
    label: str = Field(default="TINY FIRST MOVE", max_length=28)
    text: str = Field(..., min_length=1, max_length=110)
    trigger_word: str | None = None


class QuickStepsData(BaseModel):
    headline: str = Field(default="Grab & Go", max_length=64)
    tools: list[ToolCheckItem] = Field(default_factory=list, max_length=4)
    first_move: FirstMoveSpec
    steps: list[str] = Field(default_factory=list, max_length=4)


class ActionCloseData(BaseModel):
    headline: str = Field(..., min_length=1, max_length=72)
    stat_badge: str | None = Field(default=None, max_length=24)
    cta_text: str = Field(..., min_length=1, max_length=84)
    subtext: str | None = Field(default=None, max_length=110)
    icon: str = "check"


# ---------------------------------------------------------------------------
# Top-level Storyboard models
# ---------------------------------------------------------------------------
class ReplacementRule(BaseModel):
    spoken: list[str]
    display: str

    @model_validator(mode="before")
    @classmethod
    def coerce_rule(cls, v: Any) -> Any:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            spoken, display = v
            if isinstance(spoken, str):
                spoken = spoken.split()
            return {"spoken": list(spoken), "display": str(display)}
        if isinstance(v, dict) and isinstance(v.get("spoken"), str):
            return {"spoken": v["spoken"].split(), "display": v["display"]}
        return v


class SceneSpec(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)
    block: Literal["hook", "card_stack", "photo_focus", "quick_steps", "action_close"]
    accent: str | None = None
    badge: str | None = Field(default=None, max_length=36)
    tts: str = Field(default="", max_length=420)
    replacements: list[ReplacementRule] = Field(default_factory=list)
    pad_before: float = Field(default=0.14, ge=0.0, le=2.0)
    pad_after: float = Field(default=0.24, ge=0.0, le=2.5)
    min_duration: float = Field(default=0.0, ge=0.0, le=20.0)
    pause_before_cta: bool = False
    data: dict[str, Any] = Field(default_factory=dict)

    _parsed_data: Any = None

    @model_validator(mode="after")
    def validate_block_data(self) -> "SceneSpec":
        model_map = {
            "hook": HookData,
            "card_stack": CardStackData,
            "photo_focus": PhotoFocusData,
            "quick_steps": QuickStepsData,
            "action_close": ActionCloseData,
        }
        model_cls = model_map[self.block]
        parsed = model_cls.model_validate(self.data)
        self.data = parsed.model_dump()
        return self

    def parsed(self) -> HookData | CardStackData | PhotoFocusData | QuickStepsData | ActionCloseData:
        model_map = {
            "hook": HookData,
            "card_stack": CardStackData,
            "photo_focus": PhotoFocusData,
            "quick_steps": QuickStepsData,
            "action_close": ActionCloseData,
        }
        return model_map[self.block].model_validate(self.data)


class StyleConfig(BaseModel):
    style_preset: StylePresetName | None = None
    theme: Literal["dark_glass", "warm_paper"] = "dark_glass"
    accent: str | None = None
    pace: Literal["calm", "normal", "brisk"] = "normal"
    music: bool = True
    opener_move: Literal["number", "question", "photo", "quote", "verb"] = "number"
    voice: str = Field(default_factory=resolve_default_voice, min_length=1, max_length=256)

    @field_validator("voice", mode="before")
    @classmethod
    def default_voice_if_blank(cls, v: Any) -> str:
        if v is None:
            return resolve_default_voice()
        s = str(v).strip()
        if not s:
            return resolve_default_voice()
        if s.startswith("clone:") and not s[len("clone:"):].strip():
            raise ValueError("clone: voice must specify a voice name or path to a reference audio file")
        return s

    @model_validator(mode="before")
    @classmethod
    def apply_preset_alias_and_defaults(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v
        data = dict(v)
        preset_name = data.get("style_preset") or data.pop("preset", None)
        if preset_name is not None:
            data["style_preset"] = preset_name
            spec = STYLE_PRESETS.get(preset_name)
            if spec is not None:
                if data.get("theme") is None:
                    data["theme"] = spec.default_theme
                if data.get("accent") is None:
                    data["accent"] = spec.default_accent
                if data.get("pace") is None:
                    data["pace"] = spec.default_pace
                if "music" not in data or data.get("music") is None:
                    data["music"] = spec.default_music
        return data

    @model_validator(mode="after")
    def default_accent(self) -> "StyleConfig":
        if not self.accent:
            self.accent = "terracotta" if self.theme == "warm_paper" else "cyan"
        return self


CAPTION_MAX_CHARS = 900
CONSUME_OPT_OUT_FOOTER = 'reply "text" to stop these'
CONSUME_CATEGORIES = frozenset(
    {"report_digest", "release", "digest", "sweep", "weekly_sweep", "research"}
)
ACTION_CATEGORIES = frozenset(
    {"project_spark", "home_fix", "diy", "habit", "action", "garage"}
)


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


class SourceLink(BaseModel):
    label: str = Field(..., min_length=1, max_length=60)
    url: str | None = None


class CaptionConfig(BaseModel):
    summary: str = Field(default="", max_length=420)
    checklist: list[str] = Field(default_factory=list, max_length=12)
    sources: list[SourceLink] = Field(default_factory=list, max_length=8)
    dossier_path: str | None = Field(default=None, max_length=260)


class ActionConfig(BaseModel):
    type: Literal["none", "timer_and_after_photo", "reply_choice", "open_link"] = "none"
    reply_keyword: str | None = None
    timer_minutes: int | None = Field(default=None, ge=1, le=180)
    prompt: str = Field(default="", max_length=160)


class Storyboard(BaseModel):
    schema_version: Literal[1] = 1
    short_id: str = Field(default_factory=lambda: f"short-{int(time.time())}")
    parent_short_id: str | None = None
    template: Literal["project_spark", "victory_clip", "report_digest", "release"] = "report_digest"
    category: str = Field(default="general", max_length=40)
    title: str = Field(..., min_length=1, max_length=96)
    footer_label: str | None = Field(default=None, max_length=56)
    style_preset: StylePresetName | None = None
    style: StyleConfig = Field(default_factory=StyleConfig)
    caption: CaptionConfig = Field(default_factory=CaptionConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    scenes: list[SceneSpec] = Field(..., min_length=1, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def sync_style_preset(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v
        data = dict(v)
        raw_style = data.get("style")
        style_dict = dict(raw_style) if isinstance(raw_style, dict) else {}
        top_preset = data.get("style_preset")
        nested_preset = style_dict.get("style_preset") or style_dict.get("preset")
        resolved = top_preset if top_preset is not None else nested_preset
        if resolved is not None:
            data["style_preset"] = resolved
            style_dict["style_preset"] = resolved
            style_dict.pop("preset", None)
            data["style"] = style_dict
        return data

    @field_validator("short_id")
    @classmethod
    def clean_short_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            return f"short-{int(time.time())}"
        return s

    @classmethod
    def from_file(cls, path: Path) -> "Storyboard":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def _trim_text_cleanly(text: str, limit: int) -> str:
    """Trim plain text to <= `limit` chars without slicing mid-word where avoidable."""
    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[: max(0, limit)]
    cut = text[: limit - 1].rstrip()
    # Prefer cutting on a line or word boundary if it doesn't discard too much
    nl = cut.rfind("\n")
    if nl >= int(limit * 0.55):
        cut = cut[:nl].rstrip()
    else:
        sp = cut.rfind(" ")
        if sp >= int(limit * 0.65):
            cut = cut[:sp].rstrip(" ,;:-")
    return cut + "…"


def enforce_caption_cap(
    body: str,
    max_chars: int = CAPTION_MAX_CHARS,
    pinned_footer: str | None = None,
) -> str:
    """Guarantee a hard <= `max_chars` Telegram caption while preserving `pinned_footer` last."""
    cap = min(max_chars, CAPTION_MAX_CHARS) if max_chars > CAPTION_MAX_CHARS else max_chars
    body_clean = body.strip()
    footer_clean = (pinned_footer or "").strip()

    if not footer_clean:
        return _trim_text_cleanly(body_clean, cap)

    if len(footer_clean) >= cap:
        return _trim_text_cleanly(footer_clean, cap)

    if not body_clean:
        return footer_clean

    sep = "\n\n"
    combined = f"{body_clean}{sep}{footer_clean}"
    if len(combined) <= cap:
        return combined

    body_budget = cap - len(footer_clean) - len(sep)
    if body_budget <= 1:
        return footer_clean
    trimmed_body = _trim_text_cleanly(body_clean, body_budget)
    return f"{trimmed_body}{sep}{footer_clean}"


def build_pinned_footer(sb: Storyboard) -> str:
    """Build pinned caption footer (dossier path + consume opt-out cue) always kept last."""
    footer_lines: list[str] = []
    dossier = (sb.caption.dossier_path or "").strip()
    if dossier:
        footer_lines.append(f"Dossier: {dossier}")
    if classify_category_type(sb.category, sb.template) == "consume":
        footer_lines.append(CONSUME_OPT_OUT_FOOTER)
    return "\n".join(footer_lines)


def generate_telegram_caption(sb: Storyboard, max_chars: int = CAPTION_MAX_CHARS) -> str:
    """
    Auto-generate a crisp, mobile-scannable Telegram caption strictly capped at <= 900 chars.
    - Full source URLs stay in companion.json / dossier rather than overflowing the caption.
    - Long numbered lists cut cleanly to the top N items instead of mid-item truncation.
    - Pinned footer (dossier path + consume opt-out cue) is always kept intact at the bottom.
    """
    cap = min(max_chars, CAPTION_MAX_CHARS) if max_chars > CAPTION_MAX_CHARS else max_chars
    pinned_footer = build_pinned_footer(sb)
    sep_len = 2 if pinned_footer else 0
    body_budget = max(0, cap - len(pinned_footer) - sep_len)

    blocks: list[str] = []
    blocks.append(sb.title.strip())

    def _current_len(extra: str = "") -> int:
        parts = [b for b in blocks if b]
        if extra:
            parts.append(extra)
        return len("\n\n".join(parts))

    if sb.caption.summary.strip():
        summary_txt = sb.caption.summary.strip()
        if _current_len(summary_txt) <= body_budget:
            blocks.append(summary_txt)
        else:
            avail = body_budget - _current_len() - (2 if blocks else 0)
            if avail >= 24:
                blocks.append(_trim_text_cleanly(summary_txt, avail))

    # Include quick tools check for project_spark if quick_steps scene exists
    if sb.template == "project_spark":
        tools_items: list[str] = []
        for sc in sb.scenes:
            if sc.block == "quick_steps":
                qd = sc.parsed()
                assert isinstance(qd, QuickStepsData)
                for t in qd.tools:
                    if t.substitute:
                        tools_items.append(f"{t.name} (or {t.substitute})")
                    else:
                        tools_items.append(t.name)
        if tools_items:
            tools_block = "Tools: " + " · ".join(tools_items)
            if _current_len(tools_block) <= body_budget:
                blocks.append(tools_block)
            else:
                avail = body_budget - _current_len() - 2
                if avail >= 24:
                    blocks.append(_trim_text_cleanly(tools_block, avail))

    # Action line (reserve budget ahead of long checklists/sources so CTA stays intact)
    action_line = sb.action.prompt.strip()
    if not action_line and sb.action.type == "timer_and_after_photo":
        kw = sb.action.reply_keyword or "go"
        mins = sb.action.timer_minutes or 15
        action_line = f"Reply '{kw}' to start a {mins}-min timer (send an after photo when done)."
    action_block = f"Next: {action_line}" if action_line else ""
    action_reserve = (len(action_block) + 2) if action_block else 0

    # Step-by-step checklist / numbered find list (cut cleanly to top N if over budget)
    checklist = [c.strip() for c in sb.caption.checklist if c.strip()]
    if not checklist and sb.template == "project_spark":
        for sc in sb.scenes:
            if sc.block == "quick_steps":
                qd = sc.parsed()
                assert isinstance(qd, QuickStepsData)
                if qd.steps:
                    checklist.extend(s.strip() for s in qd.steps if s.strip())
                else:
                    checklist.append(qd.first_move.text.strip())

    if checklist:
        header = "Steps:" if sb.template == "project_spark" else ""
        list_budget = body_budget - action_reserve
        chosen: list[str] = []
        for idx, step in enumerate(checklist, start=1):
            candidate_lines = ([header] if header else []) + chosen + [f"{idx}. {step}"]
            remaining = len(checklist) - idx
            more_hint = (
                f"(+{remaining} more in dossier)" if sb.caption.dossier_path else f"(+{remaining} more)"
            )
            # Check if candidate + optional overflow note fits
            check_lines = list(candidate_lines)
            if remaining > 0:
                check_lines.append(more_hint)
            if _current_len("\n".join(check_lines)) <= list_budget:
                chosen.append(f"{idx}. {step}")
            elif remaining == 0 and _current_len("\n".join(candidate_lines)) <= list_budget:
                chosen.append(f"{idx}. {step}")
            else:
                break
        if chosen:
            list_lines = ([header] if header else []) + chosen
            omitted = len(checklist) - len(chosen)
            if omitted > 0:
                hint = f"(+{omitted} more in dossier)" if sb.caption.dossier_path else f"(+{omitted} more)"
                if _current_len("\n".join(list_lines + [hint])) <= list_budget:
                    list_lines.append(hint)
            blocks.append("\n".join(list_lines))

    if action_block:
        if _current_len(action_block) <= body_budget:
            blocks.append(action_block)
        else:
            avail = body_budget - _current_len() - 2
            if avail >= 20:
                blocks.append(_trim_text_cleanly(action_block, avail))

    # Sources: keep full URLs in companion.json / dossier; only include compact labels in caption
    if sb.caption.sources:
        labels = [s.label.strip() for s in sb.caption.sources if s.label.strip()]
        if labels:
            suffix = " (links in dossier)" if sb.caption.dossier_path else " (full links in companion)"
            src_block = "Sources: " + " | ".join(labels) + suffix
            if _current_len(src_block) <= body_budget:
                blocks.append(src_block)
            else:
                # Fit top N source labels cleanly
                kept_labels: list[str] = []
                for lbl in labels:
                    cand = "Sources: " + " | ".join(kept_labels + [lbl]) + suffix
                    if _current_len(cand) <= body_budget:
                        kept_labels.append(lbl)
                    else:
                        break
                if kept_labels:
                    blocks.append("Sources: " + " | ".join(kept_labels) + suffix)

    body = "\n\n".join(blocks).strip()
    return enforce_caption_cap(body, max_chars=cap, pinned_footer=pinned_footer)
