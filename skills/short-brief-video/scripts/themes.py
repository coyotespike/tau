"""Visual themes (`dark_glass`, `warm_paper`), font scaling, text guardrails, and icons."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Canonical virtual resolution (exact 9:16). Scaled cleanly for 720p (2/3) or 1080p (1.0).
BASE_W = 1080
BASE_H = 1920

FONT_SF = "/System/Library/Fonts/SFNS.ttf"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"
FONT_SERIF = "/System/Library/Fonts/NewYork.ttf"
FONT_AVENIR = "/System/Library/Fonts/Avenir Next.ttc"

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]

ACCENTS_DARK: dict[str, tuple[RGB, RGB]] = {
    "cyan": ((34, 211, 238), (116, 92, 246)),
    "amber": ((245, 158, 11), (234, 88, 12)),
    "copper": ((242, 166, 78), (196, 102, 42)),
    "gold": ((244, 194, 88), (206, 128, 44)),
    "ivory": ((244, 236, 222), (214, 174, 96)),
    "violet": ((168, 85, 247), (236, 72, 153)),
    "emerald": ((16, 185, 129), (20, 184, 166)),
    "coral": ((251, 113, 133), (244, 63, 94)),
    "indigo": ((99, 102, 241), (34, 211, 238)),
    "terracotta": ((234, 118, 76), (245, 158, 11)),
    "sage": ((52, 211, 153), (20, 184, 166)),
    "slate": ((100, 148, 206), (79, 128, 192)),
    "yellow": ((255, 230, 0), (255, 168, 0)),
    "electric_blue": ((0, 229, 255), (24, 119, 255)),
    "hot_pink": ((255, 51, 102), (255, 110, 64)),
    "lime": ((38, 255, 140), (0, 214, 128)),
    "phosphor_amber": ((255, 176, 0), (230, 122, 0)),
    "phosphor_green": ((51, 255, 119), (16, 204, 88)),
}

DARK_ACCENT_CYCLE: tuple[str, ...] = ("cyan", "amber", "violet", "emerald")
NEON_PILL_CYCLE: tuple[RGB, ...] = (
    (0, 235, 255),   # electric cyan
    (255, 78, 120),  # electric coral
    (16, 235, 160),  # neon emerald
)

ACCENTS_WARM: dict[str, tuple[RGB, RGB]] = {
    "terracotta": ((196, 77, 45), (217, 119, 6)),
    "warm_terracotta": ((217, 119, 87), (192, 133, 82)),
    "sage": ((47, 118, 86), (16, 138, 116)),
    "soft_sage": ((122, 158, 126), (146, 178, 140)),
    "caramel": ((192, 133, 82), (217, 158, 96)),
    "honey": ((212, 163, 89), (232, 184, 108)),
    "orange": ((255, 77, 28), (228, 52, 14)),
    "swiss_black": ((20, 20, 22), (56, 56, 62)),
    "cobalt": ((27, 79, 224), (18, 56, 176)),
    "amber": ((186, 106, 18), (217, 119, 6)),
    "indigo": ((67, 86, 168), (99, 102, 241)),
    "emerald": ((33, 125, 86), (20, 148, 120)),
    "cyan": ((14, 116, 144), (37, 99, 235)),
    "violet": ((124, 58, 188), (168, 85, 247)),
    "coral": ((198, 66, 86), (217, 92, 68)),
    "slate": ((51, 92, 138), (71, 118, 168)),
}


@dataclass(frozen=True)
class StylePresetSpec:
    """Deterministic visual, rhythm, and audio profile for a zero-token style preset."""

    name: str
    default_theme: str
    default_accent: str
    default_pace: str
    default_music: bool
    pre_cta_pause_ms: int
    music_gain_scale: float
    sfx_style: str  # "pop" | "click" | "tick" | "chime" | "whoosh" | "victory" | "forged" | "subtle"
    bg_pattern: str  # "default" | "blueprint" | "editorial" | "forged_copper" | "cyber_blueprint" | "neon_kinetic" | "noir_cinema"
    transition: str  # "crossfade" | "wipe_left" | "snap"
    ken_burns_zoom: float
    kinetic_captions: bool = False
    beat_pulse_sec: float = 0.0
    endowed_progress: bool = False
    serif_headlines: bool = False
    polarity_flip: bool = False
    friction_accent: str = "coral"
    resolve_accent: str = "emerald"
    abrupt_end: bool = False
    upbeat_bed: bool = False
    palette_name: str | None = None
    music_style: str = "default"  # "default" | "forged_warm" | "cyber_pulse" | "neon_bass" | "noir_pad" | "beast_upbeat" | "cozy_lofi" | "swiss_editorial" | "retro_8bit"
    card_style: str = "default"  # "default" | "forged_copper" | "cyber_blueprint" | "neon_kinetic" | "noir_cinema" | "beast_pop" | "cozy_core" | "swiss_bold" | "retro_terminal"
    neon_captions: bool = False
    mono_headlines: bool = False
    uppercase_headlines: bool = False
    stroke_headlines: bool = False
    caption_style: str = "default"  # "default" | "beast_pop" | "cozy_core" | "swiss_bold" | "retro_terminal"
    overshoot_strength: float = 0.8


STYLE_PRESETS: dict[str, StylePresetSpec] = {
    "forged_copper": StylePresetSpec(
        name="forged_copper",
        default_theme="dark_glass",
        default_accent="copper",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=280,
        music_gain_scale=1.02,
        sfx_style="forged",
        bg_pattern="forged_copper",
        transition="crossfade",
        ken_burns_zoom=0.06,
        beat_pulse_sec=2.4,
        palette_name="forged_copper",
        music_style="forged_warm",
        card_style="forged_copper",
    ),
    "cyber_blueprint": StylePresetSpec(
        name="cyber_blueprint",
        default_theme="dark_glass",
        default_accent="cyan",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=270,
        music_gain_scale=0.92,
        sfx_style="tick",
        bg_pattern="cyber_blueprint",
        transition="wipe_left",
        ken_burns_zoom=0.055,
        palette_name="cyber_blueprint",
        music_style="cyber_pulse",
        card_style="cyber_blueprint",
    ),
    "neon_kinetic": StylePresetSpec(
        name="neon_kinetic",
        default_theme="dark_glass",
        default_accent="cyan",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=260,
        music_gain_scale=1.08,
        sfx_style="pop",
        bg_pattern="neon_kinetic",
        transition="snap",
        ken_burns_zoom=0.075,
        kinetic_captions=True,
        beat_pulse_sec=1.6,
        palette_name="neon_kinetic",
        music_style="neon_bass",
        card_style="neon_kinetic",
        neon_captions=True,
    ),
    "noir_cinema": StylePresetSpec(
        name="noir_cinema",
        default_theme="dark_glass",
        default_accent="gold",
        default_pace="calm",
        default_music=True,
        pre_cta_pause_ms=330,
        music_gain_scale=0.94,
        sfx_style="chime",
        bg_pattern="noir_cinema",
        transition="crossfade",
        ken_burns_zoom=0.048,
        serif_headlines=True,
        palette_name="noir_cinema",
        music_style="noir_pad",
        card_style="noir_cinema",
    ),
    "beast_pop": StylePresetSpec(
        name="beast_pop",
        default_theme="dark_glass",
        default_accent="yellow",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=260,
        music_gain_scale=1.10,
        sfx_style="beast",
        bg_pattern="beast_pop",
        transition="snap",
        ken_burns_zoom=0.078,
        kinetic_captions=True,
        beat_pulse_sec=1.35,
        palette_name="beast_pop",
        music_style="beast_upbeat",
        card_style="beast_pop",
        uppercase_headlines=True,
        stroke_headlines=True,
        caption_style="beast_pop",
        overshoot_strength=1.55,
    ),
    "cozy_core": StylePresetSpec(
        name="cozy_core",
        default_theme="warm_paper",
        default_accent="warm_terracotta",
        default_pace="calm",
        default_music=True,
        pre_cta_pause_ms=320,
        music_gain_scale=0.98,
        sfx_style="cozy",
        bg_pattern="cozy_core",
        transition="crossfade",
        ken_burns_zoom=0.042,
        serif_headlines=True,
        palette_name="cozy_core",
        music_style="cozy_lofi",
        card_style="cozy_core",
        caption_style="cozy_core",
    ),
    "swiss_bold": StylePresetSpec(
        name="swiss_bold",
        default_theme="warm_paper",
        default_accent="orange",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=270,
        music_gain_scale=0.96,
        sfx_style="swiss",
        bg_pattern="swiss_bold",
        transition="wipe_left",
        ken_burns_zoom=0.048,
        palette_name="swiss_bold",
        music_style="swiss_editorial",
        card_style="swiss_bold",
        uppercase_headlines=True,
        caption_style="swiss_bold",
    ),
    "retro_terminal": StylePresetSpec(
        name="retro_terminal",
        default_theme="dark_glass",
        default_accent="phosphor_amber",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=270,
        music_gain_scale=0.98,
        sfx_style="retro_8bit",
        bg_pattern="retro_terminal",
        transition="snap",
        ken_burns_zoom=0.05,
        palette_name="retro_terminal",
        music_style="retro_8bit",
        card_style="retro_terminal",
        mono_headlines=True,
        caption_style="retro_terminal",
    ),
    "kinetic_word_pop": StylePresetSpec(
        name="kinetic_word_pop",
        default_theme="dark_glass",
        default_accent="cyan",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=280,
        music_gain_scale=0.95,
        sfx_style="pop",
        bg_pattern="default",
        transition="crossfade",
        ken_burns_zoom=0.065,
        kinetic_captions=True,
        beat_pulse_sec=2.2,
    ),
    "before_shock_doc": StylePresetSpec(
        name="before_shock_doc",
        default_theme="warm_paper",
        default_accent="terracotta",
        default_pace="normal",
        default_music=True,
        pre_cta_pause_ms=340,
        music_gain_scale=0.84,
        sfx_style="click",
        bg_pattern="default",
        transition="crossfade",
        ken_burns_zoom=0.072,
    ),
    "blueprint_checklist": StylePresetSpec(
        name="blueprint_checklist",
        default_theme="warm_paper",
        default_accent="slate",
        default_pace="brisk",
        default_music=False,
        pre_cta_pause_ms=260,
        music_gain_scale=0.78,
        sfx_style="tick",
        bg_pattern="blueprint",
        transition="crossfade",
        ken_burns_zoom=0.06,
        endowed_progress=True,
    ),
    "editorial_brief": StylePresetSpec(
        name="editorial_brief",
        default_theme="warm_paper",
        default_accent="indigo",
        default_pace="calm",
        default_music=False,
        pre_cta_pause_ms=320,
        music_gain_scale=0.76,
        sfx_style="chime",
        bg_pattern="editorial",
        transition="wipe_left",
        ken_burns_zoom=0.045,
        serif_headlines=True,
    ),
    "contrast_flip": StylePresetSpec(
        name="contrast_flip",
        default_theme="dark_glass",
        default_accent="coral",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=300,
        music_gain_scale=1.02,
        sfx_style="whoosh",
        bg_pattern="default",
        transition="snap",
        ken_burns_zoom=0.065,
        polarity_flip=True,
        friction_accent="coral",
        resolve_accent="emerald",
    ),
    "victory_wipe": StylePresetSpec(
        name="victory_wipe",
        default_theme="dark_glass",
        default_accent="emerald",
        default_pace="brisk",
        default_music=True,
        pre_cta_pause_ms=250,
        music_gain_scale=1.10,
        sfx_style="victory",
        bg_pattern="default",
        transition="crossfade",
        ken_burns_zoom=0.04,
        abrupt_end=True,
        upbeat_bed=True,
    ),
}

DEFAULT_PRESET_SPEC = StylePresetSpec(
    name="default",
    default_theme="dark_glass",
    default_accent="cyan",
    default_pace="normal",
    default_music=True,
    pre_cta_pause_ms=300,
    music_gain_scale=1.0,
    sfx_style="subtle",
    bg_pattern="default",
    transition="crossfade",
    ken_burns_zoom=0.06,
)


def get_style_preset(name: str | None) -> StylePresetSpec:
    if not name:
        return DEFAULT_PRESET_SPEC
    return STYLE_PRESETS.get(name, DEFAULT_PRESET_SPEC)


@dataclass(frozen=True)
class ThemePalette:
    name: str
    is_dark: bool
    bg: RGB
    surface: RGBA
    surface_strong: RGBA
    border_subtle: RGBA
    text_primary: RGB
    text_secondary: RGB
    text_muted: RGB
    headline_family: str
    caption_bg: RGBA
    caption_text: RGB
    caption_muted: RGB
    bar_track: RGBA
    bar_done: RGBA
    grid_line: RGBA
    grid_dot: RGBA
    glow_alpha_1: float
    glow_alpha_2: float


DARK_GLASS = ThemePalette(
    name="dark_glass",
    is_dark=True,
    bg=(7, 9, 15),
    surface=(17, 22, 36, 232),
    surface_strong=(22, 30, 48, 242),
    border_subtle=(255, 255, 255, 32),
    text_primary=(248, 250, 252),
    text_secondary=(203, 213, 225),
    text_muted=(148, 163, 184),
    headline_family="sans",
    caption_bg=(8, 12, 22, 230),
    caption_text=(248, 250, 252),
    caption_muted=(190, 204, 222),
    bar_track=(255, 255, 255, 42),
    bar_done=(248, 250, 252, 220),
    grid_line=(255, 255, 255, 12),
    grid_dot=(255, 255, 255, 28),
    glow_alpha_1=0.27,
    glow_alpha_2=0.21,
)

WARM_PAPER = ThemePalette(
    name="warm_paper",
    is_dark=False,
    bg=(246, 241, 232),
    surface=(255, 253, 248, 246),
    surface_strong=(255, 250, 240, 252),
    border_subtle=(196, 186, 172, 210),
    text_primary=(28, 25, 23),
    text_secondary=(78, 72, 66),
    text_muted=(124, 116, 106),
    headline_family="serif",
    caption_bg=(26, 23, 20, 234),
    caption_text=(250, 247, 242),
    caption_muted=(206, 198, 188),
    bar_track=(28, 25, 23, 34),
    bar_done=(28, 25, 23, 190),
    grid_line=(120, 108, 92, 13),
    grid_dot=(120, 108, 92, 28),
    glow_alpha_1=0.14,
    glow_alpha_2=0.11,
)


FORGED_COPPER_PALETTE = ThemePalette(
    name="forged_copper",
    is_dark=True,
    bg=(8, 9, 13),
    surface=(18, 16, 20, 236),
    surface_strong=(26, 22, 26, 244),
    border_subtle=(212, 126, 62, 145),
    text_primary=(234, 238, 245),
    text_secondary=(214, 204, 194),
    text_muted=(166, 150, 136),
    headline_family="sans",
    caption_bg=(11, 10, 14, 236),
    caption_text=(244, 240, 235),
    caption_muted=(194, 180, 166),
    bar_track=(255, 224, 180, 40),
    bar_done=(246, 196, 83, 228),
    grid_line=(238, 155, 78, 11),
    grid_dot=(246, 196, 83, 28),
    glow_alpha_1=0.31,
    glow_alpha_2=0.23,
)

CYBER_BLUEPRINT_PALETTE = ThemePalette(
    name="cyber_blueprint",
    is_dark=True,
    bg=(6, 11, 20),
    surface=(10, 21, 38, 236),
    surface_strong=(14, 29, 52, 244),
    border_subtle=(56, 189, 248, 128),
    text_primary=(240, 248, 255),
    text_secondary=(188, 218, 240),
    text_muted=(125, 168, 204),
    headline_family="sans",
    caption_bg=(7, 15, 28, 236),
    caption_text=(240, 248, 255),
    caption_muted=(168, 206, 232),
    bar_track=(56, 189, 248, 42),
    bar_done=(56, 189, 248, 230),
    grid_line=(34, 211, 238, 18),
    grid_dot=(34, 211, 238, 52),
    glow_alpha_1=0.25,
    glow_alpha_2=0.19,
)

NEON_KINETIC_PALETTE = ThemePalette(
    name="neon_kinetic",
    is_dark=True,
    bg=(5, 6, 10),
    surface=(12, 15, 24, 240),
    surface_strong=(17, 22, 36, 246),
    border_subtle=(255, 255, 255, 48),
    text_primary=(255, 255, 255),
    text_secondary=(218, 226, 240),
    text_muted=(154, 168, 192),
    headline_family="sans",
    caption_bg=(8, 10, 16, 240),
    caption_text=(255, 255, 255),
    caption_muted=(186, 198, 220),
    bar_track=(255, 255, 255, 46),
    bar_done=(0, 235, 255, 240),
    grid_line=(255, 255, 255, 10),
    grid_dot=(0, 235, 255, 34),
    glow_alpha_1=0.34,
    glow_alpha_2=0.26,
)

NOIR_CINEMA_PALETTE = ThemePalette(
    name="noir_cinema",
    is_dark=True,
    bg=(11, 13, 18),
    surface=(19, 21, 28, 236),
    surface_strong=(25, 27, 36, 244),
    border_subtle=(214, 174, 96, 126),
    text_primary=(245, 239, 228),
    text_secondary=(210, 202, 188),
    text_muted=(158, 150, 138),
    headline_family="serif",
    caption_bg=(13, 15, 20, 236),
    caption_text=(245, 239, 228),
    caption_muted=(194, 186, 172),
    bar_track=(245, 239, 228, 36),
    bar_done=(214, 174, 96, 225),
    grid_line=(214, 174, 96, 10),
    grid_dot=(214, 174, 96, 24),
    glow_alpha_1=0.22,
    glow_alpha_2=0.16,
)

BEAST_POP_PALETTE = ThemePalette(
    name="beast_pop",
    is_dark=True,
    bg=(14, 72, 232),
    surface=(11, 28, 86, 246),
    surface_strong=(15, 36, 106, 252),
    border_subtle=(8, 12, 26, 255),
    text_primary=(255, 255, 255),
    text_secondary=(226, 238, 255),
    text_muted=(188, 216, 255),
    headline_family="sans",
    caption_bg=(8, 12, 26, 224),
    caption_text=(255, 255, 255),
    caption_muted=(242, 246, 255),
    bar_track=(8, 18, 54, 175),
    bar_done=(255, 255, 255, 248),
    grid_line=(255, 255, 255, 18),
    grid_dot=(255, 230, 0, 56),
    glow_alpha_1=0.34,
    glow_alpha_2=0.26,
)

COZY_CORE_PALETTE = ThemePalette(
    name="cozy_core",
    is_dark=False,
    bg=(247, 239, 226),
    surface=(255, 252, 246, 252),
    surface_strong=(255, 249, 238, 255),
    border_subtle=(214, 192, 165, 225),
    text_primary=(56, 41, 30),
    text_secondary=(110, 88, 70),
    text_muted=(148, 122, 98),
    headline_family="serif",
    caption_bg=(255, 250, 242, 244),
    caption_text=(56, 41, 30),
    caption_muted=(136, 112, 92),
    bar_track=(186, 158, 128, 92),
    bar_done=(122, 158, 126, 235),
    grid_line=(192, 156, 118, 14),
    grid_dot=(192, 133, 82, 32),
    glow_alpha_1=0.18,
    glow_alpha_2=0.15,
)

SWISS_BOLD_PALETTE = ThemePalette(
    name="swiss_bold",
    is_dark=False,
    bg=(245, 243, 238),
    surface=(255, 255, 253, 254),
    surface_strong=(255, 255, 253, 255),
    border_subtle=(20, 20, 22, 240),
    text_primary=(16, 16, 18),
    text_secondary=(64, 64, 68),
    text_muted=(108, 106, 102),
    headline_family="sans",
    caption_bg=(16, 16, 18, 248),
    caption_text=(255, 255, 253),
    caption_muted=(194, 192, 188),
    bar_track=(20, 20, 22, 42),
    bar_done=(20, 20, 22, 242),
    grid_line=(20, 20, 22, 20),
    grid_dot=(255, 77, 28, 60),
    glow_alpha_1=0.0,
    glow_alpha_2=0.0,
)

RETRO_TERMINAL_PALETTE = ThemePalette(
    name="retro_terminal",
    is_dark=True,
    bg=(5, 12, 7),
    surface=(7, 20, 11, 240),
    surface_strong=(10, 28, 15, 248),
    border_subtle=(51, 255, 119, 175),
    text_primary=(184, 255, 204),
    text_secondary=(118, 228, 152),
    text_muted=(76, 178, 108),
    headline_family="mono",
    caption_bg=(4, 12, 6, 246),
    caption_text=(51, 255, 119),
    caption_muted=(86, 176, 114),
    bar_track=(51, 255, 119, 44),
    bar_done=(51, 255, 119, 232),
    grid_line=(51, 255, 119, 14),
    grid_dot=(255, 176, 0, 42),
    glow_alpha_1=0.20,
    glow_alpha_2=0.14,
)

PRESET_PALETTES: dict[str, ThemePalette] = {
    "forged_copper": FORGED_COPPER_PALETTE,
    "cyber_blueprint": CYBER_BLUEPRINT_PALETTE,
    "neon_kinetic": NEON_KINETIC_PALETTE,
    "noir_cinema": NOIR_CINEMA_PALETTE,
    "beast_pop": BEAST_POP_PALETTE,
    "cozy_core": COZY_CORE_PALETTE,
    "swiss_bold": SWISS_BOLD_PALETTE,
    "retro_terminal": RETRO_TERMINAL_PALETTE,
}


def get_theme(name: str, preset: StylePresetSpec | None = None) -> ThemePalette:
    if preset is not None and preset.palette_name and preset.palette_name in PRESET_PALETTES:
        if name == preset.default_theme:
            return PRESET_PALETTES[preset.palette_name]
    if name == "warm_paper":
        return WARM_PAPER
    if preset is not None and preset.palette_name and preset.palette_name in PRESET_PALETTES:
        return PRESET_PALETTES[preset.palette_name]
    return DARK_GLASS


def resolve_accent(theme: ThemePalette, accent_name: str | None) -> tuple[RGB, RGB]:
    table = ACCENTS_DARK if theme.is_dark else ACCENTS_WARM
    default_key = "cyan" if theme.is_dark else "terracotta"
    if not accent_name:
        return table[default_key]
    return table.get(accent_name.lower(), table[default_key])


def contrast_on(rgb: RGB) -> RGBA:
    """Choose high-contrast dark or white foreground ink on top of an accent fill."""
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (10, 13, 20, 255) if lum > 142 else (255, 255, 255, 255)


# ---------------------------------------------------------------------------
# Resolution-independent scaler & font helpers with auto-wrap / auto-shrink
# ---------------------------------------------------------------------------
class Scaler:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.scale = width / float(BASE_W)

    def px(self, v: float) -> int:
        return int(round(v * self.scale))

    def sz(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))

    def font_px(self, v: float) -> int:
        return max(11, int(round(v * self.scale)))


_FONT_CACHE: dict[tuple[str, int, str], ImageFont.FreeTypeFont] = {}


def get_font(family: str, size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    size = max(10, int(size))
    key = (family, size, weight)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    path = FONT_SF
    if family == "mono" and Path(FONT_MONO).exists():
        path = FONT_MONO
    elif family == "serif" and Path(FONT_SERIF).exists():
        path = FONT_SERIF
    elif not Path(FONT_SF).exists() and Path(FONT_AVENIR).exists():
        path = FONT_AVENIR

    try:
        f = ImageFont.truetype(path, size)
        try:
            f.set_variation_by_name(weight)
        except Exception:
            # Map common synonyms if variation name differs slightly
            fallback_map = {
                "Black": "Heavy",
                "DemiBold": "Semibold",
                "SemiBold": "Semibold",
            }
            alt = fallback_map.get(weight)
            if alt:
                try:
                    f.set_variation_by_name(alt)
                except Exception:
                    pass
    except Exception:
        f = ImageFont.load_default()

    _FONT_CACHE[key] = f
    return f


def text_size(font: ImageFont.FreeTypeFont, text: str) -> tuple[int, int]:
    if not text:
        return 0, 0
    bbox = font.getbbox(text)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def fit_font(
    family: str,
    max_size: int,
    weight: str,
    text: str,
    max_width: int,
    min_size: int = 12,
) -> ImageFont.FreeTypeFont:
    """Auto-shrink font until single-line text fits comfortably inside max_width."""
    sz = max(min_size, int(max_size))
    while sz > min_size:
        f = get_font(family, sz, weight)
        w, _ = text_size(f, text)
        if w <= max_width:
            return f
        sz -= 2
    return get_font(family, min_size, weight)


def wrap_text(font: ImageFont.FreeTypeFont, text: str, max_width: int) -> list[str]:
    """Word-wrap text cleanly to max_width without splitting short words unnecessarily."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if text_size(font, cand)[0] <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def fit_wrapped_text(
    family: str,
    max_size: int,
    weight: str,
    text: str,
    max_width: int,
    max_lines: int = 2,
    min_size: int = 14,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    """
    Auto-wrap AND auto-shrink text so it never exceeds max_width or max_lines.
    Guaranteed zero horizontal or vertical clipping.
    """
    sz = max(min_size, int(max_size))
    best_font = get_font(family, min_size, weight)
    best_lines = wrap_text(best_font, text, max_width)
    while sz >= min_size:
        f = get_font(family, sz, weight)
        lines = wrap_text(f, text, max_width)
        widest = max((text_size(f, ln)[0] for ln in lines), default=0)
        if len(lines) <= max_lines and widest <= max_width:
            return f, lines
        best_font, best_lines = f, lines
        sz -= 2

    # Final defensive clamp if an ultra-long string hit min_size
    if len(best_lines) > max_lines:
        kept = best_lines[:max_lines]
        last = kept[-1]
        while last and text_size(best_font, last + "…")[0] > max_width:
            last = last[:-1].rstrip()
        kept[-1] = (last + "…") if last else "…"
        best_lines = kept
    return best_font, best_lines


# ---------------------------------------------------------------------------
# Easing & compositing helpers
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float, s: float = 0.85) -> float:
    t = clamp(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def safe_composite(canvas: Image.Image, src: Image.Image, x: int, y: int) -> None:
    sw, sh = src.size
    cw, ch = canvas.size
    sx0 = max(0, -x)
    sy0 = max(0, -y)
    dx0 = max(0, x)
    dy0 = max(0, y)
    w = min(sw - sx0, cw - dx0)
    h = min(sh - sy0, ch - dy0)
    if w <= 0 or h <= 0:
        return
    if sx0 == 0 and sy0 == 0 and w == sw and h == sh:
        canvas.alpha_composite(src, (dx0, dy0))
    else:
        crop = src.crop((sx0, sy0, sx0 + w, sy0 + h))
        canvas.alpha_composite(crop, (dx0, dy0))


_BLOOM_CACHE: dict[tuple[int, int, RGB], Image.Image] = {}


def _get_card_bloom(width: int, height: int, color: RGB) -> Image.Image:
    """Pre-computed soft rectangular radial glow bloom behind revealing glass cards."""
    key = (width, height, color)
    cached = _BLOOM_CACHE.get(key)
    if cached is not None:
        return cached
    pad = max(18, min(width, height) // 4)
    bw, bh = width + pad * 2, height + pad * 2
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    nx = (xx - bw / 2.0) / max(1.0, bw / 2.0)
    ny = (yy - bh / 2.0) / max(1.0, bh / 2.0)
    dist2 = nx * nx + ny * ny
    falloff = np.exp(-dist2 * 2.4) * np.clip(1.0 - dist2, 0.0, 1.0)
    rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = np.clip(falloff * 78.0, 0, 255).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA")
    if len(_BLOOM_CACHE) > 48:
        _BLOOM_CACHE.clear()
    _BLOOM_CACHE[key] = out
    return out


def composite_animated(
    canvas: Image.Image,
    layer: Image.Image,
    dest_x: int,
    dest_y: int,
    prog: float,
    slide_y: int = 28,
    scale_from: float = 0.95,
    overshoot: bool = False,
    bloom_color: RGB | None = None,
    overshoot_s: float = 0.8,
) -> None:
    if prog <= 0.001:
        return
    if prog >= 1.0:
        safe_composite(canvas, layer, dest_x, dest_y)
        return
    e = ease_out_cubic(prog)
    alpha = clamp(prog * 1.45) if overshoot else clamp(e * 1.18)
    dy = int(round(dest_y + (1.0 - e) * slide_y))
    sc_e = ease_out_back(prog, s=overshoot_s) if overshoot else e
    sc = scale_from + (1.0 - scale_from) * sc_e

    # Subtle accent glow bloom peaking smoothly mid-reveal and fading as card settles
    if bloom_color is not None and 0.04 < prog < 0.98:
        bloom_strength = math.sin(prog * math.pi) ** 1.2
        if bloom_strength > 0.05:
            bloom = _get_card_bloom(layer.width, layer.height, bloom_color)
            barr = np.array(bloom, copy=True)
            barr[..., 3] = (barr[..., 3].astype(np.float32) * bloom_strength).astype(np.uint8)
            bx = dest_x - (bloom.width - layer.width) // 2
            by = dy - (bloom.height - layer.height) // 2
            safe_composite(canvas, Image.fromarray(barr, "RGBA"), bx, by)

    if abs(sc - 1.0) > 0.004:
        nw = max(1, int(round(layer.width * sc)))
        nh = max(1, int(round(layer.height * sc)))
        img = layer.resize((nw, nh), Image.Resampling.BILINEAR)
        dx = dest_x + (layer.width - nw) // 2
        dy = dy + (layer.height - nh) // 2
    else:
        img = layer
        dx = dest_x

    if alpha < 0.995:
        arr = np.array(img, copy=True)
        arr[..., 3] = (arr[..., 3].astype(np.float32) * alpha).astype(np.uint8)
        img = Image.fromarray(arr, "RGBA")
    safe_composite(canvas, img, dx, dy)


# ---------------------------------------------------------------------------
# Background base canvases, textures (grid, grain, halftone, linen), & overlays
# ---------------------------------------------------------------------------
def build_background_base(
    sc: Scaler,
    theme: ThemePalette,
    preset: StylePresetSpec | None = None,
) -> Image.Image | None:
    """
    Pre-computed static full-frame background base for non-flat worlds (copied per frame, zero numpy loop cost):
    - `beast_pop`: vivid royal-cobalt / electric-sunburst radial gradient with radiating comic burst rays
    - `cozy_core`: sunlit golden-hour oat-cream linen wash (`#F7EFE2` with warm diagonal sunlight gradient)
    - `retro_terminal`: deep CRT phosphor-black (`#050C07`) with subtle center phosphor luminescence
    """
    if preset is None:
        return None
    w, h = sc.w, sc.h
    pat = preset.bg_pattern

    if pat == "beast_pop":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.50, h * 0.41
        dx = xx - cx
        dy = yy - cy
        dist = np.sqrt((dx / max(1.0, w * 0.65)) ** 2 + (dy / max(1.0, h * 0.58)) ** 2)
        rad_t = np.clip(dist, 0.0, 1.35) / 1.35
        # Vivid electric-azure center (#1E82FF) -> royal cobalt (#0D47E8) -> deep sapphire edge (#082486)
        r = np.interp(rad_t, [0.0, 0.45, 1.0], [34.0, 14.0, 7.0])
        g = np.interp(rad_t, [0.0, 0.45, 1.0], [142.0, 76.0, 34.0])
        b = np.interp(rad_t, [0.0, 0.45, 1.0], [255.0, 236.0, 142.0])

        # Comic sunburst rays radiating from center (20 alternating bright rays, stronger mid-canvas)
        angles = np.arctan2(dy, dx)
        ray_wave = 0.5 + 0.5 * np.cos(angles * 20.0)
        ray_mask = (ray_wave > 0.55).astype(np.float32) * (1.0 - np.clip(rad_t * 0.65, 0.0, 0.65))
        # Soften ray transitions slightly
        ray_smooth = np.clip((ray_wave - 0.48) / 0.16, 0.0, 1.0) * (1.0 - np.clip(rad_t * 0.55, 0.0, 0.55))
        r = np.clip(r + ray_smooth * 24.0 + ray_mask * 8.0, 0, 255)
        g = np.clip(g + ray_smooth * 46.0 + ray_mask * 12.0, 0, 255)
        b = np.clip(b + ray_smooth * 28.0, 0, 255)

        # Subtle warm electric-sunburst golden glow near top-center behind hero
        sun_dist2 = ((xx - cx) / max(1.0, w * 0.52)) ** 2 + ((yy - h * 0.24) / max(1.0, h * 0.26)) ** 2
        sun_glow = np.exp(-sun_dist2 * 2.2) * 0.22
        r = np.clip(r + sun_glow * 255.0, 0, 255)
        g = np.clip(g + sun_glow * 212.0, 0, 255)
        b = np.clip(b + sun_glow * 30.0, 0, 255)

        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = r.astype(np.uint8)
        rgba[..., 1] = g.astype(np.uint8)
        rgba[..., 2] = b.astype(np.uint8)
        rgba[..., 3] = 255
        return Image.fromarray(rgba, "RGBA")

    if pat == "cozy_core":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Warm sunlit oat-cream linen (#FBF4E7 top-left -> #F7EFE2 center -> #EEDFC8 warm toasted edge)
        diag = np.clip((xx / max(1.0, float(w)) * 0.45 + yy / max(1.0, float(h)) * 0.55), 0.0, 1.0)
        r = np.interp(diag, [0.0, 0.5, 1.0], [252.0, 247.0, 238.0])
        g = np.interp(diag, [0.0, 0.5, 1.0], [245.0, 239.0, 224.0])
        b = np.interp(diag, [0.0, 0.5, 1.0], [232.0, 226.0, 204.0])
        # Soft sunlit window bloom from upper-left
        sun2 = ((xx - w * 0.18) / max(1.0, w * 0.72)) ** 2 + ((yy - h * 0.14) / max(1.0, h * 0.42)) ** 2
        warmth = np.exp(-sun2 * 1.7)
        r = np.clip(r + warmth * 8.0, 0, 255)
        g = np.clip(g + warmth * 5.0, 0, 255)
        b = np.clip(b - warmth * 4.0, 0, 255)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = r.astype(np.uint8)
        rgba[..., 1] = g.astype(np.uint8)
        rgba[..., 2] = b.astype(np.uint8)
        rgba[..., 3] = 255
        return Image.fromarray(rgba, "RGBA")

    if pat == "retro_terminal":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.62)
        ny = (yy - h * 0.45) / max(1.0, h * 0.58)
        glow = np.exp(-(nx * nx + ny * ny) * 1.45)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(4.0 + glow * 6.0, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(10.0 + glow * 22.0, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(6.0 + glow * 11.0, 0, 255).astype(np.uint8)
        rgba[..., 3] = 255
        return Image.fromarray(rgba, "RGBA")

    return None


def build_background_texture(
    sc: Scaler,
    theme: ThemePalette,
    preset: StylePresetSpec | None = None,
) -> Image.Image:
    pad = sc.sz(144)
    gw, gh = sc.w + pad * 2, sc.h + pad * 2
    img = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    step = sc.sz(72)
    pattern = preset.bg_pattern if preset else "default"

    if pattern == "beast_pop":
        # Comic pop-art staggered halftone dots (bright cyan-white & electric yellow micro-dots)
        h_step = max(18, sc.sz(40))
        rad_sm = max(2, sc.sz(3))
        rad_md = max(2, sc.sz(4))
        for row_i, y in enumerate(range(0, gh, h_step)):
            x_off = (h_step // 2) if (row_i % 2 == 1) else 0
            for col_i, x in enumerate(range(x_off, gw, h_step)):
                if (row_i + col_i) % 5 == 0:
                    d.ellipse([x - rad_md, y - rad_md, x + rad_md, y + rad_md], fill=(255, 230, 0, 44))
                else:
                    d.ellipse([x - rad_sm, y - rad_sm, x + rad_sm, y + rad_sm], fill=(255, 255, 255, 30))
        return img

    if pattern == "cozy_core":
        # Subtle warm woven oat-linen crosshatch texture + organic warm paper grain (zero cold gray!)
        weave = max(6, sc.sz(12))
        for x in range(0, gw, weave):
            d.line([(x, 0), (x, gh)], fill=(198, 168, 134, 14), width=1)
        for y in range(0, gh, weave):
            d.line([(0, y), (gw, y)], fill=(186, 152, 118, 13), width=1)
        rng = np.random.default_rng(43)
        noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        grain[..., 0] = 186
        grain[..., 1] = 148
        grain[..., 2] = 110
        grain[..., 3] = noise * 8
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if pattern == "swiss_bold":
        # Crisp warm-white gallery paper grain + subtle Swiss vertical column grid hairlines
        col_step = max(48, sc.sz(180))
        for x in range(pad + sc.px(72), gw, col_step):
            d.line([(x, 0), (x, gh)], fill=(20, 20, 22, 14), width=1)
        rng = np.random.default_rng(51)
        noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        grain[..., 0] = 140
        grain[..., 1] = 132
        grain[..., 2] = 120
        grain[..., 3] = noise * 6
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if pattern == "retro_terminal":
        # Faint CRT phosphor matrix ticks (clean, letting scanlines + monospace text star)
        for x in range(0, gw, step):
            for y in range(0, gh, step):
                d.rectangle([x, y, x + 1, y + 1], fill=(51, 255, 119, 34))
        return img

    if pattern == "forged_copper":
        # Brushed charcoal-obsidian micro-texture + subtle warm copper-gold architectural dots
        for x in range(0, gw, step):
            d.line([(x, 0), (x, gh)], fill=(238, 155, 78, 9), width=1)
        for y in range(0, gh, step):
            d.line([(0, y), (gw, y)], fill=(246, 196, 83, 10), width=1)
        for x in range(0, gw, step * 2):
            for y in range(0, gh, step * 2):
                d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(246, 196, 83, 36))
        rng = np.random.default_rng(29)
        streak = rng.integers(0, 2, size=(gh, 1), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        grain[..., 0] = 228
        grain[..., 1] = 192
        grain[..., 2] = 152
        grain[..., 3] = streak * 4
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if pattern == "cyber_blueprint":
        # Midnight-navy precision drafting grid: fine cyan minor lines + major lines + crosshair ticks
        minor_col = (34, 211, 238, 18)
        major_col = (56, 189, 248, 40)
        tick_cyan = (34, 211, 238, 96)
        tick_gold = (246, 196, 83, 92)
        half = max(12, step // 2)
        for idx, x in enumerate(range(0, gw, half)):
            col = major_col if idx % 4 == 0 else minor_col
            d.line([(x, 0), (x, gh)], fill=col, width=1)
        for idx, y in enumerate(range(0, gh, half)):
            col = major_col if idx % 4 == 0 else minor_col
            d.line([(0, y), (gw, y)], fill=col, width=1)
        major_step = half * 4
        tlen = max(4, sc.sz(8))
        for ix, x in enumerate(range(0, gw, major_step)):
            for iy, y in enumerate(range(0, gh, major_step)):
                tcol = tick_gold if ((ix + iy) % 3 == 0) else tick_cyan
                d.line([(x - tlen, y), (x + tlen, y)], fill=tcol, width=max(1, sc.sz(1)))
                d.line([(x, y - tlen), (x, y + tlen)], fill=tcol, width=max(1, sc.sz(1)))
        return img

    if pattern == "neon_kinetic":
        # Pitch-obsidian sleek energy dot matrix + crisp diagonal kinetic hairlines
        for x in range(0, gw, step):
            for y in range(0, gh, step):
                d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 255, 255, 24))
        diag_step = step * 3
        for off in range(-gh, gw + gh, diag_step):
            d.line([(off, 0), (off - gh // 3, gh)], fill=(0, 235, 255, 11), width=1)
        return img

    if pattern == "noir_cinema":
        # Refined charcoal-slate fine 35mm filmic grain (clean, zero grid clutter)
        rng = np.random.default_rng(37)
        noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        grain[..., 0] = 236
        grain[..., 1] = 224
        grain[..., 2] = 198
        grain[..., 3] = noise * 5
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if pattern == "blueprint":
        # Subtle architectural drafting grid (minor + major lines + corner ticks)
        minor_col = (100, 148, 206, 16) if theme.is_dark else (51, 92, 138, 18)
        major_col = (100, 148, 206, 30) if theme.is_dark else (51, 92, 138, 34)
        tick_col = (100, 148, 206, 52) if theme.is_dark else (51, 92, 138, 56)
        half = max(12, step // 2)
        for idx, x in enumerate(range(0, gw, half)):
            col = major_col if idx % 4 == 0 else minor_col
            d.line([(x, 0), (x, gh)], fill=col, width=1)
        for idx, y in enumerate(range(0, gh, half)):
            col = major_col if idx % 4 == 0 else minor_col
            d.line([(0, y), (gw, y)], fill=col, width=1)
        major_step = half * 4
        tlen = max(3, sc.sz(6))
        for x in range(0, gw, major_step):
            for y in range(0, gh, major_step):
                d.line([(x - tlen, y), (x + tlen, y)], fill=tick_col, width=1)
                d.line([(x, y - tlen), (x, y + tlen)], fill=tick_col, width=1)
        if not theme.is_dark:
            rng = np.random.default_rng(11)
            noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
            grain = np.zeros((gh, gw, 4), dtype=np.uint8)
            grain[..., 0] = 110
            grain[..., 1] = 115
            grain[..., 2] = 122
            grain[..., 3] = noise * 5
            img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if pattern == "editorial":
        # Clean magazine grain + subtle horizontal rule accents (zero busy grid clutter)
        rng = np.random.default_rng(19)
        noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        if theme.is_dark:
            grain[..., 0] = 220
            grain[..., 1] = 228
            grain[..., 2] = 240
            grain[..., 3] = noise * 4
        else:
            grain[..., 0] = 132
            grain[..., 1] = 118
            grain[..., 2] = 98
            grain[..., 3] = noise * 7
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
        return img

    if theme.is_dark:
        for x in range(0, gw, step):
            d.line([(x, 0), (x, gh)], fill=theme.grid_line, width=1)
        for y in range(0, gh, step):
            d.line([(0, y), (gw, y)], fill=theme.grid_line, width=1)
        for x in range(0, gw, step):
            for y in range(0, gh, step):
                d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=theme.grid_dot)
    else:
        # Subtle editorial stationery dot grid + gentle paper grain
        for x in range(0, gw, step):
            for y in range(0, gh, step):
                d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=theme.grid_dot)
        rng = np.random.default_rng(7)
        noise = rng.integers(0, 2, size=(gh, gw), dtype=np.uint8)
        grain = np.zeros((gh, gw, 4), dtype=np.uint8)
        grain[..., 0] = 130
        grain[..., 1] = 115
        grain[..., 2] = 95
        grain[..., 3] = noise * 7
        img.alpha_composite(Image.fromarray(grain, "RGBA"))
    return img


def make_glow_orb(diameter: int, color: RGB, peak_alpha: float) -> Image.Image:
    diameter = max(32, int(diameter))
    yy, xx = np.mgrid[0:diameter, 0:diameter].astype(np.float32)
    r = diameter / 2.0
    dist2 = ((xx - r) ** 2 + (yy - r) ** 2) / (r * r)
    falloff = np.exp(-dist2 * 3.4) * np.clip(1.0 - dist2, 0.0, 1.0)
    alpha = np.clip(falloff * peak_alpha * 255.0, 0, 255).astype(np.uint8)
    rgba = np.zeros((diameter, diameter, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


def build_atmosphere_overlay(
    sc: Scaler,
    theme: ThemePalette,
    preset: StylePresetSpec | None = None,
) -> Image.Image | None:
    """
    Pre-computed static atmospheric finish overlay (zero per-frame numpy cost):
    - `forged_copper`: subtle molten concentric forged-ring arcs + warm vignette edge framing
    - `noir_cinema`: rich radial cinematic vignette + fine brushed-gold vertical edge framing
    - `cyber_blueprint`: crisp schematic outer registration brackets at all 4 canvas corners
    """
    if preset is None:
        return None
    w, h = sc.w, sc.h

    if preset.bg_pattern == "noir_cinema":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.52)
        ny = (yy - h * 0.48) / max(1.0, h * 0.54)
        dist = np.sqrt(nx * nx + ny * ny)
        vig = np.clip((dist - 0.58) / 0.72, 0.0, 1.0) ** 1.65
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 3
        rgba[..., 1] = 4
        rgba[..., 2] = 6
        rgba[..., 3] = np.clip(vig * 150.0, 0, 255).astype(np.uint8)
        ov = Image.fromarray(rgba, "RGBA")
        d = ImageDraw.Draw(ov)
        # Fine editorial brushed-gold hairline framing border
        mx, my = sc.px(36), sc.px(44)
        d.rounded_rectangle(
            [mx, my, w - mx, h - my],
            radius=sc.sz(26),
            outline=(214, 174, 96, 46),
            width=max(1, sc.sz(1)),
        )
        return ov

    if preset.bg_pattern == "forged_copper":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.54)
        ny = (yy - h * 0.45) / max(1.0, h * 0.54)
        dist = np.sqrt(nx * nx + ny * ny)
        vig = np.clip((dist - 0.62) / 0.72, 0.0, 1.0) ** 1.5
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 4
        rgba[..., 1] = 4
        rgba[..., 2] = 6
        rgba[..., 3] = np.clip(vig * 128.0, 0, 255).astype(np.uint8)
        ov = Image.fromarray(rgba, "RGBA")
        # Subtle signature concentric Forged Copper Ring aura centered behind focal hero
        rings = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rings)
        cx, cy = w // 2, sc.px(660)
        for radius_u, col, width_u in (
            (410, (242, 166, 78, 36), 3),
            (436, (196, 102, 42, 26), 2),
            (540, (246, 196, 83, 18), 2),
        ):
            r = sc.sz(radius_u)
            rd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=max(1, sc.sz(width_u)))
        ov.alpha_composite(rings)
        return ov

    if preset.bg_pattern == "cyber_blueprint":
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        mx, my = sc.px(32), sc.px(42)
        arm = sc.sz(34)
        lw = max(2, sc.sz(3))
        cyan_col = (34, 211, 238, 145)
        gold_col = (246, 196, 83, 145)
        # Top-left & bottom-right in cyan, top-right & bottom-left in warm gold
        d.line([(mx, my + arm), (mx, my), (mx + arm, my)], fill=cyan_col, width=lw)
        d.line([(w - mx - arm, my), (w - mx, my), (w - mx, my + arm)], fill=gold_col, width=lw)
        d.line([(mx, h - my - arm), (mx, h - my), (mx + arm, h - my)], fill=gold_col, width=lw)
        d.line([(w - mx - arm, h - my), (w - mx, h - my), (w - mx, h - my - arm)], fill=cyan_col, width=lw)
        return ov

    if preset.bg_pattern == "beast_pop":
        # Crisp dark-cobalt corner vignette + punchy comic corner speed framing
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.55)
        ny = (yy - h * 0.46) / max(1.0, h * 0.55)
        dist = np.sqrt(nx * nx + ny * ny)
        vig = np.clip((dist - 0.68) / 0.68, 0.0, 1.0) ** 1.6
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 4
        rgba[..., 1] = 10
        rgba[..., 2] = 44
        rgba[..., 3] = np.clip(vig * 138.0, 0, 255).astype(np.uint8)
        ov = Image.fromarray(rgba, "RGBA")
        d = ImageDraw.Draw(ov)
        # Punchy electric-yellow comic corner flashes
        m = sc.px(26)
        arm = sc.sz(40)
        lw = max(3, sc.sz(5))
        for pts in (
            [(m, m + arm), (m, m), (m + arm, m)],
            [(w - m - arm, m), (w - m, m), (w - m, m + arm)],
            [(m, h - m - arm), (m, h - m), (m + arm, h - m)],
            [(w - m - arm, h - m), (w - m, h - m), (w - m, h - m - arm)],
        ):
            d.line(pts, fill=(8, 12, 26, 220), width=lw + sc.sz(4))
            d.line(pts, fill=(255, 230, 0, 235), width=lw)
        return ov

    if preset.bg_pattern == "cozy_core":
        # Soft golden-hour sunlit bokeh circles framing the edges (transparent oat-cream RGB so GaussianBlur never halos gray!)
        bokeh = Image.new("RGBA", (w, h), (247, 239, 226, 0))
        bd = ImageDraw.Draw(bokeh)
        circles = [
            (0.11, 0.13, 190, (250, 210, 142, 118)),  # sunlit honey top-left
            (0.88, 0.16, 155, (152, 188, 154, 98)),   # soft sage top-right
            (0.08, 0.44, 140, (236, 164, 132, 82)),   # warm terracotta blush mid-left
            (0.93, 0.48, 170, (248, 212, 154, 92)),   # golden honey mid-right
            (0.16, 0.84, 180, (148, 184, 150, 96)),   # soft sage bottom-left
            (0.84, 0.82, 200, (234, 158, 122, 92)),   # warm terracotta bottom-right
            (0.52, 0.08, 125, (255, 248, 230, 128)),  # bright sunlit cream top-center
            (0.76, 0.28, 74, (255, 246, 224, 112)),   # small sunlit bokeh sparkle
            (0.24, 0.26, 64, (248, 206, 140, 102)),   # small warm honey bokeh
            (0.72, 0.70, 84, (255, 248, 230, 108)),   # soft cream bokeh lower-right
            (0.26, 0.72, 70, (224, 136, 104, 70)),    # gentle terracotta glow lower-left
        ]
        for fx, fy, r_u, col in circles:
            cx, cy = int(w * fx), int(h * fy)
            r = sc.sz(r_u)
            bd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        bokeh = bokeh.filter(ImageFilter.GaussianBlur(radius=max(8, sc.sz(22))))
        # Add 4 delicate crisp sunlit lens-bokeh discs on top for warm depth
        rd = ImageDraw.Draw(bokeh)
        for fx, fy, r_u, col in (
            (0.14, 0.17, 54, (255, 249, 236, 108)),
            (0.86, 0.22, 42, (122, 158, 126, 58)),
            (0.12, 0.79, 48, (217, 119, 87, 52)),
            (0.88, 0.86, 58, (255, 249, 236, 100)),
        ):
            cx, cy = int(w * fx), int(h * fy)
            r = sc.sz(r_u)
            rd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        return bokeh

    if preset.bg_pattern == "swiss_bold":
        # Crisp Swiss modernist editorial poster frame: jet-black architectural rules + international-orange geometric block
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        mx = sc.px(44)
        # Bold international-orange top-edge architectural bar
        d.rectangle([0, 0, w, sc.sz(14)], fill=(255, 77, 28, 255))
        # Crisp top-left orange square geometric stamp + jet-black Swiss horizontal rules
        d.rectangle([mx, sc.px(148), w - mx, sc.px(148) + max(2, sc.sz(3))], fill=(18, 18, 20, 235))
        d.rectangle([mx, sc.px(148), mx + sc.sz(116), sc.px(148) + max(4, sc.sz(10))], fill=(255, 77, 28, 255))
        # Bottom Swiss poster rule + international-orange right anchor block
        by = sc.px(1714)
        d.rectangle([mx, by, w - mx, by + max(2, sc.sz(3))], fill=(18, 18, 20, 235))
        d.rectangle([w - mx - sc.sz(96), by - max(3, sc.sz(7)), w - mx, by + max(2, sc.sz(3))], fill=(255, 77, 28, 255))
        return ov

    if preset.bg_pattern == "retro_terminal":
        # Authentic CRT horizontal phosphor scanlines + curved CRT bezel vignette + glowing corner brackets
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.52)
        ny = (yy - h * 0.48) / max(1.0, h * 0.52)
        dist = np.sqrt(nx * nx + ny * ny)
        vig = np.clip((dist - 0.56) / 0.68, 0.0, 1.0) ** 1.75
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # Every 4th pixel row (scaled cleanly) gets a crisp CRT scanline darkening
        scan_period = max(3, sc.sz(4))
        scan_mask = ((np.arange(h) % scan_period) == 0).astype(np.float32)[:, None]
        dark_alpha = np.clip(vig * 165.0 + scan_mask * 54.0, 0, 225)
        rgba[..., 0] = 1
        rgba[..., 1] = 4
        rgba[..., 2] = 2
        rgba[..., 3] = dark_alpha.astype(np.uint8)
        ov = Image.fromarray(rgba, "RGBA")
        d = ImageDraw.Draw(ov)
        # Subtle glowing phosphor-green outer CRT terminal bezel + bracketed corners
        mx, my = sc.px(32), sc.px(40)
        d.rectangle([mx, my, w - mx, h - my], outline=(51, 255, 119, 54), width=max(1, sc.sz(2)))
        arm = sc.sz(36)
        lw = max(2, sc.sz(3))
        green_col = (51, 255, 119, 215)
        amber_col = (255, 176, 0, 215)
        d.line([(mx, my + arm), (mx, my), (mx + arm, my)], fill=green_col, width=lw)
        d.line([(w - mx - arm, my), (w - mx, my), (w - mx, my + arm)], fill=amber_col, width=lw)
        d.line([(mx, h - my - arm), (mx, h - my), (mx + arm, h - my)], fill=amber_col, width=lw)
        d.line([(w - mx - arm, h - my), (w - mx, h - my), (w - mx, h - my - arm)], fill=green_col, width=lw)
        return ov

    return None


# ---------------------------------------------------------------------------
# Supersampled vector icons (crisp at both 720p and 1080p)
# ---------------------------------------------------------------------------
_ICON_CACHE: dict[tuple[str, int, RGB], Image.Image] = {}


def make_icon(kind: str, size: int, color: RGB) -> Image.Image:
    size = max(16, int(size))
    key = (kind, size, color)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    s = size * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = (*color, 255)
    c_soft = (*color, 72)
    sw = max(5, s // 14)
    cx, cy = s // 2, s // 2
    r = int(s * 0.36)
    k = (kind or "spark").lower()

    if k in ("check", "done"):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        d.line(
            [(cx - int(r * 0.42), cy + 2), (cx - int(r * 0.08), cy + int(r * 0.34)), (cx + int(r * 0.46), cy - int(r * 0.30))],
            fill=c,
            width=sw + 2,
            joint="curve",
        )
    elif k in ("clock", "timer"):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        d.line([(cx, cy - int(r * 0.52)), (cx, cy), (cx + int(r * 0.42), cy + int(r * 0.22))], fill=c, width=sw + 1, joint="curve")
        d.ellipse([cx - sw // 2, cy - sw // 2, cx + sw // 2, cy + sw // 2], fill=c)
    elif k in ("bolt", "fast", "energy"):
        pts = [
            (cx + int(r * 0.12), cy - r),
            (cx - int(r * 0.62), cy + int(r * 0.08)),
            (cx - int(r * 0.04), cy + int(r * 0.08)),
            (cx - int(r * 0.18), cy + r),
            (cx + int(r * 0.62), cy - int(r * 0.12)),
            (cx + int(r * 0.04), cy - int(r * 0.12)),
        ]
        d.polygon(pts, fill=c_soft)
        d.line(pts + [pts[0]], fill=c, width=sw, joint="curve")
    elif k in ("shield", "safe"):
        pts = [
            (cx, cy - r - 4),
            (cx + r, cy - int(r * 0.55)),
            (cx + int(r * 0.85), cy + int(r * 0.35)),
            (cx, cy + r + 6),
            (cx - int(r * 0.85), cy + int(r * 0.35)),
            (cx - r, cy - int(r * 0.55)),
        ]
        d.polygon(pts, fill=c_soft)
        d.line(pts + [pts[0]], fill=c, width=sw, joint="curve")
        d.line(
            [(cx - int(r * 0.34), cy + 2), (cx - int(r * 0.06), cy + int(r * 0.30)), (cx + int(r * 0.40), cy - int(r * 0.24))],
            fill=c,
            width=sw + 1,
            joint="curve",
        )
    elif k in ("vault", "lock"):
        # Padlock / Secret-Safe Vault
        d.arc([cx - int(r * 0.46), cy - r, cx + int(r * 0.46), cy - int(r * 0.05)], 180, 360, fill=c, width=sw + 1)
        d.line([(cx - int(r * 0.46), cy - int(r * 0.52)), (cx - int(r * 0.46), cy - int(r * 0.10))], fill=c, width=sw + 1)
        d.line([(cx + int(r * 0.46), cy - int(r * 0.52)), (cx + int(r * 0.46), cy - int(r * 0.10))], fill=c, width=sw + 1)
        d.rounded_rectangle(
            [cx - int(r * 0.78), cy - int(r * 0.15), cx + int(r * 0.78), cy + int(r * 0.88)],
            radius=max(10, int(r * 0.26)),
            fill=c_soft,
            outline=c,
            width=sw,
        )
        kr = max(5, int(r * 0.16))
        d.ellipse([cx - kr, cy + int(r * 0.28) - kr, cx + kr, cy + int(r * 0.28) + kr], fill=c)
        d.line([(cx, cy + int(r * 0.34)), (cx, cy + int(r * 0.62))], fill=c, width=sw)
    elif k in ("chip", "cpu", "core"):
        # Minimalist CPU / Tiny Core icon with pins
        box = [cx - int(r * 0.80), cy - int(r * 0.80), cx + int(r * 0.80), cy + int(r * 0.80)]
        d.rounded_rectangle(box, radius=max(8, int(r * 0.24)), fill=c_soft, outline=c, width=sw)
        ir = int(r * 0.34)
        d.rounded_rectangle([cx - ir, cy - ir, cx + ir, cy + ir], radius=max(4, int(r * 0.10)), fill=c)
        for off in (-int(r * 0.48), 0, int(r * 0.48)):
            d.line([cx + off, cy - int(r * 1.08), cx + off, cy - int(r * 0.80)], fill=c, width=sw)
            d.line([cx + off, cy + int(r * 0.80), cx + off, cy + int(r * 1.08)], fill=c, width=sw)
            d.line([cx - int(r * 1.08), cy + off, cx - int(r * 0.80), cy + off], fill=c, width=sw)
            d.line([cx + int(r * 0.80), cy + off, cx + int(r * 1.08), cy + off], fill=c, width=sw)
    elif k in ("chat_stack", "chat", "bundle"):
        # Two stacked message bubbles coalescing
        rad_b = max(10, int(r * 0.28))
        b1 = [cx - r, cy - int(r * 0.85), cx + int(r * 0.55), cy + int(r * 0.05)]
        b2 = [cx - int(r * 0.45), cy - int(r * 0.15), cx + r, cy + int(r * 0.80)]
        d.rounded_rectangle(b1, radius=rad_b, fill=c_soft, outline=c, width=sw)
        d.rounded_rectangle(b2, radius=rad_b, fill=(17, 22, 36, 245), outline=c, width=sw)
        mid_b2 = (b2[1] + b2[3]) // 2
        pad_l = max(10, int(r * 0.30))
        d.line([(b2[0] + pad_l, mid_b2 - int(r * 0.14)), (b2[2] - pad_l, mid_b2 - int(r * 0.14))], fill=c, width=max(3, sw - 1))
        d.line([(b2[0] + pad_l, mid_b2 + int(r * 0.16)), (b2[2] - int(pad_l * 1.8), mid_b2 + int(r * 0.16))], fill=c, width=max(3, sw - 1))
    elif k in ("steer", "compass"):
        # Compass steering diamond inside ring
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        pts = [
            (cx + int(r * 0.48), cy - int(r * 0.48)),
            (cx + int(r * 0.14), cy + int(r * 0.18)),
            (cx - int(r * 0.48), cy + int(r * 0.48)),
            (cx - int(r * 0.14), cy - int(r * 0.18)),
        ]
        d.polygon(pts, fill=c)
    elif k in ("ping", "bell"):
        # Clean notification bell
        d.arc([cx - int(r * 0.64), cy - int(r * 0.82), cx + int(r * 0.64), cy + int(r * 0.44)], 180, 360, fill=c, width=sw)
        d.polygon(
            [
                (cx - int(r * 0.64), cy - int(r * 0.18)),
                (cx + int(r * 0.64), cy - int(r * 0.18)),
                (cx + int(r * 0.82), cy + int(r * 0.52)),
                (cx - int(r * 0.82), cy + int(r * 0.52)),
            ],
            fill=c_soft,
            outline=c,
        )
        d.line([(cx - int(r * 0.88), cy + int(r * 0.52)), (cx + int(r * 0.88), cy + int(r * 0.52))], fill=c, width=sw)
        d.ellipse([cx - int(r * 0.20), cy + int(r * 0.58), cx + int(r * 0.20), cy + int(r * 0.88)], fill=c)
    elif k in ("reel", "video", "play"):
        # Rounded vertical/widescreen media frame + play triangle
        d.rounded_rectangle(
            [cx - int(r * 0.92), cy - int(r * 0.72), cx + int(r * 0.92), cy + int(r * 0.72)],
            radius=max(10, int(r * 0.28)),
            fill=c_soft,
            outline=c,
            width=sw,
        )
        tri = [
            (cx - int(r * 0.24), cy - int(r * 0.34)),
            (cx + int(r * 0.42), cy),
            (cx - int(r * 0.24), cy + int(r * 0.34)),
        ]
        d.polygon(tri, fill=c)
    elif k in ("schedule", "calendar"):
        # Crisp calendar with top rings + dot grid
        d.rounded_rectangle(
            [cx - int(r * 0.84), cy - int(r * 0.66), cx + int(r * 0.84), cy + int(r * 0.84)],
            radius=max(8, int(r * 0.24)),
            fill=c_soft,
            outline=c,
            width=sw,
        )
        d.line([(cx - int(r * 0.84), cy - int(r * 0.22)), (cx + int(r * 0.84), cy - int(r * 0.22))], fill=c, width=sw)
        d.line([(cx - int(r * 0.42), cy - int(r * 0.92)), (cx - int(r * 0.42), cy - int(r * 0.50))], fill=c, width=sw)
        d.line([(cx + int(r * 0.42), cy - int(r * 0.92)), (cx + int(r * 0.42), cy - int(r * 0.50))], fill=c, width=sw)
        dot_r = max(3, int(r * 0.10))
        for dx in (-int(r * 0.38), 0, int(r * 0.38)):
            for dy in (int(r * 0.12), int(r * 0.48)):
                d.ellipse([cx + dx - dot_r, cy + dy - dot_r, cx + dx + dot_r, cy + dy + dot_r], fill=c)
    elif k in ("wrench", "tool", "tools", "fix"):
        # Clean geometric wrench / screwdriver silhouette
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        d.line([(cx - int(r * 0.48), cy + int(r * 0.48)), (cx + int(r * 0.26), cy - int(r * 0.26))], fill=c, width=sw + 3)
        d.arc([cx + int(r * 0.05), cy - int(r * 0.62), cx + int(r * 0.62), cy - int(r * 0.05)], 40, 310, fill=c, width=sw + 1)
    elif k in ("chart", "bars", "metric", "report"):
        bar_w = max(8, int(r * 0.38))
        base_y = cy + int(r * 0.72)
        xs = [cx - int(r * 0.72), cx - bar_w // 2, cx + int(r * 0.72) - bar_w]
        hs = [int(r * 0.75), int(r * 1.15), int(r * 1.50)]
        for bx, bh in zip(xs, hs):
            d.rounded_rectangle([bx, base_y - bh, bx + bar_w, base_y], radius=6, fill=c_soft, outline=c, width=sw)
    elif k in ("trophy", "win", "victory"):
        # Cup silhouette
        d.rounded_rectangle([cx - int(r * 0.55), cy - int(r * 0.75), cx + int(r * 0.55), cy + int(r * 0.15)], radius=18, fill=c_soft, outline=c, width=sw)
        d.line([(cx, cy + int(r * 0.15)), (cx, cy + int(r * 0.68))], fill=c, width=sw + 2)
        d.line([(cx - int(r * 0.48), cy + int(r * 0.68)), (cx + int(r * 0.48), cy + int(r * 0.68))], fill=c, width=sw + 2)
        d.arc([cx - int(r * 0.92), cy - int(r * 0.60), cx - int(r * 0.45), cy - int(r * 0.05)], 90, 270, fill=c, width=sw)
        d.arc([cx + int(r * 0.45), cy - int(r * 0.60), cx + int(r * 0.92), cy - int(r * 0.05)], 270, 90, fill=c, width=sw)
    elif k in ("photo", "camera"):
        d.rounded_rectangle([cx - r, cy - int(r * 0.62), cx + r, cy + int(r * 0.72)], radius=18, fill=c_soft, outline=c, width=sw)
        d.ellipse([cx - int(r * 0.36), cy - int(r * 0.28), cx + int(r * 0.36), cy + int(r * 0.44)], outline=c, width=sw)
        d.rounded_rectangle([cx - int(r * 0.42), cy - int(r * 0.85), cx + int(r * 0.16), cy - int(r * 0.58)], radius=8, fill=c)
    elif k in ("tau", "tau_emblem"):
        # Stylized Tau emblem with crisp white crossbar + vibrant accent stem (prototype signature)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        bar_y = cy - int(r * 0.34)
        bar_col = (248, 250, 252, 255) if (0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]) > 95 else c
        d.line([(cx - int(r * 0.52), bar_y), (cx + int(r * 0.52), bar_y)], fill=bar_col, width=sw + 8)
        d.line([(cx, bar_y), (cx, cy + int(r * 0.52))], fill=c, width=sw + 8)
    elif k in ("alert", "warn"):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_soft, outline=c, width=sw)
        d.line([(cx, cy - int(r * 0.46)), (cx, cy + int(r * 0.14))], fill=c, width=sw + 3)
        dr = max(4, sw // 2 + 2)
        d.ellipse([cx - dr, cy + int(r * 0.36) - dr, cx + dr, cy + int(r * 0.36) + dr], fill=c)
    else:
        # Clean 4-point editorial spark
        pts = [
            (cx, cy - r),
            (cx + int(r * 0.26), cy - int(r * 0.26)),
            (cx + r, cy),
            (cx + int(r * 0.26), cy + int(r * 0.26)),
            (cx, cy + r),
            (cx - int(r * 0.26), cy + int(r * 0.26)),
            (cx - r, cy),
            (cx - int(r * 0.26), cy - int(r * 0.26)),
        ]
        d.polygon(pts, fill=c_soft)
        d.line(pts + [pts[0]], fill=c, width=sw, joint="curve")

    out = img.resize((size, size), Image.Resampling.LANCZOS)
    _ICON_CACHE[key] = out
    return out


def render_pill(
    sc: Scaler,
    theme: ThemePalette,
    text: str,
    accent: RGB,
    font_size: int = 23,
    height: int = 52,
    dot: bool = True,
    max_width: int = 920,
    card_style: str = "default",
) -> Image.Image:
    if card_style == "retro_terminal":
        display_text = f"[ {text.strip()} ]"
        dot = False
    elif card_style in ("beast_pop", "swiss_bold"):
        display_text = text.upper()
    else:
        display_text = text

    pad_x = sc.sz(26)
    dot_w = sc.sz(22) if dot else 0
    max_tw = sc.sz(max_width) - pad_x * 2 - dot_w
    fam = "sans" if card_style == "beast_pop" else "mono"
    wt = "Black" if card_style == "beast_pop" else "Bold"
    font = fit_font(fam, sc.font_px(font_size), wt, display_text, max_tw, min_size=sc.font_px(15))
    tw, _ = text_size(font, display_text)
    pw = tw + pad_x * 2 + dot_w
    ph = sc.sz(height)
    sh_off = sc.sz(6) if card_style == "beast_pop" else 0
    img = Image.new("RGBA", (pw + 8 + sh_off, ph + 8 + sh_off), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 4, 4, pw + 4, ph + 4

    if card_style == "beast_pop":
        bw = max(2, sc.sz(4))
        d.rounded_rectangle([x0 + sh_off, y0 + sh_off, x1 + sh_off, y1 + sh_off], radius=ph // 2, fill=(8, 12, 26, 235))
        d.rounded_rectangle([x0, y0, x1, y1], radius=ph // 2, fill=(*accent, 255), outline=(8, 12, 26, 255), width=bw)
        tx = x0 + pad_x
        if dot:
            r = max(3, sc.sz(6))
            d.ellipse([tx, (y0 + y1) // 2 - r, tx + r * 2, (y0 + y1) // 2 + r], fill=(8, 12, 26, 255))
            tx += dot_w
        d.text((tx, (y0 + y1) // 2), display_text, font=font, fill=contrast_on(accent), anchor="lm")
        return img

    if card_style == "swiss_bold":
        bw = max(2, sc.sz(2))
        d.rectangle([x0, y0, x1, y1], fill=(16, 16, 18, 252), outline=(16, 16, 18, 255), width=bw)
        # Sharp international-orange left block accent
        d.rectangle([x0, y0, x0 + sc.sz(10), y1], fill=(*accent, 255))
        tx = x0 + pad_x
        if dot:
            s_sq = max(6, sc.sz(10))
            d.rectangle([tx, (y0 + y1) // 2 - s_sq // 2, tx + s_sq, (y0 + y1) // 2 + s_sq // 2], fill=(*accent, 255))
            tx += dot_w
        d.text((tx, (y0 + y1) // 2), display_text, font=font, fill=(255, 255, 253, 255), anchor="lm")
        return img

    if card_style == "retro_terminal":
        bw = max(1, sc.sz(2))
        d.rectangle([x0, y0, x1, y1], fill=(6, 18, 10, 238), outline=(*accent, 210), width=bw)
        d.text(((x0 + x1) // 2, (y0 + y1) // 2), display_text, font=font, fill=(*accent, 255), anchor="mm")
        return img

    if card_style == "cozy_core":
        bw = max(1, sc.sz(2))
        d.rounded_rectangle([x0, y0, x1, y1], radius=ph // 2, fill=(255, 251, 244, 240), outline=(*accent, 160), width=bw)
        tx = x0 + pad_x
        if dot:
            r = max(3, sc.sz(6))
            dcx = tx + r
            dcy = (y0 + y1) // 2
            d.ellipse([dcx - r, dcy - r, dcx + r, dcy + r], fill=(*accent, 255))
            tx += dot_w
        d.text((tx, (y0 + y1) // 2), display_text, font=font, fill=(*theme.text_primary, 255), anchor="lm")
        return img

    fill_a = 38 if theme.is_dark else 26
    out_a = 175 if theme.is_dark else 165
    bw = max(1, sc.sz(2))
    d.rounded_rectangle([x0, y0, x1, y1], radius=ph // 2, fill=(*accent, fill_a), outline=(*accent, out_a), width=bw)
    if theme.is_dark and pw > ph:
        d.line([(x0 + ph // 2, y0 + 1), (x1 - ph // 2, y0 + 1)], fill=(255, 255, 255, 72), width=1)
    tx = x0 + pad_x
    if dot:
        r = max(3, sc.sz(6))
        dcx = tx + r
        dcy = (y0 + y1) // 2
        d.ellipse([dcx - r, dcy - r, dcx + r, dcy + r], fill=(*accent, 255))
        tx += dot_w
    txt_col = (*theme.text_primary, 255)
    d.text((tx, (y0 + y1) // 2), display_text, font=font, fill=txt_col, anchor="lm")
    return img


def sanitize_for_family(family: str, text: str) -> str:
    """Replace symbols missing from macOS NewYork serif (`→`, `←`, `✓`) with crisp supported glyphs."""
    if family != "serif":
        return text
    return (
        text.replace("→", "›")
        .replace("←", "‹")
        .replace("✓", "·")
    )


def render_headline_lines(
    sc: Scaler,
    theme: ThemePalette,
    text: str,
    accent: RGB,
    max_width: int = 936,
    max_size: int = 72,
    max_lines: int = 2,
    highlight_last_line: bool = True,
    align: str = "center",
    family_override: str | None = None,
    card_style: str = "default",
) -> Image.Image:
    """Auto-wrapped, auto-shrunk headline image guaranteed never to clip (supports explicit \\n breaks)."""
    mw = sc.sz(max_width)
    fam = family_override or theme.headline_family
    if card_style == "retro_terminal":
        fam = "mono"
    safe_text = sanitize_for_family(fam, text)
    if card_style in ("beast_pop", "swiss_bold"):
        safe_text = safe_text.upper()
    min_sz = sc.font_px(28)

    # Slight horizontal inset for thick comic stroke so edges never touch canvas bounds
    stroke_w = sc.sz(8) if card_style == "beast_pop" else 0
    shadow_dx = sc.sz(5) if card_style == "beast_pop" else 0
    shadow_dy = sc.sz(7) if card_style == "beast_pop" else 0
    fit_mw = max(sc.sz(200), mw - (stroke_w * 2 + shadow_dx + sc.sz(12)))

    explicit_lines = [ln.strip() for ln in safe_text.splitlines() if ln.strip()]
    if card_style == "retro_terminal" and explicit_lines and not explicit_lines[0].startswith(">"):
        explicit_lines[0] = f"> {explicit_lines[0]}"

    line_fonts: list[ImageFont.FreeTypeFont] = []
    if len(explicit_lines) >= 2:
        lines = explicit_lines[:max_lines]
        for i, ln in enumerate(lines):
            is_accent_ln = highlight_last_line and i == len(lines) - 1
            if card_style == "beast_pop":
                target_sz = sc.font_px(int(max_size * (1.16 if is_accent_ln else 1.02)))
                weight = "Black"
            elif card_style == "swiss_bold":
                target_sz = sc.font_px(int(max_size * (1.10 if is_accent_ln else 1.04)))
                weight = "Black"
            elif theme.is_dark and fam == "sans":
                target_sz = sc.font_px(int(max_size * (1.10 if is_accent_ln else 0.94)))
                weight = "Black" if is_accent_ln else "Heavy"
            else:
                target_sz = sc.font_px(max_size)
                weight = "Black" if fam == "sans" else "Bold"
            line_fonts.append(fit_font(fam, target_sz, weight, ln, fit_mw, min_size=min_sz))
    else:
        raw_single = explicit_lines[0] if explicit_lines else safe_text
        if card_style == "retro_terminal" and raw_single and not raw_single.startswith(">"):
            raw_single = f"> {raw_single}"
        if card_style in ("beast_pop", "swiss_bold"):
            base_weight = "Black"
            eff_max = sc.font_px(int(max_size * (1.10 if card_style == "beast_pop" else 1.06)))
        else:
            base_weight = "Heavy" if (theme.is_dark and fam == "sans") else ("Black" if fam == "sans" else "Bold")
            eff_max = sc.font_px(max_size)
        font, lines = fit_wrapped_text(
            fam,
            eff_max,
            base_weight,
            raw_single,
            fit_mw,
            max_lines=max_lines,
            min_size=min_sz,
        )
        for i, ln in enumerate(lines):
            is_accent_ln = highlight_last_line and len(lines) > 1 and i == len(lines) - 1
            if (theme.is_dark or card_style == "swiss_bold") and fam == "sans" and is_accent_ln:
                line_fonts.append(fit_font(fam, int(font.size * 1.08), "Black", ln, fit_mw, min_size=min_sz))
            else:
                line_fonts.append(font)

    line_heights = [int(f.size * (1.20 if card_style == "beast_pop" else 1.18)) for f in line_fonts]
    pad_y = sc.sz(16 if card_style == "beast_pop" else 12)
    extra_bottom = sc.sz(22) if card_style == "swiss_bold" else (shadow_dy + stroke_w if card_style == "beast_pop" else 0)
    total_h = sum(line_heights) + pad_y * 2 + extra_bottom
    img = Image.new("RGBA", (mw, max(1, total_h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Subtle ambient text glow for dark_glass & retro_terminal (NOT beast_pop comic stroke or flat swiss_bold)
    use_glow = theme.is_dark and card_style != "beast_pop"
    glow_layer = Image.new("RGBA", (mw, max(1, total_h)), (0, 0, 0, 0)) if use_glow else None
    gd = ImageDraw.Draw(glow_layer) if glow_layer is not None else None

    y = pad_y
    for i, (ln, fnt, lh) in enumerate(zip(lines, line_fonts, line_heights)):
        cy = y + lh // 2
        use_accent = highlight_last_line and len(lines) > 1 and i == len(lines) - 1
        if card_style == "retro_terminal":
            col = (*accent, 255) if use_accent else (51, 255, 119, 255)
        else:
            col = (*accent, 255) if use_accent else (*theme.text_primary, 255)
        tx = sc.sz(stroke_w + 4) if align == "left" else mw // 2
        anc = "lm" if align == "left" else "mm"

        if card_style == "beast_pop":
            # Hard solid black comic drop shadow + thick jet-black comic outline stroke
            d.text(
                (tx + shadow_dx, cy + shadow_dy),
                ln,
                font=fnt,
                fill=(8, 12, 26, 235),
                anchor=anc,
                stroke_width=stroke_w,
                stroke_fill=(8, 12, 26, 235),
            )
            d.text(
                (tx, cy),
                ln,
                font=fnt,
                fill=col,
                anchor=anc,
                stroke_width=stroke_w,
                stroke_fill=(8, 12, 26, 255),
            )
        else:
            if (use_accent or card_style == "retro_terminal") and gd is not None:
                glow_col = (*accent, 115) if use_accent else (51, 255, 119, 95)
                gd.text((tx, cy), ln, font=fnt, fill=glow_col, anchor=anc)
            d.text((tx, cy), ln, font=fnt, fill=col, anchor=anc)
        y += lh

    if card_style == "swiss_bold":
        # Crisp international-orange geometric divider block anchored beneath Swiss headline
        bar_y = y + sc.sz(6)
        bar_h = max(4, sc.sz(10))
        bar_w = sc.sz(148)
        bx0 = 0 if align == "left" else (mw - bar_w) // 2
        d.rectangle([bx0, bar_y, bx0 + bar_w, bar_y + bar_h], fill=(255, 77, 28, 255))
        # Accompanying jet-black architectural hairline extension
        d.rectangle([bx0 + bar_w + sc.sz(14), bar_y + bar_h // 2 - max(1, sc.sz(1)), min(mw, bx0 + bar_w + sc.sz(260)), bar_y + bar_h // 2 + max(1, sc.sz(2))], fill=(18, 18, 20, 220))

    if glow_layer is not None:
        blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(3, sc.sz(10))))
        blurred.alpha_composite(img)
        return blurred
    return img
