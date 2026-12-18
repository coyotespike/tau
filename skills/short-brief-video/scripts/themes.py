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
    "violet": ((168, 85, 247), (236, 72, 153)),
    "emerald": ((16, 185, 129), (20, 184, 166)),
    "coral": ((251, 113, 133), (244, 63, 94)),
    "indigo": ((99, 102, 241), (34, 211, 238)),
    "terracotta": ((234, 118, 76), (245, 158, 11)),
    "sage": ((52, 211, 153), (20, 184, 166)),
    "slate": ((100, 148, 206), (79, 128, 192)),
}

DARK_ACCENT_CYCLE: tuple[str, ...] = ("cyan", "amber", "violet", "emerald")

ACCENTS_WARM: dict[str, tuple[RGB, RGB]] = {
    "terracotta": ((196, 77, 45), (217, 119, 6)),
    "sage": ((47, 118, 86), (16, 138, 116)),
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
    sfx_style: str  # "pop" | "click" | "tick" | "chime" | "whoosh" | "victory" | "subtle"
    bg_pattern: str  # "default" | "blueprint" | "editorial"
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


STYLE_PRESETS: dict[str, StylePresetSpec] = {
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


def get_theme(name: str) -> ThemePalette:
    return WARM_PAPER if name == "warm_paper" else DARK_GLASS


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
) -> None:
    if prog <= 0.001:
        return
    if prog >= 1.0:
        safe_composite(canvas, layer, dest_x, dest_y)
        return
    e = ease_out_cubic(prog)
    alpha = clamp(prog * 1.45) if overshoot else clamp(e * 1.18)
    dy = int(round(dest_y + (1.0 - e) * slide_y))
    sc_e = ease_out_back(prog, s=0.8) if overshoot else e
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
# Background textures (grid, warm paper grain, radial glow orbs)
# ---------------------------------------------------------------------------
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
) -> Image.Image:
    pad_x = sc.sz(26)
    dot_w = sc.sz(22) if dot else 0
    max_tw = sc.sz(max_width) - pad_x * 2 - dot_w
    font = fit_font("mono", sc.font_px(font_size), "Bold", text, max_tw, min_size=sc.font_px(15))
    tw, _ = text_size(font, text)
    pw = tw + pad_x * 2 + dot_w
    ph = sc.sz(height)
    img = Image.new("RGBA", (pw + 8, ph + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 4, 4, pw + 4, ph + 4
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
    d.text((tx, (y0 + y1) // 2), text, font=font, fill=txt_col, anchor="lm")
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
) -> Image.Image:
    """Auto-wrapped, auto-shrunk headline image guaranteed never to clip (supports explicit \\n breaks)."""
    mw = sc.sz(max_width)
    fam = family_override or theme.headline_family
    safe_text = sanitize_for_family(fam, text)
    min_sz = sc.font_px(28)

    explicit_lines = [ln.strip() for ln in safe_text.splitlines() if ln.strip()]
    line_fonts: list[ImageFont.FreeTypeFont] = []
    if len(explicit_lines) >= 2:
        lines = explicit_lines[:max_lines]
        for i, ln in enumerate(lines):
            is_accent_ln = highlight_last_line and i == len(lines) - 1
            if theme.is_dark and fam == "sans":
                target_sz = sc.font_px(int(max_size * (1.10 if is_accent_ln else 0.94)))
                weight = "Black" if is_accent_ln else "Heavy"
            else:
                target_sz = sc.font_px(max_size)
                weight = "Black" if fam == "sans" else "Bold"
            line_fonts.append(fit_font(fam, target_sz, weight, ln, mw, min_size=min_sz))
    else:
        base_weight = "Heavy" if (theme.is_dark and fam == "sans") else ("Black" if fam == "sans" else "Bold")
        font, lines = fit_wrapped_text(
            fam,
            sc.font_px(max_size),
            base_weight,
            safe_text,
            mw,
            max_lines=max_lines,
            min_size=min_sz,
        )
        for i, ln in enumerate(lines):
            is_accent_ln = highlight_last_line and len(lines) > 1 and i == len(lines) - 1
            if theme.is_dark and fam == "sans" and is_accent_ln:
                line_fonts.append(fit_font(fam, int(font.size * 1.08), "Black", ln, mw, min_size=min_sz))
            else:
                line_fonts.append(font)

    line_heights = [int(f.size * 1.18) for f in line_fonts]
    pad_y = sc.sz(12)
    total_h = sum(line_heights) + pad_y * 2
    img = Image.new("RGBA", (mw, max(1, total_h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Subtle ambient text glow behind dark_glass accent line so hero headlines pop off obsidian
    glow_layer = Image.new("RGBA", (mw, max(1, total_h)), (0, 0, 0, 0)) if theme.is_dark else None
    gd = ImageDraw.Draw(glow_layer) if glow_layer is not None else None

    y = pad_y
    for i, (ln, fnt, lh) in enumerate(zip(lines, line_fonts, line_heights)):
        cy = y + lh // 2
        use_accent = highlight_last_line and len(lines) > 1 and i == len(lines) - 1
        col = (*accent, 255) if use_accent else (*theme.text_primary, 255)
        tx = 0 if align == "left" else mw // 2
        anc = "lm" if align == "left" else "mm"
        if use_accent and gd is not None:
            gd.text((tx, cy), ln, font=fnt, fill=(*accent, 115), anchor=anc)
        d.text((tx, cy), ln, font=fnt, fill=col, anchor=anc)
        y += lh

    if glow_layer is not None:
        blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(3, sc.sz(10))))
        blurred.alpha_composite(img)
        return blurred
    return img
