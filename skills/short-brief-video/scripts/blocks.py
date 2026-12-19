"""
5 composable vertical scene blocks (`hook`, `card_stack`, `photo_focus`,
`quick_steps`, `action_close`), synchronized karaoke captions, and top/bottom chrome.
All coordinates are defined in canonical 1080x1920 units and scaled cleanly for 720p or 1080p.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .schema import (
    ActionCloseData,
    CardStackData,
    HookData,
    PhotoFocusData,
    QuickStepsData,
    SceneSpec,
    Storyboard,
)
from .themes import (
    DARK_ACCENT_CYCLE,
    NEON_PILL_CYCLE,
    RGB,
    Scaler,
    StylePresetSpec,
    ThemePalette,
    clamp,
    composite_animated,
    contrast_on,
    ease_in_out,
    ease_out_cubic,
    fit_font,
    fit_wrapped_text,
    get_font,
    get_style_preset,
    make_glow_orb,
    make_icon,
    render_headline_lines,
    render_pill,
    resolve_accent,
    safe_composite,
    text_size,
)


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def find_word_time(timeline_scene: dict[str, Any], keyword: str | None, fallback: float) -> float:
    """Find scene-relative trigger timestamp for a spoken keyword (anticipating by 0.12s)."""
    if not keyword:
        return fallback
    kw = _norm(keyword)
    if not kw:
        return fallback
    for w in timeline_scene.get("words", []):
        wn = _norm(w["text"])
        if kw in wn or wn in kw and len(wn) >= 3:
            return max(0.08, float(w["rel_start"]) - 0.12)
    return fallback


# ---------------------------------------------------------------------------
# Card & UI surface primitives
# ---------------------------------------------------------------------------
def _apply_cozy_soft_shadow(
    img: Image.Image,
    sc: Scaler,
    rect: tuple[int, int, int, int],
    rad: int,
) -> Image.Image:
    """Composite a gentle warm-espresso blurred polaroid drop shadow beneath a cozy_core card."""
    w, h = img.size
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    x0, y0, x1, y1 = rect
    dy = sc.sz(6)
    sd.rounded_rectangle(
        [x0 + sc.sz(2), y0 + dy, x1 - sc.sz(2), min(h - 1, y1 + dy)],
        radius=rad,
        fill=(94, 66, 44, 68),
    )
    blurred = shadow.filter(ImageFilter.GaussianBlur(radius=max(4, sc.sz(9))))
    blurred.alpha_composite(img)
    return blurred


def _draw_card_box(
    d: ImageDraw.ImageDraw,
    sc: Scaler,
    theme: ThemePalette,
    w: int,
    h: int,
    accent: RGB,
    radius: int = 30,
    strong: bool = False,
    accent_bar: bool = True,
    card_style: str = "default",
) -> None:
    if card_style == "cyber_blueprint":
        rad = sc.sz(min(radius, 18))
    elif card_style == "noir_cinema":
        rad = sc.sz(min(radius, 22))
    elif card_style in ("swiss_bold", "retro_terminal"):
        rad = sc.sz(4)
    elif card_style == "cozy_core":
        rad = sc.sz(max(radius, 34))
    else:
        rad = sc.sz(radius)

    bw = max(1, sc.sz(4 if card_style == "beast_pop" else (3 if card_style in ("neon_kinetic", "swiss_bold") else 2)))
    fill = theme.surface_strong if strong else theme.surface

    if card_style == "beast_pop":
        # Punchy creator comic card: hard offset jet-black drop shadow + thick black comic outline
        sh = sc.sz(9)
        x0, y0, x1, y1 = bw, bw, w - sh - 1, h - sh - 1
        d.rounded_rectangle([x0 + sh, y0 + sh, x1 + sh, y1 + sh], radius=rad, fill=(8, 12, 26, 238))
        d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=fill, outline=(8, 12, 26, 255), width=bw)
        # Bright inner highlight rim in accent color
        inner_off = bw + sc.sz(2)
        d.rounded_rectangle(
            [x0 + inner_off, y0 + inner_off, x1 - inner_off, y1 - inner_off],
            radius=max(4, rad - inner_off),
            outline=(*accent, 235),
            width=max(2, sc.sz(3)),
        )
        if accent_bar:
            bx0 = x0 + sc.sz(16)
            bx1 = bx0 + sc.sz(12)
            by0 = y0 + sc.sz(24)
            by1 = max(by0 + sc.sz(12), y1 - sc.sz(24))
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=sc.sz(6), fill=(*accent, 255), outline=(8, 12, 26, 255), width=max(1, sc.sz(2)))
        return

    if card_style == "cozy_core":
        # Rounded sunlit polaroid card inset slightly so blurred soft shadow breathes cleanly
        ins = sc.sz(10)
        x0, y0, x1, y1 = ins, ins // 2, w - ins - 1, h - ins - sc.sz(4)
        d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=fill, outline=(214, 192, 165, 220), width=max(1, sc.sz(2)))
        # Subtle warm cream top highlight + soft polaroid bottom lip accent
        d.line([(x0 + rad, y0 + max(1, sc.sz(2))), (x1 - rad, y0 + max(1, sc.sz(2)))], fill=(255, 255, 255, 190), width=max(1, sc.sz(2)))
        if accent_bar:
            bx0 = x0 + sc.sz(16)
            bx1 = bx0 + sc.sz(7)
            by0 = y0 + sc.sz(30)
            by1 = max(by0 + sc.sz(12), y1 - sc.sz(30))
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=sc.sz(4), fill=(*accent, 215))
        return

    if card_style == "swiss_bold":
        # Sharp Swiss modernist gallery card: zero-radius jet-black border + bold international-orange left block
        d.rectangle([bw, bw, w - bw - 1, h - bw - 1], fill=fill, outline=(18, 18, 20, 245), width=bw)
        if accent_bar:
            d.rectangle([bw, bw, bw + sc.sz(16), h - bw - 1], fill=(*accent, 255))
        else:
            d.rectangle([bw, bw, w - bw - 1, bw + sc.sz(10)], fill=(*accent, 255))
        return

    if card_style == "retro_terminal":
        # Sharp CRT terminal module box with glowing phosphor green/amber border & ASCII-style corner brackets
        outline = (*accent, 215 if strong else 165)
        d.rectangle([bw, bw, w - bw - 1, h - bw - 1], fill=fill, outline=outline, width=bw)
        # Phosphor bracket corner accents (green <-> amber contrast)
        is_amber = accent[0] > 200 and accent[2] < 80
        bcol = (51, 255, 119, 240) if is_amber else (255, 176, 0, 240)
        arm = sc.sz(20)
        blw = max(2, sc.sz(3))
        ox, oy = bw, bw
        d.line([(ox, oy + arm), (ox, oy), (ox + arm, oy)], fill=bcol, width=blw)
        d.line([(w - ox - arm - 1, oy), (w - ox - 1, oy), (w - ox - 1, oy + arm)], fill=bcol, width=blw)
        d.line([(ox, h - oy - arm - 1), (ox, h - oy - 1), (ox + arm, h - oy - 1)], fill=bcol, width=blw)
        d.line([(w - ox - arm - 1, h - oy - 1), (w - ox - 1, h - oy - 1), (w - ox - 1, h - oy - arm - 1)], fill=bcol, width=blw)
        if accent_bar:
            bx0 = sc.sz(14)
            bx1 = sc.sz(20)
            by0 = sc.sz(26)
            by1 = max(by0 + sc.sz(12), h - sc.sz(26))
            d.rectangle([bx0, by0, bx1, by1], fill=(*accent, 235))
        return

    if card_style == "forged_copper":
        molten_gold = (246, 196, 83)
        oxidized_bronze = (196, 102, 42)
        outline = (*molten_gold, 195) if strong else (*oxidized_bronze, 168)
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=bw)
        # Dual-layer molten-gold top specular rim + warm brushed bronze bottom edge
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(*molten_gold, 232 if strong else 205), width=bw)
        d.line([(rad + sc.sz(10), bw + 1 + bw), (w - rad - sc.sz(10), bw + 1 + bw)], fill=(255, 240, 214, 72), width=max(1, sc.sz(1)))
        d.line([(rad + sc.sz(6), h - bw - 2), (w - rad - sc.sz(6), h - bw - 2)], fill=(*oxidized_bronze, 118), width=max(1, sc.sz(1)))
    elif card_style == "cyber_blueprint":
        outline = (*accent, 200 if strong else 152)
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=bw)
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(*accent, 215), width=max(1, sc.sz(1)))
        # Precision schematic corner L-bracket registration ticks (cyan <-> gold contrast)
        is_warm = accent[0] > 200 and accent[2] < 130
        tick_col = (34, 211, 238, 235) if is_warm else (246, 196, 83, 235)
        arm = sc.sz(18)
        tlw = max(2, sc.sz(2))
        ox, oy = bw + sc.sz(2), bw + sc.sz(2)
        d.line([(ox, oy + arm), (ox, oy), (ox + arm, oy)], fill=tick_col, width=tlw)
        d.line([(w - ox - arm, oy), (w - ox, oy), (w - ox, oy + arm)], fill=tick_col, width=tlw)
        d.line([(ox, h - oy - arm), (ox, h - oy), (ox + arm, h - oy)], fill=tick_col, width=tlw)
        d.line([(w - ox - arm, h - oy), (w - ox, h - oy), (w - ox, h - oy - arm)], fill=tick_col, width=tlw)
    elif card_style == "neon_kinetic":
        outline = (*accent, 228 if strong else 192)
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=bw)
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(255, 255, 255, 118), width=max(1, sc.sz(1)))
    elif card_style == "noir_cinema":
        brushed_gold = (214, 174, 96)
        outline = (*brushed_gold, 172 if strong else 128)
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=max(1, sc.sz(2 if strong else 1)))
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(245, 239, 228, 56), width=max(1, sc.sz(1)))
    else:
        outline = (*accent, 175 if theme.is_dark else 160) if strong else (
            (*accent, 128) if theme.is_dark else theme.border_subtle
        )
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=bw)
        if theme.is_dark:
            # Crisp dual-layer top specular rim highlight (vibrant accent rim + subtle white glass sheen)
            d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(*accent, 210 if strong else 185), width=bw)
            d.line([(rad + sc.sz(8), bw + 1 + bw), (w - rad - sc.sz(8), bw + 1 + bw)], fill=(255, 255, 255, 58), width=max(1, sc.sz(1)))

    if accent_bar:
        if card_style == "noir_cinema":
            # Sleek slender brushed-gold editorial vertical rule
            bx0 = sc.sz(16)
            bx1 = sc.sz(20)
            by0 = sc.sz(28)
            by1 = max(by0 + sc.sz(12), h - sc.sz(28))
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=max(1, sc.sz(2)), fill=(*accent, 220))
        else:
            bx0 = sc.sz(14)
            bx1 = sc.sz(22)
            by0 = sc.sz(26)
            by1 = max(by0 + sc.sz(12), h - sc.sz(26))
            if theme.is_dark:
                # Subtle vertical glow halo around the left accent bar
                d.rounded_rectangle(
                    [bx0 - sc.sz(3), by0 - sc.sz(3), bx1 + sc.sz(4), by1 + sc.sz(3)],
                    radius=max(3, sc.sz(6)),
                    fill=(*accent, 52 if card_style in ("forged_copper", "neon_kinetic") else 42),
                )
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=max(2, sc.sz(4)), fill=(*accent, 240))


def _render_feature_card(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    height_u: int,
    title: str,
    subtitle: str,
    icon_kind: str,
    accent: RGB,
    badge: str | None = None,
    badge_accent: RGB | None = None,
    card_style: str = "default",
    card_index: int | None = None,
) -> Image.Image:
    w, h = sc.sz(width_u), sc.sz(height_u)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=30, strong=False, accent_bar=True, card_style=card_style)

    # Effective content vertical center (accounts for comic shadow or cozy soft shadow inset)
    content_cy = (h - sc.sz(9)) // 2 if card_style == "beast_pop" else ((h - sc.sz(6)) // 2 if card_style == "cozy_core" else h // 2)

    if card_style == "swiss_bold":
        # Oversized Swiss chapter numeral column (`01`, `02`, `03`) separated by sharp jet-black vertical rule
        num_str = f"{(card_index or 0) + 1:02d}"
        col_w = sc.sz(138)
        num_x = sc.sz(30) + col_w // 2
        nf = get_font("sans", sc.font_px(70 if height_u >= 176 else 58), "Black")
        d.text((num_x, content_cy), num_str, font=nf, fill=(*accent, 255), anchor="mm")
        div_x = sc.sz(30) + col_w
        d.line([(div_x, sc.sz(22)), (div_x, h - sc.sz(22))], fill=(18, 18, 20, 220), width=max(2, sc.sz(2)))
        text_x = div_x + sc.sz(28)
    else:
        tile_sz = min(sc.sz(104), h - sc.sz(52 if card_style in ("beast_pop", "cozy_core") else 44))
        tile_x = sc.sz(50 if card_style in ("beast_pop", "cozy_core") else 46)
        tile_y = content_cy - tile_sz // 2
        if card_style == "beast_pop":
            # Solid vibrant accent comic badge with thick black outline
            d.rounded_rectangle(
                [tile_x, tile_y, tile_x + tile_sz, tile_y + tile_sz],
                radius=sc.sz(22),
                fill=(*accent, 255),
                outline=(8, 12, 26, 255),
                width=max(2, sc.sz(4)),
            )
            icon_col = contrast_on(accent)[:3]
        elif card_style == "cozy_core":
            # Soft sunlit circular/squircle cozy linen medallion
            d.ellipse(
                [tile_x, tile_y, tile_x + tile_sz, tile_y + tile_sz],
                fill=(*accent, 42),
                outline=(*accent, 145),
                width=max(1, sc.sz(2)),
            )
            icon_col = accent
        elif card_style == "retro_terminal":
            # Sharp square CRT phosphor icon frame
            d.rectangle(
                [tile_x, tile_y, tile_x + tile_sz, tile_y + tile_sz],
                fill=(*accent, 28),
                outline=(*accent, 185),
                width=max(1, sc.sz(2)),
            )
            icon_col = accent
        else:
            tile_rad = sc.sz(24)
            d.rounded_rectangle(
                [tile_x, tile_y, tile_x + tile_sz, tile_y + tile_sz],
                radius=tile_rad,
                fill=(*accent, 34 if theme.is_dark else 24),
                outline=(*accent, 118 if theme.is_dark else 105),
                width=max(1, sc.sz(2)),
            )
            if theme.is_dark:
                d.line(
                    [(tile_x + tile_rad // 2, tile_y + max(1, sc.sz(2))), (tile_x + tile_sz - tile_rad // 2, tile_y + max(1, sc.sz(2)))],
                    fill=(255, 255, 255, 55),
                    width=1,
                )
            icon_col = accent
        icon = make_icon(icon_kind, int(tile_sz * 0.66), icon_col)
        img.alpha_composite(icon, (tile_x + (tile_sz - icon.width) // 2, tile_y + (tile_sz - icon.height) // 2))
        text_x = tile_x + tile_sz + sc.sz(28)

    badge_display = f"[{badge}]" if (badge and card_style == "retro_terminal") else (badge.upper() if (badge and card_style in ("beast_pop", "swiss_bold")) else badge)
    right_reserve = sc.sz(44 if card_style in ("beast_pop", "cozy_core") else 34)
    badge_font = None
    badge_w = 0
    if badge_display:
        bfam = "sans" if card_style == "beast_pop" else "mono"
        bwt = "Black" if card_style == "beast_pop" else "Bold"
        badge_font = fit_font(bfam, sc.font_px(20), bwt, badge_display, sc.sz(210), min_size=sc.font_px(13))
        badge_w, _ = text_size(badge_font, badge_display)
        right_reserve = badge_w + sc.sz(76 if card_style in ("beast_pop", "cozy_core") else 66)

    max_tw = max(sc.sz(120), w - text_x - right_reserve)
    title_max_sz = sc.font_px(40 if height_u >= 182 else 36)
    sub_max_sz = sc.font_px(27 if height_u >= 182 else 24)

    title_display = title.upper() if card_style in ("beast_pop", "swiss_bold") else title
    if card_style == "retro_terminal":
        title_fam, title_wt, sub_fam = "mono", "Bold", "mono"
    elif card_style == "cozy_core":
        title_fam, title_wt, sub_fam = "serif", "Bold", "sans"
    elif card_style in ("beast_pop", "swiss_bold"):
        title_fam, title_wt, sub_fam = "sans", "Black", "sans"
    else:
        title_fam, title_wt, sub_fam = "sans", "Bold", "sans"

    tf = fit_font(title_fam, title_max_sz, title_wt, title_display, max_tw, min_size=sc.font_px(20))
    title_col = (51, 255, 119, 255) if card_style == "retro_terminal" else (*theme.text_primary, 255)
    if subtitle.strip():
        sf, sub_lines = fit_wrapped_text(sub_fam, sub_max_sz, "Medium", subtitle.strip(), max_tw, max_lines=2, min_size=sc.font_px(16))
        sub_lh = int(sf.size * 1.24)
        block_h = tf.size + sc.sz(10) + sub_lh * len(sub_lines)
        ty = content_cy - block_h // 2 + tf.size // 2
        d.text((text_x, ty), title_display, font=tf, fill=title_col, anchor="lm")
        sy = ty + tf.size // 2 + sc.sz(10) + sub_lh // 2
        for ln in sub_lines:
            d.text((text_x, sy), ln, font=sf, fill=(*theme.text_secondary, 242), anchor="lm")
            sy += sub_lh
    else:
        d.text((text_x, content_cy), title_display, font=tf, fill=title_col, anchor="lm")

    if badge_display and badge_font is not None:
        bc = badge_accent or accent
        bpw = badge_w + sc.sz(28)
        bph = sc.sz(38)
        bx = w - bpw - sc.sz(32 if card_style in ("beast_pop", "cozy_core") else 24)
        by = content_cy - bph // 2
        if card_style == "beast_pop":
            d.rounded_rectangle([bx, by, bx + bpw, by + bph], radius=bph // 2, fill=(*bc, 255), outline=(8, 12, 26, 255), width=max(2, sc.sz(3)))
            d.text((bx + bpw // 2, by + bph // 2), badge_display, font=badge_font, fill=contrast_on(bc), anchor="mm")
        elif card_style == "swiss_bold":
            d.rectangle([bx, by, bx + bpw, by + bph], fill=(16, 16, 18, 255))
            d.text((bx + bpw // 2, by + bph // 2), badge_display, font=badge_font, fill=(255, 255, 253, 255), anchor="mm")
        elif card_style == "retro_terminal":
            d.rectangle([bx, by, bx + bpw, by + bph], fill=(*bc, 28), outline=(*bc, 195), width=max(1, sc.sz(2)))
            d.text((bx + bpw // 2, by + bph // 2), badge_display, font=badge_font, fill=(*bc, 255), anchor="mm")
        elif card_style == "cozy_core":
            d.rounded_rectangle([bx, by, bx + bpw, by + bph], radius=bph // 2, fill=(*bc, 48), outline=(*bc, 195), width=max(1, sc.sz(2)))
            d.text((bx + bpw // 2, by + bph // 2), badge_display, font=badge_font, fill=(56, 41, 30, 245), anchor="mm")
        else:
            d.rounded_rectangle(
                [bx, by, bx + bpw, by + bph],
                radius=bph // 2,
                fill=(*bc, 38 if theme.is_dark else 26),
                outline=(*bc, 160),
                width=max(1, sc.sz(2)),
            )
            d.text((bx + bpw // 2, by + bph // 2), badge_display, font=badge_font, fill=(*bc, 255), anchor="mm")

    if card_style == "cozy_core":
        ins = sc.sz(10)
        return _apply_cozy_soft_shadow(img, sc, (ins, ins // 2, w - ins - 1, h - ins - sc.sz(4)), sc.sz(34))
    return img


def _render_grid_tile(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    height_u: int,
    title: str,
    subtitle: str,
    icon_kind: str,
    accent: RGB,
    card_style: str = "default",
    tile_index: int | None = None,
) -> Image.Image:
    """2x2 showcase tile for Hook scenes styled uniquely per visual world."""
    w, h = sc.sz(width_u), sc.sz(height_u)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=32, strong=False, accent_bar=False, card_style=card_style)

    if card_style == "swiss_bold":
        # Crisp Swiss poster numbered grid tile (`01`, `02`, `03`, `04`)
        tx = sc.sz(28)
        num_str = f"{(tile_index or 0) + 1:02d}"
        nf_num = get_font("sans", sc.font_px(64), "Black")
        d.text((tx, sc.sz(62)), num_str, font=nf_num, fill=(*accent, 255), anchor="lm")
        d.rectangle([w - sc.sz(54), sc.sz(36), w - sc.sz(28), sc.sz(62)], fill=(18, 18, 20, 255))
        d.line([(tx, sc.sz(106)), (w - sc.sz(28), sc.sz(106))], fill=(18, 18, 20, 200), width=max(1, sc.sz(2)))
        max_tw = w - sc.sz(56)
        nf = fit_font("sans", sc.font_px(38), "Black", title.upper(), max_tw, min_size=sc.font_px(20))
        d.text((tx, sc.sz(148)), title.upper(), font=nf, fill=(*theme.text_primary, 255), anchor="lm")
        if subtitle.strip():
            tf = fit_font("mono", sc.font_px(21), "Bold", subtitle.strip().upper(), max_tw, min_size=sc.font_px(13))
            d.text((tx, sc.sz(194)), subtitle.strip().upper(), font=tf, fill=(*accent, 255), anchor="lm")
        return img

    tile_sz = sc.sz(82)
    tx = sc.sz(34 if card_style in ("beast_pop", "cozy_core") else 30)
    ty = sc.sz(28)
    if card_style == "beast_pop":
        d.rounded_rectangle([tx, ty, tx + tile_sz, ty + tile_sz], radius=sc.sz(20), fill=(*accent, 255), outline=(8, 12, 26, 255), width=max(2, sc.sz(4)))
        icon_col = contrast_on(accent)[:3]
    elif card_style == "cozy_core":
        d.ellipse([tx, ty, tx + tile_sz, ty + tile_sz], fill=(*accent, 42), outline=(*accent, 145), width=max(1, sc.sz(2)))
        icon_col = accent
    elif card_style == "retro_terminal":
        d.rectangle([tx, ty, tx + tile_sz, ty + tile_sz], fill=(*accent, 28), outline=(*accent, 185), width=max(1, sc.sz(2)))
        icon_col = accent
    else:
        d.rounded_rectangle(
            [tx, ty, tx + tile_sz, ty + tile_sz],
            radius=sc.sz(22),
            fill=(*accent, 34 if theme.is_dark else 24),
            outline=(*accent, 120),
            width=max(1, sc.sz(2)),
        )
        icon_col = accent
    icon = make_icon(icon_kind, int(tile_sz * 0.66), icon_col)
    img.alpha_composite(icon, (tx + (tile_sz - icon.width) // 2, ty + (tile_sz - icon.height) // 2))

    # Top-right accent marker
    if card_style == "retro_terminal":
        idx_lbl = f"[{(tile_index or 0) + 1:02d}]"
        ifnt = get_font("mono", sc.font_px(22), "Bold")
        d.text((w - sc.sz(26), sc.sz(44)), idx_lbl, font=ifnt, fill=(*accent, 235), anchor="rm")
    else:
        dr = max(4, sc.sz(8))
        dx, dy = w - sc.sz(42 if card_style in ("beast_pop", "cozy_core") else 36), sc.sz(42)
        d.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(*accent, 240))

    max_tw = w - sc.sz(70 if card_style in ("beast_pop", "cozy_core") else 60)
    if card_style == "beast_pop":
        t_disp = title.upper()
        nf = fit_font("sans", sc.font_px(40), "Black", t_disp, max_tw, min_size=sc.font_px(20))
        d.text((tx, sc.sz(146)), t_disp, font=nf, fill=(255, 255, 255, 255), anchor="lm", stroke_width=sc.sz(4), stroke_fill=(8, 12, 26, 255))
        if subtitle.strip():
            tf = fit_font("sans", sc.font_px(22), "Black", subtitle.strip().upper(), max_tw, min_size=sc.font_px(14))
            d.text((tx, sc.sz(192)), subtitle.strip().upper(), font=tf, fill=(*accent, 255), anchor="lm")
    elif card_style == "cozy_core":
        nf = fit_font("serif", sc.font_px(40), "Bold", title, max_tw, min_size=sc.font_px(22))
        d.text((tx, sc.sz(144)), title, font=nf, fill=(*theme.text_primary, 255), anchor="lm")
        if subtitle.strip():
            tf = fit_font("mono", sc.font_px(20), "Bold", subtitle.strip(), max_tw, min_size=sc.font_px(13))
            d.text((tx, sc.sz(188)), subtitle.strip(), font=tf, fill=(*accent, 255), anchor="lm")
        ins = sc.sz(10)
        return _apply_cozy_soft_shadow(img, sc, (ins, ins // 2, w - ins - 1, h - ins - sc.sz(4)), sc.sz(34))
    elif card_style == "retro_terminal":
        nf = fit_font("mono", sc.font_px(36), "Bold", title, max_tw, min_size=sc.font_px(20))
        d.text((tx, sc.sz(148)), title, font=nf, fill=(51, 255, 119, 255), anchor="lm")
        if subtitle.strip():
            tf = fit_font("mono", sc.font_px(21), "Bold", subtitle.strip(), max_tw, min_size=sc.font_px(13))
            d.text((tx, sc.sz(194)), subtitle.strip(), font=tf, fill=(*accent, 255), anchor="lm")
    else:
        nf = fit_font("sans", sc.font_px(42), "Heavy", title, max_tw, min_size=sc.font_px(22))
        d.text((tx, sc.sz(148)), title, font=nf, fill=(*theme.text_primary, 255), anchor="lm")
        if subtitle.strip():
            tf = fit_font("mono", sc.font_px(22), "Bold", subtitle.strip(), max_tw, min_size=sc.font_px(14))
            d.text((tx, sc.sz(196)), subtitle.strip(), font=tf, fill=(*accent, 255), anchor="lm")

    return img


def _load_fitted_photo(path_str: str, target_w: int, target_h: int, oversize: float = 1.08) -> Image.Image:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Photo asset not found: {p}")
    raw = Image.open(p)
    raw = ImageOps.exif_transpose(raw).convert("RGB")
    ow = int(round(target_w * oversize))
    oh = int(round(target_h * oversize))
    return ImageOps.fit(raw, (ow, oh), method=Image.Resampling.LANCZOS)


def _rounded_mask(w: int, h: int, radius: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    return mask


# ---------------------------------------------------------------------------
# Pre-build per-scene assets (once before the frame loop for high FPS)
# ---------------------------------------------------------------------------
def build_scene_assets(
    sb: Storyboard,
    timeline: dict[str, Any],
    sc: Scaler,
    theme: ThemePalette,
    preset: StylePresetSpec | None = None,
) -> dict[str, dict[str, Any]]:
    preset = preset or get_style_preset(sb.style_preset)
    card_style = preset.card_style
    headline_fam = "mono" if preset.mono_headlines else ("serif" if preset.serif_headlines else None)
    assets: dict[str, dict[str, Any]] = {}
    tl_by_id = {s["id"]: s for s in timeline["scenes"]}
    total_scenes = len(sb.scenes)

    if card_style == "forged_copper":
        tile_cycle: tuple[str, ...] = ("copper", "gold", "amber", "ivory")
    elif card_style == "cyber_blueprint":
        tile_cycle = ("cyan", "gold", "cyan", "slate")
    elif card_style == "neon_kinetic":
        tile_cycle = ("cyan", "coral", "emerald", "violet")
    elif card_style == "noir_cinema":
        tile_cycle = ("gold", "ivory", "gold", "amber")
    elif card_style == "beast_pop":
        tile_cycle = ("yellow", "hot_pink", "electric_blue", "lime")
    elif card_style == "cozy_core":
        tile_cycle = ("warm_terracotta", "soft_sage", "caramel", "honey")
    elif card_style == "swiss_bold":
        tile_cycle = ("orange", "swiss_black", "orange", "cobalt")
    elif card_style == "retro_terminal":
        tile_cycle = ("phosphor_amber", "phosphor_green", "phosphor_amber", "phosphor_green")
    else:
        tile_cycle = DARK_ACCENT_CYCLE

    for idx, scene in enumerate(sb.scenes):
        tl_sc = tl_by_id[scene.id]
        accent_name = scene.accent
        if not accent_name and preset.polarity_flip:
            # Friction/obstacle in opening half -> crisp resolution accent on "Therefore" half
            in_friction_half = idx < max(1, total_scenes // 2) and scene.block != "action_close"
            accent_name = preset.friction_accent if in_friction_half else preset.resolve_accent
        accent, accent2 = resolve_accent(theme, accent_name or sb.style.accent)
        data = scene.parsed()
        entry: dict[str, Any] = {
            "block": scene.block,
            "accent": accent,
            "accent2": accent2,
            "is_first": idx == 0,
            "preset_name": preset.name,
            "card_style": card_style,
            "overshoot_strength": preset.overshoot_strength,
            "beat_pulse_sec": preset.beat_pulse_sec,
            "ken_burns_zoom": preset.ken_burns_zoom,
            "endowed_progress": preset.endowed_progress,
        }

        badge_text = scene.badge
        if not badge_text and scene.block != "action_close":
            if total_scenes > 1:
                badge_text = f"{idx + 1:02d} / {total_scenes:02d}  ·  {sb.template.replace('_', ' ').upper()}"
            else:
                badge_text = sb.template.replace("_", " ").upper()
        if badge_text:
            entry["pill"] = render_pill(sc, theme, badge_text, accent, card_style=card_style)

        # ---- BLOCK 1: HOOK ----
        if scene.block == "hook":
            assert isinstance(data, HookData)
            if data.tiles:
                # Prototype-grade 2-line hero headline + colorful 2x2 showcase grid
                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=940,
                    max_size=76,
                    max_lines=2,
                    highlight_last_line=True,
                    family_override=headline_fam,
                    card_style=card_style,
                )
                tiles_built = []
                for i, tile in enumerate(data.tiles[:4]):
                    use_cycle = theme.is_dark or card_style in ("cozy_core", "swiss_bold")
                    t_acc_name = tile.accent or (tile_cycle[i % len(tile_cycle)] if use_cycle else None)
                    t_acc = resolve_accent(theme, t_acc_name)[0] if t_acc_name else accent
                    tile_img = _render_grid_tile(
                        sc, theme, 452, 242, tile.title, tile.subtitle, tile.icon, t_acc, card_style=card_style, tile_index=i
                    )
                    col = i % 2
                    row = i // 2
                    tx_u = 72 if col == 0 else 556
                    ty_u = 492 + row * 270
                    tiles_built.append((tile_img, sc.px(tx_u), sc.px(ty_u), 0.16 + i * 0.22, t_acc))
                entry["tiles"] = tiles_built
                if data.cta_pill:
                    entry["cta_pill"] = render_pill(
                        sc, theme, data.cta_pill, accent, font_size=24, height=62, dot=False, max_width=900, card_style=card_style
                    )
                elif data.subhead:
                    sw = sc.sz(880)
                    sub_fam = "mono" if card_style == "retro_terminal" else "sans"
                    sf, slines = fit_wrapped_text(sub_fam, sc.font_px(32), "Medium", data.subhead, sw, max_lines=2, min_size=sc.font_px(20))
                    lh = int(sf.size * 1.28)
                    simg = Image.new("RGBA", (sw, lh * len(slines) + sc.sz(12)), (0, 0, 0, 0))
                    sd = ImageDraw.Draw(simg)
                    yy = sc.sz(6) + lh // 2
                    for ln in slines:
                        sd.text((sw // 2, yy), ln, font=sf, fill=(*theme.text_secondary, 255), anchor="mm")
                        yy += lh
                    entry["subhead"] = simg
            else:
                if data.hero_stat:
                    # Monumental hero stat tile (with optional icon integrated cleanly)
                    hw, hh = sc.sz(936), sc.sz(220)
                    hero = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
                    hd = ImageDraw.Draw(hero)
                    _draw_card_box(hd, sc, theme, hw, hh, accent, radius=34, strong=True, accent_bar=False, card_style=card_style)
                    if data.icon:
                        it_sz = sc.sz(116)
                        it_x = sc.sz(48)
                        it_y = (hh - it_sz) // 2
                        hd.rounded_rectangle(
                            [it_x, it_y, it_x + it_sz, it_y + it_sz],
                            radius=sc.sz(26),
                            fill=(*accent, 34 if theme.is_dark else 24),
                            outline=(*accent, 130),
                            width=max(1, sc.sz(2)),
                        )
                        ic = make_icon(data.icon, int(it_sz * 0.68), accent)
                        hero.alpha_composite(ic, (it_x + (it_sz - ic.width) // 2, it_y + (it_sz - ic.height) // 2))
                        tx0 = it_x + it_sz + sc.sz(36)
                        hf = fit_font(
                            "mono" if any(c.isdigit() for c in data.hero_stat) else (headline_fam or theme.headline_family),
                            sc.font_px(108),
                            "Black",
                            data.hero_stat,
                            hw - tx0 - sc.sz(44),
                            min_size=sc.font_px(44),
                        )
                        hd.text((tx0, hh // 2), data.hero_stat, font=hf, fill=(*accent, 255), anchor="lm")
                    else:
                        hf = fit_font(
                            "mono" if any(c.isdigit() for c in data.hero_stat) else (headline_fam or theme.headline_family),
                            sc.font_px(122),
                            "Black",
                            data.hero_stat,
                            hw - sc.sz(80),
                            min_size=sc.font_px(48),
                        )
                        hd.text((hw // 2, hh // 2), data.hero_stat, font=hf, fill=(*accent, 255), anchor="mm")
                    if card_style == "cozy_core":
                        ins = sc.sz(10)
                        hero = _apply_cozy_soft_shadow(hero, sc, (ins, ins // 2, hw - ins - 1, hh - ins - sc.sz(4)), sc.sz(34))
                    entry["hero_stat"] = hero
                elif data.icon:
                    entry["icon_badge"] = _render_icon_medallion(sc, theme, data.icon, accent, 146, card_style=card_style)

                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=936,
                    max_size=78 if not data.hero_stat else 72,
                    max_lines=3,
                    highlight_last_line=True,
                    family_override=headline_fam,
                    card_style=card_style,
                )

                if data.subhead:
                    sw = sc.sz(880)
                    sub_fam = "mono" if card_style == "retro_terminal" else "sans"
                    sf, slines = fit_wrapped_text(sub_fam, sc.font_px(36), "Medium", data.subhead, sw, max_lines=3, min_size=sc.font_px(22))
                    lh = int(sf.size * 1.28)
                    simg = Image.new("RGBA", (sw, lh * len(slines) + sc.sz(16)), (0, 0, 0, 0))
                    sd = ImageDraw.Draw(simg)
                    yy = sc.sz(8) + lh // 2
                    for ln in slines:
                        sd.text((sw // 2, yy), ln, font=sf, fill=(*theme.text_secondary, 255), anchor="mm")
                        yy += lh
                    entry["subhead"] = simg

                if data.chips:
                    chips_imgs = []
                    for ci, ch in enumerate(data.chips[:4]):
                        use_cycle = theme.is_dark or card_style in ("cozy_core", "swiss_bold")
                        ch_acc = resolve_accent(theme, tile_cycle[ci % len(tile_cycle)])[0] if use_cycle else accent
                        chips_imgs.append(render_pill(sc, theme, ch, ch_acc, font_size=23, height=52, dot=True, max_width=440, card_style=card_style))
                    entry["chips"] = chips_imgs

        # ---- BLOCK 2: CARD STACK ----
        elif scene.block == "card_stack":
            assert isinstance(data, CardStackData)
            if data.headline:
                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=936,
                    max_size=72 if card_style in ("beast_pop", "swiss_bold") else (70 if theme.is_dark else 64),
                    max_lines=2,
                    highlight_last_line=True,
                    family_override=headline_fam,
                    card_style=card_style,
                )
            hl_h_u = int(round(entry["headline"].height / sc.scale)) if "headline" in entry else 0
            top_u = (248 + hl_h_u + 26) if data.headline else 270
            if data.subhead:
                sw = sc.sz(880)
                sub_fam = "mono" if card_style == "retro_terminal" else "sans"
                sf, slines = fit_wrapped_text(sub_fam, sc.font_px(28), "Medium", data.subhead, sw, max_lines=1, min_size=sc.font_px(19))
                simg = Image.new("RGBA", (sw, int(sf.size * 1.35)), (0, 0, 0, 0))
                ImageDraw.Draw(simg).text((sw // 2, simg.height // 2), slines[0], font=sf, fill=(*theme.text_muted, 240), anchor="mm")
                entry["subhead"] = simg
                entry["subhead_y"] = sc.px(top_u - (2 if card_style == "swiss_bold" else 12))
                top_u += int(round(simg.height / sc.scale)) + (24 if card_style == "swiss_bold" else 16)
            top_u = max(top_u, 456 if (data.headline and card_style == "swiss_bold") else (444 if data.headline else 270))
            n_cards = len(data.cards)
            avail_u = 1310 - top_u
            gap_u = 24
            card_h_u = min(220, max(144, (avail_u - gap_u * max(0, n_cards - 1)) // max(1, n_cards)))
            speech_d = max(1.2, float(tl_sc.get("speech_dur", 3.0)))
            pad_b = float(tl_sc.get("speech_start", 0.0) - tl_sc.get("start", 0.0))

            cards_built = []
            for i, c in enumerate(data.cards):
                default_t = pad_b + (i * (speech_d * 0.72) / max(1, n_cards))
                trig = find_word_time(tl_sc, c.trigger_word, default_t)
                if c.accent:
                    card_accent = resolve_accent(theme, c.accent)[0]
                elif preset.polarity_flip and not scene.accent and n_cards >= 2:
                    card_accent = resolve_accent(theme, preset.friction_accent if i == 0 else preset.resolve_accent)[0]
                elif card_style in ("cozy_core", "beast_pop", "retro_terminal"):
                    card_accent = resolve_accent(theme, tile_cycle[i % len(tile_cycle)])[0]
                else:
                    card_accent = accent
                badge_acc = resolve_accent(theme, c.badge_accent)[0] if c.badge_accent else card_accent
                card_img = _render_feature_card(
                    sc, theme, 936, card_h_u, c.title, c.subtitle, c.icon, card_accent,
                    badge=c.badge, badge_accent=badge_acc, card_style=card_style, card_index=i,
                )
                cy_u = top_u + i * (card_h_u + gap_u)
                cards_built.append((card_img, sc.px(cy_u), trig, card_accent))
            entry["cards"] = cards_built

        # ---- BLOCK 3: PHOTO FOCUS (single photo OR before/after wipe) ----
        elif scene.block == "photo_focus":
            assert isinstance(data, PhotoFocusData)
            frame_w, frame_h = sc.sz(968), sc.sz(1008)
            frame_x, frame_y = sc.px(56), sc.px(252)
            radius = sc.sz(36)
            entry["frame_rect"] = (frame_x, frame_y, frame_w, frame_h, radius)
            entry["mask"] = _rounded_mask(frame_w, frame_h, radius)
            entry["mode"] = data.mode

            if data.mode == "before_after":
                assert data.before_path and data.after_path
                entry["before_img"] = _load_fitted_photo(data.before_path, frame_w, frame_h, oversize=1.0)
                entry["after_img"] = _load_fitted_photo(data.after_path, frame_w, frame_h, oversize=1.06)
                entry["before_label"] = data.before_label
                entry["after_label"] = data.after_label
                entry["wipe_start_frac"] = data.wipe_start_frac
                entry["wipe_end_frac"] = data.wipe_end_frac
            else:
                assert data.photo_path
                kb_oversize = max(1.08, 1.0 + preset.ken_burns_zoom + 0.025)
                entry["photo_img"] = _load_fitted_photo(data.photo_path, frame_w, frame_h, oversize=kb_oversize)
                entry["highlight"] = data.highlight.model_dump() if data.highlight else None

            if data.headline or data.payoff_stat or data.subhead:
                entry["photo_banner"] = _render_photo_banner(
                    sc, frame_w - sc.sz(48), accent, data.payoff_stat, data.headline, data.subhead
                )

        # ---- BLOCK 4: QUICK STEPS (tools check + tiny first move + optional steps) ----
        elif scene.block == "quick_steps":
            assert isinstance(data, QuickStepsData)
            entry["headline"] = render_headline_lines(
                sc, theme, data.headline, accent, max_width=936, max_size=62, max_lines=2, highlight_last_line=False, family_override=headline_fam, card_style=card_style
            )
            speech_d = max(1.2, float(tl_sc.get("speech_dur", 3.0)))
            pad_b = float(tl_sc.get("speech_start", 0.0) - tl_sc.get("start", 0.0))

            # Build tools panel (with endowed-progress pre-checked Step 1 styling)
            if data.tools:
                entry["tools_panel"] = _render_tools_panel(
                    sc, theme, 936, data.tools, accent, endowed=preset.endowed_progress, card_style=card_style
                )
                entry["tools_t"] = find_word_time(tl_sc, data.tools[0].trigger_word, pad_b + 0.05)

            # Build tiny first move hero card
            entry["first_move_card"] = _render_first_move_card(sc, theme, 936, data.first_move.label, data.first_move.text, accent, card_style=card_style)
            entry["first_move_t"] = find_word_time(
                tl_sc, data.first_move.trigger_word, pad_b + (speech_d * 0.42 if data.tools else 0.12)
            )

            # Optional compact steps strip (Step 1 pre-checked endowed-progress styling)
            if data.steps:
                entry["steps_panel"] = _render_mini_steps_strip(
                    sc, theme, 936, data.steps, accent, endowed=True
                )
                entry["steps_t"] = pad_b + speech_d * 0.68

        # ---- BLOCK 5: ACTION CLOSE ----
        elif scene.block == "action_close":
            assert isinstance(data, ActionCloseData)
            entry["medallion"] = _render_icon_medallion(sc, theme, data.icon, accent, 168 if theme.is_dark else 152, card_style=card_style)
            if theme.is_dark and card_style != "beast_pop":
                entry["medallion_glow"] = make_glow_orb(sc.sz(380), accent, 0.34)
            if data.stat_badge:
                entry["stat_pill"] = render_pill(sc, theme, data.stat_badge, accent, font_size=26, height=58, dot=True, card_style=card_style)
            entry["headline"] = render_headline_lines(
                sc, theme, data.headline, accent,
                max_width=940,
                max_size=82 if card_style in ("beast_pop", "swiss_bold") else (90 if theme.is_dark else 74),
                max_lines=2,
                highlight_last_line=True,
                family_override=headline_fam,
                card_style=card_style,
            )
            entry["cta_card"] = _render_cta_card(sc, theme, 860, data.cta_text, accent, card_style=card_style)
            if data.subtext:
                sw = sc.sz(860)
                sub_fam = "mono" if card_style == "retro_terminal" else "sans"
                sf, slines = fit_wrapped_text(sub_fam, sc.font_px(28), "Medium", data.subtext, sw, max_lines=2, min_size=sc.font_px(19))
                lh = int(sf.size * 1.28)
                simg = Image.new("RGBA", (sw, lh * len(slines) + sc.sz(12)), (0, 0, 0, 0))
                sd = ImageDraw.Draw(simg)
                yy = sc.sz(6) + lh // 2
                for ln in slines:
                    sd.text((sw // 2, yy), ln, font=sf, fill=(*theme.text_muted, 245), anchor="mm")
                    yy += lh
                entry["subtext"] = simg

        assets[scene.id] = entry

    return assets


def _render_icon_medallion(
    sc: Scaler,
    theme: ThemePalette,
    icon_kind: str,
    accent: RGB,
    size_u: int,
    card_style: str = "default",
) -> Image.Image:
    sz = sc.sz(size_u)
    img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = sc.sz(8)
    if card_style == "beast_pop":
        sh = sc.sz(7)
        d.ellipse([pad + sh, pad + sh, sz - pad, sz - pad], fill=(8, 12, 26, 235))
        d.ellipse([pad, pad, sz - pad - sh, sz - pad - sh], fill=(*accent, 255), outline=(8, 12, 26, 255), width=max(3, sc.sz(5)))
        ic = make_icon(icon_kind, int((sz - sh) * 0.54), contrast_on(accent)[:3])
        cxy = (sz - sh) // 2
        img.alpha_composite(ic, (cxy - ic.width // 2, cxy - ic.height // 2))
        return img
    if card_style == "swiss_bold":
        d.rectangle([pad, pad, sz - pad, sz - pad], fill=(*accent, 255), outline=(18, 18, 20, 255), width=max(2, sc.sz(4)))
        ic = make_icon(icon_kind, int(sz * 0.54), (255, 255, 253))
        img.alpha_composite(ic, ((sz - ic.width) // 2, (sz - ic.height) // 2))
        return img
    if card_style == "retro_terminal":
        d.rectangle([pad, pad, sz - pad, sz - pad], fill=(6, 18, 10, 242), outline=(*accent, 225), width=max(2, sc.sz(3)))
        arm = sc.sz(22)
        bcol = (51, 255, 119, 245)
        lw = max(2, sc.sz(3))
        d.line([(pad, pad + arm), (pad, pad), (pad + arm, pad)], fill=bcol, width=lw)
        d.line([(sz - pad - arm, sz - pad), (sz - pad, sz - pad), (sz - pad, sz - pad - arm)], fill=bcol, width=lw)
        ic = make_icon(icon_kind, int(sz * 0.54), accent)
        img.alpha_composite(ic, ((sz - ic.width) // 2, (sz - ic.height) // 2))
        return img
    if card_style == "cozy_core":
        d.ellipse([pad, pad, sz - pad, sz - pad], fill=(255, 251, 244, 248), outline=(*accent, 180), width=max(2, sc.sz(3)))
        ic = make_icon(icon_kind, int(sz * 0.54), accent)
        img.alpha_composite(ic, ((sz - ic.width) // 2, (sz - ic.height) // 2))
        return _apply_cozy_soft_shadow(img, sc, (pad, pad, sz - pad, sz - pad), sz // 2)

    fill = (*accent, 28 if theme.is_dark else 22)
    d.ellipse([pad, pad, sz - pad, sz - pad], fill=fill, outline=(*accent, 170), width=max(2, sc.sz(3)))
    icon = make_icon(icon_kind, int(sz * 0.56), accent)
    img.alpha_composite(icon, ((sz - icon.width) // 2, (sz - icon.height) // 2))
    return img


def _render_photo_banner(
    sc: Scaler,
    width_px: int,
    accent: RGB,
    payoff_stat: str | None,
    headline: str | None,
    subhead: str | None,
) -> Image.Image:
    """Dark translucent overlay banner docked neatly at bottom of a photo frame."""
    pad_x = sc.sz(30)
    pad_y = sc.sz(22)
    inner_w = width_px - pad_x * 2

    stat_w = 0
    stat_font = None
    if payoff_stat:
        stat_font = fit_font("mono", sc.font_px(44), "Heavy", payoff_stat, int(inner_w * 0.36), min_size=sc.font_px(24))
        stat_w, _ = text_size(stat_font, payoff_stat)
        stat_w += sc.sz(34)

    text_max_w = inner_w - stat_w
    hl_font, hl_lines = (None, [])
    if headline:
        hl_font, hl_lines = fit_wrapped_text("sans", sc.font_px(40), "Black", headline, text_max_w, max_lines=2, min_size=sc.font_px(22))
    sub_font, sub_lines = (None, [])
    if subhead:
        sub_font, sub_lines = fit_wrapped_text("sans", sc.font_px(25), "Medium", subhead, text_max_w, max_lines=2, min_size=sc.font_px(16))

    text_h = 0
    if hl_font:
        text_h += int(hl_font.size * 1.18) * len(hl_lines)
    if sub_font:
        if text_h:
            text_h += sc.sz(8)
        text_h += int(sub_font.size * 1.24) * len(sub_lines)
    if stat_font:
        text_h = max(text_h, stat_font.size + sc.sz(12))

    bh = max(sc.sz(96), text_h + pad_y * 2)
    img = Image.new("RGBA", (width_px, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        [0, 0, width_px - 1, bh - 1],
        radius=sc.sz(26),
        fill=(10, 14, 22, 222),
        outline=(*accent, 175),
        width=max(1, sc.sz(2)),
    )

    tx = pad_x
    if stat_font and payoff_stat:
        d.text((tx, bh // 2), payoff_stat, font=stat_font, fill=(*accent, 255), anchor="lm")
        div_x = tx + stat_w - sc.sz(18)
        d.line([(div_x, sc.sz(22)), (div_x, bh - sc.sz(22))], fill=(*accent, 110), width=max(1, sc.sz(2)))
        tx += stat_w

    cur_y = (bh - text_h) // 2
    if hl_font:
        lh = int(hl_font.size * 1.18)
        for ln in hl_lines:
            d.text((tx, cur_y + lh // 2), ln, font=hl_font, fill=(248, 250, 252, 255), anchor="lm")
            cur_y += lh
    if sub_font:
        if hl_font:
            cur_y += sc.sz(6)
        lh = int(sub_font.size * 1.24)
        for ln in sub_lines:
            d.text((tx, cur_y + lh // 2), ln, font=sub_font, fill=(203, 213, 225, 240), anchor="lm")
            cur_y += lh

    return img


def _render_tools_panel(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    tools: list[Any],
    accent: RGB,
    endowed: bool = False,
    card_style: str = "default",
) -> Image.Image:
    w = sc.sz(width_u)
    row_h = sc.sz(68)
    header_h = sc.sz(54)
    pad_b = sc.sz(20)
    h = header_h + len(tools) * row_h + pad_b

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=28, strong=False, accent_bar=True, card_style=card_style)

    header_txt = "STEP 1 ✓  DIAGNOSED & TOOLS READY" if endowed else "TOOLS CHECK  ·  WITH SUBSTITUTES"
    hf = fit_font("mono", sc.font_px(20), "Bold", header_txt, w - sc.sz(84), min_size=sc.font_px(13))
    d.text((sc.sz(44), sc.sz(30)), header_txt, font=hf, fill=(*accent, 255), anchor="lm")
    d.line([(sc.sz(44), header_h), (w - sc.sz(34), header_h)], fill=theme.border_subtle, width=max(1, sc.sz(1)))

    y = header_h + row_h // 2
    for t in tools:
        # Small check circle (pre-checked checkmark fill when endowed progress is active)
        cx = sc.sz(56)
        r = sc.sz(12)
        if endowed:
            d.ellipse([cx - r, y - r, cx + r, y + r], fill=(*accent, 230), outline=(*accent, 255), width=max(1, sc.sz(2)))
            ink = contrast_on(accent)
            d.line(
                [(cx - sc.sz(5), y), (cx - sc.sz(1), y + sc.sz(4)), (cx + sc.sz(6), y - sc.sz(4))],
                fill=ink,
                width=max(2, sc.sz(2)),
                joint="curve",
            )
        else:
            d.ellipse([cx - r, y - r, cx + r, y + r], fill=(*accent, 42), outline=(*accent, 220), width=max(1, sc.sz(2)))
        tx = sc.sz(88)
        sub_txt = f"or {t.substitute}" if t.substitute else ""
        if sub_txt:
            sub_font = fit_font("mono", sc.font_px(19), "Medium", sub_txt, int(w * 0.42), min_size=sc.font_px(13))
            sw, _ = text_size(sub_font, sub_txt)
            pill_w = sw + sc.sz(24)
            pill_h = sc.sz(38)
            px = w - pill_w - sc.sz(28)
            py = y - pill_h // 2
            d.rounded_rectangle(
                [px, py, px + pill_w, py + pill_h],
                radius=pill_h // 2,
                fill=(*accent, 24 if theme.is_dark else 20),
                outline=(*accent, 105),
                width=max(1, sc.sz(1)),
            )
            d.text((px + pill_w // 2, y), sub_txt, font=sub_font, fill=(*theme.text_secondary, 255), anchor="mm")
            name_max_w = max(sc.sz(120), px - tx - sc.sz(18))
        else:
            name_max_w = w - tx - sc.sz(34)

        nf = fit_font("sans", sc.font_px(30), "Bold", t.name, name_max_w, min_size=sc.font_px(18))
        d.text((tx, y), t.name, font=nf, fill=(*theme.text_primary, 255), anchor="lm")
        y += row_h

    return img


def _render_first_move_card(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    label: str,
    text: str,
    accent: RGB,
    card_style: str = "default",
) -> Image.Image:
    w = sc.sz(width_u)
    pad_x = sc.sz(44)
    inner_w = w - pad_x * 2 - sc.sz(84)
    tf, lines = fit_wrapped_text("sans", sc.font_px(38), "Heavy", text, inner_w, max_lines=3, min_size=sc.font_px(22))
    lh = int(tf.size * 1.24)
    h = max(sc.sz(196), sc.sz(84) + lh * len(lines) + sc.sz(34))

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=32, strong=True, accent_bar=False, card_style=card_style)

    # Prominent icon on left
    icon_sz = sc.sz(72)
    ix = sc.sz(36)
    iy = (h - icon_sz) // 2
    d.rounded_rectangle(
        [ix, iy, ix + icon_sz, iy + icon_sz],
        radius=sc.sz(20),
        fill=(*accent, 235),
    )
    ink = contrast_on(accent)[:3]
    icon = make_icon("bolt", int(icon_sz * 0.62), ink)
    img.alpha_composite(icon, (ix + (icon_sz - icon.width) // 2, iy + (icon_sz - icon.height) // 2))

    tx = ix + icon_sz + sc.sz(28)
    lf = get_font("mono", sc.font_px(21), "Bold")
    label_y = sc.sz(42)
    d.text((tx, label_y), label.upper(), font=lf, fill=(*accent, 255), anchor="lm")

    ty = label_y + sc.sz(34) + lh // 2
    for ln in lines:
        d.text((tx, ty), ln, font=tf, fill=(*theme.text_primary, 255), anchor="lm")
        ty += lh

    return img


def _render_mini_steps_strip(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    steps: list[str],
    accent: RGB,
    endowed: bool = False,
) -> Image.Image:
    w = sc.sz(width_u)
    n = len(steps)
    gap = sc.sz(16)
    col_w = (w - gap * (n - 1)) // max(1, n)
    h = sc.sz(138)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    for i, st in enumerate(steps):
        x0 = i * (col_w + gap)
        x1 = x0 + col_w
        is_prechecked = endowed and i == 0
        fill_col = (*accent, 28 if theme.is_dark else 20) if is_prechecked else theme.surface
        out_col = (*accent, 175) if is_prechecked else theme.border_subtle
        d.rounded_rectangle(
            [x0, 0, x1 - 1, h - 1],
            radius=sc.sz(22),
            fill=fill_col,
            outline=out_col,
            width=max(1, sc.sz(2)),
        )
        step_label = "✓ STEP 1" if is_prechecked else f"STEP {i + 1}"
        nf = fit_font("mono", sc.font_px(20), "Bold", step_label, col_w - sc.sz(34), min_size=sc.font_px(13))
        d.text((x0 + sc.sz(18), sc.sz(28)), step_label, font=nf, fill=(*accent, 255), anchor="lm")
        sf, lines = fit_wrapped_text("sans", sc.font_px(24), "Bold", st, col_w - sc.sz(34), max_lines=2, min_size=sc.font_px(15))
        lh = int(sf.size * 1.2)
        sy = sc.sz(54) + lh // 2
        for ln in lines:
            d.text((x0 + sc.sz(18), sy), ln, font=sf, fill=(*theme.text_primary, 255), anchor="lm")
            sy += lh
    return img


def _render_cta_card(
    sc: Scaler,
    theme: ThemePalette,
    width_u: int,
    cta_text: str,
    accent: RGB,
    card_style: str = "default",
) -> Image.Image:
    w = sc.sz(width_u)
    pad_x = sc.sz(48)

    if card_style == "beast_pop":
        sh = sc.sz(9)
        tf, lines = fit_wrapped_text("sans", sc.font_px(40), "Black", cta_text.upper(), w - pad_x * 2 - sh, max_lines=2, min_size=sc.font_px(22))
        lh = int(tf.size * 1.24)
        h = max(sc.sz(116), lh * len(lines) + sc.sz(50)) + sh
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rad = (h - sh) // 2 if len(lines) == 1 else sc.sz(34)
        bw = max(3, sc.sz(5))
        d.rounded_rectangle([bw + sh, bw + sh, w - 1, h - 1], radius=rad, fill=(8, 12, 26, 240))
        d.rounded_rectangle([bw, bw, w - sh - 1, h - sh - 1], radius=rad, fill=(255, 230, 0, 255), outline=(8, 12, 26, 255), width=bw)
        y = (h - sh - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text(((w - sh) // 2, y), ln, font=tf, fill=(8, 12, 26, 255), anchor="mm")
            y += lh
        return img

    if card_style == "swiss_bold":
        tf, lines = fit_wrapped_text("sans", sc.font_px(38), "Black", cta_text.upper(), w - pad_x * 2 - sc.sz(26), max_lines=2, min_size=sc.font_px(22))
        lh = int(tf.size * 1.24)
        h = max(sc.sz(112), lh * len(lines) + sc.sz(48))
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, w - 1, h - 1], fill=(16, 16, 18, 255))
        d.rectangle([0, 0, sc.sz(22), h - 1], fill=(255, 77, 28, 255))
        y = (h - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text(((w + sc.sz(18)) // 2, y), ln, font=tf, fill=(255, 255, 253, 255), anchor="mm")
            y += lh
        return img

    if card_style == "retro_terminal":
        prompt_txt = f"[ > {cta_text.strip()} ]"
        tf, lines = fit_wrapped_text("mono", sc.font_px(34), "Bold", prompt_txt, w - pad_x * 2, max_lines=2, min_size=sc.font_px(20))
        lh = int(tf.size * 1.28)
        h = max(sc.sz(106), lh * len(lines) + sc.sz(46))
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        bw = max(2, sc.sz(3))
        d.rectangle([bw, bw, w - bw - 1, h - bw - 1], fill=(7, 22, 12, 248), outline=(255, 176, 0, 235), width=bw)
        arm = sc.sz(20)
        gcol = (51, 255, 119, 245)
        d.line([(bw, bw + arm), (bw, bw), (bw + arm, bw)], fill=gcol, width=bw)
        d.line([(w - bw - arm - 1, h - bw - 1), (w - bw - 1, h - bw - 1), (w - bw - 1, h - bw - arm - 1)], fill=gcol, width=bw)
        y = (h - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text((w // 2, y), ln, font=tf, fill=(255, 176, 0, 255), anchor="mm")
            y += lh
        return img

    if card_style == "cozy_core":
        tf, lines = fit_wrapped_text("serif", sc.font_px(38), "Bold", cta_text, w - pad_x * 2, max_lines=2, min_size=sc.font_px(22))
        lh = int(tf.size * 1.24)
        ins = sc.sz(10)
        h = max(sc.sz(116), lh * len(lines) + sc.sz(52)) + ins
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1 = ins, ins // 2, w - ins - 1, h - ins - sc.sz(4)
        rad = (y1 - y0) // 2 if len(lines) == 1 else sc.sz(34)
        d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=(217, 119, 87, 246), outline=(186, 94, 66, 220), width=max(1, sc.sz(2)))
        y = (y0 + y1 - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text((w // 2, y), ln, font=tf, fill=(255, 251, 245, 255), anchor="mm")
            y += lh
        return _apply_cozy_soft_shadow(img, sc, (x0, y0, x1, y1), rad)

    if theme.is_dark:
        # Sleek luminous obsidian glass CTA pill styled cleanly per dark-mode preset
        dot_reserve = sc.sz(38)
        tf, lines = fit_wrapped_text("sans", sc.font_px(36), "Heavy", cta_text, w - pad_x * 2 - dot_reserve, max_lines=2, min_size=sc.font_px(21))
        lh = int(tf.size * 1.24)
        h = max(sc.sz(104), lh * len(lines) + sc.sz(44))
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rad = sc.sz(20) if card_style == "cyber_blueprint" else (h // 2 if len(lines) == 1 else sc.sz(34))
        bw = max(2, sc.sz(3))
        if card_style == "forged_copper":
            fill_col = (24, 19, 22, 244)
            out_col = (246, 196, 83, 228)
            dot_col = (246, 196, 83)
        elif card_style == "cyber_blueprint":
            fill_col = (12, 26, 46, 244)
            out_col = (34, 211, 238, 225)
            dot_col = (246, 196, 83)
        elif card_style == "noir_cinema":
            fill_col = (22, 24, 32, 244)
            out_col = (214, 174, 96, 200)
            dot_col = (214, 174, 96)
        elif card_style == "neon_kinetic":
            fill_col = (14, 16, 26, 246)
            out_col = (*accent, 238)
            dot_col = (16, 235, 160)
        else:
            fill_col = (14, 24, 40, 242)
            out_col = (*accent, 215)
            dot_col = (16, 185, 129)
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill_col, outline=out_col, width=bw)
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(255, 255, 255, 88), width=max(1, sc.sz(1)))
        dr = max(5, sc.sz(10))
        dx = sc.sz(46)
        dy = h // 2
        d.ellipse([dx - dr - sc.sz(4), dy - dr - sc.sz(4), dx + dr + sc.sz(4), dy + dr + sc.sz(4)], fill=(*dot_col, 72))
        d.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(*dot_col, 255))
        tx_center = (w + sc.sz(22)) // 2
        y = (h - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text((tx_center, y), ln, font=tf, fill=(*theme.text_primary, 255), anchor="mm")
            y += lh
        return img

    tf, lines = fit_wrapped_text("sans", sc.font_px(40), "Heavy", cta_text, w - pad_x * 2, max_lines=2, min_size=sc.font_px(22))
    lh = int(tf.size * 1.24)
    h = max(sc.sz(116), lh * len(lines) + sc.sz(52))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2 if len(lines) == 1 else sc.sz(34), fill=(*accent, 242))
    ink = contrast_on(accent)
    y = (h - lh * len(lines)) // 2 + lh // 2
    for ln in lines:
        d.text((w // 2, y), ln, font=tf, fill=ink, anchor="mm")
        y += lh
    return img


# ---------------------------------------------------------------------------
# Per-frame foreground rendering for all 5 blocks
# ---------------------------------------------------------------------------
def draw_scene_content(
    canvas: Image.Image,
    tl_scene: dict[str, Any],
    assets: dict[str, dict[str, Any]],
    sc: Scaler,
    theme: ThemePalette,
    lt: float,
) -> None:
    sid = tl_scene["id"]
    a = assets[sid]
    block = a["block"]
    accent = a["accent"]
    cstyle = a.get("card_style", "default")
    is_beast = cstyle == "beast_pop"
    is_cozy = cstyle == "cozy_core"
    ovs = float(a.get("overshoot_strength", 0.8))
    dur = max(0.5, float(tl_scene["duration"]))
    # Start frame 1 mid-motion on first scene (zero dead blank start)
    t_eff = lt + (0.20 if a.get("is_first") else 0.0)

    if block == "hook":
        if "tiles" in a:
            # Prototype-grade Hook layout: Pill -> 2-line Hero Headline -> 2x2 Color Showcase Grid -> CTA pill
            if "pill" in a:
                p = a["pill"]
                composite_animated(canvas, p, (sc.w - p.width) // 2, sc.px(184), t_eff / 0.28, slide_y=sc.sz(20))
            hl = a["headline"]
            composite_animated(
                canvas, hl, (sc.w - hl.width) // 2, sc.px(258), (t_eff - 0.05) / 0.34,
                slide_y=sc.sz(32), scale_from=0.84 if is_beast else 0.96, overshoot=is_beast, overshoot_s=ovs,
            )
            for tile_img, tx, ty, start_t, t_acc in a["tiles"]:
                composite_animated(
                    canvas,
                    tile_img,
                    tx,
                    ty,
                    (t_eff - start_t) / (0.32 if is_beast else 0.36),
                    slide_y=sc.sz(48 if is_beast else (20 if is_cozy else 38)),
                    scale_from=0.76 if is_beast else (0.97 if is_cozy else 0.92),
                    overshoot=(theme.is_dark or is_beast) and not is_cozy,
                    bloom_color=t_acc if (theme.is_dark and not is_beast) else None,
                    overshoot_s=ovs,
                )
            n_rows = (len(a["tiles"]) + 1) // 2
            below_y = sc.px(492 + n_rows * 270 + 26)
            if "cta_pill" in a and below_y + a["cta_pill"].height <= sc.px(1310):
                cp = a["cta_pill"]
                composite_animated(
                    canvas,
                    cp,
                    (sc.w - cp.width) // 2,
                    below_y,
                    (t_eff - 0.95) / 0.34,
                    slide_y=sc.sz(24),
                    scale_from=0.84 if is_beast else 0.94,
                    overshoot=(theme.is_dark or is_beast) and not is_cozy,
                    overshoot_s=ovs,
                )
            elif "subhead" in a and below_y + a["subhead"].height <= sc.px(1310):
                sh = a["subhead"]
                composite_animated(canvas, sh, (sc.w - sh.width) // 2, below_y, (t_eff - 0.75) / 0.34, slide_y=sc.sz(20))
        else:
            y_cur = sc.px(184)
            if "pill" in a:
                p = a["pill"]
                composite_animated(canvas, p, (sc.w - p.width) // 2, y_cur, t_eff / 0.28, slide_y=sc.sz(18))
                y_cur += p.height + sc.sz(38)

            if "hero_stat" in a:
                hs = a["hero_stat"]
                pulse_sec = float(a.get("beat_pulse_sec", 0.0))
                if pulse_sec > 0.0 and t_eff > 0.40:
                    beat = (t_eff % pulse_sec) / pulse_sec
                    ps = 1.0 + 0.028 * (math.sin(beat * math.pi) ** 2)
                    pw = max(1, int(round(hs.width * ps)))
                    ph = max(1, int(round(hs.height * ps)))
                    hs_draw = hs.resize((pw, ph), Image.Resampling.BILINEAR)
                    composite_animated(
                        canvas,
                        hs_draw,
                        (sc.w - pw) // 2,
                        y_cur + (hs.height - ph) // 2,
                        (t_eff - 0.04) / 0.34,
                        slide_y=sc.sz(28),
                        scale_from=0.92,
                        overshoot=theme.is_dark,
                        bloom_color=accent if theme.is_dark else None,
                    )
                else:
                    composite_animated(
                        canvas,
                        hs,
                        (sc.w - hs.width) // 2,
                        y_cur,
                        (t_eff - 0.04) / 0.34,
                        slide_y=sc.sz(28),
                        scale_from=0.92,
                        overshoot=theme.is_dark,
                        bloom_color=accent if theme.is_dark else None,
                    )
                y_cur += hs.height + sc.sz(40)
            elif "icon_badge" in a:
                ib = a["icon_badge"]
                composite_animated(canvas, ib, (sc.w - ib.width) // 2, y_cur + sc.sz(16), (t_eff - 0.04) / 0.34, slide_y=sc.sz(22), scale_from=0.90)
                y_cur += ib.height + sc.sz(48)
            else:
                y_cur += sc.sz(90)

            hl = a["headline"]
            composite_animated(canvas, hl, (sc.w - hl.width) // 2, y_cur, (t_eff - 0.06) / 0.34, slide_y=sc.sz(28))
            y_cur += hl.height + sc.sz(28)

            if "subhead" in a:
                sh = a["subhead"]
                composite_animated(canvas, sh, (sc.w - sh.width) // 2, y_cur, (t_eff - 0.18) / 0.36, slide_y=sc.sz(22))
                y_cur += sh.height + sc.sz(36)

            if "chips" in a:
                chips = a["chips"]
                # Arrange chips in centered rows, clamping cleanly above caption zone
                rows: list[list[Image.Image]] = []
                cur_row: list[Image.Image] = []
                cur_w = 0
                gap = sc.sz(16)
                max_row_w = sc.sz(936)
                for ch in chips:
                    add_w = ch.width + (gap if cur_row else 0)
                    if cur_row and cur_w + add_w > max_row_w:
                        rows.append(cur_row)
                        cur_row = [ch]
                        cur_w = ch.width
                    else:
                        cur_row.append(ch)
                        cur_w += add_w
                if cur_row:
                    rows.append(cur_row)

                chip_idx = 0
                for row in rows:
                    rw = sum(c.width for c in row) + gap * (len(row) - 1)
                    cx = (sc.w - rw) // 2
                    if y_cur + row[0].height > sc.px(1310):
                        break
                    for ch in row:
                        composite_animated(canvas, ch, cx, y_cur, (t_eff - 0.28 - chip_idx * 0.08) / 0.30, slide_y=sc.sz(18), scale_from=0.92, overshoot=theme.is_dark)
                        cx += ch.width + gap
                        chip_idx += 1
                    y_cur += row[0].height + sc.sz(14)

    elif block == "card_stack":
        if "pill" in a:
            p = a["pill"]
            composite_animated(canvas, p, (sc.w - p.width) // 2, sc.px(178), t_eff / 0.28, slide_y=sc.sz(18))
        if "headline" in a:
            hl = a["headline"]
            composite_animated(canvas, hl, (sc.w - hl.width) // 2, sc.px(248), (t_eff - 0.05) / 0.34, slide_y=sc.sz(28))
        if "subhead" in a:
            sh = a["subhead"]
            composite_animated(canvas, sh, (sc.w - sh.width) // 2, a["subhead_y"], (t_eff - 0.12) / 0.32, slide_y=sc.sz(18))
        for card_img, cy, trig, card_accent in a["cards"]:
            composite_animated(
                canvas,
                card_img,
                sc.px(72),
                cy,
                (lt - trig) / (0.30 if is_beast else (0.44 if is_cozy else 0.36)),
                slide_y=sc.sz(52 if is_beast else (20 if is_cozy else (40 if theme.is_dark else 30))),
                scale_from=0.76 if is_beast else (0.97 if is_cozy else (0.94 if theme.is_dark else 0.95)),
                overshoot=(theme.is_dark or is_beast) and not is_cozy,
                bloom_color=card_accent if (theme.is_dark and not is_beast) else None,
                overshoot_s=ovs,
            )

    elif block == "photo_focus":
        if "pill" in a:
            p = a["pill"]
            composite_animated(canvas, p, (sc.w - p.width) // 2, sc.px(172), t_eff / 0.26, slide_y=sc.sz(14))

        fx, fy, fw, fh, rad = a["frame_rect"]
        mask = a["mask"]
        prog_frame = clamp(t_eff / 0.32)

        if a["mode"] == "before_after":
            before_img: Image.Image = a["before_img"]
            after_img: Image.Image = a["after_img"]
            ws = a["wipe_start_frac"] * dur
            we = a["wipe_end_frac"] * dur
            wipe_p = ease_in_out((lt - ws) / max(0.25, we - ws))
            split_x = int(round(fw * wipe_p))

            # Gentle Ken Burns creep on the revealed after-photo so post-wipe never feels frozen
            post_p = clamp((lt - ws) / max(0.5, dur - ws))
            after_zoom = 1.0 + min(0.05, float(a.get("ken_burns_zoom", 0.04))) * ease_in_out(post_p)
            acw = max(1, int(round(after_img.width / after_zoom)))
            ach = max(1, int(round(after_img.height / after_zoom)))
            ax0 = (after_img.width - acw) // 2
            ay0 = (after_img.height - ach) // 2
            after_frame = after_img.crop((ax0, ay0, ax0 + acw, ay0 + ach)).resize((fw, fh), Image.Resampling.BILINEAR)

            # Compose BEFORE base + AFTER revealed cleanly on left of wipe bar
            comp = before_img.copy()
            if split_x > 0:
                comp.paste(after_frame.crop((0, 0, split_x, fh)), (0, 0))
            comp_rgba = comp.convert("RGBA")
            cd = ImageDraw.Draw(comp_rgba)

            # Wipe divider line while actively wiping (brighter gleam on victory_wipe)
            if 0.01 < wipe_p < 0.99:
                is_victory = a.get("preset_name") == "victory_wipe"
                lw = max(3, sc.sz(7 if is_victory else 6))
                if is_victory:
                    cd.rectangle([split_x - lw * 2, 0, split_x + lw * 2, fh], fill=(*accent, 70))
                cd.rectangle([split_x - lw // 2, 0, split_x + lw // 2, fh], fill=(255, 255, 255, 248))
                cd.rectangle([split_x - lw - 2, 0, split_x - lw // 2, fh], fill=(*accent, 165))
                # Circular handle in middle
                hr = sc.sz(24)
                cd.ellipse([split_x - hr, fh // 2 - hr, split_x + hr, fh // 2 + hr], fill=(*accent, 245), outline=(255, 255, 255, 255), width=max(2, sc.sz(3)))

            # BEFORE / AFTER badges in top corners
            bf = get_font("mono", sc.font_px(22), "Bold")
            if wipe_p > 0.14:
                _draw_corner_tag(cd, sc, sc.sz(22), sc.sz(22), a["after_label"], accent, bf)
            if wipe_p < 0.86:
                tw, _ = text_size(bf, a["before_label"])
                pw = tw + sc.sz(34)
                _draw_corner_tag(cd, sc, fw - pw - sc.sz(22), sc.sz(22), a["before_label"], (148, 163, 184), bf)

            # Apply rounded mask + border
            framed = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
            framed.paste(comp_rgba, (0, 0), mask)
            ImageDraw.Draw(framed).rounded_rectangle([1, 1, fw - 2, fh - 2], radius=rad, outline=(*accent, 165), width=max(2, sc.sz(3)))
            composite_animated(canvas, framed, fx, fy, prog_frame, slide_y=sc.sz(22), scale_from=0.96)

            # Celebratory payoff banner pops in once wipe finishes
            if "photo_banner" in a:
                b = a["photo_banner"]
                ban_p = (lt - (we - 0.15)) / 0.34
                composite_animated(canvas, b, fx + (fw - b.width) // 2, fy + fh - b.height - sc.sz(24), ban_p, slide_y=sc.sz(26), scale_from=0.94)

        else:
            # Single photo with gentle Ken Burns zoom creep + optional soft focus highlight
            photo: Image.Image = a["photo_img"]
            kb = ease_in_out(clamp(lt / dur))
            kb_zoom = float(a.get("ken_burns_zoom", 0.06))
            zoom = 1.0 + kb_zoom * kb
            cw = int(round(photo.width / zoom))
            ch = int(round(photo.height / zoom))
            x0 = (photo.width - cw) // 2
            y0 = (photo.height - ch) // 2
            cropped = photo.crop((x0, y0, x0 + cw, y0 + ch)).resize((fw, fh), Image.Resampling.BILINEAR).convert("RGBA")

            hl_cfg = a.get("highlight")
            if hl_cfg:
                _apply_soft_highlight(cropped, sc, hl_cfg, accent, lt)

            framed = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
            framed.paste(cropped, (0, 0), mask)
            ImageDraw.Draw(framed).rounded_rectangle([1, 1, fw - 2, fh - 2], radius=rad, outline=(*accent, 145), width=max(2, sc.sz(3)))
            composite_animated(canvas, framed, fx, fy, prog_frame, slide_y=sc.sz(22), scale_from=0.96)

            if "photo_banner" in a:
                b = a["photo_banner"]
                composite_animated(canvas, b, fx + (fw - b.width) // 2, fy + fh - b.height - sc.sz(24), (t_eff - 0.16) / 0.34, slide_y=sc.sz(22), scale_from=0.95)

    elif block == "quick_steps":
        y_cur = sc.px(176)
        if "pill" in a:
            p = a["pill"]
            composite_animated(canvas, p, (sc.w - p.width) // 2, y_cur, t_eff / 0.28, slide_y=sc.sz(16))
            y_cur += p.height + sc.sz(22)

        hl = a["headline"]
        composite_animated(canvas, hl, (sc.w - hl.width) // 2, y_cur, (t_eff - 0.04) / 0.32, slide_y=sc.sz(22))
        y_cur += hl.height + sc.sz(26)

        if "tools_panel" in a:
            tp = a["tools_panel"]
            composite_animated(canvas, tp, sc.px(72), y_cur, (lt - a["tools_t"]) / 0.34, slide_y=sc.sz(24), scale_from=0.96)
            y_cur += tp.height + sc.sz(26)

        fm = a["first_move_card"]
        composite_animated(canvas, fm, sc.px(72), y_cur, (lt - a["first_move_t"]) / 0.36, slide_y=sc.sz(28), scale_from=0.94)
        y_cur += fm.height + sc.sz(24)

        if "steps_panel" in a and y_cur + a["steps_panel"].height <= sc.px(1318):
            sp = a["steps_panel"]
            composite_animated(canvas, sp, sc.px(72), y_cur, (lt - a["steps_t"]) / 0.36, slide_y=sc.sz(22), scale_from=0.96)

    elif block == "action_close":
        y_cur = sc.px(188)
        if "pill" in a:
            p = a["pill"]
            composite_animated(canvas, p, (sc.w - p.width) // 2, y_cur, t_eff / 0.28, slide_y=sc.sz(18))
            y_cur += p.height + sc.sz(46)

        med = a["medallion"]
        if "medallion_glow" in a:
            mg = a["medallion_glow"]
            composite_animated(
                canvas,
                mg,
                (sc.w - mg.width) // 2,
                y_cur + (med.height - mg.height) // 2,
                t_eff / 0.42,
                slide_y=0,
                scale_from=0.85,
            )
        pulse = 1.0 + 0.025 * math.sin(lt * 4.2)
        mw = max(1, int(round(med.width * pulse)))
        mh = max(1, int(round(med.height * pulse)))
        med_s = med.resize((mw, mh), Image.Resampling.BILINEAR)
        composite_animated(canvas, med_s, (sc.w - mw) // 2, y_cur + (med.height - mh) // 2, t_eff / 0.36, slide_y=sc.sz(22), scale_from=0.86, overshoot=theme.is_dark)
        y_cur += med.height + sc.sz(36)

        if "stat_pill" in a:
            sp = a["stat_pill"]
            composite_animated(canvas, sp, (sc.w - sp.width) // 2, y_cur, (t_eff - 0.08) / 0.32, slide_y=sc.sz(18), scale_from=0.92, overshoot=theme.is_dark)
            y_cur += sp.height + sc.sz(28)

        hl = a["headline"]
        composite_animated(canvas, hl, (sc.w - hl.width) // 2, y_cur, (t_eff - 0.12) / 0.34, slide_y=sc.sz(28))
        y_cur += hl.height + sc.sz(40)

        cta = a["cta_card"]
        composite_animated(
            canvas,
            cta,
            (sc.w - cta.width) // 2,
            y_cur,
            (t_eff - 0.22) / 0.36,
            slide_y=sc.sz(28),
            scale_from=0.92,
            overshoot=theme.is_dark,
            bloom_color=accent if theme.is_dark else None,
        )
        y_cur += cta.height + sc.sz(34)

        # Signature accent strip above subtext (tailored per visual world)
        if (theme.is_dark or cstyle in ("cozy_core", "swiss_bold")) and y_cur + sc.sz(26) <= sc.px(1290):
            dp = ease_out_cubic((t_eff - 0.30) / 0.32)
            if dp > 0.02:
                dot_ov = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
                dd = ImageDraw.Draw(dot_ov)
                if cstyle == "noir_cinema":
                    # Sleek editorial brushed-gold hairline rule
                    rw = int(round(sc.sz(180) * dp))
                    dd.line([(sc.w // 2 - rw, y_cur), (sc.w // 2 + rw, y_cur)], fill=(214, 174, 96, int(195 * dp)), width=max(1, sc.sz(2)))
                elif cstyle == "swiss_bold":
                    rw = int(round(sc.sz(180) * dp))
                    dd.rectangle([sc.w // 2 - rw, y_cur - sc.sz(3), sc.w // 2 + rw, y_cur + sc.sz(3)], fill=(255, 77, 28, int(245 * dp)))
                elif cstyle == "retro_terminal":
                    rw = int(round(sc.sz(190) * dp))
                    dd.rectangle([sc.w // 2 - rw, y_cur - sc.sz(2), sc.w // 2 + rw, y_cur + sc.sz(2)], fill=(51, 255, 119, int(215 * dp)))
                else:
                    if cstyle == "forged_copper":
                        dot_names = ("copper", "gold", "amber", "ivory")
                    elif cstyle == "cyber_blueprint":
                        dot_names = ("cyan", "gold", "cyan", "slate")
                    elif cstyle == "neon_kinetic":
                        dot_names = ("cyan", "coral", "emerald", "violet")
                    elif cstyle == "beast_pop":
                        dot_names = ("yellow", "hot_pink", "electric_blue", "lime")
                    elif cstyle == "cozy_core":
                        dot_names = ("warm_terracotta", "soft_sage", "caramel", "honey")
                    else:
                        dot_names = DARK_ACCENT_CYCLE
                    dots = [resolve_accent(theme, name)[0] for name in dot_names]
                    sp_d = sc.sz(42)
                    dr = max(4, sc.sz(8))
                    dx0 = sc.w // 2 - int((len(dots) - 1) * sp_d / 2)
                    for di, dcol in enumerate(dots):
                        dx = dx0 + di * sp_d
                        if cstyle == "beast_pop":
                            dd.ellipse([dx - dr - sc.sz(2), y_cur - dr - sc.sz(2), dx + dr + sc.sz(2), y_cur + dr + sc.sz(2)], fill=(8, 12, 26, int(245 * dp)))
                        dd.ellipse([dx - dr, y_cur - dr, dx + dr, y_cur + dr], fill=(*dcol, int(242 * dp)))
                canvas.alpha_composite(dot_ov)
                y_cur += sc.sz(30)

        if "subtext" in a and y_cur + a["subtext"].height <= sc.px(1320):
            st = a["subtext"]
            composite_animated(canvas, st, (sc.w - st.width) // 2, y_cur, (t_eff - 0.34) / 0.34, slide_y=sc.sz(18))


def _draw_corner_tag(
    d: ImageDraw.ImageDraw,
    sc: Scaler,
    x: int,
    y: int,
    label: str,
    accent: RGB,
    font: Any,
) -> None:
    tw, _ = text_size(font, label)
    pw = tw + sc.sz(34)
    ph = sc.sz(46)
    d.rounded_rectangle([x, y, x + pw, y + ph], radius=ph // 2, fill=(10, 14, 22, 215), outline=(*accent, 210), width=max(1, sc.sz(2)))
    d.text((x + pw // 2, y + ph // 2), label, font=font, fill=(248, 250, 252, 255), anchor="mm")


def _apply_soft_highlight(
    img: Image.Image,
    sc: Scaler,
    hl: dict[str, Any],
    accent: RGB,
    lt: float,
) -> None:
    """Soft radial focus highlight (gentle vignette outside focus region + subtle ring). No brittle arrows."""
    w, h = img.size
    cx = int(round(hl["cx"] * w))
    cy = int(round(hl["cy"] * h))
    r = int(round(hl["radius"] * min(w, h)))
    pulse = 1.0 + 0.03 * math.sin(lt * 4.5)
    rp = int(round(r * pulse))

    # Soft vignette outside focus circle
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    dim_frac = np.clip((dist - r * 0.85) / max(1.0, r * 0.85), 0.0, 1.0)
    dim_alpha = (dim_frac * 92.0 * clamp(lt / 0.45)).astype(np.uint8)
    dim_layer = np.zeros((h, w, 4), dtype=np.uint8)
    dim_layer[..., 3] = dim_alpha
    img.alpha_composite(Image.fromarray(dim_layer, "RGBA"))

    # Soft accent glow ring
    ring = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring)
    a_vis = int(220 * clamp(lt / 0.45))
    rd.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=(*accent, a_vis), width=max(2, sc.sz(5)))
    img.alpha_composite(ring)

    label = hl.get("label")
    if label:
        lf = fit_font("mono", sc.font_px(21), "Bold", label, w - sc.sz(60), min_size=sc.font_px(14))
        tw, _ = text_size(lf, label)
        pw = tw + sc.sz(28)
        ph = sc.sz(42)
        lx = clamp(cx - pw // 2, sc.sz(20), w - pw - sc.sz(20))
        ly = cy + rp + sc.sz(14)
        if ly + ph > h - sc.sz(180):
            ly = max(sc.sz(20), cy - rp - ph - sc.sz(14))
        ld = ImageDraw.Draw(img)
        ld.rounded_rectangle([lx, ly, lx + pw, ly + ph], radius=ph // 2, fill=(10, 14, 22, 220), outline=(*accent, 215), width=max(1, sc.sz(2)))
        ld.text((lx + pw // 2, ly + ph // 2), label, font=lf, fill=(248, 250, 252, 255), anchor="mm")


# ---------------------------------------------------------------------------
# Synchronized mobile-safe karaoke captions
# ---------------------------------------------------------------------------
def build_caption_chunks(words: list[dict[str, Any]], max_words: int = 4, max_chars: int = 24) -> list[dict[str, Any]]:
    chunks = []
    cur = []
    cur_len = 0
    for w in words:
        txt = w["text"]
        prev_ends = cur and cur[-1]["text"][-1] in ".!?:;—"
        if cur and (len(cur) >= max_words or cur_len + len(txt) + 1 > max_chars or prev_ends):
            chunks.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": cur})
            cur = []
            cur_len = 0
        cur.append(w)
        cur_len += len(txt) + 1
    if cur:
        chunks.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": cur})

    for i in range(len(chunks)):
        if i + 1 < len(chunks):
            gap = chunks[i + 1]["start"] - chunks[i]["end"]
            chunks[i]["display_end"] = chunks[i]["end"] + min(gap, 0.32)
        else:
            chunks[i]["display_end"] = chunks[i]["end"] + 0.42
    return chunks


def draw_captions(
    canvas: Image.Image,
    chunks: list[dict[str, Any]],
    t: float,
    accent: RGB,
    sc: Scaler,
    theme: ThemePalette,
    kinetic: bool = False,
    preset: StylePresetSpec | None = None,
) -> None:
    active_chunk = None
    active_chunk_idx = 0
    for c_idx, ch in enumerate(chunks):
        if ch["start"] - 0.05 <= t <= ch["display_end"]:
            active_chunk = ch
            active_chunk_idx = c_idx
            break
    if not active_chunk:
        return

    neon_mode = bool(preset and preset.neon_captions)
    cap_style = preset.caption_style if preset else "default"
    card_style = preset.card_style if preset else "default"
    words = active_chunk["words"]

    active_idx = len(words) - 1
    for i, w in enumerate(words):
        if t < w["end"] + 0.05:
            active_idx = i
            break

    # ---- WORLD 1: BEAST POP (HUGE chunky uppercase white + electric-yellow active word, thick black comic stroke, NO box) ----
    if cap_style == "beast_pop":
        up_words = [w["text"].upper() for w in words]
        font_sz = sc.font_px(76)
        min_sz = sc.font_px(36)
        space_w = sc.sz(26)
        max_text_w = sc.sz(900)
        font = get_font("sans", font_sz, "Black")
        while True:
            widths = [text_size(font, txt)[0] for txt in up_words]
            total_w = sum(widths) + space_w * max(0, len(up_words) - 1)
            if total_w <= max_text_w or font.size <= min_sz:
                break
            font = get_font("sans", font.size - 2, "Black")

        cap_cy = sc.px(1450)
        stroke_w = max(4, sc.sz(10))
        sh_dx, sh_dy = sc.sz(5), sc.sz(7)
        overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        cx = (sc.w - total_w) // 2
        for i, (w, txt, ww) in enumerate(zip(words, up_words, widths)):
            is_active = i == active_idx
            if is_active:
                dt = max(0.0, t - float(w["start"]))
                pop = math.sin(min(1.0, dt / 0.16) * math.pi)
                pop_dy = -int(round(sc.sz(14) * pop))
                big_font = get_font("sans", int(font.size * (1.10 + 0.08 * pop)), "Black")
                bw_txt, _ = text_size(big_font, txt)
                tx = cx + (ww - bw_txt) // 2
                ty = cap_cy + pop_dy
                od.text((tx + sh_dx, ty + sh_dy), txt, font=big_font, fill=(8, 12, 26, 240), anchor="lm", stroke_width=stroke_w, stroke_fill=(8, 12, 26, 240))
                od.text((tx, ty), txt, font=big_font, fill=(255, 230, 0, 255), anchor="lm", stroke_width=stroke_w, stroke_fill=(8, 12, 26, 255))
            else:
                od.text((cx + sh_dx, cap_cy + sh_dy), txt, font=font, fill=(8, 12, 26, 235), anchor="lm", stroke_width=stroke_w, stroke_fill=(8, 12, 26, 235))
                od.text((cx, cap_cy), txt, font=font, fill=(255, 255, 255, 255), anchor="lm", stroke_width=stroke_w, stroke_fill=(8, 12, 26, 255))
            cx += ww + space_w
        canvas.alpha_composite(overlay)
        return

    # ---- WORLD 2: COZY CORE (Warm oat-cream soft-shadow pill + espresso text + warm terracotta highlight) ----
    if cap_style == "cozy_core":
        font_sz = sc.font_px(48)
        min_sz = sc.font_px(28)
        space_w = sc.sz(18)
        max_text_w = sc.sz(840)
        font = get_font("serif", font_sz, "Bold")
        while True:
            widths = [text_size(font, w["text"])[0] for w in words]
            total_w = sum(widths) + space_w * max(0, len(words) - 1)
            if total_w <= max_text_w or font.size <= min_sz:
                break
            font = get_font("serif", font.size - 2, "Bold")

        cap_cy = sc.px(1458)
        pad_x, pad_y = sc.sz(44), sc.sz(26)
        box_w = min(sc.w - sc.sz(72), total_w + pad_x * 2)
        box_h = font.size + pad_y * 2 + sc.sz(10)
        bx0, by0 = (sc.w - box_w) // 2, cap_cy - box_h // 2

        sh_ov = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
        ImageDraw.Draw(sh_ov).rounded_rectangle(
            [bx0 + sc.sz(2), by0 + sc.sz(6), bx0 + box_w - sc.sz(2), by0 + box_h + sc.sz(6)],
            radius=box_h // 2,
            fill=(94, 66, 44, 62),
        )
        canvas.alpha_composite(sh_ov.filter(ImageFilter.GaussianBlur(radius=max(4, sc.sz(8)))))

        overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle(
            [bx0, by0, bx0 + box_w, by0 + box_h],
            radius=box_h // 2,
            fill=(255, 251, 244, 246),
            outline=(210, 186, 158, 225),
            width=max(1, sc.sz(2)),
        )
        cx = (sc.w - total_w) // 2
        pill_px, pill_py = sc.sz(14), sc.sz(10)
        hl_col = (217, 119, 87)  # warm terracotta highlight
        for i, (w, ww) in enumerate(zip(words, widths)):
            if i == active_idx:
                px0, py0 = cx - pill_px, cap_cy - font.size // 2 - pill_py
                px1, py1 = cx + ww + pill_px, cap_cy + font.size // 2 + pill_py + sc.sz(2)
                od.rounded_rectangle([px0, py0, px1, py1], radius=(py1 - py0) // 2, fill=(*hl_col, 245))
                od.text((cx, cap_cy), w["text"], font=font, fill=(255, 251, 245, 255), anchor="lm")
            else:
                col = (56, 41, 30, 245) if i < active_idx else (126, 102, 82, 225)
                od.text((cx, cap_cy), w["text"], font=font, fill=col, anchor="lm")
            cx += ww + space_w
        canvas.alpha_composite(overlay)
        return

    # ---- WORLD 3: SWISS BOLD (Sharp zero-radius jet-black ticker bar + international-orange square block) ----
    if cap_style == "swiss_bold":
        up_words = [w["text"].upper() for w in words]
        font_sz = sc.font_px(52)
        min_sz = sc.font_px(28)
        space_w = sc.sz(20)
        max_text_w = sc.sz(840)
        font = get_font("sans", font_sz, "Black")
        while True:
            widths = [text_size(font, txt)[0] for txt in up_words]
            total_w = sum(widths) + space_w * max(0, len(up_words) - 1)
            if total_w <= max_text_w or font.size <= min_sz:
                break
            font = get_font("sans", font.size - 2, "Black")

        cap_cy = sc.px(1455)
        pad_x, pad_y = sc.sz(46), sc.sz(26)
        box_w = min(sc.w - sc.sz(72), total_w + pad_x * 2)
        box_h = font.size + pad_y * 2 + sc.sz(10)
        bx0, by0 = (sc.w - box_w) // 2, cap_cy - box_h // 2

        overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rectangle([bx0, by0, bx0 + box_w, by0 + box_h], fill=(16, 16, 18, 250))
        od.rectangle([bx0, by0, bx0 + sc.sz(14), by0 + box_h], fill=(255, 77, 28, 255))
        cx = (sc.w - total_w) // 2 + sc.sz(4)
        pill_px, pill_py = sc.sz(12), sc.sz(10)
        for i, (txt, ww) in enumerate(zip(up_words, widths)):
            if i == active_idx:
                od.rectangle(
                    [cx - pill_px, cap_cy - font.size // 2 - pill_py, cx + ww + pill_px, cap_cy + font.size // 2 + pill_py + sc.sz(2)],
                    fill=(255, 77, 28, 255),
                )
                od.text((cx, cap_cy), txt, font=font, fill=(255, 255, 253, 255), anchor="lm")
            else:
                col = (255, 255, 253, 250) if i < active_idx else (190, 188, 184, 225)
                od.text((cx, cap_cy), txt, font=font, fill=col, anchor="lm")
            cx += ww + space_w
        canvas.alpha_composite(overlay)
        return

    # ---- WORLD 4: RETRO TERMINAL (CRT monospace command line `> words █` + phosphor-amber inverted block) ----
    if cap_style == "retro_terminal":
        font_sz = sc.font_px(44)
        min_sz = sc.font_px(24)
        space_w = sc.sz(18)
        prefix = "> "
        cursor_str = " █"
        max_text_w = sc.sz(840)
        font = get_font("mono", font_sz, "Bold")
        while True:
            pref_w = text_size(font, prefix)[0]
            cur_w = text_size(font, cursor_str)[0]
            widths = [text_size(font, w["text"])[0] for w in words]
            total_w = pref_w + sum(widths) + space_w * max(0, len(words) - 1) + cur_w
            if total_w <= max_text_w or font.size <= min_sz:
                break
            font = get_font("mono", font.size - 2, "Bold")

        cap_cy = sc.px(1455)
        pad_x, pad_y = sc.sz(38), sc.sz(26)
        box_w = min(sc.w - sc.sz(72), total_w + pad_x * 2)
        box_h = font.size + pad_y * 2 + sc.sz(10)
        bx0, by0 = (sc.w - box_w) // 2, cap_cy - box_h // 2

        overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rectangle([bx0, by0, bx0 + box_w, by0 + box_h], fill=(4, 12, 6, 246), outline=(51, 255, 119, 210), width=max(2, sc.sz(2)))
        cx = (sc.w - total_w) // 2
        od.text((cx, cap_cy), prefix, font=font, fill=(255, 176, 0, 255), anchor="lm")
        cx += pref_w
        pill_px, pill_py = sc.sz(8), sc.sz(8)
        for i, (w, ww) in enumerate(zip(words, widths)):
            if i == active_idx:
                od.rectangle(
                    [cx - pill_px, cap_cy - font.size // 2 - pill_py, cx + ww + pill_px, cap_cy + font.size // 2 + pill_py + sc.sz(2)],
                    fill=(255, 176, 0, 250),
                )
                od.text((cx, cap_cy), w["text"], font=font, fill=(5, 12, 7, 255), anchor="lm")
            else:
                col = (51, 255, 119, 250) if i < active_idx else (92, 186, 122, 220)
                od.text((cx, cap_cy), w["text"], font=font, fill=col, anchor="lm")
            cx += ww + space_w
        # Blinking CRT block cursor (2 Hz)
        if int(t * 4.0) % 2 == 0:
            od.text((cx, cap_cy), cursor_str, font=font, fill=(51, 255, 119, 255), anchor="lm")
        canvas.alpha_composite(overlay)
        return

    font_sz = sc.font_px(64 if neon_mode else (58 if kinetic else (54 if theme.is_dark else 50)))
    min_sz = sc.font_px(30)
    space_w = sc.sz(24 if neon_mode else (22 if kinetic else 18))
    max_text_w = sc.sz(850)

    weight = "Black" if neon_mode else "Heavy"
    font = get_font("sans", font_sz, weight)
    while True:
        widths = [text_size(font, w["text"])[0] for w in words]
        total_w = sum(widths) + space_w * max(0, len(words) - 1)
        if total_w <= max_text_w or font.size <= min_sz:
            break
        font = get_font("sans", font.size - 2, weight)

    cap_cy = sc.px(1438 if neon_mode else 1455)
    pad_x = sc.sz(46 if neon_mode else 42)
    pad_y = sc.sz(30 if neon_mode else (28 if kinetic else 26))
    box_w = min(sc.w - sc.sz(72), total_w + pad_x * 2)
    box_h = font.size + pad_y * 2 + sc.sz(12)
    bx0 = (sc.w - box_w) // 2
    by0 = cap_cy - box_h // 2

    active_accent = NEON_PILL_CYCLE[(active_chunk_idx + active_idx) % len(NEON_PILL_CYCLE)] if neon_mode else accent

    overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cap_rad = sc.sz(18 if card_style == "cyber_blueprint" else (22 if card_style == "noir_cinema" else 30))
    od.rounded_rectangle(
        [bx0, by0, bx0 + box_w, by0 + box_h],
        radius=cap_rad,
        fill=theme.caption_bg,
        outline=(*active_accent, 210 if neon_mode else (155 if kinetic else 128)),
        width=max(1, sc.sz(3 if neon_mode else 2)),
    )
    if theme.is_dark:
        rim_col = (246, 196, 83, 185) if card_style == "forged_copper" else (255, 255, 255, 72)
        od.line([(bx0 + cap_rad, by0 + max(1, sc.sz(2))), (bx0 + box_w - cap_rad, by0 + max(1, sc.sz(2)))], fill=rim_col, width=1)
    if card_style == "cyber_blueprint":
        arm = sc.sz(14)
        tcol = (246, 196, 83, 215)
        od.line([(bx0 + 2, by0 + arm), (bx0 + 2, by0 + 2), (bx0 + arm, by0 + 2)], fill=tcol, width=max(1, sc.sz(2)))
        od.line([(bx0 + box_w - arm, by0 + box_h - 2), (bx0 + box_w - 2, by0 + box_h - 2), (bx0 + box_w - 2, by0 + box_h - arm)], fill=tcol, width=max(1, sc.sz(2)))

    cx = (sc.w - total_w) // 2
    pill_px = sc.sz(16 if neon_mode else (12 if kinetic else 11))
    pill_py = sc.sz(13 if neon_mode else (11 if kinetic else 10))
    for i, (w, ww) in enumerate(zip(words, widths)):
        is_active = i == active_idx
        is_past = i < active_idx
        if is_active:
            pop_dy = 0
            extra_py = 0
            if kinetic or neon_mode:
                dt = max(0.0, t - float(w["start"]))
                pop = math.sin(min(1.0, dt / 0.14) * math.pi)
                pop_dy = -int(round(sc.sz(8 if neon_mode else 5) * pop))
                extra_py = int(round(sc.sz(4 if neon_mode else 3) * pop))
            px0 = cx - pill_px
            py0 = cap_cy + pop_dy - font.size // 2 - pill_py - extra_py
            px1 = cx + ww + pill_px
            py1 = cap_cy + pop_dy + font.size // 2 + pill_py + extra_py + sc.sz(2)
            if neon_mode:
                # Vivid neon halo around electric highlight pill
                od.rounded_rectangle(
                    [px0 - sc.sz(5), py0 - sc.sz(4), px1 + sc.sz(5), py1 + sc.sz(4)],
                    radius=sc.sz(18),
                    fill=(*active_accent, 74),
                )
            od.rounded_rectangle(
                [px0, py0, px1, py1],
                radius=sc.sz(16 if neon_mode else 14),
                fill=(*active_accent, 250 if neon_mode else (245 if kinetic else 240)),
            )
            od.text((cx, cap_cy + pop_dy), w["text"], font=font, fill=contrast_on(active_accent), anchor="lm")
        else:
            col = (*theme.caption_text, 248) if is_past else (*theme.caption_muted, 215)
            od.text((cx, cap_cy), w["text"], font=font, fill=col, anchor="lm")
        cx += ww + space_w

    canvas.alpha_composite(overlay)


# ---------------------------------------------------------------------------
# Segmented chapter progress bar & subtle footer chrome
# ---------------------------------------------------------------------------
def draw_chrome(
    canvas: Image.Image,
    sb: Storyboard,
    timeline: dict[str, Any],
    t: float,
    active_idx: int,
    accent: RGB,
    sc: Scaler,
    theme: ThemePalette,
    preset: StylePresetSpec | None = None,
) -> None:
    preset = preset or get_style_preset(sb.style_preset)
    ov = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    scenes = timeline["scenes"]
    n = len(scenes)
    bar_x0 = sc.px(72)
    bar_w = sc.w - sc.px(144)
    gap = sc.sz(12)
    endowed_offset = 1 if preset.endowed_progress else 0
    total_segs = n + endowed_offset
    seg_w = (bar_w - gap * max(0, total_segs - 1)) / max(1, total_segs)
    cstyle = preset.card_style
    bar_y = sc.px(82)
    bar_h = max(4, sc.sz(12 if cstyle == "beast_pop" else (10 if preset.kinetic_captions else 8)))
    bar_rad = 0 if cstyle in ("swiss_bold", "retro_terminal") else (bar_h // 2)

    if endowed_offset:
        # Pre-filled endowed progress segment (Step 1 already done before user starts)
        sx0 = int(bar_x0)
        sx1 = int(sx0 + seg_w)
        d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_rad, fill=(*accent, 230))

    for i, sc_t in enumerate(scenes):
        seg_i = i + endowed_offset
        sx0 = int(bar_x0 + seg_i * (seg_w + gap))
        sx1 = int(sx0 + seg_w)
        if cstyle == "beast_pop":
            d.rounded_rectangle([sx0 - sc.sz(2), bar_y - sc.sz(2), sx1 + sc.sz(2), bar_y + bar_h + sc.sz(2)], radius=bar_rad + sc.sz(2), fill=(8, 12, 26, 230))
        d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_rad, fill=theme.bar_track)
        if i < active_idx:
            d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_rad, fill=theme.bar_done)
        elif i == active_idx:
            frac = clamp((t - sc_t["start"]) / max(0.01, sc_t["duration"]))
            fx1 = int(sx0 + seg_w * frac)
            if fx1 > sx0 + bar_rad:
                d.rounded_rectangle([sx0, bar_y, fx1, bar_y + bar_h], radius=bar_rad, fill=(*accent, 255))

    mf = get_font("sans" if cstyle == "beast_pop" else "mono", sc.font_px(21 if cstyle == "beast_pop" else 20), "Black" if cstyle == "beast_pop" else "Bold")
    if preset.endowed_progress:
        label = f"TAU  ·  {sb.template.replace('_', ' ').upper()}  ·  STEP 1 ✓"
    elif cstyle == "cyber_blueprint":
        label = f"TAU // SPEC  ·  {sb.template.replace('_', ' ').upper()}"
    elif cstyle == "beast_pop":
        label = f"TAU // {sb.template.replace('_', ' ').upper()}"
    elif cstyle == "cozy_core":
        label = "TAU  ·  COZY STUDIO"
    elif cstyle == "swiss_bold":
        label = f"NO. {active_idx + 1:02d}  /  TAU SWISS EDITION"
    elif cstyle == "retro_terminal":
        blink = " █" if (int(t * 4.0) % 2 == 0) else ""
        label = f"[SYS://TAU · ONLINE]{blink}"
    else:
        label = f"TAU  ·  {sb.template.replace('_', ' ').upper()}"

    if cstyle == "beast_pop":
        d.text((sc.px(72), sc.px(122)), label, font=mf, fill=(255, 255, 255, 255), anchor="lm", stroke_width=max(2, sc.sz(3)), stroke_fill=(8, 12, 26, 255))
    elif cstyle == "retro_terminal":
        d.text((sc.px(72), sc.px(120)), label, font=mf, fill=(51, 255, 119, 240), anchor="lm")
    elif cstyle == "swiss_bold":
        d.text((sc.px(72), sc.px(120)), label, font=mf, fill=(18, 18, 20, 240), anchor="lm")
    else:
        d.text((sc.px(72), sc.px(120)), label, font=mf, fill=(*theme.text_muted, 225), anchor="lm")

    tot = float(timeline["total_duration"])
    clock_str = f"0:{int(t):02d} / 0:{int(round(tot)):02d}"
    if cstyle == "beast_pop":
        d.text((sc.w - sc.px(72), sc.px(122)), clock_str, font=mf, fill=(255, 230, 0, 255), anchor="rm", stroke_width=max(2, sc.sz(3)), stroke_fill=(8, 12, 26, 255))
    elif cstyle == "retro_terminal":
        d.text((sc.w - sc.px(72), sc.px(120)), f"[{clock_str}]", font=mf, fill=(255, 176, 0, 235), anchor="rm")
    else:
        d.text((sc.w - sc.px(72), sc.px(120)), clock_str, font=mf, fill=(*theme.text_secondary, 225), anchor="rm")

    # Subtle bottom progress bar + footer
    prog = clamp(t / max(0.01, tot))
    fy = sc.px(1734)
    fh = max(2, sc.sz(6 if cstyle == "beast_pop" else 4))
    frad = 0 if cstyle in ("swiss_bold", "retro_terminal") else (fh // 2)
    d.rounded_rectangle([bar_x0, fy, sc.w - bar_x0, fy + fh], radius=frad, fill=theme.bar_track)
    d.rounded_rectangle([bar_x0, fy, bar_x0 + int(bar_w * prog), fy + fh], radius=frad, fill=(*accent, 215 if cstyle in ("beast_pop", "swiss_bold", "retro_terminal") else 165))
    footer = sb.footer_label or f"TAU SHORT  ·  {sb.title.upper()[:38]}"
    ff = fit_font("sans" if cstyle == "beast_pop" else "mono", sc.font_px(19), "Black" if cstyle == "beast_pop" else "Medium", footer, bar_w, min_size=sc.font_px(12))
    if cstyle == "beast_pop":
        d.text((sc.w // 2, sc.px(1768)), footer, font=ff, fill=(255, 255, 255, 245), anchor="mm", stroke_width=max(2, sc.sz(3)), stroke_fill=(8, 12, 26, 240))
    else:
        d.text((sc.w // 2, sc.px(1768)), footer, font=ff, fill=(*theme.text_muted, 215 if cstyle in ("swiss_bold", "retro_terminal", "cozy_core") else 185), anchor="mm")

    canvas.alpha_composite(ov)
