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
) -> None:
    rad = sc.sz(radius)
    bw = max(1, sc.sz(2))
    fill = theme.surface_strong if strong else theme.surface
    outline = (*accent, 175 if theme.is_dark else 160) if strong else (
        (*accent, 128) if theme.is_dark else theme.border_subtle
    )
    d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=fill, outline=outline, width=bw)
    if theme.is_dark:
        # Crisp dual-layer top specular rim highlight (vibrant accent rim + subtle white glass sheen)
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(*accent, 210 if strong else 185), width=bw)
        d.line([(rad + sc.sz(8), bw + 1 + bw), (w - rad - sc.sz(8), bw + 1 + bw)], fill=(255, 255, 255, 58), width=max(1, sc.sz(1)))
    if accent_bar:
        bx0 = sc.sz(14)
        bx1 = sc.sz(22)
        by0 = sc.sz(26)
        by1 = max(by0 + sc.sz(12), h - sc.sz(26))
        if theme.is_dark:
            # Subtle vertical glow halo around the left accent bar
            d.rounded_rectangle(
                [bx0 - sc.sz(3), by0 - sc.sz(3), bx1 + sc.sz(4), by1 + sc.sz(3)],
                radius=max(3, sc.sz(6)),
                fill=(*accent, 42),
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
) -> Image.Image:
    w, h = sc.sz(width_u), sc.sz(height_u)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=30, strong=False, accent_bar=True)

    # Icon tile (larger, luminous glass tile matching prototype craft)
    tile_sz = min(sc.sz(104), h - sc.sz(44))
    tile_x = sc.sz(46)
    tile_y = (h - tile_sz) // 2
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
    icon = make_icon(icon_kind, int(tile_sz * 0.68), accent)
    img.alpha_composite(icon, (tile_x + (tile_sz - icon.width) // 2, tile_y + (tile_sz - icon.height) // 2))

    text_x = tile_x + tile_sz + sc.sz(30)
    right_reserve = sc.sz(34)
    badge_font = None
    badge_w = 0
    if badge:
        badge_font = fit_font("mono", sc.font_px(20), "Bold", badge, sc.sz(210), min_size=sc.font_px(13))
        badge_w, _ = text_size(badge_font, badge)
        right_reserve = badge_w + sc.sz(66)

    max_tw = max(sc.sz(120), w - text_x - right_reserve)
    title_max_sz = sc.font_px(40 if height_u >= 182 else 36)
    sub_max_sz = sc.font_px(27 if height_u >= 182 else 24)

    tf = fit_font("sans", title_max_sz, "Bold", title, max_tw, min_size=sc.font_px(20))
    if subtitle.strip():
        sf, sub_lines = fit_wrapped_text("sans", sub_max_sz, "Medium", subtitle.strip(), max_tw, max_lines=2, min_size=sc.font_px(16))
        sub_lh = int(sf.size * 1.24)
        block_h = tf.size + sc.sz(10) + sub_lh * len(sub_lines)
        ty = (h - block_h) // 2 + tf.size // 2
        d.text((text_x, ty), title, font=tf, fill=(*theme.text_primary, 255), anchor="lm")
        sy = ty + tf.size // 2 + sc.sz(10) + sub_lh // 2
        for ln in sub_lines:
            d.text((text_x, sy), ln, font=sf, fill=(*theme.text_secondary, 240), anchor="lm")
            sy += sub_lh
    else:
        d.text((text_x, h // 2), title, font=tf, fill=(*theme.text_primary, 255), anchor="lm")

    if badge and badge_font is not None:
        bc = badge_accent or accent
        bpw = badge_w + sc.sz(28)
        bph = sc.sz(38)
        bx = w - bpw - sc.sz(24)
        by = (h - bph) // 2
        d.rounded_rectangle(
            [bx, by, bx + bpw, by + bph],
            radius=bph // 2,
            fill=(*bc, 38 if theme.is_dark else 26),
            outline=(*bc, 160),
            width=max(1, sc.sz(2)),
        )
        d.text((bx + bpw // 2, by + bph // 2), badge, font=badge_font, fill=(*bc, 255), anchor="mm")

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
) -> Image.Image:
    """2x2 glassmorphic showcase tile for Hook scenes (matches prototype visual polish)."""
    w, h = sc.sz(width_u), sc.sz(height_u)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=32, strong=False, accent_bar=False)

    # Top-left icon tile
    tile_sz = sc.sz(84)
    tx, ty = sc.sz(30), sc.sz(28)
    d.rounded_rectangle(
        [tx, ty, tx + tile_sz, ty + tile_sz],
        radius=sc.sz(22),
        fill=(*accent, 34 if theme.is_dark else 24),
        outline=(*accent, 120),
        width=max(1, sc.sz(2)),
    )
    icon = make_icon(icon_kind, int(tile_sz * 0.68), accent)
    img.alpha_composite(icon, (tx + (tile_sz - icon.width) // 2, ty + (tile_sz - icon.height) // 2))

    # Vibrant accent dot top-right
    dr = max(4, sc.sz(8))
    dx, dy = w - sc.sz(36), sc.sz(42)
    d.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(*accent, 240))

    # Crisp Heavy title + mono accent subtitle
    max_tw = w - sc.sz(60)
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
    headline_fam = "serif" if preset.serif_headlines else None
    assets: dict[str, dict[str, Any]] = {}
    tl_by_id = {s["id"]: s for s in timeline["scenes"]}
    total_scenes = len(sb.scenes)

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
            entry["pill"] = render_pill(sc, theme, badge_text, accent)

        # ---- BLOCK 1: HOOK ----
        if scene.block == "hook":
            assert isinstance(data, HookData)
            if data.tiles:
                # Prototype-grade 2-line hero headline + colorful 2x2 glassmorphic showcase grid
                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=940,
                    max_size=76,
                    max_lines=2,
                    highlight_last_line=True,
                    family_override=headline_fam,
                )
                tiles_built = []
                for i, tile in enumerate(data.tiles[:4]):
                    t_acc_name = tile.accent or (DARK_ACCENT_CYCLE[i % len(DARK_ACCENT_CYCLE)] if theme.is_dark else None)
                    t_acc = resolve_accent(theme, t_acc_name)[0] if t_acc_name else accent
                    tile_img = _render_grid_tile(sc, theme, 452, 242, tile.title, tile.subtitle, tile.icon, t_acc)
                    col = i % 2
                    row = i // 2
                    tx_u = 72 if col == 0 else 556
                    ty_u = 492 + row * 270
                    tiles_built.append((tile_img, sc.px(tx_u), sc.px(ty_u), 0.16 + i * 0.22, t_acc))
                entry["tiles"] = tiles_built
                if data.cta_pill:
                    entry["cta_pill"] = render_pill(sc, theme, data.cta_pill, accent, font_size=24, height=62, dot=False, max_width=900)
                elif data.subhead:
                    sw = sc.sz(880)
                    sf, slines = fit_wrapped_text("sans", sc.font_px(32), "Medium", data.subhead, sw, max_lines=2, min_size=sc.font_px(20))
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
                    _draw_card_box(hd, sc, theme, hw, hh, accent, radius=34, strong=True, accent_bar=False)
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
                    entry["hero_stat"] = hero
                elif data.icon:
                    entry["icon_badge"] = _render_icon_medallion(sc, theme, data.icon, accent, 146)

                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=936,
                    max_size=78 if not data.hero_stat else 72,
                    max_lines=3,
                    highlight_last_line=True,
                    family_override=headline_fam,
                )

                if data.subhead:
                    sw = sc.sz(880)
                    sf, slines = fit_wrapped_text("sans", sc.font_px(36), "Medium", data.subhead, sw, max_lines=3, min_size=sc.font_px(22))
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
                        ch_acc = resolve_accent(theme, DARK_ACCENT_CYCLE[ci % len(DARK_ACCENT_CYCLE)])[0] if theme.is_dark else accent
                        chips_imgs.append(render_pill(sc, theme, ch, ch_acc, font_size=23, height=52, dot=True, max_width=440))
                    entry["chips"] = chips_imgs

        # ---- BLOCK 2: CARD STACK ----
        elif scene.block == "card_stack":
            assert isinstance(data, CardStackData)
            if data.headline:
                entry["headline"] = render_headline_lines(
                    sc, theme, data.headline, accent,
                    max_width=936,
                    max_size=70 if theme.is_dark else 64,
                    max_lines=2,
                    highlight_last_line=True,
                    family_override=headline_fam,
                )
            hl_h_u = int(round(entry["headline"].height / sc.scale)) if "headline" in entry else 0
            top_u = (248 + hl_h_u + 26) if data.headline else 270
            if data.subhead:
                sw = sc.sz(880)
                sf, slines = fit_wrapped_text("sans", sc.font_px(28), "Medium", data.subhead, sw, max_lines=1, min_size=sc.font_px(19))
                simg = Image.new("RGBA", (sw, int(sf.size * 1.35)), (0, 0, 0, 0))
                ImageDraw.Draw(simg).text((sw // 2, simg.height // 2), slines[0], font=sf, fill=(*theme.text_muted, 240), anchor="mm")
                entry["subhead"] = simg
                entry["subhead_y"] = sc.px(top_u - 12)
                top_u += int(round(simg.height / sc.scale)) + 16
            top_u = max(top_u, 444 if data.headline else 270)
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
                else:
                    card_accent = accent
                badge_acc = resolve_accent(theme, c.badge_accent)[0] if c.badge_accent else card_accent
                card_img = _render_feature_card(
                    sc, theme, 936, card_h_u, c.title, c.subtitle, c.icon, card_accent, badge=c.badge, badge_accent=badge_acc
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
                sc, theme, data.headline, accent, max_width=936, max_size=62, max_lines=2, highlight_last_line=False, family_override=headline_fam
            )
            speech_d = max(1.2, float(tl_sc.get("speech_dur", 3.0)))
            pad_b = float(tl_sc.get("speech_start", 0.0) - tl_sc.get("start", 0.0))

            # Build tools panel (with endowed-progress pre-checked Step 1 styling)
            if data.tools:
                entry["tools_panel"] = _render_tools_panel(
                    sc, theme, 936, data.tools, accent, endowed=preset.endowed_progress
                )
                entry["tools_t"] = find_word_time(tl_sc, data.tools[0].trigger_word, pad_b + 0.05)

            # Build tiny first move hero card
            entry["first_move_card"] = _render_first_move_card(sc, theme, 936, data.first_move.label, data.first_move.text, accent)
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
            entry["medallion"] = _render_icon_medallion(sc, theme, data.icon, accent, 168 if theme.is_dark else 152)
            if theme.is_dark:
                entry["medallion_glow"] = make_glow_orb(sc.sz(380), accent, 0.34)
            if data.stat_badge:
                entry["stat_pill"] = render_pill(sc, theme, data.stat_badge, accent, font_size=26, height=58, dot=True)
            entry["headline"] = render_headline_lines(
                sc, theme, data.headline, accent,
                max_width=940,
                max_size=90 if theme.is_dark else 74,
                max_lines=2,
                highlight_last_line=True,
                family_override=headline_fam,
            )
            entry["cta_card"] = _render_cta_card(sc, theme, 860, data.cta_text, accent)
            if data.subtext:
                sw = sc.sz(860)
                sf, slines = fit_wrapped_text("sans", sc.font_px(28), "Medium", data.subtext, sw, max_lines=2, min_size=sc.font_px(19))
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


def _render_icon_medallion(sc: Scaler, theme: ThemePalette, icon_kind: str, accent: RGB, size_u: int) -> Image.Image:
    sz = sc.sz(size_u)
    img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = sc.sz(6)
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
) -> Image.Image:
    w = sc.sz(width_u)
    row_h = sc.sz(68)
    header_h = sc.sz(54)
    pad_b = sc.sz(20)
    h = header_h + len(tools) * row_h + pad_b

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=28, strong=False, accent_bar=True)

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
) -> Image.Image:
    w = sc.sz(width_u)
    pad_x = sc.sz(44)
    inner_w = w - pad_x * 2 - sc.sz(84)
    tf, lines = fit_wrapped_text("sans", sc.font_px(38), "Heavy", text, inner_w, max_lines=3, min_size=sc.font_px(22))
    lh = int(tf.size * 1.24)
    h = max(sc.sz(196), sc.sz(84) + lh * len(lines) + sc.sz(34))

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_card_box(d, sc, theme, w, h, accent, radius=32, strong=True, accent_bar=False)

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
) -> Image.Image:
    w = sc.sz(width_u)
    pad_x = sc.sz(48)
    if theme.is_dark:
        # Sleek luminous obsidian glass CTA pill with glowing accent rim & emerald live dot
        dot_reserve = sc.sz(38)
        tf, lines = fit_wrapped_text("sans", sc.font_px(36), "Heavy", cta_text, w - pad_x * 2 - dot_reserve, max_lines=2, min_size=sc.font_px(21))
        lh = int(tf.size * 1.24)
        h = max(sc.sz(104), lh * len(lines) + sc.sz(44))
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rad = h // 2 if len(lines) == 1 else sc.sz(34)
        bw = max(2, sc.sz(3))
        d.rounded_rectangle([bw, bw, w - bw - 1, h - bw - 1], radius=rad, fill=(14, 24, 40, 242), outline=(*accent, 215), width=bw)
        d.line([(rad, bw + 1), (w - rad, bw + 1)], fill=(255, 255, 255, 85), width=max(1, sc.sz(1)))
        # Emerald live dot on left
        dr = max(5, sc.sz(10))
        dx = sc.sz(46)
        dy = h // 2
        emerald = (16, 185, 129)
        d.ellipse([dx - dr - sc.sz(4), dy - dr - sc.sz(4), dx + dr + sc.sz(4), dy + dr + sc.sz(4)], fill=(*emerald, 68))
        d.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(*emerald, 255))
        tx_center = (w + sc.sz(22)) // 2
        y = (h - lh * len(lines)) // 2 + lh // 2
        for ln in lines:
            d.text((tx_center, y), ln, font=tf, fill=(248, 250, 252, 255), anchor="mm")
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
            composite_animated(canvas, hl, (sc.w - hl.width) // 2, sc.px(258), (t_eff - 0.05) / 0.34, slide_y=sc.sz(32))
            for tile_img, tx, ty, start_t, t_acc in a["tiles"]:
                composite_animated(
                    canvas,
                    tile_img,
                    tx,
                    ty,
                    (t_eff - start_t) / 0.36,
                    slide_y=sc.sz(38),
                    scale_from=0.92,
                    overshoot=theme.is_dark,
                    bloom_color=t_acc if theme.is_dark else None,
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
                    scale_from=0.94,
                    overshoot=theme.is_dark,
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
                (lt - trig) / 0.36,
                slide_y=sc.sz(40 if theme.is_dark else 30),
                scale_from=0.94 if theme.is_dark else 0.95,
                overshoot=theme.is_dark,
                bloom_color=card_accent if theme.is_dark else None,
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

        # Signature 4-color accent dots strip above subtext in dark_glass
        if theme.is_dark and y_cur + sc.sz(26) <= sc.px(1290):
            dp = ease_out_cubic((t_eff - 0.30) / 0.32)
            if dp > 0.02:
                dot_ov = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
                dd = ImageDraw.Draw(dot_ov)
                dots = [resolve_accent(theme, name)[0] for name in DARK_ACCENT_CYCLE]
                sp_d = sc.sz(42)
                dr = max(4, sc.sz(8))
                dx0 = sc.w // 2 - int((len(dots) - 1) * sp_d / 2)
                for di, dcol in enumerate(dots):
                    dx = dx0 + di * sp_d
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
) -> None:
    active_chunk = None
    for ch in chunks:
        if ch["start"] - 0.05 <= t <= ch["display_end"]:
            active_chunk = ch
            break
    if not active_chunk:
        return

    words = active_chunk["words"]
    font_sz = sc.font_px(58 if kinetic else (54 if theme.is_dark else 50))
    min_sz = sc.font_px(30)
    space_w = sc.sz(22 if kinetic else 18)
    max_text_w = sc.sz(850)

    font = get_font("sans", font_sz, "Heavy")
    while True:
        widths = [text_size(font, w["text"])[0] for w in words]
        total_w = sum(widths) + space_w * max(0, len(words) - 1)
        if total_w <= max_text_w or font.size <= min_sz:
            break
        font = get_font("sans", font.size - 2, "Heavy")

    cap_cy = sc.px(1455)
    pad_x = sc.sz(42)
    pad_y = sc.sz(28 if kinetic else 26)
    box_w = min(sc.w - sc.sz(76), total_w + pad_x * 2)
    box_h = font.size + pad_y * 2 + sc.sz(12)
    bx0 = (sc.w - box_w) // 2
    by0 = cap_cy - box_h // 2

    overlay = Image.new("RGBA", (sc.w, sc.h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cap_rad = sc.sz(30)
    od.rounded_rectangle(
        [bx0, by0, bx0 + box_w, by0 + box_h],
        radius=cap_rad,
        fill=theme.caption_bg,
        outline=(*accent, 155 if kinetic else 118),
        width=max(1, sc.sz(2)),
    )
    if theme.is_dark:
        od.line([(bx0 + cap_rad, by0 + max(1, sc.sz(2))), (bx0 + box_w - cap_rad, by0 + max(1, sc.sz(2)))], fill=(255, 255, 255, 62), width=1)

    active_idx = len(words) - 1
    for i, w in enumerate(words):
        if t < w["end"] + 0.05:
            active_idx = i
            break

    cx = (sc.w - total_w) // 2
    pill_px = sc.sz(12 if kinetic else 11)
    pill_py = sc.sz(11 if kinetic else 10)
    for i, (w, ww) in enumerate(zip(words, widths)):
        is_active = i == active_idx
        is_past = i < active_idx
        if is_active:
            pop_dy = 0
            extra_py = 0
            if kinetic:
                dt = max(0.0, t - float(w["start"]))
                pop = math.sin(min(1.0, dt / 0.14) * math.pi)
                pop_dy = -int(round(sc.sz(5) * pop))
                extra_py = int(round(sc.sz(3) * pop))
            od.rounded_rectangle(
                [
                    cx - pill_px,
                    cap_cy + pop_dy - font.size // 2 - pill_py - extra_py,
                    cx + ww + pill_px,
                    cap_cy + pop_dy + font.size // 2 + pill_py + extra_py + sc.sz(2),
                ],
                radius=sc.sz(14),
                fill=(*accent, 245 if kinetic else 240),
            )
            od.text((cx, cap_cy + pop_dy), w["text"], font=font, fill=contrast_on(accent), anchor="lm")
        else:
            col = (*theme.caption_text, 245) if is_past else (*theme.caption_muted, 215)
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
    bar_y = sc.px(82)
    bar_h = max(4, sc.sz(10 if preset.kinetic_captions else 8))

    if endowed_offset:
        # Pre-filled endowed progress segment (Step 1 already done before user starts)
        sx0 = int(bar_x0)
        sx1 = int(sx0 + seg_w)
        d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_h // 2, fill=(*accent, 230))

    for i, sc_t in enumerate(scenes):
        seg_i = i + endowed_offset
        sx0 = int(bar_x0 + seg_i * (seg_w + gap))
        sx1 = int(sx0 + seg_w)
        d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_h // 2, fill=theme.bar_track)
        if i < active_idx:
            d.rounded_rectangle([sx0, bar_y, sx1, bar_y + bar_h], radius=bar_h // 2, fill=theme.bar_done)
        elif i == active_idx:
            frac = clamp((t - sc_t["start"]) / max(0.01, sc_t["duration"]))
            fx1 = int(sx0 + seg_w * frac)
            if fx1 > sx0 + bar_h // 2:
                d.rounded_rectangle([sx0, bar_y, fx1, bar_y + bar_h], radius=bar_h // 2, fill=(*accent, 255))

    mf = get_font("mono", sc.font_px(20), "Bold")
    if preset.endowed_progress:
        label = f"TAU  ·  {sb.template.replace('_', ' ').upper()}  ·  STEP 1 ✓"
    else:
        label = f"TAU  ·  {sb.template.replace('_', ' ').upper()}"
    d.text((sc.px(72), sc.px(120)), label, font=mf, fill=(*theme.text_muted, 225), anchor="lm")
    tot = float(timeline["total_duration"])
    clock_str = f"0:{int(t):02d} / 0:{int(round(tot)):02d}"
    d.text((sc.w - sc.px(72), sc.px(120)), clock_str, font=mf, fill=(*theme.text_secondary, 225), anchor="rm")

    # Subtle bottom progress bar + footer
    prog = clamp(t / max(0.01, tot))
    fy = sc.px(1734)
    fh = max(2, sc.sz(4))
    d.rounded_rectangle([bar_x0, fy, sc.w - bar_x0, fy + fh], radius=fh // 2, fill=theme.bar_track)
    d.rounded_rectangle([bar_x0, fy, bar_x0 + int(bar_w * prog), fy + fh], radius=fh // 2, fill=(*accent, 165))
    footer = sb.footer_label or f"TAU SHORT  ·  {sb.title.upper()[:38]}"
    ff = fit_font("mono", sc.font_px(19), "Medium", footer, bar_w, min_size=sc.font_px(12))
    d.text((sc.w // 2, sc.px(1768)), footer, font=ff, fill=(*theme.text_muted, 185), anchor="mm")

    canvas.alpha_composite(ov)
