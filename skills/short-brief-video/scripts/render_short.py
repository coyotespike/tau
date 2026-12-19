#!/usr/bin/env python3
"""
Reusable local Python Shorts renderer CLI (`short-brief-video`).

Usage:
  .venv/bin/python -m scripts.render_short storyboard.json --out out.mp4 [--resolution 720p|1080p]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.audio import DEFAULT_CACHE_DIR, build_master_audio
    from scripts.blocks import build_caption_chunks, build_scene_assets, draw_captions, draw_chrome, draw_scene_content
    from scripts.schema import (
        CAPTION_MAX_CHARS,
        Storyboard,
        build_pinned_footer,
        enforce_caption_cap,
        generate_telegram_caption,
    )
    from scripts.themes import (
        Scaler,
        build_atmosphere_overlay,
        build_background_base,
        build_background_texture,
        ease_in_out,
        ease_out_cubic,
        get_style_preset,
        get_theme,
        make_glow_orb,
        safe_composite,
    )
else:
    from .audio import DEFAULT_CACHE_DIR, build_master_audio
    from .blocks import build_caption_chunks, build_scene_assets, draw_captions, draw_chrome, draw_scene_content
    from .schema import (
        CAPTION_MAX_CHARS,
        Storyboard,
        build_pinned_footer,
        enforce_caption_cap,
        generate_telegram_caption,
    )
    from .themes import (
        Scaler,
        build_atmosphere_overlay,
        build_background_base,
        build_background_texture,
        ease_in_out,
        ease_out_cubic,
        get_style_preset,
        get_theme,
        make_glow_orb,
        safe_composite,
    )

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "720p": (720, 1280),
    "1080p": (1080, 1920),
}
FPS = 30
TELEGRAM_CAPTION_MAX_CHARS = CAPTION_MAX_CHARS


def build_capped_caption(sb: Storyboard, max_chars: int = TELEGRAM_CAPTION_MAX_CHARS) -> str:
    """Build and strictly enforce the hard <= 900-char Telegram caption cap (well under 1024-char API limit)."""
    hard_cap = min(max_chars, TELEGRAM_CAPTION_MAX_CHARS)
    caption_text = generate_telegram_caption(sb, max_chars=hard_cap)
    if len(caption_text) > hard_cap:
        caption_text = enforce_caption_cap(
            caption_text,
            max_chars=hard_cap,
            pinned_footer=build_pinned_footer(sb),
        )
    assert len(caption_text) <= TELEGRAM_CAPTION_MAX_CHARS
    return caption_text


def render_short(
    storyboard_path: Path,
    out_mp4: Path,
    resolution: str = "720p",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_tts: bool = False,
    qa_sheet_path: Path | None = None,
) -> dict:
    t_start = time.perf_counter()
    if resolution not in RESOLUTIONS:
        raise ValueError(f"Unsupported resolution '{resolution}'. Choose from {list(RESOLUTIONS)}")
    w, h = RESOLUTIONS[resolution]
    sc = Scaler(w, h)

    sb = Storyboard.from_file(storyboard_path)
    preset = get_style_preset(sb.style_preset)
    theme = get_theme(sb.style.theme, preset=preset)

    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cover_jpg = out_mp4.with_suffix(".jpg")
    caption_txt = out_mp4.with_suffix(".caption.txt")
    companion_json = out_mp4.with_suffix(".companion.json")

    with tempfile.TemporaryDirectory(prefix="tau_short_") as tmp:
        work_dir = Path(tmp)

        # 1. Parallel TTS + scene cache + optional music + -14 LUFS mastering
        t_audio0 = time.perf_counter()
        timeline = asyncio.run(
            build_master_audio(sb, work_dir=work_dir, cache_dir=cache_dir, offline_tts=offline_tts)
        )
        audio_sec = time.perf_counter() - t_audio0

        # 2. Pre-build static visual assets & caption chunks
        total_dur = float(timeline["total_duration"])
        n_frames = int(math.ceil(total_dur * FPS))
        scenes = timeline["scenes"]
        master_audio = timeline["master_audio"]

        bg_base = build_background_base(sc, theme, preset=preset)
        bg_tex = build_background_texture(sc, theme, preset=preset)
        atmosphere_ov = build_atmosphere_overlay(sc, theme, preset=preset)
        assets = build_scene_assets(sb, timeline, sc, theme, preset=preset)
        is_pop_caps = preset.kinetic_captions or preset.neon_captions or preset.caption_style == "beast_pop"
        cap_max_w = 3 if is_pop_caps else 4
        cap_max_c = 16 if preset.caption_style == "beast_pop" else (18 if preset.neon_captions else (20 if preset.kinetic_captions else 24))
        chunks_by_scene = {s["id"]: build_caption_chunks(s["words"], max_words=cap_max_w, max_chars=cap_max_c) for s in scenes}

        glow_orbs = {}
        use_orbs = theme.glow_alpha_1 > 0.001 or theme.glow_alpha_2 > 0.001
        if use_orbs:
            for s in scenes:
                sid = s["id"]
                c1, c2 = assets[sid]["accent"], assets[sid]["accent2"]
                glow_orbs[sid] = (
                    make_glow_orb(sc.sz(1080), c1, theme.glow_alpha_1),
                    make_glow_orb(sc.sz(920), c2, theme.glow_alpha_2),
                )

        # Pick cover frame index & QA sample frame indices (1 per scene at peak reveal)
        if sb.template == "victory_clip":
            s0 = scenes[0]
            cover_t = s0["start"] + s0["duration"] * 0.52
        else:
            s0 = scenes[0]
            cover_offset = 1.45 if assets[s0["id"]].get("tiles") else 0.65
            cover_t = min(s0["start"] + cover_offset, s0["end"] - 0.12)
        cover_fi = max(0, min(n_frames - 1, int(round(cover_t * FPS))))

        qa_targets: dict[int, str] = {}
        if qa_sheet_path is not None:
            for s in scenes:
                if s["block"] == "photo_focus" and assets[s["id"]].get("mode") == "before_after":
                    mid_fi = max(0, min(n_frames - 1, int(round((s["start"] + s["duration"] * 0.52) * FPS))))
                    end_fi = max(0, min(n_frames - 1, int(round((s["start"] + s["duration"] * 0.86) * FPS))))
                    qa_targets[mid_fi] = f"{s['id']}_mid"
                    qa_targets[end_fi] = f"{s['id']}_end"
                else:
                    peak_t = s["start"] + s["duration"] * 0.84
                    fi_q = max(0, min(n_frames - 1, int(round(peak_t * FPS))))
                    qa_targets[fi_q] = s["id"]

        # 3. Direct rgb24 pipe to ffmpeg (zero intermediate PNG I/O)
        t_vid0 = time.perf_counter()
        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", str(FPS),
            "-i", "-",
            "-i", master_audio,
            "-c:v", "libx264",
            "-preset", "fast" if resolution == "720p" else "medium",
            "-crf", "21" if resolution == "720p" else "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-c:a", "aac",
            "-b:a", "160k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        trans_dur = 0.14 if preset.neon_captions else (0.16 if preset.transition == "snap" else (0.24 if preset.transition == "wipe_left" else 0.22))
        cover_saved = False
        qa_frames: list[tuple[str, Image.Image]] = []
        base_bg_rgba = (*theme.bg, 255)
        pad_px = sc.sz(72)

        for fi in range(n_frames):
            t = fi / FPS
            active_idx = len(scenes) - 1
            for i, sc_t in enumerate(scenes):
                if sc_t["start"] <= t < sc_t["end"]:
                    active_idx = i
                    break
            sc_t = scenes[active_idx]
            sid = sc_t["id"]
            lt = t - sc_t["start"]
            c1 = assets[sid]["accent"]

            canvas = bg_base.copy() if bg_base is not None else Image.new("RGBA", (w, h), base_bg_rgba)

            # Drifting radial glow orbs (smooth multi-color atmospheric depth; skipped on flat Swiss poster)
            if use_orbs:
                orb1, orb2 = glow_orbs[sid]
                ox1 = sc.px(-140 + 110 * math.sin(t * 0.55 + active_idx))
                oy1 = sc.px(-160 + 85 * math.cos(t * 0.42 + active_idx))
                ox2 = sc.px(280 + 100 * math.cos(t * 0.48 + active_idx * 1.3))
                oy2 = sc.px(1020 + 95 * math.sin(t * 0.51 + active_idx))
                safe_composite(canvas, orb1, ox1, oy1)
                safe_composite(canvas, orb2, ox2, oy2)

            # Subtle drifting grid / paper grain + optional static atmosphere finish
            drift_x = int(round(-pad_px + sc.px(20) * math.sin(t * 0.32)))
            drift_y = int(round(-pad_px - ((t * sc.px(12)) % max(1, pad_px))))
            safe_composite(canvas, bg_tex, drift_x, drift_y)
            if atmosphere_ov is not None:
                canvas.alpha_composite(atmosphere_ov)

            # Foreground scene content with preset-appropriate transition at chapter cuts
            if active_idx > 0 and lt < trans_dur:
                prev_sc = scenes[active_idx - 1]
                alpha_new = ease_in_out(lt / trans_dur)
                fg_prev = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw_scene_content(fg_prev, prev_sc, assets, sc, theme, prev_sc["duration"])
                fg_new = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw_scene_content(fg_new, sc_t, assets, sc, theme, lt)
                if preset.transition == "wipe_left":
                    # Clean editorial horizontal wipe between scenes
                    split = int(round(w * (1.0 - alpha_new)))
                    if split > 0:
                        canvas.alpha_composite(fg_prev.crop((0, 0, split, h)), (0, 0))
                    if split < w:
                        canvas.alpha_composite(fg_new.crop((split, 0, w, h)), (split, 0))
                else:
                    canvas.alpha_composite(Image.blend(fg_prev, fg_new, alpha_new))
            else:
                draw_scene_content(canvas, sc_t, assets, sc, theme, lt)

            # Karaoke captions + chrome
            draw_captions(canvas, chunks_by_scene[sid], t, c1, sc, theme, kinetic=preset.kinetic_captions, preset=preset)
            draw_chrome(canvas, sb, timeline, t, active_idx, c1, sc, theme, preset=preset)

            rgb = canvas.convert("RGB")

            if fi == cover_fi:
                rgb.save(cover_jpg, format="JPEG", quality=90, optimize=True)
                cover_saved = True

            if fi in qa_targets:
                qa_frames.append((qa_targets[fi], rgb.copy()))

            # Clean fade-out only at the very end (NO fade-from-black at t=0; abrupt upbeat cut for victory_wipe)
            if not preset.abrupt_end and t > total_dur - 0.28:
                f = ease_out_cubic(max(0.0, (total_dur - t) / 0.28))
                arr = (np.asarray(rgb, dtype=np.float32) * f).astype(np.uint8)
                proc.stdin.write(arr.tobytes())
            else:
                proc.stdin.write(rgb.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")
        video_sec = time.perf_counter() - t_vid0

        if not cover_saved:
            # Defensive fallback (should not trigger)
            Image.new("RGB", (w, h), theme.bg).save(cover_jpg, format="JPEG", quality=88)

        # Save optional contact sheet for 1-turn visual QA
        if qa_sheet_path is not None and qa_frames:
            _save_qa_contact_sheet(qa_frames, qa_sheet_path)

    # 4. Write auto-generated plain-English Telegram caption (hard <= 900-char cap) + companion metadata
    caption_text = build_capped_caption(sb, max_chars=TELEGRAM_CAPTION_MAX_CHARS)
    caption_txt.write_text(caption_text + "\n", encoding="utf-8")

    style_meta = sb.style.model_dump()
    style_meta["voice"] = timeline["voice"]
    companion = {
        "schema_version": sb.schema_version,
        "short_id": sb.short_id,
        "parent_short_id": sb.parent_short_id,
        "template": sb.template,
        "category": sb.category,
        "title": sb.title,
        "style_preset": sb.style_preset,
        "style": style_meta,
        "action": sb.action.model_dump(),
        "dossier_path": sb.caption.dossier_path,
        "sources": [s.model_dump() for s in sb.caption.sources],
        "caption_chars": len(caption_text),
        "caption_max_chars": TELEGRAM_CAPTION_MAX_CHARS,
        "resolution": f"{w}x{h}",
        "fps": FPS,
        "duration_sec": round(total_dur, 2),
        "chapters": [
            {"id": s["id"], "block": s["block"], "start": s["start"], "end": s["end"]}
            for s in timeline["scenes"]
        ],
        "outputs": {
            "mp4": str(out_mp4),
            "cover_jpg": str(cover_jpg),
            "caption_txt": str(caption_txt),
        },
    }
    companion_json.write_text(json.dumps(companion, indent=2) + "\n", encoding="utf-8")

    total_sec = time.perf_counter() - t_start
    size_bytes = out_mp4.stat().st_size

    summary = {
        "ok": True,
        "short_id": sb.short_id,
        "template": sb.template,
        "style_preset": sb.style_preset,
        "theme": sb.style.theme,
        "resolution": f"{w}x{h}",
        "duration_sec": round(total_dur, 2),
        "audio_sec": round(audio_sec, 2),
        "video_sec": round(video_sec, 2),
        "total_sec": round(total_sec, 2),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "caption_chars": len(caption_text),
        "caption_max_chars": TELEGRAM_CAPTION_MAX_CHARS,
        "tts_voice": timeline["voice"],
        "tts_engines": timeline["engines"],
        "tts_cache_hits": timeline["cache_hits"],
        "tts_total_voiced": timeline["total_voiced_scenes"],
        "mp4": str(out_mp4),
        "cover_jpg": str(cover_jpg),
        "caption_txt": str(caption_txt),
        "companion_json": str(companion_json),
    }
    if qa_sheet_path is not None:
        summary["qa_sheet"] = str(qa_sheet_path)
    return summary


def _save_qa_contact_sheet(frames: list[tuple[str, Image.Image]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    tw, th = 360, 640
    pad = 16
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (18, 20, 26))
    for i, (_sid, im) in enumerate(frames):
        r, c = divmod(i, cols)
        thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (pad + c * (tw + pad), pad + r * (th + pad)))
    sheet.save(out_path, format="PNG")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a vertical Tau Short MP4 from a versioned JSON storyboard.")
    parser.add_argument("storyboard", type=Path, help="Path to storyboard.json (schema_version: 1)")
    parser.add_argument("--out", required=True, type=Path, help="Output MP4 path")
    parser.add_argument("--resolution", choices=["720p", "1080p"], default="720p", help="720p (fast mobile default) or 1080p (keeper)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="SHA-256 TTS scene cache directory")
    parser.add_argument("--offline-tts", action="store_true", help="Force macOS `say` offline TTS fallback")
    parser.add_argument("--qa-sheet", type=Path, default=None, help="Optional path to save a 1-image contact sheet PNG")
    args = parser.parse_args(argv)

    summary = render_short(
        storyboard_path=args.storyboard,
        out_mp4=args.out,
        resolution=args.resolution,
        cache_dir=args.cache_dir,
        offline_tts=args.offline_tts,
        qa_sheet_path=args.qa_sheet,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
