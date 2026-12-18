"""
Parallel neural TTS (`en-US-AndrewNeural`) with SHA-256 scene cache,
automatic macOS `say` offline fallback, optional ambient music bed,
deliberate CTA breathing room, and -14 LUFS loudness mastering.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np

from .schema import ReplacementRule, SceneSpec, Storyboard
from .themes import StylePresetSpec, get_style_preset

VOICE = "en-US-AndrewNeural"
SAMPLE_RATE = 48000

PACE_TO_EDGE_RATE = {
    "calm": "+4%",
    "normal": "+12%",
    "brisk": "+18%",
}

PACE_TO_SAY_WPM = {
    "calm": 176,
    "normal": 196,
    "brisk": 214,
}

def _default_cache_dir() -> Path:
    env_override = os.environ.get("TAU_SHORTS_CACHE_DIR")
    if env_override:
        return Path(env_override).expanduser()
    here = Path(__file__).resolve()
    # If installed at <workspace>/.agents/skills/<skill>/scripts/audio.py, keep cache inside workspace
    if len(here.parents) >= 5 and here.parents[2].name == "skills" and here.parents[3].name == ".agents":
        return here.parents[4] / ".tau-jobs" / "shorts" / ".cache" / "tts"
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))).expanduser()
    return xdg_cache / "tau-shorts" / "tts"


DEFAULT_CACHE_DIR = _default_cache_dir()


def normalize_token(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def apply_replacements(words: list[dict[str, Any]], rules: list[ReplacementRule]) -> list[dict[str, Any]]:
    """Merge multi-word spoken forms (e.g. 'v zero point six') into clean display tokens ('v0.6')."""
    if not rules or not words:
        return list(words)
    out = list(words)
    for rule in rules:
        pat_norm = [normalize_token(p) for p in rule.spoken]
        n = len(pat_norm)
        if n == 0:
            continue
        i = 0
        merged = []
        while i < len(out):
            if i + n <= len(out):
                window = [normalize_token(out[i + k]["text"]) for k in range(n)]
                if window == pat_norm:
                    first = out[i]
                    last = out[i + n - 1]
                    punct = ""
                    for ch in reversed(last["text"]):
                        if ch in ".,!?:;":
                            punct = ch + punct
                        else:
                            break
                    merged.append({
                        "text": rule.display + punct,
                        "start": first["start"],
                        "end": last["end"],
                    })
                    i += n
                    continue
            merged.append(out[i])
            i += 1
        out = merged
    return out


def ffprobe_duration(path: Path) -> float:
    res = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def read_wav_mono(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != sr or wf.getnchannels() != 1:
            raise ValueError(f"Expected {sr}Hz mono WAV, got {wf.getframerate()}Hz {wf.getnchannels()}ch")
        data = wf.readframes(wf.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav_stereo(path: Path, stereo: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    clipped = np.clip(stereo, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def trim_dead_air(
    samples: np.ndarray,
    words: list[dict[str, Any]],
    sr: int = SAMPLE_RATE,
    max_gap_s: float = 0.16,
    target_gap_s: float = 0.105,
    silence_rms_thresh: float = 0.009,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Tighten dead-air pauses between sentences and strip excess leading/trailing silence
    while shifting word timestamps identically so karaoke captions stay frame-accurate.
    Only trims gaps that fall strictly between word boundaries AND measure silent (< -41 dBFS).
    """
    if len(samples) == 0 or not words:
        return samples, list(words)

    arr = samples.astype(np.float32, copy=False)
    n = len(arr)
    out_words = [dict(w) for w in words]

    # 1. Trim excess leading silence before first word (keep 20ms attack cushion)
    first_start = max(0.0, float(out_words[0]["start"]))
    lead_cut_s = max(0.0, first_start - 0.025)
    lead_cut_n = int(round(lead_cut_s * sr))
    if lead_cut_n > int(0.015 * sr) and lead_cut_n < n:
        # Verify the leading segment is actually silent before cutting
        if float(np.sqrt(np.mean(arr[:lead_cut_n] ** 2))) < silence_rms_thresh:
            arr = arr[lead_cut_n:]
            n = len(arr)
            actual_cut = lead_cut_n / float(sr)
            for w in out_words:
                w["start"] = max(0.0, round(float(w["start"]) - actual_cut, 4))
                w["end"] = max(w["start"], round(float(w["end"]) - actual_cut, 4))

    # 2. Compress internal dead-air gaps (> max_gap_s) between words down to target_gap_s
    xfade_n = int(0.012 * sr)
    segments: list[np.ndarray] = []
    src_cursor = 0
    cumulative_removed = 0.0
    adjusted_words: list[dict[str, Any]] = []

    for i, w in enumerate(out_words):
        adjusted_words.append({
            **w,
            "start": max(0.0, round(float(w["start"]) - cumulative_removed, 4)),
            "end": max(0.0, round(float(w["end"]) - cumulative_removed, 4)),
        })
        if i + 1 >= len(out_words):
            continue
        gap_start_s = float(w["end"]) + 0.02
        gap_end_s = float(out_words[i + 1]["start"]) - 0.02
        gap_dur = gap_end_s - gap_start_s
        if gap_dur <= max_gap_s:
            continue
        g0 = max(src_cursor, int(round(gap_start_s * sr)))
        g1 = min(n, int(round(gap_end_s * sr)))
        if g1 <= g0:
            continue
        rms = float(np.sqrt(np.mean(arr[g0:g1] ** 2)))
        if rms >= silence_rms_thresh:
            continue

        keep_n = int(round(target_gap_s * sr))
        remove_n = (g1 - g0) - keep_n
        if remove_n <= xfade_n * 2:
            continue

        cut_start = g0 + keep_n // 2
        cut_end = cut_start + remove_n
        if cut_start <= src_cursor or cut_end >= n:
            continue

        # Append audio up to cut_start, crossfading smoothly into cut_end
        seg = arr[src_cursor:cut_start].copy()
        if len(seg) >= xfade_n and cut_end + xfade_n <= n:
            fade_out = np.linspace(1.0, 0.0, xfade_n, dtype=np.float32)
            fade_in = 1.0 - fade_out
            seg[-xfade_n:] = seg[-xfade_n:] * fade_out + arr[cut_end: cut_end + xfade_n] * fade_in
            src_cursor = cut_end + xfade_n
            removed_actual = (cut_end + xfade_n - cut_start) / float(sr)
        else:
            src_cursor = cut_end
            removed_actual = (cut_end - cut_start) / float(sr)
        segments.append(seg)
        cumulative_removed += removed_actual

    if segments:
        segments.append(arr[src_cursor:])
        arr = np.concatenate(segments)

    # 3. Trim excess trailing silence after last word (keep 65ms natural decay tail)
    if adjusted_words:
        tail_limit = int(round((float(adjusted_words[-1]["end"]) + 0.065) * sr))
        if 0 < tail_limit < len(arr):
            arr = arr[:tail_limit]

    return arr, adjusted_words


def estimate_word_timings(text: str, duration: float) -> list[dict[str, Any]]:
    """Estimate natural word boundaries when using macOS `say` offline fallback."""
    tokens = re.findall(r"\S+", text.strip())
    if not tokens or duration <= 0.0:
        return []
    weights = []
    for tok in tokens:
        base = max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", tok))))
        if tok[-1] in ".!?":
            base += 3.5
        elif tok[-1] in ",;:—-":
            base += 1.8
        weights.append(base)
    total_w = sum(weights)
    lead = min(0.06, duration * 0.05)
    usable = max(0.05, duration - lead - 0.06)
    t = lead
    out = []
    for tok, w in zip(tokens, weights):
        dur = usable * (w / total_w)
        out.append({
            "text": tok,
            "start": round(t, 4),
            "end": round(t + dur * 0.88, 4),
        })
        t += dur
    return out


def _cache_key(engine: str, voice: str, rate: str, text: str) -> str:
    payload = json.dumps({"engine": engine, "voice": voice, "rate": rate, "tts": text}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _synth_macos_say(text: str, pace: str, wav_path: Path) -> tuple[list[dict[str, Any]], float, str]:
    """Offline fallback using macOS `say` + ffmpeg conversion to 48kHz mono WAV."""
    wpm = PACE_TO_SAY_WPM.get(pace, 196)
    with tempfile.TemporaryDirectory() as td:
        aiff_path = Path(td) / "say.aiff"
        used_voice = "default"
        succeeded = False
        for voice_cand in ("Daniel", "Samantha", None):
            cmd = ["say", "-r", str(wpm), "-o", str(aiff_path)]
            if voice_cand:
                cmd.extend(["-v", voice_cand])
            cmd.append(text)
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and aiff_path.exists() and aiff_path.stat().st_size > 100:
                used_voice = voice_cand or "default"
                succeeded = True
                break
        if not succeeded:
            raise RuntimeError("macOS `say` fallback failed for all voices")

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(aiff_path),
                "-ar", str(SAMPLE_RATE), "-ac", "1",
                str(wav_path),
            ],
            check=True,
        )

    raw_dur = ffprobe_duration(wav_path)
    words = estimate_word_timings(text, raw_dur)
    return words, raw_dur, f"macos_say:{used_voice}"


async def _synth_edge_tts(text: str, rate: str, wav_path: Path, timeout_s: float = 20.0) -> tuple[list[dict[str, Any]], float]:
    """Primary online neural voice via edge-tts (`en-US-AndrewNeural`)."""
    comm = edge_tts.Communicate(
        text,
        VOICE,
        rate=rate,
        boundary="WordBoundary",
    )
    audio_bytes = bytearray()
    words: list[dict[str, Any]] = []

    async def _collect() -> None:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                audio_bytes.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                dur = chunk["duration"] / 1e7
                words.append({
                    "text": chunk["text"],
                    "start": start,
                    "end": start + dur,
                })

    await asyncio.wait_for(_collect(), timeout=timeout_s)
    if len(audio_bytes) < 256:
        raise RuntimeError("edge-tts returned empty audio stream")

    with tempfile.TemporaryDirectory() as td:
        mp3_path = Path(td) / "edge.mp3"
        mp3_path.write_bytes(bytes(audio_bytes))
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(mp3_path),
                "-ar", str(SAMPLE_RATE), "-ac", "1",
                str(wav_path),
            ],
            check=True,
        )

    raw_dur = ffprobe_duration(wav_path)
    last_word_end = words[-1]["end"] if words else raw_dur
    speech_dur = min(raw_dur, last_word_end + 0.16)
    return words, speech_dur


async def synth_scene_cached(
    idx: int,
    scene: SceneSpec,
    pace: str,
    cache_dir: Path,
    offline_tts: bool = False,
) -> dict[str, Any]:
    tts_text = scene.tts.strip()
    if not tts_text:
        return {
            "index": idx,
            "id": scene.id,
            "wav_path": None,
            "speech_dur": 0.0,
            "words": [],
            "engine": "silent",
            "cache_hit": True,
        }

    cache_dir.mkdir(parents=True, exist_ok=True)
    rate = PACE_TO_EDGE_RATE.get(pace, "+12%")

    # Check primary edge-tts cache first unless offline_tts forced
    if not offline_tts:
        key = _cache_key("edge_tts", VOICE, rate, tts_text)
        wav_c = cache_dir / f"{key}.wav"
        meta_c = cache_dir / f"{key}.json"
        if wav_c.exists() and meta_c.exists():
            meta = json.loads(meta_c.read_text(encoding="utf-8"))
            words = apply_replacements(meta["words"], scene.replacements)
            return {
                "index": idx,
                "id": scene.id,
                "wav_path": str(wav_c),
                "speech_dur": float(meta["speech_dur"]),
                "words": words,
                "engine": meta.get("engine", f"edge_tts:{VOICE}"),
                "cache_hit": True,
            }

        try:
            raw_words, speech_dur = await _synth_edge_tts(tts_text, rate, wav_c)
            meta_c.write_text(
                json.dumps({
                    "engine": f"edge_tts:{VOICE}",
                    "rate": rate,
                    "speech_dur": round(speech_dur, 4),
                    "words": raw_words,
                }),
                encoding="utf-8",
            )
            words = apply_replacements(raw_words, scene.replacements)
            return {
                "index": idx,
                "id": scene.id,
                "wav_path": str(wav_c),
                "speech_dur": round(speech_dur, 4),
                "words": words,
                "engine": f"edge_tts:{VOICE}",
                "cache_hit": False,
            }
        except Exception as exc:
            print(f"[audio] edge-tts failed on scene '{scene.id}' ({exc}); falling back to macOS `say`")

    # Offline fallback (`macos_say`) with its own SHA-256 cache
    say_key = _cache_key("macos_say", "local", pace, tts_text)
    wav_s = cache_dir / f"{say_key}.wav"
    meta_s = cache_dir / f"{say_key}.json"
    if wav_s.exists() and meta_s.exists():
        meta = json.loads(meta_s.read_text(encoding="utf-8"))
        words = apply_replacements(meta["words"], scene.replacements)
        return {
            "index": idx,
            "id": scene.id,
            "wav_path": str(wav_s),
            "speech_dur": float(meta["speech_dur"]),
            "words": words,
            "engine": meta.get("engine", "macos_say"),
            "cache_hit": True,
        }

    raw_words, speech_dur, engine_tag = await asyncio.to_thread(_synth_macos_say, tts_text, pace, wav_s)
    meta_s.write_text(
        json.dumps({
            "engine": engine_tag,
            "pace": pace,
            "speech_dur": round(speech_dur, 4),
            "words": raw_words,
        }),
        encoding="utf-8",
    )
    words = apply_replacements(raw_words, scene.replacements)
    return {
        "index": idx,
        "id": scene.id,
        "wav_path": str(wav_s),
        "speech_dur": round(speech_dur, 4),
        "words": words,
        "engine": engine_tag,
        "cache_hit": False,
    }


def synth_ambient_bed(
    total_dur: float,
    transition_times: list[float],
    theme_name: str,
    duck_after: float | None = None,
    sr: int = SAMPLE_RATE,
    preset: StylePresetSpec | None = None,
) -> np.ndarray:
    """
    Subtle numpy ambient bed tailored to theme (`dark_glass` vs `warm_paper`) and style preset.
    If `duck_after` is set (e.g. before the final CTA), fades music cleanly to complete silence
    over 0.40s so the closing action line lands with intentional dry quiet clarity.
    """
    n_samples = int(math.ceil(total_dur * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    gain_scale = preset.music_gain_scale if preset else 1.0
    upbeat = bool(preset and preset.upbeat_bed)
    abrupt = bool(preset and preset.abrupt_end)

    if upbeat:
        # Warm, uplifting major-9th celebration chord bed for victory_wipe
        freqs = [130.81, 196.00, 246.94, 293.66, 329.63, 392.00]
        amps = [0.20, 0.17, 0.14, 0.11, 0.09, 0.06]
        gain = 0.068 * gain_scale
    elif theme_name == "warm_paper":
        # Gentle warm Cmaj9 / Fmaj7 Rhodes-like harmonic pad
        freqs = [130.81, 164.81, 196.00, 246.94, 293.66]
        amps = [0.20, 0.15, 0.13, 0.09, 0.06]
        gain = 0.062 * gain_scale
    else:
        # Sleek minor-9th dark ambient pad
        freqs = [73.42, 110.0, 146.83, 220.0, 261.63, 329.63]
        amps = [0.22, 0.16, 0.14, 0.10, 0.07, 0.05]
        gain = 0.072 * gain_scale

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    for i, (f, a) in enumerate(zip(freqs, amps)):
        detune = 0.0022 * (1 if i % 2 == 0 else -1)
        lfo = 0.74 + 0.26 * np.sin(2 * np.pi * (0.14 + 0.03 * i) * t + i * 1.1)
        left += a * lfo * np.sin(2 * np.pi * f * (1.0 + detune) * t + i * 0.7)
        right += a * lfo * np.sin(2 * np.pi * f * (1.0 - detune) * t + i * 0.9)

    fade_in = np.minimum(1.0, t / (0.35 if upbeat else 0.7))
    fade_out_s = 0.14 if abrupt else 1.0
    fade_out = np.minimum(1.0, np.maximum(0.0, (total_dur - t) / fade_out_s))
    env = fade_in * fade_out

    # Intentional silence drop right before CTA (complete dry silence over 0.40s)
    if duck_after is not None and duck_after > 0.35:
        cta_drop = np.clip((duck_after - t) / 0.40, 0.0, 1.0)
        env = env * cta_drop

    left *= env * gain
    right *= env * gain

    return np.stack([left, right], axis=1).astype(np.float32)


def synth_tactile_sfx(
    total_dur: float,
    transition_times: list[float],
    preset: StylePresetSpec,
    duck_after: float | None = None,
    victory_wipe_mid: float | None = None,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Selective low-intensity tactile SFX (-18 to -21 dBFS) tailored to style preset:
    subtle UI pop / click / pen-check tick / low chime / soft whoosh / victory riser+chime.
    """
    n_samples = int(math.ceil(total_dur * sr))
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(42)
    style = preset.sfx_style

    for ts in transition_times:
        if duck_after is not None and ts >= duck_after - 0.05:
            continue
        s0 = int(ts * sr)
        if style == "pop":
            dur_s = int(0.065 * sr)
            if s0 + dur_s >= n_samples:
                continue
            lt = np.arange(dur_s, dtype=np.float64) / sr
            freq = 420.0 + 360.0 * np.exp(-lt * 45.0)
            env = np.exp(-lt * 52.0) * np.minimum(1.0, lt / 0.004)
            sig = 0.048 * env * np.sin(2 * np.pi * freq * lt)
            left[s0: s0 + dur_s] += sig
            right[s0: s0 + dur_s] += sig
        elif style in ("click", "tick"):
            dur_s = int(0.045 * sr)
            if s0 + dur_s >= n_samples:
                continue
            lt = np.arange(dur_s, dtype=np.float64) / sr
            f0 = 1180.0 if style == "tick" else 920.0
            env = np.exp(-lt * 88.0) * np.minimum(1.0, lt / 0.002)
            sig = 0.042 * env * (np.sin(2 * np.pi * f0 * lt) + 0.35 * np.sin(2 * np.pi * f0 * 1.9 * lt))
            left[s0: s0 + dur_s] += sig
            right[s0: s0 + dur_s] += sig
        elif style == "chime":
            dur_s = int(0.24 * sr)
            if s0 + dur_s >= n_samples:
                continue
            lt = np.arange(dur_s, dtype=np.float64) / sr
            env = np.exp(-lt * 13.0) * np.minimum(1.0, lt / 0.008)
            sig = 0.032 * env * (np.sin(2 * np.pi * 392.0 * lt) + 0.4 * np.sin(2 * np.pi * 587.33 * lt))
            left[s0: s0 + dur_s] += sig * 0.95
            right[s0: s0 + dur_s] += sig * 1.05
        else:
            # Soft breath / whoosh on transitions (contrast_flip / subtle default)
            dur_s = int(0.18 * sr)
            if s0 + dur_s >= n_samples:
                continue
            lt = np.arange(dur_s, dtype=np.float64) / sr
            noise = rng.normal(0.0, 1.0, dur_s)
            soft_noise = np.convolve(noise, np.ones(64) / 64.0, mode="same")
            whoosh_env = np.sin(np.pi * lt / 0.18) ** 2
            amp = 0.040 if style == "whoosh" else 0.026
            whoosh = amp * whoosh_env * soft_noise
            left[s0: s0 + dur_s] += whoosh * 0.9
            right[s0: s0 + dur_s] += whoosh * 1.1

    # Victory wipe: 400ms soft riser into warm chime right at wipe midpoint
    if style == "victory" and victory_wipe_mid is not None:
        r_dur = 0.40
        r0 = max(0, int((victory_wipe_mid - r_dur) * sr))
        r_len = int(r_dur * sr)
        if r0 + r_len < n_samples:
            lt = np.arange(r_len, dtype=np.float64) / sr
            noise = rng.normal(0.0, 1.0, r_len)
            soft = np.convolve(noise, np.ones(48) / 48.0, mode="same")
            r_env = (lt / r_dur) ** 2 * np.minimum(1.0, (r_dur - lt) / 0.03)
            riser = 0.036 * r_env * soft
            left[r0: r0 + r_len] += riser * 0.92
            right[r0: r0 + r_len] += riser * 1.08

        c0 = max(0, int(victory_wipe_mid * sr))
        c_len = int(0.45 * sr)
        if c0 + c_len < n_samples:
            lt = np.arange(c_len, dtype=np.float64) / sr
            c_env = np.exp(-lt * 7.5) * np.minimum(1.0, lt / 0.008)
            chime = 0.050 * c_env * (
                np.sin(2 * np.pi * 523.25 * lt)
                + 0.55 * np.sin(2 * np.pi * 659.25 * lt)
                + 0.35 * np.sin(2 * np.pi * 783.99 * lt)
            )
            left[c0: c0 + c_len] += chime
            right[c0: c0 + c_len] += chime

    return np.stack([left, right], axis=1).astype(np.float32)


async def build_master_audio(
    sb: Storyboard,
    work_dir: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_tts: bool = False,
) -> dict[str, Any]:
    """Synthesize all scenes concurrently, trim dead air, master to -14 LUFS, and return timeline dict."""
    work_dir.mkdir(parents=True, exist_ok=True)
    pace = sb.style.pace
    preset = get_style_preset(sb.style_preset)

    scene_results = await asyncio.gather(
        *(
            synth_scene_cached(i, sc, pace, cache_dir, offline_tts=offline_tts)
            for i, sc in enumerate(sb.scenes, start=1)
        )
    )

    cursor = 0.0
    timeline_scenes: list[dict[str, Any]] = []
    trimmed_arrays: list[np.ndarray | None] = []
    transition_times: list[float] = []
    cta_duck_time: float | None = None
    victory_wipe_mid: float | None = None
    n_scenes = len(sb.scenes)

    for idx, (sc, res) in enumerate(zip(sb.scenes, scene_results)):
        if idx > 0:
            transition_times.append(cursor)

        # Load & tighten dead-air gaps between sentences inside each voiced scene
        scene_words = list(res["words"])
        speech_dur = float(res["speech_dur"])
        trimmed_arr: np.ndarray | None = None
        if res["wav_path"] and speech_dur > 0.0:
            raw_arr = read_wav_mono(Path(res["wav_path"]), SAMPLE_RATE)
            n_keep = min(len(raw_arr), int(speech_dur * SAMPLE_RATE))
            raw_arr = raw_arr[:n_keep]
            trimmed_arr, scene_words = trim_dead_air(raw_arr, scene_words, sr=SAMPLE_RATE)
            speech_dur = round(len(trimmed_arr) / float(SAMPLE_RATE), 4)
        trimmed_arrays.append(trimmed_arr)

        pad_before = sc.pad_before
        pad_after = sc.pad_after

        # Tighten default inter-scene dead air while preserving explicit custom padding
        if idx == 0 and abs(pad_before - 0.14) < 1e-6:
            pad_before = 0.06  # Frame-1 immediate speech!
        elif idx > 0 and abs(pad_before - 0.14) < 1e-6:
            pad_before = 0.09
        if idx < n_scenes - 1 and abs(pad_after - 0.24) < 1e-6:
            pad_after = 0.12

        is_final_cta = (idx == n_scenes - 1 and sc.block == "action_close" and n_scenes > 1)
        if sc.pause_before_cta or is_final_cta:
            cta_pause = preset.pre_cta_pause_ms / 1000.0
            pad_before = max(pad_before, cta_pause)
            cta_duck_time = max(0.25, cursor + pad_before - 0.04)
        if idx == n_scenes - 1:
            pad_after = max(pad_after, 0.22 if preset.abrupt_end else 0.45)

        raw_dur = pad_before + speech_dur + pad_after
        scene_dur = max(raw_dur, sc.min_duration)
        extra = scene_dur - raw_dur
        pad_after += extra

        scene_start = cursor
        speech_start = scene_start + pad_before
        scene_end = scene_start + scene_dur

        if sc.block == "photo_focus":
            pdata = sc.parsed()
            if getattr(pdata, "mode", None) == "before_after":
                ws = float(getattr(pdata, "wipe_start_frac", 0.28))
                we = float(getattr(pdata, "wipe_end_frac", 0.72))
                victory_wipe_mid = scene_start + scene_dur * ((ws + we) * 0.5)

        global_words = []
        for w in scene_words:
            global_words.append({
                "text": w["text"],
                "start": round(speech_start + w["start"], 4),
                "end": round(speech_start + w["end"], 4),
                "rel_start": round(pad_before + w["start"], 4),
                "rel_end": round(pad_before + w["end"], 4),
            })

        timeline_scenes.append({
            "index": res["index"],
            "id": sc.id,
            "block": sc.block,
            "start": round(scene_start, 4),
            "end": round(scene_end, 4),
            "duration": round(scene_dur, 4),
            "speech_start": round(speech_start, 4),
            "speech_dur": round(speech_dur, 4),
            "wav_path": res["wav_path"],
            "engine": res["engine"],
            "cache_hit": res["cache_hit"],
            "words": global_words,
        })
        cursor = scene_end

    total_dur = round(max(1.0, cursor), 4)
    n_total = int(math.ceil(total_dur * SAMPLE_RATE))
    voice_mono = np.zeros(n_total, dtype=np.float32)

    has_speech = False
    for sc_t, arr in zip(timeline_scenes, trimmed_arrays):
        if arr is None or len(arr) == 0:
            continue
        has_speech = True
        arr = arr.copy()
        fade_n = min(int(0.012 * SAMPLE_RATE), len(arr))
        if fade_n > 0:
            arr[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        s0 = int(sc_t["speech_start"] * SAMPLE_RATE)
        e0 = min(n_total, s0 + len(arr))
        voice_mono[s0:e0] += arr[: e0 - s0]

    raw_voice_wav = work_dir / "voice_raw.wav"
    norm_voice_wav = work_dir / "voice_norm.wav"
    master_wav = work_dir / "master_audio.wav"
    write_wav_stereo(raw_voice_wav, np.stack([voice_mono, voice_mono], axis=1), SAMPLE_RATE)

    if has_speech:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_voice_wav),
                "-af", "highpass=f=85,equalizer=f=3200:t=q:w=1.2:g=1.8,loudnorm=I=-14:TP=-1.5:LRA=9",
                "-ar", str(SAMPLE_RATE), "-ac", "2",
                str(norm_voice_wav),
            ],
            check=True,
        )
        with wave.open(str(norm_voice_wav), "rb") as wf:
            data = wf.readframes(wf.getnframes())
        voice_st = np.frombuffer(data, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0
    else:
        voice_st = np.zeros((n_total, 2), dtype=np.float32)

    sfx_st = synth_tactile_sfx(
        total_dur,
        transition_times,
        preset=preset,
        duck_after=cta_duck_time,
        victory_wipe_mid=victory_wipe_mid,
        sr=SAMPLE_RATE,
    )

    if sb.style.music:
        bed_st = synth_ambient_bed(
            total_dur,
            transition_times,
            theme_name=sb.style.theme,
            duck_after=cta_duck_time,
            sr=SAMPLE_RATE,
            preset=preset,
        )
        n_mix = min(len(voice_st), len(bed_st), len(sfx_st))
        mixed = voice_st[:n_mix] * 0.96 + bed_st[:n_mix] * 0.90 + sfx_st[:n_mix] * 0.85
        pre_master = work_dir / "pre_master.wav"
        write_wav_stereo(pre_master, mixed, SAMPLE_RATE)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(pre_master),
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=9",
                "-ar", str(SAMPLE_RATE), "-ac", "2",
                str(master_wav),
            ],
            check=True,
        )
    else:
        # Music-free / quiet clip: pure mastered voice + minimal tactile SFX (already -14 LUFS)
        n_mix = min(len(voice_st), len(sfx_st))
        mixed_quiet = voice_st[:n_mix] + sfx_st[:n_mix] * 0.65
        write_wav_stereo(master_wav, mixed_quiet, SAMPLE_RATE)

    cache_hits = sum(1 for s in timeline_scenes if s["cache_hit"] and s["engine"] != "silent")
    total_voiced = sum(1 for s in timeline_scenes if s["engine"] != "silent")
    engines = sorted({s["engine"] for s in timeline_scenes if s["engine"] != "silent"})

    return {
        "voice": VOICE,
        "pace": pace,
        "style_preset": sb.style_preset,
        "music": sb.style.music,
        "pre_cta_pause_ms": preset.pre_cta_pause_ms,
        "cta_duck_time": round(cta_duck_time, 4) if cta_duck_time is not None else None,
        "engines": engines,
        "cache_hits": cache_hits,
        "total_voiced_scenes": total_voiced,
        "total_duration": total_dur,
        "master_audio": str(master_wav),
        "scenes": timeline_scenes,
    }
