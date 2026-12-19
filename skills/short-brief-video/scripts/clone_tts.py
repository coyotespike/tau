#!/usr/bin/env python3
"""
Optional portable zero-shot voice-cloning TTS backend for `short-brief-video`.

Activated when `style.voice` starts with `clone:` (e.g. `clone:/path/to/ref.wav` or
`clone:<voice-name>` resolved via `TAU_SHORTS_VOICES_DIR`). Runs `mlx-audio`
(`Qwen3-TTS-12Hz-1.7B-Base-8bit` + `whisper-base-asr-4bit` with `word_timestamps=True`)
inside the configured Python runtime (`TAU_SHORTS_CLONE_PYTHON`, defaulting to standard
`python3` or the current Python if `mlx_audio` is installed).

Zero hardcoded personal paths or voice names; safe to import in environments without MLX.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .config import resolve_configured_clone_python, resolve_configured_voices_dir
except ImportError:
    def resolve_configured_voices_dir(explicit: str | Path | None = None) -> str:
        if explicit is not None:
            return str(explicit).strip()
        return os.environ.get("TAU_SHORTS_VOICES_DIR", "").strip()

    def resolve_configured_clone_python(explicit: str | None = None) -> str:
        if explicit is not None:
            return str(explicit).strip()
        return os.environ.get("TAU_SHORTS_CLONE_PYTHON", "").strip()

CLONE_PREFIX = "clone:"
DEFAULT_TTS_MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_STT_MODEL_ID = "mlx-community/whisper-base-asr-4bit"
DEFAULT_SAMPLE_RATE = 48000
MAX_WHISPER_RETRIES = 2
PRE_SPEECH_MARGIN_S = 0.085
POST_SPEECH_MARGIN_S = 0.05
EDGE_TRIM_THRESH = 0.003
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aiff", ".aif"})

SETUP_GUIDANCE = (
    "Optional zero-shot voice cloning (`style.voice = \"clone:...\"`) requires Apple Silicon MLX "
    "with `mlx-audio` installed. Setup:\n"
    "  1. Create a dedicated MLX venv: `python3 -m venv ~/.local/share/tau-shorts-mlx && "
    "~/.local/share/tau-shorts-mlx/bin/pip install mlx-audio`\n"
    "  2. Export `TAU_SHORTS_CLONE_PYTHON=~/.local/share/tau-shorts-mlx/bin/python`\n"
    "  3. Pass `style.voice = \"clone:/path/to/ref.wav\"` OR set "
    "`TAU_SHORTS_VOICES_DIR=/path/to/voices` (containing `<name>/ref.wav` + optional `ref.txt`, "
    "or `<name>.wav`) and use `style.voice = \"clone:<name>\"`.\n"
    "Or omit `style.voice` to use the fast $0 default (`en-US-AvaMultilingualNeural`)."
)


def is_clone_voice(voice: str | None) -> bool:
    """Return True if `voice` requests the optional zero-shot `clone:` backend."""
    return bool(voice and str(voice).strip().startswith(CLONE_PREFIX))


def _read_optional_transcript(ref_wav: Path) -> str | None:
    """Read sibling `<stem>.txt` transcript next to `ref_wav`, if present."""
    cand = ref_wav.with_suffix(".txt")
    if cand.is_file():
        txt = cand.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


def resolve_clone_voice(
    voice: str,
    voices_dir: str | Path | None = None,
) -> tuple[str, Path, str | None]:
    """
    Resolve a `clone:<spec>` voice into `(voice_label, ref_wav_path, ref_text_or_none)`.

    Supported forms:
    - `clone:/path/to/ref.wav` (or `clone:~/.../ref.wav`, or directory containing `ref.wav`)
    - `clone:<name>` resolved via `voices_dir` or `TAU_SHORTS_VOICES_DIR` env var
      (`<voices_dir>/<name>/ref.wav` or `<voices_dir>/<name>.wav`).
    """
    raw = (voice or "").strip()
    if not raw.startswith(CLONE_PREFIX):
        raise ValueError(f"Not a clone voice specifier: {voice!r}")
    spec = raw[len(CLONE_PREFIX):].strip()
    if not spec:
        raise ValueError("Empty `clone:` voice specifier; expected `clone:<name>` or `clone:/path/to/ref.wav`")

    expanded = Path(spec).expanduser()
    looks_like_path = (
        "/" in spec
        or "\\" in spec
        or spec.startswith("~")
        or spec.startswith(".")
        or expanded.suffix.lower() in AUDIO_EXTENSIONS
    )

    if looks_like_path:
        target = expanded.resolve()
        if target.is_dir():
            target = target / "ref.wav"
        if target.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(
                f"Clone voice file path must have an audio extension ({', '.join(sorted(AUDIO_EXTENSIONS))}): {target.name}"
            )
        if not target.is_file():
            raise FileNotFoundError(
                f"Clone voice reference audio not found: {target}\n{SETUP_GUIDANCE}"
            )
        label = target.parent.name if target.name == "ref.wav" else target.stem
        label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "custom"
        return label, target, _read_optional_transcript(target)

    # Named voice (`clone:<name>`) resolved strictly inside `TAU_SHORTS_VOICES_DIR`
    if ".." in spec or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", spec):
        raise ValueError(
            f"Invalid clone voice name {spec!r}; use [A-Za-z0-9._-] or an explicit file path."
        )

    raw_dir = resolve_configured_voices_dir(explicit=voices_dir)
    if not raw_dir:
        raise RuntimeError(
            f"Named voice `clone:{spec}` requires `TAU_SHORTS_VOICES_DIR` (or `voices_dir` in shorts-config.json) to be set.\n{SETUP_GUIDANCE}"
        )

    base_dir = Path(raw_dir).expanduser().resolve()
    candidates = [
        base_dir / spec / "ref.wav",
        base_dir / f"{spec}.wav",
    ]
    for cand in candidates:
        resolved = cand.resolve()
        try:
            resolved.relative_to(base_dir)
        except ValueError as exc:
            raise ValueError(f"Voice path escapes TAU_SHORTS_VOICES_DIR: {spec!r}") from exc
        if resolved.is_file():
            return spec, resolved, _read_optional_transcript(resolved)

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Clone voice `clone:{spec}` not found (searched: {searched}).\n{SETUP_GUIDANCE}"
    )


def compute_ref_fingerprint(ref_wav: Path, ref_text: str | None) -> str:
    """Compute a short deterministic SHA-256 fingerprint for cache isolation and invalidation."""
    h = hashlib.sha256()
    with ref_wav.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    h.update(b"\n--ref-text--\n")
    h.update((ref_text or "").strip().encode("utf-8"))
    return h.hexdigest()[:16]


def _python_has_mlx_audio(python_exe: str) -> bool:
    """Fast probe checking whether `python_exe` can import `mlx_audio`."""
    try:
        res = subprocess.run(
            [python_exe, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('mlx_audio') else 1)"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def resolve_clone_python(explicit: str | None = None) -> str:
    """
    Resolve the Python executable used to run `mlx-audio` voice cloning:
    1. `explicit` argument or `TAU_SHORTS_CLONE_PYTHON` env var (must exist if set).
    2. Current interpreter (`sys.executable`) if `mlx_audio` is importable in-process.
    3. `python3` on `PATH` (if present), else `sys.executable`.
    """
    env_py = resolve_configured_clone_python(explicit=explicit)
    if env_py:
        expanded = str(Path(env_py).expanduser())
        if Path(expanded).is_file() or shutil.which(expanded):
            return expanded
        raise FileNotFoundError(
            f"TAU_SHORTS_CLONE_PYTHON does not point to an executable: {env_py!r}\n{SETUP_GUIDANCE}"
        )

    if importlib.util.find_spec("mlx_audio") is not None:
        return sys.executable

    sys_py3 = shutil.which("python3")
    if sys_py3 and _python_has_mlx_audio(sys_py3):
        return sys_py3

    raise RuntimeError(
        "No Python interpreter with `mlx_audio` found for zero-shot voice cloning.\n"
        f"{SETUP_GUIDANCE}"
    )


def normalize_words(text: str) -> list[str]:
    cleaned = text.lower().replace("\u2019", "'")
    return [tok.strip("'") for tok in re.findall(r"[a-z0-9']+", cleaned) if tok.strip("'")]


def word_similarity(ref: str, hyp: str) -> float:
    a = normalize_words(ref)
    b = normalize_words(hyp)
    if not a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def estimate_fallback_words(text: str, duration: float) -> list[dict[str, Any]]:
    tokens = re.findall(r"\S+", text.strip())
    if not tokens or duration <= 0.0:
        return []
    weights = [max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", tok)))) for tok in tokens]
    total_w = sum(weights)
    lead = min(0.05, duration * 0.05)
    usable = max(0.05, duration - lead - 0.05)
    t = lead
    out: list[dict[str, Any]] = []
    for tok, w in zip(tokens, weights):
        dur = usable * (w / total_w)
        out.append({"text": tok, "start": round(t, 4), "end": round(t + dur * 0.88, 4)})
        t += dur
    return out


def extract_whisper_words(
    stt_output: Any,
    fallback_text: str,
    duration: float,
) -> list[dict[str, Any]]:
    """
    Extract normalized `[{\"text\", \"start\", \"end\"}]` word timestamps from an `mlx-audio`
    Whisper `STTOutput` object (produced with `word_timestamps=True`).
    """
    segments = getattr(stt_output, "segments", None)
    if segments is None and isinstance(stt_output, dict):
        segments = stt_output.get("segments")

    words: list[dict[str, Any]] = []
    if isinstance(segments, list):
        for seg in segments:
            seg_words = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
            if not isinstance(seg_words, list):
                continue
            for item in seg_words:
                if isinstance(item, dict):
                    raw_txt = item.get("word") if item.get("word") is not None else item.get("text", "")
                    s_val = item.get("start")
                    e_val = item.get("end")
                else:
                    raw_txt = getattr(item, "word", None) or getattr(item, "text", "")
                    s_val = getattr(item, "start", None)
                    e_val = getattr(item, "end", None)
                txt = str(raw_txt or "").strip()
                if not txt or s_val is None or e_val is None:
                    continue
                start = max(0.0, min(duration, float(s_val)))
                end = max(start, min(duration, float(e_val)))
                words.append({
                    "text": txt,
                    "start": round(start, 4),
                    "end": round(end, 4),
                })

    if not words:
        return estimate_fallback_words(fallback_text, duration)
    return words


def _trim_rough_edges(
    audio: np.ndarray,
    sr: int,
    pre_s: float = PRE_SPEECH_MARGIN_S,
    post_s: float = POST_SPEECH_MARGIN_S,
    thresh: float = EDGE_TRIM_THRESH,
) -> np.ndarray:
    """Trim excess dead silence around clone TTS output while preserving >=85ms pre-speech
    margin and detecting low-energy unvoiced stop consonants (`T`/`P`/`K`/`S`) without clipping."""
    x = audio.astype(np.float32).reshape(-1)
    idx = np.where(np.abs(x) >= thresh)[0]
    if len(idx) == 0:
        return x
    onset = int(idx[0])
    i0 = max(0, onset - int(round(pre_s * sr)))
    i1 = min(len(x), int(idx[-1]) + int(round(post_s * sr)))
    seg = x[i0:i1].copy()
    # Keep anti-click fade-in strictly before the detected speech onset so an initial
    # unvoiced stop burst is never attenuated even when speech starts near sample 0.
    fin = min(int(0.006 * sr), max(0, onset - i0), len(seg) // 4)
    fout = min(int(0.012 * sr), len(seg) // 4)
    if fin > 1:
        seg[:fin] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fin, dtype=np.float32)))
    if fout > 1:
        seg[-fout:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fout, dtype=np.float32)))
    return seg


def _write_wav_mono_pcm16(path: Path, samples: np.ndarray, sr: int) -> None:
    clipped = np.clip(samples.astype(np.float32).reshape(-1), -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _resample_to_48k_mono(src_wav: Path, dst_wav: Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> float:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src_wav),
            "-ar", str(sample_rate), "-ac", "1",
            str(dst_wav),
        ],
        check=True,
    )
    with wave.open(str(dst_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def synth_clone_line(
    tts: Any,
    stt: Any,
    text: str,
    ref_wav: Path,
    ref_text: str | None,
    out_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_retries: int = MAX_WHISPER_RETRIES,
) -> dict[str, Any]:
    """
    Synthesize one line with Qwen3-TTS Base + Whisper word-level alignment (`word_timestamps=True`).

    Whisper verification retries are strictly capped at `MAX_WHISPER_RETRIES` (2 retries = at most
    3 total attempts). Returns metadata matching `audio.py`'s cached scene contract.
    """
    capped_retries = max(0, min(int(max_retries), MAX_WHISPER_RETRIES))
    max_attempts = 1 + capped_retries
    target_words = normalize_words(text)
    best: tuple[float, np.ndarray, int, list[dict[str, Any]], str, float] | None = None
    attempts_used = 0

    with tempfile.TemporaryDirectory(prefix="tau_clone_") as td:
        tmp_wav = Path(td) / "attempt.wav"
        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            chunks: list[np.ndarray] = []
            sr = 24000
            tok_count = 0
            max_toks = min(600, max(160, int(len(text) * 2.2) + 80))

            gen_kwargs: dict[str, Any] = {
                "text": text,
                "lang_code": "english",
                "ref_audio": str(ref_wav),
                "max_tokens": max_toks,
            }
            if ref_text:
                gen_kwargs["ref_text"] = ref_text

            for res in tts.generate(**gen_kwargs):
                arr = np.array(res.audio, dtype=np.float32).reshape(-1)
                chunks.append(arr)
                sr = int(res.sample_rate)
                tok_count += int(getattr(res, "token_count", 0) or 0)

            if not chunks:
                continue
            raw = np.concatenate(chunks)
            audio = _trim_rough_edges(raw, sr)
            dur = len(audio) / float(sr)
            if dur <= 0.15:
                continue

            min_dur = max(0.35, len(target_words) * 0.14)
            max_dur = max(4.5, len(target_words) * 0.90 + 2.5)
            dur_ok = (tok_count < max_toks - 5) and (min_dur <= dur <= max_dur)

            _write_wav_mono_pcm16(tmp_wav, audio, sr)
            stt_out = stt.generate(str(tmp_wav), language="en", word_timestamps=True)
            asr_text = (getattr(stt_out, "text", None) or "").strip()
            words = extract_whisper_words(stt_out, text, dur)
            sim = word_similarity(text, asr_text)
            score = sim if dur_ok else (sim * 0.5)

            if best is None or score > best[0]:
                best = (score, audio, sr, words, asr_text, sim)

            if dur_ok and sim >= 0.85 and words:
                break

        if best is None:
            raise RuntimeError(f"Zero-shot clone TTS failed to produce audio for: {text!r}")

        _score, best_audio, best_sr, best_words, best_asr, best_sim = best
        best_raw_wav = Path(td) / "best_raw.wav"
        _write_wav_mono_pcm16(best_raw_wav, best_audio, best_sr)
        out_dur = _resample_to_48k_mono(best_raw_wav, out_wav, sample_rate=sample_rate)

    last_word_end = best_words[-1]["end"] if best_words else out_dur
    speech_dur = min(out_dur, max(0.1, last_word_end + 0.12))

    return {
        "wav_path": str(out_wav),
        "speech_dur": round(speech_dur, 4),
        "words": best_words,
        "asr_text": best_asr,
        "similarity": round(best_sim, 3),
        "attempts": attempts_used,
    }


def _load_mlx_models(tts_model_id: str, stt_model_id: str) -> tuple[Any, Any]:
    try:
        from mlx_audio.stt.utils import load_model as load_stt_model
        from mlx_audio.tts.utils import load_model as load_tts_model
    except ImportError as exc:
        raise RuntimeError(f"Missing `mlx-audio` in {sys.executable}.\n{SETUP_GUIDANCE}") from exc

    tts = load_tts_model(tts_model_id)
    stt = load_stt_model(stt_model_id)
    return tts, stt


def run_batch(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref_wav = Path(manifest["ref_wav"]).expanduser().resolve()
    ref_text = (manifest.get("ref_text") or "").strip() or None
    sample_rate = int(manifest.get("sample_rate", DEFAULT_SAMPLE_RATE))
    max_retries = max(0, min(int(manifest.get("max_retries", MAX_WHISPER_RETRIES)), MAX_WHISPER_RETRIES))
    tts_model_id = manifest.get("tts_model") or os.environ.get("TAU_SHORTS_CLONE_TTS_MODEL", DEFAULT_TTS_MODEL_ID)
    stt_model_id = manifest.get("stt_model") or os.environ.get("TAU_SHORTS_CLONE_STT_MODEL", DEFAULT_STT_MODEL_ID)
    items = manifest.get("items") or []

    if not ref_wav.is_file():
        raise FileNotFoundError(f"Reference audio file not found: {ref_wav}")

    tts, stt = _load_mlx_models(tts_model_id, stt_model_id)

    # Auto-transcribe reference clip once if no sibling `.txt` transcript was supplied
    if not ref_text:
        ref_out = stt.generate(str(ref_wav), language="en")
        ref_text = (getattr(ref_out, "text", None) or "").strip() or None

    results: list[dict[str, Any]] = []
    for item in items:
        out_wav = Path(item["out_wav"])
        out_meta = Path(item["out_meta"]) if item.get("out_meta") else None
        res = synth_clone_line(
            tts=tts,
            stt=stt,
            text=str(item["text"]),
            ref_wav=ref_wav,
            ref_text=ref_text,
            out_wav=out_wav,
            sample_rate=sample_rate,
            max_retries=max_retries,
        )
        res["id"] = item.get("id", "")
        if out_meta is not None:
            out_meta.parent.mkdir(parents=True, exist_ok=True)
            out_meta.write_text(json.dumps(res), encoding="utf-8")
        results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optional portable MLX zero-shot voice-cloning TTS helper for short-brief-video."
    )
    parser.add_argument("--batch", type=Path, default=None, help="JSON batch manifest path")
    parser.add_argument("--ref-wav", type=Path, default=None, help="Reference voice WAV path")
    parser.add_argument("--ref-text", type=str, default=None, help="Optional transcript of reference WAV")
    parser.add_argument("--ref-text-file", type=Path, default=None, help="Optional transcript file path")
    parser.add_argument("--text", type=str, default=None, help="Line of text to synthesize")
    parser.add_argument("--out-wav", type=Path, default=None, help="Output 48kHz mono WAV path")
    parser.add_argument("--out-meta", type=Path, default=None, help="Output JSON metadata path")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--max-retries", type=int, default=MAX_WHISPER_RETRIES)
    parser.add_argument("--tts-model", type=str, default=None)
    parser.add_argument("--stt-model", type=str, default=None)
    args = parser.parse_args(argv)

    try:
        if args.batch is not None:
            results = run_batch(args.batch)
            print(json.dumps({"ok": True, "items": results}))
            return 0

        if not args.ref_wav or not args.text or not args.out_wav:
            parser.error("Provide either --batch <manifest.json> or --ref-wav, --text, and --out-wav")

        ref_text = args.ref_text
        if not ref_text and args.ref_text_file and args.ref_text_file.is_file():
            ref_text = args.ref_text_file.read_text(encoding="utf-8").strip()

        with tempfile.TemporaryDirectory(prefix="tau_clone_single_") as td:
            manifest_p = Path(td) / "manifest.json"
            manifest_p.write_text(
                json.dumps({
                    "ref_wav": str(args.ref_wav),
                    "ref_text": ref_text,
                    "sample_rate": args.sample_rate,
                    "max_retries": args.max_retries,
                    "tts_model": args.tts_model,
                    "stt_model": args.stt_model,
                    "items": [
                        {
                            "id": "single",
                            "text": args.text,
                            "out_wav": str(args.out_wav),
                            "out_meta": str(args.out_meta) if args.out_meta else None,
                        }
                    ],
                }),
                encoding="utf-8",
            )
            results = run_batch(manifest_p)
        print(json.dumps({"ok": True, "result": results[0]}))
        return 0
    except Exception as exc:
        print(f"[clone_tts] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
