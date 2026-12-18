"""Unit tests for short-brief-video: caption 900-char cap, action/consume split, idempotency keys,
tau kv opt-out, >3/24h runaway guard, style preset rotation, and audio dead-air trimming."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from scripts.audio import SAMPLE_RATE, trim_dead_air
from scripts.render_short import TELEGRAM_CAPTION_MAX_CHARS, build_capped_caption
from scripts.schema import (
    CAPTION_MAX_CHARS,
    CONSUME_OPT_OUT_FOOTER,
    Storyboard,
    classify_category_type,
    generate_telegram_caption,
)
from scripts.shorts_state import (
    RUNAWAY_LIMIT_24H,
    STYLE_PRESETS,
    can_push,
    compute_stats,
    find_active_spark,
    load_state,
    lookup_short,
    main as state_cli_main,
    read_reel_kv_value,
    record_outcome,
    record_sent,
    reset_category,
    save_state,
    suggest_variety,
    sweep_stale_to_ignored,
)
from scripts.themes import STYLE_PRESETS as THEME_STYLE_PRESETS


def test_opener_rotation_and_music_ratio(tmp_path: Path):
    sf = tmp_path / "state.json"
    st = load_state(sf)

    chosen_openers = []
    chosen_music = []
    for i in range(12):
        sug = suggest_variety(st, template="report_digest")
        chosen_openers.append(sug["opener_move"])
        chosen_music.append(sug["music"])
        record_sent(
            st,
            short_id=f"s-{i}",
            template="report_digest",
            category="report_digest",
            opener_move=sug["opener_move"],
            theme=sug["theme"],
            accent=sug["accent"],
            music=sug["music"],
            sent_at=f"2026-12-{i + 1:02d}T09:00:00-06:00",
        )

    # Never repeat immediately or 3 in a row
    for a, b in zip(chosen_openers, chosen_openers[1:]):
        assert a != b, f"Opener repeated back-to-back: {chosen_openers}"
    # ~25% quiet/music-free clips (3 out of 12)
    quiet_count = sum(1 for m in chosen_music if m is False)
    assert quiet_count == 3, f"Expected 3 music-free clips in 12, got {quiet_count}: {chosen_music}"


def test_action_vs_consume_strikes_and_neutral_silence(tmp_path: Path):
    sf = tmp_path / "state.json"
    st = load_state(sf)

    assert classify_category_type("project_spark") == "action"
    assert classify_category_type("home_fix") == "action"
    assert classify_category_type("report_digest") == "consume"
    assert classify_category_type("release") == "consume"

    # 1. Action category: 3 consecutive ignored unprompted Shorts -> 3-strikes back-off
    assert can_push(st, "project_spark", now_iso="2026-12-01T09:00:00-06:00", skip_kv=True)["allowed"] is True
    for day in (1, 2, 3):
        sid = f"spark-{day}"
        record_sent(
            st,
            short_id=sid,
            template="project_spark",
            category="project_spark",
            unprompted=True,
            sent_at=f"2026-12-0{day}T09:00:00-06:00",
        )
        record_outcome(st, short_id=sid, outcome="ignored")
        if day < 3:
            check = can_push(st, "project_spark", now_iso=f"2026-12-0{day + 1}T09:00:00-06:00", skip_kv=True)
            assert check["allowed"] is True

    blocked = can_push(st, "project_spark", now_iso="2026-12-04T09:00:00-06:00", skip_kv=True)
    assert blocked["allowed"] is False
    assert blocked["category_type"] == "action"
    assert blocked["reason"] == "three_strikes_backoff"
    assert blocked["consecutive_ignored"] == 3

    # Resetting action category re-enables pushes
    reset_category(st, "project_spark")
    assert can_push(st, "project_spark", now_iso="2026-12-04T09:00:00-06:00", skip_kv=True)["allowed"] is True

    # 2. Consume categories (report_digest, release): silence is neutral & NEVER strikes
    for idx in range(5):
        sid = f"digest-{idx}"
        record_sent(
            st,
            short_id=sid,
            template="report_digest",
            category="report_digest",
            unprompted=True,
            sent_at=f"2026-12-{10 + idx:02d}T09:00:00-06:00",
        )
    for idx in range(4):
        sid = f"rel-{idx}"
        record_sent(
            st,
            short_id=sid,
            template="release",
            category="release",
            unprompted=True,
            sent_at=f"2026-12-{16 + idx:02d}T09:00:00-06:00",
        )

    # Stale sweep must NOT sweep consume shorts to ignored
    swept = sweep_stale_to_ignored(st, older_than_hours=24.0, now_iso="2026-12-25T09:00:00-06:00")
    assert swept == []

    # Even explicit 'ignored' outcome on consume categories never trips 3-strikes back-off
    for idx in range(4):
        record_outcome(st, short_id=f"digest-{idx}", outcome="ignored")
        record_outcome(st, short_id=f"rel-{idx}", outcome="ignored")

    res_digest = can_push(st, "report_digest", now_iso="2026-12-26T09:00:00-06:00", skip_kv=True)
    assert res_digest["allowed"] is True
    assert res_digest["category_type"] == "consume"
    res_rel = can_push(st, "release", now_iso="2026-12-26T09:00:00-06:00", skip_kv=True)
    assert res_rel["allowed"] is True
    assert res_rel["category_type"] == "consume"

    save_state(st, sf)
    reloaded = load_state(sf)
    assert can_push(reloaded, "report_digest", now_iso="2026-12-26T09:00:00-06:00", skip_kv=True)["allowed"] is True


def test_idempotency_key_prevents_retry_duplicates(tmp_path: Path):
    sf = tmp_path / "idem_state.json"
    st = load_state(sf)

    first = can_push(st, "release", idempotency_key="release-v0.6.1", now_iso="2026-12-18T10:00:00-06:00", skip_kv=True)
    assert first["allowed"] is True
    assert first["idempotency_key"] == "release-v0.6.1"

    record_sent(
        st,
        short_id="rel-v061",
        template="release",
        category="release",
        idempotency_key="release-v0.6.1",
        title="tau v0.6.1 Release",
        sent_at="2026-12-18T10:01:00-06:00",
    )
    save_state(st, sf)

    reloaded = load_state(sf)
    retry = can_push(reloaded, "release", idempotency_key="release-v0.6.1", now_iso="2026-12-18T10:05:00-06:00", skip_kv=True)
    assert retry["allowed"] is False
    assert retry["reason"] == "already_sent"
    assert retry["existing_short_id"] == "rel-v061"

    # Different natural key in the same hour is still allowed
    other = can_push(reloaded, "report_digest", idempotency_key="sweep-2026-W51", now_iso="2026-12-18T10:10:00-06:00", skip_kv=True)
    assert other["allowed"] is True

    found = lookup_short(reloaded, idempotency_key="release-v0.6.1")
    assert found is not None and found["short_id"] == "rel-v061"


def test_runaway_24h_guard_replaces_daily_cap_and_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    sf = tmp_path / "runaway_state.json"
    st = load_state(sf)
    assert RUNAWAY_LIMIT_24H == 3

    # Realistic busy day: sweep + release + spark = 3 auto-Reels in 24h -> all allowed
    times = [
        ("r-1", "report_digest", "report_digest", "2026-12-18T08:00:00-06:00"),
        ("r-2", "release", "release", "2026-12-18T12:00:00-06:00"),
        ("r-3", "project_spark", "project_spark", "2026-12-18T15:00:00-06:00"),
    ]
    for sid, tpl, cat, ts in times:
        gate = can_push(st, cat, now_iso=ts, skip_kv=True)
        assert gate["allowed"] is True, f"Expected Reel {sid} to be allowed: {gate}"
        record_sent(st, short_id=sid, template=tpl, category=cat, unprompted=True, sent_at=ts)

    # Victory clip doesn't count as an auto-Reel
    record_sent(
        st,
        short_id="v-1",
        template="victory_clip",
        category="project_spark",
        sent_at="2026-12-18T15:20:00-06:00",
    )

    # 4th auto-Reel within 24h (>3) trips runaway safety guard + logs warning
    with caplog.at_level(logging.WARNING, logger="tau.shorts_state"):
        tripped = can_push(st, "report_digest", idempotency_key="sweep-dup", now_iso="2026-12-18T18:00:00-06:00", skip_kv=True)
    assert tripped["allowed"] is False
    assert tripped["reason"] == "runaway_24h_guard"
    assert tripped["sent_last_24h"] == 3
    assert len(st["runaway_events"]) == 1
    assert any("Runaway safety guard tripped" in rec.message for rec in caplog.records)

    # After 24h elapses past r-1 (08:00 -> next day 08:01), window drops to 2 -> allowed again
    later = can_push(st, "report_digest", now_iso="2026-12-19T08:01:00-06:00", skip_kv=True)
    assert later["allowed"] is True
    assert later["sent_last_24h"] == 2


def test_tau_kv_category_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    st = load_state(tmp_path / "kv_state.json")

    # 1. Direct kv_reader injection
    blocked = can_push(
        st,
        "report_digest",
        now_iso="2026-12-18T10:00:00-06:00",
        kv_reader=lambda cat: "off" if cat == "report_digest" else None,
    )
    assert blocked["allowed"] is False
    assert blocked["reason"] == "kv_opt_out"
    assert blocked["kv_key"] == "reels.report_digest"

    allowed = can_push(
        st,
        "release",
        now_iso="2026-12-18T10:00:00-06:00",
        kv_reader=lambda cat: "off" if cat == "report_digest" else None,
    )
    assert allowed["allowed"] is True

    # 2. Subprocess parser for `tau kv --ns reels list --json`
    monkeypatch.setattr("scripts.shorts_state._find_tau_binary", lambda _b="tau": "/usr/local/bin/tau")

    def fake_run(cmd, **_kwargs):
        if "list" in cmd:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"namespace": "reels", "entries": {"report_digest": "off"}}),
                stderr="",
            )
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr("scripts.shorts_state.subprocess.run", fake_run)
    assert read_reel_kv_value("report_digest") == "off"
    assert read_reel_kv_value("release") is None

    res = can_push(st, "report_digest", now_iso="2026-12-18T10:00:00-06:00")
    assert res["allowed"] is False
    assert res["reason"] == "kv_opt_out"


def test_cli_idempotency_and_runaway_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    sf = tmp_path / "cli_state.json"

    assert state_cli_main(["--state-file", str(sf), "can-push", "release", "--key", "release-v0.6.1", "--skip-kv"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["allowed"] is True

    assert state_cli_main([
        "--state-file", str(sf),
        "record-sent",
        "--short-id", "rel-061",
        "--template", "release",
        "--category", "release",
        "--key", "release-v0.6.1",
        "--title", "v0.6.1",
    ]) == 0
    capsys.readouterr()

    assert state_cli_main(["--state-file", str(sf), "can-push", "release", "--key", "release-v0.6.1", "--skip-kv"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["allowed"] is False
    assert out2["reason"] == "already_sent"

    assert state_cli_main(["--state-file", str(sf), "lookup", "--key", "release-v0.6.1"]) == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["short_id"] == "rel-061"


def test_message_linking_victory_clip_and_sweep(tmp_path: Path):
    st = load_state(tmp_path / "state.json")
    record_sent(
        st,
        short_id="spark-bracket",
        template="project_spark",
        category="home_fix",
        title="Tighten Loose Bookshelf Bracket",
        telegram_message_id="98765",
        before_photo_path="/tmp/before.jpg",
        unprompted=True,
        sent_at="2026-12-10T09:00:00-06:00",
    )
    active = find_active_spark(st)
    assert active is not None and active["short_id"] == "spark-bracket"

    found = lookup_short(st, telegram_message_id="98765")
    assert found is not None and found["before_photo_path"] == "/tmp/before.jpg"

    record_outcome(st, short_id="spark-bracket", outcome="completed", elapsed_minutes=14)
    record_sent(
        st,
        short_id="victory-bracket",
        template="victory_clip",
        category="home_fix",
        title="Bookshelf Bracket: Solid",
        telegram_message_id="98799",
        parent_short_id="spark-bracket",
        unprompted=False,
        sent_at="2026-12-10T09:15:00-06:00",
    )
    v = lookup_short(st, telegram_message_id="98799")
    assert v is not None and v["parent"]["short_id"] == "spark-bracket"

    # Sweep stale unanswered unprompted action short (and ignore stale consume short)
    record_sent(
        st,
        short_id="stale-action",
        template="project_spark",
        category="garage",
        unprompted=True,
        sent_at="2026-12-08T09:00:00-06:00",
    )
    record_sent(
        st,
        short_id="stale-consume",
        template="report_digest",
        category="report_digest",
        unprompted=True,
        sent_at="2026-12-08T09:00:00-06:00",
    )
    swept = sweep_stale_to_ignored(st, older_than_hours=24.0, now_iso="2026-12-10T10:00:00-06:00")
    assert swept == ["stale-action"]

    stats = compute_stats(st)
    assert stats["project_spark_completion_rate"] == 0.5


def test_caption_generation_includes_tools_and_checklist():
    sb = Storyboard.model_validate({
        "schema_version": 1,
        "short_id": "spark-test",
        "template": "project_spark",
        "category": "home_fix",
        "title": "Tighten the Loose Bookshelf Bracket",
        "caption": {
            "summary": "A 10-minute fix that stops the top shelf from wobbling.",
            "checklist": [
                "Back out the loose upper screw halfway.",
                "Insert a wooden toothpick shim with a drop of glue.",
                "Drive the screw snug and check level.",
            ],
        },
        "action": {
            "type": "timer_and_after_photo",
            "reply_keyword": "go",
            "timer_minutes": 15,
        },
        "scenes": [
            {
                "id": "steps",
                "block": "quick_steps",
                "tts": "Grab a Phillips driver and a toothpick.",
                "data": {
                    "headline": "Grab & Go",
                    "tools": [
                        {"name": "Phillips screwdriver", "substitute": "coin or multi-tool"},
                        {"name": "Wood glue", "substitute": "tight folded paper shim"},
                    ],
                    "first_move": {"text": "Grab the Phillips driver from the utility drawer."},
                },
            }
        ],
    })
    cap = build_capped_caption(sb)
    assert "Tighten the Loose Bookshelf Bracket" in cap
    assert "coin or multi-tool" in cap
    assert "1. Back out the loose upper screw" in cap
    assert "Reply 'go' to start a 15-min timer" in cap
    # Action captions do NOT include consume opt-out footer
    assert CONSUME_OPT_OUT_FOOTER not in cap
    assert len(cap) <= CAPTION_MAX_CHARS == TELEGRAM_CAPTION_MAX_CHARS == 900


def test_caption_hard_900_cap_consume_footer_and_links_in_dossier():
    long_finds = [
        f"Finding {i}: Detailed architectural pattern for multi-agent handoffs with crisp state isolation and mobile-first summary cards."
        for i in range(1, 11)
    ]
    long_sources = [
        {"label": f"Paper {i}", "url": f"https://example.org/very/long/path/to/paper/{i}/with/query?ref=digest&section=architecture"}
        for i in range(1, 7)
    ]
    sb = Storyboard.model_validate({
        "schema_version": 1,
        "short_id": "digest-overflow",
        "template": "report_digest",
        "category": "report_digest",
        "title": "Weekly Research Digest: Multi-Agent Control Planes",
        "caption": {
            "summary": "Four verified breakthroughs from this week's engineering sweep, trimmed to the decisions that change how you build.",
            "checklist": long_finds,
            "sources": long_sources,
            "dossier_path": ".tau-jobs/digests/2026-W51/dossier.md",
        },
        "action": {
            "type": "reply_choice",
            "prompt": "Reply with a number (1-4) to go deeper.",
        },
        "scenes": [
            {
                "id": "h1",
                "block": "hook",
                "tts": "Four breakthroughs survived review this week.",
                "data": {"headline": "4 Verified Breakthroughs"},
            }
        ],
    })
    cap = build_capped_caption(sb)
    assert len(cap) <= 900
    # Pinned dossier path and consume opt-out footer are always kept last
    assert "Dossier: .tau-jobs/digests/2026-W51/dossier.md" in cap
    assert cap.endswith(CONSUME_OPT_OUT_FOOTER)
    # Full URLs stay in companion/dossier, never overflowing the caption
    assert "https://example.org/" not in cap
    # Long find list is cut cleanly to top N with overflow note (not sliced mid-item)
    assert "1. Finding 1:" in cap
    assert "more in dossier)" in cap

    # Release Reel also gets consume opt-out footer and <= 900 cap
    rel_sb = Storyboard.model_validate({
        "schema_version": 1,
        "short_id": "release-v070",
        "template": "release",
        "category": "release",
        "title": "tau v0.7.0 Release Highlights",
        "caption": {
            "summary": "Three user-visible upgrades shipped in v0.7.0.",
            "checklist": ["Inline video delivery", "Idempotent Reel state guard", "Portable skill pack"],
        },
        "scenes": [
            {
                "id": "h1",
                "block": "hook",
                "tts": "Three upgrades landed in zero point seven.",
                "data": {"headline": "v0.7.0 Shipped"},
            }
        ],
    })
    rel_cap = generate_telegram_caption(rel_sb)
    assert len(rel_cap) <= 900
    assert rel_cap.endswith(CONSUME_OPT_OUT_FOOTER)


def test_style_preset_validation_defaults_and_backward_compat():
    base_scene = [
        {
            "id": "h1",
            "block": "hook",
            "tts": "Fix that wobble in ten minutes.",
            "data": {"headline": "Fix That Wobble"},
        }
    ]

    # 1. Legacy v1 storyboard without style_preset stays backward-compatible
    legacy = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Legacy Brief",
        "scenes": base_scene,
    })
    assert legacy.style_preset is None
    assert legacy.style.style_preset is None
    assert legacy.style.theme == "dark_glass"
    assert legacy.style.pace == "normal"
    assert legacy.style.music is True

    # 2. All 6 style presets validate and apply deterministic defaults
    assert set(STYLE_PRESETS) == set(THEME_STYLE_PRESETS.keys())
    assert len(STYLE_PRESETS) == 6
    for preset_name, spec in THEME_STYLE_PRESETS.items():
        sb = Storyboard.model_validate({
            "schema_version": 1,
            "title": f"Test {preset_name}",
            "style_preset": preset_name,
            "scenes": base_scene,
        })
        assert sb.style_preset == preset_name
        assert sb.style.style_preset == preset_name
        assert sb.style.theme == spec.default_theme
        assert sb.style.accent == spec.default_accent
        assert sb.style.pace == spec.default_pace
        assert sb.style.music is spec.default_music
        assert 250 <= spec.pre_cta_pause_ms <= 350

    # 3. Nested style.preset alias works & explicit overrides are respected
    override = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Override Test",
        "style": {"preset": "blueprint_checklist", "music": True, "accent": "terracotta"},
        "scenes": base_scene,
    })
    assert override.style_preset == "blueprint_checklist"
    assert override.style.theme == "warm_paper"
    assert override.style.music is True
    assert override.style.accent == "terracotta"

    # 4. Invalid preset fails cleanly with ValidationError
    with pytest.raises(ValidationError):
        Storyboard.model_validate({
            "schema_version": 1,
            "title": "Bad Preset",
            "style_preset": "nonexistent_preset",
            "scenes": base_scene,
        })


def test_style_preset_rotation_covers_all_six_presets(tmp_path: Path):
    sf = tmp_path / "preset_state.json"
    st = load_state(sf)

    seen_all: set[str] = set()

    # Project spark should rotate across its 4 presets without back-to-back repeats
    spark_presets: list[str] = []
    for i in range(8):
        sug = suggest_variety(st, template="project_spark")
        spark_presets.append(sug["style_preset"])
        seen_all.add(sug["style_preset"])
        record_sent(
            st,
            short_id=f"sp-{i}",
            template="project_spark",
            category="home_fix",
            style_preset=sug["style_preset"],
            opener_move=sug["opener_move"],
            theme=sug["theme"],
            accent=sug["accent"],
            music=sug["music"],
            sent_at=f"2026-12-{i + 1:02d}T09:00:00-06:00",
        )
    for a, b in zip(spark_presets, spark_presets[1:]):
        assert a != b, f"project_spark preset repeated back-to-back: {spark_presets}"
    assert len(set(spark_presets)) == 4

    # Report digest rotates across its 3 presets without back-to-back repeats
    digest_presets: list[str] = []
    for i in range(6):
        sug = suggest_variety(st, template="report_digest")
        digest_presets.append(sug["style_preset"])
        seen_all.add(sug["style_preset"])
        record_sent(
            st,
            short_id=f"dg-{i}",
            template="report_digest",
            category="digest",
            style_preset=sug["style_preset"],
            opener_move=sug["opener_move"],
            theme=sug["theme"],
            accent=sug["accent"],
            music=sug["music"],
            sent_at=f"2026-12-{i + 10:02d}T09:00:00-06:00",
        )
    for a, b in zip(digest_presets, digest_presets[1:]):
        assert a != b, f"report_digest preset repeated back-to-back: {digest_presets}"
    assert len(set(digest_presets)) == 3

    # Victory clip always selects victory_wipe
    v_sug = suggest_variety(st, template="victory_clip")
    assert v_sug["style_preset"] == "victory_wipe"
    seen_all.add(v_sug["style_preset"])

    # Union across templates covers all 6 presets
    assert seen_all == set(STYLE_PRESETS)


def test_trim_dead_air_compresses_long_sentence_gaps_and_syncs_words():
    sr = SAMPLE_RATE
    # 0.25s lead silence + 0.30s tone ("Word1") + 0.50s dead air + 0.30s tone ("Word2") + 0.40s tail silence
    t_word = np.arange(int(0.30 * sr), dtype=np.float32) / sr
    tone = (0.25 * np.sin(2 * np.pi * 440.0 * t_word)).astype(np.float32)
    samples = np.concatenate([
        np.zeros(int(0.25 * sr), dtype=np.float32),
        tone,
        np.zeros(int(0.50 * sr), dtype=np.float32),
        tone,
        np.zeros(int(0.40 * sr), dtype=np.float32),
    ])
    words = [
        {"text": "First.", "start": 0.25, "end": 0.55},
        {"text": "Second.", "start": 1.05, "end": 1.35},
    ]

    trimmed, new_words = trim_dead_air(samples, words, sr=sr)
    orig_dur = len(samples) / float(sr)
    new_dur = len(trimmed) / float(sr)

    # Dead air significantly tightened (lead + internal 0.50s gap + tail all trimmed)
    assert new_dur < orig_dur - 0.70
    # Word 1 shifted near start (~0.025s) and Word 2 stays cleanly synced with compressed gap (~0.10-0.16s)
    assert 0.01 <= new_words[0]["start"] <= 0.04
    gap_after = new_words[1]["start"] - new_words[0]["end"]
    assert 0.08 <= gap_after <= 0.18
    # Audio energy at shifted Word 2 start is non-silent (word timestamps match waveform!)
    w2_s0 = int(new_words[1]["start"] * sr)
    w2_s1 = int(new_words[1]["end"] * sr)
    rms_w2 = float(np.sqrt(np.mean(trimmed[w2_s0:w2_s1] ** 2)))
    assert rms_w2 > 0.10
