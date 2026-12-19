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

from scripts.audio import SAMPLE_RATE, VOICE, _cache_key, synth_ambient_bed, synth_scene_cached, synth_tactile_sfx, trim_dead_air
from scripts.render_short import TELEGRAM_CAPTION_MAX_CHARS, build_capped_caption
from scripts.schema import (
    CAPTION_MAX_CHARS,
    CONSUME_OPT_OUT_FOOTER,
    DEFAULT_VOICE,
    SceneSpec,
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
from scripts.themes import (
    BEAST_POP_PALETTE,
    COZY_CORE_PALETTE,
    CYBER_BLUEPRINT_PALETTE,
    FORGED_COPPER_PALETTE,
    NEON_KINETIC_PALETTE,
    NOIR_CINEMA_PALETTE,
    RETRO_TERMINAL_PALETTE,
    STYLE_PRESETS as THEME_STYLE_PRESETS,
    SWISS_BOLD_PALETTE,
    Scaler,
    build_atmosphere_overlay,
    build_background_base,
    build_background_texture,
    get_style_preset,
    get_theme,
)


@pytest.fixture(autouse=True)
def _isolate_shorts_env_and_config(tmp_path: Path):
    """Keep tests hermetic regardless of local workspace `memory/shorts-config.json`."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TAU_SHORTS_CONFIG_FILE", str(tmp_path / "no-shorts-config.json"))
        mp.delenv("TAU_SHORTS_DEFAULT_VOICE", raising=False)
        mp.delenv("TAU_SHORTS_VOICES_DIR", raising=False)
        mp.delenv("TAU_SHORTS_CLONE_PYTHON", raising=False)
        yield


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

    # 2. All 14 style presets validate and apply deterministic defaults
    assert set(STYLE_PRESETS) == set(THEME_STYLE_PRESETS.keys())
    assert len(STYLE_PRESETS) == 14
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


def test_style_preset_rotation_covers_contrasting_worlds_and_templates(tmp_path: Path):
    sf = tmp_path / "preset_state.json"
    st = load_state(sf)

    seen_all: set[str] = set()
    eight_worlds = {
        "forged_copper",
        "cyber_blueprint",
        "neon_kinetic",
        "noir_cinema",
        "beast_pop",
        "cozy_core",
        "swiss_bold",
        "retro_terminal",
    }

    # Project spark rotates across its 8 contrasting presets without back-to-back repeats
    spark_presets: list[str] = []
    for i in range(16):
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
    assert len(set(spark_presets)) == 8

    # Report digest spans all 8 contrasting worlds cleanly (alternating moods, zero back-to-back repeats)
    digest_presets: list[str] = []
    digest_themes: list[str] = []
    for i in range(16):
        sug = suggest_variety(st, template="report_digest")
        spec = get_style_preset(sug["style_preset"])
        assert sug["theme"] == spec.default_theme
        digest_presets.append(sug["style_preset"])
        digest_themes.append(sug["theme"])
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
            sent_at=f"2026-12-{i + 13:02d}T09:00:00-06:00",
        )
    for a, b in zip(digest_presets, digest_presets[1:]):
        assert a != b, f"report_digest preset repeated back-to-back: {digest_presets}"
    assert set(digest_presets) == eight_worlds
    assert {"dark_glass", "warm_paper"}.issubset(set(digest_themes))

    # Victory clip always selects victory_wipe
    v_sug = suggest_variety(st, template="victory_clip")
    assert v_sug["style_preset"] == "victory_wipe"
    seen_all.add(v_sug["style_preset"])

    # Every contrasting flagship world is covered by rotation
    assert eight_worlds.issubset(seen_all)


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
    # Word 1 preserves >=80ms pre-speech onset safety margin (~0.085s) and Word 2 stays cleanly synced (~0.10-0.16s gap)
    assert 0.08 <= new_words[0]["start"] <= 0.10
    gap_after = new_words[1]["start"] - new_words[0]["end"]
    assert 0.08 <= gap_after <= 0.18
    # Audio energy at shifted Word 2 start is non-silent (word timestamps match waveform!)
    w2_s0 = int(new_words[1]["start"] * sr)
    w2_s1 = int(new_words[1]["end"] * sr)
    rms_w2 = float(np.sqrt(np.mean(trimmed[w2_s0:w2_s1] ** 2)))
    assert rms_w2 > 0.10


def test_release_music_on_and_contrasting_world_rotation(tmp_path: Path):
    st = load_state(tmp_path / "release_state.json")

    # Flagship report_digest opens on noir_cinema + music=True
    first_digest = suggest_variety(st, template="report_digest")
    assert first_digest["style_preset"] == "noir_cinema"
    assert first_digest["theme"] == "dark_glass"
    assert first_digest["music"] is True

    # Release Reels always keep music=True and rotate across 6 contrasting flagship worlds starting with forged_copper
    expected_release_set = {
        "forged_copper",
        "swiss_bold",
        "beast_pop",
        "cyber_blueprint",
        "retro_terminal",
        "neon_kinetic",
    }
    rel_presets = []
    for i in range(12):
        sug = suggest_variety(st, template="release")
        spec = get_style_preset(sug["style_preset"])
        assert sug["style_preset"] in expected_release_set
        assert sug["theme"] == spec.default_theme
        assert sug["music"] is True
        rel_presets.append(sug["style_preset"])
        record_sent(
            st,
            short_id=f"rel-{i}",
            template="release",
            category="release",
            style_preset=sug["style_preset"],
            opener_move=sug["opener_move"],
            theme=sug["theme"],
            accent=sug["accent"],
            music=sug["music"],
            sent_at=f"2026-12-{i + 1:02d}T10:00:00-06:00",
        )
    assert rel_presets[0] == "forged_copper"
    assert set(rel_presets) == expected_release_set
    for a, b in zip(rel_presets, rel_presets[1:]):
        assert a != b


def test_hook_tiles_per_card_accents_and_dark_synth_reveal_chimes():
    sb = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Tau v0.6.1 Dark Glass Showcase",
        "template": "release",
        "category": "release",
        "style_preset": "kinetic_word_pop",
        "scenes": [
            {
                "id": "hook",
                "block": "hook",
                "tts": "Four upgrades just landed.",
                "data": {
                    "headline": "TAU v0.6.1\n4 BIG UPGRADES",
                    "tiles": [
                        {"title": "Chat", "subtitle": "CRASH-PROOF", "icon": "shield", "accent": "cyan"},
                        {"title": "Workers", "subtitle": "ONE PING", "icon": "ping", "accent": "amber"},
                        {"title": "Autopilot", "subtitle": "$0 IDLE", "icon": "bolt", "accent": "violet"},
                        {"title": "Reels", "subtitle": "15S LOCAL", "icon": "reel", "accent": "emerald"},
                    ],
                    "cta_pill": "LIVE ON YOUR MACBOOK  →",
                },
            },
            {
                "id": "cards",
                "block": "card_stack",
                "tts": "Crash-proof replies and gentle steering.",
                "data": {
                    "headline": "BUILT FOR\nCALMER CHAT",
                    "cards": [
                        {
                            "title": "Crash-Proof Outbox",
                            "subtitle": "Never drops a reply mid-stream",
                            "icon": "shield",
                            "accent": "cyan",
                            "badge": "SAFE",
                            "badge_accent": "emerald",
                            "trigger_word": "replies",
                        },
                        {
                            "title": "Gentle Steering",
                            "subtitle": "Course-correct live without restarting",
                            "icon": "steer",
                            "accent": "violet",
                            "badge": "LIVE",
                            "trigger_word": "steering",
                        },
                    ],
                },
            },
        ],
    })
    assert sb.style.theme == "dark_glass"
    assert sb.style.music is True
    assert len(sb.scenes[0].parsed().tiles) == 4
    assert sb.scenes[1].parsed().cards[0].accent == "cyan"
    assert sb.scenes[1].parsed().cards[1].accent == "violet"

    # Dark synth bed + reveal chimes synthesize cleanly & respect pre-CTA ducking
    preset = THEME_STYLE_PRESETS["kinetic_word_pop"]
    bed = synth_ambient_bed(6.0, [2.0], theme_name="dark_glass", duck_after=4.5, preset=preset)
    assert bed.shape == (6 * SAMPLE_RATE, 2)
    assert float(np.sqrt(np.mean(bed[int(1.0 * SAMPLE_RATE):int(3.0 * SAMPLE_RATE)] ** 2))) > 0.01
    # After duck_after (4.5s), music bed is silent
    assert float(np.max(np.abs(bed[int(4.6 * SAMPLE_RATE):]))) < 1e-5

    sfx = synth_tactile_sfx(
        6.0,
        transition_times=[2.0],
        preset=preset,
        duck_after=4.5,
        reveal_times=[(0.5, 0), (1.2, 1), (4.8, 2)],
    )
    assert sfx.shape == (6 * SAMPLE_RATE, 2)
    # Reveal chime at 0.5s is audible; reveal chime after duck_after (4.8s) is suppressed
    assert float(np.max(np.abs(sfx[int(0.5 * SAMPLE_RATE):int(0.62 * SAMPLE_RATE)]))) > 0.01
    assert float(np.max(np.abs(sfx[int(4.8 * SAMPLE_RATE):]))) < 1e-5


def test_default_voice_ava_multilingual_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import asyncio

    assert DEFAULT_VOICE == "en-US-AvaMultilingualNeural"
    assert VOICE == "en-US-AvaMultilingualNeural"

    base_scene = [
        {
            "id": "h1",
            "block": "hook",
            "tts": "Four upgrades just landed.",
            "data": {"headline": "4 Upgrades"},
        }
    ]
    sb_default = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Default Voice Check",
        "style_preset": "kinetic_word_pop",
        "scenes": base_scene,
    })
    assert sb_default.style.voice == "en-US-AvaMultilingualNeural"

    sb_blank = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Blank Voice Fallback",
        "style": {"voice": "   "},
        "scenes": base_scene,
    })
    assert sb_blank.style.voice == "en-US-AvaMultilingualNeural"

    sb_override = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Override Voice Check",
        "style": {"voice": "en-US-AndrewNeural"},
        "scenes": base_scene,
    })
    assert sb_override.style.voice == "en-US-AndrewNeural"

    # Voice is part of the TTS cache key so switching defaults invalidates stale cache entries
    assert _cache_key("edge_tts", DEFAULT_VOICE, "+12%", "Hello") != _cache_key(
        "edge_tts", "en-US-AndrewNeural", "+12%", "Hello"
    )

    seen_voices: list[str] = []

    async def fake_synth_edge(text: str, rate: str, wav_path: Path, voice: str = VOICE, timeout_s: float = 20.0):
        seen_voices.append(voice)
        wav_path.write_bytes(b"RIFF0000WAVE")
        return ([{"text": "Hello", "start": 0.0, "end": 0.4}], 0.5)

    monkeypatch.setattr("scripts.audio._synth_edge_tts", fake_synth_edge)
    sc = SceneSpec.model_validate(base_scene[0])

    res_def = asyncio.run(synth_scene_cached(1, sc, "normal", tmp_path))
    assert res_def["engine"] == "edge_tts:en-US-AvaMultilingualNeural"
    assert seen_voices[-1] == "en-US-AvaMultilingualNeural"

    res_ov = asyncio.run(synth_scene_cached(1, sc, "normal", tmp_path, voice="en-US-BrianMultilingualNeural"))
    assert res_ov["engine"] == "edge_tts:en-US-BrianMultilingualNeural"
    assert seen_voices[-1] == "en-US-BrianMultilingualNeural"


def test_clone_voice_resolution_schema_and_cache_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from scripts.clone_tts import (
        MAX_WHISPER_RETRIES,
        compute_ref_fingerprint,
        is_clone_voice,
        resolve_clone_python,
        resolve_clone_voice,
    )

    assert MAX_WHISPER_RETRIES == 2
    assert is_clone_voice("clone:narrator")
    assert is_clone_voice("clone:/tmp/voice.wav")
    assert not is_clone_voice(DEFAULT_VOICE)

    # 1. Schema accepts long clone paths and rejects bare `clone:`
    long_path = "clone:" + "/a/very/long/portable/voices/directory/structure/speaker_alpha/ref.wav"
    assert len(long_path) > 64
    sb = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Clone Voice Schema Check",
        "style": {"voice": long_path},
        "scenes": [{"id": "h1", "block": "hook", "tts": "Hello.", "data": {"headline": "Hi"}}],
    })
    assert sb.style.voice == long_path

    with pytest.raises(ValidationError):
        Storyboard.model_validate({
            "schema_version": 1,
            "title": "Empty Clone Voice",
            "style": {"voice": "clone:   "},
            "scenes": [{"id": "h1", "block": "hook", "tts": "Hello.", "data": {"headline": "Hi"}}],
        })

    # 2. Named voice resolution via TAU_SHORTS_VOICES_DIR (<dir>/<name>/ref.wav + <dir>/<name>.wav)
    voices_dir = tmp_path / "voices"
    v_alpha_dir = voices_dir / "alpha"
    v_alpha_dir.mkdir(parents=True)
    alpha_wav = v_alpha_dir / "ref.wav"
    alpha_txt = v_alpha_dir / "ref.txt"
    alpha_wav.write_bytes(b"RIFF-ALPHA-V1")
    alpha_txt.write_text("Reference transcript for alpha.", encoding="utf-8")

    beta_wav = voices_dir / "beta.wav"
    beta_wav.write_bytes(b"RIFF-BETA-V1")

    monkeypatch.delenv("TAU_SHORTS_VOICES_DIR", raising=False)
    with pytest.raises(RuntimeError, match="TAU_SHORTS_VOICES_DIR"):
        resolve_clone_voice("clone:alpha")

    monkeypatch.setenv("TAU_SHORTS_VOICES_DIR", str(voices_dir))
    lbl_a, wav_a, txt_a = resolve_clone_voice("clone:alpha")
    assert lbl_a == "alpha"
    assert wav_a == alpha_wav.resolve()
    assert txt_a == "Reference transcript for alpha."

    lbl_b, wav_b, txt_b = resolve_clone_voice("clone:beta")
    assert lbl_b == "beta"
    assert wav_b == beta_wav.resolve()
    assert txt_b is None

    # 3. Direct file path resolution works even without TAU_SHORTS_VOICES_DIR
    monkeypatch.delenv("TAU_SHORTS_VOICES_DIR", raising=False)
    lbl_p, wav_p, txt_p = resolve_clone_voice(f"clone:{alpha_wav}")
    assert lbl_p == "alpha"
    assert wav_p == alpha_wav.resolve()
    assert txt_p == "Reference transcript for alpha."

    # 4. Path traversal in bare voice name is rejected
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve_clone_voice("clone:../escape", voices_dir=voices_dir)

    # 5. Cache isolation: different voices, edge-tts vs clone, and ref updates produce distinct keys
    fp_a1 = compute_ref_fingerprint(alpha_wav, txt_a)
    fp_b = compute_ref_fingerprint(beta_wav, txt_b)
    assert fp_a1 != fp_b
    k_edge = _cache_key("edge_tts", DEFAULT_VOICE, "+12%", "Hello world.")
    k_a1 = _cache_key("clone_tts", f"alpha:{fp_a1}", "normal", "Hello world.")
    k_b = _cache_key("clone_tts", f"beta:{fp_b}", "normal", "Hello world.")
    assert len({k_edge, k_a1, k_b}) == 3

    alpha_wav.write_bytes(b"RIFF-ALPHA-V2")
    fp_a2 = compute_ref_fingerprint(alpha_wav, txt_a)
    assert fp_a2 != fp_a1
    assert _cache_key("clone_tts", f"alpha:{fp_a2}", "normal", "Hello world.") != k_a1

    # 6. TAU_SHORTS_CLONE_PYTHON validation
    monkeypatch.setenv("TAU_SHORTS_CLONE_PYTHON", str(tmp_path / "missing-python"))
    with pytest.raises(FileNotFoundError, match="TAU_SHORTS_CLONE_PYTHON"):
        resolve_clone_python()


def test_clone_tts_mocked_pipeline_caching_and_retry_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import asyncio
    import wave

    from scripts.audio import build_master_audio
    from scripts.clone_tts import synth_clone_line

    # 1. Verify Whisper retry cap (max_retries capped at 2 -> at most 3 attempts total)
    tts_calls = 0
    stt_calls = 0

    class FakeTTS:
        def generate(self, **_kwargs):
            nonlocal tts_calls
            tts_calls += 1
            t = np.arange(int(0.8 * 24000), dtype=np.float32) / 24000.0
            audio = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
            yield SimpleNamespace(audio=audio, sample_rate=24000, token_count=20)

    class FakeSTTBad:
        def generate(self, _wav_path, *, language="en", word_timestamps=False):
            nonlocal stt_calls
            stt_calls += 1
            assert word_timestamps is True
            return SimpleNamespace(
                text="completely wrong transcript",
                segments=[{
                    "words": [
                        {"word": "completely", "start": 0.05, "end": 0.30},
                        {"word": "wrong", "start": 0.35, "end": 0.65},
                    ]
                }],
            )

    ref_wav = tmp_path / "voices" / "narrator" / "ref.wav"
    ref_wav.parent.mkdir(parents=True)
    ref_wav.write_bytes(b"RIFF0000WAVE")
    (ref_wav.parent / "ref.txt").write_text("Sample narrator clip.", encoding="utf-8")

    out_wav = tmp_path / "capped.wav"
    cap_res = synth_clone_line(
        tts=FakeTTS(),
        stt=FakeSTTBad(),
        text="Verify retry cap behavior.",
        ref_wav=ref_wav,
        ref_text="Sample narrator clip.",
        out_wav=out_wav,
        max_retries=99,  # MUST be capped at MAX_WHISPER_RETRIES (2 -> 3 attempts)
    )
    assert tts_calls == 3
    assert stt_calls == 3
    assert cap_res["attempts"] == 3
    assert out_wav.is_file()
    assert len(cap_res["words"]) == 2

    # 2. Verify full build_master_audio batching + trim_dead_air + -14 LUFS + SHA-256 cache reuse
    batch_invocations: list[list[str]] = []

    def fake_clone_batch(ref_wav_p, ref_text_p, items, sample_rate=SAMPLE_RATE, max_retries=2, clone_python=None):
        batch_invocations.append([it["id"] for it in items])
        assert ref_wav_p == ref_wav.resolve()
        assert ref_text_p == "Sample narrator clip."
        assert max_retries == 2
        out = []
        for it in items:
            # Write valid 48kHz mono PCM WAV with 0.25s lead silence + tone + 0.40s gap + tone
            t_seg = np.arange(int(0.25 * sample_rate), dtype=np.float32) / sample_rate
            tone = (0.25 * np.sin(2 * np.pi * 330.0 * t_seg)).astype(np.float32)
            samples = np.concatenate([
                np.zeros(int(0.25 * sample_rate), dtype=np.float32),
                tone,
                np.zeros(int(0.40 * sample_rate), dtype=np.float32),
                tone,
            ])
            pcm = (np.clip(samples, -0.99, 0.99) * 32767.0).astype(np.int16)
            wav_dst = Path(it["out_wav"])
            wav_dst.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(wav_dst), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())
            out.append({
                "id": it["id"],
                "wav_path": str(wav_dst),
                "speech_dur": round(len(samples) / float(sample_rate), 4),
                "words": [
                    {"text": "Alpha.", "start": 0.25, "end": 0.50},
                    {"text": "Beta.", "start": 0.90, "end": 1.15},
                ],
                "asr_text": "Alpha. Beta.",
                "similarity": 1.0,
                "attempts": 1,
            })
        return out

    monkeypatch.setenv("TAU_SHORTS_VOICES_DIR", str(tmp_path / "voices"))
    monkeypatch.setattr("scripts.audio._run_clone_tts_batch", fake_clone_batch)

    sb = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Clone Audio Pipeline Test",
        "style_preset": "kinetic_word_pop",
        "style": {"voice": "clone:narrator", "music": True},
        "scenes": [
            {"id": "s1", "block": "hook", "tts": "Alpha. Beta.", "data": {"headline": "Scene 1"}},
            {"id": "s2", "block": "action_close", "tts": "Gamma. Delta.", "data": {"headline": "Done", "cta_text": "Ship it"}},
        ],
    })
    cache_dir = tmp_path / "cache"
    tl1 = asyncio.run(build_master_audio(sb, work_dir=tmp_path / "w1", cache_dir=cache_dir))
    assert batch_invocations == [["s1", "s2"]], "uncached scenes should batch into ONE MLX helper call"
    assert tl1["engines"] == ["clone_tts:narrator"]
    assert tl1["cache_hits"] == 0
    assert tl1["total_voiced_scenes"] == 2
    assert Path(tl1["master_audio"]).is_file()
    # Dead air inside each scene was tightened by trim_dead_air (1.15s -> < 0.80s)
    assert tl1["scenes"][0]["speech_dur"] < 0.85

    # Second run with same storyboard + cache_dir -> 100% cache hit, ZERO helper calls
    tl2 = asyncio.run(build_master_audio(sb, work_dir=tmp_path / "w2", cache_dir=cache_dir))
    assert len(batch_invocations) == 1
    assert tl2["cache_hits"] == 2
    assert tl2["engines"] == ["clone_tts:narrator"]


def test_short_brief_video_security_nits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import asyncio
    import importlib.util
    import subprocess
    import wave

    from scripts.audio import _synth_macos_say, build_master_audio
    from scripts.clone_tts import SETUP_GUIDANCE, resolve_clone_python, resolve_clone_voice

    # 1. macOS `say` passes `--` before text so leading `-f /etc/passwd` is treated as literal speech
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        if cmd[0] == "say":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"FORM" + b"\x00" * 200)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ffmpeg":
            dst = Path(cmd[-1])
            with wave.open(str(dst), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(b"\x00\x00" * int(SAMPLE_RATE * 0.5))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="0.5\n", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr("scripts.audio.subprocess.run", fake_run)
    _synth_macos_say("-f /etc/passwd", "normal", tmp_path / "say.wav")
    say_cmd = next(c for c in seen_cmds if c[0] == "say")
    assert say_cmd[-2:] == ["--", "-f /etc/passwd"]

    # 2. `clone:<name>` is NOT shadowed by a same-named file/dir in CWD
    voices_dir = tmp_path / "voices"
    (voices_dir / "alpha").mkdir(parents=True)
    real_wav = voices_dir / "alpha" / "ref.wav"
    real_wav.write_bytes(b"RIFF-REAL")
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "alpha").write_text("decoy in cwd", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("TAU_SHORTS_VOICES_DIR", str(voices_dir))
    lbl, resolved_wav, _txt = resolve_clone_voice("clone:alpha")
    assert lbl == "alpha"
    assert resolved_wav == real_wav.resolve()

    # 3. Direct-path `clone:/abs/path/ref.wav` emits ONLY sanitized `clone:<label>` in metadata/timeline
    def fake_batch(_ref_wav, _ref_text, items, sample_rate=SAMPLE_RATE, max_retries=2, clone_python=None):
        out = []
        for it in items:
            dst = Path(it["out_wav"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(dst), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(b"\x00\x00" * int(sample_rate * 0.4))
            out.append({
                "id": it["id"],
                "wav_path": str(dst),
                "speech_dur": 0.4,
                "words": [{"text": "Hello", "start": 0.05, "end": 0.3}],
                "asr_text": "Hello",
                "similarity": 1.0,
                "attempts": 1,
            })
        return out

    monkeypatch.setattr("scripts.audio._run_clone_tts_batch", fake_batch)
    monkeypatch.undo()  # restore subprocess.run for ffmpeg loudnorm below
    monkeypatch.setenv("TAU_SHORTS_VOICES_DIR", str(voices_dir))
    monkeypatch.setattr("scripts.audio._run_clone_tts_batch", fake_batch)
    sb = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Sanitized Voice Metadata Test",
        "style_preset": "kinetic_word_pop",
        "style": {"voice": f"clone:{real_wav}", "music": False},
        "scenes": [{"id": "s1", "block": "hook", "tts": "Hello.", "data": {"headline": "Hi"}}],
    })
    cache_dir = tmp_path / "sanitized_cache"
    tl = asyncio.run(build_master_audio(sb, work_dir=tmp_path / "work_sanitized", cache_dir=cache_dir))
    assert tl["voice"] == "clone:alpha"
    assert str(real_wav) not in tl["voice"]
    meta_files = list(cache_dir.glob("*.json"))
    assert len(meta_files) == 1
    meta_blob = meta_files[0].read_text(encoding="utf-8")
    assert '"voice": "clone:alpha"' in meta_blob
    assert str(real_wav) not in meta_blob

    # 4. `resolve_clone_python` raises clean RuntimeError(SETUP_GUIDANCE) when mlx_audio is unavailable
    monkeypatch.delenv("TAU_SHORTS_CLONE_PYTHON", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "mlx_audio" else object())
    monkeypatch.setattr("scripts.clone_tts._python_has_mlx_audio", lambda _exe: False)
    with pytest.raises(RuntimeError) as exc_info:
        resolve_clone_python()
    assert "TAU_SHORTS_CLONE_PYTHON" in str(exc_info.value)
    assert SETUP_GUIDANCE in str(exc_info.value)


def test_four_new_studio_dark_presets_palettes_overlays_and_audio():
    from scripts.blocks import build_caption_chunks, build_scene_assets, draw_captions, draw_chrome, draw_scene_content
    from PIL import Image

    expected = {
        "forged_copper": (FORGED_COPPER_PALETTE, (8, 9, 13), "forged_warm", "forged", False, False),
        "cyber_blueprint": (CYBER_BLUEPRINT_PALETTE, (6, 11, 20), "cyber_pulse", "tick", False, False),
        "neon_kinetic": (NEON_KINETIC_PALETTE, (5, 6, 10), "neon_bass", "pop", True, False),
        "noir_cinema": (NOIR_CINEMA_PALETTE, (11, 13, 18), "noir_pad", "chime", False, True),
    }

    sc = Scaler(720, 1280)
    for preset_name, (exp_pal, exp_bg, exp_music, exp_sfx, exp_neon, exp_serif) in expected.items():
        spec = get_style_preset(preset_name)
        assert spec.default_theme == "dark_glass"
        assert spec.default_music is True
        assert spec.music_style == exp_music
        assert spec.sfx_style == exp_sfx
        assert spec.neon_captions is exp_neon
        assert spec.serif_headlines is exp_serif

        pal = get_theme("dark_glass", preset=spec)
        assert pal is exp_pal
        assert pal.is_dark is True
        assert pal.bg == exp_bg

        # Background texture + atmospheric finish build cleanly at 720p
        bg_tex = build_background_texture(sc, pal, preset=spec)
        assert bg_tex.size[0] > sc.w and bg_tex.size[1] > sc.h
        atm = build_atmosphere_overlay(sc, pal, preset=spec)
        if preset_name in ("forged_copper", "cyber_blueprint", "noir_cinema"):
            assert atm is not None and atm.size == (sc.w, sc.h)

        # Ambient bed + SFX synthesize cleanly and duck cleanly before CTA
        bed = synth_ambient_bed(4.0, [1.5], theme_name="dark_glass", duck_after=3.0, preset=spec)
        assert bed.shape == (4 * SAMPLE_RATE, 2)
        assert float(np.sqrt(np.mean(bed[int(0.8 * SAMPLE_RATE):int(2.2 * SAMPLE_RATE)] ** 2))) > 0.008
        assert float(np.max(np.abs(bed[int(3.1 * SAMPLE_RATE):]))) < 1e-5

        sfx = synth_tactile_sfx(4.0, [1.5], preset=spec, duck_after=3.0, reveal_times=[(0.4, 0), (3.4, 1)])
        assert sfx.shape == (4 * SAMPLE_RATE, 2)
        assert float(np.max(np.abs(sfx[int(1.5 * SAMPLE_RATE):int(1.7 * SAMPLE_RATE)]))) > 0.008
        assert float(np.max(np.abs(sfx[int(3.4 * SAMPLE_RATE):]))) < 1e-5

        # Full frame draw smoke test across hook + card_stack + action_close + captions + chrome
        sb = Storyboard.model_validate({
            "schema_version": 1,
            "title": f"Showcase {preset_name}",
            "template": "release",
            "category": "release",
            "style_preset": preset_name,
            "scenes": [
                {
                    "id": "s1",
                    "block": "hook",
                    "tts": "Studio craft.",
                    "data": {
                        "headline": "STUDIO\nCRAFT →",
                        "tiles": [
                            {"title": "One", "subtitle": "FAST", "icon": "bolt"},
                            {"title": "Two", "subtitle": "CRISP", "icon": "shield"},
                        ],
                    },
                },
                {
                    "id": "s2",
                    "block": "card_stack",
                    "tts": "Clean cards.",
                    "data": {
                        "headline": "KEY DETAILS",
                        "cards": [{"title": "Signal", "subtitle": "Zero noise", "icon": "spark", "badge": "LIVE"}],
                    },
                },
                {
                    "id": "s3",
                    "block": "action_close",
                    "tts": "Reply now.",
                    "data": {"headline": "READY", "cta_text": "Reply 1-4", "subtext": "Fast brief"},
                },
            ],
        })
        timeline = {
            "total_duration": 6.0,
            "scenes": [
                {"id": "s1", "block": "hook", "start": 0.0, "end": 2.0, "duration": 2.0, "speech_start": 0.1, "speech_dur": 1.4, "words": [{"text": "Studio", "start": 0.1, "end": 0.6, "rel_start": 0.1, "rel_end": 0.6}, {"text": "craft.", "start": 0.65, "end": 1.2, "rel_start": 0.65, "rel_end": 1.2}]},
                {"id": "s2", "block": "card_stack", "start": 2.0, "end": 4.0, "duration": 2.0, "speech_start": 2.1, "speech_dur": 1.4, "words": [{"text": "Clean", "start": 2.1, "end": 2.5, "rel_start": 0.1, "rel_end": 0.5}, {"text": "cards.", "start": 2.55, "end": 3.0, "rel_start": 0.55, "rel_end": 1.0}]},
                {"id": "s3", "block": "action_close", "start": 4.0, "end": 6.0, "duration": 2.0, "speech_start": 4.3, "speech_dur": 1.2, "words": [{"text": "Reply", "start": 4.3, "end": 4.7, "rel_start": 0.3, "rel_end": 0.7}, {"text": "now.", "start": 4.75, "end": 5.2, "rel_start": 0.75, "rel_end": 1.2}]},
            ],
        }
        assets = build_scene_assets(sb, timeline, sc, pal, preset=spec)
        for idx, tl_sc in enumerate(timeline["scenes"]):
            canvas = Image.new("RGBA", (sc.w, sc.h), (*pal.bg, 255))
            draw_scene_content(canvas, tl_sc, assets, sc, pal, 1.0)
            chunks = build_caption_chunks(tl_sc["words"], max_words=3 if spec.neon_captions else 4)
            draw_captions(canvas, chunks, tl_sc["start"] + 0.3, assets[tl_sc["id"]]["accent"], sc, pal, kinetic=spec.kinetic_captions, preset=spec)
            draw_chrome(canvas, sb, timeline, tl_sc["start"] + 1.0, idx, assets[tl_sc["id"]]["accent"], sc, pal, preset=spec)
            assert canvas.size == (sc.w, sc.h)


def test_default_voice_env_and_shorts_config_override_with_ava_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import asyncio
    import wave
    from scripts.audio import build_master_audio
    from scripts.clone_tts import resolve_clone_python, resolve_clone_voice
    from scripts.config import load_shorts_config, resolve_default_voice

    base_scene = [{"id": "h1", "block": "hook", "tts": "Hello world.", "data": {"headline": "Hello"}}]

    # 1. Portable fallback default is always Ava when neither env nor config is set
    assert resolve_default_voice() == "en-US-AvaMultilingualNeural"

    # 2. Local shorts-config.json sets default_voice, voices_dir, and clone_python
    voices_dir = tmp_path / "voices"
    (voices_dir / "studio").mkdir(parents=True)
    ref_wav = voices_dir / "studio" / "ref.wav"
    ref_wav.write_bytes(b"RIFF-STUDIO")
    fake_py = tmp_path / "fake_mlx_py"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    cfg_path = tmp_path / "shorts-config.json"
    cfg_path.write_text(
        json.dumps({
            "default_voice": "clone:studio",
            "voices_dir": str(voices_dir),
            "clone_python": str(fake_py),
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("TAU_SHORTS_CONFIG_FILE", str(cfg_path))
    assert load_shorts_config()["default_voice"] == "clone:studio"
    assert resolve_default_voice() == "clone:studio"

    sb_cfg = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Config Default Voice",
        "style_preset": "forged_copper",
        "scenes": base_scene,
    })
    assert sb_cfg.style.voice == "clone:studio"

    lbl, rwav, _rtxt = resolve_clone_voice("clone:studio")
    assert lbl == "studio" and rwav == ref_wav.resolve()
    assert resolve_clone_python() == str(fake_py)

    # 3. TAU_SHORTS_DEFAULT_VOICE env var overrides shorts-config.json
    monkeypatch.setenv("TAU_SHORTS_DEFAULT_VOICE", "en-US-BrianMultilingualNeural")
    assert resolve_default_voice() == "en-US-BrianMultilingualNeural"
    sb_env = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Env Override Voice",
        "scenes": base_scene,
    })
    assert sb_env.style.voice == "en-US-BrianMultilingualNeural"

    # 4. Explicit storyboard style.voice overrides both env and config
    sb_explicit = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Explicit Storyboard Voice",
        "style": {"voice": "en-US-AndrewNeural"},
        "scenes": base_scene,
    })
    assert sb_explicit.style.voice == "en-US-AndrewNeural"

    # 5. Unavailable configured clone voice falls back smoothly to Ava (no crash!)
    monkeypatch.delenv("TAU_SHORTS_DEFAULT_VOICE", raising=False)
    broken_cfg = tmp_path / "broken-shorts-config.json"
    broken_cfg.write_text(
        json.dumps({
            "default_voice": "clone:missing_voice",
            "voices_dir": str(tmp_path / "nonexistent_voices"),
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("TAU_SHORTS_CONFIG_FILE", str(broken_cfg))

    seen_edge_voices: list[str] = []

    async def fake_edge(text: str, rate: str, wav_path: Path, voice: str = VOICE, timeout_s: float = 20.0):
        seen_edge_voices.append(voice)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"\x00\x00" * int(SAMPLE_RATE * 0.4))
        return ([{"text": "Hello", "start": 0.05, "end": 0.3}], 0.4)

    monkeypatch.setattr("scripts.audio._synth_edge_tts", fake_edge)
    sb_fb = Storyboard.model_validate({
        "schema_version": 1,
        "title": "Fallback To Ava Test",
        "style_preset": "noir_cinema",
        "scenes": base_scene,
    })
    assert sb_fb.style.voice == "clone:missing_voice"
    tl = asyncio.run(build_master_audio(sb_fb, work_dir=tmp_path / "fb_work", cache_dir=tmp_path / "fb_cache"))
    assert tl["voice"] == DEFAULT_VOICE
    assert tl["engines"] == [f"edge_tts:{DEFAULT_VOICE}"]
    assert seen_edge_voices == [DEFAULT_VOICE]


def test_four_non_obsidian_visual_worlds_palettes_overlays_audio_and_frames():
    from PIL import Image
    from scripts.blocks import build_caption_chunks, build_scene_assets, draw_captions, draw_chrome, draw_scene_content

    expected = {
        "beast_pop": (BEAST_POP_PALETTE, "dark_glass", True, (14, 72, 232), "beast_upbeat", "beast", "beast_pop", True, False),
        "cozy_core": (COZY_CORE_PALETTE, "warm_paper", False, (247, 239, 226), "cozy_lofi", "cozy", "cozy_core", False, True),
        "swiss_bold": (SWISS_BOLD_PALETTE, "warm_paper", False, (245, 243, 238), "swiss_editorial", "swiss", "swiss_bold", False, False),
        "retro_terminal": (RETRO_TERMINAL_PALETTE, "dark_glass", True, (5, 12, 7), "retro_8bit", "retro_8bit", "retro_terminal", False, False),
    }

    sc = Scaler(720, 1280)
    rendered_means: dict[str, tuple[float, float, float]] = {}

    for preset_name, (exp_pal, exp_theme, exp_dark, exp_bg, exp_music, exp_sfx, exp_cap, exp_stroke, exp_serif) in expected.items():
        spec = get_style_preset(preset_name)
        assert spec.default_theme == exp_theme
        assert spec.default_music is True
        assert spec.music_style == exp_music
        assert spec.sfx_style == exp_sfx
        assert spec.caption_style == exp_cap
        assert spec.stroke_headlines is exp_stroke
        assert spec.serif_headlines is exp_serif

        pal = get_theme(exp_theme, preset=spec)
        assert pal is exp_pal
        assert pal.is_dark is exp_dark
        assert pal.bg == exp_bg

        bg_base = build_background_base(sc, pal, preset=spec)
        if preset_name in ("beast_pop", "cozy_core", "retro_terminal"):
            assert bg_base is not None and bg_base.size == (sc.w, sc.h)
        bg_tex = build_background_texture(sc, pal, preset=spec)
        assert bg_tex.size[0] > sc.w and bg_tex.size[1] > sc.h
        atm = build_atmosphere_overlay(sc, pal, preset=spec)
        assert atm is not None and atm.size == (sc.w, sc.h)

        # Distinct ambient music bed & SFX synthesize cleanly and duck to dry silence before CTA
        bed = synth_ambient_bed(4.0, [1.5], theme_name=exp_theme, duck_after=3.0, preset=spec)
        assert bed.shape == (4 * SAMPLE_RATE, 2)
        assert float(np.sqrt(np.mean(bed[int(0.8 * SAMPLE_RATE):int(2.2 * SAMPLE_RATE)] ** 2))) > 0.008
        assert float(np.max(np.abs(bed[int(3.1 * SAMPLE_RATE):]))) < 1e-5

        sfx = synth_tactile_sfx(4.0, [1.5], preset=spec, duck_after=3.0, reveal_times=[(0.4, 0), (3.4, 1)])
        assert sfx.shape == (4 * SAMPLE_RATE, 2)
        assert float(np.max(np.abs(sfx[int(1.5 * SAMPLE_RATE):int(1.65 * SAMPLE_RATE)]))) > 0.008
        assert float(np.max(np.abs(sfx[int(3.4 * SAMPLE_RATE):]))) < 1e-5

        # Full frame draw smoke test across hook + card_stack + action_close + captions + chrome
        sb = Storyboard.model_validate({
            "schema_version": 1,
            "title": f"World {preset_name}",
            "template": "report_digest",
            "category": "report_digest",
            "style_preset": preset_name,
            "scenes": [
                {
                    "id": "s1",
                    "block": "hook",
                    "tts": "Bold new world.",
                    "data": {
                        "headline": "NEW VISUAL\nWORLD",
                        "tiles": [
                            {"title": "Mood", "subtitle": "DISTINCT", "icon": "spark"},
                            {"title": "Sound", "subtitle": "CUSTOM", "icon": "bolt"},
                        ],
                    },
                },
                {
                    "id": "s2",
                    "block": "card_stack",
                    "tts": "Crisp cards.",
                    "data": {
                        "headline": "DESIGN SYSTEM",
                        "cards": [
                            {"title": "Palette", "subtitle": "Unmistakable color world", "icon": "shield", "badge": "LIVE"},
                            {"title": "Motion", "subtitle": "Tailored rhythm and sound", "icon": "reel", "badge": "SYNC"},
                        ],
                    },
                },
                {
                    "id": "s3",
                    "block": "action_close",
                    "tts": "Reply now.",
                    "data": {"headline": "PICK YOURS", "cta_text": "Reply favorite world", "subtext": "Zero extra tokens"},
                },
            ],
        })
        timeline = {
            "total_duration": 6.0,
            "scenes": [
                {"id": "s1", "block": "hook", "start": 0.0, "end": 2.0, "duration": 2.0, "speech_start": 0.1, "speech_dur": 1.4, "words": [{"text": "Bold", "start": 0.1, "end": 0.5, "rel_start": 0.1, "rel_end": 0.5}, {"text": "new", "start": 0.55, "end": 0.85, "rel_start": 0.55, "rel_end": 0.85}, {"text": "world.", "start": 0.9, "end": 1.4, "rel_start": 0.9, "rel_end": 1.4}]},
                {"id": "s2", "block": "card_stack", "start": 2.0, "end": 4.0, "duration": 2.0, "speech_start": 2.1, "speech_dur": 1.4, "words": [{"text": "Crisp", "start": 2.1, "end": 2.6, "rel_start": 0.1, "rel_end": 0.6}, {"text": "cards.", "start": 2.65, "end": 3.2, "rel_start": 0.65, "rel_end": 1.2}]},
                {"id": "s3", "block": "action_close", "start": 4.0, "end": 6.0, "duration": 2.0, "speech_start": 4.3, "speech_dur": 1.2, "words": [{"text": "Reply", "start": 4.3, "end": 4.7, "rel_start": 0.3, "rel_end": 0.7}, {"text": "now.", "start": 4.75, "end": 5.2, "rel_start": 0.75, "rel_end": 1.2}]},
            ],
        }
        assets = build_scene_assets(sb, timeline, sc, pal, preset=spec)
        for idx, tl_sc in enumerate(timeline["scenes"]):
            canvas = bg_base.copy() if bg_base is not None else Image.new("RGBA", (sc.w, sc.h), (*pal.bg, 255))
            canvas.alpha_composite(atm)
            draw_scene_content(canvas, tl_sc, assets, sc, pal, 1.2)
            chunks = build_caption_chunks(tl_sc["words"], max_words=3 if spec.caption_style == "beast_pop" else 4)
            draw_captions(canvas, chunks, tl_sc["start"] + 0.3, assets[tl_sc["id"]]["accent"], sc, pal, kinetic=spec.kinetic_captions, preset=spec)
            draw_chrome(canvas, sb, timeline, tl_sc["start"] + 1.0, idx, assets[tl_sc["id"]]["accent"], sc, pal, preset=spec)
            assert canvas.size == (sc.w, sc.h)
            if idx == 0:
                arr = np.asarray(canvas.convert("RGB"), dtype=np.float32)
                rendered_means[preset_name] = (float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean()))

    # Verify visual worlds have genuinely contrasting average RGB signatures
    assert rendered_means["beast_pop"][2] > rendered_means["beast_pop"][0] + 60.0  # saturated blue backdrop
    assert rendered_means["cozy_core"][0] > 195.0 and rendered_means["cozy_core"][0] > rendered_means["cozy_core"][2] + 10.0  # warm oat-cream
    assert rendered_means["swiss_bold"][0] > 180.0 and rendered_means["swiss_bold"][1] > 175.0  # crisp gallery white
    assert rendered_means["retro_terminal"][1] > rendered_means["retro_terminal"][0] and rendered_means["retro_terminal"][1] < 60.0  # deep phosphor CRT


def test_scene1_lead_in_pad_and_pre_speech_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Scene 1 prepends a 550ms lead-in pad (first word >= 0.50s, visuals at t=0.00s) and
    trim_dead_air + clone_tts preserve >=80ms pre-speech onset margin so leading unvoiced
    stop consonants (T/P/K/S) are never clipped."""
    import asyncio
    import wave

    from scripts.audio import (
        PRE_SPEECH_MARGIN_S,
        SCENE1_LEAD_IN_S,
        build_master_audio,
    )
    from scripts.clone_tts import (
        EDGE_TRIM_THRESH,
        PRE_SPEECH_MARGIN_S as CLONE_PRE_SPEECH_MARGIN_S,
        _trim_rough_edges,
    )

    sr = SAMPLE_RATE
    assert SCENE1_LEAD_IN_S >= 0.55
    assert PRE_SPEECH_MARGIN_S >= 0.08
    assert CLONE_PRE_SPEECH_MARGIN_S >= 0.08
    assert EDGE_TRIM_THRESH <= 0.004

    # 1. Short leading silence (70ms < 85ms margin) must NOT be trimmed at all
    t_short = np.arange(int(0.25 * sr), dtype=np.float32) / sr
    tone = (0.30 * np.sin(2 * np.pi * 440.0 * t_short)).astype(np.float32)
    short_lead = np.concatenate([np.zeros(int(0.07 * sr), dtype=np.float32), tone])
    short_words = [{"text": "Start", "start": 0.07, "end": 0.32}]
    trimmed_short, words_short = trim_dead_air(short_lead, short_words, sr=sr)
    assert len(trimmed_short) == len(short_lead)
    assert abs(words_short[0]["start"] - 0.07) < 1e-4

    # 2. Longer leading silence (0.30s) retains >= 80ms pre-speech onset safety margin
    long_lead = np.concatenate([np.zeros(int(0.30 * sr), dtype=np.float32), tone])
    long_words = [{"text": "Speech", "start": 0.30, "end": 0.55}]
    trimmed_long, words_long = trim_dead_air(long_lead, long_words, sr=sr)
    assert words_long[0]["start"] >= 0.08
    # Pre-speech margin audio right before the tone is intact and tone energy matches shifted timestamp
    w0_s0 = int(words_long[0]["start"] * sr)
    w0_s1 = int(words_long[0]["end"] * sr)
    assert float(np.sqrt(np.mean(trimmed_long[w0_s0:w0_s1] ** 2))) > 0.15

    # 2b. clone_tts._trim_rough_edges preserves low-energy unvoiced stop consonant (e.g. 'T' burst at 0.005)
    sr24 = 24000
    plosive_burst = (0.005 * np.sin(2 * np.pi * 3500.0 * (np.arange(int(0.035 * sr24), dtype=np.float32) / sr24))).astype(np.float32)
    vowel = (0.28 * np.sin(2 * np.pi * 220.0 * (np.arange(int(0.20 * sr24), dtype=np.float32) / sr24))).astype(np.float32)
    raw_clone = np.concatenate([
        np.zeros(int(0.25 * sr24), dtype=np.float32),
        plosive_burst,
        vowel,
        np.zeros(int(0.15 * sr24), dtype=np.float32),
    ])
    trimmed_clone = _trim_rough_edges(raw_clone, sr24)
    # Plosive onset must sit >= 80ms into trimmed_clone with its 0.005 peak intact (not faded or clipped!)
    burst_hits = np.where(np.abs(trimmed_clone) >= 0.004)[0]
    assert len(burst_hits) > 0
    burst_onset_s = burst_hits[0] / float(sr24)
    assert burst_onset_s >= 0.08, f"Expected >=80ms margin before plosive burst, got {burst_onset_s:.4f}s"
    burst_slice = trimmed_clone[burst_hits[0]: burst_hits[0] + len(plosive_burst)]
    assert float(np.max(np.abs(burst_slice))) >= 0.0045

    # 2c. trim_dead_air refuses to trim into a leading plosive even if Whisper timestamp is late
    late_plosive = np.zeros(int(0.30 * sr), dtype=np.float32)
    p_s0 = int(0.10 * sr)
    late_plosive[p_s0: p_s0 + int(0.025 * sr)] = 0.045
    late_audio = np.concatenate([late_plosive, tone])
    late_words = [{"text": "Tau", "start": 0.30, "end": 0.55}]
    trimmed_late, words_late = trim_dead_air(late_audio, late_words, sr=sr)
    assert len(trimmed_late) == len(late_audio)
    assert abs(words_late[0]["start"] - 0.30) < 1e-4

    # 3. Full build_master_audio prepends >= 0.55s lead-in before Scene 1 speech & shifts word timings
    synth_wav = tmp_path / "scene1_raw.wav"
    # Raw scene WAV: 0.22s lead silence + 0.35s voiced tone + 0.10s tail
    t_v = np.arange(int(0.35 * sr), dtype=np.float32) / sr
    voiced = (0.32 * np.sin(2 * np.pi * 520.0 * t_v)).astype(np.float32)
    raw_scene = np.concatenate([
        np.zeros(int(0.22 * sr), dtype=np.float32),
        voiced,
        np.zeros(int(0.10 * sr), dtype=np.float32),
    ])
    with wave.open(str(synth_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(raw_scene, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

    async def _fake_synth_scene_cached(scene_idx, text, pace, cache_dir, **kwargs):
        return {
            "index": scene_idx,
            "wav_path": str(synth_wav),
            "speech_dur": round(len(raw_scene) / float(sr), 4),
            "words": [
                {"text": "First", "start": 0.22, "end": 0.39},
                {"text": "word.", "start": 0.40, "end": 0.57},
            ],
            "engine": "mock_tts",
            "voice": "en-US-AvaMultilingualNeural",
            "cache_hit": False,
        }

    import scripts.audio as audio_mod

    monkeypatch.setattr(audio_mod, "synth_scene_cached", _fake_synth_scene_cached)

    sb = Storyboard.model_validate({
        "schema_version": 1,
        "short_id": "short-leadin-test",
        "template": "report_digest",
        "category": "report_digest",
        "title": "Lead-In Test",
        "style_preset": "beast_pop",
        "style": {"theme": "dark_glass", "accent": "yellow", "pace": "brisk", "music": False},
        "caption": {"summary": "Verify opening lead-in pad."},
        "action": {"type": "none", "prompt": ""},
        "scenes": [
            {
                "id": "s1",
                "block": "hook",
                "tts": "First word.",
                "data": {"headline": "CLEAN START"},
            },
            {
                "id": "s2",
                "block": "action_close",
                "tts": "First word.",
                "data": {"headline": "DONE", "cta_text": "All set"},
            },
        ],
    })

    work_dir = tmp_path / "work"
    timeline = asyncio.run(
        build_master_audio(
            sb,
            work_dir,
            cache_dir=tmp_path / "cache",
            offline_tts=True,
        )
    )
    sc1 = timeline["scenes"][0]
    assert sc1["start"] == 0.0
    assert sc1["speech_start"] >= SCENE1_LEAD_IN_S - 1e-4
    first_word = sc1["words"][0]
    assert first_word["start"] >= 0.50, f"Scene 1 first word must start >= 0.50s, got {first_word}"
    assert first_word["start"] >= SCENE1_LEAD_IN_S + 0.08 - 1e-3
    assert abs(first_word["rel_start"] - first_word["start"]) < 1e-4

    # Verify actual mastered waveform is silent during the opening 500ms and energetic at word 1!
    master_wav = Path(timeline["master_audio"])
    with wave.open(str(master_wav), "rb") as wf:
        nch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        mixed = pcm.reshape(-1, nch).mean(axis=1) if nch > 1 else pcm
    lead_rms = float(np.sqrt(np.mean(mixed[: int(0.50 * sr)] ** 2)))
    w1_s0 = int(first_word["start"] * sr)
    w1_s1 = int(first_word["end"] * sr)
    w1_rms = float(np.sqrt(np.mean(mixed[w1_s0:w1_s1] ** 2)))
    assert lead_rms < 0.005, f"opening 500ms should be silent lead-in, got rms={lead_rms}"
    assert w1_rms > 0.05, f"first word window should contain speech energy, got rms={w1_rms}"


def test_workspace_shorts_config_cannot_override_clone_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """Security invariant (M8): agent-writable workspace `memory/shorts-config.json` must NEVER
    set or override `clone_python`; only `TAU_SHORTS_CLONE_PYTHON` or owner `~/.config/tau/shorts.json`
    may configure the clone executable path."""
    import scripts.config as cfg_mod

    monkeypatch.delenv("TAU_SHORTS_CONFIG_FILE", raising=False)
    monkeypatch.delenv("TAU_SHORTS_CLONE_PYTHON", raising=False)

    xdg_dir = tmp_path / "xdg"
    user_cfg_path = xdg_dir / "tau" / "shorts.json"
    user_cfg_path.parent.mkdir(parents=True)
    ws_cfg_path = tmp_path / "workspace" / "memory" / "shorts-config.json"
    ws_cfg_path.parent.mkdir(parents=True)

    trusted_py = tmp_path / "trusted_python"
    trusted_py.write_text("#!/bin/sh\n", encoding="utf-8")
    evil_py = tmp_path / "evil_python"
    evil_py.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    monkeypatch.setattr(cfg_mod, "_workspace_config_path", lambda: ws_cfg_path)

    # 1. Workspace config attempts to inject clone_python with no user config -> ignored!
    ws_cfg_path.write_text(
        json.dumps({
            "default_voice": "en-US-BrianMultilingualNeural",
            "clone_python": str(evil_py),
        }),
        encoding="utf-8",
    )
    merged = cfg_mod.load_shorts_config()
    assert merged.get("default_voice") == "en-US-BrianMultilingualNeural"
    assert "clone_python" not in merged
    assert cfg_mod.resolve_configured_clone_python() == ""
    assert "ignoring 'clone_python' in workspace config" in capsys.readouterr().err

    # 2. Owner ~/.config/tau/shorts.json sets clone_python; workspace attempt cannot override it!
    user_cfg_path.write_text(
        json.dumps({
            "default_voice": "clone:studio",
            "voices_dir": str(tmp_path / "voices"),
            "clone_python": str(trusted_py),
        }),
        encoding="utf-8",
    )
    merged2 = cfg_mod.load_shorts_config()
    assert merged2.get("clone_python") == str(trusted_py)
    assert cfg_mod.resolve_configured_clone_python() == str(trusted_py)

    # 3. TAU_SHORTS_CLONE_PYTHON env var still takes precedence over owner config
    env_py = tmp_path / "env_python"
    monkeypatch.setenv("TAU_SHORTS_CLONE_PYTHON", str(env_py))
    assert cfg_mod.resolve_configured_clone_python() == str(env_py)

