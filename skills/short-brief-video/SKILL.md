---
name: short-brief-video
description: Generate vertical 9:16 Tau Shorts (Project Spark, 10s Victory Clip, Report Digest, and Release Reel) from a versioned JSON storyboard using the local Python engine, idempotent safety state helper, and inline Telegram video delivery. Use when asked to reel me, do a reel, make a short, create a video brief, or deliver a release reel or project spark.
---

# Tau Shorts Studio (`short-brief-video`)

Render vertical 9:16 MP4 Shorts (`720x1280` default, `1080x1920` keeper; portable default `en-US-AvaMultilingualNeural`, overridable via `TAU_SHORTS_DEFAULT_VOICE`, `TAU_SHORTS_CONFIG_FILE`, user `shorts.json`, or `memory/shorts-config.json`—`clone_python` is restricted to env/user config—with Ava fallback) at **$0 cost**. Never write video/audio Python from scratch—emit one ~600-token `schema_version: 1` `storyboard.json` with `style_preset` and run `scripts/render_short.py`.

## 1. Routing Guard & Category Safety
- **Explicit opt-in only:** Render a Reel **only** when the calling skill, schedule, or user explicitly asks for one; never choose video autonomously or offer one unprompted.
- **Templates (10–45s; never pad):** `project_spark` (real **before** photo, tools + substitutes, `<60s first_move`, caption checklist); `victory_clip` (10s before/after wipe after user's **after** photo); `report_digest` / `release` (20–45s brief + numbered caption; full links stay in dossier/companion).
- **Action vs. Consume:** `action` categories (`project_spark`, `home_fix`) count silence toward 3-strikes back-off (`sweep-ignored`); `consume` categories (`report_digest`, `release`) treat silence as neutral (never a strike), append `reply "text" to stop these`, and honor `tau kv --ns reels set <category> off`.
- **Runaway guard:** >3 auto-Reels in any trailing 24h window trips `runaway_24h_guard` (logged + falls back to plain text).

## 2. Positive High-Retention Copywriting Gate
1. **Frame-1 Speech (<=12 words):** Plain spoken opener; zero greetings or warm-up.
2. **Complementary On-Screen Text:** Show stakes/metrics (`"14m · $0 · 1 tool"`) while voice tells the story—never duplicate verbatim.
3. **Context -> But -> Therefore:** Causal beats; visual shift every 2–4s via `trigger_word`.
4. **Real Before, Zero Fantasy (WOOP):** Real before photo/numbers + #1 obstacle & substitute; no AI "after" mockups.
5. **Endowed Progress & `<60s first_move`:** Frame prep as done (`Step 1 ✓`) with a <60s starter move.
6. **If-Then Close, Zero Outro Fluff:** Implementation Intention cue after auto 250–350ms pause + music drop. No *"thanks for watching"*.

## 3. Zero-Token Style Presets (`style_preset`)
Match `style_preset` to the message content & mood across all 8 worlds (run `shorts_state.py suggest` and never repeat the same preset twice in a row; `beast_pop` & `cozy_core` bring the biggest visual contrast; omitted keeps legacy v1):
- **`beast_pop`** (Creator Pop · cobalt sunburst + halftone · brisk): Stroked uppercase captions + electric-yellow pops, bounce cards, bass/clap groove.
- **`cozy_core`** (Lo-Fi Studio · `#F7EFE2` oat-linen + sage/terracotta · calm): Sunlit bokeh, soft-shadow polaroid cards, serif titles, warm Rhodes bed.
- **`swiss_bold`** (Swiss Poster · `#F5F3EE` gallery paper + `#FF4D1C` orange · brisk): Jet-black Heavy headlines, `01`/`02`/`03` chapter blocks, horizontal wipes, editorial percussion.
- **`retro_terminal`** (CRT Hacker · `#050C07` + `#FFB000`/`#33FF77` · brisk): CRT scanlines, monospace bracket frames, blinking `█` cursor, 8-bit blips.
- **`forged_copper`** (`#08090D` obsidian · brisk): Silver headlines, molten-gold/copper glass, dark-synth bed (flagship `release`).
- **`cyber_blueprint`** (`#060B14` navy grid · brisk): Crosshair ticks, cyan/gold schematic cards (code & plans).
- **`neon_kinetic`** (`#05060A` · brisk) & **`noir_cinema`** (`#0B0D12` · calm): 1–3 word neon pills or ivory/gold serif cinema pad.
- **Special/Legacy:** `kinetic_word_pop`, `contrast_flip`, `victory_wipe` (`victory_clip`), `before_shock_doc`, `blueprint_checklist`, `editorial_brief`.

## 4. Hook & Pacing Recipes
- **Release / Wins (`forged_copper` / `swiss_bold` / `beast_pop`):** `hook` (2-line headline + 2x2 `tiles` or `hero_stat`) -> `card_stack` -> `action_close`.
- **Architecture / Code (`cyber_blueprint` / `retro_terminal`):** `hook` (`"1 of 3 ✓"`) -> `card_stack` / `quick_steps` -> `action_close`.
- **Sparks / Briefs (`cozy_core` / `neon_kinetic` / `noir_cinema`):** `hook` -> `card_stack` / `quick_steps` -> `action_close`.
- **Photo Spark / 10s Victory:** `photo_focus` (`single` -> `quick_steps` -> `action_close`, or `victory_wipe` `before_after`, `min_duration: 9.5`).

## 5. Idempotent Single-Call Workflow (Check -> Render -> Send -> Non-Fatal Tail)
Always gate with a **natural idempotency key** (`--key release-vX.Y.Z`, `sweep-YYYY-WNN`, or photo msg id) before rendering so retries or double-fired schedules can never send duplicates:
```bash
SKILL="${WORKSPACE:-$PWD}/.agents/skills/short-brief-video"
PY="$SKILL/.venv/bin/python"
$PY $SKILL/scripts/shorts_state.py can-push <category> --key "<natural-key>"
$PY $SKILL/scripts/shorts_state.py suggest --template project_spark|victory_clip|report_digest|release
```
- If `can-push` returns `"allowed": false`: on `already_sent`, exit 0 cleanly without re-sending; on `kv_opt_out`, `three_strikes_backoff`, or `runaway_24h_guard`, send concise plain text instead (no nag).
- Write **one** storyboard at `.tau-jobs/shorts/<slug>/storyboard.json` (set `caption.dossier_path` when a dossier exists; `render_short.py` caps captions at **900 chars**, keeps full links in `companion.json`/dossier, and pins dossier + consume opt-out footer last):
```json
{
  "schema_version": 1, "short_id": "short-20261218-digest", "parent_short_id": null,
  "template": "report_digest", "category": "report_digest", "title": "Weekly Digest",
  "style_preset": "kinetic_word_pop",
  "style": {"theme": "dark_glass", "accent": "cyan", "pace": "brisk", "music": true, "opener_move": "number"},
  "caption": {"summary": "Top verified finds.", "checklist": ["Find 1", "Find 2"], "dossier_path": ".tau-jobs/digests/dossier.md", "sources": []},
  "action": {"type": "reply_choice", "prompt": "Reply 1-2 to go deeper."},
  "scenes": []
}
```
- **5 Blocks (`scenes[].block` + `data`):** `hook` (`hero_stat`, `headline`, `subhead`, `chips`, optional 2x2 `tiles: [{title, subtitle, icon, accent}]`, `cta_pill`, `icon`); `card_stack` (`headline`, `subhead`, `cards: [{title, subtitle, icon, accent, badge, badge_accent, trigger_word}]`); `photo_focus` (`single` w/ `photo_path`, `highlight` OR `before_after` w/ `before_path`, `after_path`, `payoff_stat`); `quick_steps` (`headline`, `tools: [{name, substitute, trigger_word}]`, `first_move`, `steps`); `action_close` (`headline`, `stat_badge`, `cta_text`, `subtext`, `icon`).
- Render, send inline, and **make every post-send step non-fatal (`|| true`)** so a delivered video never triggers a failed-job retry:
```bash
$PY $SKILL/scripts/render_short.py .../storyboard.json --out .../short.mp4 --resolution 720p
tau send-media --profile <profile> --kind video --path .../short.mp4 --caption "$(cat .../short.caption.txt)"
$PY $SKILL/scripts/shorts_state.py record-sent --short-id "<id>" --template "<tpl>" --category "<cat>" \
  --key "<natural-key>" --title "<title>" --message-id "<msg_id>" --style-preset "<preset>" \
  --opener-move "<opener>" --theme "<theme>" --accent "<accent>" --music true|false [--unprompted] || true
```
- **Plain-English handoff:** Once `send-media` succeeds, exit 0 and lead with `Already sent:` + dossier/artifact path so main chat avoids double-posting.

## 6. Action Loop & Opt-Out
- **Reply `text` on consume Reel:** Main chat runs `tau kv --ns reels set <category> off`.
- **Reply `go` on `project_spark`:** `shorts_state.py lookup --message-id <reply_to_id>` (or `find-active-spark`), log `record-outcome --outcome replied`, set 15m timer; on after photo mark `completed` and send 10s `victory_clip` (`victory_wipe`, `before_after`, `min_duration: 9.5`). Run `sweep-ignored --older-than-hours 24` periodically (action categories only).
