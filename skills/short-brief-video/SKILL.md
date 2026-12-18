---
name: short-brief-video
description: Generate vertical 9:16 Tau Shorts (Project Spark, 10s Victory Clip, Report Digest, and Release Reel) from a versioned JSON storyboard using the local Python engine, idempotent safety state helper, and inline Telegram video delivery.
---

# Tau Shorts Studio (`short-brief-video`)

Optional zero-cost 9:16 MP4 Shorts renderer (`720x1280` default, `1080x1920` keeper; default voice `en-US-AvaMultilingualNeural`, or optional MLX `style.voice: "clone:<name>"` / `"clone:/path/to/ref.wav"` via `TAU_SHORTS_VOICES_DIR` + `TAU_SHORTS_CLONE_PYTHON`). Install into `<workspace>/.agents/skills/short-brief-video/` and run `uv sync` once (optional: `python3>=3.11`, `uv`, `ffmpeg`). Never write video/audio Python from scratch—emit one ~600-token `schema_version: 1` `storyboard.json` with `style_preset` and call `scripts/render_short.py`.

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

## 3. Six Zero-Token Style Presets (`style_preset`)
Pick via `shorts_state.py suggest` (omitted preserves legacy v1):
- **`kinetic_word_pop`** (`dark_glass` · brisk · `music: true`): Obsidian glow orbs + specular glass cards, 1–3 word pop captions, shimmer+whoosh & reveal chimes, 280ms drop (default for `release` and flagship `report_digest`).
- **`before_shock_doc`** (`warm_paper` · normal): Ken Burns + focus halo, time/cost pill, click SFX, 340ms drop (photo fixes).
- **`blueprint_checklist`** (`warm_paper` · slate · brisk): Drafting grid, `Step 1 ✓` bar, pre-checked tools, tick SFX (DIY/setups).
- **`editorial_brief`** (`warm_paper` · calm): Serif headlines, horizontal wipe cuts, quiet-first, low chime SFX (alternate calm digest).
- **`contrast_flip`** (`dark_glass` · brisk · `music: true`): High-contrast dark_glass coral friction -> emerald shortcut flip, snap cut, whoosh+chime SFX (swaps/releases/digests).
- **`victory_wipe`** (`dark_glass` · brisk · `music: true`): Upbeat bed, 400ms riser + chime at wipe midpoint, abrupt cut (10s `victory_clip`).

## 4. Hook & Pacing Recipes
- **Before-Shock (`before_shock_doc`):** `photo_focus` (`"[N]m · $0"`) -> `quick_steps` -> `action_close` (*"Reply `go` for a [N]-min timer, then snap the after photo."*).
- **Endowed Blueprint (`blueprint_checklist`):** `hook` (`"1 of 3 ✓"`) -> `quick_steps` -> `action_close` (*"After [routine], reply `go`."*).
- **Hard-Way Swap (`contrast_flip`):** `hook` (`"Skip [default]"`) -> `card_stack` -> `quick_steps` -> `action_close`.
- **60s Habit (`kinetic_word_pop`):** `hook` (`"45 sec"`) -> `card_stack` -> `quick_steps` -> `action_close`.
- **Release / Flagship Digest (`kinetic_word_pop` / `contrast_flip` · `dark_glass`):** `hook` (2-line headline + optional 2x2 color `tiles` or `hero_stat`) -> color-coded `card_stack` -> `action_close` (*"Details in dossier. Reply a number to go deeper."*).
- **10s Victory (`victory_wipe`):** `photo_focus` (`before_after`, `min_duration: 9.5`, `"Done · [N]m"`).

## 5. Idempotent Single-Call Workflow (Check -> Render -> Send -> Non-Fatal Tail)
Always gate with a **natural idempotency key** (`--key release-vX.Y.Z`, `sweep-YYYY-WNN`, or photo msg id) before rendering so retries or double-fired schedules can never send duplicates:
```bash
SKILL="${WORKSPACE:-$PWD}/.agents/skills/short-brief-video"
PY="$SKILL/.venv/bin/python"
$PY $SKILL/scripts/shorts_state.py can-push <category> --key "<natural-key>"
$PY $SKILL/scripts/shorts_state.py suggest --template project_spark|victory_clip|report_digest|release
```
- If `can-push` returns `"allowed": false`: on `already_sent`, exit 0 cleanly without re-sending; on `kv_opt_out`, `three_strikes_backoff`, or `runaway_24h_guard`, send concise plain text instead (no nag).
- Write **one** storyboard at `.tau-jobs/shorts/<slug>/storyboard.json` (set `caption.dossier_path` when a dossier exists; `render_short.py` enforces a hard **900-char** Telegram caption cap well under Telegram's 1024-char limit, keeps full links in `companion.json`/dossier, and pins dossier + consume opt-out footer last):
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
tau send-media --profile default --kind video --path .../short.mp4 --caption "$(cat .../short.caption.txt)"
$PY $SKILL/scripts/shorts_state.py record-sent --short-id "<id>" --template "<tpl>" --category "<cat>" \
  --key "<natural-key>" --title "<title>" --message-id "<msg_id>" --style-preset "<preset>" \
  --opener-move "<opener>" --theme "<theme>" --accent "<accent>" --music true|false [--unprompted] || true
```
- **Plain-English handoff:** Once `send-media` succeeds, exit 0 and start your completion message with `Already sent to the user:` plus the dossier/artifact path so main chat avoids double-posting.

## 6. Action Loop & Opt-Out
- **Reply `text` on consume Reel:** Main chat runs `tau kv --ns reels set <category> off`.
- **Reply `go` on `project_spark`:** `shorts_state.py lookup --message-id <reply_to_id>` (or `find-active-spark`), log `record-outcome --outcome replied`, set 15m timer; on after photo mark `completed` and send 10s `victory_clip` (`victory_wipe`, `before_after`, `min_duration: 9.5`). Run `sweep-ignored --older-than-hours 24` periodically (action categories only).
