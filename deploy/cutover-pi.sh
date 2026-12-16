#!/usr/bin/env bash
set -euo pipefail

# Atomic Raspberry Pi 5 cutover script: Hermes -> tau (PLAN.md Phase 5).
# Defaults to --dry-run so accidental invocation never disrupts live Pi 5 ops.
# Pass --execute to perform live cutover.

MODE="dry-run"
ALLOW_NON_LIVE_KANBAN=0
DRAIN_TIMEOUT_SECS=60
HEALTH_TIMEOUT_SECS=30

BIN="${TAU_BIN:-$HOME/.local/bin/tau}"
CONFIG_FILE="${TAU_CONFIG:-$HOME/.config/tau/config.toml}"
SECRETS_FILE="${TAU_SECRETS:-$HOME/.config/tau/secrets.env}"
LEGACY_CONFIG_DIR="${TAU_LEGACY_CONFIG_DIR:-$HOME/.config/agent-gateway}"
TRIGGER_URL_FILE="${LEGACY_CONFIG_DIR}/trigger_url"
TRIGGER_URL_BAK="${LEGACY_CONFIG_DIR}/trigger_url.hermes.bak"
TAU_TRIGGER_URL="http://127.0.0.1:7780/trigger"
TAU_HEALTH_URL="http://127.0.0.1:7780/health"
HERMES_SERVICE="${TAU_LEGACY_SERVICE:-hermes-gateway.service}"
TAU_SERVICE="tau.service"
BOARD_CLI="${TAU_BOARD_CLI:-$HOME/.local/bin/board.py}"

usage() {
  cat <<'EOF'
Usage: cutover-pi.sh [--dry-run | --execute] [--allow-non-live-kanban] [-h | --help]

Atomic Phase 5 cutover on Raspberry Pi 5 / Linux:
  1. Run `tau check-config` and verify `~/.config/tau/secrets.env` is chmod 600.
  2. Pause Hermes (`hermes pause` if present) and wait for active workers to drain.
  3. Stop and disable legacy gateway service (default: `hermes-gateway.service`, override via TAU_LEGACY_SERVICE).
  4. Back up `$TAU_LEGACY_CONFIG_DIR/trigger_url` -> `trigger_url.hermes.bak` and write `http://127.0.0.1:7780/trigger`.
  5. Verify `kanban.mode = "live"` in `~/.config/tau/config.toml` (only after legacy gateway is stopped!).
  6. Enable and start `tau.service`.
  7. Poll `http://127.0.0.1:7780/health` until `{"ok":true}` and print live status + RSS.

Flags:
  --dry-run                Print exact cutover steps without executing (default)
  --execute                Execute live cutover
  --allow-non-live-kanban  Proceed even if kanban.mode != "live" in config.toml
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --execute)
      MODE="execute"
      shift
      ;;
    --allow-non-live-kanban)
      ALLOW_NON_LIVE_KANBAN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  if [[ "$MODE" == "dry-run" ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

file_mode() {
  local path="$1"
  if stat -c '%a' "$path" >/dev/null 2>&1; then
    stat -c '%a' "$path"
  else
    stat -f '%Lp' "$path"
  fi
}

extract_kanban_mode() {
  local cfg="$1"
  awk '
    /^[[:space:]]*\[kanban\][[:space:]]*($|#)/ { in_kanban=1; next }
    /^[[:space:]]*\[/ { in_kanban=0 }
    in_kanban && /^[[:space:]]*mode[[:space:]]*=/ {
      val=$0
      sub(/^[^=]*=[[:space:]]*/, "", val)
      sub(/[[:space:]]*#.*$/, "", val)
      gsub(/["'\''[:space:]]/, "", val)
      print val
      exit
    }
  ' "$cfg"
}

echo "=== tau Pi 5 live cutover (mode=${MODE}) ==="
echo "Config:       ${CONFIG_FILE}"
echo "Secrets:      ${SECRETS_FILE}"
echo "Trigger URL:  ${TRIGGER_URL_FILE} -> ${TAU_TRIGGER_URL}"
echo

if [[ "$MODE" == "execute" && "$(uname -s)" != "Linux" ]]; then
  echo "Error: cutover-pi.sh --execute must be run on Linux (Pi 5), not $(uname -s)." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# [1/7] Validate tau config & verify secrets.env is chmod 600
# ---------------------------------------------------------------------------
echo "[1/7] Validating tau config and secrets.env permissions..."
run_cmd "$BIN" --config "$CONFIG_FILE" check-config

if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] Verify ${SECRETS_FILE} exists and has mode 600"
else
  if [[ ! -f "$SECRETS_FILE" ]]; then
    echo "Error: secrets file missing at ${SECRETS_FILE}" >&2
    exit 1
  fi
  SECRETS_PERM="$(file_mode "$SECRETS_FILE")"
  if [[ "$SECRETS_PERM" != "600" ]]; then
    echo "Error: ${SECRETS_FILE} has permissions ${SECRETS_PERM}; expected 600. Run: chmod 600 \"${SECRETS_FILE}\"" >&2
    exit 1
  fi
  echo "  -> Verified ${SECRETS_FILE} permissions are 600."
fi

# ---------------------------------------------------------------------------
# [2/7] Pause Hermes and drain active workers
# ---------------------------------------------------------------------------
echo "[2/7] Pausing Hermes and waiting for active workers to drain..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] If 'hermes' CLI is present: hermes pause"
  echo "[dry-run] Wait up to ${DRAIN_TIMEOUT_SECS}s for active Hermes/Kanban workers to drain (checking ${BOARD_CLI} / worker processes)"
else
  if command -v hermes >/dev/null 2>&1; then
    hermes pause || echo "  -> Warning: 'hermes pause' returned non-zero; continuing to check active workers." >&2
  else
    echo "  -> 'hermes' CLI not in PATH; skipping 'hermes pause'."
  fi

  ELAPSED=0
  while [[ "$ELAPSED" -lt "$DRAIN_TIMEOUT_SECS" ]]; do
    ACTIVE_COUNT=0
    if [[ -x "$BOARD_CLI" ]] && command -v python3 >/dev/null 2>&1; then
      # Best-effort check for in-progress claimed cards if board.py supports list/status
      if python3 "$BOARD_CLI" list --status in_progress --json 2>/dev/null | grep -q '"id"'; then
        ACTIVE_COUNT=1
      fi
    fi
    if pgrep -f 'hermes.*worker' >/dev/null 2>&1; then
      ACTIVE_COUNT=1
    fi
    if [[ "$ACTIVE_COUNT" -eq 0 ]]; then
      echo "  -> No active Hermes workers detected."
      break
    fi
    echo "  -> Active worker(s) still draining... (${ELAPSED}s/${DRAIN_TIMEOUT_SECS}s)"
    sleep 3
    ELAPSED=$((ELAPSED + 3))
  done

  if [[ "$ELAPSED" -ge "$DRAIN_TIMEOUT_SECS" ]]; then
    echo "Error: Hermes workers did not drain within ${DRAIN_TIMEOUT_SECS}s. Aborting cutover before stopping services." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# [3/7] Stop and disable legacy gateway service (keep ~/.hermes/ intact)
# ---------------------------------------------------------------------------
echo "[3/7] Stopping and disabling ${HERMES_SERVICE} (preserving ~/.hermes/ for 14-day rollback window)..."
run_cmd systemctl --user disable --now "$HERMES_SERVICE"

if [[ "$MODE" == "execute" ]]; then
  if systemctl --user is-active --quiet "$HERMES_SERVICE"; then
    echo "Error: ${HERMES_SERVICE} is still active! Aborting to prevent split-brain Telegram/Kanban." >&2
    exit 1
  fi
  echo "  -> Confirmed ${HERMES_SERVICE} is stopped. ~/.hermes/ left untouched."
fi

# ---------------------------------------------------------------------------
# [4/7] Flip trigger_url -> http://127.0.0.1:7780/trigger
# ---------------------------------------------------------------------------
echo "[4/7] Backing up ${TRIGGER_URL_FILE} and pointing webhooks to ${TAU_TRIGGER_URL}..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] mkdir -p \"${LEGACY_CONFIG_DIR}\""
  echo "[dry-run] If ${TRIGGER_URL_FILE} exists and ${TRIGGER_URL_BAK} does not exist: cp -p \"${TRIGGER_URL_FILE}\" \"${TRIGGER_URL_BAK}\""
  echo "[dry-run] Atomically write '${TAU_TRIGGER_URL}' to \"${TRIGGER_URL_FILE}\""
else
  mkdir -p "$LEGACY_CONFIG_DIR"
  if [[ -f "$TRIGGER_URL_FILE" ]]; then
    if [[ ! -f "$TRIGGER_URL_BAK" ]]; then
      cp -p "$TRIGGER_URL_FILE" "$TRIGGER_URL_BAK"
      echo "  -> Backed up existing trigger_url to ${TRIGGER_URL_BAK}."
    else
      echo "  -> Preserving existing backup at ${TRIGGER_URL_BAK}."
    fi
  else
    echo "  -> Note: ${TRIGGER_URL_FILE} did not previously exist; creating fresh."
  fi
  TMP_URL="$(mktemp "${LEGACY_CONFIG_DIR}/.trigger_url.XXXXXX")"
  printf '%s\n' "$TAU_TRIGGER_URL" > "$TMP_URL"
  mv "$TMP_URL" "$TRIGGER_URL_FILE"
  echo "  -> Updated ${TRIGGER_URL_FILE} to ${TAU_TRIGGER_URL}."
fi

# ---------------------------------------------------------------------------
# [5/7] Check kanban.mode == "live" (ONLY safe now that Hermes is stopped!)
# ---------------------------------------------------------------------------
echo "[5/7] Checking [kanban] mode in ${CONFIG_FILE} (must NEVER be 'live' while Hermes is active)..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] Verify [kanban] mode = \"live\" in ${CONFIG_FILE} (abort unless --allow-non-live-kanban is set)"
else
  KANBAN_MODE="$(extract_kanban_mode "$CONFIG_FILE" || true)"
  if [[ "$KANBAN_MODE" != "live" ]]; then
    echo "  -> Warning: [kanban] mode in ${CONFIG_FILE} is '${KANBAN_MODE:-<unset>}' (expected 'live' for full Phase 5 parity)." >&2
    if [[ "$ALLOW_NON_LIVE_KANBAN" -ne 1 ]]; then
      cat >&2 <<EOF
Error: kanban.mode is not "live".
Hermes (${HERMES_SERVICE}) is now stopped, so it is safe to edit ${CONFIG_FILE} and set:
  [kanban]
  mode = "live"
Then re-run: $0 --execute
(Or pass --allow-non-live-kanban to start tau with kanban.mode = "${KANBAN_MODE:-off}", or run deploy/rollback-pi.sh to restore Hermes.)
EOF
      exit 1
    fi
  else
    echo "  -> Confirmed [kanban] mode = \"live\"."
  fi
fi

# ---------------------------------------------------------------------------
# [6/7] Enable and start tau.service
# ---------------------------------------------------------------------------
echo "[6/7] Enabling and starting ${TAU_SERVICE}..."
run_cmd systemctl --user enable --now "$TAU_SERVICE"

# ---------------------------------------------------------------------------
# [7/7] Poll /health until {"ok":true} and print live status + RSS
# ---------------------------------------------------------------------------
echo "[7/7] Polling ${TAU_HEALTH_URL} until {\"ok\":true}..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] Poll curl -fsS ${TAU_HEALTH_URL} (up to ${HEALTH_TIMEOUT_SECS}s) for '\"ok\":true'"
  echo "[dry-run] Print: ${BIN} --config ${CONFIG_FILE} status + systemd status + tau RSS"
  echo
  echo "Dry-run complete. No changes were made."
  echo "To perform live cutover on Pi 5, run: $0 --execute"
  exit 0
fi

HEALTHY=0
for _ in $(seq 1 "$HEALTH_TIMEOUT_SECS"); do
  RESP="$(curl -fsS --max-time 2 "$TAU_HEALTH_URL" 2>/dev/null || true)"
  if printf '%s' "$RESP" | grep -Eq '"ok"[[:space:]]*:[[:space:]]*true'; then
    echo "  -> Health check passed: ${RESP}"
    HEALTHY=1
    break
  fi
  sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
  echo "Error: ${TAU_HEALTH_URL} did not return {\"ok\":true} within ${HEALTH_TIMEOUT_SECS}s!" >&2
  echo "Check logs: journalctl --user -u ${TAU_SERVICE} -n 50 --no-pager" >&2
  echo "To roll back immediately (<2 min): $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/rollback-pi.sh" >&2
  exit 1
fi

echo
echo "=== Live tau Status ==="
"$BIN" --config "$CONFIG_FILE" status || true

MAIN_PID="$(systemctl --user show -p MainPID --value "$TAU_SERVICE" 2>/dev/null || echo 0)"
if [[ "$MAIN_PID" =~ ^[0-9]+$ && "$MAIN_PID" -gt 0 ]]; then
  RSS_KB="$(ps -o rss= -p "$MAIN_PID" 2>/dev/null | tr -d ' ' || true)"
  if [[ -n "$RSS_KB" ]]; then
    RSS_MIB="$(awk -v kb="$RSS_KB" 'BEGIN { printf "%.1f", kb/1024 }')"
    echo "PID=${MAIN_PID} RSS=${RSS_MIB} MiB (${RSS_KB} KiB)"
  fi
fi

systemctl --user status "$TAU_SERVICE" --no-pager -n 10 || true
echo
echo "Cutover complete! Keep ~/.hermes/ intact for the 14-day rollback window."
