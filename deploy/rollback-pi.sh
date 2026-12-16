#!/usr/bin/env bash
set -euo pipefail

# <2 min atomic rollback script on Raspberry Pi 5 / Linux: tau -> legacy gateway.
# Defaults to --execute (matching deploy/rollback-mac.sh for fast incident response).
# Pass --dry-run to preview actions without modifying services or files.

MODE="execute"

LEGACY_CONFIG_DIR="${TAU_LEGACY_CONFIG_DIR:-$HOME/.config/agent-gateway}"
TRIGGER_URL_FILE="${LEGACY_CONFIG_DIR}/trigger_url"
TRIGGER_URL_BAK="${LEGACY_CONFIG_DIR}/trigger_url.hermes.bak"
BOARD_CLI="${TAU_BOARD_CLI:-$HOME/.local/bin/board.py}"
TAU_SERVICE="tau.service"
HERMES_SERVICE="${TAU_LEGACY_SERVICE:-hermes-gateway.service}"

usage() {
  cat <<'EOF'
Usage: rollback-pi.sh [--execute | --dry-run] [-h | --help]

Atomic <2 min rollback from `tau` back to your legacy gateway on Linux / Pi 5:
  1. Stop and disable `tau.service`.
  2. Restore `$TAU_LEGACY_CONFIG_DIR/trigger_url.hermes.bak` -> `trigger_url`.
  3. Release any tau Kanban claims via `board.py release --worker 'tau:*'` (if present).
  4. Re-enable and start `$TAU_LEGACY_SERVICE` (default: `hermes-gateway.service`).
  5. Resume Hermes (`hermes resume` if present).

Flags:
  --execute   Execute rollback immediately (default, matching rollback-mac.sh)
  --dry-run   Print planned rollback actions without modifying anything
  -h, --help  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute)
      MODE="execute"
      shift
      ;;
    --dry-run)
      MODE="dry-run"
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

echo "=== tau Pi 5 rollback -> Hermes (mode=${MODE}) ==="

if [[ "$MODE" == "execute" && "$(uname -s)" != "Linux" ]]; then
  echo "Error: rollback-pi.sh --execute must be run on Linux (Pi 5), not $(uname -s)." >&2
  exit 1
fi

# [1/5] Stop and disable tau.service
echo "[1/5] Stopping and disabling ${TAU_SERVICE}..."
if [[ "$MODE" == "dry-run" ]]; then
  run_cmd systemctl --user disable --now "$TAU_SERVICE"
else
  systemctl --user disable --now "$TAU_SERVICE" 2>/dev/null || true
  sleep 1
fi

# [2/5] Restore trigger_url from backup
echo "[2/5] Restoring ${TRIGGER_URL_FILE} from ${TRIGGER_URL_BAK}..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] If ${TRIGGER_URL_BAK} exists: cp -p \"${TRIGGER_URL_BAK}\" \"${TRIGGER_URL_FILE}\""
else
  if [[ -f "$TRIGGER_URL_BAK" ]]; then
    TMP_URL="$(mktemp "${LEGACY_CONFIG_DIR}/.trigger_url.restore.XXXXXX")"
    cp -p "$TRIGGER_URL_BAK" "$TMP_URL"
    mv "$TMP_URL" "$TRIGGER_URL_FILE"
    echo "  -> Restored ${TRIGGER_URL_FILE} ($(cat "$TRIGGER_URL_FILE"))."
  else
    echo "  -> Warning: backup ${TRIGGER_URL_BAK} not found; verify ${TRIGGER_URL_FILE} manually." >&2
  fi
fi

# [3/5] Release any Kanban claims owned by tau workers
echo "[3/5] Releasing any tau Kanban claims..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] If ${BOARD_CLI} exists: python3 \"${BOARD_CLI}\" release --worker 'tau:*'"
else
  if [[ -f "$BOARD_CLI" ]]; then
    python3 "$BOARD_CLI" release --worker 'tau:*' || echo "  -> Warning: board.py release returned non-zero." >&2
  else
    echo "  -> ${BOARD_CLI} not found; skipping board.py release."
  fi
fi

# [4/5] Re-enable and start legacy gateway service
echo "[4/5] Re-enabling and starting ${HERMES_SERVICE}..."
run_cmd systemctl --user enable --now "$HERMES_SERVICE"

# [5/5] Resume Hermes
echo "[5/5] Resuming Hermes..."
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] If 'hermes' CLI is present: hermes resume"
  echo
  echo "Dry-run complete. No changes were made."
  exit 0
fi

if command -v hermes >/dev/null 2>&1; then
  hermes resume
else
  echo "  -> 'hermes' CLI not in PATH; skipping 'hermes resume'."
fi

echo
echo "=== Rollback Verification ==="
echo "tau.service:                   $(systemctl --user is-active "$TAU_SERVICE" 2>/dev/null || echo inactive)"
echo "${HERMES_SERVICE}: $(systemctl --user is-active "$HERMES_SERVICE" 2>/dev/null || echo inactive)"
echo "Rolled back to ${HERMES_SERVICE}."
