#!/usr/bin/env bash
set -euo pipefail

# Parameterized macOS LaunchAgent rollback script for `tau`.
# Override defaults via:
#   TAU_LAUNCHD_LABEL         (default: com.<user>.tau)
#   TAU_LEGACY_LAUNCHD_LABEL  (default: com.<user>.agy-telegram)

UID_NUM="$(id -u)"
USER_NAME="$(id -un)"
LABEL="${TAU_LAUNCHD_LABEL:-com.${USER_NAME}.tau}"
LEGACY_LABEL="${TAU_LEGACY_LAUNCHD_LABEL:-com.${USER_NAME}.agy-telegram}"
LEGACY_PLIST="$HOME/Library/LaunchAgents/${LEGACY_LABEL}.plist"

echo "[1/2] Stopping ${LABEL}..."
launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
sleep 1

if [[ -n "$LEGACY_LABEL" && -f "$LEGACY_PLIST" ]]; then
  echo "[2/2] Restarting legacy LaunchAgent ${LEGACY_LABEL}..."
  launchctl bootstrap "gui/${UID_NUM}" "$LEGACY_PLIST"
  echo "Rolled back to ${LEGACY_LABEL}."
else
  echo "[2/2] No legacy LaunchAgent plist found at ${LEGACY_PLIST}; ${LABEL} stopped."
fi
