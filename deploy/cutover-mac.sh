#!/usr/bin/env bash
set -euo pipefail

# Parameterized macOS LaunchAgent installer & cutover script for `tau`.
# Override any default via environment variables:
#   TAU_LAUNCHD_LABEL         (default: com.<user>.tau)
#   TAU_LEGACY_LAUNCHD_LABEL  (default: com.<user>.agy-telegram)
#   TAU_CONFIG                (default: $HOME/.config/tau/config.toml)
#   TAU_BIN                   (default: $HOME/.local/bin/tau)
#   TAU_WORKSPACE_DIR         (default: $HOME/tau-workspaces)
#   TAU_LOG_PATH              (default: $HOME/Library/Logs/tau.log)

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UID_NUM="$(id -u)"
USER_NAME="$(id -un)"
LABEL="${TAU_LAUNCHD_LABEL:-com.${USER_NAME}.tau}"
LEGACY_LABEL="${TAU_LEGACY_LAUNCHD_LABEL:-com.${USER_NAME}.agy-telegram}"
BIN_DEST="${TAU_BIN:-$HOME/.local/bin/tau}"
CONFIG_PATH="${TAU_CONFIG:-$HOME/.config/tau/config.toml}"
WORKSPACE_DIR="${TAU_WORKSPACE_DIR:-$HOME/tau-workspaces}"
LOG_PATH="${TAU_LOG_PATH:-$HOME/Library/Logs/tau.log}"
PLIST_DEST="$HOME/Library/LaunchAgents/${LABEL}.plist"
TEMPLATE_PATH="$REPO_DIR/deploy/com.tau.agent.plist.template"
RELEASE_BIN="$REPO_DIR/target/release/tau"

mkdir -p "$(dirname "$BIN_DEST")" "$HOME/Library/LaunchAgents" "$(dirname "$LOG_PATH")" "$WORKSPACE_DIR"

if [[ ! -x "$RELEASE_BIN" ]]; then
  echo "[0/5] Building release binary..."
  cargo build --release --manifest-path "$REPO_DIR/Cargo.toml"
fi

echo "[1/5] Validating tau config (${CONFIG_PATH})..."
"$RELEASE_BIN" --config "$CONFIG_PATH" check-config

echo "[2/5] Installing release binary to ${BIN_DEST}..."
install -m 0755 "$RELEASE_BIN" "$BIN_DEST"

if [[ -n "$LEGACY_LABEL" ]]; then
  echo "[3/5] Stopping legacy LaunchAgent ${LEGACY_LABEL} if active (prevent Telegram 409 Conflict)..."
  launchctl bootout "gui/${UID_NUM}/${LEGACY_LABEL}" 2>/dev/null || true
else
  echo "[3/5] Skipping legacy LaunchAgent bootout (TAU_LEGACY_LAUNCHD_LABEL is empty)."
fi

echo "[4/5] Rendering and starting ${LABEL} LaunchAgent (${PLIST_DEST})..."
escape_sed() {
  printf '%s' "$1" | sed 's/[&|\\]/\\&/g'
}
sed \
  -e "s|__LABEL__|$(escape_sed "$LABEL")|g" \
  -e "s|__BIN_PATH__|$(escape_sed "$BIN_DEST")|g" \
  -e "s|__CONFIG_PATH__|$(escape_sed "$CONFIG_PATH")|g" \
  -e "s|__WORKSPACE_DIR__|$(escape_sed "$WORKSPACE_DIR")|g" \
  -e "s|__HOME__|$(escape_sed "$HOME")|g" \
  -e "s|__LOG_PATH__|$(escape_sed "$LOG_PATH")|g" \
  "$TEMPLATE_PATH" > "$PLIST_DEST"

if launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1; then
  launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1 || break
    sleep 0.5
  done
fi
launchctl bootstrap "gui/${UID_NUM}" "$PLIST_DEST"

echo "[5/5] Done! Tail logs with: tail -f ${LOG_PATH}"
