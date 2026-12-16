#!/usr/bin/env bash
set -euo pipefail

# Idempotent Raspberry Pi 5 provisioning script for `tau` (Phase 4).
# Defaults to --dry-run (prints exact actions without modifying the host).
# Pass --execute on your Linux / Raspberry Pi 5 host to apply provisioning.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="dry-run"

TARGET_USER="${TAU_USER:-$(id -un)}"
UNTRUSTED_USER="${TAU_UNTRUSTED_USER:-acp-untrusted}"
UNTRUSTED_ROOT="/srv/tau-untrusted"
UNTRUSTED_GMAIL_WS="${UNTRUSTED_ROOT}/gmail"
SUDOERS_FILE="/etc/sudoers.d/tau-untrusted"
USER_AGY_BIN="/home/${TARGET_USER}/.local/bin/agy"
SHARED_AGY_BIN="/usr/local/bin/agy"
# Because /home/${TARGET_USER} is locked down (chmod o-rwx / 0700), `acp-untrusted`
# cannot traverse /home/${TARGET_USER}; default to the shared /usr/local/bin/agy path.
AGY_BIN="${TAU_AGY_BIN:-${SHARED_AGY_BIN}}"
BIN_DEST="$HOME/.local/bin/tau"
CONFIG_DIR="$HOME/.config/tau"
CONFIG_FILE="${CONFIG_DIR}/config.toml"
SECRETS_FILE="${CONFIG_DIR}/secrets.env"
STATE_DIR="$HOME/.local/state/tau"
SYSTEMD_USER_DIR="$HOME/.config/systemd/user"
SERVICE_DEST="${SYSTEMD_USER_DIR}/tau.service"

usage() {
  cat <<'EOF'
Usage: setup-pi5.sh [--dry-run | --execute] [-h | --help]

Idempotent Pi 5 provisioning for `tau`:
  1. Provision isolated Unix user `acp-untrusted` and `/srv/tau-untrusted/gmail` (chmod 700),
     verifying zero read/execute access into the hub user's `$HOME`.
  2. Install narrow `/etc/sudoers.d/tau-untrusted` rule validated with `visudo -cf`.
  3. Verify native `aarch64` Linux host, build `cargo build --release`, install `~/.local/bin/tau`.
  4. Validate `~/.config/tau/config.toml` via `tau check-config`.
  5. Enable lingering (`loginctl enable-linger $USER`) and install `tau.service`
     (left DISABLED until `deploy/cutover-pi.sh --execute`).

Flags:
  --dry-run   Print planned commands without making changes (default)
  --execute   Execute provisioning steps on this host
  -h, --help  Show this help message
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

echo "=== tau Pi 5 provisioning (mode=${MODE}) ==="
echo "Repo:      ${REPO_DIR}"
echo "Hub user:  ${TARGET_USER} (current: $(id -un))"
echo "Untrusted: ${UNTRUSTED_USER} -> ${UNTRUSTED_GMAIL_WS}"
echo

if [[ "$MODE" == "execute" ]]; then
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Error: setup-pi5.sh --execute must be run on Linux (Pi 5), not $(uname -s)." >&2
    exit 1
  fi
  if [[ "$(id -un)" != "$TARGET_USER" ]]; then
    echo "Warning: running as '$(id -un)' instead of expected hub user '${TARGET_USER}'." >&2
  fi
fi

# ---------------------------------------------------------------------------
# [1/5] Isolated Unix user `acp-untrusted` & workspace `/srv/tau-untrusted/gmail`
# ---------------------------------------------------------------------------
echo "[1/5] Provisioning isolated user '${UNTRUSTED_USER}' and '${UNTRUSTED_GMAIL_WS}'..."
if id -u "$UNTRUSTED_USER" >/dev/null 2>&1; then
  echo "  -> User '${UNTRUSTED_USER}' already exists (skipping useradd)."
else
  run_cmd sudo useradd -r -m -s /usr/sbin/nologin "$UNTRUSTED_USER"
fi

run_cmd sudo install -d -m 0755 -o root -g root "$UNTRUSTED_ROOT"
run_cmd sudo install -d -m 0700 -o "$UNTRUSTED_USER" -g "$UNTRUSTED_USER" "$UNTRUSTED_GMAIL_WS"

# Enforce zero access to hub user's home directory from `acp-untrusted` (other bits cleared).
if [[ -d "/home/${TARGET_USER}" ]]; then
  run_cmd sudo chmod o-rwx "/home/${TARGET_USER}"
else
  echo "  -> Note: /home/${TARGET_USER} not present on this host; on Pi 5 ensure 'chmod 0750 /home/${TARGET_USER}' (or 0700) so '${UNTRUSTED_USER}' has zero access."
fi

if [[ "$MODE" == "execute" ]]; then
  if sudo -u "$UNTRUSTED_USER" test -r "/home/${TARGET_USER}" 2>/dev/null; then
    echo "Error: '${UNTRUSTED_USER}' can still read /home/${TARGET_USER}! Fix permissions before continuing." >&2
    exit 1
  else
    echo "  -> Verified: '${UNTRUSTED_USER}' cannot read /home/${TARGET_USER}."
  fi
fi

# ---------------------------------------------------------------------------
# [2/5] Shared `/usr/local/bin/agy` & narrow `/etc/sudoers.d/tau-untrusted`
# ---------------------------------------------------------------------------
echo "[2/5] Preparing shared binary '${AGY_BIN}' and sudoers policy at ${SUDOERS_FILE}..."
if [[ "$AGY_BIN" == "$SHARED_AGY_BIN" && ! -x "$SHARED_AGY_BIN" ]]; then
  if [[ -x "$USER_AGY_BIN" ]]; then
    echo "  -> Installing shared world-executable copy ${SHARED_AGY_BIN} from ${USER_AGY_BIN} (required when /home/${TARGET_USER} is 0700)..."
    run_cmd sudo install -m 0755 -o root -g root "$USER_AGY_BIN" "$SHARED_AGY_BIN"
  else
    echo "  -> Note: ${SHARED_AGY_BIN} not found yet. When /home/${TARGET_USER} is 0700, install a shared copy at ${SHARED_AGY_BIN} (0755 root:root) and set 'command = \"${SHARED_AGY_BIN}\"' on the untrusted backend."
  fi
fi

SUDOERS_CONTENT=$(cat <<EOF
# Managed by tau deploy/setup-pi5.sh
# Allow ${TARGET_USER} to launch ONLY the sandboxed Antigravity ACP subprocess
# as ${UNTRUSTED_USER} via: sudo -n -u ${UNTRUSTED_USER} -- ${AGY_BIN} acp --stdio --sandbox
Defaults:${TARGET_USER} !requiretty
${TARGET_USER} ALL=(${UNTRUSTED_USER}) NOPASSWD: ${AGY_BIN} acp --stdio --sandbox
EOF
)

if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] Would write temp sudoers file, validate with 'sudo visudo -cf <tmp>', and install to ${SUDOERS_FILE} (0440 root:root):"
  printf '%s\n' "$SUDOERS_CONTENT" | sed 's/^/    /'
else
  TMP_SUDOERS="$(mktemp)"
  trap 'rm -f "$TMP_SUDOERS"' EXIT
  printf '%s\n' "$SUDOERS_CONTENT" > "$TMP_SUDOERS"
  chmod 0440 "$TMP_SUDOERS"
  sudo visudo -cf "$TMP_SUDOERS"
  sudo install -m 0440 -o root -g root "$TMP_SUDOERS" "$SUDOERS_FILE"
  sudo visudo -cf "$SUDOERS_FILE"
  rm -f "$TMP_SUDOERS"
  trap - EXIT
  echo "  -> Validated and installed ${SUDOERS_FILE}."
  if [[ -x "$AGY_BIN" ]] && ! sudo -u "$UNTRUSTED_USER" test -x "$AGY_BIN" 2>/dev/null; then
    echo "Error: '${UNTRUSTED_USER}' cannot execute '${AGY_BIN}'. Install a world-executable binary at ${SHARED_AGY_BIN} (0755) when /home/${TARGET_USER} is 0700." >&2
    exit 1
  fi
fi
echo "  -> Reminder: '${UNTRUSTED_USER}' needs its own 'agy login' and execute access to '${AGY_BIN}' (ensure untrusted backend uses command = \"${AGY_BIN}\" in config.toml)."

# ---------------------------------------------------------------------------
# [3/5] Native `aarch64` Rust build check & install to `~/.local/bin/tau`
# ---------------------------------------------------------------------------
echo "[3/5] Checking native aarch64 build environment and building release binary..."
ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" ]]; then
  echo "  -> Note: host architecture is '${ARCH}' (expected 'aarch64' on Raspberry Pi 5)."
  if [[ "$MODE" == "execute" ]]; then
    echo "Error: refusing native Pi 5 build on non-aarch64 architecture '${ARCH}'." >&2
    exit 1
  fi
fi

if [[ "$MODE" == "execute" ]] && ! command -v cargo >/dev/null 2>&1; then
  echo "Error: 'cargo' not found in PATH. Install rustup (rustc 1.89+) first." >&2
  exit 1
fi

run_cmd mkdir -p "$HOME/.local/bin" "$CONFIG_DIR" "$STATE_DIR" "$SYSTEMD_USER_DIR"
run_cmd cargo build --release --manifest-path "${REPO_DIR}/Cargo.toml"
run_cmd install -m 0755 "${REPO_DIR}/target/release/tau" "$BIN_DEST"

# ---------------------------------------------------------------------------
# [4/5] Config & secrets validation (`tau check-config`)
# ---------------------------------------------------------------------------
echo "[4/5] Validating tau configuration at ${CONFIG_FILE}..."
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "  -> ${CONFIG_FILE} does not exist yet."
  echo "     Copy template: cp \"${REPO_DIR}/config.pi.example.toml\" \"${CONFIG_FILE}\""
  echo "     Keep [kanban] mode = \"off\" (or \"dry_run\") while another gateway is running!"
  if [[ "$MODE" == "execute" ]]; then
    echo "Error: create ${CONFIG_FILE} and ${SECRETS_FILE} (chmod 600), then re-run setup-pi5.sh --execute." >&2
    exit 1
  fi
fi

if [[ -f "$SECRETS_FILE" ]]; then
  run_cmd chmod 0600 "$SECRETS_FILE"
else
  echo "  -> Note: create ${SECRETS_FILE} (chmod 600) with TELEGRAM_BOT_TOKEN and TAU_TRIGGER_TOKEN_*."
fi

run_cmd "$BIN_DEST" --config "$CONFIG_FILE" check-config

# ---------------------------------------------------------------------------
# [5/5] Enable lingering & install `tau.service` (DISABLED until cutover)
# ---------------------------------------------------------------------------
echo "[5/5] Enabling user linger and installing ${SERVICE_DEST} (kept disabled until cutover)..."
run_cmd sudo loginctl enable-linger "$TARGET_USER"
run_cmd install -m 0644 "${REPO_DIR}/deploy/tau.service.template" "$SERVICE_DEST"
run_cmd systemctl --user daemon-reload
run_cmd systemctl --user disable tau.service

echo
if [[ "$MODE" == "dry-run" ]]; then
  echo "Dry-run complete. No changes were made."
  echo "To provision Pi 5, review above and run: $0 --execute"
else
  echo "Pi 5 provisioning complete!"
  echo "  - tau.service is installed at ${SERVICE_DEST} and intentionally DISABLED."
  echo "  - Run shadow verification with kanban.mode = \"dry_run\" before Phase 5."
  echo "  - When ready for live cutover, run: ${REPO_DIR}/deploy/cutover-pi.sh --dry-run"
fi
