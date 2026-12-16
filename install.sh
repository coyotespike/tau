#!/usr/bin/env bash
set -euo pipefail

# One-step installer for `tau`.
# Builds and installs `tau` from this repository, verifies `tau --version`,
# and prints the 2-step quickstart.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Installing tau ==="

if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Error: Rust toolchain (`cargo` / `rustc`) was not found in PATH.

Install Rust via rustup (https://rustup.rs):
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  source "$HOME/.cargo/env"

Then re-run:
  ./install.sh
EOF
  exit 1
fi

echo "Found $(rustc --version) / $(cargo --version)"

echo "Building and installing tau via cargo..."
cargo install --path "$REPO_DIR" --locked --force

TAU_BIN="$(command -v tau || true)"
if [[ -z "$TAU_BIN" && -x "$HOME/.cargo/bin/tau" ]]; then
  TAU_BIN="$HOME/.cargo/bin/tau"
  echo
  echo "Note: $HOME/.cargo/bin is not currently in your PATH."
  echo "Add this to your shell profile (~/.zshrc or ~/.bashrc):"
  echo "  export PATH=\"\$HOME/.cargo/bin:\$PATH\""
fi

if [[ -z "$TAU_BIN" ]]; then
  echo "Error: tau binary was installed but could not be located." >&2
  exit 1
fi

echo
echo "Verified: $("$TAU_BIN" --version) (${TAU_BIN})"
cat <<'EOF'

=== 2-Step Quickstart ===
1. Initialize your config, chmod-600 secrets file, and starter workspace:
     tau init --telegram-user-id <YOUR_TELEGRAM_USER_ID>
   (Ask @userinfobot on Telegram for your numeric ID, then paste your @BotFather token
    into ~/.config/tau/secrets.env.)

2. Validate and run:
     tau check-config && tau run
EOF
