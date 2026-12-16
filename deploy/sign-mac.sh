#!/usr/bin/env bash
set -euo pipefail

# Stable local codesigning helper for macOS `tau` builds (P2-7).
# Signing `~/.local/bin/tau` with a stable self-signed Code Signing identity
# preserves macOS TCC / Local Network grants across `cargo build --release` rebuilds.

IDENTITY="tau-local"
BIN="$HOME/.local/bin/tau"
AD_HOC=0

usage() {
  cat <<'EOF'
Usage: sign-mac.sh [OPTIONS] [IDENTITY]

Sign the installed `tau` binary with a stable local macOS Code Signing identity
so macOS TCC / Local Network permissions survive rebuilds.

Options:
  -i, --identity NAME   Code Signing identity name (default: tau-local)
  -b, --bin PATH        Binary path to sign (default: $HOME/.local/bin/tau)
      --ad-hoc          Fallback to ad-hoc signing (`-`); note TCC grants reset on rebuild
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--identity)
      [[ $# -ge 2 ]] || { echo "Error: $1 requires an argument" >&2; exit 2; }
      IDENTITY="$2"
      shift 2
      ;;
    -b|--bin)
      [[ $# -ge 2 ]] || { echo "Error: $1 requires an argument" >&2; exit 2; }
      BIN="$2"
      shift 2
      ;;
    --ad-hoc)
      AD_HOC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      IDENTITY="$1"
      shift
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: sign-mac.sh is only for macOS (Darwin)." >&2
  exit 1
fi

if [[ ! -f "$BIN" ]]; then
  echo "Error: binary not found at $BIN" >&2
  echo "Build and install first (e.g., cargo build --release && install -m 0755 target/release/tau \"$BIN\")." >&2
  exit 1
fi

if [[ "$AD_HOC" -eq 1 ]]; then
  echo "Warning: using ad-hoc signature ('-'). macOS TCC / Local Network grants will NOT persist across rebuilds." >&2
  codesign --force --sign - --timestamp=none "$BIN"
  codesign --verify --verbose=2 "$BIN"
  echo "OK: ad-hoc signed $BIN"
  exit 0
fi

IDENTITIES="$(security find-identity -v -p codesigning 2>/dev/null || true)"
if ! printf '%s\n' "$IDENTITIES" | grep -Fq "\"${IDENTITY}\""; then
  cat >&2 <<EOF
Error: Code Signing identity "${IDENTITY}" was not found in your macOS keychain.

To create a stable self-signed Code Signing certificate named "${IDENTITY}":
  1. Open Keychain Access (/System/Applications/Utilities/Keychain Access.app).
  2. In the menu bar, choose: Keychain Access -> Certificate Assistant -> Create a Certificate...
  3. Set:
       - Name:             ${IDENTITY}
       - Identity Type:    Self Signed Root
       - Certificate Type: Code Signing
       - Keychain:         login
  4. Click Create, then Continue, then Done.
  5. In the "login" keychain -> "My Certificates", double-click "${IDENTITY}",
     expand "Trust", and set "Code Signing" to "Always Trust".
  6. Verify it appears with:
       security find-identity -v -p codesigning
  7. Re-run this script:
       $(basename "$0") "${IDENTITY}"

Temporary fallback (does NOT preserve TCC grants across rebuilds):
  $(basename "$0") --ad-hoc
EOF
  exit 1
fi

echo "Signing $BIN with identity \"${IDENTITY}\"..."
codesign --force --sign "$IDENTITY" --timestamp=none "$BIN"

echo "Verifying signature..."
codesign --verify --verbose=2 "$BIN"
codesign -dv --verbose=1 "$BIN" 2>&1 | grep -E '^(Identifier|Authority|CDHash|Signature)=' || true

echo "OK: $BIN signed with \"${IDENTITY}\"."
