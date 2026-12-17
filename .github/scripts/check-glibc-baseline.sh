#!/usr/bin/env bash
# Fail if any ELF binary requires a GLIBC symbol version newer than a baseline.
#
# Usage: check-glibc-baseline.sh <max-glibc-version> <binary> [<binary>...]
# Example: check-glibc-baseline.sh 2.31 target/aarch64-unknown-linux-gnu/release/tau
#
# Uses `readelf`, which reads ELF files of any architecture, so an x86_64 runner
# can check aarch64 binaries too.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <max-glibc-version> <binary> [<binary>...]" >&2
  exit 2
fi

baseline="$1"
shift

# Returns success when version $1 is strictly newer than version $2.
version_gt() {
  [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n1)" == "$1" ]]
}

status=0
for bin in "$@"; do
  if [[ ! -f "${bin}" ]]; then
    echo "::error::${bin}: no such file"
    status=1
    continue
  fi

  versions="$(readelf -V --wide "${bin}" \
    | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' \
    | sed 's/^GLIBC_//' \
    | sort -uV || true)"

  if [[ -z "${versions}" ]]; then
    # A dynamically linked glibc binary always references at least one
    # GLIBC_* version; an empty result means the scan itself is broken.
    echo "::error::${bin}: no GLIBC_* version references found (not a glibc-linked ELF?)"
    status=1
    continue
  fi

  newest="$(printf '%s\n' "${versions}" | tail -n1)"
  echo "${bin}: newest required GLIBC_${newest} (baseline GLIBC_${baseline})"

  too_new=()
  while IFS= read -r v; do
    if version_gt "${v}" "${baseline}"; then
      too_new+=("${v}")
    fi
  done <<< "${versions}"

  if [[ ${#too_new[@]} -gt 0 ]]; then
    status=1
    for v in "${too_new[@]}"; do
      echo "::error::${bin} requires GLIBC_${v}, newer than baseline GLIBC_${baseline}"
      readelf --dyn-syms --wide "${bin}" | grep -E "@@?GLIBC_${v//./\\.}( |$)" | sed 's/^/    /' || true
    done
  fi
done

exit "${status}"
