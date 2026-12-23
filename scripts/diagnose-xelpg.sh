#!/usr/bin/env bash
# Read-only diagnostic report for the Xenithium Xe-LPG port.
# Safe to run on the Windows host's WSL2 Ubuntu guest; installs nothing and changes nothing.
set -uo pipefail

strict=0
case "${1:-}" in
  "") ;;
  --strict) strict=1 ;;
  -h|--help)
    echo "Usage: scripts/diagnose-xelpg.sh [--strict]"
    echo "  Default: report available GPU/SYCL components without failing."
    echo "  --strict: return non-zero unless WSL2, /dev/dxg, icpx and sycl-ls are present."
    exit 0
    ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
esac

missing=0
have() { command -v "$1" >/dev/null 2>&1; }

section() { printf '\n== %s ==\n' "$1"; }
check_command() {
  local name="$1"
  if have "$name"; then
    printf '[found] %s: %s\n' "$name" "$(command -v "$name")"
  else
    printf '[missing] %s\n' "$name"
    missing=$((missing + 1))
  fi
}
check_path() {
  local path="$1"
  if [[ -e "$path" ]]; then
    printf '[found] %s\n' "$path"
  else
    printf '[missing] %s\n' "$path"
    missing=$((missing + 1))
  fi
}

printf 'Xe-LPG WSL2 diagnostic\n'
printf 'Timestamp (UTC): %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
printf 'Host name: %s\n' "$(hostname)"
printf 'Kernel: %s\n' "$(uname -srmo)"

section "Operating system"
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  printf 'Distribution: %s\n' "${PRETTY_NAME:-unknown}"
else
  printf 'Distribution: /etc/os-release unavailable\n'
fi
if grep -qiE 'microsoft|wsl' /proc/sys/kernel/osrelease /proc/version 2>/dev/null; then
  printf '[found] WSL kernel marker\n'
  is_wsl=1
else
  printf '[missing] WSL kernel marker\n'
  is_wsl=0
  missing=$((missing + 1))
fi

section "GPU device interfaces"
check_path /dev/dxg
if [[ -d /dev/dri ]]; then
  printf '[found] /dev/dri directory\n'
  find /dev/dri -maxdepth 1 -mindepth 1 -printf '  %p\n' 2>/dev/null || true
else
  printf '[info] /dev/dri is not exposed (not necessarily a WSL2 failure; inspect /dev/dxg)\n'
fi

section "Intel toolchain and runtime"
check_command icpx
check_command sycl-ls
check_command zeinfo
check_command clinfo
if have icpx; then
  icpx --version 2>&1 | head -n 3
fi
if have sycl-ls; then
  printf '\nSYCL devices:\n'
  sycl-ls 2>&1 || true
fi
if have zeinfo; then
  printf '\nLevel Zero summary:\n'
  zeinfo 2>&1 | head -n 60 || true
fi
if have clinfo; then
  printf '\nOpenCL summary:\n'
  clinfo 2>&1 | head -n 45 || true
fi

section "Memory"
grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>/dev/null || true

section "WSL and host-driver notes"
printf 'The Windows host owns the Intel graphics kernel driver in WSL2.\n'
printf 'Record the Windows Intel graphics driver version separately on the host.\n'
printf 'Do not infer dedicated VRAM from /proc/meminfo: Xe-LPG uses shared system memory.\n'

if (( strict )); then
  if (( is_wsl == 1 )) && [[ -e /dev/dxg ]] && have icpx && have sycl-ls; then
    printf '\n[pass] strict prerequisite checks\n'
  else
    printf '\n[fail] strict prerequisite checks (%d missing prerequisite(s))\n' "$missing"
    exit 1
  fi
else
  printf '\n[info] report-only mode; missing optional tools do not fail this run\n'
fi
