# Xe-LPG WSL2 smoke test

This probe is intentionally separate from the main Xenithium build. It uses
SYCL JIT and Level Zero to verify that the WSL2 guest can discover and execute
on the Intel Meteor Lake iGPU. It does not compile or execute Xenithium's
Battlemage ESIMD kernels, and passing it is not yet proof that the full engine
or Qwen inference works.

## Prerequisites

- Windows host with the Intel graphics driver installed.
- WSL2 Ubuntu 24.04 with `/dev/dxg`.
- Intel oneAPI DPC++ compiler (`icpx`) and a compatible Intel GPU compute
  runtime installed in the WSL guest.
- CMake 3.20+ and Ninja.

Check the environment first:

```bash
scripts/diagnose-xelpg.sh
```

## Configure and run

From the repository root:

```bash
cmake -S xelpg-probe -B "$HOME/build/xenithium-xelpg-probe" \
  -G Ninja -DCMAKE_CXX_COMPILER=icpx
cmake --build "$HOME/build/xenithium-xelpg-probe" --parallel 2
XENITHIUM_XELPG_EXPECTED_DEVICE_ID=0x7d45 \
  ctest --test-dir "$HOME/build/xenithium-xelpg-probe" --output-on-failure
```

The default expected device-id text is `0x7d45`. The probe selects exactly one
Intel GPU exposed through the Level Zero backend whose reported name contains
that text. It then allocates shared USM, launches a SYCL kernel on that explicit
GPU queue, waits for completion and checks all output values against a host
reference. A CPU device is never selected as a fallback.

For diagnostic testing on another Intel Level Zero GPU only, set
`XENITHIUM_XELPG_EXPECTED_DEVICE_ID=` (empty). Do not use that setting for the
Meteor Lake acceptance result.

## What a pass proves

- SYCL can enumerate an Intel GPU using the Level Zero backend.
- The expected Meteor Lake device is visible (name string includes `0x7d45`).
- Shared-USM allocation succeeds.
- A GPU kernel executes and returns correct values.

It does **not** prove ESIMD support, AOT compilation, Level Zero memory
budgeting, Xenithium runtime integration, model loading or Qwen inference.
Those remain separate acceptance gates.
