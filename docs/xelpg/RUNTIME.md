# Xe-LPG standalone runtime

This is an isolated JIT-built SYCL/Level Zero runtime target. It is intentionally
not part of the default Xenithium build and does not inherit the default
Battlemage `spir64_gen -device bmg` flags.

## Build

From the repository root on a Linux environment with Intel oneAPI DPC++ and
Level Zero development headers/loader installed:

```bash
cmake -S xelpg-runtime -B build-xelpg-runtime \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build-xelpg-runtime --parallel 2
```

The compiler uses `-fsycl` without an AOT target, allowing the runtime to JIT
for the selected device. The executable defaults to PCI device ID `0x7d45`;
an alternate 16-bit device ID can be passed as its sole argument:

```bash
./build-xelpg-runtime/xenithium-xelpg-runtime
./build-xelpg-runtime/xenithium-xelpg-runtime 0x7d45
```

## What it verifies

- Selects only the Intel Level Zero GPU with the exact requested PCI device ID.
  It fails instead of silently falling back to CPU or another GPU.
- Reports Level Zero device identity, integrated status, EU geometry, module
  capacity, PCI BDF and queue-group capabilities.
- Reports SYCL global/local memory, maximum allocation, compute units, clock
  and device/shared/host USM aspects.
- Runs a small shared-USM kernel and validates every output element.

The module capacity and SYCL global-memory values are descriptive ceilings,
not free-memory estimates or safe model budgets. This increment does not query
sysman free memory, establish a WSL memory budget, or claim inference support.

## Deliberate exclusions

No Battlemage card table, launch profile, ESIMD library, Fabric, peer memory,
multi-GPU path, model loader, quantized GEMM or Qwen integration is linked.
The runtime is an initial engine-facing boundary; future increments must add
measured allocation accounting and kernel primitives before model integration.
