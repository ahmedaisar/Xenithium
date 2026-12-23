# Xe-LPG / Meteor Lake port

## Goal and hardware boundary

Add a native SYCL + ESIMD backend for Intel Xe-LPG integrated graphics, initially
targeting the Intel Core Ultra 5 135U (Meteor Lake), 32 GB system memory, and
Ubuntu 24.04 under WSL2. The Windows host supplies the graphics kernel driver;
the Linux guest must use the supported WSL GPU interface and compatible
user-mode Intel compute runtime.

This is a porting target, not a claim that the existing Battlemage build runs
on Xe-LPG. The current upstream build defaults to the `bmg` AOT target and
contains B-series assumptions. Those defaults must remain intact until the
new backend has independently passed its gates.

## Non-goals for the first implementation

- No rewrite of the inference engine, tokenizer, HTTP server, scheduler, or API.
- No CPU fallback presented as GPU inference.
- No changes to the existing Battlemage backend's performance path.
- No promise of a working Qwen3.6 model before its architecture and checkpoint
  format have been verified against the upstream model implementation.
- No fixed tokens/second target before a reproducible Xe-LPG baseline exists.

## Design decisions

1. **Native GPU execution.** Use Intel SYCL, Level Zero and ESIMD where the
   device/compiler/runtime combination supports them. Keep the existing host
   and model layers reusable.
2. **Separate target configuration.** Add an explicit Xe-LPG configuration;
   do not silently replace `bmg` or share target-specific compiler flags.
3. **WSL2-first validation.** Detect `/dev/dxg`, compiler/runtime versions,
   SYCL devices and Level Zero visibility. Treat `/dev/dri` absence as
   informational in WSL2, not by itself as proof that GPU access is broken.
4. **JIT before AOT.** Prove device discovery and runtime kernel execution
   before selecting an AOT architecture string. Do not assume `spir64_gen`
   plus an unverified device target is sufficient.
5. **UMA-aware memory accounting.** Distinguish Windows physical RAM, WSL
   memory limits, GPU-accessible allocations, model weights, KV cache,
   temporary workspaces and staging buffers. Do not report all system RAM as
   available GPU memory.
6. **Qwen in stages.** Validate simple dense operations first, then the
   existing Qwen model path where compatible, then MoE routing and expert
   residency. Qwen3.6-35B-A3B is a separate architecture/checkpoint milestone;
   do not assume its `qwen3_5_moe` implementation maps to existing modules.

## Backend boundaries

The runtime abstraction should own device enumeration, queue/context lifetime,
capability reporting, allocation and transfer primitives. Keep kernel
selection static or table-driven in hot paths; avoid per-operation virtual
dispatch in inner loops. Target-specific kernels should be compiled in
separate libraries or target-scoped build units.

Expected components:

- **Device/runtime:** SYCL device selection and Level Zero interop where needed.
- **Memory:** shared-USM allocation, allocation accounting, bounded staging,
  and explicit failure handling.
- **Kernels:** correctness-first vector/reduction, normalization, GEMM,
  activation, attention and quantized matrix operations.
- **Model execution:** reuse architecture code only where tensor layout,
  quantization and numerical semantics match.
- **Diagnostics:** record device identity, runtime/compiler versions, memory
  capabilities and whether an operation actually executed on the GPU.

## Milestones and pull requests

### PR 1 — Foundation and observability

- This plan and a read-only WSL2/Xe-LPG diagnostic script.
- Portable GitHub Actions checks for shell syntax, ShellCheck and diagnostics.
- No inference or GPU support is claimed by this PR.

### PR 2 — Native Xe-LPG runtime

- Separate CMake target/configuration and device identity checks.
- SYCL/Level Zero smoke tests and shared-USM allocation tests.
- First native kernel execution, with an explicit no-CPU-fallback assertion.
- GPU tests run only on an approved, trusted self-hosted runner.

### PR 3 — Qwen execution

- Correctness-validated primitives and dense Qwen execution.
- MoE routing and bounded expert cache.
- Qwen3.6 architecture/checkpoint integration only after independent config,
  tensor and numerical validation.
- Context-length and memory-stress tests based on measured safe limits.

### PR 4 — Stabilisation and release

- Sustained inference, allocation recovery and regression tests.
- Reproducible performance reports against suitable Xe-LPG baselines.
- WSL2 setup guide, known limitations, release packaging and versioning.

## CI and runner security

### GitHub-hosted pull-request CI

The initial workflow checks shell syntax, ShellCheck and diagnostic-script
report mode. As portable tests are introduced, add host-only C++ tests and
compile checks. The existing project requires IntelLLVM/SYCL; a generic
Ubuntu runner with GCC or Clang is not a valid substitute for that compiler.
A future compiler job must install and pin a compatible Intel oneAPI toolchain
and must not imply GPU execution.

### Xe-LPG hardware CI

Use a dedicated, ephemeral or tightly controlled self-hosted runner on the
target laptop/WSL2 installation. Restrict it to manually dispatched runs or
trusted protected branches. Never execute untrusted fork/pull-request code on
a runner that can access the user's machine, credentials or local files.
Require environment approval for hardware jobs, use a dedicated runner
account, keep secrets out of job environments, and clean the workspace after
each run.

GitHub-hosted runners can validate portable code and build configuration;
they cannot certify the Meteor Lake GPU path. GPU acceptance requires logs
from the actual Xe-LPG device.

## Acceptance gates

- **Environment:** WSL2 kernel and `/dev/dxg` detected; supported Intel
  runtime and compiler versions recorded.
- **Device:** expected Intel device enumerated; device identity and backend
  selection recorded.
- **Execution:** SYCL kernel executes on Xe-LPG and results match a host
  reference within operation-specific tolerances.
- **Memory:** shared-USM allocation, transfer, reuse and failure paths tested;
  accounting never equates all RAM with free GPU memory.
- **Inference:** Qwen output is deterministic under greedy decoding for
  fixed inputs within documented numerical tolerance; no silent CPU fallback.
- **Stability:** sustained run and repeated allocation/deallocation tests pass.
- **Performance:** publish raw settings, runtime versions, context length,
  quantization, memory use and measured throughput. Establish targets only
  after baseline runs.

## Immediate diagnostic

From the WSL2 Ubuntu 24.04 shell:

```bash
chmod +x scripts/diagnose-xelpg.sh
scripts/diagnose-xelpg.sh
scripts/diagnose-xelpg.sh --strict
```

The first command is report-only. The strict command checks the initial WSL2
and SYCL prerequisites and is expected to fail until the toolchain is ready.
The script installs nothing and does not modify the system.
