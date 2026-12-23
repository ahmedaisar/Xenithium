# ADR-0001: Xe-LPG engine integration boundary

- Status: accepted for the initial Xe-LPG port
- Date: 2026-12-23
- Target: Intel Meteor Lake Xe-LPG iGPU, first deployment through WSL2
- Scope: runtime and kernel integration; this ADR does not claim inference support

## Context

The existing Xenithium runtime is not wholly Battlemage-specific. The Level Zero
layer in `src/rt/l0.cpp` already provides device enumeration, device properties,
contexts, USM allocation, queue-group discovery, copies and sysman memory
queries. `src/rt/device.cpp` matches a native Level Zero device to its SYCL
device and deliberately shares the native Level Zero context with SYCL. Those
are useful foundations for a single-GPU Xe-LPG runtime.

The surrounding device policy and kernel build are materially Xe2/Battlemage
specific:

- `include/xenithium/rt/launch_profile.hpp` defines Xe2 constants, including
  eight XVEs per core and Xe2 SLM/thread assumptions.
- `include/xenithium/rt/card.hpp` derives launch geometry from those constants
  and contains fallback behavior designed around the B70.
- `include/xenithium/util/cards.hpp` is explicitly a Battlemage card table.
  An unlisted GPU can be identified as unknown, but that does not make the
  Battlemage launch profile or tuned kernels valid for it.
- `cmake/Xenithium.cmake` applies `spir64_gen` plus `-device bmg` to every
  SYCL target. The root CMake configuration defaults to that AOT target.
- `src/kernels/CMakeLists.txt` builds the existing ESIMD kernel families,
  splits 128/256-GRF libraries, and links oneDNN. This is not a generic
  Xe-LPG kernel set.

Therefore, simply changing the AOT device string or removing the `bmg` flag
would create a build that may compile incorrectly or, worse, run kernels with
invalid architecture assumptions.

## Decision

1. Preserve the existing Battlemage build and its defaults unchanged.
2. Reuse the Level Zero/SYCL interoperability pattern only after its required
   capabilities have been independently checked for the target device.
3. Add a distinct Xe-LPG device profile. It must be populated from queried
   device properties and validated architectural facts; it must not inherit
   BMG/Xe2 constants or use the B70 fallback as a substitute for missing data.
4. Keep Xe-LPG kernels in a separate target/source set. Do not link the
   Battlemage ESIMD libraries into the Xe-LPG backend by default.
5. Begin with a minimal, single-device runtime and correctness kernels. Do not
   bring in the multi-card Fabric, peer IPC, BMG card emulation, expert-cache
   placement, or performance-tuned attention/MoE paths until each has a
   separate compatibility case.
6. Keep runtime capability checks explicit: Level Zero device identity,
   queue-group capabilities, USM allocation types, SYCL/Level Zero context
   interoperability, kernel execution, and allocation/free accounting.
7. Keep the Qwen model layer separate from backend enablement. Model support
   follows only after the Xe-LPG backend has a working dense GEMM and
   normalization path with numerical parity tests.

## Initial runtime boundary

The first engine-facing Xe-LPG slice should be a one-device backend with:

- Level Zero device and driver metadata, including PCI/device ID and integrated
  device status.
- A single SYCL device mapped to the same native Level Zero device.
- One shared native context, with ownership unambiguous between SYCL and
  Level Zero.
- Explicit queue-family selection based on reported flags; fail clearly if a
  required queue capability is absent.
- Separate allocation capability reporting for device, shared and host USM.
  Do not treat shared USM support as proof of high-bandwidth device memory.
- A conservative memory budget that distinguishes reported module size,
  sysman free memory (when available), WSL guest limits and application
  reservations. Unknown values remain unknown; they are not replaced with
  total system RAM.
- A standalone diagnostic executable that reports these properties without
  constructing a Battlemage launch profile or loading model kernels.

This boundary should not change the public server API or model registry.

## Kernel progression

The kernel backend must be developed independently of the BMG ESIMD sources:

1. A plain SYCL correctness kernel and memory-transfer tests.
2. FP32/FP16/BF16 elementwise and normalization primitives, with feature checks.
3. A conservative dense GEMM baseline, followed by measured Xe-LPG-specific
   tiling and subgroup variants.
4. Quantized GEMM and row-wise weight paths only after exact host-reference
   parity is established.
5. Attention and MoE only after the dense path is stable and the actual
   Qwen checkpoint architecture is verified.

No AOT target string, subgroup width, matrix extension, SLM size, EU/Xe-core
mapping, or ESIMD capability is assumed by this ADR. Each must be queried or
verified against supported Intel documentation and compiler/runtime behavior.

## Validation gates

- **Build isolation:** default BMG configuration and its compile/link flags
  remain unchanged.
- **Device identity:** the Xe-LPG backend selects only the intended Intel GPU;
  it never silently falls back to CPU or another GPU.
- **Interop:** Level Zero allocations are usable from kernels created with the
  matching SYCL context, and allocation ownership/freeing is tested.
- **Queue correctness:** selected queue groups support the operations used;
  no hard-coded queue ordinal is assumed.
- **Memory correctness:** allocation type and size are queried, failed
  allocations are surfaced, and the reported budget is conservative.
- **Numerical correctness:** every new kernel is compared against an exact or
  tolerance-defined host reference across edge shapes and dtypes.
- **Regression:** existing Battlemage host and GPU gates remain unchanged.

## Consequences

The first Xe-LPG engine increment will not deliver model inference. It will
deliver a clean runtime boundary and verifiable device/memory/queue behavior.
This is intentional: it makes subsequent kernel work testable and prevents
architecture assumptions from leaking into the existing BMG backend.

The standalone SYCL/Level Zero probe added earlier proves only its stated
smoke-test contract when executed on hardware. It does not prove this engine
boundary, ESIMD support, kernel portability, or Qwen inference.
