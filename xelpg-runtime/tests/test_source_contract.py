from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CMAKE = (ROOT / "xelpg-runtime" / "CMakeLists.txt").read_text()
SOURCE = (ROOT / "xelpg-runtime" / "src" / "runtime.cpp").read_text()
HEADER = (ROOT / "include" / "xenithium" / "xelpg" / "runtime.hpp").read_text()
ROOT_CMAKE = (ROOT / "CMakeLists.txt").read_text()


def test_xelpg_target_uses_jit_without_battlemage_aot_flags():
    assert "-fsycl" in CMAKE
    assert "-fsycl-targets" not in CMAKE
    assert "-device bmg" not in CMAKE
    assert "spir64_gen" not in CMAKE


def test_runtime_selects_exact_intel_level_zero_device():
    assert "sycl::backend::ext_oneapi_level_zero" in SOURCE
    assert "props.vendorId != 0x8086" in SOURCE
    assert "props.deviceId != expected_device_id" in SOURCE
    assert "refusing CPU or other-GPU fallback" in SOURCE


def test_runtime_reports_memory_and_queue_capabilities():
    for token in (
        "zeDeviceGetMemoryProperties",
        "zeDeviceGetCommandQueueGroupProperties",
        "usm_device_allocations",
        "usm_shared_allocations",
        "max_mem_alloc_size",
    ):
        assert token in SOURCE


def test_runtime_exposes_engine_facing_queue_and_allocator():
    assert "allocate_device(size_t bytes)" in SOURCE
    assert "run_shared_usm_smoke_test()" in SOURCE
    assert "sycl::queue &queue()" in HEADER


def test_default_battlemage_build_is_unchanged():
    assert 'set(XENITHIUM_SYCL_TARGET "spir64_gen" CACHE STRING "SYCL AOT target")' in ROOT_CMAKE
    assert 'set(XENITHIUM_SYCL_DEVICE "bmg" CACHE STRING "AOT device (bmg = Battlemage)")' in ROOT_CMAKE
