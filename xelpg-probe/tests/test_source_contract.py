#!/usr/bin/env python3
"""Portable guardrails for the isolated Xe-LPG probe build."""

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ProbeSourceContract(unittest.TestCase):
    def test_build_is_jit_and_does_not_inherit_battlemage_aot_flags(self):
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("IntelLLVM", cmake)
        self.assertIn("-fsycl", cmake)
        self.assertNotIn("spir64_gen", cmake)
        self.assertNotIn("bmg", cmake)

    def test_device_selection_is_explicitly_gpu_level_zero_intel(self):
        source = (ROOT / "src/main.cpp").read_text(encoding="utf-8")
        self.assertIn("device.is_gpu()", source)
        self.assertIn("sycl::backend::ext_oneapi_level_zero", source)
        self.assertIn("vendor_id>() != 0x8086", source)
        self.assertIn("XENITHIUM_XELPG_EXPECTED_DEVICE_ID", source)

    def test_probe_checks_shared_usm_and_real_kernel_output(self):
        source = (ROOT / "src/main.cpp").read_text(encoding="utf-8")
        self.assertIn("usm_shared_allocations", source)
        self.assertIn("sycl::malloc_shared", source)
        self.assertIn("queue.parallel_for", source)
        self.assertIn("event.wait_and_throw()", source)
        self.assertIn("values[i] != expected", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
