#include "xenithium/xelpg/runtime.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  uint32_t expected_id = 0x7d45;
  if (argc == 2) expected_id = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0));
  else if (argc > 2) {
    std::cerr << "usage: xenithium-xelpg-runtime [expected-pci-device-id]\n";
    return 2;
  }

  try {
    auto runtime = xenithium::xelpg::Runtime::open(expected_id);
    const auto &r = runtime.report();
    std::cout << "device: " << r.name << '\n'
              << "vendor_id: 0x" << std::hex << r.vendor_id << '\n'
              << "device_id: 0x" << r.device_id << std::dec << '\n'
              << "integrated: " << (r.integrated ? "yes" : "no") << '\n'
              << "pci_bdf: " << (r.pci_bdf.empty() ? "unknown" : r.pci_bdf) << '\n'
              << "eu_geometry: " << r.slices << " slices x " << r.subslices_per_slice
              << " subslices x " << r.eus_per_subslice << " EUs; "
              << r.threads_per_eu << " threads/EU\n"
              << "module_bytes: " << r.module_bytes << " (reported module capacity, not free memory)\n"
              << "global_memory_bytes: " << r.global_memory_bytes << '\n'
              << "max_allocation_bytes: " << r.max_allocation_bytes << '\n'
              << "local_memory_bytes: " << r.local_memory_bytes << '\n'
              << "compute_units: " << r.compute_units << '\n'
              << "max_clock_mhz: " << r.max_clock_mhz << '\n'
              << "usm_device/shared/host: " << r.usm_device << '/' << r.usm_shared << '/' << r.usm_host << '\n'
              << "queue_groups: " << r.queue_groups << " compute=" << r.has_compute_queue
              << " copy=" << r.has_copy_queue << '\n';

    if (!r.has_compute_queue) throw std::runtime_error("Xe-LPG: no compute-capable Level Zero queue group");
    const bool passed = runtime.run_shared_usm_smoke_test();
    std::cout << "shared_usm_kernel: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
