#pragma once

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::xelpg {

struct DeviceReport {
  std::string name;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  bool integrated = false;
  uint32_t slices = 0;
  uint32_t subslices_per_slice = 0;
  uint32_t eus_per_subslice = 0;
  uint32_t threads_per_eu = 0;
  uint64_t module_bytes = 0;
  uint64_t max_allocation_bytes = 0;
  uint64_t global_memory_bytes = 0;
  uint64_t local_memory_bytes = 0;
  uint32_t compute_units = 0;
  uint32_t max_clock_mhz = 0;
  bool usm_device = false;
  bool usm_shared = false;
  bool usm_host = false;
  uint32_t queue_groups = 0;
  bool has_compute_queue = false;
  bool has_copy_queue = false;
  std::string pci_bdf;
};

// A deliberately separate, single-device Xe-LPG runtime. It uses SYCL JIT
// compilation and a SYCL-owned Level Zero context; it does not create a
// Battlemage CardView, LaunchProfile, Fabric, or ESIMD kernel dependency.
class Runtime {
 public:
  static Runtime open(uint32_t expected_device_id = 0x7d45);

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;
  Runtime(Runtime &&) noexcept = default;
  Runtime &operator=(Runtime &&) noexcept = default;

  const DeviceReport &report() const { return report_; }
  sycl::device &device() { return device_; }
  sycl::context &context() { return context_; }
  sycl::queue &queue() { return queue_; }

  void *allocate_device(size_t bytes);
  void release(void *ptr);
  bool run_shared_usm_smoke_test();

 private:
  Runtime(sycl::device device, sycl::context context, sycl::queue queue, DeviceReport report);

  sycl::device device_;
  sycl::context context_;
  sycl::queue queue_;
  DeviceReport report_;
};

}  // namespace xenithium::xelpg
