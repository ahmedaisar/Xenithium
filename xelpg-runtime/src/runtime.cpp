#include "xenithium/xelpg/runtime.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace xenithium::xelpg {
namespace {

std::string bdf_text(const ze_pci_ext_properties_t &pci) {
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(4) << pci.address.domain << ':'
      << std::setw(2) << static_cast<unsigned>(pci.address.bus) << ':'
      << std::setw(2) << static_cast<unsigned>(pci.address.device) << '.'
      << static_cast<unsigned>(pci.address.function);
  return out.str();
}

DeviceReport inspect(const sycl::device &device, ze_device_handle_t native) {
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  const ze_result_t prop_result = zeDeviceGetProperties(native, &props);
  if (prop_result != ZE_RESULT_SUCCESS)
    throw std::runtime_error("Xe-LPG: zeDeviceGetProperties failed: " + std::to_string(prop_result));

  DeviceReport out;
  out.name = props.name;
  out.vendor_id = props.vendorId;
  out.device_id = props.deviceId;
  out.integrated = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
  out.slices = props.numSlices;
  out.subslices_per_slice = props.numSubslicesPerSlice;
  out.eus_per_subslice = props.numEUsPerSubslice;
  out.threads_per_eu = props.numThreadsPerEU;
  out.max_clock_mhz = props.coreClockRate;

  uint32_t memory_count = 0;
  if (zeDeviceGetMemoryProperties(native, &memory_count, nullptr) == ZE_RESULT_SUCCESS && memory_count) {
    std::vector<ze_device_memory_properties_t> memories(memory_count);
    for (auto &memory : memories) memory.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
    if (zeDeviceGetMemoryProperties(native, &memory_count, memories.data()) == ZE_RESULT_SUCCESS) {
      for (uint32_t i = 0; i < memory_count; ++i) out.module_bytes += memories[i].totalSize;
    }
  }

  ze_pci_ext_properties_t pci{};
  pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
  if (zeDevicePciGetPropertiesExt(native, &pci) == ZE_RESULT_SUCCESS) out.pci_bdf = bdf_text(pci);

  out.max_allocation_bytes = device.get_info<sycl::info::device::max_mem_alloc_size>();
  out.global_memory_bytes = device.get_info<sycl::info::device::global_mem_size>();
  out.local_memory_bytes = device.get_info<sycl::info::device::local_mem_size>();
  out.compute_units = device.get_info<sycl::info::device::max_compute_units>();
  out.max_clock_mhz = device.get_info<sycl::info::device::max_clock_frequency>();

  out.usm_device = device.has(sycl::aspect::usm_device_allocations);
  out.usm_shared = device.has(sycl::aspect::usm_shared_allocations);
  out.usm_host = device.has(sycl::aspect::usm_host_allocations);

  uint32_t group_count = 0;
  if (zeDeviceGetCommandQueueGroupProperties(native, &group_count, nullptr) == ZE_RESULT_SUCCESS && group_count) {
    std::vector<ze_command_queue_group_properties_t> groups(group_count);
    for (auto &group : groups) group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (zeDeviceGetCommandQueueGroupProperties(native, &group_count, groups.data()) == ZE_RESULT_SUCCESS) {
      out.queue_groups = group_count;
      for (uint32_t i = 0; i < group_count; ++i) {
        out.has_compute_queue |= (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
        out.has_copy_queue |= (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
      }
    }
  }
  return out;
}

}  // namespace

Runtime::Runtime(sycl::device device, sycl::context context, sycl::queue queue, DeviceReport report)
    : device_(std::move(device)), context_(std::move(context)), queue_(std::move(queue)), report_(std::move(report)) {}

Runtime Runtime::open(uint32_t expected_device_id) {
  if (expected_device_id == 0 || expected_device_id > 0xffff)
    throw std::invalid_argument("Xe-LPG: expected device ID must be a non-zero 16-bit PCI ID");

  for (const auto &platform : sycl::platform::get_platforms()) {
    for (const auto &device : platform.get_devices()) {
      if (device.get_backend() != sycl::backend::ext_oneapi_level_zero || !device.is_gpu()) continue;
      const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device);
      ze_device_properties_t props{};
      props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(native, &props) != ZE_RESULT_SUCCESS) continue;
      if (props.vendorId != 0x8086 || props.deviceId != expected_device_id) continue;

      if (!device.has(sycl::aspect::usm_shared_allocations))
        throw std::runtime_error("Xe-LPG: selected GPU does not support shared USM");
      if (!device.has(sycl::aspect::usm_device_allocations))
        throw std::runtime_error("Xe-LPG: selected GPU does not support device USM");

      sycl::context context(device);
      sycl::property_list properties{sycl::property::queue::in_order()};
      sycl::queue queue(context, device, properties);
      DeviceReport report = inspect(device, native);
      return Runtime(device, context, queue, std::move(report));
    }
  }
  std::ostringstream message;
  message << "Xe-LPG: no Level Zero Intel GPU with PCI device ID 0x" << std::hex << expected_device_id
          << " was found; refusing CPU or other-GPU fallback";
  throw std::runtime_error(message.str());
}

void *Runtime::allocate_device(size_t bytes) {
  if (!bytes) throw std::invalid_argument("Xe-LPG: zero-byte device allocation");
  void *ptr = sycl::malloc_device(bytes, device_, context_);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}

void Runtime::release(void *ptr) {
  if (ptr) sycl::free(ptr, context_);
}

bool Runtime::run_shared_usm_smoke_test() {
  constexpr size_t count = 1024;
  auto *values = sycl::malloc_shared<uint32_t>(count, device_, context_);
  if (!values) throw std::bad_alloc();
  try {
    queue_.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
      values[i] = static_cast<uint32_t>(i[0]) * 17u + 23u;
    }).wait_and_throw();
    bool valid = true;
    for (size_t i = 0; i < count; ++i) valid &= values[i] == static_cast<uint32_t>(i) * 17u + 23u;
    sycl::free(values, context_);
    return valid;
  } catch (...) {
    sycl::free(values, context_);
    throw;
  }
}

}  // namespace xenithium::xelpg
