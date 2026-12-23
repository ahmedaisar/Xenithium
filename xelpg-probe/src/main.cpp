#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool contains_case_insensitive(const std::string &text, const std::string &needle) {
  return lower(text).find(lower(needle)) != std::string::npos;
}

void print_device(const sycl::device &device) {
  const auto name = device.get_info<sycl::info::device::name>();
  const auto vendor = device.get_info<sycl::info::device::vendor>();
  const auto driver = device.get_info<sycl::info::device::driver_version>();
  const auto backend = device.get_backend();
  std::cout << "  name: " << name << '\n'
            << "  vendor: " << vendor << '\n'
            << "  vendor_id: 0x" << std::hex
            << device.get_info<sycl::info::device::vendor_id>() << std::dec << '\n'
            << "  driver: " << driver << '\n'
            << "  backend: "
            << (backend == sycl::backend::ext_oneapi_level_zero ? "Level Zero" : "other") << '\n'
            << "  device_type: "
            << (device.is_gpu() ? "GPU" : "non-GPU") << '\n';
}

int run() {
  const char *expected_env = std::getenv("XENITHIUM_XELPG_EXPECTED_DEVICE_ID");
  const std::string expected_id = expected_env ? expected_env : "0x7d45";

  std::cout << "Xenithium Xe-LPG SYCL probe\n"
            << "Expected device-id text: "
            << (expected_id.empty() ? "(any Intel Level Zero GPU)" : expected_id) << "\n";

  std::vector<sycl::device> candidates;
  for (const auto &platform : sycl::platform::get_platforms()) {
    for (const auto &device : platform.get_devices()) {
      std::cout << "\nDiscovered device:\n";
      print_device(device);
      if (!device.is_gpu()) continue;
      if (device.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
      if (device.get_info<sycl::info::device::vendor_id>() != 0x8086) continue;
      const auto name = device.get_info<sycl::info::device::name>();
      if (!expected_id.empty() && !contains_case_insensitive(name, expected_id)) continue;
      candidates.push_back(device);
    }
  }

  if (candidates.empty()) {
    std::cerr << "\nFAIL: no Intel Level Zero GPU matched the requested device. "
              << "For a diagnostic run on another Intel GPU, set "
              << "XENITHIUM_XELPG_EXPECTED_DEVICE_ID to an empty value.\n";
    return 2;
  }
  if (candidates.size() > 1) {
    std::cerr << "More than one matching GPU was found; refusing ambiguous selection.\n";
    return 2;
  }

  const sycl::device device = candidates.front();
  if (!device.has(sycl::aspect::usm_shared_allocations)) {
    std::cerr << "FAIL: selected GPU does not report shared-USM allocation support.\n";
    return 3;
  }

  try {
    sycl::queue queue(device, sycl::property_list{sycl::property::queue::in_order()});
    constexpr std::size_t count = 4096;
    auto *values = sycl::malloc_shared<std::uint32_t>(count, queue);
    if (!values) {
      std::cerr << "FAIL: sycl::malloc_shared returned null.\n";
      return 4;
    }

    for (std::size_t i = 0; i < count; ++i) values[i] = 0;
    const sycl::event event = queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> index) {
      const std::uint32_t i = static_cast<std::uint32_t>(index[0]);
      values[i] = i * 17u + 23u;
    });
    event.wait_and_throw();
    queue.wait_and_throw();

    std::size_t failures = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto expected = static_cast<std::uint32_t>(i * 17u + 23u);
      if (values[i] != expected) ++failures;
    }
    sycl::free(values, queue);

    if (failures != 0) {
      std::cerr << "FAIL: GPU kernel output mismatches: " << failures << " / " << count << '\n';
      return 5;
    }

    std::cout << "\nPASS: selected Intel GPU through Level Zero.\n"
              << "PASS: shared USM allocation and GPU kernel execution (" << count << " elements).\n"
              << "PASS: output matched the host reference; no CPU device was selected.\n";
    return 0;
  } catch (const sycl::exception &error) {
    std::cerr << "SYCL failure: " << error.what() << '\n';
    return 6;
  } catch (const std::exception &error) {
    std::cerr << "Failure: " << error.what() << '\n';
    return 7;
  }
}

}  // namespace

int main() {
  try {
    return run();
  } catch (const sycl::exception &error) {
    std::cerr << "SYCL initialisation failure: " << error.what() << '\n';
    return 10;
  } catch (const std::exception &error) {
    std::cerr << "Initialisation failure: " << error.what() << '\n';
    return 11;
  }
}
