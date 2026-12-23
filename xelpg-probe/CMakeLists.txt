cmake_minimum_required(VERSION 3.20)
project(xenithium_xelpg_probe LANGUAGES CXX)

# A deliberately isolated JIT/SYCL smoke test. It does not include Xenithium's
# Battlemage AOT flags or link the engine's BMG-tuned kernel libraries.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(FATAL_ERROR
    "Xe-LPG probe requires Intel oneAPI DPC++ (icpx); got ${CMAKE_CXX_COMPILER_ID}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(xenithium-xelpg-probe src/main.cpp)
target_compile_options(xenithium-xelpg-probe PRIVATE -fsycl -Wall -Wextra -Wpedantic)
target_link_options(xenithium-xelpg-probe PRIVATE -fsycl)

enable_testing()
add_test(NAME xelpg-sycl-level-zero-smoke COMMAND xenithium-xelpg-probe)
set_tests_properties(xelpg-sycl-level-zero-smoke PROPERTIES LABELS "gpu" TIMEOUT 120)
