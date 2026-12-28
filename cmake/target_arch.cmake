# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and the GPU target(s).
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   WAVEFIRE_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(WAVEFIRE_ARM64 ON)
else()
  set(WAVEFIRE_ARM64 OFF)
endif()

string(REPLACE ";" "," _wavefire_hip_arches_str "${WAVEFIRE_HIP_ARCHES}")
add_compile_definitions(WAVEFIRE_BACKEND_HIP=1 __HIP_PLATFORM_AMD__=1 WAVEFIRE_HIP_ARCHES_STR="${_wavefire_hip_arches_str}")
if(WAVEFIRE_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  wavefire_arm64_global_flags()
  message(STATUS "wavefire: Arm64, NEON CPU kernels; HIP arch ${CMAKE_HIP_ARCHITECTURES}")
else()
  message(STATUS "wavefire: x86-64, AVX2 / AVX-512 CPU kernels; HIP arch ${CMAKE_HIP_ARCHITECTURES}")
endif()
