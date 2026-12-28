# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and the GPU target(s).
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

string(REPLACE ";" "," _basalt_hip_arches_str "${BASALT_HIP_ARCHES}")
add_compile_definitions(BASALT_BACKEND_HIP=1 __HIP_PLATFORM_AMD__=1 BASALT_HIP_ARCHES_STR="${_basalt_hip_arches_str}")
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; HIP arch ${CMAKE_HIP_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; HIP arch ${CMAKE_HIP_ARCHITECTURES}")
endif()
