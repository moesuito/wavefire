# wavefire: a local inference engine for AMD RDNA 4 (HIP) GPUs.
cmake_minimum_required(VERSION 3.24)
set(WAVEFIRE_BACKEND "HIP" CACHE STRING "GPU backend: HIP, the only one")
if(NOT WAVEFIRE_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "WAVEFIRE_BACKEND is '${WAVEFIRE_BACKEND}': this engine builds for HIP only")
endif()
if(NOT DEFINED WAVEFIRE_HIP_ARCHES)
  if(DEFINED CMAKE_HIP_ARCHITECTURES AND NOT "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
    set(_wavefire_hip_arches_default "${CMAKE_HIP_ARCHITECTURES}")
  elseif(DEFINED AMDGPU_TARGETS AND NOT "${AMDGPU_TARGETS}" STREQUAL "")
    set(_wavefire_hip_arches_default "${AMDGPU_TARGETS}")
  elseif(DEFINED GPU_TARGETS AND NOT "${GPU_TARGETS}" STREQUAL "")
    set(_wavefire_hip_arches_default "${GPU_TARGETS}")
  else()
    set(_wavefire_hip_arches_default "gfx1200;gfx1201")
  endif()
  set(WAVEFIRE_HIP_ARCHES "${_wavefire_hip_arches_default}" CACHE STRING "Target RDNA 4 architectures: gfx1200, gfx1201")
  unset(_wavefire_hip_arches_default)
else()
  set(WAVEFIRE_HIP_ARCHES "${WAVEFIRE_HIP_ARCHES}" CACHE STRING "Target RDNA 4 architectures: gfx1200, gfx1201")
endif()

foreach(_wavefire_hip_arch IN LISTS WAVEFIRE_HIP_ARCHES)
  if(NOT _wavefire_hip_arch MATCHES "^gfx120[01]($|:)")
    message(FATAL_ERROR "WAVEFIRE_HIP_ARCHES names '${_wavefire_hip_arch}': the kernels are written for gfx1200 and gfx1201 (RDNA 4)")
  endif()
endforeach()
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "${WAVEFIRE_HIP_ARCHES}" CACHE STRING "HIP architectures" FORCE)
endif()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
project(wavefire VERSION 0.7.3 LANGUAGES C CXX HIP)
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
include(cmake/target_arch.cmake)
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/wavefire_version.h
     CONTENT "#define WAVEFIRE_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  # Host C++ compilers on non-PIE-by-default distros emit non-PIC objects that fail to link
  # under ROCm's PIE-default clang++/lld HIP executable linker (e.g. wavefire-device, libplatform.a).
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(WAVEFIRE_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and HIP sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
if(BUILD_TESTING)
  enable_testing()
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_wavefire_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(wavefire_cpu_test)
  _wavefire_labelled_test(cpu ${ARGN})
endfunction()
function(wavefire_gpu_test)
  _wavefire_labelled_test(gpu ${ARGN})
endfunction()

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
find_package(hip REQUIRED)
find_package(hipblaslt QUIET)
find_package(hipblas QUIET)
add_library(wavefire_hip_runtime INTERFACE)
# Locate the ROCm SDK root from hip-config.cmake or ROCM_DEVEL / CMAKE_HIP_COMPILER so Windows clang++ gets
# explicit --rocm-path / --rocm-device-lib-path and the clang_rt builtins library.
if(DEFINED ENV{ROCM_PATH} AND IS_DIRECTORY "$ENV{ROCM_PATH}")
  file(TO_CMAKE_PATH "$ENV{ROCM_PATH}" _wavefire_rocm_root)
elseif(DEFINED ENV{HIP_PATH} AND IS_DIRECTORY "$ENV{HIP_PATH}")
  file(TO_CMAKE_PATH "$ENV{HIP_PATH}" _wavefire_rocm_root)
elseif(DEFINED ENV{ROCM_DEVEL} AND IS_DIRECTORY "$ENV{ROCM_DEVEL}")
  file(TO_CMAKE_PATH "$ENV{ROCM_DEVEL}" _wavefire_rocm_root)
else()
  get_filename_component(_wavefire_hip_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
  if(EXISTS "${_wavefire_hip_bin}/../include/hip/hip_runtime.h")
    get_filename_component(_wavefire_rocm_root "${_wavefire_hip_bin}/.." ABSOLUTE)
  else()
    get_filename_component(_wavefire_rocm_root "${_wavefire_hip_bin}/../../.." ABSOLUTE)
  endif()
endif()
set(_gpu_include_directories "${CMAKE_CURRENT_SOURCE_DIR}/include/wavefire/gpu/hip_shim" "${_wavefire_rocm_root}/include")
find_path(_wavefire_hipcub_include hipcub/block/block_merge_sort.hpp HINTS "${_wavefire_rocm_root}/include")
if(_wavefire_hipcub_include AND NOT _wavefire_hipcub_include IN_LIST _gpu_include_directories)
  list(APPEND _gpu_include_directories "${_wavefire_hipcub_include}")
endif()
find_path(_wavefire_rocprim_include rocprim/rocprim.hpp HINTS "${_wavefire_rocm_root}/include" "${_wavefire_hipcub_include}")
if(_wavefire_rocprim_include AND NOT _wavefire_rocprim_include IN_LIST _gpu_include_directories)
  list(APPEND _gpu_include_directories "${_wavefire_rocprim_include}")
endif()
target_include_directories(wavefire_hip_runtime INTERFACE ${_gpu_include_directories})
if(WIN32)
  target_link_libraries(wavefire_hip_runtime INTERFACE "${_wavefire_rocm_root}/lib/amdhip64.lib")
  file(GLOB _wavefire_clang_rt
    "${_wavefire_rocm_root}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib"
    "${_wavefire_rocm_root}/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
  if(_wavefire_clang_rt)
    list(GET _wavefire_clang_rt 0 _wavefire_clang_rt_lib)
    target_link_libraries(wavefire_hip_runtime INTERFACE "${_wavefire_clang_rt_lib}")
    # Clang on Windows emits compiler-rt calls (e.g. __truncsfhf2/__extendhfsf2 for _Float16) in plain CXX targets too.
    link_libraries("${_wavefire_clang_rt_lib}")
  endif()
  if(IS_DIRECTORY "${_wavefire_rocm_root}/lib/llvm/amdgcn/bitcode")
    set(_wavefire_rocm_bitcode "${_wavefire_rocm_root}/lib/llvm/amdgcn/bitcode")
  elseif(IS_DIRECTORY "${_wavefire_rocm_root}/amdgcn/bitcode")
    set(_wavefire_rocm_bitcode "${_wavefire_rocm_root}/amdgcn/bitcode")
  else()
    set(_wavefire_rocm_bitcode "${_wavefire_rocm_root}/lib/llvm/amdgcn/bitcode")
  endif()
  add_compile_options(
    $<$<COMPILE_LANGUAGE:HIP>:--rocm-path=${_wavefire_rocm_root}>
    $<$<COMPILE_LANGUAGE:HIP>:--rocm-device-lib-path=${_wavefire_rocm_bitcode}>)
  if(IS_DIRECTORY "${_wavefire_rocm_root}/bin")
    file(GLOB _wavefire_amdhip_dll "${_wavefire_rocm_root}/bin/amdhip64*.dll")
    set(WAVEFIRE_ROCM_RUNTIME_DLLS ${_wavefire_amdhip_dll})
  endif()
else()
  target_link_libraries(wavefire_hip_runtime INTERFACE hip::host)
endif()
# Ensure HIP Release builds always pass -O3 -DNDEBUG even when the toolchain omits CMAKE_HIP_FLAGS_RELEASE.
add_compile_options(
  $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-O3>
  $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-DNDEBUG>)
set(_gpu_runtime_target wavefire_hip_runtime)
set(_gpu_blas_target "")
if(TARGET roc::hipblaslt)
  list(APPEND _gpu_blas_target roc::hipblaslt)
endif()
if(TARGET roc::hipblas)
  list(APPEND _gpu_blas_target roc::hipblas)
endif()
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
endif()
function(wavefire_mark_hip_sources)
  set_source_files_properties(${ARGN} PROPERTIES LANGUAGE HIP)
endfunction()
message(STATUS "wavefire: HIP arch ${CMAKE_HIP_ARCHITECTURES} (ROCm root: ${_wavefire_rocm_root})")

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)

# WAVEFIRE_MODELS: which models this build contains (required).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/engine_flags.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; `link.exe` merges the file into the RT_MANIFEST resource it already writes, so there is no mt.exe step
# and no external .manifest beside the exe. Nothing changes on Linux, where a path is bytes.
set(_wavefire_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/wavefire.exe.manifest)
function(wavefire_embed_manifest target)
  if(MSVC)
    target_link_options(${target} PRIVATE "/MANIFEST:EMBED" "/MANIFESTINPUT:${_wavefire_manifest}")
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_wavefire_manifest})
  elseif(WIN32)
    find_program(_wavefire_mt_exe NAMES mt.exe)
    if(_wavefire_mt_exe)
      target_link_options(${target} PRIVATE "-Wl,/MANIFEST:EMBED" "-Wl,/MANIFESTINPUT:${_wavefire_manifest}")
      set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_wavefire_manifest})
    else()
      # lld-link needs mt.exe to merge /MANIFESTINPUT; emit no embedded manifest and stage a side-by-side .manifest.
      # Put -Wl,/MANIFEST:NO in link libraries so it follows CMake's built-in -Xlinker /MANIFEST:EMBED flag.
      target_link_libraries(${target} PRIVATE "-Wl,/MANIFEST:NO")
      add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_wavefire_manifest}" "$<TARGET_FILE:${target}>.manifest"
        COMMENT "Staging UTF-8 manifest for ${target}")
    endif()
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
endif()

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(cublas_library INTERFACE)
target_include_directories(cublas_library INTERFACE ${_gpu_include_directories})
target_link_libraries(cublas_library INTERFACE ${_gpu_blas_target})

add_library(session_core STATIC src/core/head_draws.cpp)
target_include_directories(session_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(session_core PUBLIC core ${_gpu_runtime_target})

add_library(model STATIC src/model/registry.cpp src/model/flag_table.cpp src/model/rope_flags.cpp src/model/kv_formats.cpp src/model/memory_plan.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE WAVEFIRE_KNOWN_MODELS="${_wavefire_known}" WAVEFIRE_BUILT_MODELS="${_wavefire_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC core artifact warnings)

if(WAVEFIRE_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/load/dense_i8.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/session.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/serve.cpp
  src/models/qwen4exp/serve/solo.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/engine_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
if(BUILD_TESTING)
  # a peer's deal: the experts the main card lacks, then copies of its coldest in the room left (CPU only)
  add_executable(qwen4exp_peer_deal_test tests/models/qwen4exp/load/peer_deal_test.cpp src/model/multi_gpu.cpp
                 src/model/peer_hooks.cpp src/model/split_hooks.cpp)
  target_include_directories(qwen4exp_peer_deal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_peer_deal_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_peer_deal_test COMMAND qwen4exp_peer_deal_test)
  add_executable(qwen4exp_tier_rank_test tests/models/qwen4exp/serve/tier_rank_test.cpp)
  target_include_directories(qwen4exp_tier_rank_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_tier_rank_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_tier_rank_test COMMAND qwen4exp_tier_rank_test)
  add_executable(qwen4exp_verify_table_puts_test tests/models/qwen4exp/verify_table_puts_test.cpp)
  target_include_directories(qwen4exp_verify_table_puts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_verify_table_puts_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_verify_table_puts_test COMMAND qwen4exp_verify_table_puts_test)
  add_executable(qwen4exp_slot_read_test tests/models/qwen4exp/serve/slot_read_test.cpp)
  target_include_directories(qwen4exp_slot_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_slot_read_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_slot_read_test COMMAND qwen4exp_slot_read_test)
  # the reading_ claim protocol: a read's claim gates the serving round's reclaim of the kept buffers (host only)
  add_executable(qwen4exp_reading_claims_test tests/models/qwen4exp/serve/reading_claims_test.cpp)
  target_include_directories(qwen4exp_reading_claims_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_reading_claims_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_reading_claims_test COMMAND qwen4exp_reading_claims_test)
  # the drafter's last-layer tap is the model's end, not a prompt split's stage end (#2082; host only)
  add_executable(qwen4exp_prefill_tap_slot_test tests/models/qwen4exp/prefill/prefill_tap_slot_test.cpp)
  target_include_directories(qwen4exp_prefill_tap_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_prefill_tap_slot_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_prefill_tap_slot_test COMMAND qwen4exp_prefill_tap_slot_test)
  # the elastic KV line's text: the one-card line, then a part per later card (host only)
  add_executable(qwen4exp_kv_line_test tests/models/qwen4exp/serve/kv_line_test.cpp)
  target_include_directories(qwen4exp_kv_line_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_kv_line_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_kv_line_test COMMAND qwen4exp_kv_line_test)
  # which --kv formats run with batch slots, and the refusal for the rest (host only)
  add_executable(qwen4exp_kv_batch_test tests/models/qwen4exp/cli/kv_batch_test.cpp)
  target_include_directories(qwen4exp_kv_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_kv_batch_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_kv_batch_test COMMAND qwen4exp_kv_batch_test)
  # a control vector whose tensor runs past its file is refused (host only; the upload is replaced)
  add_executable(qwen4exp_control_vectors_test tests/models/qwen4exp/cli/control_vectors_test.cpp
                 src/models/qwen4exp/cli/control_vectors.cpp)
  target_include_directories(qwen4exp_control_vectors_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(qwen4exp_control_vectors_test PRIVATE artifact warnings)
  wavefire_cpu_test(NAME qwen4exp_control_vectors_test COMMAND qwen4exp_control_vectors_test)
  # auto-sized batch window row bounds (full-resident vs partial-resident cards, host only)
  add_executable(qwen4exp_window_rows_test tests/models/qwen4exp/load/window_rows_test.cpp)
  target_include_directories(qwen4exp_window_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_window_rows_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_window_rows_test COMMAND qwen4exp_window_rows_test)
  # layer-split post-cache VRAM budget, slot clamping, min borrowable cache and prompt OOM advice (host only)
  add_executable(qwen4exp_split_budget_test tests/models/qwen4exp/load/split_budget_test.cpp)
  target_include_directories(qwen4exp_split_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_split_budget_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_split_budget_test COMMAND qwen4exp_split_budget_test)
  # the geometry a pack's metadata states: the two shapes, the refusals and the knobs (host only)
  add_executable(qwen4exp_meta_test tests/models/qwen4exp/meta_test.cpp)
  target_include_directories(qwen4exp_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_meta_test PRIVATE artifact warnings)
  wavefire_cpu_test(NAME qwen4exp_meta_test COMMAND qwen4exp_meta_test)

  # which card holds each int8 projection (meta.dense_i8) and where in its block (host only)
  add_executable(qwen4exp_dense_i8_test tests/models/qwen4exp/dense_i8_test.cpp)
  target_include_directories(qwen4exp_dense_i8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dense_i8_test PRIVATE model_file artifact warnings)
  wavefire_cpu_test(NAME qwen4exp_dense_i8_test COMMAND qwen4exp_dense_i8_test)
  # what the DFlash 2 loader accepts from a pack: tensor spans and the shapes it rounds (host only)
  add_executable(qwen4exp_dflash2_checks_test tests/models/qwen4exp/dflash2_checks_test.cpp)
  target_include_directories(qwen4exp_dflash2_checks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dflash2_checks_test PRIVATE model_file artifact warnings)
  wavefire_cpu_test(NAME qwen4exp_dflash2_checks_test COMMAND qwen4exp_dflash2_checks_test)
  # the host bytes a server locks after the expert cache is sized: the experts' RAM copy and the checkpoint pool (host only)
  add_executable(qwen4exp_pin_plan_test tests/models/qwen4exp/pin_plan_test.cpp)
  target_include_directories(qwen4exp_pin_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_pin_plan_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_pin_plan_test COMMAND qwen4exp_pin_plan_test)
  # what the draft layer's load() allocates from VRAM: the dense section plus the routed experts' blobs (host only)
  add_executable(mtp_plan_bytes_test tests/models/qwen4exp/mtp_plan_bytes_test.cpp)
  target_include_directories(mtp_plan_bytes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_plan_bytes_test PRIVATE model_qwen4exp warnings)
  wavefire_cpu_test(NAME mtp_plan_bytes_test COMMAND mtp_plan_bytes_test)
  # the draft pages a slot copy takes from a sequence that ran on past its end (host only)
  add_executable(mtp_store_span_test tests/models/qwen4exp/mtp_store_span_test.cpp)
  target_include_directories(mtp_store_span_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_store_span_test PRIVATE model_qwen4exp warnings)
  wavefire_cpu_test(NAME mtp_store_span_test COMMAND mtp_store_span_test)
# per-phase sampling (thinking temperature until the closing token), host only
  add_executable(qwen4exp_phase_sampler_test tests/models/qwen4exp/phase_sampler_test.cpp)
  target_include_directories(qwen4exp_phase_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_phase_sampler_test PRIVATE warnings)
  wavefire_cpu_test(NAME qwen4exp_phase_sampler_test COMMAND qwen4exp_phase_sampler_test)

endif()
endif()

if(WAVEFIRE_MODEL_MUSEGLIMMER)
  include(src/models/museglimmer/museglimmer.cmake)
endif()

# The composition root links the built models and sees their ids (WAVEFIRE_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session)   # registry_table.cpp registers with the model registry
foreach(_m IN LISTS WAVEFIRE_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC WAVEFIRE_MODEL_${_up}=1)
endforeach()

add_executable(wavefire-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(wavefire-gguf PRIVATE artifact models)
wavefire_embed_manifest(wavefire-gguf)

add_executable(wavefire-dequant src/artifact/dequant.cpp)
target_link_libraries(wavefire-dequant PRIVATE artifact)
wavefire_embed_manifest(wavefire-dequant)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(wavefire-dequant PRIVATE DEQUANT_SELFTEST)
if(BUILD_TESTING)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  wavefire_embed_manifest(gguf_reader_test)
  wavefire_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_include_directories(gguf_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(gguf_split_test PRIVATE artifact model)
  wavefire_embed_manifest(gguf_split_test)
  wavefire_cpu_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the adapter registry: lookup by architecture, geometry from metadata, the DeepSeek skeleton (synthetic)
  add_executable(adapter_registry_test tests/model/adapter_registry_test.cpp)
  target_include_directories(adapter_registry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(adapter_registry_test PRIVATE model)
  wavefire_embed_manifest(adapter_registry_test)
  wavefire_cpu_test(NAME adapter_registry_test COMMAND adapter_registry_test)
  # the batch check on a fake session: sound, a late commit, and a late commit only the control pass sees (CPU)
  add_executable(batch_check_test tests/model/batch_check_test.cpp)
  target_include_directories(batch_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(batch_check_test PRIVATE model)
  wavefire_embed_manifest(batch_check_test)
  wavefire_cpu_test(NAME batch_check_test COMMAND batch_check_test)
  # several sessions' windows as one window of segments, and the composition graphs' eviction (header-only, CPU)
  add_executable(batch_window_test tests/model/batch_window_test.cpp)
  target_include_directories(batch_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(batch_window_test PRIVATE warnings)
  wavefire_cpu_test(NAME batch_window_test COMMAND batch_window_test)
  # the split of a layer's RAM experts between the cards (no GPU)
  add_executable(peer_take_test tests/prefill/peer_take_test.cpp)
  target_include_directories(peer_take_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_embed_manifest(peer_take_test)
  wavefire_cpu_test(NAME peer_take_test COMMAND peer_take_test)
  # the layer's share rates from two cards' rates and the geometry (no GPU)
  add_executable(share_rates_test tests/prefill/share_rates_test.cpp)
  target_include_directories(share_rates_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_embed_manifest(share_rates_test)
  wavefire_cpu_test(NAME share_rates_test COMMAND share_rates_test)
  # the two-pass QSA scorer's bound and cut-off rule (no GPU)
  add_executable(qsa_two_pass_test tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_embed_manifest(qsa_two_pass_test)
  wavefire_cpu_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # shared code must not include a model; models must not include each other
  # a check of the tree's text, in bash and python3: Linux's run covers it for every platform
  if(NOT WIN32)
    add_test(NAME model_layering COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_model_layering.sh)
    set_property(TEST model_layering APPEND PROPERTY LABELS cpu)
    # no load before a programmatic dependent's grid dependency wait reads more than the audited data: the shared
    # and Qwen4 kernels' SASS against tools/pdl_order.allow (no GPU)
  endif()
  # the logit_bias protocol key: what parses and what is refused (host only)
  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_cpu_test(NAME logit_bias_test COMMAND logit_bias_test)
  # every model that batches sizes its batch windows from --max-running through core::batch_window_rows (host only)
  add_executable(batch_rows_test tests/model/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${_gpu_include_directories})
  target_link_libraries(batch_rows_test PRIVATE warnings)
  wavefire_cpu_test(NAME batch_rows_test COMMAND batch_rows_test)
endif()

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(WAVEFIRE_MODEL_QWEN4EXP)
add_executable(wavefire-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(wavefire-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
wavefire_mark_hip_sources(src/core/device.cu src/core/pinned.cu src/core/region_copy.cu)
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The runtime is PUBLIC because graph.cpp is a host translation unit that calls cudaGraphLaunch and cudaEventQuery.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(wavefire-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(wavefire-device PRIVATE core)
wavefire_ship_to_bin(wavefire-device)   # wavefire-bench measures host-to-device speed through it; an unpacked release needs it beside the bench
if(WIN32 AND WAVEFIRE_ROCM_RUNTIME_DLLS)
  foreach(_dll IN LISTS WAVEFIRE_ROCM_RUNTIME_DLLS)
    add_custom_command(TARGET wavefire-device POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:wavefire-device>")
  endforeach()
endif()

if(WAVEFIRE_MODEL_QWEN4EXP)
add_executable(wavefire-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(wavefire-load PRIVATE core kernels)
wavefire_embed_manifest(wavefire-load)
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
set(_wavefire_kernel_cu_srcs
                        src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/native_mmvq_mx.cu
                        src/kernels/cuda/q6k_vhead.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/exl3_kernels.cu)
wavefire_mark_hip_sources(${_wavefire_kernel_cu_srcs})
add_library(kernels STATIC ${_wavefire_kernel_cu_srcs} src/ngram/ple_reader.cpp)
# the dense stack's decode-window experts on tensor cores
set(_wavefire_kernels_tile_cu_srcs src/kernels/cuda/moe_tile.cu src/kernels/cuda/head_topk.cu src/kernels/cuda/q8_mma.cu)
wavefire_mark_hip_sources(${_wavefire_kernels_tile_cu_srcs})
add_library(kernels_tile STATIC ${_wavefire_kernels_tile_cu_srcs})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/conversation_store.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
if(WAVEFIRE_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BUILD_TESTING)

  add_executable(peer_reassign_test tests/core/peer_reassign_test.cpp)
  target_link_libraries(peer_reassign_test PRIVATE tiers)
  wavefire_embed_manifest(peer_reassign_test)
  wavefire_gpu_test(NAME peer_reassign_test COMMAND peer_reassign_test)
  set_tests_properties(peer_reassign_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  wavefire_embed_manifest(host_registration_test)
  wavefire_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(BUILD_TESTING)
  # core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/resident_pack_room_test.cpp)
  target_link_libraries(core_header_tests PRIVATE platform)
  wavefire_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  wavefire_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  wavefire_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  wavefire_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# `wavefire` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/batch_round.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

add_executable(wavefire src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
wavefire_ship_to_bin(wavefire)
# the executable links cuBLAS, whose runtime DLL the hosted Windows runner lacks (only the development files are installed),
# so it cannot start there; the Linux run covers the flag for every platform
if(BUILD_TESTING AND NOT WIN32)
  string(REPLACE "." "\\." _version_regex "${PROJECT_VERSION}")
  add_executable(flag_rules_test src/program/cli/flag_rules_test.cpp)
  target_include_directories(flag_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_cpu_test(NAME flag_rules_test COMMAND flag_rules_test)
  add_executable(vram_reserve_test tests/models/vram_reserve_test.cpp)
  target_include_directories(vram_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  wavefire_cpu_test(NAME vram_reserve_test COMMAND vram_reserve_test ${CMAKE_CURRENT_SOURCE_DIR}/docs/configuration/index.md)
  wavefire_cpu_test(NAME version_flag_test COMMAND wavefire --version)
  set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}\r?\n$")
  # the server asks the binary for its flags; the list is one flag a line, with its own name among them
  wavefire_cpu_test(NAME list_flags_test COMMAND wavefire --list-flags)
  set_tests_properties(list_flags_test PROPERTIES PASS_REGULAR_EXPRESSION "(^|\n)--list-flags\r?\n")
endif()
target_include_directories(wavefire PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(wavefire PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
wavefire_embed_manifest(wavefire)
# `wavefire serve` runs the Python server from the directory above bin/; the engine reads its expert profiles from data/profiles

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/wavefire_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, used by wavefire-bench
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform model_file kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
target_link_libraries(engine_session PUBLIC ${_gpu_runtime_target})
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
            src/program/grammar/schema.cpp src/program/grammar/schema_tools.cpp src/program/grammar/schema_tool_params.cpp
            src/program/grammar/schema_free_text.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
            src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_charset.cpp
            src/program/grammar/schema_convert_visit.cpp
            src/program/grammar/guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
if(BUILD_TESTING)
  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
                 src/program/tokenizer/pretok_qwen35.cpp
                 src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE warnings)
  wavefire_embed_manifest(tokenizer_test)
  if(WAVEFIRE_BUILD_BENCH)
    add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
    target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
    wavefire_embed_manifest(tokenizer_bench)
  endif()
  wavefire_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
  set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)
endif()
# wavefire-bench starts the engine, so it waits for it (add_dependencies below). Its sources are
# an object library, which does not wait: on a clean build they compile beside the engine's, not after its link.
add_library(wavefire_bench_objects OBJECT src/program/bench_main.cpp src/program/quality_suite.cpp)
add_executable(wavefire-bench)
target_link_libraries(wavefire-bench PRIVATE wavefire_bench_objects)
wavefire_ship_to_bin(wavefire-bench)
# the image encoder sidecar, bin/wavefire-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(WAVEFIRE_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
if(BUILD_TESTING)
  # the host half of the vision library needs no GPU: the decode guard is checked here
  add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
  target_link_libraries(vision_preprocess_test PRIVATE vision_core)
  wavefire_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
  # the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
  add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
  target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
  wavefire_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
  # the CPU vision encoder GEMM (bf16 and fp32 weights): bit-exact 8-lane reference, edge shapes, and invariants
  add_executable(vision_gemm_cpu_test tests/vision/gemm_cpu_test.cpp)
  target_include_directories(vision_gemm_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_gemm_cpu_test PRIVATE vision_core warnings)
  wavefire_cpu_test(NAME vision_gemm_cpu_test COMMAND vision_gemm_cpu_test)
  # FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
  add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
  target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
  wavefire_embed_manifest(ffmpeg_load_test)
  wavefire_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
  # video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
  # where this machine has FFmpeg
  add_executable(video_test tests/vision/video_test.cpp)
  target_link_libraries(video_test PRIVATE vision_core warnings)
  wavefire_embed_manifest(video_test)
  wavefire_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
  # the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
  find_path(WAVEFIRE_FFMPEG_HEADERS libavformat/avformat.h)
  if(WAVEFIRE_FFMPEG_HEADERS)
    add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
    target_include_directories(ffmpeg_abi_test PRIVATE include ${WAVEFIRE_FFMPEG_HEADERS})
    wavefire_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
    set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
add_dependencies(wavefire-bench wavefire wavefire-device)
add_dependencies(wavefire_bench_objects git_stamp)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_include_directories(wavefire_bench_objects PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(wavefire_bench_objects PUBLIC engine_session platform warnings ${CMAKE_DL_LIBS})
target_link_libraries(wavefire_bench_objects PUBLIC ${_gpu_runtime_target})
wavefire_embed_manifest(wavefire-bench)
target_compile_definitions(wavefire_bench_objects PRIVATE
  WAVEFIRE_BENCH_ENGINE="$<TARGET_FILE:wavefire>"
  WAVEFIRE_BENCH_DEVICE="$<TARGET_FILE:wavefire-device>"
  WAVEFIRE_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  WAVEFIRE_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  WAVEFIRE_BENCH_BUILD_TYPE="$<CONFIG>")

if(BUILD_TESTING)
find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DWAVEFIRE_STDIN_STOP_MODEL=<pack>, with python3)
if(WAVEFIRE_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                          ${WAVEFIRE_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# a conversation's next turn after a sleep gives the tokens it gave before it, its state held by the driver's process
# checkpoint meanwhile (runs the real engine on a model pack: -DWAVEFIRE_SLEEP_WAKE_MODEL=<pack>, with python3; on a
# card that holds only a part of the experts, -DWAVEFIRE_SLEEP_WAKE_ARGS="--expert-cache;N;--adapt-swaps;0")
if(WAVEFIRE_SLEEP_WAKE_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME sleep_wake_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sleep_wake_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_SLEEP_WAKE_MODEL} ${WAVEFIRE_SLEEP_WAKE_ARGS})
  set_tests_properties(sleep_wake_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DWAVEFIRE_GRAMMAR_MODEL=<pack>, with python3)
if(WAVEFIRE_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_GRAMMAR_MODEL} ${WAVEFIRE_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DWAVEFIRE_GRAMMAR_MODEL, with python3; -DWAVEFIRE_GRAMMAR_BATCH_ARGS=<server args>)
if(WAVEFIRE_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_GRAMMAR_MODEL} ${WAVEFIRE_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DWAVEFIRE_BATCH_IDENTITY_MODEL=/path/to/model.basalt and optional -DWAVEFIRE_BATCH_IDENTITY_ARGS=...)
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a conversation restored into a slot that served another continues as it did in place (same model variable as above;
# its args may hold a layer split's --gpu and --gpu-mode)
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME conversation_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/conversation_restore_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(conversation_restore_test PROPERTIES TIMEOUT 600)
endif()

# images on a layer split: the in-engine encoder lends the main card's expert-cache slots and gives them back, and the
# picture's rows go through the split prompt path (two cards; a pack with --vision dynamic, e.g. Qwen4-35B-A3B)
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME split_vision_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/split_vision_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} -- ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(split_vision_test PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(WAVEFIRE_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  wavefire_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:wavefire> ${WAVEFIRE_BATCH_IDENTITY_MODEL} ${WAVEFIRE_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()

# writing a community run file under docs/community/runs: formatting cases, and a byte comparison with
# tools/check_benchmarks.py (python3)
add_executable(community_row_test tests/program/community_row_test.cpp)
target_link_libraries(community_row_test PRIVATE engine_session platform warnings)
target_include_directories(community_row_test PRIVATE ${CMAKE_BINARY_DIR}/generated)
wavefire_embed_manifest(community_row_test)
wavefire_cpu_test(NAME community_row_test COMMAND community_row_test)
set_tests_properties(community_row_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
  if(WAVEFIRE_MODEL_QWEN4EXP AND TARGET wavefire)
  wavefire_gpu_test(NAME generate_prompt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                          --engine $<TARGET_FILE:wavefire>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen3.8-FN-NVFP4.basalt)
  set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  wavefire_cpu_test(NAME community_row_fix_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/community_row_fix_test.py
                          $<TARGET_FILE:community_row_test> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(community_row_fix_test PROPERTIES TIMEOUT 60)
  # a name a program test imports from a sibling module exists: the model-gated tests import only at run time
  wavefire_cpu_test(NAME program_import_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/program_import_test.py)
  set_tests_properties(program_import_test PROPERTIES TIMEOUT 60)
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  wavefire_embed_manifest(protocol_test)
  wavefire_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
  # the flag tests start the executable, which cannot start on the hosted Windows runner (no cuBLAS runtime DLL,
  # as for version_flag_test); the Linux run covers the flags for every platform
  if(NOT WIN32)
    # --gap-warnings: its value is consumed and checked while parsing, with no model and no GPU
    wavefire_cpu_test(NAME gap_warnings_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gap_warnings_flag_test.py
                            $<TARGET_FILE:wavefire>)
    set_tests_properties(gap_warnings_flag_test PROPERTIES TIMEOUT 60)
    # --trace-ring: the bare flag means 10 s, a bad value is refused while parsing, with no model and no GPU
    wavefire_cpu_test(NAME trace_ring_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/trace_ring_flag_test.py
                            $<TARGET_FILE:wavefire>)
    set_tests_properties(trace_ring_flag_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DWAVEFIRE_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(WAVEFIRE_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  wavefire_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${WAVEFIRE_TOKENIZER_DIR} ${WAVEFIRE_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  if(WIN32)
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                python)
  else()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                /usr/bin/python3
                                python3)
  endif()
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  wavefire_cpu_test(NAME iq_parity_fixtures
           COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                   --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  # exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
  set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
  # the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
  wavefire_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(convert_tests PROPERTIES TIMEOUT 300)
  # the v1 -> v2 file migration on a tiny file
  wavefire_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "wavefire tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
                 "they need python3 with numpy and gguf-py")
endif()

# working-set lock of a host region (CPU only).
add_executable(platform_memory_test tests/platform/memory_test.cpp)
target_link_libraries(platform_memory_test PRIVATE core ${_gpu_runtime_target})
wavefire_embed_manifest(platform_memory_test)
wavefire_cpu_test(NAME platform_memory_test COMMAND platform_memory_test)
# an integrated GPU's free memory from the host's available memory (CPU only).
add_executable(gpu_mem_info_test tests/core/gpu_mem_info_test.cpp)
target_link_libraries(gpu_mem_info_test PRIVATE core ${_gpu_runtime_target})
wavefire_cpu_test(NAME gpu_mem_info_test COMMAND gpu_mem_info_test)

# A path carried as UTF-8 reaching the OS intact: the seam in both directions, and a path past 260 chars
# (longPathAware). The program also runs itself as a child with a non-ASCII name as one argument, which is how a
# pack path typed by a user arrives; on Windows argv is decoded with the process code page, so that case only
# passes because this executable carries the application manifest.
add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
target_link_libraries(path_utf8_test PRIVATE platform)
wavefire_embed_manifest(path_utf8_test)
wavefire_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
set_tests_properties(path_utf8_test PROPERTIES TIMEOUT 60)

# platform::MappedFile, file_size and pread_all on a scratch file (CPU only).
add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
target_link_libraries(mapped_file_test PRIVATE platform)
wavefire_embed_manifest(mapped_file_test)
wavefire_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
set_tests_properties(mapped_file_test PROPERTIES TIMEOUT 60)
if(NOT WIN32)
  add_executable(mapped_file_large_test tests/platform/mapped_file_large_test.cpp)
  target_link_libraries(mapped_file_large_test PRIVATE platform)
  wavefire_cpu_test(NAME mapped_file_large_test COMMAND mapped_file_large_test)
  set_tests_properties(mapped_file_large_test PROPERTIES TIMEOUT 60)
endif()

# the platform seams below the engine: thread placement and topology, the compiler helpers, large host regions, the
# piped child, the system questions, the dynamic loader and the file writes and directory calls (CPU only, both platforms).
foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test)
  add_executable(platform_${_t} tests/platform/${_t}.cpp)
  target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
  target_include_directories(platform_${_t} PRIVATE include)
  wavefire_embed_manifest(platform_${_t})
  wavefire_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
  set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
endforeach()

if(Python3_Interpreter_FOUND)
  wavefire_cpu_test(NAME platform_exec_interrupt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/platform/exec_interrupt_test.py
                          $<TARGET_FILE:platform_process_pipe_test>)
  set_tests_properties(platform_exec_interrupt_test PROPERTIES TIMEOUT 30)
endif()

# the engine's load lines condensed for wavefire-bench: lines, throttling, terminal mode (CPU only)
add_executable(load_summary_test tests/program/load_summary_test.cpp)
target_link_libraries(load_summary_test PRIVATE engine_session warnings)
wavefire_embed_manifest(load_summary_test)
wavefire_cpu_test(NAME load_summary_test COMMAND load_summary_test)
set_tests_properties(load_summary_test PROPERTIES TIMEOUT 60)

# the engine as a child process: an error line in a healthy start does not fail it, an exit before READY does (CPU only)
add_executable(engine_session_test tests/program/engine_session_test.cpp)
target_link_libraries(engine_session_test PRIVATE engine_session warnings)
wavefire_embed_manifest(engine_session_test)
wavefire_cpu_test(NAME engine_session_test COMMAND engine_session_test)
set_tests_properties(engine_session_test PROPERTIES TIMEOUT 60)

# the engine log helper: the line each level renders (CPU only)
add_executable(log_test tests/core/log_test.cpp)
target_include_directories(log_test PRIVATE include)
target_link_libraries(log_test PRIVATE warnings)
wavefire_embed_manifest(log_test)
wavefire_cpu_test(NAME log_test COMMAND log_test)
set_tests_properties(log_test PROPERTIES TIMEOUT 60)
# the expert tiers' admission and placement rules on synthetic id streams (no GPU)
add_executable(tier_policy_test tests/core/tier_policy_test.cpp)
target_include_directories(tier_policy_test PRIVATE include)
wavefire_embed_manifest(tier_policy_test)
wavefire_cpu_test(NAME tier_policy_test COMMAND tier_policy_test)
add_executable(exact_slots_test tests/core/exact_slots_test.cpp)
target_include_directories(exact_slots_test PRIVATE include)
target_link_libraries(exact_slots_test PRIVATE warnings)
wavefire_embed_manifest(exact_slots_test)
wavefire_cpu_test(NAME exact_slots_test COMMAND exact_slots_test)
set_tests_properties(exact_slots_test PROPERTIES TIMEOUT 60)
# the per-lane SPSC trace rings: order, drop-newest, wrap, a producer thread against the draining main thread (CPU only)
add_executable(trace_ring_test tests/core/trace_ring_test.cpp)
target_include_directories(trace_ring_test PRIVATE include)
target_link_libraries(trace_ring_test PRIVATE warnings Threads::Threads)
wavefire_cpu_test(NAME trace_ring_test COMMAND trace_ring_test)
set_tests_properties(trace_ring_test PROPERTIES TIMEOUT 120)
# the last-look hook of core/progress.hpp: once per process, a null hook does nothing, racing exits (CPU only)
add_executable(last_look_test tests/core/last_look_test.cpp)
target_include_directories(last_look_test PRIVATE include)
target_link_libraries(last_look_test PRIVATE platform warnings Threads::Threads)
wavefire_cpu_test(NAME last_look_test COMMAND last_look_test)
set_tests_properties(last_look_test PROPERTIES TIMEOUT 60)
# the shared window timers: owner vs side totals, Owner nesting, a Timer's span, the ms conversion (CPU only)
add_executable(window_clock_test tests/core/window_clock_test.cpp)
target_include_directories(window_clock_test PRIVATE include)
target_link_libraries(window_clock_test PRIVATE warnings Threads::Threads)
wavefire_cpu_test(NAME window_clock_test COMMAND window_clock_test)
set_tests_properties(window_clock_test PROPERTIES TIMEOUT 60)
# the flight recorder: chrome_json's exact text and a Recorder end to end - dump, window, pruning (CPU only)
add_executable(trace_recorder_test tests/core/trace_recorder_test.cpp)
target_include_directories(trace_recorder_test PRIVATE include)
target_link_libraries(trace_recorder_test PRIVATE trace_recorder warnings Threads::Threads)
target_compile_definitions(trace_recorder_test PRIVATE WAVEFIRE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
wavefire_cpu_test(NAME trace_recorder_test COMMAND trace_recorder_test)
set_tests_properties(trace_recorder_test PROPERTIES TIMEOUT 120)
# the TRACE command's reply line: trace_reply.hpp's pure state machine (CPU only)
add_executable(trace_reply_test tests/program/trace_reply_test.cpp)
target_include_directories(trace_reply_test PRIVATE src/program/serve include)
target_link_libraries(trace_reply_test PRIVATE warnings)
wavefire_cpu_test(NAME trace_reply_test COMMAND trace_reply_test)
set_tests_properties(trace_reply_test PROPERTIES TIMEOUT 60)
# how far a request's KV may take the expert cache down: admission.hpp (CPU only)
add_executable(admission_floor_test tests/program/admission_floor_test.cpp)
target_include_directories(admission_floor_test PRIVATE src/models/qwen4exp/serve)
target_link_libraries(admission_floor_test PRIVATE warnings)
wavefire_cpu_test(NAME admission_floor_test COMMAND admission_floor_test)
set_tests_properties(admission_floor_test PROPERTIES TIMEOUT 60)
# the order of a SLEEP's and a WAKE's steps: sleep_order.hpp over recording steps (CPU only)
add_executable(sleep_order_test tests/program/sleep_order_test.cpp)
target_include_directories(sleep_order_test PRIVATE src/program/serve include)
target_link_libraries(sleep_order_test PRIVATE warnings)
wavefire_cpu_test(NAME sleep_order_test COMMAND sleep_order_test)
set_tests_properties(sleep_order_test PROPERTIES TIMEOUT 60)

# the gpu setting: parsing, the card choice and the roles, over fake card tables (CPU only)
add_executable(gpu_select_test tests/program/gpu_select_test.cpp)
target_link_libraries(gpu_select_test PRIVATE engine_session warnings)
wavefire_embed_manifest(gpu_select_test)
wavefire_cpu_test(NAME gpu_select_test COMMAND gpu_select_test)
set_tests_properties(gpu_select_test PROPERTIES TIMEOUT 60)
add_executable(ppl_gate_test tests/program/ppl_gate_test.cpp)
target_link_libraries(ppl_gate_test PRIVATE engine_session warnings)
wavefire_embed_manifest(ppl_gate_test)
wavefire_cpu_test(NAME ppl_gate_test COMMAND ppl_gate_test)
set_tests_properties(ppl_gate_test PROPERTIES TIMEOUT 60)

# quality suite safetensors reader, Wavefire row parser, KLD / top-1 / PPL / bootstrap math (CPU only)
add_executable(quality_suite_test tests/program/quality_suite_test.cpp src/program/quality_suite.cpp)
target_include_directories(quality_suite_test PRIVATE src/program include)
target_link_libraries(quality_suite_test PRIVATE platform warnings)
wavefire_embed_manifest(quality_suite_test)
wavefire_cpu_test(NAME quality_suite_test COMMAND quality_suite_test)
set_tests_properties(quality_suite_test PROPERTIES TIMEOUT 60)
add_executable(multi_gpu_test tests/model/multi_gpu_test.cpp src/model/multi_gpu.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_include_directories(multi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(multi_gpu_test PRIVATE warnings)
wavefire_cpu_test(NAME multi_gpu_test COMMAND multi_gpu_test)
set_tests_properties(multi_gpu_test PROPERTIES TIMEOUT 60)

add_executable(stage_tuner_test tests/model/stage_tuner_test.cpp src/model/stage_tuner.cpp)
target_include_directories(stage_tuner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stage_tuner_test PRIVATE warnings)
wavefire_cpu_test(NAME stage_tuner_test COMMAND stage_tuner_test)
set_tests_properties(stage_tuner_test PROPERTIES TIMEOUT 60)
add_executable(gpu_check_test tests/model/gpu_check_test.cpp src/model/gpu_check.cpp)
target_include_directories(gpu_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gpu_check_test PRIVATE warnings)
wavefire_cpu_test(NAME gpu_check_test COMMAND gpu_check_test)
set_tests_properties(gpu_check_test PROPERTIES TIMEOUT 60)
add_executable(chunk_plan_test tests/prefill/chunk_plan_test.cpp)
target_include_directories(chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(chunk_plan_test PRIVATE warnings)
wavefire_cpu_test(NAME chunk_plan_test COMMAND chunk_plan_test)
set_tests_properties(chunk_plan_test PROPERTIES TIMEOUT 60)

# the start-up picks for settings left out: the rules and the printed line (CPU only)
add_executable(image_loan_test tests/program/image_loan_test.cpp)
target_link_libraries(image_loan_test PRIVATE engine_session warnings)
wavefire_embed_manifest(image_loan_test)
wavefire_cpu_test(NAME image_loan_test COMMAND image_loan_test)
set_tests_properties(image_loan_test PROPERTIES TIMEOUT 60)
if(WAVEFIRE_MODEL_QWEN4EXP)
# a prompt loan's table work: the re-lend split and the routed experts' trades, on a model of the cache (CPU only)
add_executable(loan_moves_test tests/program/loan_moves_test.cpp src/models/qwen4exp/serve/loan_moves.cpp)
target_include_directories(loan_moves_test PRIVATE include src/models/qwen4exp/serve)
target_link_libraries(loan_moves_test PRIVATE warnings)
wavefire_embed_manifest(loan_moves_test)
wavefire_cpu_test(NAME loan_moves_test COMMAND loan_moves_test)
set_tests_properties(loan_moves_test PROPERTIES TIMEOUT 60)
# the gate between a staged batch window and the KV moves (CPU only, header only)
add_executable(pipe_gate_test tests/program/pipe_gate_test.cpp)
target_include_directories(pipe_gate_test PRIVATE src/models/qwen4exp/serve)
target_link_libraries(pipe_gate_test PRIVATE warnings Threads::Threads)
wavefire_embed_manifest(pipe_gate_test)
wavefire_cpu_test(NAME pipe_gate_test COMMAND pipe_gate_test)
set_tests_properties(pipe_gate_test PROPERTIES TIMEOUT 60)
endif()
# the rows a verify window keeps when it ends the reply or not (CPU only)
add_executable(reply_rows_test tests/program/reply_rows_test.cpp)
target_include_directories(reply_rows_test PRIVATE src/program/serve)
target_link_libraries(reply_rows_test PRIVATE warnings)
wavefire_embed_manifest(reply_rows_test)
wavefire_cpu_test(NAME reply_rows_test COMMAND reply_rows_test)
set_tests_properties(reply_rows_test PROPERTIES TIMEOUT 60)
# the console's per-slot counts and the expert map's sample (CPU only)
add_executable(console_stats_test tests/program/console_stats_test.cpp)
target_include_directories(console_stats_test PRIVATE src/program/serve include)
target_link_libraries(console_stats_test PRIVATE warnings)
wavefire_embed_manifest(console_stats_test)
wavefire_cpu_test(NAME console_stats_test COMMAND console_stats_test)
set_tests_properties(console_stats_test PROPERTIES TIMEOUT 60)
# the decode-gap warning: cause picker, counters, limiter and XGAP line (CPU only)
add_executable(decode_gaps_test tests/program/decode_gaps_test.cpp)
target_include_directories(decode_gaps_test PRIVATE src/program/serve include)
target_link_libraries(decode_gaps_test PRIVATE warnings)
wavefire_embed_manifest(decode_gaps_test)
wavefire_cpu_test(NAME decode_gaps_test COMMAND decode_gaps_test)
set_tests_properties(decode_gaps_test PROPERTIES TIMEOUT 60)
# a sent pick's log probability and the row's likeliest tokens (CPU only)
add_executable(logprobs_test tests/program/logprobs_test.cpp)
target_include_directories(logprobs_test PRIVATE src/program/serve include)
target_link_libraries(logprobs_test PRIVATE warnings)
wavefire_embed_manifest(logprobs_test)
wavefire_cpu_test(NAME logprobs_test COMMAND logprobs_test)
set_tests_properties(logprobs_test PROPERTIES TIMEOUT 60)
# the lines the server reads from the engine: the conversation cache's figures and the context-overflow ERR
add_executable(protocol_lines_test tests/program/protocol_lines_test.cpp)
target_include_directories(protocol_lines_test PRIVATE include)
target_link_libraries(protocol_lines_test PRIVATE warnings)
wavefire_embed_manifest(protocol_lines_test)
wavefire_cpu_test(NAME protocol_lines_test COMMAND protocol_lines_test)
set_tests_properties(protocol_lines_test PROPERTIES TIMEOUT 60)
add_executable(auto_plan_test tests/program/auto_plan_test.cpp)
target_link_libraries(auto_plan_test PRIVATE engine_session warnings)
wavefire_embed_manifest(auto_plan_test)
wavefire_cpu_test(NAME auto_plan_test COMMAND auto_plan_test)
set_tests_properties(auto_plan_test PROPERTIES TIMEOUT 60)

# the grammar engine, guard, schema-to-grammar, and llama.cpp grammar tests (CPU only)
add_executable(grammar_tests
  tests/program/grammar_suite_main.cpp
  tests/program/grammar_test.cpp
  tests/program/grammar_lazy_test.cpp
  tests/program/grammar_guard_test.cpp
  tests/program/grammar_guard_forms_test.cpp
  tests/program/grammar_guard_drafts_test.cpp
  tests/program/grammar_guard_calls_test.cpp
  tests/program/grammar_guard_replies_test.cpp
  tests/program/grammar_schema_test.cpp
  tests/program/grammar_schema_forms_test.cpp
  tests/program/grammar_schema_pattern_test.cpp
  tests/program/grammar_llama_parser_test.cpp
  tests/program/grammar_llama_state_test.cpp
  tests/program/grammar_llama_accept_test.cpp
  tests/program/grammar_llama_accept_schema_test.cpp
  tests/program/grammar_llama_schema_test.cpp
  tests/program/grammar_llama_schema_cases_a.cpp
  tests/program/grammar_llama_schema_cases_b.cpp
  tests/program/grammar_llama_schema_cases_c.cpp)
target_include_directories(grammar_tests PRIVATE src/program/grammar)
target_compile_definitions(grammar_tests PRIVATE WAVEFIRE_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
target_link_libraries(grammar_tests PRIVATE grammar warnings)
wavefire_embed_manifest(grammar_tests)
wavefire_cpu_test(NAME grammar_tests COMMAND grammar_tests)
set_tests_properties(grammar_tests PROPERTIES TIMEOUT 300)
# The llama_schema cases check that unsupported patterns fall back to a string. Also check the diagnostic.
wavefire_cpu_test(NAME grammar_pattern_warning COMMAND grammar_tests --filter llama_schema)
set_tests_properties(grammar_pattern_warning PROPERTIES PASS_REGULAR_EXPRESSION "wavefire grammar: warning: unsupported JSON Schema pattern")

add_executable(script_guard_test tests/program/script_guard_test.cpp)
target_link_libraries(script_guard_test PRIVATE grammar warnings)
wavefire_embed_manifest(script_guard_test)
wavefire_cpu_test(NAME script_guard_test COMMAND script_guard_test)
set_tests_properties(script_guard_test PROPERTIES TIMEOUT 60)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
  target_link_libraries(pinned_shared_test PRIVATE core ${_gpu_runtime_target})
  wavefire_cpu_test(NAME pinned_shared_test COMMAND pinned_shared_test)
endif()

add_executable(loader_test tests/core/loader_test.cpp)
target_link_libraries(loader_test PRIVATE core ${_gpu_runtime_target})
wavefire_embed_manifest(loader_test)
wavefire_cpu_test(NAME loader_test COMMAND loader_test)
add_executable(load_progress_tests
  tests/core/load_progress_suite_main.cpp
  tests/core/load_progress_test.cpp
  tests/core/load_progress_two_starts_test.cpp)
target_link_libraries(load_progress_tests PRIVATE platform warnings)
target_include_directories(load_progress_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
wavefire_cpu_test(NAME load_progress_tests COMMAND load_progress_tests)
add_executable(device_memory_test tests/core/device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE core ${_gpu_runtime_target})
wavefire_gpu_test(NAME device_memory_test COMMAND device_memory_test)
set_tests_properties(device_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(elastic_array_test tests/core/elastic_array_test.cpp)
target_link_libraries(elastic_array_test PRIVATE core ${_gpu_runtime_target})
wavefire_gpu_test(NAME elastic_array_test COMMAND elastic_array_test)
set_tests_properties(elastic_array_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(kv_pool_test tests/core/kv_pool_test.cpp)
target_include_directories(kv_pool_test PRIVATE include)
wavefire_cpu_test(NAME kv_pool_test COMMAND kv_pool_test)

add_executable(ple_reader_ram_test tests/ngram/ple_reader_ram_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_ram_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
wavefire_embed_manifest(ple_reader_ram_test)
wavefire_cpu_test(NAME ple_reader_ram_test COMMAND ple_reader_ram_test)
set_tests_properties(ple_reader_ram_test PROPERTIES TIMEOUT 60)

add_executable(ple_reader_concurrency_test tests/ngram/ple_reader_concurrency_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_concurrency_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_concurrency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
wavefire_embed_manifest(ple_reader_concurrency_test)
wavefire_cpu_test(NAME ple_reader_concurrency_test COMMAND ple_reader_concurrency_test)
# The test runs four callers itself; keep other CPU tests from competing with them, especially the close latency check.
set_tests_properties(ple_reader_concurrency_test PROPERTIES TIMEOUT 120 PROCESSORS 4)

if(WAVEFIRE_MODEL_QWEN4EXP)
# the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
target_include_directories(ple_reader_test PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_reader_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
wavefire_embed_manifest(ple_reader_test)
wavefire_gpu_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
endif()

# The GPU test runs ON THE TARGET PC. `--selftest` allocates
# and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
# which is correct: an engine that targets one GPU should not report a pass for having no GPU.
wavefire_gpu_test(NAME cuda_device_selftest COMMAND wavefire-device --selftest)
endif()

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/fields.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
if(BUILD_TESTING)
  add_executable(spec_tests
    tests/spec/spec_suite_main.cpp
    tests/spec/suffix_drafter_test.cpp
    tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  wavefire_cpu_test(NAME spec_tests COMMAND spec_tests)
endif()
if(BUILD_TESTING)
  # header-only serve/program policy tests (CPU)
  add_executable(program_header_tests
    tests/program/program_header_suite_main.cpp
    tests/program/conv_cache_test.cpp
    tests/program/prefix_anchor_test.cpp
    tests/program/prompt_parts_test.cpp
    tests/program/batch_plan_test.cpp
    tests/program/media_cache_test.cpp)
  target_include_directories(program_header_tests PRIVATE src include)
  target_link_libraries(program_header_tests PRIVATE warnings platform)
  wavefire_cpu_test(NAME program_header_tests COMMAND program_header_tests)
  # header-only kernel bit/rule tests (CPU)
  add_executable(kernels_header_tests
    tests/kernels/kernels_header_suite_main.cpp
    tests/kernels/bf16_bits_test.cpp
    tests/kernels/route_lossy_test.cpp)
  target_include_directories(kernels_header_tests PRIVATE include)
  wavefire_cpu_test(NAME kernels_header_tests COMMAND kernels_header_tests)
endif()

add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags}
                         $<$<C_COMPILER_ID:Clang>:-ffp-contract=off>)
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_compile_options(kernels_cpu PRIVATE $<$<CXX_COMPILER_ID:Clang>:-ffp-contract=off>)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx512.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq1_avx2.cpp src/kernels/cpu/iq1_avx2_vnni.cpp
                                         src/kernels/cpu/kq_avx2.cpp
                                         src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
                                         src/kernels/cpu/exl3_avx512.cpp
                                         src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp
                                         src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it). MSVC compiles the
# intrinsics without a switch.
if(MSVC)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
else()
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
endif()
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the EXL3 experts' AVX2 and AVX-512 rows (called behind cpu_avx2_ok / cpu_avx512_ok)
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(WAVEFIRE_ARM64)
  wavefire_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL wavefire_arm64_disable avx_bench exl3_cpu_parity exl3_gpu_parity stq_pair1_parity iq_avx2_test iq1_avx2_test iq_avx512_test mxfp4_cpu_rows_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
wavefire_mark_hip_sources(${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
if(WAVEFIRE_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp_prefill PUBLIC mmq peer_share prefill_i8 prefill_q8)
# the fused prompt experts: on the MMQ device code, with its flags
wavefire_mark_hip_sources(src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
add_library(model_qwen4exp_moe_fused STATIC src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_moe_fused)
endif()
# the row-scaled E4M3 W8A8 GEMM
wavefire_mark_hip_sources(src/kernels/cuda/fp8_gemm.cu)
add_library(fp8_tma STATIC src/kernels/cuda/fp8_gemm.cu)
target_include_directories(fp8_tma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fp8_tma PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the plain product at the hyper-connection down shape against a CPU product, the same bits at every call length;
  # --bench for us a call, --tiers for tile schedules through the same launcher
  wavefire_mark_hip_sources(tests/kernels/fp8_a8_gemm_test.cu)
  add_executable(fp8_a8_gemm_test tests/kernels/fp8_a8_gemm_test.cu)
  target_link_libraries(fp8_a8_gemm_test PRIVATE fp8_tma ${_gpu_runtime_target})
  wavefire_gpu_test(NAME fp8_a8_gemm_test COMMAND fp8_a8_gemm_test)
  set_tests_properties(fp8_a8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# a decode window's products against FP8 and NVFP4 matrices
wavefire_mark_hip_sources(src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu src/kernels/cuda/window_gemm_nvfp4.cu)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
wavefire_mark_hip_sources(src/prefill/moe_fp4.cu src/prefill/moe_fp4_batch.cu src/prefill/fp4_dense.cu)
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu src/prefill/moe_fp4_batch.cu src/prefill/fp4_dense.cu)
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC mmq ${_gpu_runtime_target})
if(BUILD_TESTING)
# a prompt's gated delta-net recurrence against the recurrence written out in double; --bench for the time of a call
add_executable(gdn_prompt_parity tests/kernels/gdn_prompt_parity.cpp)
target_link_libraries(gdn_prompt_parity PRIVATE kernels ${_gpu_runtime_target})
wavefire_gpu_test(NAME gdn_prompt_parity COMMAND gdn_prompt_parity)
set_tests_properties(gdn_prompt_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the hyper-connections' int8 products of a prompt, bitwise the general path's; --bench for the time of a call
add_executable(hc_products_test tests/models/qwen4exp/prefill/hc_products_test.cpp)
target_include_directories(hc_products_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(hc_products_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
wavefire_gpu_test(NAME hc_products_test COMMAND hc_products_test)
set_tests_properties(hc_products_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the experts of a prompt against double, rows bitwise under another routing; --bench for the time of a layer
add_executable(moe_fp4_batch_test tests/kernels/moe_fp4_batch_test.cpp)
target_link_libraries(moe_fp4_batch_test PRIVATE prefill_fp4 ${_gpu_runtime_target})
wavefire_gpu_test(NAME moe_fp4_batch_test COMMAND moe_fp4_batch_test)
set_tests_properties(moe_fp4_batch_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(fp4_dst_ids_test tests/kernels/fp4_dst_ids_test.cpp)
target_link_libraries(fp4_dst_ids_test PRIVATE prefill_fp4 ggml_quants ${_gpu_runtime_target})
wavefire_gpu_test(NAME fp4_dst_ids_test COMMAND fp4_dst_ids_test)
set_tests_properties(fp4_dst_ids_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
wavefire_mark_hip_sources(src/prefill/moe_mxfp8.cu)
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(moe_mxfp8_test tests/kernels/moe_mxfp8_test.cpp)
  target_link_libraries(moe_mxfp8_test PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  wavefire_gpu_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
  set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(qwen4_mx8_prefill_parity tests/kernels/qwen4_mx8_prefill_parity.cpp)
  target_link_libraries(qwen4_mx8_prefill_parity PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  wavefire_gpu_test(NAME qwen4_mx8_prefill_parity COMMAND qwen4_mx8_prefill_parity)
  set_tests_properties(qwen4_mx8_prefill_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# a prompt chunk's products against int8 planes (per-128 block scales) on the int8 tensor cores (W8A8)
wavefire_mark_hip_sources(src/prefill/i8_gemm.cu)
add_library(prefill_i8 STATIC src/prefill/i8_gemm.cu)
target_include_directories(prefill_i8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_i8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the epilogues bit for bit: BF16 is Store's value rounded, Add adds it, on every path
  add_executable(i8_gemm_epilogue_test tests/kernels/i8_gemm_epilogue_test.cpp)
  target_link_libraries(i8_gemm_epilogue_test PRIVATE prefill_i8 ${_gpu_runtime_target})
  wavefire_gpu_test(NAME i8_gemm_epilogue_test COMMAND i8_gemm_epilogue_test)
  set_tests_properties(i8_gemm_epilogue_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
wavefire_mark_hip_sources(src/prefill/q8_gemm.cu)
add_library(prefill_q8 STATIC src/prefill/q8_gemm.cu)
target_include_directories(prefill_q8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_q8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(q8_gemm_test tests/kernels/q8_gemm_test.cpp)
  target_link_libraries(q8_gemm_test PRIVATE prefill_q8 window_gemm kernels mmq ${_gpu_runtime_target})
  wavefire_gpu_test(NAME q8_gemm_test COMMAND q8_gemm_test)
  set_tests_properties(q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(WAVEFIRE_MODEL_QWEN4EXP)
  target_link_libraries(model_qwen4exp_prefill PUBLIC prefill_fp4)
endif()
if(BUILD_TESTING)
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  wavefire_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
  wavefire_mark_hip_sources(tests/prefill/peer_share_parity.cu)
  add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
  target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
  wavefire_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
  set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
if(BUILD_TESTING)
  if(WAVEFIRE_MODEL_QWEN4EXP)
  add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
  target_include_directories(prefill_pinned_copy_test PRIVATE src)
  wavefire_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)
  add_executable(prefill_ple_warm_test tests/models/qwen4exp/prefill/prefill_ple_warm_test.cpp)
  target_include_directories(prefill_ple_warm_test PRIVATE src)
  target_link_libraries(prefill_ple_warm_test PRIVATE warnings Threads::Threads)
  wavefire_cpu_test(NAME prefill_ple_warm_test COMMAND prefill_ple_warm_test)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  wavefire_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(BUILD_TESTING)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the STQ-Trellis (PAIR1) codec and experts: the shipped fixture tiles, every ISA bit for bit, a double reference
  add_executable(stq_pair1_parity tests/kernels/stq_pair1_parity.cpp)
  target_link_libraries(stq_pair1_parity PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME stq_pair1_parity COMMAND stq_pair1_parity)
  set_tests_properties(stq_pair1_parity PROPERTIES TIMEOUT 300)
add_executable(expert_plan_width_test tests/kernels/expert_plan_width_test.cpp)
target_include_directories(expert_plan_width_test PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_plan_width_test PRIVATE kernels ${_gpu_runtime_target})
wavefire_gpu_test(NAME expert_plan_width_test COMMAND expert_plan_width_test)

# the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp)
target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
wavefire_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
endif()
# real-weight checks: test programs, not part of a release

if(BUILD_TESTING)
  # Both programs test a Linux-only surface: the cgroup quota files and the Linux affinity backend's headers.
  # Neither exists on Windows, so neither is built or run there.
  if(NOT WIN32)
    add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
    target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
    wavefire_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
    wavefire_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  if(WAVEFIRE_BUILD_BENCH)
    add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
    target_link_libraries(avx_bench PRIVATE kernels_cpu)
  endif()

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  add_executable(mxfp4_cpu_rows_test tests/kernels/cpu/mxfp4_cpu_rows_test.cpp)
  target_link_libraries(mxfp4_cpu_rows_test PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME mxfp4_cpu_rows_test COMMAND mxfp4_cpu_rows_test)
  set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
  add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
  target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
  if(WAVEFIRE_ARM64)
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  add_executable(kq_cpu_rows_test tests/kernels/cpu/kq_cpu_rows_test.cpp)
  target_link_libraries(kq_cpu_rows_test PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME kq_cpu_rows_test COMMAND kq_cpu_rows_test)
  set_tests_properties(kq_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # one pool driven by several threads at once (the layer split's shared CPU budget); a hang fails it
  add_executable(pool_shared_test tests/kernels/cpu/pool_shared_test.cpp)
  target_link_libraries(pool_shared_test PRIVATE kernels_cpu platform)
  wavefire_cpu_test(NAME pool_shared_test COMMAND pool_shared_test)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  wavefire_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test tests/kernels/cpu/iq_avx2_test.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  wavefire_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  add_executable(iq1_avx2_test tests/kernels/cpu/iq1_avx2_test.cpp)
  target_link_libraries(iq1_avx2_test PRIVATE kernels_cpu)
  wavefire_cpu_test(NAME iq1_avx2_test COMMAND iq1_avx2_test)
  set_tests_properties(iq1_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  wavefire_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile has a Linux backend and a Windows backend, and this test covers those two; macOS is not a platform
  # the engine builds for.
  if((UNIX AND NOT APPLE) OR WIN32)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE WAVEFIRE_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    wavefire_embed_manifest(direct_file_async_test)
    wavefire_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()

  if(WAVEFIRE_MODEL_QWEN4EXP)
    add_executable(hc_fp8_mix_parity tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp)
    target_include_directories(hc_fp8_mix_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(hc_fp8_mix_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME hc_fp8_mix_parity COMMAND hc_fp8_mix_parity)

    add_executable(native_expert_parity tests/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
    wavefire_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4)

    add_executable(native_grouped_parity tests/models/qwen4exp/kernels/native_grouped_parity.cpp)
    target_include_directories(native_grouped_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)

    add_executable(i8p_head_parity tests/models/qwen4exp/kernels/i8p_head_parity.cpp)
    target_include_directories(i8p_head_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(i8p_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME i8p_head_parity COMMAND i8p_head_parity 20096 2)

    add_executable(dec_gdn_parity tests/models/qwen4exp/kernels/dec_gdn_parity.cpp)
    target_include_directories(dec_gdn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(dec_gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME dec_gdn_parity COMMAND dec_gdn_parity)
    add_executable(gdn_dec_hip_parity tests/models/qwen4exp/kernels/gdn_dec_hip_parity.cpp)
    target_include_directories(gdn_dec_hip_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(gdn_dec_hip_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME gdn_dec_hip_parity COMMAND gdn_dec_hip_parity)
    set_tests_properties(gdn_dec_hip_parity PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(mmvf_multi_parity tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp)
    target_include_directories(mmvf_multi_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(mmvf_multi_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME mmvf_multi_parity COMMAND mmvf_multi_parity 20)
    add_executable(router_select_parity tests/models/qwen4exp/kernels/router_select_parity.cpp)
    target_include_directories(router_select_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(router_select_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME router_select_parity COMMAND router_select_parity)
    set_tests_properties(router_select_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(shared_expert_parity tests/models/qwen4exp/kernels/shared_expert_parity.cpp)
    target_include_directories(shared_expert_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(shared_expert_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME shared_expert_parity COMMAND shared_expert_parity)
    add_executable(shared_expert_i8_parity tests/models/qwen4exp/kernels/shared_expert_i8_parity.cpp)
    target_include_directories(shared_expert_i8_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(shared_expert_i8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME shared_expert_i8_parity COMMAND shared_expert_i8_parity)
    set_tests_properties(shared_expert_i8_parity PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(dec_moe_parity tests/models/qwen4exp/kernels/dec_moe_parity.cpp)
    target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ggml_quants ${_gpu_runtime_target})
    wavefire_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)
    wavefire_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)


    add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
    target_include_directories(window_gemm_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels core ${_gpu_runtime_target})
    wavefire_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)

    add_executable(dense_tc_parity tests/models/qwen4exp/kernels/dense_tc_parity.cpp)
    target_include_directories(dense_tc_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(dense_tc_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
    wavefire_gpu_test(NAME dense_tc_parity COMMAND dense_tc_parity)

    add_executable(qsa_dec_attn_parity tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp)
    target_include_directories(qsa_dec_attn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_dec_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_dec_attn_parity COMMAND qsa_dec_attn_parity 20)

    add_executable(route_window_parity tests/models/qwen4exp/kernels/route_window_parity.cpp)
    target_include_directories(route_window_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(route_window_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME route_window_parity COMMAND route_window_parity)


    add_executable(gr_parity tests/models/qwen4exp/kernels/gr_parity.cpp)
    target_include_directories(gr_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(gr_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME gr_parity COMMAND gr_parity --selftest)

    add_executable(gdn_parity tests/models/qwen4exp/kernels/gdn_parity.cpp)
    target_include_directories(gdn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME gdn_parity COMMAND gdn_parity --selftest)

    add_executable(s2_gemv_q8_parity tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp)
    target_include_directories(s2_gemv_q8_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(s2_gemv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

    add_executable(rope_parity tests/models/qwen4exp/kernels/rope_parity.cpp)
    target_include_directories(rope_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(rope_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME rope_parity COMMAND rope_parity --selftest)

    add_executable(s_gemv_parity tests/models/qwen4exp/kernels/s_gemv_parity.cpp)
    target_include_directories(s_gemv_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(s_gemv_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

    add_executable(kv_q8_parity tests/models/qwen4exp/kernels/kv_q8_parity.cpp)
    target_include_directories(kv_q8_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(kv_q8_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
    wavefire_gpu_test(NAME kv_q8_parity COMMAND kv_q8_parity)

    add_executable(qsa_verify_attn_parity tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp)
    target_include_directories(qsa_verify_attn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_verify_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_verify_attn_parity COMMAND qsa_verify_attn_parity 0)
    add_executable(moe_ffn_parity tests/kernels/moe_ffn_parity.cpp)
    target_include_directories(moe_ffn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(moe_ffn_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME moe_ffn_parity COMMAND moe_ffn_parity)
    add_executable(hc8_parity tests/models/qwen4exp/kernels/hc8_parity.cpp)
    target_include_directories(hc8_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(hc8_parity PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME hc8_parity COMMAND hc8_parity)
    add_executable(hc_fused_parity tests/models/qwen4exp/kernels/hc_fused_parity.cpp)
    target_include_directories(hc_fused_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(hc_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME hc_fused_parity COMMAND hc_fused_parity 20 1 8 --check-only --stress 200)
    add_executable(qsa_window_attn_parity tests/models/qwen4exp/kernels/qsa_window_attn_parity.cpp)
    target_include_directories(qsa_window_attn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_window_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_window_attn_parity COMMAND qsa_window_attn_parity)
    set_tests_properties(qsa_window_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(ple_win_parity tests/models/qwen4exp/kernels/ple_win_parity.cpp)
    target_include_directories(ple_win_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(ple_win_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME ple_win_parity COMMAND ple_win_parity 20)

    add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
    target_include_directories(dense_ops_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)

    add_executable(flash_next_i8_parity tests/kernels/flash_next_i8_parity.cpp)
    target_include_directories(flash_next_i8_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(flash_next_i8_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME flash_next_i8_parity COMMAND flash_next_i8_parity)

    add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)

    add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
    target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)

    add_executable(bf16_gemv_parity tests/kernels/bf16_gemv_parity.cpp)
    target_include_directories(bf16_gemv_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(bf16_gemv_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

    add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
    target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

    add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
    target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

    add_executable(qsa_dec_fused_parity tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp)
    target_include_directories(qsa_dec_fused_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_dec_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_dec_fused_parity COMMAND qsa_dec_fused_parity 20)

    add_executable(head_topk_parity tests/models/qwen4exp/kernels/head_topk_parity.cpp)
    target_include_directories(head_topk_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(head_topk_parity PRIVATE model_qwen4exp_kernels kernels_tile ${_gpu_runtime_target})
    wavefire_gpu_test(NAME head_topk_parity COMMAND head_topk_parity)
    # q8_mma.hpp's products at a block drafter's shapes, against a double reference
    add_executable(q8_mma_parity tests/kernels/q8_mma_parity.cpp)
    target_include_directories(q8_mma_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(q8_mma_parity PRIVATE kernels_tile ${_gpu_runtime_target})
    wavefire_gpu_test(NAME q8_mma_parity COMMAND q8_mma_parity)
    # what a DFlash 2 block runs between those products, at both drafters' shapes, against double
    add_executable(dflash2_ops_parity tests/kernels/dflash2_ops_parity.cpp)
    target_include_directories(dflash2_ops_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(dflash2_ops_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME dflash2_ops_parity COMMAND dflash2_ops_parity)
    set_tests_properties(dflash2_ops_parity PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(q80_screen_parity tests/kernels/q80_screen_parity.cpp)
    target_include_directories(q80_screen_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(q80_screen_parity PRIVATE kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME q80_screen_parity COMMAND q80_screen_parity)

    add_executable(q80_vhead_parity tests/models/qwen4exp/kernels/q80_vhead_parity.cpp)
    target_include_directories(q80_vhead_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(q80_vhead_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME q80_vhead_parity COMMAND q80_vhead_parity 20000 3)

    add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
    set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(qsa_scores_parity tests/models/qwen4exp/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_scores_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)

    add_executable(qsa_topk_parity tests/models/qwen4exp/kernels/qsa_topk_parity.cpp)
    target_include_directories(qsa_topk_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

    add_executable(qsa_mid_parity tests/models/qwen4exp/kernels/qsa_mid_parity.cpp)
    target_include_directories(qsa_mid_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(qsa_mid_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
    wavefire_gpu_test(NAME qsa_mid_parity COMMAND qsa_mid_parity)
    set_tests_properties(qsa_mid_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)


    add_executable(router_top10_parity tests/models/qwen4exp/kernels/router_top10_parity.cpp)
    target_include_directories(router_top10_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(router_top10_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    wavefire_gpu_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

    add_executable(ple_parity tests/models/qwen4exp/kernels/ple_parity.cpp)
    target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
    # the hash and the history; the table and the block need Flash-Next's files (--selftest, by hand)
    wavefire_gpu_test(NAME ple_parity COMMAND ple_parity)

  endif()
endif()

# the tests that came from the CUDA build and have not run on a Radeon yet
if(BUILD_TESTING)
  include(tests/untried.cmake)
endif()
