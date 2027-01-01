# CTest script verifying sm_70 PTX/SASS spill invariants across all V100 CUDA objects.
# Fails if:
#   1. Any V100 CUDA object has LOCAL > 0 bytes.
#   2. Any hot-path V100 CUDA object (or Volta HMMA/Qpn kernel in gemv_hmma.cu.o) has STACK > 0 bytes.

if(NOT CUOBJDUMP)
  message(FATAL_ERROR "CUOBJDUMP must be set")
endif()
if(NOT BUILD_DIR)
  message(FATAL_ERROR "BUILD_DIR must be set")
endif()

file(GLOB_RECURSE v100_ops_objects
  "${BUILD_DIR}/src/ops/targets/v100/*.cu.o"
)
file(GLOB_RECURSE v100_comm_objects
  "${BUILD_DIR}/src/comm/*.cu.o"
)
list(LENGTH v100_ops_objects num_ops_objects)
list(LENGTH v100_comm_objects num_comm_objects)

if(num_ops_objects EQUAL 0)
  message(FATAL_ERROR "No V100 ops .cu.o objects found under ${BUILD_DIR}/src/ops/targets/v100")
endif()
if(EXPECT_COMM_CUDA AND num_comm_objects EQUAL 0)
  message(FATAL_ERROR "No V100 comm .cu.o objects found under ${BUILD_DIR}/src/comm (EXPECT_COMM_CUDA=ON)")
endif()

set(v100_objects ${v100_ops_objects} ${v100_comm_objects})
list(SORT v100_objects)
list(LENGTH v100_objects num_objects)

set(zero_stack_objects
  "moe/nvfp4/volta_w4a16.cu.o"
  "moe/routing/router.cu.o"
  "moe/shared/shared_expert.cu.o"
  "attention/qsa/sparse_gqa.cu.o"
  "attention/indexer/indexer.cu.o"
  "attention/context_swa/context_paged.cu.o"
  "attention/context_swa/context_reduce.cu.o"
  "attention/context_swa/cyclic_swa.cu.o"
  "attention/packed/flash_hmma.cu.o"
  "linear/candidates.cu.o"
  "residual/gated_residual/hc_mix_fp8_h2048.cu.o"
  "weight_preparer.cu.o"
)

set(failures "")
set(total_kernels 0)

foreach(obj IN LISTS v100_objects)
  execute_process(
    COMMAND "${CUOBJDUMP}" -res-usage "${obj}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
  )
  if(NOT rc EQUAL 0)
    list(APPEND failures "cuobjdump failed on ${obj}: ${err}")
    continue()
  endif()

  set(strict_object_stack FALSE)
  foreach(suffix IN LISTS zero_stack_objects)
    if(obj MATCHES "${suffix}$")
      set(strict_object_stack TRUE)
      break()
    endif()
  endforeach()

  set(is_gemv_hmma FALSE)
  if(obj MATCHES "linear/gemv_hmma\\.cu\\.o$")
    set(is_gemv_hmma TRUE)
  endif()

  string(REPLACE "\n" ";" lines "${out}")
  set(cur_fn "<unknown>")
  foreach(line IN LISTS lines)
    if(line MATCHES "^[ ]*Function ([^:]+):")
      set(cur_fn "${CMAKE_MATCH_1}")
    elseif(line MATCHES "STACK:([0-9]+).*LOCAL:([0-9]+)")
      set(stack_bytes "${CMAKE_MATCH_1}")
      set(local_bytes "${CMAKE_MATCH_2}")
      math(EXPR total_kernels "${total_kernels} + 1")

      if(local_bytes GREATER 0)
        list(APPEND failures "LOCAL:${local_bytes} in ${obj} :: ${cur_fn}")
      endif()

      if(stack_bytes GREATER 0)
        if(strict_object_stack)
          list(APPEND failures "STACK:${stack_bytes} in hot object ${obj} :: ${cur_fn}")
        elseif(is_gemv_hmma AND cur_fn MATCHES "volta_")
          list(APPEND failures "STACK:${stack_bytes} in Volta HMMA kernel ${obj} :: ${cur_fn}")
        endif()
      endif()
    endif()
  endforeach()
endforeach()

if(total_kernels EQUAL 0)
  message(FATAL_ERROR "Parsed 0 kernels from ${num_objects} objects; check cuobjdump output format")
endif()

if(failures)
  string(JOIN "\n  " failure_msg ${failures})
  message(FATAL_ERROR "V100 spill gate FAILED:\n  ${failure_msg}")
endif()

message(STATUS "v100_spill_gate PASSED: checked ${num_objects} objects, ${total_kernels} kernels (0 LOCAL spills, 0 hot-path STACK spills)")
