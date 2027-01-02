find_program(NINFER_V100_CUOBJDUMP cuobjdump
  HINTS
    "${CUDAToolkit_BIN_DIR}"
    "$ENV{CUDA_HOME}/bin"
    "/usr/local/cuda/bin"
)

if(NOT NINFER_V100_CUOBJDUMP)
  message(FATAL_ERROR "v100 target requires cuobjdump for v100_spill_gate")
endif()

set(NINFER_V100_EXPECT_COMM_CUDA OFF)
if((NINFER_NCCL_INCLUDE_DIR AND NINFER_NCCL_LIBRARY) OR
   (NINFER_IBVERBS_INCLUDE_DIR AND NINFER_IBVERBS_LIBRARY))
  set(NINFER_V100_EXPECT_COMM_CUDA ON)
endif()

add_test(
  NAME v100_spill_gate
  COMMAND "${CMAKE_COMMAND}"
    "-DCUOBJDUMP=${NINFER_V100_CUOBJDUMP}"
    "-DBUILD_DIR=${PROJECT_BINARY_DIR}"
    "-DEXPECT_COMM_CUDA=${NINFER_V100_EXPECT_COMM_CUDA}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/targets/check_v100_spills.cmake"
)
set_tests_properties(v100_spill_gate PROPERTIES
  TIMEOUT 120
  LABELS "v100;spill_gate"
)

if(TARGET ninfer_ops_base AND TARGET ninfer_ops_linear AND TARGET ninfer_ops_moe AND TARGET ninfer_ops_attention AND TARGET ninfer_ops_residual AND TARGET ninfer_ops_test_support)
  add_executable(test_v100_regressions unit_cpu/main.cpp targets/test_v100_regressions.cu)
  target_link_libraries(test_v100_regressions PRIVATE
    ninfer_ops_base
    ninfer_ops_linear
    ninfer_ops_moe
    ninfer_ops_attention
    ninfer_ops_residual
    ninfer_ops_weight_preparer
    ninfer_ops_test_support
    ninfer_gpu_internal
    ninfer::doctest
  )
  ninfer_gpu_library(test_v100_regressions)
  ninfer_apply_warnings(test_v100_regressions)
  add_test(NAME test_v100_regressions COMMAND test_v100_regressions)
  set_tests_properties(test_v100_regressions PROPERTIES
    TIMEOUT 180
    LABELS "gpu;v100;ops"
  )
endif()
