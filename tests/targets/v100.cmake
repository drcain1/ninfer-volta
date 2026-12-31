find_program(NINFER_V100_CUOBJDUMP cuobjdump
  HINTS
    "${CUDAToolkit_BIN_DIR}"
    "$ENV{CUDA_HOME}/bin"
    "/usr/local/cuda/bin"
)

if(NOT NINFER_V100_CUOBJDUMP)
  message(FATAL_ERROR "v100 target requires cuobjdump for v100_spill_gate")
endif()

add_test(
  NAME v100_spill_gate
  COMMAND "${CMAKE_COMMAND}"
    "-DCUOBJDUMP=${NINFER_V100_CUOBJDUMP}"
    "-DBUILD_DIR=${PROJECT_BINARY_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/targets/check_v100_spills.cmake"
)
set_tests_properties(v100_spill_gate PROPERTIES
  TIMEOUT 120
  LABELS "v100;spill_gate"
)
