set(NINFER_V100_RESIDUAL_NON_RDC_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/dynamic_grouped_conv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/engram/dequant.cu"
  "${CMAKE_CURRENT_LIST_DIR}/engram/gated_residual.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_residual/norm_combine.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_residual/hc_mix_fp8_h2048.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_residual/hc_mix_generic.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mhc/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ple/lookup.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ple/gate_conv.cu")

set(NINFER_V100_RESIDUAL_HOST_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/entry.cpp")
