set(NINFER_V100_MOE_NON_RDC_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/core/grouping.cu"
  "${CMAKE_CURRENT_LIST_DIR}/core/epilogue.cu"
  "${CMAKE_CURRENT_LIST_DIR}/routing/router.cu"
  "${CMAKE_CURRENT_LIST_DIR}/routing/token_packet.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shared/shared_expert.cu"
  "${CMAKE_CURRENT_LIST_DIR}/bf16/bf16_moe.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/nvfp4_moe.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/volta_w4a16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/fp8_moe.cu"
  "${CMAKE_CURRENT_LIST_DIR}/groupwise_int/int_moe.cu"
  "${CMAKE_CURRENT_LIST_DIR}/exl3/exl3_moe.cu")

set(NINFER_V100_MOE_HOST_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/entry.cpp")
