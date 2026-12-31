set(NINFER_V100_LINEAR_NON_RDC_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/../primitives/cublas_ctx.cu"
  "${CMAKE_CURRENT_LIST_DIR}/packet.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemv_hmma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/cublas_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/candidates.cu")

set(NINFER_V100_LINEAR_HOST_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/entry.cpp")
