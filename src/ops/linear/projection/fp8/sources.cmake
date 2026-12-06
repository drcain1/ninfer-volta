target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/fp8_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n14336_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n16384_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n34816_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k6144.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k17408.cu"
)
# Volta shares the A16 vocabulary projection with DGX Spark.
set(vocabulary_target "${NINFER_TARGET}")
if(NINFER_TARGET STREQUAL "v100")
  set(vocabulary_target "dgx_spark")
endif()
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/${vocabulary_target}/shapes/n248320_k5120.cu"
)
if(NOT NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/${NINFER_TARGET}/shapes/n2048_k2048.cu"
    "${CMAKE_CURRENT_LIST_DIR}/${NINFER_TARGET}/shapes/n2048_k4096.cu"
    "${CMAKE_CURRENT_LIST_DIR}/${NINFER_TARGET}/shapes/n248320_k2048.cu"
  )
endif()
if(NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/v100/qwen4_shapes.cu"
  )
endif()
if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/rtx5090/shapes/n14976_k5120.cu"
    "${CMAKE_CURRENT_LIST_DIR}/rtx5090/shapes/n5120_k5120.cu"
  )
endif()
