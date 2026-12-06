target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/projected_conv_parallel.cu"
  "${CMAKE_CURRENT_LIST_DIR}/qpn_conv_control.cu"
)
