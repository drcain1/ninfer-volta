include("${PROJECT_SOURCE_DIR}/src/ops/cmake/NinferOpsTarget.cmake")
include("${PROJECT_SOURCE_DIR}/src/ops/shared/cuda/base/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/residual/sources.cmake")

ninfer_init_ops_target(
  HW_PROFILE_SOURCE hw_profile.cpp
  EXTRA_PRIVATE_LIBS ninfer_gpu_runtime)

ninfer_add_ops_domain(
  NAME base
  NON_RDC_SOURCES ${NINFER_CUDA_BASE_NON_RDC_SOURCES})

ninfer_add_ops_domain(
  NAME linear
  NON_RDC_SOURCES ${NINFER_V100_LINEAR_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_V100_LINEAR_HOST_SOURCES}
  EXTRA_PRIVATE_LIBS CUDA::cublas)

ninfer_add_ops_domain(
  NAME attention
  NON_RDC_SOURCES
    "${PROJECT_SOURCE_DIR}/src/ops/shared/cuda/attention/lse_merge.cu"
    ${NINFER_V100_ATTENTION_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_V100_ATTENTION_HOST_SOURCES})

ninfer_add_ops_domain(
  NAME linear_attention
  NON_RDC_SOURCES ${NINFER_V100_LINEAR_ATTENTION_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_V100_LINEAR_ATTENTION_HOST_SOURCES})

ninfer_add_ops_domain(
  NAME moe
  NON_RDC_SOURCES
    "${PROJECT_SOURCE_DIR}/src/ops/shared/cuda/moe/ep_wire.cu"
    ${NINFER_V100_MOE_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_V100_MOE_HOST_SOURCES})
target_link_libraries(ninfer_ops_moe PUBLIC ninfer_ops_moe_cpu)

ninfer_add_ops_domain(
  NAME residual
  NON_RDC_SOURCES ${NINFER_V100_RESIDUAL_NON_RDC_SOURCES}
  HOST_SOURCES ${NINFER_V100_RESIDUAL_HOST_SOURCES}
  EXTRA_PRIVATE_LIBS CUDA::cublas ninfer_ops_linear)

# L1 Domain Boundary Guard: linear_attention MUST NEVER depend on linear.
ninfer_assert_no_link_dependency(ninfer_ops_linear_attention ninfer_ops_linear)

ninfer_finalize_ops_target(
  DOMAINS ninfer_ops_base ninfer_ops_linear ninfer_ops_attention ninfer_ops_linear_attention ninfer_ops_moe ninfer_ops_residual
  WEIGHT_PREPARER_SOURCE weight_preparer.cpp)
