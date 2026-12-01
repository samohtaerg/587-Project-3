**Top CUDA kernels in the forward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 6.648 | 61 | 35.2 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage3_warpsize2x2x1_ffma_aligna4_a | 5.535 | 24 | 29.3 | yes |
| elementwise_kernel [MulFunctor] | 0.953 | 146 | 5.1 |  |
| vectorized_elementwise_kernel [MulFunctor] | 0.728 | 36 | 3.9 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.724 | 12 | 3.8 | yes |
| elementwise_kernel [CUDAFunctor_add] | 0.578 | 14 | 3.1 |  |
| elementwise_kernel [DivFunctor] | 0.540 | 12 | 2.9 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.532 | 12 | 2.8 | yes |
| elementwise_kernel [where_kernel_impl] | 0.456 | 12 | 2.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 0.396 | 72 | 2.1 |  |
| reduce_kernel [MaxOps] | 0.359 | 13 | 1.9 |  |
| vectorized_elementwise_kernel [exp_kernel_cuda] | 0.325 | 13 | 1.7 |  |
