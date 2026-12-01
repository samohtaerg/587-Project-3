**Top CUDA kernels in the forward backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| Kernel2 | 8.641 | 73 | 15.6 |  |
| elementwise_kernel [gpu_kernel_impl] | 7.989 | 682 | 14.4 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 6.644 | 61 | 12.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage3_warpsize2x2x1_ffma_aligna4_a | 5.545 | 24 | 10.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 5.525 | 25 | 10.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 4.011 | 72 | 7.2 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nt_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.953 | 36 | 7.1 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_ | 2.660 | 12 | 4.8 | yes |
| vectorized_elementwise_kernel [BinaryFunctor] | 2.575 | 197 | 4.6 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 1.554 | 256 | 2.8 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 1.438 | 24 | 2.6 | yes |
| reduce_kernel [sum_functor] | 1.195 | 89 | 2.2 |  |
