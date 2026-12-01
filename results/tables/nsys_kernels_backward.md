**Top CUDA kernels in the backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| Kernel2 | 8.641 | 73 | 23.6 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 5.525 | 25 | 15.1 | yes |
| elementwise_kernel [gpu_kernel_impl] | 5.003 | 414 | 13.7 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_nt_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.953 | 36 | 10.8 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.478 | 60 | 9.5 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_ | 2.660 | 12 | 7.3 | yes |
| vectorized_elementwise_kernel [BinaryFunctor] | 2.154 | 173 | 5.9 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 1.293 | 159 | 3.5 |  |
| reduce_kernel [sum_functor] | 0.925 | 76 | 2.5 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.711 | 12 | 1.9 | yes |
| vectorized_elementwise_kernel [neg_kernel_cuda] | 0.703 | 27 | 1.9 |  |
| vectorized_elementwise_kernel [BUnaryFunctor] | 0.308 | 14 | 0.8 |  |
