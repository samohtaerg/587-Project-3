**Top CUDA kernels in the backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nt_align1> | 8.632 | 73 | 23.7 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 5.514 | 25 | 15.1 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nt_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.951 | 36 | 10.8 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.472 | 60 | 9.5 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_ | 2.645 | 12 | 7.3 | yes |
| vectorized_elementwise_kernel [MulFunctor] | 2.563 | 235 | 7.0 |  |
| elementwise_kernel [DivFunctor] | 1.613 | 36 | 4.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 1.418 | 157 | 3.9 |  |
| vectorized_elementwise_kernel [CUDAFunctor_add] | 1.291 | 159 | 3.5 |  |
| elementwise_kernel [MulFunctor] | 0.951 | 173 | 2.6 |  |
| reduce_kernel [sum_functor] | 0.919 | 76 | 2.5 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.710 | 12 | 1.9 | yes |
