**Top CUDA kernels in the forward backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nt_align1> | 8.632 | 73 | 15.6 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 6.648 | 61 | 12.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage3_warpsize2x2x1_ffma_aligna4_a | 5.535 | 24 | 10.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 5.514 | 25 | 10.0 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 4.005 | 72 | 7.2 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nt_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 3.951 | 36 | 7.1 | yes |
| vectorized_elementwise_kernel [MulFunctor] | 3.292 | 271 | 6.0 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_ | 2.645 | 12 | 4.8 | yes |
| elementwise_kernel [DivFunctor] | 2.154 | 48 | 3.9 |  |
| elementwise_kernel [MulFunctor] | 1.904 | 319 | 3.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 1.814 | 229 | 3.3 |  |
| vectorized_elementwise_kernel [CUDAFunctor_add] | 1.529 | 231 | 2.8 |  |
