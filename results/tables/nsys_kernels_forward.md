**Top CUDA kernels in the forward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_ | 6.644 | 61 | 35.1 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage3_warpsize2x2x1_ffma_aligna4_a | 5.545 | 24 | 29.3 | yes |
| elementwise_kernel [gpu_kernel_impl] | 2.986 | 268 | 15.8 |  |
| sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.726 | 12 | 3.8 | yes |
| sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize64x64x8_stage3_warpsize1x4x1_ffma_aligna4_al | 0.534 | 12 | 2.8 | yes |
| vectorized_elementwise_kernel [BinaryFunctor] | 0.421 | 24 | 2.2 |  |
| reduce_kernel [MaxOps] | 0.361 | 13 | 1.9 |  |
| vectorized_elementwise_kernel [exp_kernel_cuda] | 0.329 | 13 | 1.7 |  |
| vectorized_elementwise_kernel [BUnaryFunctor] | 0.312 | 12 | 1.6 |  |
| reduce_kernel [sum_functor] | 0.271 | 13 | 1.4 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 0.261 | 97 | 1.4 |  |
| vectorized_elementwise_kernel [sigmoid_kernel_cuda] | 0.140 | 12 | 0.7 |  |
