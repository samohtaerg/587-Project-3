**Top CUDA kernels in the forward backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| cutlass simt_sgemm 256x128 nt | 8.632 | 73 | 15.6 | yes |
| xmma_gemm tn 128x128x8 | 6.648 | 61 | 12.0 | yes |
| xmma_gemm tn 128x64x8 | 5.535 | 24 | 10.0 | yes |
| xmma_gemm nn 128x128x8 | 5.514 | 25 | 10.0 | yes |
| xmma_gemm nn 64x64x8 | 4.005 | 72 | 7.2 | yes |
| xmma_gemm nt 64x64x8 | 3.951 | 36 | 7.1 | yes |
| vectorized_elementwise_kernel [MulFunctor] | 3.292 | 271 | 6.0 |  |
| xmma_gemm nn 256x128x8 | 2.645 | 12 | 4.8 | yes |
| elementwise_kernel [DivFunctor] | 2.154 | 48 | 3.9 |  |
| elementwise_kernel [MulFunctor] | 1.904 | 319 | 3.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 1.814 | 229 | 3.3 |  |
| vectorized_elementwise_kernel [CUDAFunctor_add] | 1.529 | 231 | 2.8 |  |
