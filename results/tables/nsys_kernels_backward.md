**Top CUDA kernels in the backward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| cutlass simt_sgemm 256x128 nt | 8.632 | 73 | 23.7 | yes |
| xmma_gemm nn 128x128x8 | 5.514 | 25 | 15.1 | yes |
| xmma_gemm nt 64x64x8 | 3.951 | 36 | 10.8 | yes |
| xmma_gemm nn 64x64x8 | 3.472 | 60 | 9.5 | yes |
| xmma_gemm nn 256x128x8 | 2.645 | 12 | 7.3 | yes |
| vectorized_elementwise_kernel [MulFunctor] | 2.563 | 235 | 7.0 |  |
| elementwise_kernel [DivFunctor] | 1.613 | 36 | 4.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 1.418 | 157 | 3.9 |  |
| vectorized_elementwise_kernel [CUDAFunctor_add] | 1.291 | 159 | 3.5 |  |
| elementwise_kernel [MulFunctor] | 0.951 | 173 | 2.6 |  |
| reduce_kernel [sum_functor] | 0.919 | 76 | 2.5 |  |
| xmma_gemm tn 64x64x8 | 0.710 | 12 | 1.9 | yes |
