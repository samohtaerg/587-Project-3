**Top CUDA kernels in the forward phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| xmma_gemm tn 128x128x8 | 6.648 | 61 | 35.2 | yes |
| xmma_gemm tn 128x64x8 | 5.535 | 24 | 29.3 | yes |
| elementwise_kernel [MulFunctor] | 0.953 | 146 | 5.1 |  |
| vectorized_elementwise_kernel [MulFunctor] | 0.728 | 36 | 3.9 |  |
| xmma_gemm tn 64x64x8 | 0.724 | 12 | 3.8 | yes |
| elementwise_kernel [CUDAFunctor_add] | 0.578 | 14 | 3.1 |  |
| elementwise_kernel [DivFunctor] | 0.540 | 12 | 2.9 |  |
| xmma_gemm nn 64x64x8 | 0.532 | 12 | 2.8 | yes |
| elementwise_kernel [where_kernel_impl] | 0.456 | 12 | 2.4 |  |
| elementwise_kernel [direct_copy_kernel_cuda] | 0.396 | 72 | 2.1 |  |
| reduce_kernel [MaxOps] | 0.359 | 13 | 1.9 |  |
| vectorized_elementwise_kernel [exp_kernel_cuda] | 0.325 | 13 | 1.7 |  |
