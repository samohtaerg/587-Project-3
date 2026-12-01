**Top CUDA kernels in the optimizer step phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| vectorized_elementwise_kernel [MulFunctor] | 2.050 | 666 | 38.3 |  |
| vectorized_elementwise_kernel [CUDAFunctor_add] | 1.478 | 444 | 27.6 |  |
| vectorized_elementwise_kernel [FillFunctor] | 0.487 | 222 | 9.1 |  |
| vectorized_elementwise_kernel [DivFunctor] | 0.385 | 111 | 7.2 |  |
| vectorized_elementwise_kernel [pow_tensor_scalar_kernel_impl] | 0.338 | 111 | 6.3 |  |
| vectorized_elementwise_kernel [sqrt_kernel_cuda] | 0.317 | 111 | 5.9 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 0.292 | 111 | 5.5 |  |
