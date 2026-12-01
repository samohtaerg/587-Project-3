**Top CUDA kernels in the optimizer step phase (small_512)**

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| vectorized_elementwise_kernel [AUnaryFunctor] | 2.057 | 666 | 38.4 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 1.773 | 555 | 33.1 |  |
| vectorized_elementwise_kernel [FillFunctor] | 0.487 | 222 | 9.1 |  |
| vectorized_elementwise_kernel [BinaryFunctor] | 0.386 | 111 | 7.2 |  |
| vectorized_elementwise_kernel [pow_tensor_scalar_kernel_impl] | 0.338 | 111 | 6.3 |  |
| vectorized_elementwise_kernel [sqrt_kernel_cuda] | 0.317 | 111 | 5.9 |  |
