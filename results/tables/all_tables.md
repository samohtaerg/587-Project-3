### End-to-end timings, FP32, batch 4, 5 warm-up steps, mean ± std over 10 steps

| size | context | forward (ms) | backward (ms) | inference forward, no_grad (ms) | optimizer step (ms) | full train step (ms) |
|---|---|---|---|---|---|---|
| small | 128 | 21.48 ± 1.05 | 22.15 ± 0.12 | 18.38 ± 0.30 | 12.57 ± 0.10 | 57.03 ± 0.40 |
| small | 256 | 22.22 ± 1.02 | 21.82 ± 0.09 | 18.76 ± 0.09 | 12.82 ± 0.84 | 57.71 ± 0.58 |
| small | 512 | 22.79 ± 0.93 | 38.75 ± 0.04 | 20.37 ± 0.67 | 12.52 ± 0.05 | 74.24 ± 0.25 |
| small | 1024 | 42.70 ± 0.04 | 83.36 ± 0.05 | 41.65 ± 0.02 | 12.43 ± 0.14 | 138.36 ± 0.21 |
| medium | 128 | 40.37 ± 0.61 | 41.03 ± 0.32 | 37.38 ± 0.13 | 24.19 ± 0.09 | 111.83 ± 0.24 |
| medium | 256 | 41.87 ± 0.15 | 56.37 ± 0.06 | 36.71 ± 0.12 | 23.94 ± 0.10 | 124.18 ± 1.86 |
| medium | 512 | 55.39 ± 0.13 | 108.49 ± 0.04 | 54.36 ± 0.05 | 24.36 ± 0.08 | 187.67 ± 0.14 |
| medium | 1024 | 119.70 ± 0.11 | 237.93 ± 0.08 | 118.22 ± 0.02 | 24.86 ± 0.09 | 382.46 ± 0.16 |

### Effect of the number of warm-up steps (FP32, context 512, 10 measured steps)

| size | warm-up steps | forward (ms) | backward (ms) | 1st measured fwd (ms) | 1st measured bwd (ms) | median fwd (ms) |
|---|---|---|---|---|---|---|
| small | 0 | 113.72 ± 285.87 | 51.74 ± 40.49 | 927.30 | 166.96 | 23.45 |
| small | 1 | 23.24 ± 0.37 | 38.89 ± 0.07 | 23.64 | 39.03 | 23.13 |
| small | 2 | 23.03 ± 0.39 | 38.99 ± 0.05 | 23.05 | 39.05 | 22.96 |
| small | 5 | 22.70 ± 0.09 | 38.80 ± 0.02 | 22.71 | 38.82 | 22.68 |
| medium | 0 | 138.92 ± 264.69 | 120.62 ± 39.39 | 892.25 | 232.74 | 55.23 |
| medium | 1 | 55.17 ± 0.08 | 108.11 ± 0.09 | 55.36 | 108.32 | 55.18 |
| medium | 2 | 55.11 ± 0.04 | 108.13 ± 0.05 | 55.10 | 108.19 | 55.12 |
| medium | 5 | 55.00 ± 0.10 | 107.95 ± 0.10 | 55.05 | 108.12 | 55.02 |

### Full FP32 vs. BF16 autocast (ms, mean ± std over 10 steps)

| size | context | fwd FP32 | fwd BF16 | bwd FP32 | bwd BF16 | speed-up fwd | speed-up bwd | speed-up inference |
|---|---|---|---|---|---|---|---|---|
| small | 128 | 22.01 ± 1.07 | 23.37 ± 0.05 | 21.93 ± 0.12 | 25.34 ± 0.07 | 0.94x | 0.87x | 0.91x |
| small | 256 | 21.98 ± 0.33 | 23.25 ± 0.07 | 21.62 ± 0.06 | 25.75 ± 0.09 | 0.95x | 0.84x | 0.95x |
| small | 512 | 22.37 ± 0.07 | 24.95 ± 0.18 | 38.81 ± 0.02 | 26.11 ± 0.09 | 0.90x | 1.49x | 0.93x |
| small | 1024 | 42.66 ± 0.03 | 25.71 ± 0.07 | 83.28 ± 0.02 | 39.31 ± 0.02 | 1.66x | 2.12x | 1.88x |
| medium | 128 | 42.25 ± 0.16 | 47.83 ± 0.22 | 42.75 ± 0.09 | 50.17 ± 0.29 | 0.88x | 0.85x | 0.85x |
| medium | 256 | 43.07 ± 0.31 | 48.98 ± 0.26 | 56.73 ± 0.05 | 51.07 ± 0.22 | 0.88x | 1.11x | 0.88x |
| medium | 512 | 55.20 ± 0.10 | 49.55 ± 0.17 | 108.22 ± 0.04 | 51.39 ± 0.15 | 1.11x | 2.11x | 1.23x |
| medium | 1024 | 119.36 ± 0.13 | 53.69 ± 1.33 | 237.51 ± 0.10 | 100.12 ± 0.04 | 2.22x | 2.37x | 2.27x |

### Peak allocated memory of the small model (torch.cuda.max_memory_allocated during the measured step)

| context | forward peak FP32 (MiB) | train step peak FP32 (MiB) | forward peak BF16 (MiB) | train step peak BF16 (MiB) |
|---|---|---|---|---|
| 128 | 550 | 2286 | 797 | 2309 |
| 256 | 587 | 3134 | 809 | 2898 |
| 512 | 747 | 5199 | 928 | 4343 |

### Single-head attention, batch 8: mean of 100 forward and 100 backward passes, eager vs. torch.compile

| d | seq len | fwd eager (ms) | bwd eager (ms) | mem before bwd eager (MiB) | fwd compiled (ms) | bwd compiled (ms) | mem before bwd compiled (MiB) |
|---|---|---|---|---|---|---|---|
| 16 | 256 | 0.121 | 0.383 | 69 | -- | -- | -- |
| 16 | 1024 | 0.205 | 0.528 | 131 | -- | -- | -- |
| 16 | 4096 | 2.138 | 5.019 | 1098 | -- | -- | -- |
| 16 | 8192 | 8.603 | 19.679 | 4181 | -- | -- | -- |
| 16 | 16384 | 33.273 | 77.225 | 16490 | -- | -- | -- |
| 32 | 256 | 0.120 | 0.390 | 69 | -- | -- | -- |
| 32 | 1024 | 0.215 | 0.535 | 133 | -- | -- | -- |
| 32 | 4096 | 2.220 | 5.104 | 1108 | -- | -- | -- |
| 32 | 8192 | 8.941 | 19.989 | 4201 | -- | -- | -- |
| 32 | 16384 | 34.559 | 78.427 | 16530 | -- | -- | -- |
| 64 | 256 | 0.117 | 0.371 | 71 | -- | -- | -- |
| 64 | 1024 | 0.237 | 0.546 | 138 | -- | -- | -- |
| 64 | 4096 | 2.508 | 5.637 | 1128 | -- | -- | -- |
| 64 | 8192 | 10.171 | 22.357 | 4241 | -- | -- | -- |
| 64 | 16384 | 39.906 | 88.295 | 16610 | -- | -- | -- |
| 128 | 256 | 0.120 | 0.393 | 73 | -- | -- | -- |
| 128 | 1024 | 0.277 | 0.630 | 148 | -- | -- | -- |
| 128 | 4096 | 3.117 | 6.862 | 1168 | -- | -- | -- |
| 128 | 8192 | 12.466 | 26.802 | 4321 | -- | -- | -- |
| 128 | 16384 | 48.895 | 105.982 | 16770 | -- | -- | -- |

### Vanilla vs. torch.compile'd Transformer (FP32, batch 4)

| size | context | forward vanilla (ms) | forward compiled (ms) | fwd+bwd+opt vanilla (ms) | fwd+bwd+opt compiled (ms) |
|---|---|---|---|---|---|
| small | 128 | 18.49 ± 0.06 | -- | 57.52 ± 0.19 | -- |
| small | 256 | 18.93 ± 0.31 | -- | 57.87 ± 0.12 | -- |
| small | 512 | 20.26 ± 0.25 | -- | 74.99 ± 0.18 | -- |
| small | 1024 | 41.66 ± 0.02 | -- | 138.67 ± 0.25 | -- |
| medium | 128 | 36.85 ± 0.08 | -- | 112.50 ± 0.18 | -- |
| medium | 256 | 36.74 ± 0.19 | -- | 127.01 ± 1.48 | -- |
| medium | 512 | 54.51 ± 0.04 | -- | 188.21 ± 0.15 | -- |
| medium | 1024 | 118.46 ± 0.17 | -- | 381.52 ± 0.12 | -- |

### FlashAttention-2 vs. PyTorch attention, BF16, batch 1, causal; latency in ms (triton.testing.do_bench). Torch = PyTorch; FA2 = FA2 (Triton fwd + compiled bwd); FA2-full = FA2 (Triton fwd+bwd)

| d | seq len | Torch fwd | Torch bwd | Torch fwd+bwd | FA2 fwd | FA2 bwd | FA2 fwd+bwd | FA2-full fwd | FA2-full bwd | FA2-full fwd+bwd |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 128 | err | err | err | err | err | err | err | err | err |
| 16 | 256 | err | err | err | err | err | err | err | err | err |
| 16 | 512 | err | err | err | err | err | err | err | err | err |
| 16 | 1024 | err | err | err | err | err | err | err | err | err |
| 16 | 2048 | err | err | err | err | err | err | err | err | err |
| 16 | 4096 | err | err | err | err | err | err | err | err | err |
| 16 | 8192 | err | err | err | err | err | err | err | err | err |
| 16 | 16384 | err | err | err | err | err | err | err | err | err |
| 16 | 32768 | err | err | err | err | err | err | err | err | err |
| 16 | 65536 | err | err | err | err | err | err | err | err | err |
| 32 | 128 | err | err | err | err | err | err | err | err | err |
| 32 | 256 | err | err | err | err | err | err | err | err | err |
| 32 | 512 | err | err | err | err | err | err | err | err | err |
| 32 | 1024 | err | err | err | err | err | err | err | err | err |
| 32 | 2048 | err | err | err | err | err | err | err | err | err |
| 32 | 4096 | err | err | err | err | err | err | err | err | err |
| 32 | 8192 | err | err | err | err | err | err | err | err | err |
| 32 | 16384 | err | err | err | err | err | err | err | err | err |
| 32 | 32768 | err | err | err | err | err | err | err | err | err |
| 32 | 65536 | err | err | err | err | err | err | err | err | err |
| 64 | 128 | err | err | err | err | err | err | err | err | err |
| 64 | 256 | err | err | err | err | err | err | err | err | err |
| 64 | 512 | err | err | err | err | err | err | err | err | err |
| 64 | 1024 | err | err | err | err | err | err | err | err | err |
| 64 | 2048 | err | err | err | err | err | err | err | err | err |
| 64 | 4096 | err | err | err | err | err | err | err | err | err |
| 64 | 8192 | err | err | err | err | err | err | err | err | err |
| 64 | 16384 | err | err | err | err | err | err | err | err | err |
| 64 | 32768 | err | err | err | err | err | err | err | err | err |
| 64 | 65536 | err | err | err | err | err | err | err | err | err |
| 128 | 128 | err | err | err | err | err | err | err | err | err |
| 128 | 256 | err | err | err | err | err | err | err | err | err |
| 128 | 512 | err | err | err | err | err | err | err | err | err |
| 128 | 1024 | err | err | err | err | err | err | err | err | err |
| 128 | 2048 | err | err | err | err | err | err | err | err | err |
| 128 | 4096 | err | err | err | err | err | err | err | err | err |
| 128 | 8192 | err | err | err | err | err | err | err | err | err |
| 128 | 16384 | err | err | err | err | err | err | err | err | err |
| 128 | 32768 | err | err | err | err | err | err | err | err | err |
| 128 | 65536 | err | err | err | err | err | err | err | err | err |

### FlashAttention-2 vs. PyTorch attention, FP32, batch 1, causal; latency in ms (triton.testing.do_bench). Torch = PyTorch; FA2 = FA2 (Triton fwd + compiled bwd); FA2-full = FA2 (Triton fwd+bwd)

| d | seq len | Torch fwd | Torch bwd | Torch fwd+bwd | FA2 fwd | FA2 bwd | FA2 fwd+bwd | FA2-full fwd | FA2-full bwd | FA2-full fwd+bwd |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 128 | err | err | err | err | err | err | err | err | err |
| 16 | 256 | err | err | err | err | err | err | err | err | err |
| 16 | 512 | err | err | err | err | err | err | err | err | err |
| 16 | 1024 | err | err | err | err | err | err | err | err | err |
| 16 | 2048 | err | err | err | err | err | err | err | err | err |
| 16 | 4096 | err | err | err | err | err | err | err | err | err |
| 16 | 8192 | err | err | err | err | err | err | err | err | err |
| 16 | 16384 | err | err | err | err | err | err | err | err | err |
| 16 | 32768 | err | err | err | err | err | err | err | err | err |
| 16 | 65536 | err | err | err | err | err | err | err | err | err |
| 32 | 128 | err | err | err | err | err | err | err | err | err |
| 32 | 256 | err | err | err | err | err | err | err | err | err |
| 32 | 512 | err | err | err | err | err | err | err | err | err |
| 32 | 1024 | err | err | err | err | err | err | err | err | err |
| 32 | 2048 | err | err | err | err | err | err | err | err | err |
| 32 | 4096 | err | err | err | err | err | err | err | err | err |
| 32 | 8192 | err | err | err | err | err | err | err | err | err |
| 32 | 16384 | err | err | err | err | err | err | err | err | err |
| 32 | 32768 | err | err | err | err | err | err | err | err | err |
| 32 | 65536 | err | err | err | err | err | err | err | err | err |
| 64 | 128 | err | err | err | err | err | err | err | err | err |
| 64 | 256 | err | err | err | err | err | err | err | err | err |
| 64 | 512 | err | err | err | err | err | err | err | err | err |
| 64 | 1024 | err | err | err | err | err | err | err | err | err |
| 64 | 2048 | err | err | err | err | err | err | err | err | err |
| 64 | 4096 | err | err | err | err | err | err | err | err | err |
| 64 | 8192 | err | err | err | err | err | err | err | err | err |
| 64 | 16384 | err | err | err | err | err | err | err | err | err |
| 64 | 32768 | err | err | err | err | err | err | err | err | err |
| 64 | 65536 | err | err | err | err | err | err | err | err | err |
| 128 | 128 | err | err | err | err | err | err | err | err | err |
| 128 | 256 | err | err | err | err | err | err | err | err | err |
| 128 | 512 | err | err | err | err | err | err | err | err | err |
| 128 | 1024 | err | err | err | err | err | err | err | err | err |
| 128 | 2048 | err | err | err | err | err | err | err | err | err |
| 128 | 4096 | err | err | err | err | err | err | err | err | err |
| 128 | 8192 | err | err | err | err | err | err | err | err | err |
| 128 | 16384 | err | err | err | err | err | err | err | err | err |
| 128 | 32768 | err | err | err | err | err | err | err | err | err |
| 128 | 65536 | err | err | err | err | err | err | err | err | err |

### Nsight Systems summary (per measured step, warm-up excluded via NVTX)

| size | context | fwd NVTX wall (ms) | fwd GPU kernels (ms) | fwd timeit (ms) | top fwd kernel | calls / fwd | top fwd+bwd kernel | matmul % fwd | matmul % train step | softmax (ms/layer) | QK^T + PV (ms/layer) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medium | 1024 | 55.75 | 117.16 | 119.70 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 193 | Kernel2 | 67.8 | 41.4 | 0.744 | 0.819 |
| medium | 128 | 57.16 | 14.83 | 40.37 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage | 48 | Kernel2 | 77.7 | 29.6 | 0.022 | 0.027 |
| medium | 256 | 55.01 | 26.15 | 41.87 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x256x8_stage | 48 | Kernel2 | 78.5 | 30.6 | 0.052 | 0.066 |
| medium | 512 | 54.67 | 52.43 | 55.39 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 169 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 74.1 | 46.6 | 0.205 | 0.226 |
| small | 1024 | 29.75 | 41.03 | 42.70 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 97 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 64.0 | 40.2 | 0.564 | 0.631 |
| small | 128 | 29.03 | 5.36 | 21.48 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 73 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 71.9 | 43.6 | 0.019 | 0.024 |
| small | 256 | 28.99 | 9.40 | 22.22 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 84 | Kernel2 | 74.3 | 37.8 | 0.041 | 0.055 |
| small | 512 | 28.61 | 18.93 | 22.79 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 61 | Kernel2 | 71.1 | 49.0 | 0.155 | 0.178 |

### Top CUDA kernels in the forward phase (small_512)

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

### Top CUDA kernels in the backward phase (small_512)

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

### Top CUDA kernels in the optimizer step phase (small_512)

| kernel | ms / step | calls / step | % of phase | matmul |
|---|---|---|---|---|
| vectorized_elementwise_kernel [AUnaryFunctor] | 2.057 | 666 | 38.4 |  |
| vectorized_elementwise_kernel [CUDAFunctor] | 1.773 | 555 | 33.1 |  |
| vectorized_elementwise_kernel [FillFunctor] | 0.487 | 222 | 9.1 |  |
| vectorized_elementwise_kernel [BinaryFunctor] | 0.386 | 111 | 7.2 |  |
| vectorized_elementwise_kernel [pow_tensor_scalar_kernel_impl] | 0.338 | 111 | 6.3 |  |
| vectorized_elementwise_kernel [sqrt_kernel_cuda] | 0.317 | 111 | 5.9 |  |

### Top CUDA kernels in the forward backward phase (small_512)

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

### Size of one residual-stream activation tensor (batch 4) = 4 · T · d_model · 4 bytes

| size | context | elements | FP32 size (MiB) |
|---|---|---|---|
| small | 128 | 393216 | 1.50 |
| small | 256 | 786432 | 3.00 |
| small | 512 | 1572864 | 6.00 |
| small | 1024 | 3145728 | 12.00 |
| medium | 128 | 524288 | 2.00 |
| medium | 256 | 1048576 | 4.00 |
| medium | 512 | 2097152 | 8.00 |
| medium | 1024 | 4194304 | 16.00 |
