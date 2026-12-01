**Nsight Systems summary (per measured step, warm-up excluded via NVTX)**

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
