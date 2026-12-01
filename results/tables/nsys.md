**Nsight Systems summary (per measured step, warm-up excluded via NVTX)**

| size | context | fwd NVTX wall (ms) | fwd GPU kernels (ms) | fwd timeit (ms) | top fwd kernel | calls / fwd | top fwd+bwd kernel | matmul % fwd | matmul % train step | softmax (ms/layer) | QK^T + PV (ms/layer) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medium | 1024 | 120.52 | 116.90 | 119.70 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 193 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 68.0 | 64.2 | 0.736 | 0.817 |
| medium | 128 | 56.06 | 14.84 | 40.37 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage | 48 | Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nn_align1> | 77.7 | 53.4 | 0.022 | 0.027 |
| medium | 256 | 56.25 | 26.06 | 41.87 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x256x8_stage | 48 | Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nn_align1> | 78.5 | 63.0 | 0.052 | 0.065 |
| medium | 512 | 57.22 | 52.45 | 55.39 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 169 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 74.3 | 66.3 | 0.203 | 0.225 |
| small | 1024 | 43.24 | 40.92 | 42.70 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 97 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 64.2 | 60.7 | 0.558 | 0.628 |
| small | 128 | 28.30 | 5.36 | 21.48 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 73 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 71.9 | 51.9 | 0.019 | 0.024 |
| small | 256 | 30.20 | 9.42 | 22.22 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 84 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize64x64x8_stage3 | 74.4 | 61.6 | 0.042 | 0.055 |
| small | 512 | 29.36 | 18.88 | 22.79 | sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x128x8_stag | 61 | Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nt_align1> | 71.2 | 63.7 | 0.154 | 0.177 |
