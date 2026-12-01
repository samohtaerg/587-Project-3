**Nsight Systems: time per measured step (warm-up excluded via NVTX); GEMM % is the share of GPU kernel time spent in matrix multiplication**

| size | context | fwd NVTX range (ms) | fwd GPU busy (ms) | fwd timeit (ms) | GEMM % fwd | GEMM % train step | softmax (ms/layer) | PV matmul (ms/layer) |
|---|---|---|---|---|---|---|---|---|
| small | 128 | 28.30 | 5.36 | 21.48 | 71.9 | 51.9 | 0.019 | 0.010 |
| small | 256 | 30.20 | 9.42 | 22.22 | 74.4 | 61.6 | 0.042 | 0.022 |
| small | 512 | 29.36 | 18.88 | 22.79 | 71.2 | 63.7 | 0.154 | 0.052 |
| small | 1024 | 43.24 | 40.92 | 42.70 | 64.2 | 60.7 | 0.558 | 0.176 |
| medium | 128 | 56.06 | 14.84 | 40.37 | 77.7 | 53.4 | 0.022 | 0.012 |
| medium | 256 | 56.25 | 26.06 | 41.87 | 78.5 | 63.0 | 0.052 | 0.023 |
| medium | 512 | 57.22 | 52.45 | 55.39 | 74.3 | 66.3 | 0.203 | 0.063 |
| medium | 1024 | 120.52 | 116.90 | 119.70 | 68.0 | 64.2 | 0.736 | 0.220 |
