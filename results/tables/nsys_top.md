**Nsight Systems: the kernel with the most GPU time**

| size | context | top fwd kernel | launches / fwd | top fwd+bwd kernel |
|---|---|---|---|---|
| small | 128 | xmma_gemm tn 64x64x8 | 73 | xmma_gemm tn 64x64x8 |
| small | 256 | xmma_gemm tn 64x64x8 | 84 | xmma_gemm tn 64x64x8 |
| small | 512 | xmma_gemm tn 128x128x8 | 61 | cutlass simt_sgemm 256x128 nt |
| small | 1024 | xmma_gemm tn 128x128x8 | 97 | xmma_gemm tn 128x128x8 |
| medium | 128 | xmma_gemm tn 128x64x8 | 48 | cutlass simt_sgemm 256x128 nn |
| medium | 256 | xmma_gemm tn 64x256x8 | 48 | cutlass simt_sgemm 256x128 nn |
| medium | 512 | xmma_gemm tn 128x128x8 | 169 | xmma_gemm tn 128x128x8 |
| medium | 1024 | xmma_gemm tn 128x128x8 | 193 | xmma_gemm tn 128x128x8 |
