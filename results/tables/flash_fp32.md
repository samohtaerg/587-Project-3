**FlashAttention-2 vs. PyTorch attention, FP32, batch 1, causal; latency in ms (triton.testing.do_bench). Torch = PyTorch; FA2 = FA2 (Triton fwd + compiled bwd); FA2-full = FA2 (Triton fwd+bwd)**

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
