**Vanilla vs. torch.compile'd Transformer (FP32, batch 4)**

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
