**Peak allocated memory of the small model (torch.cuda.max_memory_allocated during the measured step)**

| context | forward peak FP32 (MiB) | train step peak FP32 (MiB) | forward peak BF16 (MiB) | train step peak BF16 (MiB) |
|---|---|---|---|---|
| 128 | 550 | 2286 | 797 | 2309 |
| 256 | 587 | 3134 | 809 | 2898 |
| 512 | 747 | 5199 | 928 | 4343 |
