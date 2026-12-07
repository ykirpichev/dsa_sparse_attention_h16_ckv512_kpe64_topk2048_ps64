# kernel.cu cleanup: B200 A/B

`solution/python/kernel.cu` was trimmed from 2092 to about 1600 lines (dead
split-K variants, profiling macros and diagnostics removed, host side
restructured) with no change to dispatch policy or kernels.

`modal run scripts/run_modal.py` on Modal B200 (2026-11-29), warmup=3,
iterations=100, num_trials=5. Both runs were launched at the same time on
separate containers: "before" is commit b75b2d9, "after" is the cleanup.

- before: 23/23 PASSED, sum of latencies 0.465 ms
- after:  23/23 PASSED, sum of latencies 0.466 ms, max abs_err 1.56e-02
- after, vs the PyTorch reference: 151.0x in aggregate (reference sum 70.38 ms)

| workload | before (ms) | after (ms) | after speedup vs PyTorch | after abs_err |
|---|---:|---:|---:|---:|
| `0c23b10c` | 0.004 | 0.004 | 355.74x | 1.95e-03 |
| `9d4a5f21` | 0.004 | 0.004 | 391.15x | 9.77e-04 |
| `b7668cfd` | 0.006 | 0.006 | 268.08x | 3.91e-03 |
| `0a63b87b` | 0.006 | 0.006 | 268.98x | 3.91e-03 |
| `05f6de65` | 0.023 | 0.023 | 74.73x | 3.91e-03 |
| `fc85411e` | 0.004 | 0.004 | 383.47x | 1.95e-03 |
| `e6b849f2` | 0.008 | 0.008 | 207.51x | 1.95e-03 |
| `9f3f891b` | 0.019 | 0.019 | 88.45x | 1.95e-03 |
| `f77df5ce` | 0.004 | 0.004 | 381.85x | 3.91e-03 |
| `385742b2` | 0.024 | 0.024 | 176.75x | 1.56e-02 |
| `4c46a94b` | 0.024 | 0.024 | 179.89x | 7.81e-03 |
| `38389961` | 0.024 | 0.024 | 160.65x | 3.91e-03 |
| `02d6ae9c` | 0.030 | 0.030 | 142.90x | 7.81e-03 |
| `ddfa9e34` | 0.025 | 0.025 | 134.69x | 3.91e-03 |
| `78b2e11c` | 0.031 | 0.031 | 138.32x | 3.91e-03 |
| `68d6817d` | 0.010 | 0.010 | 334.99x | 7.81e-03 |
| `564007ac` | 0.038 | 0.038 | 112.16x | 3.91e-03 |
| `ae4219a9` | 0.028 | 0.028 | 137.89x | 3.91e-03 |
| `232ed014` | 0.024 | 0.024 | 175.07x | 7.81e-03 |
| `7a389715` | 0.026 | 0.026 | 164.39x | 3.91e-03 |
| `5096e459` | 0.037 | 0.037 | 115.23x | 3.91e-03 |
| `d57eb9e1` | 0.032 | 0.032 | 109.25x | 7.81e-03 |
| `2207f0fd` | 0.034 | 0.035 | 113.85x | 7.81e-03 |
