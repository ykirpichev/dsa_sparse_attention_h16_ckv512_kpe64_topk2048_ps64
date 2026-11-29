# CUDA fused: single-launch cluster kernel (`solution/cuda_fused/`)

The previous submission stays as it was in `solution/python/` (multi-kernel
CUDA, `config.toml` still points there). The new version is a self-contained
solution in `solution/cuda_fused/`:

| file | |
|---|---|
| `mla_fused.cuh` | the kernel (`fused_kernel<Cfg, G>`), configs `CfgWide` / `CfgDense`, launch helpers |
| `binding.cu` | Torch extension: shape-only config choice, `run`, `run_choice`, `info` |
| `solution.py` | JIT-compiles `binding.cu` for sm_100a; DPS entry `run` |

Same plan as the Triton `kernel.py::_fused` (one launch, 16 CTAs per token,
keys split by stride, direct path for short tokens), rebuilt around
thread-block clusters: partials go CTA-to-CTA over DSMEM, and a hardware
cluster barrier replaces the global spin counter.

### Using it

    modal run scripts/run_modal.py --source-dir cuda_fused     # contest-style benchmark
    python scripts/pack_solution.py --source-dir cuda_fused    # solution.json from it
    modal run scripts/compare_fused.py                         # previous CUDA vs fused vs Triton

To submit it, set `source_dir = "cuda_fused"` under `[build]` in config.toml
(`language = "python"`, `entry_point = "solution.py::run"` stay the same).

## Final result (`compare_clean.log`, Modal B200, official timer: 5 warmup, 50 iters, CUPTI)

| | mean | geomean vs Triton fused | faster than Triton on |
|---|---:|---:|---:|
| previous CUDA submission (`solution/python`) | 30.6 us | 2.57x | 1 / 23 |
| Triton fused (`readable` branch) | 8.68 us | 1.00x | - |
| **CUDA fused (`solution/cuda_fused`)** | **8.02 us** | **0.923x** | **18 / 23** |

All 23 workloads PASS with max abs error 1.56e-2, the same as both baselines.
Against the previous submission the geomean is 0.36x (2.8x faster; up to 6.4x on dense calls).
`final.log` is the same measurement from before the cleanup (0.938x, 16/23).

Still slower than Triton: the 2-token calls with 33-63 keys (`0a63b87b`, `b7668cfd`,
~0.4 us) and `68d6817d` (0.4 us), all on the direct path. Two T=8 calls with a
2048-key token are within 0.4 us.

## Config choice (shape-only, no data inspection)

| config | tiles | CTAs/SM | co-resident 16-CTA clusters |
|---|---|---|---|
| `CfgWide` | 32 keys x 3 | 1 | 7 |
| `CfgDense` | 32 keys x 2, receive buffer in Q | 2 | 14 |

`binding.cu` uses `CfgWide` while `T` is at most its co-resident cluster count
(7 on B200), and `CfgDense` otherwise. Any T is correct, because extra
clusters queue. `round4.log` has the three candidate configs measured during
development (c0, a 16-key x3 2-CTA/SM config, was dropped); the policy is
within 1% of the best-of-three oracle.

## How it got there (probe logs here)

| step | effect |
|---|---|
| round1: straight port, pull merge over DSMEM | correct, 0.57x old CUDA, 7-8 us floor |
| push bf16 partials (16 B `st.shared::cluster`) + branch-free quad transpose | -2 us everywhere (divergent select chains were the cost) |
| direct path, dedicated receive buffer, one cluster barrier | small calls 4-5 us |
| `inspect_workloads.py` | real dense calls = one 1000-2048-key token + short ones |
| shared-memory fp32 `atomicAdd` -> per-k-split partials | it was `ATOMS.CAST.SPIN` |
| unrolled score/PV, ldmatrix issued ahead (`mma_bench.py`: ldmatrix 96 cyc, mma 21 cyc) | per-tile cost ~3x lower |
| 32-key tiles, configs by T | final |

Tried and dropped: TMA bulk gather (slower than cp.async here), fp32 or 8 B DSMEM
pushes, pulling partials over DSMEM, and a 64-key tile at 1 CTA/SM (good on mixed
calls, bad on uniform T=8).

Development logs: `round*.log` and `probe*.log`, written by earlier versions of
the scripts (the per-phase `%globaltimer` marks were removed in the cleanup).

Tools: `scripts/compare_fused.py` (official-timer A/B of the three solutions),
`scripts/fused_probe.py` (synthetic shapes, CUPTI, fp32 reference),
`scripts/mma_bench.py` (mma.sync / ldmatrix / barrier latency),
`scripts/fused_sass.py` (SASS dump), `scripts/inspect_workloads.py`
(index-row layout of the contest workloads).
