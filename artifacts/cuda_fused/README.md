# CUDA port of the fused Triton kernel (`run_fused`)

`solution/python/mla_fused.cuh` + host dispatch in `kernel.cu` (`run_fused`,
`solution.py::run_fused`). Same plan as Triton `kernel.py::_fused` (one
launch, 16 CTAs per token, keys split by stride, direct path for short
tokens), rebuilt around thread-block clusters: partials go CTA-to-CTA over
DSMEM and a hardware cluster barrier replaces the global spin counter.

## Final result (`final.log`, Modal B200, official timer: 5 warmup, 50 iters, CUPTI)

| | mean | geomean vs Triton fused | faster than Triton on |
|---|---:|---:|---:|
| old CUDA submission (`run`) | 30.6 us | 2.60x | 1 / 23 |
| Triton fused (`readable` branch) | 8.59 us | 1.00x | - |
| **CUDA fused (`run_fused`)** | **8.08 us** | **0.938x** | **16 / 23** |

All 23 workloads PASS, max abs error 1.56e-2, the same as both baselines.
Against the old submission this is a geomean of 0.36x (up to 6x faster on dense calls).

Still slower: 2-token calls with 33-63 keys (`0a63b87b`, `b7668cfd`, ~0.6 us) and
`68d6817d` (0.4 us), all on the direct path; T=8 calls with a 2048-key token are
within ±0.5 us.

## Config choice (shape-only, no data inspection)

`kernel.cu` compiles three configs into separate namespaces:

| cfg | tiles | CTAs/SM | co-resident 16-CTA clusters |
|---|---|---|---|
| 0 | 16 keys x 3 | 2 | 14 |
| 1 | 32 keys x 3 | 1 | 7 |
| 2 | 32 keys x 2, recv buffer in Q | 2 | 14 |

Auto: cfg 1 when `T <= 7` (every cluster fits at once), else cfg 2.
`round4.log` has all three configs on all workloads; the policy is within 1% of the best-of-three oracle.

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

Tools: `scripts/compare_fused.py` (official-timer A/B), `scripts/fused_probe.py`
(synthetic shapes, CUPTI, per-phase `%globaltimer` marks), `scripts/mma_bench.py`,
`scripts/fused_sass.py`, `scripts/inspect_workloads.py`.
