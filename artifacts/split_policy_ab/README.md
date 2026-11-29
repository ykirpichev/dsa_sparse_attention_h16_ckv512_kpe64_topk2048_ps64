# Split-K policy: legacy G=16 replaces CTA-per-t for T < 28

Follow-up to `../shape_dispatch_default/README.md` (2026-11-29, Modal B200).

## Finding

Every workload's `sparse_indices` rows are valid-prefix (all `>= 0` entries
first, then `-1`), and T>=6 workloads mix one or two long tokens
(1000-2048 valid rows) with many short ones. Latency tracks the longest
token, not average density. Before this change:

- T=6 (`T*H = 96`) already used legacy split-K G=16 (128-row slices): 0.025 ms.
- T=7/8 (`T*H = 112/128`) got G=4 (512-row slices) or CTA-per-t: ~0.050 ms,
  flat regardless of density.

Splitting every under-filled legacy grid 16 ways spreads the long token
across CTAs. Empty slices exit after the index prescan, so the extra
splits cost almost nothing.

## Change (`solution/python/kernel.cu`)

- `pick_split_G`: `[64, 443]` base CTAs -> G=16 (was G=2/4/16 by tier).
- `CTA_PER_T_MIN_T`: 8 -> 28. That's the T where `T*H >= 444` and legacy
  stops splitting. Behaviour for T>=28 is unchanged.

## A/B (`round1.log`, `round1.json`; same container, fresh process per config)

`scripts/run_modal_ab.py` with a temporary env override (since removed):

| Config | Sum (ms) |
|---|---:|
| base (old default) | 0.7033 |
| L16: CPT off, G=16 for T>=4 | **0.4683** |
| L32: CPT off, G=32 for T>=4 | 0.4690 |
| L16all: CPT off, G=16 for all T | 0.4777 |
| base2 (drift check) | 0.7036 |

L32 wins slightly on a few T=8 workloads but loses on `68d6817d`
(0.010 -> 0.014). L16all helps the two long-token T=2 workloads but adds
~3.5 us reducer cost to every tiny T=1/2 workload, so it loses net.

Per T (base -> L16):

| T | n | base | L16 | speedup |
|--:|--:|--:|--:|--:|
| 1 | 1 | 0.0035 | 0.0035 | 1.00x |
| 2 | 8 | 0.0758 | 0.0760 | 1.00x |
| 6 | 3 | 0.0669 | 0.0670 | 1.00x |
| 7 | 3 | 0.1484 | 0.0863 | 1.72x |
| 8 | 8 | 0.4087 | 0.2355 | 1.74x |

## Confirmation (`full_bench.log`)

`modal run scripts/run_modal.py` on the final code: 23/23 PASSED, max
abs_err 1.56e-2, sum of latencies **0.467 ms** (previous default 0.704 ms,
submitted cache-ON build 0.720 ms).
