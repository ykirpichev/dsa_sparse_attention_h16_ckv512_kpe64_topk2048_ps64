# Shape-only dispatch as default (DensityCache removed)

Follow-up to `../density_cache_vs_shape_dispatch/REPORT.md`. `kernel.cu` now
dispatches H=16 workloads to CTA-per-t when `T >= 8` (`CTA_PER_T_MIN_T`), else
legacy. Removed: `DensityCache`, `mla_count_valid_sparse_kernel`,
`CTA_PER_T_DENSITY_MIN_AVG`, the `MLA_*` debug env vars and the matching
`scripts/run_modal.py` flags. No host sync or cross-call state on the hot path.

`full_bench.log` — `modal run scripts/run_modal.py` on B200 (2026-11-29),
warmup=3, iterations=100, num_trials=5:

- 23/23 PASSED, max abs_err 1.56e-2
- Sum of latencies 0.704 ms (cache-ON submission: 0.720 ms; T>=8 A/B: 0.697 ms)
