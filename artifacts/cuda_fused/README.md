# CUDA fused: single-launch cluster kernel (`solution/cuda_fused/`)

A CUDA version of the fused Triton kernel (`solution/triton/kernel.py::run_fused`
on the `readable` branch). The previous submission stays unchanged in
`solution/python/`, and `config.toml` still selects it.

| file | |
|---|---|
| `mla_fused.cuh` | the kernel (`fused_kernel<Cfg, G>`), configs `CfgWide` / `CfgDense`, launch helpers |
| `binding.cu` | Torch extension: shape-only config choice, `run` |
| `solution.py` | JIT-compiles `binding.cu` for sm_100a; DPS entry `run` |

To benchmark or submit it, add `source_dir = "cuda_fused"` under `[build]` in
`config.toml` (`language = "python"` and `entry_point = "solution.py::run"`
stay the same), then use `scripts/run_modal.py` / `scripts/pack_solution.py`
as usual.

## Result (`compare_clean.json`, Modal B200, contest timer: 5 warmup, 50 iters, CUPTI)

| | sum of 23 | mean | geomean vs Triton fused | faster than Triton on |
|---|---:|---:|---:|---:|
| previous CUDA submission (`solution/python`) | 703.4 us | 30.6 us | 2.57x | 1 / 23 |
| Triton fused (`readable` branch) | 199.6 us | 8.68 us | 1.00x | - |
| **CUDA fused (`solution/cuda_fused`)** | **184.4 us** | **8.02 us** | **0.923x** | **18 / 23** |

All 23 workloads PASS with max abs error 1.56e-2, the same as both baselines.
Against the previous submission the geomean is 0.36x (2.8x faster; up to 6.4x on dense calls).

## Design

Same plan as the Triton kernel: one launch, 16 CTAs per token, keys split by
stride, and a direct path for short tokens. What differs:

* The 16 CTAs of a token are one thread-block cluster. Partials (bf16) go
  CTA-to-CTA over DSMEM, and a hardware cluster barrier replaces Triton's
  global spin counter. There is no residency hazard: any T is correct, and
  extra clusters queue.
* Config choice uses the shape only: `CfgWide` (32-key tiles x3, 1 CTA/SM)
  while T <= 7, the co-resident 16-CTA cluster count on B200; `CfgDense`
  (32-key tiles x2, 2 CTAs/SM, receive buffer in Q) otherwise.

Lessons measured on B200 (details in the header of `mla_fused.cuh`):
divergent select chains cost ~2 us; shared-memory fp32 `atomicAdd` is a CAS
spin loop on sm_100a; ldmatrix (~96 cycles) -> mma.sync (~21 cycles) latency
dominates unless the loops are unrolled with the loads issued ahead; and the
real dense calls mix one 1000-2048-key token with short ones, so that token
sets the time. TMA bulk gathers, pulling partials over DSMEM and fp32 remote
stores were all slower.
