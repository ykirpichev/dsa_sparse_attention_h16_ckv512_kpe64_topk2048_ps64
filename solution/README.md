# Implementations

`config.toml` selects `solution/python` (the submission). The others are side-by-side
ports of the same operator, kept for comparison. All of them were measured together, on
the same B200 and the same code, in `artifacts/kernels_comparison/README.md`.

| dir | entry | what it is | numbers |
|---|---|---|---|
| `python/` | `solution.py::run` | CUDA submission: legacy grid, split-K, CTA-per-token, CUDA graph cache | `artifacts/kernel_cleanup/README.md` |
| `cuda_fused/` | `solution.py::run` | single-launch CUDA kernel, one 16-CTA cluster per token, DSMEM merge | `artifacts/cuda_fused/README.md` |
| `triton/` | `kernel.py::run`, `run_tuned`, `run_fused` | Triton port of the CUDA dispatcher (`run`, `run_tuned`) and the single-launch fused kernel (`run_fused`) | `artifacts/triton_*.json`, `docs/index.html` |
| `tilelang/` | `solution.py::kernel` | TileLang port of `run_fused`: partial kernel + merge kernel, graph-replayed | `artifacts/frameworks_*.json`, `docs/frameworks/index.html` |
| `tk/` | `solution.py::kernel` | ThunderKittens port; tcgen05 score MMA, the rest plain CUDA. Needs headers in `/opt/ThunderKittens` (not in the contest image) | same as TileLang |

To benchmark `cuda_fused` through the contest harness, set `source_dir = "cuda_fused"`
under `[build]` in `config.toml`. The Triton, TileLang and ThunderKittens ports are
driven by their own Modal scripts:

- `modal run scripts/compare_cuda_triton.py`: CUDA vs Triton through flashinfer-bench
- `modal run scripts/profile_triton.py`: Triton config sweep and Triton version sweep (`triton_profile_worker.py`)
- `modal run scripts/profile_frameworks.py`: CUDA, Triton fused, TileLang and ThunderKittens on the same workloads (`frameworks_worker.py`)
- `python scripts/build_triton_report.py`: rebuilds `docs/index.html` from the artifacts

These ports and their artifacts come from the `readable` branch. There, `kernel.cu` was
split into `mla_common.cuh` / `mla_legacy.cuh` / `mla_cta.cuh`, and dispatch used the
density pre-scan (`avg >= 210`). The Triton `run` / `run_tuned` dispatcher still follows
that older rule, not main's shape-only policy (legacy split-K G=16, CTA-per-token at
T >= 28). The source links in `docs/` point at `readable`, so they match the code that
was measured.
