# Kernel comparison on `main` (B200)

Every implementation in `solution/` measured on the 23 contest workloads, on the same B200 (Modal) and the same code. See `solution/README.md` for what each one is.

## Findings

- **Everything is correct.** All five packed solutions pass 23 / 23 in the contest harness (atol 0.05 /
  rtol 1e-2). All six kernels stay within 1.4e-2 of the fp32 reference in the CUPTI run. TileLang and
  ThunderKittens also pass the T = 1..20 stale-partial stress check.
- **The two runs agree.** Sums are within 1 % between the direct CUPTI timer and the contest harness
  (CUDA submission 465.5 / 467.9 us, CUDA fused 185.3 / 184.8 us), so the harness was not falling back
  to CUDA-event timing. They also match the earlier measurements (`../kernel_cleanup/`: 466 us,
  `../cuda_fused/`: 184.4 us).
- **CUDA fused is the fastest kernel: 2.5x the submission** (185 vs 466 us, geomean 0.47x) and
  fastest on 15 / 23. Its lead is on the dense T = 6..8 calls (8-12 us vs 24-38 us) and on T = 2 calls
  with a long token (`9f3f891b`, `05f6de65`: 6 us vs 19-23 us).
- **Triton fused is about 6 % behind CUDA fused** (196 us) and wins 7 / 23. Those are mostly short
  T = 2 / T = 6 calls with 17-63 keys per token, where CUDA fused pays for the cluster exchange
  (its `DIRECT_MAX` = 32 sends 33-64-key tokens down the split path).
- **The submission (`solution/python`, selected in `config.toml`) is fastest on only 1 / 23.**
- Triton `run` (the 1:1 port of the old density-gated dispatcher) is 2.8x slower than the submission:
  it is the literal port (16-row tiles, no load pipelining, eager launches, no CUDA graph). `run_tuned`
  (per-token kernel, 64-row tiles, 3 stages, graph replay, shape-only) is 0.72x.
- ThunderKittens and TileLang are 4-6x slower than the submission and 10-12x slower than CUDA fused. Both
  have a 45-78 us floor even at T = 1: element-wise gathers and no sparse/online-softmax primitive
  (see `docs/frameworks/index.html`).

Suggested next step: switch `config.toml` to `source_dir = "cuda_fused"`. The data above already
covers it, so the only extra work is a full `scripts/run_modal.py` pass on the packed submission.

## 1. All six kernels, CUPTI timer (`frameworks_main.json`)

NVIDIA B200, Triton 3.7.0, TileLang 0.1.15. One container, every kernel on the same inputs; median of 50 calls after 3 warmup, L2 flushed before each call. Errors are max |out - ref| against the fp32 PyTorch reference.

| kernel | sum of 23 (us) | geomean vs CUDA submission | fastest on | max abs err | failures |
|---|---:|---:|---:|---:|---:|
| CUDA submission | 465.5 | 1.00x | 1 / 23 | 1.17e-02 | 0 |
| CUDA fused | 185.3 | 0.48x | 15 / 23 | 1.33e-02 | 0 |
| Triton fused | 195.7 | 0.50x | 7 / 23 | 1.17e-02 | 0 |
| Triton tuned | 280.3 | 0.71x | 0 / 23 | 1.17e-02 | 0 |
| ThunderKittens | 1839.2 | 4.89x | 0 / 23 | 1.17e-02 | 0 |
| TileLang | 2159.8 | 5.90x | 0 / 23 | 1.17e-02 | 0 |

Lower is better for time and the geomean ratio.

Per workload (median us; bold = fastest):

| workload | T | valid keys / token (max) | CUDA submission | CUDA fused | Triton fused | Triton tuned | ThunderKittens | TileLang |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `0c23b10c` | 1 | 2 | 3.6 | **3.6** | 4.0 | 5.4 | 45.2 | 77.7 |
| `9d4a5f21` | 2 | 18 | 4.5 | 4.1 | **4.0** | 5.3 | 48.9 | 77.5 |
| `fc85411e` | 2 | 17 | 4.4 | 4.3 | **4.1** | 5.5 | 50.2 | 78.4 |
| `f77df5ce` | 2 | 19 | **4.1** | 4.4 | 4.2 | 5.5 | 50.7 | 76.7 |
| `0a63b87b` | 2 | 63 | 6.2 | 5.7 | **4.8** | 5.8 | 63.1 | 77.9 |
| `b7668cfd` | 2 | 52 | 6.4 | 5.8 | **4.8** | 5.6 | 61.8 | 75.6 |
| `e6b849f2` | 2 | 92 | 8.2 | **5.8** | 6.5 | 8.4 | 73.8 | 77.3 |
| `9f3f891b` | 2 | 288 | 19.3 | **6.0** | 8.0 | 17.0 | 65.2 | 82.2 |
| `05f6de65` | 2 | 337 | 23.0 | **6.1** | 8.2 | 19.8 | 65.5 | 83.5 |
| `68d6817d` | 6 | 32 | 9.6 | 4.8 | **4.4** | 10.5 | 52.5 | 77.6 |
| `ddfa9e34` | 6 | 1639 | 24.7 | **10.4** | 10.9 | 14.3 | 96.2 | 104.8 |
| `d57eb9e1` | 6 | 2013 | 31.6 | **10.2** | 11.1 | 14.7 | 103.9 | 110.4 |
| `38389961` | 7 | 1089 | 23.8 | **9.0** | 10.8 | 14.7 | 84.5 | 97.2 |
| `ae4219a9` | 7 | 2048 | 28.2 | **10.8** | 11.0 | 14.6 | 105.2 | 113.4 |
| `2207f0fd` | 7 | 2011 | 34.7 | **10.2** | 11.0 | 14.9 | 103.3 | 111.9 |
| `4c46a94b` | 8 | 1002 | 23.8 | **8.0** | 8.8 | 14.4 | 78.9 | 95.4 |
| `385742b2` | 8 | 1044 | 24.1 | **9.6** | 11.3 | 14.4 | 85.8 | 95.5 |
| `232ed014` | 8 | 1091 | 24.7 | **9.8** | 11.0 | 14.5 | 85.7 | 94.8 |
| `7a389715` | 8 | 1641 | 25.1 | 11.3 | **11.2** | 14.6 | 98.0 | 102.8 |
| `02d6ae9c` | 8 | 2048 | 29.6 | **11.1** | 11.3 | 14.9 | 104.8 | 112.2 |
| `78b2e11c` | 8 | 2048 | 30.5 | **11.0** | 11.1 | 14.6 | 104.4 | 112.5 |
| `5096e459` | 8 | 1986 | 37.2 | 11.8 | **11.7** | 15.2 | 106.3 | 110.5 |
| `564007ac` | 8 | 2048 | 38.4 | **11.5** | 11.6 | 15.4 | 105.2 | 113.8 |

Stress check (`tw.stress`: T = 1..20, back-to-back calls on the same buffers, with and without scattered padding, to catch a merge reading a stale partial):

- tilelang-g16-b128: max out err 3.93e-03, max LSE err 6.68e-06
- thunderkittens: max out err 5.19e-03, max LSE err 7.63e-06

## 2. Contest harness (`compare_all_main.json`)

flashinfer-bench `Benchmark` with 5 warmup, 50 iterations, 1 trial, atol 0.05 / rtol 1e-2, each solution packed as it would be submitted. This is the contest's own pass/fail and timer.

| solution | passed | sum of 23 (us) | geomean vs CUDA submission | max abs err |
|---|---:|---:|---:|---:|
| CUDA submission | 23 / 23 | 467.9 | 1.00x | 7.81e-03 |
| CUDA fused | 23 / 23 | 184.8 | 0.47x | 1.56e-02 |
| Triton fused | 23 / 23 | 196.5 | 0.50x | 1.56e-02 |
| Triton tuned | 23 / 23 | 286.3 | 0.72x | 1.56e-02 |
| Triton (CUDA port) | 23 / 23 | 1472.8 | 2.77x | 1.56e-02 |

