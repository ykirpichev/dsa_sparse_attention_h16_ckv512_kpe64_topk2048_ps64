# DSA Sparse Attention: Process Write-Up

Author: Yury Kirpichev / Team Wombat  
Track: `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64`  
Submission tags: `submission-v1`, `submission-final`, `submission-final-v2`  
Solution: `wombat_dsa_sparse_mla_sm100a_final`

The kernel design and results below describe the current `main`. The
chronology, the contest-era measurements and the post-deadline note are
kept as history; the code at the last submission is tag
`submission-final-v2`.

## Headline Summary


| Field             | Value                                                                                                                                                             |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Track             | `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64`                                                                                                             |
| Hardware          | NVIDIA B200 / `sm_100a` (BF16, FP32 LSE)                                                                                                                          |
| Code              | `main` (last submission: `submission-final-v2`, commit `de475b9`)                                                                                                 |
| Workloads         | 23 / 23, `abs_err <= 1.56e-2`                                                                                                                                     |
| vs PyTorch ref    | 151.0x aggregate (0.466 ms vs 70.38 ms; `scripts/run_modal.py`, `artifacts/kernel_cleanup/README.md`)                                                             |
| vs FlashInfer     | not remeasured on `main`; 14.18x at `submission-final-v2` (0.719 ms vs 6.793 ms)                                                                                  |
| Aggregate latency | 0.466 ms (0.719 ms at `submission-final-v2`)                                                                                                                      |
| Latency band      | 0.004 ms - 0.038 ms                                                                                                                                               |
| Source files      | `solution/python/solution.py`, `solution/python/kernel.cu` (alternative: `solution/cuda_fused/`)                                                                  |
| Methodology       | Agent-assisted (Cursor + LLM agents); all decisions and commits owned by the human author. See "AI / Agent-Assisted Development Disclosure" after the References. |


## Problem, Constraints, and Development Method

The goal of this submission was to implement the DSA sparse MLA attention
operator for the MLSys 2026 FlashInfer AI Kernel Generation Contest on NVIDIA
B200 / `sm_100a`. The operator receives per-token query tensors
`q_nope` and `q_pe`, compressed KV caches `ckv_cache` and `kpe_cache`, and
`TOPK=2048` sparse indices. It writes a BF16 output tensor and FP32 log-sum-exp
tensor in destination-passing style. The practical challenge was not only to
implement the mathematical attention computation, but to make it competitive
on the contest workload distribution, where many shapes are small enough that
launch overhead, occupancy, memory scheduling, and sparse-index density are
as important as raw arithmetic throughput.

The work followed an experiment-driven loop. Each optimization was introduced
on a branch or phase, benchmarked on Modal B200 where possible, and either
kept, refined, or reverted. This produced a history with both positive and
negative results. The negative results were useful: they established that some
apparently natural ideas, such as head tiling, wider value prefetching, full
warp specialization, and Blackwell UMMA for this shape, did not fit the
operator's actual bottleneck. The final code therefore reflects a sequence of
measured decisions rather than a single monolithic kernel rewrite.

The development was **agent-assisted**: Cursor with LLM coding agents was
used as a pair-programming and refactoring tool. All design decisions,
benchmarks, correctness checks, and commits were owned by the human author;
agent output was treated as a draft to be validated against measured B200
results. Full disclosure is in the "AI / Agent-Assisted Development
Disclosure" section after the References.

The baseline work set up the evaluation harness and correctness contract: a
FlashInfer/PyTorch reference comparison flow, a Triton/PyTorch baseline,
then a CUDA + PyTorch extension targeting B200 with simple per-`(T,H)`
sparse attention. Stage 1/2 added packed BF16 stores, fused normalization,
and a fused online-softmax structure. The kernel was already faster than
the Python reference, but small launch grids and long traces left clear
performance on the table.

Three design principles survived to the final solution. **(1) Reduce
repeated HBM traffic.** Earlier versions read the compressed value cache
more than once; `v5_fused` collapsed logit, softmax, and value accumulation
into a single-pass online-softmax K loop that consumes each sparse KV tile
exactly once. **(2) BF16 only at the output boundary.** Storing
intermediate logits or split-K partials in BF16 caused intermittent
abs-error spikes; the final split-K path therefore uses FP32 partial
buffers and converts to BF16 only on the final write. **(3) Treat the
workload set as shape families, not one regime.** The kernel keeps three
correct paths - legacy per-`(T,H)` grid, split-K for underfilled grids,
and a CTA-per-token path that batches all 16 heads in one CTA - and picks
one from the input shapes alone. Every path recomputes the output and LSE
from the current input tensors on every call.

## Chronological Optimization Story

The repo history clusters into nine phases (kept in green, reverted in red):

```mermaid
flowchart LR
    P0[Phase 0<br/>Baselines and<br/>Modal harness]
    P1[Phase 1<br/>CUDA stages 1-3:<br/>cp.async, fused softmax]
    P2[Phase 2<br/>Negative results:<br/>head tiling, V_PIPE,<br/>bf16 logits]
    P3[Phase 3<br/>Split-K G in<br/>1,2,4,8,16]
    P4[Phase 4<br/>sm_100a, TMA,<br/>warp-spec experiments]
    P5[Phase 5<br/>CTA-per-token<br/>WMMA path]
    P6[Phase 6<br/>FP32 split-K partials<br/>and density gate]
    P7[Phase 7<br/>Torch JIT packaging<br/>and CUDA graph cache]
    P8[Phase 8<br/>Post-contest: shape<br/>dispatch, split policy]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8

    classDef kept fill:#dff5dd,stroke:#3a8f3a,color:#000
    classDef rejected fill:#f8d7d2,stroke:#a44,color:#000
    class P0,P1,P3,P5,P6,P7,P8 kept
    class P2,P4 rejected
```



Phase 0 established baselines and measurement. Starting from the starter
kit, the repo added Modal full-suite runners and recorded FlashInfer/PyTorch
reference behavior, then walked a batched PyTorch MLA -> Triton -> CUDA
progression. The deliverable here was a repeatable workflow (pack, run,
archive logs), not the fastest kernel.

Phase 1 moved the implementation into CUDA and applied low-risk throughput
improvements. Commits around `stage1/batched-optimizations` and
`stage2/fused-online-softmax` introduced packed output operations and fused
normalization. The Stage 3 work then targeted memory movement. The value
projection path added `cp.async` double buffering, followed by a logit prefetch
path. The history records substantial speedups from these changes, especially
when moving from Stage 3b value prefetch to Stage 3c logit prefetch.

Phase 2 collected intentional negative results: `H_TILE=2` head tiling
regressed, head-fast grid order regressed, deeper `V_PIPE` pipelines lost
to register pressure, and BF16 logit storage hurt precision. Each was
reverted, pushing the design toward a narrower per-tile pipeline with FP32
accumulation where it mattered.

Phase 3 introduced FlashDecoding-style split-K. The key observation was that
some workloads had too few base CTAs (`T*H`) to fill the B200. Splitting the
K dimension into `G` groups increased parallelism and used a reducer kernel to
combine partial online-softmax states. This phase used `G` in `{1,2,4,8}` and
later extended the dispatcher to include `G=16` for a narrow CTA-count tier.
The final implementation retains split-K when the base grid would underfill
the SM array and falls back to the single-kernel path when launch overhead
would dominate.

Phase 4 explored Blackwell features: sm_100a cleanup, redundant-sync
removal, TMA/gather-style loading, and warp-specialized issue paths. The
TMA and full WS3 variants were correct but slower and were archived. The
takeaway fed the final design: prefer simple `cp.async` copies over an
issue/consumer split that starves arithmetic.

Phases 5 and 6 produced the final kernel architecture. The CTA-per-token path
uses 512 threads, one warp per head, and WMMA BF16xBF16 to FP32 for both logit
calculation and value accumulation. It batches all `H=16` heads inside a CTA,
uses persistent accumulator fragments, and stores/rescales/reloads FP32
fragments to handle online-softmax rescaling safely. Phase 6 also moved split-K
partial output buffers to FP32, eliminating the intermittent absolute-error
spikes seen on long traces with BF16 partials, and added a GPU-side
sparse-index density pre-scan that routes high-density shapes to the
CTA-per-token kernel and low-density shapes back to the legacy grid, avoiding
the fixed CTA-per-token floor on sparse low-density inputs.

Phase 7 finalized packaging and launch overhead. The submission JIT-compiles
`kernel.cu` via `torch.utils.cpp_extension.load`, the contest-FAQ-sanctioned
way to pass `-gencode arch=compute_100a,code=sm_100a` and keep the
sm_100a-only code self-contained in the submitted sources. A CUDA graph
cache was then added around the launch topology (capture ->
`cudaGraphExecUpdate` -> launch); a cleanup pass removed debug env-var
plumbing so `submission-final-v2` ships the unconditional graph-cache path.

Phase 8 came after the contest. The density pre-scan and its host-side
cache were replaced by a shape rule (see the post-deadline note), which
gave 0.704 ms in total. Sparse rows turned out to be a valid prefix, and
calls with T >= 6 mix one or two 1000-2048-key tokens with many short
ones, so latency follows the longest token. Splitting every underfilled
legacy grid 16 ways and starting CTA-per-token at `T >= 28` brought the
total to 0.467 ms (`artifacts/split_policy_ab/README.md`). A cleanup pass
then cut `kernel.cu` from 2092 to about 1600 lines with unchanged
latency. Separately, `solution/cuda_fused/` holds a single-launch kernel
in which the 16 CTAs of a token form one thread-block cluster and merge
partials over DSMEM. It is not selected in `config.toml`; its numbers are
in `artifacts/cuda_fused/README.md`.

## Final Kernel Design

The kernel is a small dispatcher plus specialized CUDA kernels. The host
wrapper validates tensors, computes the flat KV row count, converts
`sm_scale` into base-2 scale, picks a path from the shapes alone, sizes
scratch buffers, and launches through the CUDA graph cache. There is no
pre-scan, host sync or state derived from tensor contents. `solution.py`
has no runtime dependencies beyond PyTorch and the JIT build path.

```mermaid
flowchart LR
    A["kernel_fn entry"] --> B{"H == 16<br/>and T >= 28?"}
    B -- yes --> C["CTA-per-token path<br/>16 warps, WMMA BF16 to FP32<br/>G = 1..16 so T*G >= 222"]
    B -- no --> S{"T*H in 64..443?"}
    S -- no --> K["Legacy grid<br/>1 CTA per token,head pair"]
    S -- yes --> SK["Legacy split-K, G = 16"]
    C --> R["Reducer kernel if G > 1"]
    SK --> R
    K --> G["CUDA graph cache:<br/>capture, update, replay"]
    R --> G
    G --> O["Write BF16 out, FP32 LSE<br/>destination-passing style"]
```



**Legacy kernel.** One CTA per `(token, head)` pair. Sparse indices are
prescanned with vectorized `int4` loads and invalid entries are
canonicalized to `-1`; invalid KV rows are zero-filled in shared memory
rather than fetched. The K loop is fused (load tile -> logits -> online
softmax update -> value accumulate), which keeps memory traffic close to
one use per tile and never materializes a full `TOPK` logit array.

```mermaid
flowchart LR
    subgraph Tile["Per-tile fused loop"]
      direction LR
      L1["cp.async load:<br/>ckv tile + kpe tile<br/>+ sparse_idx tile"] --> L2["WMMA or scalar logits<br/>q dot k yields S_tile"]
      L2 --> L3["Online softmax:<br/>m_new = max of m and S_tile<br/>scale = exp2 of m - m_new<br/>l = l*scale + sum P_tile"]
      L3 --> L4["Value accumulate:<br/>O = O*scale + P_tile times V_tile"]
      L4 --> L5["Advance pipeline /<br/>prefetch next tile"]
    end
    L5 -. next tile .-> L1
    L4 --> Out["On loop exit:<br/>O / l yields BF16 out<br/>log2 of l plus m yields FP32 LSE"]
```



**Split-K.** For grids that underfill B200, `G` CTAs share each token's
index row (legacy path: `G=16` for 64-443 base CTAs; CTA-per-token: the
smallest power of two up to 16 with `T*G >= 222`). Each writes FP32
partial output, max, and normalizer buffers;
a reducer combines the `G` online-softmax states with the same max/sum
rescaling identity and writes BF16 output + FP32 LSE. Scratch buffers are
persistent but overwritten every launch. FP32 partials replaced an earlier
BF16 variant that caused intermittent accuracy spikes.

**CTA-per-token (H=16).** One CTA per token, one warp per head, with WMMA
on the logit and value-accumulation steps. This converts the 16-head batch
into tensor-core-shaped work while keeping online-softmax state per head.
MMA scratch and output scratch share shared-memory overlays because their
lifetimes are disjoint. This was one of the main late-stage wins over the
scalar per-head path. It is used for `T >= 28`, where the legacy grid
(`T*H >= 444`) no longer splits K; below that, legacy split-K is faster
on every contest workload.

**CUDA graph cache.** Keyed by stream, shape, KV row count, scale bits,
dispatch path, and split factor (no tensor pointers). Each call captures a
fresh graph with current pointers and tries `cudaGraphExecUpdate` against
the cached executable; on topology mismatch the entry is re-instantiated.
This caches launch topology, not attention results.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Capture: kernel_fn entry
    Capture: cudaStreamBeginCapture<br/>launch kernels<br/>cudaStreamEndCapture
    Capture --> Lookup: new cudaGraph_t
    state Lookup <<choice>>
    Lookup --> UpdateExisting: GraphKey hit in cache
    Lookup --> Instantiate: GraphKey miss
    UpdateExisting: cudaGraphExecUpdate(exec, new_graph)
    state UpdateOK <<choice>>
    UpdateExisting --> UpdateOK
    UpdateOK --> Launch: success
    UpdateOK --> Instantiate: topology mismatch
    Instantiate: cudaGraphInstantiate -> exec'<br/>cache_insert(GraphKey, exec')
    Instantiate --> Launch
    Launch: cudaGraphLaunch(exec, stream)
    Launch --> [*]
```



**Negative results.** Blackwell `tcgen05.mma`/UMMA expected far larger N
than this skinny-GEMM-shaped value accumulation provides; full warp
specialization was correct but issue-slot limited; TMA/gather variants and
deeper pipelines lost to the simpler `cp.async` path. The final design is
therefore deliberately not "use every Blackwell feature."

## Validation, Results, and Reproducibility

Correctness was checked continuously through the benchmark harness and
Modal B200 runs. On `main`, `scripts/run_modal.py` reports `23/23 PASSED`,
`abs_err <= 1.56e-2` and 0.466 ms in total (`artifacts/kernel_cleanup/README.md`).
At `submission-final-v2`, the cupti-timed comparison run reported finite
latencies for every workload and a separate benchmark run reported
`23/23 PASSED` with the same error bound. Output stays within the contest
tolerances with BF16 output and FP32 LSE.

### Measurement scope and limitations

The FlashInfer ratio (14.18x) and the contest-era PyTorch ratio (126.03x)
were collected in one Modal invocation on the same B200 with the
comparison harness configured for `cupti-python`, but it has **not been
independently verified** that `cupti-python` was actually
active on each side rather than the harness silently falling back to
CUDA-event timing. Event overhead is significant for sub-10-µs kernels,
so any side that fell back would inflate the corresponding ratio. **Both
ratios need to be remeasured** by rerunning with `cupti-python` forced
and confirming the per-kernel timing backend in the log. The 151.0x on
`main` comes from `scripts/run_modal.py`, whose timing backend was not
checked either.

The isolated contribution of the in-kernel CUDA graph cache was also
**not** disambiguated. The `vs prev` column in the comparison report
contrasts current cupti-timed latencies against an earlier
`WOMBAT_CUDA_GRAPH=0` run that was CUDA-event timed, conflating timing
methodology with cache on/off. The disable knob was removed before the
cleanup window closed, so a clean cupti-timed A/B was not produced;
this report does not claim a specific speedup for the graph cache in
isolation.

Provenance: archived Stage 3 and Phase 5-8 logs, comparison reports, and
graph-cache A/B logs are in `artifacts/`. The source package is
`solution.py` + `kernel.cu` only, with `config.toml` declaring
`solution.py::run` as the Python DPS entry point.

In summary, the kernel combines memory-traffic reduction, online-softmax
fusion, split-K, shape-only dispatch, a tensor-core CTA-per-token
path for `H=16`, and CUDA graph replay for launch overhead, passing all 23
public workloads while remaining self-contained.

### Post-deadline note: density-count cache disclosure and sync-free re-measurement

This note describes `submission-final-v2`; Phase 8 replaced the density
pre-scan and its cache with the shape rule.

After the submission deadline a closer look at the host-side density
pre-scan revealed a design point that is worth disclosing in the interest
of transparency. The pre-scan launches a small GPU kernel that counts
valid sparse-index entries, copies the count back to the host with
`cudaMemcpyAsync(D→H)` followed by `cudaStreamSynchronize`, and uses the
result to choose between the legacy and CTA-per-token paths. To amortise
the host round-trip on the hot path, a small host-side cache
(`DensityCache`, N=32 entries) keys the count by
`(sparse_indices.data_ptr(), T, num_kv_rows)` and reuses prior results
when the same pointer is seen again. The cached value influences kernel
*dispatch only* — both legacy and CTA-per-token are full, numerically
equivalent implementations of the operator and either choice produces
correct output (`23/23 PASSED`, `abs_err <= 1.56e-2`).

Reading the FAQ entry "Can I persist buffers between runs? Yes, as long
as the buffer contents are recalculated on every run (not caching results
from a previous call)" with a strict eye, this design is borderline —
the cache *does* reuse the result of a previous auxiliary-kernel call,
even though that result is dispatch metadata rather than the operator's
output. **Any rule violation here was unintentional.** The intent was
the standard pattern of caching a small data-derived dispatch hint
(in spirit closer to autotune metadata than to caching output bytes),
and the cache's `Unsafe in general (same pointer + different data),
but strictly safe in the benchmark's same-tensor-reused pattern`
docstring on `DensityCache` reflects the same understanding.

Two follow-up measurements were run on Modal B200 to characterise the
cache and explore a sync-free, unambiguously rule-clean alternative.
Full results, raw logs, and per-workload tables are in
`artifacts/density_cache_vs_shape_dispatch/REPORT.md`. Headline numbers
(mean speedup across the 23 workloads, normalized to a common reference
to control for B200 run-to-run noise):

| Configuration                                 | Mean speedup | Sync-free? |
|-----------------------------------------------|-------------:|------------|
| Cache ON (current submission)                 | **156x**     | yes        |
| Cache OFF (recompute every call, same dispatch) | 51x        | no         |
| Shape-only dispatch `T >= 8 => CPT, else legacy` | **157x** | yes        |

So the submission's speedup is real (the cache eliminates a ~22 us per-call
sync that would otherwise dominate small-T workloads), but the *same*
speedup is recoverable with a trivial sync-free shape rule that bypasses
the cache and the auxiliary kernel entirely. Even better, the shape rule
turned out to slightly beat the cache on this run by avoiding two T=6
mis-dispatches the original `density_avg >= 210` threshold introduced
(the cache routed `ddfa9e34` and `d57eb9e1` to CPT where legacy is in
fact 1.6-2x faster). All 23 workloads remain `PASSED` under the shape
rule.

The artifact report includes a six-configuration A/B (cache on/off,
shape `T >= 6/7/8`, always-legacy) and the per-workload cache hit/miss trace
that make the analysis above reproducible.

## References { .page-break }

Source references below point at `main` of the submission repository
(the last submission is tag `submission-final-v2`, commit `de475b97`):
`[ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64)`.

### Submitted source

1. Kernel implementation -
  `[solution/python/kernel.cu](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/solution/python/kernel.cu)`.
2. Python entry point and JIT compile flags -
  `[solution/python/solution.py](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/solution/python/solution.py)`.
3. Submission manifest (DPS entry point, language) -
  `[config.toml](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/config.toml)`.

### Contest documentation in the repo

1. Contest rules and submission contract -
  `[README.md](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/README.md)`.
2. FAQ (allowed optimizations, persistent buffers, custom compile flags) -
  `[FAQ.md](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/FAQ.md)`.
3. Evaluation environment (Docker image, hardware, `cupti-python`) -
  `[EVALUATION.md](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/EVALUATION.md)`.
4. Submission email for `submission-final` (summary, integrity checklist) -
  `[SUBMISSION.md](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/SUBMISSION.md)`.

### Tags and commit history

1. Tag `submission-v1` (early clean baseline) -
  `[60192e49](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/releases/tag/submission-v1)`.
2. Tag `submission-final` (Torch-extension final kernel before graph-cache
  cleanup) -
  `[fc4c1fc5](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/releases/tag/submission-final)`.
3. Tag `submission-final-v2` (cleaned graph-cache branch, this submission) -
  `[de475b97](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/releases/tag/submission-final-v2)`.
4. Full chronological history -
  `[git log --all --decorate --date=short](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/commits/main)`.

### Performance and correctness artifacts

`artifacts/` is not part of the `submission-final-v2` tag; the paths below
are on `main`.

1. Final cupti-timed comparison report (vs PyTorch ref and FlashInfer
  baseline, same Modal invocation) -
    `artifacts/compare/REPORT_submission_final_v2_cupti_20260424T090435Z.md`.
2. Raw Modal log for the cupti-timed comparison -
  `artifacts/compare/compare_submission_final_v2_cupti_20260424T085836Z.log`.
3. Graph-cache cleanup benchmark, confirms `23/23 PASSED` -
  `artifacts/graph_cache/bench_cleanup_20260424T083607Z.log`.
4. Earlier event-timed comparison (kept as regression check, not the
  headline number) -
    `artifacts/compare/REPORT_submission_final_v2_20260424T085540Z.md`.
5. Graph-cache A/B logs (graph-on / graph-off / probe runs) -
  `artifacts/graph_cache/`.
6. Aggregate per-phase experiment logs and ablations -
  `artifacts/`.
7. Post-deadline density-cache vs sync-free shape-dispatch A/B
  (six-configuration B200 sweep, per-workload latency table, cache
  hit/miss trace) -
  `artifacts/density_cache_vs_shape_dispatch/REPORT.md`.
8. Phase 8 (after the contest) -
  `artifacts/shape_dispatch_default/README.md`,
  `artifacts/split_policy_ab/README.md`, `artifacts/kernel_cleanup/README.md`,
  `artifacts/cuda_fused/README.md`.

### External references

1. NVIDIA CUDA C++ Programming Guide, CUDA graphs and `cudaGraphExecUpdate` -
  [docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs).
2. NVIDIA CUDA C++ Programming Guide, `nvcuda::wmma` API -
  [docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma).
3. PyTorch JIT C++/CUDA extensions, `torch.utils.cpp_extension.load` -
  [pytorch.org/docs/stable/cpp_extension.html](https://pytorch.org/docs/stable/cpp_extension.html).
4. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness", NeurIPS 2022 -
    [arXiv:2205.14135](https://arxiv.org/abs/2205.14135).
5. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work
  Partitioning", 2023 -
    [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
6. Hong et al. / FlashDecoding, "Flash-Decoding for long-context inference",
  Stanford CRFM blog post, 2023 -
    [crfm.stanford.edu/2023/10/12/flashdecoding.html](https://crfm.stanford.edu/2023/10/12/flashdecoding.html).
7. FlashInfer attention library (baseline used by the contest harness) -
  [github.com/flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer).
8. MLSys 2026 FlashInfer AI Kernel Generation Contest entry definitions -
  [github.com/flashinfer-ai/mlsys26-contest](https://github.com/flashinfer-ai/mlsys26-contest).

## AI / Agent-Assisted Development Disclosure

Agent-assisted (Cursor + Claude/GPT-family LLMs); direction and acceptance criteria were human, all changes were accepted on measured B200 numbers. Full statement: `[REPORT_AI_DISCLOSURE.md](https://github.com/ykirpichev/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/blob/main/REPORT_AI_DISCLOSURE.md)`.