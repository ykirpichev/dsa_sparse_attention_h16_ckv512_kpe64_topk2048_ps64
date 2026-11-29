"""Previous CUDA submission vs CUDA fused vs Triton fused, on one B200.

    modal run scripts/compare_fused.py [--only cuda-fused,triton-fused] [--out NAME.json]

Packs and times, in one Modal invocation on the same GPU:

  * wombat-cuda   solution/python      (previous submission, multi-kernel CUDA)
  * cuda-fused    solution/cuda_fused  (single-launch cluster kernel)
  * triton-fused  solution/triton      (kernel.py::run_fused, from the `readable` branch)

Short timing: 5 warmup iterations, 50 measured, 1 trial (the contest's
CUPTI timer). Correctness uses atol 0.05 / rtol 1e-2. The JSON report goes
to artifacts/cuda_fused/<out>.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal
from flashinfer_bench import Benchmark, BenchmarkConfig, BuildSpec, Solution, TraceSet
from flashinfer_bench.agents import pack_solution_from_files

app = modal.App("dsa-cuda-fused-vs-triton")

trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)
TRACE_SET_PATH = "/data"
DEFINITION = "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64"

image = (
    modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest")
    .apt_install("git")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("wheel", "setuptools")
    .pip_install("cupti-python")
    .run_commands(
        "git clone --recursive --depth 1 https://github.com/deepseek-ai/DeepGEMM.git /tmp/DeepGEMM",
        "pip install --no-build-isolation /tmp/DeepGEMM",
        "git clone --recursive --depth 1 https://github.com/flashinfer-ai/flashinfer.git /tmp/flashinfer",
        "pip install --no-build-isolation /tmp/flashinfer",
        "git clone --depth 1 https://github.com/flashinfer-ai/flashinfer-bench.git /tmp/flashinfer-bench",
        "pip install /tmp/flashinfer-bench",
    )
)


def _pack(directory: Path, language: str, entry: str, name: str) -> Solution:
    spec = BuildSpec(
        language=language,
        target_hardware=["cuda"],
        entry_point=entry,
        destination_passing_style=True,
    )
    return pack_solution_from_files(
        path=str(directory),
        spec=spec,
        name=name,
        definition=DEFINITION,
        author="Wombat",
    )


def _bench_one(solution: Solution, config: BenchmarkConfig) -> dict:
    trace_set = TraceSet.from_path(TRACE_SET_PATH)
    definition = trace_set.definitions[DEFINITION]
    workloads = trace_set.workloads.get(DEFINITION, [])
    bench_trace_set = TraceSet(
        root=trace_set.root,
        definitions={definition.name: definition},
        solutions={definition.name: [solution]},
        workloads={definition.name: workloads},
        traces={definition.name: []},
    )
    result = Benchmark(bench_trace_set, config).run_all(dump_traces=True)
    out = {}
    for trace in result.traces.get(DEFINITION, []):
        if not trace.evaluation:
            continue
        entry = {"status": trace.evaluation.status.value,
                 "num_tokens": trace.workload.axes.get("num_tokens")}
        if trace.evaluation.performance:
            entry["latency_ms"] = trace.evaluation.performance.latency_ms
        if trace.evaluation.correctness:
            entry["max_abs_error"] = trace.evaluation.correctness.max_absolute_error
            entry["max_rel_error"] = trace.evaluation.correctness.max_relative_error
        out[trace.workload.uuid] = entry
    return out


@app.function(image=image, gpu="B200:1", timeout=3600, volumes={TRACE_SET_PATH: trace_volume})
def run_all(solutions: list) -> dict:
    config = BenchmarkConfig(
        warmup_runs=5,
        iterations=50,
        num_trials=1,
        atol=0.05,
        rtol=1e-2,
        profile_baseline=False,
        use_isolated_runner=False,
        timeout_seconds=600,
    )
    report = {}
    for solution in solutions:
        name = solution.name
        print(f"\n===== {name} =====", flush=True)
        try:
            report[name] = _bench_one(solution, config)
        except Exception:
            report[name] = {"error": traceback.format_exc()}
            print(report[name]["error"], flush=True)
    return report


def _print_report(report: dict) -> None:
    names = [n for n, p in report.items() if not (isinstance(p, dict) and "error" in p)]
    for n, p in report.items():
        if n not in names:
            print(f"\n{n} FAILED\n{p['error']}")
    uuids = sorted({u for n in names for u in report[n]},
                   key=lambda u: (next((report[n][u].get("num_tokens") or 0 for n in names if u in report[n]), 0), u))
    print("\nuuid      T " + "".join(f"{n:>24}" for n in names))
    for u in uuids:
        t = next((report[n][u].get("num_tokens") for n in names if u in report[n]), "?")
        cells = []
        for n in names:
            row = report[n].get(u)
            if row is None or row.get("latency_ms") is None:
                cells.append(f"{(row or {}).get('status', '-'):>24}")
            else:
                err = row.get("max_abs_error")
                cells.append(f"{row['latency_ms'] * 1e3:8.1f}us {row['status'][:4]} e{err:.1e}" if err is not None
                             else f"{row['latency_ms'] * 1e3:8.1f}us {row['status'][:4]}")
        print(f"{u[:8]} {t!s:>2} " + "".join(f"{c:>24}" for c in cells))
    print()
    for a in names:
        for b in names:
            if a == b:
                continue
            ratios = [report[a][u]["latency_ms"] / report[b][u]["latency_ms"] for u in uuids
                      if report[a].get(u, {}).get("latency_ms") and report[b].get(u, {}).get("latency_ms")]
            if ratios:
                geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
                wins = sum(r < 1 for r in ratios)
                print(f"{a} / {b}: geomean {geo:.3f}x, faster on {wins}/{len(ratios)}")


@app.local_entrypoint()
def main(out: str = "compare.json", only: str = ""):
    solutions = [
        _pack(PROJECT_ROOT / "solution" / "python", "python", "solution.py::run", "wombat-cuda"),
        _pack(PROJECT_ROOT / "solution" / "cuda_fused", "python", "solution.py::run", "cuda-fused"),
        _pack(PROJECT_ROOT / "solution" / "triton", "triton", "kernel.py::run_fused", "triton-fused"),
    ]
    if only:
        keep = set(only.split(","))
        solutions = [s for s in solutions if s.name in keep]
    for solution in solutions:
        print(f"packed {solution.name}: {[s.path for s in solution.sources]}")
    report = run_all.remote(solutions)
    out_path = PROJECT_ROOT / "artifacts" / "cuda_fused" / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {out_path}")
    _print_report(report)
