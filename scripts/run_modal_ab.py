"""[EXPERIMENT] Split-policy A/B on one Modal B200 container.

Each config runs in a fresh subprocess (fresh JIT-extension process, env
vars applied before load) on the same GPU, so configs are directly
comparable. The kernel reads no env vars today: the MLA_* overrides used for
artifacts/split_policy_ab/ were removed after the experiment, so re-add
them in kernel.cu before using this for a new A/B. Usage:

    modal run scripts/run_modal_ab.py --configs "base;cpt99_g16:MLA_CPT_MIN_T=99,MLA_LEGACY_G=16,MLA_LEGACY_G_MIN_CTAS=64"
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal  # noqa: E402
from flashinfer_bench import Solution  # noqa: E402

app = modal.App("flashinfer-bench-ab")
trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)
TRACE_SET_PATH = "/data"
# Same image as scripts/run_modal.py (kept in sync by hand).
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

_CHILD = r'''
import json, sys
from flashinfer_bench import Benchmark, BenchmarkConfig, Solution, TraceSet
sol = Solution.model_validate_json(open(sys.argv[1]).read())
ts = TraceSet.from_path(sys.argv[2])
d = ts.definitions[sol.definition]
wl = ts.workloads[sol.definition]
bts = TraceSet(root=ts.root, definitions={d.name: d}, solutions={d.name: [sol]},
               workloads={d.name: wl}, traces={d.name: []})
cfg = BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5)
out = {}
for tr in Benchmark(bts, cfg).run_all(dump_traces=False).traces.get(d.name, []):
    ev = tr.evaluation
    e = {"status": ev.status.value}
    if ev.performance:
        e["lat"] = ev.performance.latency_ms
        e["ref"] = ev.performance.reference_latency_ms
    if ev.correctness:
        e["abs"] = ev.correctness.max_absolute_error
    out[tr.workload.uuid[:8]] = e
print("@@RESULT@@" + json.dumps(out))
'''


@app.function(image=image, gpu="B200:1", timeout=3600, volumes={TRACE_SET_PATH: trace_volume})
def run_ab(solution_json: str, configs: list) -> dict:
    import os
    import subprocess
    import tempfile

    sol_path = Path(tempfile.mkdtemp()) / "solution.json"
    sol_path.write_text(solution_json)
    results = {}
    for name, env_over in configs:
        env = dict(os.environ)
        for k in ("MLA_CPT_MIN_T", "MLA_LEGACY_G", "MLA_LEGACY_G_MIN_CTAS"):
            env.pop(k, None)
        env.update(env_over)
        p = subprocess.run([sys.executable, "-c", _CHILD, str(sol_path), TRACE_SET_PATH],
                           env=env, capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("@@RESULT@@")]
        if not line:
            results[name] = {"error": (p.stdout[-2000:] + p.stderr[-4000:])}
        else:
            results[name] = json.loads(line[-1][len("@@RESULT@@"):])
    return results


@app.local_entrypoint()
def main(configs: str = "base", out: str = ""):
    from scripts.pack_solution import pack_solution

    sol = Solution.model_validate_json(pack_solution().read_text())
    parsed = []
    for item in configs.split(";"):
        name, _, kv = item.partition(":")
        env = dict(x.split("=", 1) for x in kv.split(",") if x)
        parsed.append((name, env))
    res = run_ab.remote(sol.model_dump_json(), parsed)
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    names = [n for n, _ in parsed]
    for n in names:
        if "error" in res[n]:
            print(f"[{n}] ERROR:\n{res[n]['error']}")
    wls = list(next(r for r in res.values() if "error" not in r).keys())
    print("workload  " + "  ".join(f"{n:>12}" for n in names))
    for w in wls:
        row = []
        for n in names:
            e = res[n].get(w, {})
            row.append(f"{e.get('lat', float('nan')):12.4f}" if e.get("status") == "PASSED"
                       else f"{e.get('status', 'ERR'):>12}")
        print(f"{w}  " + "  ".join(row))
    print("SUM       " + "  ".join(
        f"{sum(e.get('lat', 0) for e in res[n].values()) if 'error' not in res[n] else float('nan'):12.4f}"
        for n in names))
