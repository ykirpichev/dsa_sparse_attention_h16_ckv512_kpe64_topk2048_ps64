"""Build artifacts/kernels_comparison/README.md from two B200 runs on main.

  frameworks_main.json    modal run scripts/profile_frameworks.py --which all --iters 50 --out frameworks_main.json
                          (CUPTI span timer, same container for every kernel)
  compare_all_main.json   modal run scripts/compare_cuda_triton.py --out compare_all_main.json
                          (flashinfer-bench Benchmark: contest timer + correctness)

Both scripts write to artifacts/; move the JSON (and the console log) into
artifacts/kernels_comparison/ before rebuilding.

  python scripts/build_kernels_report.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts" / "kernels_comparison"
OUT = ART / "README.md"

# Column order and labels. Keys are the names each run uses.
CUPTI = [
    ("cuda", "CUDA submission"),
    ("cuda-fused", "CUDA fused"),
    ("triton-fused", "Triton fused"),
    ("triton-tuned", "Triton tuned"),
    ("thunderkittens", "ThunderKittens"),
    ("tilelang-g16-b128", "TileLang"),
]
HARNESS = [
    ("wombat-cuda", "CUDA submission"),
    ("cuda-fused", "CUDA fused"),
    ("triton-fused", "Triton fused"),
    ("triton-tuned", "Triton tuned"),
    ("triton", "Triton (CUDA port)"),
]


FINDINGS = """## Findings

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
""".splitlines() + [""]


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def cupti_section(rep: dict) -> list[str]:
    w = rep["workloads"]
    names = [(k, lbl) for k, lbl in CUPTI if k in rep["which"]]
    lat = {u: {k: w[u]["latency"][k]["median_us"] for k, _ in names if k in w[u]["latency"]} for u in w}
    base = "cuda"
    lines = [
        "## 1. All six kernels, CUPTI timer (`frameworks_main.json`)",
        "",
        f"{rep['gpu']}, Triton {rep.get('triton_version')}, TileLang {rep.get('tilelang_version')}. "
        "One container, every kernel on the same inputs; median of 50 calls after 3 warmup, L2 flushed "
        "before each call. Errors are max |out - ref| against the fp32 PyTorch reference.",
        "",
        "| kernel | sum of 23 (us) | geomean vs CUDA submission | fastest on | max abs err | failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in names:
        s = sum(lat[u][k] for u in w)
        g = geomean([lat[u][k] / lat[u][base] for u in w])
        wins = sum(1 for u in w if min(lat[u], key=lat[u].get) == k)
        err = max(w[u]["error"][k][0] for u in w)
        fail = 1 if k in rep.get("errors", {}) else 0
        lines.append(f"| {lbl} | {s:.1f} | {g:.2f}x | {wins} / {len(w)} | {err:.2e} | {fail} |")
    lines += ["", "Lower is better for time and the geomean ratio.", ""]

    order = sorted(w, key=lambda u: (w[u]["T"], w[u].get("valid_avg", 0), u))
    lines += [
        "Per workload (median us; bold = fastest):",
        "",
        "| workload | T | valid keys / token (max) | " + " | ".join(lbl for _, lbl in names) + " |",
        "|---|--:|--:|" + "--:|" * len(names),
    ]
    for u in order:
        best = min(lat[u], key=lat[u].get)
        cells = []
        for k, _ in names:
            v = f"{lat[u][k]:.1f}"
            cells.append(f"**{v}**" if k == best else v)
        vmax = max(w[u]["valid_per_token"]) if w[u].get("valid_per_token") else ""
        lines.append(f"| `{u[:8]}` | {w[u]['T']} | {vmax} | " + " | ".join(cells) + " |")
    lines.append("")

    stress = rep.get("stress", {})
    if stress:
        lines += [
            "Stress check (`tw.stress`: T = 1..20, back-to-back calls on the same buffers, with and "
            "without scattered padding, to catch a merge reading a stale partial):",
            "",
        ]
        for k, v in stress.items():
            if isinstance(v, dict):
                lines.append(f"- {k}: max out err {v['max_out_err']:.2e}, max LSE err {v['max_lse_err']:.2e}")
            else:
                lines.append(f"- {k}: FAILED")
        lines.append("")
    return lines


def harness_section(rep: dict) -> list[str]:
    names = [(k, lbl) for k, lbl in HARNESS if k in rep]
    lines = [
        "## 2. Contest harness (`compare_all_main.json`)",
        "",
        "flashinfer-bench `Benchmark` with 5 warmup, 50 iterations, 1 trial, atol 0.05 / rtol 1e-2, "
        "each solution packed as it would be submitted. This is the contest's own pass/fail and timer.",
        "",
        "| solution | passed | sum of 23 (us) | geomean vs CUDA submission | max abs err |",
        "|---|---:|---:|---:|---:|",
    ]
    base = rep.get("wombat-cuda", {})
    for k, lbl in names:
        r = rep[k]
        if "error" in r:
            lines.append(f"| {lbl} | build/run error | | | |")
            continue
        n = len(r)
        ok = sum(1 for e in r.values() if e.get("status") == "PASSED")
        lat = {u: e["latency_ms"] * 1000 for u, e in r.items() if e.get("latency_ms")}
        s = sum(lat.values())
        common = [u for u in lat if base.get(u, {}).get("latency_ms")]
        g = geomean([lat[u] / (base[u]["latency_ms"] * 1000) for u in common]) if common else float("nan")
        err = max((e.get("max_abs_error") or 0) for e in r.values())
        lines.append(f"| {lbl} | {ok} / {n} | {s:.1f} | {g:.2f}x | {err:.2e} |")
    lines.append("")
    return lines


def main():
    fw = json.loads((ART / "frameworks_main.json").read_text())
    lines = [
        "# Kernel comparison on `main` (B200)",
        "",
        "Every implementation in `solution/` measured on the 23 contest workloads, on the same B200 "
        "(Modal) and the same code. See `solution/README.md` for what each one is.",
        "",
    ] + FINDINGS
    lines += cupti_section(fw)
    cmp_path = ART / "compare_all_main.json"
    if cmp_path.exists():
        lines += harness_section(json.loads(cmp_path.read_text()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
