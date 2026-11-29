"""Probe the CUDA cluster kernel (run_fused) against Triton run_fused on B200.

Synthetic shapes close to the contest workloads. Kernel time is the CUPTI
device duration (torch.profiler), L2 flushed before every call. With
--phases, CTA phase timestamps (%globaltimer) are printed for one call.

    modal run scripts/fused_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal

app = modal.App("dsa-fused-probe")

image = (
    modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("wheel", "setuptools", "ninja")
    .add_local_dir(str(PROJECT_ROOT / "solution"), "/root/solution")
)

# (name, T, keys per token)
CASES = [
    ("T1_k2", 1, 2),
    ("T2_k15", 2, 15),
    ("T2_k70", 2, 70),
    ("T2_k120", 2, 120),
    ("T2_k171", 2, 171),
    ("T6_k18", 6, 18),
    ("T8_k177", 8, 177),
    ("T8_k300", 8, 300),
    ("T8_k594", 8, 594),
    ("T4_scat", 4, -1),     # valid indices scattered over all 2048 slots
    ("T8_mix", 8, [63, 9, 2048, 212, 11, 25, 6, 50]),        # 02d6ae9c layout
    ("T6_mix", 6, [143, 139, 2013, 142, 306, 539]),          # d57eb9e1 layout
    ("T8_mix1k", 8, [18, 19, 1002, 31, 11, 316, 24, 2]),     # 4c46a94b layout
    ("T12_k300", 12, 300),  # beyond the contest range
]

PHASES = ["start", "count", "gathered", "scored", "pv_done", "peers_up", "landed", "merged", "direct_end"]


@app.function(image=image, gpu="B200:1", timeout=1800)
def probe(variants: str, iters: int, phases: bool, phase_codes: tuple = (16, 216), noflush: bool = False, configs: str = "") -> str:
    import importlib.util
    import statistics

    import torch
    import torch.utils.cpp_extension
    from torch.profiler import ProfilerActivity, profile

    lines = []
    src = Path("/root/solution/python")
    base_flags = ["-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17",
                  "-gencode", "arch=compute_100a,code=sm_100a"]

    def build(name, defines):
        return torch.utils.cpp_extension.load(
            name=name, sources=[str(src / "kernel.cu")],
            extra_cuda_cflags=base_flags + ["-Xcompiler", "-fvisibility=hidden"] + [f"-D{d}" for d in defines],
            extra_cflags=["-fvisibility=hidden"],
            extra_include_paths=[str(src)], verbose=False)

    ext = build("fused_probe_ext", [])
    lines.append(f"default fused_info: {list(ext.fused_info())}")
    extra_exts = {}
    for item in filter(None, configs.split(";")):
        cname, _, defs = item.partition("=")
        extra_exts[cname] = build(f"fused_probe_{cname}", defs.split(","))
    spec = importlib.util.spec_from_file_location("tri", "/root/solution/triton/kernel.py")
    tri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tri)
    lines.append(f"fused_attrs (G*1000+mode, regs, local B): {list(ext.fused_attrs())}")
    lines.append(f"fused_info (max clusters G16, G8, smem16, smem8): {list(ext.fused_info())}")

    dev = torch.device("cuda")
    pages = 8192
    n_kv = pages * 64
    torch.manual_seed(0)
    ckv = (torch.randn(pages, 64, 512, device=dev) * 0.5).to(torch.bfloat16)
    kpe = (torch.randn(pages, 64, 64, device=dev) * 0.5).to(torch.bfloat16)
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    sm_scale = 1.0 / (576 ** 0.5)

    def make(T, keys):
        qn = (torch.randn(T, 16, 512, device=dev) * 0.5).to(torch.bfloat16)
        qp = (torch.randn(T, 16, 64, device=dev) * 0.5).to(torch.bfloat16)
        idx = torch.full((T, 2048), -1, dtype=torch.int32, device=dev)
        for t in range(T):
            if isinstance(keys, list):
                idx[t, :keys[t]] = torch.randperm(n_kv, device=dev)[:keys[t]].to(torch.int32)
            elif keys >= 0:
                idx[t, :keys] = torch.randperm(n_kv, device=dev)[:keys].to(torch.int32)
            else:
                pos = torch.randperm(2048, device=dev)[: 40 + 100 * t]
                idx[t, pos] = torch.randperm(n_kv, device=dev)[: pos.numel()].to(torch.int32)
        out = torch.empty(T, 16, 512, dtype=torch.bfloat16, device=dev)
        lse = torch.empty(T, 16, dtype=torch.float32, device=dev)
        return qn, qp, idx, out, lse

    def reference(qn, qp, idx, T):
        o = torch.empty(T, 16, 512, device=dev)
        l = torch.empty(T, 16, device=dev)
        kc = ckv.reshape(-1, 512).float()
        kp = kpe.reshape(-1, 64).float()
        for t in range(T):
            sel = idx[t][idx[t] >= 0].long()
            s = (qn[t].float() @ kc[sel].T + qp[t].float() @ kp[sel].T) * sm_scale
            l[t] = torch.logsumexp(s, dim=1) / 0.6931471805599453
            o[t] = torch.softmax(s, dim=1) @ kc[sel]
        return o, l

    def fused(code):
        return lambda a: ext.run_fused_prof(*a[:5], sm_scale, *a[5:], code, torch.empty(0, dtype=torch.int64, device=dev))

    runners = {f"c{g}": fused(g) for g in (8, 16)}
    runners["c16tma"] = fused(116)
    runners["fused_auto"] = lambda a: ext.run_fused(*a[:5], sm_scale, *a[5:])
    for cname, e in extra_exts.items():
        runners[cname] = (lambda ee: (lambda a: ee.run_fused_prof(*a[:5], sm_scale, *a[5:], 16,
                                                                  torch.empty(0, dtype=torch.int64, device=dev))))(e)
        lines.append(f"{cname} fused_info: {list(e.fused_info())}")
    runners["cuda_old"] = lambda a: ext.run(*a[:5], sm_scale, *a[5:])
    runners["triton"] = lambda a: tri.run_fused(*a[:5], sm_scale, *a[5:])
    chosen = [v for v in variants.split(",") if v in runners]

    for name, T, keys in CASES:
        qn, qp, idx, out, lse = make(T, keys)
        args = (qn, qp, ckv, kpe, idx, out, lse)
        ro, rl = reference(qn, qp, idx, T)
        row = [f"{name:9s}"]
        for v in chosen:
            fn = runners[v]
            try:
                for _ in range(5):
                    fn(args)
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001
                row.append(f"{v}=FAIL({str(exc)[:40]})")
                continue
            err = (out.float() - ro).abs().max().item()
            lerr = (lse - rl).abs().max().item()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(iters):
                    if not noflush:
                        flush.zero_()
                    fn(args)
                torch.cuda.synchronize()
            durs = []
            for ev in prof.events():
                if ev.device_type.name == "CUDA" and "zero" not in ev.name.lower() and "fill" not in ev.name.lower() \
                        and "elementwise" not in ev.name.lower():
                    durs.append(ev.device_time_total)
            # Sum of kernels per call (old CUDA path may launch 2).
            per_call = sum(durs) / iters if durs else float("nan")
            row.append(f"{v}={per_call:6.2f}us err={err:.1e}/{lerr:.1e}")
        lines.append("  ".join(row))

        if phases:
            for G in phase_codes:
                pr = torch.zeros(T * (G % 100) * 20, dtype=torch.int64, device=dev)
                samples = []
                cyc, nsp = [], []
                for _ in range(20):
                    if not noflush:
                        flush.zero_()
                    ext.run_fused_prof(*args[:5], sm_scale, *args[5:], G, pr)
                    torch.cuda.synchronize()
                    full = pr.view(T * (G % 100), 20).cpu()
                    p = full[:, :9]
                    t0 = p[:, 0].min()
                    samples.append((p - t0).float())
                med = torch.stack(samples).median(dim=0).values  # [CTAs, 9]
                cta_med = med.median(dim=0).values
                cta_max = med.max(dim=0).values
                lines.append(f"   phases G={G} (ns from first CTA start; median CTA / max CTA)")
                lines.append("     " + "  ".join(f"{n}={int(a)}/{int(b)}" for n, a, b in zip(PHASES, cta_med, cta_max)))
    return "\n".join(lines)


@app.local_entrypoint()
def main(variants: str = "c16,fused_auto,triton", iters: int = 50, phases: bool = True, codes: str = "16", noflush: bool = False, configs: str = ""):
    print(probe.remote(variants, iters, phases, tuple(int(c) for c in codes.split(",")), noflush, configs))
