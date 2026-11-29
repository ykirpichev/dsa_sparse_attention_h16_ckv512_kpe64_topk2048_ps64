"""Synthetic-shape probe: CUDA fused vs previous CUDA vs Triton fused on B200.

Kernel time is the CUPTI device duration (torch.profiler), L2 flushed before
every call; errors are against an fp32 PyTorch reference.

    modal run scripts/fused_probe.py [--variants auto,wide,dense,old,triton] [--iters 50]

Variants: auto (cuda_fused `run`), wide / dense / dense8 (cuda_fused
`run_choice` 0 / 1 / 2), old (solution/python `run`), triton
(solution/triton `run_fused`).
"""

from __future__ import annotations

from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).parent.parent

app = modal.App("dsa-fused-probe")

image = (
    modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("wheel", "setuptools", "ninja")
    .add_local_dir(str(PROJECT_ROOT / "solution"), "/root/solution")
)

# (name, T, keys): keys is valid keys per token (a prefix of the row), a
# per-token list, or -1 for valid indices scattered over all 2048 slots.
CASES = [
    ("T1_k2", 1, 2),
    ("T2_k15", 2, 15),
    ("T2_k70", 2, 70),
    ("T2_k171", 2, 171),
    ("T6_k18", 6, 18),
    ("T8_k177", 8, 177),
    ("T8_k594", 8, 594),
    ("T8_mix", 8, [63, 9, 2048, 212, 11, 25, 6, 50]),     # 02d6ae9c layout
    ("T6_mix", 6, [143, 139, 2013, 142, 306, 539]),       # d57eb9e1 layout
    ("T8_mix1k", 8, [18, 19, 1002, 31, 11, 316, 24, 2]),  # 4c46a94b layout
    ("T4_scat", 4, -1),
    ("T12_k300", 12, 300),  # beyond the contest range
]

FLAGS = ["-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17",
         "-gencode", "arch=compute_100a,code=sm_100a",
         # Two extensions in one process: keep their (weak) template symbols apart.
         "-Xcompiler", "-fvisibility=hidden"]


@app.function(image=image, gpu="B200:1", timeout=1800)
def probe(variants: str, iters: int) -> str:
    import importlib.util

    import torch
    import torch.utils.cpp_extension
    from torch.profiler import ProfilerActivity, profile

    def build(name, src):
        return torch.utils.cpp_extension.load(
            name=name, sources=[str(src)], extra_cuda_cflags=FLAGS, extra_cflags=["-fvisibility=hidden"],
            extra_include_paths=[str(src.parent)], verbose=False)

    fused = build("probe_cuda_fused", Path("/root/solution/cuda_fused/binding.cu"))
    old = build("probe_cuda_old", Path("/root/solution/python/kernel.cu"))
    spec = importlib.util.spec_from_file_location("tri", "/root/solution/triton/kernel.py")
    tri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tri)
    lines = [f"cuda_fused info (clusters wide16, dense16, dense8; smem bytes): {list(fused.info())}"]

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

    def reference(qn, qp, idx):
        T = qn.shape[0]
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

    runners = {
        "auto": lambda a: fused.run(*a[:5], sm_scale, *a[5:]),
        "wide": lambda a: fused.run_choice(*a[:5], sm_scale, *a[5:], 0),
        "dense": lambda a: fused.run_choice(*a[:5], sm_scale, *a[5:], 1),
        "dense8": lambda a: fused.run_choice(*a[:5], sm_scale, *a[5:], 2),
        "old": lambda a: old.run(*a[:5], sm_scale, *a[5:]),
        "triton": lambda a: tri.run_fused(*a[:5], sm_scale, *a[5:]),
    }
    chosen = [v for v in variants.split(",") if v in runners]

    for name, T, keys in CASES:
        qn, qp, idx, out, lse = make(T, keys)
        args = (qn, qp, ckv, kpe, idx, out, lse)
        ro, rl = reference(qn, qp, idx)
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
                    flush.zero_()
                    fn(args)
                torch.cuda.synchronize()
            # Every kernel of the call (the old path may launch two), minus the flush.
            durs = [ev.device_time_total for ev in prof.events()
                    if ev.device_type.name == "CUDA"
                    and not any(k in ev.name.lower() for k in ("zero", "fill", "elementwise"))]
            per_call = sum(durs) / iters if durs else float("nan")
            row.append(f"{v}={per_call:6.2f}us err={err:.1e}/{lerr:.1e}")
        lines.append("  ".join(row))
    return "\n".join(lines)


@app.local_entrypoint()
def main(variants: str = "auto,wide,dense,old,triton", iters: int = 50):
    print(probe.remote(variants, iters))
