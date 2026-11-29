"""Single-launch cluster kernel for DSA sparse MLA (B200 / sm_100a).

Submitted as ``language = "python"`` like ``solution/python``: ``binding.cu``
is JIT-compiled with ``torch.utils.cpp_extension.load`` and explicit
``-gencode arch=compute_100a,code=sm_100a`` (the builders do not take custom
flags; see FAQ.md). Design notes are in ``mla_fused.cuh`` and
``artifacts/cuda_fused/README.md``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.utils.cpp_extension

_THIS_DIR = Path(__file__).resolve().parent
_MODULE_NAME = "wombat_dsa_sparse_mla_cuda_fused"
_EXTRA_CUDA_CFLAGS = [
    "-O3",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "-std=c++17",
    "-gencode", "arch=compute_100a,code=sm_100a",
]

_ext = None


def _load_ext():
    """JIT-compile binding.cu once and cache the loaded extension."""
    global _ext
    if _ext is None:
        _ext = torch.utils.cpp_extension.load(
            name=_MODULE_NAME,
            sources=[str(_THIS_DIR / "binding.cu")],
            extra_cuda_cflags=_EXTRA_CUDA_CFLAGS,
            extra_include_paths=[str(_THIS_DIR)],
            verbose=False,
        )
    return _ext


def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, out, lse):
    """Destination-passing entry: writes ``out`` [T,16,512] bf16 and ``lse`` [T,16] fp32 (base 2)."""
    q_nope = q_nope.contiguous()
    q_pe = q_pe.contiguous()
    ckv_cache = ckv_cache.contiguous()
    kpe_cache = kpe_cache.contiguous()
    sparse_indices = sparse_indices.contiguous()
    dense_out = out if out.is_contiguous() else torch.empty_like(out, memory_format=torch.contiguous_format)
    dense_lse = lse if lse.is_contiguous() else torch.empty_like(lse, memory_format=torch.contiguous_format)
    _load_ext().run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, float(sm_scale), dense_out, dense_lse)
    if dense_out is not out:
        out.copy_(dense_out)
    if dense_lse is not lse:
        lse.copy_(dense_lse)
