"""Dump SASS of the fused kernel (mode given by --mode) on Modal."""
from pathlib import Path
import modal

PROJECT_ROOT = Path(__file__).parent.parent
app = modal.App("dsa-fused-sass")
image = (
    modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .add_local_dir(str(PROJECT_ROOT / "solution"), "/root/solution")
)


@app.function(image=image, timeout=900)
def sass(mode: int, g: int) -> str:
    import subprocess
    cmd = ("cd /tmp && nvcc -O3 --use_fast_math --expt-relaxed-constexpr -std=c++17 "
           "-gencode arch=compute_100a,code=sm_100a -cubin -o k.cubin -x cu - <<'X'\n"
           "#include \"/root/solution/python/mla_fused.cuh\"\n"
           f"template __global__ void mla_fused::fused_kernel<{g},{mode}>(const __nv_bfloat16*, const __nv_bfloat16*, "
           "const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, float, __nv_bfloat16*, float*, int64_t, long long*);\n"
           "X\n cuobjdump -sass k.cubin")
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return r.stdout + r.stderr


@app.local_entrypoint()
def main(mode: int = 3, g: int = 16, out: str = "artifacts/cuda_fused/sass.txt"):
    text = sass.remote(mode, g)
    Path(out).write_text(text)
    print(f"wrote {out}: {len(text.splitlines())} lines")
