"""Print the index-row layout of every workload (valid count, last valid position, per-CTA load)."""
import modal

app = modal.App("dsa-inspect-workloads")
image = modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest").pip_install("safetensors")
vol = modal.Volume.from_name("flashinfer-trace")
DEF = "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64"


@app.function(image=image, volumes={"/data": vol}, timeout=600)
def inspect() -> str:
    import glob, json, os
    import torch
    from safetensors.torch import load_file
    out = []
    files = glob.glob(f"/data/workloads/**/{DEF}*.jsonl", recursive=True)
    out.append(str(files))
    for line in open(files[0]):
        w = json.loads(line)["workload"]
        inp = w["inputs"]
        si = inp["sparse_indices"]
        path = si["path"]
        path = path if os.path.isabs(path) else os.path.join("/data", path)
        t = load_file(path)[si["tensor_key"]]
        T = t.shape[0]
        kv = inp.get("ckv_cache", {})
        desc = []
        for r in range(T):
            row = t[r]
            valid = (row >= 0)
            pos = valid.nonzero().flatten()
            last = int(pos.max()) if pos.numel() else -1
            per_cta = max(((pos % 16) == s).sum().item() for s in range(16)) if pos.numel() else 0
            maxslot = int((pos // 16).max()) + 1 if pos.numel() else 0
            desc.append(f"{int(valid.sum())}/{last}/{per_cta}/{maxslot}")
        out.append(f"{w['uuid'][:8]} T={T} axes={w['axes']} rows(valid/last/maxPerCTA/maxSlot)=" + " ".join(desc))
    return "\n".join(out)


@app.local_entrypoint()
def main():
    print(inspect.remote())
