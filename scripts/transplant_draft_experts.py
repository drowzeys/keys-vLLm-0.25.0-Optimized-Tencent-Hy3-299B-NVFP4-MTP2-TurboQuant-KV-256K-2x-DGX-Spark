#!/usr/bin/env python3
"""Transplant hy3 draft-layer (80) routed experts from 0xSero (CT-NVFP4, dequantized
to BF16) into a derived r0b0tlab checkpoint. r0b0tlab's v1.1 export shipped layer 80
with NO mlp.experts.* (17 of 593 modules) -> draft acceptance 17%. Layer 80 is in
r0b0tlab's quant exclude list, so BF16 tensors are exactly what the loader expects.

Dequant convention (vLLM compressed_tensors w4a4 + nvfp4_emulation_utils):
  W = e2m1(nibble) * fp8_e4m3(weight_scale_group) / weight_global_scale_stored
  weight_packed uint8 [out, in/2]; byte j -> elements 2j (low nibble), 2j+1 (high);
  weight_scale fp8_e4m3 [out, in/16] (group 16 along input dim).
"""
import json, glob, os, sys
import torch
from safetensors.torch import safe_open, save_file

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

def dequant(packed: torch.Tensor, scale_fp8: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    out, half = packed.shape
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    def decode(nib):
        mag = (nib & 0x07).long()
        val = E2M1[mag]
        sign = torch.where((nib >> 3) & 1 == 1, -1.0, 1.0)
        return val * sign
    vals = torch.empty(out, half * 2, dtype=torch.float32)
    vals[:, 0::2] = decode(lo)
    vals[:, 1::2] = decode(hi)
    scales = scale_fp8.to(torch.float32) / gscale.to(torch.float32)  # [out, in/16]
    vals = vals.view(out, -1, 16) * scales.unsqueeze(-1)
    return vals.view(out, half * 2).to(torch.bfloat16)

def main():
    sero_snap = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--0xSero--Hy3-299B-NVFP4/snapshots/*/"))[0]
    r0b_snap = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--r0b0tlab--Hy3-295B-NVFP4/snapshots/*/"))[0]
    sero_idx = json.load(open(sero_snap + "model.safetensors.index.json"))["weight_map"]
    r0b_idx_path = r0b_snap + "model.safetensors.index.json"
    r0b_idx = json.load(open(r0b_idx_path))
    r0b_map = r0b_idx["weight_map"]

    have = {k.rsplit(".weight", 1)[0] for k in r0b_map if ".layers.80." in k}
    modules = sorted({k.rsplit(".weight_packed", 1)[0]
                      for k in sero_idx if ".layers.80." in k and k.endswith(".weight_packed")
                      and k.rsplit(".weight_packed", 1)[0].replace("model.layers.80.", "")
                      .startswith("mlp.experts.")})
    print(f"transplanting {len(modules)} expert modules", flush=True)

    files = sorted({sero_idx[m + suf] for m in modules for suf in
                    (".weight_packed", ".weight_scale", ".weight_global_scale")})
    handles = {f: safe_open(sero_snap + f, framework="pt", device="cpu") for f in files}
    def get(name):
        return handles[sero_idx[name]].get_tensor(name)

    new_tensors = {}
    for i, m in enumerate(modules):
        w = dequant(get(m + ".weight_packed"), get(m + ".weight_scale"),
                    get(m + ".weight_global_scale"))
        new_tensors[m + ".weight"] = w
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(modules)}", flush=True)

    total = sum(t.numel() * 2 for t in new_tensors.values())
    print(f"dequantized: {total/1e9:.2f} GB bf16", flush=True)

    # Derived snapshot: symlinks to original files + new shard + rewritten index
    d = os.path.expanduser(
        "~/.cache/huggingface/hub/models--r0b0tlab--Hy3-295B-NVFP4-draftfix/snapshots/main/")
    os.makedirs(d, exist_ok=True)
    rel = os.path.relpath(r0b_snap, d)
    for f in os.listdir(r0b_snap):
        if f == "model.safetensors.index.json":
            continue
        link = d + f
        if not os.path.lexists(link):
            os.symlink(os.path.join(rel, f), link)
    shard = "draft-experts-transplant.safetensors"
    save_file(new_tensors, d + shard)
    for name in new_tensors:
        r0b_map[name] = shard
    r0b_idx["metadata"]["total_size"] = r0b_idx["metadata"].get("total_size", 0) + total
    json.dump(r0b_idx, open(d + "model.safetensors.index.json", "w"))
    print(f"derived checkpoint ready: {d}", flush=True)
    print("sanity: sample tensor", list(new_tensors)[0],
          new_tensors[list(new_tensors)[0]].shape,
          f"absmax={new_tensors[list(new_tensors)[0]].float().abs().max():.4f}", flush=True)

if __name__ == "__main__":
    main()
