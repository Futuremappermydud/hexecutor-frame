"""Pack the CPU heads of a V12 student checkpoint (``trunk='v10_opt_dsp'``) for the native runner.

The native runner (``nirhands/v12_heads.hpp``) replaces ``heads.onnx`` from ``export_v10_opt_split.py``: same seven
inputs, same seven outputs. This script writes the weights of every non-DSP module plus the decode options into
one flat file (``heads.v12w``, next to ``heads.onnx`` by default):

    magic "NV12HDS1" | u32 header bytes | header text ("key value" lines) |
    records: u32 name bytes, name, u32 ndim, i32 dims[ndim], float32 data

Example from the repository root (``--project`` is the stereo_nir_hands checkout that trained the model):

    NIR=/Users/owenelliott/orca/workspaces/synthetic-hand-render/cowfish/stereo_nir_hands
    "$NIR/.venv/bin/python" samples/hand-tracking/tools/pack_v12_heads.py --project "$NIR" \\
        /tmp/v12_bench/acc_192x192_b1232_f64/ckpt.pt /tmp/v12_bench/acc_192x192_b1232_f64/out/heads.v12w
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

MAGIC = b"NV12HDS1"


def load_student(project: Path, ckpt_path: Path):
    sys.path.insert(0, str(project / "src"))
    import torch
    from nirhands.training import model as mm

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = mm.model_from_checkpoint(ckpt).eval()
    if getattr(net, "trunk", "") != "v10_opt_dsp":
        raise SystemExit(f"{ckpt_path}: trunk {getattr(net, 'trunk', None)!r}, expected 'v10_opt_dsp'")
    if getattr(net, "qat", False):
        from nirhands.training.qat import unwrap_qat
        unwrap_qat(net)
    return net, ckpt


def header(m, net, ckpt) -> dict:
    o = m.v12
    rows = int(m.crop_height)
    size = int(ckpt["args"]["size"])
    if m.pair_topk != 3:
        raise SystemExit(f"pair_topk {m.pair_topk}: the native runner is built for 3")
    if m.transformer.layers[0].nhead != 4 or m.d_model != 96:
        raise SystemExit("the native runner is built for d_model 96, 4 heads")
    if o.seed_corrupt_prob or o.hm_swap_aug_prob:
        pass  # training-only augmentations; eval decode ignores them
    flags = dict(
        size=size, rows=rows, d_model=m.d_model, token_dim=m.token_dim, nhead=4,
        ffn=m.transformer.layers[0].ffn[0].out_features, num_layers=len(m.transformer.layers),
        refine_blocks=1 + len(m.refine_extra_blocks), refine_window=m.refine_window,
        refine_angle_scale=float(m.refine_angle_scale), local_argmax_window=m.local_argmax_window,
        nms_radius=o.nms_radius, pair_topk=m.pair_topk, pair_lambda_v=float(m.pair_lambda_v),
        pair_lambda_d=float(m.pair_lambda_d), hm_gate_floor=float(m.hm_gate_floor),
        sparse_epipolar=int(bool(m.sparse_epipolar)), adaptive_profile=int(bool(m.adaptive_profile)),
        handedness_head=int(bool(m.handedness_head)), existence_head=int(bool(m.existence_head)),
        cand_rerank=int(m.cand_rerank), bone_gate=int(m.bone_gate), norm_refine=int(m.norm_refine),
        v12_vis_decode=int(o.v12_vis_decode), v12_ikhm_seed=int(o.v12_ikhm_seed),
        v12_refine_peakvec=int(o.v12_refine_peakvec), v12_ik_selected=int(o.v12_ik_selected),
        v12_kin_fuse=int(o.v12_kin_fuse), v12_bounded_angles=int(o.v12_bounded_angles),
        v12_chain_decode=int(o.v12_chain_decode),
        sparse_planes=int(m.sparse_refiner.n_planes) if m.sparse_epipolar else 0,
        sparse_range_m=float(m.sparse_refiner.range_m) if m.sparse_epipolar else 0.0,
        c4=int(m.stage_widths[3]),
    )
    return flags


def tensors(m, net) -> dict:
    dsp = set(m.dsp_modules())
    out = {}
    for name, t in list(m.named_parameters()) + list(m.named_buffers()):
        if name.split(".")[0] in dsp:
            continue
        out[name] = t.detach().float().contiguous().numpy()
    out["mean_profile"] = net.mean_profile.detach().float().reshape(-1).numpy()
    return out


def write(path: Path, hdr: dict, tens: dict) -> None:
    text = "".join(f"{k} {v}\n" for k, v in hdr.items()).encode()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(text)))
        f.write(text)
        for name, a in tens.items():
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", a.ndim))
            f.write(struct.pack(f"<{a.ndim}i", *a.shape))
            f.write(a.astype("<f4").tobytes())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--project", type=Path, required=True, help="stereo_nir_hands checkout (provides nirhands)")
    a = p.parse_args(argv)
    net, ckpt = load_student(a.project, a.checkpoint)
    m = net.v3
    hdr, tens = header(m, net, ckpt), tensors(m, net)
    write(a.output, hdr, tens)
    n = sum(v.size for v in tens.values())
    print(f"{a.output}: {len(tens)} tensors, {n} values; " + " ".join(f"{k}={v}" for k, v in hdr.items()))


if __name__ == "__main__":
    main()
