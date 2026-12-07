"""Make parity cases for the native V12 heads runner: heads.onnx inputs plus its ONNX Runtime outputs.

For a ``split_v10_opt`` export directory (``keypoints_npu.onnx``, ``heads.onnx``, ``manifest.json``) this writes
``OUT/<set>/`` with one float32 file per heads input and one ``ref_<output>.f32`` per heads output (hand-major,
``n`` hands, ``meta.txt`` holds ``n``). ``v12_heads_bench --check OUT/<set>`` runs the native heads on the same
inputs and reports the error. Sets:

* ``synthetic``: ``export_v9_split.synthetic_inputs`` crops (uniform noise images, random stereo geometry, some
  mono hands) through the ORT trunk ``keypoints_npu.onnx`` -- the export_check inputs.
* ``real``: crops of a real Frame NIR stereo pair (``--real-pgm LEFT RIGHT``, robust-normalized) through the ORT
  trunk, with random geometry. Stereo and mono hands.
* ``random``: Gaussian heads inputs (no trunk), wide logit range so the peak search sees sharp and flat maps.
* ``dsp``: ``--dsp-outputs DIR``: the four W8A16 program outputs (``bench0_{0..3}.f32``, NHWC, ``npu_hands``
  crops side by side) of the deployed CDSP program, unpacked like the runtime, with geometry from ``synthetic``.

Example (repository root):

    NIR=/Users/owenelliott/orca/workspaces/synthetic-hand-render/cowfish/stereo_nir_hands
    "$NIR/.venv/bin/python" samples/hand-tracking/tools/v12_heads_parity.py --project "$NIR" \\
        /tmp/v12_bench/acc_192x192_b1232_f64/out OUT_DIR \\
        --real-pgm "$NIR/captures/slam_left_tracking.pgm" "$NIR/captures/slam_right_tracking.pgm"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HEAD_INPUTS = ["hm_disp", "s_feat", "pose8", "f16_pool", "sat4", "geometry", "second_valid"]
HEAD_OUTPUTS = ["keypoints", "disparity", "visibility_logit", "keypoints_hm", "disparity_hm",
                "hand_existence_logit", "correct_side_logit"]


def read_pgm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    pos += 1
    w, h = int(parts[1]), int(parts[2])
    return np.frombuffer(data[pos:pos + w * h], np.uint8).reshape(h, w).astype(np.float32)


def robust_normalize(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [2.0, 98.0])
    if hi - lo < 1e-3 * max(1.0, abs(hi)):
        return np.full(x.shape, 0.5, np.float32)
    return np.clip((x - lo) / (hi - lo), -0.5, 1.5).astype(np.float32)


def random_geometry(rng, n: int) -> np.ndarray:
    geo = np.zeros((n, 8), np.float32)
    geo[:, 0] = 160.0 + 20 * rng.random(n)
    geo[:, 1] = rng.uniform(-200, 50, n)
    geo[:, 2] = rng.uniform(-150, -40, n)
    geo[:, 3] = 0.07
    geo[:, 4] = rng.uniform(0.3, 0.6, n)
    geo[:, 5] = rng.random(n) > 0.5
    geo[:, 6] = rng.uniform(0, 0.4, n)
    geo[:, 7] = rng.uniform(0, 0.4, n)
    return geo


def real_crops(left: Path, right: Path, size: int, n: int, rng) -> np.ndarray:
    """n stereo crops [n, 2, size, size]: view 1 is the right image a few pixels left (a stereo shift)."""
    li, ri = read_pgm(left), read_pgm(right)
    h, w = li.shape
    out = np.zeros((n, 2, size, size), np.float32)
    for k in range(n):
        side = int(rng.integers(size, min(h, w) // 2))
        y = int(rng.integers(0, h - side))
        x = int(rng.integers(32, w - side))
        dx = int(rng.integers(0, 32))
        for v, (img, xx) in enumerate(((li, x), (ri, x - dx))):
            patch = img[y:y + side, xx:xx + side]
            idx = (np.arange(size) + 0.5) * side / size - 0.5
            iy = np.clip(np.round(idx).astype(int), 0, side - 1)
            out[k, v] = robust_normalize(patch[np.ix_(iy, iy)])
    return out


def trunk_inputs(ex, sess_trunk, crops, sv, geo, rows: int, hands: int, rng):
    """export_v10_opt_split's chain: resize rows, pack (with physical channels), ORT trunk, unpack."""
    n_all = len(crops)
    outs = {k: [] for k in HEAD_INPUTS}
    for s in range(0, n_all, hands):
        c, s_, g = crops[s:s + hands], sv[s:s + hands], geo[s:s + hands]
        raw_sat = (rng.random(c.shape) > 0.95).astype(np.float32)
        raw_luma = np.clip(c * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        valid = np.ones_like(c, np.float32)
        cr, rs, rl, vm = (ex.resize_rows(t, rows) for t in (c, raw_sat, raw_luma, valid))
        pc, pm, sat4 = ex.npu_pack(cr, s_, g, hands, rs, rl, vm)
        o = sess_trunk.run(None, {"crops_s2d4": pc, "glare_masks": pm})
        hd, sf, pose, pool = ex.npu_unpack(*o, len(c), hands)
        for k, v in zip(HEAD_INPUTS, (hd, sf, pose, pool, sat4, g, s_)):
            outs[k].append(np.ascontiguousarray(v, np.float32))
    return {k: np.concatenate(v) for k, v in outs.items()}


def dsp_inputs(ex, entry: dict, dsp_dir: Path, geo: np.ndarray, rng) -> dict:
    hands = int(entry["npu_hands"])
    shapes = ex.expected_outputs(entry)
    tens = []
    for i, name in enumerate(["hm_disp", "s_feat", "pose8", "f16"]):  # program outputs in NPU_OUTPUTS order
        shp = shapes[name]
        a = np.fromfile(dsp_dir / f"bench0_{i}.f32", np.float32)
        if a.size != int(np.prod(shp)):
            raise SystemExit(f"{dsp_dir}/bench0_{i}.f32: {a.size} values, expected {name} {shp}")
        tens.append(np.ascontiguousarray(a.reshape(shp).transpose(0, 3, 1, 2)))  # NHWC -> NCHW
    hd, sf, pose, pool = ex.npu_unpack(*tens, hands, hands)
    h4, w4 = hd.shape[-2:]
    sat4 = (rng.random((hands, 2, h4, w4)) > 0.9).astype(np.float32) * rng.random((hands, 2, h4, w4)).astype(np.float32)
    sv = np.ones(hands, np.float32)
    return dict(zip(HEAD_INPUTS, (hd, sf, pose, pool, sat4.astype(np.float32), geo[:hands], sv)))


def random_inputs(entry: dict, n: int, rng) -> dict:
    h4, w4 = entry["npu_hm_rows"], entry["npu_hm_cols"]
    h8, w8 = entry["npu_pose_rows"], entry["npu_pose_cols"]
    hm = rng.normal(0, 1, (n, 2, 42, h4, w4)).astype(np.float32)
    hm[:, :, :21] *= rng.uniform(0.5, 6.0, (n, 2, 21, 1, 1)).astype(np.float32)
    hm[:, :, 21:] *= 0.3
    sv = (rng.random(n) > 0.25).astype(np.float32)
    return dict(
        hm_disp=hm,
        s_feat=np.abs(rng.normal(0, 1, (n, 2, 16, h4, w4))).astype(np.float32),
        pose8=np.abs(rng.normal(0, 1, (n, 2, 32, h8, w8))).astype(np.float32),
        f16_pool=np.abs(rng.normal(0, 1, (n, 2, entry["npu_f16_channels"]))).astype(np.float32),
        sat4=(rng.random((n, 2, h4, w4)) > 0.9).astype(np.float32),
        geometry=random_geometry(rng, n),
        second_valid=sv,
    )


def write_set(out: Path, ins: dict, sess_heads, hands: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    n = len(ins["second_valid"])
    refs = {k: [] for k in HEAD_OUTPUTS}
    for s in range(0, n, hands):
        feed = {k: np.ascontiguousarray(v[s:s + hands]) for k, v in ins.items()}
        for k, v in zip(HEAD_OUTPUTS, sess_heads.run(None, feed)):
            refs[k].append(v.astype(np.float32))
    for k, v in ins.items():
        np.ascontiguousarray(v, np.float32).tofile(out / f"{k}.f32")
    for k, v in refs.items():
        np.ascontiguousarray(np.concatenate(v), np.float32).tofile(out / f"ref_{k}.f32")
    (out / "meta.txt").write_text(f"n {n}\nhands {hands}\n")
    return {"n": n, "stereo": int(ins["second_valid"].sum())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--sets", default="synthetic,real,random,dsp")
    p.add_argument("--real-pgm", type=Path, nargs=2, default=None)
    p.add_argument("--dsp-outputs", type=Path, default=None, help="dir with the program's bench0_{0..3}.f32")
    p.add_argument("--n", type=int, default=64, help="hands per set (multiple of the manifest's npu_hands)")
    a = p.parse_args(argv)
    sys.path.insert(0, str(a.project / "src"))
    sys.path.insert(0, str(a.project / "scripts" / "frame_dsp"))
    import onnxruntime as ort
    import export_v10_opt_split as ex
    import export_v9_split as v9

    entry = json.loads((a.export_dir / "manifest.json").read_text())["keypoints"]
    size, rows, hands = int(entry["size"]), int(entry["npu_crop_rows"]), int(entry["npu_hands"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    st = ort.InferenceSession(str(a.export_dir / "keypoints_npu.onnx"), so, providers=["CPUExecutionProvider"])
    sh = ort.InferenceSession(str(a.export_dir / "heads.onnx"), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(12)
    summary = {}
    syn_geo = None
    for name in a.sets.split(","):
        if name == "synthetic":
            crops, sv, geo = [], [], []
            for _ in range(a.n // 16):
                c, s_, g = v9.synthetic_inputs(rng, 16, size)
                s_ = (rng.random(16) > 0.25).astype(np.float32)
                c[s_ == 0, 1] = 0.0
                g[s_ == 0, 7] = 0.0
                crops.append(c), sv.append(s_), geo.append(g)
            crops, sv, geo = np.concatenate(crops), np.concatenate(sv), np.concatenate(geo)
            syn_geo = geo
            ins = trunk_inputs(ex, st, crops, sv, geo, rows, hands, rng)
        elif name == "real":
            if a.real_pgm is None:
                continue
            crops = real_crops(a.real_pgm[0], a.real_pgm[1], size, a.n, rng)
            sv = (rng.random(a.n) > 0.25).astype(np.float32)
            crops[sv == 0, 1] = 0.0
            geo = random_geometry(rng, a.n)
            geo[sv == 0, 7] = 0.0
            ins = trunk_inputs(ex, st, crops, sv, geo, rows, hands, rng)
        elif name == "random":
            ins = random_inputs(entry, a.n, rng)
        elif name == "dsp":
            if a.dsp_outputs is None:
                continue
            geo = syn_geo if syn_geo is not None else random_geometry(rng, hands)
            ins = dsp_inputs(ex, entry, a.dsp_outputs, geo, rng)
        else:
            raise SystemExit(f"unknown set {name}")
        summary[name] = write_set(a.output / name, ins, sh, hands)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
