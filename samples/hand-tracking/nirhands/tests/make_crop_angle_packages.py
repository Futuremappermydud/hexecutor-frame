"""Build the model packages test_crop_angle.cpp reads: untrained umetrack checkpoints with crop_angle (frame, and
temporal with a 32-channel projected memory), exported with export_nirhands_onnx.py, plus each package's
expected_vis.json (ONNX Runtime's visibility_logit for the test's crops and angles).

    NIR=/path/to/stereo_nir_hands
    "$NIR/.venv/bin/python" samples/hand-tracking/nirhands/tests/make_crop_angle_packages.py --project "$NIR" \\
        --output samples/hand-tracking/.work/nirhands-crop-angle

Zero-initialised layers (angle embedding, proj_out, prior and pose heads) get random weights, so the angle and
memory paths affect the outputs. Cycle counts and layouts don't depend on the weights.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

K, GRID, ANGLES = 96, 6, (0.31, 0.47)


def make_checkpoints(project: Path, out: Path) -> dict[str, Path]:
    sys.path.insert(0, str(project / "src"))
    import torch
    from nirhands.training.skeleton_model import SkeletonHandNet, TemporalSkeletonHandNet

    torch.manual_seed(0)
    arch = dict(width=32, norm="batch", act="relu", fusion="concat", max_shift=8, hidden=256, pool=3,
                trunk="umetrack", stem="s2", crop_angle=True, handedness_head=True)

    def randomise(m):
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().sum() == 0:
                    p.normal_(0, 0.05)
            for mod in m.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.running_mean.normal_(0, 0.1)
                    mod.running_var.uniform_(0.5, 1.5)
        return m.eval()

    args = dict(arch, size=K, tight_crop=True)
    paths = {"frame": out / "frame.pt", "temporal": out / "temporal.pt"}
    frame = randomise(SkeletonHandNet(**arch))
    torch.save({"args": dict(args, arch="skeleton"), "model": frame.state_dict()}, paths["frame"])
    temporal = randomise(TemporalSkeletonHandNet(temporal_prior=True, temporal_dt=True, memory_channels=32, **arch))
    torch.save({"args": dict(args, arch="temporal_skeleton", temporal_prior=True, temporal_dt=True,
                             memory_channels=32), "model": temporal.state_dict()}, paths["temporal"])
    return paths


def expected_vis(package: Path, temporal: bool) -> None:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(package / "keypoints.onnx"), providers=["CPUExecutionProvider"])
    crops = ((np.arange(2 * K * K) % 97) / 97.0 - 0.3).astype(np.float32).reshape(1, 2, K, K)
    angle_map = np.ascontiguousarray(np.broadcast_to(np.float32(ANGLES)[None, :, None, None], (1, 2, GRID, GRID)))
    feeds = {"crops": crops, "second_valid": np.ones(1, np.float32), "off_axis_map": angle_map}
    if temporal:  # a new track: zero memory and prior, running scale = this frame's (c0 = 1, c1 = 1/4)
        feeds.update(hidden=np.zeros((1, 32, GRID, GRID), np.float32),
                     prior_map=np.zeros((1, 69, GRID, GRID), np.float32),
                     scale_c0=np.ones((1, 32), np.float32), scale_c1=np.full((1, 32), 0.25, np.float32))
    vis = sess.run(["visibility_logit"], feeds)[0][0]
    (package / "expected_vis.json").write_text(json.dumps({"vis": [float(v) for v in vis]}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    exporter = Path(__file__).resolve().parents[2] / "tools" / "export_nirhands_onnx.py"
    for name, ckpt in make_checkpoints(args.project, args.output).items():
        package = args.output / name
        subprocess.run([sys.executable, str(exporter), "--project", str(args.project), "--checkpoint", str(ckpt),
                        "--output", str(package)], check=True, stdout=subprocess.DEVNULL)
        expected_vis(package, name == "temporal")
        print(f"{name}: {package}")


if __name__ == "__main__":
    main()
