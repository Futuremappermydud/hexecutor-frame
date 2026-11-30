"""Export the NIR hand detector and stereo keypoint network to ONNX for the native on-device pipeline.

Writes into ``--output`` (an ignored local directory):

* ``detector.onnx``: ``image`` float32 [2,1,S,S] (area-resized, per-image standardized views) -> ``maps``
  float32 [2,10,S/4,S/4] logits. BatchNorm folded.
* ``keypoints.onnx``: ``crops`` float32 [B,2,K,K] (robust-normalized crops, slot 1 zero when mono) and
  ``second_valid`` float32 [B]. A keypoint checkpoint returns ``keypoints``, ``disparity`` and
  ``visibility_logit``. A skeleton checkpoint returns auxiliary keypoints/disparity, visibility, absolute palm
  points, angles and scale; the native host applies forward kinematics and Procrustes, keeping SVD off the CDSP.
  ``crop_angle`` checkpoints take a third input ``off_axis_map`` [B,2,G,G]: the two slots' off-axis angles
  (``samples.SampleGeometry.off_axis``, geometry columns 6-7; slot 1 is 0 when mono) tiled over the grid where
  the model adds the angle embedding (1/16 for the umetrack trunk, 1/4 for hourglass; manifest
  ``off_axis_grid``). The embedding is a 1x1 conv on that map, so the add fuses into the conv as a residual: the
  QNN16 engine has no broadcast add. Temporal exports append the same input after ``scale_c1``.
* ``manifest.json``: source checkpoints with SHA-256, architecture, input sizes, the skeleton's mean profile,
  and the ONNX Runtime vs PyTorch check.
* With ``--npu-split-hands N`` (umetrack-trunk frame models): ``keypoints_npu.onnx``, the CDSP graph for N hands
  per call (``SkeletonNpuTrunkExport``; lower this one instead of ``keypoints.onnx``), and ``heads.onnx``, the
  host part (``SkeletonHeadsExport``). The manifest's ``npu_graph`` is then ``split_v1`` and the native pipeline
  packs and unpacks the NPU tensors as ``npu_split_pack`` / ``npu_split_unpack`` do.

The native pipeline reads sizes from the manifest. Example from the repository root:

    NIR=/Users/owenelliott/orca/workspaces/synthetic-hand-render/cowfish/stereo_nir_hands
    "$NIR/.venv/bin/python" samples/hand-tracking/tools/export_nirhands_onnx.py --project "$NIR" \\
        --output samples/hand-tracking/.work/nirhands-models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def angle_conv(m, off_axis_map):
    """SkeletonHandNet._angle_bias as a 1x1 conv over the tiled [B,2,G,G] angle map (same values, no broadcast)."""
    return F.conv2d(off_axis_map, m.angle_embed.weight[:, :, None, None], m.angle_embed.bias)


def off_axis_grid(m, size):
    """Side of the feature grid the angle embedding is added to (umetrack: 1/16 fused; hourglass: 1/4 fuse)."""
    return size // 16 if m.trunk == "umetrack" else size // 4


def off_axis_map(angles, grid):
    """[B,2] off-axis angles -> [B,2,grid,grid] NCHW (what the host feeds as ``off_axis_map``)."""
    a = np.asarray(angles, np.float32).reshape(-1, 2)
    return np.ascontiguousarray(np.broadcast_to(a[:, :, None, None], (a.shape[0], 2, grid, grid)))


class _MapAngleBias:
    """Within the block, ``model._angle_bias`` takes the tiled map in place of ``view_angle`` and returns the
    full [B,C,G,G] bias from ``angle_conv`` (so ``fused + bias`` is a same-shape residual add)."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        m = self.model
        m._angle_bias = lambda view_angle, second_valid: None if view_angle is None else angle_conv(m, view_angle)
        return m

    def __exit__(self, *exc):
        del self.model._angle_bias


class KeypointExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, crops, second_valid):
        out = self.model(crops, second_valid)
        return out["keypoints"], out["disparity"], out["visibility_logit"]


class SkeletonKeypointExport(nn.Module):
    """Skeleton network up to its CDSP-friendly outputs; the host owns FK and the 3x3 Procrustes solve."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, crops, second_valid, off_axis_map=None):
        from nirhands.training import skeleton as sk
        from nirhands.training.model import soft_argmax

        m = self.model
        b, _, s, _ = crops.shape
        if hasattr(m, "temporal_cell"):
            raise SystemExit("use TemporalSkeletonKeypointExport for temporal skeleton checkpoints")
        if m.crop_angle and off_axis_map is None:
            raise SystemExit("this checkpoint was trained with crop_angle: the export needs off_axis_map")
        with _MapAngleBias(m):
            u0, d2 = m._trunk(crops, second_valid, view_angle=off_axis_map if m.crop_angle else None)[:2]
        heatmaps = m.heatmap_head(u0)
        kp_hm, probs = soft_argmax(heatmaps * m.temperature, s)
        disp_hm = (probs * m.disparity_head(u0)).sum(dim=(2, 3))
        visibility_logit = m.visibility_head(u0.mean(dim=(2, 3)))
        pool_target = getattr(m, "pool", 4)
        kernel = m.pose_conv(d2).shape[-1] // pool_target
        pooled = F.avg_pool2d(m.pose_conv(d2), kernel).flatten(1)
        aux = torch.cat([kp_hm.detach().flatten(1), disp_hm.detach()], dim=1)
        feat = torch.cat([pooled, aux], dim=1)
        scale = 1.0 + 0.25 * torch.tanh(m.scale_mlp(feat)[:, 0])
        profile = m.mean_profile[None].to(feat.dtype) * scale.detach()[:, None]
        hidden = m.pose_mlp(torch.cat([feat, m.profile_embed(profile / 0.1)], dim=1))
        palm_points = (m.init_palm + m.palm_out(hidden)).reshape(b, len(sk.PALM_JOINTS), 3) * 0.1
        angles = m.angle_out(hidden).reshape(b, sk.NUM_BONES, 2)
        return kp_hm, disp_hm, visibility_logit, palm_points.reshape(b, -1), angles.reshape(b, -1), scale


# ---- split NPU graph for umetrack-trunk frame models (--npu-split-hands; cowfish docs/dsp_architecture_search_2026-11-22.md)
# Same weights and outputs as SkeletonKeypointExport, written so QAIRT/QNN16 lowers it without layout ops: the views
# arrive view-major in the batch and are joined by batch slices + channel concat (no [2B,C]->[B,2C] reshape), the
# valid flag arrives as tiled maps, and the graph stops before the soft-argmax. The host runs heads.onnx
# (SkeletonHeadsExport: softmax, soft-argmax, visibility / scale / pose MLPs, ~0.3 MMAC per hand). full_v3 b2 on
# the Frame CDSP: 15.7 -> 9.0 ms for both hands.
NPU_SPLIT_GATE = 4096.0  # relu(x - GATE * mono): zeroes the post-ReLU features of mono hands' slot 1


def _npu_gate(x, mono_map):
    """``x * (1 - mono)`` for post-ReLU ``x`` and a 0/1 tiled mono map, as a bias-free 1x1 conv on the map with ``x``
    as its residual (the engine has no broadcast or standalone elementwise add). A stereo hand adds an exact zero
    in any summation order."""
    w = torch.full((x.shape[1], 1, 1, 1), -NPU_SPLIT_GATE, dtype=x.dtype)
    return F.relu(F.conv2d(mono_map, w) + x)


def _wcat(t):
    """[B,C,H,W] -> [1,C,H,B*W]: hands side by side along width, so each output is one 4D tile tensor (wide flat
    outputs are split by QAIRT into slices qnn16_program.py can't lower)."""
    return torch.cat([t[i:i + 1] for i in range(t.shape[0])], dim=3)


def _fold_conv_bn(conv, bn):
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0])
    s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    return w * s[:, None, None, None], (b - bn.running_mean) * s + bn.bias.detach()


def npu_split_supported(m):
    """umetrack-trunk frame models with BatchNorm + ReLU; RepVGG layers (reparameterized before export) and
    fuse_stage 2 included. The s2d4 stem is not: its 16-channel first conv needs host-side unshuffling."""
    return (getattr(m, "trunk", "") == "umetrack" and getattr(m, "norm", "") == "batch" and
            getattr(m, "act", "") == "relu" and not hasattr(m, "temporal_cell") and
            not getattr(m, "spatial_head", False) and not getattr(m, "mixstyle", False) and
            getattr(m, "stem_kind", "s2") != "s2d4")


class SkeletonNpuTrunkExport(nn.Module):
    """DSP part of the split graph. Inputs (this order, so the Q16P program's first input has the hand count B as
    its batch): ``mono16`` [B,1,G,G] and ``mono8`` [B,1,M,M] (1 - second_valid tiled at 1/16 and at the resolution
    where slot 1 is masked: 1/8, or 1/4 for fuse_stage 2 models, manifest npu_mono_grid; 1 for unused batch slots),
    ``crops_vm`` [2B,1,K,K] (slot 0 of hands 0..B-1, then slot 1 of hands 0..B-1; slot 1 zero when mono) and, for
    crop_angle models, ``off_axis_map`` [B,2,G,G]. Outputs: ``maps`` [1,42,2G,B*2G] (21 heatmap logits times the
    learned temperature, then 21 disparity maps), ``vis_feat`` [B,C] (mean of the 1/8 heatmap features) and
    ``pose_feat`` [1,P,p,B*p] (pooled pose features); see ``npu_split_unpack``."""

    def __init__(self, model):
        super().__init__()
        m = model.eval()
        if not npu_split_supported(m):
            raise SystemExit("--npu-split-hands needs a non-temporal umetrack trunk with BatchNorm and ReLU (and not "
                             "the s2d4 stem)")
        if hasattr(m, "reparameterize"):
            m.reparameterize()  # RepVGG layers -> one 3x3 conv each
        self.model = m
        self.mid_fusion = getattr(m, "fuse_stage", 4) == 2
        self.register_buffer("head_w", torch.cat([m.heatmap_head.weight * m.temperature,
                                                  m.disparity_head.weight], 0).detach())
        self.register_buffer("head_b", torch.cat([m.heatmap_head.bias * m.temperature,
                                                  m.disparity_head.bias], 0).detach())
        if self.mid_fusion:  # valid_act(low + e * valid) = act(low + e - e * mono): bias e, weight -e on the mono map
            e = m.valid_embed.detach()
            self.register_buffer("valid_w", -e[:, None, None, None].clone())
            self.register_buffer("valid_b", e.clone())
            return
        fw, fb = _fold_conv_bn(m.fuse[0][0], m.fuse[0][1])
        c = m.fuse[0][0].in_channels // 2  # both views' 1/16 channels + the valid channel
        self.register_buffer("fuse_w", fw[:, :2 * c].contiguous())
        # valid channel v * w_v = w_v - mono * w_v: its weight joins the bias, minus a conv on the mono map
        self.register_buffer("fuse_b", fb + fw[:, 2 * c:, 0, 0].sum(1))
        self.register_buffer("fuse_m", -fw[:, 2 * c:].contiguous())

    def forward(self, mono16, crops_vm, mono8, off_axis_map=None):
        m = self.model
        b = mono16.shape[0]
        if self.mid_fusion:
            x = m.stage2(m.stage1(m.stem(crops_vm)))
            mid = m.stage3(torch.cat([x[:b], _npu_gate(x[b:], mono8)], 1))
            fused = m.valid_act(F.conv2d(mono16, self.valid_w, self.valid_b) + m.stage4(mid))
            if m.crop_angle:
                fused = fused + angle_conv(m, off_axis_map)
            up = F.interpolate(m.hm_lat(fused), size=mid.shape[-2:], mode="nearest")
            return self._heads(m, m.hm_fuse(torch.cat([up, mid], 1)), fused)
        mid = m.stage3(m.stage2(m.stage1(m.stem(crops_vm))))
        low = m.stage4(mid)
        joined = torch.cat([low[:b], _npu_gate(low[b:], mono16)], 1)
        pre = F.conv2d(joined, self.fuse_w, self.fuse_b) + F.conv2d(mono16, self.fuse_m)
        fused = m.fuse[1](F.relu(pre))
        if m.crop_angle:
            fused = fused + angle_conv(m, off_axis_map)
        up = F.interpolate(m.hm_lat(fused), size=mid.shape[-2:], mode="nearest")
        u0 = m.hm_fuse(torch.cat([up, mid[:b], _npu_gate(mid[b:], mono8)], 1))
        return self._heads(m, u0, fused)

    def _heads(self, m, u0, fused):
        maps = F.conv2d(u0, self.head_w, self.head_b)
        pose = m.pose_conv(fused)
        pooled = F.avg_pool2d(pose, pose.shape[-1] // m.pool)
        return _wcat(maps), F.adaptive_avg_pool2d(u0, 1).flatten(1), _wcat(pooled)


class SkeletonHeadsExport(nn.Module):
    """Host part of the split graph: ``maps`` [N,42,g,g], ``vis_feat`` [N,C], ``pose_feat`` [N,P,p,p] (per hand,
    NCHW) -> the six outputs of SkeletonKeypointExport."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.size = model.eval(), int(size)

    def forward(self, maps, vis_feat, pose_feat):
        from nirhands.training import skeleton as sk
        from nirhands.training.model import soft_argmax

        m = self.model
        b = maps.shape[0]
        j = sk.NUM_JOINTS
        kp_hm, probs = soft_argmax(maps[:, :j], self.size)
        disp_hm = (probs * maps[:, j:]).sum(dim=(2, 3))
        visibility_logit = m.visibility_head(vis_feat)
        feat = torch.cat([pose_feat.flatten(1), kp_hm.flatten(1), disp_hm], 1)
        scale = 1.0 + 0.25 * torch.tanh(m.scale_mlp(feat)[:, 0])
        profile = m.mean_profile[None].to(feat.dtype) * scale[:, None]
        hidden = m.pose_mlp(torch.cat([feat, m.profile_embed(profile / 0.1)], dim=1))
        palm_points = (m.init_palm + m.palm_out(hidden)).reshape(b, len(sk.PALM_JOINTS), 3) * 0.1
        angles = m.angle_out(hidden).reshape(b, sk.NUM_BONES, 2)
        return kp_hm, disp_hm, visibility_logit, palm_points.reshape(b, -1), angles.reshape(b, -1), scale


def npu_split_pack(crops, second_valid, angles, grid, mono_grid=None):
    """Host packing (numpy) of the native pipeline: [B,2,K,K] crops, [B] valid, [B,2] off-axis angles or None ->
    the trunk's NCHW inputs (mono16, crops_vm, mono8[, off_axis_map]); mono8 is mono_grid wide (default 2 * grid)."""
    b, _, k, _ = crops.shape
    mono_grid = 2 * grid if mono_grid is None else int(mono_grid)
    v = 1.0 - np.asarray(second_valid, np.float32).reshape(b, 1, 1, 1)
    out = [np.ascontiguousarray(np.broadcast_to(v, (b, 1, grid, grid))),
           np.ascontiguousarray(crops.transpose(1, 0, 2, 3).reshape(2 * b, 1, k, k)),
           np.ascontiguousarray(np.broadcast_to(v, (b, 1, mono_grid, mono_grid)))]
    if angles is not None:
        out.append(off_axis_map(angles, grid))
    return [o.astype(np.float32) for o in out]


def npu_split_unpack(maps, vis_feat, pose_feat, hands):
    """Trunk outputs (NCHW, as ORT returns them) -> per-hand heads inputs [N,42,g,g], [N,C], [N,P,p,p]."""
    def split(t):
        _, c, h, bw = t.shape
        return np.ascontiguousarray(t.reshape(c, h, hands, bw // hands).transpose(2, 0, 1, 3))
    return split(maps), np.ascontiguousarray(vis_feat), split(pose_feat)


class TemporalSkeletonKeypointExport(nn.Module):
    """One causal step of TemporalSkeletonHandNet with the recurrent state as explicit tensors, written so QAIRT
    lowers it to ops the QNN16 engine has (no elementwise Add/Sub outside conv residuals, no scalar Mul/Add).

    Inputs: ``crops``, ``second_valid``; ``hidden`` [1,M,h,h] (ConvGRU memory, zeros on a new track;
    M = the cell's memory width, 8w for the full-width cell);
    ``prior_map`` [1,P,h,h]: the prior vector (``host_prior``; zeros on a new track) tiled over the 1/16 grid, so
    ``prior_to_feat`` is a 1x1 conv whose output QAIRT fuses into a residual add; ``scale_c0`` / ``scale_c1``
    [1,32] (all entries equal): the running hand scale is ``c0 + c1 tanh(.)``, i.e. ``bias + keep * scale`` with
    ``(c0, c1) = (bias + keep, keep / 4)`` (``scale_weights``). The running scale enters only the profile
    embedding's Linear layer, so it is folded into that layer's weights.
    Outputs: the six skeleton outputs (``scale`` is this frame's raw scale; the host forms the running scale) and
    ``hidden_out``. ``prior_to_root`` (69 -> 3) runs on the host from the manifest weights.
    """

    WIDE = 32

    def __init__(self, model, fast_corr=True):
        super().__init__()
        self.model = model
        if not model.uses_prior:
            raise SystemExit("temporal export expects a temporal_prior model")
        # fast_corr (see _correlation): constant one-hot shift kernels and the block-diagonal channel-mean conv.
        self.fast_corr = bool(fast_corr) and model.trunk == "hourglass" and model.fusion == "corr"
        if not self.fast_corr:  # umetrack (late concat fusion) or --slow-corr: no correlation constants
            return
        with torch.no_grad():
            c = model.encoder(torch.zeros(1, 1, 96, 96)).shape[1]
        plus, minus = torch.zeros(c, 1, 3, 3), torch.zeros(c, 1, 3, 3)
        plus[:, 0, 1, 2] = 1.0   # out[x] = in[x + 1]
        minus[:, 0, 1, 0] = 1.0  # out[x] = in[x - 1]
        k = 2 * int(getattr(model, "max_shift", 8)) + 1
        mean = torch.zeros(k, k * c, 1, 1)
        for i in range(k):
            mean[i, i * c:(i + 1) * c] = 1.0 / c
        self.register_buffer("shift_plus", plus)
        self.register_buffer("shift_minus", minus)
        self.register_buffer("corr_mean", mean)
        side = torch.zeros(32, k * c, 1, 1)
        side[:k] = mean
        side_bias = torch.zeros(32)
        side_bias[k] = 1.0
        self.register_buffer("corr_side", side)
        self.register_buffer("corr_side_bias", side_bias)

    def _trunk(self, crops, second_valid, hidden, prior_map, off_axis_map=None):
        """SkeletonHandNet._trunk + ConvGRU with the 1 - u gate taken from negated gate weights."""
        m = self.model
        if m.crop_angle and off_axis_map is None:
            raise SystemExit("this checkpoint was trained with crop_angle: the export needs off_axis_map")
        if m.trunk == "umetrack":
            # The heatmap path (u0) comes from the fused features before the memory, as in the model.
            with _MapAngleBias(m):
                u0, d2 = m._umetrack_trunk(crops, second_valid, off_axis_map if m.crop_angle else None)
            pf = m.prior_to_feat
            d2 = d2 + F.conv2d(prior_map, pf.weight[:, :, None, None], pf.bias)
            d2, hidden_out = self._memory(d2, hidden)
            self._logits = torch.cat(self._gru_logits, 1).mean(dim=(2, 3))
            return u0, d2, hidden_out
        if m.trunk != "hourglass":
            raise SystemExit(f"temporal export: unknown trunk {m.trunk!r}")

        b, _, s, _ = crops.shape
        feats = m.encoder(crops.reshape(b * 2, 1, s, s))
        c, h = feats.shape[1], feats.shape[-1]
        feats = feats.reshape(b, 2, c, h, h)
        valid = second_valid.to(crops.dtype).reshape(b, 1, 1, 1)
        f0, f1 = feats[:, 0], feats[:, 1] * valid
        parts = [f0, f1, valid.expand(b, 1, h, h)]
        if self.fast_corr and m.fusion == "corr":
            # The fuse conv over cat(f0, f1, valid, corr) (64+64+1+17 channels) as a sum of convs over f0, f1 and a
            # 32-channel [corr, valid, 0...] map: the 146-channel concat runs on the engine's slow generic CONCAT
            # (~5M cycles) and the engine's CONV3X3 wants whole 32-channel input groups.
            side = self._correlation(f0, f1, m.max_shift, with_valid=True) * valid
            conv = m.fuse[0]
            w = conv.weight
            c = f0.shape[1]
            k = 2 * m.max_shift + 1
            w_side = torch.cat((w[:, 2 * c + 1:], w[:, 2 * c:2 * c + 1], w.new_zeros(w.shape[0], 32 - k - 1, 3, 3)), 1)
            x = (F.conv2d(f0, w[:, :c], padding=1) + F.conv2d(f1, w[:, c:2 * c], padding=1)
                 + F.conv2d(side, w_side, conv.bias, padding=1))
            x = m.fuse[1:](x)
        else:
            if m.fusion == "corr":
                parts.append(self._correlation(f0, f1, m.max_shift) * valid)
            x = m.fuse(torch.cat(parts, dim=1))
        if m.crop_angle:
            x = x + angle_conv(m, off_axis_map)
        d1 = m.down1(x)
        d2 = m.down2(d1)
        pf = m.prior_to_feat
        d2 = d2 + F.conv2d(prior_map, pf.weight[:, :, None, None], pf.bias)
        d2, hidden_out = self._memory(d2, hidden)
        u1 = m.up1(m.lat1(F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)) + d1)
        u0 = m.refine(m.lat0(F.interpolate(u1, size=x.shape[-2:], mode="bilinear", align_corners=False)) + x)
        # Spatial means are enough to force QAIRT to materialize the pre-activations, and a [1,4M] output is
        # assembled in fp16 (the QNN16 engine's CONCAT is fp16 only; wide spatial outputs get an fp32 concat).
        # Traced after the decoder, as before the projected cell existed, so V1-V4 exports stay byte-identical.
        self._logits = torch.cat(self._gru_logits, 1).mean(dim=(2, 3))
        return u0, d2, hidden_out

    def _memory(self, d2, hidden):
        """ConvGRUCell on the 1/16 features, written for QAIRT / QNN16. A projected cell (memory < 8w) runs on
        ``proj_in(d2)`` and adds ``proj_out(state)`` back (1x1 convs; the add fuses as a residual). The full-width
        cell lowers exactly as before (V1-V4 programs unchanged)."""
        cell = self.model.temporal_cell
        x = F.conv2d(d2, cell.proj_in.weight, cell.proj_in.bias) if cell.projected else d2
        C = x.shape[1]
        gw, gb = cell.gates.weight, cell.gates.bias
        # The pre-activations are also graph outputs (``gru_logits``): that keeps QAIRT from fusing the sigmoid /
        # tanh into the 3x3 convolutions (fused forms the QNN16 engine lacks); the standalone ops lower fine.
        # Each 3x3 conv over cat(d2, hidden) is split into a d2 conv plus a hidden conv (a residual add QAIRT
        # fuses): half the per-op weight staging, which keeps the program's scratch inside the engine region.
        w3, b3 = torch.cat((gw, -gw[:C])), torch.cat((gb, -gb[:C]))
        gate_logits = F.conv2d(x, w3[:, :C], b3, padding=1) + F.conv2d(hidden, w3[:, C:], padding=1)
        gates = torch.sigmoid(gate_logits)
        update, reset, keep = gates[:, :C], gates[:, C:2 * C], gates[:, 2 * C:]
        cw, cb = cell.candidate.weight, cell.candidate.bias
        cand_logits = F.conv2d(x, cw[:, :C], cb, padding=1) + F.conv2d(reset * hidden, cw[:, C:], padding=1)
        candidate = torch.tanh(cand_logits)  # QNN16 TANH op (engine 2026-11-21)
        hidden_out = keep * hidden + update * candidate
        if cell.projected:
            d2 = d2 + F.conv2d(hidden_out, cell.proj_out.weight, cell.proj_out.bias)
        else:
            d2 = d2 + hidden_out
        self._gru_logits = (gate_logits, cand_logits)  # _trunk turns these into the gru_logits output
        return d2, hidden_out

    def _correlation(self, f0, f1, max_shift, with_valid=False):
        """skeleton_model.epipolar_correlation with QNN16-friendly ops: f1 shifted by +-1 pixel per step with
        one-hot depthwise 3x3 convs (zero fill = the original zero pad), products with f0 and the per-shift channel
        means as one block-diagonal 1x1 conv. The original's W slices make QAIRT add ~40 transposes and run L2NORM
        on a transposed layout (~13M of ~58M DSP cycles)."""
        if not self.fast_corr:
            from nirhands.training.skeleton_model import epipolar_correlation
            return epipolar_correlation(f0, f1, max_shift)
        f0 = F.normalize(f0, dim=1)
        f1 = F.normalize(f1, dim=1)
        c = f0.shape[1]
        shifted = {0: f1}
        for s in range(1, max_shift + 1):
            shifted[s] = F.conv2d(shifted[s - 1], self.shift_plus[:c], padding=1, groups=c)
            shifted[-s] = F.conv2d(shifted[-(s - 1)], self.shift_minus[:c], padding=1, groups=c)
        products = torch.cat([f0 * shifted[s] for s in range(-max_shift, max_shift + 1)], dim=1)
        if with_valid:  # 32 channels: the 2K+1 correlations, a constant 1 (times valid: the valid channel), zeros
            return F.conv2d(products, self.corr_side, self.corr_side_bias)
        return F.conv2d(products, self.corr_mean[:, : products.shape[1]])

    def forward(self, crops, second_valid, hidden, prior_map, scale_c0, scale_c1, off_axis_map=None):
        from nirhands.training import skeleton as sk
        from nirhands.training.model import soft_argmax

        m = self.model
        b, _, s, _ = crops.shape
        u0, d2, hidden_out = self._trunk(crops, second_valid, hidden, prior_map, off_axis_map)
        heatmaps = m.heatmap_head(u0)
        kp_hm, probs = soft_argmax(heatmaps * m.temperature, s)
        disp_hm = (probs * m.disparity_head(u0)).sum(dim=(2, 3))
        visibility_logit = m.visibility_head(u0.mean(dim=(2, 3)))
        kernel = m.pose_conv(d2).shape[-1] // getattr(m, "pool", 4)
        pooled = F.avg_pool2d(m.pose_conv(d2), kernel).flatten(1)
        feat = torch.cat([pooled, kp_hm.flatten(1), disp_hm], dim=1)
        sm = m.scale_mlp
        last = sm[-1]
        tanh = torch.tanh(F.linear(sm[1](sm[0](feat)), last.weight.expand(self.WIDE, -1), last.bias.expand(self.WIDE)))
        scale = 1.0 + 0.25 * tanh[:, 0]
        # profile_embed[0](mean_profile * running / 0.1) = running * e + bias, running = c0 + c1 * tanh
        pe = m.profile_embed[0]
        e = pe.weight @ (m.mean_profile.to(pe.weight.dtype) / 0.1)
        spread = (e[:, None] / self.WIDE).expand(-1, self.WIDE)
        embed = m.profile_embed[1](F.linear(torch.cat((scale_c0, scale_c1 * tanh), 1),
                                            torch.cat((spread, spread), 1), pe.bias))
        hid = m.pose_mlp(torch.cat([feat, embed], dim=1))
        palm_points = (m.init_palm + m.palm_out(hid)).reshape(b, len(sk.PALM_JOINTS), 3) * 0.1
        angles = m.angle_out(hid).reshape(b, sk.NUM_BONES, 2)
        # hidden_out as 32-channel pieces (QAIRT's own chunking) for the same reason: no output concat. A 32-channel
        # memory is one piece: no Split at all (QAIRT can't squash a one-output Split).
        # (Inline, so the trace order and the V1-V4 exports stay byte-identical.)
        return (kp_hm, disp_hm, visibility_logit, palm_points.reshape(b, -1), angles.reshape(b, -1), scale,
                self._logits, *(hidden_out.split(32, dim=1) if hidden_out.shape[1] > 32 else (hidden_out,)))


def scale_weights(scale_prev, count):
    """(bias, keep): the running scale is ``bias + keep * scale`` (scale_prev + alpha (scale - scale_prev) after
    the first frame, alpha = 1 / min(count + 1, MAX_PROFILE_WINDOW); this frame's scale on a new track). The
    exported graph takes ``scale_c0 = bias + keep`` and ``scale_c1 = keep / 4``."""
    from nirhands.training.skeleton_model import MAX_PROFILE_WINDOW

    if count <= 0:
        return 0.0, 1.0
    alpha = 1.0 / min(count + 1.0, MAX_PROFILE_WINDOW)
    return (1.0 - alpha) * scale_prev, alpha


def host_prior(joints_world, velocity, geometry, world, size, dt, uses_dt):
    """numpy port of TemporalSkeletonHandNet._prior for one hand (the native host does the same).

    joints_world [21,3] previous skeleton output (world), velocity [3] (m/s for dt models, else m per step) or
    None, geometry [6] this crop, world [12] this crop's camera (row-major world->camera R, then centre)."""
    from nirhands.training import skeleton as sk
    from nirhands.training.skeleton_model import DEFAULT_DT_S, MAX_DT_S, VELOCITY_SCALE

    g = torch.as_tensor(geometry, dtype=torch.float64)[None]
    rot = np.asarray(world[:9], np.float64).reshape(3, 3)
    centre = np.asarray(world[9:12], np.float64)
    mirror = np.array([-1.0 if geometry[5] > 0.5 else 1.0, 1.0, 1.0])
    vel = np.zeros(3) if velocity is None else np.asarray(velocity, np.float64)
    prev = np.asarray(joints_world, np.float64)
    step = float(np.clip(dt, 1e-3, MAX_DT_S))
    if uses_dt:
        prev = prev + vel * step
    local = ((prev - centre) @ rot.T) * mirror
    kp, disp = sk.encode_model_frame(torch.from_numpy(local)[None], g, size)
    v_model = (rot @ vel) * mirror
    parts = [kp.flatten().numpy(), disp.flatten().numpy(), [1.0]]
    parts += [v_model, [10.0 * step, np.log(step / DEFAULT_DT_S)]] if uses_dt else [VELOCITY_SCALE * v_model]
    return np.clip(np.concatenate(parts), -4.0, 4.0).astype(np.float32)


def temporal_feeds(crops, second_valid, hidden, prior, bias, keep, grid, angles=None, angle_grid=None):
    """Graph inputs of one exported temporal step from the host state (``angles`` [2]: crop_angle models)."""
    wide = TemporalSkeletonKeypointExport.WIDE
    prior = np.asarray(prior, np.float32).reshape(1, -1)
    feeds = {"crops": crops, "second_valid": second_valid, "hidden": hidden,
             "prior_map": np.ascontiguousarray(np.broadcast_to(prior[:, :, None, None], (1, prior.shape[1], grid, grid))),
             "scale_c0": np.full((1, wide), bias + keep, np.float32), "scale_c1": np.full((1, wide), keep / 4.0, np.float32)}
    if angles is not None:
        feeds["off_axis_map"] = off_axis_map(angles, angle_grid)
    return feeds


def check_temporal(kp, sess, size, rng, steps=5):
    """Roll the exported step + host prior / decode for a few frames against model.step (max |diff| of keypoints,
    disparity and hidden state)."""
    from nirhands.training import skeleton as sk
    from nirhands.training.skeleton_model import TemporalSkeletonHandNet

    state, host = None, None
    worst = 0.0
    root_w = kp.prior_to_root.weight.detach().numpy().astype(np.float64)
    root_b = kp.prior_to_root.bias.detach().numpy().astype(np.float64)
    names = [i.name for i in sess.get_inputs()]
    hidden_shape = None
    for t in range(steps):
        crops = rng.uniform(-0.5, 1.5, (1, 2, size, size)).astype(np.float32)
        sv = np.ones(1, np.float32)
        geometry = np.array([2.0 * size, -0.5 + 0.1 * t, 0.25, 0.064, 0.45 + 0.01 * t, float(t % 2)], np.float32)
        angles = np.array([0.30 + 0.05 * t, 0.42 - 0.03 * t], np.float32) if kp.crop_angle else None
        if angles is not None:
            geometry = np.concatenate([geometry, angles])
        angle = 0.05 * t
        rot = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        world = np.concatenate([rot.flatten(), [0.01 * t, -0.02 * t, 0.005 * t]])
        dt = 1.0 / 30.0 * (1 + t % 2)
        with torch.no_grad():
            ref = kp.step(torch.from_numpy(crops), torch.from_numpy(sv), torch.from_numpy(geometry)[None],
                          state=state, world=torch.from_numpy(world)[None],
                          dt=torch.tensor([dt], dtype=torch.float32))
        state = ref["state"]
        if hidden_shape is None:
            hidden_shape = tuple(state.hidden.shape)
        if host is None:
            host = {"hidden": np.zeros(hidden_shape, np.float32), "prior": np.zeros((1, sess.get_inputs()[3].shape[1]), np.float32),
                    "scale_prev": np.ones(1, np.float32), "scale_count": np.zeros(1, np.float32),
                    "joints": None, "velocity": None}
        elif host["joints"] is not None:
            host["prior"] = host_prior(host["joints"], host["velocity"], geometry[:6], world, size, dt, kp.uses_dt)[None]
        bias, keep = scale_weights(float(host["scale_prev"][0]), float(host["scale_count"][0]))
        feeds = temporal_feeds(crops, sv, host["hidden"], host["prior"], bias, keep, hidden_shape[-1],
                               angles, off_axis_grid(kp, size))
        out = sess.run(None, {n: feeds[n] for n in names})
        kp_hm, disp_hm, vis, palm, angles, scale = out[:6]
        hidden_out = np.concatenate(out[7:], axis=1)
        running = (bias + keep * scale).astype(np.float32)
        delta = host["prior"] @ root_w.T + root_b
        kp_root = kp_hm.copy()
        disp_root = disp_hm.copy()
        kp_root[:, sk.ROOT_INDEX] += delta[:, :2]
        disp_root[:, sk.ROOT_INDEX] += delta[:, 2]
        g = torch.from_numpy(geometry[:6])[None]
        decoded = decode_skeleton_export(
            tuple(torch.from_numpy(v) for v in (kp_root, disp_root, vis, palm, angles, running)), kp.mean_profile, g, size)
        worst = max(worst, float(np.abs(ref["keypoints"].numpy() - decoded[0].numpy()).max()),
                    float(np.abs(ref["disparity"].numpy() - decoded[1].numpy()).max()),
                    float(np.abs(state.hidden.numpy() - hidden_out).max()))
        local = sk.decode_model_frame(decoded[0], decoded[1], g, size).double()[0].numpy()
        local = local * np.array([-1.0 if geometry[5] > 0.5 else 1.0, 1.0, 1.0])
        joints = local @ rot + world[9:12]
        if host["joints"] is not None:
            v = joints[sk.ROOT_INDEX] - host["joints"][sk.ROOT_INDEX]
            host["velocity"] = v / np.clip(dt, 1e-3, 0.5) if kp.uses_dt else v
        host.update(joints=joints, hidden=hidden_out, scale_prev=running, scale_count=host["scale_count"] + 1)
    return worst


def decode_skeleton_export(raw, mean_profile, geometry, size):
    """Apply the same host-side FK/Procrustes/root/encode contract as the native pipeline."""
    from nirhands.training import skeleton as sk

    kp_hm, disp_hm, visibility, palm, angles, scale = raw
    palm = palm.reshape(-1, len(sk.PALM_JOINTS), 3)
    palm = palm - palm[:, sk.PALM_JOINTS.index(sk.ROOT_INDEX):sk.PALM_JOINTS.index(sk.ROOT_INDEX) + 1]
    profile = mean_profile[None].to(scale.dtype) * scale.detach()[:, None]
    joints_rel = sk.pose_joints(profile, angles.reshape(-1, sk.NUM_BONES, 2), palm)
    joints_rel = joints_rel - joints_rel[:, sk.ROOT_INDEX:sk.ROOT_INDEX + 1]
    root = sk.decode_model_frame(kp_hm[:, sk.ROOT_INDEX:sk.ROOT_INDEX + 1],
                                 disp_hm[:, sk.ROOT_INDEX:sk.ROOT_INDEX + 1], geometry, size)
    keypoints, disparity = sk.encode_model_frame(joints_rel + root, geometry, size)
    return keypoints, disparity, visibility


def export_temporal(args, kp, ckpt, kp_path, kp_size, kp_onnx, output_names, det_onnx, det_path, det_size,
                    det_diff, rng):
    import onnxruntime as ort
    from nirhands.training.skeleton_model import PRIOR_DIM, PRIOR_DIM_DT

    export = TemporalSkeletonKeypointExport(kp, fast_corr=not args.slow_corr).eval()
    cell = kp.temporal_cell
    grid = kp_size // 16
    hidden_shape = (1, cell.memory, grid, grid)
    if cell.memory % 32:
        raise SystemExit(f"memory width {cell.memory}: the native host and QNN16 outputs expect multiples of 32")
    prior_dim = PRIOR_DIM_DT if kp.uses_dt else PRIOR_DIM
    outputs = output_names + ["gru_logits"] + [f"hidden_out{i}" for i in range(hidden_shape[1] // 32)]
    inputs = ["crops", "second_valid", "hidden", "prior_map", "scale_c0", "scale_c1"]
    wide = TemporalSkeletonKeypointExport.WIDE
    example = (torch.zeros(1, 2, kp_size, kp_size), torch.ones(1), torch.zeros(hidden_shape),
               torch.zeros(1, prior_dim, hidden_shape[-2], hidden_shape[-1]), torch.ones(1, wide), torch.full((1, wide), 0.25))
    angle_grid = off_axis_grid(kp, kp_size)
    if kp.crop_angle:
        inputs.append("off_axis_map")
        example = example + (torch.zeros(1, 2, angle_grid, angle_grid),)
    torch.onnx.export(export, example, str(kp_onnx), opset_version=args.opset, dynamo=False, input_names=inputs,
                      output_names=outputs, do_constant_folding=True)
    sess = ort.InferenceSession(str(kp_onnx), providers=["CPUExecutionProvider"])
    kp_diff = check_temporal(kp, sess, kp_size, rng)
    manifest = {
        "detector": {"onnx": det_onnx.name, "size": det_size, "checkpoint": str(det_path), "sha256": sha256(det_path),
                     "max_abs_diff_vs_pytorch": det_diff},
        "keypoints": {"onnx": kp_onnx.name, "size": kp_size, "arch": "temporal_skeleton",
                      "checkpoint": str(kp_path), "sha256": sha256(kp_path), "max_abs_diff_vs_pytorch": kp_diff,
                      "mean_profile": [float(v) for v in kp.mean_profile], "outputs": outputs, "inputs": inputs,
                      "pool": int(getattr(kp, "pool", 4)), "hidden_shape": list(hidden_shape),
                      "trunk": kp.trunk, "memory_channels": int(cell.memory),
                      "crop_angle": bool(kp.crop_angle), "off_axis_grid": int(angle_grid) if kp.crop_angle else 0,
                      "prior_dim": prior_dim, "temporal_dt": bool(kp.uses_dt), "temporal_prior": bool(kp.uses_prior),
                      "max_gap_s": 0.2, "scale_wide": wide, "fast_corr": export.fast_corr,
                      "prior_to_root_weight": kp.prior_to_root.weight.detach().double().flatten().tolist(),
                      "prior_to_root_bias": kp.prior_to_root.bias.detach().double().tolist(),
                      "tight_crop": bool(getattr(kp, "tight_crop", False) or ckpt["args"].get("tight_crop", False))},
        "opset": args.opset,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest["keypoints"].items()
                      if k not in ("mean_profile", "prior_to_root_weight")}, indent=2))
    if det_diff > 1e-3 or kp_diff > 1e-3:
        raise SystemExit("ONNX Runtime output does not match PyTorch")


def export_npu_split(args, kp, reference, size, crop_angle, rng, entry):
    """Write keypoints_npu.onnx (fixed batch of args.npu_split_hands hands, for QAIRT) and heads.onnx (dynamic
    batch, run by the host), check trunk + host packing + heads against ``reference`` (SkeletonKeypointExport) on
    stereo, mixed and mono hands, and record the split contract in the manifest entry."""
    import onnxruntime as ort

    hands, g = int(args.npu_split_hands), size // 16
    trunk = SkeletonNpuTrunkExport(kp).eval()
    mono_grid = size // 4 if trunk.mid_fusion else size // 8
    heads = SkeletonHeadsExport(kp, size).eval()
    names = ["mono16", "crops_vm", "mono8"] + (["off_axis_map"] if crop_angle else [])
    head_names = ["maps", "vis_feat", "pose_feat"]
    out_names = ["keypoints_hm", "disparity_hm", "visibility_logit", "palm_points", "angles", "scale"]
    example = npu_split_pack(np.zeros((hands, 2, size, size), np.float32), np.ones(hands, np.float32),
                             np.zeros((hands, 2), np.float32) if crop_angle else None, g, mono_grid)
    trunk_path, heads_path = args.output / "keypoints_npu.onnx", args.output / "heads.onnx"
    torch.onnx.export(trunk, tuple(torch.from_numpy(a) for a in example), str(trunk_path), opset_version=args.opset,
                      dynamo=False, input_names=names, output_names=head_names, do_constant_folding=True)
    with torch.no_grad():
        maps, vis, pose = trunk(*(torch.from_numpy(a) for a in example))
    heads_example = npu_split_unpack(maps.numpy(), vis.numpy(), pose.numpy(), hands)
    torch.onnx.export(heads, tuple(torch.from_numpy(a) for a in heads_example), str(heads_path),
                      opset_version=args.opset, dynamo=False, input_names=head_names, output_names=out_names,
                      dynamic_axes={n: {0: "hands"} for n in head_names + out_names}, do_constant_folding=True)
    st = ort.InferenceSession(str(trunk_path), providers=["CPUExecutionProvider"])
    sh = ort.InferenceSession(str(heads_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for valid in ([1.0] * hands, [1.0] + [0.0] * (hands - 1), [0.0] * hands):
        crops = rng.uniform(-0.5, 1.5, (hands, 2, size, size)).astype(np.float32)
        sv = np.asarray(valid, np.float32)
        crops[sv == 0, 1] = 0
        angles = (np.stack([0.3 + 0.1 * np.arange(hands), (0.45 - 0.05 * np.arange(hands)) * sv], 1).astype(np.float32)
                  if crop_angle else None)
        tm, tv, tp = st.run(None, dict(zip(names, npu_split_pack(crops, sv, angles, g, mono_grid))))
        got = sh.run(None, dict(zip(head_names, npu_split_unpack(tm, tv, tp, hands))))
        extra = (torch.from_numpy(off_axis_map(angles, g)),) if crop_angle else ()
        with torch.no_grad():
            ref = reference(torch.from_numpy(crops), torch.from_numpy(sv), *extra)
        worst = max(worst, *(float(np.abs(r.numpy() - x).max()) for r, x in zip(ref, got)))
    entry.update({"npu_graph": "split_v1", "npu_onnx": trunk_path.name, "heads_onnx": heads_path.name,
                  "npu_hands": hands, "npu_heatmap_grid": 2 * g, "npu_mono_grid": mono_grid,
                  "npu_pose_grid": int(kp.pool),
                  "npu_vis_channels": int(tv.shape[1]), "npu_pose_channels": int(tp.shape[1]),
                  "max_abs_diff_npu_split_vs_export": worst})
    return worst


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--detector", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--slow-corr", action="store_true",
                   help="temporal export: keep the original epipolar correlation ops (see _correlation)")
    p.add_argument("--npu-split-hands", type=int, default=0, metavar="N",
                   help="umetrack-trunk frame models: also write keypoints_npu.onnx (the CDSP graph for N hands per "
                        "call; lower it instead of keypoints.onnx) and heads.onnx (host heads), and mark the "
                        "manifest npu_graph split_v1. keypoints.onnx stays the ORT model")
    args = p.parse_args(argv)
    sys.path.insert(0, str(args.project / "src"))
    import onnxruntime as ort
    from nirhands.training import model as model_module
    from nirhands.training.detector import fold_batchnorm
    from nirhands.training.detector_train import load_detector

    runs = args.project.resolve().parent / "data" / "runs"
    det_path = args.detector or runs / "detector_s224" / "last.pt"
    from nirhands_pipeline import resolve_checkpoint
    if args.checkpoint:
        kp_path = resolve_checkpoint(args.checkpoint)
    else:
        local_tight96 = runs / "skeleton_tight96_ft4_fg" / "best.pt"
        if not local_tight96.exists():
            local_tight96 = runs / "skeleton_tight96_full_v1" / "best.pt"
        if local_tight96.exists():
            kp_path = local_tight96
        else:
            from huggingface_hub import hf_hub_download
            kp_path = Path(hf_hub_download(repo_id="FutureMapper/skeleton_tight96_ft4-fg", filename="best.pt"))
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    det, det_cfg = load_detector(det_path, "cpu")
    det_size = int(det_cfg["size"])
    det_onnx = args.output / "detector.onnx"
    torch.onnx.export(fold_batchnorm(det), (torch.zeros(2, 1, det_size, det_size),), str(det_onnx),
                      opset_version=args.opset, dynamo=False, input_names=["image"], output_names=["maps"],
                      do_constant_folding=True)
    x = rng.standard_normal((2, 1, det_size, det_size)).astype(np.float32)
    with torch.no_grad():
        ref = det(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(det_onnx), providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
    det_diff = float(np.abs(ref - got).max())

    ckpt = torch.load(kp_path, map_location="cpu", weights_only=False)
    if hasattr(model_module, "model_from_checkpoint"):
        kp = model_module.model_from_checkpoint(ckpt).eval()
        if hasattr(kp, "reparameterize"):
            kp.reparameterize()  # RepVGG layers fold into plain 3x3 convs (no-op for other models)
    else:
        kp = model_module.StereoKeypointNet(width=int(ckpt["args"]["width"])).eval()
        kp.load_state_dict(ckpt["model"])
    kp_size = int(ckpt["args"]["size"])
    skeleton = bool(getattr(kp, "needs_geometry", False))
    # eval(): torch.onnx.export restores the wrapper's mode afterwards, and a fresh wrapper is in train mode,
    # which would leave BatchNorm models on batch statistics for the PyTorch reference below.
    temporal = hasattr(kp, "temporal_cell")
    output_names = (["keypoints_hm", "disparity_hm", "visibility_logit", "palm_points", "angles", "scale"]
                    if skeleton else ["keypoints", "disparity", "visibility_logit"])
    kp_onnx = args.output / "keypoints.onnx"
    if temporal:
        return export_temporal(args, kp, ckpt, kp_path, kp_size, kp_onnx, output_names, det_onnx, det_path,
                               det_size, det_diff, rng)
    export = (SkeletonKeypointExport(kp) if skeleton else KeypointExport(kp)).eval()
    crop_angle = bool(skeleton and getattr(kp, "crop_angle", False))
    angle_grid = off_axis_grid(kp, kp_size) if crop_angle else 0
    input_names = ["crops", "second_valid"] + (["off_axis_map"] if crop_angle else [])
    example = (torch.zeros(2, 2, kp_size, kp_size), torch.ones(2))
    if crop_angle:
        example = example + (torch.zeros(2, 2, angle_grid, angle_grid),)
    torch.onnx.export(export, example, str(kp_onnx),
                      opset_version=args.opset, dynamo=False, input_names=input_names,
                      output_names=output_names,
                      dynamic_axes={n: {0: "batch"} for n in (*input_names, *output_names)},
                      do_constant_folding=True)
    sess = ort.InferenceSession(str(kp_onnx), providers=["CPUExecutionProvider"])
    kp_diff = raw_diff = 0.0
    for batch, valid in ((1, [1.0]), (3, [1.0, 0.0, 1.0])):
        crops = rng.uniform(-0.5, 1.5, (batch, 2, kp_size, kp_size)).astype(np.float32)
        sv = np.asarray(valid, np.float32)
        crops[sv == 0, 1] = 0
        geometry = torch.tensor([[2.0 * kp_size, -0.5, 0.25, 0.064, 0.45, float(i % 2)]
                                 for i in range(batch)], dtype=torch.float32)
        feeds = {"crops": crops, "second_valid": sv}
        extra = ()
        if crop_angle:  # slot 1's angle is 0 when mono, as samples.build_sample sets it
            angles = np.stack([0.3 + 0.1 * np.arange(batch), (0.45 - 0.05 * np.arange(batch)) * sv], 1).astype(np.float32)
            geometry = torch.cat([geometry, torch.from_numpy(angles)], 1)
            feeds["off_axis_map"] = off_axis_map(angles, angle_grid)
            extra = (torch.from_numpy(feeds["off_axis_map"]),)
        with torch.no_grad():
            raw_ref = export(torch.from_numpy(crops), torch.from_numpy(sv), *extra)
        got = sess.run(None, feeds)
        raw_diff = max(raw_diff, *(float(np.abs(r.numpy() - g).max()) for r, g in zip(raw_ref, got)))
        if skeleton:
            from nirhands.training import skeleton as sk
            with torch.no_grad():
                ref = kp(torch.from_numpy(crops), torch.from_numpy(sv), geometry)
                decoded = decode_skeleton_export(raw_ref, kp.mean_profile, geometry[:, :6], kp_size)
            kp_diff = max(kp_diff, *(float(np.abs(r.numpy() - g.numpy()).max())
                                     for r, g in zip((ref["keypoints"], ref["disparity"]), decoded[:2])))
        else:
            kp_diff = raw_diff

    manifest = {
        "detector": {"onnx": det_onnx.name, "size": det_size, "checkpoint": str(det_path), "sha256": sha256(det_path),
                     "max_abs_diff_vs_pytorch": det_diff},
        "keypoints": {"onnx": kp_onnx.name, "size": kp_size, "arch": "skeleton" if skeleton else "keypoint",
                      "checkpoint": str(kp_path), "sha256": sha256(kp_path),
                      "max_abs_diff_vs_pytorch": kp_diff, "max_abs_diff_raw_vs_pytorch": raw_diff},
        "opset": args.opset,
    }
    if skeleton:
        manifest["keypoints"]["mean_profile"] = [float(v) for v in kp.mean_profile]
        manifest["keypoints"]["outputs"] = output_names
        manifest["keypoints"]["pool"] = int(getattr(kp, "pool", 4))
        manifest["keypoints"]["trunk"] = getattr(kp, "trunk", "hourglass")
        manifest["keypoints"]["crop_angle"] = crop_angle
        manifest["keypoints"]["off_axis_grid"] = int(angle_grid)
        manifest["keypoints"]["inputs"] = input_names
    tight_crop = bool(getattr(kp, "tight_crop", False) or ckpt.get("args", {}).get("tight_crop", False))
    manifest["keypoints"]["tight_crop"] = tight_crop
    split_diff = 0.0
    if args.npu_split_hands:
        if not skeleton:
            raise SystemExit("--npu-split-hands needs a skeleton checkpoint")
        split_diff = export_npu_split(args, kp, export, kp_size, crop_angle, rng, manifest["keypoints"])
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if det_diff > 1e-3 or kp_diff > 1e-3 or split_diff > 1e-3:
        raise SystemExit("ONNX Runtime output does not match PyTorch")


if __name__ == "__main__":
    main()
