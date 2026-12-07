#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fuse single-consumer Q16_S2D -> Q16_DW3X3_S2 pairs into direct stride-2 depthwise ops.

In lowered FP16 Q16P graphs, QAIRT surrounds stride-2 depthwise layers with one or
more Q16_S2D ops (unpacking a 32-channel band into a 128-channel 2x2 spatial grid).
When every live consumer of an S2D output is Q16_DW3X3_S2 (reading x), we can
point Q16_DW3X3_S2 directly at an assembled pre-S2D crouton tensor (setting
p[2] = 1) and remove the dead S2D ops.

QNN often frees S2D's input VTCM blocks right after S2D and preloads later weights
with Q16_COPY before the downstream Q16_DW3X3_S2 runs. When provably safe (no
non-moved reader or writer accesses the COPY's VTCM range between the COPY and
the last fused Q16_DW3X3_S2 that reads pre-copy data), those conflicting COPY ops
are deferred immediately past that Q16_DW3X3_S2.

Usage: qnn16_fuse.py [--dry-run] SRC.q16p DST.q16p
"""
import argparse
from pathlib import Path
import struct

import numpy as np

try:
    from . import qnn16_program as qp
    from .qnn16_scratch import STAGE
except ImportError:
    import qnn16_program as qp
    from qnn16_scratch import STAGE

BLOCK = qp.BLOCK
NONE = qp.NONE
KINDS = qp.KINDS
KIND = qp.KIND

_FUSED_IGNORE = object()


def _blk_range(lo, byte_len):
    """Return (touched_blocks, full_blocks) as sets of VTCM block byte offsets."""
    if byte_len <= 0:
        return set(), set()
    hi = lo + byte_len
    touched = set(range((lo // BLOCK) * BLOCK, ((hi + BLOCK - 1) // BLOCK) * BLOCK, BLOCK))
    full = set(range(((lo + BLOCK - 1) // BLOCK) * BLOCK, (hi // BLOCK) * BLOCK, BLOCK))
    return touched, full


def _tensor_reads(tensors, words, tid, byte_limit=None):
    if tid == NONE:
        return set()
    t = tensors[tid]
    if int(t[0]) == 2:
        return set()
    if int(t[0]) == 1:
        lim = byte_limit if byte_limit is not None else int(t[3])
        return _blk_range(int(t[2]), lim)[0]
    bf, bc = int(t[4]), int(t[5])
    return {int(v) for v in words[bf:bf + bc] if int(v) != NONE}


def _tensor_writes(tensors, words, tid, byte_limit=None):
    """Return (full_overwritten_blocks, partially_written_blocks) in VTCM."""
    if tid == NONE:
        return set(), set()
    t = tensors[tid]
    if int(t[0]) == 2:
        return set(), set()
    if int(t[0]) == 1:
        lim = byte_limit if byte_limit is not None else int(t[3])
        touched, full = _blk_range(int(t[2]), lim)
        return full, touched - full
    bf, bc = int(t[4]), int(t[5])
    blks = {int(v) for v in words[bf:bf + bc] if int(v) != NONE}
    bw = 8 if int(t[1]) == 4 else 4
    whole = ([int(v) for v in t[6:10]] == [int(v) for v in t[10:14]] and
             not any(int(v) for v in t[14:18]) and
             int(t[7]) % 8 == 0 and int(t[8]) % bw == 0 and int(t[9]) % 32 == 0)
    return (blks, set()) if whole else (set(), blks)


def _op_access(tensors, ops, words, i):
    """Return (reads, writes_full, writes_part) VTCM block-offset sets for op i, or None if unsupported."""
    o = [int(v) for v in ops[i]]
    k = o[0]
    if k < 1 or k > len(KINDS):
        return None
    name = KINDS[k - 1]
    x, y, z, out = o[1], o[2], o[3], o[4]
    p = o[5:]
    r, wf, wp = set(), set(), set()

    if name == "COPY":
        wf, wp = _tensor_writes(tensors, words, out, p[1])
    elif name == "ZERO":
        wf, wp = _tensor_writes(tensors, words, out)
    elif name == "FILL":
        wf = {int(v) for v in words[p[0]:p[0] + p[1]]}
    elif name in ("ZAP", "ZAP_U8"):
        wp = {int(v) for v in words[p[0]:p[0] + p[1]]}
    elif name == "CONV1X1":
        m, k_tiles, n, at = p[0], p[1], p[2], p[4]
        r = {int(v) for v in words[at:at + m * k_tiles]} | _tensor_reads(tensors, words, y) | _tensor_reads(tensors, words, z)
        wf = {int(v) for v in words[at + m * k_tiles:at + m * k_tiles + m * n]}
    elif name == "DW3X3_S2":
        r = _tensor_reads(tensors, words, x)
        oc = int(tensors[out][9])
        groups = (oc + 31) // 32
        wbytes = groups * 9 * (128 if p[1] else BLOCK)
        fibytes = groups * p[0] * 256
        r |= _tensor_reads(tensors, words, y, wbytes) | _tensor_reads(tensors, words, z, fibytes)
        wf, wp = _tensor_writes(tensors, words, out)
    elif name in ("DW1X1", "DW3X3", "CONV3X3", "CONV3X3_S2", "PW1X1", "PW_SWISH", "PW_TANH", "CONV_U16", "CONV_U8"):
        r = _tensor_reads(tensors, words, x) | _tensor_reads(tensors, words, y) | _tensor_reads(tensors, words, z)
        wf, wp = _tensor_writes(tensors, words, out)
        if k in STAGE and p[STAGE[k][1]]:
            at, cnt = STAGE[k]
            st = {int(v) for v in words[p[at]:p[at] + p[cnt]]}
            r |= st
            wp |= st
    elif name in ("INPUT", "INPUT_U16", "INPUT_U8", "INPUT_PAD_U16"):
        wf, wp = _tensor_writes(tensors, words, out)
    elif name in ("MUL", "WELFORD_PARTIAL", "ADD_U8", "MUL_U8", "ADD_U16", "MUL_EW_U16"):
        r = _tensor_reads(tensors, words, x) | _tensor_reads(tensors, words, y)
        wf, wp = _tensor_writes(tensors, words, out)
        if k in STAGE and p[STAGE[k][1]]:
            at, cnt = STAGE[k]
            st = {int(v) for v in words[p[at]:p[at] + p[cnt]]}
            r |= st
            wp |= st
    elif name in ("CONCAT", "CONCAT_U8"):
        for tid in words[p[1]:p[1] + p[2]]:
            r |= _tensor_reads(tensors, words, int(tid))
        wf, wp = _tensor_writes(tensors, words, out)
    elif name == "WELFORD_MERGE":
        r = _tensor_reads(tensors, words, x) | _tensor_reads(tensors, words, y)
        for tid in words[p[0]:p[0] + p[1]]:
            r |= _tensor_reads(tensors, words, int(tid))
        wf, wp = _tensor_writes(tensors, words, out)
    elif name in ("GROUP_MOMENTS", "INSTANCE_NORM", "NORMVALS_U16", "NORMALIZE_U16"):
        r = (_tensor_reads(tensors, words, x) | _tensor_reads(tensors, words, y) |
             _tensor_reads(tensors, words, z) | _tensor_reads(tensors, words, p[0]))
        wf, wp = _tensor_writes(tensors, words, out)
    elif name in ("PW_XSB_U16", "PW_XPB_U16"):
        r = _tensor_reads(tensors, words, x) | _tensor_reads(tensors, words, y) | _tensor_reads(tensors, words, z)
        wf, wp = _tensor_writes(tensors, words, out)
    elif name == "SPILL_FILL":
        triples = words[p[0]:p[0] + 3 * p[1]]
        for idx in range(0, len(triples), 3):
            vo, nbytes = int(triples[idx]), int(triples[idx + 2])
            if p[2]:
                r |= _blk_range(vo, nbytes)[0]
            else:
                f_b, p_b = _blk_range(vo, nbytes)
                wf |= f_b
                wp |= p_b
    elif name in ("S2D", "S2D_U8", "IM2COL", "OUTPUT", "OUTPUT_U16", "OUTPUT_U8", "FORMAT", "FORMAT_U8",
                  "CAST_F32", "CAST_F16", "MINMAX", "SIGMOID", "TANH", "RESHAPE", "SLICE", "SLICE_U8",
                  "SLICE_U16", "SLICE_F32", "SHUFFLE", "TRANSPOSE", "AVGPOOL", "X2S", "SWISH", "MOVE",
                  "ADD_SWISH", "DECIMATE", "RESIZE_BILINEAR", "RESIZE_NEAREST", "RESIZE_NEAREST_U8",
                  "SOFTMAX", "REDUCE_SUM", "REDUCE_MEAN", "L2NORM", "AFFINE", "REARRANGE_U16",
                  "MOMENTS_U16", "LINCLIP_U16", "LINCLIP_U8", "PACK_XPB_U16", "XPB_BIAS", "XPB_FI",
                  "SOFTMAX_U16", "MUL_U16", "GELU_U16"):
        r = _tensor_reads(tensors, words, x)
        wf, wp = _tensor_writes(tensors, words, out)
    else:
        return None
    return r, wf, wp


def _block_grid(tensors, words, tid):
    t = tensors[tid]
    fb, fh, fw, fc = (int(t[10]), int(t[11]), int(t[12]), int(t[13]))
    nh, nw, nc = (fh + 7) // 8, (fw + 3) // 4, (fc + 31) // 32
    bf, bc = int(t[4]), int(t[5])
    return np.asarray(words[bf:bf + bc], dtype=np.uint32).reshape(fb, nh, nw, nc)


def _dw_s2d_candidate(tensors, ops, words, blk_writer, rw, d_idx):
    """Inspect whether DW3X3_S2 op d_idx can read a single assembled pre-S2D tensor directly."""
    o = [int(v) for v in ops[d_idx]]
    if o[0] != KIND["DW3X3_S2"] or o[7] != 0:  # p[2] must currently be 0
        return None
    tx = [int(v) for v in tensors[o[1]]]
    tout = [int(v) for v in tensors[o[4]]]
    if tx[0] != 0 or tx[1] != 0 or tout[1] != 0:  # tx must be crouton FP16, tout FP16
        return None
    if any(tx[14:18]) or tx[6] != tx[10]:  # zero padding, matching batch grid
        return None
    B, oh, ow, oc = tout[6:10]
    groups = (oc + 31) // 32
    if oc == 0 or tx[9] != 128 * groups or tx[6] != B:
        return None
    nh_need = (oh + 1 + 7) // 8
    tx_nh = (tx[11] + 7) // 8
    tx_nw = (tx[12] + 3) // 4
    tx_nc = (tx[13] + 31) // 32
    if nh_need > 2 or (nh_need == 2 and oh > 8) or tx_nh < nh_need or tx_nc != 4 * groups:
        return None

    bx = _block_grid(tensors, words, o[1])
    s0_ops = []
    s1_ops = []
    geom = None
    last_sx_c = 0
    sy0_dims = None
    has_s1_row = False

    for g4 in range(groups):
        prods0 = {
            blk_writer.get(int(bx[b, 0, tx_i, g4 * 4 + q]))
            for b in range(B) for tx_i in range(tx_nw) for q in range(4)
            if int(bx[b, 0, tx_i, g4 * 4 + q]) != NONE
        }
        if len(prods0) != 1 or None in prods0:
            return None
        si0 = next(iter(prods0))
        if int(ops[si0][0]) != KIND["S2D"]:
            return None
        sx0_id, sy0_id = int(ops[si0][1]), int(ops[si0][4])
        sx0 = [int(v) for v in tensors[sx0_id]]
        sy0 = [int(v) for v in tensors[sy0_id]]
        if sx0[0] != 0 or sx0[1] != 0 or sy0[0] != 0 or sy0[1] != 0:
            return None
        if sx0[17] != 0 or any(sy0[14:18]) or sy0[6] != B or (sy0[12] + 3) // 4 < tx_nw or sy0[13] != 128:
            return None
        sy0_blks = _block_grid(tensors, words, sy0_id)
        if sy0_blks.shape[1] < 1 or not np.array_equal(bx[:, 0, :, g4 * 4:(g4 + 1) * 4], sy0_blks[:, 0, :tx_nw, :]):
            return None
        if g4 < groups - 1 and sx0[9] != 32:
            return None
        if g4 == groups - 1 and not (1 <= sx0[9] <= 32):
            return None

        key = (sx0[6:9], sx0[10:13], sx0[14:18])
        if geom is None:
            geom = key
            sy0_dims = sy0[6:10]
            last_sx_c = sx0[9]
        elif geom != key or sy0[6:10] != sy0_dims:
            return None

        sx0_blks = _block_grid(tensors, words, sx0_id)
        if sx0_blks.shape[3] != 1:
            return None
        s0_ops.append(si0)

        if nh_need == 2:
            prods1 = {
                blk_writer.get(int(bx[b, 1, tx_i, g4 * 4 + q]))
                for b in range(B) for tx_i in range(tx_nw) for q in range(4)
                if int(bx[b, 1, tx_i, g4 * 4 + q]) != NONE
            }
            if len(prods1) != 1 or None in prods1:
                return None
            si1 = next(iter(prods1))
            if int(ops[si1][0]) != KIND["S2D"]:
                return None
            sx1_id, sy1_id = int(ops[si1][1]), int(ops[si1][4])
            sx1 = [int(v) for v in tensors[sx1_id]]
            sy1 = [int(v) for v in tensors[sy1_id]]
            if sx1[0] != 0 or sx1[1] != 0 or sy1[0] != 0 or sy1[1] != 0 or any(sy1[14:18]):
                return None
            if sy1[6] != B or (sy1[12] + 3) // 4 < tx_nw or sy1[13] != 128 or sy1[7] < 1:
                return None
            sy1_blks = _block_grid(tensors, words, sy1_id)
            if not np.array_equal(bx[:, 1, :, g4 * 4:(g4 + 1) * 4], sy1_blks[:, 0, :tx_nw, :]):
                return None
            # For oh == 8 (nh_need == 2), row 0 of S2D_1 occupies fy=7 of block row 0 of S2D_1.x.
            # When pad.h == 7 and dims.h == 16 and full.h == 24 on S2D_0.x, that exact physical row
            # is fy=23 of block row 2 of S2D_0.x. Require block-for-block seam identity.
            if not (sy0[7] == 8 and sx0[7] == 16 and sx0[15] == 7 and sx0[11] == 24 and
                    sx1[7] >= 1 and sx1[8] == sx0[8] and sx1[9] == sx0[9] and
                    sx1[12] == sx0[12] and sx1[14:18] == sx0[14:18]):
                return None
            sx1_blks = _block_grid(tensors, words, sx1_id)
            if sx0_blks.shape[1] < 3 or sx1_blks.shape[1] < 1 or not np.array_equal(sx0_blks[:, 2, :, 0], sx1_blks[:, 0, :, 0]):
                return None
            has_s1_row = True
            s1_ops.append(si1)

    sx_rep = [int(v) for v in tensors[int(ops[s0_ops[0]][1])]]
    fused_h = min(17, sx_rep[7] + 1) if nh_need == 2 and has_s1_row else min(sx_rep[7], 2 * sy0_dims[1])
    fused_w = min(sx_rep[8], 2 * sy0_dims[2])
    fused_c = (groups - 1) * 32 + last_sx_c
    # Require sx_rep[15] + fused_h <= full_h and sx_rep[16] + fused_w <= full_w
    if sx_rep[15] + fused_h > sx_rep[11] or sx_rep[16] + fused_w > sx_rep[12]:
        return None

    # Assemble pre-S2D block list in [b][nh][nw][groups] order from s0_ops.
    grids = [_block_grid(tensors, words, int(ops[si][1]))[:, :, :, 0] for si in s0_ops]
    assembled = np.stack(grids, axis=3).reshape(-1).tolist()
    fused_blks = {b for b in assembled if b != NONE}

    # Forbid in-place aliasing between fused pre-S2D input and DW3X3_S2 output (tile path streams out).
    out_wf, out_wp = rw[d_idx][1], rw[d_idx][2]
    if fused_blks & (out_wf | out_wp):
        return None

    # Gather per-S2D liveness requirement up to d_idx and conflicting COPY ops.
    conflicting_copies = set()
    for si in s0_ops:
        s_blks = _tensor_reads(tensors, words, int(ops[si][1]))
        for k in range(si + 1, d_idx):
            w_all = rw[k][1] | rw[k][2]
            if w_all & s_blks:
                if int(ops[k][0]) != KIND["COPY"] or int(tensors[int(ops[k][4])][0]) != 1:
                    return None
                conflicting_copies.add(k)

    # Also ensure d_idx's own weights / Fi do not rely on a COPY that overlaps fused_blks.
    y_blks = _tensor_reads(tensors, words, o[2], groups * 9 * (128 if o[6] else BLOCK))
    z_blks = _tensor_reads(tensors, words, o[3], groups * o[5] * 256)
    for c in conflicting_copies:
        c_blks = rw[c][1] | rw[c][2]
        if c_blks & (y_blks | z_blks):
            return None

    tensor_row = [
        0, 0, 0, 0, 0, len(assembled),
        B, fused_h, fused_w, fused_c,
        sx_rep[10], sx_rep[11], sx_rep[12], groups * 32,
        sx_rep[14], sx_rep[15], sx_rep[16], 0,
        0, 0,
    ]
    return {
        "dw_idx": d_idx,
        "s0_ops": s0_ops,
        "s1_ops": s1_ops,
        "fused_blks": fused_blks,
        "conflicting_copies": conflicting_copies,
        "tensor_row": tensor_row,
        "assembled_words": assembled,
    }


_FULL_HALVES = (1 << 1024) - 1


def _box_half_mask(tensors, tid, tidx):
    """Return 1024-bit halfword mask of logical active lanes in Crouton block `tidx` of tensor `tid`."""
    t = tensors[tid]
    dt = int(t[1])
    if dt not in (0, 3):
        return _FULL_HALVES
    fh, fw, fc = int(t[11]), int(t[12]), int(t[13])
    ph, pw, pc = int(t[15]), int(t[16]), int(t[17])
    dh, dw, dc = int(t[7]), int(t[8]), int(t[9])
    nh, nw, nc = (fh + 7) // 8, (fw + 3) // 4, (fc + 31) // 32
    g = tidx % nc
    tx = (tidx // nc) % nw
    ty = (tidx // (nc * nw)) % nh
    y0 = max(0, ph - ty * 8)
    y1 = min(8, ph + dh - ty * 8)
    x0 = max(0, pw - tx * 4)
    x1 = min(4, pw + dw - tx * 4)
    c0 = max(0, pc - g * 32)
    c1 = min(32, pc + dc - g * 32)
    if y0 >= y1 or x0 >= x1 or c0 >= c1:
        return 0
    if y0 == 0 and y1 == 8 and x0 == 0 and x1 == 4 and c0 == 0 and c1 == 32:
        return _FULL_HALVES
    mask = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            base = (y * 2 + (x >> 1)) * 64 + (x & 1)
            for c in range(c0, c1):
                mask |= 1 << (base + c * 2)
    return mask


def _add_tensor_half_masks(m, tensors, words, tid, byte_limit=None):
    """Accumulate per-2KiB-block 1024-bit halfword masks for tensor `tid`."""
    if tid == NONE:
        return
    t = tensors[tid]
    if int(t[0]) == 2:
        return
    if int(t[0]) == 1:
        lo = int(t[2])
        lim = byte_limit if byte_limit is not None else int(t[3])
        if lim <= 0:
            return
        hi = lo + lim
        for b in range((lo // BLOCK) * BLOCK, ((hi + BLOCK - 1) // BLOCK) * BLOCK, BLOCK):
            a = max(0, (lo - b) // 2)
            c = min(1024, (hi - b + 1) // 2)
            if a < c:
                m[b] = m.get(b, 0) | (((1 << (c - a)) - 1) << a)
        return
    bf, bc = int(t[4]), int(t[5])
    for tidx in range(bc):
        b = int(words[bf + tidx])
        if b == NONE:
            continue
        mm = _box_half_mask(tensors, tid, tidx)
        if mm:
            m[b] = m.get(b, 0) | mm


def _op_half_masks(tensors, ops, words, i):
    """Return (read_masks, write_masks) mapping block offset -> 1024-bit halfword mask, or None."""
    o = [int(v) for v in ops[i]]
    k = o[0]
    if k < 1 or k > len(KINDS):
        return None
    name = KINDS[k - 1]
    x, y, z, out = o[1], o[2], o[3], o[4]
    p = o[5:]
    rm, wm = {}, {}
    oc = int(tensors[out][9]) if out != NONE else 0
    groups = (oc + 31) // 32

    if name == "COPY":
        _add_tensor_half_masks(wm, tensors, words, out, p[1])
    elif name == "ZERO":
        t = tensors[out]
        if int(t[0]) == 0:
            for b in words[int(t[4]):int(t[4]) + int(t[5])]:
                if int(b) != NONE:
                    wm[int(b)] = _FULL_HALVES
        else:
            _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "FILL":
        for b in words[p[0]:p[0] + p[1]]:
            wm[int(b)] = _FULL_HALVES
    elif name == "ZAP":
        zmask = 0
        for yy in range(p[2], 8):
            for xx in range(p[3], 4):
                base = (yy * 2 + (xx >> 1)) * 64 + (xx & 1)
                for c in range(32):
                    zmask |= 1 << (base + c * 2)
        for b in words[p[0]:p[0] + p[1]]:
            wm[int(b)] = wm.get(int(b), 0) | zmask
    elif name == "ZAP_U8":
        for b in words[p[0]:p[0] + p[1]]:
            wm[int(b)] = _FULL_HALVES
    elif name == "CONV1X1":
        m_t, k_t, n_t, tables, at = p[0], p[1], p[2], p[3], p[4]
        _add_tensor_half_masks(rm, tensors, words, x)
        x_blks = _tensor_reads(tensors, words, x)
        for b in words[at:at + m_t * k_t]:
            if int(b) not in x_blks:
                rm[int(b)] = _FULL_HALVES
        _add_tensor_half_masks(rm, tensors, words, y, n_t * k_t * BLOCK)
        _add_tensor_half_masks(rm, tensors, words, z, n_t * tables * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
        out_blks = _tensor_reads(tensors, words, out)
        for b in words[at + m_t * k_t:at + m_t * k_t + m_t * n_t]:
            if int(b) not in out_blks:
                wm[int(b)] = _FULL_HALVES
    elif name == "DW1X1":
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * BLOCK)
        _add_tensor_half_masks(rm, tensors, words, z, groups * p[0] * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "DW3X3":
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * 1152)
        _add_tensor_half_masks(rm, tensors, words, z, groups * p[0] * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "DW3X3_S2":
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * 9 * (128 if p[1] else BLOCK))
        _add_tensor_half_masks(rm, tensors, words, z, groups * p[0] * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name in ("CONV3X3", "CONV3X3_S2"):
        ic = p[1] if name == "CONV3X3" else (int(tensors[x][9]) // 4 if x != NONE else 0)
        kg = (ic + 31) // 32
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * kg * 9 * BLOCK)
        _add_tensor_half_masks(rm, tensors, words, z, groups * p[0] * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "PW1X1":
        ic = p[1]
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * ((ic + 1) // 2) * 128)
        _add_tensor_half_masks(rm, tensors, words, z, groups * p[0] * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "PW_SWISH":
        ic = p[0]
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * ((ic + 1) // 2) * 128)
        _add_tensor_half_masks(rm, tensors, words, z, groups * 5 * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "PW_TANH":
        ic = p[0]
        _add_tensor_half_masks(rm, tensors, words, x)
        _add_tensor_half_masks(rm, tensors, words, y, groups * ((ic + 1) // 2) * 128)
        _add_tensor_half_masks(rm, tensors, words, z, groups * 6 * 256)
        _add_tensor_half_masks(wm, tensors, words, out)
    elif name == "SPILL_FILL":
        triples = words[p[0]:p[0] + 3 * p[1]]
        for idx in range(0, len(triples), 3):
            vo, nbytes = int(triples[idx]), int(triples[idx + 2])
            target = rm if p[2] else wm
            for b in range((vo // BLOCK) * BLOCK, ((vo + nbytes + BLOCK - 1) // BLOCK) * BLOCK, BLOCK):
                a = max(0, (vo - b) // 2)
                c = min(1024, (vo + nbytes - b + 1) // 2)
                if a < c:
                    target[b] = target.get(b, 0) | (((1 << (c - a)) - 1) << a)
    else:
        for tid in (x, y, z):
            _add_tensor_half_masks(rm, tensors, words, tid)
        if name == "CONCAT" or name == "CONCAT_U8":
            for tid in words[p[1]:p[1] + p[2]]:
                _add_tensor_half_masks(rm, tensors, words, int(tid))
        elif name == "WELFORD_MERGE":
            for tid in words[p[0]:p[0] + p[1]]:
                _add_tensor_half_masks(rm, tensors, words, int(tid))
        elif name in ("GROUP_MOMENTS", "INSTANCE_NORM", "NORMVALS_U16", "NORMALIZE_U16"):
            _add_tensor_half_masks(rm, tensors, words, p[0])
        if name in ("S2D", "S2D_U8") and x != NONE and int(tensors[x][1]) == 3:
            for b in _tensor_reads(tensors, words, x):
                rm[b] = _FULL_HALVES
        _add_tensor_half_masks(wm, tensors, words, out)

    if k in STAGE and p[STAGE[k][1]]:
        at, cnt = STAGE[k]
        for b in words[p[at]:p[at] + p[cnt]]:
            rm[int(b)] = wm[int(b)] = _FULL_HALVES
    return rm, wm


def _op_input_tids(ops, words, i):
    o = [int(v) for v in ops[i]]
    k = o[0]
    name = KINDS[k - 1]
    tids = {o[1], o[2], o[3]}
    if name in ("CONCAT", "CONCAT_U8"):
        tids.update(int(t) for t in words[o[6]:o[6] + o[7]])
    elif name == "WELFORD_MERGE":
        tids.update(int(t) for t in words[o[5]:o[5] + o[6]])
    elif name in ("GROUP_MOMENTS", "INSTANCE_NORM", "NORMVALS_U16", "NORMALIZE_U16"):
        tids.add(o[5])
    tids.discard(NONE)
    return tids


def _s2d_only_dw_consumers(tensors, ops, words, s2d_ops):
    """For each FP16 S2D op, return set of DW3X3_S2 consumers or omit if any non-DW3X3_S2 / unsafe access occurs."""
    nops = len(ops)
    all_masks = []
    for i in range(nops):
        m = _op_half_masks(tensors, ops, words, i)
        if m is None:
            return {}
        all_masks.append(m)
    in_tids = [_op_input_tids(ops, words, i) for i in range(nops)]

    s2d_set = {}
    for si in s2d_ops:
        o = [int(v) for v in ops[si]]
        sx, sy = o[1], o[4]
        if int(tensors[sx][1]) != 0 or int(tensors[sy][1]) != 0:
            continue
        live = dict(all_masks[si][1])
        if not live:
            continue
        consumers = set()
        safe = True
        for step in range(1, nops):
            j = (si + step) % nops
            if j < si and sy in in_tids[j]:
                safe = False
                break
            if j > si and sy in in_tids[j]:
                jo = [int(v) for v in ops[j]]
                if jo[0] != KIND["DW3X3_S2"] or jo[1] != sy or jo[2] == sy or jo[3] == sy:
                    safe = False
                    break
            rm, wm = all_masks[j]
            hit_reader = False
            for b, rmask in rm.items():
                if b in live and (rmask & live[b]):
                    hit_reader = True
                    break
            if hit_reader:
                if j < si or int(ops[j][0]) != KIND["DW3X3_S2"]:
                    safe = False
                    break
                jo = [int(v) for v in ops[j]]
                # Verify live blocks are only touched by slot x, not y/z/staging.
                ym, zm = {}, {}
                oc = int(tensors[jo[4]][9])
                groups = (oc + 31) // 32
                _add_tensor_half_masks(ym, tensors, words, jo[2], groups * 9 * (128 if jo[6] else BLOCK))
                _add_tensor_half_masks(zm, tensors, words, jo[3], groups * jo[5] * 256)
                for b, rmask in (*ym.items(), *zm.items()):
                    if b in live and (rmask & live[b]):
                        safe = False
                        break
                if not safe:
                    break
                consumers.add(j)
            for b, wmask in wm.items():
                if b in live:
                    live[b] &= ~wmask
                    if live[b] == 0:
                        del live[b]
            if not live:
                break
        if safe and consumers:
            s2d_set[si] = consumers
    return s2d_set


def _copy_byte_span(tensors, ops, c):
    tid = int(ops[c][4])
    lo = int(tensors[tid][2])
    return lo, lo + int(ops[c][6])


def _deferral_valid(tensors, ops, words, rw, active, elim_s2d, cand_by_dw):
    """Compute move_target[copy_idx] = max_dw_idx and filter until all deferred COPYs are provably safe."""
    active = set(active)
    while True:
        move_to = {}
        for d in active:
            for c in cand_by_dw[d]["conflicting_copies"]:
                move_to[c] = max(move_to.get(c, -1), d)
        if not move_to:
            return active, move_to

        bad_dw = set()
        for c, target in sorted(move_to.items()):
            c_blks = rw[c][1] | rw[c][2]
            clo, chi = _copy_byte_span(tensors, ops, c)
            for k in range(c + 1, target + 1):
                if k in elim_s2d:
                    continue
                rk, wfk, wpk = rw[k]
                wk = wfk | wpk
                if wk & c_blks:
                    if k in move_to and move_to[k] >= target:
                        pass  # k stays ordered after c
                    elif k in move_to:
                        klo, khi = _copy_byte_span(tensors, ops, k)
                        if clo < khi and klo < chi:
                            for d in active:
                                if c in cand_by_dw[d]["conflicting_copies"] and d >= k:
                                    bad_dw.add(d)
                    else:
                        for d in active:
                            if c in cand_by_dw[d]["conflicting_copies"]:
                                bad_dw.add(d)
                if rk & c_blks:
                    if k in active:
                        ko = [int(v) for v in ops[k]]
                        oc = int(tensors[int(ko[4])][9])
                        groups = (oc + 31) // 32
                        y_blks = _tensor_reads(tensors, words, int(ko[2]), groups * 9 * (128 if int(ko[6]) else BLOCK))
                        z_blks = _tensor_reads(tensors, words, int(ko[3]), groups * int(ko[5]) * 256)
                        if (y_blks | z_blks) & c_blks:
                            bad_dw.add(k)
                        continue
                    for d in active:
                        if c in cand_by_dw[d]["conflicting_copies"] and d >= k:
                            bad_dw.add(d)
        if not bad_dw:
            return active, move_to
        active -= bad_dw
        elim_s2d = {si for si, cons in elim_s2d.items() if cons <= active}


def fuse_s2d_dw3x3_s2(tensors, ops, words, op_nodes=None):
    """Fuse provably single-consumer S2D -> DW3X3_S2 pairs on unpacked program tables.

    Returns (new_tensors, new_ops, new_words, new_op_nodes, stats).
    """
    tensors = [list(map(int, row)) for row in tensors]
    ops = [list(map(int, row)) for row in ops]
    words = [int(w) for w in words]
    op_nodes = list(op_nodes) if op_nodes is not None else None
    nops = len(ops)

    rw = []
    for i in range(nops):
        acc = _op_access(tensors, ops, words, i)
        if acc is None:
            return tensors, ops, words, op_nodes, {
                "dw_total": sum(1 for o in ops if o[0] == KIND["DW3X3_S2"]),
                "dw_fused": 0,
                "s2d_total": sum(1 for o in ops if o[0] == KIND["S2D"]),
                "s2d_eliminated": 0,
                "copies_deferred": 0,
            }
        rw.append(acc)

    s2d_all = [i for i, o in enumerate(ops) if o[0] == KIND["S2D"]]
    dw_all = [i for i, o in enumerate(ops) if o[0] == KIND["DW3X3_S2"]]
    s2d_consumers = _s2d_only_dw_consumers(tensors, ops, words, s2d_all)

    # Track exact latest writer per VTCM block at each operation index.
    blk_writer = {}
    cand_by_dw = {}
    for i in range(nops):
        if ops[i][0] == KIND["DW3X3_S2"]:
            cand = _dw_s2d_candidate(tensors, ops, words, blk_writer, rw, i)
            if cand is not None:
                cand_by_dw[i] = cand
        for b in (rw[i][1] | rw[i][2]):
            blk_writer[b] = i

    # An S2D is only eliminable if ALL of its live consumers are DW3X3_S2 ops that get fused.
    active = set(cand_by_dw.keys())
    while True:
        elim_map = {si: cons for si, cons in s2d_consumers.items() if cons and cons <= active}
        active, move_to = _deferral_valid(tensors, ops, words, rw, active, elim_map, cand_by_dw)
        elim_s2d = {si for si, cons in s2d_consumers.items() if cons and cons <= active}
        active2, move_to2 = _deferral_valid(tensors, ops, words, rw, active, elim_s2d, cand_by_dw)
        if active2 == active and move_to2 == move_to:
            break
        active = active2

    # Fuse surviving candidates and build assembled pre-S2D tensors (deduplicating identical ones).
    tensor_cache = {}
    for d in sorted(active):
        cand = cand_by_dw[d]
        key = (tuple(cand["tensor_row"][6:]), tuple(cand["assembled_words"]))
        if key not in tensor_cache:
            tid = len(tensors)
            row = list(cand["tensor_row"])
            row[4] = len(words)
            words.extend(cand["assembled_words"])
            tensors.append(row)
            tensor_cache[key] = tid
        ops[d][1] = tensor_cache[key]
        ops[d][7] = 1  # p[2] = 1: direct pre-S2D input

    # Emit reordered op list: skip eliminated S2Ds, move deferred COPYs immediately after their target DW3X3_S2.
    deferred_after = {}
    for c, target in sorted(move_to.items()):
        deferred_after.setdefault(target, []).append(c)
    moved_copies = set(move_to.keys())

    new_ops = []
    new_nodes = [] if op_nodes is not None else None
    for i in range(nops):
        if i in elim_s2d or i in moved_copies:
            continue
        new_ops.append(ops[i])
        if new_nodes is not None:
            new_nodes.append(op_nodes[i])
        for c in deferred_after.get(i, ()):
            new_ops.append(ops[c])
            if new_nodes is not None:
                new_nodes.append(op_nodes[c])

    stats = {
        "dw_total": len(dw_all),
        "dw_fused": len(active),
        "s2d_total": len(s2d_all),
        "s2d_eliminated": len(elim_s2d),
        "copies_deferred": len(moved_copies),
    }
    return tensors, new_ops, words, new_nodes, stats


def fuse_image(image):
    """Fuse provably single-consumer S2D -> DW3X3_S2 pairs inside a serialized Q16P image.

    Returns (new_image_bytes, stats).
    """
    h = list(struct.unpack_from("<16I", image, 0))
    if h[0] != qp.MAGIC:
        raise ValueError("not a Q16P image")
    nt, nops, nwords, nin, nout = h[3], h[4], h[5], h[6], h[7]
    toff, opoff, woff, iooff = h[8], h[9], h[10], h[11]
    extra = image[64:128]
    arena_bytes = struct.unpack_from("<I", extra, 32)[0] if h[1] >= 2 else 0

    tensors = np.frombuffer(image, np.uint32, nt * 20, toff).reshape(nt, 20).tolist()
    ops = np.frombuffer(image, np.uint32, nops * 16, opoff).reshape(nops, 16).tolist()
    words = np.frombuffer(image, np.uint32, nwords, woff).tolist()
    io_blob = image[iooff:iooff + (nin + nout) * 32]

    new_tensors, new_ops, new_words, _, stats = fuse_s2d_dw3x3_s2(tensors, ops, words)

    class _ScratchView:
        pass

    sv = _ScratchView()
    sv.tensor_rows = new_tensors
    sv.ops = new_ops
    sv.words = new_words
    scratch = qp.scratch_bytes(sv) + arena_bytes

    t_blob = b"".join(struct.pack("<20I", *r) for r in new_tensors)
    op_blob = b"".join(struct.pack("<16I", *o) for o in new_ops)
    w_blob = struct.pack(f"<{len(new_words)}I", *new_words)

    new_toff = 128
    new_opoff = new_toff + len(t_blob)
    new_woff = new_opoff + len(op_blob)
    new_iooff = new_woff + len(w_blob)
    total = new_iooff + len(io_blob)

    h[2] = total
    h[3] = len(new_tensors)
    h[4] = len(new_ops)
    h[5] = len(new_words)
    h[8], h[9], h[10], h[11] = new_toff, new_opoff, new_woff, new_iooff
    h[13] = scratch
    new_header = struct.pack("<16I", *h) + extra
    return new_header + t_blob + op_blob + w_blob + io_blob, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="report fusion counts without writing DST")
    args = ap.parse_args()
    out_bytes, stats = fuse_image(args.src.read_bytes())
    print(f"{args.src}: fused {stats['dw_fused']}/{stats['dw_total']} DW3X3_S2 ops, "
          f"eliminated {stats['s2d_eliminated']}/{stats['s2d_total']} S2D ops, "
          f"deferred {stats['copies_deferred']} COPY ops")
    if not args.dry_run:
        args.dst.parent.mkdir(parents=True, exist_ok=True)
        args.dst.write_bytes(out_bytes)


if __name__ == "__main__":
    main()
