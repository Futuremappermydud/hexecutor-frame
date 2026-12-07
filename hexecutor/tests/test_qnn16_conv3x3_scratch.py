#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host unit tests for Q16_CONV3X3 / Q16_CONV3X3_S2 HMX staging planning and validation."""

import ctypes as C
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "hexecutor/tests"))
sys.path.insert(0, str(REPO / "hexecutor/offline"))

import qnn16_scratch as qs  # noqa: E402
from qnn16_program import BLOCK, COMPLETION, KIND, MAGIC, NONE, VERSION, align  # noqa: E402
import test_qnn16_program as tp  # noqa: E402


def _pack_xwe_3x3(weights_f16):
    """Pack [oc, 3, 3, ic] uint16 FP16 weights into QAIRT t=0 Xwe tiles."""
    oc, kh, kw, ic = weights_f16.shape
    assert (kh, kw) == (3, 3)
    ng = (oc + 31) // 32
    kg = (ic + 31) // 32
    tiles = np.zeros((ng, kg, 9, 16, 32, 2), dtype=np.uint16)
    for co in range(oc):
        g, lane = co // 32, co % 32
        for ky in range(3):
            for kx in range(3):
                q = ky * 3 + 2 - kx
                for ci in range(ic):
                    cb, pair, cc = ci // 32, (ci % 32) // 2, ci % 2
                    tiles[g, cb, q, pair, lane, cc] = weights_f16[co, ky, kx, ci]
    return tiles.tobytes()


def _pack_fi(scales_f16, biases_f16, tables=1):
    """Pack [oc] scales/biases into HMX Fi tables (256 bytes * tables per 32ch group)."""
    oc = len(scales_f16)
    ng = (oc + 31) // 32
    words = np.zeros((ng, tables, 64), dtype=np.uint32)
    for co in range(oc):
        g, lane = co // 32, co % 32
        words[g, 0, lane] = int(scales_f16[co])
        words[g, 0, 32 + lane] = int(biases_f16[co]) << 16
        if tables == 2:
            words[g, 1, lane] = 0x7BFF0000  # clamp hi = max FP16
    return words.tobytes()


def _build_conv3x3_program(
    x_dims,
    out_dims,
    ic_packed,
    stride2=False,
    weights_f16=None,
    fi_bytes=None,
    tables=1,
    extra_live_blocks=(),
    x_pad=(0, 0, 0, 0),
):
    """Build a minimal valid Q16P v1 image + constants with one Q16_CONV3X3[_S2] op."""
    xb, xh, xw, xc = x_dims
    ob, oh, ow, oc = out_dims
    x_full = [xb, align(xh + x_pad[1], 8), align(xw + x_pad[2], 4), align(xc, 32)]
    out_full = [ob, align(oh, 8), align(ow, 4), align(oc, 32)]
    x_blocks_n = x_full[0] * (x_full[1] // 8) * (x_full[2] // 4) * (x_full[3] // 32)
    out_blocks_n = out_full[0] * (out_full[1] // 8) * (out_full[2] // 4) * (out_full[3] // 32)

    if weights_f16 is None:
        eff_ic = ic_packed
        w_raw = _pack_xwe_3x3(np.zeros((oc, 3, 3, eff_ic), dtype=np.uint16))
    else:
        w_raw = _pack_xwe_3x3(weights_f16)
    if fi_bytes is None:
        fi_bytes = _pack_fi(
            np.full(oc, 0x3C00, dtype=np.uint16),
            np.zeros(oc, dtype=np.uint16),
            tables=tables,
        )

    constants = bytearray()
    w_coff = len(constants)
    constants.extend(w_raw)
    constants.extend(bytes(align(len(constants)) - len(constants)))
    fi_coff = len(constants)
    constants.extend(fi_bytes)

    # Place x, out, w, fi in non-overlapping VTCM blocks starting at block 0.
    blk = 0
    x_vtcm = [i * BLOCK for i in range(blk, blk + x_blocks_n)]
    blk += x_blocks_n
    out_vtcm = [i * BLOCK for i in range(blk, blk + out_blocks_n)]
    blk += out_blocks_n
    w_voff = blk * BLOCK
    blk += len(w_raw) // BLOCK
    fi_voff = blk * BLOCK
    blk += (len(fi_bytes) + BLOCK - 1) // BLOCK

    # Optional direct tensor occupying extra_live_blocks (kept live across the program).
    words = []
    x_first = len(words)
    words.extend(x_vtcm)
    out_first = len(words)
    words.extend(out_vtcm)

    tensors = [
        [0, 0, 0, 0, x_first, x_blocks_n] + list(x_dims) + x_full + list(x_pad) + [0, 0],  # 0: x
        [1, 2, w_voff, len(w_raw), 0, 0, 3, 3, ic_packed, oc, 3, 3, ic_packed, oc, 0, 0, 0, 0, 0, 0],  # 1: w
        [1, 2, fi_voff, len(fi_bytes), 0, 0, 1, (oc + 31) // 32, tables, 64, 1, (oc + 31) // 32, tables, 64, 0, 0, 0, 0, 0, 0],  # 2: fi
        [0, 0, 0, 0, out_first, out_blocks_n] + list(out_dims) + out_full + [0] * 4 + [0, 0],  # 3: out
    ]
    # Direct IO tensor to keep x live / satisfy header >= 1 io
    in_voff = blk * BLOCK
    in_bytes = xb * xh * xw * xc * 4
    blk += (in_bytes + BLOCK - 1) // BLOCK
    out_f32_voff = blk * BLOCK
    out_f32_bytes = ob * oh * ow * oc * 4
    blk += (out_f32_bytes + BLOCK - 1) // BLOCK
    tensors.append([1, 1, in_voff, in_bytes, 0, 0] + list(x_dims) + list(x_dims) + [0] * 4 + [0, 0])  # 4: in f32
    tensors.append([1, 1, out_f32_voff, out_f32_bytes, 0, 0] + list(out_dims) + list(out_dims) + [0] * 4 + [0, 0])  # 5: out f32

    ops = [
        [KIND["COPY"], NONE, NONE, NONE, 1, w_coff, len(w_raw)] + [0] * 9,
        [KIND["COPY"], NONE, NONE, NONE, 2, fi_coff, len(fi_bytes)] + [0] * 9,
        [KIND["INPUT"], NONE, NONE, NONE, 4, 0, 0, 0, 0] + [0] * 7,
        [KIND["FORMAT"], 4, NONE, NONE, 0] + [0] * 11 if False else [KIND["CAST_F16"], 4, NONE, NONE, 0] + [0] * 11,
    ]
    if stride2:
        ops.append([KIND["CONV3X3_S2"], 0, 1, 2, 3, tables, ic_packed] + [0] * 9)
    else:
        ops.append([KIND["CONV3X3"], 0, 1, 2, 3, tables, ic_packed, oc] + [0] * 8)

    # Keep specified blocks live across the conv by reading them in a trailing ZERO/OUTPUT? Use INPUT+CAST/OUTPUT.
    if extra_live_blocks:
        extra_voff = extra_live_blocks[0] * BLOCK
        extra_bytes = len(extra_live_blocks) * BLOCK
        # Ensure contiguous range of extra_live_blocks
        assert list(extra_live_blocks) == list(range(extra_live_blocks[0], extra_live_blocks[0] + len(extra_live_blocks)))
        tid = len(tensors)
        n_el = extra_bytes // 4
        tensors.append([1, 1, extra_voff, extra_bytes, 0, 0, 1, 1, 1, n_el, 1, 1, 1, n_el, 0, 0, 0, 0, 0, 0])
        ops.append([KIND["OUTPUT"], tid, NONE, NONE, NONE, 1, 0, 0, 0] + [0] * 7)
        io = [list(x_dims) + [0, in_bytes, 0, 0], [1, 1, 1, n_el, align(in_bytes), extra_bytes, 0, 0]]
        n_out_io = 2
        ops.append([KIND["OUTPUT"], 3, NONE, NONE, NONE, 0, 0, 0, 0] + [0] * 7)
        io[1], io_last = [list(out_dims) + [align(in_bytes), out_f32_bytes, 0, 0], [1, 1, 1, n_el, align(in_bytes) + align(out_f32_bytes), extra_bytes, 0, 0]]
        io = [list(x_dims) + [0, in_bytes, 0, 0], io[0] if False else [list(out_dims) + [align(in_bytes), out_f32_bytes, 0, 0]][0], io_last]
        # Fix output slot indices in ops: op[-2] is extra (slot 1), op[-1] is out (slot 0 -> wait, order!)
        ops[-2][5] = 1
        ops[-1][5] = 0
        io = [
            list(x_dims) + [0, in_bytes, 0, 0],
            list(out_dims) + [align(in_bytes), out_f32_bytes, 0, 0],
            [1, 1, 1, n_el, align(in_bytes) + align(out_f32_bytes), extra_bytes, 0, 0],
        ]
        n_out_io = 2
    else:
        ops.append([KIND["OUTPUT"], 3, NONE, NONE, NONE, 0, 0, 0, 0] + [0] * 7)
        io = [list(x_dims) + [0, in_bytes, 0, 0], list(out_dims) + [align(in_bytes), out_f32_bytes, 0, 0]]
        n_out_io = 1

    # Compute conservative scratch_bytes
    scratch = align(max(
        (xb * xh * xw * xc + ob * oh * ow * oc + oc * 9 * ic_packed + 3 * oc) * 4 + 4096,
        out_f32_bytes + 4096,
    ), 4096)
    exchange = sum(align(r[5]) for r in io)
    tensor_off = 128
    op_off = tensor_off + 80 * len(tensors)
    word_off = op_off + 64 * len(ops)
    io_off = word_off + 4 * len(words)
    total = io_off + 32 * len(io)
    header = struct.pack(
        "<16I",
        MAGIC, VERSION, total, len(tensors), len(ops), len(words), 1, n_out_io,
        tensor_off, op_off, word_off, io_off, len(constants), scratch, exchange, 8 << 20,
    )
    header += hashlib.sha256(constants).digest() + struct.pack("<8I", *([0] * 8))
    body = b"".join(struct.pack("<20I", *t) for t in tensors)
    body += b"".join(struct.pack("<16I", *o) for o in ops)
    body += struct.pack(f"<{len(words)}I", *words)
    body += b"".join(struct.pack("<8I", *r) for r in io)
    return header + body, bytes(constants)


class Qnn16Conv3x3ScratchTests(unittest.TestCase):
    def test_need_counts_for_full_spatial_and_channel_partials(self):
        # Full spatial + full channel: 1 tile, kg=2 -> K=18, 0 temp blocks
        img, _ = _build_conv3x3_program((1, 10, 6, 64), (1, 8, 4, 32), 64)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (18, 18))

        # Full spatial + partial channel (oc=21, ng=1): 1 tile, kg=2 -> K=18 + 1 temp = 19
        img, _ = _build_conv3x3_program((1, 10, 6, 42), (1, 8, 4, 21), 64)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (19, 19))

        # Mercury keypoint op 494 shape: out [1, 8, 10, 63], ic=160 (kg=5, K=45, ng=2, 3 tiles: 2 full + 1 partial)
        # temp_total = 1*2 (spatially partial) + 2*1 (spatially full, partial ch) = 4 -> 3*45 + 4 = 139, per_tile = 47
        img, _ = _build_conv3x3_program((1, 10, 12, 160), (1, 8, 10, 63), 160)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (139, 47))

        # Mercury keypoint op 495 shape: out [1, 2, 10, 63], all 3 tiles spatially partial -> 3*45 + 3*2 = 141, per_tile = 47
        img, _ = _build_conv3x3_program((1, 4, 12, 160), (1, 2, 10, 63), 160)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (141, 47))

        # Mercury keypoint op 503 shape: out [1, 8, 22, 21], ic_packed=64 (K=18, ng=1, 6 tiles) -> 6*18 + 6 = 114, per_tile = 19
        img, _ = _build_conv3x3_program((1, 10, 24, 42), (1, 8, 22, 21), 64)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (114, 19))

        # Stride-2 with partial channel: x [1, 9, 5, 128] (kg=1, K=9), out [1, 8, 4, 21] -> 9 + 1 = 10
        img, _ = _build_conv3x3_program((1, 9, 5, 128), (1, 8, 4, 21), 32, stride2=True)
        p = qs.Program(img)
        self.assertEqual(p.need(4), (10, 10))

    def test_assign_exact_fit_chunking_fallback_and_idempotency(self):
        # Op 494 shape needs 139 blocks total (per_tile=47).
        # Case 1: 139 free blocks exactly -> all 139 assigned (not truncated to 2 * 47 = 94).
        img, _ = _build_conv3x3_program((1, 10, 12, 160), (1, 8, 10, 63), 160)
        p = qs.Program(img)
        free = p.free_before()[4]
        free_blocks = np.flatnonzero(free)
        # Build a program where only 139 blocks are free before op 4 by keeping the rest live.
        live_start = int(free_blocks[139])
        total_vtcm_blocks = (8 << 20) // BLOCK
        live_range = list(range(live_start, total_vtcm_blocks - 1))
        img_exact, _ = _build_conv3x3_program(
            (1, 10, 12, 160), (1, 8, 10, 63), 160, extra_live_blocks=live_range
        )
        p_exact = qs.Program(img_exact)
        report = p_exact.assign()
        self.assertEqual(report, [(4, 139, 47, 139)])
        self.assertEqual(int(p_exact.ops[4][9]), 139)

        # Idempotent re-assignment on already-staged program produces identical result.
        report2 = p_exact.assign()
        self.assertEqual(report2, [(4, 139, 47, 139)])
        self.assertEqual(int(p_exact.ops[4][9]), 139)

        # Case 2: 100 free blocks -> 100 // 47 * 47 = 94 blocks assigned (chunked).
        live_range_chunk = list(range(int(free_blocks[100]), total_vtcm_blocks - 1))
        img_chunk, _ = _build_conv3x3_program(
            (1, 10, 12, 160), (1, 8, 10, 63), 160, extra_live_blocks=live_range_chunk
        )
        p_chunk = qs.Program(img_chunk)
        self.assertEqual(p_chunk.assign(), [(4, 94, 47, 100)])

        # Case 3: 46 free blocks (< per_tile=47) -> 0 blocks assigned (clean fallback).
        live_range_zero = list(range(int(free_blocks[46]), total_vtcm_blocks - 1))
        img_zero, _ = _build_conv3x3_program(
            (1, 10, 12, 160), (1, 8, 10, 63), 160, extra_live_blocks=live_range_zero
        )
        p_zero = qs.Program(img_zero)
        self.assertEqual(p_zero.assign(), [(4, 0, 47, 46)])
        self.assertEqual(int(p_zero.ops[4][8]), 0)
        self.assertEqual(int(p_zero.ops[4][9]), 0)

    def test_host_open_exec_and_padding_lane_preservation(self):
        rng = np.random.default_rng(7)
        x_f16 = rng.uniform(-1.0, 1.0, size=(1, 10, 12, 42)).astype(np.float16)
        w_f16 = rng.uniform(-0.5, 0.5, size=(21, 3, 3, 64)).astype(np.float16)
        w_f16[:, :, :, 42:] = 0
        scales = np.ones(21, dtype=np.float16)
        biases = rng.uniform(-0.2, 0.2, size=21).astype(np.float16)
        fi_bytes = _pack_fi(scales.view(np.uint16), biases.view(np.uint16), tables=2)

        img, constants = _build_conv3x3_program(
            (1, 10, 12, 42),
            (1, 8, 10, 21),
            64,
            weights_f16=w_f16.view(np.uint16),
            fi_bytes=fi_bytes,
            tables=2,
        )
        p = qs.Program(img)
        free_before = len(np.flatnonzero(p.free_before()[4]))
        report = p.assign()
        self.assertEqual(report, [(4, 57, 19, free_before)])
        staged_img = np.frombuffer(p.serialize(), dtype=np.uint8).copy()
        const_arr = np.frombuffer(constants, dtype=np.uint8).copy()

        # Verify staging blocks are disjoint from x, out, w, fi, and completion tile
        used_blocks = set(p.blocks(0)[0].tolist()) | set(p.blocks(1)[0].tolist()) | set(p.blocks(2)[0].tolist()) | set(p.blocks(3)[0].tolist())
        staged_blocks = (p.words[int(p.ops[4][8]):int(p.ops[4][8]) + int(p.ops[4][9])] // BLOCK).tolist()
        self.assertTrue(used_blocks.isdisjoint(staged_blocks))
        self.assertNotIn(COMPLETION // BLOCK, staged_blocks)

        with tempfile.TemporaryDirectory(prefix="qnn16-conv3x3-unit-") as tmp:
            lib = tp.build(tmp)
            bad = C.c_uint32()
            err = lib.q16_host_open(staged_img.ctypes.data, staged_img.size, const_arr.size, C.byref(bad))
            self.assertEqual(err, 0, f"q16_program_open failed with {err} at op {bad.value}")

            vtcm = np.full(8 << 20, 0xA5, dtype=np.uint8)
            h = np.frombuffer(staged_img[:64].tobytes(), np.uint32)
            exchange = np.zeros(int(h[14]), dtype=np.uint8)
            scratch = np.zeros(int(h[13]), dtype=np.uint8)
            x_f32 = x_f16.astype(np.float32)
            exchange[:x_f32.nbytes] = np.frombuffer(x_f32.tobytes(), dtype=np.uint8)

            lib.q16_host_bind(vtcm.ctypes.data, exchange.ctypes.data, scratch.ctypes.data, const_arr.ctypes.data)
            for i in range(int(h[4])):
                self.assertEqual(lib.q16_host_step(i), 0)

            out_off = tp.summary_io_offset(staged_img, h, 1)
            got = np.frombuffer(exchange[out_off:out_off + 8 * 10 * 21 * 4].tobytes(), dtype=np.float32).reshape(1, 8, 10, 21)

            # Compute exact numpy reference matching FP16 inputs/weights/biases + ReLU clamp
            xf = x_f16.astype(np.float32)
            wf = w_f16[:, :, :, :42].astype(np.float32)
            ref = np.zeros((1, 8, 10, 21), dtype=np.float32)
            for ky in range(3):
                for kx in range(3):
                    ref += np.einsum("bhwc,oc->bhwo", xf[:, ky:ky + 8, kx:kx + 10, :], wf[:, ky, kx, :])
            ref = np.maximum(ref + biases.astype(np.float32), 0.0)
            np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

            # Out-of-bounds spatial & channel lanes in output Crouton blocks kept sentinel 0xa5a5
            out_vtcm_blocks = p.words[int(p.tensors[3][4]):int(p.tensors[3][4]) + int(p.tensors[3][5])]
            # Block index 2 (tx=2, cols 8..11) has cols 10..11 out of bounds and ch 21..31 out of bounds
            blk2 = vtcm[int(out_vtcm_blocks[2]):int(out_vtcm_blocks[2]) + BLOCK].view(np.uint16)
            # In Crouton block layout: ((y*2 + x//2)*32 + c)*2 + (x&1)
            for c in range(21, 32):
                self.assertEqual(blk2[(0 * 2 + 0) * 64 + c * 2 + 0], 0xA5A5)
            for x_local in (2, 3):
                self.assertEqual(blk2[(0 * 2 + (x_local // 2)) * 64 + 0 * 2 + (x_local & 1)], 0xA5A5)

            # Corrupting staging block index past word table must fail q16_program_open
            bad_img = staged_img.copy()
            bad_ops = np.frombuffer(bad_img, np.uint32, int(h[4]) * 16, int(h[9])).reshape(int(h[4]), 16)
            bad_ops[4, 8] = int(h[5])  # out of words span
            err_bad = lib.q16_host_open(bad_img.ctypes.data, bad_img.size, const_arr.size, C.byref(bad))
            self.assertNotEqual(err_bad, 0)


if __name__ == "__main__":
    unittest.main()
