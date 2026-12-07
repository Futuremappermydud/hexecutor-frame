# SPDX-License-Identifier: LGPL-3.0-or-later
import ctypes as C
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "hexecutor/offline"))

import qnn16_fuse as fuse  # noqa: E402
import qnn16_program as qp  # noqa: E402

BLOCK = qp.BLOCK
NONE = qp.NONE
KIND = qp.KIND


def _compile_host_lib(tmp_dir):
    so = Path(tmp_dir) / "libq16host.so"
    native = REPO / "hexecutor/native/qnn16"
    extra = ["-Dsection(x)="] if sys.platform == "darwin" else []
    subprocess.run(
        [
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", *extra,
            "-shared", "-fPIC", f"-I{native}",
            str(native / "program.c"),
            str(native / "exec.c"),
            str(native / "reference.c"),
            str(native / "qnn16_f32.c"),
            str(native / "qnn16_hvx.c"),
            *map(str, sorted((REPO / "hexecutor/native").glob("qnn_a*/*.c"))),
            str(REPO / "hexecutor/tests/qnn16_host_run.c"),
            "-lm", "-o", str(so),
        ],
        check=True,
    )
    lib = C.CDLL(str(so))
    lib.q16_host_open.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.POINTER(C.c_uint32)]
    lib.q16_host_bind.argtypes = [C.c_void_p] * 4
    lib.q16_host_bind_spill.argtypes = [C.c_void_p]
    lib.q16_host_step.argtypes = [C.c_uint32]
    return lib


class _Builder:
    """Minimal Q16P v1 program builder for synthetic fusion, validator and reference tests."""

    def __init__(self):
        self.tensors = []
        self.ops = []
        self.words = []
        self.constants = bytearray()
        self.io = []
        self._vtcm_ptr = 0x10000

    def alloc_blocks(self, n):
        offs = []
        for _ in range(n):
            offs.append(self._vtcm_ptr)
            self._vtcm_ptr += BLOCK
        return offs

    def alloc_direct(self, nbytes, align=128):
        self._vtcm_ptr = (self._vtcm_ptr + align - 1) // align * align
        off = self._vtcm_ptr
        self._vtcm_ptr = (off + nbytes + BLOCK - 1) // BLOCK * BLOCK
        return off

    def add_const(self, data):
        off = len(self.constants)
        pad = (128 - len(data) % 128) % 128
        self.constants.extend(data)
        self.constants.extend(b"\x00" * pad)
        return off, len(data)

    def crouton_tensor(self, dims, full=None, padding=(0, 0, 0, 0), blocks=None, dtype=0):
        full = full or dims
        b, h, w, c = full
        need = b * ((h + 7) // 8) * ((w + 3) // 4) * ((c + 31) // 32)
        if blocks is None:
            blocks = self.alloc_blocks(need)
        assert len(blocks) == need
        bf = len(self.words)
        self.words.extend(blocks)
        tid = len(self.tensors)
        self.tensors.append([0, dtype, 0, 0, bf, need, *dims, *full, *padding, 0, 0])
        return tid

    def direct_tensor(self, dims, dtype, nbytes=None, vtcm_off=None, padding=(0, 0, 0, 0), full=None):
        esz = 4 if dtype == 1 else (1 if dtype in (2, 4) else 2)
        full = full or dims
        nbytes = nbytes if nbytes is not None else (int(np.prod(full)) * esz)
        off = vtcm_off if vtcm_off is not None else self.alloc_direct(nbytes)
        tid = len(self.tensors)
        self.tensors.append([1, dtype, off, nbytes, 0, 0, *dims, *full, *padding, 0, 0])
        return tid

    def op(self, kind, x=NONE, y=NONE, z=NONE, out=NONE, p=()):
        pv = list(p) + [0] * (11 - len(p))
        idx = len(self.ops)
        self.ops.append([KIND[kind], x, y, z, out, *pv])
        return idx

    def add_io(self, in_shapes, out_shapes):
        ex = 0
        for sh in in_shapes:
            nb = int(np.prod(sh)) * 4
            self.io.append([*sh, ex, nb, 0, 0])
            ex = (ex + nb + 127) // 128 * 128
        for sh in out_shapes:
            nb = int(np.prod(sh)) * 4
            self.io.append([*sh, ex, nb, 0, 0])
            ex = (ex + nb + 127) // 128 * 128
        return ex, len(in_shapes), len(out_shapes)

    def pack(self, in_shapes, out_shapes, scratch_override=None):
        exch_bytes, nin, nout = self.add_io(in_shapes, out_shapes)
        consts = bytes(self.constants)
        sv = type("S", (), {"tensor_rows": self.tensors, "ops": self.ops, "words": self.words})()
        scratch = qp.scratch_bytes(sv) if scratch_override is None else scratch_override
        t_blob = b"".join(struct.pack("<20I", *r) for r in self.tensors)
        o_blob = b"".join(struct.pack("<16I", *o) for o in self.ops)
        w_blob = struct.pack(f"<{len(self.words)}I", *self.words) if self.words else b""
        io_blob = b"".join(struct.pack("<8I", *r) for r in self.io)
        toff = 128
        ooff = toff + len(t_blob)
        woff = ooff + len(o_blob)
        iooff = woff + len(w_blob)
        total = iooff + len(io_blob)
        import hashlib
        hdr = struct.pack(
            "<16I", qp.MAGIC, qp.VERSION, total, len(self.tensors), len(self.ops), len(self.words),
            nin, nout, toff, ooff, woff, iooff, len(consts), scratch, exch_bytes, qp.VTCM,
        )
        hdr += hashlib.sha256(consts).digest() + b"\x00" * 32
        return hdr + t_blob + o_blob + w_blob + io_blob, consts


def _make_dw_weights_and_fi(rng, groups, tables=2, compact=1):
    # Compact weights: groups * 9 * 128 bytes (each tap vector holds channels 2r, 2r+1 at bytes 8r..8r+8).
    # Xwe weights: groups * 9 * 2048 bytes (identity diagonal per tile_of_tap).
    tile_of_tap = (1, 4, 0, 7, 8, 6, 3, 5, 2)
    w_f16 = rng.uniform(-1.0, 1.0, size=(groups, 9, 32)).astype(np.float16)
    if compact:
        buf = np.zeros((groups, 9, 64), dtype=np.uint16)
        w_u16 = w_f16.view(np.uint16)
        for g in range(groups):
            for k in range(9):
                for r in range(16):
                    buf[g, k, r * 4] = w_u16[g, k, 2 * r]
                    buf[g, k, r * 4 + 3] = w_u16[g, k, 2 * r + 1]
        w_bytes = buf.tobytes()
    else:
        buf = np.zeros((groups, 9, 1024), dtype=np.uint16)
        w_u16 = w_f16.view(np.uint16)
        for g in range(groups):
            for k in range(9):
                t = tile_of_tap[k]
                for lane in range(32):
                    idx = (lane // 2) * 64 + lane * 2 + (lane % 2)
                    buf[g, t, idx] = w_u16[g, k, lane]
        w_bytes = buf.tobytes()

    fi = np.zeros((groups, tables, 64), dtype=np.uint32)
    scales = rng.uniform(0.25, 1.5, size=(groups, 32)).astype(np.float16).view(np.uint16)
    biases = rng.uniform(-0.5, 0.5, size=(groups, 32)).astype(np.float16).view(np.uint16)
    hi = np.full((groups, 32), np.float16(6.0).view(np.uint16), dtype=np.uint16)
    for g in range(groups):
        for c in range(32):
            fi[g, 0, c] = int(scales[g, c])
            fi[g, 0, 32 + c] = int(biases[g, c]) << 16
            if tables == 2:
                fi[g, 1, c] = int(hi[g, c]) << 16
    return w_bytes, fi.tobytes()


def _run_host(lib, image_bytes, const_bytes, in_arrays):
    img = np.frombuffer(image_bytes, np.uint8).copy()
    consts = np.frombuffer(const_bytes, np.uint8).copy()
    h = struct.unpack_from("<16I", img, 0)
    ops, nin, nout, scratch_b, exch_b, iooff = h[4], h[6], h[7], h[13], h[14], h[11]
    bad = C.c_uint32()
    err = lib.q16_host_open(img.ctypes.data, img.size, consts.size, C.byref(bad))
    if err:
        return err, bad.value, []
    vtcm = np.zeros(qp.VTCM, np.uint8)
    exch = np.zeros(exch_b, np.uint8)
    scratch = np.zeros(scratch_b, np.uint8)
    lib.q16_host_bind(vtcm.ctypes.data, exch.ctypes.data, scratch.ctypes.data, consts.ctypes.data)
    for slot, arr in enumerate(in_arrays):
        rec = struct.unpack_from("<8I", img, iooff + 32 * slot)
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        assert len(raw) == rec[5]
        exch[rec[4]:rec[4] + rec[5]] = np.frombuffer(raw, np.uint8)
    for i in range(ops):
        err = lib.q16_host_step(i)
        if err:
            return err, i, []
    outs = []
    for slot in range(nout):
        rec = struct.unpack_from("<8I", img, iooff + 32 * (nin + slot))
        outs.append(np.frombuffer(exch[rec[4]:rec[4] + rec[5]].tobytes(), np.float32).copy())
    return 0, NONE, outs


def _build_single_consumer_prog(
    oh=4, ow=5, sx_h=10, sx_w=12, sx_c=32, y_c=32, pad_w=3, compact=1, tables=2,
    extra_s2d_consumer=None, clobber_sx=None, defer_copy_mode=None, multi_dw_shared=False,
    rng=None,
):
    """Build synthetic single- or shared-S2D graph covering dataflow and liveness scenarios."""
    rng = rng or np.random.default_rng(7)
    groups = (y_c + 31) // 32
    b = _Builder()
    in_shape = [1, sx_h, sx_w, sx_c]
    out_shape = [1, oh, ow, y_c]
    in_f32 = b.direct_tensor(in_shape, 1)
    sx = b.crouton_tensor(in_shape, full=[1, ((sx_h + 7 + 7) // 8) * 8, ((sx_w + pad_w + 3) // 4) * 4, sx_c],
                          padding=[0, 7, pad_w, 0])
    b.op("INPUT", out=in_f32, p=(0, 0, 0, 0))
    b.op("CAST_F16", x=in_f32, out=sx)

    w_bytes, fi_bytes = _make_dw_weights_and_fi(rng, groups, tables=tables, compact=compact)
    w_off, w_len = b.add_const(w_bytes)
    f_off, f_len = b.add_const(fi_bytes)
    w_t = b.direct_tensor([1, 1, 1, w_len], 2, w_len)
    f_t = b.direct_tensor([1, 1, 1, f_len], 2, f_len)
    b.op("COPY", out=w_t, p=(w_off, w_len))
    b.op("COPY", out=f_t, p=(f_off, f_len))

    hy, wy = max(oh + 1, (sx_h + 1) // 2), max(ow + 1, (sx_w + 1) // 2)
    sy_nw = (wy + 3) // 4
    sy = b.crouton_tensor([1, hy, wy, 128], full=[1, ((hy + 7) // 8) * 8, sy_nw * 4, 128])
    b.op("S2D", x=sx, out=sy)

    extra_blocks = b.tensors[sx][4]
    sx_blks = b.words[extra_blocks:extra_blocks + b.tensors[sx][5]]
    defer_target_tid = None
    out_shape_list = [out_shape]
    if clobber_sx == "ZERO":
        b.op("ZERO", out=sx)
    elif defer_copy_mode is not None:
        # Allocate a 2 KiB constant tensor sharing sx's first VTCM block offset.
        overlap_off = sx_blks[0]
        c_raw = rng.uniform(-0.5, 0.5, size=(1024,)).astype(np.float16).tobytes()
        coff, clen = b.add_const(c_raw)
        defer_target_tid = b.direct_tensor([1, 1, 32, 32], 2, nbytes=clen, vtcm_off=overlap_off)
        b.op("COPY", out=defer_target_tid, p=(coff, clen))
        if defer_copy_mode == "unsafe_before_dw":
            # Read defer_target_tid before DW3X3_S2 via FORMAT -> OUTPUT
            probe_in = b.direct_tensor([1, 1, 32, 32], 0, nbytes=clen, vtcm_off=overlap_off)
            probe_out = b.direct_tensor([1, 1, 32, 32], 1)
            b.op("CAST_F32", x=probe_in, out=probe_out)
            out_shape_list.append([1, 1, 32, 32])
        elif defer_copy_mode == "unsafe_own_weights":
            # Make DW3X3_S2's weights alias sx's block offset (self-contradictory deferral)
            w_t = b.direct_tensor([1, 1, 1, w_len], 2, nbytes=w_len, vtcm_off=overlap_off)
            b.op("COPY", out=w_t, p=(w_off, w_len))

    dw_nw = (ow + 1 + 3) // 4
    sy_bf = b.tensors[sy][4]
    dw_blks = [b.words[sy_bf + (tx_i * 4 + q)] for tx_i in range(dw_nw) for q in range(4)]
    dw_in = b.crouton_tensor(
        [1, oh + 1, ow + 1, 128],
        full=[1, ((oh + 1 + 7) // 8) * 8, dw_nw * 4, 128],
        blocks=dw_blks,
    )
    out_t = b.crouton_tensor(out_shape, full=[1, ((oh + 7) // 8) * 8, ((ow + 3) // 4) * 4, 32])
    b.op("DW3X3_S2", x=dw_in, y=w_t, z=f_t, out=out_t, p=(tables, compact))

    if multi_dw_shared:
        out_t2 = b.crouton_tensor(out_shape, full=[1, ((oh + 7) // 8) * 8, ((ow + 3) // 4) * 4, 32])
        b.op("DW3X3_S2", x=dw_in, y=w_t, z=f_t, out=out_t2, p=(tables, compact))

    if defer_copy_mode == "safe":
        # Read defer_target_tid strictly AFTER DW3X3_S2
        after_in = b.direct_tensor([1, 1, 32, 32], 0, nbytes=BLOCK, vtcm_off=b.tensors[defer_target_tid][2])
        after_out = b.direct_tensor([1, 1, 32, 32], 1)
        b.op("CAST_F32", x=after_in, out=after_out)
        b.op("OUTPUT", x=after_out, p=(1, 0, 0, 0))
        out_shape_list.append([1, 1, 32, 32])
    elif defer_copy_mode == "unsafe_before_dw":
        b.op("OUTPUT", x=probe_out, p=(1, 0, 0, 0))

    if extra_s2d_consumer == "FORMAT":
        fmt_out = b.direct_tensor([1, hy, wy, 128], 0)
        b.op("FORMAT", x=sy, out=fmt_out)
        b.op("OUTPUT", x=fmt_out, p=(1, 0, 0, 0))
        out_shape_list.append([1, hy, wy, 128])
    elif extra_s2d_consumer == "partial_alias":
        # Partial write to sy's first block followed by direct read of sy -> unsafe to delete S2D
        part_out = b.crouton_tensor([1, 1, 1, 32], full=[1, 8, 4, 32],
                                    blocks=[b.words[b.tensors[sy][4]]])
        part_in = b.direct_tensor([1, 1, 1, 32], 0)
        b.op("CAST_F16", x=b.direct_tensor([1, 1, 1, 32], 1), out=part_in)
        b.op("FORMAT", x=part_in, out=part_out)
        fmt_out = b.direct_tensor([1, hy, wy, 128], 0)
        b.op("FORMAT", x=sy, out=fmt_out)
        b.op("OUTPUT", x=fmt_out, p=(1, 0, 0, 0))
        out_shape_list.append([1, hy, wy, 128])

    out_f32 = b.direct_tensor(out_shape, 1)
    b.op("CAST_F32", x=out_t, out=out_f32)
    b.op("OUTPUT", x=out_f32, p=(0, 0, 0, 0))
    if multi_dw_shared:
        out_f32_2 = b.direct_tensor(out_shape, 1)
        b.op("CAST_F32", x=out_t2, out=out_f32_2)
        b.op("OUTPUT", x=out_f32_2, p=(1, 0, 0, 0))
        out_shape_list.append(out_shape)

    img, consts = b.pack([in_shape], out_shape_list)
    x_val = rng.uniform(-2.0, 2.0, size=in_shape).astype(np.float32)
    return img, consts, [x_val]


class Qnn16FuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="qnn16-fuse-test-")
        cls.lib = _compile_host_lib(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_single_consumer_fusion_exact_and_border_geometry(self):
        rng = np.random.default_rng(11)
        # Test normal (compact=1, tables=2), non-compact Xwe (compact=0, tables=1), even pad_w,
        # short height/width border clamping, and partial last channel group.
        cases = [
            dict(oh=4, ow=5, sx_h=10, sx_w=12, sx_c=32, y_c=32, pad_w=3, compact=1, tables=2),
            dict(oh=3, ow=3, sx_h=7, sx_w=7, sx_c=32, y_c=32, pad_w=3, compact=0, tables=1),
            dict(oh=4, ow=4, sx_h=8, sx_w=8, sx_c=32, y_c=32, pad_w=0, compact=1, tables=2),
            dict(oh=2, ow=3, sx_h=3, sx_w=5, sx_c=20, y_c=24, pad_w=2, compact=1, tables=2),
        ]
        for kw in cases:
            with self.subTest(**kw):
                img, consts, ins = _build_single_consumer_prog(rng=rng, **kw)
                fused_img, stats = fuse.fuse_image(img)
                self.assertEqual(stats["dw_fused"], 1)
                self.assertEqual(stats["s2d_eliminated"], 1)
                err0, op0, o0 = _run_host(self.lib, img, consts, ins)
                self.assertEqual(err0, 0, f"baseline op {op0} err {err0}")
                err1, op1, o1 = _run_host(self.lib, fused_img, consts, ins)
                self.assertEqual(err1, 0, f"fused op {op1} err {err1}")
                self.assertTrue(np.array_equal(o0[0], o1[0]))

    def test_nh2_seam_equivalent_fusion_and_seam_mismatch_rejection(self):
        rng = np.random.default_rng(23)
        for seam_match in (True, False):
            with self.subTest(seam_match=seam_match):
                b = _Builder()
                in_shape = [1, 17, 18, 32]
                in_f32 = b.direct_tensor(in_shape, 1)
                b.op("INPUT", out=in_f32, p=(0, 0, 0, 0))
                # Shared seam block row: sx0 [1,16,18,32] pad=[0,7,3,0] full=[1,24,24,32] (3x6 blocks),
                # sx1 [1,2,18,32] pad=[0,7,3,0] full=[1,16,24,32] (2x6 blocks) sharing row 2 == row 0.
                sx0_blks = b.alloc_blocks(18)
                sx1_row1 = b.alloc_blocks(6)
                sx1_blks = (sx0_blks[12:18] if seam_match else b.alloc_blocks(6)) + sx1_row1
                sx_full = b.crouton_tensor(in_shape, full=[1, 24, 24, 32], padding=[0, 7, 3, 0],
                                           blocks=sx0_blks)
                b.op("CAST_F16", x=in_f32, out=sx_full)
                sx0 = b.crouton_tensor([1, 16, 18, 32], full=[1, 24, 24, 32], padding=[0, 7, 3, 0],
                                       blocks=sx0_blks)
                sx1 = b.crouton_tensor([1, 2, 18, 32], full=[1, 16, 24, 32], padding=[0, 7, 3, 0],
                                       blocks=sx1_blks)
                if not seam_match:
                    # Copy row 16 cleanly into sx1 row 0 only conceptually, blocks still differ so fusion declines.
                    in1 = b.direct_tensor([1, 2, 18, 32], 1)
                    b.op("INPUT", out=in1, p=(0, 15, 0, 0))
                    b.op("CAST_F16", x=in1, out=sx1)

                sy0 = b.crouton_tensor([1, 8, 10, 128], full=[1, 8, 12, 128])
                sy1 = b.crouton_tensor([1, 1, 10, 128], full=[1, 8, 12, 128])
                b.op("S2D", x=sx0, out=sy0)
                b.op("S2D", x=sx1, out=sy1)
                dw_x = b.crouton_tensor([1, 9, 10, 128], full=[1, 16, 12, 128],
                                        blocks=b.words[b.tensors[sy0][4]:b.tensors[sy0][4] + 12] +
                                               b.words[b.tensors[sy1][4]:b.tensors[sy1][4] + 12])
                w_bytes, fi_bytes = _make_dw_weights_and_fi(rng, 1)
                woff, wlen = b.add_const(w_bytes)
                foff, flen = b.add_const(fi_bytes)
                wt = b.direct_tensor([1, 1, 1, wlen], 2, wlen)
                ft = b.direct_tensor([1, 1, 1, flen], 2, flen)
                b.op("COPY", out=wt, p=(woff, wlen))
                b.op("COPY", out=ft, p=(foff, flen))
                out_t = b.crouton_tensor([1, 8, 8, 32], full=[1, 8, 8, 32])
                b.op("DW3X3_S2", x=dw_x, y=wt, z=ft, out=out_t, p=(2, 1))
                out_f32 = b.direct_tensor([1, 8, 8, 32], 1)
                b.op("CAST_F32", x=out_t, out=out_f32)
                b.op("OUTPUT", x=out_f32, p=(0, 0, 0, 0))
                img, consts = b.pack([in_shape], [[1, 8, 8, 32]])
                x_val = rng.uniform(-1.5, 1.5, size=in_shape).astype(np.float32)

                fused_img, stats = fuse.fuse_image(img)
                if seam_match:
                    self.assertEqual((stats["dw_fused"], stats["s2d_eliminated"]), (1, 2))
                    e0, _, o0 = _run_host(self.lib, img, consts, [x_val])
                    e1, _, o1 = _run_host(self.lib, fused_img, consts, [x_val])
                    self.assertEqual((e0, e1), (0, 0))
                    self.assertTrue(np.array_equal(o0[0], o1[0]))
                else:
                    self.assertEqual((stats["dw_fused"], stats["s2d_eliminated"]), (0, 0))

    def test_shared_s2d_multi_consumer_eliminates_when_both_fuse(self):
        img, consts, ins = _build_single_consumer_prog(multi_dw_shared=True)
        fused_img, stats = fuse.fuse_image(img)
        self.assertEqual(stats["dw_fused"], 2)
        self.assertEqual(stats["s2d_eliminated"], 1)
        e0, _, o0 = _run_host(self.lib, img, consts, ins)
        e1, _, o1 = _run_host(self.lib, fused_img, consts, ins)
        self.assertEqual((e0, e1), (0, 0))
        self.assertTrue(np.array_equal(o0[0], o1[0]))
        self.assertTrue(np.array_equal(o0[1], o1[1]))

    def test_non_dw_consumer_or_partial_alias_keeps_s2d(self):
        for mode in ("FORMAT", "partial_alias"):
            with self.subTest(mode=mode):
                img, consts, ins = _build_single_consumer_prog(extra_s2d_consumer=mode)
                fused_img, stats = fuse.fuse_image(img)
                self.assertEqual(stats["dw_fused"], 1)
                self.assertEqual(stats["s2d_eliminated"], 0)
                e0, _, o0 = _run_host(self.lib, img, consts, ins)
                e1, _, o1 = _run_host(self.lib, fused_img, consts, ins)
                self.assertEqual((e0, e1), (0, 0))
                self.assertTrue(np.array_equal(o0[0], o1[0]))
                self.assertTrue(np.array_equal(o0[1], o1[1]))

    def test_non_copy_clobber_prevents_fusion(self):
        img, consts, ins = _build_single_consumer_prog(clobber_sx="ZERO")
        fused_img, stats = fuse.fuse_image(img)
        self.assertEqual((stats["dw_fused"], stats["s2d_eliminated"]), (0, 0))
        self.assertEqual(img, fused_img)

    def test_copy_deferral_safe_and_unsafe_hazards(self):
        img_s, const_s, in_s = _build_single_consumer_prog(defer_copy_mode="safe")
        fused_s, stats_s = fuse.fuse_image(img_s)
        self.assertEqual((stats_s["dw_fused"], stats_s["s2d_eliminated"], stats_s["copies_deferred"]), (1, 1, 1))
        e0, _, o0 = _run_host(self.lib, img_s, const_s, in_s)
        e1, _, o1 = _run_host(self.lib, fused_s, const_s, in_s)
        self.assertEqual((e0, e1), (0, 0))
        self.assertTrue(np.array_equal(o0[0], o1[0]))
        self.assertTrue(np.array_equal(o0[1], o1[1]))

        for bad in ("unsafe_before_dw", "unsafe_own_weights"):
            with self.subTest(bad=bad):
                img_u, const_u, in_u = _build_single_consumer_prog(defer_copy_mode=bad)
                _, stats_u = fuse.fuse_image(img_u)
                self.assertEqual((stats_u["dw_fused"], stats_u["s2d_eliminated"], stats_u["copies_deferred"]), (0, 0, 0))

    def test_inplace_alias_dw_out_overlapping_sx_refuses_fusion(self):
        b = _Builder()
        rng = np.random.default_rng(99)
        in_shape = [1, 10, 12, 32]
        in_f32 = b.direct_tensor(in_shape, 1)
        b.op("INPUT", out=in_f32, p=(0, 0, 0, 0))
        shared_blks = b.alloc_blocks(12)
        sx = b.crouton_tensor(in_shape, full=[1, 24, 16, 32], padding=[0, 7, 3, 0], blocks=shared_blks)
        b.op("CAST_F16", x=in_f32, out=sx)
        sy = b.crouton_tensor([1, 5, 6, 128], full=[1, 8, 8, 128])
        b.op("S2D", x=sx, out=sy)
        w_bytes, fi_bytes = _make_dw_weights_and_fi(rng, 1)
        woff, wlen = b.add_const(w_bytes)
        foff, flen = b.add_const(fi_bytes)
        wt = b.direct_tensor([1, 1, 1, wlen], 2, wlen)
        ft = b.direct_tensor([1, 1, 1, flen], 2, flen)
        b.op("COPY", out=wt, p=(woff, wlen))
        b.op("COPY", out=ft, p=(foff, flen))
        # DW output reuses blocks from sx directly -> cannot bypass S2D in place.
        out_t = b.crouton_tensor([1, 4, 5, 32], full=[1, 8, 8, 32], blocks=shared_blks[:2])
        b.op("DW3X3_S2", x=sy, y=wt, z=ft, out=out_t, p=(2, 1))
        out_f32 = b.direct_tensor([1, 4, 5, 32], 1)
        b.op("CAST_F32", x=out_t, out=out_f32)
        b.op("OUTPUT", x=out_f32, p=(0, 0, 0, 0))
        img, _ = b.pack([in_shape], [[1, 4, 5, 32]])
        _, stats = fuse.fuse_image(img)
        self.assertEqual((stats["dw_fused"], stats["s2d_eliminated"]), (0, 0))

    def test_program_c_validator_accepts_and_rejects_direct_variants(self):
        def make_direct(xc=32, oc=32, p1=1, p2=1, xh=10, xw=12, oh=4, ow=5,
                        wbytes_override=None, scratch_override=None, x_dtype=0, y_dtype=0):
            b = _Builder()
            rng = np.random.default_rng(1)
            groups = (oc + 31) // 32
            tx = b.crouton_tensor([1, xh, xw, xc], dtype=x_dtype) if xh and xw and xc else b.direct_tensor([1, 1, 1, 1], x_dtype)
            if not (xh and xw and xc):
                b.tensors[tx][6:10] = [1, xh, xw, xc]
            ty = b.crouton_tensor([1, oh, ow, oc], dtype=y_dtype) if oh and ow and oc else b.direct_tensor([1, 1, 1, 1], y_dtype)
            if not (oh and ow and oc):
                b.tensors[ty][6:10] = [1, oh, ow, oc]
            wb, fb = _make_dw_weights_and_fi(rng, max(groups, 1), tables=2, compact=1 if p1 else 0)
            wo, wl = b.add_const(wb)
            fo, fl = b.add_const(fb)
            wt = b.direct_tensor([1, 1, 1, wl], 2, nbytes=wl if wbytes_override is None else wbytes_override)
            ft = b.direct_tensor([1, 1, 1, fl], 2, nbytes=fl)
            b.op("DW3X3_S2", x=tx, y=wt, z=ft, out=ty, p=(2, p1, p2))
            return b.pack([[1, 1, 1, 1]], [[1, 1, 1, 1]], scratch_override=scratch_override)

        bad = C.c_uint32()
        for good_kw in [
            dict(xc=32, oc=32, p1=1, p2=1),
            dict(xc=20, oc=24, p1=0, p2=1),
            dict(xc=64, oc=64, p1=1, p2=1),
        ]:
            img, consts = make_direct(**good_kw)
            err = self.lib.q16_host_open(np.frombuffer(img, np.uint8).ctypes.data, len(img), len(consts), C.byref(bad))
            self.assertEqual(err, 0, f"valid direct rejected: err={err} kw={good_kw}")

        for want_err, bad_kw in [
            (4, dict(p2=2)),                 # Q16_OPERATOR: invalid p[2]
            (4, dict(xc=64, oc=32)),         # Q16_OPERATOR: group count mismatch
            (4, dict(xc=128, oc=32)),        # Q16_OPERATOR: S2D channel count passed with p2=1
            (4, dict(x_dtype=3)),            # Q16_OPERATOR: non-FP16 input
            (4, dict(wbytes_override=128)),  # Q16_OPERATOR: short weights
            (5, dict(scratch_override=128)), # Q16_SCRATCH: insufficient scratch
        ]:
            img, consts = make_direct(**bad_kw)
            err = self.lib.q16_host_open(np.frombuffer(img, np.uint8).ctypes.data, len(img), len(consts), C.byref(bad))
            self.assertEqual(err, want_err, f"bad_kw={bad_kw} got err={err}, expected {want_err}")

    def test_all_kinds_covered_by_half_mask_analysis(self):
        # Ensure _op_half_masks never misses any kind defined in qnn16_program.KINDS.
        for name in qp.KINDS:
            if name in ("COPY", "ZERO", "FILL", "ZAP", "ZAP_U8", "CONV1X1", "SPILL_FILL", "INPUT",
                        "INPUT_U16", "INPUT_U8", "INPUT_PAD_U16"):
                continue
            row = [KIND[name], NONE, NONE, NONE, NONE] + [0] * 11
            res = fuse._op_half_masks([[0] * 20], [row], [], 0)
            self.assertIsNotNone(res, f"{name} returned None")

    def test_fuse_is_idempotent_and_preserves_partial_shared_s2d(self):
        rng = np.random.default_rng(123)
        # Single-consumer fusion idempotence: fusing an already-fused image is a no-op.
        img, consts, ins = _build_single_consumer_prog(rng=rng)
        fused1, s1 = fuse.fuse_image(img)
        fused2, s2 = fuse.fuse_image(fused1)
        self.assertEqual((s1["dw_fused"], s1["s2d_eliminated"]), (1, 1))
        self.assertEqual((s2["dw_fused"], s2["s2d_eliminated"]), (0, 0))
        self.assertEqual(fused1, fused2)

        # Two DW3X3_S2 consumers sharing S2D_a, where the second also needs S2D_b whose input is clobbered
        # before the second DW runs -> first DW fuses, second stays unfused, shared S2D_a is preserved.
        b = _Builder()
        in_shape = [1, 10, 12, 32]
        f32_0 = b.direct_tensor(in_shape, 1)
        f32_1 = b.direct_tensor(in_shape, 1)
        b.op("INPUT", out=f32_0, p=(0, 0, 0, 0))
        b.op("INPUT", out=f32_1, p=(1, 0, 0, 0))
        sx_a = b.crouton_tensor(in_shape, full=[1, 24, 16, 32], padding=[0, 7, 3, 0])
        sx_b = b.crouton_tensor(in_shape, full=[1, 24, 16, 32], padding=[0, 7, 3, 0])
        b.op("CAST_F16", x=f32_0, out=sx_a)
        b.op("CAST_F16", x=f32_1, out=sx_b)
        sy_a = b.crouton_tensor([1, 5, 6, 128], full=[1, 8, 8, 128])
        sy_b = b.crouton_tensor([1, 5, 6, 128], full=[1, 8, 8, 128])
        b.op("S2D", x=sx_a, out=sy_a)
        b.op("S2D", x=sx_b, out=sy_b)

        w1, fi1 = _make_dw_weights_and_fi(rng, 1)
        w2, fi2 = _make_dw_weights_and_fi(rng, 2)
        wo1, wl1 = b.add_const(w1)
        fo1, fl1 = b.add_const(fi1)
        wo2, wl2 = b.add_const(w2)
        fo2, fl2 = b.add_const(fi2)
        wt1, ft1 = b.direct_tensor([1, 1, 1, wl1], 2, wl1), b.direct_tensor([1, 1, 1, fl1], 2, fl1)
        wt2, ft2 = b.direct_tensor([1, 1, 1, wl2], 2, wl2), b.direct_tensor([1, 1, 1, fl2], 2, fl2)
        b.op("COPY", out=wt1, p=(wo1, wl1))
        b.op("COPY", out=ft1, p=(fo1, fl1))
        b.op("COPY", out=wt2, p=(wo2, wl2))
        b.op("COPY", out=ft2, p=(fo2, fl2))

        out1 = b.crouton_tensor([1, 4, 5, 32], full=[1, 8, 8, 32])
        b.op("DW3X3_S2", x=sy_a, y=wt1, z=ft1, out=out1, p=(2, 1))
        # Clobber sx_b cleanly with ZERO before second DW so only DW #1 can fuse.
        b.op("ZERO", out=sx_b)
        sy_a_blks = b.words[b.tensors[sy_a][4]:b.tensors[sy_a][4] + b.tensors[sy_a][5]]
        sy_b_blks = b.words[b.tensors[sy_b][4]:b.tensors[sy_b][4] + b.tensors[sy_b][5]]
        ab_blks = []
        for col in range(2):
            ab_blks.extend(sy_a_blks[col * 4:(col + 1) * 4])
            ab_blks.extend(sy_b_blks[col * 4:(col + 1) * 4])
        sy_ab = b.crouton_tensor([1, 5, 6, 256], full=[1, 8, 8, 256], blocks=ab_blks)
        out2 = b.crouton_tensor([1, 4, 5, 64], full=[1, 8, 8, 64])
        b.op("DW3X3_S2", x=sy_ab, y=wt2, z=ft2, out=out2, p=(2, 1))

        f32_out1 = b.direct_tensor([1, 4, 5, 32], 1)
        f32_out2 = b.direct_tensor([1, 4, 5, 64], 1)
        b.op("CAST_F32", x=out1, out=f32_out1)
        b.op("CAST_F32", x=out2, out=f32_out2)
        b.op("OUTPUT", x=f32_out1, p=(0, 0, 0, 0))
        b.op("OUTPUT", x=f32_out2, p=(1, 0, 0, 0))

        p_img, p_const = b.pack([in_shape, in_shape], [[1, 4, 5, 32], [1, 4, 5, 64]])
        p_fused, stats = fuse.fuse_image(p_img)
        self.assertEqual((stats["dw_fused"], stats["s2d_eliminated"]), (1, 0))
        in_pair = [rng.uniform(-1.0, 1.0, size=in_shape).astype(np.float32),
                   rng.uniform(-1.0, 1.0, size=in_shape).astype(np.float32)]
        e0, _, o0 = _run_host(self.lib, p_img, p_const, in_pair)
        e1, _, o1 = _run_host(self.lib, p_fused, p_const, in_pair)
        self.assertEqual((e0, e1), (0, 0))
        self.assertTrue(np.array_equal(o0[0], o1[0]))
        self.assertTrue(np.array_equal(o0[1], o1[1]))


if __name__ == "__main__":
    unittest.main()
