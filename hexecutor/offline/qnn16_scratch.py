#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Give the staged HMX convolutions of a Q16P program VTCM scratch blocks.

Q16_CONV3X3 and Q16_CONV3X3_S2 run on HMX by staging shifted copies of their
input tiles (hexecutor/native/qnn16/qnn16_tile.c). QNN's plan uses the whole
8 MiB VTCM window, so the staging tiles borrow blocks that are dead while the
operation runs: a 2 KiB block is free at an operation when the operation does
not touch it and the next access to it, in program order and wrapping to the
start of the next run, overwrites all of it (a weight COPY, a ZERO, an HMX 1x1
output store, or any operation's output tensor that has no padding and fills
its blocks). Any other access, including a partial write, keeps a block live.
hexecutor/tests/test_qnn16_scratch_poison.py checks the assignment on the host. The block offsets are appended to the word table; p[3] is their word
index and p[4] their count (0: the float path). Q16_CONV_U8 (W8A8) and Q16_CONV_U16 (W8A16) take p[5] and p[6]
the same way: per output tile, its activation tiles then one temporary per output group.

With the constant pool, it also marks the Welford partials whose weights are the
reciprocal counts 1 / (i + 1) (p[0] = 1), which lets the DSP use a closed form.

Usage: qnn16_scratch.py [OPTIONS] IN.q16p OUT.q16p [CONSTANTS.q16c]
"""
import argparse

import numpy as np

BLOCK = 2048
VTCM = 0x800000
NONE = 0xFFFFFFFF
K = dict(COPY=1, ZERO=2, CONV1X1=3, DW1X1=4, DW3X3=5, CONV3X3=6, S2D=7, DW3X3_S2=8, IM2COL=9, INPUT=10, OUTPUT=11,
         FORMAT=12, CAST_F32=13, CAST_F16=14, MUL=15, MINMAX=16, SIGMOID=17, RESHAPE=18, CONCAT=19, SLICE=20,
         SHUFFLE=21, TRANSPOSE=22, AVGPOOL=23, X2S=24, ZAP=25, PW1X1=26, SWISH=27, WELFORD_PARTIAL=28,
         CONV3X3_S2=29, WELFORD_MERGE=30, MOVE=31, ADD_SWISH=32, GROUP_MOMENTS=33, DECIMATE=34, SLICE_F32=35,
         INSTANCE_NORM=36, RESIZE_BILINEAR=37, SOFTMAX=38, PW_SWISH=39, REDUCE_SUM=40, RESIZE_NEAREST=41,
         L2NORM=42, REDUCE_MEAN=43, PW_TANH=44, AFFINE=45, INPUT_U16=46, OUTPUT_U16=47, LINCLIP_U16=55,
         ADD_U16=62, TANH=64, FILL=65,
         # W8A16 kinds (Q16_A16_FIRST = Q16_CONV_U16).
         CONV_U16=66, MUL_EW_U16=67, INPUT_PAD_U16=68,
         # W8A8 kinds, in program.h order (Q16_INPUT_U8 = Q16_A16_END).
         INPUT_U8=69, OUTPUT_U8=70, FORMAT_U8=71, CONCAT_U8=72, SLICE_U8=73, S2D_U8=74, RESIZE_NEAREST_U8=75,
         ZAP_U8=76, CONV_U8=77, LINCLIP_U8=78, ADD_U8=79, MUL_U8=80)
READ_XYZ = {K[n] for n in ("DW1X1", "DW3X3", "CONV3X3", "DW3X3_S2", "CONV3X3_S2", "PW1X1", "PW_SWISH", "PW_TANH",
                           "CONV_U8", "CONV_U16")}
READ_X = {K[n] for n in ("S2D", "IM2COL", "OUTPUT", "FORMAT", "CAST_F32", "CAST_F16", "MINMAX", "SIGMOID", "RESHAPE",
                         "SLICE", "SHUFFLE", "TRANSPOSE", "AVGPOOL", "X2S", "SWISH", "MOVE", "ADD_SWISH", "DECIMATE",
                         "SLICE_F32", "RESIZE_BILINEAR", "SOFTMAX", "REDUCE_SUM", "RESIZE_NEAREST",
                         "L2NORM", "REDUCE_MEAN", "AFFINE", "TANH",
                         "OUTPUT_U8", "FORMAT_U8", "SLICE_U8", "S2D_U8", "RESIZE_NEAREST_U8", "LINCLIP_U8",
                         "OUTPUT_U16", "LINCLIP_U16")}
# Staging slots as p-list indices (word index, count); the op row holds p[k] at row index 5 + k.
STAGE = {K["CONV3X3"]: (3, 4), K["CONV3X3_S2"]: (3, 4), K["PW1X1"]: (3, 4), K["CONV_U8"]: (5, 6), K["CONV_U16"]: (5, 6),
         K["ADD_U8"]: (6, 7), K["MUL_U8"]: (6, 7)}
MEMO_BLOCKS = 64  # Q16_A8_MEMO_BLOCKS (qnn_a8/a8.h): the ADD_U8/MUL_U8 pair memo


class Program:
    def __init__(self, image):
        self.image = bytearray(image)
        h = np.frombuffer(image[:128], np.uint32)
        assert h[0] == 0x50363151, "not a Q16P image"
        self.nt, self.nops, self.nwords = int(h[3]), int(h[4]), int(h[5])
        self.toff, self.opoff, self.woff, self.iooff = int(h[8]), int(h[9]), int(h[10]), int(h[11])
        self.vtcm_bytes = int(h[15])
        self.tensors = np.frombuffer(image, np.uint32, self.nt * 20, self.toff).reshape(self.nt, 20)
        self.ops = np.frombuffer(image, np.uint32, self.nops * 16, self.opoff).reshape(self.nops, 16).copy()
        self.words = np.frombuffer(image, np.uint32, self.nwords, self.woff).copy()

    def blocks(self, tid):
        """(touched blocks, fully covered blocks) of a tensor in VTCM."""
        t = self.tensors[tid]
        if t[0] == 2:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        if t[0] == 1:
            lo, hi = int(t[2]), int(t[2]) + int(t[3])
            touched = np.arange(lo // BLOCK, (hi + BLOCK - 1) // BLOCK)
            full = np.arange((lo + BLOCK - 1) // BLOCK, hi // BLOCK)
            return touched, full
        b = self.words[int(t[4]):int(t[4]) + int(t[5])]
        b = (b[b != NONE] // BLOCK).astype(np.int64)
        return b, b

    def accesses(self, i):
        """(blocks read or partly written, blocks wholly overwritten) by operation i."""
        o = self.ops[i]
        kind, x, y, z, out, p = int(o[0]), int(o[1]), int(o[2]), int(o[3]), int(o[4]), [int(v) for v in o[5:]]
        keep, kill = [], []

        def read(t):
            if t != NONE:
                keep.append(self.blocks(t)[0])

        def write(t):
            # Every handler writes its whole logical output. When the tensor has no padding and, in
            # tiles, fills its blocks (rows, columns and channels in whole blocks), each block it
            # covers is wholly overwritten; an in-place operand stays live through its read.
            if t == NONE:
                return
            touched, full = self.blocks(t)
            row = self.tensors[t]
            whole = list(row[6:10]) == list(row[10:14]) and not any(row[14:18])
            if row[0] == 0:  # Crouton: 8 columns per block for U8 (type 4), 4 for the other types
                whole = whole and not (row[7] % 8 or row[8] % (8 if row[1] == 4 else 4) or row[9] % 32)
            if whole:
                kill.append(full)
                keep.append(np.setdiff1d(touched, full))
            else:
                keep.append(touched)

        if kind == K["COPY"]:
            t = self.tensors[out]
            if t[0] == 1:
                lo, hi = int(t[2]), int(t[2]) + p[1]
                full = np.arange((lo + BLOCK - 1) // BLOCK, hi // BLOCK)
                kill.append(full)
                keep.append(np.setdiff1d(np.arange(lo // BLOCK, (hi + BLOCK - 1) // BLOCK), full))
        elif kind == K["ZERO"]:
            touched, full = self.blocks(out)
            kill.append(full)
            keep.append(np.setdiff1d(touched, full))
        elif kind == K["CONV1X1"]:
            m, k, n, at = p[0], p[1], p[2], p[4]
            keep.append(self.words[at:at + m * k].astype(np.int64) // BLOCK)
            kill.append(self.words[at + m * k:at + m * k + m * n].astype(np.int64) // BLOCK)
            read(y), read(z)
        elif kind in READ_XYZ:
            read(x), read(y), read(z), write(out)
            if kind in STAGE and p[STAGE[kind][1]]:
                at, n = STAGE[kind]
                keep.append(self.words[p[at]:p[at] + p[n]].astype(np.int64) // BLOCK)
        elif kind in READ_X:
            read(x), write(out)
        elif kind in (K["INPUT"], K["INPUT_U8"], K["INPUT_U16"], K["INPUT_PAD_U16"]):
            write(out)
        elif kind in (K["MUL"], K["ADD_U8"], K["MUL_U8"], K["ADD_U16"], K["MUL_EW_U16"]):
            read(x), read(y), write(out)
            if kind in STAGE and p[STAGE[kind][1]]:
                at, n = STAGE[kind]
                keep.append(self.words[p[at]:p[at] + p[n]].astype(np.int64) // BLOCK)
        elif kind in (K["CONCAT"], K["CONCAT_U8"]):
            for t in self.words[p[1]:p[1] + p[2]]:
                read(int(t))
            write(out)
        elif kind in (K["ZAP"], K["ZAP_U8"]):
            keep.append(self.words[p[0]:p[0] + p[1]].astype(np.int64) // BLOCK)
        elif kind == K["FILL"]:
            # Every listed block is overwritten with the pattern: dead before this operation.
            kill.append(self.words[p[0]:p[0] + p[1]].astype(np.int64) // BLOCK)
        elif kind == K["WELFORD_PARTIAL"]:
            read(x), read(y), write(out)
        elif kind == K["WELFORD_MERGE"]:
            read(x), read(y), write(out)
            for t in self.words[p[0]:p[0] + p[1]]:
                read(int(t))
        elif kind in (K["GROUP_MOMENTS"], K["INSTANCE_NORM"]):
            read(x), read(y), read(z), read(p[0]), write(out)
        else:
            raise SystemExit(f"operation {i}: unknown kind {kind}")
        cat = lambda v: np.unique(np.concatenate(v)) if v else np.zeros(0, np.int64)
        keep, kill = cat(keep), cat(kill)
        return keep, np.setdiff1d(kill, keep)

    def free_before(self):
        """free[i]: boolean per block, usable as scratch while operation i runs."""
        nb = self.vtcm_bytes // BLOCK
        acc = [self.accesses(i) for i in range(self.nops)]
        # state after scanning ops i..end then wrapping: True when the next access is a whole overwrite.
        dead = np.ones(nb, bool)  # a block the program never touches
        for _ in range(2):  # second pass uses the wrapped state
            free = [None] * self.nops
            for i in range(self.nops - 1, -1, -1):
                keep, kill = acc[i]
                dead[kill] = True
                dead[keep] = False
                free[i] = dead.copy()
        for i in range(self.nops):
            keep, kill = acc[i]
            free[i][kill] = False  # the operation's own outputs
            free[i][nb - 1] = False  # HMX completion tile
        return free

    def need(self, i):
        """(staging tiles for every output tile at once, tiles per output tile) of operation i, or (0, 0)."""
        o = self.ops[i]
        kind = int(o[0])
        if kind in (K["ADD_U8"], K["MUL_U8"]):
            return MEMO_BLOCKS, MEMO_BLOCKS  # all or nothing
        if kind in (K["CONV_U8"], K["CONV_U16"]):
            # Per output tile: K activation tiles (taps x input groups) then one temporary per output group.
            x, out = self.tensors[int(o[1])], self.tensors[int(o[4])]
            if x[0] or out[0]:
                return 0, 0
            k, ci, co = int(o[5]), int(o[7]), int(o[8])
            per = (ci // 32) * (1 if k == 1 else 9) + co // 32
            fh, fw = (int(v) for v in out[11:13])
            bw = 8 if kind == K["CONV_U8"] else 4  # u8 blocks are 8 columns wide, u16 blocks 4
            tiles = -(-fh // 8) * -(-fw // bw)  # b = 1 (full batch), output tiles over the full grid
            return tiles * per, per
        if kind == K["PW1X1"]:
            # Weight tiles (kg * ng) then temporary output blocks for every output block (ng * blocks).
            out = self.tensors[int(o[4])]
            if out[0] or self.tensors[int(o[1])][0]:
                return 0, 0
            fb, fh, fw, fc = (int(v) for v in out[10:14])
            ng, kg = fc // 32, (int(o[6]) + 31) // 32
            if not ng or not kg:
                return 0, 0
            return kg * ng + ng * fb * ((fh + 7) // 8) * ((fw + 3) // 4), 1
        if kind not in (K["CONV3X3"], K["CONV3X3_S2"]):
            return 0, 0
        x, w, fi, out = (self.tensors[int(o[j])] for j in (1, 2, 3, 4))
        if x[0] or out[0] or w[0] != 1 or int(w[2]) % BLOCK or fi[0] != 1 or int(o[5]) not in (1, 2):
            return 0, 0
        ob, oh, ow, oc = (int(v) for v in out[6:10])
        fb, fh, fw, fc = (int(v) for v in out[10:14])
        # The output may be a view of fewer rows, columns or channels than its blocks hold, within the same tile grid.
        if (fb != ob or -(-fh // 8) != -(-oh // 8) or -(-fw // 4) != -(-ow // 4) or
                fc % 32 or fc // 32 != (oc + 31) // 32 or any(out[14:18]) or not (ob and oh and ow and oc)):
            return 0, 0
        out_blocks = self.words[int(out[4]):int(out[4]) + int(out[5])]
        if np.any(out_blocks == NONE):
            return 0, 0
        groups = (int(o[6]) + 31) // 32 if kind == K["CONV3X3"] else int(x[9]) // 128
        if not groups or int(x[6]) != ob or int(x[14]) or int(x[17]):
            return 0, 0
        if kind == K["CONV3X3_S2"]:
            if int(x[9]) != groups * 128 or int(x[7]) < oh + 1 or int(x[8]) < ow + 1:
                return 0, 0
        elif int(x[9]) > groups * 32 or int(x[9]) + 31 < groups * 32 or int(x[7]) != oh + 2 or int(x[8]) != ow + 2:
            return 0, 0
        k_tiles = groups * 9
        ng = fc // 32
        tiles = ob * -(-oh // 8) * -(-ow // 4)  # partial last tiles are staged whole
        full_spatial = ob * (oh // 8) * (ow // 4)
        temp_total = (tiles - full_spatial) * ng + (full_spatial if oc % 32 else 0)
        per_tile = k_tiles + (ng if (oh % 8 or ow % 4) else (1 if oc % 32 else 0))
        return tiles * k_tiles + temp_total, per_tile

    def direct_pointwise(self, i):
        o = self.ops[i]
        if o[0] != K["CONV_U16"] or o[5] != 1 or o[6] != 1:
            return False
        x, w, fi, out = (self.tensors[t] for t in o[1:5])
        if x[0] or out[0] or w[0] != 1 or fi[0] != 1 or w[2] % 1024 or fi[2] % 256:
            return False
        if x[10] != 1 or out[10] != 1 or any(x[14:18]) or any(out[14:18]):
            return False
        if (tuple(x[11:13]) != tuple(out[11:13]) or x[13] != o[7] or
                tuple(out[6:10]) != tuple(out[10:14]) or out[9] != o[8] or out[7] % 8 or out[8] % 4):
            return False
        return all(np.all(self.words[int(t[4]):int(t[4]) + int(t[5])] != NONE) for t in (x, out))

    def convolution_order(self, lead_pointwise=False):
        """Bring independent W8A16 convolutions together before assigning scratch."""
        lookahead = 15 if lead_pointwise else 12
        simple = {K[name] for name in ("COPY", "FORMAT", "INPUT_PAD_U16", "OUTPUT_U16",
                                      "RESIZE_NEAREST", "LINCLIP_U16", "S2D", "CONV_U16")}

        def footprint(o):
            kind, x, y, z, out = map(int, o[:5])
            if kind == K["FILL"]:
                start, count = map(int, o[5:7])
                return set(), set(map(int, self.words[start:start + count] // BLOCK))
            if kind not in simple:
                return None
            if any(tid != NONE and self.tensors[tid][0] not in (0, 1) for tid in (x, y, z, out)):
                return None
            reads = {int(block) for tid in (x, y, z) if tid != NONE for block in self.blocks(tid)[0]}
            writes = set() if out == NONE else set(map(int, self.blocks(out)[0]))
            return reads, writes

        # These footprints describe persistent data. Staging addresses are
        # assigned after reordering, with liveness recomputed for the new order.
        regions = [footprint(o) for o in self.ops]

        def independent(a, b):
            if regions[a] is None or regions[b] is None:
                return False
            ar, aw = regions[a]
            br, bw = regions[b]
            return not (aw & (br | bw) or bw & ar)

        def conv(index):
            o = self.ops[index]
            return o[0] == K["CONV_U16"] and o[5] == 3

        order = list(range(self.nops))
        i = 0
        while i + 1 < self.nops:
            if not (conv(order[i]) or (lead_pointwise and self.direct_pointwise(order[i]))):
                i += 1
                continue
            count = 1
            while count < 4 and i + count < self.nops:
                at = i + count
                for candidate in range(at, min(at + lookahead, self.nops)):
                    member = order[candidate]
                    if conv(member) and all(independent(member, k) for k in order[i:candidate]):
                        break
                else:
                    break
                order.insert(at, order.pop(candidate))
                count += 1
            i += count
        return order

    def clear_staging(self):
        """Drop earlier staging assignments before computing liveness."""
        for i in range(self.nops):
            kind = int(self.ops[i][0])
            if kind in STAGE:
                at = 5 + STAGE[kind][0]
                self.ops[i][at] = self.ops[i][at + 1] = 0

    def assign(self, overlap_convolutions=False, lead_pointwise=False):
        self.clear_staging()
        free = self.free_before()
        words = list(self.words)
        report = []
        for i in range(self.nops):
            n, per_tile = self.need(i)
            if not n:
                continue
            idx = np.flatnonzero(free[i])
            if int(self.ops[i][0]) in (K["ADD_U8"], K["MUL_U8"]):
                # The pair memo is one contiguous region (the DSP gathers from it): first run of n free blocks.
                run = np.convolve(free[i].astype(np.int64), np.ones(n, np.int64), "valid")
                start = np.flatnonzero(run == n)
                idx = np.arange(start[0], start[0] + n) if len(start) else np.zeros(0, np.int64)
            # Fewer blocks than the whole operation needs: the DSP stages a few output tiles at a time.
            n = n if len(idx) >= n else len(idx) // per_tile * per_tile
            report.append((i, n, per_tile, len(idx)))
            at = 5 + STAGE[int(self.ops[i][0])][0]
            self.ops[i][at] = len(words) if n else 0
            self.ops[i][at + 1] = n
            words.extend(int(b) * BLOCK for b in idx[:n])
        self.words = np.array(words, np.uint32)
        if overlap_convolutions:
            self.place_convolution_groups(free, lead_pointwise)
        return report

    def place_convolution_groups(self, free, lead_pointwise=False):
        """Keep the staging ranges of adjacent independent W8A16 convolutions disjoint."""
        def region(i, first=False):
            o = self.ops[i]
            pointwise = first and lead_pointwise and self.direct_pointwise(i)
            if o[0] != K["CONV_U16"] or (o[5] != 3 and not pointwise):
                return None
            needed, _ = self.need(i)
            start, count = map(int, o[10:12])
            if not needed or count < needed:
                return None
            reads = {int(block) for tensor in o[1:4] for block in self.blocks(tensor)[0]}
            writes = set(map(int, self.blocks(o[4])[0]))
            if pointwise and reads & writes:
                return None
            return reads, writes, start, 0 if pointwise else count

        i = 0
        while i + 1 < self.nops:
            first = region(i, first=True)
            if first is None:
                i += 1
                continue
            reads, writes, start, count = first
            ranges = [(start, count)]
            available = free[i]
            needed = count
            for j in range(i + 1, min(i + 4, self.nops)):
                member = region(j)
                if member is None:
                    break
                r, w, start, count = member
                if writes & (r | w) or w & reads:
                    break
                common = available & free[j]
                if np.count_nonzero(common) < needed + count:
                    break
                available = common
                reads |= r
                writes |= w
                ranges.append((start, count))
                needed += count
            if len(ranges) > 1:
                offsets = np.flatnonzero(available)[:needed] * BLOCK
                cursor = 0
                for start, count in ranges:
                    self.words[start:start + count] = offsets[cursor:cursor + count]
                    cursor += count
            i += len(ranges)

    def mark_welford(self, constants):
        """Set p[0] = 1 on WELFORD_PARTIAL operations whose weights are exactly 1 / (i + 1)."""
        last = {}  # VTCM offset -> (constant offset, bytes) of the latest COPY
        marked = total = 0
        for i in range(self.nops):
            o = self.ops[i]
            kind = int(o[0])
            if kind == K["COPY"]:
                t = self.tensors[int(o[4])]
                if t[0] == 1:
                    last[int(t[2])] = (int(o[5]), int(o[6]))
            elif kind == K["WELFORD_PARTIAL"]:
                total += 1
                x, y = self.tensors[int(o[1])], self.tensors[int(o[2])]
                count, lanes = int(x[7]) * int(x[8]), int(y[9])
                src = last.get(int(y[2])) if y[0] == 1 else None
                o[5] = 0
                if not src or src[1] < count * lanes * 4:
                    continue
                w = np.frombuffer(constants, np.float32, count * lanes, src[0]).reshape(count, lanes)
                want = (np.float32(1) / np.arange(1, count + 1, dtype=np.float32))[:, None]
                if np.array_equal(w, np.broadcast_to(want, w.shape)):
                    o[5] = 1
                    marked += 1
        return marked, total

    def serialize(self):
        h = np.frombuffer(bytes(self.image[:128]), np.uint32).copy()
        io_bytes = (int(h[6]) + int(h[7])) * 32
        tensors = bytes(self.image[self.toff:self.toff + self.nt * 80])
        io = bytes(self.image[self.iooff:self.iooff + io_bytes])
        parts, at = [], 128
        offs = []
        for blob in (tensors, self.ops.tobytes(), self.words.tobytes(), io):
            offs.append(at)
            parts.append(blob)
            at += len(blob)
        h[5] = len(self.words)
        h[8], h[9], h[10], h[11] = offs
        h[2] = at
        return h.tobytes() + b"".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("constants", nargs="?")
    parser.add_argument("--overlap-convolutions", action="store_true",
                        help="reserve disjoint staging for independent W8A16 3x3 convolutions")
    parser.add_argument("--schedule-convolutions", action="store_true",
                        help="group nearby independent W8A16 3x3 convolutions and reserve disjoint staging")
    parser.add_argument("--lead-pointwise", action="store_true",
                        help="lead a convolution overlap group with an independent direct W8A16 1x1")
    args = parser.parse_args()
    src, dst = args.src, args.dst
    p = Program(open(src, "rb").read())
    p.clear_staging()
    if args.schedule_convolutions or args.lead_pointwise:
        p.ops = p.ops[p.convolution_order(args.lead_pointwise)].copy()
    report = p.assign(overlap_convolutions=args.overlap_convolutions or args.schedule_convolutions or args.lead_pointwise,
                      lead_pointwise=args.lead_pointwise)
    none = [r for r in report if not r[1]]
    print(f"{len(report)} staged convolutions, {len(none)} without staging blocks; "
          f"fewest output tiles per pass {min((r[1] // r[2] for r in report), default=0)}")
    for r in none[:20]:
        print(f"  op {r[0]}: needs {r[2]} per output tile, free {r[3]}")
    if args.constants:
        marked, total = p.mark_welford(open(args.constants, "rb").read())
        print(f"{marked} of {total} Welford partials use reciprocal counts")
    open(dst, "wb").write(p.serialize())


if __name__ == "__main__":
    main()
