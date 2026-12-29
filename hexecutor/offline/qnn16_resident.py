#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repack an already validated integer hand Q16P v2 for warm weight reuse.

The initial full VTCM fill prevents the engine from keeping any COPY resident.
Reserve a disjoint tail for large weights, compact the remaining block lifetimes
below it, then rebuild the fill and staging lists. The .q16c stays unchanged.
"""
import argparse
from copy import copy
from pathlib import Path

import numpy as np

from qnn16_scratch import BLOCK, K, NONE, STAGE, VTCM, Program

LIMIT = VTCM // BLOCK - 1  # last block is the HMX completion tile
PAGE = (4 << 20) // BLOCK
CONVS = {K["CONV_U8"], K["CONV_U16"]}
LISTS = {K["FILL"], K["ZAP"]}
# Other operators may have word-table references or accesses we cannot relocate.
SUPPORTED = CONVS | LISTS | {K[name] for name in (
    "COPY", "S2D", "FORMAT", "RESIZE_NEAREST", "INPUT_PAD_U16", "OUTPUT_U16",
    "INPUT_U8", "OUTPUT_U8", "FORMAT_U8", "S2D_U8", "RESIZE_NEAREST_U8",
    "LINCLIP_U8", "ADD_U8", "MUL_U8")}


def without_weights(p, tids):
    """Exclude just the given COPY destinations and their reads from liveness."""
    view = copy(p)
    view.tensors = p.tensors.copy()
    view.tensors[list(tids), 0] = 2  # outside VTCM for Program.blocks/accesses
    return view


def weight_tail(p, budget):
    copies, last, writes = {}, {}, []
    for i, op in enumerate(p.ops):
        kind, x, y, z, out, at, n = map(int, op[:7])
        if kind in LISTS:
            writes.append(set(p.words[at:at + n] // BLOCK))
        else:
            writes.append(set() if out == NONE else set(p.blocks(out)[0]))
        if kind == K["COPY"] and p.tensors[out, 0] == 1:
            if out in copies or p.tensors[out, 1] != 2:
                raise ValueError("expected a single COPY per raw weight")
            copies[out] = i
        if kind in CONVS:
            for tid in (y, z):
                if tid not in copies:
                    raise ValueError("weight read without a preceding COPY")
                last[tid] = i

    for kind, x, y, z, out in p.ops[:, :5]:
        if (x in copies or (kind not in CONVS and (y in copies or z in copies))
                or (kind != K["COPY"] and out in copies)):
            raise ValueError("unexpected weight access")

    # Only whole, immutable COPYs can be moved. Also reject any value observed
    # through another view before the next complete overwrite of its blocks.
    candidates = {}
    for tid, i in copies.items():
        size = int(p.ops[i, 6])
        if (tid in last and size == p.tensors[tid, 3] and size >= 2 * BLOCK
                and not (size % BLOCK or p.tensors[tid, 2] % BLOCK)
                and all(writes[i].isdisjoint(w) for w in writes[i+1:last[tid]+1])):
            candidates[tid] = size // BLOCK
    view = without_weights(p, candidates)
    live = set()
    for i in reversed(range(1, p.nops)):
        out = int(p.ops[i, 4])
        if out in candidates:
            if live & writes[i]:
                del candidates[out]
            live.difference_update(writes[i])
        keep, kill = view.accesses(i)
        live.difference_update(kill)
        live.update(keep)

    pins, top = {}, LIMIT
    for tid in sorted(candidates, key=candidates.get, reverse=True):
        n = candidates[tid]
        if n <= budget:
            budget -= n
            top -= n
            pins[tid] = top
    if not pins:
        raise ValueError("no eligible weight copies fit the budget")
    return pins, top


def compact(p, top):
    # One bit per op (except the initial fill). Blocks may share a destination
    # iff they are never in use at the same op, including partial writes.
    busy = [int.from_bytes(bits, "little")
            for bits in np.packbits(~np.array(p.free_before()[1:]).T, axis=1)]
    joined = set()
    for tid, tensor in enumerate(p.tensors):
        if tensor[0] == 1:
            joined.update(p.blocks(tid)[0][1:])
    # Keep the contiguous spans used by the W8A16 nearest-neighbor HVX path.
    resize = p.ops[p.ops[:, 0] == K["RESIZE_NEAREST"]]
    for op in resize:
        for tid in (op[1], op[4]):
            blocks = set(p.blocks(tid)[0])
            joined.update(b for b in blocks if b - 1 in blocks)
    groups = []
    for b in range(LIMIT):
        if b in joined:
            groups[-1].append(b)
        else:
            groups.append([b])

    def priority(group):
        if len(resize):
            mask = 0
            for b in group:
                mask |= busy[b]
            return -mask.bit_count(), -len(group)
        return -len(group), -max(busy[b].bit_count() for b in group)

    used = [0] * top
    mapping = [0] * LIMIT
    for group in sorted(groups, key=priority):
        for start in range(top + 1 - len(group)):
            if start < PAGE < start + len(group):
                continue
            if len(group) == 1:
                if used[start] & busy[group[0]]:
                    continue
            elif any(used[start+j] & busy[b] for j, b in enumerate(group)):
                continue
            for j, b in enumerate(group):
                used[start+j] |= busy[b]
                mapping[b] = start + j
            break
        else:
            raise ValueError("activation layout does not fit, reduce the weight budget")
    return mapping


def rewrite(p, pins, top, mapping):
    words = []

    def relocate(at, count):
        first = len(words)
        for offset in p.words[int(at):int(at) + int(count)]:
            if offset == NONE:
                words.append(NONE)
            elif offset % BLOCK or offset >= LIMIT * BLOCK:
                raise ValueError("invalid block offset")
            else:
                words.append(mapping[int(offset) // BLOCK] * BLOCK)
        return first

    p.tensors = p.tensors.copy()
    for tid, row in enumerate(p.tensors):
        if tid in pins:
            row[2] = pins[tid] * BLOCK
        elif row[0] == 1:
            b, offset = divmod(int(row[2]), BLOCK)
            row[2] = mapping[b] * BLOCK + offset
        elif row[0] == 0:
            row[4] = relocate(row[4], row[5])
    p.image[p.toff:p.toff + p.tensors.nbytes] = p.tensors.tobytes()
    p.ops[0, 5:7] = len(words), top
    words.extend(b * BLOCK for b in range(top))
    for op in p.ops[1:]:
        if op[0] in LISTS:
            op[5] = relocate(op[5], op[6])
    p.words = np.asarray(words, dtype=np.uint32)

    free = p.free_before()
    slack = top - max(mapping) - 1
    for i, op in enumerate(p.ops):
        n, _ = p.need(i)
        if not n:
            continue
        available = free[i][:top]
        indices = np.flatnonzero(available)
        if len(indices) < n:
            raise ValueError(f"op {i} lacks staging space, reduce the weight budget")
        if op[0] in (K["ADD_U8"], K["MUL_U8"]) or n <= slack:
            # The A8 memo requires one contiguous span. Prefer the unused tail.
            starts = np.flatnonzero(np.convolve(available, np.ones(n, np.int32), "valid") == n)
            if not len(starts):
                raise ValueError(f"op {i} lacks contiguous memo space")
            indices = np.arange(starts[-1], starts[-1] + n)
        slot = 5 + STAGE[op[0]][0]
        op[slot:slot+2] = len(words), n
        words.extend(indices[:n] * BLOCK)
    p.words = np.asarray(words, dtype=np.uint32)
    return p.serialize()


def repack(image, budget_blocks=1362):
    if not 0 < budget_blocks <= LIMIT - PAGE:
        raise ValueError("weight budget must fit in the upper VTCM page")
    p = Program(image)
    header = np.frombuffer(image, np.uint32, 16)
    if header[1] != 2 or header[15] != VTCM or not p.nops or set(p.ops[:, 0]) - SUPPORTED:
        raise ValueError("expected a supported Q16P v2 integer hand program")
    kind, at, count = map(int, p.ops[0, [0, 5, 6]])
    if (kind != K["FILL"] or count != LIMIT or
            not np.array_equal(p.words[at:at+count], np.arange(LIMIT) * BLOCK)):
        raise ValueError("expected a full initial VTCM fill")
    p.clear_staging()
    pins, top = weight_tail(p, budget_blocks)
    mapping = compact(without_weights(p, pins), top)
    return rewrite(p, pins, top, mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--budget-blocks", type=int, default=1362, help="maximum 2 KiB weight blocks")
    args = parser.parse_args()
    try:
        result = repack(args.src.read_bytes(), args.budget_blocks)
        with args.dst.open("xb") as f:
            f.write(result)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
