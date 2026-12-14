# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mark Q16P float outputs as raw FP16 (Q16_IO_RAW_F16): CAST_F32 -> OUTPUT pairs become one OUTPUT of the FP16
tensor, which the engine streams out as binary16 (half the exchange bytes, no cast on the DSP).

    python q16_f16_outputs.py IN.q16p OUT.q16p

An output qualifies when every op that writes it is a Q16_OUTPUT whose source is the result of a Q16_CAST_F32
from an FP16 tensor, that result read by nothing else. Each such OUTPUT takes the place of its CAST_F32 in the
op list (where the FP16 source is still live) and the cast is dropped; the old OUTPUT op is removed. The host
widens binary16 to float32, which is exactly what the cast did (FP16 -> FP32 is exact), so the values are bit
identical. The constant pool (.q16c) is unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

HEADER = struct.Struct("<16I")
IO = struct.Struct("<8I")  # dims b, h, w, c; offset, bytes, reserved[2]
OP = struct.Struct("<16I")  # kind, x, y, z, out, p[11]
TENSOR = struct.Struct("<20I")  # direct, dtype, offset, bytes, block_first, block_count, dims, full, padding, reserved[2]
RAW_F16 = 2
F16 = 0


def op_kinds() -> dict[str, int]:
    src = (Path(__file__).resolve().parents[1] / "native/qnn16/program.h").read_text()
    body = src[src.index("enum {\n    Q16_COPY = 1"):]
    names = re.findall(r"\n    (Q16_[A-Z0-9_]+)", body[:body.index("Q16_KIND_END")])
    return {n: i + 1 for i, n in enumerate(names)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    image = a.src.read_bytes()
    h = list(HEADER.unpack_from(image, 0))
    n_bytes, n_tensors, n_ops, n_words, n_in, n_out = h[2], h[3], h[4], h[5], h[6], h[7]
    t_off, op_off, w_off, io_off = h[8], h[9], h[10], h[11]
    assert n_bytes == len(image), "header bytes != image size"
    k = op_kinds()
    CAST, OUT = k["Q16_CAST_F32"], k["Q16_OUTPUT"]
    out_kinds = {k["Q16_OUTPUT"], k["Q16_OUTPUT_U16"], k.get("Q16_OUTPUT_U8", -1)}
    ops = [list(OP.unpack_from(image, op_off + i * OP.size)) for i in range(n_ops)]
    dtype = [TENSOR.unpack_from(image, t_off + i * TENSOR.size)[1] for i in range(n_tensors)]
    writer: dict[int, list[int]] = defaultdict(list)
    readers: dict[int, list[int]] = defaultdict(list)
    for i, o in enumerate(ops):
        writer[o[4]].append(i)
        for t in (o[1], o[2], o[3]):
            readers[t].append(i)
    # Any op may read tensors through the word table too (CONCAT lists); treat such tensors as shared.
    concat_kinds = {v for n, v in k.items() if n.startswith("Q16_CONCAT")}
    words = struct.unpack_from(f"<{n_words}I", image, w_off)
    for i, o in enumerate(ops):
        if o[0] in concat_kinds:
            for t in words[o[6]:o[6] + o[7]]:
                readers[t].append(i)
    plan: dict[int, int] = {}  # output op index -> cast op index
    slot_ops: dict[int, list[int]] = defaultdict(list)
    for i, o in enumerate(ops):
        if o[0] in out_kinds:
            slot_ops[o[5]].append(i)
        if o[0] != OUT:
            continue
        w = writer.get(o[1], [])
        if len(w) != 1 or ops[w[0]][0] != CAST or set(readers[o[1]]) != {i}:
            continue
        if dtype[ops[w[0]][1]] != F16 or w[0] > i:
            continue
        plan[i] = w[0]
    slots = sorted(s for s, idx in slot_ops.items() if all(i in plan for i in idx))
    if not slots:
        raise SystemExit("no output qualifies")
    moved = {plan[i]: i for s in slots for i in slot_ops[s]}  # cast index -> output index
    drop = set(moved.values())
    new_ops = []
    for i, o in enumerate(ops):
        if i in drop:
            continue
        if i in moved:
            out = list(ops[moved[i]])
            out[1] = o[1]  # the cast's FP16 source
            new_ops.append(out)
        else:
            new_ops.append(o)
    removed = n_ops - len(new_ops)
    ios = [list(IO.unpack_from(image, io_off + i * IO.size)) for i in range(n_in + n_out)]
    record = {}
    for s in slots:
        io = ios[n_in + s]
        b, hh, w, c, offset, nbytes, r0, r1 = io
        if r0 or r1 or nbytes != b * hh * w * c * 4:
            raise SystemExit(f"output {s} is already raw or malformed")
        ios[n_in + s] = [b, hh, w, c, offset, nbytes // 2, RAW_F16, 0]
        record[str(s)] = {"dims": [b, hh, w, c], "ops": len(slot_ops[s])}
    shift = removed * OP.size
    h[4] = len(new_ops)
    h[10] = w_off - shift
    h[11] = io_off - shift
    h[2] = n_bytes - shift
    out = bytearray(image[:op_off])
    HEADER.pack_into(out, 0, *h)
    for o in new_ops:
        out += OP.pack(*o)
    out += image[w_off:io_off]
    for io in ios:
        out += IO.pack(*io)
    assert len(out) == h[2]
    a.dst.write_bytes(bytes(out))
    side = a.src.with_suffix("").with_suffix(".q16.json")
    if side.exists():
        meta = json.loads(side.read_text())
        meta["raw_f16_outputs"] = record
        a.dst.with_suffix("").with_suffix(".q16.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"raw_f16_outputs": record, "ops_removed": removed}))


if __name__ == "__main__":
    main()
