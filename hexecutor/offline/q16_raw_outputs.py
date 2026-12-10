# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mark Q16P outputs as raw U16 (Q16_IO_RAW_U16): the engine then writes their U16 codes instead of float32.

    python q16_raw_outputs.py IN.q16p OUT.q16p [--outputs 0,1,2,3]

Only outputs that every writer reaches through OUTPUT_U16 with one encoding qualify (the default is all of them;
naming an output that does not qualify is an error). Each marked output takes half the exchange bytes; its offset
is unchanged. The host reads the encoding from the ops (hexecutor TensorSpec scale / zero_point) and dequantizes
with (code - zero_point) * scale, bit for bit what the engine computes. The constant pool (.q16c) is unchanged.
A JSON sidecar OUT.q16.json next to the output records the encodings when IN.q16.json exists.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

HEADER = struct.Struct("<16I")
IO = struct.Struct("<8I")  # dims b, h, w, c; offset, bytes, reserved[2]
OP = struct.Struct("<16I")  # kind, x, y, z, out, p[11]
RAW_U16 = 1


def op_kinds() -> dict[str, int]:
    src = (Path(__file__).resolve().parents[1] / "native/qnn16/program.h").read_text()
    body = src[src.index("enum {\n    Q16_COPY = 1"):]
    names = re.findall(r"\n    (Q16_[A-Z0-9_]+)", body[:body.index("Q16_A16_END")])
    return {n: i + 1 for i, n in enumerate(names)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--outputs", help="comma-separated output slots (default: every qualifying output)")
    a = ap.parse_args()
    image = bytearray(a.src.read_bytes())
    h = HEADER.unpack_from(image, 0)
    ops, n_in, n_out, op_off, io_off = h[4], h[6], h[7], h[9], h[11]
    kinds = op_kinds()
    out_u16, out_other = kinds["Q16_OUTPUT_U16"], {kinds["Q16_OUTPUT"]}
    enc: dict[int, set] = {}
    other: set[int] = set()
    for i in range(ops):
        o = OP.unpack_from(image, op_off + i * OP.size)
        if o[0] == out_u16:
            enc.setdefault(o[5], set()).add((o[9], o[10]))
        elif o[0] in out_other:
            other.add(o[5])
    qualifying = [s for s in range(n_out) if s in enc and s not in other and len(enc[s]) == 1]
    wanted = [int(x) for x in a.outputs.split(",")] if a.outputs else qualifying
    bad = [s for s in wanted if s not in qualifying]
    if bad:
        raise SystemExit(f"outputs {bad} are not written only by OUTPUT_U16 with one encoding")
    record = {}
    for s in wanted:
        off = io_off + (n_in + s) * IO.size
        b, hh, w, c, offset, nbytes, r0, r1 = IO.unpack_from(image, off)
        if r0 or r1 or nbytes != b * hh * w * c * 4:
            raise SystemExit(f"output {s} is already raw or malformed")
        IO.pack_into(image, off, b, hh, w, c, offset, nbytes // 2, RAW_U16, 0)
        (scale_bits, zero), = enc[s]
        record[str(s)] = {"scale": struct.unpack("<f", struct.pack("<I", scale_bits))[0], "zero_point": zero,
                          "dims": [b, hh, w, c]}
    a.dst.write_bytes(bytes(image))
    side = a.src.with_suffix("").with_suffix(".q16.json")
    if side.exists():
        meta = json.loads(side.read_text())
        meta["raw_u16_outputs"] = record
        a.dst.with_suffix("").with_suffix(".q16.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"raw_u16_outputs": record}))


if __name__ == "__main__":
    main()
