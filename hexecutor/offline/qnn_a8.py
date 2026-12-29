# SPDX-License-Identifier: LGPL-3.0-or-later
"""Q16P lowering for the a8 integer path (see hexecutor/native/qnn_a8/a8.h).

lower(L, node) is called by qnn16_program.Lowering.lower_node before the core
handlers. Return True after emitting the node's ops with L.op(...), or False to
leave the node to the core. Offline development only.
"""

import struct

BLOCK = 2048
COMPLETION = (8 << 20) - BLOCK
KMAP_S2 = (1, 4, 0, 7, 8, 6, 3, 5, 2)

CONV_NODES = {
    # name: (kernel, stride, required scalar or None)
    "ConvLayer_s1.opt@CB*2.Xwb.Fi.t.fi": (3, 1, None),
    "ConvLayer_s2.opt@CB*2.Xwb.Fi.t.fi": (3, 2, None),
    "ConvLayer_s1.opt@CB*2.Xpb.Fi.t.fi": (1, 1, 0),
    "ConvLayer_s1.opt@CB*2.Xsb.Fi.t.fi": (1, 1, 8),
}
FORMAT_PREFIXES = (
    "ForceFormat_Crouton_f2c@", "ForceFormat_Crouton@", "ForceFormat_Flat_c2f@",
    "ConvLayer.opt.activations_to_vtcm_dma@",
)


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _positive(bits):
    return 0x00800000 <= bits < 0x7F800000


def _u8(L, tid):
    return L.T[tid].get("dtype") == "uint8"


def _quant(L, tid):
    quant = L.T[tid].get("quantization")
    if not quant:
        raise ValueError(f"W8A8 tensor {tid} has no quantization")
    return quant


def _scale_zero(quant, what):
    scale, zero = _bits(quant["scale"]), quant["zero_point"]
    if not _positive(scale) or not 0 <= zero <= 255:
        raise ValueError(f"invalid W8A8 encoding for {what}")
    return scale, zero


def _io_quantization(L, kind, slot, tid):
    """Scale bits and zero point of a graph port; the port and tile must agree."""
    port = L.T[L.graph["graph_" + kind][slot]]
    quant = port.get("quantization")
    if not quant or L.T[tid].get("quantization") != quant:
        raise ValueError(f"W8A8 {kind} slot {slot} and tensor {tid} encodings differ")
    return _scale_zero(quant, f"{kind} slot {slot}")


def _axis(L, node, ins, outs):
    """Concat axis, as in the core Concat handler."""
    T = L.T
    if "scalar" in T[ins[0]]:
        return T[ins[0]]["scalar"]
    shapes = [T[i]["shape"]["dimensions"] for i in ins[1:]]
    output_shape = T[outs[0]]["shape"]["dimensions"]
    axes = [a for a in range(4) if all(
        sum(s[d] for s in shapes) == output_shape[d] if d == a else
        all(s[d] == output_shape[d] for s in shapes) for d in range(4))]
    if len(axes) != 1:
        raise ValueError(f"concat {node['sequence']}: axis ambiguous: {axes}")
    return axes[0]


def _block_zap(L, node):
    separator_false = node.get("zap_separator") is False
    fill = 0
    if separator_false:
        if not node.get("zap_mask"):
            raise ValueError(f"@BlockZap {node['sequence']}: zap_separator False without zap_mask")
        fill = node["zap_mask"][0] & 0xFF
    for table in node["zap_tables"]:
        code = table["code"]
        if code == 0x4C:
            column = 4
        elif code == 0x4E:
            column = 2
        else:
            raise ValueError(f"@BlockZap {node['sequence']}: unsupported W8A8 code {code:#x}")
        # Same copy pairs as the core handler: move each source block, then zap.
        for src, dst in zip(table.get("sources", ()), table["blocks"]):
            L.op("MOVE", L.vtcm_block(src), out=L.vtcm_block(dst))
        first = len(L.words)
        completion = getattr(L, "completion", COMPLETION)
        for b in table["blocks"]:
            if b % BLOCK or b + BLOCK > completion:
                raise ValueError("zap block outside VTCM")
            L.words.append(b)
        L.op("ZAP_U8", p=(first, len(table["blocks"]), column, fill))
    return True


def lower(L, node):
    name = node["type_name"]
    base = name.split("@")[0]
    T = L.T
    ins, outs = node["inputs"], node["outputs"]

    if name == "@BlockZap":
        separator_false = node.get("zap_separator") is False
        if not separator_false and not any(t["code"] == 0x4E for t in node["zap_tables"]):
            return False
        return _block_zap(L, node)

    if base in ("*InputSlicePad", "*InputSlice") and T[outs[0]].get("dtype") == "uint8":
        if base == "*InputSlicePad":
            pad, start = L.s4(node, 0), L.s4(node, 1)
            slot = L.s4(node, 4)[-1]
        else:
            pad, start = (0, 0, 0, 0), L.s4(node, 1)
            slot = L.s4(node, 3)[-1]
        scale, zp = _io_quantization(L, "inputs", slot, outs[0])
        if base == "*InputSlicePad" and T[ins[3]].get("scalar") != zp:
            raise ValueError(f"W8A8 input pad {node['sequence']} disagrees with the zero point")
        origin = (start[1] - pad[1], start[2] - pad[2], start[0] - pad[0])
        L.check_io_slot("inputs", slot, L.s4(node, -1))
        L.op("INPUT_U8", out=L.tensor(outs[0]), p=(slot, origin[0], origin[1], origin[2], scale, zp))
        return True

    if base == "*OutputSlice" and _u8(L, ins[0]):
        origin = L.s4(node, 2)
        slot = L.s4(node, -1)[-1]
        L.check_io_slot("outputs", slot, L.s4(node, 1))
        scale, zp = _io_quantization(L, "outputs", slot, ins[0])
        L.op("OUTPUT_U8", L.tensor(ins[0]), p=(slot, origin[1], origin[2], origin[0], scale, zp))
        return True

    if name.startswith(FORMAT_PREFIXES) and _u8(L, ins[0]):
        if _quant(L, ins[0]) != _quant(L, outs[0]):
            raise ValueError(f"W8A8 format {node['sequence']} requires matching quantization")
        L.op("FORMAT_U8", L.tensor(ins[0]), out=L.tensor(outs[0]))
        return True

    if base in ("Concat", "Concat_1h") and any(_u8(L, t) for t in ins[1:] + outs):
        operands = ins[1:] + outs
        if any(not _u8(L, t) for t in operands):
            raise ValueError(f"W8A8 concat {node['sequence']} mixes uint8 and other operands")
        quant = _quant(L, outs[0])
        if any(_quant(L, t) != quant for t in ins[1:]):
            raise ValueError(f"W8A8 concat {node['sequence']} requires matching encodings")
        axis = _axis(L, node, ins, outs)
        ids = [L.tensor(t) for t in ins[1:]]
        out = L.tensor(outs[0])
        first = len(L.words)
        L.words.extend(ids)
        L.op("CONCAT_U8", out=out, p=(axis, first, len(ids)))
        return True

    if base == "AlignedSlice" and _u8(L, ins[0]):
        L.op("SLICE_U8", L.tensor(ins[0]), out=L.tensor(outs[0]), p=(3, L.s4(node, 1)[3]))
        return True

    if base == "ConvLayer_SpaceToDepth_stride2.tcm" and _u8(L, ins[0]):
        _, zp = _scale_zero(_quant(L, ins[0]), f"S2D input {node['sequence']}")
        L.op("S2D_U8", L.tensor(ins[0]), out=L.tensor(outs[0]), p=(zp,))
        return True

    if base == "ResizeNear_slice.tcm_special" and _u8(L, ins[0]):
        dy, dx = [L.const_values(i, "i") for i in ins[1:3]]
        if len(dy) != 8 or len(dx) != 8 or dy[2] != -2147483648 or dx[2] != -2147483648:
            raise ValueError("unsupported nearest resize descriptor")
        L.op("RESIZE_NEAREST_U8", L.tensor(ins[0]), out=L.tensor(outs[0]), p=(dy[5], dx[5]))
        return True

    if name in CONV_NODES and _u8(L, ins[0]):
        kernel, stride, scalar = CONV_NODES[name]
        if scalar is not None and T[ins[3]].get("scalar") != scalar:
            raise ValueError(f"W8A8 conv {name} requires scalar {scalar}")
        weights, fi = T[ins[1]], T[ins[2]]
        if not _u8(L, ins[0]) or not _u8(L, outs[0]) or not weights["class_name"].startswith("X") \
                or weights.get("dtype") != "int8" or _quant(L, ins[1])["zero_point"] != 0 \
                or fi.get("class_name") != "Fi" or fi.get("dtype") != "int32":
            raise ValueError(f"W8A8 conv {name} requires uint8 activations, int8 zero-point-0 weights, int32 Fi")
        if not T[outs[0]]["class_name"].startswith("CB") or not T[ins[0]]["class_name"].startswith("CB"):
            raise ValueError(f"W8A8 conv {name} requires Crouton activations")
        wdims = weights["shape"]["max_dimensions"]
        ci = wdims[2]
        co = -(-wdims[3] // 32) * 32
        if ci % 32 or ci <= 0:
            raise ValueError(f"W8A8 conv {name}: packed input channels {ci} not a multiple of 32")
        _, out_zp = _scale_zero(_quant(L, outs[0]), f"conv output {node['sequence']}")
        L.op("CONV_U8", L.tensor(ins[0]), L.tensor(ins[1]), L.tensor(ins[2]), L.tensor(outs[0]),
             p=(kernel, stride, ci, co, out_zp))
        return True

    if name == "linearclip_simple_rq@CB*2.fi" and _u8(L, ins[0]):
        d = L.const_values(ins[1], "I")
        if len(d) != 13 or d[8] != 0xFF800000 or d[9] != 0x7F800000:
            raise ValueError(f"W8A8 linearclip {node['sequence']} is not the unbounded clamp")
        xq, oq = _quant(L, ins[0]), _quant(L, outs[0])
        sx, zx = _scale_zero(xq, "linearclip input")
        so, zo = _scale_zero(oq, "linearclip output")
        L.op("LINCLIP_U8", L.tensor(ins[0]), out=L.tensor(outs[0]), p=(sx, so, zx, zo))
        return True

    if name in ("Add.tcm@CB*3", "mul_op_crt@CB*3.fi") and _u8(L, ins[0]):
        if not _u8(L, ins[1]) or not _u8(L, outs[0]):
            raise ValueError(f"W8A8 {name} requires uint8 operands")
        if T[ins[0]]["shape"]["dimensions"] != T[ins[1]]["shape"]["dimensions"] or \
                T[ins[0]]["shape"]["dimensions"] != T[outs[0]]["shape"]["dimensions"]:
            raise ValueError(f"W8A8 {name} requires identical dims")
        sx, zx = _scale_zero(_quant(L, ins[0]), f"{name} input 0")
        sy, zy = _scale_zero(_quant(L, ins[1]), f"{name} input 1")
        so, zo = _scale_zero(_quant(L, outs[0]), f"{name} output")
        kind = "ADD_U8" if name.startswith("Add") else "MUL_U8"
        L.op(kind, L.tensor(ins[0]), L.tensor(ins[1]), out=L.tensor(outs[0]),
             p=(sx, sy, so, zx, zy, zo))
        return True

    return False


def scratch(L, op, kind):
    """Mirror of q16_a8_scratch (hexecutor/native/qnn_a8/a8_program.c), or None."""
    rows = L.tensor_rows
    a = lambda n: (n + 127) & ~127
    n = lambda t: rows[t][6] * rows[t][7] * rows[t][8] * rows[t][9]
    x, y, out, p = op[1], op[2], op[4], op[5:]
    if kind in ("FORMAT_U8", "SLICE_U8", "S2D_U8", "RESIZE_NEAREST_U8", "LINCLIP_U8"):
        return a(n(x))
    if kind in ("ADD_U8", "MUL_U8"):
        return a(n(x)) + a(n(y))
    if kind == "CONCAT_U8":
        return sum(a(n(t)) for t in L.words[p[1]:p[1] + p[2]])
    if kind == "CONV_U8":
        return a(n(x)) + a(rows[out][9] * (1 if p[0] == 1 else 9) * p[2])
    return None
