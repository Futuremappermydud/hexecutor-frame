# SPDX-License-Identifier: LGPL-3.0-or-later
"""Q16P lowering for the a16 integer path (see hexecutor/native/qnn_a16/a16.h).

lower(L, node) is called by qnn16_program.Lowering.lower_node before the core
handlers. Return True after emitting the node's ops with L.op(...), or False to
leave the node to the core. Offline development only.
"""

# Core pointwise kernels in SHARP shapes stay with the core (see qnn16_program.py).
_SHARP_K = (1024, 4096)
_SHARP_CO = (64, 256)

_CONV = {
    "ConvLayer_s1.opt@CH*2.Xwb.Fi.t.fi": (3, 1),
    "ConvLayer_s2.opt@CH*2.Xwb.Fi.t.fi": (3, 2),
    "ConvLayer_s1.opt@CH*2.Xpb.Fi.t.fi": (1, 1),
    "ConvLayer_s1.opt@CH*2.Xsb.Fi.t.fi": (1, 1),
}
_MUL = ("mul_op_crt@CH*3.fi", "mul_op_flat^010@FH*3.fi")
_S2D = "ConvLayer_SpaceToDepth_stride2.tcm@CH*2.s4.t"
_FORMAT = "ConvLayer.opt.activations_to_vtcm_dma@CH.cH."
_INPUT_PAD = "*InputSlicePad@FH.s4*3.t.s4*3."


def _dims(L, tid):
    return L.T[tid]["shape"]["dimensions"]


def _quant(L, tid):
    return L.T[tid].get("quantization")


def _conv(L, node, name, kernel, stride):
    ins, outs = node["inputs"], node["outputs"]
    if len(ins) != 5 or len(outs) != 1:
        raise ValueError(f"{name}: expected 5 inputs and 1 output, got {len(ins)}/{len(outs)}")
    x, w, fi, out = L.T[ins[0]], L.T[ins[1]], L.T[ins[2]], L.T[outs[0]]
    if x["class_name"] != "CH" or x["dtype"] != "uint16" or not _quant(L, ins[0]):
        raise ValueError(f"{name}: input must be a quantized U16 CH tensor")
    if out["class_name"] != "CH" or out["dtype"] != "uint16" or not _quant(L, outs[0]):
        raise ValueError(f"{name}: output must be a quantized U16 CH tensor")
    if not w["class_name"].startswith("X") or w["dtype"] != "int8":
        raise ValueError(f"{name}: weights must be an int8 X tensor")
    if (_quant(L, ins[1]) or {}).get("zero_point") != 0:
        raise ValueError(f"{name}: weights must have zero point 0")
    if fi["class_name"] != "Fi" or fi["dtype"] != "int32":
        raise ValueError(f"{name}: Fi must be an int32 Fi tensor")
    ci = w["shape"]["max_dimensions"][2]
    co = -(-w["shape"]["max_dimensions"][3] // 32) * 32
    if ci % 32:
        raise ValueError(f"{name}: input channels {ci} are not a multiple of 32")
    out_zp = _quant(L, outs[0])["zero_point"]
    L.op("CONV_U16", L.tensor(ins[0]), L.tensor(ins[1]), L.tensor(ins[2]), L.tensor(outs[0]),
         p=(kernel, stride, ci, co, out_zp))
    return True


def _mul(L, node, name):
    ins, outs = node["inputs"], node["outputs"]
    if len(ins) != 3 or len(outs) != 1:
        raise ValueError(f"{name}: expected 3 inputs and 1 output")
    if ins[2] not in L.dumps:
        return False
    fi = L.const_values(ins[2], "I")
    qx, qy = _quant(L, ins[0]), _quant(L, ins[1])
    if len(fi) != 6 or fi[0] != 0x302 or fi[1] != 0 or qx is None or qy is None:
        return False
    if fi[3] != (qx["zero_point"] | (qy["zero_point"] << 16)):
        return False
    tensors = (ins[0], ins[1], outs[0])
    if any(L.T[t]["dtype"] != "uint16" for t in tensors):
        return False
    if len({tuple(_dims(L, t)) for t in tensors}) != 1:
        return False
    L.op("MUL_EW_U16", L.tensor(ins[0]), L.tensor(ins[1]), out=L.tensor(outs[0]),
         p=(fi[2], fi[3] & 0xFFFF, fi[3] >> 16, fi[4], fi[5]))
    return True


def _input_pad(L, node, name):
    ins, outs = node["inputs"], node["outputs"]
    if len(ins) < 4 or len(outs) != 1:
        raise ValueError(f"{name}: unexpected operands")
    if L.T[outs[0]]["dtype"] != "uint16":
        return False
    pad, start = L.s4(node, 0), L.s4(node, 1)
    slot = L.s4(node, 4)[-1]
    origin = (start[1] - pad[1], start[2] - pad[2], start[0] - pad[0])
    L.check_io_slot("inputs", slot, L.s4(node, -1))
    scale_bits, zp = L.io_quantization("inputs", slot, outs[0])
    if L.T[ins[3]].get("scalar") != zp:
        raise ValueError(f"{name}: pad value does not match the input zero point {zp}")
    out_index = L.tensor(outs[0])
    if L.tensor_rows[out_index][0] != 1:
        raise ValueError(f"{name}: INPUT_PAD_U16 output must be direct")
    L.op("INPUT_PAD_U16", out=out_index, p=(slot, origin[0], origin[1], origin[2], scale_bits, zp))
    return True


def lower(L, node):
    name = node["type_name"]
    ins, outs = node["inputs"], node["outputs"]

    if name in _CONV:
        kernel, stride = _CONV[name]
        if name.startswith("ConvLayer_s1.opt@CH*2.Xpb.") and L.T[ins[3]].get("scalar") != 0:
            return False
        if name.startswith("ConvLayer_s1.opt@CH*2.Xsb.") and L.T[ins[3]].get("scalar") != 8:
            return False
        if name.startswith("ConvLayer_s1.opt@CH*2.Xsb.") and len(ins) == 5:
            xd, od = _dims(L, ins[0]), _dims(L, outs[0])
            if len(xd) == 4 and xd[:3] == [1, 8, 76] and xd[3] in _SHARP_K and od[3] in _SHARP_CO:
                return False
        return _conv(L, node, name, kernel, stride)

    if name in _MUL:
        return _mul(L, node, name)

    if name.startswith(_INPUT_PAD):
        return _input_pad(L, node, name)

    if name.startswith(_FORMAT):
        if L.T[ins[0]]["dtype"] != "uint16":
            return False
        L.op("FORMAT", L.tensor(ins[0]), out=L.tensor(outs[0]))
        return True

    if name.startswith(_S2D):
        if L.T[ins[0]]["dtype"] != "uint16":
            return False
        if (_quant(L, ins[0]) or {}).get("zero_point") != 0:
            raise ValueError(f"{name}: U16 space-to-depth requires input zero point 0")
        L.op("S2D", L.tensor(ins[0]), out=L.tensor(outs[0]))
        return True

    return False


def scratch(L, op, kind):
    """Mirror of q16_a16_scratch (hexecutor/native/qnn_a16/a16_program.c), or None."""
    if kind != "CONV_U16":
        return None
    rows = L.tensor_rows
    x, out, p = op[1], op[4], op[5:]
    a = lambda n: (n + 127) & ~127
    taps = 1 if p[0] == 1 else 9
    ci, n = p[2], rows[out][9]
    cx = 4 * ci if p[1] == 2 else ci
    return a(rows[x][7] * rows[x][8] * cx * 2) + a(n * taps * ci) + a(n * 3 * 8)
