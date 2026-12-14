/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* W8A8 handlers (QUInt8 activations, symmetric per-channel int8 weights) for
 * Q16P programs lowered from QAIRT 2.50 V75 contexts. Kinds are
 * Q16_A8_FIRST..Q16_KIND_END-1 in qnn16/program.h; the core dispatches here
 * from its validation, scratch and exec defaults.
 *
 * Tensors of dtype Q16_U8 hold one byte per element. Crouton blocks are 2048
 * bytes: [8 rows][8 columns][32 channels], table order [b][h/8][w/8][c/32].
 * Use qnn16/qnn16_ext.h (q16x_ptr, q16x_get_u8, q16x_put_u8) for addressing.
 *
 * Semantics were fitted to QAIRT x86 simulator per-op traces of the
 * v9opt_v2 W8A8 trunk (2026-11-27). "Exact" means bit-identical on the traced
 * cases; "<=1" means within one code on the stated share of outputs.
 * Float formulas use float32 arithmetic in the order written, then
 * floorf(v + 0.5f) and a clamp to 0..255.
 *
 * Q16_INPUT_U8 (exact): out U8 direct [1,OH,OW,C]. Source is graph input slot
 *   p0 (float32 NHWC in the exchange area, io dims), batch p3. Element
 *   (oy,ox,c) reads source (p1+oy, p2+ox, c) (p1, p2 int32, may be negative);
 *   outside the source it is p5. Inside: clamp(floor(src/scale + p5 + 0.5))
 *   in double, scale = float32 bits p4; NaN gives p5.
 * Q16_OUTPUT_U8: x U8 (Crouton or direct) [1,H,W,C] -> graph output slot p0 at
 *   (batch p3, y p1, x p2): float (code - p5) * scale (float32 bits p4).
 * Q16_FORMAT_U8 (exact): x, out U8, same dims, any storage: copy logical elements.
 * Q16_CONCAT_U8 (exact): out U8; p0 axis (0 b, 1 h, 2 w, 3 c), operand tensor
 *   ids at words[p1 .. p1+p2-1], concatenated along the axis in order.
 * Q16_SLICE_U8 (exact): x, out U8; p0 axis, p1 start: out[i] = x[start + i]
 *   along the axis, other axes equal.
 * Q16_S2D_U8 (exact): x, out U8 Crouton; space-to-depth with the geometry of
 *   qnn16_s2d_f32 (qnn16/qnn16_f32.c): out(oy,ox, ((ch/32)*4+q)*32 + ch%32) =
 *   x(2*oy + (q>>1), 2*ox - (q&1), ch), q = 0..3; out-of-range taps are p0.
 * Q16_RESIZE_NEAREST_U8 (exact): x, out U8 Crouton; out(y,x) = x(p0 + y/2, p1 + x/2).
 * Q16_ZAP_U8 (exact): no tensors. Block offsets (VTCM, 2048-aligned) at
 *   words[p0 .. p0+p1-1]; in each block set columns p2..7 of all 8 rows and
 *   32 channels to the byte p3.
 * Q16_CONV_U8 (exact; 2026-11-28, fitted on a swept single-conv probe and the
 *   real stem conv, 0 mismatches): as Q16_CONV_U16 in qnn_a16/a16.h (same
 *   operands, parameters, geometry and weight tiles) except:
 *   x and out are U8 Crouton; acc = sum of (int64)u8 code * weight;
 *   Fi has 64 words per 32-output-channel group: f = z + n*64, j = co%32,
 *     w = f[j], e = (w>>10)&31, bias = (int32)f[32+j],
 *     M2 = 2*(1024 + (w&1023)) + (w>>31)   (bit 31 is the mantissa's half-LSB);
 *   q = (acc + bias) >> (20-e)   (arithmetic floor), then V75's midpoint rounding:
 *   out = clamp(((((2q + 1) * M2) + (1 << 15)) >> 16) + p4, 0, 255).
 * Q16_LINCLIP_U8 (exact): x, out U8 same dims. p0 input scale sx, p1 output
 *   scale so (float32 bits), p2 input zero point zx, p3 output zero point zo:
 *   v = ((float)(x - zx) * sx) / so + (float)zo.
 * Q16_ADD_U8 (<=1, <0.06%): x, y, out U8 same dims. p0 sx, p1 sy, p2 so (float32
 *   bits), p3 zx, p4 zy, p5 zo: v = ((float)(x-zx)*sx + (float)(y-zy)*sy) / so + (float)zo.
 * Q16_MUL_U8 (<=1, <0.07%): parameters as Q16_ADD_U8:
 *   v = (((float)(x-zx)*sx) * ((float)(y-zy)*sy)) / so + (float)zo.
 */
#ifndef HEXECUTOR_QNN_A8_H
#define HEXECUTOR_QNN_A8_H
#include "../qnn16/program.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Zero a stack job with scalar stores: the engine's memset uses HVX for 128 bytes and more, and
 * HVX stores to the stack followed by scalar accesses to the same lines stall (about 2k cycles
 * per op measured on the Frame). */
static inline void q16_a8_zero(void *p, uint32_t bytes) {
    volatile uint32_t *w = (volatile uint32_t *)p;
    for (uint32_t i = 0; i < bytes / 4u; i++)
        w[i] = 0;
}
typedef struct {
    uint32_t parameters[4];
    uint8_t scalar[256], packed[256];
} Q16A8Lut;
struct Q16A8LutCache {
    Q16A8Lut tables[8];
    uint32_t count, next;
};
/* Structural check for one op of kind Q16_A8_FIRST..Q16_KIND_END-1; 1 accepts. */
int q16_a8_op_ok(const Q16Program *, const Q16Op *);
/* Scratch bytes the op needs from `cursor` (128-byte aligned). */
uint32_t q16_a8_scratch(const Q16Program *, const Q16Op *);
/* Run the op; `cursor` is the op's scratch. Returns Q16_OK or Q16_OPERATOR. */
uint32_t q16_a8_exec(Q16Exec *, const Q16Op *, uint8_t *cursor);
/* ADD_U8/MUL_U8 p[6]/p[7]: VTCM blocks for a8_arith.c's pair memo, 65536 uint16 entries
 * (0: not computed, else 0x100 | code), 1024 per block (assigned by qnn16_scratch.py). */
#define Q16_A8_MEMO_BLOCKS 64u
/* Fast forms; each returns 1 when it ran the op, 0 to fall back to the portable handler.
 * The portable handler is the reference: results must be bit-identical. */
typedef struct {
    const uint32_t *records;
    uint8_t *const *temp;
    const uint32_t *stage_sources; /* optional source addresses, row-major strips */
} Q16A8SlidePlan;
int q16_a8_slide_plan(const Q16Program *, const Q16Op *, uint8_t *vtcm, Q16A8SlidePlan *,
                      uint32_t *records, uint32_t record_capacity, uint8_t **temp, uint32_t temp_capacity,
                      uint32_t *record_words, uint32_t *temp_count);
int q16_a8_slide_plan_res(const Q16Program *, const Q16Op *, uint8_t *vtcm, const Q16Residency *,
                          Q16A8SlidePlan *, uint32_t *records, uint32_t record_capacity, uint8_t **temp,
                          uint32_t temp_capacity, uint32_t *record_words, uint32_t *temp_count);
int q16_a8_conv_hmx(Q16Exec *, const Q16Op *, uint8_t *cursor);  /* a8_conv_hmx.c: CONV_U8 on HMX */
int q16_a8_move_fast(Q16Exec *, const Q16Op *, uint8_t *cursor); /* a8_move.c: INPUT/OUTPUT/FORMAT/CONCAT/SLICE/S2D/RESIZE/ZAP */
int q16_a8_arith_fast(Q16Exec *, const Q16Op *, uint8_t *cursor); /* a8_arith.c: LINCLIP/ADD/MUL */
#ifdef __cplusplus
}
#endif
#endif
