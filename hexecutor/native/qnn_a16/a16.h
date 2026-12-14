/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* W8A16 handlers (QUInt16 activations, symmetric per-channel int8 weights) for
 * Q16P programs lowered from QAIRT 2.50 V75 contexts. Kinds are
 * Q16_A16_FIRST..Q16_A16_END-1 in qnn16/program.h; the core dispatches here
 * from its validation, scratch and exec defaults.
 *
 * Semantics were fitted to QAIRT x86 simulator per-op traces of the
 * v9opt_v2 W8A16 trunk (2026-11-27). "Exact" means bit-identical on the traced
 * cases; "<=1" means within one code, the stated share of outputs one high.
 *
 * Q16_CONV_U16 (<=1, ~0.2% of outputs): x U16 Crouton [1,H,W,Ci], y int8
 *   weight tiles (raw, direct), z Fi (raw int32, direct, 128 words per
 *   32-output-channel group), out U16 Crouton. p0 kernel 1|3, p1 stride 1|2,
 *   p2 packed input channels Ci (multiple of 32), p3 packed output channels Co
 *   (multiple of 32), p4 output zero point.
 *   Geometry (out is [1,OH,OW,N], N <= Co logical; input is already padded):
 *     k=1 s=1: tap (0,0) reads x[oy][ox].
 *     k=3 s=1: tap (ky,kx) reads x[oy+ky][ox+kx]; OH <= H-2, OW <= W-2.
 *     k=3 s=2: x is the Q16_S2D output with C = 4*Ci; tap (ky,kx) reads
 *              x[oy+(ky==2)][ox+(kx>0)] at channel ((ci/32)*4 + phase)*32 + ci%32,
 *              phase = (ky%2)*2 + (kx==1); OH <= H-1, OW <= W-1.
 *   Weight byte for (input ci, output co, tap), KG = Ci/32, NB = Co/32,
 *   n = co/32, j = co%32, k = ci/32, g = (ci%32)/4, r = ci%4:
 *     k=1:  tile = k*NB + n
 *     k=3:  tile = (n*KG + k)*9 + T, T = ky*3 + 2-kx (s=1) or
 *           T = {1,4,0,7,8,6,3,5,2}[ky*3+kx] (s=2)
 *     byte = tile*1024 + g*128 + j*4 + r      (signed int8)
 *   acc = sum over taps and ci of (int64)u16 code * weight  (no zero point)
 *   Fi for co: words f = z + n*128, lane = (j&1)*64 + (j&~1),
 *     w0 = f[lane], w1 = f[lane+1], e = (w0>>10)&31,
 *     m = ((1024 + (w1&1023)) << 10) | (w0&1023)   (20-bit mantissa),
 *     bias = (int32)f[(j&1)*64 + 32 + (j&~1)].
 *   out = clamp(((((acc >> 8) + bias) * m + (1 << (35-e))) >> (36-e)) + p4, 0, 65535)
 *   (acc >> 8 is an arithmetic floor; all arithmetic in int64.)
 *   p5/p6: word index and count of dead VTCM blocks for the HMX form's staging
 *   (qnn16_scratch.py; 0: portable path). The HMX form (a16_conv_hmx.c) runs QNN's own
 *   leaf and reproduces QNN exactly; the formula above is the portable fallback.
 *
 * Q16_MUL_EW_U16 (exact): x, y, out same dims, all U16 Crouton or all U16
 *   direct. Per element u = x, v = y (same position), the Q16_MUL_U16 formula
 *   from qnn16/exec.c ew_u16 with v taken elementwise instead of broadcast:
 *     lo = p0 & 0xffff, hi = p0 >> 16
 *     centered = (int32)(u*v + p3 - (v*p1 + u*p2))   (32-bit wrap)
 *     mixed = ((int64)centered * lo) >> 16
 *     q = ((mixed + (int64)centered * hi) >> 15) + (int32)p4
 *     out = clamp((q + 4) >> 3, 0, 65535)
 *
 * Q16_INPUT_PAD_U16 (<=1, a few codes): out direct U16 [1,OH,OW,C]. Source is
 *   graph input slot p0 (float32 NHWC in the exchange area, io dims), batch
 *   p3. Element (oy,ox,c) reads source (p1+oy, p2+ox, c) (p1, p2 int32, may be
 *   negative); outside the source it is p5. Inside it is quantized exactly as
 *   Q16_INPUT_U16 does (see exec.c) with scale bits p4 and zero point p5.
 */
#ifndef HEXECUTOR_QNN_A16_H
#define HEXECUTOR_QNN_A16_H
#include "../qnn16/program.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Structural check for one op of kind Q16_A16_FIRST..Q16_A16_END-1; 1 accepts. */
int q16_a16_op_ok(const Q16Program *, const Q16Op *);
/* Scratch bytes the op needs from `cursor` (128-byte aligned). */
uint32_t q16_a16_scratch(const Q16Program *, const Q16Op *);
/* Run the op; `cursor` is the op's scratch. Returns Q16_OK or Q16_OPERATOR. */
uint32_t q16_a16_exec(Q16Exec *, const Q16Op *, uint8_t *cursor);
/* Fast forms; each returns 1 when it ran the op, 0 to fall back to the portable handler. */
int q16_a16_conv_hmx(Q16Exec *, const Q16Op *, uint8_t *cursor); /* a16_conv_hmx.c: CONV_U16 on HMX */
int q16_a16_pair_ready(const Q16Program *, const Q16Op *);
int q16_a16_pointwise_plan_ready(const Q16Program *, const Q16Op *);
void q16_a16_bind_direct_taps(const Q16Program *, const Q16Op *, uint8_t *vtcm, Q16ConvTilePlan *plan);
void q16_a16_group_run(Q16Exec *, const Q16Op *, uint32_t count);
int q16_a16_pointwise_ready(const Q16Program *, const Q16Op *);
void q16_a16_pointwise_issue(Q16Exec *, const Q16Op *, uint8_t *);
/* a16_fast.c: HVX forms of U16 S2D, LINCLIP_U16, ADD_U16, INPUT_U16, OUTPUT_U16 (core kinds as the
 * W8A16 programs use them), MUL_EW_U16 and INPUT_PAD_U16; called by q16_exec_op before its own
 * handlers unless Q16_EXEC_NO_TILE. */
int q16_a16_s2d_ready(const Q16Program *, const Q16Op *);
void q16_a16_s2d_run(Q16Exec *, const Q16Op *, uint32_t count);
int q16_a16_fast(Q16Exec *, const Q16Op *);
/* Q16_OUTPUT of a Crouton FP16 tensor to a Q16_IO_RAW_F16 output: the raw halves, streamed (0: not this form). */
int q16_a16_output_raw16(Q16Exec *, const Q16Op *);
#ifdef __cplusplus
}
#endif
#endif
