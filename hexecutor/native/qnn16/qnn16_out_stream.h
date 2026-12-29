/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Exact float output of integer codes and an aligned streaming writer to uncached DDR, shared by
 * OUTPUT_U16 (qnn_a16/a16_fast.c) and OUTPUT_U8 (qnn_a8/a8_move.c). HVX builds only. */
#ifndef HEXECUTOR_QNN16_OUT_STREAM_H
#define HEXECUTOR_QNN16_OUT_STREAM_H
#include <hexagon_types.h>
#include <stdint.h>

static inline HVX_Vector out_splat_w(uint32_t v) { return Q6_V_vsplat_R((int)v); }

/* For U8, |d| <= 255, so the full product with the 24-bit scale significand fits
 * in one unsigned word. Normalize to bit 31, then drop the implicit one. Adding
 * 127 plus the retained low bit before shifting by eight rounds ties to even.
 * A carry from the fraction increments the exponent directly. For nonzero d,
 * cl0 is 0..8, so the biased exponent is es + 8 - cl0. */
static inline HVX_Vector out_mul_u8(HVX_Vector d, HVX_Vector m, HVX_Vector es_plus_8) {
    const HVX_Vector p = Q6_Vw_vmpyie_VwVuh(m, Q6_Vw_vabs_Vw(d));
    const HVX_Vector shift = Q6_Vuw_vcl0_Vuw(p);
    const HVX_Vector frac = Q6_V_vand_VV(Q6_Vw_vasl_VwVw(p, shift), out_splat_w(0x7fffffffu));
    const HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(frac, 8), out_splat_w(1u));
    const HVX_Vector biased = Q6_Vw_vadd_VwVw(frac, Q6_Vw_vadd_VwVw(out_splat_w(127u), odd));
    const HVX_Vector exp = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(es_plus_8, shift), 23);
    const HVX_Vector sign = Q6_V_vand_VV(d, out_splat_w(0x80000000u));
    const HVX_Vector bits = Q6_Vw_vadd_VwVw(Q6_V_vor_VV(sign, exp), Q6_Vuw_vlsr_VuwR(biased, 8));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(d, Q6_V_vzero()), Q6_V_vzero(), bits);
}

/* IEEE product of d (|d| <= 65535) and a normal positive float scale = m * 2^(es - 150), m 24-bit:
 * P = |d| * m < 2^40 is formed exactly as Q * 2^16 + R from 12-bit halves of m. Shift right
 * by k = max(0, bitlen(Q) - 8) and round to nearest even using the discarded low bits of R.
 * The rounded integer is at most 2^24, so int -> float is exact, including a rounding carry.
 * Adjust the exponent by k + es - 150. The accepted scale exponents keep every nonzero
 * product normal and finite. */
static inline HVX_Vector out_mul(HVX_Vector d, HVX_Vector vmh, HVX_Vector vml, HVX_Vector vadj) {
    const HVX_Vector z = Q6_V_vzero();
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(z, d);
    const HVX_Vector a = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(z, d), d);
    const HVX_Vector A = Q6_Vw_vmpyie_VwVuh(a, vmh), B = Q6_Vw_vmpyie_VwVuh(a, vml);
    const HVX_Vector lo = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_V_vand_VV(A, out_splat_w(15u)), 12), B);
    const HVX_Vector R = Q6_V_vand_VV(lo, out_splat_w(0xffffu));
    const HVX_Vector Q = Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(A, 4), Q6_Vuw_vlsr_VuwR(lo, 16));
    const HVX_Vector bl = Q6_Vw_vsub_VwVw(out_splat_w(32u), Q6_Vuw_vcl0_Vuw(Q));
    const HVX_Vector k = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(bl, out_splat_w(8u)), z);
    const HVX_Vector one = out_splat_w(1u), unit = Q6_Vw_vasl_VwVw(one, k);
    const HVX_Vector mask = Q6_Vw_vsub_VwVw(unit, one);
    HVX_Vector V = Q6_V_vor_VV(Q6_Vw_vasl_VwVw(Q, Q6_Vw_vsub_VwVw(out_splat_w(16u), k)), Q6_Vw_vlsr_VwVw(R, k));
    const HVX_Vector dropped = Q6_V_vand_VV(R, mask);
    const HVX_Vector half = Q6_Vuw_vlsr_VuwR(unit, 1);
    /* Adding the retained LSB to the remainder breaks ties toward even.
     * With k == 0, there are no discarded bits and no rounding. */
    const HVX_VectorPred round = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(k, z),
        Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vadd_VwVw(dropped, Q6_V_vand_VV(V, one)), half));
    V = Q6_Vw_vadd_VwVw(V, Q6_V_vmux_QVV(round, one, z));
    const HVX_Vector f = Q6_Vsf_equals_Vw(V);
    HVX_Vector bits = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k, vadj), 23));
    bits = Q6_V_vor_VV(bits, Q6_V_vmux_QVV(neg, out_splat_w(0x80000000u), z));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, z), z, bits);
}
/* Aligned streaming writer: pushes of 1..128 bytes are merged into full 128-byte aligned stores
 * (masked only at the head and at the flush). */
typedef struct {
    uint8_t *ptr;
    HVX_Vector buf;
    uint32_t fill;
    uint32_t head_a;
} OutStream;

static inline __attribute__((always_inline)) void out_stream_init(OutStream *s, uint8_t *dst) {
    const uint32_t a = (uint32_t)(uintptr_t)dst & 127u;
    s->ptr = dst - a;
    s->buf = Q6_V_vzero();
    s->fill = a;
    s->head_a = a;
}

static inline __attribute__((always_inline)) void out_stream_push(OutStream *s, HVX_Vector v, uint32_t bytes) {
    const uint32_t fill = s->fill;
    if (!fill && bytes == 128u) {
        *(HVX_Vector *)s->ptr = v;
        s->ptr += 128u;
        return;
    }
    const HVX_Vector r = fill ? Q6_V_vror_VR(v, (int)(128u - fill)) : v;
    const HVX_Vector merged = fill ? Q6_V_vmux_QVV(Q6_Q_vsetq_R((int)fill), s->buf, r) : v;
    if (fill + bytes >= 128u) {
        if (s->head_a) {
            Q6_vmem_QRIV(Q6_Q_not_Q(Q6_Q_vsetq_R((int)s->head_a)), s->ptr, merged);
            s->head_a = 0;
        } else {
            *(HVX_Vector *)s->ptr = merged;
        }
        s->ptr += 128u;
        s->fill = fill + bytes - 128u;
        s->buf = r;
    } else {
        s->buf = merged;
        s->fill = fill + bytes;
    }
}

static inline __attribute__((always_inline)) void out_stream_flush(OutStream *s) {
    if (!s->fill)
        return;
    if (s->head_a) {
        Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq_R((int)s->fill), Q6_Q_vsetq_R((int)s->head_a)), s->ptr, s->buf);
    } else {
        Q6_vmem_QRIV(Q6_Q_vsetq_R((int)s->fill), s->ptr, s->buf);
    }
}

#endif
