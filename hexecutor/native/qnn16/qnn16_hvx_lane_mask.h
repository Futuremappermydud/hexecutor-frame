/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef HEXECUTOR_QNN16_HVX_LANE_MASK_H
#define HEXECUTOR_QNN16_HVX_LANE_MASK_H

#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

static const uint32_t q16_hvx_lane_bits[32] __attribute__((aligned(128))) = {
    0x00000001u, 0x00000002u, 0x00000004u, 0x00000008u,
    0x00000010u, 0x00000020u, 0x00000040u, 0x00000080u,
    0x00000100u, 0x00000200u, 0x00000400u, 0x00000800u,
    0x00001000u, 0x00002000u, 0x00004000u, 0x00008000u,
    0x00010000u, 0x00020000u, 0x00040000u, 0x00080000u,
    0x00100000u, 0x00200000u, 0x00400000u, 0x00800000u,
    0x01000000u, 0x02000000u, 0x04000000u, 0x08000000u,
    0x10000000u, 0x20000000u, 0x40000000u, 0x80000000u,
};

/* Reduce a replicated word predicate to one bit per lane, in memory order. */
static inline uint32_t q16_hvx_word_mask(HVX_VectorPred unsafe_lanes) {
    const HVX_Vector unsafe = Q6_V_vand_VV(Q6_V_vand_QR(unsafe_lanes, -1),
                                           *(const HVX_Vector *)q16_hvx_lane_bits);
    HVX_Vector m = Q6_V_vor_VV(unsafe, Q6_V_vror_VR(unsafe, 64));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 32));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 16));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 8));
    m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, 4));
    return (uint32_t)Q6_R_vextract_VR(m, 0);
}

#endif
