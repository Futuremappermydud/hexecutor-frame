/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef HEXECUTOR_TENSOR_U8_H
#define HEXECUTOR_TENSOR_U8_H
#include "graph.h"
/* DSP executor for integer graphs (HX_CONV_U8 in graph.h), byte-exact with hx_execute_op().
 * Activations are stored privately as [row][32-channel group][column][32]: the size of the NHWC tensor
 * in the same arena place, with every convolution window contiguous. A compact input stays [row][column].
 * Workers copy 8x8-pixel windows and results; one HMX context multiplies. */
typedef struct {
    uint32_t kind;
    const HxGraph *g;
    const HxOp *o;
    const HxTensor *t;
    const uint8_t *src;
    uint8_t *dst;
    uint32_t bytes, first, count;
} HxU8Job;
/* Runs a job on every worker and joins; NULL runs it on the caller. */
typedef void (*HxU8Parallel)(const HxU8Job *);
void hx_u8_job(const HxU8Job *job, uint32_t part, uint32_t parts);
/* Lays out the scratch between the arena and vtcm_end; call before each run, since nothing is assumed
 * to survive in VTCM. g->arena must address VTCM. Returns 0 if the graph does not fit. */
int hx_u8_begin(const HxGraph *g, uint8_t *vtcm_end);
void hx_u8_import(const HxGraph *g, uint32_t tensor, const uint8_t *src, HxU8Parallel parallel);
void hx_u8_export(const HxGraph *g, uint32_t tensor, uint8_t *dst, HxU8Parallel parallel);
void hx_u8_op(const HxGraph *g, uint32_t index, HxU8Parallel parallel);
#endif
