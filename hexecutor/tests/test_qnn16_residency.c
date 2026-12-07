/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Host unit tests for dynamic VTCM weight residency in qnn16 (Q16Residency):
 *   1. Dynamic pinning (both in-place and relocated) with pointer redirection
 *   2. Skipping pinned Q16_COPY on Run 2+ while still running unpinned copies (both batched and single-op)
 *   3. Graceful fallback / partial largest-first pinning under tight VTCM budgets, conflict resolution,
 *      null offset/bit pools, and 4 MiB HMX boundary guard
 *   4. Re-staging after wake reset and error/cancellation reset
 *   5. Multi-graph residency: joint disjoint sharing and cross-graph conflict invalidation
 */
/* The checks call the code under test inside assert(): keep them in release (NDEBUG) builds. */
#undef NDEBUG
#include "program.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void q16_conv1x1_reference(const Qnn16Conv1x1 *j);

static uint16_t f32_to_f16_bits(float v) {
    _Float16 h = (_Float16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static void fill_conv_weight_tiles(uint8_t *dst, uint32_t k_blocks, float val) {
    const uint16_t hbits = f32_to_f16_bits(val);
    memset(dst, 0, (size_t)k_blocks * 2048u);
    /* Weight tile layout: [16 ci pairs][32 co][2 ci]; place diagonal identity * val. */
    for (uint32_t kb = 0; kb < k_blocks; kb++) {
        uint16_t *w = (uint16_t *)(dst + (size_t)kb * 2048u);
        for (uint32_t c = 0; c < 32u; c++)
            w[((c / 2u) * 32u + c) * 2u + (c & 1u)] = hbits;
    }
}

static void fill_fi_table(uint8_t *dst, float scale, float bias) {
    const uint32_t s = f32_to_f16_bits(scale);
    const uint32_t b = (uint32_t)f32_to_f16_bits(bias) << 16;
    uint32_t *words = (uint32_t *)dst;
    memset(dst, 0, 256u);
    for (uint32_t c = 0; c < 32u; c++) {
        words[c] = s;
        words[32u + c] = b;
    }
}

/* Dynamic builder for compact test Q16P images. */
typedef struct {
    Q16Header h;
    Q16Tensor t[64];
    Q16Op ops[64];
    uint32_t words[256];
    Q16Io io[8];
    uint8_t constants[65536];
    uint32_t const_pos;
} TestImageBuilder;

static void builder_init(TestImageBuilder *b, uint32_t scratch_bytes, uint32_t exchange_bytes) {
    memset(b, 0, sizeof *b);
    b->h.magic = Q16P_MAGIC;
    b->h.version = Q16P_VERSION;
    b->h.vtcm_bytes = Q16P_VTCM_BYTES;
    b->h.scratch_bytes = (scratch_bytes + 127u) & ~127u;
    b->h.exchange_bytes = exchange_bytes;
}

static uint32_t builder_add_io(TestImageBuilder *b, uint32_t is_output, Qnn16Shape dims, uint32_t off) {
    uint32_t idx = is_output ? (b->h.inputs + b->h.outputs++) : b->h.inputs++;
    assert(idx < 8u);
    b->io[idx].dims = dims;
    b->io[idx].offset = off;
    b->io[idx].bytes = dims.b * dims.h * dims.w * dims.c * 4u;
    return is_output ? (idx - b->h.inputs) : idx;
}

static uint32_t builder_add_direct(TestImageBuilder *b, uint32_t dtype, Qnn16Shape dims, uint32_t vtcm_off,
                                   uint32_t bytes) {
    uint32_t id = b->h.tensors++;
    assert(id < 64u);
    b->t[id] = (Q16Tensor){.direct = 1u, .dtype = dtype, .offset = vtcm_off, .bytes = bytes,
                           .dims = dims, .full = dims};
    return id;
}

static uint32_t builder_add_crouton_f16(TestImageBuilder *b, Qnn16Shape dims, const uint32_t *blocks,
                                        uint32_t nblocks) {
    uint32_t id = b->h.tensors++;
    assert(id < 64u);
    uint32_t first = b->h.words;
    assert(first + nblocks <= 256u);
    memcpy(b->words + first, blocks, nblocks * sizeof(uint32_t));
    b->h.words += nblocks;
    b->t[id] = (Q16Tensor){.direct = 0u, .dtype = Q16_F16, .offset = 0u, .bytes = 0u,
                           .block_first = first, .block_count = nblocks, .dims = dims, .full = dims};
    return id;
}

static uint32_t builder_add_const_copy(TestImageBuilder *b, uint32_t dst_tid, uint32_t bytes,
                                       const void *data, uint32_t *out_const_off) {
    uint32_t coff = (b->const_pos + 127u) & ~127u;
    assert(coff + bytes <= sizeof b->constants);
    if (data)
        memcpy(b->constants + coff, data, bytes);
    b->const_pos = coff + bytes;
    uint32_t op = b->h.ops++;
    assert(op < 64u);
    b->ops[op] = (Q16Op){.kind = Q16_COPY, .out = dst_tid, .p = {coff, bytes}};
    if (out_const_off)
        *out_const_off = coff;
    return op;
}

static void builder_add_op(TestImageBuilder *b, Q16Op op) {
    uint32_t idx = b->h.ops++;
    assert(idx < 64u);
    b->ops[idx] = op;
}

static uint32_t builder_add_words(TestImageBuilder *b, const uint32_t *w, uint32_t n) {
    uint32_t first = b->h.words;
    assert(first + n <= 256u);
    memcpy(b->words + first, w, n * sizeof(uint32_t));
    b->h.words += n;
    return first;
}

static uint8_t *builder_finalize(TestImageBuilder *b, uint32_t *out_bytes) {
    b->h.constant_bytes = b->const_pos;
    uint32_t tbytes = b->h.tensors * (uint32_t)sizeof(Q16Tensor);
    uint32_t obytes = b->h.ops * (uint32_t)sizeof(Q16Op);
    uint32_t wbytes = b->h.words * (uint32_t)sizeof(uint32_t);
    uint32_t iobytes = (b->h.inputs + b->h.outputs) * (uint32_t)sizeof(Q16Io);
    uint32_t total = (uint32_t)sizeof(Q16Header) + tbytes + obytes + wbytes + iobytes;
    b->h.bytes = total;
    b->h.tensor_offset = (uint32_t)sizeof(Q16Header);
    b->h.op_offset = b->h.tensor_offset + tbytes;
    b->h.word_offset = b->h.op_offset + obytes;
    b->h.io_offset = b->h.word_offset + wbytes;
    uint8_t *img = malloc(total);
    assert(img != NULL);
    memcpy(img, &b->h, sizeof(Q16Header));
    if (tbytes)
        memcpy(img + b->h.tensor_offset, b->t, tbytes);
    if (obytes)
        memcpy(img + b->h.op_offset, b->ops, obytes);
    if (wbytes)
        memcpy(img + b->h.word_offset, b->words, wbytes);
    if (iobytes)
        memcpy(img + b->h.io_offset, b->io, iobytes);
    *out_bytes = total;
    return img;
}

static uint32_t run_program_full(Q16Exec *e, int single_op_mode) {
    uint32_t ran = 1u;
    for (uint32_t op = 0; op < e->program->header->ops;) {
        uint32_t err;
        if (single_op_mode) {
            err = q16_exec_op(e, op);
            ran = 1u;
        } else {
            err = q16_exec_run(e, op, &ran);
        }
        if (err)
            return err;
        op += ran;
    }
    return Q16_OK;
}

/* Builds a 1-input/1-output test program with:
 *   - Weights W0 (8 KiB, in-place at 0x10000), W1 (4 KiB, relocated from clobbered 0x00000),
 *     Fi0 (256 B, in-place at 0x14000), MulScale (2 KiB F16 direct, relocated from clobbered 0x01000),
 *     W_conflict (2 KiB F16 direct, clobbered later by Q16_ZERO -> MUST stay unpinned/streamed!)
 *   - Activation compute:
 *     INPUT -> CAST_F16 -> FORMAT -> CONV1X1(W0+Fi0) -> FORMAT(to direct) -> MUL(MulScale) ->
 *     MUL(W_conflict) -> ZERO(0x00000) -> ZERO(W_conflict) -> OUTPUT
 */
typedef struct {
    TestImageBuilder b;
    uint32_t op_w0, op_w1, op_fi0, op_mul, op_conflict;
    uint32_t tid_w0, tid_w1, tid_fi0, tid_mul, tid_conflict;
    uint32_t c_w0, c_w1, c_fi0, c_mul, c_conflict;
} FixtureA;

static uint8_t *build_fixture_a(FixtureA *fx, uint32_t *img_bytes) {
    TestImageBuilder *b = &fx->b;
    builder_init(b, 8192u, 16384u);
    const Qnn16Shape io_shape = {1, 8, 4, 32};
    const Qnn16Shape act_pad_shape = {1, 8, 4, 32};
    const Qnn16Shape w0_shape = {1, 1, 2, 2048};
    const Qnn16Shape w1_shape = {1, 1, 2, 1024};
    const Qnn16Shape fi_shape = {1, 1, 1, 128};

    builder_add_io(b, 0, io_shape, 0u);
    builder_add_io(b, 1, io_shape, 4096u);

    /* Pinned candidates */
    fx->tid_w0 = builder_add_direct(b, Q16_RAW, w0_shape, 0x10000u, 8192u);
    fx->tid_w1 = builder_add_direct(b, Q16_RAW, w1_shape, 0x00000u, 4096u);     /* clobbered later! */
    fx->tid_fi0 = builder_add_direct(b, Q16_RAW, fi_shape, 0x14000u, 256u);
    fx->tid_mul = builder_add_direct(b, Q16_F16, io_shape, 0x01000u, 2048u);    /* clobbered later! */
    fx->tid_conflict = builder_add_direct(b, Q16_F16, io_shape, 0x18000u, 2048u);

    /* Activation tensors using VTCM [0x00000..0x02000) and [0x02000..0x04000) + [0x18000..0x18800) */
    uint32_t tid_f32_in = builder_add_direct(b, Q16_F32, io_shape, 0x00000u, 4096u); /* overlaps 0x0000, 0x0800! */
    uint32_t tid_f16_in = builder_add_direct(b, Q16_F16, io_shape, 0x02000u, 2048u);
    uint32_t crouton_x_blk[1] = {0x02800u};
    uint32_t crouton_y_blk[1] = {0x03000u};
    uint32_t tid_x_cr = builder_add_crouton_f16(b, act_pad_shape, crouton_x_blk, 1u);
    uint32_t tid_y_cr = builder_add_crouton_f16(b, act_pad_shape, crouton_y_blk, 1u);
    uint32_t tid_act_a = builder_add_direct(b, Q16_F16, io_shape, 0x03800u, 2048u);
    uint32_t tid_act_b = builder_add_direct(b, Q16_F16, io_shape, 0x04000u, 2048u);
    uint32_t tid_zero_clobber = builder_add_direct(b, Q16_F16, io_shape, 0x01000u, 2048u);

    uint8_t w0_data[8192];
    fill_conv_weight_tiles(w0_data, 1u, 1.5f);
    fill_conv_weight_tiles(w0_data + 2048u, 3u, 0.25f);
    uint8_t w1_data[4096];
    fill_conv_weight_tiles(w1_data, 2u, 2.0f);
    uint8_t fi0_data[256];
    fill_fi_table(fi0_data, 0.5f, 0.25f);

    uint16_t mul_data[1024], conflict_data[1024];
    for (uint32_t i = 0; i < 1024u; i++) {
        mul_data[i] = f32_to_f16_bits(1.25f);
        conflict_data[i] = f32_to_f16_bits(0.5f);
    }

    /* Emit Q16_COPY ops back-to-back to exercise q16_exec_copies() batching! */
    fx->op_w0 = builder_add_const_copy(b, fx->tid_w0, 8192u, w0_data, &fx->c_w0);
    fx->op_w1 = builder_add_const_copy(b, fx->tid_w1, 4096u, w1_data, &fx->c_w1);
    fx->op_fi0 = builder_add_const_copy(b, fx->tid_fi0, 256u, fi0_data, &fx->c_fi0);
    fx->op_mul = builder_add_const_copy(b, fx->tid_mul, 2048u, mul_data, &fx->c_mul);
    fx->op_conflict = builder_add_const_copy(b, fx->tid_conflict, 2048u, conflict_data, &fx->c_conflict);

    /* Activation pipeline */
    builder_add_op(b, (Q16Op){.kind = Q16_INPUT, .out = tid_f32_in, .p = {0, 0, 0}});
    builder_add_op(b, (Q16Op){.kind = Q16_CAST_F16, .x = tid_f32_in, .out = tid_f16_in});
    builder_add_op(b, (Q16Op){.kind = Q16_FORMAT, .x = tid_f16_in, .out = tid_x_cr});

    uint32_t conv_pair[2] = {0x02800u, 0x03000u};
    uint32_t conv_words = builder_add_words(b, conv_pair, 2u);
    /* Uses W0 (in-place at 0x10000, m=1, k=1, n=1, tables=1) and Fi0 (in-place at 0x14000). */
    builder_add_op(b, (Q16Op){.kind = Q16_CONV1X1, .x = tid_x_cr, .y = fx->tid_w0, .z = fx->tid_fi0,
                              .out = tid_y_cr, .p = {1, 1, 1, 1, conv_words}});
    /* Uses W1 (relocated away from 0x00000!) and Fi0 on tid_y_cr -> tid_x_cr. */
    uint32_t conv_pair2[2] = {0x03000u, 0x02800u};
    uint32_t conv_words2 = builder_add_words(b, conv_pair2, 2u);
    builder_add_op(b, (Q16Op){.kind = Q16_CONV1X1, .x = tid_x_cr, .y = fx->tid_w1, .z = fx->tid_fi0,
                              .out = tid_y_cr, .p = {1, 1, 1, 1, conv_words2}});

    builder_add_op(b, (Q16Op){.kind = Q16_FORMAT, .x = tid_y_cr, .out = tid_act_a});
    /* Consumer reading relocated F16 direct weight via view(). */
    builder_add_op(b, (Q16Op){.kind = Q16_MUL, .x = tid_act_a, .y = fx->tid_mul, .out = tid_act_b});
    /* Consumer reading unpinned conflict F16 direct weight. */
    builder_add_op(b, (Q16Op){.kind = Q16_MUL, .x = tid_act_b, .y = fx->tid_conflict, .out = tid_act_a});
    /* Overwrite tid_mul's original offset (0x01000) and tid_conflict (0x18000). */
    builder_add_op(b, (Q16Op){.kind = Q16_ZERO, .out = tid_zero_clobber});
    builder_add_op(b, (Q16Op){.kind = Q16_ZERO, .out = fx->tid_conflict});
    builder_add_op(b, (Q16Op){.kind = Q16_OUTPUT, .x = tid_act_a, .p = {0, 0, 0}});

    return builder_finalize(b, img_bytes);
}

static void seed_input(uint8_t *exchange, const Q16Program *p) {
    memset(exchange, 0, p->header->exchange_bytes);
    float *in = (float *)(exchange + p->io[0].offset);
    uint32_t n = p->io[0].bytes / 4u;
    for (uint32_t i = 0; i < n; i++)
        in[i] = ((float)((int32_t)(i % 17u) - 8)) * 0.125f + 0.5f;
}

static void test_pin_skip_relocate_and_wake(void) {
    FixtureA fx;
    uint32_t img_bytes = 0;
    uint8_t *img = build_fixture_a(&fx, &img_bytes);

    Q16Program p;
    uint32_t bad = 0;
    assert(q16_program_open(&p, img, img_bytes, fx.b.h.constant_bytes, &bad) == Q16_OK);

    uint8_t *vtcm = calloc(1, Q16P_VTCM_BYTES);
    uint8_t *exchange_base = calloc(1, p.header->exchange_bytes);
    uint8_t *exchange_res = calloc(1, p.header->exchange_bytes);
    uint8_t *scratch = calloc(1, p.header->scratch_bytes);
    uint8_t *const_copy = malloc(fx.b.h.constant_bytes);
    assert(vtcm && exchange_base && exchange_res && scratch && const_copy);
    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);

    /* Baseline run with residency disabled. */
    seed_input(exchange_base, &p);
    Q16Exec eb = {&p, vtcm, exchange_base, scratch, fx.b.constants, q16_conv1x1_reference, NULL, NULL,
                  0, Q16_EXEC_NO_RESIDENCY, NULL, NULL, NULL, NULL, NULL};
    assert(run_program_full(&eb, 0) == Q16_OK);
    const uint8_t *out_ref = exchange_base + p.io[p.header->inputs].offset;
    const uint32_t out_bytes = p.io[p.header->inputs].bytes;
    /* Verify output is non-trivial (non-zero). */
    int nonzero = 0;
    for (uint32_t i = 0; i < out_bytes; i++)
        nonzero |= out_ref[i] != 0;
    assert(nonzero);

    /* Test 1: Plan with full free VTCM. */
    uint32_t tensor_offsets[64];
    uint32_t op_bits[8];
    Q16Residency res;
    q16_residency_plan(&p, &res, tensor_offsets, 64u, op_bits, 8u, 0u);
    assert(res.valid == 1u);
    assert(res.pinned_ops == 4u);
    assert(res.inplace_ops == 2u);    /* W0, Fi0 */
    assert(res.relocated_ops == 2u);  /* W1, MulScale */
    assert(res.pinned_bytes == 8192u + 4096u + 256u + 2048u);
    assert(q16_residency_op_pinned(&res, fx.op_w0));
    assert(q16_residency_op_pinned(&res, fx.op_w1));
    assert(q16_residency_op_pinned(&res, fx.op_fi0));
    assert(q16_residency_op_pinned(&res, fx.op_mul));
    assert(!q16_residency_op_pinned(&res, fx.op_conflict));
    assert(tensor_offsets[fx.tid_w0] == p.tensors[fx.tid_w0].offset);
    assert(tensor_offsets[fx.tid_fi0] == p.tensors[fx.tid_fi0].offset);
    assert(tensor_offsets[fx.tid_w1] != p.tensors[fx.tid_w1].offset);
    assert(tensor_offsets[fx.tid_mul] != p.tensors[fx.tid_mul].offset);
    assert((tensor_offsets[fx.tid_w1] & 2047u) == 0u);
    assert((tensor_offsets[fx.tid_mul] & 2047u) == 0u);
    assert(res.staged == 0u);

    /* Run 1 (cold): stages pinned + unpinned copies into VTCM. */
    memset(vtcm, 0, Q16P_VTCM_BYTES);
    seed_input(exchange_res, &p);
    Q16Exec er = {&p, vtcm, exchange_res, scratch, const_copy, q16_conv1x1_reference, NULL, NULL,
                  0, 0u, NULL, NULL, NULL, NULL, &res};
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(res.staged == 1u);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* Test 2: Run 2+ (warm) with pinned constant bytes poisoned to 0xA5, unpinned kept intact.
     * Both batched q16_exec_run and single-op q16_exec_op paths must skip pinned Q16_COPYs
     * while still running unpinned fx.op_conflict! */
    memset(const_copy + fx.c_w0, 0xA5, 8192u);
    memset(const_copy + fx.c_w1, 0xA5, 4096u);
    memset(const_copy + fx.c_fi0, 0xA5, 256u);
    memset(const_copy + fx.c_mul, 0xA5, 2048u);
    /* Also corrupt old un-relocated VTCM offsets to ensure consumers use redirected offsets. */
    memset(vtcm + p.tensors[fx.tid_w1].offset, 0x5A, 4096u);
    memset(vtcm + p.tensors[fx.tid_mul].offset, 0x5A, 2048u);

    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK); /* batched */
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 1) == Q16_OK); /* single-op q16_exec_op */
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* Verify Q16_EXEC_NO_RESIDENCY flag bypasses residency when constants are valid. */
    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);
    er.flags = Q16_EXEC_NO_RESIDENCY;
    seed_input(exchange_res, &p);
    assert(run_program_full(&er, 0) == Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);
    er.flags = 0u;

    /* Test 4: Cancellation/error resets staged; wake reset forces re-staging after VTCM clobber. */
    q16_residency_end_run(&res, 0u, Q16_CANCELLED);
    assert(res.staged == 0u);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(res.staged == 1u);

    memset(vtcm, 0xCC, Q16P_VTCM_BYTES); /* simulate sleep/restore wipe */
    q16_residency_reset_wake(&res, 1u);
    assert(res.staged == 0u);
    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(res.staged == 1u);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    free(const_copy);
    free(scratch);
    free(exchange_res);
    free(exchange_base);
    free(vtcm);
    free(img);
    printf("PASS test_pin_skip_relocate_and_wake\n");
}

static void test_tight_budget_and_fallbacks(void) {
    FixtureA fx;
    uint32_t img_bytes = 0;
    uint8_t *img = build_fixture_a(&fx, &img_bytes);
    Q16Program p;
    uint32_t bad = 0;
    assert(q16_program_open(&p, img, img_bytes, fx.b.h.constant_bytes, &bad) == Q16_OK);

    uint8_t *vtcm = calloc(1, Q16P_VTCM_BYTES);
    uint8_t *exchange_base = calloc(1, p.header->exchange_bytes);
    uint8_t *exchange_res = calloc(1, p.header->exchange_bytes);
    uint8_t *scratch = calloc(1, p.header->scratch_bytes);
    uint8_t *const_copy = malloc(fx.b.h.constant_bytes);
    assert(vtcm && exchange_base && exchange_res && scratch && const_copy);

    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);
    seed_input(exchange_base, &p);
    Q16Exec eb = {&p, vtcm, exchange_base, scratch, fx.b.constants, q16_conv1x1_reference, NULL, NULL,
                  0, Q16_EXEC_NO_RESIDENCY, NULL, NULL, NULL, NULL, NULL};
    assert(run_program_full(&eb, 0) == Q16_OK);
    const uint8_t *out_ref = exchange_base + p.io[p.header->inputs].offset;
    const uint32_t out_bytes = p.io[p.header->inputs].bytes;

    /* 3a: Tight budget (12 KiB = 6 blocks): Pass 1 pins in-place largest-first W0 (8 KiB, 4 blks)
     * and Fi0 (256 B -> 2 KiB block); Pass 2 fills remaining 2 KiB with MulScale (2 KiB) while
     * W1 (4 KiB) falls back to streaming! */
    uint32_t tensor_offsets[64];
    uint32_t op_bits[8];
    Q16Residency res;
    q16_residency_plan(&p, &res, tensor_offsets, 64u, op_bits, 8u, 12288u);
    assert(res.valid == 1u);
    assert(res.pinned_ops == 3u);
    assert(res.vtcm_bytes == 12288u);
    assert(q16_residency_op_pinned(&res, fx.op_w0));
    assert(q16_residency_op_pinned(&res, fx.op_fi0));
    assert(q16_residency_op_pinned(&res, fx.op_mul));
    assert(!q16_residency_op_pinned(&res, fx.op_w1));
    assert(!q16_residency_op_pinned(&res, fx.op_conflict));

    memset(vtcm, 0, Q16P_VTCM_BYTES);
    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);
    seed_input(exchange_res, &p);
    Q16Exec er = {&p, vtcm, exchange_res, scratch, const_copy, q16_conv1x1_reference, NULL, NULL,
                  0, 0u, NULL, NULL, NULL, NULL, &res};
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* Poison ONLY W0, Fi0, MulScale constants on Run 2; W1 and conflict still copy from constants. */
    memset(const_copy + fx.c_w0, 0xA5, 8192u);
    memset(const_copy + fx.c_fi0, 0xA5, 256u);
    memset(const_copy + fx.c_mul, 0xA5, 2048u);
    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* Tighter 8 KiB budget: only largest in-place W0 (8 KiB) fits; Fi0, W1, MulScale stream. */
    q16_residency_plan(&p, &res, tensor_offsets, 64u, op_bits, 8u, 8192u);
    assert(res.valid == 1u && res.pinned_ops == 1u && q16_residency_op_pinned(&res, fx.op_w0));
    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);
    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    memset(const_copy + fx.c_w0, 0xA5, 8192u);
    seed_input(exchange_res, &p);
    q16_residency_begin_run(&res, 1u, 0u);
    assert(run_program_full(&er, 0) == Q16_OK);
    q16_residency_end_run(&res, 0u, Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* 3b: Tiny budget (< 1 granule): 0 ops pinned, full streaming fallback. */
    q16_residency_plan(&p, &res, tensor_offsets, 64u, op_bits, 8u, 1024u);
    assert(res.valid == 1u && res.pinned_ops == 0u && res.pinned_bytes == 0u);
    memcpy(const_copy, fx.b.constants, fx.b.h.constant_bytes);
    seed_input(exchange_res, &p);
    assert(run_program_full(&er, 0) == Q16_OK);
    assert(memcmp(exchange_res + p.io[p.header->inputs].offset, out_ref, out_bytes) == 0);

    /* 3c: NULL tensor_offsets: only in-place weights (W0, Fi0) pin; relocated candidates stay streamed. */
    q16_residency_plan(&p, &res, NULL, 0u, op_bits, 8u, 0u);
    assert(res.valid == 1u);
    assert(res.pinned_ops == 2u);
    assert(res.inplace_ops == 2u && res.relocated_ops == 0u);
    assert(q16_residency_op_pinned(&res, fx.op_w0));
    assert(q16_residency_op_pinned(&res, fx.op_fi0));
    assert(!q16_residency_op_pinned(&res, fx.op_w1));
    assert(!q16_residency_op_pinned(&res, fx.op_mul));

    /* 3d: NULL op_bits: planner disables safely. */
    q16_residency_plan(&p, &res, tensor_offsets, 64u, NULL, 0u, 0u);
    assert(res.valid == 0u && res.pinned_ops == 0u);

    free(const_copy);
    free(scratch);
    free(exchange_res);
    free(exchange_base);
    free(vtcm);
    free(img);

    /* 3e & 3f: Conflict convergence + 4 MiB HMX page boundary split check.
     * Case 3e: VTCM free blocks are ONLY two isolated 1-block gaps at 2050 and 2060 (no 2-block gap).
     *   - Candidate C (2048 B, 1 block) originally at clobbered block 0.
     *   - Larger copy U (4096 B, 2 blocks) originally at [2050, 2051] where 2051 is noncopy.
     * Iter 0 pins C at 2050; U cannot fit anywhere so U streams [2050, 2051].
     * Conflict loop detects streamed U overwrites 2050 and forces C to re-pack at 2060! */
    TestImageBuilder cb;
    builder_init(&cb, 4096u, 4096u);
    const Qnn16Shape s1 = {1, 1, 1, 32};
    builder_add_io(&cb, 0, s1, 0u);
    builder_add_io(&cb, 1, s1, 2048u);
    uint32_t t_blk_a = builder_add_direct(&cb, Q16_F32, s1, 0u, 2050u * 2048u);        /* 0..2049 */
    uint32_t t_blk_b = builder_add_direct(&cb, Q16_F32, s1, 2051u * 2048u, 9u * 2048u); /* 2051..2059 */
    uint32_t t_blk_c = builder_add_direct(&cb, Q16_F32, s1, 2061u * 2048u,
                                          (Q16_VTCM_GRANULES - 2061u) * 2048u);        /* 2061..4094 */
    uint32_t t_cand_c = builder_add_direct(&cb, Q16_RAW, s1, 0u, 2048u);
    uint32_t t_stream_u = builder_add_direct(&cb, Q16_RAW, s1, 2050u * 2048u, 4096u);
    uint32_t t_io_in = builder_add_direct(&cb, Q16_F32, s1, 0u, 128u);

    uint32_t op_c = builder_add_const_copy(&cb, t_cand_c, 2048u, NULL, NULL);
    uint32_t op_u = builder_add_const_copy(&cb, t_stream_u, 4096u, NULL, NULL);
    builder_add_op(&cb, (Q16Op){.kind = Q16_INPUT, .out = t_io_in, .p = {0, 0, 0}});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_a});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_b});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_c});
    builder_add_op(&cb, (Q16Op){.kind = Q16_OUTPUT, .x = t_io_in, .p = {0, 0, 0}});

    uint32_t cb_bytes = 0;
    uint8_t *cb_img = builder_finalize(&cb, &cb_bytes);
    Q16Program cp;
    assert(q16_program_open(&cp, cb_img, cb_bytes, cb.h.constant_bytes, &bad) == Q16_OK);
    q16_residency_plan(&cp, &res, tensor_offsets, 64u, op_bits, 8u, 0u);
    assert(res.valid == 1u);
    assert(res.pinned_ops == 1u && q16_residency_op_pinned(&res, op_c) && !q16_residency_op_pinned(&res, op_u));
    assert(tensor_offsets[t_cand_c] == 2060u * 2048u);
    free(cb_img);

    /* Case 3f: 4 MiB HMX page boundary split check: free gaps [2047, 2048] vs [2060, 2061].
     * Multi-block tensor C (4096 B) must NOT cross block 2048 and must choose [2060, 2061]. */
    builder_init(&cb, 4096u, 4096u);
    builder_add_io(&cb, 0, s1, 0u);
    builder_add_io(&cb, 1, s1, 2048u);
    t_blk_a = builder_add_direct(&cb, Q16_F32, s1, 0x000000u, 0x3ff800u);      /* 0..2046 (free: 2047, 2048) */
    t_blk_b = builder_add_direct(&cb, Q16_F32, s1, 2049u * 2048u, 11u * 2048u); /* 2049..2059 (free: 2060, 2061) */
    t_blk_c = builder_add_direct(&cb, Q16_F32, s1, 2062u * 2048u,
                                 (Q16_VTCM_GRANULES - 2062u) * 2048u);         /* 2062..4094 */
    t_cand_c = builder_add_direct(&cb, Q16_RAW, s1, 0u, 4096u);
    t_io_in = builder_add_direct(&cb, Q16_F32, s1, 0u, 128u);

    op_c = builder_add_const_copy(&cb, t_cand_c, 4096u, NULL, NULL);
    builder_add_op(&cb, (Q16Op){.kind = Q16_INPUT, .out = t_io_in, .p = {0, 0, 0}});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_a});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_b});
    builder_add_op(&cb, (Q16Op){.kind = Q16_ZERO, .out = t_blk_c});
    builder_add_op(&cb, (Q16Op){.kind = Q16_OUTPUT, .x = t_io_in, .p = {0, 0, 0}});

    cb_img = builder_finalize(&cb, &cb_bytes);
    assert(q16_program_open(&cp, cb_img, cb_bytes, cb.h.constant_bytes, &bad) == Q16_OK);
    q16_residency_plan(&cp, &res, tensor_offsets, 64u, op_bits, 8u, 0u);
    assert(res.valid == 1u);
    assert(res.pinned_ops == 1u && q16_residency_op_pinned(&res, op_c));
    assert(tensor_offsets[t_cand_c] == 2060u * 2048u);
    free(cb_img);

    printf("PASS test_tight_budget_and_fallbacks\n");
}

/* Simple small graph builder at custom base VTCM offset to test multi-graph share and conflict. */
static uint8_t *build_small_graph(TestImageBuilder *b, uint32_t vtcm_base, float weight_val,
                                  uint32_t *out_const_off, uint32_t *out_bytes) {
    builder_init(b, 8192u, 8192u);
    const Qnn16Shape io_shape = {1, 8, 4, 32};
    builder_add_io(b, 0, io_shape, 0u);
    builder_add_io(b, 1, io_shape, 4096u);

    uint32_t tid_w = builder_add_direct(b, Q16_F16, io_shape, vtcm_base + 0x4000u, 2048u);
    uint32_t tid_f32_in = builder_add_direct(b, Q16_F32, io_shape, vtcm_base + 0x0000u, 4096u);
    uint32_t tid_f16_in = builder_add_direct(b, Q16_F16, io_shape, vtcm_base + 0x1000u, 2048u);
    uint32_t tid_f16_out = builder_add_direct(b, Q16_F16, io_shape, vtcm_base + 0x2000u, 2048u);

    uint16_t wdata[1024];
    for (uint32_t i = 0; i < 1024u; i++)
        wdata[i] = f32_to_f16_bits(weight_val);
    builder_add_const_copy(b, tid_w, 2048u, wdata, out_const_off);
    builder_add_op(b, (Q16Op){.kind = Q16_INPUT, .out = tid_f32_in, .p = {0, 0, 0}});
    builder_add_op(b, (Q16Op){.kind = Q16_CAST_F16, .x = tid_f32_in, .out = tid_f16_in});
    builder_add_op(b, (Q16Op){.kind = Q16_MUL, .x = tid_f16_in, .y = tid_w, .out = tid_f16_out});
    builder_add_op(b, (Q16Op){.kind = Q16_OUTPUT, .x = tid_f16_out, .p = {0, 0, 0}});

    return builder_finalize(b, out_bytes);
}

static void test_multigraph_share_and_conflict(void) {
    /* 5a: Two small graphs with non-conflicting (relocatable into distinct blocks) VTCM layouts */
    TestImageBuilder b0, b1;
    uint32_t c0 = 0, c1 = 0, ib0 = 0, ib1 = 0;
    uint8_t *img0 = build_small_graph(&b0, 0x00000u, 2.0f, &c0, &ib0);
    uint8_t *img1 = build_small_graph(&b1, 0x00000u, 3.0f, &c1, &ib1);

    Q16Program progs[2];
    uint32_t bad = 0;
    assert(q16_program_open(&progs[0], img0, ib0, b0.h.constant_bytes, &bad) == Q16_OK);
    assert(q16_program_open(&progs[1], img1, ib1, b1.h.constant_bytes, &bad) == Q16_OK);

    const Q16Program *pptrs[2] = {&progs[0], &progs[1]};
    uint32_t toff0[16], toff1[16], ob0[4], ob1[4];
    Q16Residency res[2];
    q16_residency_plan(&progs[0], &res[0], toff0, 16u, ob0, 4u, 0u);
    q16_residency_plan(&progs[1], &res[1], toff1, 16u, ob1, 4u, 0u);
    assert(q16_residency_share(pptrs, res, 2u) == 1);
    assert(res[0].pinned_ops == 1u && res[1].pinned_ops == 1u);

    uint8_t *vtcm = calloc(1, Q16P_VTCM_BYTES);
    uint8_t *ex0_ref = calloc(1, 8192u), *ex1_ref = calloc(1, 8192u);
    uint8_t *ex0 = calloc(1, 8192u), *ex1 = calloc(1, 8192u);
    uint8_t *scratch = calloc(1, 8192u);
    uint8_t *cc0 = malloc(b0.h.constant_bytes), *cc1 = malloc(b1.h.constant_bytes);
    memcpy(cc0, b0.constants, b0.h.constant_bytes);
    memcpy(cc1, b1.constants, b1.h.constant_bytes);

    seed_input(ex0_ref, &progs[0]);
    seed_input(ex1_ref, &progs[1]);
    Q16Exec er0 = {&progs[0], vtcm, ex0_ref, scratch, b0.constants, NULL, NULL, NULL,
                   0, Q16_EXEC_NO_RESIDENCY, NULL, NULL, NULL, NULL, NULL};
    Q16Exec er1 = {&progs[1], vtcm, ex1_ref, scratch, b1.constants, NULL, NULL, NULL,
                   0, Q16_EXEC_NO_RESIDENCY, NULL, NULL, NULL, NULL, NULL};
    assert(run_program_full(&er0, 0) == Q16_OK);
    assert(run_program_full(&er1, 0) == Q16_OK);

    /* Run G0 cold -> G1 cold -> poison both constant pools -> Run G0 warm -> Run G1 warm */
    memset(vtcm, 0, Q16P_VTCM_BYTES);
    Q16Exec e0 = {&progs[0], vtcm, ex0, scratch, cc0, NULL, NULL, NULL, 0, 0u, NULL, NULL, NULL, NULL, &res[0]};
    Q16Exec e1 = {&progs[1], vtcm, ex1, scratch, cc1, NULL, NULL, NULL, 0, 0u, NULL, NULL, NULL, NULL, &res[1]};

    seed_input(ex0, &progs[0]);
    q16_residency_begin_run(res, 2u, 0u);
    assert(run_program_full(&e0, 0) == Q16_OK);
    q16_residency_end_run(res, 0u, Q16_OK);
    assert(res[0].staged == 1u);

    seed_input(ex1, &progs[1]);
    q16_residency_begin_run(res, 2u, 1u);
    assert(res[0].staged == 1u); /* disjoint: G1 did NOT evict G0! */
    assert(run_program_full(&e1, 0) == Q16_OK);
    q16_residency_end_run(res, 1u, Q16_OK);
    assert(res[0].staged == 1u && res[1].staged == 1u);

    memset(cc0 + c0, 0xA5, 2048u);
    memset(cc1 + c1, 0xA5, 2048u);
    seed_input(ex0, &progs[0]);
    q16_residency_begin_run(res, 2u, 0u);
    assert(res[0].staged == 1u && res[1].staged == 1u);
    assert(run_program_full(&e0, 0) == Q16_OK);
    q16_residency_end_run(res, 0u, Q16_OK);
    assert(memcmp(ex0 + 4096u, ex0_ref + 4096u, 4096u) == 0);

    seed_input(ex1, &progs[1]);
    q16_residency_begin_run(res, 2u, 1u);
    assert(res[0].staged == 1u && res[1].staged == 1u);
    assert(run_program_full(&e1, 0) == Q16_OK);
    q16_residency_end_run(res, 1u, Q16_OK);
    assert(memcmp(ex1 + 4096u, ex1_ref + 4096u, 4096u) == 0);

    /* 5b: Heavy overlapping graph G2 uses entire VTCM -> q16_residency_share returns 0,
     * and running G2 invalidates res[0].staged so switching back re-stages G0 cleanly! */
    TestImageBuilder b2;
    builder_init(&b2, 4096u, 8192u);
    const Qnn16Shape io_shape = {1, 8, 4, 32};
    builder_add_io(&b2, 0, io_shape, 0u);
    builder_add_io(&b2, 1, io_shape, 4096u);
    uint32_t g2_in = builder_add_direct(&b2, Q16_F32, io_shape, 0u, 4096u);
    uint32_t g2_full = builder_add_direct(&b2, Q16_F32, io_shape, 0u, Q16_VTCM_GRANULES * 2048u);
    builder_add_op(&b2, (Q16Op){.kind = Q16_ZERO, .out = g2_full});
    builder_add_op(&b2, (Q16Op){.kind = Q16_INPUT, .out = g2_in, .p = {0, 0, 0}});
    builder_add_op(&b2, (Q16Op){.kind = Q16_OUTPUT, .x = g2_in, .p = {0, 0, 0}});
    uint32_t ib2 = 0;
    uint8_t *img2 = builder_finalize(&b2, &ib2);
    Q16Program p2;
    assert(q16_program_open(&p2, img2, ib2, b2.h.constant_bytes, &bad) == Q16_OK);

    const Q16Program *pptrs_heavy[2] = {&progs[0], &p2};
    uint32_t toff2[16], ob2[4];
    Q16Residency res_heavy[2];
    q16_residency_plan(&progs[0], &res_heavy[0], toff0, 16u, ob0, 4u, 0u);
    q16_residency_plan(&p2, &res_heavy[1], toff2, 16u, ob2, 4u, 0u);
    assert(res_heavy[1].pinned_ops == 0u);
    assert(q16_residency_share(pptrs_heavy, res_heavy, 2u) == 0); /* standalone retained! */

    memcpy(cc0, b0.constants, b0.h.constant_bytes);
    memset(vtcm, 0, Q16P_VTCM_BYTES);
    Q16Exec eh0 = {&progs[0], vtcm, ex0, scratch, cc0, NULL, NULL, NULL, 0, 0u, NULL, NULL, NULL, NULL, &res_heavy[0]};
    Q16Exec eh2 = {&p2, vtcm, ex1, scratch, b2.constants, NULL, NULL, NULL, 0, 0u, NULL, NULL, NULL, NULL, NULL};

    seed_input(ex0, &progs[0]);
    q16_residency_begin_run(res_heavy, 2u, 0u);
    assert(run_program_full(&eh0, 0) == Q16_OK);
    q16_residency_end_run(res_heavy, 0u, Q16_OK);
    assert(res_heavy[0].staged == 1u);

    seed_input(ex1, &p2);
    q16_residency_begin_run(res_heavy, 2u, 1u);
    assert(res_heavy[0].staged == 0u); /* evicted by heavy G2! */
    assert(run_program_full(&eh2, 0) == Q16_OK);
    q16_residency_end_run(res_heavy, 1u, Q16_OK);

    /* Switching back to G0 re-stages cleanly and produces bit-exact output. */
    seed_input(ex0, &progs[0]);
    q16_residency_begin_run(res_heavy, 2u, 0u);
    assert(run_program_full(&eh0, 0) == Q16_OK);
    q16_residency_end_run(res_heavy, 0u, Q16_OK);
    assert(res_heavy[0].staged == 1u);
    assert(memcmp(ex0 + 4096u, ex0_ref + 4096u, 4096u) == 0);

    free(img2);
    free(cc1);
    free(cc0);
    free(scratch);
    free(ex1);
    free(ex0);
    free(ex1_ref);
    free(ex0_ref);
    free(vtcm);
    free(img1);
    free(img0);
    printf("PASS test_multigraph_share_and_conflict\n");
}

int main(void) {
    test_pin_skip_relocate_and_wake();
    test_tight_budget_and_fallbacks();
    test_multigraph_share_and_conflict();
    puts("PASS qnn16 residency unit suite");
    return 0;
}
