/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Integer graphs on the Hexagon simulator: native/tensor/u8.c on HMX against the portable
 * hx_execute_op(), every byte including padding channels.
 * Arguments: SHARD SHARDS CASES runs a slice of the random cases. With IMAGE CONSTANTS INPUTS OUTPUTS,
 * runs that graph once (raw inputs concatenated in, raw outputs concatenated out, for the caller to
 * compare with the CPU reference) and prints the simulated cycles of each operator. */
#include "../native/tensor/graph.h"
#include "../native/tensor/u8.h"
#include <hexagon_standalone.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t seed = 1, workers = 3;
static uint32_t rnd(uint32_t n) {
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % n;
}
static uint64_t pcycles(void) {
    uint64_t c;
    __asm__ volatile("r0 = #0x52\n\ttrap0(#0x0)\n\t%0 = combine(r1,r0)" : "=r"(c) : : "r0", "r1");
    return c;
}
/* Workers run one after another; `spent` is what the slowest of them would take. */
static uint64_t spent;
static void parallel(const HxU8Job *job) {
    uint64_t slowest = 0;
    for (uint32_t part = 0; part < workers; part++) {
        const uint64_t t = pcycles();
        hx_u8_job(job, part, workers);
        const uint64_t d = pcycles() - t;
        slowest = d > slowest ? d : slowest;
        spent -= d;
    }
    spent += slowest;
}

typedef struct {
    HxHeader h;
    HxTensor t[4];
    HxOp op[2];
    uint32_t io[4];
} Image;
static uint32_t pad32(uint32_t c) { return (c + 31u) & ~31u; }

static int compare(const HxGraph *g, uint32_t tensor, const uint8_t *reference, uint8_t *got, const char *what) {
    const HxTensor *t = &g->tensors[tensor];
    const uint32_t bytes = t->h * t->w * t->stride;
    memset(got, 0xa5, ((bytes + 127u) & ~127u) + 128u);
    hx_u8_export(g, tensor, got, parallel);
    for (uint32_t i = 0; i < bytes; i++)
        if (got[i] != reference[i]) {
            printf("FAIL %s: byte %u (y %u x %u c %u) got %u want %u\n", what, (unsigned)i,
                   (unsigned)(i / t->stride / t->w), (unsigned)(i / t->stride % t->w),
                   (unsigned)(i % t->stride), got[i], reference[i]);
            return 1;
        }
    for (uint32_t i = (bytes + 127u) & ~127u; i < ((bytes + 127u) & ~127u) + 128u; i++)
        if (got[i] != 0xa5) {
            printf("FAIL %s: export wrote past the tensor\n", what);
            return 1;
        }
    return 0;
}

/* conv, or conv then concat of its output with the second input. */
static int random_case(uint32_t base, uint32_t id) {
    seed = 7919u * id + 17u;
    static uint8_t *constants, *reference, *in, *got;
    if (!constants) {
        constants = memalign(128, 0x180000);
        reference = memalign(128, 0x100000);
        in = memalign(128, 0x80000);
        got = memalign(128, 0x80000);
    }
    Image m;
    memset(&m, 0, sizeof m);
    const uint32_t k = rnd(5) ? 3 : 1, s = k == 3 ? 1 + rnd(2) : 1, one = rnd(4) == 0, joined = rnd(4) == 0;
    const uint32_t top = k == 3 ? rnd(2) : 0, left = k == 3 ? rnd(2) : 0;
    const uint32_t large = id % 8u == 7u; /* the reference is slow here: most cases stay small */
    const uint32_t h = 3 + rnd(large ? 24 : 16), w = 3 + rnd(large ? 27 : 18),
                   ci = one ? 1 : 1 + rnd(large ? 150 : 70), co = 1 + rnd(large ? 100 : 70);
    /* Any output whose last window starts inside the input. */
    const uint32_t oh = 1 + (h + top - 1) / s - rnd(2) * (h > 6), ow = 1 + (w + left - 1) / s - rnd(2) * (w > 6);
    const uint32_t groups = one ? 1 : pad32(ci) / 32, nb = pad32(co) / 32, tile = k * k;
    m.t[0] = (HxTensor){0, h, w, ci, one ? 1 : pad32(ci), {{0, 0, HX_DTYPE_UINT8}}};
    m.t[1] = (HxTensor){0, oh, ow, joined ? nb * 32 : co, nb * 32, {{0, 0, HX_DTYPE_UINT8}}};
    m.t[2] = (HxTensor){0, oh, ow, 1 + rnd(70), 0, {{0, 0, HX_DTYPE_UINT8}}};
    m.t[2].stride = pad32(m.t[2].c);
    m.t[3] = (HxTensor){0, oh, ow, nb * 32 + m.t[2].c, nb * 32 + m.t[2].stride, {{0, 0, HX_DTYPE_UINT8}}};
    const uint32_t tensors = joined ? 4 : 2, ops = joined ? 2 : 1;
    uint32_t arena = 0;
    for (uint32_t i = 0; i < tensors; i++) {
        m.t[i].offset = arena;
        arena += hx_tensor_bytes(&m.t[i]);
    }
    const uint32_t wbytes = tile * groups * nb * 1024u, pool = wbytes + nb * 256u;
    if (pool > 0x180000u || arena > 0x100000u)
        return 0;
    const uint32_t style = rnd(4); /* 0: extreme weights and codes; 1: any multiplier; else calibrated */
    for (uint32_t i = 0; i < wbytes; i++) {
        const uint32_t c = i / (tile * 1024u) % groups * 32u + i % 1024u / 128u * 4u + i % 4u;
        const uint32_t n = i / (tile * groups * 1024u) * 32u + i % 128u / 4u;
        constants[i] = c < ci && n < co ? (style ? (uint8_t)rnd(256) : rnd(2) ? 0x80 : 0x7f) : 0;
    }
    uint32_t *table = (uint32_t *)(constants + wbytes);
    for (uint32_t n = 0; n < nb; n++, table += 64)
        for (uint32_t j = 0; j < 32; j++) {
            /* Calibrated: about +-6 deviations of random weights cover the output range. */
            const uint32_t sum = tile * ci;
            uint32_t e = 17;
            while (e > 9 && (16u >> (17u - e)) * (16u >> (17u - e)) * sum > 64u)
                e--;
            if (style == 1)
                e = 1 + rnd(20);
            table[j] = rnd(1024) | e << 10 | rnd(2) << 31 | rnd(2) << 22;
            const int32_t room = 0x7fffffff - (int32_t)(tile * groups * 32u * 32640u);
            int32_t bias = (int32_t)rnd(1u << 21) - (1 << 20);
            if (style == 1 && rnd(4) == 0)
                bias = rnd(2) ? room : -room;
            table[32 + j] = (uint32_t)bias;
        }
    const uint32_t lo = rnd(3) ? 0 : rnd(120), hi = rnd(3) ? 255 : 130 + rnd(126);
    m.op[0] = (HxOp){HX_CONV_U8, 0, HXFG_NONE, HXFG_NONE, 1,
                     {k, k, s, s, top, left, 0, wbytes, lo | hi << 8, rnd(2) ? rnd(256) : 0, 0}};
    m.op[1] = (HxOp){HX_CONCAT, 1, 2, HXFG_NONE, 3, {2}};
    m.h = (HxHeader){.magic = HXFG_MAGIC, .version = 1, .tensors = tensors, .ops = ops,
                     .inputs = joined ? 2 : 1, .outputs = 1, .arena_bytes = arena, .constant_bytes = pool};
    /* Pack the tables behind the header. */
    static uint32_t image[256];
    uint8_t *at = (uint8_t *)image;
    m.h.tensor_offset = 256;
    m.h.op_offset = 256 + tensors * 32;
    m.h.io_offset = m.h.op_offset + ops * 64;
    m.h.bytes = m.h.io_offset + (m.h.inputs + 1) * 4;
    memcpy(at, &m.h, 256);
    memcpy(at + 256, m.t, tensors * 32);
    memcpy(at + m.h.op_offset, m.op, ops * 64);
    const uint32_t io[3] = {0, joined ? 2 : 1, 3};
    memcpy(at + m.h.io_offset, io, (m.h.inputs + 1) * 4);
    HxGraph cpu, dsp;
    memset(&cpu, 0, sizeof cpu);
    memset(&dsp, 0, sizeof dsp);
    uint32_t bad;
    const uint32_t error = hx_graph_open(&cpu, image, m.h.bytes, constants, pool, reference, arena, &bad);
    if (error || hx_graph_open(&dsp, image, m.h.bytes, constants, pool, (void *)base, arena, &bad)) {
        printf("FAIL case %u: open %u at op %u\n", (unsigned)id, (unsigned)error, (unsigned)bad);
        return 1;
    }
    char what[160];
    snprintf(what, sizeof what, "case %u k%u s%u pad %u,%u in %ux%ux%u out %ux%ux%u style %u join %u",
             (unsigned)id, (unsigned)k, (unsigned)s, (unsigned)top, (unsigned)left, (unsigned)h, (unsigned)w,
             (unsigned)ci, (unsigned)oh, (unsigned)ow, (unsigned)co, (unsigned)style, (unsigned)joined);
    memset((void *)base, 0x5a, arena);
    /* Either all of the scratch, or the least the contract promises. */
    uint32_t need = ((arena + 2047u) & ~2047u) + (uint32_t)hx_u8_workspace(&dsp, &dsp.ops[0]);
    if (need > 0x700000u || !hx_u8_begin(&dsp, (uint8_t *)base + (rnd(2) ? 0x700000u : need))) {
        printf("FAIL %s: scratch\n", what);
        return 1;
    }
    for (uint32_t i = 0; i < m.h.inputs; i++) {
        const HxTensor *t = &cpu.tensors[cpu.io[i]];
        const uint32_t sparse = rnd(2);
        for (uint32_t j = 0; j < t->h * t->w * t->stride; j++)
            in[j] = t->stride == 1 || j % t->stride < t->c ? (sparse && rnd(2) ? 0 : rnd(4) ? rnd(256) : 255) : 0;
        memcpy(reference + t->offset, in, hx_tensor_bytes(t));
        hx_u8_import(&dsp, dsp.io[i], in, parallel);
    }
    for (uint32_t i = 0; i < ops; i++) {
        hx_execute_op(&cpu, i, 0, 1);
        hx_u8_op(&dsp, i, parallel);
        if (compare(&dsp, dsp.ops[i].out, reference + cpu.tensors[cpu.ops[i].out].offset, got, what))
            return 1;
    }
    /* Inputs survive: no store left its tensor. */
    for (uint32_t i = 0; i < m.h.inputs; i++)
        if (compare(&dsp, dsp.io[i], reference + cpu.tensors[cpu.io[i]].offset, got, "input after the run"))
            return 1;
    return 0;
}

static uint8_t *load(const char *path, uint32_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    *bytes = (uint32_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = memalign(128, *bytes + 128u);
    if (p && fread(p, 1, *bytes, f) != *bytes)
        p = NULL;
    fclose(f);
    return p;
}
static int run_file(uint32_t base, char **argv) {
    uint32_t image_bytes, constant_bytes, in_bytes, bad;
    uint8_t *image = load(argv[0], &image_bytes), *constants = load(argv[1], &constant_bytes),
            *in = load(argv[2], &in_bytes);
    HxGraph g;
    memset(&g, 0, sizeof g);
    if (!image || !constants || !in ||
        hx_graph_open(&g, image, image_bytes, constants, constant_bytes, (void *)base, 0x600000, &bad) ||
        !hx_graph_is_u8(&g) || !hx_u8_begin(&g, (uint8_t *)base + HX_U8_VTCM_BYTES)) {
        printf("FAIL cannot open the graph\n");
        return 1;
    }
    uint8_t *padded = memalign(128, 0x400000), *raw = malloc(0x400000);
    uint64_t total = 0;
    uint32_t at = 0;
    for (uint32_t i = 0; i < g.header->inputs; i++) {
        const HxTensor *t = &g.tensors[g.io[i]];
        hx_pack(padded, in + at, t);
        at += hx_tensor_elements(t);
        spent = 0;
        const uint64_t t0 = pcycles();
        hx_u8_import(&g, g.io[i], padded, parallel);
        total += pcycles() - t0 + spent;
    }
    printf("import %llu\n", (unsigned long long)total);
    for (uint32_t i = 0; i < g.header->ops; i++) {
        spent = 0;
        const uint64_t t0 = pcycles();
        hx_u8_op(&g, i, parallel);
        const uint64_t d = pcycles() - t0 + spent;
        total += d;
        printf("op %u kind %u cycles %llu\n", (unsigned)i, (unsigned)g.ops[i].kind, (unsigned long long)d);
    }
    FILE *f = fopen(argv[3], "wb");
    for (uint32_t i = 0; f && i < g.header->outputs; i++) {
        const uint32_t id = g.io[g.header->inputs + i];
        const HxTensor *t = &g.tensors[id];
        spent = 0;
        const uint64_t t0 = pcycles();
        hx_u8_export(&g, id, padded, parallel);
        total += pcycles() - t0 + spent;
        hx_unpack(raw, padded, t);
        fwrite(raw, 1, hx_tensor_elements(t), f);
    }
    if (!f || fclose(f))
        return 1;
    printf("PASS graph ran, %llu cycles with %u workers\n", (unsigned long long)total, (unsigned)workers);
    return 0;
}

int main(int argc, char **argv) {
    const uint32_t base = __rdcfg(__vtcm_base) << 16;
    for (uint32_t i = 0; i < 0x800000; i += 4096)
        add_translation((void *)(base + i), (void *)(base + i), 6);
    __asm__ volatile("r1=ssr\n r1=setbit(r1,#26)\n ssr=r1\n isync" : : : "r1");
    if (argc == 5)
        return run_file(base, argv + 1);
    const uint32_t shard = argc > 1 ? (uint32_t)atoi(argv[1]) : 0, shards = argc > 2 ? (uint32_t)atoi(argv[2]) : 1,
                   cases = argc > 3 ? (uint32_t)atoi(argv[3]) : 96;
    uint32_t done = 0;
    for (uint32_t id = shard; id < cases; id += shards, done++) {
        workers = id % 3u == 2u ? 4u : 3u;
        if (random_case(base, id))
            return 1;
    }
    printf("PASS integer graphs, %u cases\n", (unsigned)done);
    return 0;
}
