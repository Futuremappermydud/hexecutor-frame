/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Q16P v1: a QAIRT 2.50 FP16 HTP graph lowered to a serial handler program.
 *
 * Offline lowering (hexecutor/offline/qnn16_program.py) records QNN's own
 * pool-1 (VTCM) placements, so tensors keep their QNN offsets inside the
 * 8 MiB VTCM window and no layout planning happens on the device. Pool-2
 * constants travel in a separate immutable pool and reach VTCM through
 * Q16_COPY, the program's form of ConvLayer.opt.weights_to_vtcm.
 *
 * Little-endian. No pointers, firmware addresses, model names or embedded
 * weights. External I/O is compact float32 NHWC in a host exchange area. */
#ifndef HEXECUTOR_QNN16_PROGRAM_H
#define HEXECUTOR_QNN16_PROGRAM_H
#include <stddef.h>
#include <stdint.h>
#include "qnn16.h"
#include "qnn16_hvx.h"
#ifdef __cplusplus
extern "C" {
#endif

#define Q16P_MAGIC 0x50363151u /* "Q16P" */
#define Q16P_VERSION 1u
#define Q16P_ARENA_VERSION 2u
#define Q16P_SPILL_VERSION 3u
#define Q16P_SPILL_MAX_BYTES 0x20000000u
/* Uncached DDR after the private scratch and before the VTCM backup. */
#define Q16P_LOW_SPILL_START 0x4000000u
#define Q16P_LOW_SPILL_END 0x6000000u
#define Q16P_EYE_SAFE_VTCM_BYTES 0x700000u
#ifdef Q16_EYE_SAFE
/* Eye-safe exclusive mode leases only [0x31000000, 0x31700000) so Valve's
 * eyetracking client keeps its VTCM at 0x31700000..~0x317d4600 untouched. */
#define Q16P_VTCM_BYTES Q16P_EYE_SAFE_VTCM_BYTES
#else
#define Q16P_VTCM_BYTES 0x800000u
#endif
/* The last VTCM tile is never placed by QNN; it holds the HMX completion store. */
#define Q16P_COMPLETION_OFFSET (Q16P_VTCM_BYTES - 2048u)
#define Q16_VTCM_GRANULE 2048u
#define Q16_VTCM_GRANULES (Q16P_COMPLETION_OFFSET / Q16_VTCM_GRANULE)
#define Q16_VTCM_BITMAP_WORDS ((Q16P_VTCM_BYTES / Q16_VTCM_GRANULE + 31u) / 32u)
#define Q16P_MAX_TENSORS 4096u
#define Q16P_MAX_OPS 4096u
#define Q16P_MAX_WORDS (1u << 20)
#define Q16P_MAX_IO 16u
#define Q16P_PROFILE_OFFSET 16384u
#define Q16P_PROFILE_CYCLES 2048u
#define Q16P_WIDE_PROFILE_CYCLES 1536u
#define Q16P_NONE 0xffffffffu

enum {
    Q16_COPY = 1,  /* out: direct tensor; p0 constant offset, p1 bytes */
    Q16_ZERO,      /* out */
    Q16_CONV1X1,   /* x, y weights, z Fi, out; p0 M, p1 K, p2 N, p3 tables, p4 word index of
                    * M*K input then M*N output VTCM block offsets */
    Q16_DW1X1,     /* x, y, z, out; p0 tables (t=544) */
    Q16_DW3X3,     /* x, y, z, out; p0 tables (t=514) */
    Q16_CONV3X3,   /* x, y, z, out; p0 tables, p1 packed input channels, p2 output channels; p3/p4 word
                    * index and count of dead VTCM blocks for HMX tile staging (0: none) */
    Q16_S2D,       /* x, out */
    Q16_DW3X3_S2,  /* x (space-to-depth, or pre-S2D when p2=1), y, z, out; p0 tables;
                    * p1 1: y holds only the diagonal, one 128-byte vector per (group, tap ky*3+kx); 0: QNN's Xwe tiles;
                    * p2 1: x is pre-S2D crouton input */
    Q16_IM2COL,    /* x float32 direct, out */
    Q16_INPUT,     /* out float32 direct; p0 slot, p1 y0, p2 x0 (int32) */
    Q16_OUTPUT,    /* x float32 direct or FP16; p0 slot, p1 y0, p2 x0 */
    Q16_FORMAT,    /* x, out */
    Q16_CAST_F32,  /* x FP16, out float32 direct */
    Q16_CAST_F16,  /* x float32 direct, out FP16 */
    Q16_MUL,       /* x, y (same shape or one element), out */
    Q16_MINMAX,    /* x, out; p0 low, p1 high (float32 bits) */
    Q16_SIGMOID,   /* x, out */
    Q16_RESHAPE,   /* x, out: same element count in NHWC order */
    Q16_CONCAT,    /* out; p0 axis, p1 word index of input tensor ids, p2 count */
    Q16_SLICE,     /* x, out; p0 axis, p1 start */
    Q16_SHUFFLE,   /* x, out; p0 groups */
    Q16_TRANSPOSE, /* x, out; p0..p3 source axis of each output axis */
    Q16_AVGPOOL,   /* x, out; p0 kernel, p1 stride (valid) */
    Q16_X2S,       /* x, out: 2x depth-to-space */
    Q16_ZAP,       /* p0 word index of VTCM block offsets, p1 count, p2 row start, p3 column start */
    Q16_PW1X1,     /* x, y, z, out; p0 tables, p1 packed input channels (not a multiple of 32) */
    Q16_SWISH,     /* x, out: x * sigmoid(x) */
    Q16_WELFORD_PARTIAL, /* x FP16, y float32 reciprocal counts, out float32 mean/M2; p0 1: y was checked
                          * offline to be 1 / (i + 1) for pixel i, so the closed form applies */
    Q16_CONV3X3_S2, /* x space-to-depth, y packed weights, z Fi, out; p0 tables, p1 input channels;
                     * p3/p4 staging blocks as Q16_CONV3X3 */
    Q16_WELFORD_MERGE, /* x/y float32 coefficients, p0 word index of p1 partial tensor ids */
    Q16_MOVE, /* x, out: copy equal-sized contiguous tensors */
    Q16_ADD_SWISH, /* two 32-channel halves of x are summed then SiLU */
    Q16_GROUP_MOMENTS, /* x partial, y/z merge coefficients, p0 gamma tensor, p1 inverse count, p2 epsilon, p3 group */
    Q16_DECIMATE, /* x, out; p0/p1 row/column strides */
    Q16_SLICE_F32, /* x, out; p0 channel start, contiguous NHWC float32 */
    Q16_INSTANCE_NORM, /* x, y moments, z interleaved half scale, p0 float32 bias */
    Q16_RESIZE_BILINEAR, /* x, out; p0..p3 float bits: y scale/offset, x scale/offset */
    Q16_SOFTMAX, /* x, out; softmax over channels */
    Q16_PW_SWISH, /* x, packed pointwise weights, five-table Fi, out; p0 input channels */
    Q16_REDUCE_SUM, /* x, out; sum dimensions reduced to one */
    Q16_RESIZE_NEAREST, /* x, out; p0/p1 source row/column offset at 2x */
    Q16_L2NORM, /* x, out; p0 axis, p1 epsilon (float32 bits): x / sqrt(max(sum of squares along the axis, epsilon)) */
    Q16_REDUCE_MEAN, /* x, out; as Q16_REDUCE_SUM, divided by the number of elements reduced */
    Q16_PW_TANH, /* x, packed pointwise weights, six-table Fi, out; p0 input channels, p1 float32 bits of the
                  * table-3 slope that stands for a convolution scale of 1 */
    Q16_AFFINE, /* x FP16, out FP16 or contiguous float32, same dims; p0 scale, p1 bias (float32 bits) */
    Q16_INPUT_U16, /* compact U16 out; p0 slot, p1/p2 y/x origin, p3 batch origin, p4 float scale, p5 zero point */
    Q16_OUTPUT_U16, /* U16 tile x; same parameters as Q16_INPUT_U16 */
    Q16_SLICE_U16, /* compact U16 x to compact U16 out, p0..p3 crop origin in NHWC order */
    Q16_SPILL_FILL, /* p0 first word, p1 transfer count, p2: 1 spill, 0 fill.
                     * Each word triple: VTCM byte offset, spill byte offset, byte count. */
    Q16_REARRANGE_U16, /* SHARP Crouton 1x577 <-> 8x76 spatial tile rows */
    Q16_MOMENTS_U16, /* SHARP U16 Crouton -> U32 sum and split U64 sum-of-squares planes */
    Q16_NORMVALS_U16, /* SHARP four moments tables: x/y/z/p0, p1 epsilon, p2..p4 scales (f32 bits) */
    Q16_NORMALIZE_U16, /* SHARP Crouton x/out, y normvals, z interleaved int16 gamma, p0 int32 beta */
    Q16_PW_XSB_U16, /* x/out Crouton, y packed int8 weights, z Fi, p0 scale, p1 zero, p2 Fi lane scales */
    Q16_LINCLIP_U16, /* x/out, p0 multiplier, p1 shift, p2/p3 input/output offsets, p4 fixed-point bias,
                      * p5 second rounding shift (0: none), applied before p3 */
    Q16_PACK_XPB_U16, /* compact U16 x -> Xpb 4K x 16N groups of signed low/high bytes */
    Q16_XPB_BIAS, /* x packed Xpb weights -> dense int32 biases correcting for p0 activation zero */
    Q16_XPB_FI, /* x dense int32 biases -> Fi; p0 first word of captured scale words */
    Q16_PW_XPB_U16, /* x/out Crouton, y packed split weights, z Fi, p0 scale, p1 zero point */
    Q16_SOFTMAX_U16, /* SHARP U16 Q0.16 softmax over 577 channels; p0 source scale (F32) */
    Q16_MUL_U16, /* Crouton x and channel-broadcast y; p0 multiplier, p1/p2 zero points, p3/p4 biases */
    Q16_ADD_U16, /* Crouton x/y/out; p0/p1 multipliers, p2 shift minus 1, p3 signed offset */
    Q16_GELU_U16, /* Crouton x/out; p0/p1 input/inverse output scales, p2/p3 zero points */
    Q16_TANH,   /* x, out FP16: tanh (2026-11-21, temporal skeleton GRU candidate) */
    Q16_FILL,   /* no tensors; every 2 KiB VTCM block at words[p0 .. p0+p1) set to the 16-bit pattern p2
                 * (QAIRT's DMA fill of shared zero-point padding blocks in quantized graphs) */
    /* W8A16 integer path: handlers in hexecutor/native/qnn_a16 (contracts in qnn_a16/a16.h). */
    Q16_CONV_U16,      /* x U16 Crouton, y int8 tiles (raw), z Fi (raw), out U16 Crouton; p0 kernel 1|3,
                        * p1 stride 1|2, p2 packed input channels, p3 packed output channels, p4 out zero point */
    Q16_MUL_EW_U16,    /* x, y, out same-shape U16 (all Crouton or all direct); p0..p4 as Q16_MUL_U16 */
    Q16_INPUT_PAD_U16, /* out direct U16; p0 slot, p1 y0, p2 x0 (int32, may be negative), p3 batch origin,
                        * p4 float32 scale bits, p5 zero point (also the fill value outside the input) */
    Q16_A16_END,
    /* W8A8 integer path: handlers in hexecutor/native/qnn_a8 (contracts in qnn_a8/a8.h). */
    Q16_INPUT_U8 = Q16_A16_END,
    Q16_OUTPUT_U8,
    Q16_FORMAT_U8,
    Q16_CONCAT_U8,
    Q16_SLICE_U8,
    Q16_S2D_U8,
    Q16_RESIZE_NEAREST_U8,
    Q16_ZAP_U8,
    Q16_CONV_U8,
    Q16_LINCLIP_U8,
    Q16_ADD_U8,
    Q16_MUL_U8,
    Q16_KIND_END
};
#define Q16_A16_FIRST Q16_CONV_U16
#define Q16_A8_FIRST Q16_INPUT_U8
/* Q16_U8: one byte per element; Crouton blocks are 8 rows x 8 columns x 32 channels. */
enum { Q16_F16 = 0, Q16_F32 = 1, Q16_RAW = 2, Q16_U16 = 3, Q16_U8 = 4 };
enum {
    Q16_OK = 0,
    Q16_HEADER,
    Q16_RANGE,
    Q16_SHAPE,
    Q16_OPERATOR,
    Q16_SCRATCH,
    Q16_CANCELLED
};

typedef struct {
    uint32_t magic, version, bytes, tensors, ops, words, inputs, outputs;
    uint32_t tensor_offset, op_offset, word_offset, io_offset;
    uint32_t constant_bytes, scratch_bytes, exchange_bytes, vtcm_bytes;
    uint8_t constant_sha256[32];
    uint32_t reserved[8]; /* v2+: [0] persistent arena bytes; v3: [1] separate DDR spill bytes */
} Q16Header; /* 128 bytes */

/* direct=1: contiguous NHWC at VTCM `offset`, `bytes` long; v2 direct=2:
 * contiguous in the persistent prefix of scratch at `offset`. Otherwise crouton
 * blocks: words[block_first .. +block_count) hold VTCM offsets in
 * [b][h/8][w/4][c/32] order of `full` ([b][h/8][w/8][c/32] for Q16_U8),
 * Q16P_NONE for an absent block. */
typedef struct {
    uint32_t direct, dtype, offset, bytes, block_first, block_count;
    Qnn16Shape dims, full, padding;
    uint32_t reserved[2];
} Q16Tensor; /* 80 bytes */

/* External float32 tensor: compact NHWC at `offset` in the exchange area. reserved[0] of an output may be
 * Q16_IO_RAW_U16: the output is then written only by Q16_OUTPUT_U16 ops, as the raw U16 codes (2 bytes per
 * element, `bytes` = elements * 2); the host dequantizes ((code - zero point) * scale, the ops' p5/p4). */
typedef struct {
    Qnn16Shape dims;
    uint32_t offset, bytes, reserved[2];
} Q16Io; /* 32 bytes */
#define Q16_IO_RAW_U16 1u
/* reserved[0] of an output may instead be Q16_IO_RAW_F16: written only by Q16_OUTPUT ops from FP16 tensors, as
 * raw binary16 (2 bytes per element, `bytes` = elements * 2); the host widens to float32. */
#define Q16_IO_RAW_F16 2u

typedef struct {
    uint32_t kind, x, y, z, out, p[11];
} Q16Op; /* 64 bytes */

typedef struct {
    const Q16Header *header;
    const Q16Tensor *tensors;
    const Q16Op *ops;
    const uint32_t *words;
    const Q16Io *io; /* inputs, then outputs */
} Q16Program;

/* Structural validation shared by the host preflight and the DSP. Checks
 * every range against the image, VTCM, constant pool, exchange area and
 * scratch area, and every operation against its handler's contract. */
uint32_t q16_program_open(Q16Program *, const void *image, uint32_t image_bytes,
                          uint32_t constant_bytes, uint32_t *bad_op);
uint32_t q16_tensor_elements(const Q16Tensor *);
/* Logical scratch bytes an operation needs (validated against scratch_bytes). */
uint32_t q16_op_scratch(const Q16Program *, const Q16Op *);

/* Execution context. vtcm/exchange/scratch/constants are mapped addresses. */
typedef struct Q16Exec Q16Exec;
typedef struct Q16A8LutCache Q16A8LutCache;
typedef void (*Q16Conv1x1Fn)(const Qnn16Conv1x1 *);
typedef void (*Q16FinishFn)(void *completion_tile);
/* Runs task(ctx, part, parts) for every part and joins; NULL runs one part. */
typedef void (*Q16Task)(void *ctx, uint32_t part, uint32_t parts);
typedef void (*Q16ParallelFn)(Q16Task task, void *ctx);
typedef struct Q16InputCache {
    const Q16Op *source;
    uint8_t *data;
    uint32_t ready;
    struct Q16InputCache *next;
} Q16InputCache;
typedef struct {
    uint8_t **slots; /* staging slots, followed by HMX output pointers */
    const uint16_t *partial; /* flattened output block indices that need a copy */
    uint32_t partial_count;
} Q16ConvTilePlan;
int q16_conv_tile_plan(const Q16Program *, const Q16Op *, uint32_t block_width, uint8_t *vtcm, Q16ConvTilePlan *,
                      uint8_t **slots, uint32_t capacity, uint16_t *partial, uint32_t partial_capacity,
                      uint32_t *used_slots);
#ifdef __hexagon__
#define Q16_PW_SECTION __attribute__((section(".q16_pointwise")))
#define Q16_PW_SECTION_NOINLINE __attribute__((section(".q16_pointwise"), noinline))
#else
#define Q16_PW_SECTION
#define Q16_PW_SECTION_NOINLINE
#endif

typedef struct Q16Residency {
    uint32_t *tensor_offset; /* [tensor_count]: VTCM offset per tensor (NULL: original offset) */
    uint32_t *op_pinned;     /* [op_words]: 1 bit per pinned Q16_COPY op */
    uint32_t tensor_count;
    uint32_t op_words;
    uint32_t pinned_blocks[Q16_VTCM_BITMAP_WORDS]; /* 2 KiB VTCM blocks holding pinned weights */
    uint32_t write_blocks[Q16_VTCM_BITMAP_WORDS];  /* 2 KiB VTCM blocks written by a run */
    uint32_t pinned_ops;     /* count of pinned Q16_COPY ops */
    uint32_t inplace_ops;    /* pinned Q16_COPY ops kept at original VTCM offset */
    uint32_t relocated_ops;  /* pinned Q16_COPY ops relocated into free VTCM blocks */
    uint32_t pinned_bytes;   /* sum of p[1] bytes across pinned Q16_COPY ops */
    uint32_t vtcm_bytes;     /* VTCM block bytes occupied by pinned weights */
    uint32_t staged;         /* 1 once staged in current wake; 0 after wake/clobber */
    uint32_t budget_bytes;   /* max VTCM bytes allowed for pinning (0: all free VTCM) */
    uint32_t valid;          /* 1 once write_blocks/plan is initialized */
} Q16Residency;

struct Q16Exec {
    const Q16Program *program;
    uint8_t *vtcm;
    uint8_t *exchange;
    uint8_t *scratch;
    const uint8_t *constants;
    Q16Conv1x1Fn conv1x1; /* HMX leaf on the DSP, a reference on hosts */
    Q16FinishFn finish;   /* drains the matrix unit before other readers; may be NULL */
    Q16ParallelFn parallel;
    uint32_t matrix_ops;
    uint32_t flags; /* Q16_EXEC_* */
    uint8_t *spill; /* v3 scratch backing, disjoint from VTCM and constants */
    Q16InputCache *input_cache; /* optional, reset for each inference */
    Q16A8LutCache *a8_luts; /* optional, one resident command thread owns it */
    const void *const *conv_placement; /* optional, indexed by op, type follows its kind */
    Q16Residency *residency; /* optional, dynamic VTCM weight residency & per-wake staged state */
};
/* Use the float32 gather/compute/scatter path even where an HVX tile form exists. */
#define Q16_EXEC_NO_TILE 1u
/* Bypass dynamic VTCM weight residency and run all Q16_COPY ops normally. */
#define Q16_EXEC_NO_RESIDENCY 2u

static inline int q16_residency_op_pinned(const Q16Residency *r, uint32_t op) {
    return r && r->op_pinned && (op >> 5) < r->op_words &&
           ((r->op_pinned[op >> 5] >> (op & 31u)) & 1u) != 0;
}
static inline uint32_t q16_tensor_vtcm_offset(const Q16Exec *e, uint32_t id) {
    const Q16Residency *r = (e->flags & Q16_EXEC_NO_RESIDENCY) ? NULL : e->residency;
    return (r && r->tensor_offset && id < r->tensor_count) ? r->tensor_offset[id]
                                                           : e->program->tensors[id].offset;
}
/* Plans dynamic VTCM weight residency for one opened program. */
void q16_residency_plan(const Q16Program *p, Q16Residency *r, uint32_t *tensor_offsets,
                        uint32_t offset_cap, uint32_t *op_bits, uint32_t op_bit_cap,
                        uint32_t budget_bytes);
/* Attempts joint disjoint residency across multiple programs in a session; returns 1 if adopted. */
int q16_residency_share(const Q16Program *const *programs, Q16Residency *res, uint32_t count);
/* Invalidates any other program whose pinned weights are overwritten by `active`. */
void q16_residency_begin_run(Q16Residency *res, uint32_t count, uint32_t active);
/* Marks `active` staged on clean completion, or unstaged on error. */
void q16_residency_end_run(Q16Residency *res, uint32_t active, uint32_t error);
/* Clears staged flags across all programs at the start of a new DSP wake. */
void q16_residency_reset_wake(Q16Residency *res, uint32_t count);
/* Run one operation. Returns Q16_OK or an error code. */
uint32_t q16_exec_op(Q16Exec *, uint32_t op);
/* Run the consecutive Q16_COPY operations starting at `op` (at most 64) as one
 * job split over the workers, or serially if destinations overlap; *ran
 * receives how many ran. Equivalent to q16_exec_op on each in order. */
uint32_t q16_exec_copies(Q16Exec *, uint32_t op, uint32_t *ran);
/* Checks whether a validated fill is large and covers consecutive VTCM blocks. */
int q16_dense_fill_ok(const Q16Program *, const Q16Op *);
/* Runs the operation at `op`, or the run of consecutive operations from it that
 * q16_exec_copies or the batched tile forms take as one job (see exec.c).
 * *ran receives how many operations ran; the result equals q16_exec_op on each in order. */
uint32_t q16_pointwise_plan(const Q16Program *, uint8_t *);
#define Q16_S2D_RUN 64u
#define Q16_S2D_RUN_MAX 16u
#define Q16_CONV_GROUP_RUN 128u
#define Q16_CONV_GROUP_MAX 12u
uint32_t q16_s2d_plan(const Q16Program *, uint8_t *);
/* res (optional): pinned weight blocks are never used for dynamic staging, and the
 * blocks it assigns join res->write_blocks so other graphs' pins are invalidated. */
uint32_t q16_conv_group_plan(const Q16Program *, void *const *, uint8_t *, uint8_t *vtcm,
                             uint8_t *scratch, uint32_t scratch_bytes, Q16Residency *res);

uint32_t q16_exec_run(Q16Exec *, uint32_t op, uint32_t *ran);
/* Portable reference for Q16_CONV1X1 (float accumulation; reference.c, hosts only). */
void q16_conv1x1_reference(const Qnn16Conv1x1 *);

#ifdef __cplusplus
}
#endif
#endif
