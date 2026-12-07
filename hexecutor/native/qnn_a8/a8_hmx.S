/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX leaf for CONV_U8 (a8_conv_hmx.c). V75. */
    .text

/* r0 = A8ConvTile { a, w, fi, c, k, nb, w_pair_step, w_group_step }:
 *   a[0..k)        activation tiles (2 KiB u8 Crouton blocks, VTCM), pair order
 *   w             weight tiles (1 KiB, VTCM), with byte strides per pair and group
 *   fi             Fi tables, 256 bytes per output group (bias = mxmem2)
 *   c[0..nb)       output tiles (2 KiB, VTCM), one per output group n
 * For each group: clear the accumulator, load the bias table, accumulate the k
 * activation/weight pairs, convert with cvt.ub = acc (rounding from the Fi table)
 * and store the block.
 * Activation loads and the output store use the crouton mode (:cm): the u8 Crouton
 * layout (byte p*32+c, p = y*8+x) is the one the HMX reads and writes in that mode.
 * Register use (caller-saved): r0 params, r1 a, r2 weight group base, r3 fi cursor,
 * r4 c cursor, r5 k, r6 nb left, r7 w cursor, r8 a cursor, r11 weight pair stride,
 * r12 activation address, r13 weight group stride, r14 2047, r15 1023, r28 0. */
    .globl a8_conv_tile
a8_conv_tile:
    { r1 = memw(r0+#0); r2 = memw(r0+#4) }
    { r3 = memw(r0+#8); r4 = memw(r0+#12) }
    { r5 = memw(r0+#16); r6 = memw(r0+#20) }
    { r14 = #2047; r15 = #1023; r28 = #0 }
    { p0 = cmp.eq(r6,#0); if (p0.new) jumpr:nt r31 }
    { r11 = memw(r0+#24); r13 = memw(r0+#28) }
.La_n:
    { r7 = r2; r8 = r1 }
    { mxclracc }
    { bias = mxmem2(r3) }
    loop0(.La_k,r5)
.La_k:
    { r12 = memw(r8++#4) }
    { activation.ub = mxmem(r12,r14):cm; weight.b = mxmem(r7,r15); r7 = add(r7,r11) }:endloop0
    { r12 = memw(r4++#4) }
    { cvt.ub = acc(r28) }
    { mxmem(r12,r28):cm = cvt }
    { r2 = add(r2,r13); r3 = add(r3,#256); r6 = add(r6,#-1) }
    { p0 = cmp.gt(r6,#0); if (p0.new) jump:t .La_n }
    { jumpr r31 }
