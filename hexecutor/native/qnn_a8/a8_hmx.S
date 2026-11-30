/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX leaf for CONV_U8 (a8_conv_hmx.c). V75. */
    .text

/* r0 = A8ConvTile { a, w, fi, c, k, nb }:
 *   a[0..k)        activation tiles (2 KiB u8 Crouton blocks, VTCM), pair order
 *   w[n*k + 0..k)  weight tiles (1 KiB, VTCM) for output group n, pair order
 *   fi             Fi tables, 256 bytes per output group (bias = mxmem2)
 *   c[0..nb)       output tiles (2 KiB, VTCM), one per output group n
 * For each group: clear the accumulator, load the bias table, accumulate the k
 * activation/weight pairs, convert with cvt.ub = acc (rounding from the Fi table)
 * and store the block. Pointers are read with scalar loads (cursor arrays).
 * Activation loads and the output store use the crouton mode (:cm): the u8 Crouton
 * layout (byte p*32+c, p = y*8+x) is the one the HMX reads and writes in that mode.
 * Register use (caller-saved): r0 params, r1 a, r2 w cursor base, r3 fi cursor,
 * r4 c cursor, r5 k, r6 nb left, r7 w cursor, r8 a cursor, r11 k left,
 * r12/r13 tile addresses, r14 2047, r15 1023, r28 0. */
    .globl a8_conv_tile
a8_conv_tile:
    { r1 = memw(r0+#0); r2 = memw(r0+#4) }
    { r3 = memw(r0+#8); r4 = memw(r0+#12) }
    { r5 = memw(r0+#16); r6 = memw(r0+#20) }
    { r14 = #2047; r15 = #1023; r28 = #0 }
    { p0 = cmp.eq(r6,#0); if (p0.new) jumpr:nt r31 }
.La_n:
    { r7 = r2; r8 = r1; r11 = r5 }
    { mxclracc }
    { bias = mxmem2(r3) }
.La_k:
    { r12 = memw(r8++#4); r13 = memw(r7++#4) }
    { activation.ub = mxmem(r12,r14):cm; weight.b = mxmem(r13,r15) }
    { r11 = add(r11,#-1) }
    { p0 = cmp.gt(r11,#0); if (p0.new) jump:t .La_k }
    { r12 = memw(r4++#4); r13 = asl(r5,#2) }
    { cvt.ub = acc(r28) }
    { mxmem(r12,r28):cm = cvt }
    { r2 = add(r2,r13); r3 = add(r3,#256); r6 = add(r6,#-1) }
    { p0 = cmp.gt(r6,#0); if (p0.new) jump:t .La_n }
    { jumpr r31 }
