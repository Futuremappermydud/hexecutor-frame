/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX leaf for CONV_U16 (a16_conv_hmx.c). V75. QNN's hmx_v75_convhbh1x1_stride1 sequence,
 * decoded from libQnnHtpV75Skel.so and checked on the V75 ISS against the QAIRT x86 outputs
 * (bit-identical on all 262144 outputs of the swept u16 1x1 probe, also with split weights).
 *
 * r0 = A16ConvTile { a, w, fi, c, k, nb }:
 *   a[0..k)        activation tiles (2 KiB u16 Crouton blocks, VTCM), pair order
 *   w[n*k + 0..k)  weight tiles (1 KiB, VTCM) for output group n, pair order
 *   fi             Fi tables, 512 bytes per output group (two 256-byte bias tables)
 *   c[0..nb)       output tiles (2 KiB u16 Crouton blocks, VTCM), one per output group n
 * Per group: clear the accumulator, load the even-channel table (fi, slot 0) and the
 * odd-channel table (fi + 256, slot 1: address bit 0), accumulate the k pairs with
 * plain activation loads and dilated weight loads, convert the even channels
 * (acc(0x401)) and the odd channels (acc(0x120c)) and store the whole block.
 * Register use (caller-saved): r0 params, r1 a, r2 w cursor base, r3 fi cursor,
 * r4 c cursor, r5 k, r6 nb left, r7 w cursor, r8 a cursor, r9 fi + 257, r10 0x401,
 * r11 k left, r12/r13 tile addresses, r14 2047, r15 1023, r28 0, r1/r12 reused for 0x120c. */
    .text
    .globl a16_conv_tile
a16_conv_tile:
    { r1 = memw(r0+#0); r2 = memw(r0+#4) }
    { r3 = memw(r0+#8); r4 = memw(r0+#12) }
    { r5 = memw(r0+#16); r6 = memw(r0+#20) }
    { r14 = #2047; r15 = #1023; r28 = #0; r10 = #0x401 }
    { p0 = cmp.eq(r6,#0); if (p0.new) jumpr:nt r31 }
.Lb_n:
    { r7 = r2; r8 = r1; r11 = r5; r9 = add(r3,#257) }
    { mxclracc }
    { bias = mxmem2(r3) }
    { bias = mxmem2(r9) }
.Lb_k:
    { r12 = memw(r8++#4); r13 = memw(r7++#4) }
    { activation.ub = mxmem(r12,r14); weight.b = mxmem(r13,r15):dilate }
    { r11 = add(r11,#-1) }
    { p0 = cmp.gt(r11,#0); if (p0.new) jump:t .Lb_k }
    { r12 = memw(r4++#4); r13 = asl(r5,#2) }
    { cvt.uh = acc(r10):2x2 }
    { r9 = ##0x120c }
    { cvt.uh = acc(r9):2x2 }
    { mxmem(r12,r28) = cvt }
    { r2 = add(r2,r13); r3 = add(r3,#512); r6 = add(r6,#-1) }
    { p0 = cmp.gt(r6,#0); if (p0.new) jump:t .Lb_n }
    { jumpr r31 }
