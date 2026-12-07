/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* HMX leaf for CONV_U16 (a16_conv_hmx.c). V75. QNN's hmx_v75_convhbh1x1_stride1 sequence,
 * decoded from libQnnHtpV75Skel.so and checked on the V75 ISS against the QAIRT x86 outputs
 * (bit-identical on all 262144 outputs of the swept u16 1x1 probe, also with split weights).
 *
 * r0 = A16ConvTile { a, w, fi, c, k, nb, w_pair_step, w_group_step }:
 *   a[0..k)        activation tiles (2 KiB u16 Crouton blocks, VTCM), pair order
 *   w             weight tiles (1 KiB, VTCM), with byte strides per pair and group
 *   fi             Fi tables, 512 bytes per output group (two 256-byte bias tables)
 *   c[0..nb)       output tiles (2 KiB u16 Crouton blocks, VTCM), one per output group n
 * Per group: clear the accumulator, load the even-channel table (fi, slot 0) and the
 * odd-channel table (fi + 256, slot 1: address bit 0), accumulate the k pairs with
 * plain activation loads and dilated weight loads, convert the even channels
 * (acc(0x401)) and the odd channels (acc(0x120c)) and store the whole block.
 * Register use (caller-saved): r0 params, r1 a, r2 weight group base, r3 fi cursor,
 * r4 c cursor, r5 k, r6 nb left, r7 w cursor, r8 a cursor, r9 fi + 257, r10 0x401,
 * r11 weight pair stride, r12 activation address, r13 weight group stride, r14 2047, r15 1023, r28 0. */
    .text
    .globl a16_conv_tile
a16_conv_tile:
    { r1 = memw(r0+#0); r2 = memw(r0+#4) }
    { r3 = memw(r0+#8); r4 = memw(r0+#12) }
    { r5 = memw(r0+#16); r6 = memw(r0+#20) }
    { r14 = #2047; r15 = #1023; r28 = #0; r10 = #0x401 }
    { p0 = cmp.eq(r6,#0); if (p0.new) jumpr:nt r31 }
    { r11 = memw(r0+#24); r13 = memw(r0+#28) }
.Lb_n:
    { r7 = r2; r8 = r1; r9 = add(r3,#257) }
    { mxclracc }
    { bias = mxmem2(r3) }
    { bias = mxmem2(r9) }
    loop0(.Lb_k,r5)
.Lb_k:
    { r12 = memw(r8++#4) }
    { activation.ub = mxmem(r12,r14); weight.b = mxmem(r7,r15):dilate; r7 = add(r7,r11) }:endloop0
    { r12 = memw(r4++#4) }
    { cvt.uh = acc(r10):2x2 }
    { r9 = ##0x120c }
    { cvt.uh = acc(r9):2x2 }
    { mxmem(r12,r28) = cvt }
    { r2 = add(r2,r13); r3 = add(r3,#512); r6 = add(r6,#-1) }
    { p0 = cmp.gt(r6,#0); if (p0.new) jump:t .Lb_n }
    { jumpr r31 }
