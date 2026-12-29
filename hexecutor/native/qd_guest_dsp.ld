/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Guest-mode tensor engine linked into the safe tail of Valve's existing
 * 32 MiB dsp_service DMA buffer (0x1a28000..0x1aa8000, cached RWX TLB1
 * VA 0x88a28000). Requires no cdsp_mem kernel module or JTLB changes. */
ENTRY(resident_entry)
PHDRS { code PT_LOAD FLAGS(7); }
SECTIONS {
    . = 0x88a28000;
    .text : { KEEP(*(.text.resident_entry)) *(.text*) } :code
    .rodata : { KEEP(*(.rodata.hexecutor_features)) *(.rodata*) } :code
    .data : { *(.data*) *(.sdata*) } :code
    .bss : { *(.bss*) *(.sbss*) *(COMMON) } :code
    ASSERT(. <= 0x88aa8000, "guest engine exceeds its 512 KiB code region")
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
