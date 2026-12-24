/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 HSgod & Prism5 Contributors
 *
 * Page-congruent (16 KiB) PS5 PIE linker script for the injectable in-process
 * GPU module (prism5_module.elf), satisfying ps5-native-tool's SCE module
 * converter invariants:
 *   - .text executable starting at VA 0x0 (file offset >= 0x4000)
 *   - RO segment starting at page-aligned .eh_frame_hdr / .eh_frame
 *   - RELRO segment containing init/fini arrays, .data.rel.ro, .got, .got.plt
 *     with 4 KiB trailing slack for SCE process_parameters + parameter blocks
 *   - DATA segment starting at page-aligned .dynamic followed by .data & .bss
 *   - ELF dynamic metadata placed separately after DATA (rebuilt by ps5-native-tool)
 */

ENTRY(module_start)

PHDRS
{
    text     PT_LOAD     FLAGS(5); /* R | X */
    ro       PT_LOAD     FLAGS(4); /* R */
    eh_frame PT_GNU_EH_FRAME FLAGS(4);
    relro    PT_LOAD     FLAGS(6); /* R | W (converted to RELRO by SCE writer) */
    data     PT_LOAD     FLAGS(6); /* R | W */
    dynamic  PT_DYNAMIC  FLAGS(6);
    meta     PT_LOAD     FLAGS(4); /* ELF dynstr/dynsym/rela (replaced by SCE NIDs) */
}

SECTIONS
{
    . = 0x0;

    .text : ALIGN(0x10) {
        PROVIDE(__executable_start = .);
        *(.text .text.*)
        *(.gnu.linkonce.t.*)
        PROVIDE(__etext = .);
        PROVIDE(_etext = .);
        PROVIDE(etext = .);
    } :text

    .plt : ALIGN(0x10) {
        *(.plt)
        *(.plt.*)
    } :text

    . = ALIGN(0x4000);

    .eh_frame_hdr : ALIGN(4) {
        PROVIDE(__eh_frame_hdr_start = .);
        *(.eh_frame_hdr)
        *(.eh_frame_entry .eh_frame_entry.*)
        PROVIDE(__eh_frame_hdr_end = .);
    } :ro :eh_frame

    .eh_frame : ALIGN(8) {
        PROVIDE(__eh_frame_start = .);
        KEEP(*(.eh_frame))
        KEEP(*(.eh_frame.*))
        PROVIDE(__eh_frame_end = .);
    } :ro

    .gcc_except_table : ALIGN(8) {
        *(.gcc_except_table .gcc_except_table.*)
    } :ro

    .rodata : ALIGN(0x10) {
        *(.rodata .rodata.*)
        *(.gnu.linkonce.r.*)
    } :ro

    . = ALIGN(0x4000);

    .preinit_array : ALIGN(8) {
        PROVIDE_HIDDEN(__preinit_array_start = .);
        KEEP(*(.preinit_array))
        PROVIDE_HIDDEN(__preinit_array_end = .);
    } :relro

    .init_array : ALIGN(8) {
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
        KEEP(*(.init_array .ctors))
        PROVIDE_HIDDEN(__init_array_end = .);
    } :relro

    .fini_array : ALIGN(8) {
        PROVIDE_HIDDEN(__fini_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.fini_array.*) SORT_BY_INIT_PRIORITY(.dtors.*)))
        KEEP(*(.fini_array .dtors))
        PROVIDE_HIDDEN(__fini_array_end = .);
    } :relro

    .data.rel.ro : ALIGN(0x10) {
        *(.data.rel.ro.local* .gnu.linkonce.d.rel.ro.local.*)
        *(.data.rel.ro .data.rel.ro.* .gnu.linkonce.d.rel.ro.*)
    } :relro

    .got : ALIGN(8) {
        *(.got)
        *(.igot)
    } :relro

    .got.plt : ALIGN(8) {
        *(.got.plt)
        *(.igot.plt)
    } :relro

    /* Reserve slack inside RELRO for ps5-native-tool process_parameters & blocks */
    . = . + 0x1000;
    . = ALIGN(0x4000);

    .dynamic : ALIGN(8) {
        *(.dynamic)
    } :data :dynamic

    .data : ALIGN(0x10) {
        *(.data .data.*)
        *(.gnu.linkonce.d.*)
    } :data

    .bss : ALIGN(0x10) {
        *(.dynbss)
        *(.bss .bss.*)
        *(.gnu.linkonce.b.*)
        *(COMMON)
    } :data

    . = ALIGN(0x4000);

    .gnu.hash : { *(.gnu.hash) } :meta
    .hash     : { *(.hash) } :meta
    .dynsym   : { *(.dynsym) } :meta
    .dynstr   : { *(.dynstr) } :meta
    .rela.dyn : { *(.rela.dyn) *(.rela.init) *(.rela.text .rela.text.*) *(.rela.rodata .rela.rodata.*) *(.rela.data.rel.ro*) *(.rela.data .rela.data.*) *(.rela.got) *(.rela.bss) } :meta
    .rela.plt : { *(.rela.plt) *(.rela.iplt) } :meta

    /DISCARD/ : {
        *(.comment)
        *(.note.*)
        *(.gnu.version*)
    }
}
