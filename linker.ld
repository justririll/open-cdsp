OUTPUT_FORMAT("elf32-littlehexagon")
OUTPUT_ARCH(hexagon)
ENTRY(_start)

PHDRS
{
    text PT_LOAD FLAGS(5); /* R E */
    data PT_LOAD FLAGS(6); /* R W */
    kernels PT_LOAD FLAGS(5); /* R E */
    npusr PT_LOAD FLAGS(5); /* R E */
    npusr_data PT_LOAD FLAGS(6); /* R W */
    fsr PT_LOAD FLAGS(5); /* R E */
}

SECTIONS
{
    . = 0x8b900000;
    .text : ALIGN(0x1000) {
        *(.text.boot)
        *(EXCLUDE_FILE(*libnpusr_bare.a *npusr_bare.o *hmx_ops.o *nn_ops.o *fsr_lite.o) .text*)
        *(EXCLUDE_FILE(*libnpusr_bare.a *npusr_bare.o *hmx_ops.o *nn_ops.o *fsr_lite.o) .rodata*)
    } :text
    ASSERT(SIZEOF(.text) <= 0x4000, ".text exceeds mapped 16 KB page")

    . = 0x8b904000;
    .data : ALIGN(0x1000) {
        *(EXCLUDE_FILE(*libnpusr_bare.a *npusr_bare.o *hmx_ops.o *nn_ops.o *fsr_lite.o) .data*)
        . = . + 0x1000;
    } :data

    . = 0x8b908000;
    .kernels : ALIGN(0x1000) { *(.kernels) } :kernels
    ASSERT(SIZEOF(.kernels) <= 0x8000, "HVX code exceeds mapped 32 KB pages")

    . = 0x8b930000;
    .npusr : ALIGN(0x1000) {
        *npusr_bare.o(.text* .rodata*)
        *hmx_ops.o(.text* .rodata*)
        *nn_ops.o(.text* .rodata*)
        *(.npusr_rust .npusr_rust.*)
        *(.npusr_rodata .npusr_rodata.*)
    } :npusr
    ASSERT(SIZEOF(.npusr) <= 0x40000, "npusr code exceeds mapped 256 KB pages")

    . = 0x8b970000;
    .npusr_data : ALIGN(0x1000) {
        *(.got .got.plt .got.*)
        __npusr_bss_start = .;
        *(EXCLUDE_FILE(*fsr_lite.o) .data* .sdata* .bss* .sbss* COMMON)
        __npusr_bss_end = .;
    } :npusr_data
    ASSERT(SIZEOF(.npusr_data) <= 0x20000, "npusr data/bss exceeds mapped 128 KB pages")

    . = 0x8b990000;
    .fsr : ALIGN(0x1000) {
        *(.fsr)
        *fsr_lite.o(.text* .rodata*)
    } :fsr
    ASSERT(SIZEOF(.fsr) <= 0x10000, "fsr code exceeds mapped 64 KB page")

    /DISCARD/ : {
        *(.comment)
        *(.note*)
        *(.eh_frame*)
    }
}
