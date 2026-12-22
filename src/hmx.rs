//! HMX FP16 weight tile dequantizer (Q4_HMX -> HMX FP16 tiles via HVX vlut16).

use super::*;

// VLUT16 bank zero uses every other halfword. Low four bits index
// the exact FP16 encodings of the signed Q4 range -8..7.
#[repr(align(128))]
struct Q4Table([u32; 32]);

#[unsafe(link_section = ".npusr_rodata")]
static Q4_FP16: Q4Table = Q4Table([
    0xc800, 0xc700, 0xc600, 0xc500, 0xc400, 0xc200, 0xc000, 0xbc00,
    0x0000, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]);

// Each tile holds 128 bytes of scales, optional offsets, then 512
// packed bytes. Even/odd lookup lanes match the HMX weight layout.
#[inline(never)]
pub(super) unsafe fn dequant_q4_hmx_tiles(
    w_hmx_va: u32,
    v_wgt_va: u32,
    htid: u32,
    k: u32,
    _scratch: u32,
) {
    let affine = k & AFFINE != 0;
    let kb = (k & !AFFINE) >> 5;
    unsafe {
        asm!(
            "v6 = vmem({table}+#0)",
            table = in(reg) Q4_FP16.0.as_ptr(),
            options(nostack),
        );
    }
    if htid >= kb {
        return;
    }
    // Own both hardware loops. LLVM can otherwise lower an enclosing
    // Rust loop to loop0 and silently reuse the inline assembly counter.
    let tiles = (kb - htid + 3) >> 2;
    let pw = w_hmx_va.wrapping_add(htid * if affine { 768 } else { 640 });
    let dst = v_wgt_va.wrapping_add(htid * 2048);
    unsafe {
        if affine {
            asm!(
                "loop0(2f, {n})",
                "2:",
                "{{ v8 = vmem({pw}++#1); r10 = #4; r6 = #0 }}",
                "v9 = vmem({pw}++#1)",
                "loop1(1f, #4)",
                "1:",
                "v0 = vmem({pw}++#1)",
                "v1.uh = vlsr(v0.uh,r10)",
                "v3:2.h = vlut16(v0.b,v6.h,r6):nomatch",
                "v5:4.h = vlut16(v1.b,v6.h,r6):nomatch",
                "v2.qf16 = vmpy(v2.hf,v8.hf)",
                "v3.qf16 = vmpy(v3.hf,v8.hf)",
                "{{ v4.qf16 = vmpy(v4.hf,v8.hf); v2.qf16 = vadd(v2.qf16,v9.hf) }}",
                "{{ v5.qf16 = vmpy(v5.hf,v8.hf); v3.qf16 = vadd(v3.qf16,v9.hf) }}",
                "v2.hf = v2.qf16",
                "{{ v4.qf16 = vadd(v4.qf16,v9.hf); vmem({dst}++#1) = v2 }}",
                "v3.hf = v3.qf16",
                "{{ v5.qf16 = vadd(v5.qf16,v9.hf); vmem({dst}++#1) = v3 }}",
                "v4.hf = v4.qf16",
                "{{ v5.hf = v5.qf16; vmem({dst}++#1) = v4 }}",
                "{{ vmem({dst}++#1) = v5 }} :endloop1",
                "{{ {pw} = add({pw},#{skip}); {dst} = add({dst},#6144) }} :endloop0",
                n = in(reg) tiles,
                skip = const 2304,
                pw = inout(reg) pw => _,
                dst = inout(reg) dst => _,
                out("r6") _, out("r10") _,
                options(nostack),
            );
        } else {
            asm!(
                "loop0(2f, {n})",
                "2:",
                "{{ v8 = vmem({pw}++#1); r10 = #4; r6 = #0 }}",
                "loop1(1f, #4)",
                "1:",
                "v0 = vmem({pw}++#1)",
                "v1.uh = vlsr(v0.uh,r10)",
                "v3:2.h = vlut16(v0.b,v6.h,r6):nomatch",
                "v5:4.h = vlut16(v1.b,v6.h,r6):nomatch",
                "v2.qf16 = vmpy(v2.hf,v8.hf)",
                "v3.qf16 = vmpy(v3.hf,v8.hf)",
                "{{ v4.qf16 = vmpy(v4.hf,v8.hf); v2.hf = v2.qf16 }}",
                "{{ v5.qf16 = vmpy(v5.hf,v8.hf); v3.hf = v3.qf16; vmem({dst}++#1) = v2 }}",
                "{{ v4.hf = v4.qf16; vmem({dst}++#1) = v3 }}",
                "{{ v5.hf = v5.qf16; vmem({dst}++#1) = v4 }}",
                "{{ vmem({dst}++#1) = v5 }} :endloop1",
                "{{ {pw} = add({pw},#{skip}); {dst} = add({dst},#6144) }} :endloop0",
                n = in(reg) tiles,
                skip = const 1920,
                pw = inout(reg) pw => _,
                dst = inout(reg) dst => _,
                out("r6") _, out("r10") _,
                options(nostack),
            );
        }
    }
}
