//! Hexagon V73 HVX 1024-bit SIMD matvec/matmul kernels (Q4_SUPER, Q8_SUPER, Q4_BATCH4).

use super::*;

// Build the reduction mask directly in HVX. Replicate lane zero every
// 32 bytes, or every 16 bytes for Q3_K and Q6_K. No scratch cache flush.
#[inline(always)]
pub(super) unsafe fn init_dot_vectors(group16: bool) {
    unsafe {
        asm!(
            "v12 = vxor(v12,v12)",
            "r6 = #-1",
            "v12.w = vinsert(r6)",
            "r6 = #64",
            "v0 = vror(v12,r6)",
            "v12 = vor(v12,v0)",
            "r6 = #32",
            "v0 = vror(v12,r6)",
            "v12 = vor(v12,v0)",
            "v0 = vror(v12,{step})",
            "v12 = vor(v12,v0)",
            "r6 = ##0x0f0f0f0f",
            "v6 = vsplat(r6)",
            "r6 = ##0x08080808",
            "v7 = vsplat(r6)",
            "v13 = vsplat({exp})",
            "v15 = vsplat({offset})",
            step = in(reg) if group16 { 16u32 } else { 0 },
            exp = in(reg) if group16 { 148u32 } else { 149 },
            offset = in(reg) if group16 { 0x3e800000u32 } else { 0x3f000000 },
            out("r6") _,
            options(nostack),
        );
    }
}

// Sum v14, v24 and two more QFloat rows in the original pairwise order.
// Two deals leave eight consecutive words per row, so the remaining
// rotations reduce all four rows at once. Results go to o0..o3.
macro_rules! reduce_four {
    ($d:literal, $c:literal) => {
        concat!(
            "r6 = #-4\n",
            "v9:8 = vdeal(v24,v14,r6)\n",
            "v17:16 = vdeal(", $d, ",", $c, ",r6)\n",
            "v10.qf32 = vadd(v8.qf32,v9.qf32)\n",
            "v11.qf32 = vadd(v16.qf32,v17.qf32)\n",
            "v9:8 = vdeal(v11,v10,r6)\n",
            "v14.qf32 = vadd(v8.qf32,v9.qf32)\n",
            "r6 = #4\n",
            "loop0(3f, #3)\n",
            "3:\n",
            "v8 = vror(v14, r6)\n",
            "{{ v14.qf32 = vadd(v14.qf32, v8.qf32); r6 = asl(r6, #1) }} :endloop0\n",
            "v14.sf = v14.qf32\n",
            "r10 = #0\n",
            "r11 = #64\n",
            "r12 = #96\n",
            "{o0} = vextract(v14, r10)\n",
            "{o1} = vextract(v14, r6)\n",
            "{o2} = vextract(v14, r11)\n",
            "{o3} = vextract(v14, r12)\n"
        )
    };
}

/// Vectorized 100% pure-HVX qf32 planar Q4_0 matvec (interleaved 4T, T0-only l2fetch, VLIW bundled).
/// Contiguous per-row layout for W (M x K, K multiple of 1024):
///   Each row is (K/2 + K/8) bytes (128B-aligned since K % 1024 == 0):
///     [0 .. K/2)           : w_qs (per 256 weights: 128B nibbles, lo=0..127, hi=128..255, bias -8)
///     [K/2 .. K/2 + K/8)   : w_d  (per 1024 weights: 32 f32 scales in lane order lane = b*8 + (7-g))
/// Layout for X (K, staged into VTCM 0x3100_0000):
///   x_qs at x_va:                 K bytes (128B-aligned i8 activations)
///   x_d  at x_va + K:             (K / 32) f32 scales (same 32-scale lane order per 1024-weight chunk)
/// `row0`/`rstep` select the rows this call owns: row0 + j * rstep for j = 0, 1, ...
///   legacy 4-thread interleave: row0 = htid, rstep = 4
///   per-thread DMA pipeline:   row0 = 0,    rstep = 1 (contiguous rows)
/// The thread owning row 0 (`row0 == 0`) issues the l2fetch prefetches in the legacy path.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn matvec_q4_super_slice(
    w_va: u32,
    x_va: u32,
    y_va: u32,
    row0: u32,
    rstep: u32,
    m: u32,
    k: u32,
    _scratch: u32,
) {
    let affine = k & AFFINE != 0;
    let group16 = k & GROUP16 != 0;
    let shared = k & SHARED_PLANE != 0;
    let k = k & !(AFFINE | GROUP16 | SHARED_PLANE);
    let blocks = (k / 256).min(if group16 { 2 } else { 4 });
    let scales = scale_bytes(k << group16 as u32);
    let n_chunks = scales / 128;
    let row_q_bytes = (k >> 1) as usize;
    let row_d_bytes = scales as usize * (1 + (affine && !shared) as usize);
    let row_stride = row_q_bytes + row_d_bytes;
    let x_d_base = (x_va as usize) + (k as usize);
    let y_ptr = y_va as *mut u32;

    // A group of 16 needs two rotations. A zero third rotation doubles
    // the dot, so the QFloat exponent and its offset are reduced by one bit.
    // Restore rotation 16 for the final full-vector reduction.
    unsafe { init_dot_vectors(group16); }

    // Rows (row, row+rstep, row+2*rstep, row+3*rstep) per 4-row micro-kernel iteration,
    // stepping 4*rstep, so all 4 threads walk W contiguously and share X loads across rows.
    // Only the thread owning row 0 issues uncapped 64-bit l2fetch ahead for the next 8-row group.
    let r4 = rstep as usize;
    let r8 = 2 * r4;
    let r12 = 3 * r4;
    let r16 = 4 * r4;
    let leader = row0 == 0;
    let mut row = row0 as usize;
    let end = m as usize;
    let pf8_bytes = row_stride * 8;
    let pf8_height = (pf8_bytes >> 7) as u32; // number of 128B lines
    let pf8_r0: u32 = (128u32 << 16) | (pf8_height & 0xFFFF); // width=128, height=pf8_height
    let pf8_r1: u32 = 128u32; // stride=128, dir=0

    let in_vtcm = (w_va & 0xFF00_0000) == 0x3100_0000;
    // Initial prefetch of rows 0..7 before entering loop (skip when W is already in VTCM)
    if leader && !in_vtcm && pf8_height > 0 && end > 0 {
        unsafe {
            asm!(
                "r1:0 = combine({r1}, {r0})",
                "l2fetch({addr}, r1:0)",
                addr = in(reg) w_va,
                r0 = in(reg) pf8_r0,
                r1 = in(reg) pf8_r1,
                out("r0") _,
                out("r1") _,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    // For K=256, four rows have exactly 32 active scales together.
    // Reduce eight partial dots per group before the QFloat conversion,
    // keeping all four rows in one vector for scaling and correction.
    if k == 256 && !group16 && row + r12 < end {
        unsafe {
            asm!(
                "r6 = #-8",
                "v0 = vmem({x}+#0)",
                "v1 = vmem({x}+#1)",
                "v2 = vmem({x}+#2)",
                "v5:4 = vdeal(v2,v2,r6)",
                "v3:2 = vdeal(v4,v4,r6)",
                "p0 = cmp.eq({aff},#0)",
                "if (p0) jump:t 1f",
                "v3 = vmem({x}+#3)",
                "r6 = #-32",
                "v5:4 = vshuff(v3,v3,r6)",
                "r6 = #-64",
                "v9:8 = vshuff(v4,v4,r6)",
                "v3 = vor(v8,v8)",
                "1:",
                x = in(reg) x_va, aff = in(reg) affine as u32 + shared as u32,
                out("r6") _, out("p0") _, options(nostack),
            );
        }
        while row + r12 < end {
            let a = w_va as usize + row * row_stride;
            let step = r4 * row_stride;
            let (y0, y1, y2, y3): (u32, u32, u32, u32);
            unsafe {
                asm!(
                    "r10 = #4",
                    "r11 = #8",
                    "r6 = #-8",
                    "v24 = vmem({a}+#0)",
                    "v25 = vmem({b}+#0)",
                    "v26 = vmem({c}+#0)",
                    "v27 = vmem({d}+#0)",
                    "{{ v28 = vmem({a}+#1); v8 = vand(v24,v6); v24.uh = vlsr(v24.uh,r10) }}",
                    "{{ v29 = vmem({b}+#1); v9 = vand(v25,v6); v25.uh = vlsr(v25.uh,r10) }}",
                    "{{ v30 = vmem({c}+#1); v10 = vand(v26,v6); v26.uh = vlsr(v26.uh,r10) }}",
                    "{{ v31 = vmem({d}+#1); v11 = vand(v27,v6); v27.uh = vlsr(v27.uh,r10) }}",
                    "{{ v8.b = vsub(v8.b,v7.b); v24 = vand(v24,v6) }}",
                    "{{ v9.b = vsub(v9.b,v7.b); v25 = vand(v25,v6) }}",
                    "{{ v10.b = vsub(v10.b,v7.b); v26 = vand(v26,v6) }}",
                    "{{ v11.b = vsub(v11.b,v7.b); v27 = vand(v27,v6) }}",
                    "v24.b = vsub(v24.b,v7.b)",
                    "v25.b = vsub(v25.b,v7.b)",
                    "v26.b = vsub(v26.b,v7.b)",
                    "v27.b = vsub(v27.b,v7.b)",
                    "v16.w = vrmpy(v8.b,v0.b)",
                    "v17.w = vrmpy(v9.b,v0.b)",
                    "v18.w = vrmpy(v10.b,v0.b)",
                    "v19.w = vrmpy(v11.b,v0.b)",
                    "v20.w = vrmpy(v24.b,v1.b)",
                    "v21.w = vrmpy(v25.b,v1.b)",
                    "v22.w = vrmpy(v26.b,v1.b)",
                    "v23.w = vrmpy(v27.b,v1.b)",
                    // Pack the eight live scale lanes of each row.
                    "v9:8 = vdeal(v29,v28,r6)",
                    "v11:10 = vdeal(v31,v30,r6)",
                    "v5:4 = vdeal(v10,v8,r6)",
                    "v12.qf32 = vmpy(v4.sf,v2.sf)",
                    // Combine pairs of rows, then groups of four, then both nibbles.
                    "r6 = #-4",
                    "v25:24 = vdeal(v17,v16,r6)",
                    "v27:26 = vdeal(v19,v18,r6)",
                    "v29:28 = vdeal(v21,v20,r6)",
                    "v31:30 = vdeal(v23,v22,r6)",
                    "v16.w = vadd(v24.w,v25.w)",
                    "v17.w = vadd(v26.w,v27.w)",
                    "v18.w = vadd(v28.w,v29.w)",
                    "v19.w = vadd(v30.w,v31.w)",
                    "v9:8 = vdeal(v17,v16,r6)",
                    "v11:10 = vdeal(v19,v18,r6)",
                    "v16.w = vadd(v8.w,v9.w)",
                    "v17.w = vadd(v10.w,v11.w)",
                    "v9:8 = vdeal(v16,v17,r6)",
                    "v10.w = vadd(v8.w,v9.w)",
                    "r12 = #64",
                    "v11 = vror(v10,r12)",
                    "v9:8 = vshuff(v11,v10,r6)",
                    "v8.w = vasl(v8.w,r11)",
                    "v8 = vor(v8,v13)",
                    "v8.qf32 = vsub(v8.qf32,v15.sf)",
                    "v12.sf = v12.qf32",
                    "v8.sf = v8.qf32",
                    "v14.qf32 = vmpy(v8.sf,v12.sf)",
                    "p0 = cmp.eq({aff},#0)",
                    "if (p0) jump:t 2f",
                    "r6 = #-32",
                    "v24 = vmem({a}+#2)",
                    "v25 = vmem({b}+#2)",
                    "v26 = vmem({c}+#2)",
                    "v27 = vmem({d}+#2)",
                    "v9:8 = vshuff(v25,v24,r6)",
                    "v11:10 = vshuff(v27,v26,r6)",
                    "r6 = #-64",
                    "v5:4 = vshuff(v10,v8,r6)",
                    "v4.qf32 = vmpy(v4.sf,v3.sf)",
                    "v14.qf32 = vadd(v14.qf32,v4.qf32)",
                    "2:",
                    "r6 = #4",
                    "loop0(3f,#3)",
                    "3:",
                    "v8 = vror(v14,r6)",
                    "{{ v14.qf32 = vadd(v14.qf32,v8.qf32); r6 = asl(r6,#1) }}:endloop0",
                    "v14.sf = v14.qf32",
                    "r10 = #0",
                    "r11 = #96",
                    "{o0} = vextract(v14,r10)",
                    "{o1} = vextract(v14,r6)",
                    "{o2} = vextract(v14,r12)",
                    "{o3} = vextract(v14,r11)",
                    a = in(reg) a, b = in(reg) a + step,
                    c = in(reg) a + 2 * step, d = in(reg) a + 3 * step,
                    aff = in(reg) affine as u32 + shared as u32,
                    o0 = out(reg) y0, o1 = out(reg) y1, o2 = out(reg) y2, o3 = out(reg) y3,
                    out("r6") _, out("r10") _, out("r11") _, out("r12") _,
                    out("p0") _, options(nostack),
                );
                write_volatile(y_ptr.add(row), y0);
                write_volatile(y_ptr.add(row + r4), y1);
                write_volatile(y_ptr.add(row + r8), y2);
                write_volatile(y_ptr.add(row + r12), y3);
            }
            row += r16;
        }
        // The scalar-row tail needs the original reduction mask in v12.
        if row < end { unsafe { init_dot_vectors(false); } }
    }


    // BLAS-style 4-row HVX micro-kernel (MR=4 rows/thread = 16 rows in parallel across 4 threads):
    // Loads X_lo (v1), X_hi (v2), and X_d (v23) ONCE per 4 output rows and holds 4 independent
    // f32 accumulators (v14, v24, v26, v27) + 4 chunk accumulators (v10, v21, v28, v29) in HVX regs!
    let wide = k >= 8192 && !group16;
    while !wide && row + r12 < end {
        let base_a = (w_va as usize) + row * row_stride;
        let base_b = base_a + r4 * row_stride;
        let base_c = base_a + r8 * row_stride;
        let base_d = base_a + r12 * row_stride;
        let pw_a = base_a as u32;
        let pw_b = base_b as u32;
        let pw_c = base_c as u32;
        let pw_d = base_d as u32;
        let pwd_a = (base_a + row_q_bytes) as u32;
        let pwd_b = (base_b + row_q_bytes) as u32;
        let pwd_c = (base_c + row_q_bytes) as u32;
        let pwd_d = (base_d + row_q_bytes) as u32;
        let px = x_va;
        let pxd = x_d_base as u32;
        if leader && !in_vtcm && row + r16 < end && pf8_height > 0 {
            let next_pw = (w_va as usize + (row + r16) * row_stride) as u32;
            unsafe {
                asm!(
                    "r1:0 = combine({r1}, {r0})",
                    "l2fetch({addr}, r1:0)",
                    addr = in(reg) next_pw,
                    r0 = in(reg) pf8_r0,
                    r1 = in(reg) pf8_r1,
                    out("r0") _,
                    out("r1") _,
                    options(nomem, nostack, preserves_flags),
                );
            }
        }
        let sum_a: u32;
        let sum_b: u32;
        let sum_c: u32;
        let sum_d: u32;
        unsafe {
            asm!(
                "{{ r6 = #0; r10 = #4; r11 = #8; r12 = {rotation} }}",
                "{{ v14 = vsplat(r6); r13 = #124 }}",
                "{{ v24 = vsplat(r6); v26 = vsplat(r6) }}",
                "v27 = vsplat(r6)",
                "loop0(1f, {nch})",
                "1:",
                "{{ r6 = #0; v10 = vsplat(r6); v21 = vsplat(r6) }}",
                "{{ v28 = vsplat(r6); v29 = vsplat(r6) }}",
                "loop1(2f, {blocks})",
                "2:",
                // Load shared X_lo (v1) and X_hi (v2) ONCE for all 4 rows (A, B, C, D)!
                // --- Rows A & B ---
                "v0 = vmem({pwa}++#1)",
                "{{ v1 = vmem({px}++#1); v3 = vand(v0, v6); v4.uh = vlsr(v0.uh, r10) }}",
                "{{ v16 = vmem({pwb}++#1); v3.b = vsub(v3.b, v7.b); v4 = vand(v4, v6) }}",
                "{{ v2 = vmem({px}++#1); v17 = vand(v16, v6); v18.uh = vlsr(v16.uh, r10) }}",
                "{{ v4.b = vsub(v4.b, v7.b); v17.b = vsub(v17.b, v7.b); v18 = vand(v18, v6) }}",
                "{{ v18.b = vsub(v18.b, v7.b); v5.w = vrmpy(v3.b, v1.b); v19.w = vrmpy(v17.b, v1.b) }}",
                "{{ v9.w = vrmpy(v4.b, v2.b); v20.w = vrmpy(v18.b, v2.b) }}",
                // fold stage r10 (1 vror per packet, overlapped with vadd)
                "v8 = vror(v5, r10)",
                "{{ v25 = vror(v9, r10); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r10); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r10); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v8 = vror(v5, r11); v20.w = vadd(v20.w, v22.w); v0 = vmem({pwc}++#1) }}",
                // fold stage r11
                "{{ v25 = vror(v9, r11); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r11); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r11); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v8 = vror(v5, r12); v20.w = vadd(v20.w, v22.w) }}",
                // fold stage r12
                "{{ v25 = vror(v9, r12); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r12); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r12); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v20.w = vadd(v20.w, v22.w); v5 = vand(v5, v12); v9 = vand(v9, v12) }}",
                // mask live lanes + rotate-pack into v10 (A) / v21 (B)
                "{{ v19 = vand(v19, v12); v20 = vand(v20, v12); v10 = vror(v10, r13) }}",
                "{{ v10 = vor(v10, v5); v21 = vror(v21, r13) }}",
                "{{ v21 = vor(v21, v19); v10 = vror(v10, r13) }}",
                "{{ v10 = vor(v10, v9); v21 = vror(v21, r13) }}",
                "{{ v21 = vor(v21, v20); v16 = vmem({pwd}++#1) }}",
                // --- Rows C & D (reusing v1 = X_lo, v2 = X_hi already in registers!) ---
                "{{ v3 = vand(v0, v6); v4.uh = vlsr(v0.uh, r10); v17 = vand(v16, v6) }}",
                "{{ v18.uh = vlsr(v16.uh, r10); v3.b = vsub(v3.b, v7.b); v4 = vand(v4, v6) }}",
                "{{ v4.b = vsub(v4.b, v7.b); v17.b = vsub(v17.b, v7.b); v18 = vand(v18, v6) }}",
                "{{ v18.b = vsub(v18.b, v7.b); v5.w = vrmpy(v3.b, v1.b); v19.w = vrmpy(v17.b, v1.b) }}",
                "{{ v9.w = vrmpy(v4.b, v2.b); v20.w = vrmpy(v18.b, v2.b) }}",
                // fold stage r10
                "v8 = vror(v5, r10)",
                "{{ v25 = vror(v9, r10); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r10); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r10); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v8 = vror(v5, r11); v20.w = vadd(v20.w, v22.w) }}",
                // fold stage r11
                "{{ v25 = vror(v9, r11); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r11); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r11); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v8 = vror(v5, r12); v20.w = vadd(v20.w, v22.w) }}",
                // fold stage r12
                "{{ v25 = vror(v9, r12); v5.w = vadd(v5.w, v8.w) }}",
                "{{ v11 = vror(v19, r12); v9.w = vadd(v9.w, v25.w) }}",
                "{{ v22 = vror(v20, r12); v19.w = vadd(v19.w, v11.w) }}",
                "{{ v20.w = vadd(v20.w, v22.w); v5 = vand(v5, v12); v9 = vand(v9, v12) }}",
                // mask live lanes + rotate-pack into v28 (C) / v29 (D)
                "{{ v19 = vand(v19, v12); v20 = vand(v20, v12); v28 = vror(v28, r13) }}",
                "{{ v28 = vor(v28, v5); v29 = vror(v29, r13) }}",
                "{{ v29 = vor(v29, v19); v28 = vror(v28, r13) }}",
                "{{ v28 = vor(v28, v9); v29 = vror(v29, r13) }}",
                "{{ v29 = vor(v29, v20) }} :endloop1",

                // Shared X_d (v23) loaded ONCE for all 4 rows (A, B, C, D)!
                "v23 = vmem({pxd}++#1)",
                "{{ v0 = vmem({pwda}++#1); v10.w = vasl(v10.w, r11) }}",
                "{{ v16 = vmem({pwdb}++#1); v21.w = vasl(v21.w, r11); v11.qf32 = vmpy(v0.sf, v23.sf) }}",
                "{{ v10 = vor(v10, v13); v22.qf32 = vmpy(v16.sf, v23.sf) }}",
                "{{ v21 = vor(v21, v13); v10.qf32 = vsub(v10.qf32, v15.sf) }}",
                "v21.qf32 = vsub(v21.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v22.sf = v22.qf32",
                "v10.sf = v10.qf32",
                "v21.sf = v21.qf32",
                "v10.qf32 = vmpy(v10.sf, v11.sf)",
                "v21.qf32 = vmpy(v21.sf, v22.sf)",
                "v14.qf32 = vadd(v14.qf32, v10.qf32)",
                "v24.qf32 = vadd(v24.qf32, v21.qf32)",
                // Rows C & D scale-accumulate (reusing v23 = X_d!)
                "{{ v0 = vmem({pwdc}++#1); v28.w = vasl(v28.w, r11) }}",
                "{{ v16 = vmem({pwdd}++#1); v29.w = vasl(v29.w, r11); v11.qf32 = vmpy(v0.sf, v23.sf) }}",
                "{{ v28 = vor(v28, v13); v22.qf32 = vmpy(v16.sf, v23.sf) }}",
                "{{ v29 = vor(v29, v13); v28.qf32 = vsub(v28.qf32, v15.sf) }}",
                "v29.qf32 = vsub(v29.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v22.sf = v22.qf32",
                "v28.sf = v28.qf32",
                "v29.sf = v29.qf32",
                "v28.qf32 = vmpy(v28.sf, v11.sf)",
                "v29.qf32 = vmpy(v29.sf, v22.sf)",
                "v26.qf32 = vadd(v26.qf32, v28.qf32)",
                "{{ v27.qf32 = vadd(v27.qf32, v29.qf32) }} :endloop0",

                // Fold Q4_K minima into the live accumulators before reduction.
                "p0 = cmp.eq({aff}, #0)",
                "if (p0) jump:t 5f",
                "p0 = cmp.eq({aff}, #2)",
                "if (p0) {pwda} = add({pwda}, #-128)",
                "if (p0) {pwdb} = add({pwdb}, #-128)",
                "if (p0) {pwdc} = add({pwdc}, #-128)",
                "if (p0) {pwdd} = add({pwdd}, #-128)",
                "loop0(4f, {nch})",
                "4:",
                "v0 = vmem({pxd}++#1)",
                "v1 = vmem({pwda}++#1)",
                "v2 = vmem({pwdb}++#1)",
                "v3 = vmem({pwdc}++#1)",
                "v4 = vmem({pwdd}++#1)",
                "v1.qf32 = vmpy(v0.sf,v1.sf)",
                "v2.qf32 = vmpy(v0.sf,v2.sf)",
                "v3.qf32 = vmpy(v0.sf,v3.sf)",
                "v4.qf32 = vmpy(v0.sf,v4.sf)",
                "v14.qf32 = vadd(v14.qf32,v1.qf32)",
                "v24.qf32 = vadd(v24.qf32,v2.qf32)",
                "v26.qf32 = vadd(v26.qf32,v3.qf32)",
                "{{ v27.qf32 = vadd(v27.qf32,v4.qf32) }}:endloop0",
                "5:",
                reduce_four!("v27", "v26"),
                pwa = inout(reg) pw_a => _,
                pwb = inout(reg) pw_b => _,
                pwc = inout(reg) pw_c => _,
                pwd = inout(reg) pw_d => _,
                pwda = inout(reg) pwd_a => _,
                pwdb = inout(reg) pwd_b => _,
                pwdc = inout(reg) pwd_c => _,
                pwdd = inout(reg) pwd_d => _,
                px = inout(reg) px => _,
                pxd = inout(reg) pxd => _,
                aff = in(reg) affine as u32 + shared as u32,
                out("p0") _,
                nch = in(reg) n_chunks,
                rotation = in(reg) if group16 { 0u32 } else { 16 },
                blocks = in(reg) blocks,
                o0 = out(reg) sum_a,
                o1 = out(reg) sum_b,
                o2 = out(reg) sum_c,
                o3 = out(reg) sum_d,
                out("r6") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r13") _,
                options(nostack),
            );
        }
        unsafe {
            write_volatile(y_ptr.add(row), sum_a);
            write_volatile(y_ptr.add(row + r4), sum_b);
            write_volatile(y_ptr.add(row + r8), sum_c);
            write_volatile(y_ptr.add(row + r12), sum_d);
        }
        row += r16;
    }

    // Process long rows one at a time, plus tails of the four-row kernels.
    while row < end {
        let row_base = (w_va as usize) + row * row_stride;
        let pw = row_base as u32;
        let px = x_va;
        let pwd = (row_base + row_q_bytes) as u32;
        let pxd = x_d_base as u32;
        let sum_bits: u32;
        unsafe {
            asm!(
                "{{ r6 = #0; r10 = #4; r11 = #8; r12 = {rotation} }}",
                "{{ v14 = vsplat(r6); r13 = #124 }}",
                "p1 = cmp.eq({wide},#1)",
                "loop0(1f, {nch})",
                "1:",
                "if (p1) jump:t 6f",
                "{{ r6 = #0; v10 = vsplat(r6) }}",
                "loop1(2f, {blocks})",
                "2:",
                "v0 = vmem({pw}++#1)",
                "v1 = vmem({px}++#1)",
                "{{ v2 = vmem({px}++#1); v3 = vand(v0, v6); v4.uh = vlsr(v0.uh, r10) }}",
                "{{ v3.b = vsub(v3.b, v7.b); v4 = vand(v4, v6) }}",
                "{{ v5 = vsplat(r6); v4.b = vsub(v4.b, v7.b) }}",
                "{{ v9 = vsplat(r6); v5.w += vrmpy(v3.b, v1.b) }}",
                "{{ v9.w += vrmpy(v4.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v10 = vror(v10, r13); v9 = vand(v9, v12) }}",
                "v10 = vor(v10, v5)",
                "v10 = vror(v10, r13)",
                "{{ v10 = vor(v10, v9) }} :endloop1",

                "jump 7f",
                // Eight half-blocks of one 1024-column chunk. Reduce the
                // partial dots in reverse half-block order for scale lanes.
                "6:",
                "r6 = #-4",
                "v24 = vmem({pw}++#1)",
                "v25 = vmem({pw}++#1)",
                "v26 = vmem({pw}++#1)",
                "v27 = vmem({pw}++#1)",
                "{{ v0 = vmem({px}++#1); v8 = vand(v24,v6); v24.uh = vlsr(v24.uh,r10) }}",
                "{{ v1 = vmem({px}++#1); v9 = vand(v25,v6); v25.uh = vlsr(v25.uh,r10) }}",
                "{{ v2 = vmem({px}++#1); v10 = vand(v26,v6); v26.uh = vlsr(v26.uh,r10) }}",
                "{{ v3 = vmem({px}++#1); v11 = vand(v27,v6); v27.uh = vlsr(v27.uh,r10) }}",
                "{{ v4 = vmem({px}++#1); v8.b = vsub(v8.b,v7.b); v24 = vand(v24,v6) }}",
                "{{ v5 = vmem({px}++#1); v9.b = vsub(v9.b,v7.b); v25 = vand(v25,v6) }}",
                "{{ v28 = vmem({px}++#1); v10.b = vsub(v10.b,v7.b); v26 = vand(v26,v6) }}",
                "{{ v29 = vmem({px}++#1); v11.b = vsub(v11.b,v7.b); v27 = vand(v27,v6) }}",
                "v24.b = vsub(v24.b,v7.b)",
                "v25.b = vsub(v25.b,v7.b)",
                "v26.b = vsub(v26.b,v7.b)",
                "v27.b = vsub(v27.b,v7.b)",
                "v16.w = vrmpy(v8.b,v0.b)",
                "v17.w = vrmpy(v9.b,v2.b)",
                "v18.w = vrmpy(v10.b,v4.b)",
                "v19.w = vrmpy(v11.b,v28.b)",
                "v20.w = vrmpy(v24.b,v1.b)",
                "v21.w = vrmpy(v25.b,v3.b)",
                "v22.w = vrmpy(v26.b,v5.b)",
                "v23.w = vrmpy(v27.b,v29.b)",
                "v25:24 = vdeal(v16,v20,r6)",
                "v27:26 = vdeal(v17,v21,r6)",
                "v29:28 = vdeal(v18,v22,r6)",
                "v31:30 = vdeal(v19,v23,r6)",
                "v16.w = vadd(v24.w,v25.w)",
                "v17.w = vadd(v26.w,v27.w)",
                "v18.w = vadd(v28.w,v29.w)",
                "v19.w = vadd(v30.w,v31.w)",
                "v9:8 = vdeal(v16,v17,r6)",
                "v11:10 = vdeal(v18,v19,r6)",
                "v16.w = vadd(v8.w,v9.w)",
                "v17.w = vadd(v10.w,v11.w)",
                "v9:8 = vdeal(v16,v17,r6)",
                "v10.w = vadd(v8.w,v9.w)",
                // Transpose 8 x 4 group sums to the existing scale layout.
                "r5 = #-64",
                "v9:8 = vdeal(v10,v10,r6)",
                "v5:4 = vshuff(v9,v8,r5)",
                "v9:8 = vdeal(v4,v4,r6)",
                "v11:10 = vshuff(v9,v8,r5)",
                "7:",
                "v0 = vmem({pwd}++#1)",
                "{{ v1 = vmem({pxd}++#1); v10.w = vasl(v10.w, r11) }}",
                "{{ v10 = vor(v10, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v10.qf32 = vsub(v10.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v10.sf = v10.qf32",
                "v10.qf32 = vmpy(v10.sf, v11.sf)",
                "{{ v14.qf32 = vadd(v14.qf32, v10.qf32) }} :endloop0",

                // Fold Q4_K minima into the live accumulators before reduction.
                "p0 = cmp.eq({aff}, #0)",
                "if (p0) jump:t 5f",
                "p0 = cmp.eq({aff}, #2)",
                "if (p0) {pwd} = add({pwd}, #-128)",
                "loop0(4f, {nch})",
                "4:",
                "v0 = vmem({pxd}++#1)",
                "v1 = vmem({pwd}++#1)",
                "v1.qf32 = vmpy(v0.sf,v1.sf)",
                "{{ v14.qf32 = vadd(v14.qf32,v1.qf32) }}:endloop0",
                "5:",
                "r12 = #16",
                "v8 = vror(v14, r10)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v8 = vror(v14, r11)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v8 = vror(v14, r12)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "r6 = #32",
                "v8 = vror(v14, r6)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "r6 = #64",
                "v8 = vror(v14, r6)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v14.sf = v14.qf32",
                "r6 = #0",
                "{out} = vextract(v14, r6)",
                pw = inout(reg) pw => _,
                px = inout(reg) px => _,
                pwd = inout(reg) pwd => _,
                pxd = inout(reg) pxd => _,
                wide = in(reg) wide as u32,
                out("r5") _,
                out("p1") _,
                aff = in(reg) affine as u32 + shared as u32,
                out("p0") _,
                nch = in(reg) n_chunks,
                rotation = in(reg) if group16 { 0u32 } else { 16 },
                blocks = in(reg) blocks,
                out = out(reg) sum_bits,
                out("r6") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r13") _,
                options(nostack),
            );
        }
        unsafe { write_volatile(y_ptr.add(row), sum_bits) };
        row += r4;
    }
}

/// Vectorized 100% pure-HVX qf32 planar Q8_0 matvec (T0-only l2fetch, VLIW bundled).
/// Contiguous per-row layout for W (M x K, K multiple of 1024):
///   Each row is (K + K/8) bytes (128B-aligned):
///     [0 .. K)           : w_qs (i8 weights, contiguous)
///     [K .. K + K/8)     : w_d  (per 1024 weights: 32 f32 scales in lane order lane = b*8 + (7-g))
/// Layout for X (K, staged into VTCM 0x3100_0000): identical to Q4_SUPER!
/// Rows owned: row0 + j * rstep (see matvec_q4_super_slice).
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn matvec_q8_super_slice(
    w_va: u32,
    x_va: u32,
    y_va: u32,
    row0: u32,
    rstep: u32,
    m: u32,
    k: u32,
    _scratch: u32,
) {
    let affine = k & AFFINE != 0;
    let group16 = k & GROUP16 != 0;
    let k = k & !(AFFINE | GROUP16);
    let blocks = (k / 256).min(if group16 { 2 } else { 4 });
    let scales = scale_bytes(k << group16 as u32);
    let n_chunks = scales / 128;
    let row_q_bytes = k as usize;
    let row_d_bytes = scales as usize * (1 + affine as usize);
    let row_stride = row_q_bytes + row_d_bytes;
    let x_d_base = (x_va as usize) + (k as usize);
    let y_ptr = y_va as *mut u32;

    unsafe { init_dot_vectors(group16); }

    let r4 = rstep as usize;
    let leader = row0 == 0;
    let mut row = row0 as usize;
    let end = m as usize;
    let pf_bytes = row_stride * 4;
    let pf_height = (pf_bytes >> 7) as u32;
    let pf_r0: u32 = (128u32 << 16) | (pf_height & 0xFFFF);
    let pf_r1: u32 = 128u32;
    if leader && pf_height > 0 && end > 0 {
        unsafe {
            asm!(
                "r1:0 = combine({r1}, {r0})",
                "l2fetch({addr}, r1:0)",
                addr = in(reg) w_va,
                r0 = in(reg) pf_r0,
                r1 = in(reg) pf_r1,
                out("r0") _,
                out("r1") _,
                options(nomem, nostack, preserves_flags),
            );
        }
    }
    while row < end {
        let row_base = (w_va as usize) + row * row_stride;
        let pw = row_base as u32;
        let px = x_va;
        let pwd = (row_base + row_q_bytes) as u32;
        let pxd = x_d_base as u32;
        if leader && row + r4 < end && pf_height > 0 {
            let next_pw = (w_va as usize + (row + r4) * row_stride) as u32;
            unsafe {
                asm!(
                    "r1:0 = combine({r1}, {r0})",
                    "l2fetch({addr}, r1:0)",
                    addr = in(reg) next_pw,
                    r0 = in(reg) pf_r0,
                    r1 = in(reg) pf_r1,
                    out("r0") _,
                    out("r1") _,
                    options(nomem, nostack, preserves_flags),
                );
            }
        }
        let sum_bits: u32;
        unsafe {
            asm!(
                "{{ r6 = #0; r10 = #4; r11 = #8; r12 = {rotation} }}",
                "{{ v14 = vsplat(r6); r13 = #124 }}",
                "loop0(1f, {nch})",
                "1:",
                "{{ r6 = #0; v10 = vsplat(r6) }}",
                "loop1(2f, {blocks})",
                "2:",
                "v0 = vmem({pw}++#1)",
                "v1 = vmem({px}++#1)",
                "{{ v3 = vmem({pw}++#1); v5 = vsplat(r6) }}",
                "{{ v2 = vmem({px}++#1); v9 = vsplat(r6); v5.w += vrmpy(v0.b, v1.b) }}",
                "{{ v9.w += vrmpy(v3.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v10 = vror(v10, r13); v9 = vand(v9, v12) }}",
                "v10 = vor(v10, v5)",
                "v10 = vror(v10, r13)",
                "{{ v10 = vor(v10, v9) }} :endloop1",

                "v0 = vmem({pwd}++#1)",
                "{{ v1 = vmem({pxd}++#1); v10.w = vasl(v10.w, r11) }}",
                "{{ v10 = vor(v10, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v10.qf32 = vsub(v10.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v10.sf = v10.qf32",
                "v10.qf32 = vmpy(v10.sf, v11.sf)",
                "{{ v14.qf32 = vadd(v14.qf32, v10.qf32) }} :endloop0",

                // Fold the affine correction into the live accumulators before reduction.
                "p0 = cmp.eq({aff}, #0)",
                "if (p0) jump:t 5f",
                "loop0(4f, {nch})",
                "4:",
                "v0 = vmem({pxd}++#1)",
                "v1 = vmem({pwd}++#1)",
                "v1.qf32 = vmpy(v0.sf,v1.sf)",
                "{{ v14.qf32 = vadd(v14.qf32,v1.qf32) }}:endloop0",
                "5:",
                "r12 = #16",
                "v8 = vror(v14, r10)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v8 = vror(v14, r11)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v8 = vror(v14, r12)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "r6 = #32",
                "v8 = vror(v14, r6)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "r6 = #64",
                "v8 = vror(v14, r6)",
                "v14.qf32 = vadd(v14.qf32, v8.qf32)",
                "v14.sf = v14.qf32",
                "r6 = #0",
                "{out} = vextract(v14, r6)",
                pw = inout(reg) pw => _,
                px = inout(reg) px => _,
                pwd = inout(reg) pwd => _,
                pxd = inout(reg) pxd => _,
                aff = in(reg) affine as u32,
                out("p0") _,
                nch = in(reg) n_chunks,
                rotation = in(reg) if group16 { 0u32 } else { 16 },
                blocks = in(reg) blocks,
                out = out(reg) sum_bits,
                out("r6") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r13") _,
                options(nostack),
            );
        }
        unsafe { write_volatile(y_ptr.add(row), sum_bits) };
        row += r4;
    }
}

/// 4-token batched pure-HVX qf32 Q4_0/Q4_K GEMM (reads W ONCE from DDR for 4 tokens!).
/// X_batch4 in VTCM (x_va = 0x3100_0000) is interleaved per 1024-weight chunk:
///   4 superblocks, each: [X0_lo(128B), X0_hi(128B), X1_lo, X1_hi, X2_lo, X2_hi, X3_lo, X3_hi]
///   followed by:         [X0_d(128B), X1_d(128B), X2_d(128B), X3_d(128B)]
/// Output Y is column-major: y[t * m + row] for t in 0..4.
/// Rows owned: row0 + j * rstep (see matvec_q4_super_slice).
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn matmul_q4_batch4_slice(
    w_va: u32,
    x_va: u32,
    y_va: u32,
    row0: u32,
    rstep: u32,
    m: u32,
    y_stride: u32,
    k: u32,
    _scratch: u32,
) {
    let affine = k & AFFINE != 0;
    let group16 = k & GROUP16 != 0;
    let shared = k & SHARED_PLANE != 0;
    let k = k & !(AFFINE | GROUP16 | SHARED_PLANE);
    let blocks = (k / 256).min(if group16 { 2 } else { 4 });
    let scales = scale_bytes(k << group16 as u32);
    let n_chunks = scales / 128;
    let row_q_bytes = (k >> 1) as usize;
    let row_d_bytes = scales as usize * (1 + (affine && !shared) as usize);
    let row_stride = row_q_bytes + row_d_bytes;
    let y_ptr = y_va as *mut u32;
    let m_usize = y_stride as usize;

    unsafe { init_dot_vectors(group16); }

    let r4 = rstep as usize;
    let leader = row0 == 0;
    let mut row = row0 as usize;
    let end = m as usize;
    let in_vtcm = (w_va & 0xFF00_0000) == 0x3100_0000;
    let pf_bytes = row_stride * 4;
    let pf_height = (pf_bytes >> 7) as u32;
    let pf_r0: u32 = (128u32 << 16) | (pf_height & 0xFFFF);
    let pf_r1: u32 = 128u32;
    if leader && !in_vtcm && pf_height > 0 && end > 0 {
        unsafe {
            asm!(
                "r1:0 = combine({r1}, {r0})",
                "l2fetch({addr}, r1:0)",
                addr = in(reg) w_va,
                r0 = in(reg) pf_r0,
                r1 = in(reg) pf_r1,
                out("r0") _,
                out("r1") _,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    while row < end {
        let row_base = (w_va as usize) + row * row_stride;
        let pw = row_base as u32;
        let pwd = (row_base + row_q_bytes) as u32;
        let px = x_va;
        if leader && !in_vtcm && row + r4 < end && pf_height > 0 {
            let next_pw = (w_va as usize + (row + r4) * row_stride) as u32;
            unsafe {
                asm!(
                    "r1:0 = combine({r1}, {r0})",
                    "l2fetch({addr}, r1:0)",
                    addr = in(reg) next_pw,
                    r0 = in(reg) pf_r0,
                    r1 = in(reg) pf_r1,
                    out("r0") _,
                    out("r1") _,
                    options(nomem, nostack, preserves_flags),
                );
            }
        }
        let y0: u32;
        let y1: u32;
        let y2: u32;
        let y3: u32;
        unsafe {
            asm!(
                "{{ r6 = #0; r10 = #4; r11 = #8; r12 = {rotation} }}",
                "{{ v14 = vsplat(r6); r13 = #124 }}",
                "v24 = vsplat(r6)",
                "v25 = vsplat(r6)",
                "v26 = vsplat(r6)",
                "loop0(1f, {nch})",
                "1:",
                "{{ r6 = #0; v10 = vsplat(r6) }}",
                "v16 = vsplat(r6)",
                "v17 = vsplat(r6)",
                "v18 = vsplat(r6)",
                "loop1(2f, {blocks})",
                "2:",
                // Load and unpack W ONCE for all 4 tokens!
                "v0 = vmem({pw}++#1)",
                "{{ v1 = vmem({px}++#1); v3 = vand(v0, v6); v4.uh = vlsr(v0.uh, r10) }}",
                "{{ v2 = vmem({px}++#1); v3.b = vsub(v3.b, v7.b); v4 = vand(v4, v6) }}",
                "{{ v5 = vsplat(r6); v4.b = vsub(v4.b, v7.b) }}",
                // Token 0
                "{{ v9 = vsplat(r6); v5.w += vrmpy(v3.b, v1.b) }}",
                "{{ v1 = vmem({px}++#1); v9.w += vrmpy(v4.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v2 = vmem({px}++#1); v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v10 = vror(v10, r13); v9 = vand(v9, v12) }}",
                "v10 = vor(v10, v5)",
                "{{ v10 = vror(v10, r13); v5 = vsplat(r6) }}",
                "{{ v10 = vor(v10, v9); v9 = vsplat(r6) }}",
                // Token 1
                "v5.w += vrmpy(v3.b, v1.b)",
                "{{ v1 = vmem({px}++#1); v9.w += vrmpy(v4.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v2 = vmem({px}++#1); v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v16 = vror(v16, r13); v9 = vand(v9, v12) }}",
                "v16 = vor(v16, v5)",
                "{{ v16 = vror(v16, r13); v5 = vsplat(r6) }}",
                "{{ v16 = vor(v16, v9); v9 = vsplat(r6) }}",
                // Token 2
                "v5.w += vrmpy(v3.b, v1.b)",
                "{{ v1 = vmem({px}++#1); v9.w += vrmpy(v4.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v2 = vmem({px}++#1); v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v17 = vror(v17, r13); v9 = vand(v9, v12) }}",
                "v17 = vor(v17, v5)",
                "{{ v17 = vror(v17, r13); v5 = vsplat(r6) }}",
                "{{ v17 = vor(v17, v9); v9 = vsplat(r6) }}",
                // Token 3
                "v5.w += vrmpy(v3.b, v1.b)",
                "{{ v9.w += vrmpy(v4.b, v2.b); v8 = vror(v5, r10) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r10) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r11) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r11) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v8 = vror(v5, r12) }}",
                "{{ v5.w = vadd(v5.w, v8.w); v8 = vror(v9, r12) }}",
                "{{ v9.w = vadd(v9.w, v8.w); v5 = vand(v5, v12) }}",
                "{{ v18 = vror(v18, r13); v9 = vand(v9, v12) }}",
                "v18 = vor(v18, v5)",
                "v18 = vror(v18, r13)",
                "{{ v18 = vor(v18, v9) }} :endloop1",

                // Load W_d ONCE, then scale & accumulate all 4 tokens!
                "v0 = vmem({pwd}++#1)",
                // Token 0 scales
                "{{ v1 = vmem({px}++#1); v10.w = vasl(v10.w, r11) }}",
                "{{ v10 = vor(v10, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v10.qf32 = vsub(v10.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v10.sf = v10.qf32",
                "v10.qf32 = vmpy(v10.sf, v11.sf)",
                "v14.qf32 = vadd(v14.qf32, v10.qf32)",
                // Token 1 scales
                "{{ v1 = vmem({px}++#1); v16.w = vasl(v16.w, r11) }}",
                "{{ v16 = vor(v16, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v16.qf32 = vsub(v16.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v16.sf = v16.qf32",
                "v16.qf32 = vmpy(v16.sf, v11.sf)",
                "v24.qf32 = vadd(v24.qf32, v16.qf32)",
                // Token 2 scales
                "{{ v1 = vmem({px}++#1); v17.w = vasl(v17.w, r11) }}",
                "{{ v17 = vor(v17, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v17.qf32 = vsub(v17.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v17.sf = v17.qf32",
                "v17.qf32 = vmpy(v17.sf, v11.sf)",
                "v25.qf32 = vadd(v25.qf32, v17.qf32)",
                // Token 3 scales
                "{{ v1 = vmem({px}++#1); v18.w = vasl(v18.w, r11) }}",
                "{{ v18 = vor(v18, v13); v11.qf32 = vmpy(v0.sf, v1.sf) }}",
                "v18.qf32 = vsub(v18.qf32, v15.sf)",
                "v11.sf = v11.qf32",
                "v18.sf = v18.qf32",
                "v18.qf32 = vmpy(v18.sf, v11.sf)",
                "{{ v26.qf32 = vadd(v26.qf32, v18.qf32) }} :endloop0",

                // Fold Q4_K minima into the live accumulators before reduction.
                "p0 = cmp.eq({aff}, #0)",
                "if (p0) jump:t 5f",
                "p0 = cmp.eq({aff}, #2)",
                "if (p0) {pwd} = add({pwd}, #-128)",
                "r6 = add({px}, {stride})",
                "r13 = add(r6, {stride})",
                "{other} = add(r13, {stride})",
                "loop0(4f, {nch})",
                "4:",
                "v0 = vmem({pwd}++#1)",
                "v1 = vmem({px}++#1)",
                "v2 = vmem(r6++#1)",
                "v3 = vmem(r13++#1)",
                "v4 = vmem({other}++#1)",
                "v1.qf32 = vmpy(v0.sf,v1.sf)",
                "v2.qf32 = vmpy(v0.sf,v2.sf)",
                "v3.qf32 = vmpy(v0.sf,v3.sf)",
                "v4.qf32 = vmpy(v0.sf,v4.sf)",
                "v14.qf32 = vadd(v14.qf32,v1.qf32)",
                "v24.qf32 = vadd(v24.qf32,v2.qf32)",
                "v25.qf32 = vadd(v25.qf32,v3.qf32)",
                "{{ v26.qf32 = vadd(v26.qf32,v4.qf32) }}:endloop0",
                "5:",
                reduce_four!("v26", "v25"),
                pw = inout(reg) pw => _,
                pwd = inout(reg) pwd => _,
                px = inout(reg) px => _,
                stride = in(reg) scales,
                other = out(reg) _,
                aff = in(reg) affine as u32 + shared as u32,
                out("p0") _,
                nch = in(reg) n_chunks,
                rotation = in(reg) if group16 { 0u32 } else { 16 },
                blocks = in(reg) blocks,
                o0 = out(reg) y0,
                o1 = out(reg) y1,
                o2 = out(reg) y2,
                o3 = out(reg) y3,
                out("r6") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r13") _,
                options(nostack),
            );
        }
        unsafe {
            write_volatile(y_ptr.add(row), y0);
            write_volatile(y_ptr.add(m_usize + row), y1);
            write_volatile(y_ptr.add(2 * m_usize + row), y2);
            write_volatile(y_ptr.add(3 * m_usize + row), y3);
        }
        row += r4;
    }
}
