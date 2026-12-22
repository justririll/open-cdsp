use super::*;
use crate::mmu::{DYN_TLB_BASE, DYN_TLB_SLOTS};

// Bit 31 is internal to the four-thread work descriptor.
pub(super) const AFFINE: u32 = 1 << 31;
// K=512 affine Q4 can fit all 16 offsets in the unused scale lanes.
pub(super) const SHARED_PLANE: u32 = 1 << 29;

#[inline(always)]
pub(super) fn scale_bytes(k: u32) -> u32 {
    ((k + 1023) >> 10) * 128
}

// One synchronous doorbell for up to 32 ordered operations. Descriptors
// are written by the driver to the uncached mailbox before publication.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
unsafe fn submit_q4i8_pipelined(count: u32) -> Option<(u32, u32)> {
    if count < 2 || count > 32 {
        return None;
    }
    unsafe {
        // Fast check: all jobs must be N=1 single-bank CMD_HMX_Q4_INT8 (<= 3.375 MB weights, <= 4 JTLB slots).
        for i in 0..count {
            let p = (TELEM_ADDR + 0x800 + i as usize * 48) as *const u32;
            let op = read_volatile(p);
            if op != CMD_HMX_Q4_INT8 {
                return None;
            }
            let mode = read_volatile(p.add(3));
            let is_prefill = (mode & 0x800) != 0;
            let n_slots = mode & 0xFF;
            if is_prefill || n_slots == 0 || n_slots > 4 {
                return None;
            }
            let group16 = (mode & 0x100) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let m = read_volatile(p.add(7));
            let k = read_volatile(p.add(8));
            if k == 0 || k > 16384 || m == 0 || (m & 31) != 0
                || (if group16 || is_q6 { (k & 31) != 0 } else { (k & 127) != 0 })
            {
                return None;
            }
            let ktiles = k / 32;
            let stride_q4 = if is_q6 {
                ktiles * 1152
            } else if group16 {
                ktiles * 640
            } else {
                (k / 128) * 2176
            };
            let total_bytes = (m / 32) * stride_q4;
            if total_bytes > 0x0036_0000 {
                return None;
            }
        }

        crate::npusr::invalidate_vtcm_cache();
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        let wd = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        let banks: [u32; 2] = [0x310A_0000, 0x3140_0000];
        let x_bufs: [u32; 2] = [0x8b92_0000, 0x8b92_8000];

        let map_job_w = |idx: u32, bank_sel: usize| -> (u32, u32) {
            let p = (TELEM_ADDR + 0x800 + idx as usize * 48) as *const u32;
            let pa_lo = read_volatile(p.add(1));
            let pa_hi = read_volatile(p.add(2));
            let mode = read_volatile(p.add(3));
            let n_slots = mode & 0xFF;
            let group16 = (mode & 0x100) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let m = read_volatile(p.add(7));
            let k = read_volatile(p.add(8));
            let ktiles = k / 32;
            let stride_q4 = if is_q6 {
                ktiles * 1152
            } else if group16 {
                ktiles * 640
            } else {
                (k / 128) * 2176
            };
            let total_bytes = (m / 32) * stride_q4;
            let slot_base = if bank_sel == 0 { DYN_TLB_BASE } else { DYN_TLB_BASE + 4 };
            let va_base = if bank_sel == 0 { 0x4000_0000u32 } else { 0x4400_0000u32 };
            let mut p_lo = pa_lo & !0x00FF_FFFFu32;
            let mut p_hi = pa_hi;
            let mut s = 0u32;
            while s < n_slots {
                let va = va_base + (s << 24);
                let (hi, lo) = make_tlb_pa(va, p_lo, p_hi, PAGE_16M, 0x7, CACHE_L1_L2_WB);
                tlbw(slot_base + s, hi, lo);
                let (next_lo, carry) = p_lo.overflowing_add(0x0100_0000);
                p_lo = next_lo;
                if carry {
                    p_hi = p_hi.wrapping_add(1);
                }
                s += 1;
            }
            isync();
            dma_tlb_sync();
            (va_base + (pa_lo & 0x00FF_FFFFu32), total_bytes)
        };

        let stage_x = |x_va: u32, k: u32, dst_x: u32| {
            let x_bytes = (k / 32) * 40;
            let x_vecs = (x_bytes + 127) >> 7;
            asm!(
                "loop0(2f, {nv})",
                "2:",
                "v0 = vmem({s}++#1)",
                "{{ vmem({d}++#1) = v0 }}:endloop0",
                nv = in(reg) x_vecs,
                s = inout(reg) x_va => _,
                d = inout(reg) dst_x => _,
                options(nostack),
            );
        };

        // Prime job 0: issue weight DMA into bank 0, stage x[0] while DMA runs, then wait.
        let p0 = (TELEM_ADDR + 0x800) as *const u32;
        let mut cur_x_va = read_volatile(p0.add(5));
        let mut cur_k = read_volatile(p0.add(8));
        let mut cur_is_n2 = (read_volatile(p0.add(3)) & 0x200) != 0;
        let (w0_va, w0_bytes) = map_job_w(0, 0);
        dma_issue(desc, w0_va, w0_bytes, banks[0]);
        stage_x(cur_x_va, cur_k, x_bufs[0]);
        if cur_is_n2 {
            let x_stride = (((cur_k / 32) * 40) + 127) & !127;
            stage_x(cur_x_va + x_stride, cur_k, x_bufs[1]);
        }
        syncht();
        dma_wait();

        for i in 0..count {
            let p = (TELEM_ADDR + 0x800 + i as usize * 48) as *mut u32;
            let mode = read_volatile(p.add(3));
            let y_va = read_volatile(p.add(6));
            let m = read_volatile(p.add(7));
            let k = read_volatile(p.add(8));
            let group16 = (mode & 0x100) != 0;
            let is_n2 = (mode & 0x200) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let ktiles = k / 32;
            let k_arg = if group16 || is_q6 { ktiles } else { k / 128 };
            let tiles = m / 32;
            let cur_bank = (i & 1) as usize;
            let next_bank = cur_bank ^ 1;

            let start = read_pcycle();

            // Overlap: launch next job's weight DMA into the other VTCM bank BEFORE waking HVX!
            if i + 1 < count {
                let (wn_va, wn_bytes) = map_job_w(i + 1, next_bank);
                dma_issue(desc, wn_va, wn_bytes, banks[next_bank]);
            }

            // Compute job i on all 4 HVX threads from banks[cur_bank] while DMA streams job i+1!
            let y1_va = y_va + m * 4;
            wd.pa = banks[cur_bank];
            wd.pb = x_bufs[0];
            wd.out_va = y_va;
            wd.n_vecs = k_arg;
            wd.partials[0] = tiles as i32;
            wd.partials[1] = y1_va as i32;
            wd.op = if is_q6 { 26 } else if is_n2 && group16 { 30 } else if is_n2 { 25 } else if group16 { 24 } else { 23 };
            wd.done.store(0, Ordering::Release);
            wd.epoch.fetch_add(1, Ordering::Release);
            if is_q6 {
                hvx_q6_u8_slice(banks[cur_bank], x_bufs[0], y_va, 0, tiles, ktiles);
            } else if is_n2 && group16 {
                hvx_q4_int8_g16_n2_slice(banks[cur_bank], x_bufs[0], y_va, y1_va, 0, tiles, ktiles);
            } else if is_n2 {
                hvx_q4_int8_n2_slice(banks[cur_bank], x_bufs[0], y_va, y1_va, 0, tiles, k_arg);
            } else if group16 {
                hvx_q4_int8_g16_slice(banks[cur_bank], x_bufs[0], y_va, 0, tiles, ktiles);
            } else {
                hvx_q4_int8_slice(banks[cur_bank], x_bufs[0], y_va, 0, tiles, k_arg);
            }
            while wd.done.load(Ordering::Acquire) < 3 {
                asm!("pause(#4)", options(nomem, nostack));
            }
            if i + 1 < count {
                let pn = (TELEM_ADDR + 0x800 + (i + 1) as usize * 48) as *const u32;
                let nx_va = read_volatile(pn.add(5));
                let nk = read_volatile(pn.add(8));
                let n_is_n2 = (read_volatile(pn.add(3)) & 0x200) != 0;
                if nx_va != cur_x_va || nk != cur_k || n_is_n2 != cur_is_n2 {
                    stage_x(nx_va, nk, x_bufs[0]);
                    if n_is_n2 {
                        let x_stride = (((nk / 32) * 40) + 127) & !127;
                        stage_x(nx_va + x_stride, nk, x_bufs[1]);
                    }
                    cur_x_va = nx_va;
                    cur_k = nk;
                    cur_is_n2 = n_is_n2;
                }
                dma_wait();
            }

            write_volatile(p.add(9), read_pcycle().wrapping_sub(start) as u32);
            write_volatile(p.add(10), m);
            write_volatile(p.add(11), k);
        }
        syncht();
        Some((count, 0))
    }
}

/// Pipelined execution of `run_len >= 2` consecutive single-bank `NODE_Q4I8` nodes inside `CMD_NN_GRAPH`
/// (112 B/node at `TELEM_ADDR + 0x800`), overlapping DMA of node `i+1` with HVX compute of node `i`.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn hmx_q4_int8_graph_run(start_idx: u32, run_len: u32) -> bool {
    if run_len < 2 {
        return false;
    }
    unsafe {
        for off in 0..run_len {
            let p = (TELEM_ADDR + 0x800 + (start_idx + off) as usize * 112) as *const u32;
            let mode = read_volatile(p.add(3));
            let is_n2 = (mode & 0x200) != 0;
            let is_prefill = (mode & 0x800) != 0;
            let n_slots = mode & 0xFF;
            if is_n2 || is_prefill || n_slots == 0 || n_slots > 4 {
                return false;
            }
            let group16 = (mode & 0x100) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let m = read_volatile(p.add(6));
            let k = read_volatile(p.add(7));
            if k == 0 || k > 16384 || m == 0 || (m & 31) != 0
                || (if group16 || is_q6 { (k & 31) != 0 } else { (k & 127) != 0 })
            {
                return false;
            }
            let ktiles = k / 32;
            let stride_q4 = if is_q6 { ktiles * 1152 } else if group16 { ktiles * 640 } else { (k / 128) * 2176 };
            if (m / 32) * stride_q4 > 0x0036_0000 {
                return false;
            }
        }

        crate::npusr::invalidate_vtcm_cache();
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        let wd = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        let banks: [u32; 2] = [0x310A_0000, 0x3140_0000];
        let x_bufs: [u32; 2] = [0x8b92_0000, 0x8b92_8000];

        let map_node_w = |idx: u32, bank_sel: usize| -> (u32, u32) {
            let p = (TELEM_ADDR + 0x800 + idx as usize * 112) as *const u32;
            let pa_lo = read_volatile(p.add(1));
            let pa_hi = read_volatile(p.add(2));
            let mode = read_volatile(p.add(3));
            let n_slots = mode & 0xFF;
            let group16 = (mode & 0x100) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let m = read_volatile(p.add(6));
            let k = read_volatile(p.add(7));
            let ktiles = k / 32;
            let stride_q4 = if is_q6 { ktiles * 1152 } else if group16 { ktiles * 640 } else { (k / 128) * 2176 };
            let total_bytes = (m / 32) * stride_q4;
            let slot_base = if bank_sel == 0 { DYN_TLB_BASE } else { DYN_TLB_BASE + 4 };
            let va_base = if bank_sel == 0 { 0x4000_0000u32 } else { 0x4400_0000u32 };
            let mut p_lo = pa_lo & !0x00FF_FFFFu32;
            let mut p_hi = pa_hi;
            let mut s = 0u32;
            while s < n_slots {
                let va = va_base + (s << 24);
                let (hi, lo) = make_tlb_pa(va, p_lo, p_hi, PAGE_16M, 0x7, CACHE_L1_L2_WB);
                tlbw(slot_base + s, hi, lo);
                let (next_lo, carry) = p_lo.overflowing_add(0x0100_0000);
                p_lo = next_lo;
                if carry { p_hi = p_hi.wrapping_add(1); }
                s += 1;
            }
            isync();
            dma_tlb_sync();
            (va_base + (pa_lo & 0x00FF_FFFFu32), total_bytes)
        };

        let stage_x = |x_va: u32, k: u32, dst_x: u32| {
            let x_vecs = ((k / 32) * 40 + 127) >> 7;
            asm!(
                "loop0(2f, {nv})",
                "2:",
                "v0 = vmem({s}++#1)",
                "{{ vmem({d}++#1) = v0 }}:endloop0",
                nv = in(reg) x_vecs,
                s = inout(reg) x_va => _,
                d = inout(reg) dst_x => _,
                options(nostack),
            );
        };

        let p0 = (TELEM_ADDR + 0x800 + start_idx as usize * 112) as *const u32;
        let mut cur_x_va = read_volatile(p0.add(4));
        let mut cur_k = read_volatile(p0.add(7));
        let mut cur_x_buf = x_bufs[0];
        let (w0_va, w0_bytes) = map_node_w(start_idx, 0);
        dma_issue(desc, w0_va, w0_bytes, banks[0]);
        stage_x(cur_x_va, cur_k, cur_x_buf);
        syncht();
        dma_wait();

        for off in 0..run_len {
            let idx = start_idx + off;
            let p = (TELEM_ADDR + 0x800 + idx as usize * 112) as *const u32;
            let mode = read_volatile(p.add(3));
            let y_va = read_volatile(p.add(5));
            let m = read_volatile(p.add(6));
            let k = read_volatile(p.add(7));
            let group16 = (mode & 0x100) != 0;
            let is_q6 = (mode & 0x400) != 0;
            let ktiles = k / 32;
            let k_arg = if group16 || is_q6 { ktiles } else { k / 128 };
            let tiles = m / 32;
            let cur_bank = (off & 1) as usize;
            let next_bank = cur_bank ^ 1;

            let mut next_x_buf = cur_x_buf;
            let mut next_x_va = cur_x_va;
            let mut next_k = cur_k;
            if off + 1 < run_len {
                let pn = (TELEM_ADDR + 0x800 + (idx + 1) as usize * 112) as *const u32;
                let (wn_va, wn_bytes) = map_node_w(idx + 1, next_bank);
                dma_issue(desc, wn_va, wn_bytes, banks[next_bank]);
                let nx_va = read_volatile(pn.add(4));
                let nk = read_volatile(pn.add(7));
                if nx_va != cur_x_va || nk != cur_k {
                    next_x_buf = if cur_x_buf == x_bufs[0] { x_bufs[1] } else { x_bufs[0] };
                    stage_x(nx_va, nk, next_x_buf);
                    next_x_va = nx_va;
                    next_k = nk;
                }
            }

            wd.pa = banks[cur_bank];
            wd.pb = cur_x_buf;
            wd.out_va = y_va;
            wd.n_vecs = k_arg;
            wd.partials[0] = tiles as i32;
            wd.partials[1] = 0;
            wd.op = if is_q6 { 26 } else if group16 { 24 } else { 23 };
            wd.done.store(0, Ordering::Release);
            wd.epoch.fetch_add(1, Ordering::Release);
            if is_q6 {
                hvx_q6_u8_slice(banks[cur_bank], cur_x_buf, y_va, 0, tiles, ktiles);
            } else if group16 {
                hvx_q4_int8_g16_slice(banks[cur_bank], cur_x_buf, y_va, 0, tiles, ktiles);
            } else {
                hvx_q4_int8_slice(banks[cur_bank], cur_x_buf, y_va, 0, tiles, k_arg);
            }
            while wd.done.load(Ordering::Acquire) < 3 {
                asm!("pause(#4)", options(nomem, nostack));
            }
            if off + 1 < run_len {
                dma_wait();
            }

            cur_x_buf = next_x_buf;
            cur_x_va = next_x_va;
            cur_k = next_k;
        }
        syncht();
        true
    }
}

pub(super) unsafe fn submit(t: *mut Telemetry, cfg: u32, count: u32) -> (u32, u32) {
    if count == 0 || count > 32 {
        return (0xdead_0001, 0);
    }
    if let Some(res) = unsafe { submit_q4i8_pipelined(count) } {
        return res;
    }
    unsafe {
        for i in 0..count {
            let p = (TELEM_ADDR + 0x800 + i as usize * 48) as *mut u32;
            let op = read_volatile(p);
            if !matches!(
                op,
                CMD_MATVEC_Q4_SUPER
                    | CMD_MATVEC_Q8_SUPER
                    | CMD_MATMUL_Q4_BATCH4
                    | CMD_INT8
                    | CMD_HMX_U8S8
                    | CMD_HMX_Q4_INT8
                    | CMD_MATMUL_Q4_HMX
            ) {
                return (0xdead_0001, i);
            }
            for j in 0..5 {
                write_volatile(
                    (MATVEC_DESC_ADDR as *mut u32).add(j),
                    read_volatile(p.add(j + 4)),
                );
            }
            let start = read_pcycle();
            let (r0, r1) = exec_cmd(
                t,
                cfg,
                op,
                read_volatile(p.add(1)),
                read_volatile(p.add(2)),
                read_volatile(p.add(3)),
            );
            write_volatile(p.add(9), read_pcycle().wrapping_sub(start) as u32);
            write_volatile(p.add(10), r0);
            write_volatile(p.add(11), r1);
            if r0 == 0xdead_0001 {
                return (r0, i);
            }
        }
        (count, 0)
    }
}

// Signed byte GEMM with exact i32 output. One VTCM weight load feeds four
// independent dot products. Duplicate the last input for a partial group.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn int8(w: &WorkDesc, tid: u32) {
    let k = w.n_vecs;
    let m = w.partials[1] as u32;
    let n = w.partials[2] as u32;
    let mut t = 0;
    while t < n {
        let x = w.pb + t * k;
        let mut r = tid;
        while r < w.partials[0] as u32 {
            let (a, b, c, d): (i32, i32, i32, i32);
            unsafe {
                asm!(
                    "v4 = vxor(v4,v4)",
                    "v5 = vxor(v5,v5)",
                    "v6 = vxor(v6,v6)",
                    "v7 = vxor(v7,v7)",
                    "loop0(2f, {chunks})",
                    "2:",
                    "v8 = vmem({w}++#1)",
                    "v0 = vmem({x0}++#1)",
                    "v1 = vmem({x1}++#1)",
                    "v2 = vmem({x2}++#1)",
                    "v3 = vmem({x3}++#1)",
                    "v4.w += vrmpy(v8.b,v0.b)",
                    "v5.w += vrmpy(v8.b,v1.b)",
                    "v6.w += vrmpy(v8.b,v2.b)",
                    "{{ v7.w += vrmpy(v8.b,v3.b) }}:endloop0",
                    "r6 = #4",
                    "loop0(3f, #5)",
                    "3:",
                    "v0 = vror(v4,r6)",
                    "v1 = vror(v5,r6)",
                    "v2 = vror(v6,r6)",
                    "v3 = vror(v7,r6)",
                    "v4.w = vadd(v4.w,v0.w)",
                    "v5.w = vadd(v5.w,v1.w)",
                    "v6.w = vadd(v6.w,v2.w)",
                    "{{ v7.w = vadd(v7.w,v3.w); r6 = asl(r6,#1) }}:endloop0",
                    "r6 = #0",
                    "{a} = vextract(v4,r6)",
                    "{b} = vextract(v5,r6)",
                    "{c} = vextract(v6,r6)",
                    "{d} = vextract(v7,r6)",
                    w = inout(reg) w.pa + r*k => _,
                    x0 = inout(reg) x => _,
                    x1 = inout(reg) x + k*(n-t-1).min(1) => _,
                    x2 = inout(reg) x + k*(n-t-1).min(2) => _,
                    x3 = inout(reg) x + k*(n-t-1).min(3) => _,
                    chunks = in(reg) k/128,
                    a = out(reg) a, b = out(reg) b, c = out(reg) c, d = out(reg) d,
                    out("r6") _,
                    options(nostack),
                );
                let y = (w.out_va as *mut i32).add((t * m + r) as usize);
                write_volatile(y, a);
                if n - t > 1 {
                    write_volatile(y.add(m as usize), b);
                }
                if n - t > 2 {
                    write_volatile(y.add(2 * m as usize), c);
                }
                if n - t > 3 {
                    write_volatile(y.add(3 * m as usize), d);
                }
            }
            r += 4;
        }
        t += 4;
    }
}

// HMX unsigned activation x signed byte decode. Each 32-column block
// consumes one 128-byte row quartet. Four conversions slice the exact
// i32 accumulator into bytes; the 2^-14 plane provides the top byte.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hmx_u8s8() -> (u32, u32) {
    unsafe {
        let md = &*(MATVEC_DESC_ADDR as *const MatvecDesc);
        let k = read_volatile(&raw const md.k);
        let m = read_volatile(&raw const md.m);
        if k == 0 || k > 16384 || m == 0 || (m | k) & 31 != 0 {
            return (0xdead_0001, 32);
        }
        let mut status: u32;
        asm!("{} = ssr", out(reg) status, options(nomem, nostack));
        if status & 0x4400_0000 != 0x4400_0000 {
            asm!("ssr = {v}", "isync", v = in(reg) 0xe400_0000u32, options(nomem, nostack));
        }
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        let x = 0x3140_0000u32;
        let bias = 0x3100_0000u32;
        let out = 0x3108_0000u32;
        let mut bank = 0x3110_0000u32;
        let mut other = 0x3120_0000u32;
        let stride = k * 32;
        let tiles = m / 32;
        let batch = (1 << 20) / stride;
        dma_issue(desc, md.w_va, tiles.min(batch) * stride, bank);
        // Conversion scales select successive bytes of the integer dot.
        // The first three windows align to acc bytes zero through two. The
        // fourth, 2^-14, windows acc[30:23]; its top bit repeats the sign
        // because |dot| stays below 2^30, so the gather can rebuild byte
        // three with one arithmetic shift.
        for (b, scale) in [0x6000u32, 0x4000, 0x2000, 0x0400].iter().enumerate() {
            asm!("v0 = vsplat({s})", "v1 = vxor(v1,v1)",
                "vmem({p}+#0) = v0", "vmem({p}+#1) = v1",
                s = in(reg) *scale, p = in(reg) bias + 256*(b as u32), options(nostack));
        }
        asm!(
            "v1 = vxor(v1,v1)",
            "loop0(2f, {n})",
            "2:",
            "v0 = vmem({s}++#1)",
            "vmem({d}++#1) = v0",
            "loop1(3f, #15)",
            "3:",
            "{{ vmem({d}++#1) = v1 }}:endloop1",
            "{{ nop }}:endloop0",
            n = in(reg) k/32, s = inout(reg) md.x_va => _,
            d = inout(reg) x => _, options(nostack),
        );
        syncht();
        dma_wait();
        let mut first = 0;
        while first < tiles {
            let end = (first + batch).min(tiles);
            if end < tiles {
                dma_issue(desc, md.w_va + end * stride, (tiles-end).min(batch)*stride, other);
            }
            for tile in first..end {
                let w = bank + (tile-first)*stride;
                asm!(".word 0xa6e0c011", options(nostack)); // mxclracc
                for index in 0..k/32 {
                    asm!(".word 0x920041e0", ".word 0x9202e3e0", // activation.ub x weight.b
                        in("r0") x + index*2048, in("r1") 0x87cu32,
                        in("r2") w + index*1024, in("r3") 1023u32, options(nostack));
                }
                // Keep the accumulator, with saturation disabled, for all
                // four planes. Rs[0]=1 retains it between conversions.
                for b in 0..4 {
                    asm!(".word 0x9202c3fe", ".word 0xa6e3d710", ".word 0xa6e0c118",
                        in("r2") bias + b*256, in("r3") 0x8003u32,
                        in("r0") out + b*2048, in("r1") 0u32, options(nostack));
                }
                asm!(
                    "syncht",
                    "v0 = vmem({a}+#0)", "v1 = vmem({b}+#0)",
                    "v2 = vmem({c}+#0)", "v3 = vmem({d}+#0)",
                    "v5:4.b = vshuffoe(v1.b,v0.b)",
                    "v7:6.b = vshuffoe(v3.b,v2.b)",
                    "v9:8.h = vshuffoe(v6.h,v4.h)",
                    // The 2^-14 window holds acc[30:23]. Its top bit repeats
                    // the sign because |dot| stays below 2^30, so one
                    // arithmetic shift rebuilds byte three while the mask
                    // keeps the exact low bytes from the other planes.
                    "v9.w = vasr(v8.w,{one})",
                    "v10 = vsplat({low})",
                    "v11 = vsplat({high})",
                    "v8 = vand(v8,v10)",
                    "v9 = vand(v9,v11)",
                    "v8 = vor(v8,v9)",
                    "vmem({y}+#0) = v8",
                    one = in(reg) 1u32, low = in(reg) 0x00ffffffu32, high = in(reg) 0xff000000u32,
                    a = in(reg) out, b = in(reg) out+2048,
                    c = in(reg) out+4096, d = in(reg) out+6144,
                    y = in(reg) md.y_va + tile*128, options(nostack),
                );
            }
            if end < tiles { dma_wait(); }
            core::mem::swap(&mut bank, &mut other);
            first = end;
        }
        syncht();
        (m, k)
    }
}

// 7-packet dual-vrmpy HVX Q4->INT8 kernel (0.53125 B/weight, N=1 decode).
// Uses unsigned nibbles u4 = q + 8 in [0..15] and signed i8 activations x_s8 in [-128..+127]:
//   lo = w & 0x0F -> u_lo, hi = w & 0xF0 -> 16*u_hi (ZERO vasl shifts!)
//   Two independent accumulators (a_lo, a_hi) unlock BOTH HVX multipliers per packet via
//   V6_vrmpybus_acc (vrmpy(Vu.ub, Rt.b)) with scalar activation registers r16..r23 (ZERO x_rep!).
// Software-pipelined ping-pong across 4 stripes overlaps previous stripe's epilogue (vasr+vadd+vmpyie)
// with current stripe's loads and vrmpys -> 8.75 packets/tile (~9.3 pcycles/tile vs 11.88 DMA wire!).

// First stripe (s0): no previous epilogue, preloads w0 for next stripe ($next_src).
macro_rules! q4i8_dual_first {
    ($src:literal, $next_src:literal, $vmb:literal, $alo:literal, $ahi:literal, $smb:literal) => {
        concat!(
            "{{ v1 = vmem(", $src, "++#1); v4 = vand(v0, v24); v5 = vand(v0, v25) }}\n",
            "{{ v2 = vmem(", $src, "++#1); ", $alo, ".w = vrmpy(v4.ub, r6.b); ", $ahi, ".w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v3 = vmem(", $src, "++#1); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); ", $alo, ".w += vrmpy(v4.ub, r8.b); ", $ahi, ".w += vrmpy(v5.ub, r9.b) }}\n",
            "{{ v4 = vand(v3, v24); v5 = vand(v3, v25); ", $alo, ".w += vrmpy(v6.ub, r10.b); ", $ahi, ".w += vrmpy(v7.ub, r11.b) }}\n",
            "{{ v0 = vmem(", $next_src, "++#1); ", $smb, " = vand(", $vmb, ", v15); ", $alo, ".w += vrmpy(v4.ub, r12.b); ", $ahi, ".w += vrmpy(v5.ub, r13.b) }}\n",
            "{{ ", $vmb, ".uw = vlsr(", $vmb, ".uw, {sh8}); ", $alo, ".w = vadd(", $alo, ".w, v14.w) }}\n"
        )
    };
}

// Middle stripe (s1, s2): overlaps previous stripe epilogue ($plo/$phi/$pmb -> $pacc) and preloads $next_src.
macro_rules! q4i8_dual_mid {
    ($src:literal, $next_src:literal, $vmb:literal, $alo:literal, $ahi:literal, $smb:literal, $plo:literal, $phi:literal, $pmb:literal, $pacc:literal) => {
        concat!(
            "{{ v1 = vmem(", $src, "++#1); v4 = vand(v0, v24); v5 = vand(v0, v25); ", $phi, ".w = vasr(", $phi, ".w, {sh4}) }}\n",
            "{{ v2 = vmem(", $src, "++#1); ", $plo, ".w = vadd(", $plo, ".w, ", $phi, ".w); ", $alo, ".w = vrmpy(v4.ub, r6.b); ", $ahi, ".w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v3 = vmem(", $src, "++#1); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); ", $alo, ".w += vrmpy(v4.ub, r8.b); ", $ahi, ".w += vrmpy(v5.ub, r9.b) }}\n",
            "{{ v4 = vand(v3, v24); v5 = vand(v3, v25); ", $alo, ".w += vrmpy(v6.ub, r10.b); ", $ahi, ".w += vrmpy(v7.ub, r11.b) }}\n",
            "{{ v0 = vmem(", $next_src, "++#1); ", $smb, " = vand(", $vmb, ", v15); ", $alo, ".w += vrmpy(v4.ub, r12.b); ", $ahi, ".w += vrmpy(v5.ub, r13.b) }}\n",
            "{{ ", $vmb, ".uw = vlsr(", $vmb, ".uw, {sh8}); ", $alo, ".w = vadd(", $alo, ".w, v14.w); ", $pacc, ".w += vmpyie(", $plo, ".w, ", $pmb, ".uh) }}\n"
        )
    };
}

// Last stripe (s3, or s1 in 2-stripe): overlaps previous epilogue, no next preload.
macro_rules! q4i8_dual_last {
    ($src:literal, $vmb:literal, $alo:literal, $ahi:literal, $smb:literal, $plo:literal, $phi:literal, $pmb:literal, $pacc:literal) => {
        concat!(
            "{{ v1 = vmem(", $src, "++#1); v4 = vand(v0, v24); v5 = vand(v0, v25); ", $phi, ".w = vasr(", $phi, ".w, {sh4}) }}\n",
            "{{ v2 = vmem(", $src, "++#1); ", $plo, ".w = vadd(", $plo, ".w, ", $phi, ".w); ", $alo, ".w = vrmpy(v4.ub, r6.b); ", $ahi, ".w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v3 = vmem(", $src, "++#1); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); ", $alo, ".w += vrmpy(v4.ub, r8.b); ", $ahi, ".w += vrmpy(v5.ub, r9.b) }}\n",
            "{{ v4 = vand(v3, v24); v5 = vand(v3, v25); ", $alo, ".w += vrmpy(v6.ub, r10.b); ", $ahi, ".w += vrmpy(v7.ub, r11.b) }}\n",
            "{{ ", $smb, " = vand(", $vmb, ", v15); ", $alo, ".w += vrmpy(v4.ub, r12.b); ", $ahi, ".w += vrmpy(v5.ub, r13.b) }}\n",
            "{{ ", $vmb, ".uw = vlsr(", $vmb, ".uw, {sh8}); ", $alo, ".w = vadd(", $alo, ".w, v14.w); ", $pacc, ".w += vmpyie(", $plo, ".w, ", $pmb, ".uh) }}\n"
        )
    };
}

// 1-stripe fallback (m=32/64/96 tail): 9 packets/tile.
macro_rules! q4i8_dual_single {
    ($src:literal, $vmb:literal, $acc:literal) => {
        concat!(
            "{{ v1 = vmem(", $src, "++#1); v4 = vand(v0, v24); v5 = vand(v0, v25) }}\n",
            "{{ v2 = vmem(", $src, "++#1); v8.w = vrmpy(v4.ub, r6.b); v9.w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v3 = vmem(", $src, "++#1); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); v8.w += vrmpy(v4.ub, r8.b); v9.w += vrmpy(v5.ub, r9.b) }}\n",
            "{{ v4 = vand(v3, v24); v5 = vand(v3, v25); v8.w += vrmpy(v6.ub, r10.b); v9.w += vrmpy(v7.ub, r11.b) }}\n",
            "{{ v12 = vand(", $vmb, ", v15); v8.w += vrmpy(v4.ub, r12.b); v9.w += vrmpy(v5.ub, r13.b) }}\n",
            "{{ v9.w = vasr(v9.w, {sh4}); v8.w = vadd(v8.w, v14.w) }}\n",
            "{{ ", $vmb, ".uw = vlsr(", $vmb, ".uw, {sh8}); v8.w = vadd(v8.w, v9.w) }}\n",
            "{{ ", $acc, ".w += vmpyie(v8.w, v12.uh) }}\n"
        )
    };
}

// Dual-vrmpy group16 HVX Q3_K->INT8 kernel (640B/tile, unsigned u4 nibbles + signed i8 x_s8).
// v0 holds [mb_lo (u16), mb_hi (u16)]; v14 = vsplat(bias_lo), v13 = vsplat(bias_hi).
macro_rules! q4i8_g16_dual_stripe {
    ($src:literal, $acc:literal) => {
        concat!(
            "v0 = vmem(", $src, "+#0)\n",
            "{{ v1 = vmem(", $src, "+#1); v12.uw = vlsr(v0.uw, {sh16}) }}\n",
            "{{ v2 = vmem(", $src, "+#2); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v3 = vmem(", $src, "+#3); v8.w = vrmpy(v4.ub, r6.b); v9.w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); v1 = vmem(", $src, "+#4) }}\n",
            "{{ v4 = vand(v3, v24); v5 = vand(v3, v25); v8.w += vrmpy(v6.ub, r8.b); v9.w += vrmpy(v7.ub, r9.b) }}\n",
            "{{ v6 = vand(v1, v24); v7 = vand(v1, v25); v10.w = vrmpy(v4.ub, r10.b); v11.w = vrmpy(v5.ub, r11.b) }}\n",
            "{{ v9.w = vasr(v9.w, {sh4}); v10.w += vrmpy(v6.ub, r12.b); v11.w += vrmpy(v7.ub, r13.b) }}\n",
            "{{ v8.w = vadd(v8.w, v9.w); v11.w = vasr(v11.w, {sh4}); ", $src, " = add(", $src, ", #640) }}\n",
            "{{ v8.w = vadd(v8.w, v14.w); v10.w = vadd(v10.w, v11.w) }}\n",
            "{{ v10.w = vadd(v10.w, v13.w); ", $acc, ".w += vmpyie(v8.w, v0.uh) }}\n",
            "{{ ", $acc, ".w += vmpyie(v10.w, v12.uh) }}\n"
        )
    };
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hvx_q4_int8_g16_slice(
    w_base: u32,
    x_s8: u32,
    y_base: u32,
    htid: u32,
    n_row_tiles: u32,
    ktiles: u32,
) {
    let stride_q4 = ktiles * 640;
    let mut tile = htid;
    while tile + 12 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q4);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q4);
        let s2 = w_base.wrapping_add((tile + 8) * stride_q4);
        let s3 = w_base.wrapping_add((tile + 12) * stride_q4);
        let y0 = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "v22 = vxor(v22, v22)",
                "v23 = vxor(v23, v23)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); {px} = add({px}, #40) }}",
                "v14 = vsplat(r14)",
                "v13 = vsplat(r15)",
                q4i8_g16_dual_stripe!("{s0}", "v20"),
                q4i8_g16_dual_stripe!("{s1}", "v21"),
                q4i8_g16_dual_stripe!("{s2}", "v22"),
                q4i8_g16_dual_stripe!("{s3}", "v23"),
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "{{ vmem({y0}+#0) = v21; {y0} = add({y0}, #512) }}",
                "{{ vmem({y0}+#0) = v22; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v23",
                kt = in(reg) ktiles,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                s2 = inout(reg) s2 => _,
                s3 = inout(reg) s3 => _,
                px = inout(reg) x_s8 => _,
                y0 = inout(reg) y0 => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                sh4 = in(reg) 4u32,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 16;
    }
    while tile < n_row_tiles {
        let src = w_base.wrapping_add(tile * stride_q4);
        let y = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v20 = vxor(v20, v20)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); {px} = add({px}, #40) }}",
                "v14 = vsplat(r14)",
                "v13 = vsplat(r15)",
                q4i8_g16_dual_stripe!("{src}", "v20"),
                "{{ nop }}:endloop0",
                "vmem({y}+#0) = v20",
                kt = in(reg) ktiles,
                src = inout(reg) src => _,
                px = inout(reg) x_s8 => _,
                y = in(reg) y,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                sh4 = in(reg) 4u32,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 4;
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hvx_q4_int8_slice(
    w_base: u32,
    x_s8: u32,
    y_base: u32,
    htid: u32,
    n_row_tiles: u32,
    kgroups: u32,
) {
    let stride_q4 = kgroups * 2176;
    let mut tile = htid;
    while tile + 12 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q4);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q4);
        let s2 = w_base.wrapping_add((tile + 8) * stride_q4);
        let s3 = w_base.wrapping_add((tile + 12) * stride_q4);
        let y0 = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v15 = vsplat({ff})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "v22 = vxor(v22, v22)",
                "v23 = vxor(v23, v23)",
                "loop0(2f, {kg})",
                "2:",
                "v26 = vmem({s0}++#1)",
                "v27 = vmem({s1}++#1)",
                "v28 = vmem({s2}++#1)",
                "v29 = vmem({s3}++#1)",
                "loop1(3f, #4)",
                "3:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); v0 = vmem({s0}++#1); {px} = add({px}, #40) }}",
                "r14 = add(r14, r15)",
                "v14 = vsplat(r14)",
                q4i8_dual_first!("{s0}", "{s1}", "v26", "v8", "v9", "v12"),
                q4i8_dual_mid!("{s1}", "{s2}", "v27", "v10", "v11", "v13", "v8", "v9", "v12", "v20"),
                q4i8_dual_mid!("{s2}", "{s3}", "v28", "v8", "v9", "v12", "v10", "v11", "v13", "v21"),
                q4i8_dual_last!("{s3}", "v29", "v10", "v11", "v13", "v8", "v9", "v12", "v22"),
                "{{ v11.w = vasr(v11.w, {sh4}) }}",
                "{{ v10.w = vadd(v10.w, v11.w) }}",
                "{{ v23.w += vmpyie(v10.w, v13.uh) }}:endloop1",
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "{{ vmem({y0}+#0) = v21; {y0} = add({y0}, #512) }}",
                "{{ vmem({y0}+#0) = v22; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v23",
                kg = in(reg) kgroups,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                s2 = inout(reg) s2 => _,
                s3 = inout(reg) s3 => _,
                px = inout(reg) x_s8 => _,
                y0 = inout(reg) y0 => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 16;
    }
    while tile + 4 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q4);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q4);
        let y0 = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v15 = vsplat({ff})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "loop0(2f, {kg})",
                "2:",
                "v26 = vmem({s0}++#1)",
                "v27 = vmem({s1}++#1)",
                "loop1(3f, #4)",
                "3:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); v0 = vmem({s0}++#1); {px} = add({px}, #40) }}",
                "r14 = add(r14, r15)",
                "v14 = vsplat(r14)",
                q4i8_dual_first!("{s0}", "{s1}", "v26", "v8", "v9", "v12"),
                q4i8_dual_last!("{s1}", "v27", "v10", "v11", "v13", "v8", "v9", "v12", "v20"),
                "{{ v11.w = vasr(v11.w, {sh4}) }}",
                "{{ v10.w = vadd(v10.w, v11.w) }}",
                "{{ v21.w += vmpyie(v10.w, v13.uh) }}:endloop1",
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v21",
                kg = in(reg) kgroups,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                px = inout(reg) x_s8 => _,
                y0 = inout(reg) y0 => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 8;
    }
    while tile < n_row_tiles {
        let src = w_base.wrapping_add(tile * stride_q4);
        let y = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v15 = vsplat({ff})",
                "v20 = vxor(v20, v20)",
                "loop0(2f, {kg})",
                "2:",
                "v26 = vmem({src}++#1)",
                "loop1(3f, #4)",
                "3:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); v0 = vmem({src}++#1); {px} = add({px}, #40) }}",
                "r14 = add(r14, r15)",
                "v14 = vsplat(r14)",
                q4i8_dual_single!("{src}", "v26", "v20"),
                "{{ nop }}:endloop1",
                "{{ nop }}:endloop0",
                "vmem({y}+#0) = v20",
                kg = in(reg) kgroups,
                src = inout(reg) src => _,
                px = inout(reg) x_s8 => _,
                y = in(reg) y,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 4;
    }
}

// 13-packet N=2 dual-vrmpy HVX Q4->INT8 kernel (2 tokens per single weight DMA pass = 6.5 pkts/tok-tile!).
// Token 0 uses scalar r6..r13 + v14 (bias0); Token 1 uses vector v16..v19, v26..v29 + v13 (bias1).
macro_rules! q4i8_n2_stripe {
    ($src:literal, $vmb:literal, $acc0:literal, $acc1:literal) => {
        concat!(
            "{{ v0 = vmem(", $src, "++#1); v12 = vand(", $vmb, ", v15) }}\n",
            "{{ v1 = vmem(", $src, "++#1); v4 = vand(v0, v24); v5 = vand(v0, v25); ", $vmb, ".uw = vlsr(", $vmb, ".uw, {sh8}) }}\n",
            "{{ v2 = vmem(", $src, "++#1); v6 = vand(v1, v24); v8.w = vrmpy(v4.ub, r6.b); v9.w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v3 = vmem(", $src, "++#1); v7 = vand(v1, v25); v10.w = vrmpy(v4.ub, v16.b); v11.w = vrmpy(v5.ub, v17.b) }}\n",
            "{{ v4 = vand(v2, v24); v5 = vand(v2, v25); v8.w += vrmpy(v6.ub, r8.b); v9.w += vrmpy(v7.ub, r9.b) }}\n",
            "{{ v10.w += vrmpy(v6.ub, v18.b); v11.w += vrmpy(v7.ub, v19.b) }}\n",
            "{{ v6 = vand(v3, v24); v7 = vand(v3, v25); v8.w += vrmpy(v4.ub, r10.b); v9.w += vrmpy(v5.ub, r11.b) }}\n",
            "{{ v10.w += vrmpy(v4.ub, v26.b); v11.w += vrmpy(v5.ub, v27.b) }}\n",
            "{{ v8.w += vrmpy(v6.ub, r12.b); v9.w += vrmpy(v7.ub, r13.b) }}\n",
            "{{ v9.w = vasr(v9.w, {sh4}); v8.w = vadd(v8.w, v14.w); v10.w += vrmpy(v6.ub, v28.b); v11.w += vrmpy(v7.ub, v29.b) }}\n",
            "{{ v8.w = vadd(v8.w, v9.w); v11.w = vasr(v11.w, {sh4}); v10.w = vadd(v10.w, v13.w) }}\n",
            "{{ v10.w = vadd(v10.w, v11.w); ", $acc0, ".w += vmpyie(v8.w, v12.uh) }}\n",
            "{{ ", $acc1, ".w += vmpyie(v10.w, v12.uh) }}\n"
        )
    };
}

// Dual-token (N=2) group16 HVX Q3_K->INT8 kernel (640B/tile, 1 weight load serves 2 tokens!).
// Token 0: r6..r13, v14=bias_lo, v15=bias_hi. Token 1: v16..v19, v26..v29, v12=bias_lo, v13=bias_hi.
macro_rules! q4i8_g16_n2_stripe {
    ($src:literal, $acc0:literal, $acc1:literal) => {
        concat!(
            "v0 = vmem(", $src, "+#0)\n",
            "{{ v1 = vmem(", $src, "+#1); v31.uw = vlsr(v0.uw, {sh16}) }}\n",
            "{{ v2 = vmem(", $src, "+#2); v4 = vand(v1, v24); v5 = vand(v1, v25) }}\n",
            "{{ v3 = vmem(", $src, "+#3); v8.w = vrmpy(v4.ub, r6.b); v9.w = vrmpy(v5.ub, r7.b) }}\n",
            "{{ v1 = vmem(", $src, "+#4); v10.w = vrmpy(v4.ub, v16.b); v11.w = vrmpy(v5.ub, v17.b) }}\n",
            "{{ v6 = vand(v2, v24); v7 = vand(v2, v25); ", $src, " = add(", $src, ", #640) }}\n",
            "{{ v8.w += vrmpy(v6.ub, r8.b); v9.w += vrmpy(v7.ub, r9.b) }}\n",
            "{{ v10.w += vrmpy(v6.ub, v18.b); v11.w += vrmpy(v7.ub, v19.b) }}\n",
            "{{ v9.w = vasr(v9.w, {sh4}); v4 = vand(v3, v24); v5 = vand(v3, v25) }}\n",
            "{{ v11.w = vasr(v11.w, {sh4}); v8.w = vadd(v8.w, v9.w) }}\n",
            "{{ v10.w = vadd(v10.w, v11.w); v8.w = vadd(v8.w, v14.w) }}\n",
            "{{ v10.w = vadd(v10.w, v12.w); ", $acc0, ".w += vmpyie(v8.w, v0.uh) }}\n",
            "{{ ", $acc1, ".w += vmpyie(v10.w, v0.uh); v6 = vand(v1, v24); v7 = vand(v1, v25) }}\n",
            "{{ v8.w = vrmpy(v4.ub, r10.b); v9.w = vrmpy(v5.ub, r11.b) }}\n",
            "{{ v10.w = vrmpy(v4.ub, v26.b); v11.w = vrmpy(v5.ub, v27.b) }}\n",
            "{{ v8.w += vrmpy(v6.ub, r12.b); v9.w += vrmpy(v7.ub, r13.b) }}\n",
            "{{ v10.w += vrmpy(v6.ub, v28.b); v11.w += vrmpy(v7.ub, v29.b) }}\n",
            "{{ v9.w = vasr(v9.w, {sh4}) }}\n",
            "{{ v11.w = vasr(v11.w, {sh4}); v8.w = vadd(v8.w, v9.w) }}\n",
            "{{ v10.w = vadd(v10.w, v11.w); v8.w = vadd(v8.w, v15.w) }}\n",
            "{{ v10.w = vadd(v10.w, v13.w); ", $acc0, ".w += vmpyie(v8.w, v31.uh) }}\n",
            "{{ ", $acc1, ".w += vmpyie(v10.w, v31.uh) }}\n"
        )
    };
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hvx_q4_int8_g16_n2_slice(
    w_base: u32,
    x_s8: u32,
    y0_base: u32,
    y1_base: u32,
    htid: u32,
    n_row_tiles: u32,
    ktiles: u32,
) {
    let stride_q4 = ktiles * 640;
    let x1_base = x_s8 + 0x8000;
    let mut tile = htid;
    while tile + 4 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q4);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q4);
        let y0 = y0_base.wrapping_add(tile * 128);
        let y1 = y1_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "v22 = vxor(v22, v22)",
                "v23 = vxor(v23, v23)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px1}+#0); r9:8 = memd({px1}+#8) }}",
                "{{ r11:10 = memd({px1}+#16); r13:12 = memd({px1}+#24) }}",
                "{{ r15:14 = memd({px1}+#32); {px1} = add({px1}, #40) }}",
                "v16 = vsplat(r6)",
                "v17 = vsplat(r7)",
                "v18 = vsplat(r8)",
                "v19 = vsplat(r9)",
                "v26 = vsplat(r10)",
                "v27 = vsplat(r11)",
                "v28 = vsplat(r12)",
                "v29 = vsplat(r13)",
                "v12 = vsplat(r14)",
                "{{ v13 = vsplat(r15); r7:6 = memd({px0}+#0); r9:8 = memd({px0}+#8) }}",
                "{{ r11:10 = memd({px0}+#16); r13:12 = memd({px0}+#24) }}",
                "{{ r15:14 = memd({px0}+#32); {px0} = add({px0}, #40) }}",
                "v14 = vsplat(r14)",
                "v15 = vsplat(r15)",
                q4i8_g16_n2_stripe!("{s0}", "v20", "v21"),
                q4i8_g16_n2_stripe!("{s1}", "v22", "v23"),
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v22",
                "{{ vmem({y1}+#0) = v21; {y1} = add({y1}, #512) }}",
                "vmem({y1}+#0) = v23",
                kt = in(reg) ktiles,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                px0 = inout(reg) x_s8 => _,
                px1 = inout(reg) x1_base => _,
                y0 = inout(reg) y0 => _,
                y1 = inout(reg) y1 => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                sh4 = in(reg) 4u32,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 8;
    }
    while tile < n_row_tiles {
        let src = w_base.wrapping_add(tile * stride_q4);
        let y0 = y0_base.wrapping_add(tile * 128);
        let y1 = y1_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px1}+#0); r9:8 = memd({px1}+#8) }}",
                "{{ r11:10 = memd({px1}+#16); r13:12 = memd({px1}+#24) }}",
                "{{ r15:14 = memd({px1}+#32); {px1} = add({px1}, #40) }}",
                "v16 = vsplat(r6)",
                "v17 = vsplat(r7)",
                "v18 = vsplat(r8)",
                "v19 = vsplat(r9)",
                "v26 = vsplat(r10)",
                "v27 = vsplat(r11)",
                "v28 = vsplat(r12)",
                "v29 = vsplat(r13)",
                "v12 = vsplat(r14)",
                "{{ v13 = vsplat(r15); r7:6 = memd({px0}+#0); r9:8 = memd({px0}+#8) }}",
                "{{ r11:10 = memd({px0}+#16); r13:12 = memd({px0}+#24) }}",
                "{{ r15:14 = memd({px0}+#32); {px0} = add({px0}, #40) }}",
                "v14 = vsplat(r14)",
                "v15 = vsplat(r15)",
                q4i8_g16_n2_stripe!("{src}", "v20", "v21"),
                "{{ nop }}:endloop0",
                "vmem({y0}+#0) = v20",
                "vmem({y1}+#0) = v21",
                kt = in(reg) ktiles,
                src = inout(reg) src => _,
                px0 = inout(reg) x_s8 => _,
                px1 = inout(reg) x1_base => _,
                y0 = in(reg) y0,
                y1 = in(reg) y1,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                sh4 = in(reg) 4u32,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 4;
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hvx_q4_int8_n2_slice(
    w_base: u32,
    x_s8: u32,
    y0_base: u32,
    y1_base: u32,
    htid: u32,
    n_row_tiles: u32,
    kgroups: u32,
) {
    let stride_q4 = kgroups * 2176;
    let x1_base = x_s8 + 0x8000;
    let mut tile = htid;
    while tile + 4 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q4);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q4);
        let y0 = y0_base.wrapping_add(tile * 128);
        let y1 = y1_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v15 = vsplat({ff})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "v22 = vxor(v22, v22)",
                "v23 = vxor(v23, v23)",
                "loop0(2f, {kg})",
                "2:",
                "v30 = vmem({s0}++#1)",
                "v31 = vmem({s1}++#1)",
                "loop1(3f, #4)",
                "3:",
                "{{ r7:6 = memd({px1}+#0); r9:8 = memd({px1}+#8) }}",
                "{{ r11:10 = memd({px1}+#16); r13:12 = memd({px1}+#24) }}",
                "{{ r15:14 = memd({px1}+#32); {px1} = add({px1}, #40) }}",
                "{{ v16 = vsplat(r6); r14 = add(r14, r15) }}",
                "{{ v17 = vsplat(r7) }}",
                "{{ v18 = vsplat(r8) }}",
                "{{ v19 = vsplat(r9) }}",
                "{{ v26 = vsplat(r10) }}",
                "{{ v27 = vsplat(r11) }}",
                "{{ v28 = vsplat(r12) }}",
                "{{ v29 = vsplat(r13) }}",
                "{{ v13 = vsplat(r14); r7:6 = memd({px0}+#0); r9:8 = memd({px0}+#8) }}",
                "{{ r11:10 = memd({px0}+#16); r13:12 = memd({px0}+#24) }}",
                "{{ r15:14 = memd({px0}+#32); {px0} = add({px0}, #40) }}",
                "r14 = add(r14, r15)",
                "v14 = vsplat(r14)",
                q4i8_n2_stripe!("{s0}", "v30", "v20", "v21"),
                q4i8_n2_stripe!("{s1}", "v31", "v22", "v23"),
                "{{ nop }}:endloop1",
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v22",
                "{{ vmem({y1}+#0) = v21; {y1} = add({y1}, #512) }}",
                "vmem({y1}+#0) = v23",
                kg = in(reg) kgroups,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                px0 = inout(reg) x_s8 => _,
                px1 = inout(reg) x1_base => _,
                y0 = inout(reg) y0 => _,
                y1 = inout(reg) y1 => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 8;
    }
    while tile < n_row_tiles {
        let src = w_base.wrapping_add(tile * stride_q4);
        let y0 = y0_base.wrapping_add(tile * 128);
        let y1 = y1_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({ff0})",
                "v15 = vsplat({ff})",
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "loop0(2f, {kg})",
                "2:",
                "v30 = vmem({src}++#1)",
                "loop1(3f, #4)",
                "3:",
                "{{ r7:6 = memd({px1}+#0); r9:8 = memd({px1}+#8) }}",
                "{{ r11:10 = memd({px1}+#16); r13:12 = memd({px1}+#24) }}",
                "{{ r15:14 = memd({px1}+#32); {px1} = add({px1}, #40) }}",
                "{{ v16 = vsplat(r6); r14 = add(r14, r15) }}",
                "{{ v17 = vsplat(r7) }}",
                "{{ v18 = vsplat(r8) }}",
                "{{ v19 = vsplat(r9) }}",
                "{{ v26 = vsplat(r10) }}",
                "{{ v27 = vsplat(r11) }}",
                "{{ v28 = vsplat(r12) }}",
                "{{ v29 = vsplat(r13) }}",
                "{{ v13 = vsplat(r14); r7:6 = memd({px0}+#0); r9:8 = memd({px0}+#8) }}",
                "{{ r11:10 = memd({px0}+#16); r13:12 = memd({px0}+#24) }}",
                "{{ r15:14 = memd({px0}+#32); {px0} = add({px0}, #40) }}",
                "r14 = add(r14, r15)",
                "v14 = vsplat(r14)",
                q4i8_n2_stripe!("{src}", "v30", "v20", "v21"),
                "{{ nop }}:endloop1",
                "{{ nop }}:endloop0",
                "vmem({y0}+#0) = v20",
                "vmem({y1}+#0) = v21",
                kg = in(reg) kgroups,
                src = inout(reg) src => _,
                px0 = inout(reg) x_s8 => _,
                px1 = inout(reg) x1_base => _,
                y0 = in(reg) y0,
                y1 = in(reg) y1,
                f0f = in(reg) 0x0f0f_0f0fu32,
                ff0 = in(reg) 0xf0f0_f0f0u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 4;
    }
}

// 13-packet Q6_K->u8x8 HVX dual-vrmpy kernel (1152B/tile = 1.125 B/weight, N=1 decode).
// Tile layout: vec 0 = [mb_lo (u16), mb_hi (u16)], vec 1..8 = u8 weights (q_eff + 32 in [0..64]).
// Reuses compact 40B x_s8 (bias_lo/hi shifted left by 2 for -32*sum(x)).
macro_rules! q6_u8_dual_stripe {
    ($src:literal, $acc:literal) => {
        concat!(
            "v0 = vmem(", $src, "++#1)\n",
            "{{ v1 = vmem(", $src, "++#1); v12.uw = vlsr(v0.uw, {sh16}) }}\n",
            "v2 = vmem(", $src, "++#1)\n",
            "{{ v3 = vmem(", $src, "++#1); v8.w = vrmpy(v1.ub, r6.b); v9.w = vrmpy(v2.ub, r7.b) }}\n",
            "v4 = vmem(", $src, "++#1)\n",
            "{{ v5 = vmem(", $src, "++#1); v8.w += vrmpy(v3.ub, r8.b); v9.w += vrmpy(v4.ub, r9.b) }}\n",
            "{{ v6 = vmem(", $src, "++#1); v8.w = vadd(v8.w, v9.w) }}\n",
            "{{ v7 = vmem(", $src, "++#1); v10.w = vrmpy(v5.ub, r10.b); v11.w = vrmpy(v6.ub, r11.b); v8.w = vadd(v8.w, v14.w) }}\n",
            "{{ v1 = vmem(", $src, "++#1); ", $acc, ".w += vmpyie(v8.w, v0.uh) }}\n",
            "{{ v10.w += vrmpy(v7.ub, r12.b); v11.w += vrmpy(v1.ub, r13.b) }}\n",
            "v10.w = vadd(v10.w, v11.w)\n",
            "v10.w = vadd(v10.w, v13.w)\n",
            $acc, ".w += vmpyie(v10.w, v12.uh)\n"
        )
    };
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hvx_q6_u8_slice(
    w_base: u32,
    x_s8: u32,
    y_base: u32,
    htid: u32,
    n_row_tiles: u32,
    ktiles: u32,
) {
    let stride_q6 = ktiles * 1152;
    let mut tile = htid;
    while tile + 4 < n_row_tiles {
        let s0 = w_base.wrapping_add(tile * stride_q6);
        let s1 = w_base.wrapping_add((tile + 4) * stride_q6);
        let y0 = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v20 = vxor(v20, v20)",
                "v21 = vxor(v21, v21)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); {px} = add({px}, #40) }}",
                "{{ r14 = asl(r14, #2); r15 = asl(r15, #2) }}",
                "v14 = vsplat(r14)",
                "v13 = vsplat(r15)",
                q6_u8_dual_stripe!("{s0}", "v20"),
                q6_u8_dual_stripe!("{s1}", "v21"),
                "{{ nop }}:endloop0",
                "{{ vmem({y0}+#0) = v20; {y0} = add({y0}, #512) }}",
                "vmem({y0}+#0) = v21",
                kt = in(reg) ktiles,
                s0 = inout(reg) s0 => _,
                s1 = inout(reg) s1 => _,
                px = inout(reg) x_s8 => _,
                y0 = inout(reg) y0 => _,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 8;
    }
    while tile < n_row_tiles {
        let src = w_base.wrapping_add(tile * stride_q6);
        let y = y_base.wrapping_add(tile * 128);
        unsafe {
            asm!(
                "v20 = vxor(v20, v20)",
                "loop0(2f, {kt})",
                "2:",
                "{{ r7:6 = memd({px}+#0); r9:8 = memd({px}+#8) }}",
                "{{ r11:10 = memd({px}+#16); r13:12 = memd({px}+#24) }}",
                "{{ r15:14 = memd({px}+#32); {px} = add({px}, #40) }}",
                "{{ r14 = asl(r14, #2); r15 = asl(r15, #2) }}",
                "v14 = vsplat(r14)",
                "v13 = vsplat(r15)",
                q6_u8_dual_stripe!("{src}", "v20"),
                "{{ nop }}:endloop0",
                "vmem({y}+#0) = v20",
                kt = in(reg) ktiles,
                src = inout(reg) src => _,
                px = inout(reg) x_s8 => _,
                y = in(reg) y,
                sh16 = in(reg) 16u32,
                out("r6") _, out("r7") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _,
                out("r14") _, out("r15") _,
                options(nostack),
            );
        }
        tile += 4;
    }
}

// Parallel 4-thread HVX unpacker: q4i8 (2176 B / 4 ktiles) -> two exact s8 HMX weight buffers:
//   w_hi = q * (mb >> 4) in [-120..+105] (1024 B / ktile)
//   w_lo = q * (mb & 15) in [-120..+105] (1024 B / ktile)
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn unpack_q4i8_hmx_slice(
    w_q4: u32,
    w_hi: u32,
    w_lo: u32,
    start: u32,
    stride: u32,
    kgroups: u32,
) {
    let mut kg = start;
    while kg < kgroups {
        let src = w_q4.wrapping_add(kg * 2176);
        let d_hi = w_hi.wrapping_add(kg * 4096);
        let d_lo = w_lo.wrapping_add(kg * 4096);
        unsafe {
            asm!(
                "v24 = vsplat({f0f})",
                "v25 = vsplat({f08})",
                "v26 = vsplat({ff})",
                "v30 = vmem({src}++#1)",
                "loop0(2f, #4)",
                "2:",
                "v27 = vand(v30, v26)",
                "v30.uw = vlsr(v30.uw, {sh8})",
                "v28.w = vasl(v27.w, {sh8})",
                "v27 = vor(v27, v28)",
                "v28.w = vasl(v27.w, {sh16})",
                "v27 = vor(v27, v28)",
                "v29.uh = vlsr(v27.uh, {sh4})",
                "v28 = vand(v29, v24)",
                "v27 = vand(v27, v24)",
                "loop1(3f, #4)",
                "3:",
                "v0 = vmem({src}++#1)",
                "{{ v1 = vand(v0, v24); v2.uh = vlsr(v0.uh, {sh4}) }}",
                "{{ v1.b = vsub(v1.b, v25.b); v2 = vand(v2, v24) }}",
                "{{ v2.b = vsub(v2.b, v25.b); v5:4.h = vmpy(v1.b, v28.b) }}",
                "v9:8.h = vmpy(v2.b, v28.b)",
                "{{ v6.b = vshuffe(v5.b, v4.b); v5:4.h = vmpy(v1.b, v27.b) }}",
                "{{ vmem({dhi}++#1) = v6; v7.b = vshuffe(v9.b, v8.b); v9:8.h = vmpy(v2.b, v27.b) }}",
                "{{ vmem({dhi}++#1) = v7; v6.b = vshuffe(v5.b, v4.b) }}",
                "{{ vmem({dlo}++#1) = v6; v7.b = vshuffe(v9.b, v8.b) }}",
                "{{ vmem({dlo}++#1) = v7 }}:endloop1",
                "{{ nop }}:endloop0",
                src = inout(reg) src => _,
                dhi = inout(reg) d_hi => _,
                dlo = inout(reg) d_lo => _,
                f0f = in(reg) 0x0f0f_0f0fu32,
                f08 = in(reg) 0x0808_0808u32,
                ff = in(reg) 0x0000_00ffu32,
                sh4 = in(reg) 4u32,
                sh8 = in(reg) 8u32,
                sh16 = in(reg) 16u32,
                options(nostack),
            );
        }
        kg += stride;
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn gather_hmx_q4_int8_slice(
    out_hi: u32,
    out_lo: u32,
    y_tile_base: u32,
    htid: u32,
    n_tok: u32,
    y_tok_stride: u32,
) {
    let n_groups = (n_tok + 3) / 4;
    let mut g = htid;
    while g < n_groups {
        let off = g * 128;
        let base_t = g * 4;
        let y0 = y_tile_base + base_t * y_tok_stride;
        let y1 = if base_t + 1 < n_tok { y0 + y_tok_stride } else { 0 };
        let y2 = if base_t + 2 < n_tok { y0 + 2 * y_tok_stride } else { 0 };
        let y3 = if base_t + 3 < n_tok { y0 + 3 * y_tok_stride } else { 0 };
        unsafe {
            asm!(
                "v20 = vsplat({low})",
                "v21 = vsplat({high})",
                "v0 = vmem({ha}+#0)", "v1 = vmem({hb}+#0)",
                "v2 = vmem({hc}+#0)", "v3 = vmem({hd}+#0)",
                "v5:4.b = vshuffoe(v1.b, v0.b)",
                "v7:6.b = vshuffoe(v3.b, v2.b)",
                "v9:8.h = vshuffoe(v6.h, v4.h)",
                "v11:10.h = vshuffoe(v7.h, v5.h)",
                "v12.w = vasr(v8.w, {one})", "v8 = vand(v8, v20)", "v12 = vand(v12, v21)", "v8 = vor(v8, v12)", "v8.w = vasl(v8.w, {sh4})",
                "v12.w = vasr(v9.w, {one})", "v9 = vand(v9, v20)", "v12 = vand(v12, v21)", "v9 = vor(v9, v12)", "v9.w = vasl(v9.w, {sh4})",
                "v12.w = vasr(v10.w, {one})", "v10 = vand(v10, v20)", "v12 = vand(v12, v21)", "v10 = vor(v10, v12)", "v10.w = vasl(v10.w, {sh4})",
                "v12.w = vasr(v11.w, {one})", "v11 = vand(v11, v20)", "v12 = vand(v12, v21)", "v11 = vor(v11, v12)", "v11.w = vasl(v11.w, {sh4})",
                "v0 = vmem({la}+#0)", "v1 = vmem({lb}+#0)",
                "v2 = vmem({lc}+#0)", "v3 = vmem({ld}+#0)",
                "v5:4.b = vshuffoe(v1.b, v0.b)",
                "v7:6.b = vshuffoe(v3.b, v2.b)",
                "v17:16.h = vshuffoe(v6.h, v4.h)",
                "v19:18.h = vshuffoe(v7.h, v5.h)",
                "v12.w = vasr(v16.w, {one})", "v16 = vand(v16, v20)", "v12 = vand(v12, v21)", "v16 = vor(v16, v12)", "v8.w = vadd(v8.w, v16.w)",
                "v12.w = vasr(v17.w, {one})", "v17 = vand(v17, v20)", "v12 = vand(v12, v21)", "v17 = vor(v17, v12)", "v9.w = vadd(v9.w, v17.w)",
                "v12.w = vasr(v18.w, {one})", "v18 = vand(v18, v20)", "v12 = vand(v12, v21)", "v18 = vor(v18, v12)", "v10.w = vadd(v10.w, v18.w)",
                "v12.w = vasr(v19.w, {one})", "v19 = vand(v19, v20)", "v12 = vand(v12, v21)", "v19 = vor(v19, v12)", "v11.w = vadd(v11.w, v19.w)",
                "vmem({y0}+#0) = v8",
                "p0 = cmp.eq({y1}, #0)",
                "if (!p0) vmem({y1}+#0) = v10",
                "p0 = cmp.eq({y2}, #0)",
                "if (!p0) vmem({y2}+#0) = v9",
                "p0 = cmp.eq({y3}, #0)",
                "if (!p0) vmem({y3}+#0) = v11",
                one = in(reg) 1u32, sh4 = in(reg) 4u32,
                low = in(reg) 0x00ff_ffffu32, high = in(reg) 0xff00_0000u32,
                ha = in(reg) out_hi + off, hb = in(reg) out_hi + 2048 + off,
                hc = in(reg) out_hi + 4096 + off, hd = in(reg) out_hi + 6144 + off,
                la = in(reg) out_lo + off, lb = in(reg) out_lo + 2048 + off,
                lc = in(reg) out_lo + 4096 + off, ld = in(reg) out_lo + 6144 + off,
                y0 = in(reg) y0, y1 = in(reg) y1, y2 = in(reg) y2, y3 = in(reg) y3,
                out("p0") _,
                options(nostack),
            );
        }
        g += 4;
    }
}

// Exact INT8 HMX prefill (N <= 32 tokens) on existing q4i8 (2176 B) tiles:
//   acc = (HMX(A_u8, q*(mb>>4)) << 4) + HMX(A_u8, q*(mb&15)).
#[inline(never)]
#[unsafe(link_section = ".kernels")]
unsafe fn hmx_q4_int8_prefill(w_va: u32, m: u32, k: u32, n_tok: u32) -> (u32, u32) {
    unsafe {
        let mut status: u32;
        asm!("{} = ssr", out(reg) status, options(nomem, nostack));
        if status & 0x4400_0000 != 0x4400_0000 {
            asm!("ssr = {v}", "isync", v = in(reg) 0xe400_0000u32, options(nomem, nostack));
        }
        let md = &*(MATVEC_DESC_ADDR as *const MatvecDesc);
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        let bias = 0x3100_0000u32;
        let out_hi = 0x3100_8000u32;
        let out_lo = 0x3100_A000u32;
        let x_vtcm = 0x3102_0000u32; // up to 1 MB (512 ktiles * 2048 B)
        let mut w_hi_cur = 0x3112_0000u32; // 512 KB ping-pong A
        let mut w_lo_cur = 0x311A_0000u32; // 512 KB ping-pong A
        let mut w_hi_nxt = 0x3122_0000u32; // 512 KB ping-pong B
        let mut w_lo_nxt = 0x312A_0000u32; // 512 KB ping-pong B
        let mut bank = 0x3132_0000u32;     // 2.375 MB DMA double buffer A
        let mut other = 0x3158_0000u32;    // 2.375 MB DMA double buffer B
        let ktiles = k / 32;
        let kgroups = k / 128;
        let stride_q4 = kgroups * 2176;
        let tiles = m / 32;
        let batch = (0x0026_0000u32 / stride_q4).clamp(1, 32);

        for (b, scale) in [0x6000u32, 0x4000, 0x2000, 0x0400].iter().enumerate() {
            asm!("v0 = vsplat({s})", "v1 = vxor(v1,v1)",
                "vmem({p}+#0) = v0", "vmem({p}+#1) = v1",
                s = in(reg) *scale, p = in(reg) bias + 256 * (b as u32), options(nostack));
        }
        // DMA packed X_u8 (ktiles * 2048 B = full 64-token HMX tiles) directly into x_vtcm!
        dma_issue(desc, md.x_va, ktiles * 2048, x_vtcm);
        dma_wait();
        let end0 = tiles.min(batch);
        dma_issue(desc, w_va, end0 * stride_q4, bank);
        dma_wait();

        let wd = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        let y_tok_stride = m * 4;
        let mut first = 0;
        while first < tiles {
            let end = (first + batch).min(tiles);
            if end < tiles {
                let next_end = (end + batch).min(tiles);
                dma_issue(desc, w_va + end * stride_q4, (next_end - end) * stride_q4, other);
            }
            // Unpack the first tile of this batch across all 4 threads into (w_hi_cur, w_lo_cur).
            wd.pa = bank;
            wd.pb = w_hi_cur;
            wd.out_va = w_lo_cur;
            wd.n_vecs = kgroups;
            wd.op = 27;
            wd.done.store(0, Ordering::Release);
            wd.epoch.fetch_add(1, Ordering::Release);
            unpack_q4i8_hmx_slice(bank, w_hi_cur, w_lo_cur, 0, 4, kgroups);
            while wd.done.load(Ordering::Acquire) < 3 {
                asm!("pause(#4)", options(nomem, nostack));
            }
            syncht();

            for tile in first..end {
                let has_next = tile + 1 < end;
                if has_next {
                    // Overlap: T1..T3 unpack tile+1 into (w_hi_nxt, w_lo_nxt) while T0 runs HMX!
                    wd.pa = bank + (tile + 1 - first) * stride_q4;
                    wd.pb = w_hi_nxt;
                    wd.out_va = w_lo_nxt;
                    wd.n_vecs = kgroups;
                    wd.op = 28;
                    wd.done.store(0, Ordering::Release);
                    wd.epoch.fetch_add(1, Ordering::Release);
                }

                // HMX Pass 1: w_hi = q * (mb >> 4)
                asm!(".word 0xa6e0c011", options(nostack));
                for idx in 0..ktiles {
                    asm!(".word 0x920041e0", ".word 0x9202e3e0",
                        in("r0") x_vtcm + idx * 2048, in("r1") 0x87cu32,
                        in("r2") w_hi_cur + idx * 1024, in("r3") 1023u32, options(nostack));
                }
                for b in 0..4u32 {
                    asm!(".word 0x9202c3fe", ".word 0xa6e3d710", ".word 0xa6e0c118",
                        in("r2") bias + b * 256, in("r3") 0x8003u32,
                        in("r0") out_hi + b * 2048, in("r1") 0u32, options(nostack));
                }

                // HMX Pass 2: w_lo = q * (mb & 15)
                asm!(".word 0xa6e0c011", options(nostack));
                for idx in 0..ktiles {
                    asm!(".word 0x920041e0", ".word 0x9202e3e0",
                        in("r0") x_vtcm + idx * 2048, in("r1") 0x87cu32,
                        in("r2") w_lo_cur + idx * 1024, in("r3") 1023u32, options(nostack));
                }
                for b in 0..4u32 {
                    asm!(".word 0x9202c3fe", ".word 0xa6e3d710", ".word 0xa6e0c118",
                        in("r2") bias + b * 256, in("r3") 0x8003u32,
                        in("r0") out_lo + b * 2048, in("r1") 0u32, options(nostack));
                }
                if has_next {
                    while wd.done.load(Ordering::Acquire) < 3 {
                        asm!("pause(#4)", options(nomem, nostack));
                    }
                }
                syncht();

                // 4-thread parallel gather of up to 64 tokens from out_hi/out_lo -> md.y_va.
                let y_tile_base = md.y_va + tile * 128;
                wd.pa = out_hi;
                wd.pb = out_lo;
                wd.out_va = y_tile_base;
                wd.n_vecs = n_tok;
                wd.partials[0] = y_tok_stride as i32;
                wd.op = 29;
                wd.done.store(0, Ordering::Release);
                wd.epoch.fetch_add(1, Ordering::Release);
                gather_hmx_q4_int8_slice(out_hi, out_lo, y_tile_base, 0, n_tok, y_tok_stride);
                while wd.done.load(Ordering::Acquire) < 3 {
                    asm!("pause(#4)", options(nomem, nostack));
                }

                if has_next {
                    core::mem::swap(&mut w_hi_cur, &mut w_hi_nxt);
                    core::mem::swap(&mut w_lo_cur, &mut w_lo_nxt);
                }
            }
            if end < tiles {
                dma_wait();
            }
            core::mem::swap(&mut bank, &mut other);
            first = end;
        }
        syncht();
        (m, k)
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hmx_q4_int8(pa_lo: u32, pa_hi: u32, mode: u32) -> (u32, u32) {
    unsafe {
        crate::npusr::invalidate_vtcm_cache();
        let group16 = (mode & 0x100) != 0;
        let is_n2 = (mode & 0x200) != 0;
        let is_q6 = (mode & 0x400) != 0;
        let is_prefill = (mode & 0x800) != 0;
        let n_slots = mode & 0xFF;
        let md = &*(MATVEC_DESC_ADDR as *const MatvecDesc);
        let k = read_volatile(&raw const md.k);
        let m = read_volatile(&raw const md.m);
        if k == 0 || k > 16384 || m == 0 || (m & 31) != 0 || (if group16 || is_q6 { (k & 31) != 0 } else { (k & 127) != 0 }) {
            return (0xdead_0001, 33);
        }
        // Inline JTLB mapping (15 ns/slot) when driver passes 36-bit SMMU IOVA in (pa_lo, pa_hi):
        // eliminates 1-2 extra CMD_MAP_WINDOW mailbox round-trips per matmul for any model size (4B..100B).
        let w_va = if n_slots > 0 && n_slots <= DYN_TLB_SLOTS {
            let mut p_lo = pa_lo & !0x00FF_FFFFu32;
            let mut p_hi = pa_hi;
            let mut i = 0u32;
            while i < n_slots {
                let va = 0x4000_0000u32 + (i << 24);
                let (hi, lo) = make_tlb_pa(va, p_lo, p_hi, PAGE_16M, 0x7, CACHE_L1_L2_WB);
                tlbw(DYN_TLB_BASE + i, hi, lo);
                let (next_lo, carry) = p_lo.overflowing_add(0x0100_0000);
                p_lo = next_lo;
                if carry {
                    p_hi = p_hi.wrapping_add(1);
                }
                i += 1;
            }
            isync();
            dma_tlb_sync();
            0x4000_0000u32 + (pa_lo & 0x00FF_FFFFu32)
        } else {
            read_volatile(&raw const md.w_va)
        };
        if is_prefill {
            let n_tok = ((mode >> 12) & 0x3F) + 1;
            return hmx_q4_int8_prefill(w_va, m, k, n_tok);
        }
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        let x_vtcm = 0x3100_0000u32;     // DMA staging in VTCM
        let x_s8 = 0x8b92_0000u32;       // 64 KB L1D+L2 WB cached buffer for 1-cycle scalar memd!
        let mut bank = 0x310A_0000u32;   // 3.375 MB DMA double buffer A (lower 4 MB VTCM page)
        let mut other = 0x3140_0000u32;  // 3.375 MB DMA double buffer B (upper 4 MB VTCM page)
        let ktiles = k / 32;
        let k_arg = if group16 || is_q6 { ktiles } else { k / 128 };
        let stride_q4 = if is_q6 { ktiles * 1152 } else if group16 { ktiles * 640 } else { k_arg * 2176 };
        let tiles = m / 32;
        let raw_batch = 0x0036_0000u32 / stride_q4;
        let batch = if raw_batch >= 16 {
            16
        } else if raw_batch >= 4 {
            raw_batch & !3u32
        } else {
            raw_batch.max(1)
        };
        // DMA compact x_s8 (ktiles * 40 B <= 20 KB) into VTCM, then stage into L1D-cached 0x8b92_0000
        // (and token 1 into 0x8b92_8000 for N=2!) while batch 0 weights DMA into bank!
        let x_bytes = ktiles * 40;
        let x_stride = (x_bytes + 127) & !127;
        let x_vecs = x_stride / 128;
        dma_issue(desc, md.x_va, x_bytes, x_vtcm);
        dma_wait();
        if is_n2 {
            dma_issue(desc, md.x_va + x_stride, x_bytes, x_vtcm + 0x8000);
            dma_wait();
        }
        let end0 = tiles.min(batch);
        dma_issue(desc, w_va, end0 * stride_q4, bank);
        asm!(
            "loop0(2f, {nv})",
            "2:",
            "v0 = vmem({s}++#1)",
            "{{ vmem({d}++#1) = v0 }}:endloop0",
            nv = in(reg) x_vecs,
            s = inout(reg) x_vtcm => _,
            d = inout(reg) x_s8 => _,
            options(nostack),
        );
        if is_n2 {
            let s1 = x_vtcm + 0x8000;
            let d1 = x_s8 + 0x8000;
            asm!(
                "loop0(2f, {nv})",
                "2:",
                "v0 = vmem({s}++#1)",
                "{{ vmem({d}++#1) = v0 }}:endloop0",
                nv = in(reg) x_vecs,
                s = inout(reg) s1 => _,
                d = inout(reg) d1 => _,
                options(nostack),
            );
        }
        syncht();
        dma_wait();

        let wd = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        let mut first = 0;
        while first < tiles {
            let end = (first + batch).min(tiles);
            if end < tiles {
                let next_end = (end + batch).min(tiles);
                dma_issue(desc, w_va + end * stride_q4, (next_end - end) * stride_q4, other);
            }
            let n_batch_rows = end - first;
            let y_batch = md.y_va + first * 128;
            let y1_batch = md.y_va + m * 4 + first * 128;
            wd.pa = bank;
            wd.pb = x_s8;
            wd.out_va = y_batch;
            wd.n_vecs = k_arg;
            wd.partials[0] = n_batch_rows as i32;
            wd.partials[1] = y1_batch as i32;
            wd.op = if is_q6 { 26 } else if is_n2 && group16 { 30 } else if is_n2 { 25 } else if group16 { 24 } else { 23 };
            wd.done.store(0, Ordering::Release);
            wd.epoch.fetch_add(1, Ordering::Release);
            if is_q6 {
                hvx_q6_u8_slice(bank, x_s8, y_batch, 0, n_batch_rows, ktiles);
            } else if is_n2 && group16 {
                hvx_q4_int8_g16_n2_slice(bank, x_s8, y_batch, y1_batch, 0, n_batch_rows, ktiles);
            } else if is_n2 {
                hvx_q4_int8_n2_slice(bank, x_s8, y_batch, y1_batch, 0, n_batch_rows, k_arg);
            } else if group16 {
                hvx_q4_int8_g16_slice(bank, x_s8, y_batch, 0, n_batch_rows, ktiles);
            } else {
                hvx_q4_int8_slice(bank, x_s8, y_batch, 0, n_batch_rows, k_arg);
            }
            while wd.done.load(Ordering::Acquire) < 3 {
                asm!("pause(#4)", options(nomem, nostack));
            }
            if end < tiles {
                dma_wait();
            }
            core::mem::swap(&mut bank, &mut other);
            first = end;
        }
        syncht();
        (m, k)
    }
}
