//! Bare-metal bridge for CMD_NPUSR_CONV (op 34) and CMD_NPUMF_V21 (op 35).

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, Ordering};

use crate::mmu::{
    CACHE_L1_L2_WB, CACHE_NONE_SHARED, DYN_TLB_BASE, DYN_TLB_SLOTS, PAGE_16M, isync,
    make_tlb_pa, read_pcycle, syncht, tlbw,
};
use crate::TELEM_ADDR;

type WorkerFn = extern "C" fn(*mut u8);

/* Worker dispatch lives at the top of uncached VTCM (4 KB reserved above
 * all legacy/HMX buffers) so wakeup is low-latency and arguments never sit
 * in a stale private L1 line.  Layout per slot:
 * [0]=fn, [1]=arg, [2]=go, [3]=done. */
pub(crate) const WORKER_CTL_BASE: u32 = 0x317FF000;
#[inline(always)]
unsafe fn worker_atomic(slot: usize, field: usize) -> &'static AtomicU32 {
    unsafe { &*((WORKER_CTL_BASE as usize + (slot * 4 + field) * 4) as *const AtomicU32) }
}
#[unsafe(no_mangle)]
pub extern "C" fn ocdsp_worker_ctl_init() {
    for i in 0..12usize {
        unsafe {
            write_volatile((WORKER_CTL_BASE as usize + i * 4) as *mut u32, 0);
        }
    }
    unsafe { asm!("syncht", options(nostack, preserves_flags)) };
}

#[repr(C)]
struct OcdspNpusrCall {
    in_ptr: *const u8,
    w_ptr: *const u8,
    w_len: u32,
    out_ptr: *mut u8,
    w2: u32,
    h2: u32,
    n_layers: u32,
    iters: u32,
    cb_in: [u32; 16],
    cb_out: [u32; 16],
    usecs: u64,
    phases: [u64; 4],
}

#[repr(C)]
struct OcdspNpumfCall {
    in_ptr: *const u8,
    w_ptr: *const u8,
    w_len: u32,
    out_ptr: *mut u8,
    out_len: u32,
    scratch_ptr: *mut u8,
    scratch_len: u32,
    flags: u32,
    stages: [i32; 128],
    usecs: u64,
    phases: [u64; 8],
}

#[repr(C)]
struct OcdspFsrCall {
    in_ptr: *const u8,
    w_ptr: *const u8,
    out_ptr: *mut u8,
    scratch_ptr: *mut u8,
    w_len: u32,
    scratch_len: u32,
    flags: u32,
    in_len: u32,
    out_len: u32,
    reserved: u32,
    usecs: u64,
    phases: [u64; 8],
    err: u32,
}

#[repr(C)]
struct OcdspNnCall {
    op: u32,
    n: u32,
    count: u32,
    aux0: u32,
    aux1: u32,
    aux2: u32,
    fparam0: f32,
    fparam1: f32,
    a: *mut u8,
    b: *mut u8,
    c: *mut u8,
    d: *mut u8,
    e: *mut u8,
    f: *mut u8,
}

unsafe extern "C" {
    static mut __npusr_bss_start: u32;
    static mut __npusr_bss_end: u32;
    fn npusr_bare_run_sr(c: *mut OcdspNpusrCall) -> u32;
    fn npusr_bare_run_mf(c: *mut OcdspNpumfCall) -> u32;
    fn fsr_lite_setup(c: *mut OcdspFsrCall) -> u32;
    fn fsr_lite_run_t0(c: *mut OcdspFsrCall);
    fn fsr_lite_worker(htid: u32);
    fn fsr_worker_arrive(htid: u32, stage: u32);
    fn fsr_lite_dump_debug(out: *mut u8);
    fn npusr_invalidate_vtcm_cache();
    fn npusr_fsr_preserve_mf_vtcm();
    fn ocdsp_q40_swiglu(pair: *const u8, out: *mut u8, limit: u32);
    fn ocdsp_q40_prepare(x: *const u8);
    fn ocdsp_nn_exec(c: *const OcdspNnCall) -> u32;
}

#[unsafe(no_mangle)]
pub extern "C" fn ocdsp_read_pcycle() -> u64 {
    unsafe { read_pcycle() }
}

#[unsafe(no_mangle)]
pub extern "C" fn ocdsp_spawn_worker(slot: i32, f: WorkerFn, arg: *mut u8) -> i32 {
    if slot < 0 || slot >= 3 {
        return -1;
    }
    let idx = slot as usize;
    unsafe {
        worker_atomic(idx, 3).store(0, Ordering::Relaxed);
        worker_atomic(idx, 0).store(f as usize as u32, Ordering::Relaxed);
        worker_atomic(idx, 1).store(arg as usize as u32, Ordering::Relaxed);
        worker_atomic(idx, 2).store(1, Ordering::Release);
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn ocdsp_join_worker(slot: i32) {
    if slot < 0 || slot >= 3 {
        return;
    }
    let idx = slot as usize;
    unsafe {
        while worker_atomic(idx, 3).load(Ordering::Acquire) == 0 {
            asm!("pause(#8)", options(nomem, nostack, preserves_flags));
        }
    }
}

/// Polled by hardware worker threads T1..T3 (`htid` = 1..3) in `worker_loop`.
#[inline(always)]
pub(crate) unsafe fn poll_worker(htid: u32) -> bool {
    let idx = (htid - 1) as usize;
    if idx < 3 {
        let go = unsafe { worker_atomic(idx, 2).load(Ordering::Acquire) };
        if go != 0 {
            let f_addr = unsafe { worker_atomic(idx, 0).load(Ordering::Relaxed) };
            let arg = unsafe { worker_atomic(idx, 1).load(Ordering::Relaxed) } as *mut u8;
            unsafe { worker_atomic(idx, 2).store(0, Ordering::Relaxed) };
            if f_addr != 0 {
                unsafe { isync() };
                let f: WorkerFn = unsafe { core::mem::transmute(f_addr as usize) };
                f(arg);
                unsafe { syncht() };
            }
            unsafe { worker_atomic(idx, 3).store(1, Ordering::Release) };
            return true;
        }
    }
    false
}

pub(crate) unsafe fn zero_bss() {
    unsafe {
        let mut p = &raw mut __npusr_bss_start;
        let end = &raw mut __npusr_bss_end;
        while p < end {
            write_volatile(p, 0);
            p = p.add(1);
        }
        syncht();
    }
}

#[inline(always)]
pub(crate) unsafe fn invalidate_vtcm_cache() {
    unsafe { npusr_invalidate_vtcm_cache() };
}

/// Map a 36-bit physical/SMMU buffer into consecutive 16 MB JTLB slots starting at `*slot`.
/// Returns the mapped VA (with intra-16MB offset preserved), or 0 if out of slots.
unsafe fn map_buf(pa_lo: u32, pa_hi: u32, len: u32, cache: u32, slot: &mut u32) -> u32 {
    if len == 0 {
        return 0;
    }
    let off = pa_lo & 0x00FF_FFFF;
    let base_lo = pa_lo & !0x00FF_FFFF;
    let span = (off as u64) + (len as u64);
    let count = ((span + 0x00FF_FFFF) >> 24) as u32;
    if *slot + count > DYN_TLB_SLOTS {
        return 0;
    }
    let start_slot = *slot;
    let mut p_lo = base_lo;
    let mut p_hi = pa_hi;
    let mut i = 0u32;
    while i < count {
        let va = 0x4000_0000u32 + ((start_slot + i) << 24);
        let (hi, lo) = make_tlb_pa(va, p_lo, p_hi, PAGE_16M, 0x7, cache);
        unsafe { tlbw(DYN_TLB_BASE + start_slot + i, hi, lo) };
        let (next_lo, carry) = p_lo.overflowing_add(0x0100_0000);
        p_lo = next_lo;
        if carry {
            p_hi = p_hi.wrapping_add(1);
        }
        i += 1;
    }
    *slot += count;
    0x4000_0000u32 + (start_slot << 24) + off
}

#[inline(always)]
unsafe fn ensure_hmx_ssr() {
    let mut status: u32;
    unsafe {
        asm!("{} = ssr", out(reg) status, options(nomem, nostack));
        if status & 0x4400_0000 != 0x4400_0000 {
            asm!("ssr = {v}", "isync", v = in(reg) 0xe400_0000u32, options(nomem, nostack));
        }
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run_sr_cmd() -> (u32, u32) {
    unsafe {
        ensure_hmx_ssr();
        let m = (TELEM_ADDR + 0x100) as *const u32;
        let in_lo = read_volatile(m.add(0));
        let in_hi = read_volatile(m.add(1));
        let in_len = read_volatile(m.add(2));
        let w_lo = read_volatile(m.add(3));
        let w_hi = read_volatile(m.add(4));
        let w_len = read_volatile(m.add(5));
        let out_lo = read_volatile(m.add(6));
        let out_hi = read_volatile(m.add(7));
        let out_len = read_volatile(m.add(8));

        let mut slot = 0u32;
        let in_va = map_buf(in_lo, in_hi, in_len, CACHE_NONE_SHARED, &mut slot);
        let w_va = map_buf(w_lo, w_hi, w_len, CACHE_NONE_SHARED, &mut slot);
        let out_va = map_buf(out_lo, out_hi, out_len, CACHE_NONE_SHARED, &mut slot);
        isync();
        if in_va == 0 || w_va == 0 || out_va == 0 {
            return (0x200 + 40, slot);
        }

        let mut call = OcdspNpusrCall {
            in_ptr: in_va as *const u8,
            w_ptr: w_va as *const u8,
            w_len,
            out_ptr: out_va as *mut u8,
            w2: read_volatile(m.add(9)),
            h2: read_volatile(m.add(10)),
            n_layers: read_volatile(m.add(11)),
            iters: read_volatile(m.add(12)),
            cb_in: [0; 16],
            cb_out: [0; 16],
            usecs: 0,
            phases: [0; 4],
        };
        for i in 0..16 {
            call.cb_in[i] = read_volatile(m.add(13 + i));
            call.cb_out[i] = read_volatile(m.add(29 + i));
        }

        let err = npusr_bare_run_sr(&raw mut call);
        syncht();

        let res = (TELEM_ADDR + 0x500) as *mut u64;
        write_volatile(res.add(0), call.usecs);
        for i in 0..4 {
            write_volatile(res.add(1 + i), call.phases[i]);
        }
        syncht();
        (err, call.usecs as u32)
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run_mf_cmd() -> (u32, u32) {
    unsafe {
        ensure_hmx_ssr();
        let m = (TELEM_ADDR + 0x100) as *const u32;
        let in_lo = read_volatile(m.add(0));
        let in_hi = read_volatile(m.add(1));
        let in_len = read_volatile(m.add(2));
        let w_lo = read_volatile(m.add(3));
        let w_hi = read_volatile(m.add(4));
        let w_len = read_volatile(m.add(5));
        let out_lo = read_volatile(m.add(6));
        let out_hi = read_volatile(m.add(7));
        let out_len = read_volatile(m.add(8));
        let scr_lo = read_volatile(m.add(9));
        let scr_hi = read_volatile(m.add(10));
        let scr_len = read_volatile(m.add(11));

        let mut slot = 0u32;
        let in_va = map_buf(in_lo, in_hi, in_len, CACHE_NONE_SHARED, &mut slot);
        let w_va = map_buf(w_lo, w_hi, w_len, CACHE_NONE_SHARED, &mut slot);
        let out_va = map_buf(out_lo, out_hi, out_len, CACHE_NONE_SHARED, &mut slot);
        let scr_va = map_buf(scr_lo, scr_hi, scr_len, CACHE_L1_L2_WB, &mut slot);
        isync();
        if in_va == 0 || w_va == 0 || out_va == 0 || scr_va == 0 {
            return (0x200 + 41, slot);
        }

        let mut call = OcdspNpumfCall {
            in_ptr: in_va as *const u8,
            w_ptr: w_va as *const u8,
            w_len,
            out_ptr: out_va as *mut u8,
            out_len,
            scratch_ptr: scr_va as *mut u8,
            scratch_len: scr_len,
            flags: read_volatile(m.add(12)),
            stages: [0; 128],
            usecs: 0,
            phases: [0; 8],
        };
        for i in 0..128 {
            call.stages[i] = read_volatile(m.add(13 + i)) as i32;
        }

        let err = npusr_bare_run_mf(&raw mut call);
        asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));

        let res = (TELEM_ADDR + 0x500) as *mut u64;
        write_volatile(res.add(0), call.usecs);
        for i in 0..8 {
            write_volatile(res.add(1 + i), call.phases[i]);
        }
        syncht();
        (err, call.usecs as u32)
    }
}

#[inline(never)]
#[unsafe(link_section = ".fsr")]
pub(crate) unsafe fn run_fsr_cmd() -> (u32, u32) {
    unsafe {
        ensure_hmx_ssr();
        let m = (TELEM_ADDR + 0x100) as *const u32;
        let in_lo = read_volatile(m.add(0));
        let in_hi = read_volatile(m.add(1));
        let in_len = read_volatile(m.add(2));
        let w_lo = read_volatile(m.add(3));
        let w_hi = read_volatile(m.add(4));
        let w_len = read_volatile(m.add(5));
        let out_lo = read_volatile(m.add(6));
        let out_hi = read_volatile(m.add(7));
        let out_len = read_volatile(m.add(8));
        let scr_lo = read_volatile(m.add(9));
        let scr_hi = read_volatile(m.add(10));
        let scr_len = read_volatile(m.add(11));
        let flags = read_volatile(m.add(12));
        let diag = (TELEM_ADDR + 0x600) as *mut u32;
        write_volatile(diag.add(4), 40);
        write_volatile(diag.add(5), in_len);

        let mut slot = 0u32;
        let in_va = map_buf(in_lo, in_hi, in_len, CACHE_NONE_SHARED, &mut slot);
        let w_va = map_buf(w_lo, w_hi, w_len, CACHE_NONE_SHARED, &mut slot);
        let out_va = map_buf(out_lo, out_hi, out_len, CACHE_NONE_SHARED, &mut slot);
        let scr_va = map_buf(scr_lo, scr_hi, scr_len, CACHE_L1_L2_WB, &mut slot);
        isync();
        if in_va == 0 || w_va == 0 || out_va == 0 || scr_va == 0 {
            return (0x200 + 42, slot);
        }
        // User DMA reads the mapped input/output VAs: sync its JTLB view.
        crate::dma::dma_tlb_sync();
        // FSR uses VTCM from base 0x3100_0000; drop stale npusr/MF weight caches.
        npusr_fsr_preserve_mf_vtcm();
        let mut call = OcdspFsrCall {
            in_ptr: in_va as *const u8,
            w_ptr: w_va as *const u8,
            out_ptr: out_va as *mut u8,
            scratch_ptr: scr_va as *mut u8,
            w_len,
            scratch_len: scr_len,
            flags,
            in_len,
            out_len,
            reserved: 0,
            usecs: 0,
            phases: [0; 8],
            err: 0,
        };
        let setup_err = fsr_lite_setup(&raw mut call);
        if setup_err != 0 {
            return (setup_err, 0);
        }
        let w = &mut *(crate::WORK_DESC_ADDR as *mut crate::WorkDesc);
        w.op = 31;
        w.done.store(0, Ordering::Release);
        syncht();
        let c0 = read_pcycle();
        let dbg_mode = (call.flags & 1) != 0;
        w.epoch.fetch_add(1, Ordering::Release);
        if !dbg_mode {
            fsr_lite_run_t0(&raw mut call);
        }
        let deadline = read_pcycle().wrapping_add(2_000_000_000u64);
        while w.done.load(Ordering::Acquire) < 3
            && read_pcycle() < deadline
        {
            asm!("pause(#4)", options(nomem, nostack, preserves_flags));
        }
        if dbg_mode || w.done.load(Ordering::Acquire) < 3 {
            for _ in 0..200000 {
                asm!("pause(#100)", options(nomem, nostack, preserves_flags));
            }
            asm!(
                "syncht",
                "l2gcleaninv",
                "syncht",
                options(nostack, preserves_flags),
            );
            syncht();
            fsr_lite_dump_debug(call.out_ptr);
            syncht();
            return (0xdead_0031, w.done.load(Ordering::Acquire));
        }
        call.usecs = read_pcycle().wrapping_sub(c0) / 1402;
        for p in call.phases.iter_mut() {
            *p = p.saturating_mul(4);
        }
        let err = 0u32;
        npusr_fsr_preserve_mf_vtcm();
        asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));

        let res = (TELEM_ADDR + 0x500) as *mut u64;
        write_volatile(res.add(0), call.usecs);
        for i in 0..8 {
            write_volatile(res.add(1 + i), call.phases[i]);
        }
        write_volatile(diag.add(4), 0);
        syncht();
        (if err != 0 { err } else { call.err }, call.usecs as u32)
    }
}

#[inline(never)]
#[unsafe(link_section = ".fsr")]
pub(crate) unsafe fn fsr_worker(htid: u32) {
    unsafe {
        // Enable HMX alongside this hardware thread's dedicated HVX context (XA=4+htid).
        let ssr: u32 = 0xC400_0000 | ((4 + (htid & 7)) << 27);
        asm!("ssr = {v}", "isync", v = in(reg) ssr, options(nostack, preserves_flags));
        fsr_worker_arrive(htid, 1);
        crate::dma::dma_engine_init();
        fsr_worker_arrive(htid, 2);
        fsr_lite_worker(htid);
    }
}

/// Resolve an NN buffer argument: if `len == 0` -> null; if `pa_hi == 0xFFFF_FFFF` -> arena VA (`pa_lo`);
/// otherwise map 36-bit SMMU PA into JTLB (`CACHE_L1_L2_WB`) and return VA.
unsafe fn resolve_nn_ptr(pa_lo: u32, pa_hi: u32, len: u32, slot: &mut u32) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    if pa_hi == 0xFFFF_FFFF {
        return pa_lo as *mut u8;
    }
    let va = unsafe { map_buf(pa_lo, pa_hi, len, CACHE_L1_L2_WB, slot) };
    va as *mut u8
}

/// Validate a direct GGUF node before issuing DMA. Arena addresses are VAs.
unsafe fn q40_node(m: *const u32) -> Option<(u32, u32, u32, u32)> {
    unsafe {
        let lo = read_volatile(m.add(8));
        let hi = read_volatile(m.add(9));
        let x = read_volatile(m.add(11));
        let y = read_volatile(m.add(14));
        if read_volatile(m.add(1)) != 512 || read_volatile(m.add(2)) != 2048
            || hi == u32::MAX || lo & 1 != 0 || read_volatile(m.add(10)) != 589824
            || read_volatile(m.add(12)) != u32::MAX || read_volatile(m.add(13)) != 2304
            || read_volatile(m.add(15)) != u32::MAX || read_volatile(m.add(16)) != 2048
            || (x | y) & 127 != 0 || x < 0x8c00_0000 || x > 0x8d00_0000 - 2304
            || y < 0x8c00_0000 || y > 0x8d00_0000 - 2048 {
            return None;
        }
        Some((lo, hi, x, y))
    }
}

/// Run consecutive experts sharing an activation. Return (error, completed).
#[inline(never)]
#[unsafe(link_section = ".kernels")]
unsafe fn run_q40(mut m: *const u32, limit: u32) -> (u32, u32) {
    unsafe {
        syncht();
        let Some((lo, hi, x, y)) = q40_node(m) else { return (0xdead_0001, 0) };
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let layout = read_volatile(m.add(3));
        // A 576 KiB expert spans at most two 16 MiB pages. Reserve dynamic
        // TLB slots up to DYN_TLB_SLOTS and sync the DMA engine just once.
        let mut jobs = [(0u32, 0u32); 16];
        let mut slot = 0;
        let first = map_buf(lo, hi, 589824, CACHE_L1_L2_WB, &mut slot);
        if first == 0 { return (0xdead_0001, 0); }
        jobs[0] = (first, y);
        let mut n = 1;
        let mut prev = y;
        for job in &mut jobs[1..limit.min(16) as usize] {
            if (prev + 2048 > x && x + 2304 > prev)
                || read_volatile(m.add(27)) != 0 || read_volatile(m.add(28)) != 11
                || read_volatile(m.add(31)) != layout {
                break;
            }
            m = m.add(28);
            let Some((lo, hi, nx, ny)) = q40_node(m) else { break };
            if nx != x { break; }
            let va = map_buf(lo, hi, 589824, CACHE_L1_L2_WB, &mut slot);
            if va == 0 { break; }
            *job = (va, ny);
            prev = ny;
            n += 1;
        }
        exec_q40_jobs(&jobs[..n], layout, x, None)
    }
}

/// Firmware 19 compact command. Only the two address words vary by expert.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run_q40_tiles(flags: u32, x: u32, y: u32) -> (u32, u32) {
    let count = flags & !0x100;
    let fused = flags & 0x100 != 0;
    if fused && count & 1 != 0 { return (0xdead_0001, 0); }
    if count == 0 || count > 16 || (x | y) & 127 != 0
        || x < 0x8c00_0000 || x > 0x8d00_0000 - 2304
        || y < 0x8c00_0000 || y > 0x8d00_0000 - count * 2048
        || (x + 2304 > y && y + count * 2048 > x) {
        return (0xdead_0001, 0);
    }
    unsafe {
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let mut jobs = [(0u32, 0u32); 16];
        let mut slot = 0;
        let base = (TELEM_ADDR + 0x800) as *const u32;
        let batch = &mut jobs[..count as usize];
        for (i, job) in batch.iter_mut().enumerate() {
            let lo = read_volatile(base.add(2*i));
            let hi = read_volatile(base.add(2*i+1));
            if hi > 15 || lo & 1 != 0 { return (0xdead_0001, 0); }
            let va = map_buf(lo, hi, 589824, CACHE_L1_L2_WB, &mut slot);
            if va == 0 { return (0xdead_0001, 0); }
            *job = (va, y + i as u32 * 2048);
        }
        let limit = fused.then(|| read_volatile(base.add(32)));
        let (err, done) = exec_q40_jobs(batch, 1, x, limit);
        syncht();
        if err == 0 { (done, 0) } else { (err, done) }
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
unsafe fn exec_q40_jobs(jobs: &[(u32, u32)], layout: u32, x: u32, limit: Option<u32>) -> (u32, u32) {
    use crate::dma::{dma_desc, dma_issue, dma_tlb_sync, dma_wait};
    unsafe {
        let n = jobs.len();
        let first = jobs[0].0;
        isync();
        dma_tlb_sync();
        let banks = [0x3110_0000u32, 0x3150_0000];
        let desc = dma_desc(0);
        dma_issue(desc, x, 2304, 0x3100_0000);
        dma_wait();
        dma_issue(desc, first, 589824, banks[0]);
        if layout == 1 { ocdsp_q40_prepare(0x3100_0000 as *const u8); }
        dma_wait();

        for (i, &(_, y)) in jobs.iter().enumerate() {
            let bank = i & 1;
            if i + 1 < n {
                dma_issue(desc, jobs[i + 1].0, 589824, banks[bank ^ 1]);
            }
            // The first 2304 bytes hold the activation. Keep both GEMVs
            // local until the pair is complete, below the first DMA bank.
            let pair = 0x3100_1000u32;
            let output = if limit.is_some() { pair + bank as u32 * 2048 } else { y };
            let call = OcdspNnCall {
                op: 11, n: 512, count: 2048, aux0: layout, aux1: 0, aux2: 0,
                fparam0: 0.0, fparam1: 0.0,
                a: banks[bank] as *mut u8, b: 0x3100_0000 as *mut u8, c: output as *mut u8,
                d: core::ptr::null_mut(), e: core::ptr::null_mut(), f: core::ptr::null_mut(),
            };
            let err = ocdsp_nn_exec(&raw const call);
            if let Some(bits) = limit {
                if bank == 1 && err == 0 {
                    ocdsp_q40_swiglu(pair as *const u8, jobs[i-1].1 as *mut u8, bits);
                    // Publish after all 512 floats have reached the uncached arena.
                    syncht();
                    write_volatile(y as *mut u32, (i as u32 + 1) / 2);
                }
            }
            if i + 1 < n { dma_wait(); }
            if err != 0 { return (err, i as u32); }
        }
        (0, n as u32)
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
unsafe fn exec_nn_from_ptr(m: *const u32) -> (u32, u32) {
    unsafe {
        let op = read_volatile(m.add(0));
        let n = read_volatile(m.add(1));
        let count = read_volatile(m.add(2));
        let aux0 = read_volatile(m.add(3));
        let aux1 = read_volatile(m.add(4));
        let aux2 = read_volatile(m.add(5));
        let fparam0 = f32::from_bits(read_volatile(m.add(6)));
        let fparam1 = f32::from_bits(read_volatile(m.add(7)));

        syncht();
        if op == 11 {
            return (run_q40(m, 1).0, op);
        }
        let mut slot = 0u32;
        let mut ptrs = [core::ptr::null_mut::<u8>(); 6];
        for i in 0..6 {
            let base = 8 + i * 3;
            let lo = read_volatile(m.add(base));
            let hi = read_volatile(m.add(base + 1));
            let len = read_volatile(m.add(base + 2));
            if matches!(op, 8..=10) {
                // Both rectangles must fit their declared byte spans, including row padding.
                if i >= 2 { break; }
                let (n, count) = if op == 10 && i == 1 {
                    (8, 1)
                } else if op == 9 && i == 1 {
                    (fparam0.to_bits(), fparam1.to_bits())
                } else {
                    (n, count)
                };
                if op >= 9 && (n > 16384 || count > 16384) {
                    return (0xdead_0001, op);
                }
                let stride = if i == 0 { aux0 } else { aux1 };
                let stride = if stride == 0 { n } else { stride };
                if n == 0 || count == 0 || stride < n || aux2 > 256 || lo & 3 != 0
                    || (count - 1) as u64 * stride as u64 + n as u64 > (len / 4) as u64
                {
                    return (0xdead_0001, op);
                }
            }
            ptrs[i] = resolve_nn_ptr(lo, hi, len, &mut slot);
            if matches!(op, 8..=10) && ptrs[i].is_null() {
                return (0xdead_0001, op);
            }
        }
        if slot > 0 {
            isync();
        }
        let call = OcdspNnCall {
            op, n, count, aux0, aux1, aux2, fparam0, fparam1,
            a: ptrs[0], b: ptrs[1], c: ptrs[2], d: ptrs[3], e: ptrs[4], f: ptrs[5],
        };
        let err = ocdsp_nn_exec(&raw const call);
        (err, op)
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run_nn_cmd() -> (u32, u32) {
    unsafe {
        let (err, op) = exec_nn_from_ptr((TELEM_ADDR + 0x100) as *const u32);
        asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));
        (err, op)
    }
}

/// Execute up to 64 chained NN_OP + Q4I8 matmul nodes in a single doorbell (mailbox + 0x800, 112 B/node).
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run_nn_graph_cmd(count: u32) -> (u32, u32) {
    if count == 0 || count > 64 {
        return (0xdead_0001, 0);
    }
    unsafe {
        let mut need_l2_flush = false;
        let mut i = 0u32;
        while i < count {
            let node = (TELEM_ADDR + 0x800 + (i as usize) * 112) as *const u32;
            let kind = read_volatile(node.add(0));
            if kind == 0 {
                let node_op = read_volatile(node.add(1));
                let (err, op) = if node_op == 12 {
                    (moe::dense(node.add(1), i != 0), 12)
                } else if node_op == 13 {
                    (moe::hc_fused(node.add(1)), 13)
                } else if node_op == 14 {
                    (moe::dense_hmx(node.add(1), i != 0), 14)
                } else if node_op == 15 {
                    (moe::hc_hmx(node.add(1)), 15)
                } else if node_op == 11 {
                    let (err, done) = run_q40(node.add(1), count - i);
                    i += done;
                    if err == 0 { continue; }
                    (err, 11)
                } else {
                    exec_nn_from_ptr(node.add(1))
                };
                // Publish cached framebuffer writes once after the last layer.
                if matches!(op, 5 | 8..=10) {
                    need_l2_flush = true;
                }
                if err != 0 {
                    if need_l2_flush {
                        asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));
                    }
                    return (err, i);
                }
                i += 1;
            } else if kind == 1 {
                // Scan consecutive NODE_Q4I8 run and pipeline DMA/HVX across VTCM banks A/B!
                let mut end = i + 1;
                while end < count {
                    let next_node = (TELEM_ADDR + 0x800 + (end as usize) * 112) as *const u32;
                    if read_volatile(next_node.add(0)) != 1 {
                        break;
                    }
                    end += 1;
                }
                if end - i >= 2 && crate::compute::hmx_q4_int8_graph_run(i, end - i) {
                    i = end;
                    continue;
                }
                let pa_lo = read_volatile(node.add(1));
                let pa_hi = read_volatile(node.add(2));
                let mode = read_volatile(node.add(3));
                let x_va = read_volatile(node.add(4));
                let y_va = read_volatile(node.add(5));
                let m = read_volatile(node.add(6));
                let k = read_volatile(node.add(7));
                let md = (crate::MATVEC_DESC_ADDR) as *mut u32;
                write_volatile(md.add(0), 0);
                write_volatile(md.add(1), x_va);
                write_volatile(md.add(2), y_va);
                write_volatile(md.add(3), m);
                write_volatile(md.add(4), k);
                let (r0, _) = crate::compute::hmx_q4_int8(pa_lo, pa_hi, mode);
                if r0 == 0xdead_0001 {
                    if need_l2_flush {
                        asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));
                    }
                    return (r0, i);
                }
                i += 1;
            } else {
                return (0xdead_0001, i);
            }
        }
        if need_l2_flush {
            asm!("syncht", "l2gcleaninv", "syncht", options(nostack, preserves_flags));
        } else {
            syncht();
        }
        (count, 0)
    }
}

#[path = "npusr_moe.rs"]
pub(crate) mod moe;
