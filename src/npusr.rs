//! Bare-metal bridge for CMD_NPUSR_CONV (op 34) and CMD_NPUMF_V21 (op 35).

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, Ordering};

use crate::mmu::{
    CACHE_L1_L2_WB, CACHE_NONE_SHARED, PAGE_16M, isync, make_tlb_pa, read_pcycle, syncht, tlbw,
};
use crate::TELEM_ADDR;

type WorkerFn = extern "C" fn(*mut u8);

static WORKER_FN: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static WORKER_ARG: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static WORKER_GO: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static WORKER_DONE: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];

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
    fn npusr_invalidate_vtcm_cache();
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
    WORKER_DONE[idx].store(0, Ordering::Relaxed);
    WORKER_FN[idx].store(f as usize as u32, Ordering::Relaxed);
    WORKER_ARG[idx].store(arg as usize as u32, Ordering::Relaxed);
    WORKER_GO[idx].store(1, Ordering::Release);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn ocdsp_join_worker(slot: i32) {
    if slot < 0 || slot >= 3 {
        return;
    }
    let idx = slot as usize;
    while WORKER_DONE[idx].load(Ordering::Acquire) == 0 {
        unsafe { asm!("pause(#8)", options(nomem, nostack, preserves_flags)) };
    }
}

/// Polled by hardware worker threads T1..T3 (`htid` = 1..3) in `worker_loop`.
#[inline(always)]
pub(crate) unsafe fn poll_worker(htid: u32) -> bool {
    let idx = (htid - 1) as usize;
    if idx < 3 && WORKER_GO[idx].load(Ordering::Acquire) != 0 {
        let f_addr = WORKER_FN[idx].load(Ordering::Relaxed);
        let arg = WORKER_ARG[idx].load(Ordering::Relaxed) as *mut u8;
        WORKER_GO[idx].store(0, Ordering::Relaxed);
        if f_addr != 0 {
            let f: WorkerFn = unsafe { core::mem::transmute(f_addr as usize) };
            f(arg);
        }
        WORKER_DONE[idx].store(1, Ordering::Release);
        return true;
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
    if *slot + count > 48 {
        return 0;
    }
    let start_slot = *slot;
    let mut p_lo = base_lo;
    let mut p_hi = pa_hi;
    let mut i = 0u32;
    while i < count {
        let va = 0x4000_0000u32 + ((start_slot + i) << 24);
        let (hi, lo) = make_tlb_pa(va, p_lo, p_hi, PAGE_16M, 0x7, cache);
        unsafe { tlbw(16 + start_slot + i, hi, lo) };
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

/// Resolve an NN buffer argument: if `len == 0` -> null; if `pa_hi == 0xFFFF_FFFF` -> arena VA (`pa_lo`);
/// otherwise map 36-bit SMMU PA into JTLB (`CACHE_NONE_SHARED`) and return VA.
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

        let mut slot = 0u32;
        let mut ptrs = [core::ptr::null_mut::<u8>(); 6];
        for i in 0..6 {
            let base = 8 + i * 3;
            let lo = read_volatile(m.add(base));
            let hi = read_volatile(m.add(base + 1));
            let len = read_volatile(m.add(base + 2));
            ptrs[i] = resolve_nn_ptr(lo, hi, len, &mut slot);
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
                let (err, op) = exec_nn_from_ptr(node.add(1));
                if op == 5 {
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
