// Qwen MoE, one token. All dynamic mappings expire with this command.
// The driver resolves read-only IDs while holding the session and file locks.
use super::*;
use crate::dma::{UdmaDesc0, dma_desc, dma_issue, dma_tlb_sync, dma_wait};

unsafe extern "C" {
    #[cfg(feature = "moe-trace")]
    fn ocdsp_moe_inject(src: u32, mode: u32);
    #[cfg(feature = "moe-trace")]
    fn ocdsp_moe_snapshot(trace: u32, i: u32, act: u32, down: u32);
    fn ocdsp_dense_prepare(x: u32, cols: u32);
    fn ocdsp_hc_activate(inp: u32, out: u32, n: u32, scale_bits: u32, bias_bits: u32, unary: u32);
    fn ocdsp_moe_matrix(op: i32, w: u32, dst: u32, x: u32);
    fn ocdsp_moe_route(x: u32, scores: u32, shared: u32, ids: *mut u32);
    fn ocdsp_moe_activate(pair: u32, tmp: u32, limit: u32, weights: u32, shared: u32);
    fn ocdsp_moe_accum(down: u32, dst: u32, route: i32);
}

const RAW: u32 = 0x3100_0000;
const PAIR: u32 = RAW + 4096;
const TMP: u32 = RAW + 8192;
const DOWN: u32 = RAW + 16384;
const ACC: u32 = RAW + 24576;
const X: u32 = RAW + 32768;
const SCORES: u32 = RAW + 40960;
const BANK: [u32; 2] = [0x3110_0000, 0x3150_0000];
const Q40: u32 = 589824;
const Q4K: u32 = 606208;
const M: u32 = 1 << 20;

// A pair has two 1 MiB banks. Only launch into the inactive pair.
// Descriptors are separate cache lines and remain live through dmwait.
unsafe fn issue_pair(ptr: *mut UdmaDesc0, src: [u32; 2], dst: [u32; 2], size: [u32; 2]) {
    unsafe {
        for (i, addr) in src.iter().enumerate() {
            let t = ptr.add(i);
            write_volatile(&raw mut (*t).next, if i == 0 { t.add(1) as u32 } else { 0 });
            write_volatile(&raw mut (*t).cfg, size[i] | (7 << 28));
            write_volatile(&raw mut (*t).src, *addr);
            write_volatile(&raw mut (*t).dst, dst[i]);
            asm!("dccleaninva({0})", in(reg) t, options(nostack));
        }
        syncht();
        asm!("dmstart({0})", in(reg) ptr, options(nostack));
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(crate) unsafe fn run(input: u32, output: u32, q6: u32) -> (u32, u32) {
    let arena = 0x8c00_0000..=0x8d00_0000 - 8192;
    if !arena.contains(&input) || !arena.contains(&output) || (input | output) & 127 != 0 || q6 > 1 {
        return (0xdead_0001, 0);
    }
    unsafe {
        // The diagnostic hook reserves 775 additional vectors after the result.
        #[cfg(feature = "moe-trace")]
        const TRACE: u32 = RAW + 0x20000;
        #[cfg(feature = "moe-trace")]
        let tracing = matches!(input, 0x8c00_0080 | 0x8c00_0100 | 0x8c00_0180) && output == 0x8c10_0000;
        #[cfg(feature = "moe-trace")]
        let replay = if tracing { (input-0x8c00_0080)/128 } else { 0 };
        #[cfg(feature = "moe-trace")]
        let mut stamp = read_pcycle();
        #[cfg(feature = "moe-trace")]
        let mut ticks = [0u32; 16];
        macro_rules! mark {
            ($idx:expr) => {{
                #[cfg(feature = "moe-trace")]
                {
                    let now = read_pcycle();
                    ticks[$idx] += now.wrapping_sub(stamp) as u32;
                    stamp = now;
                }
            }}
        }
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let base = (TELEM_ADDR + 0x800) as *mut u32;
        let mut slot = 0;
        let mut va = [0u32; 4];
        for (i, len) in [144*M, 144*M, 148*M, 8*M].into_iter().enumerate() {
            let lo = read_volatile(base.add(2*i));
            let hi = read_volatile(base.add(2*i+1));
            if hi > 15 || lo & 127 != 0 { return (0xdead_0001, 0); }
            va[i] = map_buf(lo, hi, len, CACHE_L1_L2_WB, &mut slot);
            if va[i] == 0 { return (0xdead_0001, 0); }
        }
        let limit = read_volatile(base.add(8));
        isync();
        dma_tlb_sync();
        let desc = dma_desc(0);
        let mut chain = core::mem::MaybeUninit::<[UdmaDesc0; 2]>::uninit();
        let ptr = chain.as_mut_ptr() as *mut UdmaDesc0;
        dma_issue(desc, input, 8192, X);
        dma_wait();
        #[cfg(feature = "moe-trace")]
        if replay != 0 {
            dma_issue(desc, input+8192, 8*2048, RAW+0x10000);
            dma_wait();
        }
        mark!(0);
        // The F32 shared gate follows the router in the cache. Read both
        // before reusing this bank for down weights, and hide input Q8_1.
        dma_issue(desc, va[3], 2*M+8192, BANK[0]);
        ocdsp_dense_prepare(X, 0);
        dma_wait();
        mark!(1);
        let shared = va[3]+2*M+8192;
        issue_pair(ptr, [shared, shared+Q4K], [BANK[1], BANK[1]+M], [Q4K; 2]);
        ocdsp_moe_matrix(0, BANK[0], SCORES, X);
        mark!(2);
        let mut ids = [0u32; 8];
        ocdsp_moe_route(X, SCORES, BANK[0]+2*M, ids.as_mut_ptr());
        dma_wait();
        mark!(3);
        for (i, &id) in ids.iter().enumerate() {
            if id >= 256 { return (0xdead_0001, 0); }
            write_volatile(base.add(16+i), id);
        }

        #[cfg(feature = "moe-trace")]
        if input == 0x8c00_0200 && output == 0x8c10_0000 {
            // The first input row is zero to exclude the shared expert.
            for j in 0..9 {
                dma_issue(desc, input+8192+j*8192, 8192, DOWN);
                dma_wait();
                ocdsp_moe_accum(DOWN, ACC, j as i32-1);
            }
            syncht();
            dma_issue(desc, ACC, 8192, output);
            dma_wait();
            syncht();
            return (8, 0);
        }

        // Shared first, then eight routed experts. The down tile has a
        // dedicated 2 MiB region above bank 0, separate from both pairs.
        let down_w = BANK[0] + 2*M;
        for i in 0..9 {
            let bank = BANK[(i+1)&1];
            let (src, size, op) = if i == 0 {
                (shared+2*Q4K, if q6 != 0 { 1310720 } else { Q4K }, 3+q6 as i32)
            } else {
                (va[2]+ids[i-1]*Q4K, Q4K, 3)
            };
            // Phase A loads this down and the next up. The correction
            // path reads the current bank through the end of activation.
            let next = BANK[i&1];
            let off = if i < 8 { ids[i]*Q40 } else { 0 };
            if i < 8 {
                issue_pair(ptr, [src, va[0]+off], [down_w, next], [size, Q40]);
            } else {
                dma_issue(desc, src, size, down_w);
            }
            let mode = if i == 0 { 2 } else { 1 };
            ocdsp_moe_matrix(mode, bank, PAIR, X);
            ocdsp_moe_matrix(mode, bank+M, PAIR+2048, X);
            mark!(if i == 0 { 4 } else { 6 });
            ocdsp_moe_activate(PAIR, TMP, if i == 0 { 0 } else { limit }, bank, (i == 0) as u32);
            #[cfg(feature = "moe-trace")]
            if replay != 0 && i != 0 {
                ocdsp_moe_inject(RAW+0x10000+(i as u32-1)*2048,replay);
            }
            mark!(if i == 0 { 8 } else { 9 });
            dma_wait();
            mark!(if i == 0 { 5 } else { 7 });
            // Phase B overlaps the next gate with this down and reduction.
            if i < 8 { dma_issue(desc, va[1]+off, Q40, next+M); }
            ocdsp_moe_matrix(op, down_w, DOWN, X);
            ocdsp_moe_accum(DOWN, ACC, i as i32 - 1);
            mark!(if i == 0 { 10 } else { 11 });
            if i < 8 { dma_wait(); }
            mark!(if i == 0 { 12 } else { 13 });
            #[cfg(feature = "moe-trace")]
            if tracing {
                ocdsp_moe_snapshot(TRACE, i as u32, TMP, DOWN);
                stamp = read_pcycle();
            }
        }
        syncht();
        dma_issue(desc, ACC, 8192, output);
        dma_wait();
        syncht();
        #[cfg(feature = "moe-trace")]
        if tracing {
            ticks[14] = read_pcycle().wrapping_sub(stamp) as u32;
            ticks[15] = 0x4d4f4532;
            let meta = TRACE as *mut u32;
            for (j, t) in ticks.into_iter().enumerate() { write_volatile(meta.add(j), t); }
            for j in 25..32 { write_volatile(meta.add(j), 0); }
            syncht();
            dma_issue(desc, TRACE, 775*128, output+8192);
            dma_wait();
            syncht();
        }
        (8, 0)
    }
}

// One projection per graph node, double-buffered in VTCM. The activation
// is quantized once and shared by all 512-row tiles.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn dense(m: *const u32, has_prev: bool) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let rows = get(1);
        let flags = get(3);
        let q6 = flags & 1;
        let probe = (flags >> 1) & 3;
        let packed = (flags >> 3) & 1;
        let index = flags == 16;
        let (lo, hi, x, y) = (get(8), get(9), get(11), get(14));
        let cols = get(2);
        if flags > 16 || (index && (cols != 2048 || rows != 128))
            || !(32..=16384).contains(&rows) || rows % 32 != 0 || packed > q6
            || !(256..=8192).contains(&cols) || cols % 256 != 0
            || hi > 15 || (lo | x | y) & 127 != 0
            || get(12) != u32::MAX || get(13) != cols*4 || get(15) != u32::MAX
            || get(16) != rows*4 || !(0x8c00_0000..=0x8d00_0000-cols*4).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000-rows*4).contains(&y) {
            return 0xdead_0001;
        }
        let blocks = cols/256;
        let stride = blocks * 4 * (if index { 512 } else if q6 == 0 { 37 } else if packed == 1 { 53 } else { 69 });
        if get(10) != stride*rows { return 0xdead_0001; }
        let step = if cols <= 2048 { 512 } else if cols <= 4096 { 256 } else { 128 };
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let va = map_buf(lo, hi, stride*rows, CACHE_L1_L2_WB, &mut 0);
        if va == 0 { return 0xdead_0001; }
        isync();
        dma_tlb_sync();
        let desc = dma_desc(0);
        let out = RAW + 0x10000;
        // Only consecutive dense nodes with unchanged arena input may
        // share the prepared activation. A graph starts with a cold X.
        let reuse = if has_prev && !index {
            let prev = m.sub(28);
            let p = |i| read_volatile(prev.add(i));
            read_volatile(prev.sub(1)) == 0 && p(0)==12 && p(2)==cols && p(3)<16
                && p(11)==x && (p(14)+p(16)<=x || p(14)>=x+cols*4)
        } else { false };
        if !reuse {
            dma_issue(desc, x, cols*4, X);
            dma_wait();
        }
        if probe != 3 { dma_issue(desc, va, step.min(rows)*stride, BANK[0]); }
        if !reuse && !index { ocdsp_dense_prepare(X, cols); }
        if probe == 3 { syncht(); return 0; }
        dma_wait();
        let mut row = 0;
        let mut bank = 0;
        while row < rows {
            let count = step.min(rows-row);
            let next = row+count;
            let load = probe != 2 && next < rows;
            if load {
                dma_issue(desc, va+next*stride, step.min(rows-next)*stride, BANK[bank^1]);
            }
            if probe == 1 {
                read_volatile(BANK[bank] as *const u32);
                read_volatile((BANK[bank]+count*stride-4) as *const u32);
            } else {
                let op = if index { 0 } else { (count/32 << 16) | (blocks << 8) | (flags & 9) };
                ocdsp_moe_matrix(op as i32, BANK[bank], out+row*4, X);
            }
            if load { dma_wait(); bank ^= 1; }
            row = next;
        }
        if probe != 0 { syncht(); return 0; }
        syncht();
        dma_issue(desc, out, rows*4, y);
        dma_wait();
        syncht();
        0
    }
}


// Fused hyper-connection block: down+inject projection (8192 -> 256/4), the
// low-rank SCALE+UNARY activation, and up projection (256 -> 8192) stay in
// VTCM. One command replaces two dense commands and the CPU round trip.
const HC_DI: u32 = BANK[0];
const HC_UP: u32 = BANK[1];

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn hc_fused(m: *const u32) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let n = get(1);
        let rank = get(2);
        let flags = get(3);
        let unary = get(4);
        let scale_bits = get(6);
        let bias_bits = get(7);
        let (di_lo, di_hi, di_len) = (get(8), get(9), get(10));
        let (up_lo, up_hi, up_len) = (get(11), get(12), get(13));
        let (x, x_len) = (get(14), get(16));
        let (y_up, y_up_len) = (get(17), get(19));
        let (y_inj, y_inj_len) = (get(20), get(22));
        let di_vec = if flags & 1 != 0 { 53u32 } else { 37u32 };
        let up_vec = if flags & 2 != 0 { 53u32 } else { 37u32 };
        let di_want = 288u32 * 32 * di_vec * 4;
        let up_want = 8192u32 * up_vec * 4;
        if n != 8192 || rank != 256 || flags > 3
            || !(unary == 7 || unary == 10)
            || di_len != di_want || up_len != up_want
            || x_len != 8192 * 4 || y_up_len != 8192 * 4 || y_inj_len != 128
            || di_hi > 15 || up_hi > 15
            || (di_lo | up_lo | x | y_up | y_inj) & 127 != 0
            || !(0x8c00_0000..=0x8d00_0000 - 8192 * 4).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000 - 8192 * 4).contains(&y_up)
            || !(0x8c00_0000..=0x8d00_0000 - 128).contains(&y_inj) {
            return 0xdead_0001;
        }
        let mut stamp = read_pcycle();
        let mut ticks = [0u32; 12];
        macro_rules! mark {
            ($idx:expr) => {{
                let now = read_pcycle();
                ticks[$idx] = now.wrapping_sub(stamp) as u32;
                stamp = now;
            }};
        }
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let mut slot = 0u32;
        let va_di = map_buf(di_lo, di_hi, di_len, CACHE_L1_L2_WB, &mut slot);
        let va_up = map_buf(up_lo, up_hi, up_len, CACHE_L1_L2_WB, &mut slot);
        if va_di == 0 || va_up == 0 {
            return 0xdead_0001;
        }
        isync();
        dma_tlb_sync();
        mark!(0);
        let desc = dma_desc(0);
        let di_out = RAW + 0x10000;
        let rank_buf = RAW + 0x11000;
        let up_out = RAW + 0x12000;
        dma_issue(desc, x, 8192 * 4, X);
        dma_wait();
        mark!(1);
        dma_issue(desc, va_di, di_len, HC_DI);
        ocdsp_dense_prepare(X, 8192);
        mark!(2);
        dma_wait();
        mark!(3);
        // Start the up weights while the down/inject projection computes.
        dma_issue(desc, va_up, up_len, HC_UP);
        let fmt_di = if flags & 1 != 0 { 9 } else { 0 };
        let op_di = (9u32 << 16) | (32u32 << 8) | fmt_di;
        ocdsp_moe_matrix(op_di as i32, HC_DI, di_out, X);
        syncht();
        mark!(4);
        ocdsp_hc_activate(di_out, rank_buf, 256, scale_bits, bias_bits, unary);
        syncht();
        ocdsp_dense_prepare(rank_buf, 256);
        mark!(5);
        dma_wait();
        mark!(6);
        let fmt_up = if flags & 2 != 0 { 9 } else { 0 };
        let op_up = (256u32 << 16) | (1u32 << 8) | fmt_up;
        ocdsp_moe_matrix(op_up as i32, HC_UP, up_out, rank_buf);
        syncht();
        mark!(7);
        dma_issue(desc, up_out, 8192 * 4, y_up);
        dma_wait();
        mark!(8);
        // Keep inject output in words 0..3 and publish phase counters in 4..15.
        let trace_ptr = (di_out + 256 * 4) as *mut u32;
        for j in 0..12 {
            write_volatile(trace_ptr.add(4 + j), ticks[j]);
        }
        syncht();
        dma_issue(desc, di_out + 256 * 4, 128, y_inj);
        dma_wait();
        mark!(9);
        syncht();
        mark!(10);
        0
    }
}
