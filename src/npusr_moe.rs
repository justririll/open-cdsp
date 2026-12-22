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
    fn ocdsp_moe_select(slot: u32);
    fn ocdsp_hc_activate(inp: u32, out: u32, n: u32, scale_bits: u32, bias_bits: u32, unary: u32);
    fn ocdsp_moe_matrix(op: i32, w: u32, dst: u32, x: u32);
    fn ocdsp_moe_matrix_n2(op: i32, w: u32, dst0: u32, dst1: u32, x0: u32, x1: u32);
    fn ocdsp_moe_matrix_hc1(fmt: i32, blocks: i32, w: u32, dst: u32, x: u32, part: u32);
    fn ocdsp_moe_matrix_hc1_n2(fmt: i32, blocks: i32, w: u32, dst0: u32, dst1: u32,
                               part0: u32, part1: u32);
    fn ocdsp_moe_route(x: u32, scores: u32, shared: u32, ids: *mut u32);
    fn ocdsp_moe_activate(pair: u32, tmp: u32, limit: u32, weights: u32, shared: u32);
    fn ocdsp_moe_accum(down: u32, dst: u32, route: i32);
    fn ocdsp_hc_rmsnorm(x: *mut f32, w: *const f32, n: u32, eps_bits: u32);
    fn ocdsp_hc_mix(up: *const f32, xn: *const f32, dst: *mut f32,
                    ne0: u32, nsum: u32, scale_bits: u32);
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
#[unsafe(link_section = ".npusr_rust")]
pub(crate) unsafe fn run(input: u32, output: u32, q6: u32) -> (u32, u32) {
    let arena = 0x8c00_0000..=0x8d00_0000 - 8192;
    if !arena.contains(&input) || !arena.contains(&output) || (input | output) & 127 != 0 || q6 > 3 {
        return (0xdead_0001, 0);
    }
    if q6 & 2 != 0 { return run_n2(input, output, q6); }
    if q6 > 1 { return (0xdead_0001, 0); }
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
        // Load the router in two 1 MiB halves so logits for the first half
        // overlap the second fetch, and the shared expert fetch overlaps
        // logits for the second half.
        dma_issue(desc, va[3], M, BANK[0]);
        ocdsp_dense_prepare(X, 0);
        dma_wait();
        mark!(1);
        dma_issue(desc, va[3]+M, M+8192, BANK[0]+M);
        ocdsp_moe_matrix(5, BANK[0], SCORES, X);
        dma_wait();
        let shared = va[3]+2*M+8192;
        issue_pair(ptr, [shared, shared+Q4K], [BANK[1], BANK[1]+M], [Q4K; 2]);
        ocdsp_moe_matrix(6, BANK[0], SCORES, X);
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

// Two-token MoE with shared weight DMA and expert deduplication.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
unsafe fn run_n2(input: u32, output: u32, flags: u32) -> (u32, u32) {
    let arena = 0x8c00_0000..=0x8d00_0000 - 16384;
    if flags > 3 || !arena.contains(&input) || !arena.contains(&output)
        || (input | output) & 127 != 0 {
        return (0xdead_0001, 0);
    }
    let q6 = flags & 1;
    unsafe {
        const X0: u32 = RAW + 0x8000;
        const X1: u32 = X0 + 8192;
        const SCORES0: u32 = RAW + 0xC000;
        const SCORES1: u32 = RAW + 0xC400;
        const ACC0: u32 = RAW + 0xD000;
        const ACC1: u32 = RAW + 0xF000;
        const PAIR0: u32 = RAW + 0x11000;
        const PAIR1: u32 = RAW + 0x12000;
        const TMP2: u32 = RAW + 0x13000;
        const DOWN2: u32 = RAW + 0x14000;
        const SCRATCH: u32 = RAW + 0x20000; // 9 x 2048 f32 down/bonus staging (token 1)
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let base = (TELEM_ADDR + 0x800) as *mut u32;
        let mut slot = 0u32;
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
        dma_issue(desc, input, 16384, X0);
        dma_wait();
        // Router weights are fetched once for both tokens.
        dma_issue(desc, va[3], M, BANK[0]);
        ocdsp_moe_select(0);
        ocdsp_dense_prepare(X0, 0);
        ocdsp_moe_select(1);
        ocdsp_dense_prepare(X1, 0);
        dma_wait();
        dma_issue(desc, va[3]+M, M+8192, BANK[0]+M);
        ocdsp_moe_matrix_n2(5, BANK[0], SCORES0, SCORES1, X0, X1);
        dma_wait();
        let shared = va[3]+2*M+8192;
        issue_pair(ptr, [shared, shared+Q4K], [BANK[1], BANK[1]+M], [Q4K; 2]);
        ocdsp_moe_matrix_n2(6, BANK[0], SCORES0, SCORES1, X0, X1);
        let mut ids0 = [0u32; 8];
        let mut ids1 = [0u32; 8];
        ocdsp_moe_select(0);
        ocdsp_moe_route(X0, SCORES0, BANK[0]+2*M, ids0.as_mut_ptr());
        ocdsp_moe_select(1);
        ocdsp_moe_route(X1, SCORES1, BANK[0]+2*M, ids1.as_mut_ptr());
        dma_wait();
        for i in 0..8 {
            if ids0[i] >= 256 || ids1[i] >= 256 { return (0xdead_0001, 0); }
            write_volatile(base.add(16+i), ids0[i]);
            write_volatile(base.add(25+i), ids1[i]);
        }
        // Union of routed experts, preserving each token's route slot.
        let mut uniq_id = [0u32; 16];
        let mut uniq_r0 = [-1i32; 16];
        let mut uniq_r1 = [-1i32; 16];
        let mut u_cnt = 0usize;
        for t in 0..2 {
            for j in 0..8 {
                let id = if t == 0 { ids0[j] } else { ids1[j] };
                let mut u = 0usize;
                while u < u_cnt && uniq_id[u] != id { u += 1; }
                if u == u_cnt {
                    uniq_id[u] = id;
                    uniq_r0[u] = -1;
                    uniq_r1[u] = -1;
                    u_cnt += 1;
                }
                if t == 0 { uniq_r0[u] = j as i32; } else { uniq_r1[u] = j as i32; }
            }
        }
        write_volatile(base.add(24), u_cnt as u32);
        // Shared first, then each unique routed expert with one DMA per weight.
        let down_w = BANK[0] + 2*M;
        for i in 0..=u_cnt {
            let bank = BANK[(i+1)&1];
            let (src, size, op) = if i == 0 {
                (shared+2*Q4K, if q6 != 0 { 1310720 } else { Q4K }, 3+q6 as i32)
            } else {
                (va[2]+uniq_id[i-1]*Q4K, Q4K, 3)
            };
            let next_bank = BANK[i&1];
            let off = if i < u_cnt { uniq_id[i]*Q40 } else { 0 };
            if i < u_cnt {
                issue_pair(ptr, [src, va[0]+off], [down_w, next_bank], [size, Q40]);
            } else {
                dma_issue(desc, src, size, down_w);
            }
            let mode = if i == 0 { 2 } else { 1 };
            let r0 = if i == 0 { Some(-1i32) } else if uniq_r0[i-1] >= 0 { Some(uniq_r0[i-1]) } else { None };
            let r1 = if i == 0 { Some(-1i32) } else if uniq_r1[i-1] >= 0 { Some(uniq_r1[i-1]) } else { None };
            if r0.is_some() && r1.is_some() {
                ocdsp_moe_matrix_n2(mode, bank, PAIR0, PAIR1, X0, X1);
                ocdsp_moe_matrix_n2(mode, bank+M, PAIR0+2048, PAIR1+2048, X0, X1);
            } else if r0.is_some() {
                ocdsp_moe_select(0);
                ocdsp_moe_matrix(mode, bank, PAIR0, X0);
                ocdsp_moe_matrix(mode, bank+M, PAIR0+2048, X0);
            } else if r1.is_some() {
                ocdsp_moe_select(1);
                ocdsp_moe_matrix(mode, bank, PAIR1, X1);
                ocdsp_moe_matrix(mode, bank+M, PAIR1+2048, X1);
            }
            dma_wait();
            if i < u_cnt {
                dma_issue(desc, va[1]+off, Q40, next_bank+M);
            }
            let lim = if i == 0 { 0 } else { limit };
            match (r0, r1) {
                (Some(route0), Some(route1)) => {
                    ocdsp_moe_select(0);
                    ocdsp_moe_activate(PAIR0, TMP2, lim, bank, (i == 0) as u32);
                    ocdsp_moe_select(1);
                    ocdsp_moe_activate(PAIR1, TMP2, lim, bank, (i == 0) as u32);
                    let slot = if route1 < 0 { 8u32 } else { route1 as u32 };
                    ocdsp_moe_matrix_n2(op, down_w, DOWN2, SCRATCH + slot * 8192, X0, X1);
                    ocdsp_moe_select(0);
                    ocdsp_moe_accum(DOWN2, ACC0, route0);
                }
                (Some(route0), None) => {
                    ocdsp_moe_select(0);
                    ocdsp_moe_activate(PAIR0, TMP2, lim, bank, (i == 0) as u32);
                    ocdsp_moe_matrix(op, down_w, DOWN2, X0);
                    ocdsp_moe_accum(DOWN2, ACC0, route0);
                }
                (None, Some(route1)) => {
                    ocdsp_moe_select(1);
                    ocdsp_moe_activate(PAIR1, TMP2, lim, bank, (i == 0) as u32);
                    let slot = if route1 < 0 { 8u32 } else { route1 as u32 };
                    ocdsp_moe_matrix(op, down_w, SCRATCH + slot * 8192, X1);
                }
                (None, None) => {}
            }
            if i < u_cnt { dma_wait(); }
        }
        // Reproduce token 1's own route accumulation order for bit-exact N=1 results.
        ocdsp_moe_select(1);
        ocdsp_moe_accum(SCRATCH + 8 * 8192, ACC1, -1);
        for j in 0..8u32 {
            ocdsp_moe_accum(SCRATCH + j * 8192, ACC1, j as i32);
        }
        ocdsp_moe_select(0);
        syncht();
        dma_issue(desc, ACC0, 16384, output);
        dma_wait();
        syncht();
        (8, 0)
    }
}

// One projection per graph node, double-buffered in VTCM. The activation
// is quantized once and shared by all 512-row tiles.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
pub(super) unsafe fn dense(m: *const u32, has_prev: bool) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let rows = get(1);
        let flags = get(3);
        let n2 = flags & 32 != 0;
        let base_flags = flags & !32u32;
        let q6 = base_flags & 1;
        let probe = (base_flags >> 1) & 3;
        let packed = (base_flags >> 3) & 1;
        let index = base_flags == 16;
        let (lo, hi, x, y) = (get(8), get(9), get(11), get(14));
        let cols = get(2);
        let nrows = if n2 { 2u32 } else { 1u32 };
        let x_len = cols * 4 * nrows;
        let y_len = rows * 4 * nrows;
        if base_flags > 16 || (index && (cols != 2048 || rows != 128))
            || (n2 && probe != 0)
            || !(32..=16384).contains(&rows) || rows % 32 != 0 || packed > q6
            || !(256..=8192).contains(&cols) || cols % 256 != 0
            || hi > 15 || (lo | x | y) & 127 != 0
            || get(12) != u32::MAX || get(13) != x_len || get(15) != u32::MAX
            || get(16) != y_len || !(0x8c00_0000..=0x8d00_0000-x_len).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000-y_len).contains(&y) {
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
        const X0: u32 = RAW + 0x10000;
        let x1 = X0 + cols*4;
        const OUT0: u32 = RAW + 0x20000;
        let out1 = OUT0 + rows*4;
        // Only consecutive dense nodes with unchanged arena input may
        // share the prepared activation. A graph starts with a cold X.
        let reuse = if has_prev && !index {
            let prev = m.sub(28);
            let p = |i| read_volatile(prev.add(i));
            let pf = p(3);
            read_volatile(prev.sub(1)) == 0 && p(0)==12 && p(2)==cols
                && (pf & 32 != 0) == n2 && (pf & !32u32) < 16 && p(11)==x
                && (p(14)+p(16)<=x || p(14)>=x+x_len)
        } else { false };
        if !reuse {
            dma_issue(desc, x, x_len, X0);
            dma_wait();
        }
        if probe != 3 { dma_issue(desc, va, step.min(rows)*stride, BANK[0]); }
        if !reuse && !index {
            ocdsp_moe_select(0);
            ocdsp_dense_prepare(X0, cols);
            if n2 {
                ocdsp_moe_select(1);
                ocdsp_dense_prepare(x1, cols);
            }
        }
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
                let op = if index { 0 } else { (count/32 << 16) | (blocks << 8) | (base_flags & 9) };
                if n2 {
                    ocdsp_moe_matrix_n2(op as i32, BANK[bank], OUT0+row*4, out1+row*4, X0, x1);
                } else {
                    ocdsp_moe_select(0);
                    ocdsp_moe_matrix(op as i32, BANK[bank], OUT0+row*4, X0);
                }
            }
            if load { dma_wait(); bank ^= 1; }
            row = next;
        }
        if probe != 0 { syncht(); return 0; }
        syncht();
        dma_issue(desc, OUT0, y_len, y);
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
#[unsafe(link_section = ".npusr_rust")]
pub(super) unsafe fn hc_fused(m: *const u32) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let n = get(1);
        let rank = get(2);
        let flags = get(3);
        if flags & 8 != 0 { return hc_fused_n2(m); }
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
        let super_mode = flags & 4 != 0;
        let di_want = 288u32 * 32 * di_vec * 4;
        let up_want = 8192u32 * up_vec * 4;
        let normw_len = 8192u32 * 4;
        let di_want_total = di_want + if super_mode { normw_len + 128 } else { 0 };
        let dump = super_mode && y_inj_len == 128 + 8192 * 4 + 1024;
        if n != 8192 || rank != 256 || flags > 7
            || !(unary == 7 || unary == 10)
            || di_len != di_want_total || up_len != up_want
            || x_len != 8192 * 4 || y_up_len != 8192 * 4
            || (y_inj_len != 128 && !dump)
            || di_hi > 15 || up_hi > 15
            || (di_lo | up_lo | x | y_up | y_inj) & 127 != 0
            || !(0x8c00_0000..=0x8d00_0000 - 8192 * 4).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000 - 8192 * 4).contains(&y_up)
            || !(0x8c00_0000..=0x8d00_0000 - 128).contains(&y_inj) {
            return 0xdead_0001;
        }
        let mut stamp = read_pcycle();
        let mut ticks = [0u32; 16];
        macro_rules! mark {
            ($idx:expr) => {{
                let now = read_pcycle();
                ticks[$idx] = ticks[$idx].wrapping_add(now.wrapping_sub(stamp) as u32);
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
        let part = RAW + 0x1A000;
        const NORMW: u32 = RAW + 0x40000;
        let di_chunk = (di_want / 9) * 4;
        let up_half = up_len / 2;
        let mut eps_bits = 0u32;
        let mut mix_scale_bits = 0u32;
        if super_mode {
            let h = (va_di + di_want + normw_len) as *const u32;
            eps_bits = read_volatile(h);
            mix_scale_bits = read_volatile(h.add(1));
            if read_volatile(h.add(2)) != 4
                || read_volatile(h.add(3)) != 7
                || read_volatile(h.add(4)) != 4 {
                return 0xdead_0001;
            }
            let mut chain = core::mem::MaybeUninit::<[UdmaDesc0; 2]>::uninit();
            issue_pair(chain.as_mut_ptr() as *mut UdmaDesc0,
                       [x, va_di + di_want], [X, NORMW], [8192 * 4, normw_len]);
            dma_wait();
        } else {
            dma_issue(desc, x, 8192 * 4, X);
            dma_wait();
        }
        mark!(1);
        if super_mode {
            ocdsp_hc_rmsnorm(X as *mut f32, NORMW as *const f32, 8192, eps_bits);
            mark!(11);
        }
        if dump {
            dma_issue(desc, X, 8192 * 4, y_inj + 128);
            dma_wait();
        }
        dma_issue(desc, va_di, di_chunk, HC_DI);
        ocdsp_dense_prepare(X, 8192);
        mark!(2);
        dma_wait();
        mark!(3);
        dma_issue(desc, va_di + di_chunk, di_want - di_chunk, HC_DI + di_chunk);
        let fmt_di = if flags & 1 != 0 { 9 } else { 0 };
        let op_di0 = (4u32 << 16) | (32u32 << 8) | fmt_di;
        ocdsp_moe_matrix(op_di0 as i32, HC_DI, di_out, X);
        mark!(4);
        dma_wait();
        mark!(3);
        // Start the first up half while the tail down chunk computes.
        dma_issue(desc, va_up, up_half, HC_UP);
        ocdsp_moe_matrix_hc1(fmt_di as i32, 32, HC_DI + di_chunk,
                             di_out + 4 * 128, X, part);
        syncht();
        mark!(4);
        ocdsp_hc_activate(di_out, rank_buf, 256, scale_bits, bias_bits, unary);
        syncht();
        if dump {
            dma_issue(desc, rank_buf, 256 * 4, y_inj + 128 + 8192 * 4);
            dma_wait();
        }
        ocdsp_dense_prepare(rank_buf, 256);
        mark!(5);
        dma_wait();
        mark!(6);
        dma_issue(desc, va_up + up_half, up_len - up_half, HC_UP + up_half);
        let fmt_up = if flags & 2 != 0 { 9 } else { 0 };
        let op_up = (128u32 << 16) | (1u32 << 8) | fmt_up;
        ocdsp_moe_matrix(op_up as i32, HC_UP, up_out, rank_buf);
        mark!(7);
        dma_wait();
        mark!(6);
        ocdsp_moe_matrix(op_up as i32, HC_UP + up_half, up_out + 128 * 128, rank_buf);
        syncht();
        mark!(7);
        if super_mode {
            ocdsp_hc_mix(up_out as *const f32, X as *const f32,
                         up_out as *mut f32, 2048, 4, mix_scale_bits);
            syncht();
            mark!(12);
        }
        dma_issue(desc, up_out, if super_mode { 2048 * 4 } else { 8192 * 4 }, y_up);
        dma_wait();
        mark!(8);
        // Keep inject output in words 0..3 and publish phase counters in 4..19.
        let trace_ptr = (di_out + 256 * 4) as *mut u32;
        for j in 0..16 {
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

// Two-token hyper-connection block sharing down/inject/up weight DMA.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
unsafe fn hc_fused_n2(m: *const u32) -> u32 {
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
        let base_flags = flags & 7;
        let di_vec = if base_flags & 1 != 0 { 53u32 } else { 37u32 };
        let up_vec = if base_flags & 2 != 0 { 53u32 } else { 37u32 };
        let super_mode = base_flags & 4 != 0;
        let di_want = 288u32 * 32 * di_vec * 4;
        let up_want = 8192u32 * up_vec * 4;
        let normw_len = 8192u32 * 4;
        let di_want_total = di_want + if super_mode { normw_len + 128 } else { 0 };
        let y_row = if super_mode { 2048u32 * 4 } else { 8192u32 * 4 };
        let y_want = 2 * y_row;
        let x_len_want = 2 * 8192 * 4;
        if n != 8192 || rank != 256 || flags > 15
            || !(unary == 7 || unary == 10)
            || di_len != di_want_total || up_len != up_want
            || x_len != x_len_want
            || (y_up_len != y_want && !(super_mode && y_up_len == x_len_want))
            || y_inj_len != 128
            || di_hi > 15 || up_hi > 15
            || (di_lo | up_lo | x | y_up | y_inj) & 127 != 0
            || !(0x8c00_0000..=0x8d00_0000 - x_len_want).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000 - y_up_len).contains(&y_up)
            || !(0x8c00_0000..=0x8d00_0000 - 128).contains(&y_inj) {
            return 0xdead_0001;
        }
        let mut stamp = read_pcycle();
        let mut ticks = [0u32; 16];
        macro_rules! mark {
            ($idx:expr) => {{
                let now = read_pcycle();
                ticks[$idx] = ticks[$idx].wrapping_add(now.wrapping_sub(stamp) as u32);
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
        const X0: u32 = RAW + 0x8000;
        const X1: u32 = RAW + 0x10000;
        const DI0: u32 = RAW + 0x18000;
        const DI1: u32 = RAW + 0x19000;
        const RANK0: u32 = RAW + 0x1A000;
        const RANK1: u32 = RAW + 0x1B000;
        const PART: u32 = RAW + 0x1C000;
        const PART1: u32 = RAW + 0x1D000;
        const UP0: u32 = RAW + 0x20000;
        const UP1: u32 = RAW + 0x28000;
        const INJOUT: u32 = RAW + 0x30000;
        const NORMW: u32 = RAW + 0x40000;
        let di_chunk = (di_want / 9) * 4;
        let up_half = up_len / 2;
        let mut eps_bits = 0u32;
        let mut mix_scale_bits = 0u32;
        let mut chain = core::mem::MaybeUninit::<[UdmaDesc0; 2]>::uninit();
        let ptr = chain.as_mut_ptr() as *mut UdmaDesc0;
        if super_mode {
            let h = (va_di + di_want + normw_len) as *const u32;
            eps_bits = read_volatile(h);
            mix_scale_bits = read_volatile(h.add(1));
            if read_volatile(h.add(2)) != 4
                || read_volatile(h.add(3)) != 7
                || read_volatile(h.add(4)) != 4 {
                return 0xdead_0001;
            }
            issue_pair(ptr, [x, x + 8192 * 4], [X0, X1], [8192 * 4, 8192 * 4]);
            dma_wait();
            dma_issue(desc, va_di + di_want, normw_len, NORMW);
            dma_wait();
        } else {
            issue_pair(ptr, [x, x + 8192 * 4], [X0, X1], [8192 * 4, 8192 * 4]);
            dma_wait();
        }
        mark!(1);
        if super_mode {
            ocdsp_hc_rmsnorm(X0 as *mut f32, NORMW as *const f32, 8192, eps_bits);
            ocdsp_hc_rmsnorm(X1 as *mut f32, NORMW as *const f32, 8192, eps_bits);
            mark!(11);
        }
        dma_issue(desc, va_di, di_chunk, HC_DI);
        ocdsp_moe_select(0);
        ocdsp_dense_prepare(X0, 8192);
        ocdsp_moe_select(1);
        ocdsp_dense_prepare(X1, 8192);
        mark!(2);
        dma_wait();
        mark!(3);
        dma_issue(desc, va_di + di_chunk, di_want - di_chunk, HC_DI + di_chunk);
        let fmt_di = if base_flags & 1 != 0 { 9 } else { 0 };
        let op_di0 = (4u32 << 16) | (32u32 << 8) | fmt_di;
        ocdsp_moe_matrix_n2(op_di0 as i32, HC_DI, DI0, DI1, X0, X1);
        mark!(4);
        dma_wait();
        mark!(3);
        dma_issue(desc, va_up, up_half, HC_UP);
        ocdsp_moe_matrix_hc1_n2(fmt_di as i32, 32, HC_DI + di_chunk,
                                DI0 + 4 * 128, DI1 + 4 * 128, PART, PART1);
        syncht();
        mark!(4);
        ocdsp_hc_activate(DI0, RANK0, 256, scale_bits, bias_bits, unary);
        ocdsp_hc_activate(DI1, RANK1, 256, scale_bits, bias_bits, unary);
        syncht();
        ocdsp_moe_select(0);
        ocdsp_dense_prepare(RANK0, 256);
        ocdsp_moe_select(1);
        ocdsp_dense_prepare(RANK1, 256);
        mark!(5);
        dma_wait();
        mark!(6);
        dma_issue(desc, va_up + up_half, up_len - up_half, HC_UP + up_half);
        let fmt_up = if base_flags & 2 != 0 { 9 } else { 0 };
        let op_up = (128u32 << 16) | (1u32 << 8) | fmt_up;
        ocdsp_moe_matrix_n2(op_up as i32, HC_UP, UP0, UP1, RANK0, RANK1);
        mark!(7);
        dma_wait();
        mark!(6);
        ocdsp_moe_matrix_n2(op_up as i32, HC_UP + up_half,
                            UP0 + 128 * 128, UP1 + 128 * 128, RANK0, RANK1);
        syncht();
        mark!(7);
        if super_mode {
            ocdsp_hc_mix(UP0 as *const f32, X0 as *const f32, UP0 as *mut f32, 2048, 4, mix_scale_bits);
            ocdsp_hc_mix(UP1 as *const f32, X1 as *const f32, UP1 as *mut f32, 2048, 4, mix_scale_bits);
            syncht();
            mark!(12);
            issue_pair(ptr, [UP0, UP1], [y_up, y_up + 2048 * 4], [2048 * 4; 2]);
            dma_wait();
        } else {
            dma_issue(desc, UP0, 2 * 8192 * 4, y_up);
            dma_wait();
        }
        mark!(8);
        let inj0 = (DI0 + 256 * 4) as *const u32;
        let inj1 = (DI1 + 256 * 4) as *const u32;
        let out = INJOUT as *mut u32;
        for j in 0..4 {
            write_volatile(out.add(j), read_volatile(inj0.add(j)));
            write_volatile(out.add(4+j), read_volatile(inj1.add(j)));
        }
        for j in 0..16 {
            write_volatile(out.add(8+j), ticks[j]);
        }
        for j in 24..32 { write_volatile(out.add(j), 0); }
        syncht();
        dma_issue(desc, INJOUT, 128, y_inj);
        dma_wait();
        mark!(9);
        syncht();
        mark!(10);
        0
    }
}
