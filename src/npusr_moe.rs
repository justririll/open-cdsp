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
    fn ocdsp_moe_matrix_n2_slots(op: i32, w: u32, dst0: u32, dst1: u32,
                                 x0: u32, x1: u32, s0: i32, s1: i32);
    fn ocdsp_moe_matrix_hc1(fmt: i32, blocks: i32, w: u32, dst: u32, x: u32, part: u32);
    fn ocdsp_moe_matrix_hc1_n2(fmt: i32, blocks: i32, w: u32, dst0: u32, dst1: u32,
                               part0: u32, part1: u32);
    fn ocdsp_moe_route(x: u32, scores: u32, shared: u32, ids: *mut u32);
    fn ocdsp_moe_activate(pair: u32, tmp: u32, limit: u32, weights: u32, shared: u32);
    fn ocdsp_moe_accum(down: u32, dst: u32, route: i32);
    fn ocdsp_moe_matrix_x(op: i32, w: u32, dst: u32, x: u32, xb: u32, kb: u32);
    fn ocdsp_moe_matrix_n2_x(op: i32, w: u32, dst0: u32, dst1: u32,
                             x0: u32, x1: u32, xb0: u32, xb1: u32,
                             kb0: u32, kb1: u32);
    fn ocdsp_moe_prepare_x(x: u32, q: u32, kb: u32, blocks: u32);
    fn ocdsp_moe_activate_x(pair: u32, tmp: u32, limit: u32, weights: u32,
                            shared: u32, ydst: u32);
    fn ocdsp_moe_stage_x(slot: u32, xsrc: u32, kbsrc: u32);
    fn ocdsp_moe_stage_y(slot: u32, ysrc: u32);
    fn ocdsp_moe_route_x(x: u32, logits: u32, gate: u32, ids: u32,
                         shared_out: u32, prob_out: u32);
    fn ocdsp_moe_accum_scale_bits(down: u32, dst: u32, scale_bits: u32, accumulate: u32);
    fn ocdsp_hc_rmsnorm(x: *mut f32, w: *const f32, n: u32, eps_bits: u32);
    fn ocdsp_hc_mix(up: *const f32, xn: *const f32, dst: *mut f32,
                    ne0: u32, nsum: u32, scale_bits: u32);
    fn ocdsp_hmx_activate(x: *const f32, nrows: u32, cols: u32) -> i32;
    fn ocdsp_hmx_dense(w: *const u8, rows: u32, cols: u32, fmt: u32,
                       nrows: u32, y_arena: u32) -> i32;
    fn ocdsp_moe_hmx_prefill(va0: u32, va1: u32, va2: u32, va3: u32,
                             input: u32, output: u32, nrows: u32,
                             q6: u32, limit: u32) -> i32;
    fn ocdsp_hmx_hc(di_w: *const u8, up_w: *const u8, nrows: u32,
                    di_fmt53: u32, up_fmt53: u32, super_mode: i32,
                    unary: u32, scale_bits: u32, bias_bits: u32,
                    x_arena: u32, yup_arena: u32, yinj_arena: u32) -> i32;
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
    let nrows_hdr = ((q6 >> 1) & 511) + 1;
    let span_hdr = nrows_hdr * 8192;
    let arena = 0x8c00_0000..=0x8d00_0000 - span_hdr;
    if !arena.contains(&input) || !arena.contains(&output) || (input | output) & 127 != 0 || q6 > 1023 {
        return (0xdead_0001, 0);
    }
    if nrows_hdr >= 5 { return run_prefill(input, output, q6); }
    if q6 >= 2 { return run_multi(input, output, q6); }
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

// Multi-token MoE with shared weight DMA and expert deduplication.
// flags = shared_q6 | ((nrows - 1) << 1), nrows in 2..4.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
unsafe fn run_multi(input: u32, output: u32, flags: u32) -> (u32, u32) {
    let q6 = flags & 1;
    let nrows = (((flags >> 1) & 3) + 1) as usize;
    let span = (nrows as u32) * 8192;
    let arena = 0x8c00_0000..=0x8d00_0000 - span;
    if flags > 7 || nrows < 2 || !arena.contains(&input) || !arena.contains(&output)
        || (input | output) & 127 != 0 {
        return (0xdead_0001, 0);
    }
    unsafe {
        const X: u32 = RAW + 0x8000;
        const SCORES: u32 = RAW + 0x10000;
        const ACC: u32 = RAW + 0x14000;
        const PAIR_A: u32 = RAW + 0x1C000;
        const PAIR_B: u32 = RAW + 0x1D000;
        const TMP: u32 = RAW + 0x1E000;
        const DOWN_TMP: u32 = RAW + 0x20000;
        const ROUTE: u32 = RAW + 0x22000;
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
        dma_issue(desc, input, span, X);
        dma_wait();
        // Router weights are fetched once for all tokens.
        dma_issue(desc, va[3], M, BANK[0]);
        for t in 0..nrows {
            ocdsp_moe_select(t as u32);
            ocdsp_dense_prepare(X + (t as u32) * 8192, 0);
        }
        dma_wait();
        dma_issue(desc, va[3]+M, M+8192, BANK[0]+M);
        let mut p = 0usize;
        while p + 1 < nrows {
            let a = p as u32;
            ocdsp_moe_matrix_n2_slots(5, BANK[0],
                SCORES + a * 0x400, SCORES + (a + 1) * 0x400,
                X + a * 8192, X + (a + 1) * 8192, 0, 0);
            p += 2;
        }
        if p < nrows {
            let a = p as u32;
            ocdsp_moe_matrix(5, BANK[0], SCORES + a * 0x400, X + a * 8192);
        }
        dma_wait();
        let shared = va[3]+2*M+8192;
        issue_pair(ptr, [shared, shared+Q4K], [BANK[1], BANK[1]+M], [Q4K; 2]);
        p = 0;
        while p + 1 < nrows {
            let a = p as u32;
            ocdsp_moe_matrix_n2_slots(6, BANK[0],
                SCORES + a * 0x400, SCORES + (a + 1) * 0x400,
                X + a * 8192, X + (a + 1) * 8192, 0, 0);
            p += 2;
        }
        if p < nrows {
            let a = p as u32;
            ocdsp_moe_matrix(6, BANK[0], SCORES + a * 0x400, X + a * 8192);
        }
        let mut ids = [0u32; 32];
        for t in 0..nrows {
            let a = t as u32;
            ocdsp_moe_select(a);
            let mut row = [0u32; 8];
            ocdsp_moe_route(X + a * 8192, SCORES + a * 0x400,
                            BANK[0]+2*M, row.as_mut_ptr());
            for j in 0..8 {
                if row[j] >= 256 { return (0xdead_0001, 0); }
                ids[t*8 + j] = row[j];
                if t == 0 { write_volatile(base.add(16+j), row[j]); }
            }
        }
        dma_wait();
        // Union of routed experts with per-token route slots.
        let mut uniq = [0u32; 32];
        let mut umask = [0u8; 32];
        let mut uslot = [[8u8; 4]; 32];
        let mut u_cnt = 0usize;
        for t in 0..nrows {
            for j in 0..8 {
                let id = ids[t*8 + j];
                let mut u = 0usize;
                while u < u_cnt && uniq[u] != id { u += 1; }
                if u == u_cnt {
                    uniq[u] = id;
                    umask[u] = 0;
                    uslot[u] = [8u8; 4];
                    u_cnt += 1;
                }
                umask[u] |= 1u8 << t;
                uslot[u][t] = j as u8;
            }
        }
        write_volatile(base.add(24), u_cnt as u32);
        // Shared first, then each unique routed expert with one DMA per weight.
        let down_w = BANK[0] + 2*M;
        for i in 0..=u_cnt {
            let bank = BANK[(i+1)&1];
            let (src, size, down_op) = if i == 0 {
                (shared+2*Q4K, if q6 != 0 { 1310720 } else { Q4K }, 3+q6 as i32)
            } else {
                (va[2]+uniq[i-1]*Q4K, Q4K, 3)
            };
            let next_bank = BANK[i&1];
            let off = if i < u_cnt { uniq[i]*Q40 } else { 0 };
            if i < u_cnt {
                issue_pair(ptr, [src, va[0]+off], [down_w, next_bank], [size, Q40]);
            } else {
                dma_issue(desc, src, size, down_w);
            }
            let emask = if i == 0 { ((1u32 << nrows) - 1) as u8 } else { umask[i-1] };
            let up_op = if i == 0 { 2 } else { 1 };
            let lim = if i == 0 { 0 } else { limit };
            let shared_flag = (i == 0) as u32;
            let mut list = [0usize; 4];
            let mut cnt = 0usize;
            for t in 0..nrows {
                if emask & (1u8 << t) != 0 { list[cnt] = t; cnt += 1; }
            }
            let mut k = 0usize;
            while k < cnt {
                let ta = list[k];
                let a = ta as u32;
                if k + 1 < cnt {
                    let tb = list[k+1];
                    let b = tb as u32;
                    ocdsp_moe_matrix_n2_slots(up_op, bank, PAIR_A, PAIR_B,
                        X + a*8192, X + b*8192, a as i32, b as i32);
                    ocdsp_moe_matrix_n2_slots(up_op, bank+M, PAIR_A+2048, PAIR_B+2048,
                        X + a*8192, X + b*8192, a as i32, b as i32);
                    ocdsp_moe_select(a);
                    ocdsp_moe_activate(PAIR_A, TMP, lim, bank, shared_flag);
                    ocdsp_moe_select(b);
                    ocdsp_moe_activate(PAIR_B, TMP, lim, bank, shared_flag);
                    k += 2;
                } else {
                    ocdsp_moe_select(a);
                    ocdsp_moe_matrix(up_op, bank, PAIR_A, X + a*8192);
                    ocdsp_moe_matrix(up_op, bank+M, PAIR_A+2048, X + a*8192);
                    ocdsp_moe_activate(PAIR_A, TMP, lim, bank, shared_flag);
                    k += 1;
                }
            }
            dma_wait();
            if i < u_cnt {
                dma_issue(desc, va[1]+off, Q40, next_bank+M);
            }
            k = 0;
            while k < cnt {
                let ta = list[k];
                let a = ta as u32;
                let sa = if i == 0 { 8usize } else { uslot[i-1][ta] as usize };
                let da = if ta == 0 { DOWN_TMP } else {
                    ROUTE + (((ta*9 + sa) as u32) * 0x2000)
                };
                if k + 1 < cnt {
                    let tb = list[k+1];
                    let b = tb as u32;
                    let sb = if i == 0 { 8usize } else { uslot[i-1][tb] as usize };
                    let db = if tb == 0 { DOWN_TMP } else {
                        ROUTE + (((tb*9 + sb) as u32) * 0x2000)
                    };
                    ocdsp_moe_matrix_n2_slots(down_op, down_w, da, db,
                        X + a*8192, X + b*8192, a as i32, b as i32);
                    k += 2;
                } else {
                    ocdsp_moe_select(a);
                    ocdsp_moe_matrix(down_op, down_w, da, X + a*8192);
                    k += 1;
                }
            }
            if emask & 1 != 0 {
                ocdsp_moe_select(0);
                let r0 = if i == 0 { -1i32 } else { uslot[i-1][0] as i32 };
                ocdsp_moe_accum(DOWN_TMP, ACC, r0);
            }
            if i < u_cnt { dma_wait(); }
        }
        // Reproduce each token's own route accumulation order for bit-exact N=1 results.
        for t in 1..nrows {
            let a = t as u32;
            let dst = ACC + a * 0x2000;
            ocdsp_moe_select(a);
            ocdsp_moe_accum(ROUTE + ((t*9 + 8) as u32) * 0x2000, dst, -1);
            for j in 0..8u32 {
                ocdsp_moe_accum(ROUTE + ((t*9 + j as usize) as u32) * 0x2000, dst, j as i32);
            }
        }
        syncht();
        dma_issue(desc, ACC, span, output);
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
        let ncode = (flags >> 5) & 3;
        let nrows = ncode + 1;
        let base_flags = flags & 31;
        let q40 = base_flags == 17;
        let q6 = if q40 { 0 } else { base_flags & 1 };
        let probe = if q40 { 0 } else { (base_flags >> 1) & 3 };
        let packed = if q40 { 0 } else { (base_flags >> 3) & 1 };
        let index = base_flags == 16;
        let (lo, hi, x, y) = (get(8), get(9), get(11), get(14));
        let cols = get(2);
        let x_len = cols * 4 * nrows;
        let y_len = rows * 4 * nrows;
        if flags > 127 || nrows > 4 || nrows == 0 || (!q40 && base_flags > 16)
            || (index && (cols != 2048 || rows != 128 || nrows != 1))
            || (q40 && (nrows != 1 || cols != 2048 || rows % 512 != 0))
            || (nrows > 2 && probe != 0) || packed > q6
            || !(32..=16384).contains(&rows) || rows % 32 != 0
            || !(256..=8192).contains(&cols) || cols % 256 != 0
            || hi > 15 || (lo | x | y) & 127 != 0
            || get(12) != u32::MAX || get(13) != x_len || get(15) != u32::MAX
            || get(16) != y_len || !(0x8c00_0000..=0x8d00_0000-x_len).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000-y_len).contains(&y) {
            return 0xdead_0001;
        }
        let blocks = cols/256;
        let stride = blocks * 4 * (if index { 512 } else if q40 { 36 } else if q6 == 0 { 37 } else if packed == 1 { 53 } else { 69 });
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
        const OUT0: u32 = RAW + 0x30000;
        // Only consecutive dense nodes with unchanged arena input may
        // share the prepared activation. A graph starts with a cold X.
        let reuse = if has_prev && !index {
            let prev = m.sub(28);
            let p = |i| read_volatile(prev.add(i));
            let pf = p(3);
            read_volatile(prev.sub(1)) == 0 && p(0)==12 && p(2)==cols
                && ((pf >> 5) & 3) == ncode && (pf & 31) == (flags & 31)
                && (flags & 31) <= 17 && p(11)==x
                && (p(14)+p(16)<=x || p(14)>=x+x_len)
        } else { false };
        if !reuse {
            dma_issue(desc, x, x_len, X0);
            dma_wait();
        }
        if probe != 3 { dma_issue(desc, va, step.min(rows)*stride, BANK[0]); }
        if !reuse && !index {
            if q40 {
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(X0, 0);
            } else {
                for t in 0..nrows {
                    ocdsp_moe_select(t);
                    ocdsp_dense_prepare(X0 + t*cols*4, cols);
                }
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
            } else if index {
                ocdsp_moe_select(0);
                ocdsp_moe_matrix(0, BANK[bank], OUT0+row*4, X0);
            } else if q40 {
                let op = (count/32 << 16) | (blocks << 8) | 2u32;
                ocdsp_moe_select(0);
                ocdsp_moe_matrix(op as i32, BANK[bank], OUT0+row*4, X0);
            } else {
                let op = (count/32 << 16) | (blocks << 8) | (base_flags & 9);
                match nrows {
                    1 => {
                        ocdsp_moe_select(0);
                        ocdsp_moe_matrix(op as i32, BANK[bank], OUT0+row*4, X0);
                    }
                    2 => {
                        ocdsp_moe_select(0);
                        ocdsp_moe_matrix_n2_slots(op as i32, BANK[bank],
                            OUT0+row*4, OUT0+rows*4+row*4,
                            X0, X0+cols*4, 0, 1);
                    }
                    _ => {
                        ocdsp_moe_select(0);
                        ocdsp_moe_matrix_n2_slots(op as i32, BANK[bank],
                            OUT0+row*4, OUT0+rows*4+row*4,
                            X0, X0+cols*4, 0, 1);
                        if nrows == 3 {
                            ocdsp_moe_select(2);
                            ocdsp_moe_matrix(op as i32, BANK[bank],
                                OUT0+2*rows*4+row*4, X0+2*cols*4);
                        } else {
                            ocdsp_moe_select(2);
                            ocdsp_moe_matrix_n2_slots(op as i32, BANK[bank],
                                OUT0+2*rows*4+row*4, OUT0+3*rows*4+row*4,
                                X0+2*cols*4, X0+3*cols*4, 2, 3);
                        }
                    }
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


// Multi-token MoE prefill (N=5..512) with FP16 HMX and global expert dedup.
// The fw28 command carries flags = shared_q6 | ((nrows - 1) << 1); the layer
// runs in C (hmx_moe.h) with one weight DMA per unique expert.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
unsafe fn run_prefill(input: u32, output: u32, flags: u32) -> (u32, u32) {
    unsafe {
        let q6 = flags & 1;
        let nrows = (((flags >> 1) & 511) + 1) as u32;
        if flags > 1023 || nrows < 5 || nrows > 512 {
            return (0xdead_0001, 0);
        }
        let span = nrows * 8192;
        let arena = 0x8c00_0000..=0x8d00_0000 - span;
        if !arena.contains(&input) || !arena.contains(&output)
            || (input | output) & 127 != 0 {
            return (0xdead_0001, 0);
        }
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
        let rc = ocdsp_moe_hmx_prefill(va[0], va[1], va[2], va[3],
                                        input, output, nrows, q6, limit);
        syncht();
        if rc != 0 { (0xdead_0001, 0) } else { (8, 0) }
    }
}

// HMX 32x32 prefill for packed 37-vector Q4_K / 53-vector Q6_K weights.
// Input X is quantized in ocdsp_hmx_prepare; adjacent nodes with identical X
// reuse the VTCM activation croutons.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
pub(super) unsafe fn dense_hmx(m: *const u32, has_prev: bool) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let rows = get(1);
        let cols = get(2);
        let flags = get(3);
        let base = flags & 31;
        let nrows = ((flags >> 5) & 255) + 1;
        let fmt = if base == 9 { 9u32 } else if base == 0 { 0u32 } else { return 0xdead_0001; };
        let vecs = if fmt == 9 { 53u32 } else { 37u32 };
        let (lo, hi, x, y) = (get(8), get(9), get(11), get(14));
        let w_len = rows * (cols / 256) * vecs * 4;
        let x_len = cols * 4 * nrows;
        let y_len = rows * 4 * nrows;
        if flags > 8191 || flags != (base | ((nrows - 1) << 5)) || nrows > 256
            || !(32..=16384).contains(&rows) || rows % 32 != 0
            || !(256..=8192).contains(&cols) || cols % 256 != 0
            || hi > 15 || (lo | x | y) & 127 != 0
            || get(10) != w_len || get(12) != u32::MAX || get(13) != x_len
            || get(15) != u32::MAX || get(16) != y_len
            || get(17) != 0 || get(18) != 0 || get(19) != 0
            || get(20) != 0 || get(21) != 0 || get(22) != 0
            || !(0x8c00_0000..=0x8d00_0000 - x_len).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000 - y_len).contains(&y) {
            return 0xdead_0001;
        }
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let va = map_buf(lo, hi, w_len, CACHE_L1_L2_WB, &mut 0);
        if va == 0 { return 0xdead_0001; }
        isync();
        dma_tlb_sync();
        let reuse = if has_prev {
            let prev = m.sub(28);
            let p = |i| read_volatile(prev.add(i));
            read_volatile(prev.sub(1)) == 0 && p(0) == 14 && p(1) == rows
                && p(2) == cols && p(3) == flags && p(11) == x
                && (p(14) + p(16) <= x || p(14) >= x + x_len)
        } else { false };
        if !reuse {
            if ocdsp_hmx_activate(x as *const f32, nrows, cols) != 0 {
                return 0xdead_0001;
            }
        }
        let err = ocdsp_hmx_dense(va as *const u8, rows, cols, fmt, nrows, y);
        syncht();
        if err != 0 { 0xdead_0001 } else { 0 }
    }
}

#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
pub(super) unsafe fn hc_hmx(m: *const u32) -> u32 {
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
        let base = flags & 7;
        let di_fmt53 = if base & 1 != 0 { 1u32 } else { 0u32 };
        let up_fmt53 = if base & 2 != 0 { 1u32 } else { 0u32 };
        let super_mode = base & 4 != 0;
        let nrows = ((flags >> 3) & 255) + 1;
        let di_vec = if di_fmt53 != 0 { 53u32 } else { 37u32 };
        let up_vec = if up_fmt53 != 0 { 53u32 } else { 37u32 };
        let di_want = 288u32 * 32 * di_vec * 4;
        let di_len_want = di_want + if super_mode { 8192 * 4 + 128 } else { 0 };
        let up_len_want = 8192u32 * up_vec * 4;
        let y_row = if super_mode { 2048u32 * 4 } else { 8192u32 * 4 };
        let x_want = nrows * 8192 * 4;
        let y_want = nrows * y_row;
        let inj_want = nrows * 16;
        if n != 8192 || rank != 256 || flags > 2047 || flags != (base | ((nrows - 1) << 3)) || nrows > 256
            || !(unary == 7 || unary == 10)
            || di_len != di_len_want || up_len != up_len_want
            || x_len != x_want || y_up_len != y_want || y_inj_len != inj_want
            || di_hi > 15 || up_hi > 15
            || (di_lo | up_lo | x | y_up | y_inj) & 127 != 0
            || !(0x8c00_0000..=0x8d00_0000 - x_want).contains(&x)
            || !(0x8c00_0000..=0x8d00_0000 - y_want).contains(&y_up)
            || !(0x8c00_0000..=0x8d00_0000 - inj_want).contains(&y_inj)
            || get(23) != 0 || get(24) != 0 || get(25) != 0 {
            return 0xdead_0001;
        }
        syncht();
        ensure_hmx_ssr();
        invalidate_vtcm_cache();
        let mut slot = 0u32;
        let va_di = map_buf(di_lo, di_hi, di_len, CACHE_L1_L2_WB, &mut slot);
        let va_up = map_buf(up_lo, up_hi, up_len, CACHE_L1_L2_WB, &mut slot);
        if va_di == 0 || va_up == 0 { return 0xdead_0001; }
        isync();
        dma_tlb_sync();
        let err = ocdsp_hmx_hc(
            va_di as *const u8, va_up as *const u8, nrows,
            di_fmt53, up_fmt53, if super_mode { 1 } else { 0 },
            unary, scale_bits, bias_bits, x, y_up, y_inj);
        syncht();
        if err != 0 { 0xdead_0001 } else { 0 }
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
        if ((flags >> 3) & 3) != 0 { return hc_fused_multi(m); }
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

// Multi-token hyper-connection block sharing down/inject/up weight DMA.
// Pairs reuse the loaded weights; only the first pair overlaps the loads.
#[inline(never)]
#[unsafe(link_section = ".npusr_rust")]
unsafe fn hc_fused_multi(m: *const u32) -> u32 {
    unsafe {
        let get = |i| read_volatile(m.add(i));
        let n = get(1);
        let rank = get(2);
        let flags = get(3);
        let nrows = (flags >> 3) & 3;
        let nrows = nrows + 1;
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
        let y_want = nrows * y_row;
        let x_len_want = nrows * 8192 * 4;
        if n != 8192 || rank != 256 || flags > 31 || nrows < 2 || nrows > 4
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
        if super_mode {
            let h = (va_di + di_want + normw_len) as *const u32;
            eps_bits = read_volatile(h);
            mix_scale_bits = read_volatile(h.add(1));
            if read_volatile(h.add(2)) != 4
                || read_volatile(h.add(3)) != 7
                || read_volatile(h.add(4)) != 4 {
                return 0xdead_0001;
            }
        }
        let fmt_di = if base_flags & 1 != 0 { 9 } else { 0 };
        let op_di0 = (4u32 << 16) | (32u32 << 8) | fmt_di;
        let fmt_up = if base_flags & 2 != 0 { 9 } else { 0 };
        let op_up = (128u32 << 16) | (1u32 << 8) | fmt_up;
        let mut chain = core::mem::MaybeUninit::<[UdmaDesc0; 2]>::uninit();
        let ptr = chain.as_mut_ptr() as *mut UdmaDesc0;
        let npairs = (nrows as usize + 1) / 2;
        for pair in 0..npairs {
            let t0 = (pair * 2) as u32;
            let two = t0 + 1 < nrows;
            if pair == 0 {
                issue_pair(ptr, [x, x + 8192 * 4], [X0, X1], [8192 * 4, 8192 * 4]);
                dma_wait();
                if super_mode {
                    dma_issue(desc, va_di + di_want, normw_len, NORMW);
                    dma_wait();
                }
            } else if two {
                issue_pair(ptr, [x + t0 * 8192 * 4, x + (t0 + 1) * 8192 * 4],
                           [X0, X1], [8192 * 4, 8192 * 4]);
                dma_wait();
            } else {
                dma_issue(desc, x + t0 * 8192 * 4, 8192 * 4, X0);
                dma_wait();
            }
            mark!(1);
            if super_mode {
                ocdsp_hc_rmsnorm(X0 as *mut f32, NORMW as *const f32, 8192, eps_bits);
                if two { ocdsp_hc_rmsnorm(X1 as *mut f32, NORMW as *const f32, 8192, eps_bits); }
                mark!(11);
            }
            if pair == 0 {
                dma_issue(desc, va_di, di_chunk, HC_DI);
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(X0, 8192);
                ocdsp_moe_select(1);
                ocdsp_dense_prepare(X1, 8192);
                mark!(2);
                dma_wait();
                mark!(3);
                dma_issue(desc, va_di + di_chunk, di_want - di_chunk, HC_DI + di_chunk);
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
                    issue_pair(ptr, [UP0, UP1], [y_up, y_up + y_row], [y_row; 2]);
                } else {
                    dma_issue(desc, UP0, 2 * 8192 * 4, y_up);
                }
                dma_wait();
                let out = INJOUT as *mut u32;
                let i0 = (DI0 + 256 * 4) as *const u32;
                let i1 = (DI1 + 256 * 4) as *const u32;
                for j in 0..4 {
                    write_volatile(out.add(j), read_volatile(i0.add(j)));
                    write_volatile(out.add(4+j), read_volatile(i1.add(j)));
                }
            } else if two {
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(X0, 8192);
                ocdsp_moe_select(1);
                ocdsp_dense_prepare(X1, 8192);
                ocdsp_moe_matrix_n2(op_di0 as i32, HC_DI, DI0, DI1, X0, X1);
                ocdsp_moe_matrix_hc1_n2(fmt_di as i32, 32, HC_DI + di_chunk,
                                        DI0 + 4 * 128, DI1 + 4 * 128, PART, PART1);
                syncht();
                ocdsp_hc_activate(DI0, RANK0, 256, scale_bits, bias_bits, unary);
                ocdsp_hc_activate(DI1, RANK1, 256, scale_bits, bias_bits, unary);
                syncht();
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(RANK0, 256);
                ocdsp_moe_select(1);
                ocdsp_dense_prepare(RANK1, 256);
                ocdsp_moe_matrix_n2(op_up as i32, HC_UP, UP0, UP1, RANK0, RANK1);
                ocdsp_moe_matrix_n2(op_up as i32, HC_UP + up_half,
                                    UP0 + 128 * 128, UP1 + 128 * 128, RANK0, RANK1);
                syncht();
                let y_pair = y_up + t0 * y_row;
                if super_mode {
                    ocdsp_hc_mix(UP0 as *const f32, X0 as *const f32, UP0 as *mut f32, 2048, 4, mix_scale_bits);
                    ocdsp_hc_mix(UP1 as *const f32, X1 as *const f32, UP1 as *mut f32, 2048, 4, mix_scale_bits);
                    syncht();
                    mark!(12);
                    issue_pair(ptr, [UP0, UP1], [y_pair, y_pair + y_row], [y_row; 2]);
                } else {
                    dma_issue(desc, UP0, 2 * 8192 * 4, y_pair);
                }
                dma_wait();
                let out = INJOUT as *mut u32;
                let i0 = (DI0 + 256 * 4) as *const u32;
                let i1 = (DI1 + 256 * 4) as *const u32;
                let o = 4 * t0 as usize;
                for j in 0..4 {
                    write_volatile(out.add(o+j), read_volatile(i0.add(j)));
                    write_volatile(out.add(o+4+j), read_volatile(i1.add(j)));
                }
            } else {
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(X0, 8192);
                ocdsp_moe_matrix(op_di0 as i32, HC_DI, DI0, X0);
                ocdsp_moe_matrix_hc1(fmt_di as i32, 32, HC_DI + di_chunk,
                                     DI0 + 4 * 128, X0, PART);
                syncht();
                ocdsp_hc_activate(DI0, RANK0, 256, scale_bits, bias_bits, unary);
                syncht();
                ocdsp_moe_select(0);
                ocdsp_dense_prepare(RANK0, 256);
                ocdsp_moe_matrix(op_up as i32, HC_UP, UP0, RANK0);
                ocdsp_moe_matrix(op_up as i32, HC_UP + up_half, UP0 + 128 * 128, RANK0);
                syncht();
                let y_row0 = y_up + t0 * y_row;
                if super_mode {
                    ocdsp_hc_mix(UP0 as *const f32, X0 as *const f32, UP0 as *mut f32, 2048, 4, mix_scale_bits);
                    syncht();
                    mark!(12);
                }
                dma_issue(desc, UP0, y_row, y_row0);
                dma_wait();
                let out = INJOUT as *mut u32;
                let i0 = (DI0 + 256 * 4) as *const u32;
                let o = 4 * t0 as usize;
                for j in 0..4 { write_volatile(out.add(o+j), read_volatile(i0.add(j))); }
            }
            mark!(8);
        }
        let out = INJOUT as *mut u32;
        let toff = 4 * nrows as usize;
        for j in 0..16 { write_volatile(out.add(toff+j), ticks[j]); }
        for j in (toff+16)..32 { write_volatile(out.add(j), 0); }
        syncht();
        dma_issue(desc, INJOUT, 128, y_inj);
        dma_wait();
        mark!(9);
        syncht();
        mark!(10);
        0
    }
}
