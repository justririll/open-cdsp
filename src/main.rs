#![no_std]
#![no_main]
#![feature(asm_experimental_arch)]

mod compute;
mod dma;
mod hmx;
mod hvx;
mod mmu;
mod npusr;
mod render;
use dma::*;
use hmx::*;
use hvx::*;
use mmu::*;
use compute::{AFFINE, SHARED_PLANE, scale_bytes};
use core::arch::{asm, naked_asm};
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, Ordering};

/// Shared telemetry & command mailbox in DDR (uncached 16 KB TLB page: 0x8b90_4000..0x8b90_8000).
const TELEM_ADDR: usize = 0x8b90_4000;
/// Boot stack top (inside cached 64 KB TLB page: 0x8b91_0000..0x8b92_0000).
const STACK_TOP: usize = 0x8b92_0000;
/// SMEM(5, 432) CDSP->APPS SMP2P "master-kernel" value word (from qcom_smem_get).
const SMP2P_MASTER_KERNEL_VAL: usize = 0xfff8_3094;
/// CDSP MPROC IPCC_REG_SEND_ID (0x00400000 + client 6 * 0x1000 + 0x0c).
const IPCC_CDSP_MPROC_SEND: usize = 0x0040_600c;
/// (IPCC_CLIENT_APSS = 8) << 16 | (IPCC_MPROC_SIGNAL_SMP2P = 2).
const IPCC_SEND_APSS_SMP2P: u32 = (8 << 16) | 2;

const MAGIC_CDSP: u32 = 0x4344_5350; // "CDSP"

/// Command opcodes for the shared-memory command mailbox.
const CMD_NOP: u32 = 0;
const CMD_PING: u32 = 1;
const CMD_ADD_U32: u32 = 2;
const CMD_DOT_I8: u32 = 3;
const CMD_DOT_I8_HVX: u32 = 4;
const CMD_READ_CFGBASE: u32 = 5;
const CMD_PHYS_READ: u32 = 6;
const CMD_PHYS_WRITE: u32 = 7;
const CMD_HVX_ON: u32 = 8;
const CMD_TCM_BANK_ON: u32 = 9;
const CMD_TCM_BANK_OFF: u32 = 10;
const CMD_HVX_PROBE: u32 = 11;
const CMD_HVX_LLM: u32 = 12;
const CMD_RSC_READ: u32 = 14;
const CMD_DOT_I8_HVX_MT: u32 = 15;
const CMD_SET_Q6_PLL: u32 = 16;
const CMD_MEMCPY_HVX: u32 = 17;
const CMD_MAP_WINDOW: u32 = 18;
const CMD_DCACHE_INV: u32 = 19;
const CMD_MATVEC_Q4_SUPER: u32 = 21;
const CMD_BW_READ_MT: u32 = 22;
const CMD_DMA_BW: u32 = 23;
// Internal K flag for 16-element scale groups in the HVX kernels.
const GROUP16: u32 = 1 << 30;
const CMD_INT8: u32 = 30;
const CMD_HMX_U8S8: u32 = 32;
const CMD_HMX_Q4_INT8: u32 = 33;
const CMD_NPUSR_CONV: u32 = 34;
const CMD_NPUMF_V21: u32 = 35;
const CMD_NN_OP: u32 = 36;
const CMD_NN_GRAPH: u32 = 37;
const CMD_Q40_TILES: u32 = 38;
const CMD_MOE: u32 = 39;
const CMD_FSR_LITE: u32 = 40;
const CMD_MATVEC_Q8_SUPER: u32 = 24;
const CMD_MATMUL_Q4_BATCH4: u32 = 25;
const CMD_HMX_PROBE: u32 = 26;
const CMD_MATMUL_Q4_HMX: u32 = 27;


/// Matvec descriptor placed in uncached mailbox page at TELEM_ADDR + 0x100.
const MATVEC_DESC_ADDR: usize = TELEM_ADDR + 0x100;

#[repr(C)]
struct MatvecDesc {
    w_va: u32,
    x_va: u32,
    y_va: u32,
    m: u32,
    k: u32,
}

/// Shared multi-thread work descriptor inside cached 64 KB stack page.
/// Layout in 0x8b91_0000..0x8b92_0000:
///   0x8b91_0000..0x8b91_01FF : per-thread 128B HVX scratch (4 * 128B)
///   0x8b91_0200..0x8b91_02FF : WorkDesc (shared by T0..T3)
///   0x8b91_0400..0x8b91_4000 : T3 stack
///   0x8b91_4000..0x8b91_8000 : T2 stack
///   0x8b91_8000..0x8b91_C000 : T1 stack
///   0x8b91_C000..0x8b92_0000 : T0 stack
const SCRATCH_BASE: usize = 0x8b91_0000;
const WORK_DESC_ADDR: usize = 0x8b91_0200;

/// TURING_QDSP6SS_QDSP6_PLL physical base (64 KB window covers PLL +0x0000 and RCG +0x8020).
const Q6_PLL_BASE: usize = 0x3234_0000;

#[repr(C, align(64))]
struct WorkDesc {
    ready_mask: AtomicU32,
    epoch: AtomicU32,
    done: AtomicU32,
    op: u32,
    pa: u32,
    pb: u32,
    n_vecs: u32,
    out_va: u32,
    partials: [i32; 4],
}


#[repr(C)]
struct Telemetry {
    magic: u32,      // 0x00: "CDSP"
    version: u32,    // 0x04: firmware version (7 = render surface)
    htid: u32,       // 0x08: hardware thread ID
    rev: u32,        // 0x0c: Hexagon rev
    syscfg: u32,     // 0x10: syscfg after init
    cfgbase: u32,    // 0x14: cfgbase
    pcyc0_lo: u32,   // 0x18
    pcyc0_hi: u32,   // 0x1c
    heartbeat: u32,  // 0x20: increments continuously
    pcyc1_lo: u32,   // 0x24
    pcyc1_hi: u32,   // 0x28
    smp2p_done: u32, // 0x2c: 1 if SMP2P ready bit was pulsed
    // Synchronous command mailbox (0x30..0x54)
    cmd_seq: u32,    // 0x30: host increments after writing cmd_op & args
    ack_seq: u32,    // 0x34: DSP writes cmd_seq after finishing
    cmd_op: u32,     // 0x38
    cmd_arg0: u32,   // 0x3c
    cmd_arg1: u32,   // 0x40
    cmd_arg2: u32,   // 0x44
    cmd_res0: u32,   // 0x48
    cmd_res1: u32,   // 0x4c
    cmd_cycles: u32, // 0x50: pcycles spent on last command
    // Exception diagnostics + cfgbase[0x34]
    exc_ssr: u32,    // 0x54
    exc_elr: u32,    // 0x58
    exc_badva: u32,  // 0x5c
    cfg_hvx: u32,    // 0x60: memw_phys(0x34, cfgbase << 5)
    probe_recover: u32, // 0x64: if != 0, _exc_trap skips 1 instruction and returns via rte
    boot_cookie: u32,   // 0x68: zeroed on boot; host writes magic after HMX/PLL init
}

/// Execute one mailbox command (see CMD_* opcodes).
#[inline(never)]
unsafe fn exec_cmd(
    t: *mut Telemetry,
    cfgbase: u32,
    op: u32,
    a0: u32,
    a1: u32,
    a2: u32,
) -> (u32, u32) {
    unsafe {
        match op {
            28 => compute::submit(t, cfgbase, a0),
            29 => render::render(a0, a1, a2),
            CMD_NOP => (0, 0),
            CMD_PING => {
                let w = &*(WORK_DESC_ADDR as *const WorkDesc);
                (0x504F_4E47, (w.ready_mask.load(Ordering::Acquire) << 16) | (a0.wrapping_add(1) & 0xFFFF))
            }
            CMD_ADD_U32 => (a0.wrapping_add(a1), a0.wrapping_mul(a1)),
            CMD_DOT_I8 => (0xDEAD_0001, op),
            CMD_DOT_I8_HVX => (0xDEAD_0001, op),
            CMD_READ_CFGBASE => (0xDEAD_0001, op),
            CMD_PHYS_READ => {
                // Supports full 38-bit PA: a0 = pa_lo, a1 = pa_hi (0 for <4GB).
                let hi = (a0 >> 11) | (a1 << 21);
                let lo = a0 & 0x7FF;
                let mut val: u32 = 0xDEAD_BEEF;
                write_volatile(&raw mut (*t).exc_ssr, 0);
                write_volatile(&raw mut (*t).probe_recover, 1);
                syncht();
                asm!(
                    "{{ {out} = memw_phys({lo}, {hi}) }}",
                    lo = in(reg) lo,
                    hi = in(reg) hi,
                    out = inout(reg) val,
                    options(nostack, preserves_flags),
                );
                write_volatile(&raw mut (*t).probe_recover, 0);
                syncht();
                let exc = read_volatile(&raw const (*t).exc_ssr);
                if exc != 0 {
                    (0xDEAD_BEEF, exc)
                } else {
                    (val, a0)
                }
            }
            CMD_PHYS_WRITE => {
                // Map 4 KB uncached page at TLB slot 6 for physical address a0, write a1, unmap.
                let page = a0 & !0xFFF;
                let (hi, lo) = make_tlb_id(page, PAGE_4K, 0x6, CACHE_UNCACHED);
                tlbw(6, hi, lo);
                isync();
                write_volatile(&raw mut (*t).exc_ssr, 0);
                write_volatile(&raw mut (*t).probe_recover, 1);
                syncht();
                asm!(
                    "{{ memw({addr}+#0) = {val} }}",
                    addr = in(reg) a0,
                    val = in(reg) a1,
                    options(nostack, preserves_flags),
                );
                syncht();
                write_volatile(&raw mut (*t).probe_recover, 0);
                tlbw(6, 0, 0);
                isync();
                let exc = read_volatile(&raw const (*t).exc_ssr);
                (exc, a0)
            }
            CMD_HVX_ON => (0xDEAD_0001, op),
            CMD_TCM_BANK_ON | CMD_TCM_BANK_OFF => (0xDEAD_0001, op),
            CMD_HVX_PROBE | CMD_HVX_LLM => (0xDEAD_0001, op),
            CMD_HMX_PROBE => (0xDEAD_0001, op),
            CMD_RSC_READ => (0xDEAD_0001, op),
            CMD_DOT_I8_HVX_MT => (0xDEAD_0001, op),
            CMD_SET_Q6_PLL => {
                // Lucid OLE live-slew Q6 PLL frequency change (matches Linux
                // __alpha_pll_trion_set_rate with LUCID_5LPE_PLL_LATCH_INPUT=BIT(14),
                // ACK_LATCH=BIT(13), LOCK_DET=BIT(31)).
                // a0 == 0: read-only -> returns (PLL_L_VAL, PLL_MODE).
                // a0 in 0x17..=0x49 (441.6..1401.6 MHz, verified ceiling on TURBO_L1): slew PLL live.
                let base = map_phys_64k(Q6_PLL_BASE);
                let pll_mode = (base + 0x00) as *mut u32;
                let pll_l_val = (base + 0x10) as *mut u32;
                let pll_alpha = (base + 0x14) as *mut u32;
                if a0 == 0 {
                    let l = read_volatile(pll_l_val);
                    let m = read_volatile(pll_mode);
                    unmap_phys_page();
                    (l, m)
                } else if (0x17..=0x49).contains(&a0) {
                    let budget = 20_000_000u64;
                    let mut flags: u32 = 0;
                    // Slew in small steps (<= 8 L per latch) so the VCO never overshoots.
                    loop {
                        let lv = read_volatile(pll_l_val);
                        let cur = lv & 0xFF;
                        if cur == a0 {
                            break;
                        }
                        let next = if a0 > cur {
                            let d = a0 - cur;
                            cur + if d > 4 { 4 } else { d }
                        } else {
                            let d = cur - a0;
                            cur - if d > 4 { 4 } else { d }
                        };
                        write_volatile(pll_l_val, (lv & !0xFFFF) | next);
                        write_volatile(pll_alpha, 0);
                        let m0 = read_volatile(pll_mode);
                        write_volatile(pll_mode, m0 | (1 << 14));
                        let (_, t1) = poll_bits(pll_mode, 1 << 13, false, budget);
                        let m1 = read_volatile(pll_mode);
                        write_volatile(pll_mode, m1 & !(1 << 14));
                        let (_, t2) = poll_bits(pll_mode, 1 << 31, false, budget);
                        if t1 { flags |= 1; }
                        if t2 { flags |= 2; }
                        if flags != 0 {
                            break;
                        }
                    }
                    let l_after = read_volatile(pll_l_val);
                    let m_after = read_volatile(pll_mode);
                    unmap_phys_page();
                    (l_after, (m_after & 0xFFFF_FFF0) | flags)
                } else {
                    unmap_phys_page();
                    (0xDEAD_0016, a0)
                }
            }
            CMD_MEMCPY_HVX => (0xDEAD_0001, op),
            // Switch the uncached data window while all workers are idle.
            // Save the previous renderer before replacing its mapping.
            31 => {
                if a0 & 0x00ff_ffff != 0 || a1 > 13 {
                    return (0xdead_0001, 0);
                }
                if a2 == 1 { render::save(); }
                let (hi, lo) = make_tlb_pa(0x8c00_0000, a0, a1, PAGE_16M, 0x7, CACHE_NONE_SHARED);
                tlbw(3, hi, lo);
                isync();
                dma_tlb_sync();
                (0x8c00_0000, 0)
            }
            CMD_MAP_WINDOW => {
                // Map a 4 MB (bit31=0) or 16 MB (bit31=1) 38-bit physical RAM chunk into VA 0x4000_0000+.
                // a0 = pa_lo (aligned), a1 = pa_hi, a2 = slot (0..DYN_TLB_SLOTS-1 -> TLB slots 19..63) | (bit31 ? 16MB : 4MB).
                let is_16m = (a2 & 0x8000_0000) != 0;
                let slot = a2 & 0x3F;
                if slot >= DYN_TLB_SLOTS {
                    (0xDEAD_0018, slot)
                } else {
                    let (va, psz) = if is_16m {
                        (0x4000_0000u32 + (slot << 24), PAGE_16M)
                    } else {
                        (0x4000_0000u32 + (slot << 22), PAGE_4M)
                    };
                    let (hi, lo) = make_tlb_pa(va, a0, a1, psz, 0x7, CACHE_L1_L2_WB);
                    tlbw(DYN_TLB_BASE + slot, hi, lo);
                    isync();
                    // dmtlbsynch so User DMA sees the new JTLB slot
                    dma_tlb_sync();
                    (va, DYN_TLB_BASE + slot)
                }
            }
            CMD_DCACHE_INV => {
                // Safe global L2$ clean+invalidate (never calls dckill/dccleaninvidx while T1..T3
                // poll WorkDesc in WB L1D). If a1 > 0, also invalidate L1 D$ over [a0, a0 + a1).
                if a1 > 0 {
                    let mut p = a0 & !31u32;
                    let end = a0.wrapping_add(a1);
                    while p < end {
                        asm!(
                            "dcinva({a})",
                            a = in(reg) p,
                            options(nostack, preserves_flags),
                        );
                        p = p.wrapping_add(32);
                    }
                }
                asm!(
                    "syncht",
                    "l2gcleaninv",
                    "syncht",
                    options(nostack, preserves_flags),
                );
                (1, 0)
            }
            CMD_MATVEC_Q4_SUPER | CMD_MATVEC_Q8_SUPER | CMD_MATMUL_Q4_BATCH4 | CMD_INT8 => {
                // 4-thread parallel Q4_SUPER (21), Q8_SUPER (24), or Q4_BATCH4 prefill (25).
                let md = &*(MATVEC_DESC_ADDR as *const MatvecDesc);
                let w_va = read_volatile(&raw const md.w_va);
                let mut x_va = read_volatile(&raw const md.x_va);
                let y_va = read_volatile(&raw const md.y_va);
                let m = read_volatile(&raw const md.m);
                let k = read_volatile(&raw const md.k);
                let int8 = op == CMD_INT8;
                if int8 && (!(1..=32).contains(&a1) || k == 0 || k > 16384 || k % 128 != 0 || m < 16 || a0 != 0) {
                    return (0xdead_0001, op);
                }
                let shared = a2 == 4 && k == 512 && matches!(op, CMD_MATVEC_Q4_SUPER | CMD_MATMUL_Q4_BATCH4);
                let affine = ((a2 == 1 || a2 == 3) && !int8) || shared;
                let group16 = (a2 == 2 || a2 == 3) && !int8;
                let scales = if int8 { 0 } else { scale_bytes(k << group16 as u32) * (1 + affine as u32) };
                let work_k = k | (if affine { AFFINE } else { 0 })
                    | (if group16 { GROUP16 } else { 0 })
                    | (if shared { SHARED_PLANE } else { 0 });
                // Stage X into VTCM 0x3100_0000 so all 4 threads read X at 80 GB/s!
                // For CMD_MATMUL_Q4_BATCH4: a1 = n_groups (0 or 1 -> 4 tokens; up to 8 -> 32 tokens).
                // Q8 batches contain contiguous vector inputs and reuse each DMA tile.
                let q8_batch = op == CMD_MATVEC_Q8_SUPER && a0 == 0 && (2..=32).contains(&a1);
                let n_groups = if q8_batch || (op == CMD_MATMUL_Q4_BATCH4 && a1 > 1) { a1 } else { 1 };
                let group_rows = if q8_batch { 1 } else { 4 };
                let x_group_bytes: u32 = if int8 { k * a1 } else if op == CMD_MATMUL_Q4_BATCH4 {
                    4 * (k + scales)
                } else {
                    k + scales
                };
                if x_va != 0x3100_0000
                {
                    let x_bytes = n_groups * x_group_bytes;
                    let n_vecs = (x_bytes + 127) >> 7;
                    let src = x_va;
                    let dst = 0x3100_0000u32;
                    asm!(
                        "loop0(1f, {n})",
                        "1:",
                        "v0 = vmem({src}++#1)",
                        "{{ vmem({dst}++#1) = v0 }} :endloop0",
                        src = inout(reg) src => _,
                        dst = inout(reg) dst => _,
                        n = in(reg) n_vecs,
                        options(nostack),
                    );
                    x_va = 0x3100_0000;
                }
                // DMA double-buffered DDR -> VTCM streaming for Q4_SUPER / Q8_SUPER / Q4_BATCH4!
                // Uses VTCM 0x3110_0000 (buf 0) and 0x3120_0000 (buf 1) (1 MB each).
                // Pass a0 == 1 to force legacy l2fetch path for A/B comparison.
                let use_dma = a0 == 0
                    && (w_va & 0xFF00_0000) != 0x3100_0000
                    && m >= 16;
                if int8 && !use_dma { return (0xdead_0001, op); }
                if use_dma {
                    let row_stride: u32 = if int8 || op == CMD_MATVEC_Q8_SUPER {
                        k + scales
                    } else {
                        (k >> 1) + if shared { 128 } else { scales }
                    };
                    // Pick tile size ~256 KB (multiple of 8 rows, fits in 1 MB VTCM buffer)
                    let mut tile_rows = (262_144u32 / row_stride) & !7u32;
                    if tile_rows < 8 {
                        tile_rows = 8;
                    }
                    let max_rows = (1_048_576u32 / row_stride) & !7u32;
                    if tile_rows > max_rows && max_rows >= 8 {
                        tile_rows = max_rows;
                    }
                    let desc = 0x8b91_0300 as *mut UdmaDesc0;
                    let bufs: [u32; 2] = [0x3110_0000, 0x3120_0000];
                    let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
                    w.partials[2] = a1 as i32;
                    w.op = if int8 { 22 } else if op == CMD_MATVEC_Q4_SUPER {
                        3
                    } else if op == CMD_MATVEC_Q8_SUPER {
                        5
                    } else {
                        6
                    };
                    w.n_vecs = work_k;
                    w.partials[1] = m as i32; // y_stride for BATCH4

                    // Start DMA for tile 0 and wait for it to land in VTCM buf 0
                    let t0_rows = if m < tile_rows { m } else { tile_rows };
                    let t0_bytes = t0_rows * row_stride;
                    write_volatile(&raw mut (*desc).next, 0);
                    write_volatile(&raw mut (*desc).cfg, (t0_bytes & 0x00FF_FFFF) | (3 << 28));
                    write_volatile(&raw mut (*desc).src, w_va);
                    write_volatile(&raw mut (*desc).dst, bufs[0]);
                    asm!(
                        "dccleaninva({d})",
                        "syncht",
                        "{{ dmstart({d}) }}",
                        "{{ r0 = dmwait }}",
                        d = in(reg) desc,
                        out("r0") _,
                        options(nostack, preserves_flags),
                    );

                    let mut row_off: u32 = 0;
                    let mut cur: usize = 0;
                    while row_off < m {
                        let cur_rows = if m - row_off < tile_rows { m - row_off } else { tile_rows };
                        let next_off = row_off + cur_rows;
                        let has_next = next_off < m;
                        if has_next {
                            let next_rows = if m - next_off < tile_rows { m - next_off } else { tile_rows };
                            let next_bytes = next_rows * row_stride;
                            write_volatile(&raw mut (*desc).next, 0);
                            write_volatile(&raw mut (*desc).cfg, (next_bytes & 0x00FF_FFFF) | (3 << 28));
                            write_volatile(&raw mut (*desc).src, w_va.wrapping_add(next_off * row_stride));
                            write_volatile(&raw mut (*desc).dst, bufs[cur ^ 1]);
                            asm!(
                                "dccleaninva({d})",
                                "syncht",
                                "{{ dmstart({d}) }}",
                                d = in(reg) desc,
                                options(nostack, preserves_flags),
                            );
                        }
                        // Compute current tile from VTCM (across all n_groups for BATCH4!) while DMA streams next tile!
                        let cur_w = bufs[cur];
                        w.pa = cur_w;
                        w.partials[0] = cur_rows as i32;
                        let mut g: u32 = 0;
                        while g < n_groups {
                            let cur_x = x_va.wrapping_add(g * x_group_bytes);
                            let cur_y = y_va.wrapping_add((g * group_rows * m + row_off) * 4);
                            w.pb = cur_x;
                            w.out_va = cur_y;
                            w.done.store(0, Ordering::Release);
                            w.epoch.fetch_add(1, Ordering::Release);
                            if int8 {
                                compute::int8(w, 0);
                            } else if op == CMD_MATVEC_Q4_SUPER {
                                matvec_q4_super_slice(cur_w, cur_x, cur_y, 0, 4, cur_rows, work_k, SCRATCH_BASE as u32);
                            } else if op == CMD_MATVEC_Q8_SUPER {
                                matvec_q8_super_slice(cur_w, cur_x, cur_y, 0, 4, cur_rows, work_k, SCRATCH_BASE as u32);
                            } else {
                                matmul_q4_batch4_slice(cur_w, cur_x, cur_y, 0, 4, cur_rows, m, work_k, SCRATCH_BASE as u32);
                            }
                            while w.done.load(Ordering::Acquire) < 3 {
                                asm!("pause(#4)", options(nomem, nostack, preserves_flags));
                            }
                            g += 1;
                        }
                        if has_next {
                            asm!(
                                "{{ r0 = dmwait }}",
                                out("r0") _,
                                options(nostack, preserves_flags),
                            );
                        }
                        row_off = next_off;
                        cur ^= 1;
                    }
                    syncht();
                    (m, k)
                } else {
                let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
                w.op = if op == CMD_MATVEC_Q4_SUPER {
                    3
                } else if op == CMD_MATVEC_Q8_SUPER {
                    5
                } else {
                    6
                };
                w.pa = w_va;
                w.pb = x_va;
                w.out_va = y_va;
                w.n_vecs = work_k;
                w.partials[0] = m as i32;
                w.partials[1] = m as i32;
                w.done.store(0, Ordering::Release);
                w.epoch.fetch_add(1, Ordering::Release);
                if op == CMD_MATVEC_Q4_SUPER {
                    matvec_q4_super_slice(w_va, x_va, y_va, 0, 4, m, work_k, SCRATCH_BASE as u32);
                } else if op == CMD_MATVEC_Q8_SUPER {
                    matvec_q8_super_slice(w_va, x_va, y_va, 0, 4, m, work_k, SCRATCH_BASE as u32);
                } else {
                    matmul_q4_batch4_slice(w_va, x_va, y_va, 0, 4, m, m, work_k, SCRATCH_BASE as u32);
                }
                while w.done.load(Ordering::Acquire) < 3 {
                    asm!("pause(#4)", options(nomem, nostack, preserves_flags));
                }
                syncht();
                (m, k)
                }
            }
            CMD_BW_READ_MT => (0xDEAD_0001, op),
            CMD_DMA_BW => {
                // a0 == 0: 1T, 4 x 4 MB sequential (issue+wait) on T0's queue.
                // a0 == 1: 4T, every thread streams 4 x 1 MB through ITS OWN queue/descriptor.
                let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
                if a0 == 0 {
                    let desc = dma_desc(0);
                    let c0 = read_pcycle();
                    let mut r = 0u32;
                    while r < 4 {
                        dma_issue(desc, 0x8C00_0000 + r * 0x0040_0000, 0x0040_0000, 0x3100_0000);
                        dma_wait();
                        r += 1;
                    }
                    (read_pcycle().wrapping_sub(c0) as u32, 1)
                } else {
                    w.op = 8;
                    w.done.store(0, Ordering::Release);
                    syncht();
                    let c0 = read_pcycle();
                    w.epoch.fetch_add(1, Ordering::Release);
                    dma_bench_thread(0);
                    while w.done.load(Ordering::Acquire) < 3 {
                        asm!("pause(#4)", options(nomem, nostack, preserves_flags));
                    }
                    (read_pcycle().wrapping_sub(c0) as u32, 4)
                }
            }
            CMD_HMX_U8S8 => compute::hmx_u8s8(),
        CMD_HMX_Q4_INT8 => compute::hmx_q4_int8(a0, a1, a2),
        CMD_NPUSR_CONV => npusr::run_sr_cmd(),
        CMD_NPUMF_V21 => npusr::run_mf_cmd(),
        CMD_NN_OP => npusr::run_nn_cmd(),
        CMD_NN_GRAPH => npusr::run_nn_graph_cmd(a0),
        CMD_Q40_TILES => npusr::run_q40_tiles(a0, a1, a2),
        CMD_MOE => npusr::moe::run(a0, a1, a2),
        CMD_FSR_LITE => npusr::run_fsr_cmd(),
            CMD_MATMUL_Q4_HMX => {
                // HMX FP16 prefill and single-token Q4 decode.
                let md = &*(MATVEC_DESC_ADDR as *const MatvecDesc);
                let w_va = read_volatile(&raw const md.w_va);
                let x_va = read_volatile(&raw const md.x_va);
                let y_va = read_volatile(&raw const md.y_va);
                let m = read_volatile(&raw const md.m);
                let k = read_volatile(&raw const md.k);
                let mb = if a0 == 0 { 1u32 } else { a0 };
                let decode = (a1 == 1 || a1 == 2) && mb == 1;
                let pipeline = decode && a1 == 2;
                let nb = m >> 5;
                let kb = k >> 5;
                let tile_q4_bytes: u32 = kb * if a2 == 1 { 768 } else { 640 };
                let affine_flag = if a2 == 1 { AFFINE } else { 0 };

                let mut cur_ssr: u32;
                asm!("{} = ssr", out(reg) cur_ssr, options(nomem, nostack, preserves_flags));
                if (cur_ssr & 0x4400_0000) != 0x4400_0000 {
                    asm!("ssr = {v}", "isync", v = in(reg) 0xE400_0000u32, options(nostack, preserves_flags));
                }

                let bias_va  = 0x3100_0000u32;
                let w_bufs: [u32; 2] = [0x3100_0800, 0x3104_0800]; // 256 KB each
                // Stage up to 256 KiB below the expanded weights. Each row of
                // output tiles is contiguous in the host arena.
                let v_out_va = 0x3108_0800u32;
                if mb > 32 { return (0xDEAD_0001, op); }
                let tiles_per_row = if mb <= 8 { 16 } else if mb <= 16 { 8 } else { 4 };
                // Each DMA group fits one packed buffer and one expanded
                // bank. Dividing the output stripe avoids a mid-group flush.
                let mut group = tiles_per_row;
                while group > 1 && (group * tile_q4_bytes > 256 * 1024 ||
                                    group * kb * 2048 > 1024 * 1024) {
                    group >>= 1;
                }
                let v_wgt_va = 0x3110_0000u32; // 1 MB aligned (0x3110_0000..0x3120_0000)
                let v_act_va = 0x3140_0000u32; // 4 MB contiguous in upper VTCM TLB page!
                let desc     = 0x8b91_0300 as *mut UdmaDesc0;

                let mut bi: usize = 0;
                while bi < 64 {
                    write_volatile((bias_va as *mut u32).add(bi), if bi < 32 { 0x0000_3C00 } else { 0 });
                    bi += 1;
                }

                // Only the first pair of activation rows is live in decode.
                // Keep the remaining lanes local and deterministic.
                if decode {
                    asm!(
                        "v1 = vxor(v1,v1)",
                        "loop0(2f, {tiles})",
                        "2:",
                        "v0 = vmem({src}++#1)",
                        "vmem({dst}++#1) = v0",
                        "loop1(3f, #15)",
                        "3:",
                        "{{ vmem({dst}++#1) = v1 }}:endloop1",
                        "{{ nop }}:endloop0",
                        tiles = in(reg) kb,
                        src = inout(reg) x_va => _,
                        dst = inout(reg) v_act_va => _,
                        options(nostack),
                    );
                    syncht();
                } else {
                    let act_bytes = mb * kb * 2048;
                    write_volatile(&raw mut (*desc).next, 0);
                    write_volatile(&raw mut (*desc).cfg, (act_bytes & 0x00FF_FFFF) | (1 << 29));
                    write_volatile(&raw mut (*desc).src, x_va);
                    write_volatile(&raw mut (*desc).dst, v_act_va);
                    asm!(
                        "dccleaninva({d})",
                        "syncht",
                        "{{ dmstart({d}) }}",
                        "{{ r0 = dmwait }}",
                        d = in(reg) desc,
                        out("r0") _,
                        options(nostack, preserves_flags),
                    );
                }

                // Prefetch the first contiguous group of packed tiles.
                write_volatile(&raw mut (*desc).next, 0);
                write_volatile(&raw mut (*desc).cfg, (group.min(nb) * tile_q4_bytes) | (1 << 29));
                write_volatile(&raw mut (*desc).src, w_va);
                write_volatile(&raw mut (*desc).dst, w_bufs[0]);
                asm!(
                    "dccleaninva({d})",
                    "syncht",
                    "{{ dmstart({d}) }}",
                    "{{ r0 = dmwait }}",
                    d = in(reg) desc,
                    out("r0") _,
                    options(nostack, preserves_flags),
                );

                let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
                w.op = 7;
                w.pb = v_wgt_va;

                let mut ni: u32 = 0;
                let mut cur: usize = 0;
                let mut cyc_dq: u64 = 0;
                let mut cyc_dw: u64 = 0;
                let mut cyc_mx: u64 = 0;
                let mut cyc_yc: u64 = 0;
                while ni < nb {
                    let rows = group.min(nb - ni);
                    let next = ni + rows;
                    let has_next = next < nb;
                    let bank = if pipeline { v_wgt_va + (cur as u32) * 0x100000 } else { v_wgt_va };
                    // Prime the two expanded banks once. The serial path
                    // performs this step every group and always uses bank 0.
                    if !pipeline || ni == 0 {
                        if has_next {
                            write_volatile(&raw mut (*desc).next, 0);
                            write_volatile(&raw mut (*desc).cfg, (group.min(nb - next) * tile_q4_bytes) | (1 << 29));
                            write_volatile(&raw mut (*desc).src, w_va.wrapping_add(next * tile_q4_bytes));
                            write_volatile(&raw mut (*desc).dst, w_bufs[cur ^ 1]);
                            asm!(
                                "dccleaninva({d})",
                                "syncht",
                                "{{ dmstart({d}) }}",
                                d = in(reg) desc,
                                options(nostack, preserves_flags),
                            );
                        }

                        // The dequantizer operates on a flat stream of 32x32
                        // tiles. One worker dispatch covers all rows in the group.
                        let work_k = (rows * k) | affine_flag;
                        w.n_vecs = work_k;
                        let p0 = read_pcycle();
                        w.pa = w_bufs[cur];
                        w.done.store(0, Ordering::Release);
                        w.epoch.fetch_add(1, Ordering::Release);
                        dequant_q4_hmx_tiles(w_bufs[cur], v_wgt_va, 0, work_k, SCRATCH_BASE as u32);
                        while w.done.load(Ordering::Acquire) < 3 {
                            asm!("pause(#4)", options(nomem, nostack, preserves_flags));
                        }
                        syncht();
                        let p1 = read_pcycle();
                        cyc_dq += p1.wrapping_sub(p0);

                        // Drain DMA prefetch before HMX accesses VTCM
                        if has_next {
                            asm!(
                                "{{ r0 = dmwait }}",
                                out("r0") _,
                                options(nostack, preserves_flags),
                            );
                        }
                        cyc_dw += read_pcycle().wrapping_sub(p1);
                    }
                    let overlap = pipeline && has_next;
                    let following = group.min(nb - next);
                    if overlap {
                        // Packed input in cur is dead. Refill it two groups
                        // ahead while the helpers expand cur^1 for HMX.
                        if next + following < nb {
                            let after = next + following;
                            dma_issue(desc, w_va + after * tile_q4_bytes,
                                group.min(nb - after) * tile_q4_bytes, w_bufs[cur]);
                        }
                        w.pb = v_wgt_va + ((cur ^ 1) as u32) * 0x100000;
                        w.pa = w_bufs[cur ^ 1];
                        w.n_vecs = following * k | affine_flag;
                        w.done.store(0, Ordering::Release);
                        w.epoch.fetch_add(1, Ordering::Release);
                    }
                    let p2 = read_pcycle();


                    for tile in 0..rows {
                        let tile_va = bank + tile * kb * 2048;
                        let mut mi: u32 = 0;
                        while mi < mb {
                            let a_row = v_act_va.wrapping_add(mi * kb * 2048);
                            let o_tile = v_out_va + (mi * tiles_per_row + (ni + tile) % tiles_per_row) * 2048;
                            asm!(".word 0xa6e0c013", options(nostack)); // mxclracc.hf
                            let mut ki: u32 = 0;
                            while ki < kb {
                                let chunk = if kb - ki > 32 { 32 } else { kb - ki };
                                // Both streams use the same inclusive 16-bit byte range.
                                let range = (chunk << 11) - 1;
                                asm!(
                                    ".word 0x920041e2", // activation.hf = mxmem(r0, r1):deep
                                    ".word 0x9202e3ef", // weight.hf = mxmem(r2, r3)
                                    in("r0") a_row.wrapping_add(ki * 2048),
                                    in("r1") range,
                                    in("r2") tile_va.wrapping_add(ki * 2048),
                                    in("r3") range,
                                    options(nostack),
                                );
                                ki += chunk;
                            }
                            asm!(
                                ".word 0x9202c3fe", // bias = mxmem2(r2)
                                "r3 = #2",
                                ".word 0xa6e3da10", // cvt.hf = acc(r3)
                                ".word 0xa6e0c118", // mxmem(r0, r1) = cvt
                                in("r0") o_tile,
                                in("r1") 0u32,
                                in("r2") bias_va,
                                out("r3") _,
                                options(nostack),
                            );
                            mi += 1;
                        }
                    }
                    if overlap {
                        let begin = read_pcycle();
                        dequant_q4_hmx_tiles(w.pa, w.pb, 0, w.n_vecs, SCRATCH_BASE as u32);
                        while w.done.load(Ordering::Acquire) < 3 {
                            asm!("pause(#4)", options(nomem, nostack, preserves_flags));
                        }
                        let end = read_pcycle();
                        cyc_dq += end.wrapping_sub(begin);
                        if next + following < nb { dma_wait(); }
                        cyc_dw += read_pcycle().wrapping_sub(end);
                        cyc_mx += begin.wrapping_sub(p2);
                    }
                    // HMX writes disjoint tiles in issue order. Wait before
                    // HVX consumes the stripe or rewrites the weight bank.
                    syncht();
                    if !overlap { cyc_mx += read_pcycle().wrapping_sub(p2); }
                    ni = next;
                    let count = (ni - 1) % tiles_per_row + 1;
                    if count == tiles_per_row || ni == nb {
                        let start = read_pcycle();
                        let first = ni - count;
                        // Read HMX output through HVX. Direct DMA can observe
                        // the previous tile even after syncht on wide products.
                        for row in 0..mb {
                            let src = v_out_va + row * tiles_per_row * 2048;
                            let dst = y_va.wrapping_add((row * nb + first) * if decode { 128 } else { 2048 });
                            asm!(
                                "loop0(2f, {n})",
                                "2:",
                                "v0 = vmem({s}+#0)",
                                "{s} = add({s},{step})",
                                "{{ vmem({d}++#1) = v0 }}:endloop0",
                                step = in(reg) if decode { 2048u32 } else { 128 },
                                n = in(reg) if decode { count } else { count * 16 },
                                s = inout(reg) src => _,
                                d = inout(reg) dst => _,
                                options(nostack),
                            );
                        }
                        cyc_yc += read_pcycle().wrapping_sub(start);
                    }

                    cur ^= 1;
                }
                syncht();
                let dq_k = ((cyc_dq >> 10) as u32) & 0xFFFF;
                let dw_k = ((cyc_dw >> 10) as u32) & 0xFFFF;
                let mx_k = ((cyc_mx >> 10) as u32) & 0xFFFF;
                let yc_k = ((cyc_yc >> 10) as u32) & 0xFFFF;
                (dq_k | (dw_k << 16), mx_k | (yc_k << 16))
            }
            _ => (0xDEAD_0001, op),
        }
    }
}

#[unsafe(naked)]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub unsafe extern "C" fn _start() -> ! {
    // Hexagon EVB (256-byte aligned) has 16 four-byte vector slots at 0x00..0x3c:
    //   0x00 Reset, 0x04 NMI, 0x08 Error, 0x0c Rsvd, 0x10 TLB Miss X, 0x14 Rsvd,
    //   0x18 TLB Miss RW, 0x1c Rsvd, 0x20 Trap0, 0x24 Trap1, ...
    naked_asm!(
        "jump 2f",          // 0x00: Reset
        "jump _exc_trap",   // 0x04: NMI
        "jump _exc_trap",   // 0x08: Error (coprocessor/priv/align/etc.)
        "jump _exc_trap",   // 0x0c
        "jump _exc_trap",   // 0x10: TLB Miss X
        "jump _exc_trap",   // 0x14
        "jump _exc_trap",   // 0x18: TLB Miss RW
        "jump _exc_trap",   // 0x1c
        "jump _exc_trap",   // 0x20: Trap0
        "jump _exc_trap",   // 0x24: Trap1
        "2:",
        "r0 = htid",
        "r1 = asl(r0, #14)",
        "r29 = ##{stack}",
        "r29 = sub(r29, r1)",
        "r30 = #0",
        "r2 = ##0x8b900000",
        "evb = r2",
        "p0 = cmp.eq(r0, #0)",
        "if (!p0) jump {worker}",
        "r1 = ##0x8b900000",
        "jump {main}",
        stack = const STACK_TOP,
        main = sym rust_main,
        worker = sym worker_main,
    );
}

#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _exc_trap() -> ! {
    naked_asm!(
        "sgp0 = r10",
        "r10 = ##0x8b904000",
        "memw(r10 + #0x70) = r11",
        "r11 = p0",
        "memw(r10 + #0x74) = r11",
        "r11 = htid",
        "memw(r10 + #0x78) = r11",
        "r11 = ssr",
        "memw(r10 + #0x54) = r11",
        "r11 = elr",
        "memw(r10 + #0x58) = r11",
        "r11 = badva0",
        "memw(r10 + #0x5c) = r11",
        "syncht",
        "r11 = memw(r10 + #0x64)",
        "p0 = cmp.eq(r11, #0)",
        "if (p0) jump 3f",
        "r11 = #0",
        "memw(r10 + #0x64) = r11",
        "r11 = elr",
        "r11 = add(r11, #4)",
        "elr = r11",
        "r11 = memw(r10 + #0x74)",
        "p0 = r11",
        "r11 = memw(r10 + #0x70)",
        "r10 = sgp0",
        "rte",
        "3:",
        "jump 3b",
    );
}

#[unsafe(no_mangle)]
extern "C" fn worker_main(htid: u32) -> ! {
    unsafe {
        // Assign dedicated 128-byte HVX context: XA = 4 + htid (T1=5, T2=6, T3=7).
        let ssr: u32 = 0x8000_0000 | ((4 + (htid & 3)) << 27);
        asm!(
            "ssr = {v}",
            "isync",
            v = in(reg) ssr,
            options(nostack, preserves_flags),
        );
        let mut ccr: u32;
        asm!("{} = ccr", out(reg) ccr, options(nomem, nostack, preserves_flags));
        ccr |= (1 << 16) | (1 << 17) | (1 << 20);
        asm!(
            "ccr = {v}",
            "isync",
            v = in(reg) ccr,
            options(nostack, preserves_flags),
        );

        let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        // Each thread gets 256 bytes of scratch: 0x8b91_0400 + htid*256?
        // Wait: 0x8b91_0000..0x8b91_03FF is 1024 bytes, WorkDesc is at 0x8b91_0200!
        // Put matvec scratch at 0x8b91_0400 + htid * 256 (0x8b91_0400..0x8b91_07FF, safely below T3 stack top 0x8b91_4000!).
        let scratch = (SCRATCH_BASE as u32) + 0x400 + (htid << 8);
        w.ready_mask.fetch_or(1 << htid, Ordering::Release);

        let mut last_gen = w.epoch.load(Ordering::Acquire);
        loop {
            if npusr::poll_worker(htid) {
                continue;
            }
            let g = w.epoch.load(Ordering::Acquire);
            if g != last_gen {
                last_gen = g;
                if w.op == 3 || w.op == 5 || w.op == 6 {
                    let m = w.partials[0] as u32;
                    if w.op == 3 {
                        matvec_q4_super_slice(w.pa, w.pb, w.out_va, htid, 4, m, w.n_vecs, scratch);
                    } else if w.op == 5 {
                        matvec_q8_super_slice(w.pa, w.pb, w.out_va, htid, 4, m, w.n_vecs, scratch);
                    } else {
                        let y_stride = w.partials[1] as u32;
                        matmul_q4_batch4_slice(w.pa, w.pb, w.out_va, htid, 4, m, y_stride, w.n_vecs, scratch);
                    }
                } else if w.op == 7 {
                    dequant_q4_hmx_tiles(w.pa, w.pb, htid, w.n_vecs, scratch);
                } else if w.op == 22 {
                    compute::int8(w, htid);
                } else if w.op == 23 {
                    compute::hvx_q4_int8_slice(w.pa, w.pb, w.out_va, htid, w.partials[0] as u32, w.n_vecs);
                } else if w.op == 24 {
                    compute::hvx_q4_int8_g16_slice(w.pa, w.pb, w.out_va, htid, w.partials[0] as u32, w.n_vecs);
                } else if w.op == 25 {
                    compute::hvx_q4_int8_n2_slice(w.pa, w.pb, w.out_va, w.partials[1] as u32, htid, w.partials[0] as u32, w.n_vecs);
                } else if w.op == 26 {
                    compute::hvx_q6_u8_slice(w.pa, w.pb, w.out_va, htid, w.partials[0] as u32, w.n_vecs);
                } else if w.op == 27 {
                    compute::unpack_q4i8_hmx_slice(w.pa, w.pb, w.out_va, htid, 4, w.n_vecs);
                } else if w.op == 28 {
                    compute::unpack_q4i8_hmx_slice(w.pa, w.pb, w.out_va, htid - 1, 3, w.n_vecs);
                } else if w.op == 29 {
                    compute::gather_hmx_q4_int8_slice(
                        w.pa, w.pb, w.out_va, htid, w.n_vecs, w.partials[0] as u32,
                    );
                } else if w.op == 30 {
                    compute::hvx_q4_int8_g16_n2_slice(
                        w.pa, w.pb, w.out_va, w.partials[1] as u32, htid, w.partials[0] as u32, w.n_vecs,
                    );
                } else if (9..=21).contains(&w.op) {
                    render::stage(htid, w.op, w.pa, w.pb, w.out_va);
                    syncht();
                } else if w.op == 8 {
                    dma_bench_thread(htid);
                } else if w.op == 31 {
                    syncht();
                    npusr::fsr_worker(htid);
                }
                w.done.fetch_add(1, Ordering::Release);
            } else {
                asm!("pause(#255)", options(nomem, nostack, preserves_flags));
            }
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn rust_main() -> ! {
    unsafe {
        let htid: u32;
        let rev: u32;
        let cfgbase: u32;

        asm!(
            "{htid} = htid",
            "{rev} = rev",
            "{cfgbase} = cfgbase",
            htid = out(reg) htid,
            rev = out(reg) rev,
            cfgbase = out(reg) cfgbase,
            options(nomem, nostack, preserves_flags),
        );

        let syscfg = init_mmu_and_caches();

        // Initialize shared multi-thread WorkDesc and spawn HW threads 1..3 (4x HVX total).
        let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        npusr::ocdsp_worker_ctl_init();
        w.ready_mask.store(1, Ordering::Release);
        w.epoch.store(0, Ordering::Release);
        w.done.store(0, Ordering::Release);
        w.op = 0;
        w.pa = 0;
        w.pb = 0;
        w.n_vecs = 0;
        w.out_va = 0;
        w.partials = [0; 4];
        syncht();
        let tmask: u32 = 0x0E; // HW threads 1, 2, 3
        asm!(
            "start({m})",
            m = in(reg) tmask,
            options(nostack, preserves_flags),
        );
        // Wait briefly for T1..T3 to signal ready (bounded so single-thread sim doesn't hang).
        let tw = read_pcycle();
        while w.ready_mask.load(Ordering::Acquire) != 0x0F
            && read_pcycle().wrapping_sub(tw) < 2_000_000
        {
            asm!("pause(#8)", options(nomem, nostack, preserves_flags));
        }

        let t = TELEM_ADDR as *mut Telemetry;
        write_volatile(&raw mut (*t).magic, MAGIC_CDSP);
        write_volatile(&raw mut (*t).version, 28);
        write_volatile(&raw mut (*t).htid, htid);
        write_volatile(&raw mut (*t).rev, rev);
        write_volatile(&raw mut (*t).syscfg, syscfg);
        write_volatile(&raw mut (*t).cfgbase, cfgbase);
        let cfg_hvx: u32;
        asm!(
            "r3 = asl({cb}, #5)",
            "r2 = #0x34",
            "{out} = memw_phys(r2, r3)",
            cb = in(reg) cfgbase,
            out = out(reg) cfg_hvx,
            out("r2") _,
            out("r3") _,
            options(nomem, nostack, preserves_flags),
        );
        write_volatile(&raw mut (*t).cfg_hvx, cfg_hvx);
        write_volatile(&raw mut (*t).exc_ssr, 0);
        write_volatile(&raw mut (*t).exc_elr, 0);
        write_volatile(&raw mut (*t).exc_badva, 0);
        write_volatile(&raw mut (*t).probe_recover, 0);
        write_volatile(&raw mut (*t).boot_cookie, 0);
        npusr::zero_bss();

        let p0 = read_pcycle();
        write_volatile(&raw mut (*t).pcyc0_lo, p0 as u32);
        write_volatile(&raw mut (*t).pcyc0_hi, (p0 >> 32) as u32);
        write_volatile(&raw mut (*t).cmd_seq, 0);
        write_volatile(&raw mut (*t).ack_seq, 0);
        syncht();

        // Signal SMP2P ready (bit 1) ONLY — omit handover (bit 2) so Linux keeps
        // CDSP proxy clocks enabled until our firmware votes its own RPMh clocks.
        // First clear to 0 + poke IPCC so Linux qcom_smp2p sees a clean 0 -> 1 rising edge
        // even if a previous boot left bit 1 set.
        write_volatile(SMP2P_MASTER_KERNEL_VAL as *mut u32, 0x0000_0000);
        syncht();
        write_volatile(IPCC_CDSP_MPROC_SEND as *mut u32, IPCC_SEND_APSS_SMP2P);
        syncht();
        let t_wait = read_pcycle();
        while read_pcycle().wrapping_sub(t_wait) < 200_000 {}
        write_volatile(SMP2P_MASTER_KERNEL_VAL as *mut u32, 0x0000_0002);
        syncht();
        write_volatile(IPCC_CDSP_MPROC_SEND as *mut u32, IPCC_SEND_APSS_SMP2P);
        syncht();
        write_volatile(&raw mut (*t).smp2p_done, 1);
        syncht();

        let mut beat: u32 = 0;
        let mut last_seq: u32 = 0;

        // Optional build feature (cargo build --features selftest): exercise the
        // interesting commands once at boot, without a host. Results land in the
        // normal mailbox fields and are visible in a hexagon-sim --memtrace run.
        #[cfg(feature = "selftest")]
        {
            const BUDGET: u32 = 0x0010_0000; // 1M pcycle poll budget per command
            let tests: [(u32, u32, u32, u32); 5] = [
                (CMD_PING, 0x11, 0, 0),
                (CMD_HVX_ON, 1, BUDGET, 0),                      // write-request + poll
                (CMD_TCM_BANK_ON, 0x3, BUDGET, 0),               // banks 0..1 enable
                (CMD_TCM_BANK_OFF, 0x3, BUDGET, 0),              // banks 0..1 disable
                (CMD_DOT_I8_HVX, 0x3100_0000, 0x3100_0080, 128), // HVX smoke test (VTCM)
            ];
            for (op, a0, a1, a2) in tests {
                let c0 = read_pcycle();
                let (r0, r1) = unsafe { exec_cmd(t, cfgbase, op, a0, a1, a2) };
                let c1 = read_pcycle();
                write_volatile(&raw mut (*t).cmd_op, op);
                write_volatile(&raw mut (*t).cmd_arg0, a0);
                write_volatile(&raw mut (*t).cmd_arg1, a1);
                write_volatile(&raw mut (*t).cmd_arg2, a2);
                write_volatile(&raw mut (*t).cmd_res0, r0);
                write_volatile(&raw mut (*t).cmd_res1, r1);
                write_volatile(&raw mut (*t).cmd_cycles, c1.wrapping_sub(c0) as u32);
                last_seq = last_seq.wrapping_add(1);
                write_volatile(&raw mut (*t).cmd_seq, last_seq);
                write_volatile(&raw mut (*t).ack_seq, last_seq);
                syncht();
            }
        }

        // Optional build feature (cargo build --features matvec_bench): single-thread
        // synthetic matvec micro-benchmark for hexagon-sim (works on HW too, but is
        // pointless there). Same fill pattern as tools/bench-shapes.c: q bytes 0x99,
        // f32 scales 1.0, activations 1 -> y[row] ~= k. Records land at TELEM+0x100.
        #[cfg(feature = "matvec_bench")]
        {
            const X_VA: u32 = 0x3100_0000;
            const Y_VA: u32 = 0x3100_2000;
            const W_VA: u32 = 0x3130_0000;
            let k: u32 = 2048;
            let row_q = (k >> 1) as usize; // 1024
            let row_d = (k >> 3) as usize; // 256
            let row_stride = row_q + row_d; // 1280
            let m_max: u32 = 2048;
            let results = (TELEM_ADDR + 0x100) as *mut u32;
            let mut ri: usize = 0;
            let mut rec = |v: u32| unsafe {
                write_volatile(results.add(ri), v);
                ri += 1;
            };
            unsafe {
                // vectorized fill: n_vecs stores of 128B of splat(val)
                let vfill = |mut dst: u32, n_vecs: u32, val: u32| {
                    asm!(
                        "v0 = vsplat({v})",
                        "loop0(1f, {n})",
                        "1:",
                        "{{ vmem({d}++#1) = v0 }}:endloop0",
                        v = in(reg) val,
                        n = in(reg) n_vecs,
                        d = inout(reg) dst => _,
                        options(nostack, preserves_flags),
                    );
                };
                // X: k bytes of 0x01 + row_d bytes of 1.0f
                vfill(X_VA, k >> 7, 0x0101_0101);
                vfill(X_VA + k, (row_d >> 7) as u32, 0x3f80_0000);
                // W: whole q plane 0x99, then per-row d = 1.0f
                vfill(W_VA, (m_max as usize * row_q / 128) as u32, 0x9999_9999);
                for r in 0..m_max as usize {
                    vfill(W_VA + (r * row_stride + row_q) as u32, (row_d >> 7) as u32, 0x3f80_0000);
                }
                // Y poison
                vfill(Y_VA, (m_max as usize * 4 / 128) as u32, 0xdead_beef);
                for &m in &[512u32, 2048] {
                    for iter in 0..2 {
                        let _ = iter;
                        let c0 = read_pcycle();
                        matvec_q4_super_slice(W_VA, X_VA, Y_VA, 0, 1, m, k, SCRATCH_BASE as u32);
                        let c1 = read_pcycle();
                        let d = c1.wrapping_sub(c0);
                        rec(m);
                        rec(k);
                        rec(d as u32);
                        rec((d >> 32) as u32);
                        rec(read_volatile(Y_VA as *const u32));
                        // uniform data: every row must equal y[0] (2048.000488f = 0x45000002)
                        let y0 = read_volatile(Y_VA as *const u32);
                        let mut bad: u32 = 0;
                        let mut first_bad: u32 = 0xffff_ffff;
                        for r in 0..m as usize {
                            let v = read_volatile((Y_VA as usize + r * 4) as *const u32);
                            if v != y0 {
                                bad += 1;
                                if first_bad == 0xffff_ffff { first_bad = r as u32; }
                            }
                        }
                        rec(bad);
                        rec(first_bad);
                    }
                }
            }
            rec(0x600D_600D);
        }

        let mut idle_spins: u32 = 0;
        loop {
            let seq = read_volatile(&raw const (*t).cmd_seq);
            if seq != last_seq {
                idle_spins = 0;
                let c0 = read_pcycle();
                let op = read_volatile(&raw const (*t).cmd_op);
                let a0 = read_volatile(&raw const (*t).cmd_arg0);
                let a1 = read_volatile(&raw const (*t).cmd_arg1);
                let a2 = read_volatile(&raw const (*t).cmd_arg2);
                let (r0, r1) = exec_cmd(t, cfgbase, op, a0, a1, a2);
                let c1 = read_pcycle();
                write_volatile(&raw mut (*t).cmd_res0, r0);
                write_volatile(&raw mut (*t).cmd_res1, r1);
                write_volatile(&raw mut (*t).cmd_cycles, c1.wrapping_sub(c0) as u32);
                syncht();
                write_volatile(&raw mut (*t).ack_seq, seq);
                syncht();
                last_seq = seq;
            } else {
                idle_spins = idle_spins.saturating_add(1);
                if idle_spins > 4096 {
                    asm!("pause(#255)", options(nomem, nostack, preserves_flags));
                    if (idle_spins & 0x3f) == 0 {
                        beat = beat.wrapping_add(1);
                        write_volatile(&raw mut (*t).heartbeat, beat);
                        let p1 = read_pcycle();
                        write_volatile(&raw mut (*t).pcyc1_lo, p1 as u32);
                        write_volatile(&raw mut (*t).pcyc1_hi, (p1 >> 32) as u32);
                    }
                } else {
                    asm!("pause(#16)", options(nomem, nostack, preserves_flags));
                }
            }
        }
    }
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {
        unsafe { asm!("nop", options(nomem, nostack)) };
    }
}
