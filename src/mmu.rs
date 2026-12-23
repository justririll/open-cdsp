//! Hexagon V73 MMU, TLB, cache, cycle counter, and bus-clock boot initialization.

use super::*;

/// TLB page size shift (matches Hexagon V73 tlb.h PageShift).
pub(super) const PAGE_4K: u32 = 0;
pub(super) const PAGE_16K: u32 = 1;
pub(super) const PAGE_64K: u32 = 2;
pub(super) const PAGE_4M: u32 = 5;
pub(super) const PAGE_16M: u32 = 6;

/// First JTLB slot available for dynamic 16 MB mappings (static pages use 0..18).
pub(super) const DYN_TLB_BASE: u32 = 19;
/// Number of dynamic 16 MB JTLB slots (slots 19..63).
pub(super) const DYN_TLB_SLOTS: u32 = 45;

/// TLB cacheability attributes.
pub(super) const CACHE_UNCACHED: u32 = 4;    // Device (MMIO/mailbox)
pub(super) const CACHE_NONE_SHARED: u32 = 6; // Normal uncached (VTCM / DMA-safe)
pub(super) const CACHE_L1_L2_WB: u32 = 7;

#[inline(always)]
pub(super) unsafe fn syncht() {
    unsafe { asm!("syncht", options(nostack, preserves_flags)) };
}

#[inline(always)]
pub(super) unsafe fn isync() {
    unsafe { asm!("isync", options(nostack, preserves_flags)) };
}

#[inline(always)]
pub(super) unsafe fn read_pcycle() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "r1:0 = s31:30",
            out("r0") lo,
            out("r1") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline(always)]
pub(super) unsafe fn tlbw(idx: u32, hi: u32, lo: u32) {
    unsafe {
        asm!(
            "tlbw(r1:0, {idx})",
            in("r0") lo,
            in("r1") hi,
            idx = in(reg) idx,
            options(nostack, preserves_flags),
        );
    }
}

/// Build an identity-mapped global Hexagon V73 TLB entry (VA == PA).
#[inline(always)]
pub(super) const fn make_tlb_id(addr: u32, size_shift: u32, xwru: u32, cache: u32) -> (u32, u32) {
    let vpn = addr >> 12;
    let hi = 0xC000_0000 | vpn; // V=1, G=1, ASID=0
    let size_bit = 1u32 << size_shift;
    let clear_mask = size_bit - 1;
    let ppn_field = ((vpn << 1) & !clear_mask) | size_bit;
    let lo = ((xwru & 0xF) << 28) | ((cache & 0xF) << 24) | (ppn_field & 0x00FF_FFFF);
    (hi, lo)
}

/// Build a global Hexagon V73 TLB entry mapping `va` to a 38-bit physical address `(pa_lo, pa_hi)`.
#[inline(always)]
pub(super) const fn make_tlb_pa(
    va: u32,
    pa_lo: u32,
    pa_hi: u32,
    size_shift: u32,
    xwru: u32,
    cache: u32,
) -> (u32, u32) {
    let vpn = va >> 12;
    let ppn = (pa_lo >> 12) | ((pa_hi & 0x3F) << 20); // 26-bit PPN = PA[37:12]
    let pa35 = (ppn >> 23) & 1;
    let pa37_36 = (ppn >> 24) & 3;
    let hi = 0xC000_0000 | (pa35 << 29) | (pa37_36 << 27) | vpn;
    let size_bit = 1u32 << size_shift;
    let clear_mask = size_bit - 1;
    let ppn_field = ((ppn << 1) & !clear_mask) | size_bit;
    let lo = ((xwru & 0xF) << 28) | ((cache & 0xF) << 24) | (ppn_field & 0x00FF_FFFF);
    (hi, lo)
}

/// Map a 4 KB uncached page at TLB slot 6 (identity) and return its VA base.
#[inline(always)]
pub(super) unsafe fn map_phys_page(pa: usize) -> usize {
    let page = (pa & !0xFFF) as u32;
    let (hi, lo) = make_tlb_id(page, PAGE_4K, 0x6, CACHE_UNCACHED);
    unsafe {
        tlbw(6, hi, lo);
        isync();
    }
    page as usize
}

/// Map a 64 KB uncached page at TLB slot 6 (identity) and return its VA base.
#[inline(always)]
pub(super) unsafe fn map_phys_64k(pa: usize) -> usize {
    let page = (pa & !0xFFFF) as u32;
    let (hi, lo) = make_tlb_id(page, PAGE_64K, 0x6, CACHE_UNCACHED);
    unsafe {
        tlbw(6, hi, lo);
        isync();
    }
    page as usize
}

/// Unmap TLB slot 6.
#[inline(always)]
pub(super) unsafe fn unmap_phys_page() {
    unsafe {
        tlbw(6, 0, 0);
        isync();
    }
}

/// Poll a register until all bits of `mask` are set (or clear if `until_clear`),
/// with a pcycle budget. Returns (final_value, timed_out).
pub(super) unsafe fn poll_bits(addr: *mut u32, mask: u32, until_clear: bool, budget: u64) -> (u32, bool) {
    let t0 = unsafe { read_pcycle() };
    loop {
        let v = unsafe { read_volatile(addr) };
        let done = if until_clear { v & mask == 0 } else { v & mask == mask };
        if done {
            return (v, false);
        }
        if unsafe { read_pcycle() }.wrapping_sub(t0) > budget {
            return (v, true);
        }
    }
}

/// Initialize L1 I/D caches, L2 write-back cache, identity-mapped TLB, external bus ref clock, and DMA.
#[inline(never)]
pub(super) unsafe fn init_mmu_and_caches() -> u32 {
    unsafe {
        // 1. Invalidate L1 I$, L1 D$, and L2$ before enabling.
        asm!(
            "dckill",
            "isync",
            "ickill",
            "isync",
            "l2kill",
            "syncht",
            options(nostack, preserves_flags),
        );

        // 2. Clear all 64 TLB entries.
        let mut idx: u32 = 0;
        while idx < 64 {
            tlbw(idx, 0, 0);
            idx += 1;
        }
        isync();

        // 3. Install non-overlapping identity-mapped TLB entries:
        //    [0] 0x8b90_0000 (16 KB)  : .text (R+X, L1+L2 WB cached)
        //    [1] 0x8b90_4000 (16 KB)  : telemetry & mailbox (R+W, uncached)
        //    [2] 0x8b91_0000 (64 KB)  : stack & scratch (R+W, L1+L2 WB cached)
        //    [3] 0x8c00_0000 (16 MB)  : bulk tensor/data arena (R+W, uncached normal)
        //    [4] 0xfff8_0000 (64 KB)  : SMEM SMP2P window (R+W, uncached)
        //    [5] 0x0040_6000 (4 KB)   : CDSP IPCC doorbell (R+W, uncached)
        //    [6] reserved for dynamic 4 KB / 64 KB uncached MMIO window
        //    [7] 0x3100_0000 (4 MB)   : VTCM lower half (R+W, uncached)
        //    [8] 0x3140_0000 (4 MB)   : VTCM upper half (R+W, uncached)
        //    [9] 0x8b90_8000 (16 KB)  : .kernels (R+X, L1+L2 WB cached)
        //    [12..15] 256 KB .npusr, [16..17] 128 KB .npusr_data, [18] 64 KB .fsr
        let entries: [(u32, u32); 6] = [
            make_tlb_id(0x8b90_0000, PAGE_16K, 0xE, CACHE_L1_L2_WB),
            make_tlb_id(0x8b90_4000, PAGE_16K, 0x6, CACHE_UNCACHED),
            make_tlb_id(0x8b91_0000, PAGE_64K, 0x7, CACHE_L1_L2_WB),
            make_tlb_id(0x8c00_0000, PAGE_16M, 0x7, CACHE_NONE_SHARED),
            make_tlb_id(0xfff8_0000, PAGE_64K, 0x6, CACHE_UNCACHED),
            make_tlb_id(0x0040_6000, PAGE_4K, 0x6, CACHE_UNCACHED),
        ];
        let mut i: u32 = 0;
        while (i as usize) < entries.len() {
            let (hi, lo) = entries[i as usize];
            tlbw(i, hi, lo);
            i += 1;
        }
        let (v0_hi, v0_lo) = make_tlb_id(0x3100_0000, PAGE_4M, 0x7, CACHE_NONE_SHARED);
        tlbw(7, v0_hi, v0_lo);
        let (v1_hi, v1_lo) = make_tlb_id(0x3140_0000, PAGE_4M, 0x7, CACHE_NONE_SHARED);
        tlbw(8, v1_hi, v1_lo);
        let (k_hi, k_lo) = make_tlb_id(0x8b90_8000, PAGE_16K, 0xE, CACHE_L1_L2_WB);
        tlbw(9, k_hi, k_lo);
        let (x_hi, x_lo) = make_tlb_id(0x8b92_0000, PAGE_64K, 0x7, CACHE_L1_L2_WB);
        tlbw(10, x_hi, x_lo);
        let (k2_hi, k2_lo) = make_tlb_id(0x8b90_C000, PAGE_16K, 0xE, CACHE_L1_L2_WB);
        tlbw(11, k2_hi, k2_lo);
        // [12..15] 0x8b93_0000..0x8b97_0000 (256 KB): .npusr code/rodata (R+X, L1+L2 WB)
        // [16..17] 0x8b97_0000..0x8b99_0000 (128 KB): .npusr_data/bss (R+W, L1+L2 WB)
        let (n0_hi, n0_lo) = make_tlb_id(0x8b93_0000, PAGE_64K, 0xE, CACHE_L1_L2_WB);
        tlbw(12, n0_hi, n0_lo);
        let (n1_hi, n1_lo) = make_tlb_id(0x8b94_0000, PAGE_64K, 0xE, CACHE_L1_L2_WB);
        tlbw(13, n1_hi, n1_lo);
        let (n2_hi, n2_lo) = make_tlb_id(0x8b95_0000, PAGE_64K, 0xE, CACHE_L1_L2_WB);
        tlbw(14, n2_hi, n2_lo);
        let (n3_hi, n3_lo) = make_tlb_id(0x8b96_0000, PAGE_64K, 0xE, CACHE_L1_L2_WB);
        tlbw(15, n3_hi, n3_lo);
        let (nd0_hi, nd0_lo) = make_tlb_id(0x8b97_0000, PAGE_64K, 0x7, CACHE_L1_L2_WB);
        tlbw(16, nd0_hi, nd0_lo);
        let (nd1_hi, nd1_lo) = make_tlb_id(0x8b98_0000, PAGE_64K, 0x7, CACHE_L1_L2_WB);
        tlbw(17, nd1_hi, nd1_lo);
        // [18] 0x8b99_0000..0x8b9a_0000 (64 KB) : .fsr FSR Lite code (R+X, L1+L2 WB)
        let (fr_hi, fr_lo) = make_tlb_id(0x8b99_0000, PAGE_64K, 0xE, CACHE_L1_L2_WB);
        tlbw(18, fr_hi, fr_lo);
        isync();

        // 4. Enable MMU (bit 0), L1 I$ (bit 1), L1 D$ (bit 2), PCYCLE (bit 6),
        //    DMT (bit 15), 1 MB L2$ (bits 19:16 = 5), and L2 WB (bit 23).
        //    Do NOT set bit 7 (V2X): on Hexagon V73 (128B-only HVX), bit 7
        //    must stay 0 or HVX traps with cause 0x16.
        let mut syscfg: u32;
        asm!("{} = syscfg", out(reg) syscfg, options(nomem, nostack, preserves_flags));
        syscfg = (syscfg & !((1 << 7) | (0xF << 16)))
            | (1 << 0)
            | (1 << 1)
            | (1 << 2)
            | (1 << 6)
            | (1 << 15)
            | (5 << 16)
            | (1 << 23);
        asm!(
            "syscfg = {val}",
            "isync",
            val = in(reg) syscfg,
            options(nostack, preserves_flags),
        );

        // 4b. Clear SSR.EX (1 at hardware reset) and enable coprocessor
        //     (SSR.XE bit 31) + HVX context 0 (SSR.XA bits 29:27 = 4) = 0xA000_0000.
        let ssr: u32 = 0xA000_0000;
        asm!(
            "ssr = {val}",
            "isync",
            val = in(reg) ssr,
            options(nostack, preserves_flags),
        );

        // 5. Enable L1/L2 hardware prefetchers in ccr (bits 16, 17, 20).
        let mut ccr: u32;
        asm!("{} = ccr", out(reg) ccr, options(nomem, nostack, preserves_flags));
        ccr |= (1 << 16) | (1 << 17) | (1 << 20);
        asm!(
            "ccr = {val}",
            "isync",
            val = in(reg) ccr,
            options(nostack, preserves_flags),
        );

        // Initialize the external bus before starting any DMA or worker threads.
        // Keep the reference clock enabled for the lifetime of this firmware.
        const BUS_REF_CLOCK: usize = 0x3200_8040;
        let page = map_phys_page(BUS_REF_CLOCK);
        let gate = (page + (BUS_REF_CLOCK & 0xfff)) as *mut u32;
        write_volatile(gate, read_volatile(gate) | 1);
        syncht();
        let start = read_pcycle();
        while read_volatile(gate) & 0x8000_0001 != 1 {
            if read_pcycle().wrapping_sub(start) >= 2_000_000 {
                panic!("external bus reference clock did not enable");
            }
        }
        unmap_phys_page();

        // 6. Enable this thread's Hexagon V73 User DMA (DM2 = 0x2a3, DM3 = 0x10; matches stock
        //    qccdsp8380.mbn). T1..T3 configure their own engines in worker_main().
        dma_engine_init();

        syscfg
    }
}
