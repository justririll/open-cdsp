//! Hexagon V73 User DMA engine primitives and per-thread streaming pipelines.

use super::*;

#[repr(C, align(64))]
pub(super) struct UdmaDesc0 {
    pub(super) next: u32,
    pub(super) cfg: u32,
    pub(super) src: u32,
    pub(super) dst: u32,
}

/// Per-thread User DMA descriptors in the cached stack page (64 B apart, one line each).
#[inline(always)]
pub(super) fn dma_desc(tid: u32) -> *mut UdmaDesc0 {
    (0x8b91_0300 + (tid as usize) * 64) as *mut UdmaDesc0
}

/// Synchronize the DMA engine's view of the JTLB with this thread's (after tlbw).
#[inline(always)]
pub(super) unsafe fn dma_tlb_sync() {
    unsafe { asm!(".word 0xa800c1e0", out("r0") _, options(nostack, preserves_flags)) }; // r0 = dmtlbsynch
}

/// Configure this hardware thread's User DMA engine (DM2 = 0x2a3, DM3 = 0x10; matches stock
/// qccdsp8380.mbn) and synchronize its DMA TLB view. The DMA registers are per-hardware-thread
/// state, so every thread that issues dmstart must run this once.
#[inline(never)]
pub(super) unsafe fn dma_engine_init() {
    unsafe {
        asm!(
            ".word 0xa801c0c0", // dmcfgwr(r1, r0)
            in("r1") 2u32,
            in("r0") 0x2a3u32,
            options(nostack, preserves_flags),
        );
        asm!(
            ".word 0xa801c0c0",
            in("r1") 3u32,
            in("r0") 0x10u32,
            options(nostack, preserves_flags),
        );
        dma_tlb_sync();
    }
}

/// Program `desc` between DDR and VTCM (24-bit byte count, bypass L1/L2) and
/// hand it to the *issuing thread's own* User DMA queue.
#[inline(always)]
pub(super) unsafe fn dma_issue(desc: *mut UdmaDesc0, src: u32, bytes: u32, dst: u32) {
    unsafe {
        write_volatile(&raw mut (*desc).next, 0);
        write_volatile(&raw mut (*desc).cfg, (bytes & 0x00FF_FFFF) | (3 << 28));
        write_volatile(&raw mut (*desc).src, src);
        write_volatile(&raw mut (*desc).dst, dst);
        asm!(
            "dccleaninva({d})",
            "syncht",
            "dmstart({d})",
            d = in(reg) desc,
            options(nostack, preserves_flags),
        );
    }
}

/// Block until the issuing thread's User DMA queue is drained.
#[inline(always)]
pub(super) unsafe fn dma_wait() {
    unsafe { asm!("r0 = dmwait", out("r0") _, options(nostack, preserves_flags)) };
}

/// DMA bandwidth probe: thread `tid` streams 4 x 1 MB through its own queue and descriptor.
#[inline(never)]
pub(super) unsafe fn dma_bench_thread(tid: u32) {
    unsafe {
        dma_engine_init();
        let desc = dma_desc(tid);
        let mut r = 0u32;
        while r < 4 {
            dma_issue(
                desc,
                0x8C00_0000 + tid * 0x0040_0000 + r * 0x0010_0000,
                0x0010_0000,
                0x3100_0000 + tid * 0x0010_0000,
            );
            dma_wait();
            r += 1;
        }
    }
}
