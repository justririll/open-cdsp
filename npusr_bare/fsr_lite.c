/* FSR 4.1.2 Lite int8 network on Hexagon V73 HMX/HVX (open-cdsp).
 *
 * Exact integer arithmetic matching AMD's SPIR-V shaders:
 *  - HMX int8 32x32 matrix multiply, activations stored as signed+128 uint8
 *  - two bias register sets + retain/clear convert => exact round-to-nearest-even
 *  - residual terms folded into HMX as extra input channel blocks
 *  - ReLU after RNE (equivalent to before RNE) via HVX max(y,128)
 */
#include <stdint.h>
#include <stddef.h>
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "hexagon_protos.h"
#include "fsr_lite_weights_layout.h"

extern uint64_t ocdsp_read_pcycle(void);

/* Inline HMX packets (same encodings as hmx_ops.S) to avoid ~7 call/returns
 * per 32-channel block. */
static inline __attribute__((always_inline)) void sr_mac(void *act, unsigned act_ctrl,
                                                         void *wgt, unsigned wgt_ctrl) {
    asm volatile("{ activation.ub = mxmem(%0, %1):deep\n\t"
                 "  weight.b = mxmem(%2, %3) }"
                 :: "r"(act), "r"(act_ctrl), "r"(wgt), "r"(wgt_ctrl) : "memory");
}
static inline __attribute__((always_inline)) void sr_clracc(void) {
    asm volatile("{ mxclracc }" ::: "memory");
}
static inline __attribute__((always_inline)) void sr_bias(void *bias_and_set) {
    asm volatile("{ bias = mxmem2(%0) }" :: "r"(bias_and_set) : "memory");
}
static inline __attribute__((always_inline)) void sr_cvt_store(void *out, unsigned sel) {
    asm volatile("{ cvt.ub = acc(%0) }\n\t"
                 "{ mxmem(%1, %2) = cvt }"
                 :: "r"(sel), "r"(out), "r"(0u) : "memory");
}
static inline __attribute__((always_inline)) void sr_cvt_store_retain(void *out, unsigned sel) {
    asm volatile("{ cvt.ub = acc(%0) }\n\t"
                 "{ mxmem(%1, %2) = cvt }"
                 :: "r"(sel), "r"(out), "r"(0u) : "memory");
}

/* Runtime-configured dimensions (supports both 960x540 and 1280x720 via in_len). */
struct fsr_cfg {
    int W, H, G, W2, H2, G2, last_wmax;
    uint32_t full_row_b, half_row_b, compact_row_b, final_row_b;
    uint32_t wo_h1, wo_m1, wo_tp, wo_zero, wo_r, wo_d0, wo_e0;
    uint32_t wo_c2, wo_m2, wo_final, wo_tmp_log, wo_final2, wo_up_st;
    uint16_t edges[5];
};
static struct fsr_cfg FC;

#define FSR_H  (FC.H)
#define FSR_W  (FC.W)
#define FSR_G  (FC.G)
#define FSR_H2 (FC.H2)
#define FSR_W2 (FC.W2)
#define FSR_G2 (FC.G2)
#define FBLK 2048
#define FWT 1024
#define FZERO 0x80808080u

#define ACT_CTRL(nb) (((unsigned)(nb) << 11) | 0x7Cu)
#define WGT_CTRL(nb) (((unsigned)(nb) << 10) - 1u)

#define FSR_VT_W 0x31000000u
#define FSR_VT_WORK (FSR_VT_W + 0x00040000u)
#define FSR_VT_STRIDE 0x00140000u /* 1.25 MB/thread x 4 = 5.0 MB (ends at 0x31540000 < MFNet 0x31619000) */

static inline uint32_t fsr_htid(void) {
    uint32_t t;
    asm("{%0 = htid}" : "=r"(t));
    return t;
}
static inline uint32_t fsr_work_base(void) {
    return FSR_VT_WORK + fsr_htid() * FSR_VT_STRIDE;
}
#define VT_PTR(off) ((uint8_t *)(uintptr_t)(fsr_work_base() + (off)))
#define VT_WPTR(off) ((uint8_t *)(uintptr_t)(FSR_VT_W + (off)))

/* Fused wavefront work area (byte offsets from per-thread 1.25 MB VTCM slot). */
#define WO_FULL_ROW_BYTES    (FC.full_row_b)
#define WO_HALF_ROW_BYTES    (FC.half_row_b)
#define WO_COMPACT_ROW_BYTES (FC.compact_row_b)
#define WO_FULL_RING         0u
#define WO_H1_ROW            (FC.wo_h1)
#define WO_M1_ROW            (FC.wo_m1)
#define WO_TMP_PAIRS         (FC.wo_tp)
#define WO_ZERO_G            (FC.wo_zero)
#define WO_R_RING            (FC.wo_r)
#define WO_D0_RING           (FC.wo_d0)
#define WO_E0_RING           (FC.wo_e0)
#define WO_C2_ROW            (FC.wo_c2)
#define WO_M2_ROW            (FC.wo_m2)
#define WO_FINAL_ROW         (FC.wo_final)
#define WO_FINAL_ROW_BYTES   (FC.final_row_b)
#define WO_TMP_LOGICAL_ROW   (FC.wo_tmp_log)
#define WO_FINAL_ROW2        (FC.wo_final2)
#define WO_UP_STATE          (FC.wo_up_st)

#define FSR_SCRATCH_BYTES    43130880u

#define FSR_DUMP_SHIFT 4
#define FSR_DUMP_MASK 0xFu

struct ocdsp_fsr_call {
    const uint8_t *in;
    const uint8_t *w;
    uint8_t *out;
    uint8_t *scratch;
    uint32_t w_len;
    uint32_t scratch_len;
    uint32_t flags;
    uint32_t in_len;
    uint32_t out_len;
    uint32_t reserved;
    uint64_t usecs;
    uint64_t phases[8];
    uint32_t err;
};

#define FSR_MJ 0xFF, 0xFF, 0, 0
static const uint8_t fsr_mask_j01[128] __attribute__((aligned(128))) = {
    FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ,
    FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ,
    FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ,
    FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ, FSR_MJ,
};
#undef FSR_MJ
static const uint8_t fsr_upper64[128] __attribute__((aligned(128))) = {
    [0 ... 63] = 0, [64 ... 127] = 0xFF,
};

typedef unsigned char u8x128 __attribute__((vector_size(128)));
/* 4-way byte interleave of the first 16 bytes of va,vb,vc,vd:
 * out[4c+j] = v_j[c] (j=0..3).  Perfect-shuffle pairs lower the 4x16
 * transpose to 3 vshuff pair instructions (no scalar spills). */
static inline HVX_Vector fsr_pack_input_vec(HVX_Vector va, HVX_Vector vb,
                                            HVX_Vector vc, HVX_Vector vd) {
    HVX_VectorPair pab = Q6_W_vshuff_VVR(vb, va, -1);
    HVX_VectorPair pcd = Q6_W_vshuff_VVR(vd, vc, -1);
    HVX_VectorPair q = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -2);
    return Q6_V_lo_W(q);
}

/* Select even (odd=0) or odd (odd=1) bytes of a block vector into the
 * lower 64 bytes, ready for a halfword pair-shuffle. */
static inline HVX_Vector fsr_deal_low(HVX_Vector v, int odd) {
    HVX_Vector d = Q6_Vb_vdeal_Vb(v);
    return odd ? Q6_V_vror_VR(d, 64) : d;
}

static inline HVX_Vector fsr_pack_lane0(HVX_Vector va, HVX_Vector vb, HVX_Vector vc, HVX_Vector vd) {
    u8x128 A=(u8x128)va, B=(u8x128)vb, C=(u8x128)vc, D=(u8x128)vd;
    u8x128 ab = __builtin_shufflevector(A, B, 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128,132,136,140,144,148,152,156,160,164,168,172,176,180,184,188,192,196,200,204,208,212,216,220,224,228,232,236,240,244,248,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    u8x128 cd = __builtin_shufflevector(C, D, 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128,132,136,140,144,148,152,156,160,164,168,172,176,180,184,188,192,196,200,204,208,212,216,220,224,228,232,236,240,244,248,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    return (HVX_Vector)__builtin_shufflevector(ab, cd, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}
static inline HVX_Vector fsr_pack_lane1(HVX_Vector va, HVX_Vector vb, HVX_Vector vc, HVX_Vector vd) {
    u8x128 A=(u8x128)va, B=(u8x128)vb, C=(u8x128)vc, D=(u8x128)vd;
    u8x128 ab = __builtin_shufflevector(A, B, 1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61,65,69,73,77,81,85,89,93,97,101,105,109,113,117,121,125,129,133,137,141,145,149,153,157,161,165,169,173,177,181,185,189,193,197,201,205,209,213,217,221,225,229,233,237,241,245,249,253,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    u8x128 cd = __builtin_shufflevector(C, D, 1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61,65,69,73,77,81,85,89,93,97,101,105,109,113,117,121,125,129,133,137,141,145,149,153,157,161,165,169,173,177,181,185,189,193,197,201,205,209,213,217,221,225,229,233,237,241,245,249,253,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    return (HVX_Vector)__builtin_shufflevector(ab, cd, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}
static inline HVX_Vector fsr_pack_lane2(HVX_Vector va, HVX_Vector vb, HVX_Vector vc, HVX_Vector vd) {
    u8x128 A=(u8x128)va, B=(u8x128)vb, C=(u8x128)vc, D=(u8x128)vd;
    u8x128 ab = __builtin_shufflevector(A, B, 2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62,66,70,74,78,82,86,90,94,98,102,106,110,114,118,122,126,130,134,138,142,146,150,154,158,162,166,170,174,178,182,186,190,194,198,202,206,210,214,218,222,226,230,234,238,242,246,250,254,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    u8x128 cd = __builtin_shufflevector(C, D, 2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62,66,70,74,78,82,86,90,94,98,102,106,110,114,118,122,126,130,134,138,142,146,150,154,158,162,166,170,174,178,182,186,190,194,198,202,206,210,214,218,222,226,230,234,238,242,246,250,254,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    return (HVX_Vector)__builtin_shufflevector(ab, cd, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}
static inline HVX_Vector fsr_pack_lane3(HVX_Vector va, HVX_Vector vb, HVX_Vector vc, HVX_Vector vd) {
    u8x128 A=(u8x128)va, B=(u8x128)vb, C=(u8x128)vc, D=(u8x128)vd;
    u8x128 ab = __builtin_shufflevector(A, B, 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71,75,79,83,87,91,95,99,103,107,111,115,119,123,127,131,135,139,143,147,151,155,159,163,167,171,175,179,183,187,191,195,199,203,207,211,215,219,223,227,231,235,239,243,247,251,255,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    u8x128 cd = __builtin_shufflevector(C, D, 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71,75,79,83,87,91,95,99,103,107,111,115,119,123,127,131,135,139,143,147,151,155,159,163,167,171,175,179,183,187,191,195,199,203,207,211,215,219,223,227,231,235,239,243,247,251,255,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    return (HVX_Vector)__builtin_shufflevector(ab, cd, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}

static inline void fsr_sync(void) {
    asm volatile("syncht" ::: "memory");
}

static inline uint64_t fsr_us(void) {
    return ocdsp_read_pcycle() / 1402ULL;
}

static void fsr_copy_vec(void *dst, const void *src, int bytes) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    int n = bytes >> 7;
    for (int i = 0; i < n; i++)
        d[i] = s[i];
}

static void fsr_fill_vec(void *dst, uint32_t word, int bytes) {
    HVX_Vector v = Q6_V_vsplat_R((int)word);
    HVX_Vector *d = (HVX_Vector *)dst;
    int n = bytes >> 7;
    for (int i = 0; i < n; i++)
        d[i] = v;
}

struct fsr_dma_desc {
    uint32_t next, cfg, src, dst;
} __attribute__((aligned(64)));

/* Per-hardware-thread UDMA descriptors live in the cached stack page
 * (0x8b91_0300 + htid*64), matching OpenCDSP's DMA paths. */
#define FSR_DMA_DESC_BASE 0x8b910300u

static inline void fsr_mark_dma(uint32_t v);
static void fsr_dma_issue(int slot, uint32_t src, uint32_t dst, uint32_t bytes) {
    (void)slot;
    struct fsr_dma_desc *d =
        (struct fsr_dma_desc *)(uintptr_t)(FSR_DMA_DESC_BASE + (fsr_htid() << 6));
    volatile struct fsr_dma_desc *vd = d;
    vd->next = 0;
    vd->cfg = (bytes & 0x00FFFFFFu) | (3u << 28);
    vd->src = src;
    vd->dst = dst;
    fsr_mark_dma(1);
    asm volatile("dccleaninva(%0)" :: "r"(d) : "memory");
    asm volatile("syncht" ::: "memory");
    fsr_mark_dma(2);
    asm volatile("dmstart(%0)" :: "r"(d) : "memory");
    fsr_mark_dma(3);
}

static void fsr_dma_wait(void) {
    fsr_mark_dma(4);
    asm volatile("r0 = dmwait" ::: "r0", "memory");
    fsr_mark_dma(0);
}

static void fsr_dma_copy(void *dst, const void *src, uint32_t bytes) {
    fsr_dma_issue(0, (uint32_t)(uintptr_t)src, (uint32_t)(uintptr_t)dst, bytes);
    fsr_dma_wait();
}

/* Shared per-command FSR state (cached stack page, 0x8b910240..0x8b91027F). */
struct fsr_shared {
    volatile uint32_t in_ptr, w_ptr, out_ptr, scratch_ptr;
    volatile uint32_t w_len, scratch_len, flags;
    volatile uint32_t state[4];
    volatile uint32_t row[4];
    volatile uint32_t sub[4];
    volatile uint32_t lockst[4];
    volatile uint32_t dma[4];
    volatile uint32_t t0[4];
};
static inline struct fsr_shared *fsr_sh(void) {
    return (struct fsr_shared *)(uintptr_t)0x8b910240u;
}
/* Dedicated cache line for the cross-thread HMX lock (0x8b9102c0..0x2ff). */
#define FSR_LOCK_ADDR 0x8b9102c0u
static inline volatile uint32_t *fsr_lock(void) {
    return (volatile uint32_t *)(uintptr_t)FSR_LOCK_ADDR;
}
#ifndef FSR_TRACE
#define FSR_TRACE 1
#endif
/* Uncached mailbox diagnostic words for T0..T3 (0x8b904600..0x8b90460F):
 * packed as (row << 16) | (sub << 8) | (lockst << 4) | dma. */
#define FSR_MBOX_DIAG_ADDR 0x8b904600u
static inline void fsr_diag_publish(uint32_t t) {
    struct fsr_shared *sh = fsr_sh();
    uint32_t packed = ((sh->row[t] & 0xFFFFu) << 16) |
                      ((sh->sub[t] & 0xFFu) << 8) |
                      ((sh->lockst[t] & 0xFu) << 4) |
                      (sh->dma[t] & 0xFu);
    ((volatile uint32_t *)(uintptr_t)FSR_MBOX_DIAG_ADDR)[t] = packed;
}
#if FSR_TRACE
static inline void fsr_mark(uint32_t v) {
    uint32_t t = fsr_htid();
    if (t < 4) { fsr_sh()->sub[t] = v; fsr_diag_publish(t); }
}
static inline void fsr_mark_row(uint32_t r, uint32_t v) {
    uint32_t t = fsr_htid();
    if (t < 4) { fsr_sh()->row[t] = r; fsr_sh()->sub[t] = v; fsr_diag_publish(t); }
}
static inline void fsr_mark_dma(uint32_t v) {
    uint32_t t = fsr_htid();
    if (t < 4) { fsr_sh()->dma[t] = v; fsr_diag_publish(t); }
}
#else
static inline void fsr_mark(uint32_t v) { (void)v; }
static inline void fsr_mark_row(uint32_t r, uint32_t v) { (void)r; (void)v; }
static inline void fsr_mark_dma(uint32_t v) { (void)v; }
#endif
/* HMX has a single hardware context: serialize complete HMX bursts. */
static inline void fsr_hmx_lock(void) {
#if FSR_TRACE
    uint32_t t = fsr_htid();
    if (t < 4) { fsr_sh()->lockst[t] = 1; fsr_diag_publish(t); }
#endif
    while (__atomic_exchange_n(fsr_lock(), 1u, __ATOMIC_ACQUIRE) != 0u)
        asm volatile("pause(#16)" ::: "memory");
#if FSR_TRACE
    if (t < 4) { fsr_sh()->lockst[t] = 2; fsr_diag_publish(t); }
#endif
}
static inline void fsr_hmx_unlock(void) {
#if FSR_TRACE
    uint32_t t = fsr_htid();
    if (t < 4) { fsr_sh()->lockst[t] = 3; fsr_diag_publish(t); }
#endif
    __atomic_exchange_n(fsr_lock(), 0u, __ATOMIC_RELEASE);
    asm volatile("syncht" ::: "memory");
#if FSR_TRACE
    if (t < 4) { fsr_sh()->lockst[t] = 0; fsr_diag_publish(t); }
#endif
}

/* Builds the -1/+1 shifted blocks of one row (G blocks, cbs 32-ch blocks).
 * Padded pixels are signed zero in the biased uint8 representation (0x80). */
static void fsr_fill_shifts_bias(uint8_t *row, int G, int cbs, int g0, int g1) {
    HVX_Vector lane3 = Q6_V_vsplat_R(0xFF000000);
    HVX_VectorPred q3 = Q6_Q_vand_VR(lane3, 0x01010101);
    HVX_Vector lane0 = Q6_V_vsplat_R(0x000000FF);
    HVX_VectorPred q0 = Q6_Q_vand_VR(lane0, 0x01010101);
    HVX_Vector zero = Q6_V_vsplat_R((int)FZERO);
    for (int g = g0; g < g1; g++)
        for (int cb = 0; cb < cbs; cb++) {
            uint8_t *base = row + (size_t)((g * cbs + cb) * 3) * FBLK;
            HVX_Vector *minus = (HVX_Vector *)base;
            const HVX_Vector *m = (const HVX_Vector *)(base + FBLK);
            HVX_Vector *plus = (HVX_Vector *)(base + 2 * FBLK);
            HVX_Vector next_v0 =
                g + 1 < G ? *(const HVX_Vector *)(base + (size_t)cbs * 3 * FBLK + FBLK) : zero;
            HVX_Vector prev_v15 =
                g > 0 ? ((const HVX_Vector *)(base - (size_t)cbs * 3 * FBLK + FBLK))[15] : zero;
            for (int i = 0; i < 15; i++) {
                plus[i] = m[i + 1];
                minus[i + 1] = m[i];
            }
            plus[15] = Q6_V_vmux_QVV(q3, Q6_V_vror_VR(next_v0, 125), Q6_V_vror_VR(m[0], 1));
            minus[0] = Q6_V_vmux_QVV(q0, Q6_V_vror_VR(prev_v15, 3), Q6_V_vror_VR(m[15], 127));
        }
}

/* For W=480 (G=8, rem=32): invalid pixels are p>=32 => byte lanes j=2,3 of every
 * 4-byte channel group. Replace them with biased zero (0x80) in the base block. */
static void fsr_mask_tail_bias(uint8_t *row, int G, int cbs, int rem) {
    if (rem >= 64)
        return;
    HVX_Vector kv = *(const HVX_Vector *)fsr_mask_j01;
    HVX_VectorPred keep = Q6_Q_vcmp_eq_VbVb(kv, Q6_V_vsplat_R(-1));
    HVX_Vector v80 = Q6_V_vsplat_R((int)FZERO);
    for (int cb = 0; cb < cbs; cb++) {
        uint8_t *base = row + (size_t)(((G - 1) * cbs + cb) * 3 + 1) * FBLK;
        HVX_Vector *m = (HVX_Vector *)base;
        for (int v = 0; v < 16; v++)
            m[v] = Q6_V_vmux_QVV(keep, m[v], v80);
    }
}

static void fsr_input_dma_start(const uint8_t *in, int y) {
    uint8_t *tmp_logical = VT_PTR(WO_TMP_LOGICAL_ROW);
    fsr_mark_row((uint32_t)y, 0x40);
    fsr_dma_issue(0, (uint32_t)(uintptr_t)(in + (size_t)y * FSR_W * 16),
                  (uint32_t)(uintptr_t)tmp_logical, FSR_W * 16);
    fsr_mark_row((uint32_t)y, 0x41);
}

static void fsr_input_pack_row(uint8_t *dst_row, int y) {
    const uint8_t *tmp_logical = VT_PTR(WO_TMP_LOGICAL_ROW);
    HVX_Vector v80 = Q6_V_vsplat_R(0x80808080);
    HVX_Vector zero = Q6_V_vsplat_R((int)FZERO);
    HVX_Vector lane3 = Q6_V_vsplat_R(0xFF000000);
    HVX_VectorPred q3 = Q6_Q_vand_VR(lane3, 0x01010101);
    HVX_Vector lane0 = Q6_V_vsplat_R(0x000000FF);
    HVX_VectorPred q0 = Q6_Q_vand_VR(lane0, 0x01010101);
    HVX_Vector prev_m15 = zero;
    HVX_Vector prev_m0 = zero;
    uint8_t *last_group = dst_row;
    for (int g = 0; g < FSR_G; g++) {
        uint8_t *minus = dst_row + (size_t)(g * 3 + 0) * FBLK;
        uint8_t *mid = dst_row + (size_t)(g * 3 + 1) * FBLK;
        uint8_t *plus = dst_row + (size_t)(g * 3 + 2) * FBLK;
        HVX_Vector m0v = zero, m15v = zero;
        const HVX_Vector *sv =
            (const HVX_Vector *)(tmp_logical + (size_t)g * 64 * 16);
        HVX_Vector *dm = (HVX_Vector *)mid;
        HVX_Vector *dminus = (HVX_Vector *)minus;
        HVX_Vector *dplus = (HVX_Vector *)plus;
        for (int h = 0; h < 2; h++) {
            HVX_Vector s0 = sv[h + 0], s1 = sv[h + 2];
            HVX_Vector s2 = sv[h + 4], s3 = sv[h + 6];
            for (int k = 0; k < 8; k++) {
                int off = k * 16;
                HVX_Vector a = Q6_V_vror_VR(s0, off);
                HVX_Vector b = Q6_V_vror_VR(s1, off);
                HVX_Vector c = Q6_V_vror_VR(s2, off);
                HVX_Vector d = Q6_V_vror_VR(s3, off);
                HVX_Vector mv = Q6_V_vxor_VV(fsr_pack_input_vec(a, b, c, d), v80);
                int i = h * 8 + k;
                dm[i] = mv;
                if (i < 15) dminus[i + 1] = mv;
                if (i > 0) dplus[i - 1] = mv;
                if (i == 0) m0v = mv;
                if (i == 15) m15v = mv;
            }
        }
        if (g > 0) {
            uint8_t *prev_plus = minus - FBLK;
            ((HVX_Vector *)prev_plus)[15] =
                Q6_V_vmux_QVV(q3, Q6_V_vror_VR(m0v, 125),
                              Q6_V_vror_VR(prev_m0, 1));
        }
        dminus[0] = Q6_V_vmux_QVV(q0, Q6_V_vror_VR(prev_m15, 3),
                                  Q6_V_vror_VR(m15v, 127));
        prev_m15 = m15v;
        prev_m0 = m0v;
        last_group = dst_row + (size_t)g * 3 * FBLK;
    }
    ((HVX_Vector *)(last_group + 2 * FBLK))[15] =
        Q6_V_vmux_QVV(q3, Q6_V_vror_VR(zero, 125),
                      Q6_V_vror_VR(prev_m0, 1));
    fsr_mark_row((uint32_t)y, 0x43);
}

static void fsr_load_input_row(uint8_t *dst_row, const uint8_t *in, int y,
                               uint8_t *scratch) {
    (void)scratch;
    fsr_input_dma_start(in, y);
    fsr_dma_wait();
    fsr_sync();
    fsr_mark_row((uint32_t)y, 0x42);
    fsr_input_pack_row(dst_row, y);
}

/* Two horizontal subpixels: channels 0..15 from column 2X, 16..31 from 2X+1. */
static void fsr_gather_pair32(uint8_t *dst_blk, const uint8_t *src_row, int g) {
    const HVX_Vector *b0 = (const HVX_Vector *)(src_row + (size_t)(2 * g) * FBLK);
    const HVX_Vector *b1 = (const HVX_Vector *)(src_row + (size_t)(2 * g + 1) * FBLK);
    HVX_Vector *d = (HVX_Vector *)dst_blk;
    for (int k = 0; k < 8; k++) {
        HVX_Vector p0 = b0[2 * k], p1 = b0[2 * k + 1];
        HVX_Vector q0 = b1[2 * k], q1 = b1[2 * k + 1];
        HVX_Vector dp0 = Q6_Vb_vdeal_Vb(p0), dp1 = Q6_Vb_vdeal_Vb(p1);
        HVX_Vector dq0 = Q6_Vb_vdeal_Vb(q0), dq1 = Q6_Vb_vdeal_Vb(q1);
        HVX_Vector s0 = Q6_V_lo_W(Q6_W_vshuff_VVR(dq0, dp0, -2));
        HVX_Vector s1 = Q6_V_lo_W(Q6_W_vshuff_VVR(dq1, dp1, -2));
        d[k] = Q6_V_lo_W(Q6_W_vshuff_VVR(s1, s0, 64));
        HVX_Vector ep0 = Q6_V_vror_VR(dp0, 64), ep1 = Q6_V_vror_VR(dp1, 64);
        HVX_Vector eq0 = Q6_V_vror_VR(dq0, 64), eq1 = Q6_V_vror_VR(dq1, 64);
        HVX_Vector t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(eq0, ep0, -2));
        HVX_Vector t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(eq1, ep1, -2));
        d[8 + k] = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t0, 64));
    }
}

static inline HVX_Vector fsr_combine_one(HVX_Vector a, HVX_Vector b, int relu,
                                         const HVX_Vector *merge_v,
                                         const HVX_VectorPred *upper) {
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101);
    HVX_Vector v128 = Q6_V_vsplat_R(0x80808080);
    HVX_Vector vzero = Q6_V_vzero();
    HVX_VectorPred tie = Q6_Q_vcmp_gt_VubVub(b, a);
    HVX_Vector lsb = Q6_V_vand_VV(a, v1);
    HVX_Vector inc = Q6_V_vmux_QVV(tie, lsb, vzero);
    HVX_Vector y = Q6_Vub_vadd_VubVub_sat(a, inc);
    if (relu)
        y = Q6_Vub_vmax_VubVub(y, v128);
    if (merge_v)
        y = Q6_V_vmux_QVV(*upper, merge_v[0], y);
    return y;
}

static void fsr_combine_block(uint8_t *dst, const uint8_t *y0, const uint8_t *y1,
                              int relu, const uint8_t *merge_src) {
    HVX_Vector um = *(const HVX_Vector *)fsr_upper64;
    HVX_VectorPred upper = Q6_Q_vcmp_eq_VbVb(um, Q6_V_vsplat_R(-1));
    const HVX_Vector *a = (const HVX_Vector *)y0;
    const HVX_Vector *b = (const HVX_Vector *)y1;
    HVX_Vector *d = (HVX_Vector *)dst;
    for (int v = 0; v < 16; v++) {
        const HVX_Vector *mv = merge_src ? &((const HVX_Vector *)merge_src)[v] : 0;
        d[v] = fsr_combine_one(a[v], b[v], relu, mv, &upper);
    }
}

static void fsr_combine_vecs(HVX_Vector *dstv, const uint8_t *y0, const uint8_t *y1) {
    const HVX_Vector *a = (const HVX_Vector *)y0;
    const HVX_Vector *b = (const HVX_Vector *)y1;
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101);
    HVX_Vector vzero = Q6_V_vzero();
    for (int v = 0; v < 16; v++) {
        HVX_VectorPred tie = Q6_Q_vcmp_gt_VubVub(b[v], a[v]);
        HVX_Vector lsb = Q6_V_vand_VV(a[v], v1);
        HVX_Vector inc = Q6_V_vmux_QVV(tie, lsb, vzero);
        dstv[v] = Q6_Vub_vadd_VubVub_sat(a[v], inc);
    }
}

static inline uint8_t *fsr_tp0(int idx) {
    return VT_PTR(WO_TMP_PAIRS) + (size_t)idx * 2 * FBLK;
}
static inline uint8_t *fsr_tp1(int idx) {
    return fsr_tp0(idx) + FBLK;
}

static void fsr_dual_convert_to(uint8_t *ty0, uint8_t *ty1,
                                uint32_t b0_off, uint32_t b1_off) {
    uint8_t *b0 = VT_WPTR(b0_off);
    uint8_t *b1 = VT_WPTR(b1_off);
    sr_bias((void *)(uintptr_t)b1);
    sr_cvt_store_retain(ty1, 0x1u);
    sr_bias((void *)(uintptr_t)b0);
    sr_cvt_store(ty0, 0u);
}

/* ---- Fused row-wavefront kernels ---- */

static inline const uint8_t *fsr_d0_ptr(int y) {
    if (y < 0 || y >= FSR_H2)
        return VT_PTR(WO_ZERO_G);
    return VT_PTR(WO_D0_RING) + (size_t)(y % 3) * WO_HALF_ROW_BYTES;
}
static inline const uint8_t *fsr_e0_ptr(int y) {
    if (y < 0 || y >= FSR_H2)
        return VT_PTR(WO_ZERO_G);
    return VT_PTR(WO_E0_RING) + (size_t)(y % 3) * WO_HALF_ROW_BYTES;
}
static inline uint8_t *fsr_e0_slot(int y) {
    return VT_PTR(WO_E0_RING) + (size_t)(y % 3) * WO_HALF_ROW_BYTES;
}
static inline uint8_t *fsr_d0_slot(int y) {
    return VT_PTR(WO_D0_RING) + (size_t)(y % 3) * WO_HALF_ROW_BYTES;
}
static inline uint8_t *fsr_r_row(int y, int r) {
    return VT_PTR(WO_R_RING) + (size_t)((y % 3) * 2 + r) * WO_COMPACT_ROW_BYTES;
}

static void fsr_l1_c3_row(uint8_t *h1_row, const uint8_t *r0,
                          const uint8_t *r1, const uint8_t *r2) {
    const uint8_t *wc3 = VT_WPTR(FSR_W_L1C3_OB0_W);
    const uint8_t *zg = VT_PTR(WO_ZERO_G);
    fsr_hmx_lock();
    for (int g = 0; g < FSR_G; g++) {
        const uint8_t *a0 = (r0 == zg) ? zg : r0 + (size_t)g * 3 * FBLK;
        const uint8_t *a1 = (r1 == zg) ? zg : r1 + (size_t)g * 3 * FBLK;
        const uint8_t *a2 = (r2 == zg) ? zg : r2 + (size_t)g * 3 * FBLK;
        sr_clracc();
        sr_mac((void *)a0, ACT_CTRL(3), (void *)(wc3 + 0 * 3 * FWT), WGT_CTRL(3));
        sr_mac((void *)a1, ACT_CTRL(3), (void *)(wc3 + 1 * 3 * FWT), WGT_CTRL(3));
        sr_mac((void *)a2, ACT_CTRL(3), (void *)(wc3 + 2 * 3 * FWT), WGT_CTRL(3));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L1C3_OB0_B0, FSR_W_L1C3_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    for (int g = 0; g < FSR_G; g++)
        fsr_combine_block(h1_row + (size_t)g * FBLK, fsr_tp0(g), fsr_tp1(g), 0, 0);
    fsr_sync();
}

static void fsr_l1_e_row(uint8_t *m1_row, const uint8_t *h1_row) {
    fsr_hmx_lock();
    const uint8_t *we = VT_WPTR(FSR_W_L1E_OB0_W);
    for (int g = 0; g < FSR_G; g++) {
        sr_clracc();
        sr_mac((void *)(h1_row + (size_t)g * FBLK), ACT_CTRL(1),
               (void *)we, WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L1E_OB0_B0, FSR_W_L1E_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    for (int g = 0; g < FSR_G; g++)
        fsr_combine_block(m1_row + (size_t)g * FBLK, fsr_tp0(g), fsr_tp1(g), 1, 0);
    fsr_sync();
}

static inline HVX_Vector fsr_combine_norelu_v(HVX_Vector a, HVX_Vector b,
                                             HVX_Vector v1, HVX_Vector vzero) {
    HVX_VectorPred tie = Q6_Q_vcmp_gt_VubVub(b, a);
    HVX_Vector lsb = Q6_V_vand_VV(a, v1);
    HVX_Vector inc = Q6_V_vmux_QVV(tie, lsb, vzero);
    return Q6_Vub_vadd_VubVub_sat(a, inc);
}

/* Combine two raw 16-vector HMX outputs and immediately lay out the
 * [minus, mid, plus] 3x3 shift blocks for G groups (same layout as
 * fsr_fill_shifts_bias, but without re-reading mid from VTCM). */
static void fsr_combine_shifts_row(uint8_t *dst_row, int G, int last_mask) {
    const HVX_Vector *y0p = (const HVX_Vector *)fsr_tp0(0);
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101);
    HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector zero = Q6_V_vsplat_R((int)FZERO);
    HVX_Vector v80 = Q6_V_vsplat_R((int)FZERO);
    HVX_VectorPred keep;
    if (last_mask) {
        HVX_Vector kv = *(const HVX_Vector *)fsr_mask_j01;
        keep = Q6_Q_vcmp_eq_VbVb(kv, Q6_V_vsplat_R(-1));
    }
    HVX_Vector lane3 = Q6_V_vsplat_R(0xFF000000);
    HVX_VectorPred q3 = Q6_Q_vand_VR(lane3, 0x01010101);
    HVX_Vector lane0 = Q6_V_vsplat_R(0x000000FF);
    HVX_VectorPred q0 = Q6_Q_vand_VR(lane0, 0x01010101);
    HVX_Vector prev_m15 = zero;
    HVX_Vector prev_m0 = zero;
    uint8_t *last_group = dst_row;
    for (int g = 0; g < G; g++) {
        uint8_t *minus = dst_row + (size_t)(g * 3 + 0) * FBLK;
        uint8_t *mid = dst_row + (size_t)(g * 3 + 1) * FBLK;
        uint8_t *plus = dst_row + (size_t)(g * 3 + 2) * FBLK;
        const HVX_Vector *y0 = y0p + (size_t)g * 32;
        const HVX_Vector *y1 = y0 + 16;
        HVX_Vector *dm = (HVX_Vector *)mid;
        HVX_Vector *dminus = (HVX_Vector *)minus;
        HVX_Vector *dplus = (HVX_Vector *)plus;
        HVX_Vector m0v = zero, m15v = zero;
        for (int i = 0; i < 16; i++) {
            HVX_Vector mv = fsr_combine_norelu_v(y0[i], y1[i], v1, vzero);
            if (last_mask && g == G - 1)
                mv = Q6_V_vmux_QVV(keep, mv, v80);
            dm[i] = mv;
            if (i < 15) dminus[i + 1] = mv;
            if (i > 0) dplus[i - 1] = mv;
            if (i == 0) m0v = mv;
            if (i == 15) m15v = mv;
        }
        if (g > 0) {
            uint8_t *prev_plus = minus - FBLK;
            ((HVX_Vector *)prev_plus)[15] =
                Q6_V_vmux_QVV(q3, Q6_V_vror_VR(m0v, 125),
                              Q6_V_vror_VR(prev_m0, 1));
        }
        dminus[0] = Q6_V_vmux_QVV(q0, Q6_V_vror_VR(prev_m15, 3),
                                  Q6_V_vror_VR(m15v, 127));
        prev_m15 = m15v;
        prev_m0 = m0v;
        last_group = dst_row + (size_t)g * 3 * FBLK;
    }
    ((HVX_Vector *)(last_group + 2 * FBLK))[15] =
        Q6_V_vmux_QVV(q3, Q6_V_vror_VR(zero, 125),
                      Q6_V_vror_VR(prev_m0, 1));
}

static void fsr_l1_f_row(uint8_t *r_tmp_row, const uint8_t *m1_row,
                         const uint8_t *x0_row, uint8_t *r_dst) {
    (void)r_tmp_row;
    fsr_hmx_lock();
    const uint8_t *wf = VT_WPTR(FSR_W_L1F_OB0_W);
    for (int g = 0; g < FSR_G; g++) {
        sr_clracc();
        sr_mac((void *)(m1_row + (size_t)g * FBLK), ACT_CTRL(1),
               (void *)wf, WGT_CTRL(1));
        sr_mac((void *)(x0_row + (size_t)(g * 3 + 1) * FBLK), ACT_CTRL(1),
               (void *)(wf + FWT), WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L1F_OB0_B0, FSR_W_L1F_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101);
    HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector v80 = Q6_V_vsplat_R((int)FZERO);
    for (int p = 0; p < FSR_G2; p++) {
        int ga = 2 * p, gb = 2 * p + 1;
        const HVX_Vector *a0 = (const HVX_Vector *)fsr_tp0(ga);
        const HVX_Vector *a1 = (const HVX_Vector *)fsr_tp1(ga);
        int has_b = gb < FSR_G;
        const HVX_Vector *b0 = has_b ? (const HVX_Vector *)fsr_tp0(gb) : 0;
        const HVX_Vector *b1 = has_b ? (const HVX_Vector *)fsr_tp1(gb) : 0;
        HVX_Vector *d = (HVX_Vector *)(r_dst + (size_t)p * FBLK);
        for (int k = 0; k < 8; k++) {
            HVX_Vector va0 = fsr_combine_norelu_v(a0[2 * k], a1[2 * k], v1, vzero);
            HVX_Vector va1 = fsr_combine_norelu_v(a0[2 * k + 1], a1[2 * k + 1], v1, vzero);
            HVX_Vector vb0, vb1;
            if (has_b) {
                vb0 = fsr_combine_norelu_v(b0[2 * k], b1[2 * k], v1, vzero);
                vb1 = fsr_combine_norelu_v(b0[2 * k + 1], b1[2 * k + 1], v1, vzero);
            } else {
                vb0 = v80; vb1 = v80;
            }
            HVX_Vector dp0 = Q6_Vb_vdeal_Vb(va0), dp1 = Q6_Vb_vdeal_Vb(va1);
            HVX_Vector dq0 = Q6_Vb_vdeal_Vb(vb0), dq1 = Q6_Vb_vdeal_Vb(vb1);
            HVX_Vector s0 = Q6_V_lo_W(Q6_W_vshuff_VVR(dq0, dp0, -2));
            HVX_Vector s1 = Q6_V_lo_W(Q6_W_vshuff_VVR(dq1, dp1, -2));
            d[k] = Q6_V_lo_W(Q6_W_vshuff_VVR(s1, s0, 64));
            HVX_Vector ep0 = Q6_V_vror_VR(dp0, 64), ep1 = Q6_V_vror_VR(dp1, 64);
            HVX_Vector eq0 = Q6_V_vror_VR(dq0, 64), eq1 = Q6_V_vror_VR(dq1, 64);
            HVX_Vector t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(eq0, ep0, -2));
            HVX_Vector t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(eq1, ep1, -2));
            d[8 + k] = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t0, 64));
        }
    }
}

static void fsr_l1_d_ring(uint8_t *d0_slot, const uint8_t *cr0, const uint8_t *cr1) {
    fsr_hmx_lock();
    const uint8_t *wp = VT_WPTR(FSR_W_L1D_OB0_W);
    for (int g = 0; g < FSR_G2; g++) {
        sr_clracc();
        sr_mac((void *)(cr0 + (size_t)g * FBLK), ACT_CTRL(1),
               (void *)wp, WGT_CTRL(1));
        sr_mac((void *)(cr1 + (size_t)g * FBLK), ACT_CTRL(1),
               (void *)(wp + FWT), WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L1D_OB0_B0, FSR_W_L1D_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    fsr_combine_shifts_row(d0_slot, FSR_G2, 1);
}

static void fsr_3x3_row(uint8_t *dst_row, const uint8_t *r0, const uint8_t *r1,
                        const uint8_t *r2, const uint8_t *merge_slot,
                        uint32_t w_off, uint32_t b0_off, uint32_t b1_off) {
    const uint8_t *wp = VT_WPTR(w_off);
    const uint8_t *zg = VT_PTR(WO_ZERO_G);
    fsr_hmx_lock();
    for (int g = 0; g < FSR_G2; g++) {
        const uint8_t *a0 = (r0 == zg) ? zg : r0 + (size_t)g * 3 * FBLK;
        const uint8_t *a1 = (r1 == zg) ? zg : r1 + (size_t)g * 3 * FBLK;
        const uint8_t *a2 = (r2 == zg) ? zg : r2 + (size_t)g * 3 * FBLK;
        sr_clracc();
        sr_mac((void *)a0, ACT_CTRL(3), (void *)(wp + 0 * 3 * FWT), WGT_CTRL(3));
        sr_mac((void *)a1, ACT_CTRL(3), (void *)(wp + 1 * 3 * FWT), WGT_CTRL(3));
        sr_mac((void *)a2, ACT_CTRL(3), (void *)(wp + 2 * 3 * FWT), WGT_CTRL(3));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g), b0_off, b1_off);
    }
    fsr_sync();
    fsr_hmx_unlock();
    for (int g = 0; g < FSR_G2; g++) {
        const uint8_t *m = merge_slot ? merge_slot + (size_t)(g * 3 + 1) * FBLK : 0;
        fsr_combine_block(dst_row + (size_t)g * FBLK,
                          fsr_tp0(g), fsr_tp1(g), 0, m);
    }
}

static void fsr_1x1_2out_row(uint8_t *dst_row, const uint8_t *src_row,
                             uint32_t w0, uint32_t b0_0, uint32_t b1_0,
                             uint32_t w1, uint32_t b0_1, uint32_t b1_1, int relu) {
    fsr_hmx_lock();
    const uint8_t *wp0 = VT_WPTR(w0), *wp1 = VT_WPTR(w1);
    for (int g = 0; g < FSR_G2; g++) {
        const uint8_t *ab = src_row + (size_t)g * FBLK;
        int k = g * 2;
        sr_clracc();
        sr_mac((void *)ab, ACT_CTRL(1), (void *)wp0, WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(k), fsr_tp1(k), b0_0, b1_0);
        sr_clracc();
        sr_mac((void *)ab, ACT_CTRL(1), (void *)wp1, WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(k + 1), fsr_tp1(k + 1), b0_1, b1_1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    for (int g = 0; g < FSR_G2; g++) {
        int k = g * 2;
        fsr_combine_block(dst_row + (size_t)(g * 2 + 0) * FBLK,
                          fsr_tp0(k), fsr_tp1(k), relu, 0);
        fsr_combine_block(dst_row + (size_t)(g * 2 + 1) * FBLK,
                          fsr_tp0(k + 1), fsr_tp1(k + 1), relu, 0);
    }
}

static void fsr_l2_f_row(uint8_t *e0_slot, const uint8_t *m2_row,
                         const uint8_t *d0_slot) {
    fsr_hmx_lock();
    const uint8_t *wp = VT_WPTR(FSR_W_L2F_OB0_W);
    for (int g = 0; g < FSR_G2; g++) {
        sr_clracc();
        sr_mac((void *)(m2_row + (size_t)(g * 2 + 0) * FBLK), ACT_CTRL(1),
               (void *)(wp + 0 * FWT), WGT_CTRL(1));
        sr_mac((void *)(m2_row + (size_t)(g * 2 + 1) * FBLK), ACT_CTRL(1),
               (void *)(wp + 1 * FWT), WGT_CTRL(1));
        sr_mac((void *)(d0_slot + (size_t)(g * 3 + 1) * FBLK), ACT_CTRL(1),
               (void *)(wp + 2 * FWT), WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L2F_OB0_B0, FSR_W_L2F_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    fsr_combine_shifts_row(e0_slot, FSR_G2, 1);
    fsr_sync();
}

static void fsr_l3_f_row(uint8_t *z3_row, const uint8_t *m2_row,
                         const uint8_t *e0_slot) {
    fsr_hmx_lock();
    const uint8_t *wp = VT_WPTR(FSR_W_L3F_OB0_W);
    for (int g = 0; g < FSR_G2; g++) {
        const uint8_t *eb = e0_slot + (size_t)(g * 3 + 1) * FBLK;
        sr_clracc();
        sr_mac((void *)(m2_row + (size_t)(g * 2 + 0) * FBLK), ACT_CTRL(1),
               (void *)(wp + 0 * FWT), WGT_CTRL(1));
        sr_mac((void *)(m2_row + (size_t)(g * 2 + 1) * FBLK), ACT_CTRL(1),
               (void *)(wp + 1 * FWT), WGT_CTRL(1));
        sr_mac((void *)eb, ACT_CTRL(1), (void *)(wp + 2 * FWT), WGT_CTRL(1));
        sr_mac((void *)eb, ACT_CTRL(1), (void *)(wp + 3 * FWT), WGT_CTRL(1));
        fsr_dual_convert_to(fsr_tp0(g), fsr_tp1(g),
                            FSR_W_L3F_OB0_B0, FSR_W_L3F_OB0_B1);
    }
    fsr_sync();
    fsr_hmx_unlock();
    for (int g = 0; g < FSR_G2; g++)
        fsr_combine_block(z3_row + (size_t)g * FBLK, fsr_tp0(g), fsr_tp1(g), 0, 0);
    fsr_sync();
}

typedef struct { HVX_Vector v0, v1, v2, v3; } fsr_v4;
static inline HVX_Vector fsr_d2(HVX_Vector x) {
    return Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(x));
}
static inline HVX_Vector fsr_sh32lo(HVX_Vector va, HVX_Vector vb) {
    u8x128 A=(u8x128)va, B=(u8x128)vb;
    return (HVX_Vector)__builtin_shufflevector(A,B,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}
static inline HVX_Vector fsr_sh32hi(HVX_Vector va, HVX_Vector vb) {
    u8x128 A=(u8x128)va, B=(u8x128)vb;
    return (HVX_Vector)__builtin_shufflevector(A,B,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255);
}
static inline HVX_Vector fsr_sh64lo(HVX_Vector va, HVX_Vector vb) {
    u8x128 A=(u8x128)va, B=(u8x128)vb;
    return (HVX_Vector)__builtin_shufflevector(A,B,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191);
}
static inline HVX_Vector fsr_sh64hi(HVX_Vector va, HVX_Vector vb) {
    u8x128 A=(u8x128)va, B=(u8x128)vb;
    return (HVX_Vector)__builtin_shufflevector(A,B,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255);
}
static inline fsr_v4 fsr_pack4(HVX_Vector va, HVX_Vector vb, HVX_Vector vc, HVX_Vector vd) {
    HVX_Vector A = fsr_d2(va), B = fsr_d2(vb), C = fsr_d2(vc), D = fsr_d2(vd);
    HVX_Vector Plo = fsr_sh32lo(A, B), Phi = fsr_sh32hi(A, B);
    HVX_Vector Qlo = fsr_sh32lo(C, D), Qhi = fsr_sh32hi(C, D);
    fsr_v4 o;
    o.v0 = fsr_sh64lo(Plo, Qlo);
    o.v1 = fsr_sh64hi(Plo, Qlo);
    o.v2 = fsr_sh64lo(Phi, Qhi);
    o.v3 = fsr_sh64hi(Phi, Qhi);
    return o;
}

static void fsr_l3_up_row(uint8_t *out, int Y, const uint8_t *z3_row,
                          const uint8_t *cr0, const uint8_t *cr1) {
    fsr_hmx_lock();
    uint32_t buf = (uint32_t)Y & 1u;
    uint8_t *frow0 = VT_PTR(buf ? WO_FINAL_ROW2 : WO_FINAL_ROW);
    uint8_t *frow1 = frow0 + WO_FINAL_ROW_BYTES;
    for (int g = 0; g < FSR_G2; g++) {
        const uint8_t *zblk = z3_row + (size_t)g * FBLK;
        for (int ob = 0; ob < 2; ob++) {
            uint32_t woff = ob ? FSR_W_L3UP_OB1_W : FSR_W_L3UP_OB0_W;
            uint32_t b0 = ob ? FSR_W_L3UP_OB1_B0 : FSR_W_L3UP_OB0_B0;
            uint32_t b1 = ob ? FSR_W_L3UP_OB1_B1 : FSR_W_L3UP_OB0_B1;
            const uint8_t *wp = VT_WPTR(woff);
            const uint8_t *rblk = (ob ? cr1 : cr0) + (size_t)g * FBLK;
            sr_clracc();
            sr_mac((void *)zblk, ACT_CTRL(1), (void *)wp, WGT_CTRL(1));
            sr_mac((void *)rblk, ACT_CTRL(1), (void *)(wp + 1 * FWT), WGT_CTRL(1));
            sr_mac((void *)rblk, ACT_CTRL(1), (void *)(wp + 2 * FWT), WGT_CTRL(1));
            sr_mac((void *)rblk, ACT_CTRL(1), (void *)(wp + 3 * FWT), WGT_CTRL(1));
            int k = g * 2 + ob;
            fsr_dual_convert_to(fsr_tp0(k), fsr_tp1(k), b0, b1);
        }
    }
    fsr_sync();
    fsr_hmx_unlock();
    HVX_Vector v80 = Q6_V_vsplat_R(0x80808080);
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101);
    HVX_Vector vzero = Q6_V_vzero();
    for (int g = 0; g < FSR_G2; g++) {
        for (int ob = 0; ob < 2; ob++) {
            int k = g * 2 + ob;
            const HVX_Vector *y0 = (const HVX_Vector *)fsr_tp0(k);
            const HVX_Vector *y1 = (const HVX_Vector *)fsr_tp1(k);
            uint8_t *dstrow = ob == 0 ? frow0 : frow1;
            int wmax = (g == FSR_G2 - 1) ? FC.last_wmax : 16;
            for (int m = 0; m < 4; m++) {
                HVX_Vector c0, c1, c2, c3;
                {
                    int base = 4 * m;
                    HVX_Vector a0 = y0[base + 0], b0 = y1[base + 0];
                    HVX_Vector a1 = y0[base + 1], b1 = y1[base + 1];
                    HVX_Vector a2 = y0[base + 2], b2 = y1[base + 2];
                    HVX_Vector a3 = y0[base + 3], b3 = y1[base + 3];
                    HVX_VectorPred t0 = Q6_Q_vcmp_gt_VubVub(b0, a0);
                    HVX_VectorPred t1 = Q6_Q_vcmp_gt_VubVub(b1, a1);
                    HVX_VectorPred t2 = Q6_Q_vcmp_gt_VubVub(b2, a2);
                    HVX_VectorPred t3 = Q6_Q_vcmp_gt_VubVub(b3, a3);
                    c0 = Q6_Vub_vadd_VubVub_sat(a0, Q6_V_vmux_QVV(t0, Q6_V_vand_VV(a0, v1), vzero));
                    c1 = Q6_Vub_vadd_VubVub_sat(a1, Q6_V_vmux_QVV(t1, Q6_V_vand_VV(a1, v1), vzero));
                    c2 = Q6_Vub_vadd_VubVub_sat(a2, Q6_V_vmux_QVV(t2, Q6_V_vand_VV(a2, v1), vzero));
                    c3 = Q6_Vub_vadd_VubVub_sat(a3, Q6_V_vmux_QVV(t3, Q6_V_vand_VV(a3, v1), vzero));
                }
                HVX_Vector *d = (HVX_Vector *)(dstrow + (size_t)g * 2048);
                fsr_v4 pk = fsr_pack4(c0, c1, c2, c3);
                d[m] = Q6_V_vxor_VV(pk.v0, v80);
                if (wmax > 4)
                    d[m + 4] = Q6_V_vxor_VV(pk.v1, v80);
                if (wmax > 8) {
                    d[m + 8] = Q6_V_vxor_VV(pk.v2, v80);
                    d[m + 12] = Q6_V_vxor_VV(pk.v3, v80);
                }
            }
        }
    }
    fsr_sync();
    uint32_t *ust = (uint32_t *)VT_PTR(WO_UP_STATE);
    if (ust[0])
        fsr_dma_wait();
    fsr_dma_issue(0, (uint32_t)(uintptr_t)frow0,
                  (uint32_t)(uintptr_t)(out + (size_t)(2 * Y) * FSR_W * 16),
                  2u * WO_FINAL_ROW_BYTES);
    ust[0] = 1;
}

static void fsr_lowres_step(uint8_t *out, int t, int Y0, int Y1, uint64_t *dbg) {
    uint8_t *c2_row = VT_PTR(WO_C2_ROW);
    uint8_t *m2_row = VT_PTR(WO_M2_ROW);
    uint64_t t1;
    int Ye0 = Y0 > 0 ? Y0 - 1 : 0;
    int Ye1 = Y1 < FSR_H2 ? Y1 : FSR_H2 - 1;
    if (t >= Ye0 + 1 && t <= Ye1 + 1) {
        int y = t - 1;
        fsr_mark_row((uint32_t)(y + 1000), 0x50);
        t1 = ocdsp_read_pcycle();
        fsr_3x3_row(c2_row, fsr_d0_ptr(t - 2), fsr_d0_ptr(t - 1), fsr_d0_ptr(t),
                    fsr_d0_ptr(y),
                    FSR_W_L2C3_OB0_W, FSR_W_L2C3_OB0_B0, FSR_W_L2C3_OB0_B1);
        dbg[5] += ocdsp_read_pcycle() - t1;
        fsr_mark_row((uint32_t)(y + 1000), 0x51);
        t1 = ocdsp_read_pcycle();
        fsr_1x1_2out_row(m2_row, c2_row,
                         FSR_W_L2E_OB0_W, FSR_W_L2E_OB0_B0, FSR_W_L2E_OB0_B1,
                         FSR_W_L2E_OB1_W, FSR_W_L2E_OB1_B0, FSR_W_L2E_OB1_B1, 1);
        fsr_l2_f_row(fsr_e0_slot(y), m2_row, fsr_d0_ptr(y));
        dbg[6] += ocdsp_read_pcycle() - t1;
        fsr_mark_row((uint32_t)(y + 1000), 0x52);
    }
    if (t >= Y0 + 2 && t <= Y1 + 1) {
        int y = t - 2;
        fsr_mark_row((uint32_t)(y + 2000), 0x60);
        t1 = ocdsp_read_pcycle();
        fsr_3x3_row(c2_row, fsr_e0_ptr(t - 3), fsr_e0_ptr(t - 2), fsr_e0_ptr(t - 1),
                    fsr_e0_ptr(y),
                    FSR_W_L3C3_OB0_W, FSR_W_L3C3_OB0_B0, FSR_W_L3C3_OB0_B1);
        dbg[5] += ocdsp_read_pcycle() - t1;
        fsr_mark_row((uint32_t)(y + 2000), 0x61);
        t1 = ocdsp_read_pcycle();
        fsr_1x1_2out_row(m2_row, c2_row,
                         FSR_W_L3E_OB0_W, FSR_W_L3E_OB0_B0, FSR_W_L3E_OB0_B1,
                         FSR_W_L3E_OB1_W, FSR_W_L3E_OB1_B0, FSR_W_L3E_OB1_B1, 1);
        fsr_l3_f_row(c2_row, m2_row, fsr_e0_ptr(y));
        dbg[6] += ocdsp_read_pcycle() - t1;
        fsr_mark_row((uint32_t)(y + 2000), 0x62);
        t1 = ocdsp_read_pcycle();
        fsr_l3_up_row(out, y, c2_row, fsr_r_row(y, 0), fsr_r_row(y, 1));
        dbg[7] += ocdsp_read_pcycle() - t1;
        fsr_mark_row((uint32_t)(y + 2000), 0x63);
    }
}

static void fsr_fused_band(uint8_t *out, const uint8_t *in, int Y0, int Y1,
                           uint64_t *dbg) {
    uint8_t *zero = VT_PTR(WO_ZERO_G);
    uint8_t *ring = VT_PTR(WO_FULL_RING);
    uint8_t *h1_row = VT_PTR(WO_H1_ROW);
    uint8_t *m1_row = VT_PTR(WO_M1_ROW);
    uint64_t ti = 0, tc = 0, te = 0, tf = 0, td = 0, t1;
    uint64_t ldbg[8] = {0};
    fsr_mark(0x20);
    uint32_t *ust = (uint32_t *)VT_PTR(WO_UP_STATE);
    ust[0] = 0;
    fsr_fill_vec(zero, FZERO, 3u * FBLK);
    fsr_fill_vec(m1_row + (size_t)FSR_G * FBLK, FZERO, FBLK);
    fsr_mark(0x21);
    int Yd0 = Y0 - 2; if (Yd0 < 0) Yd0 = 0;
    int Yd1 = Y1 + 1; if (Yd1 >= FSR_H2) Yd1 = FSR_H2 - 1;
    int cy0 = 2 * Yd0;
    int cy1 = 2 * Yd1 + 1;
    t1 = ocdsp_read_pcycle();
    if (cy0 > 0)
        fsr_load_input_row(ring + (size_t)((cy0 - 1) % 3) * WO_FULL_ROW_BYTES,
                           in, cy0 - 1, 0);
    fsr_load_input_row(ring + (size_t)(cy0 % 3) * WO_FULL_ROW_BYTES, in, cy0, 0);
    if (cy0 + 1 < FSR_H)
        fsr_load_input_row(ring + (size_t)((cy0 + 1) % 3) * WO_FULL_ROW_BYTES,
                           in, cy0 + 1, 0);
    fsr_sync();
    ti += ocdsp_read_pcycle() - t1;
    fsr_mark_row((uint32_t)cy0, 0x22);
    for (int y = cy0; y <= cy1; y++) {
        const uint8_t *rows[3];
        rows[0] = y > 0 ? ring + (size_t)((y - 1) % 3) * WO_FULL_ROW_BYTES : zero;
        rows[1] = ring + (size_t)(y % 3) * WO_FULL_ROW_BYTES;
        rows[2] = y + 1 < FSR_H ? ring + (size_t)((y + 1) % 3) * WO_FULL_ROW_BYTES : zero;

        fsr_mark_row((uint32_t)y, 0x44);
        t1 = ocdsp_read_pcycle();
        fsr_l1_c3_row(h1_row, rows[0], rows[1], rows[2]);
        tc += ocdsp_read_pcycle() - t1;

        int ny = y + 2;
        int have_next = (ny <= cy1 + 1) && (ny < FSR_H);
        if (have_next) {
            if (ust[0]) { fsr_dma_wait(); ust[0] = 0; }
            t1 = ocdsp_read_pcycle();
            fsr_input_dma_start(in, ny);
            ti += ocdsp_read_pcycle() - t1;
        }

        fsr_mark_row((uint32_t)y, 0x45);
        t1 = ocdsp_read_pcycle();
        fsr_l1_e_row(m1_row, h1_row);
        te += ocdsp_read_pcycle() - t1;

        fsr_mark_row((uint32_t)y, 0x46);
        t1 = ocdsp_read_pcycle();
        int Y = y >> 1;
        uint8_t *cr = fsr_r_row(Y, y & 1);
        fsr_l1_f_row(m1_row, m1_row, rows[1], cr);
        tf += ocdsp_read_pcycle() - t1;

        if (have_next) {
            t1 = ocdsp_read_pcycle();
            fsr_dma_wait();
            fsr_sync();
            fsr_mark_row((uint32_t)ny, 0x42);
            fsr_input_pack_row(ring + (size_t)(ny % 3) * WO_FULL_ROW_BYTES, ny);
            ti += ocdsp_read_pcycle() - t1;
        }

        if (y & 1) {
            fsr_mark_row((uint32_t)Y, 0x47);
            t1 = ocdsp_read_pcycle();
            fsr_l1_d_ring(fsr_d0_slot(Y), fsr_r_row(Y, 0), fsr_r_row(Y, 1));
            td += ocdsp_read_pcycle() - t1;
            fsr_mark_row((uint32_t)Y, 0x48);
            fsr_lowres_step(out, Y, Y0, Y1, ldbg);
            fsr_mark_row((uint32_t)Y, 0x49);
        }
    }
    fsr_mark(0x4a);
    int t_end = Y1 + 1;
    for (int t = Yd1 + 1; t <= t_end; t++)
        fsr_lowres_step(out, t, Y0, Y1, ldbg);
    if (ust[0]) {
        fsr_dma_wait();
        ust[0] = 0;
    }
    dbg[0] += ti / 1402ULL; dbg[1] += tc / 1402ULL; dbg[2] += te / 1402ULL;
    dbg[3] += tf / 1402ULL; dbg[4] += td / 1402ULL;
    dbg[5] += ldbg[5] / 1402ULL; dbg[6] += ldbg[6] / 1402ULL; dbg[7] += ldbg[7] / 1402ULL;
    fsr_mark(0x4b);
}

uint32_t fsr_lite_setup(struct ocdsp_fsr_call *c) {
    if (!c || !c->in || !c->w || !c->out || !c->scratch)
        return 0xfe000001u;
    if (c->w_len < FSR_WBYTES)
        return 0xfe000002u;
    if (c->scratch_len < FSR_SCRATCH_BYTES)
        return 0xfe000003u;
    if (c->w_len & 127u)
        return 0xfe000004u;
    if (c->in_len == 1280u * 720u * 16u && c->out_len >= 1280u * 720u * 16u) {
        FC.W = 1280; FC.H = 720; FC.G = 20;
        FC.W2 = 640; FC.H2 = 360; FC.G2 = 10; FC.last_wmax = 16;
        FC.edges[0] = 0; FC.edges[1] = 90; FC.edges[2] = 180; FC.edges[3] = 270; FC.edges[4] = 360;
    } else if (c->in_len == 960u * 540u * 16u && c->out_len >= 960u * 540u * 16u) {
        FC.W = 960; FC.H = 540; FC.G = 15;
        FC.W2 = 480; FC.H2 = 270; FC.G2 = 8; FC.last_wmax = 8;
        FC.edges[0] = 0; FC.edges[1] = 68; FC.edges[2] = 135; FC.edges[3] = 202; FC.edges[4] = 270;
    } else {
        return 0xfe000005u;
    }
    FC.full_row_b    = (uint32_t)(FC.G * 3 * FBLK);
    FC.half_row_b    = (uint32_t)(FC.G2 * 3 * FBLK);
    FC.compact_row_b = (uint32_t)(FC.G2 * FBLK);
    FC.final_row_b   = (uint32_t)(FC.W * 16);
    FC.wo_h1         = 3u * FC.full_row_b;
    FC.wo_m1         = FC.wo_h1 + (uint32_t)FC.G * FBLK;
    FC.wo_tp         = FC.wo_m1 + (uint32_t)(FC.G + 1) * FBLK;
    FC.wo_zero       = FC.wo_tp + (uint32_t)(2 * FC.G) * FBLK;
    FC.wo_r          = FC.wo_zero + 3u * FBLK;
    FC.wo_d0         = FC.wo_r + 6u * FC.compact_row_b;
    FC.wo_e0         = FC.wo_d0 + 3u * FC.half_row_b;
    FC.wo_c2         = FC.wo_e0 + 3u * FC.half_row_b;
    FC.wo_m2         = FC.wo_c2 + FC.compact_row_b;
    FC.wo_final      = FC.wo_m2 + 2u * FC.compact_row_b;
    FC.wo_tmp_log    = FC.wo_final + 2u * FC.final_row_b;
    uint32_t log_pad = (FC.final_row_b + 4095u) & ~4095u;
    FC.wo_final2     = FC.wo_tmp_log + log_pad;
    FC.wo_up_st      = FC.wo_final2 + 2u * FC.final_row_b;
    if (FC.wo_up_st + 128u > FSR_VT_STRIDE)
        return 0xfe000006u;
    struct fsr_shared *sh = fsr_sh();
    sh->in_ptr = (uint32_t)(uintptr_t)c->in;
    sh->w_ptr = (uint32_t)(uintptr_t)c->w;
    sh->out_ptr = (uint32_t)(uintptr_t)c->out;
    sh->scratch_ptr = (uint32_t)(uintptr_t)c->scratch;
    sh->w_len = c->w_len;
    sh->scratch_len = c->scratch_len;
    sh->flags = c->flags;
    *fsr_lock() = 0;
    for (int i = 0; i < 4; i++) {
        sh->state[i] = 0; sh->row[i] = 0; sh->sub[i] = 0;
        sh->lockst[i] = 0; sh->dma[i] = 0; sh->t0[i] = 0;
    }
    sh->state[0] = 0x10; /* T0 in setup */
    asm volatile("syncht" ::: "memory");
    fsr_copy_vec(VT_WPTR(0), c->w, (int)c->w_len);
    fsr_sync();
    asm volatile("syncht" ::: "memory");
    return 0;
}

void fsr_lite_run_t0(struct ocdsp_fsr_call *c) {
#if FSR_TRACE
    struct fsr_shared *sh = fsr_sh();
    sh->state[0] = 0x11;
#endif
    uint64_t t = fsr_us();
    uint64_t dbg[8] = {0};
    int Y0 = 0, Y1 = FC.edges[1];
    fsr_fused_band(c->out, c->in, Y0, Y1, dbg);
#if FSR_TRACE
    sh->state[0] = 0x12;
#endif
    for (int i = 0; i < 8; i++)
        c->phases[i] = dbg[i];
    c->usecs = fsr_us() - t;
    c->err = 0;
}

void fsr_lite_worker(uint32_t htid) {
    struct fsr_shared *sh = fsr_sh();
#if FSR_TRACE
    if (htid < 4) sh->state[htid] = 0x30;
#endif
    const uint8_t *in = (const uint8_t *)(uintptr_t)sh->in_ptr;
    uint8_t *out = (uint8_t *)(uintptr_t)sh->out_ptr;
    uint32_t bi = htid < 4u ? htid : 3u;
    int Y0 = FC.edges[bi];
    int Y1 = FC.edges[bi + 1u];
    uint64_t dbg[8] = {0};
    fsr_fused_band(out, in, Y0, Y1, dbg);
    asm volatile("syncht" ::: "memory");
#if FSR_TRACE
    if (htid < 4) sh->state[htid] = 0x3f;
#endif
}

void fsr_worker_arrive(uint32_t htid, uint32_t stage) {
#if FSR_TRACE
    struct fsr_shared *sh = fsr_sh();
    if (htid < 4) sh->state[htid] = stage;
#else
    (void)htid; (void)stage;
#endif
}

void fsr_lite_dump_debug(uint8_t *out) {
    struct fsr_shared *sh = fsr_sh();
    volatile uint32_t *d = (volatile uint32_t *)(uintptr_t)out;
    d[0] = 0x46535244u; /* FSRD */
    d[1] = sh->in_ptr; d[2] = sh->w_ptr; d[3] = sh->out_ptr;
    d[4] = sh->scratch_ptr; d[5] = sh->w_len; d[6] = sh->scratch_len;
    d[7] = sh->flags;
    for (int i = 0; i < 4; i++) {
        d[8 + i] = sh->state[i];
        d[12 + i] = sh->row[i];
        d[16 + i] = sh->sub[i];
        d[20 + i] = sh->lockst[i];
        d[24 + i] = sh->dma[i];
    }
    for (int i = 0; i < 4; i++) d[28 + i] = sh->t0[i];
    for (int i = 32; i < 36; i++) d[i] = 0;
    d[36] = *(volatile uint32_t *)(uintptr_t)0x8b904078u;
    d[37] = *(volatile uint32_t *)(uintptr_t)0x8b904054u;
    d[38] = *(volatile uint32_t *)(uintptr_t)0x8b904058u;
    d[39] = *(volatile uint32_t *)(uintptr_t)0x8b90405cu;
    d[40] = *(volatile uint32_t *)(uintptr_t)0x8b904048u;
    d[41] = *(volatile uint32_t *)(uintptr_t)0x8b90404cu;
    d[42] = *fsr_lock();
    d[43] = 0x45584321u;
}
