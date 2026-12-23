/* FP16 HMX prefill on packed Q4_K 37-vector and Q6_K 53-vector weights.
 * Weights are read directly from the caller's mapped arena and unpacked
 * 32x32 FP16 tiles on the fly into VTCM; activations are packed per token
 * with a per-token FP16 scale. No second weight copy is kept in RAM. */
#ifndef OPEN_CDSP_HMX_PREFILL_H
#define OPEN_CDSP_HMX_PREFILL_H

#include <stdint.h>
#include <stddef.h>
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "hexagon_protos.h"
extern uint64_t ocdsp_read_pcycle(void);
#define HP_DBG_ADDR 0x8cF00000u
static inline uint64_t hp_dbg_t0(void){ return ocdsp_read_pcycle(); }
static inline void hp_dbg_add(int slot, uint64_t t0){ volatile uint64_t *d=(volatile uint64_t *)(uintptr_t)HP_DBG_ADDR; d[slot] += ocdsp_read_pcycle() - t0; }
static inline void hp_dbg_cnt(int slot){ volatile uint64_t *d=(volatile uint64_t *)(uintptr_t)HP_DBG_ADDR; d[slot] += 1; }
static inline void hp_dbg_addv(int slot, uint64_t v){ volatile uint64_t *d=(volatile uint64_t *)(uintptr_t)HP_DBG_ADDR; d[slot] += v; }

/* VTCM map (8 MB, 0x31000000..0x31800000). */
#define HP_BIAS_BASE    0x31000000u /* 32x0x00003c00 + 32x0 */
#define HP_SCALAR_BASE  0x31000800u /* float scale[512] */
#define HP_INV_BASE     0x31001000u /* float inv_scale[512] */
#define HP_INJ_BASE     0x31001800u /* inject output staging, 4 KB */
#define HP_HOUT_BASE    0x31004000u /* HMX raw output tiles, 32 KB */
#define HP_YROW_BASE    0x3100C000u /* FP32 row-tile staging, 64 KB */
#define HP_SCALEV_BASE  0x3101C000u /* splatted scale vectors, 64 KB */
#define HP_SCALEH_BASE  0x3102C000u /* pair HF scales (even/odd halfwords), 16 KB */
#define HP_NORMW_BASE   0x31030000u /* HC super norm weight, 32 KB */
#define HP_WP0_BASE     0x31600000u /* packed weight DMA bank 0, 512 KB */
#define HP_WP1_BASE     0x31680000u /* packed weight DMA bank 1, 512 KB */
#define HP_WU_BASE      0x310C0000u /* unpacked FP16 weight tiles, 1 MB */
#define HP_WU2_BASE     0x31140000u /* second half of unpacked bank */
#define HP_TASK_BASE    0x3103E000u /* uncached worker task descriptors */
#define HP_SP_RAW_BASE  0x31700000u /* HC super raw outputs: 256 tiles, 512 KB */
#define HP_ACT_BASE     0x31200000u /* FP16 activation tiles, up to 4 MB */
#define HP_XSTAGE_BASE  0x31600000u /* FP32 token-block staging, 1 MB */
#define HP_DI_BASE      0x31700000u /* HC di token-major output, max 288*256*4 */
#define HP_RANK_BASE    0x31780000u /* HC rank token-major output, max 256*256*4 */

/* HC super up-projection phase reuses the low banks and the freed ACT area. */
#define HP_SP_RANK_BASE 0x31040000u /* rank FP16 activation, max 128 KB */
#define HP_SP_MIX_BASE  0x31060000u /* mixed FP32 token block, 256 KB */
#define HP_SP_WP0_BASE  0x310A0000u /* packed up-weight DMA bank 0, 256 KB */
#define HP_SP_WP1_BASE  0x310E0000u /* packed up-weight DMA bank 1, 256 KB */
#define HP_SP_UPW_BASE  0x31200000u /* all unlocked FP16 up weights, 4 MB */
#define HP_SP_UPB_BASE  0x31600000u /* 32-token up output FP32, 1 MB */
#define HP_SP_XNB_BASE  0x31600000u /* 32-token normalized X FP32, 1 MB */

#define HP_MAX_TOKENS   256u
#define HP_WP_BANK_BYTES 0x80000u
#define HP_WU_BANK_BYTES 0x100000u

/* HVX vlut16 table: exact FP16 encodings of unsigned nibble 0..15 in even
 * halfwords (odd halfwords are ignored by the vlut16 bank-0 lookup). */
static const uint16_t hp_q4_tab[64] __attribute__((aligned(128))) = {
    0x0000, 0, 0x3c00, 0, 0x4000, 0, 0x4200, 0,
    0x4400, 0, 0x4500, 0, 0x4600, 0, 0x4700, 0,
    0x4800, 0, 0x4880, 0, 0x4900, 0, 0x4980, 0,
    0x4a00, 0, 0x4a80, 0, 0x4b00, 0, 0x4b80, 0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};

struct hp_dma_desc { uint32_t next, cfg, src, dst; } __attribute__((aligned(64)));

static inline uint32_t hp_htid(void) {
    uint32_t t;
    asm volatile("{%0 = htid}" : "=r"(t));
    return t;
}

static inline void hp_dma_issue_raw(uint32_t src, uint32_t dst, uint32_t bytes) {
    struct hp_dma_desc *d = (struct hp_dma_desc *)(uintptr_t)(0x8b910300u + (hp_htid() << 6));
    volatile struct hp_dma_desc *vd = d;
    vd->next = 0;
    vd->cfg = (bytes & 0x00FFFFFFu) | (3u << 28);
    vd->src = src;
    vd->dst = dst;
    asm volatile("dccleaninva(%0)" :: "r"(d) : "memory");
    asm volatile("syncht" ::: "memory");
    asm volatile("dmstart(%0)" :: "r"(d) : "memory");
}
static inline void hp_dma_wait(void) {
    asm volatile("r0 = dmwait" ::: "r0", "memory");
}
static __attribute__((noinline)) void hp_dma_copy(uint32_t src, uint32_t dst, uint32_t bytes) {
    hp_dma_issue_raw(src, dst, bytes);
    hp_dma_wait();
    asm volatile("syncht" ::: "memory");
}
static inline void hp_sync(void) {
    asm volatile("syncht" ::: "memory");
}

/* ---- FP16 HMX packet sequence (same as CMD_MATMUL_Q4_HMX). ---- */
static inline void hp_hmx_clear(void) {
    asm volatile(".word 0xa6e0c013" ::: "memory"); /* mxclracc.hf */
}

static inline void hp_hmx_mulacc(uint32_t act, uint32_t wgt, uint32_t range) {
    register uint32_t r0 __asm__("r0") = act;
    register uint32_t r1 __asm__("r1") = range;
    register uint32_t r2 __asm__("r2") = wgt;
    register uint32_t r3 __asm__("r3") = range;
    asm volatile(".word 0x920041e2\n\t"  /* activation.hf = mxmem(r0,r1):deep */
                 ".word 0x9202e3ef\n\t"  /* weight.hf = mxmem(r2,r3) */
                 : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
                 :
                 : "memory");
}

static inline void hp_hmx_drain(uint32_t out, uint32_t bias) {
    register uint32_t r0 __asm__("r0") = out;
    register uint32_t r1 __asm__("r1") = 0u;
    register uint32_t r2 __asm__("r2") = bias;
    register uint32_t r3 __asm__("r3") = 0u;
    asm volatile(".word 0x9202c3fe\n\t"  /* bias = mxmem2(r2) */
                 "r3 = #2\n\t"
                 ".word 0xa6e3da10\n\t"  /* cvt.hf = acc(r3) */
                 ".word 0xa6e0c118\n\t"  /* mxmem(r0,r1) = cvt */
                 : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
                 :
                 : "memory");
}

static void hp_hmx_init_bias(void) {
    HVX_Vector one = Q6_V_vsplat_R(0x00003C00);
    HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *p = (HVX_Vector *)(uintptr_t)HP_BIAS_BASE;
    p[0] = one;
    p[1] = zero;
    hp_sync();
}

static void hp_hmx_ensure_ssr(void) {
    uint32_t ssr;
    asm volatile("{ %0 = ssr }" : "=r"(ssr));
    if ((ssr & 0x44000000u) != 0x44000000u)
        asm volatile("ssr = %0\n\tisync" :: "r"(0xe4000000u) : "memory");
}

/* Scalar positive float -> IEEE half bits (round-to-nearest, saturating).
 * Used only once per token pair during activation packing. */
static inline uint32_t hp_f32_to_f16_bits(float f) {
    union { float f; uint32_t u; } x;
    x.f = f;
    uint32_t u = x.u;
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 112;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return sign;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - e);
        uint32_t r = m >> sh;
        if ((m >> (sh - 1)) & 1u) r++;
        return sign | r;
    }
    if (e >= 31) return sign | 0x7bffu;
    uint32_t r = m + 0x1000u;
    if (r & 0x800000u) { r = 0; e++; if (e >= 31) return sign | 0x7bffu; }
    return sign | ((uint32_t)e << 10) | (r >> 13);
}

/* ---- FP16 helpers ---- */
static inline HVX_Vector hp_mul_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector hp_hf_sub_qf16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(
        Q6_Vqf16_vsub_Vqf16Vhf(a, b), Q6_V_vzero()));
}

/* ---- V73-compatible vector conversions ----
 * V73 has qfloat vconv instructions (qf32->hf/sf, sf->qf32) and integer
 * word<->sf, but not the later direct vcvt family. These helpers convert
 * two sf vectors or a u16/s16 vector to packed IEEE halfwords using only
 * V73 instructions. */
static inline HVX_Vector hp_sf_pair_to_hf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector one = Q6_V_vsplat_R(0x3f800000);
    HVX_Vector qa = Q6_Vqf32_vmpy_VsfVsf(a, one);
    HVX_Vector qb = Q6_Vqf32_vmpy_VsfVsf(b, one);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qb, qa));
}

static inline HVX_Vector hp_u16_to_hf(HVX_Vector u, int sign) {
    HVX_Vector d = Q6_Vh_vdeal_Vh(u);
    HVX_Vector s0, s1;
    if (sign) {
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(d);
        s0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p));
        s1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(p));
    } else {
        HVX_VectorPair p = Q6_Wuw_vunpack_Vuh(d);
        s0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p));
        s1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(p));
    }
    return hp_sf_pair_to_hf(s0, s1);
}

/* ---- Q4_K / Q6_K unpackers (verified on hexagon-sim). ---- */
static inline HVX_Vector hp_q4_meta(HVX_Vector wj, int hi) {
    HVX_Vector z = Q6_V_vzero();
    if (hi) wj = Q6_Vuw_vlsr_VuwR(wj, 16);
    HVX_Vector p16 = Q6_Vh_vpacke_VwVw(z, wj);
    HVX_Vector u = Q6_V_lo_W(Q6_Wh_vunpack_Vb(p16));
    return hp_u16_to_hf(u, 0);
}

static inline HVX_Vector hp_q4_pair_sf(HVX_Vector qv, HVX_Vector sc_sf, HVX_Vector mn_sf) {
    HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    HVX_VectorPair qp = Q6_Wqf32_vmpy_VhfVhf(qv, one_hf);
    HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qp));
    HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qp));
    HVX_Vector r0 = Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f0, sc_sf), mn_sf);
    HVX_Vector r1 = Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(f1, sc_sf), mn_sf);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
}

static __attribute__((noinline)) void hp_unpack_q4_block(const uint8_t *wp, uint8_t *out) {
    const HVX_Vector *w = (const HVX_Vector *)(const void *)wp;
    HVX_Vector table = *(const HVX_Vector *)(const void *)hp_q4_tab;
    HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector m03 = Q6_V_vsplat_R(0xff0000ffu);
    HVX_Vector m1 = Q6_V_vsplat_R(0x0000ff00u);
    HVX_Vector m2 = Q6_V_vsplat_R(0x00ff0000u);
    HVX_Vector w0 = w[0];
#pragma clang loop unroll(disable)
    for (int j = 0; j < 4; j++) {
        HVX_Vector wj = w[1 + j];
        for (int hi = 0; hi < 2; hi++) {
            int s = j + hi * 4;
            HVX_Vector meta = hp_q4_meta(wj, hi);
            HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w0, meta);
            HVX_Vector sc_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sp));
            HVX_Vector mn_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sp));
            int g = s >> 1, h = s & 1;
            HVX_Vector *tile = (HVX_Vector *)(out + (uint32_t)s * 2048u);
#pragma clang loop unroll(disable)
            for (int q = 0; q < 8; q++) {
                HVX_Vector v = w[5 + g * 8 + q];
                if (h) v = Q6_Vub_vlsr_VubR(v, 4);
                v = Q6_V_vand_VV(v, mask0f);
                HVX_Vector b = Q6_V_vor_VV(Q6_V_vand_VV(v, m03),
                    Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(v, m2), 8),
                                 Q6_Vw_vasl_VwR(Q6_V_vand_VV(v, m1), 8)));
                HVX_VectorPair lk = Q6_Wh_vlut16_VbVhR(b, table, 0);
                tile[2 * q] = hp_q4_pair_sf(Q6_V_lo_W(lk), sc_sf, mn_sf);
                tile[2 * q + 1] = hp_q4_pair_sf(Q6_V_hi_W(lk), sc_sf, mn_sf);
            }
        }
    }
}

/* Returns the FP32 per-row scale d*sc for this 8-bit scale lane. */
static inline HVX_Vector hp_q6_scale(HVX_Vector meta, HVX_Vector d_f32, int lane) {
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector m = meta;
    if (lane) m = Q6_Vuw_vlsr_VuwR(m, (uint32_t)lane * 8u);
    HVX_Vector p16 = Q6_Vh_vpacke_VwVw(z, m);
    HVX_Vector u = Q6_V_lo_W(Q6_Wh_vunpack_Vb(p16));
    HVX_Vector s = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(u, 8), 8);
    HVX_Vector sh = hp_u16_to_hf(s, 1);
    HVX_VectorPair dup = Q6_Wh_vshuffoe_VhVh(sh, sh);
    HVX_Vector sc_pair = Q6_V_lo_W(dup);
    HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    HVX_VectorPair sfp = Q6_Wqf32_vmpy_VhfVhf(sc_pair, one_hf);
    HVX_Vector sc_f = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sfp));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_f32, sc_f));
}

/* Build one 64x FP16 tile pair directly in the FP32 domain: only the final
 * conversion rounds to FP16, avoiding qf16 double rounding. */
static inline HVX_Vector hp_q6_values(HVX_Vector qv, HVX_Vector scale_sf, int high16) {
    HVX_Vector z = Q6_V_vzero();
    if (high16) qv = Q6_Vuw_vlsr_VuwR(qv, 16);
    HVX_Vector p16 = Q6_Vh_vpacke_VwVw(z, qv);
    HVX_Vector u = Q6_V_lo_W(Q6_Wh_vunpack_Vb(p16));
    HVX_Vector d = Q6_Vh_vdeal_Vh(u);
    HVX_VectorPair p = Q6_Wuw_vunpack_Vuh(d);
    HVX_Vector q32w = Q6_V_vsplat_R(32);
    HVX_Vector f0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(p), q32w));
    HVX_Vector f1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(p), q32w));
    HVX_Vector r0 = Q6_Vqf32_vmpy_VsfVsf(f0, scale_sf);
    HVX_Vector r1 = Q6_Vqf32_vmpy_VsfVsf(f1, scale_sf);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
}

static __attribute__((noinline)) void hp_unpack_q6_block(const uint8_t *wp, uint8_t *out) {
    const HVX_Vector *w = (const HVX_Vector *)(const void *)wp;
    HVX_Vector d_f32 = w[0];
    HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector m30 = Q6_V_vsplat_R(0x30303030);
#pragma clang loop unroll(disable)
    for (int j = 0; j < 16; j++) {
        HVX_Vector meta = w[1 + (j >> 2)];
        HVX_Vector scale = hp_q6_scale(meta, d_f32, j & 3);
        HVX_Vector *tile = (HVX_Vector *)(out + (uint32_t)(j >> 1) * 2048u);
        int p = j >> 1, g = j >> 2, sh = (j & 3) * 2;
#pragma clang loop unroll(disable)
        for (int kv = 0; kv < 4; kv++) {
            HVX_Vector ql = w[5 + p * 4 + kv];
            if (j & 1) ql = Q6_Vub_vlsr_VubR(ql, 4);
            ql = Q6_V_vand_VV(ql, mask0f);
            HVX_Vector qh = w[37 + g * 4 + kv];
            HVX_Vector hi;
            if (sh == 0) hi = Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 4), m30);
            else if (sh == 2) hi = Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 2), m30);
            else if (sh == 4) hi = Q6_V_vand_VV(qh, m30);
            else hi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh, 2), m30);
            HVX_Vector qv = Q6_V_vor_VV(ql, hi);
            int kp = ((j & 1) * 8) + 2 * kv;
            tile[kp] = hp_q6_values(qv, scale, 0);
            tile[kp + 1] = hp_q6_values(qv, scale, 1);
        }
    }
}

struct hp_unpack_task {
    uint32_t packed, out, kblocks, tiles, fmt, tid;
};

static void hp_unpack_worker(void *arg) {
    const struct hp_unpack_task *t = (const struct hp_unpack_task *)arg;
    const uint32_t vecs = t->fmt ? 53u : 37u;
    const uint32_t total = t->tiles * t->kblocks;
    const uint8_t *packed = (const uint8_t *)(uintptr_t)t->packed;
    uint8_t *out = (uint8_t *)(uintptr_t)t->out;
#pragma clang loop unroll(disable)
    for (uint32_t bi = t->tid; bi < total; bi += 4u) {
        uint32_t tile = bi / t->kblocks;
        uint32_t bb = bi - tile * t->kblocks;
        const uint8_t *src = packed + (size_t)bi * (size_t)vecs * 128u;
        uint8_t *dst = out + (size_t)bi * 16384u;
        (void)tile;
        if (t->fmt) hp_unpack_q6_block(src, dst);
        else hp_unpack_q4_block(src, dst);
    }
}

/* Unpack tiles*kblocks blocks (each 256 K values x 32 rows) from packed VTCM
 * into unpacked FP16 tile stream at out. Four threads split the blocks. */
static void hp_unpack_par(uint32_t packed, uint32_t out, uint32_t kblocks,
                          uint32_t tiles, uint32_t fmt) {
    struct hp_unpack_task tasks[4];
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; i++)
        tasks[i] = (struct hp_unpack_task){packed, out, kblocks, tiles, fmt, (uint32_t)i};
    for (int i = 1; i < 4; i++) ocdsp_spawn_worker(i - 1, hp_unpack_worker, &tasks[i]);
    hp_unpack_worker(&tasks[0]);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* ---- Activation packing with per-token FP16 scales ---- */
struct hp_scale_task {
    const float *x;
    uint32_t nvalid, cols, tb, tid;
};

static void hp_scale_worker(void *arg) {
    const struct hp_scale_task *t = (const struct hp_scale_task *)arg;
    const uint32_t nvec = t->cols >> 5;
    HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    float mxbuf[32] __attribute__((aligned(128)));
    volatile float *scalars = (volatile float *)(uintptr_t)HP_SCALAR_BASE;
    volatile float *invs = (volatile float *)(uintptr_t)HP_INV_BASE;
    HVX_Vector *scalev = (HVX_Vector *)(uintptr_t)HP_SCALEV_BASE;
#pragma clang loop unroll(disable)
    for (uint32_t tt = t->tid; tt < t->nvalid; tt += 4u) {
        const HVX_Vector *xr = (const HVX_Vector *)(const void *)(t->x + (size_t)tt * t->cols);
        HVX_Vector vmax = Q6_V_vzero();
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector v = xr[i];
            HVX_Vector a = Q6_V_vand_VV(v, absmask);
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, a);
        }
        *(HVX_Vector *)mxbuf = vmax;
        float maxa = mxbuf[0];
        for (int i = 1; i < 32; i++) if (mxbuf[i] > maxa) maxa = mxbuf[i];
        float scale = maxa * 0.0625f;
        if (!(scale >= 1e-6f)) scale = 1e-6f;
        float inv = 1.0f / scale;
        uint32_t gt = t->tb * 32u + tt;
        scalars[gt] = scale;
        invs[gt] = inv;
        scalev[gt] = Q6_V_vsplat_R((int)f32_bits(scale));
    }
}

struct hp_pack_task {
    const float *x;
    uint32_t nvalid, cols, tb, tid;
};

static void hp_pack_worker(void *arg) {
    const struct hp_pack_task *t = (const struct hp_pack_task *)arg;
    const uint32_t kb = t->cols >> 5;
    const volatile float *invs = (const volatile float *)(uintptr_t)HP_INV_BASE;
    HVX_Vector *act = (HVX_Vector *)(uintptr_t)(HP_ACT_BASE + 0);
    (void)act;
    const uint32_t act_tb_base = HP_ACT_BASE + t->tb * kb * 2048u;
    HVX_Vector zero = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (uint32_t pair = t->tid; pair < 16u; pair += 4u) {
        uint32_t t0 = pair * 2u;
        if (t0 >= t->nvalid) break;
        uint32_t t1 = t0 + 1u;
        int has1 = t1 < t->nvalid;
        HVX_Vector vs0 = Q6_V_vsplat_R((int)f32_bits((float)invs[t->tb * 32u + t0]));
        HVX_Vector vs1 = has1 ?
            Q6_V_vsplat_R((int)f32_bits((float)invs[t->tb * 32u + t1])) : zero;
        const HVX_Vector *r0 = (const HVX_Vector *)(const void *)(t->x + (size_t)t0 * t->cols);
        const HVX_Vector *r1 = has1 ? (const HVX_Vector *)(const void *)(t->x + (size_t)t1 * t->cols) : 0;
        const volatile float *scals = (const volatile float *)(uintptr_t)HP_SCALAR_BASE;
        uint32_t gt0 = t->tb * 32u + t0;
        uint32_t h0 = hp_f32_to_f16_bits(scals[gt0]);
        uint32_t h1 = has1 ? hp_f32_to_f16_bits(scals[gt0 + 1u]) : h0;
        uint32_t gp = t->tb * 16u + pair;
        *(HVX_Vector *)(uintptr_t)(HP_SCALEH_BASE + gp * 128u) =
            Q6_V_vsplat_R((int32_t)(h0 | (h1 << 16)));
        HVX_Vector qzero = Q6_Vqf32_vmpy_VsfVsf(zero, zero);
        for (uint32_t kt = 0; kt < kb; kt++) {
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(r0[kt], vs0);
            HVX_Vector q1 = has1 ? Q6_Vqf32_vmpy_VsfVsf(r1[kt], vs1) : qzero;
            HVX_Vector h = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            *(HVX_Vector *)(uintptr_t)(act_tb_base + kt * 2048u + pair * 128u) = h;
        }
    }
}

/* Common activation block: xblock is token-major FP32 in VTCM. */
static void hp_activate_block(const float *xblock, uint32_t nvalid,
                              uint32_t cols, uint32_t tb, uint32_t act_base) {
    (void)act_base; /* packed into HP_ACT by hp_pack_worker */
    struct hp_scale_task st[4];
    struct hp_pack_task pt[4];
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; i++) {
        st[i] = (struct hp_scale_task){xblock, nvalid, cols, tb, (uint32_t)i};
        pt[i] = (struct hp_pack_task){xblock, nvalid, cols, tb, (uint32_t)i};
    }
    for (int i = 1; i < 4; i++) ocdsp_spawn_worker(i - 1, hp_scale_worker, &st[i]);
    hp_scale_worker(&st[0]);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
    for (int i = 1; i < 4; i++) ocdsp_spawn_worker(i - 1, hp_pack_worker, &pt[i]);
    hp_pack_worker(&pt[0]);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* Parallel grouped RMSNorm over all tokens of a 32-token block: four
 * workers handle the four 2048-wide stream groups for every token. */
struct hp_rms_task {
    float *x; const float *w;
    uint32_t nv, cols, eps_bits, tid;
} __attribute__((aligned(32)));
static __attribute__((noinline)) void hp_rms_worker(void *arg) {
    const struct hp_rms_task *t = (const struct hp_rms_task *)arg;
    const uint32_t per = t->cols >> 2;
    const uint32_t off = t->tid * per;
    union { uint32_t u; float f; } eu = { t->eps_bits };
    const float inv_per = 1.0f / (float)per;
    for (uint32_t tt = 0; tt < t->nv; tt++) {
        float *xx = t->x + (size_t)tt * t->cols + off;
        const float *ww = t->w + off;
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = 0; i < per; i += 32u) {
            HVX_Vector v = *(const HVX_Vector *)(xx + i);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v, v));
        }
        float x = hvx_hsum_qf32(acc) * inv_per + eu.f;
        float sc = fast_rsqrtf(x);
        sc = sc * (1.5f - 0.5f * x * sc * sc);
        HVX_Vector vs = Q6_V_vsplat_R(f32_bits(sc));
        for (uint32_t i = 0; i < per; i += 32u) {
            HVX_Vector v = *(const HVX_Vector *)(xx + i);
            HVX_Vector wv = *(const HVX_Vector *)(ww + i);
            HVX_Vector sw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(wv, vs));
            *(HVX_Vector *)(xx + i) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, sw));
        }
    }
}
static void hp_rmsnorm_parallel(float *x, const float *w, uint32_t nv,
                                uint32_t cols, uint32_t eps_bits) {
    volatile struct hp_rms_task *tasks =
        (volatile struct hp_rms_task *)(uintptr_t)HP_TASK_BASE;
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; i++) {
        tasks[i].x = x;
        tasks[i].w = w;
        tasks[i].nv = nv;
        tasks[i].cols = cols;
        tasks[i].eps_bits = eps_bits;
        tasks[i].tid = (uint32_t)i;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, hp_rms_worker,
                           (void *)(uintptr_t)(HP_TASK_BASE + (uint32_t)i * 32u));
    hp_rms_worker((void *)(uintptr_t)HP_TASK_BASE);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* Pack X from arena or VTCM. If normw != NULL, RMSNorm each token block in
 * VTCM before packing and (when writeback is set) write normalized X back to
 * the arena for the super HC mix stage. */
static int hp_activate_common(const float *xsrc, int x_is_vtcm, uint32_t nrows,
                              uint32_t cols, uint32_t act_base,
                              const float *normw, uint32_t eps_bits, int writeback) {
    if (nrows < 1u || nrows > HP_MAX_TOKENS || cols < 256u || (cols & 255u) || cols > 8192u)
        return -1;
    const uint32_t tb_count = (nrows + 31u) >> 5;
    uint64_t _at0 = hp_dbg_t0();
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        uint32_t nv = nrows - tb * 32u;
        if (nv > 32u) nv = 32u;
        const float *xblk;
        if (x_is_vtcm) {
            xblk = (const float *)(const void *)(xsrc + (size_t)tb * 32u * cols);
        } else {
            uint32_t bytes = nv * cols * 4u;
            const float *src = (const float *)(const void *)(xsrc + (size_t)tb * 32u * cols);
            hp_dma_copy((uint32_t)(uintptr_t)src, HP_XSTAGE_BASE, bytes);
            xblk = (const float *)(uintptr_t)HP_XSTAGE_BASE;
        }
        int pending_wb = 0;
        if (normw) {
            hp_rmsnorm_parallel((float *)(uintptr_t)xblk, normw, nv, cols, eps_bits);
            if (writeback) {
                const float *dst = (const float *)(const void *)(xsrc + (size_t)tb * 32u * cols);
                uint32_t bytes = nv * cols * 4u;
                hp_dma_issue_raw(HP_XSTAGE_BASE, (uint32_t)(uintptr_t)dst, bytes);
                pending_wb = 1;
            }
        }
        hp_activate_block(xblk, nv, cols, tb, act_base);
        if (pending_wb) {
            hp_dma_wait();
            hp_sync();
        }
    }
    hp_dbg_add(8, _at0);
    return 0;
}

/* Public dense activation entry: X is F32 token-major in the shared arena. */
int ocdsp_hmx_activate(const float *x, uint32_t nrows, uint32_t cols) {
    hp_hmx_init_bias();
    return hp_activate_common(x, 0, nrows, cols, HP_ACT_BASE, NULL, 0u, 0);
}

/* ---- Output conversion (HMX FP16 tile -> row-tile-major or token-major FP32).
 * Raw HMX lanes are even/odd halfwords for the token pair; HP_SCALEH holds
 * the matching pair of FP16 scales, so one qf32 HF multiply both converts to
 * FP32 and applies the per-token scale. ---- */
static __attribute__((noinline)) void hp_convert_hout(uint32_t nrows, uint32_t tb_count,
                                uint32_t row0, uint32_t stride, uint32_t dst_base,
                                int token_major, uint32_t hout_base) {
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        uint32_t base = tb << 5;
        uint32_t nv = nrows - base;
        if (nv > 32u) nv = 32u;
        const uint32_t raw_addr = hout_base + (tb << 11);
#pragma clang loop unroll(disable)
        for (uint32_t p = 0; p < 16u; p++) {
            uint32_t j0 = p << 1;
            if (j0 >= nv) break;
            const HVX_Vector raw = *(const HVX_Vector *)(uintptr_t)(raw_addr + (p << 7));
            const HVX_Vector sh = *(const HVX_Vector *)(uintptr_t)
                (HP_SCALEH_BASE + ((tb << 4) + p) * 128u);
            HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(raw, sh);
            uint32_t d0 = base + j0;
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr));
            uint32_t off0 = token_major ?
                (d0 * stride + row0) * 4u : d0 * 128u;
            *(HVX_Vector *)(uintptr_t)(dst_base + off0) = o0;
            if (j0 + 1u < nv) {
                uint32_t d1 = d0 + 1u;
                HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr));
                uint32_t off1 = token_major ?
                    (d1 * stride + row0) * 4u : d1 * 128u;
                *(HVX_Vector *)(uintptr_t)(dst_base + off1) = o1;
            }
        }
    }
}

static void hp_issue_rowtile(uint32_t act_base, uint32_t w_base, uint32_t kb,
                             uint32_t tb_count, uint32_t hout_base) {
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        hp_hmx_clear();
        uint32_t arow = act_base + tb * kb * 2048u;
        for (uint32_t ki = 0; ki < kb; ki += 32u) {
            uint32_t chunk = kb - ki > 32u ? 32u : kb - ki;
            uint32_t range = (chunk << 11) - 1u;
            hp_hmx_mulacc(arow + ki * 2048u, w_base + ki * 2048u, range);
        }
        hp_hmx_drain(hout_base + tb * 2048u, HP_BIAS_BASE);
    }
}

/* Generic dense projection. Unpacks weights group-by-group (double-buffered
 * packed DMA) and writes either token-major VTCM output or row-tile-major
 * FP32 via per-row-tile DMA to the arena. */
static int hp_proj(const void *wptr, uint32_t M, uint32_t K, uint32_t fmt,
                   uint32_t nrows, uint32_t out_arena, uint32_t out_vtcm,
                   uint32_t out_stride, int out_token_major, int out_is_vtcm) {
    if ((M & 31u) || (K & 255u) || M < 32u || M > 16384u || K < 256u || K > 8192u)
        return -1;
    const uint32_t kblocks = K >> 8;
    const uint32_t kb = K >> 5;
    const uint32_t vecs = fmt ? 53u : 37u;
    const uint32_t tile_packed = kblocks * vecs * 128u;
    const uint32_t tile_unpacked = kblocks * 8u * 2048u;
    const uint32_t rowtiles = M >> 5;
    uint32_t gmax_p = HP_WP_BANK_BYTES / tile_packed;
    uint32_t gmax_u = HP_WU_BANK_BYTES / tile_unpacked;
    uint32_t gmax = gmax_p < gmax_u ? gmax_p : gmax_u;
    if (gmax < 1u) return -1;
    if (gmax > 32u) gmax = 32u;
    const uint8_t *src = (const uint8_t *)wptr;
    const uint32_t tb_count = (nrows + 31u) >> 5;
    hp_hmx_init_bias();
    hp_hmx_ensure_ssr();
    hp_sync();

    uint64_t _pt0 = hp_dbg_t0();
    uint32_t start = 0u;
    uint32_t cnt = rowtiles < gmax ? rowtiles : gmax;
    hp_dma_copy((uint32_t)(uintptr_t)src, HP_WP0_BASE, cnt * tile_packed);
    uint32_t bank = 0u;
    while (start < rowtiles) {
        uint32_t next_start = start + cnt;
        uint32_t next_cnt = rowtiles - next_start;
        if (next_cnt > gmax) next_cnt = gmax;
        if (next_cnt) {
            hp_dma_issue_raw((uint32_t)(uintptr_t)(src + (size_t)next_start * tile_packed),
                             bank ? HP_WP0_BASE : HP_WP1_BASE,
                             next_cnt * tile_packed);
        }
        { uint64_t _ut0 = hp_dbg_t0();
        hp_unpack_par(bank ? HP_WP1_BASE : HP_WP0_BASE, HP_WU_BASE,
                      kblocks, cnt, fmt);
        uint64_t _ud = ocdsp_read_pcycle() - _ut0;
        hp_dbg_addv(1, _ud);
        hp_dbg_addv(fmt ? 21 : 22, _ud); }
        int next_inflight = next_cnt != 0;
        /* Output row-tile DMAs share the T0 DMA descriptor. */
        if (next_inflight && !out_is_vtcm) {
            hp_dma_wait();
            hp_sync();
            next_inflight = 0;
        }
        uint32_t out_bank = 0u;
        int out_pending = 0;
        uint32_t cur_hout = HP_HOUT_BASE;
        if (cnt) {
            hp_issue_rowtile(HP_ACT_BASE, HP_WU_BASE, kb, tb_count, cur_hout);
            hp_sync();
        }
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t rt = start + j;
            uint32_t dst_base = out_is_vtcm ? out_vtcm :
                (HP_YROW_BASE + (out_bank ? 0x8000u : 0u));
            uint32_t stride = out_is_vtcm ? out_stride : 32u;
            int tmaj = out_is_vtcm ? out_token_major : 0;
            if (j + 1u < cnt) {
                uint32_t nxt_hout = cur_hout == HP_HOUT_BASE ?
                    HP_HOUT_BASE + 0x4000u : HP_HOUT_BASE;
                hp_issue_rowtile(HP_ACT_BASE,
                                 HP_WU_BASE + (j + 1u) * tile_unpacked,
                                 kb, tb_count, nxt_hout);
                hp_convert_hout(nrows, tb_count, rt * 32u, stride,
                                dst_base, tmaj, cur_hout);
                hp_sync();
                cur_hout = nxt_hout;
            } else {
                hp_convert_hout(nrows, tb_count, rt * 32u, stride,
                                dst_base, tmaj, cur_hout);
                hp_sync();
            }
            if (!out_is_vtcm) {
                if (out_pending) {
                    hp_dma_wait();
                    hp_sync();
                    out_pending = 0;
                }
                hp_dma_issue_raw(dst_base, out_arena + rt * nrows * 128u,
                                 nrows * 128u);
                out_pending = 1;
                out_bank ^= 1u;
            }
        }
        if (out_pending) {
            hp_dma_wait();
            hp_sync();
            out_pending = 0;
        }
        if (next_inflight) {
            hp_dma_wait();
            hp_sync();
        }
        start = next_start;
        cnt = next_cnt;
        bank ^= 1u;
    }
    hp_sync();
    hp_dbg_add(2, _pt0);
    hp_dbg_cnt(3);
    return 0;
}

/* Public dense projection entry. Activation must have been packed by
 * ocdsp_hmx_activate. Output is row-tile-major: [row_tile][token][32] FP32. */
int ocdsp_hmx_dense(const void *wptr, uint32_t M, uint32_t K, uint32_t fmt,
                    uint32_t nrows, uint32_t y_arena) {
    if ((fmt != 0u && fmt != 9u) || nrows < 1u || nrows > HP_MAX_TOKENS)
        return -1;
    return hp_proj(wptr, M, K, fmt, nrows, y_arena, 0u, 0u, 0, 0);
}

struct hp_sp_mix_task {
    uint32_t nv, mix_scale_bits, tid, tbase;
} __attribute__((aligned(32)));
static __attribute__((noinline, section(".kernels"))) void hp_sp_mix_worker(void *arg) {
    const struct hp_sp_mix_task *t = (const struct hp_sp_mix_task *)arg;
    const uint32_t nv = t->nv, tid = t->tid, tbase = t->tbase;
    union { uint32_t u; float f; } su = { t->mix_scale_bits };
    const HVX_Vector vs = Q6_V_vsplat_R(f32_bits(su.f));
    struct hc_mix_const c;
    c.one = Q6_V_vsplat_R(f32_bits(1.f));
    c.zero = Q6_V_vzero();
    c.two = Q6_V_vsplat_R(f32_bits(2.f));
    c.sign = Q6_V_vsplat_R(0x80000000u);
    c.absmask = Q6_V_vsplat_R(0x7fffffffu);
    const HVX_Vector qzero = Q6_Vqf32_vmpy_VsfVsf(c.zero, c.zero);
    for (uint32_t fb = tid; fb < 64u; fb += 4u) {
        for (uint32_t p = 0; p < 16u; p++) {
            uint32_t i0 = p * 2u;
            if (i0 >= nv) break;
            int has1 = (i0 + 1u) < nv;
            HVX_Vector acc0 = qzero, acc1 = qzero;
            const HVX_Vector sh = *(const HVX_Vector *)(uintptr_t)
                (HP_SCALEH_BASE + (((tbase >> 1) + p) * 128u));
#pragma clang loop unroll(full)
            for (uint32_t r = 0; r < 4u; r++) {
                const HVX_Vector raw = *(const HVX_Vector *)(uintptr_t)
                    (HP_SP_RAW_BASE + ((r * 64u + fb) << 11) + (p << 7));
                HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(raw, sh);
                HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr));
                HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr));
                HVX_Vector s0 = hc_sigmoid_sf(g0, &c);
                HVX_Vector s1 = hc_sigmoid_sf(g1, &c);
                const HVX_Vector x0 = *(const HVX_Vector *)(uintptr_t)
                    (HP_SP_XNB_BASE + (i0 * 8192u + r * 2048u + fb * 32u) * 4u);
                acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(x0, s0));
                if (has1) {
                    const HVX_Vector x1 = *(const HVX_Vector *)(uintptr_t)
                        (HP_SP_XNB_BASE + ((i0 + 1u) * 8192u + r * 2048u + fb * 32u) * 4u);
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(x1, s1));
                }
            }
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(acc0), vs));
            *(HVX_Vector *)(uintptr_t)(HP_SP_MIX_BASE + (i0 * 2048u + fb * 32u) * 4u) = o0;
            if (has1) {
                HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    Q6_Vsf_equals_Vqf32(acc1), vs));
                *(HVX_Vector *)(uintptr_t)(HP_SP_MIX_BASE + ((i0 + 1u) * 2048u + fb * 32u) * 4u) = o1;
            }
        }
    }
}

/* ---- HC super up-projection: fully unpack all 8192x256 weights (4 MB) and
 * stream 32-token blocks through HMX + FP32 mix into the arena. ---- */
static int hp_hc_super_up(const void *up_w, uint32_t up_fmt53, uint32_t nrows,
                          uint32_t x_arena, uint32_t yup_arena,
                          uint32_t mix_scale_bits) {
    const uint32_t fmt = up_fmt53 ? 9u : 0u;
    const uint32_t vecs = up_fmt53 ? 53u : 37u;
    const uint32_t tile_packed = vecs * 128u; /* K=256 one 256-K block */
    const uint32_t kblocks = 1u;
    const uint32_t kb = 8u;
    const uint32_t rowtiles = 256u; /* 8192 / 32 */
    const uint32_t tb_count = (nrows + 31u) >> 5;
    const uint8_t *src = (const uint8_t *)up_w;
    uint32_t gmax = 0x40000u / tile_packed;
    if (gmax > 32u) gmax = 32u;
    hp_hmx_init_bias();
    hp_hmx_ensure_ssr();
    hp_sync();

    uint64_t _su0 = hp_dbg_t0();
    /* 1. Unpack all up weights into HP_SP_UPW_BASE (4 MB). */
    uint32_t start = 0u;
    uint32_t cnt = rowtiles < gmax ? rowtiles : gmax;
    hp_dma_copy((uint32_t)(uintptr_t)src, HP_SP_WP0_BASE, cnt * tile_packed);
    uint32_t bank = 0u;
    while (start < rowtiles) {
        uint32_t next_start = start + cnt;
        uint32_t next_cnt = rowtiles - next_start;
        if (next_cnt > gmax) next_cnt = gmax;
        if (next_cnt) {
            hp_dma_issue_raw((uint32_t)(uintptr_t)(src + (size_t)next_start * tile_packed),
                             bank ? HP_SP_WP0_BASE : HP_SP_WP1_BASE,
                             next_cnt * tile_packed);
        }
        hp_unpack_par(bank ? HP_SP_WP1_BASE : HP_SP_WP0_BASE,
                      HP_SP_UPW_BASE + start * 16384u, kblocks, cnt, fmt);
        if (next_cnt) { hp_dma_wait(); hp_sync(); }
        start = next_start;
        cnt = next_cnt;
        bank ^= 1u;
    }
    hp_dbg_add(16, _su0);
    uint64_t _su1 = hp_dbg_t0();
    const uint32_t act_tb_bytes = kb * 2048u; /* 16 KB per 32-token block */

    /* 2. Token-block outer: issue all 256 rowtile outputs into a 512 KB raw
     * buffer, then run four mix workers once for the whole block. */
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        uint32_t tbase = tb * 32u;
        uint32_t nv = nrows - tbase;
        if (nv > 32u) nv = 32u;
        uint32_t xn_bytes = nv * 8192u * 4u;
        uint64_t _hm0 = hp_dbg_t0();
        hp_dma_issue_raw(x_arena + tbase * 8192u * 4u, HP_SP_XNB_BASE, xn_bytes);
        const uint32_t abase = HP_SP_RANK_BASE + tb * act_tb_bytes;
        for (uint32_t rt = 0; rt < 256u; rt++) {
            uint32_t wbase = HP_SP_UPW_BASE + (rt << 14);
            hp_hmx_clear();
            hp_hmx_mulacc(abase, wbase, (kb << 11) - 1u);
            hp_hmx_drain(HP_SP_RAW_BASE + (rt << 11), HP_BIAS_BASE);
        }
        hp_dma_wait();
        hp_sync();
        hp_dbg_add(18, _hm0);
        uint64_t _mx0 = hp_dbg_t0();
        volatile struct hp_sp_mix_task *tasks =
            (volatile struct hp_sp_mix_task *)(uintptr_t)HP_TASK_BASE;
#pragma clang loop unroll(disable)
        for (int i = 0; i < 4; i++) {
            tasks[i].nv = nv;
            tasks[i].mix_scale_bits = mix_scale_bits;
            tasks[i].tid = (uint32_t)i;
            tasks[i].tbase = tbase;
        }
        hp_sync();
        for (int i = 1; i < 4; i++)
            ocdsp_spawn_worker(i - 1, hp_sp_mix_worker,
                               (void *)(uintptr_t)(HP_TASK_BASE + (uint32_t)i * 32u));
        hp_sp_mix_worker((void *)(uintptr_t)HP_TASK_BASE);
        for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
        hp_sync();
        hp_dbg_add(19, _mx0);
        uint64_t _md0 = hp_dbg_t0();
        hp_dma_copy(HP_SP_MIX_BASE,
                    yup_arena + tbase * 2048u * 4u, nv * 2048u * 4u);
        hp_dbg_add(20, _md0);
    }
    hp_dbg_add(17, _su1);
    return 0;
}

/* ---- Fused hyper-connection block with FP16 HMX. ---- */
int ocdsp_hmx_hc(const void *di_w, const void *up_w, uint32_t nrows,
                 uint32_t di_fmt53, uint32_t up_fmt53, int super_mode,
                 uint32_t unary, uint32_t scale_bits, uint32_t bias_bits,
                 uint32_t x_arena, uint32_t yup_arena, uint32_t yinj_arena) {
    if (nrows < 1u || nrows > HP_MAX_TOKENS) return -1;
    const uint32_t di_fmt = di_fmt53 ? 9u : 0u;
    const uint32_t up_fmt = up_fmt53 ? 9u : 0u;
    const uint32_t di_vecs = di_fmt53 ? 53u : 37u;
    const size_t di_base = 9ULL * 32ULL * di_vecs * 128ULL; /* 9 row tiles, K=8192 */
    uint32_t eps_bits = 0u, mix_scale_bits = 0u;
    hp_hmx_init_bias();
    hp_hmx_ensure_ssr();
    hp_sync();

    const float *normw = NULL;
    int writeback = 0;
    if (super_mode) {
        hp_dma_copy((uint32_t)(uintptr_t)((const uint8_t *)di_w + di_base),
                    HP_NORMW_BASE, 8192u * 4u);
        const volatile uint32_t *hdr = (const volatile uint32_t *)(const void *)
            ((const uint8_t *)di_w + di_base + 8192u * 4u);
        eps_bits = hdr[0];
        mix_scale_bits = hdr[1];
        if (hdr[2] != 4u || hdr[3] != 7u || hdr[4] != 4u) return -1;
        normw = (const float *)(uintptr_t)HP_NORMW_BASE;
        writeback = 1;
    }

    uint64_t _h0 = hp_dbg_t0();
    /* 1. Pack (and if super, normalize+write back) X into HP_ACT. */
    if (hp_activate_common((const float *)(uintptr_t)x_arena, 0, nrows, 8192u,
                           HP_ACT_BASE, normw, eps_bits, writeback)) return -1;
    hp_dbg_add(10, _h0);
    uint64_t _h1 = hp_dbg_t0();
    /* 2. di projection 8192 -> 288, token-major into HP_DI_BASE. */
    if (hp_proj(di_w, 288u, 8192u, di_fmt, nrows, 0u, HP_DI_BASE,
                288u, 1, 1)) return -1;
    hp_dbg_add(11, _h1);
    uint64_t _h2 = hp_dbg_t0();

    /* 3. Extract 4 inject columns and activate the 256-wide rank. */
    float *injt = (float *)(uintptr_t)HP_INJ_BASE;
    for (uint32_t t = 0; t < nrows; t++) {
        const float *yp = (const float *)(uintptr_t)(HP_DI_BASE + (size_t)t * 288u * 4u);
        for (uint32_t j = 0; j < 4u; j++) injt[t * 4u + j] = yp[256u + j];
        float *rank = (float *)(uintptr_t)(HP_RANK_BASE + (size_t)t * 256u * 4u);
        ocdsp_hc_activate(yp, rank, 256u, scale_bits, bias_bits, unary);
    }
    hp_sync();
    hp_dbg_add(12, _h2);
    uint64_t _h3 = hp_dbg_t0();

    /* 4. Pack rank 256-wide activation. Super uses a separate region because
     * the whole unpacked up weight set (4 MB) takes HP_ACT_BASE. */
    uint32_t rank_act_base = super_mode ? HP_SP_RANK_BASE : HP_ACT_BASE;
    /* hp_pack_worker targets HP_ACT_BASE; for super we relocate below by
     * packing into HP_ACT and then moving the small rank activation. */
    if (hp_activate_common((const float *)(uintptr_t)HP_RANK_BASE, 1, nrows, 256u,
                           HP_ACT_BASE, NULL, 0u, 0)) return -1;
    if (super_mode) {
        /* Rank activation is <=128 KB; move it out of the way of the up
         * weights. It is still hot in VTCM and only needs a short HVX copy. */
        uint32_t bytes = ((nrows + 31u) >> 5) * 8u * 2048u;
        const HVX_Vector *s = (const HVX_Vector *)(uintptr_t)HP_ACT_BASE;
        HVX_Vector *d = (HVX_Vector *)(uintptr_t)HP_SP_RANK_BASE;
        uint32_t nv = bytes >> 7;
        for (uint32_t i = 0; i < nv; i++) d[i] = s[i];
        hp_sync();
        (void)rank_act_base;
    }

    hp_dbg_add(13, _h3);
    uint64_t _h4 = hp_dbg_t0();
    /* 5. up projection 256 -> 8192. */
    if (super_mode) {
        if (hp_hc_super_up(up_w, up_fmt53, nrows, x_arena, yup_arena,
                           mix_scale_bits)) return -1;
    } else {
        if (hp_proj(up_w, 8192u, 256u, up_fmt, nrows, yup_arena, 0u,
                    0u, 0, 0)) return -1;
    }
    hp_dbg_add(14, _h4);
    /* 6. Inject output is token-major [token][4] in the arena. */
    hp_dma_copy(HP_INJ_BASE, yinj_arena, nrows * 16u);
    return 0;
}

#include "hmx_moe.h"
#endif
