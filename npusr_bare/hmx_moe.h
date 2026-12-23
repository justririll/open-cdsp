/* Step2 MoE prefill: N<=512 global dedup + FP16 HMX + HVX fallback.
 * Included at the end of hmx_prefill.h (after moe.h definitions). */
#ifndef OPEN_CDSP_HMX_MOE_H
#define OPEN_CDSP_HMX_MOE_H

/* VTCM map for MoE prefill. Lower 4 MB is the FP32 accumulator; upper 4 MB
 * holds metadata, worker tasks and the reusable weight/activation workspace. */
#define MH_ACC_BASE      0x31000000u /* [512][2048] FP32 */
#define MH_META_BASE     0x31400000u
#define MH_IDS_BASE      (MH_META_BASE + 0x0000u) /* u32[512*8] */
#define MH_PROBS_BASE    (MH_META_BASE + 0x4000u) /* f32[512*8] */
#define MH_SHARED_BASE   (MH_META_BASE + 0x8000u) /* f32[512] */
#define MH_COUNT_BASE    (MH_META_BASE + 0x9000u) /* u32[256] */
#define MH_OFFSET_BASE   (MH_META_BASE + 0x9400u) /* u32[257] */
#define MH_TOKID_BASE    (MH_META_BASE + 0x9a00u) /* u16[4096] */
#define MH_TOKW_BASE     (MH_META_BASE + 0xba00u) /* f32[4096] */

#define MH_BIAS_BASE     0x3141e000u /* 32x 1.0 + 32x 0.0 */
#define MH_TASK_BASE     0x3141f000u
#define MH_TASK_SCALE    (MH_TASK_BASE + 0x000u)
#define MH_TASK_PACK     (MH_TASK_BASE + 0x100u)
#define MH_TASK_UNPACK   (MH_TASK_BASE + 0x200u)
#define MH_TASK_SWIGLU   (MH_TASK_BASE + 0x300u)
#define MH_TASK_SCATTER  (MH_TASK_BASE + 0x400u)

#define MH_R_CHUNK       192u /* max routed tokens per HMX chunk */
#define MH_SH_CHUNK      128u

/* Shared weights compacted; routed weights compacted. */
#define MH_SH_UP         0x31420000u
#define MH_SH_GATE       0x314b4000u
#define MH_SH_DOWN       0x31548000u
#define MH_R_UP          0x31420000u
#define MH_R_GATE        0x314b0000u
#define MH_R_DOWN        0x31540000u
/* HVX fallback refinement reads the gate weights at up+1 MiB. */
#define MH_RFB_UP        0x31420000u
#define MH_RFB_GATE      0x31520000u
#define MH_RFB_DOWN      0x315c0000u

/* Per-phase workspace bases, all 128-byte aligned. */
#define MH_SH_WACT       0x31688000u /* 512 KB for 128x2048 FP16 */
#define MH_SH_INTERP     0x31708000u /* 256 KB for 128x512 FP32 */
#define MH_SH_WWU        0x31708000u /* 512 KB unpacked tiles; reuses INTERP outside swiglu */
#define MH_SH_WRAW       0x31788000u /* 256 KB raw up+gate / down batch */
#define MH_R_WACT        0x315d4000u /* 768 KB for 192x2048 FP16 */
#define MH_R_INTERP      0x31694000u /* 384 KB for 192x512 FP32 */
#define MH_R_WWU         0x316f4000u /* 512 KB unpacked weight tiles */
#define MH_R_WRAW        0x31774000u /* 384 KB raw up+gate / down batch */

/* Fixed scratch near top of upper VTCM (below worker control at 0x317ff000). */
#define MH_SCALE_BASE    0x317d8000u /* f32[192] */
#define MH_INV_BASE      0x317d8400u /* f32[192] */
#define MH_SCALEH_BASE   0x317d8800u /* up to 8*16 splatted HF pair scales */
#define MH_CHUNK_W_BASE  0x317dc800u /* f32[192] */
#define MH_CHUNK_TOK_BASE 0x317dcc00u /* u16[192] */
#define MH_FB_X          0x317dd000u /* 8 KB */
#define MH_FB_Q          0x317df000u /* 4 KB */
#define MH_FB_KB         0x317e0000u /* 4 KB */
#define MH_FB_PAIR       0x317e1000u /* 4 KB */
#define MH_FB_TMP        0x317e2000u /* 2 KB */
#define MH_FB_Y          0x317e2800u /* 1 KB */
#define MH_FB_DOWN       0x317e3000u /* 8 KB */

/* Router staging in the lower VTCM before ACC is first written. */
#define MH_ROUTER_BASE   0x31000000u /* 2 MB gate_inp + 8 KB gate_inp_shexp */
#define MH_ROUTER_STAGE  0x31210000u /* 32 tokens x 8 KB */
#define MH_ROUTER_SCORES 0x31260000u /* 32 x 256 f32 */

#define MH_MBOX_EXPERTS  0x8b904840u
#define MH_MBOX_UNIQ     0x8b904860u

#define MH_DBG_ADDR      0x8cF10000u
static inline uint64_t mh_t0(void) { return ocdsp_read_pcycle(); }
static inline void mh_dbg_add(int slot, uint64_t t0) {
    volatile uint64_t *d = (volatile uint64_t *)(uintptr_t)MH_DBG_ADDR;
    d[slot] += ocdsp_read_pcycle() - t0;
}
static inline void mh_dbg_inc(int slot) {
    volatile uint64_t *d = (volatile uint64_t *)(uintptr_t)MH_DBG_ADDR;
    d[slot] += 1;
}

/* VLUT16 bank-0 tables: 16 entries at even halfwords. */
static const uint16_t mh_q40_tab[64] __attribute__((aligned(128))) = {
    0xc800,0, 0xc700,0, 0xc600,0, 0xc500,0, 0xc400,0, 0xc200,0, 0xc000,0, 0xbc00,0,
    0x0000,0, 0x3c00,0, 0x4000,0, 0x4200,0, 0x4400,0, 0x4500,0, 0x4600,0, 0x4700,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};
static const uint16_t mh_q6hi_tab[64] __attribute__((aligned(128))) = {
    0xd000,0, 0xcc00,0, 0x0000,0, 0x4c00,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0
};

struct mh_dma_desc { uint32_t next, cfg, src, dst; } __attribute__((aligned(64)));

static void mh_dma_chain3(uint32_t s0, uint32_t d0, uint32_t n0,
                          uint32_t s1, uint32_t d1, uint32_t n1,
                          uint32_t s2, uint32_t d2, uint32_t n2) {
    struct mh_dma_desc d[3] __attribute__((aligned(64)));
    uint32_t ss[3] = {s0, s1, s2};
    uint32_t dd[3] = {d0, d1, d2};
    uint32_t nn[3] = {n0, n1, n2};
    for (int i = 0; i < 3; i++) {
        d[i].next = i < 2 ? (uint32_t)(uintptr_t)&d[i + 1] : 0u;
        d[i].cfg = (nn[i] & 0x00ffffffu) | (3u << 28);
        d[i].src = ss[i];
        d[i].dst = dd[i];
    }
    for (int i = 0; i < 3; i++)
        asm volatile("dccleaninva(%0)" :: "r"(&d[i]) : "memory");
    hp_sync();
    asm volatile("dmstart(%0)" :: "r"(d) : "memory");
    asm volatile("r0 = dmwait" ::: "r0", "memory");
    hp_sync();
}

static void mh_dma_gather(uint32_t tok_ptr, uint32_t base, uint32_t dst, uint32_t n) {
    struct mh_dma_desc d[64] __attribute__((aligned(64)));
    const volatile uint16_t *tp = (const volatile uint16_t *)(uintptr_t)tok_ptr;
    if (n > 64u) n = 64u;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t tok = tp[i];
        d[i].next = i + 1u < n ? (uint32_t)(uintptr_t)&d[i + 1] : 0u;
        d[i].cfg = (8192u) | (3u << 28);
        d[i].src = base + tok * 8192u;
        d[i].dst = dst + i * 8192u;
    }
    for (uint32_t off = 0; off < n * sizeof(struct mh_dma_desc); off += 64u)
        asm volatile("dccleaninva(%0)" :: "r"((uint8_t *)(void *)d + off) : "memory");
    hp_sync();
    asm volatile("dmstart(%0)" :: "r"(d) : "memory");
    asm volatile("r0 = dmwait" ::: "r0", "memory");
    hp_sync();
}

static void mh_hmx_init_bias(void) {
    HVX_Vector one = Q6_V_vsplat_R(0x00003c00);
    HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *p = (HVX_Vector *)(uintptr_t)MH_BIAS_BASE;
    p[0] = one;
    p[1] = zero;
    hp_sync();
}

static void mh_issue_rowtile(uint32_t act_base, uint32_t w_base, uint32_t kb,
                             uint32_t tb_count, uint32_t hout_base) {
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        hp_hmx_clear();
        uint32_t arow = act_base + tb * kb * 2048u;
        for (uint32_t ki = 0; ki < kb; ki += 32u) {
            uint32_t chunk = kb - ki > 32u ? 32u : kb - ki;
            uint32_t range = (chunk << 11) - 1u;
            hp_hmx_mulacc(arow + ki * 2048u, w_base + ki * 2048u, range);
        }
        hp_hmx_drain(hout_base + tb * 2048u, MH_BIAS_BASE);
    }
}

/* ---- MoE activation packing (per-token FP16 scale) ---- */
struct mh_act_task {
    uint32_t x, nvalid, cols, tb, tid, act_base;
} __attribute__((aligned(32)));

static void mh_scale_worker(void *arg) {
    const struct mh_act_task *t = (const struct mh_act_task *)arg;
    const uint32_t cols = t->cols;
    const uint32_t nvec = cols >> 5;
    const uint32_t xb = t->x;
    const uint32_t nvalid = t->nvalid;
    const uint32_t tid = t->tid;
    const uint32_t tb = t->tb;
    HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    float mxbuf[32] __attribute__((aligned(128)));
    volatile float *scalars = (volatile float *)(uintptr_t)MH_SCALE_BASE;
    volatile float *invs = (volatile float *)(uintptr_t)MH_INV_BASE;
    for (uint32_t tt = tid; tt < nvalid; tt += 4u) {
        const HVX_Vector *xr = (const HVX_Vector *)(uintptr_t)
            (xb + tt * cols * 4u);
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
        uint32_t gt = tb * 32u + tt;
        scalars[gt] = scale;
        invs[gt] = inv;
    }
}

static void mh_pack_worker(void *arg) {
    const struct mh_act_task *t = (const struct mh_act_task *)arg;
    const uint32_t cols = t->cols;
    const uint32_t kb = cols >> 5;
    const uint32_t xb = t->x;
    const uint32_t nvalid = t->nvalid;
    const uint32_t tb = t->tb;
    const uint32_t tid = t->tid;
    const volatile float *invs = (const volatile float *)(uintptr_t)MH_INV_BASE;
    const volatile float *scals = (const volatile float *)(uintptr_t)MH_SCALE_BASE;
    const uint32_t act_tb_base = t->act_base + tb * kb * 2048u;
    HVX_Vector zero = Q6_V_vzero();
    for (uint32_t pair = tid; pair < 16u; pair += 4u) {
        uint32_t t0 = pair * 2u;
        if (t0 >= nvalid) break;
        uint32_t t1 = t0 + 1u;
        int has1 = t1 < nvalid;
        HVX_Vector vs0 = Q6_V_vsplat_R((int)f32_bits((float)invs[tb * 32u + t0]));
        HVX_Vector vs1 = has1 ?
            Q6_V_vsplat_R((int)f32_bits((float)invs[tb * 32u + t1])) : zero;
        const HVX_Vector *r0 = (const HVX_Vector *)(uintptr_t)
            (xb + t0 * cols * 4u);
        const HVX_Vector *r1 = has1 ? (const HVX_Vector *)(uintptr_t)
            (xb + t1 * cols * 4u) : (const HVX_Vector *)0;
        uint32_t gt0 = tb * 32u + t0;
        uint32_t h0 = hp_f32_to_f16_bits(scals[gt0]);
        uint32_t h1 = has1 ? hp_f32_to_f16_bits(scals[gt0 + 1u]) : h0;
        uint32_t gp = tb * 16u + pair;
        *(HVX_Vector *)(uintptr_t)(MH_SCALEH_BASE + gp * 128u) =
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

static void mh_activate_block(uint32_t x_byte, uint32_t nvalid, uint32_t cols,
                              uint32_t tb, uint32_t act_base) {
    volatile struct mh_act_task *st =
        (volatile struct mh_act_task *)(uintptr_t)MH_TASK_SCALE;
    volatile struct mh_act_task *pt =
        (volatile struct mh_act_task *)(uintptr_t)MH_TASK_PACK;
    for (int i = 0; i < 4; i++) {
        st[i].x = x_byte; st[i].nvalid = nvalid; st[i].cols = cols; st[i].tb = tb;
        st[i].tid = (uint32_t)i; st[i].act_base = act_base;
        pt[i].x = x_byte; pt[i].nvalid = nvalid; pt[i].cols = cols; pt[i].tb = tb;
        pt[i].tid = (uint32_t)i; pt[i].act_base = act_base;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_scale_worker,
                           (void *)(uintptr_t)(MH_TASK_SCALE + (uint32_t)i * 32u));
    mh_scale_worker((void *)(uintptr_t)MH_TASK_SCALE);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_pack_worker,
                           (void *)(uintptr_t)(MH_TASK_PACK + (uint32_t)i * 32u));
    mh_pack_worker((void *)(uintptr_t)MH_TASK_PACK);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* Pack nv token rows starting at tb_base into the interleaved HMX activation
 * layout at act_base. Source x_byte holds only these nv rows. */
static void mh_pack_activation_range(uint32_t x_byte, uint32_t nv, uint32_t cols,
                                     uint32_t tb_base, uint32_t act_base) {
    uint32_t tb_count = (nv + 31u) >> 5;
    for (uint32_t tb = 0; tb < tb_count; tb++) {
        uint32_t nv_tb = nv - tb * 32u;
        if (nv_tb > 32u) nv_tb = 32u;
        mh_activate_block(x_byte + tb * 32u * cols * 4u, nv_tb, cols,
                          tb_base + tb, act_base);
    }
}

/* ---- HMX weight unpackers ---- */
static inline HVX_Vector mh_reorder4(HVX_Vector v) {
    HVX_Vector m03 = Q6_V_vsplat_R(0xff0000ffu);
    HVX_Vector m1 = Q6_V_vsplat_R(0x0000ff00u);
    HVX_Vector m2 = Q6_V_vsplat_R(0x00ff0000u);
    return Q6_V_vor_VV(Q6_V_vand_VV(v, m03),
        Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(v, m2), 8u),
                     Q6_Vw_vasl_VwR(Q6_V_vand_VV(v, m1), 8)));
}

/* Fast HF-domain scaling for the MoE unpack path. Q6_Wqf32... converts
 * the 32-lane FP32/qf32 scales to a duplicated HF vector once per tile. */
static inline HVX_Vector mh_dup_qf32_hf(HVX_Vector sc_qf) {
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc_qf, sc_qf));
}
static inline HVX_Vector mh_q40_pair_hf(HVX_Vector qv, HVX_Vector sc_hf) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qv, sc_hf));
}
static inline HVX_Vector mh_q6_mix_scale_hf(HVX_Vector lo, HVX_Vector hi,
                                            HVX_Vector sc_hf) {
    HVX_Vector sum = Q6_Vqf16_vadd_VhfVhf(lo, hi);
    HVX_Vector prod = Q6_Vqf16_vmpy_Vqf16Vhf(sum, sc_hf);
    return Q6_Vhf_equals_Vqf16(prod);
}
static inline HVX_Vector mh_q4k_pair_hf(HVX_Vector qv, HVX_Vector sc_hf,
                                        HVX_Vector mn_hf) {
    HVX_Vector prod = Q6_Vqf16_vmpy_VhfVhf(qv, sc_hf);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(prod, mn_hf));
}

static __attribute__((noinline)) void mh_unpack_q4k_block(
        const uint8_t *wp, uint8_t *out) {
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
            HVX_Vector sc_hf = mh_dup_qf32_hf(Q6_V_lo_W(sp));
            HVX_Vector mn_hf = mh_dup_qf32_hf(Q6_V_hi_W(sp));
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
                tile[2 * q] = mh_q4k_pair_hf(Q6_V_lo_W(lk), sc_hf, mn_hf);
                tile[2 * q + 1] = mh_q4k_pair_hf(Q6_V_hi_W(lk), sc_hf, mn_hf);
            }
        }
    }
}

static __attribute__((noinline)) void mh_unpack_q40_block(
        const uint8_t *wp, uint8_t *out0, uint8_t *out1) {
    const HVX_Vector *w = (const HVX_Vector *)(const void *)wp;
    HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    HVX_VectorPair sp = Q6_Wqf32_vmpy_VhfVhf(w[0], one_hf);
    HVX_Vector sc0 = mh_dup_qf32_hf(Q6_V_lo_W(sp));
    HVX_Vector sc1 = mh_dup_qf32_hf(Q6_V_hi_W(sp));
    HVX_Vector table = *(const HVX_Vector *)(const void *)mh_q40_tab;
    HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
#pragma clang loop unroll(disable)
    for (int rowh = 0; rowh < 2; rowh++) {
        HVX_Vector sc = rowh ? sc1 : sc0;
        uint8_t *out = rowh ? out1 : out0;
#pragma clang loop unroll(disable)
        for (int j = 0; j < 4; j++) {
            HVX_Vector v = w[1 + rowh * 4 + j];
            HVX_Vector vlo = Q6_V_vand_VV(v, mask0f);
            vlo = mh_reorder4(vlo);
            HVX_VectorPair lk = Q6_Wh_vlut16_VbVhR(vlo, table, 0);
            HVX_Vector *t0 = (HVX_Vector *)(void *)(out + (2 * j) * 128);
            t0[0] = mh_q40_pair_hf(Q6_V_lo_W(lk), sc);
            t0[1] = mh_q40_pair_hf(Q6_V_hi_W(lk), sc);
            HVX_Vector vhi = Q6_Vub_vlsr_VubR(v, 4);
            vhi = Q6_V_vand_VV(vhi, mask0f);
            vhi = mh_reorder4(vhi);
            HVX_VectorPair lk2 = Q6_Wh_vlut16_VbVhR(vhi, table, 0);
            HVX_Vector *t1 = (HVX_Vector *)(void *)(out + (8 + 2 * j) * 128);
            t1[0] = mh_q40_pair_hf(Q6_V_lo_W(lk2), sc);
            t1[1] = mh_q40_pair_hf(Q6_V_hi_W(lk2), sc);
        }
    }
}

static __attribute__((noinline)) void mh_unpack_q6_80_block(const uint8_t *wp, uint8_t *out) {
    const HVX_Vector *w = (const HVX_Vector *)(const void *)wp;
    HVX_Vector tab_lo = *(const HVX_Vector *)(const void *)hp_q4_tab;
    HVX_Vector tab_hi = *(const HVX_Vector *)(const void *)mh_q6hi_tab;
    HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector one_sf = Q6_V_vsplat_R(0x3f800000);
#pragma clang loop unroll(disable)
    for (int s = 0; s < 8; s++) {
        HVX_Vector sc0 = mh_dup_qf32_hf(Q6_Vqf32_vmpy_VsfVsf(w[2 * s], one_sf));
        HVX_Vector sc1 = mh_dup_qf32_hf(Q6_Vqf32_vmpy_VsfVsf(w[2 * s + 1], one_sf));
        HVX_Vector *tile = (HVX_Vector *)(void *)(out + s * 2048);
#pragma clang loop unroll(disable)
        for (int q = 0; q < 8; q++) {
            HVX_Vector v = w[16 + 8 * s + q];
            HVX_Vector vlo = Q6_V_vand_VV(v, mask0f);
            vlo = mh_reorder4(vlo);
            HVX_Vector vhi = Q6_Vub_vlsr_VubR(v, 4);
            vhi = Q6_V_vand_VV(vhi, mask0f);
            vhi = mh_reorder4(vhi);
            HVX_VectorPair lklo = Q6_Wh_vlut16_VbVhR(vlo, tab_lo, 0);
            HVX_VectorPair lkhi = Q6_Wh_vlut16_VbVhR(vhi, tab_hi, 0);
            HVX_Vector sc = q < 4 ? sc0 : sc1;
            tile[2 * q] = mh_q6_mix_scale_hf(Q6_V_lo_W(lklo), Q6_V_lo_W(lkhi), sc);
            tile[2 * q + 1] = mh_q6_mix_scale_hf(Q6_V_hi_W(lklo), Q6_V_hi_W(lkhi), sc);
        }
    }
}

struct mh_unpack_task {
    uint32_t packed, out, kblocks, tiles, fmt, tid;
} __attribute__((aligned(32)));

static void mh_unpack_worker(void *arg) {
    const struct mh_unpack_task *t = (const struct mh_unpack_task *)arg;
    const uint32_t packed = t->packed, out = t->out;
    const uint32_t kblocks = t->kblocks, tiles = t->tiles;
    const uint32_t fmt = t->fmt, tid = t->tid;
    if (fmt == 2u) {
        uint32_t groups = tiles >> 1;
        uint32_t total = groups * kblocks;
        for (uint32_t bi = tid; bi < total; bi += 4u) {
            uint32_t gg = bi / kblocks;
            uint32_t b = bi - gg * kblocks;
            const uint8_t *src = (const uint8_t *)(uintptr_t)
                (packed + bi * 1152u);
            uint32_t stride = kblocks * 2048u;
            uint8_t *d0 = (uint8_t *)(uintptr_t)
                (out + (2u * gg) * stride + b * 2048u);
            uint8_t *d1 = (uint8_t *)(uintptr_t)
                (out + (2u * gg + 1u) * stride + b * 2048u);
            mh_unpack_q40_block(src, d0, d1);
        }
        return;
    }
    const uint32_t vecs = fmt == 3u ? 80u : 37u;
    const uint32_t total = tiles * kblocks;
    for (uint32_t bi = tid; bi < total; bi += 4u) {
        const uint8_t *src = (const uint8_t *)(uintptr_t)
            (packed + (size_t)bi * (size_t)vecs * 128u);
        uint8_t *dst = (uint8_t *)(uintptr_t)(out + (size_t)bi * 16384u);
        if (fmt == 3u) mh_unpack_q6_80_block(src, dst);
        else mh_unpack_q4k_block(src, dst);
    }
}

static void mh_unpack_par(uint32_t packed, uint32_t out, uint32_t kblocks,
                          uint32_t tiles, uint32_t fmt) {
    volatile struct mh_unpack_task *tasks =
        (volatile struct mh_unpack_task *)(uintptr_t)MH_TASK_UNPACK;
    for (int i = 0; i < 4; i++) {
        tasks[i].packed = packed; tasks[i].out = out;
        tasks[i].kblocks = kblocks; tasks[i].tiles = tiles;
        tasks[i].fmt = fmt; tasks[i].tid = (uint32_t)i;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_unpack_worker,
                           (void *)(uintptr_t)(MH_TASK_UNPACK + (uint32_t)i * 32u));
    mh_unpack_worker((void *)(uintptr_t)MH_TASK_UNPACK);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

static void mh_proj_fmt(const uint8_t *packed, uint32_t raw_base, uint32_t fmt,
                        uint32_t rowtiles, uint32_t kblocks, uint32_t tb_count,
                        uint32_t w_base, uint32_t act_base, uint32_t w_bytes) {
    /* Q4_0 blocks cover 32 K values (kblocks = K/32); Q4_K/Q6_K blocks
     * cover 256 K values (kblocks = K/256). kb counts 32-value chunks. */
    uint32_t kb = fmt == 2u ? kblocks : kblocks * 8u;
    uint32_t unpacked_rt = fmt == 2u ? kblocks * 2048u : kblocks * 16384u;
    uint32_t max_tiles = w_bytes / unpacked_rt;
    if (max_tiles > 32u) max_tiles = 32u;
    if (fmt == 2u) {
        max_tiles &= ~1u;
        if (max_tiles < 2u) max_tiles = 2u;
    }
    if (max_tiles < 1u) max_tiles = 1u;
    uint32_t start = 0u;
    while (start < rowtiles) {
        uint32_t cnt = rowtiles - start;
        if (cnt > max_tiles) cnt = max_tiles;
        if (fmt == 2u) cnt &= ~1u;
        uint32_t packed_off;
        if (fmt == 2u) packed_off = (start >> 1) * kblocks * 1152u;
        else packed_off = start * kblocks * (fmt == 3u ? 80u : 37u) * 128u;
        uint64_t _u0 = mh_t0();
        mh_unpack_par((uint32_t)(uintptr_t)packed + packed_off,
                      w_base, kblocks, cnt, fmt);
        mh_dbg_add(14, _u0); /* unpack (all projections) */
        mh_dbg_add(fmt == 2u ? 27 : 28, _u0);
        uint64_t _i0 = mh_t0();
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t rt = start + j;
            mh_issue_rowtile(act_base,
                             w_base + j * unpacked_rt, kb, tb_count,
                             raw_base + rt * tb_count * 2048u);
        }
        hp_sync();
        mh_dbg_add(15, _i0); /* hmx issue/drain (all projections) */
        start += cnt;
    }
}

static void mh_proj_q4k(const uint8_t *packed, uint32_t raw_base,
                        uint32_t rowtiles, uint32_t kblocks, uint32_t tb_count,
                        uint32_t w_base, uint32_t act_base, uint32_t w_bytes) {
    mh_proj_fmt(packed, raw_base, 0u, rowtiles, kblocks, tb_count,
                w_base, act_base, w_bytes);
}
static void mh_proj_q40(const uint8_t *packed, uint32_t raw_base,
                        uint32_t rowtiles, uint32_t kblocks, uint32_t tb_count,
                        uint32_t w_base, uint32_t act_base, uint32_t w_bytes) {
    mh_proj_fmt(packed, raw_base, 2u, rowtiles, kblocks, tb_count,
                w_base, act_base, w_bytes);
}
static void mh_proj_q6_80(const uint8_t *packed, uint32_t raw_base,
                          uint32_t rowtiles, uint32_t kblocks, uint32_t tb_count,
                          uint32_t w_base, uint32_t act_base, uint32_t w_bytes) {
    mh_proj_fmt(packed, raw_base, 3u, rowtiles, kblocks, tb_count,
                w_base, act_base, w_bytes);
}
static void mh_scatter_par(uint32_t nv, uint32_t tb_count, uint32_t accumulate,
                           uint32_t raw_base, uint32_t rt_base, uint32_t rt_count);

/* Down projection streamed in row-tile batches: unpack each batch into w_base,
 * run HMX into raw_base (local row tiles), then scatter that channel range. */
static void mh_proj_down_fmt(uint32_t packed, uint32_t fmt, uint32_t rowtiles,
                             uint32_t kblocks, uint32_t tb_count, uint32_t nv,
                             uint32_t raw_base, uint32_t w_base,
                             uint32_t act_base, uint32_t accumulate,
                             uint32_t w_bytes) {
    const uint32_t kb = kblocks * 8u;
    const uint32_t unpacked_rt = kblocks * 16384u;
    const uint32_t vecs = fmt == 3u ? 80u : 37u;
    uint32_t max_tiles = w_bytes / unpacked_rt;
    if (max_tiles > 32u) max_tiles = 32u;
    if (max_tiles < 1u) max_tiles = 1u;
    for (uint32_t start = 0; start < rowtiles; start += max_tiles) {
        uint32_t cnt = rowtiles - start;
        if (cnt > max_tiles) cnt = max_tiles;
        uint32_t packed_off = start * kblocks * vecs * 128u;
        uint64_t _u0 = mh_t0();
        mh_unpack_par(packed + packed_off, w_base, kblocks, cnt, fmt);
        mh_dbg_add(14, _u0);
        mh_dbg_add(fmt == 2u ? 27 : 28, _u0);
        uint64_t _i0 = mh_t0();
        for (uint32_t j = 0; j < cnt; j++) {
            mh_issue_rowtile(act_base, w_base + j * unpacked_rt, kb, tb_count,
                             raw_base + j * tb_count * 2048u);
        }
        hp_sync();
        mh_dbg_add(15, _i0);
        mh_scatter_par(nv, tb_count, accumulate, raw_base, start, cnt);
    }
}

/* ---- Fused SwiGLU from raw HMX gate/up tiles into token-major FP32 ---- */
struct mh_swiglu_task {
    uint32_t nv, tb_count, limit, tid, up_raw, gate_raw, out_base;
} __attribute__((aligned(32)));

static inline HVX_Vector mh_swiglu_sf(HVX_Vector u, HVX_Vector g, uint32_t limit) {
    HVX_Vector sign = Q6_V_vsplat_R(0x80000000u);
    HVX_Vector one = Q6_V_vsplat_R(f32_bits(1.f));
    HVX_Vector two = Q6_V_vsplat_R(f32_bits(2.f));
    HVX_Vector e = hvx_exp_poly(Q6_V_vor_VV(g, sign), 0);
    HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one, e));
    HVX_Vector r = hvx_rcpf_sf(d);
    HVX_Vector dr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, r));
    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two, dr));
    r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, t));
    HVX_Vector neg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e, r));
    r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(), g), neg, r);
    HVX_Vector a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, r));
    if (limit > f32_bits(1e-6f) && limit < 0x7f800000u) {
        HVX_Vector hi = Q6_V_vsplat_R((int32_t)limit);
        HVX_Vector lo = Q6_V_vxor_VV(hi, sign);
        a = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, hi), hi, a);
        u = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(u, hi), hi, u);
        u = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(lo, u), lo, u);
    }
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, u));
}

static void mh_swiglu_worker(void *arg) {
    const struct mh_swiglu_task *t = (const struct mh_swiglu_task *)arg;
    const uint32_t nv = t->nv, tbc = t->tb_count, limit = t->limit, tid = t->tid;
    const uint32_t up_raw = t->up_raw, gate_raw = t->gate_raw, out_base = t->out_base;
    const uint32_t rstride = tbc * 2048u;
    for (uint32_t tb = 0; tb < tbc; tb++) {
        for (uint32_t p = 0; p < 16u; p++) {
            uint32_t pi = tb * 16u + p;
            if ((pi & 3u) != tid) continue;
            uint32_t t0 = tb * 32u + p * 2u;
            if (t0 >= nv) continue;
            int has1 = t0 + 1u < nv;
            HVX_Vector sh = *(const HVX_Vector *)(uintptr_t)
                (MH_SCALEH_BASE + pi * 128u);
            const uint8_t *ub = (const uint8_t *)(uintptr_t)
                (up_raw + tb * 2048u + p * 128u);
            const uint8_t *gb = (const uint8_t *)(uintptr_t)
                (gate_raw + tb * 2048u + p * 128u);
            HVX_Vector *o0p = (HVX_Vector *)(uintptr_t)(out_base + t0 * 2048u);
            HVX_Vector *o1p = has1 ? (HVX_Vector *)(uintptr_t)
                (out_base + (t0 + 1u) * 2048u) : (HVX_Vector *)0;
#pragma clang loop unroll(disable)
            for (uint32_t rt = 0; rt < 16u; rt++) {
                HVX_Vector ru = *(const HVX_Vector *)(const void *)
                    (ub + rt * rstride);
                HVX_Vector rg = *(const HVX_Vector *)(const void *)
                    (gb + rt * rstride);
                HVX_VectorPair pu = Q6_Wqf32_vmpy_VhfVhf(ru, sh);
                HVX_VectorPair pg = Q6_Wqf32_vmpy_VhfVhf(rg, sh);
                HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pu));
                HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pg));
                o0p[rt] = mh_swiglu_sf(u0, g0, limit);
                if (has1) {
                    HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pu));
                    HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pg));
                    o1p[rt] = mh_swiglu_sf(u1, g1, limit);
                }
            }
        }
    }
}

static void mh_swiglu_par(uint32_t nv, uint32_t tb_count, uint32_t limit,
                          uint32_t up_raw, uint32_t gate_raw, uint32_t out_base) {
    volatile struct mh_swiglu_task *tasks =
        (volatile struct mh_swiglu_task *)(uintptr_t)MH_TASK_SWIGLU;
    for (int i = 0; i < 4; i++) {
        tasks[i].nv = nv; tasks[i].tb_count = tb_count; tasks[i].limit = limit;
        tasks[i].tid = (uint32_t)i; tasks[i].up_raw = up_raw;
        tasks[i].gate_raw = gate_raw; tasks[i].out_base = out_base;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_swiglu_worker,
                           (void *)(uintptr_t)(MH_TASK_SWIGLU + (uint32_t)i * 32u));
    mh_swiglu_worker((void *)(uintptr_t)MH_TASK_SWIGLU);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* ---- Down-projection raw conversion and ACC scatter-add ---- */
struct mh_scatter_task {
    uint32_t nv, tb_count, accumulate, tid, raw_base, rt_base, rt_count, pad;
} __attribute__((aligned(32)));

static void mh_scatter_worker(void *arg) {
    const struct mh_scatter_task *t = (const struct mh_scatter_task *)arg;
    const uint32_t nv = t->nv, tbc = t->tb_count, accumulate = t->accumulate;
    const uint32_t tid = t->tid, raw_base = t->raw_base;
    const uint32_t rt_base = t->rt_base, rt_count = t->rt_count;
    const uint32_t rstride = tbc * 2048u;
    const volatile uint16_t *toks =
        (const volatile uint16_t *)(uintptr_t)MH_CHUNK_TOK_BASE;
    const volatile float *wts =
        (const volatile float *)(uintptr_t)MH_CHUNK_W_BASE;
    for (uint32_t tb = 0; tb < tbc; tb++) {
        for (uint32_t p = 0; p < 16u; p++) {
            uint32_t pi = tb * 16u + p;
            if ((pi & 3u) != tid) continue;
            uint32_t t0 = tb * 32u + p * 2u;
            if (t0 >= nv) continue;
            int has1 = t0 + 1u < nv;
            uint32_t tok0 = toks[t0];
            HVX_Vector w0 = Q6_V_vsplat_R((int)f32_bits(wts[t0]));
            uint32_t tok1 = 0;
            HVX_Vector w1 = w0;
            if (has1) {
                tok1 = toks[t0 + 1u];
                w1 = Q6_V_vsplat_R((int)f32_bits(wts[t0 + 1u]));
            }
            HVX_Vector sh = *(const HVX_Vector *)(uintptr_t)
                (MH_SCALEH_BASE + pi * 128u);
            const uint8_t *rb = (const uint8_t *)(uintptr_t)
                (raw_base + tb * 2048u + p * 128u);
            HVX_Vector *d0 = (HVX_Vector *)(uintptr_t)
                (MH_ACC_BASE + tok0 * 8192u);
            HVX_Vector *d1 = has1 ? (HVX_Vector *)(uintptr_t)
                (MH_ACC_BASE + tok1 * 8192u) : (HVX_Vector *)0;
#pragma clang loop unroll(disable)
            for (uint32_t rt = 0; rt < rt_count; rt++) {
                HVX_Vector raw = *(const HVX_Vector *)(const void *)
                    (rb + rt * rstride);
                HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(raw, sh);
                HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr));
                HVX_Vector add0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(v0, w0));
                if (accumulate)
                    add0 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_VsfVsf(d0[rt_base + rt], add0));
                d0[rt_base + rt] = add0;
                if (has1) {
                    HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr));
                    HVX_Vector add1 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(v1, w1));
                    if (accumulate)
                        add1 = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(d1[rt_base + rt], add1));
                    d1[rt_base + rt] = add1;
                }
            }
        }
    }
}

static void mh_scatter_par(uint32_t nv, uint32_t tb_count, uint32_t accumulate,
                           uint32_t raw_base, uint32_t rt_base, uint32_t rt_count) {
    volatile struct mh_scatter_task *tasks =
        (volatile struct mh_scatter_task *)(uintptr_t)MH_TASK_SCATTER;
    for (int i = 0; i < 4; i++) {
        tasks[i].nv = nv; tasks[i].tb_count = tb_count;
        tasks[i].accumulate = accumulate; tasks[i].tid = (uint32_t)i;
        tasks[i].raw_base = raw_base; tasks[i].rt_base = rt_base;
        tasks[i].rt_count = rt_count; tasks[i].pad = 0;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_scatter_worker,
                           (void *)(uintptr_t)(MH_TASK_SCATTER + (uint32_t)i * 32u));
    mh_scatter_worker((void *)(uintptr_t)MH_TASK_SCATTER);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* ---- Router matrix (256x2048 F32 transposed layout) ---- */
#define MH_TASK_ROUTER (MH_TASK_BASE + 0x500u)
struct mh_router_task {
    uint32_t stage, scores, nchunk, tid;
} __attribute__((aligned(32)));

static void mh_router_worker(void *arg) {
    const struct mh_router_task *t = (const struct mh_router_task *)arg;
    const uint32_t stage = t->stage, scores = t->scores;
    const uint32_t nchunk = t->nchunk, tid = t->tid;
    const HVX_Vector *wbase = (const HVX_Vector *)(uintptr_t)MH_ROUTER_BASE;
    HVX_Vector zero = Q6_V_vzero();
    for (uint32_t b = tid; b * 4u < nchunk; b += 4u) {
        uint32_t t0 = b * 4u;
        uint32_t nt = nchunk - t0;
        if (nt > 4u) nt = 4u;
        const float *x0 = (const float *)(uintptr_t)(stage + t0 * 8192u);
        const float *x1 = nt > 1u ? x0 + 2048u : x0;
        const float *x2 = nt > 2u ? x0 + 4096u : x0;
        const float *x3 = nt > 3u ? x0 + 6144u : x0;
        HVX_Vector *o0 = (HVX_Vector *)(uintptr_t)(scores + t0 * 1024u);
        HVX_Vector *o1 = (HVX_Vector *)(uintptr_t)(scores + (t0 + 1u) * 1024u);
        HVX_Vector *o2 = (HVX_Vector *)(uintptr_t)(scores + (t0 + 2u) * 1024u);
        HVX_Vector *o3 = (HVX_Vector *)(uintptr_t)(scores + (t0 + 3u) * 1024u);
        for (uint32_t gh = 0; gh < 2u; gh++) {
            HVX_Vector a00=zero,a01=zero,a02=zero,a03=zero;
            HVX_Vector a10=zero,a11=zero,a12=zero,a13=zero;
            HVX_Vector a20=zero,a21=zero,a22=zero,a23=zero;
            HVX_Vector a30=zero,a31=zero,a32=zero,a33=zero;
            const HVX_Vector *wg0 = wbase + (gh * 4u + 0u) * 2048u;
            const HVX_Vector *wg1 = wbase + (gh * 4u + 1u) * 2048u;
            const HVX_Vector *wg2 = wbase + (gh * 4u + 2u) * 2048u;
            const HVX_Vector *wg3 = wbase + (gh * 4u + 3u) * 2048u;
#pragma clang loop unroll(disable)
            for (uint32_t blk = 0; blk < 64u; blk++) {
                int32_t xs0[32] __attribute__((aligned(128)));
                int32_t xs1[32] __attribute__((aligned(128)));
                int32_t xs2[32] __attribute__((aligned(128)));
                int32_t xs3[32] __attribute__((aligned(128)));
                *(HVX_Vector *)(void *)xs0 = *(const HVX_Vector *)(const void *)(x0 + blk * 32u);
                *(HVX_Vector *)(void *)xs1 = *(const HVX_Vector *)(const void *)(x1 + blk * 32u);
                *(HVX_Vector *)(void *)xs2 = *(const HVX_Vector *)(const void *)(x2 + blk * 32u);
                *(HVX_Vector *)(void *)xs3 = *(const HVX_Vector *)(const void *)(x3 + blk * 32u);
                const HVX_Vector *w0 = wg0 + blk * 32u;
                const HVX_Vector *w1 = wg1 + blk * 32u;
                const HVX_Vector *w2 = wg2 + blk * 32u;
                const HVX_Vector *w3 = wg3 + blk * 32u;
#pragma clang loop unroll(disable)
                for (uint32_t l = 0; l < 32u; l++) {
                    HVX_Vector s0 = Q6_V_vsplat_R(xs0[l]);
                    HVX_Vector s1 = Q6_V_vsplat_R(xs1[l]);
                    HVX_Vector s2 = Q6_V_vsplat_R(xs2[l]);
                    HVX_Vector s3 = Q6_V_vsplat_R(xs3[l]);
                    HVX_Vector w;
                    w = w0[l];
                    a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(w, s0));
                    a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(w, s1));
                    a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(w, s2));
                    a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(w, s3));
                    w = w1[l];
                    a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(w, s0));
                    a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(w, s1));
                    a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(w, s2));
                    a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(w, s3));
                    w = w2[l];
                    a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(w, s0));
                    a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(w, s1));
                    a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(w, s2));
                    a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(w, s3));
                    w = w3[l];
                    a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(w, s0));
                    a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(w, s1));
                    a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(w, s2));
                    a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(w, s3));
                }
            }
            uint32_t g = gh * 4u;
            o0[g + 0u] = Q6_Vsf_equals_Vqf32(a00);
            o0[g + 1u] = Q6_Vsf_equals_Vqf32(a01);
            o0[g + 2u] = Q6_Vsf_equals_Vqf32(a02);
            o0[g + 3u] = Q6_Vsf_equals_Vqf32(a03);
            if (nt > 1u) {
                o1[g + 0u] = Q6_Vsf_equals_Vqf32(a10);
                o1[g + 1u] = Q6_Vsf_equals_Vqf32(a11);
                o1[g + 2u] = Q6_Vsf_equals_Vqf32(a12);
                o1[g + 3u] = Q6_Vsf_equals_Vqf32(a13);
            }
            if (nt > 2u) {
                o2[g + 0u] = Q6_Vsf_equals_Vqf32(a20);
                o2[g + 1u] = Q6_Vsf_equals_Vqf32(a21);
                o2[g + 2u] = Q6_Vsf_equals_Vqf32(a22);
                o2[g + 3u] = Q6_Vsf_equals_Vqf32(a23);
            }
            if (nt > 3u) {
                o3[g + 0u] = Q6_Vsf_equals_Vqf32(a30);
                o3[g + 1u] = Q6_Vsf_equals_Vqf32(a31);
                o3[g + 2u] = Q6_Vsf_equals_Vqf32(a32);
                o3[g + 3u] = Q6_Vsf_equals_Vqf32(a33);
            }
        }
    }
}

static void mh_router_chunk(uint32_t stage, uint32_t scores, uint32_t nchunk) {
    volatile struct mh_router_task *tasks =
        (volatile struct mh_router_task *)(uintptr_t)MH_TASK_ROUTER;
    for (int i = 0; i < 4; i++) {
        tasks[i].stage = stage; tasks[i].scores = scores;
        tasks[i].nchunk = nchunk; tasks[i].tid = (uint32_t)i;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_router_worker,
                           (void *)(uintptr_t)(MH_TASK_ROUTER + (uint32_t)i * 32u));
    mh_router_worker((void *)(uintptr_t)MH_TASK_ROUTER);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* Post-router top-8 + shared gate across four workers. */
#define MH_TASK_ROUTE (MH_TASK_BASE + 0x600u)
struct mh_route_post_task {
    uint32_t t0, nchunk, tid;
} __attribute__((aligned(32)));

static const uint32_t mh_lane_idx[32] __attribute__((aligned(128))) = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};

/* Prefill-only router post step: same arithmetic/order as
 * ocdsp_moe_route_x, with the 8x256 scalar argmax replaced by HVX max/index
 * reduction over eight vectors. */
static void mh_route_one(const float *x, const HVX_Vector *logits,
                         const HVX_Vector *gate, uint32_t *ids,
                         float *shared_out, float *prob_out) {
    HVX_Vector acc = Q6_V_vzero();
    for (int i = 0; i < 64; i++)
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc,
            Q6_Vqf32_vmpy_VsfVsf(((const HVX_Vector *)x)[i], gate[i]));
    float dot = hvx_hsum_qf32(acc);
    *shared_out = 1.f / (1.f + fast_expf(-dot));
    float sc[256] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) ((HVX_Vector *)sc)[i] = logits[i];
    HVX_Vector lane = *(const HVX_Vector *)(const void *)mh_lane_idx;
    float sum = 0.f;
    for (int j = 0; j < 8; j++) {
        HVX_Vector bv = *(const HVX_Vector *)(const void *)(sc + 0);
        HVX_Vector bi = lane;
#pragma clang loop unroll(full)
        for (int k = 1; k < 8; k++) {
            HVX_Vector vk = *(const HVX_Vector *)(const void *)(sc + k * 32);
            HVX_Vector ik = Q6_Vw_vadd_VwVw(lane, Q6_V_vsplat_R(k * 32));
            HVX_VectorPred m = Q6_Q_vcmp_gt_VsfVsf(vk, bv);
            bv = Q6_V_vmux_QVV(m, vk, bv);
            bi = Q6_V_vmux_QVV(m, ik, bi);
        }
#pragma clang loop unroll(full)
        for (int r = 64; r >= 4; r >>= 1) {
            HVX_Vector rv = Q6_V_vror_VR(bv, r);
            HVX_Vector ri = Q6_V_vror_VR(bi, r);
            HVX_VectorPred m = Q6_Q_vcmp_gt_VsfVsf(rv, bv);
            bv = Q6_V_vmux_QVV(m, rv, bv);
            bi = Q6_V_vmux_QVV(m, ri, bi);
        }
        int bestv = Q6_R_vextract_VR(bv, 0);
        uint32_t best = (uint32_t)Q6_R_vextract_VR(bi, 0);
        union { float f; uint32_t u; } bv_f = { .u = (uint32_t)bestv };
        if (j == 0) sc[256] = bv_f.f;
        ids[j] = best;
        prob_out[j] = fast_expf(bv_f.f - sc[256]);
        sum += prob_out[j];
        sc[best] = -3.4e38f;
    }
    for (int j = 0; j < 8; j++) prob_out[j] /= sum;
}

static void mh_route_post_worker(void *arg) {
    const struct mh_route_post_task *t = (const struct mh_route_post_task *)arg;
    const uint32_t t0 = t->t0, nchunk = t->nchunk, tid = t->tid;
    const uint32_t stage = MH_ROUTER_STAGE;
    const uint32_t scores = MH_ROUTER_SCORES;
    const uint32_t gate = MH_ROUTER_BASE + 2u * (1u << 20);
    for (uint32_t t = tid; t < nchunk; t += 4u) {
        uint32_t gt = t0 + t;
        mh_route_one(
            (const float *)(uintptr_t)(stage + t * 8192u),
            (const HVX_Vector *)(uintptr_t)(scores + t * 1024u),
            (const HVX_Vector *)(uintptr_t)gate,
            (uint32_t *)(uintptr_t)(MH_IDS_BASE + gt * 32u),
            (float *)(uintptr_t)(MH_SHARED_BASE + gt * 4u),
            (float *)(uintptr_t)(MH_PROBS_BASE + gt * 32u));
    }
}

static void mh_route_post_par(uint32_t t0, uint32_t nchunk) {
    volatile struct mh_route_post_task *tasks =
        (volatile struct mh_route_post_task *)(uintptr_t)MH_TASK_ROUTE;
    for (int i = 0; i < 4; i++) {
        tasks[i].t0 = t0; tasks[i].nchunk = nchunk; tasks[i].tid = (uint32_t)i;
    }
    hp_sync();
    for (int i = 1; i < 4; i++)
        ocdsp_spawn_worker(i - 1, mh_route_post_worker,
                           (void *)(uintptr_t)(MH_TASK_ROUTE + (uint32_t)i * 32u));
    mh_route_post_worker((void *)(uintptr_t)MH_TASK_ROUTE);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
    hp_sync();
}

/* ---- Full MoE layer (N = 5..512) ---- */
static int mh_route_and_dedup(uint32_t va3, uint32_t input, uint32_t nrows) {
    volatile uint32_t *ids = (volatile uint32_t *)(uintptr_t)MH_IDS_BASE;
    volatile float *probs = (volatile float *)(uintptr_t)MH_PROBS_BASE;
    volatile float *shared = (volatile float *)(uintptr_t)MH_SHARED_BASE;
    volatile uint32_t *count = (volatile uint32_t *)(uintptr_t)MH_COUNT_BASE;
    volatile uint32_t *offset = (volatile uint32_t *)(uintptr_t)MH_OFFSET_BASE;
    volatile uint16_t *tok_id = (volatile uint16_t *)(uintptr_t)MH_TOKID_BASE;
    volatile float *tok_w = (volatile float *)(uintptr_t)MH_TOKW_BASE;
    hp_dma_copy(va3, MH_ROUTER_BASE, 2u * (1u << 20) + 8192u);
    for (uint32_t t0 = 0; t0 < nrows; t0 += 32u) {
        uint32_t nchunk = nrows - t0;
        if (nchunk > 32u) nchunk = 32u;
        hp_dma_copy(input + t0 * 8192u, MH_ROUTER_STAGE, nchunk * 8192u);
        uint64_t _k0 = mh_t0();
        mh_router_chunk(MH_ROUTER_STAGE, MH_ROUTER_SCORES, nchunk);
        mh_dbg_add(29, _k0); /* router matmul kernel */
        uint64_t _q0 = mh_t0();
        mh_route_post_par(t0, nchunk);
        for (uint32_t t = 0; t < nchunk; t++) {
            uint32_t gt = t0 + t;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t id = ids[gt * 8u + j];
                if (id >= 256u) return -1;
                if (gt == 0u)
                    *(volatile uint32_t *)(uintptr_t)(MH_MBOX_EXPERTS + j * 4u) = id;
            }
        }
        mh_dbg_add(30, _q0); /* router top8 + sigmoid */
    }
    uint64_t _d0 = mh_t0();
    uint32_t lc[256], cur[256];
    for (uint32_t e = 0; e < 256u; e++) lc[e] = 0u;
    for (uint32_t t = 0; t < nrows; t++)
        for (uint32_t j = 0; j < 8u; j++)
            lc[ids[t * 8u + j]]++;
    uint32_t total = 0u, uniq = 0u;
    for (uint32_t e = 0; e < 256u; e++) {
        uint32_t c = lc[e];
        count[e] = c;
        offset[e] = total;
        cur[e] = total;
        total += c;
        if (c) uniq++;
    }
    offset[256] = total;
    for (uint32_t t = 0; t < nrows; t++)
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t id = ids[t * 8u + j];
            uint32_t pos = cur[id]++;
            tok_id[pos] = (uint16_t)t;
            tok_w[pos] = probs[t * 8u + j];
        }
    *(volatile uint32_t *)(uintptr_t)MH_MBOX_UNIQ = uniq;
    mh_dbg_add(31, _d0); /* dedup scatter */
    return 0;
}

static void mh_copy_chunk_meta(uint32_t tok_base_ptr, uint32_t w_base_ptr,
                               uint32_t nv, uint32_t chunk_base) {
    volatile uint16_t *dst_tok = (volatile uint16_t *)(uintptr_t)MH_CHUNK_TOK_BASE;
    volatile float *dst_w = (volatile float *)(uintptr_t)MH_CHUNK_W_BASE;
    const volatile uint16_t *src_tok = (const volatile uint16_t *)(uintptr_t)tok_base_ptr;
    const volatile float *src_w = (const volatile float *)(uintptr_t)w_base_ptr;
    for (uint32_t k = 0; k < nv; k++) {
        dst_tok[k] = (uint16_t)(chunk_base + src_tok[k]);
        dst_w[k] = src_w[k];
    }
}

static int mh_run_shared(uint32_t va3, uint32_t input, uint32_t nrows,
                         uint32_t q6, uint32_t limit) {
    (void)limit;
    uint64_t _st = mh_t0();
    const uint32_t sh = va3 + 2u * (1u << 20) + 8192u;
    const uint32_t down_len = q6 ? 1310720u : 606208u;
    uint64_t _wd = mh_t0();
    mh_dma_chain3(sh, MH_SH_UP, 606208u,
                  sh + 606208u, MH_SH_GATE, 606208u,
                  sh + 2u * 606208u, MH_SH_DOWN, down_len);
    mh_dbg_add(1, _wd); /* shared weights dma */
    for (uint32_t chunk = 0; chunk < nrows; chunk += MH_SH_CHUNK) {
        mh_dbg_inc(22);
        uint32_t nv = nrows - chunk;
        if (nv > MH_SH_CHUNK) nv = MH_SH_CHUNK;
        uint32_t tb_count = (nv + 31u) >> 5;
        uint64_t _q0 = mh_t0();
        for (uint32_t sub = 0; sub < nv; sub += 32u) {
            uint32_t nsub = nv - sub;
            if (nsub > 32u) nsub = 32u;
            hp_dma_copy(input + (chunk + sub) * 8192u, MH_SH_WWU,
                        nsub * 8192u);
            mh_pack_activation_range(MH_SH_WWU, nsub, 2048u,
                                     sub >> 5, MH_SH_WACT);
        }
        mh_dbg_add(2, _q0); /* shared input dma */
        mh_dbg_add(3, _q0); /* shared act pack 2048 (per subchunk) */
        uint32_t raw_off = 16u * tb_count * 2048u;
        uint64_t _pr0 = mh_t0();
        mh_proj_q4k((const uint8_t *)(uintptr_t)MH_SH_UP, MH_SH_WRAW,
                    16u, 8u, tb_count, MH_SH_WWU, MH_SH_WACT, 0x80000u);
        mh_proj_q4k((const uint8_t *)(uintptr_t)MH_SH_GATE,
                    MH_SH_WRAW + raw_off, 16u, 8u, tb_count,
                    MH_SH_WWU, MH_SH_WACT, 0x80000u);
        uint64_t _s0 = mh_t0();
        mh_swiglu_par(nv, tb_count, 0u, MH_SH_WRAW,
                      MH_SH_WRAW + raw_off, MH_SH_INTERP);
        mh_dbg_add(4, _s0); /* shared swiglu */
        uint64_t _p1 = mh_t0();
        mh_pack_activation_range(MH_SH_INTERP, nv, 512u, 0u, MH_SH_WACT);
        mh_dbg_add(5, _p1); /* shared act pack 512 */
        uint64_t _sc0 = mh_t0();
        volatile uint16_t *dst_tok =
            (volatile uint16_t *)(uintptr_t)MH_CHUNK_TOK_BASE;
        volatile float *dst_w = (volatile float *)(uintptr_t)MH_CHUNK_W_BASE;
        const volatile float *sw = (const volatile float *)(uintptr_t)MH_SHARED_BASE;
        for (uint32_t k = 0; k < nv; k++) {
            dst_tok[k] = (uint16_t)(chunk + k);
            dst_w[k] = sw[chunk + k];
        }
        if (q6)
            mh_proj_down_fmt(MH_SH_DOWN, 3u, 64u, 2u, tb_count, nv,
                             MH_SH_WRAW, MH_SH_WWU, MH_SH_WACT, 0u, 0x80000u);
        else
            mh_proj_down_fmt(MH_SH_DOWN, 0u, 64u, 2u, tb_count, nv,
                             MH_SH_WRAW, MH_SH_WWU, MH_SH_WACT, 0u, 0x80000u);
        mh_dbg_add(24, _pr0); /* shared projections total */
        mh_dbg_add(6, _sc0); /* shared scatter metadata + down */
    }
    mh_dbg_add(0, _st); /* shared total */
    return 0;
}

static int mh_run_routed(uint32_t va0, uint32_t va1, uint32_t va2,
                         uint32_t input, uint32_t nrows, uint32_t limit) {
    (void)nrows;
    uint64_t _rt = mh_t0();
    const volatile uint32_t *count = (const volatile uint32_t *)(uintptr_t)MH_COUNT_BASE;
    const volatile uint32_t *offset = (const volatile uint32_t *)(uintptr_t)MH_OFFSET_BASE;
    const volatile uint16_t *tok_id = (const volatile uint16_t *)(uintptr_t)MH_TOKID_BASE;
    const volatile float *tok_w = (const volatile float *)(uintptr_t)MH_TOKW_BASE;
    for (uint32_t e = 0; e < 256u; e++) {
        uint32_t cnt = count[e];
        if (!cnt) continue;
        uint32_t off = offset[e];
        uint64_t _wd0 = mh_t0();
        const uint32_t r_wu = cnt <= 3u ? MH_RFB_UP : MH_R_UP;
        const uint32_t r_wg = cnt <= 3u ? MH_RFB_GATE : MH_R_GATE;
        const uint32_t r_wd = cnt <= 3u ? MH_RFB_DOWN : MH_R_DOWN;
        mh_dma_chain3(va0 + e * 589824u, r_wu, 589824u,
                      va1 + e * 589824u, r_wg, 589824u,
                      va2 + e * 606208u, r_wd, 606208u);
        mh_dbg_add(7, _wd0); /* routed weights dma */
        if (cnt <= 3u) {
            mh_dbg_inc(19);
            uint64_t _f0 = mh_t0();
            for (uint32_t k = 0; k < cnt; k++) {
                uint32_t tok = tok_id[off + k];
                union { float f; uint32_t u; } wu = { tok_w[off + k] };
                hp_dma_copy(input + tok * 8192u, MH_FB_X, 8192u);
                ocdsp_moe_prepare_x((const float *)(uintptr_t)MH_FB_X,
                    (struct moe_block *)(uintptr_t)MH_FB_Q,
                    (struct q40_kblock *)(uintptr_t)MH_FB_KB, 64u);
                ocdsp_moe_stage_x(0u, (const void *)(uintptr_t)MH_FB_Q,
                                  (const void *)(uintptr_t)MH_FB_KB);
                ocdsp_moe_select(0u);
                ocdsp_moe_matrix(1, (const HVX_Vector *)(uintptr_t)MH_RFB_UP,
                                 (HVX_Vector *)(uintptr_t)MH_FB_PAIR, 0);
                ocdsp_moe_matrix(1, (const HVX_Vector *)(uintptr_t)MH_RFB_GATE,
                                 (HVX_Vector *)(uintptr_t)(MH_FB_PAIR + 2048u), 0);
                ocdsp_moe_activate_x(
                    (const HVX_Vector *)(uintptr_t)MH_FB_PAIR,
                    (HVX_Vector *)(uintptr_t)MH_FB_TMP, limit,
                    (const uint8_t *)(uintptr_t)MH_RFB_UP, 0,
                    (struct moe_block *)(uintptr_t)MH_FB_Y);
                ocdsp_moe_stage_y(0u, (const void *)(uintptr_t)MH_FB_Y);
                ocdsp_moe_select(0u);
                ocdsp_moe_matrix(3, (const HVX_Vector *)(uintptr_t)MH_RFB_DOWN,
                                 (HVX_Vector *)(uintptr_t)MH_FB_DOWN, 0);
                ocdsp_moe_accum_scale_bits(
                    (const HVX_Vector *)(uintptr_t)MH_FB_DOWN,
                    (HVX_Vector *)(uintptr_t)(MH_ACC_BASE + tok * 8192u),
                    wu.u, 1);
                hp_sync();
            }
            mh_dbg_add(26, _f0); /* HVX fallback experts */
            continue;
        }
        for (uint32_t base = 0; base < cnt; base += MH_R_CHUNK) {
            mh_dbg_inc(17);
            uint32_t nv = cnt - base;
            if (nv > MH_R_CHUNK) nv = MH_R_CHUNK;
            uint32_t tb_count = (nv + 31u) >> 5;
            uint64_t _g0 = mh_t0();
            mh_copy_chunk_meta(MH_TOKID_BASE + (off + base) * 2u,
                               MH_TOKW_BASE + (off + base) * 4u, nv, 0u);
            for (uint32_t sub = 0; sub < nv; sub += 64u) {
                uint32_t nsub = nv - sub;
                if (nsub > 64u) nsub = 64u;
                mh_dma_gather(MH_CHUNK_TOK_BASE + sub * 2u, input,
                              MH_R_WWU, nsub);
                mh_pack_activation_range(MH_R_WWU, nsub, 2048u,
                                         sub >> 5, MH_R_WACT);
            }
            mh_dbg_add(8, _g0); /* routed gather + up activation pack */
            mh_dbg_add(9, _g0); /* kept for phase compatibility */
            uint32_t raw_off = 16u * tb_count * 2048u;
            uint64_t _pr0 = mh_t0();
            mh_proj_q40((const uint8_t *)(uintptr_t)MH_R_UP, MH_R_WRAW,
                        16u, 64u, tb_count, MH_R_WWU, MH_R_WACT, 0x80000u);
            mh_proj_q40((const uint8_t *)(uintptr_t)MH_R_GATE,
                        MH_R_WRAW + raw_off, 16u, 64u, tb_count,
                        MH_R_WWU, MH_R_WACT, 0x80000u);
            uint64_t _s0 = mh_t0();
            mh_swiglu_par(nv, tb_count, limit, MH_R_WRAW,
                          MH_R_WRAW + raw_off, MH_R_INTERP);
            mh_dbg_add(10, _s0); /* routed swiglu */
            uint64_t _p1 = mh_t0();
            mh_pack_activation_range(MH_R_INTERP, nv, 512u, 0u, MH_R_WACT);
            mh_dbg_add(11, _p1); /* routed act pack 512 */
            mh_proj_down_fmt(MH_R_DOWN, 0u, 64u, 2u, tb_count, nv,
                             MH_R_WRAW, MH_R_WWU, MH_R_WACT, 1u, 0x80000u);
            mh_dbg_add(25, _pr0); /* routed projections total */
            uint64_t _sc0 = mh_t0();
            mh_dbg_add(12, _sc0); /* routed scatter (inside stream) */
        }
    }
    mh_dbg_add(13, _rt); /* routed total */
    return 0;
}

int ocdsp_moe_hmx_prefill(uint32_t va0, uint32_t va1, uint32_t va2, uint32_t va3,
                          uint32_t input, uint32_t output, uint32_t nrows,
                          uint32_t q6, uint32_t limit) {
    if (nrows < 1u || nrows > 512u) return -1;
    hp_sync();
    mh_hmx_init_bias();
    uint64_t _r0 = mh_t0();
    if (mh_route_and_dedup(va3, input, nrows)) return -1;
    mh_dbg_add(16, _r0); /* route+dedup */
    if (mh_run_shared(va3, input, nrows, q6 & 1u, limit)) return -1;
    if (mh_run_routed(va0, va1, va2, input, nrows, limit)) return -1;
    uint64_t _o0 = mh_t0();
    hp_sync();
    hp_dma_copy(MH_ACC_BASE, output, nrows * 8192u);
    hp_sync();
    mh_dbg_add(18, _o0); /* output dma */
    mh_dbg_inc(20);
    return 0;
}

#endif
