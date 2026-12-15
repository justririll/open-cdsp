/* Bare-metal Hexagon V73 4-thread HVX-accelerated on-NPU Transformer primitives (CMD_NN_OP = 36):
 *   0: RMSNorm        (4-thread, 128B HVX burst staging -> cached L1D)
 *   1: RoPE           (4-thread over heads, cached L1D head buffer)
 *   2: SwiGLU         (4-thread, 128B HVX burst staging -> cached L1D)
 *   3: Residual Add   (4-thread, 128B HVX burst staging -> cached L1D)
 *   4: Dequant Q4I8   (4-thread, 128B HVX burst staging -> cached L1D; supports dynamic [x_min,x_scale] ptr)
 *   5: GQA Attention  (4-thread over heads, FlashDecoding online softmax in L1D)
 *   6: Quant Q4I8 U8  (f32 x[k] -> packed 40B/32-elem s8 activation for op 33 + writes [x_min,x_scale])
 */

#include <stdint.h>
#include <stddef.h>
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"

extern int ocdsp_spawn_worker(int slot, void (*fn)(void *), void *arg);
extern void ocdsp_join_worker(int slot);

/* 128-byte aligned HVX burst copy (32 floats per instruction -> 32x fewer uncached arena txns). */
static inline void hvx_copy_f32(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0;
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0) {
        HVX_Vector *vd = (HVX_Vector *)dst;
        const HVX_Vector *vs = (const HVX_Vector *)src;
        uint32_t nv = n >> 5;
        for (uint32_t v = 0; v < nv; v++) vd[v] = vs[v];
        i = nv << 5;
    }
    for (; i < n; i++) dst[i] = src[i];
}

static inline void hvx_copy_i32(int32_t *dst, const int32_t *src, uint32_t n) {
    uint32_t i = 0;
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0) {
        HVX_Vector *vd = (HVX_Vector *)dst;
        const HVX_Vector *vs = (const HVX_Vector *)src;
        uint32_t nv = n >> 5;
        for (uint32_t v = 0; v < nv; v++) vd[v] = vs[v];
        i = nv << 5;
    }
    for (; i < n; i++) dst[i] = src[i];
}

static inline uint32_t f32_bits(float f) {
    union { float f; uint32_t u; } v = { f };
    return v.u;
}

/* ---- Fast freestanding math (zero libm dependency, < 1e-6 rel error) ---- */
static inline float fast_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } v = { x };
    v.u = 0x5f375a86u - (v.u >> 1);
    float r = v.f;
    r = r * (1.5f - 0.5f * x * r * r);
    r = r * (1.5f - 0.5f * x * r * r);
    r = r * (1.5f - 0.5f * x * r * r);
    return r;
}

static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.6931457519531250f;
    const float ln2_lo  = 1.4286067653301870e-6f;
    float kf = x * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { float f; uint32_t u; } scale;
    int exp_bits = k + 127;
    if (exp_bits <= 0) return 0.0f;
    if (exp_bits >= 255) exp_bits = 254;
    scale.u = (uint32_t)exp_bits << 23;
    return p * scale.f;
}

static inline float fast_lnf(float x) {
    union { float f; uint32_t u; } v = { x };
    int e = (int)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float l = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)));
    return l + (float)e * 0.69314718056f;
}

static inline void fast_sincosf(float x, float *s_out, float *c_out) {
    const float inv_pi = 0.3183098861837907f;
    const float pi_hi  = 3.1415925025939941f;
    const float pi_lo  = 1.5099579909783764e-7f;
    float kf = x * inv_pi;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float r = (x - (float)k * pi_hi) - (float)k * pi_lo;
    float r2 = r * r;
    float s = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333310f + r2 * (-0.0001984090f + r2 * 2.7526e-6f))));
    float c = 1.0f + r2 * (-0.5f + r2 * (0.041666664f + r2 * (-0.0013888868f + r2 * 2.4801587e-5f)));
    if (k & 1) { s = -s; c = -c; }
    *s_out = s;
    *c_out = c;
}

struct ocdsp_nn_call {
    uint32_t op;
    uint32_t n;
    uint32_t count;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t aux2;
    float fparam0;
    float fparam1;
    void *a;
    void *b;
    void *c;
    void *d;
    void *e;
    void *f;
};

struct par_arg {
    const struct ocdsp_nn_call *c;
    uint32_t tid;
    float extra0;
    float extra1;
    float *partials;
};

static void run_4t(void (*fn)(void *), const struct ocdsp_nn_call *c,
                   float extra0, float extra1, float *partials) {
    struct par_arg args[4];
    for (uint32_t t = 0; t < 4; t++) {
        args[t].c = c;
        args[t].tid = t;
        args[t].extra0 = extra0;
        args[t].extra1 = extra1;
        args[t].partials = partials;
    }
    for (int s = 0; s < 3; s++) ocdsp_spawn_worker(s, fn, &args[s + 1]);
    fn(&args[0]);
    for (int s = 0; s < 3; s++) ocdsp_join_worker(s);
}

/* ---- 0: 4-thread HVX-staged RMSNorm ---- */
static void rmsnorm_ss_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const float *x = (const float *)pa->c->a;
    uint32_t n = pa->c->n;
    uint32_t chunks = (n + 127u) >> 7;
    float buf[128] __attribute__((aligned(128)));
    float ss = 0.0f;
    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_f32(buf, x + off, lim);
        for (uint32_t i = 0; i < lim; i++) ss += buf[i] * buf[i];
    }
    pa->partials[pa->tid] = ss;
}

static void rmsnorm_scale_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const float *x = (const float *)pa->c->a;
    const float *w = (const float *)pa->c->b;
    float *y = (float *)pa->c->d;
    uint32_t n = pa->c->n;
    float s = pa->extra0;
    uint32_t chunks = (n + 127u) >> 7;
    float bx[128] __attribute__((aligned(128)));
    float bw[128] __attribute__((aligned(128)));
    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_f32(bx, x + off, lim);
        if (w) {
            hvx_copy_f32(bw, w + off, lim);
            for (uint32_t i = 0; i < lim; i++) bx[i] = bx[i] * s * bw[i];
        } else {
            for (uint32_t i = 0; i < lim; i++) bx[i] = bx[i] * s;
        }
        hvx_copy_f32(y + off, bx, lim);
    }
}

static void rmsnorm_multi_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const struct ocdsp_nn_call *c = pa->c;
    const float *x = (const float *)c->a;
    const float *w = (const float *)c->b;
    float *y = (float *)c->d;
    uint32_t n = c->n;
    uint32_t rows = c->count;
    float eps = c->fparam0;
    float inv_n = 1.0f / (float)n;
    float bx[256] __attribute__((aligned(128)));
    float bw[256] __attribute__((aligned(128)));
    if (w && n <= 256u) hvx_copy_f32(bw, w, n);
    for (uint32_t r = pa->tid; r < rows; r += 4) {
        const float *xr = x + (size_t)r * n;
        float *yr = y + (size_t)r * n;
        if (n <= 256u) {
            hvx_copy_f32(bx, xr, n);
            float ss = 0.0f;
            for (uint32_t i = 0; i < n; i++) ss += bx[i] * bx[i];
            float s = fast_rsqrtf(ss * inv_n + eps);
            if (w) for (uint32_t i = 0; i < n; i++) bx[i] = bx[i] * s * bw[i];
            else   for (uint32_t i = 0; i < n; i++) bx[i] = bx[i] * s;
            hvx_copy_f32(yr, bx, n);
        } else {
            float ss = 0.0f;
            for (uint32_t i = 0; i < n; i++) ss += xr[i] * xr[i];
            float s = fast_rsqrtf(ss * inv_n + eps);
            if (w) for (uint32_t i = 0; i < n; i++) yr[i] = xr[i] * s * w[i];
            else   for (uint32_t i = 0; i < n; i++) yr[i] = xr[i] * s;
        }
    }
}

static void nn_rmsnorm(const struct ocdsp_nn_call *c) {
    uint32_t rows = c->count ? c->count : 1;
    if (rows == 1) {
        float partials[4] = {0};
        run_4t(rmsnorm_ss_worker, c, 0.0f, 0.0f, partials);
        float ss = partials[0] + partials[1] + partials[2] + partials[3];
        float s = fast_rsqrtf(ss / (float)c->n + c->fparam0);
        run_4t(rmsnorm_scale_worker, c, s, 0.0f, NULL);
    } else {
        run_4t(rmsnorm_multi_worker, c, 0.0f, 0.0f, NULL);
    }
}

/* ---- 1: 4-thread cached NeoX RoPE ---- */
struct rope_ctx {
    float *x;
    uint32_t d;
    uint32_t n_heads;
    float sv[128];
    float cv[128];
};
struct rope_warg { const struct rope_ctx *rc; uint32_t tid; };

static void rope_worker(void *arg) {
    struct rope_warg *wa = (struct rope_warg *)arg;
    const struct rope_ctx *rc = wa->rc;
    uint32_t d = rc->d, half = d >> 1;
    float bx[256] __attribute__((aligned(128)));
    for (uint32_t h = wa->tid; h < rc->n_heads; h += 4) {
        float *xh = rc->x + (size_t)h * d;
        hvx_copy_f32(bx, xh, d);
        for (uint32_t i = 0; i < half; i++) {
            float x0 = bx[i], x1 = bx[i + half];
            float cv = rc->cv[i], sv = rc->sv[i];
            bx[i]        = x0 * cv - x1 * sv;
            bx[i + half] = x0 * sv + x1 * cv;
        }
        hvx_copy_f32(xh, bx, d);
    }
}

static void nn_rope(const struct ocdsp_nn_call *c) {
    struct rope_ctx rc;
    rc.x = (float *)c->a;
    rc.d = c->n;
    rc.n_heads = c->count ? c->count : 1;
    uint32_t half = rc.d >> 1;
    float pos = (float)c->aux0;
    float freq_base = c->fparam0 > 0.0f ? c->fparam0 : 1000000.0f;
    float ln_base = fast_lnf(freq_base);
    float inv_d = 1.0f / (float)rc.d;
    for (uint32_t i = 0; i < half; i++) {
        float inv_freq = fast_expf(-((float)(2u * i) * inv_d) * ln_base);
        fast_sincosf(pos * inv_freq, &rc.sv[i], &rc.cv[i]);
    }
    struct rope_warg wa[4] = { {&rc, 0}, {&rc, 1}, {&rc, 2}, {&rc, 3} };
    for (int s = 0; s < 3; s++) ocdsp_spawn_worker(s, rope_worker, &wa[s + 1]);
    rope_worker(&wa[0]);
    for (int s = 0; s < 3; s++) ocdsp_join_worker(s);
}

/* ---- 2: 4-thread HVX qf32 vectorized SwiGLU: y = (g / (1 + exp(-g))) * u ---- */
static inline HVX_Vector hvx_expf_qf32(HVX_Vector vx) {
    /* Clamp to [-87.0, 88.0] */
    HVX_Vector vlo = Q6_V_vsplat_R((int32_t)f32_bits(-87.0f));
    HVX_Vector vhi = Q6_V_vsplat_R((int32_t)f32_bits(88.0f));
    HVX_VectorPred qlo = Q6_Q_vcmp_gt_VsfVsf(vlo, vx);
    vx = Q6_V_vmux_QVV(qlo, vlo, vx);
    HVX_VectorPred qhi = Q6_Q_vcmp_gt_VsfVsf(vx, vhi);
    vx = Q6_V_vmux_QVV(qhi, vhi, vx);

    /* z = x * (1/ln2); k = round(z) using IEEE-754 magic 1.5 * 2^23 = 12582912.0f */
    HVX_Vector v_inv_ln2 = Q6_V_vsplat_R((int32_t)f32_bits(1.4426950408889634f));
    HVX_Vector v_magic   = Q6_V_vsplat_R((int32_t)f32_bits(12582912.0f));
    HVX_Vector vz = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv_ln2));
    HVX_Vector vt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vz, v_magic));
    HVX_Vector vk_i32 = Q6_Vw_vsub_VwVw(vt, v_magic);
    HVX_Vector vk_sf  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vt, v_magic));

    /* r = x - k * ln2 */
    HVX_Vector v_ln2_hi = Q6_V_vsplat_R((int32_t)f32_bits(0.6931457519531250f));
    HVX_Vector v_ln2_lo = Q6_V_vsplat_R((int32_t)f32_bits(1.4286068203094172e-6f));
    HVX_Vector vr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vsub_VsfVsf(vx, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk_sf, v_ln2_hi))),
        Q6_Vqf32_vmpy_VsfVsf(vk_sf, v_ln2_lo)));

    /* Degree-4 Horner polynomial: 1 + r*(1 + r*(0.5 + r*(1/6 + r*(1/24)))) */
    HVX_Vector c4 = Q6_V_vsplat_R((int32_t)f32_bits(0.0416666679f));
    HVX_Vector c3 = Q6_V_vsplat_R((int32_t)f32_bits(0.1666666716f));
    HVX_Vector c2 = Q6_V_vsplat_R((int32_t)f32_bits(0.5f));
    HVX_Vector c1 = Q6_V_vsplat_R((int32_t)f32_bits(1.0f));
    HVX_Vector p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vr, c4), c3));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vr, p), c2));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vr, p), c1));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vr, p), c1));

    /* Scale by 2^k via exponent bits */
    HVX_Vector v_exp = Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(vk_i32, 23));
    /* Zero out underflow (x <= -87) */
    return Q6_V_vmux_QVV(qlo, Q6_V_vzero(), v_exp);
}

static inline HVX_Vector hvx_rcpf_sf(HVX_Vector vd) {
    /* Fast IEEE-754 reciprocal + 2 Newton-Raphson steps (< 1e-6 rel error) */
    HVX_Vector v_magic = Q6_V_vsplat_R(0x7EF311C2);
    HVX_Vector v_two   = Q6_V_vsplat_R((int32_t)f32_bits(2.0f));
    HVX_Vector y = Q6_Vw_vsub_VwVw(v_magic, vd);
    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, y))));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, y))));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
}

static void swiglu_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const float *gate = (const float *)pa->c->a;
    const float *up   = (const float *)pa->c->b;
    float *y          = (float *)pa->c->d;
    uint32_t n = pa->c->n;
    uint32_t chunks = (n + 127u) >> 7;
    float bg[128] __attribute__((aligned(128)));
    float bu[128] __attribute__((aligned(128)));
    HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_one  = Q6_V_vsplat_R((int32_t)f32_bits(1.0f));
    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_f32(bg, gate + off, lim);
        hvx_copy_f32(bu, up + off, lim);
        uint32_t nv = lim >> 5;
        HVX_Vector *vg = (HVX_Vector *)bg;
        const HVX_Vector *vu = (const HVX_Vector *)bu;
        for (uint32_t v = 0; v < nv; v++) {
            HVX_Vector g = vg[v];
            HVX_Vector neg_g = Q6_V_vxor_VV(g, v_sign);
            HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, hvx_expf_qf32(neg_g)));
            HVX_Vector sig = hvx_rcpf_sf(denom);
            HVX_Vector silu = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, sig));
            vg[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu, vu[v]));
        }
        for (uint32_t i = nv << 5; i < lim; i++) {
            float g = bg[i];
            bg[i] = (g / (1.0f + fast_expf(-g))) * bu[i];
        }
        hvx_copy_f32(y + off, bg, lim);
    }
}

static void nn_swiglu(const struct ocdsp_nn_call *c) {
    run_4t(swiglu_worker, c, 0.0f, 0.0f, NULL);
}

/* ---- 3: 4-thread HVX-staged Residual Add ---- */
static void add_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const float *a = (const float *)pa->c->a;
    const float *b = (const float *)pa->c->b;
    float *y       = (float *)pa->c->d;
    uint32_t n = pa->c->n;
    uint32_t chunks = (n + 127u) >> 7;
    float ba[128] __attribute__((aligned(128)));
    float bb[128] __attribute__((aligned(128)));
    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_f32(ba, a + off, lim);
        hvx_copy_f32(bb, b + off, lim);
        for (uint32_t i = 0; i < lim; i++) ba[i] += bb[i];
        hvx_copy_f32(y + off, ba, lim);
    }
}

static void nn_add(const struct ocdsp_nn_call *c) {
    run_4t(add_worker, c, 0.0f, 0.0f, NULL);
}

/* ---- 4: 4-thread HVX-staged Dequant Q4I8 (+ optional Q4_K block bias) ----
 * aux0 == 0: c is const float *row_sum (or NULL)
 * aux0 == 1: c is const int32_t *q4i8_wsum (matches llama/open_cdsp_ggml.c directly!)
 * aux1 > 0:  f is const float *q4i8_bias[n * aux1], e is const float *x_sum[aux1] (Q4_K bias!)
 * aux1 == 0: if e != NULL, e is const float[2] { x_min, x_scale } from NN_OP_QUANT_Q4I8. */
static void dequant_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const int32_t *yi = (const int32_t *)pa->c->a;
    const float *rs   = (const float *)pa->c->b;
    const void *rsum  = (const void *)pa->c->c;
    float *y          = (float *)pa->c->d;
    const float *xsum = (const float *)pa->c->e;
    const float *bias = (const float *)pa->c->f;
    uint32_t n = pa->c->n;
    uint32_t i32_sum = pa->c->aux0;
    uint32_t kb = pa->c->aux1;
    float xs = pa->extra0, xm = pa->extra1;
    uint32_t chunks = (n + 127u) >> 7;
    int32_t bi[128] __attribute__((aligned(128)));
    float brs[128] __attribute__((aligned(128)));
    float bsum[128] __attribute__((aligned(128)));
    int32_t bsum_i[128] __attribute__((aligned(128)));
    float by[128] __attribute__((aligned(128)));
    float xs_loc[512] __attribute__((aligned(128)));
    int do_bias = (kb > 0u && kb <= 512u && bias && xsum);
    if (do_bias) {
        hvx_copy_f32(xs_loc, xsum, kb);
    }
    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_i32(bi, yi + off, lim);
        hvx_copy_f32(brs, rs + off, lim);
        if (rsum && i32_sum) {
            hvx_copy_i32(bsum_i, (const int32_t *)rsum + off, lim);
            for (uint32_t i = 0; i < lim; i++)
                by[i] = ((float)bi[i] * xs + (float)bsum_i[i] * xm) * brs[i];
        } else if (rsum) {
            hvx_copy_f32(bsum, (const float *)rsum + off, lim);
            for (uint32_t i = 0; i < lim; i++)
                by[i] = ((float)bi[i] * xs + bsum[i] * xm) * brs[i];
        } else {
            for (uint32_t i = 0; i < lim; i++)
                by[i] = ((float)bi[i] * xs) * brs[i];
        }
        if (do_bias) {
            for (uint32_t i = 0; i < lim; i++) {
                const float *wb = bias + (size_t)(off + i) * kb;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                uint32_t j = 0;
                for (; j + 4u <= kb; j += 4u) {
                    s0 += wb[j + 0] * xs_loc[j + 0];
                    s1 += wb[j + 1] * xs_loc[j + 1];
                    s2 += wb[j + 2] * xs_loc[j + 2];
                    s3 += wb[j + 3] * xs_loc[j + 3];
                }
                float s = (s0 + s1) + (s2 + s3);
                for (; j < kb; j++) s += wb[j] * xs_loc[j];
                by[i] += s;
            }
        }
        hvx_copy_f32(y + off, by, lim);
    }
}

static void nn_dequant_q4i8(const struct ocdsp_nn_call *c) {
    /* If aux1 == 0 and e != NULL, read [x_min, x_scale] dynamically written by NN_OP_QUANT_Q4I8. */
    float xs = c->fparam0;
    float xm = c->fparam1;
    if (c->aux1 == 0u && c->e) {
        const float *meta = (const float *)c->e;
        xm = meta[0];
        xs = meta[1];
    }
    run_4t(dequant_worker, c, xs, xm, NULL);
}

/* ---- 7: Fused 4-thread HVX qf32 Dequant(up) + Dequant(gate) + SwiGLU ----
 * Eliminates 2 extra thread-spawns and all intermediate tmp_u/tmp_g arena writes!
 *   a: int32_t yi_u[n] (yi_g is at (const int32_t *)((const uint8_t *)a + aux0))
 *   b: float   rs_u[n] (directly in MAP_USER slab, zero-copy!)
 *   c: int32_t ws_u[n] (directly in MAP_USER slab, zero-copy!)
 *   d: float   rs_g[n] (directly in MAP_USER slab, zero-copy!)
 *   e: int32_t ws_g[n] (directly in MAP_USER slab, zero-copy!)
 *   f: float   y_out[n] (in arena)
 *   fparam0 = x_scale, fparam1 = x_min, aux0 = byte stride from yi_u to yi_g. */
static void dequant_swiglu_worker(void *arg) {
    struct par_arg *pa = (struct par_arg *)arg;
    const int32_t *yi_u = (const int32_t *)pa->c->a;
    const int32_t *yi_g = (const int32_t *)((const uint8_t *)pa->c->a + pa->c->aux0);
    const float   *rs_u = (const float *)pa->c->b;
    const int32_t *ws_u = (const int32_t *)pa->c->c;
    const float   *rs_g = (const float *)pa->c->d;
    const int32_t *ws_g = (const int32_t *)pa->c->e;
    float *y            = (float *)pa->c->f;
    uint32_t n = pa->c->n;
    float xs = pa->extra0, xm = pa->extra1;
    uint32_t chunks = (n + 127u) >> 7;
    int32_t biu[128] __attribute__((aligned(128)));
    int32_t big[128] __attribute__((aligned(128)));
    float   brsu[128] __attribute__((aligned(128)));
    int32_t bwsu[128] __attribute__((aligned(128)));
    float   brsg[128] __attribute__((aligned(128)));
    int32_t bwsg[128] __attribute__((aligned(128)));
    float   bu[128] __attribute__((aligned(128)));
    float   bg[128] __attribute__((aligned(128)));
    HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_one  = Q6_V_vsplat_R((int32_t)f32_bits(1.0f));

    for (uint32_t ch = pa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= n) ? 128u : (n - off);
        hvx_copy_i32(biu,  yi_u + off, lim);
        hvx_copy_i32(big,  yi_g + off, lim);
        hvx_copy_f32(brsu, rs_u + off, lim);
        hvx_copy_i32(bwsu, ws_u + off, lim);
        hvx_copy_f32(brsg, rs_g + off, lim);
        hvx_copy_i32(bwsg, ws_g + off, lim);
        for (uint32_t i = 0; i < lim; i++) {
            bu[i] = ((float)biu[i] * xs + (float)bwsu[i] * xm) * brsu[i];
            bg[i] = ((float)big[i] * xs + (float)bwsg[i] * xm) * brsg[i];
        }
        uint32_t nv = lim >> 5;
        HVX_Vector *vg = (HVX_Vector *)bg;
        const HVX_Vector *vu = (const HVX_Vector *)bu;
        for (uint32_t v = 0; v < nv; v++) {
            HVX_Vector g = vg[v];
            HVX_Vector neg_g = Q6_V_vxor_VV(g, v_sign);
            HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, hvx_expf_qf32(neg_g)));
            HVX_Vector sig = hvx_rcpf_sf(denom);
            HVX_Vector silu = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, sig));
            vg[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu, vu[v]));
        }
        for (uint32_t i = nv << 5; i < lim; i++) {
            float g = bg[i];
            bg[i] = (g / (1.0f + fast_expf(-g))) * bu[i];
        }
        hvx_copy_f32(y + off, bg, lim);
    }
}

static void nn_dequant_swiglu(const struct ocdsp_nn_call *c) {
    run_4t(dequant_swiglu_worker, c, c->fparam0, c->fparam1, NULL);
}

/* ---- 5: 4-thread FlashDecoding GQA Attention (L1D cached q/o + cached KV-cache) ---- */
struct gqa_ctx {
    const float *q;
    const float *k_cache;
    const float *v_cache;
    float *out;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    float scale;
};
struct gqa_worker_arg { const struct gqa_ctx *ctx; uint32_t tid; };

static inline float hvx_hsum_qf32(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(v);
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sf;
    return tmp[0];
}

static void gqa_head_slice(const struct gqa_ctx *g, uint32_t tid) {
    uint32_t d = g->head_dim;
    uint32_t kv_stride = g->n_kv_heads * d;
    uint32_t gqa_ratio = g->n_heads / g->n_kv_heads;
    int use_hvx = ((d & 31u) == 0) && (d <= 256u) &&
                  ((((uintptr_t)g->k_cache | (uintptr_t)g->v_cache) & 127u) == 0);
    float q_loc[256] __attribute__((aligned(128)));
    float o_loc[256] __attribute__((aligned(128)));

    /* Fast path: group by KV head so all gqa_ratio Q heads share ONE K/V load per token! */
    if (use_hvx && gqa_ratio > 1u && gqa_ratio <= 8u && d <= 128u && g->n_kv_heads >= 4u) {
        uint32_t nv = d >> 5; /* <= 4 */
        HVX_Vector vq_grp[8][4];
        HVX_Vector vo_grp[8][4];
        float m_max[8], l_sum[8];
        HVX_Vector vzero = Q6_V_vzero();

        for (uint32_t kv_h = tid; kv_h < g->n_kv_heads; kv_h += 4) {
            uint32_t h0 = kv_h * gqa_ratio;
            for (uint32_t r = 0; r < gqa_ratio; r++) {
                hvx_copy_f32(q_loc, g->q + (size_t)(h0 + r) * d, d);
                const HVX_Vector *vqp = (const HVX_Vector *)q_loc;
                for (uint32_t j = 0; j < nv; j++) {
                    vq_grp[r][j] = vqp[j];
                    vo_grp[r][j] = vzero;
                }
                m_max[r] = -1e30f;
                l_sum[r] = 0.0f;
            }
            for (uint32_t t = 0; t < g->seq_len; t++) {
                const HVX_Vector *vk_ptr = (const HVX_Vector *)(g->k_cache + (size_t)t * kv_stride + (size_t)kv_h * d);
                const HVX_Vector *vv_ptr = (const HVX_Vector *)(g->v_cache + (size_t)t * kv_stride + (size_t)kv_h * d);
                HVX_Vector vk[4], vv[4];
                for (uint32_t j = 0; j < nv; j++) vk[j] = vk_ptr[j];
                for (uint32_t j = 0; j < nv; j++) vv[j] = vv_ptr[j];
                for (uint32_t r = 0; r < gqa_ratio; r++) {
                    HVX_Vector vacc = Q6_Vqf32_vmpy_VsfVsf(vq_grp[r][0], vk[0]);
                    for (uint32_t j = 1; j < nv; j++) {
                        vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(vq_grp[r][j], vk[j]));
                    }
                    float score = hvx_hsum_qf32(vacc) * g->scale;
                    if (score > m_max[r]) {
                        float rescale = fast_expf(m_max[r] - score);
                        HVX_Vector vr = Q6_V_vsplat_R((int32_t)f32_bits(rescale));
                        for (uint32_t j = 0; j < nv; j++) {
                            HVX_Vector scaled = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo_grp[r][j]), vr);
                            vo_grp[r][j] = Q6_Vqf32_vadd_Vqf32Vsf(scaled, vv[j]);
                        }
                        l_sum[r] = l_sum[r] * rescale + 1.0f;
                        m_max[r] = score;
                    } else {
                        float w = fast_expf(score - m_max[r]);
                        l_sum[r] += w;
                        HVX_Vector vw = Q6_V_vsplat_R((int32_t)f32_bits(w));
                        for (uint32_t j = 0; j < nv; j++) {
                            vo_grp[r][j] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_grp[r][j], Q6_Vqf32_vmpy_VsfVsf(vw, vv[j]));
                        }
                    }
                }
            }
            for (uint32_t r = 0; r < gqa_ratio; r++) {
                float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
                HVX_Vector vinv = Q6_V_vsplat_R((int32_t)f32_bits(inv_l));
                HVX_Vector *vop = (HVX_Vector *)o_loc;
                for (uint32_t j = 0; j < nv; j++) {
                    vop[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo_grp[r][j]), vinv));
                }
                hvx_copy_f32(g->out + (size_t)(h0 + r) * d, o_loc, d);
            }
        }
        return;
    }

    for (uint32_t h = tid; h < g->n_heads; h += 4) {
        uint32_t kv_h = h / gqa_ratio;
        const float *qh = g->q + (size_t)h * d;
        float *oh = g->out + (size_t)h * d;
        hvx_copy_f32(q_loc, qh, d);

        if (use_hvx) {
            uint32_t nv = d >> 5;
            HVX_Vector vq[8], vo[8];
            const HVX_Vector *vqp = (const HVX_Vector *)q_loc;
            HVX_Vector vzero = Q6_V_vzero();
            for (uint32_t j = 0; j < nv; j++) {
                vq[j] = vqp[j];
                vo[j] = vzero;
            }
            float m_max = -1e30f;
            float l_sum = 0.0f;
            for (uint32_t t = 0; t < g->seq_len; t++) {
                const HVX_Vector *vk = (const HVX_Vector *)(g->k_cache + (size_t)t * kv_stride + (size_t)kv_h * d);
                const HVX_Vector *vv = (const HVX_Vector *)(g->v_cache + (size_t)t * kv_stride + (size_t)kv_h * d);
                HVX_Vector vacc = Q6_Vqf32_vmpy_VsfVsf(vq[0], vk[0]);
                for (uint32_t j = 1; j < nv; j++) {
                    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(vq[j], vk[j]));
                }
                float score = hvx_hsum_qf32(vacc) * g->scale;
                if (score > m_max) {
                    float rescale = fast_expf(m_max - score);
                    HVX_Vector vr = Q6_V_vsplat_R((int32_t)f32_bits(rescale));
                    for (uint32_t j = 0; j < nv; j++) {
                        HVX_Vector scaled = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo[j]), vr);
                        vo[j] = Q6_Vqf32_vadd_Vqf32Vsf(scaled, vv[j]);
                    }
                    l_sum = l_sum * rescale + 1.0f;
                    m_max = score;
                } else {
                    float w = fast_expf(score - m_max);
                    l_sum += w;
                    HVX_Vector vw = Q6_V_vsplat_R((int32_t)f32_bits(w));
                    for (uint32_t j = 0; j < nv; j++) {
                        vo[j] = Q6_Vqf32_vadd_Vqf32Vqf32(vo[j], Q6_Vqf32_vmpy_VsfVsf(vw, vv[j]));
                    }
                }
            }
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            HVX_Vector vinv = Q6_V_vsplat_R((int32_t)f32_bits(inv_l));
            HVX_Vector *vop = (HVX_Vector *)o_loc;
            for (uint32_t j = 0; j < nv; j++) {
                vop[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vo[j]), vinv));
            }
            hvx_copy_f32(oh, o_loc, d);
            continue;
        }

        for (uint32_t i = 0; i < d; i++) o_loc[i] = 0.0f;
        float m_max = -1e30f;
        float l_sum = 0.0f;
        for (uint32_t t = 0; t < g->seq_len; t++) {
            const float *kt = g->k_cache + (size_t)t * kv_stride + (size_t)kv_h * d;
            const float *vt = g->v_cache + (size_t)t * kv_stride + (size_t)kv_h * d;
            float dot = 0.0f;
            for (uint32_t i = 0; i < d; i++) dot += q_loc[i] * kt[i];
            float score = dot * g->scale;
            if (score > m_max) {
                float rescale = fast_expf(m_max - score);
                for (uint32_t i = 0; i < d; i++) o_loc[i] *= rescale;
                l_sum = l_sum * rescale + 1.0f;
                m_max = score;
                for (uint32_t i = 0; i < d; i++) o_loc[i] += vt[i];
            } else {
                float w = fast_expf(score - m_max);
                l_sum += w;
                for (uint32_t i = 0; i < d; i++) o_loc[i] += w * vt[i];
            }
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (uint32_t i = 0; i < d; i++) o_loc[i] *= inv_l;
        hvx_copy_f32(oh, o_loc, d);
    }
}

static void gqa_worker_trampoline(void *arg) {
    const struct gqa_worker_arg *wa = (const struct gqa_worker_arg *)arg;
    gqa_head_slice(wa->ctx, wa->tid);
}

static void nn_gqa_attn(const struct ocdsp_nn_call *c) {
    uint32_t d = c->n;
    uint32_t n_heads = c->count;
    uint32_t n_kv_heads = c->aux0;
    uint32_t pos = c->aux1;
    const float *k_in = (const float *)c->b;
    const float *v_in = (const float *)c->c;
    float *k_cache = (float *)c->d;
    float *v_cache = (float *)c->e;
    uint32_t kv_elems = n_kv_heads * d;

    if (k_in && v_in) {
        hvx_copy_f32(k_cache + (size_t)pos * kv_elems, k_in, kv_elems);
        hvx_copy_f32(v_cache + (size_t)pos * kv_elems, v_in, kv_elems);
    }

    struct gqa_ctx g = {
        .q = (const float *)c->a,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .out = (float *)c->f,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = d,
        .seq_len = pos + 1u,
        .scale = (c->fparam0 > 0.0f) ? c->fparam0 : fast_rsqrtf((float)d),
    };
    struct gqa_worker_arg wa[3] = { { &g, 1 }, { &g, 2 }, { &g, 3 } };
    for (int s = 0; s < 3; s++) ocdsp_spawn_worker(s, gqa_worker_trampoline, &wa[s]);
    gqa_head_slice(&g, 0);
    for (int s = 0; s < 3; s++) ocdsp_join_worker(s);
}

/* ---- 6: 4-thread HVX-staged Quantize f32 x[k] -> 40B/32-elem op33 activation + [x_min, x_scale] ----
 * Matches pack_act_u8() in llama/open_cdsp_ggml.c bit-for-bit.
 * Groups 16 blocks (512 f32 -> 640 B = 5 exact 128B HVX vectors) so arena writes are 128B bursts! */
struct quant_ctx {
    const float *x;
    uint8_t *dst;
    uint32_t k;
    float xmin;
    float inv;
    float pmin[4];
    float pmax[4];
};
struct quant_warg { struct quant_ctx *qc; uint32_t tid; };

static void quant_minmax_worker(void *arg) {
    struct quant_warg *wa = (struct quant_warg *)arg;
    struct quant_ctx *qc = wa->qc;
    uint32_t chunks = (qc->k + 127u) >> 7;
    float bx[128] __attribute__((aligned(128)));
    float mn = 1e30f, mx = -1e30f;
    for (uint32_t ch = wa->tid; ch < chunks; ch += 4) {
        uint32_t off = ch << 7;
        uint32_t lim = (off + 128u <= qc->k) ? 128u : (qc->k - off);
        hvx_copy_f32(bx, qc->x + off, lim);
        for (uint32_t i = 0; i < lim; i++) {
            if (bx[i] < mn) mn = bx[i];
            if (bx[i] > mx) mx = bx[i];
        }
    }
    qc->pmin[wa->tid] = mn;
    qc->pmax[wa->tid] = mx;
}

static inline void quant_block32(const float *bx, uint8_t *blk, float xmin, float inv) {
    int32_t sum_lo = 0, sum_hi = 0;
    for (uint32_t j = 0; j < 16; j++) {
        int v0 = (int)((bx[j] - xmin) * inv + 0.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 255) v0 = 255;
        int8_t s0 = (int8_t)(v0 - 128);
        blk[j] = (uint8_t)s0;
        sum_lo += s0;
        int v1 = (int)((bx[j + 16] - xmin) * inv + 0.5f);
        if (v1 < 0) v1 = 0; else if (v1 > 255) v1 = 255;
        int8_t s1 = (int8_t)(v1 - 128);
        blk[j + 16] = (uint8_t)s1;
        sum_hi += s1;
    }
    *(int32_t *)(blk + 32) = -8 * sum_lo;
    *(int32_t *)(blk + 36) = -8 * sum_hi;
}

static void quant_pack_worker(void *arg) {
    struct quant_warg *wa = (struct quant_warg *)arg;
    struct quant_ctx *qc = wa->qc;
    uint32_t kb = qc->k >> 5;
    uint32_t ng16 = kb >> 4; /* groups of 16 blocks = 512 f32 -> 640 B = 5 HVX vectors */
    float bx[128] __attribute__((aligned(128)));
    uint8_t out640[640] __attribute__((aligned(128)));
    int dst_aligned = (((uintptr_t)qc->dst & 127u) == 0);

    for (uint32_t g = wa->tid; g < ng16; g += 4) {
        uint32_t bi0 = g << 4;
        for (uint32_t q = 0; q < 4; q++) {
            hvx_copy_f32(bx, qc->x + ((bi0 + (q << 2)) << 5), 128);
            for (uint32_t b = 0; b < 4; b++) {
                quant_block32(bx + (b << 5), out640 + ((q << 2) + b) * 40u, qc->xmin, qc->inv);
            }
        }
        uint8_t *dst_g = qc->dst + (size_t)g * 640u;
        if (dst_aligned) {
            HVX_Vector *vd = (HVX_Vector *)dst_g;
            const HVX_Vector *vs = (const HVX_Vector *)out640;
            for (uint32_t v = 0; v < 5; v++) vd[v] = vs[v];
        } else {
            uint32_t *wd = (uint32_t *)dst_g;
            const uint32_t *ws = (const uint32_t *)out640;
            for (uint32_t w = 0; w < 160; w++) wd[w] = ws[w];
        }
    }
    /* Tail blocks (< 16) handled by tid 0 with 32-bit word stores */
    if (wa->tid == 0) {
        for (uint32_t bi = ng16 << 4; bi < kb; bi++) {
            hvx_copy_f32(bx, qc->x + (bi << 5), 32);
            quant_block32(bx, out640, qc->xmin, qc->inv);
            uint32_t *wd = (uint32_t *)(qc->dst + (size_t)bi * 40u);
            const uint32_t *ws = (const uint32_t *)out640;
            for (uint32_t w = 0; w < 10; w++) wd[w] = ws[w];
        }
    }
}

static void nn_quant_q4i8(const struct ocdsp_nn_call *c) {
    struct quant_ctx qc;
    qc.x = (const float *)c->a;
    qc.dst = (uint8_t *)c->d;
    qc.k = c->n;
    struct quant_warg wa[4] = { {&qc, 0}, {&qc, 1}, {&qc, 2}, {&qc, 3} };
    for (int s = 0; s < 3; s++) ocdsp_spawn_worker(s, quant_minmax_worker, &wa[s + 1]);
    quant_minmax_worker(&wa[0]);
    for (int s = 0; s < 3; s++) ocdsp_join_worker(s);

    float xmin = qc.pmin[0], xmax = qc.pmax[0];
    for (int t = 1; t < 4; t++) {
        if (qc.pmin[t] < xmin) xmin = qc.pmin[t];
        if (qc.pmax[t] > xmax) xmax = qc.pmax[t];
    }
    float span = xmax - xmin;
    float xs = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
    qc.xmin = xmin;
    qc.inv = (span > 1e-12f) ? (255.0f / span) : 0.0f;
    float *meta = (float *)c->e;
    if (meta) {
        meta[0] = xmin + 128.0f * xs;
        meta[1] = xs;
    }

    for (int s = 0; s < 3; s++) ocdsp_spawn_worker(s, quant_pack_worker, &wa[s + 1]);
    quant_pack_worker(&wa[0]);
    for (int s = 0; s < 3; s++) ocdsp_join_worker(s);
}

uint32_t ocdsp_nn_exec(const struct ocdsp_nn_call *c) {
    switch (c->op) {
        case 0: nn_rmsnorm(c);      return 0;
        case 1: nn_rope(c);         return 0;
        case 2: nn_swiglu(c);       return 0;
        case 3: nn_add(c);          return 0;
        case 4: nn_dequant_q4i8(c); return 0;
        case 5: nn_gqa_attn(c);     return 0;
        case 6: nn_quant_q4i8(c);    return 0;
        case 7: nn_dequant_swiglu(c); return 0;
        default:                     return 0xdead0001u;
    }
}
