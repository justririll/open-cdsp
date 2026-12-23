#pragma once
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
// Internal to open_cdsp_ggml.c. The hook serializes arena and cache access.
// All mappings belong to the same device fd and are released at close.
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "open_cdsp_q40.h"

/* OPEN_CDSP_PREFILL_VERIFY=1: compare HMX dense/HC outputs against the
 * chunked 4-token HVX path on the same inputs and print aggregate metrics. */
static uint64_t pv_dense_calls, pv_dense_tokens, pv_dense_elems;
static uint64_t pv_dense_top1_ok, pv_dense_top1_total;
static double pv_dense_err, pv_dense_norm, pv_dense_max;
static uint64_t pv_hc_calls, pv_hc_tokens, pv_hc_elems, pv_hc_inj_elems;
static uint64_t pv_hc_top1_ok, pv_hc_top1_total;
static double pv_hc_err, pv_hc_norm, pv_hc_max;
static double pv_hc_inj_err, pv_hc_inj_norm, pv_hc_inj_max;

static void pv_add_hc(const float *got, const float *ref, size_t elems,
                      size_t feat, size_t tokens,
                      const float *igot, const float *iref, size_t ielems);

/* Exact FP32 reference for the FP16 HMX verification mode: dequantize
 * GGUF Q4_K/Q6_K weights and multiply on the host CPU (pthread + NEON). */
#define PV_REF_TH 12
struct pv_gemm_arg {
    int type, K, M, ntok, r0, r1;
    const uint8_t *w;
    const float *x;
    float *y;
};
static inline float pv_ref_half(const uint8_t *p) {
    _Float16 h;
    memcpy(&h, p, 2);
    return (float)h;
}
static inline void pv_ref_q4k_scale_min(int j, const uint8_t *q, int *d, int *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
static inline float pv_ref_dot256(const float *a, const float *b) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 16) {
        s0 = vmlaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vmlaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vmlaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vmlaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    return vaddvq_f32(s);
}
static void *pv_ref_gemm_worker(void *arg) {
    struct pv_gemm_arg *a = (struct pv_gemm_arg *)arg;
    const int ntok = a->ntok, K = a->K, M = a->M;
    const int blocks = K >> 8;
    const int bsz = a->type == GGML_TYPE_Q6_K ? 210 : 144;
    const size_t row_bytes = (size_t)blocks * (size_t)bsz;
    float *acc = (float *)malloc((size_t)ntok * sizeof(float));
    if (!acc) return NULL;
    float wv[256] __attribute__((aligned(16)));
    for (int r = a->r0; r < a->r1; r++) {
        memset(acc, 0, (size_t)ntok * sizeof(float));
        const uint8_t *wr = a->w + (size_t)r * row_bytes;
        for (int sb = 0; sb < blocks; sb++) {
            const uint8_t *blk = wr + (size_t)sb * (size_t)bsz;
            if (a->type == GGML_TYPE_Q4_K) {
                const float d = pv_ref_half(blk);
                const float dmin = pv_ref_half(blk + 2);
                const uint8_t *scp = blk + 4;
                const uint8_t *qs = blk + 16;
                for (int t = 0; t < 8; t++) {
                    int sc, mn;
                    pv_ref_q4k_scale_min(t, scp, &sc, &mn);
                    const float ds = d * (float)sc, ms = dmin * (float)mn;
                    const uint8_t *q = qs + (t >> 1) * 32;
                    const int sh = (t & 1) * 4;
                    float *dst = wv + t * 32;
                    for (int i = 0; i < 32; i++)
                        dst[i] = ds * (float)((q[i] >> sh) & 15) - ms;
                }
            } else {
                const float d = pv_ref_half(blk + 208);
                for (int t = 0; t < 8; t++) {
                    const int qlo = (t >> 2) * 64 + (t & 1) * 32;
                    const int shl = (t & 2) * 2;
                    const int qho = 128 + (t >> 2) * 32;
                    const int shh = 2 * (t & 3);
                    float *dst = wv + t * 32;
                    for (int i = 0; i < 32; i++) {
                        int lo = (blk[qlo + i] >> shl) & 15;
                        int hi = (blk[qho + i] >> shh) & 3;
                        int sc = (int)(int8_t)blk[192 + 2 * t + (i >> 4)];
                        int q = (lo | (hi << 4)) - 32;
                        dst[i] = d * (float)sc * (float)q;
                    }
                }
            }
            const int koff = sb << 8;
            for (int t = 0; t < ntok; t++)
                acc[t] += pv_ref_dot256(wv, a->x + (size_t)t * (size_t)K + koff);
        }
        for (int t = 0; t < ntok; t++)
            a->y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
    }
    free(acc);
    return NULL;
}
static int pv_ref_gemm(const struct ggml_tensor *wgt, const float *x, int ntok, float *y) {
    if (!wgt || !x || !y || ntok < 1 || ntok > 256) return -1;
    int type = (int)wgt->type;
    int K = (int)wgt->ne[0], M = (int)wgt->ne[1];
    if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K) ||
        K < 256 || (K & 255) || M < 1) return -1;
    int nth = M < PV_REF_TH ? M : PV_REF_TH;
    if (nth < 1) nth = 1;
    pthread_t th[PV_REF_TH];
    struct pv_gemm_arg args[PV_REF_TH];
    int made = 0;
    for (int i = 0; i < nth; i++) {
        int r0 = (int)((long long)M * i / nth);
        int r1 = (int)((long long)M * (i + 1) / nth);
        args[i] = (struct pv_gemm_arg){type, K, M, ntok, r0, r1,
                                       (const uint8_t *)wgt->data, x, y};
        if (r1 > r0) {
            if (pthread_create(&th[i], NULL, pv_ref_gemm_worker, &args[i]) != 0)
                pv_ref_gemm_worker(&args[i]);
            else
                made |= 1 << i;
        }
    }
    for (int i = 0; i < nth; i++)
        if (made & (1 << i)) pthread_join(th[i], NULL);
    return 0;
}
static int pv_hc_ref_nonsuper(const struct ggml_tensor *down_node,
                              const struct ggml_tensor *inject_node,
                              float scale_s, float scale_b,
                              enum ggml_unary_op unary,
                              const struct ggml_tensor *up_node) {
    const struct ggml_tensor *x = down_node->src[1];
    int nrows = (int)ggml_nrows(down_node);
    if (nrows < 1 || nrows > 256) return -1;
    float *di = (float *)malloc((size_t)nrows * 256 * sizeof(float));
    float *inj = (float *)malloc((size_t)nrows * 4 * sizeof(float));
    float *rank = (float *)malloc((size_t)nrows * 256 * sizeof(float));
    if (!di || !inj || !rank) { free(di); free(inj); free(rank); return -1; }
    int rc = pv_ref_gemm(down_node->src[0], (const float *)x->data, nrows, di);
    if (!rc) rc = pv_ref_gemm(inject_node->src[0], (const float *)x->data, nrows, inj);
    if (rc) { free(di); free(inj); free(rank); return -1; }
    for (size_t i = 0; i < (size_t)nrows * 256; i++) {
        float v = di[i] * scale_s + scale_b;
        float sg = 1.0f / (1.0f + expf(-v));
        rank[i] = unary == GGML_UNARY_OP_SILU ? v * sg : sg;
    }
    memcpy(inject_node->data, inj, (size_t)nrows * 4 * sizeof(float));
    rc = pv_ref_gemm(up_node->src[0], rank, nrows, (float *)up_node->data);
    free(di); free(inj); free(rank);
    return rc;
}
static int pv_hc_ref_super(const struct ggml_tensor *rn_node,
                           const struct ggml_tensor *down_node,
                           const struct ggml_tensor *inject_node,
                           float scale_s, float scale_b,
                           enum ggml_unary_op unary,
                           const struct ggml_tensor *up_node,
                           const struct ggml_tensor *mixed_node) {
    const struct ggml_tensor *hin = rn_node->src[0];
    const struct ggml_tensor *norm = rn_node->src[1];
    int nrows = (int)ggml_nrows(rn_node);
    if (nrows < 1 || nrows > 256) return -1;
    int ng = rn_node->op_params[1];
    if (ng < 1 || ng > 8) return -1;
    int ne0 = 8192 / ng;
    float eps, mix_scale;
    memcpy(&eps, rn_node->op_params, 4);
    memcpy(&mix_scale, (const char *)mixed_node->op_params + 4, 4);
    const float *h = (const float *)hin->data;
    const float *wn = (const float *)norm->data;
    float *xn = (float *)malloc((size_t)nrows * 8192 * sizeof(float));
    float *di = (float *)malloc((size_t)nrows * 256 * sizeof(float));
    float *inj = (float *)malloc((size_t)nrows * 4 * sizeof(float));
    float *rank = (float *)malloc((size_t)nrows * 256 * sizeof(float));
    float *up = (float *)malloc((size_t)nrows * 8192 * sizeof(float));
    if (!xn || !di || !inj || !rank || !up) {
        free(xn); free(di); free(inj); free(rank); free(up); return -1;
    }
    for (int t = 0; t < nrows; t++) {
        for (int g = 0; g < ng; g++) {
            int off = g * ne0;
            double sum = 0.0;
            for (int j = 0; j < ne0; j++) {
                float v = h[(size_t)t * 8192 + off + j];
                sum += (double)v * (double)v;
            }
            float rms = 1.0f / sqrtf((float)(sum / (double)ne0) + eps);
            for (int j = 0; j < ne0; j++) {
                size_t idx = (size_t)t * 8192 + off + j;
                xn[idx] = (rms * wn[off + j]) * h[idx];
            }
        }
    }
    int rc = pv_ref_gemm(down_node->src[0], xn, nrows, di);
    if (!rc) rc = pv_ref_gemm(inject_node->src[0], xn, nrows, inj);
    if (!rc) {
        for (size_t i = 0; i < (size_t)nrows * 256; i++) {
            float v = di[i] * scale_s + scale_b;
            float sg = 1.0f / (1.0f + expf(-v));
            rank[i] = unary == GGML_UNARY_OP_SILU ? v * sg : sg;
        }
        rc = pv_ref_gemm(up_node->src[0], rank, nrows, up);
    }
    if (!rc) {
        int nm = (int)mixed_node->ne[0];
        int nadd = 8192 / nm;
        for (int t = 0; t < nrows; t++) {
            for (int j = 0; j < nm; j++) {
                double acc = 0.0;
                for (int r = 0; r < nadd; r++) {
                    size_t idx = (size_t)t * 8192 + (size_t)r * (size_t)nm + (size_t)j;
                    double g = up[idx];
                    double u = xn[idx];
                    acc += u / (1.0 + exp(-g));
                }
                ((float *)mixed_node->data)[(size_t)t * (size_t)nm + (size_t)j] =
                    (float)(mix_scale * acc);
            }
        }
        memcpy(inject_node->data, inj, (size_t)nrows * 4 * sizeof(float));
    }
    free(xn); free(di); free(inj); free(rank); free(up);
    return rc;
}

static void pv_add_dense(const float *got, const float *ref, size_t elems,
                         size_t feat, size_t tokens) {
    for (size_t i = 0; i < elems; i++) {
        double g = got[i], r = ref[i];
        double d = g - r;
        pv_dense_err += d * d;
        pv_dense_norm += r * r;
        double ad = fabs(d);
        if (ad > pv_dense_max) pv_dense_max = ad;
    }
    if (feat && tokens && feat * tokens == elems) {
        for (size_t t = 0; t < tokens; t++) {
            const float *g = got + t * feat, *r = ref + t * feat;
            size_t gi = 0, ri = 0;
            for (size_t i = 1; i < feat; i++) {
                if (g[i] > g[gi]) gi = i;
                if (r[i] > r[ri]) ri = i;
            }
            pv_dense_top1_total++;
            if (gi == ri) pv_dense_top1_ok++;
        }
    }
    {
        static int dbgn;
        double e = 0, nn = 0;
        for (size_t i = 0; i < elems; i++) {
            double d = (double)got[i] - (double)ref[i];
            e += d * d; nn += (double)ref[i] * (double)ref[i];
        }
        double rel = nn > 0 ? sqrt(e / nn) : 0;
        if (rel > 0.01 && dbgn < 12) {
            fprintf(stderr, "PV_DENSE_BAD n=%d feat=%zu tok=%zu rel=%.5g max=%.5g\n",
                    dbgn, feat, tokens, rel, pv_dense_max);
            for (size_t t = 0; t < tokens && t < 8; t++) {
                fprintf(stderr, "  t%zu blocks:", t);
                for (size_t b = 0; b < feat && b < 256; b += 32) {
                    double te = 0, tn = 0;
                    for (size_t j = b; j < b + 32 && j < feat; j++) {
                        double d = (double)got[t*feat+j] - (double)ref[t*feat+j];
                        te += d*d; tn += (double)ref[t*feat+j]*(double)ref[t*feat+j];
                    }
                    fprintf(stderr, " %.2g", tn>0?sqrt(te/tn):0);
                }
                fprintf(stderr, "\n");
            }
            dbgn++;
        }
    }
    pv_dense_calls++;
    pv_dense_tokens += tokens;
    pv_dense_elems += elems;
}

static void pv_add_hc(const float *got, const float *ref, size_t elems,
                      size_t feat, size_t tokens,
                      const float *igot, const float *iref, size_t ielems) {
    for (size_t i = 0; i < elems; i++) {
        double g = got[i], r = ref[i];
        double d = g - r;
        pv_hc_err += d * d;
        pv_hc_norm += r * r;
        double ad = fabs(d);
        if (ad > pv_hc_max) pv_hc_max = ad;
    }
    for (size_t i = 0; i < ielems; i++) {
        double g = igot[i], r = iref[i];
        double d = g - r;
        pv_hc_inj_err += d * d;
        pv_hc_inj_norm += r * r;
        double ad = fabs(d);
        if (ad > pv_hc_inj_max) pv_hc_inj_max = ad;
    }
    if (feat && tokens && feat * tokens == elems) {
        for (size_t t = 0; t < tokens; t++) {
            const float *g = got + t * feat, *r = ref + t * feat;
            size_t gi = 0, ri = 0;
            for (size_t i = 1; i < feat; i++) {
                if (g[i] > g[gi]) gi = i;
                if (r[i] > r[ri]) ri = i;
            }
            pv_hc_top1_total++;
            if (gi == ri) pv_hc_top1_ok++;
        }
    }
    pv_hc_calls++;
    pv_hc_tokens += tokens;
    pv_hc_elems += elems;
    pv_hc_inj_elems += ielems;
}

void open_cdsp_prefill_verify_report(void);
void open_cdsp_prefill_verify_report(void) {
    if (pv_dense_calls) {
        double rel = pv_dense_norm > 0 ? sqrt(pv_dense_err / pv_dense_norm) : 0.0;
        fprintf(stderr, "PREFILL_VERIFY DENSE calls=%llu tokens=%llu elems=%llu "
                "rel_l2=%.9g max_abs=%.9g top1=%llu/%llu\n",
                (unsigned long long)pv_dense_calls,
                (unsigned long long)pv_dense_tokens,
                (unsigned long long)pv_dense_elems,
                rel, pv_dense_max,
                (unsigned long long)pv_dense_top1_ok,
                (unsigned long long)pv_dense_top1_total);
    }
    if (pv_hc_calls) {
        double rel = pv_hc_norm > 0 ? sqrt(pv_hc_err / pv_hc_norm) : 0.0;
        double irel = pv_hc_inj_norm > 0 ? sqrt(pv_hc_inj_err / pv_hc_inj_norm) : 0.0;
        fprintf(stderr, "PREFILL_VERIFY HC calls=%llu tokens=%llu elems=%llu "
                "rel_l2=%.9g max_abs=%.9g top1=%llu/%llu "
                "inject_rel_l2=%.9g inject_max_abs=%.9g\n",
                (unsigned long long)pv_hc_calls,
                (unsigned long long)pv_hc_tokens,
                (unsigned long long)pv_hc_elems,
                rel, pv_hc_max,
                (unsigned long long)pv_hc_top1_ok,
                (unsigned long long)pv_hc_top1_total,
                irel, pv_hc_inj_max);
    }
}
/* HMX dense/HC output is row-tile-major: [row_tile][token][32] FP32.
 * Copy a chunk into the token-major GGML tensor layout. */
static void hmx_copy_rowtile_chunk(char *ydata, const float *src, int nrows,
                                   unsigned feat, unsigned start, unsigned part) {
    for (unsigned rt = 0; rt * 32u < part; rt++) {
        unsigned c = part - rt * 32u;
        if (c > 32u) c = 32u;
        const float *sb = src + (size_t)rt * (size_t)nrows * 32u;
        for (int t = 0; t < nrows; t++)
            memcpy(ydata + (size_t)t * feat * 4u + (size_t)(start + rt * 32u) * 4u,
                   sb + (size_t)t * 32u, (size_t)c * 4u);
    }
}

static void hmx_copy_rowtile_full(float *ydst, const float *src, int nrows,
                                  unsigned feat) {
    hmx_copy_rowtile_chunk((char *)ydst, src, nrows, feat, 0, feat);
}

static int dense_wide;
static uint64_t wide_calls, wide_projections, wide_cycles;
static uint64_t wide_q40_calls, wide_q40_projections, wide_q40_cycles, wide_q40_bytes;
static uint64_t wg_calls[3], wg_projections[3], wg_cycles[3], wg_bytes[3];
static uint64_t wg_ioctl_ns[3], wg_copy_ns[3], wg_build_ns[3];
struct wide_entry {
    const void *data;
    uint32_t cols, rows, fmt, handle;
};
static struct wide_entry wide_cache[768];
static size_t wide_count;

#define WIDE_ARENA_ALIGN (2u << 20)
static uint8_t *wide_arena_next;
static size_t wide_arena_left, wide_arena_total, wide_arena_huge, wide_arena_used;
static int wide_arena_ready, wide_arena_attempted;

static size_t wide_range_anon_huge(uintptr_t lo, size_t len) {
    uintptr_t hi = lo + len;
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    char line[256];
    unsigned long a = 0, b = 0;
    size_t total = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long ta, tb;
        if (sscanf(line, "%lx-%lx", &ta, &tb) == 2) {
            a = ta;
            b = tb;
            continue;
        }
        if (!strncmp(line, "AnonHugePages:", 14) && a == lo && b == hi)
            total += strtoul(line + 14, NULL, 10) * 1024ULL;
    }
    fclose(f);
    return total;
}

static void wide_arena_init(void) {
    if (wide_arena_attempted) return;
    wide_arena_attempted = 1;
    const char *enabled = getenv("OPEN_CDSP_DENSE_WIDE");
    if (!enabled || !*enabled || !strcmp(enabled, "0")) return;
    size_t mb = 1800;
    const char *env_mb = getenv("OPEN_CDSP_WIDE_ARENA_MB");
    if (env_mb && *env_mb) mb = strtoul(env_mb, NULL, 0);
    if (!mb) return;
    size_t limit = 24576ULL << 20;
    const char *cache = getenv("OPEN_CDSP_CACHE_MB");
    if (cache && *cache) limit = strtoul(cache, NULL, 0) << 20;
    size_t span = (mb << 20) & ~(size_t)(WIDE_ARENA_ALIGN - 1);
    if (!span || limit < span + (256ULL << 20)) return;
    size_t avail = get_mem_available_bytes();
    if (avail && avail < span + (1536ULL << 20)) return;
    uint8_t *raw = mmap(NULL, span + WIDE_ARENA_ALIGN, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return;
    size_t skip = -(uintptr_t)raw & (WIDE_ARENA_ALIGN - 1);
    uint8_t *buf = raw + skip;
    if (skip) munmap(raw, skip);
    munmap(buf + span, WIDE_ARENA_ALIGN - skip);
    madvise(buf, span, MADV_HUGEPAGE);
    memset(buf, 0, span);
    for (int attempt = 0; attempt < 3; attempt++) {
        madvise(buf, span, MADV_COLLAPSE);
        size_t huge = wide_range_anon_huge((uintptr_t)buf, span);
        wide_arena_huge = huge;
        if (huge == span) break;
    }
    if (wide_arena_huge != span) {
        fprintf(stderr, "open-cdsp: wide arena THP incomplete %zu/%zu MB, falling back\n",
                wide_arena_huge >> 20, span >> 20);
        munmap(buf, span);
        return;
    }
    /* Keep the pre-faulted THP arena from being split or swapped while a large
     * hugetlb MoE reservation leaves little free RAM during the first token. */
    mlock(buf, span);
    wide_arena_next = buf;
    wide_arena_left = span;
    wide_arena_total = span;
    wide_arena_ready = 1;
    fprintf(stderr, "open-cdsp: wide arena %zu MB, THP %zu MB\n",
            span >> 20, wide_arena_huge >> 20);
}

__attribute__((constructor))
static void wide_arena_ctor(void) {
    wide_arena_init();
}

static uint8_t *wide_arena_alloc(size_t span) {
    span = (span + WIDE_ARENA_ALIGN - 1) & ~(size_t)(WIDE_ARENA_ALIGN - 1);
    if (!wide_arena_ready || span > wide_arena_left) return NULL;
    uint8_t *p = wide_arena_next;
    wide_arena_next += span;
    wide_arena_left -= span;
    wide_arena_used += span;
    return p;
}

static int wide_eligible(const struct ggml_tensor *y) {
    const struct ggml_tensor *w=y->src[0], *x=y->src[1];
    if (!w || !x || !w->data || !x->data || !y->data ||
        x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        w->ne[2]!=1 || w->ne[3]!=1 || x->ne[2]!=1 || x->ne[3]!=1 ||
        y->ne[2]!=1 || y->ne[3]!=1 || strstr(w->name,"_shexp.")) return 0;
    int nrows = (int)ggml_nrows(x);
    if (nrows < 1 || nrows > open_cdsp_rows_limit() || ggml_nrows(y) != nrows) return 0;
    if (ggml_nelements(x)!=w->ne[0]*nrows || x->ne[0]!=w->ne[0] ||
        ggml_nelements(y)!=w->ne[1]*nrows || y->ne[0]!=w->ne[1]) return 0;
    if (w->type==GGML_TYPE_BF16)
        return w->ne[0]==2048 && w->ne[1]==128 && nrows <= open_cdsp_hvx_rows_limit();
    if (w->type==GGML_TYPE_Q4_0)
        return dense_q40_enabled && nrows == 1 && w->ne[0] == 2048 &&
            w->ne[1] > 0 && w->ne[1] <= 262144 && !(w->ne[1] % 512);
    return (w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q6_K) &&
        w->ne[0]>=256 && w->ne[0]<=8192 && !(w->ne[0]%256) &&
        w->ne[1]>0 && w->ne[1]<=262144;
}

static inline unsigned wide_dest_vecs(unsigned fmt) {
    return fmt == 17 ? 36 : fmt ? 53 : 37;
}

static inline unsigned wide_src_stride(unsigned cols, unsigned fmt) {
    return fmt == 16 ? cols * 2 : (cols / 256) * (fmt == 9 ? 210 : 144);
}

static uint32_t wide_pin(const uint8_t *src, unsigned cols, unsigned rows,
                         unsigned fmt, size_t bytes) {
    for (size_t i=0;i<wide_count;i++) {
        struct wide_entry *e=wide_cache+i;
        if (e->data==src && e->cols==cols && e->rows==rows && e->fmt==fmt) return e->handle;
    }
    if (!wide_arena_attempted) wide_arena_init();
    const int use_arena = wide_arena_ready && bytes >= (2u << 20);
    const size_t align = bytes >= (2u << 20) ? 2u << 20 : (size_t)sysconf(_SC_PAGESIZE);
    size_t span=(bytes+align-1)&~(align-1), avail=get_mem_available_bytes();
    if (wide_count>=sizeof(wide_cache)/sizeof(*wide_cache) ||
        g_slab_total_bytes+span>g_cache_limit_bytes || (avail && avail<span+(1536ULL<<20))) return 0;
    uint8_t *buf = use_arena ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw=mmap(NULL,span+align,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (raw==MAP_FAILED) return 0;
        size_t skip=-(uintptr_t)raw & (align-1);
        buf=raw+skip;
        if (skip) munmap(raw,skip);
        munmap(buf+span,align-skip);
        madvise(buf,span,MADV_HUGEPAGE);
    }
    if (fmt==17) {
        unsigned stride = cols/256*144;
        unsigned full = rows & ~511u;
        for (unsigned r=0; r<full; r+=512)
            ocdsp_pack_q40_tiles(buf+(size_t)r*stride, src+(size_t)r*stride);
        if (rows != full) {
            uint8_t *tail=calloc(512,stride);
            if (!tail) { if (!arena_slot) munmap(buf,span); return 0; }
            memcpy(tail,src+(size_t)full*stride,(rows-full)*stride);
            ocdsp_pack_q40_tiles(buf+(size_t)full*stride,tail);
            free(tail);
        }
    } else if (fmt==16) {
        // Reuse the 256-row router kernel. The second half stays zero.
        for (unsigned r=0;r<rows;r++) for (unsigned j=0;j<cols;j++) {
            uint16_t b;
            memcpy(&b,src+2*(r*cols+j),2);
            ((uint32_t *)buf)[(r/32*cols+j)*32+r%32]=(uint32_t)b<<16;
        }
    } else {
        unsigned full=rows&~31u;
        unsigned stride=(cols/256)*(fmt ? 210 : 144);
        if (fmt) ocdsp_pack_q6k_53_rows(buf,src,cols,full);
        else ocdsp_pack_q4k_rows(buf,src,cols,full);
        if (rows!=full) {
            uint8_t *tail=calloc(32,stride);
            if (!tail) { if (!arena_slot) munmap(buf,span); return 0; }
            memcpy(tail,src+full*stride,(rows-full)*stride);
            uint8_t *end=buf+full*(cols/256)*(fmt ? 53 : 37)*4;
            if (fmt) ocdsp_pack_q6k_53_rows(end,tail,cols,32);
            else ocdsp_pack_q4k_rows(end,tail,cols,32);
            free(tail);
        }
    }
    if (!arena_slot && span >= (2u<<20)) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req={.user_addr=(uintptr_t)buf,.size=span};
    int rc=ioctl(g_fd,OPEN_CDSP_IOC_MAP_WEIGHTS,&req);
    if (!arena_slot) munmap(buf,span);
    if (rc) return 0;
    wide_cache[wide_count++]=(struct wide_entry){src,cols,rows,fmt,req.handle};
    g_slab_total_bytes+=span;
    return req.handle;
}

static int wide_group(struct ggml_tensor *const *nodes,int n) {
    (void)n;
    const char *name=nodes[0]->src[0] ? nodes[0]->src[0]->name : "";
    if (name && (!strcmp(name,"output.weight") || !strcmp(name,"lm_head.weight"))) return 1;
    if (name && strstr(name,"output_hc")) return 2;
    return 0;
}

static int wide_run_impl(struct ggml_tensor *const *nodes,int n);
static int wide_run_hvx_ref(struct ggml_tensor *const *nodes,int n);
static int wide_run_impl(struct ggml_tensor *const *nodes,int n) {
    uint64_t wt0 = token_stats_enabled() ? token_now_ns() : 0;
    struct open_cdsp_graph graph={0};
    struct { int node; uint32_t off; unsigned start, part, padded; } chunks[OPEN_CDSP_GRAPH_MAX];
    int nchunks=0;
    uint32_t cursor=CDSP_Y_OFF;
    uint64_t call_bytes=0;
    const struct ggml_tensor *x=nodes[0]->src[1];
    const int nrows=(int)ggml_nrows(x);
    const int use_hmx = open_cdsp_prefill_hmx_dense_enabled() &&
                        !open_cdsp_prefill_verify_ref() && nrows > 4;
    const unsigned first_cols = nodes[0]->src[0]->ne[0];
    const uint32_t x_bytes = first_cols * 4u * (uint32_t)nrows;
    if (use_hmx) cursor = (x_bytes + 127u) & ~127u;
    const uint64_t arena_limit = use_hmx ? (14ULL << 20) : (16ULL << 20);
    unsigned q40_proj=0;
    uint64_t q40_bytes=0;
    for (int i=0;i<n;i++) {
        struct ggml_tensor *y=nodes[i];
        if (y->src[1]!=x || !wide_eligible(y)) return -1;
        const struct ggml_tensor *w=y->src[0];
        unsigned cols=w->ne[0], rows=w->ne[1], fmt=w->type==GGML_TYPE_BF16 ? 16 : w->type==GGML_TYPE_Q6_K ? 9 : w->type==GGML_TYPE_Q4_0 ? 17 : 0;
        if (use_hmx && (fmt != 0 && fmt != 9)) return -1;
        unsigned stride=wide_src_stride(cols,fmt);
        if (fmt==17) q40_proj++;
        // Bound each mapping, output scratch and DMA writeback separately.
        for (unsigned start=0;start<rows;start+=16384) {
            unsigned part=rows-start>16384 ? 16384 : rows-start;
            unsigned padded=fmt==17 ? (part+511)&~511u : (part+31)&~31u;
            unsigned bytes=fmt==16 ? 2u<<20 : padded*(cols/256)*wide_dest_vecs(fmt)*4;
            if ((uint64_t)cursor+4ULL*padded*nrows>arena_limit ||
                graph.count==OPEN_CDSP_GRAPH_MAX || nchunks==OPEN_CDSP_GRAPH_MAX) return -1;
            uint32_t id=wide_pin((const uint8_t *)w->data+(size_t)start*stride,cols,part,fmt,bytes);
            if (!id) return -1;
            graph.nodes[graph.count++].u.nn=(struct open_cdsp_nn_op){
                .op=use_hmx ? OPEN_CDSP_NN_DENSE_HMX : OPEN_CDSP_NN_DENSE_K,
                .count=cols,.n=padded,
                .aux0=fmt | ((unsigned)(nrows-1)<<5),
                .bufs={{.handle=id,.len=bytes},
                       {.offset=CDSP_X_OFF,.len=cols*4u*nrows},
                       {.offset=cursor,.len=padded*4u*nrows}}};
            chunks[nchunks++]=(typeof(chunks[0])){i,cursor,start,part,padded};
            cursor+=4u*padded*nrows;
            call_bytes+=bytes;
            if (fmt==17) q40_bytes+=bytes;
        }
    }
    int grp=wide_group(nodes,n);
    uint64_t wt1 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena+CDSP_X_OFF,x->data,(size_t)x->ne[0]*4*nrows);
    uint64_t wt2 = token_stats_enabled() ? token_now_ns() : 0;
    int wrc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &graph);
    uint64_t wt3 = token_stats_enabled() ? token_now_ns() : 0;
    if (wrc || graph.completed!=graph.count) return -1;
    for (int c=0;c<nchunks;c++) {
        const struct ggml_tensor *y=nodes[chunks[c].node];
        size_t rows=(size_t)y->ne[0];
        if (use_hmx)
            hmx_copy_rowtile_chunk((char *)y->data,
                (const float *)(g_arena + chunks[c].off), nrows,
                (unsigned)rows, chunks[c].start, chunks[c].part);
        else
            for (int t=0;t<nrows;t++)
                memcpy((char *)y->data + (size_t)t*rows*4 + (size_t)chunks[c].start*4,
                       g_arena + chunks[c].off + (size_t)t*chunks[c].padded*4,
                       (size_t)chunks[c].part*4);
    }
    if (use_hmx && open_cdsp_prefill_verify_enabled()) {
        float *saved[5] = {0};
        for (int i = 0; i < n; i++) {
            size_t nb = ggml_nbytes(nodes[i]);
            saved[i] = (float *)malloc(nb);
            if (!saved[i]) {
                for (int j = 0; j < i; j++) free(saved[j]);
                return -1;
            }
            memcpy(saved[i], nodes[i]->data, nb);
        }
        int vr = 0;
        static int dbgc;
        if (dbgc < 8) {
            fprintf(stderr, "PV_GRAPH call=%d n=%d nrows=%d xrow=%lld w0=%s feat0=%lld\n",
                    dbgc, n, nrows, (long long)ggml_nrows(x), nodes[0]->src[0]->name,
                    (long long)nodes[0]->src[0]->ne[1]);
            dbgc++;
        }
        for (int i = 0; i < n && vr == 0; i++) {
            const struct ggml_tensor *w = nodes[i]->src[0];
            vr = pv_ref_gemm(w, (const float *)x->data, nrows, (float *)nodes[i]->data);
        }
        for (int i = 0; i < n; i++) {
            if (vr == 0) {
                pv_add_dense(saved[i], (const float *)nodes[i]->data,
                             ggml_nelements(nodes[i]), (size_t)nodes[i]->ne[0],
                             (size_t)ggml_nrows(nodes[i]));
            }
            free(saved[i]);
        }
        if (vr) return -1;
    }
    if (nrows > 1 && n2_verify_on() && !use_hmx && !open_cdsp_prefill_verify_ref()) {
        n2v_note_rows(nrows);
        const int cols = (int)x->ne[0];
        for (int t = 0; t < nrows; t++) {
            struct open_cdsp_graph g1 = {0};
            g1.count = graph.count;
            for (int k = 0; k < graph.count; k++) {
                struct open_cdsp_nn_op op1 = graph.nodes[k].u.nn;
                op1.aux0 &= ~(3u << 5);
                op1.bufs[1].len /= (uint32_t)nrows;
                op1.bufs[2].len /= (uint32_t)nrows;
                g1.nodes[k].u.nn = op1;
            }
            memcpy(g_arena + CDSP_X_OFF, (const char *)x->data + (size_t)t * cols * 4,
                   (size_t)cols * 4);
            int rc1 = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &g1);
            if (rc1 || g1.completed != g1.count) {
                fprintf(stderr, "N2_VERIFY DENSE error t=%d rc=%d completed=%u/%u\n",
                        t, rc1, g1.completed, g1.count);
                break;
            }
            for (int c = 0; c < nchunks; c++) {
                const struct ggml_tensor *y = nodes[chunks[c].node];
                size_t rows = (size_t)y->ne[0];
                const float *ref = (const float *)((const char *)y->data +
                                      (size_t)t * rows * 4 + (size_t)chunks[c].start * 4);
                const float *got = (const float *)(g_arena + chunks[c].off);
                n2v_add(&n2v_dense_err, &n2v_dense_norm, &n2v_dense_max,
                        got, ref, chunks[c].part);
            }
        }
        n2v_dense_calls++;
    }
    if (!open_cdsp_prefill_verify_ref() && token_stats_enabled()) {
        uint64_t wt4 = token_now_ns();
        stat_calls[ST_WIDE]++;
        stat_projections[ST_WIDE]+=n;
        stat_build_ns[ST_WIDE] += wt1 - wt0;
        stat_copy_ns[ST_WIDE] += (wt2 - wt1) + (wt4 - wt3);
        stat_ioctl_ns[ST_WIDE] += wt3 - wt2;
        stat_cycles[ST_WIDE] += graph.total_cycles;
        wg_calls[grp]++;
        wg_projections[grp]+=n;
        wg_cycles[grp]+=graph.total_cycles;
        wg_bytes[grp]+=call_bytes;
        wg_ioctl_ns[grp]+=wt3 - wt2;
        wg_copy_ns[grp]+=(wt2 - wt1) + (wt4 - wt3);
        wg_build_ns[grp]+=wt1 - wt0;
    }
    if (!open_cdsp_prefill_verify_ref()) {
        wide_calls++;
        wide_cycles+=graph.total_cycles;
        wide_projections+=n;
        if (q40_proj) {
            wide_q40_calls++;
            wide_q40_projections+=q40_proj;
            wide_q40_cycles+=graph.total_cycles;
            wide_q40_bytes+=q40_bytes;
        }
    }
    return 0;
}

static int wide_run_hvx_ref(struct ggml_tensor *const *nodes, int n) {
    const struct ggml_tensor *x0 = nodes && nodes[0] ? nodes[0]->src[1] : NULL;
    const int total = x0 ? (int)ggml_nrows(x0) : 0;
    if (total < 1 || n < 1 || n > 5) return -1;
    int step = open_cdsp_hvx_rows_limit();
    if (step < 1) step = 1;
    struct ggml_tensor xc, yc[5];
    struct ggml_tensor *cn[5];
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        xc = *x0;
        xc.data = (char *)x0->data + (size_t)off * x0->ne[0] * 4;
        xc.ne[1] = nr;
        for (int i = 0; i < n; i++) {
            yc[i] = *nodes[i];
            yc[i].data = (char *)nodes[i]->data + (size_t)off * nodes[i]->ne[0] * 4;
            yc[i].ne[1] = nr;
            yc[i].src[1] = &xc;
            cn[i] = &yc[i];
        }
        if (wide_run_impl(cn, n) != 0) return -1;
    }
    return 0;
}

static int wide_hmx_group(struct ggml_tensor *const *nodes, int n) {
    if (!open_cdsp_prefill_hmx_dense_enabled() ||
        open_cdsp_prefill_verify_ref()) return 0;
    for (int i = 0; i < n; i++) {
        const struct ggml_tensor *w = nodes[i] ? nodes[i]->src[0] : NULL;
        if (!w || (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K)) return 0;
    }
    return 1;
}

static int wide_hmx_step(struct ggml_tensor *const *nodes, int n) {
    const struct ggml_tensor *x = nodes[0]->src[1];
    if (!x) return 0;
    unsigned cols = nodes[0]->src[0]->ne[0];
    if (cols < 256 || cols > 8192 || (cols & 255u)) return 0;
    uint64_t rows_sum = 0;
    for (int i = 0; i < n; i++) {
        const struct ggml_tensor *w = nodes[i]->src[0];
        if (!w) return 0;
        unsigned rows = w->ne[1];
        for (unsigned start = 0; start < rows; start += 16384) {
            unsigned part = rows - start > 16384 ? 16384 : rows - start;
            rows_sum += (part + 31u) & ~31u;
        }
    }
    uint64_t per_tok = ((uint64_t)cols + rows_sum) * 4ULL;
    uint64_t fit = (14ULL << 20) / (per_tok ? per_tok : 1);
    if (fit > 256) fit = 256;
    if (fit > (uint64_t)open_cdsp_rows_limit()) fit = open_cdsp_rows_limit();
    return (int)fit;
}

static int wide_run(struct ggml_tensor *const *nodes,int n) {
    const struct ggml_tensor *x0 = nodes && nodes[0] ? nodes[0]->src[1] : NULL;
    const int total = x0 ? (int)ggml_nrows(x0) : 0;
    if (total < 1 || n < 1 || n > 5) return -1;
    const int hmx = wide_hmx_group(nodes, n) && total > 4;
    int step = hmx ? wide_hmx_step(nodes, n) : open_cdsp_hvx_rows_limit();
    if (hmx && step <= 0) return -1;
    if (total <= step) return wide_run_impl(nodes, n);
    if (!open_cdsp_prefill_chunk_enabled() && !open_cdsp_prefill_hmx_enabled()) return -1;
    struct ggml_tensor xc, yc[5];
    struct ggml_tensor *cn[5];
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        xc = *x0;
        xc.data = (char *)x0->data + (size_t)off * x0->ne[0] * 4;
        xc.ne[1] = nr;
        for (int i = 0; i < n; i++) {
            yc[i] = *nodes[i];
            yc[i].data = (char *)nodes[i]->data + (size_t)off * nodes[i]->ne[0] * 4;
            yc[i].ne[1] = nr;
            yc[i].src[1] = &xc;
            cn[i] = &yc[i];
        }
        if (wide_run_impl(cn, n) != 0) return -1;
    }
    return 0;
}

// Fused hyper-connection block. Down+inject and up packed weights are cached
// with the other wide weights; the intermediate 256-float state stays in VTCM.
static int hc_fused_enabled;
struct hc_entry {
    const void *down, *inject, *up, *norm;
    uint32_t di_fmt, up_fmt, di_len, di_len_base, up_len, di_handle, up_handle;
    uint32_t params[5];
};
static struct hc_entry hc_cache[128];
static size_t hc_count;
static uint64_t hc_calls, hc_cycles, hc_projections, hc_bytes;
static uint64_t hc_copy_in_ns, hc_copy_out_ns, hc_ioctl_ns;
static uint64_t hc_phase[16], hc_trace_calls, hc_super_calls;
static int hc_super_dump;
static float hc_super_rank[256] __attribute__((aligned(128)));
static int hc_trace_env = -1;

static uint32_t hc_pack_di(const uint8_t *down, const uint8_t *inject,
                           unsigned cols, unsigned fmt, uint32_t *len_out,
                           const uint8_t *norm_w, const uint32_t *params) {
    const unsigned blocks = cols / 256;
    const unsigned vecs = fmt ? 53 : 37;
    const size_t stride = (size_t)blocks * (fmt ? 210 : 144);
    const size_t base = 288ULL * blocks * vecs * 4;
    const size_t bytes = base + (norm_w ? 8192ULL * 4 + 128 : 0);
    const size_t align = 2u << 20;
    const size_t span = (bytes + align - 1) & ~(align - 1);
    if (!wide_arena_attempted) wide_arena_init();
    size_t avail = get_mem_available_bytes();
    if (g_slab_total_bytes + span > g_cache_limit_bytes ||
        (avail && avail < span + (1536ULL << 20))) return 0;
    uint8_t *buf = wide_arena_ready ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw = mmap(NULL, span + align, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return 0;
        size_t skip = -(uintptr_t)raw & (align - 1);
        buf = raw + skip;
        if (skip) munmap(raw, skip);
        munmap(buf + span, align - skip);
        madvise(buf, span, MADV_HUGEPAGE);
        memset(buf, 0, span);
    }
    size_t down_bytes = 256ULL * blocks * vecs * 4;
    if (fmt) ocdsp_pack_q6k_53_rows(buf, down, cols, 256);
    else ocdsp_pack_q4k_rows(buf, down, cols, 256);
    uint8_t *tail = calloc(32, stride);
    if (!tail) { if (!arena_slot) munmap(buf, span); return 0; }
    memcpy(tail, inject, 4 * stride);
    if (fmt) ocdsp_pack_q6k_53_rows(buf + down_bytes, tail, cols, 32);
    else ocdsp_pack_q4k_rows(buf + down_bytes, tail, cols, 32);
    free(tail);
    if (norm_w) {
        memcpy(buf + base, norm_w, 8192ULL * 4);
        uint32_t *hdr = (uint32_t *)(buf + base + 8192ULL * 4);
        memset(hdr, 0, 128);
        memcpy(hdr, params, 5 * sizeof(uint32_t));
    }
    if (!arena_slot) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req = {.user_addr = (uintptr_t)buf, .size = span};
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req);
    if (!arena_slot) munmap(buf, span);
    if (rc) return 0;
    g_slab_total_bytes += span;
    *len_out = (uint32_t)bytes;
    return req.handle;
}

static uint32_t hc_pack_up(const uint8_t *up, unsigned rows, unsigned fmt,
                           uint32_t *len_out) {
    const unsigned vecs = fmt ? 53 : 37;
    const size_t bytes = (size_t)rows * vecs * 4;
    const size_t align = 2u << 20;
    const size_t span = (bytes + align - 1) & ~(align - 1);
    if (!wide_arena_attempted) wide_arena_init();
    size_t avail = get_mem_available_bytes();
    if (g_slab_total_bytes + span > g_cache_limit_bytes ||
        (avail && avail < span + (1536ULL << 20))) return 0;
    uint8_t *buf = wide_arena_ready ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw = mmap(NULL, span + align, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return 0;
        size_t skip = -(uintptr_t)raw & (align - 1);
        buf = raw + skip;
        if (skip) munmap(raw, skip);
        munmap(buf + span, align - skip);
        madvise(buf, span, MADV_HUGEPAGE);
        memset(buf, 0, span);
    }
    if (fmt) ocdsp_pack_q6k_53_rows(buf, up, 256, rows);
    else ocdsp_pack_q4k_rows(buf, up, 256, rows);
    if (!arena_slot) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req = {.user_addr = (uintptr_t)buf, .size = span};
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req);
    if (!arena_slot) munmap(buf, span);
    if (rc) return 0;
    g_slab_total_bytes += span;
    *len_out = (uint32_t)bytes;
    return req.handle;
}

static struct hc_entry *hc_get_entry(const struct ggml_tensor *down,
                                     const struct ggml_tensor *inject,
                                     const struct ggml_tensor *up,
                                     const void *norm_w, const uint32_t *params) {
    unsigned di_fmt = down->type == GGML_TYPE_Q6_K && dense_packed;
    unsigned up_fmt = up->type == GGML_TYPE_Q6_K && dense_packed;
    for (size_t i = 0; i < hc_count; i++) {
        struct hc_entry *e = hc_cache + i;
        if (e->down == down->data && e->inject == inject->data &&
            e->up == up->data && e->di_fmt == di_fmt && e->up_fmt == up_fmt &&
            e->norm == norm_w &&
            (!norm_w || !params || !memcmp(e->params, params, 5 * sizeof(uint32_t))))
            return e;
    }
    if (hc_count >= sizeof(hc_cache) / sizeof(*hc_cache)) return 0;
    struct hc_entry e = {0};
    e.down = down->data; e.inject = inject->data; e.up = up->data;
    e.di_fmt = di_fmt; e.up_fmt = up_fmt; e.norm = norm_w;
    if (params) memcpy(e.params, params, 5 * sizeof(uint32_t));
    e.di_len_base = (uint32_t)(288ULL * 32 * (di_fmt ? 53 : 37) * 4);
    e.di_handle = hc_pack_di((const uint8_t *)down->data, (const uint8_t *)inject->data,
                             8192, di_fmt, &e.di_len,
                             norm_w ? (const uint8_t *)norm_w : NULL, params);
    if (!e.di_handle) return 0;
    e.up_handle = hc_pack_up((const uint8_t *)up->data, 8192, up_fmt, &e.up_len);
    if (!e.up_handle) {
        ioctl(g_fd, OPEN_CDSP_IOC_UNMAP, &e.di_handle);
        return 0;
    }
    hc_cache[hc_count] = e;
    return hc_cache + hc_count++;
}

static void hc_n2_verify(const struct open_cdsp_graph *graph,
                         const void *xdata, int super, int nrows,
                         const float *ref_up, size_t up_elems,
                         const float *ref_inj) {
    n2v_note_rows(nrows);
    struct open_cdsp_graph g1 = {0};
    g1.count = 1;
    g1.nodes[0].u.nn = graph->nodes[0].u.nn;
    g1.nodes[0].u.nn.aux0 &= ~(3u << 3);
    g1.nodes[0].u.nn.bufs[2].len = 8192u * 4u;
    g1.nodes[0].u.nn.bufs[3].len = 8192u * 4u;
    g1.nodes[0].u.nn.bufs[4].offset = CDSP_Y_OFF + 8192u * 4u;
    g1.nodes[0].u.nn.bufs[4].len = 128u;
    for (int t = 0; t < nrows; t++) {
        memcpy(g_arena + CDSP_X_OFF, (const char *)xdata + (size_t)t * 8192 * 4, 8192 * 4);
        int rc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &g1);
        if (rc || g1.completed != 1) {
            fprintf(stderr, "N2_VERIFY HC error super=%d t=%d rc=%d completed=%u\n",
                    super, t, rc, g1.completed);
            return;
        }
        n2v_add(&n2v_hc_err, &n2v_hc_norm, &n2v_hc_max,
                (const float *)(g_arena + CDSP_Y_OFF),
                ref_up + (size_t)t * up_elems, up_elems);
        n2v_add(&n2v_hc_err, &n2v_hc_norm, &n2v_hc_max,
                (const float *)(g_arena + CDSP_Y_OFF + 8192u * 4u),
                ref_inj + (size_t)t * 4, 4);
    }
    n2v_hc_calls++;
    if (super) n2v_hc_super_calls++;
}

static int hc_run_impl(const struct ggml_tensor *down_node,
                       const struct ggml_tensor *inject_node,
                       float scale_s, float scale_b, enum ggml_unary_op unary,
                       const struct ggml_tensor *up_node);
static int hc_run_hvx_ref(const struct ggml_tensor *down_node,
                          const struct ggml_tensor *inject_node,
                          float scale_s, float scale_b, enum ggml_unary_op unary,
                          const struct ggml_tensor *up_node);
static int hc_run_impl(const struct ggml_tensor *down_node,
                       const struct ggml_tensor *inject_node,
                       float scale_s, float scale_b, enum ggml_unary_op unary,
                       const struct ggml_tensor *up_node) {
    const struct ggml_tensor *down = down_node->src[0];
    const struct ggml_tensor *inject = inject_node->src[0];
    const struct ggml_tensor *up = up_node->src[0];
    struct hc_entry *e = hc_get_entry(down, inject, up, NULL, NULL);
    if (!e) return -1;
    const int nrows = (int)ggml_nrows(down_node);
    const int hmx = open_cdsp_prefill_hmx_dense_enabled() &&
                    !open_cdsp_prefill_verify_ref() && nrows > 4;
    if (nrows < 1 || nrows > (hmx ? 256 : open_cdsp_hvx_rows_limit())) return -1;
    const size_t x_bytes = (size_t)8192 * 4 * nrows;
    const size_t y_off = hmx ? (((x_bytes + 127u) & ~(size_t)127u)) : CDSP_Y_OFF;
    const size_t inj_off = y_off + x_bytes;
    const size_t trace_off = inj_off + (size_t)4 * nrows * 4;
    uint32_t s_bits, b_bits, aux1;
    memcpy(&s_bits, &scale_s, 4);
    memcpy(&b_bits, &scale_b, 4);
    if (unary == GGML_UNARY_OP_SIGMOID) aux1 = 7;
    else if (unary == GGML_UNARY_OP_SILU) aux1 = 10;
    else return -1;
    struct open_cdsp_graph graph = {0};
    graph.count = 1;
    graph.nodes[0].u.nn = (struct open_cdsp_nn_op){
        .op = hmx ? OPEN_CDSP_NN_HC_HMX : OPEN_CDSP_NN_HC_FUSED, .n = 8192, .count = 256,
        .aux0 = e->di_fmt | (e->up_fmt << 1) | ((unsigned)(nrows - 1) << 3), .aux1 = aux1,
        .fparam0 = s_bits, .fparam1 = b_bits,
        .bufs = {
            {.handle = e->di_handle, .len = e->di_len},
            {.handle = e->up_handle, .len = e->up_len},
            {.offset = CDSP_X_OFF, .len = (uint32_t)x_bytes},
            {.offset = (uint32_t)y_off, .len = (uint32_t)x_bytes},
            {.offset = (uint32_t)inj_off, .len = hmx ? (uint32_t)(nrows * 16) : 128u},
            {0}
        }
    };
    if (hc_trace_env < 0) {
        const char *e = getenv("OPEN_CDSP_HC_TRACE");
        hc_trace_env = e && *e && strcmp(e, "0") != 0;
    }
    uint64_t t0 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena + CDSP_X_OFF, down_node->src[1]->data, x_bytes);
    uint64_t t1 = token_stats_enabled() ? token_now_ns() : 0;
    int rc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &graph);
    uint64_t t2 = token_stats_enabled() ? token_now_ns() : 0;
    if (rc || graph.completed != 1) {
        if (token_stats_enabled()) {
            stat_calls[ST_HC]++;
            stat_copy_ns[ST_HC] += t1 - t0;
            stat_ioctl_ns[ST_HC] += t2 - t1;
            hc_copy_in_ns += t1 - t0;
            hc_ioctl_ns += t2 - t1;
        }
        return -1;
    }
    if (hc_trace_env && !hmx) {
        const uint32_t *tr = (const uint32_t *)(g_arena + trace_off);
        for (int j = 0; j < 16; j++) hc_phase[j] += tr[j];
        hc_trace_calls++;
    }
    if (hmx)
        hmx_copy_rowtile_full((float *)up_node->data,
                              (const float *)(g_arena + y_off), nrows, 8192u);
    else
        memcpy(up_node->data, g_arena + y_off, x_bytes);
    memcpy(inject_node->data, g_arena + inj_off, (size_t)4 * 4 * nrows);
    if (hmx && open_cdsp_prefill_verify_enabled()) {
        size_t up_elems = ggml_nelements(up_node);
        size_t inj_elems = (size_t)4 * nrows;
        float *su = (float *)malloc(up_elems * 4);
        float *si = (float *)malloc(inj_elems * 4);
        if (!su || !si) { free(su); free(si); return -1; }
        memcpy(su, up_node->data, up_elems * 4);
        memcpy(si, inject_node->data, inj_elems * 4);
        open_cdsp_prefill_set_ref(1);
        int vr = pv_hc_ref_nonsuper(down_node, inject_node, scale_s, scale_b, unary, up_node);
        open_cdsp_prefill_set_ref(0);
        if (vr) { free(su); free(si); return -1; }
        pv_add_hc(su, (const float *)up_node->data, up_elems,
                  (size_t)up_node->ne[0], (size_t)nrows,
                  si, (const float *)inject_node->data, inj_elems);
        free(su); free(si);
    }
    if (nrows > 1 && n2_verify_on() && !hmx)
        hc_n2_verify(&graph, down_node->src[1]->data, 0, nrows,
                     (const float *)up_node->data, 8192,
                     (const float *)inject_node->data);
    uint64_t t3 = token_stats_enabled() ? token_now_ns() : 0;
    if (!open_cdsp_prefill_verify_ref() && token_stats_enabled()) {
        stat_calls[ST_HC]++;
        stat_projections[ST_HC] += 3;
        stat_ioctl_ns[ST_HC] += t2 - t1;
        stat_copy_ns[ST_HC] += (t1 - t0) + (t3 - t2);
        stat_cycles[ST_HC] += graph.total_cycles;
        hc_copy_in_ns += t1 - t0;
        hc_copy_out_ns += t3 - t2;
        hc_ioctl_ns += t2 - t1;
    }
    if (!open_cdsp_prefill_verify_ref()) {
        hc_calls++;
        hc_projections += 3;
        hc_cycles += graph.total_cycles;
        hc_bytes += e->di_len + e->up_len;
    }
    return 0;
}

static int hc_run_hvx_ref(const struct ggml_tensor *down_node,
                          const struct ggml_tensor *inject_node,
                          float scale_s, float scale_b, enum ggml_unary_op unary,
                          const struct ggml_tensor *up_node) {
    const int total = (int)ggml_nrows(down_node);
    if (total < 1) return -1;
    int step = open_cdsp_hvx_rows_limit();
    if (step < 1) step = 1;
    const struct ggml_tensor *x0 = down_node->src[1];
    if (!x0) return -1;
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        struct ggml_tensor xc = *x0;
        xc.data = (char *)x0->data + (size_t)off * x0->ne[0] * 4;
        xc.ne[1] = nr;
        struct ggml_tensor dc = *down_node, ic = *inject_node, uc = *up_node;
        dc.src[1] = &xc; dc.ne[1] = nr;
        ic.ne[1] = nr;
        ic.data = (char *)inject_node->data + (size_t)off * inject_node->ne[0] * 4;
        uc.ne[1] = nr;
        uc.data = (char *)up_node->data + (size_t)off * up_node->ne[0] * 4;
        if (hc_run_impl(&dc, &ic, scale_s, scale_b, unary, &uc) != 0) return -1;
    }
    return 0;
}

static int hc_run(const struct ggml_tensor *down_node,
                  const struct ggml_tensor *inject_node,
                  float scale_s, float scale_b, enum ggml_unary_op unary,
                  const struct ggml_tensor *up_node) {
    const int total = (int)ggml_nrows(down_node);
    if (total < 1) return -1;
    int step = open_cdsp_hvx_rows_limit();
    if (open_cdsp_prefill_hmx_dense_enabled() && !open_cdsp_prefill_verify_ref()) {
        uint64_t per = (8192ULL + 8192ULL) * 4ULL;
        uint64_t fit = (14ULL << 20) / per;
        step = fit > 128 ? 128 : (int)fit;
        if (step < 1) step = 1;
    }
    if (total <= step) return hc_run_impl(down_node, inject_node, scale_s, scale_b, unary, up_node);
    if (!open_cdsp_prefill_chunk_enabled() && !open_cdsp_prefill_hmx_enabled()) return -1;
    const struct ggml_tensor *x0 = down_node->src[1];
    if (!x0) return -1;
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        struct ggml_tensor xc = *x0;
        xc.data = (char *)x0->data + (size_t)off * x0->ne[0] * 4;
        xc.ne[1] = nr;
        struct ggml_tensor dc = *down_node, ic = *inject_node, uc = *up_node;
        dc.src[1] = &xc; dc.ne[1] = nr;
        ic.ne[1] = nr;
        ic.data = (char *)inject_node->data + (size_t)off * inject_node->ne[0] * 4;
        uc.ne[1] = nr;
        uc.data = (char *)up_node->data + (size_t)off * up_node->ne[0] * 4;
        if (hc_run_impl(&dc, &ic, scale_s, scale_b, unary, &uc) != 0) return -1;
    }
    return 0;
}

static int hc_run_super_impl(const struct ggml_tensor *rn_node,
                             const struct ggml_tensor *down_node,
                             const struct ggml_tensor *inject_node,
                             float scale_s, float scale_b, enum ggml_unary_op unary,
                             const struct ggml_tensor *up_node,
                             const struct ggml_tensor *mixed_node);
static int hc_run_super_hvx_ref(const struct ggml_tensor *rn_node,
                                const struct ggml_tensor *down_node,
                                const struct ggml_tensor *inject_node,
                                float scale_s, float scale_b, enum ggml_unary_op unary,
                                const struct ggml_tensor *up_node,
                                const struct ggml_tensor *mixed_node);
static int hc_run_super_impl(const struct ggml_tensor *rn_node,
                             const struct ggml_tensor *down_node,
                             const struct ggml_tensor *inject_node,
                             float scale_s, float scale_b, enum ggml_unary_op unary,
                             const struct ggml_tensor *up_node,
                             const struct ggml_tensor *mixed_node) {
    const struct ggml_tensor *down = down_node->src[0];
    const struct ggml_tensor *inject = inject_node->src[0];
    const struct ggml_tensor *up = up_node->src[0];
    const struct ggml_tensor *norm = rn_node->src[1];
    float eps, mix_scale;
    memcpy(&eps, rn_node->op_params, 4);
    memcpy(&mix_scale, (const char *)mixed_node->op_params + 4, 4);
    uint32_t params[5], s_bits, b_bits, aux1;
    memcpy(&s_bits, &scale_s, 4);
    memcpy(&b_bits, &scale_b, 4);
    memcpy(&params[0], &eps, 4);
    memcpy(&params[1], &mix_scale, 4);
    params[2] = (uint32_t)(up_node->ne[0] / mixed_node->ne[0]);
    params[3] = (uint32_t)mixed_node->op_params[0];
    params[4] = (uint32_t)rn_node->op_params[1];
    struct hc_entry *e = hc_get_entry(down, inject, up, norm->data, params);
    if (!e) return -1;
    const int nrows = (int)ggml_nrows(rn_node);
    const int hmx = open_cdsp_prefill_hmx_dense_enabled() &&
                    !open_cdsp_prefill_verify_ref() && nrows > 4;
    if (nrows < 1 || nrows > (hmx ? 256 : open_cdsp_hvx_rows_limit())) return -1;
    const size_t x_bytes = (size_t)8192 * 4 * nrows;
    const size_t y_bytes = (size_t)2048 * 4 * nrows;
    const size_t y_off = hmx ? (((x_bytes + 127u) & ~(size_t)127u)) : CDSP_Y_OFF;
    const size_t inj_off = y_off + y_bytes;
    const size_t trace_off = inj_off + (size_t)4 * nrows * 4;
    const int dump = hc_super_dump && nrows == 1;
    if (unary == GGML_UNARY_OP_SIGMOID) aux1 = 7;
    else if (unary == GGML_UNARY_OP_SILU) aux1 = 10;
    else return -1;
    struct open_cdsp_graph graph = {0};
    graph.count = 1;
    graph.nodes[0].u.nn = (struct open_cdsp_nn_op){
        .op = hmx ? OPEN_CDSP_NN_HC_HMX : OPEN_CDSP_NN_HC_FUSED, .n = 8192, .count = 256,
        .aux0 = e->di_fmt | (e->up_fmt << 1) | 4 | ((unsigned)(nrows - 1) << 3), .aux1 = aux1,
        .fparam0 = s_bits, .fparam1 = b_bits,
        .bufs = {
            {.handle = e->di_handle, .len = e->di_len},
            {.handle = e->up_handle, .len = e->up_len},
            {.offset = CDSP_X_OFF, .len = (uint32_t)x_bytes},
            {.offset = (uint32_t)y_off, .len = (uint32_t)y_bytes},
            {.offset = (uint32_t)inj_off,
             .len = hmx ? (uint32_t)(nrows * 16) :
                    dump ? 128u + 8192u * 4u + 1024u : 128u},
            {0}
        }
    };
    if (hc_trace_env < 0) {
        const char *te = getenv("OPEN_CDSP_HC_TRACE");
        hc_trace_env = te && *te && strcmp(te, "0") != 0;
    }
    uint64_t t0 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena + CDSP_X_OFF, rn_node->src[0]->data, x_bytes);
    uint64_t t1 = token_stats_enabled() ? token_now_ns() : 0;
    int rc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &graph);
    uint64_t t2 = token_stats_enabled() ? token_now_ns() : 0;
    if (rc || graph.completed != 1) {
        if (token_stats_enabled()) {
            stat_calls[ST_HC]++;
            stat_copy_ns[ST_HC] += t1 - t0;
            stat_ioctl_ns[ST_HC] += t2 - t1;
            hc_copy_in_ns += t1 - t0;
            hc_ioctl_ns += t2 - t1;
        }
        return -1;
    }
    if (hc_trace_env && !hmx) {
        const uint32_t *tr = (const uint32_t *)(g_arena + trace_off);
        for (int j = 0; j < 16; j++) hc_phase[j] += tr[j];
        hc_trace_calls++;
    }
    memcpy(mixed_node->data, g_arena + y_off, (size_t)ggml_nelements(mixed_node) * 4);
    memcpy(inject_node->data, g_arena + inj_off, (size_t)4 * 4 * nrows);
    if (hmx && open_cdsp_prefill_verify_enabled()) {
        size_t mix_elems = ggml_nelements(mixed_node);
        size_t inj_elems = (size_t)4 * nrows;
        float *sm = (float *)malloc(mix_elems * 4);
        float *si = (float *)malloc(inj_elems * 4);
        if (!sm || !si) { free(sm); free(si); return -1; }
        memcpy(sm, mixed_node->data, mix_elems * 4);
        memcpy(si, inject_node->data, inj_elems * 4);
        open_cdsp_prefill_set_ref(1);
        int vr = pv_hc_ref_super(rn_node, down_node, inject_node,
                                 scale_s, scale_b, unary, up_node, mixed_node);
        open_cdsp_prefill_set_ref(0);
        if (vr) { free(sm); free(si); return -1; }
        pv_add_hc(sm, (const float *)mixed_node->data, mix_elems,
                  (size_t)mixed_node->ne[0], (size_t)nrows,
                  si, (const float *)inject_node->data, inj_elems);
        free(sm); free(si);
    }
    if (nrows > 1 && n2_verify_on() && !hmx)
        hc_n2_verify(&graph, rn_node->src[0]->data, 1, nrows,
                     (const float *)mixed_node->data, 2048,
                     (const float *)inject_node->data);
    if (dump) {
        memcpy((void *)rn_node->data, g_arena + inj_off + 128,
               8192 * 4);
        memcpy(hc_super_rank,
               g_arena + inj_off + 128 + 8192 * 4, 256 * 4);
    }
    uint64_t t3 = token_stats_enabled() ? token_now_ns() : 0;
    if (!open_cdsp_prefill_verify_ref() && token_stats_enabled()) {
        stat_calls[ST_HC]++;
        stat_projections[ST_HC] += 3;
        stat_ioctl_ns[ST_HC] += t2 - t1;
        stat_copy_ns[ST_HC] += (t1 - t0) + (t3 - t2);
        stat_cycles[ST_HC] += graph.total_cycles;
        hc_copy_in_ns += t1 - t0;
        hc_copy_out_ns += t3 - t2;
        hc_ioctl_ns += t2 - t1;
    }
    if (!open_cdsp_prefill_verify_ref()) {
        hc_calls++; hc_super_calls++;
        hc_projections += 3;
        hc_cycles += graph.total_cycles;
        hc_bytes += e->di_len + e->up_len;
    }
    return 0;
}

static int hc_run_super_hvx_ref(const struct ggml_tensor *rn_node,
                                const struct ggml_tensor *down_node,
                                const struct ggml_tensor *inject_node,
                                float scale_s, float scale_b, enum ggml_unary_op unary,
                                const struct ggml_tensor *up_node,
                                const struct ggml_tensor *mixed_node) {
    const int total = (int)ggml_nrows(rn_node);
    if (total < 1) return -1;
    int step = open_cdsp_hvx_rows_limit();
    if (step < 1) step = 1;
    const struct ggml_tensor *xin0 = rn_node->src[0];
    if (!xin0) return -1;
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        struct ggml_tensor xc = *xin0;
        xc.data = (char *)xin0->data + (size_t)off * xin0->ne[0] * 4;
        xc.ne[1] = nr;
        struct ggml_tensor rc = *rn_node, dc = *down_node, ic = *inject_node, uc = *up_node, mc = *mixed_node;
        rc.src[0] = &xc; rc.ne[1] = nr;
        rc.data = (char *)rn_node->data + (size_t)off * rn_node->ne[0] * 4;
        dc.ne[1] = nr;
        ic.ne[1] = nr;
        ic.data = (char *)inject_node->data + (size_t)off * inject_node->ne[0] * 4;
        uc.ne[1] = nr;
        uc.data = (char *)up_node->data + (size_t)off * up_node->ne[0] * 4;
        mc.ne[1] = nr;
        mc.data = (char *)mixed_node->data + (size_t)off * mixed_node->ne[0] * 4;
        if (hc_run_super_impl(&rc, &dc, &ic, scale_s, scale_b, unary, &uc, &mc) != 0) return -1;
    }
    return 0;
}

static int hc_run_super(const struct ggml_tensor *rn_node,
                        const struct ggml_tensor *down_node,
                        const struct ggml_tensor *inject_node,
                        float scale_s, float scale_b, enum ggml_unary_op unary,
                        const struct ggml_tensor *up_node,
                        const struct ggml_tensor *mixed_node) {
    const int total = (int)ggml_nrows(rn_node);
    if (total < 1) return -1;
    int step = open_cdsp_hvx_rows_limit();
    if (open_cdsp_prefill_hmx_dense_enabled() && !open_cdsp_prefill_verify_ref()) {
        uint64_t per = (8192ULL + 2048ULL) * 4ULL;
        uint64_t fit = (14ULL << 20) / per;
        step = fit > 256 ? 256 : (int)fit;
        if (step < 1) step = 1;
    }
    if (total <= step) return hc_run_super_impl(rn_node, down_node, inject_node, scale_s, scale_b, unary, up_node, mixed_node);
    if (!open_cdsp_prefill_chunk_enabled() && !open_cdsp_prefill_hmx_enabled()) return -1;
    const struct ggml_tensor *xin0 = rn_node->src[0];
    if (!xin0) return -1;
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        struct ggml_tensor xc = *xin0;
        xc.data = (char *)xin0->data + (size_t)off * xin0->ne[0] * 4;
        xc.ne[1] = nr;
        struct ggml_tensor rc = *rn_node, dc = *down_node, ic = *inject_node, uc = *up_node, mc = *mixed_node;
        rc.src[0] = &xc; rc.ne[1] = nr;
        rc.data = (char *)rn_node->data + (size_t)off * rn_node->ne[0] * 4;
        dc.ne[1] = nr;
        ic.ne[1] = nr;
        ic.data = (char *)inject_node->data + (size_t)off * inject_node->ne[0] * 4;
        uc.ne[1] = nr;
        uc.data = (char *)up_node->data + (size_t)off * up_node->ne[0] * 4;
        mc.ne[1] = nr;
        mc.data = (char *)mixed_node->data + (size_t)off * mixed_node->ne[0] * 4;
        if (hc_run_super_impl(&rc, &dc, &ic, scale_s, scale_b, unary, &uc, &mc) != 0) return -1;
    }
    return 0;
}

static void wide_print_groups(void) {
    if (wide_arena_total) {
        fprintf(stderr, "CDSP_WIDE_ARENA total_mb=%zu thp_mb=%zu used_mb=%zu left_mb=%zu\n",
                wide_arena_total >> 20, wide_arena_huge >> 20,
                wide_arena_used >> 20, wide_arena_left >> 20);
    }
    static const char *names[3] = {"LAYER", "LM_HEAD", "OUT_HC"};
    for (int g = 0; g < 3; g++) {
        if (!wg_calls[g]) continue;
        double dsp_ms = wg_cycles[g] / 1305.6e3;
        double gbps = wg_cycles[g] ? (double)wg_bytes[g] * 1.3056 / (double)wg_cycles[g] : 0.0;
        fprintf(stderr, "CDSP_DENSE_GROUP %s calls=%llu projections=%llu bytes=%llu "
                "cycles=%llu dsp_ms=%.3f gbps=%.2f ioctl_ms=%.3f copy_ms=%.3f build_ms=%.3f\n",
                names[g], (unsigned long long)wg_calls[g],
                (unsigned long long)wg_projections[g],
                (unsigned long long)wg_bytes[g],
                (unsigned long long)wg_cycles[g], dsp_ms, gbps,
                wg_ioctl_ns[g] / 1e6, wg_copy_ns[g] / 1e6, wg_build_ns[g] / 1e6);
    }
    if (hc_calls) {
        double dsp_ms = hc_cycles / 1305.6e3;
        double gbps = hc_cycles ? (double)hc_bytes * 1.3056 / (double)hc_cycles : 0.0;
        fprintf(stderr, "CDSP_DENSE_GROUP HC calls=%llu projections=%llu bytes=%llu "
                "cycles=%llu dsp_ms=%.3f gbps=%.2f\n",
                (unsigned long long)hc_calls, (unsigned long long)hc_projections,
                (unsigned long long)hc_bytes, (unsigned long long)hc_cycles,
                dsp_ms, gbps);
        if (hc_copy_in_ns || hc_copy_out_ns || hc_ioctl_ns) {
            fprintf(stderr, "CDSP_HC_HOST calls=%llu copy_in_ms=%.3f copy_out_ms=%.3f ioctl_ms=%.3f\n",
                    (unsigned long long)hc_calls, hc_copy_in_ns / 1e6,
                    hc_copy_out_ns / 1e6, hc_ioctl_ns / 1e6);
        }
        if (hc_trace_calls) {
            double d = (double)hc_trace_calls;
            double sum = 0;
            for (int j = 0; j < 13; j++) sum += hc_phase[j] / d;
            fprintf(stderr, "CDSP_HC_PHASE calls=%llu graph_cyc=%.1f "
                    "setup=%.1f xdma=%.1f quantx=%.1f diwait=%.1f down=%.1f "
                    "actquant=%.1f upwait=%.1f up=%.1f ydma=%.1f injdma=%.1f endsync=%.1f "
                    "rmsnorm=%.1f mix=%.1f sum=%.1f\n",
                    (unsigned long long)hc_trace_calls,
                    hc_calls ? (double)hc_cycles / (double)hc_calls : 0.0,
                    hc_phase[0] / d, hc_phase[1] / d, hc_phase[2] / d,
                    hc_phase[3] / d, hc_phase[4] / d, hc_phase[5] / d,
                    hc_phase[6] / d, hc_phase[7] / d, hc_phase[8] / d,
                    hc_phase[9] / d, hc_phase[10] / d,
                    hc_phase[11] / d, hc_phase[12] / d, sum);
        }
    }
}
