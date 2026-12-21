/* libocdsp_linear.c — Standalone Q4_INT8 HMX (N=1..64) Linear layer backend for open-cdsp.
 * Quantizes BF16 weights [M, K] directly into 2176B/32x128 Q4_INT8 tiles inside 64 MB MAP_USER slabs,
 * and executes Y[N, M] = X[N, K] * W[M, K]^T on Hexagon V73 HVX (N=1,2) / INT8 HMX (N=3..64).
 */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "open_cdsp_uapi.h"

#define SLAB_SIZE      (64ULL * 1024ULL * 1024ULL)
#define MAX_SLABS      256
#define MAX_WGTS       2048
#define CDSP_Y_OFF     (4U * 1024U * 1024U)

typedef struct {
    uint8_t *ptr;
    size_t   size;
    size_t   used;
    uint32_t handle;
} slab_t;

typedef struct {
    int      slab_idx;
    size_t   slab_off;
    size_t   total_bytes;
    uint32_t m;
    uint32_t k;
    float   *row_scale;
    int32_t *wsum;
} wgt_t;

static int      g_fd = -1;
static uint8_t *g_arena = NULL;
static size_t   g_arena_size = 0;
static slab_t   g_slabs[MAX_SLABS];
static int      g_num_slabs = 0;
static wgt_t    g_wgts[MAX_WGTS];
static int      g_num_wgts = 0;
static uint64_t g_stat_calls = 0;
static uint64_t g_stat_bytes = 0;
static double   g_stat_ms = 0.0;

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { (uint32_t)b << 16 };
    return v.f;
}

int ocdsp_init(void) {
    if (g_fd >= 0) return 0;
    g_fd = open("/dev/open-cdsp", O_RDWR);
    if (g_fd < 0) { perror("open /dev/open-cdsp"); return -1; }
    struct open_cdsp_caps caps = {0};
    if (ioctl(g_fd, OPEN_CDSP_IOC_GET_CAPS, &caps) != 0) {
        perror("GET_CAPS");
        close(g_fd); g_fd = -1; return -1;
    }
    g_arena_size = caps.arena_bytes;
    g_arena = (uint8_t *)mmap(NULL, g_arena_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_fd, OPEN_CDSP_MMAP_ARENA_OFF);
    if (g_arena == MAP_FAILED) {
        perror("mmap arena");
        close(g_fd); g_fd = -1; return -1;
    }
    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    ioctl(g_fd, OPEN_CDSP_IOC_SET_BW, &bw);
    fprintf(stderr, "libocdsp_linear: ready (abi=%u fw=%u arena=%zuMB)\n",
            caps.abi, caps.firmware, g_arena_size >> 20);
    return 0;
}

void ocdsp_shutdown(void) {
    if (g_stat_calls > 0) {
        fprintf(stderr, "libocdsp_linear: %llu calls, %.2f GB read, %.1f ms (avg %.2f GB/s)\n",
                (unsigned long long)g_stat_calls, (double)g_stat_bytes / 1e9,
                g_stat_ms, g_stat_ms > 0.0 ? ((double)g_stat_bytes / 1e6) / g_stat_ms : 0.0);
    }
    if (g_fd >= 0) {
        struct open_cdsp_bw_req bw = { 0, 0 };
        ioctl(g_fd, OPEN_CDSP_IOC_SET_BW, &bw);
        for (int i = 0; i < g_num_slabs; i++) {
            ioctl(g_fd, OPEN_CDSP_IOC_UNMAP, &g_slabs[i].handle);
            munmap(g_slabs[i].ptr, g_slabs[i].size);
        }
        for (int i = 0; i < g_num_wgts; i++) {
            free(g_wgts[i].row_scale);
            free(g_wgts[i].wsum);
        }
        if (g_arena && g_arena != MAP_FAILED) munmap(g_arena, g_arena_size);
        close(g_fd);
        g_fd = -1;
        g_num_slabs = 0;
        g_num_wgts = 0;
    }
}

static int alloc_slab(size_t bytes, int *out_idx, size_t *out_off) {
    size_t need = (bytes + 4095ULL) & ~4095ULL;
    if (g_num_slabs > 0 && g_slabs[g_num_slabs - 1].used + need <= g_slabs[g_num_slabs - 1].size) {
        int idx = g_num_slabs - 1;
        *out_idx = idx;
        *out_off = g_slabs[idx].used;
        g_slabs[idx].used += need;
        return 0;
    }
    if (g_num_slabs >= MAX_SLABS) return -1;
    size_t sz = need > SLAB_SIZE ? ((need + 4095ULL) & ~4095ULL) : SLAB_SIZE;
    void *ptr = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return -1;
    memset(ptr, 0, sz);
    struct open_cdsp_map_req mr = { .user_addr = (uint64_t)(uintptr_t)ptr, .size = sz };
    if (ioctl(g_fd, OPEN_CDSP_IOC_MAP_USER, &mr) != 0) {
        perror("MAP_USER slab");
        munmap(ptr, sz);
        return -1;
    }
    int idx = g_num_slabs++;
    g_slabs[idx] = (slab_t){ (uint8_t *)ptr, sz, need, mr.handle };
    *out_idx = idx;
    *out_off = 0;
    return 0;
}

/* 8-thread parallel BF16 [M, K] -> Q4_INT8 (2176 B per 32x128 tile, symmetric group-32) */
struct pack_arg {
    const uint16_t *w_bf16;
    uint8_t        *dst;
    float          *row_scale;
    int32_t        *wsum;
    uint32_t        m;
    uint32_t        k;
    uint32_t        tid;
    uint32_t        nth;
};

static void *pack_bf16_worker(void *arg) {
    struct pack_arg *pa = (struct pack_arg *)arg;
    const uint32_t nb = pa->m >> 5;
    const uint32_t kb = pa->k >> 5;
    const uint32_t kg = pa->k >> 7;
    const size_t stride_q4 = (size_t)kg * 2176ULL;
    float blk_d[32][512]; /* up to K=16384 -> kb=512 */

    for (uint32_t ni = pa->tid; ni < nb; ni += pa->nth) {
        float d_max[32];
        for (uint32_t c = 0; c < 32; c++) {
            const uint16_t *row = pa->w_bf16 + (size_t)(ni * 32u + c) * pa->k;
            float dm = 0.0f;
            for (uint32_t ki = 0; ki < kb; ki++) {
                float amax = 0.0f;
                const uint16_t *rp = row + (ki << 5);
                for (uint32_t j = 0; j < 32; j++) {
                    float v = fabsf(bf16_to_f32(rp[j]));
                    if (v > amax) amax = v;
                }
                float d = amax / 7.0f;
                blk_d[c][ki] = d;
                if (d > dm) dm = d;
            }
            d_max[c] = dm;
            pa->row_scale[ni * 32u + c] = dm / 255.0f;
            pa->wsum[ni * 32u + c] = 0;
        }
        uint8_t *tile_row = pa->dst + (size_t)ni * stride_q4;
        for (uint32_t kgi = 0; kgi < kg; kgi++) {
            uint8_t *grp = tile_row + (size_t)kgi * 2176ULL;
            uint32_t *v_mb = (uint32_t *)grp;
            for (uint32_t c = 0; c < 32; c++) {
                const uint16_t *row = pa->w_bf16 + (size_t)(ni * 32u + c) * pa->k;
                float inv_dmax = (d_max[c] > 0.0f) ? (255.0f / d_max[c]) : 0.0f;
                uint32_t packed_mb = 0;
                int32_t acc = 0;
                for (uint32_t sub = 0; sub < 4; sub++) {
                    uint32_t ki = kgi * 4u + sub;
                    float d = blk_d[c][ki];
                    int mb_i = (int)lrintf(d * inv_dmax);
                    if (mb_i < 0) mb_i = 0; else if (mb_i > 255) mb_i = 255;
                    uint8_t mb = (uint8_t)mb_i;
                    packed_mb |= ((uint32_t)mb << (sub * 8u));
                    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    const uint16_t *rp = row + (ki << 5);
                    uint8_t *sub_q = grp + 128u + sub * 512u;
                    for (uint32_t qv = 0; qv < 4; qv++) {
                        uint8_t *vq = sub_q + qv * 128u;
                        for (uint32_t b = 0; b < 4; b++) {
                            float v_lo = bf16_to_f32(rp[qv * 4u + b]);
                            float v_hi = bf16_to_f32(rp[16u + qv * 4u + b]);
                            int q_lo = (int)lrintf(v_lo * inv_d);
                            int q_hi = (int)lrintf(v_hi * inv_d);
                            if (q_lo < -8) q_lo = -8; else if (q_lo > 7) q_lo = 7;
                            if (q_hi < -8) q_hi = -8; else if (q_hi > 7) q_hi = 7;
                            vq[c * 4u + b] = (uint8_t)(((q_lo + 8) & 0x0F) | (((q_hi + 8) & 0x0F) << 4));
                            acc += (int32_t)mb * (q_lo + q_hi);
                        }
                    }
                }
                v_mb[c] = packed_mb;
                pa->wsum[ni * 32u + c] += acc;
            }
        }
    }
    return NULL;
}

int ocdsp_pack_bf16(const uint16_t *w_bf16, uint32_t m, uint32_t k) {
    if (g_fd < 0 && ocdsp_init() != 0) return -1;
    if (g_num_wgts >= MAX_WGTS || (m & 31u) || (k & 127u) || k > 16384u) return -1;
    size_t total = (size_t)(m >> 5) * (k >> 7) * 2176ULL;
    int sidx = -1;
    size_t soff = 0;
    if (alloc_slab(total, &sidx, &soff) != 0) return -1;
    float *rs = (float *)malloc((size_t)m * sizeof(float));
    int32_t *ws = (int32_t *)calloc((size_t)m, sizeof(int32_t));
    if (!rs || !ws) { free(rs); free(ws); return -1; }

    pthread_t th[8];
    struct pack_arg pa[8];
    uint32_t nth = (m >> 5) < 8 ? (m >> 5) : 8;
    for (uint32_t t = 1; t < nth; t++) {
        pa[t] = (struct pack_arg){ w_bf16, g_slabs[sidx].ptr + soff, rs, ws, m, k, t, nth };
        pthread_create(&th[t], NULL, pack_bf16_worker, &pa[t]);
    }
    pa[0] = (struct pack_arg){ w_bf16, g_slabs[sidx].ptr + soff, rs, ws, m, k, 0, nth };
    pack_bf16_worker(&pa[0]);
    for (uint32_t t = 1; t < nth; t++) pthread_join(th[t], NULL);

    struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
    ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);

    int wid = g_num_wgts++;
    g_wgts[wid] = (wgt_t){ sidx, soff, total, m, k, rs, ws };
    return wid;
}

static void pack_act_n1(uint8_t *dst, const float *x, uint32_t k, float *out_xmin, float *out_xs) {
    float xmin = x[0], xmax = x[0];
    for (uint32_t i = 1; i < k; i++) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    float span = xmax - xmin;
    float xs = span > 1e-12f ? span / 255.0f : 1.0f;
    float inv = span > 1e-12f ? 255.0f / span : 0.0f;
    *out_xmin = xmin + 128.0f * xs;
    *out_xs = xs;
    uint32_t kb = k >> 5;
    for (uint32_t ki = 0; ki < kb; ki++) {
        uint8_t *blk = dst + (size_t)ki * 40u;
        int32_t sum_lo = 0, sum_hi = 0;
        const float *xp = x + (ki << 5);
        for (uint32_t j = 0; j < 16; j++) {
            int v0 = (int)lrintf((xp[j] - xmin) * inv);
            if (v0 < 0) v0 = 0; else if (v0 > 255) v0 = 255;
            int8_t s0 = (int8_t)(v0 - 128);
            blk[j] = (uint8_t)s0; sum_lo += s0;
            int v1 = (int)lrintf((xp[j + 16] - xmin) * inv);
            if (v1 < 0) v1 = 0; else if (v1 > 255) v1 = 255;
            int8_t s1 = (int8_t)(v1 - 128);
            blk[j + 16] = (uint8_t)s1; sum_hi += s1;
        }
        *(int32_t *)(blk + 32) = -8 * sum_lo;
        *(int32_t *)(blk + 36) = -8 * sum_hi;
    }
}

static inline uint8x8_t neon_quant_8u8(const float *p, float32x4_t vmn, float32x4_t viv) {
    float32x4_t a = vmulq_f32(vsubq_f32(vld1q_f32(p), vmn), viv);
    float32x4_t b = vmulq_f32(vsubq_f32(vld1q_f32(p + 4), vmn), viv);
    int32x4_t ia = vcvtnq_s32_f32(a);
    int32x4_t ib = vcvtnq_s32_f32(b);
    uint16x4_t ha = vqmovun_s32(ia);
    uint16x4_t hb = vqmovun_s32(ib);
    return vqmovn_u16(vcombine_u16(ha, hb));
}

/* Pack n_tok (3..64) rows of f32 x[n_tok, k] into INT8 HMX u8 tiles (2048 B per 32-elem K-tile).
 * Exact bit-for-bit layout matching hmx_q4_int8_prefill in open-cdsp! */
static void pack_act_hmx(uint8_t *dst, const float *x, uint32_t n_tok, uint32_t k,
                         float *out_xmin, float *out_xs) {
    uint32_t kb = k >> 5;
    float invs[64];
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *xp = x + (size_t)t * k;
        float32x4_t vmin = vdupq_n_f32(xp[0]), vmax = vmin;
        for (uint32_t i = 0; i < k; i += 4) {
            float32x4_t v = vld1q_f32(xp + i);
            vmin = vminq_f32(vmin, v);
            vmax = vmaxq_f32(vmax, v);
        }
        float xmin = vminvq_f32(vmin), xmax = vmaxvq_f32(vmax);
        float span = xmax - xmin;
        out_xmin[t] = xmin;
        out_xs[t] = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
        invs[t] = (span > 1e-12f) ? (255.0f / span) : 0.0f;
    }
    uint32_t n_groups = (n_tok + 3u) >> 2;
    uint8x8_t vzero = vdup_n_u8(0);
    for (uint32_t ki = 0; ki < kb; ki++) {
        uint8_t *tile = dst + (size_t)ki * 2048ULL;
        uint32_t col = ki << 5;
        if (n_groups < 16u)
            memset(tile + (size_t)n_groups * 128ULL, 0, (size_t)(16u - n_groups) * 128ULL);
        for (uint32_t g = 0; g < n_groups; g++) {
            uint32_t t0 = g * 4u;
            uint8_t *blk = tile + (size_t)g * 128ULL;
            float32x4_t mn0 = vdupq_n_f32(out_xmin[t0]), iv0 = vdupq_n_f32(invs[t0]);
            int h1 = (t0 + 1u < n_tok), h2 = (t0 + 2u < n_tok), h3 = (t0 + 3u < n_tok);
            float32x4_t mn1 = h1 ? vdupq_n_f32(out_xmin[t0 + 1u]) : mn0, iv1 = h1 ? vdupq_n_f32(invs[t0 + 1u]) : iv0;
            float32x4_t mn2 = h2 ? vdupq_n_f32(out_xmin[t0 + 2u]) : mn0, iv2 = h2 ? vdupq_n_f32(invs[t0 + 2u]) : iv0;
            float32x4_t mn3 = h3 ? vdupq_n_f32(out_xmin[t0 + 3u]) : mn0, iv3 = h3 ? vdupq_n_f32(invs[t0 + 3u]) : iv0;
            const float *p0 = x + (size_t)t0 * k + col;
            const float *p1 = h1 ? (x + (size_t)(t0 + 1u) * k + col) : p0;
            const float *p2 = h2 ? (x + (size_t)(t0 + 2u) * k + col) : p0;
            const float *p3 = h3 ? (x + (size_t)(t0 + 3u) * k + col) : p0;
            for (uint32_t e = 0; e < 32u; e += 8u) {
                uint8x8x4_t q4;
                q4.val[0] = neon_quant_8u8(p0 + e, mn0, iv0);
                q4.val[1] = h1 ? neon_quant_8u8(p1 + e, mn1, iv1) : vzero;
                q4.val[2] = h2 ? neon_quant_8u8(p2 + e, mn2, iv2) : vzero;
                q4.val[3] = h3 ? neon_quant_8u8(p3 + e, mn3, iv3) : vzero;
                vst4_u8(blk + e * 4u, q4);
            }
        }
    }
}

int ocdsp_matmul_f32(int wid, const float *x_f32, float *y_f32, uint32_t n_tok) {
    if (wid < 0 || wid >= g_num_wgts || g_fd < 0) return -1;
    wgt_t *w = &g_wgts[wid];
    uint32_t m = w->m, k = w->k;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (uint32_t off = 0; off < n_tok; ) {
        uint32_t nc = n_tok - off;
        if (nc > 64u) nc = 64u;
        if (nc == 2u) nc = 1u; /* simple path: N=1 (HVX) or N=3..64 (HMX) */
        float xmin[64], xs[64];
        if (nc == 1u) {
            pack_act_n1(g_arena, x_f32 + (size_t)off * k, k, &xmin[0], &xs[0]);
        } else {
            pack_act_hmx(g_arena, x_f32 + (size_t)off * k, nc, k, xmin, xs);
        }
        struct open_cdsp_matmul req = {
            .format        = OPEN_CDSP_HMX_Q4_INT8,
            .m             = m,
            .k             = k,
            .n             = nc,
            .weight_handle = g_slabs[w->slab_idx].handle,
            .weight_offset = (uint32_t)w->slab_off,
            .x_offset      = 0,
            .y_offset      = CDSP_Y_OFF,
            .flags         = 0,
        };
        if (ioctl(g_fd, OPEN_CDSP_IOC_MATMUL, &req) != 0) {
            perror("OPEN_CDSP_IOC_MATMUL");
            return -1;
        }
        const int32_t *yi_base = (const int32_t *)(g_arena + CDSP_Y_OFF);
        for (uint32_t t = 0; t < nc; t++) {
            const int32_t *yi = yi_base + (size_t)t * m;
            float *yo = y_f32 + (size_t)(off + t) * m;
            float32x4_t v_xs = vdupq_n_f32(xs[t]);
            float32x4_t v_xm = vdupq_n_f32(xmin[t]);
            uint32_t r = 0;
            for (; r + 4 <= m; r += 4) {
                float32x4_t vy = vcvtq_f32_s32(vld1q_s32(yi + r));
                float32x4_t vw = vcvtq_f32_s32(vld1q_s32(w->wsum + r));
                float32x4_t vs = vld1q_f32(w->row_scale + r);
                vst1q_f32(yo + r, vmulq_f32(vfmaq_f32(vmulq_f32(vy, v_xs), vw, v_xm), vs));
            }
            for (; r < m; r++) {
                yo[r] = (xs[t] * (float)yi[r] + xmin[t] * (float)w->wsum[r]) * w->row_scale[r];
            }
        }
        g_stat_calls++;
        g_stat_bytes += w->total_bytes;
        off += nc;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_stat_ms += (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    return 0;
}
