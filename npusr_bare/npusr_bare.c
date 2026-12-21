/* Bare-metal open-cdsp wrapper for npusr SR (CMD_NPUSR_CONV) and MFNetV21 FG (CMD_NPUMF_V21).
 * Compiles npusr_core.inc + npusr_mf.h + hmx_ops.S directly with zero QuRT/FastRPC/libc deps. */

#include <stdint.h>
#include <stddef.h>
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "hexagon_protos.h"

/* ---- Rust runtime hooks provided by open-cdsp/src/main.rs ---- */
extern uint64_t ocdsp_read_pcycle(void);
extern int ocdsp_spawn_worker(int slot, void (*fn)(void *), void *arg);
extern void ocdsp_join_worker(int slot);

/* ---- Minimal freestanding memory helpers ---- */
__attribute__((weak)) void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    while (n && ((uintptr_t)p & 7u)) { *p++ = v; n--; }
    uint64_t v64 = (uint64_t)v * 0x0101010101010101ULL;
    uint64_t *p64 = (uint64_t *)p;
    while (n >= 8) { *p64++ = v64; n -= 8; }
    p = (uint8_t *)p64;
    while (n--) *p++ = v;
    return dst;
}

static void *bare_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 7u) == 0) {
        uint64_t *d64 = (uint64_t *)d;
        const uint64_t *s64 = (const uint64_t *)s;
        while (n >= 8) { *d64++ = *s64++; n -= 8; }
        d = (uint8_t *)d64;
        s = (const uint8_t *)s64;
    }
    while (n--) *d++ = *s++;
    return dst;
}

static int bare_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    while (n--) {
        if (*pa != *pb) return (int)*pa - (int)*pb;
        pa++; pb++;
    }
    return 0;
}

#define memcpy bare_memcpy
#define memcmp bare_memcmp
static inline int abs(int x) { return x < 0 ? -x : x; }

/* ---- Bump allocator backed by caller-provided 8 MB cached scratch buffer ---- */
static uint8_t *g_scratch_base = NULL;
static size_t g_scratch_len = 0;
static size_t g_scratch_pos = 0;

static void *memalign(size_t align, size_t size) {
    if (!g_scratch_base) return NULL;
    size_t pos = (g_scratch_pos + align - 1u) & ~(align - 1u);
    if (pos + size > g_scratch_len) return NULL;
    g_scratch_pos = pos + size;
    return g_scratch_base + pos;
}

/* ---- QuRT & HAP shims mapped onto open-cdsp hardware threads & pcycle ---- */
#define QURT_EOK 0
#define QURT_HVX_MODE_128B 1
#define HAP_COMPUTE_RES_PREEMPTION_CAPABILITY 0
#define HAP_COMPUTE_RES_HMX_LOCK4 1
#define HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION 2
#define HAP_COMPUTE_RES_HMX_NON_SHARED 0

typedef int qurt_thread_t;
typedef struct { int dummy; } qurt_thread_attr_t;
typedef struct {
    void (*lock)(void *);
    void (*unlock)(void *);
    void *mutex;
} compute_res_hmx_mutex_t;
typedef struct { int dummy; } compute_res_vtcm_page_t;
typedef struct { int dummy; } compute_res_attr_t;

static inline int qurt_hvx_lock(int mode) { (void)mode; return QURT_EOK; }
static inline int qurt_hvx_unlock(void) { return QURT_EOK; }
static inline void qurt_thread_attr_init(qurt_thread_attr_t *a) { (void)a; }
static inline void qurt_thread_attr_set_name(qurt_thread_attr_t *a, const char *n) { (void)a; (void)n; }
static inline void qurt_thread_attr_set_stack_addr(qurt_thread_attr_t *a, void *p) { (void)a; (void)p; }
static inline void qurt_thread_attr_set_stack_size(qurt_thread_attr_t *a, size_t s) { (void)a; (void)s; }
static inline void qurt_thread_attr_set_priority(qurt_thread_attr_t *a, int p) { (void)a; (void)p; }
static inline int qurt_thread_get_id(void) { return 0; }
static inline int qurt_thread_get_priority(int id) { (void)id; return 100; }
static inline void qurt_thread_exit(int st) { (void)st; /* return cleanly to worker_loop */ }

static int g_next_worker_slot = 0;

static inline int qurt_thread_create(qurt_thread_t *tid, qurt_thread_attr_t *attr,
                                     void (*fn)(void *), void *arg) {
    (void)attr;
    int slot = g_next_worker_slot++;
    if (slot < 0 || slot >= 3) return -1;
    *tid = slot;
    return ocdsp_spawn_worker(slot, fn, arg);
}

static inline int qurt_thread_join(qurt_thread_t tid, int *status) {
    if (status) *status = 0;
    ocdsp_join_worker(tid);
    return 0;
}

static inline uint64_t HAP_perf_get_qtimer_count(void) {
    return ocdsp_read_pcycle();
}
static inline uint64_t HAP_perf_qtimer_count_to_us(uint64_t ticks) {
    /* 1401.6 MHz Q6 clock (L=0x49) -> ~1402 pcycles/us */
    return ticks / 1402ULL;
}
static inline uint64_t HAP_perf_get_time_us(void) {
    return ocdsp_read_pcycle() / 1402ULL;
}

static inline int power_up(void *ctx) { (void)ctx; return 0; }
static inline int HAP_compute_res_query_capability(int c, unsigned int *o) { (void)c; *o = 0; return 0; }
static inline int HAP_compute_res_query_VTCM(int c, unsigned int *t, compute_res_vtcm_page_t *tl,
                                             unsigned int *a, compute_res_vtcm_page_t *al) {
    (void)c; (void)tl; (void)al; *t = 8u * 1024u * 1024u; *a = 8u * 1024u * 1024u; return 0;
}
static inline void HAP_compute_res_attr_init(compute_res_attr_t *r) { (void)r; }
static inline void HAP_compute_res_attr_set_vtcm_param(compute_res_attr_t *r, size_t w, int s) { (void)r; (void)w; (void)s; }
static inline void HAP_compute_res_attr_set_hmx_param(compute_res_attr_t *r, int s) { (void)r; (void)s; }
static inline unsigned HAP_compute_res_acquire(compute_res_attr_t *r, unsigned t) { (void)r; (void)t; return 1; }
static inline uint8_t *HAP_compute_res_attr_get_vtcm_ptr(compute_res_attr_t *r) { (void)r; return (uint8_t *)0x31000000u; }
static inline int HAP_compute_res_hmx_lock4(unsigned id, unsigned int **b, unsigned t) { (void)id; (void)b; (void)t; return 0; }
static inline int HAP_compute_res_hmx_lock3(unsigned id, int m, compute_res_hmx_mutex_t *mx, unsigned t) { (void)id; (void)m; (void)mx; (void)t; return 0; }
static inline int HAP_compute_res_hmx_lock(unsigned id) { (void)id; return 0; }
static inline void HAP_compute_res_release(unsigned id) { (void)id; }

/* Include the pure npusr SR + MFNetV21 kernel implementation */
#include "npusr_core.inc"

/* ---- Bare-metal entry points called from open-cdsp/src/main.rs ---- */
struct ocdsp_npusr_call {
    const uint8_t *in;
    const uint8_t *w;
    uint32_t w_len;
    uint8_t *out;
    uint32_t w2, h2;
    uint32_t n_layers;
    uint32_t iters;
    uint32_t cb_in[16];
    uint32_t cb_out[16];
    uint64_t usecs;
    uint64_t phases[4];
};

struct ocdsp_npumf_call {
    const uint8_t *in;
    const uint8_t *w;
    uint32_t w_len;
    uint8_t *out;
    uint32_t out_len;
    uint8_t *scratch;
    uint32_t scratch_len;
    uint32_t flags;
    int32_t stages[128];
    uint64_t usecs;
    uint64_t phases[8];
};

static void ensure_bare_session(void) {
    if (!S.active) {
        S.vtcm = (uint8_t *)0x31000000u;
        S.vtcm_size = 8u * 1024u * 1024u;
        memset(S.slot, 0, sizeof S.slot);
        S.cur_slot = -1;
        S.active = 1;
        S.scratch_off = 0;
    }
}

void npusr_invalidate_vtcm_cache(void) {
    memset(S.slot, 0, sizeof S.slot);
    S.cur_slot = -1;
    S.work_end = 0;
    S.mf_vtcm_valid = 0;
    MF.w_cached = 0;
}

/* FSR Lite uses VTCM [0x31000000, ~0x314E4000]; MFNet keeps its packed
 * stage weights at the top of VTCM starting at 0x31613800 for these stages.
 * Clear SR/NN allocation state (FSR overwrites those regions) but preserve
 * MFNet's weight cache so alternating FSR/MFNet jobs does not repack 2 MB
 * of weights on the scalar core every frame. */
void npusr_fsr_preserve_mf_vtcm(void) {
    memset(S.slot, 0, sizeof S.slot);
    S.cur_slot = -1;
    S.work_end = 0;
}

uint32_t npusr_bare_run_sr(struct ocdsp_npusr_call *c) {
    ensure_bare_session();
    struct job job;
    memset(&job, 0, sizeof job);
    job.in = c->in;
    job.w = c->w;
    job.w_len = (int)c->w_len;
    job.out = c->out;
    job.n_layers = (int)c->n_layers;
    job.w2 = (int)c->w2;
    job.h2 = (int)c->h2;
    job.iters = c->iters ? (int)c->iters : 1;
    for (uint32_t l = 0; l < c->n_layers && l < MAXL; l++) {
        job.cb_in[l] = (int)c->cb_in[l];
        job.cb_out[l] = (int)c->cb_out[l];
    }
    g_next_worker_slot = 0;
    run_job(&job);
    c->usecs = job.usecs;
    for (int i = 0; i < 4; i++) c->phases[i] = job.phase[i];
    return (uint32_t)job.err;
}

uint32_t npusr_bare_run_mf(struct ocdsp_npumf_call *c) {
    ensure_bare_session();
    /* Rebind MF scratch pointers directly to caller's scratch VA (preserves prev-frame cache!) */
    g_scratch_base = c->scratch;
    g_scratch_len = c->scratch_len;
    g_scratch_pos = 0;
    MF.init = 0;
    if (!mf_alloc_ddr())
        return 0x200u + 31u;

    struct mf_job mj;
    memset(&mj, 0, sizeof mj);
    for (int i = 0; i < MF_NSTAGES; i++) {
        const int32_t *s = c->stages + i * MF_STAGE_STRIDE;
        mj.st[i].w_off = (size_t)s[0];
        mj.st[i].w_len = (size_t)s[1];
        mj.st[i].w = s[2];
        mj.st[i].h = s[3];
        mj.st[i].n_layers = s[4];
        for (int l = 0; l < mj.st[i].n_layers && l < MF_MAX_ST_LAYERS; l++) {
            mj.st[i].cb_in[l] = s[5 + 2 * l];
            mj.st[i].cb_out[l] = s[5 + 2 * l + 1];
        }
    }
    mj.in = c->in;
    mj.w = c->w;
    mj.w_len = (int)c->w_len;
    mj.out = c->out;
    mj.out_len = (int)c->out_len;
    mj.flags = (int)c->flags;
    g_next_worker_slot = 0;
    run_mf_job(&mj);
    c->usecs = mj.usecs;
    for (int i = 0; i < 8; i++) c->phases[i] = mj.phase[i];
    return (uint32_t)mj.err;
}
