/*
 * open_cdsp_ggml.c - Clean-room bare-metal Hexagon CDSP backend hook for ik_llama.cpp
 *
 * Uses /dev/open-cdsp (ZERO Qualcomm blobs, ZERO FastRPC, ZERO QuRT, ZERO cdsprpcd):
 *  - Q4_0, Q4_K, Q8_0 and optional Q2_K, Q3_K, Q4_1, Q5_0, Q5_1, Q5_K, Q6_K with F32 or Q8_K inputs
 *  - Selects HVX vector, four-token HVX groups or FP16 HMX tiles per matrix
 *  - Maps multi-GB weight slabs zero-copy via apps_smmu compute-cb@1..8 (up to 24 GB)
 *  - Respects OPEN_CDSP_CACHE_MB (default 4096 MB) so 21+ GB models (Qwen4-35B-A3B) never OOM
 *
 * Env vars:
 *   OPEN_CDSP=1            Enable open-cdsp NPU backend
 *   OPEN_CDSP_HMX_DECODE=1 Use HMX for eligible single tokens (auto for selected shapes)
 *   OPEN_CDSP_PREFILL=1    Enable batched 4-token NPU prefill (default 1; set 0 for decode-only)
 *   OPEN_CDSP_PLL=0x3d     Optional safe Q6 PLL slew (e.g. 0x3d = 1171.2 MHz)
 *   OPEN_CDSP_CACHE_MB=4096 Max repacked slab cache size in MiB (default 4096)
 *   OPEN_CDSP_HC_FUSED=1   Fuse HC down/inject/scale/act/up into one NN op
 *   OPEN_CDSP_TOKEN_STATS=1 Aggregate offload timers printed once at exit
 *   OPEN_CDSP_HC_VERIFY=N  Check first N fused HC blocks against scalar dequant
 */

#include "ggml.h"
#include "open_cdsp_plan.h"
#include "ggml-impl.h"

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint32_t g_sleep_gen = 0;
static uint32_t g_sleep_arrived = 0;
static uint32_t g_sleep_waiters = 0;
static int g_npu_active = 0;
static int g_use_sleep_barrier = -1;
static int g_sleep_lat_fd = -1;
static int g_sleep_spin = 512;
static int g_sleep_spin_npu = 0;

int open_cdsp_sleep_barrier_cfg(void);
int open_cdsp_sleep_barrier_cfg(void) {
    if (g_use_sleep_barrier < 0) {
        const char *e = getenv("OPEN_CDSP_SLEEP_BARRIER");
        g_use_sleep_barrier = (e && e[0] == '1') ? 1 : 0;
        const char *sp = getenv("OPEN_CDSP_BARRIER_SPIN");
        if (sp && sp[0]) {
            int v = atoi(sp);
            if (v >= 0) g_sleep_spin = v;
        }
        const char *spn = getenv("OPEN_CDSP_BARRIER_SPIN_NPU");
        if (spn && spn[0]) {
            int v = atoi(spn);
            if (v >= 0) g_sleep_spin_npu = v;
        }
        if (g_use_sleep_barrier) {
            /* Keep CPUs out of deep idle: its 500 us exit latency would
             * otherwise dominate every short wait of the worker team. */
            g_sleep_lat_fd = open("/dev/cpu_dma_latency", O_WRONLY | O_CLOEXEC);
            if (g_sleep_lat_fd >= 0) {
                int32_t lat = 20;
                if (write(g_sleep_lat_fd, &lat, sizeof(lat)) != (ssize_t)sizeof(lat)) {
                    close(g_sleep_lat_fd);
                    g_sleep_lat_fd = -1;
                }
            }
        }
    }
    return g_use_sleep_barrier;
}

void open_cdsp_sleep_barrier(int ith, int nth);
void open_cdsp_sleep_barrier(int ith, int nth) {
    (void)ith;
    if (nth <= 1) return;
    if (g_use_sleep_barrier < 0) open_cdsp_sleep_barrier_cfg();
    uint32_t gen = __atomic_load_n(&g_sleep_gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&g_sleep_arrived, 1, __ATOMIC_ACQ_REL) == (uint32_t)nth) {
        __atomic_store_n(&g_sleep_arrived, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_sleep_gen, gen + 1, __ATOMIC_SEQ_CST);
        if (g_use_sleep_barrier &&
            __atomic_load_n(&g_sleep_waiters, __ATOMIC_SEQ_CST) != 0)
            syscall(SYS_futex, &g_sleep_gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        return;
    }
    if (!g_use_sleep_barrier) {
        while (__atomic_load_n(&g_sleep_gen, __ATOMIC_ACQUIRE) == gen)
            __asm__ __volatile__("yield" ::: "memory");
        return;
    }
    int npu = __atomic_load_n(&g_npu_active, __ATOMIC_RELAXED) != 0;
    int spin = npu ? g_sleep_spin_npu : g_sleep_spin;
    for (int i = 0; i < spin; i++) {
        if (__atomic_load_n(&g_sleep_gen, __ATOMIC_ACQUIRE) != gen)
            return;
        __asm__ __volatile__("isb" ::: "memory");
    }
    __atomic_add_fetch(&g_sleep_waiters, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&g_sleep_gen, __ATOMIC_ACQUIRE) == gen)
        syscall(SYS_futex, &g_sleep_gen, FUTEX_WAIT_PRIVATE, gen, NULL, NULL, 0);
    __atomic_sub_fetch(&g_sleep_waiters, 1, __ATOMIC_RELEASE);
}

#if __has_include("open_cdsp_uapi.h")
#include "open_cdsp_uapi.h"
#else
/* Legacy standalone builds without the driver headers. */
#define OPEN_CDSP_IOC_MAGIC      'C'
#define OPEN_CDSP_MMAP_MBOX_OFF  0x00000ULL
#define OPEN_CDSP_MMAP_ARENA_OFF 0x10000ULL
#define OPEN_CDSP_MMAP_ARENA_WB_OFF 0x20000ULL

struct open_cdsp_bw_req {
    uint32_t avg_kbps;
    uint32_t peak_kbps;
};

struct open_cdsp_map_req {
    uint64_t user_addr;
    uint64_t size;
    uint64_t iova;
    uint32_t handle;
    uint32_t flags;
};

#define OPEN_CDSP_SYNC_FOR_DEVICE 0
#define OPEN_CDSP_SYNC_FOR_CPU    1

struct open_cdsp_sync_req {
    uint32_t handle;
    uint32_t dir;
};

#define OPEN_CDSP_IOC_SET_BW    _IOW(OPEN_CDSP_IOC_MAGIC, 1, struct open_cdsp_bw_req)
#define OPEN_CDSP_IOC_MAP_USER  _IOWR(OPEN_CDSP_IOC_MAGIC, 2, struct open_cdsp_map_req)
#define OPEN_CDSP_IOC_UNMAP     _IOW(OPEN_CDSP_IOC_MAGIC, 3, uint32_t)
#define OPEN_CDSP_IOC_SYNC_BUF  _IOW(OPEN_CDSP_IOC_MAGIC, 4, struct open_cdsp_sync_req)

#endif

static int g_api;
static int g_short, g_affine, g_q8_batch, g_group16, g_q8_affine, g_group16_affine;
static int g_pipeline;
static int g_q6_mode, g_shared_plane, g_hmx_decode, g_q4_int8, g_precache;
static int g_codecode = 0, g_split_pct = 25, g_codecode_min_m = 4096;
static int g_moe_only;
static uint64_t decode_codecode = 0, decode_q4i8 = 0;
static uint64_t decode_dense, decode_queued;
/* OPEN_CDSP_REJECT_LOG=1: enumerate weight shapes left on the CPU. */
static int g_reject_log;
struct reject_stat {
    const char *where;
    enum ggml_type wt, xt;
    uint32_t m, k;
    uint64_t n;
    const char *why;
};
#define MAX_REJECTS 96
static struct reject_stat g_rejects[MAX_REJECTS];
static int g_num_rejects;
static pthread_mutex_t g_rej_mu = PTHREAD_MUTEX_INITIALIZER;
#ifdef OPEN_CDSP_IOC_SUBMIT
static int g_queue;
#endif
#ifdef OPEN_CDSP_IOC_NN_GRAPH
static int g_nn_graph;
static unsigned long long g_stat_nn_graphs;
static inline uint32_t ocdsp_f2u(float f) { union { float f; uint32_t u; } v = { f }; return v.u; }
#endif
static unsigned long long g_stat_queues;

static inline uint32_t scale_count(uint32_t k) {
    return k < 1024 ? 32 : k / 32;
}

static inline uint32_t spans(uint32_t k) {
    return k < 1024 ? k / 256 : 4;
}

static inline uint32_t scale_lane(uint32_t k, uint32_t g, uint32_t b) {
    return b * 8 + (2 * spans(k) - 1 - g);
}


// Each group of eight lanes holds four scales followed by their offsets.
static inline uint32_t offset_lane512(uint32_t block) {
    return scale_lane(512, block / 4, block % 4) + 4;
}

static inline void scatter_sums512(float *sums, uint32_t count) {
    for (uint32_t t = 0; t < count; ++t, sums += 32) {
        float natural[16];
        memcpy(natural, sums, sizeof(natural));
        memset(sums, 0, 128);
        for (uint32_t b = 0; b < 16; ++b) sums[offset_lane512(b)] = natural[b];
    }
}

static inline uint32_t group16_lane(uint32_t padded, uint32_t b) {
    return (b % 8) * 4 + (padded == 512 ? 1 : 3) - b / 8;
}

/* open-cdsp firmware commands */
#define CMD_PING             1
#define CMD_SET_Q6_PLL       16
#define CMD_MAP_WINDOW       18
#define CMD_DCACHE_INV       19
#define CMD_PHYS_READ        6
#define CMD_PHYS_WRITE       7
#define CMD_HVX_ON           8
#define CMD_MATVEC_Q4_SUPER  21
#define CMD_MATVEC_Q8_SUPER  24
#define CMD_MATMUL_Q4_BATCH4 25
#define CMD_MATMUL_Q4_HMX    27

#define CDSP_ARENA_PA       0x8c000000U
#define CDSP_X_OFF          0x000000U   /* 1 MB for X (single or batch4 interleaved) */
#define CDSP_Y_OFF          0x100000U   /* 3 MB for Y output f32 (up to 4 x 180k rows) */
#define CDSP_TLB_VA_BASE    0x40000000U

/* Standard ggml Q4_0, Q8_0, and Q4_K blocks */
typedef struct {
    ggml_fp16_t d;
    uint8_t qs[16];
} ocdsp_block_q4_0;

typedef struct {
    ggml_fp16_t d;
    int8_t qs[32];
} ocdsp_block_q8_0;

typedef struct {
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} ocdsp_block_q4_K;

/* Multi-GB zero-copy SMMU slab (up to 42 GiB across all 12 compute-cb banks!) */
#define MAX_SLABS 640
typedef struct {
    uint8_t *host_ptr;
    size_t   size;
    size_t   used;
    uint64_t pa64;
    uint32_t handle;
} ocdsp_slab_t;

/* Repacked weight tensor cache (65536 slots + O(1) hash table for 256-expert MoE models) */
#define MAX_WGT_CACHE 65536
#define WGT_HT_SIZE   131072
#define WGT_HT_MASK   (WGT_HT_SIZE - 1)
typedef struct {
    const void *src_key;
    enum ggml_type src_type;
    size_t src_stride;
    int         slab_idx;
    size_t      slab_off;
    size_t      total_bytes;
    float      *w_bias;     /* non-NULL for Q4_K: M * (k_pad / 32) bias floats (8*d_b - m_b) */
    uint32_t    m;
    uint32_t    k_orig;
    uint32_t    k_pad;
    uint32_t    cmd_op;     /* CMD_MATVEC_Q4_SUPER or CMD_MATVEC_Q8_SUPER */
    int         is_q4k;
    int         affine;
    int         group16;
    int         compact;
    int         shared_plane;
    int         hmx_slab_idx;    /* -1 until lazily repacked for Q4_HMX prefill */
    size_t      hmx_slab_off;
    size_t      hmx_total_bytes;
    int         q4i8_slab_idx;   /* -1 until lazily repacked for Q4->INT8 HMX decode */
    size_t      q4i8_slab_off;
    size_t      q4i8_total_bytes;
    float      *q4i8_row_scale;  /* M floats: D_row[r] / 255.0f (in MAP_USER slab, zero-copy!) */
    int32_t    *q4i8_wsum;       /* M int32_t: sum_k mb * q_s for u8 zero-point (in slab) */
    float      *q4i8_bias;       /* M * (k_pad/32) offsets for Q4_K and signed-scale Q4_0 */
    size_t      q4i8_rs_off;     /* slab byte offset of q4i8_row_scale */
    size_t      q4i8_ws_off;     /* slab byte offset of q4i8_wsum */
    size_t      q4i8_bias_off;   /* slab byte offset of q4i8_bias */
    int         q4i8_group16;    /* 1 for Q3_K (16-element scales packed in v_mb lo/hi u16) */
    int         q4i8_q6;         /* 1 for Q6_K (16-element u8x8 tiles, 1152 B/tile) */
} ocdsp_wgt_t;

static int                g_inited = 0;   /* 0 = uninit, 1 = ok, -1 = disabled/failed */
static pthread_mutex_t    g_init_mu = PTHREAD_MUTEX_INITIALIZER;
static int                g_fd = -1;
static inline void open_cdsp_npu_enter(void) {
    __atomic_add_fetch(&g_npu_active, 1, __ATOMIC_RELAXED);
}
static inline void open_cdsp_npu_exit(void) {
    __atomic_sub_fetch(&g_npu_active, 1, __ATOMIC_RELEASE);
}
static int open_cdsp_npu_ioctl(unsigned long req, void *arg) {
    int rc;
    open_cdsp_npu_enter();
    rc = ioctl(g_fd, req, arg);
    open_cdsp_npu_exit();
    return rc;
}
static int n2_verify_env = -1;
static int n2_verify_on(void) {
    if (n2_verify_env < 0) {
        const char *e = getenv("OPEN_CDSP_N2_VERIFY");
        n2_verify_env = e && e[0] == '1';
    }
    return n2_verify_env;
}
static uint64_t n2v_dense_calls, n2v_hc_calls, n2v_hc_super_calls, n2v_moe_calls;
static int n2v_max_rows;
static inline void n2v_note_rows(int nrows) {
    if (nrows > n2v_max_rows) n2v_max_rows = nrows;
}
static double n2v_dense_err, n2v_dense_norm, n2v_dense_max;
static double n2v_hc_err, n2v_hc_norm, n2v_hc_max;
static double n2v_moe_err, n2v_moe_norm, n2v_moe_max;
static uint64_t pv_moe_calls, pv_moe_tokens, pv_moe_top1_ok, pv_moe_top1_total;
static double pv_moe_err, pv_moe_norm, pv_moe_max;
static inline void n2v_add(double *err, double *norm, double *maxv,
                           const float *got, const float *ref, size_t n) {
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];
        *err += d * d;
        *norm += (double)ref[i] * (double)ref[i];
        double a = fabs(d);
        if (a > *maxv) *maxv = a;
    }
}

static volatile uint32_t *g_mb = NULL;
static uint8_t           *g_arena = NULL;
static int                g_prefill_en = 1;
static size_t             g_cache_limit_bytes = 24576ULL * 1024ULL * 1024ULL; /* 24 GiB default, bounded by MemAvailable */
static size_t             g_slab_total_bytes = 0;

static size_t get_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024ULL;
}

static ocdsp_slab_t       g_slabs[MAX_SLABS];
static int                g_num_slabs = 0;

static ocdsp_wgt_t        g_wgts[MAX_WGT_CACHE];
static int                g_num_wgts = 0;
static int32_t            g_wgt_ht[WGT_HT_SIZE]; /* 0 = empty, >0 = index + 1 */
static int                g_moe_en = 0; /* opt-in via OPEN_CDSP_MOE=1 (CPU MoE is faster at 6.5-7.7 GB/s NPU DDR) */
static int                g_hmx_en = 1; /* bare-metal HMX FP16 prefill (disable with OPEN_CDSP_HMX=0) */

/* 48-slot (768 MB) persistent 16 MB JTLB ring cache */
static uint64_t           g_tlb_pa[48];
static uint32_t           g_tlb_next = 0;

static uint64_t           g_stat_calls = 0;
static uint64_t           g_stat_prefill_calls = 0;
static uint64_t           g_stat_bytes = 0;
static double             g_stat_ms = 0.0;
static int profile_hmx;
static uint64_t hmx_calls, hmx_pack_ns, hmx_compute_ns, hmx_unpack_ns;
static uint64_t q4i8_prof_calls, q4i8_pack_ns, q4i8_ioctl_ns, q4i8_unpack_ns, q4i8_bias_ns, q4i8_dsp_cyc;

static uint64_t elapsed_ns(struct timespec start, struct timespec end) {
    return (end.tv_sec - start.tv_sec) * 1000000000LL + end.tv_nsec - start.tv_nsec;
}

#ifdef OPEN_CDSP_IOC_MATMUL
/* Aggregate in memory to keep per-call logging out of the hot path. */
struct shape_stat {
    uint32_t type, format, m, k, n;
    uint64_t calls, cycles, elapsed_ns, bytes;
};
static struct shape_stat shapes[256];
static unsigned shape_count;
static int profile_shapes;

static void record_shape(const ocdsp_wgt_t *w, const struct open_cdsp_matmul *job,
                         const struct timespec *start, size_t weight_bytes) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    unsigned i = 0;
    for (; i < shape_count; ++i) {
        struct shape_stat *s = &shapes[i];
        if (s->type == (uint32_t)w->src_type && s->format == job->format &&
            s->m == job->m && s->k == job->k && s->n == job->n) break;
    }
    if (i == sizeof(shapes) / sizeof(*shapes)) return;
    if (i == shape_count) {
        shapes[i] = (struct shape_stat){.type = w->src_type, .format = job->format,
                                      .m = job->m, .k = job->k, .n = job->n};
        ++shape_count;
    }
    shapes[i].calls++;
    shapes[i].cycles += job->cycles;
    shapes[i].elapsed_ns += elapsed_ns(*start, end);
    shapes[i].bytes += weight_bytes;
}
#endif


static inline uint32_t mb_r32(uint32_t byte_off) {
    return g_mb[byte_off >> 2];
}

static inline void mb_w32(uint32_t byte_off, uint32_t val) {
    g_mb[byte_off >> 2] = val;
}

static uint32_t send_cmd_start(uint32_t op, uint32_t a0, uint32_t a1, uint32_t a2) {
    uint32_t seq = mb_r32(0x30) + 1;
    mb_w32(0x38, op);
    mb_w32(0x3c, a0);
    mb_w32(0x40, a1);
    mb_w32(0x44, a2);
    __sync_synchronize();
    mb_w32(0x30, seq);
    return seq;
}

static int send_cmd_wait(uint32_t op, uint32_t seq, uint32_t *res0, uint32_t *res1) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        if (mb_r32(0x34) == seq) {
            if (res0) *res0 = mb_r32(0x48);
            if (res1) *res1 = mb_r32(0x4c);
            return 0;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (dt > 5.0) {
            fprintf(stderr, "open-cdsp: CMD %u TIMEOUT (exc_ssr=0x%x elr=0x%x badva=0x%x)\n",
                    op, mb_r32(0x54), mb_r32(0x58), mb_r32(0x5c));
            return -1;
        }
    }
}

static int send_cmd(uint32_t op, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t *res0, uint32_t *res1) {
    uint32_t seq = send_cmd_start(op, a0, a1, a2);
    return send_cmd_wait(op, seq, res0, res1);
}

static unsigned long long q40_routes, q40_admitted;
#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
#ifdef OPEN_CDSP_FEATURE_Q40_TILES
#include "open_cdsp_q40.h"
#endif
static int direct_enabled, direct_tiles, direct_swiglu;
static uint64_t direct_map_ns, direct_graph_ns, direct_pack_ns;
static unsigned long long direct_routes, direct_requested;
#endif

static int open_cdsp_init(void);

// Low-overhead aggregate timers, printed once at exit when requested.
enum { ST_DENSE_K, ST_WIDE, ST_MOE, ST_HC, ST_COUNT };
static int g_token_stats = -1;
static uint64_t stat_calls[ST_COUNT], stat_ioctl_ns[ST_COUNT];
static uint64_t stat_copy_ns[ST_COUNT], stat_build_ns[ST_COUNT];
static uint64_t stat_cycles[ST_COUNT];
static uint64_t stat_projections[ST_COUNT];

static inline int token_stats_enabled(void) {
    if (g_token_stats < 0) {
        const char *e = getenv("OPEN_CDSP_TOKEN_STATS");
        g_token_stats = e && e[0] == '1';
    }
    return g_token_stats;
}
static inline uint64_t token_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
int open_cdsp_max_n(void);
int open_cdsp_max_n(void) {
    static int max_n = -1;
    if (max_n < 0) {
        const char *e = getenv("OPEN_CDSP_MAX_N");
        int v = e && e[0] ? atoi(e) : 2;
        if (v < 1) v = 1;
        if (v > 4) v = 4;
        max_n = v;
    }
    return max_n;
}
static int prefill_chunk_env = -1, prefill_hmx_env = -1, prefill_hmx_feature;
int open_cdsp_prefill_chunk_enabled(void);
int open_cdsp_prefill_chunk_enabled(void) {
    if (prefill_chunk_env < 0) {
        const char *e = getenv("OPEN_CDSP_PREFILL_CHUNK");
        prefill_chunk_env = e && e[0] == '1';
    }
    return prefill_chunk_env;
}
int open_cdsp_prefill_hmx_requested(void);
int open_cdsp_prefill_hmx_requested(void) {
    if (prefill_hmx_env < 0) {
        const char *e = getenv("OPEN_CDSP_PREFILL_HMX");
        prefill_hmx_env = e && e[0] == '1';
    }
    return prefill_hmx_env;
}
int open_cdsp_prefill_hmx_enabled(void);
int open_cdsp_prefill_hmx_enabled(void) {
    return open_cdsp_prefill_hmx_requested() && prefill_hmx_feature;
}
static int prefill_hmx_dense_env = -1, prefill_verify_env = -1;
static int prefill_verify_ref_flag;
int open_cdsp_prefill_verify_enabled(void);
int open_cdsp_prefill_verify_enabled(void) {
    if (prefill_verify_env < 0) {
        const char *e = getenv("OPEN_CDSP_PREFILL_VERIFY");
        prefill_verify_env = e && e[0] == '1';
    }
    return prefill_verify_env;
}
int open_cdsp_prefill_hmx_dense_enabled(void);
int open_cdsp_prefill_hmx_dense_enabled(void) {
    if (prefill_hmx_dense_env < 0) {
        const char *e = getenv("OPEN_CDSP_PREFILL_HMX_DENSE");
        prefill_hmx_dense_env = e && e[0] == '1';
    }
    return open_cdsp_prefill_hmx_enabled();
}
int open_cdsp_prefill_verify_ref(void);
int open_cdsp_prefill_verify_ref(void) {
    return prefill_verify_ref_flag;
}
void open_cdsp_prefill_set_ref(int v);
void open_cdsp_prefill_set_ref(int v) {
    prefill_verify_ref_flag = v;
}
int open_cdsp_prefill_rows_ok(int nrows);
int open_cdsp_prefill_rows_ok(int nrows) {
    if (nrows < 1) return 0;
    if (nrows <= open_cdsp_max_n()) return 1;
    return open_cdsp_prefill_chunk_enabled() || open_cdsp_prefill_hmx_requested();
}
static int open_cdsp_rows_limit(void) {
    int m = open_cdsp_max_n();
    if (open_cdsp_prefill_hmx_enabled()) m = 256;
    else if (open_cdsp_prefill_chunk_enabled() && m < 4) m = 4;
    return m;
}
static int open_cdsp_hvx_rows_limit(void) {
    int m = open_cdsp_rows_limit();
    return m > 4 ? 4 : m;
}
static void print_host_stats(void) {
    static const char *names[ST_COUNT] = {"DENSE_K", "WIDE", "MOE", "HC"};
    if (!token_stats_enabled()) return;
    for (int i = 0; i < ST_COUNT; i++) {
        if (!stat_calls[i]) continue;
        fprintf(stderr,
            "CDSP_HOST_STATS %s calls=%llu projections=%llu ioctl_ms=%.3f copy_ms=%.3f "
            "build_ms=%.3f dsp_ms=%.3f avg_ioctl_us=%.1f avg_copy_us=%.1f avg_dsp_us=%.1f\n",
            names[i], (unsigned long long)stat_calls[i],
            (unsigned long long)stat_projections[i],
            stat_ioctl_ns[i] / 1e6, stat_copy_ns[i] / 1e6, stat_build_ns[i] / 1e6,
            stat_cycles[i] / 1305.6e6 * 1e3,
            stat_ioctl_ns[i] / 1e3 / stat_calls[i],
            stat_copy_ns[i] / 1e3 / stat_calls[i],
            stat_cycles[i] / 1305.6e3 * 1e3 / stat_calls[i]);
    }
}

#ifdef OPEN_CDSP_IOC_MOE
#include "open_cdsp_moe.h"
#include <sys/sysmacros.h>

static struct ocdsp_moe_index moe_index;
static struct open_cdsp_moe moe_layers[40];
static uintptr_t moe_bases[40];
static unsigned long long moe_calls, moe_cycles;
static unsigned long long moe_uniq_sum, moe_uniq_calls;
static int moe_fd = -1, moe_disabled;

static int moe_source_matches(const struct ggml_tensor *w, uint64_t offset) {
    FILE *maps = fopen("/proc/self/maps","r");
    if (!maps) return 0;
    char line[1024], perms[5];
    unsigned long first, end, pos, ino;
    unsigned ma, mi;
    uintptr_t ptr = (uintptr_t)w->data;
    int ok = 0;
    while (fgets(line,sizeof(line),maps)) {
        if (sscanf(line,"%lx-%lx %4s %lx %x:%x %lu",&first,&end,perms,&pos,&ma,&mi,&ino) != 7 ||
            ptr < first || ptr >= end) continue;
        if (ino != moe_index.ino || ptr-first+pos != offset) break;
        ok = makedev(ma,mi) == moe_index.dev;
        if (!ok) {
            // Btrfs maps report the superblock device, stat reports the subvolume.
            char file[96];
            struct stat st;
            snprintf(file,sizeof(file),"/proc/self/map_files/%lx-%lx",first,end);
            ok = !stat(file,&st) && st.st_dev == moe_index.dev && st.st_ino == moe_index.ino;
        }
        break;
    }
    fclose(maps);
    return ok;
}

// Only accept file-backed tensors from the model used to build this cache.
static int moe_load_layer(const struct ggml_tensor *const w[8]) {
    if (moe_fd < 0) {
        struct open_cdsp_caps caps;
        const char *path = getenv("OPEN_CDSP_MOE_CACHE");
        const char *src = getenv("OPEN_CDSP_MOE_MODEL");
        if (!path || !src || open_cdsp_init() || !g_api ||
            ioctl(g_fd,OPEN_CDSP_IOC_GET_CAPS,&caps) || !(caps.features & OPEN_CDSP_FEATURE_MOE)) return -1;
        int model = open(src,O_RDONLY|O_CLOEXEC);
        int fd = open(path,O_RDONLY|O_CLOEXEC);
        int rc = ocdsp_moe_index_read(fd,model,&moe_index);
        const char *thp = getenv("OPEN_CDSP_MOE_THP");
        const char *huge = getenv("OPEN_CDSP_MOE_HUGETLB");
        if ((thp && thp[0] == '1') || (huge && huge[0] == '1')) {
            if (model >= 0) posix_fadvise(model, 0, 0, POSIX_FADV_DONTNEED);
            if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        if (model >= 0) close(model);
        if (rc) { if (fd >= 0) close(fd); return -1; }
        moe_fd = fd;
    }
    unsigned l;
    int consumed = 0;
    if (sscanf(w[0]->name,"blk.%u.ffn_up_exps.weight%n",&l,&consumed) != 1 ||
        !consumed || w[0]->name[consumed] || l>=40) return -1;
    uintptr_t base = (uintptr_t)w[0]->data - moe_index.tensor[l][0].offset;
    if (!base || (moe_bases[l] && moe_bases[l] != base)) return -1;
    for (int j=0;j<8;j++) {
        uint64_t off = moe_index.tensor[l][j].offset;
        if ((uintptr_t)w[j]->data != base+off ||
            (!moe_bases[l] && !moe_source_matches(w[j],off))) return -1;
    }
    if (!moe_bases[l]) {
        const char *huge = getenv("OPEN_CDSP_MOE_HUGETLB");
        int use_huge = huge && huge[0] == '1' &&
                       ocdsp_moe_huge_free_bytes() >= (444ULL<<20);
        if (!use_huge) {
            size_t avail = get_mem_available_bytes();
            if (avail && avail < (2048ULL<<20)) return -1;
        }
        if (ocdsp_moe_pin(g_fd,moe_fd,&moe_index,l,moe_layers+l)) return -1;
        moe_bases[l] = base;
    }
    return (int)l;
}
#endif

static uint32_t moe_routes[8];

void open_cdsp_verify_routes(const struct ggml_tensor *ids);
void open_cdsp_verify_routes(const struct ggml_tensor *ids) {
    fprintf(stderr,"MOE_ROUTES %s match=%d\n",ids->name,
            ids->type==GGML_TYPE_I32 && ids->ne[0]==8 &&
            !memcmp(ids->data,moe_routes,sizeof(moe_routes)));
}

struct moe_q8 { int8_t x[32]; float scale, sum; int32_t bias[2]; };
struct moe_trace {
    uint32_t cycles[15], magic;
    float prob[8], shared, padding[7], act[9][512], down[9][2048];
    struct moe_q8 q[9][16];
};
static struct moe_trace trace;
_Static_assert(sizeof(trace)==775*128,"MoE trace ABI");

#ifdef OPEN_CDSP_IOC_MOE
extern void quantize_row_q8_1_x4(const float *, void *, int64_t);
static struct open_cdsp_moe replay_cmd;
static float replay_input[2048];
static struct moe_trace replay[2];
static int replay_ready;
static float routed_ref[2048];

static void moe_replay(const float *act) {
    struct { _Float16 d[8]; int8_t qs[128]; } cpu[32];
    struct moe_q8 ref[8][16]={0};
    quantize_row_q8_1_x4(act,cpu,4096);
    for (int i=0;i<128;i++) {
        struct moe_q8 *b=&ref[i/16][i%16];
        memcpy(b->x,cpu[i/4].qs+32*(i%4),32);
        b->scale=cpu[i/4].d[i%4];
        b->sum=cpu[i/4].d[4+i%4];
    }
    replay_ready=0;
    for (int mode=0;mode<2;mode++) {
        struct open_cdsp_moe cmd=replay_cmd;
        cmd.input=256+128*mode;
        uint8_t *in=g_arena+cmd.input;
        memcpy(in,replay_input,8192);
        memset(in+8192,0,16384);
        for (int r=0;r<8;r++) {
            if (mode) memcpy(in+8192+r*2048,act+r*512,2048);
            else memcpy(in+8192+r*2048,ref[r],sizeof(ref[r]));
        }
        memset(g_arena+cmd.output+8192,0,128);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MOE, &cmd)) return;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        memcpy(&replay[mode],g_arena+cmd.output+8192,sizeof(trace));
        if (replay[mode].magic!=trace.magic || memcmp(cmd.experts,moe_routes,32)) return;
    }
    replay_ready=1;
    for (int t=0;t<3;t++) {
        const struct moe_trace *v=t==2 ? &trace : replay+t;
        int codes=0, scales=0, sums=0;
        for (int r=0;r<8;r++) for (int j=0;j<16;j++) {
            const struct moe_q8 *a=&ref[r][j],*b=&v->q[r+1][j];
            int diff=0;
            for (int k=0;k<32;k++) diff+=a->x[k]!=b->x[k];
            _Float16 fields[4]={a->scale,b->scale,a->sum,b->sum};
            uint16_t bits[4];
            memcpy(bits,fields,sizeof(bits));
            int dd=bits[1]-bits[0], ds=bits[3]-bits[2];
            if (diff || dd || ds) fprintf(stderr,"MOE_DIFF %c r=%d b=%d q=%d d=%d s=%d\n",'A'+t,r,j,diff,dd,ds);
            codes+=diff;
            scales+=dd!=0;
            sums+=ds!=0;
        }
        fprintf(stderr,"MOE_BITS %c q=%d d=%d s=%d\n",'A'+t,codes,scales,sums);
    }
}

static void moe_down_errors(const float *cpu) {
    struct open_cdsp_moe cmd=replay_cmd;
    cmd.input=512;
    memcpy(g_arena+cmd.input,replay_input,8192);
    memset(g_arena+cmd.input+8192,0,8192);
    memcpy(g_arena+cmd.input+16384,cpu,65536);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    replay_ready=!open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MOE, &cmd) && !memcmp(cmd.experts,moe_routes,32);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (!replay_ready) return;
    memcpy(routed_ref,g_arena+cmd.output,8192);
    for (int t=0;t<3;t++) {
        const struct moe_trace *v=t==2 ? &trace : replay+t;
        for (int r=0;r<8;r++) {
            double err=0,norm=0;
            for (int j=0;j<2048;j++) {
                double x=cpu[r*2048+j], d=v->down[r+1][j]-x;
                err+=d*d;
                norm+=x*x;
            }
            fprintf(stderr,"MOE_EXPERT %c r=%d L2=%.9g\n",'A'+t,r,sqrt(err/norm));
        }
    }
}
#endif

static int moe_quant_diff(const float *a, const float *b, int n) {
    int diff=0;
    for (int j=0;j<n;j+=32) {
        float x=0,y=0;
        for (int k=j;k<j+32;k++) {
            x=fmaxf(x,fabsf(a[k]));
            y=fmaxf(y,fabsf(b[k]));
        }
        float dx=x/127.f, dy=y/127.f;
        x=x ? 1.f/(x/127.f) : 0;
        y=y ? 1.f/(y/127.f) : 0;
        int sx=0,sy=0;
        for (int k=j;k<j+32;k++) {
            int u=lrintf(x*a[k]),v=lrintf(y*b[k]);
            sx+=u;
            sy+=v;
            diff+=u!=v;
        }
        if ((_Float16)dx!=(_Float16)dy || (_Float16)(dx*sx)!=(_Float16)(dy*sy))
            fprintf(stderr,"MOE_SCALE n=%d block=%d d=%d sum=%d\n",n,j/32,
                    (_Float16)dx!=(_Float16)dy,(_Float16)(dx*sx)!=(_Float16)(dy*sy));
    }
    return diff;
}

void open_cdsp_verify_stage(const struct ggml_tensor *node, int stage);
void open_cdsp_verify_stage(const struct ggml_tensor *node, int stage) {
    if (trace.magic!=0x4d4f4532 || node->type!=GGML_TYPE_F32 || !ggml_is_contiguous(node)) return;
    float combined[2048]={0};
    const float *cpu=node->data, *dsp;
    int n;
    switch(stage) {
    case 9: dsp=trace.prob; n=8; break;
    case 11: dsp=trace.act[1]; n=4096; break;
    case 12: dsp=trace.down[1]; n=16384; break;
    case 13:
        for (int i=0;i<8;i++) for (int j=0;j<2048;j++)
            combined[j]+=trace.prob[i]*trace.down[i+1][j];
        dsp=combined; n=2048; break;
    case 15: dsp=trace.act[0]; n=512; break;
    case 16: dsp=trace.down[0]; n=2048; break;
    case 17:
        for (int j=0;j<2048;j++) combined[j]=trace.shared*trace.down[0][j];
        dsp=combined; n=2048; break;
    default: return;
    }
    if (ggml_nelements(node)!=n) return;
#ifdef OPEN_CDSP_IOC_MOE
    if (getenv("OPEN_CDSP_MOE_REPLAY")) {
        if (stage==11) moe_replay(cpu);
        if (stage==12 && replay_ready) moe_down_errors(cpu);
        if (stage==13 && replay_ready) {
            double e=0, ss=0;
            for (int i=0;i<2048;i++) {
                double d=(double)cpu[i]-routed_ref[i];
                e+=d*d;
                ss+=(double)cpu[i]*cpu[i];
            }
            fprintf(stderr,"MOE_REDUCE L2=%.9g\n",sqrt(e/ss));
        }
        if (stage==9) {
            float peak=0;
            for (int i=0;i<8;i++) peak=fmaxf(peak,fabsf(cpu[i]-dsp[i]));
            fprintf(stderr,"MOE_PROB max_abs=%.9g\n",(double)peak);
        }
    }
#endif
    double err=0,norm=0;
    for (int i=0;i<n;i++) {
        double d=(double)dsp[i]-cpu[i];
        err+=d*d;
        norm+=(double)cpu[i]*cpu[i];
    }
    fprintf(stderr,"MOE_STAGE %s stage=%d L2=%.9g qdiff=%d exact=%d\n",node->name,stage,
            norm ? sqrt(err/norm) : sqrt(err),
            stage==11 || stage==15 ? moe_quant_diff(cpu,dsp,n) : -1,
            !memcmp(cpu,dsp,n*sizeof(float)));
}

#ifdef OPEN_CDSP_IOC_MOE
static void pv_moe_ref_verify(struct open_cdsp_moe *m, const struct ggml_tensor *mx,
                              const float *result, int nrows) {
    unsigned saved_q6 = m->shared_q6 & 1u;
    for (int t = 0; t < nrows; t++) {
        struct open_cdsp_moe m1 = *m;
        m1.shared_q6 = saved_q6; /* nrows = 1: HVX reference path */
        memcpy(g_arena + m->input, (const char *)mx->data + (size_t)t * 2048 * 4,
               2048 * 4);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        int rc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MOE, &m1);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (rc) {
            fprintf(stderr, "PREFILL_VERIFY MOE ref error t=%d rc=%d\n", t, rc);
            return;
        }
        const float *ref = (const float *)(g_arena + m1.output);
        const float *got = result + (size_t)t * 2048;
        if (pv_moe_calls < 3 && t == 0) {
            int nz = 0, huge = 0;
            for (int i = 0; i < 2048; i++) {
                if (got[i] != 0.0f) nz++;
                if (!(got[i] > -1e4f && got[i] < 1e4f)) huge++;
            }
            fprintf(stderr, "PV_MOE_DBG call=%llu nz=%d huge=%d g0=%g r0=%g g32=%g r32=%g g512=%g r512=%g g1024=%g r1024=%g g2048?=%g\n",
                (unsigned long long)pv_moe_calls, nz, huge,
                got[0], ref[0], got[32], ref[32], got[512], ref[512], got[1024], ref[1024], got[2047]);
        }
        double tmax = 0.0;
        for (int i = 0; i < 2048; i++) {
            double d = (double)got[i] - (double)ref[i];
            pv_moe_err += d * d;
            pv_moe_norm += (double)ref[i] * (double)ref[i];
            double a = fabs(d);
            if (a > pv_moe_max) pv_moe_max = a;
            if (a > tmax) tmax = a;
        }
        if (tmax > 1e-3 && pv_moe_tokens < 200)
            fprintf(stderr, "PV_BAD call=%llu layt=%llu nrows=%d t=%d tmax=%g g0=%g r0=%g\n",
                (unsigned long long)pv_moe_calls,
                (unsigned long long)pv_moe_tokens, nrows, t, tmax, got[0], ref[0]);
        size_t gi = 0, ri = 0;
        for (int i = 1; i < 2048; i++) {
            if (got[i] > got[gi]) gi = (size_t)i;
            if (ref[i] > ref[ri]) ri = (size_t)i;
        }
        pv_moe_top1_total++;
        if (gi == ri) pv_moe_top1_ok++;
        pv_moe_tokens++;
    }
    pv_moe_calls++;
}

static void moe_n2_verify(struct open_cdsp_moe *m, const struct ggml_tensor *mx,
                          const float *result, int nrows) {
    n2v_note_rows(nrows);
    unsigned saved_q6 = m->shared_q6 & 1u;
    for (int t = 0; t < nrows; t++) {
        struct open_cdsp_moe m1 = *m;
        m1.shared_q6 = saved_q6;
        memcpy(g_arena + m->input, (const char *)mx->data + (size_t)t * 2048 * 4, 2048 * 4);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        int rc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MOE, &m1);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (rc) {
            fprintf(stderr, "N2_VERIFY MOE edge=%s t=%d rc=%d\n", mx->name, t, rc);
            return;
        }
        n2v_add(&n2v_moe_err, &n2v_moe_norm, &n2v_moe_max,
                (const float *)(g_arena + m->output), result + (size_t)t * 2048, 2048);
    }
    n2v_moe_calls++;
}
#endif

int open_cdsp_moe_layer(struct ggml_tensor *const *n, float *result);
int open_cdsp_moe_layer(struct ggml_tensor *const *n, float *result) {
#ifdef OPEN_CDSP_IOC_MOE
    if (moe_disabled) return -1;
    /* Layout A (N=1 fused shared gate): 19 nodes, result n[18].
     * Layout B (N=2 unfused sigmoid+mul): 20 nodes, result n[19]. */
    const int layout_b = n[17]->op != GGML_OP_FUSED_MUL_UNARY;
    const struct ggml_tensor *result_node = layout_b ? n[19] : n[18];
    const struct ggml_tensor *weights[8] = {
        n[11]->src[0], n[11]->src[1], n[12]->src[0], n[0]->src[0],
        layout_b ? n[16]->src[0] : n[14]->src[0],
        layout_b ? n[14]->src[0] : n[15]->src[0],
        layout_b ? n[14]->src[1] : n[15]->src[1],
        layout_b ? n[15]->src[0] : n[16]->src[0]
    };
    for (unsigned j=0;j<8;j++) if (!weights[j]) return -1;
    unsigned wl = 0;
    int wl_end = 0;
    if (sscanf(weights[0]->name,"blk.%u.ffn_up_exps.weight%n",&wl,&wl_end) == 1 &&
        wl_end && !weights[0]->name[wl_end] && wl >= 40) {
        return -1;
    }
    int layer = moe_load_layer(weights);
    if (layer >= 0) {
        struct open_cdsp_moe *m = &moe_layers[layer];
        const struct ggml_tensor *mx = n[0]->src[1];
        const int nrows = mx ? (int)ggml_nrows(mx) : 0;
        if (!mx || mx->type != GGML_TYPE_F32 || mx->ne[0] != 2048 ||
            !open_cdsp_prefill_rows_ok(nrows) || mx->ne[2] != 1 || mx->ne[3] != 1 ||
            !ggml_is_contiguous(mx) || ggml_nrows(result_node) != nrows ||
            result_node->type != GGML_TYPE_F32 || result_node->ne[0] != 2048 ||
            ggml_nelements(result_node) != 2048*nrows ||
            !ggml_is_contiguous(result_node)) return -1;
        const unsigned saved_q6 = m->shared_q6;
        const int hmx_step = open_cdsp_prefill_hmx_enabled();
        const int step = hmx_step ? 512 : open_cdsp_hvx_rows_limit();
        const int tracing = nrows == 1 && getenv("OPEN_CDSP_MOE_TRACE") && getenv("OPEN_CDSP_MOE_VERIFY");
        m->input = tracing ? 128 : CDSP_X_OFF;
        trace.magic=0;
        if (tracing) memset(g_arena+CDSP_Y_OFF+8192,0,128);
        m->output = (tracing || !hmx_step || nrows <= 4) ? CDSP_Y_OFF : 0x400000u;
        memcpy(&m->limit,n[11]->op_params+1,sizeof(m->limit));
        for (int off = 0; off < nrows; off += step) {
            const int nr = nrows - off < step ? nrows - off : step;
            const size_t io_bytes = (size_t)8192 * nr;
            m->shared_q6 = (saved_q6 & 1u) | ((unsigned)(nr - 1) << 1);
            uint64_t mt0 = token_stats_enabled() ? token_now_ns() : 0;
            memcpy(g_arena+m->input, (const char *)mx->data + (size_t)off*2048*4, io_bytes);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            uint64_t mt1 = token_stats_enabled() ? token_now_ns() : 0;
            int mrc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MOE, m);
            m->shared_q6 = saved_q6;
            uint64_t mt2 = token_stats_enabled() ? token_now_ns() : 0;
            if (token_stats_enabled()) {
                stat_calls[ST_MOE]++;
                if (!mrc) {
                    stat_ioctl_ns[ST_MOE] += mt2 - mt1;
                    stat_copy_ns[ST_MOE] += mt1 - mt0;
                    stat_cycles[ST_MOE] += m->cycles;
                }
            }
            if (mrc) {
                fprintf(stderr,"OpenCDSP MoE disabled at %s (layer=%d, errno=%d)\n",
                        weights[0]->name,layer,errno);
                moe_disabled = 1;
                return -1;
            }
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            uint64_t mt3 = token_stats_enabled() ? token_now_ns() : 0;
            memcpy(result + (size_t)off*2048, g_arena+m->output, io_bytes);
            if (token_stats_enabled()) stat_copy_ns[ST_MOE] += token_now_ns() - mt3;
            if (nr > 1) {
                if (layer == 0)
                    fprintf(stderr, "MOE_DBG layer=%d nr=%d uniq=%08x q6=%u ids=%u,%u,%u,%u,%u,%u,%u,%u\n",
                            layer, nr, m->uniq, m->shared_q6 & 1u,
                            m->experts[0], m->experts[1], m->experts[2], m->experts[3],
                            m->experts[4], m->experts[5], m->experts[6], m->experts[7]);
                moe_uniq_sum += m->uniq;
                moe_uniq_calls++;
                if (hmx_step && open_cdsp_prefill_verify_enabled() &&
                    !open_cdsp_prefill_verify_ref()) {
                    struct ggml_tensor mxc = *mx;
                    mxc.data = (char *)mx->data + (size_t)off * 2048 * 4;
                    mxc.ne[1] = nr;
                    pv_moe_ref_verify(m, &mxc, result + (size_t)off * 2048, nr);
                }
                if (n2_verify_on()) {
                    struct ggml_tensor mxc = *mx;
                    mxc.data = (char *)mx->data + (size_t)off*2048*4;
                    mxc.ne[1] = nr;
                    moe_n2_verify(m, &mxc, result + (size_t)off*2048, nr);
                }
            }
            if (tracing) {
                replay_cmd=*m;
                memcpy(replay_input,n[0]->src[1]->data,8192);
                memcpy(&trace,g_arena+CDSP_Y_OFF+8192,sizeof(trace));
                if (trace.magic==0x4d4f4532) {
                    fprintf(stderr,"MOE_CYCLES %d",layer);
                    for (int k=0;k<15;k++) fprintf(stderr," %u",trace.cycles[k]);
                    fprintf(stderr,"\n");
                }
            }
            if (off + nr == nrows) memcpy(moe_routes,m->experts,sizeof(moe_routes));
            moe_calls++;
            moe_cycles += m->cycles;
        }
        return 0;
    }
    fprintf(stderr,"OpenCDSP MoE disabled at %s (layer=%d, errno=%d)\n",weights[0]->name,layer,errno);
    moe_disabled = 1;
#else
    (void)n; (void)result;
#endif
    return -1;
}

#ifdef OPEN_CDSP_FEATURE_DENSE_K
#include "open_cdsp_dense.h"
static int dense_k_enabled, dense_packed, dense_q40_enabled;
#ifdef OPEN_CDSP_FEATURE_DENSE_WIDE
#include "open_cdsp_wide.h"
#endif
static struct {
    const void *data, *second;
    uint32_t rows, first_rows, q6, handle;
} dense_cache[96];
static unsigned dense_count;
static unsigned long long dense_calls[2], dense_cycles[2];

static int dense_k_supported(const struct ggml_tensor *w, const struct ggml_tensor *x,
                             const struct ggml_tensor *y) {
    int nr = (int)ggml_nrows(x);
    return dense_k_enabled && (w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q6_K) &&
        w->ne[0]==2048 && w->ne[1]>=4096 && w->ne[1]<=16384 && !(w->ne[1]%512) &&
        w->ne[2]==1 && w->ne[3]==1 &&
        ggml_nelements(w)==2048*w->ne[1] && x->type==GGML_TYPE_F32 && x->ne[0]==2048 &&
        nr >= 1 && (nr <= open_cdsp_hvx_rows_limit() ||
                    open_cdsp_prefill_chunk_enabled() || open_cdsp_prefill_hmx_requested()) &&
        x->ne[1]==nr && x->ne[2]==1 && x->ne[3]==1 &&
        ggml_nelements(x)==2048*nr && y->type==GGML_TYPE_F32 && y->ne[0]==w->ne[1] &&
        y->ne[1]==nr && y->ne[2]==1 && y->ne[3]==1 && ggml_nelements(y)==w->ne[1]*nr &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y);
}

static int dense_k_run_impl(const struct ggml_tensor *w, const struct ggml_tensor *x,
                            struct ggml_tensor *y, struct ggml_tensor *next) {
    const void *second=next ? next->src[0]->data : NULL;
    uint32_t first=w->ne[1], rows=first+(next ? next->ne[0] : 0), q6=w->type==GGML_TYPE_Q6_K;
    int nr = (int)ggml_nrows(x);
    if (nr < 1 || nr > open_cdsp_hvx_rows_limit()) return -1;
    uint32_t fmt=q6 && dense_packed ? 9 : q6;
    uint32_t tile=fmt==9 ? 868352 : q6 ? 1130496 : 606208, bytes=rows/512*tile;
    unsigned i=0;
    for (;i<dense_count;i++)
        if (dense_cache[i].data==w->data && dense_cache[i].second==second &&
            dense_cache[i].first_rows==first && dense_cache[i].rows==rows && dense_cache[i].q6==q6) break;
    if (i==dense_count) {
        size_t align=2u<<20, span=(bytes+align-1)&~(align-1), avail=get_mem_available_bytes();
        if (i>=sizeof(dense_cache)/sizeof(*dense_cache) || g_slab_total_bytes+span>g_cache_limit_bytes ||
            (avail && avail<span+(1536ULL<<20))) return -1;
        uint8_t *raw=mmap(NULL,span+align,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (raw==MAP_FAILED) return -1;
        size_t skip=-(uintptr_t)raw & (align-1);
        uint8_t *buf=raw+skip;
        if (skip) munmap(raw,skip);
        munmap(buf+span,align-skip);
        madvise(buf,span,MADV_HUGEPAGE);
        for (unsigned j=0;j<rows/512;j++) {
            const uint8_t *src=j<first/512 ? w->data : second;
            src+=(j<first/512 ? j : j-first/512)*(q6 ? 860160 : 589824);
            if (fmt==9) ocdsp_pack_q6k_53(buf+j*tile,src,2048);
            else if (q6) ocdsp_pack_q6k(buf+j*tile,src,2048);
            else ocdsp_pack_q4k(buf+j*tile,src,2048);
        }
        struct open_cdsp_map_req req={.user_addr=(uintptr_t)buf,.size=span};
        int rc=ioctl(g_fd,OPEN_CDSP_IOC_MAP_WEIGHTS,&req);
        munmap(buf,span);
        if (rc) return -1;
        dense_cache[i].data=w->data;
        dense_cache[i].second=second;
        dense_cache[i].first_rows=first;
        dense_cache[i].handle=req.handle;
        dense_cache[i].rows=rows;
        dense_cache[i].q6=q6;
        g_slab_total_bytes+=span;
        dense_count++;
    }
    struct open_cdsp_graph graph={.count=1};
    graph.nodes[0].u.nn=(struct open_cdsp_nn_op){
        .op=OPEN_CDSP_NN_DENSE_K,.count=2048,.n=rows,
        .aux0=fmt | ((unsigned)(nr-1)<<5),
        .bufs={{.handle=dense_cache[i].handle,.len=bytes},
               {.offset=CDSP_X_OFF,.len=(uint32_t)(8192*nr)},
               {.offset=CDSP_Y_OFF,.len=(uint32_t)(rows*4*nr)}}};
    uint64_t dt0 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena+CDSP_X_OFF,x->data,(size_t)8192*nr);
    uint64_t dt1 = token_stats_enabled() ? token_now_ns() : 0;
    int drc = open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &graph);
    uint64_t dt2 = token_stats_enabled() ? token_now_ns() : 0;
    if (drc || graph.completed!=1) return -1;
    for (int t=0;t<nr;t++) {
        memcpy((char *)y->data+(size_t)t*first*4,
               g_arena+CDSP_Y_OFF+(size_t)t*rows*4,first*4);
        if (next) memcpy((char *)next->data+(size_t)t*(rows-first)*4,
                         g_arena+CDSP_Y_OFF+(size_t)t*rows*4+first*4,(rows-first)*4);
    }
    if (token_stats_enabled()) {
        uint64_t dt3 = token_now_ns();
        stat_calls[ST_DENSE_K]++;
        stat_ioctl_ns[ST_DENSE_K] += dt2 - dt1;
        stat_copy_ns[ST_DENSE_K] += (dt1 - dt0) + (dt3 - dt2);
        stat_cycles[ST_DENSE_K] += graph.total_cycles;
    }
    dense_calls[q6]++;
    dense_cycles[q6]+=graph.total_cycles;
    return 0;
}

static int dense_k_run(const struct ggml_tensor *w, const struct ggml_tensor *x,
                       struct ggml_tensor *y, struct ggml_tensor *next) {
    const int total = (int)ggml_nrows(x);
    if (total < 1) return -1;
    const int step = open_cdsp_hvx_rows_limit();
    if (total <= step) return dense_k_run_impl(w, x, y, next);
    if (!open_cdsp_prefill_chunk_enabled() && !open_cdsp_prefill_hmx_requested()) return -1;
    for (int off = 0; off < total; off += step) {
        const int nr = total - off < step ? total - off : step;
        struct ggml_tensor xc = *x, yc = *y, nc;
        xc.data = (char *)x->data + (size_t)off * x->ne[0] * 4;
        xc.ne[1] = nr;
        yc.data = (char *)y->data + (size_t)off * y->ne[0] * 4;
        yc.ne[1] = nr;
        yc.src[1] = &xc;
        struct ggml_tensor *np = NULL;
        if (next) {
            nc = *next;
            nc.data = (char *)next->data + (size_t)off * next->ne[0] * 4;
            nc.ne[1] = nr;
            nc.src[1] = &xc;
            np = &nc;
        }
        if (dense_k_run_impl(w, &xc, &yc, np) != 0) return -1;
    }
    return 0;
}
#endif

int open_cdsp_dense_group(struct ggml_tensor *const *nodes,int count);
int open_cdsp_dense_group(struct ggml_tensor *const *nodes,int count) {
#ifdef OPEN_CDSP_FEATURE_DENSE_WIDE
    if (count<1 || count>5 || open_cdsp_init() || !dense_wide) return -1;
    return wide_run(nodes,count);
#else
    (void)nodes; (void)count;
    return -1;
#endif
}

uint64_t open_cdsp_profile_count(void);
uint64_t open_cdsp_profile_count(void) {
    uint64_t n=0;
#ifdef OPEN_CDSP_FEATURE_DENSE_K
    n+=dense_calls[0]+dense_calls[1];
#ifdef OPEN_CDSP_FEATURE_DENSE_WIDE
    n+=wide_calls;
#ifdef OPEN_CDSP_FEATURE_HC_FUSED
    n+=hc_calls;
#endif
#endif
#endif
#ifdef OPEN_CDSP_IOC_MOE
    n+=moe_calls;
#endif
    return n;
}

int open_cdsp_dense_pair(struct ggml_tensor *a, struct ggml_tensor *b);
int open_cdsp_dense_pair(struct ggml_tensor *a, struct ggml_tensor *b) {
#ifdef OPEN_CDSP_FEATURE_DENSE_K
    if (open_cdsp_init() || !dense_k_enabled || a->src[1]!=b->src[1] ||
        a->src[0]->type!=b->src[0]->type || a->ne[0]+b->ne[0]>16384 ||
        !dense_k_supported(a->src[0],a->src[1],a) ||
        !dense_k_supported(b->src[0],b->src[1],b)) return -1;
    return dense_k_run(a->src[0],a->src[1],a,b);
#else
    (void)a; (void)b;
    return -1;
#endif
}

#if defined(OPEN_CDSP_FEATURE_HC_FUSED) && defined(OPEN_CDSP_FEATURE_DENSE_WIDE)
static int hc_is_view(const struct ggml_tensor *t) {
    return t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE);
}
static int hc_debug = -1;
static unsigned hc_debug_n;
static void hc_dbg(const char *why, const struct ggml_tensor *t) {
    if (hc_debug < 0) {
        const char *e = getenv("OPEN_CDSP_HC_DEBUG");
        hc_debug = e && e[0] == '1';
    }
    if (hc_debug && hc_debug_n++ < 16)
        fprintf(stderr, "HC_DEBUG skip %s %s\n", why, t && t->name ? t->name : "?");
}
static int hc_is_alias(const struct ggml_tensor *t, const struct ggml_tensor *x) {
    for (int d = 0; t && d < 8; d++) {
        if (t == x) return 1;
        if (t->view_src) t = t->view_src;
        else if (hc_is_view(t) && t->src[0]) t = t->src[0];
        else break;
    }
    return 0;
}
static int hc_weight_ok(const struct ggml_tensor *w, int64_t k, int64_t m) {
    return w && (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K) &&
        w->ne[0] == k && w->ne[1] == m && w->ne[2] == 1 && w->ne[3] == 1 &&
        ggml_is_contiguous(w) && ggml_nelements(w) == k * m;
}
static const void *hc_use_keys[160];
static size_t hc_use_count;
static int hc_use_cached(const void *key) {
    for (size_t i = 0; i < hc_use_count; i++)
        if (hc_use_keys[i] == key) return 1;
    if (hc_use_count < sizeof(hc_use_keys) / sizeof(*hc_use_keys))
        hc_use_keys[hc_use_count++] = key;
    return 0;
}

// Optional real-weight check against a scalar dequantizer. The reference
// quantizes activations to Q8_1 exactly like the NPU kernel.
static float hc_ref_half(const uint8_t *p) {
    _Float16 d;
    memcpy(&d, p, 2);
    return d;
}
static void hc_ref_gemv(const uint8_t *w, int type, int n, int m,
                        const float *x, float *y) {
    int a[8192];
    float scale[256], sum[256];
    for (int j = 0; j < n / 32; j++) {
        float max = 0;
        for (int k = 0; k < 32; k++) max = fmaxf(max, fabsf(x[32 * j + k]));
        float d = max / 127.f;
        int s = 0;
        for (int k = 0; k < 32; k++)
            s += (a[32 * j + k] = lrintf(x[32 * j + k] * (d ? 1.f / d : 0)));
        scale[j] = (float)(_Float16)d;
        sum[j] = (float)(_Float16)(s * d);
    }
    for (int r = 0; r < m; r++) {
        double acc = 0;
        for (int j = 0; j < n / 32; j++) {
            int dot = 0;
            if (type == 12) {
                int t = j % 8;
                const uint8_t *s = w + 4;
                int sc = t < 4 ? s[t] & 63 : (s[t + 4] & 15) | ((s[t - 4] >> 6) << 4);
                int mn = t < 4 ? s[t + 4] & 63 : (s[t + 4] >> 4) | ((s[t] >> 6) << 4);
                for (int i = 0; i < 32; i++)
                    dot += ((w[16 + (t / 2) * 32 + i] >> (4 * (t % 2))) & 15) * a[j * 32 + i];
                acc += dot * sc * scale[j] * hc_ref_half(w) - mn * sum[j] * hc_ref_half(w + 2);
                if (t == 7) w += 144;
            } else {
                for (int k = 0; k < 32; k++) {
                    int t = j % 8, v = w[(t / 4) * 64 + (t % 2) * 32 + k] >> ((t & 2) * 2);
                    int hi = w[128 + (t / 4) * 32 + k] >> (2 * (t % 4));
                    dot += (((v & 15) | ((hi & 3) << 4)) - 32) *
                        (int8_t)w[192 + 2 * t + k / 16] * a[32 * j + k];
                }
                acc += dot * scale[j] * hc_ref_half(w + 208);
                if (j % 8 == 7) w += 210;
            }
        }
        y[r] = acc;
    }
}
static inline float hc_fmul(float a, float b) { volatile float x = a, y = b; return x * y; }
static inline float hc_fadd(float a, float b) { volatile float x = a, y = b; return x + y; }
static inline float hc_fsub(float a, float b) { volatile float x = a, y = b; return x - y; }
static inline float hc_hvx_exp_poly(float x) {
    if (x < -87.f) return 0.f;
    if (x > 88.f) x = 88.f;
    float z = hc_fmul(x, 1.4426950408889634f);
    const float magic = 12582912.0f;
    float vt = hc_fadd(z, magic);
    uint32_t bt, bm;
    memcpy(&bt, &vt, 4); memcpy(&bm, &magic, 4);
    int k = (int)(bt - bm);
    float vk = hc_fsub(vt, magic);
    float r = hc_fsub(hc_fsub(x, hc_fmul(vk, 0.6931457519531250f)),
                      hc_fmul(vk, 1.4286068203094172e-6f));
    float c8 = 1.f / 40320.f, c7 = 1.f / 5040.f, c6 = 1.f / 720.f;
    float c5 = 1.f / 120.f, c4 = 4.16666679e-2f, c3 = 1.666666716e-1f;
    float c2 = 0.5f, c1 = 1.f;
    c7 = fmaf(r, c8, c7); c6 = fmaf(r, c7, c6); c5 = fmaf(r, c6, c5);
    c4 = fmaf(r, c5, c4);
    float p = fmaf(r, c4, c3);
    p = fmaf(r, p, c2); p = fmaf(r, p, c1); p = fmaf(r, p, c1);
    float out;
    uint32_t bp;
    memcpy(&bp, &p, 4);
    bp += (uint32_t)k << 23;
    memcpy(&out, &bp, 4);
    return out;
}
static inline float hc_hvx_rcpf(float d) {
    uint32_t bits;
    memcpy(&bits, &d, 4);
    bits = 0x7EF311C2u - bits;
    float y;
    memcpy(&y, &bits, 4);
    float t = hc_fsub(2.f, hc_fmul(d, y));
    y = hc_fmul(y, t);
    t = hc_fsub(2.f, hc_fmul(d, y));
    return hc_fmul(y, t);
}
static int hc_verify_left = -1;
static void hc_verify_run(const struct ggml_tensor *down,
                          const struct ggml_tensor *inject,
                          float sc, float bi, enum ggml_unary_op uop,
                          const struct ggml_tensor *up) {
    float *di = malloc(260 * sizeof(float));
    float *rank = malloc(256 * sizeof(float));
    float *arank = malloc(256 * sizeof(float));
    float *ref = malloc(8192 * sizeof(float));
    float *aref = malloc(8192 * sizeof(float));
    if (!di || !rank || !arank || !ref || !aref) {
        free(di); free(rank); free(arank); free(ref); free(aref); return;
    }
    int dtype = down->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    int itype = inject->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    int utype = up->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    hc_ref_gemv(down->src[0]->data, dtype, 8192, 256, down->src[1]->data, di);
    hc_ref_gemv(inject->src[0]->data, itype, 8192, 4, inject->src[1]->data, di + 256);
    double rdiff = 0;
    for (int i = 0; i < 256; i++) {
        float v = di[i] * sc + bi;
        rank[i] = uop == GGML_UNARY_OP_SILU ? v / (1.f + expf(-v)) : 1.f / (1.f + expf(-v));
        float va = fmaf(di[i], sc, bi);
        float av = hc_hvx_exp_poly(-va);
        float sg = hc_hvx_rcpf(hc_fadd(1.f, av));
        arank[i] = uop == GGML_UNARY_OP_SILU ? hc_fmul(va, sg) : sg;
        double rd = fabs((double)rank[i] - (double)arank[i]);
        if (rd > rdiff) rdiff = rd;
    }
    int qdiff = 0, dulp = 0, sulp = 0;
    for (int b = 0; b < 8; b++) {
        float maxe = 0, maxa = 0;
        for (int k = 0; k < 32; k++) {
            float ve = fabsf(rank[32*b+k]), va2 = fabsf(arank[32*b+k]);
            if (ve > maxe) maxe = ve;
            if (va2 > maxa) maxa = va2;
        }
        float de = maxe / 127.f, da = maxa / 127.f;
        int ce[32], ca[32], se = 0, sa = 0;
        for (int k = 0; k < 32; k++) {
            ce[k] = lrintf(rank[32*b+k] * (de ? 1.f/de : 0));
            ca[k] = lrintf(arank[32*b+k] * (da ? 1.f/da : 0));
            se += ce[k]; sa += ca[k];
            qdiff += ce[k] != ca[k];
        }
        _Float16 fde = (_Float16)de, fda = (_Float16)da;
        _Float16 fse = (_Float16)(se * de), fsa = (_Float16)(sa * da);
        uint16_t bde, bda, bse, bsa;
        memcpy(&bde, &fde, 2); memcpy(&bda, &fda, 2);
        memcpy(&bse, &fse, 2); memcpy(&bsa, &fsa, 2);
        int dd = abs((int)bde - (int)bda), ds = abs((int)bse - (int)bsa);
        if (dd > dulp) dulp = dd;
        if (ds > sulp) sulp = ds;
    }
    hc_ref_gemv(up->src[0]->data, utype, 256, 8192, rank, ref);
    hc_ref_gemv(up->src[0]->data, utype, 256, 8192, arank, aref);
    const float *got = up->data;
    double err = 0, norm = 0, maxd = 0, aerr = 0;
    for (int i = 0; i < 8192; i++) {
        double d = (double)got[i] - ref[i];
        double ad = (double)got[i] - aref[i];
        err += d * d; norm += (double)ref[i] * ref[i];
        aerr += ad * ad;
        if (fabs(d) > maxd) maxd = fabs(d);
    }
    double ierr = 0, inorm = 0;
    const float *igot = inject->data;
    for (int i = 0; i < 4; i++) {
        double d = (double)igot[i] - di[256 + i];
        ierr += d * d; inorm += (double)di[256 + i] * di[256 + i];
    }
    double up_l2sq = norm > 0 ? err / norm : -1.0;
    double apx_l2sq = norm > 0 ? aerr / norm : -1.0;
    int flip_t = -1, flip_d = 0;
    double flip_gain = 0.0;
    if (up_l2sq > 1e-10 && utype == 12 && norm > 0 && err > 0) {
        int rcodes[256];
        float rd[8], rscale[8], rsum[8];
        for (int b = 0; b < 8; b++) {
            float mx = 0;
            for (int k = 0; k < 32; k++) {
                float v = fabsf(rank[32*b+k]);
                if (v > mx) mx = v;
            }
            float d = mx / 127.f;
            int s = 0;
            for (int k = 0; k < 32; k++) {
                rcodes[32*b+k] = lrintf(rank[32*b+k] * (d ? 1.f/d : 0));
                s += rcodes[32*b+k];
            }
            rd[b] = d;
            rscale[b] = (float)(_Float16)d;
            rsum[b] = (float)(_Float16)(s * d);
        }
        const uint8_t *uw = up->src[0]->data;
        double best_err = err;
        for (int t = 0; t < 256; t++) {
            int b = t / 32, i = t % 32;
            int s_old = 0;
            for (int k = 0; k < 32; k++) s_old += rcodes[32*b+k];
            float d = rd[b];
            for (int sign = -1; sign <= 1; sign += 2) {
                int s_new = s_old + sign;
                float sum_new = (float)(_Float16)(s_new * d);
                double dsum = (double)sum_new - rsum[b];
                double e2 = 0;
                for (int r = 0; r < 8192; r++) {
                    const uint8_t *wr = uw + (size_t)r * 144;
                    const uint8_t *scp = wr + 4;
                    int sc = b < 4 ? scp[b] & 63 : (scp[b+4] & 15) | ((scp[b-4] >> 6) << 4);
                    int mn = b < 4 ? scp[b+4] & 63 : (scp[b+4] >> 4) | ((scp[b] >> 6) << 4);
                    int nib = (wr[16 + (b/2)*32 + i] >> (4 * (b % 2))) & 15;
                    double dw = hc_ref_half(wr), dmin = hc_ref_half(wr + 2);
                    double dy = sign * rscale[b] * sc * dw * nib - mn * dmin * dsum;
                    double dd = (double)got[r] - ref[r] - dy;
                    e2 += dd * dd;
                    if (e2 > best_err) break;
                }
                if (e2 < best_err) {
                    best_err = e2; flip_t = t; flip_d = sign;
                }
            }
        }
        flip_gain = 1.0 - best_err / err;
    }
    fprintf(stderr, "HC_VERIFY %s up_rel_l2sq=%.9g up_rel_l2=%.9g up_max=%.6g "
            "apx_rel_l2sq=%.9g inj_rel_l2sq=%.9g inj_rel_l2=%.9g "
            "qdiff=%d d_ulp=%d s_ulp=%d rank_maxdiff=%.9g "
            "flip_t=%d flip_d=%d flip_gain=%.6g\n",
            up->src[0]->name, up_l2sq, up_l2sq > 0 ? sqrt(up_l2sq) : -1.0, maxd,
            apx_l2sq, inorm > 0 ? ierr / inorm : -1.0,
            inorm > 0 ? sqrt(ierr / inorm) : -1.0,
            qdiff, dulp, sulp, rdiff, flip_t, flip_d, flip_gain);
    free(di); free(rank); free(arank); free(ref); free(aref);
}
#endif

static int hc_super_verify_left = -1;
static void hc_super_verify_run(const struct ggml_tensor *rn,
                                const struct ggml_tensor *down,
                                const struct ggml_tensor *inject,
                                float sc, float bi, enum ggml_unary_op uop,
                                const struct ggml_tensor *up,
                                const struct ggml_tensor *mixed) {
    const float *hin = rn->src[0]->data;
    const float *wn = rn->src[1]->data;
    const float *xn = rn->data;
    int ng = rn->op_params[1];
    int ne0 = 8192 / ng;
    int nm = (int)mixed->ne[0];
    int nadd = 8192 / nm;
    float eps, mix_scale;
    memcpy(&eps, rn->op_params, 4);
    memcpy(&mix_scale, (const char *)mixed->op_params + 4, 4);
    float *xref = malloc(8192 * sizeof(float));
    float *di = malloc(260 * sizeof(float));
    float *rank = malloc(256 * sizeof(float));
    float *refup = malloc(8192 * sizeof(float));
    float *mref = malloc((size_t)nm * sizeof(float));
    if (!xref || !di || !rank || !refup || !mref) {
        free(xref); free(di); free(rank); free(refup); free(mref);
        return;
    }
    double xerr = 0, xnorm = 0, rankerr = 0, ranknorm = 0;
    for (int g = 0; g < ng; g++) {
        double sum = 0;
        for (int j = 0; j < ne0; j++) {
            float v = hin[g * ne0 + j];
            sum += (double)(v * v);
        }
        float d = (float)(sum / ne0) + eps;
        float scale = 1.0f / sqrtf(d);
        for (int j = 0; j < ne0; j++) {
            int idx = g * ne0 + j;
            xref[idx] = (scale * wn[idx]) * hin[idx];
            double dx = (double)xn[idx] - xref[idx];
            xerr += dx * dx;
            xnorm += (double)xref[idx] * xref[idx];
        }
    }
    int dtype = down->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    int itype = inject->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    int utype = up->src[0]->type == GGML_TYPE_Q6_K ? 14 : 12;
    hc_ref_gemv(down->src[0]->data, dtype, 8192, 256, xn, di);
    hc_ref_gemv(inject->src[0]->data, itype, 8192, 4, xn, di + 256);
    for (int i = 0; i < 256; i++) {
        float v = di[i] * sc + bi;
        rank[i] = uop == GGML_UNARY_OP_SILU ? v / (1.f + expf(-v)) : 1.f / (1.f + expf(-v));
        double dr = (double)hc_super_rank[i] - rank[i];
        rankerr += dr * dr;
        ranknorm += (double)rank[i] * rank[i];
    }
    hc_ref_gemv(up->src[0]->data, utype, 256, 8192, hc_super_rank, refup);
    for (int j = 0; j < nm; j++) {
        double acc = 0;
        for (int r = 0; r < nadd; r++) {
            double g = refup[r * nm + j];
            double u = xn[r * nm + j];
            acc += u / (1.0 + exp(-g));
        }
        mref[j] = (float)(mix_scale * acc);
    }
    const float *got = mixed->data;
    double err = 0, norm = 0, maxd = 0;
    for (int j = 0; j < nm; j++) {
        double d = (double)got[j] - mref[j];
        err += d * d;
        norm += (double)mref[j] * mref[j];
        if (fabs(d) > maxd) maxd = fabs(d);
    }
    double ierr = 0, inorm = 0;
    const float *igot = inject->data;
    for (int i = 0; i < 4; i++) {
        double d = (double)igot[i] - di[256 + i];
        ierr += d * d;
        inorm += (double)di[256 + i] * di[256 + i];
    }
    double l2sq = norm > 0 ? err / norm : -1.0;
    double xl2 = xnorm > 0 ? xerr / xnorm : -1.0;
    double rl2 = ranknorm > 0 ? rankerr / ranknorm : -1.0;
    fprintf(stderr, "HC_SUPER_VERIFY %s mix_rel_l2sq=%.9g mix_rel_l2=%.9g mix_max=%.6g "
            "inj_rel_l2sq=%.9g inj_rel_l2=%.9g x_rel_l2=%.9g rank_rel_l2=%.9g\n",
            up->src[0]->name, l2sq, l2sq > 0 ? sqrt(l2sq) : -1.0, maxd,
            inorm > 0 ? ierr / inorm : -1.0,
            inorm > 0 ? sqrt(ierr / inorm) : -1.0,
            xl2 > 0 ? sqrt(xl2) : -1.0,
            rl2 > 0 ? sqrt(rl2) : -1.0);
    free(xref); free(di); free(rank); free(refup); free(mref);
}

int open_cdsp_hc_super_try(const struct ggml_cgraph *cgraph, int i, int *last);
int open_cdsp_hc_super_try(const struct ggml_cgraph *cgraph, int i, int *last) {
#if defined(OPEN_CDSP_FEATURE_HC_FUSED) && defined(OPEN_CDSP_FEATURE_DENSE_WIDE)
    static int super_env = -1;
    if (super_env < 0) {
        const char *e = getenv("OPEN_CDSP_HC_SUPER");
        super_env = e && e[0] == '1';
        const char *hv = getenv("OPEN_CDSP_HC_SUPER_VERIFY");
        hc_super_verify_left = hv && hv[0] && hv[0] != '0' ?
            (atoi(hv) > 0 ? atoi(hv) : 1) : 0;
        hc_super_dump = hc_super_verify_left > 0;
    }
    if (!super_env || !cgraph || !last || i < 0 || i >= cgraph->n_nodes) return 0;
    if (!hc_fused_enabled) {
        if (open_cdsp_init() != 0) return 0;
        if (!hc_fused_enabled) return 0;
    }
    const int N = cgraph->n_nodes;
    struct ggml_tensor *rn = cgraph->nodes[i];
    const int nr = rn ? (int)ggml_nrows(rn) : 0;
    if (!rn || rn->op != GGML_OP_FUSED_RMS_NORM || rn->type != GGML_TYPE_F32 ||
        !open_cdsp_prefill_rows_ok(nr) || rn->ne[1] != nr || rn->ne[2] != 1 || rn->ne[3] != 1 ||
        !ggml_is_contiguous(rn) ||
        rn->ne[0] != 8192 || ggml_nelements(rn) != 8192*nr ||
        !rn->src[0] || !rn->src[1]) { hc_dbg("super-rn", rn); return 0; }
    const struct ggml_tensor *hin = rn->src[0];
    const struct ggml_tensor *wn = rn->src[1];
    if (hin->type != GGML_TYPE_F32 || hin->ne[0] != 8192 ||
        ggml_nrows(hin) != nr || hin->ne[1] != nr || hin->ne[2] != 1 || hin->ne[3] != 1 ||
        ggml_nelements(hin) != 8192*nr || !ggml_is_contiguous(hin) ||
        wn->type != GGML_TYPE_F32 || wn->ne[0] != 8192 ||
        ggml_nrows(wn) != 1 || ggml_nelements(wn) != 8192 ||
        !ggml_is_contiguous(wn)) { hc_dbg("super-in", rn); return 0; }
    int ng = rn->op_params[1];
    float eps;
    memcpy(&eps, rn->op_params, 4);
    if (ng != 4 || !(eps > 0.0f)) { hc_dbg("super-groups", rn); return 0; }
    int j = i + 1;
    while (j < N && hc_is_view(cgraph->nodes[j])) j++;
    if (j >= N) { hc_dbg("super-down-end", rn); return 0; }
    struct ggml_tensor *down = cgraph->nodes[j];
    if (!down || down->op != GGML_OP_MUL_MAT || !down->src[0] || !down->src[1] ||
        down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
        ggml_nrows(down) != nr || down->ne[1] != nr || down->ne[2] != 1 || down->ne[3] != 1 ||
        down->ne[0] != 256 || ggml_nelements(down) != 256*nr ||
        down->src[1] != rn ||
        !hc_weight_ok(down->src[0], 8192, 256)) { hc_dbg("super-down", down); return 0; }
    const struct ggml_tensor *x = down->src[1];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 8192 ||
        ggml_nelements(x) != 8192*nr || !ggml_is_contiguous(x)) { hc_dbg("super-x", down); return 0; }
    j++;
    while (j < N && hc_is_view(cgraph->nodes[j])) j++;
    if (j >= N) { hc_dbg("super-inj-end", down); return 0; }
    struct ggml_tensor *inject = cgraph->nodes[j];
    if (!inject || inject->op != GGML_OP_MUL_MAT || !inject->src[0] ||
        inject->src[1] != x || inject->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(inject) || ggml_nrows(inject) != nr ||
        inject->ne[1] != nr || inject->ne[2] != 1 || inject->ne[3] != 1 ||
        inject->ne[0] != 4 || ggml_nelements(inject) != 4*nr ||
        inject->src[0]->type != down->src[0]->type ||
        !hc_weight_ok(inject->src[0], 8192, 4)) { hc_dbg("super-inject", inject); return 0; }
    int j2 = j + 1;
    while (j2 < N && hc_is_view(cgraph->nodes[j2])) j2++;
    if (j2 >= N) { hc_dbg("super-scale-end", down); return 0; }
    struct ggml_tensor *scale = cgraph->nodes[j2];
    if (!scale || scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(scale) || ggml_nrows(scale) != nr ||
        scale->ne[1] != nr || scale->ne[2] != 1 || scale->ne[3] != 1 ||
        scale->ne[0] != 256 || ggml_nelements(scale) != 256*nr || !scale->src[0] ||
        !hc_is_alias(scale->src[0], down)) { hc_dbg("super-scale", scale); return 0; }
    int j3 = j2 + 1;
    while (j3 < N && hc_is_view(cgraph->nodes[j3])) j3++;
    if (j3 >= N) { hc_dbg("super-unary-end", down); return 0; }
    struct ggml_tensor *unary = cgraph->nodes[j3];
    if (!unary || unary->op != GGML_OP_UNARY || unary->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(unary) || ggml_nrows(unary) != nr ||
        unary->ne[1] != nr || unary->ne[2] != 1 || unary->ne[3] != 1 ||
        unary->ne[0] != 256 || ggml_nelements(unary) != 256*nr || !unary->src[0] ||
        !hc_is_alias(unary->src[0], scale)) { hc_dbg("super-unary", unary); return 0; }
    int uop = unary->op_params[0];
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) { hc_dbg("super-uop", unary); return 0; }
    int j4 = j3 + 1;
    while (j4 < N && hc_is_view(cgraph->nodes[j4])) j4++;
    if (j4 >= N) { hc_dbg("super-up-end", down); return 0; }
    struct ggml_tensor *up = cgraph->nodes[j4];
    if (!up || up->op != GGML_OP_MUL_MAT || !up->src[0] || !up->src[1] ||
        up->type != GGML_TYPE_F32 || !ggml_is_contiguous(up) ||
        ggml_nrows(up) != nr || up->ne[1] != nr || up->ne[2] != 1 || up->ne[3] != 1 ||
        up->ne[0] != 8192 || ggml_nelements(up) != 8192*nr ||
        up->src[1]->type != GGML_TYPE_F32 || up->src[1]->ne[0] != 256 ||
        ggml_nrows(up->src[1]) != nr || ggml_nelements(up->src[1]) != 256*nr ||
        !ggml_is_contiguous(up->src[1]) ||
        !hc_is_alias(up->src[1], unary) ||
        !hc_weight_ok(up->src[0], 256, 8192)) { hc_dbg("super-up", up); return 0; }
    int p = j4 + 1;
    while (p < N && hc_is_view(cgraph->nodes[p])) p++;
    if (p >= N) { hc_dbg("super-mix-end", up); return 0; }
    struct ggml_tensor *mixed = cgraph->nodes[p];
    if (!mixed || mixed->op != GGML_OP_MULTI_ADD_UNARY ||
        mixed->type != GGML_TYPE_F32 || !ggml_is_contiguous(mixed) ||
        ggml_nrows(mixed) != nr || mixed->ne[1] != nr || mixed->ne[2] != 1 || mixed->ne[3] != 1 ||
        mixed->ne[0] != 2048 || ggml_nelements(mixed) != 2048*nr ||
        !mixed->src[0] || !hc_is_alias(mixed->src[0], up) ||
        !mixed->src[1] || !hc_is_alias(mixed->src[1], rn) ||
        mixed->op_params[0] != GGML_UNARY_OP_SIGMOID) {
        hc_dbg("super-mix", mixed); return 0;
    }
    if (mixed->data == hin->data || mixed->data == inject->data ||
        mixed->data == rn->data || inject->data == hin->data) {
        hc_dbg("super-inplace", mixed); return 0;
    }
    if (!hc_use_cached(up->src[0]->data)) {
        for (int q = 0; q < N; q++) {
            if (q >= i && q <= p) continue;
            const struct ggml_tensor *t = cgraph->nodes[q];
            if (!t) continue;
            for (size_t s = 0; s < sizeof(t->src) / sizeof(t->src[0]); s++) {
                const struct ggml_tensor *st = t->src[s];
                if (hc_is_alias(st, rn) || hc_is_alias(st, down) ||
                    hc_is_alias(st, scale) || hc_is_alias(st, unary) ||
                    hc_is_alias(st, up)) {
                    hc_dbg("super-consumer", t);
                    return 0;
                }
            }
        }
    }
    float sc, bi;
    memcpy(&sc, (const float *)scale->op_params, 4);
    memcpy(&bi, (const float *)scale->op_params + 1, 4);
    if (hc_run_super(rn, down, inject, sc, bi, (enum ggml_unary_op)uop, up, mixed) != 0) {
        hc_dbg("super-run", rn); return 0;
    }
    if (hc_super_verify_left > 0 && nr == 1) {
        hc_super_verify_left--;
        hc_super_verify_run(rn, down, inject, sc, bi, (enum ggml_unary_op)uop, up, mixed);
    }
    *last = p;
    return 1;
#else
    (void)cgraph; (void)i; (void)last;
    return 0;
#endif
}

int open_cdsp_hc_try(const struct ggml_cgraph *cgraph, int i, int *last);
int open_cdsp_hc_try(const struct ggml_cgraph *cgraph, int i, int *last) {
#if defined(OPEN_CDSP_FEATURE_HC_FUSED) && defined(OPEN_CDSP_FEATURE_DENSE_WIDE)
    if (!cgraph || !last || i < 0 || i >= cgraph->n_nodes) return 0;
    if (!hc_fused_enabled) {
        if (open_cdsp_init() != 0) return 0;
        if (!hc_fused_enabled) { hc_dbg("disabled", cgraph->nodes[i]); return 0; }
    }
    const int N = cgraph->n_nodes;
    struct ggml_tensor *down = cgraph->nodes[i];
    const int nr = down ? (int)ggml_nrows(down) : 0;
    if (!down || down->op != GGML_OP_MUL_MAT || !down->src[0] || !down->src[1] ||
        down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
        !open_cdsp_prefill_rows_ok(nr) || down->ne[1] != nr || down->ne[2] != 1 || down->ne[3] != 1 ||
        down->ne[0] != 256 || ggml_nelements(down) != 256*nr ||
        !hc_weight_ok(down->src[0], 8192, 256)) { hc_dbg("down", down); return 0; }
    const struct ggml_tensor *x = down->src[1];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 8192 ||
        ggml_nelements(x) != 8192*nr || !ggml_is_contiguous(x)) { hc_dbg("x", down); return 0; }
    int j = i + 1;
    while (j < N && hc_is_view(cgraph->nodes[j])) j++;
    if (j >= N) { hc_dbg("j-end", down); return 0; }
    struct ggml_tensor *inject = cgraph->nodes[j];
    if (!inject || inject->op != GGML_OP_MUL_MAT || !inject->src[0] ||
        inject->src[1] != x || inject->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(inject) || ggml_nrows(inject) != nr ||
        inject->ne[1] != nr || inject->ne[2] != 1 || inject->ne[3] != 1 ||
        inject->ne[0] != 4 || ggml_nelements(inject) != 4*nr ||
        inject->src[0]->type != down->src[0]->type ||
        !hc_weight_ok(inject->src[0], 8192, 4)) { hc_dbg("inject", inject); return 0; }
    int k = j + 1;
    while (k < N && hc_is_view(cgraph->nodes[k])) k++;
    if (k >= N) { hc_dbg("k-end", down); return 0; }
    struct ggml_tensor *scale = cgraph->nodes[k];
    if (!scale || scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(scale) || ggml_nrows(scale) != nr ||
        scale->ne[1] != nr || scale->ne[2] != 1 || scale->ne[3] != 1 ||
        scale->ne[0] != 256 || ggml_nelements(scale) != 256*nr || !scale->src[0] ||
        !hc_is_alias(scale->src[0], down)) { hc_dbg("scale", scale); return 0; }
    int m = k + 1;
    while (m < N && hc_is_view(cgraph->nodes[m])) m++;
    if (m >= N) { hc_dbg("m-end", down); return 0; }
    struct ggml_tensor *unary = cgraph->nodes[m];
    if (!unary || unary->op != GGML_OP_UNARY || unary->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(unary) || ggml_nrows(unary) != nr ||
        unary->ne[1] != nr || unary->ne[2] != 1 || unary->ne[3] != 1 ||
        unary->ne[0] != 256 || ggml_nelements(unary) != 256*nr || !unary->src[0] ||
        !hc_is_alias(unary->src[0], scale)) { hc_dbg("unary", unary); return 0; }
    int uop = unary->op_params[0];
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) { hc_dbg("uop", unary); return 0; }
    int n = m + 1;
    while (n < N && hc_is_view(cgraph->nodes[n])) n++;
    if (n >= N) { hc_dbg("n-end", down); return 0; }
    struct ggml_tensor *up = cgraph->nodes[n];
    if (!up || up->op != GGML_OP_MUL_MAT || !up->src[0] || !up->src[1] ||
        up->type != GGML_TYPE_F32 || !ggml_is_contiguous(up) ||
        ggml_nrows(up) != nr || up->ne[1] != nr || up->ne[2] != 1 || up->ne[3] != 1 ||
        up->ne[0] != 8192 || ggml_nelements(up) != 8192*nr ||
        up->src[1]->type != GGML_TYPE_F32 || up->src[1]->ne[0] != 256 ||
        ggml_nrows(up->src[1]) != nr || ggml_nelements(up->src[1]) != 256*nr ||
        !ggml_is_contiguous(up->src[1]) ||
        !hc_is_alias(up->src[1], unary) ||
        !hc_weight_ok(up->src[0], 256, 8192)) { hc_dbg("up", up); return 0; }
    if (up->data == x->data || inject->data == x->data) { hc_dbg("inplace", up); return 0; }
    if (!hc_use_cached(up->src[0]->data)) {
        for (int q = 0; q < N; q++) {
            if (q >= i && q <= n) continue;
            const struct ggml_tensor *t = cgraph->nodes[q];
            if (!t) continue;
            for (size_t s = 0; s < sizeof(t->src) / sizeof(t->src[0]); s++) {
                const struct ggml_tensor *st = t->src[s];
                if (hc_is_alias(st, down) || hc_is_alias(st, scale) ||
                    hc_is_alias(st, unary)) {
                    hc_dbg("consumer", t);
                    return 0;
                }
            }
        }
    }
    float sc, bi;
    memcpy(&sc, (const float *)scale->op_params, 4);
    memcpy(&bi, (const float *)scale->op_params + 1, 4);
    if (hc_run(down, inject, sc, bi, (enum ggml_unary_op)uop, up) != 0) return 0;
    if (hc_verify_left < 0) {
        const char *hv = getenv("OPEN_CDSP_HC_VERIFY");
        hc_verify_left = hv && hv[0] && hv[0] != '0' ? (atoi(hv) > 0 ? atoi(hv) : 1) : 0;
    }
    if (hc_verify_left > 0 && nr == 1) {
        hc_verify_left--;
        hc_verify_run(down, inject, sc, bi, (enum ggml_unary_op)uop, up);
    }
    *last = n;
    return 1;
#else
    (void)cgraph; (void)i; (void)last;
    return 0;
#endif
}

void open_cdsp_graph_report(uint64_t idx);
void open_cdsp_graph_report(uint64_t idx) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("OPEN_CDSP_GRAPH_STATS");
        enabled = e && e[0] == '1' && token_stats_enabled();
    }
    if (!enabled) return;
    static uint64_t pc[ST_COUNT], pp[ST_COUNT], pcyc[ST_COUNT];
    static uint64_t pio[ST_COUNT], pcopy[ST_COUNT], pbuild[ST_COUNT];
    static uint64_t gpc[3], gpp[3], gpcyc[3], gpbytes[3], gpio[3], gpcopy[3], gpb[3];
    static uint64_t phcb;
    fprintf(stderr, "CDSP_GRAPH_STATS idx=%llu "
        "wide_calls=%llu wide_proj=%llu wide_cyc=%llu wide_io_ns=%llu wide_copy_ns=%llu wide_build_ns=%llu "
        "hc_calls=%llu hc_proj=%llu hc_cyc=%llu hc_io_ns=%llu hc_copy_ns=%llu hc_bytes=%llu "
        "moe_calls=%llu moe_cyc=%llu moe_io_ns=%llu moe_copy_ns=%llu "
        "layer_cyc=%llu layer_bytes=%llu lm_cyc=%llu lm_bytes=%llu outhc_cyc=%llu outhc_bytes=%llu\n",
        (unsigned long long)idx,
        (unsigned long long)(stat_calls[ST_WIDE]-pc[ST_WIDE]),
        (unsigned long long)(stat_projections[ST_WIDE]-pp[ST_WIDE]),
        (unsigned long long)(stat_cycles[ST_WIDE]-pcyc[ST_WIDE]),
        (unsigned long long)(stat_ioctl_ns[ST_WIDE]-pio[ST_WIDE]),
        (unsigned long long)(stat_copy_ns[ST_WIDE]-pcopy[ST_WIDE]),
        (unsigned long long)(stat_build_ns[ST_WIDE]-pbuild[ST_WIDE]),
        (unsigned long long)(stat_calls[ST_HC]-pc[ST_HC]),
        (unsigned long long)(stat_projections[ST_HC]-pp[ST_HC]),
        (unsigned long long)(stat_cycles[ST_HC]-pcyc[ST_HC]),
        (unsigned long long)(stat_ioctl_ns[ST_HC]-pio[ST_HC]),
        (unsigned long long)(stat_copy_ns[ST_HC]-pcopy[ST_HC]),
        (unsigned long long)(hc_bytes-phcb),
        (unsigned long long)(stat_calls[ST_MOE]-pc[ST_MOE]),
        (unsigned long long)(stat_cycles[ST_MOE]-pcyc[ST_MOE]),
        (unsigned long long)(stat_ioctl_ns[ST_MOE]-pio[ST_MOE]),
        (unsigned long long)(stat_copy_ns[ST_MOE]-pcopy[ST_MOE]),
        (unsigned long long)(wg_cycles[0]-gpcyc[0]),
        (unsigned long long)(wg_bytes[0]-gpbytes[0]),
        (unsigned long long)(wg_cycles[1]-gpcyc[1]),
        (unsigned long long)(wg_bytes[1]-gpbytes[1]),
        (unsigned long long)(wg_cycles[2]-gpcyc[2]),
        (unsigned long long)(wg_bytes[2]-gpbytes[2]));
    {
        const char *de = getenv("OPEN_CDSP_HMX_DBG");
        if (de && de[0] == '1' && g_arena) {
            static uint64_t pd[20];
            volatile uint64_t *d = (volatile uint64_t *)(g_arena + 0xF00000);
            for (int i = 0; i < 4; i++)
                asm volatile("dc civac, %0" :: "r"((char *)(d) + i * 64) : "memory");
            asm volatile("dsb sy" ::: "memory");
            uint64_t v[32];
            for (int i = 0; i < 32; i++) v[i] = d[i];
            fprintf(stderr, "HP_DBG graph=%llu act=%llu unp=%llu proj=%llu nproj=%llu | hc_act=%llu di=%llu rankact=%llu rankpack=%llu up=%llu up_unp=%llu up_loop=%llu q6unp=%llu q4unp=%llu up_hmx=%llu up_mix=%llu up_dma=%llu\n",
                (unsigned long long)idx,
                (unsigned long long)(v[8]-pd[8]),
                (unsigned long long)(v[1]-pd[1]),
                (unsigned long long)(v[2]-pd[2]),
                (unsigned long long)(v[3]-pd[3]),
                (unsigned long long)(v[10]-pd[10]),
                (unsigned long long)(v[11]-pd[11]),
                (unsigned long long)(v[12]-pd[12]),
                (unsigned long long)(v[13]-pd[13]),
                (unsigned long long)(v[14]-pd[14]),
                (unsigned long long)(v[16]-pd[16]),
                (unsigned long long)(v[17]-pd[17]),
                (unsigned long long)(v[21]-pd[21]),
                (unsigned long long)(v[22]-pd[22]),
                (unsigned long long)(v[18]-pd[18]),
                (unsigned long long)(v[19]-pd[19]),
                (unsigned long long)(v[20]-pd[20]));
            for (int i = 0; i < 32; i++) pd[i] = v[i];
        }
    }
    for (int i = 0; i < ST_COUNT; i++) {
        pc[i] = stat_calls[i]; pp[i] = stat_projections[i]; pcyc[i] = stat_cycles[i];
        pio[i] = stat_ioctl_ns[i]; pcopy[i] = stat_copy_ns[i]; pbuild[i] = stat_build_ns[i];
    }
    for (int g = 0; g < 3; g++) {
        gpc[g] = wg_calls[g]; gpp[g] = wg_projections[g]; gpcyc[g] = wg_cycles[g];
        gpbytes[g] = wg_bytes[g]; gpio[g] = wg_ioctl_ns[g]; gpcopy[g] = wg_copy_ns[g];
        gpb[g] = wg_build_ns[g];
    }
    phcb = hc_bytes;
    (void)gpc; (void)gpp; (void)gpio; (void)gpcopy; (void)gpb;
}

void open_cdsp_prefill_verify_report(void);
static void open_cdsp_atexit(void) {
    open_cdsp_prefill_verify_report();
    print_host_stats();
    if (n2v_dense_calls)
        fprintf(stderr, "N2_VERIFY DENSE calls=%llu max_rows=%d rel_l2=%.9g max_abs=%.9g\n",
                (unsigned long long)n2v_dense_calls, n2v_max_rows,
                n2v_dense_norm > 0 ? sqrt(n2v_dense_err / n2v_dense_norm) : 0.0,
                n2v_dense_max);
    if (n2v_hc_calls)
        fprintf(stderr, "N2_VERIFY HC calls=%llu super=%llu rel_l2=%.9g max_abs=%.9g\n",
                (unsigned long long)n2v_hc_calls,
                (unsigned long long)n2v_hc_super_calls,
                n2v_hc_norm > 0 ? sqrt(n2v_hc_err / n2v_hc_norm) : 0.0,
                n2v_hc_max);
    if (n2v_moe_calls)
        fprintf(stderr, "N2_VERIFY MOE calls=%llu rel_l2=%.9g max_abs=%.9g\n",
                (unsigned long long)n2v_moe_calls,
                n2v_moe_norm > 0 ? sqrt(n2v_moe_err / n2v_moe_norm) : 0.0,
                n2v_moe_max);
    {
        const char *de = getenv("OPEN_CDSP_HMX_DBG");
        if (de && de[0] == '1' && g_arena) {
            volatile uint64_t *d = (volatile uint64_t *)(g_arena + 0xF10000);
            for (int i = 0; i < 4; i++)
                asm volatile("dc civac, %0" :: "r"((char *)(d) + i * 64) : "memory");
            asm volatile("dsb sy" ::: "memory");
            uint64_t v[32];
            for (int i = 0; i < 32; i++) v[i] = d[i];
            double f = 1000.0 / 1305.6e6;
            fprintf(stderr, "MH_DBG calls=%llu schunks=%llu hmxchunks=%llu fb=%llu | "
                "route=%.1f shared=%.1f [wdma=%.1f indma=%.1f p2048=%.1f p512=%.1f swig=%.1f scat=%.1f proj=%.1f] "
                "routed=%.1f [wdma=%.1f gather=%.1f p2048=%.1f p512=%.1f swig=%.1f scat=%.1f proj=%.1f] "
                "unpack=%.1f(q40=%.1f q4k=%.1f) hmx=%.1f outdma=%.1f fb=%.1f rkern=%.1f rtop=%.1f rded=%.1f\n",
                (unsigned long long)v[20], (unsigned long long)v[22],
                (unsigned long long)v[17], (unsigned long long)v[19],
                v[16]*f, v[0]*f, v[1]*f, v[2]*f, v[3]*f, v[5]*f, v[4]*f, v[6]*f, v[24]*f,
                v[13]*f, v[7]*f, v[8]*f, v[9]*f, v[11]*f, v[10]*f, v[12]*f, v[25]*f,
                v[14]*f, v[27]*f, v[28]*f, v[15]*f, v[18]*f, v[26]*f, v[29]*f, v[30]*f, v[31]*f);
        }
    }
    if (pv_moe_calls)
        fprintf(stderr, "PREFILL_VERIFY MOE calls=%llu tokens=%llu elems=%llu "
                "rel_l2=%.9g max_abs=%.9g top1=%llu/%llu\n",
                (unsigned long long)pv_moe_calls,
                (unsigned long long)pv_moe_tokens,
                (unsigned long long)(pv_moe_tokens * 2048ull),
                pv_moe_norm > 0 ? sqrt(pv_moe_err / pv_moe_norm) : 0.0,
                pv_moe_max,
                (unsigned long long)pv_moe_top1_ok,
                (unsigned long long)pv_moe_top1_total);
#ifdef OPEN_CDSP_FEATURE_DENSE_WIDE
#ifdef OPEN_CDSP_FEATURE_HC_FUSED
    if (hc_calls) fprintf(stderr,"HC_FUSED calls=%llu projections=%llu cycles=%llu mappings=%zu super=%llu\n",
        (unsigned long long)hc_calls,(unsigned long long)hc_projections,
        (unsigned long long)hc_cycles,hc_count,(unsigned long long)hc_super_calls);
#endif
    if (dense_wide) fprintf(stderr,"DENSE_WIDE calls=%llu projections=%llu cycles=%llu mappings=%zu\n",
        (unsigned long long)wide_calls,(unsigned long long)wide_projections,
        (unsigned long long)wide_cycles,wide_count);
    if (wide_q40_calls) fprintf(stderr,"DENSE_Q40 calls=%llu projections=%llu cycles=%llu bytes=%llu\n",
        (unsigned long long)wide_q40_calls,(unsigned long long)wide_q40_projections,
        (unsigned long long)wide_q40_cycles,(unsigned long long)wide_q40_bytes);
    if (dense_wide && token_stats_enabled()) wide_print_groups();
#endif
#ifdef OPEN_CDSP_FEATURE_DENSE_K
    if (dense_k_enabled)
        for (int i=0;i<2;i++)
            fprintf(stderr,"DENSE_K Q%d calls=%llu cycles=%llu\n", i?6:4, dense_calls[i], dense_cycles[i]);
#endif
#ifdef OPEN_CDSP_IOC_MOE
    if (moe_fd >= 0) close(moe_fd);
    if (moe_calls) fprintf(stderr,"CDSP MoE layers=%llu cycles/layer=%llu\n",moe_calls,moe_cycles/moe_calls);
    if (moe_uniq_calls) fprintf(stderr,"CDSP_MOE_UNIQ calls=%llu avg_unique=%.3f\n",
        moe_uniq_calls, (double)moe_uniq_sum/(double)moe_uniq_calls);
#endif
#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
    if (direct_requested && profile_hmx)
        fprintf(stderr, "Q4_0 tiles=%d swiglu=%d setup_ms=%.2f input_ms=%.2f graph_ms=%.2f\n",
                direct_tiles, direct_swiglu, direct_map_ns/1e6, direct_pack_ns/1e6, direct_graph_ns/1e6);
    if (direct_enabled || direct_requested)
        fprintf(stderr, "Q4_0 direct completed=%llu requested=%llu\n", direct_routes, direct_requested);
#endif
    if (q40_routes)
        fprintf(stderr, "Q4_0 MoE routes admitted=%llu requested=%llu\n", q40_admitted, q40_routes);
    if (g_hmx_decode)
        fprintf(stderr, "HMX_DECODE dense=%llu queued=%llu\n",
                (unsigned long long)decode_dense, (unsigned long long)decode_queued);
    if (decode_codecode)
        fprintf(stderr, "CODECODE calls=%llu split_pct=%d q4i8=%llu\n",
                (unsigned long long)decode_codecode, g_split_pct, (unsigned long long)decode_q4i8);
    else if (decode_q4i8)
        fprintf(stderr, "Q4_INT8 calls=%llu\n", (unsigned long long)decode_q4i8);
    if (g_num_rejects) {
        for (int i = 0; i < g_num_rejects; i++) {
            const struct reject_stat *r = &g_rejects[i];
            fprintf(stderr, "CDSP_REJECT_SUM %s type=%s m=%u k=%u xt=%s n=%llu why=%s\n",
                    r->where, ggml_type_name(r->wt), r->m, r->k,
                    ggml_type_name(r->xt), (unsigned long long)r->n, r->why);
        }
    }
    if (hmx_calls)
        fprintf(stderr, "HMX_TOTAL calls=%llu pack_ms=%.3f compute_ms=%.3f unpack_ms=%.3f\n",
                (unsigned long long)hmx_calls, hmx_pack_ns / 1e6, hmx_compute_ns / 1e6, hmx_unpack_ns / 1e6);
    if (q4i8_prof_calls)
        fprintf(stderr, "Q4I8_PROF calls=%llu pack_ms=%.2f ioctl_ms=%.2f unpack_ms=%.2f bias_ms=%.2f dsp_ms=%.2f (avg_us: pack=%.1f ioctl=%.1f dsp=%.1f host_drv=%.1f unpack=%.1f bias=%.1f)\n",
                (unsigned long long)q4i8_prof_calls,
                q4i8_pack_ns / 1e6, q4i8_ioctl_ns / 1e6, q4i8_unpack_ns / 1e6, q4i8_bias_ns / 1e6,
                q4i8_dsp_cyc / 1.0752e6,
                (q4i8_pack_ns / 1e3) / q4i8_prof_calls,
                (q4i8_ioctl_ns / 1e3) / q4i8_prof_calls,
                (q4i8_dsp_cyc / 1075.2) / q4i8_prof_calls,
                ((q4i8_ioctl_ns / 1e3) - (q4i8_dsp_cyc / 1075.2)) / q4i8_prof_calls,
                (q4i8_unpack_ns / 1e3) / q4i8_prof_calls,
                (q4i8_bias_ns / 1e3) / q4i8_prof_calls);
#ifdef OPEN_CDSP_IOC_MATMUL
    for (unsigned i = 0; i < shape_count; ++i) {
        const struct shape_stat *s = &shapes[i];
        fprintf(stderr, "CDSP_SHAPE type=%u format=%u m=%u k=%u n=%u calls=%llu cycles=%llu ioctl_us=%llu bytes=%llu\n",
                s->type, s->format, s->m, s->k, s->n, (unsigned long long)s->calls,
                (unsigned long long)s->cycles, (unsigned long long)(s->elapsed_ns / 1000),
                (unsigned long long)s->bytes);
    }
#endif
    if (g_stat_queues) fprintf(stderr, "open-cdsp: %llu grouped submissions\n", g_stat_queues);
#ifdef OPEN_CDSP_IOC_NN_GRAPH
    if (g_stat_nn_graphs) fprintf(stderr, "open-cdsp: %llu NN_GRAPH fused MoE submissions\n", g_stat_nn_graphs);
#endif
    if (g_stat_calls > 0) {
        fprintf(stderr, "open-cdsp: summary: %llu calls (%llu prefill batch4), %.2f GB read, %.1f ms (avg %.2f GB/s)\n",
                (unsigned long long)g_stat_calls,
                (unsigned long long)g_stat_prefill_calls,
                (double)g_stat_bytes / 1e9,
                g_stat_ms,
                g_stat_ms > 0.0 ? ((double)g_stat_bytes / 1e6) / g_stat_ms : 0.0);
    }
    for (int i = 0; i < g_num_wgts; i++) {
        free(g_wgts[i].w_bias);
    }
    if (g_fd >= 0) {
        /* Slew Q6 PLL back down to safe 960 MHz before dropping NSP TURBO_L1 voltage rail! */
        if (g_mb && g_inited == 1) {
            send_cmd(CMD_SET_Q6_PLL, 0x32, 0, 0, NULL, NULL);
        }
        struct open_cdsp_bw_req bw = { 0, 0 };
        ioctl(g_fd, OPEN_CDSP_IOC_SET_BW, &bw);
        for (int i = 0; i < g_num_slabs; i++) {
            ioctl(g_fd, OPEN_CDSP_IOC_UNMAP, &g_slabs[i].handle);
            munmap(g_slabs[i].host_ptr, g_slabs[i].size);
        }
        if (g_arena && g_arena != MAP_FAILED) munmap(g_arena, 16 * 1024 * 1024);
        if (g_mb && g_mb != MAP_FAILED) munmap((void *)(uintptr_t)g_mb, 0x4000);
        close(g_fd);
        g_fd = -1;
    }
}

static int open_cdsp_init(void) {
    if (__atomic_load_n(&g_inited, __ATOMIC_ACQUIRE) != 0)
        return g_inited > 0 ? 0 : -1;

    pthread_mutex_lock(&g_init_mu);
    if (g_inited != 0) {
        int rc = g_inited > 0 ? 0 : -1;
        pthread_mutex_unlock(&g_init_mu);
        return rc;
    }

    const char *env = getenv("OPEN_CDSP");
    if (!env || env[0] != '1') {
        __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    const char *q6_env = getenv("OPEN_CDSP_Q6");
    g_q6_mode = q6_env && !strcmp(q6_env, "1");
    const char *pf_env = getenv("OPEN_CDSP_PREFILL");
    if (pf_env && pf_env[0] == '0') g_prefill_en = 0;
    const char *moe_env = getenv("OPEN_CDSP_MOE");
    const char *only = getenv("OPEN_CDSP_MOE_ONLY");
    g_moe_only = only && !strcmp(only,"1") && getenv("OPEN_CDSP_MOE_CACHE");
    if (moe_env && moe_env[0] == '1') g_moe_en = 1;
    if (g_moe_only) g_moe_en = 0;
    const char *rej_env = getenv("OPEN_CDSP_REJECT_LOG");
    if (rej_env && rej_env[0] == '1') g_reject_log = 1;
    const char *hmx_env = getenv("OPEN_CDSP_HMX");
    if (hmx_env && hmx_env[0] == '0') g_hmx_en = 0;
    const char *cc_env = getenv("OPEN_CDSP_CODECODE");
    if (cc_env && cc_env[0] == '1') g_codecode = 1;
    const char *sp_env = getenv("OPEN_CDSP_SPLIT_PCT");
    if (sp_env && sp_env[0]) {
        int pct = atoi(sp_env);
        if (pct >= 5 && pct <= 80) g_split_pct = pct;
    }
    const char *mm_env = getenv("OPEN_CDSP_MIN_M");
    if (mm_env && mm_env[0]) {
        int mm = atoi(mm_env);
        if (mm >= 512) g_codecode_min_m = mm;
    }

    profile_hmx = getenv("OPEN_CDSP_PROF") != NULL;
    const char *cm_env = getenv("OPEN_CDSP_CACHE_MB");
    if (cm_env && cm_env[0]) {
        long mb = atol(cm_env);
        if (mb >= 256) g_cache_limit_bytes = (size_t)mb * 1024ULL * 1024ULL;
    }

    g_fd = open("/dev/open-cdsp", O_RDWR | O_SYNC);
    if (g_fd < 0) {
        fprintf(stderr, "open-cdsp: cannot open /dev/open-cdsp: %s\n", strerror(errno));
        __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    const char *api = getenv("OPEN_CDSP_API");
    if (api && !strcmp(api, "1")) {
#ifdef OPEN_CDSP_IOC_GET_CAPS
        struct open_cdsp_caps caps;
        if (ioctl(g_fd, OPEN_CDSP_IOC_GET_CAPS, &caps) == 0 &&
            caps.abi == OPEN_CDSP_ABI_VERSION && (caps.formats & 15) == 15 &&
            caps.arena_bytes == 16*1024*1024) {
            g_api = 1;
#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
            const char *direct = getenv("OPEN_CDSP_Q40_DIRECT");
            direct_enabled = direct && !strcmp(direct, "1") && (caps.features & OPEN_CDSP_FEATURE_Q40_DIRECT);
#ifdef OPEN_CDSP_FEATURE_Q40_TILES
            const char *tiles = getenv("OPEN_CDSP_Q40_TILES");
            direct_tiles = direct_enabled && tiles && !strcmp(tiles, "1") &&
                           (caps.features & OPEN_CDSP_FEATURE_Q40_TILES);
#ifdef OPEN_CDSP_FEATURE_Q40_SWIGLU
            const char *swiglu = getenv("OPEN_CDSP_Q40_SWIGLU");
            direct_swiglu = direct_tiles && swiglu && !strcmp(swiglu, "1") &&
                            (caps.features & OPEN_CDSP_FEATURE_Q40_SWIGLU);
#endif
#endif
#endif
#ifdef OPEN_CDSP_FEATURE_DENSE_K
            const char *dense_k=getenv("OPEN_CDSP_DENSE_K");
#ifdef OPEN_CDSP_FEATURE_Q6_PACKED
            const char *packed=getenv("OPEN_CDSP_Q6_PACKED");
            dense_packed=(caps.features & OPEN_CDSP_FEATURE_Q6_PACKED) && (!packed || strcmp(packed,"0"));
#endif
#ifdef OPEN_CDSP_FEATURE_DENSE_WIDE
            const char *wide=getenv("OPEN_CDSP_DENSE_WIDE");
            dense_wide=wide && !strcmp(wide,"1") && (caps.features & OPEN_CDSP_FEATURE_DENSE_WIDE);
#endif
#ifdef OPEN_CDSP_FEATURE_DENSE_Q40
            const char *draft_npu=getenv("OPEN_CDSP_DRAFT_NPU");
            dense_q40_enabled=draft_npu && !strcmp(draft_npu,"1") &&
                             (caps.features & OPEN_CDSP_FEATURE_DENSE_Q40);
#endif
#ifdef OPEN_CDSP_FEATURE_HC_FUSED
            const char *hcf=getenv("OPEN_CDSP_HC_FUSED");
            hc_fused_enabled=hcf && !strcmp(hcf,"1") && (caps.features & OPEN_CDSP_FEATURE_HC_FUSED);
#endif
#ifdef OPEN_CDSP_FEATURE_PREFILL_HMX
            if (caps.features & OPEN_CDSP_FEATURE_PREFILL_HMX)
                prefill_hmx_feature = 1;
            if (open_cdsp_prefill_hmx_requested() &&
                !(caps.features & OPEN_CDSP_FEATURE_PREFILL_HMX))
                fprintf(stderr, "open-cdsp: OPEN_CDSP_PREFILL_HMX requires firmware 28, using HVX\n");
#endif
            dense_k_enabled=dense_k && !strcmp(dense_k,"1") && (caps.features & OPEN_CDSP_FEATURE_DENSE_K);
#endif
            const char *profile = getenv("OPEN_CDSP_SHAPES");
            profile_shapes = profile && !strcmp(profile, "1");
#ifdef OPEN_CDSP_FEATURE_PIPELINE
            const char *pipeline = getenv("OPEN_CDSP_HMX_PIPELINE");
            g_pipeline = (caps.features & OPEN_CDSP_FEATURE_PIPELINE) &&
                         pipeline && !strcmp(pipeline, "1");
#endif
#ifdef OPEN_CDSP_FEATURE_HMX_DECODE
            const char *decode = getenv("OPEN_CDSP_HMX_DECODE");
            if (g_hmx_en && (caps.features & OPEN_CDSP_FEATURE_HMX_DECODE) && decode)
                g_hmx_decode = !strcmp(decode, "auto") ? 2 : !strcmp(decode, "1");
#endif
#ifdef OPEN_CDSP_FEATURE_SHARED_PLANE
            g_shared_plane = !!(caps.features & OPEN_CDSP_FEATURE_SHARED_PLANE);
#endif
#ifdef OPEN_CDSP_FEATURE_Q8_AFFINE
            g_q8_affine = !!(caps.features & OPEN_CDSP_FEATURE_Q8_AFFINE);
#endif
#ifdef OPEN_CDSP_FEATURE_GROUP16_AFFINE
            g_group16_affine = !!(caps.features & OPEN_CDSP_FEATURE_GROUP16_AFFINE);
#endif
#ifdef OPEN_CDSP_FEATURE_GROUP16
            g_group16 = !!(caps.features & OPEN_CDSP_FEATURE_GROUP16);
#endif
#ifdef OPEN_CDSP_HMX_Q4_INT8
            const char *q4i8 = getenv("OPEN_CDSP_Q4_INT8");
            if (q4i8 && q4i8[0] == '1' && (caps.formats & (1U << OPEN_CDSP_HMX_Q4_INT8)))
                g_q4_int8 = 1;
            const char *pc = getenv("OPEN_CDSP_PRECACHE");
            if (pc && pc[0] == '1')
                g_precache = 1;
#endif
#ifdef OPEN_CDSP_Q8_BATCH
            g_q8_batch = !!(caps.formats & (1U << OPEN_CDSP_Q8_BATCH));
#endif
#ifdef OPEN_CDSP_FEATURE_SHORT_K
            g_short = !!(caps.features & OPEN_CDSP_FEATURE_SHORT_K);
            g_affine = !!(caps.features & OPEN_CDSP_FEATURE_AFFINE);
            g_queue = !!(caps.features & OPEN_CDSP_FEATURE_QUEUE);
#endif
#ifdef OPEN_CDSP_IOC_NN_GRAPH
            {
                const char *nng = getenv("OPEN_CDSP_NN_GRAPH");
                if ((caps.features & OPEN_CDSP_FEATURE_NN_OPS) && nng && nng[0] == '1')
                    g_nn_graph = 1;
            }
#endif
            fprintf(stderr, "open-cdsp: driver compute API v%u, firmware %u\n",
                    caps.abi, caps.firmware);
        }
#endif
        if (!g_api) {
            fprintf(stderr, "open-cdsp: compute API unavailable, check driver headers, module and firmware\n");
            close(g_fd);
            g_fd = -1;
            __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_init_mu);
            return -1;
        }
    }
    if (!g_api)
        g_mb = mmap(NULL, 0x4000, PROT_READ | PROT_WRITE,
                    MAP_SHARED, g_fd, OPEN_CDSP_MMAP_MBOX_OFF);
    {
        const char *wb = getenv("OPEN_CDSP_WB_ARENA");
        unsigned long long arena_off = (wb && wb[0] == '1') ?
            OPEN_CDSP_MMAP_ARENA_WB_OFF : OPEN_CDSP_MMAP_ARENA_OFF;
        g_arena = (uint8_t *)mmap(NULL, 16 * 1024 * 1024, PROT_READ | PROT_WRITE,
                                  MAP_SHARED, g_fd, arena_off);
        if (g_arena != MAP_FAILED)
            fprintf(stderr, "open-cdsp: arena mmap %s\n",
                    arena_off == OPEN_CDSP_MMAP_ARENA_WB_OFF ? "WB" : "WC");
    }
    if (g_mb == MAP_FAILED || g_arena == MAP_FAILED) {
        fprintf(stderr, "open-cdsp: mmap failed: %s\n", strerror(errno));
        close(g_fd);
        g_fd = -1;
        __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    uint32_t magic = g_api ? 0 : mb_r32(0x00);
    if (!g_api && magic != 0x43445350U) {
        fprintf(stderr, "open-cdsp: bad firmware magic 0x%08x\n", magic);
        __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    uint32_t r0 = 0, r1 = 0;
    if (!g_api && (send_cmd(CMD_PING, 0x1234, 0, 0, &r0, &r1) != 0 || r0 != 0x504F4E47U)) {
        fprintf(stderr, "open-cdsp: ping failed (0x%08x, 0x%08x)\n", r0, r1);
        __atomic_store_n(&g_inited, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    uint32_t bw_kbps = 135000000U;
    const char *bw_env = getenv("OPEN_CDSP_BW_KBPS");
    if (bw_env && bw_env[0]) {
        unsigned long long v = strtoull(bw_env, NULL, 0);
        if (v) bw_kbps = (uint32_t)(v > 0xffffffffULL ? 0xffffffffULL : v);
    }
    struct open_cdsp_bw_req bw = { bw_kbps, bw_kbps };
    ioctl(g_fd, OPEN_CDSP_IOC_SET_BW, &bw);

    const char *pll_env = getenv("OPEN_CDSP_PLL");
    if (!g_api && pll_env && pll_env[0]) {
        uint32_t target_l = (uint32_t)strtoul(pll_env, NULL, 0);
        if (target_l >= 0x17 && target_l <= 0x49) {
            uint32_t pr0 = 0, pr1 = 0;
            send_cmd(CMD_SET_Q6_PLL, target_l, 0, 0, &pr0, &pr1);
            fprintf(stderr, "open-cdsp: Q6 PLL slewed to L=0x%x (%.1f MHz, reg=0x%x)\n",
                    target_l, target_l * 19.2, pr0);
        }
    }

    if (g_hmx_en && !g_api) {
        /* Power on bare-metal HMX via Q6SS_RSCP (PA 0x323B_0000, mode 0x11 -> start_addr 0x7a) */
        static const uint32_t rscp_seq[35] = {
            0x01a474f1U, 0xe9a9a6a7U, 0xc6aca5abU, 0x81e1a1b4U, 0xa380e0a0U,
            0x87e2a2bfU, 0x9fe68c94U, 0xbe858683U, 0xaf8b9eedU, 0x8ff4e489U,
            0xa88495b5U, 0xf120f275U, 0x01e3a474U, 0xe9a9a6a7U, 0xa5abeaaaU,
            0xb1b0c6acU, 0xf5b2b4b3U, 0xa081e1a1U, 0xbfa380e0U, 0x9487e2a2U,
            0x8c919392U, 0x839febe6U, 0x90e78586U, 0x8b9eedbeU, 0x89e58aafU,
            0xb58ff4e4U, 0x75a88495U, 0xbcbb20f2U, 0x9bb79cb8U, 0xaed09798U,
            0xbdad208eU, 0xbc9df0b6U, 0x20ba9cb9U, 0x0de6e552U, 0x466a3194U,
        };
        const uint32_t RSCP = 0x323B0000U;
        send_cmd(CMD_HVX_ON, 0, 0, 0, NULL, NULL);
        for (uint32_t i = 0; i < 35; i++) {
            send_cmd(CMD_PHYS_WRITE, RSCP + 0x550U + i * 4U, rscp_seq[i], 0, NULL, NULL);
        }
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x4BCU, 0x6EU, 0, NULL, NULL);
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x4C0U, 0x7AU, 0, NULL, NULL);
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x464U, 0x7AU, 0, NULL, NULL);
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x460U, 1U, 0, NULL, NULL);
        int hmx_ok = 0;
        for (int k = 0; k < 200; k++) {
            uint32_t done = 0;
            send_cmd(CMD_PHYS_READ, RSCP + 0x410U, 0, 0, &done, NULL);
            if (done & 1U) { hmx_ok = 1; break; }
            usleep(100);
        }
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x460U, 0U, 0, NULL, NULL);
        send_cmd(CMD_PHYS_WRITE, RSCP + 0x410U, 0x80000001U, 0, NULL, NULL);
        if (!hmx_ok) {
            fprintf(stderr, "open-cdsp: HMX RSCP power-on timed out, falling back to HVX prefill\n");
            g_hmx_en = 0;
        }
    }

    atexit(open_cdsp_atexit);
    if (g_api) {
        fprintf(stderr, "open-cdsp: READY via ioctl (prefill=%d, hmx=%d, cache_cap=%zuMB)\n",
                g_prefill_en, g_hmx_en, g_cache_limit_bytes >> 20);
    } else {
        fprintf(stderr, "open-cdsp: READY! magic=0x%08x ready_mask=0x%x (Q4_0+Q4_K+Q8_0, prefill=%d, hmx=%d, cache_cap=%zuMB)\n",
                magic, r1 >> 16, g_prefill_en, g_hmx_en, g_cache_limit_bytes >> 20);
    }
    __atomic_store_n(&g_inited, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_init_mu);
    return 0;
}

static int alloc_in_slab(size_t bytes, int *out_slab, size_t *out_off) {
    size_t aligned_bytes = (bytes + 4095ULL) & ~4095ULL;

    for (int i = 0; i < g_num_slabs; i++) {
        size_t off = (g_slabs[i].used + 4095ULL) & ~4095ULL;
        if (off + aligned_bytes <= g_slabs[i].size) {
            g_slabs[i].used = off + aligned_bytes;
            *out_slab = i;
            *out_off = off;
            return 0;
        }
    }

    if (g_num_slabs >= MAX_SLABS) return -1;

    size_t slab_sz = 64ULL * 1024ULL * 1024ULL;
    if (aligned_bytes > slab_sz) {
        slab_sz = (aligned_bytes + (16ULL << 20) - 1) & ~((16ULL << 20) - 1);
    }
    if (g_slab_total_bytes + slab_sz > g_cache_limit_bytes) {
        return -1; /* Cache cap reached; caller cleanly falls back to CPU */
    }
    /* Keep >= 1.5 GiB headroom so the host desktop never OOMs on 21+ GiB models */
    size_t avail = get_mem_available_bytes();
    if (avail > 0 && avail < slab_sz + (1536ULL << 20)) {
        return -1;
    }

    uint8_t *p = (uint8_t *)mmap(NULL, slab_sz, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return -1;
    /* Request 2 MB THP so dma_map_sgtable uses 2 MB SMMU block descriptors (zero fragmentation). */
    madvise(p, slab_sz, MADV_HUGEPAGE);
    memset(p, 0, slab_sz);

    struct open_cdsp_map_req mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.user_addr = (uint64_t)(uintptr_t)p;
    mreq.size = slab_sz;
    if (ioctl(g_fd, OPEN_CDSP_IOC_MAP_USER, &mreq) != 0) {
        munmap(p, slab_sz);
        return -1;
    }

    int idx = g_num_slabs++;
    g_slabs[idx].host_ptr = p;
    g_slabs[idx].size = slab_sz;
    g_slabs[idx].used = aligned_bytes;
    g_slabs[idx].pa64 = mreq.iova;
    g_slabs[idx].handle = mreq.handle;
    g_slab_total_bytes += slab_sz;
    fprintf(stderr, "open-cdsp: mapped slab[%d] %zu MB -> pa64=0x%010llx (total %zu MB)\n",
            idx, slab_sz >> 20, (unsigned long long)mreq.iova, g_slab_total_bytes >> 20);

    *out_slab = idx;
    *out_off = 0;
    return 0;
}

static inline uint8_t get_q4_nibble(const ocdsp_block_q4_0 *blk, int elem) {
    if (elem < 16) return blk->qs[elem] & 0x0F;
    return blk->qs[elem - 16] >> 4;
}

static inline void get_q4k_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

static inline uint32_t wgt_hash_key(const void *ptr, uint32_t m, uint32_t k_orig) {
    uint64_t h = (uintptr_t)ptr;
    h ^= (uint64_t)m * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)k_orig * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return (uint32_t)h & WGT_HT_MASK;
}

/* One 16-value group (0..15) in a 110-byte little-endian GGUF Q3_K block.
 * Codes are offset by 8. Keep the product of both scales in FP32.
 */
static inline void ocdsp_q3_block(const uint8_t *block, int group,
                                   uint8_t codes[16], float *scale) {
    const uint8_t *s = block + 96;
    const int lo = (s[group % 8] >> (group / 8 * 4)) & 15;
    const int hi = (s[8 + group % 4] >> (group / 4 * 2)) & 3;
    const uint16_t bits = block[108] | ((uint16_t)block[109] << 8);
#if defined(__aarch64__)
    __fp16 d;
#else
    _Float16 d;
#endif
    memcpy(&d, &bits, sizeof(d));
    *scale = (float)d * (lo + 16 * hi - 32);

    const uint8_t *mask = block + (group % 2) * 16;
    const uint8_t *quants = mask + 32 + (group / 8) * 32;
    const int shift = group & 6;
    for (int i = 0; i < 16; ++i) {
        const int low = (quants[i] >> shift) & 3;
        const int positive = (mask[i] >> (group / 2)) & 1;
        codes[i] = (uint8_t)(4 + low + 4 * positive);
    }
}


static int valid_width(enum ggml_type type, int64_t k) {
    int block = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 256 : 32;
    return k >= 256 && k <= (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 8192 : 16384) && !(k % block);
}

static void log_reject(const char *where, enum ggml_type wt, uint32_t m, uint32_t k,
                       enum ggml_type xt, const char *why) {
    if (!g_reject_log) return;
    pthread_mutex_lock(&g_rej_mu);
    struct reject_stat *r = g_rejects;
    int i;
    for (i = 0; i < g_num_rejects; i++, r++)
        if (r->where == where && r->wt == wt && r->xt == xt && r->m == m && r->k == k)
            break;
    if (i < g_num_rejects) {
        r->n++;
        /* Real basket members fire every token: announce once at 100 so the
         * data survives even if atexit crashes or the process is killed. */
        if (r->n == 100)
            fprintf(stderr, "CDSP_REJECT_HOT %s type=%s m=%u k=%u xt=%s why=%s\n",
                    where, ggml_type_name(wt), m, k, ggml_type_name(xt), why);
    } else if (g_num_rejects < MAX_REJECTS) {
        r->where = where; r->wt = wt; r->xt = xt; r->m = m; r->k = k; r->n = 1;
        r->why = why;
        g_num_rejects++;
        fprintf(stderr, "CDSP_REJECT %s type=%s m=%u k=%u xt=%s why=%s\n",
                where, ggml_type_name(wt), m, k, ggml_type_name(xt), why);
    }
    pthread_mutex_unlock(&g_rej_mu);
}

static int supported_weight(enum ggml_type type) {
    return (g_group16_affine && type == GGML_TYPE_Q2_K) ||
           (g_group16 && g_q6_mode && type == GGML_TYPE_Q6_K) || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K ||
           type == GGML_TYPE_Q8_0 || (g_api && type == GGML_TYPE_Q3_K) ||
           (g_q8_affine && (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q5_1)) ||
           (g_affine && type == GGML_TYPE_Q4_1) || (g_q8_batch && type == GGML_TYPE_Q5_0);
}

#ifdef OPEN_CDSP_HMX_Q4_INT8
static int ensure_q4i8_wgt(ocdsp_wgt_t *w);
#endif

static ocdsp_wgt_t *get_or_repack_slice(enum ggml_type type, const void *data_ptr,
                                        uint32_t m, uint32_t k_orig,
                                        size_t src_row_stride, size_t slice_nbytes) {
    uint32_t slot = wgt_hash_key(data_ptr, m, k_orig);
    for (uint32_t probe = 0; probe < WGT_HT_SIZE; probe++) {
        int32_t entry = g_wgt_ht[(slot + probe) & WGT_HT_MASK];
        if (entry == 0) break;
        ocdsp_wgt_t *cand = &g_wgts[entry - 1];
        if (cand->src_key == data_ptr && cand->src_type == type &&
            cand->src_stride == src_row_stride && cand->m == m && cand->k_orig == k_orig) {
            return cand;
        }
    }
    if (g_num_wgts >= MAX_WGT_CACHE) return NULL;

    int q2 = type == GGML_TYPE_Q2_K;
    if (q2 && !g_group16_affine) return NULL;
    int q3 = type == GGML_TYPE_Q3_K;
    if (!valid_width(type, k_orig)) return NULL;
    int q6 = type == GGML_TYPE_Q6_K;
    int compact = (q2 || q3 || q6) && g_group16;
    // Keep k_pad in 32-element scale units for HMX and legacy firmware.
    uint32_t width = (q2 || q3 || q6) ? 2 * k_orig : k_orig;
    int short_k = g_short && (type != GGML_TYPE_Q4_K || g_affine) &&
                  (width == 256 || width == 512);
    uint32_t k_pad = short_k ? width : (width + 1023U) & ~1023U;
    int q5_affine = type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q5_1;
    if (q5_affine && !g_q8_affine) return NULL;
    int is_q8       = (q5_affine || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0 || q6);
    int is_q4k      = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_1);

    size_t row_q_bytes = (k_pad >> compact) / (is_q8 ? 1 : 2);
    int affine = q2 || q5_affine || (is_q4k && g_affine);
    size_t row_d_elems = scale_count(k_pad);
    size_t row_d_bytes   = row_d_elems * sizeof(float);
    int shared_plane = g_shared_plane && affine && type == GGML_TYPE_Q4_K && k_pad == 512;
    size_t row_stride    = row_q_bytes + row_d_bytes * (1 + (affine && !shared_plane));
    size_t total_bytes = (size_t)m * row_stride;

    int slab_idx = -1;
    size_t slab_off = 0;
#ifdef OPEN_CDSP_HMX_Q4_INT8
    /* Direct GGUF -> q4i8 path (zero dead Q4_SUPER slab -> 2x more MoE experts in RAM!).
     * Handles N=1 (HVX), N=2 (HVX dual-vrmpy), and N>=3 (INT8 HMX prefill) on one slab. */
    int q4i8_direct = g_q4_int8 && g_api &&
        (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K ||
         type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K) &&
        !(m & 31U) && !(k_orig & 127U) && k_orig <= 16384U &&
        ((!q3 && !q6) || !(k_orig & 255U));
    if (q4i8_direct) {
        int idx = g_num_wgts++;
        ocdsp_wgt_t *w = &g_wgts[idx];
        memset(w, 0, sizeof(*w));
        w->src_key       = data_ptr;
        w->src_type      = type;
        w->src_stride    = src_row_stride;
        w->slab_idx      = -1;
        w->m             = m;
        w->k_orig        = k_orig;
        w->k_pad         = k_orig;
        w->cmd_op        = CMD_MATVEC_Q4_SUPER;
        w->is_q4k        = is_q4k;
        w->affine        = affine;
        w->group16       = q3;
        w->compact       = q3;
        w->hmx_slab_idx  = -2;
        w->q4i8_slab_idx = -1;
        if (ensure_q4i8_wgt(w) != 0) {
            g_num_wgts--;
            return NULL;
        }
        for (uint32_t probe = 0; probe < WGT_HT_SIZE; probe++) {
            uint32_t pos = (slot + probe) & WGT_HT_MASK;
            if (g_wgt_ht[pos] == 0) {
                g_wgt_ht[pos] = idx + 1;
                break;
            }
        }
        return w;
    }
#endif
    if (g_api && total_bytes > (48ULL << 24)) return NULL;
    if (alloc_in_slab(total_bytes, &slab_idx, &slab_off) != 0) return NULL;

    float *w_bias = NULL;
    if (is_q4k && !affine) {
        w_bias = (float *)calloc((size_t)m * row_d_elems, sizeof(float));
        if (!w_bias) return NULL;
    }

    uint8_t *dst_base = g_slabs[slab_idx].host_ptr + slab_off;
    const uint32_t nb_orig = k_orig / 32;
    const uint32_t n_chunks = scale_count(k_pad) / 32;
    const uint8_t *src_bytes = (const uint8_t *)data_ptr;

    // Short rows leave inactive lanes in the scale and affine vectors.
    if (k_pad < 1024 && !q3 && type != GGML_TYPE_Q4_1 && type != GGML_TYPE_Q5_0)
        for (uint32_t row = 0; row < m; ++row)
            memset(dst_base + row * row_stride + row_q_bytes, 0, row_stride - row_q_bytes);

    if (compact) {
        for (uint32_t row = 0; row < m; ++row) {
            uint8_t *rq = dst_base + row * row_stride;
            float *rd = (float *)(rq + row_q_bytes);
            memset(rq, q6 ? 0 : 0x88, row_q_bytes);
            memset(rd, 0, row_d_bytes * (1 + affine));
            for (uint32_t b = 0; b < k_orig / 16; ++b) {
                uint32_t lane = (b / 32) * 32 + group16_lane(k_pad, b % 32);
                const uint8_t *src = src_bytes + row * src_row_stride + (b / 16) * (q6 ? 210 : q2 ? 84 : 110);
                if (q6) {
                    ggml_fp16_t half;
                    memcpy(&half, src + 208, 2);
                    rd[lane] = GGML_FP16_TO_FP32(half) * (int8_t)src[192 + b % 16];
                    unsigned part = b / 8 % 2, band = b / 2 % 4;
                    for (int j = 0; j < 16; ++j) {
                        unsigned i = (b % 2) * 16 + j;
                        int low = (src[part*64 + (band%2)*32 + i] >> (band/2*4)) & 15;
                        int high = (src[128 + part*32 + i] >> (band*2)) & 3;
                        rq[b*16+j] = (uint8_t)(low + high*16 - 32);
                    }
                } else {
                    uint8_t codes[16];
                    if (q2) {
                        ggml_fp16_t factors[2];
                        memcpy(factors, src + 80, sizeof(factors));
                        uint8_t sc = src[b % 16];
                        rd[lane] = GGML_FP16_TO_FP32(factors[0]) * (sc & 15);
                        rd[row_d_elems + b] = -GGML_FP16_TO_FP32(factors[1]) * (sc >> 4);
                        const uint8_t *packed = src + 16 + (b / 8 % 2) * 32 + b % 2 * 16;
                        unsigned bits = (b / 2 % 4) * 2;
                        // The HVX dot product subtracts 8 from each nibble.
                        for (int j = 0; j < 16; ++j)
                            codes[j] = 8 + ((packed[j] >> bits) & 3);
                    } else {
                        ocdsp_q3_block(src, b % 16, codes, rd + lane);
                    }
                    uint8_t *q = rq + b / 16 * 128 + b % 8 * 16;
                    unsigned shift = b & 8 ? 4 : 0;
                    for (int j = 0; j < 16; ++j)
                        q[j] = (q[j] & ~(15U << shift)) | (codes[j] << shift);
                }
            }
        }
    } else if (q3) {
        // Older firmware requires a padded 32-element dot per group.
        for (uint32_t row = 0; row < m; ++row) {
            uint8_t *rq = dst_base + row * row_stride;
            float *rd = (float *)(rq + row_q_bytes);
            memset(rq, 0x88, row_q_bytes);
            memset(rd, 0, row_d_bytes * (1 + affine));
            for (uint32_t b = 0; b < k_orig / 16; ++b) {
                uint8_t codes[16];
                uint32_t lane = (b / 32) * 32 + scale_lane(k_pad, (b % 32) / 4, b % 4);
                ocdsp_q3_block(src_bytes + row * src_row_stride + (b / 16) * 110,
                               b % 16, codes, rd + lane);
                uint8_t *p = rq + b / 8 * 128 + b % 4 * 32;
                unsigned shift = (b & 4) ? 4 : 0;
                for (int j = 0; j < 16; ++j)
                    p[j] = (p[j] & ~(15U << shift)) | (codes[j] << shift);
            }
        }
    } else if (q5_affine) {
        // Keep unsigned 5-bit codes in signed bytes (0..31). The second
        // float plane stores the additive term in original group order.
        for (uint32_t row = 0; row < m; ++row) {
            uint8_t *rq = dst_base + row * row_stride;
            float *rd = (float *)(rq + row_q_bytes);
            const uint8_t *src = src_bytes + row * src_row_stride;
            memset(rq, 0, row_stride);
            for (uint32_t b = 0; b < nb_orig; ++b) {
                int super = type == GGML_TYPE_Q5_K;
                const uint8_t *p = src + (super ? b / 8 * 176 : b * 24);
                ggml_fp16_t half[2];
                memcpy(half, p, sizeof(half));
                float d = GGML_FP16_TO_FP32(half[0]);
                float bias = GGML_FP16_TO_FP32(half[1]);
                if (super) {
                    unsigned g = b % 8;
                    uint8_t scale, min;
                    get_q4k_scale_min(g, p + 4, &scale, &min);
                    d *= scale;
                    bias *= -(float)min;
                    for (int j = 0; j < 32; ++j) {
                        unsigned low = p[48 + g / 2 * 32 + j] >> (4 * (g % 2));
                        rq[b * 32 + j] = (low & 15) | (((p[16 + j] >> g) & 1) << 4);
                    }
                } else {
                    for (int j = 0; j < 32; ++j) {
                        unsigned low = p[8 + j % 16] >> (4 * (j / 16));
                        rq[b * 32 + j] = (low & 15) | (((p[4 + j / 8] >> (j % 8)) & 1) << 4);
                    }
                }
                rd[b / 32 * 32 + scale_lane(k_pad, b % 32 / 4, b % 4)] = d;
                rd[row_d_elems + b] = bias;
            }
        }
    } else if (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0) {
        // Q4_1 uses affine Q4. Q5_0 expands losslessly to signed Q8 once.
        for (uint32_t row = 0; row < m; ++row) {
            uint8_t *rq = dst_base + row * row_stride;
            float *rd = (float *)(rq + row_q_bytes);
            memset(rq, is_q8 ? 0 : 0x88, row_q_bytes);
            memset(rd, 0, row_stride - row_q_bytes);
            for (uint32_t b = 0; b < nb_orig; ++b) {
                const uint8_t *src = src_bytes + row * src_row_stride + b * (is_q8 ? 22 : 20);
                ggml_fp16_t half;
                memcpy(&half, src, 2);
                float d = GGML_FP16_TO_FP32(half);
                rd[(b / 32) * 32 + scale_lane(k_pad, (b % 32) / 4, b % 4)] = d;
                if (is_q8) {
                    uint32_t high;
                    memcpy(&high, src + 2, 4);
                    for (int j = 0; j < 32; ++j) {
                        int lo = (src[6 + j % 16] >> (j >= 16 ? 4 : 0)) & 15;
                        rq[b * 32 + j] = (uint8_t)(lo + 16 * (int)((high >> j) & 1) - 16);
                    }
                } else {
                    memcpy(&half, src + 2, 2);
                    rd[row_d_elems + b] = 8 * d + GGML_FP16_TO_FP32(half);
                    uint8_t *dst = rq + b / 8 * 128 + b % 4 * 32;
                    unsigned shift = b & 4 ? 4 : 0;
                    for (int j = 0; j < 32; ++j) {
                        unsigned q = (src[4 + j % 16] >> (j >= 16 ? 4 : 0)) & 15;
                        dst[j] = (dst[j] & ~(15U << shift)) | (q << shift);
                    }
                }
            }
        }
    } else if (is_q4k) {
        const uint32_t nsb_orig = k_orig / 256;
        for (uint32_t row = 0; row < m; row++) {
            const ocdsp_block_q4_K *row_sbs = (const ocdsp_block_q4_K *)(src_bytes + (size_t)row * src_row_stride);
            uint8_t *rq = dst_base + (size_t)row * row_stride;
            float   *rd = (float *)(rq + row_q_bytes);
            float   *rb = affine ? rd + row_d_elems : w_bias + (size_t)row * row_d_elems;

            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                float d_tmp[32];
                for (uint32_t sb = 0; sb < spans(k_pad); sb++) {
                    uint32_t sb_idx = ch * 4 + sb;
                    uint8_t *sb_q = rq + sb_idx * 128;
                    if (sb_idx < nsb_orig) {
                        const ocdsp_block_q4_K *psb = &row_sbs[sb_idx];
                        float d_sb = GGML_FP16_TO_FP32(psb->d);
                        float m_sb = GGML_FP16_TO_FP32(psb->dmin);
                        for (int j = 0; j < 8; j++) {
                            uint8_t sc, mn;
                            get_q4k_scale_min(j, psb->scales, &sc, &mn);
                            float db = d_sb * (float)sc;
                            float mb = m_sb * (float)mn;
                            d_tmp[sb * 8 + j] = db;
                            float offset = 8.0f * db - mb;
                            if (shared_plane) rd[offset_lane512(sb_idx * 8 + j)] = offset;
                            else rb[sb_idx * 8 + j] = offset;
                        }
                        // Pair blocks 0/4, 1/5, 2/6 and 3/7 in 16-byte vectors.
                        const uint8x16_t mask = vdupq_n_u8(15);
                        for (int pair = 0; pair < 2; ++pair) {
                            for (int e = 0; e < 32; e += 16) {
                                uint8x16_t lo = vld1q_u8(psb->qs + pair * 32 + e);
                                uint8x16_t hi = vld1q_u8(psb->qs + pair * 32 + e + 64);
                                uint8_t *out = sb_q + pair * 64 + e;
                                vst1q_u8(out, vbslq_u8(mask, lo, vshlq_n_u8(hi, 4)));
                                vst1q_u8(out + 32, vbslq_u8(mask, vshrq_n_u8(lo, 4), hi));
                            }
                        }
                    } else {
                        memset(sb_q, 0x88, 128);
                        for (int j = 0; j < 8; j++) {
                            d_tmp[sb * 8 + j] = 0.0f;
                            rb[sb_idx * 8 + j] = 0.0f;
                        }
                    }
                }
                float *ch_d = rd + ch * 32;
                for (uint32_t g = 0; g < 2 * spans(k_pad); g++) {
                    for (uint32_t b = 0; b < 4; b++) {
                        uint32_t lane = scale_lane(k_pad, g, b);
                        ch_d[lane] = d_tmp[g * 4 + b];
                    }
                }
            }
        }
    } else if (!is_q8) {
        for (uint32_t row = 0; row < m; row++) {
            const ocdsp_block_q4_0 *row_blks = (const ocdsp_block_q4_0 *)(src_bytes + (size_t)row * src_row_stride);
            uint8_t *rq = dst_base + (size_t)row * row_stride;
            float   *rd = (float *)(rq + row_q_bytes);

            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                uint32_t ch_blk_base = ch * 32;
                for (uint32_t sb = 0; sb < spans(k_pad); sb++) {
                    uint8_t *sb_q = rq + (ch * 4 + sb) * 128;
                    uint32_t b_lo_base = ch_blk_base + sb * 8;
                    uint32_t b_hi_base = b_lo_base + 4;
                    for (uint32_t bi = 0; bi < 4; bi++) {
                        uint32_t blo = b_lo_base + bi;
                        uint32_t bhi = b_hi_base + bi;
                        const ocdsp_block_q4_0 *p_lo = (blo < nb_orig) ? &row_blks[blo] : NULL;
                        const ocdsp_block_q4_0 *p_hi = (bhi < nb_orig) ? &row_blks[bhi] : NULL;
                        for (int e = 0; e < 32; e++) {
                            uint8_t nlo = p_lo ? get_q4_nibble(p_lo, e) : 8;
                            uint8_t nhi = p_hi ? get_q4_nibble(p_hi, e) : 8;
                            sb_q[bi * 32 + e] = (uint8_t)((nhi << 4) | nlo);
                        }
                    }
                }
                float *ch_d = rd + ch * 32;
                for (uint32_t g = 0; g < 2 * spans(k_pad); g++) {
                    for (uint32_t b = 0; b < 4; b++) {
                        uint32_t blk = ch_blk_base + g * 4 + b;
                        uint32_t lane = scale_lane(k_pad, g, b);
                        ch_d[lane] = (blk < nb_orig) ? GGML_FP16_TO_FP32(row_blks[blk].d) : 0.0f;
                    }
                }
            }
        }
    } else {
        for (uint32_t row = 0; row < m; row++) {
            const ocdsp_block_q8_0 *row_blks = (const ocdsp_block_q8_0 *)(src_bytes + (size_t)row * src_row_stride);
            int8_t *rq = (int8_t *)(dst_base + (size_t)row * row_stride);
            float  *rd = (float  *)((uint8_t *)rq + row_q_bytes);

            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                uint32_t ch_blk_base = ch * 32;
                float *ch_d = rd + ch * 32;
                for (uint32_t g = 0; g < 2 * spans(k_pad); g++) {
                    for (uint32_t b = 0; b < 4; b++) {
                        uint32_t blk = ch_blk_base + g * 4 + b;
                        uint32_t lane = scale_lane(k_pad, g, b);
                        int8_t *dst_q = rq + blk * 32;
                        if (blk < nb_orig) {
                            memcpy(dst_q, row_blks[blk].qs, 32);
                            ch_d[lane] = GGML_FP16_TO_FP32(row_blks[blk].d);
                        } else {
                            memset(dst_q, 0, 32);
                            ch_d[lane] = 0.0f;
                        }
                    }
                }
            }
        }
    }

    struct open_cdsp_sync_req sreq = { g_slabs[slab_idx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
    ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);

    /* Drop file-backed GGUF page-cache pages for this slice so we don't duplicate RAM! */
    uintptr_t s_start = ((uintptr_t)data_ptr + 4095ULL) & ~4095ULL;
    uintptr_t s_end   = ((uintptr_t)data_ptr + slice_nbytes) & ~4095ULL;
    if (!g_api && s_end > s_start) {
        madvise((void *)s_start, s_end - s_start, MADV_DONTNEED);
    }

    int idx = g_num_wgts++;
    ocdsp_wgt_t *w = &g_wgts[idx];
    w->src_key     = data_ptr;
    w->src_type    = type;
    w->src_stride  = src_row_stride;
    w->slab_idx    = slab_idx;
    w->slab_off    = slab_off;
    w->total_bytes = total_bytes;
    w->w_bias      = w_bias;
    w->m           = m;
    w->k_orig      = k_orig;
    w->k_pad       = k_pad;
    w->cmd_op          = is_q8 ? CMD_MATVEC_Q8_SUPER : CMD_MATVEC_Q4_SUPER;
    w->is_q4k          = is_q4k;
    w->affine          = affine;
    w->group16         = q2 || q3 || q6;
    w->compact         = compact;
    w->shared_plane    = shared_plane;
    w->hmx_slab_idx    = -1;
    w->hmx_slab_off    = 0;
    w->hmx_total_bytes = 0;
    w->q4i8_slab_idx    = -1;
    w->q4i8_slab_off    = 0;
    w->q4i8_total_bytes = 0;
    w->q4i8_row_scale   = NULL;
    w->q4i8_wsum        = NULL;
    w->q4i8_bias        = NULL;
    w->q4i8_group16     = 0;

    for (uint32_t probe = 0; probe < WGT_HT_SIZE; probe++) {
        uint32_t pos = (slot + probe) & WGT_HT_MASK;
        if (g_wgt_ht[pos] == 0) {
            g_wgt_ht[pos] = idx + 1;
            break;
        }
    }
    return w;
}

static ocdsp_wgt_t *get_or_repack_wgt(const struct ggml_tensor *src0) {
    return get_or_repack_slice(src0->type, src0->data,
                               (uint32_t)src0->ne[1], (uint32_t)src0->ne[0],
                               src0->nb[1], ggml_nbytes(src0));
}

static uint32_t map_tensor_tlb(uint64_t pa64, size_t total_bytes) {
    uint64_t pa_base = pa64 & ~0xFFFFFFULL; /* 16 MB aligned */
    uint64_t off_in  = pa64 - pa_base;
    uint32_t n_slots = (uint32_t)((off_in + total_bytes + 0xFFFFFFULL) >> 24);
    if (n_slots > 48) return 0;

    for (uint32_t start = 0; start + n_slots <= 48; start++) {
        int hit = 1;
        for (uint32_t s = 0; s < n_slots; s++) {
            if (g_tlb_pa[start + s] != pa_base + ((uint64_t)s << 24)) {
                hit = 0;
                break;
            }
        }
        if (hit) {
            return CDSP_TLB_VA_BASE + (start << 24) + (uint32_t)off_in;
        }
    }

    uint32_t start = g_tlb_next;
    if (start + n_slots > 48) start = 0;
    for (uint32_t s = 0; s < n_slots; s++) {
        uint64_t pa_s = pa_base + ((uint64_t)s << 24);
        uint32_t pa_lo = (uint32_t)(pa_s & 0xFFFFFFFFULL);
        uint32_t pa_hi = (uint32_t)(pa_s >> 32);
        if (send_cmd(CMD_MAP_WINDOW, pa_lo, pa_hi, 0x80000000U | (start + s), NULL, NULL) != 0) {
            return 0;
        }
        g_tlb_pa[start + s] = pa_s;
    }
    g_tlb_next = (start + n_slots) % 48;
    return CDSP_TLB_VA_BASE + (start << 24) + (uint32_t)off_in;
}

static inline void quantize_block32_neon(const float *src, int8_t *dst_q, float *out_d, float *out_sum) {
    float32x4_t v0 = vld1q_f32(src + 0);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);
    if (out_sum) {
        float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                                  vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7)));
        *out_sum = vaddvq_f32(s);
    }
    float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *out_d = d;
    float32x4_t vid = vdupq_n_f32(id);
    int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
    int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
    int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
    int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
    vst1q_s8(dst_q + 0,  vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
    vst1q_s8(dst_q + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
}

/* Q3_K and Q6_K preserve an independent scale for each group of 16. */
static inline void quantize_group16(const float *src, int8_t *dst, float *scale) {
    float32x4_t a = vld1q_f32(src), b = vld1q_f32(src + 4);
    float32x4_t c = vld1q_f32(src + 8), d = vld1q_f32(src + 12);
    float32x4_t ab = vmaxq_f32(vabsq_f32(a), vabsq_f32(b));
    float32x4_t cd = vmaxq_f32(vabsq_f32(c), vabsq_f32(d));
    float v = vmaxvq_f32(vmaxq_f32(ab, cd)) / 127.0f;
    *scale = v;
    float32x4_t inv = vdupq_n_f32(v != 0 ? 1.0f / v : 0.0f);
    int16x8_t lo = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a, inv))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(b, inv))));
    int16x8_t hi = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(c, inv))),
                               vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(d, inv))));
    vst1q_s8(dst, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
}

/* Either one contiguous vector or four interleaved vectors per group. */
static void pack_group16(uint8_t *dst, const float *const *rows, uint32_t live,
                         uint32_t count, const ocdsp_wgt_t *w) {
    const uint32_t k = w->k_pad / 2, spans_per_chunk = k == 256 ? 1 : 2;
    uint32_t scales = scale_count(w->k_pad);
    float *sums = w->affine ? (float *)(dst + count * (k + 4 * scales)) : NULL;
    if (sums) memset(sums, 0, count * scales * sizeof(float));
    for (uint32_t ch = 0; ch < (k + 511) / 512; ++ch) {
        uint8_t *chunk = dst + ch * (count == 1 ? 512 : 2560);
        for (uint32_t t = 0; t < count; ++t) {
            float *d = count == 1 ? (float *)(dst + k) + ch * 32 :
                                   (float *)(chunk + 1024 * spans_per_chunk) + t * 32;
            if (k == 256) memset(d, 0, 128);
            for (uint32_t b = 0; b < spans_per_chunk * 16; ++b) {
                int8_t *q = (int8_t *)chunk + (b / 16 * count + t) * 256 + b % 16 * 16;
                uint32_t col = ch * 512 + b * 16;
                float *scale = d + group16_lane(w->k_pad, b);
                if (t < live && col < w->k_orig) {
                    quantize_group16(rows[t] + col, q, scale);
                    if (sums) {
                        const float *x = rows[t] + col;
                        float32x4_t lo = vaddq_f32(vld1q_f32(x), vld1q_f32(x + 4));
                        float32x4_t hi = vaddq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12));
                        sums[t * scales + col / 16] = vaddvq_f32(vaddq_f32(lo, hi));
                    }
                } else {
                    memset(q, 0, 16);
                    *scale = 0;
                }
            }
        }
    }
}

static void quantize_x_single(uint8_t *dst, const float *x, uint32_t k_orig, uint32_t k_pad, float *x_sum_out, int q3) {
    int8_t *x_qs = (int8_t *)dst;
    float *x_d = (float *)(dst + k_pad);
    if (k_pad < 1024) memset(x_d, 0, 128);
    uint32_t nb_orig  = k_orig / 32;
    uint32_t n_chunks = scale_count(k_pad) / 32;

    for (uint32_t ch = 0; ch < n_chunks; ch++) {
        uint32_t ch_blk_base = ch * 32;
        float *ch_d = x_d + ch * 32;
        for (uint32_t g = 0; g < 2 * spans(k_pad); g++) {
            for (uint32_t b = 0; b < 4; b++) {
                uint32_t blk = ch_blk_base + g * 4 + b;
                uint32_t lane = scale_lane(k_pad, g, b);
                int8_t *dst_q = x_qs + blk * 32;
                if (q3 && blk < nb_orig) {
                    quantize_group16(x + blk * 16, dst_q, &ch_d[lane]);
                    memset(dst_q + 16, 0, 16);
                } else if (blk < nb_orig) {
                    quantize_block32_neon(x + blk * 32, dst_q, &ch_d[lane],
                                          x_sum_out ? &x_sum_out[blk] : NULL);
                } else {
                    ch_d[lane] = 0.0f;
                    memset(dst_q, 0, 32);
                    if (x_sum_out) x_sum_out[blk] = 0.0f;
                }
            }
        }
    }
}

/* Pack 4 tokens (at arbitrary pointers x_ptrs[0..3]) into interleaved X_batch4 layout at dst */
static void quantize_x_batch4_ptrs(uint8_t *dst, const float *const x_ptrs[4],
                                   uint32_t k_orig, uint32_t k_pad, float *x_sum_out4, int q3, uint32_t rows) {
    uint32_t nb_orig  = k_orig / 32;
    uint32_t nb_pad   = scale_count(k_pad);
    uint32_t n_chunks = scale_count(k_pad) / 32;

    for (uint32_t ch = 0; ch < n_chunks; ch++) {
        uint8_t *ch_dst = dst + ch * 4608;
        float *ch_d_base = (float *)(ch_dst + 1024 * spans(k_pad));
        if (k_pad < 1024) memset(ch_d_base, 0, 512);
        uint32_t ch_blk_base = ch * 32;

        for (uint32_t sb = 0; sb < spans(k_pad); sb++) {
            uint8_t *sb_dst = ch_dst + sb * 1024;
            for (uint32_t t = 0; t < 4; t++) {
                if (t >= rows) {
                    memset(sb_dst + t * 256, 0, 256);
                    if (!sb) memset(ch_d_base + t * 32, 0, 128);
                    if (!sb && !ch && x_sum_out4)
                        memset(x_sum_out4 + t * nb_pad, 0, nb_pad * sizeof(float));
                    continue;
                }
                const float *xt = x_ptrs[t];
                float *tsum = x_sum_out4 ? (x_sum_out4 + (size_t)t * nb_pad) : NULL;
                int8_t *t_q = (int8_t *)(sb_dst + t * 256);
                float  *t_d = ch_d_base + t * 32;
                for (uint32_t half = 0; half < 2; half++) {
                    uint32_t g = sb * 2 + half;
                    for (uint32_t b = 0; b < 4; b++) {
                        uint32_t blk = ch_blk_base + g * 4 + b;
                        uint32_t lane = scale_lane(k_pad, g, b);
                        int8_t *dq = t_q + (half * 4 + b) * 32;
                        if (q3 && blk < nb_orig) {
                            quantize_group16(xt + blk * 16, dq, &t_d[lane]);
                            memset(dq + 16, 0, 16);
                        } else if (blk < nb_orig) {
                            quantize_block32_neon(xt + blk * 32, dq, &t_d[lane],
                                                  tsum ? &tsum[blk] : NULL);
                        } else {
                            t_d[lane] = 0.0f;
                            memset(dq, 0, 32);
                            if (tsum) tsum[blk] = 0.0f;
                        }
                    }
                }
            }
        }
    }
}

static void compute_bias_neon(const float *w_bias, const float *x_sum, float *y_bias,
                              uint32_t m, uint32_t nb_pad) {
    for (uint32_t r = 0; r < m; r++) {
        const float *wb = w_bias + (size_t)r * nb_pad;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 4 <= nb_pad; j += 4) {
            acc = vfmaq_f32(acc, vld1q_f32(wb + j), vld1q_f32(x_sum + j));
        }
        float s = vaddvq_f32(acc);
        for (; j < nb_pad; j++) s += wb[j] * x_sum[j];
        y_bias[r] = s;
    }
}

int open_cdsp_can_mul_mat(const struct ggml_tensor *src0,
                          const struct ggml_tensor *src1,
                          const struct ggml_tensor *dst);
int open_cdsp_mul_mat_start(const struct ggml_tensor *src0, const struct ggml_tensor *src1,
                            struct ggml_tensor *dst, int nth);
void open_cdsp_unpack_worker(int ith, int nth);
void open_cdsp_unpack_done(void);
int open_cdsp_mul_mat_run(const struct ggml_tensor *src0,
                          const struct ggml_tensor *src1,
                          struct ggml_tensor *dst);

static int can_mul_mat_impl(const struct ggml_tensor *src0,
                            const struct ggml_tensor *src1,
                            const struct ggml_tensor *dst) {
    int st = __atomic_load_n(&g_inited, __ATOMIC_ACQUIRE);
    if (st < 0) return 0;
    if (st == 0 && open_cdsp_init() != 0) return 0;
#ifdef OPEN_CDSP_FEATURE_DENSE_K
    if (dense_k_supported(src0,src1,dst)) return 1;
#endif
    if (g_moe_only) return 0;

    if (!supported_weight(src0->type))
        return 0;
    if (src1->type == GGML_TYPE_Q8_K) {
        size_t bytes = ggml_type_size(GGML_TYPE_Q8_K);
        if (!g_api || src0->ne[0] % 256 || (bytes != 292 && bytes != 296)) return 0;
        if (src0->type == GGML_TYPE_Q4_K && !g_affine) return 0;
        if (src0->type == GGML_TYPE_Q3_K && !g_group16) return 0;
    } else if (src1->type != GGML_TYPE_F32) return 0;
    if (dst->type != GGML_TYPE_F32 || src1->ne[0] != src0->ne[0]) return 0;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return 0;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;

    if (src1->ne[1] > 1) {
        int q4i8_n2_ok = (src1->ne[1] == 2) && g_q4_int8 && g_api &&
                         src1->type == GGML_TYPE_F32 &&
                         (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K) &&
                         !(src0->ne[1] & 31) && !(src0->ne[0] & 127);
        if (!g_prefill_en && !q4i8_n2_ok) return 0;
        if (g_q4_int8 && g_api && !q4i8_n2_ok) {
            if (src1->type != GGML_TYPE_F32 ||
                (src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q4_K) ||
                (src0->ne[1] & 31) || (src0->ne[0] & 127) ||
                (uint64_t)32U * (uint64_t)src0->ne[1] * 4ULL > (15ULL << 20))
                return 0;
        }
        if (src0->type == GGML_TYPE_Q8_0 && !g_q8_batch) return 0;
        if (src0->ne[1] > 262144) return 0;         /* output.weight up to 262k rows */
    }
    if (!valid_width(src0->type, src0->ne[0])) return 0;
    if (src0->ne[1] < 16 || src0->ne[1] > 700000) return 0;
    return 1;
}

/* First failing check of each can-gate, for the reject log. */
static const char *can_why_mm(const struct ggml_tensor *src0,
                              const struct ggml_tensor *src1,
                              const struct ggml_tensor *dst);
static const char *can_why_id(const struct ggml_tensor *src0,
                              const struct ggml_tensor *src1,
                              const struct ggml_tensor *ids,
                              const struct ggml_tensor *dst);

int open_cdsp_can_mul_mat(const struct ggml_tensor *src0,
                          const struct ggml_tensor *src1,
                          const struct ggml_tensor *dst) {
    if (g_codecode && src1 && src1->ne[1] == 1) return 0;
    if (src0 && strstr(src0->name,"_shexp.") && getenv("OPEN_CDSP_MOE_VERIFY")) return 0;
    int ok = can_mul_mat_impl(src0, src1, dst);
    if (!ok && g_reject_log &&
        (src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q4_K ||
         src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q8_0))
        log_reject("mul_mat", src0->type, (uint32_t)src0->ne[1],
                   (uint32_t)src0->ne[0], src1->type, can_why_mm(src0, src1, dst));
    return ok;
}

/* First failing check of each can-gate, for the reject log. */
static const char *can_why_mm(const struct ggml_tensor *src0,
                              const struct ggml_tensor *src1,
                              const struct ggml_tensor *dst) {
    if (!supported_weight(src0->type)) return "type_unsupported";
    if (src1->type == GGML_TYPE_Q8_K) {
        size_t bytes = ggml_type_size(GGML_TYPE_Q8_K);
        if (!g_api) return "q8k_needs_api";
        if (src0->ne[0] % 256) return "q8k_k%256";
        if (bytes != 292 && bytes != 296) return "q8k_size";
        if (src0->type == GGML_TYPE_Q4_K && !g_affine) return "q8k_q4k_no_affine";
        if (src0->type == GGML_TYPE_Q3_K && !g_group16) return "q8k_q3k_no_group16";
    } else if (src1->type != GGML_TYPE_F32) {
        return "src1_not_f32";
    }
    if (dst->type != GGML_TYPE_F32 || src1->ne[0] != src0->ne[0]) return "shape";
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return "not_contiguous";
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return "ne23";
    if (src1->ne[1] > 1) {
        if (!g_prefill_en) return "prefill_off";
        if (src0->type == GGML_TYPE_Q8_0 && !g_q8_batch) return "q8_batch_off";
        if (src0->ne[1] > 262144) return "prefill_m_range";
    }
    if (!valid_width(src0->type, src0->ne[0])) return "valid_width";
    if (src0->ne[1] < 16 || src0->ne[1] > 700000) return "m_range";
    return "?";
}

static const char *can_why_id(const struct ggml_tensor *src0,
                              const struct ggml_tensor *src1,
                              const struct ggml_tensor *ids,
                              const struct ggml_tensor *dst) {
    if (!g_moe_en) return "no_moe_env";
    if (!supported_weight(src0->type)) return "type_unsupported";
    if (src1->type != GGML_TYPE_F32) return "src1_not_f32";
    if (dst->type != GGML_TYPE_F32) return "dst_not_f32";
    if (!ids || ids->type != GGML_TYPE_I32) return "ids_not_i32";
    if (src0->ne[3] != 1 || src1->ne[3] != 1) return "ne3";
    if (!valid_width(src0->type, src0->ne[0])) return "valid_width";
    if (src0->ne[1] != dst->ne[0]) return "m_mismatch";
    if (src0->ne[1] < 16 || src0->ne[1] > 262144) return "m_range";
    return "?";
}

/* Pack n_batch (<= mb*32) tokens into HMX FP16 activation tiles [mb][kb] at dst.
 * ARM64 NEON vectorized: processes 2 tokens x 4 cols per step via vcvt_f16_f32 + vzip_f16!
 * Also computes block sums x_sum_out[b][blk] if x_sum_out != NULL (for Q4_K bias).
 */
static void pack_act_hmx_fp16(__fp16 *dst, const float *const *x_ptrs,
                              uint32_t n_batch, uint32_t mb,
                              uint32_t k_orig, uint32_t k_pad, float *x_sum_out, int q3) {
    const uint32_t kb = k_pad / 32U;
    const uint32_t nb_orig = k_orig / 32U;
    const uint32_t nb_pad = kb;
    const int cols = q3 ? 16 : 32;
    static const float z32[32] = { 0.0f };

    for (uint32_t mi = 0; mi < mb; mi++) {
        for (uint32_t ki = 0; ki < kb; ki++) {
            __fp16 *blk = dst + ((size_t)mi * kb + ki) * 1024ULL;
            if (ki >= nb_orig) {
                memset(blk, 0, 2048);
                if (x_sum_out) {
                    for (uint32_t r = 0; r < 32; r++) {
                        uint32_t tok = mi * 32 + r;
                        if (tok < n_batch) x_sum_out[(size_t)tok * nb_pad + ki] = 0.0f;
                    }
                }
                continue;
            }
            for (uint32_t r2 = 0; r2 < 32; r2 += 2) {
                uint32_t tok0 = mi * 32 + r2;
                uint32_t tok1 = tok0 + 1;
                __fp16 *drow = blk + (r2 >> 1) * 64U;
                if (tok0 >= n_batch) {
                    memset(drow, 0, 128);
                    continue;
                }
                const float *s0 = x_ptrs[tok0] + (size_t)ki * cols;
                const float *s1 = (tok1 < n_batch) ? (x_ptrs[tok1] + (size_t)ki * cols) : z32;
#if defined(__aarch64__)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                for (int c = 0; c < cols; c += 8) {
                    float32x4_t lo0 = vld1q_f32(s0 + c), hi0 = vld1q_f32(s0 + c + 4);
                    float32x4_t lo1 = vld1q_f32(s1 + c), hi1 = vld1q_f32(s1 + c + 4);
                    if (x_sum_out) {
                        acc0 = vaddq_f32(vaddq_f32(acc0, lo0), hi0);
                        acc1 = vaddq_f32(vaddq_f32(acc1, lo1), hi1);
                    }
                    float16x8x2_t h;
                    h.val[0] = vcvt_high_f16_f32(vcvt_f16_f32(lo0), hi0);
                    h.val[1] = vcvt_high_f16_f32(vcvt_f16_f32(lo1), hi1);
                    vst2q_f16(drow + c * 2, h);
                }
                if (x_sum_out) {
                    x_sum_out[(size_t)tok0 * nb_pad + ki] = vaddvq_f32(acc0);
                    if (tok1 < n_batch) x_sum_out[(size_t)tok1 * nb_pad + ki] = vaddvq_f32(acc1);
                }
#else
                float b0 = 0.0f, b1 = 0.0f;
                for (int c = 0; c < cols; c++) {
                    b0 += s0[c]; b1 += s1[c];
                    drow[2 * c]     = (__fp16)s0[c];
                    drow[2 * c + 1] = (__fp16)s1[c];
                }
                if (x_sum_out) {
                    x_sum_out[(size_t)tok0 * nb_pad + ki] = b0;
                    if (tok1 < n_batch) x_sum_out[(size_t)tok1 * nb_pad + ki] = b1;
                }
#endif
                if (q3) memset(drow + 32, 0, 64);
            }
        }
    }
}

/* Lazily repack Q4_SUPER weights into pre-transposed 640-byte Q4_HMX tiles (ZERO runtime transpose!). */
static int ensure_hmx_wgt(ocdsp_wgt_t *w) {
    if (w->hmx_slab_idx >= 0) return 0;
    if (w->hmx_slab_idx == -2) return -1;
    uint32_t nb = w->m >> 5;
    uint32_t kb = w->k_pad >> 5;
    size_t tile_bytes = w->affine ? 768 : 640;
    size_t total = (size_t)nb * kb * tile_bytes;
    int sidx = -1;
    size_t soff = 0;
    if (alloc_in_slab(total, &sidx, &soff) != 0) {
        w->hmx_slab_idx = -2;
        return -1;
    }
    const uint8_t *src_q4 = g_slabs[w->slab_idx].host_ptr + w->slab_off;
    uint8_t *dst_hmx = g_slabs[sidx].host_ptr + soff;
    const size_t row_q_bytes = w->k_pad >> (1 + w->compact);
    const size_t row_d_bytes = scale_count(w->k_pad) * sizeof(float);
    const size_t row_stride  = row_q_bytes + row_d_bytes * (1 + (w->affine && !w->shared_plane));

    for (uint32_t ni = 0; ni < nb; ni++) {
        for (uint32_t ki = 0; ki < kb; ki++) {
            uint8_t *tile = dst_hmx + ((size_t)ni * kb + ki) * tile_bytes;
            __fp16 *tile_d = (__fp16 *)tile;
            uint32_t ch = ki >> 5;
            uint32_t k_in_ch = ki & 31U;
            uint32_t sb = k_in_ch >> 3;
            uint32_t half = (k_in_ch >> 2) & 1U;
            uint32_t bi = k_in_ch & 3U;
            uint32_t g = sb * 2U + half;
            uint32_t d_lane = scale_lane(w->k_pad, g, bi);
            size_t sb_off = ((size_t)ch * 4U + sb) * 128ULL + (size_t)bi * 32ULL;
            uint32_t shift = half * 4U;
            if (w->compact) {
                d_lane = group16_lane(w->k_pad, k_in_ch);
                sb_off = ki / 16 * 128 + ki % 8 * 16;
                shift = ki & 8 ? 4 : 0;
            }

            const uint8_t *rq_ptrs[32];
            for (uint32_t c = 0; c < 32; c++) {
                const uint8_t *row_p = src_q4 + (size_t)(ni * 32U + c) * row_stride;
                rq_ptrs[c] = row_p + sb_off;
                float d_f32 = ((const float *)(row_p + row_q_bytes))[ch * 32U + d_lane];
                __fp16 d_h = (__fp16)d_f32;
                tile_d[2 * c]     = d_h;
                tile_d[2 * c + 1] = d_h;
                if (w->affine) {
                    const float *d = (const float *)(row_p + row_q_bytes);
                    float offset = w->shared_plane ? d[offset_lane512(ki)] : d[row_d_bytes/4 + ki];
                    tile_d[64 + 2*c] = tile_d[65 + 2*c] = (__fp16)offset;
                }
            }
            for (uint32_t q = 0; q < 4; q++) {
                uint8_t *dv = tile + tile_bytes - 512 + q * 128ULL;
                if (w->compact && q >= 2) {
                    memset(dv, 0x88, 128);
                    continue;
                }
                uint32_t k0 = (4U * q + 0U) * 2U;
                uint32_t k1 = (4U * q + 1U) * 2U;
                uint32_t k2 = (4U * q + 2U) * 2U;
                uint32_t k3 = (4U * q + 3U) * 2U;
                for (uint32_t c = 0; c < 32; c++) {
                    const uint8_t *rp = rq_ptrs[c];
                    for (uint32_t b = 0; b < 2; b++) {
                        uint32_t j = c * 2U + b;
                        uint8_t n0 = (rp[k0 + b] >> shift) & 0xFU;
                        uint8_t n1 = (rp[k1 + b] >> shift) & 0xFU;
                        uint8_t n2 = (rp[k2 + b] >> shift) & 0xFU;
                        uint8_t n3 = (rp[k3 + b] >> shift) & 0xFU;
                        dv[2 * j]     = (uint8_t)((n2 << 4) | n0);
                        dv[2 * j + 1] = (uint8_t)((n3 << 4) | n1);
                    }
                }
            }
        }
    }
    struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
    ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
    w->hmx_slab_idx = sidx;
    w->hmx_slab_off = soff;
    w->hmx_total_bytes = total;
    return 0;
}

#ifdef OPEN_CDSP_HMX_Q4_INT8
/* Lazily repack Q4_SUPER weights into 640-byte Q4->INT8 HMX tiles (0.625 B/weight):
 *   vec 0 (128 B): unsigned scale multiplier m_{r,b} = round(255 * |d_{r,b}| / D_row[r])
 *   vec 1..4 (512 B): 4 packed signed-nibble vectors for the 18-packet HVX unpacker. */
static int ensure_q4i8_wgt_ex(ocdsp_wgt_t *w, int pre_sidx, size_t pre_soff, int do_sync) {
    if (w->q4i8_slab_idx >= 0) return 0;
    if (w->q4i8_slab_idx == -2) return -1;
    int is_q3k = (w->src_type == GGML_TYPE_Q3_K);
    int is_q6k = (w->src_type == GGML_TYPE_Q6_K);
    uint32_t k_eff = (is_q3k || is_q6k) ? w->k_orig : w->k_pad;
    if ((!is_q3k && !is_q6k && (w->cmd_op != CMD_MATVEC_Q4_SUPER || w->compact || (k_eff & 127U))) ||
        (w->m & 31U) || (k_eff & 31U) || k_eff > 16384U || ((is_q3k || is_q6k) && (k_eff & 255U))) {
        w->q4i8_slab_idx = -2;
        return -1;
    }
    uint32_t nb = w->m >> 5;
    uint32_t kb = k_eff >> 5;
    uint32_t kg = k_eff >> 7;
    size_t total = is_q6k ? (size_t)nb * kb * 1152ULL
                 : is_q3k ? (size_t)nb * kb * 640ULL
                          : (size_t)nb * kg * 2176ULL;
    int need_bias = !is_q3k && !is_q6k && (w->affine || w->is_q4k || w->src_type == GGML_TYPE_Q4_0);
    size_t total_al  = (total + 127ULL) & ~127ULL;
    size_t rs_bytes  = ((size_t)w->m * sizeof(float) + 127ULL) & ~127ULL;
    size_t ws_bytes  = ((size_t)w->m * sizeof(int32_t) + 127ULL) & ~127ULL;
    size_t bs_bytes  = need_bias ? (((size_t)w->m * kb * sizeof(float) + 127ULL) & ~127ULL) : 0ULL;
    size_t alloc_sz  = total_al + rs_bytes + ws_bytes + bs_bytes;
    int sidx = pre_sidx;
    size_t soff = pre_soff;
    if (sidx < 0 && alloc_in_slab(alloc_sz, &sidx, &soff) != 0) {
        w->q4i8_slab_idx = -2;
        return -1;
    }
    size_t rs_off   = soff + total_al;
    size_t ws_off   = rs_off + rs_bytes;
    size_t bias_off = ws_off + ws_bytes;
    float   *row_scale = (float *)(g_slabs[sidx].host_ptr + rs_off);
    int32_t *wsum      = (int32_t *)(g_slabs[sidx].host_ptr + ws_off);
    float   *q4i8_bias = need_bias ? (float *)(g_slabs[sidx].host_ptr + bias_off) : NULL;
    memset(wsum, 0, (size_t)w->m * sizeof(int32_t));
    if (q4i8_bias) memset(q4i8_bias, 0, (size_t)w->m * kb * sizeof(float));
    w->q4i8_rs_off   = rs_off;
    w->q4i8_ws_off   = ws_off;
    w->q4i8_bias_off = need_bias ? bias_off : 0;
    uint8_t *dst_q4i8 = g_slabs[sidx].host_ptr + soff;
    if (is_q6k) {
        const uint8_t *src_q6 = (const uint8_t *)w->src_key;
        const uint32_t nsb = k_eff >> 8;
        for (uint32_t ni = 0; ni < nb; ni++) {
            float d_max[32];
            for (uint32_t c = 0; c < 32; c++) {
                float dm = 0.0f;
                const uint8_t *rptr = src_q6 + (size_t)(ni * 32U + c) * w->src_stride;
                for (uint32_t sb = 0; sb < nsb; sb++) {
                    const uint8_t *blk = rptr + (size_t)sb * 210ULL;
                    ggml_fp16_t half;
                    memcpy(&half, blk + 208, 2);
                    float d_sb = GGML_FP16_TO_FP32(half);
                    for (int g = 0; g < 16; g++) {
                        float da = fabsf(d_sb * (float)(int8_t)blk[192 + g]);
                        if (da > dm) dm = da;
                    }
                }
                if (dm < 1e-12f) dm = 1.0f;
                d_max[c] = dm;
                row_scale[ni * 32U + c] = dm / 255.0f;
            }
            for (uint32_t ki = 0; ki < kb; ki++) {
                uint8_t *tile = dst_q4i8 + ((size_t)ni * kb + ki) * 1152ULL;
                uint8_t *v_mb = tile;
                uint32_t sb = ki >> 3;
                unsigned g_lo = (ki & 7U) * 2U;
                unsigned g_hi = g_lo + 1U;
                for (uint32_t c = 0; c < 32; c++) {
                    const uint8_t *blk = src_q6 + (size_t)(ni * 32U + c) * w->src_stride + (size_t)sb * 210ULL;
                    ggml_fp16_t half;
                    memcpy(&half, blk + 208, 2);
                    float d_sb = GGML_FP16_TO_FP32(half);
                    float dlo = d_sb * (float)(int8_t)blk[192 + g_lo];
                    float dhi = d_sb * (float)(int8_t)blk[192 + g_hi];
                    int neg_lo = dlo < 0.0f, neg_hi = dhi < 0.0f;
                    int mlo_i = (int)lroundf(255.0f * fabsf(dlo) / d_max[c]);
                    int mhi_i = (int)lroundf(255.0f * fabsf(dhi) / d_max[c]);
                    if (mlo_i < 0) mlo_i = 0; else if (mlo_i > 255) mlo_i = 255;
                    if (mhi_i < 0) mhi_i = 0; else if (mhi_i > 255) mhi_i = 255;
                    uint8_t mlo = (uint8_t)mlo_i, mhi = (uint8_t)mhi_i;
                    v_mb[c * 4 + 0] = mlo;
                    v_mb[c * 4 + 1] = 0;
                    v_mb[c * 4 + 2] = mhi;
                    v_mb[c * 4 + 3] = 0;

                    int32_t acc = 0;
                    for (unsigned h = 0; h < 2; h++) {
                        unsigned b = h ? g_hi : g_lo;
                        int neg = h ? neg_hi : neg_lo;
                        int32_t mb = h ? (int32_t)mhi : (int32_t)mlo;
                        unsigned part = b / 8U, band = (b / 2U) % 4U;
                        for (unsigned g = 0; g < 4; g++) {
                            uint8_t *vq = tile + 128 + (h * 4U + g) * 128U;
                            for (unsigned e = 0; e < 4; e++) {
                                unsigned j = g * 4U + e;
                                unsigned idx = (b % 2U) * 16U + j;
                                int low  = (blk[part * 64U + (band % 2U) * 32U + idx] >> ((band / 2U) * 4U)) & 15;
                                int high = (blk[128U + part * 32U + idx] >> (band * 2U)) & 3;
                                int q = low + high * 16 - 32;
                                if (neg) q = -q;
                                vq[c * 4U + e] = (uint8_t)(q + 32);
                                acc += mb * q;
                            }
                        }
                    }
                    wsum[ni * 32U + c] += acc;
                }
            }
        }
        if (do_sync) {
            struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
            ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
        }
        w->q4i8_slab_idx    = sidx;
        w->q4i8_slab_off    = soff;
        w->q4i8_total_bytes = total;
        w->q4i8_row_scale   = row_scale;
        w->q4i8_wsum        = wsum;
        w->q4i8_bias        = NULL;
        w->q4i8_group16     = 0;
        w->q4i8_q6          = 1;
        return 0;
    }
    if (is_q3k) {
        const uint8_t *src_q3 = (const uint8_t *)w->src_key;
        const uint32_t nsb = k_eff >> 8;
        for (uint32_t ni = 0; ni < nb; ni++) {
            float d_max[32];
            for (uint32_t c = 0; c < 32; c++) {
                float dm = 0.0f;
                const uint8_t *rptr = src_q3 + (size_t)(ni * 32U + c) * w->src_stride;
                for (uint32_t sb = 0; sb < nsb; sb++) {
                    const uint8_t *blk = rptr + (size_t)sb * 110ULL;
                    uint8_t codes[16];
                    float d;
                    for (int g = 0; g < 16; g++) {
                        ocdsp_q3_block(blk, g, codes, &d);
                        float da = fabsf(d);
                        if (da > dm) dm = da;
                    }
                }
                if (dm < 1e-12f) dm = 1.0f;
                d_max[c] = dm;
                row_scale[ni * 32U + c] = dm / 255.0f;
            }
            for (uint32_t ki = 0; ki < kb; ki++) {
                uint8_t *tile = dst_q4i8 + ((size_t)ni * kb + ki) * 640ULL;
                uint8_t *v_mb = tile;
                uint32_t sb = ki >> 3;
                int g_lo = (int)((ki & 7U) * 2U);
                int g_hi = g_lo + 1;
                for (uint32_t c = 0; c < 32; c++) {
                    const uint8_t *blk = src_q3 + (size_t)(ni * 32U + c) * w->src_stride + (size_t)sb * 110ULL;
                    uint8_t clo[16], chi[16];
                    float dlo, dhi;
                    ocdsp_q3_block(blk, g_lo, clo, &dlo);
                    ocdsp_q3_block(blk, g_hi, chi, &dhi);
                    int neg_lo = dlo < 0.0f, neg_hi = dhi < 0.0f;
                    int mlo_i = (int)lroundf(255.0f * fabsf(dlo) / d_max[c]);
                    int mhi_i = (int)lroundf(255.0f * fabsf(dhi) / d_max[c]);
                    if (mlo_i < 0) mlo_i = 0; else if (mlo_i > 255) mlo_i = 255;
                    if (mhi_i < 0) mhi_i = 0; else if (mhi_i > 255) mhi_i = 255;
                    uint8_t mlo = (uint8_t)mlo_i, mhi = (uint8_t)mhi_i;
                    v_mb[c * 4 + 0] = mlo;
                    v_mb[c * 4 + 1] = 0;
                    v_mb[c * 4 + 2] = mhi;
                    v_mb[c * 4 + 3] = 0;

                    int32_t acc = 0;
                    for (uint32_t qv = 0; qv < 4; qv++) {
                        uint8_t *vq = tile + 128 + qv * 128;
                        const uint8_t *cg = (qv < 2) ? clo : chi;
                        int neg = (qv < 2) ? neg_lo : neg_hi;
                        int32_t mb = (qv < 2) ? (int32_t)mlo : (int32_t)mhi;
                        uint32_t base = (qv & 1U) * 8U;
                        for (uint32_t b = 0; b < 4; b++) {
                            int8_t q_lo = (int8_t)cg[base + b] - 8;
                            int8_t q_hi = (int8_t)cg[base + 4 + b] - 8;
                            if (neg) {
                                q_lo = (int8_t)(-q_lo);
                                q_hi = (int8_t)(-q_hi);
                            }
                            vq[c * 4 + b] = (uint8_t)(((q_lo + 8) & 0x0F) | (((q_hi + 8) & 0x0F) << 4));
                            acc += mb * ((int32_t)q_lo + (int32_t)q_hi);
                        }
                    }
                    wsum[ni * 32U + c] += acc;
                }
            }
        }
        if (do_sync) {
            struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
            ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
        }
        w->q4i8_slab_idx    = sidx;
        w->q4i8_slab_off    = soff;
        w->q4i8_total_bytes = total;
        w->q4i8_row_scale   = row_scale;
        w->q4i8_wsum        = wsum;
        w->q4i8_bias        = NULL;
        w->q4i8_group16     = 1;
        return 0;
    }
    /* Direct GGUF -> 2176B (0.531 B/w) repacking for Q4_0 and Q4_K (works even when w->slab_idx < 0!). */
    if (w->src_type == GGML_TYPE_Q4_0 || w->src_type == GGML_TYPE_Q4_K) {
        const uint8_t *src_raw = (const uint8_t *)w->src_key;
        int is_k = (w->src_type == GGML_TYPE_Q4_K);
        for (uint32_t ni = 0; ni < nb; ni++) {
            float d_max[32];
            for (uint32_t c = 0; c < 32; c++) {
                float dm = 0.0f;
                const uint8_t *rp = src_raw + (size_t)(ni * 32U + c) * w->src_stride;
                if (is_k) {
                    const ocdsp_block_q4_K *sbs = (const ocdsp_block_q4_K *)rp;
                    uint32_t nsb = k_eff >> 8;
                    for (uint32_t sb = 0; sb < nsb; sb++) {
                        float d_sb = GGML_FP16_TO_FP32(sbs[sb].d);
                        for (int j = 0; j < 8; j++) {
                            uint8_t sc, mn;
                            get_q4k_scale_min(j, sbs[sb].scales, &sc, &mn);
                            float da = fabsf(d_sb * (float)sc);
                            if (da > dm) dm = da;
                        }
                    }
                } else {
                    const ocdsp_block_q4_0 *blks = (const ocdsp_block_q4_0 *)rp;
                    for (uint32_t ki = 0; ki < kb; ki++) {
                        float da = fabsf(GGML_FP16_TO_FP32(blks[ki].d));
                        if (da > dm) dm = da;
                    }
                }
                if (dm < 1e-12f) dm = 1.0f;
                d_max[c] = dm;
                row_scale[ni * 32U + c] = dm / 255.0f;
            }
            for (uint32_t g = 0; g < kg; g++) {
                uint8_t *grp = dst_q4i8 + ((size_t)ni * kg + g) * 2176ULL;
                uint8_t *v_mb = grp;
                for (uint32_t sub = 0; sub < 4; sub++) {
                    uint32_t ki = g * 4U + sub;
                    uint8_t *qbase = grp + 128 + (size_t)sub * 512ULL;
                    for (uint32_t c = 0; c < 32; c++) {
                        const uint8_t *rp = src_raw + (size_t)(ni * 32U + c) * w->src_stride;
                        float d_f32 = 0.0f, offset = 0.0f;
                        const ocdsp_block_q4_0 *b0 = NULL;
                        const ocdsp_block_q4_K *bk = NULL;
                        uint32_t j_k = ki & 7U;
                        if (is_k) {
                            bk = &((const ocdsp_block_q4_K *)rp)[ki >> 3];
                            uint8_t sc, mn;
                            get_q4k_scale_min((int)j_k, bk->scales, &sc, &mn);
                            d_f32 = GGML_FP16_TO_FP32(bk->d) * (float)sc;
                            offset = 8.0f * d_f32 - GGML_FP16_TO_FP32(bk->dmin) * (float)mn;
                        } else {
                            b0 = &((const ocdsp_block_q4_0 *)rp)[ki];
                            d_f32 = GGML_FP16_TO_FP32(b0->d);
                        }
                        int neg = d_f32 < 0.0f;
                        float d_abs = neg ? -d_f32 : d_f32;
                        int mb_i = (int)lroundf(255.0f * d_abs / d_max[c]);
                        if (mb_i < 0) mb_i = 0; else if (mb_i > 255) mb_i = 255;
                        uint8_t mb = (uint8_t)mb_i;
                        v_mb[c * 4 + sub] = mb;
                        // Negative Q4_0 scales are common. Negating -8 overflows
                        // signed INT4. Complement the nibble and restore one
                        // quantized scale via the existing block-sum correction.
                        if (neg) offset += (float)mb * row_scale[ni * 32U + c];

                        int32_t acc = 0;
                        for (uint32_t qv = 0; qv < 4; qv++) {
                            uint8_t *vq = qbase + qv * 128;
                            for (uint32_t b = 0; b < 4; b++) {
                                int e_lo = (int)(8 * qv + b);
                                int e_hi = (int)(8 * qv + 4 + b);
                                uint8_t n_lo, n_hi;
                                if (is_k) {
                                    uint8_t ql = bk->qs[(j_k >> 1) * 32 + e_lo];
                                    uint8_t qh = bk->qs[(j_k >> 1) * 32 + e_hi];
                                    n_lo = (j_k & 1U) ? (ql >> 4) : (ql & 0x0FU);
                                    n_hi = (j_k & 1U) ? (qh >> 4) : (qh & 0x0FU);
                                } else {
                                    n_lo = get_q4_nibble(b0, e_lo);
                                    n_hi = get_q4_nibble(b0, e_hi);
                                }
                                int8_t q_lo = (int8_t)n_lo - 8;
                                int8_t q_hi = (int8_t)n_hi - 8;
                                if (neg) {
                                    q_lo = (int8_t)(-1 - q_lo);
                                    q_hi = (int8_t)(-1 - q_hi);
                                }
                                vq[c * 4 + b] = (uint8_t)(((q_lo + 8) & 0x0F) | (((q_hi + 8) & 0x0F) << 4));
                                acc += (int32_t)mb * ((int32_t)q_lo + (int32_t)q_hi);
                            }
                        }
                        wsum[ni * 32U + c] += acc;
                        if (q4i8_bias) q4i8_bias[(size_t)(ni * 32U + c) * kb + ki] = offset;
                    }
                }
            }
        }
        if (do_sync) {
            struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
            ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
        }
        w->q4i8_slab_idx    = sidx;
        w->q4i8_slab_off    = soff;
        w->q4i8_total_bytes = total;
        w->q4i8_row_scale   = row_scale;
        w->q4i8_wsum        = wsum;
        w->q4i8_bias        = q4i8_bias;
        return 0;
    }
    const uint8_t *src_q4 = g_slabs[w->slab_idx].host_ptr + w->slab_off;
    const size_t row_q_bytes = w->k_pad >> 1;
    const size_t row_d_bytes = scale_count(w->k_pad) * sizeof(float);
    const size_t row_stride  = row_q_bytes + row_d_bytes * (1 + (w->affine && !w->shared_plane));

    for (uint32_t ni = 0; ni < nb; ni++) {
        float d_max[32];
        for (uint32_t c = 0; c < 32; c++) d_max[c] = 0.0f;
        for (uint32_t ki = 0; ki < kb; ki++) {
            uint32_t ch = ki >> 5, k_in_ch = ki & 31U;
            uint32_t sb = k_in_ch >> 3, half = (k_in_ch >> 2) & 1U, bi = k_in_ch & 3U;
            uint32_t d_lane = scale_lane(w->k_pad, sb * 2U + half, bi);
            for (uint32_t c = 0; c < 32; c++) {
                const uint8_t *row_p = src_q4 + (size_t)(ni * 32U + c) * row_stride;
                float d_abs = fabsf(((const float *)(row_p + row_q_bytes))[ch * 32U + d_lane]);
                if (d_abs > d_max[c]) d_max[c] = d_abs;
            }
        }
        for (uint32_t c = 0; c < 32; c++) {
            if (d_max[c] < 1e-12f) d_max[c] = 1.0f;
            row_scale[ni * 32U + c] = d_max[c] / 255.0f;
        }
        for (uint32_t g = 0; g < kg; g++) {
            uint8_t *grp = dst_q4i8 + ((size_t)ni * kg + g) * 2176ULL;
            uint8_t *v_mb = grp;
            for (uint32_t sub = 0; sub < 4; sub++) {
                uint32_t ki = g * 4U + sub;
                uint8_t *qbase = grp + 128 + (size_t)sub * 512ULL;
                uint32_t ch = ki >> 5, k_in_ch = ki & 31U;
                uint32_t sb = k_in_ch >> 3, half = (k_in_ch >> 2) & 1U, bi = k_in_ch & 3U;
                uint32_t d_lane = scale_lane(w->k_pad, sb * 2U + half, bi);
                size_t sb_off = ((size_t)ch * 4U + sb) * 128ULL + (size_t)bi * 32ULL;
                uint32_t shift = half * 4U;

                for (uint32_t c = 0; c < 32; c++) {
                    const uint8_t *row_p = src_q4 + (size_t)(ni * 32U + c) * row_stride;
                    const uint8_t *rp = row_p + sb_off;
                    float d_f32 = ((const float *)(row_p + row_q_bytes))[ch * 32U + d_lane];
                    int neg = d_f32 < 0.0f;
                    float d_abs = neg ? -d_f32 : d_f32;
                    int mb_i = (int)lroundf(255.0f * d_abs / d_max[c]);
                    if (mb_i < 0) mb_i = 0;
                    if (mb_i > 255) mb_i = 255;
                    uint8_t mb = (uint8_t)mb_i;
                    v_mb[c * 4 + sub] = mb;

                    int32_t acc = 0;
                    for (uint32_t qv = 0; qv < 4; qv++) {
                        uint8_t *vq = qbase + qv * 128;
                        for (uint32_t b = 0; b < 4; b++) {
                            int8_t q_lo = (int8_t)((rp[8 * qv + b] >> shift) & 0xFU) - 8;
                            int8_t q_hi = (int8_t)((rp[8 * qv + 4 + b] >> shift) & 0xFU) - 8;
                            if (neg) {
                                q_lo = (q_lo == -8) ? 7 : (int8_t)(-q_lo);
                                q_hi = (q_hi == -8) ? 7 : (int8_t)(-q_hi);
                            }
                            vq[c * 4 + b] = (uint8_t)(((q_lo + 8) & 0x0F) | (((q_hi + 8) & 0x0F) << 4));
                            acc += (int32_t)mb * ((int32_t)q_lo + (int32_t)q_hi);
                        }
                    }
                    wsum[ni * 32U + c] += acc;
                    if (q4i8_bias) {
                        const float *d = (const float *)(row_p + row_q_bytes);
                        float offset = w->affine
                            ? (w->shared_plane ? d[offset_lane512(ki)] : d[row_d_bytes / 4 + ki])
                            : w->w_bias[(size_t)(ni * 32U + c) * (row_d_bytes / 4) + ki];
                        q4i8_bias[(size_t)(ni * 32U + c) * kb + ki] = offset;
                    }
                }
            }
        }
    }
    if (do_sync) {
        struct open_cdsp_sync_req sreq = { g_slabs[sidx].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
        ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
    }
    w->q4i8_slab_idx    = sidx;
    w->q4i8_slab_off    = soff;
    w->q4i8_total_bytes = total;
    w->q4i8_row_scale   = row_scale;
    w->q4i8_wsum        = wsum;
    w->q4i8_bias        = q4i8_bias;
    return 0;
}

static int ensure_q4i8_wgt(ocdsp_wgt_t *w) {
    return ensure_q4i8_wgt_ex(w, -1, 0, 1);
}

/* OPEN_CDSP_PRECACHE=1: 8-thread parallel pre-repack of all MoE experts of a 3D tensor
 * on first touch, with 1 SYNC_BUF per 64 MB slab instead of per-expert lazy repacking. */
struct precache_task {
    ocdsp_wgt_t *w;
    int          sidx;
    size_t       soff;
};
struct precache_warg {
    struct precache_task *tasks;
    int count;
    int tid;
    int nth;
};
static void *precache_worker(void *arg) {
    struct precache_warg *wa = (struct precache_warg *)arg;
    for (int i = wa->tid; i < wa->count; i += wa->nth) {
        ensure_q4i8_wgt_ex(wa->tasks[i].w, wa->tasks[i].sidx, wa->tasks[i].soff, 0);
    }
    return NULL;
}

static void precache_moe_tensor(const struct ggml_tensor *src0) {
    static const void *seen[512];
    static int n_seen = 0;
    if (!g_precache || !g_q4_int8 || !g_api || !src0 || src0->ne[2] <= 1) return;
#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
    if (direct_enabled && src0->type == GGML_TYPE_Q4_0) return;
#endif
    for (int i = 0; i < n_seen; i++) {
        if (seen[i] == src0->data) return;
    }
    if (n_seen < 512) seen[n_seen++] = src0->data;

    enum ggml_type type = src0->type;
    uint32_t m = (uint32_t)src0->ne[1];
    uint32_t k = (uint32_t)src0->ne[0];
    int n_exp = (int)src0->ne[2];
    int is_q3k = (type == GGML_TYPE_Q3_K);
    int is_q6k = (type == GGML_TYPE_Q6_K);
    int is_q4k = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_1);
    if ((type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q4_K && !is_q3k && !is_q6k) ||
        (m & 31U) || (k & 127U) || k > 16384U || ((is_q3k || is_q6k) && (k & 255U)))
        return;

    uint32_t nb = m >> 5, kb = k >> 5, kg = k >> 7;
    size_t total = is_q6k ? (size_t)nb * kb * 1152ULL
                 : is_q3k ? (size_t)nb * kb * 640ULL
                          : (size_t)nb * kg * 2176ULL;
    int need_bias = !is_q3k && !is_q6k && (is_q4k || type == GGML_TYPE_Q4_0);
    size_t total_al  = (total + 127ULL) & ~127ULL;
    size_t rs_bytes  = ((size_t)m * sizeof(float) + 127ULL) & ~127ULL;
    size_t ws_bytes  = ((size_t)m * sizeof(int32_t) + 127ULL) & ~127ULL;
    size_t bs_bytes  = need_bias ? (((size_t)m * kb * sizeof(float) + 127ULL) & ~127ULL) : 0ULL;
    size_t alloc_sz  = total_al + rs_bytes + ws_bytes + bs_bytes;
    struct precache_task *tasks = (struct precache_task *)malloc((size_t)n_exp * sizeof(*tasks));
    if (!tasks) return;
    uint8_t touched[MAX_SLABS];
    memset(touched, 0, sizeof(touched));
    int count = 0;

    for (int e = 0; e < n_exp; e++) {
        if (g_num_wgts >= MAX_WGT_CACHE) break;
        if ((e & 31) == 0 && get_mem_available_bytes() < (4ULL << 30)) break;
        const void *ptr = (const char *)src0->data + (size_t)e * src0->nb[2];
        uint32_t slot = wgt_hash_key(ptr, m, k);
        int found = 0;
        for (uint32_t probe = 0; probe < WGT_HT_SIZE; probe++) {
            int32_t entry = g_wgt_ht[(slot + probe) & WGT_HT_MASK];
            if (entry == 0) break;
            ocdsp_wgt_t *cand = &g_wgts[entry - 1];
            if (cand->src_key == ptr && cand->src_type == type &&
                cand->src_stride == src0->nb[1] && cand->m == m && cand->k_orig == k) {
                found = 1;
                break;
            }
        }
        if (found) continue;
        int sidx = -1;
        size_t soff = 0;
        if (alloc_in_slab(alloc_sz, &sidx, &soff) != 0) break;
        int idx = g_num_wgts++;
        ocdsp_wgt_t *w = &g_wgts[idx];
        memset(w, 0, sizeof(*w));
        w->src_key       = ptr;
        w->src_type      = type;
        w->src_stride    = src0->nb[1];
        w->slab_idx      = -1;
        w->m             = m;
        w->k_orig        = k;
        w->k_pad         = k;
        w->cmd_op        = CMD_MATVEC_Q4_SUPER;
        w->is_q4k        = is_q4k;
        w->affine        = is_q4k && g_affine;
        w->group16       = is_q3k;
        w->compact       = is_q3k;
        w->hmx_slab_idx  = -2;
        w->q4i8_slab_idx = -1;
        for (uint32_t probe = 0; probe < WGT_HT_SIZE; probe++) {
            uint32_t p = (slot + probe) & WGT_HT_MASK;
            if (g_wgt_ht[p] == 0) { g_wgt_ht[p] = idx + 1; break; }
        }
        touched[sidx] = 1;
        tasks[count++] = (struct precache_task){ w, sidx, soff };
    }

    if (count > 0) {
        int nth = count < 8 ? count : 8;
        pthread_t th[8];
        struct precache_warg wa[8];
        for (int t = 1; t < nth; t++) {
            wa[t] = (struct precache_warg){ tasks, count, t, nth };
            pthread_create(&th[t], NULL, precache_worker, &wa[t]);
        }
        wa[0] = (struct precache_warg){ tasks, count, 0, nth };
        precache_worker(&wa[0]);
        for (int t = 1; t < nth; t++) pthread_join(th[t], NULL);
        for (int s = 0; s < g_num_slabs; s++) {
            if (touched[s]) {
                struct open_cdsp_sync_req sreq = { g_slabs[s].handle, OPEN_CDSP_SYNC_FOR_DEVICE };
                ioctl(g_fd, OPEN_CDSP_IOC_SYNC_BUF, &sreq);
            }
        }
    }
    free(tasks);
}

static int use_q4i8_decode(ocdsp_wgt_t *w) {
    return g_q4_int8 && g_api && ensure_q4i8_wgt(w) == 0;
}

static void pack_act_u8(uint8_t *dst, const float *x, uint32_t k_orig, uint32_t k_pad,
                        float *out_min, float *out_scale) {
    float32x4_t vmin = vdupq_n_f32(x[0]);
    float32x4_t vmax = vmin;
    uint32_t i = 0;
    for (; i + 4 <= k_orig; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        vmin = vminq_f32(vmin, v);
        vmax = vmaxq_f32(vmax, v);
    }
    float x_min = vminvq_f32(vmin);
    float x_max = vmaxvq_f32(vmax);
    for (; i < k_orig; i++) {
        if (x[i] < x_min) x_min = x[i];
        if (x[i] > x_max) x_max = x[i];
    }
    float span = x_max - x_min;
    float x_scale = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
    float inv_scale = (span > 1e-12f) ? (255.0f / span) : 0.0f;
    /* Signed i8 activations s = u8 - 128 in [-128..+127]: x ~= (x_min + 128*x_scale) + x_scale * s */
    *out_min = x_min + 128.0f * x_scale;
    *out_scale = x_scale;

    float32x4_t v_min = vdupq_n_f32(x_min);
    float32x4_t v_inv = vdupq_n_f32(inv_scale);
    float32x4_t v_zero = vdupq_n_f32(0.0f);
    float32x4_t v_255 = vdupq_n_f32(255.0f);
    int32x4_t v_128 = vdupq_n_s32(128);
    uint32_t kb = k_pad >> 5;
    for (uint32_t ki = 0; ki < kb; ki++) {
        uint8_t *blk = dst + (size_t)ki * 40ULL;
        int8_t *sb = (int8_t *)blk;
        uint32_t col = ki << 5;
        int32_t sum_lo = 0, sum_hi = 0;
        if (col + 32 <= k_orig) {
            for (uint32_t g = 0; g < 8; g++) {
                float32x4_t vf = vmulq_f32(vsubq_f32(vld1q_f32(x + col + g * 4), v_min), v_inv);
                vf = vminq_f32(v_255, vmaxq_f32(v_zero, vf));
                int32x4_t vs = vsubq_s32(vreinterpretq_s32_u32(vcvtnq_u32_f32(vf)), v_128);
                int32_t s4 = vaddvq_s32(vs);
                if (g < 4) sum_lo += s4; else sum_hi += s4;
                sb[g * 4 + 0] = (int8_t)vgetq_lane_s32(vs, 0);
                sb[g * 4 + 1] = (int8_t)vgetq_lane_s32(vs, 1);
                sb[g * 4 + 2] = (int8_t)vgetq_lane_s32(vs, 2);
                sb[g * 4 + 3] = (int8_t)vgetq_lane_s32(vs, 3);
            }
        } else {
            for (uint32_t e = 0; e < 32; e++) {
                int8_t s = 0;
                if (col + e < k_orig) {
                    int q = (int)lroundf((x[col + e] - x_min) * inv_scale);
                    if (q < 0) q = 0; else if (q > 255) q = 255;
                    s = (int8_t)(q - 128);
                }
                sb[e] = s;
                if (e < 16) sum_lo += s; else sum_hi += s;
            }
        }
        int32_t *bp = (int32_t *)(blk + 32);
        bp[0] = -8 * sum_lo;
        bp[1] = -8 * sum_hi;
    }
}

static void unpack_q4i8_y(float *y, const int32_t *y_i32, const ocdsp_wgt_t *w,
                          uint32_t m_rows, float x_min, float x_scale) {
    float32x4_t v_xs = vdupq_n_f32(x_scale);
    float32x4_t v_xm = vdupq_n_f32(x_min);
    uint32_t r = 0;
    for (; r + 4 <= m_rows; r += 4) {
        float32x4_t vy = vcvtq_f32_s32(vld1q_s32(y_i32 + r));
        float32x4_t vw = vcvtq_f32_s32(vld1q_s32(w->q4i8_wsum + r));
        float32x4_t vs = vld1q_f32(w->q4i8_row_scale + r);
        float32x4_t res = vmulq_f32(vfmaq_f32(vmulq_f32(vy, v_xs), vw, v_xm), vs);
        vst1q_f32(y + r, res);
    }
    for (; r < m_rows; r++) {
        y[r] = (x_scale * (float)y_i32[r] + x_min * (float)w->q4i8_wsum[r]) * w->q4i8_row_scale[r];
    }
}

static void compute_x_block_sums(float *x_sum, const float *x, uint32_t k_orig, uint32_t k_pad) {
    uint32_t kb = k_pad >> 5;
    for (uint32_t ki = 0; ki < kb; ki++) {
        uint32_t col = ki << 5;
        if (col + 32 <= k_orig) {
            const float *p = x + col;
            float32x4_t a0 = vaddq_f32(vld1q_f32(p + 0),  vld1q_f32(p + 4));
            float32x4_t a1 = vaddq_f32(vld1q_f32(p + 8),  vld1q_f32(p + 12));
            float32x4_t a2 = vaddq_f32(vld1q_f32(p + 16), vld1q_f32(p + 20));
            float32x4_t a3 = vaddq_f32(vld1q_f32(p + 24), vld1q_f32(p + 28));
            x_sum[ki] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        } else {
            float s = 0.0f;
            for (uint32_t e = 0; e < 32 && col + e < k_orig; e++) s += x[col + e];
            x_sum[ki] = s;
        }
    }
}

static void add_q4i8_bias(float *y, const ocdsp_wgt_t *w, uint32_t m_rows, const float *x_sum) {
    uint32_t kb = w->k_pad >> 5;
    for (uint32_t r = 0; r < m_rows; r++) {
        const float *wb = w->q4i8_bias + (size_t)r * kb;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 4 <= kb; j += 4)
            acc = vfmaq_f32(acc, vld1q_f32(wb + j), vld1q_f32(x_sum + j));
        float s = vaddvq_f32(acc);
        for (; j < kb; j++) s += wb[j] * x_sum[j];
        y[r] += s;
    }
}

static int run_q4i8_rows(ocdsp_wgt_t *w, const float *x, float *y, uint32_t m_rows) {
    float x_min, x_scale;
    float x_sum[512];
    struct timespec t0, t1, t2, t3, t4;
    uint32_t q4k = (w->q4i8_group16 || w->q4i8_q6) ? w->k_orig : w->k_pad;
    if (profile_hmx || profile_shapes) clock_gettime(CLOCK_MONOTONIC, &t0);
    pack_act_u8(g_arena + CDSP_X_OFF, x, w->k_orig, q4k, &x_min, &x_scale);
    if (w->q4i8_bias) compute_x_block_sums(x_sum, x, w->k_orig, q4k);
    if (profile_hmx || profile_shapes) clock_gettime(CLOCK_MONOTONIC, &t1);
    struct open_cdsp_matmul req = {
        .format = OPEN_CDSP_HMX_Q4_INT8,
        .m = m_rows, .k = q4k, .n = 1,
        .weight_handle = g_slabs[w->q4i8_slab_idx].handle,
        .weight_offset = w->q4i8_slab_off,
        .flags = w->q4i8_q6 ? OPEN_CDSP_MATMUL_Q6_U8
               : (w->q4i8_group16 ? OPEN_CDSP_MATMUL_GROUP16 : 0),
        .x_offset = CDSP_X_OFF, .y_offset = CDSP_Y_OFF,
    };
    if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL, &req)) return -1;
    if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &t2);
    if (profile_shapes)
        record_shape(w, &req, &t1, (uint64_t)w->q4i8_total_bytes * m_rows / w->m);
    unpack_q4i8_y(y, (const int32_t *)(g_arena + CDSP_Y_OFF), w, m_rows, x_min, x_scale);
    if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &t3);
    if (w->q4i8_bias) add_q4i8_bias(y, w, m_rows, x_sum);
    if (profile_hmx) {
        clock_gettime(CLOCK_MONOTONIC, &t4);
        q4i8_prof_calls++;
        q4i8_pack_ns   += elapsed_ns(t0, t1);
        q4i8_ioctl_ns  += elapsed_ns(t1, t2);
        q4i8_unpack_ns += elapsed_ns(t2, t3);
        q4i8_bias_ns   += elapsed_ns(t3, t4);
        q4i8_dsp_cyc   += req.cycles;
    }
    decode_q4i8++;
    g_stat_bytes += (uint64_t)w->q4i8_total_bytes * m_rows / w->m;
    return 0;
}

static int run_q4i8_n2(ocdsp_wgt_t *w, const float *x0, const float *x1,
                       float *y0, float *y1) {
    float xmin0, xs0, xmin1, xs1;
    float xsum0[512], xsum1[512];
    uint32_t q4k = w->q4i8_group16 ? w->k_orig : w->k_pad;
    uint32_t x_stride = (((q4k >> 5) * 40U) + 127U) & ~127U;
    pack_act_u8(g_arena + CDSP_X_OFF, x0, w->k_orig, q4k, &xmin0, &xs0);
    pack_act_u8(g_arena + CDSP_X_OFF + x_stride, x1, w->k_orig, q4k, &xmin1, &xs1);
    if (w->q4i8_bias) {
        compute_x_block_sums(xsum0, x0, w->k_orig, q4k);
        compute_x_block_sums(xsum1, x1, w->k_orig, q4k);
    }
    struct open_cdsp_matmul req = {
        .format = OPEN_CDSP_HMX_Q4_INT8,
        .m = w->m, .k = q4k, .n = 2,
        .weight_handle = g_slabs[w->q4i8_slab_idx].handle,
        .weight_offset = w->q4i8_slab_off,
        .flags = w->q4i8_group16 ? OPEN_CDSP_MATMUL_GROUP16 : 0,
        .x_offset = CDSP_X_OFF, .y_offset = CDSP_Y_OFF,
    };
    if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL, &req)) return -1;
    unpack_q4i8_y(y0, (const int32_t *)(g_arena + CDSP_Y_OFF), w, w->m, xmin0, xs0);
    unpack_q4i8_y(y1, (const int32_t *)(g_arena + CDSP_Y_OFF + (size_t)w->m * 4ULL), w, w->m, xmin1, xs1);
    if (w->q4i8_bias) {
        add_q4i8_bias(y0, w, w->m, xsum0);
        add_q4i8_bias(y1, w, w->m, xsum1);
    }
    decode_q4i8++;
    g_stat_bytes += w->q4i8_total_bytes;
    return 0;
}

static inline uint8x8_t neon_quant_8u8(const float *x, float32x4_t vmin, float32x4_t vinv) {
    float32x4_t z = vdupq_n_f32(0.0f), c255 = vdupq_n_f32(255.0f);
    float32x4_t f0 = vminq_f32(c255, vmaxq_f32(z, vmulq_f32(vsubq_f32(vld1q_f32(x),     vmin), vinv)));
    float32x4_t f1 = vminq_f32(c255, vmaxq_f32(z, vmulq_f32(vsubq_f32(vld1q_f32(x + 4), vmin), vinv)));
    uint16x8_t u16 = vcombine_u16(vmovn_u32(vcvtnq_u32_f32(f0)), vmovn_u32(vcvtnq_u32_f32(f1)));
    return vmovn_u16(u16);
}

static void pack_act_hmx_u8(uint8_t *dst, const float *const *x_ptrs, uint32_t n_tok,
                            uint32_t k_orig, uint32_t k_pad,
                            float *out_min, float *out_scale) {
    uint32_t kb = k_pad >> 5;
    float invs[64];
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *x = x_ptrs[t];
        float32x4_t vmin = vdupq_n_f32(x[0]), vmax = vmin;
        uint32_t i = 0;
        for (; i + 4 <= k_orig; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            vmin = vminq_f32(vmin, v);
            vmax = vmaxq_f32(vmax, v);
        }
        float xmin = vminvq_f32(vmin), xmax = vmaxvq_f32(vmax);
        for (; i < k_orig; i++) {
            if (x[i] < xmin) xmin = x[i];
            if (x[i] > xmax) xmax = x[i];
        }
        float span = xmax - xmin;
        out_min[t] = xmin;
        out_scale[t] = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
        invs[t] = (span > 1e-12f) ? (255.0f / span) : 0.0f;
    }
    uint32_t n_groups = (n_tok + 3U) >> 2;
    uint8x8_t vzero = vdup_n_u8(0);
    for (uint32_t ki = 0; ki < kb; ki++) {
        uint8_t *tile = dst + (size_t)ki * 2048ULL;
        uint32_t col = ki << 5;
        if (n_groups < 16U)
            memset(tile + (size_t)n_groups * 128ULL, 0, (size_t)(16U - n_groups) * 128ULL);
        for (uint32_t g = 0; g < n_groups; g++) {
            uint32_t t0 = g * 4U;
            uint8_t *blk = tile + (size_t)g * 128ULL;
            if (col + 32U <= k_orig) {
                float32x4_t mn0 = vdupq_n_f32(out_min[t0]), iv0 = vdupq_n_f32(invs[t0]);
                int h1 = (t0 + 1U < n_tok), h2 = (t0 + 2U < n_tok), h3 = (t0 + 3U < n_tok);
                float32x4_t mn1 = h1 ? vdupq_n_f32(out_min[t0 + 1U]) : mn0, iv1 = h1 ? vdupq_n_f32(invs[t0 + 1U]) : iv0;
                float32x4_t mn2 = h2 ? vdupq_n_f32(out_min[t0 + 2U]) : mn0, iv2 = h2 ? vdupq_n_f32(invs[t0 + 2U]) : iv0;
                float32x4_t mn3 = h3 ? vdupq_n_f32(out_min[t0 + 3U]) : mn0, iv3 = h3 ? vdupq_n_f32(invs[t0 + 3U]) : iv0;
                const float *p0 = x_ptrs[t0] + col;
                const float *p1 = h1 ? x_ptrs[t0 + 1U] + col : p0;
                const float *p2 = h2 ? x_ptrs[t0 + 2U] + col : p0;
                const float *p3 = h3 ? x_ptrs[t0 + 3U] + col : p0;
                for (uint32_t e = 0; e < 32U; e += 8U) {
                    uint8x8x4_t q4;
                    q4.val[0] = neon_quant_8u8(p0 + e, mn0, iv0);
                    q4.val[1] = h1 ? neon_quant_8u8(p1 + e, mn1, iv1) : vzero;
                    q4.val[2] = h2 ? neon_quant_8u8(p2 + e, mn2, iv2) : vzero;
                    q4.val[3] = h3 ? neon_quant_8u8(p3 + e, mn3, iv3) : vzero;
                    vst4_u8(blk + e * 4U, q4);
                }
            } else {
                memset(blk, 0, 128);
                uint32_t lim = (col < k_orig) ? (k_orig - col) : 0U;
                for (uint32_t sub = 0; sub < 4U && t0 + sub < n_tok; sub++) {
                    const float *xp = x_ptrs[t0 + sub] + col;
                    float mn = out_min[t0 + sub], iv = invs[t0 + sub];
                    for (uint32_t e = 0; e < lim; e++) {
                        int q = (int)lroundf((xp[e] - mn) * iv);
                        if (q < 0) q = 0; else if (q > 255) q = 255;
                        blk[e * 4U + sub] = (uint8_t)q;
                    }
                }
            }
        }
    }
}

static float *g_prefill_bias_buf = NULL;
static size_t g_prefill_bias_cap = 0;

static void compute_q4i8_bias_batch(float *bias_out, const ocdsp_wgt_t *w,
                                    uint32_t m_rows, uint32_t nb,
                                    const float x_sum[][512]) {
    uint32_t kb = w->k_pad >> 5;
    for (uint32_t r = 0; r < m_rows; r++) {
        const float *wb = w->q4i8_bias + (size_t)r * kb;
        uint32_t t = 0;
        for (; t + 4 <= nb; t += 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            const float *x0 = x_sum[t], *x1 = x_sum[t + 1], *x2 = x_sum[t + 2], *x3 = x_sum[t + 3];
            uint32_t j = 0;
            for (; j + 4 <= kb; j += 4) {
                float32x4_t wv = vld1q_f32(wb + j);
                a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + j));
                a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + j));
                a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + j));
                a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + j));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; j < kb; j++) {
                float wj = wb[j];
                s0 += wj * x0[j]; s1 += wj * x1[j]; s2 += wj * x2[j]; s3 += wj * x3[j];
            }
            bias_out[(size_t)(t + 0) * m_rows + r] = s0;
            bias_out[(size_t)(t + 1) * m_rows + r] = s1;
            bias_out[(size_t)(t + 2) * m_rows + r] = s2;
            bias_out[(size_t)(t + 3) * m_rows + r] = s3;
        }
        for (; t < nb; t++) {
            float32x4_t a0 = vdupq_n_f32(0.0f);
            const float *x0 = x_sum[t];
            uint32_t j = 0;
            for (; j + 4 <= kb; j += 4)
                a0 = vfmaq_f32(a0, vld1q_f32(wb + j), vld1q_f32(x0 + j));
            float s0 = vaddvq_f32(a0);
            for (; j < kb; j++) s0 += wb[j] * x0[j];
            bias_out[(size_t)t * m_rows + r] = s0;
        }
    }
}

static int run_q4i8_prefill(ocdsp_wgt_t *w, const float *const *x_ptrs,
                            float *const *y_ptrs, uint32_t n_tokens) {
    uint32_t q4k = w->k_pad;
    float x_min[64], x_scale[64];
    static float x_sum_mat[64][512];
    uint32_t max_nb = (uint32_t)((15ULL << 20) / ((uint64_t)w->m * 4ULL));
    if (max_nb > 64U) max_nb = 64U;
    if (max_nb < 3U) return -1;
    if (w->q4i8_bias) {
        size_t need = (size_t)max_nb * w->m;
        if (need > g_prefill_bias_cap) {
            float *nbuf = (float *)realloc(g_prefill_bias_buf, need * sizeof(float));
            if (!nbuf) return -1;
            g_prefill_bias_buf = nbuf;
            g_prefill_bias_cap = need;
        }
    }
    for (uint32_t off = 0; off < n_tokens; off += max_nb) {
        uint32_t nb = n_tokens - off;
        if (nb > max_nb) nb = max_nb;
        pack_act_hmx_u8(g_arena + CDSP_X_OFF, x_ptrs + off, nb, w->k_orig, q4k, x_min, x_scale);
        struct open_cdsp_matmul req = {
            .format = OPEN_CDSP_HMX_Q4_INT8,
            .m = w->m, .k = q4k, .n = nb,
            .weight_handle = g_slabs[w->q4i8_slab_idx].handle,
            .weight_offset = w->q4i8_slab_off,
            .flags = 0,
            .x_offset = CDSP_X_OFF, .y_offset = CDSP_Y_OFF,
        };
        if (w->q4i8_bias) {
            for (uint32_t t = 0; t < nb; t++)
                compute_x_block_sums(x_sum_mat[t], x_ptrs[off + t], w->k_orig, q4k);
            if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL_START, &req)) {
                static int logged = 0;
                if (!logged++) fprintf(stderr, "open-cdsp: run_q4i8_prefill start failed: m=%u k=%u n=%u errno=%d\n", w->m, q4k, nb, errno);
                return -1;
            }
            /* Overlap tiled single-pass bias computation with NPU HMX execution. */
            compute_q4i8_bias_batch(g_prefill_bias_buf, w, w->m, nb, (const float (*)[512])x_sum_mat);
            if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL_WAIT, &req)) {
                static int logged = 0;
                if (!logged++) fprintf(stderr, "open-cdsp: run_q4i8_prefill wait failed: m=%u k=%u n=%u errno=%d\n", w->m, q4k, nb, errno);
                return -1;
            }
        } else {
            if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL, &req)) {
                static int logged = 0;
                if (!logged++) fprintf(stderr, "open-cdsp: run_q4i8_prefill ioctl failed: m=%u k=%u n=%u errno=%d\n", w->m, q4k, nb, errno);
                return -1;
            }
        }
        const int32_t *y_base = (const int32_t *)(g_arena + CDSP_Y_OFF);
        for (uint32_t t = 0; t < nb; t++) {
            unpack_q4i8_y(y_ptrs[off + t], y_base + (size_t)t * w->m, w, w->m, x_min[t], x_scale[t]);
            if (w->q4i8_bias) {
                const float *b = g_prefill_bias_buf + (size_t)t * w->m;
                float *yp = y_ptrs[off + t];
                uint32_t r = 0;
                for (; r + 4 <= w->m; r += 4)
                    vst1q_f32(yp + r, vaddq_f32(vld1q_f32(yp + r), vld1q_f32(b + r)));
                for (; r < w->m; r++) yp[r] += b[r];
            }
        }
        decode_q4i8++;
        g_stat_bytes += w->q4i8_total_bytes;
    }
    return 0;
}
#endif

/* The legacy mailbox is asynchronous so Q4_K bias work can overlap it.
 * The driver API completes synchronously and returns the same counters. */
static int start_matrix_m(const ocdsp_wgt_t *w, uint32_t m_rows, uint32_t op,
                          uint32_t va, uint32_t y_off, uint32_t tokens,
                          uint32_t *seq, uint32_t *pr0, uint32_t *pr1) {
    int hmx = op == CMD_MATMUL_Q4_HMX;
#ifdef OPEN_CDSP_IOC_MATMUL
    if (g_api) {
        struct open_cdsp_matmul req = {
            .format = hmx ? OPEN_CDSP_Q4_HMX :
#ifdef OPEN_CDSP_Q8_BATCH
                      op == CMD_MATVEC_Q8_SUPER && tokens > 1 ? OPEN_CDSP_Q8_BATCH :
#endif
                      op == CMD_MATMUL_Q4_BATCH4 ? OPEN_CDSP_Q4_BATCH :
                      op == CMD_MATVEC_Q8_SUPER ? OPEN_CDSP_Q8_VECTOR : OPEN_CDSP_Q4_VECTOR,
            .m = m_rows, .k = w->k_pad, .n = tokens,
            .weight_handle = g_slabs[hmx ? w->hmx_slab_idx : w->slab_idx].handle,
            .weight_offset = hmx ? w->hmx_slab_off : w->slab_off,
            .x_offset = CDSP_X_OFF, .y_offset = y_off,
        };
#ifdef OPEN_CDSP_MATMUL_AFFINE
        if (w->affine) req.flags = OPEN_CDSP_MATMUL_AFFINE;
#endif
#ifdef OPEN_CDSP_MATMUL_SHARED_PLANE
        if (!hmx && w->shared_plane) req.flags |= OPEN_CDSP_MATMUL_SHARED_PLANE;
#endif
#ifdef OPEN_CDSP_MATMUL_GROUP16
        if (!hmx && w->compact) {
            req.k /= 2;
            req.flags |= OPEN_CDSP_MATMUL_GROUP16;
        }
#endif
#ifdef OPEN_CDSP_MATMUL_PIPELINE
        if (hmx && tokens == 1 && g_pipeline) req.flags |= OPEN_CDSP_MATMUL_PIPELINE;
#endif
        struct timespec start;
        if (profile_shapes) clock_gettime(CLOCK_MONOTONIC, &start);
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL, &req)) return -1;
        if (profile_shapes) record_shape(w, &req, &start, hmx ? w->hmx_total_bytes : w->total_bytes);
        if (pr0) *pr0 = req.result[0];
        if (pr1) *pr1 = req.result[1];
        return 0;
    }
#else
    (void)pr0;
    (void)pr1;
#endif
    mb_w32(0x100, va);
    mb_w32(0x104, CDSP_ARENA_PA + CDSP_X_OFF);
    mb_w32(0x108, CDSP_ARENA_PA + y_off);
    mb_w32(0x10c, m_rows);
    mb_w32(0x110, w->k_pad);
    __sync_synchronize();
    *seq = send_cmd_start(op, hmx ? tokens/32 : 0,
                           op == CMD_MATMUL_Q4_BATCH4 ? tokens/4 : 0, 0);
    return 0;
}

static int start_matrix(const ocdsp_wgt_t *w, uint32_t op, uint32_t va,
                        uint32_t y_off, uint32_t tokens, uint32_t *seq,
                        uint32_t *pr0, uint32_t *pr1) {
    return start_matrix_m(w, w->m, op, va, y_off, tokens, seq, pr0, pr1);
}

static void pack_vector(const ocdsp_wgt_t *w, uint8_t *dst, const float *x, float *sums) {
    if (w->compact) {
        pack_group16(dst, &x, 1, 1, w);
        return;
    }
    uint32_t scales = scale_count(w->k_pad) * sizeof(float);
    if (w->affine) {
        sums = (float *)(dst + w->k_pad + scales);
        if (w->k_pad < 1024) memset(sums, 0, scales);
    }
    quantize_x_single(dst, x, w->group16 ? 2*w->k_orig : w->k_orig, w->k_pad, w->affine || w->is_q4k ? sums : NULL, w->group16);
    if (w->shared_plane) scatter_sums512(sums, 1);
}

/* GGML Q8_K stores 256 codes and 16 partial sums after d and, in ik_llama,
 * an extra float. Keep the codes exact and reuse the partial sums for minima.
 * Only the HVX scale lanes and batch interleaving change. */
static void pack_q8k(uint8_t *dst, const float *const *rows, uint32_t live,
                     uint32_t count, const ocdsp_wgt_t *w, size_t block) {
    const uint32_t k = w->k_pad >> w->compact;
    const uint32_t chunk = w->compact ? 512 : 1024;
    const uint32_t scales = scale_count(w->k_pad);
    const uint32_t span = k < chunk ? k / 256 : chunk / 256;
    float *sums = w->affine ? (float *)(dst + count * (k + 4 * scales)) : NULL;
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t ch = 0; ch < scales / 32; ++ch) {
            uint8_t *base = dst + ch * (count == 1 ? chunk : 4 * (chunk + 128));
            float *d = count == 1 ? (float *)(dst + k) + ch * 32 :
                                   (float *)(base + 1024 * span) + t * 32;
            float *sum = sums ? sums + t * scales + ch * 32 : NULL;
            if (k < chunk) {
                memset(d, 0, 128);
                if (sum) memset(sum, 0, 128);
            }
            for (uint32_t sb = 0; sb < span; ++sb) {
                uint32_t index = ch * span + sb;
                uint8_t *codes = base + (count * sb + t) * 256;
                float delta = 0;
                int16_t bs[16] = {0};
                if (t < live && index < w->k_orig / 256) {
                    const uint8_t *src = (const uint8_t *)rows[t] + index * block;
                    memcpy(&delta, src, 4);
                    memcpy(codes, src + block - 288, 256);
                    if (sum && delta != 0) memcpy(bs, src + block - 32, 32);
                } else {
                    memset(codes, 0, 256);
                }
                if (w->compact) {
                    for (uint32_t b = 0; b < 16; ++b) {
                        d[group16_lane(w->k_pad, sb * 16 + b)] = delta;
                        if (sum) sum[sb * 16 + b] = delta * bs[b];
                    }
                    continue;
                }
                for (uint32_t b = 0; b < 8; ++b) {
                    d[scale_lane(k, 2 * sb + b / 4, b % 4)] = delta;
                    if (sum) sum[8 * sb + b] = delta * (bs[2*b] + bs[2*b+1]);
                }
            }
        }
    }
    if (w->shared_plane) scatter_sums512(sums, count);
}

// The ggml team shares this descriptor between its two barriers. The
// synchronous API never publishes a pending result.
struct hmx_output {
    const __fp16 *src;
    float *const *rows;
    const float *bias;
    uint32_t n, nb;
};
static struct hmx_output pending;
static struct timespec pending_start;

static void unpack_hmx(const __fp16 *y_hmx, float *const *y_ptrs, const float *bias,
                       uint32_t n_batch, uint32_t nb, unsigned ith, unsigned nth) {
    // Split consecutive tiles, giving each worker disjoint FP32 slices.
    uint32_t tiles = ((n_batch + 31) / 32) * nb;
    uint32_t first = (uint64_t)tiles * ith / nth;
    uint32_t last = (uint64_t)tiles * (ith + 1) / nth;
    uint32_t m = nb * 32;
    for (uint32_t tile = first; tile < last; ++tile) {
        uint32_t mi = tile / nb, ni = tile % nb;
        uint32_t end = (mi + 1) * 32;
        if (end > n_batch) end = n_batch;
        for (uint32_t b = mi * 32; b < end; b += 2) {
            int r2 = (int)(b & 31U);
            int has_b1 = (b + 1 < n_batch);
            float *ydst0 = y_ptrs[b];
            float *ydst1 = has_b1 ? y_ptrs[b + 1] : NULL;
            const float *yb0 = bias ? (bias + (size_t)b * m) : NULL;
            const float *yb1 = (bias && has_b1) ? (bias + (size_t)(b + 1) * m) : NULL;
            const __fp16 *srow = y_hmx + ((size_t)mi * nb + ni) * 1024ULL + (r2 >> 1) * 64U;
            float *yo0 = ydst0 + ni * 32U;
            float *yo1 = has_b1 ? (ydst1 + ni * 32U) : NULL;
#if defined(__aarch64__)
            if (yb0) {
                const float *ybi0 = yb0 + ni * 32U;
                const float *ybi1 = has_b1 ? (yb1 + ni * 32U) : NULL;
                for (int c = 0; c < 32; c += 4) {
                    float16x4x2_t u = vuzp_f16(vld1_f16(srow + c * 2), vld1_f16(srow + c * 2 + 4));
                    vst1q_f32(yo0 + c, vaddq_f32(vcvt_f32_f16(u.val[0]), vld1q_f32(ybi0 + c)));
                    if (has_b1) vst1q_f32(yo1 + c, vaddq_f32(vcvt_f32_f16(u.val[1]), vld1q_f32(ybi1 + c)));
                }
            } else {
                // Use full-width loads from the write-combined output arena.
                for (int c = 0; c < 32; c += 8) {
                    float16x8x2_t u = vld2q_f16(srow + c * 2);
                    vst1q_f32(yo0 + c, vcvt_f32_f16(vget_low_f16(u.val[0])));
                    vst1q_f32(yo0 + c + 4, vcvt_high_f32_f16(u.val[0]));
                    if (has_b1) {
                        vst1q_f32(yo1 + c, vcvt_f32_f16(vget_low_f16(u.val[1])));
                        vst1q_f32(yo1 + c + 4, vcvt_high_f32_f16(u.val[1]));
                    }
                }
            }
#else
            for (int c = 0; c < 32; c++) {
                yo0[c] = (float)srow[2 * c] + (yb0 ? yb0[ni * 32U + c] : 0.0f);
                if (has_b1) yo1[c] = (float)srow[2 * c + 1] + (yb1 ? yb1[ni * 32U + c] : 0.0f);
            }
#endif
        }
    }
}

void open_cdsp_unpack_worker(int ith, int nth) {
    unpack_hmx(pending.src, pending.rows, pending.bias, pending.n, pending.nb, ith, nth);
}

void open_cdsp_unpack_done(void) {
    if (profile_hmx) {
        struct timespec end;
        clock_gettime(CLOCK_MONOTONIC, &end);
        hmx_unpack_ns += elapsed_ns(pending_start, end);
    }
}

// One interleaved FP16 pair per 32 columns instead of a full 32x32 tile.
static int use_hmx_decode(ocdsp_wgt_t *w) {
    // Measured on Qwen4-35B-A3B (tg64, -r 3, 2026-12-13): the HMX decode
    // path with the MoE queue (gate+up fusion + shared-plane expert
    // batching) beats the HVX matvec per token on every shape except
    // tiny M (m=32 k=2048: 1.43M vs 0.51M cycles/token; 60 calls/token).
    // Large shapes win 2-4x through fewer, bigger calls (less host-side
    // per-call overhead, which dominates decode wall time). m=256 k=8192
    // already wins 2x, so the auto cutoff is m < 256.
    if (g_hmx_decode == 2 && w->m < 256) return 0;
    return g_hmx_decode && w->cmd_op == CMD_MATVEC_Q4_SUPER &&
           (!w->is_q4k || w->affine) && !(w->m % 32) &&
           w->k_pad <= (w->affine ? 10880U : 12800U) && ensure_hmx_wgt(w) == 0;
}

static void pack_hmx_pair(uint8_t *dst, const float *x, const ocdsp_wgt_t *w) {
    const uint32_t cols = w->group16 ? 16 : 32;
    __fp16 *out = (__fp16 *)dst;
    for (uint32_t i = 0; i < w->k_orig; i += cols, out += 64) {
        for (uint32_t j = 0; j < cols; j += 8) {
            float16x8x2_t h;
            h.val[0] = vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(x+i+j)), vld1q_f32(x+i+j+4));
            h.val[1] = vdupq_n_f16(0);
            vst2q_f16(out + 2*j, h);
        }
        if (cols == 16) memset(out + 32, 0, 64);
    }
    const uint32_t used = w->k_orig * (32 / cols);
    if (used < w->k_pad) memset(out, 0, 4 * (w->k_pad - used));
}

static void unpack_hmx_pair(float *y, const void *src, uint32_t m) {
    const __fp16 *p = src;
    for (uint32_t i = 0; i < m; i += 8) {
        float16x8_t h = vld2q_f16(p + 2*i).val[0];
        vst1q_f32(y+i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(y+i+4, vcvt_high_f32_f16(h));
    }
}

/* Execute Y[i] = W * X[i] for n_tokens arbitrary (x_ptrs[i], y_ptrs[i]) pairs.
 * Fall back to the original HVX layout if the HMX cache cannot grow.
 */
static int run_wgt_ptrs(ocdsp_wgt_t *w, const float *const *x_ptrs, float *const *y_ptrs, uint32_t n_tokens, size_t q8k, int team) {
    uint64_t w_pa64 = g_slabs[w->slab_idx].pa64 + w->slab_off;
    uint32_t w_va = 0;

    const uint32_t nb_pad = w->k_pad / 32;
    const uint32_t width = w->group16 ? 2*w->k_orig : w->k_orig;
    const uint32_t scale_bytes = scale_count(w->k_pad) * sizeof(float);
    const uint32_t x_group_bytes = 4U * ((w->k_pad >> w->compact) + scale_bytes * (1 + w->affine));

    if (g_prefill_en && n_tokens >= 3 && !q8k) {
#ifdef OPEN_CDSP_HMX_Q4_INT8
        if (use_q4i8_decode(w) && !w->q4i8_group16 && !w->q4i8_q6 &&
            (uint64_t)32U * w->m * 4ULL <= (15ULL << 20)) {
            struct timespec begin, end;
            clock_gettime(CLOCK_MONOTONIC, &begin);
            if (run_q4i8_prefill(w, x_ptrs, y_ptrs, n_tokens) != 0) return -1;
            clock_gettime(CLOCK_MONOTONIC, &end);
            ++g_stat_calls;
            g_stat_ms += elapsed_ns(begin, end) / 1e6;
            return 0;
        }
#endif
    }
    if (n_tokens == 2 && !q8k) {
#ifdef OPEN_CDSP_HMX_Q4_INT8
        if (use_q4i8_decode(w) && !w->q4i8_q6) {
            struct timespec begin, end;
            clock_gettime(CLOCK_MONOTONIC, &begin);
            if (run_q4i8_n2(w, x_ptrs[0], x_ptrs[1], y_ptrs[0], y_ptrs[1]) != 0) return -1;
            clock_gettime(CLOCK_MONOTONIC, &end);
            ++g_stat_calls;
            g_stat_ms += elapsed_ns(begin, end) / 1e6;
            return 0;
        }
#endif
    }
    if (n_tokens == 1 && !q8k) {
#ifdef OPEN_CDSP_HMX_Q4_INT8
        if (use_q4i8_decode(w)) {
            struct timespec begin, end;
            clock_gettime(CLOCK_MONOTONIC, &begin);
            if (run_q4i8_rows(w, x_ptrs[0], y_ptrs[0], w->m) != 0) return -1;
            clock_gettime(CLOCK_MONOTONIC, &end);
            ++g_stat_calls;
            g_stat_ms += elapsed_ns(begin, end) / 1e6;
            return 0;
        }
#endif
        if (use_hmx_decode(w)) {
            uint32_t seq = 0;
            struct timespec begin, end;
            clock_gettime(CLOCK_MONOTONIC, &begin);
            pack_hmx_pair(g_arena + CDSP_X_OFF, x_ptrs[0], w);
            if (start_matrix(w, CMD_MATMUL_Q4_HMX, 0, CDSP_Y_OFF, 1, &seq, NULL, NULL))
                return -1;
            unpack_hmx_pair(y_ptrs[0], g_arena + CDSP_Y_OFF, w->m);
            clock_gettime(CLOCK_MONOTONIC, &end);
            ++decode_dense;
            ++g_stat_calls;
            g_stat_bytes += w->hmx_total_bytes;
            g_stat_ms += elapsed_ns(begin, end) / 1e6;
            return 0;
        }
    }
    const int q8 = w->cmd_op == CMD_MATVEC_Q8_SUPER;
    const struct ocdsp_plan plan = ocdsp_plan_matrix(w->m, w->k_pad, n_tokens,
        g_prefill_en && (!q8 || g_q8_batch), g_hmx_en && !q8 && !q8k, w->affine);
    const uint32_t max_ng = plan.groups;
    const uint32_t max_mb = plan.tiles;
    const uint32_t kb = w->k_pad / 32U;
    const uint32_t nb = w->m / 32U;
    const uint32_t per_mb_x = kb * 2048U;

    static float *g_xsum_buf = NULL;
    static size_t g_xsum_cap = 0;
    static float *g_ybias_buf = NULL;
    static size_t g_ybias_cap = 0;

    uint32_t max_tok_buf = max_ng ? max_ng * 4U : 1U;
    if (max_mb * 32U > max_tok_buf) max_tok_buf = max_mb * 32U;

    /* The final HVX input group always has four physical rows. */
    if (max_tok_buf > n_tokens) max_tok_buf = (n_tokens + 3U) & ~3U;
    if (w->is_q4k && !w->affine) {
        size_t need_x = (size_t)max_tok_buf * nb_pad;
        if (need_x > g_xsum_cap) {
            float *buf = realloc(g_xsum_buf, need_x * sizeof(float));
            if (!buf) return -1;
            g_xsum_buf = buf;
            g_xsum_cap = need_x;
        }
        size_t need_y = (size_t)max_tok_buf * w->m;
        if (need_y > g_ybias_cap) {
            float *buf = realloc(g_ybias_buf, need_y * sizeof(float));
            if (!buf) return -1;
            g_ybias_buf = buf;
            g_ybias_cap = need_y;
        }
    }

    uint32_t t = 0;
    if (plan.hmx_rows && ensure_hmx_wgt(w) == 0) {
        uint64_t hmx_pa64 = g_slabs[w->hmx_slab_idx].pa64 + w->hmx_slab_off;
        uint32_t hmx_w_va = g_api ? 0 : map_tensor_tlb(hmx_pa64, w->hmx_total_bytes);
        while ((g_api || hmx_w_va != 0) && t < plan.hmx_rows) {
            uint32_t n_rem = plan.hmx_rows - t;
            uint32_t mb = (n_rem + 31U) / 32U;
            if (mb > max_mb) mb = max_mb;
            uint32_t n_batch = (n_rem < mb * 32U) ? n_rem : (mb * 32U);
            uint32_t hmx_y_off = ((mb * per_mb_x) + 4095U) & ~4095U;

            struct timespec pack_start;
            if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &pack_start);
            pack_act_hmx_fp16((__fp16 *)(g_arena + CDSP_X_OFF), &x_ptrs[t], n_batch, mb,
                              width, w->k_pad, w->is_q4k && !w->affine ? g_xsum_buf : NULL, w->group16);

            struct timespec ts0, ts1;
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            uint32_t seq = 0, pr0 = 0, pr1 = 0;
            if (start_matrix(w, CMD_MATMUL_Q4_HMX, hmx_w_va, hmx_y_off, mb * 32,
                             &seq, &pr0, &pr1)) return -1;

            if (w->is_q4k && !w->affine) {
                for (uint32_t b = 0; b < n_batch; b++) {
                    compute_bias_neon(w->w_bias, g_xsum_buf + (size_t)b * nb_pad,
                                      g_ybias_buf + (size_t)b * w->m, w->m, nb_pad);
                }
            }

            if (!g_api && send_cmd_wait(CMD_MATMUL_Q4_HMX, seq, &pr0, &pr1) != 0) return -1;
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            if (profile_hmx && g_stat_prefill_calls < 7) {
                double ms = (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
                fprintf(stderr, "HMX_PROF call=%llu m=%u k=%u mb=%u ms=%.2f | dq=%uK dw=%uK mx=%uK yc=%uK\n",
                        (unsigned long long)g_stat_prefill_calls, w->m, w->k_pad, mb, ms,
                        pr0 & 0xFFFF, pr0 >> 16, pr1 & 0xFFFF, pr1 >> 16);
            }

            struct timespec unpack_start;
            if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &unpack_start);
            const __fp16 *y_hmx = (const __fp16 *)(g_arena + hmx_y_off);
            const float *bias = w->is_q4k && !w->affine ? g_ybias_buf : NULL;
            // Only the final dispatch can leave its result in the shared arena.
            int defer = team && t + n_batch == n_tokens && (size_t)n_batch * w->m >= 32768;
            if (defer) {
                pending = (struct hmx_output){y_hmx, y_ptrs + t, bias, n_batch, nb};
            } else {
                unpack_hmx(y_hmx, y_ptrs + t, bias, n_batch, nb, 0, 1);
            }

            if (profile_hmx) {
                struct timespec end;
                clock_gettime(CLOCK_MONOTONIC, &end);
                hmx_pack_ns += elapsed_ns(pack_start, ts0);
                hmx_compute_ns += elapsed_ns(ts0, ts1);
                if (defer) pending_start = unpack_start;
                else hmx_unpack_ns += elapsed_ns(unpack_start, end);
                ++hmx_calls;
            }
            g_stat_calls++;
            g_stat_prefill_calls++;
            g_stat_bytes += w->hmx_total_bytes;
            g_stat_ms += (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
            if (defer) return 1;
            t += n_batch;
        }
    }
    /* HMX consumes the transposed slab. Map the original only for HVX work. */
    if (!g_api && t < n_tokens) {
        w_va = map_tensor_tlb(w_pa64, w->total_bytes);
        if (w_va == 0) return -1;
    }
    /* Q8 uses contiguous vectors, Q4 interleaves groups of four. */
    if (max_ng) {
        while (n_tokens - t >= 2) {
            uint32_t n_batch = ocdsp_batch_rows(n_tokens - t, max_ng);
            uint32_t ng = (n_batch + 3U) / 4U;

            if (q8) {
                for (uint32_t b = 0; b < n_batch; ++b) {
                    uint8_t *row = g_arena + CDSP_X_OFF + b * (x_group_bytes / 4);
                    if (q8k) pack_q8k(row, x_ptrs + t + b, 1, 1, w, q8k);
                    else pack_vector(w, row, x_ptrs[t+b], NULL);
                }
            } else for (uint32_t g = 0; g < ng; g++) {
                uint8_t *group = g_arena + CDSP_X_OFF + (size_t)g * x_group_bytes;
                if (q8k || w->compact) {
                    uint32_t live = n_batch - g * 4;
                    if (live > 4) live = 4;
                    if (q8k) pack_q8k(group, x_ptrs + t + g * 4, live, 4, w, q8k);
                    else pack_group16(group, x_ptrs + t + g * 4, live, 4, w);
                    continue;
                }
                float *sums = w->affine ? (float *)(group + 4*(w->k_pad + scale_bytes)) :
                              w->is_q4k ? g_xsum_buf + (size_t)g*4*nb_pad : NULL;
                if (w->affine && w->k_pad < 1024) memset(sums, 0, 4*scale_bytes);
                uint32_t rows = n_batch - g * 4U;
                quantize_x_batch4_ptrs(group, &x_ptrs[t + g * 4U], width, w->k_pad, sums,
                                       w->group16, rows < 4 ? rows : 4);
                if (w->shared_plane) scatter_sums512(sums, 4);
            }

            struct timespec ts0, ts1;
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            uint32_t seq = 0;
            if (start_matrix(w, q8 ? CMD_MATVEC_Q8_SUPER : CMD_MATMUL_Q4_BATCH4,
                             w_va, CDSP_Y_OFF, q8 ? n_batch : ng * 4U,
                             &seq, NULL, NULL)) return -1;

            if (w->is_q4k && !w->affine) {
                for (uint32_t b = 0; b < n_batch; b++) {
                    compute_bias_neon(w->w_bias, g_xsum_buf + (size_t)b * nb_pad,
                                      g_ybias_buf + (size_t)b * w->m, w->m, nb_pad);
                }
            }

            if (!g_api && send_cmd_wait(CMD_MATMUL_Q4_BATCH4, seq, NULL, NULL) != 0) return -1;
            clock_gettime(CLOCK_MONOTONIC, &ts1);

            const float *y_dsp = (const float *)(g_arena + CDSP_Y_OFF);
            for (uint32_t b = 0; b < n_batch; b++) {
                float *ydst = y_ptrs[t + b];
                const float *ysrc = y_dsp + (size_t)b * w->m;
                if (w->is_q4k && !w->affine) {
                    const float *yb = g_ybias_buf + (size_t)b * w->m;
                    uint32_t r = 0;
                    for (; r + 4 <= w->m; r += 4) {
                        vst1q_f32(ydst + r, vaddq_f32(vld1q_f32(ysrc + r), vld1q_f32(yb + r)));
                    }
                    for (; r < w->m; r++) ydst[r] = ysrc[r] + yb[r];
                } else {
                    memcpy(ydst, ysrc, (size_t)w->m * sizeof(float));
                }
            }

            g_stat_calls++;
            g_stat_prefill_calls++;
            g_stat_bytes += w->total_bytes;
            g_stat_ms += (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
            t += n_batch;
        }
    }

    /* Single-token decode and any remaining vector work. */
    for (; t < n_tokens; t++) {
        if (q8k) pack_q8k(g_arena + CDSP_X_OFF, x_ptrs + t, 1, 1, w, q8k);
        else pack_vector(w, g_arena + CDSP_X_OFF, x_ptrs[t], g_xsum_buf);

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        uint32_t seq = 0;
        if (start_matrix(w, w->cmd_op, w_va, CDSP_Y_OFF, 1,
                         &seq, NULL, NULL)) return -1;

        if (w->is_q4k && !w->affine) {
            compute_bias_neon(w->w_bias, g_xsum_buf, g_ybias_buf, w->m, nb_pad);
        }

        if (!g_api && send_cmd_wait(w->cmd_op, seq, NULL, NULL) != 0) return -1;
        clock_gettime(CLOCK_MONOTONIC, &ts1);

        float *ydst = y_ptrs[t];
        const float *ysrc = (const float *)(g_arena + CDSP_Y_OFF);
        if (w->is_q4k && !w->affine) {
            uint32_t r = 0;
            for (; r + 4 <= w->m; r += 4) {
                vst1q_f32(ydst + r, vaddq_f32(vld1q_f32(ysrc + r), vld1q_f32(g_ybias_buf + r)));
            }
            for (; r < w->m; r++) ydst[r] = ysrc[r] + g_ybias_buf[r];
        } else {
            memcpy(ydst, ysrc, (size_t)w->m * sizeof(float));
        }

        g_stat_calls++;
        g_stat_bytes += w->total_bytes;
        g_stat_ms += (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
    }

    return 0;
}

int open_cdsp_mul_mat_start(const struct ggml_tensor *src0,
                          const struct ggml_tensor *src1,
                          struct ggml_tensor *dst, int nth) {
#ifdef OPEN_CDSP_FEATURE_DENSE_K
    if (dense_k_supported(src0,src1,dst)) return dense_k_run(src0,src1,dst,NULL);
#endif
    if (src1->type != GGML_TYPE_F32 && !open_cdsp_can_mul_mat(src0, src1, dst)) return -1;
    ocdsp_wgt_t *w = get_or_repack_wgt(src0);
    if (!w) {
        /* passed the can-gate but the repacker refused (e.g. cache cap,
         * unsupported block layout) -> silent CPU fallback. Log it. */
        log_reject("run_mul_mat", src0->type, (uint32_t)src0->ne[1],
                   (uint32_t)src0->ne[0], src1->type, "repack_failed");
        return -1;
    }

    const uint32_t n_tokens = (uint32_t)src1->ne[1];
    const size_t x_col_stride = src1->nb[1] / sizeof(float);
    const size_t y_col_stride = dst->nb[1] / sizeof(float);

    static const float **g_xptrs = NULL;
    static float **g_yptrs = NULL;
    static uint32_t g_ptrs_cap = 0;
    if (n_tokens > g_ptrs_cap) {
        g_xptrs = (const float **)realloc(g_xptrs, n_tokens * sizeof(const float *));
        g_yptrs = (float **)realloc(g_yptrs, n_tokens * sizeof(float *));
        g_ptrs_cap = n_tokens;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        g_xptrs[i] = (const float *)src1->data + (size_t)i * x_col_stride;
        g_yptrs[i] = (float *)dst->data + (size_t)i * y_col_stride;
    }
    return run_wgt_ptrs(w, g_xptrs, g_yptrs, n_tokens,
                        src1->type == GGML_TYPE_Q8_K ? ggml_type_size(GGML_TYPE_Q8_K) : 0, nth > 1);
}

int open_cdsp_mul_mat_run(const struct ggml_tensor *src0, const struct ggml_tensor *src1,
                          struct ggml_tensor *dst) {
    return open_cdsp_mul_mat_start(src0, src1, dst, 1);
}

int64_t open_cdsp_codecode_rows(const struct ggml_tensor *src0,
                                const struct ggml_tensor *src1,
                                const struct ggml_tensor *dst, int nth);
int open_cdsp_mul_mat_rows(const struct ggml_tensor *src0,
                           const struct ggml_tensor *src1,
                           struct ggml_tensor *dst, uint32_t m_cdsp);
int open_cdsp_mul_mat_rows_start(const struct ggml_tensor *src0,
                                 const struct ggml_tensor *src1,
                                 struct ggml_tensor *dst, uint32_t m_cdsp);
int open_cdsp_mul_mat_rows_wait(void);

static struct {
    ocdsp_wgt_t *w;
    float *y;
    uint32_t m_cdsp;
    float x_min, x_scale;
    float x_sum[512];
    struct timespec begin;
} g_cc_async;

/* Heterogeneous CPU+CDSP row-split co-decode (n_tokens == 1):
 * Returns the number of leading rows (multiple of 32) for CDSP to compute
 * while ALL nth CPU threads compute [m_cdsp, ne01) in parallel (async ioctl!). */
int64_t open_cdsp_codecode_rows(const struct ggml_tensor *src0,
                                const struct ggml_tensor *src1,
                                const struct ggml_tensor *dst, int nth) {
    if (open_cdsp_init() != 0) return 0;
    if (!g_codecode || !g_api || nth < 2) return 0;
    if (!src0 || !src1 || !dst) return 0;
    if (src1->ne[1] != 1 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return 0;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;
    if (!can_mul_mat_impl(src0, src1, dst)) return 0;
    uint32_t m = (uint32_t)src0->ne[1];
    uint32_t k = (uint32_t)src0->ne[0];
    if (m < (uint32_t)g_codecode_min_m || k < 1024U || (m & 31U)) return 0;
    if ((uint64_t)m * k < 4ULL * 1024ULL * 1024ULL) return 0;
    uint32_t m_cdsp = ((m * (uint32_t)g_split_pct) / 100U) & ~31U;
    if (m_cdsp < 32U) m_cdsp = 32U;
    if (m_cdsp >= m) return 0;
    return (int64_t)m_cdsp;
}

int open_cdsp_mul_mat_rows_start(const struct ggml_tensor *src0,
                                 const struct ggml_tensor *src1,
                                 struct ggml_tensor *dst, uint32_t m_cdsp) {
    g_cc_async.w = NULL;
#if defined(OPEN_CDSP_HMX_Q4_INT8) && defined(OPEN_CDSP_IOC_MATMUL_START)
    ocdsp_wgt_t *w = get_or_repack_wgt(src0);
    if (!w || m_cdsp == 0 || m_cdsp > w->m || (m_cdsp & 31U)) return -1;
    if (use_q4i8_decode(w)) {
        const float *x = (const float *)src1->data;
        clock_gettime(CLOCK_MONOTONIC, &g_cc_async.begin);
        pack_act_u8(g_arena + CDSP_X_OFF, x, w->k_orig, w->k_pad,
                    &g_cc_async.x_min, &g_cc_async.x_scale);
        if (w->q4i8_bias)
            compute_x_block_sums(g_cc_async.x_sum, x, w->k_orig, w->k_pad);
        struct open_cdsp_matmul req = {
            .format = OPEN_CDSP_HMX_Q4_INT8,
            .m = m_cdsp, .k = w->k_pad, .n = 1,
            .weight_handle = g_slabs[w->q4i8_slab_idx].handle,
            .weight_offset = w->q4i8_slab_off,
            .x_offset = CDSP_X_OFF, .y_offset = CDSP_Y_OFF,
        };
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL_START, &req) != 0) {
            fprintf(stderr, "open-cdsp: MATMUL_START failed errno=%d (%s) m=%u k=%u\n", errno, strerror(errno), m_cdsp, w->k_pad);
            return -1;
        }
        g_cc_async.w = w;
        g_cc_async.y = (float *)dst->data;
        g_cc_async.m_cdsp = m_cdsp;
        return 0;
    }
#endif
    return open_cdsp_mul_mat_rows(src0, src1, dst, m_cdsp);
}

int open_cdsp_mul_mat_rows_wait(void) {
#if defined(OPEN_CDSP_HMX_Q4_INT8) && defined(OPEN_CDSP_IOC_MATMUL_WAIT)
    ocdsp_wgt_t *w = g_cc_async.w;
    if (!w) return 0;
    g_cc_async.w = NULL;
    struct open_cdsp_matmul req = {0};
    if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_MATMUL_WAIT, &req) != 0) {
        fprintf(stderr, "open-cdsp: MATMUL_WAIT failed errno=%d (%s)\n", errno, strerror(errno));
        return -1;
    }
    unpack_q4i8_y(g_cc_async.y, (const int32_t *)(g_arena + CDSP_Y_OFF),
                  w, g_cc_async.m_cdsp, g_cc_async.x_min, g_cc_async.x_scale);
    if (w->q4i8_bias)
        add_q4i8_bias(g_cc_async.y, w, g_cc_async.m_cdsp, g_cc_async.x_sum);
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    decode_q4i8++;
    decode_codecode++;
    g_stat_calls++;
    g_stat_bytes += (uint64_t)w->q4i8_total_bytes * g_cc_async.m_cdsp / w->m;
    g_stat_ms += elapsed_ns(g_cc_async.begin, end) / 1e6;
    if (profile_hmx) {
        q4i8_prof_calls++;
        q4i8_dsp_cyc += req.cycles;
        q4i8_ioctl_ns += elapsed_ns(g_cc_async.begin, end);
    }
#endif
    return 0;
}

int open_cdsp_mul_mat_rows(const struct ggml_tensor *src0,
                           const struct ggml_tensor *src1,
                           struct ggml_tensor *dst, uint32_t m_cdsp) {
    ocdsp_wgt_t *w = get_or_repack_wgt(src0);
    if (!w || m_cdsp == 0 || m_cdsp > w->m || (m_cdsp & 31U)) return -1;

    const float *x = (const float *)src1->data;
    float *y = (float *)dst->data;
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);

#ifdef OPEN_CDSP_HMX_Q4_INT8
    if (use_q4i8_decode(w)) {
        if (run_q4i8_rows(w, x, y, m_cdsp) != 0) return -1;
        clock_gettime(CLOCK_MONOTONIC, &end);
        decode_codecode++;
        g_stat_calls++;
        g_stat_ms += elapsed_ns(begin, end) / 1e6;
        return 0;
    }
#endif
    int hmx = use_hmx_decode(w) && !(g_hmx_decode == 2 && m_cdsp < 256U);
    uint32_t seq = 0;
    if (hmx) {
        pack_hmx_pair(g_arena + CDSP_X_OFF, x, w);
        if (start_matrix_m(w, m_cdsp, CMD_MATMUL_Q4_HMX, 0, CDSP_Y_OFF, 1, &seq, NULL, NULL))
            return -1;
        unpack_hmx_pair(y, g_arena + CDSP_Y_OFF, m_cdsp);
        g_stat_bytes += (uint64_t)w->hmx_total_bytes * m_cdsp / w->m;
    } else {
        static float *g_cc_xsum = NULL;
        static size_t g_cc_xsum_cap = 0;
        static float *g_cc_ybias = NULL;
        static size_t g_cc_ybias_cap = 0;
        const uint32_t nb_pad = w->k_pad / 32U;
        if (w->is_q4k && !w->affine) {
            if (nb_pad > g_cc_xsum_cap) {
                float *b = realloc(g_cc_xsum, nb_pad * sizeof(float));
                if (!b) return -1;
                g_cc_xsum = b; g_cc_xsum_cap = nb_pad;
            }
            if (m_cdsp > g_cc_ybias_cap) {
                float *b = realloc(g_cc_ybias, m_cdsp * sizeof(float));
                if (!b) return -1;
                g_cc_ybias = b; g_cc_ybias_cap = m_cdsp;
            }
        }
        pack_vector(w, g_arena + CDSP_X_OFF, x, (w->is_q4k && !w->affine) ? g_cc_xsum : NULL);
        if (start_matrix_m(w, m_cdsp, w->cmd_op, 0, CDSP_Y_OFF, 1, &seq, NULL, NULL))
            return -1;
        const float *ysrc = (const float *)(g_arena + CDSP_Y_OFF);
        if (w->is_q4k && !w->affine) {
            compute_bias_neon(w->w_bias, g_cc_xsum, g_cc_ybias, m_cdsp, nb_pad);
            uint32_t r = 0;
            for (; r + 4 <= m_cdsp; r += 4)
                vst1q_f32(y + r, vaddq_f32(vld1q_f32(ysrc + r), vld1q_f32(g_cc_ybias + r)));
            for (; r < m_cdsp; r++) y[r] = ysrc[r] + g_cc_ybias[r];
        } else {
            memcpy(y, ysrc, (size_t)m_cdsp * sizeof(float));
        }
        g_stat_bytes += (uint64_t)w->total_bytes * m_cdsp / w->m;
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    decode_codecode++;
    g_stat_calls++;
    g_stat_ms += elapsed_ns(begin, end) / 1e6;
    return 0;
}

// ik_llama clips the activated gate above the limit and the up branch
// symmetrically. Both dense and routed SwiGLU use the same op parameters.
static float swiglu_limit(const struct ggml_tensor *dst) {
    float limit;
    memcpy(&limit, dst->op_params + 1, sizeof(limit));
    return limit;
}

static inline float swiglu_value(float up, float gate, float limit) {
    float activated = gate / (1.0f + expf(-gate));
    if (limit > 1e-6f) {
        activated = fminf(activated, limit);
        up = fmaxf(-limit, fminf(limit, up));
    }
    return up * activated;
}

#ifdef OPEN_CDSP_IOC_SUBMIT
/* All selected experts see the same token when src1 has one row.
 */
static void cpu_fallback_matvec(enum ggml_type type, const uint8_t *w_base,
                                size_t row_stride, const float *x, float *y,
                                uint32_t m, uint32_t k) {
    if (type == GGML_TYPE_Q3_K) {
        uint32_t nsb = k >> 8;
        for (uint32_t r = 0; r < m; r++) {
            const uint8_t *rp = w_base + (size_t)r * row_stride;
            float sum = 0.0f;
            for (uint32_t sb = 0; sb < nsb; sb++) {
                const uint8_t *blk = rp + (size_t)sb * 110ULL;
                const float *xp = x + (sb << 8);
                for (int g = 0; g < 16; g++) {
                    uint8_t codes[16];
                    float d;
                    ocdsp_q3_block(blk, g, codes, &d);
                    float s = 0.0f;
                    const float *xg = xp + g * 16;
                    for (int j = 0; j < 16; j++)
                        s += (float)((int)codes[j] - 8) * xg[j];
                    sum += d * s;
                }
            }
            y[r] = sum;
        }
    } else if (type == GGML_TYPE_Q4_K) {
        uint32_t nsb = k >> 8;
        for (uint32_t r = 0; r < m; r++) {
            const ocdsp_block_q4_K *sbs = (const ocdsp_block_q4_K *)(w_base + (size_t)r * row_stride);
            float sum = 0.0f;
            for (uint32_t sb = 0; sb < nsb; sb++) {
                float d_sb = GGML_FP16_TO_FP32(sbs[sb].d);
                float dm_sb = GGML_FP16_TO_FP32(sbs[sb].dmin);
                const uint8_t *qs = sbs[sb].qs;
                const float *xp = x + (sb << 8);
                for (int g = 0; g < 4; g++) {
                    uint8_t sc0, mn0, sc1, mn1;
                    get_q4k_scale_min(g * 2, sbs[sb].scales, &sc0, &mn0);
                    get_q4k_scale_min(g * 2 + 1, sbs[sb].scales, &sc1, &mn1);
                    float d0 = d_sb * sc0, m0 = dm_sb * mn0;
                    float d1 = d_sb * sc1, m1 = dm_sb * mn1;
                    const uint8_t *q = qs + g * 32;
                    const float *x0 = xp + g * 64;
                    const float *x1 = x0 + 32;
                    float s0 = 0.0f, sx0 = 0.0f, s1 = 0.0f, sx1 = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        s0 += (float)(q[j] & 0x0F) * x0[j];
                        sx0 += x0[j];
                        s1 += (float)(q[j] >> 4) * x1[j];
                        sx1 += x1[j];
                    }
                    sum += d0 * s0 - m0 * sx0 + d1 * s1 - m1 * sx1;
                }
            }
            y[r] = sum;
        }
    } else if (type == GGML_TYPE_Q4_0) {
        uint32_t nb = k >> 5;
        for (uint32_t r = 0; r < m; r++) {
            const uint8_t *rp = w_base + (size_t)r * row_stride;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = rp + (size_t)b * 18ULL;
                ggml_fp16_t dh;
                memcpy(&dh, blk, 2);
                float d = GGML_FP16_TO_FP32(dh);
                const uint8_t *qs = blk + 2;
                const float *xb = x + (b << 5);
                float s = 0.0f;
                for (int j = 0; j < 16; j++) {
                    s += (float)((int)(qs[j] & 0x0F) - 8) * xb[j];
                    s += (float)((int)(qs[j] >> 4) - 8) * xb[j + 16];
                }
                sum += d * s;
            }
            y[r] = sum;
        }
    }
}

/* Pack it once. Up and gate share that input, with separate output slots. */
#ifdef OPEN_CDSP_HMX_Q4_INT8
/* Deferred multi-threaded post-processing (unpack + Q4_K bias + SwiGLU) across all ggml threads. */
static struct {
    int active;
    int fused;
    uint32_t m, n_tok, routes, total_routes, pairs;
    float limit;
    const struct ggml_tensor *ids;
    struct ggml_tensor *dst;
    uint8_t route_hit[OPEN_CDSP_QUEUE_MAX];
    uint32_t y_off_u[OPEN_CDSP_QUEUE_MAX];
    uint32_t y_off_g[OPEN_CDSP_QUEUE_MAX];
    uint32_t x_slot[OPEN_CDSP_QUEUE_MAX];
    ocdsp_wgt_t *wu[OPEN_CDSP_QUEUE_MAX];
    ocdsp_wgt_t *wg[OPEN_CDSP_QUEUE_MAX];
    float xmin[OPEN_CDSP_QUEUE_MAX];
    float xscale[OPEN_CDSP_QUEUE_MAX];
    float xsum[OPEN_CDSP_QUEUE_MAX][512];
} g_mt_unpack;

void open_cdsp_grouped_finish(int ith, int nth);
void open_cdsp_grouped_finish(int ith, int nth) {
    if (!g_mt_unpack.active) return;
    if (g_mt_unpack.active == 2) {
        struct ggml_tensor *dst = g_mt_unpack.dst;
        for (uint32_t i = ith; i < g_mt_unpack.routes; i += nth) {
            float *y = (float *)((char *)dst->data + i*dst->nb[1]);
            const uint8_t *out = g_arena + CDSP_Y_OFF + i*g_mt_unpack.pairs*2048;
            memcpy(y, out, 2048);
            if (g_mt_unpack.fused) {
                float gate[512];
                memcpy(gate, out+2048, 2048);
                for (int r = 0; r < 512; ++r)
                    y[r] = swiglu_value(y[r], gate[r], g_mt_unpack.limit);
            }
        }
        return;
    }
    uint32_t total = g_mt_unpack.total_routes;
    uint32_t m = g_mt_unpack.m;
    uint32_t routes = g_mt_unpack.routes;
    for (uint32_t idx = (uint32_t)ith; idx < total; idx += (uint32_t)nth) {
        if (!g_mt_unpack.route_hit[idx]) continue;
        uint32_t t = idx / routes;
        uint32_t i = idx % routes;
        float *y = (float *)((char *)g_mt_unpack.dst->data + i * g_mt_unpack.dst->nb[1] + t * g_mt_unpack.dst->nb[2]);
        uint32_t xi = g_mt_unpack.x_slot[idx];
        ocdsp_wgt_t *wu = g_mt_unpack.wu[idx];
        const int32_t *ai = (const int32_t *)(g_arena + g_mt_unpack.y_off_u[idx]);
        if (g_mt_unpack.fused) {
            ocdsp_wgt_t *wg = g_mt_unpack.wg[idx];
            const int32_t *gi = (const int32_t *)(g_arena + g_mt_unpack.y_off_g[idx]);
            float tmp_u[m], tmp_g[m];
            unpack_q4i8_y(tmp_u, ai, wu, m, g_mt_unpack.xmin[xi], g_mt_unpack.xscale[xi]);
            if (wu->q4i8_bias) add_q4i8_bias(tmp_u, wu, m, g_mt_unpack.xsum[xi]);
            unpack_q4i8_y(tmp_g, gi, wg, m, g_mt_unpack.xmin[xi], g_mt_unpack.xscale[xi]);
            if (wg->q4i8_bias) add_q4i8_bias(tmp_g, wg, m, g_mt_unpack.xsum[xi]);
            for (uint32_t r = 0; r < m; ++r)
                y[r] = swiglu_value(tmp_u[r], tmp_g[r], g_mt_unpack.limit);
        } else {
            unpack_q4i8_y(y, ai, wu, m, g_mt_unpack.xmin[xi], g_mt_unpack.xscale[xi]);
            if (wu->q4i8_bias) add_q4i8_bias(y, wu, m, g_mt_unpack.xsum[xi]);
        }
    }
}
#endif

#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
// Model-lifetime pins. The driver releases the read-only mappings on close.
struct direct_map {
    const void *base;
    size_t bytes;
    uint32_t handle, delta;
};
static struct direct_map direct_maps[96];
static unsigned direct_count;

#ifdef OPEN_CDSP_FEATURE_Q40_TILES
struct q40_pack_task {
    uint8_t *dst;
    const uint8_t *src;
    size_t start, end;
};

static void *q40_pack_range(void *arg) {
    const struct q40_pack_task *task = arg;
    for (size_t i = task->start; i < task->end; i++) {
        size_t off = i * 589824;
        ocdsp_pack_q40_tiles(task->dst + off, task->src + off);
    }
    return NULL;
}

static void q40_pack_tensor(uint8_t *dst, const uint8_t *src, size_t count) {
    // Limit cold-start parallelism. GGML's other threads may be spinning.
    enum { workers = 4 };
    struct q40_pack_task tasks[workers];
    pthread_t threads[workers-1];
    size_t started = 0;
    size_t n = count >= 32 ? workers : 1;
    for (size_t i = 0; i < n; ++i) {
        tasks[i] = (struct q40_pack_task){dst, src, count*i/n, count*(i+1)/n};
        if (i+1 < n && pthread_create(&threads[started], NULL, q40_pack_range, &tasks[i]) == 0)
            ++started;
        else
            q40_pack_range(&tasks[i]);
    }
    for (size_t i = 0; i < started; ++i) pthread_join(threads[i], NULL);
}
#endif

static const struct direct_map *direct_map_tensor(const struct ggml_tensor *w) {
    if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != 2048 || w->ne[1] != 512 ||
        w->ne[2] <= 0 || w->ne[2] > 256 || w->nb[1] != 1152 || w->nb[2] != 589824)
        return NULL;
    size_t bytes = w->nb[2] * w->ne[2];
    for (unsigned i = 0; i < direct_count; ++i)
        if (direct_maps[i].base == w->data && direct_maps[i].bytes == bytes)
            return &direct_maps[i];
    if (direct_count >= sizeof(direct_maps)/sizeof(direct_maps[0])) return NULL;
    size_t mask = (size_t)sysconf(_SC_PAGESIZE) - 1;
    size_t delta = (uintptr_t)w->data & mask;
    struct open_cdsp_map_req req = {
        .user_addr = (uintptr_t)w->data - delta,
        .size = (bytes + delta + mask) & ~mask,
    };
#ifdef OPEN_CDSP_FEATURE_Q40_TILES
    if (direct_tiles) {
        delta = 0;
        req.size = (bytes + mask) & ~mask;
        size_t avail = get_mem_available_bytes();
        if (avail && avail < req.size + (1536ULL << 20)) return NULL;
        // Align the tile slab before first touch so a 144 MiB tensor can use
        // 72 complete THPs. Trim padding before pinning the tensor.
        const size_t align = 2u << 20;
        const char *thp = getenv("OPEN_CDSP_Q40_THP");
        int use_thp = !thp || strcmp(thp, "0") != 0;
        size_t span = req.size + align;
        uint8_t *raw = mmap(NULL, span, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return NULL;
        size_t skip = -(uintptr_t)raw & (align - 1);
        uint8_t *packed = raw + skip;
        if (skip) munmap(raw, skip);
        if (span > skip + req.size) munmap(packed + req.size, span - skip - req.size);
        madvise(packed, req.size, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        q40_pack_tensor(packed, w->data, w->ne[2]);
        req.user_addr = (uintptr_t)packed;
    }
#endif
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req);
    // A successful MAP_WEIGHTS owns long-term page pins until file close.
    if (direct_tiles) munmap((void *)(uintptr_t)req.user_addr, req.size);
    if (rc) return NULL;
#ifdef MADV_COLD
    // GGML may own anonymous or private modified pages. Only lower their
    // reclaim priority, never discard data needed by the fallback path.
    if (direct_tiles) {
        uintptr_t first = ((uintptr_t)w->data + mask) & ~mask;
        uintptr_t end = ((uintptr_t)w->data + bytes) & ~mask;
        if (end > first) madvise((void *)first, end - first, MADV_COLD);
    }
#endif
    struct direct_map *map = &direct_maps[direct_count++];
    *map = (struct direct_map){w->data, bytes, req.handle, (uint32_t)delta};
    return map;
}

static int direct_gate_up(const struct ggml_tensor *up, const struct ggml_tensor *gate,
                          const struct ggml_tensor *x, const struct ggml_tensor *ids,
                          struct ggml_tensor *dst, int fused) {
    const int pairs = fused ? 2 : 1;
    if (!ids || ids->ne[1] != 1 || ids->ne[0] <= 0 || ids->ne[0] > OPEN_CDSP_GRAPH_MAX/pairs ||
        (fused && !gate) || x->ne[1] != 1 || x->nb[0] != 4 || x->ne[0] != 2048 ||
        dst->ne[0] != 512 || dst->nb[0] != 4) return -1;
    const int on_dsp = fused && direct_swiglu && ids->ne[0] <= 8;
    const float limit = fused ? swiglu_limit(dst) : 0;
    struct timespec begin, mapped, submitted, finished;
    if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &begin);
    const struct direct_map *maps[2] = {direct_map_tensor(up), direct_map_tensor(gate)};
    if (!maps[0] || (fused && !maps[1])) return -1;
    if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &mapped);
    struct open_cdsp_graph graph = {0};
    for (int i = 0; i < ids->ne[0]; ++i) {
        int32_t e;
        memcpy(&e, (const char *)ids->data + i*ids->nb[0], sizeof(e));
        if (e < 0 || e >= up->ne[2] || (fused && e >= gate->ne[2])) return -1;
        for (int j = 0; j < pairs; ++j) {
            uint32_t slot = graph.count++;
            struct open_cdsp_nn_op *op = &graph.nodes[slot].u.nn;
            op->op = OPEN_CDSP_NN_Q40_DIRECT;
            op->aux0 = on_dsp ? 2 : direct_tiles;
            if (on_dsp) memcpy(&op->fparam0, &limit, sizeof(limit));
            op->n = 512;
            op->count = 2048;
            op->bufs[0] = (struct open_cdsp_nn_buf){maps[j]->handle, maps[j]->delta + e*589824u, 589824, 0};
            op->bufs[1] = (struct open_cdsp_nn_buf){0, CDSP_X_OFF, 2304, 0};
            op->bufs[2] = (struct open_cdsp_nn_buf){0, CDSP_Y_OFF + slot*2048, 2048, 0};
        }
    }
    const float *xp = x->data;
    int8_t act[2048];
    float scale[64];
    for (int b = 0; b < 64; ++b) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) {
            float value = xp[b*32+j];
            if (!isfinite(value)) return -1;
            amax = fmaxf(amax, fabsf(value));
        }
        scale[b] = amax / 127.f;
        float inv = amax > 0 ? 127.f / amax : 0;
        if (!isfinite(inv)) return -1;
        for (int j = 0; j < 32; ++j) act[b*32+j] = (int8_t)lrintf(xp[b*32+j] * inv);
    }
    memcpy(g_arena + CDSP_X_OFF, act, sizeof(act));
    memcpy(g_arena + CDSP_X_OFF + sizeof(act), scale, sizeof(scale));
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (profile_hmx) clock_gettime(CLOCK_MONOTONIC, &submitted);
    if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &graph) || graph.completed != graph.count) return -1;
    if (profile_hmx) {
        clock_gettime(CLOCK_MONOTONIC, &finished);
        direct_map_ns += elapsed_ns(begin, mapped);
        direct_pack_ns += elapsed_ns(mapped, submitted);
        direct_graph_ns += elapsed_ns(submitted, finished);
    }
#ifdef OPEN_CDSP_HMX_Q4_INT8
    g_mt_unpack.active = 2;
    g_mt_unpack.dst = dst;
    g_mt_unpack.routes = ids->ne[0];
    g_mt_unpack.pairs = pairs;
    g_mt_unpack.fused = fused && !on_dsp;
    g_mt_unpack.limit = limit;
#else
    for (int i = 0; i < ids->ne[0]; ++i) {
        float *y = (float *)((char *)dst->data + i * dst->nb[1]);
        const uint8_t *out = g_arena + CDSP_Y_OFF + i*pairs*2048;
        memcpy(y, out, 2048);
        if (fused && !on_dsp) {
            float g[512];
            memcpy(g, out+2048, sizeof(g));
            for (int r = 0; r < 512; ++r) y[r] = swiglu_value(y[r], g[r], limit);
        }
    }
#endif
    direct_routes += ids->ne[0];
    return 0;
}
#endif

static int grouped_decode(const struct ggml_tensor *up, const struct ggml_tensor *gate,
                          const struct ggml_tensor *x, const struct ggml_tensor *ids,
                          struct ggml_tensor *dst, int fused) {
#ifdef OPEN_CDSP_FEATURE_Q40_DIRECT
    if (direct_enabled && ids && ids->ne[1] == 1 && up->type == GGML_TYPE_Q4_0) {
        direct_requested += ids->ne[0];
        if (!direct_gate_up(up, gate, x, ids, dst, fused)) return 0;
        fprintf(stderr, "Q4_0 direct unavailable, using existing path\n");
        direct_enabled = 0;
    }
#endif
    // A dense shared expert / dense FFN uses one implicit route to slice zero.
    const uint32_t routes = ids ? (uint32_t)ids->ne[0] : 1U;
    const uint32_t n_tok = ids ? (uint32_t)ids->ne[1] : (uint32_t)x->ne[1];
    const uint32_t total_routes = routes * n_tok;
    const uint32_t pairs = fused ? 2U : 1U;
    const uint32_t m = dst->ne[0], k = up->ne[0];
    const uint32_t y_stride = (m * sizeof(float) + 127U) & ~127U;
    const size_t slice = fused && !gate ? up->nb[2] / 2 : up->nb[2];
    struct open_cdsp_queue queue = {0};
    uint32_t x_end = CDSP_X_OFF;
    uint64_t bytes = 0;
    ocdsp_wgt_t *weights[OPEN_CDSP_QUEUE_MAX];
    uint32_t x_slot[OPEN_CDSP_QUEUE_MAX];
    uint8_t route_hit[OPEN_CDSP_QUEUE_MAX];
    int job_base[OPEN_CDSP_QUEUE_MAX];
    const uint8_t *miss_ptr[OPEN_CDSP_QUEUE_MAX][2];
    size_t miss_stride[OPEN_CDSP_QUEUE_MAX][2];
    enum ggml_type miss_type[OPEN_CDSP_QUEUE_MAX][2];
    uint32_t hit_cnt = 0, miss_cnt = 0;
    int hmx = g_hmx_decode;
#ifdef OPEN_CDSP_HMX_Q4_INT8
    int q4i8 = g_q4_int8 && g_api;
    float q4_xmin[OPEN_CDSP_QUEUE_MAX], q4_xscale[OPEN_CDSP_QUEUE_MAX];
    float q4_xsum[OPEN_CDSP_QUEUE_MAX][512];
#endif

    if (!routes || !n_tok || total_routes > OPEN_CDSP_QUEUE_MAX / pairs ||
        x->ne[1] < 1 || k > 16384 || !m ||
        (uint64_t)y_stride * total_routes * pairs > (16U << 20) - CDSP_Y_OFF)
        return -1;
    int can_cpu_fb = (up->type == GGML_TYPE_Q3_K || up->type == GGML_TYPE_Q4_K || up->type == GGML_TYPE_Q4_0) &&
                     (!gate || gate->type == up->type);
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < routes; i++) {
            uint32_t idx = t * routes + i;
            int32_t eid = ids ? *(const int32_t *)((const char *)ids->data + t * ids->nb[1] + i * ids->nb[0]) : 0;
            if (eid < 0 || eid >= up->ne[2]) return -1;
            int ok = 1;
            for (uint32_t j = 0; j < pairs; j++) {
                const struct ggml_tensor *src = j && gate ? gate : up;
                const char *ptr = (const char *)src->data + (size_t)eid * src->nb[2];
                if (fused && !gate && !j) ptr += slice;
                miss_ptr[idx][j] = (const uint8_t *)ptr;
                miss_stride[idx][j] = src->nb[1];
                miss_type[idx][j] = src->type;
                ocdsp_wgt_t *w = ok ? get_or_repack_slice(src->type, ptr, m, k, src->nb[1], slice) : NULL;
                if (!w || (w->is_q4k && !w->affine)) {
                    ok = 0;
                    weights[idx*pairs + j] = NULL;
                } else {
                    weights[idx*pairs + j] = w;
                }
            }
            if (ok) {
                route_hit[idx] = 1;
                hit_cnt++;
                for (uint32_t j = 0; j < pairs; j++) {
                    ocdsp_wgt_t *w = weights[idx*pairs + j];
#ifdef OPEN_CDSP_HMX_Q4_INT8
                    if (q4i8 && !use_q4i8_decode(w)) q4i8 = 0;
#endif
                    if (hmx && !use_hmx_decode(w)) hmx = 0;
                }
            } else {
                route_hit[idx] = 0;
                miss_cnt++;
                if (!can_cpu_fb) {
                    log_reject("run_moe_slice", up->type, m, k, x->type, "slice_repack_failed");
                    return -1;
                }
            }
        }
    }
    if (profile_hmx && ids && up->type == GGML_TYPE_Q4_0) {
        q40_routes += total_routes;
        if (hit_cnt && miss_cnt * 2 <= total_routes) q40_admitted += hit_cnt;
    }
    if (!hit_cnt || (miss_cnt > 0 && miss_cnt * 2 > total_routes))
        return -1;
#ifdef OPEN_CDSP_HMX_Q4_INT8
    if (q4i8) hmx = 0;
#endif
    uint32_t x_pack_cnt = 0;
    uint32_t y_cur = CDSP_Y_OFF;
    uint32_t route_y_off[OPEN_CDSP_QUEUE_MAX][2];
    int partner_of[OPEN_CDSP_QUEUE_MAX];
    for (uint32_t i = 0; i < total_routes; i++) partner_of[i] = -1;
#ifdef OPEN_CDSP_HMX_Q4_INT8
    /* MTP-1 (n_tok == 2) expert deduplication: pair identical experts across tok 0 & tok 1
     * into ONE N=2 HVX job (1 DMA pass for both tokens, works for Q4_0/Q4_K AND Q3_K GROUP16!). */
    if (q4i8 && n_tok == 2) {
        for (uint32_t i0 = 0; i0 < routes; i0++) {
            if (!route_hit[i0]) continue;
            ocdsp_wgt_t *w0 = weights[i0 * pairs];
            if (w0->q4i8_q6 || (fused && weights[i0 * pairs + 1]->q4i8_q6)) continue;
            for (uint32_t i1 = 0; i1 < routes; i1++) {
                uint32_t idx1 = routes + i1;
                if (!route_hit[idx1] || partner_of[idx1] >= 0) continue;
                if (weights[idx1 * pairs] == w0 &&
                    (!fused || weights[idx1 * pairs + 1] == weights[i0 * pairs + 1])) {
                    partner_of[i0] = (int)idx1;
                    partner_of[idx1] = (int)i0;
                    break;
                }
            }
        }
    }
#endif
    uint32_t shared_pair_x_off = 0;
    int shared_pair_packed = 0;
    uint32_t shared_xi0 = 0, shared_xi1 = 0;
    for (uint32_t t = 0; t < n_tok; ++t) {
        uint32_t tok_x_off = 0, tok_x_idx = 0;
        int tok_packed = 0;
        int shared_per_tok = (!ids || x->ne[1] == 1);
        for (uint32_t i = 0; i < routes; ++i) {
            uint32_t idx = t * routes + i;
            if (!route_hit[idx]) {
                job_base[idx] = -1;
                continue;
            }
#ifdef OPEN_CDSP_HMX_Q4_INT8
            /* Paired tok 1 route: already emitted as N=2 with its tok 0 partner! */
            if (q4i8 && n_tok == 2 && t == 1 && partner_of[idx] >= 0) {
                continue;
            }
            /* Paired tok 0 route: emit ONE N=2 job serving both tok 0 (idx) and tok 1 (idx1)! */
            if (q4i8 && n_tok == 2 && t == 0 && partner_of[idx] >= 0) {
                uint32_t idx1 = (uint32_t)partner_of[idx];
                uint32_t i1 = idx1 - routes;
                ocdsp_wgt_t *w = weights[idx * pairs];
                uint32_t q4k = (w->q4i8_group16 || w->q4i8_q6) ? w->k_orig : w->k_pad;
                uint32_t x_stride = (((q4k >> 5) * 40U) + 127U) & ~127U;
                uint32_t x_pair_off;
                if (shared_per_tok && shared_pair_packed) {
                    x_pair_off = shared_pair_x_off;
                    x_slot[idx] = shared_xi0;
                    x_slot[idx1] = shared_xi1;
                } else {
                    x_pair_off = x_end;
                    x_end += 2 * 4 * q4k;
                    if (x_end > CDSP_Y_OFF) return -1;
                    const float *xp0 = ids
                        ? (const float *)((const char *)x->data + (i % x->ne[1]) * x->nb[1])
                        : (const float *)((const char *)x->data);
                    const float *xp1 = ids
                        ? (const float *)((const char *)x->data + (i1 % x->ne[1]) * x->nb[1] + x->nb[2])
                        : (const float *)((const char *)x->data + x->nb[1]);
                    uint32_t xi0 = x_pack_cnt++;
                    uint32_t xi1 = x_pack_cnt++;
                    x_slot[idx] = xi0;
                    x_slot[idx1] = xi1;
                    pack_act_u8(g_arena + x_pair_off, xp0, w->k_orig, q4k, &q4_xmin[xi0], &q4_xscale[xi0]);
                    pack_act_u8(g_arena + x_pair_off + x_stride, xp1, w->k_orig, q4k, &q4_xmin[xi1], &q4_xscale[xi1]);
                    if (w->q4i8_bias) {
                        compute_x_block_sums(q4_xsum[xi0], xp0, w->k_orig, q4k);
                        compute_x_block_sums(q4_xsum[xi1], xp1, w->k_orig, q4k);
                    }
                    if (shared_per_tok) {
                        shared_pair_x_off = x_pair_off;
                        shared_xi0 = xi0;
                        shared_xi1 = xi1;
                        shared_pair_packed = 1;
                    }
                }
                job_base[idx] = (int)queue.count;
                job_base[idx1] = (int)queue.count;
                for (uint32_t j = 0; j < pairs; ++j) {
                    ocdsp_wgt_t *wj = weights[idx * pairs + j];
                    uint32_t q4kj = (wj->q4i8_group16 || wj->q4i8_q6) ? wj->k_orig : wj->k_pad;
                    uint32_t y_off = y_cur;
                    y_cur += 2 * y_stride;
                    route_y_off[idx][j] = y_off;
                    route_y_off[idx1][j] = y_off + m * 4U;
                    queue.jobs[queue.count] = (struct open_cdsp_matmul) {
                        .format = OPEN_CDSP_HMX_Q4_INT8,
                        .m = m, .k = q4kj, .n = 2,
                        .weight_handle = g_slabs[wj->q4i8_slab_idx].handle,
                        .weight_offset = wj->q4i8_slab_off,
                        .flags = wj->q4i8_group16 ? OPEN_CDSP_MATMUL_GROUP16 : 0,
                        .x_offset = x_pair_off,
                        .y_offset = y_off,
                    };
                    queue.count++;
                    bytes += wj->q4i8_total_bytes;
                }
                continue;
            }
#endif
            uint32_t x_off = (shared_per_tok && tok_packed) ? tok_x_off : x_end;
            uint32_t xi = (shared_per_tok && tok_packed) ? tok_x_idx : x_pack_cnt;
            x_slot[idx] = xi;
            if (!shared_per_tok || !tok_packed) {
                ocdsp_wgt_t *w = weights[idx*pairs];
                const float *xp = ids
                    ? (const float *)((const char *)x->data + (i % x->ne[1]) * x->nb[1] + t * x->nb[2])
                    : (const float *)((const char *)x->data + t * x->nb[1]);
#ifdef OPEN_CDSP_HMX_Q4_INT8
                if (q4i8) {
                    uint32_t q4k = (w->q4i8_group16 || w->q4i8_q6) ? w->k_orig : w->k_pad;
                    x_end += 4 * q4k;
                    if (x_end > CDSP_Y_OFF) return -1;
                    pack_act_u8(g_arena + x_off, xp, w->k_orig, q4k, &q4_xmin[xi], &q4_xscale[xi]);
                    if (w->q4i8_bias) compute_x_block_sums(q4_xsum[xi], xp, w->k_orig, q4k);
                } else
#endif
                {
                    x_end += hmx ? 4 * w->k_pad :
                        (w->k_pad >> w->compact) + 4 * scale_count(w->k_pad) * (1 + w->affine);
                    if (x_end > CDSP_Y_OFF) return -1;
                    if (hmx) pack_hmx_pair(g_arena + x_off, xp, w);
                    else pack_vector(w, g_arena + x_off, xp, NULL);
                }
                if (shared_per_tok) {
                    tok_x_off = x_off;
                    tok_x_idx = xi;
                    tok_packed = 1;
                }
                x_pack_cnt++;
            }
            job_base[idx] = (int)queue.count;
            for (uint32_t j = 0; j < pairs; ++j) {
                ocdsp_wgt_t *w = weights[idx*pairs + j];
                uint32_t y_off = y_cur;
                y_cur += y_stride;
                route_y_off[idx][j] = y_off;
#ifdef OPEN_CDSP_HMX_Q4_INT8
                if (q4i8) {
                    uint32_t q4k = (w->q4i8_group16 || w->q4i8_q6) ? w->k_orig : w->k_pad;
                    queue.jobs[queue.count] = (struct open_cdsp_matmul) {
                        .format = OPEN_CDSP_HMX_Q4_INT8,
                        .m = m, .k = q4k, .n = 1,
                        .weight_handle = g_slabs[w->q4i8_slab_idx].handle,
                        .weight_offset = w->q4i8_slab_off,
                        .flags = w->q4i8_q6 ? OPEN_CDSP_MATMUL_Q6_U8
                               : (w->q4i8_group16 ? OPEN_CDSP_MATMUL_GROUP16 : 0),
                        .x_offset = x_off,
                        .y_offset = y_off,
                    };
                    queue.count++;
                    bytes += w->q4i8_total_bytes;
                    continue;
                }
#endif
                queue.jobs[queue.count] = (struct open_cdsp_matmul) {
                    .format = hmx ? OPEN_CDSP_Q4_HMX : w->cmd_op == CMD_MATVEC_Q8_SUPER ? OPEN_CDSP_Q8_VECTOR : OPEN_CDSP_Q4_VECTOR,
                    .m = m, .k = w->k_pad, .n = 1,
                    .weight_handle = g_slabs[hmx ? w->hmx_slab_idx : w->slab_idx].handle,
                    .weight_offset = hmx ? w->hmx_slab_off : w->slab_off,
                    .flags = w->affine ? OPEN_CDSP_MATMUL_AFFINE : 0,
                    .x_offset = x_off,
                    .y_offset = y_off,
                };
#ifdef OPEN_CDSP_MATMUL_GROUP16
                if (!hmx && w->compact) {
                    queue.jobs[queue.count].k /= 2;
                    queue.jobs[queue.count].flags |= OPEN_CDSP_MATMUL_GROUP16;
                }
#endif
#ifdef OPEN_CDSP_MATMUL_SHARED_PLANE
                if (!hmx && w->shared_plane) queue.jobs[queue.count].flags |= OPEN_CDSP_MATMUL_SHARED_PLANE;
#endif
#ifdef OPEN_CDSP_MATMUL_PIPELINE
                if (hmx && g_pipeline) queue.jobs[queue.count].flags |= OPEN_CDSP_MATMUL_PIPELINE;
#endif
                queue.count++;
                bytes += hmx ? w->hmx_total_bytes : w->total_bytes;
            }
        }
    }
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
#if defined(OPEN_CDSP_IOC_NN_GRAPH) && defined(OPEN_CDSP_HMX_Q4_INT8)
    /* Single-doorbell pipelined NN_GRAPH (zero-copy slab row_scale/wsum/bias, DMA-pipelined Q4I8!):
     * - fused == 1 (up+gate): ALL 2*routes NODE_Q4I8 FIRST (DMA-pipelined!) + routes DEQUANT_SWIGLU (24 nodes for 8 experts).
     * - fused == 0 (down):    ALL routes NODE_Q4I8 FIRST (DMA-pipelined!) + routes DEQUANT_Q4I8 (+ Q4_K bias on NPU, 16 nodes!). */
    if (g_nn_graph && q4i8 && miss_cnt == 0 && (!fused || swiglu_limit(dst) == 0.0f) &&
        (uint64_t)total_routes * (fused ? 3ULL : 2ULL) <= OPEN_CDSP_GRAPH_MAX) {
        int can_graph = 1;
        uint32_t stride_f = (m * 4u + 127u) & ~127u;
        uint32_t kb_max = 0;
        for (uint32_t idx = 0; can_graph && idx < total_routes; idx++) {
            if (!route_hit[idx]) { can_graph = 0; break; }
            if (fused && (weights[idx * 2]->q4i8_bias || weights[idx * 2 + 1]->q4i8_bias))
                can_graph = 0;
            if (!fused && weights[idx]->q4i8_bias) {
                uint32_t kb_i = weights[idx]->k_pad >> 5;
                if (kb_i > 512u) can_graph = 0;
                if (kb_i > kb_max) kb_max = kb_i;
            }
        }
        uint32_t xsum_stride = ((kb_max * 4u) + 127u) & ~127u;
        uint64_t arena_need = (uint64_t)CDSP_Y_OFF +
            (uint64_t)total_routes * (fused ? 3ULL : 2ULL) * stride_f +
            (uint64_t)x_pack_cnt * xsum_stride;
        if (arena_need > (uint64_t)(16u * 1024u * 1024u)) can_graph = 0;

        if (can_graph) {
            static struct open_cdsp_graph ng;
            memset(&ng, 0, sizeof(ng));
            uint32_t a_cur = CDSP_Y_OFF;
            uint32_t yi_offs[OPEN_CDSP_QUEUE_MAX];
            uint32_t out_offs[OPEN_CDSP_QUEUE_MAX];
            uint32_t xsum_offs[OPEN_CDSP_QUEUE_MAX];

            if (!fused && kb_max > 0) {
                for (uint32_t xi = 0; xi < x_pack_cnt; xi++) {
                    xsum_offs[xi] = a_cur;
                    a_cur += xsum_stride;
                    memcpy(g_arena + xsum_offs[xi], q4_xsum[xi], (size_t)kb_max * sizeof(float));
                }
            }

            /* Phase 1: Emit ALL NODE_Q4I8 nodes consecutively so firmware pipelines DMA/HVX across VTCM banks! */
            for (uint32_t idx = 0; idx < total_routes; idx++) {
                uint32_t jb = (uint32_t)job_base[idx];
                yi_offs[idx] = a_cur;
                if (fused) {
                    a_cur += stride_f * 2u; /* [yi_u, yi_g] contiguous for DEQUANT_SWIGLU! */
                    struct open_cdsp_graph_node *n0 = &ng.nodes[ng.count++];
                    n0->kind = OPEN_CDSP_GRAPH_NODE_Q4I8;
                    n0->u.mm = queue.jobs[jb];
                    n0->u.mm.y_offset = yi_offs[idx];

                    struct open_cdsp_graph_node *n1 = &ng.nodes[ng.count++];
                    n1->kind = OPEN_CDSP_GRAPH_NODE_Q4I8;
                    n1->u.mm = queue.jobs[jb + 1];
                    n1->u.mm.y_offset = yi_offs[idx] + stride_f;
                } else {
                    a_cur += stride_f;
                    struct open_cdsp_graph_node *n0 = &ng.nodes[ng.count++];
                    n0->kind = OPEN_CDSP_GRAPH_NODE_Q4I8;
                    n0->u.mm = queue.jobs[jb];
                    n0->u.mm.y_offset = yi_offs[idx];
                }
            }

            /* Phase 2: Emit fused DEQUANT_SWIGLU (fused=1) or DEQUANT_Q4I8+bias (fused=0) reading zero-copy slabs! */
            for (uint32_t idx = 0; idx < total_routes; idx++) {
                uint32_t xi = x_slot[idx];
                uint32_t yout = a_cur;
                a_cur += stride_f;
                out_offs[idx] = yout;

                if (fused) {
                    ocdsp_wgt_t *wu = weights[idx * 2];
                    ocdsp_wgt_t *wg = weights[idx * 2 + 1];
                    uint32_t hu = g_slabs[wu->q4i8_slab_idx].handle;
                    uint32_t hg = g_slabs[wg->q4i8_slab_idx].handle;
                    struct open_cdsp_graph_node *nn = &ng.nodes[ng.count++];
                    nn->kind = OPEN_CDSP_GRAPH_NODE_NN;
                    nn->u.nn = (struct open_cdsp_nn_op){
                        .op = OPEN_CDSP_NN_DEQUANT_SWIGLU, .n = m, .aux0 = stride_f,
                        .fparam0 = ocdsp_f2u(q4_xscale[xi]), .fparam1 = ocdsp_f2u(q4_xmin[xi]),
                        .bufs = {
                            {0,  yi_offs[idx],              m * 4u, 0},
                            {hu, (uint32_t)wu->q4i8_rs_off, m * 4u, 0},
                            {hu, (uint32_t)wu->q4i8_ws_off, m * 4u, 0},
                            {hg, (uint32_t)wg->q4i8_rs_off, m * 4u, 0},
                            {hg, (uint32_t)wg->q4i8_ws_off, m * 4u, 0},
                            {0,  yout,                      m * 4u, 0},
                        },
                    };
                } else {
                    ocdsp_wgt_t *wu = weights[idx];
                    uint32_t hu = g_slabs[wu->q4i8_slab_idx].handle;
                    uint32_t kb_i = wu->q4i8_bias ? (wu->k_pad >> 5) : 0u;
                    struct open_cdsp_graph_node *nn = &ng.nodes[ng.count++];
                    nn->kind = OPEN_CDSP_GRAPH_NODE_NN;
                    nn->u.nn = (struct open_cdsp_nn_op){
                        .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = m, .aux0 = 1, .aux1 = kb_i,
                        .fparam0 = ocdsp_f2u(q4_xscale[xi]), .fparam1 = ocdsp_f2u(q4_xmin[xi]),
                        .bufs = {
                            {0,  yi_offs[idx],                m * 4u, 0},
                            {hu, (uint32_t)wu->q4i8_rs_off,   m * 4u, 0},
                            {hu, (uint32_t)wu->q4i8_ws_off,   m * 4u, 0},
                            {0,  yout,                        m * 4u, 0},
                            {0,  kb_i ? xsum_offs[xi] : 0u,   kb_i * 4u, 0},
                            {hu, (uint32_t)wu->q4i8_bias_off, kb_i ? m * kb_i * 4u : 0u, 0},
                        },
                    };
                }
            }

            if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_NN_GRAPH, &ng) == 0 && ng.completed == ng.count) {
                clock_gettime(CLOCK_MONOTONIC, &end);
                for (uint32_t t = 0; t < n_tok; t++) {
                    for (uint32_t i = 0; i < routes; i++) {
                        uint32_t idx = t * routes + i;
                        float *y = ids
                            ? (float *)((char *)dst->data + i * dst->nb[1] + t * dst->nb[2])
                            : (float *)((char *)dst->data + t * dst->nb[1]);
                        memcpy(y, g_arena + out_offs[idx], (size_t)m * sizeof(float));
                    }
                }
                decode_q4i8 += queue.count;
                g_stat_calls += queue.count;
                g_stat_nn_graphs++;
                g_stat_bytes += bytes;
                g_stat_ms += (end.tv_sec - begin.tv_sec) * 1e3 + (end.tv_nsec - begin.tv_nsec) * 1e-6;
                return 0;
            }
        }
    }
#endif
#ifdef OPEN_CDSP_IOC_SUBMIT_START
    if (miss_cnt > 0) {
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_SUBMIT_START, &queue)) return -1;
        /* Overlap cold-expert CPU matvecs with CDSP running the hot experts! */
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint32_t i = 0; i < routes; i++) {
                uint32_t idx = t * routes + i;
                if (route_hit[idx]) continue;
                const float *xp = ids
                    ? (const float *)((const char *)x->data + (i % x->ne[1]) * x->nb[1] + t * x->nb[2])
                    : (const float *)((const char *)x->data + t * x->nb[1]);
                float *y = ids
                    ? (float *)((char *)dst->data + i * dst->nb[1] + t * dst->nb[2])
                    : (float *)((char *)dst->data + t * dst->nb[1]);
                if (fused) {
                    float tmp_u[m], tmp_g[m];
                    float limit = swiglu_limit(dst);
                    cpu_fallback_matvec(miss_type[idx][0], miss_ptr[idx][0], miss_stride[idx][0], xp, tmp_u, m, k);
                    cpu_fallback_matvec(miss_type[idx][1], miss_ptr[idx][1], miss_stride[idx][1], xp, tmp_g, m, k);
                    for (uint32_t r = 0; r < m; ++r)
                        y[r] = swiglu_value(tmp_u[r], tmp_g[r], limit);
                } else {
                    cpu_fallback_matvec(miss_type[idx][0], miss_ptr[idx][0], miss_stride[idx][0], xp, y, m, k);
                }
            }
        }
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_SUBMIT_WAIT, &queue) || queue.completed != queue.count) return -1;
    } else
#endif
    {
        if (open_cdsp_npu_ioctl(OPEN_CDSP_IOC_SUBMIT, &queue) || queue.completed != queue.count) return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
#ifdef OPEN_CDSP_HMX_Q4_INT8
    if (q4i8 && ids && total_routes >= 2) {
        g_mt_unpack.active = 1;
        g_mt_unpack.fused = fused;
        g_mt_unpack.m = m;
        g_mt_unpack.n_tok = n_tok;
        g_mt_unpack.routes = routes;
        g_mt_unpack.total_routes = total_routes;
        g_mt_unpack.pairs = pairs;
        g_mt_unpack.limit = fused ? swiglu_limit(dst) : 0.0f;
        g_mt_unpack.ids = ids;
        g_mt_unpack.dst = dst;
        uint32_t kb_xsum = (k >> 5);
        if (kb_xsum > 512u) kb_xsum = 512u;
        for (uint32_t xi = 0; xi < x_pack_cnt; xi++) {
            g_mt_unpack.xmin[xi] = q4_xmin[xi];
            g_mt_unpack.xscale[xi] = q4_xscale[xi];
            memcpy(g_mt_unpack.xsum[xi], q4_xsum[xi], (size_t)kb_xsum * sizeof(float));
        }
        for (uint32_t idx = 0; idx < total_routes; idx++) {
            g_mt_unpack.route_hit[idx] = (uint8_t)route_hit[idx];
            if (!route_hit[idx]) continue;
            g_mt_unpack.y_off_u[idx] = route_y_off[idx][0];
            g_mt_unpack.y_off_g[idx] = fused ? route_y_off[idx][1] : 0;
            g_mt_unpack.x_slot[idx] = x_slot[idx];
            g_mt_unpack.wu[idx] = weights[idx * pairs];
            g_mt_unpack.wg[idx] = fused ? weights[idx * pairs + 1] : NULL;
        }
        decode_q4i8 += queue.count;
        g_stat_calls += queue.count;
        g_stat_queues++;
        g_stat_bytes += bytes;
        g_stat_ms += (end.tv_sec - begin.tv_sec) * 1e3 + (end.tv_nsec - begin.tv_nsec) * 1e-6;
        return 0;
    }
#endif
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < routes; i++) {
            uint32_t idx = t * routes + i;
            if (!route_hit[idx]) continue;
            const float *a = (const float *)(g_arena + route_y_off[idx][0]);
            float *y = ids
                ? (float *)((char *)dst->data + i * dst->nb[1] + t * dst->nb[2])
                : (float *)((char *)dst->data + t * dst->nb[1]);
#ifdef OPEN_CDSP_HMX_Q4_INT8
            if (q4i8) {
                uint32_t xi = x_slot[idx];
                ocdsp_wgt_t *wu = weights[idx*pairs];
                if (fused) {
                    ocdsp_wgt_t *wg = weights[idx*pairs + 1];
                    const int32_t *ai = (const int32_t *)a;
                    const int32_t *gi = (const int32_t *)(g_arena + route_y_off[idx][1]);
                    float limit = swiglu_limit(dst);
                    float tmp_u[m], tmp_g[m];
                    unpack_q4i8_y(tmp_u, ai, wu, m, q4_xmin[xi], q4_xscale[xi]);
                    if (wu->q4i8_bias) add_q4i8_bias(tmp_u, wu, m, q4_xsum[xi]);
                    unpack_q4i8_y(tmp_g, gi, wg, m, q4_xmin[xi], q4_xscale[xi]);
                    if (wg->q4i8_bias) add_q4i8_bias(tmp_g, wg, m, q4_xsum[xi]);
                    for (uint32_t r = 0; r < m; ++r)
                        y[r] = swiglu_value(tmp_u[r], tmp_g[r], limit);
                } else {
                    unpack_q4i8_y(y, (const int32_t *)a, wu, m, q4_xmin[xi], q4_xscale[xi]);
                    if (wu->q4i8_bias) add_q4i8_bias(y, wu, m, q4_xsum[xi]);
                }
                continue;
            }
#endif
            if (fused) {
                const float *g = (const float *)(g_arena + route_y_off[idx][1]);
                float limit = swiglu_limit(dst);
                for (uint32_t r = 0; r < m; ++r) {
                    float up_value = hmx ? ((const __fp16 *)a)[2*r] : a[r];
                    float gate_value = hmx ? ((const __fp16 *)g)[2*r] : g[r];
                    y[r] = swiglu_value(up_value, gate_value, limit);
                }
            } else if (hmx) {
                unpack_hmx_pair(y, a, m);
            } else {
                memcpy(y, a, m * sizeof(float));
            }
        }
    }
#ifdef OPEN_CDSP_HMX_Q4_INT8
    if (q4i8) decode_q4i8 += queue.count;
#endif
    if (hmx) decode_queued += queue.count;
    g_stat_calls += queue.count;
    g_stat_queues++;
    g_stat_bytes += bytes;
    g_stat_ms += (end.tv_sec - begin.tv_sec) * 1e3 + (end.tv_nsec - begin.tv_nsec) * 1e-6;
    return 0;
}
#endif

/* Build stable per-expert lists in one reverse pass. Only the busiest
 * expert needs scratch space, even with many routes per token. */
static int run_experts(const struct ggml_tensor *up, const struct ggml_tensor *gate,
                       const struct ggml_tensor *x, const struct ggml_tensor *ids,
                       struct ggml_tensor *dst, int fused) {
    if (ids->ne[0] <= 0 || ids->ne[1] <= 0 || ids->ne[0] > UINT32_MAX / ids->ne[1] ||
        x->ne[1] <= 0 || up->ne[2] <= 0 || up->ne[2] > INT32_MAX) return -1;
    const uint32_t routes = ids->ne[0], total = routes * ids->ne[1], experts = up->ne[2];
    const uint32_t m = dst->ne[0], k = up->ne[0];
    const size_t slice = fused && !gate ? up->nb[2] / 2 : up->nb[2];
    struct bucket { uint32_t head, count; };
    struct bucket *b = calloc(experts, sizeof(*b));
    uint32_t *next = malloc((size_t)total * sizeof(*next));
    uint32_t peak = 0;
    const float **xs = NULL;
    float **ys = NULL, **gs = NULL, *tmp = NULL;
    int rc = -1;
    if (!next || !b) goto done;
    for (uint32_t i = total; i; --i) {
        const size_t off = (i-1)/routes * ids->nb[1] + (i-1)%routes * ids->nb[0];
        int32_t e = *(const int32_t *)((const char *)ids->data + off);
        if (e < 0 || (uint32_t)e >= experts) goto done;
        next[i-1] = b[e].head;
        b[e].head = i;
        if (++b[e].count > peak) peak = b[e].count;
    }
    xs = malloc(peak * sizeof(*xs));
    ys = malloc(peak * sizeof(*ys));
    if (fused) {
        gs = malloc(peak * sizeof(*gs));
        tmp = malloc((size_t)peak * m * sizeof(*tmp));
        if (!gs || !tmp) goto done;
        for (uint32_t i = 0; i < peak; i++) gs[i] = tmp + (size_t)i * m;
    }
    if (!xs || !ys) goto done;
    for (uint32_t e = 0; e < experts; ++e) {
        if (!b[e].count) continue;
        uint32_t n = 0;
        for (uint32_t i = b[e].head; i; i = next[i-1]) {
            uint32_t route = (i-1)%routes, token = (i-1)/routes;
            xs[n] = (const float *)((const char *)x->data +
                    (route % x->ne[1]) * x->nb[1] + token * x->nb[2]);
            ys[n++] = (float *)((char *)dst->data + route * dst->nb[1] + token * dst->nb[2]);
        }
        const char *base = (const char *)up->data + e * up->nb[2];
        const char *u = fused && !gate ? base + slice : base;
        ocdsp_wgt_t *w = get_or_repack_slice(up->type, u, m, k, up->nb[1], slice);
        if (!w) { log_reject("run_moe_multi", up->type, m, k, x->type, "multi_repack_failed"); goto done; }
        if (run_wgt_ptrs(w, xs, ys, n, 0, 0)) goto done;
        if (!fused) continue;
        const char *g = gate ? (const char *)gate->data + e * gate->nb[2] : base;
        w = get_or_repack_slice(up->type, g, m, k, gate ? gate->nb[1] : up->nb[1], slice);
        if (!w) { log_reject("run_moe_multi_gate", up->type, m, k, x->type, "multi_gate_repack_failed"); goto done; }
        if (run_wgt_ptrs(w, xs, gs, n, 0, 0)) goto done;
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t r = 0; r < m; ++r)
                ys[i][r] = swiglu_value(ys[i][r], gs[i][r], swiglu_limit(dst));
    }
    rc = 0;
done:
    free(tmp);
    free(gs);
    free(ys);
    free(xs);
    free(next);
    free(b);
    return rc;
}

/* =========================== MoE MUL_MAT_ID & FUSED UP/GATE =========================== */

int open_cdsp_can_mul_mat_id(const struct ggml_tensor *src0,
                             const struct ggml_tensor *src1,
                             const struct ggml_tensor *ids,
                             const struct ggml_tensor *dst);
int open_cdsp_mul_mat_id_run(const struct ggml_tensor *src0,
                             const struct ggml_tensor *src1,
                             const struct ggml_tensor *ids,
                             struct ggml_tensor *dst);
int open_cdsp_can_moe_fused_up_gate(const struct ggml_tensor *dst);
int open_cdsp_moe_fused_up_gate_run(struct ggml_tensor *dst);

static int can_mul_mat_id_impl(const struct ggml_tensor *src0,
                               const struct ggml_tensor *src1,
                               const struct ggml_tensor *ids,
                               const struct ggml_tensor *dst) {
    int st = __atomic_load_n(&g_inited, __ATOMIC_ACQUIRE);
    if (st < 0) return 0;
    if (st == 0 && open_cdsp_init() != 0) return 0;
    if (!g_moe_en) return 0;
    if (!g_prefill_en && ids->ne[1] > 2) return 0;

    if (!supported_weight(src0->type))
        return 0;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32)
        return 0;
    if (src0->ne[3] != 1 || src1->ne[3] != 1) return 0;
    if (!valid_width(src0->type, src0->ne[0])) return 0;
    if (src0->ne[1] != dst->ne[0] || src0->ne[1] < 16 || src0->ne[1] > 262144) return 0;
    return 1;
}

int open_cdsp_can_mul_mat_id(const struct ggml_tensor *src0,
                             const struct ggml_tensor *src1,
                             const struct ggml_tensor *ids,
                             const struct ggml_tensor *dst) {
    int ok = can_mul_mat_id_impl(src0, src1, ids, dst);
    if (!ok && g_reject_log &&
        (src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q4_K ||
         src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q8_0))
        log_reject("mul_mat_id", src0->type, (uint32_t)src0->ne[1],
                   (uint32_t)src0->ne[0], src1->type, can_why_id(src0, src1, ids, dst));
    return ok;
}

int open_cdsp_mul_mat_id_run(const struct ggml_tensor *src0,
                             const struct ggml_tensor *src1,
                             const struct ggml_tensor *ids,
                             struct ggml_tensor *dst) {
    const int n_ids = (int)ids->ne[0];
    const int n_tok = (int)ids->ne[1];
    const int n_exp = (int)src0->ne[2];
    const uint32_t m = (uint32_t)src0->ne[1];
    const uint32_t k = (uint32_t)src0->ne[0];
#ifdef OPEN_CDSP_HMX_Q4_INT8
    g_mt_unpack.active = 0;
    if (g_precache) precache_moe_tensor(src0);
#endif

#ifdef OPEN_CDSP_IOC_SUBMIT
    if (g_queue && n_tok >= 1 && (uint64_t)n_ids * (uint64_t)n_tok <= OPEN_CDSP_QUEUE_MAX)
        return grouped_decode(src0, NULL, src1, ids, dst, 0);
#endif
    /* Fast path for single-token decode (n_tok == 1): no grouping overhead! */
    if (n_tok == 1) {
        for (int i1 = 0; i1 < n_ids; i1++) {
            int32_t cur_a = *(const int32_t *)((const char *)ids->data + i1 * ids->nb[0]);
            if (cur_a < 0 || cur_a >= n_exp) {
                float *yd = (float *)((char *)dst->data + (size_t)i1 * dst->nb[1]);
                memset(yd, 0, (size_t)m * sizeof(float));
                continue;
            }
            const char *wptr = (const char *)src0->data + (size_t)cur_a * src0->nb[2];
            ocdsp_wgt_t *w = get_or_repack_slice(src0->type, wptr, m, k, src0->nb[1], src0->nb[2]);
            if (!w) return -1;
            const float *xp = (const float *)((const char *)src1->data + (size_t)(i1 % src1->ne[1]) * src1->nb[1]);
            float *yp = (float *)((char *)dst->data + (size_t)i1 * dst->nb[1]);
            if (run_wgt_ptrs(w, &xp, &yp, 1, 0, 0) != 0) return -1;
        }
        return 0;
    }

    return run_experts(src0, NULL, src1, ids, dst, 0);
}

int open_cdsp_can_moe_fused_up_gate(const struct ggml_tensor *dst) {
    int st = __atomic_load_n(&g_inited, __ATOMIC_ACQUIRE);
    if (st < 0) return 0;
    if (st == 0 && open_cdsp_init() != 0) return 0;
    if (!g_moe_en) return 0;

    const struct ggml_tensor *src0_1 = dst->src[0];
    const struct ggml_tensor *src0_2 = dst->src[1];
    const struct ggml_tensor *src1   = dst->src[2];
    const struct ggml_tensor *ids    = dst->src[3];
#ifdef OPEN_CDSP_HMX_Q4_INT8
    g_mt_unpack.active = 0;
    if (g_precache) {
        precache_moe_tensor(src0_1);
        if (src0_2) precache_moe_tensor(src0_2);
    }
#endif
    const struct ggml_tensor *up_b   = dst->src[4];
    const struct ggml_tensor *gate_b = dst->src[5];
    if (!src0_1 || !src1 || !ids) return 0;
    if (!g_prefill_en && ids->ne[1] > 2) return 0;
    if (up_b != NULL || gate_b != NULL) return 0;
    if (dst->op_params[0] != GGML_UNARY_OP_SILU) return 0;
    if (!supported_weight(src0_1->type))
        return 0;
    if (src0_2 && (src0_2->type != src0_1->type || src0_2->ne[0] != src0_1->ne[0] ||
                   src0_2->ne[1] != src0_1->ne[1] || src0_2->ne[2] != src0_1->ne[2])) return 0;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32)
        return 0;
    uint32_t m = src0_2 ? (uint32_t)src0_1->ne[1] : (uint32_t)(src0_1->ne[1] / 2);
    if (!valid_width(src0_1->type, src0_1->ne[0])) return 0;
    if (m != dst->ne[0] || m < 16 || m > 262144) return 0;
    return 1;
}

int open_cdsp_moe_fused_up_gate_run(struct ggml_tensor *dst) {
    const struct ggml_tensor *src0_1 = dst->src[0];
    const struct ggml_tensor *src0_2 = dst->src[1];
    const struct ggml_tensor *src1   = dst->src[2];
    const struct ggml_tensor *ids    = dst->src[3];
#ifdef OPEN_CDSP_HMX_Q4_INT8
    g_mt_unpack.active = 0;
    if (g_precache) {
        precache_moe_tensor(src0_1);
        if (src0_2) precache_moe_tensor(src0_2);
    }
#endif

#ifdef OPEN_CDSP_IOC_SUBMIT
    if (g_queue && ids->ne[1] >= 1 && (uint64_t)ids->ne[0] * (uint64_t)ids->ne[1] * 2ULL <= OPEN_CDSP_QUEUE_MAX)
        return grouped_decode(src0_1, src0_2, src1, ids, dst, 1);
#endif
    return run_experts(src0_1, src0_2, src1, ids, dst, 1);
}

// Used by the optional ik_llama scheduler patch. The submitter keeps the
// normal blocking ioctl and mapping lifetime while its team consumes rows.
uint8_t *open_cdsp_stream_prepare(struct ggml_tensor *dst);
int open_cdsp_stream_submit(struct ggml_tensor *dst);

uint8_t *open_cdsp_stream_prepare(struct ggml_tensor *dst) {
#if defined(OPEN_CDSP_FEATURE_Q40_SWIGLU) && defined(OPEN_CDSP_IOC_SUBMIT)
    if (!open_cdsp_can_moe_fused_up_gate(dst) || !direct_enabled || !direct_swiglu ||
        !dst->src[1] || dst->src[0]->type != GGML_TYPE_Q4_0 ||
        dst->src[3]->ne[0] != 8 || dst->src[3]->ne[1] != 1) return NULL;
    uint8_t *base = g_arena + CDSP_Y_OFF;
    for (int i = 0; i < 8; ++i)
        *(volatile uint32_t *)(base + 4096*i + 2048) = 0;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return base;
#else
    (void)dst;
    return NULL;
#endif
}

int open_cdsp_stream_submit(struct ggml_tensor *dst) {
#if defined(OPEN_CDSP_FEATURE_Q40_SWIGLU) && defined(OPEN_CDSP_IOC_SUBMIT)
    direct_requested += 8;
    return direct_gate_up(dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst, 1);
#else
    (void)dst;
    return -1;
#endif
}

int open_cdsp_shared_gate(struct ggml_tensor *dst);
int open_cdsp_shared_gate(struct ggml_tensor *dst) {
#ifdef OPEN_CDSP_IOC_SUBMIT
    const struct ggml_tensor *up = dst->src[0], *gate = dst->src[1], *x = dst->src[2];
    if (!up || !gate || !x || x->ne[1] < 1 || x->ne[1] != dst->ne[1] ||
        (uint64_t)x->ne[1] * 2ULL > OPEN_CDSP_QUEUE_MAX ||
        x->type != GGML_TYPE_F32 || dst->op_params[0] != GGML_UNARY_OP_SILU ||
        up->type != gate->type || up->ne[1] != gate->ne[1] || up->ne[1] != dst->ne[0] ||
        !open_cdsp_can_mul_mat(up, x, dst) || !open_cdsp_can_mul_mat(gate, x, dst) ||
        !g_queue) return -1;
    return grouped_decode(up, gate, x, NULL, dst, 1);
#else
    (void)dst;
    return -1;
#endif
}
