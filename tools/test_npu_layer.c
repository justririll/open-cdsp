#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "../driver/open_cdsp_uapi.h"

static uint32_t f2u(float f) { union { float f; uint32_t u; } v = { f }; return v.u; }
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static double cpu_ms(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000.0 +
           (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-3;
}

static size_t q4i8_bytes(uint32_t m, uint32_t k) {
    return (size_t)(m / 32) * (k / 128) * 2176ULL;
}

static void add_nn(struct open_cdsp_graph *g, struct open_cdsp_nn_op nn) {
    struct open_cdsp_graph_node *n = &g->nodes[g->count++];
    n->kind = OPEN_CDSP_GRAPH_NODE_NN;
    n->u.nn = nn;
}

static void add_mm(struct open_cdsp_graph *g, uint32_t m, uint32_t k,
                   uint32_t wh, uint32_t woff, uint32_t xoff, uint32_t yoff) {
    struct open_cdsp_graph_node *n = &g->nodes[g->count++];
    n->kind = OPEN_CDSP_GRAPH_NODE_Q4I8;
    n->u.mm = (struct open_cdsp_matmul){
        .format = OPEN_CDSP_HMX_Q4_INT8, .m = m, .k = k, .n = 1,
        .weight_handle = wh, .weight_offset = woff,
        .x_offset = xoff, .y_offset = yoff,
    };
}

int main(void) {
    int fd = open("/dev/open-cdsp", O_RDWR);
    if (fd < 0) { perror("open /dev/open-cdsp"); return 1; }
    struct open_cdsp_caps caps = {0};
    ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps);
    uint8_t *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw);

    /* Qwen3-4B exact layer dimensions */
    const uint32_t H = 2560, Q_DIM = 4096, KV_DIM = 1024, FFN = 9728;
    const uint32_t N_HEADS = 32, N_KV = 8, HD = 128, MAX_SEQ = 256, POS = 127;

    /* Allocate 1 contiguous 64 MB weight slab for all 7 matrices of a Qwen3-4B layer (~55 MB) */
    size_t off_q    = 0;
    size_t off_k    = (off_q    + q4i8_bytes(Q_DIM, H)   + 4095) & ~4095ULL;
    size_t off_v    = (off_k    + q4i8_bytes(KV_DIM, H)  + 4095) & ~4095ULL;
    size_t off_o    = (off_v    + q4i8_bytes(KV_DIM, H)  + 4095) & ~4095ULL;
    size_t off_gate = (off_o    + q4i8_bytes(H, Q_DIM)   + 4095) & ~4095ULL;
    size_t off_up   = (off_gate + q4i8_bytes(FFN, H)     + 4095) & ~4095ULL;
    size_t off_down = (off_up   + q4i8_bytes(FFN, H)     + 4095) & ~4095ULL;
    size_t w_total  = (off_down + q4i8_bytes(H, FFN)     + 4095) & ~4095ULL;

    void *w_ptr = NULL;
    if (posix_memalign(&w_ptr, 4096, w_total)) return 1;
    memset(w_ptr, 0x88, w_total);
    struct open_cdsp_map_req mw = { .user_addr = (uint64_t)(uintptr_t)w_ptr, .size = w_total };
    if (ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &mw)) { perror("MAP_USER weights"); return 1; }
    struct open_cdsp_sync_req sw = { .handle = mw.handle, .dir = OPEN_CDSP_SYNC_FOR_DEVICE };
    ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &sw);

    /* KV-cache in MAP_USER */
    size_t kv_bytes = (size_t)MAX_SEQ * N_KV * HD * sizeof(float);
    void *kc_ptr = NULL, *vc_ptr = NULL;
    if (posix_memalign(&kc_ptr, 4096, kv_bytes) || posix_memalign(&vc_ptr, 4096, kv_bytes)) return 1;
    memset(kc_ptr, 0, kv_bytes);
    memset(vc_ptr, 0, kv_bytes);
    struct open_cdsp_map_req mk = { .user_addr = (uint64_t)(uintptr_t)kc_ptr, .size = kv_bytes };
    struct open_cdsp_map_req mv = { .user_addr = (uint64_t)(uintptr_t)vc_ptr, .size = kv_bytes };
    ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &mk);
    ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &mv);

    /* Arena layout (all 4 KB aligned, inside 16 MB arena) */
    const uint32_t A_X       = 0x000000; /* hidden state x[2560] f32 */
    const uint32_t A_NORM    = 0x004000; /* normed x[2560] f32 */
    const uint32_t A_NW1     = 0x008000; /* rmsnorm weights[2560] f32 */
    const uint32_t A_QNW     = 0x00C000; /* qk-norm weights[128] f32 */
    const uint32_t A_RS      = 0x010000; /* row_scales[9728] f32 */
    const uint32_t A_QX      = 0x020000; /* quantized x buffer (up to 9728/32*40 = 12 KB) */
    const uint32_t A_META    = 0x030000; /* [x_min, x_scale] 8 bytes */
    const uint32_t A_YI      = 0x040000; /* int32 matmul out (up to 9728*4 = 38 KB) */
    const uint32_t A_Q       = 0x060000; /* Q[4096] f32 */
    const uint32_t A_K       = 0x068000; /* K[1024] f32 */
    const uint32_t A_V       = 0x06C000; /* V[1024] f32 */
    const uint32_t A_ATTN    = 0x070000; /* Attn out[4096] f32 */
    const uint32_t A_GATE    = 0x080000; /* Gate[9728] f32 */
    const uint32_t A_UP      = 0x090000; /* Up[9728] f32 */
    const uint32_t A_SWI     = 0x0A0000; /* SwiGLU[9728] f32 */
    const uint32_t A_TMP     = 0x0B0000; /* O_proj / Down_proj out[2560] f32 */

    float *px = (float *)(arena + A_X);
    float *pnw = (float *)(arena + A_NW1);
    float *pqnw = (float *)(arena + A_QNW);
    float *prs = (float *)(arena + A_RS);
    for (uint32_t i = 0; i < H; i++) { px[i] = 0.1f * sinf((float)i * 0.1f); pnw[i] = 1.0f; }
    for (uint32_t i = 0; i < HD; i++) pqnw[i] = 1.0f;
    for (uint32_t i = 0; i < FFN; i++) prs[i] = 0.001f;

    /* Build ONE 27-node graph executing an ENTIRE Qwen3-4B transformer layer 100% on NPU! */
    struct open_cdsp_graph *g = calloc(1, sizeof(*g));
    /* 1. Pre-attn RMSNorm + Quant */
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_RMSNORM, .n = H, .count = 1, .fparam0 = f2u(1e-6f),
        .bufs = { {0, A_X, H*4, 0}, {0, A_NW1, H*4, 0}, {0}, {0, A_NORM, H*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_QUANT_Q4I8, .n = H,
        .bufs = { {0, A_NORM, H*4, 0}, {0}, {0}, {0, A_QX, (H/32)*40, 0}, {0, A_META, 8, 0} } });
    /* 2. Q, K, V matmuls + dequants */
    add_mm(g, Q_DIM, H, mw.handle, (uint32_t)off_q, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = Q_DIM,
        .bufs = { {0, A_YI, Q_DIM*4, 0}, {0, A_RS, Q_DIM*4, 0}, {0}, {0, A_Q, Q_DIM*4, 0}, {0, A_META, 8, 0} } });
    add_mm(g, KV_DIM, H, mw.handle, (uint32_t)off_k, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = KV_DIM,
        .bufs = { {0, A_YI, KV_DIM*4, 0}, {0, A_RS, KV_DIM*4, 0}, {0}, {0, A_K, KV_DIM*4, 0}, {0, A_META, 8, 0} } });
    add_mm(g, KV_DIM, H, mw.handle, (uint32_t)off_v, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = KV_DIM,
        .bufs = { {0, A_YI, KV_DIM*4, 0}, {0, A_RS, KV_DIM*4, 0}, {0}, {0, A_V, KV_DIM*4, 0}, {0, A_META, 8, 0} } });
    /* 3. QK-Norm + RoPE */
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_RMSNORM, .n = HD, .count = N_HEADS, .fparam0 = f2u(1e-6f),
        .bufs = { {0, A_Q, Q_DIM*4, 0}, {0, A_QNW, HD*4, 0}, {0}, {0, A_Q, Q_DIM*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_RMSNORM, .n = HD, .count = N_KV, .fparam0 = f2u(1e-6f),
        .bufs = { {0, A_K, KV_DIM*4, 0}, {0, A_QNW, HD*4, 0}, {0}, {0, A_K, KV_DIM*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_ROPE, .n = HD, .count = N_HEADS, .aux0 = POS, .fparam0 = f2u(1e6f),
        .bufs = { {0, A_Q, Q_DIM*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_ROPE, .n = HD, .count = N_KV, .aux0 = POS, .fparam0 = f2u(1e6f),
        .bufs = { {0, A_K, KV_DIM*4, 0} } });
    /* 4. 4-thread GQA Attention */
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_GQA_ATTN, .n = HD, .count = N_HEADS, .aux0 = N_KV, .aux1 = POS,
        .fparam0 = f2u(1.0f / sqrtf((float)HD)),
        .bufs = { {0, A_Q, Q_DIM*4, 0}, {0, A_K, KV_DIM*4, 0}, {0, A_V, KV_DIM*4, 0},
                  {mk.handle, 0, (uint32_t)kv_bytes, 0}, {mv.handle, 0, (uint32_t)kv_bytes, 0},
                  {0, A_ATTN, Q_DIM*4, 0} } });
    /* 5. O_proj + Residual */
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_QUANT_Q4I8, .n = Q_DIM,
        .bufs = { {0, A_ATTN, Q_DIM*4, 0}, {0}, {0}, {0, A_QX, (Q_DIM/32)*40, 0}, {0, A_META, 8, 0} } });
    add_mm(g, H, Q_DIM, mw.handle, (uint32_t)off_o, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = H,
        .bufs = { {0, A_YI, H*4, 0}, {0, A_RS, H*4, 0}, {0}, {0, A_TMP, H*4, 0}, {0, A_META, 8, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_ADD, .n = H,
        .bufs = { {0, A_X, H*4, 0}, {0, A_TMP, H*4, 0}, {0}, {0, A_X, H*4, 0} } });
    /* 6. Post-attn RMSNorm + Quant + Gate/Up + SwiGLU + Down + Residual */
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_RMSNORM, .n = H, .count = 1, .fparam0 = f2u(1e-6f),
        .bufs = { {0, A_X, H*4, 0}, {0, A_NW1, H*4, 0}, {0}, {0, A_NORM, H*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_QUANT_Q4I8, .n = H,
        .bufs = { {0, A_NORM, H*4, 0}, {0}, {0}, {0, A_QX, (H/32)*40, 0}, {0, A_META, 8, 0} } });
    add_mm(g, FFN, H, mw.handle, (uint32_t)off_gate, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = FFN,
        .bufs = { {0, A_YI, FFN*4, 0}, {0, A_RS, FFN*4, 0}, {0}, {0, A_GATE, FFN*4, 0}, {0, A_META, 8, 0} } });
    add_mm(g, FFN, H, mw.handle, (uint32_t)off_up, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = FFN,
        .bufs = { {0, A_YI, FFN*4, 0}, {0, A_RS, FFN*4, 0}, {0}, {0, A_UP, FFN*4, 0}, {0, A_META, 8, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_SWIGLU, .n = FFN,
        .bufs = { {0, A_GATE, FFN*4, 0}, {0, A_UP, FFN*4, 0}, {0}, {0, A_SWI, FFN*4, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_QUANT_Q4I8, .n = FFN,
        .bufs = { {0, A_SWI, FFN*4, 0}, {0}, {0}, {0, A_QX, (FFN/32)*40, 0}, {0, A_META, 8, 0} } });
    add_mm(g, H, FFN, mw.handle, (uint32_t)off_down, A_QX, A_YI);
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = H,
        .bufs = { {0, A_YI, H*4, 0}, {0, A_RS, H*4, 0}, {0}, {0, A_TMP, H*4, 0}, {0, A_META, 8, 0} } });
    add_nn(g, (struct open_cdsp_nn_op){ .op = OPEN_CDSP_NN_ADD, .n = H,
        .bufs = { {0, A_X, H*4, 0}, {0, A_TMP, H*4, 0}, {0}, {0, A_X, H*4, 0} } });

    printf("Built 100%%-NPU Qwen3-4B layer graph: %u nodes, %.2f MB weights/layer\n",
           g->count, w_total / (1024.0 * 1024.0));

    /* Warmup 1 layer */
    if (ioctl(fd, OPEN_CDSP_IOC_NN_GRAPH, g)) { perror("NN_GRAPH warmup"); return 1; }

    /* Run 36 layers = 1 full Qwen3-4B token (36 ioctls total instead of 252+ CPU ops!) */
    double t0 = now_ms(), c0 = cpu_ms();
    for (int l = 0; l < 36; l++) {
        if (ioctl(fd, OPEN_CDSP_IOC_NN_GRAPH, g)) { perror("NN_GRAPH"); return 1; }
    }
    double wall = now_ms() - t0, c_used = cpu_ms() - c0;
    printf("36-layer Qwen3-4B token (100%% NPU): %.2f ms/token (%.2f t/s), %.2f ms/layer\n",
           wall, 1000.0 / wall, wall / 36.0);
    printf("Host CPU used: %.2f ms / %.2f ms wall (%.2f%% of 1 core!)\n",
           c_used, wall, 100.0 * c_used / wall);

    free(g); free(w_ptr); free(kc_ptr); free(vc_ptr);
    munmap(arena, caps.arena_bytes);
    close(fd);
    return 0;
}
