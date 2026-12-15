#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../driver/open_cdsp_uapi.h"

static uint32_t f2u(float f) { union { float f; uint32_t u; } v = { f }; return v.u; }

int main(void) {
    int fd = open("/dev/open-cdsp", O_RDWR);
    if (fd < 0) { perror("open /dev/open-cdsp"); return 1; }
    struct open_cdsp_caps caps = {0};
    ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps);
    printf("CAPS: abi=%u fw=%u feats=0x%x (nn_ops=%d)\n",
           caps.abi, caps.firmware, caps.features, !!(caps.features & OPEN_CDSP_FEATURE_NN_OPS));

    uint8_t *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw);

    /* 1. RMSNorm (n=2560, Qwen3-4B hidden size) */
    {
        uint32_t n = 2560;
        float *x = (float *)(arena + 0x0000);
        float *w = (float *)(arena + 0x4000);
        float *y = (float *)(arena + 0x8000);
        double ss = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            x[i] = sinf((float)i * 0.13f) * 2.0f;
            w[i] = 0.5f + 0.5f * cosf((float)i * 0.07f);
            ss += (double)x[i] * x[i];
        }
        float eps = 1e-6f;
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_RMSNORM, .n = n, .count = 1, .fparam0 = f2u(eps),
            .bufs = { {0, 0x0000, n*4, 0}, {0, 0x4000, n*4, 0}, {0}, {0, 0x8000, n*4, 0} },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("RMSNORM"); return 1; }
        double s = 1.0 / sqrt(ss / n + eps), maxe = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double ref = x[i] * s * w[i];
            double e = fabs((double)y[i] - ref);
            if (e > maxe) maxe = e;
        }
        printf("RMSNorm (2560):     max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
    }

    /* 2. NeoX RoPE (32 heads x 128 dim, pos=137, theta=1e6) */
    {
        uint32_t d = 128, nh = 32, pos = 137;
        float theta = 1000000.0f;
        float *x = (float *)(arena + 0x10000);
        float ref[32 * 128];
        for (uint32_t i = 0; i < nh * d; i++) x[i] = ref[i] = sinf((float)i * 0.09f);
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_ROPE, .n = d, .count = nh, .aux0 = pos, .fparam0 = f2u(theta),
            .bufs = { {0, 0x10000, nh * d * 4, 0} },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("ROPE"); return 1; }
        double maxe = 0.0;
        for (uint32_t i = 0; i < d / 2; i++) {
            double ang = (double)pos * pow((double)theta, -(double)(2 * i) / d);
            double sv = sin(ang), cv = cos(ang);
            for (uint32_t h = 0; h < nh; h++) {
                double x0 = ref[h * d + i], x1 = ref[h * d + i + d / 2];
                double e0 = fabs(x[h * d + i] - (x0 * cv - x1 * sv));
                double e1 = fabs(x[h * d + i + d / 2] - (x0 * sv + x1 * cv));
                if (e0 > maxe) maxe = e0;
                if (e1 > maxe) maxe = e1;
            }
        }
        printf("RoPE (32x128):      max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
    }

    /* 3. SwiGLU (n=9728, Qwen3-4B FFN intermediate) */
    {
        uint32_t n = 9728;
        float *g = (float *)(arena + 0x20000);
        float *u = (float *)(arena + 0x30000);
        float *y = (float *)(arena + 0x40000);
        for (uint32_t i = 0; i < n; i++) {
            g[i] = -6.0f + 12.0f * ((float)i / n);
            u[i] = cosf((float)i * 0.11f);
        }
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_SWIGLU, .n = n,
            .bufs = { {0, 0x20000, n*4, 0}, {0, 0x30000, n*4, 0}, {0}, {0, 0x40000, n*4, 0} },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("SWIGLU"); return 1; }
        double maxe = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double ref = (g[i] / (1.0 + exp(-g[i]))) * u[i];
            double e = fabs((double)y[i] - ref);
            if (e > maxe) maxe = e;
        }
        printf("SwiGLU (9728):      max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
    }

    /* 4. Residual Add (n=2560) */
    {
        uint32_t n = 2560;
        float *a = (float *)(arena + 0x0000);
        float *b = (float *)(arena + 0x4000);
        float *y = (float *)(arena + 0x8000);
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_ADD, .n = n,
            .bufs = { {0, 0x0000, n*4, 0}, {0, 0x4000, n*4, 0}, {0}, {0, 0x8000, n*4, 0} },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("ADD"); return 1; }
        double maxe = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double e = fabs((double)y[i] - ((double)a[i] + b[i]));
            if (e > maxe) maxe = e;
        }
        printf("Add (2560):         max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
    }

    /* 5. Dequant Q4I8 (n=4096) */
    {
        uint32_t n = 4096;
        int32_t *yi = (int32_t *)(arena + 0x50000);
        float *rs   = (float *)(arena + 0x60000);
        float *rsum = (float *)(arena + 0x70000);
        float *y    = (float *)(arena + 0x80000);
        float xs = 0.0123f, xm = -0.456f;
        for (uint32_t i = 0; i < n; i++) {
            yi[i] = (int32_t)(i % 997) - 500;
            rs[i] = 0.002f * (1.0f + (i & 7));
            rsum[i] = (float)((int)(i % 31) - 15);
        }
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_DEQUANT_Q4I8, .n = n, .fparam0 = f2u(xs), .fparam1 = f2u(xm),
            .bufs = { {0, 0x50000, n*4, 0}, {0, 0x60000, n*4, 0}, {0, 0x70000, n*4, 0}, {0, 0x80000, n*4, 0} },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("DEQUANT"); return 1; }
        double maxe = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double ref = ((double)yi[i] * xs + (double)rsum[i] * xm) * rs[i];
            double e = fabs((double)y[i] - ref);
            if (e > maxe) maxe = e;
        }
        printf("Dequant (4096):     max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
    }

    /* 6. 4-thread GQA Attention (32 Q heads, 8 KV heads, d=128, seq_len=128 in MAP_USER KV-cache) */
    {
        uint32_t nh = 32, nkv = 8, d = 128, pos = 127, max_seq = 256;
        size_t kv_bytes = (size_t)max_seq * nkv * d * sizeof(float);
        void *kc_ptr = NULL, *vc_ptr = NULL;
        posix_memalign(&kc_ptr, 4096, kv_bytes);
        posix_memalign(&vc_ptr, 4096, kv_bytes);
        float *kc = kc_ptr, *vc = vc_ptr;
        for (size_t i = 0; i < (size_t)pos * nkv * d; i++) {
            kc[i] = 0.1f * sinf((float)i * 0.03f);
            vc[i] = 0.2f * cosf((float)i * 0.05f);
        }
        struct open_cdsp_map_req mk = { .user_addr = (uint64_t)(uintptr_t)kc_ptr, .size = kv_bytes };
        struct open_cdsp_map_req mv = { .user_addr = (uint64_t)(uintptr_t)vc_ptr, .size = kv_bytes };
        ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &mk);
        ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &mv);
        struct open_cdsp_sync_req sk = { .handle = mk.handle, .dir = OPEN_CDSP_SYNC_FOR_DEVICE };
        struct open_cdsp_sync_req sv = { .handle = mv.handle, .dir = OPEN_CDSP_SYNC_FOR_DEVICE };
        ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &sk);
        ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &sv);

        float *q = (float *)(arena + 0x90000);
        float *ki = (float *)(arena + 0xA0000);
        float *vi = (float *)(arena + 0xA4000);
        float *out = (float *)(arena + 0xB0000);
        for (uint32_t i = 0; i < nh * d; i++) q[i] = 0.15f * cosf((float)i * 0.07f);
        for (uint32_t i = 0; i < nkv * d; i++) {
            ki[i] = 0.1f * sinf((float)i * 0.17f);
            vi[i] = 0.2f * cosf((float)i * 0.19f);
        }
        struct open_cdsp_nn_op req = {
            .op = OPEN_CDSP_NN_GQA_ATTN, .n = d, .count = nh, .aux0 = nkv, .aux1 = pos,
            .fparam0 = f2u(1.0f / sqrtf((float)d)),
            .bufs = {
                {0, 0x90000, nh * d * 4, 0},
                {0, 0xA0000, nkv * d * 4, 0},
                {0, 0xA4000, nkv * d * 4, 0},
                {mk.handle, 0, (uint32_t)kv_bytes, 0},
                {mv.handle, 0, (uint32_t)kv_bytes, 0},
                {0, 0xB0000, nh * d * 4, 0},
            },
        };
        if (ioctl(fd, OPEN_CDSP_IOC_NN_OP, &req)) { perror("GQA_ATTN"); return 1; }

        /* Reference GQA */
        memcpy(kc + (size_t)pos * nkv * d, ki, nkv * d * 4);
        memcpy(vc + (size_t)pos * nkv * d, vi, nkv * d * 4);
        double maxe = 0.0;
        double sc = 1.0 / sqrt((double)d);
        for (uint32_t h = 0; h < nh; h++) {
            uint32_t kvh = h / (nh / nkv);
            double scores[256], mx = -1e30, sum = 0.0;
            for (uint32_t t = 0; t <= pos; t++) {
                double dot = 0.0;
                for (uint32_t i = 0; i < d; i++) dot += q[h * d + i] * kc[(t * nkv + kvh) * d + i];
                scores[t] = dot * sc;
                if (scores[t] > mx) mx = scores[t];
            }
            for (uint32_t t = 0; t <= pos; t++) { scores[t] = exp(scores[t] - mx); sum += scores[t]; }
            for (uint32_t i = 0; i < d; i++) {
                double acc = 0.0;
                for (uint32_t t = 0; t <= pos; t++) acc += (scores[t] / sum) * vc[(t * nkv + kvh) * d + i];
                double e = fabs((double)out[h * d + i] - acc);
                if (e > maxe) maxe = e;
            }
        }
        printf("GQA Attn (32h/128): max_err=%.2e  cycles=%u (%.1f us)\n", maxe, req.cycles, req.cycles / 1305.6);
        free(kc_ptr); free(vc_ptr);
    }

    munmap(arena, caps.arena_bytes);
    close(fd);
    return 0;
}
