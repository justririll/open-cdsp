#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../driver/open_cdsp_uapi.h"

static void *alloc_mapped(int fd, size_t size, uint32_t *out_handle) {
    size_t sz = (size + 4095u) & ~4095u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    struct open_cdsp_map_req m = { .user_addr = (uint64_t)(uintptr_t)ptr, .size = sz };
    if (ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &m) < 0) {
        fprintf(stderr, "MAP_USER failed (sz=%zu): %s\n", sz, strerror(errno));
        free(ptr);
        return NULL;
    }
    *out_handle = m.handle;
    return ptr;
}

static size_t load_file(const char *path, void *dst, size_t max_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(1); }
    size_t n = fread(dst, 1, max_len, f);
    fclose(f);
    return n;
}

static void sync_buf(int fd, uint32_t handle, uint32_t dir) {
    struct open_cdsp_sync_req s = { .handle = handle, .dir = dir };
    ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &s);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    const char *sr_dir = (argc > 1) ? argv[1] : "./sr_v4_w64_v2";
    const char *mf_dir = (argc > 2) ? argv[2] : "./mf2_v21";
    char path[512];
    int fd = open("/dev/open-cdsp", O_RDWR);
    if (fd < 0) { perror("open /dev/open-cdsp"); return 1; }

    struct open_cdsp_caps caps = {0};
    if (ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps) < 0) { perror("GET_CAPS"); return 1; }
    printf("CAPS: abi=%u fw=%u fmts=0x%x feats=0x%x (dmabuf=%d npusr=%d)\n",
           caps.abi, caps.firmware, caps.formats, caps.features,
           !!(caps.features & OPEN_CDSP_FEATURE_DMABUF),
           !!(caps.features & OPEN_CDSP_FEATURE_NPUSR));

    void *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
    if (arena == MAP_FAILED) { perror("mmap arena"); return 1; }

    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    if (ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw) < 0) { perror("SET_BW"); return 1; }

    /* ---- TEST 1: SR v4_w64_v2 golden vector + 720p speed ---- */
    printf("\n=== TEST 1: CMD_NPUSR_CONV (SR v4_w64_v2) ===\n");
    {
        uint32_t h_in, h_w, h_out;
        uint8_t *p_in  = alloc_mapped(fd, 8 * 1024 * 1024, &h_in);
        uint8_t *p_w   = alloc_mapped(fd, 1 * 1024 * 1024, &h_w);
        uint8_t *p_out = alloc_mapped(fd, 16 * 1024 * 1024, &h_out);
        int32_t layers[32] = {0};
        snprintf(path, sizeof(path), "%s/layers.bin", sr_dir);
        size_t l_sz = load_file(path, layers, sizeof(layers));
        snprintf(path, sizeof(path), "%s/input.bin", sr_dir);
        size_t in_sz = load_file(path, p_in, 4 * 1024 * 1024);
        snprintf(path, sizeof(path), "%s/weights.bin", sr_dir);
        size_t w_sz  = load_file(path, p_w, 1 * 1024 * 1024);
        uint8_t *exp = malloc(160 * 1024);
        snprintf(path, sizeof(path), "%s/out_npu.bin", sr_dir);
        size_t exp_sz = load_file(path, exp, 160 * 1024);

        sync_buf(fd, h_in, OPEN_CDSP_SYNC_FOR_DEVICE);
        sync_buf(fd, h_w, OPEN_CDSP_SYNC_FOR_DEVICE);

        struct open_cdsp_npusr_req req = {0};
        req.input_handle = h_in; req.input_len = (uint32_t)in_sz;
        req.weights_handle = h_w; req.weights_len = (uint32_t)w_sz;
        req.output_handle = h_out; req.output_len = (uint32_t)exp_sz;
        req.w2 = 40; req.h2 = 40; req.n_layers = (uint32_t)(l_sz / 8); req.iters = 1;
        for (uint32_t i = 0; i < req.n_layers; i++) {
            req.cb_in[i] = (uint32_t)layers[2 * i];
            req.cb_out[i] = (uint32_t)layers[2 * i + 1];
        }
        if (ioctl(fd, OPEN_CDSP_IOC_NPUSR, &req) < 0) {
            perror("OPEN_CDSP_IOC_NPUSR failed");
        } else {
            sync_buf(fd, h_out, OPEN_CDSP_SYNC_FOR_CPU);
            int max_diff = 0, mism = 0;
            for (size_t i = 0; i < exp_sz; i++) {
                int d = abs((int)p_out[i] - (int)exp[i]);
                if (d > max_diff) max_diff = d;
                if (d) mism++;
            }
            printf("SR 40x40 golden: usecs=%llu max_diff=%d mismatches=%d/%zu\n",
                   (unsigned long long)req.usecs, max_diff, mism, exp_sz);
        }

        /* 720p (w2=640, h2=360 -> 10 blocks/row, 360 rows) speed test */
        req.w2 = 640; req.h2 = 360;
        req.input_len = 360u * 10u * 2048u;
        req.output_len = 360u * 10u * req.cb_out[req.n_layers - 1] * 2048u;
        req.iters = 1;
        /* Warmup */
        ioctl(fd, OPEN_CDSP_IOC_NPUSR, &req);
        double t0 = now_ms();
        for (int it = 0; it < 5; it++) {
            if (ioctl(fd, OPEN_CDSP_IOC_NPUSR, &req) < 0) { perror("SR 720p"); break; }
        }
        double t1 = now_ms();
        printf("SR 720p (640x360x2): host=%.2f ms/frame, dsp=%llu us (phases: hmx=%llu sh=%llu in=%llu out=%llu us)\n",
               (t1 - t0) / 5.0, (unsigned long long)req.usecs,
               (unsigned long long)req.phases[0], (unsigned long long)req.phases[1],
               (unsigned long long)req.phases[2], (unsigned long long)req.phases[3]);
        free(exp);
    }

    /* ---- TEST 2: MFNetV21 golden vectors + warmed speed ---- */
    printf("\n=== TEST 2: CMD_NPUMF_V21 (MFNetV21) ===\n");
    {
        uint32_t h_in, h_w, h_out, h_scr;
        uint8_t *p_in  = alloc_mapped(fd, 2 * 1024 * 1024, &h_in);
        uint8_t *p_w   = alloc_mapped(fd, 4 * 1024 * 1024, &h_w);
        uint8_t *p_out = alloc_mapped(fd, 1 * 1024 * 1024, &h_out);
        uint8_t *p_scr = alloc_mapped(fd, 8 * 1024 * 1024, &h_scr);

        int32_t stages[128] = {0};
        snprintf(path, sizeof(path), "%s/stages.bin", mf_dir);
        load_file(path, stages, sizeof(stages));
        snprintf(path, sizeof(path), "%s/weights.bin", mf_dir);
        size_t w_sz = load_file(path, p_w, 4 * 1024 * 1024);
        snprintf(path, sizeof(path), "%s/in_a_hmx.bin", mf_dir);
        size_t in_a_sz = load_file(path, p_in, 2 * 1024 * 1024);
        sync_buf(fd, h_w, OPEN_CDSP_SYNC_FOR_DEVICE);
        sync_buf(fd, h_in, OPEN_CDSP_SYNC_FOR_DEVICE);

        struct open_cdsp_npumf_req req = {0};
        req.input_handle = h_in; req.input_len = (uint32_t)in_a_sz;
        req.weights_handle = h_w; req.weights_len = (uint32_t)w_sz;
        req.output_handle = h_out; req.output_len = 240u * 135u * 12u;
        req.scratch_handle = h_scr; req.scratch_len = 8u * 1024u * 1024u;
        memcpy(req.stages, stages, sizeof(stages));

        /* Frame A (flags=1: reset prev cache) */
        req.flags = 1;
        if (ioctl(fd, OPEN_CDSP_IOC_NPUMF, &req) < 0) { perror("NPUMF frame A"); return 1; }
        printf("MF Frame A (encode): dsp=%llu us\n", (unsigned long long)req.usecs);

        /* Frame B (flags=0: full motion estimation) */
        snprintf(path, sizeof(path), "%s/in_b_hmx.bin", mf_dir);
        load_file(path, p_in, 2 * 1024 * 1024);
        sync_buf(fd, h_in, OPEN_CDSP_SYNC_FOR_DEVICE);
        req.flags = 0;
        double t0 = now_ms();
        if (ioctl(fd, OPEN_CDSP_IOC_NPUMF, &req) < 0) { perror("NPUMF frame B"); return 1; }
        double t1 = now_ms();
        sync_buf(fd, h_out, OPEN_CDSP_SYNC_FOR_CPU);

        /* Compare vs exp_q0C.i16 and exp_q1C.i16 (240x136x2 int16, first 135 rows) */
        int16_t *exp0 = malloc(240 * 136 * 2 * sizeof(int16_t));
        int16_t *exp1 = malloc(240 * 136 * 2 * sizeof(int16_t));
        snprintf(path, sizeof(path), "%s/exp_q0C.i16", mf_dir);
        load_file(path, exp0, 240 * 136 * 4);
        snprintf(path, sizeof(path), "%s/exp_q1C.i16", mf_dir);
        load_file(path, exp1, 240 * 136 * 4);

        double sum_err = 0.0, max_err = 0.0;
        size_t exact = 0, total = 0;
        for (int y = 0; y < 135; y++) {
            for (int x = 0; x < 240; x++) {
                const int16_t *o = (const int16_t *)(p_out + (size_t)(y * 240 + x) * 12);
                size_t ox = (size_t)(0 * 136 * 240 + y * 240 + x);
                size_t oy = (size_t)(1 * 136 * 240 + y * 240 + x);
                int diffs[4] = {
                    abs((int)o[0] - (int)exp0[ox]),
                    abs((int)o[1] - (int)exp0[oy]),
                    abs((int)o[2] - (int)exp1[ox]),
                    abs((int)o[3] - (int)exp1[oy]),
                };
                for (int k = 0; k < 4; k++) {
                    double epx = diffs[k] / 32.0;
                    sum_err += epx;
                    if (epx > max_err) max_err = epx;
                    if (diffs[k] == 0) exact++;
                    total++;
                }
            }
        }
        printf("MF Frame B golden: mean_err=%.4f px (target ~0.213 px), max_err=%.4f px, exact=%.2f%%\n",
               sum_err / total, max_err, 100.0 * exact / total);
        printf("MF Frame B timing: host=%.2f ms, dsp=%llu us (enc=%llu g16+cvA=%llu levA=%llu wB+cvB=%llu levB=%llu wC+cvC=%llu levC=%llu)\n",
               t1 - t0, (unsigned long long)req.usecs,
               (unsigned long long)req.phases[0], (unsigned long long)req.phases[1],
               (unsigned long long)req.phases[2], (unsigned long long)req.phases[3],
               (unsigned long long)req.phases[4], (unsigned long long)req.phases[5],
               (unsigned long long)req.phases[6]);

        /* 5 warmed steady-state frames */
        double tw0 = now_ms();
        for (int it = 0; it < 5; it++) {
            if (ioctl(fd, OPEN_CDSP_IOC_NPUMF, &req) < 0) { perror("NPUMF steady"); break; }
        }
        double tw1 = now_ms();
        printf("MF Steady-state (5x): host=%.2f ms/frame, dsp=%llu us (enc=%llu g16+cvA=%llu levA=%llu wB+cvB=%llu levB=%llu wC+cvC=%llu levC=%llu)\n",
               (tw1 - tw0) / 5.0, (unsigned long long)req.usecs,
               (unsigned long long)req.phases[0], (unsigned long long)req.phases[1],
               (unsigned long long)req.phases[2], (unsigned long long)req.phases[3],
               (unsigned long long)req.phases[4], (unsigned long long)req.phases[5],
               (unsigned long long)req.phases[6]);
        free(exp0); free(exp1);
    }

    munmap(arena, caps.arena_bytes);
    close(fd);
    return 0;
}
