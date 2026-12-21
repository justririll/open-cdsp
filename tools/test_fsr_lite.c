#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../driver/open_cdsp_uapi.h"

#define FSR_IN_BYTES   (540u * 960u * 16u)
#define FSR_OUT_BYTES  (2u * 540u * 960u * 16u)
#define FSR_SCRATCH_BYTES (48u * 1024u * 1024u)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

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

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <weights.bin> <input.bin> <golden.bin> [flags] [iters] [out.bin]\n", argv[0]);
        return 2;
    }
    const char *wpath = argv[1], *inpath = argv[2], *goldpath = argv[3];
    uint32_t flags = argc > 4 ? (uint32_t)strtoul(argv[4], 0, 0) : 0;
    int iters = argc > 5 ? atoi(argv[5]) : 1;

    int fd = open("/dev/open-cdsp", O_RDWR);
    if (fd < 0) { perror("open /dev/open-cdsp"); return 1; }
    struct open_cdsp_caps caps = {0};
    if (ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps) < 0) { perror("GET_CAPS"); return 1; }
    printf("CAPS: abi=%u fw=%u feats=0x%x fsr=%d\n", caps.abi, caps.firmware, caps.features,
           !!(caps.features & OPEN_CDSP_FEATURE_FSR_LITE));
    if (!(caps.features & OPEN_CDSP_FEATURE_FSR_LITE)) {
        fprintf(stderr, "firmware/driver lacks OPEN_CDSP_FEATURE_FSR_LITE\n");
        return 1;
    }
    void *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                       OPEN_CDSP_MMAP_ARENA_OFF);
    if (arena == MAP_FAILED) { perror("mmap arena"); return 1; }
    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw);

    uint32_t h_in, h_w, h_out, h_scr;
    uint8_t *p_in = alloc_mapped(fd, FSR_IN_BYTES, &h_in);
    uint8_t *p_w = alloc_mapped(fd, 128 * 1024, &h_w);
    uint8_t *p_out = alloc_mapped(fd, FSR_OUT_BYTES, &h_out);
    uint8_t *p_scr = alloc_mapped(fd, FSR_SCRATCH_BYTES, &h_scr);
    if (!p_in || !p_w || !p_out || !p_scr) return 1;

    size_t w_sz = load_file(wpath, p_w, 128 * 1024);
    size_t in_sz = load_file(inpath, p_in, FSR_IN_BYTES);
    printf("loaded weights=%zu input=%zu flags=0x%x\n", w_sz, in_sz, flags);
    if (in_sz != FSR_IN_BYTES) { fprintf(stderr, "bad input size\n"); return 1; }
    sync_buf(fd, h_w, OPEN_CDSP_SYNC_FOR_DEVICE);
    sync_buf(fd, h_in, OPEN_CDSP_SYNC_FOR_DEVICE);

    struct open_cdsp_fsr_req req = {0};
    req.input_handle = h_in; req.input_len = FSR_IN_BYTES;
    req.weights_handle = h_w; req.weights_len = (uint32_t)w_sz;
    req.output_handle = h_out; req.output_len = FSR_OUT_BYTES;
    req.scratch_handle = h_scr; req.scratch_len = FSR_SCRATCH_BYTES;
    req.flags = flags;

    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        if (ioctl(fd, OPEN_CDSP_IOC_FSR, &req) < 0) {
            fprintf(stderr, "FSR ioctl failed: %s\n", strerror(errno));
            uint32_t dbg[44];
            memcpy(dbg, p_out, sizeof(dbg));
            fprintf(stderr, "dbg magic=%08x in=%08x w=%08x out=%08x scr=%08x\n",
                    dbg[0], dbg[1], dbg[2], dbg[3], dbg[4]);
            for (int t = 0; t < 4; t++)
                fprintf(stderr, "T%d state=%08x row=%u sub=%08x lock=%u dma=%u\n",
                        t, dbg[8+t], dbg[12+t], dbg[16+t], dbg[20+t], dbg[24+t]);
            fprintf(stderr, "extra:");
            for (int i = 28; i < 36; i++) fprintf(stderr, " %08x", dbg[i]);
            fprintf(stderr, "\nexc: htid=%u ssr=%08x elr=%08x badva=%08x res0=%08x res1=%08x lock=%08x\n",
                    dbg[36], dbg[37], dbg[38], dbg[39], dbg[40], dbg[41], dbg[42]);
            return 1;
        }
        double t1 = now_ms();
        printf("iter %d: host=%.2f ms dsp=%.2f ms phases:", it, t1 - t0, req.usecs / 1000.0);
        for (int i = 0; i < 8; i++) printf(" %.2f", req.phases[i] / 1000.0);
        printf("\n");
    }
    sync_buf(fd, h_out, OPEN_CDSP_SYNC_FOR_CPU);
    if (argc > 6) {
        FILE *of = fopen(argv[6], "wb");
        if (of) { fwrite(p_out, 1, FSR_OUT_BYTES, of); fclose(of); }
    }

    FILE *gf = fopen(goldpath, "rb");
    if (!gf) { fprintf(stderr, "cannot open golden %s\n", goldpath); return 1; }
    fseek(gf, 0, SEEK_END);
    size_t gl = (size_t)ftell(gf);
    rewind(gf);
    uint8_t *gold = malloc(gl);
    if (fread(gold, 1, gl, gf) != gl) return 1;
    fclose(gf);
    if (gl > FSR_OUT_BYTES) { fprintf(stderr, "golden too large\n"); return 1; }
    int maxd = 0;
    size_t mism = 0, first = (size_t)-1;
    for (size_t i = 0; i < gl; i++) {
        int d = (int)p_out[i] - (int)gold[i];
        if (d < 0) d = -d;
        if (d) { mism++; if (first == (size_t)-1) first = i; }
        if (d > maxd) maxd = d;
    }
    printf("compare %zu bytes: mismatches=%zu max_diff=%d first=%zd", gl, mism, maxd, (ssize_t)first);
    if (mism) {
        printf(" gold=%d got=%d", (int)gold[first], (int)p_out[first]);
    }
    printf("\n");
    return mism ? 1 : 0;
}
