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
#define FSR_OUT_BYTES  (540u * 960u * 16u)
#define FSR_SCRATCH_BYTES (48u * 1024u * 1024u)
#define MF_IN_BYTES    (136u * 4u * 2048u)
#define MF_OUT_BYTES   (240u * 135u * 16u)
#define MF_W_BYTES     1993728u
#define MF_SCR_BYTES   (8u * 1024u * 1024u)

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
    if (argc < 6) {
        fprintf(stderr, "usage: %s <fsr_weights> <fsr_in> <fsr_golden> <mf_dir> [fsr_iters]\n", argv[0]);
        return 2;
    }
    const char *fw = argv[1], *fin = argv[2], *fgold = argv[3], *mfdir = argv[4];
    int fsr_iters = argc > 5 ? atoi(argv[5]) : 2;
    int fd = open("/dev/open-cdsp", O_RDWR);
    if (fd < 0) { perror("open"); return 1; }
    struct open_cdsp_caps caps = {0};
    if (ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps) < 0) { perror("GET_CAPS"); return 1; }
    printf("CAPS fw=%u feats=0x%x fsr=%d\n", caps.firmware, caps.features,
           !!(caps.features & OPEN_CDSP_FEATURE_FSR_LITE));
    void *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
    if (arena == MAP_FAILED) { perror("mmap arena"); return 1; }
    struct open_cdsp_bw_req bw = { .avg_kbps = 20000000, .peak_kbps = 135000000 };
    ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw);

    uint32_t h_fin, h_fw, h_fout, h_fscr;
    uint8_t *p_fin = alloc_mapped(fd, FSR_IN_BYTES, &h_fin);
    uint8_t *p_fw = alloc_mapped(fd, 128 * 1024, &h_fw);
    uint8_t *p_fout = alloc_mapped(fd, FSR_OUT_BYTES, &h_fout);
    uint8_t *p_fscr = alloc_mapped(fd, FSR_SCRATCH_BYTES, &h_fscr);
    uint32_t h_mi0, h_mi1, h_mo, h_mw, h_ms;
    uint8_t *p_mi0 = alloc_mapped(fd, MF_IN_BYTES, &h_mi0);
    uint8_t *p_mi1 = alloc_mapped(fd, MF_IN_BYTES, &h_mi1);
    uint8_t *p_mo = alloc_mapped(fd, MF_OUT_BYTES, &h_mo);
    uint8_t *p_mw = alloc_mapped(fd, MF_W_BYTES, &h_mw);
    uint8_t *p_ms = alloc_mapped(fd, MF_SCR_BYTES, &h_ms);
    if (!p_fin || !p_fw || !p_fout || !p_fscr || !p_mi0 || !p_mi1 || !p_mo || !p_mw || !p_ms) return 1;

    char pbuf[512];
    size_t fw_len = load_file(fw, p_fw, 128 * 1024);
    load_file(fin, p_fin, FSR_IN_BYTES);
    snprintf(pbuf, sizeof(pbuf), "%s/weights.bin", mfdir);
    size_t mw_len = load_file(pbuf, p_mw, MF_W_BYTES);
    snprintf(pbuf, sizeof(pbuf), "%s/in_a_hmx.bin", mfdir);
    load_file(pbuf, p_mi0, MF_IN_BYTES);
    snprintf(pbuf, sizeof(pbuf), "%s/in_b_hmx.bin", mfdir);
    load_file(pbuf, p_mi1, MF_IN_BYTES);
    int32_t stages[128] = {0};
    snprintf(pbuf, sizeof(pbuf), "%s/stages.bin", mfdir);
    load_file(pbuf, stages, sizeof(stages));
    sync_buf(fd, h_fw, OPEN_CDSP_SYNC_FOR_DEVICE);
    sync_buf(fd, h_fin, OPEN_CDSP_SYNC_FOR_DEVICE);
    sync_buf(fd, h_mw, OPEN_CDSP_SYNC_FOR_DEVICE);
    sync_buf(fd, h_mi0, OPEN_CDSP_SYNC_FOR_DEVICE);
    sync_buf(fd, h_mi1, OPEN_CDSP_SYNC_FOR_DEVICE);

    uint8_t *gold = malloc(FSR_OUT_BYTES);
    size_t gl = load_file(fgold, gold, FSR_OUT_BYTES);
    struct open_cdsp_fsr_req fr = {0};
    fr.input_handle = h_fin; fr.input_len = FSR_IN_BYTES;
    fr.weights_handle = h_fw; fr.weights_len = (uint32_t)fw_len;
    fr.output_handle = h_fout; fr.output_len = FSR_OUT_BYTES;
    fr.scratch_handle = h_fscr; fr.scratch_len = FSR_SCRATCH_BYTES;

    struct open_cdsp_npumf_req mr = {0};
    mr.input_handle = h_mi0; mr.input_len = MF_IN_BYTES;
    mr.weights_handle = h_mw; mr.weights_len = (uint32_t)mw_len;
    mr.output_handle = h_mo; mr.output_len = MF_OUT_BYTES;
    mr.scratch_handle = h_ms; mr.scratch_len = MF_SCR_BYTES;
    memcpy(mr.stages, stages, sizeof(mr.stages));

    double t0, t1;
    int16_t *exp0 = malloc(240 * 136 * 2 * sizeof(int16_t));
    int16_t *exp1 = malloc(240 * 136 * 2 * sizeof(int16_t));
    snprintf(pbuf, sizeof(pbuf), "%s/exp_q0C.i16", mfdir);
    load_file(pbuf, exp0, 240 * 136 * 4);
    snprintf(pbuf, sizeof(pbuf), "%s/exp_q1C.i16", mfdir);
    load_file(pbuf, exp1, 240 * 136 * 4);
    int16_t *clean_out = malloc(MF_OUT_BYTES);

    #define MF_PAIR(label, save_ptr) do { \
        mr.input_handle = h_mi0; mr.flags = 1; \
        t0 = now_ms(); \
        if (ioctl(fd, OPEN_CDSP_IOC_NPUMF, &mr) < 0) { perror("NPUMF A"); return 1; } \
        t1 = now_ms(); \
        printf("MF %s A(reset): host=%.2f ms dsp=%.2f ms vtcm=%llu phases:", label, t1 - t0, mr.usecs / 1000.0, (unsigned long long)mr.phases[7]); \
        for (int k = 0; k < 7; k++) printf(" %.2f", mr.phases[k] / 1000.0); \
        printf("\n"); \
        mr.input_handle = h_mi1; mr.flags = 0; \
        t0 = now_ms(); \
        if (ioctl(fd, OPEN_CDSP_IOC_NPUMF, &mr) < 0) { perror("NPUMF B"); return 1; } \
        t1 = now_ms(); \
        printf("MF %s B: host=%.2f ms dsp=%.2f ms phases:", label, t1 - t0, mr.usecs / 1000.0); \
        for (int k = 0; k < 7; k++) printf(" %.2f", mr.phases[k] / 1000.0); \
        printf("\n"); \
        sync_buf(fd, h_mo, OPEN_CDSP_SYNC_FOR_CPU); \
        double sum_err = 0, max_err = 0; size_t exact = 0, total = 0; \
        for (int y = 0; y < 135; y++) for (int x = 0; x < 240; x++) { \
            const int16_t *o = (const int16_t *)(p_mo + (size_t)(y * 240 + x) * 16); \
            size_t ox = (size_t)(y * 240 + x); \
            size_t oy = (size_t)(136 * 240 + y * 240 + x); \
            int diffs[4] = { abs((int)o[0]-(int)exp0[ox]), abs((int)o[1]-(int)exp0[oy]), \
                             abs((int)o[2]-(int)exp1[ox]), abs((int)o[3]-(int)exp1[oy]) }; \
            for (int k = 0; k < 4; k++) { double e = diffs[k] / 32.0; sum_err += e; if (e > max_err) max_err = e; if (!diffs[k]) exact++; total++; } \
        } \
        printf("MF %s B golden: mean_err=%.4f px max=%.4f exact=%.2f%%\n", label, sum_err / total, max_err, 100.0 * exact / total); \
        if (save_ptr) memcpy(save_ptr, p_mo, MF_OUT_BYTES); \
    } while (0)

    MF_PAIR("clean", clean_out);
    for (int i = 0; i < fsr_iters; i++) {
        t0 = now_ms();
        if (ioctl(fd, OPEN_CDSP_IOC_FSR, &fr) < 0) { perror("FSR"); return 1; }
        t1 = now_ms();
        sync_buf(fd, h_fout, OPEN_CDSP_SYNC_FOR_CPU);
        size_t mism = 0;
        for (size_t k = 0; k < gl; k++) if (p_fout[k] != gold[k]) mism++;
        printf("FSR #%d: host=%.2f ms dsp=%.2f ms mism=%zu phases:", i, t1 - t0, fr.usecs / 1000.0, mism);
        for (int k = 0; k < 8; k++) printf(" %.2f", fr.phases[k] / 1000.0);
        printf("\n");
    }
    MF_PAIR("after FSR", NULL);
    printf("MF B deterministic clean vs after FSR: %s\n",
           memcmp(clean_out, p_mo, MF_OUT_BYTES) ? "NO" : "YES");
    return 0;
}
