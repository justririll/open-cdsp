/* test_npu_composite.c — Verify & benchmark 4-thread HVX synthetic desktop layer compositing
 * (OPEN_CDSP_NN_COMPOSITE = 8 chained via OPEN_CDSP_IOC_NN_GRAPH).
 *
 * Composites a realistic 6-layer desktop (opaque wallpaper + 3 translucent
 * floating windows + top bar + dock) in a single ioctl at 1920x1080 and 2880x1620,
 * verifies bit-exact pixel match against CPU Porter-Duff SRC_OVER, and reports
 * frame time, FPS, effective DDR bandwidth, and host CPU usage.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "ocdsp.h"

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

static inline uint8_t mul255_u8(uint8_t a, uint8_t b) {
    uint32_t t = (uint32_t)a * (uint32_t)b + 128u;
    return (uint8_t)((t + (t >> 8)) >> 8);
}

static inline uint32_t pack_premul(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    uint8_t pr = mul255_u8(r, a);
    uint8_t pg = mul255_u8(g, a);
    uint8_t pb = mul255_u8(b, a);
    return (uint32_t)pb | ((uint32_t)pg << 8) | ((uint32_t)pr << 16) | ((uint32_t)a << 24);
}

static inline uint32_t cpu_blend_over(uint32_t dst, uint32_t src, uint32_t mode) {
    if (mode == 256u) return src;
    uint8_t sb = (uint8_t)(src);
    uint8_t sg = (uint8_t)(src >> 8);
    uint8_t sr = (uint8_t)(src >> 16);
    uint8_t sa = (uint8_t)(src >> 24);
    if (mode < 255u) {
        sb = mul255_u8(sb, (uint8_t)mode);
        sg = mul255_u8(sg, (uint8_t)mode);
        sr = mul255_u8(sr, (uint8_t)mode);
        sa = mul255_u8(sa, (uint8_t)mode);
    }
    uint8_t inv = (uint8_t)(255u - sa);
    uint32_t ob = (uint32_t)sb + mul255_u8((uint8_t)(dst),       inv); if (ob > 255u) ob = 255u;
    uint32_t og = (uint32_t)sg + mul255_u8((uint8_t)(dst >> 8),  inv); if (og > 255u) og = 255u;
    uint32_t or_ = (uint32_t)sr + mul255_u8((uint8_t)(dst >> 16), inv); if (or_ > 255u) or_ = 255u;
    uint32_t oa = (uint32_t)sa + mul255_u8((uint8_t)(dst >> 24), inv); if (oa > 255u) oa = 255u;
    return ob | (og << 8) | (or_ << 16) | (oa << 24);
}

struct layer_desc {
    const char *name;
    uint32_t dst_x, dst_y;
    uint32_t w, h;
    uint32_t mode; /* 256 = opaque copy, 1..255 = SRC_OVER with global opacity */
    uint32_t *pixels;
    size_t bytes;
    uint32_t handle;
};

static uint32_t map_user_buf(int fd, void *ptr, size_t size) {
    struct open_cdsp_map_req req;
    memset(&req, 0, sizeof(req));
    req.user_addr = (uint64_t)(uintptr_t)ptr;
    req.size = (uint64_t)size;
    if (ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &req) < 0) {
        perror("OPEN_CDSP_IOC_MAP_USER");
        return 0;
    }
    return req.handle;
}

static int sync_buf(int fd, uint32_t handle, uint32_t dir) {
    struct open_cdsp_sync_req req = { .handle = handle, .dir = dir };
    return ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &req);
}

static void fill_layer(struct layer_desc *l, int kind) {
    for (uint32_t y = 0; y < l->h; y++) {
        uint32_t *row = l->pixels + (size_t)y * l->w;
        for (uint32_t x = 0; x < l->w; x++) {
            uint8_t r, g, b, a;
            if (kind == 0) {
                /* Wallpaper gradient (opaque) */
                r = (uint8_t)((x * 200u) / l->w + 20u);
                g = (uint8_t)((y * 180u) / l->h + 30u);
                b = (uint8_t)(((x + y) * 140u) / (l->w + l->h) + 60u);
                a = 255;
            } else if (kind == 1) {
                /* Translucent window with soft border alpha */
                uint32_t bx = (x < 12) ? x : (l->w - 1 - x < 12 ? l->w - 1 - x : 12);
                uint32_t by = (y < 12) ? y : (l->h - 1 - y < 12 ? l->h - 1 - y : 12);
                uint32_t bmin = bx < by ? bx : by;
                a = (uint8_t)(60u + (bmin * 160u) / 12u);
                r = (uint8_t)(40u + ((x ^ y) & 0x3Fu));
                g = (uint8_t)(80u + ((y * 110u) / l->h));
                b = (uint8_t)(160u + ((x * 70u) / l->w));
            } else {
                /* UI bar / dock / overlay */
                a = (uint8_t)(180u + ((x * 60u) / l->w));
                r = (uint8_t)(220u - ((y * 100u) / l->h));
                g = (uint8_t)(60u + ((x * 120u) / l->w));
                b = (uint8_t)(90u + ((x + y) & 0x7Fu));
            }
            row[x] = pack_premul(r, g, b, a);
        }
    }
}

static size_t page_align(size_t n) {
    return (n + 4095u) & ~4095u;
}

static int run_scene(oc_device *dev, uint32_t W, uint32_t H, int n_iters) {
    int fd = dev->fd;
    size_t fb_bytes = page_align((size_t)W * H * 4u);
    uint32_t *fb_npu = aligned_alloc(4096, fb_bytes);
    uint32_t *fb_cpu = aligned_alloc(4096, fb_bytes);
    if (!fb_npu || !fb_cpu) {
        fprintf(stderr, "OOM allocating %zu B framebuffers\n", fb_bytes);
        return 1;
    }
    memset(fb_npu, 0, fb_bytes);
    memset(fb_cpu, 0, fb_bytes);

    uint32_t fb_handle = map_user_buf(fd, fb_npu, fb_bytes);
    if (!fb_handle) return 1;

    /* 6-layer realistic Wayland desktop (scaled proportionally to W x H) */
    struct layer_desc layers[6] = {
        { "wallpaper", 0,          0,          W,             H,              256, NULL, 0, 0 },
        { "browser",   W / 16,     H / 12,     (W * 55) / 100,(H * 72) / 100, 255, NULL, 0, 0 },
        { "terminal",  (W * 42)/100,(H * 18)/100,(W * 48)/100,(H * 64) / 100, 220, NULL, 0, 0 },
        { "editor",    (W * 20)/100,(H * 28)/100,(W * 50)/100,(H * 56) / 100, 235, NULL, 0, 0 },
        { "topbar",    0,          0,          W,             44,             210, NULL, 0, 0 },
        { "dock",      W / 4,      H - 72,     W / 2,         64,             200, NULL, 0, 0 },
    };

    double total_rw_bytes = 0.0;
    for (int i = 0; i < 6; i++) {
        layers[i].bytes = page_align((size_t)layers[i].w * layers[i].h * 4u);
        layers[i].pixels = aligned_alloc(4096, layers[i].bytes);
        if (!layers[i].pixels) {
            fprintf(stderr, "OOM layer %s\n", layers[i].name);
            return 1;
        }
        fill_layer(&layers[i], i == 0 ? 0 : (i < 4 ? 1 : 2));
        layers[i].handle = map_user_buf(fd, layers[i].pixels, layers[i].bytes);
        if (!layers[i].handle) return 1;
        if (sync_buf(fd, layers[i].handle, OPEN_CDSP_SYNC_FOR_DEVICE)) return 1;
        /* Effective DDR traffic: opaque copy = read src + write dst (2x), blend = read src + read dst + write dst (3x) */
        double lbytes = (double)layers[i].w * (double)layers[i].h * 4.0;
        total_rw_bytes += (layers[i].mode == 256u) ? (2.0 * lbytes) : (3.0 * lbytes);
    }

    oc_layer scene[6];
    for (int i = 0; i < 6; i++) {
        const struct layer_desc *l = &layers[i];
        scene[i] = (oc_layer){l->handle, 0, l->w, l->dst_x, l->dst_y, l->w, l->h, l->mode};
    }

    /* Reject an out-of-bounds destination before submitting any work. */
    if (oc_composite(dev, fb_handle, W - 1, H, scene, 6) != -1 || errno != EINVAL) return 1;
    if (sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_DEVICE) ||
        oc_composite(dev, fb_handle, W, H, scene, 6) ||
        sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_CPU)) {
        perror("composite warmup");
        return 1;
    }

    /* Exact CPU reference */
    double t_cpu0 = now_ms();
    for (int i = 0; i < 6; i++) {
        for (uint32_t y = 0; y < layers[i].h; y++) {
            uint32_t *dr = fb_cpu + (size_t)(layers[i].dst_y + y) * W + layers[i].dst_x;
            const uint32_t *sr = layers[i].pixels + (size_t)y * layers[i].w;
            for (uint32_t x = 0; x < layers[i].w; x++) {
                dr[x] = cpu_blend_over(dr[x], sr[x], layers[i].mode);
            }
        }
    }
    double cpu_frame_ms = now_ms() - t_cpu0;

    size_t n_px = (size_t)W * H;
    size_t mismatches = 0;
    for (size_t i = 0; i < n_px; i++) {
        if (fb_npu[i] != fb_cpu[i]) {
            if (mismatches < 5) {
                fprintf(stderr, "MISMATCH px %zu (x=%zu,y=%zu): npu=0x%08x cpu=0x%08x\n",
                        i, i % W, i / W, fb_npu[i], fb_cpu[i]);
            }
            mismatches++;
        }
    }

    if (sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_DEVICE)) return 1;
    /* Make stale readback detectable even if the last frame equals the warmup. */
    scene[2].mode = 100;
    if (oc_composite(dev, fb_handle, W, H, scene, 6) ||
        sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_CPU)) return 1;
    size_t probe = (size_t)(layers[2].dst_y + 16) * W + layers[2].dst_x + 16;
    uint32_t expected = 0;
    for (int i = 0; i < 6; i++) {
        const oc_layer *l = &scene[i];
        uint32_t x = probe % W - l->x, y = probe / W - l->y;
        if (x < l->width && y < l->height)
            expected = cpu_blend_over(expected, layers[i].pixels[y * l->stride + x], l->mode);
    }
    if (expected == fb_cpu[probe] || fb_npu[probe] != expected) {
        fprintf(stderr, "Opacity change did not reach the framebuffer correctly\n");
        return 1;
    }
    if (sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_DEVICE)) return 1;
    /* Vary opacity between frames. The last frame matches the reference. */
    double c0 = cpu_ms();
    double t0 = now_ms();
    for (int it = 0; it < n_iters; it++) {
        scene[2].mode = it == n_iters - 1 ? layers[2].mode : 100u + it % 100;
        if (oc_composite(dev, fb_handle, W, H, scene, 6) < 0) {
            perror("OPEN_CDSP_IOC_NN_GRAPH bench");
            return 1;
        }
    }
    double wall_ms = now_ms() - t0;
    double host_cpu_ms = cpu_ms() - c0;
    if (sync_buf(fd, fb_handle, OPEN_CDSP_SYNC_FOR_CPU)) return 1;
    if (memcmp(fb_cpu, fb_npu, n_px * 4)) {
        fprintf(stderr, "Final frame mismatch\n");
        return 1;
    }
    double npu_frame_ms = wall_ms / (double)n_iters;
    double npu_fps = 1000.0 / npu_frame_ms;
    double eff_gbps = (total_rw_bytes / 1e9) / (npu_frame_ms * 1e-3);
    double host_cpu_pct = (host_cpu_ms / wall_ms) * 100.0;

    printf("=== %ux%u (6 synthetic layers, 1 ioctl) ===\n", W, H);
    printf("  Verify: %zu / %zu pixel mismatches (%s)\n",
           mismatches, n_px, mismatches == 0 ? "BIT-EXACT PASS" : "FAIL");
    printf("  NPU (4T HVX): %.2f ms/frame  (%.1f FPS)  |  %.2f GB/s logical traffic  |  Host CPU: %.1f%%\n",
           npu_frame_ms, npu_fps, eff_gbps, host_cpu_pct);
    printf("  CPU (1T ref): %.2f ms/frame  (%.1f FPS)  |  NPU speedup: %.2fx\n",
           cpu_frame_ms, 1000.0 / cpu_frame_ms, cpu_frame_ms / npu_frame_ms);

    for (int i = 0; i < 6; i++) {
        ioctl(fd, OPEN_CDSP_IOC_UNMAP, &layers[i].handle);
        free(layers[i].pixels);
    }
    ioctl(fd, OPEN_CDSP_IOC_UNMAP, &fb_handle);
    free(fb_npu);
    free(fb_cpu);
    return mismatches ? 1 : 0;
}

int main(void) {
    oc_device dev;
    if (oc_open(&dev, -1)) {
        perror("oc_open");
        return 1;
    }
    int rc = run_scene(&dev, 1920, 1080, 60);
    if (!rc) rc = run_scene(&dev, 2880, 1620, 60);
    oc_close(&dev);
    return rc;
}
