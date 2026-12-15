// SPDX-License-Identifier: GPL-2.0
/* Sustained CDSP DDR load: Q4_HMX MATMUL ioctls in a loop from a second
 * client. Weights live in the 16 MB arena (m*k*5/8 = 10.5 MB), so every
 * call streams ~10.5 MB of weights through the same HMX decode path the
 * MoE queue uses.
 *
 * Compile with the uapi that matches the installed kmod (profile18 dir):
 *   gcc -O2 -I <uapi-dir> -I api -o tools/cdsp-streamer \
 *       tools/cdsp-streamer.c api/ocdsp.c
 */
#include "ocdsp.h"
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile int run = 1;
static void stop(int s) { (void)s; run = 0; }

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    double seconds = argc > 1 ? atof(argv[1]) : 30.0;
    oc_device d;
    if (oc_open(&d, -1)) { perror("oc_open"); return 1; }
    fprintf(stderr, "streamer: caps abi=%u fw=%u arena=%u features=0x%x\n",
            d.caps.abi, d.caps.firmware, d.caps.arena_bytes, d.caps.features);

    const uint32_t m = 8192, k = 2048;      /* (m|k) % 32 == 0, k <= 12800 */
    const uint32_t w_off = 0;
    const uint32_t x_off = 12u << 20;
    const uint32_t y_off = 14u << 20;
    const double wbytes = (double)m * k * 5.0 / 8.0;   /* Q4_HMX weights */

    if (wbytes > 11.5 * 1048576.0 || y_off + 2u * m * 2u > d.caps.arena_bytes) {
        fprintf(stderr, "streamer: layout exceeds arena\n");
        return 1;
    }
    memset(d.arena + w_off, 1, (size_t)wbytes);   /* garbage weights are fine */
    memset(d.arena + x_off, 0x3c, 2u * k * 2u);   /* fp16 1.0-ish */

    struct open_cdsp_matmul job = {
        .format = OPEN_CDSP_Q4_HMX, .n = 1, .m = m, .k = k,
        .x_offset = x_off, .y_offset = y_off, .weight_offset = w_off,
    };
    if (oc_matmul(&d, &job)) { perror("oc_matmul warmup"); return 1; }

    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    double t0 = now();
    uint64_t calls = 0;
    while (run && now() - t0 < seconds) {
        if (oc_matmul(&d, &job)) { perror("oc_matmul"); return 1; }
        calls++;
    }
    double el = now() - t0;
    printf("streamer: %llu calls in %.1fs, weights %.2f GB, rate %.1f GB/s\n",
           (unsigned long long)calls, el, calls * wbytes / 1e9,
           calls * wbytes / el / 1e9);
    return 0;
}
