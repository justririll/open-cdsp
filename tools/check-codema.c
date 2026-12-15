// SPDX-License-Identifier: GPL-2.0-only
/* Aggregate DDR bandwidth probe: Oryon cores + CDSP uDMA at the same time.
 * Gate for the heterogeneous co-decode plan (TODO Tier 4): decode is
 * bandwidth-bound, so the CDSP only helps if its ~60 GB/s DMA lane adds
 * to the CPUs' ~55 GB/s instead of sharing the same DDR budget.
 *
 * Phases: cdsp (CMD_DMA_BW 4T loop), cpu (N threads streaming a RAM
 * buffer), both at once. Prints GB/s per phase and the combined sum.
 *
 * Run inside tools/open-cdsp-ctl so the firmware is up and the bus voted:
 *   tools/open-cdsp-ctl run ./check-codema [cpu_threads] [seconds] [buf_mb]
 */
#include "open_cdsp_uapi.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <sys/mman.h>

static volatile uint32_t *mb;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint32_t mb_r32(unsigned off) { return mb[off / 4]; }
static void mb_w32(unsigned off, uint32_t v) { mb[off / 4] = v; }

static uint32_t cdsp_cmd(uint32_t op, uint32_t a, uint32_t b, uint32_t c) {
    uint32_t seq = mb_r32(0x30);
    if (mb_r32(0x34) != seq) {
        fprintf(stderr, "codema: mailbox busy at seq %u\n", seq);
        exit(1);
    }
    mb_w32(0x38, op);
    mb_w32(0x3c, a);
    mb_w32(0x40, b);
    mb_w32(0x44, c);
    mb_w32(0x30, seq + 1);
    uint64_t spins = 0;
    while (mb_r32(0x34) != seq + 1) {
        if (++spins > 40000000000ULL) {
            fprintf(stderr, "codema: op %u timeout (exc_ssr=0x%x elr=0x%x)\n",
                    op, mb_r32(0x54), mb_r32(0x58));
            exit(1);
        }
    }
    return mb_r32(0x48);
}

/* 512 words = 4 KB per step; 8 loads of the same cacheline are free. */
#define STRIDE_WORDS 512

static volatile int g_run;
static volatile uint64_t g_sink;

struct cpu_arg { uint64_t *buf; size_t words; uint64_t bytes; int tid; int nthreads; };

static void *cpu_counted(void *p) {
    struct cpu_arg *a = p;
    uint64_t acc = a->tid;
    size_t i = (size_t)a->tid * STRIDE_WORDS;
    while (g_run) {
        const volatile uint64_t *w = (const volatile uint64_t *)(a->buf + i);
        /* 8 loads, each on its own 64-byte cacheline: 512 B DRAM traffic. */
        acc ^= w[0] ^ w[64] ^ w[128] ^ w[192] ^ w[256] ^ w[320] ^ w[384] ^ w[448];
        if (acc == 0xdeadbeefdeadbeefULL) g_sink++;   /* never taken */
        i += (size_t)a->nthreads * STRIDE_WORDS;
        if (i + STRIDE_WORDS > a->words) i = (size_t)a->tid * STRIDE_WORDS;
        a->bytes += 512;
    }
    g_sink ^= acc;
    return NULL;
}

static double cpu_run(pthread_t *th, struct cpu_arg *args, int nthreads,
                      double seconds, uint64_t *bytes_out) {
    g_run = 1;
    for (int i = 0; i < nthreads; i++)
        pthread_create(&th[i], NULL, cpu_counted, &args[i]);
    double t0 = now();
    while (now() - t0 < seconds)
        ;
    g_run = 0;
    uint64_t bytes = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        bytes += args[i].bytes;
    }
    *bytes_out = bytes;
    return bytes / (now() - t0);
}

#define DMA_BYTES_PER_CALL (16.0 * 1048576.0)

int main(int argc, char **argv) {
    int nthreads = argc > 1 ? atoi(argv[1]) : 8;
    double seconds = argc > 2 ? atof(argv[2]) : 8.0;
    size_t buf_mb = argc > 3 ? (size_t)atol(argv[3]) : 4096;

    int fd = open("/dev/open-cdsp", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/open-cdsp"); return 1; }
    mb = mmap(NULL, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mb == MAP_FAILED) { perror("mmap mailbox"); return 1; }

    printf("codema: fw=%u ping=%u\n", mb_r32(0x04), cdsp_cmd(1, 0, 0, 0));
    cdsp_cmd(9, 0x1f, 0, 0);                   /* TCM banks on */
    cdsp_cmd(23, 1, 0, 0);                     /* warm up the DMA path */

    uint64_t *buf = mmap(NULL, buf_mb << 20, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap buffer"); return 1; }
    memset(buf, 1, buf_mb << 20);
    size_t words = (buf_mb << 20) / 8;

    pthread_t th[64];
    struct cpu_arg args[64];

    /* Phase 1: CDSP only. */
    double t0 = now();
    uint64_t calls = 0;
    while (now() - t0 < seconds) {
        cdsp_cmd(23, 1, 0, 0);
        calls++;
    }
    double cdsp_solo = calls * DMA_BYTES_PER_CALL / (now() - t0);
    printf("cdsp_solo: %.1f GB/s (%llu calls)\n",
           cdsp_solo / 1e9, (unsigned long long)calls);

    /* Phase 2: CPU only. */
    for (int i = 0; i < nthreads; i++)
        args[i] = (struct cpu_arg){ buf, words, 0, i, nthreads };
    uint64_t bytes;
    double cpu_solo = cpu_run(th, args, nthreads, seconds, &bytes);
    printf("cpu_solo(%d threads): %.1f GB/s\n", nthreads, cpu_solo / 1e9);

    /* Phase 3: both at once. */
    for (int i = 0; i < nthreads; i++)
        args[i] = (struct cpu_arg){ buf, words, 0, i, nthreads };
    g_run = 1;
    for (int i = 0; i < nthreads; i++)
        pthread_create(&th[i], NULL, cpu_counted, &args[i]);
    t0 = now();
    calls = 0;
    while (now() - t0 < seconds) {
        cdsp_cmd(23, 1, 0, 0);
        calls++;
    }
    g_run = 0;
    bytes = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        bytes += args[i].bytes;
    }
    double dt = now() - t0;
    double cdsp_both = calls * DMA_BYTES_PER_CALL / dt;
    double cpu_both = bytes / dt;
    printf("both: cpu=%.1f GB/s + cdsp=%.1f GB/s = %.1f GB/s total\n",
           cpu_both / 1e9, cdsp_both / 1e9, (cpu_both + cdsp_both) / 1e9);
    return 0;
}
