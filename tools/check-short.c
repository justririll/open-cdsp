// Q4 decode regression and device-cycle benchmark. Use exact integer inputs
// so row interleaving, tails and tiling errors are visible at sub-unit tolerance after QFloat conversion.
#include "ocdsp.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { K = 256, M = 8192, REPEATS = 31 };

static int compare(const void *a, const void *b) {
    unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    return (x > y) - (x < y);
}

static unsigned lane(unsigned g) { return 8 * (g % 4) + 1 - g / 4; }

static void check(oc_device *d, unsigned affine) {
    struct open_cdsp_matmul job = {
        .format = OPEN_CDSP_Q4_VECTOR, .k = K, .n = 1,
        .flags = affine ? OPEN_CDSP_MATMUL_AFFINE : 0,
        .y_offset = 0x10000, .weight_offset = 0x100000,
    };
    int8_t x[K];
    int ref[M] = {0};
    float *y = (float *)(d->arena + job.y_offset);
    float *xd = (float *)(d->arena + K);
    unsigned stride = 256 + 128 * affine;
    memset(xd, 0, 256);
    for (unsigned i = 0; i < K; ++i) {
        unsigned g = i / 32;
        x[i] = rand() % 255 - 127;
        xd[lane(g)] = (int)(g % 5) - 2;
        xd[32 + g] += x[i] * xd[lane(g)];
    }
    memcpy(d->arena, x, K);
    for (unsigned r = 0; r < M; ++r) {
        _Alignas(128) unsigned char packed[384] = {0};
        float *wd = (float *)(packed + 128);
        for (unsigned g = 0; g < 8; ++g) {
            int scale = rand() % 9 - 4;
            int bias = affine ? rand() % 17 - 8 : 0;
            wd[lane(g)] = scale;
            wd[32 + g] = bias;
            for (unsigned i = 32 * g; i < 32 * (g + 1); ++i) {
                int q = rand() % 16;
                packed[i % 128] |= q << (4 * (i / 128));
                ref[r] += ((q - 8) * scale + bias) * x[i] * (int)xd[lane(g)];
            }
        }
        memcpy(d->arena + job.weight_offset + r * stride, packed, stride);
    }
    const unsigned sizes[] = {16, 17, 21, 31, 33, 681, 683, 1025, M};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        job.m = sizes[i];
        unsigned times[REPEATS];
        unsigned runs = job.m == M ? REPEATS : 1;
        for (unsigned j = 0; j < runs; ++j) {
            memset(y, 0xff, job.m * sizeof(float));
            y[job.m] = -1;
            assert(!oc_matmul(d, &job));
            times[j] = job.cycles;
            assert(y[job.m] == -1);
            for (unsigned r = 0; r < job.m; ++r) {
                if (!(fabsf(y[r] - ref[r]) < 0.25f)) {
                    fprintf(stderr, "affine=%u M=%u row=%u got=%.10g expected=%d\n",
                            affine, job.m, r, y[r], ref[r]);
                    exit(1);
                }
            }
        }
        if (runs > 1) {
            qsort(times, runs, sizeof(*times), compare);
            printf("Q4 K=%u M=%u affine=%u median=%u cycles (%u runs)\n",
                   K, job.m, affine, times[runs / 2], runs);
        }
    }
}

int main(void) {
    oc_device d;
    assert(!oc_open(&d, -1));
    srand(764);
    check(&d, 0);
    check(&d, 1);
    oc_close(&d);
    return 0;
}
