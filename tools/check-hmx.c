// Exercise HMX DMA group boundaries, partial output stripes and FP16 tiles.
#include "ocdsp.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(const void *a, const void *b) {
    unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    return (x > y) - (x < y);
}

static int code(unsigned i, unsigned k) {
    return (int)((i * 3 + k * 5 + i * k) % 13) - 6;
}

static int offset(unsigned i, unsigned k) {
    return (int)((i * 7 + k) % 5) - 2;
}

static void check(oc_device *d, unsigned m, unsigned k, unsigned n, unsigned affine) {
    unsigned rows = m / 32, depth = k / 32, tokens = n == 1 ? 1 : n / 32;
    int lanes = n == 1 ? 64 : 1024;
    unsigned physical = n == 1 ? 2 : n;
    unsigned stride = affine ? 768 : 640;
    struct open_cdsp_matmul job = {
        .format = OPEN_CDSP_Q4_HMX, .k = k, .m = m, .n = n,
        .flags = affine ? OPEN_CDSP_MATMUL_AFFINE : 0,
        .y_offset = 2 * k * physical, .weight_offset = 2 * (m + k) * physical + 128,
    };
    if (n == 1 && (d->caps.features & OPEN_CDSP_FEATURE_PIPELINE) && getenv("OPEN_CDSP_HMX_PIPELINE"))
        job.flags |= OPEN_CDSP_MATMUL_PIPELINE;
    assert(job.weight_offset + rows * depth * stride <= d->caps.arena_bytes);
    _Float16 *x = (_Float16 *)d->arena;
    _Float16 *y = (_Float16 *)(d->arena + job.y_offset);
    for (unsigned i = 0; i < rows; ++i) {
        for (unsigned j = 0; j < depth; ++j) {
            unsigned char *w = d->arena + job.weight_offset + (i * depth + j) * stride;
            for (int l = 0; l < 64; ++l) {
                ((_Float16 *)w)[l] = 1;
                if (affine) ((_Float16 *)w)[64 + l] = offset(i, j);
            }
            memset(w + stride - 512, (code(i, j) + 8) * 17, 512);
        }
    }
    unsigned times[9];
    for (unsigned run = 0; run < 9; ++run) {
        // Select a different K block for every token tile and invocation.
        memset(x, 0, job.y_offset);
        for (unsigned t = 0; t < tokens; ++t) {
            unsigned j = (t + run) % depth;
            for (int l = 0; l < lanes; ++l)
                x[(t * depth + j) * lanes + l] = n == 1 && (l & 1) ? 0 : t % 3 + 1;
        }
        memset(y, 0xff, m * physical * 2);
        y[m*physical] = -1;
        if (oc_matmul(d, &job)) { perror("HMX"); exit(1); }
        assert(y[m*physical] == -1);
        times[run] = job.cycles;
        for (unsigned t = 0; t < tokens; ++t) {
            unsigned j = (t + run) % depth;
            for (unsigned i = 0; i < rows; ++i) {
                int w = code(i, j) + (affine ? offset(i, j) : 0);
                float ref = 32 * (int)(t % 3 + 1) * w;
                for (int l = 0; l < lanes; ++l) {
                    float v = y[(t * rows + i) * lanes + l];
                    if (n == 1 && (l & 1)) {
                        assert(v == 0);
                        continue;
                    }
                    if (!(fabsf(v - ref) <= 0.5f + fabsf(ref) / 512)) {
                        fprintf(stderr, "M=%u K=%u N=%u affine=%u run=%u t=%u row=%u lane=%d got=%g expected=%g\n",
                                m, k, n, affine, run, t, i, l, v, ref);
                        exit(1);
                    }
                }
            }
        }
    }
    qsort(times, 9, sizeof(*times), compare);
    printf("HMX M=%u K=%u N=%u affine=%u cycles=%u\n", m, k, n, affine, times[4]);
}

int main(void) {
    oc_device d;
    assert(!oc_open(&d, -1));
    for (unsigned a = 0; a <= 1; ++a) {
        if (d.caps.features & OPEN_CDSP_FEATURE_HMX_DECODE) {
            check(&d, 32, 32, 1, a);
            check(&d, 544, 256, 1, a);
            check(&d, 608, 2080, 1, a);
            check(&d, 96, a ? 10880 : 12800, 1, a);
            check(&d, 8192, 2048, 1, a);
        }
        check(&d, 32, 32, 32, a);
        check(&d, 544, 256, 128, a);
        check(&d, 288, 512, 512, a);
        check(&d, 160, 1024, 1024, a);
        check(&d, 608, 2080, 96, a);
        check(&d, 96, a ? 10880 : 12800, 64, a);
        check(&d, 8192, 256, 128, a);
        check(&d, 8192, 2048, 128, a);
        check(&d, 2048, 4096, 128, a);
    }
    oc_close(&d);
    return 0;
}
