// Validate the native unsigned-byte x signed-byte HMX decode kernel.
#include "ocdsp.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check(oc_device *d, unsigned m, unsigned k) {
    struct open_cdsp_matmul j = {
        .format = OPEN_CDSP_HMX_U8S8, .n = 1, .m = m, .k = k,
        .y_offset = k * 4, .weight_offset = (m + k) * 4 + 128,
    };
    assert(j.weight_offset + m*k <= d->caps.arena_bytes);
    uint8_t *x = d->arena;
    int32_t *y = (void *)(x + j.y_offset);
    int8_t *w = (void *)(x + j.weight_offset);
    memset(x, 0, k * 4);
    for (unsigned i = 0; i < k; ++i) x[4*i] = (uint8_t)rand();
    for (unsigned r = 0; r < m; ++r)
        for (unsigned i = 0; i < k; ++i)
            w[(r/32)*32*k + i/4*128 + r%32*4 + i%4] =
                r == 0 ? -128 : r == 1 ? 127 : r < 8 ? (int)(rand() % 32) + 96 :
                r < 16 ? (int)(rand() % 32) - 128 : (int)(rand() % 256) - 128;
    int errors = 0;
    for (unsigned run = 0; run < 2; ++run) {
        if (run) for (unsigned i = 0; i < k; ++i) x[4*i] = 255;
        memset(y, 0, m * 4);
        y[m] = -1;
        assert(!oc_matmul(d, &j));
        assert(y[m] == -1);
        for (unsigned r = 0; r < m; ++r) {
            int32_t ref = 0;
            for (unsigned i = 0; i < k; ++i)
                ref += x[4*i] * w[r/32*32*k + i/4*128 + r%32*4 + i%4];
            if (ref != y[r] && errors++ < 3)
                fprintf(stderr, "K=%u r=%u expected=%d got=%d\n", k, r, ref, y[r]);
        }
    }
    printf("HMX U8S8 M=%u K=%u cycles=%u errors=%d\n", m, k, j.cycles, errors);
    return errors;
}

int main(void) {
    oc_device d;
    assert(!oc_open(&d, -1));
    assert(d.caps.formats & (1U << OPEN_CDSP_HMX_U8S8));
    srand(394);
    int errors = check(&d, 32, 32);
    errors += check(&d, 8192, 256);
    errors += check(&d, 2048, 512);
    errors += check(&d, 4096, 2048);
    errors += check(&d, 608, 2080);
    errors += check(&d, 256, 8192);
    errors += check(&d, 96, 16384);
    oc_close(&d);
    return errors != 0;
}
