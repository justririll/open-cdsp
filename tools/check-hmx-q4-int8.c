// Validate and benchmark the 18-packet on-DSP Q4->INT8 HMX decode kernel
// (OPEN_CDSP_HMX_Q4_INT8) side-by-side with raw OPEN_CDSP_HMX_U8S8.
#include "ocdsp.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int8_t ref_round_s8(uint8_t mb, int8_t q4) {
    // Hexagon vround(Vu.h, Vv.h):sat computes round-half-up: sat_s8((val + 128) >> 8),
    // where val = (int)mb * (q4 * 16).
    int32_t prod = (int32_t)mb * ((int32_t)q4 * 16);
    int32_t q = (prod + 128) >> 8;
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

static int check(oc_device *d, unsigned m, unsigned k) {
    const unsigned mt = m / 32, kt = k / 32;
    const size_t q4_bytes = (size_t)mt * kt * 640;
    const size_t s8_bytes = (size_t)m * k;
    const uint32_t y_off = (k * 4 + 127U) & ~127U;
    const uint32_t w_off = (y_off + m * 4 + 255U) & ~127U;
    assert(w_off + q4_bytes <= d->caps.arena_bytes);

    uint8_t *x = d->arena;
    int32_t *y = (void *)(x + y_off);
    uint8_t *wq4 = x + w_off;
    memset(x, 0, k * 4);
    for (unsigned i = 0; i < k; ++i) x[4 * i] = (uint8_t)(rand() & 0xff);

    // Build 640-byte Q4->INT8 tiles and exact reference s8 weights.
    int8_t *wref = malloc(s8_bytes);
    assert(wref != NULL);
    for (unsigned ti = 0; ti < mt; ++ti) {
        for (unsigned ki = 0; ki < kt; ++ki) {
            uint8_t *tile = wq4 + ((size_t)ti * kt + ki) * 640;
            uint8_t *v_mb = tile;
            for (unsigned r = 0; r < 32; ++r) {
                uint8_t mb = (uint8_t)(rand() % 240);
                if (ti == 0 && r == 0) mb = 255;
                if (ti == 0 && r == 1) mb = 16;
                for (unsigned b = 0; b < 4; ++b)
                    v_mb[r * 4 + b] = mb;
            }
            for (unsigned qv = 0; qv < 4; ++qv) {
                uint8_t *vq = tile + 128 + qv * 128;
                for (unsigned r = 0; r < 32; ++r) {
                    uint8_t mb = v_mb[r * 4];
                    for (unsigned b = 0; b < 4; ++b) {
                        int8_t q_lo = (int8_t)((rand() % 16) - 8);
                        int8_t q_hi = (int8_t)((rand() % 16) - 8);
                        if (ti == 0 && r == 0) { q_lo = -8; q_hi = 7; }
                        vq[r * 4 + b] = (uint8_t)((q_lo & 0x0f) | ((q_hi & 0x0f) << 4));
                        unsigned idx_lo = (qv * 2) * 128 + r * 4 + b;
                        unsigned idx_hi = (qv * 2 + 1) * 128 + r * 4 + b;
                        wref[(size_t)ti * 32 * k + ki * 1024 + idx_lo] = ref_round_s8(mb, q_lo);
                        wref[(size_t)ti * 32 * k + ki * 1024 + idx_hi] = ref_round_s8(mb, q_hi);
                    }
                }
            }
        }
    }

    struct open_cdsp_matmul jq4 = {
        .format = OPEN_CDSP_HMX_Q4_INT8, .n = 1, .m = m, .k = k,
        .y_offset = y_off, .weight_offset = w_off,
    };
    int errors = 0;
    for (unsigned run = 0; run < 2; ++run) {
        if (run) for (unsigned i = 0; i < k; ++i) x[4 * i] = 255;
        memset(y, 0, m * 4);
        y[m] = -1;
        assert(!oc_matmul(d, &jq4));
        assert(y[m] == -1);
        for (unsigned r = 0; r < m; ++r) {
            int32_t ref = 0;
            unsigned ti = r / 32, rr = r % 32;
            for (unsigned ki = 0; ki < kt; ++ki) {
                const uint8_t *tile = wq4 + ((size_t)ti * kt + ki) * 640;
                uint8_t mb = tile[rr * 4];
                int32_t blk = 0;
                for (unsigned qv = 0; qv < 4; ++qv) {
                    const uint8_t *vq = tile + 128 + qv * 128;
                    for (unsigned b = 0; b < 4; ++b) {
                        uint8_t packed = vq[rr * 4 + b];
                        int8_t q_lo16 = (int8_t)((packed << 4) & 0xf0);
                        int8_t q_hi16 = (int8_t)(packed & 0xf0);
                        blk += (int32_t)x[4 * (ki * 32 + (qv * 2) * 4 + b)] * q_lo16;
                        blk += (int32_t)x[4 * (ki * 32 + (qv * 2 + 1) * 4 + b)] * q_hi16;
                    }
                }
                ref += (blk >> 4) * (int32_t)mb;
            }
            if (ref != y[r] && errors++ < 5)
                fprintf(stderr, "Q4_INT8 M=%u K=%u r=%u expected=%d got=%d (diff=%d)\n",
                        m, k, r, ref, y[r], y[r] - ref);
        }
    }

    // Compare cycle count against raw OPEN_CDSP_HMX_U8S8 if s8 fits in arena.
    uint32_t s8_cycles = 0;
    if (w_off + s8_bytes <= d->caps.arena_bytes) {
        memcpy(x + w_off, wref, s8_bytes);
        struct open_cdsp_matmul js8 = {
            .format = OPEN_CDSP_HMX_U8S8, .n = 1, .m = m, .k = k,
            .y_offset = y_off, .weight_offset = w_off,
        };
        assert(!oc_matmul(d, &js8));
        s8_cycles = js8.cycles;
    }
    printf("HMX Q4->INT8 M=%4u K=%5u | q4_cyc=%7u (%.1f B/c) | raw_s8_cyc=%7u | errors=%d\n",
           m, k, jq4.cycles, (double)q4_bytes / (jq4.cycles ? jq4.cycles : 1),
           s8_cycles, errors);
    free(wref);
    return errors;
}

int main(void) {
    oc_device d;
    assert(!oc_open(&d, -1));
    assert(d.caps.formats & (1U << OPEN_CDSP_HMX_Q4_INT8));
    srand(394);
    int errors = 0;
    errors += check(&d, 32, 32);
    errors += check(&d, 8192, 256);
    errors += check(&d, 2048, 512);
    errors += check(&d, 4096, 2048);
    errors += check(&d, 608, 2080);
    errors += check(&d, 256, 8192);
    errors += check(&d, 96, 16384);
    oc_close(&d);
    return errors != 0;
}
