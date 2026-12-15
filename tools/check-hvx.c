// CPU reference for the Rust HVX slices, linked against the Hexagon simulator CRT.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void matvec_q4_super_slice(void *, void *, void *, unsigned, unsigned, unsigned, unsigned, void *);
extern void matvec_q8_super_slice(void *, void *, void *, unsigned, unsigned, unsigned, unsigned, void *);
extern void matmul_q4_batch4_slice(void *, void *, void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                                   void *);

enum { M = 21, MAX_K = 16384 };
static _Alignas(128) uint8_t w[M * MAX_K * 2], x[4 * MAX_K * 2], scratch[128];
static _Alignas(128) float y[4 * M];
static int code(int row, int i, int bits) {
    return ((i * 13 + (i / 9) * 7 + row * 37 + i / 16 * row) & ((1 << bits) - 1)) - (1 << (bits - 1));
}
static int check(int k, int group, int bits, int n, int affine) {
    int shift = group == 16 ? 4 : 5;
    int scales = (k >> shift) < 32 ? 128 : (k >> shift) * 4;
    int chunk = group * 32 < k ? group * 32 : k;
    int bytes = k * bits / 8;
    int shared = affine == 2;
    affine = !!affine;
    int stride = bytes + scales * (1 + (affine && !shared));
    int chunk_shift = __builtin_ctz(chunk);
    memset(w, 0, M * stride);
    memset(x, 0, n * (k + scales * (1 + affine)));
    memset(y, 0xff, sizeof(y));
    for (int r = 0; r < M + n; ++r) {
        for (int i = 0; i < k; ++i) {
            int lane = ((i % 128 >> shift)) * (group / 4) + chunk / 128 - 1 - (i & (chunk - 1)) / 128;
            int idx = (i >> chunk_shift) * 32 + lane;
            float d = ((r + (i >> shift)) % 7 - 3) / 128.f;
            if (affine && i % group == 0) {
                uint8_t *v =
                    r < M ? w + r * stride + bytes + (shared ? 0 : scales) : x + n * (k + scales) + (r - M) * scales;
                ((float *)v)[shared ? lane + 4 : i / group] = ((r * 5 + i / group) % 17 - 8) / 8.f;
            }
            if (r < M) {
                uint8_t *q = w + r * stride;
                if (bits == 4)
                    q[i / 256 * 128 + i % 128] |= (code(r, i, bits) + 8) << (i / 128 % 2 * 4);
                else
                    q[i] = code(r, i, bits);
                ((float *)(q + bytes))[idx] = d;
            } else if (n == 1) {
                x[i] = code(r, i, 8);
                ((float *)(x + k))[idx] = d;
            } else {
                uint8_t *p = x + (i >> chunk_shift) * (chunk + 128) * 4;
                p[(i & (chunk - 1)) / 256 * 1024 + (r - M) * 256 + i % 256] = code(r, i, 8);
                ((float *)(p + chunk * 4))[(r - M) * 32 + lane] = d;
            }
        }
    }
    unsigned arg = (shared ? 1U << 29 : 0) | (affine ? 1U << 31 : 0) | k | (group == 16 ? 1U << 30 : 0);
    for (int tid = 0; tid < 4; ++tid) {
        if (n == 4)
            matmul_q4_batch4_slice(w, x, y, tid, 4, M, M, arg, scratch);
        else if (bits == 4)
            matvec_q4_super_slice(w, x, y, tid, 4, M, arg, scratch);
        else
            matvec_q8_super_slice(w, x, y, tid, 4, M, arg, scratch);
    }
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < M; ++r) {
            int ref = 0;
            for (int i = 0; i < k; ++i)
                ref += code(r, i, bits) * code(M + t, i, 8) * ((r + (i >> shift)) % 7 - 3) *
                       ((M + t + (i >> shift)) % 7 - 3);
            float want = ref / 16384.f;
            if (affine)
                for (int i = 0; i < k / group; ++i)
                    want += ((r * 5 + i) % 17 - 8) * (((M + t) * 5 + i) % 17 - 8) / 64.f;
            float err = y[t * M + r] - want;
            if (!(err < 0.001f && err > -0.001f)) {
                printf("FAIL K=%d group=%d bits=%d N=%d row=%d t=%d got=%f ref=%f\n", k, group, bits, n, r, t,
                       y[t * M + r], want);
                return 1;
            }
        }
    return 0;
}
extern void dequant_q4_hmx_tiles(void *, void *, unsigned, unsigned, void *);

// Cover all byte values, distinct adjacent tiles and a partial worker group.
static int check_tiles(int affine) {
    enum { tiles = 7 };
    static _Alignas(128) uint16_t src[tiles * 384], dst[tiles * 1024];
    unsigned stride = affine ? 384 : 320;
    memset(dst, 0xff, sizeof(dst));
    for (unsigned i = 0; i < tiles; ++i) {
        uint16_t *p = src + i * stride;
        for (int l = 0; l < 64; ++l) {
            p[l] = l & 1 ? 0xbc00 : 0x3c00;
            if (affine) p[64 + l] = l & 2 ? 0xbc00 : 0x3c00;
        }
        uint8_t *q = (uint8_t *)(p + stride - 256);
        for (unsigned b = 0; b < 512; ++b) q[b] = b * 197 + i * 19;
    }
    for (unsigned t = 0; t < 4; ++t)
        dequant_q4_hmx_tiles(src, dst, t, tiles * 32 | (affine ? 1U << 31 : 0), scratch);
    for (unsigned i = 0; i < tiles; ++i) {
        const uint8_t *q = (const uint8_t *)(src + (i + 1) * stride - 256);
        for (unsigned j = 0; j < 1024; ++j) {
            unsigned lane = j % 64;
            unsigned byte = (j / 256) * 128 + 2 * lane + (j / 64) % 2;
            int value = ((q[byte] >> (j / 128 % 2 * 4)) & 15) - 8;
            if (lane & 1) value = -value;
            if (affine) value += lane & 2 ? -1 : 1;
            uint16_t h = dst[i * 1024 + j];
            float result = __builtin_ldexpf(1024 + (h & 1023), ((h >> 10) & 31) - 25);
            if (h & 32768) result = -result;
            if (!(result >= value - 0.02f && result <= value + 0.02f)) {
                printf("FAIL HMX unpack affine=%d tile=%u lane=%u got=%f ref=%d\n",
                       affine, i, j, result, value);
                return 1;
            }
        }
    }
    return 0;
}

int main(void) {
    int errors = 0;
    for (int k = 256; k <= 4096; k *= 2)
        for (int g = 16; g <= 32; g *= 2) {
            errors += check(k, g, 4, 1, 0);
            errors += check(k, g, 4, 4, 0);
            errors += check(k, g, 8, 1, 0);
            if (g == 32) errors += check(k, g, 8, 1, 1);
            errors += check(k, g, 4, 1, 1);
            errors += check(k, g, 4, 4, 1);
        }
    errors += check(512, 32, 4, 1, 2);
    errors += check(512, 32, 4, 4, 2);
    errors += check(8192, 32, 4, 1, 0);
    errors += check(MAX_K, 32, 4, 1, 1);
    errors += check_tiles(0);
    errors += check_tiles(1);
    printf("59 HVX shapes and 2 HMX unpack cases, %d failures\n", errors);
    return errors != 0;
}
