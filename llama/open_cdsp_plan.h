#ifndef OPEN_CDSP_PLAN_H
#define OPEN_CDSP_PLAN_H

#include <stdint.h>

/* Counts are in groups of four HVX rows or tiles of 32 HMX rows.
 * K is the physical width after packing. A zero limit disables that path.
 * Vector execution consumes any remaining rows. */
struct ocdsp_plan {
    uint32_t groups, tiles, hmx_rows;
};

/* Pad only the last HVX group. A lone row uses the vector kernel. */
static inline uint32_t ocdsp_batch_rows(uint32_t remaining, uint32_t groups) {
    if (remaining < 2) return 0;
    return remaining < 4 * groups ? remaining : 4 * groups;
}

static inline struct ocdsp_plan ocdsp_plan_matrix(uint32_t m, uint32_t k, uint32_t n,
                                                 int batch, int hmx, int affine) {
    struct ocdsp_plan p = {0, 0, 0};
    if (!batch || n < 2 || !m || !k || m > 700000 || k > 16384) return p;
    uint32_t scales = k < 1024 ? 128 : k / 8;
    uint32_t x = k + scales * (affine ? 2 : 1);
    p.groups = (1U << 20) / (4 * x);
    if (p.groups > 8) p.groups = 8;
    uint32_t y_groups = (3U << 20) / (16 * m);
    if (p.groups > y_groups) p.groups = y_groups;
    if (!hmx || (m | k) % 32 || k > (affine ? 10880U : 12800U) || n < 16) return p;

    /* Stage FP16 activations in VTCM and reserve page alignment for Y. */
    uint32_t limit = (3840U << 10) / (64 * k);
    uint32_t arena = ((16U << 20) - 4096) / (64 * (k + m));
    if (limit > arena) limit = arena;
    if (!limit) return p;
    p.tiles = limit < 16 ? limit : 16;
    p.hmx_rows = n & ~31U;
    uint32_t tail = n % 32;
    /* Padding within an existing dispatch can save another weight read.
     * Compare bytes only, without assuming a measured HVX/HMX speed ratio. */
    uint64_t weights = (uint64_t)m * (x - k / 2);
    uint64_t padding = 2ULL * (32 - tail) * (m + k);
    if (tail >= 16 || (tail && (n / 32) % p.tiles && padding <= weights))
        p.hmx_rows = n;
    return p;
}

#endif
