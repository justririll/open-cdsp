#include "../llama/open_cdsp_plan.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    assert(!ocdsp_plan_matrix(64, 256, 1, 1, 1, 0).groups);
    assert(!ocdsp_plan_matrix(64, 256, 32, 0, 1, 0).tiles);
    assert(!ocdsp_plan_matrix(64, 256, 32, 1, 0, 0).tiles);
    assert(!ocdsp_plan_matrix(48, 256, 32, 1, 1, 0).tiles);
    assert(ocdsp_plan_matrix(64, 256, 33, 1, 1, 0).hmx_rows == 32);
    assert(ocdsp_plan_matrix(8192, 256, 33, 1, 1, 0).hmx_rows == 33);
    assert(ocdsp_plan_matrix(8192, 256, 513, 1, 1, 0).hmx_rows == 512);
    assert(ocdsp_plan_matrix(64, 11264, 32, 1, 1, 0).tiles);
    assert(!ocdsp_plan_matrix(64, 11264, 32, 1, 1, 1).tiles);
    assert(ocdsp_batch_rows(1, 8) == 0);
    assert(ocdsp_batch_rows(2, 8) == 2);
    assert(ocdsp_batch_rows(3, 8) == 3);
    assert(ocdsp_batch_rows(7, 8) == 7);
    assert(ocdsp_batch_rows(7, 1) == 4);
    assert(ocdsp_batch_rows(33, 8) == 32);
    unsigned count = 0;
    for (unsigned m = 16; m <= 700000; m *= 2)
    for (unsigned k = 256; k <= 16384; k *= 2)
    for (unsigned n = 1; n <= 1025; ++n)
    for (unsigned a = 0; a <= 1; ++a) {
        struct ocdsp_plan p = ocdsp_plan_matrix(m, k, n, 1, 1, a);
        unsigned x = k + (k < 1024 ? 128 : k/8) * (1+a);
        assert(p.groups <= 8 && 4*p.groups*x <= (1U<<20));
        assert(16*p.groups*m <= (3U<<20));
        assert(p.hmx_rows <= n && (!p.hmx_rows || p.tiles));
        assert(p.tiles <= 16 && p.tiles*64*k <= (3840U<<10));
        assert(p.tiles*64*(k+m) + 4096 <= (16U<<20));
        assert(p.hmx_rows == n || p.hmx_rows % 32 == 0);
        unsigned left = n - p.hmx_rows;
        if (p.groups) {
            unsigned calls = 0;
            while (left > 1) {
                unsigned rows = ocdsp_batch_rows(left, p.groups);
                assert(rows >= 2 && rows <= left && (rows + 3)/4 <= p.groups);
                left -= rows;
                ++calls;
            }
            assert(calls + left == (n - p.hmx_rows + 4*p.groups - 1)/(4*p.groups));
        }
        ++count;
    }
    printf("%u plans checked\n", count);
}
