#ifndef OPEN_CDSP_Q40_H
#define OPEN_CDSP_Q40_H
#include <stdint.h>
#include <string.h>

// Pack one 512 x 2048 Q4_0 matrix without changing scales or quantized values.
// A tile holds 64 rows from one block column. The scale vector interleaves
// rows 0..31 with 32..63, followed by four word vectors for each half.
static inline void ocdsp_pack_q40_tiles(uint8_t *dst, const uint8_t *src) {
    for (unsigned row = 0; row < 512; row += 64) {
        for (unsigned b = 0; b < 64; ++b, dst += 1152) {
            for (unsigned i = 0; i < 64; ++i) {
                const uint8_t *p = src + (row+i)*1152 + b*18;
                memcpy(dst + (i%32)*4 + (i/32)*2, p, 2);
                for (unsigned j = 0; j < 4; ++j)
                    memcpy(dst + 128*(1 + 4*(i/32) + j) + (i%32)*4, p+2+4*j, 4);
            }
        }
    }
}
#endif
