// Build with -O3 -fPIC -shared -fopenmp -Illama. Inputs are little-endian GGUF.
#include "open_cdsp_q40.h"

#include "open_cdsp_dense.h"

void pack_moe(unsigned kind, uint8_t *dst, const uint8_t *src) {
    if (kind<3) {
        #pragma omp parallel for num_threads(6) schedule(static)
        for (int i=0; i<256; ++i) {
            if (kind==2) ocdsp_pack_q4k(dst+i*606208,src+i*589824,512);
            else ocdsp_pack_q40_tiles(dst+i*589824,src+i*589824);
        }
    } else if (kind==3) {
        for (unsigned i=0;i<256;i++)
            for (unsigned k=0;k<2048;k++)
                memcpy(dst+4*((i/32*2048+k)*32+i%32), src+4*(2048*i+k),4);
    } else if (kind==4) memcpy(dst,src,8192);
    else if (kind==7) ocdsp_pack_q6k(dst,src,512);
    else ocdsp_pack_q4k(dst,src,kind==8?512:2048);
}
