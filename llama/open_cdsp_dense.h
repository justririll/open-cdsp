#pragma once
#include <stdint.h>
#include <string.h>

// 32 output lanes. Per superblock: d/dmin, four unpacked scale/min
// vectors, and 32 vectors of packed nibbles. No requantization.
static inline void ocdsp_pack_q4k_rows(uint8_t *dst, const uint8_t *src, unsigned cols, unsigned rows) {
    for (unsigned r=0; r<rows; r+=32)
        for (unsigned b=0; b<cols/256; ++b, dst+=37*128)
            for (unsigned i=0; i<32; ++i) {
                const uint8_t *p=src+((r+i)*(cols/256)+b)*144;
                const uint8_t *s=p+4;
                memcpy(dst+i*4,p,4);
                for (unsigned j=0; j<4; ++j) {
                    uint8_t *m=dst+128*(1+j)+4*i;
                    m[0]=s[j]&63;
                    m[1]=s[j+4]&63;
                    m[2]=(s[j+8]&15)|((s[j]>>6)<<4);
                    m[3]=(s[j+8]>>4)|((s[j+4]>>6)<<4);
                }
                for (unsigned j=0; j<32; ++j)
                    memcpy(dst+128*(5+j)+4*i,p+16+j*4,4);
            }
}

static inline void ocdsp_pack_q4k(uint8_t *dst, const uint8_t *src, unsigned cols) {
    ocdsp_pack_q4k_rows(dst,src,cols,1048576/cols);
}

static inline void ocdsp_pack_q6k(uint8_t *dst, const uint8_t *src, unsigned cols) {
    // Retain the original 80-vector shared-expert cache for K=512.
    // Dense K=2048 stores a row scale and four packed subscale vectors.
    unsigned meta=cols==2048 ? 5 : 16;
    for (unsigned r=0; r<1048576/cols; r+=32)
        for (unsigned b=0; b<cols/256; ++b, dst+=(meta+64)*128)
            for (unsigned i=0; i<32; ++i) {
                const uint8_t *p=src+((r+i)*(cols/256)+b)*210;
                _Float16 d;
                memcpy(&d,p+208,2);
                if (cols==2048) {
                    float scale=d;
                    memcpy(dst+4*i,&scale,4);
                    for (unsigned j=0;j<4;j++) memcpy(dst+128*(1+j)+4*i,p+192+4*j,4);
                } else for (unsigned j=0; j<16; ++j) {
                    float scale=(float)d*(int8_t)p[192+j];
                    memcpy(dst+128*j+4*i,&scale,4);
                }
                for (unsigned k=0;k<256;k++) {
                    unsigned h=k/128, t=k%128, lane=t%32;
                    unsigned lo=p[h*64+t%64]>>(t>=64?4:0);
                    unsigned hi=p[128+h*32+lane]>>(2*(t/32));
                    dst[128*(meta+k/4)+4*i+k%4]=(lo&15)|((hi&3)<<4);
                }
            }
}

// 32 output lanes, lossless 6-bit Q6_K (53 HVX vectors = 6784 B per superblock;
// 868352 B per 512x2048 tile, +0.95% vs raw GGUF, -23.2% vs 69-vec compact).
// Layout per 32 rows x 256 cols:
//   w[0]      : fp32 d (32 lanes)
//   w[1..4]   : 16 int8 subscales (4 bytes per word per lane)
//   w[5..36]  : ql nibbles (8 pairs p=0..7 x 4 vecs k=0..3; lo=sub 2p, hi=sub 2p+1)
//   w[37..52] : qh 2-bit pairs (4 quads g=0..3 x 4 vecs k=0..3; bits [1:0]=4g, [3:2]=4g+1,
//               [5:4]=4g+2, [7:6]=4g+3)
static inline void ocdsp_pack_q6k_53_rows(uint8_t *dst, const uint8_t *src, unsigned cols, unsigned rows) {
    for (unsigned r = 0; r < rows; r += 32) {
        for (unsigned b = 0; b < cols / 256; ++b, dst += 53 * 128) {
            memset(dst + 5 * 128, 0, 48 * 128);
            for (unsigned i = 0; i < 32; ++i) {
                const uint8_t *p = src + ((r + i) * (cols / 256) + b) * 210;
                _Float16 d16;
                memcpy(&d16, p + 208, 2);
                float scale = (float)d16;
                memcpy(dst + 4 * i, &scale, 4);
                for (unsigned j = 0; j < 4; ++j)
                    memcpy(dst + 128 * (1 + j) + 4 * i, p + 192 + 4 * j, 4);

                for (unsigned j = 0; j < 16; ++j) {
                    unsigned p_idx = j >> 1; // 0..7
                    unsigned g_idx = j >> 2; // 0..3
                    unsigned qh_shift = (j & 3) * 2;
                    unsigned ql_shift = (j & 1) * 4;
                    for (unsigned m = 0; m < 16; ++m) {
                        unsigned k = j * 16 + m;
                        unsigned h = k >> 7, t = k & 127, lane = t & 31;
                        unsigned lo = (p[h * 64 + (t & 63)] >> (t >= 64 ? 4 : 0)) & 15u;
                        unsigned hi = (p[128 + h * 32 + lane] >> (2 * (t >> 5))) & 3u;
                        unsigned kv = m >> 2, kb = m & 3;
                        dst[128 * (5 + p_idx * 4 + kv) + 4 * i + kb] |= (uint8_t)(lo << ql_shift);
                        dst[128 * (37 + g_idx * 4 + kv) + 4 * i + kb] |= (uint8_t)(hi << qh_shift);
                    }
                }
            }
        }
    }
}

static inline void ocdsp_pack_q6k_53(uint8_t *dst, const uint8_t *src, unsigned cols) {
    ocdsp_pack_q6k_53_rows(dst,src,cols,1048576/cols);
}
