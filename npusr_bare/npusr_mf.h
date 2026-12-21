/*
 * npusr_mf.h - Ultra-fast 4-thread HMX+HVX Frame Generation v2.1 (mfnet_v21) on Hexagon V73.
 *
 * Architecture (100% bit-exact with QuantMFNetV21):
 *   1. 4-hardware-thread execution (main HMX thread + 3 HVX helper threads = all 4 HVX units).
 *      Helpers are spawned once per frame and joined on exit (zero idle HVX lock leaks,
 *      identical teardown safety to SR's helper_thread).
 *   2. SKEW=3 lagged HMX wavefront (MF_RING=5): helper threads execute pure-HVX 4x4 transpose
 *      pack+shift, inter-layer shift, and unpack (plus fused E1 rgb2 extraction & fused levC
 *      final output pack) IN PARALLEL with HMX matrix multiply!
 *   3. All non-HMX stages (s2d, 13x7 cvA, 2x2-hoisted warpB, 5x5 cvB, levB accum, 2x2-hoisted
 *      warpC, 3x3 cvC) run across all 4 HVX hardware threads with zero-branch interior fast paths
 *      and zero HVX-to-scalar store-forwarding stalls.
 *   4. All 8 stages' weights + SR slot 0 + wavefront rings stay resident in 1-cycle VTCM,
 *      while blk_a/blk_b live in L1/L2-cached DDR.
 */
#ifndef NPUSR_MF_H
#define NPUSR_MF_H

typedef HVX_Vector mf_hvx_uvec __attribute__((aligned(1)));

/* Exact round(255 / (1 + exp(-(u - 128) * 0.0625))) LUT (no libm expf on DSP) */
static const uint8_t mf_sig_lut[256] = {
     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,
     1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   2,   2,
     2,   2,   2,   2,   2,   2,   2,   3,   3,   3,   3,   3,   4,   4,   4,   4,
     5,   5,   5,   6,   6,   6,   7,   7,   7,   8,   8,   9,   9,  10,  11,  11,
    12,  13,  13,  14,  15,  16,  17,  18,  19,  21,  22,  23,  25,  26,  28,  29,
    31,  33,  35,  37,  39,  42,  44,  46,  49,  52,  54,  57,  60,  63,  66,  69,
    73,  76,  80,  83,  87,  91,  94,  98, 102, 106, 110, 114, 118, 122, 126, 128,
   128, 131, 135, 139, 143, 147, 151, 155, 159, 163, 166, 170, 173, 177, 180, 184,
   187, 190, 193, 196, 199, 202, 204, 207, 210, 212, 214, 217, 219, 221, 223, 224,
   226, 228, 229, 231, 232, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 243,
   244, 245, 245, 246, 246, 247, 247, 248, 248, 249, 249, 249, 250, 250, 250, 251,
   251, 251, 251, 251, 252, 252, 252, 252, 252, 252, 253, 253, 253, 253, 253, 253,
   253, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254,
   254, 254, 254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
   255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

static const uint8_t mf_lane0_mask[128] __attribute__((aligned(128))) = {
   [0] = 0xFF, [32] = 0xFF, [64] = 0xFF, [96] = 0xFF
};

static const uint8_t mf_cv3x3_keep_mask[128] __attribute__((aligned(128))) = {
   0,0,0,0,0,0,0,0,0, 255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
   0,0,0,0,0,0,0,0,0, 255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
   0,0,0,0,0,0,0,0,0, 255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
   0,0,0,0,0,0,0,0,0, 255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
};

static const uint8_t mf_cv5_ax[25] __attribute__((aligned(16))) = {
   32, 80, 128, 176, 224, 32, 80, 128, 176, 224, 32, 80, 128, 176, 224, 32,
   80, 128, 176, 224, 32, 80, 128, 176, 224,
};
static const uint8_t mf_cv5_ay[25] __attribute__((aligned(16))) = {
   32, 32, 32, 32, 32, 80, 80, 80, 80, 80, 128, 128, 128, 128, 128, 176,
   176, 176, 176, 176, 224, 224, 224, 224, 224,
};
static const uint8_t mf_cv13_ax[91] __attribute__((aligned(16))) = {
   32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 32, 48, 64,
   80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 32, 48, 64, 80, 96, 112,
   128, 144, 160, 176, 192, 208, 224, 32, 48, 64, 80, 96, 112, 128, 144, 160,
   176, 192, 208, 224, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208,
   224, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 32, 48,
   64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224,
};
static const uint8_t mf_cv13_ay[91] __attribute__((aligned(16))) = {
   32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 64, 64, 64,
   64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 96, 96, 96, 96, 96, 96,
   96, 96, 96, 96, 96, 96, 96, 128, 128, 128, 128, 128, 128, 128, 128, 128,
   128, 128, 128, 128, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160,
   160, 192, 192, 192, 192, 192, 192, 192, 192, 192, 192, 192, 192, 192, 224, 224,
   224, 224, 224, 224, 224, 224, 224, 224, 224, 224, 224,
};

#define MF_NSTAGES 8
#define MF_STAGE_STRIDE 16
#define MF_MAX_ST_LAYERS 4
#define MF_RING 5
#define MF_SKEW 3

#define MF_NHELP 3
#define MF_NT    4 /* 1 main HMX thread + 3 HVX helpers = all 4 Hexagon HVX units */
#define MF_QLEN  256

#define MF_W2 240
#define MF_H2 136
#define MF_W4 120
#define MF_H4 68
#define MF_W8 60
#define MF_H8 34
#define MF_W16 30
#define MF_H16 17

#define MF_OUT_H 135
#define MF_OUT_BYTES    (MF_W2 * MF_OUT_H * 12) /* FG v2.1: 388,800 B (12 B/cell) */
#define MF_OUT_BYTES_V3 (MF_W2 * MF_OUT_H * 16) /* FG v3:   518,400 B (16 B/cell, + int8 dRGB) */
#define MF_IN_BYTES     (MF_H2 * 4 * BLK)       /* 1,114,112 B */

struct mf_stage_info {
   size_t w_off, w_len;
   int w, h, n_layers;
   int cb_in[MF_MAX_ST_LAYERS];
   int cb_out[MF_MAX_ST_LAYERS];
};

struct mf_job {
   const uint8_t *in;
   const uint8_t *w;
   int w_len;
   struct mf_stage_info st[MF_NSTAGES];
   uint8_t *out;
   int out_len;
   int flags;
   uint64_t usecs;
   uint64_t phase[8];
   int err;
};

static struct {
   int init;
   int have_prev;
   int have_prev_outA;
   int cur_idx;
   uint8_t *f2[2];    /* 1 x 136 x 240 x 32 = 1,044,480 B */
   uint8_t *f4[2];    /* 2 x  68 x 120 x 32 =   522,240 B */
   uint8_t *f8[2];    /* 2 x  34 x  60 x 32 =   130,560 B */
   uint8_t *p8[2];    /* 1 x  34 x  60 x 32 =    65,280 B */
   uint8_t *rgb2[2];  /* 136 x 240 x 4      =   130,560 B */
   uint8_t *prev_outA;/* FG v3 temporal state: 1 x 34 x 60 x 32 = 65,280 B */
   uint8_t *blk_a;
   uint8_t *blk_b;
   int16_t *q0B;
   int16_t *q1B;
   int w_cached;
   size_t w_base;
   size_t w_total_vtcm;
   size_t st_vtcm_off[MF_NSTAGES];
   int w_len_sig;
   uint8_t w_head[128], w_tail[128];
} MF;

static __attribute__((noinline, section(".fsr"))) int
mf_alloc_ddr(void)
{
   if (MF.init)
      return 1;
   for (int i = 0; i < 2; i++) {
      MF.f2[i]   = memalign(128, (size_t)1 * MF_H2 * MF_W2 * 32);
      MF.f4[i]   = memalign(128, (size_t)2 * MF_H4 * MF_W4 * 32);
      MF.f8[i]   = memalign(128, (size_t)2 * MF_H8 * MF_W8 * 32);
      MF.p8[i]   = memalign(128, (size_t)1 * MF_H8 * MF_W8 * 32);
      MF.rgb2[i] = memalign(128, (size_t)MF_H2 * MF_W2 * 4);
      if (!MF.f2[i] || !MF.f4[i] || !MF.f8[i] || !MF.p8[i] || !MF.rgb2[i])
         return 0;
   }
   MF.prev_outA = memalign(128, (size_t)1 * MF_H8 * MF_W8 * 32);
   MF.blk_a = memalign(128, (size_t)3 * MF_H2 * MF_W2 * 32);
   MF.blk_b = memalign(128, (size_t)1 * MF_H2 * MF_W2 * 32);
   MF.q0B   = memalign(128, (size_t)MF_H4 * MF_W4 * 2 * sizeof(int16_t));
   MF.q1B   = memalign(128, (size_t)MF_H4 * MF_W4 * 2 * sizeof(int16_t));
   if (!MF.prev_outA || !MF.blk_a || !MF.blk_b || !MF.q0B || !MF.q1B)
      return 0;
   MF.init = 1;
   return 1;
}

static inline void
copy32(void * __restrict dst, const void * __restrict src)
{
   uint64_t *d = (uint64_t *)dst;
   const uint64_t *s = (const uint64_t *)src;
   d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
}

static inline int
mf_round_away8(int q)
{
   return q >= 0 ? (q + 4) >> 3 : -(((-q) + 4) >> 3);
}

static inline int
mf_round_away16(int q)
{
   return q >= 0 ? (q + 8) >> 4 : -(((-q) + 8) >> 4);
}

static inline int
mf_clamp_i(int v, int lo, int hi)
{
   return v < lo ? lo : v > hi ? hi : v;
}

/* 4x4 transpose of 32-byte chunks across 4 HVX vectors (4 instructions!) */
static inline void
mf_transpose4x4_32b(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d,
                    HVX_Vector *o0, HVX_Vector *o1, HVX_Vector *o2, HVX_Vector *o3)
{
   HVX_VectorPair p0 = Q6_W_vshuff_VVR(b, a, -32);
   HVX_VectorPair p1 = Q6_W_vshuff_VVR(d, c, -32);
   HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -64);
   HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -64);
   *o0 = Q6_V_lo_W(q0);
   *o1 = Q6_V_hi_W(q0);
   *o2 = Q6_V_lo_W(q1);
   *o3 = Q6_V_hi_W(q1);
}

static inline HVX_Vector
mf_load_4px_pad(const uint8_t *srow, int idx_vec, int nw)
{
   int p0 = idx_vec * 4;
   if (p0 + 4 <= nw)
      return *(const mf_hvx_uvec *)(srow + (size_t)p0 * 32);
   if (p0 >= nw)
      return Q6_V_vzero();
   uint8_t tmp[128] __attribute__((aligned(128)));
   *(HVX_Vector *)tmp = Q6_V_vzero();
   for (int j = 0; p0 + j < nw; j++)
      copy32(tmp + j * 32, srow + (size_t)(p0 + j) * 32);
   return *(const HVX_Vector *)tmp;
}

static inline void
mf_store_4px_pad(uint8_t *drow, int idx_vec, int nw, HVX_Vector v)
{
   int p0 = idx_vec * 4;
   if (p0 + 4 <= nw) {
      *(mf_hvx_uvec *)(drow + (size_t)p0 * 32) = v;
      return;
   }
   if (p0 >= nw)
      return;
   uint8_t tmp[128] __attribute__((aligned(128)));
   *(HVX_Vector *)tmp = v;
   for (int j = 0; p0 + j < nw; j++)
      copy32(drow + (size_t)(p0 + j) * 32, tmp + j * 32);
}

static void
mf_pack_row_to_ring(const uint8_t *src_blk, uint8_t *ring_row, int y, int W, int H, int G, int cbs)
{
   const size_t plane = (size_t)H * W * 32;
   for (int g = 0; g < G; g++) {
      const int x0 = g * 64;
      const int nw = W - x0 < 64 ? W - x0 : 64;
      for (int cb = 0; cb < cbs; cb++) {
         const uint8_t *srow = src_blk + (size_t)cb * plane + (size_t)(y * W + x0) * 32;
         HVX_Vector *blk = (HVX_Vector *)(ring_row + (size_t)((g * cbs + cb) * 3 + 1) * BLK);
         if (nw == 64) {
            const mf_hvx_uvec *sv = (const mf_hvx_uvec *)srow;
            for (int k = 0; k < 4; k++) {
               HVX_Vector t0, t1, t2, t3;
               mf_transpose4x4_32b(sv[k], sv[k + 4], sv[k + 8], sv[k + 12], &t0, &t1, &t2, &t3);
               blk[4 * k + 0] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t0));
               blk[4 * k + 1] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t1));
               blk[4 * k + 2] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t2));
               blk[4 * k + 3] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t3));
            }
         } else {
            for (int k = 0; k < 4; k++) {
               HVX_Vector a = mf_load_4px_pad(srow, k + 0, nw);
               HVX_Vector b = mf_load_4px_pad(srow, k + 4, nw);
               HVX_Vector c = mf_load_4px_pad(srow, k + 8, nw);
               HVX_Vector d = mf_load_4px_pad(srow, k + 12, nw);
               HVX_Vector t0, t1, t2, t3;
               mf_transpose4x4_32b(a, b, c, d, &t0, &t1, &t2, &t3);
               blk[4 * k + 0] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t0));
               blk[4 * k + 1] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t1));
               blk[4 * k + 2] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t2));
               blk[4 * k + 3] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(t3));
            }
         }
      }
   }
}

static void
mf_unpack_row_from_out(const uint8_t *out_row, uint8_t *dst_blk, int y, int W, int H, int G, int cbs)
{
   const size_t plane = (size_t)H * W * 32;
   for (int g = 0; g < G; g++) {
      const int x0 = g * 64;
      const int nw = W - x0 < 64 ? W - x0 : 64;
      for (int cb = 0; cb < cbs; cb++) {
         const HVX_Vector *blk = (const HVX_Vector *)(out_row + (size_t)(g * cbs + cb) * BLK);
         uint8_t *drow = dst_blk + (size_t)cb * plane + (size_t)(y * W + x0) * 32;
         if (nw == 64) {
            mf_hvx_uvec *dv = (mf_hvx_uvec *)drow;
            for (int k = 0; k < 4; k++) {
               HVX_Vector h0 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 0]));
               HVX_Vector h1 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 1]));
               HVX_Vector h2 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 2]));
               HVX_Vector h3 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 3]));
               HVX_Vector o0, o1, o2, o3;
               mf_transpose4x4_32b(h0, h1, h2, h3, &o0, &o1, &o2, &o3);
               dv[k + 0]  = o0;
               dv[k + 4]  = o1;
               dv[k + 8]  = o2;
               dv[k + 12] = o3;
            }
         } else {
            for (int k = 0; k < 4; k++) {
               HVX_Vector h0 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 0]));
               HVX_Vector h1 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 1]));
               HVX_Vector h2 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 2]));
               HVX_Vector h3 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[4 * k + 3]));
               HVX_Vector o0, o1, o2, o3;
               mf_transpose4x4_32b(h0, h1, h2, h3, &o0, &o1, &o2, &o3);
               mf_store_4px_pad(drow, k + 0,  nw, o0);
               mf_store_4px_pad(drow, k + 4,  nw, o1);
               mf_store_4px_pad(drow, k + 8,  nw, o2);
               mf_store_4px_pad(drow, k + 12, nw, o3);
            }
         }
      }
   }
}

/* Fused single-row RGB2 extraction from VTCM ring[0] (runs inside E1 helper -> 0 ms!) */
static void
mf_extract_rgb2_row_from_ring(const uint8_t *r0, uint8_t *rgb2, int y)
{
   uint8_t tmp[128] __attribute__((aligned(128)));
   uint8_t *drow = rgb2 + (size_t)y * MF_W2 * 4;
   for (int g = 0; g < 4; g++) {
      const HVX_Vector *blk = (const HVX_Vector *)(r0 + (size_t)(g * 3 + 1) * BLK);
      const int x0 = g * 64;
      const int nw = MF_W2 - x0 < 64 ? MF_W2 - x0 : 64;
      for (int v = 0; v < 16; v++) {
         *(HVX_Vector *)tmp = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[v]));
         for (int j = 0; j < 4; j++) {
            int p = v + 16 * j;
            if (p >= nw)
               break;
            const uint8_t *sp = tmp + j * 32;
            uint8_t *dp = drow + (size_t)(x0 + p) * 4;
            dp[0] = (uint8_t)((sp[0] + sp[1] + sp[2]  + sp[3]  + 2) >> 2);
            dp[1] = (uint8_t)((sp[4] + sp[5] + sp[6]  + sp[7]  + 2) >> 2);
            dp[2] = (uint8_t)((sp[8] + sp[9] + sp[10] + sp[11] + 2) >> 2);
            dp[3] = 0;
         }
      }
   }
}

/* Fused single-row Level C unpack + final 240x135 output pack (runs on helper while HMX runs!)
 * is_v3 = 0: 12 B/cell (FG v2.1: f0, f1, M/S/Q)
 * is_v3 = 1: 16 B/cell (FG v3:   f0, f1, M/S/Q, int8 dRGB) */
static void
mf_unpack_levC_to_out_row(const uint8_t *out_row, uint8_t *out_base, int y, int is_v3)
{
   if (y >= MF_OUT_H)
      return;
   const int16_t *q0r = MF.q0B + (size_t)(y >> 1) * MF_W4 * 2;
   const int16_t *q1r = MF.q1B + (size_t)(y >> 1) * MF_W4 * 2;
   const int stride = is_v3 ? 4 : 3;
   uint32_t *orow = (uint32_t *)out_base + (size_t)y * MF_W2 * stride;
   uint8_t tmp[128] __attribute__((aligned(128)));
   for (int g = 0; g < 4; g++) {
      const HVX_Vector *blk = (const HVX_Vector *)(out_row + (size_t)g * BLK);
      const int x0 = g * 64;
      const int nw = MF_W2 - x0 < 64 ? MF_W2 - x0 : 64;
      for (int v = 0; v < 16; v++) {
         *(HVX_Vector *)tmp = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(blk[v]));
         for (int j = 0; j < 4; j++) {
            int p = v + 16 * j;
            if (p >= nw)
               break;
            int x = x0 + p;
            int x4 = x >> 1;
            const uint8_t *oc = tmp + j * 32;
            int16_t f0x = (int16_t)(4 * q0r[2 * x4 + 0] + ((int)oc[0] - 128));
            int16_t f0y = (int16_t)(4 * q0r[2 * x4 + 1] + ((int)oc[1] - 128));
            int16_t f1x = (int16_t)(4 * q1r[2 * x4 + 0] + ((int)oc[2] - 128));
            int16_t f1y = (int16_t)(4 * q1r[2 * x4 + 1] + ((int)oc[3] - 128));
            uint32_t *cell = orow + stride * x;
            cell[0] = (uint32_t)(uint16_t)f0x | ((uint32_t)(uint16_t)f0y << 16);
            cell[1] = (uint32_t)(uint16_t)f1x | ((uint32_t)(uint16_t)f1y << 16);
            cell[2] = (uint32_t)mf_sig_lut[oc[4]] |
                      ((uint32_t)mf_sig_lut[oc[5]] << 8) |
                      ((uint32_t)mf_sig_lut[oc[6]] << 16);
            if (is_v3) {
               cell[3] = (uint32_t)(uint8_t)(int8_t)((int)oc[7] - 128) |
                         ((uint32_t)(uint8_t)(int8_t)((int)oc[8] - 128) << 8) |
                         ((uint32_t)(uint8_t)(int8_t)((int)oc[9] - 128) << 16);
            }
         }
      }
   }
}

/* ---- 4-Hardware-Thread HVX Pool (lock-free spinning, zero idle leaks) ---- */

enum {
   MFT_FN,
   MFT_PACK_SHIFT,
   MFT_SHIFT,
   MFT_UNPACK,
   MFT_UNPACK_OUT,
   MFT_UNPACK_OUT_V3,
   MFT_QUIT,
};

typedef void (*mf_par_fn)(int tid, void *arg);

struct mf_task {
   int kind;
   int slot; /* step & 3 for per-step race-free barriers across MF_NHELP threads */
   mf_par_fn fn;
   void *arg;
   int tid;
   /* Wavefront stage helper fields */
   const uint8_t *src;
   uint8_t *dst;
   uint8_t *rgb2_dst; /* non-NULL only for E1 fused rgb2 */
   int y, W, H, G, cbs, rem, is_hmx;
};

struct mf_pool {
   struct mf_task q[MF_QLEN];
   volatile unsigned head, tail, done;
   volatile unsigned sdone[4];
   unsigned swant[4];
   unsigned quits;
   int err;
};

struct mf_pool_arg {
   struct mf_pool *p;
   int id;
};

static void
mf_pool_worker(void *arg)
{
   struct mf_pool_arg *pa = arg;
   struct mf_pool *p = pa->p;
   int hvx_err = qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK;
   if (hvx_err)
      p->err = 1;
   for (;;) {
      unsigned h = __atomic_load_n(&p->head, __ATOMIC_RELAXED);
      if (h == __atomic_load_n(&p->tail, __ATOMIC_ACQUIRE)) {
         asm volatile("pause(#8)");
         continue;
      }
      if (!__atomic_compare_exchange_n(&p->head, &h, h + 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
         continue;
      struct mf_task t = p->q[h % MF_QLEN];
      if (t.kind == MFT_QUIT)
         break;
      if (!p->err) {
         if (t.kind == MFT_FN) {
            t.fn(t.tid, t.arg);
         } else if (t.kind == MFT_PACK_SHIFT) {
            if (t.is_hmx) {
               const size_t row_b = (size_t)t.G * t.cbs * BLK;
               const uint8_t *srow = t.src + (size_t)t.y * row_b;
               for (int g = 0; g < t.G; g++)
                  for (int cb = 0; cb < t.cbs; cb++)
                     copy_vec(t.dst + (size_t)((g * t.cbs + cb) * 3 + 1) * BLK,
                              srow + (size_t)(g * t.cbs + cb) * BLK, BLK);
               if (t.rem < 64)
                  mask_tail(t.dst, t.G, t.cbs, t.rem);
               if (t.rgb2_dst)
                  mf_extract_rgb2_row_from_ring(t.dst, t.rgb2_dst, t.y);
            } else {
               mf_pack_row_to_ring(t.src, t.dst, t.y, t.W, t.H, t.G, t.cbs);
            }
            fill_shifts(t.dst, t.G, t.cbs, 0, t.G);
         } else if (t.kind == MFT_SHIFT) {
            if (t.rem < 64)
               mask_tail(t.dst, t.G, t.cbs, t.rem);
            fill_shifts(t.dst, t.G, t.cbs, 0, t.G);
         } else if (t.kind == MFT_UNPACK) {
            mf_unpack_row_from_out(t.src, t.dst, t.y, t.W, t.H, t.G, t.cbs);
         } else if (t.kind == MFT_UNPACK_OUT) {
            mf_unpack_levC_to_out_row(t.src, t.dst, t.y, 0);
         } else if (t.kind == MFT_UNPACK_OUT_V3) {
            mf_unpack_levC_to_out_row(t.src, t.dst, t.y, 1);
         }
      }
      if (t.slot >= 0)
         __atomic_fetch_add(&p->sdone[t.slot & 3], 1, __ATOMIC_RELEASE);
      __atomic_fetch_add(&p->done, 1, __ATOMIC_RELEASE);
   }
   if (!hvx_err)
      qurt_hvx_unlock();
   qurt_thread_exit(0);
}

static inline void
mf_submit(struct mf_pool *p, struct mf_task t)
{
   t.slot = -1;
   unsigned tl = p->tail;
   p->q[tl % MF_QLEN] = t;
   __atomic_store_n(&p->tail, tl + 1, __ATOMIC_RELEASE);
}

static inline void
mf_submit_slot(struct mf_pool *p, int slot, struct mf_task t)
{
   int s = slot & 3;
   t.slot = s;
   p->swant[s]++;
   unsigned tl = p->tail;
   p->q[tl % MF_QLEN] = t;
   __atomic_store_n(&p->tail, tl + 1, __ATOMIC_RELEASE);
}

static inline void
mf_wait_slot(struct mf_pool *p, int slot)
{
   int s = slot & 3;
   unsigned want = p->swant[s];
   while (__atomic_load_n(&p->sdone[s], __ATOMIC_ACQUIRE) != want)
      asm volatile("pause(#4)");
}

static inline void
mf_wait_all(struct mf_pool *p)
{
   unsigned want = p->tail - p->quits;
   while (__atomic_load_n(&p->done, __ATOMIC_ACQUIRE) != want)
      asm volatile("pause(#4)");
}

/* Execute fn(tid, arg) across all MF_NT=4 threads (helpers run 1..3, main runs 0) */
static inline void
mf_parallel_4(struct mf_pool *p, mf_par_fn fn, void *arg)
{
   for (int t = 1; t < MF_NT; t++)
      mf_submit(p, (struct mf_task){ .kind = MFT_FN, .fn = fn, .arg = arg, .tid = t });
   fn(0, arg);
   mf_wait_all(p);
}

/* ---- 4-Thread Pure-HVX Kernels ---- */

struct mf_s2d_arg {
   const uint8_t *src;
   uint8_t *dst;
   int W_in, H_in, cbs_in;
};

static __attribute__((noinline, section(".fsr"))) void
mf_s2d_worker(int tid, void *varg)
{
   const struct mf_s2d_arg *a = varg;
   const int W_in = a->W_in, H_in = a->H_in, cbs_in = a->cbs_in;
   const int W_out = W_in >> 1, H_out = H_in >> 1;
   const int y0 = H_out * tid / MF_NT;
   const int y1 = H_out * (tid + 1) / MF_NT;
   const size_t in_plane = (size_t)H_in * W_in * 32;
   const size_t out_plane = (size_t)H_out * W_out * 32;
   const int W_vec = W_out & ~3;

   for (int cb = 0; cb < cbs_in; cb++) {
      const uint8_t *sp = a->src + (size_t)cb * in_plane;
      uint8_t *d0 = a->dst + (size_t)(4 * cb + 0) * out_plane;
      uint8_t *d1 = a->dst + (size_t)(4 * cb + 1) * out_plane;
      uint8_t *d2 = a->dst + (size_t)(4 * cb + 2) * out_plane;
      uint8_t *d3 = a->dst + (size_t)(4 * cb + 3) * out_plane;
      for (int y = y0; y < y1; y++) {
         const uint8_t *r0 = sp + (size_t)(2 * y) * W_in * 32;
         const uint8_t *r1 = r0 + (size_t)W_in * 32;
         size_t row_off = (size_t)y * W_out * 32;
         int x = 0;
         for (; x < W_vec; x += 4) {
            HVX_Vector r0a = *(const mf_hvx_uvec *)(r0 + (size_t)(2 * x) * 32);
            HVX_Vector r0b = *(const mf_hvx_uvec *)(r0 + (size_t)(2 * x + 4) * 32);
            HVX_Vector r1a = *(const mf_hvx_uvec *)(r1 + (size_t)(2 * x) * 32);
            HVX_Vector r1b = *(const mf_hvx_uvec *)(r1 + (size_t)(2 * x + 4) * 32);

            HVX_VectorPair p0 = Q6_W_vdeal_VVR(r0b, r0a, -32);
            HVX_VectorPair p1 = Q6_W_vdeal_VVR(r1b, r1a, -32);

            HVX_VectorPair s0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), -1);
            HVX_VectorPair s1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -1);

            HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(s1), Q6_V_lo_W(s0), -2);
            HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(s1), Q6_V_hi_W(s0), -2);

            HVX_Vector o0, o1, o2, o3;
            mf_transpose4x4_32b(Q6_V_lo_W(q0), Q6_V_hi_W(q0), Q6_V_lo_W(q1), Q6_V_hi_W(q1),
                                &o0, &o1, &o2, &o3);
            size_t po = row_off + (size_t)x * 32;
            *(mf_hvx_uvec *)(d0 + po) = o0;
            *(mf_hvx_uvec *)(d1 + po) = o1;
            *(mf_hvx_uvec *)(d2 + po) = o2;
            *(mf_hvx_uvec *)(d3 + po) = o3;
         }
         for (; x < W_out; x++) {
            const uint8_t *p00 = r0 + (size_t)(2 * x) * 32;
            const uint8_t *p01 = p00 + 32;
            const uint8_t *p10 = r1 + (size_t)(2 * x) * 32;
            const uint8_t *p11 = p10 + 32;
            size_t po = row_off + (size_t)x * 32;
            uint32_t *dw0 = (uint32_t *)(d0 + po);
            uint32_t *dw1 = (uint32_t *)(d1 + po);
            uint32_t *dw2 = (uint32_t *)(d2 + po);
            uint32_t *dw3 = (uint32_t *)(d3 + po);
            for (int c = 0; c < 8; c++) {
               dw0[c] = (uint32_t)p00[c]      | ((uint32_t)p01[c]      << 8) | ((uint32_t)p10[c]      << 16) | ((uint32_t)p11[c]      << 24);
               dw1[c] = (uint32_t)p00[c + 8]  | ((uint32_t)p01[c + 8]  << 8) | ((uint32_t)p10[c + 8]  << 16) | ((uint32_t)p11[c + 8]  << 24);
               dw2[c] = (uint32_t)p00[c + 16] | ((uint32_t)p01[c + 16] << 8) | ((uint32_t)p10[c + 16] << 16) | ((uint32_t)p11[c + 16] << 24);
               dw3[c] = (uint32_t)p00[c + 24] | ((uint32_t)p01[c + 24] << 8) | ((uint32_t)p10[c + 24] << 16) | ((uint32_t)p11[c + 24] << 24);
            }
         }
      }
   }
}

static inline void
mf_s2d_mt(struct mf_pool *p, const uint8_t *src, uint8_t *dst, int W_in, int H_in, int cbs_in)
{
   struct mf_s2d_arg arg = { src, dst, W_in, H_in, cbs_in };
   mf_parallel_4(p, mf_s2d_worker, &arg);
}

static inline uint8_t
mf_sad_px1(const uint8_t *a, const uint8_t *b)
{
   const int64_t *p0 = (const int64_t *)a;
   const int64_t *p1 = (const int64_t *)b;
   const int64_t ones = 0x0101010101010101LL;
   uint64_t acc = (uint64_t)Q6_P_vrmpybu_PP(Q6_P_vabsdiffub_PP(p0[0], p1[0]), ones) +
                  (uint64_t)Q6_P_vrmpybu_PP(Q6_P_vabsdiffub_PP(p0[1], p1[1]), ones) +
                  (uint64_t)Q6_P_vrmpybu_PP(Q6_P_vabsdiffub_PP(p0[2], p1[2]), ones) +
                  (uint64_t)Q6_P_vrmpybu_PP(Q6_P_vabsdiffub_PP(p0[3], p1[3]), ones);
   uint32_t sad = ((uint32_t)acc + (uint32_t)(acc >> 32)) >> 5;
   return (uint8_t)(sad >= 255 ? 0 : (255 - sad));
}

/* Pure-register 4-pixel HVX SAD sim */
static inline HVX_Vector
mf_sad4_vec(HVX_Vector va, HVX_Vector vb, HVX_Vector v255, HVX_Vector v_lane0)
{
   HVX_Vector vd = Q6_Vub_vabsdiff_VubVub(va, vb);
   HVX_Vector vw = Q6_Vw_vrmpy_VubRb(vd, 0x01010101);
   vw = Q6_Vw_vadd_VwVw(vw, Q6_V_vror_VR(vw, 4));
   vw = Q6_Vw_vadd_VwVw(vw, Q6_V_vror_VR(vw, 8));
   vw = Q6_Vw_vadd_VwVw(vw, Q6_V_vror_VR(vw, 16));
   HVX_Vector vsad = Q6_Vuw_vlsr_VuwR(vw, 5);
   return Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, vsad), v_lane0);
}

/* Interleaved 3- and 5-way SAD batches hide the vector reduction latency. */
static inline __attribute__((always_inline)) void
mf_sad4_batch3(HVX_Vector a0, HVX_Vector b0,
               HVX_Vector a1, HVX_Vector b1,
               HVX_Vector a2, HVX_Vector b2,
               HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2,
               HVX_Vector v255, HVX_Vector v_lane0)
{
   HVX_Vector w0 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a0, b0), 0x01010101);
   HVX_Vector w1 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a1, b1), 0x01010101);
   HVX_Vector w2 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a2, b2), 0x01010101);
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 4));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 4));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 4));
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 8));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 8));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 8));
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 16));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 16));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 16));
   w0 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w0, 5)), v_lane0);
   w1 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w1, 5)), v_lane0);
   w2 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w2, 5)), v_lane0);
   *r0 = w0; *r1 = w1; *r2 = w2;
}

static inline __attribute__((always_inline)) void
mf_sad4_batch5(HVX_Vector a0, HVX_Vector b0,
               HVX_Vector a1, HVX_Vector b1,
               HVX_Vector a2, HVX_Vector b2,
               HVX_Vector a3, HVX_Vector b3,
               HVX_Vector a4, HVX_Vector b4,
               HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2,
               HVX_Vector *r3, HVX_Vector *r4,
               HVX_Vector v255, HVX_Vector v_lane0)
{
   HVX_Vector w0 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a0, b0), 0x01010101);
   HVX_Vector w1 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a1, b1), 0x01010101);
   HVX_Vector w2 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a2, b2), 0x01010101);
   HVX_Vector w3 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a3, b3), 0x01010101);
   HVX_Vector w4 = Q6_Vw_vrmpy_VubRb(Q6_Vub_vabsdiff_VubVub(a4, b4), 0x01010101);
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 4));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 4));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 4));
   w3 = Q6_Vw_vadd_VwVw(w3, Q6_V_vror_VR(w3, 4));
   w4 = Q6_Vw_vadd_VwVw(w4, Q6_V_vror_VR(w4, 4));
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 8));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 8));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 8));
   w3 = Q6_Vw_vadd_VwVw(w3, Q6_V_vror_VR(w3, 8));
   w4 = Q6_Vw_vadd_VwVw(w4, Q6_V_vror_VR(w4, 8));
   w0 = Q6_Vw_vadd_VwVw(w0, Q6_V_vror_VR(w0, 16));
   w1 = Q6_Vw_vadd_VwVw(w1, Q6_V_vror_VR(w1, 16));
   w2 = Q6_Vw_vadd_VwVw(w2, Q6_V_vror_VR(w2, 16));
   w3 = Q6_Vw_vadd_VwVw(w3, Q6_V_vror_VR(w3, 16));
   w4 = Q6_Vw_vadd_VwVw(w4, Q6_V_vror_VR(w4, 16));
   w0 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w0, 5)), v_lane0);
   w1 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w1, 5)), v_lane0);
   w2 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w2, 5)), v_lane0);
   w3 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w3, 5)), v_lane0);
   w4 = Q6_V_vand_VV(Q6_Vub_vsub_VubVub_sat(v255, Q6_Vuw_vlsr_VuwR(w4, 5)), v_lane0);
   *r0 = w0; *r1 = w1; *r2 = w2; *r3 = w3; *r4 = w4;
}

/* Zero-branch interior 4-pixel HVX SAD sim */
static inline HVX_Vector
mf_sad4_fast(const uint8_t *pa_ptr, const uint8_t *pb_ptr, HVX_Vector v255, HVX_Vector v_lane0)
{
   HVX_Vector va = *(const mf_hvx_uvec *)pa_ptr;
   HVX_Vector vb = *(const mf_hvx_uvec *)pb_ptr;
   return mf_sad4_vec(va, vb, v255, v_lane0);
}

static inline void
mf_dcfetch(const void *p)
{
   __asm__ volatile("dcfetch(%0)" :: "r"(p));
}

static inline HVX_Vector
mf_sad4_border(const uint8_t *ra, const uint8_t *rb, int x, int dx, int W,
               HVX_Vector v255, HVX_Vector v_lane0)
{
   int adx = dx >= 0 ? dx : -dx;
   if (x >= adx && x + 3 + adx < W)
      return mf_sad4_fast(ra + (size_t)(x - dx) * 32, rb + (size_t)(x + dx) * 32, v255, v_lane0);
   uint8_t b[128] __attribute__((aligned(128)));
   *(HVX_Vector *)b = Q6_V_vzero();
   for (int j = 0; j < 4; j++) {
      int xx = x + j;
      if (xx >= adx && xx + adx < W)
         b[j * 32] = mf_sad_px1(ra + (size_t)(xx - dx) * 32, rb + (size_t)(xx + dx) * 32);
   }
   return *(const HVX_Vector *)b;
}

struct mf_cv_sum_arg {
   const uint8_t *pa, *pb;
   uint8_t *dst_blk;
   int W, H, rx, ry, pad_to;
};

static __attribute__((noinline, section(".fsr"))) void
mf_cv13_row(const uint8_t * __restrict pa, const uint8_t * __restrict pb,
            uint8_t * __restrict dst_blk, int y, int W, int H,
            const uint8_t *ax_lut, const uint8_t *ay_lut)
{
   const HVX_Vector v_lane0 = *(const HVX_Vector *)mf_lane0_mask;
   const HVX_Vector v255    = Q6_V_vsplat_R(0xFFFFFFFF);
   const HVX_Vector vzero   = Q6_V_vzero();
   const size_t plane = (size_t)H * W * 32;
   const int x_in_lo = 8;
   const int x_in_hi = (W - 6) & ~3;
   const uint8_t *ra_arr[7], *rb_arr[7];
   for (int di = 0; di < 7; di++) {
      int dy = di - 3;
      ra_arr[di] = pa + (size_t)(y - dy) * W * 32;
      rb_arr[di] = pb + (size_t)(y + dy) * W * 32;
   }
   uint8_t b_max[128] __attribute__((aligned(128)));
   uint8_t b_bk[128]  __attribute__((aligned(128)));
   uint8_t b_sum[128] __attribute__((aligned(128)));
   for (int x = 0; x < W; x += 4) {
      const int is_interior = (x >= x_in_lo && x + 4 <= x_in_hi);
      HVX_Vector v_max = vzero, v_bk = vzero, v_sum = vzero;
      int k = 0;
      size_t off = (size_t)(y * W + x) * 32;
#define MF_CVA_ACC(VC, VOUT) do { \
            HVX_Vector _vv = (VC); \
            int _c = k & 31; \
            (VOUT) = Q6_V_vor_VV((VOUT), _c ? Q6_V_vror_VR(_vv, 128 - _c) : _vv); \
            HVX_VectorPred _qgt = Q6_Q_vcmp_gt_VubVub(_vv, v_max); \
            v_max = Q6_Vub_vmax_VubVub(v_max, _vv); \
            v_bk = Q6_V_vmux_QVV(_qgt, Q6_V_vsplat_R(k * 0x01010101), v_bk); \
            v_sum = Q6_Vh_vadd_VhVh(v_sum, _vv); \
         } while (0)
#define MF_CVA_SEG_INT(RA, RB, DLO, DHI, VOUT) do { \
            const uint8_t *_rap = (RA) + (size_t)(x - (DLO)) * 32; \
            const uint8_t *_rbp = (RB) + (size_t)(x + (DLO)) * 32; \
            for (int _dx = (DLO); _dx <= (DHI); _dx++, k++, _rap -= 32, _rbp += 32) { \
               HVX_Vector _vc = mf_sad4_fast(_rap, _rbp, v255, v_lane0); \
               MF_CVA_ACC(_vc, VOUT); \
            } \
         } while (0)
#define MF_CVA_SEG_BOR(RA, RB, DLO, DHI, VOUT) do { \
            for (int _dx = (DLO); _dx <= (DHI); _dx++, k++) { \
               HVX_Vector _vc = mf_sad4_border((RA), (RB), x, _dx, W, v255, v_lane0); \
               MF_CVA_ACC(_vc, VOUT); \
            } \
         } while (0)
#define MF_CVA_PLANE0(VOUT) do { \
            if (is_interior) { \
               MF_CVA_SEG_INT(ra_arr[0], rb_arr[0], -6, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[1], rb_arr[1], -6, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[2], rb_arr[2], -6, -1, VOUT); \
            } else { \
               MF_CVA_SEG_BOR(ra_arr[0], rb_arr[0], -6, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[1], rb_arr[1], -6, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[2], rb_arr[2], -6, -1, VOUT); \
            } \
         } while (0)
#define MF_CVA_PLANE1(VOUT) do { \
            if (is_interior) { \
               MF_CVA_SEG_INT(ra_arr[2], rb_arr[2], 0, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[3], rb_arr[3], -6, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[4], rb_arr[4], -6, 5, VOUT); \
            } else { \
               MF_CVA_SEG_BOR(ra_arr[2], rb_arr[2], 0, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[3], rb_arr[3], -6, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[4], rb_arr[4], -6, 5, VOUT); \
            } \
         } while (0)
#define MF_CVA_PLANE2(VOUT) do { \
            if (is_interior) { \
               MF_CVA_SEG_INT(ra_arr[4], rb_arr[4], 6, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[5], rb_arr[5], -6, 6, VOUT); \
               MF_CVA_SEG_INT(ra_arr[6], rb_arr[6], -6, 6, VOUT); \
            } else { \
               MF_CVA_SEG_BOR(ra_arr[4], rb_arr[4], 6, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[5], rb_arr[5], -6, 6, VOUT); \
               MF_CVA_SEG_BOR(ra_arr[6], rb_arr[6], -6, 6, VOUT); \
            } \
         } while (0)
      {
         HVX_Vector v0 = vzero;
         MF_CVA_PLANE0(v0);
         *(HVX_Vector *)(dst_blk + off) = v0;
      }
      {
         HVX_Vector v1 = vzero;
         MF_CVA_PLANE1(v1);
         *(HVX_Vector *)(dst_blk + plane + off) = v1;
      }
      {
         HVX_Vector v2 = vzero;
         MF_CVA_PLANE2(v2);
         *(HVX_Vector *)(dst_blk + 2 * plane + off) = v2;
      }
#undef MF_CVA_PLANE2
#undef MF_CVA_PLANE1
#undef MF_CVA_PLANE0
#undef MF_CVA_SEG_BOR
#undef MF_CVA_SEG_INT
#undef MF_CVA_ACC
      *(HVX_Vector *)b_max = v_max;
      *(HVX_Vector *)b_bk  = v_bk;
      *(HVX_Vector *)b_sum = v_sum;
      uint8_t *sbase = dst_blk + 2 * plane + off + 27;
      for (int j = 0; j < 4; j++) {
         uint8_t *sp = sbase + (size_t)j * 32;
         int bk = b_bk[j * 32];
         int ms = b_max[j * 32];
         int sm = (int)(*(const uint16_t *)(b_sum + j * 32));
         sp[0] = ax_lut[bk];
         sp[1] = ay_lut[bk];
         sp[2] = (uint8_t)ms;
         int m = ms - sm / 91;
         sp[3] = (uint8_t)(m < 0 ? 0 : m > 255 ? 255 : m);
      }
   }
}

static void
mf_sad_cv_summary_worker(int tid, void *varg)
{
   const struct mf_cv_sum_arg *a = varg;
   const uint8_t * __restrict pa = a->pa;
   const uint8_t * __restrict pb = a->pb;
   uint8_t * __restrict dst_blk = a->dst_blk;
   const int W = a->W, H = a->H, rx = a->rx, ry = a->ry, pad_to = a->pad_to;
   const int wx = 2 * rx + 1, wy = 2 * ry + 1;
   const int K = wx * wy;
   const int ncb = (pad_to + 31) >> 5;
   const size_t plane = (size_t)H * W * 32;
   const uint8_t *ax_lut = (rx == 2) ? mf_cv5_ax : mf_cv13_ax;
   const uint8_t *ay_lut = (rx == 2) ? mf_cv5_ay : mf_cv13_ay;
   const int y0 = H * tid / MF_NT;
   const int y1 = H * (tid + 1) / MF_NT;
   const int x_in_lo = (rx + 3) & ~3;
   const int x_in_hi = (W - rx) & ~3;

   const HVX_Vector v_lane0 = *(const HVX_Vector *)mf_lane0_mask;
   const HVX_Vector v255    = Q6_V_vsplat_R(0xFFFFFFFF);
   const HVX_Vector vzero   = Q6_V_vzero();

   uint8_t b_max[128] __attribute__((aligned(128)));
   uint8_t b_bk[128]  __attribute__((aligned(128)));
   uint8_t b_sum[128] __attribute__((aligned(128)));
   const uint8_t *ra_arr[7], *rb_arr[7];

   for (int y = y0; y < y1; y++) {
      int all_rows = 1;
      for (int di = 0; di < wy; di++) {
         int dy = di - ry;
         int ya = y - dy, yb = y + dy;
         if (ya >= 0 && ya < H && yb >= 0 && yb < H) {
            ra_arr[di] = pa + (size_t)ya * W * 32;
            rb_arr[di] = pb + (size_t)yb * W * 32;
         } else {
            ra_arr[di] = NULL;
            rb_arr[di] = NULL;
            all_rows = 0;
         }
      }

      if (rx == 6 && pad_to == 96 && all_rows) {
         mf_cv13_row(pa, pb, dst_blk, y, W, H, ax_lut, ay_lut);
         continue;
      }

      if (rx == 2 && pad_to == 32 && all_rows) {
         const uint8_t *ra0 = ra_arr[0], *rb0 = rb_arr[0];
         const uint8_t *ra1 = ra_arr[1], *rb1 = rb_arr[1];
         const uint8_t *ra2 = ra_arr[2], *rb2 = rb_arr[2];
         const uint8_t *ra3 = ra_arr[3], *rb3 = rb_arr[3];
         const uint8_t *ra4 = ra_arr[4], *rb4 = rb_arr[4];
         for (int x = 0; x < W; x += 4) {
            const int is_interior = (x >= x_in_lo && x + 4 <= x_in_hi);
            HVX_Vector v_out0 = vzero;
            HVX_Vector v_max = vzero;
            HVX_Vector v_bk  = vzero;
            HVX_Vector v_sum = vzero;
#define MF_CV5_ACC(vc, kidx) do { \
               v_out0 = Q6_V_vor_VV(v_out0, (kidx) ? Q6_V_vror_VR((vc), 128 - (kidx)) : (vc)); \
               HVX_VectorPred qgt = Q6_Q_vcmp_gt_VubVub((vc), v_max); \
               v_max = Q6_Vub_vmax_VubVub(v_max, (vc)); \
               v_bk = Q6_V_vmux_QVV(qgt, Q6_V_vsplat_R((kidx) * 0x01010101), v_bk); \
               v_sum = Q6_Vh_vadd_VhVh(v_sum, (vc)); \
            } while (0)
            if (is_interior) {
               const size_t xoff = (size_t)x * 32;
#define MF_CV5_ROW(RA, RB, K0) do { \
                  const HVX_Vector _va_p = *(const HVX_Vector *)((RA) + xoff - 128); \
                  const HVX_Vector _va_c = *(const HVX_Vector *)((RA) + xoff); \
                  const HVX_Vector _va_n = *(const HVX_Vector *)((RA) + xoff + 128); \
                  const HVX_Vector _vb_p = *(const HVX_Vector *)((RB) + xoff - 128); \
                  const HVX_Vector _vb_c = *(const HVX_Vector *)((RB) + xoff); \
                  const HVX_Vector _vb_n = *(const HVX_Vector *)((RB) + xoff + 128); \
                  HVX_Vector _c0, _c1, _c2, _c3, _c4; \
                  mf_sad4_batch5( \
                     Q6_V_valign_VVR(_va_n, _va_c, 64), Q6_V_valign_VVR(_vb_c, _vb_p, 64), \
                     Q6_V_valign_VVR(_va_n, _va_c, 32), Q6_V_valign_VVR(_vb_c, _vb_p, 96), \
                     _va_c, _vb_c, \
                     Q6_V_valign_VVR(_va_c, _va_p, 96), Q6_V_valign_VVR(_vb_n, _vb_c, 32), \
                     Q6_V_valign_VVR(_va_c, _va_p, 64), Q6_V_valign_VVR(_vb_n, _vb_c, 64), \
                     &_c0, &_c1, &_c2, &_c3, &_c4, v255, v_lane0); \
                  MF_CV5_ACC(_c0, (K0) + 0); \
                  MF_CV5_ACC(_c1, (K0) + 1); \
                  MF_CV5_ACC(_c2, (K0) + 2); \
                  MF_CV5_ACC(_c3, (K0) + 3); \
                  MF_CV5_ACC(_c4, (K0) + 4); \
               } while (0)
               MF_CV5_ROW(ra0, rb0, 0);
               MF_CV5_ROW(ra1, rb1, 5);
               MF_CV5_ROW(ra2, rb2, 10);
               MF_CV5_ROW(ra3, rb3, 15);
               MF_CV5_ROW(ra4, rb4, 20);
#undef MF_CV5_ROW
            } else {
               int k = 0;
               for (int di = 0; di < 5; di++) {
                  const uint8_t *ra = ra_arr[di], *rb = rb_arr[di];
                  for (int dx = -2; dx <= 2; dx++, k++) {
                     HVX_Vector vc = mf_sad4_border(ra, rb, x, dx, W, v255, v_lane0);
                     MF_CV5_ACC(vc, k);
                  }
               }
            }
#undef MF_CV5_ACC
            size_t off = (size_t)(y * W + x) * 32;
            *(HVX_Vector *)(dst_blk + off) = v_out0;
            *(HVX_Vector *)b_max = v_max;
            *(HVX_Vector *)b_bk  = v_bk;
            *(HVX_Vector *)b_sum = v_sum;
            uint8_t *sbase = dst_blk + off + 25;
            for (int j = 0; j < 4; j++) {
               uint8_t *sp = sbase + (size_t)j * 32;
               int bk = b_bk[j * 32];
               int ms = b_max[j * 32];
               int sm = (int)(*(const uint16_t *)(b_sum + j * 32));
               sp[0] = ax_lut[bk];
               sp[1] = ay_lut[bk];
               sp[2] = (uint8_t)ms;
               int m = ms - sm / 25;
               sp[3] = (uint8_t)(m < 0 ? 0 : m > 255 ? 255 : m);
            }
         }
         continue;
      }


      for (int x = 0; x < W; x += 4) {
         const int is_interior = (x >= x_in_lo && x + 4 <= x_in_hi);
         HVX_Vector v_out[3] = { vzero, vzero, vzero };
         HVX_Vector v_max = vzero;
         HVX_Vector v_bk  = vzero;
         HVX_Vector v_sum = vzero;
         int k = 0;
         for (int di = 0; di < wy; di++) {
            const uint8_t *ra = ra_arr[di];
            if (!ra) {
               k += wx;
               continue;
            }
            const uint8_t *rb = rb_arr[di];
            if (is_interior) {
               const uint8_t *rap = ra + (size_t)(x + rx) * 32;
               const uint8_t *rbp = rb + (size_t)(x - rx) * 32;
               for (int dx = -rx; dx <= rx; dx++, k++, rap -= 32, rbp += 32) {
                  HVX_Vector vc = mf_sad4_fast(rap, rbp, v255, v_lane0);
                  int cb = k >> 5;
                  int c  = k & 31;
                  v_out[cb] = Q6_V_vor_VV(v_out[cb], c ? Q6_V_vror_VR(vc, 128 - c) : vc);
                  HVX_VectorPred qgt = Q6_Q_vcmp_gt_VubVub(vc, v_max);
                  v_max = Q6_Vub_vmax_VubVub(v_max, vc);
                  v_bk  = Q6_V_vmux_QVV(qgt, Q6_V_vsplat_R(k * 0x01010101), v_bk);
                  v_sum = Q6_Vh_vadd_VhVh(v_sum, vc);
               }
            } else {
               for (int dx = -rx; dx <= rx; dx++, k++) {
                  HVX_Vector vc = mf_sad4_border(ra, rb, x, dx, W, v255, v_lane0);
                  int cb = k >> 5;
                  int c  = k & 31;
                  v_out[cb] = Q6_V_vor_VV(v_out[cb], c ? Q6_V_vror_VR(vc, 128 - c) : vc);
                  HVX_VectorPred qgt = Q6_Q_vcmp_gt_VubVub(vc, v_max);
                  v_max = Q6_Vub_vmax_VubVub(v_max, vc);
                  v_bk  = Q6_V_vmux_QVV(qgt, Q6_V_vsplat_R(k * 0x01010101), v_bk);
                  v_sum = Q6_Vh_vadd_VhVh(v_sum, vc);
               }
            }
         }
         size_t off = (size_t)(y * W + x) * 32;
         for (int cb = 0; cb < ncb; cb++)
            *(HVX_Vector *)(dst_blk + (size_t)cb * plane + off) = v_out[cb];

         *(HVX_Vector *)b_max = v_max;
         *(HVX_Vector *)b_bk  = v_bk;
         *(HVX_Vector *)b_sum = v_sum;
         int s_cb = K >> 5, s_c = K & 31;
         uint8_t *sbase = dst_blk + (size_t)s_cb * plane + off + s_c;
         for (int j = 0; j < 4; j++) {
            uint8_t *sp = sbase + (size_t)j * 32;
            int bk = b_bk[j * 32];
            int ms = b_max[j * 32];
            int sm = (int)(*(const uint16_t *)(b_sum + j * 32));
            sp[0] = ax_lut[bk];
            sp[1] = ay_lut[bk];
            sp[2] = (uint8_t)ms;
            int m = ms - (rx == 2 ? sm / 25 : sm / 91);
            sp[3] = (uint8_t)(m < 0 ? 0 : m > 255 ? 255 : m);
         }
      }
   }
}

/* 4-Thread 2x2-hoisted Integer Warp A->B */
struct mf_warpB_arg {
   const uint8_t *oa_f, *oa_c;
   const uint8_t *f4a_0, *f4a_1, *f4b_0, *f4b_1;
   uint8_t *wa4_0, *wa4_1, *wb4_0, *wb4_1, *inB_5;
};

static void
mf_warpB_worker(int tid, void *varg)
{
   const struct mf_warpB_arg *a = varg;
   const uint8_t * __restrict oa_f = a->oa_f;
   const uint8_t * __restrict oa_c = a->oa_c;
   const uint8_t * __restrict f4a_0 = a->f4a_0;
   const uint8_t * __restrict f4a_1 = a->f4a_1;
   const uint8_t * __restrict f4b_0 = a->f4b_0;
   const uint8_t * __restrict f4b_1 = a->f4b_1;
   uint8_t * __restrict wa4_0 = a->wa4_0;
   uint8_t * __restrict wa4_1 = a->wa4_1;
   uint8_t * __restrict wb4_0 = a->wb4_0;
   uint8_t * __restrict wb4_1 = a->wb4_1;
   uint8_t * __restrict inB_5 = a->inB_5;
   const int y8_0 = MF_H8 * tid / MF_NT;
   const int y8_1 = MF_H8 * (tid + 1) / MF_NT;

   for (int y8 = y8_0; y8 < y8_1; y8++) {
      const uint8_t *oaf_r = oa_f + (size_t)y8 * MF_W8 * 32;
      const uint8_t *oac_r = oa_c + (size_t)y8 * MF_W8 * 32;
      for (int x8 = 0; x8 < MF_W8; x8++) {
         const uint32_t oa4 = *(const uint32_t *)(oaf_r + (size_t)x8 * 32);
         int q0x = (int)(oa4 & 0xFF) - 128, q0y = (int)((oa4 >> 8) & 0xFF) - 128;
         int q1x = (int)((oa4 >> 16) & 0xFF) - 128, q1y = (int)(oa4 >> 24) - 128;
         int s0x = mf_round_away8(q0x), s0y = mf_round_away8(q0y);
         int s1x = mf_round_away8(q1x), s1y = mf_round_away8(q1y);
         const uint64_t *cs = (const uint64_t *)(oac_r + (size_t)x8 * 32);
         const uint64_t w0 = cs[0], w1 = cs[1], w2 = cs[2];
         const uint32_t res4 =
            (uint32_t)mf_clamp_i(128 + 24 * (q0x - 8 * s0x), 0, 255) |
            ((uint32_t)mf_clamp_i(128 + 24 * (q0y - 8 * s0y), 0, 255) << 8) |
            ((uint32_t)mf_clamp_i(128 + 24 * (q1x - 8 * s1x), 0, 255) << 16) |
            ((uint32_t)mf_clamp_i(128 + 24 * (q1y - 8 * s1y), 0, 255) << 24);
         const uint64_t w3 = (cs[3] & 0xFFFFFFFFULL) | ((uint64_t)res4 << 32);
         int ays[2], bys[2], axs[2], bxs[2];
         for (int dy = 0; dy < 2; dy++) {
            int y = 2 * y8 + dy;
            ays[dy] = mf_clamp_i(y + s0y, 0, MF_H4 - 1);
            bys[dy] = mf_clamp_i(y + s1y, 0, MF_H4 - 1);
         }
         for (int dx = 0; dx < 2; dx++) {
            int x = 2 * x8 + dx;
            axs[dx] = mf_clamp_i(x + s0x, 0, MF_W4 - 1);
            bxs[dx] = mf_clamp_i(x + s1x, 0, MF_W4 - 1);
         }
         for (int dy = 0; dy < 2; dy++) {
            int y = 2 * y8 + dy;
            int ay = ays[dy], by = bys[dy];
            for (int dx = 0; dx < 2; dx++) {
               int x = 2 * x8 + dx;
               size_t di = (size_t)(y * MF_W4 + x) * 32;
               size_t sa = (size_t)(ay * MF_W4 + axs[dx]) * 32;
               size_t sb = (size_t)(by * MF_W4 + bxs[dx]) * 32;
               copy32(wa4_0 + di, f4a_0 + sa);
               copy32(wa4_1 + di, f4a_1 + sa);
               copy32(wb4_0 + di, f4b_0 + sb);
               copy32(wb4_1 + di, f4b_1 + sb);
               uint64_t *dw = (uint64_t *)(inB_5 + di);
               dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
            }
         }
      }
   }
}

/* 4-Thread 2x2-hoisted Integer Warp B->C */
struct mf_warpC_arg {
   const uint8_t *ctxB;
   const uint8_t *f2a, *f2b;
   const uint8_t *rgb2a, *rgb2b;
   uint8_t *wa2, *wb2, *inC_2;
};

static void
mf_warpC_worker(int tid, void *varg)
{
   const struct mf_warpC_arg *a = varg;
   const uint8_t * __restrict ctxB = a->ctxB;
   const uint8_t * __restrict f2a = a->f2a;
   const uint8_t * __restrict f2b = a->f2b;
   const uint8_t * __restrict rgb2a = a->rgb2a;
   const uint8_t * __restrict rgb2b = a->rgb2b;
   uint8_t * __restrict wa2 = a->wa2;
   uint8_t * __restrict wb2 = a->wb2;
   uint8_t * __restrict inC_2 = a->inC_2;
   const int16_t * __restrict q0b = MF.q0B;
   const int16_t * __restrict q1b = MF.q1B;
   const int y4_0 = MF_H4 * tid / MF_NT;
   const int y4_1 = MF_H4 * (tid + 1) / MF_NT;

   for (int y4 = y4_0; y4 < y4_1; y4++) {
      const int16_t *q0r = q0b + (size_t)y4 * MF_W4 * 2;
      const int16_t *q1r = q1b + (size_t)y4 * MF_W4 * 2;
      const uint8_t *cbr = ctxB + (size_t)y4 * MF_W4 * 32;
      int rq0x[3], rq0y[3], rq1x[3], rq1y[3];
      int rs0x[3], rs0y[3], rs1x[3], rs1y[3];
#define MF_WC_DECODE(IDX, XX) do { \
         uint32_t _w0 = *(const uint32_t *)(q0r + 2 * (XX)); \
         uint32_t _w1 = *(const uint32_t *)(q1r + 2 * (XX)); \
         int _a0 = (int)(int16_t)(_w0 & 0xFFFF); \
         int _a1 = (int)(int16_t)(_w0 >> 16); \
         int _b0 = (int)(int16_t)(_w1 & 0xFFFF); \
         int _b1 = (int)(int16_t)(_w1 >> 16); \
         rq0x[IDX] = _a0; rq0y[IDX] = _a1; \
         rq1x[IDX] = _b0; rq1y[IDX] = _b1; \
         rs0x[IDX] = mf_round_away16(_a0); rs0y[IDX] = mf_round_away16(_a1); \
         rs1x[IDX] = mf_round_away16(_b0); rs1y[IDX] = mf_round_away16(_b1); \
      } while (0)
      MF_WC_DECODE(0, 0);
      MF_WC_DECODE(1, 1);
      int ci = 0;
      for (int x4 = 0; x4 < MF_W4; x4++) {
         int q0x = rq0x[ci], q0y = rq0y[ci];
         int q1x = rq1x[ci], q1y = rq1y[ci];
         int s0x = rs0x[ci], s0y = rs0y[ci];
         int s1x = rs1x[ci], s1y = rs1y[ci];
         const uint64_t *cs = (const uint64_t *)(cbr + (size_t)x4 * 32);
         const uint64_t cs0 = cs[0], cs1 = cs[1];
         const uint64_t ctx_w1 = (cs0 & 0x00FFFFFFFFFFFFFFULL) << 8;
         const uint64_t ctx_w2 = (cs0 >> 56) |
                                 ((cs1 & 0x00FFFFFFFFFFFFFFULL) << 8);
         const uint32_t qres =
            (uint32_t)mf_clamp_i(128 + 12 * (q0x - 16 * s0x), 0, 255) |
            ((uint32_t)mf_clamp_i(128 + 12 * (q0y - 16 * s0y), 0, 255) << 8) |
            ((uint32_t)mf_clamp_i(128 + 12 * (q1x - 16 * s1x), 0, 255) << 16) |
            ((uint32_t)mf_clamp_i(128 + 12 * (q1y - 16 * s1y), 0, 255) << 24);
         const uint64_t qword = (uint64_t)qres;
         int ni = ci >= 1 ? ci - 1 : 2;
         if (x4 + 2 < MF_W4) {
            MF_WC_DECODE(ni, x4 + 2);
            int pay = mf_clamp_i(2 * y4 + rs0y[ni], 0, MF_H2 - 1);
            int pby = mf_clamp_i(2 * y4 + rs1y[ni], 0, MF_H2 - 1);
            int pax = mf_clamp_i(2 * (x4 + 2) + rs0x[ni], 0, MF_W2 - 1);
            int pbx = mf_clamp_i(2 * (x4 + 2) + rs1x[ni], 0, MF_W2 - 1);
            mf_dcfetch(f2a + (size_t)(pay * MF_W2 + pax) * 32);
            mf_dcfetch(f2b + (size_t)(pby * MF_W2 + pbx) * 32);
            if (pay + 1 < MF_H2) mf_dcfetch(f2a + (size_t)((pay + 1) * MF_W2 + pax) * 32);
            if (pby + 1 < MF_H2) mf_dcfetch(f2b + (size_t)((pby + 1) * MF_W2 + pbx) * 32);
         }
         int ays[2], bys[2], axs[2], bxs[2];
         for (int dy = 0; dy < 2; dy++) {
            int y = 2 * y4 + dy;
            ays[dy] = mf_clamp_i(y + s0y, 0, MF_H2 - 1);
            bys[dy] = mf_clamp_i(y + s1y, 0, MF_H2 - 1);
         }
         for (int dx = 0; dx < 2; dx++) {
            int x = 2 * x4 + dx;
            axs[dx] = mf_clamp_i(x + s0x, 0, MF_W2 - 1);
            bxs[dx] = mf_clamp_i(x + s1x, 0, MF_W2 - 1);
         }
         for (int dy = 0; dy < 2; dy++) {
            int y = 2 * y4 + dy;
            int ay = ays[dy], by = bys[dy];
            const uint8_t *rar = rgb2a + (size_t)y * MF_W2 * 4;
            const uint8_t *rbr = rgb2b + (size_t)y * MF_W2 * 4;
            for (int dx = 0; dx < 2; dx++) {
               int x = 2 * x4 + dx;
               size_t di = (size_t)(y * MF_W2 + x) * 32;
               copy32(wa2 + di, f2a + (size_t)(ay * MF_W2 + axs[dx]) * 32);
               copy32(wb2 + di, f2b + (size_t)(by * MF_W2 + bxs[dx]) * 32);
               const uint32_t ra = *(const uint32_t *)(rar + (size_t)x * 4);
               const uint32_t rb = *(const uint32_t *)(rbr + (size_t)x * 4);
               int dr = abs((int)(ra & 0xFF) - (int)(rb & 0xFF));
               int dg = abs((int)((ra >> 8) & 0xFF) - (int)((rb >> 8) & 0xFF));
               int db = abs((int)((ra >> 16) & 0xFF) - (int)((rb >> 16) & 0xFF));
               int dm = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);
               uint32_t d4 = (uint32_t)dr | ((uint32_t)dg << 8) |
                             ((uint32_t)db << 16) | ((uint32_t)dm << 24);
               uint64_t *dw = (uint64_t *)(inC_2 + di);
               dw[0] = 0; dw[1] = ctx_w1; dw[2] = ctx_w2;
               dw[3] = qword | ((uint64_t)d4 << 32);
            }
         }
         ci = ci == 2 ? 0 : ci + 1;
      }
#undef MF_WC_DECODE
   }
}

/* 4-Thread Level B -> C residual packing (q0B/q1B) */
struct mf_qconv_arg {
   const uint8_t *oa_f;
   const uint8_t *outB;
};

static void
mf_qconv_worker(int tid, void *varg)
{
   const struct mf_qconv_arg *a = varg;
   const uint8_t * __restrict oa_f = a->oa_f;
   const uint8_t * __restrict outB = a->outB;
   int16_t * __restrict q0b = MF.q0B;
   int16_t * __restrict q1b = MF.q1B;
   const int y0 = MF_H4 * tid / MF_NT;
   const int y1 = MF_H4 * (tid + 1) / MF_NT;
   for (int y = y0; y < y1; y++) {
      const uint8_t *oaf_r = oa_f + (size_t)(y >> 1) * MF_W8 * 32;
      const uint8_t *ob_r = outB + (size_t)y * MF_W4 * 32;
      int16_t *q0r = q0b + (size_t)y * MF_W4 * 2;
      int16_t *q1r = q1b + (size_t)y * MF_W4 * 2;
      uint32_t *q0w = (uint32_t *)q0r;
      uint32_t *q1w = (uint32_t *)q1r;
      for (int x = 0; x < MF_W4; x++) {
         const uint32_t oa4 = *(const uint32_t *)(oaf_r + (size_t)(x >> 1) * 32);
         const uint32_t ob4 = *(const uint32_t *)(ob_r + (size_t)x * 32);
         int a0 = 4 * ((int)(oa4 & 0xFF) - 128) + ((int)(ob4 & 0xFF) - 128);
         int a1 = 4 * ((int)((oa4 >> 8) & 0xFF) - 128) + ((int)((ob4 >> 8) & 0xFF) - 128);
         int b0 = 4 * ((int)((oa4 >> 16) & 0xFF) - 128) + ((int)((ob4 >> 16) & 0xFF) - 128);
         int b1 = 4 * ((int)(oa4 >> 24) - 128) + ((int)(ob4 >> 24) - 128);
         q0w[x] = (uint32_t)(uint16_t)a0 | ((uint32_t)(uint16_t)a1 << 16);
         q1w[x] = (uint32_t)(uint16_t)b0 | ((uint32_t)(uint16_t)b1 << 16);
      }
   }
}

/* 4-Thread Unrolled Pure-HVX 3x3 SAD CV for Level C */
struct mf_cv3x3_arg {
   const uint8_t *wa2, *wb2;
   uint8_t *inC_2;
};

static inline __attribute__((always_inline)) void
mf_cv3x3_di0(HVX_Vector *out, HVX_Vector ap, HVX_Vector ac, HVX_Vector an,
             HVX_Vector bp, HVX_Vector bc, HVX_Vector bn,
             HVX_Vector v255, HVX_Vector v_lane0)
{
   const HVX_Vector va_r = Q6_V_valign_VVR(an, ac, 32);
   const HVX_Vector va_l = Q6_V_valign_VVR(ac, ap, 96);
   const HVX_Vector vb_l = Q6_V_valign_VVR(bc, bp, 96);
   const HVX_Vector vb_r = Q6_V_valign_VVR(bn, bc, 32);
   HVX_Vector c0, c1, c2;
   mf_sad4_batch3(va_r, vb_l, ac, bc, va_l, vb_r, &c0, &c1, &c2, v255, v_lane0);
   *out = Q6_V_vor_VV(*out, c0);
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c1, 127));
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c2, 126));
}

static inline __attribute__((always_inline)) void
mf_cv3x3_di3(HVX_Vector *out, HVX_Vector ap, HVX_Vector ac, HVX_Vector an,
             HVX_Vector bp, HVX_Vector bc, HVX_Vector bn,
             HVX_Vector v255, HVX_Vector v_lane0)
{
   const HVX_Vector va_r = Q6_V_valign_VVR(an, ac, 32);
   const HVX_Vector va_l = Q6_V_valign_VVR(ac, ap, 96);
   const HVX_Vector vb_l = Q6_V_valign_VVR(bc, bp, 96);
   const HVX_Vector vb_r = Q6_V_valign_VVR(bn, bc, 32);
   HVX_Vector c0, c1, c2;
   mf_sad4_batch3(va_r, vb_l, ac, bc, va_l, vb_r, &c0, &c1, &c2, v255, v_lane0);
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c0, 125));
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c1, 124));
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c2, 123));
}

static inline __attribute__((always_inline)) void
mf_cv3x3_di6(HVX_Vector *out, HVX_Vector ap, HVX_Vector ac, HVX_Vector an,
             HVX_Vector bp, HVX_Vector bc, HVX_Vector bn,
             HVX_Vector v255, HVX_Vector v_lane0)
{
   const HVX_Vector va_r = Q6_V_valign_VVR(an, ac, 32);
   const HVX_Vector va_l = Q6_V_valign_VVR(ac, ap, 96);
   const HVX_Vector vb_l = Q6_V_valign_VVR(bc, bp, 96);
   const HVX_Vector vb_r = Q6_V_valign_VVR(bn, bc, 32);
   HVX_Vector c0, c1, c2;
   mf_sad4_batch3(va_r, vb_l, ac, bc, va_l, vb_r, &c0, &c1, &c2, v255, v_lane0);
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c0, 122));
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c1, 121));
   *out = Q6_V_vor_VV(*out, Q6_V_vror_VR(c2, 120));
}

static __attribute__((noinline, section(".fsr"))) void
mf_cv3x3_slow_row(uint8_t *drow, const uint8_t *wa2, const uint8_t *wb2,
                  int y, int W, int H)
{
   const HVX_Vector v_lane0 = *(const HVX_Vector *)mf_lane0_mask;
   const HVX_Vector v_keep  = *(const HVX_Vector *)mf_cv3x3_keep_mask;
   const HVX_Vector v255    = Q6_V_vsplat_R(0xFFFFFFFF);
   const uint8_t *ra_rows[3], *rb_rows[3];
   for (int d = -1; d <= 1; d++) {
      int ya = y - d, yb = y + d;
      if (ya >= 0 && ya < H && yb >= 0 && yb < H) {
         ra_rows[d + 1] = wa2 + (size_t)ya * W * 32;
         rb_rows[d + 1] = wb2 + (size_t)yb * W * 32;
      } else {
         ra_rows[d + 1] = NULL;
         rb_rows[d + 1] = NULL;
      }
   }
   HVX_Vector va_p[3], va_c[3], vb_p[3], vb_c[3];
   for (int di = 0; di < 3; di++) {
      if (ra_rows[di]) {
         va_p[di] = *(const HVX_Vector *)(ra_rows[di]);
         va_c[di] = *(const HVX_Vector *)(ra_rows[di] + 128);
         vb_p[di] = *(const HVX_Vector *)(rb_rows[di]);
         vb_c[di] = *(const HVX_Vector *)(rb_rows[di] + 128);
      }
   }
   for (int x = 0; x < W; x += 4) {
      const size_t xoff = (size_t)x * 32;
      HVX_Vector v_out = Q6_V_vand_VV(*(const HVX_Vector *)(drow + xoff), v_keep);
      const int border = (x == 0 || x == W - 4);
      for (int di = 0; di < 3; di++) {
         const uint8_t *ra = ra_rows[di], *rb = rb_rows[di];
         if (!ra) continue;
         const int k0 = di * 3;
         if (!border) {
            const HVX_Vector va_n = *(const HVX_Vector *)(ra + xoff + 128);
            const HVX_Vector vb_n = *(const HVX_Vector *)(rb + xoff + 128);
            const HVX_Vector va_r = Q6_V_valign_VVR(va_n, va_c[di], 32);
            const HVX_Vector va_l = Q6_V_valign_VVR(va_c[di], va_p[di], 96);
            const HVX_Vector vb_l = Q6_V_valign_VVR(vb_c[di], vb_p[di], 96);
            const HVX_Vector vb_r = Q6_V_valign_VVR(vb_n, vb_c[di], 32);
            HVX_Vector c0, c1, c2;
            mf_sad4_batch3(va_r, vb_l, va_c[di], vb_c[di], va_l, vb_r,
                           &c0, &c1, &c2, v255, v_lane0);
            v_out = Q6_V_vor_VV(v_out, k0 ? Q6_V_vror_VR(c0, 128 - k0) : c0);
            v_out = Q6_V_vor_VV(v_out, Q6_V_vror_VR(c1, 128 - (k0 + 1)));
            v_out = Q6_V_vor_VV(v_out, Q6_V_vror_VR(c2, 128 - (k0 + 2)));
            va_p[di] = va_c[di]; va_c[di] = va_n;
            vb_p[di] = vb_c[di]; vb_c[di] = vb_n;
         } else {
            for (int dx = -1; dx <= 1; dx++) {
               int k = k0 + dx + 1;
               HVX_Vector vc = mf_sad4_border(ra, rb, x, dx, W, v255, v_lane0);
               v_out = Q6_V_vor_VV(v_out, k ? Q6_V_vror_VR(vc, 128 - k) : vc);
            }
         }
      }
      *(HVX_Vector *)(drow + xoff) = v_out;
   }
}

static void
mf_cv3x3_worker(int tid, void *varg)
{
   const struct mf_cv3x3_arg *a = varg;
   const uint8_t * __restrict wa2 = a->wa2;
   const uint8_t * __restrict wb2 = a->wb2;
   uint8_t * __restrict inC_2 = a->inC_2;
   const int W = MF_W2, H = MF_H2;
   const int y0 = H * tid / MF_NT;
   const int y1 = H * (tid + 1) / MF_NT;

   const HVX_Vector v_lane0 = *(const HVX_Vector *)mf_lane0_mask;
   const HVX_Vector v_keep  = *(const HVX_Vector *)mf_cv3x3_keep_mask;
   const HVX_Vector v255    = Q6_V_vsplat_R(0xFFFFFFFF);

   for (int y = y0; y < y1; y++) {
      uint8_t *drow = inC_2 + (size_t)y * W * 32;
      if (y == 0 || y + 1 >= H) {
         mf_cv3x3_slow_row(drow, wa2, wb2, y, W, H);
         continue;
      }
      const uint8_t *a0 = wa2 + (size_t)(y + 1) * W * 32;
      const uint8_t *a1 = wa2 + (size_t)y * W * 32;
      const uint8_t *a2 = wa2 + (size_t)(y - 1) * W * 32;
      const uint8_t *b0 = wb2 + (size_t)(y - 1) * W * 32;
      const uint8_t *b1 = wb2 + (size_t)y * W * 32;
      const uint8_t *b2 = wb2 + (size_t)(y + 1) * W * 32;
      /* left/right border columns */
      const uint8_t *ra_rows[3] = { a0, a1, a2 };
      const uint8_t *rb_rows[3] = { b0, b1, b2 };
      for (int bx = 0; bx < 2; bx++) {
         int x = bx ? W - 4 : 0;
         HVX_Vector v_out = Q6_V_vand_VV(*(const HVX_Vector *)(drow + (size_t)x * 32), v_keep);
         for (int di = 0; di < 3; di++) {
            const uint8_t *ra = ra_rows[di], *rb = rb_rows[di];
            for (int dx = -1; dx <= 1; dx++) {
               int k = di * 3 + dx + 1;
               HVX_Vector vc = mf_sad4_border(ra, rb, x, dx, W, v255, v_lane0);
               v_out = Q6_V_vor_VV(v_out, k ? Q6_V_vror_VR(vc, 128 - k) : vc);
            }
         }
         *(HVX_Vector *)(drow + (size_t)x * 32) = v_out;
      }
      /* x = 4 .. W - 8 : 3 rows unrolled, branch-free sliding window */
      HVX_Vector a0p = *(const HVX_Vector *)(a0);
      HVX_Vector a0c = *(const HVX_Vector *)(a0 + 128);
      HVX_Vector b0p = *(const HVX_Vector *)(b0);
      HVX_Vector b0c = *(const HVX_Vector *)(b0 + 128);
      HVX_Vector a1p = *(const HVX_Vector *)(a1);
      HVX_Vector a1c = *(const HVX_Vector *)(a1 + 128);
      HVX_Vector b1p = *(const HVX_Vector *)(b1);
      HVX_Vector b1c = *(const HVX_Vector *)(b1 + 128);
      HVX_Vector a2p = *(const HVX_Vector *)(a2);
      HVX_Vector a2c = *(const HVX_Vector *)(a2 + 128);
      HVX_Vector b2p = *(const HVX_Vector *)(b2);
      HVX_Vector b2c = *(const HVX_Vector *)(b2 + 128);
      for (int x = 4; x < W - 4; x += 4) {
         const size_t xoff = (size_t)x * 32;
         HVX_Vector v_out = Q6_V_vand_VV(*(const HVX_Vector *)(drow + xoff), v_keep);
         const HVX_Vector a0n = *(const HVX_Vector *)(a0 + xoff + 128);
         const HVX_Vector b0n = *(const HVX_Vector *)(b0 + xoff + 128);
         const HVX_Vector a1n = *(const HVX_Vector *)(a1 + xoff + 128);
         const HVX_Vector b1n = *(const HVX_Vector *)(b1 + xoff + 128);
         const HVX_Vector a2n = *(const HVX_Vector *)(a2 + xoff + 128);
         const HVX_Vector b2n = *(const HVX_Vector *)(b2 + xoff + 128);
         mf_cv3x3_di0(&v_out, a0p, a0c, a0n, b0p, b0c, b0n, v255, v_lane0);
         mf_cv3x3_di3(&v_out, a1p, a1c, a1n, b1p, b1c, b1n, v255, v_lane0);
         mf_cv3x3_di6(&v_out, a2p, a2c, a2n, b2p, b2c, b2n, v255, v_lane0);
         *(HVX_Vector *)(drow + xoff) = v_out;
         a0p = a0c; a0c = a0n; b0p = b0c; b0c = b0n;
         a1p = a1c; a1c = a1n; b1p = b1c; b1c = b1n;
         a2p = a2c; a2c = a2n; b2p = b2c; b2c = b2n;
      }
   }
}

/* ---- Chunked HMX weight packing & SKEW=3 lagged wavefront stage runner ---- */

static size_t
mf_stage_vtcm_w_bytes(const struct mf_stage_info *st)
{
   size_t tot = 0;
   for (int l = 0; l < st->n_layers; l++) {
      size_t n = (size_t)9 * st->cb_in[l] * st->cb_out[l] * WBLK + (size_t)st->cb_out[l] * BIAS;
      tot += (n + BLK - 1) & ~(size_t)(BLK - 1);
   }
   return tot;
}

static __attribute__((noinline, section(".fsr"))) void
mf_pack_stage_weights_vtcm(const uint8_t *src_base, const struct mf_stage_info *st, uint8_t *dst_vtcm)
{
   const uint8_t *src = src_base + st->w_off;
   size_t off = 0;
   for (int l = 0; l < st->n_layers; l++) {
      const int cbi = st->cb_in[l], cbo = st->cb_out[l], nb = 3 * cbi;
      const size_t w_sz = (size_t)9 * cbi * cbo * WBLK;
      const size_t b_sz = (size_t)cbo * BIAS;
      uint8_t *dp = dst_vtcm + off;
      int ob = 0;
      for (; ob + 1 < cbo; ob += 2) {
         for (int ib0 = 0; ib0 < cbi; ib0 += 4) {
            int cc = (cbi - ib0 > 4) ? 4 : (cbi - ib0);
            for (int dy = 0; dy < 3; dy++) {
               const uint8_t *a0 = src + (size_t)((dy * cbo + ob) * nb + ib0 * 3) * WBLK;
               const uint8_t *a1 = src + (size_t)((dy * cbo + ob + 1) * nb + ib0 * 3) * WBLK;
               for (int k = 0; k < 3 * cc; k++) {
                  memcpy(dp, a0 + (size_t)k * WBLK, WBLK); dp += WBLK;
                  memcpy(dp, a1 + (size_t)k * WBLK, WBLK); dp += WBLK;
               }
            }
         }
      }
      for (; ob < cbo; ob++) {
         for (int ib0 = 0; ib0 < cbi; ib0 += 4) {
            int cc = (cbi - ib0 > 4) ? 4 : (cbi - ib0);
            for (int dy = 0; dy < 3; dy++) {
               const uint8_t *a0 = src + (size_t)((dy * cbo + ob) * nb + ib0 * 3) * WBLK;
               memcpy(dp, a0, (size_t)(3 * cc) * WBLK);
               dp += (size_t)(3 * cc) * WBLK;
            }
         }
      }
      memcpy(dp, src + w_sz, b_sz);
      src += w_sz + b_sz;
      off += (w_sz + b_sz + BLK - 1) & ~(size_t)(BLK - 1);
   }
}

static size_t
mf_stage_work_bytes(const struct mf_stage_info *st)
{
   const int G = (st->w + 63) / 64, L = st->n_layers;
   size_t rings = 0, max_row = 0;
   for (int l = 0; l < L; l++) {
      size_t rb = (size_t)G * st->cb_in[l] * 3 * BLK;
      rings += MF_RING * rb;
      if (rb > max_row)
         max_row = rb;
   }
   size_t out_rows = 2 * (size_t)G * st->cb_out[L - 1] * BLK;
   return rings + max_row + out_rows + 4 * BLK + BIAS;
}

/* SKEW=3 lagged wavefront: helper threads pack/shift/unpack IN PARALLEL with HMX!
 *   out_mode = 0: unpack into [cb][H][W][32] out_dst
 *   out_mode = 1: fused Level C unpack directly into final 240x135 mj->out! */
static void
mf_run_stage_lagged(struct mf_pool *p, const struct mf_stage_info *st,
                    const uint8_t *in_buf, int in_is_hmx, uint8_t *rgb2_dst,
                    uint8_t *out_dst, int out_mode, uint8_t *w_vtcm, uint8_t *work_vtcm)
{
   const int W = st->w, H = st->h, L = st->n_layers;
   const int G = (W + 63) / 64;
   const int rem = W - 64 * (G - 1);
   const size_t out_row_bytes = (size_t)G * st->cb_out[L - 1] * BLK;

   uint8_t *wl[MF_MAX_ST_LAYERS], *ring[MF_MAX_ST_LAYERS];
   size_t row_bytes[MF_MAX_ST_LAYERS];
   size_t woff = 0, roff = 0, max_row = 0;
   for (int l = 0; l < L; l++) {
      wl[l] = w_vtcm + woff;
      size_t n = (size_t)9 * st->cb_in[l] * st->cb_out[l] * WBLK + (size_t)st->cb_out[l] * BIAS;
      woff += (n + BLK - 1) & ~(size_t)(BLK - 1);
      row_bytes[l] = (size_t)G * st->cb_in[l] * 3 * BLK;
      ring[l] = work_vtcm + roff;
      roff += MF_RING * row_bytes[l];
      if (row_bytes[l] > max_row)
         max_row = row_bytes[l];
   }
   uint8_t *zero_row = work_vtcm + roff;
   uint8_t *out_rows = zero_row + max_row;
   memset(zero_row, 0, max_row);

   sr_bias(wl[0] + (size_t)9 * st->cb_in[0] * st->cb_out[0] * WBLK);
   sr_clracc();
   sr_cvt_store(out_rows, 0);
   sr_clracc();
   sr_cvt_store(out_rows, 0);

   for (int s = -2; s <= H + MF_SKEW * L; s++) {
      mf_wait_slot(p, s - 2);
      const int slot = s & 3;

      int iy = s + 2;
      if (iy >= 0 && iy < H) {
         uint8_t *r0 = ring[0] + (size_t)(iy % MF_RING) * row_bytes[0];
         mf_submit_slot(p, slot, (struct mf_task){
            .kind = MFT_PACK_SHIFT, .src = in_buf, .dst = r0, .rgb2_dst = rgb2_dst,
            .y = iy, .W = W, .H = H, .G = G, .cbs = st->cb_in[0], .rem = rem, .is_hmx = in_is_hmx
         });
      }

      for (int l = L - 1; l >= 0; l--) {
         int y = s - 1 - MF_SKEW * l;
         if (y < 0 || y >= H)
            continue;
         const int cbi = st->cb_in[l], cbo = st->cb_out[l];
         uint8_t *rows[3];
         for (int dy = -1; dy <= 1; dy++) {
            int yy = y + dy;
            rows[dy + 1] = (yy < 0 || yy >= H) ? zero_row
                                               : ring[l] + (size_t)(yy % MF_RING) * row_bytes[l];
         }
         uint8_t *bias = wl[l] + (size_t)9 * cbi * cbo * WBLK;
         uint8_t *dst = (l + 1 < L) ? ring[l + 1] + (size_t)(y % MF_RING) * row_bytes[l + 1]
                                    : out_rows + (size_t)(y & 1) * out_row_bytes;

#define MF_OUT_BLK(g, ob) ((l + 1 < L) ? dst + (size_t)(((g) * cbo + (ob)) * 3 + 1) * BLK \
                                       : dst + (size_t)((g) * cbo + (ob)) * BLK)

         for (int g = 0; g < G; g++) {
            const uint8_t *wp = wl[l];
            int ob = 0;
            for (; ob + 1 < cbo; ob += 2) {
               for (int ib0 = 0; ib0 < cbi; ib0 += 4) {
                  int cc = (cbi - ib0 > 4) ? 4 : (cbi - ib0);
                  int nb_c = 3 * cc;
                  unsigned act_ctrl = ((unsigned)nb_c << 11) | 0x7C;
                  unsigned wgt2_ctrl = ((unsigned)(2 * nb_c) << 10) - 1;
                  size_t a_off = (size_t)(g * cbi + ib0) * 3 * BLK;
                  for (int dy = 0; dy < 3; dy++) {
                     sr_mac_w2(rows[dy] + a_off, act_ctrl, (void *)wp, wgt2_ctrl);
                     wp += (size_t)(2 * nb_c) * WBLK;
                  }
               }
               sr_bias(bias + (size_t)ob * BIAS);
               sr_cvt_store(MF_OUT_BLK(g, ob), 0);
               sr_bias(bias + (size_t)(ob + 1) * BIAS);
               sr_cvt_store(MF_OUT_BLK(g, ob + 1), 0);
            }
            for (; ob < cbo; ob++) {
               for (int ib0 = 0; ib0 < cbi; ib0 += 4) {
                  int cc = (cbi - ib0 > 4) ? 4 : (cbi - ib0);
                  int nb_c = 3 * cc;
                  unsigned act_ctrl = ((unsigned)nb_c << 11) | 0x7C;
                  unsigned wgt_ctrl = ((unsigned)nb_c << 10) - 1;
                  size_t a_off = (size_t)(g * cbi + ib0) * 3 * BLK;
                  for (int dy = 0; dy < 3; dy++) {
                     sr_mac(rows[dy] + a_off, act_ctrl, (void *)wp, wgt_ctrl);
                     wp += (size_t)nb_c * WBLK;
                  }
               }
               sr_bias(bias + (size_t)ob * BIAS);
               sr_cvt_store(MF_OUT_BLK(g, ob), 0);
            }
         }
#undef MF_OUT_BLK

         if (l + 1 < L) {
            mf_submit_slot(p, slot, (struct mf_task){
               .kind = MFT_SHIFT, .dst = dst, .G = G, .cbs = cbo, .rem = rem
            });
         } else if (out_mode == 0) {
            mf_submit_slot(p, slot, (struct mf_task){
               .kind = MFT_UNPACK, .src = dst, .dst = out_dst,
               .y = y, .W = W, .H = H, .G = G, .cbs = cbo
            });
         } else {
            mf_submit_slot(p, slot, (struct mf_task){
               .kind = (out_mode == 2) ? MFT_UNPACK_OUT_V3 : MFT_UNPACK_OUT,
               .src = dst, .dst = out_dst, .y = y
            });
         }
      }
   }
   mf_wait_all(p);
}

/* ---- Full FG v2.1 pipeline on persistent worker_thread ---- */

static void
run_mf_job(struct mf_job *mj)
{
   static int power_ctx_mf;
   if (!mf_alloc_ddr()) {
      mj->err = 0x200 + 30;
      return;
   }

   size_t max_st_w = 0, tot_st_w = 0, max_work = 0;
   for (int i = 0; i < MF_NSTAGES; i++) {
      size_t sw = mf_stage_vtcm_w_bytes(&mj->st[i]);
      size_t wk = mf_stage_work_bytes(&mj->st[i]);
      if (sw > max_st_w) max_st_w = sw;
      if (wk > max_work) max_work = wk;
      tot_st_w += sw;
   }
   size_t min_vtcm = max_st_w + max_work + 512 * 1024;

   if (!S.active) {
      if ((mj->err = power_up(&power_ctx_mf)))
         return;
      unsigned int capability = 0;
      if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &capability))
         capability = 0;
      S.lock_api = capability & HAP_COMPUTE_RES_HMX_LOCK4 ? 4
                   : capability & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION ? 3 : 1;
      unsigned int total = 0, avail = 0;
      compute_res_vtcm_page_t tl, al;
      size_t want = (min_vtcm + 0xFFFFF) & ~(size_t)0xFFFFF;
      if (!HAP_compute_res_query_VTCM(0, &total, &tl, &avail, &al) && avail > want)
         want = avail & ~(size_t)0xFFFF;
      compute_res_attr_t res;
      HAP_compute_res_attr_init(&res);
      HAP_compute_res_attr_set_vtcm_param(&res, want, 1);
      if (S.lock_api == 1)
         HAP_compute_res_attr_set_hmx_param(&res, 1);
      S.context_id = HAP_compute_res_acquire(&res, 100000);
      if (!S.context_id) {
         mj->err = 0x200 + 3;
         return;
      }
      S.vtcm = HAP_compute_res_attr_get_vtcm_ptr(&res);
      S.vtcm_size = want;
      S.hmx_busy = NULL;
      int lerr = !S.vtcm;
      if (!lerr) {
         if (S.lock_api == 4) {
            lerr = HAP_compute_res_hmx_lock4(S.context_id, &S.hmx_busy, 100000);
            if (!lerr && S.hmx_busy)
               *S.hmx_busy = 1;
         } else if (S.lock_api == 3) {
            lerr = HAP_compute_res_hmx_lock3(S.context_id, HAP_COMPUTE_RES_HMX_NON_SHARED,
                                             &S.mutex, 100000);
            if (!lerr)
               S.mutex.lock(S.mutex.mutex);
         } else {
            lerr = HAP_compute_res_hmx_lock(S.context_id);
         }
      }
      if (lerr) {
         mj->err = 0x200 + 4;
         HAP_compute_res_release(S.context_id);
         return;
      }
      memset(S.slot, 0, sizeof S.slot);
      S.cur_slot = -1;
      S.active = 1;
      S.scratch_off = 0;
      MF.w_cached = 0;
   }
   mj->phase[7] = (uint64_t)S.vtcm_size;

   size_t sr_w_end = 0;
   if (S.slot[0].used && S.slot[0].off == 0)
      sr_w_end = (S.slot[0].size + BLK - 1) & ~(size_t)(BLK - 1);

   /* VTCM layout (8 MB):
    *   [top - tot_st_w, top)              : packed stage weights (preserved by FSR)
    *   [mf_work_base, +max_work)          : MF wavefront rings (scratch per frame)
    *   [sr_w_end, sr_w_end + p2)          : encoder scratch enc_blk (per frame)
    * FSR Lite uses [0, ~0x540000) and preserves the packed weights above it,
    * so alternating FSR/MFNet does not repack weights.  Encoder scratch and
    * wavefront rings are rebuilt every frame.  Level B/C buffers (blk_a/blk_b),
    * q0B/q1B and persistent feature caches (f2/f4/f8/p8/rgb2/prev_outA) stay in
    * cached DDR: moving the large buffers into VTCM slowed HMX/HVX stages due to
    * VTCM bandwidth contention, and low-address wavefront rings hurt HMX badly. */
   const size_t p2_bytes = (size_t)MF_H2 * MF_W2 * 32;
   const size_t work_al = (max_work + 127) & ~(size_t)127;

   int all_fit = 0;
   size_t mf_w_base = 0, mf_work_base = 0;
   if (S.vtcm_size >= sr_w_end + tot_st_w + max_work + 2 * BLK) {
      mf_w_base = (S.vtcm_size - tot_st_w) & ~(size_t)(BLK - 1);
      mf_work_base = (mf_w_base - max_work) & ~(size_t)(BLK - 1);
      if (mf_work_base >= sr_w_end)
         all_fit = 1;
   }
   if (!all_fit) {
      if (sr_w_end + max_st_w + max_work <= S.vtcm_size) {
         mf_w_base = sr_w_end;
         mf_work_base = (mf_w_base + max_st_w + BLK - 1) & ~(size_t)(BLK - 1);
      } else {
         memset(S.slot, 0, sizeof S.slot);
         S.cur_slot = -1;
         S.work_end = 0;
         mf_w_base = 0;
         mf_work_base = (max_st_w + BLK - 1) & ~(size_t)(BLK - 1);
      }
      if (mf_work_base + max_work > S.vtcm_size) {
         mj->err = 0x200 + 31;
         return;
      }
   }
   /* Only invalidate SR's rings / slot[1] if MF's VTCM region overlaps them */
   if (NSLOT > 1 && S.slot[1].used && S.slot[1].off + S.slot[1].size > mf_work_base)
      S.slot[1].used = 0;
   if (S.work_end > mf_work_base)
      S.cur_slot = -1;

   size_t ksig = mj->w_len < 128 ? (size_t)mj->w_len : 128;
   int sig_ok = S.mf_vtcm_valid && MF.w_cached && MF.w_base == mf_w_base &&
                MF.w_len_sig == mj->w_len &&
                !memcmp(MF.w_head, mj->w, ksig) &&
                !memcmp(MF.w_tail, mj->w + mj->w_len - ksig, ksig);
   if (all_fit && !sig_ok) {
      size_t off = mf_w_base;
      for (int i = 0; i < MF_NSTAGES; i++) {
         MF.st_vtcm_off[i] = off;
         mf_pack_stage_weights_vtcm(mj->w, &mj->st[i], S.vtcm + off);
         off += mf_stage_vtcm_w_bytes(&mj->st[i]);
      }
      MF.w_base = mf_w_base;
      MF.w_total_vtcm = off - mf_w_base;
      MF.w_len_sig = mj->w_len;
      memcpy(MF.w_head, mj->w, ksig);
      memcpy(MF.w_tail, mj->w + mj->w_len - ksig, ksig);
      MF.w_cached = 1;
      S.mf_vtcm_valid = 1;
   }

   uint8_t *work_vtcm = S.vtcm + mf_work_base;
   S.scratch_off = mf_work_base + work_al - (4 * BLK + BIAS);

   uint8_t *blk_a = MF.blk_a;
   uint8_t *blk_b = MF.blk_b;
   uint8_t *enc_blk = blk_a;
   if (all_fit && sr_w_end + p2_bytes <= mf_work_base) {
      enc_blk = S.vtcm + sr_w_end;
      if (NSLOT > 1 && S.slot[1].used &&
          S.slot[1].off + S.slot[1].size > sr_w_end)
         S.slot[1].used = 0;
      if (S.work_end > sr_w_end)
         S.cur_slot = -1;
   }

   /* Start 3 HVX helper threads for this frame (joined cleanly before return!) */
   static struct mf_pool pool;
   static struct mf_pool_arg pa[MF_NHELP];
   static char mf_stack[MF_NHELP][STACK_SIZE] __attribute__((aligned(128)));
   memset(&pool, 0, sizeof pool);
   qurt_thread_t tid[MF_NHELP];
   int started = 0;
   for (int i = 0; i < MF_NHELP; i++) {
      qurt_thread_attr_t attr;
      qurt_thread_attr_init(&attr);
      qurt_thread_attr_set_name(&attr, "npumf_hvx");
      qurt_thread_attr_set_stack_addr(&attr, mf_stack[i]);
      qurt_thread_attr_set_stack_size(&attr, STACK_SIZE);
      qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()));
      pa[i] = (struct mf_pool_arg){ &pool, i };
      if (qurt_thread_create(&tid[i], &attr, mf_pool_worker, &pa[i]) != QURT_EOK)
         break;
      started++;
   }
   if (started < MF_NHELP) {
      for (int i = 0; i < started; i++) {
         pool.quits++;
         mf_submit(&pool, (struct mf_task){ .kind = MFT_QUIT });
      }
      int st;
      for (int i = 0; i < started; i++)
         qurt_thread_join(tid[i], &st);
      mj->err = 0x200 + 32;
      return;
   }

   uint64_t t_start = HAP_perf_get_time_us();

#define RUN_ST_EX(idx, in_b, is_hmx, rgb2_d, out_b, out_m) do { \
   uint8_t *_wv = all_fit ? (S.vtcm + MF.st_vtcm_off[idx]) : (S.vtcm + mf_w_base); \
   if (!all_fit) mf_pack_stage_weights_vtcm(mj->w, &mj->st[idx], _wv); \
   mf_run_stage_lagged(&pool, &mj->st[idx], (in_b), (is_hmx), (rgb2_d), (out_b), (out_m), _wv, work_vtcm); \
} while (0)

   /* ---- 1. Siamese Encoder on NEW frame (slot cur) ---- */
   const int is_v3_rec = (mj->st[5].cb_in[0] >= 10);
   const int is_v3_out = (mj->out_len >= MF_OUT_BYTES_V3);
   if (mj->flags & 1) {
      MF.have_prev = 0;
      MF.have_prev_outA = 0;
   }
   const int cur = MF.cur_idx;
   const int prv = 1 - cur;

   /* E1 (with fused RGB2 extraction on helper!) -> F2[cur] -> 4-thread s2d -> enc_blk */
   RUN_ST_EX(0, mj->in, 1, MF.rgb2[cur], MF.f2[cur], 0);
   mf_s2d_mt(&pool, MF.f2[cur], enc_blk, MF_W2, MF_H2, 1);

   /* E2 -> F4[cur] -> 4-thread s2d -> enc_blk */
   RUN_ST_EX(1, enc_blk, 0, NULL, MF.f4[cur], 0);
   mf_s2d_mt(&pool, MF.f4[cur], enc_blk, MF_W4, MF_H4, 2);

   /* E3 -> F8[cur], proj -> P8[cur] */
   RUN_ST_EX(2, enc_blk, 0, NULL, MF.f8[cur], 0);
   RUN_ST_EX(3, MF.f8[cur], 0, NULL, MF.p8[cur], 0);

   uint64_t t1 = HAP_perf_get_time_us();
   mj->phase[0] = t1 - t_start;

   if (!MF.have_prev) {
      memset(mj->out, 0, is_v3_out ? MF_OUT_BYTES_V3 : MF_OUT_BYTES);
      MF.have_prev = 1;
      MF.have_prev_outA = 0;
      MF.cur_idx = prv;
      mj->usecs = t1 - t_start;
      goto done_join;
   }

   /* ---- 2. 1/16 Global Context (30x17) + 4-thread 13x7 HVX SAD CV (60x34) ---- */
   const size_t p16 = (size_t)MF_H16 * MF_W16 * 32;
   mf_s2d_mt(&pool, MF.f8[prv], blk_a,           MF_W8, MF_H8, 1);
   mf_s2d_mt(&pool, MF.f8[cur], blk_a + 4 * p16, MF_W8, MF_H8, 1);
   RUN_ST_EX(4, blk_a, 0, NULL, blk_b, 0); /* G16 in blk_b */

   const size_t p8 = (size_t)MF_H8 * MF_W8 * 32;
   {
      struct mf_cv_sum_arg ca = { MF.p8[prv], MF.p8[cur], blk_a, MF_W8, MF_H8, 6, 3, 96 };
      mf_parallel_4(&pool, mf_sad_cv_summary_worker, &ca);
   }
   copy_vec(blk_a + 3 * p8, MF.f8[prv], (int)(2 * p8));
   copy_vec(blk_a + 5 * p8, MF.f8[cur], (int)(2 * p8));
   for (int cb = 0; cb < 2; cb++) {
      const uint8_t *sg = blk_b + (size_t)cb * p16;
      uint8_t *dg = blk_a + (size_t)(7 + cb) * p8;
      for (int y = 0; y < MF_H8; y++) {
         const uint8_t *sr = sg + (size_t)(y >> 1) * MF_W16 * 32;
         uint8_t *dr = dg + (size_t)y * MF_W8 * 32;
         for (int x = 0; x < MF_W8; x++)
            copy32(dr + (size_t)x * 32, sr + (size_t)(x >> 1) * 32);
      }
   }
   if (is_v3_rec) {
      uint8_t *dst_rec = blk_a + 9 * p8;
      if ((mj->flags & 2) && MF.have_prev_outA) {
         copy_vec(dst_rec, MF.prev_outA, (int)p8);
      } else {
         memset(dst_rec, 128, p8);
         for (size_t i = 0; i < (size_t)MF_H8 * MF_W8; i++)
            dst_rec[i * 32 + 5] = 0;
      }
   }
   uint64_t t2 = HAP_perf_get_time_us();
   mj->phase[1] = t2 - t1;

   /* ---- 3. Level A (60x34) ---- */
   RUN_ST_EX(5, blk_a, 0, NULL, blk_b, 0);
   if (is_v3_rec && (mj->flags & 2)) {
      copy_vec(MF.prev_outA, blk_b, (int)p8);
      for (size_t i = 0; i < (size_t)MF_H8 * MF_W8; i++)
         MF.prev_outA[i * 32 + 5] = 255;
      MF.have_prev_outA = 1;
   }
   uint64_t t3 = HAP_perf_get_time_us();
   mj->phase[2] = t3 - t2;

   /* ---- 4. 4-thread 2x2-hoisted Warp A->B + 4-thread 5x5 Pure-HVX SAD CV (120x68) ---- */
   const size_t p4 = (size_t)MF_H4 * MF_W4 * 32;
   const uint8_t *oa_f = blk_b;
   const uint8_t *oa_c = blk_b + p8;
   uint8_t *wa4_0 = blk_a + 1 * p4, *wa4_1 = blk_a + 2 * p4;
   uint8_t *wb4_0 = blk_a + 3 * p4, *wb4_1 = blk_a + 4 * p4;
   uint8_t *inB_5 = blk_a + 5 * p4;
   {
      struct mf_warpB_arg wb = {
         oa_f, oa_c, MF.f4[prv], MF.f4[prv] + p4, MF.f4[cur], MF.f4[cur] + p4,
         wa4_0, wa4_1, wb4_0, wb4_1, inB_5
      };
      mf_parallel_4(&pool, mf_warpB_worker, &wb);
      struct mf_cv_sum_arg cb = { wa4_0, wb4_0, blk_a, MF_W4, MF_H4, 2, 2, 32 };
      mf_parallel_4(&pool, mf_sad_cv_summary_worker, &cb);
   }
   uint64_t t4 = HAP_perf_get_time_us();
   mj->phase[3] = t4 - t3;

   /* ---- 5. Level B (120x68) ---- */
   uint8_t *outB_blk = blk_b + 2 * p8;
   RUN_ST_EX(6, blk_a, 0, NULL, outB_blk, 0);
   {
      struct mf_qconv_arg qa = { oa_f, outB_blk };
      mf_parallel_4(&pool, mf_qconv_worker, &qa);
   }
   const uint8_t *ctxB = outB_blk + p4;
   uint64_t t5 = HAP_perf_get_time_us();
   mj->phase[4] = t5 - t4;

   /* ---- 6. 4-thread 2x2-hoisted Warp B->C + 4-thread Unrolled Pure-HVX 3x3 SAD CV ---- */
   const size_t p2 = (size_t)MF_H2 * MF_W2 * 32;
   uint8_t *wa2 = blk_a;
   uint8_t *wb2 = blk_a + p2;
   uint8_t *inC_2 = blk_a + 2 * p2;
   {
      struct mf_warpC_arg wc = {
         ctxB, MF.f2[prv], MF.f2[cur], MF.rgb2[prv], MF.rgb2[cur], wa2, wb2, inC_2
      };
      mf_parallel_4(&pool, mf_warpC_worker, &wc);
      struct mf_cv3x3_arg c3 = { wa2, wb2, inC_2 };
      mf_parallel_4(&pool, mf_cv3x3_worker, &c3);
   }
   uint64_t t6 = HAP_perf_get_time_us();
   mj->phase[5] = t6 - t5;

   /* ---- 7. Level C (240x136) with FUSED helper output pack directly into mj->out! ---- */
   RUN_ST_EX(7, blk_a, 0, NULL, mj->out, is_v3_out ? 2 : 1);

   MF.cur_idx = prv;

   uint64_t t7 = HAP_perf_get_time_us();
   mj->phase[6] = t7 - t6;
   mj->usecs = t7 - t_start;

done_join:
   for (int i = 0; i < started; i++) {
      pool.quits++;
      mf_submit(&pool, (struct mf_task){ .kind = MFT_QUIT });
   }
   {
      int st;
      for (int i = 0; i < started; i++)
         qurt_thread_join(tid[i], &st);
   }
   if (pool.err)
      mj->err = 0x200 + 33;

#undef RUN_ST_EX
}

#endif
