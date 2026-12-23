// Fixed 2048 -> 512 -> 2048 MoE kernels. Weight layout: tools/pack-cdsp-moe.c.
// The caller owns a single DSP session, including all worker scratch.
struct moe_block {
    int32_t x[8];
    float scale, sum;
    int32_t bias[2];
    uint8_t pad[16];
} __attribute__((aligned(64)));
static struct moe_block moe_x_pair[4][256] __attribute__((aligned(128)));
#define moe_x (moe_x_pair[moe_slot])
static struct moe_block moe_y_pair[4][16] __attribute__((aligned(128)));
#define moe_y (moe_y_pair[moe_slot])
static float moe_prob_pair[4][8], moe_shared_pair[4];
#define moe_prob (moe_prob_pair[moe_slot])
__attribute__((noinline))
void ocdsp_moe_select(uint32_t slot) {
    moe_slot = (int)(slot & 3);
}

static inline HVX_Vector moe_mul(HVX_Vector x, HVX_Vector y) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x,y));
}

static inline HVX_Vector moe_splat(float x) { return Q6_V_vsplat_R(f32_bits(x)); }

static inline HVX_VectorPair moe_wmul(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vmpye_VwVuh(a, b);
    return Q6_W_vmpyoacc_WVwVh(p, a, b);
}

// Round through binary16, including subnormal scales, without compiler-rt.
static float moe_half(float x) {
    uint32_t bits = f32_bits(x);
    uint32_t mag = bits & 0x7fffffff;
    if (mag < 0x38800000) {
        float a = x < 0 ? -x : x;
        float t = (a + 0.5f) - 0.5f;
        return x < 0 ? -t : t;
    }
    union { uint32_t u; float f; } v;
    v.u = (bits + 4095 + ((bits >> 13)&1)) & ~8191u;
    return v.f;
}

// Q8_1 stores both d and d*sum in binary16. Re-evaluate only rows close
// to a rounding boundary using the CPU reduction order on scalar Q6.
static inline float moe_weight(uint16_t h) {
    union { uint32_t u; float f; } u;
    uint32_t a=h&32767;
    if (a<1024) return (h&32768 ? -(float)a : (float)a)*0x1p-24f;
    u.u=((uint32_t)(h&32768)<<16) | ((a+0x1c000u)<<13);
    return u.f;
}

static __attribute__((noinline)) float moe_row(
        const uint8_t *w, int row, int shared) {
    float a[8]={0};
    if (!shared) {
        const HVX_Vector *p=(const HVX_Vector *)w+(row/64)*576;
        int offset=(row%32)*4;
        int half=(row/32)&1;
        for (int j=0;j<64;j++,p+=9) {
            uint32_t scales=Q6_R_vextract_VR(*p,offset);
            float d=moe_weight(scales>>(16*half));
            HVX_Vector dots=Q6_V_vsplat_R(q40_kb[j].bias);
#pragma clang loop unroll(full)
            for (int k=0;k<4;k++) {
                HVX_Vector v=p[1+4*half+k];
                dots=Q6_Vw_vrmpyacc_VwVubRb(dots,Q6_V_vand_VV(v,Q6_V_vsplat_R(0x0f0f0f0f)),moe_x[j].x[k]);
                dots=Q6_Vw_vrmpyacc_VwVubRb(dots,Q6_Vub_vlsr_VubR(v,4),moe_x[j].x[k+4]);
            }
            int dot=Q6_R_vextract_VR(dots,offset);
            float product=(d*moe_x[j].scale)*dot;
            a[j&7]+=product;
        }
        for (int j=0;j<4;j++) a[j]+=a[j+4];
    } else {
        w += (row/32)*37888+(row%32)*4;
        for (int b=0;b<8;b++,w+=4736) {
            float d=moe_weight(((const uint16_t *)w)[0]);
            float m=-moe_weight(((const uint16_t *)w)[1]);
            for (int j=0;j<8;j++) {
                int mn=w[128*(1+j%4)+2*(j/4)+1];
                a[j%4]=__builtin_HEXAGON_F2_sffma(a[j%4],m*mn,moe_x[8*b+j].sum);
            }
            for (int j=0;j<8;j++) {
                int sc=w[128*(1+j%4)+2*(j/4)];
                const HVX_Vector *p=(const HVX_Vector *)(w-(row%32)*4);
                HVX_Vector dots=Q6_V_vzero();
#pragma clang loop unroll_count(2)
                for (int k=0;k<8;k++) {
                    HVX_Vector v=p[5+(j/2)*8+k];
                    v=(j&1) ? Q6_Vub_vlsr_VubR(v,4) : Q6_V_vand_VV(v,Q6_V_vsplat_R(0x0f0f0f0f));
                    dots=Q6_Vw_vrmpyacc_VwVubRb(dots,v,moe_x[8*b+j].x[k]);
                }
                int dot=Q6_R_vextract_VR(dots,(row%32)*4);
                a[j%4]=__builtin_HEXAGON_F2_sffma(a[j%4],(d*sc)*moe_x[8*b+j].scale,(float)dot);
            }
        }
    }
    return (a[0]+a[1])+(a[2]+a[3]);
}

static __attribute__((noinline)) float moe_refine(
        const uint8_t *w, int row, int shared, uint32_t limit) {
    float up=moe_row(w,row,shared),g=moe_row(w+(1<<20),row,shared);
    float x=-g, e=fast_expf(x);
    if (x>-87.f && x<87.f) {
        float n=__builtin_HEXAGON_F2_sffma(0x1.8p23f,x,0x1.715476p0f)-0x1.8p23f;
        float b=__builtin_HEXAGON_F2_sffma(x-n*0x1.62e4p-1f,-n,0x1.7f7d1cp-20f);
        float u=b*b;
        float lo=__builtin_HEXAGON_F2_sffma(0x1.fffdb6p-2f,b,0x1.555e66p-3f);
        float hi=__builtin_HEXAGON_F2_sffma(0x1.573e2ep-5f,b,0x1.0e4020p-7f);
        float t=__builtin_HEXAGON_F2_sffma(b*0x1.ffffecp-1f,u,__builtin_HEXAGON_F2_sffma(lo,u,hi));
        union { uint32_t u; float f; } k={((uint32_t)((int)n+127))<<23};
        e=__builtin_HEXAGON_F2_sffma(k.f,k.f,t);
    }
    float gate=g/(1+e);
    union { uint32_t u; float f; } cap={limit};
    if (cap.f>1.e-6f) {
        if (gate>cap.f) gate=cap.f;
        if (up>cap.f) up=cap.f;
        if (up<-cap.f) up=-cap.f;
    }
    return up*gate;
}

static inline int moe_near_half(float v) {
    return moe_half(v*0.999999f)!=moe_half(v*1.000001f);
}

// Exact scalar reference path for blocks whose Q8_1 rounding is near a
// binary16 boundary. Kept out of line so the vector quantizer stays compact.
static __attribute__((noinline)) void moe_quant_weight_block(
        const float *x, struct moe_block *q, int j,
        const uint8_t *weights, int shared, uint32_t limit) {
    HVX_Vector block=*(const HVX_Vector *)x;
    HVX_Vector peak=Q6_V_vand_VV(block,Q6_V_vsplat_R(0x7fffffff));
#pragma clang loop unroll(disable)
    for (int r=64;r>=4;r>>=1)
        peak=Q6_Vw_vmax_VwVw(peak,Q6_V_vror_VR(peak,r));
    union { HVX_Vector v; float f[32]; int32_t w[32]; } tmp;
    tmp.v=peak;
    float d=tmp.f[0]/127.f, inv=d>0 ? 1.f/d : 0;
    tmp.v=block;
    int sums[2];
    int retry=0;
again:
    sums[0]=sums[1]=0;
    int near=-1;
#pragma clang loop unroll(disable)
    for (int k=0;k<32;k++) {
        float v=tmp.f[k]*inv;
        int a=(int)((v+12582912.f)-12582912.f);
        ((int8_t *)q->x)[k]=(int8_t)a;
        sums[k/16]+=a;
        if ((f32_bits(v-a)&0x7fffffffu)>f32_bits(0.49997f)) near=k;
    }
    if (!retry && (near>=0 || moe_near_half(d) ||
                   moe_near_half(d*(sums[0]+sums[1])))) {
        int imax=0;
#pragma clang loop unroll(disable)
        for (int k=1;k<32;k++)
            if ((tmp.w[k]&0x7fffffff)>(tmp.w[imax]&0x7fffffff)) imax=k;
        tmp.f[imax]=moe_refine(weights,j*32+imax,shared,limit);
        if (near>=0 && near!=imax) tmp.f[near]=moe_refine(weights,j*32+near,shared,limit);
        *(HVX_Vector *)(uintptr_t)x=tmp.v;
        d=(tmp.f[imax]<0 ? -tmp.f[imax] : tmp.f[imax])/127.f;
        inv=d>0 ? 1.f/d : 0;
        retry=1;
        goto again;
    }
    q->bias[0]=-32*sums[0];
    q->bias[1]=-32*sums[1];
    q->sum=moe_half(d*(sums[0]+sums[1]));
    q->scale=moe_half(d);
}

static const uint8_t moe_pairmask[128] __attribute__((aligned(128))) = {
    [0 ... 31] = 0xff,
    [64 ... 95] = 0xff
};

static inline void moe_store_x(struct moe_block *q, HVX_Vector v) {
    union { HVX_Vector v; uint64_t q[16]; } u;
    u.v = v;
    uint64_t *d = (uint64_t *)(void *)q->x;
    __builtin_memcpy(d, &u.q[0], 32);
}



static inline void moe_store_bias(struct moe_block *q, int32_t b0, int32_t b1) {
    uint64_t v = (uint64_t)(uint32_t)b0 | ((uint64_t)(uint32_t)b1 << 32);
    __builtin_memcpy(&q->bias[0], &v, 8);
}

static inline void moe_store_scale_sum(struct moe_block *q, uint32_t s, uint32_t m) {
    uint64_t v = (uint64_t)s | ((uint64_t)m << 32);
    __builtin_memcpy(&q->scale, &v, 8);
}

static inline HVX_Vector moe_half_vec(HVX_Vector bits) {
    HVX_Vector one = Q6_V_vsplat_R(1);
    HVX_Vector low = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(bits, 13), one);
    HVX_Vector rnd = Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095), low);
    HVX_Vector sum = Q6_Vw_vadd_VwVw(bits, rnd);
    return Q6_V_vand_VV(sum, Q6_V_vsplat_R(~8191u));
}

static inline uint32_t moe_hor_or(HVX_Vector v) {
#pragma clang loop unroll(full)
    for (int r = 64; r >= 4; r >>= 1)
        v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, r));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline int moe_half_subnormal_any(HVX_Vector bits) {
    HVX_Vector mag = Q6_V_vand_VV(bits, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector hm1 = Q6_Vw_vsub_VwVw(mag, Q6_V_vsplat_R(1));
    HVX_VectorPred pr = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x387fffff), hm1);
    HVX_Vector nv = Q6_V_vmux_QVV(pr, Q6_V_vsplat_R(1), Q6_V_vzero());
    return moe_hor_or(nv) != 0;
}

static inline HVX_Vector moe_near_acc(HVX_Vector vf, HVX_Vector a,
                                      HVX_Vector absmask, HVX_Vector nearth,
                                      HVX_Vector one, HVX_Vector acc) {
    HVX_Vector res = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vsub_VsfVsf(vf, Q6_Vsf_equals_Vw(a)));
    HVX_Vector resabs = Q6_V_vand_VV(res, absmask);
    HVX_VectorPred pr = Q6_Q_vcmp_gt_VuwVuw(resabs, nearth);
    return Q6_V_vmux_QVV(pr, one, acc);
}

// Reference-compatible scalar quantizer for a single block (cold path).
static __attribute__((noinline)) void moe_quant_block_scalar(
        const float *x, struct moe_block *q, uint32_t peak_bits) {
    union { uint32_t u; float f; } pku = { peak_bits };
    float d = pku.f / 127.f, inv = d > 0 ? 1.f / d : 0;
    union { HVX_Vector v; float f[32]; } tmp;
    tmp.v = *(const HVX_Vector *)x;
    int sums[2] = {0, 0};
#pragma clang loop unroll(disable)
    for (int k = 0; k < 32; k++) {
        float v = tmp.f[k] * inv;
        int a = (int)((v + 12582912.f) - 12582912.f);
        ((int8_t *)q->x)[k] = (int8_t)a;
        sums[k / 16] += a;
    }
    q->bias[0] = -32 * sums[0];
    q->bias[1] = -32 * sums[1];
    q->sum = moe_half(d * (float)(sums[0] + sums[1]));
    q->scale = moe_half(d);
}

static inline uint32_t moe_near_vec(HVX_Vector vf, HVX_Vector a,
                                      HVX_Vector absmask, HVX_Vector nearth,
                                      HVX_Vector one) {
    HVX_Vector vfabs = Q6_V_vand_VV(vf, absmask);
    HVX_Vector af = Q6_V_vand_VV(Q6_Vsf_equals_Vw(a), absmask);
    HVX_Vector ad = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vfabs, af));
    HVX_Vector adabs = Q6_V_vand_VV(ad, absmask);
    HVX_VectorPred pr = Q6_Q_vcmp_gt_VuwVuw(adabs, nearth);
    HVX_Vector nv = Q6_V_vmux_QVV(pr, one, Q6_V_vzero());
#pragma clang loop unroll(full)
    for (int r = 64; r >= 4; r >>= 1)
        nv = Q6_V_vor_VV(nv, Q6_V_vror_VR(nv, r));
    return (uint32_t)Q6_R_vextract_VR(nv, 0);
}

static inline HVX_Vector moe_quant_pack8(HVX_Vector x, uint32_t ib,
        HVX_Vector signmask, HVX_Vector halfbits, HVX_Vector absmask,
        HVX_Vector nearth, HVX_VectorPred *qnear) {
    HVX_Vector p = Q6_Vqf32_vmpy_VsfVsf(x, Q6_V_vsplat_R((int32_t)ib));
    HVX_Vector bi = Q6_V_vor_VV(Q6_V_vand_VV(p, signmask), halfbits);
    HVX_Vector af = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p, bi));
    HVX_Vector a = Q6_Vw_equals_Vsf(af);
    HVX_Vector asf = Q6_Vsf_equals_Vw(a);
    HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(p, asf));
    *qnear = Q6_Q_vcmp_gtor_QVuwVuw(*qnear, Q6_V_vand_VV(res, absmask), nearth);
    return Q6_Vh_vpacke_VwVw(Q6_V_vzero(), a);
}

static __attribute__((noinline)) void moe_quant_range(const float *x, struct moe_block *q, int first, int n, int prepare,
                      const uint8_t *weights, int shared, uint32_t limit, struct q40_kblock *kb) {
    x+=first*32; q+=first;
    struct q40_kblock *kb_dst = kb ? kb : q40_kb;
    if (!prepare) {
        const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector signmask = Q6_V_vsplat_R(0x80000000u);
        const HVX_Vector halfbits = Q6_V_vsplat_R(0x3f000000);
        const HVX_Vector onesb = Q6_V_vsplat_R(0x01010101);
        const HVX_Vector two = Q6_V_vsplat_R(f32_bits(2.f));
        const HVX_Vector nearth = Q6_V_vsplat_R(0x3efffc11);
        const HVX_Vector one = Q6_V_vsplat_R(1);
        const HVX_Vector onew = Q6_V_vsplat_R(1);
        const HVX_Vector v7 = Q6_V_vsplat_R(7);
        const HVX_Vector v127 = Q6_V_vsplat_R(127);
        const HVX_Vector fracmask = Q6_V_vsplat_R(0x007fffff);
        const HVX_Vector sigbit = Q6_V_vsplat_R(0x00800000);
        const HVX_Vector magic127 = Q6_V_vsplat_R(0x02040811);
        uint32_t peaks[32] __attribute__((aligned(128)));
        uint32_t dvals[32] __attribute__((aligned(128)));
        uint32_t invvals[32] __attribute__((aligned(128)));
        uint32_t nearvals[32] __attribute__((aligned(128)));
        const float *xp = x;
        struct moe_block *qb = q;
        int done = 0;
        while (done < n) {
            int bn = n - done;
            if (bn > 32) bn = 32;
            {
                int k = 0;
                for (; k + 8 <= bn; k += 8) {
                    HVX_Vector p0 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 0) * 32), absmask);
                    HVX_Vector p1 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 1) * 32), absmask);
                    HVX_Vector p2 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 2) * 32), absmask);
                    HVX_Vector p3 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 3) * 32), absmask);
                    HVX_Vector p4 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 4) * 32), absmask);
                    HVX_Vector p5 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 5) * 32), absmask);
                    HVX_Vector p6 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 6) * 32), absmask);
                    HVX_Vector p7 = Q6_V_vand_VV(*(const HVX_Vector *)(xp + (k + 7) * 32), absmask);
#pragma clang loop unroll(full)
                    for (int r = 64; r >= 16; r >>= 1) {
                        p0 = Q6_Vw_vmax_VwVw(p0, Q6_V_vror_VR(p0, r));
                        p1 = Q6_Vw_vmax_VwVw(p1, Q6_V_vror_VR(p1, r));
                        p2 = Q6_Vw_vmax_VwVw(p2, Q6_V_vror_VR(p2, r));
                        p3 = Q6_Vw_vmax_VwVw(p3, Q6_V_vror_VR(p3, r));
                        p4 = Q6_Vw_vmax_VwVw(p4, Q6_V_vror_VR(p4, r));
                        p5 = Q6_Vw_vmax_VwVw(p5, Q6_V_vror_VR(p5, r));
                        p6 = Q6_Vw_vmax_VwVw(p6, Q6_V_vror_VR(p6, r));
                        p7 = Q6_Vw_vmax_VwVw(p7, Q6_V_vror_VR(p7, r));
                    }
#define MOE_PEAK4(V, IDX) do { \
                    uint32_t a0 = (uint32_t)Q6_R_vextract_VR(V, 0); \
                    uint32_t a1 = (uint32_t)Q6_R_vextract_VR(V, 4); \
                    uint32_t a2 = (uint32_t)Q6_R_vextract_VR(V, 8); \
                    uint32_t a3 = (uint32_t)Q6_R_vextract_VR(V, 12); \
                    uint32_t m0 = a0 > a1 ? a0 : a1; \
                    uint32_t m1 = a2 > a3 ? a2 : a3; \
                    peaks[k + IDX] = m0 > m1 ? m0 : m1; \
                    } while (0)
                    MOE_PEAK4(p0, 0);
                    MOE_PEAK4(p1, 1);
                    MOE_PEAK4(p2, 2);
                    MOE_PEAK4(p3, 3);
                    MOE_PEAK4(p4, 4);
                    MOE_PEAK4(p5, 5);
                    MOE_PEAK4(p6, 6);
                    MOE_PEAK4(p7, 7);
#undef MOE_PEAK4
                }
                for (; k < bn; k++) {
                    HVX_Vector block = *(const HVX_Vector *)(xp + k * 32);
                    HVX_Vector peak = Q6_V_vand_VV(block, absmask);
#pragma clang loop unroll(full)
                    for (int r = 64; r >= 4; r >>= 1)
                        peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vror_VR(peak, r));
                    peaks[k] = (uint32_t)Q6_R_vextract_VR(peak, 0);
                }
            }
            for (int k = bn; k < 32; k++) peaks[k] = 0;
            // Exact IEEE d = peak / 127 for 32 blocks in parallel.
            HVX_Vector vp = *(const HVX_Vector *)peaks;
            HVX_Vector ep = Q6_Vuw_vlsr_VuwR(vp, 23);
            HVX_Vector mp = Q6_V_vor_VV(Q6_V_vand_VV(vp, fracmask), sigbit);
            HVX_Vector N = Q6_Vw_vasl_VwR(mp, 7);
            HVX_VectorPair pp = moe_wmul(N, magic127);
            HVX_Vector q0 = Q6_V_hi_W(pp);
            HVX_Vector q127 = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(q0, 7), q0);
            HVX_Vector r = Q6_Vw_vsub_VwVw(N, q127);
            HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), r);
            q0 = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(q0, onew), q0);
            r = Q6_V_vmux_QVV(neg, Q6_Vw_vadd_VwVw(r, v127), r);
            HVX_Vector dsh = Q6_Vuw_vlsr_VuwR(q0, 24);
            HVX_Vector dmask = Q6_Vw_vsub_VwVw(Q6_V_vzero(), dsh);
            HVX_Vector dsig = Q6_Vw_vlsr_VwVw(q0, dsh);
            HVX_Vector dodd = Q6_V_vand_VV(Q6_V_vand_VV(q0, onew), dmask);
            HVX_Vector drem = Q6_Vw_vadd_VwVw(r,
                Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(dodd, 7), dodd));
            HVX_Vector dden = Q6_Vw_vasl_VwVw(v127, dsh);
            HVX_Vector dlhs = Q6_Vw_vasl_VwR(drem, 1);
            HVX_VectorPred dgt = Q6_Q_vcmp_gt_VwVw(dlhs, dden);
            HVX_VectorPred deq = Q6_Q_vcmp_eq_VwVw(dlhs, dden);
            HVX_Vector dup = Q6_V_vmux_QVV(dgt, onew, Q6_V_vzero());
            dup = Q6_V_vor_VV(dup, Q6_V_vand_VV(Q6_V_vmux_QVV(deq, onew, Q6_V_vzero()),
                                                 Q6_V_vand_VV(dsig, onew)));
            HVX_Vector dsigr = Q6_Vw_vadd_VwVw(dsig, dup);
            HVX_Vector dcarry = Q6_Vuw_vlsr_VuwR(dsigr, 24);
            dsigr = Q6_Vw_vlsr_VwVw(dsigr, dcarry);
            HVX_Vector ded = Q6_Vw_vadd_VwVw(
                Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(ep, dsh), v7), dcarry);
            HVX_Vector dbits = Q6_V_vor_VV(Q6_Vw_vasl_VwR(ded, 23),
                                           Q6_V_vand_VV(dsigr, fracmask));
            *(HVX_Vector *)dvals = dbits;
            HVX_Vector vd = dbits;
            HVX_Vector vi = hvx_rcpf_sf(vd);
            HVX_Vector nt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, vi))));
            vi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vi, nt));
            *(HVX_Vector *)invvals = vi;
            __asm__ __volatile__("" ::: "memory");

            int allfast;
            if (bn == 32) {
                HVX_Vector vp = *(const HVX_Vector *)peaks;
                HVX_Vector vi = *(const HVX_Vector *)invvals;
                HVX_Vector expmask = Q6_V_vsplat_R(0x7f800000);
                HVX_Vector pm1 = Q6_Vw_vsub_VwVw(Q6_V_vand_VV(vp, expmask), onew);
                HVX_Vector im1 = Q6_Vw_vsub_VwVw(Q6_V_vand_VV(vi, expmask), onew);
                HVX_Vector elim = Q6_V_vsplat_R(0x7f7fffff);
                HVX_VectorPred ok = Q6_Q_vcmp_gt_VuwVuw(elim, pm1);
                ok = Q6_Q_vcmp_gtand_QVuwVuw(ok, elim, im1);
                HVX_Vector bad = Q6_V_vmux_QVV(ok, Q6_V_vzero(), one);
                allfast = (moe_hor_or(bad) == 0);
            } else {
                allfast = 1;
                for (int k = 0; k < bn; k++) {
                    uint32_t pk = peaks[k], ib = invvals[k];
                    uint32_t pke = pk & 0x7f800000u, ibe = ib & 0x7f800000u;
                    if (!(pke && pke != 0x7f800000u && ibe && ibe != 0x7f800000u))
                        allfast = 0;
                }
            }
            if (allfast) {
                uint32_t scalevals[32] __attribute__((aligned(128)));
                uint32_t rawsum[32] __attribute__((aligned(128)));
                uint32_t sumvals[32] __attribute__((aligned(128)));
                *(HVX_Vector *)scalevals = moe_half_vec(dbits);
                HVX_VectorPred qnear = Q6_Q_vsetq_R(0);
                int k8 = 0;
                for (; k8 + 8 <= bn; k8 += 8) {
                    uint32_t ib0 = invvals[k8+0], db0 = dvals[k8+0];
                    uint32_t ib1 = invvals[k8+1], db1 = dvals[k8+1];
                    uint32_t ib2 = invvals[k8+2], db2 = dvals[k8+2];
                    uint32_t ib3 = invvals[k8+3], db3 = dvals[k8+3];
                    uint32_t ib4 = invvals[k8+4], db4 = dvals[k8+4];
                    uint32_t ib5 = invvals[k8+5], db5 = dvals[k8+5];
                    uint32_t ib6 = invvals[k8+6], db6 = dvals[k8+6];
                    uint32_t ib7 = invvals[k8+7], db7 = dvals[k8+7];
                    struct moe_block *D0 = &qb[k8+0];
                    struct moe_block *D1 = &qb[k8+1];
                    struct moe_block *D2 = &qb[k8+2];
                    struct moe_block *D3 = &qb[k8+3];
                    struct moe_block *D4 = &qb[k8+4];
                    struct moe_block *D5 = &qb[k8+5];
                    struct moe_block *D6 = &qb[k8+6];
                    struct moe_block *D7 = &qb[k8+7];
                    HVX_Vector x0 = *(const HVX_Vector *)(xp + (k8+0) * 32);
                    HVX_Vector x1 = *(const HVX_Vector *)(xp + (k8+1) * 32);
                    HVX_Vector x2 = *(const HVX_Vector *)(xp + (k8+2) * 32);
                    HVX_Vector x3 = *(const HVX_Vector *)(xp + (k8+3) * 32);
                    HVX_Vector x4 = *(const HVX_Vector *)(xp + (k8+4) * 32);
                    HVX_Vector x5 = *(const HVX_Vector *)(xp + (k8+5) * 32);
                    HVX_Vector x6 = *(const HVX_Vector *)(xp + (k8+6) * 32);
                    HVX_Vector x7 = *(const HVX_Vector *)(xp + (k8+7) * 32);
                    HVX_Vector h0 = moe_quant_pack8(x0, ib0, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h1 = moe_quant_pack8(x1, ib1, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h2 = moe_quant_pack8(x2, ib2, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h3 = moe_quant_pack8(x3, ib3, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h4 = moe_quant_pack8(x4, ib4, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h5 = moe_quant_pack8(x5, ib5, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h6 = moe_quant_pack8(x6, ib6, signmask, halfbits, absmask, nearth, &qnear);
                    HVX_Vector h7 = moe_quant_pack8(x7, ib7, signmask, halfbits, absmask, nearth, &qnear);
                    if (((uintptr_t)qb & 127) == 0) {
                        HVX_Vector q01 = Q6_Vb_vpacke_VhVh(h1, h0);
                        HVX_Vector q23 = Q6_Vb_vpacke_VhVh(h3, h2);
                        HVX_Vector q45 = Q6_Vb_vpacke_VhVh(h5, h4);
                        HVX_Vector q67 = Q6_Vb_vpacke_VhVh(h7, h6);
                        *(HVX_Vector *)(void *)D0->x = q01;
                        *(HVX_Vector *)(void *)D2->x = q23;
                        *(HVX_Vector *)(void *)D4->x = q45;
                        *(HVX_Vector *)(void *)D6->x = q67;
                        HVX_Vector s01 = Q6_Vw_vrmpy_VbVb(q01, onesb);
                        HVX_Vector s23 = Q6_Vw_vrmpy_VbVb(q23, onesb);
                        HVX_Vector s45 = Q6_Vw_vrmpy_VbVb(q45, onesb);
                        HVX_Vector s67 = Q6_Vw_vrmpy_VbVb(q67, onesb);
                        HVX_Vector e01 = Q6_Vw_vadd_VwVw(s01, Q6_V_vror_VR(s01, 4));
                        HVX_Vector e23 = Q6_Vw_vadd_VwVw(s23, Q6_V_vror_VR(s23, 4));
                        HVX_Vector e45 = Q6_Vw_vadd_VwVw(s45, Q6_V_vror_VR(s45, 4));
                        HVX_Vector e67 = Q6_Vw_vadd_VwVw(s67, Q6_V_vror_VR(s67, 4));
                        HVX_Vector f01 = Q6_Vw_vadd_VwVw(e01, Q6_V_vror_VR(e01, 8));
                        HVX_Vector f23 = Q6_Vw_vadd_VwVw(e23, Q6_V_vror_VR(e23, 8));
                        HVX_Vector f45 = Q6_Vw_vadd_VwVw(e45, Q6_V_vror_VR(e45, 8));
                        HVX_Vector f67 = Q6_Vw_vadd_VwVw(e67, Q6_V_vror_VR(e67, 8));
                        int s0a = Q6_R_vextract_VR(f01, 0), s0b = Q6_R_vextract_VR(f01, 16);
                        int s1a = Q6_R_vextract_VR(f01, 64), s1b = Q6_R_vextract_VR(f01, 80);
                        int s2a = Q6_R_vextract_VR(f23, 0), s2b = Q6_R_vextract_VR(f23, 16);
                        int s3a = Q6_R_vextract_VR(f23, 64), s3b = Q6_R_vextract_VR(f23, 80);
                        int s4a = Q6_R_vextract_VR(f45, 0), s4b = Q6_R_vextract_VR(f45, 16);
                        int s5a = Q6_R_vextract_VR(f45, 64), s5b = Q6_R_vextract_VR(f45, 80);
                        int s6a = Q6_R_vextract_VR(f67, 0), s6b = Q6_R_vextract_VR(f67, 16);
                        int s7a = Q6_R_vextract_VR(f67, 64), s7b = Q6_R_vextract_VR(f67, 80);
                        moe_store_bias(D0, -32 * s0a, -32 * s0b);
                        moe_store_bias(D1, -32 * s1a, -32 * s1b);
                        moe_store_bias(D2, -32 * s2a, -32 * s2b);
                        moe_store_bias(D3, -32 * s3a, -32 * s3b);
                        moe_store_bias(D4, -32 * s4a, -32 * s4b);
                        moe_store_bias(D5, -32 * s5a, -32 * s5b);
                        moe_store_bias(D6, -32 * s6a, -32 * s6b);
                        moe_store_bias(D7, -32 * s7a, -32 * s7b);
                        { union { uint32_t u; float f; } qq = { db0 };
                          rawsum[k8+0] = f32_bits(qq.f * (float)(s0a + s0b)); }
                        { union { uint32_t u; float f; } qq = { db1 };
                          rawsum[k8+1] = f32_bits(qq.f * (float)(s1a + s1b)); }
                        { union { uint32_t u; float f; } qq = { db2 };
                          rawsum[k8+2] = f32_bits(qq.f * (float)(s2a + s2b)); }
                        { union { uint32_t u; float f; } qq = { db3 };
                          rawsum[k8+3] = f32_bits(qq.f * (float)(s3a + s3b)); }
                        { union { uint32_t u; float f; } qq = { db4 };
                          rawsum[k8+4] = f32_bits(qq.f * (float)(s4a + s4b)); }
                        { union { uint32_t u; float f; } qq = { db5 };
                          rawsum[k8+5] = f32_bits(qq.f * (float)(s5a + s5b)); }
                        { union { uint32_t u; float f; } qq = { db6 };
                          rawsum[k8+6] = f32_bits(qq.f * (float)(s6a + s6b)); }
                        { union { uint32_t u; float f; } qq = { db7 };
                          rawsum[k8+7] = f32_bits(qq.f * (float)(s7a + s7b)); }
                    } else {
                        HVX_Vector p0 = Q6_Vb_vpacke_VhVh(h0, h0);
                        HVX_Vector p1 = Q6_Vb_vpacke_VhVh(h1, h1);
                        HVX_Vector p2 = Q6_Vb_vpacke_VhVh(h2, h2);
                        HVX_Vector p3 = Q6_Vb_vpacke_VhVh(h3, h3);
                        HVX_Vector p4 = Q6_Vb_vpacke_VhVh(h4, h4);
                        HVX_Vector p5 = Q6_Vb_vpacke_VhVh(h5, h5);
                        HVX_Vector p6 = Q6_Vb_vpacke_VhVh(h6, h6);
                        HVX_Vector p7 = Q6_Vb_vpacke_VhVh(h7, h7);
                        moe_store_x(D0, p0); moe_store_x(D1, p1);
                        moe_store_x(D2, p2); moe_store_x(D3, p3);
                        moe_store_x(D4, p4); moe_store_x(D5, p5);
                        moe_store_x(D6, p6); moe_store_x(D7, p7);
                        HVX_Vector s0 = Q6_Vw_vrmpy_VbVb(p0, onesb);
                        HVX_Vector s1 = Q6_Vw_vrmpy_VbVb(p1, onesb);
                        HVX_Vector s2 = Q6_Vw_vrmpy_VbVb(p2, onesb);
                        HVX_Vector s3 = Q6_Vw_vrmpy_VbVb(p3, onesb);
                        HVX_Vector s4 = Q6_Vw_vrmpy_VbVb(p4, onesb);
                        HVX_Vector s5 = Q6_Vw_vrmpy_VbVb(p5, onesb);
                        HVX_Vector s6 = Q6_Vw_vrmpy_VbVb(p6, onesb);
                        HVX_Vector s7 = Q6_Vw_vrmpy_VbVb(p7, onesb);
                        HVX_Vector e0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 4));
                        HVX_Vector e1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 4));
                        HVX_Vector e2 = Q6_Vw_vadd_VwVw(s2, Q6_V_vror_VR(s2, 4));
                        HVX_Vector e3 = Q6_Vw_vadd_VwVw(s3, Q6_V_vror_VR(s3, 4));
                        HVX_Vector e4 = Q6_Vw_vadd_VwVw(s4, Q6_V_vror_VR(s4, 4));
                        HVX_Vector e5 = Q6_Vw_vadd_VwVw(s5, Q6_V_vror_VR(s5, 4));
                        HVX_Vector e6 = Q6_Vw_vadd_VwVw(s6, Q6_V_vror_VR(s6, 4));
                        HVX_Vector e7 = Q6_Vw_vadd_VwVw(s7, Q6_V_vror_VR(s7, 4));
                        HVX_Vector f0 = Q6_Vw_vadd_VwVw(e0, Q6_V_vror_VR(e0, 8));
                        HVX_Vector f1 = Q6_Vw_vadd_VwVw(e1, Q6_V_vror_VR(e1, 8));
                        HVX_Vector f2 = Q6_Vw_vadd_VwVw(e2, Q6_V_vror_VR(e2, 8));
                        HVX_Vector f3 = Q6_Vw_vadd_VwVw(e3, Q6_V_vror_VR(e3, 8));
                        HVX_Vector f4 = Q6_Vw_vadd_VwVw(e4, Q6_V_vror_VR(e4, 8));
                        HVX_Vector f5 = Q6_Vw_vadd_VwVw(e5, Q6_V_vror_VR(e5, 8));
                        HVX_Vector f6 = Q6_Vw_vadd_VwVw(e6, Q6_V_vror_VR(e6, 8));
                        HVX_Vector f7 = Q6_Vw_vadd_VwVw(e7, Q6_V_vror_VR(e7, 8));
                        int s0a = Q6_R_vextract_VR(f0, 0), s0b = Q6_R_vextract_VR(f0, 16);
                        int s1a = Q6_R_vextract_VR(f1, 0), s1b = Q6_R_vextract_VR(f1, 16);
                        int s2a = Q6_R_vextract_VR(f2, 0), s2b = Q6_R_vextract_VR(f2, 16);
                        int s3a = Q6_R_vextract_VR(f3, 0), s3b = Q6_R_vextract_VR(f3, 16);
                        int s4a = Q6_R_vextract_VR(f4, 0), s4b = Q6_R_vextract_VR(f4, 16);
                        int s5a = Q6_R_vextract_VR(f5, 0), s5b = Q6_R_vextract_VR(f5, 16);
                        int s6a = Q6_R_vextract_VR(f6, 0), s6b = Q6_R_vextract_VR(f6, 16);
                        int s7a = Q6_R_vextract_VR(f7, 0), s7b = Q6_R_vextract_VR(f7, 16);
                        moe_store_bias(D0, -32 * s0a, -32 * s0b);
                        moe_store_bias(D1, -32 * s1a, -32 * s1b);
                        moe_store_bias(D2, -32 * s2a, -32 * s2b);
                        moe_store_bias(D3, -32 * s3a, -32 * s3b);
                        moe_store_bias(D4, -32 * s4a, -32 * s4b);
                        moe_store_bias(D5, -32 * s5a, -32 * s5b);
                        moe_store_bias(D6, -32 * s6a, -32 * s6b);
                        moe_store_bias(D7, -32 * s7a, -32 * s7b);
                        { union { uint32_t u; float f; } qq = { db0 };
                          rawsum[k8+0] = f32_bits(qq.f * (float)(s0a + s0b)); }
                        { union { uint32_t u; float f; } qq = { db1 };
                          rawsum[k8+1] = f32_bits(qq.f * (float)(s1a + s1b)); }
                        { union { uint32_t u; float f; } qq = { db2 };
                          rawsum[k8+2] = f32_bits(qq.f * (float)(s2a + s2b)); }
                        { union { uint32_t u; float f; } qq = { db3 };
                          rawsum[k8+3] = f32_bits(qq.f * (float)(s3a + s3b)); }
                        { union { uint32_t u; float f; } qq = { db4 };
                          rawsum[k8+4] = f32_bits(qq.f * (float)(s4a + s4b)); }
                        { union { uint32_t u; float f; } qq = { db5 };
                          rawsum[k8+5] = f32_bits(qq.f * (float)(s5a + s5b)); }
                        { union { uint32_t u; float f; } qq = { db6 };
                          rawsum[k8+6] = f32_bits(qq.f * (float)(s6a + s6b)); }
                        { union { uint32_t u; float f; } qq = { db7 };
                          rawsum[k8+7] = f32_bits(qq.f * (float)(s7a + s7b)); }
                    }
                }
#pragma clang loop unroll(disable)
                for (int k = k8; k < bn; k++) {
                    uint32_t db = dvals[k], ib = invvals[k];
                    struct moe_block *dest = &qb[k];
                    HVX_Vector xb = *(const HVX_Vector *)(xp + k * 32);
                    HVX_Vector h = moe_quant_pack8(xb, ib, signmask, halfbits,
                                                    absmask, nearth, &qnear);
                    HVX_Vector p8 = Q6_Vb_vpacke_VhVh(h, h);
                    moe_store_x(dest, p8);
                    HVX_Vector s = Q6_Vw_vrmpy_VbVb(p8, onesb);
                    HVX_Vector a1 = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
                    HVX_Vector b1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 8));
                    int sum0 = Q6_R_vextract_VR(b1, 0);
                    int sum1 = Q6_R_vextract_VR(b1, 16);
                    moe_store_bias(dest, -32 * sum0, -32 * sum1);
                    union { uint32_t u; float f; } df = { db };
                    rawsum[k] = f32_bits(df.f * (float)(sum0 + sum1));
                }
                for (int k = bn; k < 32; k++) rawsum[k] = 0;
                HVX_Vector rb = *(const HVX_Vector *)rawsum;
                *(HVX_Vector *)sumvals = moe_half_vec(rb);
                HVX_Vector sublim = Q6_V_vsplat_R(0x387fffff);
                HVX_VectorPred qsub = Q6_Q_vcmp_gt_VuwVuw(sublim,
                    Q6_Vw_vsub_VwVw(Q6_V_vand_VV(dbits, absmask), one));
                qsub = Q6_Q_vcmp_gtor_QVuwVuw(qsub, sublim,
                    Q6_Vw_vsub_VwVw(Q6_V_vand_VV(rb, absmask), one));
                HVX_Vector vn = Q6_V_vmux_QVV(qnear, one, Q6_V_vzero());
                HVX_Vector vs = Q6_V_vmux_QVV(qsub, Q6_V_vsplat_R(2), Q6_V_vzero());
                unsigned rare = moe_hor_or(Q6_V_vor_VV(vn, vs));
                int any_near = (rare & 1u) != 0;
                if (rare & 2u) {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < bn; k++) {
                        union { uint32_t u; float f; } du = { dvals[k] };
                        union { uint32_t u; float f; } su = { rawsum[k] };
                        scalevals[k] = f32_bits(moe_half(du.f));
                        sumvals[k] = f32_bits(moe_half(su.f));
                    }
                }
                if (bn == 32) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 32; k += 8) {
                        moe_store_scale_sum(&qb[k + 0], scalevals[k + 0], sumvals[k + 0]);
                        moe_store_scale_sum(&qb[k + 1], scalevals[k + 1], sumvals[k + 1]);
                        moe_store_scale_sum(&qb[k + 2], scalevals[k + 2], sumvals[k + 2]);
                        moe_store_scale_sum(&qb[k + 3], scalevals[k + 3], sumvals[k + 3]);
                        moe_store_scale_sum(&qb[k + 4], scalevals[k + 4], sumvals[k + 4]);
                        moe_store_scale_sum(&qb[k + 5], scalevals[k + 5], sumvals[k + 5]);
                        moe_store_scale_sum(&qb[k + 6], scalevals[k + 6], sumvals[k + 6]);
                        moe_store_scale_sum(&qb[k + 7], scalevals[k + 7], sumvals[k + 7]);
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < bn; k++)
                        moe_store_scale_sum(&qb[k], scalevals[k], sumvals[k]);
                }
                if (any_near) {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < bn; k++) {
                        uint32_t ib = invvals[k];
                        HVX_Vector xb = *(const HVX_Vector *)(xp + k * 32);
                        HVX_Vector vf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xb,
                            Q6_V_vsplat_R((int32_t)ib)));
                        HVX_Vector bias = Q6_V_vor_VV(Q6_V_vand_VV(vf, signmask), halfbits);
                        HVX_Vector a = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(vf, bias)));
                        HVX_Vector res = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vsub_VsfVsf(vf, Q6_Vsf_equals_Vw(a)));
                        HVX_VectorPred pr = Q6_Q_vcmp_gt_VuwVuw(
                            Q6_V_vand_VV(res, absmask), nearth);
                        HVX_Vector nv = Q6_V_vmux_QVV(pr, one, Q6_V_vzero());
                        int near = moe_hor_or(nv) != 0;
                        nearvals[k] = near;
                        if (near)
                            moe_quant_block_scalar(xp + k * 32, &qb[k], peaks[k]);
                    }
                }
                if (weights) {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < bn; k++) {
                        int need = any_near && nearvals[k];
                        if (!need) {
                            union { uint32_t u; float f; } du = { dvals[k] };
                            int sum = -(qb[k].bias[0] + qb[k].bias[1]) >> 5;
                            need = moe_near_half(du.f) ||
                                   moe_near_half(du.f * (float)sum);
                        }
                        if (need)
                            moe_quant_weight_block(xp + k * 32, &qb[k],
                                                   first + done + k, weights,
                                                   shared, limit);
                    }
                }
            } else {
                for (int k = 0; k < bn; k++) {
                    uint32_t pk = peaks[k], db = dvals[k], ib = invvals[k];
                    uint32_t pke = pk & 0x7f800000u, ibe = ib & 0x7f800000u;
                    struct moe_block *dest = &qb[k];
                    nearvals[k] = 0;
                    int fast = pke && pke != 0x7f800000u &&
                               ibe && ibe != 0x7f800000u;
                    if (fast) {
                        HVX_Vector xb = *(const HVX_Vector *)(xp + k * 32);
                        HVX_Vector vf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xb,
                            Q6_V_vsplat_R((int32_t)ib)));
                        HVX_Vector bias = Q6_V_vor_VV(Q6_V_vand_VV(vf, signmask), halfbits);
                        HVX_Vector a = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(vf, bias)));
                        nearvals[k] = moe_near_vec(vf, a, absmask, nearth, one);
                        if (!nearvals[k]) {
                            HVX_Vector p16 = Q6_Vh_vpacke_VwVw(a, a);
                            HVX_Vector p8 = Q6_Vb_vpacke_VhVh(p16, p16);
                            union { HVX_Vector v; uint64_t q[16]; } pack;
                            pack.v = p8;
                            __builtin_memcpy(dest->x, &pack.q[0], 32);
                            HVX_Vector s = Q6_Vw_vrmpy_VbVb(p8, onesb);
                            HVX_Vector a1 = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
                            HVX_Vector b1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 8));
                            int sum0 = Q6_R_vextract_VR(b1, 0);
                            int sum1 = Q6_R_vextract_VR(b1, 16);
                            dest->bias[0] = -32 * sum0;
                            dest->bias[1] = -32 * sum1;
                            union { uint32_t u; float f; } df = { db };
                            dest->sum = moe_half(df.f * (float)(sum0 + sum1));
                            dest->scale = moe_half(df.f);
                            continue;
                        }
                    }
                    union { uint32_t u; float f; } pku = { pk };
                    float d = pku.f / 127.f, inv = d > 0 ? 1.f / d : 0;
                    union { HVX_Vector v; float f[32]; } tmp;
                    tmp.v = *(const HVX_Vector *)(xp + k * 32);
                    int sums[2] = {0, 0};
                    for (int kk = 0; kk < 32; kk++) {
                        float v = tmp.f[kk] * inv;
                        int aa = (int)((v + 12582912.f) - 12582912.f);
                        ((int8_t *)dest->x)[kk] = (int8_t)aa;
                        sums[kk / 16] += aa;
                    }
                    dest->bias[0] = -32 * sums[0];
                    dest->bias[1] = -32 * sums[1];
                    dest->sum = moe_half(d * (float)(sums[0] + sums[1]));
                    dest->scale = moe_half(d);
                }
                if (weights) {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < bn; k++) {
                        uint32_t pk = peaks[k], ib = invvals[k];
                        uint32_t pke = pk & 0x7f800000u, ibe = ib & 0x7f800000u;
                        int need = nearvals[k] ||
                            !(pke && pke != 0x7f800000u &&
                              ibe && ibe != 0x7f800000u);
                        if (!need) {
                            union { uint32_t u; float f; } du = { dvals[k] };
                            int sum = -(qb[k].bias[0] + qb[k].bias[1]) >> 5;
                            need = moe_near_half(du.f) ||
                                   moe_near_half(du.f * (float)sum);
                        }
                        if (need)
                            moe_quant_weight_block(xp + k * 32, &qb[k],
                                                   first + done + k, weights,
                                                   shared, limit);
                    }
                }
            }
            xp += bn * 32;
            qb += bn;
            done += bn;
        }
        return;
    }
    for (int j=first; j<first+n; ++j, x+=32, ++q) {
        HVX_Vector block=*(const HVX_Vector *)x;
        HVX_Vector peak=Q6_V_vand_VV(block,Q6_V_vsplat_R(0x7fffffff));
#pragma clang loop unroll(full)
        for (int r=64;r>=4;r>>=1)
            peak=Q6_Vw_vmax_VwVw(peak,Q6_V_vror_VR(peak,r));
        union { HVX_Vector v; float f[32]; int32_t w[32]; } tmp;
        tmp.v=peak;
        float d=tmp.f[0]/127.f, inv=d>0 ? 1.f/d : 0;
        tmp.v=block;
        int sums[2];
        int retry=0;
again:
        sums[0]=sums[1]=0;
        int near=-1;
#pragma clang loop unroll(disable)
        for (int k=0;k<32;k++) {
            float v=tmp.f[k]*inv;
            int a=(int)((v+12582912.f)-12582912.f);
            ((int8_t *)q->x)[k]=(int8_t)a;
            sums[k/16]+=a;
            if (!prepare && (f32_bits(v-a)&0x7fffffffu)>f32_bits(0.49997f)) near=k;
        }
        if (weights && !retry && (near>=0 || moe_near_half(d) ||
                                    moe_near_half(d*(sums[0]+sums[1])))) {
            int imax=0;
            for (int k=1;k<32;k++)
                if ((tmp.w[k]&0x7fffffff)>(tmp.w[imax]&0x7fffffff)) imax=k;
            tmp.f[imax]=moe_refine(weights,j*32+imax,shared,limit);
            if (near>=0 && near!=imax) tmp.f[near]=moe_refine(weights,j*32+near,shared,limit);
            *(HVX_Vector *)(uintptr_t)x=tmp.v;
            d=(tmp.f[imax]<0 ? -tmp.f[imax] : tmp.f[imax])/127.f;
            inv=d>0 ? 1.f/d : 0;
            retry=1;
            goto again;
        }
        q->bias[0]=-32*sums[0];
        q->bias[1]=-32*sums[1];
        q->sum=moe_half(d*(sums[0]+sums[1]));
        q->scale=moe_half(d);
        if (prepare && j < 64) {
            for (int k=0;k<4;k++)
                kb_dst[j].x_pair[k]=((uint64_t)(uint32_t)q->x[k+4]<<32) | (uint32_t)q->x[k];
            kb_dst[j].bias=-8*(sums[0]+sums[1]);
            kb_dst[j].scale_u32=f32_bits(q->scale);
        }
    }
}

static inline void moe_quant(const float *x, struct moe_block *q, int n, int prepare,
                             const uint8_t *weights, int shared, uint32_t limit) {
    moe_quant_range(x,q,0,n,prepare,weights,shared,limit,NULL);
}

// Hyper-connection low-rank activation: out = unary(in * scale + bias).
// unary is 7 (SIGMOID) or 10 (SILU). n is a multiple of 32; buffers are
// 128-byte aligned in VTCM. Kept compact because .npusr is page-bounded.
__attribute__((noinline))
void ocdsp_hc_activate(const float *in, float *out, uint32_t n,
                       uint32_t scale_bits, uint32_t bias_bits, uint32_t unary) {
    HVX_Vector vs = Q6_V_vsplat_R((int32_t)scale_bits);
    HVX_Vector vb = Q6_V_vsplat_R((int32_t)bias_bits);
    HVX_Vector sign = Q6_V_vsplat_R(0x80000000u);
    HVX_Vector one = Q6_V_vsplat_R(f32_bits(1.f));
    HVX_Vector two = Q6_V_vsplat_R(f32_bits(2.f));
    for (uint32_t i = 0; i < n; i += 32) {
        HVX_Vector x = *(const HVX_Vector *)(in + i);
        HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(x, vs), vb));
        HVX_Vector e = hvx_exp_poly(Q6_V_vxor_VV(v, sign), 1);
        HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one, e));
        HVX_Vector sig = hvx_rcpf_sf(d);
        HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two,
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, sig))));
        sig = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sig, t));
        if (unary == 10)
            sig = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, sig));
        *(HVX_Vector *)(out + i) = sig;
    }
}

// Super-fused hyper-connection helpers: grouped RMSNorm on 4 streams and
// the 4-way sigmoid mix of up and normalized input. Both stay in VTCM.
struct hc_rms_task {
    float *x; const float *w;
    uint32_t n, tid, eps_bits;
};
static void hc_rms_worker(void *arg) {
    const struct hc_rms_task *t = arg;
    uint32_t per = t->n >> 2;
    float *xx = t->x + t->tid * per;
    const float *ww = t->w + t->tid * per;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t i = 0; i < per; i += 32) {
        HVX_Vector v = *(const HVX_Vector *)(xx + i);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v, v));
    }
    union { uint32_t u; float f; } eu = { t->eps_bits };
    float x = hvx_hsum_qf32(acc) * (1.0f / (float)per) + eu.f;
    float s = fast_rsqrtf(x);
    s = s * (1.5f - 0.5f * x * s * s);
    HVX_Vector vs = Q6_V_vsplat_R(f32_bits(s));
    for (uint32_t i = 0; i < per; i += 32) {
        HVX_Vector v = *(const HVX_Vector *)(xx + i);
        HVX_Vector wv = *(const HVX_Vector *)(ww + i);
        HVX_Vector sw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(wv, vs));
        *(HVX_Vector *)(xx + i) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, sw));
    }
}__attribute__((noinline))
void ocdsp_hc_rmsnorm(float *x, const float *w, uint32_t n, uint32_t eps_bits) {
    struct hc_rms_task tasks[4];
    for (int i = 0; i < 4; i++) tasks[i] = (struct hc_rms_task){x, w, n, (uint32_t)i, eps_bits};
    for (int i = 1; i < 4; i++) ocdsp_spawn_worker(i - 1, hc_rms_worker, &tasks[i]);
    hc_rms_worker(&tasks[0]);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
}
struct hc_mix_task {
    const float *up, *xn; float *dst;
    uint32_t ne0, nsum, tid, scale_bits;
};
struct hc_mix_const {
    HVX_Vector one, two, two_q, zero, sign, absmask, twenty, c0;
    HVX_Vector c0p, c1p, c2q;
    HVX_Vector log2e, rcp_magic;
    HVX_Vector c1, c2, c3, c4, c5, c5q;
};
static inline HVX_Vector hc_sigmoid_sf(HVX_Vector g, const struct hc_mix_const *c) {
    HVX_Vector a = Q6_V_vand_VV(g, c->absmask);
    HVX_Vector e_sf = hvx_exp_poly(Q6_V_vxor_VV(a, c->sign), 1);
    HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(c->one, e_sf));
    HVX_Vector rr = hvx_rcpf_sf(d);
    HVX_Vector tr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(c->two,
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, rr))));
    rr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(rr, tr));
    HVX_Vector er = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e_sf, rr));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g, c->zero), rr, er);
}
__attribute__((noinline,section(".kernels")))
static void hc_mix_worker(void *arg) {
    const struct hc_mix_task *t = arg;
    union { uint32_t u; float f; } su = { t->scale_bits };
    HVX_Vector vs = Q6_V_vsplat_R(f32_bits(su.f));
    struct hc_mix_const c;
    c.one = Q6_V_vsplat_R(f32_bits(1.f));
    c.zero = Q6_V_vzero();
    c.two = Q6_V_vsplat_R(f32_bits(2.f));
    c.two_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(f32_bits(2.f)), c.zero);
    c.c0p = Q6_V_vsplat_R(f32_bits(0.9898989898989901f));
    c.c1p = Q6_V_vsplat_R(f32_bits(-0.8080808080808093f));
    c.c2q = Q6_Vqf32_vadd_VsfVsf(
        Q6_V_vsplat_R(f32_bits(0.3232323232323244f)), c.zero);
    c.sign = Q6_V_vsplat_R(0x80000000u);
    c.absmask = Q6_V_vsplat_R(0x7fffffffu);
    c.twenty = Q6_V_vsplat_R(f32_bits(87.f));
    c.c0 = Q6_V_vsplat_R(f32_bits(0.999999944f));
    c.log2e = Q6_V_vsplat_R(f32_bits(1.4426950408889634f));
    c.c1 = Q6_V_vsplat_R(f32_bits(0.693143135f));
    c.c2 = Q6_V_vsplat_R(f32_bits(0.240178956f));
    c.c3 = Q6_V_vsplat_R(f32_bits(0.0552981197f));
    c.c4 = Q6_V_vsplat_R(f32_bits(0.00920918036f));
    c.c5 = Q6_V_vsplat_R(f32_bits(0.000946877029f));
    c.c5q = Q6_Vqf32_vadd_VsfVsf(c.c5, c.zero);
    for (uint32_t j = t->tid * 32; j < t->ne0; j += 128) {
        HVX_Vector acc = c.zero;
        for (uint32_t r = 0; r < t->nsum; r += 4) {
            uint32_t o0 = r * t->ne0 + j;
            uint32_t o1 = o0 + t->ne0;
            uint32_t o2 = o1 + t->ne0;
            uint32_t o3 = o2 + t->ne0;
            HVX_Vector g0 = *(const HVX_Vector *)(t->up + o0);
            HVX_Vector g1 = *(const HVX_Vector *)(t->up + o1);
            HVX_Vector s0 = hc_sigmoid_sf(g0, &c);
            HVX_Vector s1 = hc_sigmoid_sf(g1, &c);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_Vector *)(t->xn + o0), s0));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_Vector *)(t->xn + o1), s1));
            HVX_Vector g2 = *(const HVX_Vector *)(t->up + o2);
            HVX_Vector g3 = *(const HVX_Vector *)(t->up + o3);
            HVX_Vector s2 = hc_sigmoid_sf(g2, &c);
            HVX_Vector s3 = hc_sigmoid_sf(g3, &c);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_Vector *)(t->xn + o2), s2));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_Vector *)(t->xn + o3), s3));
        }
        *(HVX_Vector *)(t->dst + j) = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc), vs));
    }
}__attribute__((noinline))
void ocdsp_hc_mix(const float *up, const float *xn, float *dst,
                  uint32_t ne0, uint32_t nsum, uint32_t scale_bits) {
    struct hc_mix_task tasks[4];
    for (int i = 0; i < 4; i++) tasks[i] = (struct hc_mix_task){up, xn, dst, ne0, nsum, (uint32_t)i, scale_bits};
    for (int i = 1; i < 4; i++) ocdsp_spawn_worker(i - 1, hc_mix_worker, &tasks[i]);
    hc_mix_worker(&tasks[0]);
    for (int i = 0; i < 3; i++) ocdsp_join_worker(i);
}

struct moe_quant_task {
    const HVX_Vector *pair;
    HVX_Vector *tmp;
    const uint8_t *weights;
    uint32_t limit;
    int shared, tid;
    struct moe_block *ydst;
};

static __attribute__((section(".kernels"))) void moe_quant_worker(void *arg) {
    const struct moe_quant_task *t=arg;
    // Keep global block indices for the weight-row correction and q40_kb.
    if (t->pair) {
        int first=t->tid*4;
        struct moe_block *yout = t->ydst ? t->ydst : moe_y;
        q40_swiglu_range(t->pair,t->tmp,t->limit,first,first+4);
        moe_quant_range((const float *)t->tmp,yout,first,4,0,t->weights,t->shared,t->limit,NULL);
    } else {
        // Only MoE needs the fixed-size Q4_0 activation cache.
        int count=t->limit ? t->limit/128 : 16;
        moe_quant_range((const float *)t->tmp,moe_x,t->tid*count,count,!t->limit,NULL,0,0,NULL);
    }
}

static __attribute__((noinline)) void moe_quant_parallel(const HVX_Vector *pair, HVX_Vector *tmp, const uint8_t *weights,
                               int shared, uint32_t limit) {
    struct moe_quant_task tasks[4];
#pragma clang loop unroll(disable)
    for (int i=0;i<4;i++) tasks[i]=(struct moe_quant_task){pair,tmp,weights,limit,shared,i,0};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_quant_worker,&tasks[i]);
    moe_quant_worker(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}

// Multi-token prefill helpers: explicit VTCM activation/quantized buffers.
// Detect whether a pointer lies in uncached VTCM (0x31000000..0x31800000).
static inline int moe_in_vtcm(const void *p) {
    uint32_t v = (uint32_t)(uintptr_t)p;
    return v >= 0x31000000u && v < 0x31800000u;
}
// The vector path below stages scalar-heavy quantized metadata through the
// cached static slots. Reading it with scalar loads directly from uncached
// VTCM is roughly 4x slower on the live DSP.
static struct moe_block moe_pf_q[64] __attribute__((aligned(128)));
static struct q40_kblock moe_pf_kb[64] __attribute__((aligned(128)));
static struct moe_block moe_pf_y[16] __attribute__((aligned(128)));
struct moe_qprep_task { const float *x; struct moe_block *q; struct q40_kblock *kb; int tid, blocks; };
static void moe_qprep_worker(void *arg) {
    const struct moe_qprep_task *t = arg;
    int n = t->blocks / 4;
    moe_quant_range(t->x, t->q, t->tid * n, n, 1, NULL, 0, 0, t->kb);
}
static inline void moe_vcopy(void *dst, const void *src, uint32_t bytes) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    for (uint32_t i = 0; i < bytes / 128u; i++) d[i] = s[i];
    asm volatile("syncht" ::: "memory");
}
void ocdsp_moe_prepare_x(const float *x, struct moe_block *q, struct q40_kblock *kb, uint32_t blocks) {
    struct moe_qprep_task tasks[4];
    if (blocks == 64 && moe_in_vtcm(q) && moe_in_vtcm(kb)) {
        for (int i=0;i<4;i++) tasks[i]=(struct moe_qprep_task){x,moe_pf_q,moe_pf_kb,i,64};
        for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_qprep_worker,&tasks[i]);
        moe_qprep_worker(&tasks[0]);
        for (int i=0;i<3;i++) ocdsp_join_worker(i);
        moe_vcopy(q, moe_pf_q, 4096u);
        moe_vcopy(kb, moe_pf_kb, 2560u);
        return;
    }
    for (int i=0;i<4;i++) tasks[i]=(struct moe_qprep_task){x,q,kb,i,(int)blocks};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_qprep_worker,&tasks[i]);
    moe_qprep_worker(&tasks[0]);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}
void ocdsp_moe_stage_x(uint32_t slot, const void *xsrc, const void *kbsrc) {
    slot &= 3u;
    if (xsrc) moe_vcopy(moe_x_pair[slot], xsrc, 4096u);
    if (kbsrc) moe_vcopy(q40_kb_pair[slot], kbsrc, 2560u);
}
void ocdsp_moe_stage_y(uint32_t slot, const void *ysrc) {
    slot &= 3u;
    moe_vcopy(moe_y_pair[slot], ysrc, 1024u);
}
void ocdsp_moe_activate_x(const HVX_Vector *pair, HVX_Vector *tmp, uint32_t limit,
                          const uint8_t *weights, int shared, struct moe_block *ydst) {
    struct moe_quant_task tasks[4];
    struct moe_block *target = moe_in_vtcm(ydst) ? moe_pf_y : ydst;
#pragma clang loop unroll(disable)
    for (int i=0;i<4;i++) tasks[i]=(struct moe_quant_task){pair,tmp,weights,limit,shared,i,target};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_quant_worker,&tasks[i]);
    moe_quant_worker(&tasks[0]);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
    if (target != ydst) moe_vcopy(ydst, target, 1024u);
}

static inline HVX_Vector moe_add(HVX_Vector a, HVX_Vector b);
static inline HVX_Vector moe_mac(HVX_Vector acc, HVX_Vector x, HVX_Vector y);

static __attribute__((noinline)) HVX_Vector moe_q6k(const HVX_Vector *w, const struct moe_block *x, int blocks, int meta) {
    HVX_Vector acc=Q6_V_vzero();
    for (int b=0;b<blocks;b++,w+=meta+64) {
        for (int j=0;j<16;j++) {
            const struct moe_block *q=&x[b*8+j/2];
            HVX_Vector dot=Q6_V_vsplat_R(q->bias[j&1]);
            for (int k=0;k<4;k++)
                dot=Q6_Vw_vrmpyacc_VwVubRb(dot,w[meta+4*j+k],q->x[4*(j&1)+k]);
            HVX_Vector d=w[j];
            if (meta==5) {
                HVX_Vector sc=Q6_Vw_vasl_VwR(w[1+j/4],24-8*(j&3));
                d=moe_mul(w[0],Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(sc,24)));
            }
            HVX_Vector scale=moe_mul(d,moe_splat(q->scale));
            acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_Vqf32_vmpy_VsfVsf(scale,Q6_Vsf_equals_Vw(dot)));
        }
    }
    return Q6_Vsf_equals_Vqf32(acc);
}

static __attribute__((noinline)) void moe_down4_multi(
        const HVX_Vector * restrict w0, const struct moe_block * restrict q0,
        int blocks, int groups, int tid, HVX_Vector * restrict out) {
    const HVX_Vector nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector byte   = Q6_V_vsplat_R(255);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    for (int gi = tid; gi < groups; gi += 4) {
      const HVX_Vector * restrict w = w0 + gi * 37 * blocks;
      const struct moe_block * restrict q = q0;
      HVX_Vector acc = Q6_V_vzero();
      for (int b = 0; b < blocks; ++b, w += 37, q += 8) {
        HVX_VectorPair h = Q6_Wqf32_vmpy_VhfVhf(w[0], one_hf);
        HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(h));
        HVX_Vector m = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(h));
        HVX_Vector acc_d = Q6_V_vzero();
        HVX_Vector acc_m = Q6_V_vzero();

#pragma clang loop unroll(disable)
        for (int j = 0; j < 8; j += 2) {
            HVX_Vector dot_lo = Q6_V_vzero();
            HVX_Vector dot_hi = Q6_V_vzero();
            const HVX_Vector * restrict wp = w + 5 + j * 4;
            const int32_t * restrict x0 = q[j].x;
            const int32_t * restrict x1 = q[j + 1].x;

#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                HVX_Vector v = wp[k];
                dot_lo = Q6_Vw_vrmpyacc_VwVubRb(dot_lo, Q6_V_vand_VV(v, nibble), x0[k]);
                dot_hi = Q6_Vw_vrmpyacc_VwVubRb(dot_hi, Q6_Vub_vlsr_VubR(v, 4), x1[k]);
            }

            int lane = j & 3;
            HVX_Vector m0 = w[1 + lane];
            HVX_Vector m1 = w[2 + lane];
            if (j >= 4) {
                m0 = Q6_Vuw_vlsr_VuwR(m0, 16);
                m1 = Q6_Vuw_vlsr_VuwR(m1, 16);
            }
            HVX_Vector sc0 = Q6_V_vand_VV(m0, byte);
            HVX_Vector mn0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m0, 8), byte);
            HVX_Vector sc1 = Q6_V_vand_VV(m1, byte);
            HVX_Vector mn1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m1, 8), byte);

            HVX_Vector sd0 = Q6_Vw_vmpyie_VwVuh(dot_lo, sc0);
            HVX_Vector sd1 = Q6_Vw_vmpyie_VwVuh(dot_hi, sc1);
            acc_d = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd0), moe_splat(q[j].scale)));
            acc_d = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd1), moe_splat(q[j + 1].scale)));
            acc_m = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn0), moe_splat(q[j].sum)));
            acc_m = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn1), moe_splat(q[j + 1].sum)));
        }
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc,
            Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(d, Q6_Vsf_equals_Vqf32(acc_d)),
                Q6_Vqf32_vmpy_VsfVsf(m, Q6_Vsf_equals_Vqf32(acc_m))));
      }
      out[gi] = Q6_Vsf_equals_Vqf32(acc);
    }
}

// Dual-token Q4_K kernels: every weight vector and nibble unpack is shared;
// each token keeps the single-token operation order bit for bit.
static __attribute__((noinline)) void moe_down4_multi_n2(
        const HVX_Vector * restrict w0,
        const struct moe_block * restrict q0,
        const struct moe_block * restrict q1,
        int blocks, int groups, int tid,
        HVX_Vector * restrict out0, HVX_Vector * restrict out1) {
    const HVX_Vector nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector byte   = Q6_V_vsplat_R(255);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    for (int gi = tid; gi < groups; gi += 4) {
      const HVX_Vector * restrict w = w0 + gi * 37 * blocks;
      const struct moe_block * restrict qb = q0;
      const struct moe_block * restrict qc = q1;
      HVX_Vector acc0 = Q6_V_vzero();
      HVX_Vector acc1 = Q6_V_vzero();
      for (int b = 0; b < blocks; ++b, w += 37, qb += 8, qc += 8) {
        HVX_VectorPair h = Q6_Wqf32_vmpy_VhfVhf(w[0], one_hf);
        HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(h));
        HVX_Vector m = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(h));
        HVX_Vector acc_d0 = Q6_V_vzero();
        HVX_Vector acc_m0 = Q6_V_vzero();
        HVX_Vector acc_d1 = Q6_V_vzero();
        HVX_Vector acc_m1 = Q6_V_vzero();

#pragma clang loop unroll(disable)
        for (int j = 0; j < 8; j += 2) {
            HVX_Vector dot_lo0 = Q6_V_vzero();
            HVX_Vector dot_hi0 = Q6_V_vzero();
            HVX_Vector dot_lo1 = Q6_V_vzero();
            HVX_Vector dot_hi1 = Q6_V_vzero();
            const HVX_Vector * restrict wp = w + 5 + j * 4;
            const int32_t * restrict a0 = qb[j].x;
            const int32_t * restrict a1 = qb[j + 1].x;
            const int32_t * restrict b0 = qc[j].x;
            const int32_t * restrict b1 = qc[j + 1].x;

#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                HVX_Vector v = wp[k];
                HVX_Vector lo = Q6_V_vand_VV(v, nibble);
                HVX_Vector hi = Q6_Vub_vlsr_VubR(v, 4);
                dot_lo0 = Q6_Vw_vrmpyacc_VwVubRb(dot_lo0, lo, a0[k]);
                dot_hi0 = Q6_Vw_vrmpyacc_VwVubRb(dot_hi0, hi, a1[k]);
                dot_lo1 = Q6_Vw_vrmpyacc_VwVubRb(dot_lo1, lo, b0[k]);
                dot_hi1 = Q6_Vw_vrmpyacc_VwVubRb(dot_hi1, hi, b1[k]);
            }

            int lane = j & 3;
            HVX_Vector m0 = w[1 + lane];
            HVX_Vector m1 = w[2 + lane];
            if (j >= 4) {
                m0 = Q6_Vuw_vlsr_VuwR(m0, 16);
                m1 = Q6_Vuw_vlsr_VuwR(m1, 16);
            }
            HVX_Vector sc0 = Q6_V_vand_VV(m0, byte);
            HVX_Vector mn0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m0, 8), byte);
            HVX_Vector sc1 = Q6_V_vand_VV(m1, byte);
            HVX_Vector mn1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m1, 8), byte);

            HVX_Vector sd00 = Q6_Vw_vmpyie_VwVuh(dot_lo0, sc0);
            HVX_Vector sd10 = Q6_Vw_vmpyie_VwVuh(dot_hi0, sc1);
            acc_d0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd00), moe_splat(qb[j].scale)));
            acc_d0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd10), moe_splat(qb[j + 1].scale)));
            acc_m0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn0), moe_splat(qb[j].sum)));
            acc_m0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn1), moe_splat(qb[j + 1].sum)));

            HVX_Vector sd01 = Q6_Vw_vmpyie_VwVuh(dot_lo1, sc0);
            HVX_Vector sd11 = Q6_Vw_vmpyie_VwVuh(dot_hi1, sc1);
            acc_d1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd01), moe_splat(qc[j].scale)));
            acc_d1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_d1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sd11), moe_splat(qc[j + 1].scale)));
            acc_m1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn0), moe_splat(qc[j].sum)));
            acc_m1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc_m1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mn1), moe_splat(qc[j + 1].sum)));
        }
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0,
            Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(d, Q6_Vsf_equals_Vqf32(acc_d0)),
                Q6_Vqf32_vmpy_VsfVsf(m, Q6_Vsf_equals_Vqf32(acc_m0))));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1,
            Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(d, Q6_Vsf_equals_Vqf32(acc_d1)),
                Q6_Vqf32_vmpy_VsfVsf(m, Q6_Vsf_equals_Vqf32(acc_m1))));
      }
      out0[gi] = Q6_Vsf_equals_Vqf32(acc0);
      out1[gi] = Q6_Vsf_equals_Vqf32(acc1);
    }
}

static __attribute__((noinline)) void moe_q6k_53_multi_n2(
        const HVX_Vector * restrict w0,
        const struct moe_block * restrict q0,
        const struct moe_block * restrict q1,
        int blocks, int groups, int tid,
        HVX_Vector * restrict out0, HVX_Vector * restrict out1) {
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector m30 = Q6_V_vsplat_R(0x30303030);
    for (int gi = tid; gi < groups; gi += 4) {
      const HVX_Vector * restrict w = w0 + gi * 53 * blocks;
      const struct moe_block * restrict xa = q0;
      const struct moe_block * restrict xb = q1;
      HVX_Vector acc0 = Q6_V_vzero();
      HVX_Vector acc1 = Q6_V_vzero();
      for (int b = 0; b < blocks; ++b, w += 53, xa += 8, xb += 8) {
        HVX_Vector d_row = w[0];
        HVX_Vector blk0 = Q6_V_vzero();
        HVX_Vector blk1 = Q6_V_vzero();

#pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const struct moe_block *qa0 = &xa[2 * g];
            const struct moe_block *qa1 = &xa[2 * g + 1];
            const struct moe_block *qb0 = &xb[2 * g];
            const struct moe_block *qb1 = &xb[2 * g + 1];

            HVX_Vector d0a = Q6_V_vsplat_R(qa0->bias[0]);
            HVX_Vector d1a = Q6_V_vsplat_R(qa0->bias[1]);
            HVX_Vector d2a = Q6_V_vsplat_R(qa1->bias[0]);
            HVX_Vector d3a = Q6_V_vsplat_R(qa1->bias[1]);
            HVX_Vector d0b = Q6_V_vsplat_R(qb0->bias[0]);
            HVX_Vector d1b = Q6_V_vsplat_R(qb0->bias[1]);
            HVX_Vector d2b = Q6_V_vsplat_R(qb1->bias[0]);
            HVX_Vector d3b = Q6_V_vsplat_R(qb1->bias[1]);

            const HVX_Vector * restrict ql0_p = w + 5 + g * 8;
            const HVX_Vector * restrict ql1_p = w + 9 + g * 8;
            const HVX_Vector * restrict qh_p  = w + 37 + g * 4;

#pragma clang loop unroll(disable)
            for (int k = 0; k < 4; ++k) {
                HVX_Vector ql0 = ql0_p[k];
                HVX_Vector ql1 = ql1_p[k];
                HVX_Vector qh  = qh_p[k];

                // Bit-exact byte isolation: halfword shift bleed lands outside 0x30 mask.
                HVX_Vector v0 = Q6_V_vor_VV(Q6_V_vand_VV(ql0, m0f),
                                            Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 4), m30));
                HVX_Vector v1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql0, 4),
                                            Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 2), m30));
                HVX_Vector v2 = Q6_V_vor_VV(Q6_V_vand_VV(ql1, m0f),
                                            Q6_V_vand_VV(qh, m30));
                HVX_Vector v3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql1, 4),
                                            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh, 2), m30));

                d0a = Q6_Vw_vrmpyacc_VwVubRb(d0a, v0, qa0->x[k]);
                d1a = Q6_Vw_vrmpyacc_VwVubRb(d1a, v1, qa0->x[4 + k]);
                d2a = Q6_Vw_vrmpyacc_VwVubRb(d2a, v2, qa1->x[k]);
                d3a = Q6_Vw_vrmpyacc_VwVubRb(d3a, v3, qa1->x[4 + k]);
                d0b = Q6_Vw_vrmpyacc_VwVubRb(d0b, v0, qb0->x[k]);
                d1b = Q6_Vw_vrmpyacc_VwVubRb(d1b, v1, qb0->x[4 + k]);
                d2b = Q6_Vw_vrmpyacc_VwVubRb(d2b, v2, qb1->x[k]);
                d3b = Q6_Vw_vrmpyacc_VwVubRb(d3b, v3, qb1->x[4 + k]);
            }

            HVX_Vector sc_pack = w[1 + g];
            HVX_Vector s0 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 24), 24);
            HVX_Vector s1 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 16), 24);
            HVX_Vector s2 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 8), 24);
            HVX_Vector s3 = Q6_Vw_vasr_VwR(sc_pack, 24);

            HVX_Vector p01a = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), d0a, s0);
            p01a = Q6_Vw_vmpyieacc_VwVwVh(p01a, d1a, s1);
            HVX_Vector p23a = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), d2a, s2);
            p23a = Q6_Vw_vmpyieacc_VwVwVh(p23a, d3a, s3);
            blk0 = Q6_Vqf32_vadd_Vqf32Vqf32(blk0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p01a), moe_splat(qa0->scale)));
            blk0 = Q6_Vqf32_vadd_Vqf32Vqf32(blk0,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p23a), moe_splat(qa1->scale)));

            HVX_Vector p01b = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), d0b, s0);
            p01b = Q6_Vw_vmpyieacc_VwVwVh(p01b, d1b, s1);
            HVX_Vector p23b = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), d2b, s2);
            p23b = Q6_Vw_vmpyieacc_VwVwVh(p23b, d3b, s3);
            blk1 = Q6_Vqf32_vadd_Vqf32Vqf32(blk1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p01b), moe_splat(qb0->scale)));
            blk1 = Q6_Vqf32_vadd_Vqf32Vqf32(blk1,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p23b), moe_splat(qb1->scale)));
        }
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0,
            Q6_Vqf32_vmpy_VsfVsf(d_row, Q6_Vsf_equals_Vqf32(blk0)));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1,
            Q6_Vqf32_vmpy_VsfVsf(d_row, Q6_Vsf_equals_Vqf32(blk1)));
      }
      out0[gi] = Q6_Vsf_equals_Vqf32(acc0);
      out1[gi] = Q6_Vsf_equals_Vqf32(acc1);
    }
}

static __attribute__((noinline)) void moe_q6k_53_multi(
        const HVX_Vector * restrict w0, const struct moe_block * restrict x0,
        int blocks, int groups, int tid, HVX_Vector * restrict out) {
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector m30 = Q6_V_vsplat_R(0x30303030);
    for (int gi = tid; gi < groups; gi += 4) {
      const HVX_Vector * restrict w = w0 + gi * 53 * blocks;
      const struct moe_block * restrict x = x0;
      HVX_Vector acc = Q6_V_vzero();
      for (int b = 0; b < blocks; ++b, w += 53, x += 8) {
        HVX_Vector d_row = w[0];
        HVX_Vector blk_acc = Q6_V_vzero();

#pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const struct moe_block *q0 = &x[2 * g];
            const struct moe_block *q1 = &x[2 * g + 1];

            HVX_Vector dot0 = Q6_V_vsplat_R(q0->bias[0]);
            HVX_Vector dot1 = Q6_V_vsplat_R(q0->bias[1]);
            HVX_Vector dot2 = Q6_V_vsplat_R(q1->bias[0]);
            HVX_Vector dot3 = Q6_V_vsplat_R(q1->bias[1]);

            const HVX_Vector * restrict ql0_p = w + 5 + g * 8;
            const HVX_Vector * restrict ql1_p = w + 9 + g * 8;
            const HVX_Vector * restrict qh_p  = w + 37 + g * 4;

#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                HVX_Vector ql0 = ql0_p[k];
                HVX_Vector ql1 = ql1_p[k];
                HVX_Vector qh  = qh_p[k];

                // Bit-exact byte isolation: halfword shift bleed lands outside 0x30 mask.
                HVX_Vector v0 = Q6_V_vor_VV(Q6_V_vand_VV(ql0, m0f),
                                            Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 4), m30));
                HVX_Vector v1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql0, 4),
                                            Q6_V_vand_VV(Q6_Vw_vasl_VwR(qh, 2), m30));
                HVX_Vector v2 = Q6_V_vor_VV(Q6_V_vand_VV(ql1, m0f),
                                            Q6_V_vand_VV(qh, m30));
                HVX_Vector v3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql1, 4),
                                            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh, 2), m30));

                dot0 = Q6_Vw_vrmpyacc_VwVubRb(dot0, v0, q0->x[k]);
                dot1 = Q6_Vw_vrmpyacc_VwVubRb(dot1, v1, q0->x[4 + k]);
                dot2 = Q6_Vw_vrmpyacc_VwVubRb(dot2, v2, q1->x[k]);
                dot3 = Q6_Vw_vrmpyacc_VwVubRb(dot3, v3, q1->x[4 + k]);
            }

            HVX_Vector sc_pack = w[1 + g];
            HVX_Vector s0 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 24), 24);
            HVX_Vector s1 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 16), 24);
            HVX_Vector s2 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 8), 24);
            HVX_Vector s3 = Q6_Vw_vasr_VwR(sc_pack, 24);

            HVX_Vector p01 = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), dot0, s0);
            p01 = Q6_Vw_vmpyieacc_VwVwVh(p01, dot1, s1);
            HVX_Vector p23 = Q6_Vw_vmpyieacc_VwVwVh(Q6_V_vzero(), dot2, s2);
            p23 = Q6_Vw_vmpyieacc_VwVwVh(p23, dot3, s3);

            blk_acc = Q6_Vqf32_vadd_Vqf32Vqf32(blk_acc,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p01), moe_splat(q0->scale)));
            blk_acc = Q6_Vqf32_vadd_Vqf32Vqf32(blk_acc,
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(p23), moe_splat(q1->scale)));
        }
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc,
            Q6_Vqf32_vmpy_VsfVsf(d_row, Q6_Vsf_equals_Vqf32(blk_acc)));
      }
      out[gi] = Q6_Vsf_equals_Vqf32(acc);
    }
}


// Reduce the two four-lane partial sums in the order used by single-row IQK.
static inline HVX_Vector moe_add(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a,b));
}

static inline HVX_Vector moe_reduce8(const HVX_Vector *v) {
    HVX_Vector a=moe_add(moe_add(v[0],v[4]),moe_add(v[1],v[5]));
    HVX_Vector b=moe_add(moe_add(v[2],v[6]),moe_add(v[3],v[7]));
    return moe_add(a,b);
}

static inline HVX_Vector moe_mac(HVX_Vector acc, HVX_Vector x, HVX_Vector y) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x,y),acc));
}

static void moe_q40(const HVX_Vector *w, HVX_Vector *out, int tid,
                    const struct q40_kblock *kb) {
    for (int tile=2*tid;tile<2*tid+2;tile++) {
        HVX_Vector a[8]={0}, b[8]={0};
        for (int k=0;k<64;k+=8) {
#pragma clang loop unroll(full)
            for (int j=0;j<8;j++) {
                const HVX_Vector *p=w+(tile*64+k+j)*9;
                HVX_Vector da, db, sa, sb;
                q40_kblock_dots(p+1,&kb[k+j],Q6_V_vsplat_R(0x0f0f0f0f),&da,&db);
                q40_kblock_scales(*p,kb[k+j].scale_u32,Q6_V_vsplat_R(0x3c003c00),&sa,&sb);
                a[j]=moe_mac(a[j],Q6_Vsf_equals_Vw(da),sa);
                b[j]=moe_mac(b[j],Q6_Vsf_equals_Vw(db),sb);
            }
        }
        out[2*tile]=moe_reduce8(a);
        out[2*tile+1]=moe_reduce8(b);
    }
}

static inline __attribute__((always_inline)) void moe_q40_j_row_n2(
        const HVX_Vector *w, int tile, int j, int rowh,
        const struct q40_kblock * restrict kb0,
        const struct q40_kblock * restrict kb1,
        HVX_Vector *o0, HVX_Vector *o1) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    HVX_Vector raw0 = a0, raw1 = a1;
    for (int kb = j; kb < 64; kb += 8) {
        const HVX_Vector *p = w + (tile * 64 + kb) * 9;
        const struct q40_kblock *ka = &kb0[kb];
        const struct q40_kblock *kc = &kb1[kb];
        HVX_Vector da0 = Q6_V_vsplat_R(ka->bias);
        HVX_Vector da1 = Q6_V_vsplat_R(kc->bias);
        const HVX_Vector * restrict wp = p + 1 + 4 * rowh;

#pragma clang loop unroll(full)
        for (int jj = 0; jj < 4; ++jj) {
            uint64_t xa = ka->x_pair[jj];
            int32_t xa_lo = (int32_t)(uint32_t)xa;
            int32_t xa_hi = (int32_t)(uint32_t)(xa >> 32);
            uint64_t xc = kc->x_pair[jj];
            int32_t xc_lo = (int32_t)(uint32_t)xc;
            int32_t xc_hi = (int32_t)(uint32_t)(xc >> 32);

            HVX_Vector v = wp[jj];
            HVX_Vector lo = Q6_V_vand_VV(v, mask);
            HVX_Vector hi = Q6_Vub_vlsr_VubR(v, 4);
            da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, lo, xa_lo);
            da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, hi, xa_hi);
            da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, lo, xc_lo);
            da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, hi, xc_hi);
        }

        HVX_VectorPair h = Q6_Wqf32_vmpy_VhfVhf(p[0], one_hf);
        HVX_Vector d_sel = rowh ? Q6_Vsf_equals_Vqf32(Q6_V_hi_W(h))
                                : Q6_Vsf_equals_Vqf32(Q6_V_lo_W(h));
        HVX_Vector s0 = Q6_V_vsplat_R((int32_t)ka->scale_u32);
        HVX_Vector sa0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_sel, s0));
        HVX_Vector s1 = Q6_V_vsplat_R((int32_t)kc->scale_u32);
        HVX_Vector sa1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_sel, s1));
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da0), sa0);
        raw0 = Q6_Vqf32_vadd_Vqf32Vsf(p0, a0);
        a0 = Q6_Vsf_equals_Vqf32(raw0);
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da1), sa1);
        raw1 = Q6_Vqf32_vadd_Vqf32Vsf(p1, a1);
        a1 = Q6_Vsf_equals_Vqf32(raw1);
    }
    *o0 = raw0; *o1 = raw1;
}

static inline __attribute__((always_inline)) void moe_q40_tile_stream_n2(
        const HVX_Vector *w, int tile, int rowh,
        const struct q40_kblock * restrict kb0,
        const struct q40_kblock * restrict kb1,
        HVX_Vector *out0, HVX_Vector *out1) {
    HVX_Vector q01_0 = Q6_V_vzero(), q01_1 = Q6_V_vzero();
    HVX_Vector p2_0 = Q6_V_vzero(), p2_1 = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (int t = 0; t < 4; ++t) {
        HVX_Vector x0j, x1j, x0k, x1k;
        moe_q40_j_row_n2(w, tile, t, rowh, kb0, kb1, &x0j, &x1j);
        moe_q40_j_row_n2(w, tile, t + 4, rowh, kb0, kb1, &x0k, &x1k);
        HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vqf32(x0j, x0k);
        HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vqf32(x1j, x1k);
        if (t == 0) {
            q01_0 = p0; q01_1 = p1;
        } else if (t == 1) {
            q01_0 = Q6_Vqf32_vadd_Vqf32Vqf32(q01_0, p0);
            q01_1 = Q6_Vqf32_vadd_Vqf32Vqf32(q01_1, p1);
        } else if (t == 2) {
            p2_0 = p0; p2_1 = p1;
        } else {
            out0[2 * tile + rowh] = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(q01_0, Q6_Vqf32_vadd_Vqf32Vqf32(p2_0, p0)));
            out1[2 * tile + rowh] = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(q01_1, Q6_Vqf32_vadd_Vqf32Vqf32(p2_1, p1)));
        }
    }
}

static __attribute__((noinline)) void moe_q40_n2(
        const HVX_Vector *w, HVX_Vector *out0, HVX_Vector *out1, int tid,
        const struct q40_kblock * restrict kb0,
        const struct q40_kblock * restrict kb1) {
    for (int tile = 2 * tid; tile < 2 * tid + 2; tile++) {
        moe_q40_tile_stream_n2(w, tile, 0, kb0, kb1, out0, out1);
        moe_q40_tile_stream_n2(w, tile, 1, kb0, kb1, out0, out1);
    }
}

// Accumulate both tokens for one reduce8 pair (j, j+4) so only four
// accumulators are live while every weight vector is loaded once.
static __attribute__((noinline)) void moe_router_half_n2(
        const HVX_Vector *w, const float *x0, const float *x1,
        HVX_Vector *out0, HVX_Vector *out1) {
    HVX_Vector q01_a = Q6_V_vzero(), q01_b = Q6_V_vzero();
    HVX_Vector p2_a = Q6_V_vzero(), p2_b = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (int jp = 0; jp < 4; ++jp) {
        HVX_Vector a0 = Q6_V_vzero(), b0 = Q6_V_vzero();
        HVX_Vector a1 = Q6_V_vzero(), b1 = Q6_V_vzero();
        HVX_Vector r0 = a0, s0 = a0, r1 = a0, s1 = a0;
        for (int k = 0; k < 2048; k += 32) {
            HVX_Vector xa = *(const HVX_Vector *)(x0 + k);
            HVX_Vector xb = *(const HVX_Vector *)(x1 + k);
#pragma clang loop unroll(full)
            for (int h = 0; h < 32; h += 8) {
                HVX_Vector wa = w[k + h + jp];
                HVX_Vector wb = w[k + h + jp + 4];
                int32_t xa0 = (int32_t)Q6_R_vextract_VR(xa, (h + jp) * 4);
                int32_t xb0 = (int32_t)Q6_R_vextract_VR(xb, (h + jp) * 4);
                int32_t xa1 = (int32_t)Q6_R_vextract_VR(xa, (h + jp + 4) * 4);
                int32_t xb1 = (int32_t)Q6_R_vextract_VR(xb, (h + jp + 4) * 4);
                HVX_Vector p;
                p = Q6_Vqf32_vmpy_VsfVsf(wa, Q6_V_vsplat_R(xa0));
                r0 = Q6_Vqf32_vadd_Vqf32Vsf(p, a0);
                a0 = Q6_Vsf_equals_Vqf32(r0);
                p = Q6_Vqf32_vmpy_VsfVsf(wa, Q6_V_vsplat_R(xb0));
                s0 = Q6_Vqf32_vadd_Vqf32Vsf(p, b0);
                b0 = Q6_Vsf_equals_Vqf32(s0);
                p = Q6_Vqf32_vmpy_VsfVsf(wb, Q6_V_vsplat_R(xa1));
                r1 = Q6_Vqf32_vadd_Vqf32Vsf(p, a1);
                a1 = Q6_Vsf_equals_Vqf32(r1);
                p = Q6_Vqf32_vmpy_VsfVsf(wb, Q6_V_vsplat_R(xb1));
                s1 = Q6_Vqf32_vadd_Vqf32Vsf(p, b1);
                b1 = Q6_Vsf_equals_Vqf32(s1);
            }
        }
        HVX_Vector pa = Q6_Vqf32_vadd_Vqf32Vqf32(r0, r1);
        HVX_Vector pb = Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1);
        if (jp == 0) {
            q01_a = pa; q01_b = pb;
        } else if (jp == 1) {
            q01_a = Q6_Vqf32_vadd_Vqf32Vqf32(q01_a, pa);
            q01_b = Q6_Vqf32_vadd_Vqf32Vqf32(q01_b, pb);
        } else if (jp == 2) {
            p2_a = pa; p2_b = pb;
        } else {
            *out0 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(q01_a, Q6_Vqf32_vadd_Vqf32Vqf32(p2_a, pa)));
            *out1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(q01_b, Q6_Vqf32_vadd_Vqf32Vqf32(p2_b, pb)));
        }
    }
}

static __attribute__((noinline)) HVX_Vector moe_router_half(
        const HVX_Vector *w, const float *x) {
    HVX_Vector a[8]={0};
    for (int k=0;k<2048;k+=32) {
        union { HVX_Vector v; int32_t words[32]; } xb;
        xb.v=*(const HVX_Vector *)(x+k);
        for (int h=0;h<32;h+=8) {
#pragma clang loop unroll(full)
            for (int j=0;j<8;j++) {
                HVX_Vector v=Q6_V_vsplat_R(xb.words[h+j]);
                a[j]=moe_mac(a[j],w[k+h+j],v);
            }
        }
    }
    return moe_reduce8(a);
}

struct moe_task {
    const HVX_Vector *w;
    HVX_Vector *out;
    const float *x;
    int op, tid;
    const struct moe_block *xb;
    const struct q40_kblock *kb;
};
static void moe_worker(void *arg) {
    const struct moe_task *t=arg;
    const struct moe_block *xb = t->xb ? t->xb : moe_x;
    if (t->op==0) {
        const HVX_Vector *w=t->w+t->tid*2048;
        HVX_Vector a[8]={0}, b[8]={0};
        for (int k=0;k<2048;k+=32) {
            union { HVX_Vector v; int32_t words[32]; } x;
            x.v=*(const HVX_Vector *)(t->x+k);
            for (int h=0;h<32;h+=8) {
#pragma clang loop unroll(full)
                for (int j=0;j<8;j++) {
                    HVX_Vector v=Q6_V_vsplat_R(x.words[h+j]);
                    a[j]=moe_mac(a[j],w[k+h+j],v);
                    b[j]=moe_mac(b[j],w[8192+k+h+j],v);
                }
            }
        }
        t->out[t->tid]=moe_reduce8(a);
        t->out[t->tid+4]=moe_reduce8(b);
    } else if (t->op==1) {
        moe_q40(t->w,t->out,t->tid,t->kb ? t->kb : q40_kb);
    } else if (t->op>=256) {
        const int blocks=(t->op>>8)&255, groups=t->op>>16, fmt=t->op&255;
        if (fmt==2) moe_q40(t->w,t->out,t->tid,t->kb ? t->kb : q40_kb);
        else if (fmt==9) moe_q6k_53_multi(t->w,xb,blocks,groups,t->tid,t->out);
        else if (fmt==1) for (int i=t->tid;i<groups;i+=4)
            t->out[i]=moe_q6k(t->w+i*69*blocks,xb,blocks,5);
        else moe_down4_multi(t->w,xb,blocks,groups,t->tid,t->out);
    } else if (t->op==2) {
        moe_down4_multi(t->w,xb,8,16,t->tid,t->out);
    } else if (t->op==3) {
        moe_down4_multi(t->w, t->xb ? t->xb : moe_y, 2,64,t->tid,t->out);
    } else if (t->op==4) {
        const struct moe_block *yb = t->xb ? t->xb : moe_y;
        for (int i=t->tid;i<64;i+=4)
            t->out[i]=moe_q6k(t->w+i*160,yb,2,16);
    } else if (t->op==5 || t->op==6) {
        const int half=t->op-5;
        t->out[t->tid+4*half]=moe_router_half(
            t->w+half*8192+t->tid*2048,t->x);
    }
}

void ocdsp_moe_matrix(int op, const HVX_Vector *w, HVX_Vector *out, const float *x) {
    struct moe_task tasks[4];
    for (int i=0;i<4;i++) tasks[i]=(struct moe_task){w,out,x,op,i,0,0};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_worker,&tasks[i]);
    moe_worker(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}
void ocdsp_moe_matrix_x(int op, const HVX_Vector *w, HVX_Vector *out, const float *x,
                        const void *xb, const void *kb) {
    struct moe_task tasks[4];
    for (int i=0;i<4;i++)
        tasks[i]=(struct moe_task){w,out,x,op,i,(const struct moe_block *)xb,
                                   (const struct q40_kblock *)kb};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_worker,&tasks[i]);
    moe_worker(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}

struct moe_task_n2 {
    const HVX_Vector *w;
    HVX_Vector *out0, *out1;
    const float *x0, *x1;
    int op, tid, s0, s1;
    const struct moe_block *xb0, *xb1;
    const struct q40_kblock *kb0, *kb1;
};
static void moe_worker_n2(void *arg) {
    const struct moe_task_n2 *t=arg;
    const struct moe_block *mx0 = t->xb0 ? t->xb0 : moe_x_pair[t->s0];
    const struct moe_block *mx1 = t->xb1 ? t->xb1 : moe_x_pair[t->s1];
    if (t->op==0) {
        moe_router_half_n2(t->w+t->tid*2048, t->x0, t->x1,
                           &t->out0[t->tid], &t->out1[t->tid]);
    } else if (t->op==1) {
        moe_q40_n2(t->w,t->out0,t->out1,t->tid,
                   t->kb0 ? t->kb0 : q40_kb_pair[t->s0],
                   t->kb1 ? t->kb1 : q40_kb_pair[t->s1]);
    } else if (t->op>=256) {
        const int blocks=(t->op>>8)&255, groups=t->op>>16, fmt=t->op&255;
        if (fmt==9) moe_q6k_53_multi_n2(t->w,mx0,mx1,
                                        blocks,groups,t->tid,t->out0,t->out1);
        else if (fmt==1) for (int i=t->tid;i<groups;i+=4) {
            t->out0[i]=moe_q6k(t->w+i*69*blocks,mx0,blocks,5);
            t->out1[i]=moe_q6k(t->w+i*69*blocks,mx1,blocks,5);
        } else moe_down4_multi_n2(t->w,mx0,mx1,
                                  blocks,groups,t->tid,t->out0,t->out1);
    } else if (t->op==2) {
        moe_down4_multi_n2(t->w,mx0,mx1,
                           8,16,t->tid,t->out0,t->out1);
    } else if (t->op==3) {
        moe_down4_multi_n2(t->w,
                           t->xb0 ? t->xb0 : moe_y_pair[t->s0],
                           t->xb1 ? t->xb1 : moe_y_pair[t->s1],
                           2,64,t->tid,t->out0,t->out1);
    } else if (t->op==4) {
        const struct moe_block *y0 = t->xb0 ? t->xb0 : moe_y_pair[t->s0];
        const struct moe_block *y1 = t->xb1 ? t->xb1 : moe_y_pair[t->s1];
        for (int i=t->tid;i<64;i+=4) {
            t->out0[i]=moe_q6k(t->w+i*160,y0,2,16);
            t->out1[i]=moe_q6k(t->w+i*160,y1,2,16);
        }
    } else if (t->op==5 || t->op==6) {
        const int half=t->op-5;
        moe_router_half_n2(t->w+half*8192+t->tid*2048, t->x0, t->x1,
                           &t->out0[t->tid+4*half], &t->out1[t->tid+4*half]);
    }
}
void ocdsp_moe_matrix_n2_slots(int op, const HVX_Vector *w,
                               HVX_Vector *out0, HVX_Vector *out1,
                               const float *x0, const float *x1,
                               int s0, int s1) {
    struct moe_task_n2 tasks[4];
    for (int i=0;i<4;i++)
        tasks[i]=(struct moe_task_n2){w,out0,out1,x0,x1,op,i,s0,s1,0,0,0,0};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_worker_n2,&tasks[i]);
    moe_worker_n2(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}
void ocdsp_moe_matrix_n2_x(int op, const HVX_Vector *w,
                           HVX_Vector *out0, HVX_Vector *out1,
                           const float *x0, const float *x1,
                           const void *xb0, const void *xb1,
                           const void *kb0, const void *kb1) {
    struct moe_task_n2 tasks[4];
    for (int i=0;i<4;i++)
        tasks[i]=(struct moe_task_n2){w,out0,out1,x0,x1,op,i,0,0,
            (const struct moe_block *)xb0, (const struct moe_block *)xb1,
            (const struct q40_kblock *)kb0, (const struct q40_kblock *)kb1};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_worker_n2,&tasks[i]);
    moe_worker_n2(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}
void ocdsp_moe_matrix_n2(int op, const HVX_Vector *w,
                         HVX_Vector *out0, HVX_Vector *out1,
                         const float *x0, const float *x1) {
    ocdsp_moe_matrix_n2_slots(op,w,out0,out1,x0,x1,0,1);
}

// HC tail chunk: four 32-row tiles, one per worker, plus the 32-row inject
// tile split by K into four 8-block partial sums.
struct moe_hc1_task {
    const HVX_Vector *w;
    HVX_Vector *out, *part;
    int fmt, blocks, tid;
};
static void moe_hc1_worker(void *arg) {
    const struct moe_hc1_task *t=arg;
    const int blocks=t->blocks, fmt=t->fmt;
    const int vecs=fmt==9 ? 53 : 37;
    const HVX_Vector *w=t->w+t->tid*vecs*blocks;
    if (fmt==9) moe_q6k_53_multi(w,moe_x,blocks,1,0,t->out+t->tid);
    else moe_down4_multi(w,moe_x,blocks,1,0,t->out+t->tid);
    const int cb=blocks/4;
    const HVX_Vector *wi=t->w+4*vecs*blocks+t->tid*cb*vecs;
    const struct moe_block *qi=moe_x+t->tid*cb*8;
    if (fmt==9) moe_q6k_53_multi(wi,qi,cb,1,0,t->part+t->tid);
    else moe_down4_multi(wi,qi,cb,1,0,t->part+t->tid);
}
void ocdsp_moe_matrix_hc1(int fmt, int blocks, const HVX_Vector *w,
                          HVX_Vector *out, const HVX_Vector *x, HVX_Vector *part) {
    (void)x;
    struct moe_hc1_task tasks[4];
    for (int i=0;i<4;i++) tasks[i]=(struct moe_hc1_task){w,out,part,fmt,blocks,i};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_hc1_worker,&tasks[i]);
    moe_hc1_worker(&tasks[0]);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
    out[4]=moe_add(moe_add(part[0],part[1]),moe_add(part[2],part[3]));
}

struct moe_hc1_task_n2 {
    const HVX_Vector *w;
    HVX_Vector *out0, *out1, *part0, *part1;
    int fmt, blocks, tid;
};
static void moe_hc1_worker_n2(void *arg) {
    const struct moe_hc1_task_n2 *t=arg;
    const int blocks=t->blocks, fmt=t->fmt;
    const int vecs=fmt==9 ? 53 : 37;
    const HVX_Vector *w=t->w+t->tid*vecs*blocks;
    if (fmt==9)
        moe_q6k_53_multi_n2(w,moe_x_pair[0],moe_x_pair[1],blocks,1,0,
                            t->out0+t->tid,t->out1+t->tid);
    else
        moe_down4_multi_n2(w,moe_x_pair[0],moe_x_pair[1],blocks,1,0,
                           t->out0+t->tid,t->out1+t->tid);
    const int cb=blocks/4;
    const HVX_Vector *wi=t->w+4*vecs*blocks+t->tid*cb*vecs;
    const struct moe_block *qi0=moe_x_pair[0]+t->tid*cb*8;
    const struct moe_block *qi1=moe_x_pair[1]+t->tid*cb*8;
    if (fmt==9)
        moe_q6k_53_multi_n2(wi,qi0,qi1,cb,1,0,
                            t->part0+t->tid,t->part1+t->tid);
    else
        moe_down4_multi_n2(wi,qi0,qi1,cb,1,0,
                           t->part0+t->tid,t->part1+t->tid);
}
void ocdsp_moe_matrix_hc1_n2(int fmt, int blocks, const HVX_Vector *w,
                             HVX_Vector *out0, HVX_Vector *out1,
                             HVX_Vector *part0, HVX_Vector *part1) {
    struct moe_hc1_task_n2 tasks[4];
    for (int i=0;i<4;i++)
        tasks[i]=(struct moe_hc1_task_n2){w,out0,out1,part0,part1,fmt,blocks,i};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_hc1_worker_n2,&tasks[i]);
    moe_hc1_worker_n2(&tasks[0]);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
    out0[4]=moe_add(moe_add(part0[0],part0[1]),moe_add(part0[2],part0[3]));
    out1[4]=moe_add(moe_add(part1[0],part1[1]),moe_add(part1[2],part1[3]));
}

void ocdsp_dense_prepare(const float *x, uint32_t cols) {
    moe_quant_parallel(NULL,(HVX_Vector *)x,NULL,0,cols);
}

void ocdsp_moe_route_x(const float *x, const HVX_Vector *logits, const HVX_Vector *gate,
                       uint32_t *ids, float *shared_out, float *prob_out) {
    float scores[257] __attribute__((aligned(128)));
    for (int i=0;i<8;i++) ((HVX_Vector *)scores)[i]=logits[i];
    HVX_Vector acc=Q6_V_vzero();
    for (int i=0;i<64;i++)
        acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_Vqf32_vmpy_VsfVsf(((const HVX_Vector *)x)[i],gate[i]));
    float dot=hvx_hsum_qf32(acc);
    *shared_out=1.f/(1.f+fast_expf(-dot));
    float sum=0;
    for (int j=0;j<8;j++) {
        unsigned best=0;
        for (unsigned i=1;i<256;i++) if (scores[i]>scores[best]) best=i;
        ids[j]=best;
        if (!j) scores[256]=scores[best];
        prob_out[j]=fast_expf(scores[best]-scores[256]);
        sum+=prob_out[j];
        scores[best]=-3.4e38f;
    }
    for (int j=0;j<8;j++) prob_out[j]/=sum;
}
void ocdsp_moe_route(const float *x, const HVX_Vector *logits, const HVX_Vector *gate, uint32_t *ids) {
    float sh;
    float pr[8];
    ocdsp_moe_route_x(x, logits, gate, ids, &sh, pr);
    moe_shared_pair[moe_slot]=sh;
    for (int j=0;j<8;j++) moe_prob[j]=pr[j];
}

void ocdsp_moe_activate(const HVX_Vector *pair, HVX_Vector *tmp, uint32_t limit, const uint8_t *weights, int shared) {
    moe_quant_parallel(pair,tmp,weights,shared,limit);
}

void ocdsp_moe_accum_scale_bits(const HVX_Vector *down, HVX_Vector *out,
                                uint32_t scale_bits, int accumulate) {
    HVX_Vector s=Q6_V_vsplat_R((int)scale_bits);
    for (int j=0;j<64;j++) {
        HVX_Vector v=moe_mul(down[j],s);
        out[j]=accumulate ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(out[j],v)) : v;
    }
}
void ocdsp_moe_accum_scale(const HVX_Vector *down, HVX_Vector *out, float scale, int accumulate) {
    union { float f; uint32_t u; } su = { scale };
    ocdsp_moe_accum_scale_bits(down, out, su.u, accumulate);
}
void ocdsp_moe_accum(const HVX_Vector *down, HVX_Vector *out, int route) {
    ocdsp_moe_accum_scale(down, out,
        route<0 ? moe_shared_pair[moe_slot] : moe_prob[route], route>=0);
}

// Called only by diagnostic firmware. Copy the completed tensors within VTCM.
void ocdsp_moe_snapshot(HVX_Vector *trace, unsigned i, const HVX_Vector *act,
                        const HVX_Vector *down) {
    if (!i) {
        float *meta=(float *)trace;
        for (int j=0;j<8;j++) meta[16+j]=moe_prob[j];
        meta[24]=moe_shared_pair[moe_slot];
    }
#pragma clang loop unroll(disable)
    for (int j=0;j<16;j++) trace[1+i*16+j]=act[j];
#pragma clang loop unroll(disable)
    for (int j=0;j<64;j++) trace[145+i*64+j]=down[j];
    for (int j=0;j<6;j++) trace[721+i*6+j]=((const HVX_Vector *)moe_y)[j];
}

#ifdef OCDSP_MOE_TRACE
void ocdsp_moe_inject(const HVX_Vector *src, unsigned mode) {
    if (mode==1) {
        for (int j=0;j<6;j++) ((HVX_Vector *)moe_y)[j]=src[j];
    } else {
        moe_quant((const float *)src,moe_y,16,0,NULL,0,0);
    }
}
#endif

#include "hmx_prefill.h"
