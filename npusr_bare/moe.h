// Fixed 2048 -> 512 -> 2048 MoE kernels. Weight layout: tools/pack-cdsp-moe.c.
// The caller owns a single DSP session, including all worker scratch.
struct moe_block {
    int32_t x[8];
    float scale, sum;
    int32_t bias[2];
};
static struct moe_block moe_x[256];
static struct moe_block moe_y[16] __attribute__((aligned(128)));
_Static_assert(sizeof(moe_y)==768,"MoE activation trace layout");
static float moe_prob[8], moe_shared;

static inline HVX_Vector moe_mul(HVX_Vector x, HVX_Vector y) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x,y));
}

static inline HVX_Vector moe_splat(float x) { return Q6_V_vsplat_R(f32_bits(x)); }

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

static __attribute__((noinline,section(".kernels"))) float moe_row(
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

static __attribute__((noinline,section(".kernels"))) float moe_refine(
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

static __attribute__((noinline)) void moe_quant_range(const float *x, struct moe_block *q, int first, int n, int prepare,
                      const uint8_t *weights, int shared, uint32_t limit) {
    x+=first*32; q+=first;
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
        if (prepare) {
            for (int k=0;k<4;k++)
                q40_kb[j].x_pair[k]=((uint64_t)(uint32_t)q->x[k+4]<<32) | (uint32_t)q->x[k];
            q40_kb[j].bias=-8*(sums[0]+sums[1]);
            q40_kb[j].scale_u32=f32_bits(q->scale);
        }
    }
}

static inline void moe_quant(const float *x, struct moe_block *q, int n, int prepare,
                             const uint8_t *weights, int shared, uint32_t limit) {
    moe_quant_range(x,q,0,n,prepare,weights,shared,limit);
}

// Hyper-connection low-rank activation: out = unary(in * scale + bias).
// unary is 7 (SIGMOID) or 10 (SILU). n is a multiple of 32; buffers are
// 128-byte aligned in VTCM. Kept compact because .npusr is page-bounded.
__attribute__((noinline,section(".kernels")))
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

struct moe_quant_task {
    const HVX_Vector *pair;
    HVX_Vector *tmp;
    const uint8_t *weights;
    uint32_t limit;
    int shared, tid;
};

static __attribute__((section(".kernels"))) void moe_quant_worker(void *arg) {
    const struct moe_quant_task *t=arg;
    // Keep global block indices for the weight-row correction and q40_kb.
    if (t->pair) {
        int first=t->tid*4;
        q40_swiglu_range(t->pair,t->tmp,t->limit,first,first+4);
        moe_quant_range((const float *)t->tmp,moe_y,first,4,0,t->weights,t->shared,t->limit);
    } else {
        // Only MoE needs the fixed-size Q4_0 activation cache.
        int count=t->limit ? t->limit/128 : 16;
        moe_quant_range((const float *)t->tmp,moe_x,t->tid*count,count,!t->limit,NULL,0,0);
    }
}

static __attribute__((noinline)) void moe_quant_parallel(const HVX_Vector *pair, HVX_Vector *tmp, const uint8_t *weights,
                               int shared, uint32_t limit) {
    struct moe_quant_task tasks[4];
#pragma clang loop unroll(disable)
    for (int i=0;i<4;i++) tasks[i]=(struct moe_quant_task){pair,tmp,weights,limit,shared,i};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_quant_worker,&tasks[i]);
    moe_quant_worker(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}

static inline HVX_Vector moe_add(HVX_Vector a, HVX_Vector b);
static inline HVX_Vector moe_mac(HVX_Vector acc, HVX_Vector x, HVX_Vector y);

// IQK uses four independent lanes, both minimum corrections before the dots.
static HVX_Vector moe_q4k(const HVX_Vector *w, const struct moe_block *q, int blocks) {
    HVX_Vector acc[4]={0};
    const HVX_Vector nibble=Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector byte=Q6_V_vsplat_R(255);
    for (int b=0;b<blocks;b++,w+=37,q+=8) {
        HVX_VectorPair h=Q6_Wqf32_vmpy_VhfVhf(w[0],Q6_V_vsplat_R(0x3c003c00));
        HVX_Vector d=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(h));
        HVX_Vector m=Q6_V_vxor_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(h)),Q6_V_vsplat_R(0x80000000u));
#pragma clang loop unroll(full)
        for (int j=0;j<4;j++) {
            HVX_Vector mn=Q6_Vsf_equals_Vw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w[1+j],8),byte));
            HVX_Vector mh=Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(w[1+j],24));
            acc[j]=moe_mac(acc[j],moe_mul(mn,m),moe_splat(q[j].sum));
            acc[j]=moe_mac(acc[j],moe_mul(mh,m),moe_splat(q[j+4].sum));
        }
#pragma clang loop unroll_count(2)
        for (int j=0;j<8;j+=2) {
            HVX_Vector lo=Q6_V_vzero(),hi=Q6_V_vzero();
#pragma clang loop unroll(full)
            for (int k=0;k<8;k++) {
                HVX_Vector v=w[5+j*4+k];
                lo=Q6_Vw_vrmpyacc_VwVubRb(lo,Q6_V_vand_VV(v,nibble),q[j].x[k]);
                hi=Q6_Vw_vrmpyacc_VwVubRb(hi,Q6_Vub_vlsr_VubR(v,4),q[j+1].x[k]);
            }
#pragma clang loop unroll(full)
            for (int k=0;k<2;k++) {
                int lane=(j&3)+k;
                HVX_Vector meta=w[1+lane];
                if (j>=4) meta=Q6_Vuw_vlsr_VuwR(meta,16);
                HVX_Vector sc=Q6_Vsf_equals_Vw(Q6_V_vand_VV(meta,byte));
                HVX_Vector a=moe_mul(moe_mul(sc,d),moe_splat(q[j+k].scale));
                acc[lane]=moe_mac(acc[lane],a,Q6_Vsf_equals_Vw(k ? hi : lo));
            }
        }
    }
    return moe_add(moe_add(acc[0],acc[1]),moe_add(acc[2],acc[3]));
}

static __attribute__((noinline)) HVX_Vector moe_down4(
        const HVX_Vector * restrict w, const struct moe_block * restrict q, int blocks) {
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector nibble = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector byte   = Q6_V_vsplat_R(255);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3c003c00);

    for (int b = 0; b < blocks; ++b, w += 37, q += 8) {
        HVX_VectorPair h = Q6_Wqf32_vmpy_VhfVhf(w[0], one_hf);
        HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(h));
        HVX_Vector m = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(h));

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
            HVX_Vector sc0 = Q6_Vsf_equals_Vw(Q6_V_vand_VV(m0, byte));
            HVX_Vector mn0 = Q6_Vsf_equals_Vw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m0, 8), byte));
            HVX_Vector sc1 = Q6_Vsf_equals_Vw(Q6_V_vand_VV(m1, byte));
            HVX_Vector mn1 = Q6_Vsf_equals_Vw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m1, 8), byte));

            HVX_Vector a0 = moe_mul(moe_mul(sc0, d), moe_splat(q[j].scale));
            HVX_Vector a1 = moe_mul(moe_mul(sc1, d), moe_splat(q[j + 1].scale));
            HVX_Vector z0 = moe_mul(mn0, m);
            HVX_Vector z1 = moe_mul(mn1, m);

            HVX_Vector t0 = Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(a0, Q6_Vsf_equals_Vw(dot_lo)),
                Q6_Vqf32_vmpy_VsfVsf(z0, moe_splat(q[j].sum)));
            HVX_Vector t1 = Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(a1, Q6_Vsf_equals_Vw(dot_hi)),
                Q6_Vqf32_vmpy_VsfVsf(z1, moe_splat(q[j + 1].sum)));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, t0);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, t1);
        }
    }
    return Q6_Vsf_equals_Vqf32(acc);
}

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

// Lossless 6-bit Q6_K kernel (53 vectors/superblock = 868352 B per 512x2048 tile).
// Processes 4 sub-blocks per inner step from 2 ql loads + 1 qh load.
static __attribute__((noinline)) HVX_Vector moe_q6k_53(
        const HVX_Vector * restrict w, const struct moe_block * restrict x, int blocks) {
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector m30 = Q6_V_vsplat_R(0x30303030);

    for (int b = 0; b < blocks; ++b, w += 53, x += 8) {
        HVX_Vector d_row = w[0];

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
            HVX_Vector s0 = moe_mul(moe_mul(d_row, Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 24), 24))),
                                    moe_splat(q0->scale));
            HVX_Vector s1 = moe_mul(moe_mul(d_row, Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 16), 24))),
                                    moe_splat(q0->scale));
            HVX_Vector s2 = moe_mul(moe_mul(d_row, Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(sc_pack, 8), 24))),
                                    moe_splat(q1->scale));
            HVX_Vector s3 = moe_mul(moe_mul(d_row, Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(sc_pack, 24))),
                                    moe_splat(q1->scale));

            HVX_Vector p01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(s0, Q6_Vsf_equals_Vw(dot0)),
                Q6_Vqf32_vmpy_VsfVsf(s1, Q6_Vsf_equals_Vw(dot1)));
            HVX_Vector p23 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(s2, Q6_Vsf_equals_Vw(dot2)),
                Q6_Vqf32_vmpy_VsfVsf(s3, Q6_Vsf_equals_Vw(dot3)));
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vadd_Vqf32Vqf32(p01, p23));
        }
    }
    return Q6_Vsf_equals_Vqf32(acc);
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

static void moe_q40(const HVX_Vector *w, HVX_Vector *out, int tid) {
    for (int tile=2*tid;tile<2*tid+2;tile++) {
        HVX_Vector a[8]={0}, b[8]={0};
        for (int k=0;k<64;k+=8) {
#pragma clang loop unroll(full)
            for (int j=0;j<8;j++) {
                const HVX_Vector *p=w+(tile*64+k+j)*9;
                HVX_Vector da, db, sa, sb;
                q40_kblock_dots(p+1,&q40_kb[k+j],Q6_V_vsplat_R(0x0f0f0f0f),&da,&db);
                q40_kblock_scales(*p,q40_kb[k+j].scale_u32,Q6_V_vsplat_R(0x3c003c00),&sa,&sb);
                a[j]=moe_mac(a[j],Q6_Vsf_equals_Vw(da),sa);
                b[j]=moe_mac(b[j],Q6_Vsf_equals_Vw(db),sb);
            }
        }
        out[2*tile]=moe_reduce8(a);
        out[2*tile+1]=moe_reduce8(b);
    }
}

struct moe_task { const HVX_Vector *w; HVX_Vector *out; const float *x; int op, tid; };
static void moe_worker(void *arg) {
    const struct moe_task *t=arg;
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
        moe_q40(t->w,t->out,t->tid);
    } else if (t->op>=256) {
        const int blocks=(t->op>>8)&255, groups=t->op>>16, fmt=t->op&255;
        for (int i=t->tid;i<groups;i+=4) {
            if (fmt==9) t->out[i]=moe_q6k_53(t->w+i*53*blocks,moe_x,blocks);
            else if (fmt==1) t->out[i]=moe_q6k(t->w+i*69*blocks,moe_x,blocks,5);
            else t->out[i]=moe_down4(t->w+i*37*blocks,moe_x,blocks);
        }
    } else if (t->op==2) {
        for (int i=t->tid;i<16;i+=4) t->out[i]=moe_q4k(t->w+i*296,moe_x,8);
    } else {
        for (int i=t->tid;i<64;i+=4)
            t->out[i]=t->op==3 ? moe_down4(t->w+i*74,moe_y,2) : moe_q6k(t->w+i*160,moe_y,2,16);
    }
}

void ocdsp_moe_matrix(int op, const HVX_Vector *w, HVX_Vector *out, const float *x) {
    struct moe_task tasks[4];
    for (int i=0;i<4;i++) tasks[i]=(struct moe_task){w,out,x,op,i};
    for (int i=1;i<4;i++) ocdsp_spawn_worker(i-1,moe_worker,&tasks[i]);
    moe_worker(tasks);
    for (int i=0;i<3;i++) ocdsp_join_worker(i);
}

void ocdsp_dense_prepare(const float *x, uint32_t cols) {
    moe_quant_parallel(NULL,(HVX_Vector *)x,NULL,0,cols);
}

void ocdsp_moe_route(const float *x, const HVX_Vector *logits, const HVX_Vector *gate, uint32_t *ids) {
    float scores[257] __attribute__((aligned(128)));
    for (int i=0;i<8;i++) ((HVX_Vector *)scores)[i]=logits[i];
    HVX_Vector acc=Q6_V_vzero();
    for (int i=0;i<64;i++)
        acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_Vqf32_vmpy_VsfVsf(((const HVX_Vector *)x)[i],gate[i]));
    float dot=hvx_hsum_qf32(acc);
    moe_shared=1.f/(1.f+fast_expf(-dot));
    float sum=0;
    for (int j=0;j<8;j++) {
        unsigned best=0;
        for (unsigned i=1;i<256;i++) if (scores[i]>scores[best]) best=i;
        ids[j]=best;
        if (!j) scores[256]=scores[best];
        moe_prob[j]=fast_expf(scores[best]-scores[256]);
        sum+=moe_prob[j];
        scores[best]=-3.4e38f;
    }
    for (int j=0;j<8;j++) moe_prob[j]/=sum;
}

void ocdsp_moe_activate(const HVX_Vector *pair, HVX_Vector *tmp, uint32_t limit, const uint8_t *weights, int shared) {
    moe_quant_parallel(pair,tmp,weights,shared,limit);
}

void ocdsp_moe_accum(const HVX_Vector *down, HVX_Vector *out, int route) {
    HVX_Vector scale=moe_splat(route<0 ? moe_shared : moe_prob[route]);
    for (int j=0;j<64;j++) {
        HVX_Vector v=moe_mul(down[j],scale);
        out[j]=route<0 ? v : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(out[j],v));
    }
}

// Called only by diagnostic firmware. Copy the completed tensors within VTCM.
void ocdsp_moe_snapshot(HVX_Vector *trace, unsigned i, const HVX_Vector *act,
                        const HVX_Vector *down) {
    if (!i) {
        float *meta=(float *)trace;
        for (int j=0;j<8;j++) meta[16+j]=moe_prob[j];
        meta[24]=moe_shared;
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
