/* Hexagon V73 2D user DMA descriptor (desctype = 1). */
typedef struct {
   void *next;
   unsigned int length : 24;
   unsigned int desctype : 2;
   unsigned int dstcomp : 1;
   unsigned int srccomp : 1;
   unsigned int dstbypass : 1;
   unsigned int srcbypass : 1;
   unsigned int order : 1;
   unsigned int dstate : 1;
   void *src;
   void *dst;
   unsigned int allocation : 28;
   unsigned int padding : 4;
   unsigned int roiwidth : 16;
   unsigned int roiheight : 16;
   unsigned int srcstride : 16;
   unsigned int dststride : 16;
   unsigned int srcwidthoffset : 16;
   unsigned int dstwidthoffset : 16;
} udma_desc1_t;

#define BLK 2048
#define WBLK 1024
#define BIAS 256
#ifdef HMX_LAG
#define RING 5 /* rows per layer input ring: 3 read, 1 being shifted, 1 being written */
#define SKEW 3 /* layer l computes row s - 1 - SKEW l at step s */
#else
#define RING 4 /* rows per layer input ring */
#define SKEW 2
#endif
#define RING0 8 /* input ring: 3 read, 1 being shifted, 1 being copied */
#define MAXL 16
#define NSLOT 2
#define STACK_SIZE 64

void sr_mac(void *act, unsigned act_ctrl, void *wgt, unsigned wgt_ctrl);
void sr_store(void *out, void *bias);
void sr_clracc(void);
void sr_flush_hf(void *scratch, void *bias);
void sr_mac_w2(void *act, unsigned act_ctrl, void *wgt, unsigned wgt_ctrl);
void sr_bias(void *bias_and_set);
void sr_cvt_store(void *out, unsigned sel);

struct job {
   const uint8_t *in;
   const uint8_t *w;
   int w_len;
   uint8_t *out;
   int n_layers;
   int cb_in[MAXL], cb_out[MAXL];
   int w2, h2, iters;
   uint64_t usecs;
   uint64_t phase[4]; /* qtimer ticks: hmx, shifts, input copy, output copy */
   uint64_t setup_us[4]; /* power + VTCM/HMX acquire, weights to VTCM, helper start, teardown */
   int release_only; /* npusr_close: give the session back */
   int err;
};


static void
copy_vec(void *dst, const void *src, int bytes)
{
   HVX_Vector *d = dst;
   const HVX_Vector *s = src;
   for (int i = 0; i < bytes / 128; i++)
      d[i] = s[i];
}

/* -1 and +1 shifted blocks of one row (g blocks, cbs channel blocks) */
static void
fill_shifts(uint8_t *row, int G, int cbs, int g0, int g1)
{
   HVX_Vector lane3 = Q6_V_vsplat_R(0xFF000000);
   HVX_VectorPred q3 = Q6_Q_vand_VR(lane3, 0x01010101);
   HVX_Vector lane0 = Q6_V_vsplat_R(0x000000FF);
   HVX_VectorPred q0 = Q6_Q_vand_VR(lane0, 0x01010101);
   HVX_Vector zero = Q6_V_vzero();
   for (int g = g0; g < g1; g++)
      for (int cb = 0; cb < cbs; cb++) {
         uint8_t *base = row + (size_t)((g * cbs + cb) * 3) * BLK;
         HVX_Vector *minus = (HVX_Vector *)base;
         const HVX_Vector *m = (const HVX_Vector *)(base + BLK);
         HVX_Vector *plus = (HVX_Vector *)(base + 2 * BLK);
         HVX_Vector next_v0 =
            g + 1 < G ? *(const HVX_Vector *)(base + (size_t)cbs * 3 * BLK + BLK) : zero;
         HVX_Vector prev_v15 =
            g > 0 ? ((const HVX_Vector *)(base - (size_t)cbs * 3 * BLK + BLK))[15] : zero;
         for (int i = 0; i < 15; i++) {
            plus[i] = m[i + 1];
            minus[i + 1] = m[i];
         }
         /* vror(v, 1): byte i <- i + 1; vror(v, 125): i <- i - 3;
          * vror(v, 127): i <- i - 1; vror(v, 3): i <- i + 3 */
         plus[15] = Q6_V_vmux_QVV(q3, Q6_V_vror_VR(next_v0, 125), Q6_V_vror_VR(m[0], 1));
         minus[0] = Q6_V_vmux_QVV(q0, Q6_V_vror_VR(prev_v15, 3), Q6_V_vror_VR(m[15], 127));
      }
}

/* Zero the pixels beyond the frame in the last block of a row (they hold
 * bias values after a layer and would leak into the last real column). */
static void
mask_tail(uint8_t *row, int G, int cbs, int rem)
{
   for (int cb = 0; cb < cbs; cb++) {
      HVX_Vector *m = (HVX_Vector *)(row + (size_t)(((G - 1) * cbs + cb) * 3 + 1) * BLK);
      for (int v = 0; v < 16; v++) {
         /* vector v holds pixels v + 16 j in byte lane j */
         uint32_t word = 0;
         for (int j = 0; j < 4; j++)
            if (v + 16 * j < rem)
               word |= 0xFFu << (8 * j);
         m[v] = Q6_V_vand_VV(m[v], Q6_V_vsplat_R((int)word));
      }
   }
}

/* ----------------------------------------------------------------------- */
/* HVX helper thread(s): shifts and copies run while the HMX computes. Every
/* row task is split by block ranges over NHELP threads (the CDSP has four   */
/* 128-byte HVX contexts; the HMX thread holds one).                         */

#define NHELP 1
enum { T_SHIFT, T_COPY, T_INPUT, T_QUIT };
struct task {
   int kind;
   uint8_t *row; /* T_SHIFT, T_INPUT: ring row */
   int G, cbs;
   int g0, g1; /* T_SHIFT, T_INPUT: blocks [g0, g1) */
   int rem;    /* T_SHIFT: valid pixels of the last block (64: all) */
   const uint8_t *src; /* T_COPY, T_INPUT */
   uint8_t *dst;       /* T_COPY */
   int bytes;
};

#define QLEN 256
struct helper {
   struct task q[QLEN];
   /* lock-free, spinning: the producer publishes tasks by advancing tail,
    * helpers claim them by advancing head (compare-and-swap) and count
    * finished tasks in done. Sleeping on semaphores cost ~10 us per step. */
   volatile unsigned head, tail, done;
   unsigned quits; /* T_QUIT tasks (never counted in done) */
   uint64_t ticks[NHELP][3]; /* per thread: shifts, input copy, output copy */
   int err;
};

struct helper_arg {
   struct helper *hp;
   int id;
};

static void
helper_thread(void *arg)
{
   struct helper_arg *ha = arg;
   struct helper *hp = ha->hp;
   uint64_t *ticks = hp->ticks[ha->id];
   int hvx_err = qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK;
   if (hvx_err)
      hp->err = 1;
   for (;;) {
      unsigned h = __atomic_load_n(&hp->head, __ATOMIC_RELAXED);
      if (h == __atomic_load_n(&hp->tail, __ATOMIC_ACQUIRE)) {
         /* yield issue slots to the HMX thread (barrel-threaded core) */
         asm volatile("pause(#8)");
         continue;
      }
      if (!__atomic_compare_exchange_n(&hp->head, &h, h + 1, 0, __ATOMIC_ACQUIRE,
                                       __ATOMIC_RELAXED))
         continue;
      struct task t = hp->q[h % QLEN];
      if (t.kind == T_QUIT)
         break;
      uint64_t t0 = HAP_perf_get_qtimer_count();
      if (!hp->err) {
         if (t.kind == T_SHIFT) {
            if (t.rem < 64 && t.g1 == t.G)
               mask_tail(t.row, t.G, t.cbs, t.rem);
            fill_shifts(t.row, t.G, t.cbs, t.g0, t.g1);
            ticks[0] += HAP_perf_get_qtimer_count() - t0;
         } else if (t.kind == T_COPY) {
            copy_vec(t.dst, t.src, t.bytes);
            ticks[2] += HAP_perf_get_qtimer_count() - t0;
         } else {
            for (int g = t.g0; g < t.g1; g++)
               copy_vec(t.row + (size_t)(g * 3 + 1) * BLK, t.src + (size_t)g * BLK, BLK);
            ticks[1] += HAP_perf_get_qtimer_count() - t0;
         }
      }
      __atomic_fetch_add(&hp->done, 1, __ATOMIC_RELEASE);
   }
   if (!hvx_err)
      qurt_hvx_unlock();
   qurt_thread_exit(0);
}

static void
submit(struct helper *hp, struct task t)
{
   unsigned tl = hp->tail;
   hp->q[tl % QLEN] = t;
   __atomic_store_n(&hp->tail, tl + 1, __ATOMIC_RELEASE);
}

/* Splits blocks [0, G) into up to NHELP ranges and submits one task per
 * range; returns the number of tasks. The last range keeps at least two
 * blocks: its task masks the tail of block G-1 before block G-2 reads it. */
static int
submit_split(struct helper *hp, struct task t)
{
   const int G = t.G;
   int n = G < NHELP ? G : NHELP;
   int bounds[NHELP + 1];
   for (int i = 0; i <= n; i++)
      bounds[i] = G * i / n;
   if (n > 1 && bounds[n] - bounds[n - 1] < 2) {
      bounds[n - 1] = G - 2;
      if (bounds[n - 1] <= bounds[n - 2])
         n--, bounds[n] = G;
   }
   for (int i = 0; i < n; i++) {
      t.g0 = bounds[i];
      t.g1 = bounds[i + 1];
      submit(hp, t);
   }
   return n;
}

static int
submit_copy(struct helper *hp, uint8_t *dst, const uint8_t *src, int bytes)
{
   int vecs = bytes / 128, n = 0;
   for (int i = 0; i < NHELP; i++) {
      int v0 = vecs * i / NHELP, v1 = vecs * (i + 1) / NHELP;
      if (v1 > v0) {
         submit(hp, (struct task){ .kind = T_COPY, .dst = dst + (size_t)v0 * 128,
                                   .src = src + (size_t)v0 * 128, .bytes = (v1 - v0) * 128 });
         n++;
      }
   }
   return n;
}

/* waits until the first n non-quit tasks are finished */
static void
wait_upto(struct helper *hp, unsigned n)
{
   while (__atomic_load_n(&hp->done, __ATOMIC_ACQUIRE) < n)
      ;
}

/* waits until all submitted tasks are finished */
static void
wait_all(struct helper *hp)
{
   unsigned want = hp->tail - hp->quits;
   while (__atomic_load_n(&hp->done, __ATOMIC_ACQUIRE) != want)
      ;
}

static void
run_frame(struct job *job, struct helper *hp, uint8_t *const *wl, uint8_t *const *ring,
          const size_t *row_bytes, uint8_t *zero_row, uint8_t *out_rows)
{
   const int G = (job->w2 + 63) / 64, H = job->h2, L = job->n_layers;
   const int rem = job->w2 - 64 * (G - 1);
   const int cb_last = job->cb_out[L - 1];
   const size_t in_row = (size_t)G * BLK; /* layer 0 input has one channel block */
   const size_t out_row_bytes = (size_t)G * cb_last * BLK;

   /* Step s: the helpers copy input row s+2 into VTCM and make the shifted
    * copies of input row s+1 (copied in step s-1) while the HMX computes
    * layers L-1 .. 0; layer l computes its output row s-1-2l from rows its
    * input layer (or the input) finished in earlier steps. Every output row
    * is handed to the helpers (shifts for the next layer, or the copy to
    * DDR); all helper work of a step is done before the next step starts. */
#ifdef HMX_FAST
   /* both accumulators clean: clear, convert (clears and swaps), clear the
    * other one, convert again; the dummy blocks go to the scratch output row */
   sr_bias(wl[0] + (size_t)9 * job->cb_in[0] * job->cb_out[0] * WBLK);
   sr_clracc();
   sr_cvt_store(out_rows, 0);
   sr_clracc();
   sr_cvt_store(out_rows, 0);
#endif
#if defined(HMX_LAG) && defined(HMX_DMA_IN)
   /* Lagged pipeline: helper work submitted in step s (shifts of the rows
    * the HMX wrote, input shifts, output copies) runs during step s+1 and is
    * only waited for at the start of step s+2; layers are SKEW = 3 rows apart
    * so every layer reads rows finished two steps earlier. Input: at step s
    * DMA row s+3 to VTCM and shift row s+2 (DMA'd in step s-1). */
   static udma_desc1_t desc[2] __attribute__((aligned(64)));
   int dma_busy = 0;
   unsigned base = hp->tail - hp->quits; /* tasks before this frame */
   unsigned end_m1 = base, end_m2 = base;  /* submitted through step s-1, s-2 */
   for (int s = -3; s <= H + SKEW * L; s++) {
      wait_upto(hp, end_m2);
      if (dma_busy) {
         unsigned st = Q6_R_dmwait();
         dma_busy = 0;
         if (st & 2)
            job->err = 0x200 + 20;
      }
      if (s + 2 >= 0 && s + 2 < H)
         submit_split(hp, (struct task){ .kind = T_SHIFT, .G = G, .cbs = 1, .rem = 64,
                         .row = ring[0] + (size_t)((s + 2) % RING0) * row_bytes[0] });
      if (s + 3 >= 0 && s + 3 < H) {
         udma_desc1_t *d = &desc[(s + 3) & 1];
         memset(d, 0, sizeof *d);
         d->desctype = 1;
         d->srcbypass = 1;
         d->src = (void *)(job->in + (size_t)(s + 3) * in_row);
         d->dst = ring[0] + (size_t)((s + 3) % RING0) * row_bytes[0] + BLK;
         d->roiwidth = BLK;
         d->roiheight = G;
         d->srcstride = BLK;
         d->dststride = 3 * BLK;
         Q6_dmstart_A(d);
         dma_busy = 1;
      }
      for (int l = L - 1; l >= 0; l--) {
         int y = s - 1 - SKEW * l;
         if (y < 0 || y >= H)
            continue;
         const int ring_n = l == 0 ? RING0 : RING;
         const int cbi = job->cb_in[l], cbo = job->cb_out[l], nb = 3 * cbi;
         const unsigned act_ctrl = ((unsigned)nb << 11) | 0x7C;
         const unsigned wgt_ctrl = ((unsigned)nb << 10) - 1;
         const unsigned wgt2_ctrl = ((unsigned)(2 * nb) << 10) - 1;
         uint8_t *rows[3];
         for (int dy = -1; dy <= 1; dy++) {
            int yy = y + dy;
            rows[dy + 1] = yy < 0 || yy >= H ? zero_row : ring[l] + (size_t)(yy % ring_n) * row_bytes[l];
         }
         uint8_t *bias = wl[l] + (size_t)9 * cbi * cbo * WBLK;
         uint8_t *dst = l + 1 < L ? ring[l + 1] + (size_t)(y % RING) * row_bytes[l + 1]
                                  : out_rows + (size_t)(y & 1) * out_row_bytes;
#define OUT_BLK_L(g, ob) (l + 1 < L ? dst + (size_t)(((g) * cbo + (ob)) * 3 + 1) * BLK \
                                    : dst + (size_t)((g) * cbo + (ob)) * BLK)
         uint64_t t = HAP_perf_get_qtimer_count();
         for (int g = 0; g < G; g++) {
            int ob = 0;
            for (; ob + 1 < cbo; ob += 2) {
               for (int dy = 0; dy < 3; dy++)
                  sr_mac_w2(rows[dy] + (size_t)g * nb * BLK, act_ctrl,
                            wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK, wgt2_ctrl);
               sr_bias(bias + (size_t)ob * BIAS);
               sr_cvt_store(OUT_BLK_L(g, ob), 0);
               sr_bias(bias + (size_t)(ob + 1) * BIAS);
               sr_cvt_store(OUT_BLK_L(g, ob + 1), 0);
            }
            for (; ob < cbo; ob++) {
               for (int dy = 0; dy < 3; dy++)
                  sr_mac(rows[dy] + (size_t)g * nb * BLK, act_ctrl,
                         wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK, wgt_ctrl);
               sr_bias(bias + (size_t)ob * BIAS);
               sr_cvt_store(OUT_BLK_L(g, ob), 0);
            }
         }
         job->phase[0] += HAP_perf_get_qtimer_count() - t;
         if (l + 1 < L)
            submit_split(hp, (struct task){ .kind = T_SHIFT, .row = dst, .G = G, .cbs = cbo,
                                            .rem = rem });
         else
            submit_copy(hp, job->out + (size_t)y * out_row_bytes, dst, (int)out_row_bytes);
      }
      end_m2 = end_m1;
      end_m1 = hp->tail - hp->quits;
   }
   if (dma_busy)
      Q6_R_dmwait();
   wait_all(hp);
#else
#ifdef HMX_DMA_IN
   /* input rows come by user DMA: 2D copy of G blocks of 2 KB to every third
    * block of the ring row (the unshifted copies); one descriptor per row,
    * alternating, the previous one finished (dmwait) at the start of a step */
   static udma_desc1_t desc[2] __attribute__((aligned(64)));
   int dma_busy = 0;
#endif
   for (int s = -2; s <= H + 2 * L; s++) {
      int pending = 0;
#ifdef HMX_DMA_IN
      if (dma_busy) {
         unsigned st = Q6_R_dmwait();
         dma_busy = 0;
         if (st & 2)
            job->err = 0x200 + 20;
      }
      if (s + 2 >= 0 && s + 2 < H) {
         udma_desc1_t *d = &desc[(s + 2) & 1];
         memset(d, 0, sizeof *d);
         d->desctype = 1;
         d->length = 0;
         d->srcbypass = 1;
         d->src = (void *)(job->in + (size_t)(s + 2) * in_row);
         d->dst = ring[0] + (size_t)((s + 2) % RING0) * row_bytes[0] + BLK;
         d->roiwidth = BLK;
         d->roiheight = G;
         d->srcstride = BLK;
         d->dststride = 3 * BLK;
         Q6_dmstart_A(d);
         dma_busy = 1;
      }
#else
      if (s + 2 >= 0 && s + 2 < H)
         pending += submit_split(hp, (struct task){ .kind = T_INPUT, .G = G,
                         .row = ring[0] + (size_t)((s + 2) % RING0) * row_bytes[0],
                         .src = job->in + (size_t)(s + 2) * in_row });
#endif
      if (s + 1 >= 0 && s + 1 < H)
         pending += submit_split(hp, (struct task){ .kind = T_SHIFT, .G = G, .cbs = 1, .rem = 64,
                         .row = ring[0] + (size_t)((s + 1) % RING0) * row_bytes[0] });
      for (int l = L - 1; l >= 0; l--) {
         int y = s - 1 - 2 * l;
         if (y < 0 || y >= H)
            continue;
         const int ring_n = l == 0 ? RING0 : RING;
         const int cbi = job->cb_in[l], cbo = job->cb_out[l], nb = 3 * cbi;
         const unsigned act_ctrl = ((unsigned)nb << 11) | 0x7C;
         const unsigned wgt_ctrl = ((unsigned)nb << 10) - 1;
         uint8_t *rows[3];
         for (int dy = -1; dy <= 1; dy++) {
            int yy = y + dy;
            rows[dy + 1] = yy < 0 || yy >= H ? zero_row : ring[l] + (size_t)(yy % ring_n) * row_bytes[l];
         }
         uint8_t *bias = wl[l] + (size_t)9 * cbi * cbo * WBLK;
         /* the last layer alternates two output rows: one may still be copied */
         uint8_t *dst = l + 1 < L ? ring[l + 1] + (size_t)(y % RING) * row_bytes[l + 1]
                                  : out_rows + (size_t)(y & 1) * out_row_bytes;
         uint64_t t = HAP_perf_get_qtimer_count();
#define OUT_BLK(g, ob) (l + 1 < L ? dst + (size_t)(((g) * cbo + (ob)) * 3 + 1) * BLK \
                                  : dst + (size_t)((g) * cbo + (ob)) * BLK)
#ifdef HMX_FAST
         /* biases of all output blocks in bias sets 0..cbo-1; the accumulators
          * are cleared by the conversions (both are clean at frame start) */
#ifndef HMX_NO_BIASSETS
         for (int ob = 0; ob < cbo; ob++)
            sr_bias((void *)((uintptr_t)(bias + (size_t)ob * BIAS) | (uintptr_t)ob));
#define BSEL(ob) ((unsigned)(ob) << 12)
#define BLOAD(ob)
#else
#define BSEL(ob) 0u
#define BLOAD(ob) sr_bias(bias + (size_t)(ob) * BIAS)
#endif
#ifdef HMX_CLR_EACH
#define CLR() sr_clracc()
#else
#define CLR()
#endif
         for (int g = 0; g < G; g++) {
            int ob = 0;
#ifdef HMX_WDEEP
            const unsigned wgt2_ctrl = ((unsigned)(2 * nb) << 10) - 1;
            for (; ob + 1 < cbo; ob += 2) {
               CLR();
               for (int dy = 0; dy < 3; dy++)
                  sr_mac_w2(rows[dy] + (size_t)g * nb * BLK, act_ctrl,
                            wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK, wgt2_ctrl);
#ifdef WD_SWAP
               BLOAD(ob + 1);
               sr_cvt_store(OUT_BLK(g, ob + 1), BSEL(ob + 1));
               BLOAD(ob);
               sr_cvt_store(OUT_BLK(g, ob), BSEL(ob));
#else
               BLOAD(ob);
               sr_cvt_store(OUT_BLK(g, ob), BSEL(ob));
               BLOAD(ob + 1);
               sr_cvt_store(OUT_BLK(g, ob + 1), BSEL(ob + 1));
#endif
            }
#endif
            for (; ob < cbo; ob++) {
               CLR();
               for (int dy = 0; dy < 3; dy++)
                  sr_mac(rows[dy] + (size_t)g * nb * BLK, act_ctrl,
                         wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK, wgt_ctrl);
               BLOAD(ob);
               sr_cvt_store(OUT_BLK(g, ob), BSEL(ob));
            }
         }
#else
         for (int g = 0; g < G; g++)
            for (int ob = 0; ob < cbo; ob++) {
               sr_clracc();
               for (int dy = 0; dy < 3; dy++)
                  sr_mac(rows[dy] + (size_t)g * nb * BLK, act_ctrl,
                         wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK, wgt_ctrl);
               sr_store(OUT_BLK(g, ob), bias + (size_t)ob * BIAS);
            }
#endif
         job->phase[0] += HAP_perf_get_qtimer_count() - t;
         if (l + 1 < L)
            pending += submit_split(hp, (struct task){ .kind = T_SHIFT, .row = dst, .G = G,
                                                       .cbs = cbo, .rem = rem });
         else
            pending += submit_copy(hp, job->out + (size_t)y * out_row_bytes, dst,
                                   (int)out_row_bytes);
      }
      (void)pending;
      wait_all(hp);
   }
#ifdef HMX_DMA_IN
   if (dma_busy)
      Q6_R_dmwait();
#endif
#endif
}

/* Persistent session: power vote, VTCM, HMX lock and the weights in VTCM are
 * kept between calls (about 0.8 ms per call otherwise) and released when the
 * network or frame size changes, on npusr_close and on errors. The motion
 * network (npuconv) uses neither VTCM nor HMX. */
static struct session {
   int active;
   unsigned context_id;
   int lock_api;
   unsigned int *hmx_busy;
   compute_res_hmx_mutex_t mutex;
   uint8_t *vtcm;
   size_t vtcm_size, scratch_off;
   /* weights of up to NSLOT networks stay in VTCM (frame generation runs the
    * SR and the motion network alternately) */
   struct slot {
      int used, n_layers, cb_in[MAXL], cb_out[MAXL], w_len;
      uint8_t w_head[256], w_tail[256];
      size_t off, size;
   } slot[NSLOT];
   /* layout of the work area (rings) last used */
   int cur_slot, w2, h2;
   size_t work_off, work_end;
   int mf_vtcm_valid;
} S;

static void release_session(void) {
   memset(S.slot, 0, sizeof S.slot);
   S.cur_slot = -1;
   S.work_end = 0;
   S.mf_vtcm_valid = 0;
}

#include "npusr_mf.h"

static int
slot_matches(const struct slot *s, const struct job *job)
{
   if (!s->used || s->n_layers != job->n_layers || s->w_len != job->w_len)
      return 0;
   for (int l = 0; l < job->n_layers; l++)
      if (s->cb_in[l] != job->cb_in[l] || s->cb_out[l] != job->cb_out[l])
         return 0;
   size_t k = job->w_len < 256 ? (size_t)job->w_len : 256;
   return !memcmp(s->w_head, job->w, k) && !memcmp(s->w_tail, job->w + job->w_len - k, k);
}

static void
run_job(struct job *job)
{
   static int power_ctx;
   const int G = (job->w2 + 63) / 64, L = job->n_layers;

   /* VTCM layout: weights slots, then the work area: rings, zero row,
    * output row, scratch */
   size_t w_bytes = 0, rings = 0, max_row = 0;
   size_t row_bytes[MAXL], w_off[MAXL], ring_off[MAXL];
   for (int l = 0; l < L; l++) {
      w_off[l] = w_bytes;
      w_bytes += (size_t)9 * job->cb_in[l] * job->cb_out[l] * WBLK + (size_t)job->cb_out[l] * BIAS;
      w_bytes = (w_bytes + BLK - 1) & ~(size_t)(BLK - 1);
      row_bytes[l] = (size_t)G * job->cb_in[l] * 3 * BLK;
      if (row_bytes[l] > max_row)
         max_row = row_bytes[l];
   }
   size_t w_need = 0;
   for (int l = 0; l < L; l++)
      w_need += (size_t)9 * job->cb_in[l] * job->cb_out[l] * WBLK + (size_t)job->cb_out[l] * BIAS;
   if (w_need > (size_t)job->w_len) {
      job->err = 0x200 + 1; /* weights blob too short */
      return;
   }
   for (int l = 0; l < L; l++) {
      ring_off[l] = rings;
      rings += (l == 0 ? RING0 : RING) * row_bytes[l];
   }
   const size_t zero_rel = rings, out_rel = zero_rel + max_row;
   const size_t scratch_rel = out_rel + 2 * (size_t)G * job->cb_out[L - 1] * BLK;
   const size_t work = scratch_rel + 4 * BLK + BIAS;

   uint64_t ts0 = HAP_perf_get_time_us();
   int retried = 0;
again:
   if (!S.active) {
      S.vtcm = (uint8_t *)0x31000000u;
      S.vtcm_size = 8u * 1024u * 1024u;
      memset(S.slot, 0, sizeof S.slot);
      S.cur_slot = -1;
      S.active = 1;
      S.scratch_off = 0;
   }
   uint8_t *vtcm = S.vtcm;
   uint64_t ts1 = HAP_perf_get_time_us();
   job->setup_us[0] = ts1 - ts0;

   /* the slot holding this network, or a new one */
   int si = -1;
   for (int i = 0; i < NSLOT; i++)
      if (slot_matches(&S.slot[i], job))
         si = i;
   int fresh = si < 0;
   if (fresh) {
      /* place after the other used slot if everything still fits, else
       * start over at 0 */
      size_t off = 0;
      int other = -1;
      for (int i = 0; i < NSLOT; i++)
         if (S.slot[i].used)
            other = i;
      if (other >= 0 && S.slot[other].off == 0 &&
          S.slot[other].size + w_bytes + work <= S.vtcm_size) {
         off = S.slot[other].size;
         si = other == 0 ? 1 : 0;
         for (int i = 0; i < NSLOT; i++)
            if (i != other && i != si)
               S.slot[i].used = 0;
      } else {
         memset(S.slot, 0, sizeof S.slot);
         si = 0;
      }
      if (off + w_bytes + work > S.vtcm_size) {
         /* the session's VTCM was sized when less was free: take it again */
         if (!retried) {
            retried = 1;
            release_session();
            goto again;
         }
         job->err = 0x200 + 2; /* does not fit */
         return;
      }
      struct slot *s = &S.slot[si];
      s->off = off;
      s->size = w_bytes;
      s->n_layers = L;
      s->w_len = job->w_len;
      for (int l = 0; l < L; l++) {
         s->cb_in[l] = job->cb_in[l];
         s->cb_out[l] = job->cb_out[l];
      }
      size_t k = job->w_len < 256 ? (size_t)job->w_len : 256;
      memcpy(s->w_head, job->w, k);
      memcpy(s->w_tail, job->w + job->w_len - k, k);
      s->used = 1;
   }
   const size_t wbase = S.slot[si].off;
   /* work area after the end of all used slots */
   size_t work_off = 0;
   for (int i = 0; i < NSLOT; i++)
      if (S.slot[i].used && S.slot[i].off + S.slot[i].size > work_off)
         work_off = S.slot[i].off + S.slot[i].size;
   if (work_off + work > S.vtcm_size) {
      if (!retried) {
         retried = 1;
         release_session();
         goto again;
      }
      job->err = 0x200 + 2;
      return;
   }
   const size_t zero_off = work_off + zero_rel, out_off = work_off + out_rel;
   S.scratch_off = work_off + scratch_rel;
   S.work_end = work_off + work;
   if (S.mf_vtcm_valid && S.work_end > MF.w_base)
      S.mf_vtcm_valid = 0;

   /* weights (the input blob has the same per-layer layout, unpadded) */
   const uint8_t *src = job->w;
   uint8_t *wl[MAXL], *ring[MAXL];
   for (int l = 0; l < L; l++) {
      size_t n = (size_t)9 * job->cb_in[l] * job->cb_out[l] * WBLK + (size_t)job->cb_out[l] * BIAS;
      wl[l] = vtcm + wbase + w_off[l];
      ring[l] = vtcm + work_off + ring_off[l];
      if (fresh) {
         memcpy(wl[l], src, n);
#ifdef WD_INTERLEAVE
         /* weight deep: per kernel row and output block pair, the 1 KB blocks
          * of the two filter sets alternate per input block */
         const int cbi = job->cb_in[l], cbo = job->cb_out[l], nb = 3 * cbi;
         for (int dy = 0; dy < 3; dy++)
            for (int ob = 0; ob + 1 < cbo; ob += 2) {
               const uint8_t *a = src + (size_t)(dy * cbo + ob) * nb * WBLK;
               uint8_t *d = wl[l] + (size_t)(dy * cbo + ob) * nb * WBLK;
               for (int k = 0; k < nb; k++) {
                  memcpy(d + (size_t)(2 * k) * WBLK, a + (size_t)k * WBLK, WBLK);
                  memcpy(d + (size_t)(2 * k + 1) * WBLK, a + (size_t)(nb + k) * WBLK, WBLK);
               }
            }
#endif
      }
      src += n;
   }
   if (fresh || S.cur_slot != si || S.w2 != job->w2 || S.h2 != job->h2 || S.work_off != work_off) {
      memset(vtcm + work_off, 0, rings + max_row); /* rings and the zero row */
      S.cur_slot = si;
      S.w2 = job->w2;
      S.h2 = job->h2;
      S.work_off = work_off;
   } else {
      memset(vtcm + zero_off, 0, max_row);
   }

   uint64_t ts2 = HAP_perf_get_time_us();
   job->setup_us[1] = ts2 - ts1;
   static struct helper hp;
   static struct helper_arg ha[NHELP];
   static char helper_stack[NHELP][STACK_SIZE] __attribute__((aligned(128)));
   memset(&hp, 0, sizeof hp);
   qurt_thread_t tid[NHELP];
   int status, started = 0;
   for (int i = 0; i < NHELP; i++) {
      qurt_thread_attr_t attr;
      qurt_thread_attr_init(&attr);
      qurt_thread_attr_set_name(&attr, "npusr_hvx");
      qurt_thread_attr_set_stack_addr(&attr, helper_stack[i]);
      qurt_thread_attr_set_stack_size(&attr, STACK_SIZE);
      qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()));
      ha[i] = (struct helper_arg){ &hp, i };
      if (qurt_thread_create(&tid[i], &attr, helper_thread, &ha[i]) != QURT_EOK)
         break;
      started++;
   }
   job->setup_us[2] = HAP_perf_get_time_us() - ts2;
   if (started < NHELP) {
      job->err = 0x200 + 7;
   } else {
      uint64_t t0 = HAP_perf_get_time_us();
      for (int it = 0; it < job->iters; it++)
         run_frame(job, &hp, wl, ring, row_bytes, vtcm + zero_off, vtcm + out_off);
      job->usecs = (HAP_perf_get_time_us() - t0) / job->iters;
   }
   for (int i = 0; i < started; i++) {
      hp.quits++;
      submit(&hp, (struct task){ .kind = T_QUIT });
   }
   for (int i = 0; i < started; i++)
      qurt_thread_join(tid[i], &status);
   if (hp.err)
      job->err = 0x200 + 8;
   /* helper phases: busy time of the busiest helper thread */
   for (int k = 0; k < 3; k++)
      for (int i = 0; i < NHELP; i++)
         if (hp.ticks[i][k] > job->phase[k + 1])
            job->phase[k + 1] = hp.ticks[i][k];
   for (int i = 0; i < 4; i++)
      job->phase[i] = HAP_perf_qtimer_count_to_us(job->phase[i]) / job->iters;
   uint64_t ts3 = HAP_perf_get_time_us();
   if (job->err)
      release_session();
   job->setup_us[3] = HAP_perf_get_time_us() - ts3;
}
