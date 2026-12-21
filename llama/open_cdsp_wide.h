#pragma once
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
// Internal to open_cdsp_ggml.c. The hook serializes arena and cache access.
// All mappings belong to the same device fd and are released at close.
static int dense_wide;
static uint64_t wide_calls, wide_projections, wide_cycles;
static uint64_t wg_calls[3], wg_projections[3], wg_cycles[3], wg_bytes[3];
static uint64_t wg_ioctl_ns[3], wg_copy_ns[3], wg_build_ns[3];
struct wide_entry {
    const void *data;
    uint32_t cols, rows, fmt, handle;
};
static struct wide_entry wide_cache[768];
static size_t wide_count;

#define WIDE_ARENA_ALIGN (2u << 20)
static uint8_t *wide_arena_next;
static size_t wide_arena_left, wide_arena_total, wide_arena_huge, wide_arena_used;
static int wide_arena_ready, wide_arena_attempted;

static size_t wide_range_anon_huge(uintptr_t lo, size_t len) {
    uintptr_t hi = lo + len;
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    char line[256];
    unsigned long a = 0, b = 0;
    size_t total = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long ta, tb;
        if (sscanf(line, "%lx-%lx", &ta, &tb) == 2) {
            a = ta;
            b = tb;
            continue;
        }
        if (!strncmp(line, "AnonHugePages:", 14) && a == lo && b == hi)
            total += strtoul(line + 14, NULL, 10) * 1024ULL;
    }
    fclose(f);
    return total;
}

static void wide_arena_init(void) {
    if (wide_arena_attempted) return;
    wide_arena_attempted = 1;
    const char *enabled = getenv("OPEN_CDSP_DENSE_WIDE");
    if (!enabled || !*enabled || !strcmp(enabled, "0")) return;
    size_t mb = 1800;
    const char *env_mb = getenv("OPEN_CDSP_WIDE_ARENA_MB");
    if (env_mb && *env_mb) mb = strtoul(env_mb, NULL, 0);
    if (!mb) return;
    size_t limit = 24576ULL << 20;
    const char *cache = getenv("OPEN_CDSP_CACHE_MB");
    if (cache && *cache) limit = strtoul(cache, NULL, 0) << 20;
    size_t span = (mb << 20) & ~(size_t)(WIDE_ARENA_ALIGN - 1);
    if (!span || limit < span + (256ULL << 20)) return;
    size_t avail = get_mem_available_bytes();
    if (avail && avail < span + (1536ULL << 20)) return;
    uint8_t *raw = mmap(NULL, span + WIDE_ARENA_ALIGN, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return;
    size_t skip = -(uintptr_t)raw & (WIDE_ARENA_ALIGN - 1);
    uint8_t *buf = raw + skip;
    if (skip) munmap(raw, skip);
    munmap(buf + span, WIDE_ARENA_ALIGN - skip);
    madvise(buf, span, MADV_HUGEPAGE);
    memset(buf, 0, span);
    for (int attempt = 0; attempt < 3; attempt++) {
        madvise(buf, span, MADV_COLLAPSE);
        size_t huge = wide_range_anon_huge((uintptr_t)buf, span);
        wide_arena_huge = huge;
        if (huge == span) break;
    }
    if (wide_arena_huge != span) {
        fprintf(stderr, "open-cdsp: wide arena THP incomplete %zu/%zu MB, falling back\n",
                wide_arena_huge >> 20, span >> 20);
        munmap(buf, span);
        return;
    }
    wide_arena_next = buf;
    wide_arena_left = span;
    wide_arena_total = span;
    wide_arena_ready = 1;
    fprintf(stderr, "open-cdsp: wide arena %zu MB, THP %zu MB\n",
            span >> 20, wide_arena_huge >> 20);
}

__attribute__((constructor))
static void wide_arena_ctor(void) {
    wide_arena_init();
}

static uint8_t *wide_arena_alloc(size_t span) {
    span = (span + WIDE_ARENA_ALIGN - 1) & ~(size_t)(WIDE_ARENA_ALIGN - 1);
    if (!wide_arena_ready || span > wide_arena_left) return NULL;
    uint8_t *p = wide_arena_next;
    wide_arena_next += span;
    wide_arena_left -= span;
    wide_arena_used += span;
    return p;
}

static int wide_eligible(const struct ggml_tensor *y) {
    const struct ggml_tensor *w=y->src[0], *x=y->src[1];
    if (!w || !x || !w->data || !x->data || !y->data ||
        x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        ggml_nelements(x)!=w->ne[0] || x->ne[0]!=w->ne[0] ||
        ggml_nelements(y)!=w->ne[1] || y->ne[0]!=w->ne[1] ||
        w->ne[2]!=1 || w->ne[3]!=1 || strstr(w->name,"_shexp.")) return 0;
    if (w->type==GGML_TYPE_BF16) return w->ne[0]==2048 && w->ne[1]==128;
    return (w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q6_K) &&
        w->ne[0]>=256 && w->ne[0]<=8192 && !(w->ne[0]%256) &&
        w->ne[1]>0 && w->ne[1]<=262144;
}

static uint32_t wide_pin(const uint8_t *src, unsigned cols, unsigned rows,
                         unsigned fmt, size_t bytes) {
    for (size_t i=0;i<wide_count;i++) {
        struct wide_entry *e=wide_cache+i;
        if (e->data==src && e->cols==cols && e->rows==rows && e->fmt==fmt) return e->handle;
    }
    if (!wide_arena_attempted) wide_arena_init();
    const int use_arena = wide_arena_ready && bytes >= (2u << 20);
    const size_t align = bytes >= (2u << 20) ? 2u << 20 : (size_t)sysconf(_SC_PAGESIZE);
    size_t span=(bytes+align-1)&~(align-1), avail=get_mem_available_bytes();
    if (wide_count>=sizeof(wide_cache)/sizeof(*wide_cache) ||
        g_slab_total_bytes+span>g_cache_limit_bytes || (avail && avail<span+(1536ULL<<20))) return 0;
    uint8_t *buf = use_arena ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw=mmap(NULL,span+align,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (raw==MAP_FAILED) return 0;
        size_t skip=-(uintptr_t)raw & (align-1);
        buf=raw+skip;
        if (skip) munmap(raw,skip);
        munmap(buf+span,align-skip);
        madvise(buf,span,MADV_HUGEPAGE);
    }
    if (fmt==16) {
        // Reuse the 256-row router kernel. The second half stays zero.
        for (unsigned r=0;r<rows;r++) for (unsigned j=0;j<cols;j++) {
            uint16_t b;
            memcpy(&b,src+2*(r*cols+j),2);
            ((uint32_t *)buf)[(r/32*cols+j)*32+r%32]=(uint32_t)b<<16;
        }
    } else {
        unsigned full=rows&~31u;
        unsigned stride=(cols/256)*(fmt ? 210 : 144);
        if (fmt) ocdsp_pack_q6k_53_rows(buf,src,cols,full);
        else ocdsp_pack_q4k_rows(buf,src,cols,full);
        if (rows!=full) {
            uint8_t *tail=calloc(32,stride);
            if (!tail) { if (!arena_slot) munmap(buf,span); return 0; }
            memcpy(tail,src+full*stride,(rows-full)*stride);
            uint8_t *end=buf+full*(cols/256)*(fmt ? 53 : 37)*4;
            if (fmt) ocdsp_pack_q6k_53_rows(end,tail,cols,32);
            else ocdsp_pack_q4k_rows(end,tail,cols,32);
            free(tail);
        }
    }
    if (!arena_slot && span >= (2u<<20)) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req={.user_addr=(uintptr_t)buf,.size=span};
    int rc=ioctl(g_fd,OPEN_CDSP_IOC_MAP_WEIGHTS,&req);
    if (!arena_slot) munmap(buf,span);
    if (rc) return 0;
    wide_cache[wide_count++]=(struct wide_entry){src,cols,rows,fmt,req.handle};
    g_slab_total_bytes+=span;
    return req.handle;
}

static int wide_group(struct ggml_tensor *const *nodes,int n) {
    (void)n;
    const char *name=nodes[0]->src[0] ? nodes[0]->src[0]->name : "";
    if (name && (!strcmp(name,"output.weight") || !strcmp(name,"lm_head.weight"))) return 1;
    if (name && strstr(name,"output_hc")) return 2;
    return 0;
}

static int wide_run(struct ggml_tensor *const *nodes,int n) {
    uint64_t wt0 = token_stats_enabled() ? token_now_ns() : 0;
    struct open_cdsp_graph graph={0};
    uint32_t offsets[5], cursor=CDSP_Y_OFF;
    uint64_t call_bytes=0;
    const struct ggml_tensor *x=nodes[0]->src[1];
    for (int i=0;i<n;i++) {
        struct ggml_tensor *y=nodes[i];
        if (y->src[1]!=x || !wide_eligible(y)) return -1;
        const struct ggml_tensor *w=y->src[0];
        unsigned cols=w->ne[0], rows=w->ne[1], fmt=w->type==GGML_TYPE_BF16 ? 16 : w->type==GGML_TYPE_Q6_K ? 9 : 0;
        unsigned stride=fmt==16 ? cols*2 : cols/256*(fmt ? 210 : 144);
        offsets[i]=cursor;
        // Bound each mapping, output scratch and DMA writeback separately.
        for (unsigned start=0;start<rows;start+=16384) {
            unsigned part=rows-start>16384 ? 16384 : rows-start;
            unsigned padded=(part+31)&~31u;
            unsigned bytes=fmt==16 ? 2u<<20 : padded*(cols/256)*(fmt ? 53 : 37)*4;
            if (cursor+4*padded>CDSP_Y_OFF+(3u<<20) || graph.count==OPEN_CDSP_GRAPH_MAX) return -1;
            uint32_t id=wide_pin((const uint8_t *)w->data+(size_t)start*stride,cols,part,fmt,bytes);
            if (!id) return -1;
            graph.nodes[graph.count++].u.nn=(struct open_cdsp_nn_op){
                .op=OPEN_CDSP_NN_DENSE_K,.count=cols,.n=padded,.aux0=fmt,
                .bufs={{.handle=id,.len=bytes},{.offset=CDSP_X_OFF,.len=cols*4},
                       {.offset=cursor,.len=padded*4}}};
            cursor+=4*padded;
            call_bytes+=bytes;
        }
    }
    int grp=wide_group(nodes,n);
    uint64_t wt1 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena+CDSP_X_OFF,x->data,x->ne[0]*4);
    uint64_t wt2 = token_stats_enabled() ? token_now_ns() : 0;
    int wrc = ioctl(g_fd,OPEN_CDSP_IOC_NN_GRAPH,&graph);
    uint64_t wt3 = token_stats_enabled() ? token_now_ns() : 0;
    if (wrc || graph.completed!=graph.count) return -1;
    for (int i=0;i<n;i++) memcpy(nodes[i]->data,g_arena+offsets[i],nodes[i]->ne[0]*4);
    if (token_stats_enabled()) {
        uint64_t wt4 = token_now_ns();
        stat_calls[ST_WIDE]++;
        stat_projections[ST_WIDE]+=n;
        stat_build_ns[ST_WIDE] += wt1 - wt0;
        stat_copy_ns[ST_WIDE] += (wt2 - wt1) + (wt4 - wt3);
        stat_ioctl_ns[ST_WIDE] += wt3 - wt2;
        stat_cycles[ST_WIDE] += graph.total_cycles;
        wg_calls[grp]++;
        wg_projections[grp]+=n;
        wg_cycles[grp]+=graph.total_cycles;
        wg_bytes[grp]+=call_bytes;
        wg_ioctl_ns[grp]+=wt3 - wt2;
        wg_copy_ns[grp]+=(wt2 - wt1) + (wt4 - wt3);
        wg_build_ns[grp]+=wt1 - wt0;
    }
    wide_calls++;
    wide_cycles+=graph.total_cycles;
    wide_projections+=n;
    return 0;
}

// Fused hyper-connection block. Down+inject and up packed weights are cached
// with the other wide weights; the intermediate 256-float state stays in VTCM.
static int hc_fused_enabled;
struct hc_entry {
    const void *down, *inject, *up;
    uint32_t di_fmt, up_fmt, di_len, up_len, di_handle, up_handle;
};
static struct hc_entry hc_cache[128];
static size_t hc_count;
static uint64_t hc_calls, hc_cycles, hc_projections, hc_bytes;
static uint64_t hc_copy_in_ns, hc_copy_out_ns, hc_ioctl_ns;
static uint64_t hc_phase[12], hc_trace_calls;
static int hc_trace_env = -1;

static uint32_t hc_pack_di(const uint8_t *down, const uint8_t *inject,
                           unsigned cols, unsigned fmt, uint32_t *len_out) {
    const unsigned blocks = cols / 256;
    const unsigned vecs = fmt ? 53 : 37;
    const size_t stride = (size_t)blocks * (fmt ? 210 : 144);
    const size_t bytes = 288ULL * blocks * vecs * 4;
    const size_t align = 2u << 20;
    const size_t span = (bytes + align - 1) & ~(align - 1);
    if (!wide_arena_attempted) wide_arena_init();
    size_t avail = get_mem_available_bytes();
    if (g_slab_total_bytes + span > g_cache_limit_bytes ||
        (avail && avail < span + (1536ULL << 20))) return 0;
    uint8_t *buf = wide_arena_ready ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw = mmap(NULL, span + align, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return 0;
        size_t skip = -(uintptr_t)raw & (align - 1);
        buf = raw + skip;
        if (skip) munmap(raw, skip);
        munmap(buf + span, align - skip);
        madvise(buf, span, MADV_HUGEPAGE);
        memset(buf, 0, span);
    }
    size_t down_bytes = 256ULL * blocks * vecs * 4;
    if (fmt) ocdsp_pack_q6k_53_rows(buf, down, cols, 256);
    else ocdsp_pack_q4k_rows(buf, down, cols, 256);
    uint8_t *tail = calloc(32, stride);
    if (!tail) { if (!arena_slot) munmap(buf, span); return 0; }
    memcpy(tail, inject, 4 * stride);
    if (fmt) ocdsp_pack_q6k_53_rows(buf + down_bytes, tail, cols, 32);
    else ocdsp_pack_q4k_rows(buf + down_bytes, tail, cols, 32);
    free(tail);
    if (!arena_slot) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req = {.user_addr = (uintptr_t)buf, .size = span};
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req);
    if (!arena_slot) munmap(buf, span);
    if (rc) return 0;
    g_slab_total_bytes += span;
    *len_out = (uint32_t)bytes;
    return req.handle;
}

static uint32_t hc_pack_up(const uint8_t *up, unsigned rows, unsigned fmt,
                           uint32_t *len_out) {
    const unsigned vecs = fmt ? 53 : 37;
    const size_t bytes = (size_t)rows * vecs * 4;
    const size_t align = 2u << 20;
    const size_t span = (bytes + align - 1) & ~(align - 1);
    if (!wide_arena_attempted) wide_arena_init();
    size_t avail = get_mem_available_bytes();
    if (g_slab_total_bytes + span > g_cache_limit_bytes ||
        (avail && avail < span + (1536ULL << 20))) return 0;
    uint8_t *buf = wide_arena_ready ? wide_arena_alloc(span) : NULL;
    int arena_slot = buf != NULL;
    if (!buf) {
        uint8_t *raw = mmap(NULL, span + align, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return 0;
        size_t skip = -(uintptr_t)raw & (align - 1);
        buf = raw + skip;
        if (skip) munmap(raw, skip);
        munmap(buf + span, align - skip);
        madvise(buf, span, MADV_HUGEPAGE);
        memset(buf, 0, span);
    }
    if (fmt) ocdsp_pack_q6k_53_rows(buf, up, 256, rows);
    else ocdsp_pack_q4k_rows(buf, up, 256, rows);
    if (!arena_slot) madvise(buf, span, MADV_COLLAPSE);
    struct open_cdsp_map_req req = {.user_addr = (uintptr_t)buf, .size = span};
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req);
    if (!arena_slot) munmap(buf, span);
    if (rc) return 0;
    g_slab_total_bytes += span;
    *len_out = (uint32_t)bytes;
    return req.handle;
}

static struct hc_entry *hc_get_entry(const struct ggml_tensor *down,
                                     const struct ggml_tensor *inject,
                                     const struct ggml_tensor *up) {
    unsigned di_fmt = down->type == GGML_TYPE_Q6_K && dense_packed;
    unsigned up_fmt = up->type == GGML_TYPE_Q6_K && dense_packed;
    for (size_t i = 0; i < hc_count; i++) {
        struct hc_entry *e = hc_cache + i;
        if (e->down == down->data && e->inject == inject->data &&
            e->up == up->data && e->di_fmt == di_fmt && e->up_fmt == up_fmt) return e;
    }
    if (hc_count >= sizeof(hc_cache) / sizeof(*hc_cache)) return 0;
    struct hc_entry e = {0};
    e.down = down->data; e.inject = inject->data; e.up = up->data;
    e.di_fmt = di_fmt; e.up_fmt = up_fmt;
    e.di_handle = hc_pack_di((const uint8_t *)down->data, (const uint8_t *)inject->data,
                             8192, di_fmt, &e.di_len);
    if (!e.di_handle) return 0;
    e.up_handle = hc_pack_up((const uint8_t *)up->data, 8192, up_fmt, &e.up_len);
    if (!e.up_handle) {
        ioctl(g_fd, OPEN_CDSP_IOC_UNMAP, &e.di_handle);
        return 0;
    }
    hc_cache[hc_count] = e;
    return hc_cache + hc_count++;
}

static int hc_run(const struct ggml_tensor *down_node,
                  const struct ggml_tensor *inject_node,
                  float scale_s, float scale_b, enum ggml_unary_op unary,
                  const struct ggml_tensor *up_node) {
    const struct ggml_tensor *down = down_node->src[0];
    const struct ggml_tensor *inject = inject_node->src[0];
    const struct ggml_tensor *up = up_node->src[0];
    struct hc_entry *e = hc_get_entry(down, inject, up);
    if (!e) return -1;
    uint32_t s_bits, b_bits, aux1;
    memcpy(&s_bits, &scale_s, 4);
    memcpy(&b_bits, &scale_b, 4);
    if (unary == GGML_UNARY_OP_SIGMOID) aux1 = 7;
    else if (unary == GGML_UNARY_OP_SILU) aux1 = 10;
    else return -1;
    struct open_cdsp_graph graph = {0};
    graph.count = 1;
    graph.nodes[0].u.nn = (struct open_cdsp_nn_op){
        .op = OPEN_CDSP_NN_HC_FUSED, .n = 8192, .count = 256,
        .aux0 = e->di_fmt | (e->up_fmt << 1), .aux1 = aux1,
        .fparam0 = s_bits, .fparam1 = b_bits,
        .bufs = {
            {.handle = e->di_handle, .len = e->di_len},
            {.handle = e->up_handle, .len = e->up_len},
            {.offset = CDSP_X_OFF, .len = 8192 * 4},
            {.offset = CDSP_Y_OFF, .len = 8192 * 4},
            {.offset = CDSP_Y_OFF + 8192 * 4, .len = 128},
            {0}
        }
    };
    if (hc_trace_env < 0) {
        const char *e = getenv("OPEN_CDSP_HC_TRACE");
        hc_trace_env = e && *e && strcmp(e, "0") != 0;
    }
    uint64_t t0 = token_stats_enabled() ? token_now_ns() : 0;
    memcpy(g_arena + CDSP_X_OFF, down_node->src[1]->data, 8192 * 4);
    uint64_t t1 = token_stats_enabled() ? token_now_ns() : 0;
    int rc = ioctl(g_fd, OPEN_CDSP_IOC_NN_GRAPH, &graph);
    uint64_t t2 = token_stats_enabled() ? token_now_ns() : 0;
    if (rc || graph.completed != 1) {
        if (token_stats_enabled()) {
            stat_calls[ST_HC]++;
            stat_copy_ns[ST_HC] += t1 - t0;
            stat_ioctl_ns[ST_HC] += t2 - t1;
            hc_copy_in_ns += t1 - t0;
            hc_ioctl_ns += t2 - t1;
        }
        return -1;
    }
    if (hc_trace_env) {
        const uint32_t *tr = (const uint32_t *)(g_arena + CDSP_Y_OFF + 8192 * 4 + 16);
        for (int j = 0; j < 12; j++) hc_phase[j] += tr[j];
        hc_trace_calls++;
    }
    memcpy(up_node->data, g_arena + CDSP_Y_OFF, 8192 * 4);
    memcpy(inject_node->data, g_arena + CDSP_Y_OFF + 8192 * 4, 4 * 4);
    uint64_t t3 = token_stats_enabled() ? token_now_ns() : 0;
    if (token_stats_enabled()) {
        stat_calls[ST_HC]++;
        stat_projections[ST_HC] += 3;
        stat_ioctl_ns[ST_HC] += t2 - t1;
        stat_copy_ns[ST_HC] += (t1 - t0) + (t3 - t2);
        stat_cycles[ST_HC] += graph.total_cycles;
        hc_copy_in_ns += t1 - t0;
        hc_copy_out_ns += t3 - t2;
        hc_ioctl_ns += t2 - t1;
    }
    hc_calls++;
    hc_projections += 3;
    hc_cycles += graph.total_cycles;
    hc_bytes += e->di_len + e->up_len;
    return 0;
}

static void wide_print_groups(void) {
    if (wide_arena_total) {
        fprintf(stderr, "CDSP_WIDE_ARENA total_mb=%zu thp_mb=%zu used_mb=%zu left_mb=%zu\n",
                wide_arena_total >> 20, wide_arena_huge >> 20,
                wide_arena_used >> 20, wide_arena_left >> 20);
    }
    static const char *names[3] = {"LAYER", "LM_HEAD", "OUT_HC"};
    for (int g = 0; g < 3; g++) {
        if (!wg_calls[g]) continue;
        double dsp_ms = wg_cycles[g] / 1305.6e3;
        double gbps = wg_cycles[g] ? (double)wg_bytes[g] * 1.3056 / (double)wg_cycles[g] : 0.0;
        fprintf(stderr, "CDSP_DENSE_GROUP %s calls=%llu projections=%llu bytes=%llu "
                "cycles=%llu dsp_ms=%.3f gbps=%.2f ioctl_ms=%.3f copy_ms=%.3f build_ms=%.3f\n",
                names[g], (unsigned long long)wg_calls[g],
                (unsigned long long)wg_projections[g],
                (unsigned long long)wg_bytes[g],
                (unsigned long long)wg_cycles[g], dsp_ms, gbps,
                wg_ioctl_ns[g] / 1e6, wg_copy_ns[g] / 1e6, wg_build_ns[g] / 1e6);
    }
    if (hc_calls) {
        double dsp_ms = hc_cycles / 1305.6e3;
        double gbps = hc_cycles ? (double)hc_bytes * 1.3056 / (double)hc_cycles : 0.0;
        fprintf(stderr, "CDSP_DENSE_GROUP HC calls=%llu projections=%llu bytes=%llu "
                "cycles=%llu dsp_ms=%.3f gbps=%.2f\n",
                (unsigned long long)hc_calls, (unsigned long long)hc_projections,
                (unsigned long long)hc_bytes, (unsigned long long)hc_cycles,
                dsp_ms, gbps);
        if (hc_copy_in_ns || hc_copy_out_ns || hc_ioctl_ns) {
            fprintf(stderr, "CDSP_HC_HOST calls=%llu copy_in_ms=%.3f copy_out_ms=%.3f ioctl_ms=%.3f\n",
                    (unsigned long long)hc_calls, hc_copy_in_ns / 1e6,
                    hc_copy_out_ns / 1e6, hc_ioctl_ns / 1e6);
        }
        if (hc_trace_calls) {
            double d = (double)hc_trace_calls;
            double sum = 0;
            for (int j = 0; j < 11; j++) sum += hc_phase[j] / d;
            fprintf(stderr, "CDSP_HC_PHASE calls=%llu graph_cyc=%.1f "
                    "setup=%.1f xdma=%.1f quantx=%.1f diwait=%.1f down=%.1f "
                    "actquant=%.1f upwait=%.1f up=%.1f ydma=%.1f injdma=%.1f endsync=%.1f sum=%.1f\n",
                    (unsigned long long)hc_trace_calls,
                    hc_calls ? (double)hc_cycles / (double)hc_calls : 0.0,
                    hc_phase[0] / d, hc_phase[1] / d, hc_phase[2] / d,
                    hc_phase[3] / d, hc_phase[4] / d, hc_phase[5] / d,
                    hc_phase[6] / d, hc_phase[7] / d, hc_phase[8] / d,
                    hc_phase[9] / d, hc_phase[10] / d, sum);
        }
    }
}
