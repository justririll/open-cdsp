// Build against the patched ik_llama ggml library. Compare the synchronous
// hook with actual multi-threaded graph execution, including a split batch.
#include "ggml.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct ggml_tensor tensor;
extern int open_cdsp_can_mul_mat(const tensor *, const tensor *, const tensor *);
extern int open_cdsp_mul_mat_run(const tensor *, const tensor *, tensor *);
extern int open_cdsp_mul_mat_start(const tensor *, const tensor *, tensor *, int);
extern void open_cdsp_unpack_worker(int, int);
extern void open_cdsp_unpack_done(void);
extern int open_cdsp_shared_gate(tensor *);

int main(void) {
    setenv("OPEN_CDSP_MOE", "1", 1);
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 128 << 20});
    assert(ctx);
    srand(2379);
    const int tokens[] = {1, 16, 32, 33, 63, 128, 543, 575};
    const int threads[] = {1, 2, 3, 6};
    enum { M = 1056, K = 1024 };
    tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, M);
    ggml_type_traits_t traits = ggml_internal_get_type_traits(w->type);
    for (int r = 0; r < M; ++r) {
        float row[K];
        for (int i = 0; i < K; ++i) row[i] = (rand() % 203 - 93) / 1024.f;
        traits.from_float_ref(row, (char *)w->data + r * w->nb[1], K);
    }
    for (unsigned i = 0; i < sizeof(tokens)/sizeof(*tokens); ++i) {
        int n = tokens[i];
        tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
        for (int j = 0; j < K * n; ++j) ((float *)x->data)[j] = (rand() % 512 - 256) / 512.f;
        tensor *ref = ggml_mul_mat(ctx, w, x);
        tensor *out = ggml_mul_mat(ctx, w, x);
        assert(open_cdsp_can_mul_mat(w, x, ref));
        assert(open_cdsp_mul_mat_run(w, x, ref) == 0);
        const size_t bytes = ggml_nbytes(ref);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        for (unsigned j = 0; j < sizeof(threads)/sizeof(*threads); ++j) {
            int nth = threads[j];
            memset(out->data, 0xff, bytes);
            int ret = open_cdsp_mul_mat_start(w, x, out, nth);
            assert(ret == 0 || ret == 1);
            if (n == 128 && nth > 1) assert(ret == 1);
            if (ret == 1) {
                for (int t = nth - 1; t >= 0; --t) open_cdsp_unpack_worker(t, nth);
                open_cdsp_unpack_done();
            }
            assert(!memcmp(ref->data, out->data, bytes));
            memset(out->data, 0xff, bytes);
            assert(ggml_graph_compute_with_ctx(ctx, graph, nth) == GGML_STATUS_SUCCESS);
            assert(!memcmp(ref->data, out->data, bytes));
        }
        printf("ggml N=%d matched with 1, 2, 3 and 6 threads\n", n);
    }
    // Distinct branches catch reversed up/gate order and exercise the
    // single-token shared expert, including ik_llama's optional clipping.
    tensor *gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, M);
    for (int r = 0; r < M; ++r) {
        float row[K];
        for (int i = 0; i < K; ++i) row[i] = (rand() % 203 - 107) / 1024.f;
        traits.from_float_ref(row, (char *)gate->data + r * gate->nb[1], K);
    }
    tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    for (int i = 0; i < K; ++i) ((float *)x->data)[i] = (rand() % 512 - 256) / 512.f;
    tensor *up = ggml_mul_mat(ctx, w, x), *g = ggml_mul_mat(ctx, gate, x);
    assert(!open_cdsp_mul_mat_run(w, x, up) && !open_cdsp_mul_mat_run(gate, x, g));
    tensor *out = ggml_fused_up_gate(ctx, w, gate, x, GGML_UNARY_OP_SILU);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    for (int clip = 0; clip <= 1; ++clip) {
        float limit = clip * 0.125f;
        memcpy(out->op_params + 1, &limit, sizeof(limit));
        assert(open_cdsp_shared_gate(out) == 0);
        float ref[M];
        for (int r = 0; r < M; ++r) {
            float a = ((float *)up->data)[r], b = ((float *)g->data)[r];
            b /= 1 + expf(-b);
            if (clip) {
                a = fmaxf(-limit, fminf(limit, a));
                b = fminf(limit, b);
            }
            ref[r] = a * b;
            assert(fabsf(ref[r] - ((float *)out->data)[r]) < 1e-6f);
        }
        for (unsigned j = 0; j < sizeof(threads)/sizeof(*threads); ++j) {
            memset(out->data, 0xff, sizeof(ref));
            assert(ggml_graph_compute_with_ctx(ctx, graph, threads[j]) == GGML_STATUS_SUCCESS);
            for (int r = 0; r < M; ++r) assert(fabsf(ref[r] - ((float *)out->data)[r]) < 1e-6f);
        }
    }
    puts("shared SwiGLU matched with and without clipping");
    ggml_free(ctx);
    return 0;
}
