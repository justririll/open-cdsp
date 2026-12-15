// Build against the same ik_llama headers and libggml as the hook, with -lm.
// Run with OPEN_CDSP=1 OPEN_CDSP_API=1 OPEN_CDSP_MOE=1 as the sole NPU client.
#include "ggml.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct ggml_tensor tensor;
extern int open_cdsp_can_mul_mat(const tensor *, const tensor *, const tensor *);
extern int open_cdsp_mul_mat_run(const tensor *, const tensor *, tensor *);
extern int open_cdsp_can_mul_mat_id(const tensor *, const tensor *, const tensor *, const tensor *);
extern int open_cdsp_mul_mat_id_run(const tensor *, const tensor *, const tensor *, tensor *);
extern int open_cdsp_can_moe_fused_up_gate(const tensor *);
extern int open_cdsp_moe_fused_up_gate_run(tensor *);

enum { M = 64, MAX_K = 8192, EXPERTS = 4, ROUTES = 3 };
enum path { DENSE, ROUTED, FUSED };

static tensor *weights(struct ggml_context *ctx, enum ggml_type type, int k, int experts) {
    tensor *w = ggml_new_tensor_3d(ctx, type, k, M, experts);
    ggml_type_traits_t traits = ggml_internal_get_type_traits(type);
    float row[MAX_K];
    for (int i = 0; i < experts * M; ++i) {
        for (int j = 0; j < k; ++j) {
            // Different ranges and nonzero means make Q4_K minima observable.
            const float amp = (float)(1 + ((i + j / 16) % 4)) / 64;
            row[j] = amp * ((float)(rand() % 2049 - 1024) / 1024 + (i % 3 - 1) * 0.25f);
        }
        traits.from_float_ref(row, (char *)w->data + i * w->nb[1], k);
    }
    return w;
}

static double dot(const tensor *w, int expert, int row, const float *x) {
    float scratch[MAX_K];
    const void *p = (const char *)w->data + expert * w->nb[2] + row * w->nb[1];
    ggml_internal_get_type_traits(w->type).to_float(p, scratch, w->ne[0]);
    double acc = 0;
    for (int j = 0; j < w->ne[0]; ++j) acc += (double)scratch[j] * x[j];
    return acc;
}

static int check(struct ggml_context *ctx, enum path path, enum ggml_type type, int k, int n) {
    const int routes = path == DENSE ? 1 : ROUTES;
    const int experts = path == DENSE ? 1 : EXPERTS;
    const int inputs = path == ROUTED ? routes : 1;
    tensor *w = weights(ctx, type, k, experts);
    tensor *gate = path == FUSED ? weights(ctx, type, k, experts) : NULL;
    tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, n);
    tensor *x = path == DENSE ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n)
                              : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, inputs, n);
    tensor *y = path == DENSE ? ggml_mul_mat(ctx, w, x) :
                path == ROUTED ? ggml_mul_mat_id(ctx, w, x, ids) :
                ggml_moe_up_gate(ctx, w, gate, x, ids, GGML_UNARY_OP_SILU);
    float *out = y->data;
    float *xs = x->data;
    int32_t *id = ids->data;
    double ref[M * ROUTES * 33];
    for (int i = 0; i < n * inputs * k; i += 32) {
        // Exactly representable in FP16 and symmetric INT8 with varying block scales.
        const float d = (float)(1 << (rand() % 3)) / 512;
        for (int j = 0; j < 32; ++j) xs[i + j] = (rand() % 255 - 127) * d;
        xs[i] = 127 * d;
        xs[i + 16] = -127 * d;
    }
    // Compute references before submission. The hook can discard source weight pages.
    for (int i = 0; i < n * routes; ++i) {
        int e = (i / routes + 3 * (i % routes) + 2) % experts;
        id[i] = e;
        const float *row = xs + k * ((i / routes) * inputs + (i % routes) % inputs);
        for (int j = 0; j < M; ++j) {
            double v = dot(w, e, j, row);
            if (gate) {
                double g = dot(gate, e, j, row);
                v *= g / (1 + exp(-g));
            }
            ref[M * i + j] = v;
            out[M * i + j] = NAN;
        }
    }

    const char *name = path == DENSE ? "dense" : path == ROUTED ? "routed" : "fused";
    fprintf(stderr, "%s %s K=%d N=%d ", name, ggml_type_name(type), k, n);
    int rc = -1;
    if (path == DENSE && open_cdsp_can_mul_mat(w, x, y))
        rc = open_cdsp_mul_mat_run(w, x, y);
    if (path == ROUTED && open_cdsp_can_mul_mat_id(w, x, ids, y))
        rc = open_cdsp_mul_mat_id_run(w, x, ids, y);
    if (path == FUSED && open_cdsp_can_moe_fused_up_gate(y))
        rc = open_cdsp_moe_fused_up_gate_run(y);
    if (rc) {
        fprintf(stderr, "rejected or execution failed (%d)\n", rc);
        return 1;
    }
    double err = 0, norm = 0, peak = 0;
    int worst = 0;
    for (int i = 0; i < n * routes * M; ++i) {
        if (!isfinite(out[i]) || !isfinite(ref[i])) {
            fprintf(stderr, "nonfinite at %d\n", i);
            return 1;
        }
        double delta = out[i] - ref[i];
        err += delta * delta;
        norm += ref[i] * ref[i];
        if (fabs(delta) > peak) {
            peak = fabs(delta);
            worst = i;
        }
    }
    // HMX rounds intermediate weights and final outputs to FP16.
    const double limit = path == FUSED ? 0.006 : 0.003;
    double rel = sqrt(err / norm);
    fprintf(stderr, "rel_L2=%.6g peak=%.6g at %d got=%.6g ref=%.6g\n",
            rel, peak, worst, out[worst], ref[worst]);
    return !(rel <= limit);
}

static int check_q8k(struct ggml_context *ctx, enum ggml_type type, int k, int n) {
    tensor *w = weights(ctx, type, k, 1);
    tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_K, k, n);
    tensor *y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, n);
    ggml_type_traits_t traits = ggml_internal_get_type_traits(x->type);
    double ref[M * 33];
    float row[MAX_K];
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < k; ++i) {
            float d = ((t + i/256) % 4) / 512.f;
            row[i] = d * (i % 256 == 0 ? 127 : rand() % 253 - 126);
        }
        traits.from_float(row, (char *)x->data + t*x->nb[1], k);
        for (int j = 0; j < M; ++j) ref[M*t+j] = dot(w, 0, j, row);
    }
    if (!open_cdsp_can_mul_mat(w, x, y) || open_cdsp_mul_mat_run(w, x, y)) return 1;
    double peak = 0;
    for (int i = 0; i < M*n; ++i) {
        double err = fabs(((float *)y->data)[i] - ref[i]);
        if (!isfinite(err)) return 1;
        if (err > peak) peak = err;
    }
    fprintf(stderr, "%s x Q8_K K=%d N=%d peak=%g\n", ggml_type_name(type), k, n, peak);
    return peak > 0.00005;
}

int main(void) {
    setenv("OPEN_CDSP_Q6", "1", 1);
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 128 << 20});
    if (!ctx) return 2;
    srand(389);
    int failed = 0;
    const int tokens[] = {1, 4, 32};
    for (int k = 256; k <= 2048; k *= 2) {
        for (int i = 0; i < 3; ++i) {
            failed += check(ctx, DENSE, GGML_TYPE_Q4_0, k, tokens[i]);
            failed += check(ctx, DENSE, GGML_TYPE_Q4_K, k, tokens[i]);
            if (k == 512 || k == 2048) failed += check(ctx, DENSE, GGML_TYPE_Q3_K, k, tokens[i]);
        }
        const int q8_tokens[] = {1, 2, 3, 4, 17, 32, 33};
        for (unsigned i = 0; i < sizeof(q8_tokens) / sizeof(*q8_tokens); ++i)
            failed += check(ctx, DENSE, GGML_TYPE_Q8_0, k, q8_tokens[i]);
    }
    failed += check(ctx, ROUTED, GGML_TYPE_Q4_K, 512, 1);
    failed += check(ctx, ROUTED, GGML_TYPE_Q4_K, 512, 8);
    failed += check(ctx, ROUTED, GGML_TYPE_Q3_K, 2048, 1);
    failed += check(ctx, ROUTED, GGML_TYPE_Q3_K, 2048, 8);
    failed += check(ctx, FUSED, GGML_TYPE_Q3_K, 2048, 1);
    failed += check(ctx, FUSED, GGML_TYPE_Q4_K, 512, 8);
    failed += check(ctx, DENSE, GGML_TYPE_Q4_K, 256, 33);
    failed += check(ctx, DENSE, GGML_TYPE_Q3_K, 256, 5);
    // Exercise the long-row HVX reduction with symmetric and affine weights.
    failed += check(ctx, DENSE, GGML_TYPE_Q4_0, MAX_K, 1);
    failed += check(ctx, DENSE, GGML_TYPE_Q4_K, MAX_K, 1);
    failed += check(ctx, DENSE, GGML_TYPE_Q4_1, MAX_K, 1);
    // Cross HMX load boundaries with distinct weights in both output tiles.
    for (int k = 4096; k <= MAX_K; k *= 2) {
        failed += check(ctx, DENSE, GGML_TYPE_Q4_0, k, 32);
        failed += check(ctx, DENSE, GGML_TYPE_Q4_K, k, 32);
        failed += check(ctx, DENSE, GGML_TYPE_Q3_K, k/2, 32);
    }
    for (int n = 2; n <= 7; ++n)
        failed += check(ctx, DENSE, GGML_TYPE_Q4_K, 512, n);
    const int widths[] = {256, 512, 768, 1024, 2048, 4096};
    const int batches[] = {1, 3, 4, 17, 33};
    for (unsigned i = 0; i < sizeof(widths)/sizeof(widths[0]); ++i)
        for (unsigned j = 0; j < sizeof(batches)/sizeof(batches[0]); ++j)
            failed += check_q8k(ctx, GGML_TYPE_Q4_K, widths[i], batches[j]);
    const enum ggml_type types[] = {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                                    GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q6_K,
                                    GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q2_K};
    for (unsigned t = 0; t < sizeof(types)/sizeof(types[0]); ++t)
        for (unsigned i = 0; i < sizeof(widths)/sizeof(widths[0]); ++i)
            for (unsigned j = 0; j < sizeof(batches)/sizeof(batches[0]); ++j)
                failed += check_q8k(ctx, types[t], widths[i], batches[j]);
    for (int k = 256; k <= 2048; k *= 2) {
        for (int i = 0; i < 3; ++i) {
            failed += check(ctx, DENSE, GGML_TYPE_Q4_1, k, tokens[i]);
            failed += check(ctx, DENSE, GGML_TYPE_Q5_0, k, tokens[i]);
        }
    }
    // Distinct per-half scales and partial batches exercise both 16-value kernels.
    const int group_batches[] = {1, 2, 5, 32, 33};
    for (unsigned i = 0; i < sizeof(widths)/sizeof(widths[0]); ++i) {
        for (unsigned j = 0; j < sizeof(group_batches)/sizeof(group_batches[0]); ++j) {
            failed += check(ctx, DENSE, GGML_TYPE_Q3_K, widths[i], group_batches[j]);
            failed += check(ctx, DENSE, GGML_TYPE_Q6_K, widths[i], group_batches[j]);
        }
    }
    failed += check(ctx, ROUTED, GGML_TYPE_Q6_K, 512, 1);
    failed += check(ctx, ROUTED, GGML_TYPE_Q6_K, 512, 8);
    failed += check(ctx, FUSED, GGML_TYPE_Q6_K, 512, 1);
    failed += check(ctx, DENSE, GGML_TYPE_Q2_K, 8192, 5);
    const enum ggml_type affine_types[] = {GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q2_K};
    for (unsigned t = 0; t < sizeof(affine_types)/sizeof(affine_types[0]); ++t) {
        for (unsigned i = 0; i < sizeof(widths)/sizeof(widths[0]); ++i)
            for (unsigned j = 0; j < sizeof(batches)/sizeof(batches[0]); ++j)
                failed += check(ctx, DENSE, affine_types[t], widths[i], batches[j]);
        failed += check(ctx, ROUTED, affine_types[t], 512, 1);
        failed += check(ctx, ROUTED, affine_types[t], 512, 8);
        failed += check(ctx, FUSED, affine_types[t], 512, 1);
    }
    ggml_free(ctx);
    fprintf(stderr, "failed cases %d\n", failed);
    return failed != 0;
}
