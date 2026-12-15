// Run with the same deterministic inputs before and after a firmware change.
// Compare stdout byte for byte. Diagnostics and timing go to stderr.
#include "ggml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern int open_cdsp_can_mul_mat(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *);
extern int open_cdsp_mul_mat_run(const struct ggml_tensor *, const struct ggml_tensor *, struct ggml_tensor *);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){ .mem_size = 64 << 20 });
    if (!ctx) return 1;
    const int tokens[] = {1, 4, 16, 33, 128, 512, 515};
    const int rows[] = {352, 4096};
    const int k = 3072;
    srand(42);
    for (size_t i = 0; i < sizeof(rows)/sizeof(*rows); i++) {
        int m = rows[i];
        struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, m);
        unsigned char *p = w->data;
        for (size_t j = 0; j < ggml_nbytes(w); j += 18) {
            p[j] = rand() & 255;
            p[j+1] = 0x28;
            for (int c = 2; c < 18; c++) p[j+c] = rand() & 255;
        }
        for (size_t j = 0; j < sizeof(tokens)/sizeof(*tokens); j++) {
            int n = tokens[j];
            if (m > 352 && n > 128) continue;
            struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            struct ggml_tensor *y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
            for (int a = 0; a < k*n; a++) ((float *)x->data)[a] = (rand()%257-128)/128.f;
            if (!open_cdsp_can_mul_mat(w, x, y) || open_cdsp_mul_mat_run(w, x, y)) return 2;
            double start = now();
            for (int a = 0; a < 20; a++)
                if (open_cdsp_mul_mat_run(w, x, y)) return 3;
            fprintf(stderr, "m=%d n=%d %.1f us\n", m, n, (now()-start)*50000);
            for (int a = 0; a < m*n; a++)
                if (!isfinite(((float *)y->data)[a])) return 4;
            if (fwrite(y->data, sizeof(float), m*n, stdout) != (size_t)m*n) return 5;
        }
    }
    ggml_free(ctx);
    return fflush(stdout) != 0;
}
