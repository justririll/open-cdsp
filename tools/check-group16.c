// ARM64 CPU-only packing test. Compile with the same ggml include paths as the hook.
#include "../llama/open_cdsp_ggml.c"
#include <assert.h>

static void check_groups(struct ggml_context *ctx, enum ggml_type type, unsigned k) {
    ggml_type_traits_t traits = ggml_internal_get_type_traits(type);
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, type, k, 17);
    float row[8192];
    for (unsigned r = 0; r < 17; ++r) {
        for (unsigned i = 0; i < k; ++i)
            row[i] = (rand() % 8193 - 4096) * (int)((i / 16 + r) % 17) / 65536.f;
        traits.from_float_ref(row, (char *)w->data + r * w->nb[1], k);
    }
    ocdsp_wgt_t *p = get_or_repack_wgt(w);
    assert(p && p->compact);
    unsigned width = (k + 511) & ~511U;
    if (k == 256)
        width = 256;
    unsigned codes = type == GGML_TYPE_Q6_K ? width : width / 2;
    unsigned scales = width < 512 ? 128 : width / 4;
    unsigned affine = type == GGML_TYPE_Q2_K;
    unsigned planes = scales * (1 + affine);
    assert(p->total_bytes == 17 * (codes + planes));
    for (unsigned r = 0; r < 17; ++r) {
        traits.to_float((char *)w->data + r * w->nb[1], row, k);
        uint8_t *q = g_slabs[0].host_ptr + p->slab_off + r * (codes + planes);
        const float *d = (const float *)(q + codes);
        for (unsigned i = 0; i < width; ++i) {
            unsigned lane = i / 512 * 32 + (i / 16 % 8) * 4 + (width == 256 ? 1 : 3) - i / 128 % 4;
            int value = type == GGML_TYPE_Q6_K
                            ? (int8_t)q[i]
                            : (int)((q[i / 256 * 128 + i % 128] >> (i / 128 % 2 * 4)) & 15) - 8;
            float bias = affine ? d[scales / 4 + i / 16] : 0;
            assert(value * d[lane] + bias == (i < k ? row[i] : 0));
        }
    }
    float inputs[4][8192];
    const float *rows[] = {inputs[0], inputs[1], inputs[2], inputs[3]};
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned i = 0; i < k; ++i)
            inputs[t][i] = (i % 16 ? rand() % 255 - 127 : 127) * ((1 << ((t + i / 16) % 5)) / 512.f);
    for (unsigned n = 1; n <= 4; ++n) {
        unsigned count = n == 1 ? 1 : 4;
        uint8_t *x = malloc(count * (width + planes));
        assert(x);
        memset(x, 0xab, count * (width + planes));
        pack_group16(x, rows, n, count, p);
        for (unsigned t = 0; t < count; ++t) {
            if (affine) {
                const float *sums = (const float *)(x + count * (width + scales) + t * scales);
                for (unsigned b = 0; b < scales / 4; ++b) {
                    float sum = 0;
                    if (t < n && b * 16 < k)
                        for (unsigned j = 0; j < 16; ++j) sum += inputs[t][b * 16 + j];
                    assert(sums[b] == sum);
                }
            }
            for (unsigned i = 0; i < width; ++i) {
                unsigned lane = i / 16 % 8 * 4 + (width == 256 ? 1 : 3) - i / 128 % 4;
                unsigned chunk = i / 512 * 2560;
                unsigned qi = count == 1 ? i : chunk + (i / 256 % 2 * 4 + t) * 256 + i % 256;
                unsigned di =
                    count == 1 ? width + i / 512 * 128 : chunk + (width == 256 ? 1024 : 2048) + t * 128;
                float got = (int8_t)x[qi] * ((float *)(x + di))[lane];
                assert(got == (i < k && t < n ? inputs[t][i] : 0));
            }
        }
        free(x);
    }
}

int main(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 32 << 20});
    assert(ctx);
    g_api = g_short = g_group16 = g_group16_affine = g_q8_batch = 1;
    g_num_slabs = 1;
    g_slabs[0].size = 32 << 20;
    g_slabs[0].host_ptr = aligned_alloc(4096, g_slabs[0].size);
    assert(g_slabs[0].host_ptr);
    for (unsigned k = 256; k <= 8192; k += 256) {
        check_groups(ctx, GGML_TYPE_Q2_K, k);
        check_groups(ctx, GGML_TYPE_Q3_K, k);
        check_groups(ctx, GGML_TYPE_Q6_K, k);
    }
    free(g_slabs[0].host_ptr);
    ggml_free(ctx);
    puts("96 Q2_K, Q3_K and Q6_K shapes, all weights and packed inputs match");
}
