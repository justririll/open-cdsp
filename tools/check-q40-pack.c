// Build with the ik_llama ggml hook include paths and -ffunction-sections
// -fdata-sections -Wl,--gc-sections -lm. No device is needed.
#include "../llama/open_cdsp_ggml.c"

int main(void) {
    static ocdsp_block_q4_0 blocks[32][4];
    static uint8_t slab[4096] __attribute__((aligned(128)));
    for (int r = 0; r < 32; ++r) {
        for (int b = 0; b < 4; ++b) {
            blocks[r][b].d = GGML_FP32_TO_FP16((r+b)%2 ? -1.f : 1.f);
            for (int i = 0; i < 16; ++i)
                blocks[r][b].qs[i] = i | ((15-i) << 4);
        }
    }
    g_slabs[0].host_ptr = slab;
    ocdsp_wgt_t w = {
        .src_key = blocks, .src_type = GGML_TYPE_Q4_0, .src_stride = sizeof(blocks[0]),
        .m = 32, .k_orig = 128, .k_pad = 128, .cmd_op = CMD_MATVEC_Q4_SUPER,
        .q4i8_slab_idx = -1,
    };
    if (ensure_q4i8_wgt_ex(&w, 0, 0, 0) || !w.q4i8_bias) return 1;
    for (int r = 0; r < 32; ++r) {
        int sum = 0;
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < 32; ++i) {
                unsigned v = slab[128 + b*512 + (i/8)*128 + r*4 + i%4];
                int q = (int)((v >> ((i/4%2)*4)) & 15) - 8;
                int mul = slab[r*4+b];
                sum += q*mul;
                float got = q*mul*w.q4i8_row_scale[r] + w.q4i8_bias[r*4+b];
                int expected = ((i < 16 ? i : 31-i) - 8) * ((r+b)%2 ? -1 : 1);
                if (fabsf(got - expected) > 1e-5f) return 2;
            }
        }
        if (sum != w.q4i8_wsum[r]) return 3;
    }
    puts("Q4_0 signed scales and row sums passed");
    return 0;
}
