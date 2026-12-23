/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef _OPEN_CDSP_UAPI_H
#define _OPEN_CDSP_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define OPEN_CDSP_IOC_MAGIC 'C'

/* mmap offsets */
#define OPEN_CDSP_MMAP_MBOX_OFF     0x00000ULL  /* 16 KB mailbox at PA 0x8b90_4000 */
#define OPEN_CDSP_MMAP_ARENA_OFF    0x10000ULL  /* 16 MB carveout arena at PA 0x8c00_0000 (WC) */
#define OPEN_CDSP_MMAP_ARENA_WB_OFF 0x20000ULL  /* 16 MB carveout arena, cached WB (no WC alias) */
#define OPEN_CDSP_MMAP_PHYS_BASE    0x10000000ULL /* + (handle << 24) for ALLOC_PHYS */

struct open_cdsp_alloc_req {
	__u64 size;        /* in: bytes (rounded up to 4KB, max 4MB per chunk) */
	__u64 phys_addr;   /* out: real 36-bit physical address for CDSP */
	__u64 mmap_off;    /* out: offset to pass to mmap() */
	__u32 handle;      /* out: buffer handle */
	__u32 flags;       /* in: reserved */
};

struct open_cdsp_bw_req {
	__u32 avg_kbps;
	__u32 peak_kbps;
};

struct open_cdsp_map_req {
	__u64 user_addr;   /* in: page-aligned userspace VA */
	__u64 size;        /* in: page-aligned byte length */
	__u64 iova;        /* out: contiguous IOVA/PA for CDSP */
	__u32 handle;      /* out: buffer handle */
	__u32 flags;       /* in: reserved (0) */
};

#define OPEN_CDSP_SYNC_FOR_DEVICE 0
#define OPEN_CDSP_SYNC_FOR_CPU    1

struct open_cdsp_sync_req {
	__u32 handle;
	__u32 dir;         /* OPEN_CDSP_SYNC_FOR_DEVICE or _FOR_CPU */
};

struct open_cdsp_dmabuf_req {
	__s32 fd;          /* in: dma-buf file descriptor */
	__u32 flags;       /* in: reserved (0) */
	__u64 size;        /* out: mapped byte length */
	__u64 iova;        /* out: 36-bit CDSP PA (SID << 32 | IOVA) */
	__u32 handle;      /* out: buffer handle */
	__u32 reserved;
};

#define OPEN_CDSP_IOC_SET_BW    _IOW(OPEN_CDSP_IOC_MAGIC, 1, struct open_cdsp_bw_req)
#define OPEN_CDSP_IOC_MAP_USER  _IOWR(OPEN_CDSP_IOC_MAGIC, 2, struct open_cdsp_map_req)
#define OPEN_CDSP_IOC_UNMAP     _IOW(OPEN_CDSP_IOC_MAGIC, 3, __u32)
#define OPEN_CDSP_IOC_SYNC_BUF  _IOW(OPEN_CDSP_IOC_MAGIC, 4, struct open_cdsp_sync_req)
#define OPEN_CDSP_IOC_ALLOC_PHYS _IOWR(OPEN_CDSP_IOC_MAGIC, 5, struct open_cdsp_alloc_req)

/* ABI 1. Bit (1U << format) in formats indicates support. */
#define OPEN_CDSP_ABI_VERSION 1
#define OPEN_CDSP_Q4_VECTOR  0
#define OPEN_CDSP_Q8_VECTOR  1
#define OPEN_CDSP_Q4_BATCH   2
#define OPEN_CDSP_Q4_HMX     3
#define OPEN_CDSP_Q8_BATCH   4
#define OPEN_CDSP_INT8       5
#define OPEN_CDSP_HMX_U8S8   6
#define OPEN_CDSP_HMX_Q4_INT8 7

#define OPEN_CDSP_FEATURE_SHORT_K  (1U << 0)
#define OPEN_CDSP_FEATURE_AFFINE   (1U << 1)
#define OPEN_CDSP_FEATURE_QUEUE    (1U << 2)
#define OPEN_CDSP_FEATURE_RENDER  (1U << 3)
#define OPEN_CDSP_FEATURE_GROUP16  (1U << 5)
#define OPEN_CDSP_MATMUL_GROUP16   (1U << 2)
#define OPEN_CDSP_FEATURE_MULTI    (1U << 6)
#define OPEN_CDSP_FEATURE_Q8_AFFINE (1U << 7)
#define OPEN_CDSP_FEATURE_GROUP16_AFFINE (1U << 8)
#define OPEN_CDSP_FEATURE_SHARED_PLANE (1U << 9)
#define OPEN_CDSP_MATMUL_SHARED_PLANE  (1U << 3)
#define OPEN_CDSP_FEATURE_HMX_DECODE (1U << 10)
#define OPEN_CDSP_MATMUL_PIPELINE (1U << 4)
#define OPEN_CDSP_MATMUL_Q6_U8    (1U << 5)
#define OPEN_CDSP_FEATURE_PIPELINE (1U << 11)
#define OPEN_CDSP_FEATURE_DMABUF   (1U << 12)
#define OPEN_CDSP_FEATURE_NPUSR    (1U << 13)
#define OPEN_CDSP_FEATURE_NN_OPS   (1U << 14)
#define OPEN_CDSP_FEATURE_MAILBOX_QUARANTINE (1U << 15)
#define OPEN_CDSP_FEATURE_FSR_LITE (1U << 25)
#define OPEN_CDSP_QUEUE_MAX 32
#define OPEN_CDSP_MATMUL_AFFINE    (1U << 1)

struct open_cdsp_caps {
	__u32 abi;
	__u32 firmware;
	__u32 formats;
	__u32 arena_bytes;
	__u32 alignment;
	__u32 features;
	__u32 reserved[2];
};

/* W[M,K], X[N,K], Y[N,M]. All offsets in bytes, X and Y in the arena.
 * weight_handle is a MAP_USER handle, or zero for arena-resident weights.
 * The layout depends on format. See driver/README.md.
 */
struct open_cdsp_matmul {
	__u32 format;
	__u32 m, k, n;
	__u32 weight_handle;
	__u32 weight_offset;
	__u32 x_offset;
	__u32 y_offset;
	__u32 flags;          /* OPEN_CDSP_MATMUL_* */
	__u32 cycles;         /* out */
	__u32 result[2];      /* out: firmware counters or shape */
};

struct open_cdsp_queue {
	__u32 count;
	__u32 completed;
	struct open_cdsp_matmul jobs[OPEN_CDSP_QUEUE_MAX];
};

/* Render surface in the shared arena. The font has 1024 A8 masks. */
#define OPEN_CDSP_COLS 80
#define OPEN_CDSP_ROWS 24
#define OPEN_CDSP_WIDTH 960
#define OPEN_CDSP_HEIGHT 576
#define OPEN_CDSP_FONT_OFFSET 0x10000
#define OPEN_CDSP_FRAME_OFFSET 0x100000
#define OPEN_CDSP_FX 1U
#define OPEN_CDSP_RESET 2U
#define OPEN_CDSP_HIDPI 8U
#define OPEN_CDSP_HD_FONT_OFFSET 0xa00000U
#define OPEN_CDSP_FEATURE_HIDPI (1U << 4)
#define OPEN_CDSP_CURSOR 1024U
#define OPEN_CDSP_UNDERLINE 2048U
#define OPEN_CDSP_OPAQUE 0x01000000U
struct open_cdsp_cell {
	__u32 glyph, fg, bg;
};
struct open_cdsp_render {
	__u32 frame, flags, point, cycles;
};
#define OPEN_CDSP_IOC_RENDER _IOWR(OPEN_CDSP_IOC_MAGIC, 9, struct open_cdsp_render)
#define OPEN_CDSP_IOC_SUBMIT _IOWR(OPEN_CDSP_IOC_MAGIC, 8, struct open_cdsp_queue)
#define OPEN_CDSP_IOC_GET_CAPS _IOR(OPEN_CDSP_IOC_MAGIC, 6, struct open_cdsp_caps)
#define OPEN_CDSP_IOC_MATMUL _IOWR(OPEN_CDSP_IOC_MAGIC, 7, struct open_cdsp_matmul)
#define OPEN_CDSP_IOC_MATMUL_START _IOWR(OPEN_CDSP_IOC_MAGIC, 10, struct open_cdsp_matmul)
#define OPEN_CDSP_IOC_MATMUL_WAIT  _IOWR(OPEN_CDSP_IOC_MAGIC, 11, struct open_cdsp_matmul)
#define OPEN_CDSP_IOC_SUBMIT_START _IOWR(OPEN_CDSP_IOC_MAGIC, 12, struct open_cdsp_queue)
#define OPEN_CDSP_IOC_SUBMIT_WAIT  _IOWR(OPEN_CDSP_IOC_MAGIC, 13, struct open_cdsp_queue)
struct open_cdsp_npusr_req {
	__u32 input_handle;
	__u32 input_len;
	__u32 weights_handle;
	__u32 weights_len;
	__u32 output_handle;
	__u32 output_len;
	__u32 w2, h2;
	__u32 n_layers;
	__u32 iters;
	__u32 cb_in[16];
	__u32 cb_out[16];
	__u64 usecs;          /* out */
	__u64 phases[4];      /* out: [hmx, shifts, in_copy, out_copy] */
};

struct open_cdsp_npumf_req {
	__u32 input_handle;
	__u32 input_len;
	__u32 weights_handle;
	__u32 weights_len;
	__u32 output_handle;
	__u32 output_len;
	__u32 scratch_handle;
	__u32 scratch_len;
	__u32 flags;
	__u32 reserved;
	__s32 stages[128];    /* 8 x 16 int32 descriptors (stages.bin) */
	__u64 usecs;          /* out */
	__u64 phases[8];      /* out */
};

#define OPEN_CDSP_NN_RMSNORM       0
#define OPEN_CDSP_NN_ROPE          1
#define OPEN_CDSP_NN_SWIGLU        2
#define OPEN_CDSP_NN_ADD           3
#define OPEN_CDSP_NN_DEQUANT_Q4I8  4
#define OPEN_CDSP_NN_GQA_ATTN      5
#define OPEN_CDSP_NN_QUANT_Q4I8    6
#define OPEN_CDSP_NN_DEQUANT_SWIGLU 7
#define OPEN_CDSP_NN_COMPOSITE      8 /* 4T HVX ARGB8888 Porter-Duff SRC_OVER layer compositor */

/* As COMPOSITE, with source width/height in the raw fparam words (1..16384). */
#define OPEN_CDSP_NN_BLIT           9

/* Eight source words: kind, BGRA colors A/B, radius, border/blur, size, offset, reserved.
 * Size and offset use low 16 bits for X, high 16 for Y. */
#define OPEN_CDSP_NN_PAINT          10
/* Graph only. Native 512x2048 Q4_0, Q8 activation + 64 float scales, FP32 output. */
#define OPEN_CDSP_NN_Q40_DIRECT     11
#define OPEN_CDSP_FEATURE_Q40_DIRECT (1U << 16)
/* Q40_DIRECT aux0=1 selects 64-row interleaved tiles instead of GGUF order. */
#define OPEN_CDSP_FEATURE_Q40_TILES (1U << 17)
/* aux0=2 requires a compact group of 1..8 tiled (up,gate) pairs with
 * identical fparam0 (SwiGLU limit). The up slot receives the result.
 * The first u32 of the gate slot publishes the 1-based pair index after
 * syncht. Clear it before submission and wait for ioctl before arena reuse. */
#define OPEN_CDSP_FEATURE_Q40_SWIGLU (1U << 18)
/* One X1E MoE layer, arena input/output are 2048 floats each.
 * Weight IDs are MAP_WEIGHTS handles local to this open file.
 * up, gate, tiled down, packed router/shared. */
struct open_cdsp_moe {
    __u32 weights[4];
    __u32 input, output, shared_q6, limit;
    __u32 cycles, experts[8];
    __u32 uniq; /* unique routed experts for N>1 (out); shared_q6 bits 9:1 = nrows-1 */
};
/* Graph only. 512-row tiles with 2048 columns. aux0 bits 4:0 = format:
 * 0 Q4_K, 1 Q6_K, 8 packed Q6_K, 9 packed Q6_K 53-vector, 16 BF16 router,
 * 17 packed Q4_0 (2048 columns, 512-row blocks). aux0 bits 6:5 = nrows-1 (1..4).
 * Buffers: tiled weights (read only), F32 input (K*nrows), F32 output (M*nrows). */
#define OPEN_CDSP_NN_DENSE_K 12
/* aux0 bits 2:1 select DMA, repeated hot tile, or setup probes.
 * Only mode zero produces a projection. Probe output is undefined. */
/* aux0 bit 3 selects 53-vector Q6_K instead of 69-vector Q6_K. */
/* n=32..16384 by 32, count=256..8192 by 256. aux0=16 is the
 * 2048x128 BF16 indexer expanded to the 256-row F32 router layout. */
/* Fused hyper-connection block. n=8192, count=256. aux0 bit 0/1 selects the
 * 53-vector Q6_K layout for down+inject and up respectively; bit 2 enables
 * the super-fused RMSNorm + multi-add path. In super mode bufs[0] appends
 * norm_w (8192 f32) and a 128-byte parameter header (eps, mix scale, nadd,
 * unary, norm groups); bufs[3] receives the 2048-float mixed result.
 * aux0 bits 4:3 = nrows-1 (1..4). aux1 is the activation: 7=SIGMOID, 10=SILU.
 * fparam0/fparam1 are the SCALE factor and bias as IEEE-754 bits.
 * bufs: [packed down(256)+inject(4)
 * padded to 288 rows], [packed up 8192 rows], [arena X 8192 f32], [arena up
 * output 8192 f32], [arena inject output 32 f32]. */
#define OPEN_CDSP_NN_HC_FUSED 13
/* Firmware 27/28: HMX 32x32 prefill projections over the same packed 37-vector
 * Q4_K / 53-vector Q6_K weights as DENSE_K/HC_FUSED. DENSE_HMX aux0 bits 4:0
 * are the base format (0 or 9) and bits 9:5 are nrows-1 (1..32); buffers are
 * [packed weights, F32 X, F32 Y]. HC_HMX uses aux0 bits 2:0 as HC_FUSED and
 * bits 7:3 as nrows-1 (1..32); bufs[4] inject output is nrows*16 bytes. */
#define OPEN_CDSP_NN_DENSE_HMX 14
#define OPEN_CDSP_NN_HC_HMX 15
#define OPEN_CDSP_FEATURE_PREFILL_HMX (1U << 28)
#define OPEN_CDSP_FEATURE_HC_FUSED (1U << 24)
#define OPEN_CDSP_FEATURE_DENSE_WIDE (1U << 23)
#define OPEN_CDSP_FEATURE_Q6_PACKED (1U << 22)
#define OPEN_CDSP_FEATURE_DENSE_PROBE (1U << 21)
#define OPEN_CDSP_FEATURE_DENSE_K (1U << 20)
#define OPEN_CDSP_FEATURE_MOE (1U << 19)
/* Firmware 26+: N=1..4 dense/HC/MoE and packed Q4_0 dense (base 17). */
#define OPEN_CDSP_FEATURE_MULTI_N (1U << 26)
#define OPEN_CDSP_FEATURE_DENSE_Q40 (1U << 27)
#define OPEN_CDSP_IOC_MOE _IOWR(OPEN_CDSP_IOC_MAGIC, 20, struct open_cdsp_moe)
#define OPEN_CDSP_IOC_MAP_WEIGHTS _IOWR(OPEN_CDSP_IOC_MAGIC, 19, struct open_cdsp_map_req)

#define OPEN_CDSP_GRAPH_MAX        64
#define OPEN_CDSP_GRAPH_NODE_NN    0
#define OPEN_CDSP_GRAPH_NODE_Q4I8  1

struct open_cdsp_nn_buf {
	__u32 handle;  /* 0 = 16 MB shared arena; >0 = MAP_USER / MAP_DMABUF handle */
	__u32 offset;  /* byte offset inside arena or mapped buffer */
	__u32 len;     /* byte length (0 = unused / NULL) */
	__u32 reserved;
};

struct open_cdsp_nn_op {
	__u32 op;
	__u32 n;
	__u32 count;
	__u32 aux0;
	__u32 aux1;
	__u32 aux2;
	__u32 fparam0; /* IEEE-754 f32 bits */
	__u32 fparam1; /* IEEE-754 f32 bits */
	struct open_cdsp_nn_buf bufs[6]; /* [a, b, c, d, e, f] */
	__u32 cycles;  /* out */
	__u32 reserved;
};

struct open_cdsp_graph_node {
	__u32 kind; /* OPEN_CDSP_GRAPH_NODE_NN or OPEN_CDSP_GRAPH_NODE_Q4I8 */
	__u32 reserved;
	union {
		struct open_cdsp_nn_op nn;
		struct open_cdsp_matmul mm;
	} u;
};

struct open_cdsp_graph {
	__u32 count;
	__u32 completed;
	__u32 total_cycles;
	__u32 reserved;
	struct open_cdsp_graph_node nodes[OPEN_CDSP_GRAPH_MAX];
};

#define OPEN_CDSP_IOC_MAP_DMABUF   _IOWR(OPEN_CDSP_IOC_MAGIC, 14, struct open_cdsp_dmabuf_req)
#define OPEN_CDSP_IOC_NPUSR        _IOWR(OPEN_CDSP_IOC_MAGIC, 15, struct open_cdsp_npusr_req)
#define OPEN_CDSP_IOC_NPUMF        _IOWR(OPEN_CDSP_IOC_MAGIC, 16, struct open_cdsp_npumf_req)
#define OPEN_CDSP_IOC_NN_OP        _IOWR(OPEN_CDSP_IOC_MAGIC, 17, struct open_cdsp_nn_op)
#define OPEN_CDSP_IOC_NN_GRAPH     _IOWR(OPEN_CDSP_IOC_MAGIC, 18, struct open_cdsp_graph)

/* FSR 4.1.2 Lite fixed 540x960 int8 network (firmware 24+). */
struct open_cdsp_fsr_req {
	__u32 input_handle;
	__u32 input_len;
	__u32 weights_handle;
	__u32 weights_len;
	__u32 output_handle;
	__u32 output_len;
	__u32 scratch_handle;
	__u32 scratch_len;
	__u32 flags;
	__u32 reserved;
	__u64 usecs;          /* out */
	__u64 phases[8];      /* out */
};
#define OPEN_CDSP_IOC_FSR _IOWR(OPEN_CDSP_IOC_MAGIC, 21, struct open_cdsp_fsr_req)

#endif /* _OPEN_CDSP_UAPI_H */
