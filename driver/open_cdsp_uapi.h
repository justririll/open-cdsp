/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef _OPEN_CDSP_UAPI_H
#define _OPEN_CDSP_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define OPEN_CDSP_IOC_MAGIC 'C'

/* mmap offsets */
#define OPEN_CDSP_MMAP_MBOX_OFF     0x00000ULL  /* 16 KB mailbox at PA 0x8b90_4000 */
#define OPEN_CDSP_MMAP_ARENA_OFF    0x10000ULL  /* 16 MB carveout arena at PA 0x8c00_0000 */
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

#endif /* _OPEN_CDSP_UAPI_H */
