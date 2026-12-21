#ifndef OCDSP_H
#define OCDSP_H

#include <stdint.h>
#include "open_cdsp_uapi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int fd;
    struct open_cdsp_caps caps;
    uint8_t *arena;
} oc_device;

/* Use separate opens for independent arenas with OPEN_CDSP_FEATURE_MULTI.
 * Pass -1 to open the node or an inherited descriptor
 * to duplicate it. Functions return 0 on success and -1 with errno on error. */
int oc_open(oc_device *dev, int fd);
void oc_close(oc_device *dev);
int oc_matmul(oc_device *dev, struct open_cdsp_matmul *job);
int oc_submit(oc_device *dev, struct open_cdsp_queue *batch);
int oc_render(oc_device *dev, struct open_cdsp_render *frame);

/* Premultiplied ARGB8888, back to front. Strides are in pixels.
 * Use distinct mapped source and destination buffers. Sync CPU writes for
 * device access before submission and sync the result before CPU reads. */
typedef struct {
    uint32_t handle, offset_bytes, stride;
    uint32_t x, y, width, height;
    uint32_t mode; /* 1..255 = SRC_OVER opacity, 256 = copy */
} oc_layer;

int oc_composite(oc_device *dev, uint32_t dst, uint32_t stride, uint32_t height,
                 const oc_layer *layers, uint32_t count);

static inline struct open_cdsp_cell *oc_cells(oc_device *d) { return (struct open_cdsp_cell *)d->arena; }
static inline uint8_t *oc_atlas(oc_device *d) { return d->arena + OPEN_CDSP_FONT_OFFSET; }
static inline uint8_t *oc_hd_atlas(oc_device *d) { return d->arena + OPEN_CDSP_HD_FONT_OFFSET; }
static inline const uint32_t *oc_pixels(const oc_device *d) {
    return (const uint32_t *)(d->arena + OPEN_CDSP_FRAME_OFFSET);
}

#ifdef __cplusplus
}
#endif
#endif
