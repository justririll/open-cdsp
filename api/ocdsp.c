#include "ocdsp.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

void oc_close(oc_device *d) {
    if (d->arena)
        munmap(d->arena, d->caps.arena_bytes);
    if (d->fd >= 0)
        close(d->fd);
    *d = (oc_device){.fd = -1};
}

int oc_open(oc_device *d, int fd) {
    *d = (oc_device){.fd = -1};
    d->fd = fd < 0 ? open("/dev/open-cdsp", O_RDWR | O_CLOEXEC | O_SYNC) : fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (d->fd < 0)
        return -1;
    if (ioctl(d->fd, OPEN_CDSP_IOC_GET_CAPS, &d->caps))
        goto fail;
    if (d->caps.abi != OPEN_CDSP_ABI_VERSION || d->caps.arena_bytes != (16u << 20)) {
        errno = EPROTO;
        goto fail;
    }
    struct open_cdsp_bw_req bw = {20000000, 20000000};
    if (ioctl(d->fd, OPEN_CDSP_IOC_SET_BW, &bw))
        goto fail;
    void *base =
        mmap(NULL, d->caps.arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, d->fd, OPEN_CDSP_MMAP_ARENA_OFF);
    if (base == MAP_FAILED)
        goto fail;
    d->arena = base;
    return 0;
fail:
    {
        int saved = errno;
        oc_close(d);
        errno = saved;
        return -1;
    }
}

int oc_matmul(oc_device *d, struct open_cdsp_matmul *job) { return ioctl(d->fd, OPEN_CDSP_IOC_MATMUL, job); }

int oc_submit(oc_device *d, struct open_cdsp_queue *batch) {
    if (!(d->caps.features & OPEN_CDSP_FEATURE_QUEUE)) {
        errno = ENOTSUP;
        return -1;
    }
    return ioctl(d->fd, OPEN_CDSP_IOC_SUBMIT, batch);
}

int oc_render(oc_device *d, struct open_cdsp_render *frame) {
    if (!(d->caps.features & OPEN_CDSP_FEATURE_RENDER)) {
        errno = ENOTSUP;
        return -1;
    }
    return ioctl(d->fd, OPEN_CDSP_IOC_RENDER, frame);
}

int oc_composite(oc_device *dev, uint32_t dst, uint32_t stride, uint32_t height,
                 const oc_layer *layers, uint32_t count) {
    if (!dev || !layers || !count || count > OPEN_CDSP_GRAPH_MAX ||
        (uint64_t)stride * height > UINT32_MAX / 4) {
        errno = EINVAL;
        return -1;
    }
    struct open_cdsp_graph graph = {.count = count};
    for (uint32_t i = 0; i < count; ++i) {
        const oc_layer *l = &layers[i];
        if (!l->width || !l->height || !l->mode || l->mode > 256 || l->handle == dst ||
            l->offset_bytes % 4 || l->stride < l->width ||
            l->x > stride || l->width > stride - l->x ||
            l->y > height || l->height > height - l->y ||
            (uint64_t)(l->height - 1) * l->stride + l->width > (UINT32_MAX - l->offset_bytes) / 4) {
            errno = EINVAL;
            return -1;
        }
        graph.nodes[i].kind = OPEN_CDSP_GRAPH_NODE_NN;
        struct open_cdsp_nn_op *op = &graph.nodes[i].u.nn;
        op->op = OPEN_CDSP_NN_COMPOSITE;
        op->n = l->width;
        op->count = l->height;
        op->aux0 = stride;
        op->aux1 = l->stride;
        op->aux2 = l->mode;
        op->bufs[0].handle = dst;
        op->bufs[0].offset = (l->y * stride + l->x) * 4;
        op->bufs[0].len = ((l->height - 1) * stride + l->width) * 4;
        op->bufs[1].handle = l->handle;
        op->bufs[1].offset = l->offset_bytes;
        op->bufs[1].len = ((l->height - 1) * l->stride + l->width) * 4;
    }
    return ioctl(dev->fd, OPEN_CDSP_IOC_NN_GRAPH, &graph);
}
