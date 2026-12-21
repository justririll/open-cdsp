#ifndef OPEN_CDSP_MOE_H
#define OPEN_CDSP_MOE_H
#include "open_cdsp_uapi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define OCDSP_MIB (1ULL << 20)
struct ocdsp_moe_index {
    char magic[8];
    uint64_t dev, ino, size, mtime, ctime;
    struct { uint64_t offset, kind; } tensor[40][8];
};

static inline int ocdsp_moe_index_read(int fd, int model, struct ocdsp_moe_index *h) {
    struct stat s, cache;
    if (fd < 0 || fstat(fd,&cache) || fstat(model,&s) ||
        cache.st_size != (2+40*444)*OCDSP_MIB ||
        pread(fd,h,sizeof(*h),0) != sizeof(*h) || memcmp(h->magic,"OCDMOE01",8)) return -1;
    if (h->dev != s.st_dev || h->ino != s.st_ino || h->size != (uint64_t)s.st_size ||
        h->mtime != s.st_mtim.tv_sec*1000000000ULL+s.st_mtim.tv_nsec ||
        h->ctime != s.st_ctim.tv_sec*1000000000ULL+s.st_ctim.tv_nsec) {
        errno = ESTALE;
        return -1;
    }
    const unsigned sizes[] = {144<<20,144<<20,144<<20,2<<20,8192,589824,589824,860160};
    for (unsigned l=0;l<40;l++) for (unsigned j=0;j<8;j++) {
        uint64_t k=h->tensor[l][j].kind, off=h->tensor[l][j].offset;
        if ((k!=j && !(j==7 && k==8)) || off>h->size ||
            (k==8 ? 589824 : sizes[j]) > h->size-off) return -1;
    }
    return 0;
}

static inline void ocdsp_moe_release(int device, struct open_cdsp_moe *m) {
    for (unsigned i=0;i<4;i++) if (m->weights[i]) {
        if (!ioctl(device,OPEN_CDSP_IOC_UNMAP,&m->weights[i])) m->weights[i]=0;
    }
}

static inline int ocdsp_moe_pin(int device, int fd, const struct ocdsp_moe_index *h,
                                unsigned layer, struct open_cdsp_moe *m) {
    static const unsigned size[] = {144,144,148,8};
    if (layer>=40) return -1;
    off_t pos = (2+layer*444)*OCDSP_MIB;
    m->shared_q6 = h->tensor[layer][7].kind==7;
    for (unsigned i=0;i<4;i++) {
        size_t bytes = size[i]*OCDSP_MIB;
        void *p=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,pos);
        if (p==MAP_FAILED) goto fail;
        madvise(p,bytes,MADV_HUGEPAGE);
        struct open_cdsp_map_req req={.user_addr=(uintptr_t)p,.size=bytes};
        int rc=ioctl(device,OPEN_CDSP_IOC_MAP_WEIGHTS,&req);
        munmap(p,bytes);
        if (rc) goto fail;
        m->weights[i]=req.handle;
        pos+=bytes;
    }
    return 0;
fail:
    ocdsp_moe_release(device,m);
    return -1;
}
#endif
