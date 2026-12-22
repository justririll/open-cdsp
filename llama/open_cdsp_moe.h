#ifndef OPEN_CDSP_MOE_H
#define OPEN_CDSP_MOE_H
#include "open_cdsp_uapi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define OCDSP_MIB (1ULL << 20)
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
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

static inline int ocdsp_moe_pread_full(int fd, void *buf, size_t bytes, off_t pos) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t r = pread(fd, (uint8_t *)buf + done, bytes - done, pos + (off_t)done);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static inline void *ocdsp_moe_thp_copy(int fd, off_t pos, size_t bytes) {
    const size_t align = 2u << 20;
    uint8_t *raw = mmap(NULL, bytes + align, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return MAP_FAILED;
    uint8_t *buf = (uint8_t *)(((uintptr_t)raw + align - 1) & ~(align - 1));
    size_t skip = (size_t)(buf - raw);
    if (skip) munmap(raw, skip);
    size_t tail = align - skip;
    if (tail) munmap(buf + bytes, tail);
    madvise(buf, bytes, MADV_HUGEPAGE);
    size_t chunk = 64u << 20;
    const char *ce = getenv("OPEN_CDSP_MOE_THP_CHUNK_MB");
    if (ce && ce[0]) {
        long mb = atol(ce);
        if (mb > 0) chunk = (size_t)mb << 20;
    }
    chunk = (chunk + align - 1) & ~(align - 1);
    for (size_t off = 0; off < bytes; off += chunk) {
        size_t n = bytes - off < chunk ? bytes - off : chunk;
        if (ocdsp_moe_pread_full(fd, buf + off, n, pos + (off_t)off)) {
            munmap(buf, bytes);
            return MAP_FAILED;
        }
        madvise(buf + off, n, MADV_COLLAPSE);
        posix_fadvise(fd, pos + (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
    }
    return buf;
}

static inline uint64_t ocdsp_moe_huge_free_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    uint64_t free_pages = 0, page_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        sscanf(line, "HugePages_Free: %lu", (unsigned long *)&free_pages);
        sscanf(line, "Hugepagesize: %lu kB", (unsigned long *)&page_kb);
    }
    fclose(f);
    return free_pages * page_kb * 1024ULL;
}

static inline void *ocdsp_moe_huge_copy(int fd, off_t pos, size_t bytes) {
    const size_t align = 2u << 20;
    if (bytes % align || ocdsp_moe_huge_free_bytes() < bytes) return MAP_FAILED;
    uint8_t *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
    if (buf == MAP_FAILED) return MAP_FAILED;
    size_t chunk = 64u << 20;
    const char *ce = getenv("OPEN_CDSP_MOE_HUGETLB_CHUNK_MB");
    if (ce && ce[0]) {
        long mb = atol(ce);
        if (mb > 0) chunk = (size_t)mb << 20;
    }
    chunk = (chunk + align - 1) & ~(align - 1);
    for (size_t off = 0; off < bytes; off += chunk) {
        size_t n = bytes - off < chunk ? bytes - off : chunk;
        if (ocdsp_moe_pread_full(fd, buf + off, n, pos + (off_t)off)) {
            munmap(buf, bytes);
            return MAP_FAILED;
        }
        posix_fadvise(fd, pos + (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
    }
    return buf;
}

static inline int ocdsp_moe_pin(int device, int fd, const struct ocdsp_moe_index *h,
                                unsigned layer, struct open_cdsp_moe *m) {
    static const unsigned size[] = {144,144,148,8};
    if (layer>=40) return -1;
    off_t pos = (2+layer*444)*OCDSP_MIB;
    const char *huge_env = getenv("OPEN_CDSP_MOE_HUGETLB");
    int use_huge = huge_env && huge_env[0] == '1';
    const char *thp_env = getenv("OPEN_CDSP_MOE_THP");
    int use_thp = thp_env && thp_env[0] == '1';
    m->shared_q6 = h->tensor[layer][7].kind==7;
    for (unsigned i=0;i<4;i++) {
        size_t bytes = size[i]*OCDSP_MIB;
        void *p = MAP_FAILED;
        int huge_err = 0;
        if (use_huge) {
            p = ocdsp_moe_huge_copy(fd, pos, bytes);
            if (p == MAP_FAILED) huge_err = errno;
        }
        if (p == MAP_FAILED && use_thp) p = ocdsp_moe_thp_copy(fd, pos, bytes);
        if (p == MAP_FAILED) {
            p = mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,pos);
            if (p != MAP_FAILED) madvise(p,bytes,MADV_HUGEPAGE);
        }
        if (p==MAP_FAILED) {
            fprintf(stderr,"ocdsp_moe_pin: layer=%u slab=%u mmap failed huge_err=%d errno=%d free_mb=%llu\n",
                    layer, i, huge_err, errno,
                    (unsigned long long)(ocdsp_moe_huge_free_bytes()>>20));
            goto fail;
        }
        struct open_cdsp_map_req req={.user_addr=(uintptr_t)p,.size=bytes};
        int rc=ioctl(device,OPEN_CDSP_IOC_MAP_WEIGHTS,&req);
        int ierr = errno;
        munmap(p,bytes);
        if (rc) {
            fprintf(stderr,"ocdsp_moe_pin: layer=%u slab=%u ioctl failed rc=%d errno=%d huge=%d\n",
                    layer, i, rc, ierr, use_huge);
            errno = ierr;
            goto fail;
        }
        m->weights[i]=req.handle;
        pos+=bytes;
    }
    return 0;
fail:
    ocdsp_moe_release(device,m);
    return -1;
}
#endif
