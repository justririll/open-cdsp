// Usage: check-q40-direct model.gguf byte-offset-of-512x2048-Q4_0 [experts]
#include "open_cdsp_uapi.h"
#include "open_cdsp_q40.h"
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(test) do { if (!(test)) { perror(#test); return 1; } } while (0)
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    unsigned count = argc == 4 ? strtoul(argv[3], NULL, 0) : 1;
    if (!count || count > OPEN_CDSP_GRAPH_MAX) return 2;
    int fd = open("/dev/open-cdsp", O_RDWR | O_SYNC);
    int file = open(argv[1], O_RDONLY);
    CHECK(fd >= 0 && file >= 0);
    // The driver enables the NSP power vote together with the bandwidth request.
    struct open_cdsp_bw_req bw = {135000000U, 135000000U};
    CHECK(!ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw));
    size_t off = strtoull(argv[2], NULL, 0), mask = sysconf(_SC_PAGESIZE)-1;
    size_t delta = off & mask, len = (589824*count + delta + mask) & ~mask;
    uint8_t *map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, file, off-delta);
    int8_t *x = mmap(NULL, 16<<20, PROT_READ|PROT_WRITE, MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
    CHECK(map != MAP_FAILED && x != MAP_FAILED);
    struct open_cdsp_caps caps;
    CHECK(!ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps));
    CHECK(caps.features & OPEN_CDSP_FEATURE_Q40_DIRECT);
    struct open_cdsp_map_req req = {.user_addr=(uintptr_t)map, .size=len};
    int tiles = getenv("OPEN_CDSP_Q40_TILES") != NULL;
    const char *arg = getenv("Q40_TEST_LIMIT");
    int fused = arg != NULL;
    float limit = fused ? strtof(arg, NULL) : 0;
    if (fused) CHECK(tiles && (caps.features & OPEN_CDSP_FEATURE_Q40_SWIGLU));
    if (tiles) {
        CHECK(caps.features & OPEN_CDSP_FEATURE_Q40_TILES);
        req.size = (589824*count + mask) & ~mask;
        uint8_t *packed = mmap(NULL,req.size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        CHECK(packed != MAP_FAILED);
        for (unsigned i=0; i<count; ++i)
            ocdsp_pack_q40_tiles(packed+i*589824,map+delta+i*589824);
        req.user_addr = (uintptr_t)packed;
    }
    CHECK(!ioctl(fd, OPEN_CDSP_IOC_MAP_WEIGHTS, &req));
    for (int i=0; i<2048; ++i) x[i]=(i*73%255)-127;
    float *scales = (float *)(x+2048), *y = (float *)(x+4096);
    for (int i=0; i<64; ++i) scales[i]=(1+i%7)*0.0009765625f;
    struct open_cdsp_graph g = {.count=count};
    struct open_cdsp_nn_op *op = &g.nodes[0].u.nn;
    memcpy(&op->fparam0,&limit,sizeof(limit));
    op->aux0=fused ? 2 : tiles; op->op=OPEN_CDSP_NN_Q40_DIRECT; op->n=512; op->count=2048;
    op->bufs[0]=(struct open_cdsp_nn_buf){req.handle, tiles ? 0 : delta, 589824, 0};
    op->bufs[1].len=2304;
    op->bufs[2]=(struct open_cdsp_nn_buf){0,4096,2048,0};
    for (unsigned i = 1; i < count; ++i) {
        g.nodes[i] = g.nodes[0];
        g.nodes[i].u.nn.bufs[0].offset += i*589824;
        g.nodes[i].u.nn.bufs[2].offset += i*2048;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (fused && (count > 16 || count%2)) {
        CHECK(ioctl(fd,OPEN_CDSP_IOC_NN_GRAPH,&g) < 0);
        return 0;
    }
    CHECK(!ioctl(fd,OPEN_CDSP_IOC_NN_GRAPH,&g) && g.completed==count);
    if (fused) for (unsigned i=0; i<count/2; ++i) {
        uint32_t ready;
        memcpy(&ready,y+i*1024+512,sizeof(ready));
        CHECK(ready==i+1);
    }
    double up[512];
    double err=0, norm=0;
    for (unsigned r=0; r<512*count; ++r) {
        double ref=0;
        for (int b=0; b<64; ++b) {
            uint8_t *p=map+delta+r*1152+b*18;
            _Float16 d;
            memcpy(&d,p,2);
            int dot=0;
            for (int i=0; i<32; ++i)
                dot+=(((p[2+i%16]>>(i<16?0:4))&15)-8)*x[b*32+i];
            ref+=(double)d*dot*scales[b];
        }
        unsigned out=r;
        if (fused) {
            if (!(r & 512)) { up[r%512]=ref; continue; }
            double a=ref/(1+exp(-ref)), u=up[r%512];
            if (limit>1e-6f) {
                a=fmin(limit,a);
                u=fmax(-limit,fmin(limit,u));
            }
            ref=u*a;
            out-=512;
        }
        err+=(y[out]-ref)*(y[out]-ref);
        norm+=ref*ref;
    }
    printf("Q4_0 experts=%u cycles=%u relative L2 %.9g\n",count,(unsigned)g.total_cycles,sqrt(err/norm));
    CHECK(norm>0 && err<1e-10*norm);
    CHECK(!ioctl(fd,OPEN_CDSP_IOC_UNMAP,&req.handle));
    return 0;
}
