// Run on firmware 10. Separate open calls intentionally use identical offsets.
#include "ocdsp.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

static void connect_client(oc_device *d) {
    if (oc_open(d, -1)) {
        perror("oc_open");
        exit(1);
    }
    assert(d->caps.features & OPEN_CDSP_FEATURE_MULTI);
}

static void product(oc_device *d, int id, int seq) {
    const int m = 37, k = 512, n = 5;
    struct open_cdsp_queue q = {.count = 1,
                                .jobs = {{.format = OPEN_CDSP_INT8,
                                          .k = k,
                                          .m = m,
                                          .n = n,
                                          .weight_offset = 0x100000,
                                          .y_offset = 0x80000}}};
    int a = id + 2, b = seq % 31 - 15;
    int32_t *y = (int32_t *)(d->arena + q.jobs[0].y_offset);
    memset(d->arena + q.jobs[0].weight_offset, a, m * k);
    memset(d->arena, b, n * k);
    memset(y, 0xab, n * m * 4);
    if ((seq & 1) ? oc_matmul(d, q.jobs) : oc_submit(d, &q)) {
        perror("product");
        exit(2);
    }
    for (int i = 0; i < n * m; ++i)
        if (y[i] != a * b * k) {
            fprintf(stderr, "client %d job %d index %d expected %d got %d\n", id, seq, i, a * b * k, y[i]);
            exit(3);
        }
}

// Keep both sets of pages alive while the DMA address is recycled.
static void recycle_weights(void) {
    enum { bytes = 16 << 20, m = 256, k = 8192 };
    uint8_t *pool = mmap(NULL, 2 * bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(pool != MAP_FAILED);
    memset(pool, 3, bytes);
    memset(pool + bytes, 7, bytes);
    for (int i = 0; i < 8; ++i) {
        oc_device d;
        connect_client(&d);
        struct open_cdsp_map_req map = {
            .user_addr = (uintptr_t)(pool + (i % 2) * bytes), .size = bytes
        };
        assert(!ioctl(d.fd, OPEN_CDSP_IOC_MAP_USER, &map));
        struct open_cdsp_sync_req sync = {map.handle, OPEN_CDSP_SYNC_FOR_DEVICE};
        assert(!ioctl(d.fd, OPEN_CDSP_IOC_SYNC_BUF, &sync));
        struct open_cdsp_matmul job = {
            .format = OPEN_CDSP_INT8, .m = m, .k = k, .n = 1,
            .weight_handle = map.handle, .y_offset = k
        };
        memset(d.arena, 1, k);
        assert(!oc_matmul(&d, &job));
        for (int r = 0; r < m; ++r)
            assert(((int32_t *)(d.arena + k))[r] == (i % 2 ? 7 : 3) * k);
        oc_close(&d);
    }
    assert(!munmap(pool, 2 * bytes));
    puts("8 successive clients read their own mapped weights");
}

static void signal_peer(int fd) { assert(write(fd, "x", 1) == 1); }
static void wait_peer(int fd) {
    char c;
    assert(read(fd, &c, 1) == 1);
}

int main(void) {
    int a[2], b[2];
    assert(!pipe(a) && !pipe(b));
    pid_t child = fork();
    assert(child >= 0);
    int input = child ? b[0] : a[0], output = child ? a[1] : b[1];
    close(child ? a[0] : b[0]);
    close(child ? b[1] : a[1]);
    oc_device d;
    if (!child)
        wait_peer(input);
    connect_client(&d);
    int id = child ? 1 : 2;
    uint8_t *guard = d.arena + d.caps.arena_bytes - 128;
    assert(*guard == 0);
    *guard = id;
    if (child) {
        signal_peer(output);
        wait_peer(input);
    } else {
        assert(mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0) == MAP_FAILED && errno == EBUSY);
        signal_peer(output);
    }
    for (int i = 0; i < 128; ++i) {
        product(&d, id, i);
        assert(*guard == id);
        signal_peer(output);
        wait_peer(input);
    }
    if (!child) {
        for (int i = 0; i < 8; ++i) {
            wait_peer(input);
            product(&d, id, i);
            signal_peer(output);
        }
        oc_close(&d);
        return 0;
    }
    puts("256 interleaved jobs and private buffers OK");
    memset(oc_atlas(&d), 0, 1024 * 288);
    memset(oc_cells(&d), 0, 1920 * sizeof(struct open_cdsp_cell));
    size_t bytes = OPEN_CDSP_WIDTH * OPEN_CDSP_HEIGHT * 4;
    uint8_t *ref = malloc(8 * bytes);
    assert(ref);
    for (int run = 0; run < 2; ++run) {
        for (int i = 0; i < 8; ++i) {
            struct open_cdsp_render r = {.frame = i,
                                         .flags = OPEN_CDSP_FX | (i ? 0 : OPEN_CDSP_RESET),
                                         .point = (37U << 16) | (45 + i)};
            assert(!oc_render(&d, &r));
            if (!run)
                memcpy(ref + i * bytes, oc_pixels(&d), bytes);
            else {
                assert(!memcmp(ref + i * bytes, oc_pixels(&d), bytes));
                signal_peer(output);
                wait_peer(input);
            }
        }
    }
    assert(memcmp(ref, ref + 7 * bytes, bytes));
    free(ref);
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    recycle_weights();
    product(&d, id, 42);
    oc_close(&d);
    puts("8 resumed frames match uninterrupted render, surviving client OK");
    return 0;
}
