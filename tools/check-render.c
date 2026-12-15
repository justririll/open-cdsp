#include "ocdsp.h"
#include "atlas.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(void) {
    oc_device d;
    if (oc_open(&d, -1)) {
        perror("open");
        return 1;
    }
    struct open_cdsp_render r = {.flags = 4};
    if (oc_render(&d, &r) != -1 || errno != EINVAL)
        return 2;
    memcpy(oc_atlas(&d), atlas, sizeof(atlas));
    struct open_cdsp_cell *cells = oc_cells(&d);
    for (int i = 0; i < 1920; ++i)
        cells[i] = (struct open_cdsp_cell){.glyph = ' ', .fg = 0xb6fff9};
    const char *text = "OPEN CDSP    /    HEXAGON V73                                 01  ::  FLUID";
    for (unsigned i = 0; text[i]; i++)
        cells[82 + i].glyph = text[i];
    for (int i = 0; i < 4; i++) {
        cells[i * 480].bg = OPEN_CDSP_OPAQUE | 0x193452;
        cells[i * 480 + 1].glyph = 'A';
    }
    r.flags = OPEN_CDSP_RESET;
    if (oc_render(&d, &r)) {
        perror("render");
        return 3;
    }
    const uint32_t *p = oc_pixels(&d);
    for (int i = 0; i < 4; ++i) {
        if (p[i * 144 * 960] != 0xff193452)
            return 4;
        int ink = 0;
        for (int j = 0; j < 288; ++j)
            ink += p[i * 144 * 960 + j / 12 * 960 + 12 + j % 12] != 0xff060c18;
        if (!ink)
            return 5;
    }
    puts("flat frame OK");
    r.flags = OPEN_CDSP_FX;
    double start = now();
    uint32_t before = 0;
    for (int i = 1; i <= 90; i++) {
        r.frame = i;
        r.point = (48u << 16) + i + 12;
        if (oc_render(&d, &r)) {
            perror("render");
            return 6;
        }
        if (i == 1)
            before = p[288 * 960 + 612];
    }
    double dt = now() - start;
    printf("90 frames in %.3f s, %.1f FPS, last %u cycles\n", dt, 90 / dt, r.cycles);
    if (before == p[288 * 960 + 612])
        return 7;
    FILE *f = fopen("surface.bgra", "wb");
    if (!f || fwrite(p, 4, 960 * 576, f) != 960 * 576 || fclose(f))
        return 8;
    if (d.caps.features & OPEN_CDSP_FEATURE_HIDPI) {
        memcpy(oc_hd_atlas(&d), atlas_hd, sizeof(atlas_hd));
        r.flags = OPEN_CDSP_HIDPI;
        if (oc_render(&d, &r))
            return 9;
        for (int i = 0; i < 4; i++) {
            const uint32_t *strip = p + i * 288 * 1920;
            for (int j = 0; j < 1152; j++) {
                int pos = j / 24 * 1920 + j % 24;
                unsigned a = atlas_hd['A'][j];
                a += !!a;
                uint32_t expect = 0xff000000;
                for (int b = 0; b < 24; b += 8)
                    expect |= (((0x060c18 >> b & 255) * (256 - a) + (0xb6fff9 >> b & 255) * a) >> 8) << b;
                if (strip[pos] != 0xff193452 || strip[pos + 24] != expect) {
                    fprintf(stderr, "strip %d pixel %d: %x %x expected %x\n", i, j, strip[pos], strip[pos+24], expect);
                    return 10;
                }
            }
        }
        r.flags |= OPEN_CDSP_FX;
        start = now();
        for (int i = 0; i < 45; i++) {
            r.frame++;
            if (oc_render(&d, &r))
                return 11;
        }
        printf("1920x1152 masks OK, %.1f FPS\n", 45 / (now() - start));
        r.flags = 0;
        if (oc_render(&d, &r) || p[144 * 960] != 0xff193452)
            return 12;
    }
    oc_close(&d);
    return 0;
}
