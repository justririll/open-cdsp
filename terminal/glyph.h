#ifndef OC_GLYPH_H
#define OC_GLYPH_H
#include <stdint.h>
static inline unsigned glyph(uint32_t c) {
    if (c < 128)
        return c;
    if (c >= 0x400 && c < 0x500)
        return 128 + c - 0x400;
    if (c >= 0x2500 && c < 0x2600)
        return 384 + c - 0x2500;
    if (c >= 0x2000 && c < 0x2080)
        return 640 + c - 0x2000;
    if (c >= 0x2190 && c < 0x2210)
        return 768 + c - 0x2190;
    if (c >= 0x80 && c < 0x100)
        return 896 + c - 0x80;
    return '?';
}
#endif
