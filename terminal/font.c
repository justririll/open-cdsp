// Build-time atlas generator. No font library is linked into the terminal.
#include <ft2build.h>
#include FT_FREETYPE_H
#include <stdio.h>
#include "glyph.h"

int main(int argc, char **argv) {
    FT_Library lib;
    FT_Face face;
    if (argc != 2 || FT_Init_FreeType(&lib) || FT_New_Face(lib, argv[1], 0, &face))
        return 1;
    for (int scale = 1; scale <= 2; scale++) {
        if (FT_Set_Pixel_Sizes(face, 0, 20 * scale))
            return 1;
        printf("static const unsigned char atlas%s[1024][%d] = {\n", scale == 1 ? "" : "_hd",
               288 * scale * scale);
        for (unsigned c = 32; c < 0x2600; ++c) {
            unsigned id = glyph(c);
            if ((id == '?' && c != '?') || FT_Load_Char(face, c, FT_LOAD_RENDER))
                continue;
            FT_GlyphSlot slot = face->glyph;
            FT_Bitmap bitmap = slot->bitmap;
            unsigned char mask[1152] = {0};
            for (int y = 0; y < (int)bitmap.rows; ++y)
                for (int x = 0; x < (int)bitmap.width; ++x) {
                    unsigned i = x + slot->bitmap_left, j = y + 19 * scale - slot->bitmap_top;
                    if (i < 12u * scale && j < 24u * scale)
                        mask[j * 12 * scale + i] = bitmap.buffer[y * bitmap.pitch + x];
                }
            printf("[%u]={", id);
            for (int i = 0; i < 288 * scale * scale; ++i)
                printf("%u,", mask[i]);
            puts("},");
        }
        puts("};");
    }
    FT_Done_Face(face);
    FT_Done_FreeType(lib);
    return ferror(stdout);
}
