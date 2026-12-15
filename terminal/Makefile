CC ?= cc
OUT ?= build
FONT ?= $(shell fc-match -f '%{file}' monospace)
CPPFLAGS += -I../driver -I../api -I$(OUT)
CFLAGS += -O2 -Wall -Wextra
ifneq ($(VTERM_SRC),)
VT_CFLAGS = -I$(VTERM_SRC)/include
VT_LIBS = $(OUT)/libvterm.a
VT_DEP = $(VT_LIBS)
else
VT_CFLAGS = $(shell pkg-config --cflags vterm)
VT_LIBS = $(shell pkg-config --libs vterm)
endif

all: $(OUT)/oc-term $(OUT)/check-render

$(OUT):
	mkdir -p $@

$(OUT)/font: font.c glyph.h | $(OUT)
	$(CC) $(CFLAGS) $< $$(pkg-config --cflags --libs freetype2) -o $@

$(OUT)/atlas.h: $(OUT)/font
	$< "$(FONT)" > $@.tmp && mv $@.tmp $@

$(OUT)/libocdsp.a: ../api/ocdsp.c ../api/ocdsp.h ../driver/open_cdsp_uapi.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $(OUT)/ocdsp.o
	$(AR) rcs $@ $(OUT)/ocdsp.o

$(OUT)/libvterm.a: | $(OUT)
	cd $(OUT) && $(CC) -O2 -I$(abspath $(VTERM_SRC))/include -c $(abspath $(VTERM_SRC))/src/*.c && $(AR) rcs libvterm.a $$(cd $(abspath $(VTERM_SRC))/src && echo *.c | sed 's/\.c/.o/g')

$(OUT)/oc-term: main.c glyph.h $(OUT)/atlas.h $(OUT)/libocdsp.a $(VT_DEP)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(VT_CFLAGS) $< $(OUT)/libocdsp.a $(VT_LIBS) $$(pkg-config --cflags --libs sdl2) -lutil -lm -o $@

$(OUT)/check-render: ../tools/check-render.c $(OUT)/atlas.h $(OUT)/libocdsp.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(OUT)/libocdsp.a -o $@
