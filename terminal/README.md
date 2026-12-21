# OpenCDSP Fluid

A Linux PTY terminal for Snapdragon X Elite (`x1e80100`). The 80 by 24 grid maps to
1920 by 1152 pixels by default on firmware 8. Glyphs use native 24 by 48
masks. The fluid background is shaded at 960 by 576 and expanded with HVX.
Firmware 7 and the scripted demo modes retain 960 by 576. The shell, libvterm and SDL presentation run on Linux.
The firmware runs the simulation, glyph compositing, lighting and final
frame stores. SDL scales the completed ARGB8888 surface to the window.

## Launch

On the prepared laptop run `./terminal/run` in the repository from a
graphical session. It requests sudo for the firmware and module switch,
opens the device, then runs the terminal and shell as the desktop user.
With firmware 10 other ioctl clients can share the NPU. Run
`./terminal/run` again to join an active session. When the original
window closes, the launcher waits for other clients to exit before
restoring stock. On older versions the terminal needs exclusive access.

Use F9 to toggle effects, F10 to reset the simulation and F11 for fullscreen.
Drag with the left mouse button to inject a vortex. New characters inject
dye and typing stirs the flow at the cursor. Those three function keys
are reserved. The atlas covers Latin, Cyrillic, box drawing and selected
symbols. Unsupported glyphs use a question mark. The grid is fixed and
there is no scrollback buffer.

## Build and verification

Build firmware 10 for hexagon-unknown-none-elf and the matching Linux
module with `make -C driver`. Build the host with `make -C terminal`.
Dependencies include SDL2, libvterm 0.3, FreeType, fontconfig and a
monospace font. To use a local libvterm source tree, generate its encoding
tables and pass the path to make.

```sh
make -C "$VTERM_SRC" src/encoding/DECdrawing.inc src/encoding/uk.inc
make -C terminal VTERM_SRC="$VTERM_SRC"
```

With the module and firmware already active, run a single client.
`terminal/build/check-render` verifies the four bands, benchmarks 90
frames without presentation and saves surface.bgra. The terminal's
`--demo` writes demo.bgra. Its `--video` mode sends 192 raw BGRA frames
of scripted text to stdout. Neither mode spawns a shell.

## C API

Include [ocdsp.h](../api/ocdsp.h) with driver/ and api/ on the include
path and link terminal/build/libocdsp.a. [check-render.c](../tools/check-render.c)
exercises the following sequence.

1. Call `oc_open(&device, -1)` or pass an open device descriptor.
2. Upload 1024 row-major 12 by 24 A8 masks to `oc_atlas(&device)`.
   For 1920 by 1152 check `OPEN_CDSP_FEATURE_HIDPI`, upload 24 by 48 masks
   to `oc_hd_atlas(&device)` and set `OPEN_CDSP_HIDPI` on every frame.
   The driver resets the simulation and reloads masks on a mode change.
3. Write 1920 row-major cells via `oc_cells(&device)`. Each cell supplies
   a 10-bit mask index, optional cursor and underline bits, RGB foreground
   and RGB background. Set OPEN_CDSP_OPAQUE for a solid background.
4. Call `oc_render` once per frame. Use OPEN_CDSP_RESET after replacing
   the atlas, OPEN_CDSP_FX for the fluid simulation and UINT32_MAX for
   no impulse. Otherwise pack the 160 by 96 grid point as x | (y << 16).
   Read `oc_pixels(&device)` after success. No CPU rendering fallback exists.
5. Call `oc_close`. The library also exposes `oc_matmul` and `oc_submit`
   for the [compute ABI](../driver/README.md). Serialize operations. The
   arena is shared, so restore any overwritten cells or masks after compute.
