// The host owns the PTY and terminal state. All pixel work runs on CDSP.
#include "ocdsp.h"
#include "glyph.h"
#include "atlas.h"
#include <SDL.h>
#include <vterm.h>
#include <errno.h>
#include <math.h>
#include <fcntl.h>
#include <pty.h>
#include <pwd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum { COLS = OPEN_CDSP_COLS, ROWS = OPEN_CDSP_ROWS, W = OPEN_CDSP_WIDTH, H = OPEN_CDSP_HEIGHT };
static struct open_cdsp_cell cells[ROWS * COLS];
static int visible = 1;
static int master = -1, quit, failed;
static unsigned char pending[65536];
static size_t queued;
static int prop(VTermProp name, VTermValue *val, void *unused) {
    (void)unused;
    if (name == VTERM_PROP_CURSORVISIBLE)
        visible = val->boolean;
    return 1;
}
static const VTermScreenCallbacks callbacks = {.settermprop = prop};
static void send_keys(const char *s, size_t n, void *unused) {
    (void)unused;
    if (n > sizeof(pending) - queued) {
        fprintf(stderr, "Input buffer full\n");
        return;
    }
    memcpy(pending + queued, s, n);
    queued += n;
}
static void flush_keys(void) {
    if (!queued)
        return;
    ssize_t n = write(master, pending, queued);
    if (n > 0) {
        queued -= n;
        memmove(pending, pending + n, queued);
    } else if (n < 0 && errno != EAGAIN && errno != EINTR)
        quit = 1;
}
static uint32_t color(VTermScreen *sc, VTermColor value) {
    vterm_screen_convert_color_to_rgb(sc, &value);
    return value.rgb.red * 65536u + value.rgb.green * 256u + value.rgb.blue;
}
static void publish(oc_device *d, VTerm *vt, VTermScreen *sc, VTermPos *pos) {
    vterm_screen_flush_damage(sc);
    vterm_state_get_cursorpos(vterm_obtain_state(vt), pos);
    for (int y = 0; y < ROWS; y++)
        for (int x = 0; x < COLS; x++) {
            VTermScreenCell c = {0};
            vterm_screen_get_cell(sc, (VTermPos){y, x}, &c);
            uint32_t fg = VTERM_COLOR_IS_DEFAULT_FG(&c.fg) ? 0xd9f4ff : color(sc, c.fg);
            uint32_t bg = VTERM_COLOR_IS_DEFAULT_BG(&c.bg) ? 0 : OPEN_CDSP_OPAQUE | color(sc, c.bg);
            if (c.attrs.reverse) {
                uint32_t prev = fg;
                fg = bg & 0xffffff;
                bg = prev | OPEN_CDSP_OPAQUE;
            }
            uint32_t id = c.attrs.conceal || c.chars[0] == UINT32_MAX ? 32 : glyph(c.chars[0]);
            if (c.attrs.underline)
                id |= OPEN_CDSP_UNDERLINE;
            if (visible && pos->row == y && pos->col == x)
                id |= OPEN_CDSP_CURSOR;
            cells[y * COLS + x] = (struct open_cdsp_cell){id, fg, bg};
        }
    memcpy(oc_cells(d), cells, sizeof(cells));
}
static void keys(VTerm *vt, SDL_Keysym s) {
    VTermModifier mod = (s.mod & KMOD_CTRL ? VTERM_MOD_CTRL : 0) |
                        (s.mod & KMOD_SHIFT ? VTERM_MOD_SHIFT : 0) | (s.mod & KMOD_ALT ? VTERM_MOD_ALT : 0);
    VTermKey k = VTERM_KEY_NONE;
    switch (s.sym) {
    case SDLK_RETURN:
    case SDLK_KP_ENTER:
        k = VTERM_KEY_ENTER;
        break;
    case SDLK_TAB:
        k = VTERM_KEY_TAB;
        break;
    case SDLK_ESCAPE:
        k = VTERM_KEY_ESCAPE;
        break;
    case SDLK_BACKSPACE:
        k = VTERM_KEY_BACKSPACE;
        break;
    case SDLK_UP:
        k = VTERM_KEY_UP;
        break;
    case SDLK_DOWN:
        k = VTERM_KEY_DOWN;
        break;
    case SDLK_LEFT:
        k = VTERM_KEY_LEFT;
        break;
    case SDLK_RIGHT:
        k = VTERM_KEY_RIGHT;
        break;
    case SDLK_HOME:
        k = VTERM_KEY_HOME;
        break;
    case SDLK_END:
        k = VTERM_KEY_END;
        break;
    case SDLK_INSERT:
        k = VTERM_KEY_INS;
        break;
    case SDLK_DELETE:
        k = VTERM_KEY_DEL;
        break;
    case SDLK_PAGEUP:
        k = VTERM_KEY_PAGEUP;
        break;
    case SDLK_PAGEDOWN:
        k = VTERM_KEY_PAGEDOWN;
        break;
    default:
        if (s.sym >= SDLK_F1 && s.sym <= SDLK_F12)
            k = VTERM_KEY_FUNCTION(s.sym - SDLK_F1 + 1);
        else if ((mod & VTERM_MOD_CTRL) && s.sym >= 32 && s.sym <= 126)
            vterm_keyboard_unichar(vt, s.sym, mod);
    }
    if (k != VTERM_KEY_NONE)
        vterm_keyboard_key(vt, k, mod);
}

static const char intro[] =
    "\033[2J\033[H\r\n"
    "  \033[38;2;98;255;226m▓  OPEN CDSP\033[0m    /    HEXAGON  v73                          "
    "\033[38;2;196;158;255mFLUID  01\033[0m\r\n"
    "  "
    "\033[38;2;72;156;193m───────────────────────────────────────────────────────────────────────────\033["
    "0m\r\n"
    "  \033[38;2;151;198;230mF9  Effects     F10  Clear flow     F11  Fullscreen     Drag  "
    "Stir\033[0m\r\n\r\n";

static int shell_start(int scale) {
    struct winsize sz = {ROWS, COLS, W * scale, H * scale};
    pid_t pid = forkpty(&master, NULL, NULL, &sz);
    if (pid == 0) {
        setenv("TERM", "xterm-256color", 1);
        setenv("COLORTERM", "truecolor", 1);
        const char *shell = getenv("SHELL");
        if (!shell || shell[0] != '/') {
            struct passwd *pw = getpwuid(getuid());
            shell = pw && pw->pw_shell && pw->pw_shell[0] == '/' ? pw->pw_shell : "/bin/sh";
        }
        execl(shell, shell, "-i", (char *)NULL);
        _exit(127);
    }
    if (pid > 0 && fcntl(master, F_SETFL, O_NONBLOCK) < 0) {
        close(master);
        return -1;
    }
    return pid;
}

int main(int argc, char **argv) {
    int video = argc == 2 && !strcmp(argv[1], "--video");
    int demo = video || (argc == 2 && !strcmp(argv[1], "--demo"));
    if (argc > 1 && !demo) {
        fprintf(stderr, "usage: oc-term [--demo|--video]\n");
        return 2;
    }
    if (!demo && !geteuid()) {
        fprintf(stderr, "Start the interactive shell as a regular user\n");
        return 2;
    }
    oc_device d;
    const char *fd = getenv("OCDSP_FD");
    int inherited = fd ? atoi(fd) : -1;
    if (fd && inherited < 3)
        return 2;
    if (oc_open(&d, inherited)) {
        perror("oc_open");
        return 1;
    }
    if (inherited >= 3)
        close(inherited);
    unsetenv("OCDSP_FD");
    if (!(d.caps.features & OPEN_CDSP_FEATURE_RENDER)) {
        fprintf(stderr, "Render support requires firmware 7 and matching driver\n");
        oc_close(&d);
        return 1;
    }
    int hd = !demo && (d.caps.features & OPEN_CDSP_FEATURE_HIDPI) && !getenv("OCDSP_LOW_RES");
    int scale = hd ? 2 : 1;
    if (hd)
        memcpy(oc_hd_atlas(&d), atlas_hd, sizeof(atlas_hd));
    else
        memcpy(oc_atlas(&d), atlas, sizeof(atlas));
    VTerm *vt = vterm_new(ROWS, COLS);
    vterm_set_utf8(vt, 1);
    VTermScreen *sc = vterm_obtain_screen(vt);
    vterm_screen_set_callbacks(sc, &callbacks, NULL);
    vterm_screen_enable_altscreen(sc, 1);
    vterm_screen_reset(sc, 1);
    vterm_output_set_callback(vt, send_keys, NULL);
    vterm_input_write(vt, intro, sizeof(intro) - 1);

    SDL_Window *window = NULL;
    SDL_Renderer *renderer = NULL;
    SDL_Texture *texture = NULL;
    int child = -1;
    if (demo) {
        const char *prompt =
            "  \033[38;2;112;244;220mguest@vivobook\033[0m  ~  \033[38;2;246;150;255m»\033[0m  ";
        vterm_input_write(vt, prompt, strlen(prompt));
    } else {
        // Use server-side decoration on the Vivobook Wayland compositor.
        SDL_SetHint("SDL_VIDEO_WAYLAND_ALLOW_LIBDECOR", "0");
        if (SDL_Init(SDL_INIT_VIDEO) < 0)
            goto sdl_error;
        window = SDL_CreateWindow("OpenCDSP / Fluid", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, hd ? 1280 : W, hd ? 768 : H,
                                  SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
        if (!window)
            goto sdl_error;
        SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
        renderer = SDL_CreateRenderer(window, -1, 0);
        if (!renderer || SDL_RenderSetLogicalSize(renderer, W, H) < 0)
            goto sdl_error;
        texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, W * scale, H * scale);
        int dw = 0, dh = 0;
        SDL_GetRendererOutputSize(renderer, &dw, &dh);
        fprintf(stderr, "CDSP %dx%d, SDL %dx%d\n", W * scale, H * scale, dw, dh);
        if (!texture)
            goto sdl_error;
        child = shell_start(scale);
        if (child < 0) {
            perror("forkpty");
            failed = 1;
            goto done;
        }
        SDL_StartTextInput();
    }

    VTermPos pos = {0};
    struct open_cdsp_render frame = {.flags = OPEN_CDSP_RESET | OPEN_CDSP_FX | (hd ? OPEN_CDSP_HIDPI : 0), .point = UINT32_MAX};
    int dirty = 1, burst = 0, fullscreen = 0;
    uint32_t stamp = SDL_GetTicks(), count = 0;
    while (!quit) {
        uint32_t start = SDL_GetTicks();
        frame.point = UINT32_MAX;
        SDL_Event e;
        while (!demo && SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT)
                quit = 1;
            if (e.type == SDL_KEYDOWN) {
                SDL_Keysym s = e.key.keysym;
                if (s.sym == SDLK_F9)
                    frame.flags ^= OPEN_CDSP_FX;
                else if (s.sym == SDLK_F10)
                    frame.flags |= OPEN_CDSP_RESET;
                else if (s.sym == SDLK_F11) {
                    fullscreen = !fullscreen;
                    SDL_SetWindowFullscreen(window, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
                } else
                    keys(vt, s);
            }
            if (e.type == SDL_TEXTINPUT && !(SDL_GetModState() & KMOD_CTRL)) {
                if (SDL_GetModState() & KMOD_ALT)
                    send_keys("\033", 1, NULL);
                send_keys(e.text.text, strlen(e.text.text), NULL);
                burst = 5;
            }
            if (e.type == SDL_MOUSEMOTION && (e.motion.state & SDL_BUTTON_LMASK) &&
                (unsigned)e.motion.x < W && (unsigned)e.motion.y < H)
                frame.point = (e.motion.x / 6) | ((e.motion.y / 6) << 16);
        }
        if (!demo) {
            flush_keys();
            for (int i = 0; i < 16; ++i) {
                char buf[8192];
                ssize_t n = read(master, buf, sizeof(buf));
                if (n > 0) {
                    vterm_input_write(vt, buf, n);
                    dirty = 1;
                    continue;
                }
                if (!n || (errno != EAGAIN && errno != EINTR))
                    quit = 1;
                break;
            }
        }
        if (demo) {
            static const char command[] = "echo 'Привет, мир!'";
            static const char reply[] =
                "\r\n  Привет, мир!\r\n\r\n  \033[38;2;112;244;220mguest@vivobook\033[0m  ~  $ ";
            static size_t index;
            if (frame.frame >= 6 && frame.frame % 3 == 0 && index < sizeof(command) - 1) {
                size_t start = index++;
                while ((command[index] & 0xc0) == 0x80)
                    ++index;
                vterm_input_write(vt, command + start, index - start);
                dirty = 1;
                burst = 3;
            }
            if (frame.frame == 72) {
                vterm_input_write(vt, reply, sizeof(reply) - 1);
                dirty = 1;
            }
        }
        if (dirty) {
            publish(&d, vt, sc, &pos);
            dirty = 0;
        }
        if (burst && frame.point == UINT32_MAX) {
            frame.point = (2 * pos.col + 1) | ((4 * pos.row + 2) << 16);
            burst--;
        }
        if (demo && frame.frame >= 62) {
            uint32_t t = frame.frame - 62;
            int x = 22 + (int)t;
            int y = 55 + (int)(19 * sin(t * 0.058));
            frame.point = (uint32_t)x | ((uint32_t)y << 16);
        }
        if (oc_render(&d, &frame)) {
            perror("oc_render");
            failed = 1;
            break;
        }
        frame.flags &= ~OPEN_CDSP_RESET;
        ++frame.frame;
        if (video) {
            if (fwrite(oc_pixels(&d), 4, W * H, stdout) != W * H) {
                failed = 1;
                break;
            }
            if (frame.frame == 192)
                break;
            continue;
        }
        if (demo) {
            if (frame.frame == 114) {
                FILE *out = fopen("demo.bgra", "wb");
                if (!out || fwrite(oc_pixels(&d), 4, W * H, out) != W * H || fclose(out))
                    failed = 1;
                break;
            }
            continue;
        }
        if (SDL_UpdateTexture(texture, NULL, oc_pixels(&d), W * scale * 4) < 0 || SDL_RenderClear(renderer) < 0 ||
            SDL_RenderCopy(renderer, texture, NULL, NULL) < 0)
            goto sdl_error;
        SDL_RenderPresent(renderer);
        ++count;
        uint32_t elapsed = SDL_GetTicks() - stamp;
        if (elapsed >= 1000) {
            char title[128];
            snprintf(title, sizeof(title), "OpenCDSP / %s    %.1f FPS    %.2f Mcycles",
                     frame.flags & OPEN_CDSP_FX ? "Fluid" : "Text", 1000.0 * count / elapsed,
                     frame.cycles / 1e6);
            SDL_SetWindowTitle(window, title);
            static int reported;
            if (!reported) { fprintf(stderr, "%s\n", title); reported = 1; }
            stamp = SDL_GetTicks();
            count = 0;
        }
        uint32_t used = SDL_GetTicks() - start;
        if (used < 16)
            SDL_Delay(16 - used);
    }
    goto done;
sdl_error:
    fprintf(stderr, "SDL: %s\n", SDL_GetError());
    failed = 1;
done:
    if (master >= 0)
        close(master);
    if (child > 0)
        waitpid(child, NULL, WNOHANG);
    if (texture)
        SDL_DestroyTexture(texture);
    if (renderer)
        SDL_DestroyRenderer(renderer);
    if (window)
        SDL_DestroyWindow(window);
    SDL_Quit();
    vterm_free(vt);
    oc_close(&d);
    return failed;
}
