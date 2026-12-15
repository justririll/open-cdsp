// Fixed surface, with one velocity sample per 6x6 pixels. All scratch is
// private to CDSP. The caller publishes cell data before the doorbell.
use super::*;

const W: usize = 160;
const H: usize = 96;

const CELLS: usize = 0x3110_0000;
const PREV: usize = 0x3111_0000;
const FONT: usize = 0x3112_0000;
const FRAME: usize = 0x3140_0000;
const ARENA: u32 = 0x8c00_0000;
const LIGHT: usize = 0x310b_0000;
const FLOW: usize = 0x3100_0000;
const TMP: usize = 0x3104_0000;
const DIV: usize = 0x3108_0000;
const P: usize = 0x3109_0000;
const Q: usize = 0x310a_0000;
const FX: u32 = 1;
const RESET: u32 = 2;
const HIDPI: u32 = 8;
const RESUME: u32 = 16;
const SNAPSHOT: u32 = ARENA + 0xc00000;

// Preserve simulation buffers and previous cells. The atlas already has a
// private backing copy and each frame replaces the entire output surface.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn save() {
    unsafe {
        asm!(
            "syncht",
            "loop0(2f, {n})",
            "2:",
            "v0 = vmem({s}++#1)",
            "{{ vmem({d}++#1) = v0 }}:endloop0",
            "syncht",
            n = in(reg) 0x120000u32/128,
            s = inout(reg) FLOW as u32 => _,
            d = inout(reg) SNAPSHOT => _,
            options(nostack),
        );
    }
}

#[inline(always)]
fn at(base: usize, i: usize) -> i32 {
    unsafe { read_volatile((base as *const i32).add(i)) }
}
#[inline(always)]
fn put(base: usize, i: usize, v: i32) {
    unsafe { write_volatile((base as *mut i32).add(i), v) }
}

#[inline(always)]
fn wave(t: i32) -> i32 {
    let a = (t & 511) - 256;
    let b = 128 - a.abs();
    (b * (256 - b.abs())) >> 7
}

#[inline(always)]
fn lerp(a: i32, b: i32, f: i32) -> i32 {
    a + (((b - a) * f) >> 8)
}

// Semi-Lagrangian advection with Q8 backtracing, viscosity, dye
// dissipation and pressure projection. Boundary velocities stay at zero.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) fn stage(tid: u32, op: u32, frame: u32, flags: u32, point: u32) {
    if op == 9 {
        raster(tid, frame, flags);
        return;
    }
    let lo = (tid as usize * 24).max(1);
    let hi = ((tid as usize + 1) * 24).min(H - 1);
    let t = (frame & 65535) as i32;
    if op == 10 {
        let cx = (point & 65535) as i32;
        let cy = (point >> 16) as i32;
        for y in lo..hi {
            for x in 1..W - 1 {
                let i = y * W + x;
                let u = at(FLOW, 4 * i);
                let v = at(FLOW, 4 * i + 1);
                let sx = (256 * x as i32 - u).clamp(0, ((W - 1) * 256 - 1) as i32);
                let sy = (256 * y as i32 - v).clamp(0, ((H - 1) * 256 - 1) as i32);
                let j = ((sy >> 8) as usize * W + (sx >> 8) as usize) * 4;
                for k in 0..4 {
                    let p = j + k;
                    let top = lerp(at(FLOW, p), at(FLOW, p + 4), sx & 255);
                    let bot = lerp(at(FLOW, p + W * 4), at(FLOW, p + W * 4 + 4), sx & 255);
                    let adv = lerp(top, bot, sy & 255);
                    let a = i * 4 + k;
                    let value = if k < 2 {
                        let lap = at(FLOW, a - 4)
                            + at(FLOW, a + 4)
                            + at(FLOW, a - W * 4)
                            + at(FLOW, a + W * 4)
                            - 4 * at(FLOW, a);
                        (adv * 251 + 6 * lap) >> 8
                    } else {
                        (adv * 250) >> 8
                    };
                    put(TMP, a, value);
                }
                let cell = ((y >> 2) * 80 + (x >> 1)) * 3;
                let changed = at(CELLS, cell) != at(PREV, cell) && at(CELLS, cell) & 1023 > 32;
                let dx = x as i32 - cx;
                let dy = y as i32 - cy;
                let near = cx < W as i32 && cy < H as i32 && dx * dx + dy * dy < 42;
                let jet = (y == H - 5 && ((x as i32 + (wave(t * 2) >> 3)) & 63) < 11)
                    || (x == 3 && (y as i32 - 40 - (wave(t * 3) >> 2)).abs() < 5);
                if near || changed || jet {
                    let spin = if near { 55 } else { 0 };
                    let vx = wave(t * 5 + y as i32 * 7) + if x == 3 { 420 } else { 0 };
                    put(TMP, 4 * i, vx - spin * dy);
                    put(TMP, 4 * i + 1, spin * dx - if jet { 350 } else { 145 });
                    let color = if near || (x as i32 + t / 3) & 64 == 0 {
                        2
                    } else {
                        3
                    };
                    put(TMP, 4 * i + color, if jet { 3456 } else { 4096 });
                }
            }
        }
    } else if op == 11 {
        for i in lo * W..hi * W {
            let d = at(TMP, 4 * i + 4) - at(TMP, 4 * i - 4) + at(TMP, 4 * (i + W) + 1)
                - at(TMP, 4 * (i - W) + 1);
            put(DIV, i, d >> 1);
        }
    } else if op < 20 {
        let pass = op - 12;
        let (a, b) = if pass & 1 == 0 { (P, Q) } else { (Q, P) };
        // A row is five full HVX vectors. Carry adjacent lanes across
        // vector boundaries and restore the two fixed endpoints.
        let offset = lo * W * 4;
        unsafe {
            asm!(
                "v0 = vmem({src}+#-1)",
                "v1 = vmem({src}+#0)",
                "loop0(2f, {n})",
                "2:",
                "v2 = vmem({src}+#1)",
                "v3 = vmem({src}+#-5)",
                "v4 = vmem({src}+#5)",
                "v5 = vmem({div}++#1)",
                "v6 = vlalign(v1,v0,#4)",
                "v7 = valign(v2,v1,#4)",
                "v3.w = vadd(v3.w,v4.w)",
                "v6.w = vadd(v6.w,v7.w)",
                "v3.w = vsub(v3.w,v5.w)",
                "v0 = v1",
                "v1 = v2",
                "v3.w = vadd(v3.w,v6.w)",
                "v3.w = vasr(v3.w,{shift})",
                "{{ vmem({dst}++#1) = v3; {src} = add({src},#128) }}:endloop0",
                "syncht",
                src = inout(reg) a+offset => _,
                dst = inout(reg) b+offset => _,
                div = inout(reg) DIV+offset => _,
                shift = in(reg) 2u32,
                n = in(reg) (hi-lo)*5,
                options(nostack),
            );
        }
        for y in lo..hi {
            put(b, y * W, 0);
            put(b, (y + 1) * W - 1, 0);
        }
    } else if op == 20 {
        for y in lo..hi {
            for i in y * W + 1..(y + 1) * W - 1 {
                let u = at(TMP, 4 * i) - ((at(P, i + 1) - at(P, i - 1)) >> 1);
                let v = at(TMP, 4 * i + 1) - ((at(P, i + W) - at(P, i - W)) >> 1);
                put(FLOW, 4 * i, u.clamp(-640, 640));
                put(FLOW, 4 * i + 1, v.clamp(-640, 640));
                put(FLOW, 4 * i + 2, at(TMP, 4 * i + 2));
                put(FLOW, 4 * i + 3, at(TMP, 4 * i + 3));
            }
        }
    } else {
        for y in lo..hi {
            for i in y * W + 1..(y + 1) * W - 1 {
                put(LIGHT, i, shade(i, t) as i32);
            }
        }
    }
}

#[inline(always)]
fn mix(bg: u32, fg: u32, a: u32) -> u32 {
    let rb = ((bg & 0xff00ff) * (256 - a) + (fg & 0xff00ff) * a) >> 8;
    let g = ((bg & 0xff00) * (256 - a) + (fg & 0xff00) * a) >> 8;
    (rb & 0xff00ff) | (g & 0xff00)
}

#[inline(always)]
fn shade(i: usize, t: i32) -> u32 {
    let a = at(FLOW, 4 * i + 2);
    let b = at(FLOW, 4 * i + 3);
    let light = ((a - at(FLOW, 4 * i - 2)).abs() + (b - at(FLOW, 4 * i - 1)).abs()) >> 6;
    let shimmer = (wave(t * 3 + (i % W) as i32 * 3 + (i / W) as i32 * 2) + 128) >> 5;
    let x = (i % W) as i32;
    let y = (i / W) as i32;
    // Tie the aurora to both the velocity and the dye gradients.
    let bend = at(FLOW, 4 * i + 1) >> 4;
    let curve = y * 3 - 202 - (wave(x * 3 + t) >> 2) - (wave(x * 6 - 2 * t) >> 3) + bend;
    let arc = curve.abs();
    let mist = (52 - arc).max(0);
    let edge = (5 - arc).max(0) * 10;
    let thread = (4 - (curve + 13 + (wave(x * 5 - 3 * t) >> 3)).abs()).max(0) * 8;
    let flame = (12 - ((a + b - 2480) >> 6).abs()).max(0) * 4;
    let flare = (50 - (x - 80 - (wave(t * 2) >> 1)).abs() - arc * 3).max(0);
    let r = 5 + (b >> 5) + light + (mist * (160 - x) >> 6) + thread + flame + flare;
    let g = 10 + (a >> 5) + (b >> 8) + light + shimmer + edge + (mist * x >> 8) + flare;
    let blue = 24 + ((a + b) >> 5) + light + shimmer + mist + edge + thread + flame + flare * 2;
    ((r.min(204) << 16) | (g.min(210) << 8) | blue.min(255)) as u32
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) fn raster(tid: u32, frame: u32, flags: u32) {
    let fx = flags & FX != 0;
    for row in (tid as usize * 6)..(tid as usize * 6 + 6) {
        for col in 0..80 {
            let c = (row * 80 + col) * 3;
            let style = at(CELLS, c) as u32;
            let fg = at(CELLS, c + 1) as u32;
            let bg = at(CELLS, c + 2) as u32;
            put(PREV, c, style as i32);
            let atlas = FONT + (style as usize & 1023) * 288;
            let empty = matches!(style & 1023, 0 | 32);
            let cursor = style & 1024 != 0 && frame % 60 < 40;
            for by in 0..4 {
                for bx in 0..2 {
                    let i =
                        ((row * 4 + by).max(1).min(H - 2)) * W + (col * 2 + bx).max(1).min(W - 2);
                    let mut colors = [bg & 0xffffff; 4];
                    if bg >> 24 == 0 {
                        if fx {
                            for (j, p) in colors.iter_mut().enumerate() {
                                *p = at(LIGHT, i + (j & 1) + (j >> 1) * W) as u32;
                            }
                        } else {
                            colors = [0x060c18; 4];
                        }
                    }
                    for y in 0..6 {
                        let py = by * 6 + y;
                        let dy = y as u32 * 43;
                        let left = mix(colors[0], colors[2], dy);
                        let right = mix(colors[1], colors[3], dy);
                        let start = (row * 24 + py) * 960 + col * 12 + bx * 6;
                        if flags & HIDPI != 0 || empty && !cursor && style & 2048 == 0 {
                            let scan = fx && py % 3 == 2;
                            let l = if scan { mix(left, 0x030615, 32) } else { left };
                            let r = if scan {
                                mix(right, 0x030615, 32)
                            } else {
                                right
                            };
                            for x in 0..6 {
                                put(
                                    FRAME,
                                    start + x,
                                    (0xff000000 | mix(l, r, x as u32 * 43)) as i32,
                                );
                            }
                            continue;
                        }
                        for x in 0..6 {
                            let px = bx * 6 + x;
                            let a = unsafe { *((atlas + py * 12 + px) as *const u8) as u32 };
                            let mut color = mix(left, right, x as u32 * 43);
                            if fx && py % 3 == 2 {
                                color = mix(color, 0x030615, 32);
                            }
                            if !empty && fx && a == 0 && px > 0 && px < 11 && py > 0 && py < 23 {
                                let p = (atlas + py * 12 + px) as *const u8;
                                let halo = unsafe {
                                    *p.sub(1) as u32
                                        + *p.add(1) as u32
                                        + *p.sub(12) as u32
                                        + *p.add(12) as u32
                                };
                                color = mix(color, fg, halo >> 4);
                            }
                            if a != 0 {
                                color = mix(color, fg, a + 1);
                            }
                            if cursor && py >= 21 {
                                color = 0x65ffe3;
                            }
                            if style & 2048 != 0 && py == 20 {
                                color = fg;
                            }
                            put(FRAME, start + x, (0xff000000 | color) as i32);
                        }
                    }
                }
            }
        }
    }
    if fx {
        // A drifting star field follows the current velocity field.
        for n in 0..56u32 {
            let seed = (n + tid * 56).wrapping_mul(2654435761);
            let band = tid as usize * 144;
            let row = ((seed >> 14).wrapping_add(frame >> (n % 3))) as usize % 140 + 2;
            let x = ((seed >> 5) as usize % 940) + 10;
            let i = (band + row) / 6 * W + x / 6;
            let drift = (at(FLOW, i * 4) >> 6).clamp(-8, 8);
            let ix = (band + row) * 960 + (x as i32 + drift) as usize;
            let cell = ((band + row) / 24 * 80 + (x as i32 + drift) as usize / 12) * 3;
            if at(CELLS, cell) & 1023 > 32 || at(CELLS, cell + 2) != 0 {
                continue;
            }
            let a = (wave((seed & 511) as i32 + (frame & 65535) as i32 * 6) + 128) as u32;
            put(
                FRAME,
                ix,
                (0xff000000 | mix(at(FRAME, ix) as u32, 0xc0eaff, a >> 1)) as i32,
            );
            if n % 17 == 0 {
                for j in 1..=8 {
                    let k = a / (2 * j as u32 + 1);
                    for p in [ix - j, ix + j] {
                        put(
                            FRAME,
                            p,
                            (0xff000000 | mix(at(FRAME, p) as u32, 0xc0eaff, k)) as i32,
                        );
                    }
                }
            }
            if n % 7 == 0 {
                for j in [ix - 1, ix + 1, ix - 960, ix + 960] {
                    put(
                        FRAME,
                        j,
                        (0xff000000 | mix(at(FRAME, j) as u32, 0x88ccff, a >> 2)) as i32,
                    );
                }
            }
        }
    }
    if flags & HIDPI != 0 {
        return present_hd(tid, frame);
    }
    let off = tid * 960 * 144 * 4;
    unsafe {
        asm!(
            "syncht",
            "loop0(2f, {n})",
            "2:",
            "v0 = vmem({s}++#1)",
            "{{ vmem({d}++#1) = v0 }}:endloop0",
            "syncht",
            n = in(reg) 960u32*144/32,
            s = inout(reg) FRAME as u32 + off => _,
            d = inout(reg) ARENA + 0x100000 + off => _,
            options(nostack),
        );
    }
}

#[inline(never)]
#[unsafe(link_section = ".kernels")]
pub(super) unsafe fn render(frame: u32, flags: u32, point: u32) -> (u32, u32) {
    unsafe {
        let desc = 0x8b91_0300 as *mut UdmaDesc0;
        if flags & (RESET | RESUME) != 0 {
            let (offset, bytes) = if flags & HIDPI != 0 {
                (0xa00000, 1024 * 1152)
            } else {
                (0x10000, 1024 * 288)
            };
            dma_issue(desc, ARENA + offset, bytes, FONT as u32);
            dma_wait();
            if flags & RESET == 0 {
                dma_issue(desc, SNAPSHOT, 0x120000, FLOW as u32);
                dma_wait();
            } else {
                asm!(
                    "v0 = vxor(v0,v0)",
                    "loop0(2f, {n})",
                    "2:",
                    "{{ vmem({s}++#1) = v0 }}:endloop0",
                    n = in(reg) 0x120000u32/128,
                    s = inout(reg) FLOW as u32 => _,
                    options(nostack),
                );
            }
        }
        dma_issue(desc, ARENA, 80 * 24 * 12, CELLS as u32);
        dma_wait();

        syncht();
        let w = &mut *(WORK_DESC_ADDR as *mut WorkDesc);
        // A release/acquire rendezvous separates each Jacobi iteration.
        for op in (if flags & FX != 0 { 10 } else { 22 })..=22 {
            let pass = if op == 22 { 9 } else { op };
            w.op = pass;
            w.pa = frame;
            w.pb = flags;
            w.out_va = point;
            w.done.store(0, Ordering::Release);
            w.epoch.fetch_add(1, Ordering::Release);
            stage(0, pass, frame, flags, point);
            syncht();
            while w.done.load(Ordering::Acquire) < 3 {
                asm!("pause(#4)", options(nostack));
            }
        }
        syncht();
        (frame, 0)
    }
}

// Expand one background strip per worker, then composite native 24x48 masks.
// Each 368640-byte strip fits its private 384 KiB VTCM slot.
#[inline(never)]
#[unsafe(link_section = ".kernels")]
fn present_hd(tid: u32, frame: u32) {
    let buf = 0x31640000usize + tid as usize * 0x60000;
    for row in tid as usize * 6..tid as usize * 6 + 6 {
        for y in 0..24 {
            let dst = buf + y * 15360;
            unsafe {
                asm!(
                    "loop0(2f, #30)",
                    "2:",
                    "v2 = vmem({s}++#1)",
                    "v1:0 = vshuff(v2,v2,{shift})",
                    "vmem({a}++#1) = v0",
                    "vmem({b}++#1) = v0",
                    "vmem({a}++#1) = v1",
                    "{{ vmem({b}++#1) = v1 }}:endloop0",
                    s = inout(reg) FRAME + (row*24+y)*3840 => _,
                    a = inout(reg) dst => _,
                    b = inout(reg) dst+7680 => _,
                    shift = in(reg) -4i32,
                    options(nostack),
                );
            }
        }
        unsafe {
            syncht();
        }
        for col in 0..80 {
            let cell = (row * 80 + col) * 3;
            let style = at(CELLS, cell) as u32;
            let glyph = style as usize & 1023;
            let cursor = style & 1024 != 0 && frame % 60 < 40;
            if matches!(glyph, 0 | 32) && !cursor && style & 2048 == 0 {
                continue;
            }
            let fg = at(CELLS, cell + 1) as u32;
            let mask = FONT + glyph * 1152;
            for y in 0..48 {
                let start = y * 1920 + col * 24;
                for x in 0..24 {
                    let a = unsafe { *((mask + y * 24 + x) as *const u8) as u32 };
                    let color = if cursor && y >= 42 {
                        0x65ffe3
                    } else if style & 2048 != 0 && (40..42).contains(&y) {
                        fg
                    } else if a != 0 {
                        mix(at(buf, start + x) as u32, fg, a + 1)
                    } else {
                        continue;
                    };
                    put(buf, start + x, (0xff000000 | color) as i32);
                }
            }
        }
        unsafe {
            asm!(
                "syncht",
                "loop0(2f, {n})",
                "2:",
                "v0 = vmem({s}++#1)",
                "{{ vmem({d}++#1) = v0 }}:endloop0",
                "syncht",
                n = in(reg) 2880u32,
                s = inout(reg) buf => _,
                d = inout(reg) ARENA + 0x100000 + row as u32 * 368640 => _,
                options(nostack),
            );
        }
    }
}
