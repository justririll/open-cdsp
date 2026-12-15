#!/usr/bin/env python3
"""Poll Q6SS PUB CP_CLK_CTL and the Q6SS CC branch CBCRs, idle vs under load.

READ-ONLY. Only the exact offsets proven readable live before:
  0x3230_0508 (CP_CLK_CTL), 0x3230_0438 (MEM_STATUS), 0x3230_0538 (L2ITCM_STATUS),
  0x3234_8040/8060/8080/80a0/80c0/8100/81c8 (branch CBCRs), 0x3234_a004.
No sweeps, no unknown offsets, no writes.
"""
import mmap, os, struct, subprocess, sys, time

REGS = [
    (0x32300508, "CP_CLK_CTL (+0x508)"),
    (0x32300438, "MEM_STATUS (+0x438)"),
    (0x32300538, "L2ITCM_STATUS (+0x538)"),
    (0x32348040, "CBCR 0x8040"),
    (0x32348060, "CBCR 0x8060"),
    (0x32348080, "CBCR 0x8080"),
    (0x323480a0, "CBCR 0x80a0"),
    (0x323480c0, "CBCR 0x80c0"),
    (0x32348100, "CBCR 0x8100"),
    (0x323481c8, "CBCR 0x81c8"),
    (0x3234a004, "CC_OFF_A004"),
]

fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
maps = {}
for pa, _ in REGS:
    base = pa & ~0xFFF
    if base not in maps:
        maps[base] = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED,
                               prot=mmap.PROT_READ, offset=base)
os.close(fd)

def snap():
    out = {}
    for pa, name in REGS:
        out[name] = struct.unpack_from("<I", maps[pa & ~0xFFF], pa & 0xFFF)[0]
    return out

def show(tag, s):
    print(f"== {tag}")
    for (pa, name) in REGS:
        v = s[name]
        print(f"  {name:26s} = 0x{v:08x}")
    sys.stdout.flush()

def diff(a, b):
    return {n: (a[n], b[n]) for (pa, n) in REGS if a[n] != b[n]}

show("IDLE", snap())

cmd = sys.argv[1:]
if not cmd:
    sys.exit(0)
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
time.sleep(6)  # let the workload get past load/startup into compute
hot = snap()
show("UNDER LOAD (t+6s)", hot)
time.sleep(4)
hot2 = snap()
d = diff(hot, hot2)
if d:
    print("== load drift:")
    for k, (x, y) in d.items():
        print(f"  {k:26s} 0x{x:08x} -> 0x{y:08x}")
p.terminate()
try:
    p.wait(10)
except Exception:
    p.kill()
time.sleep(2)
show("AFTER LOAD", snap())
