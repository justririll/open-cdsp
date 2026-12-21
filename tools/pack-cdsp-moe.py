"""Build the X1E MoE cache atomically without modifying the source model."""
import argparse
import ctypes as ct
import mmap
import os
from pathlib import Path
import struct
import tempfile

M = 1 << 20
NAMES = ('up_exps', 'gate_exps', 'down_exps', 'gate_inp', 'gate_inp_shexp',
         'up_shexp', 'gate_shexp', 'down_shexp')
OFF = (0, 144*M, 288*M, 436*M, 438*M, 438*M+8192, 438*M+8192+606208, 438*M+8192+1212416)
SHAPES = ([2048,512,256],[2048,512,256],[512,2048,256],[2048,256],[2048],
          [2048,512],[2048,512],[512,2048])
TYPES = (2,2,12,0,0,12,12,14)
SIZES = (144*M,144*M,144*M,2*M,8192,589824,589824,860160)


def tensors(f):
    def get(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

    def string():
        n = get('Q')
        if n > 1<<20:
            raise ValueError('oversized key')
        return f.read(n).decode()

    def skip(t, n=1):
        if t == 8:
            for _ in range(n):
                f.seek(get('Q'),1)
        elif t == 9:
            skip(get('I'),get('Q'))
        else:
            f.seek([1,1,2,2,4,4,4,1,0,0,8,8,8][t]*n,1)

    if f.read(4) != b'GGUF' or get('I') != 3:
        raise ValueError('expected GGUF v3')
    count, meta = get('Q'), get('Q')
    align = 32
    for _ in range(meta):
        k, t = string(), get('I')
        if k == 'general.alignment' and t == 4:
            align = get('I')
        else:
            skip(t)
    entries = {}
    for _ in range(count):
        name = string()
        dims = [get('Q') for _ in range(get('I'))]
        entries[name] = (dims,get('I'),get('Q'))
    base = (f.tell()+align-1)//align*align
    size = os.fstat(f.fileno()).st_size
    for layer in range(40):
        for j, suffix in enumerate(NAMES):
            key = f'blk.{layer}.ffn_{suffix}.weight'
            dims, kind, start = entries[key]
            alt = j == 7 and kind == 12
            length = 589824 if alt else SIZES[j]
            if dims != SHAPES[j] or (kind != TYPES[j] and not alt) or base+start+length > size:
                raise ValueError(f'unsupported tensor {key}: {dims}, type {kind}')
            yield (layer,j,8 if alt else j,base+start,length)


def identity(f):
    st = os.fstat(f.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def build(model, dest, lib):
    pack = ct.CDLL(str(lib.resolve())).pack_moe
    pack.argtypes = [ct.c_uint,ct.c_void_p,ct.c_void_p]
    pack.restype = None
    with model.open('rb') as f, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        ident = identity(f)
        entries = list(tensors(f))
        os.posix_fallocate(tmp.fileno(),0,M*2+40*444*M)
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as src:
            source = ct.addressof(ct.c_char.from_buffer(src))
            for layer in range(40):
                with mmap.mmap(tmp.fileno(),444*M,offset=M*2+layer*444*M) as out:
                    base = ct.addressof(ct.c_char.from_buffer(out))
                    for _,j,kind,offset,length in entries[layer*8:layer*8+8]:
                        pack(kind,base+OFF[j],source+offset)
                        first = (offset+4095)&~4095
                        end = (offset+length)&~4095
                        src.madvise(mmap.MADV_DONTNEED,first,end-first)
                        os.posix_fadvise(f.fileno(),first,end-first,os.POSIX_FADV_DONTNEED)
                print(f'{layer+1}/40',flush=True)
        if identity(f) != ident:
            raise RuntimeError('source changed while packing')
        tmp.write(struct.pack('<8s5Q',b'OCDMOE01',*ident))
        for layer,j,kind,offset,_ in entries:
            tmp.write(struct.pack('<QQ',offset,kind))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','dest','library'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.dest.exists():
        parser.error('choose a new destination')
    build(args.model,args.dest,args.library)
