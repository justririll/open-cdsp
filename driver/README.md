# OpenCDSP compute ABI 1

Use the module built from this directory and the matching open firmware
(version 14) on X1E. Version 6 supports the compute extensions below. Version 5 remains supported for the original four
formats. Test caps.features before using extensions. Earlier firmware
does not expose compute formats.
Keep the device restricted to trusted clients. The legacy raw mailbox
interface is still available for compatibility.

## Minimal client

See [check-api.c](../tools/check-api.c) for a complete Linux C example
without ggml, FastRPC or a vendor runtime. Build on the target with

```sh
make -C driver
cc -O2 -Wall -Idriver tools/check-api.c -o check-api
```

With the matching open firmware running and module loaded, run
`./check-api` as the only client. It validates error handling and
checks constant matrix products and exact signed INT8 results on firmware 8.
The HMX check allows one FP16 ULP at 1024.

1. Open `/dev/open-cdsp` read/write and query `OPEN_CDSP_IOC_GET_CAPS`.
   Check the ABI and the bit for the desired format. Set bandwidth with
   `OPEN_CDSP_IOC_SET_BW` and map the arena with `MAP_SHARED`.
2. Fill disjoint regions for W, X and Y. Use 128-byte aligned byte
   offsets. For larger weights, use a page-aligned `MAP_USER` allocation
   and its handle, then `SYNC_BUF` for the device after filling it.
   The mapped weight range must be contiguous in IOVA space and fit
   within 48 windows of 16 MiB including the first window offset.
3. Submit a zero-initialized `struct open_cdsp_matmul` using
   `OPEN_CDSP_IOC_MATMUL`. It waits for completion and returns the
   firmware cycle count. Read Y only on success. A zero weight handle
   selects the arena. Only W may use a separate handle.
4. Serialize packing, submission and reading for each open file.
   Separate opens have independent arenas on firmware 10 through 14. Legacy raw
   mailbox access remains exclusive. Unmap before closing the descriptor.

An unsupported shape or flags returns EINVAL. Check ERANGE for overlapping
or out-of-bounds regions, ENOENT for unknown weight handles, E2BIG for
tile limits and EBUSY for conflicting sessions. Stop using the session
after ETIMEDOUT and restart the firmware before retrying.

## Layouts

All formats compute Y[N,M] from X[N,K] and W[M,K]. Offsets and sizes
are in bytes. M ranges from 16 to 700000. Format IDs are defined in
[open_cdsp_uapi.h](open_cdsp_uapi.h). The packed layouts below use
little-endian data and integer division. Quantized weights in a GGUF
file must be repacked first.

| Format | N | K | W bytes | X bytes | Y bytes |
|---|---|---|---|---|---|
| Q4_VECTOR | 1 | multiple of 1024 up to 16384 | 5MK/8 | 9K/8 | 4M |
| Q8_VECTOR | 1 | same | 9MK/8 | 9K/8 | 4M |
| Q4_BATCH | 4 to 32, step 4 | same | 5MK/8 | 9NK/8 | 4NM |
| Q8_BATCH | 2 to 32 | same | 9MK/8 | 9NK/8 | 4NM |
| INT8 | 1 to 32 | multiple of 128 up to 16384 | MK | NK | 4NM |
| HMX_U8S8 | 1 (firmware 15) | multiple of 32 up to 16384 | MK | 4K | 4M |
| Q4_HMX | 1 (firmware 14) | multiple of 32 up to 12800 | 5MK/8 | 4K | 4M |
| Q4_HMX | 32 to 1024, step 32 | multiple of 32 up to 12800 | 5MK/8 | 2NK | 2NM |

HVX input is limited to 1 MiB and HMX input to 4 MiB. All arena
allocations together must fit within the reported arena size.

* HVX weights are row-major. Each row has K signed bytes for Q8 or K/2
  packed bytes for Q4, then K/32 FP32 scales. Each 256-element Q4 group
  stores the first 128 codes in the low nibbles and the next 128 in the
  high nibbles. Code 8 means zero. Within each 1024-element chunk,
  scale for block b of 32 values is at lane (b%4)*8 + 7 - b/4.
* Vector X uses the Q8 row layout. Batch X groups four rows, then
  chunks of 1024 columns, each containing four successive 256-column
  spans with all four rows per span, followed by four vectors of 32
  FP32 scales in the same lane order. HVX Y is row-major FP32.
* HMX uses 32 by 32 tiles. X and Y are FP16 in tile-row order, with
  local index (row/2)*64 + 2*column + row%2. W is tiled by output then
  input. Each tile has 32 FP16 scales repeated twice each, then 512
  packed bytes. Input k and output c within the tile use byte
  128*(k/8)+4*c+2*(k%2)+(k/2)%2, high nibble when (k/4)%2 is one.

## Firmware 14

With `OPEN_CDSP_FEATURE_HMX_DECODE`, Q4_HMX accepts N=1 in either an
individual submission or a queue. M and K must be multiples of 32.
Weights use the prefill tile layout. Affine tiles occupy 768 bytes
(3MK/4 total) and limit K to 10880. Each 32-column block of X and Y
occupies one 128-byte vector. Put the live FP16 values at even indices
and zeros at odd indices. Read only the even indices of Y. Firmware
fills the remaining 30 rows in VTCM and returns only the first pair.

## Firmware 15

Query `OPEN_CDSP_HMX_U8S8` in `caps.formats` for the native INT8 HMX
decode. It computes exact signed i32 dot products of one uint8 activation
vector with signed-byte weights. M and K must be multiples of 32 and N
must be 1. W uses 32-row tiles of K signed bytes: input i of row r lives
at byte `(r/32)*32*K + (i/4)*128 + (r%32)*4 + i%4`. Each X
column takes four bytes with the value in byte zero. Y is row-major
int32. Weights are prefetched in 1 MiB VTCM batches, and the firmware
returns its cycle count. Verify with
`cc -O2 -Iapi -Idriver tools/check-hmx-int8.c api/ocdsp.c -o check-int`
and run `./check-int` on the active firmware: it checks extreme codes,
random rows, every output lane and both fully set and cleared inputs
from K=32 through K=16384.

`OPEN_CDSP_FEATURE_PIPELINE` allows `OPEN_CDSP_MATMUL_PIPELINE` on
single-token Q4_HMX submissions. The firmware then overlaps the HVX
weight expansion of the next row group with HMX compute on the current
one using two VTCM banks.

## Firmware 13

For affine Q4_VECTOR and Q4_BATCH at K=512, check
`OPEN_CDSP_FEATURE_SHARED_PLANE` and set both
`OPEN_CDSP_MATMUL_SHARED_PLANE` and `OPEN_CDSP_MATMUL_AFFINE`.
Each weight row uses 256 code bytes and one 128-byte FP32 vector.
For block b, put its scale at (b%4)*8 + 3 - b/4 and its offset four
lanes later. X retains separate scale and sum vectors using the same
respective lanes. Zero unused lanes. Do not combine with GROUP16.

## Firmware 12

Check `OPEN_CDSP_FEATURE_GROUP16_AFFINE` before combining GROUP16 and
AFFINE on Q4_VECTOR or Q4_BATCH. Use S=max(128,K/4) bytes per scale
plane. Each W row occupies K/2+2S bytes and X uses K+2S bytes per token.
Append offsets and activation sums in natural 16-element group order,
after all scales for the row or four-token batch. Zero unused entries.

The ggml hook accepts Q2_K with F32 or Q8_K activations for K divisible
by 256 up to 8192. It expands each two-bit code to a nibble by adding
eight, preserving the original per-group scale and negative minimum.
HMX uses padded 32-element groups with zero activation tails.
Allow for expanded weights when sizing the cache.

## Firmware 11

With `OPEN_CDSP_FEATURE_Q8_AFFINE`, Q8_VECTOR and Q8_BATCH accept
`OPEN_CDSP_MATMUL_AFFINE`. Each W and X row occupies K+2S bytes,
where S=max(128,K/8). Append S bytes of FP32 offsets to W and S bytes of
FP32 activation sums to X after the usual scales. Use natural 32-element
group order for these two extra planes and zero unused entries. The DSP adds
the dot product of offsets and sums to each result. For Q8, GROUP16 and AFFINE
are mutually exclusive. Query this feature before submitting to older drivers.

## Multiple clients on firmware 10 through 14

Check `OPEN_CDSP_FEATURE_MULTI` in `caps.features`. Call `oc_open(&d, -1)`
once per independent client. Duplicating or inheriting a descriptor
shares a session. The first mapped session uses the carveout. Each
additional session uses a private 16 MiB SMMU window. DMA allocation
can require up to 32 MiB to satisfy alignment. Weight handles are local
to the open file. The driver serializes complete submissions, including
an entire queue, on one mailbox. A long submission can delay other clients.
If compute is waiting when a frame finishes, the same renderer yields
for one frame duration (up to 50 ms, including presentation time).
Bandwidth votes use the largest active request. This interface is intended
for trusted local clients.

With the terminal or another launcher already running, use
`tools/open-cdsp-ctl join ./my-client` to attach without a firmware switch.
The wrapper sets `OPEN_CDSP=1 OPEN_CDSP_API=1`. The process must use
the ioctl API. The launcher waits for the remaining clients to close
before restoring stock and rejects new connections during shutdown.
A renderer reserves bytes 0xc00000 through 0xd1ffff in its own arena
for context switches. Compute in the same session invalidates this state.

Run the two-process isolation and render-resume test with
`cc -O2 -Iapi -Idriver tools/check-multi.c api/ocdsp.c -o check-multi`
and `./check-multi` on the active firmware. The test also cycles through
eight clients with alternating sets of pinned weights while the first
session stays open. This exercises address reuse in a live SMMU bank.

Set `OPEN_CDSP_SHAPES=1` for ggml profiling. At normal exit the hook prints
up to 256 distinct type/format/M/K/N combinations for direct MATMUL calls.
Each line aggregates firmware cycles, host ioctl time (including contention)
and packed weight bytes. Queued submissions are excluded.

## Version 9 features

When `OPEN_CDSP_FEATURE_GROUP16` is set, HVX Q4_VECTOR, Q4_BATCH,
Q8_VECTOR and Q8_BATCH accept `OPEN_CDSP_MATMUL_GROUP16`. Set K to
256 or a multiple of 512 up to 16384. Each row has S=max(128,K/4)
bytes of scales. Keep 16 codes per scale, using K/2 packed bytes for
Q4 or K signed bytes for Q8, followed by S bytes of FP32 scales.
Within a 512-element chunk, group b uses lane (b%8)*4 + 3 - b/8.
For K=256 replace 3 with 1 and zero unused lanes. Q4_BATCH interleaves
four tokens per 256-element span and stores the four scale vectors
after two spans (one for K=256). Q8_BATCH concatenates vectors.
The flag is incompatible with affine offsets, HMX and raw INT8.

## Version 8 features

Query `caps.formats` before using Q8_BATCH or INT8. Q8_BATCH uses N
consecutive Q8_VECTOR inputs with no interleaving. Every input shares
the current DMA weight tile. INT8 takes contiguous row-major signed bytes
for W and X and writes exact row-major signed INT32 dot products. Neither
format accepts the affine flag. Both support queued execution.

Q4_K uses the same affine layout as version 6. The HVX kernel now adds
the correction before the horizontal reduction and writes each result once.

## Version 6 features

* `OPEN_CDSP_FEATURE_SHORT_K` adds K=256 and 512 for all HVX formats.
  Use S=max(128,K/8) bytes for each scale array. Each Q4 weight row
  takes K/2+S bytes, Q8 and X rows take K+S. For short K use
  lane (b%4)*8 + K/128 - 1 - b/4. Zero unused lanes. In batch mode
  the four scale vectors follow K/256 spans of four rows each.
* `OPEN_CDSP_FEATURE_AFFINE` allows `OPEN_CDSP_MATMUL_AFFINE` for Q4.
  Append S bytes of FP32 offsets to each HVX weight row and S bytes
  of FP32 sums of unquantized inputs to each vector X. For batch X
  append all four sum arrays after each complete group of four rows.
  Both use natural block order with zero padding. The offset is
  8 times the block scale minus the block minimum magnitude for Q4_K.
  The firmware adds the dot product of offsets and sums to each output.
  HMX inserts a second 128-byte FP16 vector of duplicated offsets
  after the scales in each W tile (768 bytes total, K up to 10880).
* `OPEN_CDSP_FEATURE_QUEUE` enables `OPEN_CDSP_IOC_SUBMIT`. Fill
  `count` and 1 to 32 entries in `jobs` of a zero-initialized
  `struct open_cdsp_queue`. All jobs are validated before execution.
  They run in order with one synchronous submission. Shared inputs
  are allowed. Keep separate output regions for results needed later.
  The 48 mapping windows must cover the entire submission. On success
  check `completed == count` and read each job's counters. See
  [check-api.c](../tools/check-api.c) for validation and reuse tests.

## ik_llama

Compile [the hook](../llama/open_cdsp_ggml.c) together with
[open_cdsp_plan.h](../llama/open_cdsp_plan.h),
[open_cdsp_q40.h](../llama/open_cdsp_q40.h),
[open_cdsp_moe.h](../llama/open_cdsp_moe.h),
[open_cdsp_dense.h](../llama/open_cdsp_dense.h) and
[open_cdsp_wide.h](../llama/open_cdsp_wide.h) on the include path.
Add the driver include directory for ioctl support. The fork must
already call the hook from ggml. Set `OPEN_CDSP=1 OPEN_CDSP_API=1`
and check for `driver compute API v1` in stderr. HMX initializes on
demand and the hook ignores OPEN_CDSP_PLL. Q4_K correction runs on
the DSP with affine support, otherwise on the CPU. The mailbox path
remains the default. Missing API support causes explicit API requests
to decline offload.

For Q4_0 MoE gate/up projections with 512 rows and 2048 columns, set
`OPEN_CDSP_MOE=1 OPEN_CDSP_Q40_DIRECT=1 OPEN_CDSP_Q40_TILES=1` in API mode.
Firmware 19 and the matching driver compact groups of up to 16 tiled
matrices sharing one activation and consecutive outputs. The ioctl stays
synchronous. Check the `Q4_0 direct completed` and `requested` counters.
The first pass packs and pins a copy of each tensor (144 MiB for 256
experts, 11.25 GiB for 40 pairs). Report setup time separately from
warm decode. The hook requests transparent huge pages for these copies
by default. Set `OPEN_CDSP_Q40_THP=0` to test ordinary pages with the
same alignment. Neither mode changes the GGUF file.

Firmware 20 adds optional `OPEN_CDSP_Q40_SWIGLU=1` for tiled up/gate
pairs. The DSP applies the activation limit after SiLU and clamps up
symmetrically. The first output slot holds the product. The second slot
publishes the one-based pair index. Do not reuse the arena until the
graph ioctl returns, even if all eight indices are visible.

For the OpenCDSP-enabled ik_llama fork, apply
[the scheduler patch](../llama/ik-llama-q40-stream.patch) at the fork
root and rebuild ggml with the updated hook. `OPEN_CDSP_Q40_STREAM=1`
allows adjacent single-token up/gate and Q4_K down nodes with eight
routes to overlap. One thread submits the graph, one copies and quantizes
completed rows and the rest run the existing IQK kernel.
`OPEN_CDSP_Q40_STREAM=2` also schedules compatible shared experts early
(Q4_K gate/up and Q4_K or Q6_K down). The scheduler holds their outputs
until the original graph nodes execute. Other shapes use mode 1 or the
existing graph path. For testing, use `1v` or `2v` to check streamed down
against ggml CPU execution and shared results against single-thread IQK.
The verification mode asserts bitwise equality and affects timing.
SwiGLU and streaming are off by default.

Use `OPEN_CDSP_Q40_STREAM=2p` to collect per-layer host timings on stderr.
For five consecutive tg64 runs with 40 routed layers, discard the first
run with `python3 tools/profile-q40-stream.py --skip 64 run.stderr`.
`wait` averages the accumulated time waiting for eight cached rows across
down workers. `slow_wait` measures the worker that finishes last. `copy`
includes activation quantization. `after_ready` measures submission return
relative to the producer observing the final DSP marker, and `after_down`
relative to the final down worker. Negative values mean the submitter
finished earlier. `exposed` counts only positive after_down delays.
`join` measures the remaining time until the submitter passes the first
completion barrier. `drain` includes the result copy and second barrier.
These intervals overlap. Time uninstrumented runs separately for throughput.

Firmware 21 adds an experimental single-token MoE command for the 40-layer
Qwen model with 2048 channels, 256 experts, top 8 and 512 hidden units.
The scheduler patch above replaces 19 nodes per layer, including the
router, routed Q4_0 up/gate, SwiGLU, Q4_K down and the gated shared
expert (Q4_K or Q6_K down). The rest of the graph still runs through ggml.
Keep the streaming path disabled during this test.

Build the cache from the repository root on the inference machine. Use
a new destination with at least 18,624,806,912 bytes free. The cache
is tied to the original file identity and timestamps. Keep both files
unchanged throughout the process and only load trusted caches.
If the model device number changes after reboot (possible on Btrfs),
the identity check returns ESTALE. Rebuild the cache from the same
GGUF and update `OPEN_CDSP_MOE_CACHE` before benchmarking.

```sh
gcc -O3 -march=native -fPIC -shared -fopenmp -Illama tools/pack-cdsp-moe.c -o pack.so
python3 tools/pack-cdsp-moe.py "$model" weights.ocdsp pack.so
gcc -O3 -Illama -Idriver tools/check-cdsp-moe.c -lm -o check-moe
./check-moe "$model" weights.ocdsp 40
export OPEN_CDSP=1 OPEN_CDSP_API=1 OPEN_CDSP_MOE=0
export OPEN_CDSP_MOE_MODEL="$model" OPEN_CDSP_MOE_CACHE="$PWD/weights.ocdsp"
export OPEN_CDSP_MOE_ONLY=1
OPEN_CDSP_MOE_VERIFY=1 llama-bench -m "$model" -mmp 1 -rtr 0 -ngl 0 -t 10 -p 0 -n 1 -r 1 2>verify.log
python3 tools/check-moe-log.py verify.log 1 --routes
llama-bench -m "$model" -mmp 1 -rtr 0 -ngl 0 -t 10 -p 0 -n 64 -r 3
```

The standalone check uses a scalar reference. Verification logs relative
L2 against the original graph and keeps its output. Check for 40
`MOE_VERIFY` lines per token and a final `CDSP MoE layers=7680` for
three tg64 runs. The first run includes lazy pinning of 444 MiB per
layer. On Btrfs the hook may require access to /proc/self/map_files.
With the MoE cache configured, `OPEN_CDSP_MOE_ONLY=1` disables the legacy
streaming hook and ordinary OpenCDSP matrix offload. This leaves dense
projections on the CPU with the settings above. Unset the switch to
compare against mixed offload. Unset both cache variables to return to
the original graph. The one-token verification passed relative L2 below
1e-5 on all 40 layers in the MoE-only run. Repeat with representative
inputs before drawing conclusions about longer sequences.

Firmware 22 adds an opt-in dense path. Rebuild the driver, firmware and
hook together. Add `OPEN_CDSP_DENSE_K=1` to the MoE-only example to run
large Q4_K and Q6_K projections on HVX while keeping the legacy dense
hook disabled. The new path requires a single contiguous F32 input of
2048 elements and 4096 to 16384 output rows in multiples of 512.
It packs weights once per process without requantization, asks Linux
for transparent huge pages and pins the resulting read-only tiles.
The packed weights share the `OPEN_CDSP_CACHE_MB` budget with legacy
slabs. The hook reports successful `DENSE_K` calls and aggregate cycles
per format. Unsupported operations and allocation failures can fall back
to ggml. The scheduler patch can combine two projections sharing an
input and weight type if their combined output fits in 16384 rows.
Run `tools/check-q40-sim.sh` with the Hexagon SDK on PATH to compare both
tile formats against the scalar GGUF reference with Q8_1 activations.

Firmware 23 supports 53-vector Q6_K tiles. The dense hook selects these
when advertised. Use `OPEN_CDSP_Q6_PACKED=0` for the older 69-vector layout
in the fixed-width path. Both preserve the six weight bits. The shared
expert in the existing MoE cache keeps its original packing.

For the experimental extended path, apply the matching scheduler patch
and add `OPEN_CDSP_DENSE_WIDE=1 OPEN_CDSP_CACHE_MB=2304` to the dense
configuration above. It accepts a single F32 input, immutable contiguous
Q4_K or Q6_K weights with K divisible by 256 up to 8192, and the 2048 by
128 BF16 indexer. A partial 32-row tile is padded with zeros. Each
projection can have up to 262144 rows. The hook pins separate chunks of
up to 16384 rows for the vocabulary projection and returns all logits.
The GGUF mapping and tensor addresses must remain stable for the process
lifetime. Adjacent projections with the same input can share one graph
submission. Check the actual offload counts and CPU fallbacks before
interpreting benchmark results.

Set `OPEN_CDSP_PROFILE_GRAPH=64` to sample graph number 64 on the first
worker. Run `python3 tools/profile-cdsp-nodes.py bench.stderr` to summarize
the wall times through each node's last barrier. The offload counter
tracks the single-token MoE and dense paths. Use it with legacy offload
disabled. The cold tg64 pass includes packing and page pinning. For
throughput use `-n 64 -r 6` and report the last five samples separately.

Build the standalone probe with
`gcc -O2 -Wall -Illama -Idriver tools/probe-cdsp-dense.c -o probe-dense`.
Run `./probe-dense weights.ocdsp` on an idle device. Columns are median
cycles over 11 samples after two warmups. Formats 0, 1 and 9 mean Q4_K,
69-vector Q6_K and 53-vector Q6_K. DMA and hot compute include setup.
Hot compute loads one tile before repeating it. Only normal mode writes
the output. The file samples use the first layer and the same byte count
as the anonymous mapping. The probe reads smaps while the pins are live.

For intermediate comparisons build the firmware with `--features moe-trace`,
set `OPEN_CDSP_MOE_TRACE=1` alongside `OPEN_CDSP_MOE_VERIFY=1`, and pass
`--trace --routes` to the checker. The diagnostic build reserves 775
additional 128-byte vectors after the result for requests with input
offset 128 and output offset 0x100000. Use it only with the matching hook.
It copies activations and down projections from VTCM after DMA completes.
Normal requests use input offset zero. Use a standard build for deployment.

Set `OPEN_CDSP_MOE_REPLAY=1` in the same verification process and pass
`--replay` to the checker to run three additional commands per layer.
Input offsets 256 and 384 replay IQK Q8_1_X4 blocks (expanded to the DSP
layout) and CPU SwiGLU floats respectively. Offset 512 replays eight CPU
down outputs with the shared contribution zeroed. All replays reuse the
same layer input, validate the expert order, and require the matching
diagnostic firmware. The checker compares 128 routed blocks per layer
(5120 per token, 10240 half precision fields) and all 320 individual
expert outputs. These calls are excluded from throughput measurements.

The checker reports mean pcycles per layer. Shared work is separate from
the sum across the eight routed experts. The wait columns include only
exposed waits. The final trace copy is excluded. Stage 9 checks normalized
router probabilities, 11 and 12 check routed SwiGLU and down, 13 reconstructs
their weighted sum, 15 and 16 check shared SwiGLU and down, and 17
reconstructs the gated shared output. `MOE_SCALE` logs changes to the
binary16 scale and scaled sum when re-quantizing the two captured
activation vectors on the host. This diagnostic never replaces CPU
reference outputs or changes the acceptance threshold.

The dense hook accepts F32 activations for Q4_0, Q4_K, Q3_K, Q8_0,
Q4_1 (affine Q4), Q5_0 and Q6_K (expanded once to signed Q8). Firmware
11 adds Q5_1 and Q5_K via affine Q8. Each 5-bit code is expanded once
to a byte, preserving the original scale and offset. All nine formats
accept prequantized Q8_K activations with 292- or 296-byte blocks on
firmware 11 when K is divisible by 256 and the format is enabled. This
path copies codes and rearranges scales and sums for HVX. It does not
requantize the input or force the model to generate Q8_K tensors.

The planner uses the packed K, output width, token count, VTCM and
arena limits. It pads the final group of two or three HVX rows and permits
HMX from 16 tokens for aligned Q4 shapes. For short tails in the same
submission it compares the bytes of FP16 padding with another weight
read. This is a heuristic. HMX packing is lazy and cached. Q3_K and Q6_K use groups of 16 on firmware 9 for HVX
(original K up to 8192). Q3_K still pads to groups of 32 for HMX
and older firmware. Q6_K requires group-16 support and `OPEN_CDSP_Q6=1`.
It is opt-in because expanding these weights to signed bytes slowed
large projections in the Qwen4 benchmark.
`OPEN_CDSP_MOE=1` enables grouped routing and queued single-token
experts. SiLU and routing still run on the host.

Run the portable planner test with
`cc -O2 tools/check-plan.c -o check-plan && ./check-plan`.
Build [check-moe.c](../tools/check-moe.c) against the same ik_llama
headers and libggml as the hook, link with -lm and set all three
environment variables above. It compares dense, routed and fused
products with CPU references on the target. Other applications can
issue the ioctls directly. Installing the driver alone does not
register a backend with an unmodified runtime.


### Single-token HMX decode

Use `OPEN_CDSP_HMX_DECODE=1` with the ioctl hook for all eligible
single-token F32 inputs, or `auto` for M >= 1024, packed K <= 2048
and 32-value groups. The default is off. `OPEN_CDSP_HMX=0` overrides
both options. The hook reuses prefill tiles and can require a second
weight copy. Unsupported shapes, Q8_K inputs, Q8 weights and unavailable
tile cache use the existing paths. A queue switches as a unit so that
all products sharing an activation use the same layout. The optional
team patch also routes shared SwiGLU projections with `OPEN_CDSP_MOE=1`.
Activation and routing remain on CPU. Check `HMX_DECODE` at process exit
for completed dense and queued products. FP16 and HVX results can differ.

On the target X1E Linux machine, build the matching module and release firmware in the
project and put the patched library at `target/ik-hook/libggml.so`.
From the project directory run:

```sh
sudo tools/run-hmx-decode /path/to/ik_llama/build/bin/llama-bench \
  -m /path/to/model.gguf \
  -ngl 0 -t 6 -p 0 -n 32 -r 3 -mmp 1 -rtr 0
```

The launcher uses the project artifacts for the command lifetime,
defaults to HMX decode with a 6144 MiB cache, and restores stock firmware
on exit. Use `sudo OPEN_CDSP_HMX_DECODE=auto tools/run-hmx-decode ...`
for shape selection. Run only trusted commands because they run as root.

### Parallel HMX output conversion

For the ik_llama fork with the existing synchronous OpenCDSP hook, apply
[ik-llama-team.patch](../llama/ik-llama-team.patch) at the fork root and
rebuild ggml with the matching hook. The patch reuses the graph workers to
convert final HMX results of at least 32768 elements. Workers take disjoint
32x32 tiles between two ggml barriers. One graph owns the hook and arena
at a time. Separate processes still use independent arenas.

The original `open_cdsp_mul_mat_run` remains synchronous. For the patched
fork, build [check-team.c](../tools/check-team.c) against its ggml headers
and library. Run with `OPEN_CDSP=1 OPEN_CDSP_API=1 OPEN_CDSP_HMX=1`.
It compares graph output byte for byte with synchronous output using
1, 2, 3 and 6 workers, including the last partial tile of a split batch.

## HMX checks

Build `cc -O2 -Iapi -Idriver tools/check-hmx.c api/ocdsp.c -o check-hmx`
and run `./check-hmx` on firmware 11. It selects a different K block per
token tile and iteration, checks every output lane, and reports the median
of nine jobs per shape. It exercises incomplete DMA groups, output stripes,
non-power-of-two widths and the maximum supported K in both layouts.

Use `OPEN_CDSP_PROF=1` with the ggml hook for HMX timing. The first
calls show firmware phase counters in units of 1024 cycles. At exit,
`HMX_TOTAL` reports host milliseconds spent packing activations, waiting
for compute (including scheduling), and converting output. These totals
exclude one-time weight packing and operations outside the HMX path.

## Q4 decode checks

Build `cc -O2 -Iapi -Idriver tools/check-short.c api/ocdsp.c -o check-short`
and run `./check-short` on the active firmware. The test verifies K=256
symmetric and affine results against a scalar reference, including partial
four-row groups and DMA tile boundaries. It reports the median firmware
cycle count over 31 jobs at M=8192. Compare runs with the same power votes
and client load. The cycle count excludes host scheduling and packing.

## Offline verification

After a release firmware build, put the Hexagon SDK tools on PATH and
run `tools/check-hvx.sh` with the same Rust toolchain and target directory.
This runs the Q4 and Q8 Rust slice bodies on the v73 simulator. The CPU
reference checks vector, batch, affine, short-row and HMX unpack cases. DMA, the
driver and thread synchronization still require tests on the device.

On ARM64 compile `tools/check-group16.c` with the same ggml include
directories as the hook, `-Idriver -march=native`, and link with ggml
and libm. It checks Q2_K, Q3_K and Q6_K packing for every multiple of 256
through 8192 without opening the NPU.
