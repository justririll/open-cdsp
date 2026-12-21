# `open-cdsp` Integration & Architecture Guide (For AI Agents & Developers)

This document is the technical reference for integrating **`open-cdsp`** into external projects — including **LLM runtimes** (`llama.cpp`, `ik_llama.cpp`), **real-time vision / super-resolution / frame-generation pipelines**, and custom bare-metal Hexagon V73 kernels on Qualcomm Snapdragon X Elite (`x1e80100`).

---

## 1. What `open-cdsp` Is

`open-cdsp` replaces the proprietary Qualcomm CDSP firmware (`qccdsp8380.mbn`) and FastRPC stack with:

1. **Bare-metal `#![no_std]` Rust firmware** (`src/`, ~46 KB ELF) running directly on all 4 hardware threads (`T0..T3`) of the Hexagon V73 CDSP with direct access to **HVX** (128-byte vector units), **HMX** (32×32 matrix engine), **8 MB VTCM**, and **per-thread User DMA**.
2. **Linux kernel driver** (`driver/open_cdsp.c`, `/dev/open-cdsp`) providing:
   - Multi-GB userspace buffer pinning via CDSP SMMU context banks (`compute-cb@1..N`, 36-bit PA/IOVA).
   - 16 MB shared uncached/WC carveout arena (`mmap`) for activations, outputs, and small descriptors.
   - Synchronous and asynchronous (`_START` / `_WAIT`) ioctl submission, including batched queues (`OPEN_CDSP_IOC_SUBMIT`, up to 32 ops per single doorbell, ~15 µs host overhead).
   - Automatic boot-time HMX power-up, Q6 PLL slew (`1305.6 MHz`), ICC interconnect voting, and sysfs telemetry (`/sys/class/misc/open-cdsp/stats`).
3. **Reference userspace hooks** (`llama/open_cdsp_ggml.c`, `tools/open-cdsp-top`, `tools/open-cdsp-bus`, `tools/open-cdsp-ctl`).

### Hardware Capabilities (Snapdragon X Elite `x1e80100`, Linux EL2)
- **Q6 Clock:** configurable via `q6_pll_l` up to `0x49` (`1401.6 MHz`, stock `960 MHz`; `0x44–0x46` / `1305.6–1344 MHz` recommended for sustained mixed GPU+NPU loads).
- **Bus / AXIM Clock:** `980 MHz` stock, `1066 MHz` via `open-cdsp-bus 1066`.
- **Multi-client:** Supported (`OPEN_CDSP_FEATURE_MULTI`), serialized cleanly via `session_lock` in the kernel driver.

---

## 2. Critical Hardware Safety Rules (Mandatory)

Violating these rules can freeze or reset the Snapdragon X Elite SoC:

1. **NEVER touch `remoteproc0` (ADSP).** Only `remoteproc1` is CDSP. Always switch firmware with `open-cdsp-ctl start` / `open-cdsp-ctl stop`.
2. **Wait ≥ 20 seconds between CDSP restarts.** Rapid back-to-back CDSP restarts can trigger page-table corruption. `open-cdsp-ctl start` enforces this wait automatically.
3. **Never `SIGKILL` a process stuck inside a CDSP ioctl** and never scan `/proc/*/fd` or `ps -o wchan` on a hung CDSP process. Use `SIGTERM`, and if the mailbox is stuck (`EBUSY` / `ETIMEDOUT`), reboot CDSP via `open-cdsp-ctl start`.
4. **HMX Power Sequencing (V73 Hardware Erratum):** `cdsp_hmx_enable()` MUST run once per CDSP boot *before* any HVX/VTCM traffic and *before* Q6 PLL slew. The driver enforces this in `begin_job()` using `mailbox + 0x68` (`boot_cookie = 0x484d5831`), which firmware zeroes on every boot. Never manually enable HMX after HVX jobs have already run.
5. **Clock Limits:** Never set `q6_pll_l > 0x49` (`1401.6 MHz`). Never reprogram GCC GPLLs. Always restore bus to `980 MHz` (`open-cdsp-bus 980`) and stock firmware (`open-cdsp-ctl stop`) when leaving the device idle for normal desktop/FastRPC use.
6. **One NPU Owner at a Time:** `open-cdsp` replaces stock FastRPC on `remoteproc1`. Stock QNN / Hexagon SDK / `fastrpc` processes cannot run simultaneously with `open-cdsp`.

---

## 3. Userspace Integration Guide (`driver/open_cdsp_uapi.h`)

Include `driver/open_cdsp_uapi.h`. No external libraries or SDKs are required — only standard Linux `open()`, `mmap()`, and `ioctl()`.

### Step 1: Open Device & Query Capabilities
```c
#include "open_cdsp_uapi.h"

int fd = open("/dev/open-cdsp", O_RDWR);

struct open_cdsp_caps caps = {0};
ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps);
// Current production values:
//   caps.abi == 1
//   caps.firmware == 16
//   caps.arena_bytes == 16 * 1024 * 1024 (16 MB)
//   caps.alignment == 128
```

### Step 2: Map the 16 MB Shared Arena
The arena holds input activations (`X`), outputs (`Y`), and optionally small weights (`weight_handle == 0`).
```c
void *arena = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
```
> **Rule:** Never `mmap` `OPEN_CDSP_MMAP_MBOX_OFF` (`0x0`) in compute clients — that puts the fd into exclusive `raw_owner` mode (used only by `open-cdsp-bus` and low-level diagnostics) and blocks all compute ioctls with `-EBUSY`.

### Step 3: Vote Interconnect Bandwidth (Required for Full Speed)
Without an ICC vote, the NSP NoC stays at idle clocks (~19.2–200 MHz).
```c
struct open_cdsp_bw_req bw = {
    .avg_kbps  = 20000000,   // 20 GB/s average
    .peak_kbps = 135000000,  // 135 GB/s peak (lifts NSP rail to TURBO_L1)
};
ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw);
```

### Step 4: Pin Large Weight / Tensor Buffers (Zero-Copy via SMMU)
Allocate page-aligned userspace memory (e.g. `posix_memalign(..., 4096, size)` in 64 MB slabs — up to 24+ GB total across multiple handles) and pin it once:
```c
struct open_cdsp_map_req map = {
    .user_addr = (uint64_t)(uintptr_t)slab_ptr,
    .size      = slab_size, // page-aligned, e.g. 64 * 1024 * 1024
};
ioctl(fd, OPEN_CDSP_IOC_MAP_USER, &map);
// Returns map.handle (use as weight_handle) and map.iova (36-bit PA/IOVA).
```
After writing weights/data from CPU into `slab_ptr`, flush caches to DRAM once:
```c
struct open_cdsp_sync_req sync = {
    .handle = map.handle,
    .dir    = OPEN_CDSP_SYNC_FOR_DEVICE,
};
ioctl(fd, OPEN_CDSP_IOC_SYNC_BUF, &sync);
```
> **Note:** `arena` is mapped write-combining/uncached, so `X` written into `arena` and `Y` read from `arena` do **not** require `SYNC_BUF` (a normal `dmb ish` / ioctl barrier suffices).

### Step 4b: Zero-Copy Vulkan / GPU Import (`OPEN_CDSP_IOC_MAP_DMABUF`)
For **Vulkan (`Adreno X1-85`) ↔ NPU (`Hexagon V73`)** zero-copy pipelines (e.g., 30–60 MB SR/optical-flow surfaces that exceed the 16 MB arena), export a `dma-buf` fd from Vulkan (`VK_KHR_external_memory_fd`) or `/dev/dma_heap/system` and import it directly into a CDSP SMMU context bank (requires `OPEN_CDSP_FEATURE_DMABUF`, bit 12):
```c
struct open_cdsp_dmabuf_req dm = { .fd = vulkan_dmabuf_fd };
ioctl(fd, OPEN_CDSP_IOC_MAP_DMABUF, &dm);
// Returns dm.handle, dm.size, and dm.iova (36-bit CDSP PA: SID << 32 | IOVA).
// Works with OPEN_CDSP_IOC_SYNC_BUF, OPEN_CDSP_IOC_UNMAP, and weight_handle in matmul/submit!
```

### Step 5: Execute Single, Batched, or Async Ops
- **On-NPU Transformer Primitives (`OPEN_CDSP_IOC_NN_OP`, `OPEN_CDSP_FEATURE_NN_OPS = 1 << 14`):**
  - 4-thread HVX-accelerated ops: `OPEN_CDSP_NN_RMSNORM (0)`, `OPEN_CDSP_NN_ROPE (1)`, `OPEN_CDSP_NN_SWIGLU (2)`, `OPEN_CDSP_NN_ADD (3)`, `OPEN_CDSP_NN_DEQUANT_Q4I8 (4)`, HVX `qf32` FlashDecoding `OPEN_CDSP_NN_GQA_ATTN (5)` over `MAP_USER` KV-cache, and `OPEN_CDSP_NN_QUANT_Q4I8 (6)` (`tools/test_nn_ops.c`).
- **Single-Doorbell Heterogeneous Graph (`OPEN_CDSP_IOC_NN_GRAPH`, `CMD_NN_GRAPH = 37`):**
  - Chains up to `OPEN_CDSP_GRAPH_MAX_NODES` (64) mixed `OPEN_CDSP_GRAPH_NODE_NN` + `OPEN_CDSP_GRAPH_NODE_Q4I8` nodes in a single ioctl (`tools/test_npu_layer.c` executes a full 28-node Qwen3-4B transformer layer 100% on NPU per ioctl).
- **Single synchronous matmul:**
```c
struct open_cdsp_matmul req = {
    .format        = OPEN_CDSP_INT8,
    .m             = M,
    .k             = K,
    .n             = N,
    .weight_handle = map.handle, // or 0 if weights are inside arena
    .weight_offset = w_off,      // 128-byte aligned
    .x_offset      = x_off,      // byte offset inside 16 MB arena (128B aligned)
    .y_offset      = y_off,      // byte offset inside 16 MB arena (128B aligned, non-overlapping with X)
    .flags         = 0,
};
int rc = ioctl(fd, OPEN_CDSP_IOC_MATMUL, &req);
// req.cycles contains Hexagon pcycles spent on the op.
```

**Batched queue (up to 32 ops in 1 doorbell — eliminates host round-trip latency):**
```c
struct open_cdsp_queue q = { .count = num_ops };
// Fill q.jobs[0 .. num_ops-1]
ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q);
```

**Async execution (overlap CPU / GPU / Vulkan work with NPU):**
- Single op: `OPEN_CDSP_IOC_MATMUL_START` → do CPU/GPU work → `OPEN_CDSP_IOC_MATMUL_WAIT`
- Batched queue: `OPEN_CDSP_IOC_SUBMIT_START` → do CPU/GPU work → `OPEN_CDSP_IOC_SUBMIT_WAIT`

---

## 4. Supported Compute Formats & Exact Memory Layouts

All ops compute $Y[N, M] = X[N, K] \cdot W[M, K]^T$ (row-major `W[M, K]`, `X[N, K]`, `Y[N, M]` unless tiled as noted).

| Format Constant | FW Op | Precision | Constraints | Best Use Case |
| :--- | :---: | :--- | :--- | :--- |
| `OPEN_CDSP_INT8` (`5`) | 30 | `i8 × i8 → i32` (HVX) | `K % 128 == 0`, `N <= 32`, `M >= 16` | **Vision / SR / CNN (`im2col` Conv2D, 1×1 conv, MLP)** |
| `OPEN_CDSP_HMX_U8S8` (`6`) | 32 | `u8 × s8 → i32` (HMX) | `M % 32 == 0`, `K % 32 == 0`, `N == 1` | Exact INT8 HMX vector-matrix multiply |
| `OPEN_CDSP_HMX_Q4_INT8` (`7`) | 33 | `Q4 × i8/u8 → i32` (HVX `N=1,2` / HMX `N=3..64`) | `M % 32 == 0`, `K % 128 == 0` (`K % 32 == 0` for `GROUP16`/`Q6_U8`), `N <= 64` | **LLM / dLLM decode (`N=1,2`) and prefill/block-diffusion (`N=3..64`)** |
| `OPEN_CDSP_Q4_HMX` (`3`) | 27 | `Q4 × fp16 → fp16` (HMX) | `M % 32 == 0`, `K % 32 == 0`, `N == 1` or `N % 32 == 0` | Legacy FP16 HMX prefill |
| `OPEN_CDSP_Q4_VECTOR` (`0`) | 21 | `Q4 × i8 → f32` (HVX) | `N == 1`, `K % 1024 == 0` (or `256`/`512`) | Legacy Q4_0 / Q4_K / IQ3_S / Q2_K / Q3_K |
| `OPEN_CDSP_Q8_VECTOR` (`1`) | 24 | `Q8 × i8 → f32` (HVX) | `N == 1` | Q8_0 / Q5_0 / Q5_K |

### Key Layout Details

#### A. `OPEN_CDSP_INT8` (`op = 30`, HVX `vrmpy(i8, i8) -> i32`)
Simplest format for general ML / CNN integration:
- **`W`**: `M × K` bytes, signed `int8_t`, row-major (`M` rows of `K` bytes, `K % 128 == 0`).
- **`X`**: `N × K` bytes, signed `int8_t`, row-major (`N <= 32` rows of `K` bytes).
- **`Y`**: `N × M` `int32_t` (`N * M * 4` bytes), exact unscaled dot products. Apply per-channel/per-tensor float scale + bias + activation on CPU or in a fused kernel.

#### B. `OPEN_CDSP_HMX_Q4_INT8` (`op = 33`, Primary LLM / dLLM Engine)
- **Weight tile (`q4i8`, default `G=32`):** `(M / 32) × (K / 128)` tiles, each **`2176` bytes**:
  - `128` bytes: `mb[32][4]` (4-bit high/low sub-block scale bytes for 4 k-groups of 32 rows)
  - `2048` bytes: 16 × 128-byte HVX vectors of packed unsigned 4-bit nibbles (`u4 = q + 8`) interleaved for `vrmpy`.
- **`N == 1` (`mode` bit 9 = 0, bit 11 = 0):** 4-thread HVX `u4 × s8` dual-`vrmpy` kernel (`x` = `K * 4` bytes replicated or scalar-loaded per `llama/open_cdsp_ggml.c`).
- **`N == 2` (`mode` bit 9 = 1):** 4-thread HVX 2-token kernel (reads weights once for 2 tokens; used by MTP-1 speculative decoding).
- **`N == 3..64` (`mode` bit 11 = 1, `mode[17:12] = N - 1`):** Exact 2-pass **INT8 HMX** (`(HMX(X_u8, q*(mb>>4)) << 4) + HMX(X_u8, q*(mb&15))`).
  - `X` in arena: `(K / 32) × 2048` bytes — 64-token `u8` HMX activation tiles (`16` groups of `4` tokens × `32` k-elements interleaved as `blk[e*4 + sub]`). See `pack_act_hmx_u8()` in `llama/open_cdsp_ggml.c` for the ARMv8 NEON `vst4_u8` reference implementation.
  - `Y` in arena: `N × M` `int32_t`.
  - **Performance note:** `INT8 HMX` runs a full 64-token HMX tile regardless of `N`, so it is fastest when `N` is close to `32–64` (e.g. prompt prefill, block diffusion `B=64`, or batched vision patches). For `N <= 2`, use `N=1`/`N=2` HVX.

---

## 5. Vision, Super-Resolution & Frame Generation Kernels

### Option 1: Built-in Dedicated Opcodes (`OPEN_CDSP_IOC_NPUSR` & `OPEN_CDSP_IOC_NPUMF`)
Both DSP kernels (`npusr_core.inc` + `hmx_ops.S` + `npusr_mf.h`) are compiled directly into the bare-metal `open-cdsp` firmware (`npusr_bare/`, `.npusr` 128 KB @ `0x8b93_0000`, `.npusr_data` 64 KB @ `0x8b95_0000`, `OPEN_CDSP_FEATURE_NPUSR = 1 << 13`) and accept **zero-copy `OPEN_CDSP_IOC_MAP_DMABUF` or `OPEN_CDSP_IOC_MAP_USER` handles**:

- **`OPEN_CDSP_IOC_NPUSR` (`CMD_NPUSR_CONV`, op 34):** x2 Super-Resolution HMX wavefront conv stack (`struct open_cdsp_npusr_req`).
- **`OPEN_CDSP_IOC_NPUMF` (`CMD_NPUMF_V21`, op 35):** Optical Flow / Frame Generation (`MFNetV21` / `MFNetV3`, 8-stage Siamese + 3-level HVX SAD CV + warp, `struct open_cdsp_npumf_req`, requires an 8 MB `scratch_handle` for persistent previous-frame feature cache).
- See `tools/test_npusr.c` for a complete working reference client covering `MAP_USER`/`MAP_DMABUF`, `OPEN_CDSP_IOC_NPUSR`, and `OPEN_CDSP_IOC_NPUMF`.

### Option 2: Zero-Firmware-Change Integration via `OPEN_CDSP_INT8` + `OPEN_CDSP_IOC_SUBMIT`
If a neural network (SR / optical-flow / framegen) can express its heavy layers as `int8` GEMMs (`im2col` Conv2D or 1×1 pointwise convolutions, `K % 128 == 0`):
- Pack all layers of a tile/frame into one `OPEN_CDSP_IOC_SUBMIT_START` queue (up to 32 ops, 1 doorbell) and overlap with Vulkan / GPU frame presentation using `OPEN_CDSP_IOC_SUBMIT_WAIT`.
- Keep weights pinned once via `OPEN_CDSP_IOC_MAP_USER` (zero re-copy per frame).

### Option 3: Adding Dedicated Vision / SR / Framegen Kernels to `open-cdsp` Firmware
For maximum throughput (fused Conv2D 3×3 INT8 + ReLU/SiLU + residual add + PixelShuffle / bilinear warp directly in 8 MB VTCM, avoiding DDR round-trips between layers):

1. **VTCM Memory Map (`8 MB`, `0x3100_0000 .. 0x3180_0000`):**
   - `0x3100_0000 .. 0x3102_0000` (128 KB): scratch / HMX bias & output staging (`out_hi = 0x3100_8000`, `out_lo = 0x3100_A000`).
   - `0x3102_0000 .. 0x3180_0000` (~7.875 MB): free for ping-pong DMA tiles, feature-map caches, and weights during a kernel call.
   - An entire 720p/1080p spatial tile (e.g. `128×128×32` INT8 = `512 KB`) fits inside VTCM across multiple consecutive conv layers — keep intermediate feature maps strictly in VTCM and only DMA final RGB/YUV output back to the shared arena or a `MAP_USER` buffer!

2. **Firmware Hot-Code Section (`.kernels`):**
   - `32 KB` JTLB-pinned (`0x8b90_8000 .. 0x8b91_0000`, slot 11 in `src/mmu.rs`, `linker.ld`).
   - Tag hot inner loops with `#[inline(never)] #[unsafe(link_section = ".kernels")]`. Put setup/dispatch logic in normal `.text` to keep `.kernels` compact.

3. **Multi-Thread Dispatch (`T0..T3`) & User DMA:**
   - `T0` receives mailbox commands in `src/main.rs::exec_cmd()`.
   - To run parallel HVX across all 4 hardware threads, populate `WorkDesc` at `WORK_DESC_ADDR` (`0x8b91_0200`), set `wd.op`, `wd.done.store(0, Release)`, `wd.epoch.fetch_add(1, Release)`, execute slice `htid = 0` on `T0`, and spin until `wd.done.load(Acquire) == 3`.
   - For DMA bandwidth (`~60 GB/s`), issue independent per-thread `dma_issue()` / `dma_wait()` chains from all 4 hardware threads (a single thread caps at `~15 GB/s` / `7.8 GB/s` per chain).
   - For HMX (`32×32` INT8 MACs), follow the verified instruction sequence in `src/compute.rs::hmx_q4_int8_prefill`:
     - Clear accumulator: `.word 0xa6e0c011`
     - Accumulate `u8 × s8` tile (`x_vtcm` 2048 B, `w_vtcm` 1024 B): `.word 0x920041e0`, `.word 0x9202e3e0`
     - Drain 4 output planes: `.word 0x9202c3fe`, `.word 0xa6e3d710`, `.word 0xa6e0c118`

4. **Adding a New Opcode End-to-End (4 Files):**
   - `src/main.rs`: assign `const CMD_<NAME>: u32 = 34;` and route in `exec_cmd()`.
   - `src/compute.rs`: implement kernel + add opcode to `submit()` whitelist if batchable.
   - `driver/open_cdsp_uapi.h`: add format/ioctl constant.
   - `driver/open_cdsp.c`: validate bounds in `cdsp_prepare()` (or add dedicated ioctl) and call `begin_job()`.

### FSR 4.1.2 Lite INT8 Network (`OPEN_CDSP_IOC_FSR`, op 40)
The INT8 network passes (AMD SPIR-V 0002/0005/0007) are implemented directly in the bare-metal firmware on all 4 hardware threads (`npusr_bare/fsr_lite.c`), bit-exact with the AMD GPU reference (`mismatches=0`):

- **UAPI:** `OPEN_CDSP_FEATURE_FSR_LITE = 1 << 25`, `struct open_cdsp_fsr_req`, `OPEN_CDSP_IOC_FSR` (21).
  - `input_handle`: packed INT8 network input `x0` — auto-detects `960×540×16` (`8,294,400 B`) or `1280×720×16` (`14,745,600 B`).
  - `weights_handle`: `71,680 B` packed weights (`fsr_lite_weights_layout.h`).
  - `output_handle`: network output `final` (`8,294,400 B` for 540p or `14,745,600 B` for 720p).
  - `scratch_handle`: `48 MB` workspace handle.
- **4-thread execution:** row bands run in parallel (`960×540`: `Y edges = {0,68,135,202,270}`, `G=15`; `1280×720`: `Y edges = {0,90,180,270,360}`, `G=20`). HMX sections are serialized by a spinlock in a separate cache line (`0x8b9102c0`) using `__atomic_exchange_n` + `syncht`.
- **VTCM:** weights at `0x31000000` (70 KB); four `1.25 MB` per-thread slots starting at `0x31040000` (ending at `0x31540000`), leaving resident MFNet weights untouched at `0x31619000+` (`npusr_fsr_preserve_mf_vtcm()`).
- **2× postpass scaling:** the GPU K1/K2 postpass shaders produce 2× output (`960×540 → 1920×1080` or `1280×720 → 2560×1440` with patched SPIR-V stride/width constants).

---

## 6. Build, Deploy & Operations Reference

### Firmware Build (Requires Hexagon LLVM Toolchain in `PATH` or `HEXAGON_TOOLS_BIN`)
```bash
export PATH="/path/to/HEXAGON_Tools/bin:$PATH"
RUSTC_BOOTSTRAP=1 cargo build --release -Z build-std=core
# Output: target/hexagon-unknown-none-elf/release/open-cdsp
```

### Deploy Firmware & Kernel Module to Target X1E Linux Device
> **Note:** Install firmware to `/lib/firmware/qcom/x1e80100/open-cdsp.mbn` (and `/lib/firmware/updates/qcom/x1e80100/open-cdsp.mbn` if your distro checks `updates/` first) and build `open_cdsp.ko` against the target kernel headers.

```bash
# 1. Copy firmware + driver source
scp target/hexagon-unknown-none-elf/release/open-cdsp \
    root@<target-host>:/lib/firmware/qcom/x1e80100/open-cdsp.mbn
scp driver/open_cdsp.c driver/open_cdsp_uapi.h driver/Makefile \
    root@<target-host>:/root/open-cdsp-drv/

# 2. Build kmod and start open-cdsp on target
ssh root@<target-host> '
  make -C /root/open-cdsp-drv -j8
  install -D -m 644 /root/open-cdsp-drv/open_cdsp.ko /lib/modules/$(uname -r)/extra/open_cdsp.ko
  rmmod open_cdsp 2>/dev/null || true
  open-cdsp-ctl start
  open-cdsp-bus 1066
'
```

### Telemetry & Monitoring
- **Sysfs counter file:** `/sys/class/misc/open-cdsp/stats`
  ```text
  busy_ns=350939830 bytes=474873024 jobs=42 cycles=456203892 freq_mhz=441 hmx=1 clients=0 mem_mb=0
  ```
- **Low-power idle:** When the last compute client closes (`clients == 0`), the driver automatically drops the NSP power rail off `TURBO_L1`, slews Q6 PLL down to `441.6 MHz` (`L=0x17`), and all 4 Hexagon threads enter hardware `pause(#255)`.
- **Live TUI / CLI monitor:**
  ```bash
  open-cdsp-top          # live TUI (utilization %, GB/s, jobs/s, Q6 MHz, NSP temps)
  open-cdsp-top --once   # single snapshot
  open-cdsp-top --json   # machine-readable JSON for scripts/overlays
  ```

### Restoring Stock CDSP (Optional)
```bash
ssh root@<target-host> "open-cdsp-bus 980 && open-cdsp-ctl stop"
```

### HVX layer compositing

Open the device with `oc_open` to request bandwidth before submitting a frame.
Map separate premultiplied ARGB8888 source and destination buffers on that
descriptor with MAP_USER or MAP_DMABUF. Pass up to 64 layers to `oc_composite`
in back-to-front order. Coordinates and strides use pixels, source offsets use
bytes. Use mode 256 for replacement and 1–255 for SRC_OVER with global opacity.
Omit invisible layers. Rectangles must fit the destination without clipping.

Sync CPU writes with SYNC_FOR_DEVICE before submission and use SYNC_FOR_CPU
before reading the result. One blocking graph ioctl runs the layers on four
HVX threads and flushes the output at graph completion. The benchmark measures
synthetic composition without presentation or Wayland integration.

```sh
cc -O3 -Idriver -Iapi tools/test_npu_composite.c api/ocdsp.c -o /tmp/render-check
/tmp/render-check
```

### 2D HVX Drawing Operations

The NN graph accepts two additional premultiplied BGRA drawing operations.
Both use destination width and height in n and count, pixel strides in aux0
and aux1, and opacity 1–255 or replacement mode 256 in aux2. Use separate
source and destination buffers. Each dimension is bounded to 16384 pixels.

* OPEN_CDSP_NN_BLIT takes source width and height as integer bit patterns in
  fparam0 and fparam1. A single input pixel fills the destination. Other sizes
  use nearest-neighbor sampling.
* OPEN_CDSP_NN_PAINT takes eight u32 words in the source buffer, with stride 8.
  Kinds 1, 2 and 3 select a rounded rectangle, a shadow and a vertical gradient.
  The next four words supply two premultiplied colors, radius and border width
  or blur. Words 5 and 6 encode the full shape dimensions and the visible
  subrectangle origin, packing X in the low half and Y in the high half.
  Word 7 is reserved. The command draws with source-over blending.

Clients using these operations require the corresponding firmware and kernel module.
An older module can reject these graphs with EINVAL.
