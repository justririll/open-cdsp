# open-cdsp

**Open-source bare-metal Hexagon V73 CDSP firmware, Linux kernel driver (`/dev/open-cdsp`), and compute runtime for Qualcomm Snapdragon X Elite (`x1e80100`).**

`open-cdsp` replaces the proprietary CDSP firmware (`qccdsp8380.mbn`) and FastRPC/QNN stack on Linux EL2-booted Snapdragon X Elite devices with a clean-room `#![no_std]` Rust + Hexagon V73 assembly stack giving direct access to **HVX** (4× 128-byte vector contexts), **HMX** (32×32 matrix engine), **8 MB VTCM**, **per-thread User DMA**, and **zero-copy SMMU / `dma-buf` memory sharing**.

---

## Capabilities

- **LLM & MoE Inference:** 4-thread HVX quantized GEMV/GEMM (`Q4_0`, `Q4_K`, `Q6_K`, `Q3_K`, `Q8`, `INT8`), exact 2-pass `INT8 HMX` prefill, batched `OPEN_CDSP_IOC_SUBMIT` / async `_START`+`_WAIT`, and on-NPU NN graph ops (`OPEN_CDSP_IOC_NN_GRAPH`).
- **Real-Time Vision / Super-Resolution / Frame Generation:**
  - `OPEN_CDSP_IOC_NPUSR` — 2× Super-Resolution (HMX wavefront + 2D User DMA).
  - `OPEN_CDSP_IOC_NPUMF` — Optical Flow / Frame Generation (8-stage HMX + 4-thread HVX SAD cost volumes, MFNetV2.1 / MFNetV3).
  - `OPEN_CDSP_IOC_FSR` — FSR 4.1.2 Lite INT8 network (`960×540` and `1280×720` inputs, VTCM-fused 4-thread execution preserving resident MFNet weights).
- **2D HVX Compositing & Rendering:** premultiplied ARGB8888 layer compositing (`oc_composite`) and 2D drawing ops (`OPEN_CDSP_NN_BLIT`, `OPEN_CDSP_NN_PAINT`).
- **Zero-Copy Memory & Power Management:** Vulkan/GPU ↔ NPU `dma-buf` import (`OPEN_CDSP_IOC_MAP_DMABUF`), multi-client session serialization, and automatic low-power idle (`clients=0` drops NSP rail, slews Q6 PLL to `441.6 MHz`, and parks all 4 threads in `pause(#255)`).

---

## Architecture

- **`src/`** — Bare-metal `#![no_std]` Rust firmware for Hexagon V73 (`T0..T3` hardware threads, JTLB inline 36-bit SMMU window mapping, HVX/HMX compute kernels, and vision/SR/framegen bridges).
- **`npusr_bare/`** — Freestanding Hexagon C/HVX/HMX kernels (`fsr_lite.c`, `npusr_mf.h`, `npusr_core.inc`, `nn_ops.c`, `moe.h`, `hmx_ops.S`).
- **`driver/`** — Clean-room Linux kernel module (`open_cdsp.c`, `open_cdsp_uapi.h`, GPL-2.0) exposing `/dev/open-cdsp` and `/sys/class/misc/open-cdsp/stats`.
- **`api/`** — Lightweight C client library (`ocdsp.h`, `ocdsp.c`).
- **`llama/`** — Drop-in `ggml` backend hook (`open_cdsp_ggml.c`) for `llama.cpp` / `ik_llama.cpp`.
- **`tools/`** — `open-cdsp-ctl` (firmware/driver lifecycle), `open-cdsp-bus` (AXIM bus level switch), `open-cdsp-top` (live NPU monitor TUI/JSON), and verification utilities.
- **`DOCS.md`** — Integration and kernel authoring guide (UAPI lifecycle, memory layouts, VTCM/TLB maps, and custom kernel instructions).

---

## Building

### 1. Firmware (x86_64 host with Rust nightly + Hexagon LLVM toolchain)
```bash
export PATH="/path/to/HEXAGON_Tools/bin:$PATH"
RUSTC_BOOTSTRAP=1 cargo build --release -Z build-std=core
# Output: target/hexagon-unknown-none-elf/release/open-cdsp
```

### 2. Linux Kernel Module (on target Snapdragon X Elite Linux machine)
```bash
make -C driver -j8
sudo install -D -m 644 driver/open_cdsp.ko /lib/modules/$(uname -r)/extra/open_cdsp.ko
sudo install -D -m 644 target/hexagon-unknown-none-elf/release/open-cdsp /lib/firmware/qcom/x1e80100/open-cdsp.mbn
```

### 3. Running & Monitoring
```bash
sudo install -m 755 tools/open-cdsp-ctl tools/open-cdsp-bus tools/open-cdsp-top /usr/local/bin/
sudo open-cdsp-ctl start
open-cdsp-top
```

See [DOCS.md](DOCS.md) and [driver/README.md](driver/README.md) for full API documentation and integration examples.

---

## Hardware Safety Notice

- Requires **EL2 Linux boot** on Snapdragon X Elite (`x1e80100`) so Linux owns CDSP `remoteproc1` and SMMU context banks.
- Only touches `remoteproc1` (CDSP); **never touch `remoteproc0` (ADSP)**.
- Wait at least **20 seconds** between CDSP firmware restarts (`open-cdsp-ctl` enforces this automatically).
- `open-cdsp-bus 1066` is experimental (above stock `980 MHz` level 7); pass `OPEN_CDSP_BUS_MHZ=980` to stay strictly at stock bus clocks.

---

## License

GPL-2.0-only (see [LICENSE](LICENSE)).
