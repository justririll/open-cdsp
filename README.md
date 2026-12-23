# open-cdsp

**Open-source bare-metal Hexagon V73 CDSP firmware, Linux kernel driver (`/dev/open-cdsp`), and compute runtime for Qualcomm Snapdragon X Elite (`x1e80100`).**

`open-cdsp` replaces the proprietary CDSP firmware (`qccdsp8380.mbn`) and FastRPC/QNN stack on Linux EL2-booted Snapdragon X Elite devices with a clean-room `#![no_std]` Rust + Hexagon V73 assembly stack giving direct access to **HVX** (4× 128-byte vector contexts), **HMX** (32×32 matrix engine), **8 MB VTCM**, **per-thread User DMA**, and **zero-copy SMMU / `dma-buf` memory sharing**.

---

## Capabilities

- **LLM & MoE Inference (`ABI 28`):**
  - 4-thread HVX quantized GEMV/GEMM (`Q4_0`, `Q4_K`, `Q6_K`, `Q3_K`, `Q8`, `INT8`), native FP16 HMX & exact 2-pass `INT8 HMX` prefill, batched `OPEN_CDSP_IOC_SUBMIT` / async `_START`+`_WAIT`, and on-NPU NN graph ops (`OPEN_CDSP_IOC_NN_GRAPH`).
  - **Full on-NPU `Qwen4-35B-A3B` (`Q4_0` MoE + `Q4_K`/`Q6_K` dense) decode** with zero CPU `MUL_MAT`: single-ioctl MoE layer execution (`OPEN_CDSP_MOE_CACHE`), `HC_SUPER` fused RMSNorm + HyperConnection + MultiAdd (`OPEN_CDSP_HC_SUPER=1`), `MAP_HUGETLB` 2 MiB hugepage SMMU mapping (`OPEN_CDSP_MOE_HUGETLB=1`, −17% MoE cycles), cacheable WB arena (`OPEN_CDSP_WB_ARENA=1` / `OPEN_CDSP_MMAP_ARENA_WB_OFF`), and smart NPU-only worker sleep (`OPEN_CDSP_SLEEP_BARRIER=1`, `OPEN_CDSP_BARRIER_SPIN`).
  - **Full `N=1..4` speculative / MTP NPU offload:** zero-spill dual-token HVX kernels (`moe_down4_multi_n2`, `moe_q6k_53_multi_n2`, `moe_q40_n2`, `moe_router_half_n2`) with shared weight streaming and MoE expert deduplication (`avg_unique ≈ 12.3/16` at `N=2`), bit-exact greedy parity (`OPEN_CDSP_N2_VERIFY=1` `rel_l2=0`, `max_abs=0`).
  - **Native FP16 HMX Prefill (`OPEN_CDSP_PREFILL_HMX=1`, `OPEN_CDSP_PREFILL_HMX_DENSE=1`):** 4-thread parallel HVX unpack of resident `Q4_K`/`Q6_K`/`Q4_0` weights directly into FP16 32×32 HMX tiles in VTCM (single drain per full `K`, zero extra weight copies in RAM, zero SSD thrashing) + full-batch `N<=512` global-dedup MoE (`211 tok/s` pure DSP on `pp512`).
- **Real-Time Vision / Super-Resolution / Frame Generation:**
  - `OPEN_CDSP_IOC_NPUSR` — 2× Super-Resolution (HMX wavefront + 2D User DMA).
  - `OPEN_CDSP_IOC_NPUMF` — Optical Flow / Frame Generation (8-stage HMX + 4-thread HVX SAD cost volumes, MFNetV2.1 / MFNetV3).
  - `OPEN_CDSP_IOC_FSR` — FSR 4.1.2 Lite INT8 network (`960×540` and `1280×720` inputs, VTCM-fused 4-thread execution preserving resident MFNet weights).
- **2D HVX Compositing & Rendering:** premultiplied ARGB8888 layer compositing (`oc_composite`) and 2D drawing ops (`OPEN_CDSP_NN_BLIT`, `OPEN_CDSP_NN_PAINT`).
- **Zero-Copy Memory, Power Management & Diagnostics:** Vulkan/GPU ↔ NPU `dma-buf` import (`OPEN_CDSP_IOC_MAP_DMABUF`), cacheable WB or WC arena `mmap` with alias protection, multi-client session serialization, mailbox fault diagnostics / offline quarantine recovery, and automatic low-power idle (`clients=0` drops NSP rail, slews Q6 PLL to `441.6 MHz`, and parks all 4 threads in `pause(#255)`).

---

## LLM Performance (`Qwen4-35B-A3B Q4_0` on Snapdragon X Elite `x1e80100`)

Measured on ASUS Vivobook S15 (`x1e80100`, `1401.6 MHz` Q6 / `980 MHz` stock bus, `ik_llama.cpp` `-t 4 -tb 8`, `0` CPU `MUL_MAT`, `OPEN_CDSP_WB_ARENA=1`, `OPEN_CDSP_MOE_HUGETLB=1`, `OPEN_CDSP_HC_SUPER=1`):

| Mode | Throughput | Latency | Host CPU | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Decode `N=1` (`SPIN=65536`) | **`17.98 tok/s`** | `55.6 ms/tok` | `342%` (`187%` `tg64`) | Steady-state |
| Decode `N=1` ultra-low-CPU (`SPIN=512`) | **`17.14 tok/s`** | `58.4 ms/tok` | **`123%`** (`101%` `tg64`) | ~1 CPU core active |
| Decode `N=2` MTP-1 (`SPIN=65536`) | **`20.76 tok/s`** | `48.2 ms/tok` | `62.6 CPU·s` / 384 tok | `accept=96.4%`, bit-exact greedy |
| Decode `N=2` MTP-1 ultra-low-CPU (`SPIN=512`) | **`19.96 tok/s`** | `50.1 ms/tok` | **`27.4 CPU·s`** / 384 tok | ~1.4 CPU cores active |
| Prefill `pp64` (`FP16 HMX`) | **`44.88 tok/s`** | `1.43 s` | `~2.5` cores | 0 SSD reads (was `9.9 s`) |
| Prefill `pp256` (`FP16 HMX`) | **`74.73 tok/s`** | `3.43 s` | `~2.8` cores | 0 SSD reads (was `12.7 s`) |
| Prefill `pp512` (`FP16 HMX`) | **`80.70 tok/s`** | `6.34 s` | `175%` (`-t 4`) / `288%` (`-tb 8`) | **`211 tok/s` pure DSP** (`2.42 s`), `rd=40 KB` |
| Prefill `pp1024` (`FP16 HMX`) | **`81.97 tok/s`** | `12.49 s` | `178%` (`-t 4`) / `296%` (`-tb 8`) | `rd=0.8 MB`, 0 SSD thrashing |

---

## Architecture

- **`src/`** — Bare-metal `#![no_std]` Rust firmware for Hexagon V73 (`T0..T3` hardware threads, JTLB inline 36-bit SMMU window mapping, `.npusr` 256 KB / `.npusr_data` 128 KB / `.fsr` 64 KB, HVX/HMX compute kernels, and vision/SR/framegen bridges).
- **`npusr_bare/`** — Freestanding Hexagon C/HVX/HMX kernels (`fsr_lite.c`, `npusr_mf.h`, `npusr_core.inc`, `nn_ops.c`, `moe.h`, `hmx_prefill.h`, `hmx_moe.h`, `hmx_ops.S`).
- **`driver/`** — Clean-room Linux kernel module (`open_cdsp.c`, `open_cdsp_uapi.h`, GPL-2.0) exposing `/dev/open-cdsp` and `/sys/class/misc/open-cdsp/stats`.
- **`api/`** — Lightweight C client library (`ocdsp.h`, `ocdsp.c`).
- **`llama/`** — Drop-in `ggml` backend hooks (`open_cdsp_ggml.c`, `open_cdsp_moe.h`, `open_cdsp_wide.h`, `ik-llama-q40-stream.patch`) for `llama.cpp` / `ik_llama.cpp`.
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
