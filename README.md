# open-cdsp

**Open-source bare-metal Hexagon V73 CDSP firmware, Linux kernel driver (`/dev/open-cdsp`), and compute runtime for Qualcomm Snapdragon X Elite (`x1e80100`).**

`open-cdsp` replaces the proprietary CDSP firmware (`qccdsp8380.mbn`) and FastRPC/QNN stack on Linux EL2-booted Snapdragon X Elite laptops with a clean-room `#![no_std]` Rust + Hexagon V73 assembly stack giving direct access to **HVX** (4× 128-byte vector contexts), **HMX** (32×32 matrix engine), **8 MB VTCM**, **per-thread User DMA**, and **zero-copy SMMU / `dma-buf` memory sharing**.

---

## Highlights & Verified Performance (Snapdragon X Elite `x1e80100`, Linux 7.4)

| Workload | Precision / Engine | Measured Result |
| :--- | :--- | :--- |
| **User DMA Peak Bandwidth** | 4 parallel per-thread DMA chains (`1066 MHz` bus) | **`59.8 GB/s`** |
| **LLM Prefill (`Qwen3-4B Q4_0`)** | Exact 2-pass `INT8 HMX` (`N=64`) + overlapped HVX unpack | **`181.6 t/s`** (`pp256`), `159.7 t/s` (`pp64`) |
| **LLM Decode (`Qwen3-4B Q4_0`)** | 4-thread HVX dual-`vrmpy` (`N=1` / `N=2`) | **`25–32.5 t/s`** (`38–50 GB/s` e2e) |
| **MoE Decode (`Qwen4-35B-A3B` + MTP-1)** | Batched `N=2` HVX + async CPU overlap (`OPEN_CDSP_IOC_SUBMIT`) | **`33.1 t/s`** (97.7% MTP accept) |
| **x2 Super-Resolution (`720p → 1440p`)** | `OPEN_CDSP_IOC_NPUSR` (HMX wavefront + 2D User DMA) | **`4.47 ms/frame` host** (`4.28 ms` DSP, bit-for-bit exact) |
| **Optical Flow / Framegen (`MFNetV21`)** | `OPEN_CDSP_IOC_NPUMF` (8-stage HMX + 4T HVX SAD CV) | **`10.57 ms/frame` host** (`10.37 ms` DSP, `0.213 px` error) |
| **Idle Power Management** | Automatic Q6 PLL drop (`441.6 MHz`) + NSP rail release + `pause(#255)` | **`clients=0` → `441 MHz` idle** |

---

## Architecture

- **`src/`** — Bare-metal `#![no_std]` Rust firmware for Hexagon V73 (`T0..T3` hardware threads, JTLB inline 36-bit SMMU window mapping, HVX `Q4`/`Q6_K`/`Q8`/`INT8` kernels, `INT8 HMX` `N=64` prefill, and `CMD_NPUSR_CONV` / `CMD_NPUMF_V21` vision/SR/framegen engines).
- **`driver/`** — Clean-room Linux kernel module (`open_cdsp.c`, `open_cdsp_uapi.h`, GPL-2.0) exposing `/dev/open-cdsp`:
  - `OPEN_CDSP_IOC_MAP_USER` & **`OPEN_CDSP_IOC_MAP_DMABUF`** (zero-copy Vulkan/GPU ↔ NPU `dma-buf` import into CDSP SMMU context banks, up to 24+ GB).
  - `OPEN_CDSP_IOC_MATMUL` / `OPEN_CDSP_IOC_SUBMIT` (up to 32 ops per doorbell) + async `_START` / `_WAIT`.
  - `OPEN_CDSP_IOC_NPUSR` & `OPEN_CDSP_IOC_NPUMF` (dedicated SR & optical-flow/framegen ioctls).
  - `/sys/class/misc/open-cdsp/stats` sysfs telemetry (`busy_ns`, `bytes`, `jobs`, `cycles`, `freq_mhz`, `hmx`, `clients`, `mem_mb`).
- **`llama/`** — Drop-in `ggml` backend hook (`open_cdsp_ggml.c`) for `llama.cpp` / `ik_llama.cpp` / `buun-llama-cpp`.
- **`tools/`** — `open-cdsp-ctl` (firmware/driver lifecycle), `open-cdsp-bus` (AXIM bus level switch), `open-cdsp-top` (live NPU monitor TUI/JSON), and verification suites (`test_npusr.c`, `check-*.c`).
- **`DOCS.md`** — Full integration and kernel authoring guide (UAPI lifecycle, exact memory layouts, VTCM/TLB maps, and custom kernel instructions).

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
