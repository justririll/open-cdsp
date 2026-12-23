use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=linker.ld");
    println!("cargo:rerun-if-changed=npusr_bare/npusr_bare.c");
    println!("cargo:rerun-if-changed=npusr_bare/npusr_core.inc");
    println!("cargo:rerun-if-changed=npusr_bare/npusr_mf.h");
    println!("cargo:rerun-if-changed=npusr_bare/hmx_ops.S");
    println!("cargo:rerun-if-changed=npusr_bare/nn_ops.c");
    println!("cargo:rerun-if-changed=npusr_bare/moe.h");
    println!("cargo:rerun-if-changed=npusr_bare/hmx_prefill.h");
    println!("cargo:rerun-if-changed=npusr_bare/hmx_moe.h");
    println!("cargo:rerun-if-changed=npusr_bare/fsr_lite.c");
    println!("cargo:rerun-if-changed=npusr_bare/fsr_lite_weights_layout.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (clang, ar) = match env::var("HEXAGON_TOOLS_BIN") {
        Ok(dir) if !dir.is_empty() => (format!("{dir}/hexagon-clang"), format!("{dir}/hexagon-ar")),
        _ => ("hexagon-clang".to_string(), "hexagon-ar".to_string()),
    };

    let bare_o = out_dir.join("npusr_bare.o");
    let hmx_o = out_dir.join("hmx_ops.o");
    let nn_o = out_dir.join("nn_ops.o");
    let fsr_o = out_dir.join("fsr_lite.o");
    let lib_a = out_dir.join("libnpusr_bare.a");

    let status = Command::new(&clang)
        .args([
            "-mv73", "-mhvx", "-mhvx-length=128B", "-mhmx",
            "-O3", "-G0", "-ffreestanding", "-fno-builtin",
            "-DHMX_FAST", "-DHMX_NO_BIASSETS", "-DHMX_WDEEP",
            "-DWD_INTERLEAVE", "-DHMX_DMA_IN", "-DHMX_LAG",
            "-Inpusr_bare",
            "-c", "npusr_bare/npusr_bare.c",
            "-o", bare_o.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke hexagon-clang for npusr_bare.c");
    assert!(status.success(), "npusr_bare.c compilation failed");

    let status = Command::new(&clang)
        .args([
            "-mv73", "-mhvx", "-mhvx-length=128B", "-mhmx",
            "-c", "npusr_bare/hmx_ops.S",
            "-o", hmx_o.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke hexagon-clang for hmx_ops.S");
    assert!(status.success(), "hmx_ops.S compilation failed");

    let status = Command::new(&clang)
        .args(env::var_os("CARGO_FEATURE_MOE_TRACE").map(|_| "-DOCDSP_MOE_TRACE"))
        .args([
            "-mv73", "-mhvx", "-mhvx-length=128B", "-mhmx", "-mhvx-ieee-fp",
            "-O3", "-G0", "-ffreestanding", "-fno-builtin",
            "-c", "npusr_bare/nn_ops.c",
            "-o", nn_o.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke hexagon-clang for nn_ops.c");
    assert!(status.success(), "nn_ops.c compilation failed");

    let status = Command::new(&clang)
        .args([
            "-mv73", "-mhvx", "-mhvx-length=128B", "-mhmx",
            "-O3", "-G0", "-ffreestanding", "-fno-builtin",
            "-Inpusr_bare",
            "-c", "npusr_bare/fsr_lite.c",
            "-o", fsr_o.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke hexagon-clang for fsr_lite.c");
    assert!(status.success(), "fsr_lite.c compilation failed");

    let status = Command::new(&ar)
        .args(["rcs", lib_a.to_str().unwrap(), bare_o.to_str().unwrap(), hmx_o.to_str().unwrap(), nn_o.to_str().unwrap(), fsr_o.to_str().unwrap()])
        .status()
        .expect("failed to invoke hexagon-llvm-ar");
    assert!(status.success(), "hexagon-llvm-ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=npusr_bare");
}
