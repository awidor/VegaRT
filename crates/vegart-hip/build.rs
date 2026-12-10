fn main() {
    println!("cargo:rerun-if-changed=../../kernels/include/vegart_ffi.h");
    println!("cargo:rerun-if-changed=../../kernels/include/vegart_weights.h");
    println!("cargo:rerun-if-env-changed=VEGART_KERNELS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    if std::env::var_os("CARGO_FEATURE_HIP").is_some() {
        let lib_dir = std::env::var("VEGART_KERNELS_LIB_DIR").unwrap_or_else(|_| {
            let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
            format!("{manifest}/../../kernels/build")
        });
        let rocm_path = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());

        println!("cargo:rerun-if-changed={lib_dir}/libvegart_kernels.a");
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
        println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-lib=static=vegart_kernels");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=rocblas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
