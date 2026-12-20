use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=libwebp_shim.c");
    println!("cargo:rerun-if-env-changed=LIBWEBP_STUDY_DIR");

    let libwebp_dir = PathBuf::from(
        std::env::var("LIBWEBP_STUDY_DIR").unwrap_or_else(|_| "/tmp/libwebp-study".into()),
    );
    let include_dir = libwebp_dir.join("src");
    let build_dir = libwebp_dir.join("build");
    assert!(
        include_dir.join("webp/encode.h").exists() && build_dir.join("libwebp.a").exists(),
        "libwebp build not found at {} — run `./benchmarks/libwebp-study/run.sh` to clone & build upstream libwebp",
        libwebp_dir.display()
    );

    cc::Build::new()
        .file("libwebp_shim.c")
        .include(&include_dir)
        .opt_level(3)
        .compile("webp_shim");

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=webp");
    println!("cargo:rustc-link-lib=static=sharpyuv");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=m");
    }
}
