//! Propagates C++ `libtorch` rpath into the `janri` binary ONLY when `--features libtorch` is active.
//! Under default `--features pure-cpu`, `DEP_JANRI_TORCH_LIB_DIR` is unset and zero rpath/dylib flags are emitted.

fn main() {
    if let Ok(lib_dir) = std::env::var("DEP_JANRI_TORCH_LIB_DIR")
        && !lib_dir.is_empty()
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    }
}
