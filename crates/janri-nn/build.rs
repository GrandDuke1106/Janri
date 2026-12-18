//! Build script for `janri-nn`: compiles the C++20 `<torch/torch.h>` bridge ONLY when
//! `--features libtorch` is enabled. Zero C++ compilation or `.so` dependency under `--features pure-cpu`.

fn main() {
    println!("cargo:rerun-if-changed=csrc/libtorch_bridge.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");

    #[cfg(feature = "libtorch")]
    compile_libtorch_bridge();
}

#[cfg(feature = "libtorch")]
fn discover_torch_roots() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;

    let mut roots = Vec::new();
    if let Ok(p) = std::env::var("LIBTORCH") {
        roots.push(PathBuf::from(p));
    }
    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        let cp = PathBuf::from(conda);
        roots.push(cp.clone());
        if let Ok(lib_entries) = std::fs::read_dir(cp.join("lib")) {
            for entry in lib_entries.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with("python") {
                    roots.push(entry.path().join("site-packages/torch"));
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let hp = PathBuf::from(home);
        for dist in ["miniconda3", "anaconda3", "miniforge3"] {
            let base = hp.join(dist);
            if let Ok(envs) = std::fs::read_dir(base.join("envs")) {
                for env_entry in envs.flatten() {
                    if let Ok(libs) = std::fs::read_dir(env_entry.path().join("lib")) {
                        for lib_entry in libs.flatten() {
                            if lib_entry
                                .file_name()
                                .to_string_lossy()
                                .starts_with("python")
                            {
                                roots.push(lib_entry.path().join("site-packages/torch"));
                            }
                        }
                    }
                }
            }
            if let Ok(pkgs) = std::fs::read_dir(base.join("pkgs")) {
                for pkg_entry in pkgs.flatten() {
                    if pkg_entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with("libtorch-")
                    {
                        roots.push(pkg_entry.path());
                    }
                }
            }
        }
    }
    roots.push(PathBuf::from("/opt/libtorch/libtorch"));
    roots.push(PathBuf::from("/opt/libtorch"));
    roots.push(PathBuf::from("/usr/local/libtorch"));
    roots
}

#[cfg(feature = "libtorch")]
fn compile_libtorch_bridge() {
    let candidates = discover_torch_roots();
    let torch_root = candidates
        .iter()
        .find(|p| {
            p.join("include/torch/csrc/api/include/torch/torch.h")
                .exists()
                && p.join("lib/libtorch_cuda.so").exists()
        })
        .or_else(|| {
            candidates.iter().find(|p| {
                p.join("include/torch/csrc/api/include/torch/torch.h")
                    .exists()
            })
        })
        .cloned()
        .expect(
            "Could not locate C++ libtorch headers. Set LIBTORCH=/path/to/libtorch or build with `--no-default-features --features pure-cpu`.",
        );

    let inc_base = torch_root.join("include");
    let inc_api = torch_root.join("include/torch/csrc/api/include");
    let lib_dir = torch_root.join("lib");
    let lib_dir_define = format!("\"{}\"", lib_dir.display());

    let mut cuda_inc_candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(cuda_home) = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")) {
        cuda_inc_candidates.push(std::path::PathBuf::from(cuda_home).join("include"));
    }
    if let Some(site_pkgs) = torch_root.parent() {
        for sub in ["cu13", "cu12", "cuda_runtime", "cuda_nvcc"] {
            cuda_inc_candidates.push(site_pkgs.join("nvidia").join(sub).join("include"));
        }
        if let Ok(nv_entries) = std::fs::read_dir(site_pkgs.join("nvidia")) {
            for entry in nv_entries.flatten() {
                cuda_inc_candidates.push(entry.path().join("include"));
            }
        }
    }
    cuda_inc_candidates.push(std::path::PathBuf::from("/usr/local/cuda/include"));
    cuda_inc_candidates.push(std::path::PathBuf::from("/usr/include"));

    let cuda_inc = cuda_inc_candidates
        .iter()
        .find(|p| p.join("cuda_runtime_api.h").exists() && p.join("crt/host_config.h").exists())
        .cloned();
    let cuda_crt_inc = cuda_inc_candidates
        .iter()
        .find(|p| p.join("crt/host_config.h").exists())
        .cloned();
    let cuda_rt_inc = cuda_inc.or_else(|| {
        if cuda_crt_inc.is_some() {
            cuda_inc_candidates
                .iter()
                .find(|p| p.join("cuda_runtime_api.h").exists())
                .cloned()
        } else {
            None
        }
    });

    let mut cudart_lib_candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(cuda_home) = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")) {
        cudart_lib_candidates.push(std::path::PathBuf::from(&cuda_home).join("lib64"));
        cudart_lib_candidates.push(std::path::PathBuf::from(cuda_home).join("lib"));
    }
    if let Some(site_pkgs) = torch_root.parent() {
        for sub in ["cu13", "cu12", "cuda_runtime"] {
            cudart_lib_candidates.push(site_pkgs.join("nvidia").join(sub).join("lib"));
        }
        if let Ok(nv_entries) = std::fs::read_dir(site_pkgs.join("nvidia")) {
            for entry in nv_entries.flatten() {
                cudart_lib_candidates.push(entry.path().join("lib"));
            }
        }
    }
    cudart_lib_candidates.push(lib_dir.clone());
    cudart_lib_candidates.push(std::path::PathBuf::from("/usr/local/cuda/lib64"));
    cudart_lib_candidates.push(std::path::PathBuf::from("/usr/lib/x86_64-linux-gnu"));

    let cudart_resolved: Option<(std::path::PathBuf, String)> =
        cudart_lib_candidates.into_iter().find_map(|p| {
            if p.join("libcudart.so").exists() {
                return Some((p, "libcudart.so".to_string()));
            }
            let entries = std::fs::read_dir(&p).ok()?;
            for entry in entries.flatten() {
                let fname = entry.file_name().to_string_lossy().into_owned();
                if fname.starts_with("libcudart.so.") {
                    return Some((p, fname));
                }
            }
            None
        });

    let has_cuda_graph = lib_dir.join("libtorch_cuda.so").exists()
        && inc_base.join("ATen/cuda/CUDAGraph.h").exists()
        && cuda_rt_inc.is_some()
        && cuda_crt_inc.is_some()
        && cudart_resolved.is_some();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("csrc/libtorch_bridge.cpp")
        .include(&inc_base)
        .include(&inc_api)
        .define("JANRI_TORCH_LIB_DIR", lib_dir_define.as_str());
    if has_cuda_graph {
        if let Some(ref cinc) = cuda_rt_inc {
            build.include(cinc);
        }
        if let Some(ref crt_inc) = cuda_crt_inc
            && Some(crt_inc) != cuda_rt_inc.as_ref()
        {
            build.include(crt_inc);
        }
        build.define("JANRI_HAS_CUDA_GRAPH", "1");
    }
    build
        .std("c++20")
        .flag_if_supported("-D_GLIBCXX_USE_CXX11_ABI=1")
        .flag_if_supported("-O3")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-declarations")
        .flag_if_supported("-Wno-dangling-reference")
        .compile("janri_libtorch_bridge");

    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=torch");
    println!("cargo:rustc-link-lib=dylib=torch_cpu");
    println!("cargo:rustc-link-lib=dylib=c10");
    #[cfg(unix)]
    println!("cargo:rustc-link-lib=dylib=dl");

    if lib_dir.join("libtorch_cuda.so").exists() {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        println!("cargo:rustc-link-lib=dylib=c10_cuda");
        println!("cargo:rustc-link-lib=dylib=torch_cuda");
        if has_cuda_graph && let Some((ref cdir, ref cname)) = cudart_resolved {
            println!("cargo:rustc-link-search=native={}", cdir.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cdir.display());
            if cname == "libcudart.so" {
                println!("cargo:rustc-link-lib=dylib=cudart");
            } else {
                #[cfg(unix)]
                if let Ok(out_dir_str) = std::env::var("OUT_DIR") {
                    let out_dir = std::path::PathBuf::from(out_dir_str);
                    let sym_path = out_dir.join("libcudart.so");
                    let _ = std::fs::remove_file(&sym_path);
                    if std::os::unix::fs::symlink(cdir.join(cname), &sym_path).is_ok() {
                        println!("cargo:rustc-link-search=native={}", out_dir.display());
                        println!("cargo:rustc-link-lib=dylib=cudart");
                    }
                }
            }
        }
        println!("cargo:rustc-link-arg=-Wl,--as-needed");
    }
}
