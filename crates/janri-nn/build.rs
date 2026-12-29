//! Build script for `janri-nn`: compiles the C++20 `<torch/torch.h>` bridge only when
//! `--features libtorch` is enabled. Zero C++ compilation or `.so` dependency under `--features pure-cpu`.

fn main() {
    println!("cargo:rerun-if-changed=csrc");
    if let Ok(entries) = std::fs::read_dir("csrc") {
        let mut paths: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                matches!(
                    p.extension().and_then(|e| e.to_str()),
                    Some("cpp" | "hpp" | "inl" | "h")
                )
            })
            .collect();
        paths.sort();
        for p in paths {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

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
        roots.push(cp.join("Lib/site-packages/torch"));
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
    roots.push(PathBuf::from("C:/libtorch"));
    roots.push(PathBuf::from("D:/libtorch"));
    roots
}

#[cfg(feature = "libtorch")]
fn compile_libtorch_bridge() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_windows = target_os == "windows";
    let is_msvc = target_env == "msvc";

    let candidates = discover_torch_roots();
    let torch_root = candidates
        .iter()
        .find(|p| {
            p.join("include/torch/csrc/api/include/torch/torch.h")
                .exists()
                && (p.join("lib/libtorch_cuda.so").exists()
                    || p.join("lib/torch_cuda.lib").exists())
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
    let normalized_lib_dir = lib_dir.to_string_lossy().replace('\\', "/");
    let lib_dir_define = format!("\"{normalized_lib_dir}\"");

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
            if is_windows {
                if p.join("cudart.lib").exists() {
                    return Some((p, "cudart.lib".to_string()));
                }
                return None;
            }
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

    let has_cuda_lib =
        lib_dir.join("libtorch_cuda.so").exists() || lib_dir.join("torch_cuda.lib").exists();
    let has_cuda_headers = cuda_rt_inc.is_some() && cuda_crt_inc.is_some();
    let has_cuda_graph = has_cuda_lib
        && inc_base.join("ATen/cuda/CUDAGraph.h").exists()
        && has_cuda_headers
        && cudart_resolved.is_some();
    // `<c10/cuda/CUDACachingAllocator.h>` transitively includes `<cuda_runtime_api.h>` via
    // `CUDAStream.h` and references `c10_cuda` symbols directly. On Windows, `c10_cuda.lib`
    // is only linked when `has_cuda_graph` is enabled so pure-CPU hosts can start without
    // CUDA DLLs in the static PE import table.
    let has_cuda_allocator = has_cuda_lib
        && inc_base.join("c10/cuda/CUDACachingAllocator.h").exists()
        && has_cuda_headers
        && (!is_windows || has_cuda_graph);

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("csrc/libtorch_bridge.cpp")
        .include("csrc")
        .include(&inc_base)
        .include(&inc_api)
        .define("JANRI_TORCH_LIB_DIR", lib_dir_define.as_str());
    if has_cuda_allocator || has_cuda_graph {
        if let Some(ref cinc) = cuda_rt_inc {
            build.include(cinc);
        }
        if let Some(ref crt_inc) = cuda_crt_inc
            && Some(crt_inc) != cuda_rt_inc.as_ref()
        {
            build.include(crt_inc);
        }
    }
    if has_cuda_allocator {
        build.define("JANRI_HAS_CUDA_ALLOCATOR", "1");
    }
    if has_cuda_graph {
        build.define("JANRI_HAS_CUDA_GRAPH", "1");
    }
    build.std("c++20");
    if is_msvc {
        build
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None)
            .define("_USE_MATH_DEFINES", None)
            .flag("/EHsc")
            .flag("/bigobj")
            .flag("/Zc:__cplusplus")
            .flag("/O2")
            .flag_if_supported("/wd4244")
            .flag_if_supported("/wd4267")
            .flag_if_supported("/wd4996");
    } else {
        build
            .flag_if_supported("-D_GLIBCXX_USE_CXX11_ABI=1")
            .flag_if_supported("-O3")
            .flag_if_supported("-Wno-unused-parameter")
            .flag_if_supported("-Wno-deprecated-declarations")
            .flag_if_supported("-Wno-dangling-reference");
    }
    build.compile("janri_libtorch_bridge");

    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    if !is_windows {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=torch");
    println!("cargo:rustc-link-lib=dylib=torch_cpu");
    println!("cargo:rustc-link-lib=dylib=c10");
    if !is_windows {
        println!("cargo:rustc-link-lib=dylib=dl");
    }

    if is_windows {
        if has_cuda_lib {
            println!("cargo:has_cuda=1");
            // On Windows, `ensure_cuda_backend_loaded()` loads `c10_cuda.dll` and
            // `torch_cuda.dll` dynamically via `LoadLibraryA` at runtime so pure-CPU
            // hosts don't fail PE load. Only link `c10_cuda`/`torch_cuda`/`cudart`
            // directly when `JANRI_HAS_CUDA_GRAPH` references CUDA C++ symbols.
            if has_cuda_graph {
                println!("cargo:rustc-link-lib=dylib=c10_cuda");
                println!("cargo:rustc-link-lib=dylib=torch_cuda");
                if let Some((ref cdir, _)) = cudart_resolved {
                    println!("cargo:rustc-link-search=native={}", cdir.display());
                    println!("cargo:rustc-link-lib=dylib=cudart");
                }
            }
        }
    } else if lib_dir.join("libtorch_cuda.so").exists() {
        println!("cargo:has_cuda=1");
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
