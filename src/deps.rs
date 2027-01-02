//! Runtime dependency source links (`dlengine deps`).
//!
//! Static catalog of official download pages for host runtime dependencies. Pure data: no
//! network access, no ONNX Runtime loading and no file-system probing (missing dependencies
//! are reported by `dlengine doctor`). Entries are also consumable as structured data by other
//! software integrating a download helper.

use crate::cli::DepsArgs;
use serde::Serialize;

/// ONNX Runtime version pinned by this crate's `justfile` download scripts.
pub const ONNX_RUNTIME_VERSION: &str = "1.32.0";
/// OpenVINO EP plugin NuGet version pinned by this crate's `justfile` download scripts.
pub const OPENVINO_EP_VERSION: &str = "1.9.0";
/// TensorRT version matching the ORT 1.32.0 Windows builds.
pub const TENSORRT_VERSION: &str = "10.14.1.48";

const ORT_WIN_CUDA13_SHA256: &str = "caa79b622b24861cfd8f0ad91d3e17eedad7dfc1bb9b23f6bdff70fa5a0f2351";
const ORT_WIN_CUDA12_SHA256: &str = "11b2ee6bc3c25b559503ec52eca14515d6e38dc4c532cc3017644b0f01d83a39";
const ORT_WIN_CPU_SHA256: &str = "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127";
const ORT_LINUX_CPU_SHA256: &str = "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503";
const OPENVINO_EP_SHA256: &str = "e7ec0477afdece2407141bc6f1e8d7153aea864283c94614ea39b2c4f0e74880";

/// Engine build variant that uses a dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Variant {
    /// Default CUDA 13 package (`just package`).
    Cuda13,
    /// Default CUDA 12 package (`just package 12`).
    Cuda12,
    /// TensorRT package (`just package`, `--features tensorrt`).
    Tensorrt,
    /// OpenVINO CPU package (`just package-openvino`, `--features openvino`).
    Openvino,
    /// Every variant.
    All,
}

impl Variant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda13 => "cuda13",
            Self::Cuda12 => "cuda12",
            Self::Tensorrt => "tensorrt",
            Self::Openvino => "openvino",
            Self::All => "all",
        }
    }
}

/// Who provides the dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// Shipped inside the release archive beside the executable.
    Bundled,
    /// Must be installed on the host by the user.
    Host,
}

impl Provider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bundled => "bundled",
            Self::Host => "host",
        }
    }
}

/// One runtime dependency source entry.
#[derive(Debug, Clone, Serialize)]
pub struct DependencyLink {
    /// Stable identifier, e.g. `onnxruntime-gpu-cuda13`.
    pub id: &'static str,
    /// Human-readable dependency name.
    pub name: &'static str,
    /// Platform the link applies to: `windows`, `linux` or `any`.
    pub platform: &'static str,
    /// Build variants that use this dependency.
    pub variants: &'static [Variant],
    /// Required for the variant to run at all; `false` means the engine falls back (see `fallback`).
    pub required: bool,
    /// Behavior when the dependency is missing and `required` is `false`.
    pub fallback: Option<&'static str>,
    /// Bundled in the release archive or installed on the host.
    pub provider: Provider,
    /// Version or requirement text.
    pub version: &'static str,
    /// Official download page or pinned archive URL.
    pub url: &'static str,
    /// `true` when `url` points directly at a pinned archive; `false` for a vendor page.
    pub pinned: bool,
    /// Expected SHA-256 of the pinned archive, when `pinned`.
    pub sha256: Option<&'static str>,
    /// Files to extract or place, when applicable.
    pub files: &'static [&'static str],
    /// Where the files go, when applicable.
    pub install: Option<&'static str>,
    /// Environment variable(s) that point the engine at the files.
    pub env: Option<&'static str>,
}

/// Output document for `dlengine deps`.
#[derive(Debug, Clone, Serialize)]
pub struct DependencyReport {
    pub onnx_runtime_version: &'static str,
    pub openvino_ep_version: &'static str,
    pub tensorrt_version: &'static str,
    pub dependencies: Vec<DependencyLink>,
}

/// Build the dependency report in display order.
pub fn report() -> DependencyReport {
    const CUDA_VARIANTS: &[Variant] = &[Variant::Cuda13, Variant::Cuda12, Variant::Tensorrt];
    const CUDA13_VARIANTS: &[Variant] = &[Variant::Cuda13, Variant::Tensorrt];
    const CUDA12_VARIANTS: &[Variant] = &[Variant::Cuda12, Variant::Tensorrt];
    const TENSORRT_VARIANTS: &[Variant] = &[Variant::Tensorrt];
    const OPENVINO_VARIANTS: &[Variant] = &[Variant::Openvino];
    const ALL_VARIANTS: &[Variant] = &[Variant::All];
    const WINDOWS_VARIANTS: &[Variant] = &[Variant::Cuda13, Variant::Cuda12, Variant::Tensorrt, Variant::Openvino];
    const ORT_FILES_GPU: &[&str] = &[
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "onnxruntime_providers_cuda.dll",
        "onnxruntime_providers_tensorrt.dll",
    ];
    const ORT_FILES_CPU: &[&str] = &["onnxruntime.dll", "onnxruntime_providers_shared.dll"];
    const OPENVINO_FILES: &[&str] = &[
        "onnxruntime_providers_openvino_plugin.dll",
        "openvino.dll",
        "openvino_onnx_frontend.dll",
        "openvino_ir_frontend.dll",
        "openvino_intel_cpu_plugin.dll",
        "openvino_auto_plugin.dll",
        "openvino_auto_batch_plugin.dll",
        "openvino_hetero_plugin.dll",
        "tbb12.dll",
        "tbbbind_2_5.dll",
        "tbbmalloc.dll",
        "tbbmalloc_proxy.dll",
    ];
    const ORT_ENV: &str = "VLENY_ORT_DYLIB_PATH / ORT_DYLIB_PATH / VLENY_ORT_DYLIB_SEARCH_PATH";

    let deps = vec![
        DependencyLink {
            id: "onnxruntime-gpu-cuda13",
            name: "ONNX Runtime (GPU, CUDA 13)",
            platform: "windows",
            variants: CUDA13_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Bundled,
            version: ONNX_RUNTIME_VERSION,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-gpu_cuda13-1.32.0.zip",
            pinned: true,
            sha256: Some(ORT_WIN_CUDA13_SHA256),
            files: ORT_FILES_GPU,
            install: Some("exe directory (bundled in release zip)"),
            env: Some(ORT_ENV),
        },
        DependencyLink {
            id: "onnxruntime-gpu-cuda12",
            name: "ONNX Runtime (GPU, CUDA 12)",
            platform: "windows",
            variants: CUDA12_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Bundled,
            version: ONNX_RUNTIME_VERSION,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-gpu_cuda12-1.32.0.zip",
            pinned: true,
            sha256: Some(ORT_WIN_CUDA12_SHA256),
            files: ORT_FILES_GPU,
            install: Some("exe directory (bundled in release zip)"),
            env: Some(ORT_ENV),
        },
        DependencyLink {
            id: "onnxruntime-cpu-windows",
            name: "ONNX Runtime (CPU, Windows)",
            platform: "windows",
            variants: OPENVINO_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Bundled,
            version: ONNX_RUNTIME_VERSION,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip",
            pinned: true,
            sha256: Some(ORT_WIN_CPU_SHA256),
            files: ORT_FILES_CPU,
            install: Some("exe directory (bundled in OpenVINO release zip)"),
            env: Some(ORT_ENV),
        },
        DependencyLink {
            id: "onnxruntime-cpu-linux",
            name: "ONNX Runtime (CPU, Linux)",
            platform: "linux",
            variants: ALL_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Host,
            version: ONNX_RUNTIME_VERSION,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz",
            pinned: true,
            sha256: Some(ORT_LINUX_CPU_SHA256),
            files: &["libonnxruntime.so", "libonnxruntime_providers_shared.so"],
            install: Some("lib directory on the system search path or exe directory"),
            env: Some(ORT_ENV),
        },
        DependencyLink {
            id: "openvino-ep",
            name: "OpenVINO EP plugin",
            platform: "windows",
            variants: OPENVINO_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Bundled,
            version: OPENVINO_EP_VERSION,
            url: "https://api.nuget.org/v3-flatcontainer/intel.ml.onnxruntime.ep.openvino/1.9.0/intel.ml.onnxruntime.ep.openvino.1.9.0.nupkg",
            pinned: true,
            sha256: Some(OPENVINO_EP_SHA256),
            files: OPENVINO_FILES,
            install: Some("exe directory (bundled in OpenVINO release zip with generated SxS manifest)"),
            env: Some("VLENY_OPENVINO_HOME / OPENVINO_HOME"),
        },
        DependencyLink {
            id: "nvidia-driver",
            name: "NVIDIA driver",
            platform: "windows",
            variants: CUDA_VARIANTS,
            required: false,
            fallback: Some("falls back to CPU"),
            provider: Provider::Host,
            version: "driver supporting the CUDA major version (CUDA 13: 13.0+, CUDA 12: 12.8+); provides nvcuda.dll",
            url: "https://www.nvidia.com/en-us/drivers/",
            pinned: false,
            sha256: None,
            files: &[],
            install: Some("install the driver; required for GPU inference"),
            env: None,
        },
        DependencyLink {
            id: "cuda",
            name: "CUDA Toolkit",
            platform: "windows",
            variants: CUDA_VARIANTS,
            required: false,
            fallback: Some("falls back to CPU"),
            provider: Provider::Host,
            version: "CUDA 13 package needs 13.0+, CUDA 12 package needs 12.8+; major version must match the ORT package",
            url: "https://developer.nvidia.com/cuda-downloads",
            pinned: false,
            sha256: None,
            files: &[],
            install: Some("install the toolkit; runtime DLLs live in bin (CUDA 12) or bin\\x64 (CUDA 13)"),
            env: Some("VLENY_CUDA_HOME / CUDA_HOME / CUDA_PATH / CUDAToolkit_ROOT"),
        },
        DependencyLink {
            id: "cudnn",
            name: "cuDNN",
            platform: "windows",
            variants: CUDA_VARIANTS,
            required: false,
            fallback: Some("falls back to CPU"),
            provider: Provider::Host,
            version: "9.x (cudnn64_9.dll)",
            url: "https://developer.nvidia.com/cudnn",
            pinned: false,
            sha256: None,
            files: &["cudnn64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll", "cudnn_adv64_9.dll"],
            install: Some("extract or install; DLLs live in bin or bin\\x64"),
            env: Some("VLENY_CUDNN_HOME / CUDNN_HOME / CUDNN_PATH / CUDNN_ROOT"),
        },
        DependencyLink {
            id: "tensorrt",
            name: "TensorRT",
            platform: "windows",
            variants: TENSORRT_VARIANTS,
            required: false,
            fallback: Some("falls back to CUDA"),
            provider: Provider::Host,
            version: TENSORRT_VERSION,
            url: "https://developer.nvidia.com/tensorrt",
            pinned: false,
            sha256: None,
            files: &["nvinfer_10.dll", "nvonnxparser_10.dll"],
            install: Some(
                "TensorRT-10.14.1.48.Windows.win10.cuda-13.0 (or cuda-12.9 for CUDA 12); DLLs in lib",
            ),
            env: Some("VLENY_TENSORRT_HOME / TENSORRT_HOME"),
        },
        DependencyLink {
            id: "vcredist",
            name: "Visual C++ Redistributable",
            platform: "windows",
            variants: WINDOWS_VARIANTS,
            required: true,
            fallback: None,
            provider: Provider::Host,
            version: "143 (msvcp140.dll, vcruntime140.dll)",
            url: "https://aka.ms/vs/17/release/vc_redist.x64.exe",
            pinned: false,
            sha256: None,
            files: &["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"],
            install: Some("install the redistributable, or use a vc=1 release zip"),
            env: None,
        },
    ];
    DependencyReport {
        onnx_runtime_version: ONNX_RUNTIME_VERSION,
        openvino_ep_version: OPENVINO_EP_VERSION,
        tensorrt_version: TENSORRT_VERSION,
        dependencies: deps,
    }
}

fn text_report(report: &DependencyReport) -> String {
    let mut out = String::new();
    for d in &report.dependencies {
        let variants: Vec<&str> = d.variants.iter().map(|v| v.as_str()).collect();
        let requirement = if d.required {
            "required".to_string()
        } else if let Some(fallback) = d.fallback {
            format!("optional ({fallback})")
        } else {
            "optional".to_string()
        };
        out.push_str(&format!(
            "{} [{} | {} | {} | {}] {}\n  version: {}\n  url: {}\n",
            d.id,
            d.platform,
            variants.join(","),
            requirement,
            d.provider.as_str(),
            d.name,
            d.version,
            d.url
        ));
        if let Some(sha) = d.sha256 {
            out.push_str(&format!("  sha256: {sha}\n"));
        }
        if !d.files.is_empty() {
            out.push_str(&format!("  files: {}\n", d.files.join(", ")));
        }
        if let Some(install) = d.install {
            out.push_str(&format!("  install: {install}\n"));
        }
        if let Some(env) = d.env {
            out.push_str(&format!("  env: {env}\n"));
        }
    }
    out
}

fn write_stdout(s: &str) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(s.as_bytes()).and_then(|()| lock.flush()).map_err(|e| format!("cannot write output: {e}"))
}

/// Run the `deps` subcommand and return the process exit code (0 on success).
pub fn run(args: &DepsArgs) -> i32 {
    let report = report();
    let rendered = if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => format!("{s}\n"),
            Err(e) => {
                eprintln!("dlengine: cannot serialize JSON output: {e}");
                return 1;
            }
        }
    } else {
        text_report(&report)
    };
    if let Err(e) = write_stdout(&rendered) {
        eprintln!("dlengine: {e}");
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_links_are_unique_and_pinned_ones_have_sha256() {
        let report = report();
        let mut ids = std::collections::BTreeSet::new();
        for d in &report.dependencies {
            assert!(ids.insert(d.id), "duplicate id {}", d.id);
            assert!(d.url.starts_with("https://"), "{}: {}", d.id, d.url);
            if d.pinned {
                let sha = d.sha256.expect(d.id);
                assert_eq!(sha.len(), 64, "{}", d.id);
                assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()), "{}", d.id);
            } else {
                assert!(d.sha256.is_none(), "{}", d.id);
            }
            if !d.required {
                assert!(d.fallback.is_some(), "optional dependency {} needs a fallback note", d.id);
            }
        }
    }

    #[test]
    fn text_report_contains_ids_and_urls() {
        let report = report();
        let text = text_report(&report);
        for d in &report.dependencies {
            assert!(text.contains(d.id), "{text}");
            assert!(text.contains(d.url), "{text}");
        }
    }
}
