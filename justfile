# dlengine project commands.
#
# Recipes run under sh; on Windows keep Git Bash's sh on PATH. ONNX Runtime DLLs (including
# the TensorRT provider) and the OpenVINO EP plugin package are fetched from the pinned official
# releases and placed beside the exe, so only the NVIDIA driver, CUDA Toolkit, cuDNN and (for
# TensorRT builds) TensorRT stay host installations.
set shell := ["sh", "-cu"]
set windows-shell := ["sh", "-cu"]
set positional-arguments

version := replace_regex(read('Cargo.toml'), '(?s)^.*?\nversion = "([^"]+)".*$', '$1')
# Supported protocol and Profile versions, shown in every release's notes.
supported_versions := "支持的协议版本：推理协议 v1（dl.engine.v1，protocol_version=1.0，min_protocol_version=1.0，max_protocol_version=1.0，endpoint_version=1）；支持的 Profile 版本：v1.0（yolov8 / yolov11 × classification、detection、segmentation、obb、pose）"
ort_version := "1.32.0"
openvino_version := "1.9.0"
# CUDA 13 is the default ORT GPU build; set VLENY_ORT_CUDA=12 on CUDA 12 hosts.
default_cuda := env('VLENY_ORT_CUDA', '13')

# List recipes.
default:
    @just --list

# Type-check all targets.
[group('check')]
check:
    cargo check --all-targets --locked

# Run the test suite.
[group('check')]
test:
    cargo test --locked

# Build default, TensorRT and OpenVINO release exes beside the ORT DLLs and OpenVINO runtime files.
[group('build')]
[script('sh', '-eu')]
build cuda=default_cuda: (_ort_dlls "target/release" cuda) (_ort_openvino "target/release")
    cargo build --release --locked --features tensorrt
    suffix=""
    if [ -f "target/release/dlengine.exe" ]; then
        suffix=".exe"
    fi
    cp "target/release/dlengine${suffix}" "target/release/dlengine-tensorrt${suffix}"
    cargo build --release --locked --features openvino
    cp "target/release/dlengine${suffix}" "target/release/dlengine-openvino${suffix}"
    cargo build --release --locked

# Run a debug build; extra arguments go to dlengine, e.g. `just run --device cpu`.
[group('build')]
[script('sh', '-eu')]
run *args: (_ort_dlls "target/debug" default_cuda)
    cargo run --locked --bin dlengine -- "$@"

# Remove Cargo output and dist/; the shared ONNX Runtime cache is kept.
[group('build')]
clean:
    cargo clean
    rm -rf -- dist

# Bundle default and TensorRT ONNX Runtime packages (`...-cuda<N>.zip`, `...-cuda<N>-tensorrt.zip`); vc=1 adds VC++ runtime DLLs.
[group('release')]
[script('sh', '-eu')]
[windows]
package cuda=default_cuda vc="0": (_ort_dlls "target/release" cuda)
    cuda="$1"
    vc="$2"
    version={{ quote(version) }}
    case "$cuda" in
        12|13) ;;
        *) echo "unsupported CUDA variant '$cuda': use 12 or 13" >&2; exit 1 ;;
    esac
    case "$vc" in
        0|1) ;;
        *) echo "unsupported VC++ runtime option '$vc': use 0 or 1" >&2; exit 1 ;;
    esac

    base="dlengine-${version}-windows-x64-cuda${cuda}"
    trt="${base}-tensorrt"
    rm -rf -- "dist/${base}" "dist/${trt}"
    mkdir -p "dist/${base}" "dist/${trt}"

    # TensorRT variant first, keeping a copy as dlengine-tensorrt.exe; then the default build
    # leaves target/release/dlengine.exe in its non-TensorRT form.
    cargo build --release --locked --features tensorrt
    cp "target/release/dlengine.exe" "target/release/dlengine-tensorrt.exe"
    cp "target/release/dlengine.exe" "dist/${trt}/dlengine.exe"
    cargo build --release --locked
    cp "target/release/dlengine.exe" "dist/${base}/dlengine.exe"

    for dll in onnxruntime.dll onnxruntime_providers_shared.dll onnxruntime_providers_cuda.dll; do
        cp "target/release/$dll" "dist/${base}/$dll"
        cp "target/release/$dll" "dist/${trt}/$dll"
    done
    cp "target/release/onnxruntime_providers_tensorrt.dll" "dist/${trt}/"

    # ONNX Runtime imports the VC++ 143 runtime. By default the host provides it via the
    # Visual C++ Redistributable; `vc=1` ships it app-local from the VS install.
    if [ "$vc" = "1" ]; then
        just _vc_runtime "dist/${base}"
        just _vc_runtime "dist/${trt}"
    fi

    tar_exe="/c/Windows/System32/tar.exe"
    if [ ! -x "$tar_exe" ]; then
        echo "$tar_exe not found" >&2
        exit 1
    fi
    for name in "$base" "$trt"; do
        rm -f -- "dist/${name}.zip"
        "$tar_exe" -a -cf "dist/${name}.zip" -C dist "$name"
        echo "dist/${name}.zip"
    done

# Bundle the OpenVINO CPU variant (`...-windows-x64-openvino.zip`); vc=1 adds VC++ runtime DLLs.
[group('release')]
[script('sh', '-eu')]
[windows]
package-openvino vc="0":
    vc="$1"
    version={{ quote(version) }}
    case "$vc" in
        0|1) ;;
        *) echo "unsupported VC++ runtime option '$vc': use 0 or 1" >&2; exit 1 ;;
    esac

    name="dlengine-${version}-windows-x64-openvino"
    rm -rf -- "dist/${name}"
    mkdir -p "dist/${name}"

    cargo build --release --locked --features openvino
    cp "target/release/dlengine.exe" "dist/${name}/dlengine.exe"
    # CPU ONNX Runtime libraries from the pinned official CPU package, then the OpenVINO EP
    # plugin CPU subset from the pinned NuGet package (the script regenerates the SxS manifest).
    just _ort_cpu "dist/${name}" >/dev/null
    just _ort_openvino "dist/${name}"

    if [ "$vc" = "1" ]; then
        just _vc_runtime "dist/${name}"
    fi

    tar_exe="/c/Windows/System32/tar.exe"
    if [ ! -x "$tar_exe" ]; then
        echo "$tar_exe not found" >&2
        exit 1
    fi
    rm -f -- "dist/${name}.zip"
    "$tar_exe" -a -cf "dist/${name}.zip" -C dist "$name"
    echo "dist/${name}.zip"

# Package CUDA 12/13 default and TensorRT variants plus the OpenVINO variant and upload them to the v<version> release; vc=1 adds VC++ runtime DLLs.
[group('release')]
[script('sh', '-eu')]
release vc="0":
    vc="$1"
    version={{ quote(version) }}
    supported_versions={{ quote(supported_versions) }}
    case "$vc" in
        0|1) ;;
        *) echo "unsupported VC++ runtime option '$vc': use 0 or 1" >&2; exit 1 ;;
    esac
    tag="v${version}"
    just package 13 "$vc"
    just package 12 "$vc"
    just package-openvino "$vc"
    zip13="dlengine-${version}-windows-x64-cuda13.zip"
    zip13_trt="dlengine-${version}-windows-x64-cuda13-tensorrt.zip"
    zip12="dlengine-${version}-windows-x64-cuda12.zip"
    zip12_trt="dlengine-${version}-windows-x64-cuda12-tensorrt.zip"
    zip_ov="dlengine-${version}-windows-x64-openvino.zip"
    for zip in "$zip13" "$zip13_trt" "$zip12" "$zip12_trt" "$zip_ov"; do
        if [ ! -s "dist/$zip" ]; then
            echo "missing release asset dist/$zip" >&2
            exit 1
        fi
    done
    (
        cd dist
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$zip13" "$zip13_trt" "$zip12" "$zip12_trt" "$zip_ov" > SHA256SUMS.tmp
        elif command -v shasum >/dev/null 2>&1; then
            shasum -a 256 "$zip13" "$zip13_trt" "$zip12" "$zip12_trt" "$zip_ov" > SHA256SUMS.tmp
        else
            echo "neither sha256sum nor shasum found" >&2
            exit 1
        fi
        mv -f SHA256SUMS.tmp SHA256SUMS
    )
    if ! gh release view "$tag" >/dev/null 2>&1; then
        gh release create "$tag" --draft --verify-tag --title "dlengine ${version}" \
            --notes "$supported_versions" --generate-notes
    fi
    gh release upload "$tag" --clobber \
        dist/SHA256SUMS \
        "dist/$zip13" \
        "dist/$zip13_trt" \
        "dist/$zip12" \
        "dist/$zip12_trt" \
        "dist/$zip_ov"
    echo "Uploaded assets to release $tag; publish with: gh release edit $tag --draft=false"

# Copy the VC++ 143 runtime DLLs app-local from the local Visual Studio install into `dir`.
[private]
[script('sh', '-eu')]
[windows]
_vc_runtime dir:
    dir="$1"
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    if [ ! -f "$vswhere" ]; then
        echo "vswhere.exe not found at $vswhere; install Visual Studio Build Tools" >&2
        exit 1
    fi
    vs_root=$("$vswhere" -latest -products '*' -property installationPath | tr -d '\r' | head -n1)
    if [ -z "$vs_root" ]; then
        echo "no Visual Studio installation found by vswhere" >&2
        exit 1
    fi
    crt=$(ls -d "$(cygpath -u "$vs_root")"/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT 2>/dev/null | sort -V | tail -n1 || true)
    if [ -z "$crt" ]; then
        echo "VC++ runtime not found under $vs_root/VC/Redist" >&2
        exit 1
    fi
    for dll in msvcp140.dll msvcp140_1.dll vcruntime140.dll vcruntime140_1.dll; do
        cp "$crt/$dll" "$dir/$dll"
    done

# Fetch the pinned official ONNX Runtime GPU zip on the first build, verify its SHA-256,
# extract the four runtime DLLs (CUDA and TensorRT providers) into the shared user cache
# (recording their SHA-256 in SHA256SUMS) and copy them into `dir` when missing or changed.
# Cached and staged DLLs are verified against the recorded checksums on every build; the cache
# is rebuilt from the verified archive only when it is missing or fails verification.
[private]
[script('sh', '-eu')]
_ort_dlls dir cuda:
    dir="$1"
    cuda="$2"
    sha256_of() {
        if command -v sha256sum >/dev/null 2>&1; then
            out=$(sha256sum "$1") || return 1
        elif command -v shasum >/dev/null 2>&1; then
            out=$(shasum -a 256 "$1") || return 1
        else
            echo "neither sha256sum nor shasum found" >&2
            exit 1
        fi
        printf '%s\n' "${out%% *}"
    }

    case "$cuda" in
        13) expected="caa79b622b24861cfd8f0ad91d3e17eedad7dfc1bb9b23f6bdff70fa5a0f2351" ;;
        12) expected="11b2ee6bc3c25b559503ec52eca14515d6e38dc4c532cc3017644b0f01d83a39" ;;
        *) echo "unsupported CUDA variant '$cuda': use 12 or 13" >&2; exit 1 ;;
    esac

    ort_version={{ quote(ort_version) }}
    dlls="onnxruntime.dll onnxruntime_providers_shared.dll onnxruntime_providers_cuda.dll onnxruntime_providers_tensorrt.dll"
    cache_root="${VLENY_ORT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/dlengine/ort}"
    if command -v cygpath >/dev/null 2>&1; then
        cache_root=$(cygpath -u "$cache_root")
    fi
    cache="${cache_root}/cuda${cuda}-${ort_version}"

    cached_sha256() {
        awk -v f="$1" '$2 == f { print $1; exit }' "$cache/SHA256SUMS"
    }

    cache_valid() {
        [ -f "$cache/.complete" ] || return 1
        if [ ! -f "$cache/SHA256SUMS" ]; then
            # Cache created before checksums were recorded: keep it (it came from the
            # verified archive) and record checksums for corruption checks from now on.
            for dll in $dlls; do
                [ -s "$cache/$dll" ] || return 1
            done
            : > "$cache/SHA256SUMS.tmp.$$"
            for dll in $dlls; do
                printf '%s  %s\n' "$(sha256_of "$cache/$dll")" "$dll" >> "$cache/SHA256SUMS.tmp.$$"
            done
            mv -f "$cache/SHA256SUMS.tmp.$$" "$cache/SHA256SUMS"
        fi
        for dll in $dlls; do
            [ -s "$cache/$dll" ] || return 1
            want=$(cached_sha256 "$dll")
            [ -n "$want" ] || return 1
            [ "$(sha256_of "$cache/$dll")" = "$want" ] || return 1
        done
    }

    if ! cache_valid; then
        mkdir -p "$cache"
        if [ -x "/c/Windows/System32/tar.exe" ]; then
            tar_exe="/c/Windows/System32/tar.exe"
        elif command -v bsdtar >/dev/null 2>&1; then
            tar_exe=bsdtar
        else
            echo "bsdtar not found (expected /c/Windows/System32/tar.exe on Windows)" >&2
            exit 1
        fi
        tmp="$(mktemp -d "${TMPDIR:-/tmp}/dlengine-ort.XXXXXX")"
        sums=""
        trap 'rm -rf -- "$tmp"; [ -z "$sums" ] || rm -f -- "$sums"; rm -f -- "$cache"/*.tmp.$$' EXIT
        archive="$tmp/onnxruntime.zip"
        url="https://github.com/microsoft/onnxruntime/releases/download/v${ort_version}/onnxruntime-win-x64-gpu_cuda${cuda}-${ort_version}.zip"
        echo "Downloading ONNX Runtime ${ort_version} (CUDA ${cuda}): $url"
        curl -fL --retry 3 --retry-delay 2 -o "$archive" "$url"
        got=$(sha256_of "$archive")
        if [ "$got" != "$expected" ]; then
            echo "SHA-256 mismatch for $url: got $got, expected $expected" >&2
            exit 1
        fi
        mkdir -p "$tmp/extract"
        "$tar_exe" -xf "$archive" -C "$tmp/extract" \
            --include '*/lib/onnxruntime.dll' \
            --include '*/lib/onnxruntime_providers_shared.dll' \
            --include '*/lib/onnxruntime_providers_cuda.dll' \
            --include '*/lib/onnxruntime_providers_tensorrt.dll'
        sums="$cache/SHA256SUMS.tmp.$$"
        : > "$sums"
        for dll in $dlls; do
            found=$(find "$tmp/extract" -type f -name "$dll" | head -n1)
            if [ -z "$found" ] || [ ! -s "$found" ]; then
                echo "$dll not found in $url" >&2
                exit 1
            fi
            cp "$found" "$cache/$dll.tmp.$$"
            mv -f "$cache/$dll.tmp.$$" "$cache/$dll"
            printf '%s  %s\n' "$(sha256_of "$cache/$dll")" "$dll" >> "$sums"
        done
        mv -f "$sums" "$cache/SHA256SUMS"
        sums=""
        : > "$cache/.complete"
        rm -rf -- "$tmp"
        trap - EXIT
    fi

    want="cuda${cuda}-${ort_version}"
    mkdir -p "$dir"
    for dll in $dlls; do
        want_dll=$(cached_sha256 "$dll")
        if [ -z "$want_dll" ]; then
            echo "missing checksum for $dll in $cache/SHA256SUMS" >&2
            exit 1
        fi
        if [ -s "$dir/$dll" ] && [ "$(sha256_of "$dir/$dll")" = "$want_dll" ]; then
            continue
        fi
        cp "$cache/$dll" "$dir/$dll.tmp.$$"
        if [ "$(sha256_of "$dir/$dll.tmp.$$")" != "$want_dll" ]; then
            rm -f -- "$dir/$dll.tmp.$$"
            echo "SHA-256 mismatch staging $dll into $dir" >&2
            exit 1
        fi
        mv -f "$dir/$dll.tmp.$$" "$dir/$dll"
    done
    printf '%s\n' "$want" > "$dir/.dlengine-ort.tmp.$$"
    mv -f "$dir/.dlengine-ort.tmp.$$" "$dir/.dlengine-ort"

# Fetch the pinned official ONNX Runtime CPU package on the first run, verify its SHA-256,
# extract the runtime library into the shared user cache (recording SHA-256 in SHA256SUMS)
# and copy it into `dir` when missing or changed. Prints the staged library path.
[private]
[script('sh', '-eu')]
_ort_cpu dir:
    dir="$1"
    sha256_of() {
        if command -v sha256sum >/dev/null 2>&1; then
            out=$(sha256sum "$1") || return 1
        elif command -v shasum >/dev/null 2>&1; then
            out=$(shasum -a 256 "$1") || return 1
        else
            echo "neither sha256sum nor shasum found" >&2
            exit 1
        fi
        printf '%s\n' "${out%% *}"
    }

    ort_version={{ quote(ort_version) }}
    case "$(uname -s)" in
        Linux) os=linux ;;
        MINGW*|MSYS*|CYGWIN*) os=windows ;;
        *) echo "unsupported OS $(uname -s) for the ONNX Runtime CPU package" >&2; exit 1 ;;
    esac
    if [ "$os" = windows ]; then
        case "$ort_version" in
            1.32.0) expected="aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127" ;;
            *) echo "no pinned checksum for ONNX Runtime ${ort_version} on windows" >&2; exit 1 ;;
        esac
        lib="onnxruntime.dll"
        files="onnxruntime.dll onnxruntime_providers_shared.dll"
        archive_name="onnxruntime.zip"
        url="https://github.com/microsoft/onnxruntime/releases/download/v${ort_version}/onnxruntime-win-x64-${ort_version}.zip"
    else
        case "$ort_version" in
            1.32.0) expected="bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503" ;;
            *) echo "no pinned checksum for ONNX Runtime ${ort_version} on linux" >&2; exit 1 ;;
        esac
        lib="libonnxruntime.so"
        files="libonnxruntime.so libonnxruntime_providers_shared.so"
        archive_name="onnxruntime.tgz"
        url="https://github.com/microsoft/onnxruntime/releases/download/v${ort_version}/onnxruntime-linux-x64-${ort_version}.tgz"
    fi

    cache_root="${VLENY_ORT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/dlengine/ort}"
    if command -v cygpath >/dev/null 2>&1; then
        cache_root=$(cygpath -u "$cache_root")
    fi
    cache="${cache_root}/cpu-${ort_version}"

    cached_sha256() {
        awk -v f="$1" '$2 == f { print $1; exit }' "$cache/SHA256SUMS"
    }

    cache_valid() {
        [ -f "$cache/.complete" ] || return 1
        [ -f "$cache/SHA256SUMS" ] || return 1
        for f in $files; do
            [ -s "$cache/$f" ] || return 1
            want=$(cached_sha256 "$f")
            [ -n "$want" ] || return 1
            [ "$(sha256_of "$cache/$f")" = "$want" ] || return 1
        done
    }

    if ! cache_valid; then
        mkdir -p "$cache"
        tmp="$(mktemp -d "${TMPDIR:-/tmp}/dlengine-ort.XXXXXX")"
        sums=""
        trap 'rm -rf -- "$tmp"; [ -z "$sums" ] || rm -f -- "$sums"; rm -f -- "$cache"/*.tmp.$$' EXIT
        archive="$tmp/$archive_name"
        echo "Downloading ONNX Runtime ${ort_version} (CPU, ${os}): $url" >&2
        curl -fsSL --retry 3 --retry-delay 2 -o "$archive" "$url"
        got=$(sha256_of "$archive")
        if [ "$got" != "$expected" ]; then
            echo "SHA-256 mismatch for $url: got $got, expected $expected" >&2
            exit 1
        fi
        mkdir -p "$tmp/extract"
        if [ "$os" = windows ]; then
            if [ -x "/c/Windows/System32/tar.exe" ]; then
                tar_exe="/c/Windows/System32/tar.exe"
            elif command -v bsdtar >/dev/null 2>&1; then
                tar_exe=bsdtar
            else
                echo "bsdtar not found (expected /c/Windows/System32/tar.exe on Windows)" >&2
                exit 1
            fi
            (cd "$tmp/extract" && "$tar_exe" -xf "$(cygpath -w "$archive")" --strip-components=2 \
                '*/lib/onnxruntime.dll' '*/lib/onnxruntime_providers_shared.dll')
        else
            tar -xzf "$archive" -C "$tmp/extract" --strip-components=2 \
                "onnxruntime-linux-x64-${ort_version}/lib/libonnxruntime.so.${ort_version}" \
                "onnxruntime-linux-x64-${ort_version}/lib/libonnxruntime_providers_shared.so"
            cp "$tmp/extract/libonnxruntime.so.${ort_version}" "$tmp/extract/libonnxruntime.so"
        fi
        sums="$cache/SHA256SUMS.tmp.$$"
        : > "$sums"
        for f in $files; do
            found="$tmp/extract/$f"
            if [ ! -s "$found" ]; then
                echo "$f not found in $url" >&2
                exit 1
            fi
            cp "$found" "$cache/$f.tmp.$$"
            mv -f "$cache/$f.tmp.$$" "$cache/$f"
            printf '%s  %s\n' "$(sha256_of "$cache/$f")" "$f" >> "$sums"
        done
        mv -f "$sums" "$cache/SHA256SUMS"
        sums=""
        : > "$cache/.complete"
        rm -rf -- "$tmp"
        trap - EXIT
    fi

    mkdir -p "$dir"
    for f in $files; do
        want=$(cached_sha256 "$f")
        if [ -z "$want" ]; then
            echo "missing checksum for $f in $cache/SHA256SUMS" >&2
            exit 1
        fi
        if [ -s "$dir/$f" ] && [ "$(sha256_of "$dir/$f")" = "$want" ]; then
            continue
        fi
        cp "$cache/$f" "$dir/$f.tmp.$$"
        if [ "$(sha256_of "$dir/$f.tmp.$$")" != "$want" ]; then
            rm -f -- "$dir/$f.tmp.$$"
            echo "SHA-256 mismatch staging $f into $dir" >&2
            exit 1
        fi
        mv -f "$dir/$f.tmp.$$" "$dir/$f"
    done
    abs="$(cd "$dir" && pwd)/$lib"
    if command -v cygpath >/dev/null 2>&1; then
        abs=$(cygpath -w "$abs")
    fi
    printf '%s\n' "$abs"

# Fetch the pinned official OpenVINO EP plugin NuGet package (`Intel.ML.OnnxRuntime.EP.OpenVINO`)
# on the first build, verify its SHA-256, extract the CPU-only plugin/runtime subset into the
# shared user cache (recording SHA-256 in SHA256SUMS, with an SxS manifest listing only the
# shipped DLLs) and copy the files into `dir` when missing or changed.
[private]
[script('sh', '-eu')]
_ort_openvino dir:
    dir="$1"
    sha256_of() {
        if command -v sha256sum >/dev/null 2>&1; then
            out=$(sha256sum "$1") || return 1
        elif command -v shasum >/dev/null 2>&1; then
            out=$(shasum -a 256 "$1") || return 1
        else
            echo "neither sha256sum nor shasum found" >&2
            exit 1
        fi
        printf '%s\n' "${out%% *}"
    }

    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) ;;
        *) echo "the OpenVINO EP plugin package is only staged on Windows" >&2; exit 1 ;;
    esac

    openvino_version={{ quote(openvino_version) }}
    case "$openvino_version" in
        1.9.0) expected="e7ec0477afdece2407141bc6f1e8d7153aea864283c94614ea39b2c4f0e74880" ;;
        *) echo "no pinned checksum for OpenVINO EP ${openvino_version}" >&2; exit 1 ;;
    esac

    dlls="onnxruntime_providers_openvino_plugin.dll openvino.dll openvino_onnx_frontend.dll openvino_ir_frontend.dll openvino_intel_cpu_plugin.dll openvino_auto_plugin.dll openvino_auto_batch_plugin.dll openvino_hetero_plugin.dll tbb12.dll tbbbind_2_5.dll tbbmalloc.dll tbbmalloc_proxy.dll"
    files="$dlls openvino_runtime.manifest third-party-programs.txt"
    cache_root="${VLENY_OPENVINO_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/dlengine/openvino}"
    if command -v cygpath >/dev/null 2>&1; then
        cache_root=$(cygpath -u "$cache_root")
    fi
    cache="${cache_root}/${openvino_version}"

    cached_sha256() {
        awk -v f="$1" '$2 == f { print $1; exit }' "$cache/SHA256SUMS"
    }

    cache_valid() {
        [ -f "$cache/.complete" ] || return 1
        [ -f "$cache/SHA256SUMS" ] || return 1
        for f in $files; do
            [ -s "$cache/$f" ] || return 1
            want=$(cached_sha256 "$f")
            [ -n "$want" ] || return 1
            [ "$(sha256_of "$cache/$f")" = "$want" ] || return 1
        done
    }

    if ! cache_valid; then
        mkdir -p "$cache"
        if [ -x "/c/Windows/System32/tar.exe" ]; then
            tar_exe="/c/Windows/System32/tar.exe"
        elif command -v bsdtar >/dev/null 2>&1; then
            tar_exe=bsdtar
        else
            echo "bsdtar not found (expected /c/Windows/System32/tar.exe on Windows)" >&2
            exit 1
        fi
        tmp="$(mktemp -d "${TMPDIR:-/tmp}/dlengine-openvino.XXXXXX")"
        sums=""
        trap 'rm -rf -- "$tmp"; [ -z "$sums" ] || rm -f -- "$sums"; rm -f -- "$cache"/*.tmp.$$' EXIT
        url="https://api.nuget.org/v3-flatcontainer/intel.ml.onnxruntime.ep.openvino/${openvino_version}/intel.ml.onnxruntime.ep.openvino.${openvino_version}.nupkg"
        archive="$tmp/openvino.nupkg"
        echo "Downloading OpenVINO EP plugin ${openvino_version}: $url"
        curl -fL --retry 3 --retry-delay 2 -o "$archive" "$url"
        got=$(sha256_of "$archive")
        if [ "$got" != "$expected" ]; then
            echo "SHA-256 mismatch for $url: got $got, expected $expected" >&2
            exit 1
        fi
        mkdir -p "$tmp/extract"
        members=""
        for dll in $dlls; do
            members="$members runtimes/win-x64/native/$dll"
        done
        members="$members runtimes/win-x64/native/third-party-programs.txt"
        (cd "$tmp/extract" && "$tar_exe" -xf "$(cygpath -w "$archive")" $members)
        sums="$cache/SHA256SUMS.tmp.$$"
        : > "$sums"
        for dll in $dlls; do
            found="$tmp/extract/runtimes/win-x64/native/$dll"
            if [ ! -s "$found" ]; then
                echo "$dll not found in $url" >&2
                exit 1
            fi
            cp "$found" "$cache/$dll.tmp.$$"
            mv -f "$cache/$dll.tmp.$$" "$cache/$dll"
            printf '%s  %s\n' "$(sha256_of "$cache/$dll")" "$dll" >> "$sums"
        done
        found="$tmp/extract/runtimes/win-x64/native/third-party-programs.txt"
        if [ ! -s "$found" ]; then
            echo "third-party-programs.txt not found in $url" >&2
            exit 1
        fi
        cp "$found" "$cache/third-party-programs.txt.tmp.$$"
        mv -f "$cache/third-party-programs.txt.tmp.$$" "$cache/third-party-programs.txt"
        printf '%s  %s\n' "$(sha256_of "$cache/third-party-programs.txt")" "third-party-programs.txt" >> "$sums"

        # Regenerate the Windows SxS private assembly manifest for the CPU-only subset: the package
        # manifest also lists GPU/NPU DLLs, and a missing listed file fails SxS activation.
        {
            printf '%s\n' '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            printf '%s\n' '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">'
            printf '  <assemblyIdentity type="win32" name="openvino_runtime"\n'
            printf '                    version="%s.0" processorArchitecture="amd64" />\n' "$openvino_version"
            for dll in $dlls; do
                printf '  <file name="%s" />\n' "$dll"
            done
            printf '%s\n' '</assembly>'
        } > "$cache/openvino_runtime.manifest.tmp.$$"
        mv -f "$cache/openvino_runtime.manifest.tmp.$$" "$cache/openvino_runtime.manifest"
        printf '%s  %s\n' "$(sha256_of "$cache/openvino_runtime.manifest")" "openvino_runtime.manifest" >> "$sums"
        mv -f "$sums" "$cache/SHA256SUMS"
        sums=""
        : > "$cache/.complete"
        rm -rf -- "$tmp"
        trap - EXIT
    fi

    mkdir -p "$dir"
    for f in $files; do
        want=$(cached_sha256 "$f")
        if [ -z "$want" ]; then
            echo "missing checksum for $f in $cache/SHA256SUMS" >&2
            exit 1
        fi
        if [ -s "$dir/$f" ] && [ "$(sha256_of "$dir/$f")" = "$want" ]; then
            continue
        fi
        cp "$cache/$f" "$dir/$f.tmp.$$"
        if [ "$(sha256_of "$dir/$f.tmp.$$")" != "$want" ]; then
            rm -f -- "$dir/$f.tmp.$$"
            echo "SHA-256 mismatch staging $f into $dir" >&2
            exit 1
        fi
        mv -f "$dir/$f.tmp.$$" "$dir/$f"
    done
