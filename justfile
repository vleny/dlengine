# dlengine project commands.
#
# Recipes run under sh; on Windows keep Git Bash's sh on PATH. ONNX Runtime DLLs are
# fetched from the pinned official release and placed beside the exe, so only the NVIDIA
# driver, CUDA Toolkit and cuDNN stay host installations.
set shell := ["sh", "-cu"]
set windows-shell := ["sh", "-cu"]
set positional-arguments

version := replace_regex(read('Cargo.toml'), '(?s)^.*?\nversion = "([^"]+)".*$', '$1')
# Supported protocol and Profile versions, shown in every release's notes.
supported_versions := "支持的协议版本：推理协议 v1（dl.engine.v1，protocol_version=1.0，endpoint_version=1）；支持的 Profile 版本：v1.0（yolov8 / yolov11 × classification、detection、segmentation、obb、pose）"
ort_version := "1.32.0"
# CUDA 13 is the default ORT GPU build; set DLENGINE_ORT_CUDA=12 on CUDA 12 hosts.
default_cuda := env('DLENGINE_ORT_CUDA', '13')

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

# Build the release exe into target/release, staging the ONNX Runtime DLLs beside it.
[group('build')]
build cuda=default_cuda: (_ort_dlls "target/release" cuda)
    cargo build --release --locked

# Run a debug build; extra arguments go to dlengine, e.g. `just run --device cpu`.
[group('build')]
[script('sh', '-eu')]
run *args: (_ort_dlls "target/debug" default_cuda)
    cargo run --locked -- "$@"

# Remove Cargo output and dist/; the shared ONNX Runtime cache is kept.
[group('build')]
clean:
    cargo clean
    rm -rf -- dist

# Bundle dlengine.exe and the ONNX Runtime DLLs into dist/. Set vc=1 to also bundle the VC++ runtime DLLs.
[group('release')]
[script('sh', '-eu')]
[windows]
package cuda=default_cuda vc="0": (_ort_dlls "target/release" cuda)
    case "{{ cuda }}" in
        12|13) ;;
        *) echo "unsupported CUDA variant '{{ cuda }}': use 12 or 13" >&2; exit 1 ;;
    esac
    case "{{ vc }}" in
        0|1) ;;
        *) echo "unsupported VC++ runtime option '{{ vc }}': use 0 or 1" >&2; exit 1 ;;
    esac
    cargo build --release --locked

    name="dlengine-{{ version }}-windows-x64-cuda{{ cuda }}"
    stage="dist/${name}"
    rm -rf -- "$stage"
    mkdir -p "$stage"
    cp "target/release/dlengine.exe" "$stage/"
    cp "target/release/onnxruntime.dll" "target/release/onnxruntime_providers_shared.dll" \
        "target/release/onnxruntime_providers_cuda.dll" "$stage/"

    # ONNX Runtime imports the VC++ 143 runtime. By default the host provides it via the
    # Visual C++ Redistributable; `vc=1` ships it app-local from the VS install.
    if [ "{{ vc }}" = "1" ]; then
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
            cp "$crt/$dll" "$stage/$dll"
        done
    fi

    rm -f -- "dist/${name}.zip"
    tar_exe="/c/Windows/System32/tar.exe"
    "$tar_exe" -a -cf "dist/${name}.zip" -C dist "$name"
    echo "dist/${name}.zip"

# Package both CUDA variants and upload them to the GitHub release for v<version>. Set vc=1 to bundle the VC++ runtime DLLs.
[group('release')]
[script('sh', '-eu')]
release vc="0":
    case "{{ vc }}" in
        0|1) ;;
        *) echo "unsupported VC++ runtime option '{{ vc }}': use 0 or 1" >&2; exit 1 ;;
    esac
    tag="v{{ version }}"
    just package 13 "{{ vc }}"
    just package 12 "{{ vc }}"
    (cd dist && sha256sum \
        "dlengine-{{ version }}-windows-x64-cuda13.zip" \
        "dlengine-{{ version }}-windows-x64-cuda12.zip" > SHA256SUMS)
    if ! gh release view "$tag" >/dev/null 2>&1; then
        gh release create "$tag" --draft --verify-tag --title "dlengine {{ version }}" --notes "{{ supported_versions }}" --generate-notes
    fi
    gh release upload "$tag" --clobber \
        dist/SHA256SUMS \
        "dist/dlengine-{{ version }}-windows-x64-cuda13.zip" \
        "dist/dlengine-{{ version }}-windows-x64-cuda12.zip"
    echo "Uploaded assets to release $tag; publish with: gh release edit $tag --draft=false"

# Fetch the pinned official ONNX Runtime GPU zip on the first build, verify its SHA-256,
# extract the three runtime DLLs into the shared user cache and copy them into `dir` when
# changed. Later builds and releases reuse the cache without downloading again.
[private]
[script('sh', '-eu')]
_ort_dlls dir cuda:
    sha256_of() {
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$1" | awk '{print $1}'
        else
            shasum -a 256 "$1" | awk '{print $1}'
        fi
    }

    case "{{ cuda }}" in
        13) expected="caa79b622b24861cfd8f0ad91d3e17eedad7dfc1bb9b23f6bdff70fa5a0f2351" ;;
        12) expected="11b2ee6bc3c25b559503ec52eca14515d6e38dc4c532cc3017644b0f01d83a39" ;;
        *) echo "unsupported CUDA variant '{{ cuda }}': use 12 or 13" >&2; exit 1 ;;
    esac

    version="{{ ort_version }}"
    cache_root="${DLENGINE_ORT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/dlengine/ort}"
    if command -v cygpath >/dev/null 2>&1; then
        cache_root=$(cygpath -u "$cache_root")
    fi
    cache="${cache_root}/cuda{{ cuda }}-${version}"
    if [ ! -f "$cache/.complete" ] || [ ! -s "$cache/onnxruntime.dll" ] || \
        [ ! -s "$cache/onnxruntime_providers_shared.dll" ] || \
        [ ! -s "$cache/onnxruntime_providers_cuda.dll" ]; then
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
        trap 'rm -rf "$tmp"' EXIT
        archive="$tmp/onnxruntime.zip"
        url="https://github.com/microsoft/onnxruntime/releases/download/v${version}/onnxruntime-win-x64-gpu_cuda{{ cuda }}-${version}.zip"
        echo "Downloading ONNX Runtime ${version} (CUDA {{ cuda }}): $url"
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
            --include '*/lib/onnxruntime_providers_cuda.dll'
        for dll in onnxruntime.dll onnxruntime_providers_shared.dll onnxruntime_providers_cuda.dll; do
            found=$(find "$tmp/extract" -type f -name "$dll" | head -n1)
            if [ -z "$found" ]; then
                echo "$dll not found in $url" >&2
                exit 1
            fi
            cp "$found" "$cache/$dll.tmp.$$"
            mv -f "$cache/$dll.tmp.$$" "$cache/$dll"
        done
        : > "$cache/.complete"
        rm -rf "$tmp"
        trap - EXIT
    fi

    want="cuda{{ cuda }}-${version}"
    stamp="{{ dir }}/.dlengine-ort"
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ] && \
        [ -s "{{ dir }}/onnxruntime.dll" ] && \
        [ -s "{{ dir }}/onnxruntime_providers_shared.dll" ] && \
        [ -s "{{ dir }}/onnxruntime_providers_cuda.dll" ]; then
        exit 0
    fi
    mkdir -p "{{ dir }}"
    for dll in onnxruntime.dll onnxruntime_providers_shared.dll onnxruntime_providers_cuda.dll; do
        cp "$cache/$dll" "{{ dir }}/$dll"
    done
    printf '%s\n' "$want" > "$stamp"
