#!/usr/bin/env bash
# Builds the static ONNX Runtime libraries that rclip links on Linux and Windows. On Linux, ort's
# prebuilt ones need glibc 2.38 and, on x86-64, are compiled for AVX2 and crash on older CPUs. This
# build needs only the glibc of the system it runs on, targets the baseline CPU, and still picks the
# fastest kernels the CPU supports at run time. On Windows, ort's prebuilt ones link the C and C++
# runtime from the Visual C++ Redistributable's DLLs, which this build links statically instead.
#
# Usage: scripts/build_onnxruntime.sh <output directory>
# Then build rclip with ORT_LIB_LOCATION=<output directory>.
set -euo pipefail

output=$(realpath -m "$1")
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT
if [[ ${OS:-} == Windows_NT ]]; then
  python=python
  # Visual Studio needs no developer shell; without it, CMake may pick another compiler on PATH, such as MinGW's.
  # The architecture is the one rclip builds for, and the static runtime is what ONNX Runtime's build.py sets with
  # --enable_msvc_static_runtime.
  # On Windows on ARM, CMake doesn't find Visual Studio itself, so it gets the instance's path and version.
  [[ $(rustc -vV) == *"host: aarch64"* ]] && arch=ARM64 || arch=x64
  vswhere() { "C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -property "$1" | tr -d '\r'; }
  instance="$(vswhere installationPath),version=$(vswhere installationVersion)"
  platform=(-G "Visual Studio 17 2022" -A "$arch" "-DCMAKE_GENERATOR_INSTANCE=$instance"
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
    -DONNX_USE_MSVC_STATIC_RUNTIME=ON -Dprotobuf_MSVC_STATIC_RUNTIME=ON -DABSL_MSVC_STATIC_RUNTIME=ON)
else
  python=python3
  platform=(-G Ninja)
fi
"$python" -I "$(dirname "$0")/fetch_onnxruntime_source.py" "$work/source"
# The DISABLE options leave out what rclip's models don't use: traditional ML and text generation
# operators, data types other than dense numeric tensors, models with external data, and GPU
# discovery. The client package build doesn't keep idle threads spinning, as in ort's prebuilt
# ONNX Runtime that rclip links on macOS.
cmake -S "$work/source/cmake" -B "$work/build" "${platform[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -Donnxruntime_BUILD_SHARED_LIB=OFF -Donnxruntime_BUILD_UNIT_TESTS=OFF -Donnxruntime_USE_TELEMETRY=OFF \
  -Donnxruntime_DISABLE_ML_OPS=ON -Donnxruntime_DISABLE_GENERATION_OPS=ON -Donnxruntime_DISABLE_SPARSE_TENSORS=ON \
  -Donnxruntime_DISABLE_OPTIONAL_TYPE=ON -Donnxruntime_DISABLE_FLOAT8_TYPES=ON -Donnxruntime_DISABLE_FLOAT4_TYPES=ON \
  -Donnxruntime_DISABLE_STRING_TYPE=ON -Donnxruntime_DISABLE_EXTERNAL_INITIALIZERS=ON \
  -Donnxruntime_DISABLE_DEVICE_DISCOVERY=ON -Donnxruntime_CLIENT_PACKAGE_BUILD=ON
cmake --build "$work/build" --config Release --parallel
# ort links re2, which the default target doesn't build
cmake --build "$work/build" --config Release --parallel --target re2
mkdir -p "$output"
# ort finds the libraries by their paths in the build directory
(cd "$work/build" && find . \( -name '*.a' -o -name '*.lib' \) -exec cp --parents -t "$output/" {} +)
