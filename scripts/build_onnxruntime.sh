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
  # Without a generator, CMake picks the newest Visual Studio, which needs no developer shell. The architecture is the
  # one rclip builds for, and the static runtime is what ONNX Runtime's build.py sets with --enable_msvc_static_runtime.
  [[ $(rustc -vV) == *"host: aarch64"* ]] && arch=ARM64 || arch=x64
  platform=(-A "$arch"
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
# ort links re2, which the default target doesn't build. Visual Studio's solution leaves it out, so MSBuild builds its
# project there.
if [[ ${OS:-} == Windows_NT ]]; then
  msbuild=$("C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' \
    -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | tr -d '\r' | head -n 1)
  "$msbuild" "$work/build/_deps/re2-build/re2.vcxproj" -p:Configuration=Release -m
else
  cmake --build "$work/build" --target re2
fi
mkdir -p "$output"
# ort finds the libraries by their paths in the build directory
(cd "$work/build" && find . \( -name '*.a' -o -name '*.lib' \) -exec cp --parents -t "$output/" {} +)
if [[ ${OS:-} == Windows_NT ]]; then
  # ort looks for protobuf's utf8_range libraries under protobuf's Release folder rather than in their own, and then in
  # protobuf's Release folder itself
  protobuf=$output/_deps/protobuf-build
  cp "$protobuf"/third_party/utf8_range/Release/*.lib "$protobuf/Release/"
fi
