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
  # Without a generator, CMake picks the newest Visual Studio, which needs no developer shell. The architecture is the
  # one rclip builds for, and the static runtime is what ONNX Runtime's build.py sets with --enable_msvc_static_runtime.
  [[ $(rustc -vV) == *"host: aarch64"* ]] && arch=ARM64 || arch=x64
  platform=(-A "$arch"
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
    -DONNX_USE_MSVC_STATIC_RUNTIME=ON -Dprotobuf_MSVC_STATIC_RUNTIME=ON -DABSL_MSVC_STATIC_RUNTIME=ON)
  # Some of the WebGPU execution provider's code has unused parameters (C4100), which ONNX Runtime treats as errors
  # with /WX. The compiler reads extra options from CL; Git Bash would turn "/wd4100" into a path.
  export CL=-wd4100
else
  # Dawn draws nothing for rclip, so it needs no window system or OpenGL, and it loads Vulkan only when rclip
  # looks for a GPU. Some of the WebGPU execution provider's code has unused parameters, which ONNX Runtime would
  # otherwise treat as errors.
  platform=(-G Ninja --compile-no-warning-as-error
    -DDAWN_USE_X11=OFF -DDAWN_USE_WAYLAND=OFF -DDAWN_ENABLE_OPENGLES=OFF -DDAWN_ENABLE_DESKTOP_GL=OFF)
fi
# ONNX Runtime 1.31.0. Git checks everything it fetches against the commit's hash, and checks the files out as they
# are committed, with LF line endings, on Windows too.
git init -q "$work/source"
git -C "$work/source" config core.autocrlf false
git -C "$work/source" config core.eol lf
for attempt in 1 2 3; do
  git -C "$work/source" fetch -q --depth 1 https://github.com/microsoft/onnxruntime 402979ac1bef89dcd55add41eaa7277c407599eb &&
    break
  [[ $attempt == 3 ]] && exit 1
  sleep 15
done
git -C "$work/source" checkout -q FETCH_HEAD
# The DISABLE options leave out what rclip's models don't use: traditional ML and text generation
# operators, data types other than dense numeric tensors, models with external data, and GPU
# discovery. The client package build doesn't keep idle threads spinning, as in ort's prebuilt
# ONNX Runtime that rclip links on macOS. The WebGPU execution provider, with Dawn linked in, is what rclip's --gpu
# indexes with.
cmake -S "$work/source/cmake" -B "$work/build" "${platform[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -Donnxruntime_BUILD_SHARED_LIB=OFF -Donnxruntime_BUILD_UNIT_TESTS=OFF -Donnxruntime_USE_TELEMETRY=OFF \
  -Donnxruntime_DISABLE_ML_OPS=ON -Donnxruntime_DISABLE_GENERATION_OPS=ON -Donnxruntime_DISABLE_SPARSE_TENSORS=ON \
  -Donnxruntime_DISABLE_OPTIONAL_TYPE=ON -Donnxruntime_DISABLE_FLOAT8_TYPES=ON -Donnxruntime_DISABLE_FLOAT4_TYPES=ON \
  -Donnxruntime_DISABLE_STRING_TYPE=ON -Donnxruntime_DISABLE_EXTERNAL_INITIALIZERS=ON \
  -Donnxruntime_DISABLE_DEVICE_DISCOVERY=ON -Donnxruntime_CLIENT_PACKAGE_BUILD=ON -Donnxruntime_USE_WEBGPU=ON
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
  # In a Visual Studio build, ort looks for utf8_range's libraries in protobuf's Release folder and without their "lib"
  # prefix, and for model_package's in a model_package folder within the Release folder
  for library in utf8_range utf8_validity; do
    cp "$output/_deps/protobuf-build/third_party/utf8_range/Release/lib$library.lib" "$output/_deps/protobuf-build/Release/$library.lib"
  done
  mkdir -p "$output/Release/model_package"
  cp "$output/model_package/Release/model_package.lib" "$output/Release/model_package/"
  # Dawn loads Microsoft's shader compiler, DXC, from next to rclip.exe when --gpu compiles shaders for Direct3D 12
  cp "$work/build/Release/dxcompiler.dll" "$output/"
fi
