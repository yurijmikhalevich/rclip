# gpu-bench

Measures how fast a computer runs the image model of [rclip](https://github.com/yurijmikhalevich/rclip) on its CPU and on its GPU, through each of the GPU backends rclip could use: WebGPU (Dawn), OpenVINO (Intel), and CUDA (NVIDIA). The results help decide how rclip should use GPUs. It doesn't look at your files: it runs the model on generated inputs.

## Running it

Takes about 15 minutes, plus a few minutes for each additional GPU, and downloads rclip's model (352 MB) on the first run.

- **Linux (x86-64):** extract `gpu-bench-linux-x86_64.tar.gz` and run `linux-x86_64/run.sh`.
- **Windows (x86-64):** extract the whole `gpu-bench-windows-x86_64.zip` (right-click it, Extract All) and run `windows-x86_64\run.cmd` from the extracted folder. The programs aren't signed, so Windows may say "Windows protected your PC"; choose "More info", then "Run anyway". To avoid the prompt for every file, unblock the zip before extracting it (right-click it, Properties, Unblock). With Smart App Control on, Windows 11 blocks unsigned programs without offering to run them, so the benchmark can't run there.

Please close other heavy programs while it runs, and send back `results.txt`, which is saved next to the script. The benchmark's folder shows in it as `.` and your home folder as `~`, so it shouldn't contain your user name; have a look before posting it anywhere public.

## What it needs

- **Linux:** glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40, or newer). On an older system, a NAS for example, run it in a container instead; it gives the files it creates back to you when it ends:

  ```sh
  docker run --rm -it --device /dev/dri -e OWNER="$(id -u):$(id -g)" -v "$PWD/linux-x86_64:/bench" ubuntu:24.04 sh -c \
    'apt-get update && apt-get install -y curl mesa-vulkan-drivers intel-opencl-icd && /bench/run.sh; chown -R "$OWNER" /bench'
  ```

  Leave out `--device /dev/dri` if the system has no such folder, as on a NAS without a GPU; the container can't use NVIDIA GPUs.

- About 4 GB of free memory.
- **WebGPU** needs a Vulkan driver on Linux (Mesa's, or NVIDIA's) or any GPU driver on Windows.
- **OpenVINO GPU** needs an Intel GPU and, on Linux, Intel's compute runtime (`intel-opencl-icd`).
- **CUDA** needs an NVIDIA GPU that CUDA 13 supports (GTX 16 or RTX 20 series, or newer), driver 580 or newer, and the CUDA 13 runtime, cuBLAS, cuRAND, and cuDNN 9 libraries installed; on Windows, their folders must be on `PATH`.

A backend it can't use shows as "unavailable" with the reason, which doesn't mean the computer has no GPU. When Dawn, the WebGPU implementation, picks a software renderer (Windows' WARP or Mesa's llvmpipe), as it does when there is no hardware GPU, that is reported but not timed further.

## What it measures

Each program loads the model with ONNX Runtime on the CPU and with one GPU backend, checks that the GPU's results match the CPU's, then times each configuration three times for 10 seconds, taking turns in a different order each round, and reports the median images per second. GPUs are timed at batches of 8, 32, 64, 128, 256, and 512 images, skipping the sizes that would take a GPU over 4 seconds per batch; a batch too large for the GPU's memory shows as failed. On a computer with several GPUs, CUDA and OpenVINO time each of their GPUs, and WebGPU runs again preferring the most power-efficient GPU when Dawn picks a different one for that. WebGPU and the CPU compute in 32-bit floats, OpenVINO's GPU plugin in 16-bit ones by default, and CUDA in TF32, a faster 19-bit format, on RTX 30 and newer; the labels say so. Reading and decoding photos, which rclip also does when indexing, isn't measured.

It also prints, to check what rclip could rely on:

- the adapter Dawn picks when asked for the fastest GPU, the most power-efficient one, and a software renderer, with the type Dawn reports for it;
- which operators of the model ONNX Runtime places on the GPU and which on the CPU;
- the speed of WebGPU on a Dawn device gpu-bench creates itself and hands to ONNX Runtime, with the settings ONNX Runtime gives its own, as rclip could to pick the GPU, next to WebGPU on ONNX Runtime's own device;
- on Windows, the same with shaders compiled by Windows' own FXC instead of DXC, which ships as `dxcompiler.dll`.

## Building

The [workflow](https://github.com/yurijmikhalevich/rclip/blob/bench/gpu-bench/.github/workflows/gpu-bench.yaml) builds both archives with ONNX Runtime from the [`ort`](https://ort.pyke.io) crate's prebuilt binaries, the OpenVINO runtime from its PyPI wheel, on Linux the Vulkan loader from Ubuntu's `libvulkan1`, and on Windows the Visual C++ runtime from Visual Studio, and publishes them with `SHA256SUMS`. gpu-bench is MIT-licensed (`LICENSE`); the `licenses` folder holds the licenses and notices of everything else in the archive.
