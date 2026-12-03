# gpu-bench

Measures how fast a computer runs the image model of [rclip](https://github.com/yurijmikhalevich/rclip) on its CPU and on its GPU, through each of the GPU backends rclip could use: WebGPU (Dawn), OpenVINO (Intel), and CUDA (NVIDIA). The results help decide how rclip should use GPUs. It doesn't look at your files: it runs the model on generated inputs.

## Running it

Takes about 15 minutes, plus a few minutes for each additional GPU, and downloads rclip's model (337 MB) on the first run.

- **Linux (x86-64):** extract `gpu-bench-linux-x86_64.tar.gz` and run `linux-x86_64/run.sh`.
- **Windows (x86-64):** extract `gpu-bench-windows-x86_64.zip` and run `windows-x86_64\run.cmd`. The programs aren't signed, so Windows may say "Windows protected your PC"; choose "More info", then "Run anyway". To avoid the prompt for every file, unblock the zip before extracting it (right-click it, Properties, Unblock).

Please close other heavy programs while it runs, and send back `results.txt`, which is saved next to the script. Paths in it start from the script's folder or `~`, so it shouldn't contain your user name; have a look before posting it anywhere public.

## What it needs

- **Linux:** glibc 2.38 or newer (Ubuntu 24.04, Debian 13, Fedora 39, or newer). On an older system, a NAS for example, run it in a container instead:

  ```sh
  docker run --rm -it --device /dev/dri -v "$PWD/linux-x86_64:/bench" ubuntu:24.04 sh -c \
    'apt-get update && apt-get install -y curl mesa-vulkan-drivers intel-opencl-icd && /bench/run.sh'
  ```

- About 4 GB of free memory.
- **WebGPU** needs a Vulkan driver on Linux (Mesa's, or NVIDIA's) or any GPU driver on Windows.
- **OpenVINO GPU** needs an Intel GPU and, on Linux, Intel's compute runtime (`intel-opencl-icd`).
- **CUDA** needs an NVIDIA GPU with a recent driver and the CUDA 13 runtime libraries installed.

A backend it can't use shows as "unavailable" with the reason, which doesn't mean the computer has no GPU. A GPU backend more than four times slower than the CPU, such as a software renderer used when there is no GPU, is reported but not timed further.

## What it measures

Each program loads the model with ONNX Runtime on the CPU and with one GPU backend, checks that the GPU's results match the CPU's, then times each configuration three times for at least 10 seconds, taking turns, and reports the median images per second. GPUs are timed at batches of 8, 32, 64, 128, 256, and 512 images; a batch too large for the GPU's memory shows as failed. On a computer with several GPUs, CUDA and OpenVINO time each of their GPUs, and WebGPU runs once preferring the fastest GPU and once preferring the most power-efficient one, since it can't pick a GPU directly. Reading and decoding photos, which rclip also does when indexing, isn't measured.

## Building

The [workflow](.github/workflows/gpu-bench.yaml) builds both archives with ONNX Runtime from the [`ort`](https://ort.pyke.io) crate's prebuilt binaries, the OpenVINO runtime from its PyPI wheel, and on Linux the Vulkan loader from Ubuntu's `libvulkan1`, and publishes them with `SHA256SUMS`.
