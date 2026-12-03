#!/bin/sh
# Runs each gpu-bench in this folder and saves everything it prints to results.txt.
# Downloads rclip's visual model (352 MB) on the first run; each gpu-bench checks its SHA-256.
cd "$(dirname "$0")" || exit 1
if [ ! -f visual.onnx ]; then
  curl -fL -o visual.onnx.part \
    https://huggingface.co/yurijmikhalevich/rclip-models/resolve/17b9d07433aad73f70d338d8a1c7a4cef83887e0/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx &&
    mv visual.onnx.part visual.onnx || exit 1
fi
# Shows this folder as . and the home folder as ~, since either may contain the user name. -u passes each line on at
# once, so that the output shows as it comes.
private() {
  if [ "${#HOME}" -gt 1 ]; then home="s|$HOME|~|g"; else home=; fi
  sed -u "s|$(pwd -P)|.|g; s|$(pwd)|.|g; $home"
}
echo "This takes about 15 minutes, plus a few minutes for each additional GPU. Everything printed is also saved to results.txt."
for provider in webgpu openvino cuda; do
  echo "== $provider"
  "./$provider/gpu-bench" visual.onnx
done 2>&1 | private | tee results.txt
