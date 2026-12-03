@echo off
rem Runs each gpu-bench in this folder and saves everything it prints to results.txt.
rem Downloads rclip's visual model (337 MB) on the first run.
cd /d "%~dp0"
if not exist visual.onnx (
  curl -fL -o visual.onnx.part https://huggingface.co/yurijmikhalevich/rclip-models/resolve/main/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx || exit /b 1
  move /y visual.onnx.part visual.onnx > nul
)
(for %%p in (webgpu openvino cuda) do (
  echo == %%p
  %%p\gpu-bench.exe visual.onnx
)) > results.txt 2>&1
type results.txt
