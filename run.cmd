@echo off
rem Runs each gpu-bench in this folder and saves everything it prints to results.txt.
rem Downloads rclip's visual model (337 MB) on the first run; each gpu-bench checks its SHA-256.
rem The pipe below runs this script again with :all, in a new cmd that can't jump to labels any other way.
if "%~1"==":all" goto all
rem setlocal returns the caller to its folder when the script ends
setlocal
cd /d "%~dp0"
if not exist visual.onnx (
  curl -fL -o visual.onnx.part https://huggingface.co/yurijmikhalevich/rclip-models/resolve/17b9d07433aad73f70d338d8a1c7a4cef83887e0/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx || exit /b 1
  move /y visual.onnx.part visual.onnx > nul || exit /b 1
)
echo This takes about 15 minutes, plus a few minutes for each additional GPU. Everything printed is also saved to results.txt.
if exist results.txt del results.txt
call "%~f0" :all 2>&1 | powershell -NoProfile -Command "$input | ForEach-Object { $_; Add-Content -LiteralPath results.txt -Value $_ -Encoding UTF8 }"
exit /b

:all
for %%p in (webgpu openvino cuda) do (
  echo == %%p
  %%p\gpu-bench.exe visual.onnx
)
exit /b
