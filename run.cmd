@echo off
rem Runs each gpu-bench in this folder and saves everything it prints to results.txt.
rem Downloads rclip's visual model (352 MB) on the first run; each gpu-bench checks its SHA-256.
rem The pipe below runs this script again with :all, in a new cmd that can't jump to labels any other way.
if "%~1"==":all" goto all
rem setlocal returns the caller to its folder when the script ends
setlocal
cd /d "%~dp0"
if not exist webgpu\gpu-bench.exe (
  echo Extract the whole zip first: right-click it, choose Extract All, and run run.cmd in the extracted folder.
  goto end
)
if not exist visual.onnx (
  curl -fL -o visual.onnx.part https://huggingface.co/yurijmikhalevich/rclip-models/resolve/17b9d07433aad73f70d338d8a1c7a4cef83887e0/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx || goto failed
  move /y visual.onnx.part visual.onnx > nul || goto failed
)
echo This takes about 15 minutes, plus a few minutes for each additional GPU. Everything printed is also saved to results.txt.
if exist results.txt del results.txt
rem UTF-8, so that PowerShell reads GPU names as gpu-bench prints them; the console's code page is restored at the end
for /f "tokens=2 delims=:." %%c in ('chcp') do set "CODEPAGE=%%c"
chcp 65001 > nul
rem shows this folder as . and the user's folder as ~, since either may contain the user name
set "BENCH_FOLDER=%~dp0"
call "%~f0" :all 2>&1 | powershell -NoProfile -Command "$bench = [regex]::Escape($env:BENCH_FOLDER.TrimEnd('\')); $user = [regex]::Escape($env:USERPROFILE); $input | ForEach-Object { $line = $_ -replace $bench, '.' -replace $user, '~'; $line; Add-Content -LiteralPath results.txt -Value $line -Encoding UTF8 }"
goto end

:failed
echo Downloading the model failed.
:end
if defined CODEPAGE chcp %CODEPAGE% > nul
rem keeps the window open when run.cmd was double-clicked
if not defined CI pause
exit /b

:all
for %%p in (webgpu openvino cuda) do (
  echo == %%p
  %%p\gpu-bench.exe visual.onnx
)
exit /b
