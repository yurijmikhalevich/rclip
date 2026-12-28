#!/usr/bin/env bash
# Prints the licences and notices of everything compiled into the rclip binary, and fails when a
# dependency breaks the distribution policy described in compliance/README.md.
#
# Usage: scripts/third_party_notices.sh [cargo-about options, such as --target <triple>]
# Needs cargo-about and jq.
set -euo pipefail
cd "$(dirname "$0")/.."

# rclip does not ship an HEVC decoder: HEIC images are decoded by a codec provided by the user's system.
if grep -E '^name = "(libde265-sys|libheif-rs|libheif-sys)"$' Cargo.lock >&2; then
  echo "error: Cargo.lock contains an HEVC or HEIF decoder" >&2
  exit 1
fi

# the Rust crates, grouped by licence; fails when a crate needs a licence about.toml doesn't accept
cargo about generate --locked --fail "$@" about.hbs

rule=$(printf '=%.0s' {1..80})
packages=$(cargo metadata --locked --format-version 1)

# Prints a titled section with the contents of the given files.
section() {
  printf '%s\n%s\n%s\n\n' "$rule" "$1" "$rule"
  shift
  for file in "$@"; do
    cat "$file"
    printf '\n\n'
  done
}

# Prints the source directory of a crate, where it keeps the licences of the library it bundles.
crate() {
  jq -r --arg name "$1" '.packages[] | select(.name == $name).manifest_path | sub("[\\\\/]Cargo.toml$"; "")' <<< "$packages" |
    tr -d '\r'
}

# the libraries compiled from sources that the crates above bundle
section "libjpeg-turbo (bundled in turbojpeg-sys)" "$(crate turbojpeg-sys)"/libjpeg-turbo/{LICENSE.md,README.ijg}
section "zlib (bundled in libz-sys)" "$(crate libz-sys)/src/zlib/LICENSE"
section "SQLite (bundled in libsqlite3-sys)" <(echo "SQLite is in the public domain: https://www.sqlite.org/copyright.html")

# the libraries rclip itself brings, whose versions the SBOMs list too
version() {
  jq -r --arg name "$1" '.[] | select(.name == $name).version' compliance/native_components.json | tr -d '\r'
}
libraw=$(version LibRaw)
onnxruntime=$(version onnxruntime)
header=vendor/libraw/libraw/libraw_version.h
submodule=$(sed -nE 's/^#define LIBRAW_(MAJOR|MINOR|PATCH)_VERSION ([0-9]+).*/\2/p' "$header" | paste -sd . -)
if [[ $submodule != "$libraw" ]]; then
  echo "error: vendor/libraw is LibRaw $submodule, but compliance/native_components.json says $libraw" >&2
  exit 1
fi
section "LibRaw $libraw, used under the Common Development and Distribution License 1.0. \
Its source code is at https://github.com/LibRaw/LibRaw/tree/$libraw" \
  vendor/libraw/COPYRIGHT vendor/libraw/LICENSE.CDDL compliance/notices/ADOBE-DNG-PATENT-LICENSE.txt
section "ONNX Runtime $onnxruntime" "compliance/onnxruntime-$onnxruntime"/{LICENSE,ThirdPartyNotices.txt}

# The Linux and Windows binaries index on the GPU through ONNX Runtime's WebGPU execution provider, which runs on Dawn.
# ONNX Runtime's notices cover Dawn, but not the header-only libraries Dawn is compiled with.
if [[ $* != *apple* ]]; then
  section "Vulkan-Headers, Vulkan-Utility-Libraries, and SPIRV-Headers (compiled into Dawn)" compliance/dawn/*
fi
# On Windows, Dawn compiles shaders with Microsoft's DXC, shipped as dxcompiler.dll, and uses DirectX-Headers.
if [[ $* == *windows* ]]; then
  section "DirectXShaderCompiler (dxcompiler.dll) and DirectX-Headers" compliance/dxc/DirectX*
fi
