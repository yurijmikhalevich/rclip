#!/usr/bin/env bash
# Packages the binary built by `cargo auditable build --release` into dist/: an archive (a zip on
# Windows) with the binary and the notices that must accompany it, a wheel for PyPI, and a CycloneDX
# SBOM. The names of the archive and the SBOM have no version, so that the URLs of the latest
# release's files stay the same.
#
# Usage: release-utils/package.sh <target triple>
# Needs cargo-about, jq, Syft, and Python 3.11 or newer.
set -euo pipefail
cd "$(dirname "$0")/.."

target=$1
name=rclip-$target
binary=target/release/rclip
if [[ $target == *windows* ]]; then
  binary+=.exe
fi

rm -rf "dist/$name"
mkdir -p "dist/$name"
cp "$binary" LICENSE "dist/$name"
if [[ $target == *windows* ]]; then
  # the shader compiler that --gpu needs next to rclip.exe
  cp target/release/dxcompiler.dll "dist/$name"
fi
scripts/third_party_notices.sh --target "$target" > "dist/$name/THIRD_PARTY_NOTICES.txt"

# cargo-auditable embeds the list of crates into the binary; LibRaw and ONNX Runtime aren't crates
syft scan "file:$binary" -o cyclonedx-json |
  jq --slurpfile native compliance/native_components.json '.components += $native[0]' > "dist/$name.cdx.json"
if [[ $target == *windows* ]]; then
  jq --slurpfile dxc compliance/dxc/component.json '.components += $dxc' "dist/$name.cdx.json" > "dist/$name.cdx.json.new"
  mv "dist/$name.cdx.json.new" "dist/$name.cdx.json"
fi
if ! jq -e 'any(.components[]; .name == "rusqlite")' "dist/$name.cdx.json" > /dev/null; then
  echo "error: the SBOM doesn't list the crates compiled into $binary" >&2
  exit 1
fi

python=$(command -v python3 || command -v python)
"$python" -I release-utils/pypi/build_wheel.py "dist/$name" "$target" dist
if [[ $target == *windows* ]]; then
  (cd dist && "$python" -I -m zipfile -c "$name.zip" "$name")
else
  tar -C dist -czf "dist/$name.tar.gz" "$name"
fi
rm -r "dist/${name:?}"
