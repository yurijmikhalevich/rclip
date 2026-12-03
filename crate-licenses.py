"""Copies the license files of the crates gpu-bench is built from for a target into a folder.
Usage: crate-licenses.py <folder> <target triple>"""

import json
import pathlib
import shutil
import subprocess
import sys

out = pathlib.Path(sys.argv[1])
metadata = json.loads(
  subprocess.check_output(
    ["cargo", "metadata", "--format-version", "1", "--locked", "--all-features", "--filter-platform", sys.argv[2]]
  )
)
resolved = {node["id"] for node in metadata["resolve"]["nodes"]}
index = []
for package in metadata["packages"]:
  if package["id"] not in resolved or package["source"] is None:
    continue
  name = f"{package['name']}-{package['version']}"
  folder = pathlib.Path(package["manifest_path"]).parent
  prefixes = ("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE")
  files = [file for file in folder.iterdir() if file.is_file() and file.name.upper().startswith(prefixes)]
  index.append(f"{name}: {package['license']}" + ("" if files else " (the crate has no license file)"))
  for file in files:
    (out / name).mkdir(parents=True, exist_ok=True)
    shutil.copy(file, out / name / file.name)
(out / "README.txt").write_text(
  "The Rust crates compiled into gpu-bench, with their licenses; each folder holds a crate's license files.\n\n"
  + "\n".join(sorted(index))
  + "\n"
)
