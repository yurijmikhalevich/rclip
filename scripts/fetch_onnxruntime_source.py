"""Downloads the ONNX Runtime 1.31.0 sources from Software Heritage and verifies every file.

microsoft/onnxruntime has been private since 2026-11-17, so the sources come from the archive of its
v1.31.0 tag (revision 402979ac1bef89dcd55add41eaa7277c407599eb, archived on 2026-11-14)."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request

VAULT = "https://archive.softwareheritage.org/api/1/vault/flat/swh:1:dir:6ebffa882d87ca25e05568f369892e4036124e14/"
# the git tree hash of the archived directory, in which the three submodules the build doesn't use are empty directories
TREE_HASH = "9d3f9620881393cfc9c233a8a09d9ff12c0b9629"


def blob(data: bytes) -> bytes:
  return hashlib.sha1(b"blob %d\0" % len(data) + data).digest()


def tree(entries: dict) -> bytes:
  rows = []
  for name, entry in entries.items():
    mode, digest = (b"40000", tree(entry)) if isinstance(entry, dict) else entry
    # git sorts directories as if their names ended with a slash
    rows.append((name.encode() + (b"/" if mode == b"40000" else b""), mode, name.encode(), digest))
  body = b"".join(mode + b" " + name + b"\0" + digest for _, mode, name, digest in sorted(rows))
  return hashlib.sha1(b"tree %d\0" % len(body) + body).digest()


def call(method: str) -> dict:
  return json.load(urllib.request.urlopen(urllib.request.Request(VAULT, method=method), timeout=120))


destination = sys.argv[1]
status = call("POST")
while status["status"] not in ("done", "failed"):
  print("waiting for the archive:", status["status"], flush=True)
  time.sleep(15)
  status = call("GET")
assert status["status"] == "done", status
os.makedirs(destination)
archive = destination + ".tar.gz"
# RHEL 8's curl has no --retry-all-errors, so this retries every error, such as a dropped connection; -C - resumes
for _ in range(5):
  if subprocess.run(["curl", "-sSfL", "-C", "-", "-o", archive, status["fetch_url"]]).returncode == 0:
    break
  time.sleep(15)
else:
  sys.exit("couldn't download the ONNX Runtime sources")
# The sources are verified in the archive rather than on disk, where Windows keeps neither executable bits nor,
# without the privilege to create them, symbolic links.
with tarfile.open(archive) as source:
  members, root = [], {}
  for member in source:
    # the archive's top folder is named after the archived directory's SWHID, which isn't a valid name on Windows
    member.name = member.name.partition("/")[2].rstrip("/")
    if not member.name:
      continue
    *folders, name = member.name.split("/")
    entries = root
    for folder in folders:
      entries = entries.setdefault(folder, {})
    if member.isdir():
      entries.setdefault(name, {})
    elif member.issym():
      entries[name] = (b"120000", blob(member.linkname.encode()))
    elif member.isfile():
      entries[name] = (b"100755" if member.mode & 0o111 else b"100644", blob(source.extractfile(member).read()))
    else:
      sys.exit(f"unexpected entry in the ONNX Runtime sources: {member.name}")
    members.append(member)
  # the hash covers one entry per path, but extraction writes them all
  assert len({member.name for member in members}) == len(members), "the ONNX Runtime sources repeat a path"
  actual = tree(root).hex()
  assert actual == TREE_HASH, f"the sources hash to {actual}, expected {TREE_HASH}"
  source.extractall(destination, members)
print("verified the ONNX Runtime sources:", actual)
