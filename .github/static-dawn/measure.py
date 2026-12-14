# Measures the peak memory and wall time of rclip runs without the GPU, alternating the two binaries each round.
# Usage: python -I measure.py <rclip> <rclip with WebGPU>
#    or: python -I measure.py images <folder> <count>
import ctypes
import os
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib

def write_images(directory, count):
  os.makedirs(directory)

  def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

  for index in range(count):
    rows = b"".join(b"\0" + random.randbytes(224 * 3) for _ in range(224))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    with open(os.path.join(directory, f"{index}.png"), "wb") as file:
      file.write(png)


def run(arguments, cwd):
  """Returns the peak memory in MB and the wall time in seconds."""
  start = time.perf_counter()
  process = subprocess.Popen(arguments, cwd=cwd, env=env, stdout=subprocess.DEVNULL)
  if os.name == "nt":
    process.wait()
    seconds = time.perf_counter() - start

    class Counters(ctypes.Structure):
      _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t)
        for name in ("peak_working_set", "working_set", "a", "b", "c", "d", "pagefile", "peak_pagefile")
      ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    assert ctypes.windll.kernel32.K32GetProcessMemoryInfo(int(process._handle), ctypes.byref(counters), counters.cb)
    peak = counters.peak_working_set / 2**20
    code = process.returncode
  else:
    _, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - start
    process.returncode = code = os.waitstatus_to_exitcode(status)
    peak = usage.ru_maxrss / 2**10
  assert code == 0, f"{arguments} exited with {code}"
  return peak, seconds


if sys.argv[1] == "images":
  write_images(sys.argv[2], int(sys.argv[3]))
  sys.exit()

binaries = {"cpu": os.path.abspath(sys.argv[1]), "webgpu": os.path.abspath(sys.argv[2])}
work = tempfile.mkdtemp()
env = dict(os.environ, RCLIP_DATADIR=os.path.join(work, "data"))
images = os.path.join(work, "indexed")
write_images(images, 20)
# downloads the model and indexes the folder that searches run in
run([binaries["cpu"], "--index-only"], images)
# each build writes its own cache of the text model on its first search
for binary in binaries.values():
  run([binary, "-n", "cat"], images)

results = {}
for round_ in range(5):
  for name in list(binaries) if round_ % 2 == 0 else reversed(binaries):
    # new random images, since rclip reuses the embeddings of images it has indexed before
    fresh = os.path.join(work, f"{round_}-{name}")
    write_images(fresh, 200)
    for command, arguments, cwd in [
      ("--version", ["--version"], images),
      ("-n cat (search)", ["-n", "cat"], images),
      ("--index-only, 200 new images", ["--index-only"], fresh),
    ]:
      results.setdefault((command, name), []).append(run([binaries[name], *arguments], cwd))


def summary(values, unit):
  return f"{statistics.median(values):8.2f} {unit} ({min(values):.2f}–{max(values):.2f})"


for (command, name), runs in results.items():
  peaks, times = zip(*runs)
  print(f"{command:30} {name:7} peak memory {summary(peaks, 'MB')}   time {summary(times, 's')}")
