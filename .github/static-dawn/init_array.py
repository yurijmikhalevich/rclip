# Lists the static constructors in a PIE binary's .init_array, which run before main.
# Usage: python -I init_array.py <unstripped binary>
import bisect
import subprocess
import sys

binary = sys.argv[1]
sections = subprocess.run(["readelf", "-SW", binary], capture_output=True, text=True, check=True).stdout
fields = next(line for line in sections.splitlines() if " .init_array " in line).split("]", 1)[1].split()
start, size = int(fields[2], 16), int(fields[4], 16)

# in a PIE binary, the entries are R_X86_64_RELATIVE relocations whose addends are the constructors' addresses
targets = []
for line in subprocess.run(["readelf", "-rW", binary], capture_output=True, text=True, check=True).stdout.splitlines():
  parts = line.split()
  if len(parts) >= 4 and parts[2] == "R_X86_64_RELATIVE" and start <= int(parts[0], 16) < start + size:
    targets.append(int(parts[3], 16))

symbols = []
for line in subprocess.run(["nm", "-C", "--defined-only", binary], capture_output=True, text=True, check=True).stdout.splitlines():
  address, kind, name = line.split(" ", 2)
  if kind in "tT":
    symbols.append((int(address, 16), name))
symbols.sort()
addresses = [address for address, _ in symbols]
print(f"{len(targets)} static constructors")
for target in targets:
  index = bisect.bisect_right(addresses, target) - 1
  print(symbols[index][1] if index >= 0 else hex(target))
