#!/bin/zsh
set -eu
{
date -u
sw_vers
uname -m
sysctl hw.memsize machdep.cpu.brand_string hw.ncpu
system_profiler SPDisplaysDataType | grep -E 'Chipset Model|Total Number of Cores|Metal Support'
memory_pressure -Q
sysctl vm.swapusage
df -h .
.venv/bin/python -V
uv --version
.venv/bin/python - <<'PY'
import torch,psutil,platform,sys
print(sys.version,platform.machine())
print(psutil.virtual_memory())
print(torch.backends.mps.is_available(),torch.mps.recommended_max_memory())
print(torch.ones(1,dtype=torch.bfloat16,device='mps'))
PY
} > environment/hardware.txt
uv pip freeze >environment/packages.txt
