"""Same-GPU training speed of each best-line arm, from the batch's speed check (logs/speed_<arm>.txt).

Each arm trained alone for 600 steps on the same GPU. The step lines print a cumulative rate since the
start (compile included), so take the rate between steps 200 and 600: t(it) = it * batch / rate(it).

    python experiments/lines_speed.py <results dir>
"""
import re
import sys
from pathlib import Path

BATCH = 1024
res = Path(sys.argv[1])
gpu = (res / "logs/speed_gpu.txt").read_text().strip().splitlines()[-1] if (res / "logs/speed_gpu.txt").exists() else "?"
rates = {}
for arm in ("base", "heads2", "ar2", "ar3"):
    f = res / f"logs/speed_{arm}.txt"
    pts = {int(m[1]): float(m[2]) for m in re.finditer(r"^step (\d+)/\d+ .* (\d+) pos/s", f.read_text(), re.M)} if f.exists() else {}
    if 200 in pts and 600 in pts:
        t = {k: k * BATCH / pts[k] for k in (200, 600)}
        rates[arm] = 400 * BATCH / (t[600] - t[200])
print(f"GPU: {gpu}")
for arm, r in rates.items():
    print(f"{arm:7s} {r:7.0f} pos/s  {100 * (r / rates['base'] - 1):+6.1f}% vs base" if "base" in rates else f"{arm} {r:.0f}")
