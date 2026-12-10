"""Ingest raystack20 and ray180 (training runs and their game tests).

    python experiments/ingest_ray2.py <dir holding raystack20/, ray180/, ray2g_stack/, ray2g_full/> [--no-upload]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import track  # noqa: E402

src, up = Path(sys.argv[1]), "--no-upload" not in sys.argv
for batch in ("raystack20", "ray180"):
    if (src / batch / "out").is_dir():
        track.ingest(batch, src / batch, upload=up)
aliases = {f"ray_stack_s{s}_ema": (f"raystack20.ray_stack_s{s}", "ema") for s in (0, 1)}
aliases["p4_final"] = ("phase4.p4_full", "ema")  # Phase 4 picked its EMA weights
log = src / "ray180" / "out" / "keys180.log.jsonl"
if log.exists():  # keys180_final = raw or EMA weights, whichever scored higher on puzzles (as in Phase 4)
    last = [json.loads(x) for x in open(log)][-1]
    aliases["keys180_final"] = ("ray180.keys180", "ema" if last["ema"]["puzzles"] > last["puzzles"] else "raw")
with tempfile.TemporaryDirectory() as d:
    for f in src.glob("ray2g_*/out/match_*.json"):
        shutil.copy(f, d)
    track.ingest_matches("ray2_games", d, aliases)
