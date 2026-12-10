"""Ingest the recur20/ray20 game test (boxes big20g_s0, big20g_s1).

    python experiments/ingest_big20_games.py <dir holding big20g_s0/ and big20g_s1/>
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import track  # noqa: E402

batch = {"base20": "recur20", "refine": "recur20", "ray_bias": "ray20", "ray_keys": "ray20", "ray_nogab": "ray20"}
aliases = {f"{a}_s{s}_ema": (f"{b}.{a}_s{s}", "ema") for a, b in batch.items() for s in (0, 1)}
with tempfile.TemporaryDirectory() as d:
    for f in Path(sys.argv[1]).glob("big20g_s[01]/out/match_*.json"):
        shutil.copy(f, d)
    track.ingest_matches("big20_games", d, aliases)
