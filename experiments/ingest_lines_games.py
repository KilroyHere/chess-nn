"""Ingest the lines_games matches: EMA weights of the lines batch's runs vs Stockfish 19 at 1320/1600/1900.

    python experiments/ingest_lines_games.py <results dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import track  # noqa: E402

aliases = {f"lines_{a}_s{s}_ema": (f"lines.lines_{a}_s{s}", "ema") for a in ("base", "heads2", "ar2") for s in (0, 1)}
track.ingest_matches("lines_games", sys.argv[1], aliases)
