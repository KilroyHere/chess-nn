"""Ingest the recur20 + ray20 training runs (four boxes big20_s0a/s0c/s1a/s1c, two registry batches).
Each box's run.json already names its batch and commit; this sorts the runs into the two batches.

    python experiments/ingest_big20.py <dir holding big20_<part>/ result dirs> [--no-upload]
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import track  # noqa: E402

RECUR = ("base20", "heads2_20", "rec2", "recvar", "refine")
src = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as d:
    for box in sorted(src.glob("big20_s[01][ac]")):
        for log in (box / "out").glob("*.log.jsonl"):
            name = log.name[: -len(".log.jsonl")]
            batch = "recur20" if name.rsplit("_s", 1)[0] in RECUR else "ray20"
            for sub in ("out", "logs"):
                (Path(d) / batch / sub).mkdir(parents=True, exist_ok=True)
            for f in (box / "out").glob(f"{name}[._]*"):
                if not f.name.endswith(".ckpt.pt"):
                    shutil.copy(f, Path(d) / batch / "out" / f.name)
            if (box / "logs" / f"{name}.txt").exists():
                shutil.copy(box / "logs" / f"{name}.txt", Path(d) / batch / "logs" / f"{name}.txt")
    note = {"recvar_s0": "First attempt crashed at step 0 (CUDA autocast cache left the core without gradients, "
                         "fixed in ba95095); rerun from scratch on the fixed code."}
    for batch in ("recur20", "ray20"):
        over = {n: {"notes": t} for n, t in note.items()} if batch == "recur20" else None
        track.ingest(batch, Path(d) / batch, upload="--no-upload" not in sys.argv, overrides=over)
