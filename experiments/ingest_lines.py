"""Ingest the best-line batch (launched just before the registry existed, so its boxes didn't write
run.json). Code: commit 0f53ecd, byte-identical to the batch's code.tgz.

    python experiments/ingest_lines.py <results dir> [--no-upload]
"""
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pt import runrecord  # noqa: E402
from tools import track  # noqa: E402

COMMIT = "0f53ecd9ffca45a2bfc7fa1eef931c2bb6c40b1d"
with tempfile.TemporaryDirectory() as d:
    arch = subprocess.run(["git", "archive", COMMIT, "prep.py", "pt"], check=True, capture_output=True).stdout
    tarfile.open(fileobj=__import__("io").BytesIO(arch)).extractall(d, filter="data")
    code_hash = runrecord.code_hash(Path(d))
res = sys.argv[1]
names = [p.name[: -len(".log.jsonl")] for p in Path(res, "out").glob("*.log.jsonl")]
common = {"code": {"commit": COMMIT, "code_hash": code_hash},
          "perf": {"device": "NVIDIA L4", "instance_type": "g6.2xlarge", "concurrent_runs": 2},
          "notes": "Data: data/lichess_l, re-prepared on the box with lines; same positions as "
                   "data/lichess train_000/val (logs/data_compare.txt). pos/s is with 2 runs sharing the GPU."}
track.ingest("lines", res, upload="--no-upload" not in sys.argv, overrides={n: common for n in names})
