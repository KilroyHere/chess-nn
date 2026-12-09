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
# The batch moved boxes (each hung until its 2 h cap on a bare `wait`, fixed in 7f6701c), and on the 16 GB
# T4 the ar arms ran one at a time (91f9bfc). pos/s is therefore not comparable across runs: use the
# same-GPU speed check (logs/speed_*.txt, in the card) instead.
L4 = {"device": "NVIDIA L4", "instance_type": "g6.2xlarge"}
T4 = {"device": "Tesla T4", "instance_type": "g4dn.xlarge"}
HW = {"lines_base_s0": L4 | {"concurrent_runs": 2}, "lines_heads2_s0": L4 | {"concurrent_runs": 2},
      "lines_base_s1": T4 | {"concurrent_runs": 2}, "lines_heads2_s1": T4 | {"concurrent_runs": 2},
      "lines_ar2_s0": T4 | {"concurrent_runs": 1}, "lines_ar3_s0": T4 | {"concurrent_runs": 1},
      # ar2_s1 was 3 min from done on the T4 when the spot box was reclaimed; both s1 ar runs reran on an L4.
      "lines_ar2_s1": L4 | {"concurrent_runs": 2}, "lines_ar3_s1": L4 | {"concurrent_runs": 2}}
NOTE = ("Data: data/lichess_l, re-prepared on the box with lines; same positions as data/lichess "
        "train_000/val (logs/data_compare.txt). Hardware differs by run (see perf), so pos/s is not "
        "comparable across arms; the card has a same-GPU speed check.")
over = {n: {"code": {"commit": COMMIT, "code_hash": code_hash}, "perf": HW[n], "notes": NOTE} for n in names}
track.ingest("lines", res, upload="--no-upload" not in sys.argv, overrides=over)
