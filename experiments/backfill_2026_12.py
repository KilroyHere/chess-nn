"""One-off: put every run from Phases 1-6 (Dec 2026) into the registry and the S3 runs/ layout.

Kept for provenance. Sources are the results tarballs each batch's GPU box uploaded, extracted locally.
Facts the logs don't carry (parent checkpoints, instance types, data fingerprints) are filled in here.

    python experiments/backfill_2026_12.py <results root> [--no-upload]
"""
import fnmatch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pt import runrecord  # noqa: E402
from tools import track  # noqa: E402

RES = Path(sys.argv[1])
UPLOAD = "--no-upload" not in sys.argv

# batch -> (results dir, runs to take from it (None = all), instance type, concurrent runs)
# The last field is the S3 folder whose code.tgz the runs used (each batch shipped its own code).
BATCHES = [
    ("phase1", "phase1", None, "g6.2xlarge", 1, "phase1"),
    ("phase2", "phase23", None, "g6.xlarge", 1, "phase23"),
    ("phase3", "p3", ["p3_q20", "p3_avonly20"], "g6.2xlarge", 1, "phase3"),
    ("phase3", "r1", ["p3_avmix40"], None, 1, "phase6r1"),  # interrupted in phase 3, finished on the round-1 box
    ("phase4", "p4", None, "g6.2xlarge", 1, "phase4"),
    ("phase6r1", "r1", ["p6_r1_control", "p6_r1_dagger"], None, 1, "phase6r1"),
    ("phase6r2", "r2final", None, None, 1, "phase6r2"),
]
# Fine-tunes: --init path -> the run (and weights) it held. models/p4_final = phase 4's EMA weights.
PARENTS = {
    "data/models/p4_final": "phase4.p4_full@ema",
    "data/models/r1_control": "phase6r1.p6_r1_control@raw",  # pick: raw beat EMA on puzzles
    "data/models/r1_dagger": "phase6r1.p6_r1_dagger@ema",
}
NOTES = {  # batch-level facts live in the batch's card
    "phase3.p3_avmix40": "Resumed from its step-30000 checkpoint on the phase 6 round-1 box after a spot reclaim.",
    "phase4.p4_full": "Released as pawn-p4 (EMA weights).",
    "phase6r2.p6_r2_dagger": "Released as pawn-dagger (EMA weights).",
}


def s3_fingerprints(s3, patterns, listing):
    fps = {}
    for pat in patterns:
        key_pat = track.PREFIX + pat
        for key, size in listing.items():
            if fnmatch.fnmatchcase(key, key_pat):
                n = 1 << 20
                head = s3.get_object(Bucket=track.BUCKET, Key=key, Range=f"bytes=0-{n - 1}")["Body"].read()
                tail = s3.get_object(Bucket=track.BUCKET, Key=key, Range=f"bytes={size - n}-{size - 1}")["Body"].read() if size > n else b""
                fps[key[len(track.PREFIX):]] = runrecord.fingerprint_bytes(size, head, tail)
    return fps


def code_hash_of(s3, folder, cache={}):
    """runrecord.code_hash of the code.tgz a batch shipped, so old runs are comparable with new ones."""
    import io
    import tarfile
    import tempfile

    if folder not in cache:
        body = s3.get_object(Bucket=track.BUCKET, Key=f"{track.PREFIX}{folder}/code.tgz")["Body"].read()
        with tempfile.TemporaryDirectory() as d:
            tarfile.open(fileobj=io.BytesIO(body)).extractall(d, filter="data")
            cache[folder] = runrecord.code_hash(Path(d))
    return cache[folder]


def main():
    s3 = track.s3_client()
    listing = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=track.BUCKET, Prefix=track.PREFIX + "data/"):
        listing.update({o["Key"]: o["Size"] for o in page.get("Contents", [])})
    puzzles_fp = runrecord.fingerprint(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].endswith(".csv") else None
    fp_cache = {}
    all_recs = []
    for batch, sub, names, itype, conc, code_folder in BATCHES:
        found = track.records_from_dir(batch, RES / sub)
        for rec, files in found:
            if names and rec["name"] not in names:
                continue
            cfg = rec["config"]
            pats = tuple(cfg.get("train", []) + cfg.get("val", []))
            if pats not in fp_cache:
                fp_cache[pats] = s3_fingerprints(s3, pats, listing)
            fps = dict(fp_cache[pats])
            if puzzles_fp:
                fps[cfg.get("puzzles", "data/puzzles.csv")] = puzzles_fp
            rec["data"]["fingerprints"] = fps or None
            rec["data"]["digest"] = runrecord.data_digest(fps) if fps else None
            rec["parent"] = PARENTS.get(cfg.get("init"))
            rec["perf"].update(device="NVIDIA L4", instance_type=itype, concurrent_runs=conc)
            rec["code"] = {"commit": None, "code_hash": code_hash_of(s3, code_folder),  # pre-git: the batch's own code.tgz
                           "code_tgz": f"s3://{track.BUCKET}/{track.PREFIX}{code_folder}/code.tgz"}
            rec["notes"] = NOTES.get(rec["run_id"], "")
            rec["backfilled"] = True
            if UPLOAD:
                track.upload_run(s3, rec["run_id"], files)
                print(f"  uploaded {rec['run_id']} ({len(files)} files)")
            all_recs.append(rec)
    track.upsert("registry.jsonl", all_recs, key=lambda r: r["run_id"])
    print(f"{len(all_recs)} runs backfilled")

    # Elo matches (all played in the round-2 batch, which re-matched every phase 6 model) and the cross-evaluation.
    aliases = {"p4_final": ("phase4.p4_full", "ema"), "r1_control": ("phase6r1.p6_r1_control", "raw"),
               "r1_dagger": ("phase6r1.p6_r1_dagger", "ema"), "released": ("external.pawn_released_180m", "raw")}
    track.ingest_matches("phase6r2", RES / "r2final", aliases)
    track.ingest_evals("phase6r2", RES / "r2final/out/cross_eval.json", "phase6_cross_eval", aliases)


if __name__ == "__main__":
    main()
