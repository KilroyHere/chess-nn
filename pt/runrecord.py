"""One registry record per training run.

The same function builds the record on the GPU box at the end of a run (from the run's own log.jsonl)
and when backfilling old runs, so every line of experiments/registry.jsonl has one shape.

Run identity: run_id = "<batch>.<name>". Names end in "_s<seed>" when an arm has several seeds; the arm
is the name without that suffix.
"""
import glob
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 1
ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = ("prep.py", "pt/*.py")


def code_hash(root=ROOT):
    """sha256 over the training code (path + bytes), so runs can be matched to code without git."""
    h = hashlib.sha256()
    for pat in CODE_FILES:
        for p in sorted(root.glob(pat)):
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def fingerprint_bytes(size, head, tail):
    return f"{size}:{hashlib.sha256(head + tail).hexdigest()[:16]}"


def fingerprint(path, n=1 << 20):
    """size + hash of the first and last MiB: cheap enough for 100 GB of shards, and it changes when the content does."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(n)
        f.seek(max(0, size - n))
        tail = f.read(n) if size > n else b""
    return fingerprint_bytes(size, head, tail)


def data_digest(fps):
    """One hash for a set of shard fingerprints ({path: fp})."""
    return hashlib.sha256(json.dumps(sorted(fps.items())).encode()).hexdigest()[:16]


def local_fingerprints(cfg):
    fps = {}
    for g in list(cfg.get("train", [])) + list(cfg.get("val", [])) + [cfg.get("puzzles", "")]:
        for p in sorted(glob.glob(g)) if g else []:
            fps[p] = fingerprint(p)
    return fps


def split_name(name):
    m = re.match(r"^(.*)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def _flat(val, puzzles_rec):
    """First validation set's numbers + puzzle numbers from one eval record (raw or EMA)."""
    out = {}
    if val:
        set_name, v = next(iter(val.items()))
        out["val_set"] = set_name
        for k in ("pol", "acc", "value", "q", "line", "line_acc"):
            if k in v and (k not in ("q", "line", "line_acc") or v[k]):
                out[f"val_{k}"] = round(v[k], 5)
    for k in ("puzzles", "puzzles_q", "puzzle_bands", "puzzle_bands_q"):
        if puzzles_rec.get(k) is not None:
            out[k] = puzzles_rec[k]
    return out


def read_log(path):
    head, evals = None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "config" in r:
            head = r  # a resumed run writes a second header; keep the latest
        else:
            evals.append(r)
    return head, evals


def build(log_path, batch, manifest=None, mtime=None):
    """Registry record from a run's log.jsonl. manifest: what only the box knows (commit, code hash,
    data fingerprints, device, instance type, start time, parent run)."""
    head, evals = read_log(log_path)
    cfg = dict(head["config"])
    name = cfg["name"]
    arm, seed = split_name(name)
    manifest = manifest or {}
    last = evals[-1] if evals else {}
    done = "ema" in last
    fps = manifest.get("data_fingerprints") or {}
    if not mtime:
        mtime = os.path.getmtime(log_path)
    rec = {
        "schema": SCHEMA,
        "run_id": f"{batch}.{name}",
        "batch": batch,
        "name": name,
        "arm": arm,
        "seed": cfg.get("seed", seed) if seed is None else seed,
        "status": "done" if done else "partial",
        "started_utc": manifest.get("started_utc"),
        "finished_utc": manifest.get("finished_utc") or datetime.fromtimestamp(mtime, timezone.utc).isoformat(timespec="seconds"),
        "parent": manifest.get("parent"),
        "code": {"commit": manifest.get("commit"), "code_hash": manifest.get("code_hash")},
        "data": {
            "train": cfg.get("train"),
            "val": cfg.get("val"),
            "train_positions": head.get("train_positions"),
            "digest": data_digest(fps) if fps else None,
            "fingerprints": fps or None,
        },
        "params": head.get("params"),
        "params_play": manifest.get("params_play"),
        "config": cfg,
        "perf": {
            "steps": last.get("step"),
            "seen": last.get("seen"),
            "pos_per_s": round(last["pos_per_s"]) if "pos_per_s" in last else None,
            "elapsed_s": round(last["elapsed_s"]) if "elapsed_s" in last else None,
            "device": manifest.get("device"),
            "instance_type": manifest.get("instance_type"),
            "concurrent_runs": manifest.get("concurrent_runs"),
        },
        "metrics": _flat(last.get("val"), last) if last else {},
        "metrics_ema": _flat(last["ema"].get("val"), last["ema"]) if done else {},
        "val_all": {"raw": last.get("val"), "ema": last.get("ema", {}).get("val")} if last else None,
        "curve": [
            {"seen": e["seen"], **{k: round(v, 4) for k, v in next(iter(e["val"].values())).items() if k in ("pol", "acc")},
             **({"puzzles": e["puzzles"]} if "puzzles" in e else {})}
            for e in evals if e.get("val")
        ],
        "artifacts": manifest.get("artifacts"),
        "notes": manifest.get("notes", ""),
    }
    return rec


def write_on_box(out_dir, name, manifest):
    """Called by pt.train at the end of a run: writes <out>/<name>.run.json next to the weights."""
    batch = manifest.get("batch") or "adhoc"
    manifest = dict(manifest, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    rec = build(f"{out_dir}/{name}.log.jsonl", batch, manifest)
    rec["manifest"] = {k: v for k, v in manifest.items() if k != "data_fingerprints"}
    with open(f"{out_dir}/{name}.run.json", "w") as f:
        json.dump(rec, f, indent=1)
    return rec
