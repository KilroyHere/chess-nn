"""Experiment registry: ingest finished batches, keep S3 run folders, print summaries, build the dashboard.

    python tools/track.py ingest  <batch> <results dir> [--no-upload]   # out/*.log.jsonl -> registry + s3 runs/<run_id>/
    python tools/track.py matches <batch> <results dir>                 # out/match_*.json -> matches.jsonl
    python tools/track.py evals   <batch> <file.json> <eval name>       # {checkpoint: {set: metrics}} -> evals.jsonl
    python tools/track.py table   [batch ...]                           # arms with mean ± sd over seeds
    python tools/track.py dashboard                                     # experiments/dashboard.html
    python tools/track.py check                                         # every batch has a card, every run a batch

Files (all in experiments/, append-or-replace by key, one JSON object per line):
    registry.jsonl  one line per training run, key run_id = "<batch>.<name>" (schema: pt/runrecord.py)
    matches.jsonl   one line per Elo match, key (batch, checkpoint)
    evals.jsonl     one line per (eval, checkpoint) for evaluations run outside training
    cards/<batch>.md  hypothesis, arms, decision rule (written before launch), result and decision (after)
S3: s3://<bucket>/pawn-experiments/runs/<run_id>/ holds config, log, weights (raw + EMA), per-puzzle
results and the stdout log of every run.

AWS credentials come from the usual AWS_* variables.
"""
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pt import runrecord  # noqa: E402

EXP = ROOT / "experiments"
BUCKET, PREFIX = "getkite-943436166711-us-east-1", "pawn-experiments/"
S3_RUNS = f"s3://{BUCKET}/{PREFIX}runs/"


# ---------- jsonl tables ----------
def load(name):
    p = EXP / name
    return [json.loads(line) for line in open(p) if line.strip()] if p.exists() else []


def save(name, rows):
    p = EXP / name
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=False, separators=(",", ":")) + "\n")
    os.replace(tmp, p)


def upsert(name, new, key):
    rows = load(name)
    idx = {key(r): i for i, r in enumerate(rows)}
    for r in new:
        if key(r) in idx:
            old = rows[idx[key(r)]]
            if old.get("notes") and not r.get("notes"):
                r["notes"] = old["notes"]  # hand-written notes survive a re-ingest
            rows[idx[key(r)]] = r
        else:
            idx[key(r)] = len(rows)
            rows.append(r)
    save(name, rows)
    return len(new)


# ---------- ingest ----------
def run_files(out_dir, logs_dir, name):
    files = {}
    for suffix, dest in [(".log.jsonl", "log.jsonl"), (".run.json", "run.json"), (".json", "model.json"),
                         (".safetensors", "model.safetensors"), ("_ema.json", "model_ema.json"),
                         ("_ema.safetensors", "model_ema.safetensors"), (".puzzles.npz", "puzzles.npz"),
                         (".pick", "pick.txt")]:
        p = out_dir / f"{name}{suffix}"
        if p.exists():
            files[dest] = p
    if logs_dir and (logs_dir / f"{name}.txt").exists():
        files["stdout.txt"] = logs_dir / f"{name}.txt"
    return files


def s3_client():
    import boto3

    return boto3.client("s3", region_name="us-east-1")


def upload_run(s3, run_id, files):
    for dest, src in files.items():
        s3.upload_file(str(src), BUCKET, f"{PREFIX}runs/{run_id}/{dest}")


def records_from_dir(batch, res, overrides=None):
    """[(record, files)] for every training log in <res>/out (or <res> itself)."""
    res = Path(res)
    out = res / "out" if (res / "out").is_dir() else res
    logs = res / "logs" if (res / "logs").is_dir() else None
    found = []
    for log in sorted(out.glob("*.log.jsonl")):
        name = log.name[: -len(".log.jsonl")]
        rj = out / f"{name}.run.json"
        if rj.exists():
            rec = json.load(open(rj))
            rec = runrecord.build(log, batch, rec.get("manifest", {}) | {"data_fingerprints": rec["data"].get("fingerprints")})
        else:
            rec = runrecord.build(log, batch, mtime=log.stat().st_mtime)
        for k, v in (overrides or {}).get(name, {}).items():
            if isinstance(v, dict) and isinstance(rec.get(k), dict):
                rec[k].update(v)
            else:
                rec[k] = v
        files = run_files(out, logs, name)
        rec["artifacts"] = {"s3": f"{S3_RUNS}{rec['run_id']}/", "files": sorted(files)}
        found.append((rec, files))
    return found


def ingest(batch, res, upload=True, overrides=None):
    found = records_from_dir(batch, res, overrides)
    if upload and found:
        s3 = s3_client()
        for rec, files in found:
            upload_run(s3, rec["run_id"], files)
            print(f"  uploaded {rec['run_id']}: {', '.join(sorted(files))}")
    n = upsert("registry.jsonl", [r for r, _ in found], key=lambda r: r["run_id"])
    print(f"{batch}: {n} runs in registry ({sum(r['status'] == 'done' for r, _ in found)} done)")
    return [r for r, _ in found]


def checkpoint_run(batch, ckpt, aliases=None):
    """'out/p6_r2_dagger_ema' -> ('<batch>.p6_r2_dagger', 'ema'); aliases maps other names to run ids."""
    base = os.path.basename(ckpt)
    if aliases and base in aliases:
        return aliases[base]
    weights = "ema" if base.endswith("_ema") else "raw"
    return f"{batch}.{base[:-4] if weights == 'ema' else base}", weights


def ingest_matches(batch, res, aliases=None):
    rows = []
    for p in sorted(glob.glob(f"{res}/out/match_*.json") + glob.glob(f"{res}/match_*.json")):
        m = json.load(open(p))
        run_id, weights = checkpoint_run(batch, m["checkpoint"], aliases)
        games = sum(lv["w"] + lv["d"] + lv["l"] for lv in m["levels"])
        rows.append({"batch": batch, "checkpoint": m["checkpoint"], "run_id": run_id, "weights": weights,
                     "use_q": m.get("use_q", False), "elo": m.get("elo"), "games": games,
                     "levels": {str(lv["level"]): [lv["w"], lv["d"], lv["l"]] for lv in m["levels"]},
                     "opponent": "Stockfish 19 UCI_LimitStrength, 50 ms/move", "source": os.path.relpath(p, res)})
    n = upsert("matches.jsonl", rows, key=lambda r: (r["batch"], r["checkpoint"]))
    print(f"{batch}: {n} matches")


def ingest_evals(batch, path, eval_name, aliases=None):
    d = json.load(open(path))
    rows = []
    for ckpt, sets in d.items():
        run_id, weights = checkpoint_run(batch, ckpt, aliases)
        rows.append({"eval": eval_name, "batch": batch, "checkpoint": ckpt, "run_id": run_id, "weights": weights, "sets": sets})
    n = upsert("evals.jsonl", rows, key=lambda r: (r["eval"], r["checkpoint"]))
    print(f"{eval_name}: {n} checkpoints")


# ---------- summaries ----------
def fmt(xs, scale=100, nd=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    m = statistics.mean(xs) * scale
    return f"{m:.{nd}f} ± {statistics.stdev(xs) * scale:.{nd}f}" if len(xs) > 1 else f"{m:.{nd}f}"


def arms(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["batch"], r["arm"]), []).append(r)
    return groups


def table(batches=None):
    rows = [r for r in load("registry.jsonl") if not batches or r["batch"] in batches]
    print("| batch | arm | seeds | positions | params | puzzles (raw) | puzzles (EMA) | val acc (EMA) | val pol (EMA) | pos/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (b, a), rs in arms(rows).items():
        g = lambda key, src="metrics_ema": [r.get(src, {}).get(key) for r in rs]
        pos = rs[0]["config"].get("positions", 0)
        print(f"| {b} | {a} | {len(rs)} | {pos / 1e6:g}M | {rs[0].get('params') or 0:,} | {fmt(g('puzzles', 'metrics'))} | "
              f"{fmt(g('puzzles'))} | {fmt(g('val_acc'))} | {fmt(g('val_pol'), 1, 3)} | "
              f"{fmt([r['perf'].get('pos_per_s') for r in rs], 1, 0)} |")


def check():
    rows, ok = load("registry.jsonl"), True
    cards = {p.stem for p in (EXP / "cards").glob("*.md")}
    for b in sorted({r["batch"] for r in rows}):
        if b not in cards:
            print(f"batch {b} has no card (experiments/cards/{b}.md)")
            ok = False
    ids = {r["run_id"] for r in rows}
    for r in rows:
        if r.get("parent") and r["parent"].split("@")[0] not in ids:
            print(f"{r['run_id']}: parent {r['parent']} not in registry")
            ok = False
    for m in load("matches.jsonl"):
        if m["run_id"] not in ids and not m["run_id"].startswith("external."):
            print(f"match {m['batch']}:{m['checkpoint']} -> unknown run {m['run_id']}")
            ok = False
    print("registry OK" if ok else "registry has problems")
    return ok


def dashboard(out=None):
    """Self-contained HTML; the data is embedded so the page needs no server."""
    slim = []
    for r in load("registry.jsonl"):
        r = dict(r)
        r.pop("val_all", None)
        r["data"] = {k: v for k, v in r["data"].items() if k != "fingerprints"}
        slim.append(r)
    cards = {p.stem: p.read_text() for p in sorted((EXP / "cards").glob("*.md"))}
    data = {"runs": slim, "matches": load("matches.jsonl"), "evals": load("evals.jsonl"), "cards": cards}
    tpl = (ROOT / "tools" / "dashboard_template.html").read_text()
    blob = json.dumps(data, separators=(",", ":")).replace(f"s3://{BUCKET}/{PREFIX}", "s3://…/")  # no bucket name in the page
    html = tpl.replace("/*DATA*/null", blob.replace("</", "<\\/"))
    out = Path(out or EXP / "dashboard.html")
    out.write_text(html)
    print(f"wrote {out} ({len(html) // 1024} KB, {len(slim)} runs)")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "ingest":
        ingest(args[0], args[1], upload="--no-upload" not in args)
    elif cmd == "matches":
        ingest_matches(args[0], args[1])
    elif cmd == "evals":
        ingest_evals(args[0], args[1], args[2])
    elif cmd == "table":
        table(args or None)
    elif cmd == "dashboard":
        dashboard(args[0] if args else None)
    elif cmd == "check":
        sys.exit(0 if check() else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
