"""Summarise pt.train logs: final metrics per run, grouped by config across seeds."""
import glob, json, sys, collections, re
import numpy as np
rows = collections.defaultdict(list)
for p in sorted(glob.glob(sys.argv[1] + "/*.log.jsonl")):
    recs = [json.loads(l) for l in open(p)]
    fin = [r for r in recs if "ema" in r]
    if not fin: continue
    f = fin[-1]; cfg = re.sub(r"_s\d+$", "", p.split("/")[-1].replace(".log.jsonl", ""))
    v = next(iter(f["val"].values()))
    rows[cfg].append(dict(params=recs[0]["params"], puz=f["puzzles"], puz_ema=f["ema"]["puzzles"], acc=v["acc"], pol=v["pol"],
                          puz_q=f.get("puzzles_q"), sps=f["pos_per_s"]))
print(f"{'config':12s} {'n':>2s} {'params':>8s} {'puzzles':>16s} {'puzzles(EMA)':>16s} {'val acc':>8s} {'val pol':>8s}")
base = None
for k, rs in rows.items():
    pz = np.array([r["puz"] for r in rs]); pe = np.array([r["puz_ema"] for r in rs])
    print(f"{k:12s} {len(rs):2d} {rs[0]['params']:8,d} {pz.mean()*100:6.2f} ±{pz.std()*100:4.2f} {str([round(float(x)*100,1) for x in pz]):>10s}"
          f" {pe.mean()*100:6.2f} {np.mean([r['acc'] for r in rs])*100:8.2f} {np.mean([r['pol'] for r in rs]):8.4f}"
          + (f"  q-play {np.mean([r['puz_q'] for r in rs])*100:.2f}" if rs[0]["puz_q"] is not None else ""))
