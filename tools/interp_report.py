"""Tables from tools/interp_study.py's JSON.

    python tools/interp_report.py experiments/interp/study_n9.json > experiments/interp/study_n9_tables.md
"""

import json
import sys

r = json.load(open(sys.argv[1]))
pct = lambda x: f"{100 * x:.1f}%"
P = print

a = r["ablation"]
P(f"# Interpretability study: `{r['model']}`\n")
P(f"Positions: {r['positions']['ablation']} for ablations, {r['positions']['probes']} for probes (80/20 split), "
  f"held-out {r['lens']['positions']} for the lens.\n")
P("## 1. Ablations\n")
P(f"Baseline: agreement with Stockfish's best move {pct(a['baseline']['agreement'])}, cross-entropy to Stockfish's moves {a['baseline']['ce']:.3f}.\n")
P("**Biases removed from every layer**\n")
P("| Removed | Agreement | Cross-entropy |\n|---|---|---|")
for k, v in a["biases"].items():
    P(f"| {k} | {pct(v['agreement'])} | {v['ce']:.3f} |")
heads = sorted(a["heads"], key=lambda x: -x["d_ce"])
P("\n**Heads that matter most (mean-ablated one at a time)**\n")
P("| Layer | Head | Cross-entropy change | Agreement change |\n|---|---|---|---|")
for h in heads[:12]:
    P(f"| {h['layer']} | {h['head']} | {h['d_ce']:+.3f} | {100 * h['d_agreement']:+.1f} pts |")
P("\n**Per layer: largest and median head effect (cross-entropy change)**\n")
P("| Layer | Largest | Median | Heads with effect > 0.02 |\n|---|---|---|---|")
for L in sorted({h["layer"] for h in a["heads"]}):
    ds = sorted(h["d_ce"] for h in a["heads"] if h["layer"] == L)
    P(f"| {L} | {ds[-1]:+.3f} | {ds[len(ds) // 2]:+.3f} | {sum(d > 0.02 for d in ds)} |")

P("\n## 2. Linear probes (layer 0 = embeddings)\n")
s = r["probes"]["scores"]
names = list(s)
P("| Layer | " + " | ".join(names) + " |")
P("|---|" + "---|" * len(names))
for L in range(len(s[names[0]])):
    P(f"| {L} | " + " | ".join(f"{s[n][L]:.2f}" for n in names) + " |")
P(f"\nMetric: {r['probes']['metric']}. Base rates: " + ", ".join(f"{k} {pct(v)}" for k, v in r["probes"]["base_rates"].items()) + ".")

P("\n## 3. Logit lens and tuned lens\n")
P(f"Stockfish's best move is a capture in {pct(r['lens']['stockfish_capture_rate'])} of the held-out positions.\n")
P("| Layer | Capture (logit) | Capture (tuned) | = Stockfish (logit) | = Stockfish (tuned) | = final (logit) | = final (tuned) |\n|---|---|---|---|---|---|---|")
for x in r["lens"]["rows"]:
    l, t = x["logit"], x["tuned"]
    P(f"| {x['layer']} | {pct(l['capture'])} | {pct(t['capture'])} | {pct(l['agree_stockfish'])} | {pct(t['agree_stockfish'])} | {pct(l['agree_final'])} | {pct(t['agree_final'])} |")

P("\n## 4. Last-layer heads\n")
h = r["heads_last_layer"]
P("**What each head attends to, by the piece on the key square (lift = attention share / share of squares)**\n")
P("| Head | Top three by lift | Lift of each |\n|---|---|---|")
for x in h["by_key_kind"]:
    P(f"| {x['head']} | {', '.join(x['top_by_lift'])} | {', '.join(f'{x['lift'][k]:.1f}x' for k in x['top_by_lift'])} |")
P(f"\n**Queen test** ({h['queen_test_positions']} positions where the own queen is on the board and not on d1; attention from own pieces)\n")
P("| Head | To the own queen's square | To d1 | Uniform |\n|---|---|---|---|")
for k, v in h["queen_test"].items():
    P(f"| {k} | {pct(v['to_own_queen'])} | {pct(v['to_d1'])} | {pct(v['uniform'])} |")
P("\n**Reach test: attention to the squares the piece attacks or defends**\n")
P("| Head | On its reach | Chance |\n|---|---|---|")
for k, v in h["reach_test"].items():
    P(f"| {k} | {pct(v['on_own_reach'])} | {pct(v['chance'])} |")

P("\n## Massive activations\n")
P("| Layer | Max abs value | Dimensions over 100x the median dimension | Share of the squared norm in them |\n|---|---|---|---|")
for x in r["massive_activations"]:
    P(f"| {x['layer']} | {x['max_abs']:,.0f} | {x['dims_over_100x_median'] or '-'} | {pct(x['share_of_norm_in_those_dims'])} |")
