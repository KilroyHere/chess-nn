"""Breakdowns quoted in experiments/trees/RESULTS_T2.md, and the readable list of checked features.

    PYTHONPATH=. python tools/tree_catalogue_report.py experiments/trees/CATALOGUE.md
"""
import collections, json, sys
import numpy as np
C = json.load(open("experiments/trees/catalogue.json")); rel = set(json.load(open("experiments/trees/t2_relational_trained.json"))["ids"]); f = [e for e in C if e["fresh"]]
def kind(t):
    n = t.rsplit(" ", 2)[0]
    return ("whole board" if n.startswith(("material", "total", "number of pieces", "we can", "they can", "we are")) else "attacker counts" if "attacker" in n else "can move here" if " can " in n and "here" in n and "check" not in n
            else "a kind of piece attacks or defends it" if "attacking or defending" in n else "capture wins material" if "win by" in n else "other")
matters = lambda c: c["testable"] and c["tree says it matters"]
for root in (True, False):
    d = collections.defaultdict(list); [d[kind(c["text"])].append(c["drives"]) for e in f for c in e["conditions"] if c["root"] == root and (c["testable"] if root else matters(c))]
    print("root" if root else "later", {k: (len(v), round(float(np.mean(v)), 2)) for k, v in sorted(d.items(), key=lambda z: -len(z[1]))})
rt = [(e, c) for e in f for c in e["conditions"] if c["root"] and c["testable"]]; print("median tree R2, root drives / does not:", *[round(float(np.median([e["R2"] for e, c in rt if c["drives"] == q])), 2) for q in (True, False)])
r = [c["drives"] for e in C if e["feature"] in rel for c in e["conditions"] if c["root"] and c["testable"]]; print("roots of features that need relational facts:", len(r), round(float(np.mean(r)), 3))
ck = sorted((e for e in C if e["verdict"] == "checked"), key=lambda e: (e["feature"] not in rel, -e["R2"])); L = []
for e in ck:
    w = [k for k in e["path to the highest leaf"] if "stands here" in k or k.startswith(("empty", "our piece here >", "their piece here >"))]
    L.append(f"| {e['feature']} | {'yes' if e['feature'] in rel else ''} | {e['R2']:.2f} | {'; '.join(w)} | " + "; ".join(f"{c['text']} ({c['left after the flip']:.0%} / {c['left after the control']:.0%})" for c in e["conditions"] if matters(c)) + " |")
open(sys.argv[1], "w").write("# Layer-8 features with an explanation that survived targeted edits\n\n" + f"{len(ck)} of 2,048. Made by `tools/tree_catalogue_report.py`; how it was tested: [RESULTS_T2.md](RESULTS_T2.md).\n\n"
    "- **Relational:** the tree loses ≥ 0.2 R² without facts about how pieces relate. These are the ones a random network almost never has.\n- **Piece on the square:** part of the tree, but not tested by edits.\n- **Tested conditions:** in brackets, activation left after breaking the condition / after the control edit.\n"
    "- \"Can move here\" counts are 1 or more when \"> 0.5\"; cheapest attacker is pawn 1, knight and bishop 3, rook 5, queen 9, king 10, none 11.\n\n| Feature | Relational | R² | Piece on the square | Tested conditions |\n|---|---|---|---|---|\n" + "\n".join(L) + "\n"); print(len(ck), "checked,", sum(e["feature"] in rel for e in ck), "relational")
