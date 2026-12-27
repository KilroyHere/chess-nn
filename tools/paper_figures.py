"""Figures for experiments/interp/paper/PAPER.md, drawn from the result files (no numbers typed here). Needs only python-chess.

    PYTHONPATH=. python tools/paper_figures.py
"""
import json
import chess, chess.svg
R, OUT = "experiments/interp/", "experiments/interp/paper/"; J = lambda f: json.load(open(R + f + ".json"))
INK, SOFT, GRID, BASE = "var(--ink,#191919)", "var(--soft,#666666)", "var(--grid,#e7e7e7)", "var(--base,#c2c2c2)"; C = ["var(--s1,#257de0)", "var(--s2,#f47230)", "var(--s3,#00b894)"]; GREY = "var(--s0,#9a9a9a)"; SURF = "var(--surf,#ffffff)"
def T(x, y, s, a="start", c=INK, z=13, w=400): return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{a}" fill="{c}" font-size="{z}" font-weight="{w}">{s}</text>'
def L(x1, y1, x2, y2, c=GRID, w=1): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>'
def save(n, w, h, body, alt): open(f"{OUT}{n}.svg", "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{alt}" font-family="Inter,system-ui,sans-serif"><rect width="{w}" height="{h}" fill="{SURF}"/>{body}</svg>\n')
def dot(x, y, c, tip): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="{SURF}" stroke-width="2"><title>{tip}</title></circle>'
def bar(x, y, w, h, c, tip): r = min(4, w / 2); return f'<path d="M{x:.1f} {y:.1f}h{max(w-r,0):.1f}a{r} {r} 0 0 1 {r} {r}v{h-2*r:.1f}a{r} {r} 0 0 1 -{r} {r}h-{max(w-r,0):.1f}z" fill="{c}"><title>{tip}</title></path>'
def whisk(x1, x2, y): return L(x1, y, x2, y, INK, 1.2) + L(x1, y - 3, x1, y + 3, INK, 1.2) + L(x2, y - 3, x2, y + 3, INK, 1.2)

# 1. an example position and its edit
ex = next(d for d in map(json.loads, open(R + "deeper_twins.jsonl")) if d["fen"].startswith("1k1r4/1p6/p3p3/8/3q4/8/PP4P1/K3Q2R")); sq = lambda m: (m // 64, m % 64); A = chess.svg.Arrow
def board(f, arrows, fill): return chess.svg.board(chess.Board(f), size=330, coordinates=True, arrows=arrows, fill=fill, colors={"square light": "#f0ede6", "square dark": "#b9c3cf", "margin": "#4a5563"})
place = lambda s, x, i: s.replace("<svg ", f'<svg x="{x}" y="34" ', 1).replace('id="', f'id="b{i}-').replace('href="#', f'href="#b{i}-')
M, Tw, Rp = sq(ex["M"]), sq(ex["T"]), sq(ex["R"]); d1 = {Rp[1]: "#e0115f99"}
save("fig1_example", 700, 420, T(0, 20, "Original: the reply works", w=600) + T(362, 20, "Edited: one pawn blocks the file", w=600) + place(board(ex["fen"], [A(*M, color="#257de0dd"), A(*Tw, color="#6a6a6acc"), A(*Rp, color="#e0115fdd")], d1), 0, 1) + place(board(ex["rescue"], [A(*M, color="#257de0dd"), A(*Tw, color="#6a6a6acc")], {}), 362, 2)
     + T(0, 386, "Blue: the punished move Qxe6. Grey: its twin Qc3. Red: the reply ...Qd1+,", c=SOFT) + T(0, 404, "which mates next move because the queen no longer guards the back rank.", c=SOFT), "Two chess boards: the original position, where Qxe6 allows Qd1 check and mate, and an edited one where a pawn on d3 blocks the file")

# 2. the circuit along the layers
x0, cw = 150, 41; b = "".join(T(x0 + cw * (i + .5), 18, str(i + 1), "middle", SOFT) for i in range(13)) + T(0, 18, "Layer (9M model)", c=SOFT); rows = [("1 See the attacker", 1, 7, C[0], "5 heads, on the reply's landing square, look along attacks"), ("2 Mark the danger", 4, 7, C[1], "MLPs, same square"), ("3 Read the mark", 8, 13, C[2], "7 heads, on each square a move could land on"), ("4 Judge", 11, 13, GREY, "MLPs, on that square")]
for k, (n, a, z, c, t) in enumerate(rows): y = 32 + k * 50; b += T(0, y + 20, n, w=600) + f'<rect x="{x0+cw*(a-1)+1}" y="{y+4}" width="{cw*(z-a+1)-2}" height="22" rx="4" fill="{c}"/>' + T(x0 + cw * (a - 1) + 1 if a < 8 else x0 + cw * z, y + 41, t, "start" if a < 8 else "end", SOFT, 12)
save("fig2_circuit", 690, 236, b, "The four steps of the reply circuit by layer")

# 3. where the danger sits, by layer
r = J("reply_strict_n9")["share of M's rise undone by the original residual"]; ls = [int(k.split()[-1]) for k in r]; X = lambda l: 60 + (l - 3) / 8 * 440; Y = lambda v: 250 - (v + .1) / 1.4 * 220; b = ""
for v in (0, .25, .5, .75, 1, 1.25): b += L(60, Y(v), 500, Y(v), BASE if v == 0 else GRID) + T(52, Y(v) + 4, f"{v:.0%}", "end", SOFT, 12)
for l in ls: b += T(X(l), 272, f"after {l}", "middle", SOFT, 12)
for k, n, c in (("R to", "square where the reply lands", C[0]), ("M to", "square where our move lands", C[1]), ("matched bystanders", "two unrelated squares", GREY)):
    v = [r[f"after layer {l}"][k] for l in ls]; b += "".join(f'<line x1="{X(l):.1f}" x2="{X(l):.1f}" y1="{Y(q[1]):.1f}" y2="{Y(min(q[2],1.3)):.1f}" stroke="{c}" stroke-width="1.2" opacity=".55"/>' for l, q in zip(ls, v)) + f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{X(l):.1f},{Y(q[0]):.1f}" for l, q in zip(ls, v))}"/>' + "".join(dot(X(l), Y(q[0]), c, f"{n}, after layer {l}: {q[0]:.0%} ({q[1]:.0%} to {q[2]:.0%})") for l, q in zip(ls, v))
    yl = Y(v[-1][0]) + (4 if k != "matched bystanders" else 6); b += T(512, yl, {"R to": "reply lands here", "M to": "our move lands here"}.get(k, "two unrelated squares"), w=600 if k != "matched bystanders" else 400, z=12.5, c=INK if k != "matched bystanders" else SOFT)
save("fig3_where", 690, 284, b, "Share of the move's rise undone by restoring one square, by layer: the reply's landing square peaks after layer 7, then our move's landing square takes over")

# 4. how few parts are enough
rc = {m: J(f"reply_circuit_{m}") for m in ("n9", "l1long")}; keys = [("1 writers at R-to (share of the R-to effect)", "Writing the danger (63 parts in the 9M)", 12), ("2 movers R-to -> M's squares (share of all edges)", "Carrying it (208 connections in the 9M)", 8)]; b = ""
for p, (k, t, kr) in enumerate(keys):
    ox = 46 + p * 345; X = lambda n: ox + (0 if n == 1 else [1, 2, 4, 6, 8, 12, 16, 24].index(n)) / 7 * 270; Y = lambda v: 262 - v / 1.4 * 206; b += T(ox, 38, t, w=600)
    for v in (0, .5, 1): b += L(ox, Y(v), ox + 270, Y(v), BASE if v == 0 else GRID) + T(ox - 7, Y(v) + 4, f"{v:.0%}", "end", SOFT, 12)
    for n in (1, 2, 4, 6, 8, 12, 16, 24): b += T(X(n), 281, str(n), "middle", SOFT, 12)
    b += T(ox + 135, 299, "number of parts, best first", "middle", SOFT, 12)
    for m, g, c, nm in (("n9", "held out", C[0], "9M, held-out half"), ("n9", "fresh", C[2], "9M, fresh positions"), ("l1long", "held out", C[1], "1M, held-out half")):
        v = {int(n): q[g] for n, q in rc[m][k]["joint share"].items()}; b += f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{X(n):.1f},{Y(q[0]):.1f}" for n, q in v.items())}"/>' + "".join(dot(X(n), Y(q[0]), c, f"{nm}, {n} parts: {q[0]:.0%} ({q[1]:.0%} to {q[2]:.0%})") for n, q in v.items())
    rn = rc["n9"][k][f"random sets of {kr}, held out: mean, max"][0]; b += dot(X(kr), Y(rn), GREY, f"9M, {kr} random parts: {rn:.0%}")
x = 46
for c, nm in ((C[0], "9M, held-out half"), (C[2], "9M, fresh positions"), (C[1], "1M, held-out half"), (GREY, "9M, random parts")): b += f'<circle cx="{x+5}" cy="10" r="4.5" fill="{c}"/>' + T(x + 15, 14.5, nm, c=SOFT, z=12.5); x += 34 + 7 * len(nm)
save("fig4_parts", 690, 308, b, "Share of the effect reproduced by the best parts: about twelve parts write the danger; carrying it takes more")

# 5. swapping the messages
b = ""; pm = {m: J(f"per_move_{m}")["test"] for m in ("n9", "l1long")}; rows = [("Punished move, its own message", "M gets its own", C[0]), ("Punished move, the twin's message", "M gets T's", C[0]), ("Twin, its own message", "T gets its own", GREY), ("Twin, the punished move's message", "T gets M's", GREY)]
for p, (m, t) in enumerate((("n9", "9M"), ("l1long", "1M"))):
    ox = 232 + p * 232; X = lambda v: ox + v / .9 * 200; b += T(ox, 18, t, w=600)
    for v in (0, .4, .8): b += L(X(v), 28, X(v), 172, BASE if v == 0 else GRID) + T(X(v), 190, f"{v:g}", "middle", SOFT, 12)
    for i, (n, k, c) in enumerate(rows):
        q = pm[m]["2 own message / swapped"][k]; y = 34 + i * 35 + (4 if i > 1 else 0); b += (T(0, y + 16, n) if p == 0 else "") + bar(ox, y, max(X(q[0]) - ox, 1), 22, c, f"{t}: {n}: {q[0]:.2f} ({q[1]:.2f} to {q[2]:.2f})") + whisk(max(X(q[1]), ox), X(q[2]), y + 11) + T(X(q[2]) + 7, y + 15.5, f"{q[0]:.2f}", z=12.5, w=600)
b += T(464, 208, "drop in the move's logit", "middle", SOFT, 12)
save("fig5_messages", 690, 216, b, "Drop in each move's logit with its own or the other move's danger message")

# 6. quiet and forcing replies
q = {m: J(f"quiet_test_{m}") for m in ("n9", "l1long")}; b = ""; 
def rowset(m, L_): t = q[m]; g = t["2 one square restored after a layer: drop in M's logit (test)"]; s = lambda k: t["1 M's logit, rescue - control"][f"{k} test"]["logits per win probability"]; return {"Response, logits per point of win probability": [s("quiet"), s("forcing")], "Danger mark on the landing square, logits": [g[k]["R lands"][L_] for k in ("quiet", "forcing")], "Share carried by the usual 8 connections": [t["3 circuit"]["movers"][f"share on {k} test"]["A16's set"] for k in ("quiet", "forcing")], "Finds the reply when it plays the opponent": [t["4 the network as the opponent after M"][f"{k} test"]["R is its top move"] for k in ("quiet", "forcing")]}
D = {"9M": rowset("n9", "L7"), "1M": rowset("l1long", "L8")}
for i, k in enumerate(D["9M"]):
    y = 40 + i * 74; top = max(v[2] for m in D for v in D[m][k]); pc = "Share" in k or "Finds" in k; b += T(0, y, k, w=600)
    for p, m in enumerate(D):
        ox = 62 + p * 330; X = lambda v: ox + v / top * 195; b += L(ox, y + 8, ox, y + 50, BASE) + T(ox - 34, y + 33, m, c=SOFT)
        for j, (v, c, n) in enumerate(zip(D[m][k], (C[1], C[0]), ("quiet", "forcing"))): f = f"{v[0]:.0%}" if pc else (f"{v[0]:.1f}" if v[0] > 1.5 else f"{v[0]:.2f}"); b += bar(ox, y + 10 + j * 20, max(X(v[0]) - ox, 1), 18, c, f"{m}, {n}: {f} ({v[1]:.2f} to {v[2]:.2f})") + whisk(X(v[1]), X(v[2]), y + 19 + j * 20) + T(X(v[2]) + 7, y + 23.5 + j * 20, f, z=12.5, w=600)
b += f'<circle cx="5" cy="10" r="4.5" fill="{C[1]}"/>' + T(15, 14.5, "quiet reply (no capture, no check)", c=SOFT, z=12.5) + f'<circle cx="255" cy="10" r="4.5" fill="{C[0]}"/>' + T(265, 14.5, "forcing reply (capture or check)", c=SOFT, z=12.5)
save("fig6_quiet", 690, 326, b, "Quiet against forcing replies in both models")
bd = chess.Board(ex["fen"]); bd.push_uci("e1e6"); bd.push_uci("d4d1"); print("legal answers to Qd1+:", [bd.san(m) for m in bd.legal_moves]); bd.push_uci("h1d1"); bd.push_uci("d8d1"); print("mate after Rxd1 Rxd1:", bd.is_checkmate())
