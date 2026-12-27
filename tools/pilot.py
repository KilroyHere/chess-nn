"""LLM pilot (experiments/interp/PILOT_PLAN.md): explainer -> simulator -> score. Results in experiments/interp/pilot/.

    python tools/pilot.py all      (trial, explain, simulate, score; or one of them; `build` made the splits and is not needed again)

Needs only: pip install anthropic chess numpy scipy. Credentials: PILOT_ANTHROPIC_KEY, or whatever the Anthropic SDK finds.
PILOT_BACKEND=claude-code runs every call through isolated headless Claude Code instead (no tools, no project files, empty folder); results go to pilot_cc/.
Safe to stop and start again: answered requests and open batches are remembered.

Every response's usage is added to spend.json; nothing is sent if spent + projected cost would pass CAP.
"""
import hashlib, json, os, re, subprocess, sys, tempfile, time, types
import chess, numpy as np
from scipy.stats import spearmanr
CC = os.environ.get("PILOT_BACKEND") == "claude-code"; OUT = "experiments/interp/pilot_cc/" if CC else "experiments/interp/pilot/"; MODEL = "claude-opus-5-6"; CAP = 20.; LIST = (4., 20.); KNOWN = ["K1", "K2", "K3", "K4", "K6"]; UNK = ["U1", "U2", "U3", "U4", "U5"]; MAXTOK = 16000
OURS = {
 "K1": "The number is high when the highlighted square holds White's own queen and a Black piece attacks that queen. If White's queen is not attacked, the number is low, though usually still a little above that of other pieces. For any other White piece it is close to the minimum, whether or not that piece is attacked.",
 "K2": "The number is high when the highlighted square holds Black's queen, wherever it stands and whether or not it is attacked. It is close to the minimum for every other piece, Black or White.",
 "K3": "The highlighted move gives up material. The number is high when the sacrifice is sound, meaning White is not worse off after it, and low when it is unsound and simply loses material. What matters is whether the sacrifice works, so a higher engine win probability after the move goes with a higher number, compared with how good White's position was before.",
 "K4": "In the original position the engine's reply refutes the highlighted move; the edited position stops that. The number is high when the highlighted square is the square where the engine's reply lands. It is near the baseline for the square the reply starts from, for the square the highlighted move lands on, and for any other piece.",
 "K6": "The engine line is White's move, Black's reply, then White's second move. The number is high when the highlighted square is the landing square of White's second move, even if that square is empty now. It is near the baseline for any other square, whatever stands on it."}
INTRO = """Inside a neural network that plays chess there is one internal quantity we are studying. It gives a number for each case. Every case has a chess position with White to move, and something highlighted in it: a square, a move, or both. Some cases also carry facts from a chess engine. Numbers are scaled so that 0 is about the lowest and 100 about the highest this quantity gets. The scale is not centred: 50 has no special meaning."""
EXPL = INTRO + """

You will see 20 cases with their numbers. Work out what drives the number. Then write an explanation of at most 150 words that would let another chess-literate reader, who sees only your explanation, predict the number for new cases of the same kind. Say what makes it high, what makes it low, and what does not matter. The numbers are noisy, and there may be no pattern at all: if so, say that.

Also give "confidence": how sure you are, from 0 to 100, that the numbers follow a real pattern related to the position rather than being arbitrary."""
SIM = INTRO + """

You will see 10 new cases without their numbers. Predict each number from 0 to 100. Only the ordering of your predictions is scored, so use the whole range and avoid ties when one case seems likelier to be high than another."""
NOEXP = "No explanation of this quantity is available. Use your best guess about what such a quantity would respond to."
def ex_schema(): return {"type": "object", "properties": {"explanation": {"type": "string"}, "confidence": {"type": "integer"}}, "required": ["explanation", "confidence"], "additionalProperties": False}
def si_schema(): return {"type": "object", "properties": {"predictions": {"type": "array", "items": {"type": "object", "properties": {"case": {"type": "integer"}, "number": {"type": "number"}}, "required": ["case", "number"], "additionalProperties": False}}}, "required": ["predictions"], "additionalProperties": False}
def pieces(fen):
    b = chess.Board(fen); f = lambda c: " ".join((p.symbol().upper() if p.piece_type > 1 else "") + chess.square_name(s) for s, p in sorted(b.piece_map().items(), key=lambda x: (-x[1].piece_type, x[0])) if p.color == c); return f"FEN {fen}\n  White: {f(True)}\n  Black: {f(False)}"
def san(fen, *ms):
    b = chess.Board(fen); o = []
    for m in ms:
        m = chess.Move.from_uci(m)
        if b.piece_type_at(m.from_square) == 1 and m.to_square // 8 in (0, 7): m.promotion = 5
        o.append(f"{b.san(m)} ({chess.square_name(m.from_square)} to {chess.square_name(m.to_square)})"); b.push(m)
    return o
def show(x, n, num=None):
    s = [f"Case {n}", "  " + pieces(x["fen"])]
    if "edited" in x:
        a, b = chess.Board(x["fen"]).piece_map(), chess.Board(x["edited"]).piece_map(); fr = [q for q in a if q not in b or a[q] != b[q]][0]; to = [q for q in b if q not in a or a[q] != b[q]][0]; p = a[fr]
        s.append(f"  Edited version of the position: the {'White' if p.color else 'Black'} {chess.piece_name(p.piece_type)} on {chess.square_name(fr)} is moved to {chess.square_name(to)}; the rest is the same")
    if "move" in x: s.append(f"  Highlighted move: {san(x['fen'], x['move'])[0]}")
    if "square" in x: s.append(f"  Highlighted square: {x['square']}")
    if "engine_win_probability" in x: s.append(f"  Engine: White's win probability after the highlighted move is {x['engine_win_probability']}")
    if "engine_reply" in x: s.append(f"  Engine: Black's best reply to the highlighted move in the original position is {san(x['fen'], x['move'], x['engine_reply'])[1]}")
    if "engine_line" in x: s.append(f"  Engine: best line is {', '.join(san(x['fen'], *x['engine_line']))}")
    if num is not None: s.append(f"  Number: {num}")
    return "\n".join(s)
def req(cid, system, user, schema): return {"custom_id": cid, "params": {"model": MODEL, "max_tokens": MAXTOK, "system": system, "messages": [{"role": "user", "content": user}], "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}}}
def load(f): return json.load(open(OUT + f)) if os.path.exists(OUT + f) else {}
def save(f, o): json.dump(o, open(OUT + f, "w"), indent=1)

def build():
    I = [json.loads(l) for f in ("pilot_items", "pilot_items_unknown") for l in open(f"experiments/interp/{f}.jsonl")]; sp = {}
    for n, t in enumerate(KNOWN + UNK):
        X = [{k: v for k, v in x.items() if k not in ("rule", "naive")} for x in I if x["target"] == t]; r = np.random.default_rng(100 + n); X = [X[j] for j in r.permutation(len(X))]
        lo, hi = np.percentile([x["value"] for x in X], [2, 98])
        for x in X: x["num"] = int(round(float(np.clip((x["value"] - lo) / (hi - lo), 0, 1)) * 100))
        sp[t] = {"train": [X[80:100], X[100:120]], "test": X[:80], "spare": X[120:170], "shuffle": [r.permutation(20).tolist() for _ in "ab"]}
    save("splits.json", sp); print({t: [len(v["test"]), len(v["spare"]), len({x["num"] for x in v["test"]})] for t, v in sp.items()})
def ex_req(t, k, shuf, X=None):
    s = load("splits.json")[t]; X = X or s["train"][k]; nums = [x["num"] for x in X]
    if shuf: nums = [nums[j] for j in s["shuffle"][k]]
    return req(f"ex-{t}-{'shuffled' if shuf else 'real'}{k}", EXPL, "\n\n".join(show(x, i + 1, n) for i, (x, n) in enumerate(zip(X, nums))), ex_schema())
def si_req(t, arm, e, c, X): return req(f"si-{t}-{arm}-{c}", SIM, (f"Explanation of the quantity:\n{e}" if e else NOEXP) + "\n\n" + "\n\n".join(show(x, i + 1) for i, x in enumerate(X)), si_schema())

def client():
    import anthropic; k = os.environ.get("PILOT_ANTHROPIC_KEY"); return anthropic.Anthropic(timeout=600, **({"api_key": k} if k else {}))  # else the SDK's usual sign-in
FORM = {"confidence": '{"explanation": "<text>", "confidence": <0-100>}', "predictions": '{"predictions": [{"case": 1, "number": <0-100>}, ... one entry for each of the 10 cases]}'}
def cc(params):
    """one isolated headless Claude Code call; the schema becomes an instruction, the answer is checked by book()"""
    k = "confidence" if "confidence" in params["output_config"]["format"]["schema"]["properties"] else "predictions"
    sy = params["system"] + "\n\nYou have no tools. Reply with only this JSON object and nothing else:\n" + FORM[k]; d = tempfile.mkdtemp(prefix="blind")
    e = {k: v for k, v in os.environ.items() if k not in ("PILOT_BACKEND", "PILOT_ANTHROPIC_KEY")}; e["DISABLE_PROMPT_CACHING"] = "1"
    r = subprocess.run(["claude", "-p", "--safe-mode", "--model", params["model"], "--effort", params["output_config"]["effort"], "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--system-prompt", sy], input=params["messages"][0]["content"], capture_output=True, text=True, cwd=d, env=e, timeout=500)
    o = json.loads(r.stdout); os.rmdir(d)
    if o.get("is_error") or list(o.get("modelUsage", {})) != [params["model"]]: raise RuntimeError(f"claude: {o.get('subtype')} {str(o.get('result'))[:200]} models {list(o.get('modelUsage', {}))}")
    m = re.search(r"\{.*\}", o["result"], re.S); return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=m.group(0) if m else o["result"])], stop_reason=o["stop_reason"], usage=types.SimpleNamespace(model_dump=lambda: {**o["usage"], "usd": o["total_cost_usd"]}))
def cost(u, batch):
    if "usd" in u: return u["usd"]
    i = u["input_tokens"] + 1.25 * (u.get("cache_creation_input_tokens") or 0) + .05 * (u.get("cache_read_input_tokens") or 0); return (i * LIST[0] + u["output_tokens"] * LIST[1]) / 1e6 * (.5 if batch else 1)
def book(res, msg, cid, batch):
    u = msg.usage.model_dump(); sd = load("spend.json") or {"usd": 0., "calls": 0, "usage": {}}; sd["usd"] += cost(u, batch); sd["calls"] += 1; sd["usage"].setdefault(cid.split("-")[0], []).append([u["input_tokens"] + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0), u["output_tokens"]]); save("spend.json", sd)
    txt = next((b.text for b in msg.content if b.type == "text"), ""); o = {"stop": msg.stop_reason, "raw": txt}
    try: o["json"] = json.loads(txt) if msg.stop_reason == "end_turn" else None
    except ValueError: o["json"] = None
    res[cid] = o
def project(n, kind):
    u = (load("spend.json") or {"usage": {}})["usage"].get(kind); i, o = np.mean(u, 0) if u else ((6000, 4000) if kind == "ex" else (3000, 2500)); return n * (i * LIST[0] + o * LIST[1]) / (1e6 if CC else 2e6) * 1.1
def batch(reqs, f, later=0.):
    """send what is not answered yet, if spent + projected + what still has to follow stays under the cap"""
    res = load(f); reqs = [r for r in reqs if not (res.get(r["custom_id"]) or {}).get("json")]
    if not reqs: return res
    sp, pr = (load("spend.json") or {"usd": 0.})["usd"], project(len(reqs), reqs[0]["custom_id"][:2]); print(f"{len(reqs)} requests: spent ${sp:.2f}, projected ${pr:.2f}, later ${later:.2f}", flush=True)
    if sp + pr + later > CAP: sys.exit("STOP: would pass the cap")
    if CC:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        bad = 0
        with ThreadPoolExecutor(8) as ex:
            fu = {ex.submit(cc, r["params"]): r["custom_id"] for r in reqs}
            for x in as_completed(fu):
                try: book(res, x.result(), fu[x], False)
                except Exception as err: bad += 1; print(fu[x], str(err)[:300], flush=True)
                save(f, res)
                if bad > 8 or load("spend.json")["usd"] > CAP: [y.cancel() for y in fu]; sys.exit(f"STOP: {bad} failures, spent ${load('spend.json')['usd']:.2f}")
        print(f"done, {bad} failed; spent ${load('spend.json')['usd']:.2f}", flush=True); return res
    c = client(); ids = load("batches.json"); key = f + ":" + "|".join(sorted(r["custom_id"] for r in reqs)); key = hashlib.sha1(key.encode()).hexdigest()
    if key not in ids: ids[key] = c.messages.batches.create(requests=reqs).id; save("batches.json", ids)
    while c.messages.batches.retrieve(ids[key]).processing_status != "ended": time.sleep(15)
    bad = 0
    for r in c.messages.batches.results(ids[key]):
        if r.result.type == "succeeded": book(res, r.result.message, r.custom_id, True)
        else: bad += 1; print(r.custom_id, r.result.type, str(getattr(r.result, "error", ""))[:200])
    save(f, res); ids.pop(key); ids[key + "-done"] = 1; save("batches.json", ids); print(f"done, {bad} failed, {sum(not res[r['custom_id']]['json'] for r in reqs if r['custom_id'] in res)} without a usable answer; spent ${load('spend.json')['usd']:.2f}"); return res

def trial():
    from concurrent.futures import ThreadPoolExecutor
    c = None if CC else client(); s = load("splits.json"); res = load("trial.json"); go = lambda r: (r["custom_id"], cc(r["params"]) if CC else c.messages.create(**r["params"])); T = ["K1", "K4"]
    with ThreadPoolExecutor(4) as ex:
        for i, m in ex.map(go, [ex_req(t, 0, False, s[t]["spare"][:20]) for t in T]): book(res, m, i, False)
        q = [si_req(t, a, e, 0, s[t]["spare"][20:30]) for t in T for a, e in (("none", None), ("real0", (res[f"ex-{t}-real0"]["json"] or {}).get("explanation")), ("ours", OURS[t]))]
        for i, m in ex.map(go, q): book(res, m, i, False)
    save("trial.json", res); sp = load("spend.json"); print(f"spent ${sp['usd']:.2f}", {k: np.mean(v, 0).round().tolist() for k, v in sp["usage"].items()}, f"full run projected: ${project(40, 'ex') + project(440, 'si'):.2f}")
    for k, v in res.items(): print(k, v["stop"], v["raw"][:700])
def run_all():
    if not load("trial.json"): trial()
    bad = [k for k, v in load("trial.json").items() if not v["json"]]
    if bad: sys.exit(f"STOP before the full run: no usable trial answer for {bad}; look at {OUT}trial.json")
    for f, fn, n in (("explanations.json", explain, 40), ("predictions.json", simulate, 440)):
        for _ in range(3):
            fn(); miss = n - sum(bool(v["json"]) for v in load(f).values())
            if not miss: break
        if miss and n == 40: sys.exit(f"STOP: {miss} explanations missing")
    score()
def explain(): 
    r = batch([ex_req(t, k, sh) for t in KNOWN + UNK for sh in (False, True) for k in (0, 1)], "explanations.json", later=project(440, "si")); return r
def sim_all():
    s = load("splits.json"); E = load("explanations.json"); Q = []
    for t in KNOWN + UNK:
        A = {"none": None, **{f"{k}{j}": E[f"ex-{t}-{k}{j}"]["json"]["explanation"] for k in ("real", "shuffled") for j in (0, 1)}, **({"ours": OURS[t]} if t in OURS else {})}
        Q += [si_req(t, a, e, c, s[t]["test"][c*10:c*10+10]) for c in range(8) for a, e in A.items()]
    return Q
def simulate():
    Q = sim_all(); st = [[q for q in Q if q["custom_id"].split("-")[1] in T] for T in (KNOWN[:3], KNOWN[3:] , UNK[:3], UNK[3:])]
    for k, q in enumerate(st): batch(q, "predictions.json", later=sum(project(len(z), "si") for z in st[k+1:]))
def score():
    s = load("splits.json"); P = load("predictions.json"); E = load("explanations.json"); rng = np.random.default_rng(5); rho = lambda a, b: 0. if len(set(a)) < 2 or len(set(b)) < 2 else float(spearmanr(a, b).statistic); D = {}; out = {"targets": {}}
    for t in KNOWN + UNK:
        arms = ["none", "real0", "real1", "shuffled0", "shuffled1"] + (["ours"] if t in OURS else []); y = np.array([x["value"] for x in s[t]["test"]]); M = {a: np.full(80, np.nan) for a in arms}
        for a in arms:
            for c in range(8):
                for p in ((P.get(f"si-{t}-{a}-{c}") or {}).get("json") or {}).get("predictions", []):
                    if 1 <= p["case"] <= 10: M[a][c*10 + p["case"] - 1] = p["number"]
        ok = np.all([np.isfinite(v) for v in M.values()], 0); D[t] = (y[ok], {a: v[ok] for a, v in M.items()})
    def arm(t, j=None):
        y, M = D[t]; j = np.arange(len(y)) if j is None else j; r = {a: rho(y[j], v[j]) for a, v in M.items()}; return {"none": r["none"], "real": (r["real0"] + r["real1"]) / 2, "shuffled": (r["shuffled0"] + r["shuffled1"]) / 2, **({"ours": r["ours"]} if "ours" in r else {})}, r
    full = {t: arm(t) for t in D}; qual = [t for t in KNOWN if full[t][0]["ours"] - full[t][0]["none"] >= .15]; B = [{t: arm(t, rng.integers(0, len(D[t][0]), len(D[t][0])))[0] for t in D} for _ in range(2000)]
    ci = lambda f: [round(f({t: v[0] for t, v in full.items()}), 3), np.percentile([f(b) for b in B], [2.5, 97.5]).round(3).tolist()]; mean = lambda b, T, x, y: float(np.mean([b[t][x] - b[t][y] for t in T]))
    for t in D: out["targets"][t] = {"n": len(D[t][0]), **{a: round(v, 3) for a, v in full[t][0].items()}, "runs": {a: round(v, 3) for a, v in full[t][1].items()}, "real - shuffled": ci(lambda b, t=t: b[t]["real"] - b[t]["shuffled"]), "real - none": ci(lambda b, t=t: b[t]["real"] - b[t]["none"]), "confidence real / shuffled": [[E[f"ex-{t}-{k}{j}"]["json"]["confidence"] for j in (0, 1)] for k in ("real", "shuffled")]}
    out["qualifying known targets"] = qual
    if qual: out["recovery (ratio of means)"] = ci(lambda b: mean(b, qual, "real", "none") / mean(b, qual, "ours", "none"))
    for n, T in (("known", KNOWN), ("unknown", UNK)): out[f"{n}: real - shuffled"] = ci(lambda b, T=T: mean(b, T, "real", "shuffled")); out[f"{n}: real - none"] = ci(lambda b, T=T: mean(b, T, "real", "none"))
    out["unknown targets where real beats shuffled"] = sum(full[t][0]["real"] > full[t][0]["shuffled"] for t in UNK); out["spend"] = round(load("spend.json")["usd"], 2); save("score.json", out)
    for k, v in out.items():
        if k == "targets": [print(a, b) for a, b in v.items()]
        else: print(k, v)
if __name__ == "__main__": (run_all if sys.argv[1] == "all" else globals()[sys.argv[1]])()
