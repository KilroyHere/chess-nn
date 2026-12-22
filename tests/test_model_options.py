"""Checks for the recur20 / ray20 model options (CPU, a few seconds each).

    python -m tests.test_model_options [old_code_dir checkpoint ...]

1. Zero-initialised relation bias / keys and a recurrent model at iters=1 give exactly the plain model's output.
2. The Muon parameter set of the plain model is unchanged (Linear weights in blocks = old "2-D block params").
3. Every arm runs forward and backward (refine with lines; random repeats; truncated backprop; world model;
   diffusion), and the diffusion arm plays at 1, 2, 4 and 8 denoising steps.
4. Hard masks leave every query row at least one key.
5. Optionally: saved checkpoints give the same outputs as the code in old_code_dir.
"""
import importlib
import sys

import torch

from pt.model import Config, Pawn
from pt.relations import relations


def batch(B=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    boards = torch.zeros(B, 64, dtype=torch.long)
    for b in range(B):
        sq = torch.randperm(64, generator=g)[:20]
        boards[b, sq] = torch.randint(1, 13, (20,), generator=g)
    aux = torch.zeros(B, 2, dtype=torch.long)
    lines = torch.randint(0, 4096, (B, 5, 4), generator=g)
    lines[0, 3:] = -1
    return boards, aux, lines


BEST = dict(heads=8, rel_bias=True)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def main():
    boards, aux, lines = batch()
    torch.manual_seed(0)
    base = Pawn(Config(**BEST)).eval()
    sd = base.state_dict()
    ref = base(boards, aux)

    for kw in (dict(rel_graph="bias"), dict(rel_graph="keys"), dict(prelude=2, core=4, iters=1)):
        m = Pawn(Config(**BEST, **kw)).eval()
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(("inject",)) or ".r" in k for k in missing), (kw, missing)
        assert same(m(boards, aux), ref), f"{kw} differs from the plain model at init"
    print("1 ok: zero-init relations and iters=1 equal the plain model")

    lin = {f"{mn}.weight" for mn, mod in base.named_modules() if isinstance(mod, torch.nn.Linear) and mn.startswith("blocks")}
    old = {n for n, p in base.named_parameters() if n.startswith("blocks") and p.ndim == 2}
    assert lin == old, (lin ^ old)
    print(f"2 ok: Muon set unchanged ({len(lin)} tensors)")

    arms = {
        "ray_bias": dict(rel_graph="bias"),
        "ray_mask_vis": dict(rel_graph="mask", rel_mask="vis:2", rel_mask_layers=4),
        "ray_mask_xray": dict(rel_graph="mask", rel_mask="vis:2,xray:1", rel_mask_layers=4),
        "ray_keys": dict(rel_graph="keys"),
        "ray_nogab": dict(rel_graph="bias", gab=False, dim=104),
        "rec2": dict(prelude=2, core=4, iters=2),
        "recvar": dict(prelude=2, core=4, iters=4),
        "refine": dict(prelude=2, core=4, iters=3, line_mode="refine", line_len=3, line_pvs=5),
        "heads2": dict(line_mode="heads", line_len=2),
        "refine_world": dict(prelude=2, core=4, iters=3, line_mode="refine", line_len=3, line_pvs=5, world_plies=3),
        "diffuse": dict(line_mode="diffuse", line_len=3, line_pvs=5),
        "diffuse_world": dict(line_mode="diffuse", line_len=3, line_pvs=5, world_plies=3, wdl=True),
    }
    from pt.train import losses
    for name, kw in arms.items():
        torch.manual_seed(1)
        m = Pawn(Config(**BEST, **kw)).train()
        moves = torch.randint(0, 4096, (6, 8))
        valid = torch.ones(6, 8, dtype=torch.bool)
        probs = torch.softmax(torch.randn(6, 8), -1)
        q = torch.full((6, 8), float("nan"))
        value = torch.rand(6)
        it = {"recvar": 3, "rec2": 2, "refine": 3, "refine_world": 3}.get(name)
        ex = {}
        r = losses(m, boards, aux, moves, valid, probs, q, value, lines=lines, line_weight=0.5, iters=it,
                   bptt=2 if name == "recvar" else 0, extra=ex)
        assert ("world" in ex) == ("world" in name)
        (r[0] + r[1] + r[4] + ex.get("world", 0)).backward()
        g = sum(p.grad.abs().sum() for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(g) and g > 0, name
        n = sum(p.numel() for p in m.parameters())
        print(f"3 ok: {name:14s} {n:,} params, loss {float(r[0]):.3f} line {float(r[4]):.3f}")
    # play-time forward of the refine model needs no lines, and more repeats than trained runs
    m = Pawn(Config(**BEST, **arms["refine"])).eval()
    with torch.no_grad():
        out = m(boards, aux, iters=8)
    assert out[0].shape == (6, 4096) and torch.isfinite(out[0]).all()
    print("3 ok: refine plays without lines, at 8 repeats")
    for name in ("diffuse", "diffuse_world"):
        m = Pawn(Config(**BEST, **arms[name])).eval()
        with torch.no_grad():
            for T in (1, 2, 4, 8):
                out = m(boards, aux, steps=T)
                d = m.denoise(boards, aux, T)
                assert torch.equal(out[0], d["out"][0]) and out[0].shape == (6, 4096) and torch.isfinite(out[0]).all()
                nc = m.denoise(boards, aux, T, commit_first=False)
                assert torch.isfinite(nc["out"][0]).all() and torch.equal(nc["first_out"][0], d["first_out"][0])
            # T = 1 is one pass with every line token masked
            one = m(boards, aux, lines=torch.zeros(6, 5, 3, dtype=torch.long), known=None)
            assert torch.equal(one[0], m(boards, aux, steps=1)[0])
    print("3 ok: diffuse plays at 1, 2, 4, 8 steps; T=1 is the fully masked pass")

    m = Pawn(Config(**BEST, **arms["ray_mask_xray"])).eval()
    rel = relations(boards)
    for blk in m.blocks[:4]:
        mask = blk.rel_graph_bias(torch.zeros(6, 8, 64, 12), rel.float())
        assert ((mask > -1).sum(-1) >= 1).all()
    assert not m.blocks[4].rmask
    print("4 ok: masked rows keep a key; masks only in layers 1-4")

    if len(sys.argv) > 2:  # old code dir, checkpoints: outputs must match the code that trained them
        old_dir, ckpts = sys.argv[1], sys.argv[2:]
        from pt.model import load as load_new
        new_out = {c: load_new(c)(boards, aux) for c in ckpts}
        for k in [k for k in sys.modules if k == "pt" or k.startswith(("pt.", "pawn"))]:
            del sys.modules[k]
        sys.path.insert(0, old_dir)
        old_model = importlib.import_module("pt.model")
        for c in ckpts:
            assert same(old_model.load(c)(boards, aux), new_out[c]), c
        print(f"5 ok: {len(ckpts)} saved checkpoints match the old code exactly")


if __name__ == "__main__":
    main()
