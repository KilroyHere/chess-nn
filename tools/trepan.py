"""TREPAN-style regression tree: best-first growth, m-of-n splits, oracle queries where a branch has little data.

After Craven & Shavlik (1995), adapted: variance reduction for numeric targets, and queries come from a pool of real
boards with one piece removed (already answered by the network), from which each node draws the cases that reach it.

    t = Trepan(leaves=8).fit(X, y, w, pool=(Xq, yq, wq)); t.predict(X); print(t.text(names)); t.literals()
"""
import heapq

import numpy as np


class Trepan:
    def __init__(self, leaves=8, max_n=4, beam=2, min_leaf=30, min_node=3000, cuts=8, improve=1.05):
        self.leaves, self.max_n, self.beam, self.min_leaf, self.min_node, self.cuts, self.improve = leaves, max_n, beam, min_leaf, min_node, cuts, improve

    def _lits(self, X):
        """Candidate conditions 'fact j > threshold' from the quantiles of the training data."""
        out = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) > self.cuts + 1:
                u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.cuts + 2)))
            out += [(j, float(a + b) / 2) for a, b in zip(u[:-1], u[1:])]
        return out

    def _split(self, B, y, w):
        """Best m-of-n split. B (n, L) 0/1 float32. Returns gain, (m, [(literal, wanted)])."""
        W, wy = w.sum(), w * y
        S = wy.sum()
        base = S * S / W

        def gain(s, c, k):  # s, c, k: weighted sum, weight, count on the 'true' side
            c2, s2 = W - c, S - s
            ok = (k >= self.min_leaf) & (len(y) - k >= self.min_leaf) & (c > 0) & (c2 > 0)
            return np.where(ok, s * s / np.maximum(c, 1e-9) + s2 * s2 / np.maximum(c2, 1e-9) - base, -1)

        def add(sel):  # sums over rows in sel, for each literal and its negation
            M = np.stack([wy * sel, w * sel, sel]).astype(np.float32)
            t = M @ B
            return t, M.sum(1)[:, None] - t
        a, _ = add(np.ones(len(y)))
        g = gain(*a)
        best = sorted(((float(g[l]), 1, ((int(l), True),)) for l in np.argsort(-g)[:self.beam]), reverse=True)
        top = best[0]
        if top[0] <= 0:
            return 0, None
        for _ in range(self.max_n - 1):
            cand = []
            for g0, m, S_ in best:
                # orient every condition towards the 'true' side, so that both 'and' and 'or' can grow from either direction
                for flip in ((False, True) if len(S_) == 1 else (False,)):
                    T = tuple((l, v != flip) for l, v in S_)
                    cnt = sum(B[:, l] == v for l, v in T)
                    for m2, need, sure in ((m, m - 1, cnt >= m), (m + 1, m, cnt >= m + 1)):
                        p, q = add((cnt == need).astype(np.float32))
                        z = np.array([(wy * sure).sum(), (w * sure).sum(), sure.sum()])[:, None]
                        for want, t in ((True, p), (False, q)):
                            gg = gain(*(t + z))
                            gg[[l for l, _ in T]] = -1
                            for l in np.argsort(-gg)[:2]:
                                cand.append((float(gg[l]), m2, T + ((int(l), want),)))
            cand = sorted(cand, reverse=True)[:self.beam]
            if not cand or cand[0][0] < top[0] * self.improve:
                break
            best, top = cand, cand[0]
        return top[0], (top[1], list(top[2]))

    def fit(self, X, y, w=None, pool=None):
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        y = np.asarray(y, float)
        self.L = self._lits(X)
        bin_ = lambda Z: np.stack([Z[:, j] > t for j, t in self.L], 1).astype(np.float32)
        B = bin_(X)
        P = (bin_(pool[0]), np.asarray(pool[1], float), np.asarray(pool[2], float)) if pool is not None else None
        self.nodes, heap = [], []

        def node(ix, iq):
            use = P is not None and len(ix) < self.min_node
            b, yy, ww = B[ix], y[ix], w[ix]
            if use:
                q = iq[:self.min_node - len(ix)]
                b, yy, ww = np.concatenate([b, P[0][q]]), np.concatenate([yy, P[1][q]]), np.concatenate([ww, P[2][q]])
            val = float((yy * ww).sum() / ww.sum())
            g, s = self._split(b, yy, ww) if len(yy) >= 2 * self.min_leaf else (0, None)
            self.nodes.append(dict(value=val, split=None, n=len(ix), queried=len(yy) - len(ix)))
            if s:
                # rank by the gain on the real distribution, not on the topped-up one
                heapq.heappush(heap, (-g * w[ix].sum() / ww.sum(), len(self.nodes) - 1, s, ix, iq))
            return len(self.nodes) - 1
        node(np.arange(len(y)), np.arange(len(P[1])) if P else np.zeros(0, int))
        n = 1
        while heap and n < self.leaves:
            _, i, s, ix, iq = heapq.heappop(heap)
            t = self._true(s, B[ix])
            tq = self._true(s, P[0][iq]) if P else np.zeros(0, bool)
            if t.sum() == 0 or (~t).sum() == 0:
                continue
            a, b = node(ix[t], iq[tq]), node(ix[~t], iq[~tq])
            self.nodes[i].update(split=s, yes=a, no=b)
            n += 1
        return self

    @staticmethod
    def _true(s, B):
        return sum(B[:, l] == v for l, v in s[1]) >= s[0]

    def predict(self, X):
        out, st = np.zeros(len(X)), [(0, np.arange(len(X)))]
        used = {l for n in self.nodes if n["split"] for l, _ in n["split"][1]}
        C = {l: X[:, self.L[l][0]] > self.L[l][1] for l in used}
        while st:
            i, ix = st.pop()
            n = self.nodes[i]
            if n["split"] is None:
                out[ix] = n["value"]
            else:
                t = sum((C[l][ix] == v).astype(int) for l, v in n["split"][1]) >= n["split"][0]
                st += [(n["yes"], ix[t]), (n["no"], ix[~t])]
        return out

    def literals(self):
        return sum(len(n["split"][1]) for n in self.nodes if n["split"])

    def text(self, names, i=0, pre=""):
        n = self.nodes[i]
        if n["split"] is None:
            return f"{pre}-> {n['value']:.2f}  (n {n['n']}{', +%d queried' % n['queried'] if n['queried'] else ''})\n"
        m, L = n["split"]
        c = [f"{names[self.L[l][0]]} {'>' if v else '<='} {self.L[l][1]:g}" for l, v in L]
        c = c[0] if len(c) == 1 else (" AND ".join(c) if m == len(c) else " OR ".join(c) if m == 1 else f"at least {m} of [{'; '.join(c)}]")
        return f"{pre}if {c}:\n" + self.text(names, n["yes"], pre + "   ") + f"{pre}else:\n" + self.text(names, n["no"], pre + "   ")


if __name__ == "__main__":  # recovers a planted 2-of-3 rule that a plain tree needs more leaves for
    r = np.random.default_rng(0)
    X = r.integers(0, 2, (20000, 10)).astype(np.float32)
    y = 3. * (X[:, 1] + X[:, 4] + (1 - X[:, 7]) >= 2) + r.normal(0, .3, 20000)
    t = Trepan(leaves=2).fit(X, y)
    print(t.text([f"x{i}" for i in range(10)]), "R2", round(1 - ((y - t.predict(X)) ** 2).mean() / y.var(), 3))
