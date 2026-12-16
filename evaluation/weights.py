# Label-free repair test: weighted conformal with weights that match the calibration confidence distribution to unlabelled test items.
# Uses saved probabilities only. Half of T (unlabelled) estimates the weights, the other half is evaluated. Run from astar/.
import numpy as np
import sys

A = 0.1
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def tl(P, y):
    return P[np.arange(len(y)), y]


def q(s):
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - A)))
    return np.sort(s)[min(k, n) - 1]


def feat(P):
    return P.max(1)


def weights(fc, ft):
    edges = np.unique(np.quantile(np.r_[fc, ft], np.linspace(0, 1, NB + 1)))
    edges[0], edges[-1] = -1, 2
    hc = np.histogram(fc, edges)[0] / len(fc)
    ht = np.histogram(ft, edges)[0] / len(ft)
    r = ht / np.maximum(hc, 1 / (2 * len(fc)))
    return lambda f: r[
        np.clip(np.searchsorted(edges, f, side="right") - 1, 0, len(r) - 1)
    ]


def weighted_sets(Pc, yc, Pt_est, Pt, yt):
    w = weights(feat(Pc), feat(Pt_est))
    wc = w(feat(Pc))
    wt = w(feat(Pt))
    s = 1 - tl(Pc, yc)
    o = np.argsort(s)
    ss, cw = s[o], np.cumsum(wc[o])
    need = (1 - A) * (wc.sum() + wt)
    idx = np.searchsorted(cw, need, side="left")
    thr = np.where(idx < len(ss), ss[np.minimum(idx, len(ss) - 1)], np.inf)
    inset = (1 - Pt) <= thr[:, None]
    return float(inset[np.arange(len(yt)), yt].mean()), float(inset.sum(1).mean())


def plain(Pc, yc, Pt, yt):
    t = q(1 - tl(Pc, yc))
    inset = (1 - Pt) <= t
    return float(inset[np.arange(len(yt)), yt].mean()), float(inset.sum(1).mean())
