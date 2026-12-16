# Transported calibration: predict the audited model's clean outputs on calibration items from a donor model's outputs, with a linear
# map fitted on unlabelled test questions; calibrate on the predicted scores. Saved probabilities only. Run from astar/.
import numpy as np
import os

A = 0.1
EPS = 1e-9


def q(s):
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - A)))
    return np.sort(s)[min(k, n) - 1]


def tl(P, y):
    return P[np.arange(len(y)), y]


def cov(thr, Pt, yt):
    ins = (1 - Pt) <= thr
    return float(ins[np.arange(len(yt)), yt].mean()), float(ins.sum(1).mean())


def sm(L):
    L = L - L.max(1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(1, keepdims=True)


def fit(Xd, Ye):  # OLS with intercept on log-probabilities
    X = np.c_[Xd, np.ones(len(Xd))]
    W = np.linalg.lstsq(X, Ye, rcond=None)[0]
    return lambda Z: np.c_[Z, np.ones(len(Z))] @ W


def temp(
    L, target
):  # temperature so that mean top probability matches the unlabelled target
    lo, hi = 0.05, 20.0
    for _ in range(40):
        t = (lo * hi) ** 0.5
        if sm(L * t).max(1).mean() < target:
            lo = t
        else:
            hi = t
    return t


def run(aud_dir, arm, donor_file, name):
    d = dict(np.load(f"{aud_dir}/{arm}.npz"))
    b = dict(np.load(donor_file))
    if not (np.array_equal(d["yT"], b["yT"]) and np.array_equal(d["yE"], b["yE"])):
        return None
    rng = np.random.default_rng(0)
    p = rng.permutation(len(d["yT"]))
    Ta, Tb = p[: len(p) // 2], p[len(p) // 2 :]
    lg = lambda P: np.log(P + EPS)
    g = fit(lg(b["PT"][Ta]), lg(d["PT"][Ta]))
    r2 = (
        1
        - ((g(lg(b["PT"][Tb])) - lg(d["PT"][Tb])) ** 2).sum()
        / ((lg(d["PT"][Tb]) - lg(d["PT"][Tb]).mean(0)) ** 2).sum()
    )
    Lc = g(lg(b["PE"]))
    t = temp(g(lg(b["PT"][Ta])), d["PT"][Ta].max(1).mean())
    Pt, yt = d["PT"][Tb], d["yT"][Tb]
    r = {
        "audited": os.path.basename(aud_dir),
        "arm": arm,
        "donor": name,
        "r2": round(float(r2), 2),
        "exposed": cov(q(1 - tl(d["PE"], d["yE"])), Pt, yt),
        "fresh": cov(q(1 - tl(d["PU"], d["yU"])), Pt, yt),
        "donor_scores_direct": cov(q(1 - tl(b["PE"], b["yE"])), Pt, yt),
        "transported": cov(q(1 - tl(sm(Lc), d["yE"])), Pt, yt),
        "transported_temp": cov(q(1 - tl(sm(Lc * t), d["yE"])), Pt, yt),
    }
    print(
        "%-13s %-9s donor %-12s R2 %.2f | exposed %.3f/%.2f | direct %.3f/%.2f | transported %.3f/%.2f | +temp %.3f/%.2f | fresh %.3f/%.2f"
        % (
            r["audited"],
            arm,
            name,
            r["r2"],
            *r["exposed"],
            *r["donor_scores_direct"],
            *r["transported"],
            *r["transported_temp"],
            *r["fresh"],
        )
    )
    return r
