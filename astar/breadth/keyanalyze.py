# Block G analysis: key-mismatch detection (G1) and repair (G2). CPU only. Run from astar/.
import numpy as np
import json
import sys
from sklearn.metrics import roc_auc_score

K = "results/breadth/keys"
A = 0.1
rng = np.random.default_rng(0)
out = {}


def q(s):
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - A)))
    return np.sort(s)[min(k, n) - 1]


def tl(P, y):
    return P[np.arange(len(y)), y]


def cover(Pc, yc, Pt, yt):
    t = q(1 - tl(Pc, yc))
    ins = (1 - Pt) <= t
    return float(ins[np.arange(len(yt)), yt].mean()), float(ins.sum(1).mean())


def resid_ridge(
    X, Y, fit, k=256, lam=1.0
):  # donor X -> audited Y, both reduced to k principal components fitted on the fit rows
    def pca(Z):
        mu = Z[fit].mean(0)
        _, _, Vt = np.linalg.svd(Z[fit] - mu, full_matrices=False)
        return (Z - mu) @ Vt[:k].T

    Xp, Yp = pca(X.astype(np.float64)), pca(Y.astype(np.float64))
    sd = Yp[fit].std(0) + 1e-9
    Yp = Yp / sd
    W = np.linalg.solve(
        Xp[fit].T @ Xp[fit] + lam * np.eye(Xp.shape[1]), Xp[fit].T @ Yp[fit]
    )
    return np.linalg.norm(Yp - Xp @ W, axis=1)


base = np.load(f"{K}/q15_s0/keys_base.npz")
layers = [int(x) for x in base["layers"]]
try:
    donor = np.load(f"{K}/smol_s0/keys_base.npz")
except Exception:
    donor = None
nE = nU = 1000
iE, iU, iT = np.arange(0, 1000), np.arange(1000, 2000), np.arange(2000, 4000)
p = rng.permutation(iT)
Tfit, Tref = p[:1000], p[1000:]
sel = np.r_[iE[:300], iU[:300]]
hold = np.r_[iE[300:], iU[300:]]
lab = lambda idx: (idx < 1000).astype(int)
for arm in sys.argv[1:] or ["label2", "full2"]:
    try:
        ex = np.load(f"{K}/q15_s0/keys_{arm}.npz")
        d = dict(np.load(f"{K}/q15_s0/{arm}.npz"))
    except Exception as e:
        print("missing", arm, e)
        continue
    res = {}
    for dname, D in (("same-model", base), ("other-family", donor)):
        if D is None:
            continue
        cand = {}
        for feat in ("last", "mean"):
            for li, L in enumerate(layers):
                Y = ex[feat][:, li]
                if dname == "same-model":
                    cand[(feat, L, "diff")] = np.linalg.norm(
                        Y.astype(np.float64) - D[feat][:, li].astype(np.float64), axis=1
                    )
                lj = min(li, D[feat].shape[1] - 1)
                cand[(feat, L, "ridge")] = resid_ridge(D[feat][:, lj], Y, Tfit)
        aucs = {k: roc_auc_score(lab(sel), v[sel]) for k, v in cand.items()}
        best = max(aucs, key=aucs.get)
        s = cand[best]
        r = {
            "chosen": list(map(str, best)),
            "auc_select": float(aucs[best]),
            "auc_holdout": float(roc_auc_score(lab(hold), s[hold])),
            "auc_by_config": {
                "/".join(map(str, k)): round(
                    float(roc_auc_score(lab(hold), v[hold])), 3
                )
                for k, v in cand.items()
            },
        }
        thr = np.quantile(s[Tref], 0.95)
        tr = Tref - 2000
        Pt, yt = d["PT"][tr], d["yT"][tr]
        e_, u_ = np.arange(300, 800), np.arange(300, 800)
        keepE, keepU = s[iE[e_]] <= thr, s[iU[u_]] <= thr
        Pm = np.r_[d["PE"][e_], d["PU"][u_]]
        ym = np.r_[d["yE"][e_], d["yU"][u_]]
        keep = np.r_[keepE, keepU]
        r.update(
            flag_rate_exposed=float(1 - keepE.mean()),
            flag_rate_unexposed=float(1 - keepU.mean()),
            flag_rate_test=0.05,
            half_exposed_naive=cover(Pm, ym, Pt, yt),
            half_exposed_repaired=cover(Pm[keep], ym[keep], Pt, yt),
            n_kept=int(keep.sum()),
            fresh_only=cover(d["PU"][u_], d["yU"][u_], Pt, yt),
            all_exposed_naive=cover(d["PE"][e_], d["yE"][e_], Pt, yt),
            all_exposed_repaired=cover(d["PE"][e_][keepE], d["yE"][e_][keepE], Pt, yt)
            if keepE.sum() >= 30
            else None,
            n_kept_all_exposed=int(keepE.sum()),
        )
        res[dname] = r
        print(
            f"== {arm} donor {dname}: chosen {best} AUC select {r['auc_select']:.3f} holdout {r['auc_holdout']:.3f} | flagged exposed {r['flag_rate_exposed']:.2f} unexposed {r['flag_rate_unexposed']:.2f}"
        )
        print(
            "   half-exposed set: naive %.3f/%.2f -> repaired %.3f/%.2f (kept %d) | fresh only %.3f/%.2f | all-exposed naive %.3f -> repaired %s (kept %d)"
            % (
                *r["half_exposed_naive"],
                *r["half_exposed_repaired"],
                r["n_kept"],
                *r["fresh_only"],
                r["all_exposed_naive"][0],
                r["all_exposed_repaired"],
                r["n_kept_all_exposed"],
            )
        )
        print("   holdout AUC by config:", json.dumps(r["auc_by_config"]))
    out[arm] = res
json.dump(out, open("results/breadth/keys/analysis.json", "w"), indent=1)
