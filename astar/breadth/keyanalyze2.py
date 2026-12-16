# Block G, second analysis (written after the norm-based score failed): use the direction of the mismatch.
# (1) ceiling: linear probe on (exposed - base) hidden-state differences trained with exposure labels, per layer.
# (2) label-free: classifier separating calibration items from unlabelled test items on the same differences (cross-fitted),
#     layer chosen by that classifier's own AUC; its score ranks calibration items; drop those above the 95th percentile of test scores.
import numpy as np
import json
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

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
    return round(float(ins[np.arange(len(yt)), yt].mean()), 3), round(
        float(ins.sum(1).mean()), 2
    )


def prep(X, fit):
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    return (X - mu) / sd


def clf():
    return LogisticRegression(C=0.01, max_iter=300)


def oof(X, y, seed=0):
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        s[te] = clf().fit(X[tr], y[tr]).decision_function(X[te])
    return s


base = np.load(f"{K}/q15_s0/keys_base.npz")
layers = [int(x) for x in base["layers"]]
iE, iU, iT = np.arange(0, 1000), np.arange(1000, 2000), np.arange(2000, 4000)
p = rng.permutation(iT)
Ta, Tb = p[:1000], p[1000:]
for arm in sys.argv[1:] or ["label2", "full2"]:
    try:
        ex = np.load(f"{K}/q15_s0/keys_{arm}.npz")
        d = dict(np.load(f"{K}/q15_s0/{arm}.npz"))
    except Exception as e:
        print("missing", arm, e)
        continue
    res = {"ceiling": {}, "labelfree": {}}
    for feat in ("last", "mean"):
        for li, L in enumerate(layers):
            D = ex[feat][:, li].astype(np.float32) - base[feat][:, li].astype(
                np.float32
            )
            D = prep(D, Ta)
            # (1) ceiling with exposure labels: train on 300+300, test on 700+700
            tr = np.r_[iE[:300], iU[:300]]
            te = np.r_[iE[300:], iU[300:]]
            res["ceiling"][f"{feat}/{L}"] = round(
                float(
                    roc_auc_score(
                        (te < 1000).astype(int),
                        clf()
                        .fit(D[tr], (tr < 1000).astype(int))
                        .decision_function(D[te]),
                    )
                ),
                3,
            )
            # (2) label-free on a half-exposed calibration set (500 E + 500 U) against 1,000 unlabelled test items
            cal = np.r_[iE[300:800], iU[300:800]]
            idx = np.r_[cal, Ta]
            y = np.r_[np.ones(len(cal)), np.zeros(len(Ta))].astype(int)
            s = oof(D[idx], y)
            sc, st = s[: len(cal)], s[len(cal) :]
            thr = np.quantile(st, 0.95)
            keep = sc <= thr
            isE = (cal < 1000).astype(int)
            tb = Tb - 2000
            Pt, yt = d["PT"][tb], d["yT"][tb]
            e_, u_ = np.arange(300, 800), np.arange(300, 800)
            Pm = np.r_[d["PE"][e_], d["PU"][u_]]
            ym = np.r_[d["yE"][e_], d["yU"][u_]]
            # all-exposed calibration set against the same test items
            idx2 = np.r_[iE[300:800], Ta]
            y2 = np.r_[np.ones(500), np.zeros(len(Ta))].astype(int)
            s2 = oof(D[idx2], y2)
            res["labelfree"][f"{feat}/{L}"] = {
                "cal_vs_test_auc": round(float(roc_auc_score(y, s)), 3),
                "exposed_vs_unexposed_auc": round(float(roc_auc_score(isE, sc)), 3),
                "flag_exposed": round(float(1 - keep[:500].mean()), 3),
                "flag_unexposed": round(float(1 - keep[500:].mean()), 3),
                "naive": cover(Pm, ym, Pt, yt),
                "repaired": cover(Pm[keep], ym[keep], Pt, yt),
                "kept": int(keep.sum()),
                "fresh": cover(d["PU"][u_], d["yU"][u_], Pt, yt),
                "all_exposed_cal_vs_test_auc": round(float(roc_auc_score(y2, s2)), 3),
            }
            print(
                arm,
                f"{feat}/{L}",
                "ceiling",
                res["ceiling"][f"{feat}/{L}"],
                json.dumps(res["labelfree"][f"{feat}/{L}"]),
                flush=True,
            )
    best = max(res["labelfree"], key=lambda k: res["labelfree"][k]["cal_vs_test_auc"])
    res["chosen_labelfree"] = best
    print(
        "==",
        arm,
        "ceiling best",
        max(res["ceiling"].items(), key=lambda kv: kv[1]),
        "| label-free chosen",
        best,
        json.dumps(res["labelfree"][best]),
        flush=True,
    )
    out[arm] = res
json.dump(out, open(f"{K}/analysis2.json", "w"), indent=1)
