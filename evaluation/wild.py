# In-the-wild check of transported calibration on the natural-exposure data (DBpedia-14; items found with labels in SmolTalk = S+).
# No exposure is induced. Saved outputs only. EXPLORATORY (post hoc, small n). Run from astar/.
import json
import numpy as np

R, D = "results/olmo_real/", "results/revision/rematch/"
A = 0.1
EPS = 1e-9
EL = np.array(json.load(open(R + "sets.json"))["EL"])
found = set(map(int, json.load(open(R + "smol_match.json"))["found_ids"]))
plus = np.array([int(e) in found for e in EL])
pairs = json.load(open(D + "pairs.json"))["pairs_elpos_partner"]
a = np.array([x for x, _ in pairs])
sp = plus[a]
i = np.arange(len(a))


def q(s):
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - A)))
    return np.sort(s)[min(k, n) - 1]


def tl(P, y):
    return P[np.arange(len(y)), y]


def sm(L):
    L = L - L.max(1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(1, keepdims=True)


lg = lambda P: np.log(P + EPS)


def fit(X, Y):
    Xb = np.c_[X, np.ones(len(X))]
    W = np.linalg.lstsq(Xb, Y, rcond=None)[0]
    return lambda Z: np.c_[Z, np.ones(len(Z))] @ W


def temp(L, target):
    lo, hi = 0.05, 20.0
    for _ in range(40):
        t = (lo * hi) ** 0.5
        if sm(L * t).max(1).mean() < target:
            lo = t
        else:
            hi = t
    return t


L = {
    t: (np.load(R + t + ".npz"), np.load(D + t + ".npz"))
    for t in ("smol17", "qwen15", "olmo_instruct")
}
import os

if os.path.exists(
    "results/breadth/wild/smol_base.npz"
):  # block H: same-family donor from before SmolTalk
    z = np.load("results/breadth/wild/smol_base.npz")
    assert (z["ids"] == L["smol17"][1]["ids"]).all()
    L["smol_base"] = (
        {"PEL": z["PEL"], "PT": z["PT"], "yT": L["smol17"][0]["yT"]},
        {"P": z["P"]},
    )
if os.path.exists(
    "results/breadth/wild/smol_base_plain.npz"
):  # block H: same-family donor from before SmolTalk
    z = np.load("results/breadth/wild/smol_base_plain.npz")
    assert (z["ids"] == L["smol17"][1]["ids"]).all()
    L["smol_base_plain"] = (
        {"PEL": z["PEL"], "PT": z["PT"], "yT": L["smol17"][0]["yT"]},
        {"P": z["P"]},
    )
yEL = L["qwen15"][0]["yEL"]
y = yEL[a]
out = []
rng = np.random.default_rng(0)
for aud in L:
    for don in L:
        if don == aud:
            continue
        oa, na = L[aud]
        od, nd = L[don]
        assert (oa["yT"] == od["yT"]).all()
        p = np.random.default_rng(0).permutation(len(oa["yT"]))
        Ta, Tb = p[: len(p) // 2], p[len(p) // 2 :]
        g = fit(lg(od["PT"][Ta]), lg(oa["PT"][Ta]))
        r2 = (
            1
            - ((g(lg(od["PT"][Tb])) - lg(oa["PT"][Tb])) ** 2).sum()
            / ((lg(oa["PT"][Tb]) - lg(oa["PT"][Tb]).mean(0)) ** 2).sum()
        )
        print(
            aud,
            "donor",
            don,
            "map R2 %.2f donor acc_T %.3f"
            % (r2, (od["PT"].argmax(1) == oa["yT"]).mean()),
        )
        t = temp(g(lg(od["PT"][Ta])), oa["PT"][Ta].max(1).mean())
        sT = 1 - tl(oa["PT"][Tb], oa["yT"][Tb])
        PTb = oa["PT"][Tb]

        def stats(idx, tb=None):
            tb = np.arange(len(sT)) if tb is None else tb
            c = lambda thr: (
                float((sT[tb] <= thr).mean()),
                float(((1 - PTb[tb]) <= thr).sum(1).mean()),
            )
            tr = lambda P: q(1 - tl(sm(g(lg(P)) * t), y[idx]))
            return {
                "naive_found": c(q(1 - tl(oa["PEL"][a][idx], y[idx]))),
                "naive_partner": c(q(1 - tl(na["P"][idx], y[idx]))),
                "transported_found": c(tr(od["PEL"][a][idx])),
                "transported_partner": c(tr(nd["P"][idx])),
            }

        for name, s in (("S+", i[sp]), ("S-", i[~sp])):
            r = stats(s)
            boot = []
            for _ in range(1000):
                b = stats(rng.choice(s, len(s)), rng.integers(0, len(sT), len(sT)))
                boot.append(
                    [
                        b["naive_found"][0] - b["naive_partner"][0],
                        b["transported_found"][0] - b["transported_partner"][0],
                        b["naive_found"][1] - b["transported_found"][1],
                        b["naive_partner"][1] - b["transported_partner"][1],
                    ]
                )
            ci = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
            r.update(audited=aud, donor=don, subset=name, n=int(len(s)), ci=ci.tolist())
            out.append(r)
            print(
                "%-13s donor %-13s %s n=%d | naive: found %.3f/%.2f partner %.3f/%.2f gap %+.1f [%+.1f, %+.1f] | transported: found %.3f/%.2f partner %.3f/%.2f gap %+.1f [%+.1f, %+.1f] | size deficit found %+.2f [%+.2f, %+.2f] partner %+.2f [%+.2f, %+.2f]"
                % (
                    aud,
                    don,
                    name,
                    len(s),
                    *r["naive_found"],
                    *r["naive_partner"],
                    100 * (r["naive_found"][0] - r["naive_partner"][0]),
                    100 * ci[0][0],
                    100 * ci[1][0],
                    *r["transported_found"],
                    *r["transported_partner"],
                    100 * (r["transported_found"][0] - r["transported_partner"][0]),
                    100 * ci[0][1],
                    100 * ci[1][1],
                    r["naive_found"][1] - r["transported_found"][1],
                    ci[0][2],
                    ci[1][2],
                    r["naive_partner"][1] - r["transported_partner"][1],
                    ci[0][3],
                    ci[1][3],
                )
            )
json.dump(out, open("results/breadth/wild.json", "w"), indent=1)
