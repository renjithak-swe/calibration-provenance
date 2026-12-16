# Block D analysis. EXPLORATORY: the registered >=80% S+ match rate was not met. CPU only. Run from astar/.
import json
import sys
import numpy as np

sys.path.insert(0, "revision")
from common import qhat, ci

R, D = "results/olmo_real/", "results/revision/rematch/"
EL = np.array(json.load(open(R + "sets.json"))["EL"])
found = set(map(int, json.load(open(R + "smol_match.json"))["found_ids"]))
plus = np.array([int(e) in found for e in EL])
pairs = json.load(open(D + "pairs.json"))["pairs_elpos_partner"]
a = np.array([x for x, _ in pairs])
b = np.array([y for _, y in pairs])
sp = plus[a]
i = np.arange(len(a))
z = np.load(D + "proxy_qwen3b.npz")
yEL = np.load(R + "qwen15.npz")["yEL"]
conf = z["P"][:1000][np.arange(1000), yEL]
assert (z["ids"][:1000] == EL).all()
m = np.zeros(1000, bool)
m[a] = True
out = {
    "matched": {
        "S+": [int((m & plus).sum()), int(plus.sum())],
        "S-": [int((m & ~plus).sum()), int((~plus).sum())],
    },
    "proxy_conf": {
        k: {
            "n": int(s.sum()),
            "mean": float(conf[s].mean()),
            "median": float(np.median(conf[s])),
            "share_below_0.5": float((conf[s] < 0.5).mean()),
        }
        for k, s in [
            ("S+", plus),
            ("S-", ~plus),
            ("S+ matched", plus & m),
            ("S+ unmatched", plus & ~m),
        ]
    },
    "models": {},
}
RNG = np.random.default_rng(20261210)
B = 2000
for tag in ("olmo_instruct", "olmo_sft", "qwen15", "smol17"):
    o = np.load(R + tag + ".npz")
    n = np.load(D + tag + ".npz")
    assert (n["ids"] == b).all() and (o["yEL"] == yEL).all()
    y = yEL[a]
    PE = o["PEL"][a]
    PM = n["P"]
    sE, sM = 1 - PE[i, y], 1 - PM[i, y]
    PT = 1 - o["PT"][np.arange(len(o["yT"])), o["yT"]]
    gap = lambda j, t: 100 * ((t <= qhat(sE[j])).mean() - (t <= qhat(sM[j])).mean())
    sub = {"all": i, "S+": i[sp], "S-": i[~sp]}
    boot = {k: [] for k in sub}
    for _ in range(B):
        t = PT[RNG.integers(0, len(PT), len(PT))]
        for k, s in sub.items():
            boot[k].append(gap(RNG.choice(s, len(s)), t))
    r = {
        k: {
            "n": len(s),
            "gap": float(gap(s, PT)),
            "ci": ci(boot[k]),
            "acc_EL": float((PE.argmax(1) == y)[s].mean()),
            "acc_partner": float((PM.argmax(1) == y)[s].mean()),
        }
        for k, s in sub.items()
    }
    r["S+ minus S-"] = {
        "gap": r["S+"]["gap"] - r["S-"]["gap"],
        "ci": ci(np.array(boot["S+"]) - boot["S-"]),
    }
    out["models"][tag] = r
q = out["models"]["qwen15"]
out["D0_balance_diff"] = {
    k: abs(q[k]["acc_EL"] - q[k]["acc_partner"]) for k in ("S+", "S-")
}
json.dump(out, open("results/revision/rematch_verdicts.json", "w"), indent=1)
print(json.dumps(out))

# Post hoc, not registered: S+ is almost all Animal, so repeat S+ vs S- inside that class (9 = Animal).
an = yEL[a] == 9
W = {
    "n_Animal": {"S+": int((an & sp).sum()), "S-": int((an & ~sp).sum())},
    "class_of_S+": {
        int(c): int(n) for c, n in zip(*np.unique(yEL[plus], return_counts=True))
    },
    "models": {},
}
for tag in ("olmo_instruct", "olmo_sft", "qwen15", "smol17"):
    o = np.load(R + tag + ".npz")
    n = np.load(D + tag + ".npz")
    y = yEL[a]
    sE, sM = 1 - o["PEL"][a][i, y], 1 - n["P"][i, y]
    PT = 1 - o["PT"][np.arange(len(o["yT"])), o["yT"]]
    gap = lambda j, t: 100 * ((t <= qhat(sE[j])).mean() - (t <= qhat(sM[j])).mean())
    s1, s0 = i[an & sp], i[an & ~sp]
    bt = [(PT[RNG.integers(0, len(PT), len(PT))]) for _ in range(B)]
    g = np.array(
        [[gap(RNG.choice(s1, len(s1)), t), gap(RNG.choice(s0, len(s0)), t)] for t in bt]
    )
    W["models"][tag] = {
        "S+": [float(gap(s1, PT)), ci(g[:, 0])],
        "S-": [float(gap(s0, PT)), ci(g[:, 1])],
        "S+ minus S-": [float(gap(s1, PT) - gap(s0, PT)), ci(g[:, 0] - g[:, 1])],
    }
out["within_Animal_posthoc"] = W
json.dump(out, open("results/revision/rematch_verdicts.json", "w"), indent=1)
print(json.dumps(W))

# SmolLM2 minus Qwen on the same S+ pairs (post hoc), same pair and T resamples for both models.
rng = np.random.default_rng(20261211)
s1 = i[sp]
y = yEL[a]


def scores(tag):
    o = np.load(R + tag + ".npz")
    n = np.load(D + tag + ".npz")
    return (
        1 - o["PEL"][a][i, y],
        1 - n["P"][i, y],
        1 - o["PT"][np.arange(len(o["yT"])), o["yT"]],
    )


sm, qw = scores("smol17"), scores("qwen15")
gp = lambda m, j, t: (
    100 * ((m[2][t] <= qhat(m[0][j])).mean() - (m[2][t] <= qhat(m[1][j])).mean())
)
d = []
for _ in range(B):
    j, t = rng.choice(s1, len(s1)), rng.integers(0, len(sm[2]), len(sm[2]))
    d.append(gp(sm, j, t) - gp(qw, j, t))
allT = np.arange(len(sm[2]))
out["smol_minus_qwen_S+"] = {
    "n": len(s1),
    "diff": float(gp(sm, s1, allT) - gp(qw, s1, allT)),
    "ci": ci(d),
}
json.dump(out, open("results/revision/rematch_verdicts.json", "w"), indent=1)
print(out["smol_minus_qwen_S+"])
