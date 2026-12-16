from pathlib import Path
from collections import defaultdict
import json
import csv
import numpy as np
from transport import run
from weights import weighted_sets
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)
blue, orange, green = "#21659c", "#c65127", "#157965"


def save(f, n):
    f.tight_layout()
    f.savefig(n + ".pdf", bbox_inches="tight")
    plt.close(f)


def line(stream, values):
    csv.writer(stream).writerow(values)


def sc(a, s):
    return 1 - a["P" + s][np.arange(len(a["y" + s])), a["y" + s]]


def score(a):
    e, u, t = [sc(a, s) for s in "EUT"]
    return np.array([(t <= np.sort(x)[900]).mean() * 100 for x in [e, u]])


def load(p):
    with np.load(p) as z:
        return dict(z)


paths = [Path(x) for x in Path("snapshot.txt").read_text().splitlines()]
mm = json.load(open("mmlu.json"))
groups = defaultdict(list)
subjects = defaultdict(list)
tr = defaultdict(list)
cross = defaultdict(list)
fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.1))
for p in paths:
    d = p.parent
    m = json.load(open(d / "meta.json"))
    key = d.name[:-3]
    a = load(p)
    b = load(d / "base.npz")
    e, u, t = [sc(a, s) for s in "EUT"]
    qe, qu = np.sort(e)[900], np.sort(u)[900]
    size = ((1 - a["PT"]) <= qe).sum(1)
    order = sc(b, "T").argsort()[::-1].reshape(5, -1)
    loss = (t <= qu).astype(int) - (t <= qe)
    groups[key, p.stem].append(
        [
            *loss[order].mean(1) * 100,
            (size == 0).mean() * 100,
            (size == 1).mean() * 100,
            1 - qe,
            1 - qu,
        ]
    )
    if m["data"] == "mmlu":
        for s in "EUT":
            assert np.array_equal([mm[i][2] for i in m[s]], a["y" + s])
    if p.stem == "label2" and key in ["mmlu_q15", "medmcqa_q15"]:
        sub = [mm[i][1] for i in m["T"]] if key == "mmlu_q15" else m["subject_T"]
        for j, k in enumerate(sub):
            subjects[key, k].append(
                [
                    t[j] <= qu,
                    t[j] <= qe,
                    size[j] == 0,
                    a["PT"][j].argmax() == a["yT"][j],
                ]
            )
    if p.stem == "label2" and key == "mmlu_q15":
        keep = ~np.isin([mm[i][0] for i in m["T"]], [mm[i][0] for i in m["E"] + m["U"]])
        print(
            "dedup",
            d,
            2000 - keep.sum(),
            (t[keep] <= qe).mean(),
            (t[keep] <= qu).mean(),
            (np.array([mm[i][2] for i in m["T"]]) == a["yT"]).all(),
        )
        rng = np.random.default_rng(42)
        curve = []
        for n in range(0, 1001, 50):
            curve.append(
                np.mean(
                    [
                        (
                            t
                            <= np.sort(
                                np.r_[
                                    rng.choice(e, n, False),
                                    rng.choice(u, 1000 - n, False),
                                ]
                            )[900]
                        ).mean()
                        * 100
                        for _ in range(200)
                    ]
                )
            )
        ax[1].plot(
            np.arange(0, 101, 5),
            curve,
            label="Seed " + str(m["seed"]),
            color=[blue, orange, green][m["seed"]],
        )
        if m["seed"] == 0:
            for x, c, label in zip(
                [e, u, t], [orange, blue, green], ["Exposed", "Reserved", "Test"]
            ):
                ax[0].plot(
                    np.sort(x), np.arange(1, len(x) + 1) / len(x), label=label, color=c
                )
            for v, c in [(qe, orange), (qu, blue)]:
                ax[0].axvline(v, color=c, ls=":")
            ax[0].axhline(0.9, ls="--", color="grey")
    r = run(str(d), p.stem, str(d / "base.npz"), "same")
    i, j = np.split(np.random.default_rng(0).permutation(2000), 2)
    w = weighted_sets(a["PE"], a["yE"], a["PT"][i], a["PT"][j], a["yT"][j])
    tr[key, p.stem].append(
        [
            r["exposed"],
            w,
            r["donor_scores_direct"],
            r["transported"],
            r["transported_temp"],
            r["fresh"],
        ]
    )
    if key in ["mmlu_q15", "mmlu_smol", "mmlu_olmo"] and p.stem in [
        "label2",
        "mismatch2",
    ]:
        for don in ["mmlu_smol", "mmlu_olmo"] if key == "mmlu_q15" else ["mmlu_q15"]:
            other = Path(
                "results",
                "realdose" if don == "mmlu_q15" else "breadth",
                don + d.name[-3:],
            )
            if not (other / "base.npz").exists():
                continue
            mm2 = json.load(open(other / "meta.json"))
            assert all(m[s] == mm2[s] for s in "EUT")
            r = run(str(d), p.stem, str(other / "base.npz"), don)
            cross[key, p.stem, don].append(
                [r["transported_temp"][0] * 100, r["transported_temp"][1], r["r2"]]
            )
ax[0].set(
    xlabel="True-label score",
    ylabel="Cumulative fraction",
    title="A   Score distributions (seed 0)",
)
ax[1].set(
    xlabel="Exposed calibration rows (%)",
    ylabel="Test coverage (%)",
    title="B   Partial overlap",
)
ax[1].axhline(90, ls="--", color="grey")
for q in ax:
    q.legend(frameon=False, fontsize=8)
save(fig, "mechanism")
with open("groups.csv", "w") as f, open("tr.csv", "w") as h:
    for k, v in groups.items():
        prefix = [k[0].replace("_", " "), k[1], len(v)]
        line(
            f,
            prefix
            + ["%.1f" % x for x in np.mean(v, 0)[:7]]
            + ["%.3f" % x for x in np.mean(v, 0)[7:]],
        )
        line(h, prefix + ["%.1f / %.2f" % (100 * c, z) for c, z in np.mean(tr[k], 0)])
with open("cross.csv", "w") as f:
    for k, v in cross.items():
        line(
            f,
            [s.replace("_", " ") for s in k]
            + [len(v)]
            + ["%.2f" % x for x in np.mean(v, 0)],
        )
for target in ["mmlu_q15", "medmcqa_q15"]:
    data = sorted(
        [
            (s, len(v), *np.mean(v, 0) * 100)
            for (k, s), v in subjects.items()
            if k == target and len(v) >= 40
        ],
        key=lambda x: x[3],
    )
    print(target, len(data), sum(x[3] < 50 for x in data), data[:2], data[-1])
    with open(target + ".csv", "w") as f:
        for s, n, *v in data:
            line(
                f,
                [s.replace("_", " "), n] + ["%.1f" % x for x in v],
            )
fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.15))
for sym, color, arms, label in [
    ("o", blue, ["label2"], "Letter"),
    ("^", orange, ["mismatch2"], "Rephrased"),
    ("s", green, ["label1", "qa2", "mix1", "full3", "full5", "full10"], "Other"),
]:
    data = [
        (float(x["gap"]), float(x["did"]))
        for x in csv.DictReader(open("audit.csv"))
        if x["arm"] in arms
    ]
    ax[0].scatter(*zip(*data), marker=sym, c=color, s=23, label=label, alpha=0.82)
ax[0].plot([0, 50], [0, -45], ls="--", color="grey")
ax[0].set(
    xlabel="Adjusted accuracy gap (points)",
    ylabel="Adjusted coverage change (points)",
    title="A   Fixed slope and observations",
)
for c, k, l in [
    (blue, "mmlu_q15", "MMLU"),
    (orange, "medmcqa_q15", "MedMCQA"),
    (green, "csqa_q15", "CommonsenseQA"),
]:
    ax[1].plot(
        range(1, 6), np.mean(groups[k, "label2"], 0)[:5], color=c, label=l, marker="o"
    )
ax[1].set(
    xlabel="Base true-label probability fifth",
    ylabel="Reserved minus exposed (points)",
    title="B   Coverage loss by confidence",
    xticks=range(1, 6),
)
for q in ax:
    q.legend(frameon=False, fontsize=8)
save(fig, "diagnostics")
for arm in ["text6", "label2", "full2"]:
    for d in sorted(Path("results/revision/mmlu").glob("*_s?")):
        a = load(d / (arm + ".npz"))
        b = load(d / "base.npz")
        print("historical", arm, score(a), np.diff(score(b) - score(a)))
