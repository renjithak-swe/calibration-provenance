from pathlib import Path
import numpy as np
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
paths = Path("snapshot.txt").read_text().splitlines()
rows = list(csv.DictReader(open("audit.csv")))
fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.0), sharey=True)
names = {
    "mmlu_q15": "MMLU / Q1.5",
    "mmlu_q05": "MMLU / Q0.5",
    "mmlu_q3": "MMLU / Q3",
    "mmlu_olmo": "MMLU / OLMo",
    "mmlu_smol": "MMLU / Smol",
    "arc_q15": "ARC / Q1.5",
    "csqa_q15": "CSQA / Q1.5",
    "medmcqa_q15": "Med / Q1.5",
}
order = sorted(
    set(r["run"] for r in rows if r["arm"] == "label2"),
    key=lambda x: (list(names).index(x[:-3]), x[-1]),
)


def sc(p):
    with np.load(p) as z:
        return [1 - z["P" + s][np.arange(len(z["y" + s])), z["y" + s]] for s in "EUT"]


with open("intervals.csv", "w") as f:
    print("run,arm,did,lower,upper", file=f)
    for r, p in zip(rows, paths):
        a, b = sc(p), sc(Path(p).with_name("base.npz"))
        rng = np.random.default_rng(824)
        vals = []
        for _ in range(20):
            e, u, t = [rng.integers(n, size=(100, n)) for n in [1000, 1000, 2000]]

            def delta(z):
                q = lambda x, j: np.partition(x[j], 900, axis=1)[:, 900, None]
                return (
                    (z[2][t] <= q(z[0], e)).mean(1) - (z[2][t] <= q(z[1], u)).mean(1)
                ) * 100

            vals.extend(delta(a) - delta(b))
        l, h = np.percentile(vals, [2.5, 97.5])
        d = float(r["did"])
        print(r["run"], r["arm"], d, l, h, sep=",", file=f)
        if r["arm"] not in ("label2", "mismatch2"):
            continue
        k = int(r["arm"] == "mismatch2")
        ax = axes[k]
        j = order.index(r["run"])
        c = ["#21659c", "#c65127"][k]
        ax.plot([l, h], [j, j], lw=1.6, color=c)
        ax.scatter(d, j, s=17, color=c)
for ax, title in zip(axes, ["Letter", "Rephrased"]):
    ax.set(title=title, xlim=(-56, 4), xlabel="Adjusted change (points)")
    ax.axvline(0, color="gray", ls="--")
    ax.grid(axis="x", alpha=0.22)
    for j in range(1, len(order)):
        if order[j][:-3] != order[j - 1][:-3]:
            ax.axhline(j - 0.5, color="gray", alpha=0.18)
axes[0].set_yticks(range(len(order)), [names[k[:-3]] + "    " + k[-1] for k in order])
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig("intervals.pdf", bbox_inches="tight")
