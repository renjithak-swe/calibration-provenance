from pathlib import Path
import numpy as np
import json
import csv

out = Path(__file__).resolve().parent
files = out / "snapshot.txt"


def main():
    rows = []
    for path in files.read_text().splitlines():
        p = out / path
        d = p.parent
        meta = json.loads((d / "meta.json").read_text())
        assert len(set(sum([meta[s] for s in "EUT"], []))) == 4000
        b = np.load(d / "base.npz")
        a = np.load(p)
        rng = np.random.default_rng(123)
        draws = [[rng.choice(1000, 800, False) for i in range(100)] for s in "EU"]

        def stats(z):
            v = []
            for s, n in zip("EUT", [1000, 1000, 2000]):
                P = z["P" + s]
                y = z["y" + s]
                assert (
                    len(y) == n
                    and np.array_equal(y, b["y" + s])
                    and P.min() >= 0
                    and np.allclose(P.sum(1), 1, atol=1e-5)
                )
                v.append((P.argmax(1) == y).mean() * 100)
                if s == "E":
                    S = []
                S.append(1 - P[np.arange(n), y])
            for j, x in enumerate(S[:2]):
                for k in [901, 900]:
                    q = np.sort(x)[k]
                    sets = (1 - P) <= q
                    v.extend(
                        [
                            (S[2] <= q).mean() * 100,
                            sets.sum(1).mean(),
                            (~sets.any(1)).mean() * 100,
                        ]
                    )
                v.append(
                    (S[2][:, None] <= np.sort(x[draws[j]], axis=1)[:, 720]).mean() * 100
                )
            return np.array(v)

        u = stats(b)
        t = stats(a)
        h = t - u
        assert u[2] >= 100 / a["PT"].shape[1] + 10
        name = d.name
        r = dict(
            run=name,
            arm=p.stem,
            baseT=u[2],
            accT=t[2],
            baseE=u[0],
            accE=t[0],
            baseCovE=u[6],
            covE=t[6],
            covU=t[13],
            sizeE=t[7],
            sizeU=t[14],
            empty=t[8],
            gap=h[0] - h[1],
            did=h[6] - h[13],
            legacy=h[3] - h[10],
            sub=h[9] - h[16],
        )
        rows.append(r)
    with open(out / "audit.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=r)
        w.writeheader()
        w.writerows(rows)
    for group in [
        rows[:-15],
        rows[-15:],
        [r for r in rows[:-15] if r["run"].endswith("0")],
    ]:
        for k in ["did", "sub"]:
            x = np.array([r["gap"] for r in group])
            y = np.array([r[k] for r in group])
            print(
                len(x),
                k,
                abs(y + 0.9 * x).mean(),
                np.corrcoef(x, y)[0, 1],
                max(r["accE"] for r in group),
            )
    print("rank sensitivity", max(abs(r["did"] - r["legacy"]) for r in rows))
    for arm in sorted(set(r["arm"] for r in rows[-15:])):
        print(
            arm,
            np.round(
                np.mean(
                    [list(r.values())[2:] for r in rows[-15:] if r["arm"] == arm], 0
                ),
                2,
            ),
        )
    new = rows[:-15]
    for g in [True, False]:
        a = [r for r in new if (r["accE"] >= 98) == g]
        print(g, len(a), np.mean([abs(r["did"] + 0.9 * r["gap"]) for r in a]))
    mix = []
    for i in range(3):
        d = out / Path("results/realdose/mmlu_q15_s" + str(i))
        rng = np.random.default_rng(42)

        def score(z, s):
            return 1 - z["P" + s][np.arange(len(z["y" + s])), z["y" + s]]

        b, a = [
            [score(z, s) for s in "EUT"]
            for z in [np.load(d / "base.npz"), np.load(d / "label2.npz")]
        ]
        mix.append(
            [
                np.mean(
                    [
                        (
                            a[2]
                            <= np.sort(
                                np.r_[
                                    rng.choice(a[0], n, False),
                                    rng.choice(a[1], 1000 - n, False),
                                ]
                            )[900]
                        ).mean()
                        * 100
                        for _ in range(500)
                    ]
                )
                for n in [0, 100, 300, 500, 750, 1000]
            ]
        )
        dist = []
        for _ in range(2000):
            e, u, t = [rng.integers(n, size=n) for n in (1000, 1000, 2000)]

            def delta(z):
                return sum(
                    sign * (z[2][t] <= np.partition(z[j][ix], 900)[900]).mean() * 100
                    for j, (sign, ix) in enumerate([(1, e), (-1, u)])
                )

            dist.append(delta(a) - delta(b))
        print(i, np.percentile(dist, [2.5, 97.5]))
    print(np.mean(mix, 0))


if __name__ == "__main__":
    main()
