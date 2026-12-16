from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent


def scores(path, aps):
    with np.load(path) as z:
        for s in "EUT":
            p = z["P" + s]
            y = z["y" + s]
            if aps:
                order = np.argsort(-p, axis=1, kind="stable")
                v = np.take_along_axis(p, order, 1).astype(float).cumsum(1)
                v[:, -1] = 1
                a = np.take_along_axis(v, order.argsort(1), 1)
            else:
                a = 1 - p
            yield a, a[np.arange(len(y)), y]


def cov(path, aps, k):
    (_, e), (_, u), (A, t) = scores(path, aps)
    return np.array(
        [(t <= np.sort(x)[k - 1]).mean() * 100 for x in [e, u]]
        + [(A <= np.sort(x)[k - 1]).sum(1).mean() for x in [e, u]]
    )


for aps, k in [(False, 801), (False, 901), (False, 951), (True, 901)]:
    stats = []
    for path in (out / "snapshot.txt").read_text().splitlines():
        p = Path(path)
        if p.stem != "label2":
            continue
        a = cov(p, aps, k)
        b = cov(p.with_name("base.npz"), aps, k)
        diff = a - b
        stats.append([*a[:2], diff[0] - diff[1], *a[2:]])
    print(
        aps,
        k,
        len(stats),
        np.mean(stats[-3:], 0),
        np.min(stats, 0)[2],
        np.max(stats, 0)[2],
    )
