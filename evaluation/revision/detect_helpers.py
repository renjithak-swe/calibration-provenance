import numpy as np
from scipy.stats import rankdata


def scores_by_detector(d, b):
    """(member scores, non-member scores) per detector; higher = member. Mirrors analyze.detectors."""
    ME, MU, bE, bU = d["ME"], d["MU"], b["ME"], b["MU"]
    n = len(ME)
    i = np.arange(n)
    ly = lambda x, s: np.log(x["P" + s][i, x["y" + s][:n]] + 1e-12)
    return {
        "loss": (ME[:, 0], MU[:, 0]),
        "MinK": (ME[:, 1], MU[:, 1]),
        "MinK++": (ME[:, 2], MU[:, 2]),
        "zlib": (ME[:, 0] / ME[:, 3], MU[:, 0] / MU[:, 3]),
        "ref": (ME[:, 0] - bE[:, 0], MU[:, 0] - bU[:, 0]),
        "prompt": (ME[:, 4], MU[:, 4]),
        "prompt-ref": (ME[:, 4] - bE[:, 4], MU[:, 4] - bU[:, 4]),
        "maxprob-ref": (
            d["PE"][:n].max(1) - b["PE"][:n].max(1),
            d["PU"][:n].max(1) - b["PU"][:n].max(1),
        ),
        "label-ref": (ly(d, "E") - ly(b, "E"), ly(d, "U") - ly(b, "U")),
        "label-conf": (ly(d, "E"), ly(d, "U")),
    }


def auc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    n, m = len(pos), len(neg)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * m)


def tpr(pos, neg, f):
    return (pos > np.quantile(neg, 1 - f, method="higher")).mean()
