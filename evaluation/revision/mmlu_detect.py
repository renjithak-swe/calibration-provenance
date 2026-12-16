# Block M: the ten detectors on the saved MMLU caches (seeds 0, 1). CPU only. Run from astar/.
import json
import sys
import numpy as np

sys.path.insert(0, "revision")
from detect_helpers import scores_by_detector, auc, tpr

R = "results/revision/mmlu"
out = {}
for s in (0, 1):
    z = lambda ck: np.load(f"{R}/mmlu_q15_s{s}/{ck}.npz")
    out[s] = {
        ck: {
            n: {
                "auc": float(auc(*map(np.asarray, p))),
                "tpr5": float(tpr(*map(np.asarray, p), 0.05)),
            }
            for n, p in scores_by_detector(z(ck), z("base")).items()
        }
        for ck in ("text6", "label2", "full2")
    }
TEXT = ("loss", "zlib", "MinK", "MinK++", "prompt")
v = {
    "M1": all(out[s]["label2"][d]["tpr5"] <= 0.10 for s in out for d in TEXT),
    "M2": all(out[s]["full2"][d]["tpr5"] <= 0.10 for s in out for d in TEXT),
    "M3": all(out[s]["text6"]["MinK"]["tpr5"] >= 0.80 for s in out),
}
json.dump(
    {"seeds": out, "pass": v},
    open("results/revision/mmlu_detectors.json", "w"),
    indent=1,
)
print(v)
for ck in ("text6", "label2", "full2"):
    print(ck)
    for n in out[0][ck]:
        print(
            f"  {n:12s}",
            "  ".join(
                f"AUC {out[s][ck][n]['auc']:.2f} TPR {out[s][ck][n]['tpr5']:.2f}"
                for s in out
            ),
        )
