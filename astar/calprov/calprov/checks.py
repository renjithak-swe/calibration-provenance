"""Layer 3 + orchestration. check_pipeline combines lineage, fingerprints and (optional) statistical checks into a
risk verdict whose tiers follow the empirical audit: text-only exposure has no consistent coverage effect, label
leakage lowers coverage by several points and is invisible to text membership tests.
Verdicts: FRESH | TEXT_EXPOSED (low risk) | LABEL_LEAKED (recalibrate on fresh data) | UNKNOWN (no lineage; statistical only)."""
import numpy as np
def model_based_coverage(P_deploy, q):
    """Label-free estimate of coverage: expected model probability mass inside the LAC sets."""
    S = (1 - P_deploy) <= q; return float((P_deploy * S).sum(1).mean())
def label_reference_gap(P_cal, y_cal, P_cal_ref):
    """Label-aware check: mean log p_y under the deployed model minus a reference (pre-fine-tune) model."""
    i = np.arange(len(y_cal)); return float(np.mean(np.log(P_cal[i, y_cal] + 1e-12) - np.log(P_cal_ref[i, y_cal] + 1e-12)))
def check_pipeline(lineage=None, calib=None, model=None, fp=None, cal_items=None, stats=None, frac_threshold=0.01):
    rep = {"layers": {}}
    if lineage is not None:
        f = lineage.freshness(calib, model); rep["layers"]["lineage"] = f
    if fp is not None and cal_items is not None:
        kinds = [fp.query(t, y)[0] for t, y in cal_items]; n = len(kinds)
        rep["layers"]["fingerprint"] = {k: kinds.count(k) / n for k in ("none", "text", "text+label")}
    if stats is not None: rep["layers"]["stats"] = stats
    fpl = rep["layers"].get("fingerprint")
    if fpl and fpl["text+label"] > frac_threshold: v = "LABEL_LEAKED"
    elif fpl and fpl["text"] > frac_threshold: v = "TEXT_EXPOSED"
    elif "lineage" in rep["layers"] and not rep["layers"]["lineage"]["fresh"]: v = "LABEL_LEAKED" if fpl is None else "TEXT_EXPOSED"
    elif "lineage" in rep["layers"] or fpl: v = "FRESH"
    else: v = "UNKNOWN"
    rep["verdict"] = v; return rep
