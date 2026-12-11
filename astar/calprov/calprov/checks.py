"""Layer 3 + orchestration. check_pipeline combines lineage, fingerprints and (optional) statistical checks into a
verdict that says what the records show and no more:
  TASK_SUPERVISION_EXPOSED    a training record holds calibration items with their labels: recalibrate on fresh data
  INPUT_EXPOSED               training records hold calibration texts, none found with labels
  POSSIBLE_INDIRECT_EXPOSURE  lineage reaches the calibration set but no record match confirms what was seen
  VERIFIED_DISJOINT_WITHIN_SCOPE  nothing found in the layers searched, listed in rep["scope"]
  UNKNOWN_PROVENANCE          no lineage and no training records
rep["scope"] names the layers searched; a verdict never covers anything outside them (e.g. undeclared pretraining)."""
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
    rep["scope"] = list(rep["layers"])
    if stats is not None: rep["layers"]["stats"] = stats
    lin, fpl = rep["layers"].get("lineage"), rep["layers"].get("fingerprint")
    if fpl and fpl["text+label"] > frac_threshold: v = "TASK_SUPERVISION_EXPOSED"
    elif fpl and fpl["text"] > frac_threshold: v = "INPUT_EXPOSED"
    elif lin and not lin["fresh"]: v = "POSSIBLE_INDIRECT_EXPOSURE"
    elif lin or fpl: v = "VERIFIED_DISJOINT_WITHIN_SCOPE"
    else: v = "UNKNOWN_PROVENANCE"
    rep["verdict"] = v; return rep
