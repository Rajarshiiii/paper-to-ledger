"""Transparent auto-post rule: hard accounting rules + model agreement + one confidence dial.
POST only if: mandatory fields present AND total reconciles (when checkable) AND models agree
AND weakest key-field confidence (model and OCR) >= dial. Otherwise REVIEW with reasons."""
import pandas as pd
from p2l.checks import run_checks
from p2l.evaluate import KEY_FIELDS
from p2l.features import same
from p2l.calibrate import cp_upper

def gate_signals(d, p, q=None, use_conf=True):
    keys, ch = KEY_FIELDS[d["source"]], run_checks(p, d["locale"], d["source"])
    vals = [v for f in keys for v in ((p.get("_conf") or {}).get(f), (p.get("_ocr_conf") or {}).get(f)) if v is not None]
    return {"mandatory": ch["mandatory_present"], "reconciles": ch["total_reconciles"] is not False,
            "agree": True if q is None else all(same(f, p.get(f), q.get(f)) for f in keys),
            "confidence": min(vals, default=0.0) if use_conf else 1.0}

def decide(sig, dial):
    reasons = []
    if not sig["mandatory"]: reasons.append("missing mandatory field")
    if not sig["reconciles"]: reasons.append("total does not reconcile")
    if not sig["agree"]: reasons.append("models disagree")
    if sig["confidence"] < dial: reasons.append(f"low confidence ({sig['confidence']:.2f} < {dial:.2f})")
    return ("POST" if not reasons else "REVIEW"), reasons

def sweep(sigs, correct, grid):
    """For each dial setting: share posted, errors among posted, empirical risk, 95% upper bound."""
    rows = []
    for c in grid:
        post = [decide(s, c)[0] == "POST" for s in sigs]
        n, e = sum(post), sum(p and not ok for p, ok in zip(post, correct))
        rows.append({"dial": float(c), "coverage": n / len(sigs), "posted": n, "errors": e,
                     "risk": e / n if n else 0.0, "upper_95": cp_upper(e, n) if n else 1.0})
    return pd.DataFrame(rows)

def choose_dial(sw, ceiling):
    """Most coverage whose observed error rate on calib is within the ceiling (verified later on test)."""
    ok = sw[(sw.posted > 0) & (sw.risk <= ceiling)]
    return None if ok.empty else ok.sort_values(["coverage", "dial"], ascending=[False, True]).iloc[0].to_dict()
