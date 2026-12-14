"""Signals for the auto-post calibrator, which estimates P(document fully correct)."""
import numpy as np
from p2l.checks import run_checks, CHECKS
from p2l.evaluate import KEY_FIELDS, ZERO_IF_MISSING, field_correct

def same(f, a, b):
    """Do two predictions agree on field f (same tolerance rules as the scorecard)?"""
    if f not in ZERO_IF_MISSING and (a is None or b is None): return a is None and b is None
    return bool(field_correct(f, a, b))

def features(d, p, q=None):
    """d: document; p: primary prediction (may carry _conf, _ocr_conf, _vendor_score); q: second model's prediction."""
    keys, ch, x = KEY_FIELDS[d["source"]], run_checks(p, d["locale"], d["source"]), {}
    for c in CHECKS:
        x[f"chk_{c}_pass"], x[f"chk_{c}_fail"] = float(ch[c] is True), float(ch[c] is False)
    mc = [v for v in ((p.get("_conf") or {}).get(f) for f in keys) if v is not None]
    oc = [v for v in ((p.get("_ocr_conf") or {}).get(f) for f in keys) if v is not None]
    x["conf_model_min"], x["conf_ocr_min"] = min(mc, default=0.0), min(oc, default=0.0)
    if q is not None:
        ag = [same(f, p.get(f), q.get(f)) for f in keys]
        x["agree_frac"], x["agree_all"] = float(np.mean(ag)), float(all(ag))
    x["vendor_score"] = float(p.get("_vendor_score") or 0.0) if d["source"] == "sroie" else 0.0
    x["is_cord"], x["n_items"] = float(d["source"] == "cord"), float(len(p.get("line_items") or []))
    return x, ch
