"""One scorecard for every system. Predictions: {doc_id: {vendor_name, invoice_date, total, subtotal,
total_tax, discount, other_charges, line_items:[{description, quantity, unit_price, amount}]}} (normalised values)."""
import json
import pandas as pd
from rapidfuzz import fuzz
from p2l.normalise import norm_text
from p2l.paths import RESULTS

KEY_FIELDS = {"sroie": ["vendor_name", "invoice_date", "total"], "cord": ["subtotal", "total_tax", "total"], "live": ["vendor_name", "invoice_date", "total"]}
EXTRA_FIELDS = {"sroie": [], "cord": ["discount", "other_charges"]}
ZERO_IF_MISSING = {"total_tax", "discount", "other_charges"}      # absent on the receipt = 0
FIELD_ORDER = ["vendor_name", "invoice_date", "subtotal", "total_tax", "discount", "other_charges", "total"]

def _close(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) <= 0.01

def field_correct(field, pred, gold):
    """True / False, or None when the gold label is absent (field not scored)."""
    if field in ZERO_IF_MISSING:
        return _close(pred if pred is not None else 0, gold if gold is not None else 0)
    if gold is None: return None
    if pred is None: return False
    if field == "vendor_name": return fuzz.ratio(norm_text(str(pred)), norm_text(str(gold))) >= 90
    if field == "invoice_date": return str(pred) == str(gold)
    return _close(pred, gold)

def line_item_counts(pred_items, gold_items):
    """Greedy match on amount + similar description. Items without an amount are ignored on both sides."""
    P = [p for p in pred_items or [] if p.get("amount") is not None]
    G = [g for g in gold_items or [] if g.get("amount") is not None]
    used, tp = set(), 0
    for p in P:
        for j, g in enumerate(G):
            if j not in used and _close(p["amount"], g["amount"]) and \
               fuzz.token_set_ratio(str(p.get("description") or ""), str(g.get("description") or "")) >= 70:
                used.add(j); tp += 1; break
    return tp, len(P), len(G)

def evaluate(docs, preds, system, split):
    rows = []
    for d in docs:
        p, g, src = preds.get(d["id"]) or {}, d["gold"], d["source"]
        r = {"id": d["id"], "source": src}
        for f in KEY_FIELDS[src] + EXTRA_FIELDS[src]:
            r[f] = field_correct(f, p.get(f), g.get(f))
        keys = [r[f] for f in KEY_FIELDS[src] if r[f] is not None]
        r["doc_correct"] = bool(keys) and all(keys)
        if src == "cord":
            r["li_tp"], r["li_pred"], r["li_gold"] = line_item_counts(p.get("line_items"), g.get("line_items"))
        rows.append(r)
    per = pd.DataFrame(rows)
    cols = {}
    for src, g in list(per.groupby("source")) + [("all", per)]:
        c = {"docs": len(g), "doc_accuracy": g.doc_correct.mean()}
        for f in FIELD_ORDER:
            if f in g and g[f].notna().any(): c[f] = g[f].dropna().astype(bool).mean()
        if "li_gold" in g and g.li_gold.notna().any():
            tp, npred, ngold = g.li_tp.sum(), g.li_pred.sum(), g.li_gold.sum()
            P, R = (tp / npred if npred else 0.0), (tp / ngold if ngold else 0.0)
            c.update(li_precision=P, li_recall=R, li_f1=(2 * P * R / (P + R) if P + R else 0.0))
        cols[src] = c
    summ = pd.DataFrame(cols)
    out = RESULTS / "eval"; out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / f"{system}_{split}_perdoc.csv", index=False)
    summ.to_csv(out / f"{system}_{split}_metrics.csv")
    return summ, per

def save_preds(system, preds):
    out = RESULTS / "preds"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{system}.json").write_text(json.dumps(preds))
