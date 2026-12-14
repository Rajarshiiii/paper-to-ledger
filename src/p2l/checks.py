"""L3 deterministic accounting checks. Each returns True (pass), False (fail) or None (not applicable)."""
import re
from datetime import date

MIN_TOL = {"IN": 1.0, "ID": 100.0, "MY": 0.05}                    # currency-aware rounding tolerance
PROFILES = {"sroie": ["vendor_name", "invoice_date", "total"],     # mandatory fields by document type
            "cord": ["total"],
            "gst_invoice": ["vendor_name", "vendor_gstin", "invoice_number", "invoice_date", "total_tax", "total"],
            "receipt_in": ["vendor_name", "invoice_date", "total"], "live": ["vendor_name", "invoice_date", "total"]}
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHECKS = ["mandatory_present", "total_reconciles", "lines_sum_match", "qty_x_price",
          "total_ge_items", "date_sane", "total_positive", "gstin_valid"]

def gstin_valid(g):
    g = str(g).upper().replace(" ", "")
    if not GSTIN_RE.match(g): return False
    s = 0
    for i, c in enumerate(g[:14]):
        p = CHARS.index(c) * (1 if i % 2 == 0 else 2); s += p // 36 + p % 36
    return CHARS[(36 - s % 36) % 36] == g[14]

def _tol(loc, total):
    return max(MIN_TOL.get(loc, 0.05), 0.001 * abs(total or 0))

def run_checks(p, locale, profile):
    T, S = p.get("total"), p.get("subtotal")
    tax, disc, oth = p.get("total_tax") or 0, p.get("discount") or 0, p.get("other_charges") or 0
    t, out = _tol(locale, T), {}
    out["mandatory_present"] = all(p.get(f) not in (None, "") for f in PROFILES[profile])
    if T is not None and S is not None:
        cands = [S + tax + oth - disc, S + oth - disc, S + tax + oth, S + oth]   # tax excl./incl.; discount outside/inside
        out["total_reconciles"] = any(abs(c - T) <= t for c in cands)
    else:
        out["total_reconciles"] = None
    items = [x for x in p.get("line_items") or [] if x.get("amount") is not None]
    if items:
        ref = S if S is not None else T
        out["lines_sum_match"] = None if ref is None else abs(sum(x["amount"] for x in items) - ref) <= max(t, 0.01 * abs(ref))
        trip = [x for x in items if x.get("quantity") and x.get("unit_price")]
        out["qty_x_price"] = None if not trip else all(abs(x["quantity"] * x["unit_price"] - x["amount"]) <= t for x in trip)
        out["total_ge_items"] = None if T is None else T + t >= max(x["amount"] for x in items)
    else:
        out["lines_sum_match"] = out["qty_x_price"] = out["total_ge_items"] = None
    d = p.get("invoice_date")
    if d:
        try:
            y, m, dd = map(int, str(d).split("-")); out["date_sane"] = date(2000, 1, 1) <= date(y, m, dd) <= date.today()
        except Exception:
            out["date_sane"] = False
    else:
        out["date_sane"] = None
    out["total_positive"] = None if T is None else T > 0
    out["gstin_valid"] = gstin_valid(p["vendor_gstin"]) if p.get("vendor_gstin") else None
    return out
