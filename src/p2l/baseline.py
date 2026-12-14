"""The brief's baseline: hand-written regular expressions over raw Tesseract OCR text."""
import re
from p2l.normalise import parse_amount, parse_date

MONEY = {"MY": re.compile(r"-?\d{1,3}(?:,\d{3})+\.\d{2}(?!\d)|-?\d+[.,]\d{2}(?!\d)"),
         "ID": re.compile(r"-?\d{1,3}(?:[.,]\d{3})+(?!\d)|-?\d+(?!\d)")}
STRICT = {"MY": MONEY["MY"], "ID": re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)")}   # for the 'largest amount' fallback
DATE = re.compile(r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4})\b")
TOTAL_KW = [r"grand\s*total", r"round(?:ed|ing)?\s*total|total\s*round", r"nett?\s*total|total\s*nett?",
            r"total\s*(?:amount|amt|payable|due|incl|sales)", r"amount\s*(?:due|payable)",
            r"(?<!sub)(?<!sub )(?<!sub-)total"]
SKIP = re.compile(r"^(simplified )?(tax invoice|invoice|receipt|official receipt|cash bill|cash sale)$", re.I)

def _safe(fn, *a):
    try: return fn(*a)
    except Exception: return None

def _money(tok, loc):
    if loc == "MY" and re.fullmatch(r"-?\d+,\d{2}", tok): tok = tok.replace(",", ".")   # OCR '25,40' means 25.40
    return _safe(parse_amount, tok, loc)

def _amounts(line, loc, strict=False):
    rx = (STRICT if strict else MONEY)[loc]
    return [v for v in (_money(m.group(), loc) for m in rx.finditer(line)) if v is not None]

def _last_amount(lines, patterns, loc, exclude=None):
    """Bottom-up: first line matching the highest-priority pattern that carries an amount -> its last amount."""
    for pat in patterns:
        for l in reversed(lines):
            if re.search(pat, l, re.I) and not (exclude and re.search(exclude, l, re.I)):
                a = _amounts(l, loc)
                if a: return a[-1]
    return None

def extract(text, loc):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    vendor = next((l for l in lines if sum(c.isalpha() for c in l) >= max(3, 0.6 * len(l.replace(" ", "")))
                   and not SKIP.match(l)), None)
    date = None
    for m in DATE.finditer(text):
        date = _safe(parse_date, m.group(), loc)
        if date: break
    total = _last_amount(lines, TOTAL_KW, loc, exclude=r"sub\s*-?\s*total")
    if total is None:
        allv = [v for l in lines for v in _amounts(l, loc, strict=True)]
        total = max(allv) if allv else None
    disc = _last_amount(lines, [r"disc|diskon|potongan"], loc)
    return {"vendor_name": vendor, "invoice_date": date, "total": total,
            "subtotal": _last_amount(lines, [r"sub\s*-?\s*total"], loc),
            "total_tax": _last_amount(lines, [r"\b(?:tax|gst|vat|ppn|pb1|pajak)\b"], loc,
                                      exclude=r"(?:gst|tax)\s*(?:id|no|reg)|invoice"),
            "discount": abs(disc) if disc is not None else None,
            "other_charges": _last_amount(lines, [r"service|svc"], loc),
            "line_items": []}

def run(docs, ocr):
    return {d["id"]: extract(ocr[d["id"]]["text"], d["locale"]) for d in docs}
