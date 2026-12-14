"""Per-word tags (+ optional per-word probabilities) -> business fields in the shared prediction schema."""
import re
from p2l.normalise import parse_amount, parse_date

FIELD_OF = {"TOTAL": "total", "SUBTOTAL": "subtotal", "TAX": "total_tax",
            "DISCOUNT": "discount", "OTHER_CHARGES": "other_charges"}

def _safe(fn, *a):
    try: return fn(*a)
    except Exception: return None

def _amount(text, loc):
    t = re.sub(r"[^\d.,\-]", "", str(text)).strip(".,")
    if not re.search(r"\d", t): return None
    if loc == "MY" and re.fullmatch(r"-?\d+,\d{2}", t): t = t.replace(",", ".")
    return _safe(parse_amount, t, loc)

def _qty(text):
    m = re.search(r"\d+(?:[.,]\d+)?", str(text))
    return float(m.group().replace(",", ".")) if m else None

def _spans(tags, tag):
    """Runs of consecutive words (reading order) carrying the same tag."""
    out, cur = [], []
    for i, t in enumerate(tags):
        if t == tag: cur.append(i)
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    return out

def _rows(idx, boxes, h):
    """Group word indices into printed rows by vertical centre; each row left-to-right."""
    rows, cur, cy = [], [], None
    for i in sorted(idx, key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        yc = (boxes[i][1] + boxes[i][3]) / 2
        if cur and yc - cy > 0.5 * h: rows.append(cur); cur = []
        if not cur: cy = yc
        cur.append(i)
    if cur: rows.append(cur)
    return [sorted(r, key=lambda i: boxes[i][0]) for r in rows]

def decode(words, boxes, tags, locale, probs=None, ocr_conf=None):
    probs = probs or [1.0] * len(words)
    conf = lambda ix: sum(probs[i] for i in ix) / len(ix)
    weakest = lambda ix: (min(ocr_conf[i] for i in ix) / 100) if ocr_conf else None   # least certain OCR word
    oc = {}
    hs = sorted(b[3] - b[1] for b in boxes) or [10]; h = max(hs[len(hs) // 2], 1)
    out, cf = {}, {}

    for tag, f in FIELD_OF.items():                       # amounts: most confident parsable span
        best = None
        for sp in _spans(tags, tag):
            v = _amount("".join(words[i] for i in sp), locale)
            if v is None:
                vals = [x for x in (_amount(words[i], locale) for i in sp) if x is not None]
                v = vals[-1] if vals else None
            if v is not None and (best is None or conf(sp) >= best[1]): best = (v, conf(sp), weakest(sp))
        out[f], cf[f], oc[f] = (best if best else (None, None, None))
    if out["discount"] is not None: out["discount"] = abs(out["discount"])

    vs = _spans(tags, "VENDOR")                          # vendor: top-most run (+ continuation lines)
    if vs:
        keep = [vs[0]]
        for sp in vs[1:]:
            if boxes[sp[0]][1] - max(boxes[i][3] for i in keep[-1]) <= 2 * h: keep.append(sp)
        ix = [i for sp in keep for i in sp]
        out["vendor_name"], cf["vendor_name"], oc["vendor_name"] = " ".join(words[i] for i in ix), conf(ix), weakest(ix)
    else:
        out["vendor_name"] = cf["vendor_name"] = oc["vendor_name"] = None

    out["invoice_date"] = cf["invoice_date"] = oc["invoice_date"] = None       # date: most confident parsable span
    for sp in sorted(_spans(tags, "DATE"), key=conf, reverse=True):
        d = next((x for x in (_safe(parse_date, c, locale) for c in
                  [" ".join(words[i] for i in sp)] + [words[i] for i in sp]) if x), None)
        if d: out["invoice_date"], cf["invoice_date"], oc["invoice_date"] = d, conf(sp), weakest(sp); break

    items, pend = [], {"names": [], "qty": None, "unit": None}   # line items: row by row
    for row in _rows([i for i, t in enumerate(tags) if t.startswith("ITEM_")], boxes, h):
        pend["names"] += [words[i] for i in row if tags[i] == "ITEM_NAME"]
        q = [words[i] for i in row if tags[i] == "ITEM_QTY"]
        u = [words[i] for i in row if tags[i] == "ITEM_UNIT_PRICE"]
        a = [i for i in row if tags[i] == "ITEM_AMOUNT"]
        if q: pend["qty"] = _qty(" ".join(q))
        if u: pend["unit"] = _amount("".join(u), locale)
        if a:
            items.append({"description": " ".join(pend["names"]) or None, "quantity": pend["qty"],
                          "unit_price": pend["unit"], "amount": _amount("".join(words[i] for i in a), locale),
                          "conf": conf(row)})
            pend = {"names": [], "qty": None, "unit": None}
    if pend["names"]:
        items.append({"description": " ".join(pend["names"]), "quantity": pend["qty"],
                      "unit_price": pend["unit"], "amount": None, "conf": None})
    out["line_items"], out["_conf"], out["_ocr_conf"] = items, cf, oc
    return out
