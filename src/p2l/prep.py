"""Build the unified dataset: raw SROIE + CORD -> word-level tagged documents with fixed splits.
One JSON line per document in data/processed/docs.jsonl:
  id, source, split, locale, currency, image, width, height,
  words[], boxes[[x0,y0,x1,y1] px], tags[] (one per word), groups[] (CORD item-row id, else -1), gold{}
"""
import io, json, random, re
from collections import Counter
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from rapidfuzz import fuzz
from p2l.paths import RAW, PROC, SEED
from p2l.normalise import parse_amount, parse_date, norm_text

IMG_DIR, DOCS = PROC / "images", PROC / "docs.jsonl"
TAGS = ["O", "VENDOR", "DATE", "SUBTOTAL", "TAX", "DISCOUNT", "OTHER_CHARGES", "TOTAL",
        "ITEM_NAME", "ITEM_QTY", "ITEM_UNIT_PRICE", "ITEM_AMOUNT"]
CORD_MAP = {"menu.nm": "ITEM_NAME", "menu.cnt": "ITEM_QTY", "menu.unitprice": "ITEM_UNIT_PRICE",
            "menu.price": "ITEM_AMOUNT", "sub_total.subtotal_price": "SUBTOTAL",
            "sub_total.tax_price": "TAX", "sub_total.discount_price": "DISCOUNT",
            "sub_total.service_price": "OTHER_CHARGES", "sub_total.othersvc_price": "OTHER_CHARGES",
            "total.total_price": "TOTAL"}
SPLIT_SIZES = {"sroie": {"train": 376, "dev": 100, "calib": 150}, "cord": {"train": 650, "calib": 150}}
TOTAL_KW = re.compile(r"total|amount|amt|jumlah|nett|payable|due", re.I)
SUBTOTAL_KW = re.compile(r"sub\s*-?\s*total", re.I)
COLORS = {"VENDOR": "blue", "DATE": "green", "TOTAL": "red", "SUBTOTAL": "orange", "TAX": "purple",
          "DISCOUNT": "brown", "OTHER_CHARGES": "pink", "ITEM_NAME": "teal", "ITEM_QTY": "olive",
          "ITEM_UNIT_PRICE": "navy", "ITEM_AMOUNT": "magenta"}

def _safe(fn, *a):
    try: return fn(*a)
    except Exception: return None

def _money(word, loc):
    """Numeric token -> float (e.g. 'RM9.00' -> 9.0); None if the word isn't a plain amount."""
    s = re.sub(r"^(?:RM|MYR|\$)", "", str(word).strip(), flags=re.I).strip(":").strip()
    return _safe(parse_amount, s, loc) if re.fullmatch(r"-?[\d.,]*\d[\d.,]*", s) else None

def _amt(v, loc="ID"):
    """CORD value (string, list or None) -> float."""
    if isinstance(v, list):
        vals = [x for x in (_amt(i, loc) for i in v) if x is not None]
        return sum(vals) if vals else None
    return None if v is None or isinstance(v, dict) else _safe(parse_amount, str(v), loc)

def _qty(v):
    m = re.search(r"\d+(?:[.,]\d+)?", str(v or ""))
    return float(m.group().replace(",", ".")) if m else None

def _txt(v):
    return " ".join(map(str, v)) if isinstance(v, list) else v

def _merge(x):
    if isinstance(x, list):
        out = {}
        for d in x:
            if isinstance(d, dict): out.update(d)
        return out
    return x or {}

def _save_image(doc_id, img_bytes):
    im = Image.open(io.BytesIO(img_bytes))
    path = IMG_DIR / f"{doc_id}.{ {'JPEG': 'jpg', 'PNG': 'png'}.get(im.format, 'png') }"
    if not path.exists(): path.write_bytes(img_bytes)
    return path.relative_to(PROC).as_posix(), im.size

def _reading_order(boxes):
    """Indices sorted top-to-bottom by printed row, then left-to-right."""
    if not boxes: return []
    hs = sorted(b[3] - b[1] for b in boxes); h = max(hs[len(hs) // 2], 1)
    rows, cur, cy = [], [], None
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        yc = (boxes[i][1] + boxes[i][3]) / 2
        if cur and yc - cy > 0.5 * h: rows.append(cur); cur = []
        if not cur: cy = yc
        cur.append(i)
    rows.append(cur)
    return [i for r in rows for i in sorted(r, key=lambda i: boxes[i][0])]

def _finish(doc_id, source, split, img_bytes, words, boxes, tags, groups, gold):
    image, (W, H) = _save_image(doc_id, img_bytes)
    boxes = [[int(max(0, min(W, b[0]))), int(max(0, min(H, b[1]))),
              int(max(0, min(W, b[2]))), int(max(0, min(H, b[3])))] for b in boxes]
    o = _reading_order(boxes)
    loc, cur = ("MY", "MYR") if source == "sroie" else ("ID", "IDR")
    return {"id": doc_id, "source": source, "split": split, "locale": loc, "currency": cur,
            "image": image, "width": W, "height": H,
            "words": [words[i] for i in o], "boxes": [boxes[i] for i in o],
            "tags": [tags[i] for i in o], "groups": [int(groups[i]) for i in o], "gold": gold}

# ---------- SROIE ----------
def _split_line(text, box):
    """One OCR line -> words, each with its proportional share of the line's box."""
    x0, y0, x1, y1 = [int(v) for v in box]; n = max(len(text), 1)
    return [(m.group(), [int(x0 + (x1 - x0) * m.start() / n), y0, int(x0 + (x1 - x0) * m.end() / n), y1],
             m.start(), m.end()) for m in re.finditer(r"\S+", text)]

def _toks(s):
    return re.findall(r"[A-Z0-9]+", str(s or "").upper())

def _is_regno(w):
    return any(x.isdigit() and len(x) >= 5 for x in _toks(w))

def _vendor_lines(lines, company):
    """Best window of 1-3 top lines containing the company name (extra text like reg. numbers allowed)."""
    c = " ".join(_toks(company))
    if not c: return []
    top, best = min(len(lines), 12), ((0, 0, 0), [])
    for i in range(top):
        for j in range(i, min(i + 3, top)):
            s = " ".join(_toks(" ".join(lines[i:j + 1])))
            r = fuzz.ratio(s, c)
            p = fuzz.partial_ratio(c, s) if len(s) >= len(c) else r
            key = (round(max(r, p)), r, -(j - i))      # best score, then tightest match, then fewest lines
            if key > best[0]: best = (key, list(range(i, j + 1)))
    return best[1] if best[0][0] >= 80 else []

def _is_company_word(w, ctoks):
    t = _toks(w)
    if not t or _is_regno(w): return False
    return any(a == b or (len(a) >= 3 and fuzz.ratio(a, b) >= 80) for a in t for b in ctoks)

def _raw_box_lines(key):
    """Original SROIE line file 'x1,y1,...,x4,y4,TEXT' (TEXT may itself contain commas). None if absent."""
    for split in ("train", "test"):
        f = RAW / "sroie_boxes" / split / "box" / f"{key}.txt"
        if f.exists():
            out = []
            for l in f.read_text(encoding="utf-8", errors="replace").splitlines():
                p = l.split(",", 8)                      # cut only the 8 coordinates; keep the text whole
                if len(p) == 9 and p[8].strip():
                    try: c = [int(float(v)) for v in p[:8]]
                    except ValueError: continue
                    out.append((p[8].strip(), [min(c[0::2]), min(c[1::2]), max(c[0::2]), max(c[1::2])]))
            return out
    return None

def _sroie_doc(row, split):
    ent = row.entities
    raw = _raw_box_lines(row.key)          # jsdnrs copy truncates text at commas -> prefer the original files
    if raw:
        lines, lboxes = [t for t, _ in raw], [b for _, b in raw]
    else:
        lines, lboxes = [str(w) for w in row.words], [[int(v) for v in b] for b in row.bboxes]
    words, boxes, tags, line_of, spans = [], [], [], [], []
    for li, (t, b) in enumerate(zip(lines, lboxes)):
        for w, wb, s, e in _split_line(t, b):
            words.append(w); boxes.append(wb); tags.append("O"); line_of.append(li); spans.append((s, e))
    vl, ctoks = set(_vendor_lines(lines, ent.get("company"))), _toks(ent.get("company"))
    hit = [k for k, li in enumerate(line_of) if li in vl and _is_company_word(words[k], ctoks)]
    for k in (range(hit[0], hit[-1] + 1) if hit else []):
        if line_of[k] in vl and not _is_regno(words[k]): tags[k] = "VENDOR"
    d = (ent.get("date") or "").strip()
    if d:
        for li, t in enumerate(lines):
            i = t.upper().find(d.upper())
            if i >= 0:
                for k, l2 in enumerate(line_of):
                    if l2 == li and spans[k][0] < i + len(d) and spans[k][1] > i: tags[k] = "DATE"
                break
    tot = _money(ent.get("total") or "", "MY")
    if tot is not None:
        cand = [k for k, w in enumerate(words) if tags[k] == "O"
                and (m := _money(w, "MY")) is not None and abs(m - tot) < 0.005]
        def row_text(k):
            y0, y1 = boxes[k][1], boxes[k][3]
            return " ".join(lines[li] for li, b in enumerate(lboxes) if y0 <= (b[1] + b[3]) / 2 <= y1)
        kw = [k for k in cand if TOTAL_KW.search(row_text(k)) and not SUBTOTAL_KW.search(row_text(k))]
        kw = kw or [k for k in cand if TOTAL_KW.search(row_text(k))]
        for k in (kw or cand[-1:]): tags[k] = "TOTAL"
    gold = {"vendor_name": ent.get("company"), "invoice_date": _safe(parse_date, d, "MY") if d else None,
            "invoice_date_raw": d or None, "total": tot, "address": ent.get("address")}
    return _finish(f"sroie_{row.key}", "sroie", split, row.image["bytes"],
                   words, boxes, tags, [-1] * len(words), gold)

# ---------- CORD ----------
def _cord_doc(row, doc_id, split):
    gt = json.loads(row.ground_truth)
    words, boxes, tags, groups = [], [], [], []
    for line in gt["valid_line"]:
        tag = CORD_MAP.get(line["category"], "O")
        for w in line["words"]:
            if not str(w.get("text", "")).strip(): continue
            q = w["quad"]; xs, ys = [q["x1"], q["x2"], q["x3"], q["x4"]], [q["y1"], q["y2"], q["y3"], q["y4"]]
            words.append(w["text"]); boxes.append([min(xs), min(ys), max(xs), max(ys)])
            tags.append("O" if w.get("is_key") else tag)
            groups.append(line.get("group_id", -1) if tag.startswith("ITEM") else -1)
    gp = gt["gt_parse"]
    menu = gp.get("menu", []); menu = [menu] if isinstance(menu, dict) else menu
    st, tt = _merge(gp.get("sub_total")), _merge(gp.get("total"))
    disc = _amt(st.get("discount_price"))
    oth = [x for x in (_amt(st.get("service_price")), _amt(st.get("othersvc_price"))) if x is not None]
    gold = {"line_items": [{"description": _txt(it.get("nm")), "quantity": _qty(it.get("cnt")),
                            "unit_price": _amt(it.get("unitprice")), "amount": _amt(it.get("price"))}
                           for it in menu if isinstance(it, dict)],
            "subtotal": _amt(st.get("subtotal_price")), "total_tax": _amt(st.get("tax_price")),
            "discount": abs(disc) if disc is not None else None,
            "other_charges": sum(oth) if oth else None, "total": _amt(tt.get("total_price"))}
    return _finish(doc_id, "cord", split, row.image["bytes"], words, boxes, tags, groups, gold)

# ---------- build ----------
def _assign(keys, sizes, rng):
    keys = sorted(keys); rng.shuffle(keys); out, i = {}, 0
    for split, n in sizes.items():
        for k in keys[i:i + n]: out[k] = split
        i += n
    return out

def build():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng, docs = random.Random(SEED), []
    tr = pd.read_parquet(next((RAW / "sroie").rglob("train-*.parquet")))
    split_of = _assign(tr.key.tolist(), SPLIT_SIZES["sroie"], rng)
    for row in tr.itertuples():
        docs.append(_sroie_doc(row, split_of[row.key]))
    del tr
    te = pd.read_parquet(next((RAW / "sroie").rglob("test-*.parquet")))
    for row in te.itertuples():
        if row.entities and row.entities.get("total"): docs.append(_sroie_doc(row, "test"))
    del te
    files = sorted((RAW / "cord").rglob("train-*.parquet"))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    split_of, g = _assign(list(range(n)), SPLIT_SIZES["cord"], rng), 0
    for f in files:                                   # one file at a time to save memory
        for row in pd.read_parquet(f).itertuples():
            docs.append(_cord_doc(row, f"cord_train_{g:03d}", split_of[g])); g += 1
    for name, split in (("validation", "dev"), ("test", "test")):
        df = pd.read_parquet(next((RAW / "cord").rglob(f"{name}-*.parquet")))
        for i, row in enumerate(df.itertuples()):
            docs.append(_cord_doc(row, f"cord_{name}_{i:03d}", split))
    with open(DOCS, "w") as fh:
        for d in docs: fh.write(json.dumps(d) + "\n")
    return docs

def load_docs(split=None, source=None):
    with open(DOCS) as fh:
        docs = [json.loads(l) for l in fh]
    return [d for d in docs if (split is None or d["split"] == split) and (source is None or d["source"] == source)]

def summary(docs):
    df = pd.DataFrame([{"source": d["source"], "split": d["split"]} for d in docs])
    print(pd.crosstab(df.source, df.split, margins=True), "\n")
    print("Word tags:", dict(Counter(t for d in docs for t in d["tags"]).most_common()), "\n")
    s = [d for d in docs if d["source"] == "sroie"]
    for t in ("VENDOR", "DATE", "TOTAL"):
        print(f"SROIE docs where {t} was located: {sum(t in d['tags'] for d in s)}/{len(s)}")

def draw_tags(doc, width=600):
    im = Image.open(PROC / doc["image"]).convert("RGB"); dr = ImageDraw.Draw(im)
    for b, t in zip(doc["boxes"], doc["tags"]):
        dr.rectangle(b, outline=COLORS.get(t, "lightgray"), width=4 if t != "O" else 1)
    im.thumbnail((width, 2000)); return im
