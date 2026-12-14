"""OCR engines behind one interface. Each returns {words, boxes[[x0,y0,x1,y1]], conf, text, seconds}.
Results are cached per engine in data/processed/ocr/<engine>/<doc_id>.json."""
import json, time
import pytesseract
from PIL import Image
from tqdm.auto import tqdm
from p2l.paths import PROC

OCR_DIR = PROC / "ocr"

def tesseract(img):
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words, boxes, conf, lines = [], [], [], {}
    for i, t in enumerate(d["text"]):
        if t.strip() and float(d["conf"][i]) >= 0:
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            words.append(t); boxes.append([x, y, x + w, y + h]); conf.append(float(d["conf"][i]))
            lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(t)
    return {"words": words, "boxes": boxes, "conf": conf,
            "text": "\n".join(" ".join(v) for v in lines.values())}

ENGINES = {"tesseract": tesseract}

def run_ocr(docs, engine="tesseract"):
    """OCR every doc (cached). Returns {doc_id: result}."""
    out_dir = OCR_DIR / engine; out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for d in tqdm(docs, desc=engine):
        f = out_dir / f"{d['id']}.json"
        if f.exists():
            results[d["id"]] = json.loads(f.read_text()); continue
        img = Image.open(PROC / d["image"]).convert("RGB")
        t0 = time.perf_counter(); r = ENGINES[engine](img); r["seconds"] = time.perf_counter() - t0
        f.write_text(json.dumps(r)); results[d["id"]] = r
    return results
