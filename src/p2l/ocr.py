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

_DOCTR = None

def doctr(img):
    """docTR: DBNet (ResNet-50 CNN) finds word boxes; CRNN (VGG-16 CNN + BiLSTM, CTC decoding) reads them."""
    global _DOCTR
    import numpy as np
    from doctr.models import ocr_predictor
    if _DOCTR is None:
        _DOCTR = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
    W, H = img.size
    page = _DOCTR([np.asarray(img)]).export()["pages"][0]
    words, boxes, conf, lines = [], [], [], []
    for block in page["blocks"]:
        for line in block["lines"]:
            lw = []
            for w in line["words"]:
                (x0, y0), (x1, y1) = w["geometry"]            # relative coords (0-1)
                words.append(w["value"]); conf.append(round(float(w["confidence"]) * 100, 1))
                boxes.append([int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)]); lw.append(w["value"])
            lines.append(" ".join(lw))
    return {"words": words, "boxes": boxes, "conf": conf, "text": "\n".join(lines)}

ENGINES = {"tesseract": tesseract, "doctr": doctr}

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
