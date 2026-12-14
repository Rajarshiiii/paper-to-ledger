"""Extractors behind one interface:
extract(image, words, boxes, W, H, locale, ocr_conf) -> (fields, {words, boxes, tags, conf} in reading order).
words/boxes/ocr_conf are OCR output (boxes in pixels); W, H = image size."""
import time
from tqdm.auto import tqdm
from PIL import Image
from p2l.decode import decode
from p2l.paths import PROC
from p2l.prep import _reading_order

def _ordered(words, boxes, ocr_conf=None):
    """docTR returns words block by block; the models were trained on top-to-bottom, left-to-right order."""
    o = _reading_order(boxes)
    return [words[i] for i in o], [boxes[i] for i in o], ([ocr_conf[i] for i in o] if ocr_conf else None)

class LayoutLMv3Extractor:
    name = "layoutlmv3"
    def __init__(self, device=None):
        import torch
        from transformers import AutoProcessor, LayoutLMv3ForTokenClassification
        from p2l.layoutlm import HF_MODEL
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(HF_MODEL, apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(HF_MODEL).to(self.device).eval()
    def extract(self, image, words, boxes, W, H, locale, ocr_conf=None):
        from p2l.layoutlm import predict, norm_boxes
        words, boxes, ocr_conf = _ordered(words, boxes, ocr_conf)
        nb = norm_boxes(boxes, W, H)
        im = image.convert("RGB").resize((224, 224))          # same view as in training
        tags, conf, _ = predict(self.model, self.processor, im, words, nb, self.device)
        return (decode(words, nb, tags, locale, conf, ocr_conf),
                {"words": words, "boxes": boxes, "tags": tags, "conf": conf})

class BiLSTMExtractor:
    name = "bilstm_crf"
    def __init__(self):
        from p2l import bilstm
        self.model, self.vocab = bilstm.load()
    def extract(self, image, words, boxes, W, H, locale, ocr_conf=None):
        from p2l import bilstm
        words, boxes, ocr_conf = _ordered(words, boxes, ocr_conf)
        tags, conf = bilstm.predict(self.model, self.vocab, words, boxes, W, H)
        return (decode(words, boxes, tags, locale, conf, ocr_conf),
                {"words": words, "boxes": boxes, "tags": tags, "conf": conf})

def run(extractor, docs, ocr):
    """Predict every doc from its OCR result. Adds _seconds (model + decode time) to each prediction."""
    preds = {}
    for d in tqdm(docs, desc=extractor.name):
        o = ocr[d["id"]]; img = Image.open(PROC / d["image"])
        t0 = time.perf_counter()
        fields, _ = extractor.extract(img, o["words"], o["boxes"], d["width"], d["height"], d["locale"], o.get("conf"))
        fields["_seconds"] = time.perf_counter() - t0
        preds[d["id"]] = fields
    return preds
