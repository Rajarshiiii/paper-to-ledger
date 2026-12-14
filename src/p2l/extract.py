"""Extractors behind one interface: extract(image, words, boxes, W, H, locale) -> (fields, word_tags, word_conf).
words/boxes are OCR output in pixels; W, H = image size."""
import json, time
from tqdm.auto import tqdm
from PIL import Image
from p2l.decode import decode
from p2l.paths import PROC

class LayoutLMv3Extractor:
    name = "layoutlmv3"
    def __init__(self, device=None):
        import torch
        from transformers import AutoProcessor, LayoutLMv3ForTokenClassification
        from p2l.layoutlm import HF_MODEL
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(HF_MODEL, apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(HF_MODEL).to(self.device).eval()
    def extract(self, image, words, boxes, W, H, locale):
        from p2l.layoutlm import predict, norm_boxes
        nb = norm_boxes(boxes, W, H)
        im = image.convert("RGB").resize((224, 224))          # same view as in training
        tags, conf, _ = predict(self.model, self.processor, im, words, nb, self.device)
        return decode(words, nb, tags, locale, conf), tags, conf

class BiLSTMExtractor:
    name = "bilstm_crf"
    def __init__(self):
        from p2l import bilstm
        self.model, self.vocab = bilstm.load()
    def extract(self, image, words, boxes, W, H, locale):
        from p2l import bilstm
        tags, conf = bilstm.predict(self.model, self.vocab, words, boxes, W, H)
        return decode(words, boxes, tags, locale, conf), tags, conf

def run(extractor, docs, ocr):
    """Predict every doc from its OCR result. Adds _seconds (model + decode time) to each prediction."""
    preds = {}
    for d in tqdm(docs, desc=extractor.name):
        o = ocr[d["id"]]; img = Image.open(PROC / d["image"])
        t0 = time.perf_counter()
        fields, _, _ = extractor.extract(img, o["words"], o["boxes"], d["width"], d["height"], d["locale"])
        fields["_seconds"] = time.perf_counter() - t0
        preds[d["id"]] = fields
    return preds
