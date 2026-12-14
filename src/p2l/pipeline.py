"""End-to-end pipeline for ONE photo (live demo):
L1 CNN quality gate -> docTR OCR (CNN+RNN) -> LayoutLMv3 + BiLSTM-CRF -> checks + agreement + dial -> POST / REVIEW / RETAKE."""
import json, time
from PIL import Image, ImageDraw, ImageOps
from p2l.paths import CONFIGS
from p2l import quality
from p2l.ocr import doctr
from p2l.extract import LayoutLMv3Extractor, BiLSTMExtractor
from p2l.gate import gate_signals, decide
from p2l.prep import COLORS

class Pipeline:
    def __init__(self):
        self.q = quality.load().to(quality.device())
        self.lm, self.bl = LayoutLMv3Extractor(), BiLSTMExtractor()
        self.cfg = json.load(open(CONFIGS / "trust.json"))

    def run(self, img, locale="IN", dial=None, profile="live"):
        t, t0 = {}, time.perf_counter()
        img = ImageOps.exif_transpose(img).convert("RGB")              # phone photos: respect rotation tag
        qc, qp = quality.predict(self.q, img); t["L1 quality CNN"] = time.perf_counter() - t0
        out = {"image": img, "quality": qc, "quality_probs": qp, "timings": t}
        if qc != "good":
            return {**out, "decision": "RETAKE", "reasons": [f"photo looks {qc} - please retake"]}
        t1 = time.perf_counter(); o = doctr(img); t["L2a OCR (docTR)"] = time.perf_counter() - t1
        if len(o["words"]) < 5:
            return {**out, "decision": "RETAKE", "reasons": ["no readable document found"]}
        W, H = img.size; t2 = time.perf_counter()
        p, view = self.lm.extract(img, o["words"], o["boxes"], W, H, locale, o["conf"])
        q, _ = self.bl.extract(img, o["words"], o["boxes"], W, H, locale, o["conf"])
        t["L2b extract (LayoutLMv3 + BiLSTM)"] = time.perf_counter() - t2
        dial = self.cfg["dials"]["D"]["5%"] if dial is None else dial
        sig = gate_signals({"source": profile, "locale": locale}, p, q)
        decision, reasons = decide(sig, dial)
        t["total"] = time.perf_counter() - t0
        return {**out, "fields": p, "second": q, "signals": sig, "decision": decision,
                "reasons": reasons, "view": view, "dial": dial, "n_words": len(o["words"])}

def highlight(res, width=700):
    """Photo with every tagged word boxed in its field colour."""
    im = res["image"].copy(); dr = ImageDraw.Draw(im); v = res.get("view")
    if v:
        lw = max(2, im.width // 300)
        for b, tg in zip(v["boxes"], v["tags"]):
            if tg != "O": dr.rectangle(b, outline=COLORS.get(tg, "red"), width=lw)
    im.thumbnail((width, 4000)); return im
