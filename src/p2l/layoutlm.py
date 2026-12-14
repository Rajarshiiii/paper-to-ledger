"""LayoutLMv3 token classification, shared by Colab training and local inference.
Words + boxes (0-1000 scale) + page image -> one tag per word. Long receipts are split into overlapping
windows of <= 500 tokens; a word seen in several windows gets the average of their probabilities."""
import io, json
import numpy as np
from PIL import Image
from p2l.prep import TAGS

MODEL_BASE = "microsoft/layoutlmv3-base"
HF_DATA = "Rajarshiiiii/p2l-layout"            # private dataset repo (training package)
HF_MODEL = "Rajarshiiiii/p2l-layoutlmv3"       # private model repo (fine-tuned weights)
ID2LABEL = dict(enumerate(TAGS)); LABEL2ID = {t: i for i, t in ID2LABEL.items()}
MAX_TOK = 500

def norm_boxes(boxes, W, H):
    c = lambda v, s: max(0, min(1000, int(1000 * v / s)))
    return [[c(b[0], W), c(b[1], H), c(b[2], W), c(b[3], H)] for b in boxes]

def windows(words, tokenizer, max_tok=MAX_TOK):
    """Word ranges [(start, end)] whose sub-word count fits max_tok; consecutive windows overlap by ~25%."""
    n = len(words)
    if n == 0: return []
    enc = tokenizer(words, boxes=[[0, 0, 0, 0]] * n, add_special_tokens=False)
    counts = np.bincount([w for w in enc.word_ids() if w is not None], minlength=n)
    out, s = [], 0
    while True:
        e, tot = s, 0
        while e < n and tot + counts[e] <= max_tok: tot += counts[e]; e += 1
        e = max(e, s + 1); out.append((s, e))
        if e >= n: return out
        s = max(s + 1, e - (e - s) // 4)

def encode(processor, image, words, boxes, labels=None):
    return processor(image, words, boxes=boxes, word_labels=labels, truncation=True,
                     max_length=512, padding="max_length", return_tensors="pt")

def predict(model, processor, image, words, boxes, device="cpu"):
    """-> (tags, max_prob per word, full prob matrix [n_words x n_tags])."""
    import torch
    n = len(words); probs = np.zeros((n, len(TAGS))); cnt = np.zeros(n)
    image = image.convert("RGB")
    with torch.no_grad():
        for s, e in windows(words, processor.tokenizer):
            w, b = words[s:e], boxes[s:e]
            enc = processor(image, w, boxes=b, truncation=True, max_length=512, return_tensors="pt")
            wid = processor.tokenizer(w, boxes=b, truncation=True, max_length=512).word_ids()
            p = model(**{k: v.to(device) for k, v in enc.items()}).logits[0].softmax(-1).cpu().numpy()
            seen = set()
            for t, wi in enumerate(wid):
                if wi is not None and wi not in seen:      # first sub-word represents the word
                    seen.add(wi); probs[s + wi] += p[t]; cnt[s + wi] += 1
    probs /= np.maximum(cnt, 1)[:, None]
    return [ID2LABEL[i] for i in probs.argmax(1)], probs.max(1).tolist(), probs

def build_package(docs, proj, size=224):
    """Rows for the training package: docTR words for every split, plus clean words for train (augmentation)."""
    from p2l.paths import PROC
    rows = []
    for d in docs:
        im = Image.open(PROC / d["image"]).convert("RGB").resize((size, size))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
        variants = [("doctr", proj[d["id"]])] + ([("gold", d)] if d["split"] == "train" else [])
        for v, r in variants:
            rows.append({"id": d["id"], "variant": v, "split": d["split"], "source": d["source"],
                         "locale": d["locale"], "image": {"bytes": buf.getvalue(), "path": None},
                         "words": r["words"], "boxes": norm_boxes(r["boxes"], d["width"], d["height"]),
                         "tags": r["tags"], "gold": json.dumps(d["gold"])})
    return rows
