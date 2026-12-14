"""Copy word tags from the dataset's ground-truth words onto OCR words, by box overlap.
Output: data/processed/<engine>_tagged.jsonl with {id, words, boxes, conf, tags, groups} in reading order."""
import json
from collections import Counter
import pandas as pd
from p2l.paths import PROC
from p2l.prep import _reading_order

def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

def project(doc, ocr, min_cover=0.3):
    """Each OCR word takes the tag of the ground-truth word covering most of it (if it covers >= 30%)."""
    tags, groups = [], []
    for ob in ocr["boxes"]:
        area = max(1, (ob[2] - ob[0]) * (ob[3] - ob[1]))
        best, bj = 0, -1
        for j, gb in enumerate(doc["boxes"]):
            ov = _inter(ob, gb)
            if ov > best: best, bj = ov, j
        ok = bj >= 0 and best / area >= min_cover
        tags.append(doc["tags"][bj] if ok else "O"); groups.append(doc["groups"][bj] if ok else -1)
    o = _reading_order(ocr["boxes"])
    return {"id": doc["id"], "words": [ocr["words"][i] for i in o], "boxes": [ocr["boxes"][i] for i in o],
            "conf": [ocr["conf"][i] for i in o], "tags": [tags[i] for i in o], "groups": [groups[i] for i in o]}

def build_projected(docs, ocr, engine="doctr"):
    out = {d["id"]: project(d, ocr[d["id"]]) for d in docs}
    with open(PROC / f"{engine}_tagged.jsonl", "w") as fh:
        for r in out.values(): fh.write(json.dumps(r) + "\n")
    return out

def load_projected(engine="doctr"):
    with open(PROC / f"{engine}_tagged.jsonl") as fh:
        return {r["id"]: r for r in map(json.loads, fh)}

def coverage(docs, proj):
    """Per tag: share of tagged ground-truth words with a same-tag OCR word on top of them."""
    n, hit = Counter(), Counter()
    for d in docs:
        p = proj[d["id"]]
        for gb, gt in zip(d["boxes"], d["tags"]):
            if gt == "O": continue
            n[gt] += 1
            hit[gt] += any(t == gt and _inter(gb, ob) > 0 for ob, t in zip(p["boxes"], p["tags"]))
    df = pd.DataFrame({"gold_words": n, "covered": hit}).fillna(0)
    df["coverage"] = df.covered / df.gold_words
    return df.sort_values("gold_words", ascending=False)
