"""Vendor master: retrieve the closest known supplier for an extracted vendor name.
Character 2-4-gram TF-IDF vectors + cosine similarity (robust to OCR typos)."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer

def _key(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))

class VendorMaster:
    def __init__(self, names):
        self.names = sorted({n.strip() for n in names if n and n.strip()})
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.M = self.vec.fit_transform([_key(n) for n in self.names])     # rows are unit-length

    def lookup(self, name):
        """-> (closest master name, cosine similarity 0-1)."""
        if not name: return None, 0.0
        sims = (self.M @ self.vec.transform([_key(name)]).T).toarray().ravel()
        i = int(sims.argmax())
        return self.names[i], float(sims[i])

    def snap(self, fields, thr):
        """Replace the extracted vendor by the master name if similarity >= thr. Records the score."""
        out = dict(fields); m, s = self.lookup(fields.get("vendor_name"))
        out["_vendor_score"] = s
        if m is not None and s >= thr: out["vendor_name"] = m
        return out
