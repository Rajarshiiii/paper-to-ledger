"""BiLSTM-CRF tagger (RNN), built from scratch:
char-CNN + word embedding + layout/shape features -> 2-layer bidirectional LSTM -> linear -> CRF (Viterbi)."""
import re, time, random
from collections import Counter
import torch, torch.nn as nn
from p2l.prep import TAGS
from p2l.paths import MODELS, SEED

T2I = {t: i for i, t in enumerate(TAGS)}
MONEY = re.compile(r"^[^\d]*\d[\d.,]*$")
N_FEAT = 13

def wnorm(w): return re.sub(r"\d", "0", w.lower())

def layout_feats(words, boxes, W, H):
    n = len(words)
    return [[b[0] / W, b[1] / H, b[2] / W, b[3] / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H, i / max(n - 1, 1),
             float(any(c.isdigit() for c in w)), float(bool(MONEY.match(w))), float(w.isupper()),
             float(w.istitle()), float(any(c.isalpha() for c in w)), min(len(w), 20) / 20]
            for i, (w, b) in enumerate(zip(words, boxes))]

class Vocab:
    def __init__(self, seqs=None, min_freq=2):
        self.w, self.c = {"<pad>": 0, "<unk>": 1}, {"<pad>": 0, "<unk>": 1}
        if seqs:
            for w, n in Counter(wnorm(w) for s in seqs for w in s).items():
                if n >= min_freq: self.w[w] = len(self.w)
            for c, n in Counter(c for s in seqs for w in s for c in w).items():
                if n >= 3: self.c[c] = len(self.c)
    def words(self, ws): return [self.w.get(wnorm(w), 1) for w in ws]
    def chars(self, ws, L=16): return [[self.c.get(c, 1) for c in w[:L]] + [0] * (L - len(w[:L])) for w in ws]

class CRF(nn.Module):
    """Linear-chain CRF: learns start/end/transition scores; NLL via forward algorithm; Viterbi decoding."""
    def __init__(self, n):
        super().__init__()
        self.start, self.end = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.trans = nn.Parameter(torch.zeros(n, n))           # trans[i, j]: score of tag i -> tag j
    def nll(self, em, tags, mask):
        B, T, n = em.shape
        score = self.start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            s = self.trans[tags[:, t - 1], tags[:, t]] + em[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + s * mask[:, t]
        score = score + self.end[tags.gather(1, (mask.sum(1) - 1).unsqueeze(1)).squeeze(1)]
        alpha = self.start + em[:, 0]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0) + em[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return (torch.logsumexp(alpha + self.end, dim=1) - score).mean()
    def decode(self, em, mask):
        score, hist = self.start + em[:, 0], []
        for t in range(1, em.shape[1]):
            best, idx = (score.unsqueeze(2) + self.trans.unsqueeze(0)).max(1)
            score = torch.where(mask[:, t].unsqueeze(1), best + em[:, t], score); hist.append(idx)
        score = score + self.end
        paths = []
        for b in range(em.shape[0]):
            L, k = int(mask[b].sum()), int(score[b].argmax()); path = [k]
            for t in range(L - 1, 0, -1):
                k = int(hist[t - 1][b, k]); path.append(k)
            paths.append(path[::-1])
        return paths

class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, n_tags=len(TAGS), wd=64, cd=32, cf=64, ld=32, hid=128):
        super().__init__()
        self.wemb = nn.Embedding(n_words, wd, padding_idx=0)
        self.cemb = nn.Embedding(n_chars, cd, padding_idx=0)
        self.cconv = nn.Conv1d(cd, cf, 3, padding=1)
        self.lay = nn.Sequential(nn.Linear(N_FEAT, ld), nn.ReLU())
        self.lstm = nn.LSTM(wd + cf + ld, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.drop, self.out, self.crf = nn.Dropout(0.3), nn.Linear(2 * hid, n_tags), CRF(n_tags)
    def emissions(self, w, c, f, mask):
        B, T, L = c.shape
        ce = self.cemb(c.view(B * T, L)).transpose(1, 2)
        ce = torch.relu(self.cconv(ce)).max(2).values.view(B, T, -1)          # char-CNN, max-pooled per word
        x = self.drop(torch.cat([self.wemb(w), ce, self.lay(f)], -1))
        packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=T)
        return self.out(self.drop(h))

def make_items(recs, vocab):
    return [(vocab.words(r["words"]), vocab.chars(r["words"]), layout_feats(r["words"], r["boxes"], r["W"], r["H"]),
             [T2I[t] for t in r["tags"]]) for r in recs if r["words"]]

def batchify(items):
    B, T, L = len(items), max(len(x[0]) for x in items), len(items[0][1][0])
    Wt, C = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, L, dtype=torch.long)
    F, Y, M = torch.zeros(B, T, N_FEAT), torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, dtype=torch.bool)
    for i, (w, c, f, y) in enumerate(items):
        n = len(w)
        Wt[i, :n], C[i, :n], F[i, :n] = torch.tensor(w), torch.tensor(c), torch.tensor(f)
        Y[i, :n], M[i, :n] = torch.tensor(y), True
    return Wt, C, F, Y, M

def train(train_recs, dev_recs, epochs=30, bs=16, lr=2e-3, log=print):
    torch.manual_seed(SEED); random.seed(SEED)
    vocab = Vocab([r["words"] for r in train_recs])
    tr, dv = make_items(train_recs, vocab), make_items(dev_recs, vocab)
    model = Tagger(len(vocab.w), len(vocab.c)); opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, hist = float("inf"), None, []
    for ep in range(1, epochs + 1):
        model.train(); random.shuffle(tr); t0, tl = time.time(), 0.0
        for i in range(0, len(tr), bs):
            Wt, C, F, Y, M = batchify(tr[i:i + bs])
            loss = model.crf.nll(model.emissions(Wt, C, F, M), Y, M)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item() * len(Wt)
        model.eval(); dl = 0.0
        with torch.no_grad():
            for i in range(0, len(dv), bs):
                Wt, C, F, Y, M = batchify(dv[i:i + bs])
                dl += model.crf.nll(model.emissions(Wt, C, F, M), Y, M).item() * len(Wt)
        tl, dl = tl / len(tr), dl / len(dv)
        hist.append({"epoch": ep, "train_loss": tl, "dev_loss": dl})
        log(f"epoch {ep:2d}  train loss {tl:7.3f}  dev loss {dl:7.3f}  ({time.time() - t0:.0f}s)")
        if dl < best: best, best_state = dl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, vocab, hist

def predict(model, vocab, words, boxes, W, H):
    """-> (tags via Viterbi, per-word confidence = softmax of emission score for the chosen tag)."""
    if not words: return [], []
    w, c, f, y = make_items([{"words": words, "boxes": boxes, "W": W, "H": H, "tags": ["O"] * len(words)}], vocab)[0]
    Wt, C, F, _, M = batchify([(w, c, f, y)])
    model.eval()
    with torch.no_grad():
        em = model.emissions(Wt, C, F, M); path = model.crf.decode(em, M)[0]; p = em[0].softmax(-1)
    return [TAGS[k] for k in path], [float(p[i, k]) for i, k in enumerate(path)]

def save(model, vocab, path=MODELS / "bilstm_crf.pt"):
    torch.save({"state": model.state_dict(), "w": vocab.w, "c": vocab.c}, path)

def load(path=MODELS / "bilstm_crf.pt"):
    ck = torch.load(path); v = Vocab(); v.w, v.c = ck["w"], ck["c"]
    m = Tagger(len(v.w), len(v.c)); m.load_state_dict(ck["state"]); m.eval()
    return m, v
