"""L1 capture-quality gate: MobileNetV3-Small CNN classifying a photo as good / blurry / dark / glare.
Trained on good receipts with synthetic defects drawn fresh each epoch."""
import time
import numpy as np, cv2, torch, torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset, DataLoader
from p2l.paths import PROC, MODELS

CLASSES = ["good", "blurry", "dark", "glare"]
SIZE = 320
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def degrade(im, cls, rng):
    s = im.width / 640
    if cls == "good":
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        if rng.random() < 0.5: im = im.rotate(rng.uniform(-3, 3), fillcolor=(255, 255, 255))
    elif cls == "blurry":
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(2.5, 6) * s))           # out of focus
        else:                                                                           # shaky hand
            k = max(3, int(rng.uniform(9, 21) * s)) | 1
            ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1
            ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1), (k, k))
            im = Image.fromarray(cv2.filter2D(np.asarray(im), -1, ker / max(ker.sum(), 1e-6)))
    elif cls == "dark":
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.12, 0.3))
        a = np.asarray(im, np.float32) + rng.normal(0, 6, (im.height, im.width, 1))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif cls == "glare":
        a = np.asarray(im, np.float32); h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(int(rng.integers(1, 3))):
            cy, cx, r = rng.uniform(.2, .8) * h, rng.uniform(.2, .8) * w, rng.uniform(.25, .45) * min(h, w)
            a = a + np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))[..., None] * 255 * rng.uniform(.8, 1.2)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im

def to_tensor(im):
    x = torch.from_numpy(np.asarray(im.convert("RGB").resize((SIZE, SIZE)), np.float32) / 255).permute(2, 0, 1)
    return (x - MEAN) / STD

class QDataset(Dataset):
    """Every image appears once per class; defects are random (fixed seed for evaluation sets)."""
    def __init__(self, paths, seed=None):
        self.items, self.seed = [(p, c) for p in paths for c in range(len(CLASSES))], seed
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, c = self.items[i]
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        return to_tensor(degrade(Image.open(p).convert("RGB"), CLASSES[c], rng)), c

def cache_images(docs, max_side=640):
    out = PROC / "qimg"; out.mkdir(exist_ok=True); paths = []
    for d in docs:
        f = out / f"{d['id']}.jpg"
        if not f.exists():
            im = Image.open(PROC / d["image"]).convert("RGB"); im.thumbnail((max_side, max_side)); im.save(f, quality=90)
        paths.append(f)
    return paths

def build():
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, len(CLASSES))
    return m

def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"

@torch.no_grad()
def predict_loader(m, dl, dev):
    m.eval(); ys, ps = [], []
    for x, y in dl:
        ps.append(m(x.to(dev)).softmax(-1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def train(train_paths, val_paths, epochs=4, log=print):
    dev = device(); m = build().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    tl = DataLoader(QDataset(train_paths), batch_size=32, shuffle=True)
    vl = DataLoader(QDataset(val_paths, seed=2026), batch_size=64)
    best, state, hist = -1, None, []
    for ep in range(1, epochs + 1):
        m.train(); t0, tot, n = time.time(), 0.0, 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(y); n += len(y)
        y, p = predict_loader(m, vl, dev); acc = float((p.argmax(1) == y).mean())
        hist.append({"epoch": ep, "train_loss": tot / n, "val_acc": acc})
        log(f"epoch {ep}  train loss {tot / n:.3f}  val accuracy {acc:.3f}  ({time.time() - t0:.0f}s)")
        if acc > best: best, state = acc, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); torch.save(state, MODELS / "quality_cnn.pt")
    return m, hist

def load():
    m = build(); m.load_state_dict(torch.load(MODELS / "quality_cnn.pt", map_location="cpu")); return m.eval()

@torch.no_grad()
def predict(m, im):
    """-> (class, {class: probability}) for one PIL image."""
    p = m(to_tensor(im).unsqueeze(0).to(next(m.parameters()).device)).softmax(-1)[0].cpu().numpy()
    return CLASSES[int(p.argmax())], {c: float(v) for c, v in zip(CLASSES, p)}
