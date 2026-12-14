"""Project address book: every notebook and script imports paths from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"              # downloaded datasets, untouched
PROC = DATA / "processed"       # our cleaned versions + splits
MODELS = ROOT / "models"        # trained weights (local copies)
RESULTS = ROOT / "results"      # metrics, tables, charts for the dashboard
CONFIGS = ROOT / "configs"
SEED = 2026                     # one seed for every random choice

for p in (RAW, PROC, MODELS, RESULTS, CONFIGS):
    p.mkdir(parents=True, exist_ok=True)
