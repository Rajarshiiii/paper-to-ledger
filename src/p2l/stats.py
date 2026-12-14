"""Significance and uncertainty: exact McNemar test (paired) and bootstrap confidence intervals."""
import numpy as np
from scipy.stats import binomtest

def mcnemar(a, b):
    """a, b: per-document correctness of two systems on the same documents."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only A right": only_a, "only B right": only_b, "p_value": float(p)}

def bootstrap_ci(x, n=2000, seed=2026):
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
