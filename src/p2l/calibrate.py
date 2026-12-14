"""Calibrator (logistic regression -> P(document fully correct)), statistically valid auto-post threshold
(fixed-sequence one-sided Clopper-Pearson), risk-coverage curves and calibration error."""
import math
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)

def cp_upper(errors, n, alpha=0.05):
    """95% one-sided upper bound on the true error rate after seeing `errors` mistakes in n posted."""
    return 1.0 if errors >= n else float(beta.ppf(1 - alpha, errors + 1, n - errors))

def pick_tau(scores, correct, ceiling, alpha=0.05):
    """Lowest threshold whose posted set provably (95%) has error <= ceiling. None if not achievable."""
    n_min = math.ceil(3 / ceiling)                                  # fewest posts that could ever prove it
    pairs = sorted(zip(scores, correct), key=lambda x: -x[0])
    best, errs = None, 0
    for k, (s, c) in enumerate(pairs, 1):                           # strict -> loose
        errs += (not c)
        if k < n_min: continue
        if k < len(pairs) and pairs[k][0] == s: continue            # keep tied scores together
        ub = cp_upper(errs, k, alpha)
        if ub > ceiling: break                                      # fixed sequence: stop at first failure
        best = {"tau": float(s), "posted": k, "coverage": k / len(pairs), "errors": errs, "upper_bound": ub}
    return best

def risk_coverage(scores, correct):
    o = np.argsort(-np.asarray(scores)); wrong = 1 - np.asarray(correct, float)[o]
    k = np.arange(1, len(o) + 1)
    return pd.DataFrame({"coverage": k / len(o), "risk": np.cumsum(wrong) / k})

def ece(scores, correct, bins=10):
    s, c = np.asarray(scores), np.asarray(correct, float); idx = np.minimum((s * bins).astype(int), bins - 1)
    return float(sum(abs(c[idx == b].mean() - s[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))
