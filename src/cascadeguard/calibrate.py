"""Learn-then-Test threshold selection (the core guarantee).

Bound the cascade's excess error over always-large:
    R(lam) = E[ 1{s(x) >= lam} * (err_small(x) - err_large(x)) ]  <=  alpha
Test thresholds from most to least conservative (fixed-sequence testing) and return the cheapest
lam whose bound is certified at level delta. weights=None is the unweighted (static) test.
"""
import math

import numpy as np
from scipy.stats import binom


def p_value(losses, alpha: float, weights=None) -> float:
    """Super-uniform p-value for H0: R > alpha, via min(Hoeffding, Bentkus). Losses are in [0,1]."""
    l, t = np.asarray(losses, float), alpha
    if weights is None:
        n, m = len(l), l.mean()
    else:  # ponytail: weighted mean + Kish n_eff in Hoeffding only (approximate); Bentkus skipped, exact bound later if needed
        w = np.asarray(weights, float)
        n, m = w.sum() ** 2 / (w ** 2).sum(), (w * l).sum() / w.sum()
        return math.exp(-2 * n * max(t - m, 0) ** 2)
    hoeff = math.exp(-2 * n * max(t - m, 0) ** 2)
    bentkus = math.e * binom.cdf(math.ceil(n * m), n, t)
    return min(1.0, hoeff, bentkus)


def select_threshold(scores, err_small, err_large, alpha: float, delta: float, weights=None) -> float:
    """Cheapest certified lam (inf if none: escalate everything, which has zero excess risk)."""
    s, d = np.asarray(scores, float), np.asarray(err_small, float) - np.asarray(err_large, float)
    d = np.maximum(d, 0)  # ponytail: counts only "small wrong, large right"; upper-bounds R and keeps loss in [0,1] (tight Bentkus). Signed loss is looser
    best = math.inf
    for lam in np.unique(s)[::-1]:                    # observed scores, most -> least conservative
        if p_value(np.where(s >= lam, d, 0.0), alpha, weights) > delta:
            break                                     # fixed-sequence: stop at first failure
        best = lam
    return best


def risk(scores, err_small, err_large, lam) -> float:
    """True (signed) excess risk R(lam) on labeled data."""
    s, d = np.asarray(scores, float), np.asarray(err_small, float) - np.asarray(err_large, float)
    return float(np.where(s >= lam, d, 0.0).mean())
