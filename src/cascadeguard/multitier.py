"""Three-tier cascade: small -> mid -> large, with both thresholds certified by Learn-then-Test.

Routing: answer with the small tier if s1 >= l1, else with the mid tier if s2 >= l2, else call large.
Loss per query (excess error over always-large, clipped at 0 as in calibrate.py):
    1{s1 >= l1} (e1 - eL)+  +  1{s1 < l1, s2 >= l2} (e2 - eL)+      in [0, 1]
Certification: for each mid threshold l2 in a fixed candidate list, run fixed-sequence testing over
l1 (most to least conservative) at level delta / len(list) (Bonferroni across the sequences), so every
certified pair is valid simultaneously with probability >= 1 - delta. Among certified pairs we pick
the one with the fewest large calls on calibration, then the fewest mid calls.
l2 = inf (never use mid) is always a candidate, so the search includes the plain two-tier cascade.
"""
import math

import numpy as np

from .calibrate import p_value

QUANTILES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def route(s1, s2, l1: float, l2: float) -> np.ndarray:
    """0 = small, 1 = mid, 2 = large, per query."""
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    return np.where(s1 >= l1, 0, np.where(s2 >= l2, 1, 2))


def losses(s1, s2, e1, e2, eL, l1: float, l2: float, clip: bool = True) -> np.ndarray:
    d1, d2 = np.asarray(e1, float) - eL, np.asarray(e2, float) - eL
    if clip:
        d1, d2 = np.maximum(d1, 0), np.maximum(d2, 0)
    t = route(s1, s2, l1, l2)
    return np.where(t == 0, d1, np.where(t == 1, d2, 0.0))


def risk(s1, s2, e1, e2, eL, l1: float, l2: float) -> float:
    """True (signed) excess risk over always-large on labeled data."""
    return float(losses(s1, s2, e1, e2, eL, l1, l2, clip=False).mean())


def candidates_l2(s2, quantiles=QUANTILES) -> list[float]:
    return sorted({float(np.quantile(s2, q)) for q in quantiles}) + [math.inf]


def select_thresholds(s1, s2, e1, e2, eL, alpha: float, delta: float, l2_list=None) -> tuple[float, float]:
    """Cheapest certified (l1, l2); (inf, inf) means escalate everything to large."""
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    eL = np.asarray(eL, float)
    l2_list = candidates_l2(s2) if l2_list is None else l2_list
    level = delta / len(l2_list)
    best, best_cost = (math.inf, math.inf), (1.0, 0.0)
    for l2 in l2_list:
        for l1 in [math.inf, *np.unique(s1)[::-1]]:          # inf first: small never answers, mid alone
            if p_value(losses(s1, s2, e1, e2, eL, l1, l2), alpha) > level:
                break                                        # fixed sequence within this l2
            t = route(s1, s2, l1, l2)
            cost = (float((t == 2).mean()), float((t == 1).mean()))
            if cost < best_cost:
                best, best_cost = (float(l1), float(l2)), cost
    return best
