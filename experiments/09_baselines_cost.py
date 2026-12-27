"""Why certify, and what does it really save?
(1) Baselines over 500 calibration/test resplits: our certified threshold vs the usual "pick the cheapest threshold whose
    EMPIRICAL calibration risk is <= alpha" (no guarantee) vs a hand-set agreement threshold.
(2) Cost model: the cascade always pays for k small samples, so savings depend on the small/large price ratio rho.
  PYTHONPATH=src .venv/bin/python experiments/09_baselines_cost.py --dataset triviaqa --logprobs --small small-lp
"""
import argparse

import numpy as np

from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.score import fit_score_model, table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--small", default="small")
ap.add_argument("--logprobs", action="store_true")
ap.add_argument("--resplits", type=int, default=500)
ap.add_argument("--hand", type=float, default=0.8, help="hand-set top-cluster share threshold (4 of 5 samples agree)")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
ap.add_argument("--k", type=int, default=None, help="use only the first k of the 5 cached samples")
a = ap.parse_args()

rows = table(a.dataset, small=a.small, logprobs=a.logprobs, shape=not a.no_shape, k=a.k)
model = fit_score_model(rows)
pool = [r for r in rows if r["split"] != "train"]
s = model.predict_proba([r["x"] for r in pool])[:, 1]
top = np.array([r["x"][0] for r in pool])
es, el = 1 - np.array([r["small_ok"] for r in pool], float), 1 - np.array([r["large_ok"] for r in pool], float)


def empirical(s_c, es_c, el_c, alpha):
    """Cheapest lambda whose empirical excess risk on calibration data is <= alpha (no statistical correction)."""
    best = np.inf
    for lam in np.unique(s_c):
        if risk(s_c, es_c, el_c, lam) <= alpha:
            best = min(best, lam)
    return best


print(f"{a.dataset}: pool {len(pool)} | small acc {1 - es.mean():.3f} | large acc {1 - el.mean():.3f}")
rng = np.random.default_rng(0)
shares = {}
for alpha in (0.02, 0.05, 0.1):
    print(f"alpha={alpha}  (violation = held-out excess risk > alpha; delta 0.1)")
    for name in ("certified (LTT)", "empirical threshold", f"hand-set top-share>={a.hand}"):
        viol, cost = 0, []
        for _ in range(a.resplits):
            idx = rng.permutation(len(pool)); c, t = idx[: len(idx) // 2], idx[len(idx) // 2:]
            if name.startswith("cert"):
                lam, sc_ = select_threshold(s[c], es[c], el[c], alpha, 0.1), s
            elif name.startswith("emp"):
                lam, sc_ = empirical(s[c], es[c], el[c], alpha), s
            else:
                lam, sc_ = a.hand, top
            viol += risk(sc_[t], es[t], el[t], lam) > alpha if lam != np.inf else 0
            cost.append(float((sc_[t] < lam).mean()) if lam != np.inf else 1.0)
        shares[(alpha, name)] = np.mean(cost)
        print(f"  {name:28s} violations {viol / a.resplits:5.3f} | large-call share {np.mean(cost):.2f}")

print("\nCost model: relative cost = k*rho + large-call share (always-large = 1); rho = price of one small sample / one large call")
print(f"{'':22s}" + "".join(f"rho={r:<7}" for r in (0.01, 0.03, 0.1, 0.2)))
for alpha in (0.05, 0.1):
    for k in (a.k or 5,):
        sh = shares[(alpha, "certified (LTT)")]
        print(f"alpha={alpha} k={k} samples  " + "".join(f"{1 - (k * r + sh):+8.2f}  " for r in (0.01, 0.03, 0.1, 0.2)) + "  (positive = cheaper than always-large)")
