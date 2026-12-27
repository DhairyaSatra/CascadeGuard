"""Does the guarantee hold? Resplit calib/test 500x; violation rate should be <= delta.
  PYTHONPATH=src .venv/bin/python experiments/01_validity.py --dataset triviaqa
"""
import argparse

import numpy as np

from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.score import fit_score_model, table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--resplits", type=int, default=500)
ap.add_argument("--judge", action="store_true", help="use judge-relaxed labels")
ap.add_argument("--small", default="small", help="small-tier cache dir")
ap.add_argument("--logprobs", action="store_true", help="add token-logprob features (cache needs --logprobs)")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
ap.add_argument("--k", type=int, default=None, help="use only the first k of the 5 cached samples")
a = ap.parse_args()

rows = table(a.dataset, judge=a.judge, small=a.small, logprobs=a.logprobs, shape=not a.no_shape, k=a.k)
model = fit_score_model(rows)
pool = [r for r in rows if r["split"] != "train"]           # score model never saw these
s = model.predict_proba([r["x"] for r in pool])[:, 1]
es, el = np.array([r["small_ok"] == 0 for r in pool], float), np.array([r["large_ok"] == 0 for r in pool], float)
print(f"{a.dataset}: pool {len(pool)} | always-small excess risk {risk(s, es, el, 0):+.3f}")

rng = np.random.default_rng(0)
for alpha in (0.02, 0.05, 0.1):
    delta, viol, cost, cert = 0.1, 0, [], 0
    for _ in range(a.resplits):
        idx = rng.permutation(len(pool)); c, t = idx[: len(idx) // 2], idx[len(idx) // 2:]
        lam = select_threshold(s[c], es[c], el[c], alpha, delta)
        if lam == np.inf:
            cost.append(1.0); continue                      # everything escalated
        cert += 1; viol += risk(s[t], es[t], el[t], lam) > alpha
        cost.append(float((s[t] < lam).mean()))             # share sent to the large model
    print(f"alpha={alpha} delta={delta}: violations {viol}/{a.resplits} ({viol/a.resplits:.3f}) | "
          f"certified {cert}/{a.resplits} | mean large-call share {np.mean(cost):.2f}")
