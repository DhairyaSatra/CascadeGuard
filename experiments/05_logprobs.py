"""do token-logprob features improve the score? Compared on the SAME cache, so sampling noise
between generation runs (AUROC moves ~0.04 between two runs of the same model) does not leak in.
Reports held-out AUROC with a paired bootstrap CI for the gain, and validity/savings over 500 resplits.
  PYTHONPATH=src .venv/bin/python experiments/05_logprobs.py --dataset triviaqa --small small-lp
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.score import table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--small", default="small-lp", help="cache dir generated with --logprobs")
ap.add_argument("--resplits", type=int, default=500)
a = ap.parse_args()

rows = table(a.dataset, small=a.small, logprobs=True)
X = np.array([r["x"] for r in rows])
ok = np.array([r["small_ok"] for r in rows], float)
lg = np.array([r["large_ok"] for r in rows], float)
tr = np.array([r["split"] == "train" for r in rows])
held = ~tr
sets = {"base (8 features)": list(range(8)), "logprobs only (3)": [8, 9, 10], "agreement + logprobs (6)": [0, 1, 2, 8, 9, 10], "base + logprobs (11)": list(range(11))}

scores = {}
for name, c in sets.items():                                   # scaled: logprobs and counts differ in range
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr][:, c], ok[tr])
    scores[name] = m.predict_proba(X[held][:, c])[:, 1]

y, es, el = ok[held], 1 - ok[held], 1 - lg[held]
print(f"{a.dataset} / {a.small}: {len(rows)} rows, {held.sum()} held out | small acc {ok.mean():.3f} | large acc {lg.mean():.3f}")
rng = np.random.default_rng(0)
boot = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
base = scores["base (8 features)"]
for name, s in scores.items():
    line = f"  {name:22s} AUROC {roc_auc_score(y, s):.3f}"
    if name != "base (8 features)":
        d = [roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], base[b]) for b in boot if 0 < y[b].sum() < len(b)]
        line += f" | gain vs base {np.mean(d):+.3f} [95% CI {np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
    print(line)
    for alpha in (0.05, 0.1):
        viol, cost, r2 = 0, [], np.random.default_rng(1)
        for _ in range(a.resplits):
            idx = r2.permutation(len(y)); c, t = idx[: len(idx) // 2], idx[len(idx) // 2:]
            lam = select_threshold(s[c], es[c], el[c], alpha, 0.1)
            if lam == np.inf:
                cost.append(1.0); continue
            viol += risk(s[t], es[t], el[t], lam) > alpha
            cost.append(float((s[t] < lam).mean()))
        print(f"      alpha={alpha}: violations {viol / a.resplits:.3f} (delta 0.1) | large-call share {np.mean(cost):.2f}")
