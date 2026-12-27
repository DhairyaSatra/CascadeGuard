"""Score ablation: which features matter? AUROC on held-out rows, and large-call share certified at alpha=0.1.
  PYTHONPATH=src .venv/bin/python experiments/04_ablations.py --dataset triviaqa
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascadeguard.calibrate import select_threshold
from cascadeguard.score import table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--small", default="small", help="small-tier cache dir")
ap.add_argument("--logprobs", action="store_true", help="add token-logprob features (cache needs --logprobs)")
a = ap.parse_args()
def run(rows, label, c=None):
    X, ok = np.array([r["x"] for r in rows]), np.array([r["small_ok"] for r in rows], float)
    lg, split = np.array([r["large_ok"] for r in rows], float), np.array([r["split"] for r in rows])
    c = c or list(range(X.shape[1]))
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[split == "train"][:, c], ok[split == "train"])
    s = m.predict_proba(X[:, c])[:, 1]
    held, cal, tst = split != "train", split == "calib", split == "test"
    lam = select_threshold(s[cal], 1 - ok[cal], 1 - lg[cal], 0.1, 0.1)
    print(f"{label:42s} AUROC {roc_auc_score(ok[held], s[held]):.3f} | small acc {ok.mean():.3f} | large-call share @alpha=0.1: {(s[tst] < lam).mean():.2f}")


rows = table(a.dataset, small=a.small, logprobs=a.logprobs)
X, ok = np.array([r["x"] for r in rows]), np.array([r["small_ok"] for r in rows], float)
lg, split = np.array([r["large_ok"] for r in rows], float), np.array([r["split"] for r in rows])
sets = {"top-share only": [0], "agreement (share, entropy, #clusters)": [0, 1, 2], "agreement + question length": [0, 1, 2, 3],
        "agreement + answer shape": [0, 1, 2, 4, 5, 6, 7], "all features": list(range(8))}
if X.shape[1] > 8:
    sets["logprobs only"] = [8, 9, 10]; sets["all + logprobs"] = list(range(11))
print(f"{a.dataset} ({len(rows)} rows)  [feature sets]")
for name, c in sets.items():
    run(rows, name, c)
print("[number of samples k, all features]")
for k in (1, 3, 5):
    run(table(a.dataset, k=k, small=a.small, logprobs=a.logprobs), f"k={k}")
