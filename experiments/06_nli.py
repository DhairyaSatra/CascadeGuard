"""exact-match vs NLI (semantic) clustering, on the same cache, with and without logprob features.
Labels stay exact match vs gold; only the clustering (and so the features and the majority answer) changes.
  PYTHONPATH=src .venv/bin/python experiments/06_nli.py --dataset triviaqa --small small-lp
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
ap.add_argument("--small", default="small-lp")
ap.add_argument("--resplits", type=int, default=500)
a = ap.parse_args()
lp = a.small != "small"                                        # the original cache has no logprobs


def evaluate(rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    ok, lg = np.array([r["small_ok"] for r in rows], float), np.array([r["large_ok"] for r in rows], float)
    tr = np.array([r["split"] == "train" for r in rows])
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], ok[tr])
    s, y = m.predict_proba(X[~tr])[:, 1], ok[~tr]
    es, el = 1 - y, 1 - lg[~tr]
    out = {"acc": ok.mean(), "y": y, "s": s}
    for alpha in (0.05, 0.1):
        viol, cost, rng = 0, [], np.random.default_rng(1)
        for _ in range(a.resplits):
            idx = rng.permutation(len(y)); c, t = idx[: len(idx) // 2], idx[len(idx) // 2:]
            lam = select_threshold(s[c], es[c], el[c], alpha, 0.1)
            if lam == np.inf:
                cost.append(1.0); continue
            viol += risk(s[t], es[t], el[t], lam) > alpha
            cost.append(float((s[t] < lam).mean()))
        out[alpha] = (viol / a.resplits, np.mean(cost))
    return out


res = {}
for clus in ("exact", "nli"):
    rows = table(a.dataset, small=a.small, logprobs=lp, nli=clus == "nli")
    res[clus, "base"] = evaluate(rows, list(range(8)))
    if lp:
        res[clus, "base+lp"] = evaluate(rows, list(range(11)))

print(f"{a.dataset} / {a.small}: small majority acc exact {res['exact', 'base']['acc']:.3f}, nli {res['nli', 'base']['acc']:.3f}")
rng = np.random.default_rng(0)
for feats in ("base", "base+lp") if lp else ("base",):
    ref = res["exact", feats]
    y = ref["y"]
    boot = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    for clus in ("exact", "nli"):
        r = res[clus, feats]
        line = f"  {clus:5s} {feats:8s} AUROC {roc_auc_score(r['y'], r['s']):.3f}"
        if clus == "nli" and np.array_equal(r["y"], y):           # paired CI only when labels line up
            d = [roc_auc_score(y[b], r["s"][b]) - roc_auc_score(y[b], ref["s"][b]) for b in boot if 0 < y[b].sum() < len(b)]
            line += f" | vs exact {np.mean(d):+.3f} [95% CI {np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        line += "".join(f" | a={al}: viol {r[al][0]:.3f} large {r[al][1]:.2f}" for al in (0.05, 0.1))
        print(line)
