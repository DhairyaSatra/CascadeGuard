"""Cost-accuracy curves: always-small/large, agreement-threshold cascade, fitted-score cascade, and certified (LTT) points.
  PYTHONPATH=src .venv/bin/python experiments/02_pareto.py --dataset triviaqa
"""
import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cascadeguard.calibrate import select_threshold
from cascadeguard.score import fit_score_model, table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--small", default="small", help="small-tier cache dir")
ap.add_argument("--logprobs", action="store_true", help="add token-logprob features (cache needs --logprobs)")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
a = ap.parse_args()

rows = table(a.dataset, small=a.small, logprobs=a.logprobs, shape=not a.no_shape)
model = fit_score_model(rows)
te = [r for r in rows if r["split"] == "test"]
ca = [r for r in rows if r["split"] == "calib"]
sc = lambda rs: model.predict_proba([r["x"] for r in rs])[:, 1]
ok = lambda rs, k: np.array([r[k] for r in rs], float)
S_t, S_c, top_t = sc(te), sc(ca), np.array([r["x"][0] for r in te])


def point(score, lam):                             # (large-call share, cascade accuracy) on test
    acc = np.where(score >= lam, ok(te, "small_ok"), ok(te, "large_ok"))
    return float((score < lam).mean()), float(acc.mean())


small, large = ok(te, "small_ok").mean(), ok(te, "large_ok").mean()
print(f"{a.dataset}: test n={len(te)} | always-small acc {small:.3f} | always-large acc {large:.3f}")
curves = {"top-share agreement": top_t, "fitted score": S_t}
plt.figure(figsize=(6, 4))
for name, s in curves.items():
    pts = sorted(point(s, l) for l in np.unique(s))
    plt.plot(*zip(*pts), label=name)
es, el = 1 - ok(ca, "small_ok"), 1 - ok(ca, "large_ok")
for alpha in (0.02, 0.05, 0.1):
    lam = select_threshold(S_c, es, el, alpha, 0.1)
    c, acc = point(S_t, lam)
    print(f"certified alpha={alpha}: large-call share {c:.2f}, accuracy {acc:.3f} (loss vs large {large - acc:+.3f})")
    plt.scatter([c], [acc], marker="*", s=120, label=f"certified a={alpha}")
plt.scatter([0, 1], [small, large], c="k", label="always small / large")
plt.xlabel("share of queries sent to large model"); plt.ylabel("accuracy"); plt.title(a.dataset); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"outputs/pareto_{a.dataset}{"" if a.small == "small" else "_" + a.small}.png", dpi=150)
