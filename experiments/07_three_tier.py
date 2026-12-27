"""stronger small model (Qwen2.5-14B) and a three-tier cascade 7B -> 14B -> gpt-oss-120b.
Compares, on the same queries and the same 500 calibration/test resplits:
  two-tier 7B -> large, two-tier 14B -> large, three-tier 7B -> 14B -> large.
  PYTHONPATH=src .venv/bin/python experiments/07_three_tier.py --dataset triviaqa [--mid small-14b] [--logprobs]
"""
import argparse
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from cascadeguard import multitier
from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.score import fit_score_model, table

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="triviaqa")
ap.add_argument("--small", default="small")
ap.add_argument("--mid", default="small-14b")
ap.add_argument("--logprobs", action="store_true", help="add logprob features (both caches need them)")
ap.add_argument("--resplits", type=int, default=500)
ap.add_argument("--delta", type=float, default=0.1)
a = ap.parse_args()

R1 = {r["id"]: r for r in table(a.dataset, small=a.small, logprobs=a.logprobs)}
R2 = {r["id"]: r for r in table(a.dataset, small=a.mid, logprobs=a.logprobs)}
ids = sorted(R1.keys() & R2.keys())
r1, r2 = [R1[i] for i in ids], [R2[i] for i in ids]
m1, m2 = fit_score_model(r1), fit_score_model(r2)                 # each fit on its own train split
pool = [k for k, i in enumerate(ids) if R1[i]["split"] != "train"]
P1, P2 = [r1[k] for k in pool], [r2[k] for k in pool]
s1, s2 = m1.predict_proba([r["x"] for r in P1])[:, 1], m2.predict_proba([r["x"] for r in P2])[:, 1]
e1 = np.array([not r["small_ok"] for r in P1], float)
e2 = np.array([not r["small_ok"] for r in P2], float)
eL = np.array([not r["large_ok"] for r in P1], float)

print(f"{a.dataset}: {len(ids)} queries, pool {len(pool)} | accuracy 7B {1 - e1.mean():.3f}, 14B {1 - e2.mean():.3f}, "
      f"large {1 - eL.mean():.3f}")
print(f"held-out AUROC: 7B score {roc_auc_score(1 - e1, s1):.3f}, 14B score {roc_auc_score(1 - e2, s2):.3f}")

rng = np.random.default_rng(0)
splits = [rng.permutation(len(pool)) for _ in range(a.resplits)]
for alpha in (0.02, 0.05, 0.1):
    out = {k: {"viol": 0, "large": [], "mid": [], "acc": []} for k in ("7B->L", "14B->L", "7B->14B->L")}
    for idx in splits:
        c, t = idx[: len(idx) // 2], idx[len(idx) // 2:]
        for name, s, e in (("7B->L", s1, e1), ("14B->L", s2, e2)):
            lam = select_threshold(s[c], e[c], eL[c], alpha, a.delta)
            o = out[name]
            o["viol"] += lam < math.inf and risk(s[t], e[t], eL[t], lam) > alpha
            use = s[t] >= lam
            o["large"].append(1 - use.mean()); o["mid"].append(float(name == "14B->L"))
            o["acc"].append(1 - np.where(use, e[t], eL[t]).mean())
        l1, l2 = multitier.select_thresholds(s1[c], s2[c], e1[c], e2[c], eL[c], alpha, a.delta)
        tr = multitier.route(s1[t], s2[t], l1, l2)
        o = out["7B->14B->L"]
        o["viol"] += multitier.risk(s1[t], s2[t], e1[t], e2[t], eL[t], l1, l2) > alpha
        o["large"].append((tr == 2).mean()); o["mid"].append((tr >= 1).mean())   # 14B runs on everything 7B passes on
        o["acc"].append(1 - np.choose(tr, [e1[t], e2[t], eL[t]]).mean())
    print(f"\nalpha={alpha} delta={a.delta} (always-large accuracy {1 - eL.mean():.3f})")
    for name, o in out.items():
        print(f"  {name:11s} violations {o['viol'] / a.resplits:.3f} | large calls {np.mean(o['large']):.2f} | "
              f"14B runs {np.mean(o['mid']):.2f} | accuracy {np.mean(o['acc']):.3f} "
              f"({np.mean(o['acc']) - (1 - eL.mean()):+.3f})")
