"""Gradual drift: live traffic ramps from the source dataset to the target over 10 windows.
Per window we only see unlabeled queries; compare a frozen static lambda, a re-weighted lambda, and re-weighted + ESS fallback.
  PYTHONPATH=src .venv/bin/python experiments/03b_drift.py --source triviaqa --target gsm8k --alpha 0.2
"""
import argparse

import numpy as np

from cascadeguard.calibrate import select_threshold
from cascadeguard.score import fit_score_model, table
from cascadeguard.shift import drift_fallback, effective_sample_size, embed_rows, importance_weights

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="triviaqa")
ap.add_argument("--target", default="gsm8k")
ap.add_argument("--alpha", type=float, default=0.2)
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--ess_floor", type=float, default=30)
ap.add_argument("--audit", type=float, default=0.02, help="fraction of live traffic sent to both models for labels")
ap.add_argument("--eta", type=float, default=1.0, help="step size of the online threshold update")
ap.add_argument("--small_target", default=None, help="small-tier cache dir for the target dataset (default: --small)")
ap.add_argument("--small", default="small", help="small-tier cache dir")
ap.add_argument("--logprobs", action="store_true", help="add token-logprob features (cache needs --logprobs)")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
a = ap.parse_args()
delta, W, rng = 0.1, 10, np.random.default_rng(0)

src, tgt = table(a.source, small=a.small, logprobs=a.logprobs, shape=not a.no_shape), table(a.target, small=a.small_target or a.small, logprobs=a.logprobs, shape=not a.no_shape)
model = fit_score_model(src)
pool = [r for r in src if r["split"] != "train"]
Pq, Tq = embed_rows(a.source, pool), embed_rows(a.target, tgt)
sc = lambda rows: model.predict_proba([r["x"] for r in rows])[:, 1]
loss = lambda rows: np.maximum((1 - np.array([r["small_ok"] for r in rows], float)) - (1 - np.array([r["large_ok"] for r in rows], float)), 0)
Sp, Lp, St, Lt = sc(pool), loss(pool), sc(tgt), loss(tgt)
risk = lambda s, l, lam: float(np.where(s >= lam, l, 0).mean())   # true (clipped-loss) risk of a window

names = ("static", "weighted", "weighted+fallback", "static+audit", "weighted+audit")
viol, share, ess_w = np.zeros((5, W)), np.zeros((5, W)), np.zeros(W)
for _ in range(a.reps):
    perm = rng.permutation(len(pool)); cal, stream = perm[: len(pool) // 2], perm[len(pool) // 2:]
    lam0 = select_threshold(Sp[cal], (Lp[cal] > 0).astype(float), np.zeros(len(cal)), a.alpha, delta)  # clipped loss as err_small-err_large
    la = [lam0, None]                                                 # online lambdas for static+audit / weighted+audit
    for w in range(W):
        p = w / (W - 1)                                            # target share of traffic in this window
        nt = int(round(p * 300)); i = rng.choice(stream, 300 - nt); j = rng.choice(len(tgt), nt)
        s_win, l_win = np.r_[Sp[i], St[j]], np.r_[Lp[i], Lt[j]]
        live = np.vstack([Pq[i], Tq[j]])
        wts = importance_weights(Pq[cal], live, folds=5)
        ess = effective_sample_size(wts); ess_w[w] += ess
        lw = select_threshold(Sp[cal], (Lp[cal] > 0).astype(float), np.zeros(len(cal)), a.alpha, delta, weights=wts)
        if la[1] is None: la[1] = lw                                 # weighted+audit starts from the first weighted lambda
        lams = (lam0, lw, drift_fallback(ess, a.ess_floor, lw, np.inf), la[0], la[1])
        aud = rng.random(len(s_win)) < a.audit                       # shadow audit: these queries get both models' labels
        for m, lam in enumerate(lams):
            viol[m, w] += risk(s_win, l_win, lam) > a.alpha; share[m, w] += (s_win < lam).mean()
        for m in (0, 1):                                               # online update from the audited sample only
            if aud.any():
                r_hat = float(np.where(s_win[aud] >= la[m], l_win[aud], 0).mean())
                la[m] = float(np.clip(la[m] + a.eta * (r_hat - a.alpha), 0, 1.01))
print(f"{a.source} -> {a.target} gradual drift | alpha={a.alpha} delta={delta} | window = 300 live queries")
print("target share      " + " ".join(f"{w/(W-1):5.2f}" for w in range(W)))
for m, n in enumerate(names):
    print(f"{n:18s} viol  " + " ".join(f"{v/a.reps:5.2f}" for v in viol[m]) + f"  | mean large share {np.mean(share[m]/a.reps):.2f}")
print("mean ESS          " + " ".join(f"{e/a.reps:5.0f}" for e in ess_w))
