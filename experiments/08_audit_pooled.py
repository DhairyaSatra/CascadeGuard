"""Shadow audit that FEEDS the weighted test (the simple online update in 03b was a negative result).
A small share of live queries goes through both models, giving true labels on the live distribution.
Those rows are pooled with the importance-weighted calibration rows (balance-heuristic weights), so the
certified lambda uses real target labels instead of discarding them.
  PYTHONPATH=src .venv/bin/python experiments/08_audit_pooled.py --source triviaqa --target gsm8k --alpha 0.2
"""
import argparse

import numpy as np

from cascadeguard.calibrate import select_threshold
from cascadeguard.score import fit_score_model, table
from cascadeguard.shift import domain_ratios, drift_fallback, effective_sample_size, embed_rows, pooled_weights

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="triviaqa")
ap.add_argument("--target", default="gsm8k")
ap.add_argument("--alpha", type=float, default=0.2)
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--ess_floor", type=float, default=0.7, help="fallback floor as a share of calibration size")
ap.add_argument("--audits", type=float, nargs="+", default=[0.05, 0.1, 0.2])
ap.add_argument("--small_target", default=None, help="small-tier cache dir for the target dataset (default: --small)")
ap.add_argument("--small", default="small")
ap.add_argument("--logprobs", action="store_true")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
a = ap.parse_args()
delta, W, N, rng = 0.1, 10, 300, np.random.default_rng(0)

kw = dict(small=a.small, logprobs=a.logprobs, shape=not a.no_shape)
src, tgt = table(a.source, **kw), table(a.target, **{**kw, 'small': a.small_target or a.small})
model = fit_score_model(src)
pool = [r for r in src if r["split"] != "train"]
Pq, Tq = embed_rows(a.source, pool), embed_rows(a.target, tgt)
sc = lambda rows: model.predict_proba([r["x"] for r in rows])[:, 1]
loss = lambda rows: np.maximum((1 - np.array([r["small_ok"] for r in rows], float)) - (1 - np.array([r["large_ok"] for r in rows], float)), 0)
Sp, Lp, St, Lt = sc(pool), loss(pool), sc(tgt), loss(tgt)
risk = lambda s, l, lam: float(np.where(s >= lam, l, 0).mean())
Z = np.zeros

names = ["static", "weighted", "weighted+fallback"] + [f"pooled {e:.0%}" for e in a.audits] + [f"pooled {e:.0%}+fallback" for e in a.audits]
M = len(names)
viol, share = Z((M, W)), Z((M, W))
for _ in range(a.reps):
    perm = rng.permutation(len(pool)); cal, stream = perm[: len(pool) // 2], perm[len(pool) // 2:]
    floor = a.ess_floor * len(cal)
    lam0 = select_threshold(Sp[cal], Lp[cal] > 0, Z(len(cal)), a.alpha, delta)
    for w in range(W):
        nt = int(round(w / (W - 1) * N)); i = rng.choice(stream, N - nt); j = rng.choice(len(tgt), nt)
        s_win, l_win = np.r_[Sp[i], St[j]], np.r_[Lp[i], Lt[j]]
        r_cal, r_live = domain_ratios(Pq[cal], np.vstack([Pq[i], Tq[j]]))
        lam_w = select_threshold(Sp[cal], Lp[cal] > 0, Z(len(cal)), a.alpha, delta, weights=r_cal)
        ess = effective_sample_size(r_cal)
        lams = [lam0, lam_w, drift_fallback(ess, floor, lam_w, np.inf)]
        pooled = []
        for e in a.audits:
            aud = rng.random(N) < e                                  # audited live queries (true labels for both models)
            wc, wa = pooled_weights(r_cal, r_live[aud])
            s_all, l_all = np.r_[Sp[cal], s_win[aud]], np.r_[Lp[cal], l_win[aud]]
            wt = np.r_[wc, wa]
            lam_p = select_threshold(s_all, l_all > 0, Z(len(l_all)), a.alpha, delta, weights=wt)
            lams.append(lam_p); pooled.append((lam_p, effective_sample_size(wt)))
        lams += [drift_fallback(es, floor, lp, np.inf) for lp, es in pooled]
        for m, lam in enumerate(lams):
            viol[m, w] += risk(s_win, l_win, lam) > a.alpha; share[m, w] += (s_win < lam).mean()
print(f"{a.source} -> {a.target} gradual drift | alpha={a.alpha} delta={delta} | window={N} live queries | ESS floor {a.ess_floor:.0%} of calibration")
print(f"{'target share':24s}" + " ".join(f"{w/(W-1):5.2f}" for w in range(W)))
for m, n in enumerate(names):
    print(f"{n:24s}" + " ".join(f"{v/a.reps:5.2f}" for v in viol[m]) + f"  | mean large share {np.mean(share[m]/a.reps):.2f}")
