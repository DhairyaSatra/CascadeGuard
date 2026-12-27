"""Real covariate shift: calibrate on a labeled source dataset, deploy on another using only its unlabeled questions.
  PYTHONPATH=src .venv/bin/python experiments/03_shift.py --source triviaqa --target nq_open
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from cascadeguard import data
from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.score import fit_score_model, table
from cascadeguard.shift import drift_fallback, effective_sample_size, embed_rows, importance_weights

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="triviaqa")
ap.add_argument("--target", default="nq_open")
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--ess_floor", type=float, default=30)
ap.add_argument("--embed", choices=["tfidf", "bge"], default="tfidf")
ap.add_argument("--folds", type=int, default=0)
ap.add_argument("--small_target", default=None, help="small-tier cache dir for the target dataset (default: --small)")
ap.add_argument("--small", default="small", help="small-tier cache dir")
ap.add_argument("--logprobs", action="store_true", help="add token-logprob features (cache needs --logprobs)")
ap.add_argument("--no_shape", action="store_true", help="with --logprobs: drop the question/answer-shape features (agreement + logprobs only; less robust under shift)")
a = ap.parse_args()
delta, rng = 0.1, np.random.default_rng(0)

src, tgt = table(a.source, small=a.small, logprobs=a.logprobs, shape=not a.no_shape), table(a.target, small=a.small_target or a.small, logprobs=a.logprobs, shape=not a.no_shape)
model = fit_score_model(src)                                       # score model sees source train split only
cal = [r for r in src if r["split"] != "train"]
qtext = lambda ds, rows: [q.question for q in (lambda m: [m[r["id"]] for r in rows])({q.id: q for q in data.load(ds)})]
Xc = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit(qtext(a.source, cal) + qtext(a.target, tgt))
Cq, Tq = (Xc.transform(qtext(a.source, cal)), Xc.transform(qtext(a.target, tgt))) if a.embed == "tfidf" else (embed_rows(a.source, cal), embed_rows(a.target, tgt))
col = lambda rows: (np.array([1 - r["small_ok"] for r in rows], float), np.array([1 - r["large_ok"] for r in rows], float))
sc, (esc, elc), st, (est, elt) = model.predict_proba([r["x"] for r in cal])[:, 1], col(cal), model.predict_proba([r["x"] for r in tgt])[:, 1], col(tgt)
print(f"{a.source} -> {a.target} | alpha={a.alpha} delta={delta} | source cal n={len(cal)}, target n={len(tgt)}")
print(f"always-small excess risk: source {risk(sc, esc, elc, 0):+.3f}, target {risk(st, est, elt, 0):+.3f}")

ncal = 300 if len(cal) >= 400 else int(0.7 * len(cal))   # small pools (MMLU: 298) get resampled subsets, not permutations
res = {k: dict(viol=0, share=[], ess=[]) for k in ("static", "weighted", "weighted+fallback")}
for _ in range(a.reps):
    i = rng.choice(len(cal), ncal, replace=False)                   # a fresh labeled source calibration sample
    j = rng.choice(len(tgt), 400, replace=False)                   # a fresh batch of unlabeled live queries
    w = importance_weights(Cq[i], Tq[j], folds=a.folds)
    ess = effective_sample_size(w)
    lam = {"static": select_threshold(sc[i], esc[i], elc[i], a.alpha, delta),
           "weighted": select_threshold(sc[i], esc[i], elc[i], a.alpha, delta, weights=w)}
    lam["weighted+fallback"] = drift_fallback(ess, a.ess_floor, lam["weighted"], np.inf)   # escalate everything if weights degenerate
    for k, l in lam.items():
        res[k]["viol"] += risk(st, est, elt, l) > a.alpha          # true risk on the full target set
        res[k]["share"].append(float((st < l).mean())); res[k]["ess"].append(ess)
for k, v in res.items():
    print(f"{k:18s} violations {v['viol']/a.reps:.3f} | mean large-call share {np.mean(v['share']):.2f}")
print(f"mean effective sample size of weights: {np.mean(res['static']['ess']):.1f} of {ncal}")
