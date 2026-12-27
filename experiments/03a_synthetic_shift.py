"""Synthetic covariate shift with known truth: does reweighting restore the guarantee?
  PYTHONPATH=src .venv/bin/python experiments/03a_synthetic_shift.py
"""
import numpy as np

from cascadeguard.calibrate import risk, select_threshold
from cascadeguard.shift import effective_sample_size, importance_weights

rng = np.random.default_rng(0)
sig = lambda z: 1 / (1 + np.exp(-z))


def draw(n, mu):
    x = rng.normal(mu, 1, n)
    s = sig(-x)                                    
    es = (rng.random(n) < 0.02 + 0.58 * ((x > -2.5) & (x < -1.5))).astype(float)  # a rare 'pocket' where the small model fails
    return x, s, es, np.zeros(n)                   # large model assumed correct


alpha, delta, n, R = 0.12, 0.1, 1000, 200
for mu_t in (0.0, -1.0, -2.0):                       # source N(0,1); target N(mu_t,1)
    xt, st, est, elt = draw(200_000, mu_t)
    out = {k: [0, 0] for k in ("static", "weighted(true w)", "weighted(est w)")}  # violations, accepted share sum
    for _ in range(R):
        x, s, es, el = draw(n, 0.0)
        live = rng.normal(mu_t, 1, (n, 1))
        ws = {"static": None, "weighted(true w)": np.exp(mu_t * x - mu_t ** 2 / 2),
              "weighted(est w)": importance_weights(x[:, None], live)}
        for k, w in ws.items():
            lam = select_threshold(s, es, el, alpha, delta, weights=w)
            out[k][0] += risk(st, est, elt, lam) > alpha
            out[k][1] += (st >= lam).mean()
    print(f"shift mu={mu_t}: " + " | ".join(f"{k}: viol {v/R:.2f} accept {a/R:.2f}" for k, (v, a) in out.items()))
