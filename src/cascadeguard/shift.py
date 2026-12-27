"""Distribution-shift handling from unlabeled live traffic (week 3).

Covariate shift: weight each calibration query by p_live(x)/p_calib(x), estimated by a domain classifier.
"""
import numpy as np


def importance_weights(calib_X, live_X, clip: float = 20.0, folds: int = 0):
    """Domain classifier (calib=0, live=1) -> density-ratio weights for the calibration rows.

    X is any feature matrix (dense or sparse). Weights are clipped to limit variance. folds>1 cross-fits:
    each calibration row is scored by a classifier that never saw it (in-sample scores overfit and flatten the weights).
    """
    from scipy.sparse import issparse, vstack
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    stack = vstack if issparse(calib_X) else np.vstack
    n1 = live_X.shape[0]

    def fit_predict(train_idx, test_idx):
        Xtr = stack([calib_X[train_idx], live_X])
        y = np.r_[np.zeros(len(train_idx)), np.ones(n1)]
        p = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, y).predict_proba(calib_X[test_idx])[:, 1]
        return p / (1 - p) * (len(train_idx) / n1)

    n0 = calib_X.shape[0]
    if folds > 1:
        w = np.zeros(n0)
        for tr, te in KFold(folds, shuffle=True, random_state=0).split(np.arange(n0)):
            w[te] = fit_predict(tr, te)
    else:
        w = fit_predict(np.arange(n0), np.arange(n0))   # ponytail: in-sample by default; folds=5 for cross-fitting
    return np.minimum(w, clip)


def embed_rows(dataset: str, rows: list[dict]):
    """Cached question embeddings for table() rows."""
    from . import data
    idx = {q.id: i for i, q in enumerate(data.load(dataset))}
    return embed(dataset)[[idx[r["id"]] for r in rows]]


def effective_sample_size(weights) -> float:
    """(sum w)^2 / sum w^2. Low values mean live traffic is too far from calibration."""
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def drift_fallback(ess: float, ess_floor: float, lam: float, lam_conservative: float) -> float:
    """Use the conservative threshold (escalate more) when the weights degenerate."""
    return lam if ess >= ess_floor else lam_conservative


def embed(dataset: str, model: str = "BAAI/bge-small-en-v1.5"):
    """Question embeddings in `data.load` order, cached to data/cache/emb/<dataset>.npy.

    ponytail: bge-small (130MB) instead of BGE-M3 (2.3GB); swap `model` if the domain classifier needs more.
    """
    from pathlib import Path
    from . import data
    p = Path("data/cache/emb") / f"{dataset}.npy"
    if p.exists():
        return np.load(p)
    from sentence_transformers import SentenceTransformer
    E = SentenceTransformer(model).encode([q.question for q in data.load(dataset)], normalize_embeddings=True, batch_size=64)
    p.parent.mkdir(parents=True, exist_ok=True); np.save(p, E)
    return E


def domain_ratios(calib_X, live_X, folds: int = 5, clip: float = 20.0):
    """Cross-fitted density ratios p_live/p_calib for BOTH the calibration rows and the live rows
    (the latter are needed to weight audited live queries). Returns (r_calib, r_live)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    X, y = np.vstack([calib_X, live_X]), np.r_[np.zeros(len(calib_X)), np.ones(len(live_X))]
    p = np.zeros(len(y))
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
        p[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    r = np.minimum(p / np.clip(1 - p, 1e-6, None) * (len(calib_X) / len(live_X)), clip)
    return r[: len(calib_X)], r[len(calib_X):]


def pooled_weights(r_cal, r_aud):
    """Balance-heuristic weights for calibration rows plus audited live rows pooled into one sample.
    Both groups are draws from the mixture q = (n p_calib + m p_live)/(n+m), so p_live/q = (n+m) r/(n + m r).
    Audited rows carry real live labels, so the test uses them directly instead of discarding them."""
    n, m = len(r_cal), len(r_aud)
    f = lambda r: (n + m) * np.asarray(r, float) / (n + m * np.asarray(r, float))
    return f(r_cal), f(r_aud)
