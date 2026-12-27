"""The runtime cascade: answer with the small model if s(x) >= lam, else escalate."""


def route(score: float, lam: float) -> str:
    """Return 'small' or 'large'."""
    return "small" if score >= lam else "large"


def export(dataset: str, alpha: float, delta: float = 0.1, path: str = "outputs/cascade.pkl", small: str = "small-lp") -> dict:
    """Fit the score model (agreement, shape and logprob features) on train, certify lam on the calibration split, save both for the demo/runtime."""
    import pickle
    from pathlib import Path
    import numpy as np
    from .calibrate import select_threshold
    from .score import fit_score_model, table
    rows = table(dataset, small=small, logprobs=True)   # default score: agreement + shape + token logprobs
    model = fit_score_model(rows)
    cal = [r for r in rows if r["split"] == "calib"]
    s = model.predict_proba([r["x"] for r in cal])[:, 1]
    lam = select_threshold(s, 1 - np.array([r["small_ok"] for r in cal], float), 1 - np.array([r["large_ok"] for r in cal], float), alpha, delta)
    art = dict(model=model, lam=lam, alpha=alpha, delta=delta, dataset=dataset)
    Path(path).parent.mkdir(exist_ok=True); pickle.dump(art, open(path, "wb"))
    return art


def answer(question: str, ask_small, ask_large, score_fn, lam: float, dataset: str = "triviaqa") -> dict:
    """Run the cascade. ask_small(q) -> list of samples; ask_large(q) -> str; score_fn(q, samples) -> s(x)."""
    from .cluster import cluster, majority_answer
    samples = ask_small(question)
    cl = cluster(samples, dataset)
    s = score_fn(question, samples, cl)
    tier = route(s, lam)
    return dict(tier=tier, score=s, answer=majority_answer(samples, cl) if tier == "small" else ask_large(question))
