"""Confidence score s(x) for 'the small model's majority answer is correct'.

Features come from the clustering of the 5 samples; the model is fit on the train split only
(calibration data must stay unseen). Also builds the per-query table the calibration step uses.
  python -m cascadeguard.score --dataset triviaqa --n 200
"""
import argparse
import json
import math
from pathlib import Path

from . import data
from .cluster import cluster, majority_answer
from .label import correct


def features(clusters: list[list[int]], n: int, question: str = "", samples: list[str] | None = None,
             logprobs: list[float] | None = None) -> list[float]:
    p = [len(c) / n for c in clusters]
    f = [p[0], -sum(x * math.log(x) for x in p), len(clusters)]      # top share, entropy, #clusters
    if samples is None:
        return f
    m = samples[clusters[0][0]]                                      # majority answer's text
    f += [len(question.split()), len(m.split()), sum(len(x.split()) for x in samples) / n,
          float(any(c.isdigit() for c in m)), float(m[:1].isupper())]   # question/answer shape
    if logprobs is None:
        return f
    top = [logprobs[i] for i in clusters[0]]                         # mean token logprob per sample
    return f + [sum(top) / len(top), sum(logprobs) / n, min(logprobs)]   # majority mean, all mean, worst


def table(dataset: str, n: int | None = None, small: str = "small", large: str = "large", k: int | None = None,
          judge: bool = False, logprobs: bool = False, nli: bool = False, shape: bool = True) -> list[dict]:
    """One row per query that has both tiers cached: features, split, small/large correctness.
    logprobs=True adds token-logprob features; needs a cache generated with --logprobs (small-lp).
    shape=False drops the 5 question/answer-shape features (use with logprobs: agreement + logprobs is the default score).
    nli=True clusters by bidirectional entailment (nli.py) instead of exact match."""
    qs = {q.id: q for q in data.load(dataset, n)}
    read = lambda t: {r["query_id"]: r for r in map(json.loads, (Path("data/cache") / t / f"{dataset}.jsonl").open())}
    S, L = read(small), read(large)
    from .judge import key, load
    J = load(dataset) if judge else {}                          # judge-relaxed labels: exact match OR the LLM judge said equivalent
    ok = lambda a, q: correct(a, q.gold, dataset) or J.get(key(q.id, a), False)
    if nli:
        from .nli import Cache, rep_pairs, semantic_cluster
        nc = Cache(dataset)
        nc.fill([p for qid, s in S.items() if qid in L for p in rep_pairs(qs[qid].question, s["samples"][:k], dataset)])
        clus = lambda q, smp: semantic_cluster(q.question, smp, dataset, nc)
    else:
        clus = lambda q, smp: cluster(smp, dataset)
    rows = []
    for qid, s in S.items():
        if qid not in L:
            continue
        smp = s["samples"][:k]                                   # k: use only the first k samples (ablation)
        q = qs[qid]
        cl = clus(q, smp)
        lp = s["logprobs"][:k] if logprobs else None
        if lp is not None and any(v is None for v in lp):
            raise ValueError(f"{small}/{dataset}.jsonl has no logprobs for {qid}; generate with --logprobs")
        x = features(cl, len(smp), q.question, smp, lp)
        if not shape:
            x = x[:3] + x[8:] if lp is not None else x[:3]       # agreement (+ logprobs only)
        rows.append(dict(id=qid, split=q.split, x=x,
                         small_ok=ok(majority_answer(smp, cl), q),
                         large_ok=ok(L[qid]["samples"][0], q)))
    return rows


def fit_score_model(rows: list[dict]):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = [r for r in rows if r["split"] == "train"]
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit([r["x"] for r in tr], [r["small_ok"] for r in tr])


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    rows = table(a.dataset, a.n)
    model = fit_score_model(rows)
    held = [r for r in rows if r["split"] != "train"]
    y = [r["small_ok"] for r in held]
    acc = lambda k, rs: sum(r[k] for r in rs) / len(rs)
    print(f"{len(rows)} queries ({len(held)} held out) | small majority acc {acc('small_ok', rows):.3f} | large acc {acc('large_ok', rows):.3f}")
    print(f"AUROC (fitted score)  {roc_auc_score(y, model.predict_proba([r['x'] for r in held])[:, 1]):.3f}")
    print(f"AUROC (top-share only) {roc_auc_score(y, [r['x'][0] for r in held]):.3f}")
