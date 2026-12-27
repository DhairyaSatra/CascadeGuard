"""Semantic clustering: merge exact-match clusters whose answers entail each other.

Two answers are the same if an NLI model says each entails the other, given the question
("Q: ... A: x" vs "Q: ... A: y", as in semantic entropy). Starts from the exact-match clusters, so only
cluster representatives are compared. Decisions are cached in data/cache/nli/<dataset>.json; GSM8K
keeps exact (last-number) clustering, which is already the right notion of "same answer".
  python -m cascadeguard.nli --dataset triviaqa --small small-lp     # fill the cache
"""
import argparse
import json
from pathlib import Path

from .cluster import cluster

MODEL = "cross-encoder/nli-deberta-v3-base"   # trained on SNLI+MNLI; labels: contradiction, entailment, neutral
_pipe = None


def _model():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL)
        m = AutoModelForSequenceClassification.from_pretrained(MODEL).to(dev).eval()
        ent = next(i for i, lab in m.config.id2label.items() if lab.lower() == "entailment")
        _pipe = (tok, m, dev, ent)
    return _pipe


def entails(pairs: list[tuple[str, str]], batch: int = 64) -> list[bool]:
    """premise -> hypothesis entailment (argmax label) for each pair."""
    import torch
    tok, m, dev, ent = _model()
    out = []
    for i in range(0, len(pairs), batch):
        a, b = zip(*pairs[i:i + batch])
        x = tok(list(a), list(b), padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        with torch.no_grad():
            out += (m(**x).logits.argmax(-1) == ent).tolist()
    return out


def _key(question: str, a: str, b: str) -> str:
    return json.dumps([question, a, b])


class Cache:
    def __init__(self, dataset: str):
        self.path = Path("data/cache/nli") / f"{dataset}.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def fill(self, items: list[tuple[str, str, str]]):
        """items: (question, a, b); computes both directions for pairs not cached yet."""
        todo = [t for t in dict.fromkeys(items) if _key(*t) not in self.d]
        if not todo:
            return
        ctx = lambda q, a: f"Q: {q} A: {a}"
        fw = entails([(ctx(q, a), ctx(q, b)) for q, a, b in todo])
        bw = entails([(ctx(q, b), ctx(q, a)) for q, a, b in todo])
        for t, f, b in zip(todo, fw, bw):
            self.d[_key(*t)] = bool(f and b)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d))

    def same(self, question: str, a: str, b: str) -> bool:
        return self.d[_key(question, a, b)]


def rep_pairs(question: str, samples: list[str], dataset: str) -> list[tuple[str, str, str]]:
    cl = cluster(samples, dataset)
    reps = [samples[c[0]] for c in cl]
    return [(question, reps[i], reps[j]) for i in range(len(reps)) for j in range(i + 1, len(reps))]


def semantic_cluster(question: str, samples: list[str], dataset: str, cache: Cache) -> list[list[int]]:
    """Exact clusters merged by bidirectional entailment (union-find), largest first."""
    cl = cluster(samples, dataset)
    if dataset == "gsm8k" or len(cl) < 2:
        return cl
    parent = list(range(len(cl)))
    find = lambda i: i if parent[i] == i else find(parent[i])
    reps = [samples[c[0]] for c in cl]
    for i in range(len(cl)):
        for j in range(i + 1, len(cl)):
            if cache.same(question, reps[i], reps[j]):
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(cl):
        groups.setdefault(find(i), []).extend(c)
    return sorted(groups.values(), key=len, reverse=True)   # g[0] stays the largest exact cluster's text


if __name__ == "__main__":
    from . import data
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--small", default="small")
    a = ap.parse_args()
    qs = {q.id: q for q in data.load(a.dataset)}
    S = [json.loads(line) for line in (Path("data/cache") / a.small / f"{a.dataset}.jsonl").open()]
    items = [p for s in S for p in rep_pairs(qs[s["query_id"]].question, s["samples"], a.dataset)]
    c = Cache(a.dataset)
    c.fill(items)
    merged = sum(c.same(*t) for t in dict.fromkeys(items))
    print(f"{a.dataset}/{a.small}: {len(set(items))} representative pairs, {merged} judged same meaning")
