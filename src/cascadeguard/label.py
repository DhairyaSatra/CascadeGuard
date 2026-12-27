"""Correctness labels: normalized exact match against the gold answers and their aliases.

GSM8K compares the last number in the answer. No human labels; an LLM-judge relaxation is a later
robustness check. Labels are computed on the fly from the cache, nothing is stored.
  python -m cascadeguard.label --dataset triviaqa
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from . import data


MC = ("mmlu", "medqa")   # multiple choice: compare the option letter


def norm(s: str) -> str:
    """NFKD (folds odd unicode spaces/hyphens, drops accents), lowercase, no punctuation or articles."""
    s = unicodedata.normalize("NFKD", s).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def correct(pred: str, gold: list[str], dataset: str) -> bool:
    if dataset == "gsm8k":
        nums = re.findall(r"-?\d+(?:\.\d+)?", pred.replace(",", ""))
        return bool(nums) and float(nums[-1]) == float(gold[0])
    if dataset in MC:
        m = re.search(r"\b([ABCD])\b", pred.upper() if len(pred) < 4 else pred)
        return bool(m) and m.group(1) == gold[0]
    return norm(pred) in {norm(g) for g in gold}


def labels(tier: str, dataset: str, n: int | None = None) -> dict[str, list[bool]]:
    """query_id -> one correctness flag per cached sample."""
    gold = {q.id: q for q in data.load(dataset, n)}
    path = Path("data/cache") / tier / f"{dataset}.jsonl"
    out = {}
    for line in path.open():
        r = json.loads(line)
        q = gold[r["query_id"]]
        out[q.id] = [correct(s, q.gold, dataset) for s in r["samples"]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    for tier in sorted(p.name for p in Path("data/cache").iterdir()):
        try:
            L = labels(tier, a.dataset, a.n)
        except FileNotFoundError:
            continue
        flat = [x for v in L.values() for x in v]
        print(f"{tier}: {len(L)} queries, per-sample accuracy {sum(flat) / len(flat):.3f}")
