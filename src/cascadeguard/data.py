"""Dataset loaders. Every query becomes Query(id, dataset, question, gold, split).

Splits (train 40% / calib 30% / test 30%) come from a hash of the id, so they are identical on
every machine and do not change when `n` changes. The score model sees only `train`; λ is
chosen on `calib`; `test` is for reporting.
"""
import hashlib
import re
from dataclasses import dataclass


@dataclass
class Query:
    id: str
    dataset: str        # triviaqa | nq_open | gsm8k | mmlu | medqa
    question: str
    gold: list[str]     # acceptable gold answers
    split: str          # train | calib | test


def _split(qid: str, seed: int = 0) -> str:
    h = int(hashlib.md5(f"{seed}:{qid}".encode()).hexdigest(), 16) % 100
    return "train" if h < 40 else "calib" if h < 70 else "test"


def load(dataset: str, n: int | None = None) -> list[Query]:
    from datasets import load_dataset  # lazy: keeps the package importable without the gen extra
    if dataset == "triviaqa":
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        rows = ((r["question"], r["answer"]["aliases"]) for r in ds)
    elif dataset == "nq_open":
        ds = load_dataset("google-research-datasets/nq_open", split="validation")
        rows = ((r["question"], r["answer"]) for r in ds)
    elif dataset == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = ((r["question"], [re.sub(r"[,\s]", "", r["answer"].split("####")[-1])]) for r in ds)
    elif dataset in ("mmlu", "medqa"):   # multiple choice: the question carries its options, gold is the letter
        import random
        if dataset == "mmlu":
            ds = load_dataset("cais/mmlu", "all", split="test")
            rows = [(r["question"], r["choices"], "ABCD"[r["answer"]]) for r in ds]
        else:
            ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
            rows = [(r["question"], list(r["options"].values()), r["answer_idx"]) for r in ds]
        random.Random(0).shuffle(rows)   # MMLU is sorted by subject; a fixed shuffle makes the first n a fair sample
        n = 1000 if n is None else min(n, 1000)   # ponytail: capped so embeddings and caches stay small
        rows = ((q + "\n" + "\n".join(f"{'ABCD'[j]}. {c}" for j, c in enumerate(ch)), [g]) for q, ch, g in rows)
    else:
        raise ValueError(dataset)
    out = []
    for i, (q, gold) in enumerate(rows):
        if n is not None and i >= n:
            break
        qid = f"{dataset}-{i}"
        out.append(Query(qid, dataset, q, list(gold), _split(qid)))
    return out
