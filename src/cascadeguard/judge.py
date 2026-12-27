"""LLM-judge relaxation of exact-match labels (robustness check, no human labels).

Only answers that exact match marked wrong are judged: "is this answer equivalent to any gold answer?".
Judged in batches of 10 per request to stay inside Groq's free daily cap. Resumable cache:
data/cache/judge/<dataset>.jsonl, one {"key": "<qid>|<answer>", "ok": bool} per line.
  python -m cascadeguard.judge --dataset triviaqa
"""
import argparse
import json
import os
import re
from pathlib import Path

import yaml
from openai import OpenAI

from . import data
from .cluster import cluster, majority_answer
from .label import correct

BATCH = 10


def key(qid: str, answer: str) -> str:
    return f"{qid}|{answer}"


def load(dataset: str) -> dict[str, bool]:
    p = Path("data/cache/judge") / f"{dataset}.jsonl"
    return {r["key"]: r["ok"] for r in map(json.loads, p.open())} if p.exists() else {}


def candidates(dataset: str) -> list[tuple[str, str, list[str], str]]:
    """(qid, question, gold, answer) for every small-majority and large answer that exact match called wrong."""
    qs = {q.id: q for q in data.load(dataset)}
    out, seen = [], set()
    for tier in ("small", "large"):
        for r in map(json.loads, (Path("data/cache") / tier / f"{dataset}.jsonl").open()):
            q = qs[r["query_id"]]
            a = majority_answer(r["samples"], cluster(r["samples"], dataset)) if tier == "small" else r["samples"][0]
            if a and not correct(a, q.gold, dataset) and key(q.id, a) not in seen:
                seen.add(key(q.id, a)); out.append((q.id, q.question, q.gold[:8], a))
    return out


def judge_batch(client, cfg: dict, items) -> list[bool]:
    lines = "\n".join(f"{i+1}. Question: {q}\n   Gold answers: {' | '.join(g)}\n   Candidate: {a}" for i, (_, q, g, a) in enumerate(items))
    prompt = ("For each numbered item, decide if the candidate answer means the same thing as one of the gold answers "
              "(allow spelling, abbreviations, a more or less precise but still correct form of the same entity). "
              "A different entity or wrong value is NOT equivalent.\n\n" + lines +
              f"\n\nReply with exactly {len(items)} lines in the form `<number>: yes` or `<number>: no`, nothing else.")
    r = client.chat.completions.create(model=cfg["name"], messages=[{"role": "user", "content": prompt}], temperature=0,
                                       max_tokens=1500, reasoning_effort="low")
    got = {int(n): v.lower() == "yes" for n, v in re.findall(r"(\d+)\s*:\s*(yes|no)", r.choices[0].message.content or "", re.I)}
    return [got.get(i + 1) for i in range(len(items))]       # None = unparsed, retried next run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/models.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))["large"]
    client = OpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["api_key_env"]])
    done = load(a.dataset)
    todo = [c for c in candidates(a.dataset) if key(c[0], c[3]) not in done]
    print(f"{len(todo)} answers to judge")
    out = Path("data/cache/judge") / f"{a.dataset}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for i in range(0, len(todo), BATCH):
            items = todo[i:i + BATCH]
            for it, ok in zip(items, judge_batch(client, cfg, items)):
                if ok is not None:
                    f.write(json.dumps({"key": key(it[0], it[3]), "ok": ok}) + "\n")
            f.flush()
