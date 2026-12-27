"""Week 1: sample answers from a model tier once and cache them (data/cache/<tier>/<dataset>.jsonl).

Every later experiment reads this cache; nothing re-calls a model. Re-running resumes: ids already
in the cache are skipped. Both tiers go through any OpenAI-compatible API (Together, Groq, vLLM).

  ollama serve & ollama pull qwen2.5:7b-instruct          # small tier, free, local
  export GROQ_API_KEY=...                                  # large tier, free key from console.groq.com
  python -m cascadeguard.generate --tier small --dataset triviaqa --n 200
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from . import data

PROMPT = {
    "gsm8k": "Solve the problem. Reply with only the final number.\n\nQuestion: {q}\nAnswer:",
    "mmlu": "Answer the multiple-choice question. Reply with only the letter of the correct option.\n\nQuestion: {q}\nAnswer:",
    "gsm8k_cot": "Solve the problem step by step, briefly. End with 'The answer is N' where N is the final number.\n\nQuestion: {q}\nSolution:",
    "default": "Answer the question with a short answer only (a few words). No explanation.\n\nQuestion: {q}\nAnswer:",
}


def ask(client, cfg: dict, query) -> dict:
    """n samples for one query. Some providers ignore n>1, so loop until we have enough."""
    prompt = PROMPT.get("gsm8k_cot" if cfg.get("cot") else "mmlu" if query.dataset == "medqa" else query.dataset, PROMPT["default"]).format(q=query.question)
    samples, logprobs = [], []
    while len(samples) < cfg["n_samples"]:
        extra = {"logprobs": True} if cfg.get("logprobs") else {}   # ponytail: off by default, not every server supports it
        if "reasoning_effort" in cfg:                                # reasoning models (gpt-oss): keep thinking short
            extra["reasoning_effort"] = cfg["reasoning_effort"]
        r = client.chat.completions.create(
            model=cfg["name"], messages=[{"role": "user", "content": prompt}],
            n=cfg["n_samples"] - len(samples), temperature=cfg["temperature"], max_tokens=400 if cfg.get("cot") else cfg.get("max_tokens", 64), **extra)
        for c in r.choices:
            samples.append((c.message.content or '').strip())
            toks = (c.logprobs.content or []) if c.logprobs else []
            logprobs.append(sum(t.logprob for t in toks) / len(toks) if toks else None)
    return {"query_id": query.id, "samples": samples, "logprobs": logprobs}


def ask_patient(client, cfg: dict, query) -> dict:
    """ask() that waits out Groq's per-minute limit; a per-day limit still raises (rerun tomorrow, the cache resumes)."""
    import time
    from openai import RateLimitError
    for _ in range(20):
        try:
            return ask(client, cfg, query)
        except RateLimitError as e:
            if "per day" in str(e):
                raise
            time.sleep(20)
    return ask(client, cfg, query)


def run(client, cfg: dict, queries: list, path: Path, workers: int = 16) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["query_id"] for l in path.open()} if path.exists() else set()
    todo = [q for q in queries if q.id not in done]
    lock = threading.Lock()
    with path.open("a") as f, ThreadPoolExecutor(workers) as pool:
        for rec in pool.map(lambda q: ask_patient(client, cfg, q), todo):
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["small", "large"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--config", default="configs/models.yaml")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the tier's model name")
    ap.add_argument("--tag", default=None, help="cache dir name instead of the tier (to compare models side by side)")
    ap.add_argument("--logprobs", action="store_true", help="also store mean token logprob per sample")
    ap.add_argument("--cot", action="store_true", help="chain-of-thought prompt (GSM8K small tier)")
    a = ap.parse_args()
    from openai import OpenAI
    cfg = yaml.safe_load(open(a.config))[a.tier]
    cfg["logprobs"], cfg["cot"] = a.logprobs, a.cot
    cfg["name"] = a.model or cfg["name"]
    client = OpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["api_key_env"]] if "api_key_env" in cfg else "local", max_retries=5)
    qs = data.load(a.dataset, a.n)
    print(f"generated {run(client, cfg, qs, Path('data/cache') / (a.tag or a.tier) / f'{a.dataset}.jsonl', a.workers or cfg.get('workers', 4))} new / {len(qs)} queries")
