"""CascadeGuard demo. Cached mode works offline; live mode needs Ollama (small) and GROQ_API_KEY (large).
  PYTHONPATH=src .venv/bin/python demo/app.py
"""
import json
import os
import pickle
from pathlib import Path

import gradio as gr
import numpy as np
import yaml

from cascadeguard import data
from cascadeguard.cascade import export, route
from cascadeguard.cluster import cluster, majority_answer
from cascadeguard.label import correct
from cascadeguard.score import features

DS = "triviaqa"
TIER = "small-14b"                                    # Qwen2.5-14B small tier (headline model); "small-lp" = 7B
ART = export(DS, 0.1, small=TIER)
QS = data.load(DS)[:1000]
cache = lambda t: {r["query_id"]: r for r in map(json.loads, (Path("data/cache") / t / f"{DS}.jsonl").open())}
SMALL, LARGE = cache(TIER), cache("large")


def run(qid_text: str, alpha: float):
    art = export(DS, alpha, path="outputs/cascade.pkl", small=TIER)             # re-certify lam for the chosen alpha
    q = next(q for q in QS if q.id == qid_text.split(" | ")[0])
    smp = SMALL[q.id]["samples"]
    cl = cluster(smp, DS)
    x = features(cl, len(smp), q.question, smp, SMALL[q.id]["logprobs"])
    s = float(art["model"].predict_proba([x])[0, 1])
    tier = route(s, art["lam"])
    ans = majority_answer(smp, cl) if tier == "small" else LARGE[q.id]["samples"][0]
    lam = "inf (nothing certified: always escalate)" if art["lam"] == np.inf else f"{art['lam']:.3f}"
    return (f"**Small model's samples:** {smp}\n\n**Clusters (sizes):** {[len(c) for c in cl]}\n\n"
            f"**Score s(x):** {s:.3f}  |  **Certified threshold λ:** {lam}  (α={alpha}, δ=0.1)\n\n"
            f"### Answered by the **{tier}** model: {ans}\n\n"
            f"Gold: {q.gold[0]}  |  correct: {correct(ans, q.gold, DS)}  |  large model alone: {LARGE[q.id]['samples'][0]}")


choices = [f"{q.id} | {q.question[:90]}" for q in QS if q.id in SMALL and q.id in LARGE]

# ---- live mode: any question. Needs `ollama serve` (qwen2.5:14b-instruct) and GROQ_API_KEY in the environment.
from functools import lru_cache
from types import SimpleNamespace

from openai import OpenAI

from cascadeguard.generate import PROMPT, ask

CFG = yaml.safe_load(open("configs/models.yaml"))
CS, CL = {**CFG["small"], "name": "qwen2.5:14b-instruct", "logprobs": True}, CFG["large"]
CLIENT_S = OpenAI(base_url=CS["base_url"], api_key="local", max_retries=1)
CLIENT_L = OpenAI(base_url=CL["base_url"], api_key=os.environ.get("GROQ_API_KEY", "missing"), max_retries=2) if os.environ.get("GROQ_API_KEY") else None
lam_for = lru_cache(maxsize=None)(lambda alpha: export(DS, alpha, path="outputs/cascade.pkl", small=TIER))


def live(question: str, alpha: float):
    question = question.strip()
    if not question:
        return "Type a question first."
    alpha = round(float(alpha), 2)
    try:
        r = ask(CLIENT_S, CS, SimpleNamespace(id="live", question=question, dataset=DS))
    except Exception as e:
        return f"Could not reach the small model (is `ollama serve` running with qwen2.5:14b-instruct?): {e}"
    smp, lps = r["samples"], r["logprobs"]
    cl = cluster(smp, DS)
    art = lam_for(alpha)
    s = float(art["model"].predict_proba([features(cl, len(smp), question, smp, lps)])[0, 1])
    tier = route(s, art["lam"])
    lam = "inf (nothing certified: always escalate)" if art["lam"] == np.inf else f"{art['lam']:.3f}"
    out = (f"**Small model's 5 samples:** {smp}\n\n**Clusters (sizes):** {[len(c) for c in cl]}\n\n"
           f"**Score s(x):** {s:.3f}  |  **Certified threshold λ:** {lam}  (α={alpha}, δ=0.1)\n\n")
    if tier == "small":
        return out + f"### Answered by the **small** model: {majority_answer(smp, cl)}"
    if CLIENT_L is None:
        return out + "### Escalated to the **large** model, but GROQ_API_KEY is not set in this shell, so it cannot answer."
    try:
        big = ask(CLIENT_L, {**CL, "n_samples": 1}, SimpleNamespace(id="live", question=question, dataset=DS))["samples"][0]
    except Exception as e:
        return out + f"### Escalated to the **large** model, but the call failed: {e}"
    return out + f"### Answered by the **large** model: {big}"


NOTE = ("The certified threshold is calibrated on TriviaQA-style trivia questions. For other kinds of questions (math, medicine, opinions) the answer is shown "
        "but the statistical guarantee does not formally cover it. There is no gold answer for a typed question, so no right/wrong check.")
with gr.Blocks(title="CascadeGuard") as demo:
    gr.Markdown("# CascadeGuard: risk-controlled LLM cascade")
    with gr.Tab("Cached TriviaQA questions"):
        gr.Interface(run, [gr.Dropdown(choices, label="Cached TriviaQA question", value=choices[0]),
                           gr.Slider(0.02, 0.2, value=0.1, step=0.01, label="α: allowed excess error vs always-large")], gr.Markdown(), flagging_mode="never")
    with gr.Tab("Ask your own question (live)"):
        gr.Markdown(NOTE)
        gr.Interface(live, [gr.Textbox(label="Your question", placeholder="e.g. Which musical featured the song The Street Where You Live?"),
                            gr.Slider(0.02, 0.2, value=0.1, step=0.01, label="α: allowed excess error vs always-large")], gr.Markdown(), flagging_mode="never")
demo.launch()
