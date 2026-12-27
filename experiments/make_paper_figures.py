"""Vector figures sized for the AAAI two-column paper (outputs/figures/paper/*.pdf).
  PYTHONPATH=src .venv/bin/python experiments/make_paper_figures.py
Reads the cached tables (pareto) and outputs/results/*.txt (drift, baselines); run the experiments first.
"""
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cascadeguard.calibrate import select_threshold
from cascadeguard.score import fit_score_model, table

R, F = Path("outputs/results"), Path("outputs/figures/paper")
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
RED, ORANGE, BLUE, GREEN, TEAL = "#c0392b", "#e67e22", "#2980b9", "#27ae60", "#16a085"

# 1. accuracy vs share of queries sent to the large model, with certified points
fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
for ax, (ds, small, title) in zip(axes, [("triviaqa", "small-14b", "TriviaQA, Qwen2.5-14B small model"), ("gsm8k", "small-cot", "GSM8K, Qwen2.5-7B with step-by-step prompt")]):
    rows = table(ds, small=small, logprobs=True)
    model = fit_score_model(rows)
    te, ca = [r for r in rows if r["split"] == "test"], [r for r in rows if r["split"] == "calib"]
    sc = lambda rs: model.predict_proba([r["x"] for r in rs])[:, 1]
    ok = lambda rs, k: np.array([r[k] for r in rs], float)
    St, Sc = sc(te), sc(ca)
    point = lambda lam: (float((St < lam).mean()), float(np.where(St >= lam, ok(te, "small_ok"), ok(te, "large_ok")).mean()))
    ax.plot(*zip(*sorted(point(l) for l in np.unique(St))), color="#555", lw=1, label="score threshold sweep")
    for alpha, c in [(0.02, BLUE), (0.05, ORANGE), (0.1, GREEN)]:
        x, y = point(select_threshold(Sc, 1 - ok(ca, "small_ok"), 1 - ok(ca, "large_ok"), alpha, 0.1))
        ax.scatter([x], [y], marker="*", s=90, color=c, zorder=3, label=f"certified, $\\alpha$={alpha}")
    ax.scatter([0, 1], [ok(te, "small_ok").mean(), ok(te, "large_ok").mean()], c="k", s=14, zorder=3, label="always small / always large")
    ax.set_title(title, fontsize=8.5); ax.set_xlabel("share of queries sent to the large model"); ax.set_ylabel("accuracy")
axes[1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(F / "pareto.pdf")

# 2. gradual drift (TriviaQA -> GSM8K), violation rate per window
T = {}
for line in (R / "08_audit_triviaqa_gsm8k.txt").read_text().splitlines():
    m = re.match(r"^(\S.*?)\s{2,}((?:\d\.\d\d\s+){9}\d\.\d\d)\s*\|\s*mean large share ([\d.]+)", line)
    if m:
        T[m.group(1).strip()] = ([float(v) for v in m.group(2).split()], float(m.group(3)))
fig, ax = plt.subplots(figsize=(7, 2.3))
for name, label, c, ls in [("static", "static", RED, "-"), ("weighted", "reweighted", ORANGE, "-"), ("weighted+fallback", "reweighted + ESS fallback", BLUE, "-"),
                           ("pooled 10%", "pooled 10% audit", GREEN, "-"), ("pooled 10%+fallback", "pooled 10% audit + fallback", TEAL, "--")]:
    v, s = T[name]
    ax.plot(np.linspace(0, 1, 10), v, color=c, ls=ls, marker="o", ms=3, lw=1.3, label=f"{label} (large calls {s:.2f})")
ax.axhline(0.1, color="k", lw=0.7, ls=":"); ax.text(1.0, 0.13, "$\\delta$ = 0.1", fontsize=7, ha="right")
ax.set_xlabel("share of live traffic from the new domain (GSM8K)"); ax.set_ylabel("violation rate")
ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(F / "drift.pdf")

# 3. violation rate of three ways to pick the threshold, alpha = 0.05
names, labels = ["triviaqa", "nq_open", "gsm8k", "medqa", "mmlu"], ["TriviaQA", "NQ-Open", "GSM8K", "MedQA", "MMLU"]
rows = {"certified (LTT)": [], "empirical threshold": [], "hand-set": []}
for d in names:
    block = (R / f"09_baselines_{d}.txt").read_text().split("alpha=0.05")[1].split("alpha=0.1")[0]
    for k in rows:
        rows[k].append(float(re.search(rf"{re.escape(k)}.*?violations\s+([\d.]+)", block).group(1)))
fig, ax = plt.subplots(figsize=(3.3, 2.1)); w = 0.27
for i, (k, c) in enumerate(zip(rows, [GREEN, ORANGE, RED])):
    ax.bar(np.arange(len(names)) + (i - 1) * w, rows[k], w, label=k, color=c)
ax.axhline(0.1, color="k", lw=0.7, ls=":"); ax.set_xticks(range(len(names))); ax.set_xticklabels(["Trivia-\nQA", "NQ-\nOpen", "GSM8K", "MedQA", "MMLU"], fontsize=6.5)
ax.set_ylabel("violation rate (500 resplits)"); ax.set_ylim(0, 1.15); ax.legend(fontsize=6.5, loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
fig.tight_layout(); fig.savefig(F / "baselines.pdf")

# 4. large-model share across setups (certified, test split)
setups = ["TriviaQA\n7B", "TriviaQA\n14B", "NQ-Open\n14B", "GSM8K\n7B", "GSM8K\n7B+CoT", "MedQA\n14B"]
a05, a10 = [0.72, 0.51, 0.78, 0.95, 0.30, 0.91], [0.51, 0.25, 0.51, 0.86, 0.02, 0.68]
fig, ax = plt.subplots(figsize=(3.3, 2.2)); w = 0.4; x = np.arange(len(setups))
for off, vals, c, lab in [(-w / 2, a05, BLUE, "$\\alpha$ = 0.05"), (w / 2, a10, GREEN, "$\\alpha$ = 0.10")]:
    b = ax.bar(x + off, [100 * v for v in vals], w, color=c, label=lab)
    ax.bar_label(b, labels=[f"{100 * v:.0f}" for v in vals], fontsize=5.5, padding=0.5)
ax.set_xticks(x); ax.set_xticklabels(setups, fontsize=6.3); ax.set_ylim(0, 115); ax.set_ylabel("% of queries sent to large model", fontsize=7)
ax.legend(fontsize=6.5, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(F / "savings.pdf")
print("wrote", *sorted(p.name for p in F.glob("*.pdf")))
