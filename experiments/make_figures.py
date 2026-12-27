"""Figures for the report and slides, parsed from outputs/results/*.txt (run the experiments first).
  PYTHONPATH=src .venv/bin/python experiments/make_figures.py
"""
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = Path("outputs/results"), Path("outputs/figures")
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def table(path):
    """'name   0.10 0.20 ...  | mean large share 0.5' rows -> {name: (values, large share)}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^(\S.*?)\s{2,}(?:viol\s+)?((?:\d\.\d\d\s+){9}\d\.\d\d)\s*\|\s*mean large share ([\d.]+)", line)
        if m:
            out[m.group(1).strip()] = ([float(x) for x in m.group(2).split()], float(m.group(3)))
    return out


# 1. gradual drift: violation rate per window
T = table(R / "08_audit_triviaqa_gsm8k.txt")
x = np.linspace(0, 1, 10)
fig, ax = plt.subplots(figsize=(7, 4))
for name, c, ls in [("static", "#c0392b", "-"), ("weighted", "#e67e22", "-"), ("weighted+fallback", "#2980b9", "-"), ("pooled 10%", "#27ae60", "-"), ("pooled 10%+fallback", "#16a085", "--")]:
    v, s = T[name]
    ax.plot(x, v, color=c, ls=ls, marker="o", ms=4, label=f"{name} (large share {s:.2f})")
ax.axhline(0.1, color="k", lw=0.8, ls=":"); ax.text(0.01, 0.115, "target delta = 0.1", fontsize=9)
ax.set_xlabel("share of live traffic from the new domain (GSM8K)"); ax.set_ylabel("violation rate (excess error > alpha)")
ax.set_title("TriviaQA -> GSM8K gradual drift, alpha = 0.2"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(F / "drift.png", dpi=200)

# 2. why certify: violation rate of certified vs empirical vs hand-set threshold at alpha = 0.05
names, rows = ["triviaqa", "nq_open", "gsm8k", "medqa"], {"certified (LTT)": [], "empirical threshold": [], "hand-set": []}
for d in names:
    block = (R / f"09_baselines_{d}.txt").read_text().split("alpha=0.05")[1].split("alpha=0.1")[0]
    for k in rows:
        rows[k].append(float(re.search(rf"{re.escape(k)}.*?violations\s+([\d.]+)", block).group(1)))
fig, ax = plt.subplots(figsize=(7, 4)); w = 0.27
for i, (k, c) in enumerate(zip(rows, ["#27ae60", "#e67e22", "#c0392b"])):
    ax.bar(np.arange(4) + (i - 1) * w, rows[k], w, label=k, color=c)
ax.axhline(0.1, color="k", lw=0.8, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels(["TriviaQA", "NQ-Open", "GSM8K", "MedQA"])
ax.set_ylabel("violation rate over 500 resplits"); ax.set_title("Same alpha = 0.05: only the certified threshold keeps its promise"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(F / "baselines.png", dpi=200)
print("wrote", *sorted(p.name for p in F.glob("*.png")))
