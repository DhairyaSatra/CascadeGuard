# CascadeGuard: LLM cascades with a statistical guarantee

A cheap small model answers when it is confident, and a large model handles the rest. CascadeGuard picks the confidence threshold with a statistical test, so the accuracy lost is bounded instead of guessed. It works on free-form answers and is tested under distribution shift.

A two-person course project for DATA 641: Natural Language Processing, University of Maryland, fall 2026.

**[Read the report (PDF)](docs/CascadeGuard_report.pdf)**

## Results

- **75% fewer large-model calls on TriviaQA, at a 1.2-point accuracy cost** (Qwen2.5-14B small model, α = 0.10).
- **The guarantee held in all 27 settings** we tested, over 500 random resplits each. Thresholds set by hand or by empirical risk broke their target in 24% to 100% of runs.
- **Under gradual drift, a 10% labeled audit kept violations at or below 15%.** A static threshold reached 100%.

![Accuracy against share of queries sent to the large model](docs/assets/pareto.png)

Certified operating points on the test split, as share of large-model calls / accuracy difference from always using the large model:

| Dataset | Small model | α = 0.05 | α = 0.10 |
|---|---|---|---|
| TriviaQA | 7B | 72% / +1.2 | 51% / -1.6 |
| TriviaQA | 14B | 51% / +1.9 | **25% / -1.2** |
| NQ-Open | 14B | 78% / +2.3 | 51% / +0.6 |
| GSM8K | 7B, chain of thought | 30% / +0.6 | 2% / -2.7 |
| MedQA | 14B | 91% / -2.0 | 68% / -8.1 |

On MedQA the small models are too weak, so the cascade correctly sends most questions to the large model and saves little.

## How it works

```
question -> small model (5 samples) -> group matching answers -> confidence score s(x)
                                                                       |
                                        s(x) >= λ: return the small model's answer
                                        s(x) <  λ: ask the large model
```

`λ` is chosen by **Learn-then-Test** on held-out calibration data. With probability at least 1 − δ, the extra error compared with always using the large model is at most α.

For shifted traffic, a domain classifier reweights the calibration data, a monitor falls back to escalating when the weights become unreliable, and an optional audit adds a small labeled slice of live traffic to the test.

The large model is `gpt-oss-120b`. The small models are Qwen2.5 7B and 14B running locally in Ollama.

![Violation rate as traffic drifts from TriviaQA to GSM8K](docs/assets/drift.png)

## Limits

- The guarantee under shift is supported by experiments, not proven. Reweighting alone reached 68% violations in the middle of the drift.
- It bounds the average extra error, not the error of any single answer.
- Test sets are small (150 to 320 questions per dataset), and labels come from exact match with an LLM-judge check, not from people.

The report covers these in more detail.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests need no models or data. The experiments and the demo read cached model outputs, which are too large to store here. They are available on request, or you can regenerate them with [Ollama](https://ollama.com) and a free Groq key in `GROQ_API_KEY`:

```bash
pip install -e ".[gen]"
python -m cascadeguard.generate --help
```

## Layout

| Path | Contents |
|---|---|
| `src/cascadeguard/calibrate.py` | Learn-then-Test threshold selection |
| `src/cascadeguard/cluster.py`, `nli.py`, `score.py` | Answer grouping and the confidence score |
| `src/cascadeguard/shift.py` | Domain classifier, importance weights, drift monitor |
| `src/cascadeguard/cascade.py`, `multitier.py` | Two-tier and three-tier routing |
| `experiments/` | One script per experiment in the report |
| `demo/app.py` | Gradio demo |
