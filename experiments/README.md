# Experiments

One script per question. All of them read cached model outputs; none of them call a model.

| Script | Question |
|---|---|
| `01_validity.py` | Does the violation rate stay at or below δ over 500 resplits? |
| `02_pareto.py` | What does accuracy cost as large-model calls drop? |
| `03_shift.py`, `03a_synthetic_shift.py`, `03b_drift.py` | Does the guarantee survive real, synthetic and gradual shift? |
| `04_ablations.py`, `05_logprobs.py` | Which score features and how many samples matter? |
| `06_nli.py` | Does grouping by meaning beat exact match? |
| `07_three_tier.py` | Does a third model help? |
| `08_audit_pooled.py` | How much labeled live traffic is enough? |
| `09_baselines_cost.py` | How do hand-set thresholds compare, and what is the cost saved? |
