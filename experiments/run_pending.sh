#!/bin/bash
# Runs each experiment stage as soon as its cached data is complete (generation can take hours / a Groq quota day).
# Results land in outputs/results/. Usage (from repo root): bash experiments/run_pending.sh
cd "$(dirname "$0")/.."; export PYTHONPATH=src; O=outputs/results; mkdir -p $O
f() { grep -v -i -E "warn|ignoring"; }
lines() { wc -l < "$1" 2>/dev/null || echo 0; }
wait_for() { until [ "$(lines "$1")" -ge "$2" ]; do sleep 120; done; }
py=.venv/bin/python

# A. MMLU -> MedQA (needs gpt-oss answers for 500 MMLU queries; Groq token quota resets daily)
wait_for data/cache/large/mmlu.jsonl 500
$py experiments/01_validity.py --dataset mmlu --small small --logprobs 2>&1 | f > $O/01_validity_mmlu.txt
$py experiments/09_baselines_cost.py --dataset mmlu --small small --logprobs 2>&1 | f > $O/09_baselines_mmlu.txt
for al in 0.05 0.1; do
  $py experiments/03_shift.py --source mmlu --target medqa --alpha $al --embed bge --folds 5 --small small --logprobs 2>&1 | f > $O/03_shift_mmlu_medqa_a$al.txt
  $py experiments/08_audit_pooled.py --source mmlu --target medqa --alpha $al --small small --logprobs 2>&1 | f > $O/08_audit_mmlu_medqa_a$al.txt
done
echo STAGE_A_DONE

# B. GSM8K with chain of thought (small tier regenerated with a step-by-step prompt)
wait_for data/cache/small-cot/gsm8k.jsonl 600
for s in "01_validity" "02_pareto" "09_baselines_cost"; do
  $py experiments/$s.py --dataset gsm8k --small small-cot --logprobs 2>&1 | f > $O/${s}_gsm8k_cot.txt
done
echo STAGE_B_DONE

# C. Qwen2.5-14B small tier
for d in triviaqa nq_open; do
  wait_for data/cache/small-14b/$d.jsonl 1000
  for s in "01_validity" "02_pareto" "09_baselines_cost"; do
    $py experiments/$s.py --dataset $d --small small-14b --logprobs 2>&1 | f > $O/${s}_${d}_14b.txt
  done
done
echo STAGE_C_DONE
