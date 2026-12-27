#!/bin/bash
# MMLU->MedQA with the 14B small tier, and TriviaQA -> GSM8K(chain-of-thought small tier). Usage (repo root): bash experiments/run_shift_extra.sh
cd "$(dirname "$0")/.."; export PYTHONPATH=src TOKENIZERS_PARALLELISM=false; O=outputs/results; py=.venv/bin/python
f() { grep -v -i -E "warn|ignoring|Loading weights|Redirects"; }
chain_a() {  # MMLU -> MedQA, 14B
  for al in 0.05 0.1; do
    $py experiments/03_shift.py --source mmlu --target medqa --alpha $al --embed bge --folds 5 --small small-14b --logprobs 2>&1 | f > $O/03_shift_mmlu_medqa_14b_a$al.txt
    $py experiments/08_audit_pooled.py --source mmlu --target medqa --alpha $al --small small-14b --logprobs 2>&1 | f > $O/08_audit_mmlu_medqa_14b_a$al.txt
  done
  $py experiments/01_validity.py --dataset medqa --small small-14b --logprobs 2>&1 | f > $O/01_validity_medqa_14b.txt
  $py experiments/02_pareto.py --dataset medqa --small small-14b --logprobs 2>&1 | f > $O/02_pareto_medqa_14b.txt
  echo CHAIN_A_DONE
}
chain_b() {  # TriviaQA (7B logprob cache) -> GSM8K (CoT cache)
  S="--source triviaqa --target gsm8k --small small-lp --small_target small-cot --logprobs"
  for al in 0.05 0.1 0.2; do
    $py experiments/03_shift.py $S --alpha $al --embed bge --folds 5 2>&1 | f > $O/03_shift_triviaqa_gsm8k_cot_a$al.txt
  done
  for al in 0.05 0.1; do
    $py experiments/03b_drift.py $S --alpha $al --ess_floor 220 2>&1 | f > $O/03b_drift_triviaqa_gsm8k_cot_a$al.txt
    $py experiments/08_audit_pooled.py $S --alpha $al 2>&1 | f > $O/08_audit_triviaqa_gsm8k_cot_a$al.txt
  done
  echo CHAIN_B_DONE
}
chain_a & chain_b & wait
echo ALL_DONE
