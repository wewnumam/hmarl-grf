#!/bin/bash
# Matched evaluation for the seed-7 cells that just finished (checkpoint-reward wave).
cd /root/hmarl-grf
export PYTHONPATH=/root/hmarl-grf OMP_NUM_THREADS=2
for t in ckpt3m_s7 flat_ckpt3m_s7; do
  python3 -u scripts/eval_compare.py --checkpoint checkpoints_$t/hmarl_model.pt \
    --episodes 30 --scenario 11_vs_11_easy_stochastic \
    --out eval_$t.json > eval_$t.log 2>&1
  echo "EVAL_$t DONE $?"
done
echo POST_WAVE2_DONE
