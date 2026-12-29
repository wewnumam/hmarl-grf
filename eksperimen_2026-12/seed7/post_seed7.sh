#!/bin/bash
# Post-hoc evaluation after the seed-7 wave 1 and the full-learned retrain.
cd /root/hmarl-grf
export PYTHONPATH=/root/hmarl-grf OMP_NUM_THREADS=2

# 1) full-learned architecture that current code can actually load
python3 -u scripts/full_metric_battery.py \
  --checkpoint checkpoints_full3m_repro/hmarl_full.pt \
  --episodes 30 --ref-episodes 8 --scenario 11_vs_11_easy_stochastic \
  --out eval_full_repro_battery.json > eval_full_repro_battery.log 2>&1
echo "FULL_REPRO_DONE $?"

# 2) seed-7 cells already trained (no checkpoint reward)
for t in gated3m_s7 flat3m_s7; do
  python3 -u scripts/eval_compare.py --checkpoint checkpoints_$t/hmarl_model.pt \
    --episodes 30 --scenario 11_vs_11_easy_stochastic \
    --out eval_$t.json > eval_$t.log 2>&1
  echo "EVAL_$t DONE $?"
done
echo POST_SEED7_DONE
