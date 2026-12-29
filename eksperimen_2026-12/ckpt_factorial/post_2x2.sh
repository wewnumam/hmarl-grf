#!/bin/bash
cd /root/hmarl-grf
export PYTHONPATH=/root/hmarl-grf OMP_NUM_THREADS=4
for t in ckpt3m flat_ckpt3m; do
  python3 -u scripts/mechanism_battery.py --checkpoint checkpoints_$t/hmarl_model.pt \
    --episodes 3 --probe-every 25 --scenario 11_vs_11_easy_stochastic \
    --out eval_mech_$t.json > eval_mech_$t.log 2>&1
  python3 -u scripts/eval_compare.py --checkpoint checkpoints_$t/hmarl_model.pt \
    --episodes 30 --scenario 11_vs_11_easy_stochastic \
    --out eval_${t}.json > eval_${t}.log 2>&1
  echo "DONE $t $?"
done
echo POST_2X2_DONE
