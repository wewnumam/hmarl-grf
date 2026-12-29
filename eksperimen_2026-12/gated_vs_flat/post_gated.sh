#!/bin/bash
cd /root/hmarl-grf
export PYTHONPATH=/root/hmarl-grf OMP_NUM_THREADS=4
python3 -u scripts/mechanism_battery.py --checkpoint checkpoints_gated3m/hmarl_model.pt --episodes 3 --probe-every 25 --scenario 11_vs_11_easy_stochastic --out eval_mech_gated3m.json > eval_mech_gated3m.log 2>&1
python3 -u scripts/mechanism_battery.py --checkpoint checkpoints_flat3m_cfg/hmarl_model.pt --episodes 3 --probe-every 25 --scenario 11_vs_11_easy_stochastic --out eval_mech_flat3m.json > eval_mech_flat3m.log 2>&1
python3 -u scripts/eval_compare.py --checkpoint checkpoints_gated3m/hmarl_model.pt --episodes 30 --scenario 11_vs_11_easy_stochastic --out eval_gated3m.json > eval_gated3m.log 2>&1
python3 -u scripts/eval_compare.py --checkpoint checkpoints_flat3m_cfg/hmarl_model.pt --episodes 30 --scenario 11_vs_11_easy_stochastic --out eval_flat3m_cfg.json > eval_flat3m_cfg.log 2>&1
echo POST_DONE
