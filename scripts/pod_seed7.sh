#!/bin/bash
# Run seed 7 untuk rancangan utama (args identik acad11b di ladder_curr2.sh,
# hanya --seed diubah), lalu evaluasi greedy protokol sama (20 ep, seed 99).
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
python3 -u scripts/train_full.py --timesteps 3000000 \
    --scenario 11_vs_11_easy_stochastic --num-agents 11 \
    --seed 7 --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
    --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt \
    --log-dir dumps_acad11b_s7 --model-dir checkpoints_acad11b_s7 \
    > run_acad11b_s7.log 2>&1
echo "[seed7] $(date -u +%FT%TZ) TRAIN DONE rc=$?"
python3 -u scripts/eval_full_compare.py \
    --checkpoint checkpoints_acad11b_s7/hmarl_full.pt \
    --episodes 20 --seed 99 --modes learned,random \
    --out eval_acad11b_s7_n20.json > eval_acad11b_s7_n20.log 2>&1
echo "[seed7] $(date -u +%FT%TZ) EVAL DONE rc=$?"
