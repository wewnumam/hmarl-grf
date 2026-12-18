#!/bin/bash
# Run C: reward per agen dari GRF (atribusi asli simulator) + per-role critic
# + terminasi option. Dijalankan setelah ablasi flat selesai.
set -u
cd /root/hmarl-grf || exit 1
while pgrep -f "dumps_flat3m" > /dev/null; do sleep 120; done
echo "[run3] $(date -u +%FT%TZ) flat done, starting percab" >> ladder_run3.log
python3 -u scripts/train_full.py --timesteps 3000000 \
    --scenario 11_vs_11_easy_stochastic --seed 42 \
    --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 \
    --ent-high 0.1 --ent-mid 0.05 --ent-low 0.01 --update-every 5 \
    --log-dir dumps_peragent3m --model-dir checkpoints_peragent3m \
    > run_peragent3m.log 2>&1
echo "[run3] $(date -u +%FT%TZ) DONE percab (exit $?)" >> ladder_run3.log
