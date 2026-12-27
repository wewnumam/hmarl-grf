#!/bin/bash
# Bagian B saja: 4 run ablasi (3M, 2 arm x seed 42/7), 1 thread per proses.
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
run() {
  local name="$1"; shift
  echo "[B] $(date -u +%FT%TZ) START $name" >> ladder_abl.log
  python3 -u scripts/train_full.py --timesteps 3000000 \
      --scenario 11_vs_11_easy_stochastic --num-agents 11 \
      --k-high 25 --k-mid 5 --k-sub 6 --lr 1e-4 \
      --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
      --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt \
      --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" > "run_$name.log" 2>&1
  echo "[B] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_abl.log
}
for s in 42 7; do
  run consthigh_s$s --seed $s --k-macro 6 --const-macro 0 &
  run noterm_s$s   --seed $s --k-macro 6 --no-termination &
done
wait
echo "[ALL] $(date -u +%FT%TZ) selesai"
