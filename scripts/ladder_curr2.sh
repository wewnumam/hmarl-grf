#!/bin/bash
# Lanjutan kurikulum setelah NaN: guard + lr lebih kecil pada tahap academy.
# Tahap 1 (acad1) sudah selesai dan sehat; mulai dari tahap 2.
set -u
cd /root/hmarl-grf || exit 1

run() {
  local name="$1"; shift
  echo "[curr2] $(date -u +%FT%TZ) START $name" >> ladder_curr2.log
  python3 -u scripts/train_full.py --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" \
      > "run_$name.log" 2>&1
  echo "[curr2] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_curr2.log
  return 0
}

run acad3b --timesteps 500000 --scenario academy_3_vs_1_with_keeper --num-agents 3 \
    --k-high 10 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
    --init-from checkpoints_acad1/hmarl_full.pt

run acad11b --timesteps 3000000 --scenario 11_vs_11_easy_stochastic --num-agents 11 \
    --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
    --init-from checkpoints_acad3b/hmarl_full.pt

echo "[curr2] $(date -u +%FT%TZ) ALL DONE" >> ladder_curr2.log
