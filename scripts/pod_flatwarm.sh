#!/bin/bash
# Arm flat dengan titik awal yang sama seperti rancangan yang dilaporkan
# (--flat + --init-from acad3b, seed 42 dan 7). Arm flat3m yang dilaporkan
# dilatih dari nol, sehingga selisih hierarki-vs-flat terkacaukan oleh kurikulum;
# dua run ini menutup konfound itu. Evaluasi: --flat, 20 ep, seed 99.
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
run() {
  local name="$1"; shift
  echo "[flatwarm] $(date -u +%FT%TZ) START $name" >> ladder_flatwarm.log
  python3 -u scripts/train_full.py --timesteps 3000000 \
      --scenario 11_vs_11_easy_stochastic --num-agents 11 \
      --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
      --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
      --flat --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt \
      --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" > "run_$name.log" 2>&1
  echo "[flatwarm] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_flatwarm.log
  python3 -u scripts/eval_full_compare.py \
      --checkpoint "checkpoints_$name/hmarl_full.pt" --episodes 20 --seed 99 \
      --modes learned,random --flat \
      --out "eval_${name}_n20.json" > "eval_${name}_n20.log" 2>&1
  echo "[flatwarm] $(date -u +%FT%TZ) EVAL $name (exit $?)" >> ladder_flatwarm.log
}
run flatwarm_s42 --seed 42 &
run flatwarm_s7 --seed 7 &
wait
echo "[flatwarm] $(date -u +%FT%TZ) ALL DONE" >> ladder_flatwarm.log
