#!/bin/bash
# Replikasi evaluasi greedy: 5 arm x 3 seed evaluasi (99, 100, 101) x 20 episode,
# menyimpan per-episode GD supaya bisa dilaporkan mean +/- 95% CI.
# Seed 99 dkk kini men-set np.random global (set_seed) sehingga episode dapat diulang.
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_rep
jobs=()
add() { jobs+=("$1"); }
for s in 99 100 101; do
  add "acad11b|eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt||$s"
  add "acad11b_s7|checkpoints_acad11b_s7/hmarl_full.pt||$s"
  add "flatwarm_s42|checkpoints_flatwarm_s42/hmarl_full.pt|--flat|$s"
  add "flatwarm_s7|checkpoints_flatwarm_s7/hmarl_full.pt|--flat|$s"
  add "flat3m|eksperimen_2026-12/checkpoints_flat3m/hmarl_full.pt|--flat|$s"
done
n=0
for j in "${jobs[@]}"; do
  IFS='|' read -r name ck flag seed <<< "$j"
  python3 -u scripts/eval_full_compare.py --checkpoint "$ck" --episodes 20 --seed "$seed" \
      --modes learned,random $flag --out "eval_rep/${name}_s${seed}.json" \
      > "eval_rep/${name}_s${seed}.log" 2>&1 &
  n=$((n+1))
  if [ $((n % 4)) -eq 0 ]; then wait; fi
done
wait
echo "[evalrep] $(date -u +%FT%TZ) ALL DONE"
