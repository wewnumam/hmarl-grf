#!/bin/bash
# Replikasi protokol Tabel 6.4 + metrik koordinasi online (60 ep/arm, 3 seed x 20).
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_coord2
jobs=()
add() { jobs+=("$1"); }
for s in 99 100 101; do
  add "acad11b|eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt||$s"
  add "acad11b_s7|eksperimen_2026-12/flatwarm_2026-12-27/checkpoints_acad11b_s7/hmarl_full.pt||$s"
  add "flatwarm_s42|eksperimen_2026-12/flatwarm_2026-12-27/checkpoints_flatwarm_s42/hmarl_full.pt|--flat|$s"
  add "flatwarm_s7|eksperimen_2026-12/flatwarm_2026-12-27/checkpoints_flatwarm_s7/hmarl_full.pt|--flat|$s"
  add "flat3m|eksperimen_2026-12/checkpoints_flat3m/hmarl_full.pt|--flat|$s"
done
n=0
for j in "${jobs[@]}"; do
  IFS='|' read -r name ck flag seed <<< "$j"
  python3 -u scripts/eval_full_compare.py --checkpoint "$ck" --episodes 20 --seed "$seed" \
      --modes learned,random $flag --out "eval_coord2/${name}_s${seed}.json" \
      > "eval_coord2/${name}_s${seed}.log" 2>&1 &
  n=$((n+1))
  if [ $((n % 4)) -eq 0 ]; then wait; fi
done
wait
echo "[evalcoord] $(date -u +%FT%TZ) ALL DONE"
