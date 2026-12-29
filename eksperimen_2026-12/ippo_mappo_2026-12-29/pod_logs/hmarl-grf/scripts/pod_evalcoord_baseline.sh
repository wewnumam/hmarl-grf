#!/bin/bash
# Eval IPPO s42 + MAPPO s7 (seed selesai 2026-12-29) protokol 60 ep + koordinasi.
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_coord_base
jobs=()
for s in 99 100 101; do
  jobs+=("ippo|ippo_s42|dumps_eq_ippo_s42/ippo_model.pt|$s")
  jobs+=("mappo|mappo_s7|dumps_eq_mappo_s7/mappo_checkpoint.pt|$s")
done
n=0
for j in "${jobs[@]}"; do
  IFS='|' read -r algo tag ck seed <<< "$j"
  python3 -u scripts/eval_baseline_equal.py --algo "$algo" --checkpoint "$ck" \
      --episodes 20 --seed "$seed" --out "eval_coord_base/${tag}_s${seed}.json" \
      > "eval_coord_base/${tag}_s${seed}.log" 2>&1 &
  n=$((n+1))
  if [ $((n % 2)) -eq 0 ]; then wait; fi
done
wait
echo "[evalcoordbase] $(date -u +%FT%TZ) ALL DONE"
