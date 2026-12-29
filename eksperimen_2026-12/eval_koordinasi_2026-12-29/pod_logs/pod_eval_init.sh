#!/bin/bash
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_coord_init
for s in 99 100 101; do
  python3 -u scripts/eval_full_compare.py --init-random --episodes 20 --seed "$s" \
      --modes learned --out "eval_coord_init/init_s${s}.json" \
      > "eval_coord_init/init_s${s}.log" 2>&1 &
done
wait
echo "[init] $(date -u +%FT%TZ) DONE"
