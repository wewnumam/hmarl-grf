#!/bin/bash
# Replikasi evaluasi untuk ablasi mekanisme (4 arm) dan sapuan strategi beku (6
# konstanta pada acad11b), lingkungan disemai, 3 seed evaluasi x 20 episode.
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_rep2
ACAD=eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt
jobs=()
for s in 99 100 101; do
  jobs+=("consthigh_s42|checkpoints_consthigh_s42/hmarl_full.pt|--macro-fixed 0|$s|learned,random")
  jobs+=("consthigh_s7|checkpoints_consthigh_s7/hmarl_full.pt|--macro-fixed 0|$s|learned,random")
  jobs+=("noterm_s42|checkpoints_noterm_s42/hmarl_full.pt||$s|learned,random")
  jobs+=("noterm_s7|checkpoints_noterm_s7/hmarl_full.pt||$s|learned,random")
  for k in 0 1 2 3 4 5; do
    jobs+=("macro${k}|$ACAD|--macro-fixed $k|$s|learned")
  done
done
n=0
for j in "${jobs[@]}"; do
  IFS='|' read -r name ck flag seed modes <<< "$j"
  python3 -u scripts/eval_full_compare.py --checkpoint "$ck" --episodes 20 --seed "$seed" \
      --modes "$modes" $flag --out "eval_rep2/${name}_s${seed}.json" \
      > "eval_rep2/${name}_s${seed}.log" 2>&1 &
  n=$((n+1))
  if [ $((n % 4)) -eq 0 ]; then wait; fi
done
wait
echo "[evalrep2] $(date -u +%FT%TZ) ALL DONE"
