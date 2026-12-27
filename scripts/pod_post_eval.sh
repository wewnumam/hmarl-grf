#!/bin/bash
# Setelah 4 run ablasi selesai: evaluasi greedily, protokol sama dengan run yang
# dilaporkan (20 episode, seed 99, reward 'scoring').  Arm consthigh dievaluasi
# dengan macro dipatok 0 (level tinggi memang tidak dilatih); arm noterm dievaluasi
# seperti biasa.
set -u
cd /root/hmarl-grf || exit 1
while pgrep -f "scripts/train_full.py" > /dev/null; do sleep 60; done
echo "[eval] $(date -u +%FT%TZ) latihan selesai, mulai evaluasi"

for a in consthigh_s42 consthigh_s7; do
  python3 -u scripts/eval_full_compare.py \
    --checkpoint "checkpoints_$a/hmarl_full.pt" --episodes 20 --seed 99 \
    --modes learned,random --macro-fixed 0 \
    --out "eval_${a}_n20.json" > "eval_${a}_n20.log" 2>&1
  echo "[eval] $a rc=$?"
done
for a in noterm_s42 noterm_s7; do
  python3 -u scripts/eval_full_compare.py \
    --checkpoint "checkpoints_$a/hmarl_full.pt" --episodes 20 --seed 99 \
    --modes learned,random \
    --out "eval_${a}_n20.json" > "eval_${a}_n20.log" 2>&1
  echo "[eval] $a rc=$?"
done
# acad11b (rancangan yang dilaporkan) dengan strategi level tinggi dipatok 0..5
for m in 0 1 2 3 4 5; do
  python3 -u scripts/eval_full_compare.py \
    --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt \
    --episodes 20 --seed 99 --modes learned --macro-fixed $m \
    --out "eval_acad11b_macro${m}_n20.json" > "eval_acad11b_macro${m}_n20.log" 2>&1
  echo "[eval] macro$m rc=$?"
done
echo "[eval] $(date -u +%FT%TZ) ALL DONE"
