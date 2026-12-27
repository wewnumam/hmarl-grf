#!/bin/bash
set -u
cd /root/hmarl-grf || exit 1
B=eksperimen_2026-12/rci_crossref_2026-12-26
for s in 7 11; do
  python3 -u scripts/eval_rci_crossref.py collect --arm learned --seed $s --episodes 40 \
    --out-dir "$B/ext40b_s$s" > "$B/ext40b_s$s.log" 2>&1 &
done
wait
python3 -u scripts/eval_rci_crossref.py score \
  --dir "$B,$B/ext80_s7,$B/ext80_s11,$B/ext40_s7,$B/ext40_s11,$B/ext40b_s7,$B/ext40b_s11" \
  --out "$B/report_n200.json" > "$B/score_n200.log" 2>&1
