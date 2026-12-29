#!/bin/bash
set -u
cd /root/hmarl-grf || exit 1
export OMP_NUM_THREADS=1
mkdir -p eval_coord_fact
declare -A CK=(
  [h_nockpt_s42]=eksperimen_2026-12/gated_vs_flat/checkpoints_gated3m/hmarl_model.pt
  [h_nockpt_s7]=eksperimen_2026-12/seed7/checkpoints_gated3m_s7/hmarl_model.pt
  [h_nockpt_s3]=eksperimen_2026-12/seed3/checkpoints_gated3m_s3/hmarl_model.pt
  [f_nockpt_s42]=eksperimen_2026-12/gated_vs_flat/checkpoints_flat3m_cfg/hmarl_model.pt
  [f_nockpt_s7]=eksperimen_2026-12/seed7/checkpoints_flat3m_s7/hmarl_model.pt
  [f_nockpt_s3]=eksperimen_2026-12/seed3/checkpoints_flat3m_s3/hmarl_model.pt
  [h_ckpt_s42]=eksperimen_2026-12/ckpt_factorial/checkpoints_ckpt3m/hmarl_model.pt
  [h_ckpt_s7]=eksperimen_2026-12/seed7/checkpoints_ckpt3m_s7/hmarl_model.pt
  [f_ckpt_s42]=eksperimen_2026-12/ckpt_factorial/checkpoints_flat_ckpt3m/hmarl_model.pt
  [f_ckpt_s7]=eksperimen_2026-12/seed7/checkpoints_flat_ckpt3m_s7/hmarl_model.pt
)
n=0
for tag in h_nockpt_s42 h_nockpt_s7 h_nockpt_s3 f_nockpt_s42 f_nockpt_s7 f_nockpt_s3 h_ckpt_s42 h_ckpt_s7 f_ckpt_s42 f_ckpt_s7; do
  for s in 99 100 101; do
    python3 -u scripts/eval_compare.py --checkpoint "${CK[$tag]}" --episodes 20 --seed "$s" \
        --out "eval_coord_fact/${tag}_e${s}.json" > "eval_coord_fact/${tag}_e${s}.log" 2>&1 &
    n=$((n+1))
    if [ $((n % 4)) -eq 0 ]; then wait; fi
  done
done
wait
echo "[evalfact] $(date -u +%FT%TZ) ALL DONE"
