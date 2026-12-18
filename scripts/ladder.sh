#!/bin/bash
# Ladder eksperimen HMARL — jalan berurutan di VPS 2 core (~115 langkah/s).
# Start otomatis setelah run sebelumnya selesai; tiap run punya log & checkpoint sendiri.
set -u
cd /root/hmarl-grf || exit 1

run() {
  name="$1"; shift
  echo "[ladder] $(date -u +%FT%TZ) START $name $*" >> ladder.log
  python3 -u scripts/train.py --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" \
      > "run_$name.log" 2>&1
  rc=$?
  echo "[ladder] $(date -u +%FT%TZ) DONE $name (exit $rc)" >> ladder.log
  return 0
}

# Tunggu run yang sedang berjalan (dumps_fix3m) selesai
while pgrep -f "log-dir dumps_fix3m" > /dev/null; do sleep 120; done
echo "[ladder] $(date -u +%FT%TZ) previous run finished" >> ladder.log

# 1) Kurikulum bot lemah + reward checkpoint GRF (sinyal dense) — 10M langkah
run easy_ckpt10m --timesteps 10000000 --scenario 11_vs_11_easy_stochastic --checkpoint-reward --seed 42

# 2) Setelan penuh 11v11 stochastic + reward checkpoint — 10M langkah
run stoch_ckpt10m --timesteps 10000000 --scenario 11_vs_11_stochastic --checkpoint-reward --seed 42

# 3) Kurikulum lanjutan: mulai dari checkpoint easy, lanjut bot penuh
run easy2stoch --timesteps 10000000 --scenario 11_vs_11_stochastic --checkpoint-reward --seed 43 \
    --resume checkpoints_easy_ckpt10m/hmarl_model.pt

echo "[ladder] $(date -u +%FT%TZ) ALL DONE" >> ladder.log
