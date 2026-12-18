#!/bin/bash
# Kurikulum bertahap: academy 1 agen -> academy 3 agen -> 11v11.
# Dasar: Kurach dkk. (2020) dan Song dkk. (2024) melatih GRF bertahap, bukan
# langsung 11v11; kredit pada 1-3 agen tidak ambigu sehingga PPO bisa belajar.
set -u
cd /root/hmarl-grf || exit 1
MARK=/root/hmarl-grf/.curriculum_done
rm -f "$MARK"

run() {
  local name="$1"; shift
  echo "[curr] $(date -u +%FT%TZ) START $name" >> ladder_curr.log
  python3 -u scripts/train_full.py --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" \
      > "run_$name.log" 2>&1
  echo "[curr] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_curr.log
  return 0
}

# Tahap 1: 1 agen, menggiring dan mencetak gol (tanpa kiper)
run acad1 --timesteps 300000 --scenario academy_run_to_score --num-agents 1 \
    --k-high 10 --k-mid 5 --k-macro 6 --k-sub 6 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5

# Tahap 2: 3 agen vs 1 + kiper, belajar mengumpan dan menembak
run acad3 --timesteps 500000 --scenario academy_3_vs_1_with_keeper --num-agents 3 \
    --k-high 10 --k-mid 5 --k-macro 6 --k-sub 6 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
    --init-from checkpoints_acad1/hmarl_full.pt

# Tahap 3: 11 lawan 11, mulai dari bobot tahap 2
run acad11 --timesteps 3000000 --scenario 11_vs_11_easy_stochastic --num-agents 11 \
    --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 \
    --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
    --init-from checkpoints_acad3/hmarl_full.pt

touch "$MARK"
echo "[curr] $(date -u +%FT%TZ) ALL DONE" >> ladder_curr.log
