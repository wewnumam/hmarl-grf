#!/bin/bash
# Setelah run utama selesai: sweep jumlah macro/sub-goal (pertanyaan "kenapa 6?")
# dan satu run seed kedua untuk melihat variasi.
set -u
cd /root/hmarl-grf || exit 1

wait_for() {
  local pat="$1"
  while pgrep -f "$pat" > /dev/null; do sleep 120; done
}

run() {
  local name="$1"; shift
  echo "[ladder] $(date -u +%FT%TZ) START $name" >> ladder_full.log
  python3 -u scripts/train_full.py --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" \
      > "run_$name.log" 2>&1
  echo "[ladder] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_full.log
  return 0
}

wait_for "dumps_full3m3"
echo "[ladder] $(date -u +%FT%TZ) main run finished" >> ladder_full.log

# jumlah goal: 4 dan 8, anggaran pendek 200k, skenario sama
run k4 --timesteps 200000 --scenario 11_vs_11_easy_stochastic --k-macro 4 --k-sub 4 --seed 42
run k8 --timesteps 200000 --scenario 11_vs_11_easy_stochastic --k-macro 8 --k-sub 8 --seed 42

# seed kedua konfigurasi utama (200k, untuk variasi antar-seed)
run full_seed7_200k --timesteps 200000 --scenario 11_vs_11_easy_stochastic --seed 7 --k-macro 6 --k-sub 6

echo "[ladder] $(date -u +%FT%TZ) ALL DONE" >> ladder_full.log
