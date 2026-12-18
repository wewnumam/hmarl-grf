#!/bin/bash
# Run A: full HMARL dengan credit per peran + terminasi option (3M)
# Run B: ablasi flat (hierarki dimatikan, reward & obs identik) (3M)
set -u
cd /root/hmarl-grf || exit 1

run() {
  local name="$1"; shift
  echo "[run2] $(date -u +%FT%TZ) START $name" >> ladder_run2.log
  python3 -u scripts/train_full.py --log-dir "dumps_$name" --model-dir "checkpoints_$name" "$@" \
      > "run_$name.log" 2>&1
  echo "[run2] $(date -u +%FT%TZ) DONE $name (exit $?)" >> ladder_run2.log
  return 0
}

run full4 --timesteps 3000000 --scenario 11_vs_11_easy_stochastic --seed 42 \
    --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 \
    --ent-high 0.1 --ent-mid 0.05 --ent-low 0.01 --update-every 5

run flat3m --timesteps 3000000 --scenario 11_vs_11_easy_stochastic --seed 42 \
    --flat --ent-low 0.01 --update-every 5

echo "[run2] $(date -u +%FT%TZ) ALL DONE" >> ladder_run2.log
