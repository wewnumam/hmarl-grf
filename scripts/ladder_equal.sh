#!/bin/bash
# Dua jalur sejajar: tiap jalur satu proses (1 core), 3 juta langkah per run.
cd /root/hmarl-grf || exit 1
export PYTHONPATH=/root/hmarl-grf
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

lane() {
  local algo=$1 seed=$2 tag="${1}_s${2}"
  echo "START $tag $(date -Is)" >> ladder.log
  python3 -u hmarl/${algo}.py --timesteps 3000000 --seed ${seed} \
    --log-dir dumps_eq_${tag} > run_eq_${tag}.log 2>&1
  echo "DONE $tag rc=$? $(date -Is)" >> ladder.log
  touch done_${tag}
}

echo "LADDER START $(date -Is)" >> ladder.log
lane ippo 42 &
PID_A=$!
lane mappo 7 &
PID_B=$!
wait $PID_A $PID_B
echo "LANE1 DONE $(date -Is)" >> ladder.log

lane mappo 42 &
LANE2=$!
lane ippo 7 &
LANE3=$!
wait $LANE2 $LANE3
echo "LADDER DONE $(date -Is)" >> ladder.log
