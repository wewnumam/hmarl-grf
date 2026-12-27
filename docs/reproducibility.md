# Reproducibility

Everything runs in Docker. Nothing is installed on the host Python.

## 1. Environment

The runtime image is Google Research Football (TF 1.15, Python 3.6) with the RL
stack layered on top:

```bash
# (a) pre-fetch the torch wheel (single-connection download stalls on this
#     network; the script uses 4 parallel range requests + sha256 check)
bash scratch/dl_torch.sh        # -> wheels/torch-1.10.2-cp36-cp36m-manylinux1_x86_64.whl

# (b) GRF base image — from a GRF source clone (see gfootball/doc/docker.md)
docker build --build-arg DOCKER_BASE=tensorflow/tensorflow:1.15.2-gpu-py3 -t gfootball .

# (c) RL stack on top of it — from this repo
docker build -f Dockerfile.hmarl -t gfootball:hmarl .
```

`Dockerfile.hmarl` pins the versions every log in `dumps*/` reports:
`torch==1.10.2+cu102`, `stable_baselines3==1.3.0`, `gym==0.19.0`. Do not
"upgrade" them — the archived training logs were produced with exactly these.

Two deliberate deviations from the original install line:

- **torch comes from a local wheel, not from `download.pytorch.org`.** That host
  is unreachable here (HTTP 206 headers then 0 B/s) and `pip` aborted after
  ~39 min mid-download of the 882 MB wheel. The PyPI manylinux wheel is the same
  cu102 build — `torch.__version__` still reports `1.10.2+cu102`.
- **torchvision is not installed.** Nothing in this repo imports it, and PyPI
  publishes no cp36/x86_64 wheel for 0.11.3 (only aarch64).

`docker-compose.yml` runs `scripts/train_loop.sh` as PID 1 (auto-resume on
crash/reboot, exit 0 when the `.DONE` marker appears).

## 2. Reported runs

| run | dirs | config | device |
|---|---|---|---|
| Main A (reported in BAB V/VI) | `dumps/`, `checkpoints/` | `11_vs_11_stochastic`, no checkpoint reward, GAE 0.95, ent 0.01 | CPU |
| 3M main experiment | `dumps_3m/`, `checkpoints_3m/` | same as Main A, full 3,000,000 steps | CPU |
| obs10x ladder (archived, not reported) | `dumps_obs100…106/`, `checkpoints_obs10x/` | `11_vs_11_easy_stochastic` + checkpoint reward, GAE 0.99, ent 0.03/0.01 | CPU |
| full3m probe (archived) | `dumps_full3m/`, `checkpoints_full3m/` | easy scenario + checkpoint reward, stopped at 750k | CPU |

All runs are CPU: every `training_log.json` records `cuda_available: false`, and
`scripts/train.py` calls `torch.set_num_threads(1)`. Measured throughput on the
main config ≈ **10.6 env steps/s** (Main A: 1,500,000 steps in 141,267 s), so the
full 3M run takes ≈ **78 h** wall clock. The ~31 steps/s quoted in `README.md`
is a short-window measurement that excludes mid-training evaluation and
checkpointing; budget with the end-to-end 10.6 figure.

Hyperparameters live at the top of `scripts/train.py` and must match Table 9 of
the thesis: `LEARNING_RATE=3e-4`, `GAMMA=1.0`, `GAE_LAMBDA=0.95`,
`CLIP_RANGE=0.2`, `ENT_COEF=0.01`, `VF_COEF=0.5`, `MINIBATCH_SIZE=64`,
`NUM_EPOCHS=4`, `EPISODE_MAX_STEPS=3000`. Reward coefficients live at the top of
`hmarl/reward.py` (`ALPHA_HIGH=0.005`, `ALPHA_MID=0.01`, `ALPHA_LOW=0.001`,
`ALPHA_PROG=3.0`, `GAME_WIN=+30`, `GAME_LOSE=-15`, `CONCEDE_PENALTY=-0.5`,
goal bonus `+5.0` raw = `+25` scaled).

## 3. Launching

```bash
docker compose up -d          # start/resume the run configured in compose
docker compose logs -f        # follow
docker stop gfootball-dev     # clean stop (trainer saves ckpt + log)
```

A finished run writes `$LOG_DIR/.DONE` and the loop exits 0.

## 4. Evaluation and batteries

All battery scripts shard by seed and write JSON aggregates; run them one
container at a time (the WSL2 VM has ~3.7 GB RAM — two containers OOM at 137).

```bash
scripts/multiseed_battery.sh   # 4 algos × 100k × seeds 42-45 -> evaluation_results_multiseed/
scripts/baseline_battery.sh    # 4 algos × 100k × seed 42   -> evaluation_results_baseline/
scripts/rci_battery.sh         # RCI validity, n=16         -> evaluation_results_multiseed/rci_validity.json
scripts/ablation_battery.sh    # 8 arms × 50k × seeds 42-45 -> evaluation_results_ablation/
```

Diagnostics: `scripts/probe_gk.py`, `probe_shot_path.py`, `probe_gradient.py`,
`validate_rci.py`, `validate_expert.py`, and
`validate_expert_criteria.py` (expert ground-truth criteria (a)(b)(c) of BAB IV
→ `evaluation_results/expert_ground_truth.json`).

## 5. Caveats on the archived results

- The per-seed checkpoints of the battery runs (`*_temp_seed*` dirs) were
  deleted after the aggregates were merged. The JSON in `evaluation_results_*`
  is aggregate-only; re-running a battery retrains from scratch.
- `evaluation_results/` (12 Oct) is superseded: it evaluated a single 100-episode
  run, and its `stat_test_results.json` is broken (`All numbers are identical in
  mannwhitneyu` — the archived HMARL rewards were `[0, 0, 0]`, and its random
  policy RCI of 0.000 was an artifact of `evaluate_random` not computing RCI).
  Cite `evaluation_results_multiseed/` instead.
- `evaluation_results_obs106/` is empty: the obs10x ladder was evaluated only up
  to obs100. The ladder is archived, not reported.
- SHPPO (`hmarl/shppo.py`) is implemented but not part of the reported
  comparison: measured throughput is ~0.7 CPU steps/s, i.e. ~41 h per 100k-step
  seed, which makes a 4-seed battery infeasible. BAB VI/VII state this
  explicitly.

## 6. Pod path for the reported (Dec 2026) numbers

The numbers currently in the thesis come from these archives under
`eksperimen_2026-12/`; each folder has its own `README.md` mapping run → file.

| what | archive |
|---|---|
| reported 3-level design, training curve (BAB_6 §6.1.1) | `seed7/dumps_full3m_repro/training_log.json` (seed 42, 3M, from scratch) |
| greedy eval replication, 3 seeds x 20 ep, seeded env + per-episode GD (BAB_6 Table 6.3) | `evalreplikasi_2026-12-27/` (+ `summary_ci.json`) |
| reported design, greedy eval n=20, unseeded (BAB_6 Table 6.3 archive rows) | `eval_acad11b_n20.json` (checkpoint `checkpoints_acad11b`), `eval_flat_n20.json` (`checkpoints_flat3m`), `eval_acad11b_s7_n20.json` (seed 7), `eval_flatwarm_s{42,7}_n20.json` |
| 2×2 factorial | `gated_vs_flat/`, `ckpt_factorial/`, `seed7/`, `seed3/` |
| RCI* cross-seed / fixed references, n=80 → n=200 | `rci_crossref_2026-12-26/` (`report.json`, `report_n160.json`, `report_n200.json`) |
| mechanism ablations (constant high level, option termination off) | `ablasi_mekanisme_2026-12-27/` |
| main design seed 7 + flat arm with matched warm start (2 seeds) | `flatwarm_2026-12-27/` |

Environment used for the Dec 2026 runs (no Docker): `scripts/pod_install.sh`
(Ubuntu 22.04, Python 3.10, gym 0.26.2, NumPy 2.2.6, gfootball 2.10.2 from
sdist, torch CPU), 4 vCPU. Re-running:

```bash
bash scripts/pod_install.sh                       # ~15-20 min, ends with INSTALL DONE rc=0
# training (args are also stored under "args" in every training_log.json)
python3 -u scripts/train_full.py --timesteps 3000000 \
  --scenario 11_vs_11_easy_stochastic --num-agents 11 --seed 42 \
  --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
  --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
  --log-dir dumps_repro --model-dir checkpoints_repro
# greedy eval, protocol of Table 6.3
python3 -u scripts/eval_full_compare.py --checkpoint checkpoints_repro/hmarl_full.pt \
  --episodes 20 --seed 99 --modes learned,random --out eval_repro_n20.json
# RCI* battery
python3 -u scripts/eval_rci_crossref.py collect --arm learned --seed 7 --episodes 200 --out-dir DIR
python3 -u scripts/eval_rci_crossref.py score --dir DIR --out DIR/report.json
```

Parallelism notes: `train_full.py` sets `torch.set_num_threads(1)`; with three
3M runs on 4 vCPU expect 80–120 steps/s each (~7–10 h). Also set
`OMP_NUM_THREADS=1` when launching waves from a shell script.
