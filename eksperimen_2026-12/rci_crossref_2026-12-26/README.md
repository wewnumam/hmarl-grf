# RCI* cross-seed / fixed-reference battery (protocol v3) — 2026-12-26

Purpose: run the test promised in BAB_4 §sec:rci_desain ("acuan diestimasi pada satu
seed dan penilaian dilakukan pada seed lain") and separate the reference-fitting effect
from the measured behaviour.

## Protocol (fixed before any episode was collected)

- script: `scripts/eval_rci_crossref.py` (`collect` per arm/seed, then `score`)
- checkpoint: `eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt` (same artifact as the
  2026-12-23 re-run; loads under current code)
- scenario: `11_vs_11_easy_stochastic`, greedy, `EPISODE_MAX_STEPS`
- episodes per arm and seed: **40**
- arms: `learned` (acad11b), `random`, `formation` (hand-written coordinator, seed 7)
- evaluation seeds: 7 and 11 (same as the published battery)
- reference regimes, all scored on the same saved episodes:
  - `self_v2_half`  — published v2 protocol: reference from the first half of the scored
    team's own episodes, scored on the second half (n=20). Recomputed here so old and new
    protocols are read off identical episodes.
  - `xseed_s{other}` — reference from ALL 40 episodes of the trained team at the OTHER
    evaluation seed; scored team contributes nothing to its own reference (n=40).
  - `coord` — reference from the 40 coordinator episodes.
  - `pooled_pop` — equal-weight pooled counts of formation + random + trained at the other
    seed.
- criteria and limits unchanged from the pre-registered v2 battery (no threshold moved):
  V1 0.3 <= |r| <= 0.8; V2 AUROC >= 0.7 & p < 0.05; V3 SB >= 0.8 & CV <= 15%;
  V4 p < 0.01 & d >= 0.5; V5 construct; V6 r(outcome) >= 0.
- V3 is reported for two splits. Odd/even within-episode split gives SB = 1.000 in every
  regime and is NOT used: the EMA window (W=25) makes adjacent steps near-duplicates, so
  odd/even halves are not parallel measurements. First-half/second-half is kept as the
  conservative estimate (and is the one the published battery used).

## Environment

Ubuntu 22.04 pod (185.226.157.243, 4 vCPU, python 3.10.12), torch 2.14.1+cpu,
numpy 2.2.6, gym 0.26.2, gfootball 2.10.2 (sdist, `make -j 4`), 4 eval processes
with `torch.set_num_threads(1)`.

## Results (RCI*, n=40 scored trained episodes, n=40 random)

| seed / reference | trained RCI* [95% CI] | random | AUROC | V1 r range | SB (1st/2nd) | CV | d manip | r(GD) |
|---|---|---|---|---|---|---|---|---|
| s7 self (v2, n=20) | 0.860 [0.789, 0.916] | 0.344 | 0.980 | 0.447-0.800 | 0.675 | 16.7% | 1.80 | -0.627 |
| s7 xseed (ref s11) | 0.890 [0.844, 0.928] | 0.397 | 0.973 | 0.584-0.700 | 0.752 | 15.3% | 1.27 | -0.587 |
| s7 coord | 0.388 [0.328, 0.454] | 0.437 | 0.391 | 0.547-0.685 | 0.669 | 52.0% | -0.19 | +0.595 |
| s7 pooled | 0.532 [0.484, 0.584] | 0.540 | 0.484 | 0.402-0.464 | 0.801 | 29.6% | 1.50 | +0.334 |
| s11 self (v2, n=20) | 0.915 [0.880, 0.947] | 0.423 | 0.996 | 0.184-0.585 | 0.852 | 8.3% | 1.35 | -0.465 |
| s11 xseed (ref s7) | 0.890 [0.853, 0.920] | 0.321 | 0.999 | 0.385-0.566 | 0.792 | 12.0% | 1.20 | -0.394 |
| s11 pooled | 0.869 [0.827, 0.904] | 0.683 | 0.824 | 0.459-0.636 | 0.805 | 14.3% | 1.61 | -0.499 |

Coordinator arm under coordinator reference: RCI* = 0.981, AUROC vs random = 1.000.
Manipulation p = 0.0002 in every xseed / pooled row, 0.42 in the coord row.

Performance on the same 40-episode runs (GD per episode): trained -10.90 (s7) and
-10.20 (s11); random -7.60 and -8.18; coordinator -3.42 (0 scored, 137 conceded).

## Verdicts under the cross-seed reference (limits unchanged)

| criterion | s7 | s11 |
|---|---|---|
| V1 construct | pass (0.584-0.700) | pass (0.385-0.566) |
| V2 discrimination | pass (AUROC 0.973) | pass (AUROC 0.999) |
| V3 reliability | fail (SB 0.752; CV 15.3%) | fail (SB 0.792; CV 12.0% pass) |
| V4 manipulation | pass (d 1.27) | pass (d 1.20) |
| V5 content | pass (construct) | pass (construct) |
| V6 outcome r >= 0 | fail (-0.587) | fail (-0.394) |

4 of 6 pass, both seeds, versus 3 of 6 in the published battery. V1 is inside the band
on both seeds at n=40 and fixed reference; the earlier >0.8 result does not reproduce,
so that verdict was a small-n fluctuation (r values at n=20 range 0.18-0.92 across the
two seeds).

Findings kept as findings, not failures to hide:
- RCI* is similarity to the calibration team, not absolute tactical quality. Under the
  coordinator reference the trained policy (0.388) scores BELOW random (0.437), while
  the coordinator itself scores 0.981. Discrimination only exists when the reference is
  fitted on a behavioural peer.
- The sign of r(RCI*, GD) flips with the reference (-0.59 under xseed, +0.60 under coord).
- Reliability at n=40 is still short of the 0.8 threshold on the conservative split; the
  threshold was not moved.

## Files

- `ep_{arm}_s{seed}.npz` — per-step records (context, actions, ball distance), roles,
  structure metrics and match outcomes per episode. `score` reuses these only.
- `report.json` — all regimes, criteria, CIs, per-episode scores.
- `score.log` — console log of the scoring pass.

---

## Phase 2 (same day): n=80 per seed + two more calibration teams

Command: `scripts/eval_rci_crossref.py collect --arm {learned|flat|acad3} ... --out-dir /root/crossref_ext`
then `score --dir /root/crossref,/root/crossref_ext --out /root/crossref_ext/report_ext.json`.
Extra episodes live in `ext/` (same `ep_{arm}_s{seed}.npz` names; `load_dir` concatenates
episodes that share an `(arm, seed)` key). Checkpoints used as calibration teams:
`checkpoints_flat3m/hmarl_full.pt` (flat, no hierarchy) and
`checkpoints_acad3b/hmarl_full.pt` (curriculum academy).

Results (trained n=80, random 40, calibration teams 40 each):

| reference | seed | trained | random | AUROC | SB | CV | d manip | r(GD) |
|---|---|---|---|---|---|---|---|---|
| self (v2 half) | 7 | 0.886 | 0.330 | 0.967 | 0.642 | 20.1% | 1.23 | -0.458 |
| self (v2 half) | 11 | 0.889 | 0.381 | 0.963 | 0.855 | 17.8% | 1.78 | -0.436 |
| xseed (other seed) | 7 | 0.881 | 0.415 | 0.955 | 0.678 | 18.6% | 1.39 | -0.532 |
| xseed (other seed) | 11 | 0.897 | 0.322 | 0.982 | 0.817 | 15.3% | 1.23 | -0.323 |
| coordinator | 7 | 0.392 | 0.441 | 0.384 | 0.601 | 53.7% | -0.20 | +0.588 |
| pooled population | 7 | 0.554 | 0.547 | 0.511 | 0.854 | 30.7% | 1.43 | +0.294 |
| pooled population | 11 | 0.890 | 0.718 | 0.856 | 0.855 | 15.5% | 1.44 | -0.449 |
| curriculum team (acad3) | 7 | 0.734 | 0.575 | 0.782 | 0.823 | 22.2% | 0.09 | -0.523 |
| curriculum team (acad3) | 11 | 0.752 | 0.528 | 0.832 | 0.764 | 25.4% | 0.15 | -0.534 |
| flat team | 7 | 0.222 | 0.542 | 0.073 | 0.866 | 39.4% | 0.36 | +0.347 |
| flat team | 11 | 0.208 | 0.508 | 0.062 | 0.631 | 49.0% | 0.33 | +0.386 |

Verdicts (limits unchanged): xseed reference 4/6 on both seeds (construct passes at
0.349-0.660 and 0.375-0.541); doubling n from 40 to 80 did NOT lift reliability
(SB 0.678 / 0.817; CV 18.6% / 15.3%), so reliability is limited by between-episode
variation, not sample size. Curriculum-team reference: 3/6 (manipulation fails,
d = 0.09 / 0.15). Flat-team reference: 2/6 (trained team scores BELOW random,
AUROC 0.073 / 0.062) -> RCI* only discriminates against a behavioural peer reference.

Match results on the same episodes (GD/ep): trained -10.00 (s7) / -12.09 (s11),
random -7.60 / -8.18, curriculum -7.88 (14 goals), flat -11.20, coordinator -3.42.

---

## Phase 3 (same day): external rule-based reference + parallel-split reliability

- arm `expert` (rule-based `ExpertPolicyAllAgents` + `HierarchicalController`), 40 episodes seed 7
  (`ext2/ep_expert_s7.npz`); `score --dir crossref,crossref_ext,crossref_ext2` -> `ext2/report_v4.json`.
- reliability(): adds `sb_block25` (alternating blocks of W=25 steps, one EMA window) with 2000-resample
  bootstrap CI over episodes, plus CI for the first/second-half split.
- results with reference = expert team: trained 0.629 (s7) / 0.612 (s11) vs random 0.467 / 0.498,
  AUROC 0.734 / 0.668, manipulation d 0.09 -> 0.16 / 0.19, |r| construct <= 0.18 -> 2 of 6 criteria.
  Expert team itself: GD/ep -1.52 (30 goals, 91 conceded) — best arm in the whole study.
- block-split reliability (xseed reference): SB 0.982 / 0.985 [0.97, 0.99] (passes the 0.8 limb);
  the CV limb (18.6% / 15.3% vs <= 15%) still fails.
- verdict unchanged at 4 of 6 criteria under the cross-seed reference; now 1 of 2 limbs of the
  internal-consistency criterion is met.

---

## Phase 4 (2026-12-26, pod 4 vCPU): perluasan episode ke n=200

Alasan: syarat CV (<=15%) gagal pada n=80. Protokol, checkpoint (acad11b), kriteria, dan cara
pemasangan acuan tidak diubah; hanya jumlah episode tim terlatih ditambah.

- batch baru per seed: `ext80_s{7,11}` (80 ep), `ext40_s{7,11}` (40 ep), `ext40b_s{7,11}` (40 ep),
  masing-masing `collect --arm learned --seed S --episodes N`
- total tim terlatih per seed: 40 (awal) + 80 + 40 + 40 = 200 ep; acak tetap 40 ep/seed
- `report_n160.json` (n=160) dan `report_n200.json` (n=200); skrip `scripts/pod_p4*.sh`, `pod_ext200.sh`

| n | CV s7 | CV s11 | SB blok (s7/s11) | AUROC (s7/s11) |
|---|---|---|---|---|
| 80 | 18.6% | 15.3% | 0.982 / 0.985 | 0.955 / 0.982 |
| 120 | 15.9% | 12.0% | - | - |
| 160 | 15.4% | 12.2% | - | - |
| 200 | 17.3% | 12.8% | 0.983 / 0.984 | 0.986 / 0.996 |

- n=200: konstruk lulus (band+HTMT) kedua seed; manipulasi d=1.27 / 1.38 (p=0.0002);
  r(GD) = -0.571 / -0.513 (tetap gagal); GD/ep terlatih -11.02 / -12.13 vs acak -7.60 / -8.18.
- CV tidak monoton terhadap n -> ragam antar-episode berasal dari keragaman rezim penguasaan bola,
  bukan galat pengukuran. Verdict: 4/6 pada kedua seed, ditambah reliabilitas blok; syarat CV lulus
  hanya pada seed 11.
