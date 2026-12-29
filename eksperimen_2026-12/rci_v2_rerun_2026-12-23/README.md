# RCI* validity battery — re-run 2026-12-23 (RunPod 213.173.111.88)

Purpose: re-evaluate the three contested verdicts of `tab:hasil_validitas_rci`
(BAB_6 §6.1.5) with a larger episode count and two evaluation seeds.

Protocol
- command: `python3 scripts/eval_rci_v2.py --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt --episodes 40 --seed {7,11}`
- checkpoint: `checkpoints_acad11b/hmarl_full.pt` (seed 42, k_macro=6, k_sub=6) — the same
  artifact used in `eval_acad11b_n20.json` and the forced-macro arm of §6.1.7.
  The checkpoint behind the published battery (`checkpoints_full3m3/hmarl_full.pt`)
  no longer loads under the current code (`low.role_emb` missing, obs 165 vs 173),
  so it could not be reused.
- n per seed: 20 scored trained episodes (split-half reference from the other 20), 40 random
- scenario: `11_vs_11_easy_stochastic`, greedy, `EPISODE_MAX_STEPS`
- env: Ubuntu 22.04, python 3.10.12, torch 2.14.1+cpu, numpy 2.2.6, gfootball 2.10.2
  (sdist build patched `make -j 2`), 2 vCPU.

Results vs published battery (n=12 trained / 24 random, seed 7, old checkpoint)

| Kriteria | Terbit (12/24) | Re-run seed 7 (20/40) | Re-run seed 11 (20/40) | Verdict baru |
|---|---|---|---|---|
| V1 konstruk | 0,249 / −0,216 / 0,280 → gagal | 0,631 / 0,541 / 0,619 → lulus | 0,916 / 0,867 / 0,912 → gagal (r > 0,8) | gagal, bergantung seed |
| V2 diskriminasi | AUROC 0,885; p<0,001 | 0,986; p=0,0002 | 0,999; p=0,0002 | lulus, lebih kuat |
| V3 konsistensi | SB 0,515; CV 18,7% | SB 0,692; CV 20,3% | SB 0,628; CV 8,0% | gagal (SB < 0,8) |
| V4 manipulasi | d=1,05; p=0,019 → marginal | d=1,19; p=0,0006 | d=2,53; p=0,0002 | **lulus** (sebelumnya marginal) |
| V5 isi | konstruk | konstruk | konstruk | lulus (konstruk) |
| V6 bebas pakar | r=0,111 / 0,121 → lulus | −0,641 / −0,641 → gagal | −0,737 / −0,737 → gagal | **gagal** (sebelumnya lulus) |

Performance (matched protocol, same runs): trained GD/ep −10,85 (seed 7) dan −14,50
(seed 11) vs random −7,85 dan −8,23; nol gol pada kedua arm. Konsisten dengan
`eval_acad11b_n20.json` (−8,10 vs −7,35) dan §6.1.7.

Net: 3 lulus (isi-konstruk, diskriminasi, manipulasi), 3 gagal (konstruk, konsistensi
internal, bebas pakar). Sebelumnya 3 lulus / 2 gagal / 1 marginal.

Raw logs were /root/out on the pod; JSON only archived here.
