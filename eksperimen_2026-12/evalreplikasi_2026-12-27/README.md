# Replikasi evaluasi greedy — 2026-12-27 (protokol 60 episode, lingkungan disemai)

Alasan: `scripts/eval_full_compare.py` tidak menyemai keadaan awal lingkungan (GRF reset memakai
`np.random` global), sehingga setiap penilaian menarik 20 episode berbeda. Dengan simpangan
antar-episode 3,4–5,7 gol, satu pengambilan 20 episode membawa IK 95% ±2–3 gol — cukup untuk
membalik urutan antar-arm (hierarki terlihat −8,10 lalu −14,85 pada dua pengambilan).

Perubahan kode (`scripts/eval_full_compare.py`): `set_seed(args.seed)` sebelum `create_raw_env`
+ keluaran `per_episode` (`gd`, `ga`, `gf`). Seed evaluasi 99/100/101 kini dapat diulang, dan
baseline acak identik antar-arm pada seed yang sama (−8,20 ± 0,55 untuk 60 episode).

## Run (`scripts/pod_evalrep.sh`, 5 arm × 3 seed evaluasi × 20 episode)

| arm | checkpoint | flag |
|---|---|---|
| `acad11b` | `eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt` | – |
| `acad11b_s7` | `checkpoints_acad11b_s7/hmarl_full.pt` | – |
| `flatwarm_s42` | `checkpoints_flatwarm_s42/hmarl_full.pt` | `--flat` |
| `flatwarm_s7` | `checkpoints_flatwarm_s7/hmarl_full.pt` | `--flat` |
| `flat3m` | `eksperimen_2026-12/checkpoints_flat3m/hmarl_full.pt` | `--flat` |

Perintah per sel: `eval_full_compare.py --checkpoint <ck> --episodes 20 --seed <99|100|101>
--modes learned,random [--flat] --out eval_rep/<arm>_s<seed>.json`

## Hasil (60 episode per arm; rata-rata ± IK 95% dari sebaran antar-episode)

| arm | GD/ep | IK 95% | sd | GF | GA | GA/ep | poss |
|---|---|---|---|---|---|---|---|
| acak (60 ep) | −8,20 | ±0,55 | 2,11 | 0 | 492 | 8,20 | 4,1% |
| hierarki seed 42 | −12,20 | ±1,46 | 5,65 | 0 | 732 | 12,20 | 2,7% |
| hierarki seed 7 | −12,47 | ±0,89 | 3,43 | 0 | 748 | 12,47 | 16,7% |
| flat warm seed 42 | −10,12 | ±0,63 | 2,44 | 0 | 607 | 10,12 | 31,1% |
| flat warm seed 7 | −9,95 | ±0,69 | 2,69 | 27 | 624 | 10,40 | 26,0% |
| flat dari nol (arsip) | −17,15 | ±1,41 | 5,44 | 0 | 1029 | 17,15 | 16,7% |

Per-seed (99/100/101): hierarki s42 −9,85/−14,30/−12,45; hierarki s7 −8,80/−14,65/−13,95;
flatwarm s42 −8,95/−11,25/−10,15; flatwarm s7 −9,35/−9,90/−10,60; flat3m −11,20/−20,15/−20,10.
Ringkasan JSON: `summary_ci.json`.

## Bacaan

- Tidak ada arm yang melewati acak. Dengan titik awal sama, flat lebih baik 2,1–2,5 gol dan
  IK tidak tumpang tindih; rata-rata dua seed pelatihan: hierarki −12,34, flat −10,03.
- Selisih antar-seed pelatihan kecil setelah evaluasi direplikasi (0,27 hierarki; 0,17 flat);
  ayunan −8,10 vs −14,85 pada satu pengambilan 20 episode adalah derau antar-episode.
- Flat dari nol −17,15 ± 1,41 → titik awal kurikulum menolong kedua arm.
- IPPO (−13,10) dan MAPPO (−14,95) dari satu pengambilan 20 episode → tidak dapat dipisahkan
  dari hierarki. Ablasi mekanisme dan sapuan level tinggi juga masih satu pengambilan 20 episode
  (IK ±2–3 gol), dilaporkan sebagai arah.

## Bagian 2: ablasi mekanisme + sapuan strategi beku (eval_rep2/, pod_evalrep2.sh)

Protokol sama (3 seed evaluasi x 20 ep, lingkungan disemai). Arm `consthigh*` dievaluasi
dengan `--macro-fixed 0`; sapuan `macro0..5` memakai `checkpoints_acad11b` dengan `--macro-fixed k`.

| perlakuan | GD/ep | IK 95% | GF | GA | poss |
|---|---|---|---|---|---|
| level tinggi konstan s42 | −15,23 | ±0,83 | 0 | 914 | 12,6% |
| level tinggi konstan s7 | −11,00 | ±1,35 | 0 | 660 | 64,1% |
| terminasi option mati s42 | −10,10 | ±0,78 | 46 | 652 | 29,7% |
| terminasi option mati s7 | −12,78 | ±1,39 | 3 | 770 | 14,1% |
| acak | −8,20 | ±0,55 | 0 | 492 | 4,1% |

Sapuan `macro k=0..5` pada acad11b: −11,47 ±1,60; −11,48 ±1,76; −11,82 ±1,70; −11,70 ±1,70;
−14,75 ±1,41; −11,70 ±1,48. Terlatih bebas −12,20 ±1,46. Semua IK tumpang tindih kecuali k=4.
`summary_ci_rep2.json` memuat rincian per seed.
