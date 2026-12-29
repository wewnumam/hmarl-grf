# IPPO + MAPPO 3M langkah dan evaluasi 60 episode — 2026-12-29

Pelatihan ulang di pod `185.226.156.236:29354` (`scripts/ladder_equal.sh`, 2 lane paralel,
`OMP_NUM_THREADS=1`): IPPO seed 42 dan MAPPO seed 7 selesai 10:47 dan 11:24 UTC
(7j 08m dan 7j 45m untuk 3.000.000 langkah). Artefak: `dumps_eq_ippo_s42/`,
`dumps_eq_mappo_s7/`, log `run_eq_*.log`, `ladder.log`. Lane 2 (MAPPO s42, IPPO s7)
masih berjalan saat arsip ini dibuat.

Evaluasi protokol identik (`scripts/eval_baseline_equal.py`, kini memakai metrik
koordinasi yang sama dengan `eval_full_compare.py`): 3 seed evaluasi (99, 100, 101)
× 20 episode, lingkungan diberi seed, greedy + mask legal. JSON di
`../eval_koordinasi_2026-12-29/eval_coord_base/`; ringkasan ditambahkan ke
`../eval_koordinasi_2026-12-29/summary_ci_coord2.json` sebagai `ippo_s42/learned`
dan `mappo_s7/learned`.

## Hasil (60 episode)

| arm | seed latih | GD/ep (IK 95%) | per seed eval 99/100/101 | poss | ball_x | spasi m | hull m² | aksi modal | aksi sama | entropi aksi | umpan coba/sukses |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IPPO | 42 | −10,62 ± 0,95 | −7,25 / −11,75 / −12,85 | 36,2% | −0,36 | 26,5 | 1.275 | 0,99 | 0,96 | 0,03 | 98,0 / 0,4 |
| MAPPO | 7 | −12,77 ± 0,67 | −10,65 / −13,85 / −13,80 | 32,4% | −0,29 | 26,2 | 1.201 | 1,00 | 1,00 | 0,00 | 970,5 / 53,9 |

Kedua baseline hampir seragam sepanjang episode (aksi modal 0,99–1,00; entropi
aksi 0,00–0,03): kolaps ke satu aksi, cocok dengan RCI mentah MAPPO 0,970 pada
Tabel 6.6 naskah. Laju umpan sukses MAPPO 5,6% (53,9/970,5); IPPO 0,4%.
Keduanya berada di dalam kisaran hierarki dan IK tumpang tindih dengan hierarki.

## Lane 2 selesai (2026-12-29 19:52 UTC) dan evaluasi 60 ep

IPPO s7 selesai 19:21 UTC (28.633 s), MAPPO s42 selesai 19:52 UTC. Eval 60 ep
(seed 99/100/101) selesai 21:43 UTC; JSON di `../eval_koordinasi_2026-12-29/eval_coord_base/`.

| arm | seed latih | GD/ep (IK 95%) | poss | ball_x | spasi | hull | aksi modal | aksi sama | entropi | umpan coba/sukses |
|---|---|---|---|---|---|---|---|---|---|---|
| IPPO | 42 | −10,62 ± 0,95 | 36,2% | −0,36 | 26,5 | 1.275 | 0,99 | 0,96 | 0,03 | 98,0 / 0,4 |
| IPPO | 7 | −14,35 ± 0,87 | 28,6% | −0,32 | 25,6 | 1.119 | 0,99 | 0,94 | 0,04 | 710,7 / 60,3 |
| MAPPO | 42 | −9,60 ± 0,53 | 41,5% | +0,16 | 30,4 | 1.686 | 0,93 | 0,76 | 0,20 | 1.112,8 / 1,1 |
| MAPPO | 7 | −12,77 ± 0,67 | 32,4% | −0,29 | 26,2 | 1.201 | 1,00 | 1,00 | 0,00 | 970,5 / 53,9 |

Rata-rata dua seed: IPPO −12,49, MAPPO −11,19 (hierarki −12,34; flat warm −10,03;
acak −8,20 ± 0,55). MAPPO seed 42 arm terlatih terbaik (−9,60) dan satu-satunya
dengan ball_x positif, tetap belum melewati acak. IPPO/MAPPO dilatih dari nol
tanpa warm start kurikulum, jadi sebanding dengan flat-dari-nol.
