# Protokol Tabel 6.4 + metrik koordinasi online — 2026-12-29

Pod `root@185.226.156.236 -p 29354` (4 vCPU), `scripts/pod_install.sh`, lalu
`scripts/pod_evalcoord.sh`: 5 arm × 3 seed evaluasi (99/100/101) × 20 episode,
`--modes learned,random`, lingkungan disemai, greedy. Total ~70 menit (4 job
paralel, ~13–15 menit per gelombang).

Perubahan kode: `scripts/eval_full_compare.py` kini menghitung metrik koordinasi
online per langkah (tanpa dump) dan menyimpan `per_episode` untuk semua kunci.
Kunci hitungan (`shots`, `slides`, `sub_switches`) pada run ini masih versi lama
yang salah hitung (shots/slides dihitung untuk semua agen, `sub_switches` =
jumlah blok, bukan pergantian); jangan dikutip. Sudah diperbaiki di kode lokal.

## Hasil utama (60 episode per arm, rata-rata; GD cocok dengan arsip)

| arm | GD/ep | poss | ball_x |
|---|---|---|---|
| acak | −8,20 ± 0,54 | 4,1% | −0,35 |
| hierarki s42 | −12,20 ± 1,43 | 2,7% | −0,51 |
| hierarki s7 | −12,47 ± 0,87 | 16,7% | −0,22 |
| flat warm s42 | −10,12 ± 0,62 | 31,1% | −0,28 |
| flat warm s7 | −9,95 ± 0,68 | 26,0% | −0,06 |
| flat dari nol | −17,15 ± 1,38 | 16,7% | −0,24 |

## Metrik koordinasi (rata-rata per episode; `summary_ci_coord.json`)

| arm | spacing (m) | min spasi | spread_x | centroid–bola | pemain di separuh lawan | sepertiga lawan | dekat bola (<10m) | modal share | aksi sama 11 agen | entropi aksi | sub-goal sama | umpan coba / sukses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acak | 28,14 | 4,33 | 16,35 | 20,86 | 1,42 | 0,16 | 1,51 | 0,21 | 0,00 | 2,98 | – | 19,6 / 1,4 |
| hierarki s42 | 24,07 | 3,84 | 11,78 | 25,45 | 0,26 | 0,02 | 0,83 | 0,90 | 0,62 | 0,32 | 0,97 | 0,2 / 0,0 |
| hierarki s7 | 31,09 | 4,09 | 18,79 | 28,56 | 3,08 | 1,22 | 1,14 | 0,81 | 0,39 | 0,61 | 0,94 | 147,9 / 20,2 |
| flat warm s42 | 29,14 | 4,41 | 17,89 | 23,30 | 3,38 | 0,89 | 1,48 | 0,86 | 0,41 | 0,49 | – | 419,3 / 4,4 |
| flat warm s7 | 28,71 | 5,16 | 17,52 | 25,87 | 5,39 | 2,91 | 1,46 | 0,91 | 0,66 | 0,27 | – | 10,8 / 0,3 |
| flat dari nol | 28,21 | 3,81 | 17,03 | 32,39 | 1,18 | 0,21 | 0,83 | 0,89 | 0,47 | 0,35 | – | 246,4 / 22,4 |

Bacaan singkat: hierarki s42 mempertahankan bentuk paling rapat (spacing 24 m,
spread_x 11,8 m) dan sinkron (modal share 0,90; entropi aksi 0,32) tetapi hampir
tidak pernah keluar dari separuh sendiri (0,26 pemain) — koordinasi gerak tanpa
penetrasi. Hierarki s7 lebih longgar dan berani naik (3,08 pemain) dengan 148
umpan (20 sukses, 13,6%). Flat memegang bola lebih lama tetapi rasio umpan sukses
rendah (s42: 4/419; s7: 0,3/10,8) dan penguasaan tidak menjadi ancaman konsisten.
Acak acak merata (entropi 2,98), spacing mirip flat.

Data mentah: `eval_coord/<arm>_s<seed>.json` (per episode, semua kunci),
ringkasan: `summary_ci_coord.json`.

## Run ulang lengkap (eval_coord2/, `scripts/pod_evalcoord2.sh`, 2026-12-29)

Protokol sama (5 arm × 3 seed × 20 ep), kode `eval_full_compare.py` dengan semua
kandidat metrik; selesai 03:18 UTC (~70 mnt). GD identik dengan arsip. Ringkasan:
`summary_ci_coord2.json`. Hitungan `shots`, `slides`, `sub_switches`, `rec_*` valid
di run ini (hanya agen pemilik bola; pergantian sub-goal nyata).

| arm | hull m² | centroid dx m | form_dev m | min bola m | spacing | spread_x | separuh lawan | sepertiga lawan | poss separuh lawan | poss sepertiga lawan | modal | aksi sama | entropi aksi | sub sama | entropi sub | sub ganti | blok len | umpan coba/sukses | tembakan | sliding | rec event | rec langkah |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acak | 1530 | +0,2 | 30,1 | 7,4 | 28,1 | 16,4 | 1,42 | 0,16 | 0,01 | 0,00 | 0,21 | 0,00 | 2,98 | – | – | – | – | 19,6 / 1,4 | 7,1 | 6,4 | 25,8 | 107 |
| hierarki s42 | 1056 | −8,6 | 41,0 | 10,9 | 24,1 | 11,8 | 0,26 | 0,02 | 0,00 | 0,00 | 0,90 | 0,62 | 0,32 | 0,97 | 0,09 | 150,7 | 6,5 | 0,2 / 0,0 | 3,7 | 0,0 | 5,5 | 237 |
| hierarki s7 | 1819 | −5,3 | 35,9 | 11,3 | 31,1 | 18,8 | 3,08 | 1,22 | 0,06 | 0,00 | 0,81 | 0,39 | 0,61 | 0,94 | 0,17 | 168,1 | 3,7 | 147,9 / 20,2 | 32,9 | 0,0 | 41,4 | 60 |
| flat warm s42 | 1580 | +3,1 | 38,0 | 7,8 | 29,1 | 17,9 | 3,38 | 0,89 | 0,12 | 0,02 | 0,86 | 0,41 | 0,49 | – | – | – | – | 419,3 / 4,4 | 33,0 | 0,0 | 45,8 | 43 |
| flat warm s7 | 1629 | +5,0 | 40,5 | 10,3 | 28,7 | 17,5 | 5,39 | 2,91 | 0,21 | 0,10 | 0,91 | 0,66 | 0,27 | – | – | – | – | 10,8 / 0,3 | 3,7 | 0,0 | 29,8 | 73 |
| flat dari nol | 1422 | −10,5 | 34,5 | 13,9 | 28,2 | 17,0 | 1,18 | 0,21 | 0,03 | 0,00 | 0,89 | 0,47 | 0,35 | – | – | – | – | 246,4 / 22,4 | 0,0 | 0,0 | 34,7 | 70 |

Bacaan: hierarki s42 mempertahankan bentuk paling rapat (hull 1.056 m² vs flat
1.580–1.629; centroid 8,6 m di belakang bola) dan sinkron (modal 0,90) tetapi
hampir tak menyeberang (poss separuh lawan 0,00). Hierarki s7 paling longgar
(hull 1.819) dan menyerang sampai sepertiga lawan; penguasaan di sepertiga lawan
tetap 0,00 (flat s7 0,10; flat s42 0,02). Umpan sukses hierarki s7 13,6%; flat
s42 1,0%. Pemulihan bola setelah turnover hierarki s7 60 langkah (flat 43–73;
hierarki s42 237 langkah, event hanya 5,5/ep). Sub-goal hierarki berganti ~151–168
kali/ep dengan blok 3,7–6,5 keputusan, entropi antaragen rendah 0,09–0,17 bit.

## Tabel 6.15 (h_fixed) disetarakan 60 episode — 2026-12-29

Sapuan makro k=0..5 dan policy terlatih diambil dari `../evalreplikasi_2026-12-27/eval_rep2/`
(60 ep, sudah ada). Baris inisialisasi acak dievaluasi ulang di pod dengan
`scripts/pod_eval_init42.sh` (60 ep, bobot `--init-seed 42` tetap, seed evaluasi
99/100/101): GD −11,28 ± 0,45; GA 11,28; penguasaan 48,0%; ball_x −0,53;
aksi modal 1,00, aksi sama 1,00, entropi 0,00. JSON di `eval_coord_init42/`, log
di `eval_coord_init42_logs/`. Angka lama −6,05 (44 gol, 20 ep) tidak berulang.

## Faktorial 2x2 60 episode — 2026-12-30

10 checkpoint faktorial (lama, `hmarl_model.pt`) dievaluasi ulang dengan `scripts/eval_compare.py`
yang kini memakai seed lingkungan dan metrik koordinasi yang sama: 3 seed evaluasi x 20 ep per
checkpoint. JSON di `eval_coord_fact/`, log di `eval_coord_fact_logs/`, ringkasan
`summary_fact_60ep.json`.

| sel | S42 | S7 | S3 | rerata |
|---|---|---|---|---|
| Hierarki, tanpa checkpoint | −14,37 ± 0,87 | −11,03 ± 0,58 | −6,12 ± 0,66 | −10,51 |
| Flat, tanpa checkpoint | −0,52 ± 0,41 | −0,32 ± 0,16 | −9,97 ± 0,72 | −3,60 |
| Hierarki, dengan checkpoint | −7,78 ± 0,71 | −9,55 ± 0,46 | tidak dijalankan | −8,67 |
| Flat, dengan checkpoint | −18,67 ± 1,35 | −0,30 ± 0,16 | tidak dijalankan | −9,48 |

Random 60 ep: −8,20 ± 0,55. Nilai GA/penguasaan seed 42 (untuk tabel mekanisme):
14,37/16,0%; 0,52/86,4%; 8,10/9,7%; 18,67/13,1%.
