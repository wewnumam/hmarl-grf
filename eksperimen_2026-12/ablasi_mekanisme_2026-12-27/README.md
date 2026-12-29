# Arsip ablasi mekanisme — 2026-12-26/27 (pod 4 vCPU 185.226.156.228)

Dua pilihan desain yang sebelumnya belum diuji terpisah (lihat BAB_7 §Keterbatasan):
kebutuhan level tinggi dan terminasi *option* saat penguasaan bola berpindah.
Dijalankan oleh `scripts/pod_train.sh` (4 run paralel, `OMP_NUM_THREADS=1`), evaluasi
otomatis oleh `scripts/pod_post_eval.sh`.

## Run

Semua: `scripts/train_full.py`, `--timesteps 3000000 --scenario 11_vs_11_easy_stochastic
--num-agents 11 --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 --ent-high 0.05
--ent-mid 0.03 --ent-low 0.01 --update-every 5 --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt`

| arm | flag | seed | log | checkpoint |
|---|---|---|---|---|
| `consthigh_s42` | `--const-macro 0` | 42 | `run_consthigh_s42.log` | `checkpoints_consthigh_s42/` |
| `consthigh_s7` | `--const-macro 0` | 7 | `run_consthigh_s7.log` | `checkpoints_consthigh_s7/` |
| `noterm_s42` | `--no-termination` | 42 | `run_noterm_s42.log` | `checkpoints_noterm_s42/` |
| `noterm_s7` | `--no-termination` | 7 | `run_noterm_s7.log` | `checkpoints_noterm_s7/` |

`--const-macro` (ditambah 2026-12-26 di `scripts/train_full.py`) membekukan macro pada satu
indeks dan melewati pembaruan level tinggi; `H_ent 0.00` sepanjang run membuktikannya.

## Latihan (3M, 1000 episode)

| arm | GF | GA | GA/ep | reward kuartal I–IV |
|---|---|---|---|---|
| acad11b (acuan) | 0 | 10458 | 10.46 | −152.7; −115.0; −116.6; −116.5 |
| consthigh_s42 | 3 | 10357 | 10.36 | −151.6; −115.2; −115.0; −114.0 |
| consthigh_s7 | 0 | 10570 | 10.57 | −164.6; −112.7; −116.2; −112.9 |
| noterm_s42 | 4 | 10257 | 10.26 | −154.3; −116.6; −108.2; −111.8 |
| noterm_s7 | 0 | 10354 | 10.35 | −152.9; −116.7; −116.4; −110.1 |

## Evaluasi greedy (20 episode, seed 99, `scripts/eval_full_compare.py`)

`consthigh*` dievaluasi dengan `--macro-fixed 0` (level tinggi memang tidak dilatih).

| berkas | learned GD/ep | GF | GA/ep | poss | ball_x | random (run sama) |
|---|---|---|---|---|---|---|
| `eval_consthigh_s42_n20.json` | −16.25 | 0 | 16.25 | 0.137 | −0.398 | −7.35 |
| `eval_consthigh_s7_n20.json` | −13.20 | 0 | 13.20 | 0.675 | −0.561 | −8.15 |
| `eval_noterm_s42_n20.json` | −10.65 | 13 | 11.30 | 0.296 | −0.100 | −8.35 |
| `eval_noterm_s7_n20.json` | −14.70 | 1 | 14.75 | 0.162 | −0.224 | −8.00 |

Sapuan `--macro-fixed 0..5` pada `eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt`
(seed 99, 20 ep): −11.35, −11.60, −12.70, −8.75, −16.55, −9.90; terlatih bebas −8.10.
Konstanta terbaik berbeda dari seed evaluasi pertama di §6.1 (k=2, −6.55) → peringkat
antar-konstanta tidak stabil.

## Bacaan

- Tidak ada arm yang melewati aksi acak; membekukan level tinggi justru terburuk di kedua seed.
- Terminasi option mati: −10.65 / −14.70 (lebih buruk dari acuan −8.10), tetapi seed 42
  mencetak 13 gol/20 ep (0.65 gol/ep, ball_x −0.100) — keluaran menyerang terbaik penelitian
  ini; seed 7 hanya 1 gol → dilaporkan sebagai arah, bukan keunggulan.
- Kebutuhan level tinggi belum terbukti dan belum ditolak.
