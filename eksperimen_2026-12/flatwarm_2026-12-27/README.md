# Arsip seed-7 rancangan utama + arm flat warm-start — 2026-12-27

Dua hal ditutup di sini.

1. **Seed 7 untuk rancangan utama** (`acad11b_s7`): argumen identik `acad11b` pada
   `scripts/ladder_curr2.sh`, hanya `--seed 7`. Baris utama Tabel 6.3 kini punya dua seed.
2. **Konfound pada perbandingan hierarki vs flat.** Arm `flat3m` yang dilaporkan
   (`eksperimen_2026-12/checkpoints_flat3m`, −10,70) dilatih **dari nol** 3M langkah, sedangkan
   `acad11b` (−8,10) di-warm-start dari `acad3b` (0,5M academy + 3M). Dua run `flatwarm_s42/s7`
   dilatih dengan `--flat --init-from acad3b`, argumen lain identik `acad11b`, sehingga
   perbandingan hierarki-vs-flat menjadi matched (titik awal, anggaran, seed, protokol eval).

## Run (scripts/pod_seed7.sh, scripts/pod_flatwarm.sh)

```bash
# acad11b_s7
python3 -u scripts/train_full.py --timesteps 3000000 \
  --scenario 11_vs_11_easy_stochastic --num-agents 11 --seed 7 \
  --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --lr 1e-4 \
  --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 --update-every 5 \
  --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt \
  --log-dir dumps_acad11b_s7 --model-dir checkpoints_acad11b_s7
# flatwarm_s42 / s7 : sama, tambah --flat dan ganti --seed
```

Evaluasi (`scripts/eval_full_compare.py --episodes 20 --seed 99 --modes learned,random`,
tambah `--flat` untuk arm flatwarm).

## Latihan (3M, 1000 episode)

| run | seed | init | flat | GF | GA | reward kuartal I–IV |
|---|---|---|---|---|---|---|
| `acad11b_s7` | 7 | acad3b | tidak | 1 | 10449 | −157.7; −117.0; −111.7; −113.9 |
| `flatwarm_s42` | 42 | acad3b | ya | 1 | 10564 | −154.3; −120.5; −113.5; −117.6 |
| `flatwarm_s7` | 7 | acad3b | ya | 3 | 11023 | −155.8; −128.0; −123.9; −119.9 |

Kedua arm flat mencatat `H_ent 0.00 M_ent 0.00` sepanjang run (kanal konteks mati).

## Evaluasi greedy (20 episode, seed 99)

| perlakuan | seed | GD/ep | GF | GA/ep | poss | ball_x | acak (run sama) |
|---|---|---|---|---|---|---|---|
| hierarki (warm) | 42 | −8.10 | 0 | 8.10 | 0.028 | −0.620 | −7.35 |
| hierarki (warm) | 7 | −14.85 | 3 | 15.00 | 0.124 | −0.168 | −8.35 |
| flat (warm) | 42 | −8.75 | 0 | 8.75 | 0.331 | −0.283 | −7.75 |
| flat (warm) | 7 | −9.10 | 15 | 9.85 | 0.250 | −0.104 | −8.60 |
| flat (dari nol, arsip lama) | 42 | −10.70 | 0 | 10.70 | 0.205 | −0.289 | −7.35 |

## Bacaan

- Dengan titik awal matched, keunggulan hierarki atas flat yang dilaporkan (2,6 gol) tidak
  bertahan: seed 42 hierarki unggul 0,65 gol, seed 7 flat unggul 5,75 gol. Rata-rata dua seed:
  hierarki −11,48, flat −8,93.
- Rentang antar-seed: hierarki 6,75 gol, flat 0,35 gol — arm hierarki jauh lebih tidak stabil.
- Tidak ada arm yang melewati aksi acak. Arm `flatwarm_s7` mencetak 15 gol/20 ep (0,75 gol/ep),
  keluaran serang terbesar dalam penelitian; seed 42 nol gol.
- Angka seed 42 hierarki diambil dari `eksperimen_2026-12/eval_acad11b_n20.json`.
