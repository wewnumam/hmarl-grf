# Sesi 2026-12-18 — konfigurasi setara Kurach et al. (2020), 3M step

Host: RunPod CPU `185.226.157.248:26474`, 4 vCPU / 8 GB cgroup, tanpa GPU,
gfootball 2.10.2 + torch 2.3.1+cpu, satu env per run.

## Pertanyaan yang diuji

Apakah performa HMARL yang tidak signifikan di 11v11 (run 3M 2026-10-24)
disebabkan keterbatasan anggaran 3M, atau oleh faktor lain: reward tidak
berbatas, gamma, entropi, ukuran minibatch, dekomposisi peran?

## Perubahan konfigurasi (satu bundle, sebelum run)

| Komponen | Lama | Baru | Sumber |
|---|---|---|---|
| `GAMMA` | 1.0 | 0.997 | Kurach et al. 2020, PPO best-scoring |
| `LEARNING_RATE` | 3e-4 | 1.2e-4 | idem (1.19e-4) |
| `ENT_COEF` | 0.015 | 0.003 | idem (0.00155 / 0.003) |
| `CLIP_RANGE` | 0.2 | 0.1 | idem (0.08–0.115) |
| `MINIBATCH_SIZE` | 64 | 2048 | idem |
| `NUM_EPOCHS` | 4 | 2 | idem |
| goal / concede | +25 / −7.5 | +1 / −1 | SCORING murni |
| `GAME_WIN` / `GAME_LOSE` | +30 / −15 | 0 | menghapus insentif "jangan kebobolan" |
| total shaping | ~8 goal/episode | ≤1,3 goal/episode | anggaran CHECKPOINT paper |

Rasional γ: pada γ=1 semua potential-based shaping (progresi bola, formasi per
agen) telescoping menjadi bonus terminal, sehingga bukan lagi sinyal per-step.

Verifikasi anggaran reward: `scripts/check_reward_budget.py` → total ceiling
+1,300 (130% satu gol), assert `< 2 goal`.

Dibatalkan: representasi SMM stacked + CNN. Conv 2 lapis pada 72×96×4 untuk
11 agen × 3000 langkah ≈ 1,3 TFLOP per update episode di CPU 4 core →
~20 langkah/s, tidak terjangkau.

## Run

| tag | skenario | step | inisialisasi | hasil |
|---|---|---|---|---|
| `fix2_easy` | `11_vs_11_easy_stochastic` | 3M (dihentikan 350 ep) | from scratch | GF 0, entropi 2,32, KL ~0 |
| `fix2_med` | `11_vs_11_stochastic` | 3M penuh (1000 ep) | from scratch | GF kuartil 1/0/0/0, entropi 2,35 |
| `curr1_rt` | `academy_run_to_score` (1 aktor) | 400k | from scratch | GF 1/30 ep, entropi 2,22 |
| `curr2_3v1` | `academy_3_vs_1_with_keeper` (3 aktor) | 1M | warm start curr1 | entropi 2,36 → 1,64, GF 1/30 ep |
| `curr3_11v11` | `11_vs_11_easy_stochastic` | 3M | warm start curr2 | GF kuartil **18, 4, 0, 0**, entropi 1,07 → 2,30 |

## Eval matched 30 episode (greedy, bot sesuai skenario)

`fix2_med`, `11_vs_11_stochastic` (bot medium):

| mode | GF | GA | GD | GD/ep | GA/ep | possession | pass/ep |
|---|---|---|---|---|---|---|---|
| learned | 0 | 100 | −100 | −3,33 | 3,33 | 29,1% | 0,07 |
| random | 0 | 265 | −265 | −8,83 | 8,83 | 3,0% | 0,37 |

`curr3_11v11`, `11_vs_11_easy_stochastic` (bot easy):

| mode | GF | GA | GD | GD/ep | GA/ep | possession | pass/ep |
|---|---|---|---|---|---|---|---|
| learned | 11 | 300 | −289 | −9,63 | 10,00 | 9,9% | 2,30 |
| random | 0 | 233 | −233 | −7,77 | 7,77 | 4,4% | 0,50 |

## Bacaan

1. Config Kurach-parity tidak menghasilkan lompatan di 11v11 pada 3M. Yang
   berubah hanya komposisi: kebobolan turun ~2,7× vs random dan possession 29%
   vs 3%, tetapi gol tetap 0. Rasio learned/random 0,38 vs 0,30 pada run 3M
   lama — orde yang sama.
2. Kurikulum 1 → 3 → 11 memindahkan masalah, bukan menyelesaikannya. Warm start
   membawa kebijakan tajam (entropi 1,07) dan menghasilkan 18 gol di kuartal
   pertama, lalu habis dan entropi kembali ke 2,30. Endpoint-nya mencetak 11 gol
   dalam 30 game tetapi kebobolan lebih banyak dari random (GD −289 vs −233).
3. Eval greedy jauh lebih baik dari log training (GA 3,3 vs 10 per episode,
   possession 29% vs 5%), jadi sebagian kemacetan di log adalah eksplorasi,
   bukan ketidakmampuan.
4. Klaim "anggaran 3M penyebabnya" tidak terbukti sebagai satu-satunya sebab:
   perbaikan config + reward tidak mengubah apa pun, sementara kurikulum sempat
   menghasilkan gol. Selisih yang relevan dengan paper adalah 20M (PPO easy)
   sampai 500M (IMPALA medium/hard), bukan 3M vs 10M.

## Bug yang ditemukan dan diperbaiki selama pengujian

1. `hmarl/env.py::create_raw_env` — skenario academy mengembalikan tuple 4
   (API gym lama) sehingga `gym 0.26 Wrapper.step` gagal unpuck 5 nilai.
   Diperbaiki dengan `_patch_grf_env`.
2. `hmarl/reward.py` — penalti posisi kiper di-key pada indeks pemain 0, jadi di
   academy (satu pemain dikendalikan = indeks 0) setiap lari ke depan dihukum
   dan agent belajar diam. Sekarang bersyarat `num_agents >= 11` dan
   `get_player_role(...) == ROLE_GK`.
3. `hmarl/reward.py` — bonus umpan dipindah ke progressive pass saja dan
   dibatasi `PASS_BONUS_CAP = 0.2` per episode.
4. `scripts/train.py` — ditambah `--init-from` (warm start bobot saja; penghitung
   langkah mulai dari nol, jadi leg 3M = 3M tambahan) dan skenario
   `academy_run_to_score`.

## Uji validitas diskriminatif RCI (`eval_rci_discrimination.json`)

`scripts/rci_discrimination.py`, skenario `11_vs_11_stochastic`, n=30 episode per arm,
oracle RCI identik di semua arm. Kriteria ditetapkan sebelum run: H1 `rci_cat(formation) >
rci_cat(random)` p<0.05; H2 Cliff's delta ≥ 0,5.

| arm | RCI_cat [95% CI] | RCI_strict | RCI_nomove | FAI | GD/ep |
|---|---|---|---|---|---|
| formation (slot-walker, independen dari oracle) | 0,904 [0,901; 0,907] | 0,068 | **0,000** | 0,757 | −2,20 |
| random | 0,463 [0,462; 0,464] | 0,053 | 0,013 | 0,820 | −8,57 |
| expert (oracle itu sendiri — sirkular) | 1,000 | 1,000 | 0,055 | 0,823 | −3,23 |
| learned (`fix2_med`) | 0,884 [0,868; 0,901] | 0,005 | 0,003 | 0,850 | −2,20 |

Perbandingan terhadap random: formation diff +0,441 (p=1,5e-11, cliff +1,00),
learned +0,421 (p=1,5e-11, cliff +1,00), expert +0,537 (p=6,1e-13). **H1 dan H2 lulus.**

Temuan yang membatasi klaim:
1. Seluruh daya diskriminasi berasal dari kanal gerak. `RCI_nomove` (kanal yang membawa
   informasi peran) ≈ 0 di **semua** arm (0,000–0,055), jadi tidak ada arm yang memperoleh
   kredit pada aksi non-gerak. Klaim yang sah: "konsistensi gerak relatif terhadap peran",
   bukan "koherensi aksi taktis".
2. FAI gagal diskriminasi dan arahnya terbalik: tim formation 0,757 < random 0,820, dan
   `learned` paling tinggi (0,850) padahal GF 0. FAI tidak mengukur kualitas koordinasi.
3. Oracle rule-based bermain lebih buruk daripada slot-walker sederhana (GD −3,23 vs −2,20),
   sehingga oracle yang dipakai RCI bukan acuan koordinasi yang baik — argumen validitas isi
   melemah, bukan menguat.

## Baterai mekanisme hierarki (`eval_mechanism_*.json`)

`scripts/mechanism_battery.py`, 3 episode per checkpoint, probe every 25 langkah,
threshold ditetapkan sebelum run: U1 ≥4 sub-goal dan ≥2 makro dipakai >5%;
U2 entropi diferensiasi sub-goal per timestep ≥0,30; U3 JSD ≥0,01 **dan**
argmax flip ≥10% saat `g_M` / `g_H` ditukar pada state beku.

| ukuran | `fix2_med` (from scratch) | `curr3_11v11` (kurikulum) |
|---|---|---|
| sub-goal dipakai >5% | 4 / 5 | 4 / 5 |
| makro dipakai >5% | 2 / 3 | 2 / 3 |
| entropi penggunaan sub-goal | 0,877 | 0,734 |
| **U2** diferensiasi per timestep | 0,411 (**lulus**) | 0,496 (**lulus**) |
| **U3** JSD swap `g_M` | 1,8e-4 | 5,6e-3 |
| **U3** flip `g_M` | 0,8% | **38,8%** |
| **U3** JSD swap `g_H` | 7,6e-5 | 1,6e-4 |
| **U3** flip `g_H` | 0,0% | 8,2% |
| U1 / U2 / U3_mid / U3_high | lulus / lulus / **gagal** / **gagal** | lulus / lulus / **gagal** / **gagal** |

Bacaan:
1. Level menengah benar-benar dipakai dan terdeferensiasi (U1, U2 lulus di kedua
   checkpoint) — hierarki bukan dekorasi pada sisi *pemilihan* sub-goal.
2. Pengaruh kausalnya lemah dan tidak merata: model from-scratch hampir tidak
   merespons sub-goal (flip 0,8%), model kurikulum merespons kuat (38,8% flip)
   tetapi perubahan distribusinya masih di bawah ambang JSD 0,01 (5,6e-3).
   Artinya sub-goal menggeser aksi argmax tanpa mengubah keyakinan kebijakan secara
   berarti — pengaruh permukaan, bukan pengaruh terarah.
3. Level makro hampir tidak mengubah aksi sama sekali (JSD ≈1e-4, flip ≤8,2%),
   karena aturan mid-level sebagian besar mengabaikan strategi makro. Untuk klaim
   "strategi tim" pada judul, ini titik terlemah arsitektur.

Setelah itu gating mid-level diganti tabel per peran (`_ROLE_SUBGOAL`) dan baterai
diulang tanpa melatih ulang bobot: `eval_mechanism_*_v2.json` (tabel per kelompok,
U2 jatuh ke 0,18) dan `eval_mechanism_*_v3.json` (tabel per peran, final). Ringkasan
dan angkanya ada di `docs/TEMUAN_2026-12-18.md` §Temuan 3b.

## Isi folder

- `dumps_*/training_log.json` — log per episode + hyperparameter + observasi
- `checkpoints_*/hmarl_model.pt` — checkpoint akhir tiap leg
- `run_*.log` — stdout training
- `ladder_curr.log` — START/DONE tiap leg
- `eval_*.json`, `eval_*.log` — protokol eval matched
- `eval_rci_v2_discrimination.json` / `eval_rci_v2_disc.log` — uji diskriminasi RCI v2
  (acuan tetap: formation & expert, plus kontrol self-fit), n=30 episode per arm
- `eval_full4_battery.json` / `.log` + `eval_full3m3_probe.log` — baterai yang sama pada
  checkpoint **full-learned**: `full4` dapat dimuat, `full3m3` (sumber angka BAB VI)
  gagal dimuat (`low.role_emb.weight` hilang, critic 165 vs 173). Lihat
  `docs/TEMUAN_2026-12-18.md` §Temuan 6

Catatan: run 3M 2026-10-24 (`../dumps_3m/`) memakai config lama dan tidak boleh
dicampur dengan angka di sini.
