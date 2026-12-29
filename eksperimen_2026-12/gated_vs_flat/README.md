# Sesi 2026-12-19 — hierarki vs ablasi flat, reward dan anggaran identik

Dua arm, satu-satunya perbedaan adalah ada/tidaknya konteks hierarkis. Network,
hyperparameter PPO, reward, skenario (11_vs_11_easy_stochastic), dan seed
pelatihan (42) sama; masing-masing 3,0 juta langkah, satu env per proses,
~8,5 jam per run di 2 vCPU.

| Arm | Perlakuan |
|---|---|
| `gated3m` | hierarki ON: `_ROLE_SUBGOAL` per peran (10 peran × 3 makro), sub-goal dikirim ke PPO |
| `flat3m_cfg` | ablasi flat: `--flat`, embedding sub-goal dinolkan → PPO tanpa konteks hierarkis |

Ini arm kontrol yang sebelumnya tidak ada. Tanpa arm flat, setiap perbandingan
HMARL vs baseline terkonfound oleh perbedaan reward (dicatat di header
`hmarl/ippo.py`).

## 1. Pelatihan (1000 episode, 3M langkah)

| | `gated3m` | `flat3m_cfg` |
|---|---|---|
| GF total | 1 | 0 |
| GA/ep (30 ep terakhir) | 11,1 | 9,2 |
| possession | 5,7% | 5,9% |
| ball_x rata-rata | −0,379 | −0,360 |
| entropi akhir | 2,240 | 2,322 |

Keduanya datar di level acak; tidak ada satu pun yang belajar menyerang dalam
3M langkah. Selisih antar-arm pada log pelatihan (GA 11,1 vs 9,2) berada di dalam
variasi antar-periode, jadi tidak bisa disimpulkan dari log ini.

## 2. Evaluasi greedy, protokol matched (n=30, seed 1234)

| Arm | GF | GA | GD/ep | possession | ball_x | percobaan umpan/ep |
|---|---|---|---|---|---|---|
| `gated3m` learned | 0 | 379 | **−12,63** | 19,2% | −0,356 | **56,8** |
| `flat3m_cfg` learned | 0 | 10 | **−0,33** | **72,9%** | −0,356 | 8,5 |
| random (gated run) | 0 | 256 | −8,53 | 3,7% | −0,354 | 26,3 |
| random (flat run) | 0 | 241 | −8,03 | 3,7% | −0,336 | 25,6 |

Verifikasi ulang arm flat dengan seed evaluasi berbeda (n=20, seed 777):
GF 0, GA 4, GD/ep −0,20, possession 88,6%, ball_x −0,234, umpan 7,5/ep.
Hasilnya bertahan, jadi bukan artefak satu seed.

## 3. Baterai mekanisme (3 episode, probe tiap 25 langkah)

| ukuran | `gated3m` | `flat3m_cfg` |
|---|---|---|
| sub-goal dipakai > 5% | 5/5 | 3/5 |
| makro dipakai > 5% | 3/3 | 2/3 |
| U2 diferensiasi sub-goal | 0,412 ✅ | 0,307 ✅ |
| JSD swap `g_M` | **3,89e-2** ✅ | 1,67e-4 ❌ |
| flip `g_M` | **34,1%** ✅ | **0,0%** ❌ |
| JSD swap `g_H` | 2,60e-3 ❌ | 1,11e-4 ❌ |
| flip `g_H` | **20,8%** ✅ | **0,0%** ❌ |
| U3_mid / U3_high | **LULUS** / gagal (JSD) | gagal / gagal |

## 4. Bacaan

1. **Konteks hierarkis akhirnya terbukti sampai ke aksi.** Pada model yang dilatih
   dengan gating per peran, menukar sub-goal mengubah distribusi aksi dengan
   JSD 3,89e-2 dan argmax flip 34,1% — melewati ambang U3 (0,01 / 10%) untuk
   pertama kali. Arm flat, dengan bobot dan reward yang sama kecuali kanal
   sub-goal, memberi 0,0% flip: efek ini bukan artefak pengukuran.

2. **Tetapi konteks hierarkis merugikan performa pada anggaran ini.** Arm flat
   kebobolan 0,33 gol/episode vs 12,63 pada arm hierarki (38× lebih sedikit), dan
   memegang bola 72,9% vs 19,2%. Keduanya tidak mencetak gol, jadi keunggulan
   flat murni di sisi bertahan/penguasaan.

3. **Mekanismenya adalah bias aksi, bukan kompetensi.** Arm hierarki melakukan
   56,8 percobaan umpan per episode (vs 8,5 pada flat; 26 pada acak) dan kehilangan
   bola; arm flat hampir tidak mengumpan dan menahan bola di area sendiri
   (ball_x −0,23…−0,36, sama seperti acak). Sub-goal BUILD_UP / WING_ATTACK
   mendorong aksi umpan yang tidak bisa dieksekusi kebijakan level rendah,
   sehingga konteks menambah biaya tanpa menambah hasil.

4. Untuk rumusan masalah, ini jawaban komparatif pertama yang terkontrol: pada
   3M langkah, reward identik, **pemberian konteks sub-tujuan memperburuk hasil
   dibanding tanpa konteks**. Bukan karena hierarki tidak sampai ke aksi (sudah
   dibuktikan sampai), melainkan karena aksi yang didorong belum terampil.

## 5. Batasan

- Satu seed pelatihan per arm; evaluasi 30 episode (seed 1234) + 20 episode
  (seed 777) untuk arm flat. Arm hierarki belum diverifikasi pada seed evaluasi
  kedua.
- Skenario easy saja, bot bawaan θ=0,05; tidak digeneralisasi ke medium/hard.
- "Penguasaan bola" di sini berarti menahan bola di area sendiri tanpa progresi:
  ball_x negatif dan GF 0 pada kedua arm, jadi tidak boleh disebut koordinasi
  menyerang.
- Anggaran 3M = 0,6% acuan literatur; tidak ada klaim konvergensi.

## 6. Berkas

| Berkas | Isi |
|---|---|
| `dumps_gated3m/`, `dumps_flat3m_cfg/` | log pelatihan per episode (1000 ep) |
| `checkpoints_gated3m/`, `checkpoints_flat3m_cfg/` | checkpoint akhir 3M |
| `run_gated3m.log`, `run_flat3m_cfg.log` | stdout pelatihan |
| `eval_gated3m.json`, `eval_flat3m_cfg.json` | eval matched n=30 (learned + random) |
| `eval_flat3m_seed777.json` | verifikasi arm flat, n=20, seed evaluasi 777 |
| `eval_mech_gated3m.json`, `eval_mech_flat3m.json` | baterai mekanisme U1/U2/U3 |
| `eval_*.log` | stdout tiap evaluasi |
| `post_gated.sh`, `post_gated.out` | urutan evaluasi yang dijalankan |

Reproduksi:

```bash
PYTHONPATH=. python3 scripts/train.py --timesteps 3000000 \
  --scenario 11_vs_11_easy_stochastic --log-dir dumps_gated3m \
  --model-dir checkpoints_gated3m --seed 42
PYTHONPATH=. python3 scripts/train.py --timesteps 3000000 \
  --scenario 11_vs_11_easy_stochastic --flat --log-dir dumps_flat3m_cfg \
  --model-dir checkpoints_flat3m_cfg --seed 42
```
