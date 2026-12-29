# HMARL-GRF

Hierarchical Multi-Agent Reinforcement Learning untuk Google Research Football
(`11_vs_11_*`, 11 agen, 19 aksi diskret), dengan metrik **Role Coherence Index
(RCI\*)** yang bebas expert policy.

Rancangan utama saat ini: **tiga level dilatih penuh dengan PPO** (High → Mid →
Low, clock FeUdal, critic tersentralisasi) — bukan lagi High/Mid berbasis aturan.
Pipeline aturan lama beserta baseline flat (IPPO/MAPPO) masih ada di repo
sebagai arsip dan untuk perbandingan.

- Desain lengkap: `docs/FULL_HMARL_DESIGN.md`
- Hasil & temuan: `docs/HASIL_EKSPERIMEN.md`, `docs/TEMUAN_2026-12-18.md`
- Reproduksi: `docs/reproducibility.md`
- Arsip semua run 2026-12: `eksperimen_2026-12/` (tiap folder punya README)

---

## Status penelitian (2026-12-28)

### Yang sudah berdiri

| Item | Hasil | Sumber |
|---|---|---|
| Arsitektur 3 level dilatih penuh | Implementasi + pelatihan 3M langkah (2 seed) berjalan | `hmarl/full_hmarl.py`, `scripts/train_full.py` |
| Reward berujukan | `r = r_GRF(scoring+checkpoints) + w·Δx_bola` (potential-based, Ng dkk. 1999); assert anggaran ≤ 2 goal/ep | `scripts/train_full.py`, `scripts/check_reward_budget.py` |
| Evaluasi greedy terulang | 60 episode/arm (3 seed eval × 20), lingkungan disemai, IK 95% | `eksperimen_2026-12/evalreplikasi_2026-12-27/` |
| Validitas RCI\* | 4/6 kriteria pada kedua seed (n=200, acuan lintas-seed) | `eksperimen_2026-12/rci_crossref_2026-12-26/` |
| Mekanisme hierarki | Kanal sub-goal menggerakkan aksi (JSD/flip); level makro inert by construction pada gating lama, diperbaiki per peran | `docs/TEMUAN_2026-12-18.md` Temuan 3/3b |
| Ablasi mekanisme | Level tinggi konstan & terminasi option mati diuji 2 seed | `eksperimen_2026-12/ablasi_mekanisme_2026-12-27/` |

### Angka utama (evaluasi greedy terulang, 60 episode/arm)

| Arm | GD/ep | IK 95% | GF | GA | possession |
|---|---|---|---|---|---|
| Acak | −8,20 | ±0,55 | 0 | 492 | 4,1% |
| Hierarki (warm) seed 42 | −12,20 | ±1,46 | 0 | 732 | 2,7% |
| Hierarki (warm) seed 7 | −12,47 | ±0,89 | 0 | 748 | 16,7% |
| Flat (warm) seed 42 | −10,12 | ±0,63 | 0 | 607 | 31,1% |
| Flat (warm) seed 7 | −9,95 | ±0,69 | 27 | 624 | 26,0% |
| Flat dari nol (arsip) | −17,15 | ±1,41 | 0 | 1029 | 16,7% |

**Tidak ada arm yang melewati kebijakan acak pada selisih gol.** Flat lebih baik
dari hierarki 2,1–2,5 gol/ep dengan titik awal matched. IPPO (−13,10) dan MAPPO
(−14,95) masih satu pengambilan 20 episode → belum terpisah dari hierarki.

Ablasi mekanisme (60 ep): level tinggi konstan −15,23 ±0,83 (s42) / −11,00 ±1,35
(s7); terminasi option mati −10,10 ±0,78 (s42, 46 gol) / −12,78 ±1,39 (s7, 3 gol);
sapuan `--macro-fixed 0..5`: −11,47 / −11,48 / −11,82 / −11,70 / −14,75 / −11,70;
arm bebas −12,20 ±1,46. Semua IK tumpang tindih kecuali k=4; dilaporkan sebagai arah.

### Validitas RCI\* (RCI v2, expert-free)

Definisi: konteks `(penguasaan × zona bola 3×3)` = 27 bucket, distribusi acuan
per (peran, konteks), `s = exp(−KL(p̂‖q))` dengan EMA W=25, bobot kredit jarak ke
bola, normalisasi permutasi → `RCI* = σ(z)`.

| Kriteria | xseed n=80 | xseed n=200 |
|---|---|---|
| V1 konstruk | lulus kedua seed | lulus kedua seed |
| V2 diskriminasi | AUROC 0,955 / 0,982 | 0,986 / 0,996 |
| V3 reliabilitas | SB blok 0,982/0,985 lulus; CV 18,6% / 15,3% gagal | CV 17,3% (s7) gagal / 12,8% (s11) lulus |
| V4 manipulasi | d 1,39 / 1,23, p=0,0002 | d 1,27 / 1,38, p=0,0002 |
| V5 isi | lulus | lulus |
| V6 outcome r≥0 | gagal (−0,532 / −0,323) | gagal (−0,571 / −0,513) |

Verdict: **4/6 kriteria pada kedua seed**, ditambah reliabilitas blok; syarat CV
hanya lulus pada seed 11. Kriteria tidak diubah setelah melihat hasil.

Temuan yang wajib dibaca bersama klaim RCI\*:
- RCI\* = kemiripan terhadap tim kalibrasi, bukan kualitas taktis absolut. Dengan
  acuan koordinator, tim terlatih **0,392 di bawah acak 0,441** (AUROC 0,384).
  Dengan acuan tim flat, tim terlatih di bawah acak (AUROC 0,073 / 0,062) → 2/6.
- Tanda `r(RCI*, GD)` berganti dengan acuan: −0,59 (xseed) vs +0,60 (coord).
- CV tidak monoton terhadap n (18,6% @80, 15,4% @160, 17,3% @200) → ragam antar-episode.

### Yang belum / keterbatasan

- **Tidak ada klaim kemenangan.** Semua arm kalah dari acak pada GD; anggaran 3M
  langkah = 0,6% acuan literatur (500M), paritas bot 1.0 ≈ 25M.
- **Level makro inert** (JSD swap ≈ 10⁻⁴–10⁻³; flip ≤ 21%), dan pada kode sekarang
  level makro runtuh ke satu goal pada run full-learned (`full3m_repro`, entropi 0,00).
- **Klaim performa hierarki vs flat dicabut** (3 seed, `TEMUAN` Temuan 9); yang
  bertahan hanya klaim mekanisme (kanal sub-goal menggerakkan aksi).
- **RCI\* gagal di acuan perilaku non-peer**; V6 (korelasi dengan hasil) belum terpenuhi.
- **Checkpoint `full3m3` (sumber angka Bab VI lama) tidak dapat dimuat** kode sekarang
  (`low.role_emb` hilang, obs 165 vs 173); yang dapat dimuat: `acad11b`, `full3m_repro`,
  `full4`, `flat3m`, `acad3b`, dll.
- Training 1 seed per sel; evaluasi antar-seed pelatihan setelah replikasi 0,27
  (hierarki) dan 0,17 (flat).
- Semua CPU, 1 env per proses (63 steps/s di pod 4 vCPU dengan `OMP_NUM_THREADS=1`).

---

## Arsitektur saat ini (`hmarl/full_hmarl.py`)

| Level | Kebijakan | Keluaran | Clock |
|---|---|---|---|
| Tinggi | `π_H(g_H ∣ g_t)` | 6 macro-goal (embedding terlatih) | setiap `--k-high` langkah |
| Menengah | `π_M(g_M ∣ g_t, ρ_i, e(g_H))` | 6 sub-goal per agen | setiap `--k-mid` langkah |
| Rendah | `π_L(a ∣ o_i, z(g_M))` | 19 aksi diskret | setiap langkah |

- Semua level PPO; reward tiap level = akumulasi reward segmennya (FeUdal).
- Critic tersentralisasi pada `g_t` = rata-rata 11 observasi agen 165-dim (MAPPO).
- Clock pada run utama: `--k-high 25 --k-mid 5 --update-every 5`.
- Reward: `r_GRF` = `scoring + checkpoints` (Kurach dkk. 2020) + potential
  `w·clip(Δx_bola, ±0,05)`; tanpa bonus possession/umpan/kiper/FAI/RCI.
- Hyperparameter run utama (`eksperimen_2026-12/`): `--lr 1e-4 --ent-high 0.05
  --ent-mid 0.03 --ent-low 0.01 --k-macro 6 --k-sub 6`, warm start
  `--init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt`.
- `--flat` mematikan kanal konteks (H/M entropi 0 sepanjang run) untuk ablasi;
  `--const-macro K` membekukan makro; `--no-termination` mematikan terminasi option.

### Pipeline lama (arsip, jangan dipakai untuk hasil baru)

`hmarl/policy.py` + `scripts/train.py` dkk.: High/Mid **berbasis aturan**,
hanya Low-level PPO, reward `r_game + α_H·FAI + α_M·PPR + α_L·RCI + α_P·prog`
(`hmarl/reward.py`). Semua angka lama (`dumps_3m`, `evaluation_results*` 2026-10)
sudah digantikan hasil 2026-12. `hmarl/rci.py` (RCI v1, berbasis pakar) juga
arsip — RCI yang diajukan sekarang ada di `hmarl/rci_v2.py`.

---

## Struktur proyek

```
hmarl-grf/
├── hmarl/
│   ├── env.py          # wrapper GRF + ekstraksi state
│   ├── utils.py        # seed, obs 165-dim, checkpoint, progress
│   ├── full_hmarl.py   # 3 level dilatih penuh (rancangan utama)
│   ├── policy.py       # arsitektur lama: High/Mid aturan + Low PPO
│   ├── expert.py       # expert rule-based (oracle RCI v1 / arm pembanding)
│   ├── reward.py       # reward pipeline lama (FAI/PPR/RCI/prog)
│   ├── rci_v2.py       # RCI* expert-free (metrik yang diajukan)
│   ├── rci.py          # RCI v1 (arsip)
│   ├── metrics.py      # suite metrik koordinasi/performa
│   ├── ippo.py / mappo.py / shppo.py   # baseline flat
│   └── run_logging.py  # log JSON seragam
├── scripts/
│   ├── train_full.py           # LATIH HMARL 3 level (entry point utama)
│   ├── eval_full_compare.py    # eval greedy learned vs random, lingkungan disemai
│   ├── eval_rci_v2.py          # baterai validitas RCI* (V1–V6), 1 seed
│   ├── eval_rci_crossref.py    # collect/score RCI* lintas-seed + acuan tetap
│   ├── mechanism_battery.py    # U1/U2/U3: pemakaian & pengaruh kausal sub-goal/makro
│   ├── check_reward_budget.py  # assert anggaran shaping ≤ 2 goal/episode
│   ├── eval_ci.py              # ringkasan + bootstrap IK dari JSON evaluasi
│   ├── pod_*.sh                # skrip sesi pod (install, train, eval, ext200, ...)
│   ├── ladder_*.sh             # kurikulum 1 agen → 3 agen → 11v11
│   └── (arsip) train.py, eval.py, ablation.py, validate_rci.py, stat_test.py,
│       baseline_battery.sh, sweep.py, dry_run.py, calibrate_expert.py, ...
├── evaluation/         # plot_results.py (16 plot), visualizations.py, baselines SB3
├── docs/               # FULL_HMARL_DESIGN, HASIL_EKSPERIMEN, TEMUAN_2026-12-18, reproducibility
├── eksperimen_2026-12/ # arsip semua run 2026-12 + README per sesi
├── dumps*/ checkpoints*/   # log pelatihan & checkpoint per run
├── docker-compose.yml / Dockerfile.hmarl
└── requirements.txt
```

---

## Menjalankan

Semua di Docker (jangan pasang paket di Python host).

```bash
docker compose up -d
docker exec -it gfootball-dev bash
cd /gfootball && pip install -e .          # sekali
```

### 1. Latih rancangan utama (pod 4 vCPU)

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. python3 -u scripts/train_full.py \
  --timesteps 3000000 --scenario 11_vs_11_easy_stochastic --num-agents 11 \
  --seed 42 --k-high 25 --k-mid 5 --k-macro 6 --k-sub 6 --update-every 5 \
  --lr 1e-4 --ent-high 0.05 --ent-mid 0.03 --ent-low 0.01 \
  --init-from eksperimen_2026-12/checkpoints_acad3b/hmarl_full.pt \
  --log-dir dumps_acad11b --model-dir checkpoints_acad11b
```

Tanpa `OMP_NUM_THREADS=1` paralel hanya ~10 steps/s; dengan 1 thread/proses
≈ 63 steps/s (3M ≈ 13 jam). Tanda selesai: baris `[DONE] target timesteps
reached` + file `done_<tag>` — baris `Run log saved to ...` tiap 100k hanya dump.

### 2. Evaluasi greedy terulang (wajib: lingkungan disemai)

```bash
PYTHONPATH=. python3 scripts/eval_full_compare.py \
  --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt \
  --episodes 20 --seed 99 --modes learned,random --out eval_rep/acad11b_s99.json
# ulangi seed 100, 101 → 60 episode; ringkas IK dengan scripts/eval_ci.py
```

`--flat` untuk arm flat, `--macro-fixed k` untuk sapuan makro,
`--random-subgoal`/`--init-random` untuk kontrol.

### 3. Validitas RCI\*

```bash
# baterai 1 seed (V1–V6)
PYTHONPATH=. python3 scripts/eval_rci_v2.py \
  --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt \
  --episodes 40 --seed 7 --out eval_rci_v2.json

# protokol lintas-seed / acuan tetap (collect lalu score)
PYTHONPATH=. python3 scripts/eval_rci_crossref.py collect --arm learned \
  --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt \
  --seed 7 --episodes 40 --out-dir out/crossref
PYTHONPATH=. python3 scripts/eval_rci_crossref.py collect --arm random --seed 7 --episodes 40 --out-dir out/crossref
PYTHONPATH=. python3 scripts/eval_rci_crossref.py collect --arm formation --seed 7 --episodes 40 --out-dir out/crossref
PYTHONPATH=. python3 scripts/eval_rci_crossref.py score --dir out/crossref --out out/report.json
```

### 4. Mekanisme & anggaran reward

```bash
PYTHONPATH=. python3 scripts/mechanism_battery.py \
  --checkpoint eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt \
  --episodes 3 --probe-every 25 --out eval_mechanism.json

PYTHONPATH=. python3 scripts/check_reward_budget.py
```

### 5. Arsip lama (hanya bila mereproduksi angka 2026-10)

```bash
python scripts/dry_run.py --full
bash scripts/baseline_battery.sh
python scripts/eval.py --checkpoint checkpoints/hmarl_model.pt
python scripts/validate_rci.py --quick
python scripts/ablation.py --quick
python scripts/stat_test.py --quick
python evaluation/plot_results.py --demo --output-dir plots_output
```

---

## Peta hasil → artefak

| Klaim | Berkas |
|---|---|
| Replikasi evaluasi 60 ep, IK 95% | `eksperimen_2026-12/evalreplikasi_2026-12-27/` |
| RCI\* lintas-seed, acuan tetap, n=40→200 | `eksperimen_2026-12/rci_crossref_2026-12-26/` |
| RCI\* re-run 2 seed (n=40) | `eksperimen_2026-12/rci_v2_rerun_2026-12-23/` |
| Seed 7 rancangan utama + flat warm-start | `eksperimen_2026-12/flatwarm_2026-12-27/` |
| Ablasi `--const-macro`, `--no-termination`, sapuan makro | `eksperimen_2026-12/ablasi_mekanisme_2026-12-27/` |
| Faktorial 2×2 hierarki × checkpoint reward, seed 3/7 | `eksperimen_2026-12/{ckpt_factorial,gated_vs_flat,seed3,seed7}/` |
| Kurikulum academy & run 3M awal | `eksperimen_2026-12/{checkpoints_acad*,dumps_*}/` |
| Rancangan aturan lama (hasil 2026-10) | `dumps_3m/`, `evaluation_results_3m/`, `evaluation_results_obs106/` |

---

## Requirements

Python 3.6+ (container GRF), PyTorch, NumPy, Google Research Football (Docker),
Stable Baselines3 (baseline), scipy/psutil/requests. Opsional: optuna.
`Dockerfile.hmarl` mem-pin `torch==1.10.2+cu102`, `gym==0.19.0`,
`stable_baselines3==1.3.0` — jangan di-upgrade (log arsip dihasilkan dengan itu).

## Setup Docker (ringkas)

```bash
git clone https://github.com/google-research/football.git /tmp/grf
cp -r /tmp/grf/. .
docker compose up -d
docker exec -it gfootball-dev bash -c "cd /gfootball && pip install -e ."
```

GRF tidak didukung di Windows native; WSL2 + Docker Desktop. Bila build gagal DNS,
tambahkan `{"dns": ["8.8.8.8", "1.1.1.1"]}` di `daemon.json` (tanpa komentar),
restart daemon, `docker compose build --no-cache`. Detail: `docs/reproducibility.md`.

## Catatan

- Jangan menilai performa dari `training_log.json` (sampel eksplorasi); selalu dari
  evaluasi greedy terulang.
- Setiap klaim yang dikutip harus bisa dilacak ke JSON di `eksperimen_2026-12/`.
- Ambang kriteria validitas ditetapkan di muka dan tidak diubah setelah melihat hasil.

## Lisensi

Kode, konfigurasi, dan artefak eksperimen dipublikasikan untuk reproduksi hasil dan
penggunaan riset; hubungi penulis untuk penggunaan lain.
