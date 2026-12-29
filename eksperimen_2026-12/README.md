# Arsip eksperimen 16–17 Desember 2026

Salinan artefak dari server (VPS 185.226.156.242, `/root/hmarl-grf`). Semua
angka di `docs/HASIL_EKSPERIMEN.md` bisa dilacak ke berkas di folder ini.

## Peta run → berkas

| Run | Log pelatihan | Checkpoint | Log stdout | Keterangan |
|---|---|---|---|---|
| `dumps_fix3m` | `dumps_fix3m/training_log*.json` | – | `run_fix3m.log` | kontrol: mask legal + shaping karangan, 3M |
| `dumps_easy_ckpt10m` | `dumps_easy_ckpt10m/…` | – | `run_easy_ckpt10m.log` | checkpoint reward + credit per agen (berhenti 2,3M) |
| `dumps_full3m3` | `dumps_full3m3/…` | `checkpoints_full3m3/hmarl_full.pt` | `run_full3m3.log` | **full HMARL** 3 level, reward tim, 3M |
| `dumps_full4` | `dumps_full4/…` | `checkpoints_full4/hmarl_full.pt` | `run_full4.log` | + baseline per peran + terminasi option (berhenti 1M) |
| `dumps_peragent3m` | `dumps_peragent3m/…` | `checkpoints_peragent3m/hmarl_full.pt` | `run_peragent3m.log` | + reward per agen dari GRF (berhenti 765k) |
| `dumps_flat3m` | `dumps_flat3m/…` | `checkpoints_flat3m/hmarl_full.pt` | `run_flat3m.log` | **ablasi flat** 3M |
| `dumps_acad1` | `dumps_acad1/…` | `checkpoints_acad1/hmarl_full.pt` | `run_acad1.log` | kurikulum tahap 1 (1 agen) |
| `dumps_acad3b` | `dumps_acad3b/…` | `checkpoints_acad3b/hmarl_full.pt` | `run_acad3b.log` | kurikulum tahap 2 (3 agen + kiper) |
| `dumps_acad11b` | `dumps_acad11b/…` | `checkpoints_acad11b/hmarl_full.pt` | `run_acad11b.log` | kurikulum → 11v11, 3M |
| `dumps_cont3m` | `dumps_cont3m/…` | `checkpoints_cont3m/hmarl_model.pt` | `run_cont3m.log` | arsitektur lama (rule-based) lanjutan |
| `dumps_k4`, `dumps_k8`, `dumps_full_seed7_200k` | masing-masing | – | `run_k4.log`, `run_k8.log`, … | sweep jumlah goal 200k |

## Hasil evaluasi

| Berkas | Isi |
|---|---|
| `eval_acad11b_n20.json` / `.out` | greedy vs random, n=20, checkpoint kurikulum 11v11 |
| `eval_flat_n20.json` / `.out` | greedy vs random, n=20, ablasi flat |
| `eval_rci_v2_3m_v2.json` / `.out` | baterai validitas RCI v2 versi final (V1–V6 + performa) |
| `eval_rci_v2_3m.json` / `.out` | versi pertama (dua uji cacat: V1 field, V4 sirkular) |
| `goal_labels_75k.json` | label indeks goal hasil pengukuran (menunjukkan collapse pada model itu) |
| `ladder*.log` | urutan otomatis run |

## Catatan penting saat membaca

- `eval_rci_v2_3m.json` adalah versi cacat; gunakan `eval_rci_v2_3m_v2.json`.
- Checkpoint `full3m3` tidak bisa dimuat oleh kode terbaru (arsitektur critic
  berubah pada `full4`); evaluasi `full3m3` sudah tersimpan dalam JSON di atas.
- `dumps_full4`, `dumps_peragent3m`, `dumps_easy_ckpt10m` berhenti lebih awal
  (logika keputusan: kriteria gagal tercapai). Ditandai `training_log_1M.json`
  atau `training_log_partial_*.json`.
- Semua run memakai skenario `11_vs_11_easy_stochastic` kecuali tahap kurikulum
  1 dan 2 yang memakai `academy_run_to_score` dan `academy_3_vs_1_with_keeper`.

## Sesi 18 Desember 2026 — `kurach_3m/`

Bundle konfigurasi setara Kurach et al. (2020) + kurikulum, 3M step, untuk
menguji apakah kegagalan run 3M sebelumnya disebabkan anggaran. Rincian,
tabel hasil, eval matched, dan daftar bug yang diperbaiki ada di
`kurach_3m/README.md`.

| Run | Isi |
|---|---|
| `dumps_fix2_easy` / `dumps_fix2_med` | config Kurach-parity from-scratch (easy / medium) |
| `dumps_curr1_rt`, `dumps_curr2_3v1`, `dumps_curr3_11v11` | kurikulum 1 aktor → 3 aktor → 11v11 (warm start) |
| `eval_fix2_med.json`, `eval_curr3_11v11.json` | greedy vs random, n=30, protokol matched |
| `ladder_curr.log` | urutan leg + START/DONE |

Kode sesi ini memakai `scripts/check_reward_budget.py` (assert anggaran shaping
≤ 2 goal/episode) — jalankan sebelum mengutip angka reward.

## Sesi 19 Desember 2026 — `gated_vs_flat/`

Perbandingan terkontrol pertama antara hierarki dan ablasi flat: reward,
hyperparameter, skenario dan seed identik, hanya kanal sub-goal yang dihidupkan
atau dinolkan (`--flat`). Rincian di `gated_vs_flat/README.md`.

| Run | Isi |
|---|---|
| `dumps_gated3m` | hierarki ON, gating per peran, 3M |
| `dumps_flat3m_cfg` | ablasi flat (`--flat`), 3M |
| `eval_gated3m.json`, `eval_flat3m_cfg.json`, `eval_flat3m_seed777.json` | eval greedy matched vs random |
| `eval_mech_gated3m.json`, `eval_mech_flat3m.json` | baterai mekanisme U1/U2/U3 |

## Sesi 19 Desember 2026 — `ckpt_factorial/`

Dua sel tambahan untuk faktorial 2×2 (hierarki × checkpoint reward). Empat sel
bersama `gated_vs_flat/`; hasilnya: tidak ada efek utama yang konsisten, klaim
Temuan 5 dicabut. Rincian di `docs/TEMUAN_2026-12-18.md` §Temuan 7.

| Run | Isi |
|---|---|
| `dumps_ckpt3m` | hierarki ON + `--checkpoint-reward`, 3M |
| `dumps_flat_ckpt3m` | flat + `--checkpoint-reward`, 3M |
| `eval_ckpt3m.json`, `eval_flat_ckpt3m.json` | eval greedy matched n=30 vs random |
| `eval_mech_ckpt3m.json`, `eval_mech_flat_ckpt3m.json` | baterai mekanisme |
