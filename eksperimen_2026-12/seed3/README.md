# Seed 3 — dua sel faktorial tanpa checkpoint reward

Run 21 Desember 2026, dua sel yang efeknya masih bertahan setelah seed 7:
`gated3m_s3` (hierarki, tanpa checkpoint reward) dan `flat3m_s3` (flat, tanpa
checkpoint reward). 3 juta langkah, skenario `11_vs_11_stochastic` untuk pelatihan,
evaluasi matched n=30 pada `11_vs_11_easy_stochastic`. Seed 3.

Durasi: `flat3m_s3` 8 j 35 m (05:51–14:26 Z), `gated3m_s3` 8 j 48 m (05:51–14:38 Z),
empat vCPU, dua run paralel.

## Hasil (gol kemasukan per episode, eval matched n=30)

| Sel | S42 | S7 | S3 | Rerata | Rasio terhadap acak |
|---|---|---|---|---|---|
| hierarki, tanpa checkpoint | 12,63 | 10,00 | 6,00 | 9,54 | 1,48 / 1,32 / 0,68 |
| flat, tanpa checkpoint | 0,33 | 0,47 | 9,50 | 3,43 | 0,04 / 0,06 / 1,14 |

Acak pada seed yang sama: 8,53 / 7,60 / 8,87 (hierarki), 8,03 / 7,47 / 8,30 (flat).

## Konsekuensi untuk naskah

Urutan antar-sel **tidak** dapat ditetapkan: rentang antar-seed (6,63 pada hierarki,
9,17 pada flat) melebihi selisih rerata antarsel (6,11), dan tiap arm memuat seed yang
lebih baik sekaligus lebih buruk daripada acak. Yang bertahan hanya klaim mekanisme
pada Tabel 6.8 (kanal sub-tujuan menggerakkan aksi), bukan klaim performa.

## Peringatan proses

Eval yang dijalankan sebelum run selesai (`eval_gated3m_s3.json`, `eval_flat3m_s3.json`)
memakai checkpoint antara ±100 ribu langkah dan sudah dihapus dari peladen. Baris
`Run log saved to ...` di stdout pelatihan tercetak **setiap dump 100 ribu langkah**,
bukan tanda selesai; tanda selesai yang sah adalah `[DONE] target timesteps reached`
dan berkas `done_<tag>` dari skrip ladder.
