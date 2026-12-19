# Hasil eksperimen (16–17 Des 2026)

> **Dibaca bersama `TEMUAN_2026-12-18.md`.** Sesi 18 Des mengubah dua hal di
> dokumen ini: (a) FAI terbukti bergerak ke arah yang salah (tim acak 0,820 >
> tim terkoordinasi 0,757), jadi angka FAI di bawah tidak boleh dipakai untuk
> menyimpulkan kualitas koordinasi; (b) RCI lulus uji diskriminatif (Cliff's
> δ = 1,00, p = 1,5e-11) tetapi seluruh dayanya berasal dari kanal gerak —
> klaim cakupan metrik harus dipersempit.

Semua angka di bawah berasal dari run yang tercatat; tidak ada yang dibulatkan
ke arah menguntungkan. Protokol evaluasi: skenario `11_vs_11_easy_stochastic`,
kebijakan greedy (`argmax`) vs kebijakan acak, jumlah episode sama, `scoring`
saja, seed evaluasi 99.

## 1. Tabel pokok

| Run | Arsitektur / perlakuan | Anggaran | Reward/ep | GA/ep | GF/ep | Umpan/ep | Possession | Entropi level rendah |
|---|---|---|---|---|---|---|---|---|
| `dumps_3m` (lama, rule-based) | π^H, π^M aturan; π^L PPO | 3M | −47…−51 | 8,8 | 0,002 | 0 | 13,5%* | kolaps (aksi 14 = 68,9%) |
| `dumps_fix3m` | + mask legal + shaping karangan | 3M | −91,6 | 11,0 | 0 | 1,6 | 13,5% | 2,15 (datar) |
| `dumps_easy_ckpt10m` | + checkpoint reward + credit per agen | 2,3M (stop) | −81,9 | 10,2 | 0 | 1,4 | 12,6% | 2,20 |
| `dumps_full3m3` | **full HMARL** (3 level dilatih), reward tim | 3M | −111,9 | 9,39 | 0 | 0,6 | 6,8% | 2,32 (datar) |
| `dumps_full4` (stop 1M) | + baseline per peran + terminasi option | 1M | −118,5 | 9,9 | 0 | 0,5 | 5,3% | 2,33 |
| `dumps_peragent3m` (stop 765k) | + reward per agen dari GRF | 765k | −114,7 | 9,57 | 0 | 0,47 | 5,1% | 2,35 |
| `dumps_flat3m` | **ablasi flat** (hierarki dimatikan) | 3M | −106,7 | 8,9 | 0 | 0,38 | 5,1% | 2,32 |
| `dumps_acad1` | kurikulum tahap 1 (1 agen) | 300k | **+2,1** | 0 | **mencetak gol** | – | 18,2% | **0,58** |
| `dumps_acad3b` | kurikulum tahap 2 (3 agen + kiper) | 500k | +1,1 | 0 | 0 | – | 40,6% | 1,20 |
| `dumps_acad11b` | kurikulum → 11v11 | 3M | −118,3 | 9,86 | 0 | 0,2 | 4,3% | 2,28 |

\* angka lama dari arsip sebelumnya.

## 2. Evaluasi matched, n = 20 episode per mode

| Kebijakan | GF total | GA total | GD/ep | Possession | ball_x |
|---|---|---|---|---|---|
| Acak | 0 | 147 | **−7,35** | 4,6% | −0,35 |
| Kurikulum + hierarki (`acad11b`) | 0 | 162 | −8,10 | 2,8% | −0,62 |
| Ablasi flat (`flat3m`) | 0 | 214 | −10,70 | **20,5%** | −0,29 |

Bacaan: kedua kebijakan terlatih **kalah dari acak** pada selisih gol.
Kurikulum+hierarki lebih baik 2,6 gol/ep daripada ablasi flat (bukti pertama
hierarki memberi sesuatu), tetapi keduanya belum melewati baseline acak.
Ablasi flat memegang bola paling lama (20,5%) namun menempati area sendiri
(ball_x −0,29 vs acak −0,35) dan justru paling banyak kebobolan: menguasai bola
tanpa progresi bukan koordinasi.

## 3. Diagnostik kunci

| Temuan | Angka |
|---|---|
| π loss level rendah ≈ 0 pada empat konfigurasi berbeda | −0,0004 … −0,0009 |
| Entropi level rendah terkunci | 2,30–2,36 (maks ln 19 = 2,94) |
| Kompetensi kurikulum terkikis di 11v11 | entropi 1,16 → 2,28 dalam 2,4M langkah |
| Reward informatif muncul | 1 kejadian per ~330 langkah |
| Ruang aksi bersama | 19^11 |
| Jumlah goal (k=4/6/8) pada 200k | tidak terpisah: reward −111,5 / −115,2 / −112,0; seed lain −104,7 |

## 4. Kesimpulan yang dapat dipertahankan

1. Implementasi benar: pada skala di mana kredit tidak ambigu (1 agen) PPO
   belajar — entropi 0,58, reward positif, mencetak gol.
2. Pada 11 lawan 11 dengan reward tim dan anggaran 3M langkah CPU, gradien
   kebijakan level rendah praktis nol pada semua konfigurasi yang diuji
   (reward tim, baseline per peran, reward per agen simulator, kurikulum).
3. Ketika gradien nol, suku entropi menjadi satu-satunya gaya: kompetensi yang
   dibawa dari kurikulum terkikis kembali ke kebijakan hampir seragam.
4. Hierarki yang dilatih penuh tidak collapse (6/6 goal terpakai, diversity
   sub-goal 0,83) tetapi belum memberi keunggulan atas baseline acak;
   keunggulannya hanya terlihat terhadap ablasi flat (+2,6 gol/ep).
5. Anggaran penelitian = 0,6% acuan literatur (500M langkah). Tidak ada klaim
   konvergensi atau kemenangan yang boleh dibuat dari data ini.

## 5. Batasan yang harus ditulis di Bab 6

- Satu seed untuk run 3M; variasi antar-seed (reward −104,7 vs −115,2) lebih
  besar daripada efek yang diukur.
- Ablasi flat hanya satu seed, satu skenario.
- RCI v2: lulus V2 (AUROC 0,885), V5, V6; gagal V1 (r = 0,249/0,216/0,280 di
  luar 0,3–0,8) dan V3 (SB 0,515; CV 18,7%); V4 marginal (p = 0,019 vs ambang
  0,01, d = 1,05). Risiko sirkularitas (acuan dari perilaku tim sendiri) belum
  diuji lintas-seed.
- FAI pada Bab 6 lama dihitung dengan template indeks, bukan peran → harus
  dihitung ulang sebelum dipakai.
- Metrik kohesi jaringan umpan tidak terdefinisi ketika umpan nol (NaN).
