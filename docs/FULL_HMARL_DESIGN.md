# Full HMARL: desain ulang (arsitektur, RCI, reward)

Dokumen ini merancang ulang tiga hal yang dikritik penguji: (1) hierarki yang
setengah berbasis aturan, (2) RCI yang gagal uji validitas, (3) reward shaping
yang dibuat sendiri tanpa rujukan. Semua keputusan di bawah punya rujukan
literatur dan bisa ditulis apa adanya di Bab 4.

---

## 1. Arsitektur: tiga level, semuanya dilatih

| Level | Kebijakan | Keluaran | Clock (temporal abstraction) |
|---|---|---|---|
| Tinggi | `π_H(g_H ∣ s_t)` | 6 macro-goal (embedding terlatih) | setiap 100 langkah |
| Menengah | `π_M(g_M,i ∣ s_t, ρ_i, g_H)` | 6 sub-goal per agen | setiap 10 langkah |
| Rendah | `π_L(a ∣ o_i, z(g_M,i))` | 19 aksi diskret | setiap langkah |

- **Tidak ada aturan tangan.** `g_H` dan `g_M` adalah keluaran jaringan, bukan
  tabel `if`. Deskripsi semantik tiap goal (mis. "pressing") baru diberikan
  setelah pelatihan, dengan memeriksa kondisi keadaan yang paling sering
  memicu goal tersebut — jadi label adalah hasil observasi, bukan definisi.
- **Temporal abstraction** mengikuti *options* (Sutton, Precup & Singh, 1999):
  goal dipilih pada clock-nya sendiri dan dipertahankan sampai clock berikutnya.
- **Tujuan per level** (FeUdal Networks, Vezhnevets dkk., 2017): reward yang
  dioptimasi `π_H` adalah jumlah reward level rendah sepanjang segmennya;
  begitu pula `π_M`. Ini menghindari kebutuhan mendefinisikan reward internal
  buatan.
- **Critic tersentralisasi** `V(s_global)` dipakai untuk level tinggi dan
  menengah, dan `V(s_global)` bersama-sama untuk level rendah (MAPPO, Yu dkk.,
  2022). Ini jalan keluar standar untuk *credit assignment* tanpa menambal
  reward per peran (bandingkan COMA, Foerster dkk., 2018).
- Satu `shared` trunk untuk level rendah (parameter dipakai 11 agen), dua head
  terpisah: kebijakan dan nilai — konfigurasi yang sama dengan MAPPO.

## 2. Reward: hanya yang punya rujukan

`r_t = r_GRF + F_t`, dengan:

1. **`r_GRF`**: `scoring + checkpoints` bawaan Google Research Football
   (Kurach dkk., 2020). Dipakai hampir semua pekerjaan GRF karena memberi
   sinyal padat tanpa rekayasa penulis.
2. **`F_t = γφ(s_{t+1}) − φ(s_t)`**, `φ(s) = x_bola` (kemajuan bola ke gawang
   lawan), bentuk *potential-based* (Ng, Harada & Russell, 1999) sehingga
   kebijakan optimal tidak berubah — inilah alasan bentuk ini dipilih: menambah
   sinyal padat tanpa menggeser tujuan.
3. **Berbagi reward tim** untuk kesebelas agen (default MAPPO; Yu dkk., 2022).

Yang dihapus dari desain lama, karena tidak punya rujukan dan terbukti
merusak: bonus possession, bonus umpan, penalti kiper, penalti kebobolan,
shaping FAI/RCI sebagai reward, dan target formasi yang bergeser mengikuti bola.

## 3. RCI v2: expert-free, kontinu, sadar kredit

Keluhan yang harus dijawab: (a) bergantung pada expert policy berbasis aturan,
(b) tidak sadar kredit antar agen, (c) kecocokan biner `∈{0,1}`.

**Definisi.** Untuk agen `i` pada langkah `t`:

- konteks `c_t = (status penguasaan ∈ {kita, lawan, lepas}, zona bola 3×3)`
  → 27 bucket, ditetapkan *a priori* sebelum melihat hasil;
- distribusi acuan per peran `q_{ρ,c}` diestimasi dari **perilaku tim itu
  sendiri** (bukan dari pakar): kumpulkan semua langkah ketika agen berperan
  `ρ` berada di konteks `c`, dengan penghalusan Laplace `α = 1`;
- distribusi lokal agen `p̂_{i,t}` = rata-rata bergerak one-hot aksinya pada
  jendela `W = 25` langkah;
- keselarasan `s_{i,t} = exp(−D_KL(p̂_{i,t} ‖ q_{ρ_i,c_t})) ∈ (0,1]` —
  **kontinu**, bukan biner;
- bobot kredit `w_{i,t} = 1/(1 + d(i,bola)/0.25)`; RCI langkah =
  `Σ w s / Σ w` sehingga agen yang jauh dari bola tidak mengencerkan ukuran;
- **normalisasi permutasi**: hitung ulang RCI dengan peran diacak `B = 200`
  kali → `z = (RCI − μ_perm)/σ_perm`, laporkan `RCI* = σ(z)` (0,5 = peluang).

**Kenapa ini menjawab tiga keluhan.** Tidak ada pakar di mana pun dalam
definisi. Bobot `w` menempatkan kredit pada agen yang terlibat. Skor kontinu
membuat varians cukup untuk korelasi dan uji reliabilitas.

**Protokol validitas (ambang ditetapkan sebelum pengukuran).**

| Kriteria | Uji | Ambang lulus |
|---|---|---|
| Konstruk | Pearson dengan metrik struktur independen (kohesi jaringan umpan, keteraturan jarak antarlini) | `0,3 ≤ r ≤ 0,8` (sedang, tidak redundan) |
| Diskriminasi | Terlatih vs acak vs peran-diacak; AUROC + Mann–Whitney | AUROC ≥ 0,7; p < 0,05 |
| Konsistensi internal | Split-half episode (ganjil/genap) + Spearman–Brown; CV antar-episode | SB ≥ 0,8; CV ≤ 15% |
| Manipulasi | Permutasi peran dalam-episode & pertukaran sub-goal | RCI turun, p < 0,01, Cohen's d ≥ 0,5 |
| Isi | Peta kategori aksi → fungsi taktis ditetapkan a priori & diaudit | tabel final sebelum eksperimen |
| Independensi pakar | Tidak ada pakar dalam definisi; korelasi dengan GD dan checkpoints sebagai bukti konvergen | r ≥ 0, p < 0,05 |

## 4. Rencana eksekusi (komputasi terbatas, 2 core)

1. `scripts/train_full.py` — latihan tiga level pada clock masing-masing.
2. `scripts/eval_rci_v2.py` — menjalankan seluruh baterai validitas di atas dan
   menulis JSON hasil per kriteria.
3. Pelatihan dijadwalkan pada anggaran yang tersisa; bila konvergensi tidak
   tercapai, klaim yang dilaporkan tetap terbatas pada (a) arsitektur terlatih
   penuh, (b) validitas RCI v2, (c) perbandingan pada anggaran identik.
