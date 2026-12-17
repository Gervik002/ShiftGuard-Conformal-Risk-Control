# ShiftGuard-CXR

**ShiftGuard: Label-Free, Shift-Aware Conformal Risk Control for Workload-Budgeted Chest X-ray Triage at Under-Resourced Deployment Sites**

Kode, data hasil evaluasi, dan gambar untuk penelitian konformal risk control (CRC) yang sadar covariate shift pada triase rontgen dada multi-label. Sistem triase AI yang dikalibrasi di rumah sakit asal dapat diam-diam melewatkan lebih banyak studi abnormal dari batas yang dijanjikan ketika dipasang di populasi atau akuisisi citra yang berbeda; **ShiftGuard** memulihkan jaminan itu **hanya dengan citra target tanpa label**, dan menolak auto-clear (*fail-safe*) bila shift terlalu ekstrem.

## Tentang

- **Masalah.** CRC standar (Angelopoulos dkk., 2022) menjamin *miss rate* studi abnormal ≤ α selama data kalibrasi dan deployment *exchangeable*. Asumsi ini rusak pada teleradiologi foto smartphone, citra portabel/low-dose di ICU, dan perbedaan case-mix.
- **Metode (ShiftGuard).** Gabungan tiga komponen:
  1. **Weighted CRC** per titik uji dengan rasio densitas `w = P(T|z)/P(S|z)` yang diestimasi dari fitur jaringan (StandardScaler → PCA-32 → regresi logistik domain classifier) memakai citra target **tak berlabel**.
  2. **Margin empirical-Bernstein** berbasis *effective sample size* (ESS) untuk kontrol risiko *high-probability* (δ = 0,1).
  3. **Guard ESS**: bila `n_eff < 100`, ambang diturunkan ke `t = 0` sehingga tidak ada studi yang di-auto-clear (semua ke radiolog).
- **Data & model.** NIH ChestX-ray14 (MedMNIST-128, 14 label), dua backbone: **ConvNeXt-Tiny** dan **DenseNet-121**.
- **Evaluasi.** 7 skenario deployment × 6 metode × 100 pengulangan:
  - Shift akuisisi gaya CheXphoto (simulasi GPU): T1 rural teleradiology, T2 portable/ICU, T3 mild, T4 extreme photo.
  - Shift case-mix via exponential tilting: T5 subtle case-mix, T6 subtle+rural.
  - Pembanding: CRC (source), CRC+UCB (source), Weighted CRC, Few-label CRC (n = 200), Oracle target CRC.
  - Target risiko: study-miss α ∈ {0,05; 0,10}, finding-FNR α ∈ {0,10; 0,20}.

## Hasil kunci

ConvNeXt-Tiny, target **study-miss α = 0,10** (rata-rata 100 pengulangan):

| Skenario | CRC (source) miss rate | Pelanggaran | ShiftGuard miss rate | Pelanggaran | ShiftGuard auto-clear |
|---|---|---|---|---|---|
| T5 subtle case-mix | 0,249 | 100% | **0,080** | **3%** | 19,2% |
| T6 subtle+rural | 0,197 | 100% | **0,056** | **0%** | 12,4% |
| T2 portable/ICU | 0,088 | 0% | **0,056** | 0% | 13,8% |

- Di bawah **case-mix shift**, CRC standar secara sistematis *underdiagnosis* (pelanggaran 100%). ShiftGuard mendekati oracle berlabel (auto-clear 22,4%) tanpa label target; rekalibrasi 200 label target memang valid secara rata-rata tetapi melanggar batas pada **37%** deployment.
- Di bawah **shift akuisisi berat**, model justru menjadi konservatif. Pada T4 extreme photo (domain AUC 0,99; ESS 0,6%), guard aktif pada **100%** pengulangan dan sistem menolak auto-clear.
- Replikasi dengan **DenseNet-121** menunjukkan pola yang sama (lihat `results/densenet121/`).

## Struktur repositori

| Path | Isi |
|---|---|
| `docs/01_three_way_scan.md` | Scan literatur WHY/HOW/WHAT, 10 paper terverifikasi |
| `docs/02_proposal.md` | RQ, FINER, hipotesis, desain, checkpoint devil's advocate |
| `src/corruptions.py` | Simulasi shift akuisisi (foto smartphone, low-dose, low-res) di GPU |
| `src/train.py` | Training ConvNeXt-Tiny / DenseNet-121 + ekspor skor & fitur |
| `src/conformal.py` | CRC, weighted CRC, margin ESS, estimator rasio densitas |
| `src/evaluate.py` | 7 skenario × 6 metode × 100 pengulangan |
| `src/make_figures.py` | Gambar dan tabel laporan |
| `src/build_report.py` | Penyusun laporan Markdown → PDF (memerlukan folder `report/` lokal) |
| `results/<backbone>/` | `eval_summary.csv`, `eval_raw.csv`, `performance.json`, `tables.json`, `train_log.json`, log, contoh citra |
| `figures/` | Gambar laporan |

Tidak di-commit ke repositori ini (lihat `.gitignore`):

- `data/chestmnist_128.npz` (±1,4 GB) — unduh dataset MedMNIST ChestMNIST 128 px.
- `results/<backbone>/model.pt` dan `outputs.npz` — bobot model dan skor mentah berukuran besar.
- `report/` — laporan lengkap disimpan lokal dan tidak dipublikasikan di repo ini.

## Menjalankan ulang

```bash
pip install torch timm scikit-learn numpy pandas matplotlib psutil
# 1) Siapkan data/chestmnist_128.npz (MedMNIST ChestMNIST, 128 px, 14 label)
python src/train.py --backbone convnext_tiny --epochs 12
python src/evaluate.py --backbone convnext_tiny --repeats 100
python src/make_figures.py --backbone convnext_tiny
python src/build_report.py   # memerlukan report/ShiftGuard-CXR_Laporan.md lokal
```

Ganti `--backbone densenet121` untuk replikasi DenseNet-121.

## Sitasi

Nathanael (Gervik002). *ShiftGuard: Conformal Risk Control yang Sadar-Shift dan Tanpa Label untuk Triase Rontgen Dada dengan Anggaran Beban Kerja di Lokasi Deployment Baru.* Penelitian #1 — Radiologi Kesehatan, 2026.
