# Three-Way Scan (WHY / HOW / WHAT) — AI untuk Radiologi, 2025–2026

Mode: `deep-research` · `three-way-scan` (ARS v3.24.6). Dijalankan otonom pada 2026-12-17.
Sumber pencarian: WebSearch (berita/jurnal) + arXiv API (`_tools/arxiv_meta.py`) sebagai pengganti Google Scholar
(skill Google Scholar tidak terpasang; Semantic Scholar API terkena rate-limit 429).
Semua ID arXiv di bawah sudah diverifikasi lewat arXiv API (judul, tanggal, penulis cocok).

**Asumsi otonom (pengguna sedang tidur):** bentuk review = *no formal review* (pemindaian cepat untuk menemukan celah
riset, bukan klaim cakupan literatur). Read scope semua paper = `abstract_only` (abstrak + cuplikan hasil pencarian),
sehingga kelemahan metode per paper ditulis `not assessed`, sesuai aturan #916.

## 1. Urgensi klinis 2026 (konteks)

- **Krisis tenaga radiolog.** Praktik yang hanya mengandalkan manusia tidak bisa mengikuti volume pemeriksaan. Satu radiolog
  malam hari bisa meng-cover beberapa fasilitas, dan prioritisasi berbasis AI diposisikan sebagai *safety net*
  ([ACR Bulletin 2026](https://www.acr.org/Clinical-Resources/Publications-and-Research/ACR-Bulletin/2026/times-are-changing);
  [Diagnostic Imaging, Nov 2026](https://www.diagnosticimaging.com/view/addressing-radiology-workforce-crisis-shift-passive-ai-users-active-ai-creators-have-an-impact-)).
- **Skeptisisme produktivitas.** Alat yang hanya menambah alert justru menambah beban kognitif. Pertanyaan kunci bergeser
  menjadi "bisakah model ini diadaptasi dan divalidasi secara lokal dengan aman?"
  ([Diagnostic Imaging, Feb 2026](https://www.diagnosticimaging.com/view/inflection-point-ai-in-radiology-emerging-insights-2026);
  [CUNY, Mei 2026](https://issuenumberone.journalism.cuny.edu/2026/05/23/ai-promised-productivity-gains-for-radiologists-reality-is-far-more-complicated/)).
- **Konsensus RSNA 2026:** foundation model dengan output variabel butuh pendekatan validasi baru, dan ada risiko
  berkurangnya pengawasan radiolog ([Radiology 2026](https://pubs.rsna.org/doi/abs/10.1148/radiol.253974)).
- **Konteks LMIC/Indonesia (inferensi penulis, bukan klaim sumber):** teleradiologi informal sering mengirim *foto* film
  atau layar lewat aplikasi chat. Model yang dilatih pada citra digital terbukti turun performanya pada foto CXR (lihat P5, P6, P7).

## 2. Shortlist paper

## P1. Conformal Risk Control
Source: arXiv 2208.02814 | Year: 2022 | Angelopoulos, Bates, Fisch et al.
- WHY: conformal prediction klasik hanya menjamin *coverage*, padahal banyak tugas butuh kontrol risiko lain (mis. FNR).
- HOW: memilih ambang λ pada kalibrasi sehingga ekspektasi loss monoton terbatas ≤ α; ada perluasan untuk distribution shift (weighted).
- WHAT: jaminan marginal E[L] ≤ α. Penulis menyebut **weighted CRC dengan covariate shift yang diestimasi** sebagai pekerjaan lanjutan.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P2. Conformal Prediction Under Covariate Shift
Source: arXiv 1904.06019 | Year: 2019 | Tibshirani, Barber, Candès et al.
- WHY: exchangeability rusak bila distribusi X berubah antara kalibrasi dan uji.
- HOW: membobot skor kalibrasi dengan likelihood ratio w(x)=dP_test/dP_train, yang dapat diestimasi dari X target tak berlabel.
- WHAT: coverage tetap valid bila rasio diketahui; estimasi rasio diuji pada setting dimensi rendah.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P3. Generalization and Informativeness of Weighted CRC Under Covariate Shift
Source: arXiv 2501.11413 | Year: 2025 | Zecchin, Hellström, Park et al.
- WHY: weighted CRC jarang dianalisis dari sisi informativeness ketika bobot harus diestimasi.
- HOW: analisis teoretis (PAC-Bayes/generalization) untuk weighted CRC.
- WHAT: dasar teori. Belum ada aplikasi radiologi.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P4. Hybrid Decision Making via Conformal VLM-generated Guidance (CONFGUIDE)
Source: arXiv 2604.14980 | Year: 2026 | Banerjee, Sayin, Teso et al.
- WHY: dokter butuh panduan AI yang ringkas dan berisiko terkontrol.
- HOW: CRC pada prediksi patologi CXR multi-label dengan batas FNR, lalu hasilnya diteruskan ke VLM + dokter.
- WHAT: set prediksi dengan FNR terjamin, **tanpa penanganan covariate shift**.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P5. CheXphoto
Source: arXiv 2007.06199 | Year: 2020 | Phillips, Rajpurkar, Sabini et al.
- WHY: foto smartphone CXR memiliki artefak (glare, sudut, moiré) yang tidak ada di citra digital.
- HOW: >10.000 foto + transformasi sintetis dari CheXpert sebagai benchmark robustness.
- WHAT: benchmark publik; transformasi sintetis diakui sebagai proxy pengujian.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P6. CheXternal
Source: arXiv 2102.08660 | Year: 2021 | Rajpurkar, Joshi, Pareek et al.
- WHY: generalisasi model CXR ke foto dan rumah sakit eksternal.
- HOW: evaluasi 8 model pada foto CXR dan data eksternal.
- WHAT: penurunan performa signifikan pada foto; hanya sebagian model tetap setara radiolog.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P7. Recalibration for smartphone-captured CXR (Kuo et al.)
Source: npj Digital Medicine 2021, [PMC7884693](https://pmc.ncbi.nlm.nih.gov/articles/PMC7884693) | Year: 2021
- WHY: model digital turun akurasinya pada foto.
- HOW: rekalibrasi dengan <200 foto berlabel.
- WHAT: sebagian besar performa pulih, tetapi **butuh label target**.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P8. CoWA: Pathology Co-occurrence for Test-Time Adaptation in CXR
Source: arXiv 2607.03715 | Year: 2026 | Jeong, Choi, Kim et al.
- WHY: TTA umum dirancang untuk single-label dan mengabaikan dependensi label.
- HOW: memakai pola ko-okurensi penyakit sebagai sinyal keandalan untuk adaptasi tanpa label.
- WHAT: perbaikan AUROC di bawah domain shift, **tanpa jaminan risiko**.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P9. Deployment Audit of Conformal Triage under Prevalence Shift
Source: arXiv 2605.20956 | Year: 2026 | Li, Liu, Zhang et al.
- WHY: triase konformal bisa gagal saat prevalensi berubah di lokasi deployment.
- HOW: audit pada kohort NSCLC prevalensi rendah.
- WHAT: menunjukkan risiko sisi rilis, untuk **label/prevalence shift**, bukan covariate shift akuisisi citra.
  - Method weaknesses: not assessed (read scope: abstract_only)

## P10. CRC-Router: Risk-Constrained Routing for Medical Agentic AI
Source: arXiv 2609.30714 | Year: 2026 | Li, Jiang, Xu et al.
- WHY: sistem agen medis perlu routing aman (kapan otomatis, kapan ke manusia).
- HOW: routing berbasis CRC.
- WHAT: routing dengan batas risiko. Dari abstrak, tidak ada penanganan covariate shift akuisisi.
  - Method weaknesses: not assessed (read scope: abstract_only)

## 3. Sintesis lintas paper

- **Common WHY:** AI radiologi harus aman saat dipakai di lokasi baru, dengan beban radiolog yang benar-benar berkurang
  (bukan hanya menambah alert).
- **Divergent HOW:**
  1. Jaminan statistik (CRC/CP: P1–P4, P9, P10), umumnya mengasumsikan kalibrasi dan uji berdistribusi sama.
  2. Robustness/adaptasi (TTA, rekalibrasi: P5–P8) memperbaiki AUROC tetapi tanpa jaminan risiko, atau butuh label target.
  3. Teori weighted CRC (P2, P3) tanpa validasi pada citra medis berdimensi tinggi, di mana rasio densitas sulit diestimasi dan bobot ekstrem.
- **Strongest WHAT:** CRC memberi jaminan FNR yang praktis pada CXR multi-label (P4). Foto CXR menurunkan performa secara konsisten (P5–P7).
- **Unresolved global gap (target penelitian #1):** belum ada triase CXR yang (a) menjamin *miss rate* studi abnormal di lokasi
  target dengan covariate shift akuisisi (mis. proporsi foto-smartphone/low-dose berbeda), (b) hanya memakai citra target
  **tanpa label**, dan (c) menangani bobot ekstrem atau *effective sample size* (ESS) rendah secara eksplisit, sambil
  (d) mengukur penghematan beban kerja (auto-clear) di bawah jaminan itu.
