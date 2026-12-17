# Proposal Penelitian #1 — ShiftGuard-CXR

**Judul kerja:** *ShiftGuard: Label-Free, Shift-Aware Conformal Risk Control for Workload-Budgeted Chest X-ray
Triage at Under-Resourced Deployment Sites*

## 1. Research Question (FINER)
**RQ utama.** Dapatkah sistem triase rontgen dada multi-label menjamin *miss rate* studi abnormal ≤ α di rumah sakit
target yang distribusi akuisisinya berbeda (foto-smartphone, low-dose/portabel, resolusi rendah), **hanya memakai citra
target tanpa label**, sambil tetap mengurangi beban baca radiolog (auto-clear studi normal)?

Sub-RQ:
1. Seberapa besar CRC standar (dikalibrasi di RS sumber) melanggar target risiko di bawah covariate shift akuisisi?
2. Apakah weighted CRC dengan rasio densitas yang diestimasi dari fitur jaringan memulihkan validitas, dan kapan gagal (ESS rendah)?
3. Apakah ShiftGuard (weighted CRC + margin empirical-Bernstein berbasis ESS + guard) memberi validitas *high-probability*,
   dan berapa biaya efisiensinya dibanding (a) oracle berlabel dan (b) rekalibrasi 200 label target?

| FINER | Penilaian |
|---|---|
| Feasible | Data publik (NIH ChestX-ray14 via MedMNIST-128), 1 GPU 8 GB, training < 1 jam |
| Interesting | Menjawab pertanyaan "bisakah divalidasi lokal dengan aman?" (Diagnostic Imaging 2026) |
| Novel | Weighted CRC dengan rasio yang diestimasi disebut *future work* oleh Angelopoulos dkk. (2022). Belum ada aplikasi untuk triase CXR multi-label + shift akuisisi |
| Ethical | Data de-identifikasi publik; triase tidak menggantikan radiolog; ada guard yang menolak auto-clear |
| Relevant | Teleradiologi LMIC (foto film via aplikasi chat), RS portabel/ICU |

## 2. Hipotesis
- **H1:** CRC (source) menghasilkan rata-rata miss rate target > α pada skenario T1/T2/T4.
- **H2:** Weighted CRC menurunkan pelanggaran rata-rata, tetapi tingkat pelanggaran per-deployment tetap tinggi saat ESS kecil.
- **H3:** ShiftGuard menjaga violation rate ≤ δ + toleransi pada semua skenario. Di T4 (support hampir tidak overlap)
  guard aktif dan sistem menolak auto-clear (fail-safe).
- **H4:** Auto-clear ShiftGuard berada di antara CRC-source (tidak valid) dan oracle, kompetitif dengan few-label (n=200)
  tanpa membutuhkan label.

## 3. Metode
1. **Model:** ConvNeXt-Tiny (ImageNet-12k→1k pretrained, timm), 14 label NIH, BCE, AdamW + OneCycle, bf16, 128 px.
   Dilatih pada **campuran akuisisi sumber** (80% bersih, 20% foto/low-dose/low-res, severitas 1–2).
2. **Shift deployment (simulasi CheXphoto-style, GPU):**
   - T1 *rural teleradiology*: 60% foto smartphone (sudut, glare, moiré, vignetting, gamma, blur, JPEG chat-app), sev. 1–3
   - T2 *portable/ICU*: 60% low-dose (noise kuantum, kontras turun)
   - T3 *mild*: shift ringan
   - T4 *extreme photo*: 100% foto sev. 3 (di luar support sumber → uji fail-safe)
3. **Skor triase:** studi di-auto-clear bila max_k p_k(x) < t. Loss: (i) study-miss (1 − sensitivitas tingkat studi),
   (ii) finding-level FNR.
4. **Rasio densitas:** StandardScaler → PCA-32 → logistic regression domain classifier (source-fit vs target-pool tak berlabel),
   w = P(T|z)/P(S|z), clipping kuantil 99.9%.
5. **ShiftGuard (usulan):**
   - weighted CRC per titik uji: (Σ w_i L_i(t) + w_test) / (W + w_test) ≤ α
   - + margin empirical-Bernstein dengan n_eff = (Σw)²/Σw², δ = 0.1 → kontrol *high-probability*
   - + guard: bila n_eff < 100 → t = 0 (semua studi ke radiolog)
6. **Pembanding:** CRC (source), CRC+UCB (source), Weighted CRC, Few-label CRC (200 studi target berlabel), Oracle target CRC.
7. **Protokol:** 100 pengulangan acak: val → 30% fit rasio / 70% kalibrasi; test (per skenario) → 50% pool tak berlabel / 50% evaluasi.
   α ∈ {0.05, 0.10} (study), {0.10, 0.20} (finding).
8. **Metrik:** rata-rata risiko terealisasi, violation rate P(risk > α), auto-clear rate (pengurangan beban), normal-clear,
   ESS, domain AUC, AUROC, ECE.

## 4. Devil's Advocate — Checkpoint 1 (dicatat otonom)
- *Shift sintetis, bukan foto nyata* → keterbatasan utama. Mitigasi: transformasi mengikuti CheXphoto (diakui sebagai
  benchmark), dengan 4 skenario dan severitas. Validasi pada CheXphoto nyata menjadi future work (butuh registrasi Stanford AIMI).
- *Asumsi covariate shift (P(Y|X) tetap)* bisa dilanggar bila korupsi menghapus sinyal penyakit (sev. 3). Ini justru diuji di T4.
- *Resolusi 128 px* menurunkan AUROC absolut; klaim penelitian ada pada **validitas risiko relatif antar-metode**, bukan SOTA AUROC.
- *Bobot konformal dihitung dengan PCA + LR*: estimasi rasio bisa bias. Margin ESS dan guard dirancang untuk kasus ini.
Verdict: PASS (tidak ada isu CRITICAL); keterbatasan dicatat.
