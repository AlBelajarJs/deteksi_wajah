# Laporan Evaluasi Model ExtraTreesClassifier (5 Kelas + CLAHE + Alignment)

- **Algoritma:** `ExtraTreesClassifier`
- **Urutan Label (`model.classes_`):** `['Algifari', 'Deo', 'Mawa', 'Tidak Dikenali', 'Verdy']`
- **Fitur Terpilih:** `lbp_spatial` (160 dimensi)
- **Normalisasi Cahaya:** `CLAHE` (True) & **Alignment Mata:** `True`
- **Hyperparameter Terbaik:** `{'n_estimators': '250', 'max_depth': '14', 'min_samples_leaf': '2', 'min_samples_split': '2', 'max_features': '0.25', 'class_weight': 'balanced_subsample'}`
- **Batas Probabilitas (Validasi):** `0.32`
- **Batas Selisih Rank 1-2 (Validasi):** `0.02`
- **Persen Wajah Asing Lolos (Test Murni):** `15.0%`
- **Persen Wajah Terdaftar Tertolak (Clean / Sesi Berbeda):** `2.5% / 15.83%`

## 1. Perbandingan Fitur (HOG vs LBP dengan CLAHE & Alignment)

| Metode | Dimensi | CV Clean | CV Sesi Berbeda | Val Clean | Val Sesi Berbeda | Skor Gabungan |
|---|---:|---:|---:|---:|---:|---:|
| `lbp_spatial` | 160 | 90.67% | 83.89% | 94.00% | 88.33% | 89.22% |
| `hog_lbp` | 8110 | 79.33% | 78.89% | 94.00% | 92.33% | 86.14% |
| `hog` | 8100 | 79.33% | 79.56% | 94.00% | 91.33% | 86.06% |
| `lbp_global` | 10 | 78.00% | 69.11% | 80.00% | 71.33% | 74.61% |

## 2. Akurasi Per Orang (Sebelum vs Sesudah Perbaikan)

| Kelas / Uji | Sebelum (Clean) | Sesudah (Clean) | Sebelum (Sesi Berbeda) | Sesudah (Sesi Berbeda) |
|---|---:|---:|---:|---:|
| Algifari | 100.00% | 100.00% | 58.33% | 78.33% |
| Deo | 100.00% | 100.00% | 56.67% | 73.33% |
| Mawa | 100.00% | 100.00% | 71.67% | 85.00% |
| Verdy | 100.00% | 90.00% | 100.00% | 98.33% |
| Orang Asing (di luar tidak_dikenali) | 0.00% | 85.00% | 0.00% | 85.00% |

## 3. Confusion Matrix & Perbandingan Crop Salah

- Test Clean (N=50): `reports/confusion_matrix_extra_trees.png`
- Test Sesi Berbeda + Orang Asing Terpisah: `reports/confusion_matrix_webcam.png`
- Grafik Perbandingan: `reports/perbandingan_akurasi_sebelum_sesudah.png`
- Perbandingan Crop Salah vs Training: `reports/perbandingan_crop_salah_vs_train.png`
