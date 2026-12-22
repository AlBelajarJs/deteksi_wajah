# deteksi_wajah

Proyek klasifikasi wajah 4 anggota (Mawa, Verdy, Deo, Algifari).

- **Anggota 1 — Dataset & Quality Control:** pengumpulan 200 foto, pemeriksaan
  kualitas/duplikasi/label, statistik dataset (`analisis_dataset.py`,
  `hasil_pemeriksaan/`).
- **Anggota 2 — Preprocessing & Feature Extraction:** deteksi wajah MediaPipe,
  crop 128×128 grayscale, ekstraksi fitur HOG+LBP (`preprocessing.py`,
  `preprocessing_anggota2.py`, `hasil_preprocessing/`).
- **Anggota 3 — Modeling & Training:** SVM dan Extra Trees.
- **Anggota 4 — Evaluation & Application:** confusion matrix dan aplikasi Streamlit.

> Folder `Dataset wajah/` (dataset mentah Anggota 1) tidak dimasukkan ke
> GitHub karena ukurannya besar; tersedia di komputer masing-masing anggota.
> Hasil preprocessing Anggota 2 tetap disertakan agar pekerjaan bisa
> dilanjutkan tanpa dataset mentah.
