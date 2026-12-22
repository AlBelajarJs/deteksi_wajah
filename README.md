# deteksi_wajah

Proyek klasifikasi wajah 4 anggota (Mawa, Verdy, Deo, Algifari).

- **Anggota 1 — Dataset & Quality Control:** pengumpulan 200 foto, pemeriksaan
  kualitas/duplikasi/label, statistik dataset (`analisis_dataset.py`,
  `hasil_pemeriksaan/`).
- **Anggota 2 — Preprocessing & Feature Extraction:** deteksi wajah MediaPipe,
  crop 128×128 grayscale, ekstraksi fitur HOG+LBP (`preprocessing.py`,
  `preprocessing_anggota2.py`, `hasil_preprocessing/`).
- **Anggota 3 — Modeling & Training:** SVM dan Extra Trees (`train_model.py`,
  `models/`, `uji_foto_baru.py`).
- **Anggota 4 — Evaluation & Application:** evaluasi model, confusion matrix,
  analisis kesalahan klasifikasi (`evaluasi_model.py`, `reports/LAPORAN_EVALUASI.md`),
  serta aplikasi Streamlit (`app.py`).

## Menjalankan Aplikasi & Evaluasi

### Lokal (Python)

```bash
pip install -r requirements.txt
python evaluasi_model.py
streamlit run app.py --server.port 8095
```

### Docker / Docker Compose (Port 8095)

```bash
docker compose up --build
```

Aplikasi dapat diakses di `http://localhost:8095`.

> Folder `Dataset wajah/` (dataset mentah Anggota 1) tidak dimasukkan ke
> GitHub karena ukurannya besar; tersedia di komputer masing-masing anggota.
> Hasil preprocessing Anggota 2 tetap disertakan agar pekerjaan bisa
> dilanjutkan tanpa dataset mentah.
