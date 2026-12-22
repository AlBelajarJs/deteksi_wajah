# Hasil Tugas Anggota 2 — Preprocessing & Feature Extraction

## Cara menjalankan ulang

Dari folder proyek (`deteksi_wajah/`):

```bash
python preprocessing_anggota2.py
```

Dependensi: `requirements_anggota2.txt`. Model detektor disimpan di
`models/blaze_face_short_range.tflite` (MediaPipe BlazeFace) — jangan dihapus,
karena aplikasi Anggota 4 membutuhkannya.

## Pipeline yang dipakai (persis, jangan diubah sepihak)

1. Deteksi wajah MediaPipe BlazeFace, confidence minimum 0,5.
2. Wajah dipilih berdasarkan luas kotak terbesar.
3. Crop persegi dengan margin 25% per sisi.
4. Resize ke **128×128**, konversi **grayscale uint8**.
5. Tanpa CLAHE (normalisasi kontras ditangani HOG `L2-Hys`).
6. Fitur = **HOG (8.100 nilai) + histogram LBP uniform (10 nilai) = 8.110**.

Seluruh parameter tersimpan di `konfigurasi.json` dan di `preprocessing.py`.
**Anggota 4 wajib memakai fungsi dari `preprocessing.py`**
(`buat_detektor`, `proses_file`/`proses_gambar`, `ekstrak_fitur`) agar
preprocessing aplikasi sama persis dengan training.

## Hasil run terakhir

| Kelas | Input | Berhasil | Gagal | Berhasil (%) |
|---|---:|---:|---:|---:|
| Mawa | 50 | 50 | 0 | 100 |
| Verdy | 50 | 50 | 0 | 100 |
| Deo | 50 | 50 | 0 | 100 |
| Algifari | 50 | 50 | 0 | 100 |
| **Total** | **200** | **200** | **0** | **100** |

Confidence deteksi berkisar 0,754–0,981. Tidak ada foto multi-wajah yang
terdeteksi pada threshold ini.

## Output untuk anggota berikutnya

| File | Untuk siapa | Isi |
|---|---|---|
| `fitur/fitur_hog_lbp.npz` | Anggota 3 | `X` (200×8110 float32), `y` (200,), `label_names`, `file_asli` |
| `wajah_crop/<Kelas>/*.png` | Anggota 3/4 | 200 wajah hasil crop 128×128 grayscale |
| `manifest_preprocessing.csv` | Anggota 1/3/4 | Penelusuran per foto: bbox, confidence, status |
| `laporan_kegagalan.csv` | Anggota 1 | Kosong (header saja) — tidak ada kegagalan |
| `statistik_preprocessing.csv` | Laporan | Keberhasilan deteksi per kelas |
| `perbandingan_sebelum_sesudah/<Kelas>.png` | Laporan | Asli+kotak deteksi vs hasil crop |
| `konfigurasi.json` | Semua | Seluruh parameter pipeline |

### Contoh memuat fitur (Anggota 3)

```python
import numpy as np

data = np.load("hasil_preprocessing/fitur/fitur_hog_lbp.npz", allow_pickle=False)
X, y = data["X"], data["y"]
label_names = list(data["label_names"])   # ['Algifari', 'Deo', 'Mawa', 'Verdy']
file_asli = list(data["file_asli"])       # asal tiap baris, untuk analisis kesalahan
```

Mapping label: `0=Algifari, 1=Deo, 2=Mawa, 3=Verdy`. Scaling/reduksi dimensi
dilakukan Anggota 3 **setelah** split dan hanya dipasang (fit) pada data latih.

## Catatan penting / keputusan yang masih terbuka

1. **Folder `duplikat_ditemukan/Verdy` (15 gambar) tidak diproses** agar
   tidak bocor antara train dan test. Jika nanti diputuskan dipakai,
   pipeline harus dijalankan ulang.
2. **11 foto berpotensi buram dari pemeriksaan Anggota 1 tetap ikut**
   (Mawa `44.jpg`, `45.jpg`; Deo `30.jpg`, `31.jpg`, `32.jpg`, `38.jpg`,
   `44.jpg`, `45.jpg`, `48.jpg`, `49.jpg`, `50.jpg`) karena wajahnya berhasil
   dideteksi. Jika Anggota 1 memutuskan membuangnya, barisnya dapat difilter
   dari `file_asli` pada file fitur, atau pipeline dijalankan ulang setelah
   foto diganti.
3. Verifikasi label manual tetap tugas Anggota 1; preprocessing tidak
   memeriksa identitas orang di dalam foto.
