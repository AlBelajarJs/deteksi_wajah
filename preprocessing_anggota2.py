"""Pipeline batch Tugas Anggota 2: Preprocessing & Feature Extraction.

Menjalankan deteksi wajah -> crop persegi -> resize 128x128 grayscale ->
ekstraksi HOG+LBP untuk seluruh dataset utama, lalu menyimpan:

  hasil_preprocessing/
    wajah_crop/<Kelas>/<nama>.png     wajah hasil preprocessing (128x128)
    fitur/fitur_hog_lbp.npz           X, y, label_names, file_asli (untuk Anggota 3)
    manifest_preprocessing.csv        penelusuran per foto (untuk Anggota 1 & 4)
    laporan_kegagalan.csv             hanya foto yang gagal (untuk Anggota 1)
    statistik_preprocessing.csv       keberhasilan deteksi per kelas
    perbandingan_sebelum_sesudah/     contact sheet asli vs deteksi vs crop
    konfigurasi.json                  seluruh parameter yang dipakai

Folder `duplikat_ditemukan` TIDAK diproses (lihat analisis Anggota 1):
di dalamnya ada 15 near-duplicate Verdy yang dapat membocorkan data
antara train dan test bila ikut masuk.

Jalankan dari folder proyek:  python preprocessing_anggota2.py
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import preprocessing as pp

ROOT = Path(__file__).parent
DATASET = ROOT / "Dataset wajah"
OUTPUT = ROOT / "hasil_preprocessing"
FOLDER_CROP = OUTPUT / "wajah_crop"
FOLDER_FITUR = OUTPUT / "fitur"
FOLDER_BANDING = OUTPUT / "perbandingan_sebelum_sesudah"
for folder in (FOLDER_CROP, FOLDER_FITUR, FOLDER_BANDING):
    folder.mkdir(parents=True, exist_ok=True)

# Urutan kelas sama dengan analisis_dataset.py (Anggota 1). Folder di luar
# daftar ini (mis. duplikat_ditemukan) sengaja tidak diproses.
KELAS = ["Mawa", "Verdy", "Deo", "Algifari"]

# Mapping label mengikuti urutan alfabetis (seperti sklearn LabelEncoder).
# Disimpan di file fitur agar Anggota 3/4 tidak menebak-nebak arti label.
LABEL_NAMES = sorted(KELAS)
label_ke_kode = {nama: i for i, nama in enumerate(LABEL_NAMES)}

# Setiap contoh per kelas ditampilkan di contact sheet perbandingan.
JUMLAH_CONTOH_BANDING = 6
UKURAN_THUMB = 256


def contact_sheet(kelas: str, contoh: list) -> Path:
    """Susun gambar: [asli+kotak deteksi | hasil crop] untuk beberapa foto."""
    baris = []
    for item in contoh:
        asli = item["gambar_asli"].copy()
        det = item["deteksi"]
        cv2.rectangle(asli, (det.x_min, det.y_min), (det.x_max, det.y_max), (0, 255, 0), 10)
        h, w = asli.shape[:2]
        skala = UKURAN_THUMB / max(h, w)
        asli_kecil = cv2.resize(asli, (max(1, int(w * skala)), max(1, int(h * skala))))
        kanvas_kiri = np.zeros((UKURAN_THUMB, UKURAN_THUMB, 3), dtype=np.uint8)
        kh, kw = asli_kecil.shape[:2]
        kanvas_kiri[(UKURAN_THUMB - kh) // 2:(UKURAN_THUMB - kh) // 2 + kh,
                    (UKURAN_THUMB - kw) // 2:(UKURAN_THUMB - kw) // 2 + kw] = asli_kecil

        crop_kecil = cv2.resize(item["wajah"], (UKURAN_THUMB, UKURAN_THUMB))
        crop_bgr = cv2.cvtColor(crop_kecil, cv2.COLOR_GRAY2BGR)
        baris.append(np.hstack([kanvas_kiri, crop_bgr]))

    sheet = np.vstack(baris) if baris else np.zeros((1, 1, 3), dtype=np.uint8)
    path = FOLDER_BANDING / f"{kelas}.png"
    cv2.imwrite(str(path), sheet)
    return path


def main():
    detector = pp.buat_detektor()
    manifest = []
    statistik = []
    daftar_fitur = []
    daftar_label = []
    daftar_file_asli = []

    print("=" * 60)
    print(" PREPROCESSING & FEATURE EXTRACTION (ANGGOTA 2)")
    print("=" * 60)

    for kelas in KELAS:
        folder = DATASET / kelas
        gambar = sorted(f for f in folder.iterdir()
                        if f.is_file() and f.suffix.lower() in pp.EKSTENSI)
        (FOLDER_CROP / kelas).mkdir(parents=True, exist_ok=True)
        contoh_banding = []
        berhasil = 0
        multi = 0

        for file in gambar:
            wajah, info = pp.proses_file(str(file), detector)
            nama_hasil = f"{file.stem}.png" if info["status"] == "Berhasil" else ""

            if wajah is not None:
                cv2.imwrite(str(FOLDER_CROP / kelas / nama_hasil), wajah)
                daftar_fitur.append(pp.ekstrak_fitur(wajah))
                daftar_label.append(label_ke_kode[kelas])
                daftar_file_asli.append(f"Dataset wajah/{kelas}/{file.name}")
                berhasil += 1
                if info["jumlah_deteksi"] > 1:
                    multi += 1
                if len(contoh_banding) < JUMLAH_CONTOH_BANDING:
                    contoh_banding.append({
                        "gambar_asli": cv2.imread(str(file)),
                        "deteksi": pp.Deteksi(info["x_min"], info["y_min"],
                                               info["x_max"], info["y_max"],
                                               info["confidence"], info["jumlah_deteksi"]),
                        "wajah": wajah,
                    })

            manifest.append({
                "Kelas": kelas,
                "Nama File Asli": file.name,
                "Lebar Asli": info.get("lebar_asli", 0),
                "Tinggi Asli": info.get("tinggi_asli", 0),
                "Jumlah Deteksi": info.get("jumlah_deteksi", 0),
                "Confidence": info.get("confidence", ""),
                "X Min": info.get("x_min", ""),
                "Y Min": info.get("y_min", ""),
                "X Max": info.get("x_max", ""),
                "Y Max": info.get("y_max", ""),
                "Sisi Crop": info.get("sisi_crop", ""),
                "File Hasil": f"wajah_crop/{kelas}/{nama_hasil}" if nama_hasil else "",
                "Status": info["status"],
                "Keterangan": info["keterangan"],
            })

        contact_sheet(kelas, contoh_banding)
        statistik.append({
            "Kelas": kelas,
            "Jumlah Input": len(gambar),
            "Berhasil": berhasil,
            "Gagal": len(gambar) - berhasil,
            "Persentase Berhasil": round(berhasil / len(gambar) * 100, 2) if gambar else 0,
            "Foto Multi-Wajah": multi,
        })
        print(f"{kelas}: {berhasil}/{len(gambar)} berhasil"
              f" ({statistik[-1]['Persentase Berhasil']}%), multi-wajah: {multi}")

    detector.close()

    # --- Simpan laporan ---------------------------------------------------
    df_manifest = pd.DataFrame(manifest)
    df_manifest.to_csv(OUTPUT / "manifest_preprocessing.csv", index=False)
    df_manifest[df_manifest["Status"] == "Gagal"].to_csv(
        OUTPUT / "laporan_kegagalan.csv", index=False)

    df_statistik = pd.DataFrame(statistik)
    df_statistik.to_csv(OUTPUT / "statistik_preprocessing.csv", index=False)

    X = np.vstack(daftar_fitur).astype(np.float32)
    y = np.array(daftar_label, dtype=np.int64)
    assert np.isfinite(X).all(), "Fitur mengandung NaN/inf!"
    np.savez_compressed(
        FOLDER_FITUR / "fitur_hog_lbp.npz",
        X=X, y=y,
        label_names=np.array(LABEL_NAMES),
        file_asli=np.array(daftar_file_asli),
    )

    konfigurasi = {
        "detektor": "MediaPipe BlazeFace (Tasks API, mode IMAGE)",
        "file_model": pp.MODEL_PATH,
        "min_confidence": pp.MIN_CONFIDENCE,
        "pemilihan_wajah": "kotak terbesar",
        "margin_crop": pp.MARGIN,
        "ukuran_output": [pp.OUTPUT_SIZE, pp.OUTPUT_SIZE],
        "mode_output": "grayscale uint8",
        "clahe": False,
        "hog": pp.HOG_KWARGS,
        "lbp": {"P": pp.LBP_P, "R": pp.LBP_R, "method": pp.LBP_METHOD,
                "bin_histogram": pp.LBP_BIN},
        "dimensi_fitur": int(X.shape[1]),
        "label_names": LABEL_NAMES,
        "folder_duplikat_ditemukan_diproses": False,
    }
    (OUTPUT / "konfigurasi.json").write_text(
        json.dumps(konfigurasi, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print(df_statistik.to_string(index=False))
    print(f"\nTotal berhasil: {len(y)}/{len(manifest)}")
    print(f"Bentuk fitur X: {X.shape}, y: {y.shape}")
    print(f"Laporan tersimpan di: {OUTPUT}")


if __name__ == "__main__":
    main()
