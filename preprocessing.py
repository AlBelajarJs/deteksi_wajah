"""Modul preprocessing bersama (Tugas Anggota 2).

Fungsi di file ini adalah SATU-SATUNYA definisi preprocessing yang dipakai
untuk training (Anggota 3) dan aplikasi Streamlit (Anggota 4), agar tidak
terjadi perbedaan preprocessing antara training dan inference.

Pipeline:
  deteksi wajah (MediaPipe BlazeFace) -> pilih wajah terbesar ->
  crop persegi dengan margin -> resize 128x128 -> grayscale uint8 ->
  ekstraksi fitur HOG + LBP.

Keputusan desain (lihat juga konfigurasi.json hasil pipeline):
  - Ukuran akhir 128x128: pada 224x224 HOG menghasilkan 26.244 fitur/sample,
    pada 128x128 menjadi 8.100 (dataset hanya 200 sampel, rawan overfitting).
  - Grayscale: menghilangkan shortcut warna pakaian/background antar-kelas.
  - Tanpa CLAHE: normalisasi kontras ditangani HOG block_norm L2-Hys.
    Keputusan ini didokumentasikan dan harus konsisten di aplikasi.
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from skimage.feature import hog, local_binary_pattern

# --------------------------------------------------------------------------
# Konfigurasi (satu sumber kebenaran untuk training & aplikasi)
# --------------------------------------------------------------------------

MODEL_PATH = "models/blaze_face_short_range.tflite"
MIN_CONFIDENCE = 0.5
MARGIN = 0.25          # perbesaran kotak wajah per sisi (25% lebar/tinggi kotak)
OUTPUT_SIZE = 128      # wajah akhir 128x128 piksel
EKSTENSI = (".jpg", ".jpeg", ".png")

# Parameter HOG
HOG_KWARGS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)

# Parameter LBP
LBP_P = 8
LBP_R = 1
LBP_METHOD = "uniform"
LBP_BIN = LBP_P + 2    # pola uniform untuk P=8 -> 10 bin histogram


@dataclass
class Deteksi:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    confidence: float
    jumlah_deteksi: int


def buat_detektor(model_path: str = MODEL_PATH, min_confidence: float = MIN_CONFIDENCE):
    """Membuat detektor wajah MediaPipe BlazeFace (mode gambar tunggal)."""
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def deteksi_wajah(detector, img_bgr: np.ndarray):
    """Deteksi semua wajah. Mengembalikan (Deteksi wajah terbesar | None, jml).

    Wajah dipilih berdasarkan luas kotak terbesar (subjek utama di depan
    kamera), bukan wajah kecil milik orang lain di latar belakang.
    Koordinat dikembalikan dalam piksel gambar asli.
    """
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hasil = detector.detect(mp_img)
    detections = hasil.detections or []
    if not detections:
        return None, 0

    def luas(d):
        bb = d.bounding_box
        return bb.width * bb.height

    terbaik = max(detections, key=luas)
    bb = terbaik.bounding_box
    det = Deteksi(
        x_min=max(0, int(bb.origin_x)),
        y_min=max(0, int(bb.origin_y)),
        x_max=min(w, int(bb.origin_x) + int(bb.width)),
        y_max=min(h, int(bb.origin_y) + int(bb.height)),
        confidence=float(terbaik.categories[0].score),
        jumlah_deteksi=len(detections),
    )
    return det, len(detections)


def crop_persegi(img_bgr: np.ndarray, det: Deteksi, margin: float = MARGIN):
    """Crop persegi di sekitar wajah, diperbesar `margin` per sisi.

    Sisi persegi = sisi terpanjang kotak wajah setelah diperbesar, dipusatkan
    pada tengah wajah, lalu digeser agar selalu berada di dalam gambar.
    Jika sisi melebihi dimensi gambar, sisi dipotong ke dimensi terkecil.
    """
    h, w = img_bgr.shape[:2]
    bw = det.x_max - det.x_min
    bh = det.y_max - det.y_min
    cx = (det.x_min + det.x_max) / 2
    cy = (det.y_min + det.y_max) / 2

    sisi = max(bw, bh) * (1 + 2 * margin)
    sisi = min(sisi, w, h)  # persegi tidak boleh melebihi gambar

    x0 = int(round(cx - sisi / 2))
    y0 = int(round(cy - sisi / 2))
    x0 = max(0, min(x0, w - int(round(sisi))))
    y0 = max(0, min(y0, h - int(round(sisi))))

    ukuran = int(round(sisi))
    crop = img_bgr[y0:y0 + ukuran, x0:x0 + ukuran]
    return crop, dict(x_crop=x0, y_crop=y0, sisi_crop=ukuran)


def ke_grayscale_resize(crop_bgr: np.ndarray, size: int = OUTPUT_SIZE) -> np.ndarray:
    """Ubah crop ke grayscale uint8 dan resize menjadi size x size."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def ekstrak_fitur(gray_uint8: np.ndarray) -> np.ndarray:
    """Ekstraksi HOG + histogram LBP dari wajah grayscale 128x128 (uint8).

    Mengembalikan vektor 1D float32: [fitur HOG (8.100), histogram LBP (10)].
    """
    gray_float = gray_uint8.astype(np.float64) / 255.0
    fitur_hog = hog(gray_float, **HOG_KWARGS)

    lbp = local_binary_pattern(gray_uint8, P=LBP_P, R=LBP_R, method=LBP_METHOD)
    hist_lbp, _ = np.histogram(
        lbp.ravel(), bins=LBP_BIN, range=(0, LBP_BIN), density=True
    )

    return np.concatenate([fitur_hog, hist_lbp]).astype(np.float32)


def proses_gambar(img_bgr: np.ndarray, detector):
    """Proses satu gambar BGR.

    Mengembalikan (wajah_gray_uint8, info) bila wajah terdeteksi,
    atau (None, info berisi alasan) bila gagal. Info selalu berisi
    jumlah deteksi agar kegagalan tercatat, bukan hilang diam-diam.
    """
    info = {"tinggi_asli": int(img_bgr.shape[0]), "lebar_asli": int(img_bgr.shape[1])}
    det, _ = deteksi_wajah(detector, img_bgr)
    if det is None:
        info.update(status="Gagal", keterangan="Tidak ada wajah terdeteksi", jumlah_deteksi=0)
        return None, info

    crop, info_crop = crop_persegi(img_bgr, det)
    wajah = ke_grayscale_resize(crop)
    info.update(
        status="Berhasil",
        keterangan="",
        jumlah_deteksi=det.jumlah_deteksi,
        confidence=round(det.confidence, 4),
        x_min=det.x_min, y_min=det.y_min, x_max=det.x_max, y_max=det.y_max,
        **info_crop,
    )
    return wajah, info


def proses_file(path: str, detector):
    """Proses satu file gambar dari disk. Mengembalikan (wajah|None, info)."""
    img = cv2.imread(path)
    if img is None:
        return None, {"status": "Gagal", "keterangan": "File tidak terbaca OpenCV",
                      "jumlah_deteksi": 0, "tinggi_asli": 0, "lebar_asli": 0}
    return proses_gambar(img, detector)
