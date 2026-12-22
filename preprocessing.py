"""Modul preprocessing bersama (Tugas Anggota 2 & Integrasi Anggota 4).

Fungsi di file ini adalah SATU-SATUNYA definisi preprocessing yang dipakai
untuk training dan aplikasi Streamlit (upload & live detection), agar tidak
terjadi perbedaan preprocessing antara training dan inference.

Pipeline:
  deteksi wajah (MediaPipe BlazeFace) -> luruskan wajah berdasarkan posisi
  kedua mata (eye keypoints) -> crop persegi dengan margin 25% -> resize
  128x128 grayscale uint8 -> ekstraksi fitur (HOG atau LBP).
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
LBP_GRID = 4           # grid spasial 4x4 -> 16 * 10 = 160 fitur
CLAHE_CLIP_LIMIT = 1.5
CLAHE_TILE_GRID = (8, 8)


@dataclass
class Deteksi:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    confidence: float
    jumlah_deteksi: int
    sudut_mata: float = 0.0


def buat_detektor(model_path: str = MODEL_PATH, min_confidence: float = MIN_CONFIDENCE):
    """Membuat detektor wajah MediaPipe BlazeFace (mode gambar tunggal)."""
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def _hitung_sudut_mata(detection, width: int, height: int) -> float:
    """Menghitung sudut kemiringan (derajat) garis antar dua mata BlazeFace."""
    kps = getattr(detection, "keypoints", None) or []
    if len(kps) < 2:
        return 0.0
    p0 = (float(kps[0].x) * width, float(kps[0].y) * height)
    p1 = (float(kps[1].x) * width, float(kps[1].y) * height)
    left_p, right_p = (p0, p1) if p0[0] < p1[0] else (p1, p0)
    dx = right_p[0] - left_p[0]
    dy = right_p[1] - left_p[1]
    if abs(dx) < 1e-6:
        return 0.0
    return float(np.degrees(np.arctan2(dy, dx)))


def deteksi_semua_wajah(detector, img_bgr: np.ndarray) -> list[Deteksi]:
    """Deteksi seluruh wajah pada gambar BGR, diurutkan dari luas kotak terbesar."""
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hasil = detector.detect(mp_img)
    detections = hasil.detections or []
    if not detections:
        return []

    def luas(d):
        bb = d.bounding_box
        return bb.width * bb.height

    terurut = sorted(detections, key=luas, reverse=True)
    daftar = []
    for d in terurut:
        bb = d.bounding_box
        x_min = max(0, int(bb.origin_x))
        y_min = max(0, int(bb.origin_y))
        x_max = min(w, int(bb.origin_x) + int(bb.width))
        y_max = min(h, int(bb.origin_y) + int(bb.height))
        if x_max <= x_min or y_max <= y_min:
            continue
        daftar.append(
            Deteksi(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=float(d.categories[0].score),
                jumlah_deteksi=len(detections),
                sudut_mata=_hitung_sudut_mata(d, w, h),
            )
        )
    return daftar


def deteksi_wajah(detector, img_bgr: np.ndarray):
    """Deteksi wajah utama (luas kotak terbesar). Mengembalikan (Deteksi | None, jml)."""
    daftar = deteksi_semua_wajah(detector, img_bgr)
    if not daftar:
        return None, 0
    return daftar[0], daftar[0].jumlah_deteksi


def luruskan_sekitar_wajah(img_bgr: np.ndarray, det: Deteksi) -> np.ndarray:
    """Meluruskan orientasi wajah pada gambar berdasarkan sudut mata sebelum crop."""
    if abs(det.sudut_mata) < 0.5:
        return img_bgr
    h, w = img_bgr.shape[:2]
    cx = (det.x_min + det.x_max) / 2.0
    cy = (det.y_min + det.y_max) / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), det.sudut_mata, 1.0)
    return cv2.warpAffine(
        img_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def luruskan_crop_wajah(gray_uint8: np.ndarray, detector) -> np.ndarray:
    """Meluruskan crop wajah 128x128 grayscale memakai detektor BlazeFace yang sama."""
    bgr = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2BGR)
    det, _ = deteksi_wajah(detector, bgr)
    if det is None or abs(det.sudut_mata) < 0.5:
        return gray_uint8
    h, w = gray_uint8.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), det.sudut_mata, 1.0)
    return cv2.warpAffine(
        gray_uint8, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def crop_persegi(img_bgr: np.ndarray, det: Deteksi, margin: float = MARGIN):
    """Crop persegi di sekitar wajah, diperbesar `margin` per sisi."""
    h, w = img_bgr.shape[:2]
    bw = det.x_max - det.x_min
    bh = det.y_max - det.y_min
    cx = (det.x_min + det.x_max) / 2
    cy = (det.y_min + det.y_max) / 2

    sisi = max(bw, bh) * (1 + 2 * margin)
    sisi = min(sisi, w, h)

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


def terapkan_clahe(gray_uint8: np.ndarray) -> np.ndarray:
    """Menyamakan pencahayaan dan kontras lokal menggunakan CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(gray_uint8)


def ekstrak_fitur_hog(gray_uint8: np.ndarray) -> np.ndarray:
    """Ekstraksi fitur HOG (8.100 dimensi) dari wajah grayscale 128x128."""
    gray_float = gray_uint8.astype(np.float64) / 255.0
    return hog(gray_float, **HOG_KWARGS).astype(np.float32)


def ekstrak_fitur_lbp_global(gray_uint8: np.ndarray) -> np.ndarray:
    """Ekstraksi histogram LBP uniform global (10 bin) dari wajah 128x128."""
    lbp = local_binary_pattern(gray_uint8, P=LBP_P, R=LBP_R, method=LBP_METHOD)
    hist_lbp, _ = np.histogram(
        lbp.ravel(), bins=LBP_BIN, range=(0, LBP_BIN), density=True
    )
    return hist_lbp.astype(np.float32)


def ekstrak_fitur_lbp_spatial(gray_uint8: np.ndarray, grid: int = LBP_GRID) -> np.ndarray:
    """Ekstraksi histogram LBP uniform berbasis grid spasial (4x4 x 10 = 160 dimensi)."""
    h, w = gray_uint8.shape[:2]
    lbp = local_binary_pattern(gray_uint8, P=LBP_P, R=LBP_R, method=LBP_METHOD)
    gh, gw = h // grid, w // grid
    hists = []
    for r in range(grid):
        for c in range(grid):
            patch = lbp[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]
            hist, _ = np.histogram(
                patch.ravel(), bins=LBP_BIN, range=(0, LBP_BIN), density=True
            )
            hists.append(hist)
    return np.concatenate(hists).astype(np.float32)


def ekstrak_fitur(gray_uint8: np.ndarray, metode: str = "lbp_spatial") -> np.ndarray:
    """Fungsi ekstraksi fitur tunggal untuk training dan live detection.

    Pilihan metode:
      - "hog": HOG 8.100 dimensi
      - "lbp_global": LBP uniform global 10 dimensi
      - "lbp_spatial": LBP uniform grid 4x4 (160 dimensi)
      - "hog_lbp": gabungan HOG + LBP global (8.110 dimensi)
    """
    if metode == "hog":
        return ekstrak_fitur_hog(gray_uint8)
    if metode == "lbp_global":
        return ekstrak_fitur_lbp_global(gray_uint8)
    if metode == "lbp_spatial":
        return ekstrak_fitur_lbp_spatial(gray_uint8)
    if metode == "hog_lbp":
        return np.concatenate([
            ekstrak_fitur_hog(gray_uint8),
            ekstrak_fitur_lbp_global(gray_uint8),
        ]).astype(np.float32)
    raise ValueError(f"Metode ekstraksi fitur tidak dikenal: {metode}")


def _bangun_hasil_wajah(
    img_bgr: np.ndarray,
    det: Deteksi,
    align: bool = True,
    apply_clahe: bool = True,
) -> tuple[np.ndarray, dict]:
    """Luruskan wajah, crop persegi, resize 128x128 grayscale, CLAHE, dan susun metadata."""
    sumber_bgr = luruskan_sekitar_wajah(img_bgr, det) if align else img_bgr
    crop, info_crop = crop_persegi(sumber_bgr, det)
    wajah = ke_grayscale_resize(crop)
    if apply_clahe:
        wajah = terapkan_clahe(wajah)
    info = {
        "tinggi_asli": int(img_bgr.shape[0]),
        "lebar_asli": int(img_bgr.shape[1]),
        "status": "Berhasil",
        "keterangan": "",
        "jumlah_deteksi": det.jumlah_deteksi,
        "confidence": round(det.confidence, 4),
        "sudut_mata": round(det.sudut_mata, 2),
        "clahe": bool(apply_clahe),
        "x_min": det.x_min,
        "y_min": det.y_min,
        "x_max": det.x_max,
        "y_max": det.y_max,
        **info_crop,
    }
    return wajah, info


def proses_semua_wajah(
    img_bgr: np.ndarray,
    detector,
    align: bool = True,
    apply_clahe: bool = True,
) -> list[tuple[np.ndarray, dict]]:
    """Proses seluruh wajah terdeteksi pada satu gambar BGR."""
    daftar = deteksi_semua_wajah(detector, img_bgr)
    return [_bangun_hasil_wajah(img_bgr, det, align=align, apply_clahe=apply_clahe) for det in daftar]


def augmentasi_wajah_training(gray_uint8: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Hasilkan variasi augmentasi realistis pada crop wajah 128x128 grayscale.

    Hanya digunakan pada data training setelah split sebelum CLAHE:
    - asli, flip horizontal
    - terang-gelap (0.70, 0.85, 1.15, 1.30, gamma redup)
    - rotasi kecil (-8, +8 derajat)
    - variasi jarak lebih jauh (zoom out)
    - sedikit blur (Gaussian 3x3) dan kombinasi flip+gelap
    """
    h, w = gray_uint8.shape[:2]
    pusat = (w / 2.0, h / 2.0)

    def skala_cahaya(img, alpha):
        return np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    def gamma_shift(img, gamma):
        return np.clip(((img.astype(np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)

    def rotasi(img, sudut):
        mat = cv2.getRotationMatrix2D(pusat, sudut, 1.0)
        return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def zoom_out(img, pad=12):
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return cv2.resize(padded, (w, h), interpolation=cv2.INTER_AREA)

    flipped = cv2.flip(gray_uint8, 1)
    return [
        ("asli", gray_uint8),
        ("flip", flipped),
        ("gelap_070", skala_cahaya(gray_uint8, 0.70)),
        ("gelap_085", skala_cahaya(gray_uint8, 0.85)),
        ("terang_115", skala_cahaya(gray_uint8, 1.15)),
        ("terang_130", skala_cahaya(gray_uint8, 1.30)),
        ("gamma_15", gamma_shift(gray_uint8, 1.5)),
        ("rot_-8", rotasi(gray_uint8, -8.0)),
        ("rot_+8", rotasi(gray_uint8, 8.0)),
        ("zoom_out", zoom_out(gray_uint8, pad=12)),
        ("blur", cv2.GaussianBlur(gray_uint8, (3, 3), sigmaX=0.9)),
        ("flip_gelap", skala_cahaya(flipped, 0.85)),
    ]


def proses_gambar(img_bgr: np.ndarray, detector, align: bool = True, apply_clahe: bool = True):
    """Proses satu gambar BGR (mengembalikan wajah terbesar atau None jika gagal)."""
    hasil = proses_semua_wajah(img_bgr, detector, align=align, apply_clahe=apply_clahe)
    if not hasil:
        return None, {
            "tinggi_asli": int(img_bgr.shape[0]),
            "lebar_asli": int(img_bgr.shape[1]),
            "status": "Gagal",
            "keterangan": "Tidak ada wajah terdeteksi",
            "jumlah_deteksi": 0,
        }
    return hasil[0]


def proses_file(path: str, detector, align: bool = True, apply_clahe: bool = True):
    """Proses satu file gambar dari disk. Mengembalikan (wajah|None, info)."""
    img = cv2.imread(path)
    if img is None:
        return None, {
            "status": "Gagal",
            "keterangan": "File tidak terbaca OpenCV",
            "jumlah_deteksi": 0,
            "tinggi_asli": 0,
            "lebar_asli": 0,
        }
    return proses_gambar(img, detector, align=align, apply_clahe=apply_clahe)
