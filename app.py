"""app.py
Aplikasi Streamlit — Klasifikasi Wajah 4 Anggota (HANYA ExtraTreesClassifier).

Fitur utama:
1. Live Deteksi (WebRTC real-time):
   - Multi-wajah, setiap wajah diberi kotak hijau, nama (dari `model.classes_`),
     dan confidence.
   - Stabilisasi prediksi menggunakan rata-rata probabilitas 10 frame terakhir
     per wajah (`FaceTrackSmoother`).
   - Jika tidak ada wajah di frame, tidak ada kotak yang ditampilkan.
2. Tombol "Capture":
   - Mengunci tepat frame terakhir yang terlihat (beserta kotak, nama, dan
     confidence) dan menghentikan live sementara.
   - Jika tidak ada wajah saat tombol ditekan, menampilkan pesan dan live tetap
     berjalan.
3. Tombol "Lanjutkan Live":
   - Menghapus foto terkunci dan menyalakan live deteksi lagi tanpa restart.
4. Upload Gambar & Evaluasi Model / Confusion Matrix.

Jalankan:
    streamlit run app.py --server.port 8095
"""

from collections import deque
from datetime import datetime
import hashlib
import io
import json
import threading
import warnings
from pathlib import Path

import av
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import InconsistentVersionWarning
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

import preprocessing as pp


ROOT = Path(__file__).resolve().parent
PATH_METRICS = ROOT / "models" / "metrics.json"
PATH_MODEL = ROOT / "models" / "extra_trees_hog_lbp.joblib"
FOLDER_REPORT = ROOT / "reports"

LABEL_TIDAK_DIKENALI = "Tidak Dikenali"
SMOOTHING_WINDOW = 10
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


st.set_page_config(
    page_title="Identifikasi Wajah 4 Anggota",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def muat_detektor_wajah():
    """Memuat detektor wajah MediaPipe BlazeFace (satu kali per sesi server)."""
    return pp.buat_detektor(model_path=str(ROOT / pp.MODEL_PATH), min_confidence=pp.MIN_CONFIDENCE)


@st.cache_resource
def _muat_model_extratrees_cached(
    model_path_str: str,
    model_mtime: float,
    metrics_path_str: str,
    metrics_mtime: float,
) -> tuple[ExtraTreesClassifier, list[str], str, float, float, str]:
    """Memuat ExtraTreesClassifier langsung dari file `.joblib` terbaru (kunci cache = path + mtime)."""
    model_path = Path(model_path_str)
    metrics_path = Path(metrics_path_str)
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    feature_method = str(metrics.get("feature_method", "lbp_spatial"))
    kal = metrics.get("calibrated_thresholds", {})
    conf_threshold = float(kal.get("confidence_threshold", 0.32))
    margin_threshold = float(kal.get("margin_threshold", 0.02))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        loaded = joblib.load(model_path)
    if any(issubclass(w.category, InconsistentVersionWarning) for w in caught):
        msgs = "; ".join(str(w.message) for w in caught)
        raise RuntimeError(f"Versi scikit-learn model tidak cocok: {msgs}")
    if not isinstance(loaded, ExtraTreesClassifier):
        raise TypeError(f"Model harus ExtraTreesClassifier, bukan {type(loaded).__name__}")

    _ = loaded.predict_proba(np.zeros((1, loaded.n_features_in_), dtype=np.float32))
    label_names = [str(c) for c in loaded.classes_]
    waktu_diubah = datetime.fromtimestamp(model_mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    print(
        f"[STARTUP] Model dimuat: path={model_path.resolve()} | "
        f"waktu_diubah={waktu_diubah} | model.classes_={label_names} | "
        f"fitur={feature_method} | conf_threshold={conf_threshold} | margin_threshold={margin_threshold}",
        flush=True,
    )
    return loaded, label_names, feature_method, conf_threshold, margin_threshold, waktu_diubah


def muat_model_extratrees() -> tuple[ExtraTreesClassifier, list[str], str, float, float, str]:
    """Memastikan model terbaru di disk yang dimuat berdasarkan mtime file."""
    model_path = PATH_MODEL.resolve()
    metrics_path = PATH_METRICS.resolve()
    model_mtime = model_path.stat().st_mtime
    metrics_mtime = metrics_path.stat().st_mtime if metrics_path.exists() else 0.0
    return _muat_model_extratrees_cached(
        str(model_path), model_mtime, str(metrics_path), metrics_mtime
    )


@st.cache_data
def muat_artefak_evaluasi() -> dict:
    """Memuat metrics.json dan CSV hasil perbandingan fitur/tuning jika tersedia."""
    artefak = {}
    if PATH_METRICS.exists():
        artefak["metrics"] = json.loads(PATH_METRICS.read_text(encoding="utf-8"))
    for key, filename in (
        ("fitur", "perbandingan_fitur_hog_lbp.csv"),
        ("tuning", "hasil_tuning_extratrees.csv"),
    ):
        p = FOLDER_REPORT / filename
        if p.exists():
            artefak[key] = pd.read_csv(p)
    return artefak


@st.cache_resource
def _dapatkan_lock_detektor() -> threading.Lock:
    """Lock thread-safe untuk detektor MediaPipe saat diakses callback WebRTC."""
    return threading.Lock()


class FaceTrackSmoother:
    """Melacak wajah antar-frame dan merata-ratakan probabilitas N frame terakhir."""

    def __init__(self, window_size: int = SMOOTHING_WINDOW, max_missed: int = 8):
        self.window_size = window_size
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def reset(self):
        self._tracks.clear()
        self._next_id = 1

    @staticmethod
    def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _center_dist(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        acx, acy = (box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0
        bcx, bcy = (box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0
        return float(np.hypot(acx - bcx, acy - bcy))

    def update_and_smooth(
        self,
        boxes: list[tuple[int, int, int, int]],
        probs_list: list[np.ndarray],
    ) -> list[tuple[int, np.ndarray, int]]:
        """Mencocokkan tiap wajah ke track aktif dan mengembalikan (track_id, avg_probs, n_frames)."""
        used_tracks = set()
        results: list[tuple[int, np.ndarray, int]] = []

        for box, probs in zip(boxes, probs_list):
            best_tid = None
            best_score = -1.0
            bw = max(1, box[2] - box[0])
            bh = max(1, box[3] - box[1])
            diag = float(np.hypot(bw, bh))

            for tid, tr in self._tracks.items():
                if tid in used_tracks:
                    continue
                iou = self._iou(box, tr["box"])
                dist = self._center_dist(box, tr["box"])
                # Cocok jika tumpang tindih cukup atau pusat bergeser wajar antar-frame
                if iou >= 0.25 or dist <= 0.65 * diag:
                    score = iou + max(0.0, 1.0 - dist / max(1.0, diag)) * 0.5
                    if score > best_score:
                        best_score = score
                        best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
                self._tracks[best_tid] = {
                    "box": box,
                    "history": deque(maxlen=self.window_size),
                    "missed": 0,
                }

            tr = self._tracks[best_tid]
            tr["box"] = box
            tr["missed"] = 0
            tr["history"].append(np.asarray(probs, dtype=np.float64))
            used_tracks.add(best_tid)

            avg_probs = np.mean(np.vstack(tr["history"]), axis=0)
            results.append((best_tid, avg_probs, len(tr["history"])))

        stale = []
        for tid, tr in self._tracks.items():
            if tid not in used_tracks:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return results


class LiveFrameStore:
    """Penyimpanan thread-safe antara callback WebRTC dan tombol Capture UI."""

    def __init__(self, window_size: int = SMOOTHING_WINDOW):
        self.lock = threading.Lock()
        self.smoother = FaceTrackSmoother(window_size=window_size)
        self.latest_frame_rgb: np.ndarray | None = None
        self.latest_detections: list[dict] = []

    def update(self, frame_rgb: np.ndarray, detections: list[dict]):
        with self.lock:
            self.latest_frame_rgb = frame_rgb.copy()
            self.latest_detections = [dict(d) for d in detections]

    def snapshot(self) -> tuple[np.ndarray | None, list[dict]]:
        with self.lock:
            frame = self.latest_frame_rgb.copy() if self.latest_frame_rgb is not None else None
            dets = [dict(d) for d in self.latest_detections]
            return frame, dets

    def reset(self):
        with self.lock:
            self.smoother.reset()
            self.latest_frame_rgb = None
            self.latest_detections = []


def baca_gambar_upload(uploaded_file) -> tuple[Image.Image, np.ndarray, str]:
    """Membaca byte gambar upload secara segar (tanpa cache) + koreksi EXIF -> (PIL RGB, BGR ndarray, sha256)."""
    if hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
        raw_bytes = uploaded_file.read()
    else:
        raw_bytes = Path(uploaded_file).read_bytes()

    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    pil_img = Image.open(io.BytesIO(raw_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return pil_img, bgr, file_hash


def _encode_png_fresh(img_arr: np.ndarray) -> bytes:
    """Membuat ulang buffer PNG baru di memori untuk gambar hasil agar tidak memakai hasil lama."""
    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="PNG")
    return buf.getvalue()


def gambar_kotak_wajah(
    img_arr: np.ndarray,
    info: dict,
    label_teks: str,
    top3_teks: str = "",
    dikenali: bool = True,
    is_bgr: bool = False,
) -> np.ndarray:
    """Menggambar bounding box (hijau=terdaftar, merah=Tidak Dikenali) dan Top-3 probabilitas."""
    annotated = img_arr.copy()
    h, w = annotated.shape[:2]
    x1, y1, x2, y2 = info["x_min"], info["y_min"], info["x_max"], info["y_max"]
    ketebalan = max(2, int(round(min(h, w) / 180)))

    if dikenali:
        warna = (34, 197, 94)
    else:
        warna = (48, 59, 239) if is_bgr else (239, 68, 68)

    cv2.rectangle(annotated, (x1, y1), (x2, y2), warna, ketebalan)

    skala_teks = max(0.50, min(h, w) / 820)
    (tw, th), _ = cv2.getTextSize(label_teks, cv2.FONT_HERSHEY_SIMPLEX, skala_teks, 2)
    y_label = max(th + 10, y1 - 6)
    x_label = min(max(0, x1), max(0, w - tw - 12))
    cv2.rectangle(annotated, (x_label, y_label - th - 8), (x_label + tw + 10, y_label + 4), warna, -1)
    cv2.putText(
        annotated, label_teks, (x_label + 5, y_label - 2),
        cv2.FONT_HERSHEY_SIMPLEX, skala_teks, (255, 255, 255), 2, cv2.LINE_AA
    )

    if top3_teks:
        skala_sub = max(0.40, skala_teks * 0.72)
        (sw, sh), _ = cv2.getTextSize(top3_teks, cv2.FONT_HERSHEY_SIMPLEX, skala_sub, 1)
        y_sub = min(h - 6, y2 + sh + 10)
        x_sub = min(max(0, x1), max(0, w - sw - 10))
        cv2.rectangle(annotated, (x_sub, y_sub - sh - 6), (x_sub + sw + 8, y_sub + 4), (24, 24, 27), -1)
        cv2.putText(
            annotated, top3_teks, (x_sub + 4, y_sub - 1),
            cv2.FONT_HERSHEY_SIMPLEX, skala_sub, (255, 255, 255), 1, cv2.LINE_AA
        )
    return annotated


def prediksi_satu_wajah(
    probs: np.ndarray,
    class_names: list[str],
    conf_threshold: float = 0.44,
    margin_threshold: float = 0.12,
) -> dict:
    """SATU fungsi keputusan prediksi untuk Upload, Live, dan Capture.

    Menghasilkan 'Tidak Dikenali' (kotak merah) jika:
    1) kelas teratas adalah 'Tidak Dikenali', ATAU
    2) probabilitas teratas < conf_threshold, ATAU
    3) selisih probabilitas peringkat 1 & 2 < margin_threshold.
    """
    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    top1_prob = float(probs[top1_idx])
    margin = float(probs[top1_idx] - probs[top2_idx]) if len(order) > 1 else top1_prob

    top1_name = str(class_names[top1_idx])
    adalah_kelas_unknown = top1_name.strip().lower().replace(" ", "_") == "tidak_dikenali"

    alasan = []
    if adalah_kelas_unknown:
        alasan.append("kelas teratas Tidak Dikenali")
    if top1_prob < conf_threshold:
        alasan.append(f"probabilitas {top1_prob*100:.1f}% < batas {conf_threshold*100:.0f}%")
    if margin < margin_threshold:
        alasan.append(f"selisih rank 1-2 {margin*100:.1f}% < batas {margin_threshold*100:.0f}%")

    dikenali = len(alasan) == 0
    nama_akhir = top1_name if dikenali else LABEL_TIDAK_DIKENALI

    top3 = [
        {"nama": str(class_names[int(i)]), "probabilitas": float(probs[int(i)])}
        for i in order[:3]
    ]

    df_prob = pd.DataFrame({
        "Nama Kelas": class_names,
        "Probabilitas": [float(p) for p in probs],
    }).sort_values("Probabilitas", ascending=False).reset_index(drop=True)

    return {
        "nama": nama_akhir,
        "top1_kelas": top1_name,
        "dikenali": dikenali,
        "alasan": "; ".join(alasan),
        "confidence": top1_prob,
        "margin": margin,
        "top3": top3,
        "probabilitas": [float(p) for p in probs],
        "df_prob": df_prob,
    }


def jalankan_prediksi_gambar(
    img_bgr: np.ndarray,
    detector,
    detector_lock: threading.Lock,
    model: ExtraTreesClassifier,
    feature_method: str,
    conf_threshold: float = 0.32,
    margin_threshold: float = 0.02,
    smoother: FaceTrackSmoother | None = None,
    output_bgr: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    """SATU alur deteksi, alignment, CLAHE, ekstraksi fitur, dan prediksi untuk Upload, Live, & Capture."""
    with detector_lock:
        wajah_list = pp.proses_semua_wajah(img_bgr, detector, align=True, apply_clahe=True)

    base_canvas = img_bgr.copy() if output_bgr else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if not wajah_list:
        if smoother is not None:
            smoother.update_and_smooth([], [])
        return base_canvas, []

    class_names = [str(c) for c in model.classes_]
    boxes = [
        (info["x_min"], info["y_min"], info["x_max"], info["y_max"])
        for _, info in wajah_list
    ]
    fitur_batch = np.vstack([
        pp.ekstrak_fitur(wajah_crop, metode=feature_method)
        for wajah_crop, _ in wajah_list
    ]).astype(np.float32)
    raw_probs_batch = model.predict_proba(fitur_batch)

    if smoother is not None:
        smoothed = smoother.update_and_smooth(boxes, [raw_probs_batch[i] for i in range(len(wajah_list))])
    else:
        smoothed = [(i + 1, raw_probs_batch[i], 1) for i in range(len(wajah_list))]

    annotated = base_canvas
    hasil_wajah = []
    for (wajah_crop, info), (track_id, probs, n_frames) in zip(wajah_list, smoothed):
        pred = prediksi_satu_wajah(
            probs,
            class_names,
            conf_threshold=conf_threshold,
            margin_threshold=margin_threshold,
        )
        label_teks = f"{pred['nama']} ({pred['confidence'] * 100:.1f}%)"
        top3_teks = " | ".join(f"{t['nama']}:{t['probabilitas']*100:.0f}%" for t in pred["top3"])
        annotated = gambar_kotak_wajah(
            annotated,
            info,
            label_teks=label_teks,
            top3_teks=top3_teks,
            dikenali=pred["dikenali"],
            is_bgr=output_bgr,
        )
        hasil_wajah.append({
            "track_id": track_id,
            "nama": pred["nama"],
            "top1_kelas": pred["top1_kelas"],
            "dikenali": pred["dikenali"],
            "alasan": pred["alasan"],
            "confidence": pred["confidence"],
            "margin": pred["margin"],
            "top3": pred["top3"],
            "df_prob": pred["df_prob"],
            "frames_averaged": n_frames,
            "bbox": [info["x_min"], info["y_min"], info["x_max"], info["y_max"]],
            "det_confidence": info["confidence"],
            "sudut_mata": info["sudut_mata"],
            "wajah_crop": wajah_crop,
        })

    return annotated, hasil_wajah


def proses_frame_live(
    img_bgr: np.ndarray,
    detector,
    detector_lock: threading.Lock,
    model: ExtraTreesClassifier,
    feature_method: str,
    smoother: FaceTrackSmoother | None = None,
    conf_threshold: float = 0.32,
    margin_threshold: float = 0.02,
) -> tuple[np.ndarray, list[dict]]:
    """Proses satu frame video live memakai jalur prediksi tunggal dengan smoothing 10 frame."""
    annotated_bgr, dets = jalankan_prediksi_gambar(
        img_bgr=img_bgr,
        detector=detector,
        detector_lock=detector_lock,
        model=model,
        feature_method=feature_method,
        conf_threshold=conf_threshold,
        margin_threshold=margin_threshold,
        smoother=smoother,
        output_bgr=True,
    )
    # Jangan simpan array crop di LiveFrameStore untuk menghemat memori snapshot
    ringkas = [
        {k: v for k, v in d.items() if k not in ("wajah_crop", "df_prob")}
        for d in dets
    ]
    return annotated_bgr, ringkas


def tangani_tombol_capture(session_state: dict) -> bool:
    """Mengunci frame & hasil live saat ini ketika tombol Capture ditekan.

    Mengembalikan True jika capture berhasil (ada wajah), False jika tidak ada wajah.
    """
    store: LiveFrameStore = session_state["live_store"]
    frame_rgb, dets = store.snapshot()

    if frame_rgb is None or not dets:
        session_state["capture_warning"] = (
            "Tidak ada wajah yang terdeteksi saat tombol Capture ditekan. "
            "Live deteksi tetap berjalan."
        )
        session_state["live_active"] = True
        return False

    session_state["captured_snapshot"] = {
        "frame_rgb": frame_rgb.copy(),
        "detections": [dict(d) for d in dets],
    }
    session_state["capture_warning"] = None
    session_state["live_active"] = False
    return True


def tangani_tombol_lanjutkan_live(session_state: dict):
    """Menghapus foto terkunci dan menyalakan kembali live deteksi tanpa restart."""
    store: LiveFrameStore = session_state["live_store"]
    store.reset()
    session_state["captured_snapshot"] = None
    session_state["capture_warning"] = None
    session_state["live_active"] = True


def _inisialisasi_session_state():
    """Inisialisasi state untuk kontrol Live Deteksi, Capture, dan Lanjutkan Live."""
    if "live_store" not in st.session_state:
        st.session_state["live_store"] = LiveFrameStore(window_size=SMOOTHING_WINDOW)
    if "live_active" not in st.session_state:
        st.session_state["live_active"] = True
    if "captured_snapshot" not in st.session_state:
        st.session_state["captured_snapshot"] = None
    if "capture_warning" not in st.session_state:
        st.session_state["capture_warning"] = None
    if "upload_widget_key" not in st.session_state:
        st.session_state["upload_widget_key"] = 0


def render_tab_live_deteksi(
    detector,
    detector_lock: threading.Lock,
    model: ExtraTreesClassifier,
    feature_method: str,
    conf_threshold: float,
    margin_threshold: float,
):
    """Menampilkan tab Live Deteksi dengan tombol Capture & Lanjutkan Live."""
    _inisialisasi_session_state()
    live_store: LiveFrameStore = st.session_state["live_store"]

    st.subheader("Live Deteksi Real-Time (ExtraTreesClassifier)")
    st.write(
        f"Setiap wajah yang terdeteksi diberi kotak (**hijau** untuk anggota terdaftar, **merah** untuk "
        f"`{LABEL_TIDAK_DIKENALI}`), nama sesuai `model.classes_`, serta **3 probabilitas teratas** hasil rata-rata "
        f"**{SMOOTHING_WINDOW} frame terakhir** per wajah."
    )

    col_btn1, col_btn2, _ = st.columns([1, 1.2, 3])
    with col_btn1:
        klik_capture = st.button(
            "📸 Capture",
            type="primary",
            disabled=not st.session_state["live_active"],
            use_container_width=True,
        )
    with col_btn2:
        klik_lanjut = st.button(
            "▶️ Lanjutkan Live",
            disabled=st.session_state["captured_snapshot"] is None,
            use_container_width=True,
        )

    if klik_capture:
        berhasil = tangani_tombol_capture(st.session_state)
        if berhasil:
            st.rerun()

    if klik_lanjut:
        tangani_tombol_lanjutkan_live(st.session_state)
        st.rerun()

    if st.session_state["capture_warning"]:
        st.warning(st.session_state["capture_warning"])

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        annotated_bgr, dets = proses_frame_live(
            img_bgr,
            detector,
            detector_lock,
            model,
            feature_method,
            smoother=live_store.smoother,
            conf_threshold=conf_threshold,
            margin_threshold=margin_threshold,
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        live_store.update(annotated_rgb, dets)
        return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")

    # Tampilkan stream live (tetap terpasang agar desired_playing_state bisa toggle tanpa restart)
    webrtc_streamer(
        key="live-face-detection",
        mode=WebRtcMode.SENDRECV,
        desired_playing_state=st.session_state["live_active"],
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": False},
        video_frame_callback=video_frame_callback,
        async_processing=True,
    )

    # Jika sudah di-Capture, tampilkan foto terkunci beserta Top-3 probabilitas yang statis
    snapshot = st.session_state["captured_snapshot"]
    if snapshot is not None:
        st.divider()
        st.markdown("### 🔒 Hasil Capture Terkunci")
        col_foto, col_detail = st.columns([1.2, 1])
        with col_foto:
            st.image(
                snapshot["frame_rgb"],
                caption="Foto Terkunci (sama persis dengan frame saat Capture ditekan)",
                use_container_width=True,
            )
        with col_detail:
            st.success(f"Terkunci: **{len(snapshot['detections'])} wajah** terdeteksi.")
            baris_cap = []
            for idx, d in enumerate(snapshot["detections"], start=1):
                top3 = d.get("top3", [])
                top3_str = " | ".join(f"{t['nama']}: {t['probabilitas']*100:.1f}%" for t in top3)
                baris_cap.append({
                    "Wajah #": idx,
                    "Hasil": d["nama"],
                    "Confidence": f"{d['confidence'] * 100:.2f}%",
                    "Selisih Rank 1-2": f"{d.get('margin', 0) * 100:.2f}%",
                    "3 Probabilitas Teratas": top3_str,
                    "Frame": d["frames_averaged"],
                })
            st.dataframe(pd.DataFrame(baris_cap), hide_index=True, use_container_width=True)
            st.caption("Hasil ini terkunci dan tidak akan berubah sampai Anda menekan **Lanjutkan Live**.")


def proses_dan_tampilkan_upload(
    nama_sumber: str,
    uploaded_file,
    detector,
    detector_lock: threading.Lock,
    model: ExtraTreesClassifier,
    feature_method: str,
    conf_threshold: float,
    margin_threshold: float,
) -> list[dict]:
    """Memproses gambar upload lewat fungsi prediksi TUNGGAL (sama dengan Live & Capture), tanpa cache/session."""
    try:
        pil_rgb, img_bgr, file_hash = baca_gambar_upload(uploaded_file)
    except Exception as exc:
        st.error(f"Gagal membaca gambar `{nama_sumber}`: {exc}")
        return []

    annotated_rgb, daftar_pred = jalankan_prediksi_gambar(
        img_bgr=img_bgr,
        detector=detector,
        detector_lock=detector_lock,
        model=model,
        feature_method=feature_method,
        conf_threshold=conf_threshold,
        margin_threshold=margin_threshold,
        smoother=None,
        output_bgr=False,
    )

    if not daftar_pred:
        print(f"[UPLOAD] File: {nama_sumber} (sha256={file_hash}) | Terdeteksi: 0 wajah", flush=True)
        col_img, col_msg = st.columns([1, 1.4])
        with col_img:
            st.image(_encode_png_fresh(np.array(pil_rgb)), caption=f"Foto Asli: {nama_sumber}", use_container_width=True)
        with col_msg:
            st.warning(f"Tidak ada wajah terdeteksi pada `{nama_sumber}`.")
        return []

    # Cetak nama file dan 3 probabilitas teratas tiap wajah ke log server
    print(f"[UPLOAD] File: {nama_sumber} (sha256={file_hash}) | Terdeteksi: {len(daftar_pred)} wajah", flush=True)
    for idx, d in enumerate(daftar_pred, start=1):
        top3_log = ", ".join(f"{t['nama']}={t['probabilitas']*100:.2f}%" for t in d["top3"])
        print(
            f"[UPLOAD]   -> {nama_sumber} | Wajah #{idx}: Hasil={d['nama']} ({d['confidence']*100:.2f}%) | "
            f"Top-3: [{top3_log}] | Margin={d['margin']*100:.2f}% | "
            f"Alasan={d['alasan'] or 'terdaftar'}",
            flush=True,
        )

    # Selalu buat ulang gambar hasil PNG di memori setiap upload
    annotated_png = _encode_png_fresh(annotated_rgb)

    col1, col2, col3 = st.columns([1.15, 0.8, 1.3])
    with col1:
        st.image(annotated_png, caption=f"Deteksi ({len(daftar_pred)} wajah) — {nama_sumber}", use_container_width=True)
    with col2:
        for idx, pred in enumerate(daftar_pred, start=1):
            crop_png = _encode_png_fresh(pred["wajah_crop"])
            st.image(
                crop_png,
                caption=f"Wajah #{idx}: {pp.OUTPUT_SIZE}×{pp.OUTPUT_SIZE} Aligned+CLAHE (sudut {pred['sudut_mata']}°)",
                use_container_width=True,
            )
    with col3:
        for idx, pred in enumerate(daftar_pred, start=1):
            if pred["dikenali"]:
                st.success(f"### Wajah #{idx}: **{pred['nama']}** ({pred['confidence'] * 100:.2f}%)")
            else:
                st.error(
                    f"### Wajah #{idx}: **{LABEL_TIDAK_DIKENALI}**\n"
                    f"Alasan: {pred['alasan']} (Top-1: {pred['top1_kelas']} {pred['confidence']*100:.1f}%, "
                    f"selisih rank 1-2: {pred['margin']*100:.1f}%)"
                )
            st.markdown(f"**File:** `{nama_sumber}` — **3 Probabilitas Teratas:**")
            for r_i, t in enumerate(pred["top3"], start=1):
                st.write(f"{r_i}. **{t['nama']}** — `{t['probabilitas'] * 100:.2f}%`")
            df_tampil = pred["df_prob"].copy()
            df_tampil["Persentase"] = (df_tampil["Probabilitas"] * 100).map(lambda v: f"{v:.2f}%")
            st.dataframe(df_tampil[["Nama Kelas", "Persentase"]], hide_index=True, use_container_width=True)
            st.bar_chart(pred["df_prob"].set_index("Nama Kelas")[["Probabilitas"]], height=170)

    return daftar_pred


def render_tab_evaluasi(artefak: dict):
    """Menampilkan akurasi sebelum vs sesudah, perbandingan HOG vs LBP, dan confusion matrix."""
    st.subheader("Evaluasi & Perbandingan Akurasi (ExtraTreesClassifier)")

    metrics = artefak.get("metrics")
    if metrics is not None:
        comp = metrics.get("comparison_before_after", {})
        before = comp.get("before", {})
        after = comp.get("after", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Test Bersih (5 Kelas)",
            f"{after.get('test_clean', 0) * 100:.2f}%",
            delta=f"{(after.get('test_clean', 0) - before.get('test_clean', 0)) * 100:+.2f}%",
        )
        c2.metric(
            "Test Sesi Berbeda",
            f"{after.get('test_sesi_baru', 0) * 100:.2f}%",
            delta=f"{(after.get('test_sesi_baru', 0) - before.get('test_sesi_baru', 0)) * 100:+.2f}%",
        )
        c3.metric(
            "Orang Asing Terpisah",
            f"{after.get('orang_asing', 0) * 100:.2f}%",
            delta=f"{(after.get('orang_asing', 0) - before.get('orang_asing', 0)) * 100:+.2f}%",
        )
        c4.metric("Fitur + CLAHE", f"{metrics.get('feature_method', '-')}", delta=f"{metrics['dataset']['total_features']} dim")

        kal_m = metrics.get("calibrated_thresholds", {})
        rates = metrics.get("open_set_rates", {})
        st.caption(
            f"Hyperparameter terbaik hasil CV: `{metrics.get('best_params', {})}` | "
            f"Batas probabilitas (validasi): `{kal_m.get('confidence_threshold', '-')}` | "
            f"Batas selisih rank 1-2 (validasi): `{kal_m.get('margin_threshold', '-')}` | "
            f"Wajah asing lolos (test murni): `{rates.get('stranger_lolos_pct', '-')}%` | "
            f"Terdaftar tertolak (clean/sesi): `{rates.get('registered_tertolak_clean_pct', '-')}%` / `{rates.get('registered_tertolak_sesi_pct', '-')}%`"
        )

        per_orang = metrics.get("per_person_comparison", [])
        if per_orang:
            st.markdown("#### Akurasi Per Orang (Sebelum vs Sesudah)")
            st.dataframe(pd.DataFrame(per_orang), hide_index=True, use_container_width=True)

    st.divider()
    col_cm1, col_cm2, col_ba = st.columns(3)
    with col_cm1:
        p = FOLDER_REPORT / "confusion_matrix_extra_trees.png"
        if p.exists():
            st.image(str(p), caption="Confusion Matrix Test Set", use_container_width=True)
    with col_cm2:
        p = FOLDER_REPORT / "confusion_matrix_webcam.png"
        if p.exists():
            st.image(str(p), caption="Confusion Matrix Sesi Berbeda + Orang Asing", use_container_width=True)
    with col_ba:
        p = FOLDER_REPORT / "perbandingan_akurasi_sebelum_sesudah.png"
        if p.exists():
            st.image(str(p), caption="Akurasi Sebelum vs Sesudah", use_container_width=True)

    p_crop = FOLDER_REPORT / "perbandingan_crop_salah_vs_train.png"
    if p_crop.exists():
        st.image(str(p_crop), caption="Perbandingan Crop Salah Dikenali vs Crop Data Training", use_container_width=True)

    c_f, c_t = st.columns(2)
    with c_f:
        if "fitur" in artefak:
            st.markdown("#### Perbandingan Fitur (HOG vs LBP)")
            st.dataframe(artefak["fitur"], hide_index=True, use_container_width=True)
    with c_t:
        if "tuning" in artefak:
            st.markdown("#### 10 Besar Hasil Tuning ExtraTrees (Block CV)")
            st.dataframe(artefak["tuning"].head(10), hide_index=True, use_container_width=True)


def main():
    model, label_names, feature_method, conf_threshold, margin_threshold, waktu_model_diubah = muat_model_extratrees()
    artefak = muat_artefak_evaluasi()
    detector = muat_detektor_wajah()
    detector_lock = _dapatkan_lock_detektor()
    _inisialisasi_session_state()

    st.title("🪪 Sistem Identifikasi Wajah (5 Kelas)")
    st.caption(
        "Algoritma: ExtraTreesClassifier • Preprocessing Identik (BlazeFace Alignment + "
        f"CLAHE + {pp.OUTPUT_SIZE}×{pp.OUTPUT_SIZE} Grayscale + {feature_method}) • Urutan label dari `model.classes_`"
    )

    with st.sidebar:
        st.header("⚙️ Informasi Model")
        st.markdown("**Algoritma:** `ExtraTreesClassifier`")
        st.markdown(f"**Path Model:** `{PATH_MODEL}`")
        st.markdown(f"**Waktu Diubah:** `{waktu_model_diubah}`")
        st.markdown(f"**Fitur Aktif:** `{feature_method}` ({model.n_features_in_} dimensi)")
        st.markdown(f"**Batas Probabilitas (Validasi):** `{conf_threshold:.2f}`")
        st.markdown(f"**Batas Selisih Rank 1-2 (Validasi):** `{margin_threshold:.2f}`")
        st.markdown(f"**Smoothing Live:** Rata-rata `{SMOOTHING_WINDOW}` frame terakhir")
        st.markdown("**Urutan Label (`model.classes_`):**")
        st.write(", ".join(label_names))

        st.divider()
        st.markdown("**Parameter Preprocessing:**")
        st.caption(
            f"- Detektor: MediaPipe BlazeFace (min_conf={pp.MIN_CONFIDENCE})\n"
            f"- Alignment: Pelurusan sudut kedua mata\n"
            f"- Normalisasi cahaya: CLAHE (clipLimit={pp.CLAHE_CLIP_LIMIT})\n"
            f"- Crop persegi margin {int(pp.MARGIN * 100)}% -> {pp.OUTPUT_SIZE}×{pp.OUTPUT_SIZE} grayscale"
        )

    tab_live, tab_upload, tab_eval = st.tabs([
        "🎥 Live Deteksi",
        "📤 Upload Gambar",
        "📊 Evaluasi & Confusion Matrix",
    ])

    with tab_live:
        render_tab_live_deteksi(detector, detector_lock, model, feature_method, conf_threshold, margin_threshold)

    with tab_upload:
        st.subheader("Upload Foto untuk Identifikasi Anggota")
        col_up, col_rst = st.columns([4, 1.2])
        with col_rst:
            if st.button("🗑️ Bersihkan Upload", use_container_width=True):
                st.session_state["upload_widget_key"] += 1
                st.rerun()
        with col_up:
            uploaded_files = st.file_uploader(
                "Pilih gambar wajah",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=f"upload_wajah_{st.session_state['upload_widget_key']}",
            )
        if uploaded_files:
            for idx, file_obj in enumerate(uploaded_files, start=1):
                st.markdown("---")
                st.markdown(f"#### Gambar {idx}: `{file_obj.name}`")
                proses_dan_tampilkan_upload(
                    file_obj.name, file_obj, detector, detector_lock, model, feature_method, conf_threshold, margin_threshold
                )
        else:
            st.info("Unggah gambar wajah `.jpg`, `.jpeg`, atau `.png` untuk diidentifikasi.")

    with tab_eval:
        render_tab_evaluasi(artefak)


if __name__ == "__main__":
    main()
