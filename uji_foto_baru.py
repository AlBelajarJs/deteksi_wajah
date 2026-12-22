
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import app as app_mod
import preprocessing as pp


ROOT = Path(__file__).parent

FOLDER_UJI = ROOT / "data_uji_baru"
PATH_MODEL = ROOT / "models" / "extra_trees_hog_lbp.joblib"
PATH_METRICS = ROOT / "models" / "metrics.json"

FOLDER_REPORT = ROOT / "reports"
FOLDER_REPORT.mkdir(exist_ok=True)

EKSTENSI = (".jpg", ".jpeg", ".png")


def main():

    # Memuat model ExtraTreesClassifier 5 kelas & batas kalibrasi validasi
    model = joblib.load(PATH_MODEL)
    metrics = json.loads(PATH_METRICS.read_text(encoding="utf-8"))
    label_names = [str(c) for c in model.classes_]
    feature_method = str(metrics.get("feature_method", "lbp_spatial"))
    kal = metrics.get("calibrated_thresholds", {})
    conf_t = float(kal.get("confidence_threshold", 0.32))
    margin_t = float(kal.get("margin_threshold", 0.02))

    y_true = []
    y_pred = []
    hasil = []
    gagal = []

    detector = pp.buat_detektor()

    try:
        for nama_kelas in label_names:

            folder = FOLDER_UJI / nama_kelas

            if not folder.exists():
                print(f"Folder tidak ditemukan: {folder}")
                continue

            gambar = sorted(
                f for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() in EKSTENSI
            )

            print(f"\nMenguji kelas: {nama_kelas}")

            for file in gambar:

                wajah, info = pp.proses_file(
                    str(file),
                    detector,
                    align=True,
                    apply_clahe=True,
                )

                if wajah is None:
                    print(f"Gagal mendeteksi: {file.name}")
                    gagal.append({
                        "file": str(file),
                        "alasan": info.get("keterangan", "")
                    })
                    continue

                fitur = pp.ekstrak_fitur(wajah, metode=feature_method).reshape(1, -1)
                probs = model.predict_proba(fitur)[0]
                pred = app_mod.prediksi_satu_wajah(
                    probs,
                    label_names,
                    conf_threshold=conf_t,
                    margin_threshold=margin_t,
                )
                prediksi_nama = pred["nama"]

                aktual = label_names.index(nama_kelas)
                prediksi = label_names.index(prediksi_nama)

                y_true.append(aktual)
                y_pred.append(prediksi)

                hasil.append({
                    "file": file.name,
                    "aktual": nama_kelas,
                    "prediksi": prediksi_nama,
                    "confidence": round(pred["confidence"], 4),
                    "benar": nama_kelas == prediksi_nama
                })

                status = "BENAR" if aktual == prediksi else "SALAH"

                print(
                    f"{file.name}: "
                    f"{prediksi_nama} ({pred['confidence']*100:.1f}%, {status})"
                )

    finally:
        detector.close()

    if not y_true:
        raise SystemExit(
            "Tidak ada foto yang berhasil diuji."
        )

    # Menghitung hasil evaluasi eksternal
    labels = list(range(len(label_names)))

    accuracy = accuracy_score(y_true, y_pred)

    print("\n===== HASIL PENGUJIAN FOTO BARU =====")
    print("Jumlah berhasil diuji:", len(y_true))
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\n===== CLASSIFICATION REPORT =====")

    print(classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=label_names,
        zero_division=0
    ))

    # Membuat confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("ExtraTreesClassifier - Pengujian Foto Baru")
    plt.tight_layout()

    plt.savefig(
        FOLDER_REPORT / "confusion_matrix_foto_baru.png",
        dpi=150
    )

    plt.close()

    # Menyimpan hasil pengujian
    pd.DataFrame(hasil).to_csv(
        FOLDER_REPORT / "hasil_uji_foto_baru.csv",
        index=False
    )

    pd.DataFrame(gagal).to_csv(
        FOLDER_REPORT / "foto_gagal_uji.csv",
        index=False
    )

    print("\nHasil tersimpan di folder reports/")


if __name__ == "__main__":
    main()
