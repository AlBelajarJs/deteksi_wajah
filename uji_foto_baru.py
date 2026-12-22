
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

import preprocessing as pp


ROOT = Path(__file__).parent

FOLDER_UJI = ROOT / "data_uji_baru"
PATH_MODEL = ROOT / "models" / "svm_hog_lbp.joblib"
PATH_LABEL = ROOT / "hasil_preprocessing" / "fitur" / "fitur_hog_lbp.npz"

FOLDER_REPORT = ROOT / "reports"
FOLDER_REPORT.mkdir(exist_ok=True)

EKSTENSI = (".jpg", ".jpeg", ".png")


def main():

    # Memuat model dan mapping kelas
    model = joblib.load(PATH_MODEL)

    data = np.load(PATH_LABEL, allow_pickle=False)
    label_names = data["label_names"].astype(str).tolist()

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
                    detector
                )

                if wajah is None:
                    print(f"Gagal mendeteksi: {file.name}")
                    gagal.append({
                        "file": str(file),
                        "alasan": info.get("keterangan", "")
                    })
                    continue

                fitur = pp.ekstrak_fitur(wajah).reshape(1, -1)

                prediksi = int(model.predict(fitur)[0])

                aktual = label_names.index(nama_kelas)
                prediksi_nama = label_names[prediksi]

                y_true.append(aktual)
                y_pred.append(prediksi)

                hasil.append({
                    "file": file.name,
                    "aktual": nama_kelas,
                    "prediksi": prediksi_nama,
                    "benar": nama_kelas == prediksi_nama
                })

                status = "BENAR" if aktual == prediksi else "SALAH"

                print(
                    f"{file.name}: "
                    f"{prediksi_nama} ({status})"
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

    plt.title("SVM - Pengujian Foto Baru")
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
