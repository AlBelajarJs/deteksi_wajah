
from pathlib import Path

import cv2
import pandas as pd

import preprocessing as pp


ROOT = Path(__file__).resolve().parent

FOLDER_UJI = ROOT / "data_uji_baru" / "Verdy"

FOLDER_OUTPUT = ROOT / "reports" / "diagnosis_crop_verdy"
FOLDER_ANNOTATED = FOLDER_OUTPUT / "asli_dengan_bbox"
FOLDER_CROP = FOLDER_OUTPUT / "crop_128"

for folder in (FOLDER_OUTPUT, FOLDER_ANNOTATED, FOLDER_CROP):
    folder.mkdir(parents=True, exist_ok=True)


def buat_panel(gambar, judul, ukuran=240):
    """Membuat panel gambar dengan judul."""
    panel = cv2.copyMakeBorder(
        cv2.resize(
            gambar,
            (
                max(1, int(gambar.shape[1] * min(
                    ukuran / gambar.shape[1],
                    ukuran / gambar.shape[0]
                ))),
                max(1, int(gambar.shape[0] * min(
                    ukuran / gambar.shape[1],
                    ukuran / gambar.shape[0]
                )))
            ),
            interpolation=cv2.INTER_AREA
        ),
        0, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    kanvas = 255 * __import__("numpy").ones(
        (ukuran + 35, ukuran, 3), dtype="uint8"
    )

    h, w = panel.shape[:2]
    x = (ukuran - w) // 2
    y = 35 + (ukuran - h) // 2

    kanvas[y:y+h, x:x+w] = panel

    cv2.putText(
        kanvas,
        judul,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    return kanvas


def main():

    if not FOLDER_UJI.exists():
        raise SystemExit(f"Folder tidak ditemukan: {FOLDER_UJI}")

    files = sorted(
        f for f in FOLDER_UJI.iterdir()
        if f.is_file() and f.suffix.lower() in pp.EKSTENSI
    )

    if not files:
        raise SystemExit("Tidak ditemukan foto pengujian.")

    detector = pp.buat_detektor()

    records = []
    baris_contact_sheet = []

    try:
        for file in files:

            print(f"Memproses: {file.name}")

            gambar_asli = cv2.imread(str(file))

            if gambar_asli is None:
                print(f"Gagal membaca: {file.name}")
                continue

            # Menggunakan fungsi preprocessing yang sama
            # dengan training dan pengujian sebelumnya.
            wajah, info = pp.proses_file(str(file), detector)

            gambar_bbox = gambar_asli.copy()
            gambar_crop = None
            nama_crop = ""

            if wajah is not None:

                x1 = info["x_min"]
                y1 = info["y_min"]
                x2 = info["x_max"]
                y2 = info["y_max"]

                cv2.rectangle(
                    gambar_bbox,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    gambar_bbox,
                    f"Confidence: {info['confidence']}",
                    (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1
                )

                # Konversi grayscale menjadi BGR untuk visualisasi.
                gambar_crop = cv2.cvtColor(
                    wajah,
                    cv2.COLOR_GRAY2BGR
                )

                nama_crop = f"{file.stem}_crop.png"

                cv2.imwrite(
                    str(FOLDER_CROP / nama_crop),
                    wajah
                )

            else:
                cv2.putText(
                    gambar_bbox,
                    "WAJAH TIDAK TERDETEKSI",
                    (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1
                )

            cv2.imwrite(
                str(FOLDER_ANNOTATED / f"{file.stem}_bbox.jpg"),
                gambar_bbox
            )

            # Menyiapkan contact sheet:
            # Foto asli | Foto dengan bounding box | Hasil crop
            panel_asli = buat_panel(gambar_asli, "Foto Asli")
            panel_bbox = buat_panel(gambar_bbox, "Deteksi Wajah")

            if gambar_crop is not None:
                panel_crop = buat_panel(gambar_crop, "Crop 128x128")
            else:
                kosong = 255 * __import__("numpy").ones(
                    (128, 128, 3), dtype="uint8"
                )
                panel_crop = buat_panel(kosong, "Crop Gagal")

            baris_contact_sheet.append(
                cv2.hconcat([
                    panel_asli,
                    panel_bbox,
                    panel_crop
                ])
            )

            records.append({
                "file": file.name,
                **info,
                "file_crop": nama_crop
            })

            print(
                f"Status: {info['status']} | "
                f"Deteksi: {info.get('jumlah_deteksi', 0)} | "
                f"Confidence: {info.get('confidence', '-')}"
            )

    finally:
        detector.close()

    # Menyimpan contact sheet.
    if baris_contact_sheet:
        contact_sheet = cv2.vconcat(baris_contact_sheet)

        cv2.imwrite(
            str(FOLDER_OUTPUT / "contact_sheet.png"),
            contact_sheet
        )

    # Menyimpan informasi deteksi dan cropping.
    pd.DataFrame(records).to_csv(
        FOLDER_OUTPUT / "metadata_crop.csv",
        index=False
    )

    print("\n===== DIAGNOSIS SELESAI =====")
    print("Lokasi hasil:", FOLDER_OUTPUT)


if __name__ == "__main__":
    main()
