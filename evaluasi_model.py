"""evaluasi_model.py
Ringkasan evaluasi model ExtraTreesClassifier 5 kelas dari `models/metrics.json`
serta penyusunan laporan Markdown di `reports/LAPORAN_EVALUASI.md`.
"""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PATH_METRICS = ROOT / "models" / "metrics.json"
FOLDER_REPORT = ROOT / "reports"
FOLDER_REPORT.mkdir(exist_ok=True)


def main():
    if not PATH_METRICS.exists():
        raise FileNotFoundError(
            f"File {PATH_METRICS} belum ada. Jalankan `python train_model.py` terlebih dahulu."
        )

    metrics = json.loads(PATH_METRICS.read_text(encoding="utf-8"))
    comp = metrics["comparison_before_after"]
    before = comp["before"]
    after = comp["after"]
    feat_rows = metrics.get("feature_comparison", [])
    per_orang = metrics.get("per_person_comparison", [])
    rep_sesi = metrics["test_report"]["classification_report_sesi_dan_asing"]
    classes = metrics["dataset"]["classes"]
    kal = metrics.get("calibrated_thresholds", {})

    pd.DataFrame([
        {"Kondisi": "Sebelum Perbaikan (4 Kelas, Tanpa CLAHE/Tidak Dikenali)", **before},
        {"Kondisi": f"Sesudah Perbaikan (5 Kelas, {metrics['feature_method']} + CLAHE + Align)", **after},
    ]).to_csv(FOLDER_REPORT / "evaluasi_model_summary.csv", index=False)

    per_kelas = []
    for cls in classes:
        r = rep_sesi.get(cls, {})
        per_kelas.append({
            "kelas": cls,
            "precision": round(r.get("precision", 0.0), 4),
            "recall": round(r.get("recall", 0.0), 4),
            "f1_score": round(r.get("f1-score", 0.0), 4),
            "support": int(r.get("support", 0)),
        })
    pd.DataFrame(per_kelas).to_csv(FOLDER_REPORT / "evaluasi_per_kelas.csv", index=False)

    lines = [
        "# Laporan Evaluasi Model ExtraTreesClassifier (5 Kelas + CLAHE + Alignment)",
        "",
        f"- **Algoritma:** `{metrics['algorithm']}`",
        f"- **Urutan Label (`model.classes_`):** `{classes}`",
        f"- **Fitur Terpilih:** `{metrics['feature_method']}` ({metrics['dataset']['total_features']} dimensi)",
        f"- **Normalisasi Cahaya:** `CLAHE` ({metrics.get('clahe', True)}) & **Alignment Mata:** `{metrics.get('eye_alignment', True)}`",
        f"- **Hyperparameter Terbaik:** `{metrics['best_params']}`",
        f"- **Batas Probabilitas (Validasi):** `{kal.get('confidence_threshold', '-')}`",
        f"- **Batas Selisih Rank 1-2 (Validasi):** `{kal.get('margin_threshold', '-')}`",
        f"- **Persen Wajah Asing Lolos (Test Murni):** `{metrics.get('open_set_rates', {}).get('stranger_lolos_pct', '-')}%`",
        f"- **Persen Wajah Terdaftar Tertolak (Clean / Sesi Berbeda):** `{metrics.get('open_set_rates', {}).get('registered_tertolak_clean_pct', '-')}% / {metrics.get('open_set_rates', {}).get('registered_tertolak_sesi_pct', '-')}%`",
        "",
        "## 1. Perbandingan Fitur (HOG vs LBP dengan CLAHE & Alignment)",
        "",
        "| Metode | Dimensi | CV Clean | CV Sesi Berbeda | Val Clean | Val Sesi Berbeda | Skor Gabungan |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in feat_rows:
        lines.append(
            f"| `{r['metode']}` | {r['dimensi']} | {r['cv_clean_acc']*100:.2f}% | "
            f"{r['cv_sesi_baru_acc']*100:.2f}% | {r['val_clean_acc']*100:.2f}% | "
            f"{r['val_sesi_baru_acc']*100:.2f}% | {r['skor_gabungan']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Akurasi Per Orang (Sebelum vs Sesudah Perbaikan)",
        "",
        "| Kelas / Uji | Sebelum (Clean) | Sesudah (Clean) | Sebelum (Sesi Berbeda) | Sesudah (Sesi Berbeda) |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in per_orang:
        lines.append(
            f"| {r['kelas']} | {r['sebelum_test_clean']*100:.2f}% | "
            f"{r['sesudah_test_clean']*100:.2f}% | {r['sebelum_sesi_baru']*100:.2f}% | "
            f"{r['sesudah_sesi_baru']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Confusion Matrix & Perbandingan Crop Salah",
        "",
        "- Test Clean (N=50): `reports/confusion_matrix_extra_trees.png`",
        "- Test Sesi Berbeda + Orang Asing Terpisah: `reports/confusion_matrix_webcam.png`",
        "- Grafik Perbandingan: `reports/perbandingan_akurasi_sebelum_sesudah.png`",
        "- Perbandingan Crop Salah vs Training: `reports/perbandingan_crop_salah_vs_train.png`",
    ])

    (FOLDER_REPORT / "LAPORAN_EVALUASI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Laporan evaluasi tersimpan di:", FOLDER_REPORT / "LAPORAN_EVALUASI.md")


if __name__ == "__main__":
    main()
