"""
train_model.py
Pelatihan, tuning, kalibrasi batas margin, dan evaluasi klasifikasi wajah
(4 anggota terdaftar + 1 kelas "Tidak Dikenali") HANYA memakai ExtraTreesClassifier.

Fitur utama:
1. Preprocessing identik untuk training dan live (`preprocessing.py`):
   BlazeFace -> luruskan wajah (eye keypoints) -> crop persegi 128x128 grayscale
   -> equalisasi histogram (CLAHE) -> ekstraksi fitur terbaik (perbandingan HOG vs LBP).
2. Memproses `dataset/tidak_dikenali/` menggunakan fungsi preprocessing yang sama persis
   dengan kelas lain, lalu menyeimbangkan jumlah & memakai `class_weight="balanced"`.
3. Pembagian blok berurutan (Train=30, Val=10, Test=10 per kelas) dilakukan SEBELUM
   augmentasi agar frame mirip tidak bocor antara train, val, dan test.
4. Kalibrasi batas selisih probabilitas peringkat 1 & 2 (`margin_threshold`) dari
   data validasi (anggota terdaftar + Tidak Dikenali) tanpa menebak angka.
5. Menguji juga dengan foto orang asing terpisah yang tidak ada di `dataset/tidak_dikenali/`.
"""

import json
import re
from itertools import product
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import preprocessing as pp


ROOT = Path(__file__).resolve().parent
FOLDER_CROP = ROOT / "hasil_preprocessing" / "wajah_crop"
FOLDER_TIDAK_DIKENALI_MENTAH = ROOT / "dataset" / "tidak_dikenali"
FOLDER_CROP_TIDAK_DIKENALI = FOLDER_CROP / "Tidak Dikenali"
FOLDER_ASING_UJI = ROOT / "hasil_preprocessing" / "wajah_asing_uji"
FOLDER_MODEL = ROOT / "models"
FOLDER_REPORT = ROOT / "reports"
FOLDER_CROP_SALAH = FOLDER_REPORT / "crop_salah_dikenali"

for d in (FOLDER_MODEL, FOLDER_REPORT, FOLDER_CROP_SALAH):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LABEL_TIDAK_DIKENALI = "Tidak Dikenali"
N_TRAIN_PER_KELAS = 30
N_VAL_PER_KELAS = 10


def _urutan_numerik(path: Path) -> tuple[int, ...]:
    angka = [int(x) for x in re.findall(r"\d+", path.stem)]
    return tuple(angka) if angka else (0,)


def siapkan_crop_tidak_dikenali(detector):
    """Memproses foto mentah di dataset/tidak_dikenali dengan preprocessing yang sama."""
    if not FOLDER_TIDAK_DIKENALI_MENTAH.exists():
        raise FileNotFoundError(
            f"Folder {FOLDER_TIDAK_DIKENALI_MENTAH} tidak ditemukan. Pastikan folder berisi foto wajah non-anggota."
        )
    FOLDER_CROP_TIDAK_DIKENALI.mkdir(parents=True, exist_ok=True)
    for old in FOLDER_CROP_TIDAK_DIKENALI.glob("*.png"):
        old.unlink()

    files = sorted(
        f for f in FOLDER_TIDAK_DIKENALI_MENTAH.iterdir()
        if f.is_file() and f.suffix.lower() in pp.EKSTENSI
    )
    berhasil = 0
    for f in files:
        wajah, _ = pp.proses_file(str(f), detector, align=True, apply_clahe=False)
        if wajah is None:
            continue
        cv2.imwrite(str(FOLDER_CROP_TIDAK_DIKENALI / f"{f.stem}.png"), wajah)
        berhasil += 1
    print(f"Preprocessing dataset/tidak_dikenali: {berhasil}/{len(files)} wajah berhasil di-crop.", flush=True)


def muat_split_blok_semua_kelas():
    """Memuat seluruh kelas (4 anggota + Tidak Dikenali) dan membagi blok sebelum augmentasi."""
    detector = pp.buat_detektor(model_path=str(ROOT / pp.MODEL_PATH), min_confidence=0.3)
    try:
        siapkan_crop_tidak_dikenali(detector)
        label_names = sorted(d.name for d in FOLDER_CROP.iterdir() if d.is_dir())
        if LABEL_TIDAK_DIKENALI not in label_names:
            raise ValueError(f"Kelas {LABEL_TIDAK_DIKENALI} tidak ditemukan di {FOLDER_CROP}")

        splits = {"train": [], "val": [], "test": []}
        for kelas in label_names:
            files = sorted((FOLDER_CROP / kelas).glob("*.png"), key=_urutan_numerik)[:50]
            if len(files) < 50:
                raise ValueError(f"Jumlah gambar kelas {kelas} kurang dari 50 ({len(files)})")

            for idx, file_path in enumerate(files):
                raw_gray = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
                if raw_gray is None:
                    continue
                if raw_gray.shape != (pp.OUTPUT_SIZE, pp.OUTPUT_SIZE):
                    raw_gray = cv2.resize(raw_gray, (pp.OUTPUT_SIZE, pp.OUTPUT_SIZE), interpolation=cv2.INTER_AREA)

                # Tidak Dikenali sudah aligned saat siapkan_crop_tidak_dikenali, tetap jalankan fungsi yang sama
                aligned_gray = pp.luruskan_crop_wajah(raw_gray, detector)
                item = {
                    "kelas": kelas,
                    "file": str(file_path.relative_to(ROOT)),
                    "raw": raw_gray,
                    "aligned": aligned_gray,
                    "aligned_clahe": pp.terapkan_clahe(aligned_gray),
                    "seq_idx": idx,
                }
                if idx < N_TRAIN_PER_KELAS:
                    item["cv_block"] = idx // 10
                    splits["train"].append(item)
                elif idx < N_TRAIN_PER_KELAS + N_VAL_PER_KELAS:
                    splits["val"].append(item)
                else:
                    splits["test"].append(item)
    finally:
        detector.close()

    return label_names, splits


def muat_wajah_asing_luar_folder() -> list[dict]:
    """Memuat foto orang asing uji yang TIDAK ada di folder dataset/tidak_dikenali."""
    if not FOLDER_ASING_UJI.exists():
        return []
    detector = pp.buat_detektor(model_path=str(ROOT / pp.MODEL_PATH), min_confidence=0.5)
    items = []
    try:
        for f in sorted(FOLDER_ASING_UJI.iterdir()):
            if not f.is_file() or f.suffix.lower() not in pp.EKSTENSI:
                continue
            wajah_clahe, _ = pp.proses_file(str(f), detector, align=True, apply_clahe=True)
            wajah_raw, _ = pp.proses_file(str(f), detector, align=True, apply_clahe=False)
            if wajah_clahe is None or wajah_raw is None:
                continue
            items.append({
                "kelas": LABEL_TIDAK_DIKENALI,
                "file": str(f.relative_to(ROOT)),
                "raw": wajah_raw,
                "aligned_clahe": wajah_clahe,
            })
    finally:
        detector.close()
    return items


def ekstrak_fitur_set(
    items: list[dict],
    metode: str,
    use_clahe: bool = True,
    augment: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Mengekstrak fitur menggunakan `pp.ekstrak_fitur`.
    Jika augment=True, augmentasi cahaya/zoom/blur dilakukan pada citra sebelum CLAHE,
    lalu CLAHE diterapkan persis seperti alur kamera live.
    """
    X_list, y_list = [], []
    for item in items:
        base_img = item["aligned"] if use_clahe else item["raw"]
        if augment:
            for _, img_aug in pp.augmentasi_wajah_training(base_img):
                img_ready = pp.terapkan_clahe(img_aug) if use_clahe else img_aug
                X_list.append(pp.ekstrak_fitur(img_ready, metode=metode))
                y_list.append(item["kelas"])
        else:
            img_ready = item["aligned_clahe"] if use_clahe else item["raw"]
            X_list.append(pp.ekstrak_fitur(img_ready, metode=metode))
            y_list.append(item["kelas"])
    return np.vstack(X_list).astype(np.float32), np.array(y_list, dtype=str)


def buat_uji_sesi_berbeda(items: list[dict], metode: str, use_clahe: bool = True):
    """Simulasi foto baru dari sesi berbeda (redup gamma, silau, kamera blur, jarak jauh, flip+cahaya)."""
    X_list, y_list, img_list, meta_list = [], [], [], []
    for item in items:
        base = item["aligned"] if use_clahe else item["raw"]
        h, w = base.shape
        variasi = [
            ("asli", base),
            ("redup_gamma", np.clip((base.astype(np.float32) / 255.0) ** 1.5 * 210.0 + 10.0, 0, 255).astype(np.uint8)),
            ("terang_over", np.clip(base.astype(np.float32) * 1.25 + 30.0, 0, 255).astype(np.uint8)),
            ("kamera_blur", cv2.GaussianBlur(
                cv2.resize(cv2.resize(base, (56, 56), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR),
                (3, 3), 0.8
            )),
            ("jarak_jauh", cv2.resize(
                cv2.copyMakeBorder(base, 12, 12, 12, 12, cv2.BORDER_REPLICATE),
                (w, h), interpolation=cv2.INTER_AREA
            )),
            ("flip_cahaya", np.clip(cv2.flip(base, 1).astype(np.float32) * 0.8 + 20.0, 0, 255).astype(np.uint8)),
        ]
        for tag, img_v in variasi:
            img_ready = pp.terapkan_clahe(img_v) if use_clahe else img_v
            X_list.append(pp.ekstrak_fitur(img_ready, metode=metode))
            y_list.append(item["kelas"])
            img_list.append(img_ready)
            meta_list.append({"file": item["file"], "variasi": tag, "aktual": item["kelas"]})
    return np.vstack(X_list).astype(np.float32), np.array(y_list, dtype=str), img_list, meta_list


def bandingkan_fitur(splits: dict, label_names: list[str]) -> tuple[str, pd.DataFrame]:
    """Bandingkan HOG, LBP global, LBP spatial, dan HOG+LBP dengan CLAHE & alignment."""
    kandidat = ["hog", "lbp_global", "lbp_spatial", "hog_lbp"]
    block_ids = sorted({it["cv_block"] for it in splits["train"]})
    baris = []

    print("\n--- Perbandingan Fitur (CLAHE + Alignment) pada 5 Kelas ---", flush=True)
    for metode in kandidat:
        blok_aug, blok_clean, blok_sesi = {}, {}, {}
        for b_id in block_ids:
            sub = [it for it in splits["train"] if it["cv_block"] == b_id]
            blok_aug[b_id] = ekstrak_fitur_set(sub, metode=metode, use_clahe=True, augment=True)
            blok_clean[b_id] = ekstrak_fitur_set(sub, metode=metode, use_clahe=True, augment=False)
            X_s, y_s, _, _ = buat_uji_sesi_berbeda(sub, metode=metode, use_clahe=True)
            blok_sesi[b_id] = (X_s, y_s)

        cv_clean, cv_sesi = [], []
        for b_id in block_ids:
            X_tr_f = np.vstack([blok_aug[o][0] for o in block_ids if o != b_id])
            y_tr_f = np.concatenate([blok_aug[o][1] for o in block_ids if o != b_id])
            X_va_f, y_va_f = blok_clean[b_id]
            X_va_s, y_va_s = blok_sesi[b_id]

            clf = ExtraTreesClassifier(
                n_estimators=250, max_features="sqrt", class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=1
            )
            clf.fit(X_tr_f, y_tr_f)
            cv_clean.append(accuracy_score(y_va_f, clf.predict(X_va_f)))
            cv_sesi.append(accuracy_score(y_va_s, clf.predict(X_va_s)))

        X_tr_all = np.vstack([blok_aug[b][0] for b in block_ids])
        y_tr_all = np.concatenate([blok_aug[b][1] for b in block_ids])
        X_val, y_val = ekstrak_fitur_set(splits["val"], metode=metode, use_clahe=True, augment=False)
        X_val_s, y_val_s, _, _ = buat_uji_sesi_berbeda(splits["val"], metode=metode, use_clahe=True)

        clf_val = ExtraTreesClassifier(
            n_estimators=250, max_features="sqrt", class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=1
        )
        clf_val.fit(X_tr_all, y_tr_all)
        va_c = float(accuracy_score(y_val, clf_val.predict(X_val)))
        va_s = float(accuracy_score(y_val_s, clf_val.predict(X_val_s)))
        skor = 0.25 * float(np.mean(cv_clean)) + 0.25 * float(np.mean(cv_sesi)) + 0.25 * va_c + 0.25 * va_s
        baris.append({
            "metode": metode,
            "dimensi": int(X_tr_all.shape[1]),
            "cv_clean_acc": round(float(np.mean(cv_clean)), 4),
            "cv_sesi_baru_acc": round(float(np.mean(cv_sesi)), 4),
            "val_clean_acc": round(va_c, 4),
            "val_sesi_baru_acc": round(va_s, 4),
            "skor_gabungan": round(skor, 4),
        })
        print(
            f"  {metode:12s} (dim={X_tr_all.shape[1]:4d}) -> "
            f"CV_clean={np.mean(cv_clean):.4f}, CV_sesi={np.mean(cv_sesi):.4f}, "
            f"Val={va_c:.4f}, Val_sesi={va_s:.4f}, Skor={skor:.4f}",
            flush=True,
        )

    df_feat = pd.DataFrame(baris).sort_values("skor_gabungan", ascending=False).reset_index(drop=True)
    df_feat.to_csv(FOLDER_REPORT / "perbandingan_fitur_hog_lbp.csv", index=False)
    terbaik = str(df_feat.iloc[0]["metode"])
    print(f"Fitur terpilih: {terbaik}", flush=True)
    return terbaik, df_feat


def tuning_extratrees(splits: dict, label_names: list[str], metode: str):
    """Tuning hyperparameter ExtraTreesClassifier dengan 3-fold block CV (fitur dihitung 1x/blok)."""
    block_ids = sorted({it["cv_block"] for it in splits["train"]})
    blok_aug, blok_clean, blok_sesi = {}, {}, {}
    for b_id in block_ids:
        sub = [it for it in splits["train"] if it["cv_block"] == b_id]
        blok_aug[b_id] = ekstrak_fitur_set(sub, metode=metode, use_clahe=True, augment=True)
        blok_clean[b_id] = ekstrak_fitur_set(sub, metode=metode, use_clahe=True, augment=False)
        X_s, y_s, _, _ = buat_uji_sesi_berbeda(sub, metode=metode, use_clahe=True)
        blok_sesi[b_id] = (X_s, y_s)

    fold_cache = {}
    for b_id in block_ids:
        X_tr_f = np.vstack([blok_aug[o][0] for o in block_ids if o != b_id])
        y_tr_f = np.concatenate([blok_aug[o][1] for o in block_ids if o != b_id])
        X_va_f, y_va_f = blok_clean[b_id]
        X_va_s, y_va_s = blok_sesi[b_id]
        fold_cache[b_id] = (X_tr_f, y_tr_f, X_va_f, y_va_f, X_va_s, y_va_s)

    grid_kandidat = [
        {
            "n_estimators": n_est,
            "max_depth": md,
            "min_samples_leaf": msl,
            "min_samples_split": mss,
            "max_features": mf,
            "class_weight": cw,
        }
        for n_est, md, msl, mss, mf, cw in product(
            [250, 400, 500],
            [14, 22, None],
            [1, 2],
            [2, 5],
            ["sqrt", 0.25],
            ["balanced", "balanced_subsample"],
        )
    ]
    rng = np.random.default_rng(RANDOM_STATE)
    pilih_idx = sorted(rng.choice(len(grid_kandidat), size=min(18, len(grid_kandidat)), replace=False))
    kandidat = [grid_kandidat[int(i)] for i in pilih_idx]

    hasil, terbaik_skor, terbaik_params = [], -1.0, None
    print(f"\n--- Tuning ExtraTreesClassifier ({len(kandidat)} kombinasi x {len(block_ids)} block folds) ---", flush=True)
    for idx, params in enumerate(kandidat, start=1):
        f1_c, f1_s = [], []
        for b_id in block_ids:
            X_tr_f, y_tr_f, X_va_f, y_va_f, X_va_s, y_va_s = fold_cache[b_id]
            clf = ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1, **params)
            clf.fit(X_tr_f, y_tr_f)
            f1_c.append(f1_score(y_va_f, clf.predict(X_va_f), labels=label_names, average="macro", zero_division=0))
            f1_s.append(f1_score(y_va_s, clf.predict(X_va_s), labels=label_names, average="macro", zero_division=0))
        mc, ms = float(np.mean(f1_c)), float(np.mean(f1_s))
        skor = 0.5 * mc + 0.5 * ms
        hasil.append({**{k: str(v) for k, v in params.items()}, "cv_f1_clean": round(mc, 4), "cv_f1_sesi": round(ms, 4), "cv_score": round(skor, 4)})
        print(f"  [{idx:02d}/{len(kandidat)}] score={skor:.4f} (clean={mc:.4f}, sesi={ms:.4f})", flush=True)
        if skor > terbaik_skor:
            terbaik_skor = skor
            terbaik_params = dict(params)

    df_tuning = pd.DataFrame(hasil).sort_values("cv_score", ascending=False).reset_index(drop=True)
    df_tuning.to_csv(FOLDER_REPORT / "hasil_tuning_extratrees.csv", index=False)
    print(f"Parameter terbaik (CV={terbaik_skor:.4f}): {terbaik_params}", flush=True)
    return terbaik_params, df_tuning


def prediksi_dengan_batas(
    model: ExtraTreesClassifier,
    X: np.ndarray,
    conf_threshold: float,
    margin_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Aturan prediksi tunggal:
    -> 'Tidak Dikenali' jika kelas teratas adalah 'Tidak Dikenali',
       ATAU probabilitas teratas < conf_threshold,
       ATAU selisih probabilitas peringkat 1 & 2 < margin_threshold.
    """
    probs = model.predict_proba(X)
    classes = np.asarray(model.classes_, dtype=str)
    top_idx = np.argmax(probs, axis=1)
    top_prob = probs[np.arange(len(X)), top_idx]
    sorted_p = np.sort(probs, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]

    preds = classes[top_idx].copy()
    tolak_mask = (
        (preds == LABEL_TIDAK_DIKENALI)
        | (top_prob < conf_threshold)
        | (margins < margin_threshold)
    )
    preds[tolak_mask] = LABEL_TIDAK_DIKENALI
    return preds, probs


def kalibrasi_ambang_validasi(
    model: ExtraTreesClassifier,
    X_val_clean: np.ndarray,
    y_val_clean: np.ndarray,
    X_val_sesi: np.ndarray,
    y_val_sesi: np.ndarray,
    X_val_asing: np.ndarray,
) -> dict:
    """Menentukan confidence_threshold dan margin_threshold dari data validasi
    yang berisi wajah terdaftar dan wajah asing yang tidak dipakai training.
    """
    X_gab = np.vstack([X_val_clean, X_val_sesi])
    y_gab = np.concatenate([y_val_clean, y_val_sesi])
    if len(X_val_asing) > 0:
        X_gab = np.vstack([X_gab, X_val_asing])
        y_gab = np.concatenate([y_gab, np.array([LABEL_TIDAK_DIKENALI] * len(X_val_asing), dtype=str)])

    classes = [str(c) for c in model.classes_]
    probs_all = model.predict_proba(X_gab)
    classes_arr = np.asarray(classes, dtype=str)
    top_idx = np.argmax(probs_all, axis=1)
    top_names = classes_arr[top_idx]
    top_probs = probs_all[np.arange(len(X_gab)), top_idx]
    sorted_p = np.sort(probs_all, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]

    reg_mask = y_gab != LABEL_TIDAK_DIKENALI
    td_mask = y_gab == LABEL_TIDAK_DIKENALI

    baris = []
    terbaik = None
    terbaik_skor = -1.0

    for ct in np.round(np.arange(0.30, 0.66, 0.02), 2):
        for mt in np.round(np.arange(0.02, 0.32, 0.02), 2):
            preds = top_names.copy()
            preds[(preds == LABEL_TIDAK_DIKENALI) | (top_probs < ct) | (margins < mt)] = LABEL_TIDAK_DIKENALI

            f1_all = float(f1_score(y_gab, preds, labels=classes, average="macro", zero_division=0))
            reg_acc = float(accuracy_score(y_gab[reg_mask], preds[reg_mask]))
            reg_tertolak = float(np.mean(preds[reg_mask] == LABEL_TIDAK_DIKENALI))
            td_recall = float(np.mean(preds[td_mask] == LABEL_TIDAK_DIKENALI))
            asing_lolos = 1.0 - td_recall
            balanced = 0.5 * reg_acc + 0.5 * td_recall

            row = {
                "confidence_threshold": float(ct),
                "margin_threshold": float(mt),
                "val_f1_macro": round(f1_all, 4),
                "val_balanced_acc": round(balanced, 4),
                "val_registered_acc": round(reg_acc, 4),
                "val_registered_tertolak": round(reg_tertolak, 4),
                "val_stranger_recall": round(td_recall, 4),
                "val_stranger_lolos": round(asing_lolos, 4),
            }
            baris.append(row)
            # Seimbangkan akurasi pengenalan terdaftar & penolakan wajah asing
            skor = 0.5 * balanced + 0.5 * f1_all
            if skor > terbaik_skor:
                terbaik_skor = skor
                terbaik = row

    pd.DataFrame(baris).sort_values("val_f1_macro", ascending=False).to_csv(
        FOLDER_REPORT / "kalibrasi_margin_validasi.csv", index=False
    )
    print("Kalibrasi dua batas dari validasi:", terbaik, flush=True)
    return terbaik


def simpan_confusion_matrix(y_true, y_pred, labels, judul: str, path_out: Path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(judul, fontsize=11.5, fontweight="bold", pad=12)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylabel("Label Aktual")
    ax.set_xlabel("Label Prediksi")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#1f2937"
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=9, fontweight="medium"
            )
    plt.tight_layout()
    plt.savefig(path_out, dpi=160)
    plt.close()
    return cm


def simpan_perbandingan_crop_salah(
    err_records: list[dict],
    splits: dict,
    path_out: Path,
):
    """Menyimpan crop yang salah dikenali beserta perbandingan visual dengan crop training."""
    for old in FOLDER_CROP_SALAH.glob("*.png"):
        old.unlink()

    if not err_records:
        return

    # Simpan crop salah ke reports/crop_salah_dikenali/
    for idx, rec in enumerate(err_records, start=1):
        fname = f"salah_{idx:02d}_aktual_{rec['aktual']}_pred_{rec['prediksi']}_{rec['variasi']}.png"
        cv2.imwrite(str(FOLDER_CROP_SALAH / fname), rec["crop"])

    # Susun grid perbandingan hingga 4 kasus: [Crop Salah | Contoh Training Aktual | Contoh Training Prediksi]
    contoh_train = {}
    for it in splits["train"]:
        if it["kelas"] not in contoh_train:
            contoh_train[it["kelas"]] = it["aligned_clahe"]

    sample_errs = err_records[:4]
    rows = len(sample_errs)
    fig, axes = plt.subplots(rows, 3, figsize=(10.5, 3.2 * rows))
    axes = np.atleast_2d(axes)

    for r, rec in enumerate(sample_errs):
        axes[r, 0].imshow(rec["crop"], cmap="gray")
        axes[r, 0].set_title(
            f"Crop Salah ({rec['variasi']})\nAktual: {rec['aktual']} -> Pred: {rec['prediksi']}\nTop3: {rec['top3']}",
            fontsize=8.5, color="#dc2626", fontweight="bold"
        )
        axes[r, 0].axis("off")

        tr_akt = contoh_train.get(rec["aktual"], rec["crop"])
        axes[r, 1].imshow(tr_akt, cmap="gray")
        axes[r, 1].set_title(f"Contoh Crop Training\nKelas Aktual: {rec['aktual']}", fontsize=8.5)
        axes[r, 1].axis("off")

        tr_pred = contoh_train.get(rec["prediksi"], rec["crop"])
        axes[r, 2].imshow(tr_pred, cmap="gray")
        axes[r, 2].set_title(f"Contoh Crop Training\nKelas Terprediksi: {rec['prediksi']}", fontsize=8.5)
        axes[r, 2].axis("off")

    fig.suptitle("Perbandingan Crop Wajah Salah Dikenali vs Crop Data Training (Setelah CLAHE + Alignment)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path_out, dpi=150)
    plt.close()


def main():
    print("=" * 68)
    print(" LANGKAH 2 & 3: 5-KELAS EXTRATREES + CLAHE + ALIGNMENT + MARGIN")
    print("=" * 68)

    label_names, splits = muat_split_blok_semua_kelas()
    asing_uji = muat_wajah_asing_luar_folder()
    print(
        f"Kelas ({len(label_names)}): {label_names} | "
        f"Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}, "
        f"Orang Asing Uji (di luar folder)={len(asing_uji)}",
        flush=True,
    )

    # 1. BASELINE SEBELUM PERBAIKAN (4 kelas lama tanpa Tidak Dikenali, tanpa CLAHE, tanpa alignment/augmentasi)
    reg_classes = [c for c in label_names if c != LABEL_TIDAK_DIKENALI]
    tr_reg = [it for it in splits["train"] if it["kelas"] != LABEL_TIDAK_DIKENALI]
    te_reg = [it for it in splits["test"] if it["kelas"] != LABEL_TIDAK_DIKENALI]

    X_b_tr, y_b_tr = ekstrak_fitur_set(tr_reg, metode="lbp_spatial", use_clahe=False, augment=False)
    X_b_te, y_b_te = ekstrak_fitur_set(te_reg, metode="lbp_spatial", use_clahe=False, augment=False)
    X_b_sesi, y_b_sesi, _, _ = buat_uji_sesi_berbeda(te_reg, metode="lbp_spatial", use_clahe=False)

    base_clf = ExtraTreesClassifier(
        n_estimators=200, max_features="sqrt", class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1
    )
    base_clf.fit(X_b_tr, y_b_tr)
    pred_b_te = base_clf.predict(X_b_te)
    pred_b_sesi = base_clf.predict(X_b_sesi)

    # Bagi orang asing di luar folder tidak_dikenali secara disiplin:
    # 20 untuk VALIDASI kalibrasi dua batas, 20 untuk TEST murni (tidak disentuh saat kalibrasi)
    asing_val = asing_uji[: len(asing_uji) // 2]
    asing_test = asing_uji[len(asing_uji) // 2 :]

    # Uji baseline pada wajah asing test -> semuanya dipaksa masuk salah satu dari 4 nama (0% ditolak!)
    if asing_test:
        X_b_asg = np.vstack([pp.ekstrak_fitur(it["raw"], metode="lbp_spatial") for it in asing_test]).astype(np.float32)
        pred_b_asg = base_clf.predict(X_b_asg)
        acc_b_asg = float(np.mean(pred_b_asg == LABEL_TIDAK_DIKENALI))
    else:
        acc_b_asg = 0.0

    # 2. BANDINGKAN FITUR DENGAN CLAHE + ALIGNMENT
    best_feature, df_feat = bandingkan_fitur(splits, label_names)

    # 3. TUNING EXTRATREES DENGAN CROSS-VALIDATION
    best_params, _ = tuning_extratrees(splits, label_names, best_feature)

    # 4. LATIH MODEL SPLIT & KALIBRASI DUA BATAS (CONFIDENCE & MARGIN) PADA DATA VALIDASI
    X_tr_a, y_tr_a = ekstrak_fitur_set(splits["train"], metode=best_feature, use_clahe=True, augment=True)
    X_val_c, y_val_c = ekstrak_fitur_set(splits["val"], metode=best_feature, use_clahe=True, augment=False)
    X_val_s, y_val_s, _, _ = buat_uji_sesi_berbeda(splits["val"], metode=best_feature, use_clahe=True)
    X_val_asg = (
        np.vstack([pp.ekstrak_fitur(it["aligned_clahe"], metode=best_feature) for it in asing_val]).astype(np.float32)
        if asing_val else np.zeros((0, X_tr_a.shape[1]), dtype=np.float32)
    )

    model_split = ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1, **best_params)
    model_split.fit(X_tr_a, y_tr_a)

    kalibrasi = kalibrasi_ambang_validasi(model_split, X_val_c, y_val_c, X_val_s, y_val_s, X_val_asg)
    conf_t = kalibrasi["confidence_threshold"]
    margin_t = kalibrasi["margin_threshold"]

    # 5. EVALUASI PADA TEST SET & TEST SESI BERBEDA + ORANG ASING TEST MURNI
    X_te_c, y_te_c = ekstrak_fitur_set(splits["test"], metode=best_feature, use_clahe=True, augment=False)
    X_te_s, y_te_s, imgs_te_s, meta_te_s = buat_uji_sesi_berbeda(splits["test"], metode=best_feature, use_clahe=True)

    pred_a_te, probs_a_te = prediksi_dengan_batas(model_split, X_te_c, conf_t, margin_t)
    pred_a_sesi, probs_a_sesi = prediksi_dengan_batas(model_split, X_te_s, conf_t, margin_t)

    if asing_test:
        X_a_asg = np.vstack([pp.ekstrak_fitur(it["aligned_clahe"], metode=best_feature) for it in asing_test]).astype(np.float32)
        y_a_asg = np.array([LABEL_TIDAK_DIKENALI] * len(asing_test), dtype=str)
        pred_a_asg, probs_a_asg = prediksi_dengan_batas(model_split, X_a_asg, conf_t, margin_t)
        acc_a_asg = float(np.mean(pred_a_asg == LABEL_TIDAK_DIKENALI))
    else:
        pred_a_asg, probs_a_asg, y_a_asg, acc_a_asg = np.array([]), np.zeros((0, len(label_names))), np.array([]), 0.0

    # Hitung laporan eksplisit: % wajah asing yang lolos & % wajah terdaftar yang tertolak
    reg_te_mask = y_te_c != LABEL_TIDAK_DIKENALI
    reg_sesi_mask = y_te_s != LABEL_TIDAK_DIKENALI
    terdaftar_tertolak_clean = float(np.mean(pred_a_te[reg_te_mask] == LABEL_TIDAK_DIKENALI))
    terdaftar_tertolak_sesi = float(np.mean(pred_a_sesi[reg_sesi_mask] == LABEL_TIDAK_DIKENALI))
    asing_lolos_test = float(1.0 - acc_a_asg)
    print(
        f"\n--- RINGKASAN PENOLAKAN & KEBOCORAN TEST MURNI ---\n"
        f"  Wajah asing lolos (salah dikenali sbg anggota): {asing_lolos_test*100:.2f}% ({int(np.sum(pred_a_asg != LABEL_TIDAK_DIKENALI))}/{len(asing_test)})\n"
        f"  Wajah terdaftar tertolak (clean test):         {terdaftar_tertolak_clean*100:.2f}%\n"
        f"  Wajah terdaftar tertolak (sesi berbeda test):  {terdaftar_tertolak_sesi*100:.2f}%",
        flush=True,
    )

    # Catat & simpan hasil crop wajah yang salah dikenali untuk perbandingan visual
    classes_eval = [str(c) for c in model_split.classes_]
    err_records = []
    for i, (yt, yp) in enumerate(zip(y_te_s, pred_a_sesi)):
        if yt != yp:
            top3 = np.argsort(probs_a_sesi[i])[::-1][:3]
            top3_str = ", ".join(f"{classes_eval[j]}:{probs_a_sesi[i, j]:.2f}" for j in top3)
            err_records.append({
                "aktual": yt,
                "prediksi": yp,
                "variasi": meta_te_s[i]["variasi"],
                "file": meta_te_s[i]["file"],
                "top3": top3_str,
                "crop": imgs_te_s[i],
            })
    for i, yp in enumerate(pred_a_asg):
        if yp != LABEL_TIDAK_DIKENALI:
            top3 = np.argsort(probs_a_asg[i])[::-1][:3]
            top3_str = ", ".join(f"{classes_eval[j]}:{probs_a_asg[i, j]:.2f}" for j in top3)
            err_records.append({
                "aktual": LABEL_TIDAK_DIKENALI,
                "prediksi": yp,
                "variasi": "asing_luar_folder",
                "file": asing_test[i]["file"],
                "top3": top3_str,
                "crop": asing_test[i]["aligned_clahe"],
            })
    simpan_perbandingan_crop_salah(err_records, splits, FOLDER_REPORT / "perbandingan_crop_salah_vs_train.png")

    # Akurasi per orang: Sebelum vs Sesudah
    per_orang_rows = []
    for cls in reg_classes:
        m_b_c = y_b_te == cls
        m_b_s = y_b_sesi == cls
        m_a_c = y_te_c == cls
        m_a_s = y_te_s == cls
        per_orang_rows.append({
            "kelas": cls,
            "sebelum_test_clean": round(float(np.mean(pred_b_te[m_b_c] == cls)), 4),
            "sesudah_test_clean": round(float(np.mean(pred_a_te[m_a_c] == cls)), 4),
            "sebelum_sesi_baru": round(float(np.mean(pred_b_sesi[m_b_s] == cls)), 4),
            "sesudah_sesi_baru": round(float(np.mean(pred_a_sesi[m_a_s] == cls)), 4),
        })
    per_orang_rows.append({
        "kelas": "Orang Asing (di luar tidak_dikenali)",
        "sebelum_test_clean": round(acc_b_asg, 4),
        "sesudah_test_clean": round(acc_a_asg, 4),
        "sebelum_sesi_baru": round(acc_b_asg, 4),
        "sesudah_sesi_baru": round(acc_a_asg, 4),
    })
    df_per_orang = pd.DataFrame(per_orang_rows)
    df_per_orang.to_csv(FOLDER_REPORT / "akurasi_per_orang_sebelum_sesudah.csv", index=False)

    print("\n--- AKURASI PER ORANG (SEBELUM vs SESUDAH) ---")
    print(df_per_orang.to_string(index=False), flush=True)

    # Confusion Matrix
    cm_te = simpan_confusion_matrix(
        y_te_c, pred_a_te, classes_eval,
        f"Confusion Matrix ExtraTrees 5 Kelas ({best_feature} + CLAHE) - Test Clean (N={len(y_te_c)})",
        FOLDER_REPORT / "confusion_matrix_extra_trees.png",
    )
    y_gab_s_true = np.concatenate([y_te_s, y_a_asg]) if len(y_a_asg) else y_te_s
    y_gab_s_pred = np.concatenate([pred_a_sesi, pred_a_asg]) if len(y_a_asg) else pred_a_sesi
    cm_sesi = simpan_confusion_matrix(
        y_gab_s_true, y_gab_s_pred, classes_eval,
        f"Confusion Matrix Test Sesi Berbeda + {len(asing_uji)} Orang Asing Terpisah",
        FOLDER_REPORT / "confusion_matrix_webcam.png",
    )

    # Grafik Before vs After
    before_agg = {
        "test_clean": float(accuracy_score(y_b_te, pred_b_te)),
        "test_sesi_baru": float(accuracy_score(y_b_sesi, pred_b_sesi)),
        "orang_asing": acc_b_asg,
    }
    after_agg = {
        "test_clean": float(accuracy_score(y_te_c, pred_a_te)),
        "test_sesi_baru": float(accuracy_score(y_te_s, pred_a_sesi)),
        "orang_asing": acc_a_asg,
    }

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ks = ["test_clean", "test_sesi_baru", "orang_asing"]
    xl = ["Test Bersih\n(Unseen Block)", "Test Sesi Berbeda\n(Cahaya/Jarak/Blur/Flip)", f"Orang Asing Baru\n(Di luar tidak_dikenali, N={len(asing_uji)})"]
    xp = np.arange(len(ks))
    w = 0.34
    b1 = ax.bar(xp - w / 2, [before_agg[k] * 100 for k in ks], w, label="Sebelum (4 Kelas, Tanpa CLAHE/Tidak Dikenali)", color="#94a3b8")
    b2 = ax.bar(xp + w / 2, [after_agg[k] * 100 for k in ks], w, label="Sesudah (5 Kelas, CLAHE + Align + Margin)", color="#16a34a")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Akurasi (%)")
    ax.set_title("Perbandingan Performa Sebelum vs Sesudah Perbaikan (ExtraTreesClassifier)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(xl)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FOLDER_REPORT / "perbandingan_akurasi_sebelum_sesudah.png", dpi=160)
    plt.close()

    # 6. LATIH MODEL FINAL PADA SELURUH 250 FOTO (5 x 50) YANG SUDAH DIALIGN + AUGMENTASI + CLAHE
    semua_items = splits["train"] + splits["val"] + splits["test"]
    X_full, y_full = ekstrak_fitur_set(semua_items, metode=best_feature, use_clahe=True, augment=True)
    model_final = ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1, **best_params)
    model_final.fit(X_full, y_full)

    model_path = FOLDER_MODEL / "extra_trees_hog_lbp.joblib"
    joblib.dump(model_final, model_path)
    print("\nModel final tersimpan ke:", model_path)
    print("model.classes_:", model_final.classes_.tolist())

    metrics_out = {
        "algorithm": "ExtraTreesClassifier",
        "feature_method": best_feature,
        "clahe": True,
        "eye_alignment": True,
        "unknown_class_name": LABEL_TIDAK_DIKENALI,
        "calibrated_thresholds": kalibrasi,
        "open_set_rates": {
            "stranger_lolos_pct": round(asing_lolos_test * 100.0, 2),
            "registered_tertolak_clean_pct": round(terdaftar_tertolak_clean * 100.0, 2),
            "registered_tertolak_sesi_pct": round(terdaftar_tertolak_sesi * 100.0, 2),
        },
        "dataset": {
            "total_base_samples": len(semua_items),
            "total_augmented_full": int(len(X_full)),
            "total_features": int(X_full.shape[1]),
            "classes": model_final.classes_.tolist(),
            "heldout_stranger_val_count": len(asing_val),
            "heldout_stranger_test_count": len(asing_test),
        },
        "best_params": {k: str(v) for k, v in best_params.items()},
        "feature_comparison": df_feat.to_dict(orient="records"),
        "comparison_before_after": {"before": before_agg, "after": after_agg},
        "per_person_comparison": per_orang_rows,
        "test_report": {
            "labels": classes_eval,
            "confusion_matrix_clean": cm_te.tolist(),
            "confusion_matrix_sesi_dan_asing": cm_sesi.tolist(),
            "classification_report_sesi_dan_asing": classification_report(
                y_gab_s_true, y_gab_s_pred, labels=classes_eval, output_dict=True, zero_division=0
            ),
        },
        "model_path": str(model_path.relative_to(ROOT)),
    }
    (FOLDER_MODEL / "metrics.json").write_text(
        json.dumps(metrics_out, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print("Metrics tersimpan ke:", FOLDER_MODEL / "metrics.json")


if __name__ == "__main__":
    main()
