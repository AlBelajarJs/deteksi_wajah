
"""
train_model.py
Pelatihan dan perbandingan model klasifikasi wajah empat anggota.

Model:
1. SVM RBF
2. Extra Trees Classifier

Evaluasi:
Nested Stratified Cross-Validation
"""

import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).parent

PATH_DATASET = ROOT / "hasil_preprocessing" / "fitur" / "fitur_hog_lbp.npz"

FOLDER_MODEL = ROOT / "models"
FOLDER_REPORT = ROOT / "reports"

FOLDER_MODEL.mkdir(exist_ok=True)
FOLDER_REPORT.mkdir(exist_ok=True)

RANDOM_STATE = 42
OUTER_FOLD = 5
INNER_FOLD = 3


# ==========================================
# 2. MEMUAT DATASET
# ==========================================

def load_dataset():

    if not PATH_DATASET.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {PATH_DATASET}"
        )

    data = np.load(PATH_DATASET, allow_pickle=False)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    label_names = data["label_names"].astype(str).tolist()
    file_asli = data["file_asli"].astype(str).tolist()

    if X.ndim != 2:
        raise ValueError("X harus berbentuk matriks 2 dimensi.")

    if len(X) != len(y) or len(X) != len(file_asli):
        raise ValueError("Jumlah X, y, dan file_asli tidak sama.")

    if not np.isfinite(X).all():
        raise ValueError("Dataset mengandung NaN atau Inf.")

    if sorted(np.unique(y).tolist()) != list(range(len(label_names))):
        raise ValueError("Mapping label tidak sesuai.")

    print("\n===== INFORMASI DATASET =====")
    print("Jumlah sampel:", len(X))
    print("Jumlah fitur:", X.shape[1])

    for i, nama in enumerate(label_names):
        print(f"{nama}: {np.sum(y == i)} gambar")

    return X, y, label_names, file_asli


# ==========================================
# 3. KONFIGURASI MODEL
# ==========================================

def create_models():

    # SVM dengan StandardScaler
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE
        ))
    ])

    param_svm = {
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", 0.001, 0.01]
    }

    # Extra Trees sebagai pembanding
    extra_trees = ExtraTreesClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    param_extra = {
        "n_estimators": [200, 300],
        "max_features": ["sqrt", 0.1]
    }

    return {
        "SVM": (svm, param_svm),
        "Extra Trees": (extra_trees, param_extra)
    }


# ==========================================
# 4. EVALUASI NESTED CROSS-VALIDATION
# ==========================================

def evaluate_model(name, estimator, param_grid, X, y, label_names, file_asli):

    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLD,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLD,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    oof_predictions = np.zeros(len(y), dtype=int)

    fold_results = []

    print(f"\n{'=' * 55}")
    print(f"EVALUASI MODEL: {name}")
    print(f"{'=' * 55}")

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=inner_cv,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        model_fold = search.best_estimator_
        prediction = model_fold.predict(X_test)

        oof_predictions[test_idx] = prediction

        accuracy = accuracy_score(y_test, prediction)
        f1 = f1_score(
            y_test, prediction,
            average="macro",
            zero_division=0
        )

        fold_results.append({
            "fold": fold,
            "accuracy": float(accuracy),
            "f1_macro": float(f1),
            "best_params": {
                k: str(v)
                for k, v in search.best_params_.items()
            }
        })

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"F1={f1:.4f}"
        )

    # Menghitung hasil gabungan seluruh prediksi OOF
    labels = list(range(len(label_names)))

    accuracy = accuracy_score(y, oof_predictions)

    precision = precision_score(
        y, oof_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y, oof_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y, oof_predictions,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y, oof_predictions,
        labels=labels
    )

    report = classification_report(
        y,
        oof_predictions,
        labels=labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )

    print("\n===== HASIL EVALUASI OOF =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    # Menyimpan confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xticks(rotation=25)
    plt.tight_layout()

    nama_file = name.lower().replace(" ", "_")

    plt.savefig(
        FOLDER_REPORT / f"confusion_matrix_{nama_file}.png",
        dpi=150
    )

    plt.close()

    # Mencatat sampel yang salah diklasifikasikan
    errors = []

    for i, (actual, predicted) in enumerate(zip(y, oof_predictions)):

        if actual != predicted:

            errors.append({
                "file": file_asli[i],
                "actual": label_names[actual],
                "predicted": label_names[predicted]
            })

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "fold_results": fold_results,
        "misclassified_samples": errors
    }


# ==========================================
# 5. MELATIH MODEL FINAL
# ==========================================

def train_final_model(name, estimator, param_grid, X, y):

    cv = StratifiedKFold(
        n_splits=OUTER_FOLD,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    print(f"\nMelatih model final: {name}")

    search.fit(X, y)

    model = search.best_estimator_

    filename = name.lower().replace(" ", "_")
    model_path = FOLDER_MODEL / f"{filename}_hog_lbp.joblib"

    joblib.dump(model, model_path)

    print("Parameter terbaik:", search.best_params_)
    print("Model tersimpan:", model_path)

    return {
        "best_params_final": {
            k: str(v)
            for k, v in search.best_params_.items()
        },
        "best_cv_f1_macro": float(search.best_score_),
        "model_path": str(model_path.relative_to(ROOT))
    }


# ==========================================
# 6. VISUALISASI PERBANDINGAN MODEL
# ==========================================

def save_comparison(results):

    names = list(results.keys())

    scores = [
        results[name]["f1_macro"]
        for name in names
    ]

    plt.figure(figsize=(7, 5))

    plt.bar(names, scores)

    plt.ylabel("Macro F1-Score")
    plt.ylim(0, 1)
    plt.title("Perbandingan Model Klasifikasi Wajah")

    plt.tight_layout()

    plt.savefig(
        FOLDER_REPORT / "model_comparison.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 7. EKSEKUSI UTAMA
# ==========================================

def main():

    X, y, label_names, file_asli = load_dataset()

    models = create_models()

    all_results = {}

    final_models = {}

    for name, (estimator, param_grid) in models.items():

        # Evaluasi menggunakan nested CV
        all_results[name] = evaluate_model(
            name,
            estimator,
            param_grid,
            X,
            y,
            label_names,
            file_asli
        )

        # Melatih model final menggunakan seluruh dataset
        final_models[name] = train_final_model(
            name,
            estimator,
            param_grid,
            X,
            y
        )

    save_comparison(all_results)

    # Menyimpan seluruh hasil eksperimen
    output = {
        "dataset": {
            "total_samples": int(len(X)),
            "total_features": int(X.shape[1]),
            "classes": label_names
        },
        "evaluation": {
            "method": "Nested Stratified Cross-Validation",
            "outer_fold": OUTER_FOLD,
            "inner_fold": INNER_FOLD,
            "scoring": "f1_macro"
        },
        "models": all_results,
        "final_models": final_models
    }

    with open(
        FOLDER_MODEL / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=4,
            ensure_ascii=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        )

    print("\n" + "=" * 55)
    print("PELATIHAN DAN EVALUASI SELESAI")
    print("=" * 55)

    for name, result in all_results.items():
        print(
            f"{name}: "
            f"Accuracy={result['accuracy']:.4f}, "
            f"F1={result['f1_macro']:.4f}"
        )

    print("\nHasil tersedia di folder models/ dan reports/")


if __name__ == "__main__":
    main()
