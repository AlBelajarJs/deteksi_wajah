import numpy as np

PATH_DATASET = "hasil_preprocessing/fitur/fitur_hog_lbp.npz"

data = np.load(PATH_DATASET, allow_pickle=False)

X = data["X"]
y = data["y"]
label_names = data["label_names"]

print("===== INFORMASI DATASET =====")
print("Bentuk X:", X.shape)
print("Bentuk y:", y.shape)
print("Nama kelas:", label_names)

print("\n===== DISTRIBUSI KELAS =====")

for i, nama in enumerate(label_names):
    jumlah = np.sum(y == i)
    print(f"{nama}: {jumlah} gambar")

print("\n===== VALIDASI DATA =====")
print("Semua fitur valid:", np.isfinite(X).all())
print("Jumlah nilai NaN:", np.isnan(X).sum())
print("Jumlah nilai Inf:", np.isinf(X).sum())