
from pathlib import Path
from collections import defaultdict
import hashlib

import cv2
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).parent
DATASET = ROOT / "Dataset wajah"
OUTPUT = ROOT / "hasil_pemeriksaan"

OUTPUT.mkdir(exist_ok=True)

KELAS = ["Mawa", "Verdy", "Deo", "Algifari"]
EKSTENSI = [".jpg", ".jpeg", ".png"]

TARGET = 50

data_kualitas = []
data_statistik = []
data_duplikasi = []

# Menyimpan hash gambar seluruh kelas
hash_gambar = defaultdict(list)

# ==========================================
# 2. PEMERIKSAAN DATASET
# ==========================================

print("=" * 55)
print(" ANALISIS DATASET KLASIFIKASI WAJAH")
print("=" * 55)

for kelas in KELAS:

    folder = DATASET / kelas

    if not folder.exists():
        print(f"Folder tidak ditemukan: {kelas}")
        continue

    gambar = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in EKSTENSI
    ]

    jumlah = len(gambar)
    valid = 0
    rusak = 0
    duplikat = 0
    layak = 0

    print(f"\nMemeriksa kelas: {kelas}")
    print(f"Jumlah gambar: {jumlah}")

    # ======================================
    # 3. PEMERIKSAAN SETIAP GAMBAR
    # ======================================

    for file in gambar:

        status = "Layak"
        lebar = 0
        tinggi = 0
        brightness = 0
        blur = 0
        nilai_hash = ""

        try:
            # Memeriksa file gambar
            with Image.open(file) as img:
                img.verify()

            # Membaca gambar
            img = cv2.imread(str(file))

            if img is None:
                raise ValueError("Gambar tidak terbaca")

            valid += 1

            tinggi, lebar = img.shape[:2]

            # Mengubah ke grayscale
            abu = cv2.cvtColor(
                img, cv2.COLOR_BGR2GRAY
            )

            # Menghitung brightness
            brightness = abu.mean()

            # Menghitung ketajaman
            blur = cv2.Laplacian(
                abu, cv2.CV_64F
            ).var()

            # ==================================
            # 4. DETEKSI DUPLIKASI
            # ==================================

            with open(file, "rb") as f:
                nilai_hash = hashlib.sha256(
                    f.read()
                ).hexdigest()

            hash_gambar[nilai_hash].append({
                "kelas": kelas,
                "file": file.name
            })

            # ==================================
            # 5. PEMERIKSAAN KUALITAS
            # ==================================

            if lebar < 100 or tinggi < 100:
                status = "Resolusi terlalu kecil"

            elif brightness < 40:
                status = "Terlalu gelap"

            elif brightness > 220:
                status = "Terlalu terang"

            elif blur < 30:
                status = "Berpotensi buram"

            else:
                layak += 1

        except Exception:
            status = "File rusak"
            rusak += 1

        data_kualitas.append({
            "Kelas": kelas,
            "Nama File": file.name,
            "Lebar": lebar,
            "Tinggi": tinggi,
            "Brightness": round(brightness, 2),
            "Ketajaman": round(blur, 2),
            "Hash": nilai_hash,
            "Status": status
        })

    # Statistik awal kelas
    data_statistik.append({
        "Kelas": kelas,
        "Jumlah Foto": jumlah,
        "Target": TARGET,
        "Persentase": round(jumlah / 200 * 100, 2),
        "File Valid": valid,
        "File Rusak": rusak
    })
    

# ==========================================
# MEMERIKSA FOTO DUPLIKAT YANG DIPINDAHKAN
# ==========================================

FOLDER_DUPLIKAT = DATASET / "duplikat_ditemukan"

if FOLDER_DUPLIKAT.exists():

    for kelas in KELAS:

        folder = FOLDER_DUPLIKAT / kelas

        if not folder.exists():
            continue

        for file in folder.iterdir():

            if not file.is_file() or file.suffix.lower() not in EKSTENSI:
                continue

            with open(file, "rb") as f:
                nilai_hash = hashlib.sha256(
                    f.read()
                ).hexdigest()

            hash_gambar[nilai_hash].append({
                "kelas": kelas,
                "file": file.name + " (folder duplikat)"
            })


# ==========================================
# 6. HASIL PEMERIKSAAN DUPLIKASI
# ==========================================

print("\n" + "=" * 55)
print(" HASIL PEMERIKSAAN DUPLIKASI")
print("=" * 55)

total_duplikat = 0

for nilai_hash, daftar in hash_gambar.items():

    if len(daftar) > 1:

        total_duplikat += len(daftar) - 1

        for item in daftar:

            data_duplikasi.append({
                "Kelas": item["kelas"],
                "Nama File": item["file"],
                "Jumlah File Identik": len(daftar),
                "Kelompok Hash": nilai_hash
            })

        print("\nDitemukan gambar identik:")

        for item in daftar:
            print(f"- {item['kelas']}/{item['file']}")

print("\nTotal file duplikat berlebih:", total_duplikat)

# ==========================================
# 7. MENYIMPAN LAPORAN CSV
# ==========================================

df_kualitas = pd.DataFrame(data_kualitas)
df_statistik = pd.DataFrame(data_statistik)
df_duplikasi = pd.DataFrame(data_duplikasi)

df_kualitas.to_csv(
    OUTPUT / "hasil_kualitas.csv",
    index=False
)

df_statistik.to_csv(
    OUTPUT / "statistik_dataset.csv",
    index=False
)

df_duplikasi.to_csv(
    OUTPUT / "laporan_duplikasi.csv",
    index=False
)

# ==========================================
# 8. MENAMPILKAN STATISTIK
# ==========================================

print("\n" + "=" * 55)
print(" STATISTIK DATASET")
print("=" * 55)

print(df_statistik.to_string(index=False))

print("\nTotal foto:",
      df_statistik["Jumlah Foto"].sum())

print("\nHasil kualitas gambar:")
print(df_kualitas["Status"].value_counts())

# ==========================================
# 9. VISUALISASI DISTRIBUSI
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    df_statistik["Kelas"],
    df_statistik["Jumlah Foto"]
)

plt.axhline(
    y=TARGET,
    linestyle="--",
    label="Target 50 foto"
)

plt.title("Distribusi Dataset Wajah")
plt.xlabel("Kelas")
plt.ylabel("Jumlah Foto")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "distribusi_dataset.png"
)

plt.show()

# ==========================================
# 10. VISUALISASI PERSENTASE
# ==========================================

plt.figure(figsize=(7, 7))

plt.pie(
    df_statistik["Jumlah Foto"],
    labels=df_statistik["Kelas"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Persentase Dataset Wajah")
plt.tight_layout()

plt.savefig(
    OUTPUT / "persentase_dataset.png"
)

plt.show()

# ==========================================
# 11. SELESAI
# ==========================================

print("\n" + "=" * 55)
print(" ANALISIS DATASET SELESAI")
print("=" * 55)

print("Laporan tersimpan di:", OUTPUT)
