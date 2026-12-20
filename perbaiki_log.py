
import pandas as pd
from pathlib import Path

# Lokasi file log
LOG_FILE = Path("logs/riwayat_prediksi.csv")
OUTPUT_FILE = Path("logs/riwayat_prediksi_bersih.csv")

# Nama kolom yang seharusnya
kolom = [
    "id_interaksi",
    "waktu",
    "teks_anonim",
    "teks_bersih",
    "prediksi",
    "waktu_respons_detik",
    "umpan_balik",
    "sentimen_koreksi"
]

# Baca CSV tanpa menganggap baris pertama sebagai header
df = pd.read_csv(LOG_FILE, header=None, encoding="utf-8-sig")

# Ambil hanya baris yang memiliki 8 kolom
df = df.iloc[:, :8]
df.columns = kolom

# Hapus baris header yang tersisip di tengah data
df = df[df["id_interaksi"] != "id_interaksi"]

# Hapus baris kosong
df = df.dropna(subset=["id_interaksi"])

# Hapus spasi pada ID
df["id_interaksi"] = df["id_interaksi"].astype(str).str.strip()

# Hapus duplikasi ID, pertahankan data terakhir
df = df.drop_duplicates(subset=["id_interaksi"], keep="last")

# Simpan hasil
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("Pembersihan selesai.")
print("Jumlah data:", len(df))
print("File hasil:", OUTPUT_FILE)
print(df[["prediksi", "umpan_balik", "sentimen_koreksi"]].tail(10))
