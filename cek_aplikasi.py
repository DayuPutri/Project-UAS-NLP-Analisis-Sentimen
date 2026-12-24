# ============================================================
# CEK OTOMATIS APLIKASI (app.py)
# Jalankan dari folder proyek:  python cek_aplikasi.py
# Skrip ini menjalankan app.py tanpa browser, mengisi input seperti
# pengguna, lalu memeriksa hasilnya. Log asli dikembalikan seperti
# semula setelah pengecekan selesai.
# ============================================================

import shutil
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "riwayat_prediksi_bersih.csv"
BACKUP = ROOT / "logs" / "_backup_sebelum_cek.csv"

hasil_cek = []


def catat(nama, lulus, keterangan=""):
    hasil_cek.append(lulus)
    tanda = "LULUS" if lulus else "GAGAL"
    print(f"[{tanda}] {nama}" + (f"  ->  {keterangan}" if keterangan else ""))


# 1. Berkas wajib
print("\n=== 1. Berkas wajib ===")
wajib = [
    "app.py", "requirements.txt", "README.md",
    "models/version_2/linear_svm_model_v2.joblib",
    "models/version_2/tfidf_vectorizer_v2.joblib",
    "models/version_2/hasil_perbandingan.json",
    "models/linear_svm_model.joblib", "models/tfidf_vectorizer.joblib",
    "models/label_map.json", "models/config.json",
    "reports/classification_report_test.csv", "reports/confusion_matrix_test.png",
    "hasil_analisis_kesalahan.csv", "logs/riwayat_prediksi_bersih.csv",
]
for f in wajib:
    catat(f, (ROOT / f).exists())

# Simpan log asli supaya pengecekan tidak mengotori log
ada_log = LOG.exists()
if ada_log:
    shutil.copy(LOG, BACKUP)


def jalankan(teks):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.text_area[0].input(teks)
    at.button[0].click()
    at.run()
    return at


try:
    # 2. Aplikasi terbuka tanpa error
    print("\n=== 2. Aplikasi terbuka ===")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    catat("app.py berjalan tanpa error", not at.exception,
          str(at.exception[0].value) if at.exception else "")

    # 3. Validasi input
    print("\n=== 3. Validasi input ===")
    for teks, kata_kunci, nama in [
        ("", "Silakan", "input kosong ditolak"),
        ("a", "dua huruf", "input satu huruf ditolak"),
        ("yang dan di ke", "preprocessing", "input habis setelah preprocessing ditolak"),
    ]:
        at = jalankan(teks)
        pesan = " ".join(w.value for w in at.warning)
        catat(nama, kata_kunci in pesan, pesan)

    # 4. Prediksi tiga input demo
    print("\n=== 4. Prediksi input demo ===")
    for teks, harapan, nama in [
        ("makanan tidak enak, pelayanan sangat buruk, dan saya kecewa dengan restoran ini.", "Negatif", "kalimat negatif"),
        ("toko buku ini buka setiap hari mulai pukul delapan pagi.", "Netral", "kalimat netral"),
        ("makanannya enak, tetapi pelayanannya lambat dan harganya mahal.", "Positif", "kasus sulit (memang salah: Positif)"),
    ]:
        at = jalankan(teks)
        keluaran = [s.value for s in at.success]
        catat(nama, harapan in keluaran and not at.exception, f"prediksi = {keluaran}")

    # 5. Log anonim dan umpan balik
    print("\n=== 5. Log anonim dan umpan balik ===")
    at = jalankan("hubungi 081234567890, pelayanan sangat buruk dan saya kecewa.")
    log = pd.read_csv(LOG, dtype=str, keep_default_na=False)
    baris = log.iloc[-1]
    catat("prediksi tercatat di log", "pelayanan" in baris["teks_anonim"])
    catat("nomor telepon disamarkan", "081234567890" not in baris["teks_anonim"], baris["teks_anonim"])

    at.radio[0].set_value("Salah")
    at.run()
    at.selectbox[0].set_value(at.selectbox[0].options[0])
    pilihan = at.selectbox[0].value
    next(b for b in at.button if b.label == "Kirim Umpan Balik").click()
    at.run()
    log = pd.read_csv(LOG, dtype=str, keep_default_na=False)
    baris = log.iloc[-1]
    catat("umpan balik 'Salah' + koreksi tersimpan",
          baris["umpan_balik"] == "Salah" and baris["sentimen_koreksi"] == pilihan,
          f"{baris['umpan_balik']} -> {baris['sentimen_koreksi']}")

finally:
    # Kembalikan log asli
    if ada_log:
        shutil.move(BACKUP, LOG)
    elif LOG.exists():
        LOG.unlink()

print("\n============================================")
print(f"HASIL: {sum(hasil_cek)} dari {len(hasil_cek)} pengecekan LULUS")
print("Aplikasi SIAP dipakai." if all(hasil_cek) else "Ada yang GAGAL, lihat baris [GAGAL] di atas.")
sys.exit(0 if all(hasil_cek) else 1)
