# Project UAS NLP – Analisis Sentimen SmSA

Klasifikasi sentimen tiga kelas (Negatif, Netral, Positif) untuk teks berbahasa Indonesia dengan **TF-IDF + Linear SVM**, dari pelatihan (offline) sampai aplikasi web Streamlit (online) dengan log anonim dan umpan balik pengguna.

- **Nama:** Ida Ayu Made Dewi Putri · **NIM:** 2313231048 · **Kelas:** IF23B/A
- **Mata kuliah:** Natural Language Processing · Informatika, UHN I Gusti Bagus Sugriwa Denpasar
- **Model yang dipakai saat demo:** **versi 2** (`models/version_2/`), dicatat dengan tag Git **`v2`**

---

## 1. Fungsi tiap berkas

| Berkas / folder | Fungsi |
|---|---|
| `Project_UTS_NLP.ipynb` | Notebook UTS: unduh SmSA, cek data, preprocessing 9 langkah, split 80/10/10 (seed 42), TF-IDF. Hasilnya disimpan di `data/`. |
| `UAS_01_offline.ipynb` | Pipeline offline UAS: melatih Logistic Regression dan Linear SVM, memilih model dengan macro-F1 validation, menguji sekali di test, menyimpan model dan laporan. |
| `latih_model_perbaikan.py` | Siklus umpan balik: mengambil koreksi valid dari log, melatih ulang (train + koreksi), menyimpan **versi 2** dan `hasil_perbandingan.json`. |
| `app.py` | Aplikasi Streamlit (pipeline online): memuat model versi 2, validasi input, preprocessing, prediksi, log anonim, umpan balik. |
| `cek_aplikasi.py` | Pengecekan otomatis: menjalankan `app.py` tanpa browser dan menguji berkas wajib, validasi input, prediksi demo, log anonim, dan umpan balik. |
| `perbaiki_log.py` | Skrip sekali pakai untuk merapikan kolom log menjadi `logs/riwayat_prediksi_bersih.csv`. |
| `requirements.txt` | Daftar pustaka beserta versinya. |
| `data/raw/` | SmSA asli dari IndoNLU (`smsa_train/valid/test.tsv`). |
| `data/processed/smsa_bersih_split.csv` | Teks setelah preprocessing beserta label dan nama split. |
| `data/features/` | Matriks TF-IDF, label, indeks split, dan konfigurasi dari notebook UTS. |
| `models/linear_svm_model.joblib`, `models/tfidf_vectorizer.joblib` | Model dan vectorizer **versi 1**. |
| `models/version_2/` | Model dan vectorizer **versi 2** serta `hasil_perbandingan.json` (versi 1 vs versi 2). |
| `models/label_map.json` | Arti keluaran model: 0 = Negatif, 1 = Netral, 2 = Positif. |
| `models/config.json` | Parameter model, seed, berkas yang dipakai, dan skor tiap versi. |
| `reports/` | Bukti evaluasi: perbandingan validation, classification report test, confusion matrix (CSV dan PNG), daftar kesalahan test. |
| `hasil_analisis_kesalahan.csv` | Lima kasus kesalahan test yang dianalisis di laporan (penyebab dan usulan perbaikan). |
| `logs/riwayat_prediksi_bersih.csv` | Log anonim: waktu, teks yang disamarkan, prediksi, waktu respons, umpan balik, koreksi. |

## 2. Memasang dependensi

```bash
git clone https://github.com/DayuPutri/Project-UAS-NLP-Analisis-Sentimen.git
cd Project-UAS-NLP-Analisis-Sentimen
pip install -r requirements.txt
```

Diuji dengan Python 3.13, scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.4.

## 3. Memuat model (tanpa melatih ulang)

Semua berkas model sudah ada di folder `models/`, jadi tidak perlu mengunduh apa pun atau melatih ulang.

```python
import joblib
model = joblib.load("models/version_2/linear_svm_model_v2.joblib")
vectorizer = joblib.load("models/version_2/tfidf_vectorizer_v2.joblib")

# teks harus melewati fungsi preprocess() yang sama seperti di app.py
X = vectorizer.transform(["toko buku buka setiap hari mulai pukul delapan pagi"])
print(model.predict(X))   # [1] -> Netral (lihat models/label_map.json)
```

Gunakan `transform()`, bukan `fit()`, pada input baru.

## 4. Menjalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi terbuka di browser (biasanya `http://localhost:8501`).

## 5. Contoh input dan output (model versi 2)

| Input | Output |
|---|---|
| makanan tidak enak, pelayanan sangat buruk, dan saya kecewa dengan restoran ini. | Negatif ✓ |
| toko buku ini buka setiap hari mulai pukul delapan pagi. | Netral ✓ |
| makanannya enak, tetapi pelayanannya lambat dan harganya mahal. | Positif ✗ (kasus sulit; seharusnya Negatif) |
| *(kosong)* | Ditolak: "Silakan masukkan teks terlebih dahulu." |
| a | Ditolak: "Teks harus mengandung minimal dua huruf." |
| yang dan di ke | Ditolak: tidak ada kata yang tersisa setelah preprocessing |

Kasus sulit gagal karena kata *tetapi* terhapus sebagai stopword. Kesalahan ini dicatat apa adanya sebagai keterbatasan model.

## 6. Hasil evaluasi

Pemilihan model pada **validation** (1.267 data), lalu uji sekali pada **test** (1.268 data):

| Model (validation) | Accuracy | Macro-F1 | F1 Netral |
|---|---:|---:|---:|
| Logistic Regression | 88,87% | 85,65% | 78,26% |
| **Linear SVM (terpilih)** | **89,98%** | **86,87%** | **80,15%** |

| Metrik | Versi 1 | Versi 2 |
|---|---:|---:|
| Macro-F1 validation | 86,87% | 86,87% |
| Accuracy test | 88,49% | 88,56% |
| Macro precision test | 84,70% | 84,91% |
| Macro recall test | 84,16% | 84,21% |
| Macro-F1 test | 84,42% | 84,54% |

Sumber angka: `reports/hasil_perbandingan_validasi.csv`, `reports/classification_report_test.csv`, `models/version_2/hasil_perbandingan.json`.

## 7. Siklus umpan balik (versi 1 → versi 2)

1. Versi 1 menebak "restoran ini berada di pusat kota dan menyediakan berbagai menu makanan." sebagai **Positif**. Pengguna memilih *Salah* dan mengoreksi menjadi **Netral**.
2. Saat versi 2 dibuat (20-12-2026 06:37), log baru berisi dua koreksi: satu sama dengan prediksinya, sehingga hanya kalimat ini yang dipakai. Empat umpan balik lain (dua *Benar*, dua *Salah*) masuk setelah versi 2 dibuat dan belum dipakai; salah satunya labelnya meragukan (kalimat positif dikoreksi Negatif). Batas waktu ini ditulis di `latih_model_perbaikan.py` (`BATAS_WAKTU`), jadi menjalankan ulang skrip menghasilkan versi 2 yang sama persis.
3. `latih_model_perbaikan.py` dijalankan **manual (bukan otomatis)**: train 10.137 data + 1 koreksi, dengan pengaturan sama seperti versi 1.
4. `app.py` memuat `models/version_2/`, dan kalimat tadi kini diprediksi **Netral**.

> **Catatan evaluasi:** versi 1 dan versi 2 dibandingkan pada data test yang sama, sehingga kenaikan macro-F1 test (84,42% → 84,54%) bukan evaluasi independen. Versi 2 dipakai karena memperbaiki kalimat yang dikoreksi, bukan karena skor test; macro-F1 validation tidak berubah (86,87%).

> Skrip `latih_model_perbaikan.py` menimpa isi `models/version_2/`. Karena ada `BATAS_WAKTU`, hasilnya tetap sama bila dijalankan ulang.

## 8. Log anonim

`logs/riwayat_prediksi_bersih.csv` disertakan sebagai bukti. Nomor telepon, email, dan nomor panjang diganti `<telp>`, `<email>`, dan `<nomor>` sebelum disimpan. Log tidak memuat nama atau identitas pengguna. Dari 25 percobaan, waktu respons rata-rata 0,0015 detik.

## 9. Versi model

| Tag | Isi |
|---|---|
| `v1` | Model Linear SVM hasil `UAS_01_offline.ipynb` (`models/linear_svm_model.joblib`) |
| `v2` | Model setelah satu siklus umpan balik (`models/version_2/`); **dipakai saat demo** |

## 10. Uji dari folder baru

Repositori sudah diuji dengan clone ke folder kosong, `pip install -r requirements.txt`, lalu `streamlit run app.py`. Prediksi berjalan tanpa pelatihan ulang.

Pengecekan otomatis (24 pemeriksaan, log asli dikembalikan setelahnya):

```bash
python cek_aplikasi.py
```

## 11. Sumber dan lisensi

- **Dataset:** SmSA dari benchmark IndoNLU (Purwarianti & Crisdayanti, 2019; Wilie et al., 2020), https://github.com/IndoNLP/indonlu, dipakai untuk keperluan akademik sesuai lisensi repositori IndoNLU.
- **Model:** dilatih sendiri dengan scikit-learn (Pedregosa et al., 2011), tanpa model pretrained. Model dan kode dalam repositori ini dibuat untuk tugas akademik.
- **Bantuan AI:** Claude (Anthropic) dan ChatGPT (OpenAI) membantu memeriksa kode, mencari penyebab error, dan menyusun draf laporan. Semua angka diverifikasi dari keluaran program.
