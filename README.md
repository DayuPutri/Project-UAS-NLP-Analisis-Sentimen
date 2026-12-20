# Project UAS NLP: Analisis Sentimen SmSA

## Deskripsi
Proyek ini mengembangkan aplikasi analisis sentimen bahasa Indonesia menggunakan dataset SmSA (Sentiment Analysis). Sistem menggunakan metode TF-IDF untuk ekstraksi fitur dan Linear SVM untuk klasifikasi sentimen. Aplikasi dibangun menggunakan Streamlit.

## Dataset
Dataset yang digunakan adalah SmSA dengan rincian:
- Total data: 12.672
- Data training: 10.137
- Data validation: 1.267
- Data testing: 1.268
- Label sentimen: Negatif, Netral, dan Positif.

## Metode
Tahapan pengembangan model meliputi:
1. Pemeriksaan dan analisis dataset.
2. Preprocessing teks bahasa Indonesia.
3. Normalisasi kata tidak baku.
4. Penanganan stopword dan kata negasi.
5. Pembagian data training, validation, dan testing.
6. Ekstraksi fitur menggunakan TF-IDF.
7. Pelatihan dan perbandingan Logistic Regression dan Linear SVM.
8. Evaluasi model menggunakan Accuracy, Precision, Recall, dan F1-Score.

## Hasil Evaluasi Model

Model Linear SVM dipilih berdasarkan hasil evaluasi data validation.

**Hasil evaluasi model awal pada data testing:**
- Accuracy: 88,49%
- Macro Precision: 84,70%
- Macro Recall: 84,16%
- Macro F1-Score: 84,42%

**Hasil setelah perbaikan model versi 2:**
- Accuracy: 88,56%
- Macro Precision: 84,91%
- Macro Recall: 84,21%
- Macro F1-Score: 84,54%

Perbaikan dilakukan dengan menambahkan satu data umpan balik yang telah dikoreksi ke data training. Hasil evaluasi menunjukkan peningkatan Macro F1-Score sebesar 0,12 poin persentase.

## Fitur Aplikasi
- Analisis sentimen teks bahasa Indonesia.
- Validasi input kosong.
- Tampilan hasil prediksi sentimen.
- Pengukuran waktu respons.
- Pencatatan riwayat prediksi secara anonim.
- Umpan balik dan koreksi hasil prediksi.

Umpan balik pengguna tidak langsung melatih ulang model. Data koreksi digunakan sebagai bahan evaluasi dan perbaikan model pada proses offline.

## Perbaikan Model
Model versi 2 disimpan pada folder `models/version_2/`, yang berisi:
- `linear_svm_model_v2.joblib`
- `tfidf_vectorizer_v2.joblib`
- `hasil_perbandingan.json`

Aplikasi menggunakan model dan TF-IDF vectorizer versi 2 untuk melakukan prediksi.

## Struktur Proyek
```text
Project-UAS-NLP-Analisis-Sentimen/
├── data/
│   ├── features/
│   └── processed/
├── models/
│   ├── linear_svm_model.joblib
│   ├── tfidf_vectorizer.joblib
│   └── version_2/
│       ├── linear_svm_model_v2.joblib
│       ├── tfidf_vectorizer_v2.joblib
│       ├── hasil_perbandingan.json
│       └── README.md
├── app.py
├── latih_model_perbaikan.py
├── perbaiki_log.py
├── hasil_analisis_kesalahan.csv
├── Project_UTS_NLP.ipynb
├── UAS_02_perbaikan.ipynb
├── requirements.txt
└── README.md
```

## Cara Menjalankan Aplikasi
1. Instal seluruh dependensi:
```bash
pip install -r requirements.txt
```

2. Jalankan aplikasi:
```bash
streamlit run app.py
```

3. Buka alamat lokal yang ditampilkan oleh Streamlit pada browser.

## Evaluasi Kesalahan
Lima contoh kesalahan prediksi model tersedia pada file `hasil_analisis_kesalahan.csv`. Analisis tersebut digunakan untuk mengidentifikasi keterbatasan model dalam mengklasifikasikan sentimen.

## Keterbatasan
- Model dapat mengalami kesulitan mengenali kalimat dengan sentimen campuran.
- Makna sarkasme dan konteks kalimat belum selalu dikenali dengan tepat.
- Model menggunakan dataset SmSA sehingga belum tentu mewakili seluruh variasi bahasa Indonesia.
- Anonimisasi log belum menjamin penghapusan seluruh informasi pribadi.

## Kesimpulan
Proyek ini menghasilkan aplikasi analisis sentimen bahasa Indonesia berbasis Streamlit dengan model Linear SVM dan ekstraksi fitur TF-IDF. Model versi 2 menunjukkan peningkatan hasil evaluasi setelah memanfaatkan data koreksi pengguna sebagai bahan perbaikan offline.
