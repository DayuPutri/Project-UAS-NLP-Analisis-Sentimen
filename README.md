# Project UAS NLP: Analisis Sentimen SmSA

## Deskripsi
Proyek analisis sentimen bahasa Indonesia menggunakan dataset SmSA.
Model terbaik adalah Linear SVM dengan aplikasi berbasis Streamlit.

## Dataset
- Total data: 12.672
- Training: 10.137
- Validation: 1.267
- Testing: 1.268
- Label: Negatif, Netral, Positif

## Metode
- Preprocessing teks bahasa Indonesia
- Normalisasi kata tidak baku
- Penanganan stopword dan negasi
- Ekstraksi fitur TF-IDF
- Logistic Regression dan Linear SVM

## Hasil Evaluasi Linear SVM
- Accuracy: 88,49%
- Macro Precision: 84,70%
- Macro Recall: 84,16%
- Macro F1-Score: 84,42%

## Fitur Aplikasi
- Analisis sentimen teks
- Validasi input kosong
- Tampilan waktu respons
- Pencatatan riwayat prediksi
- Umpan balik dan koreksi pengguna

Umpan balik digunakan untuk evaluasi selanjutnya, bukan pelatihan ulang otomatis.

## Cara Menjalankan
1. Instal dependensi dengan: pip install -r requirements.txt
2. Jalankan aplikasi dengan: streamlit run app.py

Model dan TF-IDF vectorizer tersedia di folder models.

## Evaluasi Kesalahan
Lima contoh kesalahan prediksi tersedia pada hasil_analisis_kesalahan.csv.