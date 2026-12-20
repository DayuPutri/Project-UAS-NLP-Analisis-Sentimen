
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =====================================
# 1. PENGATURAN
# =====================================

DATA_FILE = Path("data/processed/smsa_bersih_split.csv")
LOG_FILE = Path("logs/riwayat_prediksi_bersih.csv")

MODEL_LAMA = Path("models/linear_svm_model.joblib")
VECTORIZER_LAMA = Path("models/tfidf_vectorizer.joblib")

OUTPUT_DIR = Path("models/version_2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL2ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

SEED = 42


# =====================================
# 2. MEMUAT DATA DAN MODEL LAMA
# =====================================

print("Memuat dataset dan model lama...")

df = pd.read_csv(DATA_FILE)
model_lama = joblib.load(MODEL_LAMA)
vectorizer_lama = joblib.load(VECTORIZER_LAMA)

df["label"] = df["label"].astype(str).str.lower().str.strip()
df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)

train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

X_train = train["teks_bersih"].tolist()
y_train = train["label"].map(LABEL2ID)

X_test = test["teks_bersih"].tolist()
y_test = test["label"].map(LABEL2ID)

if y_train.isna().any() or y_test.isna().any():
    raise ValueError("Ada label dataset yang tidak dikenali.")

y_train = y_train.astype(int)
y_test = y_test.astype(int)



# =====================================
# 3. MEMBACA UMPAN BALIK PENGGUNA
# =====================================

print("Memeriksa umpan balik pengguna...")

log = pd.read_csv(LOG_FILE)

# Menyamakan label bahasa Indonesia dan Inggris
konversi_label = {
    "negatif": "negative",
    "netral": "neutral",
    "positif": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive"
}

log["prediksi"] = (
    log["prediksi"].astype(str).str.lower().str.strip()
    .map(konversi_label)
)

log["sentimen_koreksi"] = (
    log["sentimen_koreksi"].fillna("")
    .astype(str).str.lower().str.strip()
    .map(konversi_label)
)

log["teks_bersih"] = (
    log["teks_bersih"].fillna("").astype(str)
)

log["umpan_balik"] = (
    log["umpan_balik"].astype(str).str.lower().str.strip()
)

feedback = log[
    (log["umpan_balik"] == "salah")
    & (log["sentimen_koreksi"] != log["prediksi"])
    & (log["sentimen_koreksi"].isin(LABEL2ID))
    & (log["teks_bersih"].str.strip() != "")
].copy()

feedback = feedback.drop_duplicates(
    subset=["teks_bersih", "sentimen_koreksi"]
)

print("Jumlah koreksi valid:", len(feedback))


# =====================================
# 4. MENAMBAHKAN DATA KOREKSI KE TRAIN
# =====================================

if len(feedback) > 0:
    feedback = feedback[
        ~feedback["teks_bersih"].isin(X_train)
    ].copy()

    X_feedback = feedback["teks_bersih"].tolist()
    y_feedback = feedback["sentimen_koreksi"].map(LABEL2ID).astype(int).tolist()

    X_train_baru = X_train + X_feedback
    y_train_baru = y_train.tolist() + y_feedback

else:
    X_train_baru = X_train
    y_train_baru = y_train.tolist()

print("Data train awal:", len(X_train))
print("Data koreksi yang ditambahkan:", len(X_train_baru) - len(X_train))
print("Total data train baru:", len(X_train_baru))


# =====================================
# 5. EVALUASI MODEL LAMA
# =====================================

print("\nMengevaluasi model lama...")

X_test_lama = vectorizer_lama.transform(X_test)
prediksi_lama = model_lama.predict(X_test_lama)

f1_lama = f1_score(
    y_test, prediksi_lama, average="macro"
)

akurasi_lama = accuracy_score(y_test, prediksi_lama)


# =====================================
# 6. MELATIH MODEL VERSI 2
# =====================================

print("\nMelatih model versi 2...")

vectorizer_baru = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    token_pattern=r"(?u)[<>\w]+"
)

X_train_tfidf = vectorizer_baru.fit_transform(X_train_baru)

model_baru = LinearSVC(
    C=1.0,
    class_weight="balanced",
    dual="auto",
    max_iter=2000,
    random_state=SEED
)

model_baru.fit(X_train_tfidf, y_train_baru)


# =====================================
# 7. EVALUASI MODEL BARU
# =====================================

print("\nMengevaluasi model versi 2...")

X_test_baru = vectorizer_baru.transform(X_test)
prediksi_baru = model_baru.predict(X_test_baru)

akurasi_baru = accuracy_score(y_test, prediksi_baru)
presisi_baru = precision_score(
    y_test, prediksi_baru, average="macro", zero_division=0
)
recall_baru = recall_score(
    y_test, prediksi_baru, average="macro", zero_division=0
)
f1_baru = f1_score(
    y_test, prediksi_baru, average="macro", zero_division=0
)


# =====================================
# 8. MENAMPILKAN PERBANDINGAN
# =====================================

print("\n========== PERBANDINGAN MODEL ==========")

print(f"Accuracy model lama : {akurasi_lama:.4f}")
print(f"Macro F1 model lama : {f1_lama:.4f}")

print("----------------------------------------")

print(f"Accuracy model baru : {akurasi_baru:.4f}")
print(f"Macro Precision     : {presisi_baru:.4f}")
print(f"Macro Recall        : {recall_baru:.4f}")
print(f"Macro F1 model baru : {f1_baru:.4f}")

print("----------------------------------------")
print(f"Perubahan Macro F1  : {f1_baru - f1_lama:+.4f}")


# =====================================
# 9. MENYIMPAN MODEL VERSI 2
# =====================================

joblib.dump(
    model_baru,
    OUTPUT_DIR / "linear_svm_model_v2.joblib"
)

joblib.dump(
    vectorizer_baru,
    OUTPUT_DIR / "tfidf_vectorizer_v2.joblib"
)

hasil = {
    "versi": "2",
    "jumlah_data_train_awal": len(X_train),
    "jumlah_feedback_ditambahkan": len(X_train_baru) - len(X_train),
    "jumlah_data_test": len(X_test),
    "accuracy_lama": float(akurasi_lama),
    "macro_f1_lama": float(f1_lama),
    "accuracy_baru": float(akurasi_baru),
    "macro_precision_baru": float(presisi_baru),
    "macro_recall_baru": float(recall_baru),
    "macro_f1_baru": float(f1_baru)
}

with open(
    OUTPUT_DIR / "hasil_perbandingan.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(hasil, file, indent=4, ensure_ascii=False)

print("\nModel versi 2 berhasil disimpan.")
print("Lokasi:", OUTPUT_DIR)
