
import re
import time
import uuid
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
from datetime import datetime

# =========================
# 1. MEMUAT MODEL
# =========================

BASE_DIR = Path(__file__).resolve().parent / "models" / "version_2"

model = joblib.load(BASE_DIR / "linear_svm_model_v2.joblib")
vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer_v2.joblib")

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "riwayat_prediksi_bersih.csv"

# =========================
# 2. KAMUS PREPROCESSING
# =========================

NEGASI = {
    'tidak', 'bukan', 'belum',
    'jangan', 'tanpa', 'kurang',
    'nggak', 'gak'
}

SLANG = {
    'gk': 'tidak', 'gak': 'tidak', 'ga': 'tidak',
    'nggak': 'tidak', 'ngga': 'tidak', 'tdk': 'tidak',
    'tak': 'tidak', 'bgt': 'banget', 'yg': 'yang',
    'dgn': 'dengan', 'dr': 'dari', 'utk': 'untuk',
    'krn': 'karena', 'karna': 'karena', 'tp': 'tetapi',
    'tpi': 'tetapi', 'tapi': 'tetapi', 'aja': 'saja',
    'sm': 'sama', 'sy': 'saya', 'gw': 'saya',
    'udah': 'sudah', 'udh': 'sudah', 'blm': 'belum',
    'kalo': 'kalau', 'emg': 'memang', 'pd': 'pada',
    'org': 'orang', 'mantap': 'bagus',
    'recommended': 'rekomendasi',
    'recomended': 'rekomendasi',
    'rekomen': 'rekomendasi'
}

STOPWORD = {
    'yang', 'dan', 'di', 'ke', 'dari', 'ini', 'itu',
    'ada', 'adalah', 'dengan', 'untuk', 'pada', 'dalam',
    'karena', 'oleh', 'sebagai', 'juga', 'saya',
    'kami', 'kita', 'dia', 'mereka', 'nya',
    'akan', 'sudah', 'telah', 'sedang', 'bisa', 'dapat',
    'jadi', 'agar', 'supaya', 'atau', 'serta', 'pun',
    'hingga', 'para', 'tersebut', 'saja',
    'tetapi', 'namun', 'lagi', 'ya', 'sampai',
    'sih', 'deh', 'kok', 'nih', 'si', 'kan',
    'maupun', 'dong', 'antara', 'pula',
    'sebuah', 'mah', 'suatu', 'lah', 'sang'
}

STOPWORD -= NEGASI

RE_EMAIL = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
RE_URL = re.compile(r'(?:https?://|www\.)\S+')
RE_TELP = re.compile(r'(?<!\d)(?:\+62|62|0)8\d{7,11}(?!\d)')
RE_NOMOR = re.compile(r'(?<![\w.])[a-z]{0,12}\d{9,}(?!\d)')
RE_USER = re.compile(r'(?<!\w)@\w+')
RE_KLAUSA = re.compile(r'[.,;:!?]+')
RE_NONHURUF = re.compile(r'[^a-z_<>| ]+')
RE_ULANG = re.compile(r'(.)\1{2,}')

TOKEN_KHUSUS = {
    '<email>', '<url>', '<telp>', '<nomor>', '<user>'
}

# =========================
# 3. PREPROCESSING
# =========================

def preprocess(text):
    if pd.isna(text):
        text = ''

    t = str(text).lower()

    t = RE_EMAIL.sub(' <email> ', t)
    t = RE_URL.sub(' <url> ', t)
    t = RE_TELP.sub(' <telp> ', t)
    t = RE_NOMOR.sub(' <nomor> ', t)
    t = RE_USER.sub(' <user> ', t)

    t = RE_KLAUSA.sub(' | ', t)
    t = RE_NONHURUF.sub(' ', t)
    t = RE_ULANG.sub(r'\1', t)

    toks = [SLANG.get(w, w) for w in t.split()]

    toks = [
        w for w in toks
        if (w not in STOPWORD and len(w) > 1)
        or w in NEGASI
        or w == '|'
        or w in TOKEN_KHUSUS
    ]

    out = []
    i = 0

    while i < len(toks):
        if (
            toks[i] in NEGASI
            and i + 1 < len(toks)
            and toks[i + 1] not in NEGASI
            and toks[i + 1] != '|'
        ):
            out.append(toks[i] + '_' + toks[i + 1])
            i += 2
        else:
            out.append(toks[i])
            i += 1

    return ' '.join(w for w in out if w != '|')

# =========================
# 4. ANONIMISASI
# =========================

def anonim(text):
    t = str(text).lower()

    t = RE_EMAIL.sub('<email>', t)
    t = RE_URL.sub('<url>', t)
    t = RE_TELP.sub('<telp>', t)
    t = RE_NOMOR.sub('<nomor>', t)
    t = RE_USER.sub('<user>', t)

    return t

# =========================
# 5. PENYIMPANAN LOG
# =========================

KOLOM_LOG = [
    "id_interaksi",
    "waktu",
    "teks_anonim",
    "teks_bersih",
    "prediksi",
    "waktu_respons_detik",
    "umpan_balik",
    "sentimen_koreksi"
]

def simpan_log(data):
    df_baru = pd.DataFrame([data], columns=KOLOM_LOG)

    if LOG_FILE.exists():
        df_baru.to_csv(
            LOG_FILE,
            mode='a',
            header=False,
            index=False,
            encoding='utf-8-sig'
        )
    else:
        df_baru.to_csv(
            LOG_FILE,
            index=False,
            encoding='utf-8-sig'
        )


def simpan_umpan_balik(id_interaksi, status, koreksi):
    if not LOG_FILE.exists():
        return False

    try:
        df_log = pd.read_csv(
            LOG_FILE,
            encoding="utf-8-sig",
            dtype={
                "id_interaksi": "string",
                "umpan_balik": "string",
                "sentimen_koreksi": "string"
            },
            keep_default_na=False
        )

        # Menangani file CSV tanpa header
        if "id_interaksi" not in df_log.columns:
            df_log = pd.read_csv(
                LOG_FILE,
                header=None,
                names=KOLOM_LOG,
                encoding="utf-8-sig",
                dtype={
                    "id_interaksi": "string",
                    "umpan_balik": "string",
                    "sentimen_koreksi": "string"
                },
                keep_default_na=False
            )

        # Pastikan kolom umpan balik tersedia
        for kolom in KOLOM_LOG:
            if kolom not in df_log.columns:
                df_log[kolom] = ""

        df_log["umpan_balik"] = df_log["umpan_balik"].astype("string")
        df_log["sentimen_koreksi"] = df_log[
            "sentimen_koreksi"
        ].astype("string")

        cocok = (
            df_log["id_interaksi"].astype(str)
            == str(id_interaksi)
        )

        if not cocok.any():
            return False

        df_log.loc[cocok, "umpan_balik"] = str(status)
        df_log.loc[cocok, "sentimen_koreksi"] = str(koreksi)

        df_log.to_csv(
            LOG_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        return True

    except Exception as e:
        st.error(f"Gagal menyimpan umpan balik: {e}")
        return False


# =========================
# 6. TAMPILAN APLIKASI
# =========================

st.set_page_config(
    page_title="Analisis Sentimen Bahasa Indonesia",
    page_icon="📊",
    layout="centered"
)

st.title("Analisis Sentimen Bahasa Indonesia")

st.write(
    "Aplikasi klasifikasi sentimen menggunakan TF-IDF dan Linear SVM."
)

teks = st.text_area(
    "Masukkan teks ulasan:",
    placeholder="Contoh: Pelayanan sangat bagus dan makanannya enak."
)

label_sentimen = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

# =========================
# 7. PREDIKSI SENTIMEN
# =========================

if st.button("Analisis Sentimen", type="primary"):

    if not teks.strip():
        st.warning("Silakan masukkan teks terlebih dahulu.")

    else:
        waktu_mulai = time.perf_counter()

        teks_bersih = preprocess(teks)

        if not teks_bersih.strip():
            st.warning(
                "Teks tidak memiliki kata yang dapat dianalisis. "
                "Silakan masukkan teks ulasan lain."
            )
        else:
            fitur = vectorizer.transform([teks_bersih])
            prediksi = int(model.predict(fitur)[0])

            waktu_respons = time.perf_counter() - waktu_mulai

            hasil = {
                "id_interaksi": str(uuid.uuid4()),
                "waktu": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "teks_anonim": anonim(teks),
                "teks_bersih": teks_bersih,
                "prediksi": label_sentimen[prediksi],
                "waktu_respons_detik": round(
                    waktu_respons, 6
                ),
                "umpan_balik": "Belum diberikan",
                "sentimen_koreksi": ""
            }

            simpan_log(hasil)
            st.session_state["hasil_terakhir"] = hasil


# =========================
# 8. HASIL PREDIKSI
# =========================

if "hasil_terakhir" in st.session_state:

    hasil = st.session_state["hasil_terakhir"]

    st.divider()
    st.subheader("Hasil Analisis")

    st.write("**Teks setelah preprocessing:**")
    st.write(
        hasil["teks_bersih"]
        if hasil["teks_bersih"]
        else "(Kosong)"
    )

    st.write("**Prediksi Sentimen:**")
    st.success(hasil["prediksi"])

    st.write(
        f"**Waktu respons:** "
        f"{hasil['waktu_respons_detik']} detik"
    )


# =========================
# 9. UMPAN BALIK PENGGUNA
# =========================

hasil = st.session_state.get("hasil_terakhir")

if hasil is not None:

    st.divider()
    st.subheader("Umpan Balik Pengguna")

    st.write("Apakah hasil prediksi sudah sesuai?")

    sudah_dikirim = (
        st.session_state.get("umpan_balik_terkirim")
        == hasil["id_interaksi"]
    )

    if not sudah_dikirim:

        with st.form("form_umpan_balik"):

            status = st.radio(
                "Pilih jawaban:",
                ["Benar", "Salah"],
                horizontal=True
            )

            pilihan_sentimen = [
                "Negatif",
                "Netral",
                "Positif"
            ]

            koreksi = st.selectbox(
                "Jika salah, pilih sentimen yang benar:",
                pilihan_sentimen,
                index=pilihan_sentimen.index(
                    hasil["prediksi"]
                ),
                disabled=(status == "Benar")
            )

            kirim = st.form_submit_button(
                "Kirim Umpan Balik"
            )

            if kirim:

                sentimen_koreksi = (
                    hasil["prediksi"]
                    if status == "Benar"
                    else koreksi
                )

                berhasil = simpan_umpan_balik(
                    hasil["id_interaksi"],
                    status,
                    sentimen_koreksi
                )

                if berhasil:
                    st.session_state[
                        "umpan_balik_terkirim"
                    ] = hasil["id_interaksi"]

                    st.success(
                        "Umpan balik berhasil disimpan."
                    )

                    st.rerun()

                else:
                    st.error(
                        "Umpan balik gagal disimpan."
                    )

    else:
        st.success(
            "Umpan balik untuk prediksi ini sudah dikirim."
        )
