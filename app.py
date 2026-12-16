import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json
import pandas as pd
import os

st.set_page_config(page_title="Deteksi Buah Segar/Busuk", page_icon="🍎")

HISTORY_FILE = 'history.csv'

# Mapping nama kelas ke bahasa Indonesia yang rapi
NAMA_RAPI = {
    'freshapples': '🍎 Apel Segar',
    'rottenapples': '🍎 Apel Busuk',
    'freshbanana': '🍌 Pisang Segar',
    'rottenbanana': '🍌 Pisang Busuk',
    'freshoranges': '🍊 Jeruk Segar',
    'rottenoranges': '🍊 Jeruk Busuk',
}

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('model_buah.h5')
    with open('class_labels.json') as f:
        labels = json.load(f)
    class_names = {v: k for k, v in labels.items()}
    return model, class_names

def save_history(data):
    df_new = pd.DataFrame([data])
    if os.path.exists(HISTORY_FILE):
        df_old = pd.read_csv(HISTORY_FILE)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(HISTORY_FILE, index=False)

def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=['file', 'prediksi', 'confidence', 'waktu'])

model, class_names = load_model()

st.title("🍎 Deteksi Buah Segar vs Busuk")
st.write("Upload gambar buah (apel, pisang, jeruk) untuk dideteksi")

uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Gambar yang diupload", use_column_width=True)

    img = image.resize((128, 128))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    with st.spinner("Menganalisis..."):
        preds = model.predict(arr)[0]

    idx = np.argmax(preds)
    raw_label = class_names[idx]
    label = NAMA_RAPI.get(raw_label, raw_label)
    conf = preds[idx] * 100

    if 'fresh' in raw_label.lower():
        st.success(f"✅ **{label}** — Confidence: {conf:.2f}%")
    else:
        st.error(f"❌ **{label}** — Confidence: {conf:.2f}%")

    # Simpan ke riwayat CSV
    save_history({
        'file': uploaded_file.name,
        'prediksi': label,
        'confidence': round(conf, 2),
        'waktu': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    })

    st.subheader("Detail Probabilitas")
    for i, p in enumerate(preds):
        nama = NAMA_RAPI.get(class_names[i], class_names[i])
        st.progress(float(p), text=f"{nama}: {p*100:.2f}%")

# ==== STATISTIK ====
st.divider()
st.subheader("📊 Statistik Prediksi")

df = load_history()

if df.empty:
    st.info("Belum ada riwayat prediksi. Upload gambar dulu!")
else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Prediksi", len(df))
    col2.metric("Rata-rata Confidence", f"{df['confidence'].mean():.1f}%")
    col3.metric("Kelas Terbanyak", df['prediksi'].value_counts().idxmax())

    # Grafik distribusi kelas
    st.write("**Distribusi Kelas:**")
    st.bar_chart(df['prediksi'].value_counts())

    # Tabel riwayat (10 terakhir)
    st.write("**Riwayat 10 Prediksi Terakhir:**")
    st.dataframe(df.tail(10).iloc[::-1], use_container_width=True)

    # Tombol reset riwayat
    if st.button("🗑️ Hapus Riwayat"):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.rerun()
