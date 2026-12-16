import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json
import pandas as pd
import os
import plotly.express as px

st.set_page_config(
    page_title="Deteksi Buah Segar/Busuk",
    page_icon="🍎",
    layout="wide"
)

HISTORY_FILE = 'history.csv'

NAMA_RAPI = {
    'freshapples': '🍎 Apel Segar',
    'rottenapples': '🍎 Apel Busuk',
    'freshbanana': '🍌 Pisang Segar',
    'rottenbanana': '🍌 Pisang Busuk',
    'freshoranges': '🍊 Jeruk Segar',
    'rottenoranges': '🍊 Jeruk Busuk',
}

TIPS_SEGAR = {
    'freshapples': "Simpan di kulkas (0-4°C), tahan 2-4 minggu.",
    'freshbanana': "Simpan di suhu ruang, jauh dari sinar matahari langsung.",
    'freshoranges': "Simpan di kulkas atau suhu ruang, tahan 1-2 minggu.",
}

TIPS_BUSUK = "⚠️ Buah ini sudah busuk. Jangan dikonsumsi. Segera buang atau kompos."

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

# ========== SIDEBAR ==========
with st.sidebar:
    st.header("ℹ️ Tentang Aplikasi")
    st.write("""
    Aplikasi ini mendeteksi apakah buah **apel, pisang, atau jeruk** 
    dalam kondisi **segar atau busuk** menggunakan CNN MobileNetV2.
    """)
    st.divider()
    st.header("📖 Cara Pakai")
    st.write("""
    1. Upload gambar buah
    2. Tunggu analisis
    3. Lihat hasil & tips penyimpanan
    """)
    st.divider()
    st.header("📊 Info Model")
    st.write("- Model: MobileNetV2 alpha=0.5")
    st.write("- Input: 128×128 px")
    st.write("- Kelas: 6")
    st.write("- Val Accuracy: 90%")

# ========== MAIN ==========
st.title("🍎 Deteksi Buah Segar vs Busuk")
st.write("Upload gambar buah (apel, pisang, jeruk) untuk dideteksi")

uploaded_files = st.file_uploader(
    "Pilih gambar...", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.divider()
        col1, col2 = st.columns([1, 1])
        
        with col1:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption=uploaded_file.name, use_column_width=True)
        
        with col2:
            img = image.resize((128, 128))
            arr = np.array(img) / 255.0
            arr = np.expand_dims(arr, axis=0)

            with st.spinner("Menganalisis..."):
                preds = model.predict(arr, verbose=0)[0]

            idx = np.argmax(preds)
            raw_label = class_names[idx]
            label = NAMA_RAPI.get(raw_label, raw_label)
            conf = preds[idx] * 100

            # Confidence threshold
            if conf < 50:
                st.warning(f"⚠️ Gambar kurang jelas (confidence {conf:.2f}%). Coba upload gambar yang lebih jelas.")

            # Hasil utama
            if 'fresh' in raw_label.lower():
                st.success(f"✅ **{label}** — Confidence: {conf:.2f}%")
                st.info(f"💡 **Tips:** {TIPS_SEGAR.get(raw_label, 'Simpan di tempat sejuk.')}")
            else:
                st.error(f"❌ **{label}** — Confidence: {conf:.2f}%")
                st.warning(f"💡 **Tips:** {TIPS_BUSUK}")

            # Pie chart
            fig = px.pie(
                values=preds,
                names=[NAMA_RAPI.get(class_names[i], class_names[i]) for i in range(len(preds))],
                title="Distribusi Probabilitas",
                hole=0.4
            )
            st.plotly_chart(fig, use_container_width=True)

        # Simpan riwayat
        save_history({
            'file': uploaded_file.name,
            'prediksi': label,
            'confidence': round(conf, 2),
            'waktu': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        })

# ========== STATISTIK ==========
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

    st.write("**Distribusi Kelas:**")
    st.bar_chart(df['prediksi'].value_counts())

    st.write("**Riwayat 10 Prediksi Terakhir:**")
    st.dataframe(df.tail(10).iloc[::-1], use_container_width=True)

    # Download CSV
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Riwayat (CSV)",
        data=csv,
        file_name='riwayat_prediksi.csv',
        mime='text/csv'
    )

    # Tombol reset
    if st.button("🗑️ Hapus Riwayat"):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.rerun()
