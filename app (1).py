import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json

st.set_page_config(page_title="Deteksi Buah Segar/Busuk", page_icon="🍎")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('model_buah.h5')
    with open('class_labels.json') as f:
        labels = json.load(f)
    class_names = {v: k for k, v in labels.items()}
    return model, class_names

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
    label = class_names[idx]
    conf = preds[idx] * 100

    if 'fresh' in label.lower():
        st.success(f"✅ **{label.replace('fresh', 'Fresh ').title()}** — Confidence: {conf:.2f}%")
    else:
        st.error(f"❌ **{label.replace('rotten', 'Rotten ').title()}** — Confidence: {conf:.2f}%")

    st.subheader("Detail Probabilitas")
    for i, p in enumerate(preds):
        st.progress(float(p), text=f"{class_names[i].title()}: {p*100:.2f}%")
