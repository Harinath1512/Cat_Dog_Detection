from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐾", layout="centered")

MODEL_PATH = Path(__file__).parent / "cat_dog.pkl"
IMG_SIZE = (28, 28)  # same size used in the notebook

# --------------------------------------------------------------------------
# Colourful CSS
# --------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #ffecd2, #fcb69f, #ff9a9e, #a18cd1, #84fab0, #8fd3f4);
    background-size: 400% 400%;
    animation: gradientShift 16s ease infinite;
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
#MainMenu, footer, header { visibility: hidden; }

.hero {
    text-align: center; padding: 2rem 1rem; border-radius: 28px;
    background: linear-gradient(120deg, #7f00ff, #e100ff, #ff512f);
    box-shadow: 0 12px 30px rgba(127, 0, 255, 0.35); margin-bottom: 1.5rem;
}
.hero h1 { color: #fff; font-weight: 800; font-size: 2.6rem; margin: 0;
           text-shadow: 2px 3px 8px rgba(0,0,0,.25); }
.hero p  { color: #fff3ff; font-size: 1.05rem; margin: .4rem 0 0 0; }

.card {
    background: rgba(255,255,255,.9); border-radius: 24px; padding: 1.3rem 1.5rem;
    box-shadow: 0 8px 24px rgba(0,0,0,.12); margin-bottom: 1.2rem;
}
.card-title { font-weight: 700; font-size: 1.15rem; color: #6a1b9a; margin-bottom: .6rem; }

[data-testid="stFileUploader"] section {
    background: linear-gradient(135deg, #fbc2eb, #a6c1ee);
    border: 3px dashed #7b2ff7; border-radius: 20px; padding: 1.2rem;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #ff0080; transform: scale(1.01); transition: all .2s ease;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #7b2ff7, #f107a3); color: #fff;
    border: none; border-radius: 12px; font-weight: 600;
}

.result { text-align: center; padding: 1.6rem 1rem; border-radius: 24px;
          animation: pop .5s ease; }
.result.cat { background: linear-gradient(135deg, #f7971e, #ff512f);
              box-shadow: 0 10px 26px rgba(255, 81, 47, .45); }
.result.dog { background: linear-gradient(135deg, #1fa2ff, #12d8fa);
              box-shadow: 0 10px 26px rgba(31, 162, 255, .45); }
@keyframes pop { 0% { transform: scale(.85); opacity: 0; } 100% { transform: scale(1); opacity: 1; } }
.result .emoji { font-size: 4.2rem; line-height: 1; }
.result .label { color: #fff; font-size: 2.1rem; font-weight: 800; margin-top: .4rem;
                 text-shadow: 1px 2px 6px rgba(0,0,0,.25); }
.result .sub { color: #fff; opacity: .9; font-size: .95rem; }

.bar-row { margin: .55rem 0; }
.bar-name { font-weight: 600; color: #333; font-size: .95rem; }
.bar-bg { background: #eee; border-radius: 999px; height: 16px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.cat-bar { background: linear-gradient(90deg, #f7971e, #ff512f); }
.dog-bar { background: linear-gradient(90deg, #1fa2ff, #12d8fa); }

[data-testid="stImage"] img { border-radius: 20px; box-shadow: 0 6px 18px rgba(0,0,0,.2); }
.footer-note { text-align: center; color: #4a148c; font-size: .85rem; margin-top: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
EMOJI = {"cat": "🐱", "dog": "🐶"}


@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    bundle = joblib.load(MODEL_PATH)  # {'Model': model, 'LE': label_encoder}
    return bundle["Model"], bundle["LE"]


def preprocess(file_bytes: bytes) -> np.ndarray:
    """Same steps as the notebook: grayscale -> 28x28 -> flatten -> (1, 784)."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not read this image file.")
    return cv2.resize(gray, IMG_SIZE).flatten().reshape(1, -1)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🐱 Cat vs Dog 🐶</h1>
        <p>Upload a photo and the model will guess if it's a cat or a dog!</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.name}`. Put it in the same folder as `app.py`.")
    st.stop()

model, le = load_bundle()

st.markdown('<div class="card"><div class="card-title">📤 Upload your image</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png", "webp", "bmp"], label_visibility="collapsed"
)
st.markdown("</div>", unsafe_allow_html=True)

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="card"><div class="card-title">🖼️ Your image</div>', unsafe_allow_html=True)
        st.image(Image.open(uploaded), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        try:
            x = preprocess(file_bytes)
            idx = int(model.predict(x)[0])
            name = str(le.inverse_transform([idx])[0])
            probs = model.predict_proba(x)[0]

            st.markdown(
                f"""
                <div class="result {name.lower()}">
                    <div class="emoji">{EMOJI.get(name.lower(), "🐾")}</div>
                    <div class="label">{name.capitalize()}</div>
                    <div class="sub">Confidence: {probs.max() * 100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            bars = '<div class="card" style="margin-top:1.2rem;"><div class="card-title">📊 Probabilities</div>'
            for cls_idx, p in zip(model.classes_, probs):
                n = str(le.inverse_transform([int(cls_idx)])[0])
                pct = p * 100
                bars += (
                    f'<div class="bar-row"><div class="bar-name">{EMOJI.get(n.lower(), "🐾")} {n.capitalize()} — {pct:.1f}%</div>'
                    f'<div class="bar-bg"><div class="bar-fill {n.lower()}-bar" style="width:{max(pct, 1):.1f}%"></div></div></div>'
                )
            bars += "</div>"
            st.markdown(bars, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
else:
    st.markdown('<div class="footer-note">👆 Upload a JPG / PNG image to get started</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">Built with Streamlit • Random Forest on 28×28 grayscale pixels 🐾<br>'
    'This simple model is only ~64% accurate, so expect mistakes.</div>',
    unsafe_allow_html=True,
)
