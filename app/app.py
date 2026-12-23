import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

# =========================================================
# 1. APP CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CIRCLO | Waste Classification & Analytics",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

PROJECT_PATH = "/content/drive/MyDrive/waste-classification"
MODEL_PATH = os.path.join(PROJECT_PATH, "models")
RESULT_PATH = os.path.join(PROJECT_PATH, "results")

CLASS_NAMES = [
    "Paper", "Cardboard", "Plastic",
    "Metal", "Biological", "Glass"
]

IMG_SIZE = (224, 224)

MODEL_FILES = {
    "CNN Baseline": "cnn_best.keras",
    "CNN Improved": "cnn_improved_resume_best.keras",
    "MobileNetV2": "mobilenetv2_best.keras"
}

MODEL_ACCURACY = {
    "CNN Baseline": 68.05,
    "CNN Improved": 61.36,
    "MobileNetV2": 91.68
}

MODEL_LOSS = {
    "CNN Baseline": 0.9645,
    "CNN Improved": 1.1220,
    "MobileNetV2": 0.2386
}

MODEL_F1 = {
    "CNN Baseline": 67.30,
    "CNN Improved": 58.35,
    "MobileNetV2": 91.68
}

DATASET = pd.DataFrame({
    "Category": [
        "Paper", "Cardboard", "Plastic",
        "Metal", "Biological", "Glass"
    ],
    "Images": [1050, 891, 865, 769, 985, 2011]
})

# =========================================================
# 2. SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Overview"

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_model" not in st.session_state:
    st.session_state.last_model = None

# =========================================================
# 3. DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #123D2C;
    --dark: #092C20;
    --green: #28734D;
    --emerald: #4C9A68;
    --sage: #B9D8B8;
    --cream: #F5F7F0;
    --text: #193B2B;
    --muted: #68796D;
    --border: #DFE9DC;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(ellipse at 95% 5%, rgba(181,220,181,.24), transparent 28%),
        radial-gradient(ellipse at 5% 85%, rgba(204,225,191,.20), transparent 32%),
        linear-gradient(145deg, #F7F8F2, #EDF3E9);
}

#MainMenu, footer, header {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}

/* GLOBAL TEXT */

.stApp p,
.stApp li,
.stApp label,
.stApp small,
.stApp [data-testid="stMarkdownContainer"] p {
    color: #52675A;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #173D2B !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
}

.stApp [data-testid="stWidgetLabel"] p {
    color: #244A34 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* HEADER */

.topbar {
    background:
        radial-gradient(circle at 90% 10%, rgba(161,220,149,.20), transparent 27%),
        linear-gradient(110deg, #0C3928, #1D6743 68%, #368451);
    border-radius: 23px;
    padding: 17px 23px;
    box-shadow: 0 10px 28px rgba(22,75,45,.14);
    margin-bottom: 17px;
}

.brand-name {
    color: #FFFFFF;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 2px;
}

.brand-tagline {
    color: #C6E6CB;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.6px;
    margin-top: 3px;
}

.brand-icon {
    background: #DFF1D9;
    color: #174B31;
    width: 47px;
    height: 47px;
    border-radius: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
}

.header-status {
    color: #D7EBDD;
    font-size: 10px;
    text-align: right;
    padding-top: 12px;
    letter-spacing: 1px;
}

/* NAVIGATION */

.stButton button {
    border-radius: 13px !important;
    min-height: 44px;
    font-weight: 700 !important;
    font-size: 12px !important;
    transition: all .2s ease;
}

.stButton button[kind="secondary"] {
    background: rgba(255,255,255,.88) !important;
    color: #28543A !important;
    border: 1px solid #DCE8D9 !important;
    box-shadow: none !important;
}

.stButton button[kind="secondary"]:hover {
    background: #E2F0DF !important;
    color: #16452D !important;
    border-color: #9FC9A4 !important;
    transform: translateY(-2px);
}

.stButton button[kind="primary"] {
    background: #174D32 !important;
    color: white !important;
    border: 1px solid #174D32 !important;
    box-shadow: 0 5px 13px rgba(25,83,49,.16) !important;
}

.stButton button[kind="primary"]:hover {
    background: #236C45 !important;
    color: white !important;
}

/* PAGE TITLES */

.eyebrow {
    color: #43825A;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.page-title {
    color: #153B2A;
    font-family: 'Manrope', sans-serif;
    font-size: 35px;
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.2;
    margin-bottom: 7px;
}

.page-description {
    color: #64766A;
    font-size: 13px;
    margin-bottom: 23px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    border-radius: 25px;
    padding: 40px;
    background:
        radial-gradient(circle at 85% 30%, rgba(154,217,133,.27), transparent 25%),
        linear-gradient(110deg, #0D3A29, #1D6543 65%, #438B58);
    box-shadow: 0 12px 28px rgba(30,80,49,.13);
    margin-bottom: 27px;
}

.hero:after {
    content: "♻";
    position: absolute;
    right: 40px;
    top: -32px;
    font-size: 190px;
    color: rgba(255,255,255,.09);
    transform: rotate(-12deg);
}

.hero-tag {
    display: inline-block;
    padding: 7px 13px;
    background: rgba(255,255,255,.15);
    color: #E1F3DF;
    border-radius: 30px;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-bottom: 16px;
    position: relative;
    z-index: 1;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    line-height: 1.18;
    margin: 0 0 13px;
    position: relative;
    z-index: 1;
}

.hero p {
    color: #D9ECDD !important;
    font-size: 13px;
    line-height: 1.9;
    max-width: 620px;
    position: relative;
    z-index: 1;
}

/* STATISTICS */

.stat-card {
    background: rgba(255,255,255,.96);
    border: 1px solid #E1EADF;
    border-radius: 19px;
    padding: 20px;
    min-height: 139px;
    box-shadow: 0 5px 18px rgba(28,66,39,.045);
    transition: .25s;
}

.stat-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(28,66,39,.09);
}

.stat-icon {
    font-size: 23px;
    margin-bottom: 8px;
}

.stat-label {
    color: #68796D;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: .8px;
}

.stat-value {
    color: #183D2C;
    font-family: 'Manrope', sans-serif;
    font-size: 26px;
    font-weight: 800;
    margin-top: 4px;
}

.stat-note {
    color: #568C65;
    font-size: 10px;
    margin-top: 4px;
}

/* SECTIONS */

.section-heading {
    font-family: 'Manrope', sans-serif;
    color: #193B2B !important;
    font-size: 20px;
    font-weight: 800;
    margin: 29px 0 12px;
}

.section-caption {
    color: #68796D !important;
    font-size: 12px;
    margin-top: -7px;
    margin-bottom: 17px;
}

/* PANELS */

.content-panel {
    background: rgba(255,255,255,.96);
    border: 1px solid #E2EBDF;
    border-radius: 20px;
    padding: 23px;
    box-shadow: 0 5px 18px rgba(28,66,39,.035);
    margin-top: 12px;
    margin-bottom: 12px;
}

.category-card {
    background: rgba(255,255,255,.96);
    border: 1px solid #E1EADF;
    border-radius: 18px;
    padding: 17px;
    min-height: 125px;
    text-align: center;
    box-shadow: 0 4px 14px rgba(28,66,39,.035);
    transition: .25s;
}

.category-card:hover {
    transform: translateY(-4px);
    border-color: #9FC9A4;
}

.category-icon {
    font-size: 28px;
    margin-bottom: 8px;
}

.category-name {
    color: #254833;
    font-size: 11px;
    font-weight: 800;
}

.category-count {
    color: #718176;
    font-size: 10px;
    margin-top: 5px;
}

/* UPLOAD */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1.5px dashed #8FB99A !important;
    border-radius: 17px !important;
    padding: 14px !important;
}

[data-testid="stFileUploader"] section {
    background: #F1F7EF !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] button {
    background: #28684D !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #52685A !important;
}

/* SELECTBOX */

[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D5E3D4 !important;
    border-radius: 12px !important;
    min-height: 45px !important;
}

[data-baseweb="select"] *,
[data-baseweb="select"] input {
    color: #244A33 !important;
    -webkit-text-fill-color: #244A33 !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #244A33 !important;
}

/* TABLE */

.stApp [data-testid="stDataFrame"] {
    background: white !important;
    border: 1px solid #DDE8DB;
    border-radius: 13px;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 13px;
}

[data-testid="stAlert"] p {
    color: #244633 !important;
}

/* RESULT */

.result-panel {
    background: linear-gradient(145deg, #FFFFFF, #EFF8EC);
    border: 1px solid #DDEBDD;
    border-radius: 20px;
    padding: 24px;
    margin-top: 10px;
}

.result-caption {
    color: #68796D;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.2px;
}

.result-class {
    color: #236D43;
    font-family: 'Manrope', sans-serif;
    font-size: 32px;
    font-weight: 800;
    margin-top: 5px;
}

.result-confidence {
    color: #173D2C;
    font-size: 28px;
    font-weight: 800;
    margin-top: 5px;
}

/* FOOTER */

.footer {
    border-top: 1px solid #DDE7D9;
    padding-top: 20px;
    margin-top: 43px;
    text-align: center;
    color: #718176;
    font-size: 10px;
    line-height: 1.9;
}

.footer strong {
    color: #315C3E;
}


/* teks tombol ikut warna tombol (tab aktif sebelumnya tidak terbaca) */
.stApp .stButton button p{color:inherit!important;font-size:14px!important}
.stButton button{min-height:50px}
.page-description,.section-caption{font-size:15px!important}
.eyebrow,.hero-tag,.stat-label{font-size:11.5px!important}
.stat-note,.category-count{font-size:12.5px!important}
.category-name{font-size:14px!important}
.hero p{font-size:16px!important;line-height:1.7}
.hero h1{font-size:clamp(32px,4.5vw,54px)!important;line-height:1.1}
.stat-card,.category-card{transition:transform .2s,box-shadow .2s,border-color .2s}
.stat-card:hover,.category-card:hover{transform:translateY(-6px);box-shadow:0 16px 30px rgba(18,61,44,.14);border-color:#4C9A68}
.stat-value{font-size:36px!important}
.chips{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 6px}
.chips span{background:#fff;border:1px solid #DFE9DC;border-bottom:4px solid var(--c);border-radius:14px;padding:10px 16px;color:#193B2B;font-weight:700;transition:transform .2s}
.chips span:hover{transform:translateY(-4px)}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:2px dashed #4C9A68;border-radius:18px}
.meter{height:10px;border-radius:9px;background:rgba(127,160,135,.3);margin:10px 0}
.meter i{display:block;height:100%;border-radius:9px;background:#4C9A68}

/* ===== background dan polesan v4 ===== */
.stApp{
 background-color:#F3F8F0!important;
 background-image:
  url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20width%3D%27300%27%20height%3D%27220%27%20fill%3D%27none%27%20stroke%3D%27%232F7D4F%27%20stroke-opacity%3D%27.17%27%20stroke-width%3D%272.2%27%20stroke-linecap%3D%27round%27%20stroke-linejoin%3D%27round%27%3E%3Cpath%20d%3D%27M28%2024h24l12%2012v36H28zM52%2024v12h12M36%2048h20M36%2058h20%27/%3E%3Cpath%20d%3D%27M124%2040l22-11%2022%2011v27l-22%2011-22-11zM124%2040l22%2011%2022-11M146%2051v27%27/%3E%3Cpath%20d%3D%27M237%2022h12v10l7%2010v34h-26V42l7-10zM230%2052h26M230%2064h26%27/%3E%3Cpath%20d%3D%27M65%20132h30v48H65zM65%20140h30M65%20172h30M74%20132v-4h12v4%27/%3E%3Cpath%20d%3D%27M140%20176c0-30%2018-44%2046-46%200%2030-16%2050-46%2046zM140%20176l30-30%27/%3E%3Cpath%20d%3D%27M245%20126h12v16c10%206%208%2014%208%2022v22h-28v-22c0-8-2-16%208-22zM245%20133h12%27/%3E%3C/svg%3E"),
  linear-gradient(180deg,#F7FAF3,#E6F1E4)!important;
 background-repeat:repeat,no-repeat!important;
 background-size:300px 220px,cover!important;
 background-position:center top,center!important;
 background-attachment:fixed!important;
}
.topbar{box-shadow:0 14px 34px rgba(12,57,40,.28);border:1px solid rgba(255,255,255,.18)}
.hero{background-size:180% 180%!important;animation:flow 12s ease infinite alternate;box-shadow:0 20px 45px rgba(12,57,40,.25)}
@keyframes flow{from{background-position:0% 50%}to{background-position:100% 50%}}
.section-heading{border-left:6px solid #3F9142;padding-left:12px;font-size:22px!important}
.stat-card,.category-card,.content-panel,.result-panel{
 background:rgba(255,255,255,.78)!important;backdrop-filter:blur(10px);border:1px solid #fff!important;
 box-shadow:0 10px 28px rgba(18,61,44,.09)}
.stat-card{border-top:5px solid #3F9142!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{
 border-radius:18px;overflow:hidden;background:#fff;box-shadow:0 10px 28px rgba(18,61,44,.09)}
.footer{background:#0C3928;border-radius:22px;padding:24px!important}
.stApp .footer,.stApp .footer *{color:#D7EBDD!important}
@media(prefers-reduced-motion:reduce){.hero{animation:none}}

/* uploader: latar putih, semua teks gelap agar terbaca */
.stApp [data-testid="stFileUploaderDropzone"]{background:#fff!important;border:2px dashed #2F7D4F!important}
.stApp [data-testid="stFileUploaderDropzone"] *{color:#173D2B!important;opacity:1!important;fill:#173D2B}
.stApp [data-testid="stFileUploaderDropzone"] button{background:#E2F0DF!important;border:1px solid #2F7D4F!important}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. HEADER
# =========================================================

st.markdown("""
<div class="topbar">
    <div style="display:flex;align-items:center;gap:13px;">
        <div class="brand-icon">♻</div>
        <div>
            <div class="brand-name">
                CIRCLO<span style="color:#A9DDA9;">.</span>
            </div>
            <div class="brand-tagline">
                WASTE CLASSIFICATION & ANALYTICS
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 5. HORIZONTAL NAVIGATION
# =========================================================

pages = [
    ("Overview", "⌂  Overview"),
    ("Classify Waste", "♻  Classify Waste"),
    ("Model Analytics", "▥  Model Analytics"),
    ("About CIRCLO", "ⓘ  About CIRCLO")
]

nav_cols = st.columns([1, 1.35, 1.35, 1.2])

for col, (page_name, label) in zip(nav_cols, pages):

    with col:

        active = st.session_state.page == page_name

        if st.button(
            label,
            key=f"nav_{page_name}",
            type="primary" if active else "secondary",
            width="stretch"
        ):
            st.session_state.page = page_name
            st.rerun()

# =========================================================
# 6. LOAD MODELS
# =========================================================

@st.cache_resource
def load_all_models():

    loaded_models = {}

    for name, filename in MODEL_FILES.items():

        path = os.path.join(MODEL_PATH, filename)

        if os.path.exists(path):
            loaded_models[name] = tf.keras.models.load_model(path)

    return loaded_models


try:
    MODELS = load_all_models()
except Exception as error:
    MODELS = {}
    st.error(f"Model loading error: {error}")

# =========================================================
# 7. PREDICTION FUNCTION
# =========================================================

def predict_waste(image, model_name):

    image = image.convert("RGB").resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    if model_name == "MobileNetV2":

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

    elif model_name == "CNN Baseline":

        image_array = image_array / 255.0

    elif model_name == "CNN Improved":

        # CNN Improved sudah memiliki Rescaling(1./255)
        # di dalam arsitektur model.
        # Karena itu, input tetap menggunakan skala 0-255.
        pass

    predictions = MODELS[model_name].predict(
        image_array,
        verbose=0
    )

    predicted_index = int(np.argmax(predictions[0]))

    return {
        "class": CLASS_NAMES[predicted_index],
        "confidence": float(predictions[0][predicted_index]) * 100,
        "probabilities": {
            CLASS_NAMES[i]: float(predictions[0][i]) * 100
            for i in range(len(CLASS_NAMES))
        }
    }
# =========================================================
# 8. HELPER FUNCTIONS
# =========================================================

def page_header(section, title, description):

    st.markdown(f"""
    <div class="eyebrow">CIRCLO / {section}</div>
    <div class="page-title">{title}</div>
    <div class="page-description">{description}</div>
    """, unsafe_allow_html=True)


def chart_layout(fig, height=370):

    fig.update_layout(
        height=height,
        font=dict(
            family="DM Sans",
            size=12,
            color="#193D2B"
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(
            l=45,
            r=35,
            t=35,
            b=75
        ),
        xaxis=dict(
            tickfont=dict(color="#244633"),
            title_font=dict(color="#193D2B"),
            automargin=True,
            showgrid=False
        ),
        yaxis=dict(
            tickfont=dict(color="#244633"),
            title_font=dict(color="#193D2B"),
            automargin=True,
            gridcolor="#E7EEE5"
        )
    )

    return fig


def load_csv_report(model_name):

    filenames = {
        "CNN Baseline": "cnn_baseline_report.csv",
        "CNN Improved": "cnn_improved_report.csv",
        "MobileNetV2": "mobilenetv2_report.csv"
    }

    path = os.path.join(
        RESULT_PATH,
        "classification_reports",
        filenames[model_name]
    )

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


def load_confusion_matrix(model_name):

    filenames = {
        "CNN Baseline": "cnn_baseline_confusion_matrix.png",
        "CNN Improved": "cnn_improved_confusion_matrix.png",
        "MobileNetV2": "mobilenetv2_confusion_matrix.png"
    }

    path = os.path.join(
        RESULT_PATH,
        "confusion_matrix",
        filenames[model_name]
    )

    if os.path.exists(path):
        return path

    return None


# =========================================================
# 9. OVERVIEW
# =========================================================

page = st.session_state.page

if page == "Overview":

    page_header(
        "DASHBOARD",
        "Welcome to CIRCLO",
        "Explore waste classification data, model performance, and insights."
    )

    # HERO

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">♻ WASTE CLASSIFICATION & ANALYTICS</div>
        <h1>Turn Waste Into<br>Better Insights.</h1>
        <p>
            An intelligent image classification platform powered by
            deep learning. Explore six waste categories and discover
            how different models perform.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="chips">' + "".join(
        f'<span style="--c:{c}">{t}</span>' for t, c in [("📄 Paper","#3B7DD8"),("📦 Cardboard","#A9743C"),
        ("🧴 Plastic","#E0A100"),("🥫 Metal","#6B7C8C"),("🌿 Biological","#3F9142"),("🍾 Glass","#12A19A")])
        + '</div>', unsafe_allow_html=True)

    # STATISTICS

    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    stats = [
        ("🖼️", "TOTAL DATASET", "6,571", "Images collected"),
        ("♻️", "WASTE CATEGORIES", "06", "Classification classes"),
        ("🧠", "DEEP LEARNING MODELS", "03", "Models evaluated"),
        ("🏆", "BEST ACCURACY", "91.68%", "MobileNetV2")
    ]

    cols = st.columns(4)

    for col, (icon, label, value, note) in zip(cols, stats):

        with col:

            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-icon">{icon}</div>
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-note">↗ {note}</div>
            </div>
            """, unsafe_allow_html=True)

    # DATASET DISTRIBUTION

    st.markdown(
        '<div class="section-heading">Dataset Distribution</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Distribution of images across six waste categories.</div>',
        unsafe_allow_html=True
    )

    picked = st.pills("Filter categories", CLASS_NAMES, selection_mode="multi", default=CLASS_NAMES)
    shown = DATASET[DATASET["Category"].isin(picked or CLASS_NAMES)]

    left, right = st.columns([1, 1.3], gap="large")

    with left:

        st.markdown("#### Category Proportion")

        fig = px.pie(
            shown,
            names="Category",
            values="Images",
            hole=0.62,
            color_discrete_sequence=[
                "#174D32", "#39845A", "#78AD78",
                "#B5D2A8", "#D5B86A", "#8CBAA0"
            ]
        )

        fig.update_traces(
            textposition="outside",
            textinfo="percent",
            textfont=dict(color="#193D2B", size=12),
            marker=dict(line=dict(color="#FFFFFF", width=3)),
            hovertemplate="<b>%{label}</b><br>Images: %{value}<br>Share: %{percent}<extra></extra>"
        )

        fig.update_layout(
            height=390,
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.15,
                font=dict(color="#193D2B", size=10)
            ),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#193D2B"),
            margin=dict(t=30, b=65, l=20, r=20)
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        st.markdown("#### Number of Images per Category")

        sorted_data = shown.sort_values(
            "Images",
            ascending=True
        )

        fig = px.bar(
            sorted_data,
            x="Images",
            y="Category",
            orientation="h",
            text="Images",
            color="Images",
            color_continuous_scale=["#BBD8B5", "#174D32"]
        )

        fig.update_traces(
            textposition="outside",
            textfont=dict(color="#193D2B", size=11),
            cliponaxis=False
        )

        fig.update_layout(
            height=390,
            xaxis_title="Number of Images",
            yaxis_title="",
            coloraxis_showscale=False,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#193D2B"),
            margin=dict(t=30, b=50, l=15, r=45)
        )

        fig = chart_layout(fig, 390)

        st.plotly_chart(fig, width="stretch")

    # DATASET INSIGHT

    st.markdown("""
    <div class="content-panel">
        <div style="color:#43825A;font-size:10px;font-weight:800;letter-spacing:1.5px;">
            DATASET INSIGHT
        </div>
        <h3>Understanding the Dataset</h3>
        <p style="font-size:13px;line-height:1.9;color:#52675A;">
            The dataset contains 6,571 images distributed across six
            waste categories. Glass represents the largest category
            with 2,011 images, while Metal contains 769 images.
            This distribution is important when interpreting model
            performance because the number of images in each category
            is not equal.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # MODEL PERFORMANCE

    st.markdown(
        '<div class="section-heading">Model Performance Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Comparison based on experimental test results.</div>',
        unsafe_allow_html=True
    )

    comparison = pd.DataFrame({
        "Model": list(MODEL_ACCURACY.keys()),
        "Accuracy": list(MODEL_ACCURACY.values()),
        "Test Loss": list(MODEL_LOSS.values()),
        "Weighted F1": list(MODEL_F1.values())
    })

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown("#### Accuracy Comparison")

        fig = px.bar(
            comparison,
            x="Model",
            y="Accuracy",
            text="Accuracy",
            color="Accuracy",
            color_continuous_scale=["#BBD8B5", "#174D32"]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            textfont=dict(color="#193D2B", size=11),
            cliponaxis=False
        )

        fig.update_layout(
            yaxis_range=[0, 110],
            yaxis_title="Accuracy (%)",
            xaxis_title="",
            coloraxis_showscale=False
        )

        fig = chart_layout(fig)

        st.plotly_chart(fig, width="stretch")

    with right:

        st.markdown("#### Test Loss Comparison")

        fig = px.bar(
            comparison,
            x="Model",
            y="Test Loss",
            text="Test Loss",
            color="Test Loss",
            color_continuous_scale=["#BBD8B5", "#174D32"]
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
            textfont=dict(color="#193D2B", size=11),
            cliponaxis=False
        )

        fig.update_layout(
            yaxis_title="Test Loss",
            xaxis_title="",
            coloraxis_showscale=False
        )

        fig = chart_layout(fig)

        st.plotly_chart(fig, width="stretch")

    # EVALUATION TABLE

    st.markdown(
        '<div class="section-heading">Model Evaluation Summary</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2f}%",
            "Test Loss": "{:.4f}",
            "Weighted F1": "{:.2f}%"
        }),
        width="stretch",
        hide_index=True
    )

    # MODEL INSIGHT

    st.markdown("""
    <div class="content-panel">
        <div style="color:#43825A;font-size:10px;font-weight:800;letter-spacing:1.5px;">
            MODEL INSIGHT
        </div>
        <h3>MobileNetV2 Leads the Evaluation</h3>
        <p style="font-size:13px;line-height:1.9;color:#52675A;">
            MobileNetV2 achieved the highest test accuracy of 91.68%
            and the lowest test loss of 0.2386 among the three evaluated
            models. Its weighted F1-score was also the highest at 91.68%.
            These results indicate that MobileNetV2 performed best
            on the current test dataset.
        </p>
        <div style="
            background:#E8F3E6;
            border-left:4px solid #28734D;
            border-radius:9px;
            padding:12px 15px;
            color:#245338;
            font-size:12px;
            margin-top:12px;
        ">
            <b>Accuracy difference:</b>
            MobileNetV2 outperformed CNN Baseline by 23.63 percentage
            points and CNN Improved by 30.32 percentage points.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # WORKFLOW

    st.markdown(
        '<div class="section-heading">How CIRCLO Works</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">The main stages of the waste image classification process.</div>',
        unsafe_allow_html=True
    )

    workflow = [
        ("01", "Upload Image", "Select a waste image."),
        ("02", "Image Processing", "Resize and preprocess the image."),
        ("03", "Deep Learning", "Run the selected model."),
        ("04", "Prediction", "Identify the predicted category."),
        ("05", "Analysis", "Display confidence and probabilities.")
    ]

    cols = st.columns(5)

    for col, (number, title, description) in zip(cols, workflow):

        with col:

            st.markdown(f"""
            <div class="category-card" style="min-height:150px;text-align:left;padding:17px;">
                <div style="color:#4A9560;font-size:11px;font-weight:800;">
                    {number}
                </div>
                <div style="color:#193D2B;font-size:12px;font-weight:800;margin-top:12px;">
                    {title}
                </div>
                <div style="color:#68796D;font-size:10px;line-height:1.6;margin-top:7px;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 10. CLASSIFY WASTE
# =========================================================

elif page == "Classify Waste":

    page_header(
        "CLASSIFICATION",
        "Classify Waste",
        "Upload an image and let CIRCLO identify its waste category."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">IMAGE RECOGNITION SYSTEM</div>
        <h1>Identify. Classify.<br>Understand.</h1>
        <p>
            Upload your waste image, choose a deep learning model,
            and get an instant classification result.
        </p>
    </div>
    """, unsafe_allow_html=True)

    TIPS = {
        "Paper": "Keep it dry and clean.",
        "Cardboard": "Flatten it and remove any tape.",
        "Plastic": "Empty and rinse it.",
        "Metal": "Rinse it and watch for sharp edges.",
        "Biological": "It can be composted.",
        "Glass": "Wrap broken glass safely."
    }

    history = st.session_state.setdefault("history", [])

    left, right = st.columns([1, 1.2], gap="large")

    # =====================================================
    # LEFT: UPLOAD AND MODEL SELECTION
    # =====================================================

    with left:

        st.markdown("### 01. Upload Image")

        source = st.segmented_control(
            "Source",
            ["Upload", "Camera"],
            default="Upload"
        )

        if source == "Camera":

            shot = st.camera_input("Take a photo")
            uploads = [shot] if shot else []

        else:

            uploads = st.file_uploader(
                "Choose one or more images",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True
            )

        st.markdown("### 02. Select Model")

        compare = st.toggle("Compare all three models")

        model_name = st.selectbox(
            "Classification model",
            ["MobileNetV2", "CNN Baseline", "CNN Improved"],
            disabled=compare
        )

                # =================================================
        # MODEL PERFORMANCE INFORMATION
        # =================================================

        st.markdown("#### Selected Model Performance")

        if compare:

            st.markdown("""
                <div style="
                    background: #183b52;
                    border-left: 5px solid #75c99a;
                    padding: 14px 18px;
                    border-radius: 10px;
                    margin: 12px 0 20px 0;
                    color: #ffffff;
                    font-size: 14px;
                    font-weight: 500;
                ">
                    <strong style="color: #ffffff;">
                        Comparison mode is active.
                    </strong>
                    <span style="color: #e2edf3;">
                        All three models will be used to classify the uploaded image.
                    </span>
                </div>
            """, unsafe_allow_html=True)

            for model in MODEL_FILES:

                st.html(f"""
                <div style="
                    background:rgba(255,255,255,.96);
                    border:1px solid #DFE9DC;
                    border-radius:18px;
                    padding:18px;
                    margin-bottom:12px;
                    box-shadow:0 5px 18px rgba(28,66,39,.05);
                ">
                    <div style="
                        font-size:12px;
                        font-weight:800;
                        color:#315C3E;
                    ">
                        {model}
                    </div>

                    <div style="
                        font-size:30px;
                        font-weight:800;
                        color:#236D43;
                        margin-top:5px;
                    ">
                        {MODEL_ACCURACY[model]:.2f}%
                    </div>

                    <div style="font-size:11px;color:#68796D;">
                        Test Accuracy
                    </div>

                    <div style="
                        display:flex;
                        justify-content:space-between;
                        margin-top:13px;
                        padding-top:10px;
                        border-top:1px solid #DFE9DC;
                    ">
                        <span style="font-size:12px;color:#52675A;">
                            Test Loss
                        </span>
                        <b style="color:#193B2B;">
                            {MODEL_LOSS[model]:.4f}
                        </b>
                    </div>

                    <div style="
                        display:flex;
                        justify-content:space-between;
                        margin-top:8px;
                    ">
                        <span style="font-size:12px;color:#52675A;">
                            Weighted F1
                        </span>
                        <b style="color:#193B2B;">
                            {MODEL_F1[model]:.2f}%
                        </b>
                    </div>
                </div>
                """)

        else:

            st.html(f"""
            <div style="
                background:rgba(255,255,255,.96);
                border:1px solid #DFE9DC;
                border-radius:20px;
                padding:22px;
                margin-bottom:10px;
                box-shadow:0 5px 18px rgba(28,66,39,.05);
            ">
                <div style="
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:1px;
                    color:#43825A;
                ">
                    TEST DATASET PERFORMANCE
                </div>

                <div style="
                    font-size:13px;
                    font-weight:700;
                    color:#315C3E;
                    margin-top:10px;
                ">
                    {model_name}
                </div>

                <div style="
                    font-size:34px;
                    font-weight:800;
                    color:#236D43;
                    margin-top:3px;
                ">
                    {MODEL_ACCURACY[model_name]:.2f}%
                </div>

                <div style="font-size:11px;color:#68796D;">
                    Test Accuracy
                </div>

                <div style="
                    display:flex;
                    justify-content:space-between;
                    margin-top:15px;
                    padding-top:12px;
                    border-top:1px solid #DFE9DC;
                ">
                    <span style="font-size:12px;color:#52675A;">
                        Test Loss
                    </span>
                    <b style="color:#193B2B;">
                        {MODEL_LOSS[model_name]:.4f}
                    </b>
                </div>

                <div style="
                    display:flex;
                    justify-content:space-between;
                    margin-top:9px;
                ">
                    <span style="font-size:12px;color:#52675A;">
                        Weighted F1
                    </span>
                    <b style="color:#193B2B;">
                        {MODEL_F1[model_name]:.2f}%
                    </b>
                </div>
            </div>
            """)

        st.caption(
            "Performance values are obtained from the model evaluation "
            "on the test dataset. They are not the confidence score "
            "of the uploaded image."
        )

        go_btn = st.button(
            "♻ Classify Image",
            type="primary",
            width="stretch",
            disabled=not uploads
        )

    # =====================================================
    # RUN CLASSIFICATION
    # =====================================================

    if go_btn:

        results = []

        with st.spinner("Analyzing your image..."):

            for f in uploads:

                img = Image.open(f).convert("RGB")

                selected_models = (
                    list(MODEL_FILES.keys())
                    if compare
                    else [model_name]
                )

                for m in selected_models:

                    if m not in MODELS:

                        st.error(f"Model {m} is unavailable.")
                        continue

                    r = predict_waste(img, m)

                    results.append(
                        (f.name, img, m, r)
                    )

                    history.append({
                        "File": f.name,
                        "Model": m,
                        "Prediction": r["class"],
                        "Confidence (%)": round(
                            r["confidence"], 2
                        )
                    })

        st.session_state.results = results

    # =====================================================
    # RIGHT: CLASSIFICATION RESULT
    # =====================================================

    with right:

        st.markdown("### 03. Classification Result")

        results = st.session_state.get("results", [])

        if not results:

            st.markdown(
                '<div class="content-panel" '
                'style="text-align:center;padding:70px 20px">'
                '<div style="font-size:55px">🌱</div>'
                '<h3>Waiting for Image</h3>'
                '<p>Your classification result will appear here.</p>'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            image_names = list(
                dict.fromkeys(x[0] for x in results)
            )

            name = st.selectbox(
                "Image",
                image_names
            )

            chosen = [
                x for x in results
                if x[0] == name
            ]

            st.image(
                chosen[0][1],
                width=300
            )

            for _, _, m, r in chosen:

                st.markdown(f"""
                <div class="result-panel">
                    <div class="result-caption">{m}</div>
                    <div class="result-class">{r["class"]}</div>
                    <div class="result-confidence">
                        {r["confidence"]:.2f}%
                    </div>
                    <div class="meter">
                        <i style="width:{r["confidence"]:.1f}%"></i>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.caption(
                    "💡 " + TIPS[r["class"]]
                )

            # PROBABILITY CHART

            prob = pd.DataFrame([
                {
                    "Category": c,
                    "Probability": v,
                    "Model": m
                }
                for _, _, m, r in chosen
                for c, v in r["probabilities"].items()
            ])

            fig = px.bar(
                prob,
                x="Category",
                y="Probability",
                color="Model",
                barmode="group",
                color_discrete_sequence=[
                    "#174D32",
                    "#78AD78",
                    "#D5B86A"
                ]
            )

            fig.update_layout(
                xaxis_title="Waste Category",
                yaxis_title="Probability (%)"
            )

            st.plotly_chart(
                chart_layout(fig, 350),
                width="stretch"
            )

            st.caption(
                "Confidence is the model's predicted probability, "
                "not a guarantee of correctness."
            )

    # =====================================================
    # SESSION HISTORY
    # =====================================================

    if history:

        st.markdown("### Session History")

        h = pd.DataFrame(history)

        st.dataframe(
            h,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download CSV",
            h.to_csv(index=False),
            "circlo_history.csv",
            "text/csv"
        )
# =========================================================
# 11. MODEL ANALYTICS
# =========================================================

elif page == "Model Analytics":

    page_header(
        "ANALYTICS",
        "Model Analytics",
        "Explore and compare the performance of all three models."
    )

    comparison = pd.DataFrame({
        "Model": list(MODEL_ACCURACY.keys()),
        "Test Accuracy": list(MODEL_ACCURACY.values()),
        "Test Loss": list(MODEL_LOSS.values()),
        "Weighted F1": list(MODEL_F1.values())
    })

    # TOP METRICS

    cols = st.columns(3)

    for col, model_name in zip(cols, MODEL_ACCURACY.keys()):

        with col:

            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{model_name.upper()}</div>
                <div class="stat-value">
                    {MODEL_ACCURACY[model_name]:.2f}%
                </div>
                <div class="stat-note">Test accuracy</div>
            </div>
            """, unsafe_allow_html=True)

    # COMPARISON TABLE

    st.markdown(
        '<div class="section-heading">Performance Summary</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        comparison.style.format({
            "Test Accuracy": "{:.2f}%",
            "Test Loss": "{:.4f}",
            "Weighted F1": "{:.2f}%"
        }),
        width="stretch",
        hide_index=True
    )

    # ACCURACY

    st.markdown(
        '<div class="section-heading">Accuracy Comparison</div>',
        unsafe_allow_html=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="Test Accuracy",
        text="Test Accuracy",
        color="Test Accuracy",
        color_continuous_scale=["#BBD8B5", "#174D32"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        yaxis_range=[0, 110],
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        coloraxis_showscale=False
    )

    fig = chart_layout(fig)

    st.plotly_chart(fig, width="stretch")

    # LOSS

    st.markdown(
        '<div class="section-heading">Test Loss Comparison</div>',
        unsafe_allow_html=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="Test Loss",
        text="Test Loss",
        color="Test Loss",
        color_continuous_scale=["#BBD8B5", "#174D32"]
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        yaxis_title="Test Loss",
        xaxis_title="",
        coloraxis_showscale=False
    )

    fig = chart_layout(fig)

    st.plotly_chart(fig, width="stretch")

    # WEIGHTED F1

    st.markdown(
        '<div class="section-heading">Weighted F1 Comparison</div>',
        unsafe_allow_html=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="Weighted F1",
        text="Weighted F1",
        color="Weighted F1",
        color_continuous_scale=["#BBD8B5", "#174D32"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        yaxis_range=[0, 110],
        yaxis_title="Weighted F1 (%)",
        xaxis_title="",
        coloraxis_showscale=False
    )

    fig = chart_layout(fig)

    st.plotly_chart(fig, width="stretch")

    # CONFUSION MATRIX

    st.markdown(
        '<div class="section-heading">Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    selected_matrix = st.selectbox(
        "Select model",
        list(MODEL_FILES.keys()),
        key="matrix_model"
    )

    matrix_path = load_confusion_matrix(selected_matrix)

    if matrix_path:

        st.image(
            matrix_path,
            caption=f"{selected_matrix} Confusion Matrix",
            width="stretch"
        )

    else:

        st.warning(
            f"Confusion matrix file for {selected_matrix} was not found."
        )

    # CLASSIFICATION REPORT

    st.markdown(
        '<div class="section-heading">Classification Report</div>',
        unsafe_allow_html=True
    )

    selected_report = st.selectbox(
        "Select model report",
        list(MODEL_FILES.keys()),
        key="report_model"
    )

    report = load_csv_report(selected_report)

    if report is not None:

        st.dataframe(
            report,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning(
            f"Classification report for {selected_report} was not found."
        )

    # ANALYSIS

    st.markdown("""
    <div class="content-panel">
        <div style="color:#43825A;font-size:10px;font-weight:800;letter-spacing:1.5px;">
            PERFORMANCE INTERPRETATION
        </div>
        <h3>Overall Model Evaluation</h3>
        <p style="font-size:13px;line-height:1.9;color:#52675A;">
            MobileNetV2 achieved the strongest overall performance
            among the evaluated models. It recorded the highest
            test accuracy and weighted F1-score, together with
            the lowest test loss. The confusion matrix and
            classification report provide additional information
            about the classification performance for each category.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 12. ABOUT CIRCLO
# =========================================================

elif page == "About CIRCLO":

    page_header(
        "ABOUT",
        "About CIRCLO",
        "Discover the purpose and technology behind the platform."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">OUR PROJECT</div>
        <h1>CIRCLO.</h1>
        <p>
            Waste Classification & Analytics is a deep learning-based
            platform designed to classify waste images into six
            categories and evaluate the performance of different models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # PROJECT INTRODUCTION

    st.markdown(
        '<div class="section-heading">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="content-panel">
        <h3>Technology for a Greener Environment 🌱</h3>
        <p style="font-size:13px;line-height:1.9;color:#52675A;">
            CIRCLO explores the application of deep learning
            for image-based waste classification. The platform
            combines image recognition with model evaluation
            through an interactive dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # CATEGORIES

    st.markdown(
        '<div class="section-heading">Waste Categories</div>',
        unsafe_allow_html=True
    )

    categories = [
        ("📄", "Paper", "1,050 images"),
        ("📦", "Cardboard", "891 images"),
        ("🧴", "Plastic", "865 images"),
        ("🥫", "Metal", "769 images"),
        ("🌿", "Biological", "985 images"),
        ("🍾", "Glass", "2,011 images")
    ]

    cols = st.columns(6)

    for col, (icon, name, count) in zip(cols, categories):

        with col:

            st.markdown(f"""
            <div class="category-card">
                <div class="category-icon">{icon}</div>
                <div class="category-name">{name}</div>
                <div class="category-count">{count}</div>
            </div>
            """, unsafe_allow_html=True)

    # MODELS

    st.markdown(
        '<div class="section-heading">Deep Learning Models</div>',
        unsafe_allow_html=True
    )

    models_info = [
        ("🧠", "CNN Baseline", "Initial CNN architecture."),
        ("⚙️", "CNN Improved", "Improved CNN architecture."),
        ("🚀", "MobileNetV2", "Transfer learning architecture.")
    ]

    cols = st.columns(3)

    for col, (icon, name, description) in zip(cols, models_info):

        with col:

            st.markdown(f"""
            <div class="category-card" style="min-height:145px;">
                <div class="category-icon">{icon}</div>
                <div class="category-name">{name}</div>
                <div class="category-count">{description}</div>
            </div>
            """, unsafe_allow_html=True)

    # TECHNOLOGIES

    st.markdown(
        '<div class="section-heading">Technology Stack</div>',
        unsafe_allow_html=True
    )

    techs = [
        ("🐍", "Python"),
        ("🧠", "TensorFlow"),
        ("📊", "Plotly"),
        ("🌐", "Streamlit")
    ]

    cols = st.columns(4)

    for col, (icon, name) in zip(cols, techs):

        with col:

            st.markdown(f"""
            <div class="category-card">
                <div class="category-icon">{icon}</div>
                <div class="category-name">{name}</div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <strong>CIRCLO · WASTE CLASSIFICATION & ANALYTICS</strong>
    <br>
    Smarter technology for a cleaner and greener environment.
    <br>
    <span style="font-size:9px;">
        DEEP LEARNING IMAGE CLASSIFICATION PROJECT · 2026
    </span>
</div>
""", unsafe_allow_html=True)
