import streamlit as st
import sqlite3
import hashlib
import re
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from streamlit_lottie import st_lottie
import requests
import time

# ==============================
# PAGE CONFIG & STYLES
# ==============================
st.set_page_config(page_title="Job Role Predictor", page_icon=None, layout="wide")

st.markdown("""
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {
            font-family: 'Poppins', sans-serif;
        }
        body {
            background: linear-gradient(120deg, #e6f0ff 0%, #ffffff 100%);
        }
        .header {
            background: linear-gradient(90deg, #0E4D92, #3FA2F6);
            color: white;
            text-align: center;
            padding: 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 25px rgba(0,0,0,0.1);
        }
        .header h1 {
            font-size: 2.4rem;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .header p {
            font-size: 1rem;
            opacity: 0.9;
        }
        .card {
            background: rgba(255,255,255,0.6);
            backdrop-filter: blur(15px);
            border-radius: 20px;
            padding: 2rem 3rem;
            box-shadow: 0 4px 25px rgba(0, 0, 0, 0.1);
            max-width: 700px;
            margin: auto;
        }
        .stButton>button {
            border-radius: 8px;
            background-color: #0E4D92;
            color: white;
            font-weight: 600;
            transition: all 0.3s ease;
            border: none;
        }
        .stButton>button:hover {
            background-color: #1A75D1;
            transform: scale(1.03);
        }
        .logout-btn button {
            background-color: #c0392b !important;
            color: white !important;
        }
        .logout-btn button:hover {
            background-color: #e74c3c !important;
        }
    </style>
""", unsafe_allow_html=True)

# ==============================
# DATABASE SETUP
# ==============================
conn = sqlite3.connect('users.db')
c = conn.cursor()
c.execute('''
CREATE TABLE IF NOT EXISTS users(
    username TEXT PRIMARY KEY,
    password TEXT NOT NULL,
    email TEXT
)
''')
conn.commit()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def check_password(password, hashed):
    return hash_password(password) == hashed

def register_user(username, password, email):
    try:
        c.execute('INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
                  (username, hash_password(password), email))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(username, password):
    c.execute('SELECT password FROM users WHERE username=?', (username,))
    data = c.fetchone()
    if data and check_password(password, data[0]):
        return True
    return False

# ==============================
# LOAD MODEL & TOKENIZER
# ==============================
@st.cache_resource
def load_assets():
    model = load_model("job_role_model.keras")
    tokenizer = joblib.load("tokenizer.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, tokenizer, le

model, tokenizer, le = load_assets()
MAX_LEN = 120

# ==============================
# LOTTIE LOADER
# ==============================
def load_lottie_url(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

loader_anim = load_lottie_url("https://assets2.lottiefiles.com/packages/lf20_w51pcehl.json")

# ==============================
# PAGES
# ==============================
def show_register():
    st.markdown('<div class="header"><h1>📝 Create Account</h1><p>Join Job Role Predictor in seconds</p></div>', unsafe_allow_html=True)
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        username = st.text_input("👤 Username", key="reg_user")
        email = st.text_input("📧 Email", key="reg_email")
        password = st.text_input("🔒 Password", type="password", key="reg_pass")
        confirm_password = st.text_input("✅ Confirm Password", type="password", key="reg_conf")

        if st.button("Create Account"):
            if not username or not password or not email:
                st.warning("All fields are required.")
            elif password != confirm_password:
                st.error("Passwords do not match.")
            else:
                if register_user(username, password, email):
                    st.success("✅ Account created successfully! You can now log in.")
                    st.session_state["show_register"] = False
                else:
                    st.error("Username already exists.")
        st.markdown('</div>', unsafe_allow_html=True)

def show_login():
    st.markdown('<div class="header"><h1>Job Role Predictor</h1><p>Login to discover your ideal role</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    username = st.text_input("👤 Username", key="login_user")
    password = st.text_input("🔒 Password", type="password", key="login_pass")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Login"):
            if login_user(username, password):
                st.session_state['logged_in'] = True
                st.session_state['username'] = username
                st.session_state['page'] = "Predict Role"
                st.success(f"Welcome, {username}!")
            else:
                st.error("Invalid username or password.")
    with col2:
        if st.button("Register"):
            st.session_state["show_register"] = True
    st.markdown('</div>', unsafe_allow_html=True)

def show_predictor():
    st.markdown(f'<div class="header"><h1>Welcome, {st.session_state.get("username", "User")} 👋</h1><p>Predict your ideal job role based on your skills</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)

    skills_input = st.text_area("💡 Enter 3 Skills (comma-separated):", placeholder="Example: Python, SQL, Machine Learning")
    temp = st.slider("Temperature (probability smoothing)", 0.5, 2.0, 1.0, 0.1)

    if st.button("🚀 Predict Role"):
        if not skills_input.strip():
            st.warning("Please enter your skills.")
        else:
            entered_skills = [s.strip() for s in skills_input.split(",") if s.strip()]
            if len(entered_skills) < 3:
                st.error(f"⚠️ Please enter at least 3 skills (you entered {len(entered_skills)}).")
            else:
                st.info("⚙️ Matching your entered skills to the most relevant job roles...")
                st_lottie(loader_anim, height=150, key="loader")

                # Progress animation
                progress_text = "🔍 Analyzing skill patterns..."
                my_bar = st.progress(0, text=progress_text)
                for percent_complete in range(100):
                    time.sleep(0.02)
                    my_bar.progress(percent_complete + 1, text=progress_text)
                time.sleep(0.3)

                # Prediction
                text = " ".join(entered_skills).lower()
                text = re.sub(r"[,/|]", " ", text)
                text = re.sub(r"\s+", " ", text).strip()

                seq = tokenizer.texts_to_sequences([text])
                pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
                raw_probs = model.predict(pad, verbose=0)[0]

                adjusted = np.exp(np.log(raw_probs + 1e-12) / temp)
                probs = adjusted / np.sum(adjusted)
                top_idx = np.argsort(probs)[-3:][::-1]
                top_roles = le.inverse_transform(top_idx)
                top_probs = probs[top_idx]

                st.success(f"🎯 Predicted Role: **{top_roles[0]}** ({top_probs[0]*100:.2f}%)")

                st.subheader("Top 3 Predictions")
                for role, p in zip(top_roles, top_probs):
                    st.write(f"**{role}**")
                    st.progress(int(p * 100))

    st.markdown('</div>', unsafe_allow_html=True)

def show_insights():
    st.markdown('<div class="header"><h1>📊 Model Insights</h1><p>Confusion Matrix & ROC Curve</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)

    try:
        im1 = Image.open("confusion_matrix.png")
        st.image(im1, caption="Confusion Matrix", use_container_width=True)
    except:
        st.warning("Confusion Matrix image not found.")

    try:
        im2 = Image.open("roc_curve.png")
        st.image(im2, caption="ROC Curve", use_container_width=True)
    except:
        st.warning("ROC Curve image not found.")
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================
# APP FLOW
# ==============================
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'show_register' not in st.session_state:
    st.session_state['show_register'] = False
if 'page' not in st.session_state:
    st.session_state['page'] = "Predict Role"

if not st.session_state['logged_in']:
    if st.session_state['show_register']:
        show_register()
    else:
        show_login()
else:
    st.sidebar.title("🔍 Navigation")
    st.sidebar.write(f"👤 {st.session_state.get('username', '')}")
    choice = st.sidebar.radio("Go to:", ["Predict Role", "Model Insights", "Logout"], index=["Predict Role", "Model Insights", "Logout"].index(st.session_state['page']))

    st.session_state['page'] = choice

    if choice == "Predict Role":
        show_predictor()
    elif choice == "Model Insights":
        show_insights()
    elif choice == "Logout":
        st.session_state['logged_in'] = False
        st.session_state['username'] = ""
        st.success("You have logged out.")
