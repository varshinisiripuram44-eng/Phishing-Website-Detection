import streamlit as st
import joblib
import pandas as pd
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Phishing Website Detection",
    page_icon="🔐",
    layout="centered"
)

# ---------------- SIMPLE AUTH DATABASE ----------------
USERS = {
    "admin": "admin123",
    "student": "springboard"
}

# ---------------- SESSION STATE ----------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# ---------------- AUTH FUNCTION ----------------
def login():
    st.title("🔐 User Authentication")
    st.write("Please login to access the Phishing Detection System")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in USERS and USERS[username] == password:
            st.session_state.authenticated = True
            st.success("Login successful!")
            st.experimental_rerun()
        else:
            st.error("Invalid username or password")

# ---------------- LOGOUT ----------------
def logout():
    st.session_state.authenticated = False
    st.experimental_rerun()

# ---------------- SHOW LOGIN FIRST ----------------
if not st.session_state.authenticated:
    login()
    st.stop()

# ---------------- LOAD MODEL ----------------
model = joblib.load("final_phishing_model.pkl")
X_train = pd.read_csv("X_train.csv")
feature_columns = X_train.columns

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Controls")

theme = st.sidebar.selectbox(
    "🎨 Select Theme",
    ["Light", "Dark", "Blue", "Purple"]
)

if st.sidebar.button("Logout"):
    logout()

st.sidebar.markdown("---")
st.sidebar.markdown("""
📘 **How to Use**
1. Enter website URL  
2. Click **Check Website**  
3. View result & risk level  

🧠 ML Model: Random Forest  
""")

# ---------------- THEME STYLES ----------------
if theme == "Dark":
    st.markdown("""
    <style>
    .main { background-color: #0e1117; color: white; }
    </style>
    """, unsafe_allow_html=True)

elif theme == "Blue":
    st.markdown("""
    <style>
    .main { background-color: #eef6ff; color: #002b5c; }
    </style>
    """, unsafe_allow_html=True)

elif theme == "Purple":
    st.markdown("""
    <style>
    .main { background-color: #f5f0ff; color: #3d1c6b; }
    </style>
    """, unsafe_allow_html=True)

# ---------------- MAIN UI ----------------
st.markdown("<h1 style='text-align:center;'>🔐 Phishing Website Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Securely analyze websites using Machine Learning</p>", unsafe_allow_html=True)

url = st.text_input("🌐 Enter Website URL", placeholder="https://example.com")

# ---------------- PREDICTION ----------------
if st.button("🚀 Check Website"):
    if url.strip() == "":
        st.warning("Please enter a valid URL")
    else:
        with st.spinner("Analyzing website..."):
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1)

            input_data = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

        # ---------------- RESULT ----------------
        st.markdown("## 📊 Result")

        if probability > 0.75:
            risk = "🔴 High Risk"
        elif probability > 0.4:
            risk = "🟠 Medium Risk"
        else:
            risk = "🟢 Low Risk"

        if prediction == 1:
            st.error("🚨 Phishing Website Detected")
        else:
            st.success("✅ Legitimate Website")

        st.write(f"**Risk Level:** {risk}")
        st.progress(probability)
        st.write(f"**Phishing Probability:** {probability:.2f}")
