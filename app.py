import numpy as np
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Keystroke Authentication", page_icon="⌨️")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("keystroke_ann.keras")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, scaler, le

@st.cache_data
def load_data():
    return pd.read_csv("DSL-StrongPasswordData.csv")

model, scaler, le = load_artifacts()
df = load_data()
feature_cols = [c for c in df.columns if c not in ("subject", "sessionIndex", "rep")]

st.title("⌨️ Keystroke Dynamics Authentication")
st.write("The ANN checks **how** a password was typed (hold times and key-to-key timings), not just what was typed.")

# ---- Sidebar controls ----
st.sidebar.header("Login settings")
claimed = st.sidebar.selectbox("Claimed user (who is logging in?)", list(le.classes_))
attempt_type = st.sidebar.radio(
    "Who is actually typing?",
    ["Genuine user (same person)", "Impostor (a different person)"]
)
threshold = st.sidebar.slider(
    "Acceptance threshold", 0.10, 0.95, 0.50, 0.05,
    help="Higher = stricter. Fewer impostors accepted, but more genuine users rejected."
)

# ---- Pick a sample and verify ----
if st.button("⌨️ Simulate login attempt", type="primary"):
    if attempt_type.startswith("Genuine"):
        pool = df[df["subject"] == claimed]
    else:
        pool = df[df["subject"] != claimed]

    row = pool.sample(1).iloc[0]
    actual_user = row["subject"]

    x = scaler.transform(row[feature_cols].values.astype(float).reshape(1, -1))
    probs = model.predict(x, verbose=0)[0]

    claimed_idx = list(le.classes_).index(claimed)
    score = float(probs[claimed_idx])
    accepted = score >= threshold

    st.subheader("Result")
    if accepted:
        st.success(f"✅ GENUINE: access granted (match score {score*100:.1f}%)")
    else:
        st.error(f"🚫 IMPOSTOR: access denied (match score {score*100:.1f}%)")

    st.caption(f"Claimed user: **{claimed}**  |  Actual typist: **{actual_user}**")

    if accepted and actual_user != claimed:
        st.warning("False Accept: an impostor got in. Try raising the threshold.")
    elif (not accepted) and actual_user == claimed:
        st.warning("False Reject: the real user was blocked. Try lowering the threshold.")

    # Top 5 predicted users
    top = np.argsort(probs)[::-1][:5]
    chart_df = pd.DataFrame({
        "user": le.inverse_transform(top),
        "probability": probs[top]
    }).set_index("user")
    st.write("**Model's top 5 guesses**")
    st.bar_chart(chart_df)

    with st.expander("Show the 31 timing features used"):
        st.dataframe(row[feature_cols].to_frame("seconds"))
else:
    st.info("Choose a user and attempt type in the sidebar, then press **Simulate login attempt**.")