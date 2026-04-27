"""
streamlit_app.py — Upgraded Fake Review Detector UI
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Fake Review Detector", page_icon="🕵️", layout="wide")

st.title("🕵️ Fake Review Detector v2")
st.caption("Powered by DistilBERT + Gradient Boosting Ensemble")


col1, col2 = st.columns([2, 1])

with col1:
    review = st.text_area("✍️ Enter Review Text", height=150,
                          placeholder="Paste a product review here…")
    url    = st.text_input("🔗 Or paste a product URL (optional)")

with col2:
    rating       = st.slider("⭐ Star Rating", 1.0, 5.0, 3.0, 0.5)
    verified     = st.checkbox("✅ Verified Purchase")
    review_count = st.number_input("📊 Reviewer's Total Reviews", min_value=0, value=10)
    account_age  = st.number_input("📅 Account Age (days)", min_value=0, value=180)

analyze = st.button("🔍 Analyze Review", use_container_width=True)


if analyze:
    if not review and not url:
        st.warning("Please enter a review or URL.")
    else:
        with st.spinner("Analyzing…"):
            try:
                res = requests.post("http://127.0.0.1:5000/predict", json={
                    "review":       review,
                    "url":          url,
                    "verified":     verified,
                    "review_count": review_count,
                    "account_age":  account_age,
                    "rating":       rating,
                }, timeout=60)
                data = res.json()
            except Exception as e:
                st.error(f"Could not reach API: {e}")
                st.stop()

        # ── Result banner ──
        conf = data["confidence"]
        if data.get("label") == 1:
            st.error(f"### {data['result']}")
        else:
            st.success(f"### {data['result']}")

        st.metric("Confidence", f"{conf*100:.1f}%")
        st.progress(int(conf * 100))

        # ── Confidence gauge ──
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig = px.bar(
                x=["Real", "Fake"],
                y=[round(1 - conf, 4), round(conf, 4)],
                color=["Real", "Fake"],
                color_discrete_map={"Real": "#2ecc71", "Fake": "#e74c3c"},
                labels={"x": "Class", "y": "Probability"},
                title="Prediction Probabilities"
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col_g2:
            st.subheader("🔎 Reasons")
            for r in data.get("reasons", []):
                st.write(f"• {r}")

        if url and data.get("review_used"):
            with st.expander("📄 Review text extracted from URL"):
                st.write(data["review_used"])


st.divider()
st.subheader("📈 Prediction Dashboard")

try:
    df = pd.read_csv("history.csv")

    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Total Analyzed", len(df))
    col_d2.metric("Fake Detected",  (df["result"].str.contains("Fake")).sum())
    col_d3.metric("Genuine",        (df["result"].str.contains("Genuine")).sum())

    fig2 = px.pie(df, names="result", title="Fake vs Genuine Distribution",
                  color_discrete_sequence=["#2ecc71", "#e74c3c"])
    fig2.update_traces(textinfo="percent+label")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🕒 Recent Predictions")
    st.dataframe(df.tail(10)[["review", "result", "confidence"]]
                   .rename(columns={"review": "Review (truncated)"}),
                 use_container_width=True)
except FileNotFoundError:
    st.info("No predictions yet. Analyze a review above to get started!")
