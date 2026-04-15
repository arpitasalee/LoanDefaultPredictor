# CreditSmart v5.1 — Streamlit Dashboard (Minimal, Stable Logging)
# ---------------------------------------------------------------
# Run with:
#   streamlit run app.py

import streamlit as st
import pandas as pd
import subprocess
import os
from pathlib import Path

st.set_page_config(page_title="CreditSmart Risk Modeling", layout="wide")
ARTIFACTS = Path("artifacts")

st.title("CreditSmart: Credit Risk Modeling Dashboard")
st.caption("Predictive modeling, ensemble learning, and explainability for loan risk assessment")

# Sidebar — Upload
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Select a CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)
    with open("uploaded_data.csv", "wb") as f:
        f.write(uploaded_file.getbuffer())
else:
    st.info("Upload a CSV file containing 'not.fully.paid' as the target column.")
    st.stop()

# Sidebar — Control
st.sidebar.header("Run Analysis")
run_button = st.sidebar.button("Execute Model Pipeline")

if run_button:
    st.write("Running CreditSmart analysis... please wait.")
    st.divider()

    ARTIFACTS.mkdir(exist_ok=True)

    cmd = [os.sys.executable, "v4_3.py", "--data", "uploaded_data.csv"]
    st.write("**Command:**", " ".join(cmd))
    st.write("")

    # Run process and show logs live
    process = subprocess.Popen(
        cmd,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    logs_placeholder = st.empty()
    logs = ""

    for line in process.stdout:
        logs += line
        logs_placeholder.text_area("Execution Log", logs, height=300)

    process.wait()
    exit_code = process.returncode

    if exit_code != 0:
        st.error("Model execution failed. See the Execution Log above for details.")
        st.stop()

    st.success("Model execution completed successfully.")
    st.divider()

    # Metrics
    metrics_path = ARTIFACTS / "metrics_table.csv"
    if metrics_path.exists():
        st.subheader("Model Performance Summary")
        metrics_df = pd.read_csv(metrics_path)
        st.dataframe(metrics_df, use_container_width=True)

    # Visuals — Model Performance
    st.subheader("Model Diagnostics")
    perf_cols = st.columns(3)
    plot_files = {
        "roc_curve.png": "ROC Curve",
        "pr_curve.png": "Precision-Recall Curve",
        "confusion_matrix.png": "Confusion Matrix"
    }

    for i, (file, title) in enumerate(plot_files.items()):
        path = ARTIFACTS / file
        if path.exists():
            perf_cols[i].image(str(path), caption=title, use_column_width=True)

    # Explainability
    st.subheader("Feature Importance and Explainability")
    exp_cols = st.columns(2)
    explain_files = ["shap_summary.png", "shap_beeswarm.png", "pfi_importance.png"]

    for i, f in enumerate(explain_files):
        path = ARTIFACTS / f
        if path.exists():
            exp_cols[i % 2].image(str(path), caption=f.replace("_", " ").replace(".png", ""), use_column_width=True)

    # Download
    if metrics_path.exists():
        with open(metrics_path, "rb") as f:
            st.download_button(
                label="Download Results (CSV)",
                data=f,
                file_name="CreditSmart_Results.csv",
                mime="text/csv"
            )
