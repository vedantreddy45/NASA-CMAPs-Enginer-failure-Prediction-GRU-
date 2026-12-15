import os

import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="Aero Predictive maintanance",
    page_icon="✈️",

    layout= "wide"
)

with open(ROOT/"artifacts/preprocessing_config.json") as f:
    config = json.load(f)


with open(ROOT / "artifacts/model_config.json") as f:
    model_config = json.load(f)

st.title("✈️ Aero Predictive Maintenance")
st.caption("NASA C_MAPSS | FD001 | GRU Model")

## API conncetivity

try:
    health = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    online =(
        health.status_code==200
        and health.json().get("model_loaded", False)
    )

except (requests.RequestException, ValueError):
    online = False

if online:
    st.sidebar.success("API Online")

else: 
    st.sidebar.error("API OFFline")

## load dataset

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1,4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

source = st.sidebar.radio(
    "Data source",
    ["NASA Test Dataset", "Upload CSV"]
)
if source == "NASA Test Dataset":

    df = pd.read_csv(
        ROOT / "data/raw/CMaps/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

else:

    uploaded_file = st.sidebar.file_uploader(
        "Upload sensor data",
        type=["csv"]
    )

    if uploaded_file is None:
       st.info("Upload a CSV file to continue.")
       st.stop()

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Invalid CSV: {e}")
        st.stop()

# Validate data

required_cols = ["cycle"] + config["feature_cols"]

missing = [
    col for col in required_cols
    if col not in df.columns
]    

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

if df.empty:
    st.error("Dataset is empty.")
    st.stop()


if "engine_id" not in df.columns:
    df["engine_id"] = 1

engine_id = st.sidebar.selectbox(
    "Select Engine",
    sorted(df["engine_id"].dropna().unique())
)


engine_data = df[
    df["engine_id"] == engine_id
].sort_values("cycle")

# Prediction

st.subheader(f"Engine {engine_id} — Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Operating Cycle",
    int(engine_data["cycle"].max())
)

col2.metric(
    "Model",
    model_config["model_name"]
)

col3.metric(
    "Test RMSE",
    f"{model_config['test_metrics']['RMSE']:.2f}"
)

if st.button(
    "Predict Remaining Useful Life",
    type="primary",
    disabled=not online):
    records = engine_data.tail(
        config["sequence_length"]
    )

    payload = {
        "records": records[
            ["cycle"] + config["feature_cols"]
        ].to_dict(orient="records")
    }

    try:
        with st.spinner("Analyzing engine condition..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=30
            )

            if response.status_code == 200:

              result = response.json()
              rul = result["predicted_rul"]

              c1, c2 = st.columns(2)

              c1.metric(
                "Remaining Useful Life",
                f"{rul:.2f} cycles"
               )

              if rul <= 30:
                c2.error("Critical")
              elif rul <= 70:
                c2.warning("Maintenance Warning")
              else:
                c2.success("Normal")


                st.caption(
                "Illustrative maintenance thresholds. "
                "Not certified for real aircraft operations."
            )

            else:
              st.error(response.text)

    except (requests.RequestException, ValueError) as e:
        st.error(f"Prediction failed: {e}")

# Sensor visualization

st.divider()
st.subheader("Sensor Monitoring")

sensor_options = [
    col for col in config["feature_cols"]
    if col.startswith("sensor_")
]

selected_sensors = st.multiselect(
    "Select sensors",
    sensor_options,
    default=["sensor_2", "sensor_4", "sensor_7"]
)

if selected_sensors:

    fig = px.line(
        engine_data,
        x="cycle",
        y=selected_sensors,
        title="Sensor readings over operating cycles",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# Model comparison

st.divider()
st.subheader("Model Performance Comparison")

comparison = pd.read_csv(
    ROOT / "artifacts/model_comparison_FD001.csv"
)

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

if "Model" in comparison.columns:

    fig = px.bar(
        comparison,
        x="Model",
        y="RMSE",
        color="Model",
        title="Test RMSE — Lower is better",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# Raw sensor data

with st.expander("View Engine Sensor Data"):

    st.dataframe(
        engine_data,
        use_container_width=True
    )

st.divider()
st.caption(
    "NASA C-MAPSS Predictive Maintenance | "
    "PyTorch · GRU · FastAPI · Streamlit"
)

    