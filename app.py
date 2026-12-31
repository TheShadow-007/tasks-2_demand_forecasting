"""Results page. Loads the saved model; it never trains. Run train.py first."""
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

import model
ROOT = Path(__file__).parent
CODES = {"item_code": str, "location": str}

st.set_page_config(page_title="Demand forecast", layout="wide")
st.title("Four-week demand forecast")


# Loads the data and saved model, and works out the forecast once per training run.
@st.cache_data(show_spinner="Loading...")
def load(trained_at: float):
    names = ["daily_sales", "products", "locations", "festivals_holidays", "promotions"]
    data = model.prepare_data(*[pd.read_csv(ROOT / "data" / f"{n}.csv", dtype=CODES) for n in names])
    with open(ROOT / "model.pkl", "rb") as file:
        bundle = pickle.load(file)
    return data, model.make_forecast(data, bundle), pd.read_csv(ROOT / "backtest.csv")


if not (ROOT / "model.pkl").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

try:
    data, forecast, metrics = load((ROOT / "model.pkl").stat().st_mtime)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Demand history and forecast")
left, right = st.columns(2)
item = left.selectbox("Product (item_code)", sorted(forecast["item_code"].unique()))
location = right.selectbox("Warehouse (location)", sorted(forecast["location"].unique()))
st.line_chart(model.chart_table(data, forecast, item, location))
row = forecast[(forecast["item_code"] == item) & (forecast["location"] == location)]
st.dataframe(row, hide_index=True)
st.download_button("Download forecast.csv", forecast.to_csv(index=False), "forecast.csv", "text/csv")

st.subheader("Error %: simple forecast vs model")
st.dataframe(metrics, hide_index=True)

rising, falling = model.demand_trends(data)
left, right = st.columns(2)
left.subheader("Rising most")
left.dataframe(rising, hide_index=True)
right.subheader("Falling most")
right.dataframe(falling, hide_index=True)

st.subheader("Unusual jumps")
st.dataframe(model.unusual_jumps(data), hide_index=True)