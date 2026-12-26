"""EnergyPulse dashboard.  Run with:  python -m streamlit run app.py"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="EnergyPulse", layout="wide")
st.title("EnergyPulse by Aashutosh Tandon")
st.write("Can free public data tell us if the oil price will rise tomorrow?")

# ---------- 1. Load the prices ----------
prices = pd.read_csv(ROOT / "data" / "raw_prices.csv", parse_dates=["period"])
prices = prices.rename(columns={
    "period": "Date",
    "Europe Brent Spot Price FOB (Dollars per Barrel)": "Brent",
    "Cushing, OK WTI Spot Price FOB (Dollars per Barrel)": "WTI",
    "Henry Hub Natural Gas Spot Price (Dollars per Million Btu)": "Natural gas",
}).set_index("Date")

# ---------- 2. Latest prices, compared with the day before ----------
st.header("Latest prices")
st.caption(f"{len(prices):,} days of data, up to {prices.index[-1]:%d %B %Y}. Source: US EIA.")

today, yesterday = prices.iloc[-1], prices.iloc[-2]
names = {"Brent": "Brent (international oil)", "WTI": "WTI (US oil)", "Natural gas": "US natural gas"}
for box, (column, label) in zip(st.columns(3), names.items()):
    change = today[column] - yesterday[column]
    box.metric(label, f"${today[column]:.2f}", f"{change:+.2f} since previous day")

# ---------- 3. Price chart ----------
st.header("Oil price history")
first, last = prices.index.year.min(), prices.index.year.max()
start, end = st.slider("Years to show", first, last, (first, last))
in_range = (prices.index.year >= start) & (prices.index.year <= end)
st.line_chart(prices.loc[in_range, ["Brent", "WTI"]], y_label="US dollars per barrel")

# ---------- 4. Model results, read from the saved report files ----------
st.header("Can the model predict tomorrow?")


def load_report(name):
    with open(ROOT / "reports" / name) as f:
        return json.load(f)


with_us = load_report("lstm_results_v1.json")
without_us = load_report("lstm_results_v2_no_wti.json")

for box, (label, score) in zip(st.columns(3), [
    ("Always guess 'up'", with_us["baseline_accuracy"]),
    ("Model, with US oil prices", with_us["lstm_accuracy"]),
    ("Model, without US oil prices", without_us["lstm_accuracy"]),
]):
    box.metric(label, f"{score:.0%}")
st.caption(f"Share of {with_us['test_days']:,} test days guessed correctly. The model never saw these days in training.")

# ---------- 5. The model's real guesses, one row per test day ----------
guesses = pd.read_csv(ROOT / "reports" / "predictions_v1.csv", parse_dates=["date"])
right = guesses["model_right"].sum()
always_up_right = (guesses["what_happened"] == "Up").sum()

st.subheader("Where the 54% comes from")
st.write(
    f"The model guessed right on **{right} of {len(guesses):,} days**. "
    f"Always saying 'up' would be right on **{always_up_right}**. "
    f"That is a lead of {right - always_up_right} days."
)

# Running lead: +1 when only the model is right, -1 when only "always up" is right
lead = guesses["model_right"].astype(int) - (guesses["what_happened"] == "Up").astype(int)
chart = pd.DataFrame({"Date": guesses["date"], "Days ahead": lead.cumsum()})
st.line_chart(chart, x="Date", y="Days ahead")

st.subheader("The 20 most recent guesses")
recent = guesses.tail(20).iloc[::-1]
st.write(f"Right on {recent['model_right'].sum()} of these 20 days.")
st.dataframe(pd.DataFrame({
    "Date": recent["date"].dt.strftime("%d %b %Y"),
    "Brent price": recent["brent_price"].map("${:.2f}".format),
    "Model's guess for next day": recent["model_guess"],
    "What happened next day": recent["what_happened"],
    "Result": recent["model_right"].map({True: "✅ Right", False: "❌ Wrong"}),
}), hide_index=True)

st.info(
    "**Finding:** the model's small lead disappears without US oil prices. "
    "They may be recorded later in the day, so they could already contain tomorrow's Brent news. "
    "This is not a proven way to predict oil, and not trading advice."
)
