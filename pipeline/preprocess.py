"""
preprocess.py - EnergyPulse feature engineering stage.

Reads the raw daily price file produced by fetch_data.py, cleans it, builds
model-ready features for Brent, WTI and Henry Hub, adds the prediction target
(does Brent close higher tomorrow?), and saves everything to
data/processed_prices.csv for lstm_train.py to use.

Pipeline position:  fetch_data.py  ->  preprocess.py  ->  lstm_train.py

Run from anywhere:  python pipeline/preprocess.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths - anchored to the project root, not to the terminal's working folder.
# This file lives in energypulse/pipeline/, so the project root is one level up.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw_prices.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed_prices.csv"

# Long EIA column names -> short names that are easy to type and read.
COLUMN_MAP = {
    "Europe Brent Spot Price FOB (Dollars per Barrel)": "brent",
    "Cushing, OK WTI Spot Price FOB (Dollars per Barrel)": "wti",
    "Henry Hub Natural Gas Spot Price (Dollars per Million Btu)": "henry_hub",
}
COMMODITIES = list(COLUMN_MAP.values())

# Feature settings. The data is daily, so every window is in trading days.
SHORT_WINDOW = 5     # ~1 trading week
LONG_WINDOW = 22     # ~1 trading month
RSI_WINDOW = 14      # the standard RSI lookback
RETURN_CLIP = 0.5    # cap one-day returns at +/-50% (see docs for why)

# What the model will eventually try to predict.
TARGET_COMMODITY = "brent"
TARGET_COLUMN = "target_brent_up"


# ---------------------------------------------------------------------------
# Step 1 - Load
# ---------------------------------------------------------------------------
def load_raw_prices(path: Path) -> pd.DataFrame:
    """Load raw_prices.csv, failing loudly with a useful message if something is wrong."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run fetch_data.py first and check where it saves its output."
        )
    if path.stat().st_size == 0:
        raise ValueError(
            f"{path} exists but is empty (0 bytes). fetch_data.py is probably saving "
            "somewhere else - print its resolved save path and compare it with this one."
        )

    df = pd.read_csv(path, parse_dates=["period"])

    missing = [col for col in COLUMN_MAP if col not in df.columns]
    if missing:
        raise KeyError(
            f"raw_prices.csv is missing expected columns: {missing}. "
            f"Columns found: {list(df.columns)}"
        )

    # Rename to short names and keep only the columns this stage needs.
    return df.rename(columns=COLUMN_MAP)[["period"] + COMMODITIES]


# ---------------------------------------------------------------------------
# Step 2 - Clean
# ---------------------------------------------------------------------------
def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by date, remove duplicate dates, force numbers, and fix impossible prices."""
    df = df.sort_values("period").drop_duplicates(subset="period").reset_index(drop=True)

    for col in COMMODITIES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Percentage-based features break on zero or negative prices. WTI really did
    # settle below zero on 20 April 2020 - a genuine event, but one that turns every
    # percentage calculation around it into nonsense. Those days get the previous
    # day's price instead, and the script tells you exactly which days were touched.
    for col in COMMODITIES:
        bad = df[col] <= 0
        if bad.any():
            dates = [d.date().isoformat() for d in df.loc[bad, "period"]]
            print(f"[clean] {col}: {int(bad.sum())} non-positive price(s) on {dates} "
                  "-> replaced with the previous day's price")
            df.loc[bad, col] = np.nan

    df[COMMODITIES] = df[COMMODITIES].ffill()

    before = len(df)
    df = df.dropna(subset=COMMODITIES).reset_index(drop=True)
    if len(df) != before:
        print(f"[clean] dropped {before - len(df)} row(s) that still had missing prices")

    return df


# ---------------------------------------------------------------------------
# Step 3 - Features
# ---------------------------------------------------------------------------
def pct_return(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Percentage change over `periods` days. Same maths as pandas' pct_change()."""
    return prices / prices.shift(periods) - 1


def compute_rsi(prices: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing), on a 0-100 scale."""
    change = prices.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    relative_strength = avg_gain / avg_loss
    return 100 - (100 / (1 + relative_strength))


def add_commodity_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add return, trend, volatility and momentum features for every commodity."""
    clip_counts = {}

    for col in COMMODITIES:
        price = df[col]

        # One-day returns, with freak moves capped so a single day can't dominate.
        ret_1d = pct_return(price, 1)
        clip_counts[col] = int((ret_1d.abs() > RETURN_CLIP).sum())
        ret_1d = ret_1d.clip(-RETURN_CLIP, RETURN_CLIP)

        df[f"{col}_ret_1d"] = ret_1d
        df[f"{col}_ret_{SHORT_WINDOW}d"] = pct_return(price, SHORT_WINDOW)
        df[f"{col}_ret_{LONG_WINDOW}d"] = pct_return(price, LONG_WINDOW)

        # Price relative to its moving average: +0.03 means "3% above its recent average".
        df[f"{col}_ma{SHORT_WINDOW}_ratio"] = price / price.rolling(SHORT_WINDOW).mean() - 1
        df[f"{col}_ma{LONG_WINDOW}_ratio"] = price / price.rolling(LONG_WINDOW).mean() - 1

        # How jumpy the market has been over the last month.
        df[f"{col}_vol_{LONG_WINDOW}d"] = ret_1d.rolling(LONG_WINDOW).std()

        # Momentum: has it mostly been going up or down over the last two weeks?
        df[f"{col}_rsi_{RSI_WINDOW}"] = compute_rsi(price, RSI_WINDOW)

    # Cross-market feature: the gap between the two crude benchmarks, in $/barrel.
    df["brent_wti_spread"] = df["brent"] - df["wti"]

    return df, clip_counts


# ---------------------------------------------------------------------------
# Step 4 - Target
# ---------------------------------------------------------------------------
def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """1 if Brent closes higher on the next trading day, 0 if flat or lower."""
    next_price = df[TARGET_COMMODITY].shift(-1)
    df[TARGET_COLUMN] = (next_price > df[TARGET_COMMODITY]).astype(float)
    # The last row has no "tomorrow" yet, so it can't have a label.
    df.loc[next_price.isna(), TARGET_COLUMN] = np.nan
    return df


# ---------------------------------------------------------------------------
# Run the whole stage
# ---------------------------------------------------------------------------
def main() -> None:
    raw = load_raw_prices(RAW_PATH)
    print(f"[load] {len(raw)} rows, {raw['period'].min().date()} -> {raw['period'].max().date()}")

    df = clean_prices(raw)
    df, clip_counts = add_commodity_features(df)
    df = add_target(df)

    # Rolling windows need history, so the first ~22 rows can't be fully calculated,
    # and the final row has no target. Both are expected - drop them.
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"[features] dropped {before - len(df)} warm-up/last rows "
          f"(expected about {LONG_WINDOW + 1})")
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    for col, count in clip_counts.items():
        print(f"[features] {col}: {count} one-day return(s) beyond +/-{RETURN_CLIP:.0%} were capped")

    up_share = df[TARGET_COLUMN].mean()
    baseline = max(up_share, 1 - up_share)
    print(f"[target] Brent closed higher the next day {up_share:.1%} of the time "
          f"-> a model has to beat {baseline:.1%} (not 50%) to be worth anything")

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"[save] {len(df)} rows x {df.shape[1]} columns -> {PROCESSED_PATH}")
    print(f"[save] date range {df['period'].min().date()} -> {df['period'].max().date()}")


if __name__ == "__main__":
    main()
