# =============================================================================
# predict.py  —  drop this file in your src/ folder
# Usage:
#   from src.predict import run_prediction
#   result = run_prediction(ticker="AAPL", date="2020-02-27")
# =============================================================================

import os
import pickle
import numpy as np
import pandas as pd
import json

# =============================================================================
# PATHS  —  update these to match your machine
# =============================================================================
PROCESSED_PATH = r'E:\Projects\stock market\processed'
ARTIFACT_PATH  = r'E:\Projects\stock market\artifacts'

# The master CSV that has all features already built
MASTER_CSV = os.path.join(PROCESSED_PATH, "FINAL_MASTER_DATA.csv")

# =============================================================================
# FEATURE GROUP DEFINITIONS  —  must match exactly what you trained with
# =============================================================================
OWN_FEATURES = [
    'r_t','r_t1','r_t2','r_t3','r_t4','r_t5',
    'r_t_mean_5D','r_t_vol_5D','r_t_mean_20D','r_t_vol_20D',
    'r_t_mean_63D','r_t_vol_63D',
    'intraday_vol','intraday_vol_zscore20D','intraday_vol_pct20D',
    'intraday_vol_zscore63D','intraday_vol_pct63D',
    'small_gap5D','small_gap20D','small_gap63D',
    'log_volume','log_Volume_Zscore_21D','log_volume_5D_diff','log_volume_20D_diff',
    'Day_of_Week_1','Day_of_Week_2','Day_of_Week_3','Day_of_Week_4',
    'Month_2','Month_3','Month_4','Month_5','Month_6',
    'Month_7','Month_8','Month_9','Month_10','Month_11','Month_12'
]

MARKET_FEATURES = [
    'breadth_t', 'market_r_t',
    'market_volume_rollstd20D', 'market_volume_rollstd63D'
]

SECTOR_FEATURES = [
    'sec_r_t', 'beta_mkt', 'beta_sec', 'idio_resid_t'
]

ALL_FEATURES = OWN_FEATURES + MARKET_FEATURES + SECTOR_FEATURES

# Which features to show in the drivers output (most interpretable ones)
OWN_DRIVER_COLS    = ['r_t', 'r_t_mean_20D', 'r_t_vol_20D']
MARKET_DRIVER_COLS = ['market_r_t', 'breadth_t']
SECTOR_DRIVER_COLS = ['sec_r_t', 'beta_mkt', 'beta_sec', 'idio_resid_t']

# =============================================================================
# LOAD ARTIFACTS  —  loaded once at import time so repeated calls are fast
# =============================================================================
def _load(filename):
    path = os.path.join(ARTIFACT_PATH, filename)
    with open(path, "rb") as f:
        return pickle.load(f)

_scaler_trainval  = _load("scaler_trainval.pkl")
_final_models     = _load("final_models.pkl")
_ensemble_weights = _load("ensemble_weights.pkl")
_thresholds       = _load("thresholds.pkl")

# Load master data once
_master_df = pd.read_csv(MASTER_CSV, parse_dates=["Date"])

# =============================================================================
# DECISION FUNCTION
# =============================================================================
def _decision(r_hat: float) -> str:
    if r_hat >= _thresholds["buy"]:
        return "Buy"
    if r_hat <= _thresholds["sell"]:
        return "Sell"
    return "Hold"

# =============================================================================
# DRIVER EXTRACTION
# Returns the raw feature values for the key driver columns
# grouped into own / market / sector  (mirrors the PDF output exactly)
# =============================================================================
def _extract_drivers(row: pd.Series) -> dict:
    def pick(cols):
        return {c: round(float(row[c]), 4) for c in cols if c in row.index}

    return {
        "own"   : pick(OWN_DRIVER_COLS),
        "market": pick(MARKET_DRIVER_COLS),
        "sector": pick(SECTOR_DRIVER_COLS),
    }

# =============================================================================
# MAIN PREDICTION FUNCTION
# =============================================================================
def run_prediction(ticker: str, date: str) -> dict:
    """
    Parameters
    ----------
    ticker : str   e.g. "AAPL"
    date   : str   e.g. "2020-02-27"  (must exist in FINAL_MASTER_DATA.csv)

    Returns
    -------
    dict matching the project PDF output format
    """
    query_date = pd.Timestamp(date)

    # --- 1. Find the row for this date ---
    row_mask = _master_df["Date"] == query_date
    if not row_mask.any():
        raise ValueError(
            f"Date {date} not found in master data. "
            f"Available range: {_master_df['Date'].min().date()} "
            f"to {_master_df['Date'].max().date()}"
        )

    row = _master_df[row_mask].iloc[0]

    # --- 2. Build feature vector ---
    x = row[ALL_FEATURES].values.astype(float).reshape(1, -1)

    # --- 3. Scale ---
    x_scaled = _scaler_trainval.transform(x)

    # --- 4. Get each base model's prediction ---
    model_names = list(_final_models.keys())
    base_preds  = np.zeros(len(model_names))

    NEEDS_SCALE = {
        "Elastic Net": True,
        "Random Forest": False,
        "Gradient Boosting": False,
        "SVR": True,
    }

    for i, name in enumerate(model_names):
        x_input = x_scaled if NEEDS_SCALE.get(name, True) else x
        base_preds[i] = _final_models[name].predict(x_input)[0]

    # --- 5. Ensemble ---
    r_hat = float(np.dot(base_preds, _ensemble_weights))

    # --- 6. Derive next-day price ---
    today_price = float(row["Adj_Close"])
    p_hat       = round(today_price * (1 + r_hat), 2)

    # --- 7. Decision ---
    decision = _decision(r_hat)

    # --- 8. Drivers ---
    drivers = _extract_drivers(row)

    # --- 9. Assemble output ---
    return {
        "date"      : date,
        "ticker"    : ticker.upper(),
        "r_hat_next": round(r_hat, 4),
        "p_hat_next": p_hat,
        "decision"  : decision,
        "drivers"   : drivers,
    }


# =============================================================================
# COMMAND-LINE ENTRY POINT
# Run as:  python src/predict.py --date 2020-02-27 --ticker AAPL
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stock return predictor")
    parser.add_argument("--date",   required=True, help="Date in YYYY-MM-DD format")
    parser.add_argument("--ticker", required=True, help="Ticker symbol e.g. AAPL")
    args = parser.parse_args()

    result = run_prediction(ticker=args.ticker, date=args.date)
    print(json.dumps(result, indent=2))