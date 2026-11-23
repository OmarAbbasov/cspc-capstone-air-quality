import numpy as np
import pandas as pd
from src.prepare_data import replace_missing_sentinels
from src.analyze_air import compute_summary_table, fit_no2_regression


def test_replace_missing_sentinels():
    sample = pd.DataFrame({
        "Date": ["3/10/2004", "3/10/2004"],
        "NO2(GT)": [113.0, -200.0],
        "T": [13.6, -200],
    })
    cleaned = replace_missing_sentinels(sample)
    assert cleaned.loc[0, "NO2(GT)"] == 113.0
    assert np.isnan(cleaned.loc[1, "NO2(GT)"])
    assert np.isnan(cleaned.loc[1, "T"])
    assert cleaned.loc[1, "Date"] == "3/10/2004"


def test_compute_summary_table_structure():
    uci = pd.DataFrame({"NO2(GT)": [100.0, 120.0], "PT08.S4(NO2)": [1500.0, 1600.0]})
    beijing = pd.DataFrame({"NO2": [40.0, 60.0], "PM2.5": [20.0, 30.0]})
    out = compute_summary_table(uci, beijing)
    assert len(out) == 4
    assert {"dataset", "variable", "count", "mean", "std", "median"}.issubset(out.columns)


def test_fit_no2_regression_runs_on_valid_data():
    rng = np.random.default_rng(0)
    n = 50
    df = pd.DataFrame({
        "PM2.5": rng.uniform(10, 100, n),
        "PM10": rng.uniform(20, 150, n),
        "SO2": rng.uniform(2, 30, n),
        "CO": rng.uniform(200, 1500, n),
        "O3": rng.uniform(10, 120, n),
        "TEMP": rng.uniform(-5, 30, n),
        "PRES": rng.uniform(1000, 1030, n),
        "WSPM": rng.uniform(0.5, 6.0, n),
        "NO2": rng.uniform(20, 110, n),
    })
    metrics_df, coefs, y_test, y_pred = fit_no2_regression(df)
    assert metrics_df.loc[0, "n_samples"] == n
    assert len(coefs) == 8
    assert len(y_test) == len(y_pred)