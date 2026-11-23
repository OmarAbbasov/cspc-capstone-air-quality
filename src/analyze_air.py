from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_summary_table(uci_df: pd.DataFrame, beijing_df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for key air pollutants in both datasets."""
    rows = []

    for col in ["NO2(GT)", "PT08.S4(NO2)", "CO(GT)", "C6H6(GT)"]:
        if col in uci_df.columns:
            s = uci_df[col].dropna()
            rows.append({
                "dataset": "AirQualityUCI",
                "variable": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(float(s.median()), 3),
            })

    for col in ["NO2", "PM2.5", "PM10", "SO2", "CO", "O3"]:
        if col in beijing_df.columns:
            s = beijing_df[col].dropna()
            rows.append({
                "dataset": "Beijing_Wanshouxigong",
                "variable": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(float(s.median()), 3),
            })

    return pd.DataFrame(rows)


def run_statistical_tests(uci_df: pd.DataFrame, beijing_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Run Welch t-test (rush vs off-peak NO2) and Pearson correlation (UCI sensor vs reference)."""
    rush_hours = {7, 8, 9, 17, 18, 19, 20}
    sub_b = beijing_df[["hour", "NO2"]].dropna()
    no2_rush = sub_b[sub_b["hour"].isin(rush_hours)]["NO2"]
    no2_other = sub_b[~sub_b["hour"].isin(rush_hours)]["NO2"]

    t_stat, p_val = stats.ttest_ind(no2_rush, no2_other, equal_var=False)

    sub_u = uci_df[["NO2(GT)", "PT08.S4(NO2)"]].dropna()
    r_val, r_pval = stats.pearsonr(sub_u["PT08.S4(NO2)"], sub_u["NO2(GT)"])

    stats_df = pd.DataFrame([
        {
            "test": "Welch_t_test_Beijing_NO2_rush_vs_other",
            "group1_mean": round(float(no2_rush.mean()), 3),
            "group2_mean": round(float(no2_other.mean()), 3),
            "statistic": round(float(t_stat), 4),
            "p_value": float(p_val),
        },
        {
            "test": "Pearson_r_UCI_PT08S4_vs_NO2GT",
            "group1_mean": round(float(sub_u["PT08.S4(NO2)"].mean()), 3),
            "group2_mean": round(float(sub_u["NO2(GT)"].mean()), 3),
            "statistic": round(float(r_val), 4),
            "p_value": float(r_pval),
        },
    ])

    return stats_df, no2_rush, no2_other


def fit_no2_regression(beijing_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """Train Linear Regression to predict NO2 from co-pollutants and meteorological variables."""
    features = ["PM2.5", "PM10", "SO2", "CO", "O3", "TEMP", "PRES", "WSPM"]
    target = "NO2"
    clean_df = beijing_df[features + [target]].dropna()

    X = clean_df[features]
    y = clean_df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics_df = pd.DataFrame([{
        "model": "LinearRegression_Beijing_NO2",
        "n_samples": int(len(clean_df)),
        "test_rmse": round(rmse, 3),
        "test_mae": round(mae, 3),
        "test_r2": round(r2, 4),
    }])

    coefs = pd.Series(model.coef_, index=features).sort_values()
    return metrics_df, coefs, y_test.to_numpy(), y_pred


def save_figures(
    no2_rush: pd.Series,
    no2_other: pd.Series,
    coefs: pd.Series,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    results_dir: Path,
) -> None:
    """Generate and save figures for the scientific paper."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(
        [no2_rush, no2_other],
        tick_labels=["Rush Hours (7-9, 17-20)", "Other Hours"],
        showfliers=False,
    )
    ax.set_ylabel("NO2 Concentration (ug/m3)")
    ax.set_title("Beijing NO2 Distribution: Rush Hours vs. Off-Peak")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(results_dir / "no2_comparison.png", dpi=200)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    n_plot = min(1500, len(y_test))
    ax1.scatter(y_test[:n_plot], y_pred[:n_plot], alpha=0.35, s=12)
    upper = max(float(np.max(y_test[:n_plot])), float(np.max(y_pred[:n_plot])))
    ax1.plot([0, upper], [0, upper], color="red", linestyle="--", label="1:1 Reference")
    ax1.set_xlabel("Observed NO2 (ug/m3)")
    ax1.set_ylabel("Predicted NO2 (ug/m3)")
    ax1.set_title("Linear Regression: Observed vs. Predicted NO2")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    coefs.plot(kind="barh", ax=ax2)
    ax2.set_xlabel("Linear Regression Coefficient")
    ax2.set_title("Feature Weights for NO2 Prediction")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(results_dir / "no2_prediction.png", dpi=200)
    plt.close()


def main() -> None:
    processed_dir = Path("data/processed")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    uci_df = pd.read_csv(processed_dir / "uci_clean.csv")
    beijing_df = pd.read_csv(processed_dir / "beijing_clean.csv")

    summary_df = compute_summary_table(uci_df, beijing_df)
    summary_df.to_csv(results_dir / "summary_stats.csv", index=False)

    stats_df, no2_rush, no2_other = run_statistical_tests(uci_df, beijing_df)
    stats_df.to_csv(results_dir / "hypothesis_tests.csv", index=False)

    metrics_df, coefs, y_test, y_pred = fit_no2_regression(beijing_df)
    metrics_df.to_csv(results_dir / "model_metrics.csv", index=False)

    save_figures(no2_rush, no2_other, coefs, y_test, y_pred, results_dir)
    print("Analysis complete. Generated tables and plots in results/.")


if __name__ == "__main__":
    main()