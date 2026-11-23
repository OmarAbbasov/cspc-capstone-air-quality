from pathlib import Path
import numpy as np
import pandas as pd


def replace_missing_sentinels(df: pd.DataFrame, sentinels=None) -> pd.DataFrame:
    """Replace sentinel values such as -200 with NaN in numeric columns."""
    if sentinels is None:
        sentinels = [-200, -200.0]
    cleaned = df.copy()
    non_numeric_cols = {"Date", "Time", "wd", "station"}
    for col in cleaned.columns:
        if col in non_numeric_cols:
            continue
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned[col] = cleaned[col].replace(sentinels, np.nan)
    return cleaned


def clean_uci_air_quality(raw_path: Path) -> pd.DataFrame:
    """Load and clean AirQualityUCI.csv."""
    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    df = df.dropna(how="all").reset_index(drop=True)
    df = replace_missing_sentinels(df)
    return df


def clean_beijing_wanshouxigong(raw_path: Path) -> pd.DataFrame:
    """Load and clean PRSA_Data_Wanshouxigong_20130301-20170228.csv."""
    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    df = df.dropna(how="all").reset_index(drop=True)
    df = replace_missing_sentinels(df)
    return df


def main() -> None:
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    uci_clean = clean_uci_air_quality(raw_dir / "AirQualityUCI.csv")
    beijing_clean = clean_beijing_wanshouxigong(
        raw_dir / "PRSA_Data_Wanshouxigong_20130301-20170228.csv"
    )

    uci_clean.to_csv(processed_dir / "uci_clean.csv", index=False)
    beijing_clean.to_csv(processed_dir / "beijing_clean.csv", index=False)
    print("Prepared data/processed/uci_clean.csv and data/processed/beijing_clean.csv")


if __name__ == "__main__":
    main()