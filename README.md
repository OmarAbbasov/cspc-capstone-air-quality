# Atmospheric NO2 Dynamics and Multi-Pollutant Modeling

Capstone group project. This repository contains a reproducible pipeline that studies nitrogen dioxide (NO2) using two air-quality datasets. The whole workflow is automated with Snakemake, so all tables and figures can be regenerated from the raw data with one command.

## Research Questions

1. Does the low-cost sensor response `PT08.S4(NO2)` correlate with the reference NO2 measurement `NO2(GT)` in the UCI dataset?
2. Is NO2 in Beijing different during rush hours (07-09 and 17-20) than at other hours?
3. How well can NO2 in Beijing be predicted by a linear regression using other pollutants and weather variables?

## Datasets

- **UCI Air Quality** - `data/raw/AirQualityUCI.csv`
- **Beijing Multi-Site Air Quality, Wanshouxigong station** - `data/raw/PRSA_Data_Wanshouxigong_20130301-20170228.csv`

Missing values in the raw data are marked as `-200`. The preparation step replaces them with `NaN`.

## Repository Structure

```text
.
├── README.md
├── environment.yml        Conda environment
├── Snakefile              Snakemake workflow
├── LICENSE
├── .gitignore
├── data/
│   ├── raw/               Original CSV files
│   └── processed/         Cleaned CSV files (created by prepare_data.py)
├── src/
│   ├── prepare_data.py    Step 1: data cleaning
│   └── analyze_air.py     Step 2: statistics, regression and figures
├── tests/
│   └── test_air_pipeline.py   Unit tests (pytest)
└── results/               Generated tables and figures
```

## How the Pipeline Works

1. `src/prepare_data.py` reads the two raw CSV files, removes empty columns and rows, replaces `-200` with `NaN`, and saves `data/processed/uci_clean.csv` and `data/processed/beijing_clean.csv`.
2. `src/analyze_air.py` reads the cleaned files and creates all results in `results/`.

## Methods

- **Descriptive statistics:** count, mean, standard deviation and median for the key pollutants in both datasets.
- **Welch t-test:** compares Beijing NO2 during rush hours (7, 8, 9, 17, 18, 19, 20) with all other hours.
- **Pearson correlation:** between the UCI sensor `PT08.S4(NO2)` and the reference `NO2(GT)`.
- **Linear regression:** predicts Beijing NO2 from `PM2.5`, `PM10`, `SO2`, `CO`, `O3`, `TEMP`, `PRES` and `WSPM`. Rows with missing values are removed. The data are split randomly into 80% training and 20% test (`random_state=42`). The model is evaluated with RMSE, MAE and R2 on the test set.

## Results

All results are saved in `results/` after running the workflow:

| File | Content |
|---|---|
| `summary_stats.csv` | Descriptive statistics for both datasets |
| `hypothesis_tests.csv` | Welch t-test and Pearson correlation results |
| `model_metrics.csv` | Regression metrics on the test set (RMSE, MAE, R2) |
| `no2_comparison.png` | Boxplot of NO2 in rush hours vs. other hours |
| `no2_prediction.png` | Observed vs. predicted NO2 and regression coefficients |

In `hypothesis_tests.csv`, the first row is the t-test (group means are NO2 in rush hours and in other hours). The second row is the Pearson correlation (the means are for the sensor and the reference NO2, and `statistic` is the correlation coefficient r).

## Setup and Reproduction

Run all commands from the root of the repository.

```bash
conda env create -f environment.yml
conda activate cspc-capstone
pytest
snakemake --cores 1
```

To run the steps without Snakemake:

```bash
python src/prepare_data.py
python src/analyze_air.py
```

To force a full re-run:

```bash
snakemake --cores 1 --forceall
```

## Tests

`tests/test_air_pipeline.py` contains three tests:

- `-200` values are replaced with `NaN` and other values are unchanged.
- The summary table has the expected rows and columns.
- The regression runs on synthetic data and returns the expected number of samples and coefficients.

## Troubleshooting

- **`FileNotFoundError`:** run the commands from the repository root and check that the raw CSV files are in `data/raw/`.
- **`ModuleNotFoundError: No module named 'src'`:** run `pytest` from the repository root.
- **Error about `tick_labels` in `boxplot`:** matplotlib is older than 3.9. Recreate the environment from `environment.yml`.

## Limitations

- The train/test split is random, but the data are hourly time series, so neighboring hours are correlated and test scores may be optimistic.
- Rows with missing values are dropped, not imputed.
- Rush hours are a fixed time window and do not separate weekdays from weekends.
- The results come from one station in Beijing and one device in the UCI dataset, so they may not generalize to other places.

## License

See the [LICENSE](LICENSE) file.