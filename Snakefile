rule all:
    input:
        "results/summary_stats.csv",
        "results/hypothesis_tests.csv",
        "results/model_metrics.csv",
        "results/no2_comparison.png",
        "results/no2_prediction.png"

rule prepare_data:
    input:
        "data/raw/AirQualityUCI.csv",
        "data/raw/PRSA_Data_Wanshouxigong_20130301-20170228.csv",
        "src/prepare_data.py"
    output:
        "data/processed/uci_clean.csv",
        "data/processed/beijing_clean.csv"
    shell:
        "python src/prepare_data.py"

rule analyze:
    input:
        "data/processed/uci_clean.csv",
        "data/processed/beijing_clean.csv",
        "src/analyze_air.py"
    output:
        "results/summary_stats.csv",
        "results/hypothesis_tests.csv",
        "results/model_metrics.csv",
        "results/no2_comparison.png",
        "results/no2_prediction.png"
    shell:
        "python src/analyze_air.py"