# MTTD Extended

Extension of the Monitor-Train-Test-Deploy (MTTD) framework
(Nashaat et al., *Scientific Reports* 2026) with multivariate deep
learning (RF / GRU / LSTM / BiLSTM) and dynamic drift-aware retraining,
evaluated on the IBM Cloud Console telemetry dataset.

## Setup

```bash
pip install -r requirements.txt
```

Copy your existing preprocessing scripts and clean dataset into place:
- `preprocessing/data_preprocessing.py`, `explore_data.py`, `fix_gaps.py`,
  `generate_eda_reports.py` — from your current project, unchanged
- `DATA/raw/mttd_features_29_clean.csv` — your clean 38,804-row dataset

## Run order

1. **Generate the day-indexed splits** (once, or whenever raw data changes):
   ```bash
   python preprocessing/make_splits.py
   ```
   Writes `DATA/processed/train.csv`, `bootstrap_test.csv`, `deployment.csv`.

2. **Run a single horizon experiment**:
   ```bash
   python experiments/run_5min.py     # 5-minute horizon (1 step)
   python experiments/run_1hr.py      # 1-hour horizon (12 steps)
   python experiments/run_1day.py     # 1-day horizon (288 steps)
   ```
   Each writes to `results/<horizon>/`:
   - `retraining_log.csv`, `predictions.csv`, `switches.csv`, `threshold_log.csv`
   - `static_baseline_log.json` (never-retrained comparison)
   - `figures/*.png`

   Or run all three in sequence:
   ```bash
   python main.py
   ```

3. **Cross-horizon summary plots** (after all three horizons have run):
   ```bash
   python evaluation/result_summary.py
   ```
   Writes `results/summary/horizon_comparison.png` and
   `results/summary/degradation_comparison_<horizon>.png`.

## Framework fidelity

The four-phase algorithm (Monitor -> Train -> Test -> Deploy), the Score
formula (Eq. 4), and the adaptive retraining threshold (Eq. 5/6) are
reproduced exactly from the base paper. Only the model pool (RF, GRU,
LSTM, BiLSTM in place of ARIMA/RF/SVR) and the underlying dataset are
changed. See inline docstrings in `pipeline/` for the exact
correspondence to the paper's Fig. 3/4.

## Key design decisions (see project memory / dissertation notes for full rationale)

- **Split**: 28 train / 7 test / 100 deployment days (matches the
  135-day dataset exactly, mirrors the paper's small-train +
  continuous-deployment philosophy)
- **Retraining window**: sliding 28-day window (not growing), scaler
  refit at every retrain
- **Sequence window (DL models)**: 30 steps (~2.5h) — kept short since
  daily/weekly periodicity is already carried by lag/cyclical features
- **Horizons**: 5-min, 1-hour, 1-day — direct (not recursive) multi-horizon
  forecasting, one model per horizon
# Adaptive Workload Prediction Using an MTTD Framework

## Overview

This project implements an adaptive workload prediction framework for large-scale containerized cloud environments using a Monitor–Train–Test–Deploy (MTTD) approach.

The framework explores workload prediction using traditional Machine Learning and Deep Learning models, with an emphasis on adaptive model evaluation, retraining and model selection.

## Key Components

- Data preprocessing and workload preparation
- Multivariate and univariate workload prediction
- Machine Learning and Deep Learning models
- Adaptive workload monitoring
- Model evaluation and comparison
- Experimental analysis across multiple prediction horizons

## Project Structure

- `evaluation/` – Model evaluation and statistical analysis
- `experiments/` – Experimental implementations
- `models/` – Prediction models
- `notebooks/` – Jupyter notebooks
- `pipeline/` – MTTD framework implementation
- `preprocessing/` – Data preprocessing scripts
- `results/` – Experimental results and visualizations

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow/Keras
- Matplotlib
- Seaborn

## Prediction Horizons

- 5-minute
- 1-hour
- 1-day

## Research Objective

To investigate adaptive workload prediction through monitoring, model evaluation, retraining and model selection in containerized cloud environments.

## Note

The dataset is not included in this repository. Refer to the original dataset source and its associated license for access.

## Status

Academic research project – experimental development.