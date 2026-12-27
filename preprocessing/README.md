# preprocessing/

Your existing scripts from the original project go here unchanged:

- `data_preprocessing.py`
- `explore_data.py`
- `fix_gaps.py`
- `generate_eda_reports.py`

Copy them from your current VS Code project into this folder as-is —
they already produced `mttd_features_29_clean.csv`, which is the input
this new pipeline consumes. No changes needed to them.

New in this restructure:

- `make_splits.py` — run this ONCE (or whenever the clean CSV changes)
  to generate the day-indexed train/bootstrap_test/deployment splits
  used by every experiment:

  ```
  python preprocessing/make_splits.py
  ```

  This writes `DATA/processed/train.csv`, `bootstrap_test.csv`, and
  `deployment.csv`. Run it before any `experiments/run_*.py` script.
