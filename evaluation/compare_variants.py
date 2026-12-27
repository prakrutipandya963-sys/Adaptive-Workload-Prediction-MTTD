"""
Univariate vs multivariate comparison — run AFTER both `python main.py`
(writes results/multivariate/...) and `python main_univariate.py`
(writes results/univariate/...) have completed.

For each horizon, compares the two variants' adaptive-deployment
retraining_log.csv on:
  - mean / median deployment Score (lower = better; Eq.4 of base paper)
  - worst single-cycle Score
  - number of retrain events triggered
  - per-model win counts (which model was "active" most often)
  - a paired t-test on per-day scores (same deployment days in both runs,
    since both use the identical day-based train/test/deploy split —
    only the feature set differs), via evaluation.statistical_tests

Usage:
    python evaluation/compare_variants.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from evaluation.statistical_tests import paired_score_ttest

RESULTS_ROOT = "results"
HORIZONS = ["5min", "1hr", "1day"]
VARIANTS = ["multivariate", "univariate"]


def load_log(variant, horizon):
    path = f"{RESULTS_ROOT}/{variant}/{horizon}/retraining_log.csv"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found.")
        return None
    return pd.read_csv(path)


def summarize(df):
    return {
        "mean_score_%": df["score"].mean(),
        "median_score_%": df["score"].median(),
        "worst_score_%": df["score"].max(),
        "n_retrains": int(df["retrained"].sum()),
        "n_cycles": len(df),
    }


def model_win_counts(df):
    return df["active_model"].value_counts().to_dict()


def main():
    print("=" * 70)
    print("UNIVARIATE vs MULTIVARIATE — deployment Score comparison")
    print("(lower Score = better; see base paper Eq.4)")
    print("=" * 70)

    rows = []
    for horizon in HORIZONS:
        logs = {v: load_log(v, horizon) for v in VARIANTS}
        if any(v is None for v in logs.values()):
            continue

        print(f"\n--- Horizon: {horizon} ---")
        for variant, df in logs.items():
            s = summarize(df)
            wins = model_win_counts(df)
            print(f"  [{variant:12s}] mean={s['mean_score_%']:.3f}%  "
                  f"median={s['median_score_%']:.3f}%  worst={s['worst_score_%']:.3f}%  "
                  f"retrains={s['n_retrains']}/{s['n_cycles']}  active_model_counts={wins}")
            rows.append({"horizon": horizon, "variant": variant, **s})

        # Paired t-test on per-day score, aligned by `day` (both variants
        # share the identical day-based split, so cycle/day indices line up
        # 1:1 even though the underlying feature sets differ).
        mv = logs["multivariate"].set_index("day")["score"]
        uv = logs["univariate"].set_index("day")["score"]
        common_days = mv.index.intersection(uv.index)
        if len(common_days) >= 2:
            t_stat, p_val = paired_score_ttest(mv.loc[common_days], uv.loc[common_days])
            better = "multivariate" if mv.loc[common_days].mean() < uv.loc[common_days].mean() else "univariate"
            sig = "significant (p<0.05)" if p_val < 0.05 else "not significant (p>=0.05)"
            print(f"  Paired t-test (n={len(common_days)} matched days): "
                  f"t={t_stat:.3f}, p={p_val:.4f} -> {sig}; lower mean score = {better}")

    if rows:
        summary_df = pd.DataFrame(rows)
        os.makedirs(f"{RESULTS_ROOT}/summary", exist_ok=True)
        out_path = f"{RESULTS_ROOT}/summary/univariate_vs_multivariate.csv"
        summary_df.to_csv(out_path, index=False)
        print(f"\nSaved -> {out_path}")
    else:
        print("\nNo comparable horizon logs found. Run both `python main.py` and "
              "`python main_univariate.py` first.")


if __name__ == "__main__":
    main()
