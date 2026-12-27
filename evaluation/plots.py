"""
All dissertation figures, mapped explicitly to base-paper equivalents
where applicable:
  - plot_predictions_vs_actual  <-> Fig. 6/7/8/9 (predicted vs real, per model)
  - plot_score_trend            <-> Fig. 12/13/14 (Score bar chart across cycles)
  - plot_before_after_retrain   <-> Fig. 15 (before/after retraining comparison)
Plus new plots for MTTD Extended's own contributions:
  - plot_switching_timeline     (which model was active, per day)
  - plot_degradation_comparison (adaptive vs never-retrained static baseline)
  - plot_horizon_comparison     (5min / 1hr / 1day side by side)

Each function writes a PNG to save_path and returns that path, so
pipeline code can call these and log the resulting file locations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 120
COLORS = {
    "RandomForest": "#d62728",
    "GRU": "#2ca02c",
    "LSTM": "#1f77b4",
    # --- Added: these four were already missing before this addition
    # (SVR/LightGBM/TCN/AttentionLSTM had no fixed color -- every plot
    # that colors by model name was silently falling back to matplotlib's
    # auto-cycled default colors for them via COLORS.get(name), which
    # meant their color could shift between plots/runs). Fixed here
    # alongside adding the two new models, since it's the same class of
    # gap and touches the same dict.
    "SVR": "#ff7f0e",
    "LightGBM": "#8c564b",
    "TCN": "#e377c2",
    "AttentionLSTM": "#17becf",
    # --- New models added with this XGBoost/TabTransformer extension ---
    "XGBoost": "#bcbd22",
    "TabTransformer": "#e6ab02",
    "Real": "#333333",
    "Adaptive": "#1f77b4",
    "Static": "#d62728",
}


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------
# Equivalent of Fig. 6/7/8/9 — predicted vs actual, single phase
# ---------------------------------------------------------------------
def plot_predictions_vs_actual(y_true, y_pred_dict, title, save_path, xlabel="Time steps"):
    """
    y_pred_dict: {model_name: y_pred_array}
    y_true: single ground-truth array (same for all models in this phase)
    """
    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(y_true, label="Real", color=COLORS["Real"], linewidth=1.8, zorder=5)
    for name, y_pred in y_pred_dict.items():
        ax.plot(y_pred, label=name, color=COLORS.get(name), linewidth=1.2, alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Requests")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------
# Equivalent of Fig. 12/13/14 — Score trend, bar chart across cycles
# ---------------------------------------------------------------------
def plot_score_trend(retraining_log_df, save_path, title="Score trend across deployment cycles"):
    _ensure_dir(save_path)
    df = retraining_log_df.copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(df["cycle"], df["score"], color=COLORS["Adaptive"], alpha=0.8)

    retrain_cycles = df.loc[df["retrained"] == True, "cycle"]  # noqa: E712
    for c in retrain_cycles:
        ax.axvline(c, color="black", linestyle="--", alpha=0.4, linewidth=1)

    ax.set_title(title)
    ax.set_xlabel("Deployment cycle (day)")
    ax.set_ylabel("Score (%)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------
# New: model-switching timeline (which model was active, per day)
# ---------------------------------------------------------------------
def plot_switching_timeline(retraining_log_df, save_path, title="Active model over deployment"):
    _ensure_dir(save_path)
    df = retraining_log_df.copy()
    models = df["active_model"].unique().tolist()
    model_to_y = {m: i for i, m in enumerate(models)}

    fig, ax = plt.subplots(figsize=(12, 2.5))
    for m in models:
        sub = df[df["active_model"] == m]
        ax.scatter(sub["day"], [model_to_y[m]] * len(sub),
                   color=COLORS.get(m, "gray"), s=14, label=m)

    retrain_days = df.loc[df["retrained"] == True, "day"]  # noqa: E712
    for d in retrain_days:
        ax.axvline(d, color="black", linestyle="--", alpha=0.3, linewidth=1)

    ax.set_yticks(list(model_to_y.values()))
    ax.set_yticklabels(list(model_to_y.keys()))
    ax.set_xlabel("Deployment day")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------
# New: adaptive vs static degradation comparison — headline plot
# ---------------------------------------------------------------------
def plot_degradation_comparison(adaptive_log_df, static_baseline_log, save_path,
                                  title="Adaptive MTTD vs. static model degradation"):
    """
    static_baseline_log: dict {model_name: [{"day":..., "score":...}, ...]}
    Plots the adaptive pipeline's score alongside EACH static model's
    never-retrained score, so the divergence over 100 days is visible.
    """
    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(adaptive_log_df["day"], adaptive_log_df["score"],
            label="Adaptive (MTTD)", color=COLORS["Adaptive"], linewidth=2, zorder=5)

    for name, records in static_baseline_log.items():
        s_df = pd.DataFrame(records)
        ax.plot(s_df["day"], s_df["score"], label=f"Static {name}",
                color=COLORS.get(name), linewidth=1, alpha=0.6, linestyle="--")

    ax.set_xlabel("Deployment day")
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------
# Equivalent of Fig. 15 — before/after retraining comparison
# ---------------------------------------------------------------------
def plot_before_after_retrain(switches_df, retraining_log_df, save_path,
                                title="Score before vs. after retraining"):
    """
    For each retrain event, shows the score of the outgoing model in the
    cycle right before retraining vs. the incoming model's score in the
    cycle right after.
    """
    _ensure_dir(save_path)
    if switches_df is None or switches_df.empty:
        return None  # no retrains occurred — nothing to plot

    rows = []
    for _, sw in switches_df.iterrows():
        day = sw["day"]
        before = retraining_log_df.loc[retraining_log_df["day"] == day - 1, "score"]
        after = retraining_log_df.loc[retraining_log_df["day"] == day, "score"]
        rows.append({
            "event": f"day {day}",
            "before": before.values[0] if len(before) else np.nan,
            "after": after.values[0] if len(after) else np.nan,
        })
    comp_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df))
    width = 0.35
    ax.bar(x - width / 2, comp_df["before"], width, label="Before retrain", color=COLORS["Static"])
    ax.bar(x + width / 2, comp_df["after"], width, label="After retrain", color=COLORS["Adaptive"])
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["event"], rotation=45, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------
# New: per-horizon comparison (5min / 1hr / 1day side by side)
# ---------------------------------------------------------------------
def plot_horizon_comparison(logs_by_horizon: dict, save_path,
                              title="Adaptive score across horizons"):
    """logs_by_horizon: {"5min": df, "1hr": df, "1day": df}"""
    _ensure_dir(save_path)
    fig, axes = plt.subplots(1, len(logs_by_horizon), figsize=(15, 4.5), sharey=False)
    if len(logs_by_horizon) == 1:
        axes = [axes]

    for ax, (horizon_name, df) in zip(axes, logs_by_horizon.items()):
        ax.plot(df["day"], df["score"], color=COLORS["Adaptive"], linewidth=1.5)
        retrain_days = df.loc[df["retrained"] == True, "day"]  # noqa: E712
        for d in retrain_days:
            ax.axvline(d, color="black", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.set_title(horizon_name)
        ax.set_xlabel("Deployment day")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Score (%)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path