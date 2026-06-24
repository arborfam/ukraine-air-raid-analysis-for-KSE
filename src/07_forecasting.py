"""
07_forecasting.py
=================
Prophet forecasting for 4 key regions, evaluated on Feb–Jun 2026.

What this script produces:
    outputs/figures/07a_forecast.png  — forecast vs actual for 4 regions
    outputs/figures/07b_components.png — trend components per region
    outputs/figures/07c_metrics.png   — MAE / RMSE / Correlation bar charts

Model setup:
    - Library: Facebook Prophet
    - Train: 15 March 2022 – 31 January 2026
    - Test:  1 February 2026 – 23 June 2026 (143 days)
    - Two known changepoints added explicitly:
        * 2022-10-10: start of mass infrastructure strikes
        * 2025-12-15: introduction of district-level alerts
    - Weekly + yearly seasonality; daily seasonality off
    - 80% uncertainty interval

Metrics used (see METHODOLOGY §12 for full rationale):
    MAE  — mean absolute error in minutes/day
           interpretable, unaffected by zero days
    RMSE — root mean squared error
           penalises large misses more than MAE
    RMSE/MAE ratio — near 1.0 = uniform errors, >2.0 = spiky errors
    r    — Pearson correlation between forecast and actual
           answers: does the model track direction of change?

Why NOT MAPE:
    Our data contains structural zeros (days with no alerts), especially
    in Lviv. MAPE divides by the actual value — when actual = 0 the
    metric is undefined or infinite, producing numbers like 3965% that
    say more about the frequency of zero-days than forecast quality.

Key finding:
    All four regions show r ≈ 0.07–0.10 (near zero).
    Prophet cannot predict WHEN load will rise or fall — only the
    background level. Alert patterns are driven by military decisions,
    weather, and frontline developments that are not in our data.
    Prophet is useful here as a descriptive tool (trend/seasonality)
    but insufficient as an operational forecasting system without
    exogenous variables. See METHODOLOGY §12.

Requires:
    data/processed/daily_matrix.parquet (from 02_build_matrices.py)
    pip install prophet
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

# Silence Prophet / cmdstanpy output
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                          "processed", "daily_matrix.parquet")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RENAME = {
    "Donetska oblast":  "Donetsk",
    "Kharkivska oblast": "Kharkiv",
    "Kyiv City":        "Kyiv City",
    "Lvivska oblast":   "Lviv",
}

# Regions for forecasting — four distinct alert profiles
FOCUS = ["Kharkiv", "Kyiv City", "Lviv", "Donetsk"]

# Train/test split
TRAIN_END = pd.Timestamp("2026-01-31")
TEST_END  = pd.Timestamp("2026-06-23")

# Known structural changepoints added to Prophet explicitly
CHANGEPOINTS = ["2022-10-10", "2025-12-15"]

DARK   = "#0d1117"
PANEL  = "#161b22"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
GOLD   = "#e3b341"
TEAL   = "#39d353"
ACCENT = "#f78166"

REGION_COLORS = {
    "Kharkiv":   ACCENT,
    "Kyiv City": "#58a6ff",
    "Lviv":      TEAL,
    "Donetsk":   GOLD,
}

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading daily matrix...")
daily_matrix = pd.read_parquet(DATA_PATH)
daily_matrix = daily_matrix.rename(columns=RENAME)
print(f"Shape: {daily_matrix.shape}")

plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
    "axes.edgecolor":  "#30363d", "text.color":  TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#21262d", "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 — TRAIN PROPHET MODELS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 1 — PROPHET MODELS")
print("=" * 60)

results = {}

for region in FOCUS:
    series = daily_matrix[region].copy()
    series.index = pd.to_datetime(series.index)

    # Prophet requires columns named 'ds' (date) and 'y' (value)
    df_prophet = pd.DataFrame({"ds": series.index, "y": series.values})

    train = df_prophet[df_prophet["ds"] <= TRAIN_END]
    test  = df_prophet[
        (df_prophet["ds"] > TRAIN_END) & (df_prophet["ds"] <= TEST_END)
    ]

    print(f"\n{region}:")
    print(f"  Train: {len(train)} days | Test: {len(test)} days")

    # Model configuration — informed by ACF analysis in 06_timeseries.py
    model = Prophet(
        yearly_seasonality=True,    # confirmed by STL trend components
        weekly_seasonality=True,    # confirmed by ACF lag-7 spike
        daily_seasonality=False,    # we use daily data, not sub-daily
        changepoint_prior_scale=0.3,    # flexible trend (non-stationary regions)
        seasonality_prior_scale=10,     # allow strong seasonality signal
        changepoints=CHANGEPOINTS,      # known structural breaks
        interval_width=0.80,            # 80% uncertainty interval
    )
    model.fit(train, iter=500)

    # Forecast over train + test period
    future   = model.make_future_dataframe(periods=len(test), freq="D")
    forecast = model.predict(future)

    # Extract test-period predictions
    test_fc  = forecast[forecast["ds"] > TRAIN_END].copy()
    actual   = test.set_index("ds")["y"]
    pred     = test_fc.set_index("ds")["yhat"].clip(lower=0)  # no negative alerts

    common = actual.index.intersection(pred.index)
    a, p   = actual.loc[common], pred.loc[common]

    # ── METRICS ───────────────────────────────────────────────────────────────
    mae  = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    corr = np.corrcoef(a.values, p.values)[0, 1]
    ratio = rmse / mae if mae > 0 else np.nan

    # Interpret RMSE/MAE ratio
    if ratio < 1.5:
        ratio_note = "uniform errors"
    elif ratio < 2.5:
        ratio_note = "some large misses"
    else:
        ratio_note = "catastrophic days dominate"

    print(f"  MAE  = {mae:.0f} min/day")
    print(f"  RMSE = {rmse:.0f} min/day  "
          f"(RMSE/MAE = {ratio:.2f} — {ratio_note})")
    print(f"  r    = {corr:.3f}")

    results[region] = {
        "model":      model,
        "forecast":   forecast,
        "train":      train,
        "test":       test,
        "actual":     a,
        "pred":       p,
        "mae":        mae,
        "rmse":       rmse,
        "corr":       corr,
        "ratio":      ratio,
        "ratio_note": ratio_note,
    }

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 2 — FORECAST vs ACTUAL CHART
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 2 — FORECAST vs ACTUAL")
print("=" * 60)

fig, axes = plt.subplots(4, 1, figsize=(18, 22))
fig.patch.set_facecolor(DARK)
fig.suptitle(
    "Prophet Forecast vs Actual — Daily Alert Minutes\n"
    "Train: Mar 2022 – Jan 2026  |  Test: Feb – Jun 2026",
    fontsize=14, fontweight="bold", color=TEXT, y=0.99,
)

for ax, region in zip(axes, FOCUS):
    ax.set_facecolor(PANEL)
    r     = results[region]
    fc    = r["forecast"].set_index("ds")
    train = r["train"].set_index("ds")
    test  = r["test"].set_index("ds")
    color = REGION_COLORS[region]

    # Show last 6 months of training data for context
    train_show = train[train.index >= "2025-08-01"]
    ax.plot(train_show.index, train_show["y"],
            color=MUTED, lw=0.8, alpha=0.6, label="Train (last 6mo)")

    # Forecast line and uncertainty band
    fc_test = fc[fc.index > TRAIN_END]
    ax.fill_between(
        fc_test.index,
        fc_test["yhat_lower"].clip(lower=0),
        fc_test["yhat_upper"].clip(lower=0),
        color=color, alpha=0.2, label="80% interval",
    )
    ax.plot(fc_test.index, fc_test["yhat"].clip(lower=0),
            color=color, lw=2.0, ls="--", label="Forecast")

    # Actual test data
    ax.plot(test.index, test["y"],
            color="#ffffff", lw=1.5, alpha=0.9, label="Actual")

    # Forecast start line
    ax.axvline(TRAIN_END, color=GOLD, lw=1.5, ls=":", alpha=0.8)
    ylim = ax.get_ylim()
    ax.text(TRAIN_END, ylim[1] * 0.92,
            " forecast\n starts →", color=GOLD, fontsize=7.5, va="top")

    # Metrics annotation
    metrics_text = (
        f"MAE={r['mae']:.0f} min  |  "
        f"RMSE={r['rmse']:.0f} min  |  "
        f"r={r['corr']:.2f}  |  "
        f"RMSE/MAE={r['ratio']:.2f} ({r['ratio_note']})"
    )
    ax.text(
        0.01, 0.96, metrics_text,
        transform=ax.transAxes, color=color, fontsize=8.5,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK,
                  alpha=0.85, edgecolor="none"),
    )

    ax.set_title(region, color=color, fontsize=12, fontweight="bold", pad=6)
    ax.set_ylabel("Alert minutes / day", color=MUTED, fontsize=9)
    ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#30363d",
              labelcolor=TEXT, loc="upper left", ncol=4)
    ax.grid(axis="y", alpha=0.4)
    ax.set_xlim(pd.Timestamp("2025-08-01"), TEST_END)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

fig.tight_layout(rect=[0, 0, 1, 0.97])
out1 = os.path.join(OUTPUT_DIR, "07a_forecast.png")
fig.savefig(out1, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig)
print(f"✓ Saved: {out1}")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 — TREND COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 3 — TREND COMPONENTS")
print("=" * 60)

fig2, axes2 = plt.subplots(2, 2, figsize=(16, 10))
fig2.patch.set_facecolor(DARK)
fig2.suptitle(
    "Prophet Model — Trend Component per Region\n"
    "(what the model learned about long-term direction)",
    fontsize=13, fontweight="bold", color=TEXT, y=0.99,
)

for ax, region in zip(axes2.flat, FOCUS):
    ax.set_facecolor(PANEL)
    r     = results[region]
    fc    = r["forecast"]
    color = REGION_COLORS[region]

    ax.plot(pd.to_datetime(fc["ds"]), fc["trend"].clip(lower=0),
            color=color, lw=1.5, label="Trend")
    ax.fill_between(
        pd.to_datetime(fc["ds"]),
        fc["trend_lower"].clip(lower=0),
        fc["trend_upper"].clip(lower=0),
        color=color, alpha=0.15,
    )

    # Mark structural changepoints
    ax.axvline(pd.Timestamp("2022-10-10"),
               color=GOLD, lw=1.0, ls=":", alpha=0.7,
               label="Oct 2022 (infrastructure strikes)")
    ax.axvline(pd.Timestamp("2025-12-15"),
               color=TEAL, lw=1.0, ls=":", alpha=0.7,
               label="Dec 2025 (district alerts)")
    ax.axvline(TRAIN_END,
               color=MUTED, lw=1.0, ls="--", alpha=0.5,
               label="Forecast start")

    ax.set_title(region, color=color, fontsize=11, fontweight="bold")
    ax.set_ylabel("Trend (alert min/day)", color=MUTED, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=7.5, colors=MUTED)
    ax.legend(fontsize=7, facecolor=PANEL,
              edgecolor="#30363d", labelcolor=TEXT, loc="upper left")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

fig2.tight_layout(rect=[0, 0, 1, 0.97])
out2 = os.path.join(OUTPUT_DIR, "07b_components.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig2)
print(f"✓ Saved: {out2}")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 4 — METRICS COMPARISON CHART
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 4 — METRICS COMPARISON")
print("=" * 60)

fig3, axes3 = plt.subplots(1, 3, figsize=(18, 6))
fig3.patch.set_facecolor(DARK)
fig3.suptitle(
    "Forecast Quality Metrics by Region\n"
    "(MAE / RMSE in alert-minutes per day  |  r = Pearson correlation)",
    fontsize=13, fontweight="bold", color=TEXT, y=1.01,
)

bar_colors = [REGION_COLORS[r] for r in FOCUS]

# MAE
ax = axes3[0]
ax.set_facecolor(PANEL)
mae_vals = [results[r]["mae"] for r in FOCUS]
bars = ax.bar(FOCUS, mae_vals, color=bar_colors, alpha=0.85)
ax.set_title("MAE\n(avg absolute error per day)", color=TEXT, fontsize=11)
ax.set_ylabel("Minutes / day", color=MUTED)
ax.grid(axis="y", alpha=0.4)
for bar, val in zip(bars, mae_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
            f"{val:.0f}", ha="center", fontsize=9, color=TEXT)
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
ax.tick_params(colors=MUTED)

# RMSE / MAE ratio
ax = axes3[1]
ax.set_facecolor(PANEL)
ratio_vals = [results[r]["ratio"] for r in FOCUS]
ratio_colors = [
    ACCENT if v > 2.0 else GOLD if v > 1.5 else TEAL
    for v in ratio_vals
]
bars = ax.bar(FOCUS, ratio_vals, color=ratio_colors, alpha=0.85)
ax.axhline(1.5, color=GOLD,   lw=1.2, ls="--", alpha=0.7,
           label="1.5 — some large misses")
ax.axhline(2.0, color=ACCENT, lw=1.2, ls="--", alpha=0.7,
           label="2.0 — errors are spiky")
ax.set_title("RMSE / MAE ratio\n(1.0 = uniform | higher = spiky errors)",
             color=TEXT, fontsize=11)
ax.set_ylabel("Ratio", color=MUTED)
ax.grid(axis="y", alpha=0.4)
ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT)
for bar, val in zip(bars, ratio_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{val:.2f}", ha="center", fontsize=9, color=TEXT)
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
ax.tick_params(colors=MUTED)

# Correlation
ax = axes3[2]
ax.set_facecolor(PANEL)
corr_vals  = [results[r]["corr"] for r in FOCUS]
corr_colors = [
    TEAL if v > 0.5 else GOLD if v > 0.3 else ACCENT
    for v in corr_vals
]
bars = ax.bar(FOCUS, [max(v, 0) for v in corr_vals],
              color=corr_colors, alpha=0.85)
ax.axhline(0.5, color=TEAL, lw=1.2, ls="--", alpha=0.7, label="r = 0.5")
ax.axhline(0.3, color=GOLD, lw=1.2, ls="--", alpha=0.7, label="r = 0.3")
ax.set_title("Correlation (r)\n(does forecast track direction of change?)",
             color=TEXT, fontsize=11)
ax.set_ylabel("Pearson r", color=MUTED)
ax.set_ylim(-0.2, 1.0)
ax.grid(axis="y", alpha=0.4)
ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT)
for bar, val in zip(bars, corr_vals):
    ax.text(bar.get_x() + bar.get_width() / 2,
            max(val, 0) + 0.01,
            f"{val:.2f}", ha="center", fontsize=9, color=TEXT)
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
ax.tick_params(colors=MUTED)

fig3.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "07c_metrics.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig3)
print(f"✓ Saved: {out3}")

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"{'Region':<12} {'MAE':>8} {'RMSE':>8} {'RMSE/MAE':>10} {'r':>8}")
print("-" * 52)
for region in FOCUS:
    r = results[region]
    print(f"{region:<12} {r['mae']:>8.0f} {r['rmse']:>8.0f} "
          f"{r['ratio']:>10.2f} {r['corr']:>8.3f}")

print("\n--- Interpretation ---")
print("Low r (≈0.07–0.10) across all regions means Prophet cannot predict")
print("WHEN alerts will intensify — only the background level.")
print("This is expected: alert timing is driven by military decisions,")
print("weather, and frontline activity — none of which are in our data.")
print("\nProphet is useful here as a DESCRIPTIVE tool (trend + seasonality)")
print("but not as an OPERATIONAL forecasting system without exogenous vars.")
print("\nSee METHODOLOGY.md §12 for full discussion.")
print("\n✓ Analysis complete.")
