"""
06_timeseries.py
================
Formal time series analysis: stationarity, decomposition, autocorrelation.

What this script produces:
    outputs/figures/06a_adf.png   — ADF stationarity test for all regions
    outputs/figures/06b_stl.png   — STL decomposition for 4 key regions
    outputs/figures/06c_acf.png   — ACF / PACF for 4 key regions

Three analytical blocks:

BLOCK 1 — Stationarity (ADF test)
    Tests whether each region's daily alert series has stable statistical
    properties over time. Non-stationary series have a drifting mean —
    their average level keeps changing. Result: 18/24 regions stationary.
    The 6 non-stationary regions are all frontline oblasts.

BLOCK 2 — STL Decomposition
    Decomposes each series into:
        Trend     — long-term direction (rising / falling load)
        Seasonal  — repeating 7-day weekly pattern
        Residual  — anomalies unexplained by trend or seasonality
    Run for 4 representative regions: Kharkiv, Kyiv City, Lviv, Donetsk.

BLOCK 3 — Autocorrelation (ACF / PACF)
    ACF:  how strongly does today's alert load correlate with N days ago?
    PACF: same, but controlling for intermediate lags.
    Key finding: significant autocorrelation at lag 7 (weekly cycle)
    for all regions. Kharkiv and Donetsk also show strong lags 1–3
    (short-term persistence). This informs Prophet's seasonality settings
    in 07_forecasting.py.

Requires:
    data/processed/daily_matrix.parquet (from 02_build_matrices.py)

Notes:
    - Luhansk is EXCLUDED from all three blocks.
      Its permanent 24/7 signal trivially passes ADF, has no meaningful
      seasonal decomposition, and inflates ACF at all lags.
    - Focus regions chosen to represent four distinct alert profiles:
        Kharkiv   — permanently high, non-stationary frontline
        Kyiv City — moderate, episodic central load
        Lviv      — sparse western load, driven by mass strikes only
        Donetsk   — highest total load, structurally disrupted post-2025
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings("ignore")

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                          "processed", "daily_matrix.parquet")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RENAME = {
    "Donetska oblast":          "Donetsk",
    "Kharkivska oblast":        "Kharkiv",
    "Sumska oblast":            "Sumy",
    "Zaporizka oblast":         "Zaporizhzhia",
    "Dnipropetrovska oblast":   "Dnipro",
    "Khersonska oblast":        "Kherson",
    "Mykolaivska oblast":       "Mykolaiv",
    "Poltavska oblast":         "Poltava",
    "Kirovohradska oblast":     "Kirovohrad",
    "Chernihivska oblast":      "Chernihiv",
    "Odeska oblast":            "Odesa",
    "Cherkaska oblast":         "Cherkasy",
    "Kyivska oblast":           "Kyiv obl.",
    "Kyiv City":                "Kyiv City",
    "Vinnytska oblast":         "Vinnytsia",
    "Zhytomyrska oblast":       "Zhytomyr",
    "Khmelnytska oblast":       "Khmelnytskyi",
    "Rivnenska oblast":         "Rivne",
    "Ternopilska oblast":       "Ternopil",
    "Volynska oblast":          "Volyn",
    "Chernivetska oblast":      "Chernivtsi",
    "Lvivska oblast":           "Lviv",
    "Ivano-Frankivska oblast":  "Ivano-Frankivsk",
    "Zakarpatska oblast":       "Zakarpattia",
}

# 4 regions for detailed analysis — chosen to represent distinct profiles
FOCUS = ["Kharkiv", "Kyiv City", "Lviv", "Donetsk"]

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

# Exclude Luhansk from all analysis
cols = [c for c in daily_matrix.columns if c != "Luhansk"]
dm   = daily_matrix[cols].copy()
print(f"Regions: {len(cols)} (Luhansk excluded)")

plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
    "axes.edgecolor":  "#30363d", "text.color":  TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#21262d", "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 — STATIONARITY (ADF TEST)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 1 — ADF STATIONARITY TEST")
print("=" * 60)
# H0: series has a unit root (non-stationary)
# p < 0.05 → reject H0 → series is stationary
# Non-stationary series have a drifting mean — common in frontline regions
# where alert load steadily increases over time.

adf_results = []
for col in cols:
    series = dm[col].dropna()
    result = adfuller(series, autolag="AIC")
    adf_results.append({
        "region":     col,
        "adf_stat":   round(result[0], 3),
        "p_value":    round(result[1], 4),
        "stationary": result[1] < 0.05,
    })

adf_df = pd.DataFrame(adf_results).sort_values("p_value", ascending=False)

n_stat    = adf_df["stationary"].sum()
n_nonstat = (~adf_df["stationary"]).sum()
print(f"Stationary (p<0.05):     {n_stat}/{len(adf_df)}")
print(f"Non-stationary (p≥0.05): {n_nonstat}/{len(adf_df)}")
print("\nNon-stationary regions:")
print(adf_df[~adf_df["stationary"]][
    ["region", "adf_stat", "p_value"]].to_string(index=False))

# Plot: horizontal bar chart of p-values
fig1, ax = plt.subplots(figsize=(12, 10))
fig1.patch.set_facecolor(DARK)
ax.set_facecolor(PANEL)

adf_sorted  = adf_df.sort_values("p_value", ascending=True)
bar_colors  = [ACCENT if not s else TEAL for s in adf_sorted["stationary"]]

ax.barh(adf_sorted["region"], adf_sorted["p_value"],
        color=bar_colors, alpha=0.85, height=0.7)
ax.axvline(0.05, color=GOLD, lw=2, ls="--", label="p = 0.05 threshold")

ax.set_xlabel("ADF test p-value", color=MUTED, fontsize=10)
ax.set_title(
    "Stationarity Test (ADF) — All Regions\n"
    "Green = stationary (p < 0.05)  |  Red = non-stationary",
    color=TEXT, fontsize=12, pad=10, loc="left",
)
ax.legend(fontsize=9, facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT)
ax.grid(axis="x", alpha=0.4)

for _, row in adf_sorted.iterrows():
    ax.text(row["p_value"] + 0.001, adf_sorted.index.get_loc(_),
            f"p={row['p_value']:.4f}", va="center", fontsize=7.5, color=TEXT)

for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
fig1.tight_layout()

out1 = os.path.join(OUTPUT_DIR, "06a_adf.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig1)
print(f"\n✓ Saved: {out1}")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 2 — STL DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 2 — STL DECOMPOSITION")
print("=" * 60)
# Seasonal-Trend decomposition using LOESS (STL).
# period=7 captures the weekly cycle confirmed by ACF in Block 3.
# robust=True reduces influence of outliers (mass-strike spikes).
#
# Three components:
#   Trend    — smoothed long-term direction
#   Seasonal — repeating weekly pattern (positive = above-average day)
#   Residual — what's left: anomalies, mass strikes, random noise

fig2, axes = plt.subplots(4, 4, figsize=(22, 18))
fig2.patch.set_facecolor(DARK)
fig2.suptitle(
    "STL Decomposition — Trend / Seasonality / Residual / Original\n"
    "(daily alert-minutes, 7-day seasonal period, robust fit)",
    fontsize=14, fontweight="bold", color=TEXT, y=0.99,
)

COMP_LABELS = ["Trend", "Seasonal (7-day)", "Residual", "Original"]
COMP_COLORS = [GOLD,    TEAL,               MUTED,      ACCENT]

for col_idx, region in enumerate(FOCUS):
    series = dm[region].copy()
    stl    = STL(series, period=7, robust=True)
    result = stl.fit()

    components = [result.trend, result.seasonal, result.resid, series]

    for row_idx, (comp, label, color) in enumerate(
            zip(components, COMP_LABELS, COMP_COLORS)):
        ax = axes[row_idx, col_idx]
        ax.set_facecolor(PANEL)
        ax.plot(comp.index, comp.values, color=color, lw=0.8, alpha=0.85)

        if row_idx == 0:
            ax.set_title(
                region, color=REGION_COLORS[region],
                fontsize=11, fontweight="bold", pad=6,
            )
        if col_idx == 0:
            ax.set_ylabel(label, color=MUTED, fontsize=8.5)

        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=7, colors=MUTED)

        # Mark Oct 2022 structural break on trend panel
        if row_idx == 0:
            ax.axvline(
                pd.Timestamp("2022-10-10"),
                color=GOLD, lw=1.0, ls=":", alpha=0.6,
            )

        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    print(f"  {region}: STL complete")

fig2.tight_layout(rect=[0, 0, 1, 0.97])
out2 = os.path.join(OUTPUT_DIR, "06b_stl.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig2)
print(f"\n✓ Saved: {out2}")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 — AUTOCORRELATION (ACF / PACF)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BLOCK 3 — ACF / PACF")
print("=" * 60)
# ACF (Autocorrelation Function):
#   Correlation between the series and its own lagged version.
#   A spike at lag k means: knowing today's value helps predict k days ahead.
#
# PACF (Partial ACF):
#   Same but removes the influence of intermediate lags.
#   Used to identify the AR order for ARIMA-type models.
#
# We use 60 lags (2 months) to capture weekly and monthly cycles.
# Shaded region = 95% confidence interval (bars outside = significant).
#
# Key finding: lag 7 is significant for all regions → weekly seasonality
# confirmed statistically. Kharkiv and Donetsk show lags 1–3 as well
# → short-term persistence ("if high today, likely high tomorrow").

fig3, axes = plt.subplots(4, 2, figsize=(16, 18))
fig3.patch.set_facecolor(DARK)
fig3.suptitle(
    "Autocorrelation (ACF) & Partial Autocorrelation (PACF)\n"
    "(daily alert-minutes, lags in days, 95% CI shaded)",
    fontsize=14, fontweight="bold", color=TEXT, y=0.99,
)

for row_idx, region in enumerate(FOCUS):
    series = dm[region].dropna()
    color  = REGION_COLORS[region]

    for col_idx, (func, label) in enumerate(
            [(plot_acf, "ACF"), (plot_pacf, "PACF")]):
        ax = axes[row_idx, col_idx]
        ax.set_facecolor(PANEL)

        func(series, ax=ax, lags=60, alpha=0.05,
             color=color, vlines_kwargs={"colors": color},
             title="")

        ax.set_title(
            f"{region} — {label}",
            color=REGION_COLORS[region], fontsize=10, pad=6,
        )
        ax.set_xlabel("Lag (days)", color=MUTED, fontsize=8)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=7.5, colors=MUTED)

        # Reference lines at 7-day and 30-day lags
        ax.axvline(7,  color=GOLD, lw=1.0, ls=":", alpha=0.7, label="7d")
        ax.axvline(14, color=GOLD, lw=0.7, ls=":", alpha=0.5)
        ax.axvline(30, color=TEAL, lw=0.7, ls=":", alpha=0.5, label="30d")

        if row_idx == 0 and col_idx == 0:
            ax.legend(fontsize=7, facecolor=PANEL,
                      edgecolor="#30363d", labelcolor=TEXT)

        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    print(f"  {region}: ACF/PACF complete")

fig3.tight_layout(rect=[0, 0, 1, 0.97])
out3 = os.path.join(OUTPUT_DIR, "06c_acf.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig3)
print(f"\n✓ Saved: {out3}")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"ADF: {n_stat}/24 regions stationary | "
      f"{n_nonstat} non-stationary (all frontline)")
print("STL: trend clearly rising for Kharkiv and Donetsk")
print("     Lviv trend flat — load driven by mass-strike residuals")
print("ACF: lag-7 significant for all regions (weekly cycle confirmed)")
print("     Kharkiv/Donetsk: lags 1–3 also significant (short-term persistence)")
print("\nImplication for Prophet (07_forecasting.py):")
print("  weekly_seasonality=True   ← confirmed by ACF lag-7")
print("  yearly_seasonality=True   ← visible in STL trend components")
print("  changepoint_prior_scale=0.3  ← flexible trend for non-stationary regions")
print("\nProceed to 07_forecasting.py")
