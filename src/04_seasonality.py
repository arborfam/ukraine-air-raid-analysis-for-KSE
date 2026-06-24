"""
04_seasonality.py
=================
Temporal patterns: hour-of-day and day-of-week, compared across years.

What this script produces:
    outputs/figures/04_seasonality.png

What it shows:
    - Alert intensity by hour of day (00–23 Kyiv time) for each year
    - Alert intensity by day of week for each year
    - All 5 years shown; 2022 and 2026 marked as partial

Requires:
    data/processed/hourly_matrix.parquet (from 02_build_matrices.py)

Key findings:
    - 2022: peak at 13:00 (daytime missile strikes)
    - 2023–2025: peak shifts to 00:00–01:00 (overnight Shahed campaigns)
    - Day-of-week variance shrinks from 38% in 2023 to 11% in 2025
      — attacks become uniformly distributed across all days

Notes:
    - Luhansk is EXCLUDED from this analysis.
      Its permanent 24/7 alert adds exactly 60 min to every hour,
      flattening all patterns and making results meaningless.
    - Metric: sum of alert-minutes across all 24 regions per hour slot,
      then averaged by number of such slots in each year.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                          "processed", "hourly_matrix.parquet")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Years to compare; 2022 and 2026 are partial
YEARS         = [2022, 2023, 2024, 2025, 2026]
PARTIAL_YEARS = {2022, 2026}

YEAR_COLORS = {
    2022: "#58a6ff",
    2023: "#39d353",
    2024: "#e3b341",
    2025: "#f78166",
    2026: "#d2a8ff",
}
YEAR_STYLES = {
    2022: "--",
    2023: "-",
    2024: "-",
    2025: "-",
    2026: ":",
}

DARK   = "#0d1117"
PANEL  = "#161b22"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
GOLD   = "#e3b341"
TEAL   = "#39d353"
ACCENT = "#f78166"

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading hourly matrix...")
hourly_matrix = pd.read_parquet(DATA_PATH)

# Exclude Luhansk — permanent alert distorts all hourly patterns
cols = [c for c in hourly_matrix.columns if c != "Luhanska oblast"]
hm   = hourly_matrix[cols].copy()
print(f"Regions included: {len(cols)} (Luhansk excluded)")

# ── STEP 1: FEATURE ENGINEERING ───────────────────────────────────────────────
hm["hour"]  = hm.index.hour
hm["dow"]   = hm.index.dayofweek   # 0 = Monday
hm["year"]  = hm.index.year

# Total alert-minutes across all regions for this hour slot
hm["total"] = hm[cols].sum(axis=1)

print(f"\nYears in data: {sorted(hm['year'].unique())}")
print(f"2022 months: {sorted(hm[hm['year']==2022].index.month.unique())}")
print(f"2026 months: {sorted(hm[hm['year']==2026].index.month.unique())}")

# ── STEP 2: AGGREGATE ─────────────────────────────────────────────────────────
# Mean alert-minutes per hour slot, grouped by year and hour/dow
hourly_by_year = (hm.groupby(["year", "hour"])["total"]
                    .mean()
                    .unstack(level=0))   # columns = years

daily_by_year  = (hm.groupby(["year", "dow"])["total"]
                    .mean()
                    .unstack(level=0))

print("\nHour-of-day aggregation shape:", hourly_by_year.shape)
print("Day-of-week aggregation shape:", daily_by_year.shape)

# ── STEP 3: PLOT ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
    "axes.edgecolor":  "#30363d", "text.color":  TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": "#21262d", "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor(DARK)
gs  = gridspec.GridSpec(2, 1, hspace=0.45, figure=fig)

# ── CHART 1: HOUR OF DAY ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0])
ax1.set_facecolor(PANEL)

for year in sorted(hourly_by_year.columns):
    if year not in YEARS:
        continue
    series = hourly_by_year[year]
    label  = f"{year}{'*' if year in PARTIAL_YEARS else ''}"
    lw     = 1.4 if year in PARTIAL_YEARS else 1.8
    alpha  = 0.75 if year in PARTIAL_YEARS else 1.0

    ax1.plot(
        series.index, series.values,
        color=YEAR_COLORS[year], lw=lw, ls=YEAR_STYLES[year],
        alpha=alpha, label=label, marker="o", markersize=3.5,
    )

# Shade night hours (rough guide)
ax1.axvspan(-0.5,  5.5, alpha=0.07, color="#ffffff", zorder=0)
ax1.axvspan(22.5, 23.5, alpha=0.07, color="#ffffff", zorder=0)

ax1.set_xticks(range(24))
ax1.set_xticklabels(
    [f"{h:02d}:00" for h in range(24)],
    fontsize=7.5, rotation=45, ha="right",
)
ax1.set_ylabel(
    "Avg alert-minutes per hour\n(sum across 24 regions)",
    color=MUTED, fontsize=9,
)
ax1.set_title(
    "Alert Intensity by Hour of Day — by Year  (Kyiv time, Europe/Kyiv)",
    color=TEXT, fontsize=12, pad=10, loc="left",
)
ax1.grid(axis="y", alpha=0.4)
ax1.grid(axis="x", alpha=0.2)
ax1.set_xlim(-0.5, 23.5)

legend = ax1.legend(
    title="Year  (* = partial)",
    fontsize=9, title_fontsize=8.5,
    facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT,
    loc="upper left", ncol=5,
)
legend.get_title().set_color(MUTED)

# Annotate peak hour for each year
for year in sorted(hourly_by_year.columns):
    if year not in YEARS:
        continue
    peak_h = hourly_by_year[year].idxmax()
    peak_v = hourly_by_year[year].max()
    ax1.annotate(
        f"{peak_h:02d}:00",
        xy=(peak_h, peak_v),
        xytext=(peak_h + 0.4, peak_v * 1.02),
        color=YEAR_COLORS[year], fontsize=7.5,
        ha="left", va="bottom",
    )

for spine in ax1.spines.values():
    spine.set_edgecolor("#30363d")

# ── CHART 2: DAY OF WEEK ──────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1])
ax2.set_facecolor(PANEL)

x       = np.arange(7)
n_years = len([y for y in YEARS if y in daily_by_year.columns])
bw      = 0.15
offsets = np.linspace(-(n_years - 1) / 2 * bw, (n_years - 1) / 2 * bw, n_years)

years_present = [y for y in YEARS if y in daily_by_year.columns]
for i, year in enumerate(years_present):
    vals  = daily_by_year[year].values
    alpha = 0.65 if year in PARTIAL_YEARS else 1.0
    label = f"{year}{'*' if year in PARTIAL_YEARS else ''}"
    ax2.bar(
        x + offsets[i], vals, width=bw,
        color=YEAR_COLORS[year], alpha=alpha, label=label, zorder=2,
    )

# Shade weekend columns
ax2.axvspan(4.5, 6.5, alpha=0.06, color="#ffffff", zorder=0)
ax2.text(5.5, 0, "weekend", color=MUTED, fontsize=8, ha="center", va="bottom")

ax2.set_xticks(x)
ax2.set_xticklabels(DOW_LABELS, fontsize=10)
ax2.set_ylabel(
    "Avg alert-minutes per hour\n(sum across 24 regions)",
    color=MUTED, fontsize=9,
)
ax2.set_title(
    "Alert Intensity by Day of Week — by Year",
    color=TEXT, fontsize=12, pad=10, loc="left",
)
ax2.grid(axis="y", alpha=0.4, zorder=0)
ax2.set_xlim(-0.5, 6.5)

legend2 = ax2.legend(
    title="Year  (* = partial)",
    fontsize=9, title_fontsize=8.5,
    facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT,
    loc="upper right", ncol=5,
)
legend2.get_title().set_color(MUTED)

# Annotate % deviation from weekly mean for 2024 (full year, middle of series)
mean_2024 = daily_by_year[2024].mean()
idx_2024  = years_present.index(2024)
for i, v in enumerate(daily_by_year[2024].values):
    diff = (v - mean_2024) / mean_2024 * 100
    if abs(diff) > 2:
        ax2.text(
            i + offsets[idx_2024],
            v + mean_2024 * 0.01,
            f"{diff:+.0f}%",
            ha="center", fontsize=6.5, color=GOLD,
        )

for spine in ax2.spines.values():
    spine.set_edgecolor("#30363d")

# Footer note
fig.text(
    0.01, 0.01,
    "* 2022: Mar–Dec only  |  * 2026: Jan–Jun only  |  "
    "Luhansk excluded (permanent alert skews hourly pattern)",
    color=MUTED, fontsize=8, style="italic",
)

fig.suptitle(
    "Ukraine Air Raid Alerts — Temporal Patterns by Year",
    fontsize=15, fontweight="bold", color=TEXT, y=0.98,
)

# ── SAVE ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(OUTPUT_DIR, "04_seasonality.png")
fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=DARK)
plt.close(fig)

print(f"\n✓ Saved: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")

# ── PRINT KEY NUMBERS ─────────────────────────────────────────────────────────
print("\n=== PEAK HOURS BY YEAR ===")
for year in sorted(hourly_by_year.columns):
    if year not in YEARS:
        continue
    peak_h   = hourly_by_year[year].idxmax()
    trough_h = hourly_by_year[year].idxmin()
    print(f"  {year}: peak {peak_h:02d}:00 | trough {trough_h:02d}:00"
          f"{'  (* partial)' if year in PARTIAL_YEARS else ''}")

print("\n=== DAY-OF-WEEK VARIANCE BY YEAR ===")
for year in years_present:
    mean_v = daily_by_year[year].mean()
    max_d  = daily_by_year[year].idxmax()
    min_d  = daily_by_year[year].idxmin()
    spread = (daily_by_year[year].max() - daily_by_year[year].min()) / mean_v * 100
    print(f"  {year}: peak {DOW_LABELS[max_d]} | "
          f"trough {DOW_LABELS[min_d]} | "
          f"spread {spread:.1f}%"
          f"{'  (* partial)' if year in PARTIAL_YEARS else ''}")

print("\nProceed to 05_correlations.py")
