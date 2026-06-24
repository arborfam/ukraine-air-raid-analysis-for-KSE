"""
05_correlations.py
==================
Inter-regional alert correlations, compared across years.

What this script produces:
    outputs/figures/05_correlations.png

What it shows:
    - 2×2 grid of Pearson correlation matrices (2022, 2023, 2024, 2025)
    - Regions sorted by mean correlation with all other regions
    - Three expected clusters outlined: frontline / central / western
    - Bottom panel: mean correlation per region per year (bar chart)

Requires:
    data/processed/hourly_matrix.parquet (from 02_build_matrices.py)

Key findings:
    - Overall correlation declines each year: 0.576 → 0.533 → 0.391 → 0.301
    - Western regions (Lviv, Ivano-Frankivsk, Zakarpattia) have the
      HIGHEST mean correlations — they only receive alerts during
      nationwide mass strikes, so when they fire, everything fires.
    - Frontline regions (Donetsk, Kharkiv, Sumy) have the LOWEST
      mean correlations — each lives on its own independent rhythm.
    - See METHODOLOGY §10 for the two competing interpretations of
      the declining correlation trend.

Notes:
    - Luhansk is EXCLUDED (permanent alert produces artificial r=1
      with all regions at all times).
    - 2026 is EXCLUDED (only 6 months — unreliable for annual comparison).
    - Pearson r computed on hourly alert-minutes (0–60 per region per hour).
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings("ignore")

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                          "processed", "hourly_matrix.parquet")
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

# Years for correlation matrices (2026 excluded — only 6 months)
YEARS = [2022, 2023, 2024, 2025]

YEAR_TITLES = {
    2022: "2022  (Mar–Dec, partial)",
    2023: "2023",
    2024: "2024",
    2025: "2025",
}

# Geographic cluster definitions for visual annotation
FRONTLINE = ["Donetsk", "Kharkiv", "Sumy", "Zaporizhzhia",
             "Dnipro", "Kherson", "Mykolaiv", "Chernihiv"]
CENTRAL   = ["Poltava", "Kirovohrad", "Cherkasy", "Kyiv obl.", "Kyiv City",
             "Odesa", "Vinnytsia", "Zhytomyr"]
WEST      = ["Khmelnytskyi", "Rivne", "Ternopil", "Volyn", "Chernivtsi",
             "Lviv", "Ivano-Frankivsk", "Zakarpattia"]

DARK   = "#0d1117"
PANEL  = "#161b22"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
GOLD   = "#e3b341"
TEAL   = "#39d353"
ACCENT = "#f78166"
YEAR_COLORS = {2022: "#58a6ff", 2023: TEAL, 2024: GOLD, 2025: ACCENT}

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading hourly matrix...")
hourly_matrix = pd.read_parquet(DATA_PATH)

# Exclude Luhansk
cols = [c for c in hourly_matrix.columns if c != "Luhanska oblast"]
hm   = hourly_matrix[cols].rename(columns=RENAME).copy()
print(f"Regions: {len(hm.columns)} (Luhansk excluded)")

# ── STEP 1: COMPUTE CORRELATIONS ──────────────────────────────────────────────
print("\nComputing correlation matrices by year...")
corr_by_year = {}

for year in YEARS:
    subset = hm[hm.index.year == year]
    # .values.copy() avoids read-only array issue with np.fill_diagonal
    arr = subset.corr(method="pearson").values.copy()
    corr_by_year[year] = pd.DataFrame(arr, index=hm.columns, columns=hm.columns)
    print(f"  {year}: {len(subset):,} hours  |  "
          f"mean r = {arr[np.triu_indices_from(arr, k=1)].mean():.3f}")

# Overall correlation for sorting regions
corr_all_arr = hm.corr(method="pearson").values.copy()
corr_all     = pd.DataFrame(corr_all_arr, index=hm.columns, columns=hm.columns)

# Sort regions by mean correlation with all others (diagonal excluded)
tmp = corr_all_arr.copy()
np.fill_diagonal(tmp, np.nan)
mean_corr   = pd.Series(np.nanmean(tmp, axis=0), index=hm.columns)
region_order = mean_corr.sort_values(ascending=False).index.tolist()

print("\nTop 5 most correlated (mean r with others):")
print(mean_corr.sort_values(ascending=False).head(5).round(3).to_string())
print("\nBottom 5 least correlated:")
print(mean_corr.sort_values(ascending=False).tail(5).round(3).to_string())

# ── STEP 2: PLOT ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
    "axes.edgecolor":  "#30363d", "text.color":  TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
})

fig = plt.figure(figsize=(20, 22))
fig.patch.set_facecolor(DARK)
gs  = gridspec.GridSpec(3, 2, hspace=0.38, wspace=0.25,
                        height_ratios=[1, 1, 0.55], figure=fig)

axes_hm = [
    fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
    fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
]

# ── 2×2 CORRELATION HEATMAPS ──────────────────────────────────────────────────
for ax, year in zip(axes_hm, YEARS):
    ax.set_facecolor(PANEL)
    corr = corr_by_year[year].loc[region_order, region_order]

    im = ax.imshow(
        corr.values, vmin=0, vmax=1,
        cmap="YlOrRd", aspect="auto", interpolation="nearest",
    )

    n = len(region_order)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(region_order, fontsize=6, rotation=90)
    ax.set_yticklabels(region_order, fontsize=6)
    ax.set_title(YEAR_TITLES[year], color=TEXT, fontsize=11, pad=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(colors=MUTED, labelsize=7)
    cbar.set_label("Pearson r", color=MUTED, fontsize=8)

    # Draw dashed rectangles around expected clusters
    for cluster, color in [(FRONTLINE, ACCENT), (CENTRAL, GOLD), (WEST, TEAL)]:
        idxs = [region_order.index(r) for r in cluster if r in region_order]
        if idxs:
            mn, mx = min(idxs) - 0.5, max(idxs) + 0.5
            rect = plt.Rectangle(
                (mn, mn), mx - mn, mx - mn,
                fill=False, edgecolor=color, lw=1.5, ls="--", alpha=0.7,
            )
            ax.add_patch(rect)

    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

# Cluster legend on first panel
axes_hm[0].legend(
    handles=[
        Patch(facecolor="none", edgecolor=ACCENT, lw=1.5, ls="--",
              label="Frontline cluster"),
        Patch(facecolor="none", edgecolor=GOLD,   lw=1.5, ls="--",
              label="Central cluster"),
        Patch(facecolor="none", edgecolor=TEAL,   lw=1.5, ls="--",
              label="Western cluster"),
    ],
    loc="lower right", fontsize=7.5,
    facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, framealpha=0.9,
)

# ── BOTTOM PANEL: MEAN CORRELATION PER REGION PER YEAR ───────────────────────
ax_bar = fig.add_subplot(gs[2, :])
ax_bar.set_facecolor(PANEL)

# Compute mean correlation (excluding self) per region per year
mean_by_year = {}
for year in YEARS:
    tmp = corr_by_year[year].values.copy()
    np.fill_diagonal(tmp, np.nan)
    mean_by_year[year] = pd.Series(
        np.nanmean(tmp, axis=0), index=corr_by_year[year].columns
    )

mean_df = pd.DataFrame(mean_by_year).loc[region_order]

x       = np.arange(len(region_order))
bw      = 0.18
offsets = np.linspace(-3 / 2 * bw, 3 / 2 * bw, 4)

for i, year in enumerate(YEARS):
    alpha = 0.75 if year == 2022 else 1.0
    label = f"{year}{'*' if year == 2022 else ''}"
    ax_bar.bar(
        x + offsets[i], mean_df[year].values,
        width=bw, color=YEAR_COLORS[year], alpha=alpha, label=label, zorder=2,
    )

ax_bar.set_xticks(x)
ax_bar.set_xticklabels(region_order, fontsize=7.5, rotation=45, ha="right")
ax_bar.set_ylabel("Mean correlation with other regions", color=MUTED, fontsize=9)
ax_bar.set_title(
    "Average Inter-Regional Correlation by Year\n"
    "(higher = more 'in sync' with the rest of Ukraine)",
    color=TEXT, fontsize=11, pad=8, loc="left",
)
ax_bar.grid(axis="y", alpha=0.4, zorder=0)
ax_bar.set_xlim(-0.5, len(region_order) - 0.5)
ax_bar.legend(
    fontsize=9, facecolor=PANEL, edgecolor="#30363d",
    labelcolor=TEXT, loc="upper right", ncol=4,
)

# Vertical separators between clusters
for x_sep in [7.5, 15.5]:
    ax_bar.axvline(x_sep, color="#30363d", lw=1.0, ls=":")

ylim_top = ax_bar.get_ylim()[1]
ax_bar.text(3.5,  ylim_top * 0.96, "FRONTLINE",
            color=ACCENT, fontsize=7.5, ha="center", va="top")
ax_bar.text(11.5, ylim_top * 0.96, "CENTRAL",
            color=GOLD,   fontsize=7.5, ha="center", va="top")
ax_bar.text(19.5, ylim_top * 0.96, "WESTERN",
            color=TEAL,   fontsize=7.5, ha="center", va="top")

for spine in ax_bar.spines.values():
    spine.set_edgecolor("#30363d")

# Titles and footer
fig.suptitle(
    "Ukraine Air Raid Alerts — Inter-Regional Correlations by Year",
    fontsize=15, fontweight="bold", color=TEXT, y=0.99,
)
fig.text(
    0.01, 0.002,
    "* 2022: Mar–Dec  |  2026 excluded (6 months only)  |  "
    "Luhansk excluded (permanent alert)  |  "
    "Pearson r on hourly alert-minutes",
    color=MUTED, fontsize=7.5, style="italic",
)

# ── SAVE ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(OUTPUT_DIR, "05_correlations.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close(fig)

print(f"\n✓ Saved: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")

# ── PRINT KEY NUMBERS ─────────────────────────────────────────────────────────
print("\n=== MEAN CORRELATIONS BY YEAR ===")
for year in YEARS:
    tmp  = corr_by_year[year].values.copy()
    vals = tmp[np.triu_indices_from(tmp, k=1)]
    print(f"  {year}: mean={vals.mean():.3f}  "
          f"max={vals.max():.3f}  min={vals.min():.3f}")

print("\n=== TOP 8 MOST CORRELATED PAIRS (2024) ===")
c24  = corr_by_year[2024].copy()
tmp  = c24.values.copy()
np.fill_diagonal(tmp, np.nan)
c24_flat = (pd.DataFrame(tmp, index=c24.index, columns=c24.columns)
            .stack()
            .dropna())
c24_flat = c24_flat[
    c24_flat.index.get_level_values(0) < c24_flat.index.get_level_values(1)
]
print(c24_flat.sort_values(ascending=False).head(8).round(3).to_string())

print("\nProceed to 06_timeseries.py")
