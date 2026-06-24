"""
03_heatmap.py
=============
Regional alert load heatmap: region × month.

What this script produces:
    outputs/figures/03_heatmap.png

What it shows:
    - Total alert-hours per region per month (March 2022 – present)
    - Regions sorted by total alert load (highest at top)
    - Annotated with key structural events
    - Side bar showing cumulative total per region

Requires:
    data/processed/daily_matrix.parquet (from 02_build_matrices.py)

Key finding:
    Three distinct intensity bands are visible — permanently high
    frontline regions (Donetsk, Kharkiv, Sumy), episodically high
    central regions, and rarely-affected western regions.
    Luhansk appears as a solid continuous band from April 2022,
    reflecting its never-cancelled alert status.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings("ignore")

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                          "processed", "daily_matrix.parquet")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Short display names for regions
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
    "Luhanska oblast":          "Luhansk",
}

# Regions highlighted in red in the sidebar bar chart
FRONTLINE = {
    "Donetsk", "Kharkiv", "Sumy", "Zaporizhzhia",
    "Kherson", "Mykolaiv", "Dnipro", "Luhansk",
}

# Key events annotated on the time axis
EVENTS = [
    ("2022-10-01", "Mass infrastructure\nstrikes begin", "#e3b341"),
    ("2023-05-01", "Shahed drone\nescalation",           "#39d353"),
    ("2024-08-01", "Kursk incursion\n& response",        "#f78166"),
]

# Colour palette
DARK   = "#0d1117"
PANEL  = "#161b22"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
GOLD   = "#e3b341"
TEAL   = "#39d353"
ACCENT = "#f78166"

UKRAINE_CMAP = LinearSegmentedColormap.from_list(
    "ukraine",
    ["#0d1117", "#0d2137", "#1a4a7a", "#2171b5",
     "#e3b341", "#f78166", "#ff4444"],
    N=256,
)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading daily matrix...")
daily_matrix = pd.read_parquet(DATA_PATH)
daily_matrix = daily_matrix.rename(columns=RENAME)

# ── STEP 1: AGGREGATE TO MONTHLY (hours) ──────────────────────────────────────
print("Aggregating to monthly alert-hours...")
monthly = daily_matrix.resample("MS").sum() / 60   # minutes → hours
print(f"Monthly matrix: {monthly.shape[0]} months × {monthly.shape[1]} regions")

# ── STEP 2: SORT REGIONS BY TOTAL LOAD ───────────────────────────────────────
total_by_region = monthly.sum().sort_values(ascending=False)
region_order    = total_by_region.index.tolist()   # highest first

print("\nTop 5 regions by total alert-hours:")
print(total_by_region.head(5).round(0).to_string())

# Pivot for heatmap: regions as rows, months as columns
heatmap_data = monthly[region_order].T

# ── STEP 3: PLOT ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
    "axes.edgecolor":  "#30363d", "text.color":  TEXT,
    "xtick.color": MUTED,  "ytick.color": TEXT,
    "font.family": "DejaVu Sans",
})

fig, ax = plt.subplots(figsize=(22, 10))
fig.patch.set_facecolor(DARK)

# Heatmap
im = ax.imshow(
    heatmap_data.values,
    aspect="auto",
    cmap=UKRAINE_CMAP,
    interpolation="nearest",
)

# Y axis — region names
ax.set_yticks(range(len(heatmap_data.index)))
ax.set_yticklabels(heatmap_data.index, fontsize=9.5)

# X axis — month labels at every January and July
x_ticks, x_labels = [], []
for i, dt in enumerate(heatmap_data.columns):
    if dt.month in [1, 7]:
        x_ticks.append(i)
        x_labels.append(
            dt.strftime("%b\n%Y") if dt.month == 1 else dt.strftime("%b")
        )
ax.set_xticks(x_ticks)
ax.set_xticklabels(x_labels, fontsize=8.5, color=MUTED)
ax.tick_params(axis="x", length=3)

# Colorbar
cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, aspect=30)
cbar.set_label("Alert-hours / month", color=TEXT, fontsize=10)
cbar.ax.tick_params(colors=MUTED, labelsize=8)

# Annotate key events on time axis
for date_str, label, color in EVENTS:
    dt      = pd.Timestamp(date_str)
    col_idx = heatmap_data.columns.get_indexer([dt], method="nearest")[0]
    ax.axvline(col_idx, color=color, lw=1.5, ls="--", alpha=0.8)
    ax.text(
        col_idx + 0.3, -1.2, label,
        color=color, fontsize=7.5, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.2", facecolor=DARK,
                  alpha=0.7, edgecolor="none"),
    )

# Year separator lines
for dt in heatmap_data.columns:
    if dt.month == 1:
        col_idx = list(heatmap_data.columns).index(dt)
        ax.axvline(col_idx - 0.5, color="#30363d", lw=1.0, alpha=0.8)

# Luhansk annotation — explain the solid band
luh_idx = heatmap_data.index.tolist().index("Luhansk")
ax.annotate(
    "Continuous alert\nsince Apr 2022\n(occupation)",
    xy=(3, luh_idx),
    xytext=(8, luh_idx - 2.5),
    color=ACCENT, fontsize=7.5,
    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2),
    bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK,
              alpha=0.8, edgecolor=ACCENT),
)

# Sidebar: total alert-hours bar chart
ax2 = ax.inset_axes([1.13, 0, 0.18, 1])
ax2.set_facecolor(PANEL)

total_reordered = total_by_region[region_order]
bar_colors = [
    ACCENT if r in FRONTLINE else "#58a6ff"
    for r in region_order
]
ax2.barh(
    range(len(total_reordered)), total_reordered.values,
    color=bar_colors, alpha=0.85, height=0.7,
)
ax2.set_yticks([])
ax2.set_ylim(-0.5, len(total_reordered) - 0.5)
ax2.set_xlabel("Total hours", color=MUTED, fontsize=8)
ax2.tick_params(colors=MUTED, labelsize=7.5)
ax2.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k")
)
for i, v in enumerate(total_reordered.values):
    ax2.text(v + 50, i, f"{v:,.0f}h", va="center", fontsize=7, color=MUTED)
for spine in ax2.spines.values():
    spine.set_edgecolor("#30363d")

# Legend
legend_elements = [
    Patch(facecolor=ACCENT,    label="Frontline / high-impact regions"),
    Patch(facecolor="#58a6ff", label="Other regions"),
]
ax.legend(
    handles=legend_elements, loc="lower left",
    fontsize=8, facecolor=PANEL, edgecolor="#30363d",
    labelcolor=TEXT, framealpha=0.9,
)

# Titles and labels
ax.set_title(
    "Ukraine Air Raid Alerts — Regional Load by Month  "
    "(March 2022 – June 2026)",
    fontsize=14, fontweight="bold", color=TEXT, pad=28, loc="left",
)
ax.set_xlabel("Month", color=MUTED, fontsize=10, labelpad=8)
ax.set_ylabel(
    "Region  (sorted by total alert-hours ↓)",
    color=MUTED, fontsize=10, labelpad=10,
)
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")

# ── SAVE ──────────────────────────────────────────────────────────────────────
fig.tight_layout(rect=[0, 0, 0.88, 1])
out_path = os.path.join(OUTPUT_DIR, "03_heatmap.png")
fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=DARK)
plt.close(fig)

print(f"\n✓ Saved: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")
print("Proceed to 04_seasonality.py")
