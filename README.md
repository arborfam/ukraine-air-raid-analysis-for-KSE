# Ukraine Air Raid Alerts — Time Series Analysis

Exploratory analysis of air raid alert patterns in Ukraine from March 2022
to June 2026, based on the official dataset by Vadym Klymenko.

---

## About the Project

This project analyzes when, where, and how intensely air raid alerts occur
across Ukraine's 24 oblasts (plus Kyiv City). The focus is descriptive and
structural: understanding patterns, regional differences, and how the alert
landscape has changed over time — not prediction.

**Three analytical questions:**
- Where and when is the alert load highest? (heatmap)
- Are there time-of-day or day-of-week patterns, and have they shifted? (seasonality)
- Which regions tend to be under alert simultaneously? (correlations)

---

## Data

**Source:** [Ukrainian Air Raid Sirens Dataset](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset)
by Vadym Klymenko. Updated daily.

**Coverage:** 15 March 2022 – present. Oblast level.
24 regions included; Crimea absent (no official alert system under occupation).

**Key structural decisions:**
- Oblast-level records only (before December 2025)
- From December 2025: district-level alerts aggregated back to oblast
- Luhansk treated as continuous alert from 4 April 2022 (never cancelled)
- All timestamps converted to `Europe/Kyiv` with full DST handling

See [METHODOLOGY.md](METHODOLOGY.md) for the full decision log.

---

## Key Findings

**1. The time of attacks shifted dramatically.**
In 2022, alert activity peaked at 13:00 Kyiv time. From 2023 onward,
the peak moved to midnight or 01:00 — and stayed there through 2025.
This reflects the tactical shift from daytime missile strikes to
overnight Shahed drone campaigns as the primary mode of attack.

**2. Luhansk is not a data point — it is a different category.**
Since 4 April 2022, Luhansk oblast has been under a continuous,
never-cancelled air raid alert — over 1,500 days at the time of writing.
This is not a statistical anomaly or a technical artifact. It means
there is a part of Ukraine where no one is left to sound the all-clear.

**3. The data changes with the war.**
The dataset underwent three structural breaks: the launch of the official
alert system (March 2022), the permanent open alert in Luhansk (April 2022),
and the introduction of district-level alerts nationwide (December 2025).
Analyzing data about an ongoing war is inseparable from understanding
the war itself — the numbers only make sense with the context.

**4. Time-series forecasting alone cannot predict alerts.**
Prophet models trained on daily alert data show near-zero correlation
(r ≈ 0.07–0.10) between forecast and actual values in the test period.
The model correctly estimates the background level (MAE is acceptable)
but cannot predict when load will rise or fall. Alert patterns are
driven by military decisions, weather, and frontline developments —
none of which are in the data. Any operational forecasting system
would require exogenous variables beyond historical alert records.

---

## Structure

```
ukraine-air-raid-analysis/
│
├── data/
│   ├── raw/                    # source CSV from GitHub (not committed)
│   └── processed/              # daily_matrix.parquet, hourly_matrix.parquet
│
├── notebooks/
│   ├── 01_diagnostic.ipynb     # data quality, duplicates, coverage gaps
│   ├── 02_build_matrices.ipynb # unified alert table, daily & hourly matrices
│   ├── 03_heatmap.ipynb        # regional load by month
│   ├── 04_seasonality.ipynb    # hour-of-day and day-of-week by year
│   ├── 05_correlations.ipynb   # inter-regional correlations by year
│   ├── 06_timeseries.ipynb     # stationarity (ADF), STL decomposition, ACF/PACF
│   └── 07_forecasting.ipynb    # Prophet forecasting for 4 regions
│
├── outputs/
│   └── figures/                # PNG charts from each notebook
│
├── .gitignore
├── requirements.txt
├── README.md
└── METHODOLOGY.md
```

---

## How to Run

```bash
git clone https://github.com/your-username/ukraine-air-raid-analysis
cd ukraine-air-raid-analysis
pip install -r requirements.txt
```

Run notebooks in order: `01` → `02` → `03` → `04` → `05` → `06` → `07`.

Notebook `02` downloads the source data automatically from GitHub
and saves processed matrices to `data/processed/`. All subsequent
notebooks load from there — no internet connection needed after `02`.

---

## Limitations & Caveats

- **Crimea** is absent from the dataset entirely (see Methodology §7)
- **Luhansk** requires special handling and is excluded from seasonality
  and correlation analysis (see Methodology §6)
- **2022** is a partial year (starts March 15); **2026** covers only
  the first half of the year
- The decline in inter-regional correlations over time has two competing
  explanations — more targeted attacks vs. improved alert system precision —
  and this data alone cannot distinguish between them (see Methodology §10)

---

## Requirements

```
pandas
numpy
pytz
pyarrow
matplotlib
seaborn
requests
statsmodels
prophet
```

---

## Methodology

All analytical decisions — data source choice, deduplication logic,
long-alert treatment, Luhansk handling, timezone conversion, matrix
granularity, and interpretation caveats — are documented in
[METHODOLOGY.md](METHODOLOGY.md).

---

## Who Can Use This and How

This analysis is designed for **understanding patterns and informing
decisions** — not for real-time operational systems or automated
responses.

**DSNС / МВС — Shift planning**
Alert activity peaks consistently at 00:00–01:00 Kyiv time and drops
to a minimum at 06:00–08:00 — a pattern stable across 2023–2025.
This provides statistical grounding for scheduling emergency service
shifts based on data rather than intuition.

**UNICEF / Save the Children — Humanitarian logistics**
The regional heatmap identifies which oblasts face sustained high load
(Kharkiv, Sumy, Zaporizhzhia) vs. episodic spikes. Correlation
analysis shows which regions tend to escalate simultaneously —
critical for allocating limited resources across multiple crisis points
at once.

**VoxUkraine / KSE Institute / Texty.org.ua — Data journalism**
The analysis provides quantitative grounding for verifiable claims:
the structural break in October 2022, the 21x difference in total
alert load between Donetsk and Zakarpattia, the disappearance of
day-of-week patterns by 2025. It gives statistical backbone to
reporting without replacing the journalism itself.

**What this analysis cannot do:**
Predict the next alert, support real-time operational decisions,
calculate insurance risk (requires actual damage data, not alert data),
or support military planning (oblast-level granularity is too coarse).

---

## Reference

Pavlyshenko D., Pavlyshenko B. *Predictive Analytics of Air Alerts
in the Russian-Ukrainian War.* arXiv:2411.14625, November 2024.
Uses the same dataset; validates the inter-regional correlation approach.
