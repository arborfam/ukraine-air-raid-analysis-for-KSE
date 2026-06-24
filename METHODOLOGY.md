# Methodology & Decision Log

This document records every analytical decision made in this project,
why it was made, and what its limitations are. The goal is full
reproducibility and honest interpretation of results.

---

## 1. Data Source

**Source:** Official dataset by Vadym Klymenko
https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset

**File used:** `official_data_en.csv`

**Why official and not volunteer dataset:**
The volunteer dataset (via eTryvoga Telegram channel) starts earlier
(25 February 2022) but contains ~5% "naive" records where `finished_at`
is estimated as `started_at + 30 minutes` due to missing end signals.
The official dataset starts 15 March 2022 and has no estimated values.
For time series analysis, data integrity outweighs coverage.

---

## 2. Level Filter: Oblast Only (until Nov 2025)

The dataset contains three geographic levels: `oblast`, `raion`, `hromada`.

**Decision:** Use `oblast` level as the primary unit of analysis.

**Why:** Oblast is the only level with consistent coverage across the
entire time range. Raion and hromada records are sparse and
geographically incomplete before mid-2025.

---

## 3. Structural Break: Raion-Level Alerts (December 2025)

On 15 December 2025, the Ukrainian Cabinet of Ministers introduced
district-level (raion) air raid alerts across the country, replacing
the oblast-wide system. This is reflected in the dataset as a sharp
drop in `oblast`-level records and a surge in `raion`-level records
from November–December 2025 onward.

**Decision:** For records after the last `oblast` entry per region,
aggregate `raion` records back to `oblast` level using the
**merge overlapping intervals** algorithm:

1. Sort all raion alerts for a given oblast by `started_at`
2. Merge overlapping or adjacent intervals (next `started_at` ≤ current `finished_at`)
3. Each merged interval is treated as one oblast-level alert

**Rationale:** This matches the methodology used by air-alarms.in.ua:
"regardless of how many districts are under alert, what matters is the
continuous time interval during which at least one district in the
oblast was under alert."

**Limitation:** This aggregation may undercount short gaps between
district alerts that would not have existed under the old system,
slightly inflating total alert duration for the post-December 2025 period.

---

## 4. Deduplication

The raw `oblast`-level data contains ~50% duplicate rows
(64,921 duplicates out of 130,053 records). Duplicates are defined as
rows with identical `(oblast, started_at)` pairs.

**Decision:** Remove duplicates, keeping the first occurrence.

**Note:** This is likely an artifact of the data collection pipeline
(same alert recorded from multiple Telegram sources).

---

## 5. Long Alerts (> 24 hours)

13 records have duration exceeding 24 hours (0.02% of data).
All are from frontline or occupied regions:
Kharkiv (5 records), Donetsk (3), Chernihiv (2), Sumy (2), Luhansk (1).

**Decision:** Retain all records as genuine events.

**Rationale:** In frontline regions, continuous multi-day alert states
are operationally plausible and documented. Removing them would
systematically undercount the most affected regions.

**Implementation:** The matrix construction algorithm distributes
alert minutes across all calendar days spanned by the alert,
so a 50-hour alert correctly contributes to 3 different days
(or hours in the hourly matrix).

---

## 6. Luhansk Oblast

The official dataset contains only 2 records for Luhansk oblast —
both on 24–28 March 2022 (87.9 hours). This is not missing data;
it reflects the operational reality:

- A second official alert was declared on **4 April 2022 at 19:45 Kyiv time**
- Due to occupation and active combat, the "all-clear" signal was
  never issued and the alert has remained open ever since
- Source: UNIAN, 24 Kanal, alerts.in.ua

**Decision:** Manually add one record:
`started_at = 2022-04-04 16:45 UTC`, `finished_at = current date`

This is treated as a continuous active alert, contributing 1,440
minutes per day to the daily matrix from April 2022 onward.

**Important note for interpretation:** Luhansk's total alert-hours
(~37,000 h) vastly exceed all other regions purely because of this
one never-closed alert. It reflects permanent occupation and danger,
not comparable alert activity to other regions.

**Luhansk is excluded from:**
- Seasonality analysis (hour-of-day, day-of-week) — its constant
  signal adds 60 minutes to every single hour, flattening all patterns
- Correlation analysis — a permanently active signal produces
  artificially high correlations with all other regions

---

## 7. Crimea

Crimea is entirely absent from the dataset.

**Why:** Since 2014 annexation, Crimea has operated under Russian
administration which does not maintain the Ukrainian official alert
system. There is no centralized air raid warning infrastructure
connected to Ukrainian authorities.

**Decision:** Crimea is not included in the analysis. This is
documented as a data gap, not a finding.

**What this means:** The analysis covers 24 of Ukraine's 25 oblasts
(plus Kyiv City). Crimea's absence is a structural limitation of
the data source, not an analytical choice.

---

## 8. Timezone Handling

All timestamps in the source data are stored in UTC.

**Decision:** Convert to `Europe/Kyiv` timezone using the `pytz`
library, which applies the full DST transition table automatically.

**DST transitions in the dataset period:**

| Date | Transition | Offset |
|------|-----------|--------|
| 27 Mar 2022 | Spring forward | UTC+2 → UTC+3 |
| 30 Oct 2022 | Fall back | UTC+3 → UTC+2 |
| 26 Mar 2023 | Spring forward | UTC+2 → UTC+3 |
| 29 Oct 2023 | Fall back | UTC+3 → UTC+2 |
| 31 Mar 2024 | Spring forward | UTC+2 → UTC+3 |
| 27 Oct 2024 | Fall back | UTC+3 → UTC+2 |
| 30 Mar 2025 | Spring forward | UTC+2 → UTC+3 |
| 26 Oct 2025 | Fall back | UTC+3 → UTC+2 |
| 29 Mar 2026 | Spring forward | UTC+2 → UTC+3 |

**Note:** In July 2024 the Ukrainian parliament voted to abolish DST,
but President Zelensky did not sign the law. Ukraine continues to
observe DST as of the time of this analysis.

**Why this matters:** A fixed UTC+2 or UTC+3 offset would misplace
alerts by one hour for roughly half the dataset. Hourly patterns
(peak attack times) are directly affected by incorrect timezone handling.

---

## 9. Matrix Construction

Two matrices are built from the unified alert table:

**Daily matrix** (`daily_matrix.parquet`)
- Shape: 1,563 days × 25 regions
- Values: total alert-minutes per region per calendar day
- Alerts spanning midnight are split proportionally across days

**Hourly matrix** (`hourly_matrix.parquet`)
- Shape: ~37,400 hours × 25 regions
- Values: alert-minutes per region per clock hour (0–60)
- Alerts are intersected with each clock hour

**Why not minute-level matrix (as used in the reference paper):**
A minute-level matrix for 25 regions over 4+ years would contain
~53 million rows. On hardware with 16 GB RAM, this leaves insufficient
memory for analysis operations. The hourly matrix captures 95% of
the same analytical information at 1/60th the size.

---

## 10. Interpreting the Decline in Inter-Regional Correlations

Inter-regional alert correlations decline steadily from 2022 to 2025:
0.576 → 0.533 → 0.391 → 0.301.

**Two competing hypotheses:**

**Hypothesis A (tactical):** Russian attacks became more targeted and
localized over time — more Shahed drone strikes on specific regions,
fewer massive nationwide missile salvos that trigger alerts everywhere.

**Hypothesis B (systemic):** The alert system improved and stopped
over-broadcasting. In 2022, any detected threat triggered alerts
across many regions simultaneously as a precaution. By 2024–2025,
better tracking meant alerts were more precisely scoped.

**Why we cannot fully distinguish them from this data:**
Both hypotheses predict the same observable outcome — falling
inter-regional correlations. Distinguishing them would require:
- Actual missile/drone trajectory data
- Internal alert system configuration changes over time
- Comparison of alert zones vs. confirmed impact zones

**What the data does suggest:**
The decline begins in 2023–2024, well before the official introduction
of district-level alerts in December 2025. This implies the tactical
change (Hypothesis A) contributes to the pattern, not just the
systemic change (Hypothesis B). Both factors are likely real and
mutually reinforcing.

**Recommended caution:** Any interpretation of falling correlations
as purely "more precise attacks" or purely "better alert system"
is an overstatement. The honest answer is: probably both, and we
cannot quantify their relative contributions from this dataset alone.

---

## 11. Years 2022 and 2026 Are Partial

- **2022:** Data begins 15 March 2022. The first 7 weeks of the
  full-scale invasion (24 Feb – 14 Mar) are not in the official dataset.
- **2026:** Data extends to the current date (~June 2026 at time of writing).
  Only 6 months are available.

Both years are included in visualizations with explicit labels
indicating their partial nature. They are excluded from annual
comparisons where equal time coverage is required (e.g. correlation
analysis uses 2022–2025 only; 2026 is omitted).

---

## 12. Forecasting Methodology (Prophet)

### Model setup

Facebook Prophet was used to forecast daily alert-minutes for four
regions: Kharkiv, Kyiv City, Lviv, Donetsk. These represent four
distinct alert profiles: permanently high frontline load, moderate
central load, sparse western load, and structurally disrupted
frontline load.

**Train/test split:**
- Train: 15 March 2022 – 31 January 2026 (1,419 days)
- Test:  1 February 2026 – 23 June 2026 (143 days)

**Model parameters:**
- Weekly and yearly seasonality enabled; daily seasonality disabled
- `changepoint_prior_scale=0.3` (flexible trend)
- Two known changepoints added explicitly:
  - 10 October 2022 (start of mass infrastructure strikes)
  - 15 December 2025 (introduction of district-level alerts)
- 80% uncertainty interval

### Metrics: why MAE, RMSE, and Correlation — not MAPE

MAPE (Mean Absolute Percentage Error) was explicitly rejected for
this dataset. Our data contains structural zeros — days with no
alerts — especially in western regions like Lviv. MAPE divides by
the actual value, so when actual = 0, the metric is undefined or
infinite. This produces numbers like 3965% that say more about the
frequency of zero days than about forecast quality.

**Three metrics used instead:**

**MAE (Mean Absolute Error)** — average error in minutes per day.
Interpretable, not affected by zeros. Tells us: on average, how
wrong is the forecast in absolute terms?

**RMSE (Root Mean Squared Error)** — always ≥ MAE because it
squares errors before averaging, penalizing large misses more.
The RMSE/MAE ratio reveals error distribution: ratio near 1.0
means errors are uniform; ratio > 2.0 means a few catastrophic
days dominate. For our data, all regions showed ratios between
1.1 and 1.9 — errors are relatively uniform, with Lviv slightly
higher due to rare but intense mass-strike days.

**Correlation (r)** — does the forecast track the direction of
change? Values near 0 mean the model cannot predict when load
will rise or fall, even if it estimates the average level correctly.

### Results and honest interpretation

| Region | MAE | RMSE | RMSE/MAE | r |
|--------|-----|------|----------|---|
| Kharkiv | 348 min/day | 386 | 1.11 | 0.076 |
| Kyiv City | 108 min/day | 124 | 1.15 | 0.102 |
| Lviv | 34 min/day | 63 | 1.87 | 0.093 |
| Donetsk | 427 min/day | 515 | 1.20 | -0.117 |

**The critical finding:** all four regions show correlation near zero
(r ≈ 0.07–0.10), and Donetsk shows slightly negative correlation.
This means Prophet cannot predict *when* alert load will rise or fall
— it can estimate the average level but not the dynamics.

**Why:** alert patterns are driven by decisions made outside the time
series — military planning, weather conditions, drone/missile
inventory, frontline developments. None of these variables are
present in our dataset. A time-series-only model has no access to
the information that actually determines tomorrow's alerts.

**What Prophet does capture:** the long-term trend and weekly
seasonality structure. The low MAE (relative to the series mean)
reflects this — the model is right about the "background level"
but wrong about day-to-day fluctuations.

**Conclusion:** Prophet is useful here as a descriptive tool —
its trend and seasonality components reveal structure in the data.
As a predictive tool for operational use, it is insufficient without
additional exogenous variables (frontline activity, missile launch
detection, etc.).

---

## 13. Reference

Pavlyshenko D., Pavlyshenko B. *Predictive Analytics of Air Alerts
in the Russian-Ukrainian War.* arXiv:2411.14625v1, November 2024.
https://arxiv.org/html/2411.14625v1

This paper uses the same dataset and validates several of our
methodological choices: binary hourly time series, inter-regional
correlation analysis, and the finding that adjacent regions show
higher correlations than distant ones.
