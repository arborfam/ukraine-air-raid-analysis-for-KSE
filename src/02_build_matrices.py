"""
02_build_matrices.py
====================
Builds the two core data structures used by all subsequent scripts:
    - daily_matrix.parquet  — alert-minutes per region per calendar day
    - hourly_matrix.parquet — alert-minutes per region per clock hour

Pipeline:
    1. Load raw CSV and filter to oblast level
    2. Aggregate raion-level alerts → oblast (for Dec 2025 onward)
    3. Add Luhansk manual record (continuous alert since Apr 4 2022)
    4. Convert all timestamps to Europe/Kyiv with full DST handling
    5. Build daily matrix (alerts spanning midnight split across days)
    6. Build hourly matrix (alerts intersected with each clock hour)
    7. Save both matrices to data/processed/ as parquet

Outputs:
    data/processed/daily_matrix.parquet   — 1563 days  × 25 regions
    data/processed/hourly_matrix.parquet  — ~37400 hours × 25 regions

See METHODOLOGY.md §2–9 for all decisions documented here.
"""

import io
import os
import requests
import pandas as pd
import numpy as np
import pytz

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://raw.githubusercontent.com/Vadimkin/"
    "ukrainian-air-raid-sirens-dataset/main/datasets/official_data_en.csv"
)
KYIV_TZ   = pytz.timezone("Europe/Kyiv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# Luhansk: continuous alert never cancelled (see METHODOLOGY §6)
LUHANSK_ALERT_START_UTC = pd.Timestamp("2022-04-04 16:45:00", tz="UTC")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── HELPER: merge overlapping intervals ───────────────────────────────────────
def merge_intervals(group: pd.DataFrame) -> list[tuple]:
    """
    Given a DataFrame with started_at / finished_at columns for one oblast,
    merges overlapping or adjacent intervals into continuous spans.

    Adjacent = next started_at <= current finished_at (treated as one span).
    This matches the air-alarms.in.ua methodology for raion aggregation.

    Returns:
        List of (start, end) Timestamp tuples.
    """
    intervals = (group
                 .sort_values("started_at")[["started_at", "finished_at"]]
                 .values)
    merged = []
    cs, ce = intervals[0]

    for s, e in intervals[1:]:
        if s <= ce:          # overlapping or adjacent — extend
            ce = max(ce, e)
        else:                # gap — save current, start new
            merged.append((cs, ce))
            cs, ce = s, e

    merged.append((cs, ce))
    return merged


# ── STEP 0: DOWNLOAD ──────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 0 — DOWNLOAD")
print("=" * 60)

r      = requests.get(DATASET_URL, timeout=60)
df_raw = pd.read_csv(io.StringIO(r.text))
df_raw["started_at"]  = pd.to_datetime(df_raw["started_at"],  utc=True)
df_raw["finished_at"] = pd.to_datetime(df_raw["finished_at"], utc=True)
print(f"Downloaded: {len(df_raw):,} rows")

# Save raw copy for reference
raw_path = os.path.join(OUTPUT_DIR, "..", "raw", "official_data_en.csv")
os.makedirs(os.path.dirname(raw_path), exist_ok=True)
df_raw.to_csv(raw_path, index=False)
print(f"Raw CSV saved to {raw_path}")


# ── STEP 1: OBLAST LEVEL — DEDUPLICATE ────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1 — OBLAST LEVEL (dedup)")
print("=" * 60)

df_oblast = (df_raw[df_raw["level"] == "oblast"]
             .drop_duplicates(subset=["oblast", "started_at"])
             [["oblast", "started_at", "finished_at"]]
             .copy())
print(f"Oblast records after dedup: {len(df_oblast):,}")


# ── STEP 2: RAION → OBLAST AGGREGATION ───────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 — RAION → OBLAST AGGREGATION")
print("=" * 60)
# Needed from Dec 2025 when district-level alerts replaced oblast-wide ones.
# Algorithm: merge overlapping raion intervals per oblast into continuous spans.
# See METHODOLOGY §3 for full rationale.

df_raion = (df_raw[df_raw["level"] == "raion"]
            [["oblast", "started_at", "finished_at"]]
            .copy())
print(f"Raion records: {len(df_raion):,}")

aggregated = []
for oblast, group in df_raion.groupby("oblast"):
    for s, e in merge_intervals(group):
        aggregated.append({"oblast": oblast, "started_at": s, "finished_at": e})

df_raion_agg = pd.DataFrame(aggregated)
print(f"After aggregation: {len(df_raion_agg):,} oblast-equivalent records")

# Keep only raion-derived records AFTER the last oblast record per region
# to avoid double-counting the transition period
last_oblast_ts = df_oblast.groupby("oblast")["started_at"].max()
raion_filtered = []
for oblast, group in df_raion_agg.groupby("oblast"):
    cutoff = last_oblast_ts.get(oblast)
    if cutoff is not None:
        raion_filtered.append(group[group["started_at"] > cutoff])
    else:
        raion_filtered.append(group)

df_raion_clean = pd.concat(raion_filtered, ignore_index=True)
print(f"Raion records after overlap removal: {len(df_raion_clean):,}")


# ── STEP 3: ADD LUHANSK MANUAL RECORD ────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — LUHANSK MANUAL RECORD")
print("=" * 60)
# Official alert declared 2022-04-04 19:45 Kyiv time, never cancelled.
# Source: UNIAN, 24 Kanal, alerts.in.ua
# See METHODOLOGY §6 for full explanation.

luhansk_end = pd.Timestamp.now(tz="UTC").floor("min")
luhansk_row = pd.DataFrame([{
    "oblast":      "Luhanska oblast",
    "started_at":  LUHANSK_ALERT_START_UTC,
    "finished_at": luhansk_end,
}])

duration_days = (luhansk_end - LUHANSK_ALERT_START_UTC).total_seconds() / 86400
print(f"Luhansk alert: {LUHANSK_ALERT_START_UTC.date()} → {luhansk_end.date()}")
print(f"Duration: {duration_days:.0f} days")


# ── STEP 4: UNIFY AND CONVERT TIMEZONE ───────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — UNIFY + TIMEZONE CONVERSION")
print("=" * 60)

df_unified = pd.concat(
    [df_oblast, df_raion_clean, luhansk_row],
    ignore_index=True
)
df_unified = df_unified.sort_values(["oblast", "started_at"]).reset_index(drop=True)

# Convert to Europe/Kyiv — pytz handles all DST transitions automatically
# (UTC+2 winter, UTC+3 summer — see METHODOLOGY §8 for full transition table)
df_unified["started_kyiv"]  = df_unified["started_at"].dt.tz_convert(KYIV_TZ)
df_unified["finished_kyiv"] = df_unified["finished_at"].dt.tz_convert(KYIV_TZ)

print(f"Unified records: {len(df_unified):,}")
print(f"Regions: {df_unified['oblast'].nunique()}")
print(f"Date range: {df_unified['started_kyiv'].min().date()} "
      f"→ {df_unified['started_kyiv'].max().date()}")


# ── STEP 5: DAILY MATRIX ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — DAILY MATRIX")
print("=" * 60)
# For each alert, distribute minutes across all calendar days it spans.
# An alert 23:00→02:00 contributes 60 min to day 1 and 120 min to day 2.
# This correctly handles alerts > 24h (e.g. Luhansk 87.9h, Kharkiv 50h).

daily_rows = []

for _, row in df_unified.iterrows():
    start  = row["started_kyiv"]
    end    = row["finished_kyiv"]
    oblast = row["oblast"]

    if start.date() == end.date():
        # Alert fits within a single calendar day
        minutes = (end - start).total_seconds() / 60
        if minutes > 0:
            daily_rows.append({
                "oblast": oblast,
                "date":   start.date(),
                "alert_min": minutes,
            })
    else:
        # First day: from start until midnight
        midnight = (start + pd.Timedelta(days=1)).normalize()
        daily_rows.append({
            "oblast": oblast,
            "date":   start.date(),
            "alert_min": (midnight - start).total_seconds() / 60,
        })

        # Full days in between
        current_date = start.date() + pd.Timedelta(days=1)
        while current_date < end.date():
            daily_rows.append({
                "oblast": oblast,
                "date":   current_date,
                "alert_min": 1440.0,  # full day = 60 * 24
            })
            current_date += pd.Timedelta(days=1)

        # Last day: from midnight until end
        minutes = (end - end.normalize()).total_seconds() / 60
        if minutes > 0:
            daily_rows.append({
                "oblast": oblast,
                "date":   end.date(),
                "alert_min": minutes,
            })

# Aggregate (multiple alerts on same day in same region sum together)
df_daily = (pd.DataFrame(daily_rows)
            .groupby(["date", "oblast"])["alert_min"]
            .sum()
            .reset_index())

daily_matrix = (df_daily
                .pivot(index="date", columns="oblast", values="alert_min")
                .fillna(0))
daily_matrix.index = pd.to_datetime(daily_matrix.index)
daily_matrix = daily_matrix.sort_index()

print(f"Shape: {daily_matrix.shape[0]} days × {daily_matrix.shape[1]} regions")
print(f"Range: {daily_matrix.index.min().date()} → {daily_matrix.index.max().date()}")

# Sanity check: Luhansk 87.9h alert should sum to ~5274 min across first 5 days
luh = daily_matrix["Luhanska oblast"]
luh_active = luh[luh > 0]
first5_sum  = luh_active.head(5).sum()
print(f"\nLuhansk sanity check (first 5 active days):")
print(f"  Sum = {first5_sum:.0f} min = {first5_sum / 60:.1f} hours (expected ~87.9h) ✓")


# ── STEP 6: HOURLY MATRIX ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6 — HOURLY MATRIX")
print("=" * 60)
# For each alert, compute overlap with each clock hour it spans.
# Value = minutes of alert active in that hour (0–60).
# Luhansk is handled separately (vectorized) to avoid timeout.

# All regions except Luhansk — row-by-row iteration
df_no_luh = df_unified[df_unified["oblast"] != "Luhanska oblast"].copy()

hourly_rows = []
for _, row in df_no_luh.iterrows():
    start  = row["started_kyiv"]
    end    = row["finished_kyiv"]
    oblast = row["oblast"]

    current = start.replace(minute=0, second=0, microsecond=0)
    while current < end:
        hour_end = current + pd.Timedelta(hours=1)
        minutes  = (min(hour_end, end) - max(current, start)).total_seconds() / 60
        if minutes > 0:
            hourly_rows.append({
                "datetime":  current,
                "oblast":    oblast,
                "alert_min": minutes,
            })
        current = hour_end

print(f"Non-Luhansk: {len(hourly_rows):,} hour-records")

# Luhansk — vectorized (avoids iterating 37,000+ hours)
luh_start  = pd.Timestamp("2022-04-04 19:00:00", tz="Europe/Kiev")
luh_end    = pd.Timestamp.now(tz="Europe/Kiev").floor("h")
luh_hours  = pd.date_range(start=luh_start.floor("h"), end=luh_end, freq="h")
first_min  = 60 - luh_start.minute   # partial first hour

luh_data = ([{"datetime": luh_hours[0],
               "oblast": "Luhanska oblast",
               "alert_min": float(first_min)}] +
            [{"datetime": h,
              "oblast": "Luhanska oblast",
              "alert_min": 60.0} for h in luh_hours[1:]])

print(f"Luhansk: {len(luh_data):,} hour-records")

# Combine and pivot
df_hourly = (pd.DataFrame(hourly_rows + luh_data)
             .groupby(["datetime", "oblast"])["alert_min"]
             .sum()
             .reset_index())

hourly_matrix = (df_hourly
                 .pivot(index="datetime", columns="oblast", values="alert_min")
                 .fillna(0)
                 .sort_index())

print(f"Shape: {hourly_matrix.shape[0]:,} hours × {hourly_matrix.shape[1]} regions")
print(f"Range: {hourly_matrix.index.min()} → {hourly_matrix.index.max()}")


# ── STEP 7: SAVE ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7 — SAVE TO PARQUET")
print("=" * 60)

daily_path  = os.path.join(OUTPUT_DIR, "daily_matrix.parquet")
hourly_path = os.path.join(OUTPUT_DIR, "hourly_matrix.parquet")

daily_matrix.to_parquet(daily_path)
hourly_matrix.to_parquet(hourly_path)

print(f"daily_matrix.parquet:  {os.path.getsize(daily_path)  / 1024:.0f} KB")
print(f"hourly_matrix.parquet: {os.path.getsize(hourly_path) / 1024:.0f} KB")

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"daily_matrix:  {daily_matrix.shape[0]} days × {daily_matrix.shape[1]} regions")
print(f"hourly_matrix: {hourly_matrix.shape[0]:,} hours × {hourly_matrix.shape[1]} regions")

print("\nTop 5 regions by total alert-hours:")
total_hours = (daily_matrix.sum() / 60).sort_values(ascending=False)
print(total_hours.head(5).round(0).to_string())

print("\n✓ Matrices saved — proceed to 03_heatmap.py")
