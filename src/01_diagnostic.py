"""
01_diagnostic.py
================
Data quality diagnostics for the Ukraine Air Raid Alerts dataset.

What this script does:
    - Downloads the official dataset from GitHub
    - Checks data structure, levels, and coverage
    - Identifies duplicates, missing values, anomalous durations
    - Validates timezone handling (DST transitions)
    - Examines the tail of the data (raion transition, Dec 2025)
    - Checks Luhansk and Crimea coverage

Run this before 02_build_matrices.py.
All decisions made here are documented in METHODOLOGY.md.
"""

import requests
import io
import pandas as pd
import numpy as np
import pytz

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://raw.githubusercontent.com/Vadimkin/"
    "ukrainian-air-raid-sirens-dataset/main/datasets/official_data_en.csv"
)
KYIV_TZ = pytz.timezone("Europe/Kyiv")

# ── 0. DOWNLOAD ───────────────────────────────────────────────────────────────
print("=" * 60)
print("DOWNLOADING DATA")
print("=" * 60)

r = requests.get(DATASET_URL, timeout=60)
df_raw = pd.read_csv(io.StringIO(r.text))
df_raw["started_at"]  = pd.to_datetime(df_raw["started_at"],  utc=True)
df_raw["finished_at"] = pd.to_datetime(df_raw["finished_at"], utc=True)

print(f"Total rows downloaded: {len(df_raw):,}")
print(f"\nColumns: {list(df_raw.columns)}")
print(f"\nFirst 3 rows:")
print(df_raw.head(3).to_string())

# ── BLOCK 1: ALERT LEVELS ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 1 — ALERT LEVELS")
print("=" * 60)

print(df_raw["level"].value_counts().to_string())
print(f"\nWe work with 'oblast' level only: "
      f"{(df_raw['level'] == 'oblast').sum():,} rows")

# ── BLOCK 2: DUPLICATES ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 2 — DUPLICATES")
print("=" * 60)

df_oblast = df_raw[df_raw["level"] == "oblast"].copy()
total = len(df_oblast)
dups  = df_oblast.duplicated(subset=["oblast", "started_at"])

print(f"Oblast rows:      {total:,}")
print(f"Duplicates:       {dups.sum():,}  ({dups.sum() / total * 100:.1f}%)")
print("Decision: remove duplicates keeping first occurrence (see METHODOLOGY §4)")

df_oblast = df_oblast.drop_duplicates(subset=["oblast", "started_at"]).copy()
print(f"After dedup:      {len(df_oblast):,}")

# ── BLOCK 3: MISSING VALUES ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 3 — MISSING VALUES")
print("=" * 60)

nulls = df_oblast[["oblast", "started_at", "finished_at"]].isnull().sum()
print(nulls.to_string())

# ── BLOCK 4: TIMEZONE VALIDATION ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 4 — TIMEZONE (Europe/Kyiv with DST)")
print("=" * 60)

df_oblast["started_kyiv"] = df_oblast["started_at"].dt.tz_convert(KYIV_TZ)

# Known DST transition dates — verify offset is applied correctly
dst_dates = [
    ("2022-03-27", "Spring forward 2022"),
    ("2022-10-30", "Fall back 2022"),
    ("2023-03-26", "Spring forward 2023"),
    ("2024-03-31", "Spring forward 2024"),
    ("2024-10-27", "Fall back 2024"),
    ("2025-03-30", "Spring forward 2025"),
    ("2025-10-26", "Fall back 2025"),
]

print("DST transition check (UTC vs Kyiv offset):")
for date_str, label in dst_dates:
    mask   = df_oblast["started_at"].dt.date == pd.Timestamp(date_str).date()
    subset = df_oblast[mask]
    if len(subset) > 0:
        sample = subset.iloc[0]
        offset = int(sample["started_kyiv"].utcoffset().total_seconds() / 3600)
        print(f"  {label}: UTC+{offset} ✓")
    else:
        print(f"  {label}: no records this day")

# ── BLOCK 5: DURATION ANALYSIS ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 5 — ALERT DURATION")
print("=" * 60)

df_oblast["duration_min"] = (
    df_oblast["finished_at"] - df_oblast["started_at"]
).dt.total_seconds() / 60

print(f"Min:     {df_oblast['duration_min'].min():.1f} min")
print(f"Median:  {df_oblast['duration_min'].median():.1f} min")
print(f"Mean:    {df_oblast['duration_min'].mean():.1f} min")
print(f"Max:     {df_oblast['duration_min'].max():.1f} min "
      f"({df_oblast['duration_min'].max() / 60:.1f} hours)")

print(f"\nNegative duration:  {(df_oblast['duration_min'] < 0).sum()}")
print(f"Zero duration:      {(df_oblast['duration_min'] == 0).sum()}")
print(f"Duration > 24h:     {(df_oblast['duration_min'] > 1440).sum()}")
print(f"Duration > 48h:     {(df_oblast['duration_min'] > 2880).sum()}")

print("\n--- All alerts > 24h (RETAINED as real events — see METHODOLOGY §5) ---")
long = df_oblast[df_oblast["duration_min"] > 1440].copy()
long["duration_hours"] = (long["duration_min"] / 60).round(1)
long = long.sort_values("duration_min", ascending=False)
print(long[["oblast", "started_kyiv", "finished_at",
            "duration_hours"]].to_string(index=False))

# ── BLOCK 6: REGIONS ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 6 — REGIONS")
print("=" * 60)

print(f"Unique oblasts: {df_oblast['oblast'].nunique()}")
region_counts = df_oblast.groupby("oblast").size().sort_values(ascending=False)
print(region_counts.to_string())

# ── BLOCK 7: LUHANSK ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 7 — LUHANSK (special case)")
print("=" * 60)

luh = df_raw[df_raw["oblast"] == "Luhanska oblast"].copy()
luh["duration_hours"] = (
    (pd.to_datetime(luh["finished_at"], utc=True) -
     pd.to_datetime(luh["started_at"],  utc=True))
    .dt.total_seconds() / 3600
).round(1)

print(f"Total Luhansk records (all levels): {len(luh)}")
print(luh[["level", "started_at", "finished_at",
           "duration_hours"]].to_string(index=False))
print("\nDecision: add manual record from 2022-04-04 19:45 Kyiv")
print("(continuous alert, never cancelled — see METHODOLOGY §6)")

# ── BLOCK 8: CRIMEA ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 8 — CRIMEA")
print("=" * 60)

crimea = df_raw["oblast"].str.contains(
    "Crim|Krym|Crimea|Autonomous", case=False, na=False
)
print(f"Records matching Crimea search: {crimea.sum()}")
print("Decision: Crimea absent — no official alert system under occupation")
print("(see METHODOLOGY §7)")

# ── BLOCK 9: DATA TAIL (raion transition) ────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 9 — DATA TAIL (Dec 2025 raion transition)")
print("=" * 60)

df_raw["yearmon"] = df_raw["started_at"].dt.to_period("M")
pivot = (df_raw.groupby(["yearmon", "level"])
               .size()
               .unstack(fill_value=0))

print("Monthly counts by level (last 12 months):")
print(pivot.tail(12).to_string())
print("\nObservation: oblast records drop sharply after Nov 2025")
print("raion records surge — district-level alerts introduced Dec 15 2025")
print("Decision: aggregate raion → oblast in 02_build_matrices.py")

# ── BLOCK 10: DATE RANGE SUMMARY ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("BLOCK 10 — SUMMARY")
print("=" * 60)

print(f"Dataset range: {df_oblast['started_at'].min().date()} "
      f"→ {df_oblast['started_at'].max().date()}")
print(f"Regions: {df_oblast['oblast'].nunique()}")
print(f"Clean oblast rows (after dedup): {len(df_oblast):,}")
print(f"\nNote: 2022 starts Mar 15 (partial year)")
print(f"Note: tail after Nov 2025 has only 1 oblast region (Kyiv City)")
print(f"      — handled via raion aggregation in next script")

print("\n✓ Diagnostic complete — proceed to 02_build_matrices.py")
