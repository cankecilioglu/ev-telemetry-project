"""Load and clean the raw EV telemetry CSV."""

from pathlib import Path

import pandas as pd

# Portable project paths: parents[1] goes two levels up from src/cleaning.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

# Core column names used across the project
GROUP_COL = "COND"      # trip / driver id (1..9)
TIME_COL = "timestamp"  # merged UTC time created during cleaning
TARGET = "CUR"          # signed battery current in A (+ discharge, - regen)

# Columns needed from the raw CSV
REQUIRED_COLUMNS = [
    "id", "COND", "LAT", "LON", "ALT",
    "Y", "M", "D", "H", "MIN", "SEC",
    "CH", "VOL", "CUR", "SPD", "ODO", "BRK", "ACC", "ECO", "AIR",
]

# Physical range checks (values outside these limits are invalid)
VALID_RANGES = {
    "SPD": (0.0, 200.0),     # vehicle speed [km/h]
    "ACC": (0.0, 100.0),     # accelerator pedal [%]
    "BRK": (0.0, 100.0),     # brake pedal [%]
    "CH": (0.0, 100.0),      # battery state of charge [%]
    "CUR": (-200.0, 400.0),  # battery current [A]
    "VOL": (250.0, 420.0),   # pack voltage [V] (flagged, not dropped)
    "LAT": (-40.0, 10.0),    # Brazil latitude [deg]
    "LON": (-80.0, -30.0),   # Brazil longitude [deg]
}
HARD_CHECKS = ["SPD", "ACC", "BRK", "CH", "CUR"]

# Hardware codes mapped to simple 0/1 flags
ECO_MAP = {0: 0, 192: 1}
AIR_MAP = {0: 0, 2: 1}

MAX_GAP_SECONDS = 10.0  # gaps longer than this are kept as breaks in plots


def load_data(path=DATA_PATH):
    """Read the raw CSV file and verify that required columns exist."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Data file not found: {csv_path}. "
            "Download dataset.csv from Kaggle and place it in data/raw/."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Data file is empty: {csv_path}")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return df


def build_timestamp(df):
    """Combine Y, M, D, H, MIN, SEC into one UTC timestamp.

    Two-digit years (like 23) become 2023. Impossible dates/times (like
    month 49 or hour 83) return NaT instead of silently rolling over.
    """
    year = pd.to_numeric(df["Y"], errors="coerce")
    year = year.where(year >= 100, year + 2000)

    parts = pd.DataFrame(
        {
            "year": year,
            "month": pd.to_numeric(df["M"], errors="coerce"),
            "day": pd.to_numeric(df["D"], errors="coerce"),
            "hour": pd.to_numeric(df["H"], errors="coerce"),
            "minute": pd.to_numeric(df["MIN"], errors="coerce"),
            "second": pd.to_numeric(df["SEC"], errors="coerce"),
        },
        index=df.index,
    )

    # Check component limits first because pandas rolls invalid hours to the next day
    valid = (
        parts["year"].between(1990, 2100)
        & parts["month"].between(1, 12)
        & parts["day"].between(1, 31)
        & parts["hour"].between(0, 23)
        & parts["minute"].between(0, 59)
        & parts["second"].between(0, 59)
    )

    valid_ts = pd.to_datetime(parts.loc[valid], errors="coerce", utc=True)
    timestamps = pd.Series(pd.NaT, index=df.index, dtype=valid_ts.dtype)
    timestamps.loc[valid] = valid_ts
    return timestamps


def _find_inconsistent_timestamps(df, tolerance_s=120.0):
    """Flag rows whose timestamp jumps far away from nearby rows in id order.

    In this dataset, id follows the true recording order. A few rows have
    corrupted hour/minute values and jump hours away from their neighbors.
    """
    # Stable sort by recording order (mergesort preserves original order on ties)
    ordered = df.sort_values([GROUP_COL, "id"], kind="mergesort")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    seconds = (ordered[TIME_COL] - epoch).dt.total_seconds()

    # transform() returns the same length as df so we can subtract directly
    local_median = seconds.groupby(ordered[GROUP_COL]).transform(
        lambda s: s.rolling(11, center=True, min_periods=1).median()
    )
    return (seconds - local_median).abs() > tolerance_s


def clean_data(df):
    """Run all cleaning steps and return (clean_df, summary_dict)."""
    summary = {
        "n_raw": len(df),
        "missing_cells": int(df.isna().sum().sum()),
    }
    work = df.copy()  # copy so the original raw DataFrame is never modified

    # 1. Build UTC timestamps and drop rows that cannot be parsed (~ negates mask)
    work[TIME_COL] = build_timestamp(work)
    bad_ts = work[TIME_COL].isna()
    summary["n_invalid_ts"] = int(bad_ts.sum())
    work = work.loc[~bad_ts]

    # 2. Keep only rows from 2023 (the actual data collection year)
    in_2023 = (
        (work[TIME_COL] >= pd.Timestamp("2023-01-01", tz="UTC"))
        & (work[TIME_COL] < pd.Timestamp("2024-01-01", tz="UTC"))
    )
    summary["n_outside_2023"] = int((~in_2023).sum())
    work = work.loc[in_2023]

    # 3. Drop rows whose timestamp disagrees with recording order
    bad_order = _find_inconsistent_timestamps(work)
    summary["n_inconsistent_ts"] = int(bad_order.sum())
    work = work.loc[~bad_order]

    # 4. Sort by trip and time, then remove duplicate timestamps
    work = work.sort_values([GROUP_COL, TIME_COL], kind="mergesort")
    before_dedup = len(work)
    work = work.drop_duplicates(subset=[GROUP_COL, TIME_COL], keep="first")
    summary["n_duplicates"] = before_dedup - len(work)

    # 5. Drop rows outside physically possible ranges for core signals
    hard_ok = pd.Series(True, index=work.index)
    for col in HARD_CHECKS:
        low, high = VALID_RANGES[col]
        hard_ok &= work[col].between(low, high)
    summary["n_range_invalid"] = int((~hard_ok).sum())
    work = work.loc[hard_ok]

    # 6. Convert ECO and AIR hardware codes to 0/1 flags
    work["ECO_bin"] = work["ECO"].map(ECO_MAP)
    work["AIR_bin"] = work["AIR"].map(AIR_MAP)

    # 7. Flag noisy channels instead of deleting (* unpacks (low, high) tuple)
    work["vol_valid"] = work["VOL"].between(*VALID_RANGES["VOL"])
    work["gps_valid"] = (
        work["LAT"].between(*VALID_RANGES["LAT"])
        & work["LON"].between(*VALID_RANGES["LON"])
    )
    work["alt_missing"] = work["ALT"] <= 0

    work = work.reset_index(drop=True)
    summary["n_clean"] = len(work)
    summary["n_removed"] = summary["n_raw"] - summary["n_clean"]
    summary["removed_pct"] = 100.0 * summary["n_removed"] / summary["n_raw"] if summary["n_raw"] else 0.0
    summary["n_alt_missing"] = int(work["alt_missing"].sum())
    summary["n_vol_invalid"] = int((~work["vol_valid"]).sum())
    summary["n_gps_invalid"] = int((~work["gps_valid"]).sum())
    return work, summary


def build_quality_table(summary):
    """Turn the cleaning summary dict into a readable DataFrame."""
    rows = [
        ("Raw rows read", summary["n_raw"], "Starting dataset size"),
        ("Unparseable timestamp", summary["n_invalid_ts"], "Dropped (invalid date/time fields)"),
        ("Timestamp outside 2023", summary["n_outside_2023"], "Dropped (corrupted year)"),
        ("Timestamp out of order", summary["n_inconsistent_ts"], "Dropped (jumped away from neighbors)"),
        ("Duplicate (trip, timestamp)", summary["n_duplicates"], "Dropped (kept first row)"),
        ("Out-of-range core values", summary["n_range_invalid"], "Dropped (speed, pedal, SOC, current)"),
        ("ALT <= 0 (missing altitude)", summary["n_alt_missing"], "Flagged as alt_missing (kept)"),
        ("VOL outside 250-420 V", summary["n_vol_invalid"], "Flagged as vol_valid=False (kept)"),
        ("GPS outside Brazil", summary["n_gps_invalid"], "Flagged as gps_valid=False (kept)"),
        ("Clean rows remaining", summary["n_clean"], f"{summary['removed_pct']:.2f}% removed"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Count", "Action"])


def build_trip_table(clean_df):
    """Build a per-trip summary of row counts, duration, gaps, and distance."""
    rows = []
    for trip, group in clean_df.groupby(GROUP_COL, sort=True):
        deltas = group[TIME_COL].diff().dt.total_seconds().dropna()
        gaps = deltas[deltas > MAX_GAP_SECONDS]
        duration_min = (group[TIME_COL].max() - group[TIME_COL].min()).total_seconds() / 60.0
        rows.append(
            {
                "COND": int(trip),
                "rows": len(group),
                "start_utc": group[TIME_COL].min(),
                "end_utc": group[TIME_COL].max(),
                "duration_min": round(duration_min, 1),
                "median_dt_s": round(float(deltas.median()), 2) if len(deltas) else float("nan"),
                "n_gaps": int(len(gaps)),
                "distance_km": round(float(group["ODO"].max() - group["ODO"].min()), 1),
            }
        )
    return pd.DataFrame(rows)
