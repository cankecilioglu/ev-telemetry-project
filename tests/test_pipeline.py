"""Core unit tests for cleaning, features, modelling, and plotting helpers.

Tests use small synthetic DataFrames (no raw Kaggle CSV needed) and standard
'assert' checks so the whole suite runs in ~2 seconds.

Run with:
    pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from src.cleaning import GROUP_COL, TARGET, TIME_COL, build_timestamp, clean_data
from src.modeling import (
    PHYSICS_FEATURES,
    add_features,
    analyze_errors,
    build_physics_matrix,
    compute_metrics,
    evaluate_all_models,
    fit_physics_model,
    split_by_time,
    split_per_trip,
)
from src.plots import insert_gap_markers, matched_eco_summary


def make_raw_df(rows=5):
    """Build a small synthetic DataFrame matching the raw CSV columns."""
    return pd.DataFrame({
        "id": np.arange(1_000_000, 1_000_000 + rows),
        "COND": [1] * rows,
        "LAT": [-22.9] * rows,
        "LON": [-43.2] * rows,
        "ALT": [1000.0] * rows,
        "Y": [23] * rows,
        "M": [10] * rows,
        "D": [23] * rows,
        "H": [12] * rows,
        "MIN": [0] * rows,
        "SEC": list(range(rows)),
        "CH": [80.0] * rows,
        "VOL": [355.0] * rows,
        "CUR": [20.0] * rows,
        "SPD": [40.0] * rows,
        "ODO": [26000.0 + i for i in range(rows)],
        "BRK": [0.0] * rows,
        "ACC": [15.0] * rows,
        "ECO": [0] * rows,
        "AIR": [2] * rows,
    })


def make_modelling_df(rows_per_trip=60, seed=7):
    """Build synthetic multi-trip data driven by the physics power balance."""
    rng = np.random.default_rng(seed)
    parts = []
    for trip in (1, 2, 3):
        start = pd.Timestamp("2023-10-23 08:00:00", tz="UTC") + pd.Timedelta(days=trip)
        df = pd.DataFrame({
            GROUP_COL: trip,
            TIME_COL: start + pd.to_timedelta(np.arange(rows_per_trip) * 2, unit="s"),
            "SPD": rng.uniform(0, 100, rows_per_trip),
            "accel_mps2": rng.uniform(-2, 2, rows_per_trip),
            "grade_pct": rng.uniform(-8, 8, rows_per_trip),
            "ACC": rng.uniform(0, 80, rows_per_trip),
            "BRK": rng.uniform(0, 30, rows_per_trip),
            "ECO_bin": 0.0,
            "AIR_bin": rng.integers(0, 2, rows_per_trip).astype(float),
        })
        X = build_physics_matrix(df)[PHYSICS_FEATURES].to_numpy()
        beta_true = np.array([1800.0, 0.40, 5000.0, 120.0, 2000.0, 1200.0])
        df[TARGET] = X @ beta_true + rng.normal(0, 0.5, rows_per_trip)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


# Cleaning tests
def test_build_timestamp_parses_valid_and_rejects_impossible():
    df = make_raw_df(3)
    df.loc[1, "M"] = 49   # invalid month
    df.loc[2, "H"] = 83   # invalid hour (must become NaT, not roll over)

    ts = build_timestamp(df)
    assert ts.iloc[0] == pd.Timestamp("2023-10-23 12:00:00", tz="UTC")
    assert ts.iloc[1:].isna().all()


def test_clean_data_drops_bad_rows_and_keeps_flagged_sentinels():
    df = make_raw_df(7)
    df.loc[1, "M"] = 49       # invalid timestamp -> drop
    df.loc[2, "Y"] = 0        # year 2000 -> drop
    df.loc[3, "SEC"] = 0      # duplicate timestamp -> drop
    df.loc[4, "SPD"] = 500    # impossible speed -> drop
    df.loc[5, "VOL"] = 20     # bad voltage -> keep and flag
    df.loc[5, "ALT"] = 0.0    # missing altitude -> keep and flag
    df.loc[6, "LAT"] = 22.0   # bad GPS -> keep and flag

    clean, summary = clean_data(df)
    assert summary["n_raw"] == 7
    assert summary["n_clean"] == 3
    assert summary["n_invalid_ts"] == 1
    assert summary["n_outside_2023"] == 1
    assert summary["n_duplicates"] == 1
    assert summary["n_range_invalid"] == 1
    assert bool(clean.loc[1, "vol_valid"]) is False
    assert bool(clean.loc[1, "alt_missing"]) is True
    assert bool(clean.loc[2, "gps_valid"]) is False


def test_clean_data_drops_out_of_order_timestamp_and_maps_flags():
    df = make_raw_df(21)
    df.loc[10, "H"] = 1          # jumps hours away from neighbors -> drop
    df.loc[0, "ECO"] = 192       # hardware ECO on -> 1
    df.loc[0, "AIR"] = 2         # hardware AIR on -> 1

    clean, summary = clean_data(df)
    assert summary["n_inconsistent_ts"] == 1
    assert len(clean) == 20
    assert clean.loc[0, "ECO_bin"] == 1
    assert clean.loc[0, "AIR_bin"] == 1


# Feature engineering tests
def test_add_features_computes_acceleration_and_uphill_grade():
    rows = 40
    df = pd.DataFrame({
        GROUP_COL: [1] * rows,
        TIME_COL: pd.date_range("2023-10-23 08:00:00", periods=rows, freq="2s", tz="UTC"),
        "SPD": np.arange(rows, dtype=float) * 10.0,     # +10 km/h every 2 s
        "ALT": np.linspace(1000.0, 1100.0, rows),       # +100 m climb over 1 km (+10%)
        "ODO": np.linspace(26000.0, 26001.0, rows),
    })

    out = add_features(df)
    assert np.isnan(out["accel_mps2"].iloc[0])
    assert out["accel_mps2"].iloc[1] == pytest.approx((10.0 / 3.6) / 2.0)
    assert out["grade_pct"].iloc[-1] == pytest.approx(10.0, abs=0.5)


# Split, model, and error analysis tests
def test_split_by_time_preserves_order_even_if_shuffled():
    df = make_modelling_df(rows_per_trip=30).sample(frac=1.0, random_state=3)
    train, test = split_by_time(df, test_fraction=0.2)

    assert len(train) == 72
    assert len(test) == 18
    assert train[TIME_COL].max() < test[TIME_COL].min()


def test_split_per_trip_holds_out_end_of_each_trip():
    df = make_modelling_df(rows_per_trip=50)
    train, test = split_per_trip(df, test_fraction=0.2)

    assert set(train[GROUP_COL]) == {1, 2, 3}
    assert set(test[GROUP_COL]) == {1, 2, 3}
    for trip in (1, 2, 3):
        t_max = train.loc[train[GROUP_COL] == trip, TIME_COL].max()
        e_min = test.loc[test[GROUP_COL] == trip, TIME_COL].min()
        assert t_max < e_min


def test_physics_model_recovers_known_coefficients():
    df = make_modelling_df(rows_per_trip=200, seed=11)
    beta, n_fit = fit_physics_model(df)

    beta_true = np.array([1800.0, 0.40, 5000.0, 120.0, 2000.0, 1200.0])
    np.testing.assert_allclose(beta, beta_true, rtol=0.05)
    assert n_fit == len(df)


def test_evaluate_all_models_and_error_analysis():
    df = make_modelling_df(rows_per_trip=60)
    train, test = split_by_time(df, test_fraction=0.2)

    metrics, preds, _ = evaluate_all_models(train, test, tune_rf=False)
    assert list(metrics["key"]) == ["baseline", "linear", "physics", "rf"]
    mae = metrics.set_index("key")["MAE_A"]
    assert mae["physics"] < mae["baseline"]

    _, err_speed, err_regime, err_grade = analyze_errors(preds)
    assert not err_speed.empty
    assert not err_regime.empty
    assert not err_grade.empty


def test_compute_metrics_values():
    m = compute_metrics([10.0, 20.0], [12.0, 16.0])
    assert m["MAE"] == pytest.approx(3.0)
    assert m["bias"] == pytest.approx(-1.0)
    assert m["RMSE"] == pytest.approx(np.sqrt(10.0))


# Plotting helper tests
def test_gap_markers_and_matched_eco():
    # Gap marker inserts one NaN row inside a 60 s gap
    gap_df = pd.DataFrame({
        GROUP_COL: 1,
        TIME_COL: pd.to_datetime(["2023-10-23 08:00:00", "2023-10-23 08:00:02", "2023-10-23 08:01:02"], utc=True),
        "SPD": [10.0, 12.0, 20.0],
    })
    marked = insert_gap_markers(gap_df, max_gap_s=10.0)
    assert len(marked) == 4
    assert marked["SPD"].isna().sum() == 1

    # Matched ECO summary recovers a true -18 A saving
    rng = np.random.default_rng(4)
    pedal = rng.uniform(0, 60, 400)
    eco_df = pd.concat([
        pd.DataFrame({
            GROUP_COL: 4,
            TIME_COL: pd.date_range("2023-10-24 14:20:00", periods=400, freq="2s", tz="UTC"),
            "SPD": 50.0,
            "ACC": pedal,
            "CUR": 0.8 * pedal + (0.0 if eco == 0 else -18.0),
            "ECO_bin": float(eco),
        })
        for eco in (0, 1)
    ], ignore_index=True)

    summary, overall = matched_eco_summary(eco_df, trip=4)
    assert overall == pytest.approx(-18.0, abs=0.01)
    assert (summary["delta"] < 0).all()
