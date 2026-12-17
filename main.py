"""Main script for the EV battery current estimation pipeline.

Run the full pipeline:
    python main.py
    python main.py --data data/raw/dataset.csv
    python main.py --no-tune    # skip Random Forest grid search (fast run)
"""

import argparse
import random

import numpy as np

from src.cleaning import (
    DATA_PATH,
    GROUP_COL,
    TABLE_DIR,
    TIME_COL,
    build_quality_table,
    build_trip_table,
    clean_data,
    load_data,
)
from src.modeling import (
    RANDOM_SEED,
    TEST_FRACTION,
    add_features,
    analyze_errors,
    evaluate_all_models,
    split_by_time,
    split_per_trip,
    split_summary,
)
from src.plots import (
    apply_style,
    plot_eco_comparison,
    plot_error_analysis,
    plot_model_comparison,
    plot_pedal_response,
    plot_prediction_window,
    plot_trip_timeseries,
    plot_voltage_quality,
)


def parse_args():
    """Read optional command-line arguments."""
    parser = argparse.ArgumentParser(description="EV battery current estimation pipeline.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to raw CSV file.")
    # --no-tune sets args.no_tune = True to skip grid search (~10 s fast run)
    parser.add_argument("--no-tune", action="store_true", help="Skip Random Forest grid search.")
    return parser.parse_args()


def save_csv(df, filename):
    """Save a summary table as CSV under results/tables/."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / filename
    df.to_csv(path, index=False)
    return path


def main():
    args = parse_args()

    # Fix random seeds so Random Forest gives the exact same results on every run
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    apply_style()

    # 1. Load and clean raw telemetry data
    raw = load_data(args.data)
    clean, summary = clean_data(raw)
    quality_table = build_quality_table(summary)
    trip_table = build_trip_table(clean)

    print(f"\n[1/7] Data cleaning ({summary['n_raw']:,} -> {summary['n_clean']:,} rows)")
    print(quality_table.to_string(index=False))
    save_csv(quality_table, "data_quality_report.csv")
    save_csv(trip_table, "trip_summary.csv")

    # 2. Save exploratory figures (fig01 - fig04)
    print("\n[2/7] Exploratory figures")
    for path in (
        plot_trip_timeseries(clean, trip=1),
        plot_voltage_quality(clean),
        plot_pedal_response(clean),
        plot_eco_comparison(clean, trip=4),
    ):
        print(f"  saved: {path}")

    # 3. Engineer features and split chronologically (80% train, 20% test)
    featured = add_features(clean)
    train, test = split_by_time(featured, test_fraction=TEST_FRACTION)
    comp = split_summary(train, test)
    save_csv(comp, "split_composition.csv")

    print(f"\n[3/7] Chronological split (cut: {test[TIME_COL].iloc[0]})")
    print(comp.to_string(index=False))

    # 4. Train and compare all four models on the same test rows
    print("\n[4/7] Model comparison (chronological test set)")
    metrics, predictions, info = evaluate_all_models(train, test, tune_rf=not args.no_tune)
    print(metrics[["method", "MAE_A", "RMSE_A", "bias_A", "R2", "n_test"]].to_string(index=False))

    print(f"\n  Physics coefficients (fitted on {info['physics_n_fit']:,} training rows):")
    print(info["physics_table"].to_string(index=False))

    if info["rf_cv_mae"] is not None:
        print(f"\n  Random Forest CV MAE: {info['rf_cv_mae']:.2f} A")
    print(f"  Best RF params     : {info['rf_params']}")
    print(f"  RF importance      : {info['rf_importances']}")

    save_csv(metrics, "model_comparison.csv")
    save_csv(info["physics_table"], "physics_coefficients.csv")

    # 5. Robustness check: hold out the last 20% of every trip
    print("\n[5/7] Per-trip robustness check")
    train_pt, test_pt = split_per_trip(featured, test_fraction=TEST_FRACTION)
    metrics_pt, _, _ = evaluate_all_models(train_pt, test_pt, tune_rf=False)
    print(metrics_pt[["method", "MAE_A", "bias_A", "n_test"]].to_string(index=False))
    save_csv(metrics_pt, "model_comparison_per_trip.csv")

    # 6. Error breakdown by speed band, driving regime, and road grade
    print("\n[6/7] Error analysis (MAE by driving regime [A])")
    analysed, err_speed, err_regime, err_grade = analyze_errors(predictions)
    print(err_regime.pivot(index="regime", columns="method", values="MAE_A").to_string())

    save_csv(err_speed, "error_by_speed.csv")
    save_csv(err_regime, "error_by_regime.csv")
    save_csv(err_grade, "error_by_grade.csv")
    save_csv(analysed, "test_predictions.csv")

    # 7. Save model diagnostic figures (fig05 - fig07)
    print("\n[7/7] Model figures")
    test_trip = int(predictions[GROUP_COL].iloc[0])
    for path in (
        plot_model_comparison(metrics),
        plot_error_analysis(err_speed, err_regime),
        plot_prediction_window(predictions, trip=test_trip, minutes=25),
    ):
        print(f"  saved: {path}")

    print("\nDone.")


# Only run main() when called directly (not when imported by another file)
if __name__ == "__main__":
    main()
