"""All exploratory and model-diagnostic plots saved to results/figures/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: saves PNGs directly without opening GUI windows

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cleaning import FIGURE_DIR, GROUP_COL, MAX_GAP_SECONDS, TARGET, TIME_COL, VALID_RANGES

# Consistent color palette used across all figures
COLORS = {
    "speed": "#1f4e79",
    "current": "#c0392b",
    "pedal": "#2e8b57",
    "brake": "#8e44ad",
    "voltage": "#b8860b",
    "soc": "#16a085",
    "eco": "#e67e22",
    "baseline": "#7f8c8d",
    "linear": "#8e44ad",
    "physics": "#1f4e79",
    "rf": "#c0392b",
    "grid": "#d9d9d9",
}


def apply_style():
    """Set a clean, readable Matplotlib style for every figure."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def _save(fig, filename, directory=FIGURE_DIR):
    """Save a figure to disk and close it to free memory."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)  # close figure to free memory after saving
    return path


def insert_gap_markers(df, max_gap_s=MAX_GAP_SECONDS):
    """Insert a NaN row inside each recording gap so lines break instead of connecting."""
    ordered = df.sort_values(TIME_COL).copy()
    deltas = ordered[TIME_COL].diff().dt.total_seconds()

    gap_rows = []
    for idx, gap_s in deltas[deltas > max_gap_s].items():
        marker = pd.Series(np.nan, index=ordered.columns, dtype=object)
        marker[TIME_COL] = ordered.at[idx, TIME_COL] - pd.Timedelta(seconds=float(gap_s) / 2.0)
        marker[GROUP_COL] = ordered.at[idx, GROUP_COL]
        gap_rows.append(marker)

    if gap_rows:
        ordered = pd.concat([ordered, pd.DataFrame(gap_rows)], ignore_index=True)
        ordered = ordered.sort_values(TIME_COL, kind="mergesort")
    return ordered


# Exploratory figures (fig01 - fig04)
def plot_trip_timeseries(df, trip=1, directory=FIGURE_DIR):
    """Plot speed, battery current, pedals, and state of charge for one trip."""
    subset = df.loc[df[GROUP_COL] == trip]
    grid = insert_gap_markers(subset)
    date_str = subset[TIME_COL].min().strftime("%Y-%m-%d")

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(grid[TIME_COL], grid["SPD"], color=COLORS["speed"], linewidth=0.9)
    axes[0].set_ylabel("Speed [km/h]")
    axes[0].set_title(f"Trip {trip} ({date_str}, UTC) - measured telemetry")

    axes[1].plot(grid[TIME_COL], grid[TARGET], color=COLORS["current"], linewidth=0.8)
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set_ylabel("Current [A]")

    axes[2].plot(grid[TIME_COL], grid["ACC"], color=COLORS["pedal"], linewidth=0.8, label="ACC")
    axes[2].plot(grid[TIME_COL], grid["BRK"], color=COLORS["brake"], linewidth=0.8, label="BRK")
    axes[2].set_ylabel("Pedal [%]")
    axes[2].legend(loc="upper right", ncol=2)

    axes[3].plot(grid[TIME_COL], grid["CH"], color=COLORS["soc"], linewidth=0.9)
    axes[3].set_ylabel("SOC [%]")
    axes[3].set_xlabel("Time [UTC]")
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout()
    return _save(fig, f"fig01_timeseries_cond{trip:02d}.png", directory)


def plot_voltage_quality(df, directory=FIGURE_DIR):
    """Plot pack voltage for all 9 trips to show why only trips 7 and 8 are valid."""
    trips = sorted(df[GROUP_COL].unique())
    fig, axes = plt.subplots(3, 3, figsize=(11, 7), sharey=True)

    for ax, trip in zip(axes.ravel(), trips):
        sub = df.loc[df[GROUP_COL] == trip]
        elapsed_min = (sub[TIME_COL] - sub[TIME_COL].min()).dt.total_seconds() / 60.0
        ax.plot(elapsed_min, sub["VOL"], color=COLORS["voltage"], linewidth=0.7)
        ax.axhspan(*VALID_RANGES["VOL"], color=COLORS["grid"], alpha=0.45, zorder=0)
        ax.set_title(f"Trip {trip}", fontsize=9)
        ax.set_xlabel("Elapsed time [min]", fontsize=8)

    for idx in (0, 3, 6):
        axes.ravel()[idx].set_ylabel("Pack voltage [V]")
    axes.ravel()[6].set_ylim(-20, 430)

    fig.suptitle(
        "Pack voltage per trip: shaded band = valid range (250-420 V)\n"
        "Only trips 7 and 8 carry a usable voltage signal",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, "fig02_voltage_channel_quality.png", directory)


def plot_pedal_response(df, directory=FIGURE_DIR):
    """Plot 2D density of accelerator and brake pedals vs battery current."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)

    for ax, col, label in [
        (axes[0], "ACC", "Accelerator pedal [%]"),
        (axes[1], "BRK", "Brake pedal [%]"),
    ]:
        hb = ax.hexbin(df[col], df[TARGET], gridsize=45, cmap="viridis", bins="log", mincnt=1)
        corr = df[col].corr(df[TARGET])
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xlabel(label)
        ax.set_title(f"{col} vs current (r = {corr:+.2f})")
        fig.colorbar(hb, ax=ax, label="samples (log)")

    axes[0].set_ylabel("Battery current [A]")
    fig.suptitle("Pedal inputs and battery current - all 9 trips", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "fig03_pedal_response.png", directory)


def matched_eco_summary(df, trip=4):
    """Compare ECO on vs ECO off only inside matching speed and pedal groups.

    A raw average is misleading because the driver pressed the pedal harder
    during ECO-on windows. Matching speed and pedal removes that bias.
    """
    sub = df.loc[(df[GROUP_COL] == trip) & (df["SPD"] > 5)].copy()
    # pd.cut uses fixed speed bands; pd.qcut splits ACC into 5 equal-count groups (quintiles)
    sub["speed_band"] = pd.cut(sub["SPD"], bins=[5, 40, 60, 80, 200], labels=["5-40", "40-60", "60-80", "80+"])
    sub["acc_bin"] = pd.qcut(sub["ACC"], 5, duplicates="drop")

    stats = sub.groupby(["speed_band", "acc_bin", "ECO_bin"], observed=True)[TARGET].agg(["mean", "count"]).reset_index()
    means = stats.pivot(index=["speed_band", "acc_bin"], columns="ECO_bin", values="mean").reindex(columns=[0, 1])
    counts = stats.pivot(index=["speed_band", "acc_bin"], columns="ECO_bin", values="count").reindex(columns=[0, 1])
    means.columns, counts.columns = ["off_mean", "on_mean"], ["off_n", "on_n"]

    # Keep only cells that contain both ECO=0 and ECO=1; weight by smaller sample count
    matched = pd.concat([means, counts], axis=1).dropna().reset_index()
    matched["delta"] = matched["on_mean"] - matched["off_mean"]
    matched["weight"] = np.minimum(matched["off_n"], matched["on_n"])

    rows = [
        {
            "band": str(band),
            "delta": float(np.average(part["delta"], weights=part["weight"])),
            "n": int(part["weight"].sum()),
        }
        for band, part in matched.groupby("speed_band", observed=True)
    ]
    overall = float(np.average(matched["delta"], weights=matched["weight"]))
    return pd.DataFrame(rows), overall


def plot_eco_comparison(df, trip=4, directory=FIGURE_DIR):
    """Plot Trip 4 current trace with ECO shaded + matched speed/pedal ECO effect."""
    sub = df.loc[df[GROUP_COL] == trip].sort_values(TIME_COL)
    summary, overall = matched_eco_summary(df, trip)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    # Left panel: raw time series with ECO-on windows shaded
    elapsed = (sub[TIME_COL] - sub[TIME_COL].min()).dt.total_seconds() / 60.0
    axes[0].plot(elapsed, sub[TARGET], color=COLORS["current"], linewidth=0.7)
    axes[0].set_ylim(bottom=min(-60, sub[TARGET].min() - 5))
    lo, hi = axes[0].get_ylim()
    axes[0].fill_between(
        elapsed, lo, hi, where=sub["ECO_bin"].fillna(0).to_numpy() == 1,
        color=COLORS["eco"], alpha=0.15, step="mid", label="ECO active",
    )
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].set_xlabel("Elapsed time [min]")
    axes[0].set_ylabel("Battery current [A]")
    axes[0].set_title(f"Trip {trip}: current while switching ECO mode")
    axes[0].legend(loc="upper right", fontsize=8)

    # Right panel: matched ECO effect per speed band
    colors = [COLORS["eco"] if val < 0 else COLORS["current"] for val in summary["delta"]]
    bars = axes[1].bar(summary["band"], summary["delta"], color=colors, width=0.6)
    axes[1].axhline(0, color="black", linewidth=0.8)
    for bar, val, count in zip(bars, summary["delta"], summary["n"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, val - 2.0 if val < 0 else val + 1.5,
            f"{val:+.0f} A\nn={count}", ha="center", va="top" if val < 0 else "bottom", fontsize=7,
        )
    axes[1].set_ylim(min(summary["delta"]) * 1.35, 12)
    axes[1].set_xlabel("Speed band [km/h]")
    axes[1].set_ylabel("Current change [A] (ECO on - off)")
    axes[1].set_title("Matched speed and pedal comparison")

    fig.suptitle(f"ECO mode lowers current at matched speed & pedal (mean {overall:+.0f} A)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "fig04_eco_regime.png", directory)


# Model diagnostic figures (fig05 - fig07)
def plot_model_comparison(metrics, directory=FIGURE_DIR):
    """Horizontal bar chart of test MAE for all four models."""
    ordered = metrics.sort_values("MAE_A", ascending=True)
    colors = [COLORS.get(k, "#333333") for k in ordered["key"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(ordered["method"], ordered["MAE_A"], color=colors)
    for bar, val in zip(bars, ordered["MAE_A"]):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f} A", va="center")

    ax.set_xlabel("Test MAE [A] (lower is better)")
    ax.set_title("Model comparison on the chronological test set")
    ax.set_xlim(0, float(ordered["MAE_A"].max()) * 1.18)
    fig.tight_layout()
    return _save(fig, "fig05_model_comparison.png", directory)


def plot_error_analysis(err_speed, err_regime, directory=FIGURE_DIR):
    """Show how test MAE changes across speed bands and driving regimes."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Left: MAE by speed band
    piv_s = err_speed.pivot(index="speed_band", columns="method", values="MAE_A")
    for method in piv_s.columns:
        axes[0].plot(range(len(piv_s)), piv_s[method], marker="o", label=method, color=COLORS.get(method))
    axes[0].set_xticks(range(len(piv_s)))
    axes[0].set_xticklabels([str(x) for x in piv_s.index])
    axes[0].set_xlabel("Speed band [km/h]")
    axes[0].set_ylabel("MAE [A]")
    axes[0].set_title("Error by speed band")
    axes[0].legend(fontsize=8)

    # Right: MAE by pedal regime
    piv_r = err_regime.pivot(index="regime", columns="method", values="MAE_A")
    width = 0.2
    for i, method in enumerate(piv_r.columns):
        x = [pos + (i - 1.5) * width for pos in range(len(piv_r))]
        axes[1].bar(x, piv_r[method], width=width, label=method, color=COLORS.get(method))
    axes[1].set_xticks(range(len(piv_r)))
    axes[1].set_xticklabels(list(piv_r.index))
    axes[1].set_ylabel("MAE [A]")
    axes[1].set_title("Error by driving regime")
    axes[1].set_ylim(0, float(err_regime["MAE_A"].max()) * 1.5)
    axes[1].legend(fontsize=8, ncol=2)

    fig.suptitle("Error breakdown on the test set", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "fig06_error_analysis.png", directory)


def plot_prediction_window(predictions, trip=None, minutes=25.0, directory=FIGURE_DIR):
    """Plot measured vs predicted current over a test-set time window."""
    sub = predictions if trip is None else predictions.loc[predictions[GROUP_COL] == trip]
    sub = sub.sort_values(TIME_COL)
    start = sub[TIME_COL].min()
    win = sub.loc[sub[TIME_COL] <= start + pd.Timedelta(minutes=minutes)]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(win[TIME_COL], win["y_true"], color="black", linewidth=1.0, label="measured")
    ax.plot(win[TIME_COL], win["rf"], color=COLORS["rf"], linewidth=0.9, label="random forest")
    ax.plot(win[TIME_COL], win["physics"], color=COLORS["physics"], linewidth=0.9, label="physics model")
    ax.axhline(0, color="grey", linewidth=0.6)

    trip_id = int(sub[GROUP_COL].iloc[0])
    ax.set_xlabel("Time [UTC]")
    ax.set_ylabel("Battery current [A]")
    ax.set_title(f"Test window - trip {trip_id}, first {minutes:.0f} min")
    top = max(win["y_true"].max(), win["rf"].max(), win["physics"].max())
    ax.set_ylim(min(-20.0, win["y_true"].min() - 15), top * 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    return _save(fig, "fig07_prediction_window.png", directory)
