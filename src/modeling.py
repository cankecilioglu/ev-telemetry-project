"""Feature engineering, time-ordered splits, four models, and error analysis."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .cleaning import GROUP_COL, TARGET, TIME_COL

# Modelling settings
RANDOM_SEED = 42
TEST_FRACTION = 0.20
CV_SPLITS = 5

# Physics constants and JAC iEV40 reference specs (used for interpreting coefficients)
G = 9.80665        # gravity [m/s^2]
V_NOM = 350.0      # nominal pack voltage [V] (used because VOL is corrupted on 7 trips)
ETA = 0.90         # assumed drivetrain efficiency
RHO = 1.20         # air density [kg/m^3]
MASS_PRIOR = 1535.0
CDA_PRIOR = 0.32 * 2.16
CRR_PRIOR = 0.012

# Features used by Random Forest and Physics OLS
MODEL_FEATURES = ["SPD", "accel_mps2", "ACC", "BRK", "ECO_bin", "AIR_bin", "grade_pct"]
PHYSICS_FEATURES = ["traction", "aero", "grade", "rolling", "aux_base", "aux_air"]
METHODS = ("baseline", "linear", "physics", "rf")

# Random Forest grid ('rf__' targets the 'rf' step inside the sklearn Pipeline)
RF_PARAM_GRID = {
    "rf__n_estimators": [200, 400],
    "rf__max_depth": [12, 20, None],
    "rf__min_samples_leaf": [1, 3, 8],
}

# Road grade estimation settings
GRADE_WINDOW = 15            # trailing samples (~30 s) to smooth 1 m GPS altitude noise
MIN_GRADE_DISTANCE_KM = 0.05
MAX_GRADE = 0.15             # clip extreme spikes to +/- 15%


# Feature engineering
def add_features(df):
    """Add acceleration (from dSPD/dt) and road grade (from altitude and odometer).

    We compute acceleration from speed instead of the AX accelerometer because
    AX has a large per-trip offset in this dataset.
    """
    out = df.copy()
    groups = out[GROUP_COL]

    # Longitudinal acceleration per trip (groupby prevents mixing trip boundaries)
    dt = out[TIME_COL].groupby(groups).diff().dt.total_seconds()
    dv = out["SPD"].groupby(groups).diff() / 3.6
    # Vectorized if-else (faster than a loop); errstate hides NaN division warnings
    with np.errstate(divide="ignore", invalid="ignore"):
        out["accel_mps2"] = np.where(dt > 0, dv.to_numpy() / dt.to_numpy(), np.nan)

    # Trailing road grade: shift(15) looks ~30 s backward only (no future data)
    alt = out["ALT"].where(out["ALT"] > 0)  # 0 means missing GPS altitude
    d_alt = alt - alt.groupby(groups).shift(GRADE_WINDOW)
    d_dist_km = out["ODO"] - out["ODO"].groupby(groups).shift(GRADE_WINDOW)
    with np.errstate(divide="ignore", invalid="ignore"):
        grade = np.where(d_dist_km > MIN_GRADE_DISTANCE_KM, d_alt / (d_dist_km * 1000.0), np.nan)
    out["grade_pct"] = np.clip(grade, -MAX_GRADE, MAX_GRADE) * 100.0
    return out


def build_physics_matrix(df, voltage=V_NOM):
    """Build the 6 linear terms of the EV longitudinal power balance divided by voltage.

    I = [m*a*v + 0.5*rho*Cd*A*v^3 + m*g*sin(theta)*v + Crr*m*g*v] / (eta*V)
        + (P_base + P_air*AIR) / V
    """
    v = df["SPD"] / 3.6
    a = df["accel_mps2"]
    theta = np.arctan(df["grade_pct"] / 100.0)

    return pd.DataFrame(
        {
            "traction": a * v / voltage,
            "aero": (v ** 3) / voltage,
            "grade": np.sin(theta) * v / voltage,
            "rolling": v / voltage,
            "aux_base": 1.0 / voltage,
            "aux_air": df["AIR_bin"] / voltage,
        },
        index=df.index,
    )


# Time-ordered train/test splits
def split_by_time(df, test_fraction=TEST_FRACTION):
    """Split chronologically: first (1 - test_fraction) train, last test_fraction test."""
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")

    ordered = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    n_test = min(max(int(round(len(ordered) * test_fraction)), 1), len(ordered) - 1)
    cut = len(ordered) - n_test
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def split_per_trip(df, test_fraction=TEST_FRACTION):
    """Robustness check: hold out the last part of every trip so all drivers are tested."""
    train_parts, test_parts = [], []
    for _, group in df.groupby(GROUP_COL, sort=True):
        group = group.sort_values(TIME_COL)
        n_test = max(1, int(round(len(group) * test_fraction)))
        train_parts.append(group.iloc[:-n_test])
        test_parts.append(group.iloc[-n_test:])

    train = pd.concat(train_parts).sort_values(TIME_COL).reset_index(drop=True)
    test = pd.concat(test_parts).sort_values(TIME_COL).reset_index(drop=True)
    return train, test


def split_summary(train, test):
    """Count train and test rows per trip."""
    trips = sorted(set(train[GROUP_COL]).union(test[GROUP_COL]))
    rows = [
        {
            "COND": int(trip),
            "train_rows": int((train[GROUP_COL] == trip).sum()),
            "test_rows": int((test[GROUP_COL] == trip).sum()),
        }
        for trip in trips
    ]
    rows.append({"COND": "total", "train_rows": len(train), "test_rows": len(test)})
    return pd.DataFrame(rows)


# Models and evaluation
def compute_metrics(y_true, y_pred):
    """Calculate MAE (main metric), RMSE, signed bias, and R^2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias": float((y_pred - y_true).mean()),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "n": int(len(y_true)),
    }


def fit_physics_model(train):
    """Fit the 6 physics parameters by ordinary least squares on training rows."""
    X = build_physics_matrix(train)[PHYSICS_FEATURES]
    y = train[TARGET]
    valid = X.notna().all(axis=1) & y.notna()

    # Ordinary least squares without extra intercept (aux_base = 1/V_nom IS P_base)
    beta, *_ = np.linalg.lstsq(X.loc[valid].to_numpy(), y.loc[valid].to_numpy(), rcond=None)
    return beta, int(valid.sum())


def predict_physics(df, beta):
    """Predict battery current [A] from fitted physics coefficients."""
    X = build_physics_matrix(df)[PHYSICS_FEATURES].fillna(0.0)
    return X.to_numpy() @ beta  # '@' is matrix-vector multiplication


def physics_summary(beta):
    """Translate fitted physics coefficients back into physical car quantities."""
    b = dict(zip(PHYSICS_FEATURES, beta))
    mass_accel = b["traction"] * ETA
    cd_a = b["aero"] * ETA * 2.0 / RHO
    mass_grade = b["grade"] * ETA / G
    crr = b["rolling"] * ETA / (mass_accel * G) if mass_accel > 0 else np.nan

    rows = [
        ("m / eta [kg]", b["traction"], MASS_PRIOR / ETA, f"m = {mass_accel:.0f} kg"),
        ("rho*Cd*A / (2*eta)", b["aero"], RHO * CDA_PRIOR / (2 * ETA), f"CdA = {cd_a:.3f} m^2"),
        ("m*g / eta [N]", b["grade"], MASS_PRIOR * G / ETA, f"m = {mass_grade:.0f} kg"),
        ("Crr*m*g / eta [N]", b["rolling"], CRR_PRIOR * MASS_PRIOR * G / ETA, f"Crr = {crr:.4f}"),
        ("P_base [W]", b["aux_base"], np.nan, "base electrical load"),
        ("P_air [W]", b["aux_air"], np.nan, "air-conditioning load"),
    ]
    return pd.DataFrame(rows, columns=["Coefficient", "Fitted", "Prior", "Implied"])


def fit_random_forest(train, tune=True):
    """Fit a median imputer + Random Forest (with optional TimeSeriesSplit tuning)."""
    # Keeping imputer inside Pipeline fits medians on train folds only (no leakage)
    # random_state fixes tree sampling; n_jobs=-1 uses all CPU cores in parallel
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)),
    ])

    if not tune:
        # Fast defaults used for quick runs and the per-trip robustness check
        pipe.set_params(rf__n_estimators=300, rf__max_depth=12, rf__min_samples_leaf=1)
        pipe.fit(train[MODEL_FEATURES], train[TARGET])
        return pipe, {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 1}, None

    # TimeSeriesSplit preserves time order; sklearn maximizes score so MAE is negated
    search = GridSearchCV(
        pipe,
        param_grid=RF_PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    search.fit(train[MODEL_FEATURES], train[TARGET])
    best_params = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params, float(-search.best_score_)


def evaluate_all_models(train, test, tune_rf=True):
    """Train all 4 models on train and evaluate them on the same test rows."""
    y_true = test[TARGET].to_numpy(dtype=float)

    # 1. Baseline: always predict the training-set mean
    train_mean = float(train[TARGET].mean())
    pred_baseline = np.full(len(test), train_mean)

    # 2. Linear reference: speed + acceleration only
    linear_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("linear", LinearRegression()),
    ])
    linear_pipe.fit(train[["SPD", "accel_mps2"]], train[TARGET])
    pred_linear = linear_pipe.predict(test[["SPD", "accel_mps2"]])

    # 3. Physics power-balance calibration (OLS)
    beta, n_fit_rows = fit_physics_model(train)
    pred_physics = predict_physics(test, beta)

    # 4. Random Forest (7 simultaneous driving signals)
    rf_model, rf_params, rf_cv_mae = fit_random_forest(train, tune=tune_rf)
    pred_rf = rf_model.predict(test[MODEL_FEATURES])

    # Collect predictions and context columns for error analysis and plotting
    predictions = pd.DataFrame({
        GROUP_COL: test[GROUP_COL].to_numpy(),
        TIME_COL: test[TIME_COL].to_numpy(),
        "y_true": y_true,
        "baseline": pred_baseline,
        "linear": pred_linear,
        "physics": pred_physics,
        "rf": pred_rf,
        "SPD": test["SPD"].to_numpy(),
        "ACC": test["ACC"].to_numpy(),
        "BRK": test["BRK"].to_numpy(),
        "ECO_bin": test["ECO_bin"].to_numpy(),
        "AIR_bin": test["AIR_bin"].to_numpy(),
        "grade_pct": test["grade_pct"].to_numpy(),
    })

    # Score each method on the exact same test rows
    labels = {
        "baseline": ("training mean", "-"),
        "linear": ("linear regression", "SPD, acceleration"),
        "physics": ("physics calibration", "a*v, v^3, grade, v, AIR"),
        "rf": ("random forest", ", ".join(MODEL_FEATURES)),
    }
    rows = []
    for key, (name, feat_desc) in labels.items():
        m = compute_metrics(y_true, predictions[key])
        rows.append({
            "method": name,
            "key": key,
            "features": feat_desc,
            "MAE_A": round(m["MAE"], 3),
            "RMSE_A": round(m["RMSE"], 3),
            "bias_A": round(m["bias"], 3),
            "R2": round(m["R2"], 4),
            "n_test": m["n"],
        })

    info = {
        "train_mean": train_mean,
        "physics_beta": beta,
        "physics_n_fit": n_fit_rows,
        "physics_table": physics_summary(beta),
        "rf_params": rf_params,
        "rf_cv_mae": rf_cv_mae,
        "rf_importances": {
            feat: round(float(val), 4)
            for feat, val in zip(MODEL_FEATURES, rf_model.named_steps["rf"].feature_importances_)
        },
    }
    return pd.DataFrame(rows), predictions, info


# Error analysis by speed, grade, and pedal regime
SPEED_BANDS = ["0-20", "20-40", "40-60", "60-80", "80-100", "100+"]
GRADE_BANDS = ["downhill", "flat", "uphill"]
REGIMES = ["accelerating", "braking", "coasting"]


def _error_by_group(df, col, order):
    """Compute MAE and bias per category for every model."""
    rows = []
    for cat, group in df.groupby(col, observed=True):
        for method in METHODS:
            residual = group[method] - group["y_true"]
            rows.append({
                col: str(cat),
                "method": method,
                "n": len(group),
                "MAE_A": round(float(residual.abs().mean()), 2),
                "bias_A": round(float(residual.mean()), 2),
            })
    table = pd.DataFrame(rows)
    # Categorical with ordered=True keeps physical bin order (stops '100+' sorting early)
    present = [label for label in order if label in set(table[col])]
    table[col] = pd.Categorical(table[col], categories=present, ordered=True)
    return table.sort_values([col, "method"], kind="mergesort").reset_index(drop=True)


def analyze_errors(predictions):
    """Break down test errors by speed band, pedal regime, and road grade."""
    df = predictions.copy()
    # pd.cut assigns fixed numeric ranges; np.select acts like vectorized if/elif/else
    df["speed_band"] = pd.cut(df["SPD"], bins=[-0.1, 20, 40, 60, 80, 100, 200], labels=SPEED_BANDS)
    df["grade_band"] = pd.cut(df["grade_pct"], bins=[-15.1, -2, 2, 15.1], labels=GRADE_BANDS)
    df["regime"] = np.select(
        [df["ACC"] > 0, df["BRK"] > 0],
        ["accelerating", "braking"],
        default="coasting",
    )

    err_speed = _error_by_group(df, "speed_band", SPEED_BANDS)
    err_regime = _error_by_group(df, "regime", REGIMES)
    err_grade = _error_by_group(df, "grade_band", GRADE_BANDS)
    return df, err_speed, err_regime, err_grade
