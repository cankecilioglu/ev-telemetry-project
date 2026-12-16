# EV Battery Current Estimation

This project estimates an electric vehicle's signed battery current (`CUR`, in amperes) from driving signals measured at the same instant: vehicle speed, acceleration, accelerator and brake pedal positions, road grade, ECO mode, and air-conditioning state.

- Positive current (`CUR > 0`): battery discharging.
- Negative current (`CUR < 0`): regenerative braking.

Term project by Can Keçilioğlu (200507025) for *Python for Engineers* at Türk-Alman Üniversitesi (Winter 2026).

- Dataset: [Electric Vehicle Telemetry Dataset (Kaggle)](https://www.kaggle.com/datasets/marceloreis76/electric-vehicle-telemetry-dataset)
- Project page: [cankecilioglu.dev/work/ev-telemetry](https://cankecilioglu.dev/work/ev-telemetry)

## Setup and Run

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Download dataset.csv from Kaggle and put it in data/raw/
python main.py
pytest -q
```

Use `python main.py --no-tune` for a faster run without the Random Forest grid search. All plots and summary tables are saved under `results/`.

To open the notebook locally:

```bash
pip install -r requirements-notebook.txt
jupyter lab exploration.ipynb
```

## Dataset

The dataset contains 9 trips by 9 drivers of a JAC iEV40 along the same ~76 km route in Brazil (October 2023), with 24,277 rows sampled roughly every 2 seconds.

The raw CSV is not included in this repository because of its GPL-3.0 license. Download `dataset.csv` from the Kaggle link above and place it in `data/raw/`.

Reference paper:

> dos-Reis, M., Frison, C. I., Teixeira, F. C., & Marques-Neto, H. T. (2024).
> Using Electric Vehicle Driver's Driving Mode for Trip Planning and Routing.
> *Journal of Internet Services and Applications, 15*(1), 410-423.
> https://doi.org/10.5753/jisa.2024.3805

## Pipeline Overview

### 1. Data Cleaning

Several data quality issues were found in the raw CSV:

| Issue | Handling |
| --- | --- |
| Trips are mixed together in the file | Sort by trip (`COND`) and UTC timestamp |
| 97 timestamps are invalid, outside 2023, or out of order | Drop these rows (0.40% of data) |
| Pack voltage (`VOL`) is outside 250-420 V on 7 of 9 trips | Keep rows, flag with `vol_valid` |
| 4 altitude values are 0 and 21 GPS points fall outside Brazil | Keep rows, flag with `alt_missing` and `gps_valid` |
| Accelerometer `AX` has a large offset per trip | Compute acceleration from speed (`dSPD/dt`) instead |

After cleaning, **24,180 rows** remain. Full counts are saved in [`results/tables/data_quality_report.csv`](results/tables/data_quality_report.csv).

### 2. Physics Model

Battery current is modeled from the longitudinal power balance:

```text
I = [ m*a*v + 0.5*rho*Cd*A*v^3 + m*g*sin(theta)*v + Crr*m*g*v ] / (eta*V_nom)
    + (P_base + P_air*AIR) / V_nom
```

- `v`: speed (m/s), `a`: acceleration from `dSPD/dt` (m/s^2)
- `theta`: road grade estimated from altitude and odometer over the last ~30 s
- `eta = 0.90`: assumed drivetrain efficiency (same value for driving and regen)
- `V_nom = 350 V`: nominal pack voltage (used because measured `VOL` is corrupted on most trips)
- `P_base`, `P_air`: base electrical load and air-conditioning load (W)

Because `V_nom` is fixed, the equation is linear in 6 coefficients fitted by ordinary least squares (OLS) on the training set. Assumptions include steady motion per sample, no wheel slip, constant auxiliary load, and a single efficiency for driving and regeneration.

Implied parameters from the fit: two independent mass estimates of 873 kg (traction) and 959 kg (grade), `CdA = 0.917 m^2`, `Crr = 0.0095`, `P_base = 3067 W`, and `P_air = 1148 W`. The estimated mass is lower than the published 1,535 kg curb mass, likely due to the coarse 2 s acceleration estimate and using one efficiency for both drive and braking.

### 3. Train/Test Split

Rows are sorted chronologically without shuffling:

- Training set (first 80%): 19,344 rows
- Test set (last 20%, starting 26 October 2023): 4,836 rows

All model parameters, median imputers, and Random Forest hyperparameters (5-fold `TimeSeriesSplit`) are fitted on the training set only. A second check holds out the last 20% of every trip (4,835 test rows) so all 9 drivers are tested; the ranking of models stays the same.

### 4. Model Comparison

Results on the global chronological test set (4,836 rows):

| Model | Test MAE | RMSE | Bias | R^2 |
| --- | --- | --- | --- | --- |
| Training mean (baseline) | 40.35 A | 54.58 A | -2.84 A | -0.003 |
| Linear (speed + acceleration) | 31.96 A | 43.94 A | -2.62 A | 0.350 |
| Physics calibration (OLS) | 25.03 A | 36.05 A | -0.47 A | 0.562 |
| Random Forest | **5.43 A** | 9.43 A | -0.47 A | 0.970 |

![Model comparison](results/figures/fig05_model_comparison.png)

The Random Forest achieves the lowest error, mainly because the accelerator pedal (`ACC`) correlates strongly with current (`r = +0.91`) and accounts for ~90% of its feature importance. While accurate for this specific car, a pedal-based model depends on the vehicle's pedal mapping, whereas the physics model is easier to interpret and adapt to other vehicles.

### 5. Error Analysis

- **Mean baseline:** misses high-load regions (about 36 A low above 80 km/h and 29 A low uphill).
- **Physics model:** lowest error during braking (14.6 A MAE) and highest at highway speed (up to 45 A MAE).
- **Random Forest:** stays between 2.6 A and 7.4 A MAE across all speed bands, with its largest bias around -3.5 A at 80-100 km/h.

### 6. ECO Mode Comparison

Trip 4 toggles ECO mode on and off four times. Comparing raw averages shows higher current when ECO is active (49.5 A vs. 19.7 A), because the driver pressed the accelerator pedal harder during ECO-on segments (27% vs. 12% mean pedal) and drove slightly uphill (+2.2% vs. -1.2% grade).

When comparing only samples within the same speed band and accelerator pedal quintile, ECO-on current is lower by 16-34 A (about -20 A on average).

![ECO mode comparison](results/figures/fig04_eco_regime.png)

## Project Structure

```text
main.py                 main script to run the full pipeline
exploration.ipynb       step-by-step analysis notebook with saved outputs
src/
  cleaning.py           CSV loading, timestamp cleaning, range checks, flags
  modeling.py           features, time splits, physics OLS, Random Forest, error tables
  plots.py              all 7 figures and matched ECO comparison
tests/test_pipeline.py  10 unit tests
results/figures/        fig01 ... fig07
results/tables/         CSV summary tables
data/raw/               dataset.csv (not tracked in Git)
```

## License

- **Code:** MIT License (Can Keçilioğlu, 2026)
- **Dataset:** GPL-3.0 (original authors; raw data not redistributed)
