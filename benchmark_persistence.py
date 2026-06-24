import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

os.makedirs("results", exist_ok=True)

# 1. Load panel
PANEL_PATH = "data/panel_model.csv"
panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()
panel["time_trend"] = panel["year"] - panel["year"].min()

TARGET = "yield_t_ha"
YEARS = sorted(panel["year"].unique())

# Check that yield_lag1 exists
if "yield_lag1" not in panel.columns:
    raise RuntimeError(
        "Column 'yield_lag1' not found in panel. Run build_panel.py first.")

# 2. Tuned hyperparameters
RF_PARAMS = dict(n_estimators=300, max_depth=10, min_samples_leaf=5,
                 random_state=42, n_jobs=1)

# 3. Helper function


def evaluate(feature_list, label):
    y_true_all, y_pred_all = [], []
    for test_year in YEARS:
        train = panel[panel["year"] != test_year].copy()
        test = panel[panel["year"] == test_year].copy()

        #  Drop training rows whose lagged yield comes from the test year
        train = train[train["year"] != test_year + 1]

        features = feature_list[:]   # no dynamic NDVI deviation here

        train = train.dropna(subset=features + [TARGET])
        test = test.dropna(subset=features + [TARGET])
        if len(test) == 0:
            continue

        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(train[features].values, train[TARGET].values)
        y_pred = rf.predict(test[features].values)

        y_true_all.extend(test[TARGET].values)
        y_pred_all.extend(y_pred)

    y_true_arr = np.array(y_true_all)
    y_pred_arr = np.array(y_pred_all)
    r2 = r2_score(y_true_arr, y_pred_arr)
    rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))
    print(f"{label:30s}  R²={r2:.4f}  RMSE={rmse:.4f}")
    return r2, rmse


# 4. Run benchmarks
results = []

r2, rmse = evaluate(["yield_lag1"], "Persistence‑only")
results.append({"Model": "Persistence‑only", "R2_pooled": r2, "RMSE": rmse})

r2, rmse = evaluate(["yield_lag1", "time_trend"], "Persistence + trend")
results.append({"Model": "Persistence + trend", "R2_pooled": r2, "RMSE": rmse})

# 5. Save
df = pd.DataFrame(results)
df.to_csv("results/persistence_benchmark.csv", index=False)
print("\nSaved → results/persistence_benchmark.csv")
print(df.to_string(index=False))
