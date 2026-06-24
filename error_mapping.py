import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Load panel
PANEL_PATH = "data/panel_model.csv"
if not os.path.exists(PANEL_PATH):
    raise FileNotFoundError(
        f"Panel not found at '{PANEL_PATH}'. Run build_panel.py first.")

panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()
panel["time_trend"] = panel["year"] - panel["year"].min()

# backward-compat shim — rename Rain_dry → Rain_late if needed
if "Rain_dry" in panel.columns and "Rain_late" not in panel.columns:
    panel = panel.rename(columns={"Rain_dry": "Rain_late"})
    print(" Renamed 'Rain_dry' → 'Rain_late' in loaded panel")
elif "Rain_late" not in panel.columns:
    raise KeyError(
        "Neither 'Rain_late' nor 'Rain_dry' found in panel. "
        "Re-run build_panel.py to regenerate the panel with the correct column name.")

TARGET = "yield_t_ha"
YEARS = sorted(panel["year"].unique())

# 2. Block 3 feature set
STATIC_FEATURES = [
    "time_trend",
    "NDVI_early", "NDVI_peak", "NDVI_late",
    "Rain_early",  "Rain_main", "Rain_late",
    "Temp_mean",   "Temp_peak",
    "lst_peak_c",
]
# ndvi_deviation is computed inside the LOYO loop (training years only)
FEATURES = STATIC_FEATURES + ["ndvi_deviation"]

RF_KWARGS = dict(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)

# 3. LOYO prediction
# CLEAN-EM2: initialise yield_pred once; no redundant per-fold reset
panel["yield_pred"] = np.nan

for test_year in YEARS:
    # exclude ONLY the test year (no test_year+1)
    train = panel[panel["year"] != test_year].copy()
    test = panel[panel["year"] == test_year].copy()

    # NDVI deviation: state mean computed from training years only
    ndvi_map = train.groupby("state_name")["NDVI_peak"].mean().to_dict()
    global_ndvi = train["NDVI_peak"].mean()

    train["ndvi_deviation"] = (
        train["NDVI_peak"]
        - train["state_name"].map(ndvi_map).fillna(global_ndvi)
    )
    test["ndvi_deviation"] = (
        test["NDVI_peak"]
        - test["state_name"].map(ndvi_map).fillna(global_ndvi)
    )

    train = train.dropna(subset=FEATURES + [TARGET])
    test = test.dropna(subset=FEATURES + [TARGET])

    if len(test) == 0:
        continue

    rf = RandomForestRegressor(**RF_KWARGS)
    rf.fit(train[FEATURES].values, train[TARGET].values)
    preds = rf.predict(test[FEATURES].values)

    # CLEAN-EM2: single assignment only
    panel.loc[test.index, "yield_pred"] = preds

# 4. Prediction error (observed − predicted)
panel["error"] = panel[TARGET] - panel["yield_pred"]

valid = panel.dropna(subset=["error"])
print(f"Valid predictions: {len(valid)} / {len(panel)} observations")
print(f"National mean error : {valid['error'].mean():+.4f} t/ha")
print(f"National RMSE       : {np.sqrt((valid['error']**2).mean()):.4f} t/ha")
print(f"National MAE        : {valid['error'].abs().mean():.4f} t/ha")

# 5. State-level aggregation
state_error = (
    valid.groupby("state_name")
    .agg(
        mean_error=("error", "mean"),
        mae=("error", lambda x: x.abs().mean()),
        rmse=("error", lambda x: np.sqrt((x**2).mean())),
        n_obs=("error", "count"),
    )
    .reset_index()
)
state_error.to_csv("results/state_prediction_error.csv", index=False)
print("\nSaved → results/state_prediction_error.csv")

# 6. Zone-level aggregation
if "agrozone" in valid.columns:
    zone_error = (
        valid.groupby("agrozone")
        .agg(
            mean_error=("error", "mean"),
            mae=("error", lambda x: x.abs().mean()),
            rmse=("error", lambda x: np.sqrt((x**2).mean())),
            n_obs=("error", "count"),
        )
        .reset_index()
        .sort_values("rmse", ascending=False)
    )
    zone_error.to_csv("results/zone_error_summary.csv", index=False)
    print("Saved → results/zone_error_summary.csv")
    print("\n── Zone error summary (sorted by RMSE) ──")
    print(zone_error.to_string(
        index=False,
        formatters={
            "mean_error": "{:+.3f}".format,
            "mae":        "{:.3f}".format,
            "rmse":       "{:.3f}".format,
        }
    ))
else:
    print("  ⚠  'agrozone' column not found — zone summary skipped.")

# 7. Load Nigeria boundaries
BOUNDARY_GPKG = "data/hvstat_africa_boundary_v1.1.gpkg"
if not os.path.exists(BOUNDARY_GPKG):
    raise FileNotFoundError(
        f"Boundary file not found: '{BOUNDARY_GPKG}'.")

gdf = gpd.read_file(BOUNDARY_GPKG)
ng = gdf[gdf["country_code"] == "NG"].copy()
ng["admin_2"] = ng["admin_2"].astype(str).str.strip()
ng = ng[(ng["admin_2"].str.lower() == "none") | (ng["admin_2"].isna())].copy()
ng["state_name"] = ng["admin_1"].astype(str).str.strip()

NAME_MAP = {
    "Abuja":     "Federal Capital Territory",
    "FCT":       "Federal Capital Territory",
    "Nassarawa": "Nasarawa",
}
ng["state_name"] = ng["state_name"].replace(NAME_MAP)
state_error["state_name"] = state_error["state_name"].replace(NAME_MAP)

# 8. Merge errors to geometry
ng_err = ng.merge(state_error, on="state_name", how="left")
n_missing = ng_err["mean_error"].isna().sum()
if n_missing:
    print(f"\n  ⚠  {n_missing} states missing error data after spatial join:")
    print(
        "    ", ng_err.loc[ng_err["mean_error"].isna(), "state_name"].tolist())

# 9. Diverging colour scale (centred at zero)
vmax = max(
    abs(ng_err["mean_error"].dropna().min()),
    abs(ng_err["mean_error"].dropna().max())
)
vmax = round(vmax + 0.02, 2)
vmin = -vmax
norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

try:
    cmap = mpl.colormaps["RdBu_r"]
except AttributeError:
    cmap = plt.cm.get_cmap("RdBu_r")

# 10. Draw map
fig, ax = plt.subplots(1, 1, figsize=(9, 9))

ng_err.plot(
    column="mean_error",
    cmap=cmap,
    norm=norm,
    linewidth=0.6,
    edgecolor="black",
    legend=False,
    missing_kwds={"color": "#D0D0D0", "label": "No data"},
    ax=ax,
)

ax.set_title(
    "Mean Prediction Error (observed − predicted, t ha⁻¹)\n"
    "Block 3 (EO-only model, MODIS NDVI + CHIRPS + ERA5 + LST) — LOYO",
    fontsize=13, pad=12,
)
ax.axis("off")

# State labels
label_pts = ng_err.copy()
label_pts["lp"] = label_pts.geometry.representative_point()

ABBREV = {
    "Federal Capital Territory": "FCT",
    "Akwa Ibom":                 "Akwa\nIbom",
    "Cross River":               "Cross\nRiver",
}

for _, row in label_pts.iterrows():
    if pd.isna(row.get("mean_error")):
        continue
    ax.text(
        row["lp"].x, row["lp"].y,
        ABBREV.get(row["state_name"], row["state_name"]),
        ha="center", va="center",
        fontsize=7.5, color="black", fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
    )

# Colourbar
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(
    sm, ax=ax,
    orientation="horizontal",
    fraction=0.028, pad=0.02, shrink=0.85, aspect=40,
)
cbar.set_label(
    "Mean prediction error (t ha⁻¹)\n"
    "Blue = over-prediction  |  Red = under-prediction",
    fontsize=11, labelpad=8,
)
cbar.outline.set_linewidth(0.8)

# National stats annotation
bbox_props = dict(boxstyle="round,pad=0.4", fc="white", ec="grey", alpha=0.8)
ax.annotate(
    f"National mean error = {valid['error'].mean():+.3f} t ha⁻¹\n"
    f"National RMSE       = {np.sqrt((valid['error']**2).mean()):.3f} t ha⁻¹",
    xy=(0.02, 0.04), xycoords="axes fraction",
    fontsize=9, bbox=bbox_props,
)

fig.tight_layout()
fig.savefig("figures/fig_error_map.png", dpi=300, bbox_inches="tight")
plt.close()
print("\nSaved → figures/fig_error_map.png")
print("Error mapping complete.")
