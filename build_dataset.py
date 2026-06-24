import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load HarvestStat maize yields
print("Loading HarvestStat Africa ...")
hs = pd.read_csv("data/hvstat_africa_data_v1.1.csv")

maize = hs[
    (hs["country_code"] == "NG") &
    (hs["product"] == "Maize") &
    (hs["qc_flag"] == 0)
].copy()

maize = maize[
    (maize["harvest_year"] >= 2003) &
    (maize["harvest_year"] <= 2022)
].copy()

maize = maize[[
    "admin_1", "harvest_year",
    "yield", "area", "production"
]].rename(columns={
    "admin_1":      "state_name",
    "harvest_year": "year",
    "yield":        "yield_t_ha",
    "area":         "crop_area_ha",
    "production":   "production_mt",
})

maize["state_name"] = maize["state_name"].str.strip()
print(
    f"  Maize records: {len(maize)}  |  states: {maize['state_name'].nunique()}")

# 2. Load satellite datasets
print("Loading satellite datasets ...")

# Cropland-masked NDVI
ndvi = pd.read_csv("data/ndvi_nigeria_cropmasked_task.csv")
ndvi = ndvi.rename(columns={
    "NDVI_early_crop": "NDVI_early",
    "NDVI_peak_crop":  "NDVI_peak",
    "NDVI_late_crop":  "NDVI_late"
})
ndvi["state_name"] = ndvi["state_name"].str.strip()

rain = pd.read_csv("data/rainfall_nigeria.csv")

# Standardise Rain_dry → Rain_late

if "Rain_dry" in rain.columns and "Rain_late" not in rain.columns:
    rain = rain.rename(columns={"Rain_dry": "Rain_late"})
    print("  Renamed 'Rain_dry' → 'Rain_late' in rainfall CSV")
elif "Rain_late" in rain.columns:
    print("  [OK] 'Rain_late' column already present in rainfall CSV")
else:
    raise KeyError("Cannot find 'Rain_dry' or 'Rain_late' in rainfall CSV. "
                   "Check column names.")

temp = pd.read_csv("data/temperature_nigeria.csv")
lst = pd.read_csv("data/lst_nigeria.csv")

sat = ndvi.merge(rain, on=["year", "state_name", "state_code"], how="outer")
sat = sat.merge(temp, on=["year", "state_name", "state_code"], how="outer")
sat = sat.merge(lst,  on=["year", "state_name", "state_code"], how="outer")
print(
    f"  Satellite records: {len(sat)}  |  states: {sat['state_name'].nunique()}")

# 3. Load soil data
print("Loading soil data ...")
soil = pd.read_csv("data/nigeria_soil_state_final.csv")
soil = soil.rename(columns={"ADM1_NAME": "state_name"})

SOIL_NAME_MAP = {"Nassarawa": "Nasarawa"}
soil["state_name"] = soil["state_name"].replace(SOIL_NAME_MAP)
soil["state_name"] = soil["state_name"].str.strip()
print(
    f"  Soil records: {len(soil)}  |  states: {soil['state_name'].nunique()}")

# 4. Harmonise state names
NAME_MAP = {
    "Nassarawa": "Nasarawa",
    "Abuja":     "Federal Capital Territory",
}


def normalise(name):
    return NAME_MAP.get(name.strip(), name.strip())


maize["state_name"] = maize["state_name"].apply(normalise)
sat["state_name"] = sat["state_name"].apply(normalise)

only_maize = set(maize["state_name"]) - set(sat["state_name"])
only_sat = set(sat["state_name"]) - set(maize["state_name"])
if only_maize:
    print(f"  States only in HarvestStat: {only_maize}")
if only_sat:
    print(f"  States only in satellite:   {only_sat}")

assert len(only_maize) == 0, f"Unmatched HarvestStat states: {only_maize}"

# 5. Merge yield + satellite
print("Merging yields with satellite data ...")
panel = pd.merge(maize, sat, on=["state_name", "year"], how="inner")
print(
    f"  Merged: {len(panel)} rows  |  states: {panel['state_name'].nunique()}")

# 6. Merge soil properties (static)
panel = panel.merge(soil, on="state_name", how="left")

fct_mask = panel["state_name"] == "Federal Capital Territory"
neighbours = panel[panel["state_name"].isin(["Nasarawa", "Niger", "Kaduna"])]
for col in ["SOC", "pH", "Clay", "Sand", "CEC"]:
    panel.loc[fct_mask, col] = neighbours[col].mean()

missing_soil = panel["SOC"].isna().sum()
if missing_soil:
    print(f"  Warning: {missing_soil} rows have missing soil data")
    print(
        f"  Missing states: {panel[panel['SOC'].isna()]['state_name'].unique()}")

# 7. Agro-ecological zones (6-zone classification)
ZONES = {
    "Mangrove/Freshwater Swamp": [
        "Lagos", "Delta", "Bayelsa", "Rivers", "Akwa Ibom"
    ],
    "Humid Forest": [
        "Abia", "Anambra", "Cross River", "Ebonyi", "Edo",
        "Imo", "Ondo"
    ],
    "Derived Savanna": [
        "Ekiti", "Enugu", "Kogi", "Kwara", "Ogun", "Osun", "Oyo"
    ],
    "Guinea Savanna": [
        "Adamawa", "Benue", "Federal Capital Territory", "Kaduna",
        "Nasarawa", "Niger", "Plateau", "Taraba"
    ],
    "Sudan Savanna": [
        "Bauchi", "Gombe", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"
    ],
    "Sahel Savanna": [
        "Borno", "Jigawa", "Yobe"
    ],
}

zone_map = {s: z for z, states in ZONES.items() for s in states}
panel["agrozone"] = panel["state_name"].map(zone_map)

unzoned = panel[panel["agrozone"].isna()]["state_name"].unique()
assert len(unzoned) == 0, f"Unzoned states: {unzoned}"

# 8. Drop columns not needed for modelling
drop_cols = ["crop_area_ha", "production_mt", "state_code"]
panel = panel.drop(columns=[c for c in drop_cols if c in panel.columns])

# 9. Lagged variables
panel = panel.sort_values(["state_name", "year"])

lag_predictors = [
    "NDVI_early", "NDVI_peak", "NDVI_late",
    "Rain_early", "Rain_main", "Rain_late",
    "Temp_mean", "Temp_peak", "lst_peak_c"
]

for col in lag_predictors:
    if col in panel.columns:
        panel[f"{col}_lag1"] = panel.groupby("state_name")[col].shift(1)
    else:
        print(f"  Warning: lag predictor '{col}' not found in panel — skipped")

panel["yield_lag1"] = panel.groupby("state_name")["yield_t_ha"].shift(1)

# 10. Create modelling panel (drop 2003)
panel_model = panel[panel["year"] >= 2004].copy()
panel_model = panel_model.sort_values(
    ["state_name", "year"]
).reset_index(drop=True)

print(f"  Full panel (2003-2022): {len(panel)} rows")
print(f"  Model panel (2004-2022): {len(panel_model)} rows")

# 11. Cropland fraction diagnostic

print("\n──Cropland fraction diagnostic ──")
if "cropland_pixels" in panel_model.columns:
    crop_diag = (
        panel_model.groupby(["state_name", "agrozone"])["cropland_pixels"]
        .agg(
            mean_cropland_px=("mean"),
            cv_cropland_px=(lambda x: x.std() / x.mean() * 100
                            if x.mean() > 0 else np.nan),
            n_years=("count"),
        )
        .reset_index()
        .sort_values("mean_cropland_px", ascending=False)
    )

    # Flag states with very low cropland pixel counts (< 500 px ≈ 500 km²)
    # as potentially unreliable for NDVI aggregation
    crop_diag["low_cropland_flag"] = crop_diag["mean_cropland_px"] < 500

    crop_diag.to_csv("results/cropland_mix_diag.csv", index=False)
    print("  Saved → results/cropland_mix_diag.csv")

    low_flag = crop_diag[crop_diag["low_cropland_flag"]]
    if len(low_flag) > 0:
        print(f"  ⚠  {len(low_flag)} states with <500 mean cropland pixels:")
        print(f"     {low_flag['state_name'].tolist()}")
    else:
        print("  All states have ≥500 mean cropland pixels")

    # Zone-level summary of cropland coverage
    zone_crop = (
        panel_model.groupby("agrozone")["cropland_pixels"]
        .agg(["mean", "std"])
        .round(0)
        .rename(columns={"mean": "mean_px", "std": "std_px"})
    )
    print("\n  Cropland pixels by zone:")
    print(zone_crop.to_string())
else:
    print("  ⚠  'cropland_pixels' not in panel — "
          "run NDVI extraction with pixel-count output to enable this diagnostic")

# 12. Missing value audit
print("\n── Missing values in model panel ──")
miss = panel_model.isnull().sum()
miss = miss[miss > 0]
if len(miss) == 0:
    print("  None — panel is complete")
else:
    print(miss.to_string())

before = len(panel_model)
panel_model = panel_model.dropna()
after = len(panel_model)
if before != after:
    print(f"\n  Dropped {before - after} rows with missing predictors; "
          f"final panel = {after} rows")

# 13. Save
panel.to_csv("data/panel_2003_2022.csv", index=False)
panel_model.to_csv("data/panel_model.csv", index=False)

# 14. Diagnostic output
print("\n── First 5 rows of modelling panel (2004-2022) ──")
print(panel_model.head(5).to_string())

print("\n── Zone counts ──")
print(panel_model["agrozone"].value_counts().to_string())

print("\n── Yield stats by zone ──")
print(
    panel_model.groupby("agrozone")["yield_t_ha"]
    .agg(["mean", "std", "count"])
    .round(3)
    .to_string()
)

print("\n── Column list (final panel) ──")
print(list(panel_model.columns))
