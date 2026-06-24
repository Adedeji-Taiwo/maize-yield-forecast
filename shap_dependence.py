import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

os.makedirs("figures", exist_ok=True)

# 1. Load inputs
PANEL_PATH = "data/panel_model.csv"
SHAP3_PATH = "results/shap_values_block3.csv"
IMPORT3_PATH = "results/shap_importance_block3.csv"

for p in [SHAP3_PATH, IMPORT3_PATH, PANEL_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} not found — run shap_analysis.py first.")

panel = pd.read_csv(PANEL_PATH)
shap3 = pd.read_csv(SHAP3_PATH)
import3 = pd.read_csv(IMPORT3_PATH)

# Backward-compat
if "Rain_dry" in panel.columns and "Rain_late" not in panel.columns:
    panel = panel.rename(columns={"Rain_dry": "Rain_late"})

# 2. Top 3 features from Block 3
top3 = import3.sort_values("rank").head(3)["feature"].tolist()

DISPLAY_NAMES = {
    "time_trend":     "Time trend (years since 2004)",
    "NDVI_early":     "NDVI early-season mean (Apr–May)",
    "NDVI_peak":      "NDVI peak-season mean (Jun–Aug)",
    "NDVI_late":      "NDVI late-season mean (Sep–Oct)",
    "ndvi_deviation": "NDVI deviation from state mean",
    "Rain_early":     "Rainfall early-season total (mm)",
    "Rain_main":      "Rainfall main-season total (mm)",
    "Rain_late":      "Rainfall late-season total (mm)",
    "Temp_mean":      "Growing-season air temperature (°C, Apr–Oct)",
    "Temp_peak":      "Peak-season air temperature (°C, Jun–Aug)",
    "lst_peak_c":     "LST peak daytime mean (°C, Jun–Aug)",
    "yield_lag1":     "Prior-year yield (t ha⁻¹)",
}

AXIS_LABELS = {
    "time_trend":     "Time trend (years since 2004)",
    "Temp_mean":      "Growing-season air temperature (°C)",
    "Temp_peak":      "Peak-season air temperature (°C)",
    "NDVI_late":      "Late-season NDVI",
    "NDVI_peak":      "Peak-season NDVI",
    "ndvi_deviation": "NDVI deviation from state mean",
    "Rain_main":      "Main-season rainfall (mm)",
}

print(f"Top 3 Block 3 predictors: {top3}")

# 3. Extract SHAP values and feature values from CSV

shap_value_columns = {}
featval_columns = {}
for col in shap3.columns:
    if col.startswith("shap_"):
        feat = col[5:]
        shap_value_columns[feat] = col
    elif col.startswith("featval_"):
        feat = col[8:]
        featval_columns[feat] = col

# Verify top3 features are present
for feat in top3:
    if feat not in shap_value_columns:
        raise KeyError(f"SHAP column for feature '{feat}' not found in CSV")
    if feat not in featval_columns:
        raise KeyError(f"Featval column for feature '{feat}' not found in CSV")

# Build working arrays
for feat in top3:
    shap3[f"_val_{feat}"] = shap3[featval_columns[feat]].values
    shap3[f"_shap_{feat}"] = shap3[shap_value_columns[feat]].values

# 4. Agrozone colours
ZONE_COLORS = {
    "Derived Savanna":             "#1a9641",
    "Guinea Savanna":              "#4575b4",
    "Sudan Savanna":               "#fc8d59",
    "Sahel Savanna":               "#d73027",
    "Humid Forest":                "#91bfdb",
    "Mangrove/Freshwater Swamp":   "#c2a5cf",
}
DEFAULT_COLOR = "grey"

# Merge agrozone into shap3
shap3 = shap3.merge(
    panel[["state_name", "year", "agrozone"]].drop_duplicates(),
    on=["state_name", "year"], how="left"
)

# 5. Three-panel dependence figure (NO trend lines)
# Font sizes increased by 2 pt relative to previous version
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

panel_labels = ["(a)", "(b)", "(c)"]

for ax, feat, panel_lbl in zip(axes, top3, panel_labels):
    val_col = f"_val_{feat}"
    shap_col = f"_shap_{feat}"

    x = shap3[val_col].values
    y = shap3[shap_col].values

    # Zone-coloured scatter
    zones_present = shap3["agrozone"].dropna().unique()
    for zone in zones_present:
        mask = shap3["agrozone"] == zone
        c = ZONE_COLORS.get(zone, DEFAULT_COLOR)
        ax.scatter(x[mask], y[mask],
                   c=c, alpha=0.55, s=22, label=zone,
                   edgecolors="none", rasterized=True)

    # Zero SHAP reference line
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    x_label = AXIS_LABELS.get(feat, DISPLAY_NAMES.get(feat, feat))
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel("SHAP value (impact on predicted yield)",
                  fontsize=14)
    ax.set_title(f"{panel_lbl}  {DISPLAY_NAMES.get(feat, feat)}",
                 fontsize=14, fontweight="bold", loc="left")
    ax.tick_params(labelsize=13)
    ax.grid(axis="both", linestyle="--", alpha=0.3)

# Single shared legend
handles = [
    plt.Line2D([0], [0], marker="o", color="w",
               markerfacecolor=ZONE_COLORS.get(z, DEFAULT_COLOR),
               markersize=9, label=z)
    for z in ZONE_COLORS if z in zones_present
]
fig.legend(
    handles=handles,
    title="Agroecological zone",
    loc="lower center",
    ncol=min(len(handles), 6),
    fontsize=14,
    title_fontsize=14,
    bbox_to_anchor=(0.5, -0.12),
    frameon=True,
)

fig.tight_layout(pad=2.0)
fig.savefig(
    "figures/fig8_shap_dependence.png",
    dpi=300, bbox_inches="tight", facecolor="white"
)
plt.close()
print("Saved → figures/fig8_shap_dependence.png")
print(f"  Panels: {[DISPLAY_NAMES.get(f, f) for f in top3]}")
