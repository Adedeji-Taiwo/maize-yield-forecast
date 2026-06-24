import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patheffects as pe


# CONFIG
PANEL_PATH = "data/panel_2003_2022.csv"
BOUNDARY_GPKG = "data/hvstat_africa_boundary_v1.1.gpkg"
OUT_FIG = "figures/fig1b_mean_maize_yield.png"

TITLE = "Fig. 1b. Mean State Maize Yield (t/ha), 2003–2022"
CBAR_LABEL = "Mean maize yield (t/ha)"

ADD_LABELS = True
LABEL_FONTSIZE = 9
LABEL_COLOR = "black"
LABEL_OUTLINE = "white"

os.makedirs("figures", exist_ok=True)

# 1) Load panel and compute mean yield per state
panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()

# ← Align column name with the rest of the script
if "yield_t_ha" in panel.columns and "yield_maize_t_ha" not in panel.columns:
    panel = panel.rename(columns={"yield_t_ha": "yield_maize_t_ha"})

ys = (panel.groupby("state_name")["yield_maize_t_ha"]
      .mean()
      .reset_index()
      .rename(columns={"yield_maize_t_ha": "mean_yield"}))


# 2) Load boundaries and filter Nigeria Admin-1
gdf = gpd.read_file(BOUNDARY_GPKG)

ng = gdf[gdf["country_code"] == "NG"].copy()
ng["admin_2"] = ng["admin_2"].astype(str).str.strip()
ng = ng[(ng["admin_2"].str.lower() == "none") | (ng["admin_2"].isna())].copy()

ng["state_name"] = ng["admin_1"].astype(str).str.strip()

NAME_MAP = {
    "Abuja": "Federal Capital Territory",
    "FCT": "Federal Capital Territory",
    "Nassarawa": "Nasarawa",
}
ng["state_name"] = ng["state_name"].replace(NAME_MAP)
ys["state_name"] = ys["state_name"].replace(NAME_MAP)


# 3) Join yields to geometry
ng_y = ng.merge(ys, on="state_name", how="left")

missing = ng_y["mean_yield"].isna().sum()
print(f"States with missing yield after join: {missing} / {len(ng_y)}")
if missing:
    print("Missing state names:",
          ng_y.loc[ng_y["mean_yield"].isna(), "state_name"].tolist())


# 4) Plot map
fig, ax = plt.subplots(1, 1, figsize=(8.5, 8.5))
cmap = mpl.cm.get_cmap("YlGn")

ng_y.plot(
    column="mean_yield",
    cmap=cmap,
    linewidth=0.6,
    edgecolor="black",
    legend=False,
    missing_kwds={"color": "#D9D9D9", "label": "No data"},
    ax=ax
)

ax.set_title(TITLE, fontsize=13)
ax.axis("off")


# 5) State labels

if ADD_LABELS:
    label_points = ng_y.copy()
    label_points["label_point"] = label_points.geometry.representative_point()

    DISPLAY_NAMES = {
        "Federal Capital Territory": "FCT",
        "Akwa Ibom": "Akwa\nIbom",
        "Cross River": "Cross\nRiver",
    }

    for _, row in label_points.iterrows():
        if pd.isna(row["mean_yield"]):
            continue
        x = row["label_point"].x
        y = row["label_point"].y
        name = row["state_name"]
        label = DISPLAY_NAMES.get(name, name)

        ax.text(
            x, y, label,
            ha="center", va="center",
            fontsize=LABEL_FONTSIZE,
            color=LABEL_COLOR,
            fontweight="bold",
            path_effects=[pe.withStroke(
                linewidth=2.5, foreground=LABEL_OUTLINE)]
        )


# 6) Colorbar
vmin = float(ng_y["mean_yield"].min())
vmax = float(ng_y["mean_yield"].max())
ticks = np.round(np.linspace(vmin, vmax, 6), 2)

norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm._A = []

cbar = fig.colorbar(
    sm,
    ax=ax,
    orientation="horizontal",
    fraction=0.028,
    pad=0.002,
    shrink=0.85,
    aspect=40,
    ticks=ticks
)

cbar.set_label(CBAR_LABEL, fontsize=12, labelpad=8)
cbar.ax.tick_params(labelsize=10)
cbar.ax.set_xticklabels([f"{t:.2f}" for t in ticks])
cbar.outline.set_linewidth(0.8)

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
plt.show()

print(f"Saved: {OUT_FIG}")

# ZONE‑LEVEL SUMMARY
panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()
if "yield_t_ha" in panel.columns and "yield_maize_t_ha" not in panel.columns:
    panel = panel.rename(columns={"yield_t_ha": "yield_maize_t_ha"})

zone_mean = (panel.groupby("agrozone")["yield_maize_t_ha"]
             .agg(['mean', 'std', 'count'])
             .reset_index()
             .rename(columns={"mean": "mean_yield",
                              "std": "std_yield",
                              "count": "n_obs"}))

zone_mean["cv"] = zone_mean["std_yield"] / zone_mean["mean_yield"] * 100

print("\n=== Mean Yield by Zone (2003–2022) ===")
print(zone_mean.round(3))

# STATE‑LEVEL SUMMARY
state_summary = (panel.groupby("state_name")["yield_maize_t_ha"]
                 .agg(['mean', 'std', 'min', 'max', 'count'])
                 .reset_index()
                 .rename(columns={
                     "mean": "mean_yield_t_ha",
                     "std": "std_deviation",
                     "min": "min_yield",
                     "max": "max_yield",
                     "count": "years_of_data"
                 }))

state_summary["cv_percent"] = (
    state_summary["std_deviation"] / state_summary["mean_yield_t_ha"]) * 100

state_summary = state_summary.sort_values("state_name").reset_index(drop=True)

print("\n=== State Yield Summary (2003–2022) ===")
print(state_summary.to_string(index=False, formatters={
    'mean_yield_t_ha': '{:.3f}'.format,
    'std_deviation': '{:.3f}'.format,
    'min_yield': '{:.2f}'.format,
    'max_yield': '{:.2f}'.format,
    'cv_percent': '{:.1f}%'.format
}))
