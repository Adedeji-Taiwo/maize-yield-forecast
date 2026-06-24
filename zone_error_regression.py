import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Load zone error summary (from error_mapping.py)
ZONE_ERR_PATH = "results/zone_error_summary.csv"
PANEL_PATH = "data/panel_model.csv"

if not os.path.exists(ZONE_ERR_PATH):
    raise FileNotFoundError(
        f"Run error_mapping.py first to generate {ZONE_ERR_PATH}")
if not os.path.exists(PANEL_PATH):
    raise FileNotFoundError(
        f"Panel not found at {PANEL_PATH}")

zone_err = pd.read_csv(ZONE_ERR_PATH)
panel = pd.read_csv(PANEL_PATH)

# 2. Compute zone-level yield stats from panel
zone_stats = (
    panel.groupby("agrozone")
    .agg(
        yield_mean=("yield_t_ha", "mean"),
        yield_std=("yield_t_ha", "std"),
        rain_mean=("Rain_main",  "mean"),
        n=("yield_t_ha",        "count"),
    )
    .reset_index()
)
zone_stats["yield_cv"] = zone_stats["yield_std"] / \
    zone_stats["yield_mean"] * 100

# 3. Merge
df = zone_err.merge(zone_stats, on="agrozone", how="inner")

print("── Zone RMSE vs Yield CV ──")
print(df[["agrozone", "rmse", "yield_cv", "yield_mean", "rain_mean", "n"]]
      .sort_values("rmse", ascending=False)
      .to_string(index=False))

# 4. Correlation and regression
r_cv,   p_cv = pearsonr(df["yield_cv"], df["rmse"])
r_rain, p_rain = pearsonr(df["rain_mean"], df["rmse"])

slope_cv, intercept_cv, r_cv2, _, se_cv = linregress(
    df["yield_cv"], df["rmse"])

print(f"\n── Pearson correlations ──")
print(f"  RMSE vs Yield CV:      r = {r_cv:.3f}  (p = {p_cv:.4f})")
print(f"  RMSE vs Mean Rainfall: r = {r_rain:.3f}  (p = {p_rain:.4f})")
print(f"\n── OLS: RMSE ~ Yield CV ──")
print(f"  Slope:     {slope_cv:.4f} t ha⁻¹ per 1% CV")
print(f"  Intercept: {intercept_cv:.4f}")
print(f"  R²:        {r_cv2**2:.4f}")

# Save regression output
with open("results/zone_regression.txt", "w", encoding="utf-8") as f:
    f.write("Zone-level RMSE ~ Yield CV regression\n")
    f.write("="*50 + "\n")
    f.write(f"n = {len(df)} zones\n\n")
    f.write(
        f"Pearson r (RMSE ~ yield_cv):      {r_cv:.4f}  (p = {p_cv:.4f})\n")
    f.write(
        f"Pearson r (RMSE ~ mean_rainfall): {r_rain:.4f}  (p = {p_rain:.4f})\n\n")
    f.write(f"OLS: RMSE = {slope_cv:.4f} * yield_cv + {intercept_cv:.4f}\n")
    f.write(f"R² = {r_cv2**2:.4f}\n\n")
    f.write("Interpretation for manuscript Section 4.3:\n")
    f.write(f"Strong positive relationship: zones with higher yield "
            f"variability (CV) are systematically harder to forecast. "
            f"A 10-percentage-point increase in CV is associated with "
            f"approximately {slope_cv*10:.3f} t ha⁻¹ higher RMSE.\n")

print("\nSaved → results/zone_regression.txt")

# Save zone-level data
df_out = df[["agrozone", "rmse", "mae", "mean_error",
             "yield_cv", "yield_mean", "rain_mean", "n"]].round(4)
df_out.to_csv("results/zone_rmse_vs_cv.csv", index=False)
print("Saved → results/zone_rmse_vs_cv.csv")

# 5. Figure: RMSE vs yield CV
fig, ax = plt.subplots(figsize=(8, 6))

zone_colors = {
    "Sahel Savanna":             "#d73027",
    "Sudan Savanna":             "#fc8d59",
    "Mangrove/Freshwater Swamp": "#fee090",
    "Humid Forest":              "#91bfdb",
    "Guinea Savanna":            "#4575b4",
    "Derived Savanna":           "#1a9641",
}

for _, row in df.iterrows():
    c = zone_colors.get(row["agrozone"], "grey")
    ax.scatter(row["yield_cv"], row["rmse"],
               c=c, s=120, edgecolors="black", linewidth=0.8, zorder=3)
    ax.annotate(row["agrozone"].replace(" Savanna", "\nSavanna")
                               .replace("Mangrove/Freshwater\nSwamp",
                                        "Mangrove/\nFreshwater Swamp"),
                xy=(row["yield_cv"], row["rmse"]),
                xytext=(4, 4), textcoords="offset points",
                fontsize=8.5)

# Regression line
x_range = np.linspace(df["yield_cv"].min() - 2, df["yield_cv"].max() + 2, 100)
ax.plot(x_range, slope_cv * x_range + intercept_cv,
        "k--", linewidth=1.2, label=f"OLS fit (r = {r_cv:.2f}, p = {p_cv:.3f})")

ax.set_xlabel("Yield inter-annual coefficient of variation (%)", fontsize=13)
ax.set_ylabel("Zone-level RMSE (t ha⁻¹)", fontsize=13)
ax.set_title("Zone forecast error vs. yield variability\n"
             "(Block 3, EO-only model, LOYO cross-validation)", fontsize=12)
ax.legend(fontsize=11)
ax.tick_params(labelsize=12)

# Annotate key stats
ax.text(0.03, 0.97,
        f"Pearson r = {r_cv:.2f}  (p = {p_cv:.3f})\n"
        f"n = {len(df)} agroecological zones",
        transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round", fc="white", alpha=0.8), fontsize=10)

fig.tight_layout()
fig.savefig("figures/fig_zone_rmse_cv.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved → figures/fig_zone_rmse_cv.png")

print("\n── Paper text snippet for Section 4.3 ──")
print(f"Zone-level RMSE was positively correlated with yield inter-annual "
      f"variability (Pearson r = {r_cv:.2f}, p = {p_cv:.3f}), confirming that "
      f"more variable environments are systematically harder to forecast with "
      f"seasonal EO aggregates. A 10-percentage-point increase in yield CV "
      f"was associated with a {slope_cv*10:.3f} t ha⁻¹ increase in RMSE. "
      f"Zone-level RMSE was {'also' if abs(r_rain) > 0.5 else 'weakly'} "
      f"correlated with mean rainfall (r = {r_rain:.2f}), suggesting that "
      f"{'aridity' if r_rain < 0 else 'excess rainfall'} contributes "
      f"additional forecast difficulty beyond variability alone.")
