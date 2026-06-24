import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import shap
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Load panel
PANEL_PATH = "data/panel_model.csv"
if not os.path.exists(PANEL_PATH):
    raise FileNotFoundError(
        f"Panel not found at '{PANEL_PATH}'. Run build_panel.py first.")

panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()

# Backward-compat: rename Rain_dry → Rain_late if needed
if "Rain_dry" in panel.columns and "Rain_late" not in panel.columns:
    panel = panel.rename(columns={"Rain_dry": "Rain_late"})
    print("  [shim] Renamed 'Rain_dry' → 'Rain_late'")

MIN_YEAR = panel["year"].min()
panel["time_trend"] = panel["year"] - MIN_YEAR
TARGET = "yield_t_ha"
YEARS = sorted(panel["year"].unique())

print(f"Panel: {len(panel)} rows | {panel['state_name'].nunique()} states | "
      f"{panel['year'].min()}–{panel['year'].max()}")

# 2. Feature sets
EO_BASE = ["time_trend", "NDVI_early", "NDVI_peak", "NDVI_late"]

FEATURES_B3 = (
    EO_BASE
    + ["Rain_early", "Rain_main", "Rain_late"]
    + ["Temp_mean", "Temp_peak", "lst_peak_c"]
    # ndvi_deviation added dynamically per fold
)

HAS_SOIL = all(c in panel.columns for c in [
               "SOC", "pH", "Clay", "Sand", "CEC"])
HAS_LAG = "yield_lag1" in panel.columns

if not HAS_SOIL:
    raise RuntimeError("Soil columns not found — run build_panel.py first.")
if not HAS_LAG:
    raise RuntimeError("yield_lag1 not found — run build_panel.py first.")

FEATURES_B5 = (
    FEATURES_B3
    + ["SOC", "pH", "Clay", "Sand", "CEC"]
    + ["yield_lag1"]
    # ndvi_deviation added dynamically per fold
)

# RF hyperparameters — match ablation_rf.py exactly
RF_KWARGS = dict(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)

# 3. Display name map
DISPLAY_NAMES = {
    "time_trend":     "Time trend",
    "NDVI_early":     "NDVI early (Apr–May)",
    "NDVI_peak":      "NDVI peak (Jun–Aug)",
    "NDVI_late":      "NDVI late (Sep–Oct)",
    "ndvi_deviation": "NDVI deviation",
    "Rain_early":     "Rainfall early (Apr–May)",
    "Rain_main":      "Rainfall main (Jun–Aug)",
    "Rain_late":      "Rainfall late (Sep–Oct)",
    "Temp_mean":      "Air temp mean (Apr–Oct)",
    "Temp_peak":      "Air temp peak (Jun–Aug)",
    "lst_peak_c":     "LST peak (Jun–Aug)",
    "SOC":            "Soil organic carbon",
    "pH":             "Soil pH",
    "Clay":           "Clay content",
    "Sand":           "Sand content",
    "CEC":            "Cation exchange capacity",
    "yield_lag1":     "Yield lag-1 (prior year)",
}


def display(feat):
    return DISPLAY_NAMES.get(feat, feat)

# 4. LOYO SHAP computation


def compute_loyo_shap(static_features, block_label):
    """
    Runs LOYO cross-validation, collects SHAP values on the held-out
    test observations, and returns a DataFrame of per-observation SHAP values.
    ndvi_deviation is computed from training years only per fold.
    """
    all_shap = []
    all_meta = []
    features = static_features + ["ndvi_deviation"]

    print(f"\n── Computing SHAP: {block_label} ──")
    for fold_i, test_year in enumerate(YEARS):
        # exclude only test year
        train = panel[panel["year"] != test_year].copy()
        test = panel[panel["year"] == test_year].copy()

        # NDVI deviation — fitted on training years only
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

        train = train.dropna(subset=features + [TARGET])
        test = test.dropna(subset=features + [TARGET])
        if len(test) == 0:
            continue

        # Train RF
        rf = RandomForestRegressor(**RF_KWARGS)
        rf.fit(train[features].values, train[TARGET].values)

        # SHAP TreeExplainer on test observations
        explainer = shap.TreeExplainer(rf)
        shap_matrix = explainer.shap_values(test[features].values)
        # shap_matrix shape: (n_test, n_features)

        # Store actual feature VALUES (includes runtime-computed columns
        # time_trend and ndvi_deviation that are not in panel_model.csv).
        feat_vals_df = test[features].reset_index(drop=True)
        feat_vals_df.columns = [f"featval_{f}" for f in features]

        # SHAP values — prefixed to avoid column name collision
        shap_df = pd.DataFrame(
            shap_matrix,
            columns=[f"shap_{f}" for f in features]
        )

        meta_df = test[["state_name", "year", TARGET]].reset_index(drop=True)
        meta_df["yield_pred"] = rf.predict(test[features].values)

        # One combined row: meta | feature_values | shap_values
        fold_df = pd.concat([meta_df, feat_vals_df, shap_df], axis=1)
        all_shap.append(fold_df)
        all_meta.append(meta_df)  # kept for mean|SHAP| calculation below

        if (fold_i + 1) % 5 == 0 or (fold_i + 1) == len(YEARS):
            print(
                f"  Fold {fold_i+1}/{len(YEARS)} done (test year={test_year})")

    # all_shap entries are already complete (meta + featval + shap columns)
    result = pd.concat(all_shap, ignore_index=True)
    # For mean|SHAP| computation downstream, also return meta separately
    meta_full = pd.concat(all_meta, ignore_index=True)
    return result, meta_full


# 5. Run for Block 3 and Block 5
shap3_df, meta3_df = compute_loyo_shap(FEATURES_B3, "Block 3 (EO-only)")
shap5_df, meta5_df = compute_loyo_shap(
    FEATURES_B5, "Block 5 (EO + Soil + yield_lag1)")

# 6. Save SHAP value CSVs
shap3_df.to_csv("results/shap_values_block3.csv", index=False)
shap5_df.to_csv("results/shap_values_block5.csv", index=False)
print("\nSaved → results/shap_values_block3.csv")
print("Saved → results/shap_values_block5.csv")

# 7. Compute mean |SHAP| importance tables
META_COLS = ["state_name", "year", TARGET, "yield_pred"]

# SHAP value columns are prefixed "shap_"; feature value columns "featval_"
feat3_shap_cols = [c for c in shap3_df.columns if c.startswith("shap_")]
feat5_shap_cols = [c for c in shap5_df.columns if c.startswith("shap_")]


def strip_prefix(col): return col[len("shap_"):]


mean_abs3 = (shap3_df[feat3_shap_cols].abs()
             .mean()
             .rename("mean_abs_shap")
             .reset_index()
             .rename(columns={"index": "feature"}))
mean_abs3["feature"] = mean_abs3["feature"].apply(strip_prefix)
mean_abs3["rank"] = mean_abs3["mean_abs_shap"].rank(
    ascending=False).astype(int)
mean_abs3 = mean_abs3.sort_values("rank")
mean_abs3["display_name"] = mean_abs3["feature"].map(display)

mean_abs5 = (shap5_df[feat5_shap_cols].abs()
             .mean()
             .rename("mean_abs_shap")
             .reset_index()
             .rename(columns={"index": "feature"}))
mean_abs5["feature"] = mean_abs5["feature"].apply(strip_prefix)
mean_abs5["rank"] = mean_abs5["mean_abs_shap"].rank(
    ascending=False).astype(int)
mean_abs5 = mean_abs5.sort_values("rank")
mean_abs5["display_name"] = mean_abs5["feature"].map(display)

mean_abs3.to_csv("results/shap_importance_block3.csv", index=False)
mean_abs5.to_csv("results/shap_importance_block5.csv", index=False)
print("Saved → results/shap_importance_block3.csv")
print("Saved → results/shap_importance_block5.csv")

print("\n── Top 5 Block 3 ──")
print(mean_abs3.head(5)[
      ["display_name", "mean_abs_shap"]].to_string(index=False))
print("\n── Top 5 Block 5 ──")
print(mean_abs5.head(5)[
      ["display_name", "mean_abs_shap"]].to_string(index=False))

# 8. Build combined two-panel figure
COLOR3 = "#d7191c"
COLOR5 = "#3182bd"
N_TOP = 11    # features to show in each panel

# Block 3: all 11 features, sorted ascending for horizontal bar
vals3 = mean_abs3["mean_abs_shap"].values
names3 = mean_abs3["display_name"].values
order3 = np.argsort(vals3)           # ascending: smallest at bottom
y3 = names3[order3]
x3 = vals3[order3]

# Block 5: top N_TOP features, sorted ascending
vals5 = mean_abs5["mean_abs_shap"].values
names5 = mean_abs5["display_name"].values
order5 = np.argsort(vals5)
y5 = names5[order5][-N_TOP:]
x5 = vals5[order5][-N_TOP:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 11))

# Panel (a): Block 3
bars3 = ax1.barh(
    y3, x3,
    color=COLOR3, edgecolor="black", linewidth=0.6, height=0.7
)
ax1.set_xlabel("Mean |SHAP|", fontsize=24, fontweight="bold")
ax1.set_title(
    "(a)  Block 3 — EO-only model",
    fontsize=22, fontweight="bold", loc="left", pad=15
)
ax1.tick_params(axis="both", labelsize=22)
ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
ax1.grid(axis="x", linestyle="--", alpha=0.4)
ax1.set_xlim(0, x3.max() * 1.18)

# Value labels on bars
for val, bar in zip(x3, bars3):
    ax1.text(
        val + x3.max() * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center", fontsize=22, fontweight="bold", color=COLOR3
    )

# Panel (b): Block 5
bars5 = ax2.barh(
    y5, x5,
    color=COLOR5, edgecolor="black", linewidth=0.6, height=0.7
)
ax2.set_xlabel("Mean |SHAP|", fontsize=24, fontweight="bold")
ax2.set_title(
    "(b)  Block 5 — EO + Soil + Yield lag-1",
    fontsize=22, fontweight="bold", loc="left", pad=15
)
ax2.tick_params(axis="both", labelsize=22)
ax2.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
ax2.grid(axis="x", linestyle="--", alpha=0.4)
ax2.set_xlim(0, x5.max() * 1.18)

# Value labels on bars
for val, bar in zip(x5, bars5):
    ax2.text(
        val + x5.max() * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center", fontsize=22, fontweight="bold", color=COLOR5
    )

fig.tight_layout(pad=3.0, w_pad=5.0)
fig.savefig(
    "figures/fig7_shap_summary_combined.png",
    dpi=300, bbox_inches="tight", facecolor="white"
)
plt.close()
print("\nSaved → figures/fig7_shap_summary_combined.png")

# 9. Save dependence data for Figure 8


top3_b3 = mean_abs3.head(3)["feature"].tolist()
print(f"\n── Top 3 Block 3 predictors (for Fig 8 dependence plots) ──")
for i, f in enumerate(top3_b3, 1):
    print(f"  {i}. {display(f)}  (mean |SHAP| = "
          f"{mean_abs3.loc[mean_abs3['feature'] == f, 'mean_abs_shap'].values[0]:.4f})")

# Build dependence CSV: meta + feature values + shap values for top-3
dep_df = shap3_df[META_COLS].copy()
for f in top3_b3:
    fv_col = f"featval_{f}"
    shap_col = f"shap_{f}"
    if fv_col in shap3_df.columns:
        dep_df[f"val_{f}"] = shap3_df[fv_col].values
    else:
        print(f"  ⚠  featval column missing for '{f}' — skipping")
    if shap_col in shap3_df.columns:
        dep_df[f"shap_{f}"] = shap3_df[shap_col].values
    else:
        print(f"  ⚠  shap column missing for '{f}' — skipping")

# Also attach agrozone for zone-coloured dependence scatter
dep_df = dep_df.merge(
    panel[["state_name", "year", "agrozone"]].drop_duplicates(),
    on=["state_name", "year"], how="left"
)

dep_df.to_csv("results/shap_dependence_block3_top3.csv", index=False)
print("Saved → results/shap_dependence_block3_top3.csv")

# 10. Summary print
n_feats3 = len([c for c in shap3_df.columns if c.startswith("shap_")])
n_feats5 = len([c for c in shap5_df.columns if c.startswith("shap_")])
print("\n" + "="*60)
print("shap_analysis.py complete")
print("="*60)
print(f"  Block 3: {len(shap3_df)} observations, {n_feats3} features")
print(f"  Block 5: {len(shap5_df)} observations, {n_feats5} features")
print(f"  Figure:  figures/fig7_shap_summary_combined.png")
print(f"  CSVs:    results/shap_values_block3.csv")
print(f"           results/shap_values_block5.csv")
print(f"           results/shap_importance_block3.csv")
print(f"           results/shap_importance_block5.csv")
print(f"           results/shap_dependence_block3_top3.csv")
print(f"  fig8:    run fig8_shap_dependence.py (reads shap_dependence_block3_top3.csv)")
