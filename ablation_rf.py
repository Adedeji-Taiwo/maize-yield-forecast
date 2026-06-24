import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Load panel
PANEL_PATH = "data/panel_model.csv"
if not os.path.exists(PANEL_PATH):
    raise FileNotFoundError(
        f"Panel not found at '{PANEL_PATH}'. Run build_panel.py first.")

panel = pd.read_csv(PANEL_PATH)
panel["state_name"] = panel["state_name"].astype(str).str.strip()

print(f"Panel loaded: {len(panel)} rows | "
      f"{panel['state_name'].nunique()} states | "
      f"{panel['year'].min()}–{panel['year'].max()}")

# 2. Verify required columns
REQUIRED = [
    "state_name", "year", "yield_t_ha",
    "NDVI_early", "NDVI_peak", "NDVI_late",
    "Rain_early", "Rain_main", "Rain_late",
    "Temp_mean", "Temp_peak", "lst_peak_c"
]

# Backward-compatibility shim: if old column name exists, rename
if "Rain_dry" in panel.columns and "Rain_late" not in panel.columns:
    panel = panel.rename(columns={"Rain_dry": "Rain_late"})
    print("  Renamed 'Rain_dry' → 'Rain_late' in loaded panel")

if "agrozone" not in panel.columns:
    print("  ⚠  'agrozone' column missing – Figure 6 will use generic label.")
    panel["agrozone"] = "Unknown"

missing_cols = [c for c in REQUIRED if c not in panel.columns]
if missing_cols:
    raise ValueError(f"Panel is missing required columns: {missing_cols}")

HAS_SOIL = all(c in panel.columns for c in [
               "SOC", "pH", "Clay", "Sand", "CEC"])
HAS_LAG = "yield_lag1" in panel.columns

if not HAS_SOIL:
    print("  ⚠  Soil columns not found — Blocks 4 and 5 will be skipped.")
if not HAS_LAG:
    print("  ⚠  yield_lag1 not found — Block 5 will be skipped.")

# 3. Static feature: time trend
MIN_YEAR = panel["year"].min()
panel["time_trend"] = panel["year"] - MIN_YEAR

# 4. Define predictor blocks
EO_BASE = ["time_trend", "NDVI_early", "NDVI_peak", "NDVI_late"]

BLOCKS_SPEC = {
    "Block 0\n(NDVI only)": EO_BASE[:],
    "Block 1\n(+CHIRPS)":   EO_BASE + ["Rain_early", "Rain_main", "Rain_late"],
    "Block 2\n(+ERA5)":     EO_BASE + ["Rain_early", "Rain_main", "Rain_late",
                                       "Temp_mean", "Temp_peak"],
    "Block 3\n(+LST)":      EO_BASE + ["Rain_early", "Rain_main", "Rain_late",
                                       "Temp_mean", "Temp_peak", "lst_peak_c"],
}

if HAS_SOIL:
    BLOCKS_SPEC["Block 4\n(+Soil)"] = (
        BLOCKS_SPEC["Block 3\n(+LST)"] + ["SOC", "pH", "Clay", "Sand", "CEC"]
    )
if HAS_SOIL and HAS_LAG:
    BLOCKS_SPEC["Block 5\n(+yield lag)"] = (
        BLOCKS_SPEC["Block 4\n(+Soil)"] + ["yield_lag1"]
    )
elif HAS_LAG and not HAS_SOIL:
    BLOCKS_SPEC["Block 4\n(+yield lag)"] = (
        BLOCKS_SPEC["Block 3\n(+LST)"] + ["yield_lag1"]
    )

TARGET = "yield_t_ha"
YEARS = sorted(panel["year"].unique())

# 5. Metric helpers


def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def med_ape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true != 0
    return np.median(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def detrended_r2_rmse(y_true, y_pred, years):
    """R² and RMSE after removing the linear time trend from both series."""
    years = np.asarray(years, float)
    # Fit trend on observations
    p_obs = np.polyfit(years, y_true, 1)
    trend_obs = np.polyval(p_obs,  years)
    # Use SAME trend coefficients to detrend predictions (avoids leakage)
    resid_obs = y_true - trend_obs
    resid_pred = y_pred - trend_obs
    r2_dt = r2_score(resid_obs, resid_pred)
    rmse_dt = np.sqrt(mean_squared_error(resid_obs, resid_pred))
    return r2_dt, rmse_dt


# 6. LST–ERA5 correlation diagnostic
print("\nComputing LST–ERA5 Temp_peak correlation")
lst_era5_rows = []
for yr in YEARS:
    yr_data = panel[panel["year"] == yr][["lst_peak_c", "Temp_peak"]].dropna()
    if len(yr_data) < 5:
        continue
    r, p = pearsonr(yr_data["lst_peak_c"], yr_data["Temp_peak"])
    lst_era5_rows.append({"year": yr, "pearson_r": round(r, 4),
                          "p_value": round(p, 5), "n": len(yr_data)})

lst_era5_df = pd.DataFrame(lst_era5_rows)
if not lst_era5_df.empty:
    # Pooled (cross-state, cross-year) correlation
    pool = panel[["lst_peak_c", "Temp_peak"]].dropna()
    r_pool, p_pool = pearsonr(pool["lst_peak_c"], pool["Temp_peak"])
    print(f"  Pooled LST–ERA5 Temp_peak Pearson r = {r_pool:.4f}  "
          f"(p = {p_pool:.2e}, n = {len(pool)})")
    print(f"  Annual r range: {lst_era5_df['pearson_r'].min():.3f} – "
          f"{lst_era5_df['pearson_r'].max():.3f}")
    lst_era5_df.to_csv("results/lst_era5_correlation.csv", index=False)
    print("  Saved → results/lst_era5_correlation.csv")
else:
    print("  ⚠  Not enough data for LST–ERA5 correlation")
    r_pool = np.nan

# 7. LOYO evaluation function


def run_ablation(rf_params, label):
    """
    Run LOYO ablation with given RF hyperparameters.


    """
    metrics = {}
    yearly_r2 = {}
    all_preds = []
    year_level = []

    for block_label, static_features in BLOCKS_SPEC.items():
        y_true_all, y_pred_all = [], []
        state_all, year_all, zone_all = [], [], []
        per_year_r2 = []
        per_year_data = []   # [(year, y_true_arr, y_pred_arr)]

        for test_year in YEARS:
            train = panel[panel["year"] != test_year].copy()
            test = panel[panel["year"] == test_year].copy()

            # Dynamic NDVI deviation (computed from training years only)
            ndvi_map = train.groupby("state_name")[
                "NDVI_peak"].mean().to_dict()
            global_ndvi = train["NDVI_peak"].mean()
            train["ndvi_deviation"] = (
                train["NDVI_peak"] -
                train["state_name"].map(ndvi_map).fillna(global_ndvi)
            )
            test["ndvi_deviation"] = (
                test["NDVI_peak"] -
                test["state_name"].map(ndvi_map).fillna(global_ndvi)
            )

            features = static_features + ["ndvi_deviation"]
            train = train.dropna(subset=features + [TARGET])
            test = test.dropna(subset=features + [TARGET])
            if len(test) == 0:
                continue

            rf = RandomForestRegressor(**rf_params)
            rf.fit(train[features].values, train[TARGET].values)
            y_pred = rf.predict(test[features].values)
            y_test = test[TARGET].values

            yr_r2 = r2_score(y_test, y_pred)
            per_year_r2.append(yr_r2)
            per_year_data.append((test_year, y_test, y_pred))

            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)
            state_all.extend(test["state_name"].tolist())
            year_all.extend(test["year"].tolist())
            zone_all.extend(test["agrozone"].tolist())

        y_true_arr = np.array(y_true_all)
        y_pred_arr = np.array(y_pred_all)
        year_arr = np.array(year_all)

        r2 = r2_score(y_true_arr, y_pred_arr)
        rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))
        mae = mean_absolute_error(y_true_arr, y_pred_arr)
        mape_ = mape(y_true_arr, y_pred_arr)
        medape = med_ape(y_true_arr, y_pred_arr)

        # detrended skill
        r2_dt, rmse_dt = detrended_r2_rmse(y_true_arr, y_pred_arr, year_arr)

        metrics[block_label] = (r2, rmse, mae, mape_, medape, r2_dt, rmse_dt)
        yearly_r2[block_label] = per_year_r2

        clean = block_label.replace("\n", " ")
        for s, y, yt, yp, z in zip(state_all, year_all,
                                   y_true_arr, y_pred_arr, zone_all):
            all_preds.append({
                "block": clean, "state_name": s, "year": y,
                "yield_obs": yt, "yield_pred": yp, "error": yt - yp,
                "agrozone": z
            })

        # Year-level aggregates for detrended figure
        for yr, yt, yp in per_year_data:
            year_level.append({
                "label": label, "block": clean, "year": yr,
                "rmse": np.sqrt(mean_squared_error(yt, yp)),
                "r2":   r2_score(yt, yp),
                "mean_obs":  yt.mean(),
                "mean_pred": yp.mean(),
                "n": len(yt),
            })

        print(f"[{label}] {clean:35s}  "
              f"R²={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}  "
              f"MAPE={mape_:.2f}%  "
              f"R²_dt={r2_dt:.4f}  RMSE_dt={rmse_dt:.4f}")

    return metrics, yearly_r2, all_preds, year_level


# 8. Run with tuned and default hyperparameters
print("\n── Tuned hyperparameters ──")
tuned_params = dict(n_estimators=300, max_depth=10, min_samples_leaf=5,
                    random_state=42, n_jobs=-1)
metrics_tuned, yearly_tuned, preds_tuned, yl_tuned = run_ablation(
    tuned_params, "tuned")

print("\n Default hyperparameters (sensitivity check)")
default_params = dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
                      random_state=42, n_jobs=1)
metrics_default, yearly_default, preds_default, yl_default = run_ablation(
    default_params, "default")

# 9. Hyperparameter sensitivity table
print("\n Hyperparameter sensitivity comparison")
blocks = list(BLOCKS_SPEC.keys())
comp_rows = []
for blk in blocks:
    r2_t, rmse_t, mae_t, mape_t, *_ = metrics_tuned[blk]
    r2_d, rmse_d, mae_d, mape_d, *_ = metrics_default[blk]
    comp_rows.append({
        "Block":         blk.replace("\n", " "),
        "R2_tuned":      round(r2_t,   4),
        "R2_default":    round(r2_d,   4),
        "ΔR2":           round(r2_d - r2_t, 4),
        "RMSE_tuned":    round(rmse_t, 4),
        "RMSE_default":  round(rmse_d, 4),
        "ΔRMSE":         round(rmse_d - rmse_t, 4),
        "MAPE_tuned":    round(mape_t, 2),
        "MAPE_default":  round(mape_d, 2),
    })
comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv("results/hyperparam_sensitivity.csv", index=False)
print("Saved → results/hyperparam_sensitivity.csv")
print(comp_df.to_string(index=False))

# Max absolute delta R² and RMSE
max_dr2 = comp_df["ΔR2"].abs().max()
max_drmse = comp_df["ΔRMSE"].abs().max()
print(f"\n  Max |ΔR²| across blocks:   {max_dr2:.4f}")
print(f"  Max |ΔRMSE| across blocks: {max_drmse:.4f} t ha⁻¹")
print(f"  → Substantive conclusions are {'UNCHANGED' if max_dr2 < 0.02 else 'AFFECTED'} "
      f"by hyperparameter choice")

# 10. Detrended skill analysis
print("\n──Detrended skill (EO anomaly signal) ──")
detrend_rows = []
for blk in BLOCKS_SPEC:
    clean = blk.replace("\n", " ")
    r2_full, rmse_full, _, _, _, r2_dt, rmse_dt = metrics_tuned[blk]
    detrend_rows.append({
        "Block":       clean,
        "R2_full":     round(r2_full, 4),
        "R2_detrend":  round(r2_dt,   4),
        "RMSE_full":   round(rmse_full, 4),
        "RMSE_detrend": round(rmse_dt,  4),
        "R2_drop":     round(r2_full - r2_dt, 4),
    })
dt_df = pd.DataFrame(detrend_rows)
dt_df.to_csv("results/detrended_skill.csv", index=False)
print("Saved → results/detrended_skill.csv")
print(dt_df.to_string(index=False))

# Plot detrended skill comparison
fig_dt, ax_dt = plt.subplots(figsize=(11, 5))
x = np.arange(len(dt_df))
w = 0.35
ax_dt.bar(x - w/2, dt_df["R2_full"],    w, label="R² (full)",
          color="#2166ac", edgecolor="black")
ax_dt.bar(x + w/2, dt_df["R2_detrend"], w, label="R² (detrended)",
          color="#92c5de", edgecolor="black")
ax_dt.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax_dt.set_xticks(x)
ax_dt.set_xticklabels([b.split("\n")[0] for b in BLOCKS_SPEC], fontsize=12)
ax_dt.set_ylabel("Pooled R²", fontsize=13)
ax_dt.set_xlabel("Predictor block", fontsize=13)
ax_dt.set_title("Forecast skill: full series vs. detrended residuals\n"
                "(detrended R² isolates EO anomaly signal beyond the time trend)",
                fontsize=12)
ax_dt.legend(fontsize=12)
fig_dt.tight_layout()
fig_dt.savefig("figures/fig_detrended_skill.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved → figures/fig_detrended_skill.png")

# 11. Per-year failure analysis
print("\n── Shock year / failure year analysis ──")

# Use Block 3 (EO-only) per-year R² from tuned run
block3_key = "Block 3\n(+LST)"
b3_yearly = yearly_tuned[block3_key]

# Mean-baseline R² for each held-out year
# R²_mean = 0 by definition (constant mean prediction)
# A "failure year" is any year where model R² < 0, i.e., worse than mean
shock_rows = []
for yr_idx, (yr, r2_yr) in enumerate(zip(YEARS, b3_yearly)):
    yr_data = panel[panel["year"] == yr]
    nat_mean = panel["yield_t_ha"].mean()  # grand mean (all years)
    yr_mean = yr_data["yield_t_ha"].mean()
    yr_rain = yr_data["Rain_main"].mean() if "Rain_main" in yr_data else np.nan
    all_rain = panel["Rain_main"].mean() if "Rain_main" in panel else np.nan
    rain_anom = yr_rain - all_rain if not np.isnan(yr_rain) else np.nan

    shock_rows.append({
        "year":          yr,
        "r2_block3":     round(r2_yr, 4),
        "beats_mean":    int(r2_yr >= 0),
        "nat_yield":     round(yr_mean, 3),
        "yield_anomaly": round(yr_mean - nat_mean, 3),
        "rain_main_mm":  round(yr_rain, 1) if not np.isnan(yr_rain) else np.nan,
        "rain_anomaly":  round(rain_anom, 1) if not np.isnan(rain_anom) else np.nan,
        "n_states":      len(yr_data),
    })

shock_df = pd.DataFrame(shock_rows).sort_values("r2_block3")
shock_df.to_csv("results/shock_year_analysis.csv", index=False)
print("Saved → results/shock_year_analysis.csv")

fail_years = shock_df[shock_df["beats_mean"] == 0]
good_years = shock_df[shock_df["beats_mean"] == 1]
print(f"\n  Failure years (Block 3 R² < 0, worse than constant mean):")
print(fail_years[["year", "r2_block3", "nat_yield",
                  "yield_anomaly", "rain_anomaly"]].to_string(index=False))
print(f"\n  Best years:")
print(good_years.tail(5)[["year", "r2_block3", "nat_yield",
                          "yield_anomaly", "rain_anomaly"]].to_string(index=False))

# Figure: annual RMSE with failure years highlighted
yl_df = pd.DataFrame(yl_tuned)
b3_yr = yl_df[(yl_df["label"] == "tuned") &
              (yl_df["block"] == "Block 3 (+LST)")]
b5_key = "Block 5 (+yield lag)" if HAS_SOIL and HAS_LAG else "Block 3 (+LST)"
b5_yr = yl_df[(yl_df["label"] == "tuned") &
              (yl_df["block"] == b5_key)]

fig_sh, ax_sh = plt.subplots(figsize=(12, 5))
if not b3_yr.empty:
    ax_sh.plot(b3_yr["year"], b3_yr["rmse"], "o-",
               color="#2166ac", label="Block 3 (EO-only)", linewidth=1.5)
if not b5_yr.empty:
    ax_sh.plot(b5_yr["year"], b5_yr["rmse"], "s--",
               color="#b2182b", label=b5_key, linewidth=1.5)

# Shade failure years
for _, row in fail_years.iterrows():
    ax_sh.axvspan(row["year"] - 0.5, row["year"] + 0.5,
                  color="orange", alpha=0.3)
ax_sh.axhline(y=b3_yr["rmse"].mean() if not b3_yr.empty else 0.5,
              color="#2166ac", linestyle=":", linewidth=1, alpha=0.6,
              label="Block 3 mean RMSE")

ax_sh.set_xlabel("Year", fontsize=13)
ax_sh.set_ylabel("Annual RMSE (t ha⁻¹)", fontsize=13)
ax_sh.set_title("Annual forecast RMSE under LOYO cross-validation\n"
                "(orange bands = years where Block 3 fails to beat constant-mean baseline)",
                fontsize=11)
ax_sh.legend(fontsize=11)
ax_sh.set_xticks(YEARS[::2])
fig_sh.tight_layout()
fig_sh.savefig("figures/fig_shock_years.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved → figures/fig_shock_years.png")

# 12. Quantile RF predictions
print("\n Quantile predictions for Block 3 and Block 5 ──")

QUANTILE_BLOCKS = ["Block 3\n(+LST)"]
if HAS_SOIL and HAS_LAG:
    QUANTILE_BLOCKS.append("Block 5\n(+yield lag)")

q_rows = []
for block_label in QUANTILE_BLOCKS:
    static_features = BLOCKS_SPEC[block_label]

    for test_year in YEARS:
        #  consistent: exclude only test year
        train = panel[panel["year"] != test_year].copy()
        test = panel[panel["year"] == test_year].copy()

        ndvi_map = train.groupby("state_name")["NDVI_peak"].mean().to_dict()
        global_ndvi = train["NDVI_peak"].mean()
        train["ndvi_deviation"] = (
            train["NDVI_peak"] -
            train["state_name"].map(ndvi_map).fillna(global_ndvi)
        )
        test["ndvi_deviation"] = (
            test["NDVI_peak"] -
            test["state_name"].map(ndvi_map).fillna(global_ndvi)
        )

        features = static_features + ["ndvi_deviation"]
        train = train.dropna(subset=features + [TARGET])
        test = test.dropna(subset=features + [TARGET])
        if len(test) == 0:
            continue

        rf = RandomForestRegressor(**tuned_params)
        rf.fit(train[features].values, train[TARGET].values)

        # Collect predictions from each tree
        tree_preds = np.array(
            [tree.predict(test[features].values) for tree in rf.estimators_]
        )  # shape: (n_trees, n_test)

        p10 = np.percentile(tree_preds, 10, axis=0)
        p50 = np.percentile(tree_preds, 50, axis=0)
        p90 = np.percentile(tree_preds, 90, axis=0)
        obs = test[TARGET].values

        for i, idx in enumerate(test.index):
            q_rows.append({
                "block":      block_label.replace("\n", " "),
                "state_name": test.loc[idx, "state_name"],
                "year":       test_year,
                "yield_obs":  round(obs[i], 4),
                "pred_p10":   round(p10[i], 4),
                "pred_p50":   round(p50[i], 4),
                "pred_p90":   round(p90[i], 4),
                "interval_width": round(p90[i] - p10[i], 4),
                "covered":    int(p10[i] <= obs[i] <= p90[i]),
            })

q_df = pd.DataFrame(q_rows)
q_df.to_csv("results/quantile_predictions.csv", index=False)
print("Saved → results/quantile_predictions.csv")

# Coverage and interval width summary
for blk_clean in q_df["block"].unique():
    sub = q_df[q_df["block"] == blk_clean]
    coverage = sub["covered"].mean() * 100
    width = sub["interval_width"].mean()
    print(f"  {blk_clean}: 80% interval coverage = {coverage:.1f}%  "
          f"|  mean interval width = {width:.3f} t ha⁻¹")

# 13. Save per-run metrics


def save_metrics(metrics_dict, yearly_dict, preds, label):
    rows = []
    for blk in BLOCKS_SPEC:
        clean = blk.replace("\n", " ")
        r2, rmse, mae, mape_, medape, r2_dt, rmse_dt = metrics_dict[blk]
        rows.append({
            "Block":          clean,
            "R2_pooled":      round(r2,     4),
            "R2_detrended":   round(r2_dt,  4),
            "RMSE_t_ha":      round(rmse,   4),
            "RMSE_detrended": round(rmse_dt, 4),
            "MAE_t_ha":       round(mae,    4),
            "MAPE_pct":       round(mape_,  2),
            "MedAPE_pct":     round(medape, 2),
            "R2_yr_mean":     round(np.mean(yearly_dict[blk]), 4),
            "R2_yr_std":      round(np.std(yearly_dict[blk]),  4),
            "n_years":        len(yearly_dict[blk]),
        })
    pd.DataFrame(rows).to_csv(
        f"results/ablation_metrics_{label}.csv", index=False)
    print(f"Saved → results/ablation_metrics_{label}.csv")

    yr_rows = []
    for blk in BLOCKS_SPEC:
        clean = blk.replace("\n", " ")
        for i, yr in enumerate(YEARS):
            if i < len(yearly_dict[blk]):
                yr_rows.append({"Block": clean, "Year": yr,
                                "R2": round(yearly_dict[blk][i], 4)})
    pd.DataFrame(yr_rows).to_csv(
        f"results/ablation_yearly_r2_{label}.csv", index=False)
    print(f"Saved → results/ablation_yearly_r2_{label}.csv")

    pd.DataFrame(preds).to_csv(
        f"results/ablation_predictions_{label}.csv", index=False)
    print(f"Saved → results/ablation_predictions_{label}.csv")


save_metrics(metrics_tuned,   yearly_tuned,   preds_tuned,   "tuned")
save_metrics(metrics_default, yearly_default, preds_default, "default")

# 14. Figures
preds_df = pd.read_csv("results/ablation_predictions_tuned.csv")
if "agrozone" not in preds_df.columns:
    preds_df = preds_df.merge(
        panel[["state_name", "year", "agrozone"]].drop_duplicates(),
        on=["state_name", "year"], how="left")
    preds_df["agrozone"] = preds_df["agrozone"].fillna("Unknown")

# Figure 5: Error-drop ablation
fig5, ax1 = plt.subplots(figsize=(12, 6))
blocks_short = [b.replace("\n", " ") for b in BLOCKS_SPEC.keys()]
rmse_vals = [metrics_tuned[b][1] for b in BLOCKS_SPEC]
mape_vals = [metrics_tuned[b][3] for b in BLOCKS_SPEC]
x = np.arange(len(blocks_short))
width = 0.35

bars1 = ax1.bar(x - width/2, rmse_vals, width,
                color="#2166ac", edgecolor="black", label="RMSE (t ha⁻¹)")
ax1.set_ylabel("RMSE (t ha⁻¹)", fontsize=14, color="#2166ac")
ax1.tick_params(axis="y", labelcolor="#2166ac", labelsize=14)
ax1.set_ylim(0, max(rmse_vals) * 1.2)

ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, mape_vals, width,
                color="#b2182b", edgecolor="black", label="MAPE (%)")
ax2.set_ylabel("MAPE (%)", fontsize=14, color="#b2182b")
ax2.tick_params(axis="y", labelcolor="#b2182b", labelsize=14)
ax2.set_ylim(0, max(mape_vals) * 1.2)

for bar in bars1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., h + 0.005,
             f"{h:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
for bar in bars2:
    h = bar.get_height()
    import decimal
    h2 = round(h, 2)
    h_label = float(
        decimal.Decimal(str(h2)).quantize(
            decimal.Decimal("0.1"),
            rounding=decimal.ROUND_HALF_UP
        )
    )
    ax2.text(bar.get_x() + bar.get_width()/2., h + 0.3,
             f"{h_label:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels([b.split("\n")[0]
                    for b in BLOCKS_SPEC.keys()], fontsize=13)
ax1.set_xlabel("Predictor block", fontsize=14)
fig5.legend([bars1, bars2], ["RMSE (t ha⁻¹)", "MAPE (%)"],
            loc="upper right", fontsize=12)
fig5.tight_layout()
fig5.savefig("figures/fig5_ablation_errors.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved → figures/fig5_ablation_errors.png")

# Figure 6: Observed vs. predicted, coloured by zone (NO per-zone lines)
block5_preds = preds_df[preds_df["block"].str.contains("Block 5")]
if block5_preds.empty:
    block5_preds = preds_df[preds_df["block"].str.contains("Block 3")]
    print("  Using Block 3 for scatter (Block 5 not found)")

zone_order = ["Derived Savanna", "Guinea Savanna", "Sudan Savanna",
              "Sahel Savanna", "Humid Forest", "Mangrove/Freshwater Swamp"]
actual_zones = block5_preds["agrozone"].unique()
zone_order = [z for z in zone_order if z in actual_zones] + \
    [z for z in actual_zones if z not in zone_order]
colors = plt.cm.tab10(np.linspace(0, 1, len(zone_order)))
zone_colors = dict(zip(zone_order, colors))

fig6, ax = plt.subplots(figsize=(8, 8))
for zone in zone_order:
    sub = block5_preds[block5_preds["agrozone"] == zone]
    if len(sub) > 0:
        ax.scatter(sub["yield_obs"], sub["yield_pred"],
                   c=[zone_colors[zone]], label=zone, alpha=0.6,
                   edgecolors="k", linewidth=0.3, s=40)

max_val = max(block5_preds[["yield_obs", "yield_pred"]].max()) * 1.05
ax.plot([0, max_val], [0, max_val], "k--", linewidth=1.2, label="1:1 line")

y_true_s = block5_preds["yield_obs"]
y_pred_s = block5_preds["yield_pred"]
r2_b5 = r2_score(y_true_s, y_pred_s)
rmse_b5 = np.sqrt(mean_squared_error(y_true_s, y_pred_s))

ax.text(0.05, 0.95,
        f"Pooled R² = {r2_b5:.2f}\nRMSE = {rmse_b5:.3f} t ha⁻¹",
        transform=ax.transAxes, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8), fontsize=12)

ax.set_xlabel("Observed yield (t ha⁻¹)", fontsize=14)
ax.set_ylabel("Predicted yield (t ha⁻¹)", fontsize=14)
ax.tick_params(axis="both", labelsize=14)
ax.legend(loc="lower right", fontsize=11)
ax.set_xlim(0, max_val)
ax.set_ylim(0, max_val)
ax.set_aspect("equal")
fig6.tight_layout()
fig6.savefig("figures/fig6_obs_vs_pred_zone.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved → figures/fig6_obs_vs_pred_zone.png")
