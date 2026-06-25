# Maize Yield Forecasting Pipeline for Nigeria  
### Earth Observation + Machine Learning · Fully Reproducible

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20591261.svg)](https://doi.org/10.5281/zenodo.20591261)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)

This repository contains the complete, end-to-end computational pipeline described in the paper:

> **Operational Value of Earth Observation and Reanalysis Predictors for Subnational Maize Yield Forecasting in Nigeria**  
> *Taiwo Adedeji Michael, Adeyeye Daniel Oludayo, Oladeji Qudus Olamide, and Olaniyi Bolaji Samuel*  
> Preprint available at [https://doi.org/10.5281/zenodo.20591261](https://doi.org/10.5281/zenodo.20591261)

---

## What this repo does

This pipeline builds a **19-year state-level panel** (2004–2022) for Nigeria by merging:

- **HarvestStat Africa** – subnational maize yield statistics  
- **MODIS NDVI (MOD13A3)** – cropland-masked phenology  
- **CHIRPS** – dekadal rainfall  
- **ERA5-Land** – growing-season air temperature  
- **MODIS LST (MOD11A2)** – daytime land surface temperature  
- **SoilGrids 2.0** – static soil properties  

A **Random Forest** model is evaluated under strict **Leave-One-Year-Out (LOYO)** cross-validation with a **predictor-block ablation** design. The ablation quantifies the marginal predictive value of each data stream, with a particular focus on whether MODIS LST adds any operational skill beyond ERA5-Land air temperature.

**Key findings:**
- MODIS LST added **negligible** forecast skill (ΔRMSE = 0.001 t ha⁻¹), explained by high collinearity with ERA5-Land (r = 0.89).
- A simple persistence baseline (prior-year yield) **outperformed** the full EO-only model.
- The best EO-only model (NDVI + CHIRPS + ERA5) achieved RMSE = 0.475 t ha⁻¹, MAPE = 29.4%.
- Adding soil properties and a lagged yield term reduced RMSE to 0.407 t ha⁻¹, MAPE = 22.6%.
- Forecast skill varied sharply across agro-ecological zones and was structurally bounded by yield variability.

---

## Repository structure

```bash
.
├── data/                     # input CSVs (yield, NDVI, rainfall, temperature, LST, soil)
├── results/                  # all generated tables and CSVs
├── figures/                  # publication-ready figures (PNG, 300 dpi)
├── GEE_extractors/           # Google Earth Engine JavaScript scripts
│   ├── extract_ndvi_dynamic_phenology.js
│   ├── extract_chirps_monthly.js
│   └── ...
├── build_panel.py            # merges all data sources into panel_model.csv
├── ablation_rf.py            # main LOYO RF ablation + detrended skill + quantile intervals
├── shap_analysis.py          # LOYO SHAP values for Blocks 3 & 5
├── shap_dependence.py        # three-panel SHAP dependence plots
├── error_mapping.py          # spatial prediction error by state and zone
├── zone_error_regression.py  # zone-level RMSE vs. yield CV regression
├── mean_yield.py
├── requirements.txt
└── README.md
```

## Installation & Requirements

1. Clone the repository:

```bash
git clone https://github.com/Adedeji-Taiwo/maize-yield-forecast.git
cd maize-yield-forecast
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate          # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

3. Add input data:

Place the required input CSV files (HarvestStat, NDVI, rainfall, temperature, LST, soil) in the `data/` directory.

---

## How to reproduce the results

Run the scripts in the following order:

| Step | Script                     | Description                                                                 |
|------|---------------------------|-----------------------------------------------------------------------------|
| 1    | build_panel.py            | Merges all data sources into the modelling panel (data/panel_model.csv)    |
| 2    | ablation_rf.py            | Runs predictor-block ablation under LOYO cross-validation                  |
| 3    | shap_analysis.py          | Computes SHAP values for Blocks 3 & 5                                      |
| 4    | shap_dependence.py        | Generates SHAP dependence plots                                            |
| 5    | error_mapping.py          | Produces spatial prediction error maps                                     |
| 6    | zone_error_regression.py  | Performs zone-level RMSE vs yield CV regression                            |

---

## Key outputs

All generated tables and figures are saved in the `results/` and `figures/` directories.

---

## Citation

```bibtex
@article{michael2025maize,
  title   = {Operational Value of Earth Observation and Reanalysis Predictors for Subnational Maize Yield Forecasting in Nigeria},
  author  = {Michael, Taiwo Adedeji and Oludayo, Adeyeye Daniel and Olamide, Oladeji Qudus and Samuel, Olaniyi Bolaji},
  year    = {2026},
  doi     = {10.5281/zenodo.20591261},
  note    = {Preprint available at https://doi.org/10.5281/zenodo.20591261}
}
```

---

## Contact

For questions or collaboration, please open an issue or contact:  
**michael.taiwoadedeji@um6p.ma**

---

## License

This project is licensed under the **MIT License**.
