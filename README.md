# PET-Modified Geopolymer Concrete — CS Predictor & XAI Lab

Interactive scientific companion app for predicting the compressive strength (**CS**, in MPa) of **Recycled PET-Modified Alkaline-Activated GGBS Geopolymer Concrete** using the exact experimental dataset (`Testing Data for ML.xlsx`, sheet `"Data for soft computing"`) and locked research notebook results.

## Scientific Highlights
- **Dataset:** `n = 192` samples across `48` full-factorial mixes (`Mix_ID` 1–48), 4 curing ages (`7, 28, 56, 90` days), zero missing values, zero duplicates.
- **Physical Coupling:** Fixed `GGBS = 450 kg/m³`, `CA = 980 kg/m³`, `SH = 38.5 kg/m³`, and hard substitution constraint **`PET + FA = 450 kg/m³`** (`r = -1.00`).
- **Leakage-Free Validation:** `GroupShuffleSplit(test_size=0.20, random_state=42)` grouped by `Mix_ID` (38 Train mixes / 152 rows; 10 Holdout Test mixes / 40 rows; zero overlap) + inner 5-fold `GroupKFold`.
- **Headline Model — `GWO-CatBoost`:** Holdout Test **`R² = 0.9982`**, **`RMSE = 0.4206 MPa`**, **`MAE = 0.3620 MPa`**, **`MAPE = 0.7556%`**, **`a20 = 100.0%`**.
- **Co-Champion Ensemble — `Optuna-Stacking`:** Best 5-Fold Mix-Grouped CV **`R² = 0.9898`**, **`RMSE = 1.0208 MPa`**, **`MAE = 0.6907 MPa`**.
- **Zero-Pickle Serialization:** Uses native cross-platform formats only (`gwo_catboost.cbm`, `optuna_xgb.json`, `optuna_lgbm.txt`, JSON, CSV, and strictly numeric NPZ loaded with `allow_pickle=False`).

## Repository Layout
```text
.
├── Testing Data for ML.xlsx          # Original experimental dataset
├── build_artifacts.py                # One-time offline artifact generator
├── app.py                            # Main Streamlit application
├── src/
│   ├── theme.py                      # Pure-black OLED Dark & Crisp Light themes
│   ├── data_loader.py                # Cached native model & artifact loaders
│   ├── inference.py                  # Live inference, conformal PI, TreeSHAP, batch CSV
│   └── charts.py                     # Interactive Plotly figures (Dark/Light aware)
├── artifacts/                        # Precomputed locked tables, models, & XAI grids
├── .streamlit/config.toml            # Clean Streamlit defaults
└── requirements.txt                  # Lean cloud-safe dependencies
```

## Local Setup & Execution
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe build_artifacts.py
.venv\Scripts\streamlit.exe run app.py
```

## Streamlit Community Cloud Deployment
1. Push the repository (including `artifacts/`) to GitHub.
2. In Streamlit Community Cloud, select `app.py` as the main file path.
3. Because all models and XAI grids are precomputed natively in `artifacts/`, cold starts complete cleanly in under 2 seconds with zero pickle/joblib security risks.
