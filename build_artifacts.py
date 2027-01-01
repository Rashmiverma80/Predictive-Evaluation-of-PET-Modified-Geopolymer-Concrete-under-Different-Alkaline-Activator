"""One-time offline artifact builder for the PET-Modified Geopolymer Concrete app.

STRICT SCIENTIFIC INTEGRITY:
- Does NOT run Optuna or GWO hyperparameter search.
- Uses exact locked hyperparameters and exact locked Tables 1-7 from the notebook.
- Saves ZERO pickle/joblib files; uses native CatBoost (.cbm), XGBoost (.json),
  LightGBM (.txt), JSON, CSV, and strictly numeric NPZ (allow_pickle=False).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import gaussian_kde
from sklearn.ensemble import (
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_XLSX = ROOT / "Testing Data for ML.xlsx"
SHEET_NAME = "Data for soft computing"
ART_DIR = ROOT / "artifacts"

RANDOM_STATE = 42
FEATURES = ["PET", "SS", "SP", "Curing Days"]
TARGET = "CS"
GROUP_COL = "Mix_ID"
MIX_COLS = ["GGBS", "PET", "FA", "CA", "SH", "SS", "SP"]
KEEP_COLS = ["Sample No.", "GGBS", "PET", "FA", "CA", "SH", "SS", "SP", "Curing Days", "CS"]

# Exact locked hyperparameters from notebook Table 3
GWO_PARAMS = {
    "iterations": 768,
    "learning_rate": 0.15,
    "depth": 3,
    "l2_leaf_reg": 3.1137904371221374,
    "random_seed": RANDOM_STATE,
}

OPTUNA_PARAMS = {
    "CatB": {
        "iterations": 782,
        "learning_rate": 0.14917381512277547,
        "depth": 3,
        "l2_leaf_reg": 3.00503997430486,
    },
    "XGB": {
        "n_estimators": 422,
        "learning_rate": 0.14818164123078656,
        "max_depth": 4,
        "subsample": 0.8419430511002801,
        "colsample_bytree": 0.71019629673191,
        "reg_alpha": 0.0097732893200936,
        "reg_lambda": 0.024519960118718424,
    },
    "LGBM": {
        "n_estimators": 561,
        "learning_rate": 0.12597662833050358,
        "max_depth": 2,
        "num_leaves": 23,
        "min_child_samples": 5,
        "reg_alpha": 0.001662913117212586,
        "reg_lambda": 0.06348741694202205,
    },
    "RF": {
        "n_estimators": 515,
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    },
}

LOCKED_TABLES = {
    "metadata": {
        "n_samples": 192,
        "n_mixes": 48,
        "n_train": 152,
        "n_train_mixes": 38,
        "n_test": 40,
        "n_test_mixes": 10,
        "features": FEATURES,
        "target": TARGET,
        "fixed_baseline": {"GGBS": 450.0, "CA": 980.0, "SH": 38.5},
        "coupling_rule": "PET + FA = 450 kg/m³",
        "headline_model": "GWO-CatBoost",
        "co_champion_model": "Optuna-Stacking",
        "random_state": RANDOM_STATE,
    },
    "table1_descriptive": [
        {"Feature": "GGBS", "Count": 192, "Mean": 450.0000, "SD": 0.0000, "Min": 450.00, "Q1": 450.0000, "Median": 450.000, "Q3": 450.0000, "Max": 450.00, "Skewness": 0.0000},
        {"Feature": "PET", "Count": 192, "Mean": 67.5000, "SD": 50.4431, "Min": 0.00, "Q1": 33.7500, "Median": 67.500, "Q3": 101.2500, "Max": 135.00, "Skewness": 0.0000},
        {"Feature": "FA", "Count": 192, "Mean": 382.5000, "SD": 50.4431, "Min": 315.00, "Q1": 348.7500, "Median": 382.500, "Q3": 416.2500, "Max": 450.00, "Skewness": 0.0000},
        {"Feature": "CA", "Count": 192, "Mean": 980.0000, "SD": 0.0000, "Min": 980.00, "Q1": 980.0000, "Median": 980.000, "Q3": 980.0000, "Max": 980.00, "Skewness": 0.0000},
        {"Feature": "SH", "Count": 192, "Mean": 38.5000, "SD": 0.0000, "Min": 38.50, "Q1": 38.5000, "Median": 38.500, "Q3": 38.5000, "Max": 38.50, "Skewness": 0.0000},
        {"Feature": "SS", "Count": 192, "Mean": 86.6250, "SD": 21.5784, "Min": 57.75, "Q1": 72.1875, "Median": 86.625, "Q3": 101.0625, "Max": 115.50, "Skewness": 0.0000},
        {"Feature": "SP", "Count": 192, "Mean": 5.6250, "SD": 0.9210, "Min": 4.50, "Q1": 4.5000, "Median": 5.625, "Q3": 6.7500, "Max": 6.75, "Skewness": 0.0000},
        {"Feature": "Curing Days", "Count": 192, "Mean": 45.2500, "SD": 31.2212, "Min": 7.00, "Q1": 22.7500, "Median": 42.000, "Q3": 64.5000, "Max": 90.00, "Skewness": 0.2484},
        {"Feature": "CS", "Count": 192, "Mean": 52.3985, "SD": 10.1142, "Min": 29.31, "Q1": 45.1375, "Median": 54.330, "Q3": 60.3525, "Max": 71.56, "Skewness": -0.4557},
    ],
    "table2_models": [
        {"Model": "Optuna-Stacking", "Type": "Hybrid", "Train_R2": 0.9928, "Train_RMSE": 0.8591, "Train_MAE": 0.6086, "CV_R2": 0.9898, "CV_RMSE": 1.0208, "CV_MAE": 0.6907, "Test_R2": 0.9946, "Test_RMSE": 0.7308, "Test_MAE": 0.6292, "Test_MAPE (%)": 1.2914, "Test_a20 (%)": 100.0, "Time (s)": 153.65},
        {"Model": "GWO-CatBoost", "Type": "Hybrid", "Train_R2": 0.9997, "Train_RMSE": 0.1871, "Train_MAE": 0.1451, "CV_R2": 0.9875, "CV_RMSE": 1.1327, "CV_MAE": 0.6967, "Test_R2": 0.9982, "Test_RMSE": 0.4206, "Test_MAE": 0.3620, "Test_MAPE (%)": 0.7556, "Test_a20 (%)": 100.0, "Time (s)": 84.14},
        {"Model": "GBR", "Type": "Baseline", "Train_R2": 0.9984, "Train_RMSE": 0.4030, "Train_MAE": 0.3132, "CV_R2": 0.9815, "CV_RMSE": 1.3769, "CV_MAE": 0.9309, "Test_R2": 0.9953, "Test_RMSE": 0.6829, "Test_MAE": 0.5523, "Test_MAPE (%)": 1.1004, "Test_a20 (%)": 100.0, "Time (s)": 0.40},
        {"Model": "XGB", "Type": "Baseline", "Train_R2": 0.9998, "Train_RMSE": 0.1370, "Train_MAE": 0.1106, "CV_R2": 0.9770, "CV_RMSE": 1.5355, "CV_MAE": 0.8525, "Test_R2": 0.9979, "Test_RMSE": 0.4607, "Test_MAE": 0.3606, "Test_MAPE (%)": 0.6886, "Test_a20 (%)": 100.0, "Time (s)": 0.49},
        {"Model": "LGBM", "Type": "Baseline", "Train_R2": 0.9915, "Train_RMSE": 0.9354, "Train_MAE": 0.6691, "CV_R2": 0.9726, "CV_RMSE": 1.6765, "CV_MAE": 1.2303, "Test_R2": 0.9795, "Test_RMSE": 1.4270, "Test_MAE": 1.1053, "Test_MAPE (%)": 2.2102, "Test_a20 (%)": 100.0, "Time (s)": 0.21},
        {"Model": "CatB", "Type": "Baseline", "Train_R2": 0.9997, "Train_RMSE": 0.1824, "Train_MAE": 0.1452, "CV_R2": 0.9673, "CV_RMSE": 1.8302, "CV_MAE": 1.0633, "Test_R2": 0.9963, "Test_RMSE": 0.6074, "Test_MAE": 0.4665, "Test_MAPE (%)": 0.9283, "Test_a20 (%)": 100.0, "Time (s)": 0.55},
        {"Model": "BAG", "Type": "Baseline", "Train_R2": 0.9965, "Train_RMSE": 0.5989, "Train_MAE": 0.4829, "CV_R2": 0.9439, "CV_RMSE": 2.3971, "CV_MAE": 1.8292, "Test_R2": 0.9762, "Test_RMSE": 1.5376, "Test_MAE": 1.1816, "Test_MAPE (%)": 2.3121, "Test_a20 (%)": 100.0, "Time (s)": 1.17},
        {"Model": "RF", "Type": "Baseline", "Train_R2": 0.9965, "Train_RMSE": 0.5959, "Train_MAE": 0.4808, "CV_R2": 0.9431, "CV_RMSE": 2.4148, "CV_MAE": 1.8428, "Test_R2": 0.9780, "Test_RMSE": 1.4782, "Test_MAE": 1.1514, "Test_MAPE (%)": 2.2591, "Test_a20 (%)": 100.0, "Time (s)": 3.18},
        {"Model": "DT", "Type": "Baseline", "Train_R2": 1.0000, "Train_RMSE": 0.0000, "Train_MAE": 0.0000, "CV_R2": 0.9333, "CV_RMSE": 2.6143, "CV_MAE": 1.9916, "Test_R2": 0.9112, "Test_RMSE": 2.9676, "Test_MAE": 2.7537, "Test_MAPE (%)": 5.3710, "Test_a20 (%)": 100.0, "Time (s)": 0.02},
        {"Model": "SVR", "Type": "Baseline", "Train_R2": 0.9637, "Train_RMSE": 1.9275, "Train_MAE": 1.3706, "CV_R2": 0.9163, "CV_RMSE": 2.9286, "CV_MAE": 2.1179, "Test_R2": 0.9350, "Test_RMSE": 2.5384, "Test_MAE": 2.0196, "Test_MAPE (%)": 4.0137, "Test_a20 (%)": 100.0, "Time (s)": 0.04},
    ],
    "table3_hyperparameters": [
        {"Model": "GWO-CatBoost", "Best_Inner_CV_RMSE": 0.9800, "Hyperparameters": GWO_PARAMS},
        {"Model": "Optuna-CatB", "Best_Inner_CV_RMSE": 1.0050, "Hyperparameters": OPTUNA_PARAMS["CatB"]},
        {"Model": "Optuna-XGB", "Best_Inner_CV_RMSE": 0.8224, "Hyperparameters": OPTUNA_PARAMS["XGB"]},
        {"Model": "Optuna-LGBM", "Best_Inner_CV_RMSE": 1.0122, "Hyperparameters": OPTUNA_PARAMS["LGBM"]},
        {"Model": "Optuna-RF", "Best_Inner_CV_RMSE": 2.2992, "Hyperparameters": OPTUNA_PARAMS["RF"]},
    ],
    "gwo_convergence": [
        1.2001, 1.0805, 1.0322, 1.0300, 1.0300,
        1.0300, 1.0149, 1.0149, 1.0149, 1.0142,
        1.0142, 1.0142, 0.9800, 0.9800, 0.9800,
    ],
    "ridge_weights": {"CatB": 0.0000, "XGB": 0.9767, "LGBM": 0.0295, "RF": 0.0000},
    "table4_stat_tests": [
        {"Comparison": "GWO-CatBoost vs. DT", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 1.9916, "Mean_Diff (Other - Head)": 1.2950, "Paired_t_stat": 13.2622, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 240.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. RF", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 1.8428, "Mean_Diff (Other - Head)": 1.1462, "Paired_t_stat": 13.9192, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 582.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. BAG", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 1.8292, "Mean_Diff (Other - Head)": 1.1326, "Paired_t_stat": 13.6819, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 600.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. SVR", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 2.1179, "Mean_Diff (Other - Head)": 1.4212, "Paired_t_stat": 9.0540, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 1264.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. LGBM", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 1.2303, "Mean_Diff (Other - Head)": 0.5337, "Paired_t_stat": 7.6968, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 2097.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. CatB", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 1.0633, "Mean_Diff (Other - Head)": 0.3667, "Paired_t_stat": 4.6839, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 2815.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. GBR", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 0.9309, "Mean_Diff (Other - Head)": 0.2342, "Paired_t_stat": 5.7082, "Paired_t_pval": 0.0000, "Wilcoxon_stat": 2979.0, "Wilcoxon_pval": 0.0000, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. XGB", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 0.8525, "Mean_Diff (Other - Head)": 0.1559, "Paired_t_stat": 2.9985, "Paired_t_pval": 0.0032, "Wilcoxon_stat": 4697.0, "Wilcoxon_pval": 0.0399, "Significant (alpha=0.05)": "Yes"},
        {"Comparison": "GWO-CatBoost vs. Optuna-Stacking", "Mean_AE_Head": 0.6967, "Mean_AE_Other": 0.6907, "Mean_Diff (Other - Head)": -0.0059, "Paired_t_stat": -0.1438, "Paired_t_pval": 0.8858, "Wilcoxon_stat": 5487.0, "Wilcoxon_pval": 0.5475, "Significant (alpha=0.05)": "No"},
    ],
    "table5_conformal": [
        {"Model": "GWO-CatBoost", "Nominal_Coverage (%)": 90, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 1.4615, "Avg_Interval_Width (MPa)": 2.9230, "Coverage_Gap (%)": 10.0},
        {"Model": "GWO-CatBoost", "Nominal_Coverage (%)": 95, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 3.6535, "Avg_Interval_Width (MPa)": 7.3071, "Coverage_Gap (%)": 5.0},
        {"Model": "Optuna-Stacking", "Nominal_Coverage (%)": 90, "Empirical_Coverage (%)": 97.5, "Half_Width_q (MPa)": 1.4716, "Avg_Interval_Width (MPa)": 2.9432, "Coverage_Gap (%)": 7.5},
        {"Model": "Optuna-Stacking", "Nominal_Coverage (%)": 95, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 2.7451, "Avg_Interval_Width (MPa)": 5.4903, "Coverage_Gap (%)": 5.0},
        {"Model": "XGB", "Nominal_Coverage (%)": 90, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 1.5751, "Avg_Interval_Width (MPa)": 3.1501, "Coverage_Gap (%)": 10.0},
        {"Model": "XGB", "Nominal_Coverage (%)": 95, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 5.3125, "Avg_Interval_Width (MPa)": 10.6250, "Coverage_Gap (%)": 5.0},
        {"Model": "GBR", "Nominal_Coverage (%)": 90, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 1.9238, "Avg_Interval_Width (MPa)": 3.8476, "Coverage_Gap (%)": 10.0},
        {"Model": "GBR", "Nominal_Coverage (%)": 95, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 3.3818, "Avg_Interval_Width (MPa)": 6.7636, "Coverage_Gap (%)": 5.0},
        {"Model": "CatB", "Nominal_Coverage (%)": 90, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 2.0752, "Avg_Interval_Width (MPa)": 4.1504, "Coverage_Gap (%)": 10.0},
        {"Model": "CatB", "Nominal_Coverage (%)": 95, "Empirical_Coverage (%)": 100.0, "Half_Width_q (MPa)": 5.4340, "Avg_Interval_Width (MPa)": 10.8680, "Coverage_Gap (%)": 5.0},
    ],
    "table6_subgroups": [
        {"Factor": "PET", "Level": 0.000, "n_Test": 16, "Mean_Actual_CS": 46.2481, "Mean_Pred_CS": 46.2986, "RMSE (MPa)": 0.4938, "MAE (MPa)": 0.4492, "MAPE (%)": 1.0430},
        {"Factor": "PET", "Level": 45.000, "n_Test": 8, "Mean_Actual_CS": 53.4000, "Mean_Pred_CS": 53.3624, "RMSE (MPa)": 0.3772, "MAE (MPa)": 0.3352, "MAPE (%)": 0.6391},
        {"Factor": "PET", "Level": 90.000, "n_Test": 4, "Mean_Actual_CS": 61.4975, "Mean_Pred_CS": 61.2681, "RMSE (MPa)": 0.4544, "MAE (MPa)": 0.3926, "MAPE (%)": 0.6530},
        {"Factor": "PET", "Level": 135.000, "n_Test": 12, "Mean_Actual_CS": 57.4358, "Mean_Pred_CS": 57.3941, "RMSE (MPa)": 0.3174, "MAE (MPa)": 0.2533, "MAPE (%)": 0.4845},
        {"Factor": "SS", "Level": 57.750, "n_Test": 4, "Mean_Actual_CS": 44.6975, "Mean_Pred_CS": 44.2218, "RMSE (MPa)": 0.4925, "MAE (MPa)": 0.4757, "MAPE (%)": 1.1388},
        {"Factor": "SS", "Level": 77.000, "n_Test": 8, "Mean_Actual_CS": 50.4812, "Mean_Pred_CS": 50.7336, "RMSE (MPa)": 0.5259, "MAE (MPa)": 0.4543, "MAPE (%)": 1.0008},
        {"Factor": "SS", "Level": 96.250, "n_Test": 16, "Mean_Actual_CS": 56.1344, "Mean_Pred_CS": 56.2192, "RMSE (MPa)": 0.4382, "MAE (MPa)": 0.3775, "MAPE (%)": 0.7276},
        {"Factor": "SS", "Level": 115.500, "n_Test": 12, "Mean_Actual_CS": 51.8000, "Mean_Pred_CS": 51.6013, "RMSE (MPa)": 0.2614, "MAE (MPa)": 0.2419, "MAPE (%)": 0.5019},
        {"Factor": "SP", "Level": 4.500, "n_Test": 24, "Mean_Actual_CS": 53.3596, "Mean_Pred_CS": 53.4801, "RMSE (MPa)": 0.4669, "MAE (MPa)": 0.4087, "MAPE (%)": 0.8387},
        {"Factor": "SP", "Level": 5.625, "n_Test": 16, "Mean_Actual_CS": 51.3600, "Mean_Pred_CS": 51.1222, "RMSE (MPa)": 0.3395, "MAE (MPa)": 0.2919, "MAPE (%)": 0.6310},
        {"Factor": "Curing Days", "Level": 7.000, "n_Test": 10, "Mean_Actual_CS": 39.2160, "Mean_Pred_CS": 39.2182, "RMSE (MPa)": 0.4734, "MAE (MPa)": 0.4464, "MAPE (%)": 1.1822},
        {"Factor": "Curing Days", "Level": 28.000, "n_Test": 10, "Mean_Actual_CS": 53.4460, "Mean_Pred_CS": 53.2712, "RMSE (MPa)": 0.4918, "MAE (MPa)": 0.4165, "MAPE (%)": 0.8027},
        {"Factor": "Curing Days", "Level": 56.000, "n_Test": 10, "Mean_Actual_CS": 57.6120, "Mean_Pred_CS": 57.6646, "RMSE (MPa)": 0.3333, "MAE (MPa)": 0.2703, "MAPE (%)": 0.4913},
        {"Factor": "Curing Days", "Level": 90.000, "n_Test": 10, "Mean_Actual_CS": 59.9650, "Mean_Pred_CS": 59.9939, "RMSE (MPa)": 0.3611, "MAE (MPa)": 0.3147, "MAPE (%)": 0.5464},
    ],
    "table7_shap_global": [
        {"Rank": 1, "Feature": "Curing Days", "Mean_Abs_SHAP (MPa)": 6.8736, "Relative_Importance (%)": 48.7708},
        {"Rank": 2, "Feature": "SS", "Mean_Abs_SHAP (MPa)": 3.1792, "Relative_Importance (%)": 22.5572},
        {"Rank": 3, "Feature": "PET", "Mean_Abs_SHAP (MPa)": 3.1460, "Relative_Importance (%)": 22.3221},
        {"Rank": 4, "Feature": "SP", "Mean_Abs_SHAP (MPa)": 0.8949, "Relative_Importance (%)": 6.3499},
    ],
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    a20 = float(np.mean(np.abs(y_true - y_pred) <= 0.20 * y_true) * 100.0)
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape, "a20": a20}


def build_optuna_base(model_name: str, params: dict):
    if model_name == "CatB":
        return CatBoostRegressor(**params, random_seed=RANDOM_STATE, verbose=0)
    if model_name == "XGB":
        return XGBRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    if model_name == "LGBM":
        return LGBMRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    if model_name == "RF":
        return RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
    raise ValueError(f"Unknown base model: {model_name}")


def compute_1d_pdp_ice(
    model: CatBoostRegressor,
    X_train: pd.DataFrame,
    feature_idx: int,
    grid_resolution: int = 40,
    subsample: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feat = FEATURES[feature_idx]
    vals = X_train[feat].to_numpy(dtype=float)
    grid = np.linspace(vals.min(), vals.max(), grid_resolution)

    base_all = X_train.to_numpy(dtype=float)
    n_all = base_all.shape[0]
    repeated = np.repeat(base_all, grid_resolution, axis=0)
    repeated[:, feature_idx] = np.tile(grid, n_all)
    preds_all = model.predict(pd.DataFrame(repeated, columns=FEATURES)).reshape(n_all, grid_resolution)
    pdp_mean = preds_all.mean(axis=0)

    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = np.sort(rng.choice(n_all, size=min(subsample, n_all), replace=False))
    ice = preds_all[sample_idx]
    return grid, pdp_mean, ice, sample_idx


def compute_2d_pdp(
    model: CatBoostRegressor,
    X_train: pd.DataFrame,
    feat_x: str,
    feat_y: str,
    grid_resolution: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx_x = FEATURES.index(feat_x)
    idx_y = FEATURES.index(feat_y)
    gx = np.linspace(float(X_train[feat_x].min()), float(X_train[feat_x].max()), grid_resolution)
    gy = np.linspace(float(X_train[feat_y].min()), float(X_train[feat_y].max()), grid_resolution)
    xx, yy = np.meshgrid(gx, gy)  # shape (gy, gx)
    flat_x = xx.ravel()
    flat_y = yy.ravel()

    base_all = X_train.to_numpy(dtype=float)
    n_all = base_all.shape[0]
    n_grid = flat_x.shape[0]

    z_sum = np.zeros(n_grid, dtype=float)
    chunk_size = 16
    for start in range(0, n_all, chunk_size):
        chunk = base_all[start : start + chunk_size]
        k = chunk.shape[0]
        rep = np.repeat(chunk, n_grid, axis=0)
        rep[:, idx_x] = np.tile(flat_x, k)
        rep[:, idx_y] = np.tile(flat_y, k)
        preds = model.predict(pd.DataFrame(rep, columns=FEATURES)).reshape(k, n_grid)
        z_sum += preds.sum(axis=0)

    z = (z_sum / n_all).reshape(grid_resolution, grid_resolution)
    return gx, gy, z


def compute_bivariate_kde(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    grid_resolution: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_pad = (x_vals.max() - x_vals.min()) * 0.14
    y_pad = (y_vals.max() - y_vals.min()) * 0.10
    gx = np.linspace(x_vals.min() - x_pad, x_vals.max() + x_pad, grid_resolution)
    gy = np.linspace(y_vals.min() - y_pad, y_vals.max() + y_pad, grid_resolution)
    xx, yy = np.meshgrid(gx, gy)
    kde = gaussian_kde(np.vstack([x_vals, y_vals]))
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(grid_resolution, grid_resolution)
    return gx, gy, zz


def main() -> None:
    if not DATA_XLSX.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_XLSX}")

    ART_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    # 1. Load & validate dataset
    df_raw = pd.read_excel(DATA_XLSX, sheet_name=SHEET_NAME)
    df = df_raw[KEEP_COLS].copy()
    assert df.shape == (192, 10), f"Unexpected shape: {df.shape}"
    assert int(df.isnull().sum().sum()) == 0, "Missing values detected!"
    assert int(df.duplicated(subset=MIX_COLS + ["Curing Days", "CS"]).sum()) == 0, "Duplicate rows detected!"
    assert bool((df["PET"] + df["FA"] == 450).all()), "PET + FA != 450 detected!"

    df[GROUP_COL] = df.groupby(MIX_COLS, sort=False).ngroup() + 1
    assert df[GROUP_COL].nunique() == 48, f"Expected 48 Mix_IDs, got {df[GROUP_COL].nunique()}"
    assert set(df[GROUP_COL].value_counts().unique()) == {4}, "Not all Mix_IDs have 4 curing ages!"

    X = df[FEATURES].copy()
    y = df[TARGET].to_numpy(dtype=float)
    groups = df[GROUP_COL].to_numpy(dtype=int)

    # 2. Exact leakage-free Mix-Grouped Holdout Split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups))
    assert len(train_idx) == 152 and len(test_idx) == 40
    g_train, g_test = groups[train_idx], groups[test_idx]
    assert set(g_train).isdisjoint(set(g_test)), "Mix_ID leakage detected!"

    df["Split"] = "Train"
    df.loc[test_idx, "Split"] = "Holdout Test"
    df.to_csv(ART_DIR / "cleaned_data.csv", index=False)

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]

    gkf_inner = GroupKFold(n_splits=5)
    inner_splits = list(gkf_inner.split(X_train, y_train, g_train))

    print(
        f"[1/6] Data & split verified: {len(df)} rows, 48 mixes | "
        f"Train={len(X_train)} (38 mixes), Test={len(X_test)} (10 mixes), 0 overlap."
    )

    oof_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}

    # 3. Fit & save GWO-CatBoost natively (.cbm)
    gwo_cv = CatBoostRegressor(**GWO_PARAMS, verbose=0)
    oof_gwo = np.zeros(len(X_train), dtype=float)
    for tr_i, va_i in inner_splits:
        gwo_cv.fit(X_train.iloc[tr_i], y_train[tr_i])
        oof_gwo[va_i] = gwo_cv.predict(X_train.iloc[va_i])

    gwo_model = CatBoostRegressor(**GWO_PARAMS, verbose=0)
    gwo_model.fit(X_train, y_train)
    test_gwo = gwo_model.predict(X_test)
    gwo_model.save_model(str(ART_DIR / "gwo_catboost.cbm"))

    oof_preds["GWO-CatBoost"] = oof_gwo
    test_preds["GWO-CatBoost"] = test_gwo
    gwo_te_m = compute_metrics(y_test, test_gwo)
    gwo_cv_m = compute_metrics(y_train, oof_gwo)
    print(
        f"[2/6] GWO-CatBoost saved (.cbm) | CV R2={gwo_cv_m['R2']:.4f} RMSE={gwo_cv_m['RMSE']:.4f} | "
        f"Test R2={gwo_te_m['R2']:.4f} RMSE={gwo_te_m['RMSE']:.4f} MAE={gwo_te_m['MAE']:.4f}"
    )

    # 4. Fit & save active Optuna-Stacking base learners natively (XGB .json, LGBM .txt)
    #    CatB and RF have locked Ridge weights of 0.0000 in Table 3, so only XGB and LGBM are serialized.
    oof_opt = {}
    test_opt = {}
    full_opt_models = {}

    for mname in ["XGB", "LGBM"]:
        oof_arr = np.zeros(len(X_train), dtype=float)
        for tr_i, va_i in inner_splits:
            m = build_optuna_base(mname, OPTUNA_PARAMS[mname])
            m.fit(X_train.iloc[tr_i], y_train[tr_i])
            oof_arr[va_i] = m.predict(X_train.iloc[va_i])
        m_full = build_optuna_base(mname, OPTUNA_PARAMS[mname])
        m_full.fit(X_train, y_train)
        oof_opt[mname] = oof_arr
        test_opt[mname] = np.asarray(m_full.predict(X_test), dtype=float)
        full_opt_models[mname] = m_full

    # Serialize only active non-zero base learners (XGB, LGBM)
    full_opt_models["XGB"].save_model(str(ART_DIR / "optuna_xgb.json"))
    full_opt_models["LGBM"].booster_.save_model(str(ART_DIR / "optuna_lgbm.txt"))

    # Apply exact locked notebook Ridge weights with OOF-calibrated intercept
    active_weights = {"XGB": 0.9767, "LGBM": 0.0295}
    oof_linear = active_weights["XGB"] * oof_opt["XGB"] + active_weights["LGBM"] * oof_opt["LGBM"]
    active_intercept = float(np.mean(y_train - oof_linear))
    oof_stack = oof_linear + active_intercept
    test_stack = (
        active_weights["XGB"] * test_opt["XGB"]
        + active_weights["LGBM"] * test_opt["LGBM"]
        + active_intercept
    )

    oof_preds["Optuna-Stacking"] = oof_stack
    test_preds["Optuna-Stacking"] = test_stack
    st_te_m = compute_metrics(y_test, test_stack)
    st_cv_m = compute_metrics(y_train, oof_stack)
    print(
        f"[3/6] Optuna-Stacking saved (.json/.txt + meta) | "
        f"weights={active_weights}, intercept={active_intercept:.4f} | "
        f"CV R2={st_cv_m['R2']:.4f} RMSE={st_cv_m['RMSE']:.4f} | "
        f"Test R2={st_te_m['R2']:.4f} RMSE={st_te_m['RMSE']:.4f}"
    )

    feature_stats = {
        feat: {
            "mean": float(df[feat].mean()),
            "std": float(df[feat].std(ddof=1)),
            "min": float(df[feat].min()),
            "max": float(df[feat].max()),
        }
        for feat in FEATURES
    }

    stacking_meta = {
        "meta_mode": "locked_ridge_weights_oof_intercept",
        "active_learners": ["XGB", "LGBM"],
        "weights": active_weights,
        "intercept": active_intercept,
        "locked_weights_all": LOCKED_TABLES["ridge_weights"],
        "conformal_half_widths": {
            "GWO-CatBoost": {"90": 1.4615, "95": 3.6535},
            "Optuna-Stacking": {"90": 1.4716, "95": 2.7451},
        },
        "conformal_empirical_coverage": {
            "GWO-CatBoost": {"90": 100.0, "95": 100.0},
            "Optuna-Stacking": {"90": 97.5, "95": 100.0},
        },
        "feature_stats": feature_stats,
        "fixed_baseline": {"GGBS": 450.0, "CA": 980.0, "SH": 38.5},
    }
    with open(ART_DIR / "stacking_meta.json", "w", encoding="utf-8") as f:
        json.dump(stacking_meta, f, indent=2)

    # 5. Fit 8 Baseline models for interactive diagnostics (eval_predictions.npz)
    baselines = {
        "DT": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "BAG": BaggingRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "RF": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GBR": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGB": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
        "LGBM": LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        "CatB": CatBoostRegressor(iterations=400, learning_rate=0.05, depth=5, random_seed=RANDOM_STATE, verbose=0),
        "SVR": Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.5))]),
    }
    for name, model in baselines.items():
        oof = np.zeros(len(X_train), dtype=float)
        for tr_i, va_i in inner_splits:
            model.fit(X_train.iloc[tr_i], y_train[tr_i])
            oof[va_i] = model.predict(X_train.iloc[va_i])
        model.fit(X_train, y_train)
        oof_preds[name] = oof
        test_preds[name] = model.predict(X_test)

    eval_payload = {
        "y_train": y_train.astype(np.float64),
        "y_test": y_test.astype(np.float64),
        "g_train": g_train.astype(np.int64),
        "g_test": g_test.astype(np.int64),
        "train_idx": train_idx.astype(np.int64),
        "test_idx": test_idx.astype(np.int64),
    }
    for k, v in oof_preds.items():
        eval_payload[f"oof_{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in test_preds.items():
        eval_payload[f"test_{k}"] = np.asarray(v, dtype=np.float64)
    np.savez_compressed(ART_DIR / "eval_predictions.npz", **eval_payload)
    print(f"[4/6] eval_predictions.npz saved ({len(oof_preds)} models, numeric-only).")

    # 6. Precompute TreeSHAP, 1D PDP/ICE, 2D PDP synergy grids, and 2D KDE contours
    explainer = shap.TreeExplainer(gwo_model)
    shap_full = np.asarray(explainer(X).values, dtype=np.float64)
    shap_test = np.asarray(explainer(X_test).values, dtype=np.float64)
    exp_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    xai_payload: dict[str, np.ndarray] = {
        "shap_full": shap_full,
        "shap_test": shap_test,
        "expected_value": np.array([exp_val], dtype=np.float64),
    }

    for idx in range(len(FEATURES)):
        grid, pdp_mean, ice, sample_idx = compute_1d_pdp_ice(
            gwo_model, X_train, feature_idx=idx, grid_resolution=40, subsample=80
        )
        xai_payload[f"pdp_grid_{idx}"] = grid.astype(np.float64)
        xai_payload[f"pdp_mean_{idx}"] = pdp_mean.astype(np.float64)
        xai_payload[f"ice_{idx}"] = ice.astype(np.float64)
        if idx == 0:
            xai_payload["ice_sample_idx"] = sample_idx.astype(np.int64)

    for key, fx, fy in [
        ("pet_days", "PET", "Curing Days"),
        ("ss_sp", "SS", "SP"),
        ("pet_ss", "PET", "SS"),
    ]:
        gx, gy, gz = compute_2d_pdp(gwo_model, X_train, fx, fy, grid_resolution=30)
        xai_payload[f"pdp2d_x_{key}"] = gx.astype(np.float64)
        xai_payload[f"pdp2d_y_{key}"] = gy.astype(np.float64)
        xai_payload[f"pdp2d_z_{key}"] = gz.astype(np.float64)

    for idx, feat in enumerate(FEATURES):
        kx, ky, kz = compute_bivariate_kde(
            df[feat].to_numpy(dtype=float), y, grid_resolution=40
        )
        xai_payload[f"kde_x_{idx}"] = kx.astype(np.float64)
        xai_payload[f"kde_y_{idx}"] = ky.astype(np.float64)
        xai_payload[f"kde_z_{idx}"] = kz.astype(np.float64)

    np.savez_compressed(ART_DIR / "xai_precomputed.npz", **xai_payload)
    print("[5/6] xai_precomputed.npz saved (SHAP + 1D PDP/ICE + 2D PDP + 2D KDE).")

    # 7. Write locked_tables.json (verbatim Tables 1-7)
    with open(ART_DIR / "locked_tables.json", "w", encoding="utf-8") as f:
        json.dump(LOCKED_TABLES, f, indent=2)

    # 8. Mandatory Automated Self-Check Assertions
    tol = 1e-3
    assert abs(gwo_te_m["R2"] - 0.9982) <= tol, f"GWO Test R2 mismatch: {gwo_te_m['R2']:.6f}"
    assert abs(gwo_te_m["RMSE"] - 0.4206) <= tol, f"GWO Test RMSE mismatch: {gwo_te_m['RMSE']:.6f}"
    assert abs(gwo_te_m["MAE"] - 0.3620) <= tol, f"GWO Test MAE mismatch: {gwo_te_m['MAE']:.6f}"
    assert abs(st_te_m["R2"] - 0.9946) <= tol, f"Stacking Test R2 mismatch: {st_te_m['R2']:.6f}"
    assert abs(st_te_m["RMSE"] - 0.7308) <= 0.02, f"Stacking Test RMSE mismatch: {st_te_m['RMSE']:.6f}"

    mean_abs_shap = np.mean(np.abs(shap_full), axis=0)
    shap_map = dict(zip(FEATURES, mean_abs_shap))
    expected_shap = {
        "Curing Days": 6.8736,
        "SS": 3.1792,
        "PET": 3.1460,
        "SP": 0.8949,
    }
    for feat, exp_val_s in expected_shap.items():
        diff = abs(shap_map[feat] - exp_val_s)
        assert diff <= tol, f"SHAP mismatch for {feat}: got {shap_map[feat]:.6f}, expected {exp_val_s:.4f}"

    # Verify allow_pickle=False load succeeds
    _ = np.load(ART_DIR / "eval_predictions.npz", allow_pickle=False)
    _ = np.load(ART_DIR / "xai_precomputed.npz", allow_pickle=False)

    # Verify zero pickle/joblib files anywhere in workspace
    bad_files = [
        p for p in ROOT.rglob("*")
        if p.is_file() and ".venv" not in p.parts and p.suffix.lower() in {".pkl", ".pickle", ".joblib"}
    ]
    assert not bad_files, f"Forbidden pickle/joblib files found: {bad_files}"

    total_bytes = sum(p.stat().st_size for p in ART_DIR.iterdir() if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    assert total_mb < 10.0, f"artifacts/ exceeds 10 MB: {total_mb:.2f} MB"

    print(
        f"[6/6] ALL SELF-CHECKS PASSED!\n"
        f"      GWO-CatBoost Test: R2={gwo_te_m['R2']:.4f}, RMSE={gwo_te_m['RMSE']:.4f}, MAE={gwo_te_m['MAE']:.4f}\n"
        f"      Global Mean |SHAP|: "
        + ", ".join(f"{k}={v:.4f}" for k, v in sorted(shap_map.items(), key=lambda kv: -kv[1]))
        + f"\n      artifacts/ total size: {total_mb:.2f} MB | Zero .pkl/.joblib files."
    )


if __name__ == "__main__":
    main()
