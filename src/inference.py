"""Live inference, conformal bounds, local TreeSHAP, curves, and batch prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import (
    load_cleaned_data,
    load_gwo_model,
    load_stacking_models,
    load_tree_explainer,
)

FEATURES = ["PET", "SS", "SP", "Curing Days"]

FIXED_BASELINE = {
    "GGBS": 450.0,
    "CA": 980.0,
    "SH": 38.5,
}

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "PET": (0.0, 135.0),
    "SS": (57.75, 115.50),
    "SP": (4.50, 6.75),
    "Curing Days": (7.0, 90.0),
}

FEATURE_UNITS: dict[str, str] = {
    "PET": "kg/m³",
    "SS": "kg/m³",
    "SP": "kg/m³",
    "Curing Days": "days",
}

QUICK_PRESETS: dict[str, dict[str, float]] = {
    "Optimal High-Strength": {"PET": 90.0, "SS": 96.25, "SP": 4.5, "Curing Days": 90},
    "Control (0% PET)": {"PET": 0.0, "SS": 96.25, "SP": 5.625, "Curing Days": 28},
    "High-PET (30% Repl.)": {"PET": 135.0, "SS": 96.25, "SP": 5.625, "Curing Days": 56},
    "Early-Age 7d": {"PET": 45.0, "SS": 77.0, "SP": 4.5, "Curing Days": 7},
}


def compute_derived_mix(pet: float, ss: float, sp: float, curing_days: float) -> dict[str, float]:
    pet_f = float(pet)
    ss_f = float(ss)
    fa = 450.0 - pet_f
    pet_pct = (pet_f / 450.0) * 100.0
    ss_sh_ratio = ss_f / FIXED_BASELINE["SH"]
    total_activator = ss_f + FIXED_BASELINE["SH"]
    return {
        "GGBS": FIXED_BASELINE["GGBS"],
        "CA": FIXED_BASELINE["CA"],
        "SH": FIXED_BASELINE["SH"],
        "PET": pet_f,
        "FA": fa,
        "PET_pct": pet_pct,
        "SS": ss_f,
        "SS_SH_ratio": ss_sh_ratio,
        "total_activator": total_activator,
        "SP": float(sp),
        "Curing Days": float(curing_days),
    }


def classify_strength_grade(cs_mpa: float) -> tuple[str, str]:
    if cs_mpa >= 65.0:
        return "Ultra-High Strength (>= 65 MPa)", "accent"
    if cs_mpa >= 50.0:
        return "High-Strength (>= 50 MPa)", "success"
    if cs_mpa >= 40.0:
        return "Structural Normal (40–50 MPa)", "warning"
    return "Early-Age / Moderate (< 40 MPa)", "danger"


def _predict_stacking_df(X_df: pd.DataFrame) -> np.ndarray:
    bundle = load_stacking_models()
    meta = bundle["meta"]
    w = meta["weights"]
    intercept = float(meta["intercept"])
    p_xgb = np.asarray(bundle["xgb"].predict(X_df[FEATURES]), dtype=float)
    p_lgbm = np.asarray(bundle["lgbm"].predict(X_df[FEATURES].to_numpy(dtype=float)), dtype=float)
    return intercept + float(w["XGB"]) * p_xgb + float(w["LGBM"]) * p_lgbm


def find_nearest_mix(
    df: pd.DataFrame,
    pet: float,
    ss: float,
    sp: float,
    curing_days: float,
    feature_stats: dict[str, dict[str, float]],
) -> dict[str, Any]:
    query = np.array([pet, ss, sp, curing_days], dtype=float)
    means = np.array([feature_stats[f]["mean"] for f in FEATURES], dtype=float)
    stds = np.array([max(feature_stats[f]["std"], 1e-9) for f in FEATURES], dtype=float)

    X_std = (df[FEATURES].to_numpy(dtype=float) - means) / stds
    q_std = (query - means) / stds
    dists = np.linalg.norm(X_std - q_std, axis=1)
    idx = int(np.argmin(dists))
    row = df.iloc[idx]
    dist = float(dists[idx])

    return {
        "Sample No.": int(row["Sample No."]),
        "Mix_ID": int(row["Mix_ID"]),
        "CS": float(row["CS"]),
        "Split": str(row["Split"]),
        "PET": float(row["PET"]),
        "FA": float(row["FA"]),
        "SS": float(row["SS"]),
        "SP": float(row["SP"]),
        "Curing Days": float(row["Curing Days"]),
        "distance": dist,
        "exact_match": dist < 1e-6,
    }


def predict_single(
    pet: float,
    ss: float,
    sp: float,
    curing_days: float,
    conf_level: str = "90",
) -> dict[str, Any]:
    conf_key = "95" if str(conf_level) == "95" else "90"
    gwo_model = load_gwo_model()
    explainer = load_tree_explainer()
    stacking = load_stacking_models()
    meta = stacking["meta"]
    df = load_cleaned_data()

    X_one = pd.DataFrame(
        [[float(pet), float(ss), float(sp), float(curing_days)]],
        columns=FEATURES,
    )

    cs_gwo = float(gwo_model.predict(X_one)[0])
    q_gwo = float(meta["conformal_half_widths"]["GWO-CatBoost"][conf_key])
    cov_gwo = float(meta["conformal_empirical_coverage"]["GWO-CatBoost"][conf_key])

    cs_stack = float(_predict_stacking_df(X_one)[0])
    q_stack = float(meta["conformal_half_widths"]["Optuna-Stacking"][conf_key])
    cov_stack = float(meta["conformal_empirical_coverage"]["Optuna-Stacking"][conf_key])

    shap_vals = np.asarray(explainer(X_one).values[0], dtype=float)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    grade_label, grade_tone = classify_strength_grade(cs_gwo)
    nearest = find_nearest_mix(df, pet, ss, sp, curing_days, meta["feature_stats"])
    derived = compute_derived_mix(pet, ss, sp, curing_days)

    return {
        "conf_level": conf_key,
        "gwo_pred": cs_gwo,
        "gwo_q": q_gwo,
        "gwo_lower": cs_gwo - q_gwo,
        "gwo_upper": cs_gwo + q_gwo,
        "gwo_coverage": cov_gwo,
        "stack_pred": cs_stack,
        "stack_delta": cs_stack - cs_gwo,
        "stack_q": q_stack,
        "stack_lower": cs_stack - q_stack,
        "stack_upper": cs_stack + q_stack,
        "stack_coverage": cov_stack,
        "grade_label": grade_label,
        "grade_tone": grade_tone,
        "base_value": base_val,
        "shap_values": dict(zip(FEATURES, [float(v) for v in shap_vals])),
        "derived": derived,
        "nearest_mix": nearest,
    }


def predict_curing_curve(
    pet: float,
    ss: float,
    sp: float,
    conf_level: str = "90",
) -> pd.DataFrame:
    conf_key = "95" if str(conf_level) == "95" else "90"
    gwo_model = load_gwo_model()
    meta = load_stacking_models()["meta"]
    q_gwo = float(meta["conformal_half_widths"]["GWO-CatBoost"][conf_key])

    days = np.arange(7, 91, 1, dtype=float)
    X_curve = pd.DataFrame(
        {
            "PET": np.full_like(days, float(pet)),
            "SS": np.full_like(days, float(ss)),
            "SP": np.full_like(days, float(sp)),
            "Curing Days": days,
        }
    )
    y_gwo = np.asarray(gwo_model.predict(X_curve), dtype=float)
    y_stack = _predict_stacking_df(X_curve)

    return pd.DataFrame(
        {
            "Curing Days": days,
            "GWO_CS": y_gwo,
            "Lower": y_gwo - q_gwo,
            "Upper": y_gwo + q_gwo,
            "Stacking_CS": y_stack,
        }
    )


def predict_parametric_sweep(
    param_name: str,
    pet: float,
    ss: float,
    sp: float,
    curing_days: float,
    conf_level: str = "90",
    n_points: int = 60,
) -> pd.DataFrame:
    if param_name not in ("PET", "SS", "SP"):
        raise ValueError(f"Unsupported sweep parameter: {param_name}")

    conf_key = "95" if str(conf_level) == "95" else "90"
    gwo_model = load_gwo_model()
    meta = load_stacking_models()["meta"]
    q_gwo = float(meta["conformal_half_widths"]["GWO-CatBoost"][conf_key])

    lo, hi = FEATURE_BOUNDS[param_name]
    vals = np.linspace(lo, hi, n_points, dtype=float)
    X_sweep = pd.DataFrame(
        {
            "PET": np.full(n_points, float(pet)),
            "SS": np.full(n_points, float(ss)),
            "SP": np.full(n_points, float(sp)),
            "Curing Days": np.full(n_points, float(curing_days)),
        }
    )
    X_sweep[param_name] = vals
    y_gwo = np.asarray(gwo_model.predict(X_sweep), dtype=float)
    y_stack = _predict_stacking_df(X_sweep)

    return pd.DataFrame(
        {
            "Value": vals,
            "GWO_CS": y_gwo,
            "Lower": y_gwo - q_gwo,
            "Upper": y_gwo + q_gwo,
            "Stacking_CS": y_stack,
        }
    )


def predict_batch_df(
    df_in: pd.DataFrame,
    conf_level: str = "90",
    include_stacking: bool = True,
) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df_in.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    work = df_in.copy()
    for c in FEATURES:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    if work[FEATURES].isnull().any().any():
        raise ValueError("Input CSV contains non-numeric or missing values in active feature columns.")

    X_batch = work[FEATURES].copy()
    conf_key = "95" if str(conf_level) == "95" else "90"
    gwo_model = load_gwo_model()
    meta = load_stacking_models()["meta"]
    q_gwo = float(meta["conformal_half_widths"]["GWO-CatBoost"][conf_key])

    y_gwo = np.asarray(gwo_model.predict(X_batch), dtype=float)
    work["FA (calc, kg/m3)"] = 450.0 - work["PET"]
    work["PET_Repl (%)"] = np.round((work["PET"] / 450.0) * 100.0, 2)
    work["SS/SH Ratio"] = np.round(work["SS"] / FIXED_BASELINE["SH"], 3)
    work["Pred_CS_GWO_CatBoost (MPa)"] = np.round(y_gwo, 4)
    work[f"Conformal_{conf_key}_Lower (MPa)"] = np.round(y_gwo - q_gwo, 4)
    work[f"Conformal_{conf_key}_Upper (MPa)"] = np.round(y_gwo + q_gwo, 4)

    if include_stacking:
        q_stack = float(meta["conformal_half_widths"]["Optuna-Stacking"][conf_key])
        y_stack = _predict_stacking_df(X_batch)
        work["Pred_CS_Optuna_Stacking (MPa)"] = np.round(y_stack, 4)
        work["Delta_Stack_minus_GWO (MPa)"] = np.round(y_stack - y_gwo, 4)
        work[f"Stacking_{conf_key}_Lower (MPa)"] = np.round(y_stack - q_stack, 4)
        work[f"Stacking_{conf_key}_Upper (MPa)"] = np.round(y_stack + q_stack, 4)

    work["Domain_Check"] = np.where(
        (work["PET"].between(0.0, 135.0))
        & (work["SS"].between(57.75, 115.50))
        & (work["SP"].between(4.50, 6.75))
        & (work["Curing Days"].between(7.0, 90.0)),
        "In-Domain",
        "Extrapolation",
    )
    return work
